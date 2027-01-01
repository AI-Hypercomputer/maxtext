# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Unit tests for the checkpointing components."""

import json
import os
from types import SimpleNamespace
from typing import Any
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
from etils import epath
from etils.epath import backend as epath_backend
from flax import nnx
from flax.training import train_state
import grain
import jax
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec
import orbax.checkpoint as ocp
from maxtext.checkpoint_conversion.utils import hf_streaming_load
from maxtext.checkpoint_conversion.utils import load_dynamic
from maxtext.checkpoint_conversion.utils import tensor_handling
from maxtext.checkpoint_conversion.utils.tensor_handling import (
    _binary_chunked_stack,
    _gather_in_slices,
    get_hf_loading_function,
)
from maxtext.common import checkpointing
import numpy as np
import optax
import pytest
import safetensors.numpy

ocp_v0 = ocp

pytestmark = [pytest.mark.decoupled_target]


class _StopBeforeDownload(Exception):
  """Raised by a mocked `HfFileSystem.glob` to stop a load before it downloads anything."""


class BinaryChunkedStackTest(parameterized.TestCase):
  """Tests for the `_binary_chunked_stack` function."""

  def test_binary_chunked_stack(self):
    # Test stacking 1, 2, 3, 5, 8, and 12 tensors
    shapes = [(1,), (2, 3), (4, 5, 6)]
    for shape in shapes:
      for num_tensors in [1, 2, 3, 5, 8, 12]:
        key = jax.random.PRNGKey(0)
        tensors = [jax.random.normal(jax.random.fold_in(key, i), shape) for i in range(num_tensors)]

        # Test along various axes
        for axis in range(-len(shape) - 1, len(shape) + 1):
          expected = jnp.stack(tensors, axis=axis)
          actual = _binary_chunked_stack(tensors, axis)
          np.testing.assert_allclose(actual, expected)


class TensorHandlingTest(parameterized.TestCase):
  """Tests for the tensor handling loader functions."""

  def setUp(self):
    super().setUp()
    self.mesh = Mesh(np.array(jax.devices()[:1]), axis_names=("x",))
    self.sharding_rank4 = NamedSharding(self.mesh, PartitionSpec("x", None, None, None))
    self.sharding_rank3 = NamedSharding(self.mesh, PartitionSpec("x", None, None))

  def test_get_hf_loading_function_case_2_3_single_axis(self):
    # Tests Case 2/3 and lines 179 and gets loader for single axis stacked
    class MockConfig:

      def __init__(self):
        self.scan_layers = True
        self.param_scan_axis = 0

    config = MockConfig()

    target_leaf = jax.ShapeDtypeStruct(
        shape=(2, 4, 4),
        dtype=np.float32,
        sharding=self.sharding_rank3,
    )

    hf_keys = ["layer_0.weight", "layer_1.weight"]

    tensors = {
        "layer_0.weight": np.ones((4, 4), dtype=np.float32) * 10,
        "layer_1.weight": np.ones((4, 4), dtype=np.float32) * 20,
    }

    def getter_fn(key):
      return tensors[key]

    hook_fn = None

    loader_fn = get_hf_loading_function(hf_keys, getter_fn, hook_fn, target_leaf, config)

    result = loader_fn()

    self.assertEqual(result.shape, (2, 4, 4))
    np.testing.assert_allclose(result[0], tensors["layer_0.weight"])
    np.testing.assert_allclose(result[1], tensors["layer_1.weight"])

  @parameterized.named_parameters(
      ("unscanned_moe_layer", "params-decoder-layers_0-mlp-MoeBlock_0-wi_0", (3, 4, 6), 0),
      ("tid2eid_collection", "Tid2EidVar-decoder-scanned_blocks-layers_0-mlp-MoeBlock_0-tid2eid", (3, 4, 6), 0),
      ("scanned_layers", "params-decoder-layers-mlp-wi_0", (4, 3, 6), 1),
  )
  def test_single_axis_stack_axis_follows_mt_key(self, mt_key, target_shape, axis):
    # With scan_layers, MoE layers outside the scanned stack (e.g. DeepSeek-V4 prefix layers) still stack
    # experts along axis 0, as in to_maxtext.
    class MockConfig:

      def __init__(self):
        self.scan_layers = True
        self.param_scan_axis = 1

    tensors = {f"w{i}": np.full((4, 6), i, dtype=np.float32) for i in range(3)}
    target_leaf = jax.ShapeDtypeStruct(
        shape=target_shape, dtype=np.float32, sharding=NamedSharding(self.mesh, PartitionSpec(None, None, None))
    )

    result = get_hf_loading_function(list(tensors), tensors.__getitem__, None, target_leaf, MockConfig(), mt_key)()

    self.assertEqual(result.shape, target_shape)
    np.testing.assert_array_equal(np.take(np.asarray(result), 2, axis=axis), tensors["w2"])

  @parameterized.named_parameters(
      ("not_scanned", False, "params-decoder-layers_0-mlp-wi_0", (4, 3, 6), 0),
      ("scanned_layers", True, "params-decoder-layers-mlp-wi_0", (4, 3, 6), 1),
      ("per_layer_scale", True, "params-decoder-layers-mlp-wi_0-kernel_scale", (4,), 0),
      ("unscanned_moe_layer", True, "params-decoder-layers_0-mlp-MoeBlock_0-wi_0", (3, 4, 6), 0),
      ("moe_bias_collection", True, "MoEBiasVar-decoder-layers-mlp-MoeBlock_0-gate-bias", (4, 3), 0),
      ("composite_key", True, ("params-decoder-layers-mlp-wi_0", "params-decoder-layers-mlp-wi_1"), (4, 3, 6), 1),
  )
  def test_single_stack_axis(self, scan_layers, mt_key, target_shape, axis):
    # One rule for the dynamic loader, to_maxtext and the conversion back to HF.
    config = mock.Mock(scan_layers=scan_layers, param_scan_axis=1)
    self.assertEqual(tensor_handling.single_stack_axis(mt_key, config, target_shape), axis)

  def test_get_hf_loading_function_case_4_multi_axis(self):
    # Tests Case 4, line 190, 73, and gets loader for multi-axis stacked
    class MockConfig:

      def __init__(self):
        self.scan_layers = True
        self.param_scan_axis = 0

    config = MockConfig()

    target_leaf = jax.ShapeDtypeStruct(
        shape=(2, 2, 4, 4),
        dtype=np.float32,
        sharding=self.sharding_rank4,
    )

    hf_keys = [
        ["expert_0.layer_0.weight", "expert_0.layer_1.weight"],
        ["expert_1.layer_0.weight", "expert_1.layer_1.weight"],
    ]

    tensors = {
        "expert_0.layer_0.weight": np.ones((4, 4), dtype=np.float32) * 11,
        "expert_0.layer_1.weight": np.ones((4, 4), dtype=np.float32) * 12,
        "expert_1.layer_0.weight": np.ones((4, 4), dtype=np.float32) * 21,
        "expert_1.layer_1.weight": np.ones((4, 4), dtype=np.float32) * 22,
    }

    def getter_fn(key):
      return tensors[key]

    hook_fn = None

    loader_fn = get_hf_loading_function(hf_keys, getter_fn, hook_fn, target_leaf, config)

    result = loader_fn()

    self.assertEqual(result.shape, (2, 2, 4, 4))
    np.testing.assert_allclose(result[0, 0], tensors["expert_0.layer_0.weight"])
    np.testing.assert_allclose(result[0, 1], tensors["expert_0.layer_1.weight"])
    np.testing.assert_allclose(result[1, 0], tensors["expert_1.layer_0.weight"])
    np.testing.assert_allclose(result[1, 1], tensors["expert_1.layer_1.weight"])

  @parameterized.product(
      layout=["single_axis", "expert_stack", "nested_scan"],
      spec=[(), ("x",)],
  )
  def test_get_hf_loading_function_accepts_short_spec(self, layout, spec):
    # A PartitionSpec may have fewer entries than the array rank; the rest are replicated.
    class MockConfig:

      def __init__(self):
        self.scan_layers = True
        self.param_scan_axis = 1

    tensors = {f"w{i}": np.full((4, 4), i, dtype=np.float32) for i in range(4)}
    mt_key = ""
    if layout == "single_axis":
      hf_keys = ["w0", "w1"]
      expected = np.stack([tensors["w0"], tensors["w1"]], axis=1)
    else:
      hf_keys = [["w0", "w1"], ["w2", "w3"]]
      expected = np.stack([np.stack([tensors[k] for k in row]) for row in hf_keys])
      if layout == "nested_scan":
        mt_key = "params-decoder-layers-local_layers-mlp-kernel"
        expected = np.moveaxis(expected, (0, 1), (1, 2))
    sharding = NamedSharding(self.mesh, PartitionSpec(*spec))
    target_leaf = jax.ShapeDtypeStruct(shape=expected.shape, dtype=np.float32, sharding=sharding)

    result = get_hf_loading_function(hf_keys, tensors.__getitem__, None, target_leaf, MockConfig(), mt_key)()

    np.testing.assert_array_equal(result, expected)
    self.assertEqual(result.sharding, sharding)

  @parameterized.named_parameters(
      ("single_key", ("a", "b"), (4, 8)),
      ("stacked", [("a", "b"), ("c", "d")], (4, 2, 8)),
  )
  def test_get_hf_loading_function_accepts_composite_hf_key(self, hf_keys, target_shape):
    # A tuple of HF keys is fetched together and fused into one leaf by the hook.
    class MockConfig:

      def __init__(self):
        self.scan_layers = True
        self.param_scan_axis = 1

    tensors = {k: np.full((4, 4), i, dtype=np.float32) for i, k in enumerate("abcd")}

    def concat(weights, target_shape):
      del target_shape
      return np.concatenate(weights, axis=-1)

    sharding = NamedSharding(self.mesh, PartitionSpec())
    target_leaf = jax.ShapeDtypeStruct(shape=target_shape, dtype=np.float32, sharding=sharding)

    result = get_hf_loading_function(hf_keys, tensors.__getitem__, concat, target_leaf, MockConfig())()

    self.assertEqual(result.shape, target_shape)
    np.testing.assert_array_equal(result[..., :4] if len(target_shape) == 2 else result[:, 0, :4], tensors["a"])
    np.testing.assert_array_equal(result[..., 4:] if len(target_shape) == 2 else result[:, 0, 4:], tensors["b"])

  def test_hook_gathers_weight_spanning_other_hosts(self):
    # A NumPy hook cannot read a weight with shards on other hosts; the loader gathers it and retries.
    def numpy_only_hook(weight, target_shape):
      del target_shape
      if isinstance(weight, jax.Array):
        raise RuntimeError("Fetching value for `jax.Array` that spans non-addressable devices is not possible.")
      return weight * 2

    weight = jnp.ones((4, 4), dtype=jnp.float32)
    target_leaf = jax.ShapeDtypeStruct(shape=(4, 4), dtype=np.float32, sharding=NamedSharding(self.mesh, PartitionSpec()))
    with (
        mock.patch.object(tensor_handling, "_spans_other_hosts", return_value=True),
        mock.patch.object(tensor_handling, "_gather_to_host", side_effect=np.asarray) as gather,
    ):
      result = get_hf_loading_function("w", {"w": weight}.__getitem__, numpy_only_hook, target_leaf, None)()

    gather.assert_called_once()
    np.testing.assert_array_equal(result, np.full((4, 4), 2, dtype=np.float32))

  def test_other_hook_error_on_weight_spanning_other_hosts_is_not_retried(self):
    # Only the non-addressable error starts the all-gather; any other error may come from one host alone.
    def out_of_memory_on_device(weight, target_shape):
      del target_shape
      if isinstance(weight, jax.Array):
        raise RuntimeError("RESOURCE_EXHAUSTED: Out of memory")
      return weight

    weight = jnp.ones((4, 4), dtype=jnp.float32)
    target_leaf = jax.ShapeDtypeStruct(shape=(4, 4), dtype=np.float32, sharding=NamedSharding(self.mesh, PartitionSpec()))
    load_fn = get_hf_loading_function("w", {"w": weight}.__getitem__, out_of_memory_on_device, target_leaf, None)
    with (
        mock.patch.object(tensor_handling, "_spans_other_hosts", return_value=True),
        mock.patch.object(tensor_handling, "_gather_to_host", side_effect=np.asarray) as gather,
        self.assertRaisesRegex(RuntimeError, "RESOURCE_EXHAUSTED"),
    ):
      load_fn()

    gather.assert_not_called()

  def test_host_array_is_placed_per_shard_on_multi_host(self):
    # A host result (e.g. after the gather fallback) must not go through jax.device_put, which all-gathers it
    # across hosts on device to compare the copies.
    host_array = np.arange(16, dtype=np.float32).reshape(4, 4)
    sharding = NamedSharding(self.mesh, PartitionSpec())
    with (
        mock.patch.object(type(sharding), "is_fully_addressable", new_callable=mock.PropertyMock, return_value=False),
        mock.patch.object(
            tensor_handling.jax, "make_array_from_callback", wraps=jax.make_array_from_callback
        ) as per_shard,
        mock.patch.object(tensor_handling.jax, "device_put", wraps=jax.device_put) as device_put,
    ):
      result = tensor_handling._device_put(host_array, sharding)  # pylint: disable=protected-access

    per_shard.assert_called_once()
    device_put.assert_not_called()
    np.testing.assert_array_equal(result, host_array)

  def test_hook_error_on_local_weight_is_raised(self):
    def failing_hook(weight, target_shape):
      raise RuntimeError("hook bug")

    target_leaf = jax.ShapeDtypeStruct(shape=(4, 4), dtype=np.float32, sharding=NamedSharding(self.mesh, PartitionSpec()))
    load_fn = get_hf_loading_function("w", {"w": jnp.ones((4, 4))}.__getitem__, failing_hook, target_leaf, None)
    with self.assertRaisesRegex(RuntimeError, "hook bug"):
      load_fn()

  def test_transform_reuses_hf_tensor_for_several_leaves(self):
    # gemma4 maps one HF tensor to two MaxText leaves, each hook taking one half.
    class MockConfig:

      def __init__(self):
        self.scan_layers = False

    hf_state = {"gate_up": np.arange(32, dtype=np.float32).reshape(4, 8)}
    expected = hf_state["gate_up"].copy()
    sharding = NamedSharding(self.mesh, PartitionSpec())
    leaf = jax.ShapeDtypeStruct(shape=(4, 4), dtype=np.float32, sharding=sharding)

    restored = load_dynamic.transform_hf_state_to_mt_state(
        hf_state,
        {"wi_0": leaf, "wi_1": leaf},
        {"params-wi_0": "gate_up", "params-wi_1": "gate_up"},
        {"params-wi_0": lambda x, shape: x[:, :4], "params-wi_1": lambda x, shape: x[:, 4:]},
        MockConfig(),
    )["params"]

    np.testing.assert_array_equal(restored["wi_0"], expected[:, :4])
    np.testing.assert_array_equal(restored["wi_1"], expected[:, 4:])
    self.assertEmpty(hf_state)

  def test_transform_loads_variable_collections(self):
    # DeepSeek maps the MoE gate bias and the hash-routing table into the MoEBiasVar and Tid2EidVar
    # collections, whose leaves the weights state holds without the collection name. DeepSeek-V3 also
    # maps the gate bias as a weight; the collection key is used, and stacks the layers along axis 0.
    class MockConfig:

      def __init__(self):
        self.scan_layers = True
        self.param_scan_axis = 1

    biases = [np.full((4,), i, dtype=np.float32) for i in range(3)]
    tid2eid = np.arange(6, dtype=np.int32).reshape(2, 3)
    hf_state = {f"layers.{i}.gate.bias": b for i, b in enumerate(biases)}
    hf_state["layers.0.gate.tid2eid"] = tid2eid
    sharding = NamedSharding(self.mesh, PartitionSpec())
    target = {
        "decoder": {
            "layers": {"gate": {"bias": jax.ShapeDtypeStruct((3, 4), np.float32, sharding=sharding)}},
            "layers_0": {"tid2eid": jax.ShapeDtypeStruct((2, 3), np.int32, sharding=sharding)},
        }
    }
    bias_keys = [f"layers.{i}.gate.bias" for i in range(3)]
    mapping = {
        "params-decoder-layers-gate-bias": bias_keys,
        "MoEBiasVar-decoder-layers-gate-bias": bias_keys,
        "Tid2EidVar-decoder-layers_0-tid2eid": "layers.0.gate.tid2eid",
    }

    restored = load_dynamic.transform_hf_state_to_mt_state(hf_state, target, mapping, {}, MockConfig())["params"]

    np.testing.assert_array_equal(restored["decoder"]["layers"]["gate"]["bias"], np.stack(biases))
    np.testing.assert_array_equal(restored["decoder"]["layers_0"]["tid2eid"], tid2eid)
    self.assertEmpty(hf_state)

  @parameterized.named_parameters(
      ("single_key", "gate_up", (4, 8)),
      ("stacked", ["gate_up_0", "gate_up_1"], (4, 2, 8)),
  )
  def test_transform_splits_composite_mt_key(self, hf_source, leaf_shape):
    # A tuple of MaxText keys gets one HF tensor that the hook splits along a new last axis.
    class MockConfig:

      def __init__(self):
        self.scan_layers = True
        self.param_scan_axis = 1

    hf_keys = [hf_source] if isinstance(hf_source, str) else hf_source
    hf_state = {k: np.arange(64, dtype=np.float32).reshape(4, 16) + 100 * i for i, k in enumerate(hf_keys)}
    expected = {k: v.copy() for k, v in hf_state.items()}

    def split(weight, target_shape):
      self.assertEqual(target_shape, [leaf_shape[:1] + leaf_shape[-1:]] * 2)
      return np.stack([weight[:, :8], weight[:, 8:]], axis=-1)

    sharding = NamedSharding(self.mesh, PartitionSpec())
    leaf = jax.ShapeDtypeStruct(shape=leaf_shape, dtype=np.float32, sharding=sharding)
    target_tree = {"mlp": {"wi_0": leaf, "wi_1": leaf}}
    mt_key = ("params-mlp-wi_0", "params-mlp-wi_1")

    restored = load_dynamic.transform_hf_state_to_mt_state(
        hf_state, target_tree, {mt_key: hf_source}, {mt_key: split}, MockConfig()
    )["params"]["mlp"]

    for i, k in enumerate(hf_keys):
      index = (Ellipsis,) if isinstance(hf_source, str) else (slice(None), i)
      np.testing.assert_array_equal(restored["wi_0"][index], expected[k][:, :8])
      np.testing.assert_array_equal(restored["wi_1"][index], expected[k][:, 8:])
    self.assertEqual(restored["wi_0"].sharding, sharding)

  @parameterized.named_parameters(
      ("single_axis", ["gate_up_0", "gate_up_1", "gate_up_2"], (4, 3, 8)),
      ("multi_axis", [["gate_up_0", "gate_up_1"], ["gate_up_2", "gate_up_3"]], (2, 2, 4, 8)),
  )
  def test_stacked_composite_leaves_are_stacked_separately(self, hf_source, leaf_shape):
    # A stacked composite key is split slice by slice and each leaf is stacked on its own: no stacked tensor with
    # the composite's last axis is ever built, and the leaves match splitting the stacked composite.
    class MockConfig:

      def __init__(self):
        self.scan_layers = True
        self.param_scan_axis = 1

    flat_keys = [k for row in hf_source for k in (row if isinstance(row, list) else [row])]
    hf_state = {
        k: jax.device_put(np.arange(64, dtype=np.float32).reshape(4, 16) + 100 * i) for i, k in enumerate(flat_keys)
    }
    hf_arrays = list(hf_state.values())
    expected = {k: np.asarray(v) for k, v in hf_state.items()}
    composite_shapes = []

    def split(weight, target_shape):
      del target_shape
      out = jnp.stack([weight[:, :8], weight[:, 8:]], axis=-1)
      composite_shapes.append(out.shape)
      return out

    sharding = NamedSharding(self.mesh, PartitionSpec())
    wi_1_mesh = Mesh(np.array(jax.devices()[: min(2, jax.device_count())]), axis_names=("x",))
    wi_1_sharding = NamedSharding(wi_1_mesh, PartitionSpec("x"))
    target_tree = {
        "mlp": {
            "wi_0": jax.ShapeDtypeStruct(shape=leaf_shape, dtype=np.float32, sharding=sharding),
            "wi_1": jax.ShapeDtypeStruct(shape=leaf_shape, dtype=np.float32, sharding=wi_1_sharding),
        }
    }
    mt_key = ("params-mlp-wi_0", "params-mlp-wi_1")

    with mock.patch.object(
        tensor_handling,
        "_binary_chunked_stack",
        wraps=tensor_handling._binary_chunked_stack,  # pylint: disable=protected-access
    ) as stack:
      restored = load_dynamic.transform_hf_state_to_mt_state(
          hf_state, target_tree, {mt_key: hf_source}, {mt_key: split}, MockConfig()
      )["params"]["mlp"]

    # The hook still sees one HF slice at a time (4 x 8 leaves stacked on a last axis of 2) ...
    self.assertEqual(set(composite_shapes), {(4, 8, 2)})
    # ... but nothing stacks tensors that still have that axis.
    for call in stack.call_args_list:
      self.assertTrue(all(t.shape[-1] != 2 for t in call.args[0]))
    for i, k in enumerate(flat_keys):
      # Multi-axis: (outer, inner) leading axes; single-axis: the scan axis 1.
      index = divmod(i, leaf_shape[1]) if len(leaf_shape) == 4 else (slice(None), i)
      np.testing.assert_array_equal(restored["wi_0"][index], expected[k][:, :8])
      np.testing.assert_array_equal(restored["wi_1"][index], expected[k][:, 8:])
    self.assertEqual(restored["wi_0"].sharding, sharding)
    self.assertEqual(restored["wi_1"].sharding, wi_1_sharding)
    self.assertEmpty(hf_state)
    self.assertTrue(all(a.is_deleted() for a in hf_arrays))

  @parameterized.named_parameters(
      ("unscanned", False, "gate_up.weight", (4, 8)),
      ("scanned_single_axis", True, ["gate_up_0", "gate_up_1", "gate_up_2"], (4, 3, 8)),
      ("scanned_multi_axis", True, [["gate_up_0", "gate_up_1"], ["gate_up_2", "gate_up_3"]], (2, 2, 4, 8)),
  )
  def test_unscanned_composite_and_streaming_parity(self, scan_layers, hf_source, leaf_shape):
    # Unscanned composites keep the load-then-split path (composite_target_leaf), and transform_hf_state_to_mt_state
    # matches hf_streaming_load bit-for-bit across unscanned and scanned composite mappings.
    config = mock.Mock(scan_layers=scan_layers, param_scan_axis=1)
    if isinstance(hf_source, str):
      flat_keys = [hf_source]
    else:
      flat_keys = [k for row in hf_source for k in (row if isinstance(row, list) else [row])]
    np_tensors = {k: np.arange(64, dtype=np.float32).reshape(4, 16) + 100 * i for i, k in enumerate(flat_keys)}
    hf_state = {k: jax.device_put(v) for k, v in np_tensors.items()}
    hf_arrays = list(hf_state.values())

    def split(weight, target_shape):
      self.assertEqual(target_shape, [(4, 8), (4, 8)])
      return jnp.stack([weight[:, :8], weight[:, 8:]], axis=-1)

    sharding = NamedSharding(self.mesh, PartitionSpec())
    wi_1_mesh = Mesh(np.array(jax.devices()[: min(2, jax.device_count())]), axis_names=("x",))
    wi_1_sharding = NamedSharding(wi_1_mesh, PartitionSpec("x"))
    target_tree = {
        "mlp": {
            "wi_0": jax.ShapeDtypeStruct(shape=leaf_shape, dtype=np.float32, sharding=sharding),
            "wi_1": jax.ShapeDtypeStruct(shape=leaf_shape, dtype=np.float32, sharding=wi_1_sharding),
        }
    }
    mt_key = ("params-mlp-wi_0", "params-mlp-wi_1")
    param_map = {mt_key: hf_source}
    hook_map = {mt_key: split}

    with mock.patch.object(
        tensor_handling, "composite_target_leaf", wraps=tensor_handling.composite_target_leaf
    ) as composite_leaf:
      restored = load_dynamic.transform_hf_state_to_mt_state(hf_state, target_tree, param_map, hook_map, config)[
          "params"
      ]["mlp"]

    self.assertEqual(composite_leaf.call_count, 0 if scan_layers else 1)
    self.assertEmpty(hf_state)
    self.assertTrue(all(a.is_deleted() for a in hf_arrays))
    self.assertFalse(restored["wi_0"].is_deleted())
    self.assertFalse(restored["wi_1"].is_deleted())
    self.assertEqual(restored["wi_0"].sharding, sharding)
    self.assertEqual(restored["wi_1"].sharding, wi_1_sharding)
    if isinstance(hf_source, str):
      np.testing.assert_array_equal(restored["wi_0"], np_tensors[hf_source][:, :8])
      np.testing.assert_array_equal(restored["wi_1"], np_tensors[hf_source][:, 8:])

    ckpt_dir = self.create_tempdir().full_path
    safetensors.numpy.save_file(np_tensors, os.path.join(ckpt_dir, "model.safetensors"))
    streamed = hf_streaming_load.load_hf_params_streaming(
        ckpt_dir, target_tree, param_map, hook_map, config, min_bytes_to_split=0
    )["params"]["mlp"]

    for leaf_name in ("wi_0", "wi_1"):
      self.assertEqual(streamed[leaf_name].sharding, restored[leaf_name].sharding)
      np.testing.assert_array_equal(np.asarray(streamed[leaf_name]), np.asarray(restored[leaf_name]))

  def test_transform_hf_state_keeps_shared_buffer(self):
    # A zero-copy jax.device_put of an HF tensor already in the target sharding returns an array on the same buffer;
    # freeing popped HF tensors must not delete the restored weight.
    sharding = NamedSharding(self.mesh, PartitionSpec("x"))
    expected = np.arange(16, dtype=np.float32).reshape(4, 4)
    hf_tensor = jax.device_put(expected, sharding)
    src_pointers = tensor_handling._buffer_pointers(hf_tensor)  # pylint: disable=protected-access
    hf_state = {"w": hf_tensor}
    target_tree = {"w": jax.ShapeDtypeStruct(shape=(4, 4), dtype=np.float32, sharding=sharding)}

    restored = load_dynamic.transform_hf_state_to_mt_state(
        hf_state, target_tree, {"params-w": "w"}, {}, mock.Mock(scan_layers=False)
    )["params"]["w"]

    self.assertEmpty(hf_state)
    self.assertFalse(restored.is_deleted())
    self.assertEqual(tensor_handling._buffer_pointers(restored), src_pointers)  # pylint: disable=protected-access
    self.assertEqual(restored.sharding, sharding)
    np.testing.assert_array_equal(restored, expected)

  @parameterized.named_parameters(
      ("no_hook_composite_first", False, True),
      ("no_hook_leaf_first", False, False),
      ("identity_hook_composite_first", True, True),
      ("identity_hook_leaf_first", True, False),
  )
  def test_unscanned_composite_preserves_retained_and_frees_consumed_buffer(self, use_identity_hook, composite_first):
    # Placing an unhooked/identity-hooked HF tensor onto a distinct Mesh with the same shard layout wraps the same
    # device buffer in a new jax.Array (`loaded is not hf_tensor`). Splitting an unscanned composite must keep that
    # buffer alive when another MaxText leaf still shares the HF key, and free `loaded` when it was the sole consumer.
    read_mesh = Mesh(np.array(jax.devices()[:1]), axis_names=("process",))
    read_sharding = NamedSharding(read_mesh, PartitionSpec("process", None, None))
    leaf_sharding = NamedSharding(self.mesh, PartitionSpec("x", None))
    other_sharding = NamedSharding(self.mesh, PartitionSpec("x", None, None))
    expected = np.arange(32, dtype=np.float32).reshape(4, 4, 2)
    mt_key = ("params-wi_0", "params-wi_1")
    hook_map = {mt_key: lambda w, shape: w} if use_identity_hook else {}
    config = mock.Mock(scan_layers=False)

    hf_shared = jax.device_put(expected, read_sharding)
    hf_state = {"w": hf_shared}
    param_map = {mt_key: "w", "params-other": "w"} if composite_first else {"params-other": "w", mt_key: "w"}
    target_tree = {
        "wi_0": jax.ShapeDtypeStruct(shape=(4, 4), dtype=np.float32, sharding=leaf_sharding),
        "wi_1": jax.ShapeDtypeStruct(shape=(4, 4), dtype=np.float32, sharding=leaf_sharding),
        "other": jax.ShapeDtypeStruct(shape=(4, 4, 2), dtype=np.float32, sharding=other_sharding),
    }

    restored = load_dynamic.transform_hf_state_to_mt_state(hf_state, target_tree, param_map, hook_map, config)["params"]

    self.assertEmpty(hf_state)
    self.assertFalse(restored["wi_0"].is_deleted())
    self.assertFalse(restored["wi_1"].is_deleted())
    self.assertFalse(restored["other"].is_deleted())
    np.testing.assert_array_equal(restored["wi_0"], expected[..., 0])
    np.testing.assert_array_equal(restored["wi_1"], expected[..., 1])
    np.testing.assert_array_equal(restored["other"], expected)

    if not composite_first:
      return

    hf_single = jax.device_put(expected, read_sharding)
    hf_state_single = {"w": hf_single}
    seen_loaded = []
    real_split_parts = tensor_handling._split_parts  # pylint: disable=protected-access

    def spy_split_parts(tensor, num_parts, keep=()):
      seen_loaded.append(tensor)
      return real_split_parts(tensor, num_parts, keep)

    with mock.patch.object(tensor_handling, "_split_parts", side_effect=spy_split_parts):
      restored_single = load_dynamic.transform_hf_state_to_mt_state(
          hf_state_single,
          {"wi_0": target_tree["wi_0"], "wi_1": target_tree["wi_1"]},
          {mt_key: "w"},
          hook_map,
          config,
      )["params"]

    self.assertEmpty(hf_state_single)
    self.assertLen(seen_loaded, 1)
    self.assertIsNot(seen_loaded[0], hf_single)
    self.assertTrue(seen_loaded[0].is_deleted())
    self.assertTrue(hf_single.is_deleted())
    np.testing.assert_array_equal(restored_single["wi_0"], expected[..., 0])
    np.testing.assert_array_equal(restored_single["wi_1"], expected[..., 1])

  @parameterized.named_parameters(
      ("single_axis", ["w0", "w1", "w2"], (4, 3, 4)),
      ("multi_axis", [["w0", "w1"], ["w2", "w3"]], (2, 2, 4, 4)),
  )
  def test_stacked_same_shape_reshape_hook_preserves_slices_until_stacked(self, hf_source, target_shape):
    # A same-shape `w.reshape(shape)` hook (e.g. gemma4 scanned norm scales) returns `w` without copying; slice 1's
    # hook must not delete slice 0's buffer before stacking, and all popped slices (even with an unmatched mapping
    # entry sharing `w0`) must be freed once the stacked weight is built.
    config = mock.Mock(scan_layers=True, param_scan_axis=1)
    flat_keys = [k for row in hf_source for k in (row if isinstance(row, list) else [row])]
    np_tensors = {k: np.arange(16, dtype=np.float32).reshape(4, 4) + 10 * i for i, k in enumerate(flat_keys)}
    read_sharding = NamedSharding(Mesh(np.array(jax.devices()[:1]), axis_names=("process",)), PartitionSpec("process"))
    hf_state = {k: jax.device_put(v, read_sharding) for k, v in np_tensors.items()}
    hf_arrays = list(hf_state.values())
    sharding = NamedSharding(self.mesh, PartitionSpec(*([None] * len(target_shape))))
    target_tree = {"scale": jax.ShapeDtypeStruct(shape=target_shape, dtype=np.float32, sharding=sharding)}
    param_map = {"params-scale": hf_source, "params-unmatched": flat_keys[0]}
    hook_map = {"params-scale": lambda w, shape: w.reshape(shape)}

    restored = load_dynamic.transform_hf_state_to_mt_state(hf_state, target_tree, param_map, hook_map, config)["params"][
        "scale"
    ]

    self.assertEmpty(hf_state)
    self.assertTrue(all(a.is_deleted() for a in hf_arrays))
    self.assertFalse(restored.is_deleted())
    for i, k in enumerate(flat_keys):
      index = divmod(i, target_shape[1]) if len(target_shape) == 4 else (slice(None), i)
      np.testing.assert_array_equal(restored[index], np_tensors[k])

  @parameterized.named_parameters(("tuple_first", True), ("leaf_first", False))
  def test_tuple_hf_source_preserves_shared_buffer(self, tuple_first):
    # A tuple HF source `("w", "scale")` whose hook returns a zero-copy view of `"w"` shares `"w"`'s buffer with any
    # other leaf reading `"w"`, while `"scale"` is freed once consumed.
    read_sharding = NamedSharding(Mesh(np.array(jax.devices()[:1]), axis_names=("process",)), PartitionSpec("process"))
    dst_sharding = NamedSharding(self.mesh, PartitionSpec("x"))
    expected = np.arange(16, dtype=np.float32).reshape(4, 4)
    hf_w = jax.device_put(expected, read_sharding)
    hf_scale = jax.device_put(np.ones((4, 1), dtype=np.float32), read_sharding)
    hf_state = {"w": hf_w, "scale": hf_scale}
    entries = [("params-a", ("w", "scale")), ("params-b", "w")]
    param_map = dict(entries if tuple_first else reversed(entries))
    hook_map = {"params-a": lambda raw, shape: jax.device_put(raw[0], dst_sharding), "params-b": lambda w, shape: w * 2}
    target_tree = {
        "a": jax.ShapeDtypeStruct(shape=(4, 4), dtype=np.float32, sharding=dst_sharding),
        "b": jax.ShapeDtypeStruct(shape=(4, 4), dtype=np.float32, sharding=dst_sharding),
    }

    restored = load_dynamic.transform_hf_state_to_mt_state(
        hf_state, target_tree, param_map, hook_map, mock.Mock(scan_layers=False)
    )["params"]

    self.assertEmpty(hf_state)
    self.assertTrue(hf_scale.is_deleted())
    self.assertFalse(restored["a"].is_deleted())
    self.assertFalse(restored["b"].is_deleted())
    np.testing.assert_array_equal(restored["a"], expected)
    np.testing.assert_array_equal(restored["b"], expected * 2)

  def test_delete_inputs_ignores_deleted_results(self):
    # Already-deleted arrays in `results` (e.g. a popped HF tensor passed in `keep`) must be skipped before
    # `jax.block_until_ready`, while live results still protect shared buffers and non-aliasing inputs are freed.
    read_sharding = NamedSharding(Mesh(np.array(jax.devices()[:1]), axis_names=("d",)), PartitionSpec("d"))
    dst_sharding = NamedSharding(self.mesh, PartitionSpec("x"))
    deleted_result = jax.device_put(np.ones((4,), dtype=np.float32), dst_sharding)
    deleted_result.delete()
    live_result = jax.device_put(np.arange(4, dtype=np.float32), dst_sharding)
    shared_input = jax.device_put(live_result, read_sharding)
    copied_input = jax.device_put(np.zeros((4,), dtype=np.float32), dst_sharding)

    tensor_handling._delete_inputs([deleted_result, live_result], [copied_input, shared_input])  # pylint: disable=protected-access

    self.assertTrue(copied_input.is_deleted())
    self.assertFalse(shared_input.is_deleted())
    self.assertFalse(live_result.is_deleted())

  @parameterized.named_parameters(("small", 1 << 30), ("no_unsharded_axis", 0))
  def test_reshard_early_return_deletes_copied_input(self, limit):
    if jax.device_count() < 2:
      self.skipTest("Needs 2 devices (e.g. XLA_FLAGS=--xla_force_host_platform_device_count=2).")
    expected = np.arange(8, dtype=np.float32)
    src = jax.device_put(expected, NamedSharding(self.mesh, PartitionSpec()))
    dst_sharding = NamedSharding(Mesh(np.array(jax.devices()[:2]), axis_names=("x",)), PartitionSpec("x"))

    with mock.patch.object(tensor_handling, "_MAX_RESHARD_BYTES", limit):
      result = tensor_handling._reshard(src, dst_sharding, delete_input=True)  # pylint: disable=protected-access

    self.assertTrue(src.is_deleted())
    self.assertFalse(result.is_deleted())
    self.assertEqual(result.sharding, dst_sharding)
    np.testing.assert_array_equal(result, expected)

  @parameterized.named_parameters(("one", 1), ("two", 2), ("three", 3), ("seven", 7), ("eight", 8))
  def test_pieces_are_concatenated_in_pairs(self, num_pieces):
    # One jitted concatenate of many pieces can take several times its result in XLA temporaries, so the pieces of a
    # reshard are joined two at a time and each pair's inputs (and intermediate pair outputs) are eagerly freed.
    sharding = NamedSharding(self.mesh, PartitionSpec(None, "x"))
    pieces = [jax.device_put(np.full((2, 4), i, dtype=np.float32), sharding) for i in range(num_pieces)]
    expected = np.concatenate([np.asarray(p) for p in pieces], axis=0)
    real_fn = tensor_handling._concatenate_fn  # pylint: disable=protected-access
    arities = []
    pair_outputs = []

    def counting_fn(axis, shard):
      fn = real_fn(axis, shard)

      def wrapped(*args):
        arities.append(len(args))
        out = fn(*args)
        pair_outputs.append(out)
        return out

      return wrapped

    with mock.patch.object(tensor_handling, "_concatenate_fn", side_effect=counting_fn):
      result = tensor_handling._concatenate_pieces(pieces, 0, sharding)  # pylint: disable=protected-access

    np.testing.assert_array_equal(result, expected)
    self.assertEqual(result.sharding, sharding)
    self.assertLen(arities, num_pieces - 1)
    self.assertTrue(all(a == 2 for a in arities))
    self.assertFalse(result.is_deleted())
    if num_pieces == 1:
      self.assertFalse(pieces[0].is_deleted())
    else:
      self.assertTrue(all(p.is_deleted() for p in pieces))
      self.assertIs(pair_outputs[-1], result)
      self.assertTrue(all(out.is_deleted() for out in pair_outputs[:-1]))

  @parameterized.named_parameters(
      # Tensors split over all devices: one reshard of the whole stack. Host tensors: one per tensor, per inner
      # stack and of the whole.
      ("single_axis_on_device", ["w0", "w1"], True, 1),
      ("single_axis_on_host", ["w0", "w1"], False, 3),
      ("multi_axis_on_device", [["w0", "w1"], ["w2", "w3"]], True, 1),
      ("multi_axis_on_host", [["w0", "w1"], ["w2", "w3"]], False, 7),
  )
  def test_tensors_split_over_all_devices_are_resharded_once(self, hf_keys, on_device, num_device_puts):
    # A tensor split over all devices is stacked as read, inner stacks included, and only the whole stack is
    # resharded. A host tensor is still placed one by one.
    class MockConfig:

      def __init__(self):
        self.scan_layers = True
        self.param_scan_axis = 0

    devices = jax.devices()
    tensors = {f"w{i}": np.full((len(devices), 4), i, dtype=np.float32) for i in range(4)}
    expected = np.array([[tensors[k] for k in row] if isinstance(row, list) else tensors[row] for row in hf_keys])
    if on_device:
      read_sharding = NamedSharding(Mesh(np.array(devices), ("d",)), PartitionSpec("d"))
      tensors = {k: jax.device_put(v, read_sharding) for k, v in tensors.items()}
    target_sharding = NamedSharding(self.mesh, PartitionSpec(*[None] * expected.ndim))
    target_leaf = jax.ShapeDtypeStruct(expected.shape, np.float32, sharding=target_sharding)

    with mock.patch.object(jax, "device_put", wraps=jax.device_put) as device_put:
      result = get_hf_loading_function(hf_keys, tensors.__getitem__, None, target_leaf, MockConfig())()

    np.testing.assert_array_equal(result, expected)
    self.assertEqual(device_put.call_count, num_device_puts)

  def test_expert_stacks_are_not_copied_across_the_expert_axis(self):
    # MoE weights stack (experts, layers, ...) from tensors split over all devices. The inner stack of each expert
    # stays as read: placed with the target's sharding of its own axes only, it would be copied on every device of
    # the expert axis (16 times its final size per device with ici_expert_parallelism=16).
    if jax.device_count() < 4 or jax.device_count() % 2:
      self.skipTest("Needs an even number (>= 4) of devices for an fsdp x expert mesh.")

    class MockConfig:

      def __init__(self):
        self.scan_layers = True
        self.param_scan_axis = 1

    n = jax.device_count()
    devices = np.array(jax.devices())
    read_sharding = NamedSharding(Mesh(devices, ("d",)), PartitionSpec("d"))
    num_experts, num_layers, embed = n // 2, 2, 4
    rng = np.random.RandomState(0)
    host = {f"e{e}.l{l}": rng.randn(n, embed).astype(np.float32) for e in range(num_experts) for l in range(num_layers)}
    hf_keys = [[f"e{e}.l{l}" for l in range(num_layers)] for e in range(num_experts)]
    expected = np.stack([np.stack([host[k].T for k in row]) for row in hf_keys])
    tensors = {k: jax.device_put(v, read_sharding) for k, v in host.items()}
    mesh = Mesh(devices.reshape(2, n // 2), ("fsdp", "expert"))
    target_leaf = jax.ShapeDtypeStruct(
        expected.shape, np.float32, sharding=NamedSharding(mesh, PartitionSpec("expert", None, "fsdp", None))
    )

    def transpose(weight, target_shape):
      del target_shape
      return weight.T

    with mock.patch.object(jax, "device_put", wraps=jax.device_put) as device_put:
      result = get_hf_loading_function(hf_keys, tensors.__getitem__, transpose, target_leaf, MockConfig())()

    np.testing.assert_array_equal(result, expected)
    self.assertEqual(result.sharding, target_leaf.sharding)
    self.assertEqual(device_put.call_count, 1)

  @parameterized.named_parameters(
      # (8, 4) float32 is 128 bytes: with a 64-byte limit it moves in 2 slices along the axis the target leaves whole.
      ("split_axis_0", PartitionSpec("x", None), 64, 2),
      ("replicated", PartitionSpec(None, None), 64, 2),
      ("small", PartitionSpec("x", None), 1 << 30, 1),
  )
  def test_large_array_is_resharded_in_slices(self, spec, limit, num_device_puts):
    # Between two device orders, XLA can reshard by gathering the whole array on every device; slices bound that copy.
    array = jax.device_put(np.arange(32, dtype=np.float32).reshape(8, 4))
    sharding = NamedSharding(self.mesh, spec)

    with (
        mock.patch.object(tensor_handling, "_MAX_RESHARD_BYTES", limit),
        mock.patch.object(jax, "device_put", wraps=jax.device_put) as device_put,
    ):
      result = tensor_handling._reshard(array, sharding)  # pylint: disable=protected-access

    np.testing.assert_array_equal(result, np.arange(32, dtype=np.float32).reshape(8, 4))
    self.assertEqual(result.sharding, sharding)
    self.assertEqual(device_put.call_count, num_device_puts)

  @parameterized.named_parameters(
      # The byte limit alone gives slices of 2 * rows_per_shard * n + 1 rows, which the n source shards do not divide.
      ("multiple_of_rows_per_shard", 4),
      # Fewer rows than `_RESHARD_ROWS_PER_SHARD_MULTIPLE` per shard fit: the slices still divide over the shards.
      ("multiple_of_shards_only", 1),
  )
  def test_reshard_slices_divide_evenly_over_the_source_shards(self, rows_per_shard):
    n = jax.device_count()
    if n < 2:
      self.skipTest("Needs at least 2 devices.")
    devices = np.array(jax.devices())
    rows = 2 * rows_per_shard * n
    host = np.arange(3 * rows * n, dtype=np.float32).reshape(3 * rows, n)
    array = jax.device_put(host, NamedSharding(Mesh(devices, ("d",)), PartitionSpec("d")))
    sharding = NamedSharding(Mesh(devices, ("x",)), PartitionSpec(None, "x"))

    with (
        mock.patch.object(tensor_handling, "_MAX_RESHARD_BYTES", (rows + 1) * host[0].nbytes),
        mock.patch.object(tensor_handling, "_RESHARD_ROWS_PER_SHARD_MULTIPLE", 4),
        mock.patch.object(jax, "device_put", wraps=jax.device_put) as device_put,
    ):
      result = tensor_handling._reshard(array, sharding)  # pylint: disable=protected-access

    np.testing.assert_array_equal(result, host)
    self.assertEqual(result.sharding, sharding)
    slices = [call.args[0] for call in device_put.call_args_list]
    self.assertEqual([s.shape[0] for s in slices], [rows] * 3)
    for s in slices:
      # A slice the shards do not divide is copied to every device before it is placed.
      self.assertFalse(s.sharding.is_fully_replicated)

  def test_reshard_compiles_one_slice_program_for_an_unsplit_axis(self):
    n = jax.device_count()
    if n < 2:
      self.skipTest("Needs at least 2 devices.")
    devices = np.array(jax.devices())
    # 7 layers of (n, n), split along the last axis; the target splits axis 1, so the layers are sliced.
    host = np.arange(7 * n * n, dtype=np.float32).reshape(7, n, n)
    array = jax.device_put(host, NamedSharding(Mesh(devices, ("d",)), PartitionSpec(None, None, "d")))
    sharding = NamedSharding(Mesh(devices[::-1], ("x",)), PartitionSpec(None, "x", None))
    tensor_handling._slice_fn.cache_clear()  # pylint: disable=protected-access

    with (
        mock.patch.object(tensor_handling, "_MAX_RESHARD_BYTES", 2 * host[0].nbytes),
        mock.patch.object(jax.lax, "slice_in_dim", wraps=jax.lax.slice_in_dim) as slice_in_dim,
        mock.patch.object(jax, "device_put", wraps=jax.device_put) as device_put,
    ):
      result = tensor_handling._reshard(array, sharding, delete_input=True)  # pylint: disable=protected-access

    self.assertTrue(array.is_deleted())
    self.assertFalse(result.is_deleted())
    np.testing.assert_array_equal(result, host)
    self.assertEqual(result.sharding, sharding)
    slices = [call.args[0] for call in device_put.call_args_list]
    self.assertEqual([s.shape[0] for s in slices], [2, 2, 2, 1])
    for s in slices:
      self.assertFalse(s.sharding.is_fully_replicated)
    # The start of a slice is an argument: one program for the three slices of 2 layers, one for the last layer.
    slice_in_dim.assert_not_called()
    self.assertEqual(tensor_handling._slice_fn.cache_info().currsize, 2)  # pylint: disable=protected-access,no-value-for-parameter

  @parameterized.named_parameters(
      ("single_key", "w0", (4, 4)),
      ("single_axis_stack", ["w0", "w1"], (2, 4, 4)),
      ("multi_axis_stack", [["w0", "w1"], ["w2", "w3"]], (2, 2, 4, 4)),
  )
  def test_get_hf_loading_function_returns_target_dtype(self, hf_keys, target_shape):
    # HF checkpoints are usually bf16; every case must return the target dtype (float32 here).
    class MockConfig:

      def __init__(self):
        self.scan_layers = True
        self.param_scan_axis = 0

    tensors = {f"w{i}": np.full((4, 4), i + 0.5, dtype=jnp.bfloat16) for i in range(4)}
    # The stacked cases index the spec by axis, so give it one entry per axis, as MaxText does.
    target_leaf = jax.ShapeDtypeStruct(
        shape=target_shape,
        dtype=np.float32,
        sharding=NamedSharding(self.mesh, PartitionSpec(*([None] * len(target_shape)))),
    )

    result = get_hf_loading_function(hf_keys, tensors.__getitem__, None, target_leaf, MockConfig())()

    self.assertEqual(result.shape, target_shape)
    self.assertEqual(result.dtype, np.float32)
    self.assertEqual(result.sharding, target_leaf.sharding)
    first_slice = result[(0,) * (len(target_shape) - 2)]
    np.testing.assert_array_equal(first_slice, tensors["w0"].astype(np.float32))

  @parameterized.named_parameters(
      ("sliced", 40, 4),  # 10 rows of 12 bytes, 3 rows per slice: slices of 3, 3, 3 and 1 rows.
      ("whole", 1000, 1),
  )
  def test_gather_in_slices_bounds_each_gather(self, max_bytes, num_gathers):
    weight = jnp.arange(30, dtype=jnp.float32).reshape(10, 3)
    gathered = []

    def gather_fn(piece):
      gathered.append(piece.nbytes)
      return np.asarray(piece)

    result = _gather_in_slices(weight, gather_fn, max_bytes=max_bytes)

    np.testing.assert_array_equal(result, np.asarray(weight))
    self.assertLen(gathered, num_gathers)
    self.assertLessEqual(max(gathered), max(max_bytes, 12))

  def test_get_hf_loading_function_without_hf_key_uses_hook(self):
    # A leaf with no HF tensor (None key, e.g. DeepSeek-V4 mHC norm scales) is built by its hook alone.
    class MockConfig:

      def __init__(self):
        self.scan_layers = True
        self.param_scan_axis = 0

    def getter(key):
      raise AssertionError(f"No HF tensor should be read, got {key}.")

    target_leaf = jax.ShapeDtypeStruct(
        shape=(4,), dtype=np.float32, sharding=NamedSharding(self.mesh, PartitionSpec(None))
    )

    def ones_hook(weight, target_shape):
      del weight
      return np.ones(target_shape, dtype=np.float32)

    result = get_hf_loading_function(None, getter, ones_hook, target_leaf, MockConfig())()

    np.testing.assert_array_equal(result, np.ones(4, dtype=np.float32))
    self.assertEqual(result.sharding, target_leaf.sharding)


class CheckpointQuantizationConfigTest(parameterized.TestCase):
  """safetensors_dynamic takes `quantization_config` from the checkpoint's own config.json."""

  def _write(self, config):
    directory = self.create_tempdir().full_path
    with open(os.path.join(directory, "config.json"), "w", encoding="utf-8") as f:
      f.write(config if isinstance(config, str) else json.dumps(config))
    return directory

  @parameterized.named_parameters(
      ("top_level", {"quantization_config": {"weight_block_size": [128, 128]}}, {"weight_block_size": [128, 128]}),
      ("in_text_config", {"text_config": {"quantization_config": {"fmt": "e4m3"}}}, {"fmt": "e4m3"}),
      ("explicit_empty", {"quantization_config": {}}, {}),
      ("none", {"hidden_size": 8}, "not quantized"),
      ("null", {"quantization_config": None}, "not quantized"),
      ("null_text_config", {"text_config": None}, "not quantized"),
  )
  def test_reads_config_json(self, config, want):
    got = load_dynamic._checkpoint_quantization_config(self._write(config))  # pylint: disable=protected-access
    self.assertEqual(got, want)

  def test_no_config_json_is_unknown(self):
    self.assertIsNone(load_dynamic._checkpoint_quantization_config(self.create_tempdir().full_path))  # pylint: disable=protected-access

  def test_unreadable_config_json_raises(self):
    """A host must not quietly fall back to the stock config while the others read the checkpoint's."""
    with self.assertRaises(json.JSONDecodeError):
      load_dynamic._checkpoint_quantization_config(self._write("{not json"))  # pylint: disable=protected-access

  def test_unquantized_checkpoint_drops_the_stock_config(self):
    """Hooks read `config.get("quantization_config", {})`, so the key must go, not become None."""
    seen = {}

    def mapping(hf_config, maxtext_config, scan_layers=False):
      del maxtext_config, scan_layers
      seen["config"] = hf_config
      return {}

    def hooks(hf_config, maxtext_config, scan_layers=False, saving_to_hf=False):
      del maxtext_config, scan_layers, saving_to_hf
      block = hf_config.get("quantization_config", {}).get("weight_block_size", 128)
      text_block = hf_config["text_config"].get("quantization_config", {}).get("weight_block_size", 128)
      return {"block": block, "text_block": text_block}

    stock = {"quantization_config": {"weight_block_size": [64, 64]}, "text_config": {"quantization_config": {}}}
    model = "fake-model-for-quantization-config-test"
    with (
        mock.patch.dict(load_dynamic.HF_MODEL_CONFIGS, {model: mock.Mock(to_dict=lambda: json.loads(json.dumps(stock)))}),
        mock.patch.dict(load_dynamic.param_mapping.PARAM_MAPPING, {model: mapping}),
        mock.patch.dict(load_dynamic.param_mapping.HOOK_FNS, {model: hooks}),
    ):
      config = mock.Mock(model_name=model, scan_layers=True)
      _, got = load_dynamic.get_hf_config_and_mappings(config, self._write({"hidden_size": 8}))
      self.assertEqual(got, {"block": 128, "text_block": 128})
      self.assertNotIn("quantization_config", seen["config"])
      _, got = load_dynamic.get_hf_config_and_mappings(config, self.create_tempdir().full_path)
      self.assertEqual(got["block"], [64, 64])  # No config.json: the stock config stays.


class LoadDynamicTest(parameterized.TestCase):
  """Tests for cache downloads and dynamic loading of safetensors."""

  @parameterized.parameters(True, False)
  def test_hub_cache_copies_config_json(self, has_config):
    fs = mock.Mock()
    fs.glob.return_value = ["org/model/model-1.safetensors", "org/model/model-2.safetensors"]
    fs.exists.return_value = has_config
    files = load_dynamic._hub_files_to_cache(fs, "org/model")  # pylint: disable=protected-access
    want = ["org/model/model-1.safetensors", "org/model/model-2.safetensors"]
    self.assertEqual(files, want + (["org/model/config.json"] if has_config else []))

  @mock.patch("huggingface_hub.HfFileSystem")
  @mock.patch.object(load_dynamic.storage, "Client")
  def test_build_gcs_cache_worker_cache_hit(self, mock_storage_client, mock_hf_fs):
    mock_client_instance = mock_storage_client.return_value
    mock_bucket = mock_client_instance.bucket.return_value
    mock_blob = mock_bucket.blob.return_value
    mock_blob.exists.return_value = True

    load_dynamic.build_gcs_cache_worker("some_repo/model.safetensors", "gs://my-bucket/cache", "token")
    mock_blob.exists.assert_called_once()
    mock_blob.upload_from_file.assert_not_called()

  @mock.patch("huggingface_hub.HfFileSystem")
  @mock.patch.object(load_dynamic.storage, "Client")
  def test_build_gcs_cache_worker_cache_miss_success(self, mock_storage_client, mock_hf_fs):
    mock_fs_instance = mock_hf_fs.return_value
    mock_remote_file = mock.MagicMock()
    mock_fs_instance.open.return_value.__enter__.return_value = mock_remote_file

    mock_client_instance = mock_storage_client.return_value
    mock_bucket = mock_client_instance.bucket.return_value
    mock_blob = mock_bucket.blob.return_value
    mock_blob.exists.return_value = False

    load_dynamic.build_gcs_cache_worker("some_repo/model.safetensors", "gs://my-bucket/cache", "token")
    mock_blob.exists.assert_called_once()
    mock_blob.upload_from_file.assert_called_once_with(mock_remote_file, client=mock_client_instance)

  @mock.patch("huggingface_hub.HfFileSystem")
  @mock.patch.object(load_dynamic.storage, "Client")
  def test_build_gcs_cache_worker_retry_and_fail(self, mock_storage_client, mock_hf_fs):
    mock_fs_instance = mock_hf_fs.return_value
    mock_fs_instance.open.side_effect = Exception("Download failed")

    mock_client_instance = mock_storage_client.return_value
    mock_bucket = mock_client_instance.bucket.return_value
    mock_blob = mock_bucket.blob.return_value
    mock_blob.exists.return_value = False

    with mock.patch("time.sleep"):
      with self.assertRaises(Exception):
        load_dynamic.build_gcs_cache_worker("some_repo/model.safetensors", "gs://my-bucket/cache", "token")

  @parameterized.named_parameters(("default", False), ("streaming", True))
  @mock.patch.object(load_dynamic.huggingface_hub, "HfFileSystem")
  @mock.patch.object(load_dynamic.storage, "Client")
  @mock.patch.object(load_dynamic, "load_sharded_hf_state")
  @mock.patch.object(load_dynamic, "transform_hf_state_to_mt_state")
  @mock.patch.object(load_dynamic.hf_streaming_load, "load_hf_params_streaming", return_value={"params": {}})
  @mock.patch("jax.process_index", return_value=0)
  @mock.patch("jax.experimental.multihost_utils.sync_global_devices")
  def test_load_safetensors_dynamic_from_hf_hub(
      self,
      streaming,
      mock_sync,
      mock_process_index,
      mock_load_streaming,
      mock_transform,
      mock_load_sharded,
      mock_storage_client,
      mock_hf_fs,
  ):
    mock_fs_instance = mock_hf_fs.return_value
    mock_fs_instance.glob.return_value = ["repo/meta-llama/model.safetensors"]
    mock_fs_instance.exists.return_value = True  # The repo has a config.json, already in the cache.

    mock_client_instance = mock_storage_client.return_value
    blobs = [mock.MagicMock(), mock.MagicMock()]
    blobs[0].name = "hf_cache/repo_meta-llama/model.safetensors"
    blobs[1].name = "hf_cache/repo_meta-llama/config.json"
    mock_client_instance.list_blobs.return_value = blobs

    mock_load_sharded.return_value = {}
    mock_transform.return_value = {"params": {}}

    class MockConfig:

      def __init__(self):
        self.model_name = "llama3.1-8b"
        self.base_output_directory = "gs://dummy-bucket"
        self.scan_layers = True
        self.param_scan_axis = 0
        self.hf_access_token = "dummy_token"
        self.safetensors_dynamic_streaming = streaming

    config = MockConfig()

    path = "repo/meta-llama"
    # The cached config.json is in a GCS bucket that doesn't exist; it has no quantization_config.
    with mock.patch.object(load_dynamic, "_checkpoint_quantization_config", return_value=None) as mock_qc:
      dummy_ret_val, loaded_vars = load_dynamic.load_safetensors_dynamic_state(path, {}, config)
    # Only the streaming loader copies config.json to the cache and reads its quantization_config.
    cache_dir = "gs://dummy-bucket/hf_cache/repo_meta-llama"
    mock_qc.assert_called_once_with(cache_dir if streaming else None)
    self.assertEqual(mock_fs_instance.exists.called, streaming)
    (mock_load_streaming if streaming else mock_load_sharded).assert_called_once()
    self.assertEqual((mock_load_streaming if streaming else mock_load_sharded).call_args.args[0], cache_dir)

    self.assertIsNone(dummy_ret_val)
    self.assertEqual(loaded_vars, {"params": {}})
    mock_hf_fs.assert_called_once_with(token="dummy_token")
    mock_sync.assert_called_once_with("dynamic_hf_download_complete")

  @parameterized.named_parameters(
      ("no_trailing_slash", "gs://dummy-bucket"),
      ("trailing_slash", "gs://dummy-bucket/"),
  )
  @mock.patch.object(load_dynamic.huggingface_hub, "HfFileSystem")
  @mock.patch.object(load_dynamic, "load_sharded_hf_state", return_value={})
  @mock.patch.object(load_dynamic, "transform_hf_state_to_mt_state", return_value={"params": {}})
  @mock.patch("jax.process_index", return_value=1)
  @mock.patch("jax.experimental.multihost_utils.sync_global_devices")
  def test_load_from_hf_hub_on_other_hosts_skips_hf_api(
      self, base_output_directory, mock_sync, mock_process_index, mock_transform, mock_load_sharded, mock_hf_fs
  ):
    # Only host 0 lists and downloads the repo; the other hosts wait for it and read the GCS cache.
    config = mock.Mock(
        model_name="llama3.1-8b",
        hf_access_token=None,
        base_output_directory=base_output_directory,
        safetensors_dynamic_streaming=False,
    )

    # The cached config.json is in a GCS bucket that doesn't exist; it has no quantization_config.
    with mock.patch.object(load_dynamic, "_checkpoint_quantization_config", return_value=None):
      load_dynamic.load_safetensors_dynamic_state("hf://repo/meta-llama", {}, config)

    mock_hf_fs.assert_not_called()
    mock_sync.assert_called_once_with("dynamic_hf_download_complete")
    mock_load_sharded.assert_called_once_with("gs://dummy-bucket/hf_cache/repo_meta-llama")

  @parameterized.named_parameters(("default", False, None), ("streaming", True, "gs://bucket/ckpt"))
  @mock.patch.object(load_dynamic, "load_sharded_hf_state", return_value={})
  @mock.patch.object(load_dynamic, "transform_hf_state_to_mt_state", return_value={"params": {}})
  @mock.patch.object(load_dynamic.hf_streaming_load, "load_hf_params_streaming", return_value={"params": {}})
  @mock.patch.object(load_dynamic, "get_hf_config_and_mappings", return_value=({}, {}))
  def test_only_streaming_reads_checkpoint_config_json(
      self, streaming, want_path, mock_mappings, mock_streaming, mock_transform, mock_sharded
  ):
    # The default loader keeps the stock HF config; only streaming takes the checkpoint's quantization_config.
    config = mock.Mock(model_name="llama3.1-8b", safetensors_dynamic_streaming=streaming)

    load_dynamic.load_safetensors_dynamic_state("gs://bucket/ckpt", {}, config)

    self.assertEqual(mock_mappings.call_args.args, (config, want_path))

  @mock.patch.object(load_dynamic, "load_sharded_hf_state")
  @mock.patch.object(load_dynamic, "transform_hf_state_to_mt_state")
  @mock.patch.object(load_dynamic.hf_streaming_load, "load_hf_params_streaming", return_value={"params": {}})
  def test_streaming_flag_selects_streaming_loader(self, mock_load_streaming, mock_transform, mock_load_sharded):
    # safetensors_dynamic_streaming=True streams the checkpoint instead of reading all of it first.
    config = mock.Mock(model_name="llama3.1-8b", safetensors_dynamic_streaming=True)

    with mock.patch.object(load_dynamic, "_checkpoint_quantization_config", return_value=None):
      _, loaded_vars = load_dynamic.load_safetensors_dynamic_state("gs://bucket/ckpt", {}, config)

    self.assertEqual(loaded_vars, {"params": {}})
    self.assertEqual(mock_load_streaming.call_args.args[0], "gs://bucket/ckpt")
    mock_load_sharded.assert_not_called()
    mock_transform.assert_not_called()

  @parameterized.named_parameters(
      ("base", "llama3.1-8b"),
      ("instruct_8b", "llama3.1-8b-Instruct"),
      ("instruct_70b", "llama3.1-70b-Instruct"),
  )
  @mock.patch.object(load_dynamic.huggingface_hub, "HfFileSystem")
  def test_empty_path_resolves_repo_of_exact_model_name(self, model_name, mock_hf_fs):
    # -Instruct variants have their own HF_IDS entries; using the base name would load the base
    # model's weights.
    mock_hf_fs.return_value.glob.side_effect = _StopBeforeDownload
    config = mock.Mock(model_name=model_name, hf_access_token=None, base_output_directory="gs://dummy-bucket")

    with self.assertRaises(_StopBeforeDownload):
      load_dynamic.load_safetensors_dynamic_state("", {}, config)

    expected_repo = load_dynamic.maxtext_globals.HF_IDS[model_name]
    mock_hf_fs.return_value.glob.assert_called_once_with(f"{expected_repo}/*.safetensors")

  def test_empty_path_without_hf_ids_entry_raises(self):
    # HF_IDS has llama3.1-405b but no -Instruct entry for it, so this must raise instead of using the
    # base repo.
    config = mock.Mock(model_name="llama3.1-405b-Instruct", hf_access_token=None, base_output_directory="gs://b")

    with self.assertRaisesRegex(ValueError, "No HF repo for model_name=llama3.1-405b-Instruct"):
      load_dynamic.load_safetensors_dynamic_state("", {}, config)


class SourceCheckpointLoadingTest(parameterized.TestCase):
  """Tests for the `load_state_if_possible` function with safetensors_dynamic layout."""

  def setUp(self):
    super().setUp()
    self.mesh = Mesh(np.array(jax.devices()[:1]), axis_names=("x",))
    self.sharding = NamedSharding(self.mesh, PartitionSpec())

    self.tmp_dir = epath.Path(self.create_tempdir().full_path)
    self.safetensors_ckpt_dir = self.tmp_dir / "hf_safetensors"
    self.safetensors_ckpt_dir.mkdir(parents=True, exist_ok=True)
    self.safetensors_ckpt_path = self.safetensors_ckpt_dir / "model.safetensors"

  def test_rename_legacy_hf_keys(self):
    # google/gemma-3-*-it stores the text model under `language_model.model.`; the mapping uses the names
    # transformers gives after loading.
    hf_state = {
        "language_model.model.embed_tokens.weight": 0,
        "language_model.lm_head.weight": 1,
        "vision_tower.vision_model.post_layernorm.weight": 2,
        "multi_modal_projector.mm_soft_emb_norm.weight": 3,
        "model.norm.weight": 4,
        "vision_tower.unmapped.weight": 5,
    }
    mapping = {
        "params-a": "model.language_model.embed_tokens.weight",
        "params-b": ["lm_head.weight"],
        "params-c": "model.vision_tower.vision_model.post_layernorm.weight",
        "params-d": ("model.multi_modal_projector.mm_soft_emb_norm.weight",),
        "params-e": "model.norm.weight",
    }

    renamed = load_dynamic.rename_legacy_hf_keys(hf_state, mapping)

    self.assertEqual(
        renamed,
        {
            "model.language_model.embed_tokens.weight": 0,
            "lm_head.weight": 1,
            "model.vision_tower.vision_model.post_layernorm.weight": 2,
            "model.multi_modal_projector.mm_soft_emb_norm.weight": 3,
            "model.norm.weight": 4,
            "vision_tower.unmapped.weight": 5,
        },
    )

  @parameterized.named_parameters(("default", False), ("streaming", True))
  def test_load_safetensors_dynamic_single_key(self, streaming):
    if os.getenv("JAX_PLATFORMS") == "proxy":
      self.skipTest("SafetensorsLayout is not supported on Pathways backend.")
    # Save a single key (embedding weight) to a safetensors file
    dummy_weight = np.arange(1024, dtype=np.float32).reshape(256, 4)
    safetensors.numpy.save_file({"model.embed_tokens.weight": dummy_weight}, str(self.safetensors_ckpt_path))

    # Setup mock config
    class MockConfig:

      def __init__(self):
        self.model_name = "llama3.1-8b"
        self.base_output_directory = "gs://dummy-bucket"
        self.scan_layers = True
        self.param_scan_axis = 0
        self.hf_access_token = None
        self.safetensors_dynamic_streaming = streaming

    config = MockConfig()

    # Target abstract state matching llama2 embeddings shape
    target_state = {
        "params": {
            "token_embedder": {
                "embedding": jax.ShapeDtypeStruct(shape=(256, 4), dtype=np.float32, sharding=self.sharding)
            }
        }
    }
    abstract_state = train_state.TrainState.create(
        apply_fn=lambda x: x, params=target_state["params"], tx=optax.identity()
    )

    # Load using checkpointing framework dynamically
    loaded_data, loaded_vars = checkpointing.load_state_if_possible(
        checkpoint_manager=None,
        data_iterator=None,
        load_parameters_from_path=str(self.safetensors_ckpt_dir),
        load_full_state_from_path="",
        checkpoint_storage_concurrent_gb=1,
        abstract_unboxed_pre_state=abstract_state,
        source_checkpoint_layout="safetensors_dynamic",
        maxtext_config=config,
    )

    self.assertIsNone(loaded_data)
    self.assertIsNotNone(loaded_vars)

    # Assert values match
    loaded_weight = loaded_vars["params"]["token_embedder"]["embedding"]
    np.testing.assert_allclose(loaded_weight, dummy_weight)


class LeadingAxisShardingTest(parameterized.TestCase):
  """On several processes, each HF tensor is split along its leading axis only and loads unchanged."""

  def test_leading_axis_read_matches_values(self):
    if os.getenv("JAX_PLATFORMS") == "proxy":
      self.skipTest("SafetensorsLayout is not supported on Pathways backend.")
    if jax.device_count() < 4 or jax.device_count() % 2:
      self.skipTest("Needs an even number (>= 4) of devices for two device groups.")
    ckpt_dir = epath.Path(self.create_tempdir().full_path)
    rng = np.random.RandomState(0)
    n = jax.device_count()
    # Leading axes divisible by all devices, by the number of groups only, and by neither.
    tensors = {
        "model.embed_tokens.weight": rng.randn(2 * n, 6).astype(np.float32),
        "model.layers.0.mlp.gate.weight": rng.randn(2, 5).astype(np.float16),
        "model.norm.weight": np.array([-0.0, 0.0, 1.5], dtype=np.float32),
        "model.position_ids": np.arange(7, dtype=np.int32),
    }
    safetensors.numpy.save_file(tensors, str(ckpt_dir / "model.safetensors"))

    loaded = load_dynamic.load_sharded_hf_state(str(ckpt_dir), num_groups=2)

    self.assertEqual(set(loaded), set(tensors))
    for name, value in tensors.items():
      spec = loaded[name].sharding.spec
      self.assertTrue(all(axis is None for axis in spec[1:]), f"{name} is split along an inner axis: {spec}")
      self.assertEqual(loaded[name].dtype, value.dtype)
      np.testing.assert_array_equal(np.asarray(loaded[name]).view(np.uint8), value.view(np.uint8), err_msg=name)
    self.assertEqual(loaded["model.embed_tokens.weight"].sharding.spec, PartitionSpec(("process", "local")))
    self.assertEqual(loaded["model.layers.0.mlp.gate.weight"].sharding.spec, PartitionSpec("process"))
    self.assertEqual(loaded["model.norm.weight"].sharding.spec, PartitionSpec())

  def test_unequal_device_groups_raise(self):
    abstract_state = {"w": jax.ShapeDtypeStruct((4,), np.float32)}
    with self.assertRaisesRegex(ValueError, "groups of equal size"):
      load_dynamic._leading_axis_shardings(  # pylint: disable=protected-access
          abstract_state, jax.devices(), num_groups=jax.device_count() + 1
      )

  def test_read_without_gcs_read_ahead(self):
    # gcsfs reads 5 MiB past each byte range by default, while each host reads one small range per tensor.
    gcsfs = pytest.importorskip("gcsfs")
    ckpt_dir = epath.Path(self.create_tempdir().full_path)
    safetensors.numpy.save_file({"w": np.ones((4, 2), dtype=np.float32)}, str(ckpt_dir / "model.safetensors"))
    block_size = gcsfs.GCSFileSystem.default_block_size
    block_sizes_in_read = []

    def load_pytree(*args, **kwargs):
      block_sizes_in_read.append(gcsfs.GCSFileSystem.default_block_size)
      return load_pytree.original(*args, **kwargs)

    load_pytree.original = load_dynamic.ocp_v1.load_pytree
    with mock.patch.object(load_dynamic.ocp_v1, "load_pytree", side_effect=load_pytree):
      loaded = load_dynamic.load_sharded_hf_state(str(ckpt_dir))

    self.assertEqual(block_sizes_in_read, [0])
    self.assertEqual(gcsfs.GCSFileSystem.default_block_size, block_size)
    np.testing.assert_array_equal(loaded["w"], np.ones((4, 2), dtype=np.float32))

  @parameterized.named_parameters(
      # tf.io.gfile, etils' default if TensorFlow is installed, would read 64 MiB for a smaller range.
      ("small_range_with_gcsfs", (64 << 20) - 1, True),
      ("large_range_with_default_backend", 64 << 20, False),
      ("whole_file_with_default_backend", -1, False),
      ("none_size_with_default_backend", None, False),
  )
  def test_gcs_path_picks_the_backend_by_read_size(self, num_bytes, uses_gcsfs):
    path = load_dynamic._GcsfsPath("gs://bucket/ckpt") / "model.safetensors"  # pylint: disable=protected-access
    self.assertIsInstance(path, load_dynamic._GcsfsPath)  # pylint: disable=protected-access
    default_backend = mock.MagicMock()
    default_file = default_backend.open.return_value.__enter__.return_value
    default_file.read.return_value = b"default"

    with (
        mock.patch.object(load_dynamic.gpath.PosixGPath, "_backend", default_backend),
        mock.patch.object(epath_backend.fsspec_backend, "fs") as gcsfs,
    ):
      gcsfs.return_value.cat_file.return_value = b"gcsfs"
      with path.open("rb") as f:
        f.seek(100)
        data = f.read(num_bytes)
        position = f.tell()

    uri = "gs://bucket/ckpt/model.safetensors"
    self.assertEqual(position, 100 + len(data))
    if uses_gcsfs:
      self.assertEqual(data, b"gcsfs")
      gcsfs.return_value.cat_file.assert_called_once_with(uri, start=100, end=100 + num_bytes)
      default_backend.open.assert_not_called()
    else:
      self.assertEqual(data, b"default")
      default_backend.open.assert_called_once_with(uri, "rb")
      default_file.seek.assert_called_once_with(100)
      default_file.read.assert_called_once_with(-1 if num_bytes is None else num_bytes)
      gcsfs.assert_not_called()

  @parameterized.named_parameters(
      ("gcs", "gs://bucket/ckpt", True),
      ("local", "/tmp/ckpt", False),
  )
  def test_load_reads_gcs_through_gcsfs(self, path, uses_gcsfs):
    pytest.importorskip("gcsfs")
    with (
        mock.patch.object(load_dynamic.ocp_v1, "Context", wraps=load_dynamic.ocp_v1.Context) as context,
        mock.patch.object(load_dynamic.ocp_v1, "pytree_metadata", side_effect=RuntimeError("stop")),
        self.assertRaisesRegex(RuntimeError, "stop"),
    ):
      load_dynamic.load_sharded_hf_state(path)

    file_options = context.call_args.kwargs["file_options"]
    if uses_gcsfs:
      self.assertIs(file_options.path_class, load_dynamic._GcsfsPath)  # pylint: disable=protected-access
    else:
      self.assertIsNone(file_options)


class CheckpointMetadataTest(parameterized.TestCase):
  """Tests for loading checkpoint custom metadata."""

  @mock.patch.object(checkpointing.ocp, "checkpointables_metadata")
  def test_load_checkpoint_metadata(self, mock_metadata_fn):
    mock_metadata = mock.MagicMock()
    mock_metadata.custom_metadata = {"lora": {"lora_rank": 8, "lora_alpha": 16.0}}
    mock_metadata_fn.return_value = mock_metadata

    loaded_metadata = checkpointing.load_checkpoint_metadata("dummy/path")
    self.assertEqual(loaded_metadata.get("lora"), {"lora_rank": 8, "lora_alpha": 16.0})
    mock_metadata_fn.assert_called_once()

  @mock.patch.object(checkpointing.ocp, "checkpointables_metadata")
  def test_load_checkpoint_metadata_strips_pytree_suffix(self, mock_metadata_fn):
    mock_metadata = mock.MagicMock()
    mock_metadata.custom_metadata = {"scan_layers": True}
    mock_metadata_fn.return_value = mock_metadata

    loaded_metadata = checkpointing.load_checkpoint_metadata("gs://bucket/ckpt/0/items")
    self.assertEqual(loaded_metadata, {"scan_layers": True})
    (called_path,) = mock_metadata_fn.call_args.args
    self.assertEqual(called_path, epath.Path("gs://bucket/ckpt/0"))

  @mock.patch.object(checkpointing.ocp, "checkpointables_metadata")
  def test_load_checkpoint_metadata_handles_exceptions(self, mock_metadata_fn):
    mock_metadata_fn.side_effect = Exception("Checkpoint read error")

    loaded_metadata = checkpointing.load_checkpoint_metadata("corrupt/path")
    self.assertEqual(loaded_metadata, {})
    mock_metadata_fn.assert_called_once()


class LoadParamsLayoutCompatTest(parameterized.TestCase):
  """load_params_from_path must read every historical params-checkpoint layout."""

  def setUp(self):
    super().setUp()
    self.tmp_dir = epath.Path(self.create_tempdir().full_path)
    self.params = {"dense": {"kernel": jnp.arange(4.0).reshape(2, 2)}}
    self.abstract = jax.tree.map(lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype, sharding=x.sharding), self.params)

  def test_flat_v0_params_checkpoint(self):
    """v0 save_params_to_path wrote the pytree FLAT at the directory (no items/ subdir)."""
    path = self.tmp_dir / "quantized"
    ocp_v0.PyTreeCheckpointer().save(path, {"params": self.params})

    restored = checkpointing.load_params_from_path(str(path), self.abstract, 8)

    np.testing.assert_allclose(restored["dense"]["kernel"], self.params["dense"]["kernel"])

  def test_step_root_and_items_suffixed_paths(self):
    """v1-written step roots load both as the root and as the v0-documented .../items form."""
    root = self.tmp_dir / "0"
    checkpointing.save_params_to_path(str(root), self.params)

    for path in (str(root), str(root / "items"), str(root / "items") + "/"):
      restored = checkpointing.load_params_from_path(path, self.abstract, 8)
      np.testing.assert_allclose(restored["dense"]["kernel"], self.params["dense"]["kernel"])


class SaveCheckpointStepExistsTest(parameterized.TestCase):
  """v0 parity: saving a step that already exists is silently skipped, not fatal."""

  def test_existing_step_returns_false(self):
    manager = mock.Mock()
    manager.use_async = False
    manager.save_checkpointables.side_effect = FileExistsError("step 5 already exists")

    saved = checkpointing.save_checkpoint(manager, 5, {"w": 1})

    self.assertFalse(saved)

  def test_existing_step_async_returns_false(self):
    manager = mock.Mock()
    manager.use_async = True
    manager.save_checkpointables_async.side_effect = FileExistsError("step 5 already exists")

    saved = checkpointing.save_checkpoint(manager, 5, {"w": 1})

    self.assertFalse(saved)


class SaveCheckpointBackupTest(parameterized.TestCase):
  """save_checkpoint(backup=True) asks Multi-Tier Checkpointing to back up the step."""

  def test_backup_forwarded_to_multi_tier_checkpointing_manager(self):
    manager = mock.Mock(spec=checkpointing.EmergencyReplicatorCheckpointManager)
    manager.save.return_value = True

    saved = checkpointing.save_checkpoint(manager, 5, {"w": 1}, backup=True)

    self.assertTrue(saved)
    manager.save.assert_called_once()
    _, kwargs = manager.save.call_args
    self.assertTrue(kwargs["backup"])
    self.assertTrue(kwargs["force"])  # a step to back up is always saved locally

  def test_backup_for_already_saved_step_surfaces_orbax_error(self):
    # save_checkpoint is expected at most once per step; a second call with backup=True is not
    # intercepted, so Orbax's StepAlreadyExistsError reaches the caller instead of being skipped.
    manager = mock.Mock(spec=checkpointing.EmergencyReplicatorCheckpointManager)
    manager.save.side_effect = ocp.checkpoint_manager.StepAlreadyExistsError("step 5 already exists")

    with self.assertRaises(ocp.checkpoint_manager.StepAlreadyExistsError):
      checkpointing.save_checkpoint(manager, 5, {"w": 1}, backup=True)
    self.assertTrue(manager.save.call_args.kwargs["backup"])

  def test_no_backup_keeps_multi_tier_checkpointing_save_call_unchanged(self):
    manager = mock.Mock(spec=checkpointing.EmergencyReplicatorCheckpointManager)
    manager.save.return_value = True

    checkpointing.save_checkpoint(manager, 5, {"w": 1}, force=True)

    _, kwargs = manager.save.call_args
    self.assertNotIn("backup", kwargs)
    self.assertTrue(kwargs["force"])

  @parameterized.named_parameters(
      ("standard_checkpointer", None),
      ("single_tier_emergency_manager", checkpointing.EmergencyCheckpointManager),
  )
  def test_backup_rejected_without_multi_tier_checkpointing(self, manager_spec):
    manager = mock.Mock(spec=manager_spec) if manager_spec else mock.Mock()
    manager.use_async = False

    with self.assertRaisesRegex(ValueError, "backup=True requires Multi-Tier Checkpointing"):
      checkpointing.save_checkpoint(manager, 5, {"w": 1}, backup=True)
    self.assertEqual(manager.mock_calls, [])  # rejected before touching the manager


class SaveCheckpointAsyncTest(parameterized.TestCase):
  """save_checkpoint must honor the manager's use_async flag (v0 async parity)."""

  def test_async_manager_uses_async_save(self):
    manager = mock.Mock()
    manager.use_async = True
    manager.save_checkpointables_async.return_value = mock.Mock()  # AsyncResponse

    saved = checkpointing.save_checkpoint(manager, 5, {"w": 1})

    self.assertTrue(saved)
    manager.save_checkpointables_async.assert_called_once()
    manager.save_checkpointables.assert_not_called()

  def test_async_manager_declined_save_returns_false(self):
    manager = mock.Mock()
    manager.use_async = True
    manager.save_checkpointables_async.return_value = None  # decision policy declined

    saved = checkpointing.save_checkpoint(manager, 5, {"w": 1})

    self.assertFalse(saved)

  def test_sync_manager_uses_blocking_save(self):
    manager = mock.Mock()
    manager.use_async = False
    manager.save_checkpointables.return_value = True

    saved = checkpointing.save_checkpoint(manager, 5, {"w": 1})

    self.assertTrue(saved)
    manager.save_checkpointables.assert_called_once()
    manager.save_checkpointables_async.assert_not_called()

  def test_async_save_reaps_response_on_wait_until_finished(self):
    manager = mock.Mock()
    manager.use_async = True
    response = mock.Mock()
    manager.save_checkpointables_async.return_value = response

    saved = checkpointing.save_checkpoint(manager, 5, {"w": 1})
    self.assertTrue(saved)
    response.result.assert_not_called()

    checkpointing.wait_until_finished(manager)
    manager.wait.assert_called_once()
    response.result.assert_called_once()

    # Subsequent wait must not re-call .result() on the already-reaped response.
    checkpointing.wait_until_finished(manager)
    response.result.assert_called_once()

  def test_async_save_reaps_previous_response_on_next_accepted_save(self):
    manager = mock.Mock()
    manager.use_async = True
    resp1 = mock.Mock()
    resp2 = mock.Mock()
    manager.save_checkpointables_async.side_effect = [resp1, None, resp2]

    self.assertTrue(checkpointing.save_checkpoint(manager, 5, {"w": 1}))
    # Declined save must not prematurely reap resp1 (would block async overlap).
    self.assertFalse(checkpointing.save_checkpoint(manager, 6, {"w": 1}))
    resp1.result.assert_not_called()

    # Next accepted save reaps resp1 non-blockingly and stores resp2.
    self.assertTrue(checkpointing.save_checkpoint(manager, 10, {"w": 1}))
    resp1.result.assert_called_once_with(timeout=0)
    resp2.result.assert_not_called()

    checkpointing.wait_until_finished(manager)
    resp2.result.assert_called_once_with()

  def test_async_save_retains_unfinished_previous_response_without_blocking(self):
    manager = mock.Mock()
    manager.use_async = True
    resp1 = mock.Mock()
    resp1.result.side_effect = [TimeoutError("still finalizing"), True]
    resp2 = mock.Mock()
    manager.save_checkpointables_async.side_effect = [resp1, resp2]

    self.assertTrue(checkpointing.save_checkpoint(manager, 5, {"w": 1}))
    # resp1 is not yet done: save_checkpoint must not block and must retain resp1 for later reaping.
    self.assertTrue(checkpointing.save_checkpoint(manager, 10, {"w": 1}))
    resp1.result.assert_called_once_with(timeout=0)
    pending = checkpointing._PENDING_ASYNC_RESPONSES[manager]  # pylint: disable=protected-access
    self.assertEqual(pending, [resp1, resp2])

    checkpointing.wait_until_finished(manager)
    self.assertEqual(resp1.result.call_args_list, [mock.call(timeout=0), mock.call()])
    resp2.result.assert_called_once_with()
    self.assertNotIn(manager, checkpointing._PENDING_ASYNC_RESPONSES)  # pylint: disable=protected-access

  def test_wait_until_finished_reaps_response_when_wait_raises(self):
    manager = mock.Mock()
    manager.use_async = True
    response = mock.Mock()
    response.result.side_effect = RuntimeError("duplicate async error")
    manager.save_checkpointables_async.return_value = response
    manager.wait.side_effect = RuntimeError("primary wait error")

    self.assertTrue(checkpointing.save_checkpoint(manager, 5, {"w": 1}))
    with self.assertRaisesRegex(RuntimeError, "primary wait error"):
      checkpointing.wait_until_finished(manager)
    response.result.assert_called_once()

    # Pending response was popped during the failing wait; a later wait does not re-call it.
    manager.wait.side_effect = None
    checkpointing.wait_until_finished(manager)
    response.result.assert_called_once()

  def test_wait_until_finished_propagates_result_error_when_wait_succeeds(self):
    manager = mock.Mock()
    manager.use_async = True
    response = mock.Mock()
    response.result.side_effect = RuntimeError("result-only failure")
    manager.save_checkpointables_async.return_value = response

    self.assertTrue(checkpointing.save_checkpoint(manager, 5, {"w": 1}))
    with self.assertRaisesRegex(RuntimeError, "result-only failure"):
      checkpointing.wait_until_finished(manager)
    response.result.assert_called_once()

  def test_wait_until_finished_does_not_block_on_keyboard_interrupt(self):
    manager = mock.Mock()
    manager.use_async = True
    response = mock.Mock()
    manager.save_checkpointables_async.return_value = response
    manager.wait.side_effect = KeyboardInterrupt()

    self.assertTrue(checkpointing.save_checkpoint(manager, 5, {"w": 1}))
    with self.assertRaises(KeyboardInterrupt):
      checkpointing.wait_until_finished(manager)
    # Must not block in response.result() after Ctrl-C, and entry must be popped.
    response.result.assert_not_called()
    self.assertNotIn(manager, checkpointing._PENDING_ASYNC_RESPONSES)  # pylint: disable=protected-access

  def test_async_save_ignores_stale_previous_response_error_on_new_save(self):
    manager = mock.Mock()
    manager.use_async = True
    resp1 = mock.Mock()
    resp1.result.side_effect = FileExistsError("stale error from prior save")
    resp2 = mock.Mock()
    manager.save_checkpointables_async.side_effect = [resp1, resp2]

    self.assertTrue(checkpointing.save_checkpoint(manager, 5, {"w": 1}))
    # Stale error on resp1 must not fail or misclassify the newly accepted save as FileExistsError.
    self.assertTrue(checkpointing.save_checkpoint(manager, 10, {"w": 1}))
    resp1.result.assert_called_once_with(timeout=0)
    checkpointing.wait_until_finished(manager)
    resp2.result.assert_called_once_with()

  def test_real_orbax_v1_async_save_reaps_background_runner_thread(self):
    import tempfile  # pylint: disable=import-outside-toplevel

    with tempfile.TemporaryDirectory() as tmpdir:
      manager = checkpointing.create_orbax_checkpoint_manager(
          checkpoint_dir=tmpdir,
          enable_checkpointing=True,
          use_async=True,
          save_interval_steps=1,
      )
      self.assertIsNotNone(manager)
      try:
        saved = checkpointing.save_checkpoint(manager, 1, {"items": {"w": jnp.ones((4,), dtype=jnp.float32)}})
        self.assertTrue(saved)
        self.assertIn(manager, checkpointing._PENDING_ASYNC_RESPONSES)  # pylint: disable=protected-access
        responses = list(checkpointing._PENDING_ASYNC_RESPONSES[manager])  # pylint: disable=protected-access
        self.assertLen(responses, 1)

        checkpointing.wait_until_finished(manager)
        self.assertNotIn(manager, checkpointing._PENDING_ASYNC_RESPONSES)  # pylint: disable=protected-access
        # Orbax's BackgroundThreadRunner clears _runner once result() joins and shuts it down.
        self.assertIsNone(responses[0]._thread_runner._runner)  # pylint: disable=protected-access
      finally:
        manager.close()


class NormalizeCheckpointRootTest(parameterized.TestCase):
  """Tests for _normalize_checkpoint_root string manipulation function."""

  def test_normalize_checkpoint_root(self):
    normalize = checkpointing._normalize_checkpoint_root  # pylint: disable=protected-access

    cases = [
        ("/foo/bar/items", "/foo/bar"),
        ("/foo/bar/items/", "/foo/bar"),
        ("gs://bucket/0/items", "gs://bucket/0"),
        ("gs://bucket/0/items/", "gs://bucket/0"),
        ("hf://meta-llama/Meta-Llama-3-8B", "hf://meta-llama/Meta-Llama-3-8B"),
        ("hf://meta-llama/Meta-Llama-3-8B/", "hf://meta-llama/Meta-Llama-3-8B"),
        ("items", "."),
        ("items/", "."),
        ("an_item", "an_item"),
        ("", ""),
    ]
    for inp, expected in cases:
      with self.subTest(inp=inp, expected=expected):
        self.assertEqual(normalize(inp), expected)


class LoadFullStateDataIteratorTest(parameterized.TestCase):
  """`load_full_state_from_path` continues the Grain data iterator saved beside the state."""

  _STEP = 3

  def setUp(self):
    super().setUp()
    self.mesh = Mesh(np.array(jax.devices()[:1]), axis_names=("x",))
    self.state = jax.device_put(
        {"w": jnp.arange(4.0), "step": jnp.asarray(self._STEP)}, NamedSharding(self.mesh, PartitionSpec())
    )

  def _data_iterator(self):
    dataset = grain.MapDataset.range(40).shuffle(seed=0).batch(2).to_iter_dataset()
    return checkpointing.MultiHostDataLoadIterator(dataset, self.mesh)

  def _train_and_save(self, data_iterator, dataset_type="grain"):
    """Reads one batch for each of the steps 0.._STEP, saves a checkpoint of the last one and returns its items path."""
    for _ in range(self._STEP + 1):
      next(data_iterator)
    directory = self.create_tempdir().full_path
    manager = checkpointing.create_orbax_checkpoint_manager(
        directory, enable_checkpointing=True, use_async=False, save_interval_steps=1
    )
    self.addCleanup(manager.close)
    config = SimpleNamespace(dataset_type=dataset_type, expansion_factor_real_data=-1)
    self.assertTrue(checkpointing.save_checkpoint(manager, self._STEP, self.state, config, data_iterator, force=True))
    return os.path.join(directory, str(self._STEP), "items")

  def _load_full_state(self, items_path, data_iterator, **kwargs):
    """Restores in a new run, which has no checkpoint of its own, and checks the restored state and step."""
    restored, _ = checkpointing.load_state_if_possible(
        checkpoint_manager=None,
        data_iterator=data_iterator,
        load_parameters_from_path="",
        load_full_state_from_path=items_path,
        checkpoint_storage_concurrent_gb=8,
        abstract_unboxed_pre_state=jax.tree.map(ocp.utils.to_shape_dtype_struct, self.state),
        dataset_type="grain",
        **kwargs,
    )
    np.testing.assert_array_equal(restored["items"]["w"], self.state["w"])
    self.assertEqual(restored["items"]["step"], self._STEP)

  def _as_first_of_two_processes(self):
    """Makes `grain_utility` see a run with 2 JAX processes. Orbax still sees the single process of this test."""
    fake_jax = SimpleNamespace(process_index=lambda: 0, process_count=lambda: 2)
    return mock.patch.object(checkpointing.grain_utility, "jax", fake_jax)

  def test_continues_with_the_batch_after_the_checkpoint(self):
    original = self._data_iterator()
    items_path = self._train_and_save(original)
    resumed = self._data_iterator()

    self._load_full_state(items_path, resumed)

    np.testing.assert_array_equal(next(resumed), next(original))

  def test_warns_when_no_iterator_state_is_beside_the_items(self):
    items_path = self._train_and_save(self._data_iterator(), dataset_type="tfds")
    resumed = self._data_iterator()

    with self.assertLogs(level="WARNING") as logs:
      self._load_full_state(items_path, resumed)

    self.assertRegex("\n".join(logs.output), "No data iterator state .*/3/iter.* starts from the beginning")
    np.testing.assert_array_equal(next(resumed), next(self._data_iterator()))

  def test_process_without_real_data_joins_the_iterator_load(self):
    """Orbax loads are collective: a process that skipped this one would hang those that restore an iterator."""
    items_path = self._train_and_save(self._data_iterator())
    placeholder = mock.Mock(spec=checkpointing.PlaceHolderDataIterator)

    load = checkpointing.ocp.load_checkpointables
    with mock.patch.object(checkpointing.ocp, "load_checkpointables", side_effect=load) as mock_load:
      self._load_full_state(items_path, placeholder)

    self.assertEqual([list(call.args[1]) for call in mock_load.call_args_list], [["iter"]])
    self.assertEmpty(placeholder.mock_calls)

  def _assert_mismatch_error(self, items_path, original_text, original_type):
    with self.assertRaisesRegex(ValueError, original_text) as caught:
      self._load_full_state(items_path, self._data_iterator())
    self.assertIsInstance(caught.exception.__cause__, original_type)
    message = str(caught.exception)
    self.assertIn(str(caught.exception.__cause__), message)
    self.assertIn("expansion_factor_real_data", message)
    self.assertIn("load_full_state_with_data_iterator", message)

  def test_process_count_mismatch_names_both_ways_out(self):
    items_path = self._train_and_save(self._data_iterator())

    with self.subTest("more processes than saved"), self._as_first_of_two_processes():
      self._assert_mismatch_error(items_path, r"number of JAX processes \(2\)", ValueError)

    # A second state file makes it the checkpoint of 2 processes.
    (epath.Path(items_path).parent / "iter" / "process_1-of-2.json").touch()
    with self.subTest("fewer processes than saved"):
      self._assert_mismatch_error(items_path, "2 processes found in Grain checkpoint directory", AssertionError)

  def test_expansion_factor_restores_after_a_whole_factor_process_count_change(self):
    """Saved by 1 process and continued by 2, of which 1 loads real data (expansion_factor_real_data=2)."""
    original = self._data_iterator()
    items_path = self._train_and_save(original)
    resumed = self._data_iterator()

    with self._as_first_of_two_processes():
      self._load_full_state(items_path, resumed, expansion_factor_real_data=2)

    np.testing.assert_array_equal(next(resumed), next(original))

  def test_option_off_loads_the_state_and_starts_the_data_from_the_beginning(self):
    items_path = self._train_and_save(self._data_iterator())
    resumed = self._data_iterator()

    self._load_full_state(items_path, resumed, maxtext_config=SimpleNamespace(load_full_state_with_data_iterator=False))

    np.testing.assert_array_equal(next(resumed), next(self._data_iterator()))


class CheckpointErrorHandlerTest(parameterized.TestCase):
  """Tests for checkpoint error handling in maybe_save_checkpoint."""

  def setUp(self):
    super().setUp()
    self.mock_manager = mock.MagicMock()
    self.mock_manager.latest_step.return_value = None
    self.mock_manager.reached_preemption.return_value = False
    self.state = mock.Mock()

  def test_error_handler_raises_runtime_error(self):
    """Unexpected checkpointing errors should raise RuntimeError with original error chained."""
    config = mock.Mock()
    config.checkpoint_period = 1
    config.enable_diloco = False
    config.async_checkpointing = False
    config.enable_continuous_checkpointing = False
    config.enable_emergency_checkpoint = False
    config.enable_multi_tier_checkpointing = False
    config.local_checkpoint_period = 0
    config.enable_autocheckpoint = False
    config.elastic_enabled = False

    original_error = RuntimeError("GCS failure")
    with mock.patch.object(checkpointing, "save_checkpoint", side_effect=original_error):
      with self.assertRaises(RuntimeError) as cm:
        checkpointing.maybe_save_checkpoint(self.mock_manager, self.state, config, data_iterator=None, step=1)
      self.assertIn("Checkpointing failed. GCS failure", str(cm.exception))
      self.assertIs(cm.exception.__cause__, original_error)


class FP8DequantizeOnLoadTest(parameterized.TestCase):
  """Tests for dequantize-on-load parameter restoration."""

  def setUp(self):
    super().setUp()
    self.tmp_dir = epath.Path(self.create_tempdir().full_path)

  def _save_and_restore_checkpoint(
      self,
      ckpt_name: str,
      ckpt_weights: dict[str, Any],
      target_abstract: Any,
      is_bare: bool = True,
  ) -> Any:
    """Helper to save weights to an Orbax checkpoint and restore them."""
    path = self.tmp_dir / ckpt_name
    tree = {"params": {"params": ckpt_weights}} if is_bare else {"params": ckpt_weights}
    ocp.PyTreeCheckpointer(use_ocdbt=True, use_zarr3=True).save(
        path,
        tree,
        force=True,
    )
    restored = checkpointing.load_params_from_path(str(path), target_abstract, 8)
    return restored.to_pure_dict() if isinstance(restored, nnx.State) else restored

  def test_load_fp8_checkpoint_into_bf16_nnx_model(self):
    """Loading an FP8 checkpoint into a BF16 NNX model restores dequantized BF16 weights and drops scale."""

    class BF16Model(nnx.Module):

      def __init__(self, rngs: nnx.Rngs):
        self.linear = nnx.Linear(4, 2, rngs=rngs, dtype=jnp.bfloat16, param_dtype=jnp.bfloat16)

    model = BF16Model(rngs=nnx.Rngs(0))
    _, params_abstract, _ = nnx.split(model, nnx.Param, ...)

    fp8_kernel = jnp.array([[0.25, 0.5], [1.0, 1.5], [0.125, 0.75], [2.0, 0.5]], dtype=jnp.float8_e4m3fn)
    scale = jnp.array(2.0, dtype=jnp.float32)
    bias = jnp.array([0.1, -0.2], dtype=jnp.bfloat16)

    ckpt_weights = {
        "linear": {
            "kernel": fp8_kernel,
            "kernel_scale": scale,
            "bias": bias,
        }
    }

    pure = self._save_and_restore_checkpoint("fp8_ckpt", ckpt_weights, params_abstract)
    # Hand-derived expectation: fp8_kernel * scalar scale (2.0):
    # [[0.25, 0.5], [1.0, 1.5], [0.125, 0.75], [2.0, 0.5]] * 2.0
    # = [[0.5, 1.0], [2.0, 3.0], [0.25, 1.5], [4.0, 1.0]]
    expected_kernel = np.array(
        [[0.5, 1.0], [2.0, 3.0], [0.25, 1.5], [4.0, 1.0]],
        dtype=np.float32,
    )

    self.assertNotIn("kernel_scale", pure["linear"])
    self.assertEqual(pure["linear"]["kernel"].dtype, jnp.bfloat16)
    self.assertEqual(pure["linear"]["kernel"].shape, (4, 2))
    np.testing.assert_allclose(
        np.array(pure["linear"]["kernel"]),
        np.array(expected_kernel),
        rtol=1e-3,
        atol=1e-3,
    )
    self.assertIn("bias", pure["linear"])
    self.assertEqual(pure["linear"]["bias"].dtype, jnp.bfloat16)
    np.testing.assert_array_equal(np.array(pure["linear"]["bias"]), np.array(bias))

  def test_load_fp8_checkpoint_into_fp8_nnx_model(self):
    """Loading an FP8 checkpoint into an FP8 NNX model preserves FP8 kernel and scale."""

    class FP8Model(nnx.Module):

      def __init__(self, rngs: nnx.Rngs):
        self.linear = nnx.Linear(4, 2, rngs=rngs, dtype=jnp.bfloat16, param_dtype=jnp.float8_e4m3fn)
        self.linear.kernel_scale = nnx.Param(jnp.ones((), dtype=jnp.float32))

    model = FP8Model(rngs=nnx.Rngs(0))
    _, params_abstract, _ = nnx.split(model, nnx.Param, ...)

    fp8_kernel = jnp.array([[0.25, 0.5], [1.0, 1.5], [0.125, 0.75], [2.0, 0.5]], dtype=jnp.float8_e4m3fn)
    scale = jnp.array(3.5, dtype=jnp.float32)
    bias = jnp.zeros((2,), dtype=jnp.float8_e4m3fn)

    ckpt_weights = {
        "linear": {
            "kernel": fp8_kernel,
            "kernel_scale": scale,
            "bias": bias,
        }
    }

    pure = self._save_and_restore_checkpoint("fp8_to_fp8_ckpt", ckpt_weights, params_abstract)

    self.assertIn("kernel_scale", pure["linear"])
    self.assertEqual(pure["linear"]["kernel"].dtype, jnp.float8_e4m3fn)
    self.assertEqual(pure["linear"]["kernel_scale"].dtype, jnp.float32)
    np.testing.assert_array_equal(np.array(pure["linear"]["kernel"]), np.array(fp8_kernel))
    np.testing.assert_array_equal(np.array(pure["linear"]["kernel_scale"]), np.array(scale))

  def test_load_fp8_checkpoint_into_bf16_linen_dict(self):
    """Loading an FP8 checkpoint into a BF16 Linen parameter dict restores dequantized BF16 weights."""
    target_weights = {
        "params": {
            "linear": {
                "kernel": jax.ShapeDtypeStruct(shape=(4, 2), dtype=jnp.bfloat16),
                "bias": jax.ShapeDtypeStruct(shape=(2,), dtype=jnp.bfloat16),
            }
        }
    }

    fp8_kernel = jnp.array([[0.5, 1.0], [0.25, 0.75], [1.5, 0.125], [0.5, 2.0]], dtype=jnp.float8_e4m3fn)
    scale = jnp.array(0.5, dtype=jnp.float32)
    bias = jnp.zeros((2,), dtype=jnp.bfloat16)

    ckpt_weights = {
        "params": {
            "linear": {
                "kernel": fp8_kernel,
                "kernel_scale": scale,
                "bias": bias,
            }
        }
    }

    # Hand-derived expectation: fp8_kernel * scalar scale (0.5):
    # [[0.5, 1.0], [0.25, 0.75], [1.5, 0.125], [0.5, 2.0]] * 0.5
    # = [[0.25, 0.5], [0.125, 0.375], [0.75, 0.0625], [0.25, 1.0]]
    expected_kernel = np.array(
        [[0.25, 0.5], [0.125, 0.375], [0.75, 0.0625], [0.25, 1.0]],
        dtype=np.float32,
    )
    restored = self._save_and_restore_checkpoint("fp8_linen_ckpt", ckpt_weights, target_weights, is_bare=False)

    self.assertNotIsInstance(restored, nnx.State)
    self.assertIn("params", restored)
    self.assertNotIn("kernel_scale", restored["params"]["linear"])
    self.assertEqual(restored["params"]["linear"]["kernel"].dtype, jnp.bfloat16)
    np.testing.assert_allclose(
        np.array(restored["params"]["linear"]["kernel"]),
        np.array(expected_kernel),
        rtol=1e-3,
        atol=1e-3,
    )

  def test_load_fp8_checkpoint_with_per_channel_scale_into_bf16_model(self):
    """Loading an FP8 checkpoint with per-channel scale restores dequantized BF16 weights and drops scale."""

    class BF16Model(nnx.Module):

      def __init__(self, rngs: nnx.Rngs):
        self.linear = nnx.Linear(4, 2, rngs=rngs, dtype=jnp.bfloat16, param_dtype=jnp.bfloat16)

    model = BF16Model(rngs=nnx.Rngs(0))
    _, params_abstract, _ = nnx.split(model, nnx.Param, ...)

    fp8_kernel = jnp.array([[0.25, 0.5], [1.0, 1.5], [0.125, 0.75], [2.0, 3.0]], dtype=jnp.float8_e4m3fn)
    scale = jnp.array([2.0, 0.5], dtype=jnp.float32)
    bias = jnp.array([0.1, -0.2], dtype=jnp.bfloat16)

    ckpt_weights = {
        "linear": {
            "kernel": fp8_kernel,
            "kernel_scale": scale,
            "bias": bias,
        }
    }

    pure = self._save_and_restore_checkpoint("fp8_per_channel_ckpt", ckpt_weights, params_abstract)
    # Hand-derived expectation: fp8_kernel (4, 2) * per-channel scale (2,) [2.0, 0.5]
    # Column 0 scaled by 2.0: [0.25, 1.0, 0.125, 2.0] * 2.0 = [0.5, 2.0, 0.25, 4.0]
    # Column 1 scaled by 0.5: [0.5, 1.5, 0.75, 3.0] * 0.5 = [0.25, 0.75, 0.375, 1.5]
    expected_kernel = np.array(
        [[0.5, 0.25], [2.0, 0.75], [0.25, 0.375], [4.0, 1.5]],
        dtype=np.float32,
    )

    self.assertNotIn("kernel_scale", pure["linear"])
    self.assertEqual(pure["linear"]["kernel"].dtype, jnp.bfloat16)
    self.assertEqual(pure["linear"]["kernel"].shape, (4, 2))
    np.testing.assert_allclose(
        np.array(pure["linear"]["kernel"]),
        np.array(expected_kernel),
        rtol=1e-3,
        atol=1e-3,
    )

  def test_load_fp8_checkpoint_with_blockwise_scales_into_bf16_model(self):
    """Loading an FP8 checkpoint with 2D block scales restores dequantized BF16 weights and drops scale."""

    class BF16Model(nnx.Module):

      def __init__(self, rngs: nnx.Rngs):
        self.linear = nnx.Linear(4, 4, rngs=rngs, dtype=jnp.bfloat16, param_dtype=jnp.bfloat16)

    model = BF16Model(rngs=nnx.Rngs(0))
    _, params_abstract, _ = nnx.split(model, nnx.Param, ...)

    fp8_kernel = jnp.array(
        [[1.0, 2.0, 3.0, 4.0], [0.5, 1.5, 2.5, 3.5], [0.25, 0.75, 1.25, 1.75], [2.0, 1.0, 0.5, 0.25]],
        dtype=jnp.float8_e4m3fn,
    )
    scale = jnp.array([[0.5, 1.0], [2.0, 0.25]], dtype=jnp.float32)

    ckpt_weights = {
        "linear": {
            "kernel": fp8_kernel,
            "kernel_scale": scale,
        }
    }

    pure = self._save_and_restore_checkpoint("fp8_blockwise_ckpt", ckpt_weights, params_abstract)
    # Hand-derived expectation: fp8_kernel (4, 4) * 2D block scale (2, 2) with 2x2 blocks:
    # Block (0, 0) scale 0.5: [[1.0, 2.0], [0.5, 1.5]] * 0.5 = [[0.5, 1.0], [0.25, 0.75]]
    # Block (0, 1) scale 1.0: [[3.0, 4.0], [2.5, 3.5]] * 1.0 = [[3.0, 4.0], [2.5, 3.5]]
    # Block (1, 0) scale 2.0: [[0.25, 0.75], [2.0, 1.0]] * 2.0 = [[0.5, 1.5], [4.0, 2.0]]
    # Block (1, 1) scale 0.25: [[1.25, 1.75], [0.5, 0.25]] * 0.25 = [[0.3125, 0.4375], [0.125, 0.0625]]
    expected_kernel = np.array(
        [
            [0.5, 1.0, 3.0, 4.0],
            [0.25, 0.75, 2.5, 3.5],
            [0.5, 1.5, 0.3125, 0.4375],
            [4.0, 2.0, 0.125, 0.0625],
        ],
        dtype=np.float32,
    )

    self.assertNotIn("kernel_scale", pure["linear"])
    self.assertEqual(pure["linear"]["kernel"].dtype, jnp.bfloat16)
    self.assertEqual(pure["linear"]["kernel"].shape, (4, 4))
    np.testing.assert_allclose(
        np.array(pure["linear"]["kernel"]),
        np.array(expected_kernel),
        rtol=1e-3,
        atol=1e-3,
    )

  def test_load_fp8_checkpoint_with_moe_scales_into_bf16_model(self):
    """Loading an FP8 checkpoint with 3D block and per-expert MoE scales restores dequantized BF16 weights."""
    target_weights = {
        "params": {
            "moe": {
                "kernel": jax.ShapeDtypeStruct(shape=(2, 4, 4), dtype=jnp.bfloat16),
            }
        }
    }

    # Asymmetric FP8 kernel (2, 4, 4):
    # - Expert 0 differs from Expert 1
    # - Every 2x2 scale block differs from its neighbours
    # - Asymmetric under transpose of axes (1, 2)
    # - All values exactly representable in float8_e4m3fn
    fp8_kernel = jnp.array(
        [
            # Expert 0 (4, 4):
            [
                [0.5, 1.0, 1.5, 2.0],
                [2.5, 3.0, 3.5, 4.0],
                [1.0, 1.5, 2.0, 2.5],
                [3.0, 3.5, 4.0, 0.5],
            ],
            # Expert 1 (4, 4):
            [
                [1.5, 2.0, 2.5, 3.0],
                [0.5, 1.0, 1.5, 2.0],
                [3.5, 4.0, 0.5, 1.0],
                [2.0, 2.5, 3.0, 3.5],
            ],
        ],
        dtype=jnp.float8_e4m3fn,
    )

    # 3D block scale (2, 2, 2) with 2x2 blocks per expert, asymmetric under transpose
    scale_blockwise = jnp.array(
        [
            # Expert 0:
            [[0.5, 1.0], [2.0, 1.5]],
            # Expert 1:
            [[1.0, 2.0], [0.5, 4.0]],
        ],
        dtype=jnp.float32,
    )
    # Per-expert scale (2,)
    scale_per_expert = jnp.array([2.0, 0.5], dtype=jnp.float32)

    # Hand-derived expectation for 3D blockwise:
    # Expert 0:
    # block (0, 0) scale 0.5: [[0.5, 1.0], [2.5, 3.0]] * 0.5 = [[0.25, 0.5], [1.25, 1.5]]
    # block (0, 1) scale 1.0: [[1.5, 2.0], [3.5, 4.0]] * 1.0 = [[1.5, 2.0], [3.5, 4.0]]
    # block (1, 0) scale 2.0: [[1.0, 1.5], [3.0, 3.5]] * 2.0 = [[2.0, 3.0], [6.0, 7.0]]
    # block (1, 1) scale 1.5: [[2.0, 2.5], [4.0, 0.5]] * 1.5 = [[3.0, 3.75], [6.0, 0.75]]
    # Expert 1:
    # block (0, 0) scale 1.0: [[1.5, 2.0], [0.5, 1.0]] * 1.0 = [[1.5, 2.0], [0.5, 1.0]]
    # block (0, 1) scale 2.0: [[2.5, 3.0], [1.5, 2.0]] * 2.0 = [[5.0, 6.0], [3.0, 4.0]]
    # block (1, 0) scale 0.5: [[3.5, 4.0], [2.0, 2.5]] * 0.5 = [[1.75, 2.0], [1.0, 1.25]]
    # block (1, 1) scale 4.0: [[0.5, 1.0], [3.0, 3.5]] * 4.0 = [[2.0, 4.0], [12.0, 14.0]]
    expected_blockwise = np.array(
        [
            [
                [0.25, 0.5, 1.5, 2.0],
                [1.25, 1.5, 3.5, 4.0],
                [2.0, 3.0, 3.0, 3.75],
                [6.0, 7.0, 6.0, 0.75],
            ],
            [
                [1.5, 2.0, 5.0, 6.0],
                [0.5, 1.0, 3.0, 4.0],
                [1.75, 2.0, 2.0, 4.0],
                [1.0, 1.25, 12.0, 14.0],
            ],
        ],
        dtype=np.float32,
    )

    # Hand-derived expectation for per-expert:
    # Expert 0 scaled by 2.0:
    # [[0.5, 1.0, 1.5, 2.0], [2.5, 3.0, 3.5, 4.0], [1.0, 1.5, 2.0, 2.5], [3.0, 3.5, 4.0, 0.5]] * 2.0
    # = [[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0], [2.0, 3.0, 4.0, 5.0], [6.0, 7.0, 8.0, 1.0]]
    # Expert 1 scaled by 0.5:
    # [[1.5, 2.0, 2.5, 3.0], [0.5, 1.0, 1.5, 2.0], [3.5, 4.0, 0.5, 1.0], [2.0, 2.5, 3.0, 3.5]] * 0.5
    # = [[0.75, 1.0, 1.25, 1.5], [0.25, 0.5, 0.75, 1.0], [1.75, 2.0, 0.25, 0.5], [1.0, 1.25, 1.5, 1.75]]
    expected_per_expert = np.array(
        [
            [
                [1.0, 2.0, 3.0, 4.0],
                [5.0, 6.0, 7.0, 8.0],
                [2.0, 3.0, 4.0, 5.0],
                [6.0, 7.0, 8.0, 1.0],
            ],
            [
                [0.75, 1.0, 1.25, 1.5],
                [0.25, 0.5, 0.75, 1.0],
                [1.75, 2.0, 0.25, 0.5],
                [1.0, 1.25, 1.5, 1.75],
            ],
        ],
        dtype=np.float32,
    )

    test_cases = [
        ("blockwise", scale_blockwise, expected_blockwise),
        ("per_expert", scale_per_expert, expected_per_expert),
    ]

    for scale_name, scale, expected_kernel in test_cases:
      ckpt_weights = {
          "params": {
              "moe": {
                  "kernel": fp8_kernel,
                  "kernel_scale": scale,
              }
          }
      }
      restored = self._save_and_restore_checkpoint(
          f"fp8_moe_{scale_name}_ckpt", ckpt_weights, target_weights, is_bare=False
      )

      self.assertNotIn("kernel_scale", restored["params"]["moe"])
      self.assertEqual(restored["params"]["moe"]["kernel"].dtype, jnp.bfloat16)
      self.assertEqual(restored["params"]["moe"]["kernel"].shape, (2, 4, 4))
      np.testing.assert_allclose(
          np.array(restored["params"]["moe"]["kernel"]),
          expected_kernel,
          rtol=1e-3,
          atol=1e-3,
      )

  def test_load_fp8_checkpoint_shape_mismatch_raises(self):
    """Loading an FP8 checkpoint with incompatible weight shape raises a descriptive ValueError."""

    class BF16Model(nnx.Module):

      def __init__(self, rngs: nnx.Rngs):
        self.linear = nnx.Linear(4, 2, rngs=rngs, dtype=jnp.bfloat16, param_dtype=jnp.bfloat16)

    model = BF16Model(rngs=nnx.Rngs(0))
    _, params_abstract, _ = nnx.split(model, nnx.Param, ...)

    ckpt_weights = {
        "linear": {
            "kernel": jnp.zeros((4, 3), dtype=jnp.float8_e4m3fn),
            "kernel_scale": jnp.array(1.0, dtype=jnp.float32),
        }
    }

    with self.assertRaisesRegex(ValueError, r"shape \(4, 3\) but the model expects \(4, 2\)"):
      self._save_and_restore_checkpoint("mismatched_ckpt", ckpt_weights, params_abstract)

  def test_augment_want_with_scales_flat_linen_checkpoint(self):
    """Verifies that flat Linen checkpoints without an inner 'params' key correctly traverse line 700."""
    want = {
        "params": {
            "linear": {
                "kernel": jax.ShapeDtypeStruct(shape=(4, 2), dtype=jnp.bfloat16),
            }
        }
    }
    # In a flat Linen checkpoint, stored.get("params") contains layer dicts directly (no inner "params" key).
    stored = {
        "params": {
            "linear": {
                "kernel": jax.ShapeDtypeStruct(shape=(4, 2), dtype=jnp.float8_e4m3fn),
                "kernel_scale": jax.ShapeDtypeStruct(shape=(), dtype=jnp.float32),
            }
        }
    }
    # This call directly exercises checkpointing.py:700:
    # `if not is_nnx and "params" in want and isinstance(meta_weights, dict) and "params" not in meta_weights:`
    augmented = checkpointing._augment_want_with_scales(  # pylint: disable=protected-access
        want, stored, is_nnx=False, restore_key="params"
    )
    self.assertIn("params", augmented)
    self.assertIn("kernel_scale", augmented["params"]["linear"])
    self.assertEqual(augmented["params"]["linear"]["kernel_scale"].shape, ())
    self.assertEqual(augmented["params"]["linear"]["kernel_scale"].dtype, jnp.float32)

  @mock.patch.object(checkpointing.ocp, "load")
  @mock.patch.object(checkpointing.ocp, "metadata")
  def test_load_fp8_flat_linen_checkpoint(self, mock_metadata_fn, mock_load_fn):
    """Loading an FP8 checkpoint with flat Linen weights exercises checkpointing.py:700 in restore flow."""
    want = {
        "params": {
            "linear": {
                "kernel": jax.ShapeDtypeStruct(shape=(4, 2), dtype=jnp.bfloat16),
            }
        }
    }
    fp8_kernel = jnp.array([[0.5, 1.0], [0.25, 0.75], [1.5, 0.125], [0.5, 2.0]], dtype=jnp.float8_e4m3fn)
    scale = jnp.array(0.5, dtype=jnp.float32)

    # Stored metadata has flat Linen layout: stored["params"] has no inner "params" key
    mock_meta = mock.MagicMock()
    mock_meta.metadata = {
        "params": {
            "linear": {
                "kernel": jax.ShapeDtypeStruct(shape=(4, 2), dtype=jnp.float8_e4m3fn),
                "kernel_scale": jax.ShapeDtypeStruct(shape=(), dtype=jnp.float32),
            }
        }
    }
    mock_metadata_fn.return_value = mock_meta

    # ocp.load returns the loaded pytree matching the augmented target
    mock_load_fn.return_value = {
        "params": {
            "params": {
                "linear": {
                    "kernel": fp8_kernel,
                    "kernel_scale": scale,
                }
            }
        }
    }

    restored = checkpointing.load_params_from_path(str(self.tmp_dir / "flat_linen_ckpt"), want, 8)

    # Verify that line 700 augmented want["params"] with kernel_scale
    mock_load_fn.assert_called_once()
    called_target = mock_load_fn.call_args[0][1]
    self.assertIn("kernel_scale", called_target["params"]["params"]["linear"])

    # Hand-derived expectation: fp8_kernel * scalar scale (0.5):
    # [[0.5, 1.0], [0.25, 0.75], [1.5, 0.125], [0.5, 2.0]] * 0.5
    # = [[0.25, 0.5], [0.125, 0.375], [0.75, 0.0625], [0.25, 1.0]]
    expected_kernel = np.array(
        [[0.25, 0.5], [0.125, 0.375], [0.75, 0.0625], [0.25, 1.0]],
        dtype=np.float32,
    )

    self.assertIn("params", restored)
    self.assertNotIn("kernel_scale", restored["params"]["linear"])
    self.assertEqual(restored["params"]["linear"]["kernel"].dtype, jnp.bfloat16)
    np.testing.assert_allclose(
        np.array(restored["params"]["linear"]["kernel"]),
        expected_kernel,
        rtol=1e-3,
        atol=1e-3,
    )

  def test_scale_sharding_derivation(self):
    """Tests that _scale_sharding correctly derives shardings across multi-axis meshes."""
    devices = np.array(jax.devices()[:1]).reshape((1, 1))
    mesh = jax.sharding.Mesh(devices, ("fsdp", "tensor"))

    # 1. Unsharded / None
    self.assertIsNone(checkpointing._scale_sharding(None, (16, 4)))  # pylint: disable=protected-access

    # 2. Divisible block scale: retains divisible axes
    weight_sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec("fsdp", "tensor"))
    scale_sharding = checkpointing._scale_sharding(weight_sharding, (16, 4))  # pylint: disable=protected-access
    self.assertIsInstance(scale_sharding, jax.sharding.NamedSharding)
    self.assertEqual(scale_sharding.mesh, mesh)
    self.assertEqual(scale_sharding.spec, jax.sharding.PartitionSpec("fsdp", "tensor"))

    # 3. Scalar scale (rank 0): falls back to replicated P()
    scalar_sharding = checkpointing._scale_sharding(weight_sharding, ())  # pylint: disable=protected-access
    self.assertIsInstance(scalar_sharding, jax.sharding.NamedSharding)
    self.assertEqual(scalar_sharding.spec, jax.sharding.PartitionSpec())

    # 4. 1D per-channel scale (rank 1): falls back to replicated P()
    channel_sharding = checkpointing._scale_sharding(weight_sharding, (4,))  # pylint: disable=protected-access
    self.assertIsInstance(channel_sharding, jax.sharding.NamedSharding)
    self.assertEqual(channel_sharding.spec, jax.sharding.PartitionSpec())

    # 5. 4D MoE block scale with leading unpartitioned dims
    moe_weight_sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(None, None, "fsdp", "tensor"))
    moe_scale_sharding = checkpointing._scale_sharding(moe_weight_sharding, (16, 10, 16, 4))  # pylint: disable=protected-access
    self.assertIsInstance(moe_scale_sharding, jax.sharding.NamedSharding)
    self.assertEqual(moe_scale_sharding.spec, jax.sharding.PartitionSpec(None, None, "fsdp", "tensor"))


class FlatMoeWeightsLoadTest(parameterized.TestCase):
  """load_params_from_path converts 3D/4D routed-expert weights to the moe_flat_fsdp_weights layout."""

  def setUp(self):
    """Builds an (fsdp, expert=2) mesh and random 3D/4D routed-expert weights."""
    super().setUp()
    if jax.device_count() < 4 or jax.device_count() % 2:
      self.skipTest("Needs an even number (>= 4) of devices for an (fsdp, expert=2) mesh.")
    self.tmp_dir = epath.Path(self.create_tempdir().full_path)
    devices = np.array(jax.devices()).reshape((jax.device_count() // 2, 2))
    self.mesh = Mesh(devices, ("fsdp", "expert"))
    self.num_experts, self.layers, self.rows, self.cols = 4, 3, 4 * jax.device_count(), 16
    rng = np.random.RandomState(0)
    # Scanned decoder MoE [E, L, rows, cols] and unscanned MTP MoE [E, rows, cols], as in a 3D checkpoint.
    self.wi_0 = rng.randn(self.num_experts, self.layers, self.rows, self.cols).astype(np.float32)
    self.wo = rng.randn(self.num_experts, self.cols, self.rows).astype(np.float32)

  def _flat_target(self, shape):
    return jax.ShapeDtypeStruct(
        shape,
        jnp.float32,
        sharding=NamedSharding(self.mesh, PartitionSpec(("expert", "fsdp"), *([None] * (len(shape) - 1)))),
    )

  def _load(self, ckpt_weights, convert_flat_moe_weights, linen=False):
    """Saves `ckpt_weights` as a checkpoint and loads it into a flat NNX (or Linen) params target."""
    path = self.tmp_dir / f"ckpt_{convert_flat_moe_weights}"
    ocp.PyTreeCheckpointer(use_ocdbt=True, use_zarr3=True).save(path, {"params": {"params": ckpt_weights}}, force=True)
    # NNX params state, as load_state_if_possible passes it (training is NNX-only).
    target = nnx.State(
        {
            "decoder": {
                "MoeBlock_0": {
                    "wi_0": nnx.Param(self._flat_target((self.num_experts * self.rows, self.layers, self.cols)))
                }
            },
            "mtp": {"MoeBlock_0": {"wo": nnx.Param(self._flat_target((self.num_experts * self.cols, self.rows)))}},
        }
    )
    if linen:
      # A Linen TrainState.params target is keyed by collection.
      target = {"params": nnx.to_pure_dict(target)}
    restored = checkpointing.load_params_from_path(
        str(path), target, 8, convert_flat_moe_weights=convert_flat_moe_weights
    )
    return restored["params"] if linen else nnx.to_pure_dict(restored)

  def _ckpt_3d(self):
    return {"decoder": {"MoeBlock_0": {"wi_0": self.wi_0}}, "mtp": {"MoeBlock_0": {"wo": self.wo}}}

  @parameterized.named_parameters(("nnx", False), ("linen", True))
  def test_3d_checkpoint_converted_to_flat(self, linen):
    restored = self._load(self._ckpt_3d(), convert_flat_moe_weights=True, linen=linen)
    wi_0 = restored["decoder"]["MoeBlock_0"]["wi_0"]
    wo = restored["mtp"]["MoeBlock_0"]["wo"]
    expected_wi_0 = self.wi_0.transpose(0, 2, 1, 3).reshape((self.num_experts * self.rows, self.layers, self.cols))
    np.testing.assert_array_equal(np.asarray(wi_0), expected_wi_0)
    np.testing.assert_array_equal(np.asarray(wo), self.wo.reshape((self.num_experts * self.cols, self.rows)))
    self.assertEqual(wi_0.sharding.spec, PartitionSpec(("expert", "fsdp"), None, None))
    self.assertEqual(wo.sharding.spec, PartitionSpec(("expert", "fsdp"), None))

  def test_flat_checkpoint_loads_unchanged(self):
    flat = {
        "decoder": {
            "MoeBlock_0": {
                "wi_0": self.wi_0.transpose(0, 2, 1, 3).reshape((self.num_experts * self.rows, self.layers, self.cols))
            }
        },
        "mtp": {"MoeBlock_0": {"wo": self.wo.reshape((self.num_experts * self.cols, self.rows))}},
    }
    restored = self._load(flat, convert_flat_moe_weights=True)
    np.testing.assert_array_equal(
        np.asarray(restored["decoder"]["MoeBlock_0"]["wi_0"]), flat["decoder"]["MoeBlock_0"]["wi_0"]
    )
    np.testing.assert_array_equal(np.asarray(restored["mtp"]["MoeBlock_0"]["wo"]), flat["mtp"]["MoeBlock_0"]["wo"])

  def test_no_conversion_without_flag(self):
    """With the flag off the load path is unchanged: a 3D checkpoint into a flat target is a shape mismatch."""
    with self.assertRaises(ValueError):
      self._load(self._ckpt_3d(), convert_flat_moe_weights=False)

  def test_convert_replicated_target(self):
    """A replicated flat target (empty PartitionSpec) converts without indexing past the spec."""
    x = jnp.asarray(self.wi_0)
    target = jax.ShapeDtypeStruct(
        (self.num_experts * self.rows, self.layers, self.cols),
        jnp.float32,
        sharding=NamedSharding(self.mesh, PartitionSpec()),
    )
    out = checkpointing._flat_moe_convert(x, target)  # pylint: disable=protected-access
    expected = self.wi_0.transpose(0, 2, 1, 3).reshape(target.shape)
    np.testing.assert_array_equal(np.asarray(out), expected)

  def test_restore_plan_single_axis_dim0(self):
    """With a size-one expert axis dim 0 is just "fsdp": restore with the rows dim sharded, not the expert dim."""
    stored = jax.ShapeDtypeStruct(self.wi_0.shape, jnp.float32)
    want = jax.ShapeDtypeStruct(
        (self.num_experts * self.rows, self.layers, self.cols),
        jnp.float32,
        sharding=NamedSharding(self.mesh, PartitionSpec("fsdp", None, None)),
    )
    plan = checkpointing._flat_moe_restore_plan({"wi_0": want}, {"wi_0": stored})  # pylint: disable=protected-access
    self.assertEqual(plan[("wi_0",)][1].sharding.spec, PartitionSpec(None, None, "fsdp", None))

  def test_restore_plan_wo_shards_embed_dim_last(self):
    """Restoring 3D/4D `wo` into flat layout shards FSDP on the last (`embed`) dim to match 3D checkpoints."""
    e, l, mlp, emb = self.num_experts, self.layers, self.cols, self.rows
    want = {
        "wi_0": self._flat_target((e * emb, l, mlp)),
        "wo": self._flat_target((e * mlp, l, emb)),
        "mtp": {"wo": self._flat_target((e * mlp, emb))},
        "single_axis": {
            "wo": jax.ShapeDtypeStruct(
                (e * mlp, l, emb), jnp.float32, sharding=NamedSharding(self.mesh, PartitionSpec("fsdp", None, None))
            )
        },
    }
    stored = {
        "wi_0": jax.ShapeDtypeStruct((e, l, emb, mlp), jnp.float32),
        "wo": jax.ShapeDtypeStruct((e, l, mlp, emb), jnp.float32),
        "mtp": {"wo": jax.ShapeDtypeStruct((e, mlp, emb), jnp.float32)},
        "single_axis": {"wo": jax.ShapeDtypeStruct((e, l, mlp, emb), jnp.float32)},
    }
    plan = checkpointing._flat_moe_restore_plan(want, stored)  # pylint: disable=protected-access
    self.assertEqual(plan[("wi_0",)][1].sharding.spec, PartitionSpec("expert", None, "fsdp", None))
    self.assertEqual(plan[("wo",)][1].sharding.spec, PartitionSpec("expert", None, None, "fsdp"))
    self.assertEqual(plan[("mtp", "wo")][1].sharding.spec, PartitionSpec("expert", None, "fsdp"))
    self.assertEqual(plan[("single_axis", "wo")][1].sharding.spec, PartitionSpec(None, None, None, "fsdp"))
    wo_ref = np.arange(e * l * mlp * emb, dtype=np.float32).reshape(e, l, mlp, emb)
    wo_arr = jax.device_put(jnp.asarray(wo_ref), plan[("wo",)][1].sharding)
    flat_wo = checkpointing._flat_moe_convert(wo_arr, want["wo"])  # pylint: disable=protected-access
    np.testing.assert_array_equal(np.asarray(flat_wo), wo_ref.transpose(0, 2, 1, 3).reshape(e * mlp, l, emb))

    plan_mlp = checkpointing._flat_moe_restore_plan(  # pylint: disable=protected-access
        want, stored, wo_shard_on_embed=False
    )
    self.assertEqual(plan_mlp[("wo",)][1].sharding.spec, PartitionSpec("expert", None, "fsdp", None))
    self.assertEqual(plan_mlp[("mtp", "wo")][1].sharding.spec, PartitionSpec("expert", "fsdp", None))
    self.assertEqual(plan_mlp[("single_axis", "wo")][1].sharding.spec, PartitionSpec(None, None, "fsdp", None))


if __name__ == "__main__":
  absltest.main()
