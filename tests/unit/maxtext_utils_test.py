# Copyright 2023–2025 Google LLC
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

"""Tests for the common MaxText utilities"""

from collections.abc import Callable
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any, Sequence
import unittest
from unittest.mock import MagicMock, Mock, patch
from flax import linen as nn
from flax import nnx
from flax.core.scope import FrozenVariableDict
from flax.training import train_state
import jax
from jax import random, vmap
from jax.experimental import mesh_utils
import jax.numpy as jnp
from jax.sharding import AxisType, Mesh, NamedSharding, PartitionSpec
from maxtext.common import train_state_nnx
from maxtext.configs import pyconfig
from maxtext.common.common_types import DecoderBlockType, ShardMode
from maxtext.inference import inference_utils
from maxtext.utils import max_utils
from maxtext.common import checkpointing
from maxtext.utils import maxtext_utils
from maxtext.utils import maxtext_utils_nnx
from maxtext.utils import model_creation_utils
from maxtext.common.data_loader import DataLoader
from maxtext.input_pipeline.synthetic_data_processing import SyntheticDataIterator
from maxtext.trainers.pre_train import train as pre_train
from maxtext.utils import sharding
from maxtext.utils import train_utils
from maxtext.utils.sharding import assert_params_sufficiently_sharded, get_formatted_sharding_annotations
from tests.utils.test_helpers import get_test_config_path
import numpy as np
import optax
import pytest


class TestGradientClipping(unittest.TestCase):
  """test class for gradient clipping"""

  def test_grad_clipping_with_no_fp8_stats(self):
    raw_grads = {
        "params": jnp.array([3.0, -4.0]),
        "wi_0": jnp.array([5.0, -6.0]),
    }
    clipped_grads = maxtext_utils.apply_gradient_clipping(raw_grads, None, 1.0)
    for param_name, param_val in raw_grads.items():
      # The grads should all be clipped and not equal to what they were before
      self.assertFalse(jnp.array_equal(param_val, clipped_grads[param_name]))

  def test_fp8_stats_not_clipped_but_others_are(self):
    raw_grads = {
        "params": {
            "wi_0": jnp.array([5.0, -6.0]),
            "wi_1": jnp.array([7.0, -8.0]),
        }
    }
    # Create the reference for how the params would be clipped if no fp8 stats were present
    expected_clipped_grads = maxtext_utils.apply_gradient_clipping(raw_grads, None, 1.0)

    raw_grads[maxtext_utils.OVERWRITE_WITH_GRADIENT] = {
        "amax_history_wi_0": jnp.array([3.0, -4.0]),
        "scale_wi_0": jnp.array([13.2, -4.4]),
    }
    clipped_grads = maxtext_utils.apply_gradient_clipping(raw_grads, None, 1.0)

    # Check all non-fp8 parameters have been clipped in a manner as if the fp8 stats were not present at all
    for param_name in raw_grads["params"]:
      self.assertTrue(
          jnp.array_equal(
              expected_clipped_grads["params"][param_name],
              clipped_grads["params"][param_name],
          )
      )

    # Then check all fp8 parameters were not clipped at all
    for param_name, raw_value in raw_grads[maxtext_utils.OVERWRITE_WITH_GRADIENT].items():
      self.assertTrue(
          jnp.array_equal(
              raw_value,
              clipped_grads[maxtext_utils.OVERWRITE_WITH_GRADIENT][param_name],
          )
      )


class TestIntermediateValueRetrieval(unittest.TestCase):
  """test class for IntermediateValueRetrieval"""

  def setUp(self):
    self.mock_model = MagicMock(name="Transformer")

    # 2. Create the Decoder Mock
    self.mock_decoder = MagicMock(name="Decoder")
    self.mock_model.decoder = self.mock_decoder
    self.mock_layer = MagicMock(name="Layer")
    self.mock_decoder.get_layers.return_value = [self.mock_layer]
    self.self_attention = MagicMock(name="Attention", spec=[])
    self.mock_layer.self_attention = self.self_attention

  def test_valid_intermediate_key(self):
    expected_sowed_data = [0.1, 0.5, 0.9]
    mock_sowed_variable = Mock(name="out_projection_activations")
    mock_sowed_variable.get_value.return_value = (expected_sowed_data,)

    self.self_attention.out_projection_activations = mock_sowed_variable

    result = maxtext_utils.get_intermediate_value(self.mock_model, "out_projection_activations")

    self.assertEqual(result, expected_sowed_data)

  def test_clear_intermediate_key(self):
    expected_sowed_data = [0.1, 0.5, 0.9]
    mock_sowed_variable = Mock(name="out_projection_activations")
    mock_sowed_variable.get_value.return_value = (expected_sowed_data,)

    self.self_attention.out_projection_activations = mock_sowed_variable

    result = maxtext_utils.get_intermediate_value(self.mock_model, "out_projection_activations", clear=True)

    self.assertEqual(result, expected_sowed_data)
    self.assertFalse(hasattr(self.self_attention, "out_projection_activations"))

  def test_returns_default_if_sow_did_not_happen(self):
    """
    Simulate a scenario where the model ran, but this specific key
    was NOT sowed (or the layer was skipped).
    """

    result = maxtext_utils.get_intermediate_value(self.mock_model, "out_projection_activations", default="MyDefault")

    self.assertEqual(result, "MyDefault")

  def test_unknown_key_raises_value_error(self):
    with self.assertRaises(ValueError) as cm:
      maxtext_utils.get_intermediate_value(self.mock_model, "some_random_layer_name")

    self.assertEqual(str(cm.exception), "Incorrect nested_key: some_random_layer_name")


class TestNestedValueRetrieval(unittest.TestCase):
  """test class for NestedValueRetrieval"""

  def setUp(self):
    self.test_dict = {
        "level1": {
            "level2": {
                "key": 0.1,
            }
        },
        "empty_level": {},
    }

  def test_valid_nested_key(self):
    nested_key = ("level1", "level2", "key")
    expected_value = 0.1
    result = maxtext_utils.get_nested_value(self.test_dict, nested_key, 0.0)
    self.assertEqual(result, expected_value)

  def test_invalid_nested_key(self):
    nested_key = ("level1", "nonexistent", "key")
    expected_value = 0.0
    result = maxtext_utils.get_nested_value(self.test_dict, nested_key, 0.0)
    self.assertEqual(result, expected_value)

  def test_empty_level(self):
    nested_key = ("empty_level", "key")
    expected_value = None
    result = maxtext_utils.get_nested_value(self.test_dict, nested_key)
    self.assertEqual(result, expected_value)


class UpdateStateParamTest(unittest.TestCase):

  def setUp(self):
    self.model = nn.Dense(features=5)
    self.initial_params = {
        "layers": {
            "layer_0": {"bias": jnp.array([1.0, 1.0])},
            "layer_1": {"bias": jnp.array([2.0, 2.0])},
        },
        "decoder": {"gate": {"bias": jnp.array([0.5, 0.5])}},
    }
    self.state = train_state.TrainState(
        step=0,
        apply_fn=self.model.apply,
        params=self.initial_params,
        tx=None,
        opt_state={},
    )

  def test_update_mode_add(self):
    target_path = ("decoder", "gate", "bias")
    update_value = jnp.array([0.1, 0.2])
    new_state = maxtext_utils.update_state_param(self.state, target_path, update_value)

    expected = jnp.array([0.6, 0.7])
    actual = new_state.params["decoder"]["gate"]["bias"]
    self.assertTrue(jnp.allclose(actual, expected))

    # Other values are untouched
    original_layer_0 = self.state.params["layers"]["layer_0"]["bias"]  # pylint: disable=unsubscriptable-object
    new_layer_0 = new_state.params["layers"]["layer_0"]["bias"]
    self.assertTrue(jnp.array_equal(original_layer_0, new_layer_0))
    original_layer_1 = self.state.params["layers"]["layer_1"]["bias"]  # pylint: disable=unsubscriptable-object
    new_layer_1 = new_state.params["layers"]["layer_1"]["bias"]
    self.assertTrue(jnp.array_equal(original_layer_1, new_layer_1))

  def test_invalid_path_does_nothing(self):
    """If path doesn't exist (or is wrong), nothing should happen."""
    # Note: tree_map only iterates over EXISTING leaves. If path is wrong,
    # the if condition inside never triggers.
    target_path = ("decoder", "non_existent", "bias")
    new_state = maxtext_utils.update_state_param(self.state, target_path, jnp.array([1.0]))

    self.assertTrue(jax.tree_util.tree_all(jax.tree_util.tree_map(jnp.array_equal, new_state.params, self.state.params)))


class MaxUtilsInitState(unittest.TestCase):
  """Tests initialization of training and decode states in maxtext_utils.py"""

  def setUp(self):
    self.model = nn.Dense(features=5)
    self.key1, self.key2 = random.split(random.key(0))
    self.input = random.normal(self.key1, (10,))  # Dummy input data
    self.params = self.model.init(self.key2, self.input)
    self.output = self.model.apply(self.params, self.input)
    self.tx = optax.adam(learning_rate=0.001)

  def test_init_train_state(self):
    state = train_state.TrainState(
        step=0, apply_fn=self.model.apply, params=self.params, tx=None, opt_state={}  # type: ignore
    )
    self.assertEqual(state.tx, None)
    self.assertEqual(state.step, 0)
    self.assertEqual(state.opt_state, {})
    self.assertEqual(state.apply_fn, self.model.apply)
    self.assertEqual(
        max_utils.calculate_num_params_from_pytree(state.params),
        max_utils.calculate_num_params_from_pytree(self.params),
    )

  def test_init_decode_state(self):
    decode_state = maxtext_utils.init_decode_state(self.model.apply, self.params)
    self.assertEqual(decode_state.apply_fn, self.model.apply)
    apply_fn: Callable = decode_state.apply_fn
    # pylint: disable=not-callable
    output: Any | tuple[Any, FrozenVariableDict | dict[str, Any]] = apply_fn(self.params, self.input)
    self.assertEqual(output.tolist(), self.output.tolist())
    self.assertEqual(decode_state.tx, None)
    self.assertEqual(decode_state.opt_state, {})
    self.assertEqual(decode_state.step, 0)
    self.assertEqual(
        max_utils.calculate_num_params_from_pytree(decode_state.params),
        max_utils.calculate_num_params_from_pytree(self.params),
    )

  def test_init_training_state(self):
    state = maxtext_utils.init_training_state(self.model.apply, self.params, self.tx)
    self.assertEqual(state.apply_fn, self.model.apply)
    self.assertEqual(state.tx, self.tx)
    self.assertNotEqual(state.opt_state, {})
    self.assertEqual(
        max_utils.calculate_num_params_from_pytree(state.params),
        max_utils.calculate_num_params_from_pytree(self.params),
    )


@nnx.register_variable_name("special_variables")
class SpecialVariables(nnx.Variable):  # pylint: disable=abstract-method
  pass


class ModelWithMultipleCollections(nnx.Module):
  """A simple model that has variables in multiple collections - "params" and "special_variables" """

  def __init__(self, input_dim: int, rngs: nnx.Rngs | None = None):
    self.dense = nnx.Linear(input_dim, 4, rngs=rngs)
    self.my_first_kernel = SpecialVariables(jnp.ones((4, 5)))

  def __call__(self, x, y, encoder_images=None, nnx_method=None, model_mode=None):
    x = self.dense(x)
    x = x @ self.my_first_kernel
    return x


class TrainState(train_state.TrainState):  # pylint: disable=abstract-method
  other_variables: nnx.State


class MaxUtilsInitStateWithMultipleCollections(unittest.TestCase):
  """test class for multiple collection state in maxutils"""

  def setUp(self):
    self.config = pyconfig.initialize([None, get_test_config_path()], enable_checkpointing=False)
    self.model = ModelWithMultipleCollections(self.config.max_target_length, nnx.Rngs(0))
    self.key = random.key(0)
    self.tx = optax.adam(learning_rate=0.001)

  def _test_init_initial_state_driver(self, is_training):
    """test initiating of the initial state driver"""
    if is_training:
      self.model.train()
    else:
      self.model.eval()

    graphdef, params, other_variables = nnx.split(self.model, nnx.Param, ...)

    state_under_test = None
    if is_training:
      state_under_test = TrainState.create(
          apply_fn=graphdef.apply,
          params=params,
          other_variables=other_variables,
          tx=self.tx,
      )
    else:
      state_under_test = TrainState(
          step=0,
          apply_fn=graphdef.apply,
          params=params,
          other_variables=other_variables,
          tx=None,
          opt_state={},
      )

    self.assertEqual(state_under_test.apply_fn, graphdef.apply)
    if is_training:
      self.assertEqual(state_under_test.tx, self.tx)
      self.assertNotEqual(state_under_test.opt_state, {})
    else:
      self.assertIsNone(state_under_test.tx)
      self.assertEqual(state_under_test.opt_state, {})
    self.assertEqual(
        max_utils.calculate_num_params_from_pytree(state_under_test.params),
        max_utils.calculate_num_params_from_pytree(params),
    )
    self.assertEqual(len(params), len(state_under_test.params))
    self.assertIsInstance(state_under_test.other_variables["my_first_kernel"], SpecialVariables)
    self.assertTrue(hasattr(state_under_test, "params"))

  def test_initial_train_state(self):
    self._test_init_initial_state_driver(True)

  def test_initial_decode_state(self):
    self._test_init_initial_state_driver(False)


class MaxUtilsInitTransformerState(unittest.TestCase):
  """Tests initialization of transformer states in max_utils.py"""

  def setUp(self):
    self.config = pyconfig.initialize([None, get_test_config_path()], enable_checkpointing=False)
    devices_array = maxtext_utils.create_device_mesh(self.config)
    self.mesh = Mesh(devices_array, self.config.mesh_axes)
    self._create_model_partial, self.model = model_creation_utils.create_nnx_abstract_model(self.config, self.mesh)

  def test_setup_decode_state(self):
    def create_train_state_fn():
      nnx_model = self._create_model_partial()
      return train_state_nnx.TrainStateNNX(nnx_model, None)

    init_state_fn = create_train_state_fn
    state, _ = maxtext_utils.setup_decode_state(self.config, self.mesh, None, init_state_fn)
    self.assertNotIn("optimizer", state)

  def test_setup_initial_state(self):
    tx = optax.adam(learning_rate=0.001)

    def create_train_state_fn():
      nnx_model = self._create_model_partial()
      optimizer = nnx.Optimizer(nnx_model, tx, wrt=nnx.Param)
      return train_state_nnx.TrainStateNNX(nnx_model, optimizer)

    init_state_fn = create_train_state_fn
    state, _, _, _, was_restored = maxtext_utils.setup_initial_state(None, self.config, self.mesh, None, init_state_fn)
    self.assertFalse(was_restored)
    self.assertIsNotNone(state.optimizer)


class MaxUtilsPpAsDp(unittest.TestCase):
  """Tests logical_axis_rules_pp_act_as_dp converts rules so stage is added before data."""

  def test_stage_added_before_data(self):
    input_rules = (("activation_batch", ("data", "fsdp")),)
    expected_transform = (("activation_batch", ("stage", "data", "fsdp")),)
    transformed_rules = sharding.logical_axis_rules_pp_act_as_dp(input_rules)
    self.assertEqual(transformed_rules, expected_transform)

  def test_stage_removed(self):
    input_rules = (("layers", "stage"),)
    expected_transform = (
        (
            "layers",
            (),
        ),
    )
    transformed_rules = sharding.logical_axis_rules_pp_act_as_dp(input_rules)
    self.assertEqual(transformed_rules, expected_transform)

  def multiple_rules(self):
    """test multiple rules"""
    input_rules = (
        ("activation_batch", ("data", "fsdp")),
        ("layers", "stage"),
        ("experts", "expert"),
    )
    expected_transform = (
        ("activation_batch", ("stage", "data", "fsdp")),
        ("layers", ()),
        ("experts", "expert"),
    )
    transformed_rules = sharding.logical_axis_rules_pp_act_as_dp(input_rules)
    self.assertEqual(transformed_rules, expected_transform)


class TestAssertParamsSufficientlySharded(unittest.TestCase):
  """Test suite for the sharding assertion utility function 'assert_params_sufficiently_sharded'."""

  def setUp(self):
    """Set up the test environment before each test method is run.

    This method initializes a device mesh required for sharding tests.
    """
    # Skip these tests if the environment has fewer than 4 devices, as the mesh requires them.
    if len(jax.devices()) < 4:
      self.skipTest("This test suite requires at least 4 TPU devices.")
    # Create a 2x2 device mesh from the first 4 available JAX devices.
    devices = np.array(jax.devices()[:4]).reshape((2, 2))
    # Define the non-trival mesh axes and a broader set of mesh axes.
    nonTrival_mesh_axes = ("fsdp", "tensor")
    self.mesh = Mesh(devices, nonTrival_mesh_axes)
    self.mesh_axes = ("fsdp", "sequence", "tensor", "stage", "context")

  def test_fully_sharded_2d(self):
    """Tests that a 2D tensor fully sharded across both mesh axes passes the assertion."""
    # Define a sharding spec that shards the first tensor dimension by the 'fsdp' mesh axis
    # and the second dimension by the 'tensor' mesh axis.
    pspec = PartitionSpec("fsdp", "tensor")
    # Create a parameter and apply the sharding, ensuring it's distributed across all devices.
    params = {"layer1": jax.device_put(jnp.ones((8, 8)), NamedSharding(self.mesh, pspec))}

    # Assert that the parameters are sufficiently sharded; this should pass with no error.
    assert_params_sufficiently_sharded(params, self.mesh, tolerance=0.1)

  def test_unsharded_fails(self):
    """Tests that a completely unsharded (fully replicated) parameter fails the assertion."""
    # Create a parameter without any sharding specification. It will be replicated on all devices.
    params = {"layer1": jnp.ones((8, 8))}

    # Expect an AssertionError because 100% of params are unsharded, exceeding the 10% tolerance.
    with self.assertRaises(AssertionError):
      assert_params_sufficiently_sharded(params, self.mesh, tolerance=0.1)

  def test_mixed_sharding_fails(self):
    """Tests that a mix of sharded and unsharded parameters fails when the unsharded

    portion exceeds the tolerance.
    """
    sharded_param = jax.device_put(
        jnp.ones((8, 8)),
        NamedSharding(self.mesh, PartitionSpec("fsdp", "tensor")),
    )
    unsharded_param = jnp.ones((8, 8))
    params = {"layer1": sharded_param, "layer2": unsharded_param}

    with self.assertRaises(AssertionError):
      assert_params_sufficiently_sharded(params, self.mesh, tolerance=0.5)

  def test_3d_tensor_sharded_on_fsdp_axis(self):
    """Tests that a 3D tensor sharded only on a valid target axis ('fsdp') should fail."""
    pspec = PartitionSpec("fsdp", None, None)
    params = {"conv3d_layer": jax.device_put(jnp.ones((8, 4, 4)), NamedSharding(self.mesh, pspec))}

    with self.assertRaises(AssertionError):
      assert_params_sufficiently_sharded(params, self.mesh, tolerance=0.2)

  def test_multi_axis_sharding_pass(self):
    """Tests that a tensor sharded with a valid axis ('fsdp') on a complex,

    multi-dimensional mesh passes the assertion.
    """
    # Create a mesh shape for a 5D mesh.
    devices = np.array(jax.devices()).reshape((jax.device_count(), 1, 1, 1, 1))
    mesh = Mesh(devices, self.mesh_axes)

    # Shard across multiple axes, including the valid 'fsdp' axis.
    pspec = PartitionSpec(("fsdp", "sequence"), "stage", "tensor", None)
    params = {"complex_layer": jax.device_put(jnp.ones((8, 8, 2, 2)), NamedSharding(mesh, pspec))}

    # This should pass because 'fsdp' is a valid sharding axis being used.
    assert_params_sufficiently_sharded(params, mesh, tolerance=0.05)

  def test_multi_axis_not_sharded_fails(self):
    """Tests that a tensor on a complex mesh fails if it's not sharded along any

    of the primary valid axes (like 'fsdp').
    """
    devices = np.array(jax.devices()).reshape((jax.device_count(), 1, 1, 1, 1))
    mesh = Mesh(devices, self.mesh_axes)
    pspec = PartitionSpec(("sequence", "context"), "stage", "tensor", None)
    params = {"complex_layer": jax.device_put(jnp.ones((8, 8, 2, 2)), NamedSharding(mesh, pspec))}

    with self.assertRaises(AssertionError):
      assert_params_sufficiently_sharded(params, mesh, tolerance=0.05)

  def test_multi_axis_mixed_sharding_fails(self):
    """Tests that a mix of sharded (correctly) and unsharded tensors on a complex mesh fails."""
    devices = np.array(jax.devices()).reshape((jax.device_count(), 1, 1, 1, 1))
    mesh = Mesh(devices, self.mesh_axes)
    sharded_pspec = PartitionSpec(("fsdp", "sequence"), "stage", "tensor", None)
    sharded_param = jax.device_put(jnp.ones((8, 8, 2, 2)), NamedSharding(mesh, sharded_pspec))
    unsharded_param = jnp.ones((8, 8, 2, 2))
    params = {
        "sharded_layer": sharded_param,
        "unsharded_layer": unsharded_param,
    }

    with self.assertRaises(AssertionError):
      assert_params_sufficiently_sharded(params, mesh, tolerance=0.5)


class TestAssert_Formatted_sharding_annotations(unittest.TestCase):
  """Test suite for sharding assertion formatting functions."""

  def setUp(self):
    """Set up the common 2*2 mesh for sharding tests."""
    if len(jax.devices()) < 4:
      self.skipTest("This test suite requires at least 4 TPU devices")

    self.mesh_axes = ("fsdp", "sequence", "tensor", "stage", "context")
    devices = np.array(jax.devices()).reshape((jax.device_count(), 1, 1, 1, 1))
    self.mesh = Mesh(devices, self.mesh_axes)

  def test_multi_axis_mixed_formating(self):
    """Tests a mix of sharded and unsharded tensors on a complex mesh fails."""
    sharded_pspec = PartitionSpec(("fsdp", "sequence"), "stage", "tensor", None)
    sharded_param = jax.device_put(jnp.ones((8, 8, 2, 2)), NamedSharding(self.mesh, sharded_pspec))
    unsharded_param = jnp.ones((8, 8, 2, 2))
    params = {
        "sharded_layer": sharded_param,
        "unsharded_layer": unsharded_param,
    }
    self.assertIsNotNone(get_formatted_sharding_annotations(params, self.mesh))


class TestPromptLogprobsFromPrefill(unittest.TestCase):
  """Test suite for the inference utility function 'prompt_logprobs_from_prefill'."""

  def test_shift_and_masking(self):
    # B=1, S=5, V=4
    B, S, V = 1, 5, 4
    # tokens: valid up to true_length=4 (positions 0..3); last token is padding
    input_tokens = jnp.array([[1, 2, 3, 1, 0]], dtype=jnp.int32)
    true_length = 4

    # logits predict t+1 at index t.
    # Make steps t=0,1,2 strongly favor the actual next token (input_tokens[:, t+1])
    logits = jnp.zeros((B, S, V), dtype=jnp.float32)
    logits = logits.at[0, 0, input_tokens[0, 1]].set(10.0)  # predicts token at pos 1
    logits = logits.at[0, 1, input_tokens[0, 2]].set(10.0)  # predicts token at pos 2
    logits = logits.at[0, 2, input_tokens[0, 3]].set(10.0)  # predicts token at pos 3
    # logits[:, 3, :] would predict token at pos 4 (padding); won't be used after masking.

    out = inference_utils.prompt_logprobs_from_prefill(logits, input_tokens, true_length)
    out_np = np.asarray(out)

    # pos 0 must be NaN (no previous token)
    self.assertTrue(np.isnan(out_np[0, 0]))
    # positions 1..3 should be ~0 (log prob ~0 for correct, very confident prediction)
    for pos in (1, 2, 3):
      self.assertTrue(np.isfinite(out_np[0, pos]))
      self.assertGreater(out_np[0, pos], -1e-3)  # close to 0

    # positions >= true_length (>=4) masked to NaN
    self.assertTrue(np.isnan(out_np[0, 4]))

  def test_true_length_one_all_nan(self):
    # Only a single valid token => no predictable positions
    input_tokens = jnp.array([[2, 1, 1]], dtype=jnp.int32)
    logits = jnp.zeros((1, 3, 5), dtype=jnp.float32)
    out = inference_utils.prompt_logprobs_from_prefill(logits, input_tokens, true_length=1)
    out_np = np.asarray(out)
    # All NaN (pos 0 NaN by definition; others masked by true_length)
    self.assertTrue(np.all(np.isnan(out_np)))


class TestPromptLogprobsFromPackedPrefill(unittest.TestCase):
  """Test suite for the inference utility function 'prompt_logprobs_from_packed_prefill'."""

  def test_respects_segments_and_masking(self):
    # Build a packed sequence of two prompts.
    # Global S=8, V=5
    B, S, V = 1, 8, 5

    # Segment 0: start=0, L0=4, positions 0..3
    # Segment 1: start=4, L1=3, positions 0..2 (position 3 is padding in this segment)
    start0, L0 = 0, 4
    start1, L1 = 4, 3

    # Tokens per segment (last token of seg1 padding at pos 7)
    toks = np.array([1, 2, 3, 1, 4, 0, 2, 0], dtype=np.int32)  # shape [S]
    input_tokens = jnp.asarray(toks)[None, :]  # [B, S]

    # decoder_positions within each segment
    pos0 = np.arange(0, L0)  # [0,1,2,3]
    pos1 = np.array([0, 1, 2, 3])  # last is padding for seg1
    decoder_positions = jnp.asarray(np.concatenate([pos0, pos1])[None, :])  # [B, S]

    # segment ids: 0 for first 4, 1 for next 4
    decoder_segment_ids = jnp.asarray(np.concatenate([np.zeros(L0), np.ones(4)]).astype(np.int32)[None, :])  # [B, S]

    # true lengths per prompt
    true_lengths = jnp.asarray([L0, L1], dtype=jnp.int32)  # [num_prompts=2]

    # Construct logits so that for each segment:
    # logits[:, step, :] strongly favors the *next* token inside the same segment.
    logits = jnp.zeros((B, S, V), dtype=jnp.float32)

    # Segment 0: steps 0..2 predict tokens at positions 1..3
    logits = logits.at[0, start0 + 0, toks[start0 + 1]].set(10.0)
    logits = logits.at[0, start0 + 1, toks[start0 + 2]].set(10.0)
    logits = logits.at[0, start0 + 2, toks[start0 + 3]].set(10.0)
    # Step 3 would predict pos 4 (start of next segment) — must NOT be scored for seg0.

    # Segment 1: steps 4..5 predict tokens at positions 5..6 (pos 7 is padding)
    logits = logits.at[0, start1 + 0, toks[start1 + 1]].set(10.0)
    logits = logits.at[0, start1 + 1, toks[start1 + 2]].set(10.0)
    # Step start1+2 would predict pos 7 (padding) — must NOT be scored for seg1.

    out = inference_utils.prompt_logprobs_from_packed_prefill(
        logits=logits,
        input_tokens=input_tokens,
        decoder_positions=decoder_positions,
        decoder_segment_ids=decoder_segment_ids,
        true_lengths=true_lengths,
    )
    out_np = np.asarray(out)

    # Segment 0 checks:
    # pos 0 (seg0) NaN
    self.assertTrue(np.isnan(out_np[0, 0]))
    # pos 1..3 finite and ~0
    for p in (1, 2, 3):
      self.assertTrue(np.isfinite(out_np[0, p]))
      self.assertGreater(out_np[0, p], -1e-3)
    # position 4 is *start of seg1* (pos==0 in its segment) -> NaN
    self.assertTrue(np.isnan(out_np[0, 4]))

    # Segment 1 checks:
    # pos 5..6 finite and ~0 (valid positions 1..2 of seg1)
    for p in (5, 6):
      self.assertTrue(np.isfinite(out_np[0, p]))
      self.assertGreater(out_np[0, p], -1e-3)
    # pos 7 >= true_length of seg1 -> NaN
    self.assertTrue(np.isnan(out_np[0, 7]))


class TestSamplingFunctions(unittest.TestCase):
  """Test suite for sampling utility functions."""

  def setUp(self):
    """Set up common logits and RNG for tests."""
    self.rng = jax.random.PRNGKey(0)
    # Logits with a clear ranking for a vocabulary of 10
    self.logits = jnp.array([[0.1, 0.5, 0.2, 1.5, 0.8, 2.5, 0.3, 1.8, 0.7, 0.4]])
    self.expected_order = jnp.argsort(self.logits, axis=None, descending=True)

  def test_topk_filtering(self):
    """Tests that sampling is restricted to the top-k tokens."""
    topk = 3
    # The indices with the 3 highest logits
    top_k_indices = set(self.expected_order[:topk].tolist())
    rngs = jax.random.split(self.rng, 100)

    for r in rngs:
      token = inference_utils.sample_topk_topp_weighted(self.logits, topk=topk, nucleus_topp=1.0, temperature=1.0, rng=r)
      self.assertIn(token.item(), top_k_indices)

  def test_topp_filtering(self):
    """Tests that nucleus sampling (top-p) is correctly applied."""
    # With nucleus_topp=0.8, we expect the top 6 indices.
    nucleus_topp = 0.8
    top_p_indices = set(self.expected_order[:6].tolist())
    rngs = jax.random.split(self.rng, 100)

    for r in rngs:
      token = inference_utils.sample_topk_topp_weighted(
          self.logits,
          topk=10,
          nucleus_topp=nucleus_topp,
          temperature=1.0,
          rng=r,
      )
      self.assertIn(token.item(), top_p_indices)

  def test_combined_filtering(self):
    """Tests the combination of top-k and top-p filtering."""
    # First, filter to top_k=5.
    # Then, apply nucleus_topp=0.8 to this smaller set.
    # The renormalized probabilities lead to a nucleus of the top 3 tokens.
    topk = 5
    nucleus_topp = 0.8
    valid_indices = set(self.expected_order[:3].tolist())
    rngs = jax.random.split(self.rng, 100)

    for r in rngs:
      token = inference_utils.sample_topk_topp_weighted(
          self.logits,
          topk=topk,
          nucleus_topp=nucleus_topp,
          temperature=1.0,
          rng=r,
      )
      self.assertIn(token.item(), valid_indices)

  def test_low_temperature_is_greedy(self):
    """Tests that a very low temperature results in greedy sampling."""
    low_temp = 1e-6
    greedy_token_index = self.expected_order[0]  # Index of the highest logit
    rngs = jax.random.split(self.rng, 10)

    for r in rngs:
      token = inference_utils.sample_topk_topp_weighted(
          self.logits, topk=10, nucleus_topp=1.0, temperature=low_temp, rng=r
      )
      self.assertEqual(token.item(), greedy_token_index)

  def test_invalid_args_raise_error(self):
    """Tests that invalid arguments for topk and nucleus_topp raise errors."""
    with self.assertRaises(ValueError):
      inference_utils.sample_topk_topp_weighted(self.logits, topk=0, nucleus_topp=1.0, temperature=1.0, rng=self.rng)
    with self.assertRaises(ValueError):
      inference_utils.sample_topk_topp_weighted(self.logits, topk=-1, nucleus_topp=1.0, temperature=1.0, rng=self.rng)
    with self.assertRaises(ValueError):
      inference_utils.sample_topk_topp_weighted(self.logits, topk=10, nucleus_topp=0.0, temperature=1.0, rng=self.rng)
    with self.assertRaises(ValueError):
      inference_utils.sample_topk_topp_weighted(self.logits, topk=10, nucleus_topp=1.1, temperature=1.0, rng=self.rng)

  def test_batch_dimension(self):
    """Tests that the function handles a batch of logits correctly."""
    batched_logits = jnp.vstack([self.logits, self.logits, self.logits])
    batch_size = batched_logits.shape[0]
    topk = 3
    top_k_indices = set(self.expected_order[:topk].tolist())
    rngs = jax.random.split(self.rng, batch_size)

    # CORRECTED: Use vmap to handle batching for JAX's random functions.
    # We map over the first axis (0) of logits and rngs.
    # Other arguments (topk, nucleus_topp, temperature) are fixed (None).
    vmapped_sample = vmap(
        inference_utils.sample_topk_topp_weighted,
        in_axes=(0, None, None, None, 0),
        out_axes=0,
    )

    tokens = vmapped_sample(batched_logits, topk, 1.0, 1.0, rngs)

    self.assertEqual(tokens.shape, (batch_size,))
    for token in tokens:
      self.assertIn(token.item(), top_k_indices)


class TestCalculateBytesFromPytree(unittest.TestCase):
  """Test suite for the byte calculation utility function."""

  def test_bytes_from_pytree_arrays(self):
    """Tests byte calculation with standard JAX and NumPy arrays."""
    params = {
        "a": jnp.zeros((2, 3), jnp.float32),  # 2 * 3 * 4 = 24 bytes
        "b": np.zeros((5,), np.int32),  # 5 * 4 = 20 bytes
    }
    expected_total_bytes = 44
    self.assertEqual(max_utils.calculate_bytes_from_pytree(params), expected_total_bytes)

  def test_bytes_from_pytree_shape_dtype_struct(self):
    """Tests byte calculation with a ShapeDtypeStruct."""
    s = jax.ShapeDtypeStruct(shape=(7, 11), dtype=jnp.bfloat16)
    params = {"s": s}
    # 7 * 11 * 2 (bfloat16 size) = 154 bytes
    expected_total_bytes = 154
    self.assertEqual(max_utils.calculate_bytes_from_pytree(params), expected_total_bytes)

  def test_bytes_from_pytree_mixed_and_none(self):
    """Tests a heterogeneous pytree with mixed types including None and scalars."""
    params = {
        "a": None,  # 0 bytes
        "b": 3,  # 8 bytes (int64)
        "c": 1.0,  # 8 bytes (float64)
        "d": jax.ShapeDtypeStruct((4,), jnp.int8),  # 4 * 1 = 4 bytes
    }
    expected_total_bytes = 20
    self.assertEqual(max_utils.calculate_bytes_from_pytree(params), expected_total_bytes)

  def test_bytes_from_pytree_empty_dict(self):
    """Tests that an empty pytree correctly returns 0 bytes."""
    self.assertEqual(max_utils.calculate_bytes_from_pytree({}), 0)


class TestLearningRateSchedules(unittest.TestCase):
  """Test suite for learning rate schedule functions."""

  def test_cosine_schedule(self):
    """Tests cosine learning rate schedule."""
    learning_rate = 1e-3
    learning_rate_schedule_steps = 1000
    steps = 1200
    warmup_steps_fraction = 0.1
    learning_rate_final_fraction = 0.1

    warmup_steps = int(learning_rate_schedule_steps * warmup_steps_fraction)

    config = pyconfig.initialize(
        [None, get_test_config_path()],
        enable_checkpointing=False,
        learning_rate=learning_rate,
        learning_rate_schedule_steps=learning_rate_schedule_steps,
        steps=steps,
        warmup_steps_fraction=warmup_steps_fraction,
        lr_schedule_type="cosine",
        learning_rate_final_fraction=learning_rate_final_fraction,
    )

    schedule_fn = maxtext_utils.create_learning_rate_schedule(config)

    # Warmup phase: 0 -> peak
    self.assertAlmostEqual(float(schedule_fn(0)), 0.0, places=6)
    self.assertAlmostEqual(float(schedule_fn(warmup_steps)), learning_rate, places=6)
    # Ensure delta is constant
    expected_slope = learning_rate / warmup_steps
    for i in range(1, warmup_steps + 1):
      current_lr = float(schedule_fn(i))
      self.assertAlmostEqual(current_lr - float(schedule_fn(i - 1)), expected_slope, places=6)

    # Cosine decay phase
    lr_end = schedule_fn(learning_rate_schedule_steps - 1)
    expected_final = learning_rate * learning_rate_final_fraction
    self.assertLess(float(lr_end), learning_rate)
    self.assertAlmostEqual(float(lr_end), expected_final, places=6)

    # Zero phase
    self.assertAlmostEqual(float(schedule_fn(steps - 1)), 0.0, places=6)

  def test_wsd_schedule(self):
    """Tests WSD learning rate schedule with both linear and cosine decay styles."""
    learning_rate = 1e-3
    learning_rate_schedule_steps = 1000
    steps = 1200
    warmup_steps_fraction = 0.1
    learning_rate_final_fraction = 0.1
    wsd_decay_steps_fraction = 0.1

    warmup_steps = int(learning_rate_schedule_steps * warmup_steps_fraction)
    decay_steps = int(learning_rate_schedule_steps * wsd_decay_steps_fraction)
    stable_steps = learning_rate_schedule_steps - warmup_steps - decay_steps
    decay_start = warmup_steps + stable_steps

    # Test both decay styles: linear and cosine
    for decay_style in ["linear", "cosine"]:
      config = pyconfig.initialize(
          [None, get_test_config_path()],
          enable_checkpointing=False,
          learning_rate=learning_rate,
          learning_rate_schedule_steps=learning_rate_schedule_steps,
          steps=steps,
          warmup_steps_fraction=warmup_steps_fraction,
          lr_schedule_type="wsd",
          learning_rate_final_fraction=learning_rate_final_fraction,
          wsd_decay_steps_fraction=wsd_decay_steps_fraction,
          wsd_decay_style=decay_style,
      )
      schedule_fn = maxtext_utils.create_learning_rate_schedule(config)

      # Warmup phase: 0 -> peak
      self.assertAlmostEqual(float(schedule_fn(0)), 0.0, places=6)
      self.assertAlmostEqual(float(schedule_fn(warmup_steps)), learning_rate, places=6)
      # Ensure delta is constant
      expected_slope = learning_rate / warmup_steps
      for i in range(1, warmup_steps + 1):
        current_lr = float(schedule_fn(i))
        self.assertAlmostEqual(current_lr - float(schedule_fn(i - 1)), expected_slope, places=6)

      # Stable phase: constant at peak
      self.assertAlmostEqual(float(schedule_fn(warmup_steps + 10)), learning_rate, places=6)
      self.assertAlmostEqual(
          float(schedule_fn(warmup_steps + stable_steps // 2)),
          learning_rate,
          places=6,
      )
      self.assertAlmostEqual(float(schedule_fn(decay_start - 1)), learning_rate, places=6)

      # Decay phase: peak -> final
      lr_mid_decay = schedule_fn(decay_start + decay_steps // 2)
      expected_final = learning_rate * learning_rate_final_fraction
      self.assertLess(float(lr_mid_decay), learning_rate)
      self.assertGreater(float(lr_mid_decay), expected_final)

      # End of decay phase: should reach expected_final
      lr_end = schedule_fn(learning_rate_schedule_steps - 1)
      self.assertAlmostEqual(float(lr_end), expected_final, places=6)

      # Zero phase
      self.assertAlmostEqual(float(schedule_fn(steps - 1)), 0.0, places=6)

    # Test invalid fractions - should raise during config initialization
    with self.assertRaises(ValueError) as cm:
      pyconfig.initialize(
          [None, get_test_config_path()],
          enable_checkpointing=False,
          learning_rate=learning_rate,
          learning_rate_schedule_steps=learning_rate_schedule_steps,
          steps=steps,
          warmup_steps_fraction=0.6,
          lr_schedule_type="wsd",
          learning_rate_final_fraction=learning_rate_final_fraction,
          wsd_decay_steps_fraction=0.5,  # Sum > 1.0
      )
    self.assertIn("warmup_steps_fraction", str(cm.exception))
    self.assertIn("wsd_decay_steps_fraction", str(cm.exception))


class TestWsdsSchedule(unittest.TestCase):
  """lr_schedule_type=wsds: stages at Chinchilla doublings, peak learning_rate / sqrt(c), a linear decay ending each."""

  LR = 1e-3

  def _schedule(self, steps, c_steps=100, **kwargs):
    """The schedule with 1xC = `c_steps` steps of this config's tokens per step."""
    base = {
        "enable_checkpointing": False,
        "learning_rate": self.LR,
        "steps": steps,
        "lr_schedule_type": "wsds",
        "warmup_steps_fraction": 20 / steps,
        "learning_rate_final_fraction": 0.0,
        "wsds_chinchilla_tokens": 1,
    }
    base.update(kwargs)
    cfg = pyconfig.initialize([None, get_test_config_path()], **base)
    base["wsds_chinchilla_tokens"] = int(round(c_steps * cfg.global_batch_size_to_train_on * cfg.max_target_length))
    cfg = pyconfig.initialize([None, get_test_config_path()], **base)
    return maxtext_utils.wsds_stages(cfg), maxtext_utils.create_learning_rate_schedule(cfg)

  def _lr(self, schedule, step):
    return float(schedule(step))

  def test_stages_peaks_and_decays(self):
    # 1xC = 100 steps, 400 steps: stages ending at 1x, 2x and 4x, peaks lr, lr / sqrt(2), lr / 2, 10% decays.
    stages, sched = self._schedule(400)
    np.testing.assert_allclose([e for e, _ in stages], [100, 200, 400])
    np.testing.assert_allclose([m for _, m in stages], [1.0, 2**-0.5, 0.5])
    lr = self.LR
    self.assertAlmostEqual(self._lr(sched, 0), 0.0, places=9)  # warmup from 0
    self.assertAlmostEqual(self._lr(sched, 10), lr / 2, places=9)
    for step, want in (
        (20, lr),  # end of warmup
        (89, lr),  # last stable step of stage 0
        (90, lr),  # its first decay step (OLMo-core's: peak * (D - t) / D)
        (99, lr * 0.1),  # its last
        (100, lr / 2**0.5),  # stage 1 restarts at its peak
        (189, lr / 2**0.5),
        (199, lr / 2**0.5 * 0.1),
        (200, lr / 2),
        (379, lr / 2),
        (399, lr / 2 * 0.05),  # stage 2 decays over 20 steps
    ):
      self.assertAlmostEqual(self._lr(sched, step), want, places=9, msg=f"step {step}")

  def test_last_stage_takes_its_end_multiple(self):
    # 300 steps end at 3xC: stages to 1x, 2x, then 3x at lr / sqrt(3).
    stages, sched = self._schedule(300)
    np.testing.assert_allclose([e for e, _ in stages], [100, 200, 300])
    self.assertAlmostEqual(stages[-1][1], 3**-0.5, places=12)
    self.assertAlmostEqual(self._lr(sched, 250), self.LR / 3**0.5, places=9)

  def test_run_ending_on_a_doubling_matches_the_longer_runs_stage(self):
    # A 1xC run (1xC = 100.4 steps, rounded to 100) is exactly the first stage of a longer run.
    short_stages, short = self._schedule(100, c_steps=100.4)
    long_stages, long = self._schedule(400, c_steps=100.4, warmup_steps_fraction=20 / 400)
    self.assertEqual(short_stages, [(100, 1.0)])
    self.assertEqual(long_stages[0], (100, 1.0))
    for step in range(100):
      self.assertAlmostEqual(self._lr(short, step), self._lr(long, step), places=12, msg=f"step {step}")

  def test_first_multiple_and_unstepped(self):
    # OLMo-core starts at 0.5xC (peak lr * sqrt(2)); wsds_stepped=False keeps every peak at lr.
    stages, sched = self._schedule(200, wsds_first_multiple=0.5, warmup_steps_fraction=0.05)
    np.testing.assert_allclose([e for e, _ in stages], [50, 100, 200])
    self.assertAlmostEqual(self._lr(sched, 20), self.LR * 2**0.5, places=9)
    stages, _ = self._schedule(400, wsds_stepped=False)
    self.assertEqual({m for _, m in stages}, {1.0})

  def test_lr_exponent(self):
    # wsds_lr_exponent=0.28: peaks at c ** -0.28 (1, 0.82, 0.68 for 1x, 2x, 4x); stage 0 is the same for any exponent.
    stages, sched = self._schedule(400, wsds_lr_exponent=0.28)
    np.testing.assert_allclose([m for _, m in stages], [1.0, 2**-0.28, 4**-0.28])
    _, default = self._schedule(400)
    for step in range(100):
      self.assertAlmostEqual(self._lr(sched, step), self._lr(default, step), places=12, msg=f"step {step}")
    self.assertAlmostEqual(self._lr(sched, 150), self.LR * 2**-0.28, places=9)

  def test_trunk_holds_each_peak(self):
    # wsds_in_run_decays=False: the WSD trunk steps down at each doubling and never decays.
    _, sched = self._schedule(400, wsds_in_run_decays=False)
    lr = self.LR
    for step, want in ((20, lr), (99, lr), (100, lr / 2**0.5), (199, lr / 2**0.5), (200, lr / 2), (399, lr / 2)):
      self.assertAlmostEqual(self._lr(sched, step), want, places=9, msg=f"step {step}")

  def test_decay_branch_is_the_trunk_then_its_stage_decay(self):
    # Stage 1's branch (steps = its end, 200) follows the trunk to its fork (190) and then decays as WSD-S's stage 1
    # does; the fork saves (wsds_save_forks) are the labels before each decay: 89, 189, 379.
    long = {"learning_rate_schedule_steps": 400, "warmup_steps_fraction": 20 / 400}
    _, trunk = self._schedule(400, wsds_in_run_decays=False)
    _, wsds = self._schedule(400)
    _, branch = self._schedule(200, wsds_in_run_decays=False, wsds_decay_stage=1, **long)
    for step in range(190):
      self.assertAlmostEqual(self._lr(branch, step), self._lr(trunk, step), places=12, msg=f"step {step}")
    for step in range(190, 200):
      self.assertAlmostEqual(self._lr(branch, step), self._lr(wsds, step), places=12, msg=f"step {step}")
    # Stage 0's branch on the long schedule is the 1xC run: WSD-S's first stage.
    _, branch0 = self._schedule(100, wsds_decay_stage=0, **long)
    for step in range(100):
      self.assertAlmostEqual(self._lr(branch0, step), self._lr(wsds, step), places=12, msg=f"step {step}")
    stages, _ = self._schedule(400)
    base = {"enable_checkpointing": False, "learning_rate": self.LR, "steps": 400, "lr_schedule_type": "wsds",
            "warmup_steps_fraction": 0.05, "wsds_save_forks": True}
    cfg = pyconfig.initialize([None, get_test_config_path()], **base, wsds_chinchilla_tokens=1)
    cfg = pyconfig.initialize(
        [None, get_test_config_path()],
        **base,
        wsds_chinchilla_tokens=100 * cfg.global_batch_size_to_train_on * cfg.max_target_length,
    )
    self.assertEqual([e for e, _ in stages], [100, 200, 400])
    self.assertEqual(maxtext_utils.wsds_decay_windows(cfg), [(90, 100), (190, 200), (380, 400)])
    self.assertEqual(checkpointing._wsds_fork_save_steps(cfg), {89, 189, 379})  # pylint: disable=protected-access

  def test_decay_branch_steps_must_end_its_stage(self):
    with self.assertRaisesRegex(ValueError, "must be its end"):
      self._schedule(190, wsds_decay_stage=1, learning_rate_schedule_steps=400, warmup_steps_fraction=20 / 400)

  def test_requires_chinchilla_tokens_and_warmup_in_first_stage(self):
    with self.assertRaisesRegex(ValueError, "wsds_chinchilla_tokens"):
      pyconfig.initialize([None, get_test_config_path()], enable_checkpointing=False, steps=100, lr_schedule_type="wsds")
    with self.assertRaisesRegex(ValueError, "WSDS stage 0"):
      self._schedule(400, warmup_steps_fraction=0.24)  # 96 warmup steps + a 10-step decay > 100


class TestMeshUtils(unittest.TestCase):
  """Test suite for the mesh creation utility function."""

  @dataclass
  class MockConfig:
    """Minimal mock for pyconfig.HyperParameters."""

    init_weights_seed: int = 42
    shard_mode: str = ShardMode.EXPLICIT
    mesh_axes: Sequence[str] = field(default_factory=lambda: ["data", "model"])

  def setUp(self):
    # Setup a dummy device array for the mock to return
    devices = jax.devices()
    if len(devices) < 2:
      mock_devices = []
      for i in range(2):
        d = MagicMock(spec=jax.Device)
        d.id = i
        d.device_kind = "cpu"
        d.platform = "cpu"
        # make it hashable
        d.__hash__ = lambda self, idx=i: idx
        d.__eq__ = lambda self, other, idx=i: isinstance(other, MagicMock) and other.id == idx
        mock_devices.append(d)
      self.devices_array = np.array(mock_devices)
    else:
      self.devices_array = np.array(devices)

  @patch.object(maxtext_utils, "create_device_mesh")
  def test_get_mesh_explicit_mode(self, mock_create_device_mesh):
    """Tests that ShardMode.EXPLICIT sets axis_types to MANUAL."""
    # 1. Setup Mock
    mock_create_device_mesh.return_value = self.devices_array[:1].reshape((1,))
    config = self.MockConfig(shard_mode=ShardMode.EXPLICIT, mesh_axes=["data"])

    # 2. Run function
    mesh = maxtext_utils.get_mesh_from_config(config)

    # 3. Assertions
    # Check that the internal utility was called correctly
    mock_create_device_mesh.assert_called_once_with(config, None)

    # Verify Mesh properties
    self.assertEqual(mesh.axis_names, ("data",))
    # In JAX, AxisType.MANUAL is the equivalent for explicit control
    self.assertEqual(mesh.axis_types, (AxisType.Explicit,))

  @patch.object(maxtext_utils, "create_device_mesh")
  def test_get_mesh_auto_mode(self, mock_create_device_mesh):
    """Tests that ShardMode.AUTO sets axis_types to AUTO."""
    # 1. Setup Mock
    mock_create_device_mesh.return_value = self.devices_array[:2].reshape((2, 1))
    config = self.MockConfig(shard_mode=ShardMode.AUTO, mesh_axes=["data", "model"])

    # 2. Run function
    mesh = maxtext_utils.get_mesh_from_config(config)

    # 3. Assertions
    self.assertEqual(len(mesh.axis_types), 2)
    self.assertTrue(all(t == AxisType.Auto for t in mesh.axis_types))

  @patch.object(maxtext_utils, "create_device_mesh")
  def test_get_mesh_with_provided_devices(self, mock_create_device_mesh):
    """Tests that provided devices are passed through to the mesh creator."""
    config = self.MockConfig()
    specific_devices = self.devices_array[:2].reshape((1, 2))
    mock_create_device_mesh.return_value = specific_devices

    _ = maxtext_utils.get_mesh_from_config(config, devices=specific_devices)

    # Verify the second argument to create_device_mesh was our device list
    mock_create_device_mesh.assert_called_once_with(config, specific_devices)

  def test_create_device_mesh_honors_non_default_mesh_axes(self):
    """Tests mesh creation for the vLLM inference axes, which include dcp and pcp."""
    mesh_axes = [
        "data",
        "attn_dp",
        "model",
        "expert",
        "attn_dp_expert",
        "dcp",
        "pcp",
    ]
    config = pyconfig.initialize(
        [None, get_test_config_path()],
        enable_checkpointing=False,
        mesh_axes=mesh_axes,
    )

    self.assertEqual(len(config.ici_parallelism), len(mesh_axes))
    self.assertEqual(len(config.dcn_parallelism), len(mesh_axes))

    devices_array = maxtext_utils.create_device_mesh(config, devices=jax.devices()[:1])
    self.assertEqual(devices_array.shape, (1,) * len(mesh_axes))


class TestCreateDeviceMeshRingAxis(unittest.TestCase):
  """Tests how create_device_mesh routes `mesh_ring_axis`."""

  _AXES = ["data", "fsdp", "tensor", "expert"]

  def _devices(self, rows=4, cols=4):
    return [SimpleNamespace(id=x * cols + y, coords=(x, y, 0)) for x in range(rows) for y in range(cols)]

  def _config(self, **overrides):
    """A config with only the fields create_device_mesh reads, for one 16-device slice."""
    config = SimpleNamespace(
        elastic_enabled=False,
        num_slices=1,
        subslice_shape="",
        enable_single_controller=False,
        inference_benchmark_test=False,
        ici_parallelism=[1, 1, 4, 4],
        dcn_parallelism=[-1, 1, 1, 1],
        allow_split_physical_axes=False,
        mesh_axes=self._AXES,
        mesh_ring_axis="tensor",
        use_lineage=False,
    )
    for key, value in overrides.items():
      setattr(config, key, value)
    return config

  def test_ring_axis_builds_ring_layout(self):
    devices = self._devices()
    mesh = maxtext_utils.create_device_mesh(self._config(), devices=devices)
    self.assertEqual(mesh.shape, (1, 1, 4, 4))
    self.assertEqual(sorted(d.id for d in mesh.flatten()), sorted(d.id for d in devices))
    # Each tensor group is a 2x2 physical ring: every hop moves one step along one physical axis.
    for ring in np.moveaxis(mesh, 2, -1).reshape(-1, 4):
      for a, b in zip(ring, list(ring[1:]) + [ring[0]]):
        self.assertEqual(sorted(abs(p - q) for p, q in zip(a.coords, b.coords)), [0, 0, 1])

  def test_ring_axis_rejects_multi_slice(self):
    config = self._config(num_slices=2, ici_parallelism=[1, 1, 4, 2])
    with self.assertRaisesRegex(ValueError, "not implemented for multi-slice"):
      maxtext_utils.create_device_mesh(config, devices=self._devices())


class TestGetFunctionalTrainWithSignature(unittest.TestCase):
  """Tests for get_functional_train_with_signature."""

  def _make_mock_step(self):
    """Returns a minimal functional train_step stub for signature tests."""

    def train_step(
        _model,
        _config,
        _state_shardings,
        _params_shardings,
        state,
        _batch,
        _rng=None,
    ):
      return state, {}

    return train_step

  def _make_mock_config(self):
    cfg = MagicMock()
    cfg.moe_dropless_fallback = None
    return cfg

  def test_returns_five_tuple(self):
    step = self._make_mock_step()
    result = maxtext_utils.get_functional_train_with_signature(
        step, "data_sharding", "state_shardings", "model", self._make_mock_config()
    )
    self.assertEqual(len(result), 5)

  def test_functional_train_has_correct_name(self):
    step = self._make_mock_step()
    fn, _, _, _, _ = maxtext_utils.get_functional_train_with_signature(
        step, "data_sharding", "state_shardings", "model", self._make_mock_config()
    )
    self.assertEqual(fn.__name__, "train_step")

  def test_nnx_in_shardings_excludes_rng(self):
    """in_shardings should be (state, batch) — no rng slot."""
    step = self._make_mock_step()
    _, in_shardings, _, _, _ = maxtext_utils.get_functional_train_with_signature(
        step, "data_sharding", "state_shardings", "model", self._make_mock_config()
    )
    self.assertEqual(len(in_shardings), 2)

  def test_donate_argnums_is_zero(self):
    step = self._make_mock_step()
    _, _, _, _, donate_argnums = maxtext_utils.get_functional_train_with_signature(
        step, "data_sharding", "state_shardings", "model", self._make_mock_config()
    )
    self.assertEqual(donate_argnums, 0)

  def test_donate_argnums_is_zero_with_step_dropless_fallback(self):
    step = self._make_mock_step()
    cfg = self._make_mock_config()
    cfg.moe_dropless_fallback = "step"
    _, _, _, _, donate_argnums = maxtext_utils.get_functional_train_with_signature(
        step, "data_sharding", "state_shardings", "model", cfg
    )
    self.assertEqual(donate_argnums, 0)

  def test_functional_train_is_partial(self):
    """functional_train should partially apply model and config."""
    received = {}
    cfg = self._make_mock_config()

    def train_step(model, config, _state_shardings, _params_shardings, state, _batch, _rng=None):
      received["model"] = model
      received["config"] = config
      return state, {}

    fn, _, _, _, _ = maxtext_utils.get_functional_train_with_signature(train_step, "ds", "ss", "my_model", cfg)
    fn("state", "batch")
    self.assertEqual(received["model"], "my_model")
    self.assertEqual(received["config"], cfg)


class TestGetFunctionalEvalWithSignature(unittest.TestCase):
  """Tests for get_functional_eval_with_signature."""

  def _make_mock_eval_step(self):
    def eval_step(_model, _config, _state, _batch, _rng=None):
      return {}

    return eval_step

  def _make_mock_config(self):
    cfg = MagicMock()
    return cfg

  def test_returns_five_tuple(self):
    step = self._make_mock_eval_step()
    result = maxtext_utils.get_functional_eval_with_signature(step, "ds", "ss", "model", self._make_mock_config())
    self.assertEqual(len(result), 5)

  def test_functional_eval_has_correct_name(self):
    step = self._make_mock_eval_step()
    fn, _, _, _, _ = maxtext_utils.get_functional_eval_with_signature(step, "ds", "ss", "model", self._make_mock_config())
    self.assertEqual(fn.__name__, "eval_step")

  def test_out_shardings_is_none(self):
    step = self._make_mock_eval_step()
    _, _, out_shardings, _, _ = maxtext_utils.get_functional_eval_with_signature(
        step, "ds", "ss", "model", self._make_mock_config()
    )
    self.assertIsNone(out_shardings)

  def test_donate_argnums_is_empty(self):
    step = self._make_mock_eval_step()
    _, _, _, _, donate_argnums = maxtext_utils.get_functional_eval_with_signature(
        step, "ds", "ss", "model", self._make_mock_config()
    )
    self.assertEqual(donate_argnums, ())

  def test_nnx_in_shardings_excludes_rng(self):
    """in_shardings should be (state, batch) — no rng slot."""
    step = self._make_mock_eval_step()
    _, in_shardings, _, _, _ = maxtext_utils.get_functional_eval_with_signature(
        step, "batch_sharding", "state_sharding", "model", self._make_mock_config()
    )
    self.assertEqual(len(in_shardings), 2)


class TestGetShapedBatch(unittest.TestCase):
  """Tests for get_shaped_batch."""

  def _make_cfg(
      self,
      *,
      enable_diloco=False,
      use_multimodal=False,
      use_audio=False,
      use_mrope=False,
      model_name="llama3.1-8b",
      training_objective="causal_lm",
  ):
    """Builds the config subset consumed by get_shaped_batch."""
    cfg = MagicMock()
    cfg.enable_diloco = enable_diloco
    cfg.global_batch_size_to_load = 4
    cfg.max_target_length = 16
    cfg.use_multimodal = use_multimodal
    cfg.use_audio = use_audio
    cfg.use_mrope = use_mrope
    cfg.model_name = model_name
    cfg.training_objective = training_objective
    cfg.video_max_grid_t = None
    cfg.video_max_grid_h = None
    cfg.video_max_grid_w = None
    if enable_diloco:
      cfg.num_diloco_replicas = 2
    return cfg

  def test_standard_keys_present(self):
    batch = maxtext_utils.get_shaped_batch(self._make_cfg())
    for key in (
        "inputs",
        "inputs_position",
        "inputs_segmentation",
        "targets",
        "targets_position",
        "targets_segmentation",
    ):
      self.assertIn(key, batch)

  def test_standard_shape(self):
    cfg = self._make_cfg()
    batch = maxtext_utils.get_shaped_batch(cfg)
    expected_shape = (cfg.global_batch_size_to_load, cfg.max_target_length)
    self.assertEqual(batch["inputs"].shape, expected_shape)

  def test_block_diffusion_masks_are_in_shaped_batch(self):
    cfg = self._make_cfg(training_objective="block_diffusion")

    batch = maxtext_utils.get_shaped_batch(cfg)

    self.assertEqual(batch["corruption_mask"].shape, batch["inputs"].shape)
    self.assertEqual(batch["targets_loss_mask"].shape, batch["inputs"].shape)
    self.assertEqual(batch["targets_loss_mask"].dtype, jnp.int32)

  def test_causal_shaped_batch_has_no_diffusion_masks(self):
    batch = maxtext_utils.get_shaped_batch(self._make_cfg())

    self.assertNotIn("corruption_mask", batch)
    self.assertNotIn("targets_loss_mask", batch)

  def test_diloco_shape(self):
    cfg = self._make_cfg(enable_diloco=True)
    batch = maxtext_utils.get_shaped_batch(cfg)
    expected_shape = (
        cfg.num_diloco_replicas,
        cfg.global_batch_size_to_load // cfg.num_diloco_replicas,
        cfg.max_target_length,
    )
    self.assertEqual(batch["inputs"].shape, expected_shape)

  def test_no_image_key_without_multimodal(self):
    batch = maxtext_utils.get_shaped_batch(self._make_cfg(use_multimodal=False))
    self.assertNotIn("images", batch)

  def test_no_audio_key_without_audio(self):
    batch = maxtext_utils.get_shaped_batch(self._make_cfg(use_audio=False))
    self.assertNotIn("audios", batch)

  def test_ming_audio_only_train_eval_and_ga(self):
    """Ming omits `images` and sizes `audios` from `global_batch_size` (for eval and GA > 1)."""
    cfg = self._make_cfg(use_multimodal=True, use_audio=True, model_name="ming-3.0-audio-tiny")
    cfg.micro_batch_size_to_train_on = 4
    cfg.micro_batch_size_to_eval_on = 6
    cfg.global_batch_size_to_load = 12  # e.g. gradient_accumulation_steps=3
    cfg.global_batch_size_to_load_eval = 6
    cfg.audio_max_mel_frames = 2000
    cfg.num_mel_bins_for_audio = 128

    train_batch = maxtext_utils.get_shaped_batch(cfg, is_eval=False)
    self.assertNotIn("images", train_batch)
    self.assertEqual(train_batch["inputs"].shape, (12, 16))
    self.assertEqual(train_batch["audios"].shape, (12, 2000, 128))
    self.assertEqual(train_batch["audios"].dtype, jnp.float32)

    eval_batch = maxtext_utils.get_shaped_batch(cfg, is_eval=True)
    self.assertNotIn("images", eval_batch)
    self.assertEqual(eval_batch["inputs"].shape, (6, 16))
    self.assertEqual(eval_batch["audios"].shape, (6, 2000, 128))

  def test_llama4_includes_image_masks(self):
    """Llama4 uses tile masks shaped as image_shape[:2] = (B*N, num_tiles)."""
    batch = maxtext_utils.get_shaped_batch(self._make_cfg(use_multimodal=True, model_name="llama4-17b-16e"))
    self.assertIn("images", batch)
    self.assertIn("image_masks", batch)
    self.assertEqual(batch["image_masks"].shape, batch["images"].shape[:2])

  def test_qwen_and_gemma_omit_image_masks(self):
    """Non-tiled VLMs must not treat image_shape[:2] (e.g. channels) as masks."""
    for model_name in ("qwen3-vl-2b", "gemma3-4b", "gemma4-e2b"):
      batch = maxtext_utils.get_shaped_batch(self._make_cfg(use_multimodal=True, model_name=model_name))
      self.assertIn("images", batch)
      self.assertNotIn("image_masks", batch, msg=f"{model_name} should omit image_masks")

  def test_mrope_inputs_position_shape(self):
    """inputs_position is (B, S, 3) only for multimodal + MRoPE; else (B, S)."""
    cases = (
        # text-only + MRoPE → still (B, S)
        ({"use_mrope": True, "use_multimodal": False}, (4, 16)),
        # multimodal SFT + MRoPE → (B, S, 3)
        (
            {
                "use_mrope": True,
                "use_multimodal": True,
                "model_name": "qwen3-vl-2b",
            },
            (4, 16, 3),
        ),
        # multimodal SFT without MRoPE → (B, S)
        (
            {
                "use_mrope": False,
                "use_multimodal": True,
                "model_name": "qwen3-vl-2b",
            },
            (4, 16),
        ),
    )
    for cfg_kwargs, expected_inputs_position_shape in cases:
      with self.subTest(**cfg_kwargs):
        batch = maxtext_utils.get_shaped_batch(self._make_cfg(**cfg_kwargs))
        self.assertEqual(batch["inputs_position"].shape, expected_inputs_position_shape)
        self.assertEqual(batch["targets_position"].shape, (4, 16))

  def test_all_values_are_shape_dtype_struct(self):
    batch = maxtext_utils.get_shaped_batch(self._make_cfg())
    for v in batch.values():
      self.assertIsInstance(v, jax.ShapeDtypeStruct)

  def test_get_shaped_batch_unsharded(self):
    """Verify that get_shaped_batch returns unsharded ShapeDtypeStructs by default."""
    cfg = self._make_cfg()
    shaped_batch = maxtext_utils.get_shaped_batch(cfg)
    self.assertIn("inputs", shaped_batch)
    self.assertIsNone(shaped_batch["inputs"].sharding)

  def test_get_shaped_batch_sharded(self):
    """Verify that get_shaped_batch applies the passed sharding to ShapeDtypeStructs."""
    cfg = self._make_cfg()
    devices = np.array(jax.local_devices()[:1]).reshape(
        1,
    )
    mesh = Mesh(devices, ("x",))
    sharding_spec = NamedSharding(mesh, PartitionSpec("x"))
    shaped_batch = maxtext_utils.get_shaped_batch(cfg, batch_sharding=sharding_spec)
    self.assertIn("inputs", shaped_batch)
    self.assertEqual(shaped_batch["inputs"].sharding, sharding_spec)

  def test_get_shaped_batch_simplenamespace_mock_without_vision_encoder_block(self):
    """Verify SimpleNamespace mocks without vision_encoder_block do not raise AttributeError."""
    cfg = SimpleNamespace(
        enable_diloco=False,
        global_batch_size_to_load=4,
        max_target_length=16,
        use_multimodal=True,
        micro_batch_size_to_train_on=4,
        model_name="gemma3-4b",
        use_audio=False,
        use_mrope=False,
    )
    batch = maxtext_utils.get_shaped_batch(cfg)
    self.assertIn("images", batch)
    self.assertEqual(batch["images"].dtype, jnp.int32)

  def test_get_shaped_batch_deepseek41_diloco_5d_shape(self):
    """Verify DeepSeek-V4.1 with DiLoCo produces 5D images shape matching runtime iterator."""
    cfg = SimpleNamespace(
        enable_diloco=True,
        num_diloco_replicas=2,
        global_batch_size_to_load=4,
        max_target_length=16,
        use_multimodal=True,
        micro_batch_size_to_train_on=2,
        model_name="deepseek4.1-flash",
        vision_encoder_block="deepseek41",
        dataset_type="synthetic",
        ds41_vision_grid=[39, 39],
        max_num_images_per_example=1,
        num_channels_for_vit=3,
        patch_size_for_vit=16,
        use_audio=False,
        use_mrope=False,
    )
    batch = maxtext_utils.get_shaped_batch(cfg)
    self.assertIn("images", batch)
    self.assertEqual(batch["images"].ndim, 5)
    self.assertEqual(batch["images"].shape[0], 2)
    self.assertEqual(batch["images"].shape[1], 2)
    self.assertEqual(batch["images"].dtype, jnp.float32)

  def test_get_shaped_batch_deepseek41_leading_batch_sharding(self):
    """Verify 2D batch_sharding applies only to batch axis of 4D images without sharding num_images."""
    cfg = SimpleNamespace(
        enable_diloco=False,
        global_batch_size_to_load=4,
        max_target_length=16,
        use_multimodal=True,
        micro_batch_size_to_train_on=4,
        model_name="deepseek4.1-flash",
        vision_encoder_block="deepseek41",
        dataset_type="synthetic",
        ds41_vision_grid=[39, 39],
        max_num_images_per_example=2,
        num_channels_for_vit=3,
        patch_size_for_vit=16,
        use_audio=False,
        use_mrope=False,
    )
    devices = np.array(jax.local_devices()[:1]).reshape(1, 1)
    mesh = Mesh(devices, ("data", "fsdp"))
    batch_shd = NamedSharding(mesh, PartitionSpec("data", "fsdp"))
    batch = maxtext_utils.get_shaped_batch(cfg, batch_sharding=batch_shd)
    self.assertIn("images", batch)
    self.assertEqual(batch["images"].sharding.spec, PartitionSpec("data", None, None, None))

  def test_get_shaped_batch_deepseek41_diloco_1d_spec_matches_5d_rank(self):
    """Verify 1D DiLoCo data_sharding still yields a rank-5 PartitionSpec for 5D DS4.1 images."""
    cfg = SimpleNamespace(
        enable_diloco=True,
        num_diloco_replicas=1,
        global_batch_size_to_load=2,
        max_target_length=16,
        use_multimodal=True,
        micro_batch_size_to_train_on=2,
        model_name="deepseek4.1-flash",
        vision_encoder_block="deepseek41",
        dataset_type="synthetic",
        ds41_vision_grid=[4, 4],
        max_num_images_per_example=1,
        num_channels_for_vit=3,
        patch_size_for_vit=16,
        use_audio=False,
        use_mrope=False,
    )
    mesh = Mesh(np.array(jax.local_devices()[:1]), ("diloco",))
    batch_shd = NamedSharding(mesh, PartitionSpec("diloco"))
    batch = maxtext_utils.get_shaped_batch(cfg, batch_sharding=batch_shd)
    self.assertEqual(batch["images"].ndim, 5)
    self.assertEqual(
        batch["images"].sharding.spec,
        PartitionSpec("diloco", None, None, None, None),
    )

  def test_deepseek41_cp_gt_num_images_loader_warmup_eval_and_jit(self):
    """End-to-end CP=2 > max_num_images_per_example=1 across DataLoader, warmup, eval, and jit."""
    if jax.device_count() < 2:
      self.skipTest("Requires >= 2 host devices for ici_context_parallelism=2.")
    cfg = pyconfig.initialize(
        [None, get_test_config_path()],
        run_name="test_ds41_cp_gt_images",
        enable_checkpointing=False,
        model_name="deepseek4.1-flash-mini",
        override_model_config=True,
        dataset_type="synthetic",
        use_multimodal=True,
        max_num_images_per_example=1,
        ds41_vision_grid=[4, 4],
        ds41_vision_downsample_ratio=2,
        ds41_image_token_id=100,
        vocab_size=256,
        num_channels_for_vit=3,
        patch_size_for_vit=16,
        per_device_batch_size=2.0,
        eval_per_device_batch_size=2.0,
        max_target_length=32,
        ici_context_parallelism=2,
        ici_data_parallelism=max(jax.device_count() // 2, 1),
        ici_fsdp_parallelism=1,
        warm_input_reshard_before_run_start=True,
        warm_eval_input_reshard_before_run_start=True,
        skip_jax_distributed_system=True,
    )
    mesh = Mesh(maxtext_utils.create_device_mesh(cfg), cfg.mesh_axes)
    train_base_shd = sharding.get_input_data_sharding(cfg, mesh)
    self.assertIn("context", str(train_base_shd.spec[1]))

    data_iter = SyntheticDataIterator(cfg, mesh, is_training=True)
    data_loader = DataLoader(cfg, mesh, data_iter, None)
    loaded_batch = data_loader.load_next_batch()
    self.assertEqual(loaded_batch["inputs"].sharding.spec[1], "context")
    self.assertIsNone(loaded_batch["images"].sharding.spec[1])

    shaped_train = maxtext_utils.get_shaped_batch(cfg, batch_sharding=train_base_shd)
    eval_base_shd = sharding.get_input_data_sharding(cfg, mesh, rules=cfg.logical_axis_rules_for_eval)
    shaped_eval = maxtext_utils.get_shaped_batch(cfg, batch_sharding=eval_base_shd, is_eval=True)

    train_utils.prepare_before_run_start(
        cfg,
        {"w": jnp.ones((1,), dtype=jnp.float32)},
        lambda step: jnp.float32(1.0),
        0,
        mesh,
        data_loader,
        shaped_train,
        shaped_eval_batch=shaped_eval,
    )

    train_shd = sharding.get_input_batch_sharding(cfg, data_loader.input_data_shardings, shaped_train.keys())
    train_shaped_warmup = {
        k: jax.ShapeDtypeStruct(
            v.shape,
            v.dtype,
            sharding=train_shd[k] if isinstance(train_shd, dict) else train_shd,
        )
        for k, v in shaped_train.items()
    }
    warmup_batch = pre_train.make_synthetic_batch(cfg, train_shaped_warmup, seed=0)
    self.assertIsNone(warmup_batch["images"].sharding.spec[1])

    eval_iter = SyntheticDataIterator(cfg, mesh, is_training=False)
    eval_batch_shd = sharding.get_input_batch_sharding(cfg, eval_base_shd, next(eval_iter).keys())
    eval_put = jax.device_put(next(eval_iter), eval_batch_shd)
    self.assertIsNone(eval_put["images"].sharding.spec[1])

    replicated = NamedSharding(mesh, PartitionSpec())

    def _dummy_train(_m, _c, _ss, _ps, state, batch):
      return state, {"sum": jnp.sum(batch["inputs"]) + jnp.sum(batch["images"])}

    def _dummy_eval(_m, _c, _state, batch):
      return {"sum": jnp.sum(batch["inputs"]) + jnp.sum(batch["images"])}

    fn_train, in_tr, out_tr, _, donate_tr = maxtext_utils.get_functional_train_with_signature(
        _dummy_train, train_base_shd, replicated, None, cfg
    )
    fn_eval, in_ev, out_ev, _, _ = maxtext_utils.get_functional_eval_with_signature(
        _dummy_eval, eval_base_shd, replicated, None, cfg
    )
    self.assertIsInstance(in_tr[1], dict)
    self.assertIsInstance(in_ev[1], dict)
    self.assertIsNone(in_tr[1]["images"].spec[1])
    self.assertIsNone(in_ev[1]["images"].spec[1])

    p_train = jax.jit(fn_train, in_shardings=in_tr, out_shardings=out_tr, donate_argnums=donate_tr)
    p_eval = jax.jit(fn_eval, in_shardings=in_ev, out_shardings=out_ev)
    _, tr_out = p_train(jnp.array(1.0), loaded_batch)
    ev_out = p_eval(jnp.array(1.0), eval_put)
    self.assertTrue(bool(jnp.isfinite(tr_out["sum"])))
    self.assertTrue(bool(jnp.isfinite(ev_out["sum"])))

  def test_get_batch_sharding_for_batch_non_dict_vs_dict(self):
    """Returns base data_sharding for non-dict batches and per-key shardings for dicts."""
    cfg = SimpleNamespace(use_multimodal=True, vision_encoder_block="deepseek41", enable_diloco=False)
    mesh = Mesh(np.array(jax.local_devices()[:1]).reshape(1, 1), ("data", "context"))
    base_shd = NamedSharding(mesh, PartitionSpec("data", "context"))
    self.assertIs(sharding.get_batch_sharding_for_batch(cfg, base_shd, jnp.zeros((1, 4))), base_shd)
    dict_shd = sharding.get_batch_sharding_for_batch(
        cfg,
        base_shd,
        {"inputs": None, "images": None, "image_masks": None, "image_grids": None},
    )
    self.assertIsInstance(dict_shd, dict)
    self.assertEqual(dict_shd["inputs"], base_shd)
    self.assertEqual(dict_shd["images"].spec, PartitionSpec("data", None, None, None))
    self.assertEqual(dict_shd["image_masks"].spec, PartitionSpec("data", None))
    self.assertEqual(dict_shd["image_grids"].spec, PartitionSpec("data", None, None))

  def test_get_shaped_batch_deepseek41_dynamic_vision_grid(self):
    """Verifies get_shaped_batch emits P_max images, image_masks, and image_grids with leading-batch shardings."""
    cfg = SimpleNamespace(
        enable_diloco=False,
        global_batch_size_to_load=4,
        max_target_length=16,
        use_multimodal=True,
        micro_batch_size_to_train_on=4,
        model_name="deepseek4.1-flash",
        vision_encoder_block="deepseek41",
        dataset_type="hf",
        ds41_dynamic_vision_grid=True,
        ds41_vision_grid=[6, 9],
        ds41_vision_downsample_ratio=3,
        ds41_vision_max_n_token=32,
        max_num_images_per_example=2,
        num_channels_for_vit=3,
        patch_size_for_vit=14,
        use_audio=False,
        use_mrope=False,
    )
    mesh = Mesh(np.array(jax.local_devices()[:1]).reshape(1, 1), ("data", "context"))
    base_shd = NamedSharding(mesh, PartitionSpec("data", "context"))
    batch = maxtext_utils.get_shaped_batch(cfg, batch_sharding=base_shd)
    p_max = 9 * (32 - 3)
    self.assertEqual(batch["images"].shape, (4, 2, p_max, 588))
    self.assertEqual(batch["image_masks"].shape, (4, 2))
    self.assertEqual(batch["image_grids"].shape, (4, 2, 2))
    self.assertEqual(batch["images"].sharding.spec, PartitionSpec("data", None, None, None))
    self.assertEqual(batch["image_masks"].sharding.spec, PartitionSpec("data", None))
    self.assertEqual(batch["image_grids"].sharding.spec, PartitionSpec("data", None, None))


class TestShouldPreventCseInRemat(unittest.TestCase):
  """Tests for should_prevent_cse_in_remat."""

  def _make_cfg(self, scan_layers=False, gradient_accumulation_steps=1, hardware="tpu", scan_remat_prevent_cse=False):
    cfg = MagicMock()
    cfg.scan_layers = scan_layers
    cfg.gradient_accumulation_steps = gradient_accumulation_steps
    cfg.hardware = hardware
    cfg.scan_remat_prevent_cse = scan_remat_prevent_cse
    return cfg

  def test_scan_layers_returns_false(self):
    self.assertFalse(maxtext_utils.should_prevent_cse_in_remat(self._make_cfg(scan_layers=True)))

  def test_gpu_with_grad_accum_returns_false(self):
    cfg = self._make_cfg(scan_layers=False, gradient_accumulation_steps=4, hardware="gpu")
    self.assertFalse(maxtext_utils.should_prevent_cse_in_remat(cfg))

  def test_gpu_multiprocess_with_grad_accum_returns_false(self):
    cfg = self._make_cfg(
        scan_layers=False,
        gradient_accumulation_steps=4,
        hardware="gpu_multiprocess",
    )
    self.assertFalse(maxtext_utils.should_prevent_cse_in_remat(cfg))

  def test_tpu_with_grad_accum_returns_true(self):
    cfg = self._make_cfg(scan_layers=False, gradient_accumulation_steps=4, hardware="tpu")
    self.assertTrue(maxtext_utils.should_prevent_cse_in_remat(cfg))

  def test_default_case_returns_true(self):
    self.assertTrue(maxtext_utils.should_prevent_cse_in_remat(self._make_cfg()))

  def test_scan_remat_prevent_cse_only_affects_the_scanned_layer_remat(self):
    cfg = self._make_cfg(scan_layers=True, gradient_accumulation_steps=4, hardware="gpu", scan_remat_prevent_cse=True)
    self.assertFalse(maxtext_utils.should_prevent_cse_in_remat(cfg))
    self.assertTrue(maxtext_utils.should_prevent_cse_in_scanned_layer_remat(cfg))

  def test_scanned_layer_remat_defaults_to_should_prevent_cse_in_remat(self):
    for scan_layers, ga, hardware in ((True, 1, "tpu"), (True, 4, "gpu"), (False, 1, "tpu"), (False, 4, "gpu")):
      cfg = self._make_cfg(scan_layers=scan_layers, gradient_accumulation_steps=ga, hardware=hardware)
      with self.subTest(scan_layers=scan_layers, ga=ga, hardware=hardware):
        self.assertEqual(
            maxtext_utils.should_prevent_cse_in_scanned_layer_remat(cfg), maxtext_utils.should_prevent_cse_in_remat(cfg)
        )


class TestCalculateTokensTrainingPerDevice(unittest.TestCase):
  """Tests for calculate_tokens_training_per_device."""

  def test_basic_calculation(self):
    cfg = MagicMock()
    cfg.max_target_length = 128
    cfg.per_device_batch_size = 2
    cfg.gradient_accumulation_steps = 4
    result = maxtext_utils.calculate_tokens_training_per_device(cfg)
    self.assertEqual(result, 128 * 2 * 4)

  def test_constant_padded_mode_uses_logical_training_batch(self):
    cfg = MagicMock()
    cfg.max_target_length = 128
    cfg.per_device_batch_size = 7.0
    cfg.gradient_accumulation_steps = 1
    cfg.logical_global_batch_size_to_train_on = 100
    cfg.num_target_devices = 16
    result = maxtext_utils.calculate_tokens_training_per_device(cfg)
    self.assertEqual(result, 128 * 100 / 16)


class TestCalculateIndexerMaskRatio(unittest.TestCase):
  """Tests for calculate_indexer_mask_ratio."""

  def test_half_topk(self):
    # K=T/2: ratio=0.5, mask = 0.5 - 0.5*0.25 = 0.375
    result = maxtext_utils.calculate_indexer_mask_ratio(indexer_topk=4, max_target_length=8)
    self.assertAlmostEqual(result, 0.375, places=6)

  def test_full_topk_equals_dense(self):
    # K=T: ratio=1, mask = 1 - 0.5 = 0.5 (same as causal)
    result = maxtext_utils.calculate_indexer_mask_ratio(indexer_topk=8, max_target_length=8)
    self.assertAlmostEqual(result, 0.5, places=6)

  def test_small_topk(self):
    # K=1, T=100: ratio=0.01, mask ≈ 0.01 - 0.5*0.0001 ≈ 0.00995
    result = maxtext_utils.calculate_indexer_mask_ratio(indexer_topk=1, max_target_length=100)
    expected = 0.01 - 0.5 * (0.01**2)
    self.assertAlmostEqual(result, expected, places=8)


class TestCalculateFfnMatmulTflops(unittest.TestCase):
  """Tests for calculate_ffn_mamtul_tflops_per_device."""

  def _make_cfg(self, num_activations=2):
    cfg = MagicMock()
    cfg.per_device_batch_size = 1
    cfg.max_target_length = 64
    cfg.emb_dim = 512
    cfg.mlp_activations = ["silu"] * num_activations
    return cfg

  def test_total_flops_positive(self):
    result = maxtext_utils.calculate_ffn_mamtul_tflops_per_device(self._make_cfg(), mlp_dim=2048)
    self.assertGreater(result, 0)

  def test_scales_with_mlp_dim(self):
    cfg = self._make_cfg()
    small = maxtext_utils.calculate_ffn_mamtul_tflops_per_device(cfg, mlp_dim=1024)
    large = maxtext_utils.calculate_ffn_mamtul_tflops_per_device(cfg, mlp_dim=4096)
    self.assertGreater(large, small)

  def test_single_activation(self):
    """With one activation, ffn1 uses 1x mlp_dim."""
    cfg = self._make_cfg(num_activations=1)
    result = maxtext_utils.calculate_ffn_mamtul_tflops_per_device(cfg, mlp_dim=2048)
    expected_ffn1 = 2 * 1 * 64 * 2048 * 512 * 1
    expected_ffn2 = 2 * 1 * 64 * 2048 * 512
    self.assertEqual(result, expected_ffn1 + expected_ffn2)


class TestGetDenseMoeLayers(unittest.TestCase):
  """Tests for get_dense_moe_layers."""

  def _make_cfg(
      self,
      decoder_block,
      num_decoder_layers=32,
      first_num_dense_layers=3,
      interleave_moe_layer_step=4,
  ):
    """Builds a mock config with the given decoder block and MoE cadence."""
    cfg = MagicMock()
    cfg.decoder_block = decoder_block
    cfg.num_decoder_layers = num_decoder_layers
    cfg.first_num_dense_layers = first_num_dense_layers
    cfg.interleave_moe_layer_step = interleave_moe_layer_step
    return cfg

  def test_deepseek_block(self):
    cfg = self._make_cfg(DecoderBlockType.DEEPSEEK, num_decoder_layers=32, first_num_dense_layers=3)
    dense, moe = maxtext_utils.get_dense_moe_layers(cfg)
    self.assertEqual(dense, 3)
    self.assertEqual(moe, 29)

  def test_llama4_block(self):
    cfg = self._make_cfg(DecoderBlockType.LLAMA4, num_decoder_layers=16, interleave_moe_layer_step=4)
    dense, moe = maxtext_utils.get_dense_moe_layers(cfg)
    self.assertEqual(moe, 4)  # 16 // 4
    self.assertEqual(dense, 12)  # 16 - 4

  def test_qwen3_next_block(self):
    cfg = self._make_cfg(DecoderBlockType.QWEN3_NEXT, num_decoder_layers=8)
    dense, moe = maxtext_utils.get_dense_moe_layers(cfg)
    self.assertEqual(dense, 0)
    self.assertEqual(moe, 8)

  def test_qwen3_5_moe_block(self):
    cfg = self._make_cfg(DecoderBlockType.QWEN3_5, num_decoder_layers=8)
    cfg.num_experts = 256
    dense, moe = maxtext_utils.get_dense_moe_layers(cfg)
    self.assertEqual(dense, 0)
    self.assertEqual(moe, 8)

  def test_qwen3_5_dense_block(self):
    cfg = self._make_cfg(DecoderBlockType.QWEN3_5, num_decoder_layers=8)
    cfg.num_experts = 1
    dense, moe = maxtext_utils.get_dense_moe_layers(cfg)
    self.assertEqual(dense, 8)
    self.assertEqual(moe, 0)

  def test_unsupported_block_raises(self):
    cfg = self._make_cfg(DecoderBlockType.DEFAULT)
    with self.assertRaises(ValueError):
      maxtext_utils.get_dense_moe_layers(cfg)


class TestCalculatePrefillTflops(unittest.TestCase):
  """Tests for calculate_prefill_tflops_per_device."""

  def _make_cfg(self, num_query_heads=8, num_decoder_layers=2, head_dim=64):
    cfg = MagicMock()
    cfg.num_query_heads = num_query_heads
    cfg.num_decoder_layers = num_decoder_layers
    cfg.head_dim = head_dim
    return cfg

  def test_returns_three_positive_values(self):
    cfg = self._make_cfg()
    total, lw, attn = maxtext_utils.calculate_prefill_tflops_per_device(
        num_model_parameters=1_000_000, prefill_length=128, config=cfg, log=False
    )
    self.assertGreater(total, 0)
    self.assertGreater(lw, 0)
    self.assertGreater(attn, 0)

  def test_total_is_sum_of_parts(self):
    cfg = self._make_cfg()
    total, lw, attn = maxtext_utils.calculate_prefill_tflops_per_device(
        num_model_parameters=500_000, prefill_length=64, config=cfg, log=False
    )
    self.assertAlmostEqual(total, lw + attn, places=10)

  def test_scales_with_prefill_length(self):
    cfg = self._make_cfg()
    _, _, attn_short = maxtext_utils.calculate_prefill_tflops_per_device(
        num_model_parameters=1_000_000, prefill_length=64, config=cfg, log=False
    )
    _, _, attn_long = maxtext_utils.calculate_prefill_tflops_per_device(
        num_model_parameters=1_000_000, prefill_length=128, config=cfg, log=False
    )
    # Attention scales quadratically with prefill length
    self.assertGreater(attn_long, attn_short * 3)

  def test_full_attention_doubles_prefill_attention_tflops(self):
    causal_cfg = self._make_cfg()
    causal_cfg.attention_type = "global"
    full_cfg = self._make_cfg()
    full_cfg.attention_type = "full"
    total_c, lw_c, attn_c = maxtext_utils.calculate_prefill_tflops_per_device(
        num_model_parameters=1_000_000, prefill_length=128, config=causal_cfg, log=False
    )
    total_f, lw_f, attn_f = maxtext_utils.calculate_prefill_tflops_per_device(
        num_model_parameters=1_000_000, prefill_length=128, config=full_cfg, log=False
    )
    self.assertAlmostEqual(lw_f, lw_c, places=10)
    self.assertAlmostEqual(attn_f, 2.0 * attn_c, places=10)
    self.assertAlmostEqual(total_f, lw_f + attn_f, places=10)
    self.assertGreater(total_f, total_c)


class TestSetupTrainingState(unittest.TestCase):
  """Tests for setup_training_state (thin wrapper over setup_initial_state)."""

  def setUp(self):
    self.config = pyconfig.initialize([None, get_test_config_path()], enable_checkpointing=False)
    devices_array = maxtext_utils.create_device_mesh(self.config)
    self.mesh = Mesh(devices_array, self.config.mesh_axes)
    self._create_model_partial, self.model = model_creation_utils.create_nnx_abstract_model(self.config, self.mesh)

  def test_setup_training_state_returns_train_state(self):
    tx = optax.adam(learning_rate=0.001)

    def create_train_state_fn():
      nnx_model = self._create_model_partial()
      optimizer = nnx.Optimizer(nnx_model, tx, wrt=nnx.Param)
      return train_state_nnx.TrainStateNNX(nnx_model, optimizer)

    init_state_fn = create_train_state_fn
    state, _, _, _, was_restored = maxtext_utils.setup_training_state(None, self.config, self.mesh, None, init_state_fn)
    self.assertFalse(was_restored)
    self.assertIsNotNone(state.optimizer)


class TestSaveQuantizedCheckpoint(unittest.TestCase):
  """Tests for save_quantized_checkpoint_if_configured."""

  def test_raises_when_no_quantization(self):
    cfg = MagicMock()
    cfg.quantization = ""
    with self.assertRaises(AssertionError):
      maxtext_utils.save_quantized_checkpoint_if_configured(cfg, params={})

  @unittest.mock.patch.object(maxtext_utils, "checkpointing")
  def test_skips_save_when_path_empty(self, mock_ckpt):
    cfg = MagicMock()
    cfg.quantization = "int8"
    cfg.save_quantized_params_path = ""
    maxtext_utils.save_quantized_checkpoint_if_configured(cfg, params={})
    mock_ckpt.save_params_to_path.assert_not_called()

  @unittest.mock.patch.object(maxtext_utils, "checkpointing")
  def test_calls_save_when_path_set(self, mock_ckpt):
    cfg = MagicMock()
    cfg.quantization = "int8"
    cfg.save_quantized_params_path = "/tmp/quantized"
    cfg.checkpoint_storage_use_ocdbt = True
    cfg.checkpoint_storage_use_zarr3 = True
    maxtext_utils.save_quantized_checkpoint_if_configured(cfg, params={"w": jnp.ones((2,))})
    mock_ckpt.save_params_to_path.assert_called_once()


class TestAddConfigToSummaryWriter(unittest.TestCase):
  """Tests for add_config_to_summary_writer."""

  def test_calls_add_text_for_each_key(self):
    cfg = MagicMock()
    cfg.get_keys.return_value = {"learning_rate": 0.001, "steps": 100}
    mock_writer = MagicMock()

    with unittest.mock.patch.object(max_utils, "add_text_to_summary_writer") as mock_add:
      maxtext_utils.add_config_to_summary_writer(cfg, mock_writer)
      # Should have been called once per config key (process_index==0 in tests)
      if jax.process_index() == 0:
        self.assertEqual(mock_add.call_count, 2)

  def test_skips_secret_keys_for_hyperparameters(self):
    secret = "hf_test_secret_token_123"
    cfg = pyconfig.initialize(
        ["", get_test_config_path()],
        run_name="redaction_test",
        base_output_directory="/tmp/maxtext_redaction_test",
        enable_checkpointing=False,
        skip_jax_distributed_system=True,
        log_config=False,
        hf_access_token=secret,
    )
    self.assertEqual(cfg.hf_access_token, secret)

    mock_writer = MagicMock()
    with patch("jax.process_index", return_value=0):
      maxtext_utils.add_config_to_summary_writer(cfg, mock_writer)

    entries = {call.args[0]: call.args[1] for call in mock_writer.add_text.call_args_list}
    self.assertEqual(entries.get("run_name"), "redaction_test")
    self.assertNotIn("hf_access_token", entries)
    for value in entries.values():
      self.assertNotIn(secret, value)

  def test_skips_secret_keys_for_pydantic_and_dict(self):
    secret = "hf_pydantic_secret_789"
    pydantic_cfg = pyconfig.initialize_pydantic(
        ["", get_test_config_path()],
        run_name="pydantic_redaction_test",
        base_output_directory="/tmp/maxtext_redaction_test",
        enable_checkpointing=False,
        skip_jax_distributed_system=True,
        log_config=False,
        hf_access_token=secret,
    )

    for cfg in (pydantic_cfg, {"steps": 42, "hf_access_token": secret}):
      mock_writer = MagicMock()
      with patch("jax.process_index", return_value=0):
        maxtext_utils.add_config_to_summary_writer(cfg, mock_writer)

      entries = {call.args[0]: call.args[1] for call in mock_writer.add_text.call_args_list}
      self.assertTrue(entries)
      self.assertNotIn("hf_access_token", entries)
      for value in entries.values():
        self.assertNotIn(secret, value)


class TestMaybeDumpJaxpr(unittest.TestCase):
  """Tests for maybe_dump_jaxpr."""

  def test_early_return_when_disabled(self):
    cfg = MagicMock()
    cfg.dump_jaxpr = False
    # Should return immediately without calling any JAX tracing (no exception raised)
    maxtext_utils.maybe_dump_jaxpr(cfg, p_train_step=None, train_step_inputs=None)

  @pytest.mark.tpu_only
  def test_traces_with_abstract_inputs_and_unwrapped_function(self):
    cfg = MagicMock()
    cfg.dump_jaxpr = True
    cfg.dump_jaxpr_local_dir = "/tmp/nonexistent_jaxpr_test_dir"
    cfg.dump_jaxpr_gcs_dir = ""

    @jax.jit
    def dummy_func(x):
      return x * 2

    with (
        unittest.mock.patch("builtins.open", unittest.mock.mock_open()),
        unittest.mock.patch("os.makedirs"),
        unittest.mock.patch("jax.make_jaxpr") as mock_make_jaxpr,
    ):

      mock_tracer = MagicMock()
      mock_make_jaxpr.return_value = mock_tracer
      mock_tracer.return_value = MagicMock()

      input_array = jnp.ones((4, 5), dtype=jnp.float32)
      maxtext_utils.maybe_dump_jaxpr(cfg, dummy_func, (input_array,))

      # 1. Verify make_jaxpr was called with the underlying unwrapped function
      mock_make_jaxpr.assert_called_once_with(dummy_func.__wrapped__)

      # 2. Verify the input arguments passed to the tracer were mapped to abstract ShapeDtypeStruct
      called_args, _ = mock_tracer.call_args
      self.assertEqual(len(called_args), 1)
      self.assertIsInstance(called_args[0], jax.ShapeDtypeStruct)
      self.assertEqual(called_args[0].shape, (4, 5))
      self.assertEqual(called_args[0].dtype, jnp.float32)


class TestPrintShardingsParams(unittest.TestCase):
  """Tests for print_shardings_params — normalization branches."""

  def setUp(self):
    """Build a minimal mesh and sharded param for testing."""
    self.mesh = Mesh(np.array(jax.devices()), ("data",))

  def _make_simple_params(self):
    """Return (params, param_sharding, logical) without a .params attribute."""
    params = {"w": jnp.ones((4,))}
    param_sharding = {"w": NamedSharding(self.mesh, PartitionSpec(None))}
    logical = {"w": PartitionSpec(None)}
    return params, param_sharding, logical

  def test_runs_with_dict_inputs_and_logical(self):
    """Linen-style dict inputs get wrapped in {"params": ...} before traversal."""
    params, param_sharding, logical = self._make_simple_params()
    maxtext_utils.print_shardings_params(params, param_sharding, mesh=self.mesh, logical_annotations=logical)

  def test_runs_without_logical_annotations(self):
    """logical_annotations=None should be handled (no logical column)."""
    params, param_sharding, _ = self._make_simple_params()
    maxtext_utils.print_shardings_params(params, param_sharding, mesh=self.mesh, logical_annotations=None)

  def test_runs_with_nnx_state_input(self):
    """nnx.State input bypasses the {"params": ...} wrapping path."""
    params = nnx.State({"w": nnx.Param(jnp.ones((4,)))})
    param_sharding = nnx.State({"w": nnx.Param(NamedSharding(self.mesh, PartitionSpec(None)))})
    maxtext_utils.print_shardings_params(params, param_sharding, mesh=self.mesh, logical_annotations=None)


class TestNNXAbstractState(unittest.TestCase):
  """Test the get_abstract_state_nnx func."""

  @dataclass
  class MockConfig:
    init_weights_seed: int = 42
    shard_optimizer_over_data: bool = False
    optimizer_memory_host_offload: bool = False
    optimizer_device_resident_gib: float = 0.0
    parameter_memory_host_offload: bool = False
    param_scan_axis: int = 0
    scan_layers: bool = True
    use_m3_model: bool = False
    logical_axis_rules: list = field(default_factory=lambda: [["data", ["data"]], ["model", ["model"]]])

  class MockTrainState(nnx.Module):
    """Simulates a TrainState with params and optimizer state."""

    def __init__(self, rngs: nnx.Rngs):
      # Model parameters
      device_num = len(jax.local_devices())
      self.params = nnx.Linear(
          2,
          4,
          kernel_init=nnx.with_partitioning(nnx.initializers.ones, sharding=("model",)),
          rngs=rngs,
      )
      # Simulated optimizer state
      self.optimizer = nnx.Variable(jnp.zeros((device_num,)), sharding=("model",))

  def setUp(self):
    # Create a real 1D mesh on local devices
    devices = jax.local_devices()
    self.mesh = Mesh(
        mesh_utils.create_device_mesh((len(devices), 1)),
        axis_names=("model", "data"),
    )
    self.config = self.MockConfig()
    # Stub remove_size_one_mesh_axis so that resolved specs are returned unreduced,
    # allowing verification of naming resolution without being stripped by size-one mesh dims.
    self._old_remove_size_one_mesh_axis = sharding.remove_size_one_mesh_axis
    sharding.remove_size_one_mesh_axis = lambda spec, mesh: spec

  def tearDown(self):
    sharding.remove_size_one_mesh_axis = self._old_remove_size_one_mesh_axis

  def nnx_init_trainstate_wrapper(self):
    """Wrapper to initialize the mock NNX model."""
    rngs = maxtext_utils_nnx.create_nnx_rngs(self.config)
    return self.MockTrainState(rngs)

  def test_basic_abstraction(self):
    """Verifies the basic return structure and partition spec extraction."""
    abstract_state, annotations, shardings = maxtext_utils.get_abstract_state_nnx(
        self.config, self.mesh, self.nnx_init_trainstate_wrapper
    )

    # Check return types
    self.assertIsInstance(abstract_state, nnx.State)
    self.assertIsInstance(annotations, nnx.State)
    self.assertIsInstance(shardings, nnx.State)

    # Verify PartitionSpec was extracted correctly from the mock model's annotations
    # Path: params -> kernel -> spec
    self.assertEqual(
        annotations.params.kernel.get_value(),
        PartitionSpec(
            "model",
        ),
    )

  def test_shard_optimizer_over_data(self):
    """Verifies that 'data' is added to optimizer sharding using the real utility."""
    self.config.shard_optimizer_over_data = True

    _, annotations, _ = maxtext_utils.get_abstract_state_nnx(self.config, self.mesh, self.nnx_init_trainstate_wrapper)

    # Original Pspec for optimizer was PartitionSpec(None).
    # add_data_to_sharding should find that dim 0 is compatible with mesh 'data'
    # and update it to PartitionSpec(('data',)).
    opt_spec = annotations.optimizer.get_value()

    # Verify 'data' is now in the spec
    self.assertEqual(opt_spec, PartitionSpec(("data", "model")))

  def test_optimizer_host_offload(self):
    """Verifies that optimizer memory is moved to host when configured."""
    self.config.optimizer_memory_host_offload = True

    _, _, shardings = maxtext_utils.get_abstract_state_nnx(self.config, self.mesh, self.nnx_init_trainstate_wrapper)

    # Optimizer state should be pinned to host
    opt_sharding = shardings.optimizer.get_value()
    self.assertEqual(opt_sharding.memory_kind, "pinned_host")

    # Params should still be on default memory (usually device)
    param_sharding = shardings.params.kernel.get_value()
    self.assertNotEqual(param_sharding.memory_kind, "pinned_host")

  def test_parameter_host_offload(self):
    """Verifies that parameter memory is moved to host when configured."""
    self.config.parameter_memory_host_offload = True
    self.config.param_scan_axis = 0

    _, _, shardings = maxtext_utils.get_abstract_state_nnx(self.config, self.mesh, self.nnx_init_trainstate_wrapper)

    # Parameters should be pinned to host
    param_sharding = shardings.params.kernel.get_value()
    self.assertEqual(param_sharding.memory_kind, "pinned_host")

  def test_invalid_init_fn(self):
    """Ensures function raises error if no init function is provided."""
    with self.assertRaises(AssertionError):
      maxtext_utils.get_abstract_state_nnx(self.config, self.mesh, None)

  def test_get_abstract_state_nnx_with_graphdef_single_trace(self):
    """Verifies get_abstract_state_nnx_with_graphdef returns graphdef in a single eval_shape trace."""
    call_count = 0

    def counting_init():
      nonlocal call_count
      call_count += 1
      return self.nnx_init_trainstate_wrapper()

    abstract_state, annotations, shardings, graphdef = maxtext_utils.get_abstract_state_nnx_with_graphdef(
        self.config, self.mesh, counting_init
    )
    self.assertEqual(call_count, 1)
    self.assertIsInstance(graphdef, nnx.GraphDef)
    reconstructed = nnx.merge(graphdef, abstract_state)
    self.assertIsInstance(reconstructed, self.MockTrainState)
    ref_state, ref_annotations, ref_shardings = maxtext_utils.get_abstract_state_nnx(
        self.config, self.mesh, self.nnx_init_trainstate_wrapper
    )
    self.assertEqual(
        jax.tree_util.tree_structure(abstract_state),
        jax.tree_util.tree_structure(ref_state),
    )
    self.assertEqual(annotations.params.kernel.get_value(), ref_annotations.params.kernel.get_value())
    self.assertEqual(shardings.params.kernel.get_value(), ref_shardings.params.kernel.get_value())


class TestKVCacheScanHelpers(unittest.TestCase):
  """Tests for KV cache scan helper functions."""

  def test_prepare_kv_caches_for_scan_valid(self):
    kv_caches = [
        jnp.array([1.0]),
        jnp.array([2.0]),
        jnp.array([3.0]),
        jnp.array([4.0]),
    ]
    # scan_length = 2, block_len = 2
    grouped = maxtext_utils.prepare_kv_caches_for_scan(kv_caches, scan_length=2, block_len=2, stack=False)
    self.assertEqual(len(grouped), 2)
    self.assertEqual(grouped[0], (kv_caches[0], kv_caches[1]))
    self.assertEqual(grouped[1], (kv_caches[2], kv_caches[3]))

  def test_prepare_kv_caches_for_scan_invalid_type(self):
    kv_caches_tuple = (jnp.array([1.0]), jnp.array([2.0]))
    with self.assertRaises(TypeError):
      maxtext_utils.prepare_kv_caches_for_scan(kv_caches_tuple, scan_length=1, block_len=2)

    kv_caches_array = jnp.array([1.0, 2.0])
    with self.assertRaises(TypeError):
      maxtext_utils.prepare_kv_caches_for_scan(kv_caches_array, scan_length=1, block_len=2)

  def test_update_kv_caches_after_scan_valid(self):
    kv_caches = [
        jnp.array([1.0]),
        jnp.array([2.0]),
        jnp.array([3.0]),
        jnp.array([4.0]),
    ]
    returned_kv_cache = [
        (jnp.array([10.0]), jnp.array([20.0])),
        (jnp.array([30.0]), jnp.array([40.0])),
    ]

    maxtext_utils.update_kv_caches_after_scan(kv_caches, returned_kv_cache, scan_length=2, block_len=2, stacked=False)

    self.assertTrue(jnp.array_equal(kv_caches[0], jnp.array([10.0])))
    self.assertTrue(jnp.array_equal(kv_caches[1], jnp.array([20.0])))
    self.assertTrue(jnp.array_equal(kv_caches[2], jnp.array([30.0])))
    self.assertTrue(jnp.array_equal(kv_caches[3], jnp.array([40.0])))

  def test_update_kv_caches_after_scan_invalid_type(self):
    kv_caches_tuple = (jnp.array([1.0]), jnp.array([2.0]))
    returned_kv_cache = [(jnp.array([10.0]), jnp.array([20.0]))]
    with self.assertRaises(TypeError):
      maxtext_utils.update_kv_caches_after_scan(kv_caches_tuple, returned_kv_cache, scan_length=1, block_len=2)


class TestGetSaveAndOffloadNames(unittest.TestCase):
  """Tests for maxtext_utils.get_save_and_offload_names (pure config logic, no device needed)."""

  @staticmethod
  def _cfg(remat_policy, tensors_on_device=None, tensors_to_offload=None, moe_ring_pipeline_mode="none"):
    return SimpleNamespace(
        remat_policy=remat_policy,
        tensors_on_device=tensors_on_device,
        tensors_to_offload=tensors_to_offload,
        moe_ring_pipeline_mode=moe_ring_pipeline_mode,
    )

  def test_named_preset_matches_equivalent_custom(self):
    """qkv_proj_offloaded's offload names resolve identically to an equivalent custom config.

    A real custom config keeps decoder_layer_input on device by default, so its full tuple
    differs from the preset by that (benign, boundary) save entry -- assert only the offload halves.
    """
    _, preset_offload = maxtext_utils.get_save_and_offload_names(self._cfg("qkv_proj_offloaded"))
    _, custom_offload = maxtext_utils.get_save_and_offload_names(
        self._cfg(
            "custom",
            tensors_on_device=["decoder_layer_input"],
            tensors_to_offload=["query_proj", "value_proj", "key_proj", "kv_proj"],
        )
    )
    self.assertEqual(custom_offload, preset_offload)

  def test_kv_proj_retained_in_offload_presets(self):
    """Regression guard: kv_proj must stay in the offload presets (it is a real checkpoint name)."""
    _, qkv_offload = maxtext_utils.get_save_and_offload_names(self._cfg("qkv_proj_offloaded"))
    _, minimal_offload = maxtext_utils.get_save_and_offload_names(self._cfg("minimal_offloaded"))
    self.assertIn("kv_proj", qkv_offload)
    self.assertIn("kv_proj", minimal_offload)

  def test_custom_reads_config_lists(self):
    save, offload = maxtext_utils.get_save_and_offload_names(
        self._cfg("custom", tensors_on_device=["context"], tensors_to_offload=["out_proj"])
    )
    self.assertEqual(save, ["context"])
    self.assertEqual(offload, ["out_proj"])

  def test_custom_handles_none_lists(self):
    self.assertEqual(maxtext_utils.get_save_and_offload_names(self._cfg("custom")), ([], []))

  def test_non_offloading_policies_return_empty(self):
    """Policies that don't use the save/offload split contribute no names to it."""
    for policy in ("full", "minimal", "save_out_proj", "save_qkv_proj", "none"):
      self.assertEqual(maxtext_utils.get_save_and_offload_names(self._cfg(policy)), ([], []))

  def test_combine_per_chunk_adds_moe_combine_order_without_mutating_config(self):
    """moe_ring_pipeline_mode='combine_per_chunk' injects 'moe_combine_order' via get_save_and_offload_names only."""
    for preset in ("qkv_proj_offloaded", "minimal_offloaded"):
      save, offload = maxtext_utils.get_save_and_offload_names(
          self._cfg(preset, moe_ring_pipeline_mode="combine_per_chunk")
      )
      self.assertEqual(save, ["moe_combine_order"])
      self.assertTrue(offload)

    on_device = ["context"]
    save_custom, offload_custom = maxtext_utils.get_save_and_offload_names(
        self._cfg(
            "custom",
            tensors_on_device=on_device,
            tensors_to_offload=["out_proj"],
            moe_ring_pipeline_mode="combine_per_chunk",
        )
    )
    self.assertEqual(save_custom, ["context", "moe_combine_order"])
    self.assertEqual(offload_custom, ["out_proj"])
    self.assertEqual(on_device, ["context"])

    save_explicit_offload, offload_explicit = maxtext_utils.get_save_and_offload_names(
        self._cfg(
            "custom",
            tensors_on_device=["context"],
            tensors_to_offload=["moe_combine_order"],
            moe_ring_pipeline_mode="combine_per_chunk",
        )
    )
    self.assertEqual(save_explicit_offload, ["context"])
    self.assertEqual(offload_explicit, ["moe_combine_order"])

    for policy in ("full", "minimal", "save_out_proj", "save_qkv_proj", "none"):
      self.assertEqual(
          maxtext_utils.get_save_and_offload_names(self._cfg(policy, moe_ring_pipeline_mode="combine_per_chunk")),
          ([], []),
      )


if __name__ == "__main__":
  unittest.main()
