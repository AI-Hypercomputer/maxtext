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
"""multi_token_prediction_test"""

import functools
import os
from types import SimpleNamespace
import unittest
from unittest import mock
from absl import logging as absl_logging


import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import Mesh, NamedSharding
from flax import nnx
from flax.linen import partitioning as nn_partitioning

from maxtext.configs import pyconfig, types as config_types
from maxtext.layers import multi_token_prediction  # The class under test
from maxtext.layers import embeddings
from maxtext.layers import mhc
from maxtext.layers import quantizations
from maxtext.common.common_types import MODEL_MODE_AUTOREGRESSIVE, MODEL_MODE_TRAIN
from maxtext.common.common_types import Config
from maxtext.common.common_types import ShardMode
from maxtext.layers.nnx_decoders import NNXDecoderLayer
from maxtext.models import models
from maxtext.trainers.pre_train import train as pre_train
from maxtext.utils import max_logging
from maxtext.utils import max_utils
from maxtext.utils import maxtext_utils
from maxtext.utils import model_creation_utils
from maxtext.utils import sharding
from maxtext.utils.globals import MAXTEXT_CONFIGS_DIR
import yaml

from tests.utils.test_helpers import get_test_config_path


TEST_LAYER_NUM = 1


class MultiTokenPredictionLayerTest(unittest.TestCase):
  """Unit tests for the standalone MultiTokenPredictionLayer."""

  def setUp(self):
    super().setUp()
    self.cfg = pyconfig.initialize(
        [None, get_test_config_path()],
        run_name="multi_token_prediction_layer_test",
        skip_jax_distributed_system=True,
        per_device_batch_size=8,
        base_emb_dim=16,
        base_mlp_dim=32,
        base_num_query_heads=4,
        base_num_kv_heads=4,
        head_dim=8,
        max_target_length=128,
        vocab_size=128,
    )
    self.rng = jax.random.PRNGKey(42)  # Base RNG for setup
    self.rngs = nnx.Rngs(params=self.rng, dropout=self.rng)
    devices_array = maxtext_utils.create_device_mesh(self.cfg)
    self.mesh = Mesh(devices_array, self.cfg.mesh_axes)

    self.mtp_layer = multi_token_prediction.MultiTokenPredictionLayer(
        config=self.cfg,
        mesh=self.mesh,
        layer_number=TEST_LAYER_NUM,
        transformer_layer_module=NNXDecoderLayer,
        rngs=self.rngs,
    )

    # Dimensions directly from the config object
    self.batch_size = int(self.cfg.per_device_batch_size)
    self.seq_len = self.cfg.max_target_length
    self.embed_dim = self.cfg.base_emb_dim

    # Prepare Dummy Input Data
    prev_hidden_state_shape = (self.batch_size, self.seq_len, self.embed_dim)
    target_embedding_shape = (self.batch_size, self.seq_len, self.embed_dim)
    data_rng1, data_rng2, _ = jax.random.split(self.rng, 3)

    self.prev_hidden_state = jax.random.normal(data_rng1, prev_hidden_state_shape, dtype=self.cfg.dtype)
    self.target_token_embedding = jax.random.normal(data_rng2, target_embedding_shape, dtype=self.cfg.dtype)
    self.position_ids = jnp.arange(self.seq_len, dtype=jnp.int32).reshape(1, -1).repeat(self.batch_size, axis=0)
    # Simulate a simple case with no padding.
    self.decoder_segment_ids = jnp.ones((self.batch_size, self.seq_len), dtype=jnp.int32)
    max_logging.log("Setup complete.")

  def test_multi_token_prediction_layer_output(self):
    """Tests the basic forward pass and output shape of MultiTokenPredictionLayer."""

    output_hidden_state = self.mtp_layer(
        self.prev_hidden_state,
        self.target_token_embedding,
        position_ids=self.position_ids,
        decoder_segment_ids=self.decoder_segment_ids,
        deterministic=True,
        model_mode=MODEL_MODE_TRAIN,
    )
    # Assertions using unittest methods
    expected_output_shape = (self.batch_size, self.seq_len, self.embed_dim)

    # Check shape
    self.assertEqual(
        output_hidden_state.shape,
        expected_output_shape,
        f"Expected output shape {expected_output_shape}, but got {output_hidden_state.shape}",
    )
    # TODO: to check the fixed inputs in the unit test with expected values
    # Check dtype
    self.assertEqual(
        output_hidden_state.dtype,
        self.cfg.dtype,
        f"Expected output dtype {self.cfg.dtype}, but got {output_hidden_state.dtype}",
    )

    # Check for NaNs/Infs
    self.assertFalse(jnp.isnan(output_hidden_state).any(), "Output contains NaNs")
    self.assertFalse(jnp.isinf(output_hidden_state).any(), "Output contains Infs")

    max_logging.log("\nMultiTokenPredictionLayer unittest-style test passed!")
    max_logging.log(f"  Config Batch: {self.batch_size}, SeqLen: {self.seq_len}, EmbedDim: {self.embed_dim}")
    max_logging.log(f"  Output shape: {output_hidden_state.shape}")

  def test_multi_token_prediction_layer_final_norm(self):
    """Tests that final_norm is instantiated, accessible via property, and operational."""
    self.assertTrue(hasattr(self.mtp_layer, "final_norm"))
    self.assertTrue(hasattr(self.mtp_layer, f"mtp_{TEST_LAYER_NUM}_final_norm"))
    self.assertIs(self.mtp_layer.final_norm, getattr(self.mtp_layer, f"mtp_{TEST_LAYER_NUM}_final_norm"))

    norm_output = self.mtp_layer.final_norm(self.prev_hidden_state)
    self.assertEqual(norm_output.shape, self.prev_hidden_state.shape)
    self.assertEqual(norm_output.dtype, self.cfg.dtype)
    self.assertFalse(jnp.isnan(norm_output).any())


class _MockDecoderForMTP:
  """A mock decoder that simulates the behavior needed by MTPBlock."""

  def __init__(self, config: Config):
    self.config = config
    self.model_mode = MODEL_MODE_TRAIN
    self.last_normalize_y = None
    self.last_reduce_mhc = None
    self.last_hidden_state_ndim = None

  def _apply_embedding(self, _shared_embedding, input_ids, _position_ids, _deterministic, model_mode):
    """Returns a zero tensor with the correct embedding shape."""
    batch_size, seq_len = input_ids.shape
    return jnp.zeros((batch_size, seq_len, self.config.base_emb_dim), dtype=self.config.dtype)

  def apply_output_head(
      self, _shared_embedding, hidden_state, _deterministic, model_mode, normalize_y=True, reduce_mhc=True
  ):
    """Returns a zero tensor with the correct logit shape."""
    self.last_normalize_y = normalize_y
    self.last_reduce_mhc = reduce_mhc
    self.last_hidden_state_ndim = hidden_state.ndim
    if not reduce_mhc:
      # The real NNXDecoder.apply_output_head only collapses mHC streams when
      # reduce_mhc=True, so a 4D state arriving here would silently produce 4D logits
      # and break the loss. Callers that pass reduce_mhc=False must collapse first.
      assert hidden_state.ndim == 3, (
          "MTP must collapse mHC streams before calling the output head with "
          f"reduce_mhc=False; got a {hidden_state.ndim}D state {hidden_state.shape}"
      )
    batch_size, seq_len = hidden_state.shape[:2]
    return jnp.zeros((batch_size, seq_len, self.config.vocab_size), dtype=self.config.dtype)


# A lightweight wrapper model for robustly testing the MTPBlock.
class MTPBlockTestModel(nnx.Module):
  """A lightweight wrapper model for testing the MTPBlock."""

  def __init__(self, config: Config, mesh: Mesh, *, rngs: nnx.Rngs):
    """Initializes the MTP block and its dependencies for the test."""
    self.config = config
    self.mesh = mesh
    self.rngs = rngs if rngs is not None else nnx.Rngs(0)
    self._shared_embedding = embeddings.Embed(
        num_embeddings=self.config.vocab_size,
        num_features=self.config.base_emb_dim,
        config=self.config,
        mesh=self.mesh,
        rngs=self.rngs,
    )

    self.decoder = _MockDecoderForMTP(config=self.config)

    self.mtp_block = multi_token_prediction.MultiTokenPredictionBlock(
        config=self.config,
        mesh=self.mesh,
        transformer_layer_module=NNXDecoderLayer,
        decoder=self.decoder,
        rngs=self.rngs,
    )

  def __call__(
      self,
      main_hidden_state,
      input_ids,
      target_ids,
      target_mask,
      *,
      position_ids,
      decoder_segment_ids,
      model_mode,
      deterministic,
      mutable=None,
  ):
    return self.mtp_block(
        self._shared_embedding,
        main_hidden_state,
        input_ids,
        target_ids,
        target_mask,
        position_ids=position_ids,
        decoder_segment_ids=decoder_segment_ids,
        model_mode=model_mode,
        deterministic=deterministic,
    )

  def shared_embedding(self):
    """Returns the shared embedding."""
    return self._shared_embedding


class MultiTokenPredictionBlockTest(unittest.TestCase):
  """Unit tests for the MultiTokenPredictionBlock."""

  def setUp(self):
    super().setUp()
    num_devices = jax.device_count()
    self.cfg = pyconfig.initialize(
        [None, get_test_config_path()],
        run_name="mtp_block_test",
        skip_jax_distributed_system=True,
        mtp_num_layers=2,
        base_emb_dim=16,
        base_mlp_dim=32,
        base_num_query_heads=4,
        base_num_kv_heads=4,
        head_dim=8,
        max_target_length=128,
        vocab_size=128,
    )
    self.nnx_rngs = nnx.Rngs(params=0)
    self.rng = jax.random.PRNGKey(43)
    self.rngs = nnx.Rngs(params=self.rng, dropout=self.rng)
    devices_array = maxtext_utils.create_device_mesh(self.cfg)
    self.mesh = Mesh(devices_array, self.cfg.mesh_axes)
    data_rng, self.init_rng = jax.random.split(self.rng)

    self.batch_size, self.seq_len, self.embed_dim = num_devices, 8, self.cfg.base_emb_dim
    key1, key2, key3 = jax.random.split(data_rng, 3)
    self.main_hidden_state = jax.random.normal(key1, (self.batch_size, self.seq_len, self.embed_dim))
    self.input_ids = jax.random.randint(key2, (self.batch_size, self.seq_len), 0, self.cfg.vocab_size)
    self.target_ids = jax.random.randint(key3, (self.batch_size, self.seq_len), 0, self.cfg.vocab_size)
    self.target_mask = jnp.ones_like(self.target_ids)
    self.position_ids = jnp.arange(self.seq_len, dtype=jnp.int32).reshape(1, -1).repeat(self.batch_size, axis=0)
    self.decoder_segment_ids = jnp.ones((self.batch_size, self.seq_len), dtype=jnp.int32)

    self.test_model = MTPBlockTestModel(
        config=self.cfg,
        mesh=self.mesh,
        rngs=self.rngs,
    )

  def test_sow_functionality(self):
    """Verifies that the block correctly sows losses and weights."""
    _ = self.test_model(
        main_hidden_state=self.main_hidden_state,
        input_ids=self.input_ids,
        target_ids=self.target_ids,
        target_mask=self.target_mask,
        position_ids=self.position_ids,
        decoder_segment_ids=self.decoder_segment_ids,
        model_mode=MODEL_MODE_TRAIN,
        deterministic=True,
    )
    state = nnx.state(self.test_model)

    # Check for the existence of the 'losses' and 'weights' attributes.
    self.assertTrue(hasattr(state.mtp_block, "losses"))
    self.assertTrue(hasattr(state.mtp_block, "weights"))

    # Access the actual data tuple inside the .value attribute.
    losses_val = state.mtp_block.losses[...]
    weights_val = state.mtp_block.weights[...]

    self.assertEqual(len(losses_val), self.cfg.mtp_num_layers)
    self.assertEqual(len(weights_val), self.cfg.mtp_num_layers)

  def test_final_norm_in_mtp_block_forward(self):
    """Verifies that MTPBlock executes final_norm and passes normalize_y=False to apply_output_head."""
    _ = self.test_model(
        main_hidden_state=self.main_hidden_state,
        input_ids=self.input_ids,
        target_ids=self.target_ids,
        target_mask=self.target_mask,
        position_ids=self.position_ids,
        decoder_segment_ids=self.decoder_segment_ids,
        model_mode=MODEL_MODE_TRAIN,
        deterministic=True,
    )
    self.assertFalse(self.test_model.decoder.last_normalize_y)
    state = nnx.state(self.test_model)
    for k in range(1, self.cfg.mtp_num_layers + 1):
      mtp_layer_state = getattr(state.mtp_block, f"mtp_layer_{k}")
      self.assertTrue(hasattr(mtp_layer_state, f"mtp_{k}_final_norm"))
      final_norm_scale = getattr(mtp_layer_state, f"mtp_{k}_final_norm").scale.value
      self.assertEqual(final_norm_scale.shape, (self.cfg.base_emb_dim,))

  def _forward(self, model):
    return model(
        main_hidden_state=self.main_hidden_state,
        input_ids=self.input_ids,
        target_ids=self.target_ids,
        target_mask=self.target_mask,
        position_ids=self.position_ids,
        decoder_segment_ids=self.decoder_segment_ids,
        model_mode=MODEL_MODE_TRAIN,
        deterministic=True,
    )

  def _model_on_a_cp_mesh(self, **overrides):
    """A test model whose MTP block believes it sits on a 4-way CP mesh.

    Both guards read `self.mesh` and raise before anything downstream touches it,
    so a stub is enough and the test does not need four devices.
    """
    cfg = pyconfig.initialize(
        [None, get_test_config_path()],
        run_name="mtp_cp_guard_test",
        skip_jax_distributed_system=True,
        base_emb_dim=16,
        base_mlp_dim=32,
        base_num_query_heads=4,
        base_num_kv_heads=4,
        head_dim=8,
        max_target_length=128,
        vocab_size=128,
        **overrides,
    )
    model = MTPBlockTestModel(config=cfg, mesh=self.mesh, rngs=nnx.Rngs(params=self.rng, dropout=self.rng))
    model.mtp_block.mesh = SimpleNamespace(shape={cfg.context_sharding: 4})
    return model

  def test_cp_guards_fire_on_a_cp_mesh(self):
    """The CP extent lives on the mesh, so the guards have to read it from there.

    They used to read `getattr(cfg, "context_parallel_size", 1)`; no such config
    field exists, so both always saw 1 and never fired however the mesh looked.
    """
    with self.subTest("load balance"):
      # DUAL_CHUNK_SWAP order breaks MTP's shift-by-one neighbour fetch.
      model = self._model_on_a_cp_mesh(mtp_num_layers=1, context_parallel_load_balance=True)
      with self.assertRaisesRegex(ValueError, "context_parallel_load_balance"):
        self._forward(model)

    with self.subTest("multi-layer packing"):
      # load_balance off isolates this guard from the one above.
      model = self._model_on_a_cp_mesh(mtp_num_layers=2, packing=True, context_parallel_load_balance=False)
      with self.assertRaisesRegex(ValueError, "only supports mtp_num_layers=1"):
        self._forward(model)

  def test_loss_aggregation_logic(self):
    """
    Tests the full 'sow and reap' cycle, mimicking the logic from train.py
    to ensure the final loss calculation is correct.
    """
    # Run the forward pass and capture the sown variables.
    _ = self.test_model(
        main_hidden_state=self.main_hidden_state,
        input_ids=self.input_ids,
        target_ids=self.target_ids,
        target_mask=self.target_mask,
        position_ids=self.position_ids,
        decoder_segment_ids=self.decoder_segment_ids,
        model_mode=MODEL_MODE_TRAIN,
        deterministic=False,
    )
    state = nnx.state(self.test_model)

    # This section of the test now *becomes* the logic from train.py
    # -------------------------------------------------------------
    final_loss_for_gradient = 100.0  # A dummy main loss
    mtp_loss_for_logging = 0.0

    # Use the standard utility to get the data.
    mtp_losses_var = getattr(state.mtp_block, "losses", None)
    mtp_weights_var = getattr(state.mtp_block, "weights", None)

    # Perform the aggregation logic exactly as in `loss_fn`.
    if mtp_losses_var and mtp_weights_var:
      sum_of_all_mtp_losses = jnp.sum(jnp.array(mtp_losses_var[...]))
      sum_of_all_mtp_weights = jnp.sum(jnp.array(mtp_weights_var[...]))

      self.assertGreater(sum_of_all_mtp_weights, 0)

      avg_mtp_loss = sum_of_all_mtp_losses / (sum_of_all_mtp_weights + 1e-8)
      scaled_mtp_loss = avg_mtp_loss * self.cfg.mtp_loss_scaling_factor

      final_loss_for_gradient += scaled_mtp_loss
      mtp_loss_for_logging = scaled_mtp_loss
    # -------------------------------------------------------------

    # Assert that the final values are correct.
    # The final loss should have increased from its base value.
    self.assertGreater(final_loss_for_gradient, 100.0)
    # The logged MTP loss should be a valid, positive number.
    self.assertGreater(mtp_loss_for_logging, 0.0)
    self.assertFalse(jnp.isnan(mtp_loss_for_logging).any())

  def test_packed_segment_ids_are_binary_loss_weights(self):
    """Packed target segment IDs must not become numerical MTP weights."""
    packed_target_segmentation = jnp.array([[1, 1, 2, 2, 3, 3, 0, 0]], dtype=jnp.int32)
    packed_target_segmentation = jnp.repeat(packed_target_segmentation, self.batch_size, axis=0)

    _ = self.test_model(
        main_hidden_state=self.main_hidden_state,
        input_ids=self.input_ids,
        target_ids=self.target_ids,
        target_mask=packed_target_segmentation,
        position_ids=self.position_ids,
        decoder_segment_ids=self.decoder_segment_ids,
        model_mode=MODEL_MODE_TRAIN,
        deterministic=True,
    )
    weights = nnx.state(self.test_model).mtp_block.weights[...]

    # Each MTP layer shifts once more to the left. Starting from six valid
    # targets, the two layers therefore have five and four valid positions per
    # example, regardless of whether their packed segment IDs are 1, 2, or 3.
    expected_weights = jnp.array([5, 4], dtype=jnp.float32) * self.batch_size
    np.testing.assert_array_equal(weights, expected_weights)

  def test_multilayer_packed_short_segments_zero_later_layers(self):
    """Packed length-2 documents have 0 valid targets at MTP depth k=2."""
    packed_seg = jnp.repeat(jnp.array([[1, 1, 2, 2, 3, 3, 0, 0]], dtype=jnp.int32), self.batch_size, axis=0)
    packed_pos = jnp.repeat(jnp.array([[0, 1, 0, 1, 0, 1, 0, 0]], dtype=jnp.int32), self.batch_size, axis=0)

    _ = self.test_model(
        main_hidden_state=self.main_hidden_state,
        input_ids=self.input_ids,
        target_ids=self.target_ids,
        target_mask=packed_seg,
        position_ids=packed_pos,
        decoder_segment_ids=packed_seg,
        model_mode=MODEL_MODE_TRAIN,
        deterministic=True,
    )
    state = nnx.state(self.test_model).mtp_block
    expected_weights = jnp.array([3.0, 0.0], dtype=jnp.float32) * self.batch_size
    np.testing.assert_array_equal(state.weights[...], expected_weights)
    self.assertEqual(float(state.losses[...][1]), 0.0)

  def test_multilayer_packed_segments_isolate_documents(self):
    """Multi-layer packed MTP must not leak tokens, masks, or gradients across documents."""
    cfg = pyconfig.initialize(
        [None, get_test_config_path()],
        run_name="mtp_multilayer_packed_isolation_test",
        skip_jax_distributed_system=True,
        packing=True,
        mtp_num_layers=3,
        mtp_eval_target_module=2,
        base_emb_dim=16,
        base_mlp_dim=32,
        base_num_query_heads=4,
        base_num_kv_heads=4,
        head_dim=8,
        max_target_length=8,
        vocab_size=64,
        attention="dot_product",
        enable_dropout=False,
        dtype="float32",
    )
    mesh = Mesh(maxtext_utils.create_device_mesh(cfg), cfg.mesh_axes)
    rngs = nnx.Rngs(params=0, dropout=0)
    shared_emb = embeddings.Embed(
        num_embeddings=cfg.vocab_size,
        num_features=cfg.base_emb_dim,
        config=cfg,
        mesh=mesh,
        rngs=rngs,
    )

    class _SpyDecoder:
      """Mock decoder that records rolled input_ids and runs real embeddings."""

      def __init__(self, config):
        self.config = config
        self.model_mode = MODEL_MODE_TRAIN
        self.seen_input_ids = []

      def _apply_embedding(self, shared_embedding, input_ids, _position_ids, _deterministic, model_mode):
        del model_mode
        self.seen_input_ids.append(np.asarray(input_ids))
        return shared_embedding(input_ids)

      def apply_output_head(
          self, shared_embedding, hidden_state, _deterministic, model_mode, normalize_y=True, reduce_mhc=True
      ):
        del model_mode, normalize_y, reduce_mhc
        return shared_embedding.attend(hidden_state)

    decoder = _SpyDecoder(cfg)
    block = multi_token_prediction.MultiTokenPredictionBlock(
        config=cfg,
        mesh=mesh,
        transformer_layer_module=NNXDecoderLayer,
        decoder=decoder,
        rngs=rngs,
    )

    input_ids = jnp.array([[10, 11, 12, 20, 21, 22, 0, 0]], dtype=jnp.int32)
    target_ids = jnp.array([[11, 12, 13, 21, 22, 23, 0, 0]], dtype=jnp.int32)
    seg_ids = jnp.array([[1, 1, 1, 2, 2, 2, 0, 0]], dtype=jnp.int32)
    pos_ids = jnp.array([[0, 1, 2, 0, 1, 2, 0, 0]], dtype=jnp.int32)
    main_h = jax.random.normal(jax.random.PRNGKey(0), (1, 8, cfg.base_emb_dim), dtype=jnp.float32)

    with jax.set_mesh(mesh):
      block(
          shared_emb,
          main_h,
          input_ids,
          target_ids,
          seg_ids,
          position_ids=pos_ids,
          decoder_segment_ids=seg_ids,
          model_mode=MODEL_MODE_TRAIN,
          deterministic=True,
      )
    state = nnx.state(block)
    np.testing.assert_array_equal(state.weights[...], jnp.array([4.0, 2.0, 0.0], dtype=jnp.float32))
    np.testing.assert_array_equal(decoder.seen_input_ids[1], np.array([[12, 0, 0, 22, 0, 0, 0, 0]], dtype=np.int32))
    np.testing.assert_array_equal(decoder.seen_input_ids[2], np.zeros((1, 8), dtype=np.int32))
    np.testing.assert_array_equal(
        np.asarray(state.mtp_mask[...])[0],
        np.array([[True, False, False, True, False, False, False, False]]),
    )

    # Perturbing only Doc 2 targets must not change gradients wrt Doc 1 hidden states.
    target_ids_perturbed = target_ids.at[:, 3:6].set(jnp.array([[51, 52, 53]], dtype=jnp.int32))
    gdef, params = nnx.split(block)

    def _loss_fn(h, tgts):
      b_copy = nnx.merge(gdef, params)
      b_copy(
          shared_emb,
          h,
          input_ids,
          tgts,
          seg_ids,
          position_ids=pos_ids,
          decoder_segment_ids=seg_ids,
          model_mode=MODEL_MODE_TRAIN,
          deterministic=True,
      )
      return jnp.sum(b_copy.losses[...])

    with jax.set_mesh(mesh):
      grad_orig = jax.grad(_loss_fn, argnums=0)(main_h, target_ids)
      grad_pert = jax.grad(_loss_fn, argnums=0)(main_h, target_ids_perturbed)
    np.testing.assert_allclose(np.asarray(grad_orig[:, :3, :]), np.asarray(grad_pert[:, :3, :]), atol=1e-6)


class TestRollAndMask(unittest.TestCase):
  """Test class for utility functions supporting Roll and Mask."""

  def test_mtp_roll_and_mask_shapes(self):
    """
    Validates that roll_and_mask works correctly on the specific tensor shapes
    that will be passed during training. The primary use case involves tensors
    with a [batch, sequence_length] shape.
    """
    batch_size = 4
    seq_len = 8
    # Create a dummy input tensor that mimics `input_ids` or `target_ids`.
    # The values are sequential for easy validation.
    # Shape: [4, 8]
    input_tensor = jnp.arange(batch_size * seq_len, dtype=jnp.int32).reshape((batch_size, seq_len))

    # print(input_tensor)

    # --- Test Case 1: Default left shift by 1 ---
    # This is the most common operation inside the MTP loop.
    rolled_by_1 = multi_token_prediction.roll_and_mask(input_tensor, shift=-1)

    # Manually construct the expected output using jnp
    expected_1 = jnp.array(
        [
            [1, 2, 3, 4, 5, 6, 7, 0],  # First row rolled left, last element masked
            [9, 10, 11, 12, 13, 14, 15, 0],  # Second row rolled left
            [17, 18, 19, 20, 21, 22, 23, 0],
            [25, 26, 27, 28, 29, 30, 31, 0],
        ],
        dtype=jnp.int32,
    )

    self.assertEqual(
        rolled_by_1.shape,
        (batch_size, seq_len),
        "Shape should be preserved after rolling.",
    )
    self.assertTrue(
        jnp.array_equal(rolled_by_1, expected_1),
        "Array content is incorrect after shift by -1.",
    )

    # --- Test Case 2: Larger left shift by 3 ---
    # This simulates a later step in a hypothetical MTP loop.
    rolled_by_3 = multi_token_prediction.roll_and_mask(input_tensor, shift=-3)

    # Manually construct the expected output using jnp
    expected_3 = jnp.array(
        [
            [3, 4, 5, 6, 7, 0, 0, 0],  # First row rolled left by 3, last 3 masked
            [11, 12, 13, 14, 15, 0, 0, 0],
            [19, 20, 21, 22, 23, 0, 0, 0],
            [27, 28, 29, 30, 31, 0, 0, 0],
        ],
        dtype=jnp.int32,
    )
    self.assertEqual(
        rolled_by_3.shape,
        (batch_size, seq_len),
        "Shape should be preserved after rolling.",
    )
    self.assertTrue(
        jnp.array_equal(rolled_by_3, expected_3),
        "Array content is incorrect after shift by -3.",
    )

    # --- Test Case 3: Shift of 0 (edge case) ---
    # This should result in no change to the tensor.
    rolled_by_0 = multi_token_prediction.roll_and_mask(input_tensor, shift=0)
    self.assertTrue(jnp.array_equal(rolled_by_0, input_tensor), "A shift of 0 should be a no-op.")


class _MTPLossFnTestModel(nnx.Module):
  """Tiny NNX model exposing the interface loss_fn's NNX branch drives.

  Wraps the real MultiTokenPredictionBlock so the production loss_fn pop
  sequence and calculate_mtp_loss run against real mtp_losses variables. The
  decoder body and output head are mocked; only the MTP sow and pop path
  matters for the regression under test.
  """

  def __init__(self, config: Config, mesh: Mesh, *, rngs: nnx.Rngs):
    self.config = config
    self.mesh = mesh
    self.rngs = rngs
    self._shared_embedding = embeddings.Embed(
        num_embeddings=config.vocab_size,
        num_features=config.base_emb_dim,
        config=config,
        mesh=mesh,
        rngs=rngs,
    )

    self.decoder = _MockDecoderForMTP(config)
    self.mtp_block = multi_token_prediction.MultiTokenPredictionBlock(
        config=config,
        mesh=mesh,
        transformer_layer_module=NNXDecoderLayer,
        decoder=self.decoder,
        rngs=rngs,
    )

  def __call__(
      self,
      decoder_input_tokens,
      decoder_positions,
      decoder_segment_ids=None,
      encoder_images=None,
      encoder_image_masks=None,
      enable_dropout=False,
      decoder_target_tokens=None,
      decoder_target_mask=None,
  ):
    del encoder_images, encoder_image_masks, enable_dropout
    main_hidden_state = self._shared_embedding(decoder_input_tokens)
    self.mtp_block(
        self._shared_embedding,
        main_hidden_state,
        decoder_input_tokens,
        decoder_target_tokens,
        decoder_target_mask,
        position_ids=decoder_positions,
        decoder_segment_ids=decoder_segment_ids,
        model_mode=MODEL_MODE_TRAIN,
        deterministic=True,
    )
    return jnp.zeros(
        (decoder_input_tokens.shape[0], decoder_input_tokens.shape[1], self.config.vocab_size),
        dtype=self.config.dtype,
    )


class MTPLossFnZeroRegressionTest(unittest.TestCase):
  """Regression test: the NNX loss_fn must not silently zero the MTP loss.

  mtp_losses and mtp_acceptance subclass nnx.Intermediate, and nnx type filters
  match subclasses. If the generic nnx.pop(model, nnx.Intermediate) in loss_fn
  runs before the mtp-specific pops it consumes them, and calculate_mtp_loss
  falls back to its 0.0 default. This drives the real production loss_fn on a
  tiny NNX model that wraps the real MultiTokenPredictionBlock and asserts the
  reported MTP loss is non-zero.
  """

  def setUp(self):
    super().setUp()
    num_devices = jax.device_count()
    self.cfg = pyconfig.initialize(
        [None, get_test_config_path()],
        run_name="mtp_lossfn_zero_regression_test",
        skip_jax_distributed_system=True,
        mtp_num_layers=2,
        attention="dot_product",
        enable_dropout=False,
        base_emb_dim=16,
        base_mlp_dim=32,
        base_num_query_heads=4,
        base_num_kv_heads=4,
        head_dim=8,
        max_target_length=8,
        per_device_batch_size=1,
        vocab_size=128,
    )
    self.rng = jax.random.PRNGKey(43)
    self.rngs = nnx.Rngs(params=self.rng, dropout=self.rng)
    devices_array = maxtext_utils.create_device_mesh(self.cfg)
    self.mesh = Mesh(devices_array, self.cfg.mesh_axes)

    self.batch_size, self.seq_len = num_devices, 8
    key = jax.random.PRNGKey(7)
    self.data = {
        "inputs": jax.random.randint(key, (self.batch_size, self.seq_len), 0, self.cfg.vocab_size),
        "inputs_position": jnp.arange(self.seq_len, dtype=jnp.int32).reshape(1, -1).repeat(self.batch_size, axis=0),
        "inputs_segmentation": jnp.ones((self.batch_size, self.seq_len), dtype=jnp.int32),
        "targets": jax.random.randint(key, (self.batch_size, self.seq_len), 0, self.cfg.vocab_size),
        "targets_segmentation": jnp.ones((self.batch_size, self.seq_len), dtype=jnp.int32),
    }
    self.model = _MTPLossFnTestModel(config=self.cfg, mesh=self.mesh, rngs=self.rngs)

  def test_mtp_loss_is_nonzero_through_real_loss_fn(self):
    """Assert the real NNX loss_fn reports a positive MTP loss (not silently zeroed)."""
    _, aux = pre_train.loss_fn(self.model, self.cfg, self.data, None, None, is_train=True)
    self.assertGreater(float(aux["mtp_loss"]), 0.0)


class _TransformerWithMTP(nnx.Module):
  """Smallest NNX model that reads decoder targets through a real MTP block.

  The call signature matches what quantizations.maybe_quantize_model passes into
  qwix.quantize_model. decoder_target_tokens and decoder_target_mask default to
  None, mirroring the pure-NNX forward where nothing supplies them unless
  maybe_quantize_model does.
  """

  def __init__(self, config: Config, mesh: Mesh, *, rngs: nnx.Rngs):
    self.config = config
    self.mesh = mesh
    self._shared_embedding = embeddings.Embed(
        num_embeddings=config.vocab_size,
        num_features=config.base_emb_dim,
        config=config,
        mesh=mesh,
        rngs=rngs,
    )
    self.decoder = _MockDecoderForMTP(config)
    self.mtp_block = multi_token_prediction.MultiTokenPredictionBlock(
        config=config,
        mesh=mesh,
        transformer_layer_module=NNXDecoderLayer,
        decoder=self.decoder,
        rngs=rngs,
    )

  def __call__(
      self,
      decoder_input_tokens,
      decoder_positions,
      decoder_segment_ids=None,
      enable_dropout=False,
      decoder_target_tokens=None,
      decoder_target_mask=None,
  ):
    del enable_dropout
    main_hidden_state = self._shared_embedding(decoder_input_tokens)
    self.mtp_block(
        self._shared_embedding,
        main_hidden_state,
        decoder_input_tokens,
        decoder_target_tokens,
        decoder_target_mask,
        position_ids=decoder_positions,
        decoder_segment_ids=decoder_segment_ids,
        model_mode=MODEL_MODE_TRAIN,
        deterministic=True,
    )
    return self.decoder.apply_output_head(self._shared_embedding, main_hidden_state, True, MODEL_MODE_TRAIN)


class MaybeQuantizeModelMTPTest(unittest.TestCase):
  """Qwix must forward dummy decoder targets so the MTP block's roll does not see None."""

  def _build(self, mtp_num_layers):
    """Builds a tiny pure-NNX model with eager-init qwix quantization configured."""
    cfg = pyconfig.initialize(
        [None, get_test_config_path()],
        run_name="maybe_quantize_model_mtp_test",
        skip_jax_distributed_system=True,
        per_device_batch_size=1,
        mtp_num_layers=mtp_num_layers,
        base_emb_dim=16,
        base_mlp_dim=32,
        base_num_query_heads=4,
        base_num_kv_heads=4,
        head_dim=8,
        max_target_length=16,
        vocab_size=32,
        use_qwix_quantization=True,
        quantization="fp8_full",
        enable_dropout=False,
    )
    mesh = Mesh(maxtext_utils.create_device_mesh(cfg), cfg.mesh_axes)
    model = _TransformerWithMTP(cfg, mesh, rngs=nnx.Rngs(params=0, dropout=0, aqt=0))
    return cfg, mesh, model

  def test_quantize_with_mtp_supplies_decoder_targets(self):
    """With MTP enabled, quantizing the model runs the qwix forward pass without error.

    Before the fix, maybe_quantize_model called qwix.quantize_model without the
    decoder targets, so the MTP block rolled a None target and jnp.roll raised a
    TypeError during tracing.
    """
    cfg, mesh, model = self._build(mtp_num_layers=1)
    with (
        mesh,
        mock.patch.object(_TransformerWithMTP, "__call__", autospec=True, wraps=_TransformerWithMTP.__call__) as spy,
    ):
      quantized = quantizations.maybe_quantize_model(model, cfg)
    self.assertIsNotNone(quantized)
    self.assertEqual(spy.call_count, 1)
    self.assertIsNotNone(spy.call_args.kwargs.get("decoder_target_tokens"))
    self.assertIsNotNone(spy.call_args.kwargs.get("decoder_target_mask"))

  def test_quantize_without_mtp_still_works(self):
    """The mtp_num_layers=0 path (no dummy targets needed) must remain unaffected."""
    cfg, mesh, model = self._build(mtp_num_layers=0)
    with (
        mesh,
        mock.patch.object(_TransformerWithMTP, "__call__", autospec=True, wraps=_TransformerWithMTP.__call__) as spy,
    ):
      quantized = quantizations.maybe_quantize_model(model, cfg)
    self.assertIsNotNone(quantized)
    self.assertEqual(spy.call_count, 1)
    self.assertNotIn("decoder_target_tokens", spy.call_args.kwargs)


class MTPNormMainHiddenStateTest(unittest.TestCase):
  """`mtp_norm_main_hidden_state` feeds the `decoder_norm` output to MTP without changing the logits."""

  def setUp(self):
    super().setUp()
    self.batch_size, self.seq_len = jax.device_count(), 8
    key = jax.random.PRNGKey(7)
    self.data = {
        "inputs": jax.random.randint(key, (self.batch_size, self.seq_len), 0, 128),
        "inputs_position": jnp.arange(self.seq_len, dtype=jnp.int32).reshape(1, -1).repeat(self.batch_size, axis=0),
        "inputs_segmentation": jnp.ones((self.batch_size, self.seq_len), dtype=jnp.int32),
        "targets": jax.random.randint(jax.random.PRNGKey(8), (self.batch_size, self.seq_len), 0, 128),
        "targets_segmentation": jnp.ones((self.batch_size, self.seq_len), dtype=jnp.int32),
    }

  def _build(self, mtp_norm_main_hidden_state):
    """A tiny real `models.Transformer` with one MTP layer and a non-trivial `decoder_norm.scale`."""
    cfg = pyconfig.initialize(
        [None, get_test_config_path()],
        run_name="mtp_norm_main_hidden_state_test",
        skip_jax_distributed_system=True,
        mtp_num_layers=1,
        mtp_norm_main_hidden_state=mtp_norm_main_hidden_state,
        attention="dot_product",
        enable_dropout=False,
        base_num_decoder_layers=1,
        base_emb_dim=16,
        base_mlp_dim=32,
        base_num_query_heads=4,
        base_num_kv_heads=4,
        head_dim=8,
        max_target_length=8,
        per_device_batch_size=1,
        vocab_size=128,
    )
    mesh = Mesh(maxtext_utils.create_device_mesh(cfg), cfg.mesh_axes)
    model = models.Transformer(cfg, mesh, quant=None, rngs=nnx.Rngs(params=0, dropout=0))
    # RMSNorm initializes `scale` to ones, which `hnorm` would make invisible; use a
    # per-channel scale so the normalized and un-normalized MTP inputs actually differ.
    model.decoder.decoder_norm.scale[...] = jnp.linspace(0.5, 1.5, cfg.emb_dim, dtype=jnp.float32)
    return cfg, mesh, model

  def _logits_and_mtp_loss(self, cfg, mesh, model):
    """Runs the forward pass and `pre_train.loss_fn`, returning `(logits, mtp_loss)`."""
    with jax.set_mesh(mesh):
      logits = model(
          decoder_input_tokens=self.data["inputs"],
          decoder_positions=self.data["inputs_position"],
          decoder_segment_ids=self.data["inputs_segmentation"],
          enable_dropout=False,
          decoder_target_tokens=self.data["targets"],
          decoder_target_mask=self.data["targets_segmentation"],
      )
      _, aux = pre_train.loss_fn(model, cfg, self.data, None, None, is_train=True)
    return logits, float(aux["mtp_loss"])

  def _decoder_norm_scale_grad_of_mtp_loss(self, cfg, mesh, model):
    """Returns `d(mtp_loss) / d(decoder.decoder_norm.scale)` as a NumPy array."""
    graphdef, params, rest = nnx.split(model, nnx.Param, ...)

    def mtp_loss(p):
      _, aux = pre_train.loss_fn(nnx.merge(graphdef, p, rest), cfg, self.data, None, None, is_train=True)
      return aux["mtp_loss"]

    with jax.set_mesh(mesh):
      grads = jax.grad(mtp_loss)(params)
    return np.asarray(grads["decoder"]["decoder_norm"]["scale"][...])

  def test_logits_unchanged_and_mtp_sees_normalized_state(self):
    cfg_off, mesh_off, model_off = self._build(mtp_norm_main_hidden_state=False)
    cfg_on, mesh_on, model_on = self._build(mtp_norm_main_hidden_state=True)
    logits_off, mtp_loss_off = self._logits_and_mtp_loss(cfg_off, mesh_off, model_off)
    logits_on, mtp_loss_on = self._logits_and_mtp_loss(cfg_on, mesh_on, model_on)

    # `decoder_norm` is applied exactly once on the LM-head path either way.
    np.testing.assert_allclose(np.asarray(logits_on), np.asarray(logits_off), rtol=1e-5, atol=1e-5)
    # The MTP block received a different (normalized, per-channel scaled) hidden state.
    self.assertNotAlmostEqual(mtp_loss_on, mtp_loss_off, places=5)

  def test_decoder_norm_scale_gets_mtp_gradient_only_when_enabled(self):
    cfg_off, mesh_off, model_off = self._build(mtp_norm_main_hidden_state=False)
    cfg_on, mesh_on, model_on = self._build(mtp_norm_main_hidden_state=True)
    grad_off = self._decoder_norm_scale_grad_of_mtp_loss(cfg_off, mesh_off, model_off)
    grad_on = self._decoder_norm_scale_grad_of_mtp_loss(cfg_on, mesh_on, model_on)
    np.testing.assert_array_equal(grad_off, np.zeros_like(grad_off))
    self.assertGreater(np.abs(grad_on).max(), 0.0)


class MTPQwixInterceptionTest(unittest.TestCase):

  def _assert_mtp_interception(self, quantize_mtp: bool, expected_rule: str):
    """Verifies Qwix interception behavior for MTP layers."""
    cfg = pyconfig.initialize(
        [
            "",
            get_test_config_path(),
            "model_name=deepseek3-671b",
            "quantization=fp8_full",
            "use_qwix_quantization=true",
            "per_device_batch_size=1",
            "max_target_length=16",
            "mtp_num_layers=1",
            f"quantize_mtp={quantize_mtp}",
        ],
        run_name="deepseek3_mtp_quantize_test",
        skip_jax_distributed_system=True,
    )
    with self.assertLogs(absl_logging.get_absl_logger(), level="DEBUG") as cm:
      # Create abstract model using nnx.eval_shape (0 FLOPs, 0 device allocation)
      _, _ = model_creation_utils.create_nnx_abstract_model(cfg)
    mtp_logs = [log for log in cm.output if "module='mtp_block" in log and "op=dot_general" in log]
    self.assertTrue(mtp_logs, "Expected MTP dot_general operations to be traced by Qwix")
    for log in mtp_logs:
      self.assertIn(expected_rule, log)

  def test_deepseek3_quantize_mtp_true_intercepts_mtp_ops(self):
    """DeepSeek3 with quantize_mtp=True must intercept mtp_block dot_general operations."""
    self._assert_mtp_interception(quantize_mtp=True, expected_rule="rule=0")

  def test_deepseek3_quantize_mtp_false_skips_mtp_ops(self):
    """DeepSeek3 with quantize_mtp=False must leave mtp_block dot_general unquantized (rule=None)."""
    self._assert_mtp_interception(quantize_mtp=False, expected_rule="rule=None")


try:
  from maxtext.input_pipeline.synthetic_data_processing import _make_packed_segment_ids as _fn_make_packed_segs
except ImportError:
  _fn_make_packed_segs = None


class TestRollAndMaskBySegment(unittest.TestCase):
  """Unit tests for roll_and_mask_by_segment."""

  def setUp(self):
    super().setUp()
    self.seq_len = 8

  def _make_data(self, values, dtype=jnp.int32):
    return jnp.array(values, dtype=dtype).reshape((1, -1))

  def test_no_segment_ids_falls_back_to_roll_and_mask(self):
    """When segment_ids is None, behaves exactly like roll_and_mask."""
    x = self._make_data([10, 20, 30, 40, 50, 60, 70, 80])
    result = multi_token_prediction.roll_and_mask_by_segment(x, segment_ids=None)
    expected = multi_token_prediction.roll_and_mask(x, shift=-1)
    self.assertTrue(jnp.array_equal(result, expected))

  def test_single_segment_no_boundaries(self):
    """With a single segment, only the last position is masked (same as no-packing)."""
    x = self._make_data([10, 20, 30, 40, 50, 60, 70, 80])
    seg = self._make_data([1, 1, 1, 1, 1, 1, 1, 1])
    result = multi_token_prediction.roll_and_mask_by_segment(x, segment_ids=seg)
    expected = self._make_data([20, 30, 40, 50, 60, 70, 80, 0])
    self.assertTrue(jnp.array_equal(result, expected), f"Got {result}")

  def test_two_segments_masks_boundary(self):
    """Cross-segment boundary positions are zeroed out."""
    # Doc A: positions 0-3, Doc B: positions 4-7
    x = self._make_data([10, 20, 30, 40, 50, 60, 70, 80])
    seg = self._make_data([1, 1, 1, 1, 2, 2, 2, 2])
    result = multi_token_prediction.roll_and_mask_by_segment(x, segment_ids=seg)
    # Position 3 (end of doc A) should be 0 because next token is cross-doc.
    # Position 7 (end of doc B) should be 0 because it's the last position.
    expected = self._make_data([20, 30, 40, 0, 60, 70, 80, 0])
    self.assertTrue(jnp.array_equal(result, expected), f"Got {result}")

  def test_padding_segment_masked(self):
    """Positions with segment_id == 0 (padding) are masked."""
    x = self._make_data([10, 20, 30, 40, 0, 0, 0, 0])
    seg = self._make_data([1, 1, 1, 1, 0, 0, 0, 0])
    result = multi_token_prediction.roll_and_mask_by_segment(x, segment_ids=seg)
    # Position 3 (end of doc) → 0; positions 4-6 (padding) → 0
    expected = self._make_data([20, 30, 40, 0, 0, 0, 0, 0])
    self.assertTrue(jnp.array_equal(result, expected), f"Got {result}")

  def test_three_segments_boundaries(self):
    """Three segments: boundaries at doc ends are all masked."""
    x = self._make_data([10, 20, 30, 40, 50, 60, 70, 80])
    seg = self._make_data([1, 1, 2, 2, 2, 3, 3, 3])
    result = multi_token_prediction.roll_and_mask_by_segment(x, segment_ids=seg)
    # Boundaries at positions 1 (end of seg 1), 4 (end of seg 2), 7 (end of seg 3)
    expected = self._make_data([20, 0, 40, 50, 0, 70, 80, 0])
    self.assertTrue(jnp.array_equal(result, expected), f"Got {result}")

  def test_2d_tensor_shape_preserved(self):
    """Shape is preserved after segment-aware roll."""
    batch, seq = 3, 16
    x = jnp.arange(batch * seq).reshape((batch, seq))
    seg = jnp.ones((batch, seq), dtype=jnp.int32)
    seg = seg.at[:, 8:].set(2)  # split each row into two segments
    result = multi_token_prediction.roll_and_mask_by_segment(x, segment_ids=seg)
    self.assertEqual(result.shape, (batch, seq))

  def test_3d_tensor_shape_preserved(self):
    """3D tensors (e.g., embeddings) are handled correctly."""
    batch, seq, feat = 2, 10, 4
    x = jnp.arange(batch * seq * feat, dtype=jnp.float32).reshape((batch, seq, feat))
    seg = jnp.ones((batch, seq), dtype=jnp.int32)
    seg = seg.at[:, 5:].set(2)
    result = multi_token_prediction.roll_and_mask_by_segment(x, segment_ids=seg)
    self.assertEqual(result.shape, (batch, seq, feat))
    # Boundary positions should be all-zero.
    self.assertTrue(jnp.all(result[:, 4, :] == 0), "Cross-segment boundary should be zero")
    self.assertTrue(jnp.all(result[:, 9, :] == 0), "Last position should be zero")
    # Non-boundary positions should be non-zero (shifted).
    self.assertTrue(jnp.all(result[:, 0, :] != 0), "First position should not be masked")

  def test_shift_not_minus_one_raises(self):
    """Only shift=-1 is supported."""
    x = self._make_data([10, 20, 30, 40])
    seg = self._make_data([1, 1, 1, 1])
    with self.assertRaises(AssertionError):
      multi_token_prediction.roll_and_mask_by_segment(x, segment_ids=seg, shift=-2)

  def test_segment_ids_greater_than_one(self):
    """Segment IDs 2, 3, ... should NOT be used as loss weights.

    Under packing, targets_segmentation carries document IDs (1, 2, ...).
    roll_and_mask_by_segment uses these for boundary detection only; the
    output values still carry the original segment ID.  The caller
    (MultiTokenPredictionBlock.__call__) must normalize to 0/1 before the
    rolling loop.
    """
    x = self._make_data([99, 99, 99, 99, 99, 99, 99, 99])
    seg = self._make_data([1, 1, 3, 3, 3, 7, 7, 0])
    result = multi_token_prediction.roll_and_mask_by_segment(x, segment_ids=seg)
    # Boundary positions (1→3, 4→7) and tail are zeroed.
    # Non-boundary positions carry original segment ID: 3, 3, 7.
    self.assertEqual(result[0, 0].item(), 99)
    self.assertEqual(result[0, 1].item(), 0, "cross-segment boundary should be 0")
    self.assertEqual(result[0, 2].item(), 99)
    self.assertNotEqual(result[0, 2].item(), 1, "segment ID 3 must NOT be used as mask weight")
    self.assertEqual(result[0, 4].item(), 0, "cross-segment boundary should be 0")
    self.assertEqual(result[0, 7].item(), 0, "tail should be 0")

  def test_iterative_multilayer_segment_roll(self):
    """Rolling segment_ids with roll_and_mask_by_segment prevents cross-doc leakage for k >= 2."""
    x = self._make_data([10, 11, 12, 20, 21, 22, 0, 0])
    seg = self._make_data([1, 1, 1, 2, 2, 2, 0, 0])

    x1 = multi_token_prediction.roll_and_mask_by_segment(x, seg)
    seg1 = multi_token_prediction.roll_and_mask_by_segment(seg, seg)
    self.assertTrue(jnp.array_equal(x1, self._make_data([11, 12, 0, 21, 22, 0, 0, 0])))
    self.assertTrue(jnp.array_equal(seg1, self._make_data([1, 1, 0, 2, 2, 0, 0, 0])))

    x2 = multi_token_prediction.roll_and_mask_by_segment(x1, seg1)
    seg2 = multi_token_prediction.roll_and_mask_by_segment(seg1, seg1)
    self.assertTrue(jnp.array_equal(x2, self._make_data([12, 0, 0, 22, 0, 0, 0, 0])))
    self.assertTrue(jnp.array_equal(seg2, self._make_data([1, 0, 0, 2, 0, 0, 0, 0])))

    x3 = multi_token_prediction.roll_and_mask_by_segment(x2, seg2)
    self.assertTrue(jnp.array_equal(x3, self._make_data([0, 0, 0, 0, 0, 0, 0, 0])))


class TestMakePackedSegmentIds(unittest.TestCase):
  """Unit tests for _make_packed_segment_ids in synthetic_data_processing."""

  def _make_ids(self, batch_size, seq_len, max_segs):
    return _fn_make_packed_segs(batch_size, seq_len, max_segs)

  def test_single_segment_returns_all_ones(self):
    """max_segments_per_seq=1 → all-ones."""
    result = self._make_ids(batch_size=3, seq_len=16, max_segs=1)
    self.assertEqual(result.shape, (3, 16))
    self.assertTrue(jnp.array_equal(result, jnp.ones((3, 16), dtype=jnp.int32)))

  def test_max_segments_lt_2_returns_all_ones(self):
    """max_segments_per_seq < 2 → all-ones."""
    result = self._make_ids(batch_size=2, seq_len=8, max_segs=0)
    self.assertTrue(jnp.array_equal(result, jnp.ones((2, 8), dtype=jnp.int32)))

  def test_multi_segment_boundaries(self):
    """Multiple segments: varying segment IDs per row, all >= 1."""
    result = self._make_ids(batch_size=4, seq_len=64, max_segs=5)
    self.assertEqual(result.shape, (4, 64))
    self.assertTrue(jnp.all(result >= 1))
    for b in range(4):
      unique = jnp.unique(result[b])
      self.assertGreaterEqual(len(unique), 2, f"Row {b} has only {len(unique)} segment(s)")

  def test_no_zero_in_non_padding_region(self):
    """No position should have segment_id == 0 (0 is reserved for padding)."""
    result = self._make_ids(batch_size=8, seq_len=32, max_segs=4)
    self.assertEqual(jnp.count_nonzero(result == 0), 0)

  def test_segment_ids_are_contiguous_integers_per_row(self):
    """Each row's segment IDs should be sequentially increasing (no gaps)."""
    result = self._make_ids(batch_size=4, seq_len=48, max_segs=4)
    for b in range(4):
      unique = jnp.unique(result[b])
      expected = jnp.arange(1, len(unique) + 1)
      self.assertTrue(jnp.array_equal(unique, expected), f"Row {b}: expected {expected}, got {unique}")

  def test_deterministic(self):
    """Same seed produces same output (PRNGKey(42) is hardcoded)."""
    r1 = self._make_ids(batch_size=2, seq_len=32, max_segs=4)
    r2 = self._make_ids(batch_size=2, seq_len=32, max_segs=4)
    self.assertTrue(jnp.array_equal(r1, r2))

  def test_seq_len_lt_2_returns_all_ones(self):
    """seq_len < 2 is too short for packing → all-ones."""
    result = self._make_ids(batch_size=3, seq_len=1, max_segs=5)
    self.assertTrue(jnp.array_equal(result, jnp.ones((3, 1), dtype=jnp.int32)))


class TestShiftLeftOneCpAware(unittest.TestCase):
  """CP-aware unit tests for _shift_left_one_cp_aware."""

  @staticmethod
  def _cp_mesh(cp_size=2):
    devices = jax.devices()
    n_devices = (len(devices) // cp_size) * cp_size
    return jax.sharding.Mesh(np.array(devices[:n_devices]).reshape(cp_size, -1), ("context", "x"))

  def setUp(self):
    super().setUp()
    if len(jax.devices()) < 2:
      self.skipTest("need >=2 devices for CP test")

  def _run_cp_shift(self, x):
    """Run roll_and_mask inside a CP shard_map and all-gather the result.

    Exercises _shift_left_one_cp_aware under CP via the public API:
    roll_and_mask(shift=-1) delegates to the CP-aware shift which uses
    ppermute to fetch the first token from the next CP rank.
    """
    mesh = self._cp_mesh()
    pspec = tuple((None if i != 1 else "context") for i in range(x.ndim))
    pspec = jax.sharding.PartitionSpec(*pspec)
    xs = jax.lax.with_sharding_constraint(x, jax.sharding.NamedSharding(mesh, pspec))

    @functools.partial(jax.shard_map, mesh=mesh, in_specs=pspec, out_specs=pspec, check_vma=False)
    def _shift(x_local):
      return multi_token_prediction.roll_and_mask(x_local, shift=-1)

    result = _shift(xs)
    return jax.device_get(
        jax.lax.with_sharding_constraint(result, jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec()))
    )

  def test_cp_shift_matches_local_reference(self):
    """Under CP, the all-gathered result should match local roll_and_mask."""
    T = 16
    x = jnp.arange(T, dtype=jnp.int32).reshape((1, T))
    expected = multi_token_prediction.roll_and_mask(x, shift=-1)
    result = self._run_cp_shift(x)
    self.assertTrue(jnp.array_equal(result, expected), f"Expected {expected}, got {result}")

  def test_cp_shift_2d_batch(self):
    """2D input [B, T] works under CP."""
    B, T = 4, 16
    x = jnp.arange(B * T, dtype=jnp.int32).reshape((B, T))
    expected = multi_token_prediction.roll_and_mask(x, shift=-1)
    result = self._run_cp_shift(x)
    self.assertTrue(jnp.array_equal(result, expected), f"Expected {expected}, got {result}")

  def test_cp_shift_3d_tensor(self):
    """3D input [B, T, F] works under CP (e.g. position_ids embeddings)."""
    B, T, F = 2, 16, 4
    x = jnp.arange(B * T * F, dtype=jnp.float32).reshape((B, T, F))
    expected = multi_token_prediction.roll_and_mask(x, shift=-1)
    result = self._run_cp_shift(x)
    self.assertTrue(jnp.array_equal(result, expected), f"Expected {expected}, got {result}")

  def test_cp_last_rank_last_position_is_zero(self):
    """Last rank's last position must be zero (sequence end)."""
    T = 16
    x = jnp.ones((1, T), dtype=jnp.int32)
    result = self._run_cp_shift(x)
    self.assertEqual(int(result[0, -1]), 0, "Last position must be zero")

  def test_cp_shift_no_wrap(self):
    """Under CP, last position of non-last ranks must NOT be 0 (receives neighbor)."""
    T_short = 8
    x = jnp.ones((1, T_short), dtype=jnp.int32) * 42
    result = self._run_cp_shift(x)
    self.assertEqual(int(result[0, -1]), 0, "Global last position should be 0")
    self.assertEqual(int(result[0, -2]), 42, "Boundary between ranks should NOT be zeroed")


class TestRollAndMaskBySegmentWithCp(unittest.TestCase):
  """CP-aware tests for roll_and_mask_by_segment under shard_map."""

  @staticmethod
  def _cp_mesh(cp_size=2):
    devices = jax.devices()
    n_devices = (len(devices) // cp_size) * cp_size
    return jax.sharding.Mesh(np.array(devices[:n_devices]).reshape(cp_size, -1), ("context", "x"))

  def setUp(self):
    super().setUp()
    if len(jax.devices()) < 2:
      self.skipTest("need >=2 devices for CP test")

  def _run_cp_roll_by_segment(self, x, segment_ids, ndim):
    """Run roll_and_mask_by_segment inside a CP shard_map and all-gather the result."""
    mesh = self._cp_mesh()
    pspec_data = jax.sharding.PartitionSpec(*((None if i != 1 else "context") for i in range(ndim)))
    pspec_seg = jax.sharding.PartitionSpec(None, "context")

    xs = jax.lax.with_sharding_constraint(x, jax.sharding.NamedSharding(mesh, pspec_data))
    segs = jax.lax.with_sharding_constraint(segment_ids, jax.sharding.NamedSharding(mesh, pspec_seg))

    @functools.partial(jax.shard_map, mesh=mesh, in_specs=(pspec_data, pspec_seg), out_specs=pspec_data, check_vma=False)
    def _fn(data_loc, seg_loc):
      return multi_token_prediction.roll_and_mask_by_segment(data_loc, segment_ids=seg_loc)

    result = _fn(xs, segs)
    return jax.device_get(
        jax.lax.with_sharding_constraint(result, jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec()))
    )

  def test_cp_with_segment_boundaries(self):
    """Segment boundaries are respected under CP: cross-seg positions → 0."""
    T = 16
    x = jnp.arange(T, dtype=jnp.int32).reshape((1, T))
    seg = jnp.ones((1, T), dtype=jnp.int32)
    seg = seg.at[:, 8:].set(2)
    result = self._run_cp_roll_by_segment(x, seg, ndim=2)
    expected = multi_token_prediction.roll_and_mask_by_segment(x, segment_ids=seg)
    self.assertEqual(result.shape, (1, T))
    self.assertEqual(int(result[0, 7]), 0, "Seg-1 end should be masked")
    self.assertEqual(int(result[0, 15]), 0, "Seg-2 end should be masked")
    self.assertEqual(int(result[0, 0]), 1, "First non-boundary position should be shifted")
    self.assertTrue(
        jnp.array_equal(result, expected), f"CP result differs from local reference:\n  CP: {result}\n  Ref: {expected}"
    )

  def test_cp_with_single_segment_matches_plain_roll(self):
    """Single segment under CP = plain roll (last position only masked)."""
    T = 16
    x = jnp.arange(T, dtype=jnp.int32).reshape((1, T))
    seg = jnp.ones((1, T), dtype=jnp.int32)
    result = self._run_cp_roll_by_segment(x, seg, ndim=2)
    expected = multi_token_prediction.roll_and_mask(x, shift=-1)
    self.assertTrue(
        jnp.array_equal(result, expected), f"Single-seg CP should match plain roll:\n  CP: {result}\n  Ref: {expected}"
    )

  def test_cp_with_padding_masked(self):
    """Padding positions (seg=0) are masked under CP."""
    T = 16
    x = jnp.ones((1, T), dtype=jnp.int32) * 99
    seg = jnp.zeros((1, T), dtype=jnp.int32)
    seg = seg.at[:, :6].set(1)
    result = self._run_cp_roll_by_segment(x, seg, ndim=2)
    expected = multi_token_prediction.roll_and_mask_by_segment(x, segment_ids=seg)
    self.assertEqual(result.shape, (1, T))
    self.assertTrue(jnp.all(result[0, 6:] == 0), "Padding positions must be zero")
    self.assertTrue(
        jnp.array_equal(result, expected), f"CP result differs from local reference:\n  CP: {result}\n  Ref: {expected}"
    )

  def test_cp_3d_no_crash(self):
    """3D tensors don't crash under CP segment-aware roll."""
    B, T, F = 2, 16, 4
    x = jnp.ones((B, T, F), dtype=jnp.float32)
    seg = jnp.ones((B, T), dtype=jnp.int32)
    seg = seg.at[:, 8:].set(2)
    result = self._run_cp_roll_by_segment(x, seg, ndim=3)
    self.assertEqual(result.shape, (B, T, F))
    self.assertTrue(jnp.all(result[:, 7, :] == 0), "Boundary position should be all-zero")
    self.assertTrue(jnp.all(result[:, 15, :] == 0), "Last position should be all-zero")


class CrossEntropyWithIntegerLabelsTest(unittest.TestCase):
  """Unit tests verifying _cross_entropy_with_integer_labels alignment."""

  def test_cross_entropy_with_integer_labels_matches_max_utils(self):
    """Verifies loss and gradients match max_utils.cross_entropy_with_logits when z_loss=0."""
    rng = jax.random.PRNGKey(1234)
    logits_rng, labels_rng = jax.random.split(rng)
    batch_size, seq_len, vocab_size = 4, 16, 64
    logits = jax.random.normal(logits_rng, (batch_size, seq_len, vocab_size), dtype=jnp.float32)
    labels = jax.random.randint(labels_rng, (batch_size, seq_len), 0, vocab_size)
    one_hot_targets = jax.nn.one_hot(labels, vocab_size)

    def expected_fn(l):
      loss, _ = max_utils.cross_entropy_with_logits(l, one_hot_targets, z_loss=0.0)
      return jnp.sum(loss)

    def actual_fn(l):
      loss = multi_token_prediction._cross_entropy_with_integer_labels(l, labels)  # pylint: disable=protected-access
      return jnp.sum(loss)

    expected_loss, expected_grad = jax.value_and_grad(expected_fn)(logits)
    actual_loss, actual_grad = jax.value_and_grad(actual_fn)(logits)

    np.testing.assert_allclose(actual_loss, expected_loss, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(actual_grad, expected_grad, rtol=1e-5, atol=1e-5)


class MTPReuseInputEmbeddingTest(unittest.TestCase):
  """mtp_reuse_input_embedding on the full Transformer.

  Loss and every gradient are bitwise identical to the flag-off run, except the embedding table gradient, whose
  terms are now summed before the lookup's transpose.
  """

  def _run(self, **flags):
    """Returns (loss, mtp_loss, flat grads, #embedding lookups)."""
    cfg = pyconfig.initialize(
        [None, get_test_config_path()],
        run_name="mtp_reuse_input_embedding_test",
        skip_jax_distributed_system=True,
        mtp_num_layers=1,
        attention="dot_product",
        enable_dropout=False,
        base_emb_dim=16,
        base_mlp_dim=32,
        base_num_query_heads=4,
        base_num_kv_heads=4,
        head_dim=8,
        base_num_decoder_layers=2,
        max_target_length=16,
        per_device_batch_size=1,
        vocab_size=64,
        # float32 activations: with bfloat16, XLA's excess-precision fusion choices differ between the two graphs.
        dtype="float32",
        **flags,
    )
    mesh = maxtext_utils.get_mesh_from_config(cfg)
    with nn_partitioning.axis_rules(cfg.logical_axis_rules), jax.set_mesh(mesh):
      model = models.Transformer(cfg, mesh, quant=None, rngs=nnx.Rngs(params=0, dropout=0))
      batch, seq = jax.device_count(), cfg.max_target_length
      k1, k2 = jax.random.split(jax.random.PRNGKey(7))
      # Token 0 in the inputs too, so a rolled-in id 0 is not the only use of row 0.
      inputs = jax.random.randint(k1, (batch, seq), 0, cfg.vocab_size)
      segments = jnp.ones((batch, seq), dtype=jnp.int32)
      positions = jnp.broadcast_to(jnp.arange(seq, dtype=jnp.int32), (batch, seq))
      data = {
          "inputs": inputs,
          "inputs_position": positions,
          "inputs_segmentation": segments,
          "targets": jax.random.randint(k2, (batch, seq), 0, cfg.vocab_size),
          "targets_segmentation": segments,
      }
      if cfg.shard_mode == ShardMode.EXPLICIT:
        batch_pspec = sharding.logical_to_mesh_axes(
            ("activation_batch", "activation_length"), mesh, rules=cfg.logical_axis_rules
        )
        data_sharding = NamedSharding(mesh, batch_pspec)
        data = {k: jax.device_put(v, data_sharding) for k, v in data.items()}
        graphdef_all, state_all = nnx.split(model)
        state_all = jax.tree.map(jax.device_put, state_all, sharding.nnx_construct_named_sharding(state_all, mesh))
        model = nnx.merge(graphdef_all, state_all)
      graphdef, params, rest = nnx.split(model, nnx.Param, ...)

      def loss(p):
        loss_value, aux = pre_train.loss_fn(nnx.merge(graphdef, p, rest), cfg, data, None, None, is_train=True)
        return loss_value, aux["mtp_loss"]

      embed_calls = 0
      real_embed = embeddings.Embed.__call__

      def count_embed(*args, **kwargs):
        nonlocal embed_calls
        embed_calls += 1
        return real_embed(*args, **kwargs)

      with mock.patch.object(embeddings.Embed, "__call__", count_embed):
        (loss_value, mtp_loss), grads = jax.value_and_grad(loss, has_aux=True)(params)
    self.assertGreater(float(mtp_loss), 0.0)
    flat = {jax.tree_util.keystr(k): np.asarray(v) for k, v in jax.tree_util.tree_leaves_with_path(grads)}
    return np.asarray(loss_value), np.asarray(mtp_loss), flat, embed_calls

  def _check(self):
    """Compares flag on vs off: loss and every gradient but the embedding table's must be bitwise equal.

    Returns the number of embedding lookups (off, on).
    """
    ref_loss, ref_mtp, ref_grads, ref_embeds = self._run()
    loss, mtp, grads, embeds = self._run(mtp_reuse_input_embedding=True)
    np.testing.assert_array_equal(loss, ref_loss)
    np.testing.assert_array_equal(mtp, ref_mtp)
    self.assertEqual(grads.keys(), ref_grads.keys())
    matched = 0
    for name, ref in ref_grads.items():
      if "token_embedder" in name:
        matched += 1
        np.testing.assert_allclose(grads[name], ref, rtol=1e-4, atol=1e-7, err_msg=name)
      else:
        np.testing.assert_array_equal(grads[name], ref, err_msg=name)
    self.assertEqual(matched, 1)
    return ref_embeds, embeds

  def test_reuse_input_embedding(self):
    self.assertEqual(self._check(), (2, 1))

  def test_reuse_input_embedding_explicit_sharding(self):
    sharding_kwargs = {
        "shard_mode": "explicit",
        "ici_data_parallelism": 1,
        "ici_fsdp_parallelism": -1,
        "override_logical_axis_rules": True,
        "logical_axis_rules": [
            ["activation_batch", ["fsdp"]],
            ["activation_embed_and_logits_batch", ["fsdp"]],
            ["embed_vocab", ["fsdp"]],
            ["embed", ["fsdp"]],
        ],
    }
    ref_loss, ref_mtp, ref_grads, ref_embeds = self._run(**sharding_kwargs)
    loss, mtp, grads, embeds = self._run(mtp_reuse_input_embedding=True, **sharding_kwargs)
    self.assertEqual((ref_embeds, embeds), (2, 1))
    np.testing.assert_allclose(loss, ref_loss, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(mtp, ref_mtp, rtol=1e-5, atol=1e-6)
    self.assertEqual(grads.keys(), ref_grads.keys())


class DeepSeekV4MTPForwardTest(unittest.TestCase):
  """Tests the DeepSeek-V4 mHC Multi-Token Prediction (MTP) forward pass."""

  def setUp(self):
    super().setUp()
    self.cfg = pyconfig.initialize(
        [None, get_test_config_path()],
        model_name="deepseek4-tiny",
        run_name="deepseek4_mtp_forward_test",
        skip_jax_distributed_system=True,
        override_model_config=True,
        attention="dot_product",
        mtp_num_layers=1,
        mtp_eval_target_module=1,
        per_device_batch_size=1,
        max_target_length=8,
        vocab_size=128,
    )
    self.mesh = Mesh(maxtext_utils.create_device_mesh(self.cfg), self.cfg.mesh_axes)
    self.rng = jax.random.PRNGKey(42)
    self.rngs = nnx.Rngs(params=self.rng, dropout=self.rng)
    self.test_model = MTPBlockTestModel(
        config=self.cfg,
        mesh=self.mesh,
        rngs=self.rngs,
    )

  def test_deepseek_v4_mtp_forward_with_4d_mhc_state(self):
    """Verifies that 4D mHC hidden state collapses to 3D and MTP produces finite losses."""
    batch_size = int(self.cfg.per_device_batch_size)
    seq_len = self.cfg.max_target_length
    mhc_expansion_rate = self.cfg.mhc_expansion_rate
    embed_dim = self.cfg.base_emb_dim

    # Verify that the MTP layer instantiated the real DeepSeek-V4 mHC components
    mtp_layer = self.test_model.mtp_block.mtp_layer_1
    self.assertTrue(mtp_layer.is_mhc)
    self.assertIsInstance(mtp_layer.hc_head, mhc.DeepSeek4HyperHead)

    # Genuinely 4D main_hidden_state [batch, seq, mhc_expansion_rate, emb]
    key_h, key_in, key_tgt = jax.random.split(self.rng, 3)
    main_hidden_state = jax.random.normal(
        key_h,
        (batch_size, seq_len, mhc_expansion_rate, embed_dim),
        dtype=self.cfg.dtype,
    )
    self.assertEqual(main_hidden_state.ndim, 4)

    input_ids = jax.random.randint(key_in, (batch_size, seq_len), 0, self.cfg.vocab_size)
    target_ids = jax.random.randint(key_tgt, (batch_size, seq_len), 0, self.cfg.vocab_size)
    target_mask = jnp.ones((batch_size, seq_len), dtype=jnp.int32)
    position_ids = jnp.arange(seq_len, dtype=jnp.int32).reshape(1, -1).repeat(batch_size, axis=0)
    decoder_segment_ids = jnp.ones((batch_size, seq_len), dtype=jnp.int32)

    self.test_model(
        main_hidden_state,
        input_ids,
        target_ids,
        target_mask,
        position_ids=position_ids,
        decoder_segment_ids=decoder_segment_ids,
        model_mode=MODEL_MODE_TRAIN,
        deterministic=True,
    )

    # 1. Assert sown loss / intermediates are finite (no NaN, no Inf)
    model_state = nnx.state(self.test_model)
    self.assertTrue(hasattr(model_state.mtp_block, "losses"))
    losses = model_state.mtp_block.losses[...]
    self.assertTrue(jnp.isfinite(losses).all(), f"MTP losses contain non-finite values: {losses}")
    self.assertTrue(hasattr(model_state.mtp_block, "weights"))
    weights = model_state.mtp_block.weights[...]
    self.assertTrue(jnp.isfinite(weights).all(), f"MTP weights contain non-finite values: {weights}")
    self.assertTrue(hasattr(model_state.mtp_block, "mtp_preds"))
    preds = model_state.mtp_block.mtp_preds[...]
    self.assertTrue(jnp.isfinite(preds).all(), f"MTP preds contain non-finite values: {preds}")

    # 2. Assert output head arguments
    self.assertIs(self.test_model.decoder.last_normalize_y, False)
    self.assertIs(self.test_model.decoder.last_reduce_mhc, False)

    # 3. Assert the state handed to the output head was already collapsed to 3D
    self.assertEqual(self.test_model.decoder.last_hidden_state_ndim, 3)


class MTPLMHeadVocabTPTest(unittest.TestCase):
  """Verifies MultiTokenPredictionBlock honors lm_head_fsdp_as_vocab_tp during training."""

  def _tiny_cfg(self, run_name, vocab_size=64, **flags):
    """Initializes a tiny untied-head MTP Transformer config."""
    d = {
        "skip_jax_distributed_system": True,
        "logits_via_embedding": False,
        "mtp_num_layers": 1,
        "attention": "dot_product",
    }
    d |= {"base_emb_dim": 16, "base_mlp_dim": 32, "base_num_query_heads": 4, "base_num_kv_heads": 4, "head_dim": 8}
    d |= {"max_target_length": 8, "per_device_batch_size": 1, "vocab_size": vocab_size, **flags}
    return pyconfig.initialize([None, get_test_config_path()], run_name=run_name, **d)

  def _assert_parity(self, got, ref, *, rtol=1e-4, atol=1e-4, grad_tol=1e-4, exact=False):
    """Asserts loss, mtp_loss, and all parameter gradients match between two runs."""
    cmp = (
        (lambda a, b, *_t, **kw: np.testing.assert_array_equal(a, b, **kw))
        if exact
        else (lambda a, b, rt, at, **kw: np.testing.assert_allclose(a, b, rtol=rt, atol=at, **kw))
    )
    cmp(got["loss"], ref["loss"], rtol, atol)
    cmp(got["mtp_loss"], ref["mtp_loss"], rtol, atol)
    self.assertEqual(got["grads"].keys(), ref["grads"].keys())
    for name, ref_grad in ref["grads"].items():
      cmp(got["grads"][name], ref_grad, grad_tol, grad_tol, err_msg=name)

  def _run_transformer(self, *, eval_acceptance=False, ici_data_parallelism=1, ici_fsdp_parallelism=-1, **flags):
    """Runs loss_fn (train value_and_grad or eval acceptance) on a tiny Transformer with MTP enabled."""
    run_kw = {
        "override_model_config": True,
        "enable_dropout": False,
        "cast_logits_to_fp32": True,
        "logits_dot_in_fp32": False,
    }
    run_kw |= {"base_num_decoder_layers": 1, "shard_mode": "explicit"}
    run_kw |= {"ici_data_parallelism": ici_data_parallelism, "ici_fsdp_parallelism": ici_fsdp_parallelism, **flags}
    cfg = self._tiny_cfg("mtp_lm_head_vocab_tp_test", **run_kw)
    mesh = maxtext_utils.get_mesh_from_config(cfg)
    ce_calls, shard_axes_seen = [], []
    orig_ce, orig_shard = max_utils.cross_entropy_with_logits, sharding.maybe_shard_with_logical

    def spy_ce(logits, targets, *args, **kwargs):
      ce_calls.append((jax.typeof(logits).sharding.spec, jax.typeof(targets).sharding.spec, kwargs.get("residual_dtype")))
      return orig_ce(logits, targets, *args, **kwargs)

    def spy_shard(tensor, logical_axes, *args, **kwargs):
      shard_axes_seen.append(tuple(logical_axes))
      return orig_shard(tensor, logical_axes, *args, **kwargs)

    with nn_partitioning.axis_rules(cfg.logical_axis_rules), jax.set_mesh(mesh):
      model = models.Transformer(cfg, mesh, quant=None, rngs=nnx.Rngs(params=0, dropout=0))
      batch, seq = jax.device_count(), cfg.max_target_length
      k1, k2 = jax.random.split(jax.random.PRNGKey(7))
      segs = jnp.ones((batch, seq), dtype=jnp.int32)
      ds = NamedSharding(
          mesh,
          sharding.logical_to_mesh_axes(("activation_batch", "activation_length"), mesh, rules=cfg.logical_axis_rules),
      )
      pos = jnp.broadcast_to(jnp.arange(seq, dtype=jnp.int32), (batch, seq))
      raw = {
          "inputs": jax.random.randint(k1, (batch, seq), 0, cfg.vocab_size),
          "inputs_position": pos,
          "inputs_segmentation": segs,
          "targets": jax.random.randint(k2, (batch, seq), 0, cfg.vocab_size),
          "targets_segmentation": segs,
      }
      data = {k: jax.device_put(v, ds) for k, v in raw.items()}
      g_all, s_all = nnx.split(model)
      model = nnx.merge(g_all, jax.tree.map(jax.device_put, s_all, sharding.nnx_construct_named_sharding(s_all, mesh)))
      graphdef, params, rest = nnx.split(model, nnx.Param, ...)

      if eval_acceptance:

        def _eval(p):
          loss_value, aux = pre_train.loss_fn(nnx.merge(graphdef, p, rest), cfg, data, None, None, is_train=False)
          io = aux["intermediate_outputs"]
          acc = multi_token_prediction.calculate_mtp_acceptance_rate(io, cfg)
          mtp_acc = io["mtp_acceptance"]["mtp_block"]
          return loss_value, acc, mtp_acc["mtp_preds"], mtp_acc["mtp_mask"]

        loss_value, acc, mp, mm = jax.jit(_eval)(params)
        return {
            "loss": np.asarray(loss_value),
            "acc": float(acc),
            "preds_spec": jax.typeof(mp).sharding.spec,
            "mask_spec": jax.typeof(mm).sharding.spec,
        }

      def loss(p):
        loss_value, aux = pre_train.loss_fn(nnx.merge(graphdef, p, rest), cfg, data, None, None, is_train=True)
        return loss_value, aux["mtp_loss"]

      with (
          mock.patch.object(max_utils, "cross_entropy_with_logits", spy_ce),
          mock.patch.object(sharding, "maybe_shard_with_logical", spy_shard),
      ):
        (loss_value, mtp_loss), grads = jax.jit(jax.value_and_grad(loss, has_aux=True))(params)

    return {
        "loss": np.asarray(loss_value),
        "mtp_loss": np.asarray(mtp_loss),
        "grads": {jax.tree_util.keystr(k): np.asarray(v) for k, v in jax.tree_util.tree_leaves_with_path(grads)},
        "ce_calls": ce_calls,
        "shard_axes_seen": shard_axes_seen,
        "expected_vocab_tp_spec": sharding.create_sharding(
            mesh, sharding.lm_head_logical_axes(True)[2], rules=cfg.logical_axis_rules
        ).spec,
    }

  def test_vocab_tp_matches_default_and_shards_mtp_logits(self):
    """lm_head_fsdp_as_vocab_tp=True keeps MTP logits on vocab-parallel axes and matches default loss/grads."""
    if jax.device_count() < 2:
      self.skipTest("Requires at least 2 devices to verify FSDP vocab-parallel sharding.")
    ref = self._run_transformer(lm_head_fsdp_as_vocab_tp=False, dtype="float32")
    vocab_tp = self._run_transformer(lm_head_fsdp_as_vocab_tp=True, dtype="float32")
    self.assertGreater(float(vocab_tp["mtp_loss"]), 0.0)
    self._assert_parity(vocab_tp, ref)
    # Both main LM head and MTP must compute vocab-parallel cross entropy on sharded logits/targets.
    self.assertEqual((len(ref["ce_calls"]), len(vocab_tp["ce_calls"])), (1, 2))
    expected_spec = vocab_tp["expected_vocab_tp_spec"]
    self.assertIn("fsdp", str(expected_spec[-1]))
    for logits_spec, targets_spec, _ in vocab_tp["ce_calls"]:
      self.assertEqual((logits_spec, targets_spec), (expected_spec, expected_spec))
    self.assertIn(sharding.lm_head_logical_axes(True)[2], vocab_tp["shard_axes_seen"])
    self.assertNotIn(sharding.lm_head_logical_axes(False)[2], vocab_tp["shard_axes_seen"])

    # Eval acceptance rate under explicit sharding (dp>1, fsdp>1 on >=4 devices) must align specs and match ref.
    par = {"ici_data_parallelism": 2, "ici_fsdp_parallelism": 2} if jax.device_count() >= 4 else {}
    eval_kw = {"eval_acceptance": True, "mtp_eval_target_module": 1, "vocab_size": 8, "dtype": "float32", **par}
    ref_eval = self._run_transformer(lm_head_fsdp_as_vocab_tp=False, **eval_kw)
    tp_eval = self._run_transformer(lm_head_fsdp_as_vocab_tp=True, **eval_kw)
    self.assertEqual(tp_eval["preds_spec"], tp_eval["mask_spec"])
    self.assertGreater(ref_eval["acc"], 0.0)
    np.testing.assert_allclose(tp_eval["acc"], ref_eval["acc"], rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(tp_eval["loss"], ref_eval["loss"], rtol=1e-4, atol=1e-4)

  def test_vocab_tp_bf16_residual_and_non_train_negative_control(self):
    """Forwards ce_bf16_logits_residual in train mode and skips vocab-parallel axes outside train mode."""
    base_tp_bf = self._run_transformer(lm_head_fsdp_as_vocab_tp=True, ce_bf16_logits_residual=False, dtype="bfloat16")
    ref_bf = self._run_transformer(lm_head_fsdp_as_vocab_tp=False, ce_bf16_logits_residual=True, dtype="bfloat16")
    tp_bf = self._run_transformer(lm_head_fsdp_as_vocab_tp=True, ce_bf16_logits_residual=True, dtype="bfloat16")
    self._assert_parity(tp_bf, base_tp_bf, exact=True)
    self._assert_parity(tp_bf, ref_bf, grad_tol=1e-2)
    self.assertEqual(len(tp_bf["ce_calls"]), 2)
    for _, _, residual_dtype in tp_bf["ce_calls"]:
      self.assertEqual(residual_dtype, jnp.bfloat16)

    # Negative control: outside MODEL_MODE_TRAIN, MTP falls back to default axes and integer cross entropy.
    cfg = self._tiny_cfg("mtp_vocab_tp_neg_ctrl_test", lm_head_fsdp_as_vocab_tp=True)
    test_model = MTPBlockTestModel(
        config=cfg, mesh=maxtext_utils.get_mesh_from_config(cfg), rngs=nnx.Rngs(params=0, dropout=0)
    )
    batch, seq = jax.device_count(), cfg.max_target_length
    hidden, toks = jnp.ones((batch, seq, cfg.base_emb_dim), dtype=cfg.dtype), jnp.ones((batch, seq), dtype=jnp.int32)
    pos = jnp.broadcast_to(jnp.arange(seq, dtype=jnp.int32), (batch, seq))
    shard_axes_seen, ce_calls, orig_shard = [], [], sharding.maybe_shard_with_logical

    def _spy(t, axes, *a, **k):
      shard_axes_seen.append(tuple(axes))
      return orig_shard(t, axes, *a, **k)

    with (
        mock.patch.object(sharding, "maybe_shard_with_logical", _spy),
        mock.patch.object(max_utils, "cross_entropy_with_logits", lambda *a, **k: ce_calls.append(1)),
    ):
      kw = {"position_ids": pos, "decoder_segment_ids": toks, "model_mode": MODEL_MODE_AUTOREGRESSIVE}
      test_model(hidden, toks, toks, toks, deterministic=True, **kw)
    self.assertEqual(ce_calls, [])
    self.assertIn(sharding.lm_head_logical_axes(False)[2], shard_axes_seen)
    self.assertNotIn(sharding.lm_head_logical_axes(True)[2], shard_axes_seen)

  def test_vocab_tp_axis_rules_validation_and_override_specs(self):
    """Rejects invalid vocab-TP rule sets (including eval/RL/collisions) and verifies sharded specs."""
    p_2d = {"ici_fsdp_parallelism": 2, "ici_fsdp_transpose_parallelism": 2}
    p_bs = {"ici_data_parallelism": 2, "ici_fsdp_parallelism": 2}
    presets = (
        ("deepseek3-671b-2dfsdp", p_2d, {"fsdp", "fsdp_transpose"}, set()),
        ("deepseek3-671b-batchsplit", p_bs, {"fsdp"}, {"data"}),
    )

    def _preset_rules(model_name):
      with open(os.path.join(MAXTEXT_CONFIGS_DIR, "models", f"{model_name}.yml"), encoding="utf-8") as f:
        return list(yaml.safe_load(f)["logical_axis_rules"])

    def _vr(b, a, v, rep=(), pfx=()):
      ax = ("activation_embed_and_logits_batch_no_fsdp", "activation_vocab_fsdp", "embed_vocab_replicated", "vocab_fsdp")
      return [*pfx, *([k, val] for k, val in zip(ax, (b, a, rep, v)))]

    def _init(rn="mtp_vocab_tp_rule", **kw):
      base = {"skip_jax_distributed_system": True, "num_vocab_tiling": 1, "mtp_num_layers": 1}
      base |= {"lm_head_fsdp_as_vocab_tp": True, "shard_mode": "explicit", **kw}
      return pyconfig.initialize([None, get_test_config_path()], run_name=rn, **base)

    def _ok(case, rules, **kw):
      return _init(f"mtp_{case}", override_logical_axis_rules=True, logical_axis_rules=rules, **kw)

    def _bad(case, rules_or_eval, err_pat, par, model=None):
      kw = dict(par, model_name=model, override_model_config=True) if model else dict(par)
      kw["custom_mesh_and_rule_for_eval" if isinstance(rules_or_eval, str) else "logical_axis_rules"] = rules_or_eval
      if not isinstance(rules_or_eval, str):
        kw["override_logical_axis_rules"] = True
      with self.subTest(case=case), self.assertRaisesRegex(ValueError, err_pat):
        _init(f"mtp_{case}", **kw)

    # 1. Unmodified override presets omit the vocab-TP rules and must fail early.
    for model_name, par, _, _ in presets:
      with self.subTest(case=f"unmodified_{model_name}"), self.assertRaisesRegex(ValueError, "activation_vocab_fsdp"):
        _init(f"mtp_{model_name}", model_name=model_name, override_model_config=True, **par)

    # 2. Incomplete, colliding, eval-rule, TP-dropping, inferred -1, and RL rule sets.
    f4, (m0, p0, _, _), (m1, p1, _, _) = {"ici_fsdp_parallelism": 4}, presets[0], presets[1]
    r_2d, r_bs = _preset_rules(m0), _preset_rules(m1)
    dse, fs, ft = ["data", "stage", "expert"], ["fsdp"], ["fsdp", "fsdp_transpose"]
    tp_base = [["activation_embed_and_logits_batch", ["data", "fsdp"]], ["activation_vocab", ["tensor"]]]
    cp_par = {"ici_fsdp_parallelism": 2, "ici_context_parallelism": 2}
    tp_par = {"ici_tensor_parallelism": 2, "ici_fsdp_parallelism": 2}
    ft_par = {"ici_fsdp_parallelism": 1, "ici_fsdp_transpose_parallelism": 4}
    _bad("2dfsdp_missing_fsdp_transpose", r_2d + _vr(dse, fs, ft), "fsdp_transpose", p0, m0)
    _bad("batchsplit_drops_data", r_bs + _vr([], fs, fs), "data", p1, m1)
    _bad("eval_rule_pure_fsdp", "pure-fsdp", "logical_axis_rules_for_eval", f4)
    _bad(
        "dup_vocab_fsdp_fallback",
        _vr(["data"], ["context", "fsdp"], fs, pfx=[["activation_length", ["context"]]])
        + [["activation_vocab_fsdp", ["tensor"]]],
        "fsdp",
        f4,
    )
    _bad("inactive_fsdp_overlap", _vr(["data", "fsdp"], ft, ["fsdp_transpose"]), "fsdp_transpose", ft_par)
    _bad("embed_vocab_replicated_conflict", _vr(["data"], fs, fs, rep=fs), "embed_vocab_replicated", f4)
    _bad("batch_no_fsdp_conflict", _vr(["data", "fsdp"], fs, fs), "activation_embed_and_logits_batch_no_fsdp", f4)
    _bad("active_tp_dropped", _vr(["data"], fs, ["tensor", "fsdp"], pfx=tp_base), "tensor", tp_par)
    _bad("batchsplit_drops_context", r_bs + _vr(dse, fs, fs), "context", cp_par, m1)
    bs_kw = {"model_name": m1, "override_model_config": True, **cp_par}
    _ok("batchsplit_keeps_context", r_bs + _vr(dse + ["context"], fs, fs), **bs_kw)

    # Inferred -1 resolution across ICI and multi-slice DCN (singleton accepted, >1 or non-divisible rejected).
    fsdp_t = _vr(["data"], ["fsdp_transpose"], ["fsdp_transpose"])
    aot = {"compile_topology": "v5p-8", "compile_topology_num_slices": 2, "ici_fsdp_transpose_parallelism": 4}
    dcn_bad = {**aot, "dcn_data_parallelism": 1, "dcn_fsdp_parallelism": -1}
    if jax.device_count() == 4:
      _ok("inferred_ici_singleton", fsdp_t, ici_fsdp_transpose_parallelism=4)
      _bad("inferred_ici_fsdp_gt1", fsdp_t, "fsdp", {"ici_fsdp_transpose_parallelism": 2})
      _bad("nondivisible_ici_fsdp", fsdp_t, "fsdp", {"ici_fsdp_transpose_parallelism": 3})
    _ok("inferred_dcn_singleton", fsdp_t, **aot, dcn_data_parallelism=2, dcn_fsdp_parallelism=-1)
    _bad("inferred_dcn_fsdp_gt1", fsdp_t, "fsdp", dcn_bad)

    rl_kw = {"model_name": "qwen3-4b", "lm_head_fsdp_as_vocab_tp": True}
    self.assertTrue(config_types.RLConfig(**rl_kw).lm_head_fsdp_as_vocab_tp)
    self.assertTrue(config_types.RLConfig(**rl_kw, **aot, logical_axis_rules=fsdp_t).lm_head_fsdp_as_vocab_tp)
    rl_rules = _vr(["data"], fs, fs)
    rl_custom = config_types.RLConfig(
        **rl_kw, mesh_axes=["data", "fsdp", "custom_ax"], ici_fsdp_parallelism=4, logical_axis_rules=rl_rules
    )
    self.assertTrue(rl_custom.lm_head_fsdp_as_vocab_tp)
    with self.subTest(case="rl_missing_vocab_tp"), self.assertRaisesRegex(ValueError, "activation_vocab_fsdp"):
      config_types.RLConfig(**rl_kw, logical_axis_rules=[["activation_embed_and_logits_batch", ["data", "fsdp"]]])
    with self.subTest(case="rl_aot_dcn_fsdp_gt1"), self.assertRaisesRegex(ValueError, "fsdp"):
      config_types.RLConfig(**rl_kw, **dcn_bad, ici_fsdp_parallelism=1, logical_axis_rules=fsdp_t)

    # 3. Valid explicit override rules initialize cleanly and shard logits, kernel, and dense one-hot targets.
    vocab_tp_rules = _vr(
        ["data", "stage", "expert"],
        ["tensor", "tensor_sequence", "fsdp", "fsdp_transpose"],
        ["tensor", "tensor_sequence", "autoregressive", "fsdp", "fsdp_transpose"],
    )
    _, k_ax, l_ax = sharding.lm_head_logical_axes(True)
    for model_name, par, expected_vocab_axes, expected_batch_axes in presets:
      with self.subTest(case=f"valid_{model_name}"):
        m_kw = {"model_name": model_name, "override_model_config": True, **par}
        cfg = _ok(model_name, _preset_rules(model_name) + vocab_tp_rules, **m_kw)
        self.assertTrue(cfg.override_logical_axis_rules)
        if jax.device_count() < 4:
          continue
        mesh = maxtext_utils.get_mesh_from_config(cfg, devices=jax.devices()[:4])
        resolved_spec = sharding.create_sharding(mesh, l_ax, rules=cfg.logical_axis_rules).spec
        kernel_spec = sharding.create_sharding(mesh, k_ax, rules=cfg.logical_axis_rules).spec
        self.assertIsNone(kernel_spec[0])
        self.assertEqual(set(sharding.mesh_axes_for_dim(kernel_spec[1])), expected_vocab_axes)
        with nn_partitioning.axis_rules(cfg.logical_axis_rules), jax.set_mesh(mesh):
          b_axes = ("activation_embed_and_logits_batch", "activation_length")
          old_batch = sharding.create_sharding(mesh, b_axes, rules=cfg.logical_axis_rules)
          tgt = jax.device_put(jnp.ones((4, 64), dtype=jnp.int32), old_batch)
          one_hot = sharding.vocab_parallel_one_hot(tgt, 128, mesh, l_ax, cfg.shard_mode)
        for spec in (resolved_spec, jax.typeof(one_hot).sharding.spec):
          self.assertEqual(set(sharding.mesh_axes_for_dim(spec[2])), expected_vocab_axes)
          self.assertEqual(set(sharding.mesh_axes_for_dim(spec[0])), expected_batch_axes)
        b_div = int(np.prod([mesh.shape[ax] for ax in expected_batch_axes]))
        v_div = int(np.prod([mesh.shape[ax] for ax in expected_vocab_axes]))
        expected_local_shape = (4 // b_div, 64, 128 // v_div)
        for shard in one_hot.addressable_shards:
          self.assertEqual(shard.data.shape, expected_local_shape)
          self.assertNotEqual(shard.data.shape, (4, 64, 128))


if __name__ == "__main__":
  unittest.main()
