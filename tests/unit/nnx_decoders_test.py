# pylint: disable=missing-function-docstring,arguments-differ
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

# pylint: disable=unbalanced-tuple-unpacking
"""Unit tests for nnx_decoders module.

Tests cover:
  - deepstack_process: pure-JAX helper for injecting visual embeddings
  - NNXDecoderLayer: single transformer decoder layer (init + forward)
  - NNXDecoder: decoder stack utilities (get_decoder_layers, get_norm_layer,
                get_remat_policy, minimal_policy, and full forward pass)
"""

# pylint: disable=unbalanced-tuple-unpacking
import collections.abc
import contextlib
import os
import re
import shutil
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock
from unittest.mock import MagicMock, patch

import pytest

import jax
import jax.numpy as jnp
import numpy as np
from flax import linen as nn
from flax import nnx
from flax import traverse_util
from flax.linen import partitioning as nn_partitioning
from jax.sharding import AbstractMesh, AxisType, Mesh, NamedSharding, PartitionSpec

from maxtext.common.common_types import (
    DECODING_ACTIVE_SEQUENCE_INDICATOR,
    MODEL_MODE_AUTOREGRESSIVE,
    MODEL_MODE_PREFILL,
    MODEL_MODE_TRAIN,
    AttentionType,
    DecoderBlockType,
    MultimodalInput,
    ShardMode,
)
from maxtext.configs import pyconfig
from maxtext.integration.tunix.weight_mapping import raiden_unscan
from maxtext.layers import fsdp_prefetch
from maxtext.layers import fsdp_prefetch_inhomogeneous
from maxtext.layers import linears
from maxtext.layers import moe
from maxtext.layers import nnx_decoders
from maxtext.layers import nnx_scan
from maxtext.layers import normalizations
from maxtext.layers import quantizations
from maxtext.layers.attentions import Attention
from maxtext.layers.embeddings import Embed
from maxtext.layers.nnx_decoders import NNXDecoder, NNXDecoderLayer, deepstack_process
from maxtext.layers.normalizations import RMSNorm
from maxtext.models import gemma4, gemma4_small, qwen3, qwen3_5
from maxtext.models import models
from maxtext.models.gpt3 import Gpt3LayerNorm
from maxtext.models.llama2 import LlamaDecoderLayer
from maxtext.trainers.pre_train import train
from maxtext.utils import maxtext_utils, maxtext_utils_nnx, model_creation_utils, sharding
from maxtext.utils import train_utils
from maxtext.utils.globals import MAXTEXT_ASSETS_ROOT
from tests.utils.test_helpers import get_test_config_path

# ---------------------------------------------------------------------------
# Shared minimal config overrides used across most tests
# ---------------------------------------------------------------------------
_BASE_CONFIG = {
    "per_device_batch_size": 1.0,
    "run_name": "nnx_decoder_test",
    "enable_checkpointing": False,
    "base_num_decoder_layers": 2,
    "attention": "dot_product",
    "max_target_length": 16,
    # Kept tiny: the tests check wiring and parity, not capacity. vocab_size is pinned so the output
    # projection does not inherit base.yml's 32000.
    "base_emb_dim": 64,
    "base_num_query_heads": 2,
    "base_num_kv_heads": 2,
    "base_mlp_dim": 128,
    "vocab_size": 128,
    "max_prefill_predict_length": 4,
    "scan_layers": False,
}


def _make_config(**overrides):
  """Return a pyconfig Config object suitable for unit tests."""
  merged = {**_BASE_CONFIG, **overrides}
  return pyconfig.initialize([sys.argv[0], get_test_config_path()], override_model_config=True, **merged)


def _make_mesh(cfg):
  devices_array = maxtext_utils.create_device_mesh(cfg)
  return Mesh(devices_array, cfg.mesh_axes)


# ---------------------------------------------------------------------------
# 1. deepstack_process
# ---------------------------------------------------------------------------


class TestDeepstackProcess(unittest.TestCase):
  """Tests for the deepstack_process pure function."""

  # pylint: disable=too-many-positional-arguments
  def _make_inputs(self, batch=2, seq_len=8, hidden_dim=16, num_visual=3, seed=0):
    key = jax.random.PRNGKey(seed)
    k1, k2 = jax.random.split(key)
    hidden_states = jax.random.normal(k1, (batch, seq_len, hidden_dim))
    mask = jnp.zeros((batch, seq_len), dtype=bool).at[:, :num_visual].set(True)
    visual_embeds = jax.random.normal(k2, (batch, num_visual, hidden_dim))
    return hidden_states, mask, visual_embeds

  def test_output_shape_matches_hidden_states(self):
    """Output shape must equal input hidden_states shape."""
    hidden_states, mask, visual_embeds = self._make_inputs()
    result = deepstack_process(hidden_states, mask, visual_embeds)
    self.assertEqual(result.shape, hidden_states.shape)

  def test_unmasked_positions_are_unchanged(self):
    """Positions outside the bidirectional mask must not be modified."""
    batch, seq_len, hidden_dim, num_visual = 1, 6, 8, 2
    hidden_states = jnp.ones((batch, seq_len, hidden_dim))
    mask = jnp.zeros((batch, seq_len), dtype=bool).at[:, :num_visual].set(True)
    # Zero visual embeds ensure any addition at mask=True positions is a no-op
    visual_embeds = jnp.zeros((batch, num_visual, hidden_dim))

    result = deepstack_process(hidden_states, mask, visual_embeds)

    np.testing.assert_allclose(
        np.array(result[:, num_visual:, :]),
        np.ones((batch, seq_len - num_visual, hidden_dim)),
    )

  def test_masked_positions_receive_visual_embeds(self):
    """Visual embeddings must be added at masked (True) positions."""
    batch, seq_len, hidden_dim, num_visual = 1, 4, 4, 2
    hidden_states = jnp.zeros((batch, seq_len, hidden_dim))
    mask = jnp.zeros((batch, seq_len), dtype=bool).at[:, :num_visual].set(True)
    visual_embeds = jnp.ones((batch, num_visual, hidden_dim))

    result = deepstack_process(hidden_states, mask, visual_embeds)

    # At masked positions: 0 + 1 = 1
    np.testing.assert_allclose(
        np.array(result[:, :num_visual, :]),
        np.ones((batch, num_visual, hidden_dim)),
    )
    # At unmasked positions: unchanged (still 0)
    np.testing.assert_allclose(
        np.array(result[:, num_visual:, :]),
        np.zeros((batch, seq_len - num_visual, hidden_dim)),
    )

  def test_zero_visual_embeds_leave_hidden_states_unchanged(self):
    """When all visual embeddings are zero, output equals input."""
    hidden_states, mask, _ = self._make_inputs()
    num_visual = 3
    batch = hidden_states.shape[0]
    hidden_dim = hidden_states.shape[2]
    zero_visual = jnp.zeros((batch, num_visual, hidden_dim))

    result = deepstack_process(hidden_states, mask, zero_visual)

    np.testing.assert_allclose(np.array(result), np.array(hidden_states))

  def test_all_positions_masked(self):
    """Works correctly when every token position is a visual token."""
    batch, seq_len, hidden_dim = 1, 4, 8
    hidden_states = jnp.zeros((batch, seq_len, hidden_dim))
    mask = jnp.ones((batch, seq_len), dtype=bool)
    visual_embeds = jnp.ones((batch, seq_len, hidden_dim)) * 2.0

    result = deepstack_process(hidden_states, mask, visual_embeds)

    np.testing.assert_allclose(
        np.array(result),
        np.full((batch, seq_len, hidden_dim), 2.0),
    )

  def test_no_positions_masked(self):
    """When no positions are masked, hidden states are unchanged."""
    batch, seq_len, hidden_dim, num_visual = 2, 6, 8, 1
    hidden_states = jnp.ones((batch, seq_len, hidden_dim))
    mask = jnp.zeros((batch, seq_len), dtype=bool)
    visual_embeds = jnp.ones((batch, num_visual, hidden_dim)) * 99.0

    result = deepstack_process(hidden_states, mask, visual_embeds)

    np.testing.assert_allclose(np.array(result), np.array(hidden_states))


# ---------------------------------------------------------------------------
# 2. NNXDecoderLayer
# ---------------------------------------------------------------------------


class TestNNXDecoderLayer(unittest.TestCase):
  """Tests for the NNXDecoderLayer NNX module."""

  def setUp(self):
    super().setUp()
    self.cfg = _make_config()
    self.mesh = _make_mesh(self.cfg)
    self.rng = jax.random.PRNGKey(0)

  def _make_layer(self, model_mode=MODEL_MODE_TRAIN, config=None):
    return NNXDecoderLayer(
        config=config if config is not None else self.cfg,
        mesh=self.mesh,
        model_mode=model_mode,
        rngs=nnx.Rngs(params=0, dropout=1),
    )

  def _make_inputs(self):
    cfg = self.cfg
    batch = cfg.global_batch_size_to_train_on
    seq_len = cfg.max_target_length
    emb_dim = cfg.emb_dim
    inputs = jax.random.normal(self.rng, (batch, seq_len, emb_dim)).astype(cfg.dtype)
    segment_ids = jnp.full((batch, seq_len), DECODING_ACTIVE_SEQUENCE_INDICATOR)
    positions = jnp.broadcast_to(jnp.arange(seq_len)[None], (batch, seq_len))
    return inputs, segment_ids, positions

  # --- instantiation ---------------------------------------------------------

  def test_has_pre_self_attention_norm(self):
    layer = self._make_layer()
    self.assertIsInstance(layer.pre_self_attention_norm, RMSNorm)

  def test_has_self_attention(self):

    layer = self._make_layer()
    self.assertIsInstance(layer.self_attention, Attention)

  def test_has_mlp(self):

    layer = self._make_layer()
    self.assertIsInstance(layer.mlp, linears.MlpBlock)

  # --- forward pass ----------------------------------------------------------

  def test_forward_output_shape_train(self):
    """Forward pass output shape matches input shape in train mode."""
    layer = self._make_layer(MODEL_MODE_TRAIN)
    inputs, segment_ids, positions = self._make_inputs()
    out, _ = layer(
        inputs,
        segment_ids,
        positions,
        deterministic=True,
        model_mode=MODEL_MODE_TRAIN,
    )
    self.assertEqual(out.shape, inputs.shape)

  def test_forward_output_dtype(self):
    """Output dtype matches config dtype."""
    layer = self._make_layer()
    inputs, segment_ids, positions = self._make_inputs()
    out, _ = layer(
        inputs,
        segment_ids,
        positions,
        deterministic=True,
        model_mode=MODEL_MODE_TRAIN,
    )
    self.assertEqual(out.dtype, self.cfg.dtype)

  def test_forward_prefill_mode(self):
    """Test forward pass in prefill mode."""
    layer = self._make_layer(MODEL_MODE_PREFILL)
    inputs, segment_ids, positions = self._make_inputs()
    out, _ = layer(
        inputs,
        segment_ids,
        positions,
        deterministic=True,
        model_mode=MODEL_MODE_PREFILL,
    )
    self.assertEqual(out.shape, inputs.shape)

  def test_record_metrics(self):
    """Test recording intermediate activation metrics."""
    if not hasattr(nnx, "capture"):
      self.skipTest("flax.nnx does not support capture on this environment configuration")

    cfg = _make_config(record_internal_nn_metrics=1)
    layer = self._make_layer(MODEL_MODE_TRAIN, config=cfg)
    inputs, segment_ids, positions = self._make_inputs()

    # Use nnx.capture to retrieve sown variables
    _, state = nnx.capture(layer, nnx.Intermediate)(
        inputs,
        segment_ids,
        positions,
        deterministic=True,
        model_mode=MODEL_MODE_TRAIN,
    )
    metrics_keys = state.keys()
    self.assertIn("activation_mean", metrics_keys)
    self.assertIn("activation_stdev", metrics_keys)
    self.assertIn("activation_fraction_zero", metrics_keys)

  def test_forward_kv_cache_is_none_when_scan_layers_false(self):
    """kv_cache return value is not None when scan_layers=False (non-scan returns cache)."""
    # With scan_layers=False the layer returns (output, kv_cache).
    # kv_cache may be None in train mode (no cache is populated); we just
    # verify the call doesn't raise and returns a 2-tuple.
    layer = self._make_layer()
    inputs, segment_ids, positions = self._make_inputs()
    result = layer(
        inputs,
        segment_ids,
        positions,
        deterministic=True,
        model_mode=MODEL_MODE_TRAIN,
    )
    self.assertIsInstance(result, tuple)
    self.assertEqual(len(result), 2)

  def test_forward_deterministic_and_stochastic_consistent_shape(self):
    """Output shape is the same regardless of the deterministic flag."""
    layer = self._make_layer()
    inputs, segment_ids, positions = self._make_inputs()
    out_det, _ = layer(
        inputs,
        segment_ids,
        positions,
        deterministic=True,
        model_mode=MODEL_MODE_TRAIN,
    )
    out_stoch, _ = layer(
        inputs,
        segment_ids,
        positions,
        deterministic=False,
        model_mode=MODEL_MODE_TRAIN,
    )
    self.assertEqual(out_det.shape, out_stoch.shape)


# ---------------------------------------------------------------------------
# 3. NNXDecoder.get_decoder_layers
# ---------------------------------------------------------------------------


class TestNNXDecoderGetDecoderLayers(unittest.TestCase):
  """Tests for NNXDecoder.get_decoder_layers."""

  def setUp(self):
    super().setUp()
    self.cfg = _make_config()
    self.mesh = _make_mesh(self.cfg)

  def _make_decoder(self, **cfg_overrides):
    cfg = _make_config(**cfg_overrides) if cfg_overrides else self.cfg
    mesh = _make_mesh(cfg) if cfg_overrides else self.mesh
    return NNXDecoder(config=cfg, mesh=mesh, rngs=nnx.Rngs(params=0, dropout=1))

  def test_default_decoder_block_returns_nnx_decoder_layer(self):
    decoder = self._make_decoder(decoder_block=DecoderBlockType.DEFAULT)
    layers = decoder.get_decoder_layers()
    self.assertEqual(layers, [NNXDecoderLayer])

  def test_get_decoder_layers_returns_list(self):
    decoder = self._make_decoder()
    result = decoder.get_decoder_layers()
    self.assertIsInstance(result, list)
    self.assertGreater(len(result), 0)

  def test_llama2_decoder_block(self):

    decoder = self._make_decoder(model_name="llama3.1-8b")
    layers = decoder.get_decoder_layers()
    self.assertEqual(layers, [LlamaDecoderLayer])

  def test_get_decoder_layers_idempotent(self):
    """Calling get_decoder_layers twice returns the same result."""
    decoder = self._make_decoder()
    self.assertEqual(decoder.get_decoder_layers(), decoder.get_decoder_layers())


# ---------------------------------------------------------------------------
# 4. NNXDecoder.get_norm_layer
# ---------------------------------------------------------------------------


class TestNNXDecoderGetNormLayer(unittest.TestCase):
  """Tests for NNXDecoder.get_norm_layer."""

  def setUp(self):
    super().setUp()
    self.cfg = _make_config()
    self.mesh = _make_mesh(self.cfg)
    self.decoder = NNXDecoder(
        config=self.cfg,
        mesh=self.mesh,
        rngs=nnx.Rngs(params=0, dropout=1),
    )

  def test_default_returns_rms_norm(self):
    """DEFAULT decoder block should use RMSNorm."""
    # get_norm_layer returns a functools.partial wrapping RMSNorm.
    # The decoder_norm attribute is already instantiated via that partial.
    self.assertIsInstance(self.decoder.decoder_norm, RMSNorm)

  def test_gpt3_returns_gpt3_layer_norm(self):

    cfg = _make_config(decoder_block=DecoderBlockType.GPT3)
    mesh = _make_mesh(cfg)
    decoder = NNXDecoder(config=cfg, mesh=mesh, rngs=nnx.Rngs(params=0, dropout=1))
    self.assertIsInstance(decoder.decoder_norm, Gpt3LayerNorm)


# ---------------------------------------------------------------------------
# 5. NNXDecoder.get_remat_policy / minimal_policy
# ---------------------------------------------------------------------------


class TestNNXDecoderRematPolicy(unittest.TestCase):
  """Tests for NNXDecoder.get_remat_policy and minimal_policy."""

  def setUp(self):
    super().setUp()
    self.cfg = _make_config(remat_policy="full")
    self.mesh = _make_mesh(self.cfg)
    self.decoder = NNXDecoder(
        config=self.cfg,
        mesh=self.mesh,
        rngs=nnx.Rngs(params=0, dropout=1),
    )

  def test_remat_policy_none_returns_none(self):
    cfg = _make_config(remat_policy="none")
    mesh = _make_mesh(cfg)
    decoder = NNXDecoder(config=cfg, mesh=mesh, rngs=nnx.Rngs(params=0, dropout=1))
    self.assertIsNone(decoder.get_remat_policy())

  def test_remat_enabled(self):
    """`_remat_enabled()` tells "none" apart from "full", which `get_remat_policy()` cannot."""
    for remat_policy, override, expected in (
        ("none", None, False),
        ("full", None, True),
        ("minimal", None, True),
        ("none", "full", True),
    ):
      with self.subTest(remat_policy=remat_policy, override=override):
        cfg = _make_config(remat_policy=remat_policy)
        decoder = NNXDecoder(config=cfg, mesh=_make_mesh(cfg), rngs=nnx.Rngs(params=0, dropout=1))
        if override is not None:
          decoder.remat_policy_override = override
        self.assertEqual(decoder._remat_enabled(), expected)  # pylint: disable=protected-access

  def test_remat_policy_full_returns_none(self):
    cfg = _make_config(remat_policy="full")
    mesh = _make_mesh(cfg)
    decoder = NNXDecoder(config=cfg, mesh=mesh, rngs=nnx.Rngs(params=0, dropout=1))
    self.assertIsNone(decoder.get_remat_policy())

  def test_remat_policy_minimal_returns_non_none(self):
    cfg = _make_config(remat_policy="minimal")
    mesh = _make_mesh(cfg)
    decoder = NNXDecoder(config=cfg, mesh=mesh, rngs=nnx.Rngs(params=0, dropout=1))
    self.assertIsNotNone(decoder.get_remat_policy())

  def test_remat_policy_minimal_with_context_returns_non_none(self):
    cfg = _make_config(remat_policy="minimal_with_context")
    mesh = _make_mesh(cfg)
    decoder = NNXDecoder(config=cfg, mesh=mesh, rngs=nnx.Rngs(params=0, dropout=1))
    self.assertIsNotNone(decoder.get_remat_policy())

  def test_remat_policy_save_qkv_proj_returns_non_none(self):
    cfg = _make_config(remat_policy="save_qkv_proj")
    mesh = _make_mesh(cfg)
    decoder = NNXDecoder(config=cfg, mesh=mesh, rngs=nnx.Rngs(params=0, dropout=1))
    self.assertIsNotNone(decoder.get_remat_policy())

  def test_remat_policy_save_out_proj_returns_non_none(self):
    cfg = _make_config(remat_policy="save_out_proj")
    mesh = _make_mesh(cfg)
    decoder = NNXDecoder(config=cfg, mesh=mesh, rngs=nnx.Rngs(params=0, dropout=1))
    self.assertIsNotNone(decoder.get_remat_policy())

  def test_combine_per_chunk_saves_moe_combine_order_across_all_remat_policies(self):
    """`combine_per_chunk` saves `'moe_combine_order'` across all presets without mutating `cfg.tensors_on_device`."""
    presets = (
        "full",
        "minimal",
        "minimal_with_context",
        "save_qkv_proj",
        "save_out_proj",
        "qkv_proj_offloaded",
        "minimal_offloaded",
        "custom",
    )
    x = jnp.ones((4,), dtype=jnp.float32)

    def _exp_count_under_policy(policy):
      def ckpt_body(val):
        expensive = jax.lax.stop_gradient(jnp.exp(val))
        saved = jax.ad_checkpoint.checkpoint_name(expensive, "moe_combine_order")
        return jnp.sum((val + saved) * val)

      ckpt_fn = jax.checkpoint(ckpt_body, policy=policy)
      jaxpr = jax.make_jaxpr(jax.grad(ckpt_fn))(x).jaxpr

      def _count_exp(jpr):
        total = 0
        for eqn in jpr.eqns:
          if eqn.primitive.name == "exp":
            total += 1
          for param in eqn.params.values():
            if hasattr(param, "eqns"):
              total += _count_exp(param)
            elif hasattr(param, "jaxpr") and hasattr(param.jaxpr, "eqns"):
              total += _count_exp(param.jaxpr)
        return total

      return _count_exp(jaxpr)

    # Sanity control: when unsaved, `exp` runs twice (forward + remat replay).
    self.assertEqual(_exp_count_under_policy(jax.checkpoint_policies.nothing_saveable), 2)

    for preset in presets:
      with self.subTest(remat_policy=preset):
        cfg = _make_config(
            remat_policy=preset,
            override_logical_axis_rules=True,
            use_ring_of_experts=True,
            num_moe_token_chunks=2,
            moe_ring_pipeline_mode="combine_per_chunk",
            num_experts=4,
            num_experts_per_tok=2,
            # A fully MoE model needs base_moe_mlp_dim == base_mlp_dim.
            base_moe_mlp_dim=_BASE_CONFIG["base_mlp_dim"],
            sparse_matmul=True,
            megablox=False,
        )
        self.assertNotIn("moe_combine_order", cfg.tensors_on_device or [])
        if preset in ("qkv_proj_offloaded", "minimal_offloaded", "custom"):
          save_names, _ = maxtext_utils.get_save_and_offload_names(cfg)
          self.assertIn("moe_combine_order", save_names)

        decoder = NNXDecoder(config=cfg, mesh=_make_mesh(cfg), rngs=nnx.Rngs(params=0, dropout=1))
        policy = decoder.get_remat_policy()
        scan_safe_policy = decoder._get_scan_safe_remat_policy()  # pylint: disable=protected-access
        self.assertIsNotNone(policy)
        self.assertIsNotNone(scan_safe_policy)
        self.assertEqual(_exp_count_under_policy(policy), 1)
        self.assertEqual(_exp_count_under_policy(scan_safe_policy), 1)

  # --- minimal_policy -------------------------------------------------------

  def test_minimal_policy_no_flags(self):
    policy = self.decoder.minimal_policy()
    self.assertIsNotNone(policy)

  def test_minimal_policy_with_context(self):
    policy = self.decoder.minimal_policy(with_context=True)
    self.assertIsNotNone(policy)

  def test_minimal_policy_with_quantization(self):
    policy = self.decoder.minimal_policy(with_quantization=True)
    self.assertIsNotNone(policy)

  def test_minimal_policy_with_context_and_quantization(self):
    policy = self.decoder.minimal_policy(with_context=True, with_quantization=True)
    self.assertIsNotNone(policy)

  def test_minimal_policy_returns_distinct_objects_for_different_flags(self):
    """Different flag combinations should produce different policy objects."""
    p1 = self.decoder.minimal_policy(with_context=False)
    p2 = self.decoder.minimal_policy(with_context=True)
    # They're different checkpoint policies; at minimum they're both non-None
    # and Python objects that are not the same instance.
    self.assertIsNotNone(p1)
    self.assertIsNotNone(p2)


# ---------------------------------------------------------------------------
# 6. NNXDecoder full forward pass
# ---------------------------------------------------------------------------


class TestNNXDecoderForwardPass(unittest.TestCase):
  """Integration-style test for NNXDecoder.__call__ in train mode."""

  def setUp(self):
    super().setUp()
    self.cfg = _make_config()
    self.mesh = _make_mesh(self.cfg)
    self.rng = jax.random.PRNGKey(0)
    self.rngs = nnx.Rngs(params=0, dropout=1)

    self.decoder = NNXDecoder(
        config=self.cfg,
        mesh=self.mesh,
        model_mode=MODEL_MODE_TRAIN,
        rngs=self.rngs,
    )
    self.shared_embedding = Embed(
        num_embeddings=self.cfg.vocab_size,
        num_features=self.cfg.emb_dim,
        dtype=self.cfg.dtype,
        embedding_init=nn.initializers.normal(stddev=1.0),
        config=self.cfg,
        mesh=self.mesh,
        rngs=self.rngs,
    )

  def _make_token_inputs(self):
    cfg = self.cfg
    batch = cfg.global_batch_size_to_train_on
    seq_len = cfg.max_target_length
    ids = jax.random.randint(self.rng, (batch, seq_len), 0, cfg.vocab_size)
    segment_ids = jnp.full((batch, seq_len), DECODING_ACTIVE_SEQUENCE_INDICATOR)
    positions = jnp.broadcast_to(jnp.arange(seq_len)[None], (batch, seq_len))
    return ids, segment_ids, positions

  def test_forward_pass_returns_three_tuple(self):
    """__call__ must return (logits, hidden_state, kv_caches)."""
    ids, segment_ids, positions = self._make_token_inputs()
    result = self.decoder(
        self.shared_embedding,
        ids,
        positions,
        decoder_segment_ids=segment_ids,
        deterministic=True,
        model_mode=MODEL_MODE_TRAIN,
    )
    self.assertIsInstance(result, tuple)
    self.assertEqual(len(result), 3)

  def test_logits_shape(self):
    """Logits shape: [batch, seq_len, vocab_size]."""
    cfg = self.cfg
    ids, segment_ids, positions = self._make_token_inputs()
    logits, _, _ = self.decoder(
        self.shared_embedding,
        ids,
        positions,
        decoder_segment_ids=segment_ids,
        deterministic=True,
        model_mode=MODEL_MODE_TRAIN,
    )
    expected = (
        cfg.global_batch_size_to_train_on,
        cfg.max_target_length,
        cfg.vocab_size,
    )
    self.assertEqual(logits.shape, expected)

  def test_hidden_state_shape(self):
    """hidden_state shape: [batch, seq_len, emb_dim]."""
    cfg = self.cfg
    ids, segment_ids, positions = self._make_token_inputs()
    _, hidden_state, _ = self.decoder(
        self.shared_embedding,
        ids,
        positions,
        decoder_segment_ids=segment_ids,
        deterministic=True,
        model_mode=MODEL_MODE_TRAIN,
    )
    expected = (
        cfg.global_batch_size_to_train_on,
        cfg.max_target_length,
        cfg.emb_dim,
    )
    self.assertEqual(hidden_state.shape, expected)

  def test_logits_are_finite(self):
    """Logits must not contain NaN or Inf in a simple forward pass."""
    ids, segment_ids, positions = self._make_token_inputs()
    logits, _, _ = self.decoder(
        self.shared_embedding,
        ids,
        positions,
        decoder_segment_ids=segment_ids,
        deterministic=True,
        model_mode=MODEL_MODE_TRAIN,
    )
    self.assertTrue(jnp.all(jnp.isfinite(logits)))

  def test_multimodal_input_forwarded_to_apply_embedding(self):
    """`multimodal_input` must reach `_apply_embedding` as the original struct.

    `NNXDecoder.__call__` takes a `MultimodalInput` struct and hands it to
    `_apply_embedding`, which is the layer that actually unpacks the fields
    and merges the embeddings. This test stubs `_apply_embedding` to capture
    the forwarded struct without running the real embedding path (the test
    config has `use_multimodal=False`).
    """
    ids, segment_ids, positions = self._make_token_inputs()

    # Distinct sentinels so each field can be traced independently.
    sentinel_img_emb = jnp.full((1, 1), 11.0)
    sentinel_img_mask = jnp.full((1, 1), 22.0)
    sentinel_aud_emb = jnp.full((1, 1), 33.0)
    sentinel_aud_mask = jnp.full((1, 1), 44.0)
    sentinel_bidir = jnp.full((1, 1), 55.0)

    mm_input = MultimodalInput(
        image_embeddings=sentinel_img_emb,
        image_masks=sentinel_img_mask,
        audio_embeddings=sentinel_aud_emb,
        audio_masks=sentinel_aud_mask,
        bidirectional_mask=sentinel_bidir,
    )

    captured = {}

    def fake_apply_embedding(
        _shared_embedding,
        _ids,
        _positions,
        _deterministic,
        _model_mode,
        multimodal_input=None,
        decoder_input_embeddings=None,
    ):
      del decoder_input_embeddings
      captured["multimodal_input"] = multimodal_input
      batch = self.cfg.global_batch_size_to_train_on
      seq_len = self.cfg.max_target_length
      emb_dim = self.cfg.emb_dim
      return jnp.zeros((batch, seq_len, emb_dim), dtype=self.cfg.dtype)

    self.decoder._apply_embedding = fake_apply_embedding  # pylint: disable=protected-access
    try:
      self.decoder(
          self.shared_embedding,
          ids,
          positions,
          decoder_segment_ids=segment_ids,
          deterministic=True,
          model_mode=MODEL_MODE_TRAIN,
          multimodal_input=mm_input,
      )
    finally:
      # NNX modules bind attributes statefully; remove the override to avoid leaking.
      del self.decoder._apply_embedding  # pylint: disable=protected-access

    forwarded = captured["multimodal_input"]
    self.assertIsNotNone(forwarded)
    self.assertTrue(jnp.array_equal(forwarded.image_embeddings, sentinel_img_emb))
    self.assertTrue(jnp.array_equal(forwarded.image_masks, sentinel_img_mask))
    self.assertTrue(jnp.array_equal(forwarded.audio_embeddings, sentinel_aud_emb))
    self.assertTrue(jnp.array_equal(forwarded.audio_masks, sentinel_aud_mask))
    self.assertTrue(jnp.array_equal(forwarded.bidirectional_mask, sentinel_bidir))

  def test_precomputed_embeddings_bypass_initial_multimodal_merge(self):
    """Complete input embeddings must not be merged with vision embeddings again."""
    ids, _, positions = self._make_token_inputs()
    embeddings = jnp.ones(
        (self.cfg.global_batch_size_to_train_on, self.cfg.max_target_length, self.cfg.emb_dim),
        dtype=self.cfg.dtype,
    )

    result = self.decoder._apply_embedding(  # pylint: disable=protected-access
        lambda *_args, **_kwargs: self.fail("token embedding should be bypassed"),
        ids,
        positions,
        True,
        MODEL_MODE_TRAIN,
        multimodal_input=object(),
        decoder_input_embeddings=embeddings,
    )

    self.assertTrue(jnp.array_equal(result, embeddings))

  def test_different_random_seeds_produce_different_logits(self):
    """Two randomly-initialised decoders should not produce identical logits."""
    cfg = self.cfg
    mesh = self.mesh
    rngs2 = nnx.Rngs(params=99, dropout=1)
    decoder2 = NNXDecoder(config=cfg, mesh=mesh, model_mode=MODEL_MODE_TRAIN, rngs=rngs2)
    shared_emb2 = Embed(
        num_embeddings=cfg.vocab_size,
        num_features=cfg.emb_dim,
        dtype=cfg.dtype,
        embedding_init=nn.initializers.normal(stddev=1.0),
        config=cfg,
        mesh=mesh,
        rngs=rngs2,
    )
    ids, segment_ids, positions = self._make_token_inputs()
    common_kwargs = {
        "decoder_segment_ids": segment_ids,
        "deterministic": True,
        "model_mode": MODEL_MODE_TRAIN,
    }
    logits1, _, _ = self.decoder(self.shared_embedding, ids, positions, **common_kwargs)
    logits2, _, _ = decoder2(shared_emb2, ids, positions, **common_kwargs)
    self.assertFalse(jnp.allclose(logits1, logits2))

  def test_scan_layers(self):
    """Test NNXDecoder with scan_layers=True."""
    cfg = _make_config(scan_layers=True)
    rngs = nnx.Rngs(params=0, dropout=1)
    decoder = NNXDecoder(
        config=cfg,
        mesh=self.mesh,
        model_mode=MODEL_MODE_TRAIN,
        rngs=rngs,
    )
    shared_embedding = Embed(
        num_embeddings=cfg.vocab_size,
        num_features=cfg.emb_dim,
        dtype=cfg.dtype,
        embedding_init=nn.initializers.normal(stddev=1.0),
        config=cfg,
        mesh=self.mesh,
        rngs=rngs,
    )

    batch = cfg.global_batch_size_to_train_on
    seq_len = cfg.max_target_length
    ids = jax.random.randint(self.rng, (batch, seq_len), 0, cfg.vocab_size)
    segment_ids = jnp.full((batch, seq_len), DECODING_ACTIVE_SEQUENCE_INDICATOR)
    positions = jnp.broadcast_to(jnp.arange(seq_len)[None], (batch, seq_len))

    logits, _, _ = decoder(
        shared_embedding,
        ids,
        positions,
        decoder_segment_ids=segment_ids,
        deterministic=True,
        model_mode=MODEL_MODE_TRAIN,
    )
    self.assertEqual(logits.shape, (batch, seq_len, cfg.vocab_size))


# ---------------------------------------------------------------------------
# 6b. remat_policy=none must not apply jax.checkpoint
# ---------------------------------------------------------------------------


def _collect_checkpoint_policies(jaxpr) -> list[collections.abc.Callable[..., object] | None]:
  """Returns the `policy` parameter of every `jax.checkpoint` equation in `jaxpr`."""
  policies = []
  for eqn in jaxpr.eqns:
    # The `jax.checkpoint` primitive name differs across JAX versions. If it changes again, the
    # `remat_policy=full` cases below fail, so the `none` cases cannot pass for the wrong reason.
    if eqn.primitive.name in ("remat2", "checkpoint"):
      policies.append(eqn.params.get("policy"))
    for param in eqn.params.values():
      for sub in param if isinstance(param, (list, tuple)) else (param,):
        if hasattr(sub, "eqns"):
          policies.extend(_collect_checkpoint_policies(sub))
        elif hasattr(getattr(sub, "jaxpr", None), "eqns"):
          policies.extend(_collect_checkpoint_policies(sub.jaxpr))
  return policies


def _count_checkpoint_eqns(jaxpr) -> int:
  """Counts `jax.checkpoint` equations in `jaxpr`, including nested sub-jaxprs."""
  return len(_collect_checkpoint_policies(jaxpr))


_GEMMA3_REMAINDER_CONFIG = {
    "run_name": "gemma3_remat_none_test",
    "decoder_block": "gemma3",
    "model_name": "gemma3-4b",
    "base_num_decoder_layers": 7,  # One full 6-layer attention pattern plus a 1-layer remainder.
    "base_emb_dim": 128,
    "base_num_query_heads": 4,
    "base_num_kv_heads": 4,
    "base_mlp_dim": 256,
    "vocab_size": 256,
    "max_target_length": 16,
}


_GEMMA4_REMAINDER_CONFIG = {
    "run_name": "gemma4_remat_none_test",
    "decoder_block": "gemma4",
    "base_num_decoder_layers": 7,  # One full 6-layer attention pattern plus a 1-layer remainder.
    "base_emb_dim": 64,
    "base_num_query_heads": 2,
    "base_num_kv_heads": 2,
    "base_mlp_dim": 128,
    "vocab_size": 128,
    "max_target_length": 16,
}


_DEEPSEEK4_SCANNED_CONFIG = {
    "run_name": "deepseek4_remat_none_test",
    "model_name": "deepseek4-tiny",
    "decoder_block": "deepseek4",
    "base_emb_dim": 64,
    "base_num_query_heads": 4,
    "base_num_kv_heads": 1,
    "base_mlp_dim": 64,
    "base_moe_mlp_dim": 64,
    "first_num_hash_layers": 2,
    "base_num_decoder_layers": 4,  # Two unrolled prefix hash layers plus one scanned 2-layer block.
    "compress_ratios": [0, 4, 128, 4],
    "mhc_expansion_rate": 2,
    "num_experts": 4,
    "num_experts_per_tok": 2,
    "indexer_topk": 2,
    "vocab_size": 128,
    "max_target_length": 16,
    "sparse_matmul": False,
    "megablox": False,
    "dtype": "float32",
    "weight_dtype": "float32",
}


_HY4_SCANNED_CONFIG = {
    "run_name": "hy4_remat_none_test",
    "model_name": "hy4-preview",
    "decoder_block": "hy4",
    "base_num_decoder_layers": 6,  # 1 prefix + 1x4 scanned cycle + 1 remainder.
    "base_emb_dim": 64,
    "base_mlp_dim": 128,
    "base_moe_mlp_dim": 64,
    "base_num_query_heads": 4,
    "base_num_kv_heads": 4,
    "head_dim": 16,
    "num_experts": 4,
    "num_experts_per_tok": 2,
    "indexer_n_heads": 2,
    "indexer_head_dim": 16,
    "indexer_topk": 8,
    "q_lora_rank": 16,
    "kv_lora_rank": 16,
    "qk_nope_head_dim": 8,
    "qk_rope_head_dim": 8,
    "v_head_dim": 16,
    "vocab_size": 128,
    "max_target_length": 16,
}


class TestNNXDecoderRematNone(unittest.TestCase):
  """`remat_policy=none` must not wrap decoder layers in `jax.checkpoint`.

  pyconfig turns the string "none" into Python `None`, and `get_remat_policy()` returns `None`
  for both "none" and "full"; `jax.checkpoint(policy=None)` is full remat.
  """

  def _count_checkpoints(self, scan_layers, remat_policy, remat_policy_override=None, **overrides):
    cfg = _make_config(**{"scan_layers": scan_layers, "remat_policy": remat_policy, **overrides})
    mesh = _make_mesh(cfg)

    def build():
      """Constructs the decoder and shared embedding for abstract shape evaluation."""
      rngs = nnx.Rngs(params=0, dropout=1)
      decoder = NNXDecoder(config=cfg, mesh=mesh, model_mode=MODEL_MODE_TRAIN, rngs=rngs)
      shared_embedding = Embed(
          num_embeddings=cfg.vocab_size,
          num_features=cfg.emb_dim,
          dtype=cfg.dtype,
          embedding_init=nn.initializers.normal(stddev=1.0),
          config=cfg,
          mesh=mesh,
          rngs=rngs,
      )
      return decoder, shared_embedding

    # Only the jaxpr's structure is inspected, so the weights are built abstractly rather than initialized.
    decoder, shared_embedding = nnx.eval_shape(build)
    if remat_policy_override is not None:
      decoder.remat_policy_override = remat_policy_override
    batch = cfg.global_batch_size_to_train_on
    seq_len = cfg.max_target_length
    ids = jnp.zeros((batch, seq_len), jnp.int32)
    segment_ids = jnp.full((batch, seq_len), DECODING_ACTIVE_SEQUENCE_INDICATOR)
    positions = jnp.broadcast_to(jnp.arange(seq_len)[None], (batch, seq_len))
    graphdef, state = nnx.split((decoder, shared_embedding))

    def forward(state):
      merged_decoder, merged_embedding = nnx.merge(graphdef, state)
      logits, _, _ = merged_decoder(
          merged_embedding,
          ids,
          positions,
          decoder_segment_ids=segment_ids,
          deterministic=True,
          model_mode=MODEL_MODE_TRAIN,
      )
      return logits

    return _count_checkpoint_eqns(jax.make_jaxpr(forward)(state).jaxpr)

  def test_remat_none_does_not_checkpoint(self):
    """Default decoder: no `jax.checkpoint` with `remat_policy=none`, scanned or unscanned."""
    for scan_layers in (False, True):
      with self.subTest(scan_layers=scan_layers):
        self.assertEqual(self._count_checkpoints(scan_layers, "none"), 0)

  def test_remat_full_checkpoints(self):
    """Default decoder: `remat_policy=full` still applies `jax.checkpoint`."""
    for scan_layers in (False, True):
      with self.subTest(scan_layers=scan_layers):
        self.assertGreater(self._count_checkpoints(scan_layers, "full"), 0)

  def test_remat_policy_override_full_checkpoints(self):
    """`remat_policy_override="full"` (dropless retry program) re-enables remat over `remat_policy=none`."""
    for scan_layers in (False, True):
      with self.subTest(scan_layers=scan_layers):
        self.assertGreater(self._count_checkpoints(scan_layers, "none", remat_policy_override="full"), 0)

  def test_scanned_qwen3_next_with_remainder(self):
    """Scanned Qwen3-Next blocks (internal remat) and the remainder block follow `remat_policy` and override."""
    overrides = {**_QWEN3_NEXT_CONFIG, "base_num_decoder_layers": 5, "inhomogeneous_layer_cycle_interval": 2}
    self.assertEqual(self._count_checkpoints(True, "none", **overrides), 0)
    full_ckpts = self._count_checkpoints(True, "full", **overrides)
    self.assertGreater(full_ckpts, 1)
    self.assertEqual(self._count_checkpoints(True, "none", remat_policy_override="full", **overrides), full_ckpts)

  def test_scanned_qwen3_next_with_remainder_grad_and_state_parity(self):
    """`remat_policy=none` matches `full` in loss, `moe_lb_loss`, gradients, and RNG state on remainder blocks."""
    overrides = {
        **_QWEN3_NEXT_CONFIG,
        "scan_layers": True,
        # One scanned cycle-2 block plus a one-layer remainder block: the fewest layers that keep both.
        "base_num_decoder_layers": 3,
        "inhomogeneous_layer_cycle_interval": 2,
        "load_balance_loss_weight": 0.1,
        "enable_dropout": True,
        "dropout_rate": 0.1,
        "matmul_precision": "highest",
        "float32_qk_product": True,
        "float32_logits": True,
    }
    cfg_full = _make_config(remat_policy="full", **overrides)
    cfg_none = _make_config(remat_policy="none", **overrides)
    mesh = _make_mesh(cfg_full)

    with jax.set_mesh(mesh), nn_partitioning.axis_rules(cfg_full.logical_axis_rules):
      model_full = nnx.jit(
          lambda: models.Transformer(config=cfg_full, mesh=mesh, quant=None, rngs=nnx.Rngs(params=0, dropout=1))
      )()
    # Build cfg_none abstractly outside `jax.set_mesh` (avoids DuplicateSpecError on fsdp_transpose)
    # and reuse model_full's initialized state (avoids a second init compile).
    with nn_partitioning.axis_rules(cfg_none.logical_axis_rules):
      model_none = nnx.eval_shape(
          lambda: models.Transformer(config=cfg_none, mesh=mesh, quant=None, rngs=nnx.Rngs(params=0, dropout=1))
      )
    nnx.update(model_none, nnx.state(model_full))

    batch = int(cfg_full.global_batch_size_to_train_on)
    seq_len = cfg_full.max_target_length
    token_ids = jnp.arange(batch * seq_len, dtype=jnp.int32).reshape(batch, seq_len) % cfg_full.vocab_size
    data = {
        "inputs": token_ids,
        "inputs_position": jnp.broadcast_to(jnp.arange(seq_len)[None], (batch, seq_len)),
        "inputs_segmentation": jnp.ones((batch, seq_len), dtype=jnp.int32),
        "targets": (token_ids + 1) % cfg_full.vocab_size,
        "targets_segmentation": jnp.ones((batch, seq_len), dtype=jnp.int32),
    }

    def run_step(model, cfg):
      graphdef, params, other = nnx.split(model, nnx.Param, ...)

      def step_fn(p, o):
        def loss_for_grad(p_in, o_in):
          merged = nnx.merge(graphdef, p_in, o_in, copy=True)
          loss, aux = train.loss_fn(merged, cfg, data, None, None, is_train=True)
          out_other = nnx.state(merged, nnx.Not(nnx.Any(nnx.Param, nnx.Intermediate)))
          return loss, (aux, out_other)

        (loss, (aux, out_other)), grads = jax.value_and_grad(loss_for_grad, argnums=0, has_aux=True)(p, o)
        return loss, aux["moe_lb_loss"], grads, out_other

      return jax.jit(step_fn)(params, other)

    loss_f, lb_f, grads_f, other_f = run_step(model_full, cfg_full)
    loss_n, lb_n, grads_n, other_n = run_step(model_none, cfg_none)

    np.testing.assert_allclose(loss_n, loss_f, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(lb_n, lb_f, rtol=1e-5, atol=1e-5)
    for (pf, vf), (pn, vn) in zip(nnx.to_flat_state(grads_f), nnx.to_flat_state(grads_n), strict=True):
      self.assertEqual(pf, pn)
      np.testing.assert_allclose(vn.get_value(), vf.get_value(), rtol=1e-5, atol=1e-5, err_msg=f"grad {pf}")
    for (pf, vf), (pn, vn) in zip(nnx.to_flat_state(other_f), nnx.to_flat_state(other_n), strict=True):
      self.assertEqual(pf, pn)
      af, an = vf.get_value(), vn.get_value()
      if hasattr(af, "dtype") and jax.dtypes.issubdtype(af.dtype, jax.dtypes.prng_key):
        af, an = jax.random.key_data(af), jax.random.key_data(an)
      np.testing.assert_array_equal(an, af, err_msg=f"state {pf}")

    # Verify `nnx.Intermediate` (`moe_lb_loss`) from `layers_remainder` is preserved and contributes
    # non-zero router gate gradients rather than being stripped before `train.loss_fn` collects it.
    cfg_no_lb = _make_config(remat_policy="none", **{**overrides, "load_balance_loss_weight": 0.0})
    with nn_partitioning.axis_rules(cfg_no_lb.logical_axis_rules):
      model_no_lb = nnx.eval_shape(
          lambda: models.Transformer(config=cfg_no_lb, mesh=mesh, quant=None, rngs=nnx.Rngs(params=0, dropout=1))
      )
    nnx.update(model_no_lb, nnx.state(model_full))
    _, lb_no_lb, grads_no_lb, _ = run_step(model_no_lb, cfg_no_lb)
    self.assertEqual(float(lb_no_lb), 0.0)
    rem_gate_grads = [
        (p, v.get_value()) for p, v in nnx.to_flat_state(grads_n) if "layers_remainder" in p and "gate" in p
    ]
    rem_gate_grads_no_lb = [
        (p, v.get_value()) for p, v in nnx.to_flat_state(grads_no_lb) if "layers_remainder" in p and "gate" in p
    ]
    self.assertGreater(len(rem_gate_grads), 0)
    for (p1, g_lb), (p2, g_no_lb) in zip(rem_gate_grads, rem_gate_grads_no_lb, strict=True):
      self.assertEqual(p1, p2)
      self.assertFalse(np.allclose(g_lb, g_no_lb), f"Expected non-zero moe_lb_loss grad on {p1}")

    # Also verify closing over non-Param `other` state (without copy=True) when dropout is off
    # does not raise TraceContextError inside `_apply_remainder_block`. The error is raised while
    # tracing, so abstract model shapes and tracing the gradient are enough; no XLA compile is needed.
    cfg_det = _make_config(remat_policy="none", **{**overrides, "enable_dropout": False})
    model_det = nnx.eval_shape(
        lambda: models.Transformer(config=cfg_det, mesh=mesh, quant=None, rngs=nnx.Rngs(params=0, dropout=1))
    )
    gdef_det, params_det, other_det = nnx.split(model_det, nnx.Param, ...)
    jax.make_jaxpr(
        jax.value_and_grad(lambda p: train.loss_fn(nnx.merge(gdef_det, p, other_det), cfg_det, data, None, None)[0])
    )(params_det)

  def test_scanned_gemma3_with_remainder(self):
    """The scanned Gemma3 remainder layer follows `remat_policy`."""
    self.assertEqual(self._count_checkpoints(True, "none", **_GEMMA3_REMAINDER_CONFIG), 0)
    full_ckpts = self._count_checkpoints(True, "full", **_GEMMA3_REMAINDER_CONFIG)
    self.assertGreater(full_ckpts, 0)
    self.assertEqual(
        self._count_checkpoints(True, "none", remat_policy_override="full", **_GEMMA3_REMAINDER_CONFIG), full_ckpts
    )

  def test_scanned_gemma4_with_remainder(self):
    """Scanned Gemma4 blocks (internal remat) and the remainder block follow `remat_policy` and override."""
    self.assertEqual(self._count_checkpoints(True, "none", **_GEMMA4_REMAINDER_CONFIG), 0)
    full_ckpts = self._count_checkpoints(True, "full", **_GEMMA4_REMAINDER_CONFIG)
    self.assertGreater(full_ckpts, 1)
    self.assertEqual(
        self._count_checkpoints(True, "none", remat_policy_override="full", **_GEMMA4_REMAINDER_CONFIG), full_ckpts
    )

  def test_scanned_deepseek4(self):
    """Scanned DeepSeek-V4 prefix hash layers and 2-layer blocks follow `remat_policy` and override."""
    self.assertEqual(self._count_checkpoints(True, "none", **_DEEPSEEK4_SCANNED_CONFIG), 0)
    full_ckpts = self._count_checkpoints(True, "full", **_DEEPSEEK4_SCANNED_CONFIG)
    self.assertGreater(full_ckpts, 1)
    self.assertEqual(
        self._count_checkpoints(True, "none", remat_policy_override="full", **_DEEPSEEK4_SCANNED_CONFIG), full_ckpts
    )

  def test_remat_policy_override_reset_and_custom_policy(self):
    """Resetting `remat_policy_override=None` clears child overrides and non-`full` overrides propagate."""
    overrides = {**_QWEN3_NEXT_CONFIG, "base_num_decoder_layers": 5, "inhomogeneous_layer_cycle_interval": 2}
    cfg = _make_config(scan_layers=True, remat_policy="none", **overrides)
    mesh = _make_mesh(cfg)

    def build():
      """Constructs the decoder and shared embedding."""
      rngs = nnx.Rngs(params=0, dropout=1)
      dec = NNXDecoder(config=cfg, mesh=mesh, model_mode=MODEL_MODE_TRAIN, rngs=rngs)
      emb = Embed(
          num_embeddings=cfg.vocab_size,
          num_features=cfg.emb_dim,
          dtype=cfg.dtype,
          embedding_init=nn.initializers.normal(stddev=1.0),
          config=cfg,
          mesh=mesh,
          rngs=rngs,
      )
      return dec, emb

    # Only jaxpr checkpoint policies and override sync are inspected, so build abstractly with no eager execution.
    decoder, shared_embedding = nnx.eval_shape(build)
    batch = cfg.global_batch_size_to_train_on
    seq_len = cfg.max_target_length
    ids = jnp.zeros((batch, seq_len), jnp.int32)
    segment_ids = jnp.full((batch, seq_len), DECODING_ACTIVE_SEQUENCE_INDICATOR)
    positions = jnp.broadcast_to(jnp.arange(seq_len)[None], (batch, seq_len))

    def trace_policies():
      """Traces the forward pass abstractly and propagates child-block override mutations back onto `decoder`."""
      nonlocal decoder, shared_embedding
      graphdef, state = nnx.split((decoder, shared_embedding))
      updated_graphdef = None

      def forward(state_in):
        nonlocal updated_graphdef
        merged_decoder, merged_embedding = nnx.merge(graphdef, state_in)
        logits, _, _ = merged_decoder(
            merged_embedding,
            ids,
            positions,
            decoder_segment_ids=segment_ids,
            deterministic=True,
            model_mode=MODEL_MODE_TRAIN,
        )
        updated_graphdef = nnx.graphdef((merged_decoder, merged_embedding))
        return logits

      policies = _collect_checkpoint_policies(jax.make_jaxpr(forward)(state).jaxpr)
      decoder, shared_embedding = nnx.merge(updated_graphdef, state)
      return policies

    # Trace once with `remat_policy_override="full"` on `decoder` so child blocks receive the override before reset.
    decoder.remat_policy_override = "full"
    full_policies = trace_policies()
    self.assertEqual(decoder.layers_remainder.remat_policy_override, "full")
    self.assertGreater(len(full_policies), 1)
    self.assertTrue(all(p is None for p in full_policies))

    # Resetting `remat_policy_override = None` on the same `decoder` must clear child-block overrides.
    decoder.remat_policy_override = None
    self.assertEqual(trace_policies(), [])
    self.assertIsNone(decoder.layers_remainder.remat_policy_override)

    # Overriding with a selective policy must propagate that policy callable rather than `None` (full remat).
    decoder.remat_policy_override = "save_qkv_proj"
    custom_policies = trace_policies()
    self.assertEqual(len(custom_policies), len(full_policies))
    self.assertTrue(all(p is not None for p in custom_policies))

  def test_scanned_hy4(self):
    """Scanned Hy4 prefix, 4-layer cycle, and remainder layers follow `remat_policy`."""
    self.assertEqual(self._count_checkpoints(True, "none", **_HY4_SCANNED_CONFIG), 0)
    full_ckpts = self._count_checkpoints(True, "full", **_HY4_SCANNED_CONFIG)
    self.assertGreater(full_ckpts, 0)
    self.assertEqual(
        self._count_checkpoints(True, "none", remat_policy_override="full", **_HY4_SCANNED_CONFIG), full_ckpts
    )


def _tiny_train_data(cfg):
  batch = int(cfg.global_batch_size_to_train_on)
  seq_len = cfg.max_target_length
  token_ids = jnp.arange(batch * seq_len, dtype=jnp.int32).reshape(batch, seq_len) % cfg.vocab_size
  return {
      "inputs": token_ids,
      "inputs_position": jnp.broadcast_to(jnp.arange(seq_len)[None], (batch, seq_len)),
      "inputs_segmentation": jnp.ones((batch, seq_len), dtype=jnp.int32),
      "targets": (token_ids + 1) % cfg.vocab_size,
      "targets_segmentation": jnp.ones((batch, seq_len), dtype=jnp.int32),
  }


def _collect_checkpoint_prevent_cse(jaxpr) -> list[bool]:
  """Returns the `prevent_cse` parameter of every `jax.checkpoint` equation in `jaxpr`, including sub-jaxprs."""
  values = []
  for eqn in jaxpr.eqns:
    if eqn.primitive.name in ("remat2", "checkpoint"):
      values.append(eqn.params["prevent_cse"])
    for param in eqn.params.values():
      for sub in param if isinstance(param, (list, tuple)) else (param,):
        if hasattr(sub, "eqns"):
          values.extend(_collect_checkpoint_prevent_cse(sub))
        elif hasattr(getattr(sub, "jaxpr", None), "eqns"):
          values.extend(_collect_checkpoint_prevent_cse(sub.jaxpr))
  return values


class TestScanRematPreventCse(unittest.TestCase):
  """`scan_remat_prevent_cse` sets prevent_cse on the scanned layer stack's remat and nowhere else."""

  def _prevent_cse_values(self, **overrides):
    cfg = _make_config(remat_policy="full", **overrides)
    model = models.Transformer(config=cfg, mesh=_make_mesh(cfg), quant=None, rngs=nnx.Rngs(params=0, dropout=1))
    graphdef, params, other = nnx.split(model, nnx.Param, ...)
    data = _tiny_train_data(cfg)

    def loss(p):
      return train.loss_fn(nnx.merge(graphdef, p, other, copy=True), cfg, data, None, None, is_train=True)[0]

    return _collect_checkpoint_prevent_cse(jax.make_jaxpr(jax.grad(loss))(params).jaxpr)

  def test_flag_sets_prevent_cse_on_scanned_layers(self):
    self.assertEqual(set(self._prevent_cse_values(scan_layers=True)), {False})
    self.assertEqual(set(self._prevent_cse_values(scan_layers=True, scan_remat_prevent_cse=True)), {True})

  def test_flag_does_not_change_unscanned_remainder_layers(self):
    """Gemma3 with a 1-layer remainder: the unscanned remainder layer keeps should_prevent_cse_in_remat."""
    values_off = self._prevent_cse_values(scan_layers=True, **_GEMMA3_REMAINDER_CONFIG)
    values_on = self._prevent_cse_values(scan_layers=True, scan_remat_prevent_cse=True, **_GEMMA3_REMAINDER_CONFIG)
    self.assertEqual(len(values_on), len(values_off))
    self.assertEqual(set(values_off), {False})
    self.assertIn(True, values_on)
    self.assertIn(False, values_on)

  def test_config_requires_scan_layers(self):
    with self.assertRaisesRegex(ValueError, "scan_remat_prevent_cse=True requires scan_layers=True"):
      _make_config(scan_layers=False, scan_remat_prevent_cse=True)


class TestNNXDecoderServeFp8WeightForwardPass(unittest.TestCase):
  """End-to-end forward pass with quantization="serve_fp8_weight" (native, no-dequantize
  FP8 compute -- see quantizations.native_fp8_dot_general / ServeFp8WeightQuantization).
  """

  # weight_block_size must divide contracted dims in _BASE_CONFIG.
  _FP8_OVERRIDES = {
      "weight_dtype": "float8_e4m3fn",
      "weight_block_size": 16,
  }

  def setUp(self):
    super().setUp()
    self.rng = jax.random.PRNGKey(0)

  def _make_token_inputs(self, cfg):
    """Generates dummy token inputs for decoder test."""
    batch = cfg.global_batch_size_to_train_on
    seq_len = cfg.max_target_length
    ids = jax.random.randint(self.rng, (batch, seq_len), 0, cfg.vocab_size)
    segment_ids = jnp.full((batch, seq_len), DECODING_ACTIVE_SEQUENCE_INDICATOR)
    positions = jnp.broadcast_to(jnp.arange(seq_len)[None], (batch, seq_len))
    return ids, segment_ids, positions

  def _build(self, cfg, mesh, rngs):
    """Builds test decoder and shared embedding."""
    quant = quantizations.configure_quantization(cfg)
    decoder = NNXDecoder(config=cfg, mesh=mesh, model_mode=MODEL_MODE_TRAIN, quant=quant, rngs=rngs)
    shared_embedding = Embed(
        num_embeddings=cfg.vocab_size,
        num_features=cfg.emb_dim,
        dtype=cfg.dtype,
        embedding_init=nn.initializers.normal(stddev=1.0),
        config=cfg,
        mesh=mesh,
        rngs=rngs,
    )
    return decoder, shared_embedding

  def test_forward_pass_shapes_and_finite(self):
    """A serve_fp8_weight decoder must produce correctly-shaped, finite logits."""
    cfg = _make_config(quantization="serve_fp8_weight", **self._FP8_OVERRIDES)
    mesh = _make_mesh(cfg)
    rngs = nnx.Rngs(params=0, dropout=1)
    decoder, shared_embedding = self._build(cfg, mesh, rngs)
    ids, segment_ids, positions = self._make_token_inputs(cfg)

    logits, hidden_state, *_ = decoder(
        shared_embedding,
        ids,
        positions,
        decoder_segment_ids=segment_ids,
        deterministic=True,
        model_mode=MODEL_MODE_TRAIN,
    )
    self.assertEqual(logits.shape, (cfg.global_batch_size_to_train_on, cfg.max_target_length, cfg.vocab_size))
    self.assertEqual(hidden_state.shape, (cfg.global_batch_size_to_train_on, cfg.max_target_length, cfg.emb_dim))
    self.assertTrue(jnp.all(jnp.isfinite(logits)))

  def test_matches_dequantize_baseline(self):
    """Native fp8 compute must closely match the existing dequantize-then-matmul path.

    Both decoders store the same fp8-quantized weights (weight_dtype=float8_e4m3fn);
    only the compute strategy differs (quantization="serve_fp8_weight" vs unset). State
    is explicitly synced after construction rather than relied on via matching RNG draws.
    """
    baseline_cfg = _make_config(**self._FP8_OVERRIDES)
    native_cfg = _make_config(quantization="serve_fp8_weight", **self._FP8_OVERRIDES)
    mesh = _make_mesh(baseline_cfg)

    baseline_decoder, baseline_embedding = self._build(baseline_cfg, mesh, nnx.Rngs(params=0, dropout=1))
    native_decoder, native_embedding = self._build(native_cfg, mesh, nnx.Rngs(params=0, dropout=1))
    nnx.update(native_decoder, nnx.state(baseline_decoder))
    nnx.update(native_embedding, nnx.state(baseline_embedding))

    ids, segment_ids, positions = self._make_token_inputs(baseline_cfg)
    call_kwargs = {
        "decoder_segment_ids": segment_ids,
        "deterministic": True,
        "model_mode": MODEL_MODE_TRAIN,
    }
    baseline_logits, _, *_ = baseline_decoder(baseline_embedding, ids, positions, **call_kwargs)
    native_logits, _, *_ = native_decoder(native_embedding, ids, positions, **call_kwargs)

    baseline_logits = np.asarray(baseline_logits, dtype=np.float32)
    native_logits = np.asarray(native_logits, dtype=np.float32)
    self.assertEqual(baseline_logits.shape, native_logits.shape)
    relerr = float(np.max(np.abs(baseline_logits - native_logits)) / (np.max(np.abs(baseline_logits)) + 1e-12))
    # Loose tolerance: compares native FP8 forward pass against dequantized baseline.
    self.assertLess(relerr, 0.1, f"serve_fp8_weight vs dequantize baseline relerr={relerr:.3e}")


class _StatefulGemma4DecoderLayer(nnx.Module):
  """Small stand-in that exposes cache ordering and mutable-state updates."""

  def __init__(self, *, attention_type, **unused_kwargs):
    self.increment = 10 if attention_type == AttentionType.GLOBAL else 1
    self.call_count = nnx.Intermediate(jnp.array(0, dtype=jnp.int32))
    self.received_attention_metadata = nnx.Intermediate(jnp.array(False))

  def __call__(
      self,
      inputs,
      *unused_args,
      kv_cache=None,
      attention_metadata=None,
      **unused_kwargs,
  ):
    self.call_count.value += 1
    self.received_attention_metadata.value = attention_metadata is not None
    output = inputs + self.increment
    if kv_cache is None:
      return output
    return output, kv_cache + self.increment


class _SowingGemma4DecoderLayer(nnx.Module):
  """Stand-in whose global layer sows an accumulating Intermediate, like MoE moe_lb_loss."""

  def __init__(self, *, attention_type, **unused_kwargs):
    self.is_global = attention_type == AttentionType.GLOBAL
    # A trivial variable so the local layers have state for apply_scanned_layers to
    # scan over (a bare module has nothing to scan and lax.scan can't infer length).
    self.marker = nnx.Intermediate(jnp.zeros(()))

  def __call__(self, inputs, *unused_args, kv_cache=None, **unused_kwargs):
    output = inputs + 1
    if self.is_global:
      # nnx.sow appends into a tuple by default, so it grows across calls -- the
      # MoE moe_lb_loss pattern that must not enter the global length-1 scan carry.
      self.sow(nnx.Intermediate, "moe_lb_loss", jnp.sum(output))
    if kv_cache is None:
      return output
    return output, kv_cache


class TestGemma4ScannableBlock(unittest.TestCase):
  """Tests Gemma4's nested local/global decoder block behavior."""

  def setUp(self):
    super().setUp()
    self.config = SimpleNamespace(
        dtype=jnp.float32,
        param_scan_axis=1,
        remat_policy="none",
        moe_ring_pipeline_mode="none",
        scan_layers=True,
        shard_mode=ShardMode.AUTO,
        debug_sharding=False,
    )

  def _make_block(self):
    return gemma4.Gemma4ScannableBlock(
        config=self.config,
        # The block pins its input with maybe_shard_with_logical, which needs a real mesh.
        mesh=Mesh(np.array(jax.devices()[:1]), ("data",)),
        model_mode=MODEL_MODE_AUTOREGRESSIVE,
        rngs=nnx.Rngs(0),
    )

  def test_updates_state_through_global_single_iteration_scan(self):
    with mock.patch.object(gemma4, "Gemma4DecoderLayer", _StatefulGemma4DecoderLayer):
      block = self._make_block()
      output, updated_kvs = block(
          jnp.zeros((1, 1, 1)),
          decoder_segment_ids=None,
          decoder_positions=None,
          deterministic=True,
          model_mode=MODEL_MODE_AUTOREGRESSIVE,
      )

    np.testing.assert_array_equal(output, jnp.full((1, 1, 1), 15))
    self.assertIsNone(updated_kvs)
    np.testing.assert_array_equal(block.local_layers.call_count.value, jnp.ones(5, dtype=jnp.int32))
    np.testing.assert_array_equal(block.global_layer.call_count.value, 1)

  def test_global_layer_sown_intermediate_accumulates_across_calls(self):
    """A global layer that sows an accumulating Intermediate (e.g. MoE moe_lb_loss)
    must not break the length-1 scan carry, even when the Intermediate already
    exists from a previous call and the sow grows its tuple (1 -> 2 elements)."""
    call_kwargs = {
        "decoder_segment_ids": None,
        "decoder_positions": None,
        "deterministic": True,
        "model_mode": MODEL_MODE_AUTOREGRESSIVE,
    }
    with mock.patch.object(gemma4, "Gemma4DecoderLayer", _SowingGemma4DecoderLayer):
      block = self._make_block()
      # First call creates moe_lb_loss on the global layer (1-tuple).
      block(jnp.zeros((1, 1, 1)), **call_kwargs)
      # Second call: moe_lb_loss already exists and the sow appends -> 2-tuple.
      # Carrying it in the scan would change the carry pytree; the type-based
      # split keeps Intermediates on the ys path instead.
      block(jnp.zeros((1, 1, 1)), **call_kwargs)

    self.assertEqual(len(block.global_layer.moe_lb_loss.value), 2)

  def test_restores_local_state_and_preserves_kv_order(self):
    attention_metadata = object()

    with mock.patch.object(gemma4, "Gemma4DecoderLayer", _StatefulGemma4DecoderLayer):
      block = self._make_block()
      output, updated_kvs = block(
          jnp.zeros((1, 1, 1)),
          decoder_segment_ids=None,
          decoder_positions=None,
          deterministic=True,
          model_mode=MODEL_MODE_AUTOREGRESSIVE,
          kv_cache=tuple(jnp.array(i) for i in range(6)),
          attention_metadata=attention_metadata,
      )

    np.testing.assert_array_equal(output, jnp.full((1, 1, 1), 15))
    np.testing.assert_array_equal(jnp.stack(updated_kvs), jnp.array([1, 2, 3, 4, 5, 15]))
    np.testing.assert_array_equal(block.local_layers.call_count.value, jnp.ones(5, dtype=jnp.int32))
    np.testing.assert_array_equal(
        block.local_layers.received_attention_metadata.value,
        jnp.ones(5, dtype=jnp.bool_),
    )
    np.testing.assert_array_equal(block.global_layer.call_count.value, 1)
    np.testing.assert_array_equal(block.global_layer.received_attention_metadata.value, True)


# Qwen3-Next blocks read enough of the config (GatedDeltaNet head dims, MoE sizing)
# that a SimpleNamespace stand-in is not workable, so these use a real tiny config.
_QWEN3_NEXT_CONFIG = {
    "run_name": "qwen3_next_scannable_block_test",
    "model_name": "qwen3-next-80b-a3b",
    "max_target_length": 8,
    "base_emb_dim": 64,
    "base_num_decoder_layers": 4,
    "base_num_query_heads": 2,
    "base_num_kv_heads": 2,
    "head_dim": 32,
    "base_mlp_dim": 128,
    "base_moe_mlp_dim": 32,
    "num_experts": 4,
    "num_experts_per_tok": 2,
    "vocab_size": 32,
    "gdn_num_key_heads": 2,
    "gdn_num_value_heads": 4,
    "gdn_key_head_dim": 16,
    "gdn_value_head_dim": 16,
    "gdn_chunk_size": 4,
    "sparse_matmul": False,
    "capacity_factor": -1,
    "megablox": False,
    "dtype": "float32",
    "weight_dtype": "float32",
}


class TestQwen3NextScannableBlock(unittest.TestCase):
  """Tests Qwen3-Next's nested local(scan)/global(length-1 scan) decoder block."""

  MODEL_CONFIG = _QWEN3_NEXT_CONFIG
  BLOCK_CLS = qwen3.Qwen3NextScannableBlock

  @classmethod
  def _build(cls, layer_idx_offset=0, **overrides):
    """Builds one scannable block; overrides go to the config."""
    cfg = _make_config(**{**cls.MODEL_CONFIG, **overrides})
    block = cls.BLOCK_CLS(
        config=cfg,
        mesh=_make_mesh(cfg),
        model_mode=MODEL_MODE_TRAIN,
        layer_idx_offset=layer_idx_offset,
        rngs=nnx.Rngs(0),
    )
    return cfg, block

  @classmethod
  def setUpClass(cls):
    """Builds the block once; it costs several seconds and no test here mutates it."""
    cls.cfg, cls.block = cls._build()

  @classmethod
  def tearDownClass(cls):
    cls.cfg = None
    cls.block = None
    super().tearDownClass()

  def _inputs(self, cfg):
    inputs = jax.random.normal(jax.random.PRNGKey(1), (1, cfg.max_target_length, cfg.emb_dim), dtype=jnp.float32)
    positions = jnp.arange(cfg.max_target_length)[None, :]
    segment_ids = jnp.ones((1, cfg.max_target_length), dtype=jnp.int32)
    return inputs, segment_ids, positions

  def test_block_splits_cycle_into_local_stack_plus_one_global(self):
    """A block covers one attention period: cycle-1 stacked linear layers and one full-attention layer."""
    cfg, block = self.cfg, self.block
    self.assertEqual(block.num_local, cfg.inhomogeneous_layer_cycle_interval - 1)
    self.assertEqual(block.num_global, 1)
    self.assertIsNotNone(block.global_layer)

    # The linear-attention layers are stacked along param_scan_axis, not stored per layer.
    _, params, _ = nnx.split(block.local_layers, nnx.Param, ...)
    leaves = [v.value for _, v in params.flat_state()]
    self.assertTrue(leaves)
    for leaf in leaves:
      self.assertEqual(leaf.shape[cfg.param_scan_axis], block.num_local)

  def test_nested_scan_matches_sequential_unroll(self):
    """Scanning the local layers then the global layer equals applying them one by one."""
    cfg, block = self.cfg, self.block
    inputs, segment_ids, positions = self._inputs(cfg)

    scanned = block(inputs, segment_ids, positions, True, MODEL_MODE_TRAIN)

    # Reference: pull each stacked local layer out by index and run it, then the global layer.
    # Under jit, so that the unrolled sub-layers are traced once instead of dispatched op by op.
    local_graphdef, params, rest = nnx.split(block.local_layers, nnx.Param, ...)
    global_graphdef, global_state = nnx.split(block.global_layer)

    @jax.jit
    def unrolled(params, rest, global_state, y):
      if cfg.param_scan_axis != 0:
        params = jax.tree.map(lambda x: jnp.moveaxis(x, cfg.param_scan_axis, 0), params)
      for i in range(block.num_local):
        layer = nnx.merge(
            local_graphdef,
            jax.tree.map(lambda x, i=i: x[i], params),
            jax.tree.map(lambda x, i=i: x[i], rest),
        )
        y = layer(y, segment_ids, positions, True, MODEL_MODE_TRAIN)[0]
      return nnx.merge(global_graphdef, global_state)(y, segment_ids, positions, True, MODEL_MODE_TRAIN)[0]

    expected = unrolled(params, rest, global_state, inputs)

    np.testing.assert_allclose(np.asarray(scanned), np.asarray(expected), rtol=1e-5, atol=1e-5)

  def test_params_created_inside_the_global_layer_are_kept(self):
    """A param materialized while the global layer runs (e.g. a Qwix LoRA adapter) must reach the block."""
    cfg, block = self._build()
    inputs, segment_ids, positions = self._inputs(cfg)
    run_layer = block._run_layer  # pylint: disable=protected-access

    def run_layer_creating_a_param(layer, *args, **kwargs):
      if layer.is_full_attention_layer and not hasattr(layer, "created"):
        layer.created = nnx.Param(jnp.full((2,), 3.0, dtype=jnp.float32))
      return run_layer(layer, *args, **kwargs)

    with mock.patch.object(block, "_run_layer", side_effect=run_layer_creating_a_param):
      block(inputs, segment_ids, positions, True, MODEL_MODE_TRAIN)
    self.assertTrue(hasattr(block.global_layer, "created"))
    np.testing.assert_array_equal(np.asarray(block.global_layer.created.value), np.full((2,), 3.0))

  def test_rejects_block_whose_global_layer_is_not_last(self):
    """The local scan runs before the global layer, so any other ordering must be refused.

    A block starting off a cycle boundary straddles two periods -- with a cycle of
    4, layers 1..4 put the full-attention layer third of four. Applying it as
    local-scan-then-global would silently reorder the model, so it is rejected.
    """
    with self.assertRaisesRegex(ValueError, "full-attention layer last"):
      # Only construction has to raise, so build abstractly instead of initializing every weight.
      nnx.eval_shape(lambda: self._build(layer_idx_offset=1)[1])

  def test_rejects_forced_routing_that_does_not_cover_every_sub_layer(self):
    """Router replay is sliced per sub-layer, so a mismatched leading axis must not be broadcast."""
    cfg, block = self.cfg, self.block
    inputs, segment_ids, positions = self._inputs(cfg)
    forced_routed_experts = jnp.zeros(
        (block.num_of_layers + 1, 1, cfg.max_target_length, cfg.num_experts_per_tok), dtype=jnp.int32
    )
    with self.assertRaisesRegex(ValueError, "one slice per sub-layer"):
      block(
          inputs,
          segment_ids,
          positions,
          True,
          MODEL_MODE_TRAIN,
          forced_routed_experts=forced_routed_experts,
      )


class TestNNXDecoderQwen3Next(unittest.TestCase):
  """Tests the NNXDecoder-level wiring of the Qwen3-Next scanned blocks."""

  MODEL_CONFIG = _QWEN3_NEXT_CONFIG

  def _build(self, num_decoder_layers, **overrides):
    """Builds a scanned Qwen3-Next decoder and its shared embedding."""
    cfg = _make_config(
        **{**self.MODEL_CONFIG, "base_num_decoder_layers": num_decoder_layers, "scan_layers": True, **overrides}
    )
    mesh = _make_mesh(cfg)

    def _init():
      """Initializes the decoder and shared embedding."""
      dec = NNXDecoder(config=cfg, mesh=mesh, model_mode=MODEL_MODE_TRAIN, rngs=nnx.Rngs(params=0, dropout=1))
      emb = Embed(
          num_embeddings=cfg.vocab_size,
          num_features=cfg.emb_dim,
          dtype=cfg.dtype,
          config=cfg,
          mesh=mesh,
          rngs=nnx.Rngs(params=0),
      )
      return dec, emb

    # Jit construction so multi-layer weight init does not dispatch op by op on CPU.
    decoder, shared_embedding = nnx.jit(_init)()
    return cfg, decoder, shared_embedding

  def _run(self, cfg, decoder, shared_embedding, kv_caches=None, attention_metadata=None):
    """Runs one TRAIN-mode forward pass under nnx.jit and returns the logits."""
    batch = cfg.global_batch_size_to_train_on
    seq = cfg.max_target_length
    ids = jax.random.randint(jax.random.PRNGKey(0), (batch, seq), 0, cfg.vocab_size)
    segment_ids = jnp.full((batch, seq), DECODING_ACTIVE_SEQUENCE_INDICATOR)
    positions = jnp.broadcast_to(jnp.arange(seq)[None], (batch, seq))

    # Jitted so the decoder is not dispatched op by op. `attention_metadata` holds Python sentinels
    # so it stays closed over; `kv_caches` is returned so in-place write-backs propagate out of the trace.
    @nnx.jit
    def _forward(dec, emb, caches):
      """Runs the decoder forward pass and returns logits and updated caches."""
      logits_out, _, _ = dec(
          emb,
          ids,
          decoder_positions=positions,
          decoder_segment_ids=segment_ids,
          deterministic=True,
          model_mode=MODEL_MODE_TRAIN,
          kv_caches=caches,
          attention_metadata=attention_metadata,
      )
      return logits_out, caches

    logits, out_caches = _forward(decoder, shared_embedding, kv_caches)
    if kv_caches is not None and out_caches is not None:
      kv_caches[:] = out_caches
    return logits

  # Scheduled only: test_decoder_routes_per_layer_attention_metadata_by_global_layer runs on every PR and also
  # checks that a flat per-layer cache list is regrouped per scanned block and written back in order.
  @pytest.mark.scheduled_only
  def test_decoder_regroups_flat_kv_caches_per_block(self):
    """A flat per-layer kv cache list must be regrouped per block and written back in order.

    The scan runs over blocks, not layers, so passing the flat list straight
    through would hand block i only ``kv_caches[i]``. Guards
    ``_apply_qwen3_hybrid_scanned_blocks``, which must also keep
    ``skip_block_remat=True`` on this path rather than falling back to the
    generic (block-rematerialized) branch.

    The external-cache path is a static unroll, so its cost is per sub-layer;
    a cycle of 2 keeps two blocks -- the minimum that can regroup wrongly --
    at half the layers of the stock cycle of 4.
    """
    cfg, decoder, shared_embedding = self._build(4, inhomogeneous_layer_cycle_interval=2)
    # Every layer is inside the scan, so there is no remainder block.
    self.assertFalse(hasattr(decoder, "layers_remainder"))
    batch = cfg.global_batch_size_to_train_on
    seq = cfg.max_target_length

    # Distinct sentinel per layer: regrouping errors show up as caches landing on
    # the wrong layer, which the pass-through in TRAIN mode makes visible.
    kv_caches = [jnp.full((batch, seq), float(i)) for i in range(cfg.num_decoder_layers)]
    self._run(cfg, decoder, shared_embedding, kv_caches=kv_caches)

    self.assertEqual(len(kv_caches), cfg.num_decoder_layers)
    for i, cache in enumerate(kv_caches):
      np.testing.assert_array_equal(np.asarray(cache), np.full((batch, seq), float(i)))

  def test_decoder_routes_per_layer_attention_metadata_by_global_layer(self):
    """Every layer must get its own entry of vLLM's per-layer metadata, keyed by global layer index.

    vLLM hands hybrid models a dict from ``layer.{i}`` to that layer's KV-cache
    group metadata. The sub-layers of a scanned block do not know their global
    index (the local ones are all built with layer_idx=0), so the decoder has to
    resolve the dict for each block. Two blocks of a cycle-2 model plus a
    one-layer remainder cover the scanned blocks and the remainder block alike:
    a lookup by position in the block would hand layers 2..4 the entries of
    layers 0..1.
    """
    cfg, decoder, shared_embedding = self._build(5, inhomogeneous_layer_cycle_interval=2)
    self.assertEqual(decoder.layers_remainder.num_local, 1)
    batch = cfg.global_batch_size_to_train_on
    seq = cfg.max_target_length
    kv_caches = [jnp.full((batch, seq), float(i)) for i in range(cfg.num_decoder_layers)]
    attention_metadata = {f"layer.{i}": object() for i in range(cfg.num_decoder_layers)}

    received = []
    original_call = qwen3.Qwen3NextDecoderLayer.__call__

    def recording_call(layer, *args, attention_metadata=None, **kwargs):
      received.append(attention_metadata)
      # The sentinels are not real metadata, so run the layer as it runs without any.
      return original_call(layer, *args, attention_metadata=None, **kwargs)

    with mock.patch.object(qwen3.Qwen3NextDecoderLayer, "__call__", recording_call):
      self._run(cfg, decoder, shared_embedding, kv_caches=kv_caches, attention_metadata=attention_metadata)

    self.assertEqual(len(received), cfg.num_decoder_layers)
    for lyr, metadata in enumerate(received):
      self.assertIs(metadata, attention_metadata[f"layer.{lyr}"], f"layer {lyr} got another layer's metadata")
    # The caches still land back on their own layers.
    for i, cache in enumerate(kv_caches):
      np.testing.assert_array_equal(np.asarray(cache), np.full((batch, seq), float(i)))

  def test_decoder_rejects_per_layer_attention_metadata_without_kv_caches(self):
    """Without external caches the blocks scan their sub-layers, which cannot vary the metadata per layer."""
    cfg, decoder, shared_embedding = self._build(4, inhomogeneous_layer_cycle_interval=2)
    attention_metadata = {f"layer.{i}": object() for i in range(cfg.num_decoder_layers)}

    with self.assertRaisesRegex(NotImplementedError, "cannot be resolved inside a scanned block"):
      self._run(cfg, decoder, shared_embedding, attention_metadata=attention_metadata)

  def test_decoder_keeps_layers_past_the_last_whole_block(self):
    """Layers left over by the block scan must still be built and applied.

    ``num_decoder_layers // inhomogeneous_layer_cycle_interval`` blocks cover
    only a whole number of periods, so with 6 layers and a period of 4 the last
    two would be silently dropped -- the model would quietly run 4 layers. They
    go into ``layers_remainder`` instead; perturbing only that block's weights
    has to move the output, which it cannot do if the block is never applied.
    """
    cfg, decoder, shared_embedding = self._build(6)
    self.assertEqual(decoder.layers_remainder.num_local, 2)
    # The remainder starts on a period boundary, so it holds no full-attention layer.
    self.assertEqual(decoder.layers_remainder.num_global, 0)

    before = self._run(cfg, decoder, shared_embedding)
    _, params, rest = nnx.split(decoder.layers_remainder, nnx.Param, ...)
    nnx.update(decoder.layers_remainder, jax.tree.map(lambda x: x + 0.1, params), rest)
    after = self._run(cfg, decoder, shared_embedding)

    self.assertFalse(
        np.allclose(np.asarray(before), np.asarray(after)),
        "the remainder block's weights did not affect the output, so it was not applied",
    )


_QWEN3_5_CONFIG = {
    **_QWEN3_NEXT_CONFIG,
    "run_name": "qwen3_5_scannable_block_test",
    "model_name": "qwen3.5-35b-a3b",
    # MRoPE sections must cover rotary_dim / 2, which is 4 here, not the shipped [11, 11, 10].
    "mrope_section": [2, 1, 1],
}


class TestQwen3_5ScannableBlock(TestQwen3NextScannableBlock):
  """Runs the Qwen3-Next scannable-block tests against Qwen3.5's block."""

  MODEL_CONFIG = _QWEN3_5_CONFIG
  BLOCK_CLS = qwen3_5.Qwen3_5ScannableBlock

  # Qwen3_5ScannableBlock only overrides `_make_decoder_layer`; the cycle split, layer-ordering check, forced-routing
  # check and `_run_layer`'s param write-back are inherited unchanged, so these Qwen3-Next tests already guard them
  # (test_block_uses_qwen3_5_layers checks the Qwen3.5 layer type).
  test_block_splits_cycle_into_local_stack_plus_one_global = None
  test_params_created_inside_the_global_layer_are_kept = None
  test_rejects_block_whose_global_layer_is_not_last = None
  test_rejects_forced_routing_that_does_not_cover_every_sub_layer = None

  def test_block_uses_qwen3_5_layers(self):
    """The block must build Qwen3.5 decoder layers, not Qwen3-Next ones."""
    self.assertIsInstance(self.block.global_layer, qwen3_5.Qwen3_5DecoderLayer)


class TestNNXDecoderQwen3_5(TestNNXDecoderQwen3Next):
  """Runs the NNXDecoder wiring tests against Qwen3.5."""

  MODEL_CONFIG = _QWEN3_5_CONFIG

  # NNXDecoder sends Qwen3-Next and Qwen3.5 through the same `_apply_qwen3_hybrid_scanned_blocks` path
  # (`is_qwen3_hybrid`), so the kv-cache regrouping and metadata routing tests are not repeated here.
  # `test_decoder_keeps_layers_past_the_last_whole_block` stays as the Qwen3.5 wiring smoke test.
  test_decoder_regroups_flat_kv_caches_per_block = None
  test_decoder_routes_per_layer_attention_metadata_by_global_layer = None
  test_decoder_rejects_per_layer_attention_metadata_without_kv_caches = None

  # Scheduled only: raiden_unscan_test.test_nested_block_layout_unscans_correctly covers the nested-block
  # mapping on every PR, and test_decoder_keeps_layers_past_the_last_whole_block stays as the Qwen3.5 smoke test.
  @pytest.mark.scheduled_only
  def test_raiden_unscan_reproduces_the_unscanned_decoder(self):
    """Raiden's unscan of the nested block state must load into an unscanned decoder unchanged.

    Raiden binds trainer and sampler tensors by name, and the sampler runs
    ``scan_layers=False``, so every name and shape has to match and the loaded
    decoder has to give the scanned decoder's logits. A cycle of 3 over 6 layers
    puts two slots in ``local_layers`` and two repeats on the scan axis, so a
    swapped slot or repeat index changes the output.
    """
    cfg, decoder, shared_embedding = self._build(6, inhomogeneous_layer_cycle_interval=3)
    unscanned_cfg, unscanned_decoder, _ = self._build(6, inhomogeneous_layer_cycle_interval=3, scan_layers=False)

    unscanned = raiden_unscan.unscan_layers(
        nnx.state(decoder, nnx.Param),
        num_layers=cfg.num_decoder_layers,
        scan_axis=cfg.param_scan_axis,
        cycle_interval=cfg.inhomogeneous_layer_cycle_interval,
    )

    def shapes(tree):
      return {jax.tree_util.keystr(path): leaf.shape for path, leaf in jax.tree_util.tree_leaves_with_path(tree)}

    self.assertEqual(shapes(unscanned), shapes(nnx.state(unscanned_decoder, nnx.Param)))
    nnx.update(unscanned_decoder, unscanned)

    # Every loaded leaf must be exactly its block/slot slice of the scanned state:
    # slot j of repeat i is layer i * cycle + j, and the last slot is the global layer.
    axis, cycle = cfg.param_scan_axis, cfg.inhomogeneous_layer_cycle_interval
    scanned = traverse_util.flatten_dict(nnx.state(decoder, nnx.Param).to_pure_dict())
    loaded = traverse_util.flatten_dict(nnx.state(unscanned_decoder, nnx.Param).to_pure_dict())
    for key, value in loaded.items():
      idx = next((i for i, k in enumerate(key) if isinstance(k, str) and re.fullmatch(r"layers_\d+", k)), None)
      if idx is None:
        expected = scanned[key]
      else:
        repeat, slot = divmod(int(key[idx].split("_")[1]), cycle)
        sub = "global_layer" if slot == cycle - 1 else "local_layers"
        expected = np.take(np.asarray(scanned[key[:idx] + ("layers", sub) + key[idx + 1 :]]), repeat, axis=axis)
        if sub == "local_layers":
          expected = np.take(expected, slot, axis=axis)
      np.testing.assert_array_equal(np.asarray(value), expected, err_msg=str(key))

    # Scanned and unscanned forwards differ by float rounding that grows with the device count.
    np.testing.assert_allclose(
        np.asarray(self._run(unscanned_cfg, unscanned_decoder, shared_embedding)),
        np.asarray(self._run(cfg, decoder, shared_embedding)),
        rtol=1e-3,
        atol=1e-3,
    )


class TestQwen3HybridMoEQwagAmaxHoisting(unittest.TestCase):
  """Verifies pre-scan QWAG weight amax hoisting for scanned Qwen3-Next and Qwen3.5 blocks."""

  def _build_decoder(self, model_cfg, num_decoder_layers=6, cycle_interval=3, **overrides):
    cfg = _make_config(
        **{
            **model_cfg,
            "base_num_decoder_layers": num_decoder_layers,
            "inhomogeneous_layer_cycle_interval": cycle_interval,
            "scan_layers": True,
            **overrides,
        }
    )
    mesh = _make_mesh(cfg)

    def _init():
      dec = NNXDecoder(config=cfg, mesh=mesh, model_mode=MODEL_MODE_TRAIN, rngs=nnx.Rngs(params=0, dropout=1))
      emb = Embed(
          num_embeddings=cfg.vocab_size,
          num_features=cfg.emb_dim,
          dtype=cfg.dtype,
          config=cfg,
          mesh=mesh,
          rngs=nnx.Rngs(params=0),
      )
      return dec, emb

    decoder, emb = nnx.jit(_init)()
    return cfg, mesh, decoder, emb

  def _scale_distinct_expert_weights(self, decoder, scan_axis, num_blocks, num_local):
    """Multiplies each (block, slot) RoutedMoE kernel by a distinct prime so swapped scan axes cannot hide."""
    local_routed = decoder.layers.local_layers.mlp.routed_experts
    block_scales = jnp.arange(1, num_blocks + 1, dtype=jnp.float32) * 0.7 + 0.5
    slot_scales = jnp.arange(1, num_local + 1, dtype=jnp.float32) * 1.9 + 1.0
    for idx, attr in enumerate(("wi_0", "wi_1", "wo")):
      w = getattr(local_routed, attr).value
      w_lead = jnp.moveaxis(w, scan_axis, 0) if scan_axis != 0 else w
      inner_axis = scan_axis + 1 if 0 < scan_axis < w_lead.ndim - 1 else 1
      b_shape = [1] * w_lead.ndim
      b_shape[0] = num_blocks
      s_shape = [1] * w_lead.ndim
      s_shape[inner_axis] = num_local
      scaled_lead = (w_lead * block_scales.reshape(b_shape) * slot_scales.reshape(s_shape) * (1.0 + 0.3 * idx)).astype(
          w.dtype
      )
      scaled = jnp.moveaxis(scaled_lead, 0, scan_axis) if scan_axis != 0 else scaled_lead
      getattr(local_routed, attr).value = scaled

    global_routed = decoder.layers.global_layer.mlp.routed_experts
    for idx, attr in enumerate(("wi_0", "wi_1", "wo")):
      w = getattr(global_routed, attr).value
      w_lead = jnp.moveaxis(w, scan_axis, 0) if scan_axis != 0 else w
      b_shape = [1] * w_lead.ndim
      b_shape[0] = num_blocks
      scaled_lead = (w_lead * (block_scales * 2.3).reshape(b_shape) * (1.0 + 0.4 * idx)).astype(w.dtype)
      scaled = jnp.moveaxis(scaled_lead, 0, scan_axis) if scan_axis != 0 else scaled_lead
      getattr(global_routed, attr).value = scaled

  def test_qwen3_hybrid_amax_fn_guards(self):
    """Returns None when dynamic QWAG is inactive or for dense (num_experts=1) Qwen3.5; covers helper lambdas."""

    def _stub_decoder(model_cfg, **overrides):
      cfg = _make_config(
          **{
              **model_cfg,
              "base_num_decoder_layers": 4,
              "inhomogeneous_layer_cycle_interval": 2,
              "scan_layers": True,
              **overrides,
          }
      )
      dec = object.__new__(NNXDecoder)
      object.__setattr__(dec, "config", cfg)
      return dec

    # Default config has no QWAG enabled -> None.
    dec_off = _stub_decoder(_QWEN3_NEXT_CONFIG)
    self.assertIsNone(dec_off._qwen3_hybrid_moe_qwag_amax_fn())  # pylint: disable=protected-access
    self.assertIsNone(dec_off._deepseek_moe_qwag_amax_fn())  # pylint: disable=protected-access

    # Fixed (non-dynamic) calibration -> None even if moe_qwag_flag matches.
    dec_fixed = _stub_decoder(_QWEN3_NEXT_CONFIG, weight_quantization_calibration_method="fixed,-224,224")
    with mock.patch.object(nnx_decoders, "moe_qwag_flag", return_value="shard_exp_on_fsdp"):
      self.assertIsNone(dec_fixed._qwen3_hybrid_moe_qwag_amax_fn())  # pylint: disable=protected-access

    # Dense Qwen3.5 (num_experts=1) -> None even when dynamic QWAG flag is set.
    dec_dense = _stub_decoder(
        _QWEN3_5_CONFIG,
        num_experts=1,
        weight_quantization_calibration_method="absmax",
    )
    with mock.patch.object(nnx_decoders, "moe_qwag_flag", return_value="shard_exp_on_fsdp"):
      self.assertIsNone(dec_dense._qwen3_hybrid_moe_qwag_amax_fn())  # pylint: disable=protected-access

    # Dynamic QWAG active -> DeepSeek amax fn computes expected shapes on synthetic weights, and Qwen3 hybrid
    # amax fn with cycle_interval=1 (no local_layers) returns (None, global_amax).
    dec_dyn = _stub_decoder(
        _QWEN3_5_CONFIG,
        base_num_decoder_layers=2,
        inhomogeneous_layer_cycle_interval=1,
        base_mlp_dim=_QWEN3_5_CONFIG["base_moe_mlp_dim"],
        weight_quantization_calibration_method="absmax",
        moe_weight_quantization_granularity="per_expert_channel",
    )
    routed_params = {
        "wi_0": jnp.ones((2, 4, 4, 8), dtype=jnp.float32),
        "wi_1": jnp.ones((2, 4, 4, 8), dtype=jnp.float32),
        "wo": jnp.ones((2, 4, 8, 4), dtype=jnp.float32),
    }
    expected_shapes = ((2, 4, 1, 8), (2, 4, 1, 8), (2, 4, 1, 4))
    with mock.patch.object(nnx_decoders, "moe_qwag_flag", return_value="shard_exp_on_fsdp"):
      ds_amax_fn = dec_dyn._deepseek_moe_qwag_amax_fn()  # pylint: disable=protected-access
      self.assertIsNotNone(ds_amax_fn)
      ds_amax = ds_amax_fn({"DeepSeekMoeBlock_0": {"MoeBlock_0": routed_params}})
      self.assertEqual(tuple(a.shape for a in ds_amax), expected_shapes)

      amax_fn = dec_dyn._qwen3_hybrid_moe_qwag_amax_fn()  # pylint: disable=protected-access
      self.assertIsNotNone(amax_fn)
      local_amax, global_amax = amax_fn({"global_layer": {"mlp": {"routed_experts": routed_params}}})
      self.assertIsNone(local_amax)
      self.assertIsNotNone(global_amax)
      self.assertEqual(tuple(a.shape for a in global_amax), expected_shapes)
      self.assertEqual(amax_fn({}), (None, None))

  def _assert_hoisted_amax_fwd_bwd_parity(
      self,
      model_cfg,
      scan_axis,
      granularity,
      use_forced_routing,
      *,
      remat_policy: str = "none",
      stub_attention: bool = False,
  ):
    """Checks bit-exact forward and backward parity between hoisted and unhoisted dynamic QWAG amax."""
    orig_routed_call = moe.RoutedMoE.__call__
    num_layers, cycle = 8, 4  # 2 blocks x (3 local + 1 global) so num_blocks (2) != num_local (3).
    num_blocks, num_local = num_layers // cycle, cycle - 1
    cfg, _, decoder, shared_embedding = self._build_decoder(
        model_cfg,
        num_decoder_layers=num_layers,
        cycle_interval=cycle,
        param_scan_axis=scan_axis,
        weight_quantization_calibration_method="absmax",
        moe_weight_quantization_granularity=granularity,
        remat_policy=remat_policy,
    )
    self._scale_distinct_expert_weights(decoder, scan_axis, num_blocks, num_local)

    batch = cfg.global_batch_size_to_train_on
    seq = cfg.max_target_length
    ids = jax.random.randint(jax.random.PRNGKey(3), (batch, seq), 0, cfg.vocab_size)
    segment_ids = jnp.full((batch, seq), DECODING_ACTIVE_SEQUENCE_INDICATOR)
    positions = jnp.broadcast_to(jnp.arange(seq)[None], (batch, seq))
    forced_routing = None
    if use_forced_routing:
      forced_routing = jax.random.randint(
          jax.random.PRNGKey(5), (batch, seq, num_layers, cfg.num_experts_per_tok), 0, cfg.num_experts
      )

    expected_e = cfg.num_experts if granularity == "per_expert_channel" else 1
    expected_shapes = (
        (expected_e, 1, cfg.moe_mlp_dim),
        (expected_e, 1, cfg.moe_mlp_dim),
        (expected_e, 1, cfg.emb_dim),
    )

    # Verify scanned local/global weight amax shapes directly before executing the scan.
    with mock.patch.object(nnx_decoders, "moe_qwag_flag", return_value="shard_exp_on_fsdp"):
      amax_fn = decoder._qwen3_hybrid_moe_qwag_amax_fn()  # pylint: disable=protected-access
      self.assertIsNotNone(amax_fn)
    graphdef, params, rest = nnx.split(decoder, nnx.Param, ...)
    _, layer_params, _ = nnx.split(decoder.layers, nnx.Param, ...)
    moved_layer_params = (
        jax.tree.map(lambda x: jnp.moveaxis(x, scan_axis, 0) if x.ndim > scan_axis else x, layer_params)
        if scan_axis != 0
        else layer_params
    )
    local_amax, global_amax = amax_fn(moved_layer_params)
    for a, exp_tail in zip(local_amax, expected_shapes, strict=True):
      self.assertEqual(a.shape, (num_blocks, num_local, *exp_tail))
    for a, exp_tail in zip(global_amax, expected_shapes, strict=True):
      self.assertEqual(a.shape, (num_blocks, *exp_tail))

    def run_fwd_bwd(hoist: bool):
      seen_amax = []

      def spy_routed_call(routed_self, inputs, *args, moe_qwag_weight_amax=None, **kwargs):
        seen_amax.append(None if moe_qwag_weight_amax is None else tuple(a.shape for a in moe_qwag_weight_amax))
        out, lb_loss, extra = orig_routed_call(
            routed_self, inputs, *args, moe_qwag_weight_amax=moe_qwag_weight_amax, **kwargs
        )
        # Mix the amax values into `out` so any wrong layer/block/expert/channel slice alters both logits and grads.
        if moe_qwag_weight_amax is None:
          amax_tuple = quantizations.qwag_weight_amax(
              (routed_self.wi_0.value, routed_self.wi_1.value, routed_self.wo.value),
              routed_self.dtype,
              granularity,
          )
        else:
          amax_tuple = moe_qwag_weight_amax
        w0_a, w1_a, wo_a = amax_tuple
        # Dot against per-channel weights to preserve sensitivity to every (expert, channel) entry.
        tag = (
            jnp.sum(w0_a * jnp.arange(1, w0_a.size + 1, dtype=w0_a.dtype).reshape(w0_a.shape))
            + jnp.sum(w1_a * jnp.arange(1, w1_a.size + 1, dtype=w1_a.dtype).reshape(w1_a.shape))
            + jnp.sum(wo_a * jnp.arange(1, wo_a.size + 1, dtype=wo_a.dtype).reshape(wo_a.shape))
        )
        return out + 1e-4 * jax.lax.stop_gradient(tag).astype(out.dtype), lb_loss, extra

      def loss_fn(p):
        dec = nnx.merge(graphdef, p, rest)
        logits, _, _ = dec(
            shared_embedding,
            ids,
            decoder_positions=positions,
            decoder_segment_ids=segment_ids,
            deterministic=True,
            model_mode=MODEL_MODE_TRAIN,
            forced_routed_experts=forced_routing,
        )
        return jnp.sum(logits**2), logits

      qwag_ret = "shard_exp_on_fsdp" if hoist else None
      with contextlib.ExitStack() as stack:
        stack.enter_context(mock.patch.object(nnx_decoders, "moe_qwag_flag", return_value=qwag_ret))
        stack.enter_context(mock.patch.object(moe.RoutedMoE, "__call__", spy_routed_call))
        if stub_attention:

          def _stub_attn(_self, hidden_states, *args, **kwargs):
            del args, kwargs
            return hidden_states, None

          stack.enter_context(mock.patch.object(qwen3.Qwen3NextGatedDeltaNet, "__call__", _stub_attn))
          stack.enter_context(mock.patch.object(qwen3.Qwen3NextFullAttention, "__call__", _stub_attn))
        (loss, logits), grads = jax.jit(jax.value_and_grad(loss_fn, has_aux=True))(params)
      return loss, logits, grads, seen_amax

    ref_loss, ref_logits, ref_grads, ref_seen = run_fwd_bwd(hoist=False)
    opt_loss, opt_logits, opt_grads, opt_seen = run_fwd_bwd(hoist=True)

    # Two inner traced calls inside Qwen3NextScannableBlock: local_layers scan + global_layer scan.
    self.assertEqual(ref_seen, [None, None])
    self.assertEqual(opt_seen, [expected_shapes, expected_shapes])
    np.testing.assert_array_equal(np.asarray(opt_loss), np.asarray(ref_loss))
    np.testing.assert_array_equal(np.asarray(opt_logits), np.asarray(ref_logits))
    for (path_r, leaf_r), (path_o, leaf_o) in zip(ref_grads.flat_state(), opt_grads.flat_state(), strict=True):
      self.assertEqual(path_r, path_o)
      np.testing.assert_array_equal(
          np.asarray(leaf_o.value), np.asarray(leaf_r.value), err_msg=f"grad mismatch at {path_r}"
      )

  # Scheduled only: the fast PR test below covers axis-1 moveaxis, per_expert_channel, forced routing,
  # remat, and Qwen3_5DecoderLayer._apply_mlp; these cross-product variants also exercise full attention/GDN.
  @pytest.mark.scheduled_only
  def test_qwen3_next_hoisted_amax_axis0_per_expert_channel(self):
    self._assert_hoisted_amax_fwd_bwd_parity(_QWEN3_NEXT_CONFIG, 0, "per_expert_channel", False)

  @pytest.mark.scheduled_only
  def test_qwen3_next_hoisted_amax_axis1_per_expert_channel(self):
    self._assert_hoisted_amax_fwd_bwd_parity(_QWEN3_NEXT_CONFIG, 1, "per_expert_channel", False)

  @pytest.mark.scheduled_only
  def test_qwen3_5_hoisted_amax_axis0_per_channel_with_forced_routing(self):
    self._assert_hoisted_amax_fwd_bwd_parity(_QWEN3_5_CONFIG, 0, "per_channel", True)

  @pytest.mark.scheduled_only
  def test_qwen3_5_hoisted_amax_axis1_per_expert_channel(self):
    self._assert_hoisted_amax_fwd_bwd_parity(_QWEN3_5_CONFIG, 1, "per_expert_channel", False)

  def test_qwen3_5_hoisted_amax_axis1_per_expert_channel_with_forced_routing(self):
    self._assert_hoisted_amax_fwd_bwd_parity(
        _QWEN3_5_CONFIG,
        1,
        "per_expert_channel",
        True,
        remat_policy="minimal",
        stub_attention=True,
    )

  def test_scannable_block_direct_hoisted_vs_unhoisted_with_forced_routing_combos(self):
    """Covers Qwen3_5ScannableBlock direct calls for all 4 (routing, amax) combos under jax.jit."""
    orig_call = moe.RoutedMoE.__call__

    def _make_recorder(orig_fn, out_list):
      def _spy(routed_self, inputs, *args, moe_qwag_weight_amax=None, **kwargs):
        out_list.append(moe_qwag_weight_amax is not None)
        return orig_fn(routed_self, inputs, *args, moe_qwag_weight_amax=moe_qwag_weight_amax, **kwargs)

      return _spy

    cfg = _make_config(**{**_QWEN3_5_CONFIG, "inhomogeneous_layer_cycle_interval": 3, "param_scan_axis": 0})
    mesh = _make_mesh(cfg)
    block = nnx.jit(
        lambda: qwen3_5.Qwen3_5ScannableBlock(config=cfg, mesh=mesh, model_mode=MODEL_MODE_TRAIN, rngs=nnx.Rngs(0))
    )()
    x = jax.random.normal(jax.random.PRNGKey(1), (1, cfg.max_target_length, cfg.emb_dim), dtype=jnp.float32)
    positions = jnp.arange(cfg.max_target_length)[None, :]
    segment_ids = jnp.ones((1, cfg.max_target_length), dtype=jnp.int32)
    routing = jax.random.randint(
        jax.random.PRNGKey(2),
        (block.num_of_layers, 1, cfg.max_target_length, cfg.num_experts_per_tok),
        0,
        cfg.num_experts,
    )
    _, local_p, _ = nnx.split(block.local_layers, nnx.Param, ...)
    local_amax = moe.scanned_qwag_weight_amax(
        local_p["mlp"]["routed_experts"], cfg.dtype, "per_expert_channel", layer_axis=0
    )
    _, global_p, _ = nnx.split(block.global_layer, nnx.Param, ...)
    global_routed = global_p["mlp"]["routed_experts"]
    global_amax = quantizations.qwag_weight_amax(
        (global_routed["wi_0"].get_value(), global_routed["wi_1"].get_value(), global_routed["wo"].get_value()),
        cfg.dtype,
        "per_expert_channel",
    )

    def _stub_attn(_self, hidden_states, *args, **kwargs):
      del args, kwargs
      return hidden_states, None

    graphdef, state = nnx.split(block)
    for use_routing in (False, True):
      r_arg = routing if use_routing else None
      seen = []
      with (
          mock.patch.object(moe.RoutedMoE, "__call__", _make_recorder(orig_call, seen)),
          mock.patch.object(qwen3.Qwen3NextGatedDeltaNet, "__call__", _stub_attn),
          mock.patch.object(qwen3.Qwen3NextFullAttention, "__call__", _stub_attn),
      ):
        ref = jax.jit(
            lambda st, h, r: nnx.merge(graphdef, st)(
                h, segment_ids, positions, True, MODEL_MODE_TRAIN, forced_routed_experts=r
            )
        )(state, x, r_arg)
        opt = jax.jit(
            lambda st, h, r, amax: nnx.merge(graphdef, st)(
                h,
                segment_ids,
                positions,
                True,
                MODEL_MODE_TRAIN,
                forced_routed_experts=r,
                moe_qwag_weight_amax=amax,
            )
        )(state, x, r_arg, (local_amax, global_amax))
      self.assertEqual(seen, [False, False, True, True])
      np.testing.assert_array_equal(np.asarray(opt), np.asarray(ref))


_GPT_OSS_CONFIG = {
    "run_name": "gpt_oss_nnx_decoder_test",
    "model_name": "gpt-oss-20b",
    "max_target_length": 8,
    "base_emb_dim": 64,
    # A cycle of 2 over 4 layers gives two scanned blocks, the fewest that can mix up caches across blocks.
    "base_num_decoder_layers": 4,
    "base_num_query_heads": 4,
    "base_num_kv_heads": 2,
    "head_dim": 16,
    "base_mlp_dim": 64,
    "base_moe_mlp_dim": 64,
    "num_experts": 4,
    "num_experts_per_tok": 2,
    "vocab_size": 32,
    # With the TPU kernels off the sparse path lowers to ragged_dot, which runs on CPU.
    "sparse_matmul": True,
    "megablox": False,
    "use_tokamax_gmm": False,
    "dtype": "float32",
    "weight_dtype": "float32",
}


class TestNNXDecoderGptOssKvCaches(unittest.TestCase):
  """Every GPT-OSS decoder layer must get its own vLLM KV cache and hand back its update.

  vLLM serves the model with one externally-managed KV cache per decoder layer and keeps the caches the decoder
  returns. Scanned, one scan iteration runs a block of two layers, so passing the flat list straight through gave
  block i only ``kv_caches[i]``: the block's second layer attended without a cache, the layers dropped their updates
  under scan_layers, and decoding a scanned checkpoint with vLLM produced gibberish.
  """

  def _forward_with_kv_caches(self, scan_layers):
    """Runs one forward pass with a distinct cache per layer; returns the config and the caches handed back."""
    cfg = _make_config(**{**_GPT_OSS_CONFIG, "scan_layers": scan_layers})
    mesh = _make_mesh(cfg)
    decoder = NNXDecoder(config=cfg, mesh=mesh, model_mode=MODEL_MODE_TRAIN, rngs=nnx.Rngs(params=0, dropout=1))
    shared_embedding = Embed(
        num_embeddings=cfg.vocab_size,
        num_features=cfg.emb_dim,
        dtype=cfg.dtype,
        config=cfg,
        mesh=mesh,
        rngs=nnx.Rngs(params=0),
    )
    batch = cfg.global_batch_size_to_train_on
    seq = cfg.max_target_length
    ids = jax.random.randint(jax.random.PRNGKey(0), (batch, seq), 0, cfg.vocab_size)
    segment_ids = jnp.full((batch, seq), DECODING_ACTIVE_SEQUENCE_INDICATOR)
    positions = jnp.broadcast_to(jnp.arange(seq)[None], (batch, seq))
    kv_caches = [jnp.full((2,), 10.0 * i) for i in range(cfg.num_decoder_layers)]
    original_call = Attention.__call__

    def bump_returned_kv_cache(attention, *args, **kwargs):
      # Outside vLLM serving the attention passes its cache through; the bump stands in for vLLM's update.
      out, kv_cache = original_call(attention, *args, **kwargs)
      return out, None if kv_cache is None else kv_cache + 1

    # Jitted so the decoder is not dispatched op by op. The decoder writes each layer's update back into the
    # list it is handed, so returning that list carries the write-backs (or their absence) out of the trace.
    @nnx.jit
    def forward(decoder, shared_embedding, kv_caches):
      """Runs one jitted decoder forward pass and returns the updated KV caches."""
      decoder(
          shared_embedding,
          ids,
          decoder_positions=positions,
          decoder_segment_ids=segment_ids,
          deterministic=True,
          model_mode=MODEL_MODE_TRAIN,
          kv_caches=kv_caches,
      )
      return kv_caches

    with mock.patch.object(Attention, "__call__", bump_returned_kv_cache):
      kv_caches = forward(decoder, shared_embedding, kv_caches)
    return cfg, kv_caches

  def test_each_layer_updates_its_own_kv_cache(self):
    for scan_layers in (False, True):
      with self.subTest(scan_layers=scan_layers):
        cfg, kv_caches = self._forward_with_kv_caches(scan_layers)

        self.assertEqual(cfg.inhomogeneous_layer_cycle_interval, 2)
        self.assertEqual(len(kv_caches), cfg.num_decoder_layers)
        for i, kv_cache in enumerate(kv_caches):
          self.assertIsNotNone(kv_cache, f"layer {i}'s KV cache update was dropped")
          # Bumped exactly once, by its own layer.
          np.testing.assert_array_equal(np.asarray(kv_cache), np.full((2,), 10.0 * i + 1), err_msg=f"layer {i}")


class TestNNXDecoderDeepseekAndGemma4(unittest.TestCase):
  """Tests for Deepseek and Gemma4 specific decoder logic."""

  def setUp(self):
    super().setUp()
    self.cfg = _make_config()
    self.mesh = _make_mesh(self.cfg)
    self.rng = jax.random.PRNGKey(0)
    self.rngs = nnx.Rngs(params=0, dropout=1)

  def _make_token_inputs(self, cfg):
    batch = cfg.global_batch_size_to_train_on
    seq_len = cfg.max_target_length
    ids = jax.random.randint(self.rng, (batch, seq_len), 0, cfg.vocab_size)
    segment_ids = jnp.full((batch, seq_len), DECODING_ACTIVE_SEQUENCE_INDICATOR)
    positions = jnp.broadcast_to(jnp.arange(seq_len)[None], (batch, seq_len))
    return ids, segment_ids, positions

  def _make_shared_embedding(self, cfg):
    return Embed(
        num_embeddings=cfg.vocab_size,
        num_features=cfg.emb_dim,
        dtype=cfg.dtype,
        embedding_init=nn.initializers.normal(stddev=1.0),
        config=cfg,
        mesh=self.mesh,
        rngs=self.rngs,
    )

  def test_gemma_scan_layers_equivalence(self):
    # Test that scan_layers=True and scan_layers=False produce identical logits
    # even when bidirectional_mask is provided, proving kwargs are not dropped.
    cfg_base = {
        "run_name": "gemma3_scan_equiv_test",
        "decoder_block": "gemma3",
        "model_name": "gemma3-4b",
        "num_decoder_layers": 2,
        "base_emb_dim": 128,
        "base_num_query_heads": 4,
        "base_num_kv_heads": 4,
        "base_mlp_dim": 256,
        "hidden_size_per_layer_input": 128,
        "vocab_size_per_layer_input": 256,
        "vocab_size": 256,
        "max_target_length": 64,
        "per_device_batch_size": 1.0,
    }

    cfg_scanned = _make_config(scan_layers=True, **cfg_base)
    cfg_unscanned = _make_config(scan_layers=False, **cfg_base)

    # Use identical RNGs to guarantee the same parameter initialization
    rngs_scanned = nnx.Rngs(params=0, dropout=1)
    rngs_unscanned = nnx.Rngs(params=0, dropout=1)

    decoder_scanned = NNXDecoder(config=cfg_scanned, mesh=self.mesh, model_mode=MODEL_MODE_TRAIN, rngs=rngs_scanned)
    decoder_unscanned = NNXDecoder(config=cfg_unscanned, mesh=self.mesh, model_mode=MODEL_MODE_TRAIN, rngs=rngs_unscanned)

    ids, segment_ids, positions = self._make_token_inputs(cfg_scanned)
    shared_embedding = self._make_shared_embedding(cfg_scanned)

    # Provide a mock bidirectional_mask to trigger the code path that dropped the kwarg
    batch = cfg_scanned.global_batch_size_to_train_on
    seq_len = cfg_scanned.max_target_length
    bidirectional_mask = jax.random.normal(self.rng, (batch, seq_len)) > 0
    mm_input = MultimodalInput(bidirectional_mask=bidirectional_mask)

    # Jitted to avoid op-by-op dispatch; `mm_input` is a pytree, so the mask is traced like the other inputs.
    @nnx.jit
    def forward(decoder, emb, ids, positions, segment_ids, mm_input):
      """Runs one jitted decoder forward pass with multimodal inputs."""
      logits, _, _ = decoder(
          emb,
          ids,
          positions,
          decoder_segment_ids=segment_ids,
          deterministic=True,
          model_mode=MODEL_MODE_TRAIN,
          multimodal_input=mm_input,
      )
      return logits

    logits_scanned = forward(decoder_scanned, shared_embedding, ids, positions, segment_ids, mm_input)
    logits_unscanned = forward(decoder_unscanned, shared_embedding, ids, positions, segment_ids, mm_input)

    np.testing.assert_allclose(logits_scanned, logits_unscanned, atol=1e-4, rtol=1e-4)

  def test_gemma_scan_layers_kv_cache_updated(self):
    # Test that scan_layers=True correctly forwards kv_caches to _apply_layers_sequentially.
    # Patching/inspecting the private _apply_gemma3_scanned_blocks is intentional here.
    # pylint: disable=protected-access
    cfg = _make_config(
        run_name="gemma3_scan_kv_test",
        decoder_block="gemma3",
        model_name="gemma3-4b",
        scan_layers=True,
        num_decoder_layers=2,
        base_emb_dim=128,
        base_num_query_heads=4,
        base_num_kv_heads=4,
        base_mlp_dim=256,
        hidden_size_per_layer_input=128,
        vocab_size_per_layer_input=256,
        vocab_size=256,
        max_target_length=64,
        per_device_batch_size=1.0,
    )

    decoder = NNXDecoder(config=cfg, mesh=self.mesh, model_mode=MODEL_MODE_PREFILL, rngs=self.rngs)
    ids, segment_ids, positions = self._make_token_inputs(cfg)
    shared_embedding = self._make_shared_embedding(cfg)

    decoder._apply_gemma3_scanned_blocks = MagicMock(return_value=jnp.zeros((1, 1)))

    mock_kv_caches = [jnp.zeros((1, 1)) for _ in range(cfg.num_decoder_layers)]

    _ = decoder(
        shared_embedding,
        ids,
        positions,
        decoder_segment_ids=segment_ids,
        deterministic=True,
        model_mode=MODEL_MODE_PREFILL,
        kv_caches=mock_kv_caches,
    )

    # Verify that _apply_gemma3_scanned_blocks was called with the kv_caches
    self.assertTrue(decoder._apply_gemma3_scanned_blocks.called)
    call_kwargs = decoder._apply_gemma3_scanned_blocks.call_args[1]
    self.assertIn("kv_caches", call_kwargs)
    self.assertEqual(call_kwargs["kv_caches"], mock_kv_caches)

  def test_gemma4_scanned_layers(self):
    """Test NNXDecoder with gemma4 block and scan_layers=True."""
    cfg = _make_config(
        decoder_block="gemma4",
        scan_layers=True,
        num_decoder_layers=3,  # Not a multiple of the pattern length (which is usually larger) to test remainder logic
        vocab_size=256,
    )
    decoder = NNXDecoder(
        config=cfg,
        mesh=self.mesh,
        model_mode=MODEL_MODE_TRAIN,
        rngs=self.rngs,
    )
    shared_embedding = self._make_shared_embedding(cfg)
    ids, segment_ids, positions = self._make_token_inputs(cfg)

    logits, _, _ = decoder(
        shared_embedding,
        ids,
        positions,
        decoder_segment_ids=segment_ids,
        deterministic=True,
        model_mode=MODEL_MODE_TRAIN,
    )
    self.assertEqual(
        logits.shape,
        (cfg.global_batch_size_to_train_on, cfg.max_target_length, cfg.vocab_size),
    )

  def test_gemma4_block_external_kv_cache_matches_scanned_path(self):
    """External-kv-cache path must numerically match the scanned (kv=None) path.

    Guards the real stacked-parameter slice/re-stack in
    ``Gemma4ScannableBlock._forward_with_external_kv_cache`` (``nnx.split`` of the
    scanned local stack, ``param_scan_axis`` moveaxis, per-layer merge, re-stack,
    ``nnx.update``) against the ``jax.lax.scan`` path. The mock-based
    ``TestGemma4ScannableBlock`` tests cover call ordering / cache collection but
    use trivial params, so they never exercise the real stacked-param mechanics.

    Uses ``model_mode=TRAIN`` with ``dot_product`` attention: attention then
    ignores the external caches (passing them straight through), so both paths
    compute the same forward and only the loop mechanism (scan vs static unroll)
    differs -- any mismatch is a slice/re-stack bug.
    """
    cfg = _make_config(
        decoder_block="gemma4",
        scan_layers=True,
        num_decoder_layers=len(gemma4.GEMMA4_ATTENTION_PATTERN),  # exactly one full 5-local + 1-global block
        base_emb_dim=128,
        base_num_query_heads=4,
        base_num_kv_heads=4,
        # float32 + high matmul precision so the two paths agree to tight tolerance;
        # the paths are mathematically identical, so any bf16-level rounding drift
        # between scan and static-unroll compilation would only mask a real bug.
        dtype="float32",
        weight_dtype="float32",
        matmul_precision="highest",
    )
    mesh = _make_mesh(cfg)

    def make_block():
      # Same seed => identical params in both blocks, so any output difference is
      # attributable to the scan-vs-unroll code path, not initialization.
      return gemma4.Gemma4ScannableBlock(
          config=cfg,
          mesh=mesh,
          model_mode=MODEL_MODE_TRAIN,
          quant=None,
          num_of_layers=len(gemma4.GEMMA4_ATTENTION_PATTERN),
          remat_policy_fn=None,
          apply_internal_remat=False,
          rngs=nnx.Rngs(params=0),
      )

    batch = cfg.global_batch_size_to_train_on
    seq = cfg.max_target_length
    inputs = jax.random.normal(self.rng, (batch, seq, cfg.emb_dim), dtype=cfg.dtype)
    segment_ids = jnp.full((batch, seq), DECODING_ACTIVE_SEQUENCE_INDICATOR)
    positions = jnp.broadcast_to(jnp.arange(seq)[None], (batch, seq))
    call_kwargs = {
        "decoder_segment_ids": segment_ids,
        "decoder_positions": positions,
        "deterministic": True,
        "model_mode": MODEL_MODE_TRAIN,
    }

    # Jitted rather than eager so neither loop mechanism is dispatched op by op; both paths still compile
    # separately, so a slice/re-stack bug in the static unroll still shows up as a mismatch.
    # Scanned path (kv_cache=None); scan_layers=True => returns (y, None).
    y_scanned, _ = nnx.jit(lambda block, x: block(x, **call_kwargs))(make_block(), inputs)

    # External-kv path: one cache per layer, ordered local[0..4] then global.
    num_layers = len(gemma4.GEMMA4_ATTENTION_PATTERN)
    external_kv = tuple(jnp.zeros((batch, seq), dtype=cfg.dtype) for _ in range(num_layers))
    y_external, updated_kvs = nnx.jit(lambda block, x, kv: block(x, **call_kwargs, kv_cache=kv))(
        make_block(), inputs, external_kv
    )

    self.assertEqual(y_external.shape, inputs.shape)
    self.assertEqual(len(updated_kvs), num_layers)
    np.testing.assert_allclose(y_external, y_scanned, rtol=1e-4, atol=1e-4)

  def test_gemma4_decoder_layer_sharding_by_shard_mode(self):
    """Under ShardMode.AUTO, Gemma4 decoder layers must leave out_sharding as None."""
    # pylint: disable=protected-access
    for shard_mode, expect_none in ((ShardMode.AUTO, True), (ShardMode.EXPLICIT, False)):
      cfg_gemma4 = _make_config(
          decoder_block="gemma4",
          shard_mode=shard_mode.value,
      )
      layer = gemma4.Gemma4DecoderLayer(
          config=cfg_gemma4,
          mesh=self.mesh,
          model_mode=MODEL_MODE_TRAIN,
          rngs=nnx.Rngs(params=0),
      )
      cfg_small = _make_config(
          decoder_block="gemma4_small",
          model_name="gemma4-e2b",
          hidden_size_per_layer_input=64,
          vocab_size_per_layer_input=256,
          shard_mode=shard_mode.value,
      )
      small_layer = gemma4_small.Gemma4SmallDecoderLayer(
          config=cfg_small,
          mesh=self.mesh,
          model_mode=MODEL_MODE_TRAIN,
          rngs=nnx.Rngs(params=0),
      )
      if expect_none:
        self.assertIsNone(layer.out_sharding)
        self.assertIsNone(layer.mlp_intermediate_sharding)
        self.assertIs(layer._maybe_shard_with_logical, gemma4.with_logical_constraint)
        self.assertIsNone(small_layer.out_sharding)
        self.assertIsNone(small_layer.mlp_intermediate_sharding)
        self.assertIsNone(small_layer.ple_sharding)
        self.assertIs(small_layer._maybe_shard_with_logical, gemma4_small.with_logical_constraint)
      else:
        self.assertIsNotNone(layer.out_sharding)
        self.assertIsNotNone(layer.mlp_intermediate_sharding)
        self.assertIsNotNone(small_layer.out_sharding)
        self.assertIsNotNone(small_layer.mlp_intermediate_sharding)
        self.assertIsNotNone(small_layer.ple_sharding)

  def test_deepseek_unscanned_engram_layers(self):
    """Unscanned DeepSeek passes global layer_idx so engram_layers are enabled and match scanned output."""

    class _TinyEngramTokenizer:
      """Minimal deterministic tokenizer stub for fast Engram unit tests."""

      pad_token_id = 0

      def __init__(self, vocab_size: int = 128):
        self._vocab_size = vocab_size

      def __len__(self) -> int:
        return self._vocab_size

      def batch_decode(self, token_lists, skip_special_tokens: bool = False):
        """Decodes token ID lists into deterministic distinct strings."""
        del skip_special_tokens
        return [f"tok_{ids[0]}" for ids in token_lists]

      def convert_ids_to_tokens(self, tid: int) -> str:
        """Maps a single token ID back to its string token."""
        return f"tok_{tid}"

    def _copy_scanned_to_unscanned(dec_scanned: NNXDecoder, dec_unscanned: NNXDecoder, cfg) -> None:
      """Copies weights from an interleaved-Engram scanned DeepSeek decoder to an unscanned decoder."""
      dec_unscanned.decoder_norm.scale.set_value(dec_scanned.decoder_norm.scale.get_value())
      if hasattr(dec_scanned, "logits_dense"):
        dec_unscanned.logits_dense.kernel.set_value(dec_scanned.logits_dense.kernel.get_value())

      scan_axis = cfg.param_scan_axis
      engram_set = set(cfg.engram_layers)

      def _copy_single(src_mod: nnx.Module, dst_mod: nnx.Module) -> None:
        """Copies all nnx.Param leaves between two unscanned layer modules."""
        src_params = dict(nnx.to_flat_state(nnx.state(src_mod, nnx.Param)))
        dst_params = dict(nnx.to_flat_state(nnx.state(dst_mod, nnx.Param)))
        self.assertEqual(set(src_params.keys()), set(dst_params.keys()))
        for path, src_var in src_params.items():
          dst_params[path].set_value(src_var.get_value())

      def _copy_slice(src_chunk: nnx.Module, local_idx: int, dst_mod: nnx.Module) -> None:
        """Slices local_idx along param_scan_axis from a scanned chunk into dst_mod."""
        src_params = dict(nnx.to_flat_state(nnx.state(src_chunk, nnx.Param)))
        dst_params = dict(nnx.to_flat_state(nnx.state(dst_mod, nnx.Param)))
        self.assertEqual(set(src_params.keys()), set(dst_params.keys()))
        for path, src_var in src_params.items():
          dst_params[path].set_value(jnp.take(src_var.get_value(), local_idx, axis=scan_axis))

      def _sync_region(prefix: str, start_idx: int, end_idx: int, unscanned_offset: int) -> None:
        """Syncs either dense_layers or moe_layers across Engram and non-Engram chunks."""
        cur = start_idx
        while cur < end_idx:
          if cur in engram_set:
            src_layer = getattr(dec_scanned, f"{prefix}_engram_{cur}")
            dst_layer = getattr(dec_unscanned, f"{prefix}_{cur - unscanned_offset}")
            _copy_single(src_layer, dst_layer)
            cur += 1
          else:
            next_engrams = [idx for idx in engram_set if idx > cur]
            next_boundary = min(end_idx, *next_engrams) if next_engrams else end_idx
            src_chunk = getattr(dec_scanned, f"{prefix}_{cur}_{next_boundary - 1}")
            for global_idx in range(cur, next_boundary):
              dst_layer = getattr(dec_unscanned, f"{prefix}_{global_idx - unscanned_offset}")
              _copy_slice(src_chunk, global_idx - cur, dst_layer)
            cur = next_boundary

      _sync_region("dense_layers", 0, cfg.first_num_dense_layers, 0)
      _sync_region("moe_layers", cfg.first_num_dense_layers, cfg.num_decoder_layers, cfg.first_num_dense_layers)

    common_overrides = {
        "run_name": "deepseek_unscanned_engram_test",
        "model_name": "deepseek-custom",
        "decoder_block": "deepseek",
        "use_indexer": False,
        "first_num_dense_layers": 2,
        "base_num_decoder_layers": 4,
        "num_decoder_layers": 4,
        "base_emb_dim": 16,
        "base_mlp_dim": 32,
        "base_moe_mlp_dim": 16,
        "base_num_query_heads": 2,
        "base_num_kv_heads": 2,
        "head_dim": 8,
        "q_lora_rank": 8,
        "kv_lora_rank": 8,
        "qk_nope_head_dim": 4,
        "qk_rope_head_dim": 4,
        "v_head_dim": 8,
        "vocab_size": 128,
        "mhc_expansion_rate": 2,
        "attention": "dot_product",
        "per_device_batch_size": 1.0,
        "max_target_length": 8,
        "max_prefill_predict_length": 4,
        "engram_layers": [1, 2],
        "engram_num_heads": 2,
        "engram_head_dim": 4,
        "engram_vocab_bases": [64, 64],
        "engram_max_ngram_size": 3,
        "engram_kernel_size": 2,
        "num_experts": 4,
        "num_experts_per_tok": 2,
        "shared_experts": 1,
        "sparse_matmul": False,
        "capacity_factor": -1.0,
        "megablox": False,
        "dtype": "float32",
        "weight_dtype": "float32",
        "matmul_precision": "highest",
        "remat_policy": "none",
        "tokenizer_path": "dummy",
        "hf_access_token": "dummy",
    }

    with patch("transformers.AutoTokenizer.from_pretrained", return_value=_TinyEngramTokenizer(128)):
      cfg_unscanned = _make_config(scan_layers=False, **common_overrides)
      cfg_scanned = _make_config(scan_layers=True, **common_overrides)
      mesh = _make_mesh(cfg_unscanned)

      with jax.set_mesh(mesh), nn_partitioning.axis_rules(cfg_unscanned.logical_axis_rules):
        dec_unscanned = NNXDecoder(
            config=cfg_unscanned,
            mesh=mesh,
            model_mode=MODEL_MODE_TRAIN,
            rngs=nnx.Rngs(params=0, dropout=1),
        )
        dec_scanned = NNXDecoder(
            config=cfg_scanned,
            mesh=mesh,
            model_mode=MODEL_MODE_TRAIN,
            rngs=nnx.Rngs(params=0, dropout=1),
        )
        shared_embedding = Embed(
            num_embeddings=cfg_unscanned.vocab_size,
            num_features=cfg_unscanned.emb_dim,
            dtype=cfg_unscanned.dtype,
            embedding_init=nn.initializers.normal(stddev=1.0),
            config=cfg_unscanned,
            mesh=mesh,
            rngs=nnx.Rngs(params=2),
        )

        # 1) Exactly layers 1 (dense) and 2 (MoE) have Engram enabled; 0 and 3 have it disabled.
        expected_engram = {0: False, 1: True, 2: True, 3: False}
        for global_idx in range(cfg_unscanned.num_decoder_layers):
          if global_idx < cfg_unscanned.first_num_dense_layers:
            layer = getattr(dec_unscanned, f"dense_layers_{global_idx}")
          else:
            layer = getattr(dec_unscanned, f"moe_layers_{global_idx - cfg_unscanned.first_num_dense_layers}")
          self.assertEqual(layer.layer_idx, global_idx)
          self.assertEqual(bool(layer.is_engram_enabled), expected_engram[global_idx])
          if expected_engram[global_idx]:
            self.assertIsNotNone(layer.engram)
          else:
            self.assertIsNone(layer.engram)

        # Populate non-zero ShortConv kernels before syncing weights so temporal conv is exercised too.
        for seed_offset, attr in ((1, "dense_layers_engram_1"), (2, "moe_layers_engram_2")):
          conv_kernel = getattr(dec_scanned, attr).engram.short_conv.conv.kernel
          conv_kernel.set_value(
              jax.random.normal(jax.random.PRNGKey(100 + seed_offset), conv_kernel.get_value().shape, jnp.float32)
          )
        _copy_scanned_to_unscanned(dec_scanned, dec_unscanned, cfg_scanned)

        ids, segment_ids, positions = self._make_token_inputs(cfg_unscanned)

        def _forward(decoder_mod, token_ids, input_embeddings=None):
          """Runs a jitted train-mode forward pass on decoder_mod."""
          graphdef, state = nnx.split((decoder_mod, shared_embedding))

          @jax.jit
          def _run_pure(st, toks, in_emb):
            """Runs merged decoder and embedding in train mode."""
            dec, emb = nnx.merge(graphdef, st)
            logits_out, hidden_out, _ = dec(
                emb,
                toks,
                positions,
                decoder_segment_ids=segment_ids,
                deterministic=True,
                model_mode=MODEL_MODE_TRAIN,
                decoder_input_embeddings=in_emb,
            )
            return logits_out, hidden_out

          return _run_pure(state, token_ids, input_embeddings)

        # 2) Train-mode forward pass with decoder_input_tokens runs and produces finite outputs.
        logits_unscanned, hidden_unscanned = _forward(dec_unscanned, ids)
        batch = cfg_unscanned.global_batch_size_to_train_on
        seq_len = cfg_unscanned.max_target_length
        self.assertEqual(logits_unscanned.shape, (batch, seq_len, cfg_unscanned.vocab_size))
        self.assertEqual(hidden_unscanned.shape, (batch, seq_len, cfg_unscanned.emb_dim))
        self.assertTrue(bool(jnp.all(jnp.isfinite(logits_unscanned))))
        self.assertTrue(bool(jnp.all(jnp.isfinite(hidden_unscanned))))

        # Confirm decoder_input_tokens reaches unscanned Engram layers when input embeddings are held fixed.
        fixed_embeddings = shared_embedding(ids, model_mode=MODEL_MODE_TRAIN)
        alt_ids = (ids + 7) % cfg_unscanned.vocab_size
        logits_alt_tokens, _ = _forward(dec_unscanned, alt_ids, input_embeddings=fixed_embeddings)
        self.assertFalse(np.allclose(np.asarray(logits_unscanned), np.asarray(logits_alt_tokens)))

        # 3) Output matches the scan_layers=True model with identical weights.
        logits_scanned, hidden_scanned = _forward(dec_scanned, ids)
        np.testing.assert_allclose(np.asarray(logits_unscanned), np.asarray(logits_scanned), rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(np.asarray(hidden_unscanned), np.asarray(hidden_scanned), rtol=1e-5, atol=1e-5)


class TestGemma4SmallNNXDecoder(unittest.TestCase):
  """Unit tests for Gemma4 Small NNXDecoder to improve code coverage."""

  @classmethod
  def tearDownClass(cls):
    if hasattr(cls, "_cached_gemma4_small"):
      delattr(cls, "_cached_gemma4_small")
    super().tearDownClass()

  def _get_decoder_and_inputs(self):
    """Returns cached (cfg, decoder, shared_embedding, ids, segment_ids, positions)."""
    cached = getattr(self.__class__, "_cached_gemma4_small", None)
    if cached is None:
      cfg = pyconfig.initialize(
          [
              None,
              get_test_config_path(),
              "run_name=gemma4_small_test",
              "decoder_block=gemma4_small",
              "model_name=gemma4-e2b",
              "scan_layers=False",
              "attention=dot_product",
              "remat_policy=none",
              "num_decoder_layers=3",
              "num_kv_shared_layers=1",
              "base_emb_dim=128",
              "base_num_query_heads=4",
              "base_num_kv_heads=4",
              "base_mlp_dim=256",
              "dtype=float32",
              "weight_dtype=float32",
              "hidden_size_per_layer_input=128",
              "vocab_size_per_layer_input=256",
              "vocab_size=256",
              "max_target_length=128",
              "per_device_batch_size=1.0",
          ],
          override_model_config=True,
      )

      devices = np.array(jax.devices())
      num_devices = len(devices)
      mesh_shape = [1] * len(cfg.mesh_axes)
      mesh_shape[cfg.mesh_axes.index("data")] = num_devices
      mesh = Mesh(devices.reshape(mesh_shape), cfg.mesh_axes)

      rngs = nnx.Rngs(params=0, dropout=1)
      decoder = NNXDecoder(
          config=cfg,
          mesh=mesh,
          model_mode=MODEL_MODE_TRAIN,
          rngs=rngs,
      )

      batch = cfg.global_batch_size_to_train_on
      seq_len = cfg.max_target_length
      ids = jax.random.randint(jax.random.PRNGKey(0), (batch, seq_len), 0, cfg.vocab_size)
      segment_ids = jnp.full((batch, seq_len), DECODING_ACTIVE_SEQUENCE_INDICATOR)
      positions = jnp.broadcast_to(jnp.arange(seq_len)[None], (batch, seq_len))

      shared_embedding = Embed(
          num_embeddings=cfg.vocab_size,
          num_features=cfg.emb_dim,
          dtype=cfg.dtype,
          embedding_init=jax.nn.initializers.normal(stddev=1.0),
          config=cfg,
          mesh=mesh,
          rngs=rngs,
      )
      cached = (cfg, decoder, shared_embedding, ids, segment_ids, positions)
      setattr(self.__class__, "_cached_gemma4_small", cached)
    return cached

  def test_gemma4_small_decoder(self):
    cfg, decoder, shared_embedding, ids, segment_ids, positions = self._get_decoder_and_inputs()
    graphdef, state = nnx.split((decoder, shared_embedding))

    @jax.jit
    def _run_pure(st, x_ids, x_pos, x_seg):
      """Runs a jitted train-mode forward pass on Gemma4 Small NNXDecoder."""
      dec, emb = nnx.merge(graphdef, st)
      logits_out, _, _ = dec(
          emb,
          x_ids,
          x_pos,
          decoder_segment_ids=x_seg,
          deterministic=True,
          model_mode=MODEL_MODE_TRAIN,
      )
      return logits_out

    logits = _run_pure(state, ids, positions, segment_ids)

    self.assertEqual(
        logits.shape,
        (cfg.global_batch_size_to_train_on, cfg.max_target_length, cfg.vocab_size),
    )

  def test_gemma4_small_decoder_with_mock_cache_and_ple(self):
    cfg, decoder, shared_embedding, ids, segment_ids, positions = self._get_decoder_and_inputs()

    # Mock each layer's compute_shared_kv and restore after the test
    for layer in decoder.get_layers():
      self.addCleanup(delattr, layer, "compute_shared_kv")
      layer.compute_shared_kv = MagicMock(return_value=(jnp.zeros((1, 16, 128)), jnp.zeros((1, 16, 128))))

    layer_types = gemma4_small.build_layer_types(cfg.num_decoder_layers, cfg.model_name)
    cache_index_of = gemma4_small.kv_cache_slot_map(layer_types, cfg.num_kv_shared_layers)
    max_slot = max(cache_index_of.values())
    kv_caches = [f"initial_cache_{i}" for i in range(max_slot + 1)]

    with patch(
        "maxtext.models.gemma4_small.Gemma4SmallDecoderLayer.__call__",
        return_value=(jnp.zeros((1, 16, 128)), "mock_kv_cache"),
    ):
      _, _, updated_caches = decoder(
          shared_embedding,
          ids,
          positions,
          decoder_segment_ids=segment_ids,
          deterministic=True,
          model_mode=MODEL_MODE_TRAIN,
          kv_caches=kv_caches,
      )

      # Verify that the mocked kv_caches were correctly updated
      self.assertEqual(updated_caches, ["mock_kv_cache"] * len(kv_caches))

      # Test RuntimeError branch coverage
      with self.assertRaises(RuntimeError):

        def mock_donor_idx(lyr, layer_types, num_kv_shared):
          if lyr == 2:
            return 0
          return gemma4_small.kv_donor_layer_idx(lyr, layer_types, num_kv_shared)

        with patch("maxtext.models.gemma4_small.kv_donor_layer_idx", side_effect=mock_donor_idx):
          decoder(
              shared_embedding,
              ids,
              positions,
              decoder_segment_ids=segment_ids,
              deterministic=True,
              model_mode=MODEL_MODE_TRAIN,
              kv_caches=kv_caches,
          )


class TestApplyLayersSequentiallyMetadataAxisName(unittest.TestCase):
  """Tests for metadata axis name parameterization in NNXDecoder."""

  def test_metadata_axis_name_parameterization(self):
    cfg = _make_config(param_scan_axis=0)
    mesh = _make_mesh(cfg)
    rngs = nnx.Rngs(params=0)

    decoder = NNXDecoder(
        config=cfg,
        mesh=mesh,
        model_mode=MODEL_MODE_TRAIN,
        rngs=rngs,
    )

    class DummyLayer(nnx.Module):
      """A dummy NNX module for testing."""

      def __init__(self):
        self.p = nnx.Param(jax.numpy.zeros((2,)))

      def __call__(self, x, **kwargs):
        return x + self.p.value, None

    # Manually create a stacked layer using NNX scan
    stacked_layers = nnx.vmap(DummyLayer, in_axes=(), out_axes=0, axis_size=2)()

    x_in = jax.numpy.zeros((2,))

    # We mock maxtext_utils_nnx.nnx_add_and_sync_scan_axis to ensure the custom name is passed
    original_add_scan_axis = maxtext_utils_nnx.nnx_add_and_sync_scan_axis
    mock_add_scan_axis = MagicMock(side_effect=original_add_scan_axis)
    maxtext_utils_nnx.nnx_add_and_sync_scan_axis = mock_add_scan_axis

    try:
      # Use a custom metadata_axis_name
      custom_axis_name = "custom_scanned_blocks"
      # pylint: disable=protected-access
      _, _, _ = decoder._apply_layers_sequentially(
          layers=stacked_layers,
          x_in=x_in,
          length=2,
          metadata_axis_name=custom_axis_name,
      )

      # Verify that the custom axis name was indeed passed down
      found_custom_name = False
      for call_args in mock_add_scan_axis.call_args_list:
        if call_args[0][1] == custom_axis_name:
          found_custom_name = True
          break

      self.assertTrue(
          found_custom_name,
          "The custom metadata_axis_name was not passed to nnx_add_and_sync_scan_axis!",
      )
    finally:
      maxtext_utils_nnx.nnx_add_and_sync_scan_axis = original_add_scan_axis


class TestNNXDecoderFP8WeightOnly(unittest.TestCase):
  """Tests for NNXDecoder with FP8 weight-only storage and dynamic dequantization."""

  def setUp(self):
    super().setUp()
    self.cfg = _make_config(
        weight_dtype="float8_e4m3fn",
        dtype="bfloat16",
        unquantized_modules=["token_embedder", "logits_dense"],
    )
    self.mesh = _make_mesh(self.cfg)
    self.rngs = nnx.Rngs(params=0, dropout=1)
    self.decoder = NNXDecoder(
        config=self.cfg,
        mesh=self.mesh,
        rngs=self.rngs,
    )
    self.shared_embedding = Embed(
        num_embeddings=self.cfg.vocab_size,
        num_features=self.cfg.emb_dim,
        dtype=self.cfg.dtype,
        embedding_init=jax.nn.initializers.normal(stddev=1.0),
        config=self.cfg,
        mesh=self.mesh,
        rngs=self.rngs,
    )

  def test_fp8_weights_and_unquantized_layers(self):
    """Verifies that dense linear weights are FP8 while embedding and norms are BF16."""
    layer_0 = self.decoder.layers_0
    self.assertEqual(layer_0.self_attention.query.kernel[...].dtype, jnp.float8_e4m3fn)
    self.assertIsNotNone(layer_0.self_attention.query.kernel_scale)
    self.assertEqual(layer_0.mlp.wi_0.kernel[...].dtype, jnp.float8_e4m3fn)
    self.assertEqual(self.shared_embedding.embedding[...].dtype, jnp.bfloat16)
    self.assertEqual(self.decoder.decoder_norm.scale[...].dtype, jnp.bfloat16)

  def test_fp8_forward_pass_execution(self):
    """Verifies that an end-to-end forward pass with dynamic FP8 dequantization executes and produces valid logits."""
    cfg = self.cfg
    batch = cfg.global_batch_size_to_train_on
    seq_len = cfg.max_target_length
    ids = jax.random.randint(jax.random.PRNGKey(0), (batch, seq_len), 0, cfg.vocab_size)
    segment_ids = jnp.full((batch, seq_len), DECODING_ACTIVE_SEQUENCE_INDICATOR)
    positions = jnp.broadcast_to(jnp.arange(seq_len)[None], (batch, seq_len))

    logits, hidden_state, _ = self.decoder(
        self.shared_embedding,
        ids,
        positions,
        decoder_segment_ids=segment_ids,
        deterministic=True,
        model_mode=MODEL_MODE_TRAIN,
    )

    self.assertEqual(logits.shape, (batch, seq_len, cfg.vocab_size))
    self.assertEqual(hidden_state.shape, (batch, seq_len, cfg.emb_dim))
    self.assertTrue(jnp.all(jnp.isfinite(logits)))


class _StatefulQwen3_5DecoderLayer(nnx.Module):
  """Stand-in Qwen3.5 sub-layer that exposes the cache and metadata it receives."""

  def __init__(self, *, is_full_attention_layer, **unused_kwargs):
    self.increment = 10 if is_full_attention_layer else 1
    self.call_count = nnx.Intermediate(jnp.array(0, dtype=jnp.int32))
    self.received_kv_cache = nnx.Intermediate(jnp.array(False))
    self.received_attention_metadata = nnx.Intermediate(jnp.array(False))
    # The metadata itself when a test passes an array (to tell the sub-layers' entries apart), else -1.
    self.received_attention_metadata_value = nnx.Intermediate(jnp.array(-1, dtype=jnp.int32))

  def __call__(self, inputs, *unused_args, kv_cache=None, attention_metadata=None, **unused_kwargs):
    self.call_count.value += 1
    self.received_kv_cache.value = jnp.array(kv_cache is not None)
    self.received_attention_metadata.value = jnp.array(attention_metadata is not None)
    if isinstance(attention_metadata, jax.Array):
      self.received_attention_metadata_value.value = attention_metadata.astype(jnp.int32)
    output = inputs + self.increment
    if kv_cache is None:
      return output
    return output, kv_cache + self.increment


class Qwen3_5ScannableBlockKVCacheTest(unittest.TestCase):
  """Qwen3.5 must thread vLLM's externally-managed KV caches through its block.

  Qwen3_5ScannableBlock reuses Qwen3NextScannableBlock, whose external-cache path
  unrolls the stacked local layers and then runs the global layer. The sub-layers
  are swapped for stand-ins, which keeps the test on CPU and focused on the cache
  plumbing rather than on building a real MoE block.
  """

  CYCLE = 4

  def setUp(self):
    super().setUp()
    self.config = SimpleNamespace(
        inhomogeneous_layer_cycle_interval=self.CYCLE,
        param_scan_axis=1,
        remat_policy="none",
        moe_ring_pipeline_mode="none",
        scan_layers=True,
        shard_mode=ShardMode.AUTO,
    )

  def _make_block(self):
    with mock.patch.object(qwen3_5, "Qwen3_5DecoderLayer", _StatefulQwen3_5DecoderLayer):
      return qwen3_5.Qwen3_5ScannableBlock(
          config=self.config,
          mesh=None,
          model_mode=MODEL_MODE_AUTOREGRESSIVE,
          rngs=nnx.Rngs(0),
      )

  def _call(self, block, **kwargs):
    return block(
        jnp.zeros((1, 1, 1)),
        decoder_segment_ids=None,
        decoder_positions=None,
        deterministic=True,
        model_mode=MODEL_MODE_AUTOREGRESSIVE,
        **kwargs,
    )

  @pytest.mark.cpu_only
  def test_each_sublayer_gets_its_own_cache_and_updates_are_returned(self):
    block = self._make_block()
    kv_cache = tuple(jnp.array(i) for i in range(self.CYCLE))

    output, updated = self._call(block, kv_cache=kv_cache, attention_metadata=object())

    # Every sub-layer ran exactly once: three local layers (+1 each), then the global one (+10).
    np.testing.assert_array_equal(output, jnp.full((1, 1, 1), 13))
    np.testing.assert_array_equal(jnp.stack(updated), jnp.array([1, 2, 3, 13]))
    np.testing.assert_array_equal(block.local_layers.call_count.value, jnp.ones(self.CYCLE - 1, dtype=jnp.int32))
    np.testing.assert_array_equal(block.global_layer.call_count.value, 1)
    # attention_metadata must reach the sub-layers; without it the attention
    # kernel cannot address vLLM's paged cache.
    np.testing.assert_array_equal(
        block.local_layers.received_attention_metadata.value, jnp.ones(self.CYCLE - 1, dtype=jnp.bool_)
    )
    np.testing.assert_array_equal(block.global_layer.received_attention_metadata.value, True)

  @pytest.mark.cpu_only
  def test_training_path_returns_none_and_passes_no_cache(self):
    block = self._make_block()

    output, updated = self._call(block)

    np.testing.assert_array_equal(output, jnp.full((1, 1, 1), 13))
    self.assertIsNone(updated)
    np.testing.assert_array_equal(block.local_layers.received_kv_cache.value, jnp.zeros(self.CYCLE - 1, dtype=jnp.bool_))
    np.testing.assert_array_equal(block.global_layer.received_kv_cache.value, False)

  @pytest.mark.cpu_only
  def test_shorter_cache_does_not_index_out_of_range(self):
    block = self._make_block()

    _, updated = self._call(block, kv_cache=(jnp.array(0),))

    self.assertEqual(len(updated), self.CYCLE)
    np.testing.assert_array_equal(updated[0], 1)
    self.assertEqual(updated[1:], (None,) * (self.CYCLE - 1))

  @pytest.mark.cpu_only
  def test_each_sublayer_gets_its_own_attention_metadata(self):
    """A per-sub-layer metadata tuple must reach the sub-layers in block order, like the caches.

    vLLM's hybrid metadata is per KV-cache group, so sub-layers of one block can
    need different entries; handing every sub-layer the same one would point
    some of them at another group's block tables.
    """
    block = self._make_block()
    kv_cache = tuple(jnp.array(i) for i in range(self.CYCLE))
    attention_metadata = tuple(jnp.array(100 + i) for i in range(self.CYCLE))

    self._call(block, kv_cache=kv_cache, attention_metadata=attention_metadata)

    np.testing.assert_array_equal(
        block.local_layers.received_attention_metadata_value.value, jnp.arange(100, 100 + self.CYCLE - 1)
    )
    np.testing.assert_array_equal(block.global_layer.received_attention_metadata_value.value, 100 + self.CYCLE - 1)

  @pytest.mark.cpu_only
  def test_rejects_per_layer_attention_metadata_dict(self):
    """A dict keyed by global layer cannot be resolved by sub-layers that do not know their global index."""
    block = self._make_block()
    kv_cache = tuple(jnp.array(i) for i in range(self.CYCLE))
    attention_metadata = {f"layer.{i}": jnp.array(i) for i in range(self.CYCLE)}

    with self.assertRaisesRegex(NotImplementedError, "cannot be resolved inside a scanned block"):
      self._call(block, kv_cache=kv_cache, attention_metadata=attention_metadata)

  @pytest.mark.cpu_only
  def test_rejects_per_sub_layer_attention_metadata_without_external_caches(self):
    """Only the external-cache path unrolls the sub-layers; the scans cannot vary metadata per sub-layer."""
    block = self._make_block()
    attention_metadata = tuple(jnp.array(i) for i in range(self.CYCLE))

    with self.assertRaisesRegex(NotImplementedError, "externally-managed kv caches"):
      self._call(block, attention_metadata=attention_metadata)

  @pytest.mark.cpu_only
  def test_rejects_per_sub_layer_attention_metadata_of_the_wrong_length(self):
    """A tuple not covering every sub-layer would leave some sub-layer without its entry."""
    block = self._make_block()
    kv_cache = tuple(jnp.array(i) for i in range(self.CYCLE))
    attention_metadata = tuple(jnp.array(i) for i in range(self.CYCLE - 1))

    with self.assertRaisesRegex(ValueError, "one entry per sub-layer"):
      self._call(block, kv_cache=kv_cache, attention_metadata=attention_metadata)

  @pytest.mark.cpu_only
  def test_flat_per_layer_caches_survive_the_per_block_round_trip(self):
    """vLLM hands over one cache per layer; the scan runs over 4-layer blocks."""
    num_layers = 8
    scan_length = num_layers // self.CYCLE
    kv_caches = [jnp.array(i) for i in range(num_layers)]

    grouped = maxtext_utils.prepare_kv_caches_for_scan(kv_caches, scan_length, self.CYCLE, stack=False)
    self.assertEqual([[int(kv) for kv in group] for group in grouped], [[0, 1, 2, 3], [4, 5, 6, 7]])

    # Mimic _apply_layers_sequentially replacing each block entry with the
    # tuple the block returned.
    block = self._make_block()
    for block_idx in range(scan_length):
      _, grouped[block_idx] = self._call(block, kv_cache=grouped[block_idx])

    maxtext_utils.update_kv_caches_after_scan(kv_caches, grouped, scan_length, self.CYCLE, stacked=False)

    self.assertEqual(
        [int(kv) for kv in kv_caches],
        [i + (10 if i % self.CYCLE == self.CYCLE - 1 else 1) for i in range(num_layers)],
    )


class ScannedCycleLayerCountTest(unittest.TestCase):
  """A scanned decoder with a repeating layer cycle needs a whole number of cycles."""

  def _build(self, num_layers):
    cfg = _make_config(
        model_name="olmo3-7b-pt",
        scan_layers=True,
        base_num_decoder_layers=num_layers,
        head_dim=64,
        vocab_size=256,
    )
    mesh = maxtext_utils.get_mesh_from_config(cfg)
    return model_creation_utils.create_nnx_abstract_model(cfg, mesh)

  def test_partial_cycle_is_rejected(self):
    # olmo3 repeats a 4-layer cycle; 6 layers used to build 4 and drop the rest.
    with self.assertRaisesRegex(ValueError, "must be a multiple of inhomogeneous_layer_cycle_interval"):
      self._build(6)

  def test_fewer_layers_than_one_cycle_is_rejected(self):
    with self.assertRaisesRegex(ValueError, "must be a multiple of inhomogeneous_layer_cycle_interval"):
      self._build(2)

  def test_whole_cycles_build(self):
    self._build(8)


class TestNNXDecoderPrefetching(unittest.TestCase):
  """Unit and integration tests for FSDP weight prefetching (`prefetch_fsdp_weights`)."""

  def setUp(self):
    super().setUp()
    # The CPU test mesh has a single device, so no FSDP axis spans more than one device. Force the
    # prefetch path so that these tests exercise it.
    patcher = mock.patch.object(fsdp_prefetch, "mesh_uses_fsdp", return_value=True)
    patcher.start()
    self.addCleanup(patcher.stop)
    self.cfg = _make_config(scan_layers=True, prefetch_fsdp_weights=True, num_decoder_layers=3)
    self.mesh = _make_mesh(self.cfg)
    self.rng = jax.random.PRNGKey(0)
    self.rngs = nnx.Rngs(params=0, dropout=1)

  def _make_token_inputs(self):
    batch = self.cfg.global_batch_size_to_train_on
    seq_len = self.cfg.max_target_length
    ids = jax.random.randint(self.rng, (batch, seq_len), 0, self.cfg.vocab_size)
    segment_ids = jnp.full((batch, seq_len), DECODING_ACTIVE_SEQUENCE_INDICATOR)
    positions = jnp.broadcast_to(jnp.arange(seq_len)[None], (batch, seq_len))
    return ids, segment_ids, positions

  def _get_sharded_params_and_state(self, decoder, with_fsdp=False, use_partition_specs=False):
    """Splits decoder and applies NamedSharding with partition specs to parameters."""
    nnx.pop(decoder, nnx.RngState, nnx.RngCount)
    graphdef, params, state = nnx.split(decoder, nnx.Param, ...)

    def _shard_arr(arr):
      if isinstance(arr, jax.Array):
        if with_fsdp and arr.ndim >= 2:
          fsdp_size = self.mesh.shape.get("fsdp", 1)
          data_size = self.mesh.shape.get("data", 1)
          axis_0 = "fsdp" if arr.shape[0] % fsdp_size == 0 else None
          axis_1 = "data" if arr.ndim > 2 and arr.shape[1] % data_size == 0 else None
          spec = PartitionSpec(axis_0, axis_1)
        else:
          spec = PartitionSpec()
        if use_partition_specs:
          # Directly return the array with sharding attribute set as PartitionSpec string/spec for testing
          return jax.lax.with_sharding_constraint(arr, NamedSharding(self.mesh, spec))
        return jax.lax.with_sharding_constraint(arr, NamedSharding(self.mesh, spec))
      return arr

    params = jax.tree.map(_shard_arr, params)
    return graphdef, params, state

  def test_prefetch_forward_pass_no_grad(self):
    """Exercises _custom_vjp_prefetch_pipeline outside autodiff (is_fwd=False)."""
    decoder = NNXDecoder(config=self.cfg, mesh=self.mesh, model_mode=MODEL_MODE_TRAIN, rngs=self.rngs)
    shared_emb = Embed(
        num_embeddings=self.cfg.vocab_size,
        num_features=self.cfg.emb_dim,
        dtype=self.cfg.dtype,
        embedding_init=nn.initializers.normal(stddev=1.0),
        config=self.cfg,
        mesh=self.mesh,
        rngs=self.rngs,
    )
    ids, segment_ids, positions = self._make_token_inputs()
    graphdef, params, state = self._get_sharded_params_and_state(decoder, with_fsdp=False)
    m = nnx.merge(graphdef, params, state)
    logits, _, kv = m(
        shared_emb,
        ids,
        positions,
        decoder_segment_ids=segment_ids,
        deterministic=True,
        model_mode=MODEL_MODE_TRAIN,
    )
    self.assertEqual(
        logits.shape,
        (
            self.cfg.global_batch_size_to_train_on,
            self.cfg.max_target_length,
            self.cfg.vocab_size,
        ),
    )
    self.assertIsNone(kv)

  def test_prefetch_value_and_grad(self):
    """Exercises _custom_vjp_prefetch_pipeline_fwd and _custom_vjp_prefetch_pipeline_bwd."""
    decoder = NNXDecoder(config=self.cfg, mesh=self.mesh, model_mode=MODEL_MODE_TRAIN, rngs=self.rngs)
    shared_emb = Embed(
        num_embeddings=self.cfg.vocab_size,
        num_features=self.cfg.emb_dim,
        dtype=self.cfg.dtype,
        embedding_init=nn.initializers.normal(stddev=1.0),
        config=self.cfg,
        mesh=self.mesh,
        rngs=self.rngs,
    )
    ids, segment_ids, positions = self._make_token_inputs()
    graphdef, params, state = self._get_sharded_params_and_state(decoder, with_fsdp=False)

    # pylint: disable=too-many-positional-arguments
    def loss_fn(p, s, emb, token_ids, pos, seg_ids):
      m = nnx.merge(graphdef, p, s)
      out_logits, _, _ = m(
          emb,
          token_ids,
          pos,
          decoder_segment_ids=seg_ids,
          deterministic=True,
          model_mode=MODEL_MODE_TRAIN,
      )
      return jnp.sum(out_logits**2)

    loss_val, (grad_params, grad_emb) = jax.value_and_grad(loss_fn, argnums=(0, 2))(
        params, state, shared_emb, ids, positions, segment_ids
    )
    self.assertTrue(jnp.isfinite(loss_val))
    self.assertIsNotNone(grad_params)
    self.assertIsNotNone(grad_emb)

  def test_prefetch_sharding_hints_and_fsdp_spec(self):
    """Exercises PartitionSpec stripping, NamedSharding branches, and reduce-scatter collective helpers."""
    decoder = NNXDecoder(config=self.cfg, mesh=self.mesh, model_mode=MODEL_MODE_TRAIN, rngs=self.rngs)
    shared_emb = Embed(
        num_embeddings=self.cfg.vocab_size,
        num_features=self.cfg.emb_dim,
        dtype=self.cfg.dtype,
        embedding_init=nn.initializers.normal(stddev=1.0),
        config=self.cfg,
        mesh=self.mesh,
        rngs=self.rngs,
    )
    ids, segment_ids, positions = self._make_token_inputs()
    graphdef, params_sharded, state = self._get_sharded_params_and_state(decoder, with_fsdp=True)

    def loss_fn(p, s):
      m = nnx.merge(graphdef, p, s)
      out_logits, _, _ = m(
          shared_emb,
          ids,
          positions,
          decoder_segment_ids=segment_ids,
          deterministic=True,
          model_mode=MODEL_MODE_TRAIN,
      )
      return jnp.sum(out_logits)

    loss_val, grad_params = jax.value_and_grad(loss_fn)(params_sharded, state)
    self.assertTrue(jnp.isfinite(loss_val))
    self.assertIsNotNone(grad_params)

  def test_prefetch_tuple_and_nontuple_layer_output(self):
    """Exercises layer output unpacking branches for tuple and non-tuple return types in fwd and bwd."""
    decoder = NNXDecoder(config=self.cfg, mesh=self.mesh, model_mode=MODEL_MODE_TRAIN, rngs=self.rngs)
    shared_emb = Embed(
        num_embeddings=self.cfg.vocab_size,
        num_features=self.cfg.emb_dim,
        dtype=self.cfg.dtype,
        embedding_init=nn.initializers.normal(stddev=1.0),
        config=self.cfg,
        mesh=self.mesh,
        rngs=self.rngs,
    )
    ids, segment_ids, positions = self._make_token_inputs()
    graphdef, params, state = self._get_sharded_params_and_state(decoder, with_fsdp=False)

    with unittest.mock.patch.object(
        NNXDecoderLayer,
        "__call__",
        return_value=jnp.zeros(
            (
                self.cfg.global_batch_size_to_train_on,
                self.cfg.max_target_length,
                self.cfg.emb_dim,
            )
        ),
    ):

      def loss_fn(p, s):
        m = nnx.merge(graphdef, p, s)
        out_logits, _, _ = m(
            shared_emb,
            ids,
            positions,
            decoder_segment_ids=segment_ids,
            deterministic=True,
            model_mode=MODEL_MODE_TRAIN,
        )
        return jnp.sum(out_logits)

      loss_val, grad_params = jax.value_and_grad(loss_fn)(params, state)
      self.assertTrue(jnp.isfinite(loss_val))
      self.assertIsNotNone(grad_params)

  def test_prefetch_zero_length(self):
    """Exercises length == 0 fast return inside _apply_layers_sequentially_prefetch."""
    decoder = NNXDecoder(config=self.cfg, mesh=self.mesh, model_mode=MODEL_MODE_TRAIN, rngs=self.rngs)
    hidden = jnp.zeros(
        (
            self.cfg.global_batch_size_to_train_on,
            self.cfg.max_target_length,
            self.cfg.emb_dim,
        )
    )
    # pylint: disable=protected-access
    out, _, kv = decoder._apply_layers_sequentially_prefetch(decoder.layers, hidden, length=0)
    self.assertEqual(out.shape, hidden.shape)
    self.assertIsNone(kv)

  def test_prefetch_unnamed_sharding_and_none_specs(self):
    """Exercises non-NamedSharding branches and None specs inside prefetch pipeline fwd/bwd helpers."""
    # 1) Exercise non-NamedSharding branches by mocking getattr for 'sharding' attribute on params
    rngs1 = nnx.Rngs(params=0, dropout=1)
    cfg_auto = _make_config(
        scan_layers=True,
        prefetch_fsdp_weights=True,
        num_decoder_layers=2,
        shard_mode="auto",
    )
    decoder = NNXDecoder(config=cfg_auto, mesh=self.mesh, model_mode=MODEL_MODE_TRAIN, rngs=rngs1)
    shared_emb = Embed(
        num_embeddings=cfg_auto.vocab_size,
        num_features=cfg_auto.emb_dim,
        dtype=cfg_auto.dtype,
        embedding_init=nn.initializers.normal(stddev=1.0),
        config=cfg_auto,
        mesh=self.mesh,
        rngs=rngs1,
    )
    ids, segment_ids, positions = self._make_token_inputs()
    nnx.pop(decoder, nnx.RngState, nnx.RngCount)
    graphdef, params, state = nnx.split(decoder, nnx.Param, ...)

    s_dev = NamedSharding(self.mesh, PartitionSpec())
    orig_getattr = getattr

    def _mock_getattr(obj, name, default=None):
      if name == "sharding":
        return s_dev
      return orig_getattr(obj, name, default)

    def loss_fn(p, s):
      m = nnx.merge(graphdef, p, s)
      out_logits, _, _ = m(
          shared_emb,
          ids,
          positions,
          decoder_segment_ids=segment_ids,
          deterministic=True,
          model_mode=MODEL_MODE_TRAIN,
      )
      return jnp.sum(out_logits)

    with unittest.mock.patch.object(fsdp_prefetch, "getattr", side_effect=_mock_getattr, create=True):
      loss_val, grad_params = jax.value_and_grad(loss_fn)(params, state)
    self.assertTrue(jnp.isfinite(loss_val))
    self.assertIsNotNone(grad_params)

    # 2) Exercise shard_mode='auto' branches with explicit NamedSharding and PartitionSpec
    rngs2 = nnx.Rngs(params=0, dropout=1)
    cfg_auto_pspec = _make_config(
        scan_layers=True,
        prefetch_fsdp_weights=True,
        num_decoder_layers=2,
        shard_mode="auto",
    )
    decoder_pspec = NNXDecoder(
        config=cfg_auto_pspec,
        mesh=self.mesh,
        model_mode=MODEL_MODE_TRAIN,
        rngs=rngs2,
    )
    shared_emb_pspec = Embed(
        num_embeddings=cfg_auto_pspec.vocab_size,
        num_features=cfg_auto_pspec.emb_dim,
        dtype=cfg_auto_pspec.dtype,
        embedding_init=nn.initializers.normal(stddev=1.0),
        config=cfg_auto_pspec,
        mesh=self.mesh,
        rngs=rngs2,
    )
    nnx.pop(decoder_pspec, nnx.RngState, nnx.RngCount)
    graphdef_pspec, params_pspec, state_pspec = nnx.split(decoder_pspec, nnx.Param, ...)

    def _to_named_sharding_pspec(arr):
      if isinstance(arr, jax.Array):
        return jax.lax.with_sharding_constraint(
            arr,
            jax.sharding.NamedSharding(self.mesh, jax.sharding.PartitionSpec()),
        )
      return arr

    params_pspec = jax.tree.map(_to_named_sharding_pspec, params_pspec)

    def loss_fn_pspec(p, s):
      m = nnx.merge(graphdef_pspec, p, s)
      out_logits, _, _ = m(
          shared_emb_pspec,
          ids,
          positions,
          decoder_segment_ids=segment_ids,
          deterministic=True,
          model_mode=MODEL_MODE_TRAIN,
      )
      return jnp.sum(out_logits)

    loss_val_pspec, grad_params_pspec = jax.value_and_grad(loss_fn_pspec)(params_pspec, state_pspec)
    self.assertTrue(jnp.isfinite(loss_val_pspec))
    self.assertIsNotNone(grad_params_pspec)

  def test_prefetch_with_param_scan_axis_nonzero(self):
    """Exercises param_scan_axis != 0 inside _apply_layers_sequentially_prefetch."""
    cfg_scan_1 = _make_config(
        scan_layers=True,
        prefetch_fsdp_weights=True,
        num_decoder_layers=2,
        param_scan_axis=1,
    )
    decoder = NNXDecoder(
        config=cfg_scan_1,
        mesh=self.mesh,
        model_mode=MODEL_MODE_TRAIN,
        rngs=self.rngs,
    )
    shared_emb = Embed(
        num_embeddings=cfg_scan_1.vocab_size,
        num_features=cfg_scan_1.emb_dim,
        dtype=cfg_scan_1.dtype,
        embedding_init=nn.initializers.normal(stddev=1.0),
        config=cfg_scan_1,
        mesh=self.mesh,
        rngs=self.rngs,
    )
    ids, segment_ids, positions = self._make_token_inputs()
    graphdef, params, state = self._get_sharded_params_and_state(decoder, with_fsdp=False)

    def loss_fn(p, s):
      m = nnx.merge(graphdef, p, s)
      out_logits, _, _ = m(
          shared_emb,
          ids,
          positions,
          decoder_segment_ids=segment_ids,
          deterministic=True,
          model_mode=MODEL_MODE_TRAIN,
      )
      return jnp.sum(out_logits)

    loss_val, grad_params = jax.value_and_grad(loss_fn)(params, state)
    self.assertTrue(jnp.isfinite(loss_val))
    self.assertIsNotNone(grad_params)

  def test_prefetch_skipped_without_fsdp(self):
    """Without FSDP sharding there is nothing to prefetch, so the regular scan is used."""
    decoder = NNXDecoder(config=self.cfg, mesh=self.mesh, model_mode=MODEL_MODE_TRAIN, rngs=self.rngs)
    hidden = jnp.zeros((self.cfg.global_batch_size_to_train_on, self.cfg.max_target_length, self.cfg.emb_dim))
    with (
        mock.patch.object(fsdp_prefetch, "mesh_uses_fsdp", return_value=False),
        mock.patch.object(NNXDecoder, "_apply_layers_sequentially_prefetch") as prefetch,
        mock.patch.object(nnx_decoders.max_logging, "info") as log_info,
    ):
      # pylint: disable=protected-access
      out, _, kv = decoder._apply_layers_sequentially(decoder.layers, hidden, length=0, kv_caches_stacked=None)
    prefetch.assert_not_called()
    self.assertIn("using the regular scan", log_info.call_args[0][0])
    self.assertEqual(out.shape, hidden.shape)
    self.assertIsNone(kv)

  def test_apply_layers_sequentially_zero_length_no_prefetch(self):
    """Exercises length == 0 fast return inside _apply_layers_sequentially when prefetch_fsdp_weights is False."""
    cfg_no_prefetch = _make_config(scan_layers=True, prefetch_fsdp_weights=False, num_decoder_layers=2)
    decoder = NNXDecoder(
        config=cfg_no_prefetch,
        mesh=self.mesh,
        model_mode=MODEL_MODE_TRAIN,
        rngs=self.rngs,
    )
    hidden = jnp.zeros(
        (
            self.cfg.global_batch_size_to_train_on,
            self.cfg.max_target_length,
            self.cfg.emb_dim,
        )
    )
    # pylint: disable=protected-access
    out, _, kv = decoder._apply_layers_sequentially(decoder.layers, hidden, length=0, kv_caches_stacked=None)
    self.assertEqual(out.shape, hidden.shape)
    self.assertIsNone(kv)

  def test_prefetch_pipeline_non_array_state_leaf(self):
    """Runs value_and_grad through the prefetch pipeline with an extra non-parameter (BatchStat) state leaf."""
    cfg_auto = _make_config(
        scan_layers=True,
        prefetch_fsdp_weights=True,
        num_decoder_layers=2,
        shard_mode="auto",
    )
    decoder = NNXDecoder(config=cfg_auto, mesh=self.mesh, model_mode=MODEL_MODE_TRAIN, rngs=self.rngs)
    shared_emb = Embed(
        num_embeddings=cfg_auto.vocab_size,
        num_features=cfg_auto.emb_dim,
        dtype=cfg_auto.dtype,
        embedding_init=nn.initializers.normal(stddev=1.0),
        config=cfg_auto,
        mesh=self.mesh,
        rngs=self.rngs,
    )
    ids, segment_ids, positions = self._make_token_inputs()

    decoder.dummy = nnx.BatchStat(np.array([1.0, 2.0]))
    graphdef, params, state = self._get_sharded_params_and_state(decoder, with_fsdp=False)

    def loss_fn(p, s):
      m = nnx.merge(graphdef, p, s)
      out_logits, _, _ = m(
          shared_emb,
          ids,
          positions,
          decoder_segment_ids=segment_ids,
          deterministic=True,
          model_mode=MODEL_MODE_TRAIN,
      )
      return jnp.sum(out_logits)

    loss_val, grad_params = jax.value_and_grad(loss_fn)(params, state)
    self.assertTrue(jnp.isfinite(loss_val))
    self.assertIsNotNone(grad_params)


class TestNNXDecoderPrefetchGradParity(unittest.TestCase):
  """The prefetch pipeline must produce the same loss and gradients as the plain scanned stack."""

  def setUp(self):
    super().setUp()
    # Force the prefetch path on the single-device CPU test mesh (see TestNNXDecoderPrefetching).
    patcher = mock.patch.object(fsdp_prefetch, "mesh_uses_fsdp", return_value=True)
    patcher.start()
    self.addCleanup(patcher.stop)

  def _loss_and_grads(
      self, num_layers, prefetch, with_grads=True, *, init_bundle=None, return_init_bundle=False, **overrides
  ):
    """Returns (loss, grads w.r.t. the decoder params) of a small float32 decoder, jitted.

    With `with_grads=False` the loss is computed without differentiation and grads is None.
    When `init_bundle` is supplied (from a matching reference call), constructs the decoder's
    graphdef abstractly with `nnx.eval_shape` and reuses the already-initialized `(params, state,
    shared_emb)` so parity pairs compile weight initialization once instead of twice.
    """
    cfg_kwargs = {
        "scan_layers": True,
        "prefetch_fsdp_weights": prefetch,
        "num_decoder_layers": num_layers,
        "base_num_decoder_layers": num_layers,
        "dtype": "float32",
        "weight_dtype": "float32",
        "matmul_precision": "highest",
        "remat_policy": "full",
    }
    cfg_kwargs.update(overrides)
    cfg = _make_config(**cfg_kwargs)
    needs_multi_device = any(
        k.startswith(("ici_", "dcn_")) and k.endswith("_parallelism") and (v or 1) > 1 for k, v in overrides.items()
    )
    if needs_multi_device:
      mesh = _make_mesh(cfg)
      batch = cfg.global_batch_size_to_train_on
    else:
      # Mocked-FSDP tests run on a 1-device mesh (batch=1) to avoid 4-device CPU SPMD overhead.
      mesh = Mesh(np.asarray(jax.devices()[:1]).reshape((1,) * len(cfg.mesh_axes)), cfg.mesh_axes)
      batch = 1

    def _init():
      """Initializes the decoder and shared embedding."""
      dec = NNXDecoder(config=cfg, mesh=mesh, model_mode=MODEL_MODE_TRAIN, rngs=nnx.Rngs(params=0, dropout=1))
      emb = Embed(
          num_embeddings=cfg.vocab_size,
          num_features=cfg.emb_dim,
          dtype=cfg.dtype,
          embedding_init=nn.initializers.normal(stddev=1.0),
          config=cfg,
          mesh=mesh,
          rngs=nnx.Rngs(params=1),
      )
      return dec, emb

    if init_bundle is None:
      # Jit construction so multi-layer weight init does not dispatch op by op on CPU.
      decoder, shared_emb = nnx.jit(_init)()
      nnx.pop(decoder, nnx.RngState)
      graphdef, params, state = nnx.split(decoder, nnx.Param, ...)
    else:
      params, state, shared_emb = init_bundle
      decoder = nnx.eval_shape(
          lambda: NNXDecoder(config=cfg, mesh=mesh, model_mode=MODEL_MODE_TRAIN, rngs=nnx.Rngs(params=0, dropout=1))
      )
      nnx.pop(decoder, nnx.RngState)
      graphdef = nnx.graphdef(decoder)

    seq_len = cfg.max_target_length
    ids = jax.random.randint(jax.random.PRNGKey(0), (batch, seq_len), 0, cfg.vocab_size)
    segment_ids = jnp.full((batch, seq_len), DECODING_ACTIVE_SEQUENCE_INDICATOR)
    positions = jnp.broadcast_to(jnp.arange(seq_len)[None], (batch, seq_len))

    def loss_fn(p):
      m = nnx.merge(graphdef, p, state)
      logits, _, _ = m(
          shared_emb,
          ids,
          positions,
          decoder_segment_ids=segment_ids,
          deterministic=True,
          model_mode=MODEL_MODE_TRAIN,
      )
      return jnp.mean(logits.astype(jnp.float32) ** 2)

    if not with_grads:
      result = (jax.jit(loss_fn)(params), None)
    else:
      result = jax.jit(jax.value_and_grad(loss_fn))(params)
    if return_init_bundle:
      return result[0], result[1], (params, state, shared_emb)
    return result

  def _assert_parity(self, num_layers, **overrides):
    """Asserts the prefetch pipeline matches the plain scanned stack in loss and every gradient leaf."""
    ref_loss, ref_grads, init_bundle = self._loss_and_grads(
        num_layers, prefetch=False, return_init_bundle=True, **overrides
    )
    loss, grads = self._loss_and_grads(num_layers, prefetch=True, init_bundle=init_bundle, **overrides)
    np.testing.assert_allclose(loss, ref_loss, rtol=1e-5, atol=1e-6)
    ref_leaves, ref_def = jax.tree_util.tree_flatten(ref_grads)
    leaves, tree_def = jax.tree_util.tree_flatten(grads)
    self.assertEqual(ref_def, tree_def)
    for ref, got in zip(ref_leaves, leaves):
      self.assertEqual(ref.shape, got.shape)
      np.testing.assert_allclose(np.asarray(got), np.asarray(ref), rtol=2e-4, atol=2e-5)

  def test_grad_parity_one_layer(self):
    self._assert_parity(num_layers=1)

  def test_grad_parity_two_layers(self):
    self._assert_parity(num_layers=2)

  # Four layers on the default scan axis is not repeated: test_grad_parity_param_scan_axis_zero and
  # test_grad_parity_context_parallelism run the same 4-layer trip structure.

  def test_grad_parity_five_layers(self):
    # Also the default `remat_policy="full"` case: it saves only the layer inputs, so the pipeline must skip
    # tracing the policy's residuals altogether.
    with unittest.mock.patch.object(fsdp_prefetch.max_logging, "info") as log_info:
      self._assert_parity(num_layers=5)
    self.assertFalse(any("remat policy saves" in str(c) for c in log_info.call_args_list))

  def test_grad_parity_seven_layers(self):
    # Two or more layer pairs per loop in both passes, so the loops order their second prefetch.
    # Eight layers takes the same branches in fsdp_prefetch.
    self._assert_parity(num_layers=7)

  def test_grad_parity_param_scan_axis_zero(self):
    self._assert_parity(num_layers=4, param_scan_axis=0)

  def _assert_context_parallel_parity(self, num_layers, **overrides):
    """Parity on a 2 x 2 FSDP x context mesh: weights co-sharded over ('fsdp', 'context'), sequence over 'context'."""
    if jax.device_count() < 4:
      self.skipTest("Needs 4 devices.")
    cp_overrides = {"ici_fsdp_parallelism": 2, "ici_context_parallelism": 2, "context_parallel_load_balance": False}
    self._assert_parity(num_layers=num_layers, **{**cp_overrides, **overrides})

  def test_grad_parity_context_parallelism(self):
    self._assert_context_parallel_parity(num_layers=4)

  def test_grad_parity_context_parallelism_load_balanced(self):
    self._assert_context_parallel_parity(num_layers=5, context_parallel_load_balance=True)

  def test_grad_parity_context_parallelism_deepseek(self):
    # MLA attention and MoE layers, as in the DeepSeek-V3 recipes. `routed_bias` is off because this
    # harness cannot trace the routed-bias variable in the plain scan, with or without context parallelism.
    self._assert_context_parallel_parity(
        num_layers=4,
        model_name="deepseek3-tiny",
        first_num_dense_layers=1,
        base_emb_dim=64,
        base_num_query_heads=4,
        base_num_kv_heads=4,
        base_mlp_dim=64,
        base_moe_mlp_dim=64,
        num_experts=4,
        num_experts_per_tok=2,
        routed_bias=False,
        vocab_size=128,
        sparse_matmul=False,
        megablox=False,
    )

  def test_mlp_intermediate_sharding_preserves_context_parallelism(self):
    # Under context parallelism, MLP intermediate shardings must pair `activation_length` / `prefill_activation_length`
    # (not `*_activation_norm_length`) with `activation_mlp` so `tensor_sequence` does not conflict and drop `context`.
    cases = (
        ("deepseek", {"model_name": "deepseek3-tiny", "first_num_dense_layers": 1}),
        ("qwen3", {}),
        ("qwen2", {}),
        ("mistral", {}),
        ("simple_mlp", {}),
        ("gemma4", {}),
        (
            "gemma4_small",
            {"model_name": "gemma4-e2b", "hidden_size_per_layer_input": 64, "vocab_size_per_layer_input": 128},
        ),
        ("llama4", {"inhomogeneous_layer_cycle_interval": 2, "num_experts_per_tok": 1}),
        ("hy4", {"model_name": "hy4-preview", "inhomogeneous_layer_cycle_interval": 2}),
        ("ming", {"model_name": "ming-3.0-audio-tiny", "inhomogeneous_layer_cycle_interval": 2, "shard_mode": "auto"}),
    )
    for model_mode in (MODEL_MODE_TRAIN, MODEL_MODE_PREFILL):
      for decoder_block, extra in cases:
        with self.subTest(model_mode=model_mode, decoder_block=decoder_block):
          overrides = {
              "decoder_block": decoder_block,
              "shard_mode": "explicit",
              "ici_fsdp_parallelism": 2,
              "ici_context_parallelism": 2,
              "max_prefill_predict_length": 64,
              "max_target_length": 128,
              "base_emb_dim": 64,
              "base_num_query_heads": 4,
              "base_num_kv_heads": 4,
              "base_mlp_dim": 64,
              "base_moe_mlp_dim": 64,
              "base_num_decoder_layers": 2,
              "num_decoder_layers": 2,
              "num_experts": 4,
              "num_experts_per_tok": 2,
              "vocab_size": 128,
              **extra,
          }
          cfg = _make_config(**overrides)
          mesh_cases = (
              ({"fsdp": 2, "context": 2}, PartitionSpec("fsdp", "context", None)),
              ({"fsdp": 2, "tensor_sequence": 2}, PartitionSpec("fsdp", None, "tensor_sequence")),
              ({"fsdp": 2, "context": 2, "tensor_sequence": 2}, PartitionSpec("fsdp", "context", "tensor_sequence")),
          )
          for mesh_overrides, expected_spec in mesh_cases:
            axis_sizes = {a: 1 for a in cfg.mesh_axes} | mesh_overrides
            mesh = AbstractMesh(
                tuple(axis_sizes.values()), tuple(axis_sizes), axis_types=(AxisType.Explicit,) * len(axis_sizes)
            )
            with jax.sharding.use_abstract_mesh(mesh), nn.logical_axis_rules(cfg.logical_axis_rules):
              decoder = nnx.eval_shape(
                  lambda cfg=cfg, mesh=mesh, mode=model_mode: NNXDecoder(
                      config=cfg, mesh=mesh, model_mode=mode, rngs=nnx.Rngs(0)
                  )
              )
            checked = 0
            for _, mod in nnx.iter_modules(decoder):
              mlp_sharding = getattr(mod, "mlp_intermediate_sharding", None) or getattr(mod, "mlp_sharding", None)
              if mlp_sharding is not None:
                self.assertEqual(mlp_sharding.spec, expected_spec, type(mod).__name__)
                checked += 1
            self.assertGreater(checked, 0)

  def _assert_parity_saved_residuals(self, num_layers, **overrides):
    """Asserts parity and returns how many residuals per layer the prefetch remat policy saves."""
    with unittest.mock.patch.object(fsdp_prefetch.max_logging, "info") as log_info:
      self._assert_parity(num_layers=num_layers, **overrides)
    counts = [
        int(m.group(1))
        for c in log_info.call_args_list
        for m in [re.search(r"remat policy saves (\d+) residual", str(c))]
        if m
    ]
    self.assertTrue(counts, "the prefetch pipeline did not apply the remat policy")
    return counts[0]

  def test_grad_parity_remat_minimal(self):
    # The forward pass saves the policy's named activations and the backward pass reuses them.
    self.assertGreater(self._assert_parity_saved_residuals(num_layers=3, remat_policy="minimal"), 0)

  def test_grad_parity_remat_minimal_seven_layers(self):
    # Two or more layer pairs per loop, so saved residuals ride through both ordered unroll=2 loops.
    self.assertGreater(self._assert_parity_saved_residuals(num_layers=7, remat_policy="minimal"), 0)

  def test_grad_parity_remat_save_dot_except_mlp(self):
    self.assertGreater(self._assert_parity_saved_residuals(num_layers=5, remat_policy="save_dot_except_mlp"), 0)

  def test_grad_parity_remat_minimal_one_layer(self):
    self.assertGreater(self._assert_parity_saved_residuals(num_layers=1, remat_policy="minimal"), 0)

  def test_remat_custom_decoder_layer_input_saves_nothing_extra(self):
    # `decoder_layer_input` is the layer input under a checkpoint name; the pipeline already keeps
    # each layer's input, so the policy must not save it a second time.
    saved = self._assert_parity_saved_residuals(num_layers=4, remat_policy="custom", decoder_layer_input="device")
    self.assertEqual(saved, 0)

  def test_grad_parity_remat_custom_offload(self):
    # Offloaded residuals live in pinned host memory; they must survive the custom_vjp boundary and the
    # forward scan stacking, and be brought back for the backward pass.
    try:
      jax.devices()[0].memory("pinned_host")
    except Exception:  # pylint: disable=broad-exception-caught
      self.skipTest("backend has no pinned_host memory")
    saved = self._assert_parity_saved_residuals(num_layers=5, remat_policy="custom", mlpwo="offload", query_proj="device")
    self.assertGreater(saved, 0)

  def test_blocks_with_internal_remat_save_their_sub_layer_inputs(self):
    """A block that remats its own sub-layers is not recomputed whole before that remat runs.

    Under full remat the pipeline would otherwise keep only each block's input, so the backward
    pass would recompute the block and then, inside the block's own remat, every sub-layer again.
    Saving each sub-layer's input instead takes two residuals per Qwen3.5 block -- the local
    scan's stacked inputs and the global layer's -- and none of them may be a gathered weight.
    Qwen3.5 blocks normally prefetch one sub-layer at a time, so whole-block prefetching is forced.
    """
    model_config = {k: v for k, v in _QWEN3_5_CONFIG.items() if k != "base_num_decoder_layers"}
    with (
        unittest.mock.patch.object(fsdp_prefetch_inhomogeneous, "sublayer_stages", return_value=None),
        unittest.mock.patch.object(fsdp_prefetch.max_logging, "info") as log_info,
    ):
      self._assert_parity(num_layers=8, remat_policy="full", **model_config)
    logs = [str(c) for c in log_info.call_args_list]
    self.assertTrue(any("remat policy saves 2 residual(s) per layer" in log for log in logs), logs)
    self.assertFalse(any("shaped like gathered weights" in log for log in logs), logs)


# A tiny Qwen3.5 decoder: every scan step is a block of `inhomogeneous_layer_cycle_interval` (4)
# sub-layers mixing Gated DeltaNet and global attention, so the stack is inhomogeneous inside a block.
_QWEN3_5_TINY = {
    "model_name": "qwen3.5-35b-a3b",
    "base_emb_dim": 32,
    "base_num_query_heads": 2,
    "base_num_kv_heads": 1,
    "head_dim": 16,
    "base_mlp_dim": 32,
    "base_moe_mlp_dim": 32,
    "num_experts": 4,
    "num_experts_per_tok": 2,
    "shared_experts": 1,
    "gdn_key_head_dim": 8,
    "gdn_value_head_dim": 8,
    "gdn_num_key_heads": 2,
    "gdn_num_value_heads": 2,
    "gdn_chunk_size": 4,
    "max_target_length": 8,
    "vocab_size": 32,
    "use_mrope": False,
    "sparse_matmul": False,
    "capacity_factor": -1,
}


class TestNNXDecoderPrefetchInhomogeneous(unittest.TestCase):
  """Per-sub-layer prefetching of inhomogeneous blocks must match the plain scanned stack."""

  # Reuse the parity helper without inheriting (and re-running) TestNNXDecoderPrefetchGradParity's tests.
  _loss_and_grads = TestNNXDecoderPrefetchGradParity._loss_and_grads  # pylint: disable=protected-access

  def _assert_parity(self, num_layers, **overrides):
    """Like TestNNXDecoderPrefetchGradParity._assert_parity, with a looser gradient tolerance.

    Rematerializing the Gated DeltaNet sub-layers is not bitwise identical to the plain scan: from
    three blocks on, a few elements of the GDN `in_proj_qkvz` kernel gradient differ by up to ~4e-4
    (relative ~0.5%) in float32, by the same amount with whole-block prefetching.
    """
    ref_loss, ref_grads, init_bundle = self._loss_and_grads(
        num_layers, prefetch=False, return_init_bundle=True, **overrides
    )
    loss, grads = self._loss_and_grads(num_layers, prefetch=True, init_bundle=init_bundle, **overrides)
    np.testing.assert_allclose(loss, ref_loss, rtol=1e-5, atol=1e-6)
    ref_leaves, ref_def = jax.tree_util.tree_flatten(ref_grads)
    leaves, tree_def = jax.tree_util.tree_flatten(grads)
    self.assertEqual(ref_def, tree_def)
    for ref, got in zip(ref_leaves, leaves):
      self.assertEqual(ref.shape, got.shape)
      np.testing.assert_allclose(np.asarray(got), np.asarray(ref), rtol=1e-2, atol=1e-3)

  def setUp(self):
    super().setUp()
    # Force the prefetch path on the single-device CPU test mesh (see TestNNXDecoderPrefetching).
    patcher = mock.patch.object(fsdp_prefetch, "mesh_uses_fsdp", return_value=True)
    patcher.start()
    self.addCleanup(patcher.stop)

  def _patch_pipelines(self):
    """Wraps the per-sub-layer and whole-block prefetch pipelines to count their calls."""
    # pylint: disable=protected-access
    return (
        mock.patch.object(
            fsdp_prefetch_inhomogeneous,
            "_custom_vjp_nested_prefetch_pipeline",
            wraps=fsdp_prefetch_inhomogeneous._custom_vjp_nested_prefetch_pipeline,
        ),
        mock.patch.object(
            fsdp_prefetch,
            "_custom_vjp_prefetch_pipeline",
            wraps=fsdp_prefetch._custom_vjp_prefetch_pipeline,
        ),
    )

  def _assert_qwen3_5_parity(self, num_blocks, cycle=4, **overrides):
    """Asserts parity for `num_blocks` Qwen3.5 blocks and that sub-layers were prefetched one at a time.

    Each block has `cycle - 1` Gated DeltaNet sub-layers and one global attention sub-layer.
    """
    nested_patch, whole_patch = self._patch_pipelines()
    config = {**_QWEN3_5_TINY, "inhomogeneous_layer_cycle_interval": cycle, **overrides}
    with nested_patch as nested, whole_patch as whole_blocks:
      self._assert_parity(num_layers=num_blocks * cycle, **config)
    self.assertEqual(nested.call_count, 1)
    self.assertEqual(whole_blocks.call_count, 0)
    graphdefs, length, sizes = nested.call_args.args[0], nested.call_args.args[6], nested.call_args.args[8]
    # The Gated DeltaNet sub-layers form one scanned group, followed by the global attention sub-layer.
    self.assertEqual(len(graphdefs), 2)
    self.assertEqual(sizes, (cycle - 1, 1))
    self.assertEqual(length, num_blocks)

  def test_qwen3_5_one_block(self):
    self._assert_qwen3_5_parity(num_blocks=1)

  # Two blocks with the default cycle and policy: see test_qwen3_5_same_group_scans_unroll_by_two, which runs
  # that exact parity and also checks the unroll.

  def test_qwen3_5_three_blocks(self):
    # Odd >2 block count; scans all blocks without a peeled prologue/epilogue.
    self._assert_qwen3_5_parity(num_blocks=3)

  # Scheduled only: one_block, same_group_scans_unroll_by_two (2 blocks) and three_blocks cover block counts on PRs.
  @pytest.mark.scheduled_only
  def test_qwen3_5_four_blocks(self):
    # Two or more scanned blocks, so the scan body orders the sub-layers' prefetches.
    self._assert_qwen3_5_parity(num_blocks=4)

  def test_qwen3_5_expert_parallelism(self):
    """Per-sub-layer prefetching matches the plain scanned stack on an fsdp=2 x expert=2 mesh."""
    if jax.device_count() < 4:
      self.skipTest("Needs 4 devices for an fsdp=2 x expert=2 mesh.")
    self._assert_qwen3_5_parity(num_blocks=2, ici_fsdp_parallelism=2, ici_expert_parallelism=2)

  # Scheduled only: fsdp_prefetch_test's FsdpPrefetchInhomogeneousContextParallelTest covers per-sub-layer
  # prefetch under CP on PRs, and TestNNXDecoderPrefetchGradParity's CP tests cover the decoder wiring.
  @pytest.mark.scheduled_only
  def test_qwen3_5_context_parallelism(self):
    """Per-sub-layer prefetching matches the plain scanned stack on an fsdp=2 x context=2 mesh."""
    if jax.device_count() < 4:
      self.skipTest("Needs 4 devices for an fsdp=2 x context=2 mesh.")
    self._assert_qwen3_5_parity(
        num_blocks=2, ici_fsdp_parallelism=2, ici_context_parallelism=2, context_parallel_load_balance=False
    )

  def test_qwen3_5_sub_layer_gathers_under_expert_parallelism(self):
    """Under EP, each sub-layer weight is gathered over the FSDP axes `sharding.fsdp_axes_for_dim` picks.

    Non-routed weights (Gated DeltaNet, attention, router and shared expert) are sharded over
    ('fsdp', 'expert') on their embed dimension and get one tagged all-gather over both axes; routed
    experts keep `expert` on their expert dimension and gather only `fsdp`. The gathers are lowered on an
    abstract explicit-sharding mesh, so no devices are needed.
    """
    cfg = _make_config(
        **{
            **_QWEN3_5_TINY,
            "scan_layers": True,
            "num_decoder_layers": 8,
            "base_num_decoder_layers": 8,
            "inhomogeneous_layer_cycle_interval": 4,
        }
    )
    stages = nnx.eval_shape(
        lambda: fsdp_prefetch_inhomogeneous.sublayer_stages(
            NNXDecoder(config=cfg, mesh=_make_mesh(cfg), model_mode=MODEL_MODE_TRAIN, rngs=nnx.Rngs(0)).layers
        )
    )
    self.assertEqual(len(stages), 4)
    axis_sizes = {axis: 1 for axis in cfg.mesh_axes} | {"fsdp": 4, "expert": 2}
    mesh = AbstractMesh(tuple(axis_sizes.values()), tuple(axis_sizes), axis_types=(AxisType.Explicit,) * len(axis_sizes))

    def logical_axes(var):
      meta = var.get_metadata()
      for key in ("sharding", "out_sharding", "sharding_names"):
        axes = meta.get(key)
        if isinstance(axes, (PartitionSpec, tuple, list)) and axes:
          return tuple(a for a in axes if a != "layers")  # Drop the block scan axis.
      return None

    def lower_gather(spec, shape):
      w = jax.ShapeDtypeStruct(shape, jnp.float32, sharding=NamedSharding(mesh, spec))

      def gather(x):
        return fsdp_prefetch._apply_sharding_hint(x, mesh, ShardMode.EXPLICIT)  # pylint: disable=protected-access

      with jax.sharding.use_abstract_mesh(mesh):
        out = jax.eval_shape(gather, w)
        hlo = jax.jit(gather).trace(w).lower(lowering_platforms=("tpu",)).as_text()
      return out, [line for line in hlo.splitlines() if "stablehlo.all_gather" in line]

    checked = {"routed": 0, "co_sharded": 0}
    # The first Gated DeltaNet sub-layer and the global attention sub-layer.
    for _, params, _ in (stages[0], stages[-1]):
      for path, var in nnx.to_flat_state(params):
        axes = logical_axes(var)
        if not axes:
          continue  # Replicated (e.g. A_log, dt_bias): nothing to gather.
        spec = nn.logical_to_mesh_axes(axes, cfg.logical_axis_rules)
        shape = list(var.get_value().shape)
        del shape[cfg.param_scan_axis]  # One block's slice, as the pipeline gathers it.
        out, gathers = lower_gather(spec, tuple(shape))
        name = "/".join(map(str, path))
        if not any(sharding.fsdp_axes_for_dim(entry) for entry in spec):
          self.assertEqual(gathers, [], name)
          continue
        self.assertEqual(len(gathers), 1, name)
        self.assertIn('name = "fsdp"', gathers[0], name)
        if axes[0] == "exp":
          checked["routed"] += 1
          self.assertNotIn('name = "expert"', gathers[0], name)
          self.assertEqual(out.sharding.spec.partitions[0], "expert", name)
        else:
          checked["co_sharded"] += 1
          self.assertIn('name = "expert"', gathers[0], name)
          # The gathered weight is replicated over `expert` (typed `reduced` over the gathered axes).
          self.assertNotIn("expert", str(out.sharding.spec.partitions), name)
    # wi_0/wi_1/wo of both sub-layers; the GDN, attention, router and shared-expert kernels.
    self.assertEqual(checked["routed"], 6)
    self.assertGreaterEqual(checked["co_sharded"], 14)

  def test_qwen3_5_flat_routed_expert_gathers_under_expert_parallelism(self):
    """With `moe_flat_fsdp_weights`, each sub-layer's flat routed-expert weight is gathered over `fsdp` only.

    The flat [E * rows, cols] weights are sharded over the compound ('expert', 'fsdp') on dim 0. The
    per-sub-layer gather strips only `fsdp`, as one tagged all-gather on that major-most dim, and keeps
    `expert`; the gathered weight is then the [E_local * rows, cols] block the gmm reshapes for free.
    """
    cfg = _make_config(
        **{
            **_QWEN3_5_TINY,
            "scan_layers": True,
            "num_decoder_layers": 8,
            "base_num_decoder_layers": 8,
            "inhomogeneous_layer_cycle_interval": 4,
            "sparse_matmul": True,
            "prefetch_fsdp_weights": True,
            "moe_flat_fsdp_weights": True,
        }
    )
    stages = nnx.eval_shape(
        lambda: fsdp_prefetch_inhomogeneous.sublayer_stages(
            NNXDecoder(config=cfg, mesh=_make_mesh(cfg), model_mode=MODEL_MODE_TRAIN, rngs=nnx.Rngs(0)).layers
        )
    )
    self.assertEqual(len(stages), 4)
    axis_sizes = {axis: 1 for axis in cfg.mesh_axes} | {"fsdp": 4, "expert": 2}
    mesh = AbstractMesh(tuple(axis_sizes.values()), tuple(axis_sizes), axis_types=(AxisType.Explicit,) * len(axis_sizes))

    checked = 0
    for _, params, _ in stages:
      for path, var in nnx.to_flat_state(params):
        axes = None
        for key in ("sharding", "out_sharding", "sharding_names"):
          meta_axes = var.get_metadata().get(key)
          if isinstance(meta_axes, (PartitionSpec, tuple, list)) and meta_axes:
            axes = tuple(a for a in meta_axes if a != "layers")
            break
        if not axes or not isinstance(axes[0], sharding.CompoundLogicalAxis):
          continue
        name = "/".join(map(str, path))
        spec = sharding.logical_to_mesh_axes(axes, mesh, rules=cfg.logical_axis_rules)
        self.assertEqual(spec[0], ("expert", "fsdp"), name)
        shape = list(var.get_value().shape)
        del shape[cfg.param_scan_axis]  # One block's slice, as the pipeline gathers it.
        self.assertEqual(len(shape), 2, name)
        w = jax.ShapeDtypeStruct(tuple(shape), jnp.float32, sharding=NamedSharding(mesh, spec))

        def gather(x):
          return fsdp_prefetch._apply_sharding_hint(x, mesh, ShardMode.EXPLICIT)  # pylint: disable=protected-access

        with jax.sharding.use_abstract_mesh(mesh):
          out = jax.eval_shape(gather, w)
          hlo = jax.jit(gather).trace(w).lower(lowering_platforms=("tpu",)).as_text()
        gathers = [line for line in hlo.splitlines() if "stablehlo.all_gather" in line]
        self.assertEqual(len(gathers), 1, name)
        self.assertIn("all_gather_dim = 0", gathers[0], name)
        self.assertNotIn('name = "expert"', gathers[0], name)
        self.assertEqual(out.sharding.spec.partitions[0], "expert", name)
        # The flat weight must not get the minor-dim layout pin that 3D `wo` needs.
        self.assertFalse(
            fsdp_prefetch._needs_minor_dim_layout_pin(  # pylint: disable=protected-access
                jnp.zeros((1, *shape)), NamedSharding(mesh, spec), mesh
            ),
            name,
        )
        checked += 1
    # wi_0, wi_1 and wo of each of the 4 sub-layers.
    self.assertEqual(checked, 12)

  def test_qwen3_5_remat_minimal_param_scan_axis_zero(self):
    # Both variations on one compile pair: each is orthogonal to the other and to the 2-block structure.
    with unittest.mock.patch.object(fsdp_prefetch.max_logging, "info") as log_info:
      self._assert_qwen3_5_parity(num_blocks=2, remat_policy="minimal", param_scan_axis=0)
    self.assertTrue(any("remat policy saves" in str(c) for c in log_info.call_args_list))

  def test_qwen3_5_moe_flat_fsdp_weights(self):
    """Flat 2D routed-expert weights ([E * rows, cols]) prefetch one sub-layer at a time like 3D ones."""
    self._assert_qwen3_5_flat_weights_parity(num_blocks=2)

  # Scheduled only: runs megablox in Pallas interpret mode; test_qwen3_5_moe_flat_fsdp_weights and
  # test_qwen3_5_remat_minimal_param_scan_axis_zero cover the flat weights and param_scan_axis=0 on PRs.
  @pytest.mark.scheduled_only
  def test_qwen3_5_moe_flat_fsdp_weights_param_scan_axis_zero(self):
    self._assert_qwen3_5_flat_weights_parity(num_blocks=2, param_scan_axis=0)

  def _assert_qwen3_5_flat_weights_parity(self, num_blocks, cycle=4, **overrides):
    """Like `_assert_qwen3_5_parity`, with `moe_flat_fsdp_weights=True`.

    Without `gmm_v2`, `moe_flat_fsdp_weights` needs `prefetch_fsdp_weights=True`, so the reference keeps
    the flag and instead takes the plain scanned stack by reporting a mesh without FSDP.
    """
    config = {
        **_QWEN3_5_TINY,
        "inhomogeneous_layer_cycle_interval": cycle,
        "sparse_matmul": True,
        "moe_flat_fsdp_weights": True,
        **overrides,
    }
    num_layers = num_blocks * cycle
    with mock.patch.object(fsdp_prefetch, "mesh_uses_fsdp", return_value=False):
      ref_loss, ref_grads, init_bundle = self._loss_and_grads(
          num_layers, prefetch=True, return_init_bundle=True, **config
      )
    nested_patch, whole_patch = self._patch_pipelines()
    with nested_patch as nested, whole_patch as whole_blocks:
      loss, grads = self._loss_and_grads(num_layers, prefetch=True, init_bundle=init_bundle, **config)
    self.assertEqual(nested.call_count, 1)
    self.assertEqual(whole_blocks.call_count, 0)
    np.testing.assert_allclose(loss, ref_loss, rtol=1e-5, atol=1e-6)
    ref_leaves, ref_def = jax.tree_util.tree_flatten(ref_grads)
    leaves, tree_def = jax.tree_util.tree_flatten(grads)
    self.assertEqual(ref_def, tree_def)
    # The routed-expert weights really are flat: some gradient leaf has an [E * embed] dimension.
    flat_rows = _QWEN3_5_TINY["num_experts"] * _QWEN3_5_TINY["base_emb_dim"]
    self.assertTrue(any(flat_rows in g.shape for g in leaves))
    for ref, got in zip(ref_leaves, leaves):
      self.assertEqual(ref.shape, got.shape)
      np.testing.assert_allclose(np.asarray(got), np.asarray(ref), rtol=1e-2, atol=1e-3)

  def test_qwen3_5_one_local_layer_per_block(self):
    # A single Gated DeltaNet sub-layer per block: no same-group scan, two trip-count-one loops.
    self._assert_qwen3_5_parity(num_blocks=2, cycle=2)

  # Cycle sweep: one_local_layer_per_block, the default cycle of 4 (same_group_scans_unroll_by_two) and
  # four_local_layers_per_block (the only odd-remainder case of `_sublayer_scan`) run on PRs. The single-step
  # and two-trip same-group scans also run on PRs in fsdp_prefetch_test's test_group_sizes (num_a=2 and 5).
  @pytest.mark.scheduled_only
  def test_qwen3_5_two_local_layers_per_block(self):
    # The same-group scan of the Gated DeltaNet sub-layers has a single trip.
    self._assert_qwen3_5_parity(num_blocks=2, cycle=3)

  @pytest.mark.scheduled_only
  def test_qwen3_5_five_local_layers_per_block(self):
    self._assert_qwen3_5_parity(num_blocks=2, cycle=6)

  def test_qwen3_5_four_local_layers_per_block(self):
    # Three same-group steps: the scan unrolled by 2 runs one 2-step trip plus a 1-step remainder.
    self._assert_qwen3_5_parity(num_blocks=2, cycle=5)

  def test_qwen3_5_same_group_scans_unroll_by_two(self):
    """Same-group scans with >= 2 steps unroll by 2, so gathered weights alternate between two buffers.

    In each unrolled body AG(j+2) can then reuse W(j)'s loop-carry buffer, instead of XLA copying a
    freshly gathered weight into the carry at the end of every step. Single-step loops do not unroll.
    """
    # pylint: disable=protected-access
    with mock.patch.object(
        fsdp_prefetch_inhomogeneous, "_sublayer_scan", wraps=fsdp_prefetch_inhomogeneous._sublayer_scan
    ) as scan:
      self._assert_qwen3_5_parity(num_blocks=2, cycle=4)
    # Per pass: one same-group scan of the 3 Gated DeltaNet sub-layers (2 steps) and two single-step loops.
    unrolls = sorted(
        (jax.tree_util.tree_leaves(c.args[2])[0].shape[0], c.kwargs.get("unroll", 1)) for c in scan.call_args_list
    )
    self.assertEqual(unrolls, [(1, 1)] * 4 + [(2, 2)] * 2)

  def test_qwen3_5_forward_only(self):
    # Without differentiation, jax.custom_vjp runs the pipeline's primal function instead of its fwd rule.
    config = {**_QWEN3_5_TINY, "inhomogeneous_layer_cycle_interval": 4}
    ref_loss, _, init_bundle = self._loss_and_grads(
        8, prefetch=False, with_grads=False, return_init_bundle=True, **config
    )
    nested_patch, _ = self._patch_pipelines()
    with nested_patch as nested:
      loss, _ = self._loss_and_grads(8, prefetch=True, with_grads=False, init_bundle=init_bundle, **config)
    self.assertEqual(nested.call_count, 1)
    np.testing.assert_allclose(loss, ref_loss, rtol=1e-5, atol=1e-6)

  def test_qwen3_5_global_only_blocks_prefetch_whole_blocks(self):
    # With a cycle of 1 every block is a single global attention layer: nothing to split, so the
    # stack keeps prefetching whole scan steps.
    nested_patch, whole_patch = self._patch_pipelines()
    with nested_patch as nested, whole_patch as whole_blocks:
      self._assert_parity(num_layers=3, **{**_QWEN3_5_TINY, "inhomogeneous_layer_cycle_interval": 1})
    self.assertEqual(nested.call_count, 0)
    self.assertEqual(whole_blocks.call_count, 1)

  def test_homogeneous_decoder_prefetches_whole_layers(self):
    # A homogeneous decoder (no `prefetch_sublayer_names()`) must keep using `fsdp_prefetch`.
    nested_patch, whole_patch = self._patch_pipelines()
    with nested_patch as nested, whole_patch as whole_layers:
      self._loss_and_grads(3, prefetch=True)
    self.assertEqual(nested.call_count, 0)
    self.assertEqual(whole_layers.call_count, 1)

  def test_sublayer_stages_require_all_params_in_sublayers(self):
    class Block(nnx.Module):

      def __init__(self, extra):
        self.layer_0 = nnx.Linear(2, 2, rngs=nnx.Rngs(0))
        self.layer_1 = nnx.Linear(2, 3, rngs=nnx.Rngs(1))
        if extra:
          self.extra = nnx.Param(jnp.ones((2,)))

      def prefetch_sublayer_names(self):
        return ("layer_0", "layer_1")

    # pylint: disable=protected-access
    block = Block(extra=False)
    stages = fsdp_prefetch_inhomogeneous.sublayer_stages(block)
    self.assertEqual(len(stages), 2)
    self.assertEqual(stages[1][1]["kernel"].shape, (2, 3))
    block = Block(extra=True)
    with unittest.mock.patch.object(fsdp_prefetch_inhomogeneous.max_logging, "info") as log_info:
      self.assertIsNone(fsdp_prefetch_inhomogeneous.sublayer_stages(block))
    self.assertTrue(any("params outside its sub-layers" in str(c) for c in log_info.call_args_list))

  def test_single_sublayer_block_prefetches_whole_blocks(self):
    block = SimpleNamespace(prefetch_sublayer_names=lambda: ("layer_0",))
    # pylint: disable=protected-access
    self.assertIsNone(fsdp_prefetch_inhomogeneous._prefetch_sublayer_names(block))
    self.assertIsNone(fsdp_prefetch_inhomogeneous._prefetch_sublayer_names(SimpleNamespace()))

  def test_sublayer_stages_local_layers_without_global_layer(self):
    class Block(nnx.Module):

      def __init__(self):
        self.num_local, self.num_global, self.global_layer = 2, 0, None
        self.config = SimpleNamespace(param_scan_axis=1)
        self.local_layers = nnx_scan.create_scanned_layers(
            lambda r: nnx.Linear(2, 3, rngs=r),
            length=2,
            param_scan_axis=1,
            metadata_axis_name="local_layers",
            rngs=nnx.Rngs(0),
        )

    stages = fsdp_prefetch_inhomogeneous.sublayer_stages(Block())
    self.assertEqual(len(stages), 2)
    self.assertEqual(stages[0][1]["kernel"].shape, (2, 3))

  def test_sublayer_stages_with_fewer_than_two_sublayers_prefetch_whole_blocks(self):
    class Block(nnx.Module):

      def __init__(self):
        # Claims two local layers but has none: only the global layer can be split off.
        self.num_local, self.num_global, self.local_layers = 2, 1, None
        self.global_layer = nnx.Linear(2, 2, rngs=nnx.Rngs(0))

    self.assertIsNone(fsdp_prefetch_inhomogeneous.sublayer_stages(Block()))

  def test_unstack_inner_scanned_sublayers(self):
    # pylint: disable=protected-access
    for scan_axis in (0, 1):
      local_layers = nnx_scan.create_scanned_layers(
          lambda r: nnx.Linear(2, 3, rngs=r),
          length=3,
          param_scan_axis=scan_axis,
          metadata_axis_name="local_layers",
          rngs=nnx.Rngs(0),
      )
      stacked = nnx.state(local_layers, nnx.Param)["kernel"].get_value()
      stages = fsdp_prefetch_inhomogeneous._unstack_scanned_sublayers(local_layers, 3, scan_axis)
      self.assertEqual(len(stages), 3)
      for i, (_, params, _) in enumerate(stages):
        kernel = params["kernel"]
        np.testing.assert_array_equal(kernel.get_value(), jnp.take(stacked, i, axis=scan_axis))
        self.assertNotIn("local_layers", tuple(kernel.get_metadata().get("sharding_names") or ()))

  def test_unstack_variable_passes_unstacked_leaves_to_every_sublayer(self):
    # pylint: disable=protected-access
    raw = jnp.ones((3, 4))
    self.assertEqual(fsdp_prefetch_inhomogeneous._unstack_variable(raw, 3, 0), (raw, raw, raw))
    shared = nnx.Variable(jnp.zeros(()))
    self.assertEqual(fsdp_prefetch_inhomogeneous._unstack_variable(shared, 3, 0), (shared, shared, shared))


class TestDeferredNormGradAllreduce(unittest.TestCase):
  """Tests for the deferred norm-gradient all-reduce (`defer_norm_grad_allreduce`)."""

  def test_defer_norm_grad_allreduce_nnx_decoder_aot(self):
    base_kw = {
        "decoder_block": "qwen3",
        "base_num_decoder_layers": 2,
        "num_decoder_layers": 2,
        "base_emb_dim": 64,
        "base_mlp_dim": 128,
        "base_num_query_heads": 2,
        "base_num_kv_heads": 1,
        "head_dim": 32,
        "use_qk_norm": True,
        "shard_mode": "auto",
        "vocab_size": 128,
        "dtype": "float32",
        "weight_dtype": "float32",
    }
    cfg_defer = _make_config(scan_layers=True, defer_norm_grad_allreduce=True, **base_kw)
    cfg_unscanned = _make_config(scan_layers=False, defer_norm_grad_allreduce=True, **base_kw)
    axis_sizes = {axis: 1 for axis in cfg_defer.mesh_axes} | {"fsdp": 4}
    amesh = AbstractMesh(tuple(axis_sizes.values()), tuple(axis_sizes), axis_types=(AxisType.Auto,) * len(axis_sizes))
    with jax.sharding.use_abstract_mesh(amesh), nn.logical_axis_rules(cfg_defer.logical_axis_rules):
      dec_scanned = NNXDecoder(config=cfg_defer, mesh=amesh, model_mode=MODEL_MODE_TRAIN, rngs=nnx.Rngs(0))
      dec_unscanned = NNXDecoder(config=cfg_unscanned, mesh=amesh, model_mode=MODEL_MODE_TRAIN, rngs=nnx.Rngs(0))
      standalone = qwen3.Qwen3DecoderLayer(cfg_defer, amesh, MODEL_MODE_TRAIN, None, nnx.Rngs(0))
      # The config enables the deferral ...
      self.assertTrue(normalizations.get_deferred_norm_psum_axes(cfg_defer, amesh))
    # ... but layers are built with it off: only `NNXDecoder._apply_layers_sequentially` (the path that adds the
    # post-scan all-reduce) turns it on per call, so prefetch, pipeline and unscanned layers never produce
    # unreduced scale gradients.
    for layer in (dec_scanned.layers, dec_unscanned.layers_0, standalone):
      self.assertFalse(layer.pre_self_attention_layer_norm.defer_scale_grad_allreduce)
      self.assertFalse(layer.self_attention.defer_qk_norm_grad_allreduce)

    # Composite dict/tuple carries (e.g., multimodal stacks) must not raise AttributeError on `.shape`.
    class _DictCarryLayer(nnx.Module):

      def __init__(self, norm: RMSNorm):
        self.pre_self_attention_layer_norm = norm

      def __call__(self, x_carry, *_, **__):
        return x_carry, None

    cfg_base = _make_config(scan_layers=True, defer_norm_grad_allreduce=False, **base_kw)
    stacked_dummy = nnx.vmap(lambda _: _DictCarryLayer(RMSNorm(cfg_defer.emb_dim, mesh=amesh, rngs=nnx.Rngs(0))))(
        jnp.arange(2)
    )
    with jax.sharding.use_abstract_mesh(amesh), nn.logical_axis_rules(cfg_defer.logical_axis_rules):
      out_base, _, _ = dec_unscanned._apply_layers_sequentially(  # pylint: disable=protected-access
          stacked_dummy,
          {"step": jnp.zeros((), jnp.int32), "x": jnp.ones((4, 8, cfg_base.emb_dim), jnp.float32)},
          length=2,
          model_mode=MODEL_MODE_TRAIN,
          skip_block_remat=True,
      )
      self.assertIn("x", out_base)
      normalizations._warn_deferred_norm_unavailable.cache_clear()  # pylint: disable=protected-access
      with mock.patch.object(
          normalizations.max_logging, "warning", wraps=normalizations.max_logging.warning
      ) as mock_warn:
        _, _, _ = dec_scanned._apply_layers_sequentially(  # pylint: disable=protected-access
            stacked_dummy,
            {"step": jnp.zeros((), jnp.int32), "x": jnp.ones((2, 8, cfg_defer.emb_dim), jnp.float32)},
            length=2,
            model_mode=MODEL_MODE_TRAIN,
            skip_block_remat=True,
        )
      self.assertTrue(
          any("not divisible" in str(call.args[0]) for call in mock_warn.call_args_list),
          msg=mock_warn.call_args_list,
      )

  _DS4_SHARED_CASE: dict[int, tuple] = {}
  _DS4_DEFER_EVAL: dict[int, tuple] = {}

  @classmethod
  def tearDownClass(cls):
    cls._DS4_SHARED_CASE.clear()
    cls._DS4_DEFER_EVAL.clear()
    super().tearDownClass()

  def test_defer_norm_grad_allreduce_compressed_config_guards(self):
    rl_base = {
        **_BASE_CONFIG,
        **_DEEPSEEK4_SCANNED_CONFIG,
        "attention_type": "compressed",
        "packing": False,
        "tokenizer_type": "sentencepiece",
        "tokenizer_path": os.path.join(MAXTEXT_ASSETS_ROOT, "tokenizers", "tokenizer.llama2"),
    }
    self.assertEqual(pyconfig.types.RLConfig(**rl_base).attention_type, "compressed")
    for make_cfg in (_make_config, lambda **kw: pyconfig.types.RLConfig(**{**rl_base, **kw})):
      for bad_kw in ({"use_fused_qkv_kernel": True, "use_qk_norm": True}, {"use_fused_out_kernel": True}):
        with self.assertRaisesRegex(ValueError, "attention_type='compressed'"):
          make_cfg(**_DEEPSEEK4_SCANNED_CONFIG, attention_type="compressed", **bad_kw)

  @staticmethod
  def _build_deepseek4_eval_case(**kw_overrides):
    n_dev = jax.device_count()
    base_kw = {
        **_DEEPSEEK4_SCANNED_CONFIG,
        "run_name": "defer_norm_deepseek4_test",
        "scan_layers": True,
        "first_num_hash_layers": 1,
        "base_num_decoder_layers": 3,
        "num_decoder_layers": 3,
        "compress_ratios": [0, 4, 128],
        "use_indexer": False,
        "mhc_expansion_rate": 4,
        "base_emb_dim": 32,
        "base_num_query_heads": 2,
        "base_num_kv_heads": 1,
        "head_dim": 16,
        "qk_rope_head_dim": 16,
        "q_lora_rank": 8,
        "o_groups": 2,
        "o_lora_rank": 8,
        "indexer_head_dim": 16,
        "indexer_n_heads": 2,
        "indexer_topk": 2,
        "base_mlp_dim": 32,
        "base_moe_mlp_dim": 32,
        "num_experts": 2,
        "num_experts_per_tok": 1,
        "vocab_size": 16,
        "max_target_length": 4,
        "per_device_batch_size": 1,
        "ici_fsdp_parallelism": -1,
        "remat_policy": "minimal",
        "load_balance_loss_weight": 0.0,
        "enable_dropout": False,
        "matmul_precision": "highest",
        "float32_qk_product": True,
        "float32_logits": True,
        **kw_overrides,
    }
    cfg_base = _make_config(defer_norm_grad_allreduce=False, **base_kw)
    cfg_defer = _make_config(defer_norm_grad_allreduce=True, **base_kw)
    mesh = _make_mesh(cfg_base)
    batch, seq_len, vocab = n_dev, cfg_base.max_target_length, cfg_base.vocab_size
    k_tok, k_cot = jax.random.split(jax.random.PRNGKey(2107))
    toks = jax.random.randint(k_tok, (batch, seq_len), 0, vocab, jnp.int32)
    pos = jnp.broadcast_to(jnp.arange(seq_len, dtype=jnp.int32), (batch, seq_len))
    seg = jnp.ones((batch, seq_len), jnp.int32)
    cot = jax.random.normal(k_cot, (batch, seq_len, vocab), jnp.float32)

    with jax.set_mesh(mesh), nn.logical_axis_rules(cfg_base.logical_axis_rules):
      shared_emb = Embed(
          num_embeddings=vocab,
          num_features=cfg_base.emb_dim,
          dtype=cfg_base.dtype,
          embedding_init=nn.initializers.normal(stddev=1.0),
          config=cfg_base,
          mesh=mesh,
          rngs=nnx.Rngs(params=1),
      )
      dec = nnx.jit(lambda: NNXDecoder(config=cfg_base, mesh=mesh, model_mode=MODEL_MODE_TRAIN, rngs=nnx.Rngs(0)))()
      nnx.pop(dec, nnx.Intermediate)

    def eval_decoder(cfg, batch_size: int | None = None):
      b = batch if batch_size is None else batch_size
      dec.config = cfg
      graphdef, params, rest = nnx.split(dec, nnx.Param, ...)

      def loss_fn(p_, r_):
        m = nnx.merge(graphdef, p_, r_, copy=True)
        y, _, _ = m(
            shared_emb,
            toks[:b],
            pos[:b],
            decoder_segment_ids=seg[:b],
            deterministic=True,
            model_mode=MODEL_MODE_TRAIN,
        )
        return jnp.sum(y.astype(jnp.float32) * cot[:b]), y

      with jax.set_mesh(mesh), nn.logical_axis_rules(cfg.logical_axis_rules):
        (_, y), grads = jax.jit(jax.value_and_grad(loss_fn, has_aux=True))(params, rest)
      flat = {
          jax.tree_util.keystr(k): np.asarray(v, np.float32) for k, v in jax.tree_util.tree_flatten_with_path(grads)[0]
      }
      return np.asarray(y, np.float32), flat, params

    return base_kw, cfg_base, cfg_defer, mesh, dec, eval_decoder

  @classmethod
  def _get_deepseek4_test_case(cls):
    n_dev = jax.device_count()
    if n_dev in cls._DS4_SHARED_CASE:
      return cls._DS4_SHARED_CASE[n_dev]
    bundle = cls._build_deepseek4_eval_case()
    cls._DS4_SHARED_CASE[n_dev] = bundle
    return bundle

  @classmethod
  def _get_deepseek4_defer_eval(cls):
    n_dev = jax.device_count()
    cached = cls._DS4_DEFER_EVAL.get(n_dev)
    if cached is not None:
      return cached
    _, _, cfg_defer, _, _, eval_decoder = cls._get_deepseek4_test_case()
    result = eval_decoder(cfg_defer)
    cls._DS4_DEFER_EVAL[n_dev] = result
    return result

  def test_defer_norm_grad_allreduce_deepseek4_paired_parity(self):
    if jax.device_count() < 4:
      self.skipTest("Needs 4 devices.")
    _, cfg_base, cfg_defer, mesh, dec, eval_decoder = self._get_deepseek4_test_case()
    y_defer, g_defer, _ = self._get_deepseek4_defer_eval()
    y_base, g_base, _ = eval_decoder(cfg_base)

    self.assertTrue(bool(normalizations.get_deferred_norm_psum_axes(cfg_defer, mesh)))
    self.assertEqual(normalizations.get_deferred_norm_psum_axes(cfg_base, mesh), ())
    self.assertFalse(dec.layers_0.pre_self_attention_layer_norm.defer_scale_grad_allreduce)
    self.assertFalse(dec.layers_0.post_self_attention_layer_norm.defer_scale_grad_allreduce)
    for sub_name in ("layers_0", "layers_1"):
      sub = getattr(dec.scanned_blocks, sub_name)
      self.assertFalse(sub.pre_self_attention_layer_norm.defer_scale_grad_allreduce)
      self.assertFalse(sub.post_self_attention_layer_norm.defer_scale_grad_allreduce)
    np.testing.assert_allclose(y_defer, y_base, rtol=1e-5, atol=1e-5)
    self.assertEqual(set(g_base), set(g_defer))
    for k in g_base:
      np.testing.assert_allclose(g_defer[k], g_base[k], rtol=1e-4, atol=1e-4, err_msg=k)

  def test_defer_norm_grad_allreduce_deepseek4_paired_parity_negative_control_and_guards(self):
    if jax.device_count() < 4:
      self.skipTest("Needs 4 devices.")
    base_kw, _, cfg_defer, mesh, dec, eval_decoder = self._get_deepseek4_test_case()
    _, g_defer, params_defer = self._get_deepseek4_defer_eval()

    self.assertFalse(
        nnx_decoders._has_deferred_qk_norm(dec.scanned_blocks.layers_0.self_attention)  # pylint: disable=protected-access
    )
    paired_norm_keys = [
        k
        for k in g_defer
        if "scanned_blocks" in k
        and any(layer in k for layer in ("layers_0", "layers_1"))
        and any(norm in k for norm in ("pre_self_attention_layer_norm", "post_self_attention_layer_norm"))
        and "scale" in k
    ]
    self.assertEqual(len(paired_norm_keys), 4, msg=paired_norm_keys)
    prefix_norm_keys = [
        k
        for k in g_defer
        if k.startswith("['layers_0']")
        and any(norm in k for norm in ("pre_self_attention_layer_norm", "post_self_attention_layer_norm"))
        and "scale" in k
    ]
    self.assertEqual(len(prefix_norm_keys), 2, msg=prefix_norm_keys)

    with mock.patch.object(normalizations, "post_scan_psum_grad", side_effect=lambda w, *_: w):
      _, g_unwrapped, _ = eval_decoder(cfg_defer)
    for k in paired_norm_keys:
      self.assertGreater(float(np.max(np.abs(g_unwrapped[k] - g_defer[k]))), 0.1, msg=k)
    for k in prefix_norm_keys:
      np.testing.assert_allclose(g_unwrapped[k], g_defer[k], rtol=1e-5, atol=1e-5, err_msg=k)

    defer_axes = normalizations.get_deferred_norm_psum_axes(cfg_defer, mesh)
    with self.assertRaisesRegex(ValueError, "no parameter found for the deferred norm scale"):
      nnx_decoders._wrap_deferred_norm_scales(  # pylint: disable=protected-access
          params_defer["scanned_blocks"], {("layers_1", "no_such_layer_norm", "scale")}, mesh, defer_axes
      )

    cfg_unscanned = _make_config(**{**base_kw, "scan_layers": False}, defer_norm_grad_allreduce=True)
    self.assertEqual(normalizations.get_deferred_norm_psum_axes(cfg_unscanned, mesh), ())
    with jax.set_mesh(mesh), nn.logical_axis_rules(cfg_unscanned.logical_axis_rules):
      norm = RMSNorm(cfg_unscanned.emb_dim, mesh=mesh, defer_scale_grad_allreduce=True, rngs=nnx.Rngs(0))
      with self.assertRaisesRegex(ValueError, "3D inputs"):
        norm(jnp.ones((1, 4, 4, cfg_unscanned.emb_dim), dtype=jnp.float32))
      with self.assertRaisesRegex(ValueError, "divisible"):
        norm(jnp.ones((2, 8, cfg_unscanned.emb_dim), dtype=jnp.float32))

  def test_defer_norm_grad_allreduce_deepseek4_fractional_microbatch_fallback(self):
    if jax.device_count() < 4:
      self.skipTest("Needs 4 devices.")
    frac_kw, cfg_frac_base, cfg_frac_defer, mesh, _, eval_decoder = self._build_deepseek4_eval_case(
        first_num_hash_layers=0,
        base_num_decoder_layers=2,
        num_decoder_layers=2,
        compress_ratios=[4, 128],
        remat_policy="none",
        per_device_batch_size=0.5,
        gradient_accumulation_steps=2,
    )
    frac_batch = cfg_frac_defer.micro_batch_size_to_train_on
    self.assertEqual(frac_batch, jax.device_count() // 2)
    self.assertNotEqual(frac_batch % jax.device_count(), 0)

    with jax.set_mesh(mesh), nn.logical_axis_rules(cfg_frac_defer.logical_axis_rules):
      self.assertEqual(
          normalizations.get_deferred_norm_psum_axes(
              cfg_frac_defer,
              mesh,
              input_shape=(
                  frac_batch,
                  cfg_frac_defer.max_target_length,
                  frac_kw["mhc_expansion_rate"],
                  cfg_frac_defer.emb_dim,
              ),
          ),
          (),
      )

    y_base, g_base, _ = eval_decoder(cfg_frac_base, batch_size=frac_batch)
    normalizations._warn_deferred_norm_unavailable.cache_clear()  # pylint: disable=protected-access
    with (
        mock.patch.object(normalizations, "post_scan_psum_grad", side_effect=AssertionError("must not defer")),
        mock.patch.object(normalizations.max_logging, "warning", wraps=normalizations.max_logging.warning) as mock_warn,
    ):
      y_defer, g_defer, _ = eval_decoder(cfg_frac_defer, batch_size=frac_batch)
    self.assertTrue(
        any("not divisible" in str(call.args[0]) for call in mock_warn.call_args_list),
        msg=mock_warn.call_args_list,
    )
    np.testing.assert_allclose(y_defer, y_base, rtol=1e-5, atol=1e-5)
    self.assertEqual(set(g_base), set(g_defer))
    for k in g_base:
      np.testing.assert_allclose(g_defer[k], g_base[k], rtol=1e-4, atol=1e-4, err_msg=k)


@pytest.mark.skip_on_tpu7x  # OSS CI libtpu 0.0.51 hits SparseCore all-gather ComputeEmitter UNIMPLEMENTED.
@pytest.mark.tpu_only
class TestHy4ExplicitPrefetchTpuParity(unittest.TestCase):
  """Verifies 2-step `train.train_step` loss parity on TPU for `hy4-preview` with explicit sharding + FSDP prefetch."""

  _KEEP_LEAF = object()

  def _make_hy4_train_config(self, *, shard_mode: str, prefetch: bool, defer_rs: bool, output_dir: str):
    return pyconfig.initialize(
        [sys.argv[0], get_test_config_path()],
        run_name=f"hy4_tpu_parity_{shard_mode}",
        base_output_directory=output_dir,
        model_name="hy4-preview",
        override_model_config=True,
        hardware="tpu",
        dataset_type="synthetic",
        tokenizer_type="sentencepiece",
        tokenizer_path=os.path.join(MAXTEXT_ASSETS_ROOT, "tokenizers", "tokenizer.llama2"),
        enable_checkpointing=False,
        enable_goodput_recording=False,
        enable_checkpoint_cloud_logger=False,
        monitor_goodput=False,
        enable_tensorboard=False,
        record_internal_nn_metrics=0,
        skip_jax_distributed_system=True,
        log_config=False,
        profiler_steps=0,
        eval_interval=0,
        steps=2,
        init_weights_seed=0,
        opt_type="adamw",
        learning_rate=1e-3,
        warmup_steps_fraction=0.0,
        shard_mode=shard_mode,
        ici_fsdp_parallelism=-1,
        scan_layers=True,
        remat_policy="full",
        use_indexer=True,
        attention_sink=True,
        attention="dot_product",
        first_num_dense_layers=1,
        inhomogeneous_layer_cycle_interval=2,
        base_num_decoder_layers=5,
        base_emb_dim=128,
        base_mlp_dim=256,
        base_moe_mlp_dim=128,
        base_num_query_heads=8,
        base_num_kv_heads=8,
        head_dim=128,
        q_lora_rank=64,
        kv_lora_rank=32,
        qk_nope_head_dim=64,
        qk_rope_head_dim=64,
        v_head_dim=128,
        indexer_n_heads=8,
        indexer_head_dim=64,
        indexer_topk=32,
        num_experts=8,
        num_experts_per_tok=2,
        shared_experts=1,
        mhc_expansion_rate=4,
        vocab_size=256,
        per_device_batch_size=1.0,
        max_target_length=128,
        max_position_embeddings=256,
        original_max_position_embeddings=256,
        sparse_matmul=True,
        megablox=False,
        use_tokamax_gmm=False,
        capacity_factor=-1,
        moe_flat_fsdp_weights=False,
        dtype="bfloat16",
        weight_dtype="float32",
        float32_logits=True,
        float32_qk_product=True,
        dropout_rate=0.0,
        prefetch_fsdp_weights=prefetch,
        prefetch_fsdp_defer_grad_reduce_scatter=defer_rs,
    )

  def _run_two_step_losses(self, cfg, init_host_state=None):
    """Runs 2 jitted `train.train_step` iterations and returns `(losses, init_host_state)`."""
    (
        _,
        _,
        state_mesh_shardings,
        _,
        mesh,
        _,
        _,
        _,
        _,
        _,
        train_state,
    ) = train_utils.setup_train_loop(cfg, recorder=None)
    jit_model, state = nnx.split(train_state)
    params_shardings, state_mesh_shardings = sharding.maybe_update_params_sharding_with_opt(cfg, state_mesh_shardings)

    def _is_numeric_array(x):
      return isinstance(x, jax.Array) and not jax.dtypes.issubdtype(x.dtype, jax.dtypes.prng_key)

    if init_host_state is None:
      init_host_state = jax.tree.map(
          lambda x: np.asarray(jax.device_get(x)) if _is_numeric_array(x) else self._KEEP_LEAF,
          state,
      )
    else:
      state = jax.tree.map(
          lambda cur, arr, sh: jax.device_put(jnp.asarray(arr), sh) if isinstance(arr, np.ndarray) else cur,
          state,
          init_host_state,
          state_mesh_shardings,
      )

    p_train_step, _ = train_utils.jit_train_and_eval_step(
        cfg,
        jit_model,
        mesh,
        state,
        state_mesh_shardings,
        train.train_step,
        params_shardings=params_shardings,
    )
    data_sharding = sharding.get_input_data_sharding(cfg, mesh, rules=cfg.logical_axis_rules)
    rows = int(cfg.global_batch_size_to_train_on)
    seq = int(cfg.max_target_length)
    vocab = int(cfg.vocab_size)
    losses = []
    for step in range(cfg.steps):
      rng = np.random.RandomState(step)
      tokens = rng.randint(1, vocab, size=(rows, seq)).astype(np.int32)
      seg = np.ones((rows, seq), dtype=np.int32)
      pos = np.tile(np.arange(seq, dtype=np.int32), (rows, 1))
      host_batch = {
          "inputs": tokens,
          "targets": np.roll(tokens, -1, axis=-1),
          "inputs_position": pos,
          "inputs_segmentation": seg,
          "targets_segmentation": seg,
      }
      batch = jax.device_put(host_batch, data_sharding)
      with jax.set_mesh(mesh), nn_partitioning.axis_rules(cfg.logical_axis_rules):
        state, metrics = p_train_step(state, batch)
      losses.append(float(metrics["scalar"]["learning/loss"]))
    return losses, init_host_state

  def test_hy4_explicit_prefetch_tpu_two_step_loss_parity(self):
    if os.getenv("JAX_PLATFORMS") == "proxy":
      self.skipTest("FSDP prefetch PJRT HLO overlap transform is not supported on Pathways proxy backend.")
    output_dir = tempfile.mkdtemp(prefix="hy4_tpu_parity_")
    self.addCleanup(shutil.rmtree, output_dir, ignore_errors=True)
    ref_cfg = self._make_hy4_train_config(shard_mode="auto", prefetch=False, defer_rs=False, output_dir=output_dir)
    exp_cfg = self._make_hy4_train_config(shard_mode="explicit", prefetch=True, defer_rs=True, output_dir=output_dir)

    ref_losses, init_host_state = self._run_two_step_losses(ref_cfg)
    exp_losses, _ = self._run_two_step_losses(exp_cfg, init_host_state=init_host_state)

    self.assertTrue(np.all(np.isfinite(ref_losses)), f"Non-finite ref losses: {ref_losses}")
    self.assertTrue(np.all(np.isfinite(exp_losses)), f"Non-finite explicit losses: {exp_losses}")
    np.testing.assert_allclose(exp_losses, ref_losses, rtol=1e-2, atol=1e-2)


class TestApplyLayersSequentiallyDynamicGraphInit(unittest.TestCase):
  """Params created inside the scan body must not drag the base stack out with them."""

  class _AdapterLayer(nnx.Module):
    """A layer that materializes a new param while tracing, as Qwix LoRA does."""

    def __init__(self):
      self.p = nnx.Param(jax.numpy.zeros((2,)))

    def __call__(self, x, **kwargs):
      self.adapter = nnx.LoRAParam(jax.numpy.ones((2,)))
      return x + self.p.value + self.adapter.value, None

  class _ReplacingLayer(nnx.Module):
    """A layer that swaps a carried-in param for a new one, as Qwix QLoRA does."""

    def __init__(self):
      self.p = nnx.Param(jax.numpy.zeros((2,)))
      self.kept = nnx.Param(jax.numpy.zeros((2,)))

    def __call__(self, x, **kwargs):
      value = self.p.value
      del self.p
      self.quantized = nnx.Param(value)
      return x + self.quantized.value + self.kept.value, None

  def _run(self, param_scan_axis, layer_cls=None):
    cfg = _make_config(param_scan_axis=param_scan_axis)
    decoder = NNXDecoder(config=cfg, mesh=_make_mesh(cfg), model_mode=MODEL_MODE_TRAIN, rngs=nnx.Rngs(params=0))
    layers = nnx.vmap(layer_cls or self._AdapterLayer, in_axes=(), out_axes=param_scan_axis, axis_size=2)()
    # Qwix sets this on every module for the duration of its init pass.
    decoder.disable_quant_stats_update = True
    base_before = layers.p.value
    # pylint: disable=protected-access
    _, out_layers, _ = decoder._apply_layers_sequentially(layers=layers, x_in=jax.numpy.zeros((2,)), length=2)
    return base_before, out_layers

  def test_created_param_escapes_the_scan(self):
    for axis in (0, 1):
      with self.subTest(param_scan_axis=axis):
        _, out_layers = self._run(axis)
        self.assertTrue(hasattr(out_layers, "adapter"))

  def test_base_params_are_not_restacked(self):
    for axis in (0, 1):
      with self.subTest(param_scan_axis=axis):
        base_before, out_layers = self._run(axis)
        self.assertIs(out_layers.p.value, base_before)

  def test_param_removed_in_the_body_stays_removed(self):
    for axis in (0, 1):
      with self.subTest(param_scan_axis=axis):
        _, out_layers = self._run(axis, layer_cls=self._ReplacingLayer)
        self.assertFalse(hasattr(out_layers, "p"))
        self.assertTrue(hasattr(out_layers, "quantized"))
        self.assertTrue(hasattr(out_layers, "kept"))


if __name__ == "__main__":
  unittest.main()
