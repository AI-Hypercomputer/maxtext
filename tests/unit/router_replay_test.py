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
"""Tests for router replay (forced routing): unit tests for moe.py's

forced_routed_experts handling, the scan-support helpers, and end-to-end
trainer integration tests.

MaxTextTrainingEngine integration lives separately in
tests/post_training/unit/router_replay_engine_test.py, since it imports
maxtext.training_engine.maxtext_engine, which pulls in tunix -- a dependency
only installed for post-training test environments, not the pretrain-unit
environment this file runs under.
"""

import os
import sys
import unittest
from unittest import mock

from absl.testing import absltest
from flax import nnx
from flax import traverse_util
from flax.linen import partitioning as nn_partitioning
import jax
import jax.numpy as jnp
from jax.sharding import Mesh
from maxtext.common import common_types as ctypes
from maxtext.configs import pyconfig
from maxtext.configs.types import check_forced_routing_support
from maxtext.layers import moe
from maxtext.layers.initializers import nd_dense_init
from maxtext.layers.nnx_decoders import reshape_forced_routed_experts_for_scan
from maxtext.models import deepseek41
from maxtext.models import models
from maxtext.trainers.pre_train import train
from maxtext.utils import maxtext_utils
from maxtext.utils import maxtext_utils_nnx
from maxtext.utils import model_creation_utils
import numpy as np
import pytest
from tests.utils import linen_wrappers
from tests.utils.test_helpers import get_test_config_path


def _init_test_cfg(extra_args=(), **kwargs):
  """pyconfig.initialize with this file's common test defaults folded in.

  Only pass kwargs that actually need to differ from base.yml (or from the
  selected model's own yaml) -- e.g. omit ici_*_parallelism, sparse_matmul,
  dtype, and scan_layers=True, which already match their base.yml defaults.
  """
  kwargs.setdefault("enable_checkpointing", False)
  kwargs.setdefault("log_config", False)
  kwargs.setdefault("skip_jax_distributed_system", True)
  return pyconfig.initialize(
      [sys.argv[0], get_test_config_path(), *extra_args],
      **kwargs,
  )


def _tiny_qwen35_kwargs(seq_len, batch_size, num_experts, top_k, **overrides):
  """Base kwargs for a CPU-friendly, shrunk-down Qwen3.5 MoE config."""
  kwargs = {
      "override_model_config": True,
      "model_name": "qwen3.5-35b-a3b",
      "num_experts": num_experts,
      "num_experts_per_tok": top_k,
      "base_emb_dim": 64,
      "base_num_query_heads": 2,
      "base_num_kv_heads": 2,
      "head_dim": 32,
      "partial_rotary_factor": 0.25,
      "base_mlp_dim": 64,
      "base_moe_mlp_dim": 64,
      "gdn_key_head_dim": 16,
      "gdn_value_head_dim": 16,
      "gdn_num_key_heads": 2,
      "gdn_num_value_heads": 2,
      "gdn_chunk_size": 4,
      "use_mrope": False,
      "remat_policy": "none",
      "vocab_size": 128,
      "max_target_length": seq_len,
      "max_prefill_predict_length": seq_len,
      "per_device_batch_size": float(batch_size),
      "weight_dtype": "bfloat16",
      # Off TPU, megablox runs its Pallas GMM kernels in interpret mode, which dominates these tests' runtime. Router
      # replay does not depend on the GMM backend; sparse_matmul still covers the dropless permute path via
      # jax.lax.ragged_dot.
      "megablox": False,
  }
  kwargs.update(overrides)
  return kwargs


def _tiny_moe_dims(seq_len, batch_size, num_experts, top_k):
  """Shrunk-down MoE dims shared by the gemma4 and mixtral forced-routing configs."""
  return {
      "override_model_config": True,
      "num_experts": num_experts,
      "num_experts_per_tok": top_k,
      "base_emb_dim": 64,
      "base_num_query_heads": 2,
      "base_num_kv_heads": 2,
      "head_dim": 32,
      "base_mlp_dim": 64,
      "base_moe_mlp_dim": 64,
      "vocab_size": 128,
      "max_target_length": seq_len,
      "max_prefill_predict_length": seq_len,
      "per_device_batch_size": float(batch_size),
      "weight_dtype": "bfloat16",
      # See _tiny_qwen35_kwargs: avoid interpreted megablox on CPU.
      "megablox": False,
  }


def _jit_loss_fn(model, cfg):
  """Returns `batch -> train.loss_fn(model, ...)[0]`, compiled once for `model`.

  Calling train.loss_fn directly runs the whole model op by op; splitting the model and jitting a merge + loss keeps
  the parameters fixed (so losses compare across routings) and reuses one executable per batch structure.
  """
  graphdef, state = nnx.split(model)

  @jax.jit
  def _loss(state, data_batch):
    """Evaluates train.loss_fn for fixed merged model state on one batch."""
    loss, _ = train.loss_fn(
        nnx.merge(graphdef, state),
        cfg,
        data_batch,
        dropout_rng=None,
        params=None,
        is_train=True,
    )
    return loss

  def _call(data_batch):
    # axis_rules is read while tracing, which happens inside the first call.
    with nn_partitioning.axis_rules(cfg.logical_axis_rules):
      return _loss(state, data_batch)

  return _call


def _batch_rows(cfg):
  """Rows a data batch needs for `cfg`.

  `per_device_batch_size` is per device and the batch axis is sharded across
  every device, so a batch built with fewer rows than this cannot be sharded.
  """
  return int(round(cfg.per_device_batch_size * jax.device_count()))


def _unscan_qwen3_hybrid_params(scanned_params, cycle_interval, num_layers, scan_axis):
  """Renames a scanned Qwen3-Next/Qwen3.5 param tree to the unscanned decoder's `layers_{i}` params.

  `layers.local_layers` stacks blocks then local slots on `scan_axis`, `layers.global_layer` stacks
  blocks, and `layers_remainder.local_layers` stacks the layers past the last whole cycle.
  """
  num_blocks = num_layers // cycle_interval
  unscanned = {}
  for key, value in traverse_util.flatten_dict(scanned_params).items():
    if "layers" in key:
      idx = key.index("layers")
      if key[idx + 1] == "local_layers":
        per_layer = {
            block * cycle_interval + slot: value.take(block, axis=scan_axis).take(slot, axis=scan_axis)
            for block in range(num_blocks)
            for slot in range(cycle_interval - 1)
        }
      else:
        per_layer = {
            block * cycle_interval + cycle_interval - 1: value.take(block, axis=scan_axis) for block in range(num_blocks)
        }
    elif "layers_remainder" in key:
      idx = key.index("layers_remainder")
      per_layer = {num_blocks * cycle_interval + i: value.take(i, axis=scan_axis) for i in range(value.shape[scan_axis])}
    else:
      unscanned[key] = value
      continue
    for layer, layer_value in per_layer.items():
      unscanned[key[:idx] + (f"layers_{layer}",) + key[idx + 2 :]] = layer_value
  return traverse_util.unflatten_dict(unscanned)


class DummyConfig:
  """Minimal stand-in for MaxTextConfig, for direct RoutedMoE method calls."""

  def __init__(self, model_name="default", decoder_block=ctypes.DecoderBlockType.DEFAULT):
    self.model_name = model_name
    self.decoder_block = decoder_block
    self.norm_topk_prob = False
    self.use_random_routing = False
    self.shard_mode = ctypes.ShardMode.AUTO
    self.routed_score_func = ""
    self.routed_scaling_factor = 2.5
    self.model_call_mode = "train"
    self.fuse_expert_scales = False
    self.n_routing_groups = -1
    self.topk_routing_group = 1
    self.float32_weight_sum = True
    self.moe_fallback_topk_capacity = 0
    self.moe_routing_index_math = "sort"
    self.router_topk_matmul_vjp = False


class DummyRoutedMoE:
  """Minimal stand-in for RoutedMoE, for calling its methods unbound."""

  def __init__(self, config, per_expert_scale=None):
    self.config = config
    self.dtype = jnp.float32
    self.num_experts_per_tok = 2
    self.num_experts = 3
    self.is_hash_routing = False
    self.per_expert_scale = None if per_expert_scale is None else nnx.Param(jnp.asarray(per_expert_scale))

  def _maybe_shard_with_logical(self, x, spec):  # pylint: disable=unused-argument
    return x

  def deepseek_scale_weights(self, weights):
    return moe.RoutedMoE.deepseek_scale_weights(self, weights)

  def deepseek_routing(self, gate_logits, pre_bias_logits):
    return moe.RoutedMoE.deepseek_routing(self, gate_logits, pre_bias_logits)

  def get_topk_indices(self, *args, **kwargs):
    return moe.RoutedMoE.get_topk_indices(self, *args, **kwargs)

  def get_topk(self, *args, **kwargs):
    return moe.RoutedMoE.get_topk(self, *args, **kwargs)


class ForcedRoutingTest(unittest.TestCase):

  def test_basic_override(self):
    config = DummyConfig()
    model = DummyRoutedMoE(config)

    gate_logits = jnp.array([[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]])  # (1, 2, 3)
    pre_bias_logits = gate_logits  # Not DeepSeek
    forced_routed_experts = jnp.array([[[2, 1], [0, 2]]])  # (1, 2, 2)

    top_k_weights, top_k_indices = moe.RoutedMoE.get_topk(
        model,
        gate_logits,
        pre_bias_logits,
        forced_routed_experts=forced_routed_experts,
    )

    # Check that indices are overridden
    self.assertTrue((top_k_indices == forced_routed_experts).all())
    # Check that weights are extracted correctly and softmaxed
    # For token 0: indices 2, 1 -> logits 3.0, 2.0 -> softmax([3.0, 2.0])
    # For token 1: indices 0, 2 -> logits 4.0, 6.0 -> softmax([4.0, 6.0])
    expected_weights = jax.nn.softmax(jnp.array([[[3.0, 2.0], [4.0, 6.0]]]).astype(jnp.float32), axis=-1)
    self.assertTrue(jax.numpy.allclose(top_k_weights, expected_weights, rtol=1e-5, atol=1e-5))

  def test_gemma4_softmax(self):
    config = DummyConfig(decoder_block=ctypes.DecoderBlockType.GEMMA4)
    model = DummyRoutedMoE(config)

    gate_logits = jnp.array([[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]])  # (1, 2, 3)
    pre_bias_logits = gate_logits
    forced_routed_experts = jnp.array([[[2, 1], [0, 2]]])  # (1, 2, 2)

    top_k_weights, top_k_indices = moe.RoutedMoE.get_topk(
        model,
        gate_logits,
        pre_bias_logits,
        forced_routed_experts=forced_routed_experts,
    )

    # Check that indices are overridden
    self.assertTrue((top_k_indices == forced_routed_experts).all())

    # For Gemma 4, it applies softmax to gate_logits first!

    expected_probs = jax.nn.softmax(gate_logits.astype(jnp.float32), axis=-1)
    expected_weights = jnp.take_along_axis(expected_probs, forced_routed_experts, axis=-1)

    self.assertTrue(jax.numpy.allclose(top_k_weights, expected_weights, rtol=1e-5, atol=1e-5))

  def test_reshape_and_update_weights(self):
    config = DummyConfig()
    model = DummyRoutedMoE(config)

    weights = jnp.array([[[0.1, 0.2], [0.3, 0.4]]])  # (1, 2, 2)
    indices = jnp.array([[[2, -1], [-1, 1]]])  # (1, 2, 2)

    update_weights = moe.RoutedMoE.reshape_and_update_weights(model, weights, indices, safe_updates=True)

    # Expected shape: (1, 2, 3) where 3 is num_experts!
    # For token 0: index 2 -> 0.1. Index -1 -> mapped to 0 but weight 0.0!
    # So for expert 0: 0.0. Expert 1: 0.0. Expert 2: 0.1.
    # For token 1: index -1 -> mapped to 0 but weight 0.0! Index 1 -> 0.4.
    # So for expert 0: 0.0. Expert 1: 0.4. Expert 2: 0.0.
    expected_update_weights = jnp.array([[[0.0, 0.0, 0.1], [0.0, 0.4, 0.0]]])

    self.assertTrue(jax.numpy.allclose(update_weights, expected_update_weights, rtol=1e-5, atol=1e-5))

  def test_reshape_and_update_weights_duplicate_indices_use_add_not_set(self):
    """A regression test for the `.set()` -> `.add()` scatter-safety fix.

    Forced-routing replay can legitimately produce duplicate expert indices
    for the same token (e.g. two padding slots, which both remap to dummy
    index 0). `.set()` has undefined behavior for duplicate scatter indices,
    so we must use `.add()`. Since both duplicate slots carry a real,
    nonzero weight here, `.add()` and `.set()` produce different, checkable
    results: `.add()` sums to the total, `.set()` would keep only one.
    """
    config = DummyConfig()
    model = DummyRoutedMoE(config)

    # Token 0 has expert index 1 selected twice with different weights.
    weights = jnp.array([[[0.3, 0.7]]])  # (1, 1, 2)
    indices = jnp.array([[[1, 1]]])  # (1, 1, 2)

    update_weights = moe.RoutedMoE.reshape_and_update_weights(model, weights, indices, safe_updates=True)

    # `.add()` must sum both contributions at expert index 1.
    expected_update_weights = jnp.array([[[0.0, 1.0, 0.0]]])
    self.assertTrue(jax.numpy.allclose(update_weights, expected_update_weights, rtol=1e-5, atol=1e-5))


class CheckForcedRoutingSupportTest(unittest.TestCase):
  """Regression tests for the decoder_block validation gate: forced routing

  is supported (scanned or not) only for a fixed set of decoder_blocks.
  """

  def test_supported_decoder_blocks_are_allowed(self):
    for decoder_block in (
        ctypes.DecoderBlockType.QWEN3_5,
        ctypes.DecoderBlockType.MIXTRAL,
        ctypes.DecoderBlockType.GEMMA4,
        ctypes.DecoderBlockType.DEEPSEEK41,
    ):
      check_forced_routing_support(decoder_block)  # must not raise

  def test_unsupported_decoder_blocks_raise(self):
    for decoder_block in (
        ctypes.DecoderBlockType.QWEN3_MOE,
        ctypes.DecoderBlockType.QWEN3_NEXT,
        ctypes.DecoderBlockType.LLAMA4,
        ctypes.DecoderBlockType.ENVY,
        ctypes.DecoderBlockType.DEEPSEEK,
        ctypes.DecoderBlockType.DEEPSEEK4,
        ctypes.DecoderBlockType.DEFAULT,
    ):
      with self.assertRaises(NotImplementedError):
        check_forced_routing_support(decoder_block)


class ReturnRoutedExpertsConfigTest(unittest.TestCase):
  """`return_routed_experts` has to be a real config field, reachable from a real config.

  moe.fused_moe_matmul reads it as a plain attribute, so if the field is ever dropped
  the read raises AttributeError for every fused MoE layer. Declaring it is also what
  keeps routing capture switchable at all: with the field pinned to False no layer sows
  `selected_experts` and the decoder leaves `expert_indices` out of its return tuple.
  """

  def test_defaults_to_false(self):
    self.assertIs(_init_test_cfg().return_routed_experts, False)

  def test_can_be_enabled(self):
    self.assertIs(_init_test_cfg(return_routed_experts=True).return_routed_experts, True)


class UnsupportedConfigGuardTest(unittest.TestCase):
  """Configurations forced routing rejects must fail loudly, not silently

  drop the replayed routing and train on normally-routed tokens.
  """

  def setUp(self):
    os.environ["NEW_MODEL_DESIGN"] = "1"
    os.environ["SKIP_JAX_PRECOMPILE"] = "1"
    self.seq_len, self.batch_size, self.top_k = 8, 1, 2

  def test_gemma4_scanned_rejects_forced_routing(self):
    cfg = _init_test_cfg(
        extra_args=["attention=dot_product"],
        model_name="gemma4-26b",
        **_tiny_moe_dims(self.seq_len, self.batch_size, 4, self.top_k),
        run_name="test_router_replay_guard_gemma4_scan",
        base_num_decoder_layers=2,
        num_decoder_layers=2,
        scan_layers=True,
    )
    mesh = Mesh(maxtext_utils.create_device_mesh(cfg), cfg.mesh_axes)
    ids = jnp.ones((self.batch_size, self.seq_len), dtype=jnp.int32)
    positions = jnp.arange(self.seq_len, dtype=jnp.int32)[None, :]
    segmentation = jnp.ones((self.batch_size, self.seq_len), dtype=jnp.int32)
    forced = jnp.zeros((self.batch_size, self.seq_len, self.top_k), dtype=jnp.int32)
    model = models.transformer_as_linen(config=cfg, mesh=mesh, quant=None, model_mode="train")
    # The guard raises while tracing the decoder, before any layer runs, so shapes are enough: eval_shape traces init
    # and apply without executing them.
    params = jax.eval_shape(
        lambda: model.init(
            {"params": jax.random.PRNGKey(0), "dropout": jax.random.PRNGKey(1)},
            ids,
            positions,
            segmentation,
            enable_dropout=False,
        )
    )
    with self.assertRaisesRegex(NotImplementedError, "GEMMA4"):
      jax.eval_shape(
          lambda p: model.apply(
              p,
              ids,
              positions,
              segmentation,
              enable_dropout=False,
              forced_routed_experts=forced,
          ),
          params,
      )


class ReshapeForcedRoutedExpertsForScanTest(unittest.TestCase):
  """Regression tests for the scan-xs reshape used to support forced routing

  with scan_layers=True (see check_forced_routing_support in configs/types.py
  for which decoder_blocks).
  """

  def test_4d_input_preserves_per_layer_values_in_scan_order(self):
    """Homogeneous-MoE case (e.g.

    QWEN3_5): every sub-layer in the cycle is MoE, so layers_per_cycle ==
    cycle_interval and num_layers == num_decoder_layers.
    """
    num_decoder_layers = 8
    cycle_interval = 4
    scan_length = num_decoder_layers // cycle_interval
    batch, seq, top_k = 2, 3, 2

    # [batch, seq, num_layers, top_k], where every entry for layer L is L.
    layer_ids = jnp.arange(num_decoder_layers, dtype=jnp.int32)
    forced_routed_experts = jnp.broadcast_to(layer_ids[None, None, :, None], (batch, seq, num_decoder_layers, top_k))

    scanned = reshape_forced_routed_experts_for_scan(
        forced_routed_experts,
        num_layers=num_decoder_layers,
        scan_length=scan_length,
        layers_per_cycle=cycle_interval,
    )

    self.assertEqual(scanned.shape, (scan_length, cycle_interval, batch, seq, top_k))
    # Layer L must land at scanned[L // cycle_interval, L % cycle_interval],
    # since jax.lax.scan slices axis 0 (scan_length) automatically per outer
    # iteration, then the ScannableBlock's static loop indexes axis 0 of the
    # remaining [cycle_interval, ...] chunk by sub-layer position.
    for layer in range(num_decoder_layers):
      cycle_idx, sub_idx = divmod(layer, cycle_interval)
      self.assertTrue(
          (scanned[cycle_idx, sub_idx] == layer).all(),
          f"layer {layer} landed in the wrong scan slot",
      )

  def test_3d_input_broadcasts_same_routing_to_every_layer(self):
    num_layers = 4
    layers_per_cycle = 4
    scan_length = num_layers // layers_per_cycle
    batch, seq, top_k = 1, 2, 2

    forced_routed_experts = jnp.array([[[1, 3], [0, 2]]])  # [batch, seq, top_k]

    scanned = reshape_forced_routed_experts_for_scan(
        forced_routed_experts,
        num_layers=num_layers,
        scan_length=scan_length,
        layers_per_cycle=layers_per_cycle,
    )

    self.assertEqual(scanned.shape, (scan_length, layers_per_cycle, batch, seq, top_k))
    for sub_idx in range(layers_per_cycle):
      self.assertTrue((scanned[0, sub_idx] == forced_routed_experts).all())

  def test_rejects_unexpected_ndim(self):
    """Only 3D ([batch, seq, top_k]) or 4D ([batch, seq, num_layers,

    top_k]) forced_routed_experts are valid; anything else (a caller bug,
    e.g. an unbatched or over-batched array) must raise, not silently
    misroute or crash deeper in the stack.
    """
    for bad_shape in ((4,), (2, 4), (2, 4, 8, 2, 1)):  # ndim 1, 2, 5
      with self.assertRaises(ValueError):
        reshape_forced_routed_experts_for_scan(
            jnp.zeros(bad_shape, dtype=jnp.int32),
            num_layers=4,
            scan_length=1,
            layers_per_cycle=4,
        )


class TrainerRouterReplayTest(unittest.TestCase):
  """Integration tests: forced routing threaded end-to-end through

  train.loss_fn, both unscanned and scanned, across every architecture that
  supports it (see check_forced_routing_support in configs/types.py).
  """

  def setUp(self):
    os.environ["NEW_MODEL_DESIGN"] = "1"
    os.environ["SKIP_JAX_PRECOMPILE"] = "1"

  def _assert_forced_routing_loss_finite(self, cfg, seq_len, forced_experts, label):
    """Builds a real model for `cfg`, runs train.loss_fn with a batch carrying

    `forced_experts`, and asserts the resulting loss is not NaN.
    """
    devices_array = maxtext_utils.create_device_mesh(cfg)
    mesh = Mesh(devices_array, cfg.mesh_axes)
    rng = jax.random.PRNGKey(42)
    batch_rows = _batch_rows(cfg)

    tokens = jnp.array(([10, 20, 30, 40] * ((seq_len // 4) + 1))[:seq_len], dtype=jnp.int32)
    inputs = jnp.tile(jnp.expand_dims(tokens, axis=0), (batch_rows, 1))
    positions = jnp.tile(
        jnp.expand_dims(jnp.arange(seq_len, dtype=jnp.int32), axis=0),
        (batch_rows, 1),
    )
    segmentation = jnp.ones((batch_rows, seq_len), dtype=jnp.int32)
    targets = jnp.roll(inputs, -1, axis=-1)

    data_batch = {
        "inputs": inputs,
        "inputs_position": positions,
        "inputs_segmentation": segmentation,
        "targets": targets,
        "targets_segmentation": segmentation,
        "forced_routed_experts": forced_experts,
    }

    rngs = maxtext_utils_nnx.create_nnx_rngs(cfg, rng_key=rng)
    with nn_partitioning.axis_rules(cfg.logical_axis_rules):
      model = model_creation_utils.from_config(cfg, mesh=mesh, rngs=rngs, model_mode=ctypes.MODEL_MODE_TRAIN)
    loss = _jit_loss_fn(model, cfg)(data_batch)

    self.assertIsNotNone(loss)
    self.assertFalse(jnp.isnan(loss), "Loss must not be NaN")
    print(f"\n[Trainer Router Replay][{label}] Computed loss with forced routing" f" + padding: {loss}")
    return loss

  def _build_model(self, cfg):
    """Builds the model for `cfg` from a fixed seed."""
    mesh = Mesh(maxtext_utils.create_device_mesh(cfg), cfg.mesh_axes)
    rngs = maxtext_utils_nnx.create_nnx_rngs(cfg, rng_key=jax.random.PRNGKey(42))
    with nn_partitioning.axis_rules(cfg.logical_axis_rules):
      return model_creation_utils.from_config(cfg, mesh=mesh, rngs=rngs, model_mode=ctypes.MODEL_MODE_TRAIN)

  def _loss_for_routing(self, cfg, seq_len, forced_experts, loss_fn):
    """train.loss_fn for one routing via `loss_fn` (from _jit_loss_fn), whose fixed params make losses compare."""
    batch_rows = _batch_rows(cfg)
    tokens = jnp.array(([10, 20, 30, 40] * ((seq_len // 4) + 1))[:seq_len], dtype=jnp.int32)
    inputs = jnp.tile(jnp.expand_dims(tokens, axis=0), (batch_rows, 1))
    positions = jnp.tile(
        jnp.expand_dims(jnp.arange(seq_len, dtype=jnp.int32), axis=0),
        (batch_rows, 1),
    )
    segmentation = jnp.ones((batch_rows, seq_len), dtype=jnp.int32)

    data_batch = {
        "inputs": inputs,
        "inputs_position": positions,
        "inputs_segmentation": segmentation,
        "targets": jnp.roll(inputs, -1, axis=-1),
        "targets_segmentation": segmentation,
    }
    if forced_experts is not None:
      data_batch["forced_routed_experts"] = forced_experts
    return float(loss_fn(data_batch))

  def _assert_routing_is_load_bearing(self, cfg, seq_len, forced_a, forced_b, label):
    """Two different replays must give two different losses.

    Every "loss is finite" assertion in this class also passes when
    forced_routed_experts is silently dropped anywhere along the chain from
    train.loss_fn down to RoutedMoE.get_topk, because the model just routes
    normally. This is the assertion that actually pins the plumbing.
    """
    loss_fn = _jit_loss_fn(self._build_model(cfg), cfg)
    loss_a = self._loss_for_routing(cfg, seq_len, forced_a, loss_fn)
    loss_b = self._loss_for_routing(cfg, seq_len, forced_b, loss_fn)
    loss_none = self._loss_for_routing(cfg, seq_len, None, loss_fn)
    print(f"\n[Router Replay][{label}] a={loss_a} b={loss_b} unforced={loss_none}")
    self.assertNotAlmostEqual(
        loss_a,
        loss_b,
        places=4,
        msg=f"[{label}] two different replays gave the same loss",
    )
    self.assertNotAlmostEqual(
        loss_a,
        loss_none,
        places=4,
        msg=f"[{label}] replay matched the unforced loss",
    )

  def test_loss_fn_with_forced_routed_experts(self):
    seq_len, batch_size, top_k, num_experts = 16, 2, 2, 4
    cfg = _init_test_cfg(
        extra_args=["attention=flash"],
        **_tiny_qwen35_kwargs(
            seq_len,
            batch_size,
            num_experts,
            top_k,
            run_name="test_trainer_router_replay",
            base_num_decoder_layers=1,
            num_decoder_layers=1,
            scan_layers=False,
        ),
    )

    # Synthetic forced routed experts: [batch, seq_len, top_k]
    forced_experts = jnp.zeros((_batch_rows(cfg), seq_len, top_k), dtype=jnp.int32)
    forced_experts = forced_experts.at[:, :, 0].set(1)
    forced_experts = forced_experts.at[:, :, 1].set(3)
    # Mark the last two tokens of every sequence as padding (-1) in every
    # expert slot, exercising the padding-mask/scatter-safety/NaN-guard code
    # paths end-to-end, not just in isolated unit tests.
    forced_experts = forced_experts.at[:, -2:, :].set(-1)

    self._assert_forced_routing_loss_finite(cfg, seq_len, forced_experts, "qwen3.5")

  def _qwen35_cfg(self, seq_len, batch_size, num_experts, top_k, run_name, **overrides):
    return _init_test_cfg(
        extra_args=["attention=dot_product"],
        **_tiny_qwen35_kwargs(
            seq_len,
            batch_size,
            num_experts,
            top_k,
            run_name=run_name,
            weight_dtype="float32",
            dtype="float32",
            **overrides,
        ),
    )

  def test_different_replays_give_different_losses_unscanned(self):
    seq_len, batch_size, top_k, num_experts = 8, 1, 2, 4
    cfg = self._qwen35_cfg(
        seq_len,
        batch_size,
        num_experts,
        top_k,
        "test_router_replay_differential",
        base_num_decoder_layers=1,
        num_decoder_layers=1,
        scan_layers=False,
    )
    batch_rows = _batch_rows(cfg)
    a = jnp.tile(jnp.array([0, 1], jnp.int32), (batch_rows, seq_len, 1))
    b = jnp.tile(jnp.array([2, 3], jnp.int32), (batch_rows, seq_len, 1))
    self._assert_routing_is_load_bearing(cfg, seq_len, a, b, "qwen3.5 unscanned")

  def test_per_layer_routing_is_not_broadcast_unscanned(self):
    """4D per-layer replay must land layer L's routing on layer L.

    Reversing the layer axis has to change the loss; if the slicing collapsed
    to a broadcast of one layer, both orders would agree.
    """
    seq_len, batch_size, top_k, num_experts, layers = 8, 1, 2, 4, 2
    cfg = self._qwen35_cfg(
        seq_len,
        batch_size,
        num_experts,
        top_k,
        "test_router_replay_per_layer_unscanned",
        base_num_decoder_layers=layers,
        num_decoder_layers=layers,
        scan_layers=False,
    )
    batch_rows = _batch_rows(cfg)
    per_layer = jnp.stack(
        [
            jnp.full((batch_rows, seq_len, top_k), 0, jnp.int32),
            jnp.full((batch_rows, seq_len, top_k), 3, jnp.int32),
        ],
        axis=2,
    )
    self._assert_routing_is_load_bearing(
        cfg,
        seq_len,
        per_layer,
        per_layer[:, :, ::-1, :],
        "qwen3.5 unscanned per-layer",
    )

  def test_per_layer_routing_is_not_broadcast_scanned(self):
    """Same, through jax.lax.scan's xs -- the path that reshapes to

    [scan_length, layers_per_cycle, ...].
    """
    seq_len, batch_size, top_k, num_experts = 8, 1, 2, 4
    cycle_interval, layers = 2, 4
    cfg = self._qwen35_cfg(
        seq_len,
        batch_size,
        num_experts,
        top_k,
        "test_router_replay_per_layer_scanned",
        base_num_decoder_layers=layers,
        num_decoder_layers=layers,
        inhomogeneous_layer_cycle_interval=cycle_interval,
    )
    layer_ids = jnp.arange(layers, dtype=jnp.int32) % num_experts
    per_layer = jnp.broadcast_to(layer_ids[None, None, :, None], (_batch_rows(cfg), seq_len, layers, top_k))
    self._assert_routing_is_load_bearing(
        cfg,
        seq_len,
        per_layer,
        per_layer[:, :, ::-1, :],
        "qwen3.5 scanned per-layer",
    )

  def test_per_layer_routing_reaches_the_scan_remainder_block(self):
    """Layers past the last whole cycle live in a separate remainder block."""
    seq_len, batch_size, top_k, num_experts = 8, 1, 2, 4
    cycle_interval, layers = 2, 3
    cfg = self._qwen35_cfg(
        seq_len,
        batch_size,
        num_experts,
        top_k,
        "test_router_replay_scan_remainder",
        base_num_decoder_layers=layers,
        num_decoder_layers=layers,
        inhomogeneous_layer_cycle_interval=cycle_interval,
    )
    shared = jnp.zeros((_batch_rows(cfg), seq_len, layers, top_k), dtype=jnp.int32)
    a = shared.at[:, :, -1, :].set(1)
    b = shared.at[:, :, -1, :].set(3)
    self._assert_routing_is_load_bearing(cfg, seq_len, a, b, "qwen3.5 scan remainder")

  # Slow (~5-10 min on CI CPU: two 8-layer models). On every PR, scanned per-layer routing and the remainder block run
  # in test_per_layer_routing_is_not_broadcast_scanned and test_per_layer_routing_reaches_the_scan_remainder_block,
  # and the layer -> scan-slot mapping is pinned by test_4d_input_preserves_per_layer_values_in_scan_order.
  @pytest.mark.scheduled_only
  def test_scanned_routing_matches_unscanned_with_several_local_layers_and_a_remainder(self):
    """Each sub-layer of a scanned block must replay its own layer's routing.

    With a cycle of 3 every block scans two local layers, and 8 layers leave a
    two-layer remainder block, so a slice sent to the wrong local layer, block
    or remainder layer moves the loss away from the unscanned model's, which
    gets the same weights and indexes the routing by layer directly.
    """
    seq_len, batch_size, top_k, num_experts = 8, 1, 2, 4
    cycle_interval, layers = 3, 8
    kwargs = {
        "base_num_decoder_layers": layers,
        "num_decoder_layers": layers,
        "inhomogeneous_layer_cycle_interval": cycle_interval,
    }
    scanned_cfg = self._qwen35_cfg(
        seq_len, batch_size, num_experts, top_k, "test_router_replay_scan_parity", scan_layers=True, **kwargs
    )
    unscanned_cfg = self._qwen35_cfg(
        seq_len, batch_size, num_experts, top_k, "test_router_replay_unscan_parity", scan_layers=False, **kwargs
    )
    scanned_model = self._build_model(scanned_cfg)
    unscanned_model = self._build_model(unscanned_cfg)
    unscanned_params = nnx.state(unscanned_model, nnx.Param)
    nnx.replace_by_pure_dict(
        unscanned_params,
        _unscan_qwen3_hybrid_params(
            nnx.state(scanned_model, nnx.Param).to_pure_dict(), cycle_interval, layers, scanned_cfg.param_scan_axis
        ),
    )
    nnx.update(unscanned_model, unscanned_params)

    # A distinct expert pair per layer: layer l routes to experts l and l + 1 (mod num_experts).
    layer_ids = jnp.arange(layers, dtype=jnp.int32)
    pairs = jnp.stack([layer_ids % num_experts, (layer_ids + 1) % num_experts], axis=-1)
    routing = jnp.broadcast_to(pairs[None, None], (_batch_rows(scanned_cfg), seq_len, layers, top_k))
    unscanned_loss_fn = _jit_loss_fn(unscanned_model, unscanned_cfg)
    unscanned_loss = self._loss_for_routing(unscanned_cfg, seq_len, routing, unscanned_loss_fn)
    scanned_loss = self._loss_for_routing(scanned_cfg, seq_len, routing, _jit_loss_fn(scanned_model, scanned_cfg))
    self.assertAlmostEqual(scanned_loss, unscanned_loss, places=4)

    # The comparison can only catch a mix-up if swapping two local layers' routing moves the loss.
    swapped = routing.at[:, :, [0, 1], :].set(routing[:, :, [1, 0], :])
    self.assertNotAlmostEqual(
        self._loss_for_routing(unscanned_cfg, seq_len, swapped, unscanned_loss_fn), unscanned_loss, places=4
    )

  def test_loss_fn_with_forced_routed_experts_gemma4(self):
    """Gemma4 is supported unscanned only (its scanned path raises), and it is

    the one supported block that derives weights from softmaxed gate logits
    rather than the raw ones.
    """
    seq_len, batch_size, top_k, num_experts = 16, 2, 2, 4
    cfg = _init_test_cfg(
        extra_args=["attention=dot_product"],
        model_name="gemma4-26b",
        **_tiny_moe_dims(seq_len, batch_size, num_experts, top_k),
        run_name="test_trainer_router_replay_gemma4",
        base_num_decoder_layers=1,
        num_decoder_layers=1,
        scan_layers=False,
    )

    forced_experts = jnp.zeros((_batch_rows(cfg), seq_len, top_k), dtype=jnp.int32)
    forced_experts = forced_experts.at[:, :, 0].set(1)
    forced_experts = forced_experts.at[:, :, 1].set(3)
    forced_experts = forced_experts.at[:, -2:, :].set(-1)

    self._assert_forced_routing_loss_finite(cfg, seq_len, forced_experts, "gemma4")

  def test_loss_fn_with_forced_routed_experts_scanned_qwen3_5(self):
    """Qwen3.5 supports forced routing together with `scan_layers=True` (see

    `check_forced_routing_support` in configs/types.py for the full list of
    supported decoder_blocks). This exercises that scanned path end-to-end:
    forced_routed_experts is threaded through jax.lax.scan's xs (one slice
    per layer) instead of being broadcast.
    """
    seq_len, batch_size, top_k, num_experts = 16, 2, 2, 4
    cycle_interval = 4
    num_layers = 2 * cycle_interval  # 2 scan iterations of one cycle each.

    cfg = _init_test_cfg(
        extra_args=["attention=dot_product"],
        **_tiny_qwen35_kwargs(
            seq_len,
            batch_size,
            num_experts,
            top_k,
            run_name="test_trainer_router_replay_scanned_qwen3_5",
            base_num_decoder_layers=num_layers,
            num_decoder_layers=num_layers,
            inhomogeneous_layer_cycle_interval=cycle_interval,
        ),
    )

    # Synthetic forced routed experts, one distinct value per layer:
    # [batch, seq_len, num_layers, top_k].
    layer_ids = jnp.arange(num_layers, dtype=jnp.int32)
    forced_experts = jnp.broadcast_to(
        layer_ids[None, None, :, None] % num_experts,
        (_batch_rows(cfg), seq_len, num_layers, top_k),
    )
    forced_experts = forced_experts.at[:, -2:, :, :].set(-1)

    self._assert_forced_routing_loss_finite(cfg, seq_len, forced_experts, "scanned qwen3.5")

  def test_loss_fn_with_forced_routed_experts_scanned_mixtral(self):
    """Mixtral has no ScannableBlock wrapper: every scan iteration is exactly

    one (always-MoE) decoder layer, so this exercises the "no per-cycle
    nesting" branch of the scan wiring (layers_per_cycle=1, squeezed).
    """
    seq_len, batch_size, top_k, num_experts = 16, 2, 2, 4
    num_layers = 4  # 4 scan iterations of 1 layer each (cycle_interval=1).

    cfg = _init_test_cfg(
        extra_args=["attention=dot_product"],
        run_name="test_trainer_router_replay_scanned_mixtral",
        base_num_decoder_layers=num_layers,
        num_decoder_layers=num_layers,
        model_name="qwen3-30b-a3b",
        decoder_block="mixtral",
        norm_topk_prob=False,
        **_tiny_moe_dims(seq_len, batch_size, num_experts, top_k),
    )

    # One distinct forced routing per layer: [batch, seq_len, num_layers, top_k].
    layer_ids = jnp.arange(num_layers, dtype=jnp.int32)
    forced_experts = jnp.broadcast_to(
        layer_ids[None, None, :, None] % num_experts,
        (_batch_rows(cfg), seq_len, num_layers, top_k),
    )
    forced_experts = forced_experts.at[:, -2:, :, :].set(-1)

    self._assert_forced_routing_loss_finite(cfg, seq_len, forced_experts, "scanned mixtral")

  def test_forced_routing_reproduces_unforced_output_when_all_experts_selected(
      self,
  ):
    """Replay identity: replaying the routing the model would have chosen must

    reproduce the unforced forward pass.

    Using num_experts_per_tok == num_experts makes the selected *set* the full
    expert set no matter what the gate scores, so `arange(num_experts)` is
    exactly what the router picks. The per-slot order differs, but the combine
    is a weighted sum over experts and so is order-invariant -- meaning forced
    and unforced must agree.
    """
    seq_len, batch_size, num_experts = 8, 2, 4
    top_k = num_experts

    def build_cfg(run_name):
      return _init_test_cfg(
          extra_args=["attention=dot_product"],
          **_tiny_qwen35_kwargs(
              seq_len,
              batch_size,
              num_experts,
              top_k,
              run_name=run_name,
              base_num_decoder_layers=1,
              num_decoder_layers=1,
              scan_layers=False,
              weight_dtype="float32",
              dtype="float32",
          ),
      )

    cfg = build_cfg("test_router_replay_identity")
    devices_array = maxtext_utils.create_device_mesh(cfg)
    mesh = Mesh(devices_array, cfg.mesh_axes)

    tokens = jnp.array(([10, 20, 30, 40] * ((seq_len // 4) + 1))[:seq_len], dtype=jnp.int32)
    inputs = jnp.tile(jnp.expand_dims(tokens, axis=0), (batch_size, 1))
    positions = jnp.tile(
        jnp.expand_dims(jnp.arange(seq_len, dtype=jnp.int32), axis=0),
        (batch_size, 1),
    )
    segmentation = jnp.ones((batch_size, seq_len), dtype=jnp.int32)

    model = models.transformer_as_linen(config=cfg, mesh=mesh, quant=None, model_mode="train")
    init_params_rng, init_dropout_rng = jax.random.split(jax.random.PRNGKey(0))
    # Jitted: an eager linen init/apply runs the whole model op by op.
    params = jax.jit(lambda rngs: model.init(rngs, inputs, positions, segmentation, enable_dropout=False))(
        {"params": init_params_rng, "dropout": init_dropout_rng}
    )

    @jax.jit
    def _logits(params, forced):
      return model.apply(
          params,
          inputs,
          positions,
          segmentation,
          enable_dropout=False,
          forced_routed_experts=forced,
      )

    def logits_for(forced):
      return _logits(params, forced)

    all_experts = jnp.broadcast_to(
        jnp.arange(num_experts, dtype=jnp.int32)[None, None, :],
        (batch_size, seq_len, top_k),
    )

    unforced_logits = logits_for(None)
    forced_logits = logits_for(all_experts)

    self.assertEqual(unforced_logits.shape, forced_logits.shape)
    self.assertTrue(
        jnp.allclose(unforced_logits, forced_logits, rtol=2e-4, atol=2e-4),
        "Replaying the router's own choice must reproduce the unforced logits;"
        " max abs diff"
        f" {float(jnp.max(jnp.abs(unforced_logits - forced_logits)))}",
    )


class GetTopkUnforcedRegressionTest(unittest.TestCase):
  """Guards that adding forced routing did not change the *unforced* path.

  Both cases below regressed when the forced-routing branch was first wrapped
  around get_topk's body: `norm_topk_prob` escaped the non-DeepSeek `else`, and
  `per_expert_scale` became nested inside `if norm_topk_prob`.
  """

  def test_deepseek_scaling_is_not_renormalized_by_norm_topk_prob(self):
    # deepseek4-284b sets decoder_block=deepseek4, routed_score_func=sqrtsoftplus
    # and norm_topk_prob=true simultaneously. deepseek_scale_weights already
    # normalizes and then applies routed_scaling_factor, so norm_topk_prob must
    # NOT run again and cancel it out.
    config = DummyConfig(
        model_name="deepseek3-671b",
        decoder_block=ctypes.DecoderBlockType.DEEPSEEK4,
    )
    config.routed_score_func = "sqrtsoftplus"
    config.norm_topk_prob = True
    config.routed_scaling_factor = 2.5
    model = DummyRoutedMoE(config)

    gate_logits = jnp.array([[[1.0, 2.0, 0.5]]])
    top_k_weights, _ = moe.RoutedMoE.get_topk(model, gate_logits, gate_logits)

    self.assertAlmostEqual(
        float(jnp.sum(top_k_weights)),
        config.routed_scaling_factor,
        places=4,
        msg=("DeepSeek weights must keep routed_scaling_factor; norm_topk_prob" " must not re-normalize them."),
    )

  def test_per_expert_scale_applies_when_norm_topk_prob_is_false(self):
    # per_expert_scale only exists for GEMMA4. It is independent of
    # norm_topk_prob and must be applied either way.
    scale = [10.0, 20.0, 30.0]
    config = DummyConfig(decoder_block=ctypes.DecoderBlockType.GEMMA4)
    config.norm_topk_prob = False
    model = DummyRoutedMoE(config, per_expert_scale=scale)

    gate_logits = jnp.array([[[1.0, 2.0, 0.5]]])
    top_k_weights, top_k_indices = moe.RoutedMoE.get_topk(model, gate_logits, gate_logits)

    unscaled_model = DummyRoutedMoE(DummyConfig(decoder_block=ctypes.DecoderBlockType.GEMMA4))
    unscaled_weights, _ = moe.RoutedMoE.get_topk(unscaled_model, gate_logits, gate_logits)
    expected = unscaled_weights * jnp.take_along_axis(jnp.asarray(scale)[None, None, :], top_k_indices, axis=-1)

    self.assertTrue(
        jnp.allclose(top_k_weights, expected, rtol=1e-5, atol=1e-5),
        "per_expert_scale must be applied even when norm_topk_prob is False.",
    )

  def test_per_expert_scale_applies_when_norm_topk_prob_is_true(self):
    scale = [10.0, 20.0, 30.0]
    config = DummyConfig(decoder_block=ctypes.DecoderBlockType.GEMMA4)
    config.norm_topk_prob = True
    model = DummyRoutedMoE(config, per_expert_scale=scale)

    gate_logits = jnp.array([[[1.0, 2.0, 0.5]]])
    top_k_weights, top_k_indices = moe.RoutedMoE.get_topk(model, gate_logits, gate_logits)

    # Normalization happens before scaling, so dividing the scale back out must
    # leave weights summing to 1.
    applied = jnp.take_along_axis(jnp.asarray(scale)[None, None, :], top_k_indices, axis=-1)
    self.assertAlmostEqual(float(jnp.sum(top_k_weights / applied)), 1.0, places=4)


class PaddingExcludedFromSoftmaxTest(unittest.TestCase):
  """Padding must not enter the top-k softmax denominator.

  Gathering with a -1 index wraps to the last expert, and softmaxing that
  value before masking rescales the *real* slots. With norm_topk_prob the
  renormalization happens to cancel it, but Mixtral is supported and defaults
  to norm_topk_prob=false, so the error survives there.
  """

  def _weights(
      self,
      forced,
      norm_topk_prob,
      decoder_block=ctypes.DecoderBlockType.MIXTRAL,
  ):
    """Computes top-k routing weights with forced routed experts."""
    config = DummyConfig(model_name="qwen3-30b-a3b", decoder_block=decoder_block)
    config.norm_topk_prob = norm_topk_prob
    config.routed_scaling_factor = 1.0
    # Expert 2 has a large logit; it is the one -1 wraps onto.
    gate_logits = jnp.array([[[0.0, 1.0, 5.0]]])
    weights, _ = moe.RoutedMoE.get_topk(
        DummyRoutedMoE(config),
        gate_logits,
        gate_logits,
        forced_routed_experts=forced,
    )
    return weights

  def test_single_real_expert_keeps_full_weight(self):
    # One real slot (expert 1) and one padding slot. The real slot is the only
    # thing routed to, so after softmax it must carry all the weight.
    weights = self._weights(jnp.array([[[1, -1]]]), norm_topk_prob=False)
    self.assertAlmostEqual(float(weights[0, 0, 0]), 1.0, places=5)
    self.assertEqual(float(weights[0, 0, 1]), 0.0)

  def test_fully_padded_token_is_zero_not_nan(self):
    weights = self._weights(jnp.array([[[-1, -1]]]), norm_topk_prob=False)
    self.assertFalse(bool(jnp.any(jnp.isnan(weights))))
    self.assertEqual(float(jnp.sum(weights)), 0.0)

  def test_unpadded_forced_routing_is_unaffected(self):
    """The masking must not perturb the no-padding case."""
    weights = self._weights(jnp.array([[[1, 2]]]), norm_topk_prob=False)
    expected = jax.nn.softmax(jnp.array([1.0, 5.0]))
    self.assertTrue(jnp.allclose(weights[0, 0], expected, rtol=1e-5, atol=1e-5))


class ForcedRoutingGradientTest(unittest.TestCase):
  """Replay must not cut the gradient to the router.

  The weights are still derived from gate_logits, so the gate must keep
  learning under replay. A stray stop_gradient or an over-broad mask would
  silently freeze the router and break RL training while every forward-only
  test stayed green.
  """

  def test_gate_logits_receive_gradient_under_forced_routing(self):
    config = DummyConfig(model_name="qwen3-30b-a3b", decoder_block=ctypes.DecoderBlockType.MIXTRAL)
    config.routed_scaling_factor = 1.0
    model = DummyRoutedMoE(config)
    forced = jnp.array([[[1, -1], [0, 2]]])

    def loss(gate_logits):
      weights, _ = moe.RoutedMoE.get_topk(model, gate_logits, gate_logits, forced_routed_experts=forced)
      return jnp.sum(weights**2)

    grads = jax.grad(loss)(jnp.array([[[0.0, 1.0, 5.0], [2.0, 0.5, 1.0]]]))
    self.assertTrue(bool(jnp.all(jnp.isfinite(grads))))
    self.assertGreater(float(jnp.max(jnp.abs(grads))), 0.0)

  def test_fully_padded_token_has_zero_gradient(self):
    config = DummyConfig(model_name="qwen3-30b-a3b", decoder_block=ctypes.DecoderBlockType.MIXTRAL)
    config.routed_scaling_factor = 1.0
    model = DummyRoutedMoE(config)

    def loss(gate_logits):
      weights, _ = moe.RoutedMoE.get_topk(
          model,
          gate_logits,
          gate_logits,
          forced_routed_experts=jnp.array([[[-1, -1]]]),
      )
      return jnp.sum(weights**2)

    grads = jax.grad(loss)(jnp.array([[[0.0, 1.0, 5.0]]]))
    self.assertTrue(bool(jnp.all(grads == 0.0)))


class OutOfRangeExpertIdTest(unittest.TestCase):
  """An expert id outside [0, num_experts) must behave like an unused slot.

  Before this was masked, take_along_axis clamped the gather while the scatter
  in reshape_and_update_weights dropped the index, producing a NaN loss that
  silently poisoned the whole accumulated gradient.
  """

  def _model(self):
    config = DummyConfig(model_name="qwen3-30b-a3b", decoder_block=ctypes.DecoderBlockType.MIXTRAL)
    config.routed_scaling_factor = 1.0
    model = DummyRoutedMoE(config)
    model.num_experts = 4
    return model

  def test_out_of_range_id_is_masked_not_nan(self):
    gate_logits = jnp.array([[[0.0, 1.0, 5.0, 2.0]]])
    weights, _ = moe.RoutedMoE.get_topk(
        self._model(),
        gate_logits,
        gate_logits,
        forced_routed_experts=jnp.array([[[1, 9]]]),
    )
    self.assertFalse(bool(jnp.any(jnp.isnan(weights))))
    # The one valid slot keeps all the weight, exactly as for a -1 slot.
    self.assertAlmostEqual(float(weights[0, 0, 0]), 1.0, places=5)
    self.assertEqual(float(weights[0, 0, 1]), 0.0)

  def test_out_of_range_matches_negative_sentinel(self):
    gate_logits = jnp.array([[[0.0, 1.0, 5.0, 2.0]]])
    oob, _ = moe.RoutedMoE.get_topk(
        self._model(),
        gate_logits,
        gate_logits,
        forced_routed_experts=jnp.array([[[1, 9]]]),
    )
    pad, _ = moe.RoutedMoE.get_topk(
        self._model(),
        gate_logits,
        gate_logits,
        forced_routed_experts=jnp.array([[[1, -1]]]),
    )
    self.assertTrue(jnp.allclose(oob, pad))


class LoadBalanceUpdatePaddingTest(unittest.TestCase):
  """Padding must not be attributed to expert 0.

  jnp.bincount clips out-of-range values, so the -1 sentinel used to land on
  expert 0 and skew the routed-bias update.
  """

  def test_padding_does_not_change_the_update(self):
    with_padding = moe.calculate_load_balance_updates(jnp.array([[[-1, -1], [0, 2]]]), 3, 0.1)
    without_padding = moe.calculate_load_balance_updates(jnp.array([[[0, 2]]]), 3, 0.1)
    self.assertTrue(jnp.array_equal(with_padding, without_padding))


class GetTopkForcedRoutingParityTest(unittest.TestCase):
  """Replaying the indices the unforced path selected must give the same weights."""

  def _assert_parity(self, config):
    """Asserts replaying the unforced indices reproduces the unforced weights."""
    model = DummyRoutedMoE(config)
    gate_logits = jnp.array([[[1.0, 2.0, 0.5], [0.25, -1.0, 3.0]]])

    unforced_weights, unforced_indices = moe.RoutedMoE.get_topk(model, gate_logits, gate_logits)
    forced_weights, forced_indices = moe.RoutedMoE.get_topk(
        model, gate_logits, gate_logits, forced_routed_experts=unforced_indices
    )

    self.assertTrue(jnp.array_equal(unforced_indices, forced_indices))
    self.assertTrue(
        jnp.allclose(unforced_weights, forced_weights, rtol=1e-5, atol=1e-5),
        f"forced weights {forced_weights} != unforced {unforced_weights}",
    )

  def test_parity_default_block(self):
    self._assert_parity(DummyConfig())

  def test_parity_default_block_with_norm_topk_prob(self):
    config = DummyConfig()
    config.norm_topk_prob = True
    self._assert_parity(config)

  def test_parity_gemma4(self):
    self._assert_parity(DummyConfig(decoder_block=ctypes.DecoderBlockType.GEMMA4))

  def _assert_deepseek41_parity(self, router_topk_matmul_vjp: bool):
    """Asserts DeepSeek-V4.1 forced routing gathers from pre_bias_logits, not biased gate_logits."""
    config = DummyConfig(
        model_name="deepseek4.1-flash",
        decoder_block=ctypes.DecoderBlockType.DEEPSEEK41,
    )
    config.routed_score_func = "sqrtsoftplus"
    config.routed_scaling_factor = 1.5
    config.norm_topk_prob = True
    config.router_topk_matmul_vjp = router_topk_matmul_vjp
    model = DummyRoutedMoE(config)

    # Bias flips the ranking in gate_logits relative to pre_bias_logits.
    pre_bias_logits = jnp.array([[[0.2, 1.5, 0.8], [1.2, 0.4, 2.0]]])
    bias = jnp.array([[[3.0, -2.0, 0.0], [0.0, 5.0, -3.0]]])
    gate_logits = pre_bias_logits + bias

    unforced_weights, unforced_indices = moe.RoutedMoE.get_topk(model, gate_logits, pre_bias_logits)
    forced_weights, forced_indices = moe.RoutedMoE.get_topk(
        model, gate_logits, pre_bias_logits, forced_routed_experts=unforced_indices
    )
    self.assertTrue(jnp.array_equal(unforced_indices, forced_indices))
    np.testing.assert_allclose(np.asarray(forced_weights), np.asarray(unforced_weights), rtol=1e-6, atol=1e-6)

    # Negative control: gathering from gate_logits directly would disagree substantially.
    wrong_raw = jnp.take_along_axis(gate_logits, unforced_indices, axis=-1)
    wrong_weights = wrong_raw / (wrong_raw.sum(-1, keepdims=True) + 1e-20) * config.routed_scaling_factor
    self.assertGreater(float(jnp.max(jnp.abs(forced_weights - wrong_weights))), 0.1)

    # Gradients flow strictly to pre_bias_logits, with zero gradient to selection-only gate_logits.
    def loss(gl, pbl):
      w, _ = moe.RoutedMoE.get_topk(model, gl, pbl, forced_routed_experts=unforced_indices)
      return jnp.sum(w**2)

    grad_gl, grad_pbl = jax.grad(loss, argnums=(0, 1))(gate_logits, pre_bias_logits)
    self.assertTrue(bool(jnp.all(grad_gl == 0.0)))
    self.assertGreater(float(jnp.max(jnp.abs(grad_pbl))), 0.0)

  def test_parity_deepseek41(self):
    self._assert_deepseek41_parity(router_topk_matmul_vjp=False)

  def test_parity_deepseek41_dense_vjp(self):
    self._assert_deepseek41_parity(router_topk_matmul_vjp=True)


# pylint: disable=attribute-defined-outside-init
class RaggedSortGuardTest(unittest.TestCase):
  """permute's standard (non-ragged) branch under forced routing.

  The ragged branch is supported too; see
  RaggedSortForcedRoutingEquivalenceTest for that one (tpu_only).
  """

  def _permute_config(self, use_ragged_sort, use_ring_of_experts):
    """Builds a DummyConfig with the attributes permute() reads."""
    config = DummyConfig()
    config.load_balance_loss_weight = 0.0
    config.routed_bias = False
    config.routed_bias_update_rate = 0.0
    config.num_experts = 3
    config.use_ragged_sort = use_ragged_sort
    config.use_ring_of_experts = use_ring_of_experts
    config.moe_use_direct_token_gather = False
    config.ragged_buffer_factor = 0.0
    return config

  def _make_model(self, config):
    model = DummyRoutedMoE(config)
    model.get_expert_parallelism_size = lambda: 1
    model.should_update_load_balance = lambda: False
    return model

  def _run_permute(self, model, forced_routed_experts):
    inputs = jnp.ones((1, 2, 4), dtype=jnp.float32)
    gate_logits = jnp.array([[[1.0, 2.0, 0.5], [0.25, -1.0, 3.0]]])
    return moe.RoutedMoE.permute(
        model,
        inputs,
        gate_logits,
        gate_logits,
        forced_routed_experts=forced_routed_experts,
    )

  def test_forced_routing_without_ragged_sort_is_allowed(self):
    model = self._make_model(self._permute_config(use_ragged_sort=False, use_ring_of_experts=True))
    forced = jnp.array([[[0, 1], [2, -1]]], dtype=jnp.int32)
    sorted_inputs = self._run_permute(model, forced)[0]
    self.assertEqual(sorted_inputs.shape[-1], 4)


class RaggedSortPaddingSentinelTest(unittest.TestCase):
  """Documents the ring_ragged_sort contract the -1 -> num_experts remap needs.

  NOTE: this asserts properties of the kernel expressions reproduced here; it
  does NOT execute maxtext's remap. Only the tpu_only equivalence test does.

  ring_ragged_sort orders slots with argsort but counts them with one_hot, and
  derives each shard's [start, end) window from a cumsum of those counts. -1
  satisfies only the counting half -- it sorts *before* expert 0 -- which
  shifts every window by the number of padding slots. num_experts satisfies
  both. These assertions mirror the kernel's own expressions
  (kernels/ragged/ragged_sort.py) so they fail if it stops holding.
  """

  NUM_EXPERTS = 3

  def _counts_and_order(self, flat_indices):
    counts = jax.nn.one_hot(flat_indices, self.NUM_EXPERTS, dtype=jnp.int32).sum(axis=0)
    return counts, jnp.argsort(flat_indices)

  def test_num_experts_sentinel_is_excluded_from_counts_and_sorts_last(self):
    real = jnp.array([0, 2, 1, 0], dtype=jnp.int32)
    padded = jnp.array([0, -1, 2, 1, -1, 0], dtype=jnp.int32)
    sentinel = jnp.where(padded < 0, self.NUM_EXPERTS, padded)

    counts, order = self._counts_and_order(sentinel)
    # Padding contributes nothing, so the counts equal the real-only counts.
    self.assertEqual(counts.tolist(), self._counts_and_order(real)[0].tolist())

    # Everything past group_offsets[num_experts] is padding, and nothing before
    # it is -- so no shard window can reach a padded slot.
    total_real = int(jnp.cumulative_sum(counts, include_initial=True)[self.NUM_EXPERTS])
    self.assertEqual(total_real, int(jnp.sum(padded >= 0)))
    reordered = padded[order]
    self.assertTrue(bool(jnp.all(reordered[:total_real] >= 0)))
    self.assertTrue(bool(jnp.all(reordered[total_real:] < 0)))

  def test_raw_negative_sentinel_would_desynchronize_the_windows(self):
    """Guards the reason for the remap: -1 breaks the offsets."""
    padded = jnp.array([0, -1, 2, 1, -1, 0], dtype=jnp.int32)
    counts, order = self._counts_and_order(padded)
    total_real = int(jnp.cumulative_sum(counts, include_initial=True)[self.NUM_EXPERTS])
    # The count is right, but padding sorts first, so the first `total_real`
    # rows are not the real ones.
    self.assertEqual(total_real, int(jnp.sum(padded >= 0)))
    self.assertFalse(bool(jnp.all(padded[order][:total_real] >= 0)))


class RaggedSortForcedRoutingEquivalenceTest(unittest.TestCase):
  """Forced routing must give the same MoE output with and without the ragged

  sort path. TPU-only: the ragged kernels require TPU, and use_ragged_sort
  additionally requires expert parallelism > 1.

  Mirrors moe_test.py::_run_ragged_sort_loss_and_grad, but drives both runs
  with a forced routing that contains -1 padding -- the case that desynchronized
  ring_ragged_sort's per-shard windows before the sentinel remap.
  """

  def _build_cfg(self, use_ragged_sort):
    return pyconfig.initialize(
        [None, get_test_config_path()],
        run_name=f"router_replay_ragged_{use_ragged_sort}_test",
        enable_checkpointing=False,
        log_config=False,
        skip_jax_distributed_system=True,
        model_name="qwen3-30b-a3b",
        num_experts=8,
        num_experts_per_tok=2,
        norm_topk_prob=False,
        override_model_config=True,
        base_emb_dim=1024 if jax.devices()[0].device_kind == "TPU7x" else 2048,
        base_mlp_dim=256,
        base_moe_mlp_dim=256,
        dtype="bfloat16",
        megablox=True,
        sparse_matmul=True,
        per_device_batch_size=1 if jax.device_count() >= 8 else 2,
        ici_expert_parallelism=2,
        use_ring_of_experts=True,
        max_target_length=64,
        float32_gate_logits=True,
        use_ragged_sort=use_ragged_sort,
        ragged_buffer_factor=-1.0,
    )

  @staticmethod
  def _build_model(cfg, mesh):
    return linen_wrappers.to_linen(
        moe.RoutedMoE,
        name="MoeBlock",
        config=cfg,
        num_experts=cfg.num_experts,
        num_experts_per_tok=cfg.num_experts_per_tok,
        mesh=mesh,
        kernel_init=nd_dense_init(1.0, "fan_in", "truncated_normal"),
        kernel_axes=("embed", "mlp"),
        intermediate_dim=cfg.mlp_dim,
        dtype=cfg.dtype,
    )

  @pytest.mark.tpu_only
  def test_ragged_sort_matches_non_ragged_under_forced_routing(self):
    rng_model, rng_hidden = jax.random.split(jax.random.PRNGKey(2345))
    device_count = jax.device_count()

    cfg_ref = self._build_cfg(use_ragged_sort=False)
    tokens = int(cfg_ref.per_device_batch_size) * device_count
    hidden_states = jax.random.uniform(
        rng_hidden,
        (tokens, cfg_ref.max_target_length, cfg_ref.base_emb_dim),
        dtype=cfg_ref.dtype,
    )

    # Replay a fixed routing, with the tail of every sequence marked unused so
    # the -1 padding path is exercised on both sides.
    top_k = cfg_ref.num_experts_per_tok
    forced = jnp.zeros((tokens, cfg_ref.max_target_length, top_k), dtype=jnp.int32)
    forced = forced.at[:, :, 0].set(1)
    if top_k > 1:
      forced = forced.at[:, :, 1].set(3)
    forced = forced.at[:, -8:, :].set(-1)

    def run(cfg, variables=None):
      mesh = Mesh(maxtext_utils.create_device_mesh(cfg), cfg.mesh_axes)
      model = self._build_model(cfg, mesh)
      with jax.set_mesh(mesh), nn_partitioning.axis_rules(cfg.logical_axis_rules):
        if variables is None:
          variables = linen_wrappers.init_variables(
              model,
              {"params": rng_model, "dropout": rng_model},
          )
        out, _, _ = jax.jit(lambda params, x, f: model.apply({"params": params}, x, forced_routed_experts=f))(
            variables["params"], hidden_states, forced
        )
      return out, variables

    out_ref, variables = run(cfg_ref)
    out_ragged, _ = run(self._build_cfg(use_ragged_sort=True), variables)

    self.assertTrue(
        jnp.allclose(
            out_ragged.astype(jnp.float32),
            out_ref.astype(jnp.float32),
            rtol=1e-2,
            atol=1e-2,
        ),
        msg=(
            "ragged sort output diverges from the non-ragged path under forced "
            "routing; max abs diff "
            f"{float(jnp.max(jnp.abs(out_ragged.astype(jnp.float32) - out_ref.astype(jnp.float32))))}"
        ),
    )


class DeepSeek41ForcedRoutingTest(unittest.TestCase):
  """DeepSeek-V4.1 forced routing unit, padding-scaling, and end-to-end parity tests."""

  def _tiny_ds41_cfg(self, *, run_name, scan_layers, remat_policy, ds41_activation_quant):
    return _init_test_cfg(
        run_name=run_name,
        override_model_config=True,
        model_name="deepseek4.1-flash",
        decoder_block="deepseek41",
        scan_layers=scan_layers,
        remat_policy=remat_policy,
        ds41_activation_quant=ds41_activation_quant,
        sparse_matmul=False,
        capacity_factor=-1,
        base_num_decoder_layers=7,
        num_decoder_layers=7,
        compress_ratios=[0, 2, 2, 2, 2, 1, 1],
        ds41_kv_source_layers=[1, 3, 5],
        ds41_index_source_layers=[1, 3, 5, 6],
        ds41_candidate_source_layer=5,
        ds41_candidate_topk_blocks=2,
        ds41_candidate_block_size=4,
        indexer_topk=3,
        indexer_n_heads=2,
        indexer_head_dim=32,
        sliding_window_size=4,
        q_lora_rank=32,
        o_groups=2,
        o_lora_rank=32,
        base_emb_dim=64,
        base_num_query_heads=4,
        base_num_kv_heads=1,
        head_dim=32,
        qk_rope_head_dim=16,
        base_mlp_dim=32,
        base_moe_mlp_dim=32,
        num_experts=4,
        num_experts_per_tok=2,
        mhc_expansion_rate=2,
        ds41_hc_sinkhorn_iters=3,
        ds41_engram_layers=[],
        vocab_size=64,
        max_target_length=8,
        max_prefill_predict_length=8,
        per_device_batch_size=1.0,
        dtype="float32",
        weight_dtype="float32",
        matmul_precision="highest",
        gate_matmul_precision="highest",
        float32_gate_logits=True,
        routed_bias=True,
        routed_score_func="sqrtsoftplus",
        routed_scaling_factor=1.5,
        norm_topk_prob=True,
        load_balance_loss_weight=0.0,
    )

  def _init_ds41_with_nonzero_bias(self, cfg):
    """Builds a DeepSeek-V4.1 model with distinct nonzero MoE gate.bias tensors."""
    mesh = Mesh(maxtext_utils.create_device_mesh(cfg), cfg.mesh_axes)
    rngs = maxtext_utils_nnx.create_nnx_rngs(cfg, rng_key=jax.random.PRNGKey(0))
    with nn_partitioning.axis_rules(cfg.logical_axis_rules):
      model = model_creation_utils.from_config(cfg, mesh=mesh, rngs=rngs, model_mode=ctypes.MODEL_MODE_TRAIN)
    # Give every MoE gate.bias distinct nonzero values so bias actively steers routing.
    graphdef, state = nnx.split(model)
    bias_pattern = jnp.array([-2.0, 0.5, 3.0, -1.0], dtype=jnp.float32)
    bias_count = 0

    def _set_bias(path, leaf):
      nonlocal bias_count
      keys = [getattr(k, "key", getattr(k, "name", None)) for k in path]
      if len(keys) >= 3 and keys[-3:] == ["gate", "bias", "value"]:
        bias_count += 1
        bcast = jnp.broadcast_to(bias_pattern, leaf.shape)
        if leaf.ndim == 2:
          offsets = jnp.arange(leaf.shape[0], dtype=jnp.float32)[:, None] * 0.25
          bcast = bcast + offsets
        return bcast
      return leaf

    state = jax.tree_util.tree_map_with_path(_set_bias, state)
    self.assertGreater(bias_count, 0)
    return nnx.merge(graphdef, state), mesh

  def _capture_unforced_4d_indices(self, model, cfg, mesh, tokens, positions, seg_ids):
    """Captures [B, S, num_layers, top_k] natural routing indices via an unscanned, un-rematted copy."""
    cap_cfg = self._tiny_ds41_cfg(
        run_name=f"{cfg.run_name}_capture",
        scan_layers=False,
        remat_policy="none",
        ds41_activation_quant=cfg.ds41_activation_quant,
    )
    rngs = maxtext_utils_nnx.create_nnx_rngs(cap_cfg, rng_key=jax.random.PRNGKey(0))
    with nn_partitioning.axis_rules(cap_cfg.logical_axis_rules):
      cap_model = model_creation_utils.from_config(cap_cfg, mesh=mesh, rngs=rngs, model_mode=ctypes.MODEL_MODE_TRAIN)

    if not cfg.scan_layers:
      nnx.update(cap_model, nnx.state(model))
    else:
      _, src_params, src_rest = nnx.split(model, nnx.Param, ...)
      cap_graphdef, dst_params, dst_rest = nnx.split(cap_model, nnx.Param, ...)
      src_p_dict = src_params.to_pure_dict()
      src_r_dict = src_rest.to_pure_dict()
      dst_p_dict = dst_params.to_pure_dict()
      dst_r_dict = dst_rest.to_pure_dict()
      for top_k, top_v in src_p_dict.items():
        if top_k != "decoder":
          dst_p_dict[top_k] = top_v

      def _merge_matching(dst, src):
        if isinstance(dst, dict) and isinstance(src, dict):
          return {k: _merge_matching(dst[k], src[k]) if k in src else dst[k] for k in dst}
        return src

      for top_k, top_v in src_r_dict.items():
        if top_k != "decoder" and top_k in dst_r_dict:
          dst_r_dict[top_k] = _merge_matching(dst_r_dict[top_k], top_v)
      for dec_k, dec_v in src_p_dict["decoder"].items():
        if not dec_k.startswith("segments_") and dec_k in dst_p_dict["decoder"]:
          dst_p_dict["decoder"][dec_k] = dec_v
      for dec_k, dec_v in src_r_dict["decoder"].items():
        if not dec_k.startswith("segments_") and dec_k in dst_r_dict["decoder"]:
          dst_r_dict["decoder"][dec_k] = _merge_matching(dst_r_dict["decoder"][dec_k], dec_v)

      scan_axis = int(cfg.param_scan_axis)
      for seg_idx, segment in enumerate(deepseek41.build_segments(cfg)):
        seg_p = src_p_dict["decoder"][f"segments_{seg_idx}"]
        seg_r = src_r_dict["decoder"][f"segments_{seg_idx}"]
        for rep_idx, group in enumerate(segment.groups):
          for sub_idx, global_idx in enumerate(group):
            sub_key = f"layers_{sub_idx}"
            dst_key = f"layers_{global_idx}"
            dst_p_dict["decoder"][dst_key] = jax.tree.map(
                lambda a, r=rep_idx: jnp.take(a, r, axis=scan_axis if a.ndim > scan_axis else 0),
                seg_p[sub_key],
            )
            sliced_r = jax.tree.map(
                lambda a, r=rep_idx: jnp.take(a, r, axis=0),
                seg_r[sub_key],
            )
            dst_r_dict["decoder"][dst_key] = _merge_matching(dst_r_dict["decoder"][dst_key], sliced_r)
      dst_params.replace_by_pure_dict(dst_p_dict)
      dst_rest.replace_by_pure_dict(dst_r_dict)
      cap_model = nnx.merge(cap_graphdef, dst_params, dst_rest)

    captured_indices: list[jax.Array] = []
    orig_get_topk = moe.RoutedMoE.get_topk

    def _capture_get_topk(self_moe, gate_logits, pre_bias_logits, *args, **kwargs):
      w, idx = orig_get_topk(self_moe, gate_logits, pre_bias_logits, *args, **kwargs)
      captured_indices.append(idx)
      return w, idx

    with nn_partitioning.axis_rules(cap_cfg.logical_axis_rules), jax.set_mesh(mesh):
      with mock.patch.object(moe.RoutedMoE, "get_topk", _capture_get_topk):
        cap_model(tokens, positions, seg_ids, enable_dropout=False, model_mode=ctypes.MODEL_MODE_TRAIN)
    self.assertEqual(len(captured_indices), cfg.num_decoder_layers)
    return jnp.stack(captured_indices, axis=2)

  def _check_padding_scaling_case(self, score_func: str, dense_vjp: bool):
    """Verifies DeepSeek -1 padding exclusion and zero gradient for one score/vjp pair."""
    config = DummyConfig(
        model_name="deepseek4.1-flash",
        decoder_block=ctypes.DecoderBlockType.DEEPSEEK41,
    )
    config.routed_score_func = score_func
    config.routed_scaling_factor = 1.5
    config.router_topk_matmul_vjp = dense_vjp
    model = DummyRoutedMoE(config)

    # Expert 0 has a large pre-bias score (0.8), so failing to mask [-1] before
    # deepseek_scale_weights would dilute slot 1 (expert 2, score 0.5) below 1.5.
    pre_bias_logits = jnp.array([[[0.8, 0.3, 0.5]]])
    gate_logits = pre_bias_logits + 5.0

    padded_weights, _ = moe.RoutedMoE.get_topk(
        model, gate_logits, pre_bias_logits, forced_routed_experts=jnp.array([[[-1, 2]]])
    )
    self.assertEqual(float(padded_weights[0, 0, 0]), 0.0)
    self.assertAlmostEqual(float(padded_weights[0, 0, 1]), 1.5, places=6)

    # Negative control: [0, 2] includes expert 0 in the normalization denominator.
    unpadded_weights, _ = moe.RoutedMoE.get_topk(
        model, gate_logits, pre_bias_logits, forced_routed_experts=jnp.array([[[0, 2]]])
    )
    self.assertLess(float(unpadded_weights[0, 0, 1]), 1.0)

    # All -1 slots produce zero weights, no NaNs, and zero gradients on both logit tensors.
    all_pad = jnp.array([[[-1, -1]]])
    all_pad_weights, _ = moe.RoutedMoE.get_topk(model, gate_logits, pre_bias_logits, forced_routed_experts=all_pad)
    self.assertFalse(bool(jnp.any(jnp.isnan(all_pad_weights))))
    np.testing.assert_array_equal(np.asarray(all_pad_weights), np.zeros((1, 1, 2), dtype=np.float32))

    def pad_loss(gl, pbl):
      w, _ = moe.RoutedMoE.get_topk(model, gl, pbl, forced_routed_experts=all_pad)
      return jnp.sum(w**2)

    grad_gl, grad_pbl = jax.grad(pad_loss, argnums=(0, 1))(gate_logits, pre_bias_logits)
    self.assertTrue(bool(jnp.all(grad_gl == 0.0)))
    self.assertTrue(bool(jnp.all(grad_pbl == 0.0)))

  def test_padding_slots_excluded_from_deepseek_normalization_and_grads(self):
    """Padding slot (-1) gets exact 0 weight, does not dilute valid slots, and all-padding has zero grad."""
    for score_func in ("sqrtsoftplus", "sigmoid"):
      for dense_vjp in (False, True):
        with self.subTest(score_func=score_func, dense_vjp=dense_vjp):
          self._check_padding_scaling_case(score_func, dense_vjp)

  def _check_ds41_end_to_end_parity_case(self, scan_layers: bool, remat_policy: str, act_quant: bool):
    """Verifies 4D forced replay forward/gradient parity against natural DS4.1 routing."""
    cfg = self._tiny_ds41_cfg(
        run_name=f"ds41_fre_scan_{scan_layers}_remat_{remat_policy}_quant_{act_quant}",
        scan_layers=scan_layers,
        remat_policy=remat_policy,
        ds41_activation_quant=act_quant,
    )
    model, mesh = self._init_ds41_with_nonzero_bias(cfg)
    batch = _batch_rows(cfg)
    seq = cfg.max_target_length
    tokens = jax.random.randint(jax.random.PRNGKey(1), (batch, seq), 0, cfg.vocab_size, dtype=jnp.int32)
    positions = jnp.broadcast_to(jnp.arange(seq, dtype=jnp.int32)[None, :], (batch, seq))
    seg_ids = jnp.ones((batch, seq), dtype=jnp.int32)

    forced_4d = self._capture_unforced_4d_indices(model, cfg, mesh, tokens, positions, seg_ids)

    def loss_fn(m, forced):
      logits = m(
          tokens,
          positions,
          seg_ids,
          enable_dropout=False,
          model_mode=ctypes.MODEL_MODE_TRAIN,
          forced_routed_experts=forced,
      )
      return jnp.mean(logits.astype(jnp.float32) ** 2), logits

    diff_filter = nnx.DiffState(0, (nnx.Param, moe.MoEBiasVar))
    with nn_partitioning.axis_rules(cfg.logical_axis_rules), jax.set_mesh(mesh):
      (_, unforced_logits), unforced_grads = nnx.value_and_grad(loss_fn, argnums=diff_filter, has_aux=True)(model, None)
      (_, forced_logits), forced_grads = nnx.value_and_grad(loss_fn, argnums=diff_filter, has_aux=True)(model, forced_4d)

      np.testing.assert_allclose(
          np.asarray(forced_logits),
          np.asarray(unforced_logits),
          rtol=1e-5,
          atol=1e-5,
      )

      gate_kernel_checked = 0
      gate_bias_checked = 0
      for (path, g_forced), g_unforced in zip(
          jax.tree_util.tree_leaves_with_path(forced_grads),
          jax.tree_util.tree_leaves(unforced_grads),
          strict=True,
      ):
        np.testing.assert_allclose(
            np.asarray(g_forced),
            np.asarray(g_unforced),
            rtol=1e-4,
            atol=1e-4,
            err_msg=f"Gradient mismatch at {jax.tree_util.keystr(path)}",
        )
        keys = [getattr(k, "key", getattr(k, "name", None)) for k in path]
        if len(keys) >= 3 and keys[-3:] == ["gate", "kernel", "value"]:
          self.assertGreater(float(jnp.max(jnp.abs(g_forced))), 0.0)
          gate_kernel_checked += 1
        if len(keys) >= 3 and keys[-3:] == ["gate", "bias", "value"]:
          self.assertTrue(bool(jnp.all(g_forced == 0.0)))
          gate_bias_checked += 1
      self.assertGreater(gate_kernel_checked, 0)
      self.assertGreater(gate_bias_checked, 0)

      # Negative control: shifting forced expert IDs must change the output logits.
      corrupted_4d = (forced_4d + 1) % cfg.num_experts
      corrupted_logits = model(
          tokens,
          positions,
          seg_ids,
          enable_dropout=False,
          model_mode=ctypes.MODEL_MODE_TRAIN,
          forced_routed_experts=corrupted_4d,
      )
      self.assertGreater(float(jnp.max(jnp.abs(corrupted_logits - unforced_logits))), 1e-3)

  def test_deepseek41_end_to_end_parity_scanned_unscanned_remat_and_quant(self):
    """4D forced replay of natural DS4.1 choices matches forward logits and gradients on scanned path."""
    self._check_ds41_end_to_end_parity_case(True, "none", False)

  @pytest.mark.scheduled_only
  def test_deepseek41_end_to_end_parity_remat_unscanned_and_quant_scheduled(self):
    """Scheduled: unscanned, remat=full, and activation-quantized variants of DS4.1 forced replay parity."""
    cases = (
        (False, "none", False),
        (False, "full", False),
        (True, "full", True),
    )
    for scan_layers, remat_policy, act_quant in cases:
      with self.subTest(scan_layers=scan_layers, remat_policy=remat_policy, act_quant=act_quant):
        self._check_ds41_end_to_end_parity_case(scan_layers, remat_policy, act_quant)

  def _check_ds41_3d_forced_routing_broadcast(self, scan_layers: bool) -> None:
    """Checks 3D [B, S, top_k] forced_routed_experts matches 4D broadcast for one scan setting."""
    cfg = self._tiny_ds41_cfg(
        run_name=f"ds41_fre_3d_scan_{scan_layers}",
        scan_layers=scan_layers,
        remat_policy="none",
        ds41_activation_quant=False,
    )
    model, mesh = self._init_ds41_with_nonzero_bias(cfg)
    batch = _batch_rows(cfg)
    seq = cfg.max_target_length
    tokens = jax.random.randint(jax.random.PRNGKey(2), (batch, seq), 0, cfg.vocab_size, dtype=jnp.int32)
    positions = jnp.broadcast_to(jnp.arange(seq, dtype=jnp.int32)[None, :], (batch, seq))
    seg_ids = jnp.ones((batch, seq), dtype=jnp.int32)

    forced_3d = jnp.broadcast_to(
        jnp.array([[[1, 3]]], dtype=jnp.int32),
        (batch, seq, cfg.num_experts_per_tok),
    )
    forced_4d = jnp.broadcast_to(
        forced_3d[:, :, None, :],
        (batch, seq, cfg.num_decoder_layers, cfg.num_experts_per_tok),
    )
    with nn_partitioning.axis_rules(cfg.logical_axis_rules), jax.set_mesh(mesh):
      logits_3d = model(
          tokens,
          positions,
          seg_ids,
          enable_dropout=False,
          model_mode=ctypes.MODEL_MODE_TRAIN,
          forced_routed_experts=forced_3d,
      )
      logits_4d = model(
          tokens,
          positions,
          seg_ids,
          enable_dropout=False,
          model_mode=ctypes.MODEL_MODE_TRAIN,
          forced_routed_experts=forced_4d,
      )
    np.testing.assert_allclose(np.asarray(logits_3d), np.asarray(logits_4d), rtol=1e-6, atol=1e-6)

  def test_deepseek41_3d_forced_routing_broadcasts_across_layers(self):
    """3D [B, S, top_k] forced_routed_experts matches broadcasting to [B, S, num_layers, top_k] (scanned)."""
    self._check_ds41_3d_forced_routing_broadcast(True)

  @pytest.mark.scheduled_only
  def test_deepseek41_3d_forced_routing_broadcasts_unscanned(self):
    """Scheduled: unscanned variant of 3D forced_routed_experts broadcast parity."""
    self._check_ds41_3d_forced_routing_broadcast(False)

  def test_deepseek41_invalid_forced_routing_shapes_raise(self):
    """Invalid ndim/layer-count or block leading-axis forced_routed_experts raises ValueError."""
    cfg = self._tiny_ds41_cfg(
        run_name="ds41_fre_bad_shapes",
        scan_layers=True,
        remat_policy="none",
        ds41_activation_quant=False,
    )
    model, mesh = self._init_ds41_with_nonzero_bias(cfg)
    batch = _batch_rows(cfg)
    seq = cfg.max_target_length
    tokens = jnp.ones((batch, seq), dtype=jnp.int32)
    positions = jnp.broadcast_to(jnp.arange(seq, dtype=jnp.int32)[None, :], (batch, seq))
    seg_ids = jnp.ones((batch, seq), dtype=jnp.int32)

    with nn_partitioning.axis_rules(cfg.logical_axis_rules), jax.set_mesh(mesh):
      with self.assertRaisesRegex(ValueError, "forced_routed_experts"):
        model(
            tokens,
            positions,
            seg_ids,
            enable_dropout=False,
            model_mode=ctypes.MODEL_MODE_TRAIN,
            forced_routed_experts=jnp.zeros((batch, seq), dtype=jnp.int32),
        )
      with self.assertRaisesRegex(ValueError, "forced_routed_experts"):
        model(
            tokens,
            positions,
            seg_ids,
            enable_dropout=False,
            model_mode=ctypes.MODEL_MODE_TRAIN,
            forced_routed_experts=jnp.zeros((batch, seq, cfg.num_decoder_layers + 1, 2), dtype=jnp.int32),
        )

    # Direct DeepSeek41Block.__call__ leading-axis mismatch check.
    specs = deepseek41.build_layer_specs(cfg)
    block = deepseek41.DeepSeek41Block(
        config=cfg,
        mesh=mesh,
        model_mode=ctypes.MODEL_MODE_TRAIN,
        specs=(specs[1], specs[2]),
        rngs=nnx.Rngs(params=0),
    )
    carry = deepseek41.initial_carry(jnp.zeros((batch, seq, cfg.emb_dim), dtype=jnp.float32), cfg.mhc_expansion_rate)
    with nn_partitioning.axis_rules(cfg.logical_axis_rules), jax.set_mesh(mesh):
      with self.assertRaisesRegex(ValueError, "leading axis"):
        block(carry, positions, tokens, forced_routed_experts=jnp.zeros((1, batch, seq, 2), dtype=jnp.int32))


if __name__ == "__main__":
  absltest.main()
