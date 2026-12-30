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
"""Mixture of Experts (MoE) tests."""

import contextlib
import dataclasses
import functools
import hashlib
import importlib.metadata
import re
import sys
from types import SimpleNamespace
import unittest
from unittest import mock
from absl.testing import absltest
from absl.testing import parameterized
from flax import nnx
import flax.linen as nn
from flax.linen import partitioning as nn_partitioning
import jax
from jax._src.ad_checkpoint import saved_residuals
from jax.extend.core import ClosedJaxpr, Jaxpr
import jax.numpy as jnp
from jax.experimental.pallas import tpu as pltpu
import ml_dtypes
import numpy as np
from packaging.version import InvalidVersion, Version
import qwix
import qwix.pallas as qpl
from jax.sharding import Mesh, PartitionSpec as P
from maxtext.common.common_types import Config, DType, DecoderBlockType, MODEL_MODE_AUTOREGRESSIVE, MODEL_MODE_PREFILL, MODEL_MODE_TRAIN
from maxtext.configs import pyconfig
from maxtext.configs import types as maxtext_types
from maxtext.kernels.megablox import ops as mblx_ops
from maxtext.layers import attentions
from maxtext.layers import linears
from maxtext.layers import moe
from maxtext.layers import nnx_wrappers
from maxtext.layers import quantizations
from maxtext.layers.moe import _all_gather_quantized_payload, _moe_combine_psum_scatter
from maxtext.layers.initializers import NdInitializer, nd_dense_init, variable_to_logically_partitioned
from maxtext.layers.quantizations import Fp8Quantization, WeightQuantConfig, configure_quantization
from maxtext.trainers.pre_train import train
from maxtext.utils import max_logging, maxtext_utils, sharding
from maxtext.utils.sharding import remove_expert_from_partition_spec
from tests.unit.moe_megatron_aux_loss_test import _tiny_deepseek_config
from tests.utils.test_helpers import get_test_config_path
from tests.utils import linen_wrappers
import pytest


class FixedRandomRouterTest(unittest.TestCase):
  """Pure JAX checks for the benchmark's replacement-logit semantics."""

  def test_gate_random_logits_before_scoring(self):
    gate = moe.GateLogit(
        in_features_shape=4,
        out_features_shape=8,
        model_name="test",
        mesh=None,
        rngs=nnx.Rngs(0),
        score_func="sigmoid",
    )
    inputs = jnp.ones((2, 3, 4))
    key = jax.random.key(7)
    output, _ = gate(inputs, routing_key=key)
    expected = jax.nn.sigmoid(jax.random.normal(key, (2, 3, 8)))
    np.testing.assert_allclose(output, expected, rtol=1e-6)
    np.testing.assert_array_equal(output, gate(inputs * 2, routing_key=key)[0])

  def test_constructor_derives_fixed_layer_keys(self):
    cfg = _tiny_deepseek_config(
        "fixed_router_keys",
        te_moe_block=True,
        te_gmm_quantization="te_no_quant",
        use_random_routing=True,
        load_balance_loss_weight=0.0,
        moe_use_megatron_seq_aux_loss=False,
        routed_bias_update_rate=0.0,
        routed_bias=False,
        megablox=False,
        prefuse_moe_weights=True,
        override_logical_axis_rules=True,
    )

    def build(seed):
      rngs = nnx.Rngs(seed)
      expected_key = jax.random.fold_in(rngs.params.key[...], moe.ROUTING_RNG_TAG)
      layer = moe.RoutedMoE(
          config=cfg,
          num_experts=cfg.num_experts,
          num_experts_per_tok=cfg.num_experts_per_tok,
          mesh=None,
          kernel_init=nd_dense_init(1.0, "fan_in", "truncated_normal"),
          kernel_axes=("embed", "mlp"),
          intermediate_dim=16,
          rngs=rngs,
      )
      np.testing.assert_array_equal(jax.random.key_data(layer.fixed_routing_key[...]), jax.random.key_data(expected_key))
      return jax.random.key_data(layer.fixed_routing_key[...])

    np.testing.assert_array_equal(build(7), build(7))
    self.assertFalse(np.array_equal(build(7), build(8)))

  def test_native_random_routing_is_unchanged(self):
    layer = SimpleNamespace(
        per_expert_scale=None,
        config=SimpleNamespace(use_random_routing=True, te_moe_block=False),
        num_experts_per_tok=2,
    )
    logits = jnp.arange(48, dtype=jnp.float32).reshape(2, 3, 8)
    key = jax.random.key(9)
    actual = moe.RoutedMoE.get_topk(layer, logits, None, rngs=key)
    expected = moe.random_routing(key, logits, 2)
    for a, b in zip(actual, expected):
      np.testing.assert_array_equal(a, b)

  def test_rejects_incompatible_te_random_routing(self):
    for overrides in (
        {"is_hash_routing": True},
        {"load_balance_loss_weight": 0.1},
        {"routed_bias_update_rate": 0.1},
        {"routed_bias": True},
    ):
      with self.subTest(overrides=overrides):
        cfg = SimpleNamespace(
            fp8_moe=False,
            te_moe_block=True,
            use_random_routing=True,
            load_balance_loss_weight=0.0,
            routed_bias_update_rate=0.0,
            routed_bias=False,
        )
        for key, value in overrides.items():
          if key != "is_hash_routing":
            setattr(cfg, key, value)
        with self.assertRaisesRegex(ValueError, "Fixed random routing"):
          moe.RoutedMoE(
              config=cfg,
              num_experts=8,
              num_experts_per_tok=2,
              mesh=None,
              kernel_init=None,
              kernel_axes=(),
              rngs=nnx.Rngs(0),
              is_hash_routing=overrides.get("is_hash_routing", False),
          )

  def test_te_routing_map_and_missing_api(self):
    # Execute the real TE adapter and top-k, mocking only the unavailable TE backend.
    cfg = SimpleNamespace(
        te_moe_block=True,
        use_random_routing=True,
        custom_mesh_and_rule="default",
        te_gmm_quantization="te_no_quant",
        te_moe_disable_cudnn_gmm_fusion=False,
        float32_gate_logits=True,
        dtype=jnp.float32,
        mlp_activations=("silu", "linear"),
        te_moe_quantize_before_fsdp_all_gather=False,
        model_name="test",
        decoder_block="default",
        norm_topk_prob=False,
    )
    gate = moe.GateLogit(in_features_shape=4, out_features_shape=8, model_name="test", mesh=None, rngs=nnx.Rngs(0))
    layer = SimpleNamespace(
        config=cfg,
        wi_scale=None,
        wo_scale=None,
        is_hash_routing=False,
        use_gate_bias=False,
        mesh=SimpleNamespace(shape={"fsdp": 1, "expert": 1}),
        _expert_parallelism_name="expert",
        num_experts=8,
        num_experts_per_tok=2,
        gate=gate,
        fixed_routing_key=nnx.Variable(jax.random.key(7)),
        per_expert_scale=None,
        wi_kernel_axes=(),
        wo_kernel_axes=(),
        dtype=jnp.float32,
        should_update_load_balance=lambda: False,
    )
    layer.get_topk = functools.partial(moe.RoutedMoE.get_topk, layer)
    inputs = jnp.ones((2, 3, 4))
    backend = mock.Mock(return_value=(inputs, None, jnp.int32(6), None))
    created_sets = []

    def fake_quantizer_set(*unused_args, **unused_kwargs):
      created_sets.append(object())
      return created_sets[-1]

    te_moe = SimpleNamespace(moe=backend, RouterComputationInfo=SimpleNamespace, RoutingMapInfo=SimpleNamespace)
    modules = {
        "transformer_engine": mock.MagicMock(),
        "transformer_engine.jax": SimpleNamespace(moe=te_moe),
        "transformer_engine.jax.sharding": SimpleNamespace(MeshResource=SimpleNamespace),
    }
    with (
        mock.patch.dict("sys.modules", modules),
        mock.patch.object(moe, "_get_te_moe_checkpoint_kwargs", return_value={}),
        mock.patch.object(moe, "_get_te_moe_weight_layout_kwargs", return_value={}),
        mock.patch.object(moe.max_utils, "get_te_moe_recv_capacity_per_rank", return_value=64),
        # Patch the TE-importing singular method so the real (static) get_moe_block_quantizer_sets runs without TE.
        mock.patch.object(
            quantizations.TransformerEngineQuantization, "get_moe_block_quantizer_set", side_effect=fake_quantizer_set
        ) as get_set,
    ):
      args = (layer, inputs, None, None, None, None, None, None)
      result = moe.RoutedMoE._te_moe_block(*args)  # pylint: disable=protected-access
      np.testing.assert_array_equal(result[0], inputs)
      # The quantizer sets come from te_gmm_quantization alone; the layer has no `quant` attribute at all.
      # With 8 experts, fsdp=1 and no data axis, token and expert group counts are both 8.
      expected_call = mock.call("te_no_quant", n_token_groups=8, n_expert_groups=8)
      self.assertEqual(get_set.call_args_list, [expected_call, expected_call])
      # FC1 and FC2 get independent sets, and both reach the TE backend in that order.
      fc1_set, fc2_set = backend.call_args.kwargs["quantizer_sets"]
      self.assertIs(fc1_set, created_sets[0])
      self.assertIs(fc2_set, created_sets[1])
      info = backend.call_args.kwargs["router_info"]
      expected_weights, expected_indices = layer.get_topk(*gate(inputs, routing_key=layer.fixed_routing_key[...]))
      np.testing.assert_array_equal(info.routing_indices, expected_indices)
      np.testing.assert_allclose(info.routing_weights, expected_weights)
      self.assertFalse(backend.call_args.kwargs["collect_expert_counts"])
      self.assertTrue(np.all(np.diff(np.sort(np.asarray(info.routing_indices), axis=-1), axis=-1) > 0))
      for missing in ("RoutingMapInfo", "RouterComputationInfo"):
        with self.subTest(missing=missing):
          saved = getattr(te_moe, missing)
          delattr(te_moe, missing)
          with self.assertRaisesRegex(ImportError, "RoutingMapInfo"):
            moe.RoutedMoE._te_moe_block(*args)  # pylint: disable=protected-access
          setattr(te_moe, missing, saved)

      cfg.te_gmm_quantization = ""
      with self.assertRaisesRegex(ValueError, "requires te_gmm_quantization"):
        moe.RoutedMoE._te_moe_block(*args)  # pylint: disable=protected-access
      cfg.te_gmm_quantization = "te_no_quant"

      # FP8 expert weights carry separate scales that the TE branch would silently ignore.
      for scale_name in ("wi_scale", "wo_scale"):
        with self.subTest(fp8_expert_scale=scale_name):
          setattr(layer, scale_name, nnx.Param(jnp.ones((8,))))
          with self.assertRaisesRegex(ValueError, "FP8 expert weights with separate scales"):
            moe.RoutedMoE._te_moe_block(*args)  # pylint: disable=protected-access
          setattr(layer, scale_name, None)

  def test_rejects_forced_expert_indices(self):
    layer = SimpleNamespace(config=SimpleNamespace(dtype=jnp.float32, te_moe_block=True, use_random_routing=True))
    with self.assertRaisesRegex(ValueError, "forced expert indices"):
      # Exercise the guard without constructing GPU-dependent expert weights.
      # pylint: disable=unnecessary-dunder-call
      moe.RoutedMoE.__call__(layer, jnp.ones((1, 2, 4)), forced_routed_experts=jnp.zeros((1, 2, 2), jnp.int32))

  def test_straight_through_gradient(self):
    logits = jnp.ones((8, 16))
    noise = jax.random.normal(jax.random.key(7), logits.shape)
    cotangent = jnp.arange(logits.size, dtype=jnp.float32).reshape(logits.shape)
    result, pullback = jax.vjp(moe._replace_router_logits, logits, noise)  # pylint: disable=protected-access
    grad_logits, grad_noise = pullback(cotangent)
    np.testing.assert_array_equal(result, noise)
    np.testing.assert_array_equal(grad_logits, cotangent)
    np.testing.assert_array_equal(grad_noise, jnp.zeros_like(noise))

  def test_fixed_layer_keys_and_remat(self):
    layer_keys = jax.random.split(jax.random.key(7), 3)
    keys = jax.vmap(lambda key: jax.random.fold_in(key, moe.ROUTING_RNG_TAG))(layer_keys)

    def forward(logits, key):
      noise = jax.random.normal(key, logits.shape)
      return jnp.sum(jnp.square(moe._replace_router_logits(logits, noise)))  # pylint: disable=protected-access

    logits = jnp.ones((8, 16))
    samples = jax.vmap(lambda key: jax.random.normal(key, logits.shape))(keys)
    np.testing.assert_array_equal(samples[0], jax.random.normal(keys[0], logits.shape))
    self.assertFalse(np.array_equal(samples[0], samples[1]))
    plain = jax.value_and_grad(forward)(logits, keys[0])
    rematted = jax.jit(jax.value_and_grad(jax.checkpoint(forward)))(logits, keys[0])
    for expected, actual in zip(plain, rematted):
      np.testing.assert_allclose(actual, expected, rtol=1e-6)


def compare_tree(a, b, relative_norm_diff_threshold=1e-02):
  """
  Compute the relative norm difference between two pytrees and enforce threshold.
  """
  # the first key is customized prefix define by user.
  # the rest of the keys are extracted from the path tuple.
  leaves_a, tree_def_a = jax.tree_util.tree_flatten_with_path(a)
  leaves_b, tree_def_b = jax.tree_util.tree_flatten_with_path(b)

  if tree_def_a != tree_def_b:
    raise ValueError("Reference and actual pytrees must have the same structure.")

  log_lines = ["\nCALCULATE DIFF"]
  num_failed = 0
  for (path, val_a), (_, val_b) in zip(leaves_a, leaves_b):
    path = "-".join([k.key for k in path if hasattr(k, "key")]) or "root"

    assert val_a.dtype in (jnp.float32, jnp.bfloat16, jnp.float16)
    val_a = val_a.astype(jnp.float32)
    val_b = val_b.astype(jnp.float32)

    max_abs_diff = jnp.max(jnp.abs(val_a - val_b))
    norm_a = jnp.linalg.norm(val_a)
    relative_norm_diff = jnp.linalg.norm(val_a - val_b) / norm_a if norm_a > 0 else max_abs_diff

    # Negated comparison (not <) rather than >=. NaN must count as a failure.
    failed = not relative_norm_diff < relative_norm_diff_threshold
    num_failed += failed
    log_lines.append(
        f"[{'FAIL' if failed else 'PASS'}] {path} | "
        f"max_abs_diff: {max_abs_diff:.3e} | "
        f"relative_norm_diff: {relative_norm_diff:.3e}"
    )
  diff_summary = "\n".join(log_lines)
  if num_failed:
    raise AssertionError(f"{diff_summary}\n{num_failed}/{len(leaves_a)} leaves exceed {relative_norm_diff_threshold=}.")
  max_logging.log(diff_summary)
  return diff_summary


def _skip_unless_te_single_local_device(test, dtype=jnp.bfloat16):
  """Skips when TransformerEngine is unusable, or multi-GPU-per-process lacks TE v2 grouped GEMM.

  TE grouped GEMM v1 copies group_sizes D2H inside the FFI, which hangs under a
  single-process multi-device shard_map. TE v2 (unquantized bfloat16 on
  SM90-SM110 with cuBLAS 13.3+, or 13.4+ on SM90) is device-side and runs safely
  with multiple local GPUs.
  """
  # A TE install that does not match this JAX fails at import time with more than ImportError: a missing
  # libtransformer_engine raises OSError, an XLA FFI version mismatch raises JaxRuntimeError.
  try:
    import transformer_engine.jax.dense  # pylint: disable=import-outside-toplevel,unused-import  # pytype: disable=import-error
  except (ImportError, OSError, jax.errors.JaxRuntimeError) as e:
    test.skipTest(f"TransformerEngine JAX is not usable: {type(e).__name__}: {e}")
  if jax.local_device_count() > 1 and not maxtext_types.is_te_grouped_gemm_v2_supported(dtype):
    test.skipTest(
        f"TE grouped GEMM v1 needs one local device per process, got {jax.local_device_count()}; "
        "rerun with CUDA_VISIBLE_DEVICES=0 / ROCR_VISIBLE_DEVICES=0 / HIP_VISIBLE_DEVICES=0, or use "
        "tools/orchestration/gpu_per_device_run.sh for expert parallelism."
    )


def assert_moe_close(actual, expected, dtype):
  """Asserts that the actual and expected MoE outputs are close."""
  assert np.isfinite(actual).all(), "Actual output contains NaNs or Infs!"

  if jax.default_backend() == "tpu" or dtype == jnp.bfloat16:
    # TPU float32 (which is downcasted/accumulates differently) and bfloat16
    # both exhibit accumulation drift, especially on newer hardware like v7x.
    rtol, atol = 2e-2, 1e-2
  else:
    rtol, atol = 1e-5, 1e-6

  max_diff = float(np.max(np.abs(actual - expected)))
  rms_expected = float(np.sqrt(np.mean(np.square(expected))))
  max_logging.debug(
      f"\n[assert_moe_close] dtype={dtype}, max_diff={max_diff:.6f}, max_diff/RMS={max_diff/rms_expected:.6f}"
  )

  np.testing.assert_allclose(
      np.array(actual, dtype=np.float32), np.array(expected, dtype=np.float32), rtol=rtol, atol=atol, equal_nan=False
  )


_COLLECTIVE_PRIMITIVES = (
    "all_gather",
    "all_to_all",
    "ppermute",
    "psum",
    "psum_scatter",
    "ragged_all_to_all",
    "reduce_scatter",
)


def collectives_and_shard_map_out_specs(jaxpr):
  """Returns (primitive, axis names) for every collective and the shard_map output specs, searching sub-jaxprs."""
  collectives, out_specs = [], []
  for eqn in jaxpr.eqns:
    if eqn.primitive.name in _COLLECTIVE_PRIMITIVES:
      axis_name = eqn.params.get("axis_name", ())
      collectives.append((eqn.primitive.name, (axis_name,) if isinstance(axis_name, str) else tuple(axis_name)))
    elif eqn.primitive.name == "shard_map":
      out_specs.append(eqn.params["out_specs"][0])
    for sub in jax.tree_util.tree_leaves(eqn.params, is_leaf=lambda p: isinstance(p, (Jaxpr, ClosedJaxpr))):
      if isinstance(sub, (Jaxpr, ClosedJaxpr)):
        sub_collectives, sub_out_specs = collectives_and_shard_map_out_specs(
            sub.jaxpr if isinstance(sub, ClosedJaxpr) else sub
        )
        collectives += sub_collectives
        out_specs += sub_out_specs
  return collectives, out_specs


class TokenDroppingTest(unittest.TestCase):

  def setUp(self):
    super().setUp()
    self.cfg = pyconfig.initialize(
        [None, get_test_config_path()],
        run_name="token_dropping_test",
        enable_checkpointing=False,
        model_name="qwen3-30b-a3b",
        override_model_config=True,
        num_experts=8,
        num_experts_per_tok=2,
        base_emb_dim=256,
        base_mlp_dim=256,
        base_moe_mlp_dim=256,
        norm_topk_prob=False,
        dtype="bfloat16",
        megablox=False,
        sparse_matmul=False,
        max_target_length=80,
        per_device_batch_size=1,
        capacity_factor=2,
    )
    self.rngs = nnx.Rngs(params=0)
    devices_array = maxtext_utils.create_device_mesh(self.cfg)
    self.model = moe.RoutedMoE(
        config=self.cfg,
        num_experts=self.cfg.num_experts,
        num_experts_per_tok=self.cfg.num_experts_per_tok,
        mesh=Mesh(devices_array, self.cfg.mesh_axes),
        kernel_init=nd_dense_init(1.0, "fan_in", "truncated_normal"),
        kernel_axes=("embed", "mlp"),
        dtype=self.cfg.dtype,
        rngs=self.rngs,
    )

  def test_generate_masks(self):
    # expert_capacity = (tokens_per_batch / num_experts) * capacity_factor
    # expert_capacity_in_batch = (4 * 2 / 8) * 2 = 2
    top_k_indices = jnp.array(
        [
            [[0, 5], [0, 4], [1, 0], [3, 5]],
            [[1, 2], [4, 1], [5, 0], [7, 1]],
            [[6, 2], [2, 3], [4, 2], [1, 2]],
            [[4, 1], [0, 7], [5, 0], [4, 7]],
        ]
    )
    softmax_probs = jnp.array(
        [
            [
                [0.20, 0, 0, 0, 0, 0.80, 0, 0],
                [0.68, 0, 0, 0, 0.32, 0, 0, 0],
                [0.22, 0.78, 0, 0, 0, 0, 0, 0],
                [0, 0, 0, 0.32, 0, 0.68, 0, 0],
            ],
            [
                [0, 0.26, 0.74, 0, 0, 0, 0, 0],
                [0, 0.79, 0, 0, 0.21, 0, 0, 0],
                [0.89, 0, 0, 0, 0, 0.11, 0, 0],
                [0, 0.11, 0, 0, 0, 0, 0, 0.89],
            ],
            [
                [0, 0, 0.26, 0, 0, 0, 0.74, 0],
                [0, 0, 0.88, 0.12, 0, 0, 0, 0],
                [0, 0, 0.17, 0, 0.83, 0, 0, 0],
                [0, 0.35, 0.65, 0, 0, 0, 0, 0],
            ],
            [
                [0, 0.47, 0, 0, 0.53, 0, 0, 0],
                [0.36, 0, 0, 0, 0, 0, 0, 0.64],
                [0.15, 0, 0, 0, 0, 0.85, 0, 0],
                [0, 0, 0, 0, 0.18, 0, 0, 0.82],
            ],
        ]
    )

    # As expert_capacity_in_batch=2, so updated softmax_probs become (4 tokens were dropped):
    # softmax_probs = jnp.array([[[0.20, 0, 0, 0, 0, 0.80, 0, 0],
    #                             [0.68, 0, 0, 0, 0.32, 0, 0, 0],
    #                             [0, 0.78, 0, 0, 0, 0, 0, 0],
    #                             [0, 0, 0, 0.32, 0, 0.68, 0, 0]],
    #                            [[0, 0.26, 0.74, 0, 0, 0, 0, 0],
    #                             [0, 0.79, 0, 0, 0.21, 0, 0, 0],
    #                             [0.89, 0, 0, 0, 0, 0.11, 0, 0],
    #                             [0, 0, 0, 0, 0, 0, 0, 0.89]],
    #                            [[0, 0, 0.26, 0, 0, 0, 0.74, 0],
    #                             [0, 0, 0.88, 0.12, 0, 0, 0, 0],
    #                             [0, 0, 0, 0, 0.83, 0, 0, 0],
    #                             [0, 0.35, 0, 0, 0, 0, 0, 0]],
    #                            [[0, 0.47, 0, 0, 0.53, 0, 0, 0],
    #                             [0.36, 0, 0, 0, 0, 0, 0, 0.64],
    #                             [0.15, 0, 0, 0, 0, 0.85, 0, 0],
    #                             [0, 0, 0, 0, 0.18, 0, 0, 0.82]]])

    # shape of dispatch_mask & combine_mask: (batch_size, seq_len, num_experts, expert_capacity_per_batch)
    expected_combine_mask = jnp.array(
        [
            [
                [[0.2, 0], [0, 0], [0, 0], [0, 0], [0, 0], [0.8, 0], [0, 0], [0, 0]],
                [[0, 0.68], [0, 0], [0, 0], [0, 0], [0.32, 0], [0, 0], [0, 0], [0, 0]],
                [[0, 0], [0.78, 0], [0, 0], [0, 0], [0, 0], [0, 0], [0, 0], [0, 0]],
                [[0, 0], [0, 0], [0, 0], [0.32, 0], [0, 0], [0, 0.68], [0, 0], [0, 0]],
            ],
            [
                [[0, 0], [0.26, 0], [0.74, 0], [0, 0], [0, 0], [0, 0], [0, 0], [0, 0]],
                [[0, 0], [0, 0.79], [0, 0], [0, 0], [0.21, 0], [0, 0], [0, 0], [0, 0]],
                [[0.89, 0], [0, 0], [0, 0], [0, 0], [0, 0], [0.11, 0], [0, 0], [0, 0]],
                [[0, 0], [0, 0], [0, 0], [0, 0], [0, 0], [0, 0], [0, 0], [0.89, 0]],
            ],
            [
                [[0, 0], [0, 0], [0.26, 0], [0, 0], [0, 0], [0, 0], [0.74, 0], [0, 0]],
                [[0, 0], [0, 0], [0, 0.88], [0.12, 0], [0, 0], [0, 0], [0, 0], [0, 0]],
                [[0, 0], [0, 0], [0, 0], [0, 0], [0.83, 0], [0, 0], [0, 0], [0, 0]],
                [[0, 0], [0.35, 0], [0, 0], [0, 0], [0, 0], [0, 0], [0, 0], [0, 0]],
            ],
            [
                [[0, 0], [0.47, 0], [0, 0], [0, 0], [0.53, 0], [0, 0], [0, 0], [0, 0]],
                [[0.36, 0], [0, 0], [0, 0], [0, 0], [0, 0], [0, 0], [0, 0], [0.64, 0]],
                [[0, 0.15], [0, 0], [0, 0], [0, 0], [0, 0], [0.85, 0], [0, 0], [0, 0]],
                [[0, 0], [0, 0], [0, 0], [0, 0], [0, 0.18], [0, 0], [0, 0], [0, 0.82]],
            ],
        ],
        dtype=jnp.float32,
    )
    expected_dispatch_mask = expected_combine_mask.astype(bool)
    actual_dispatch_mask, actual_combine_mask = self.model.generate_masks(top_k_indices, softmax_probs)

    self.assertTrue((expected_dispatch_mask == actual_dispatch_mask).all())
    assert_moe_close(actual_combine_mask, expected_combine_mask, self.cfg.dtype)


class MlpBlockTest(unittest.TestCase):

  def setUp(self):
    super().setUp()
    self.config = pyconfig.initialize(
        [None, get_test_config_path()],
        run_name="mlp_block_init_test",
        enable_checkpointing=False,
        model_name="qwen3-30b-a3b",
        override_model_config=True,
        num_experts=8,
        num_experts_per_tok=2,
        base_emb_dim=256,
        base_mlp_dim=256,
        base_moe_mlp_dim=256,
        dtype="bfloat16",
        megablox=False,
        sparse_matmul=False,
        max_target_length=80,
        per_device_batch_size=1,
        capacity_factor=2,
    )
    self.rng = jax.random.PRNGKey(42)
    quant = Fp8Quantization()
    devices_array = maxtext_utils.create_device_mesh(self.config)
    self.model = linen_wrappers.to_linen(
        linears.MlpBlock,
        mesh=Mesh(devices_array, self.config.mesh_axes),
        config=self.config,
        in_features=2,
        intermediate_dim=2,
        activations=["silu", "linear"],
        intermediate_dropout_rate=0.0,
        dtype=jnp.bfloat16,
        weight_dtype=jnp.bfloat16,
        name="mlp",
        quant=quant,
        use_bias=True,
    )

  @pytest.mark.external_serving
  def test_init(self):
    x = jnp.array([1.0, 2.0]).reshape((1, 1, 2))  # TODO: need reshape due to error
    self.model.init({"params": self.rng, "dropout": self.rng}, x)


class InitVariablesTest(unittest.TestCase):
  """Verifies `linen_wrappers.init_variables` matches eager `model.init` without a forward pass."""

  def _make_routed_moe(self, quantized: bool):
    """Builds a tiny Linen-wrapped RoutedMoE, optionally wrapped with Qwix dynamic QT."""
    cfg = _tiny_deepseek_config(
        "init_variables_test",
        num_experts=4,
        num_experts_per_tok=2,
        base_emb_dim=8,
        base_mlp_dim=16,
        base_moe_mlp_dim=16,
        dtype="float32",
        weight_dtype="float32",
        sparse_matmul=True,
        megablox=False,
    )
    mesh = Mesh(maxtext_utils.create_device_mesh(cfg), cfg.mesh_axes)
    model = linen_wrappers.to_linen(
        moe.RoutedMoE,
        name="MoeBlock",
        config=cfg,
        num_experts=cfg.num_experts,
        num_experts_per_tok=cfg.num_experts_per_tok,
        mesh=mesh,
        kernel_init=nd_dense_init(1.0, "fan_in", "truncated_normal"),
        kernel_axes=("embed", "mlp"),
        intermediate_dim=cfg.moe_mlp_dim,
        dtype=cfg.dtype,
        weight_dtype=cfg.weight_dtype,
    )
    if quantized:
      rule = qwix.QtRule(module_path=".*", weight_qtype=jnp.int8, act_qtype=jnp.int8, op_names=("gmm", "ragged_dot"))
      model = qwix.quantize_model(model, qwix.QtProvider([rule]))
    return cfg, mesh, model

  def test_init_variables_matches_eager_init_plain_and_qwix(self):
    for quantized in (False, True):
      with self.subTest(quantized=quantized):
        cfg, mesh, model = self._make_routed_moe(quantized=quantized)
        x = jnp.ones((cfg.global_batch_size_to_train_on, cfg.max_target_length, cfg.emb_dim), dtype=jnp.float32)
        rngs = {"params": jax.random.PRNGKey(0), "dropout": jax.random.PRNGKey(1)}
        with jax.set_mesh(mesh), nn_partitioning.axis_rules(cfg.logical_axis_rules):
          expected = model.init(rngs, x)
          actual = linen_wrappers.init_variables(model, rngs)
        self.assertEqual(set(actual.keys()), set(expected.keys()))
        jax.tree.map(
            lambda a, b: np.testing.assert_array_equal(np.asarray(a), np.asarray(b)),
            nn.unbox(actual["params"]),
            nn.unbox(expected["params"]),
        )


class SharedExpertSwiGLUClampTest(parameterized.TestCase):
  """DeepSeek-V4 clamps the shared expert's SwiGLU (reference inference/model.py Expert, swiglu_limit)."""

  def _config(self, **overrides):
    return pyconfig.initialize(
        [None, get_test_config_path()],
        run_name="shared_expert_clamp_test",
        enable_checkpointing=False,
        dtype="float32",
        weight_dtype="float32",
        matmul_precision="highest",
        per_device_batch_size=1,
        max_target_length=8,
        **overrides,
    )

  def _mlp(self, cfg, limit, activations=("silu", "linear"), mesh=None):
    mesh = mesh or Mesh(maxtext_utils.create_device_mesh(cfg), cfg.mesh_axes)
    with nn_partitioning.axis_rules(cfg.logical_axis_rules):
      return linears.MlpBlock(
          config=cfg,
          mesh=mesh,
          in_features=4,
          intermediate_dim=8,
          activations=activations,
          intermediate_dropout_rate=0.0,
          dtype=jnp.float32,
          weight_dtype=jnp.float32,
          rngs=nnx.Rngs(0),
          activations_limit=limit,
      )

  @parameterized.named_parameters(("unfused", False), ("fused", True))
  def test_clamp_matches_reference_swiglu(self, fused_mlp):
    cfg = self._config(fused_mlp=fused_mlp)
    rng = np.random.default_rng(0)
    w_gate, w_up = rng.normal(0, 8, (4, 8)), rng.normal(0, 8, (4, 8))
    w_out = rng.normal(0, 1, (8, 4))
    x = rng.normal(0, 1, (jax.device_count(), 8, 4))
    gate, up = x @ w_gate, x @ w_up
    self.assertTrue((gate > 10).any() and (np.abs(up) > 10).any(), "weights must drive the clamp active")
    gate_c, up_c = np.minimum(gate, 10), np.clip(up, -10, 10)
    expected = (gate_c / (1 + np.exp(-gate_c)) * up_c) @ w_out

    mesh = Mesh(maxtext_utils.create_device_mesh(cfg), cfg.mesh_axes)
    outs = {}
    for limit in (10.0, None):
      mlp = self._mlp(cfg, limit, mesh=mesh)
      if fused_mlp:
        mlp.wi.kernel.set_value(jnp.asarray(np.stack([w_gate, w_up], axis=1), jnp.float32))
      else:
        mlp.wi_0.kernel.set_value(jnp.asarray(w_gate, jnp.float32))
        mlp.wi_1.kernel.set_value(jnp.asarray(w_up, jnp.float32))
      mlp.wo.kernel.set_value(jnp.asarray(w_out, jnp.float32))
      with mesh, nn_partitioning.axis_rules(cfg.logical_axis_rules):
        outs[limit] = np.asarray(nnx.jit(lambda m, v: m(v, deterministic=True))(mlp, jnp.asarray(x, jnp.float32)))
    np.testing.assert_allclose(outs[10.0], expected, rtol=1e-5, atol=1e-4)
    self.assertFalse(np.allclose(outs[None], expected, rtol=1e-3, atol=1e-2))

  def test_limit_requires_two_activation_glu(self):
    with self.assertRaisesRegex(ValueError, "2-activation GLU"):
      self._mlp(self._config(), 10.0, activations=("relu",))

  @parameterized.named_parameters(("deepseek4_limit", 10.0, 10.0), ("no_limit", -1.0, None))
  def test_routed_and_shared_moe_wires_limit(self, config_limit, expected):
    cfg = self._config(
        model_name="deepseek4-tiny",
        override_model_config=True,
        attention="dot_product",
        mlp_activations_limit=config_limit,
    )
    mesh = Mesh(maxtext_utils.create_device_mesh(cfg), cfg.mesh_axes)
    with nn_partitioning.axis_rules(cfg.logical_axis_rules):
      block = moe.RoutedAndSharedMoE(
          config=cfg,
          mesh=mesh,
          kernel_init=nd_dense_init(1.0, "fan_in", "truncated_normal"),
          kernel_axes=("embed", None),
          rngs=nnx.Rngs(0),
      )
    self.assertEqual(block.shared_experts.activations_limit, expected)


class Tid2EidInitTest(unittest.TestCase):

  def test_rows_are_distinct_valid_experts(self):
    vocab_size, num_experts, num_experts_per_tok = 4096, 16, 4
    table = np.asarray(moe.init_tid2eid(jax.random.PRNGKey(0), vocab_size, num_experts, num_experts_per_tok))
    self.assertEqual(table.shape, (vocab_size, num_experts_per_tok))
    self.assertEqual(table.dtype, np.float32)
    ids = table.astype(np.int32)
    self.assertTrue(np.all((ids >= 0) & (ids < num_experts)))
    self.assertTrue(np.all(np.sort(ids, axis=-1)[:, 1:] != np.sort(ids, axis=-1)[:, :-1]))
    # Every expert is used, so the initial routing is not collapsed onto a few experts.
    self.assertEqual(len(np.unique(ids)), num_experts)

  def test_rejects_top_k_above_num_experts(self):
    with self.assertRaises(ValueError):
      moe.init_tid2eid(jax.random.PRNGKey(0), 8, 4, 5)


class DeepSeekRoutingTest(unittest.TestCase):

  def setUp(self):
    super().setUp()
    self.cfg = pyconfig.initialize(
        [None, get_test_config_path()],
        run_name="deepseek_routing_test",
        enable_checkpointing=False,
        decoder_block="deepseek",
        dtype="bfloat16",
        max_target_length=2,
        max_prefill_predict_length=1,
        per_device_batch_size=1,
        n_routing_groups=4,
        topk_routing_group=2,
        num_experts=16,
        num_experts_per_tok=4,
        sparse_matmul=True,
        base_moe_mlp_dim=1024,
        base_mlp_dim=1024,
    )
    self.rngs = nnx.Rngs(params=0)
    devices_array = maxtext_utils.create_device_mesh(self.cfg)
    self.model = moe.RoutedMoE(
        config=self.cfg,
        num_experts=self.cfg.num_experts,
        num_experts_per_tok=self.cfg.num_experts_per_tok,
        mesh=Mesh(devices_array, self.cfg.mesh_axes),
        kernel_init=nd_dense_init(1.0, "fan_in", "truncated_normal"),
        kernel_axes=("embed", "mlp"),
        dtype=self.cfg.dtype,
        rngs=self.rngs,
    )

  def test_deepseek_routing(self):
    # shape as [batch, sequence, num_experts] = [1,2,16]
    gate_logits = jnp.array(
        [
            [
                [0.20, 0.10, 0.05, 0.10, 0.10, 0.60, 0.30, 0.10, 0.80, 0.01, 0.01, 0.01, 0.05, 0.80, 0.20, 0.10],
                [0.68, 0.20, 0.06, 0.03, 0.32, 0.10, 0.05, 0.02, 0.65, 0.20, 0.04, 0.01, 0.32, 0.10, 0.05, 0.02],
            ]
        ]
    )
    pre_bias_logits = gate_logits - 0.5

    # 4 groups of 1st token:
    #  [0.20, 0.10, 0.05, 0.10] - sum top2 = 0.7
    #  [0.10, 0.60, 0.30, 0.10] - sum top2 = 0.9 (selected group) - index from 4 to 7
    #  [0.80, 0.01, 0.01, 0.01] - sum top2 = 0.81
    #  [0.05, 0.80, 0.20, 0.10] - sum top2 = 1.0 (selected group) - index from 12 to 15
    #
    # 4 groups of 2nd token
    #  [0.68, 0.20, 0.06, 0.03] - sum top2 = 0.88 (selected group) - index from 0 to 3
    #  [0.32, 0.10, 0.05, 0.02] - sum top2 = 0.42
    #  [0.65, 0.20, 0.04, 0.01] - sum top2 = 0.85 (selected group) - index from 8 to 11
    #  [0.32, 0.10, 0.05, 0.02] - sum top2 = 0.42
    #
    # From selected groups to choice top4 for each token
    expected_top_k_indices = jnp.array([[[13, 5, 6, 14], [0, 8, 1, 9]]])
    expected_top_k_weights = jnp.take_along_axis(pre_bias_logits, expected_top_k_indices, axis=-1)
    actual_top_k_weights, actual_top_k_indices = self.model.deepseek_routing(gate_logits, pre_bias_logits)
    self.assertTrue(
        jax.numpy.allclose(expected_top_k_indices, actual_top_k_indices, rtol=1e-05, atol=1e-05, equal_nan=False)
    )
    self.assertTrue(
        jax.numpy.allclose(expected_top_k_weights, actual_top_k_weights, rtol=1e-05, atol=1e-05, equal_nan=False)
    )

  def test_take_along_last_axis_dense_vjp_matches_take_along_axis(self):
    # Distinct top-k indices, as the router produces: forward and gradient must match the stock path exactly.
    logits = jax.random.normal(jax.random.PRNGKey(0), (2, 64, 32), dtype=jnp.bfloat16)
    _, indices = jax.lax.top_k(logits, 4)
    cotangent = jax.random.normal(jax.random.PRNGKey(1), (2, 64, 4), dtype=jnp.float32)

    def loss(x, take):
      return jnp.sum(take(x).astype(jnp.float32) * cotangent)

    def stock(x):
      return jnp.take_along_axis(x, indices, axis=-1)

    def dense(x):
      return moe.take_along_last_axis_dense_vjp(x, indices, x.shape[-1])

    np.testing.assert_array_equal(np.asarray(stock(logits)), np.asarray(dense(logits)))
    np.testing.assert_array_equal(
        np.asarray(jax.grad(lambda x: loss(x, stock))(logits)),
        np.asarray(jax.grad(lambda x: loss(x, dense))(logits)),
    )
    lowered = jax.jit(jax.grad(lambda x: loss(x, dense))).lower(logits).as_text()
    self.assertNotIn("scatter", lowered)

  def test_deepseek_routing_topk_matmul_vjp(self):
    cfg = pyconfig.initialize(
        [None, get_test_config_path()],
        run_name="deepseek_routing_test",
        enable_checkpointing=False,
        decoder_block="deepseek",
        dtype="bfloat16",
        max_target_length=2,
        max_prefill_predict_length=1,
        per_device_batch_size=1,
        n_routing_groups=4,
        topk_routing_group=2,
        num_experts=16,
        num_experts_per_tok=4,
        sparse_matmul=True,
        base_moe_mlp_dim=1024,
        base_mlp_dim=1024,
        router_topk_matmul_vjp=True,
    )
    model = moe.RoutedMoE(
        config=cfg,
        num_experts=cfg.num_experts,
        num_experts_per_tok=cfg.num_experts_per_tok,
        mesh=Mesh(maxtext_utils.create_device_mesh(cfg), cfg.mesh_axes),
        kernel_init=nd_dense_init(1.0, "fan_in", "truncated_normal"),
        kernel_axes=("embed", "mlp"),
        dtype=cfg.dtype,
        rngs=nnx.Rngs(params=0),
    )
    gate_logits = jax.random.normal(jax.random.PRNGKey(2), (2, 8, 16), dtype=jnp.float32)
    pre_bias_logits = gate_logits - 0.5
    cotangent = jax.random.normal(jax.random.PRNGKey(3), (2, 8, 4), dtype=jnp.float32)

    def loss(pre, m):
      w, _ = m.deepseek_routing(gate_logits, pre)
      return jnp.sum(w * cotangent)

    w_ref, i_ref = self.model.deepseek_routing(gate_logits, pre_bias_logits)
    w_new, i_new = model.deepseek_routing(gate_logits, pre_bias_logits)
    np.testing.assert_array_equal(np.asarray(i_ref), np.asarray(i_new))
    np.testing.assert_array_equal(np.asarray(w_ref), np.asarray(w_new))
    np.testing.assert_array_equal(
        np.asarray(jax.grad(loss)(pre_bias_logits, self.model)),
        np.asarray(jax.grad(loss)(pre_bias_logits, model)),
    )

  def test_deepseek_bias_updates(self):
    num_experts = 4
    rate = 0.01
    # total tokens = 16, average tokens = 16 / 4 = 4
    # expert 0 assigned 5 tokens --> overload, update: -0.01
    # expert 1 assigned 4 tokens --> same, update: 0.0
    # expert 2 assigned 3 tokens --> underload, update: 0.01
    # expert 3 assigned 4 tokens --> same, update: 0.0
    # [batch, sequence, top_k] = [2, 4, 2]
    top_k_indices = jnp.array([[[0, 1], [3, 0], [3, 1], [1, 0]], [[0, 3], [2, 0], [1, 2], [2, 3]]])
    expected_updates = jnp.array([-0.01, 0.0, 0.01, 0.0])
    actual_updates = moe.calculate_load_balance_updates(top_k_indices, num_experts, rate)

    assert_moe_close(actual_updates, expected_updates, jnp.float32)

  def test_batch_axis_names(self):
    # pylint: disable=protected-access
    self.assertIsNone(moe._batch_axis_names(None))
    self.assertEqual(moe._batch_axis_names(P("data", "context")), ("data", "context"))
    # 'stage' shards the batch where it acts as data parallelism (layers outside the pipeline).
    self.assertEqual(moe._batch_axis_names(P("stage", "data")), ("stage", "data"))
    self.assertEqual(moe._batch_axis_names(P("tensor", "data")), ("data",))
    self.assertEqual(
        moe._batch_axis_names(P(("data", "fsdp", "context_usp_ulysses", "expert"), "context")),
        ("data", "fsdp", "context_usp_ulysses", "expert", "context"),
    )

  def test_filter_axis_names(self):
    # pylint: disable=protected-access
    axes = moe._batch_axis_names(P(("data", "fsdp", "expert"), "context"))
    # When exclude_axes is a string:
    self.assertEqual(
        moe._filter_axis_names(axes, "expert"),
        ("data", "fsdp", "context"),
    )
    # When exclude_axes is a tuple:
    self.assertEqual(
        moe._filter_axis_names(axes, ("context", "expert")),
        ("data", "fsdp"),
    )
    # When all axes are filtered, result is None:
    only_ep = moe._batch_axis_names(P("expert", None))
    self.assertIsNone(moe._filter_axis_names(only_ep, "expert"))
    # When axis_names is None:
    self.assertIsNone(moe._filter_axis_names(None, "expert"))
    # When exclude_axes is None:
    self.assertEqual(moe._filter_axis_names(axes, None), axes)

  def test_deepseek_bias_updates_multi_slice_psum_reduction(self):
    """Verifies calculate_load_balance_updates reduces counts across mesh axes via real psum all-reduce."""
    num_experts, rate = 4, 0.01
    shard0_indices = jnp.array([0, 0, 1, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 3], dtype=jnp.int32).reshape((2, 4, 2))
    shard1_indices = jnp.array([0, 0, 0, 0, 1, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3], dtype=jnp.int32).reshape((2, 4, 2))

    # Without psum, the two shards compute conflicting local updates:
    assert_moe_close(
        moe.calculate_load_balance_updates(shard0_indices, num_experts, rate),
        jnp.array([0.01, -0.01, 0.0, -0.01]),
        jnp.float32,
    )
    assert_moe_close(
        moe.calculate_load_balance_updates(shard1_indices, num_experts, rate),
        jnp.array([0.0, 0.01, 0.0, -0.01]),
        jnp.float32,
    )

    # Global counts after psum across data/fsdp shards:
    # total tokens = 6 + 6 + 8 + 12 = 32, average tokens per expert = 32 / 4 = 8
    # expert 0: 6 tokens  --> underload (8 - 6 = +2 > 0), update: +0.01
    # expert 1: 6 tokens  --> underload (8 - 6 = +2 > 0), update: +0.01
    # expert 2: 8 tokens  --> balanced  (8 - 8 =  0 == 0), update:  0.0
    # expert 3: 12 tokens --> overload  (8 - 12 = -4 < 0), update: -0.01
    expected_updates = jnp.array([0.01, 0.01, 0.0, -0.01])

    devices = jax.devices()
    n_dev = min(len(devices), 2)
    mesh = Mesh(np.array(devices[:n_dev]).reshape(n_dev, 1), axis_names=("data", "fsdp"))
    top_k_indices = jnp.concatenate([shard0_indices, shard1_indices], axis=0)

    @functools.partial(
        jax.shard_map,
        mesh=mesh,
        in_specs=P(("data", "fsdp"), None, None),
        out_specs=P(),
        check_vma=False,
    )
    def compute_updates(indices):
      return moe.calculate_load_balance_updates(indices, num_experts, rate, axis_names=("data", "fsdp"))

    actual_updates = compute_updates(top_k_indices)
    assert_moe_close(actual_updates, expected_updates, jnp.float32)


class MoeLoopBlock(nnx.Module):
  """Reference implementation from https://github.com/mistralai/mistral-inference.
  This is not included anymore in our repo, due to a limitation of for-loop implementation in sharding.
  """

  def __init__(
      self,
      config: Config,
      mesh: Mesh,
      inputs_shape: tuple[int, ...],
      num_experts: int,
      num_experts_per_tok: int,
      kernel_init: NdInitializer,
      kernel_axes: tuple[str, ...],
      rngs: nnx.Rngs,
      weight_dtype: DType = jnp.float32,
      dtype: DType = jnp.bfloat16,
  ):
    self.config = config
    self.mesh = mesh
    self.inputs_shape = inputs_shape
    self.num_experts = num_experts
    self.num_experts_per_tok = num_experts_per_tok
    self.kernel_init = kernel_init
    self.kernel_axes = kernel_axes
    self.weight_dtype = weight_dtype
    self.dtype = dtype
    self.gate = moe.GateLogit(
        in_features_shape=self.inputs_shape[-1],
        out_features_shape=self.num_experts,
        mesh=self.mesh,
        model_name=self.config.model_name,
        dtype=self.dtype,
        kernel_init=self.kernel_init,
        kernel_axes=self.kernel_axes,
        shard_mode=config.shard_mode,
        rngs=rngs,
    )
    for k in range(self.num_experts):
      expert_module = linears.MlpBlock(
          config=self.config,
          mesh=self.mesh,
          in_features=self.inputs_shape[-1],
          intermediate_dim=self.config.mlp_dim,
          activations=["silu", "linear"],
          intermediate_dropout_rate=self.config.dropout_rate,
          dtype=dtype,
          weight_dtype=weight_dtype,
          rngs=rngs,
      )
      setattr(self, f"mlp_{k}", expert_module)

  def __call__(self, inputs, deterministic: bool = False):
    gate_logits = self.gate(inputs)[0]
    weights, selected_experts = jax.lax.top_k(gate_logits, self.num_experts_per_tok)
    weights = jax.nn.softmax(weights.astype(jnp.float32), axis=-1).astype(self.weight_dtype)
    mlp_lnx = jnp.zeros_like(inputs)
    mlp_lnx = nn.with_logical_constraint(mlp_lnx, ("activation_batch", "activation_length", "activation_embed"))

    for k in range(self.num_experts):
      weights_exp = jnp.sum(jnp.multiply(selected_experts == k, weights), axis=-1)
      getattr(self, f"mlp_{k}")
      mlp_lnx_exp = getattr(self, f"mlp_{k}")(inputs, deterministic=deterministic)
      mlp_lnx_exp = nn.with_logical_constraint(mlp_lnx_exp, ("activation_batch", "activation_length", "activation_embed"))
      mlp_lnx_exp = weights_exp[:, :, None] * mlp_lnx_exp
      mlp_lnx += mlp_lnx_exp

    return mlp_lnx


def get_moe_loop(
    config: Config,
    mesh: Mesh,
    inputs_shape: tuple[int, ...],
    num_experts: int,
    num_experts_per_tok: int,
    kernel_init: NdInitializer,
    kernel_axes: tuple[str, ...],
    weight_dtype: DType = jnp.float32,
    dtype: DType = jnp.bfloat16,
):
  """Creates a MoeLoopBlock Linen module."""
  module = nnx_wrappers.to_linen(
      MoeLoopBlock,
      config=config,
      mesh=mesh,
      inputs_shape=inputs_shape,
      num_experts=num_experts,
      num_experts_per_tok=num_experts_per_tok,
      kernel_init=kernel_init,
      kernel_axes=kernel_axes,
      weight_dtype=weight_dtype,
      dtype=dtype,
      metadata_fn=variable_to_logically_partitioned,
  )
  return module


@pytest.mark.parametrize(
    ("expert_parallelism", "batch_partition"),
    (
        (1, None),
        (2, ("fsdp", "expert")),
    ),
)
def test_sparse_matmul_repairs_batch_specs_only_without_expert_parallelism(expert_parallelism, batch_partition):
  """Sparse MoE only replicates batches when expert routing remains local."""
  fake_moe = SimpleNamespace(
      config=SimpleNamespace(
          shard_exp_on_fsdp=False,
          use_2d_fsdp_sharding=False,
          shard_embed_moe_on_fsdp=False,
          model_name="qwen3.5-35b-a3b",
          decoder_block=DecoderBlockType.QWEN3_5,
          check_vma=False,
          moe_fsdp_use_two_stage_all_gather=False,
          moe_fsdp_grad_reduce_scatter=True,
          hardware="tpu",
          megablox=False,
          use_tokamax_gmm=False,
          num_moe_token_chunks=1,
          shard_mode="auto",
          moe_pin_sparse_core_all_gathers=False,
          moe_pin_sparse_core_fsdp_all_gathers=False,
          moe_pin_sparse_core_ep_all_gathers=False,
          moe_flat_fsdp_weights=False,
          moe_dropless_fallback=None,
          load_balance_loss_weight=0.0,
          moe_transpose_wo_drhs=False,
          moe_gmm_fusion_mode="none",
      ),
      mesh=SimpleNamespace(
          axis_names=("diloco", "fsdp", "expert"), shape={"diloco": 2, "fsdp": 32, "expert": expert_parallelism}
      ),
      rngs=object(),
      get_expert_parallelism_size=lambda: expert_parallelism,
      _expert_parallelism_name="expert",
      wi_kernel_axes=("exp", "embed", "mlp"),
      wo_kernel_axes=("exp", "mlp", "embed"),
      per_expert_scale=None,
      weight_dtype=jnp.float32,
      dtype=jnp.bfloat16,
  )
  original_batch_partition = "fsdp" if expert_parallelism == 1 else ("fsdp", "expert")
  fake_moe._logical_to_mesh_axes = lambda logical_axes: P(  # pylint: disable=protected-access
      *(original_batch_partition if axis == "activation_batch" else None for axis in logical_axes)
  )
  fake_moe._maybe_shard_with_pspec = lambda value, _pspec, **_kwargs: value  # pylint: disable=protected-access
  fake_moe.sow = lambda *_args, **_kwargs: None

  inputs = SimpleNamespace(shape=(4, 1024, 2048))
  gate_logits = SimpleNamespace(shape=(4, 1024, 256))
  w0 = SimpleNamespace(shape=(256, 2048, 512))
  w1 = SimpleNamespace(shape=(256, 2048, 512))
  wo = SimpleNamespace(shape=(256, 512, 2048))
  captured = {}

  def fake_shard_map(function, *, mesh, in_specs, out_specs, check_vma):
    del function, mesh, check_vma
    captured["in_specs"] = in_specs
    captured["out_specs"] = out_specs
    return lambda x, *_args: (x, None, None, jnp.bool_(False), jnp.bool_(False), None)

  with mock.patch.object(jax, "shard_map", side_effect=fake_shard_map):
    output, _, _ = moe.RoutedMoE.sparse_matmul(  # pylint: disable=unbalanced-tuple-unpacking
        fake_moe,
        inputs,
        gate_logits,
        None,
        w0,
        w1,
        wo,
        None,
        None,
        None,
    )

  assert output is inputs
  in_specs = moe.SparseMatmulArgs(*captured["in_specs"])
  assert in_specs.inputs == P(batch_partition, None, None)
  assert in_specs.gate_logits == P(batch_partition, None, None)
  assert in_specs.pre_bias_logits is None
  assert in_specs.decoder_tokens is None
  assert captured["out_specs"][0] == P(batch_partition, None, None)
  assert captured["out_specs"][3] == P(batch_partition)


@pytest.mark.parametrize(
    ("weight_dtype", "dtype", "scan_layers", "expect_barrier"),
    (
        (jnp.bfloat16, jnp.bfloat16, True, True),
        (jnp.float32, jnp.float32, True, True),
        (jnp.float32, jnp.bfloat16, True, False),
        # Without a layer scan there is no loop to hoist the gather out of.
        (jnp.bfloat16, jnp.bfloat16, False, False),
    ),
)
def test_sparse_matmul_pins_expert_kernel_all_gather_when_the_upcast_is_an_identity(
    weight_dtype, dtype, scan_layers, expect_barrier
):
  """Sparse MoE keeps the FSDP kernel gather from being hoisted out of a scanned decoder."""
  fake_moe = SimpleNamespace(
      config=SimpleNamespace(
          scan_layers=scan_layers,
          shard_exp_on_fsdp=False,
          use_2d_fsdp_sharding=False,
          shard_embed_moe_on_fsdp=False,
          model_name="qwen3.5-35b-a3b",
          decoder_block=DecoderBlockType.QWEN3_5,
          check_vma=False,
          moe_fsdp_use_two_stage_all_gather=False,
          moe_fsdp_grad_reduce_scatter=True,
          hardware="tpu",
          megablox=False,
          use_tokamax_gmm=False,
          num_moe_token_chunks=1,
          shard_mode="auto",
          moe_pin_sparse_core_all_gathers=False,
          moe_pin_sparse_core_fsdp_all_gathers=False,
          moe_pin_sparse_core_ep_all_gathers=False,
          moe_flat_fsdp_weights=False,
          moe_dropless_fallback=None,
          load_balance_loss_weight=0.0,
          moe_transpose_wo_drhs=False,
          moe_gmm_fusion_mode="none",
      ),
      mesh=SimpleNamespace(axis_names=("diloco", "fsdp", "expert"), shape={"diloco": 2, "fsdp": 32, "expert": 1}),
      rngs=object(),
      get_expert_parallelism_size=lambda: 1,
      _expert_parallelism_name="expert",
      wi_kernel_axes=("exp", "embed", "mlp"),
      wo_kernel_axes=("exp", "mlp", "embed"),
      per_expert_scale=None,
      weight_dtype=weight_dtype,
      dtype=dtype,
  )
  fake_moe._logical_to_mesh_axes = lambda logical_axes: P(  # pylint: disable=protected-access
      *("fsdp" if axis == "activation_batch" else None for axis in logical_axes)
  )
  sharded = []

  def record_shard(value, _pspec, **_kwargs):
    sharded.append(value)
    return value

  fake_moe._maybe_shard_with_pspec = record_shard  # pylint: disable=protected-access
  fake_moe.sow = lambda *_args, **_kwargs: None

  w0 = SimpleNamespace(shape=(256, 2048, 512))
  w1 = SimpleNamespace(shape=(256, 2048, 512))
  wo = SimpleNamespace(shape=(256, 512, 2048))
  barriered = tuple(SimpleNamespace(shape=w.shape) for w in (w0, w1, wo))

  def fake_shard_map(function, *, mesh, in_specs, out_specs, check_vma):
    del function, mesh, in_specs, out_specs, check_vma
    return lambda x, *_args: (x, None, None, jnp.bool_(False), jnp.bool_(False), None)

  with (
      mock.patch.object(jax, "shard_map", side_effect=fake_shard_map),
      mock.patch.object(moe, "_forward_optimization_barrier", return_value=barriered) as barrier,
  ):
    moe.RoutedMoE.sparse_matmul(
        fake_moe,
        SimpleNamespace(shape=(4, 1024, 2048)),
        SimpleNamespace(shape=(4, 1024, 256)),
        None,
        w0,
        w1,
        wo,
        None,
        None,
        None,
    )

  def was_sharded(value):
    return any(value is candidate for candidate in sharded)

  if expect_barrier:
    assert barrier.call_count == 1
    assert all(a is b for a, b in zip(barrier.call_args.args[0], (w0, w1, wo), strict=True))
    assert all(was_sharded(kernel) for kernel in barriered)
    assert not any(was_sharded(kernel) for kernel in (w0, w1, wo))
  else:
    barrier.assert_not_called()
    assert all(was_sharded(kernel) for kernel in (w0, w1, wo))


# The TC ragged sort tests' moe_mlp_dim (256) is smaller than the default 1024 gmm_v2 mlp tiles.
_GMM_V2_SMALL_MLP_TILES = {f"{w}_tile_{p}_mlp_dim": 256 for w in ("wi", "wo") for p in ("fwd", "dlhs", "drhs")}


def _get_routed_moe_expected_output(rng, hidden_states, cfg, mesh, cache=None):
  """Retrieves expected output from Routed Mixture of Experts (optionally cached across identical configs)."""
  key = None
  if cache is not None:
    key = (
        jax.device_count(),
        tuple(mesh.shape.items()),
        tuple(np.asarray(rng).tolist()),
        hidden_states.shape,
        str(hidden_states.dtype),
        hashlib.sha256(np.asarray(hidden_states).tobytes()).digest(),
        cfg.num_experts,
        cfg.num_experts_per_tok,
        cfg.base_emb_dim,
        cfg.base_mlp_dim,
        cfg.mlp_dim,
        str(cfg.dtype),
        str(cfg.weight_dtype),
        cfg.float32_gate_logits,
        cfg.model_name,
        tuple(cfg.mlp_activations),
        cfg.routed_scaling_factor,
        cfg.routed_score_func,
        cfg.routed_bias,
        cfg.shard_mode,
        cfg.custom_mesh_and_rule,
        cfg.dropout_rate,
        cfg.fused_mlp,
        cfg.matmul_precision,
    )
    if key in cache:
      return cache[key]

  model = get_moe_loop(
      config=cfg,
      mesh=mesh,
      inputs_shape=hidden_states.shape,
      num_experts=cfg.num_experts,
      num_experts_per_tok=cfg.num_experts_per_tok,
      kernel_init=nd_dense_init(1.0, "fan_in", "truncated_normal"),
      kernel_axes=("embed", "mlp"),
      dtype=jnp.float32,
      weight_dtype=cfg.weight_dtype,
  )
  hidden_states_f32 = hidden_states.astype(jnp.float32)
  variables = jax.jit(lambda: linen_wrappers.init_variables(model, {"params": rng, "dropout": rng}))()
  output = jax.jit(model.apply)(variables, hidden_states_f32)  # pylint: disable=not-callable
  result = (variables, jax.device_get(output.astype(cfg.dtype)))
  if cache is not None:
    cache[key] = result
  return result


def _get_routed_moe_output(variables, hidden_states, cfg, mesh):
  """Retrieves output from RoutedMoE using weights converted from the reference loop."""
  model = linen_wrappers.to_linen(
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

  # convert format of parameters
  kernel = variables["params"]["gate"]["kernel"].value
  kernel = kernel.astype(cfg.weight_dtype)

  exp_wi_0 = []
  exp_wi_1 = []
  exp_wo = []

  for i in range(cfg.num_experts):
    tmp_wi_0 = variables["params"][f"mlp_{i}"]["wi_0"]["kernel"].value
    tmp_wi_0 = jnp.reshape(tmp_wi_0, (1, cfg.base_emb_dim, cfg.base_mlp_dim))
    tmp_wi_1 = variables["params"][f"mlp_{i}"]["wi_1"]["kernel"].value
    tmp_wi_1 = jnp.reshape(tmp_wi_1, (1, cfg.base_emb_dim, cfg.base_mlp_dim))
    tmp_wo = variables["params"][f"mlp_{i}"]["wo"]["kernel"].value
    tmp_wo = jnp.reshape(tmp_wo, (1, cfg.base_mlp_dim, cfg.base_emb_dim))

    exp_wi_0.append(tmp_wi_0)
    exp_wi_1.append(tmp_wi_1)
    exp_wo.append(tmp_wo)

  wi_0 = jnp.concatenate(exp_wi_0, axis=0, dtype=cfg.weight_dtype)
  wi_1 = jnp.concatenate(exp_wi_1, axis=0, dtype=cfg.weight_dtype)
  wo = jnp.concatenate(exp_wo, axis=0, dtype=cfg.weight_dtype)

  moe_variables = {"params": {"gate": {"kernel": kernel}, "wi_0": wi_0, "wi_1": wi_1, "wo": wo}}

  output = jax.jit(model.apply)(moe_variables, hidden_states)  # pylint: disable=not-callable
  return output


class RoutedMoeTest(parameterized.TestCase):
  """Routed Mixture of Experts test."""

  @parameterized.product(compute_gradient=(False, True), flag=("moe_use_direct_token_gather", "moe_sc_gather_reduce"))
  def test_permute_direct_token_gather_matches_repeat_and_sort(self, compute_gradient, flag):
    inputs = jnp.arange(24, dtype=jnp.float32).reshape(2, 3, 4)
    selected_experts = jnp.array(
        [
            [[3, 1], [0, 2], [1, 3]],
            [[2, 0], [3, 2], [0, 1]],
        ],
        dtype=jnp.int32,
    )
    weights = jnp.arange(12, dtype=jnp.float32).reshape(2, 3, 2)
    gate_logits = jnp.zeros((2, 3, 4), dtype=jnp.float32)

    def permute(x, use_direct_token_gather):
      flags = {"moe_use_direct_token_gather": False, "moe_sc_gather_reduce": False, flag: use_direct_token_gather}
      routed_moe = SimpleNamespace(
          config=SimpleNamespace(
              decoder_block=None,
              load_balance_loss_weight=0.0,
              num_experts=4,
              use_ragged_sort=False,
              use_ring_of_experts=False,
              **flags,
          ),
          dtype=jnp.float32,
          is_hash_routing=False,
          num_experts=4,
          num_experts_per_tok=2,
          get_expert_parallelism_size=lambda: 1,
          get_topk=lambda *_args, **_kwargs: (weights, selected_experts),
          should_update_load_balance=lambda: False,
      )
      return moe.RoutedMoE.permute(routed_moe, x, gate_logits, gate_logits)

    if compute_gradient:
      cotangent = jnp.arange(48, dtype=jnp.float32).reshape(12, 4)
      expected = jax.grad(lambda x: jnp.sum(permute(x, False)[0] * cotangent))(inputs)
      result = jax.grad(lambda x: jnp.sum(permute(x, True)[0] * cotangent))(inputs)
      np.testing.assert_array_equal(result, expected)
    else:
      expected = permute(inputs, False)
      result = permute(inputs, True)
      for actual_value, expected_value in zip(result, expected):
        if expected_value is None:
          self.assertIsNone(actual_value)
        else:
          np.testing.assert_array_equal(actual_value, expected_value)

  @parameterized.parameters(True, False)
  def test_moe_routed_output_device_saves_routed_output(self, sparse_matmul):
    """moe_routed_output=device under remat_policy=custom saves the routed output (tokens x emb) as a residual."""
    cfg = pyconfig.initialize(
        [None, get_test_config_path()],
        run_name="routed_output_tag_test",
        remat_policy="custom",
        moe_routed_output="device",
        enable_checkpointing=False,
        dtype="float32",
        max_target_length=4,
        max_prefill_predict_length=1,
        per_device_batch_size=1,
        num_experts=4,
        num_experts_per_tok=2,
        base_emb_dim=128,
        base_mlp_dim=256,
        base_moe_mlp_dim=256,
        sparse_matmul=sparse_matmul,
        megablox=False,
        capacity_factor=-1,
    )
    model = moe.RoutedMoE(
        config=cfg,
        num_experts=cfg.num_experts,
        num_experts_per_tok=cfg.num_experts_per_tok,
        mesh=Mesh(maxtext_utils.create_device_mesh(cfg), cfg.mesh_axes),
        kernel_init=nd_dense_init(1.0, "fan_in", "truncated_normal"),
        kernel_axes=("embed", "mlp"),
        dtype=cfg.dtype,
        rngs=nnx.Rngs(params=0),
    )
    inputs = jnp.ones((int(cfg.per_device_batch_size) * jax.device_count(), 4, cfg.emb_dim), jnp.float32)
    graphdef, state = nnx.split(model)
    # Build the policy the way the decoder does for remat_policy=custom.
    save_names, offload_names = maxtext_utils.get_save_and_offload_names(cfg)
    policy = jax.checkpoint_policies.save_and_offload_only_these_names(
        names_which_can_be_saved=save_names,
        names_which_can_be_offloaded=offload_names,
        offload_src="device",
        offload_dst="pinned_host",
    )
    # A squared loss, like the post-feedforward norm, needs the routed output in its backward.
    loss = jax.checkpoint(lambda st, x: jnp.sum(jnp.square(nnx.merge(graphdef, st)(x)[0])), policy=policy)
    saved = [aval for aval, src in saved_residuals(loss, state, inputs) if "named 'moe_routed_output'" in src]
    self.assertLen(saved, 1)
    self.assertEqual(saved[0].shape, inputs.shape)

  def test_moe_routed_output_device_matches_remat_with_sc_gather_reduce(self):
    """With moe_sc_gather_reduce, saving moe_routed_output keeps the loss and every gradient of the remat run."""

    def run(routed_output):
      cfg = pyconfig.initialize(
          [None, get_test_config_path()],
          run_name=f"routed_output_sc_{routed_output}",
          remat_policy="custom",
          moe_routed_output=routed_output,
          moe_sc_gather_reduce=True,
          enable_checkpointing=False,
          dtype="float32",
          weight_dtype="float32",
          matmul_precision="highest",
          max_target_length=4,
          max_prefill_predict_length=1,
          per_device_batch_size=1,
          num_experts=4,
          num_experts_per_tok=2,
          base_emb_dim=128,
          base_mlp_dim=256,
          base_moe_mlp_dim=256,
          sparse_matmul=True,
          megablox=False,
          capacity_factor=-1,
      )
      model = moe.RoutedMoE(
          config=cfg,
          num_experts=cfg.num_experts,
          num_experts_per_tok=cfg.num_experts_per_tok,
          mesh=Mesh(maxtext_utils.create_device_mesh(cfg), cfg.mesh_axes),
          kernel_init=nd_dense_init(1.0, "fan_in", "truncated_normal"),
          kernel_axes=("embed", "mlp"),
          dtype=cfg.dtype,
          rngs=nnx.Rngs(params=0),
      )
      inputs = jax.random.normal(
          jax.random.PRNGKey(1), (int(cfg.per_device_batch_size) * jax.device_count(), 4, cfg.emb_dim), jnp.float32
      )
      graphdef, params, rest = nnx.split(model, nnx.Param, ...)
      save_names, offload_names = maxtext_utils.get_save_and_offload_names(cfg)
      policy = jax.checkpoint_policies.save_and_offload_only_these_names(
          names_which_can_be_saved=save_names,
          names_which_can_be_offloaded=offload_names,
          offload_src="device",
          offload_dst="pinned_host",
      )
      loss = jax.checkpoint(lambda p, x: jnp.sum(jnp.square(nnx.merge(graphdef, p, rest)(x)[0])), policy=policy)
      return jax.value_and_grad(loss)(params, inputs)

    value_saved, grads_saved = run("device")
    value_remat, grads_remat = run("remat")
    np.testing.assert_allclose(value_saved, value_remat, rtol=1e-6)
    jax.tree.map(lambda a, b: np.testing.assert_allclose(a, b, rtol=1e-5, atol=1e-6), grads_saved, grads_remat)

  def test_moe_routed_output_rejects_te_moe_block(self):
    """te_moe_block returns before the moe_routed_output tag, so a non-remat setting is rejected."""
    with self.assertRaisesRegex(ValueError, "moe_routed_output=device is not supported with te_moe_block"):
      pyconfig.initialize(
          [None, get_test_config_path()],
          run_name="routed_output_te_test",
          enable_checkpointing=False,
          num_experts=4,
          num_experts_per_tok=2,
          base_mlp_dim=256,
          base_moe_mlp_dim=256,
          sparse_matmul=True,
          te_moe_block=True,
          remat_policy="custom",
          moe_routed_output="device",
      )

  def _fold_expert_scale_run(self, fold, model_mode=MODEL_MODE_TRAIN, lower_only=False, **overrides):
    """Output and parameter gradients of a Gemma 4 RoutedMoE (8 experts, top-2, f32) with a non-unit scale.

    With `lower_only`, the forward and gradient functions are only traced and lowered, not run.
    """
    settings = {
        "enable_checkpointing": False,
        "dtype": "float32",
        "weight_dtype": "float32",
        "matmul_precision": "highest",
        "max_target_length": 4,
        "max_prefill_predict_length": 1,
        "per_device_batch_size": 1,
        "decoder_block": "gemma4",
        "num_experts": 8,
        "num_experts_per_tok": 2,
        "base_emb_dim": 128,
        "base_mlp_dim": 256,
        "base_moe_mlp_dim": 256,
        "sparse_matmul": True,
        "megablox": False,
        "capacity_factor": -1,
    }
    cfg = pyconfig.initialize(
        [None, get_test_config_path()],
        run_name=f"fold_expert_scale_{fold}",
        moe_fold_expert_scale_into_wo=fold,
        **(settings | overrides),
    )
    mesh = maxtext_utils.get_mesh_from_config(cfg)
    with jax.set_mesh(mesh), nn_partitioning.axis_rules(cfg.logical_axis_rules):
      model = moe.RoutedMoE(
          config=cfg,
          num_experts=cfg.num_experts,
          num_experts_per_tok=cfg.num_experts_per_tok,
          mesh=mesh,
          kernel_init=nd_dense_init(1.0, "fan_in", "truncated_normal"),
          kernel_axes=("embed", "mlp"),
          dtype=cfg.dtype,
          rngs=nnx.Rngs(params=0),
      )
      self.assertIsNotNone(model.per_expert_scale)
      model.per_expert_scale.value = jnp.array([0.5, 1.5, 2.0, 0.25, 0.3, 1.7, 1.1, 0.6], jnp.float32)
      if cfg.mlp_bias:
        model.wo_bias.value = jax.random.normal(jax.random.PRNGKey(2), model.wo_bias.value.shape, jnp.float32)
      inputs = jax.random.normal(
          jax.random.PRNGKey(1), (int(cfg.per_device_batch_size) * jax.device_count(), 4, cfg.emb_dim), jnp.float32
      )
      graphdef, params, rest = nnx.split(model, nnx.Param, ...)
      # Params on their logical shardings, as in training: under shard_exp_on_fsdp, wo's expert dim and
      # per_expert_scale then sit on different mesh axes.
      params = jax.tree.map(jax.device_put, params, sharding.nnx_construct_named_sharding(params, mesh))

      def forward(p):
        return nnx.merge(graphdef, p, rest)(inputs, model_mode=model_mode)[0]

      fns = (jax.jit(forward), jax.jit(jax.grad(lambda p: jnp.sum(jnp.square(forward(p))))))
      return tuple(fn.lower(params) if lower_only else fn(params) for fn in fns)

  @parameterized.named_parameters(
      ("default_rules", {}),
      ("shard_exp_on_fsdp", {"shard_exp_on_fsdp": True}),
      ("explicit", {"shard_mode": "explicit"}),
      ("explicit_shard_exp_on_fsdp", {"shard_mode": "explicit", "shard_exp_on_fsdp": True}),
      # Ring of experts routes in roe_ag_and_route; with top-k before the EP all-gather it calls get_topk directly.
      ("ring_of_experts", {"use_ring_of_experts": True, "ici_expert_parallelism": 2}),
      (
          "ring_of_experts_topk_before_all_gather",
          {"use_ring_of_experts": True, "ici_expert_parallelism": 2, "moe_topk_before_ep_all_gather": True},
      ),
      # Packed routing gather: get_topk runs once per layer in maybe_pack_and_all_gather_routing.
      (
          "ring_of_experts_packed_routing_gather",
          {
              "use_ring_of_experts": True,
              "ici_expert_parallelism": 2,
              "moe_topk_before_ep_all_gather": True,
              "moe_roe_packed_routing_gather": True,
          },
      ),
      # The in-layer dropless fallback reruns get_topk in _check_ragged_overflow; in explicit mode reading the
      # module's per_expert_scale there fails at trace time.
      (
          "ring_of_experts_layer_fallback_explicit",
          {
              "use_ring_of_experts": True,
              "ici_expert_parallelism": 2,
              "use_ragged_sort": True,
              "ragged_gather_fallback": True,
              "ragged_gather_reduce_fallback": True,
              "ragged_buffer_factor": 1.0,
              "moe_dropless_fallback": "layer",
              "shard_mode": "explicit",
          },
      ),
  )
  def test_fold_expert_scale_into_wo_matches_topk_scale(self, overrides):
    """moe_fold_expert_scale_into_wo scales wo by per_expert_scale; output and gradients match the top-k gather path."""
    if overrides.get("ici_expert_parallelism", 1) > 1 and jax.device_count() % 2:
      self.skipTest("Needs an even number of devices for ici_expert_parallelism=2.")
    out_fold, grads_fold = self._fold_expert_scale_run(True, **overrides)
    out_ref, grads_ref = self._fold_expert_scale_run(False, **overrides)
    np.testing.assert_allclose(out_fold, out_ref, rtol=1e-5, atol=1e-5)
    self.assertEqual(jax.tree.structure(grads_fold), jax.tree.structure(grads_ref))
    jax.tree.map(lambda a, b: np.testing.assert_allclose(a, b, rtol=1e-4, atol=1e-5), grads_fold, grads_ref)
    self.assertGreater(float(jnp.abs(grads_fold["per_expert_scale"].value).sum()), 0.0)

  def test_fold_expert_scale_into_wo_traces_explicit_expert_parallel(self):
    """Explicit mode, shard_exp_on_fsdp and EP: wo's expert dim is on fsdp while per_expert_scale is on expert.

    (A size-1 mesh axis is dropped from shardings, so the two only disagree with EP > 1.) Traced only: this layout
    needs ragged-all-to-all, which XLA:CPU cannot run.
    """
    if jax.device_count() % 2:
      self.skipTest("Needs an even number of devices for ici_expert_parallelism=2.")
    self._fold_expert_scale_run(
        True, lower_only=True, shard_mode="explicit", shard_exp_on_fsdp=True, ici_expert_parallelism=2, megablox=True
    )

  @parameterized.parameters(MODEL_MODE_PREFILL, MODEL_MODE_AUTOREGRESSIVE, None)
  def test_fold_expert_scale_into_wo_training_only(self, model_mode):
    """Outside training the flag changes nothing: the output is bit-identical to the flag-off layer."""
    out_fold, _ = self._fold_expert_scale_run(True, model_mode=model_mode)
    out_ref, _ = self._fold_expert_scale_run(False, model_mode=model_mode)
    np.testing.assert_array_equal(out_fold, out_ref)

  def test_fold_expert_scale_into_wo_keeps_mlp_bias_scaled(self):
    """With mlp_bias the top-k path also scales wo_bias, which a scaled wo would not, so the flag must not apply."""
    out_fold, grads_fold = self._fold_expert_scale_run(True, mlp_bias=True)
    out_ref, grads_ref = self._fold_expert_scale_run(False, mlp_bias=True)
    np.testing.assert_allclose(out_fold, out_ref, rtol=1e-5, atol=1e-5)
    jax.tree.map(lambda a, b: np.testing.assert_allclose(a, b, rtol=1e-4, atol=1e-5), grads_fold, grads_ref)

  def test_fold_expert_scale_into_wo_noop_without_per_expert_scale(self):
    """Models without a per-expert router scale ignore moe_fold_expert_scale_into_wo."""
    cfg = pyconfig.initialize(
        [None, get_test_config_path()],
        run_name="fold_expert_scale_noop",
        enable_checkpointing=False,
        max_target_length=4,
        max_prefill_predict_length=1,
        per_device_batch_size=1,
        num_experts=4,
        num_experts_per_tok=2,
        base_emb_dim=128,
        base_mlp_dim=256,
        base_moe_mlp_dim=256,
        sparse_matmul=True,
        megablox=False,
        capacity_factor=-1,
        moe_fold_expert_scale_into_wo=True,
    )
    model = moe.RoutedMoE(
        config=cfg,
        num_experts=cfg.num_experts,
        num_experts_per_tok=cfg.num_experts_per_tok,
        mesh=Mesh(maxtext_utils.create_device_mesh(cfg), cfg.mesh_axes),
        kernel_init=nd_dense_init(1.0, "fan_in", "truncated_normal"),
        kernel_axes=("embed", "mlp"),
        dtype=cfg.dtype,
        rngs=nnx.Rngs(params=0),
    )
    self.assertIsNone(model.per_expert_scale)
    self.assertFalse(model._fold_expert_scale_into_wo())  # pylint: disable=protected-access

  def test_fold_expert_scale_into_wo_off_with_qwag(self):
    """fp8 weight all-gather (QWAG) keeps the top-k scale: its wo quantization scale would not follow a scaled wo."""

    def gate(**overrides):
      cfg = pyconfig.initialize(
          [None, get_test_config_path()],
          run_name="fold_expert_scale_qwag",
          enable_checkpointing=False,
          decoder_block="gemma4",
          max_target_length=4,
          max_prefill_predict_length=1,
          per_device_batch_size=1,
          num_experts=4,
          num_experts_per_tok=2,
          base_emb_dim=128,
          base_mlp_dim=256,
          base_moe_mlp_dim=256,
          sparse_matmul=True,
          megablox=False,
          capacity_factor=-1,
          shard_exp_on_fsdp=True,
          moe_fold_expert_scale_into_wo=True,
          **overrides,
      )
      model = moe.RoutedMoE(
          config=cfg,
          num_experts=cfg.num_experts,
          num_experts_per_tok=cfg.num_experts_per_tok,
          mesh=Mesh(maxtext_utils.create_device_mesh(cfg), cfg.mesh_axes),
          kernel_init=nd_dense_init(1.0, "fan_in", "truncated_normal"),
          kernel_axes=("embed", "mlp"),
          dtype=cfg.dtype,
          rngs=nnx.Rngs(params=0),
      )
      return model._fold_expert_scale_into_wo()  # pylint: disable=protected-access

    self.assertTrue(gate())
    self.assertFalse(
        gate(
            quantization="fp8_full",
            use_qwix_quantization=True,
            hardware="tpu",
            use_tokamax_gmm=True,
            weight_quantization_calibration_method="absmax",
        )
    )

  @parameterized.named_parameters(
      # Routing weights move before wo, so the combine is a plain sum on unsort_and_sum.
      ("weights_before_wo", {}),
      # With a wo bias the bias is weighted too (w * (h @ wo + b) = (w * h) @ wo + w * b), so still a plain sum.
      ("mlp_bias", {"mlp_bias": True}),
  )
  def test_sc_gather_reduce_loss_and_grad(self, overrides):
    """moe_sc_gather_reduce matches the flag-off layer in loss and every gradient, up to bf16 rounding."""

    def _cfg(moe_sc_gather_reduce):
      return pyconfig.initialize(
          [None, get_test_config_path()],
          run_name=f"moe_sc_gather_reduce_{moe_sc_gather_reduce}",
          enable_checkpointing=False,
          model_name="qwen3-30b-a3b",
          num_experts=8,
          num_experts_per_tok=2,
          override_model_config=True,
          base_emb_dim=256,
          base_mlp_dim=128,
          base_moe_mlp_dim=128,
          dtype="bfloat16",
          megablox=False,
          sparse_matmul=True,
          moe_sc_gather_reduce=moe_sc_gather_reduce,
          per_device_batch_size=1,
          max_target_length=32,
          float32_gate_logits=True,
          **overrides,
      )

    def _loss_and_grad(cfg, variables, hidden_states):
      mesh = Mesh(maxtext_utils.create_device_mesh(cfg), cfg.mesh_axes)
      model = linen_wrappers.to_linen(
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

      def loss_fn(params, x):
        out, lb_loss, _ = model.apply({"params": params}, x)
        loss = jnp.mean(out.astype(jnp.float32) ** 2)
        return loss if lb_loss is None else loss + lb_loss.astype(jnp.float32)

      with jax.set_mesh(mesh), nn_partitioning.axis_rules(cfg.logical_axis_rules):
        if variables is None:
          variables = model.init({"params": jax.random.PRNGKey(0), "dropout": jax.random.PRNGKey(0)}, hidden_states)
          # Biases are zero-initialized; make them nonzero so the mlp_bias path is checked.
          leaves, treedef = jax.tree_util.tree_flatten_with_path(variables)
          keys = jax.random.split(jax.random.PRNGKey(1), len(leaves))
          variables = jax.tree_util.tree_unflatten(
              treedef,
              [
                  0.1 * jax.random.normal(key, v.shape, v.dtype) if "bias" in jax.tree_util.keystr(path) else v
                  for key, (path, v) in zip(keys, leaves)
              ],
          )
        loss, grads = jax.jit(jax.value_and_grad(loss_fn, argnums=(0, 1)))(variables["params"], hidden_states)
      return variables, loss, grads

    cfg_off = _cfg(False)
    hidden_states = jax.random.uniform(
        jax.random.PRNGKey(2345),
        (int(cfg_off.per_device_batch_size) * jax.device_count(), cfg_off.max_target_length, cfg_off.base_emb_dim),
        dtype=cfg_off.dtype,
    )
    variables, loss_off, grads_off = _loss_and_grad(cfg_off, None, hidden_states)
    with mock.patch.object(moe.RoutedMoE, "unpermute", autospec=True, side_effect=moe.RoutedMoE.unpermute) as unpermute:
      _, loss_on, grads_on = _loss_and_grad(_cfg(True), variables, hidden_states)
    self.assertTrue(unpermute.call_args.kwargs["sc_prescaled"])  # The combine is the plain top-k sum.

    np.testing.assert_allclose(loss_on, loss_off, rtol=1e-2)
    leaves_off, _ = jax.tree_util.tree_flatten_with_path(grads_off)
    leaves_on, treedef_on = jax.tree_util.tree_flatten(grads_on)
    self.assertEqual(jax.tree_util.tree_structure(grads_off), treedef_on)
    for (path, g_off), g_on in zip(leaves_off, leaves_on):
      g_off, g_on = np.asarray(g_off, np.float32), np.asarray(g_on, np.float32)
      # bf16 activations: compare relative to the gradient's scale.
      np.testing.assert_allclose(
          g_on, g_off, rtol=0, atol=3e-2 * np.max(np.abs(g_off)) + 1e-8, err_msg=jax.tree_util.keystr(path)
      )

  @pytest.mark.gpu_only
  def test_te_grouped_dense_zeros_leftover_rows(self):
    """MaxText passes true group sizes; TE must zero rows past sum(group_sizes).

    EP=1 forbids ragged_buffer_factor, so the full MoE path cannot allocate a
    padded buffer in this single-process test. The leftover contract is the
    same FFI MaxText calls: sum(group_sizes) < M must be zeros, not NaNs.
    """
    _skip_unless_te_single_local_device(self)
    from transformer_engine.jax.dense import grouped_dense  # pylint: disable=import-outside-toplevel

    batch, hidden, out, num_groups = 32, 64, 32, 4
    group_sizes = jnp.array([8, 6, 4, 2], dtype=jnp.int32)
    self.assertLess(int(group_sizes.sum()), batch)
    keys = jax.random.split(jax.random.PRNGKey(0), 3)
    inputs = jax.random.normal(keys[0], (batch, hidden), dtype=jnp.bfloat16)
    inputs = inputs.at[int(group_sizes.sum()) :].set(jnp.nan)
    kernel = jax.random.normal(keys[1], (num_groups, hidden, out), dtype=jnp.bfloat16)
    bias = jax.random.normal(keys[2], (num_groups, out), dtype=jnp.bfloat16)

    use_v2 = maxtext_types.is_te_grouped_gemm_v2_supported(jnp.bfloat16)

    def loss_fn(x, w, b):
      if use_v2:
        # TE v2 leaves rows past sum(group_sizes) uninitialized and drops to v1 on fused bias;
        # mirror te_grouped_dense_gmm's exact masking and post-GEMM bias path.
        valid = (jnp.arange(x.shape[0], dtype=jnp.int32) < jnp.sum(group_sizes, dtype=jnp.int32))[:, None]
        zero = jnp.zeros((), dtype=x.dtype)
        y = grouped_dense(jnp.where(valid, x, zero), w, group_sizes, contracting_dims=((1,), (1,)), bias=None)
        seg_ids = jnp.repeat(jnp.arange(w.shape[0], dtype=jnp.int32), group_sizes, total_repeat_length=x.shape[0])
        y = jnp.where(valid, y + b[seg_ids], zero)
      else:
        y = grouped_dense(x, w, group_sizes, contracting_dims=((1,), (1,)), bias=b)
      return jnp.sum(y.astype(jnp.float32)), y

    (loss, output), grads = jax.value_and_grad(loss_fn, argnums=(0, 1, 2), has_aux=True)(inputs, kernel, bias)
    if use_v2:
      active = int(group_sizes.sum())
      seg_ids = jnp.repeat(jnp.arange(num_groups, dtype=jnp.int32), group_sizes, total_repeat_length=batch)
      ref = jax.lax.ragged_dot(inputs[:active], kernel, group_sizes) + bias[seg_ids[:active]]
      _assert_te_bf16_close("v2_active_rows", output[:active], ref)
    leftover = output[int(group_sizes.sum()) :].astype(jnp.float32)
    self.assertTrue(bool(jnp.isfinite(loss)))
    self.assertFalse(bool(jnp.isnan(leftover).any()))
    self.assertEqual(float(jnp.max(jnp.abs(leftover))), 0.0)
    for name, grad in zip(("dx", "dw", "db"), grads):
      self.assertTrue(bool(jnp.isfinite(grad.astype(jnp.float32)).all()), msg=f"{name} has NaN/Inf")

  def test_dense(self):
    cfg = pyconfig.initialize(
        [None, get_test_config_path()],
        run_name="moe_block_dense_test",
        enable_checkpointing=False,
        model_name="qwen3-30b-a3b",
        num_experts=8,
        num_experts_per_tok=2,
        override_model_config=True,
        base_emb_dim=512,
        base_mlp_dim=256,
        base_moe_mlp_dim=256,
        dtype="float32",
        megablox=False,
        sparse_matmul=False,
        per_device_batch_size=1,
        max_target_length=32,
        float32_gate_logits=True,
    )

    rng = jax.random.PRNGKey(2345)
    rng_model, rng_hidden_states = jax.random.split(rng)
    device_count = jax.device_count()
    hidden_states = jax.random.uniform(
        rng_hidden_states,
        (int(cfg.per_device_batch_size) * device_count, cfg.max_target_length, cfg.base_emb_dim),
        dtype=cfg.dtype,
    )

    devices_array = maxtext_utils.create_device_mesh(cfg)
    mesh = Mesh(devices_array, cfg.mesh_axes)
    variables, expected_output = _get_routed_moe_expected_output(rng_model, hidden_states, cfg, mesh)
    actual_output, _, _ = _get_routed_moe_output(variables, hidden_states, cfg, mesh)
    assert_moe_close(actual_output, expected_output, cfg.dtype)

  @pytest.mark.tpu_only
  def test_moe_emb_chunking_random_routing(self):
    cfg_chunked = pyconfig.initialize(
        [None, get_test_config_path()],
        run_name="moe_block_chunking_rr_test",
        enable_checkpointing=False,
        model_name="qwen3-30b-a3b",
        num_experts=8,
        num_experts_per_tok=2,
        override_model_config=True,
        base_emb_dim=1024,
        base_mlp_dim=256,
        base_moe_mlp_dim=256,
        dtype="bfloat16",
        weight_dtype="bfloat16",
        megablox=False,
        sparse_matmul=True,
        use_tokamax_gmm=True,
        use_gmm_v2=True,
        num_moe_emb_chunks=4,
        use_ring_of_experts=True,
        ici_expert_parallelism=4,
        use_random_routing=True,
        mlp_bias=True,
        per_device_batch_size=1,
        max_target_length=32,
        float32_gate_logits=True,
        **_GMM_V2_SMALL_MLP_TILES,
    )

    cfg_non_chunked = pyconfig.initialize(
        [None, get_test_config_path()],
        run_name="moe_block_non_chunking_rr_test",
        enable_checkpointing=False,
        model_name="qwen3-30b-a3b",
        num_experts=8,
        num_experts_per_tok=2,
        override_model_config=True,
        base_emb_dim=1024,
        base_mlp_dim=256,
        base_moe_mlp_dim=256,
        dtype="bfloat16",
        weight_dtype="bfloat16",
        megablox=False,
        sparse_matmul=True,
        use_tokamax_gmm=True,
        use_gmm_v2=True,
        num_moe_emb_chunks=0,
        ici_expert_parallelism=4,
        use_ring_of_experts=True,
        use_random_routing=True,
        mlp_bias=True,
        per_device_batch_size=1,
        max_target_length=32,
        float32_gate_logits=True,
        **_GMM_V2_SMALL_MLP_TILES,
    )

    rng = jax.random.PRNGKey(1234)
    rng_model, rng_hidden_states = jax.random.split(rng)
    device_count = jax.device_count()
    hidden_states = jax.random.uniform(
        rng_hidden_states,
        (int(cfg_chunked.per_device_batch_size) * device_count, cfg_chunked.max_target_length, cfg_chunked.base_emb_dim),
        dtype=cfg_chunked.dtype,
    )

    devices_array = maxtext_utils.create_device_mesh(cfg_chunked)
    mesh = Mesh(devices_array, cfg_chunked.mesh_axes)

    moe_chunked = moe.RoutedMoE(
        config=cfg_chunked,
        num_experts=cfg_chunked.num_experts,
        num_experts_per_tok=cfg_chunked.num_experts_per_tok,
        mesh=mesh,
        kernel_init=nd_dense_init(1.0, "fan_in", "truncated_normal"),
        kernel_axes=("embed", "mlp"),
        intermediate_dim=cfg_chunked.mlp_dim,
        dtype=cfg_chunked.dtype,
        rngs=nnx.Rngs(params=rng_model),
    )

    moe_non_chunked = moe.RoutedMoE(
        config=cfg_non_chunked,
        num_experts=cfg_non_chunked.num_experts,
        num_experts_per_tok=cfg_non_chunked.num_experts_per_tok,
        mesh=mesh,
        kernel_init=nd_dense_init(1.0, "fan_in", "truncated_normal"),
        kernel_axes=("embed", "mlp"),
        intermediate_dim=cfg_non_chunked.mlp_dim,
        dtype=cfg_non_chunked.dtype,
        rngs=nnx.Rngs(params=rng_model),
    )

    moe_non_chunked.gate.kernel.value = moe_chunked.gate.kernel.value
    moe_non_chunked.wi_0.value = moe_chunked.wi_0.value
    moe_non_chunked.wi_1.value = moe_chunked.wi_1.value
    moe_non_chunked.wo.value = moe_chunked.wo.value

    forward = nnx.jit(lambda m, x: m(x)[0])
    chunked_out = forward(moe_chunked, hidden_states)
    non_chunked_out = forward(moe_non_chunked, hidden_states)

    self.assertTrue(jax.numpy.allclose(chunked_out, non_chunked_out, rtol=1e-01, atol=1e-01, equal_nan=False))

  @parameterized.named_parameters(
      ("embed_fixed", {"shard_embed_moe_on_fsdp": True}, "fixed,-224,224"),
      ("embed_absmax", {"shard_embed_moe_on_fsdp": True}, "absmax"),
      ("exp_absmax", {"shard_exp_on_fsdp": True}, "absmax"),
  )
  @pytest.mark.tpu_only
  def test_shard_embed_moe_on_fsdp(self, shard_flag, weight_calibration_method):
    if jax.device_count() != 4:
      self.skipTest("shard_embed_moe_on_fsdp test requires exactly 4 devices")

    cfg = pyconfig.initialize(
        [None, get_test_config_path()],
        run_name="moe_block_shard_embed_test",
        enable_checkpointing=False,
        model_name="qwen3-30b-a3b",
        num_experts=8,
        num_experts_per_tok=2,
        override_model_config=True,
        base_emb_dim=512,
        base_mlp_dim=256,
        base_moe_mlp_dim=256,
        dtype="bfloat16",
        megablox=True,
        sparse_matmul=True,
        use_tokamax_gmm=True,
        use_gmm_v2=True,
        per_device_batch_size=4,
        ici_fsdp_parallelism=4,
        **shard_flag,
        max_target_length=32,
        float32_gate_logits=True,
        quantize_router_proj=False,
        quantization="fp8_full",
        use_qwix_quantization=True,
        weight_quantization_calibration_method=weight_calibration_method,
        act_quantization_calibration_method="fixed,-224,224",
        bwd_quantization_calibration_method="absmax",
        **_GMM_V2_SMALL_MLP_TILES,
    )

    def get_fp8_full_qwix_rule_for_test(config):
      return [
          qwix.QtRule(
              module_path=".*",
              weight_qtype=jnp.float8_e4m3fn,
              act_qtype=jnp.float8_e4m3fn,
              bwd_qtype=jnp.float8_e5m2,
              weight_calibration_method=config.weight_quantization_calibration_method,
              act_calibration_method=config.act_quantization_calibration_method,
              bwd_calibration_method=config.bwd_quantization_calibration_method,
              op_names=("gmm", "ragged_dot"),
          ),
      ]

    rng = jax.random.PRNGKey(2345)
    rng_model, rng_hidden_states = jax.random.split(rng)
    device_count = jax.device_count()
    hidden_states = jax.random.uniform(
        rng_hidden_states,
        (int(cfg.per_device_batch_size) * device_count, cfg.max_target_length, cfg.base_emb_dim),
        dtype=cfg.dtype,
    )

    devices_array = maxtext_utils.create_device_mesh(cfg)
    mesh = Mesh(devices_array, cfg.mesh_axes)

    # Instantiate QAG-quantized model with shard_embed_moe_on_fsdp
    model_qag = linen_wrappers.to_linen(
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
        weight_dtype=cfg.dtype,
    )
    quantization_rule = get_fp8_full_qwix_rule_for_test(cfg)
    quantization_provider = qwix.QtProvider(quantization_rule)
    model_qag = qwix.quantize_model(model_qag, quantization_provider)

    with jax.set_mesh(mesh), nn_partitioning.axis_rules(cfg.logical_axis_rules):
      variables_qag = jax.jit(
          lambda: linen_wrappers.init_variables(model_qag, {"params": rng_model, "dropout": rng_model})
      )()
      output_qag, _, _ = jax.jit(model_qag.apply)(variables_qag, hidden_states.astype(jnp.float32))
      self.assertEqual(output_qag.shape, hidden_states.shape)

  def _tp_as_ep_test_config(self, rule, **overrides):
    """Small float32 Qwen3-MoE (8-expert top-2) on an expert=2 x tensor=2 mesh, with default rules (rule="") or tp-as-ep."""
    return pyconfig.initialize(
        [None, get_test_config_path()],
        **{
            "run_name": f"moe_tp_as_ep_{rule or 'default'}",
            "enable_checkpointing": False,
            "model_name": "qwen3-30b-a3b",
            "num_experts": 8,
            "num_experts_per_tok": 2,
            "override_model_config": True,
            "base_emb_dim": 64,
            "base_mlp_dim": 64,
            "base_moe_mlp_dim": 64,
            "dtype": "float32",
            "weight_dtype": "float32",
            "megablox": True,
            "sparse_matmul": True,
            "per_device_batch_size": 2,
            "max_target_length": 64,
            "ici_expert_parallelism": 2,
            "ici_tensor_parallelism": 2,
            "float32_gate_logits": True,
            "custom_mesh_and_rule": rule,
            **overrides,
        },
    )

  def _tp_as_ep_test_model(self, cfg, mesh):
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

  def test_tp_as_ep_matches_default_loss_and_grads(self):
    """tp-as-ep gives the same loss and gradients as the default rules, through the CPU-compatible ring-of-experts path."""
    if jax.device_count() != 4:
      self.skipTest("tp-as-ep parity test requires exactly 4 devices")

    def _loss_and_grad(cfg, variables, hidden_states):
      """Returns (variables, (loss, grads)) for a squared-output loss plus the load-balance loss."""
      mesh = Mesh(maxtext_utils.create_device_mesh(cfg), cfg.mesh_axes)
      model = self._tp_as_ep_test_model(cfg, mesh)

      def loss_fn(params, x):
        out, lb_loss, _ = model.apply({"params": params}, x)
        loss = jnp.mean(out.astype(jnp.float32) ** 2)
        if lb_loss is not None:
          loss = loss + lb_loss.astype(jnp.float32)
        return loss

      with jax.set_mesh(mesh), nn_partitioning.axis_rules(cfg.logical_axis_rules):
        if variables is None:
          variables = linen_wrappers.init_variables(
              model, {"params": jax.random.PRNGKey(0), "dropout": jax.random.PRNGKey(0)}
          )
        return variables, jax.jit(jax.value_and_grad(loss_fn, argnums=(0, 1)))(variables["params"], hidden_states)

    cfg_default = self._tp_as_ep_test_config("", use_ring_of_experts=True)
    cfg_tp_as_ep = self._tp_as_ep_test_config("tp-as-ep", use_ring_of_experts=True)
    hidden_states = jax.random.uniform(
        jax.random.PRNGKey(2345),
        (
            int(cfg_default.per_device_batch_size) * jax.device_count(),
            cfg_default.max_target_length,
            cfg_default.base_emb_dim,
        ),
        dtype=jnp.float32,
    )

    variables, (loss_default, grads_default) = _loss_and_grad(cfg_default, None, hidden_states)
    _, (loss_tp_as_ep, grads_tp_as_ep) = _loss_and_grad(cfg_tp_as_ep, variables, hidden_states)

    np.testing.assert_allclose(float(loss_tp_as_ep), float(loss_default), rtol=1e-5)
    leaves_default, treedef = jax.tree_util.tree_flatten(grads_default)
    leaves_tp_as_ep, treedef_tp_as_ep = jax.tree_util.tree_flatten(grads_tp_as_ep)
    self.assertEqual(treedef, treedef_tp_as_ep)
    for i, (g_default, g_tp_as_ep) in enumerate(zip(leaves_default, leaves_tp_as_ep)):
      self.assertEqual(g_default.shape, g_tp_as_ep.shape, f"grad shape mismatch at leaf {i}")
      diff = float(jnp.max(jnp.abs(g_tp_as_ep - g_default)))
      scale = float(jnp.max(jnp.abs(g_default))) or 1.0
      self.assertLess(diff / scale, 1e-4, f"grad mismatch at leaf {i}: max abs diff {diff}")

  def test_tp_as_ep_uses_tensor_axis_for_expert_parallelism(self):
    """tp-as-ep shards experts over (expert, tensor) and removes tensor-axis collectives from the MoE body."""
    if jax.device_count() != 4:
      self.skipTest("tp-as-ep sharding test requires exactly 4 devices")
    hidden_states = jnp.zeros((2 * jax.device_count(), 64, 64), dtype=jnp.float32)
    collectives, out_specs = {}, {}
    for rule in ("", "tp-as-ep"):
      cfg = self._tp_as_ep_test_config(rule)
      mesh = Mesh(maxtext_utils.create_device_mesh(cfg), cfg.mesh_axes)
      model = self._tp_as_ep_test_model(cfg, mesh)
      with jax.set_mesh(mesh), nn_partitioning.axis_rules(cfg.logical_axis_rules):
        # Trace only: XLA:CPU cannot run ragged_all_to_all, so build zero params from shapes.
        abstract = jax.eval_shape(functools.partial(model.init, {"params": jax.random.PRNGKey(0)}, hidden_states))
        params = jax.tree.map(lambda s: jnp.zeros(s.shape, s.dtype), abstract["params"])
        jaxpr = jax.make_jaxpr(model.apply)({"params": params}, hidden_states)
      collectives[rule], out_specs[rule] = collectives_and_shard_map_out_specs(jaxpr.jaxpr)

    cfg = self._tp_as_ep_test_config("tp-as-ep")
    mesh = Mesh(maxtext_utils.create_device_mesh(cfg), cfg.mesh_axes)
    with jax.set_mesh(mesh), nn_partitioning.axis_rules(cfg.logical_axis_rules):
      block = moe.RoutedMoE(
          config=cfg,
          num_experts=cfg.num_experts,
          num_experts_per_tok=cfg.num_experts_per_tok,
          mesh=mesh,
          kernel_init=nd_dense_init(1.0, "fan_in", "truncated_normal"),
          kernel_axes=("embed", "mlp"),
          rngs=nnx.Rngs(params=0),
          intermediate_dim=cfg.mlp_dim,
          dtype=cfg.dtype,
      )
    # Default kernel axes; the tp-as-ep rules map them onto expert x tensor with an unsharded mlp dim.
    self.assertEqual(block.wi_kernel_axes, ("exp", "embed_moe", "mlp_moe"))
    self.assertEqual(block.wo_kernel_axes, ("exp", "mlp_moe", "embed_moe"))
    self.assertEqual(block.get_tensor_parallelism_size(), 1)
    self.assertEqual(block.get_expert_parallelism_size(), 4)
    self.assertEqual(
        sharding.logical_to_mesh_axes(block.wi_kernel_axes, mesh, cfg.logical_axis_rules),
        P(("expert", "tensor"), None, None),
    )

    self.assertTrue([c for c in collectives[""] if c[1] == ("tensor",)])
    self.assertFalse([c for c in collectives["tp-as-ep"] if c[1] == ("tensor",)])
    self.assertIn(("expert", "tensor"), [c[1] for c in collectives["tp-as-ep"]])
    self.assertEqual(out_specs[""], [P("expert", None, "tensor")])
    self.assertEqual(out_specs["tp-as-ep"], [P("expert", "tensor", None)])

  def test_random_routing(self):
    bs, seq_len, num_experts, num_experts_per_tok = 12, 1024, 8, 2
    rng = jax.random.PRNGKey(0)
    rng, logits_key = jax.random.split(rng)
    gate_logits = jax.random.normal(logits_key, (bs, seq_len, num_experts))

    rng, run_key = jax.random.split(rng)
    _, top_k_indices = moe.random_routing(run_key, gate_logits, num_experts_per_tok)

    flat_indices = top_k_indices.flatten()
    counts = jnp.bincount(flat_indices, length=num_experts)
    expected_count = bs * seq_len * num_experts_per_tok // num_experts
    tol = 0.05

    lower_bound = expected_count - expected_count * tol
    upper_bound = expected_count + expected_count * tol
    is_with_tolerance = (counts >= lower_bound) & (counts <= upper_bound)
    self.assertTrue(is_with_tolerance.all())

  def test_local_permute_no_offset(self):
    """Tests local_permute with is_offset=False across multiple shards."""
    num_experts = 8
    num_shards = 4
    experts_per_shard = num_experts // num_shards  # 2 experts per shard

    # Global group sizes for each of the 8 experts
    # Expert 0 gets 0 token, Expert 1 gets 1, ..., Expert 7 gets 7 tokens.
    global_group_sizes = jnp.arange(num_experts)
    total_assignments = jnp.sum(global_group_sizes)

    original_inputs = jnp.arange(total_assignments * 5, dtype=jnp.int32).reshape(total_assignments, 5)

    # Calculate the cumulative sum of global group sizes to determine shard input slices
    global_group_sizes_cumsum = jnp.cumsum(global_group_sizes)

    shard_start_indices = jnp.concatenate(
        [jnp.array([0]), global_group_sizes_cumsum[:-experts_per_shard:experts_per_shard]]
    )
    shard_end_indices = global_group_sizes_cumsum[experts_per_shard - 1 :: experts_per_shard]

    #               *****Expected outputs****
    # Shard 0: tokens for global experts 0, 1 (0+1=1 tokens)
    #  expected_local_group_size: [0, 1]
    #  expected_sorted_inputs: original_inputs[:0+1]
    #  expected_sorted_indices: [0]]
    #  expected_sorted_experts_ids: [1]
    # Shard 1: tokens for global experts 2, 3 (2+3=5 tokens)
    #  expected_local_group_size: [2, 3]
    #  expected_sorted_inputs: original_inputs[1:1+2+3]
    #  expected_sorted_indices: [0,1,2,3,4]
    #  expected_sorted_experts_ids: [0]*2 + [1]*3
    # Shard 2: tokens for global experts 4, 5 (4+5=9 tokens)
    #  expected_local_group_size: [4, 5]
    #  expected_sorted_inputs: original_inputs[6:6+4+5]
    #  expected_sorted_indices: [0,1,2,3,4,5,6,7,8]
    #  expected_sorted_experts_ids: [0]*4 + [1]*5
    # Shard 3: tokens for global experts 6, 7 (6+7=13 tokens)
    #  expected_local_group_size: [6, 7]
    #  expected_sorted_inputs: original_inputs[15:15+13]
    #  expected_sorted_indices: [0,1,2,3,4,5,6,7,8,9,10,11,12]
    #  expected_sorted_experts_ids: [0]*6 + [1]*7
    for shard_index in range(num_shards):
      # Determine the input slice for the current shard
      start_idx = shard_start_indices[shard_index]
      end_idx = shard_end_indices[shard_index]
      inputs_shard = original_inputs[start_idx:end_idx]
      shard_total_tokens = end_idx - start_idx

      # Get the global group sizes relevant to this shard's experts
      global_group_sizes_for_shard = global_group_sizes[
          shard_index * experts_per_shard : (shard_index + 1) * experts_per_shard
      ]

      # Get the actual local_permute outputs.
      sorted_inputs, sorted_indices, local_group_size, sorted_experts_ids = moe.RoutedMoE.local_permute(
          inputs_shard,
          global_group_sizes[None, :],
          experts_per_shard,
          shard_index,
          use_custom_sort_vjp=False,
          is_offset=False,
      )

      # Calculate expected outputs for the current shard
      expected_local_group_size = global_group_sizes_for_shard
      # With is_offset=False, input is assumed pre-sorted by expert, so sorted_inputs is the input itself.
      expected_sorted_inputs = inputs_shard
      # Indices are relative to inputs_shard, and since it's already sorted, they are just arange.
      expected_sorted_indices = jnp.arange(shard_total_tokens)
      # Local expert IDs: repeat local expert index (0, 1, ...) by its count,
      # masking unpopulated tail slots to the sentinel experts_per_shard.
      expected_sorted_experts_ids = jnp.repeat(
          jnp.arange(experts_per_shard), expected_local_group_size, total_repeat_length=shard_total_tokens
      )
      expected_sorted_experts_ids = jnp.where(
          jnp.arange(shard_total_tokens) < jnp.sum(expected_local_group_size),
          expected_sorted_experts_ids,
          experts_per_shard,
      )

      self.assertTrue(
          jnp.array_equal(sorted_inputs, expected_sorted_inputs), f"Shard {shard_index}: sorted_inputs mismatch"
      )
      self.assertTrue(
          jnp.array_equal(sorted_indices, expected_sorted_indices), f"Shard {shard_index}: sorted_indices mismatch"
      )
      self.assertTrue(
          jnp.array_equal(local_group_size, expected_local_group_size), f"Shard {shard_index}: local_group_size mismatch"
      )
      self.assertTrue(
          jnp.array_equal(sorted_experts_ids, expected_sorted_experts_ids),
          f"Shard {shard_index}: sorted_experts_ids mismatch",
      )

  def test_local_permute_offset(self):
    experts_per_group = 2
    expert_groups = 4  # aka number of expert shards.
    num_experts = 8

    # Global group sizes for each of the 8 experts
    # Each entry i specifies the number of tokens assigned to expert i.
    simple_group_sizes = jnp.arange(8)
    manual_global_group_sizes = jnp.array([0, 0, 1, 1, 2, 0, 2, 2])
    for global_expert_counts in [simple_group_sizes, manual_global_group_sizes]:
      for shard_id in range(expert_groups):
        # Unpermuted data. shape: (sum(global_expert_counts), 5)
        x = jnp.tile(jnp.arange(1, jnp.sum(global_expert_counts) + 1).reshape(-1, 1), (1, 5))

        # The number of expert IDs assigned to each expert shard.
        local_group_sizes = jnp.sum(jnp.reshape(global_expert_counts, (expert_groups, experts_per_group)), axis=-1)

        # Expert assignments corresponding to each entry of x.
        # NOTE: It is assumed that x is sorted in order of expert ID (because it is previously
        # passed through permute()), so expert_assignments just repeats the expert ID using counts from
        # global_expert_counts.
        expert_assignments = jnp.repeat(jnp.arange(0, num_experts), repeats=global_expert_counts)

        # Offset for the start of each shard (aka expert group). Offset for shard i is the sum
        # of the number of tokens assigned to all shards (local_group_size) before i.
        input_offsets = jnp.concatenate((jnp.array([0]), jnp.cumsum(local_group_sizes)[:-1]))

        # Actual results of local_permute().
        permuted_x, local_sorted_indices, local_expert_counts, local_expert_assignments = moe.RoutedMoE.local_permute(
            x,
            global_expert_counts[None, :],
            experts_per_group,
            shard_index=shard_id,
            use_custom_sort_vjp=False,
            is_offset=True,
            global_sorted_experts=expert_assignments,
        )

        # permuted_x should be equivalent to slicing x at the input offset for that shard.
        assert jnp.all(
            permuted_x[: local_group_sizes[shard_id]]
            == x[input_offsets[shard_id] : input_offsets[shard_id] + local_group_sizes[shard_id]]
        ), f"Local permuted rows do not match their unpermuted original rows for shard_id={shard_id}"

        # local_sorted_indices should match the indices of the slice from x corresponding to this shard.
        # That can be computed by taking all of the indices between the input_offset for the current shard
        # until the last index belonging to the current shard (i.e. input_offset[shard_id] + local_group_sizes[shard_id]).
        assert jnp.all(
            local_sorted_indices[: local_group_sizes[shard_id]]
            == jnp.arange(input_offsets[shard_id], input_offsets[shard_id] + local_group_sizes[shard_id])
        ), (
            "Local permuted row indices do not match their respective unpermuted indices in the "
            f"original inputs for shard_id={shard_id}!"
        )

        # local_expert_counts should correspond to slicing experts_per_group values from global_expert_counts
        # for the shard_id.
        assert jnp.all(
            local_expert_counts == global_expert_counts[shard_id * experts_per_group : (shard_id + 1) * experts_per_group]
        ), "Local permuted group sizes do not match the respective unpermuted expert bincounts for shard_id={shard_id}."

        # local_expert_assignments should correspond to taking a slice out of expert_assignments.
        # The slice size is shard i's size (local_group_sizes[i]]) and the slice should start
        # at input_offsets[i].
        assert jnp.all(
            local_expert_assignments[: local_group_sizes[shard_id]]
            == jnp.mod(
                expert_assignments[input_offsets[shard_id] : input_offsets[shard_id] + local_group_sizes[shard_id]],
                experts_per_group,
            )
        ), (
            "Local permuted expert assignments to not match the expected unpermuted expert assignments "
            f"for shard_id={shard_id}."
        )

  def test_get_all_to_all_params_sharded_batch(self):
    num_expert_parallelism_sharded = 4

    # all_group_sizes[i, j] = num inputs batch_shard i sends to expert_shard j
    all_group_sizes_sharded = jnp.array([[1, 2, 0, 3], [4, 0, 1, 2], [0, 3, 2, 1], [2, 1, 4, 0]], dtype=jnp.int32)

    # The offset for the current batch shard (row) to send inputs to a particular expert
    # shard (column), will be the cumulative number of tokens sent to all previous experts.
    # Example: batch shard 1
    # all_group_sizes_sharded[1] = [4, 0, 1, 2]:
    # input_offsets = [0, 4, 4+0, 4+0+1] = [0, 4, 4, 5]
    expected_input_offsets_sharded = jnp.array([[0, 1, 3, 3], [0, 4, 4, 5], [0, 0, 3, 5], [0, 2, 3, 7]], dtype=jnp.int32)

    # The number of tokens that the current batch shard (row) sends to each expert shard (columns)
    # is recorded in all_group_sizes_sharded[row].
    expected_send_sizes_sharded = jnp.array([[1, 2, 0, 3], [4, 0, 1, 2], [0, 3, 2, 1], [2, 1, 4, 0]], dtype=jnp.int32)

    # The offset at which each expert shard (column) will receive the current batch shard's (row)
    # input is the cumulative number of tokens received by all previous batch shards (rows)
    # for that expert.
    # (batch shard 0) output_offsets = [0, 0, 0, 0]
    # (batch shard 1) output_offsets = [0+1, 0+2, 0+0, 0+3])
    # (batch shard 2) output_offsets = [0+1+4, 0+2+0, 0+0+1, 0+3+2])
    # ...
    expected_output_offsets_sharded = jnp.array([[0, 0, 0, 0], [1, 2, 0, 3], [5, 2, 1, 5], [5, 5, 3, 6]], dtype=jnp.int32)

    # The number of inputs a particular expert shard (col) receives from all of the batch_shards (rows).
    # Example: expert shard 1
    # Receives 2 from batch_shard 0, 0 from batch_shard 1, 3 from batch_shard 2, 1 from batch_shard 3
    # Which is the same as all_group_sizes_sharded[:, 1].
    expected_recv_sizes_sharded = jnp.array([[1, 4, 0, 2], [2, 0, 3, 1], [0, 1, 2, 4], [3, 2, 1, 0]], dtype=jnp.int32)

    for expert_shard_id in range(num_expert_parallelism_sharded):
      exp_in_off = expected_input_offsets_sharded[expert_shard_id]
      exp_send_sz = expected_send_sizes_sharded[expert_shard_id]
      exp_out_off = expected_output_offsets_sharded[expert_shard_id]
      exp_recv_sz = expected_recv_sizes_sharded[expert_shard_id]

      in_off, send_sz, out_off, recv_sz = moe.RoutedMoE.get_all_to_all_params(
          all_group_sizes_sharded, expert_shard_id, num_expert_parallelism_sharded, is_batch_sharded=True
      )
      self.assertTrue(
          jnp.array_equal(in_off, exp_in_off), f"Sharded Batch: Input offsets mismatch for shard {expert_shard_id}"
      )
      self.assertTrue(
          jnp.array_equal(send_sz, exp_send_sz), f"Sharded Batch: Send sizes mismatch for shard {expert_shard_id}"
      )
      self.assertTrue(
          jnp.array_equal(out_off, exp_out_off), f"Sharded Batch: Output offsets mismatch for shard {expert_shard_id}"
      )
      self.assertTrue(
          jnp.array_equal(recv_sz, exp_recv_sz), f"Sharded Batch: Receive sizes mismatch for shard {expert_shard_id}"
      )

  def test_get_all_to_all_params_unsharded_batch(self):
    """Tests get_all_to_all_params with a simple hard-coded example using 4 expert shards."""
    num_expert_parallelism_unsharded = 4

    # group_sizes_unsharded[i] = num inputs that each expert_shard i is responsible for.
    group_sizes_unsharded = jnp.array([6, 7, 6, 7], dtype=jnp.int32)

    # Each expert shard will send their data starting at index 0.
    expected_input_offsets_unsharded_template = jnp.array([0, 0, 0, 0], dtype=jnp.int32)

    # Each expert shard will send the amount of data they are responsible for
    # (indicated by group_sizes_unsharded).
    expected_send_sizes_unsharded_per_shard = jnp.array(
        [[6, 6, 6, 6], [7, 7, 7, 7], [6, 6, 6, 6], [7, 7, 7, 7]], dtype=jnp.int32
    )

    # When the batches are fully replicated (unsharded) then each batch will receive expert i's
    # data at the cumulative sum of the amount of input received from all previous experts.
    # (batch shard 0) output_offsets = [0, 0, 0, 0]
    # (batch shard 1) output_offsets = [0+6, 0+6, 0+6, 0+6])
    # (batch shard 2) output_offsets = [0+6+7, 0+6+7, 0+6+7, 0+6+7])
    # Which is just the cumulative sum of 0 and group_sizes_unsharded.
    expected_output_offsets_unsharded_per_shard = jnp.array(
        [[0, 0, 0, 0], [6, 6, 6, 6], [13, 13, 13, 13], [19, 19, 19, 19]], dtype=jnp.int32
    )

    # Each (replicated) batch shard will the amount of data from each expert specified by
    # group_sizes_unsharded.
    expected_recv_sizes_unsharded_template = jnp.array([6, 7, 6, 7], dtype=jnp.int32)

    for expert_shard_id in range(num_expert_parallelism_unsharded):
      exp_in_off = expected_input_offsets_unsharded_template
      exp_send_sz = expected_send_sizes_unsharded_per_shard[expert_shard_id]
      exp_out_off = expected_output_offsets_unsharded_per_shard[expert_shard_id]
      exp_recv_sz = expected_recv_sizes_unsharded_template

      in_off, send_sz, out_off, recv_sz = moe.RoutedMoE.get_all_to_all_params(
          group_sizes_unsharded, expert_shard_id, num_expert_parallelism_unsharded, is_batch_sharded=False
      )
      self.assertTrue(
          jnp.array_equal(in_off, exp_in_off), f"Unsharded Batch: Input offsets mismatch for shard {expert_shard_id}"
      )
      self.assertTrue(
          jnp.array_equal(send_sz, exp_send_sz), f"Unsharded Batch: Send sizes mismatch for shard {expert_shard_id}"
      )
      self.assertTrue(
          jnp.array_equal(out_off, exp_out_off), f"Unsharded Batch: Output offsets mismatch for shard {expert_shard_id}"
      )
      self.assertTrue(
          jnp.array_equal(recv_sz, exp_recv_sz), f"Unsharded Batch: Receive sizes mismatch for shard {expert_shard_id}"
      )

  def test_ragged_buffer_balanced(self):
    ragged_buffer_factor = 1.0
    local_batch = 32768
    ep_degree = 4  # unused for ragged_factor>0
    num_experts_per_tok = 8  # unused for ragged_factor>0
    global_experts = 256  # unused for ragged_factor>0

    expected_ragged_buffer = 32768
    actual_ragged_buffer = moe.RoutedMoE.get_ragged_buffer_size(
        local_batch, ep_degree, global_experts, num_experts_per_tok, ragged_buffer_factor
    )
    self.assertEqual(expected_ragged_buffer, actual_ragged_buffer)

  def test_ragged_buffer_larger(self):
    ragged_buffer_factor = 2.0
    local_batch = 32768
    ep_degree = 4  # unused for ragged_factor>0
    num_experts_per_tok = 8  # unused for ragged_factor>0
    global_experts = 256  # unused for ragged_factor>0

    expected_ragged_buffer = 65536
    actual_ragged_buffer = moe.RoutedMoE.get_ragged_buffer_size(
        local_batch, ep_degree, global_experts, num_experts_per_tok, ragged_buffer_factor
    )
    self.assertEqual(expected_ragged_buffer, actual_ragged_buffer)

  def test_small_ep_worst_case(self):
    ragged_buffer_factor = -1.0  # Not using ragged_buffer_factor
    local_batch = 32768
    num_experts_per_tok = 8
    global_experts = 256
    ep_degree = 4

    expected_ragged_buffer = 131072  # local_batch * ep_degree
    actual_ragged_buffer = moe.RoutedMoE.get_ragged_buffer_size(
        local_batch, ep_degree, global_experts, num_experts_per_tok, ragged_buffer_factor
    )
    self.assertEqual(expected_ragged_buffer, actual_ragged_buffer)

  def test_large_ep_worst_case(self):
    ragged_buffer_factor = -1.0  # Not using ragged_buffer_factor
    local_batch = 32768
    num_experts_per_tok = 8
    global_experts = 256
    ep_degree = 128

    expected_ragged_buffer = 1048576  # (32768) * (global_exp / top_k)
    actual_ragged_buffer = moe.RoutedMoE.get_ragged_buffer_size(
        local_batch, ep_degree, global_experts, num_experts_per_tok, ragged_buffer_factor
    )
    self.assertEqual(expected_ragged_buffer, actual_ragged_buffer)


class RoutedMoeReferenceParityTest(parameterized.TestCase):
  """Accelerator RoutedMoE parity tests sharing a class-scoped dense reference cache."""

  @classmethod
  def tearDownClass(cls):
    if hasattr(cls, "_expected_output_cache"):
      delattr(cls, "_expected_output_cache")
    super().tearDownClass()

  def get_expected_output(self, rng, hidden_states, cfg, mesh):
    """Retrieve expected output from Routed Mixture of Experts (cached across identical configs)."""
    cache = getattr(self.__class__, "_expected_output_cache", {})
    result = _get_routed_moe_expected_output(rng, hidden_states, cfg, mesh, cache=cache)
    setattr(self.__class__, "_expected_output_cache", cache)
    return result

  def get_moe_output(self, variables, hidden_states, cfg, mesh):
    """Retrieve expected output from MoE."""
    return _get_routed_moe_output(variables, hidden_states, cfg, mesh)

  @pytest.mark.tpu_only
  @parameterized.named_parameters(
      ("default", False),
      # 64 top-k indices per device are far below the SparseCore kernel's minimum (16384 on TPU7x), so this covers the
      # layer with the TensorCore top-k sum, not the kernel.
      ("sc_gather_reduce_tensorcore_fallback", True),
  )
  def test_megablox(self, moe_sc_gather_reduce):
    cfg = pyconfig.initialize(
        [None, get_test_config_path()],
        run_name="moe_block_megablox_test",
        enable_checkpointing=False,
        model_name="qwen3-30b-a3b",
        num_experts=8,
        num_experts_per_tok=2,
        override_model_config=True,
        base_emb_dim=512,
        base_mlp_dim=256,
        base_moe_mlp_dim=256,
        dtype="bfloat16",
        megablox=True,
        sparse_matmul=True,
        moe_sc_gather_reduce=moe_sc_gather_reduce,
        per_device_batch_size=1,
        max_target_length=32,
        float32_gate_logits=True,
    )

    rng = jax.random.PRNGKey(1234)
    rng_model, rng_hidden_states = jax.random.split(rng)
    device_count = jax.device_count()
    hidden_states = jax.random.uniform(
        rng_hidden_states,
        (int(cfg.per_device_batch_size) * device_count, cfg.max_target_length, cfg.base_emb_dim),
        dtype=cfg.dtype,
    )

    devices_array = maxtext_utils.create_device_mesh(cfg)
    mesh = Mesh(devices_array, cfg.mesh_axes)
    variables, expected_output = self.get_expected_output(rng_model, hidden_states, cfg, mesh)
    actual_output, _, _ = self.get_moe_output(variables, hidden_states, cfg, mesh)
    assert_moe_close(actual_output, expected_output, cfg.dtype)

  @pytest.mark.tpu_only
  def test_ragged_dot(self):
    cfg = pyconfig.initialize(
        [None, get_test_config_path()],
        run_name="moe_block_ragged_dot_test",
        enable_checkpointing=False,
        model_name="qwen3-30b-a3b",
        num_experts=8,
        num_experts_per_tok=2,
        override_model_config=True,
        base_emb_dim=512,
        base_mlp_dim=256,
        base_moe_mlp_dim=256,
        dtype="bfloat16",
        megablox=False,
        sparse_matmul=True,
        per_device_batch_size=1,
        max_target_length=32,
        float32_gate_logits=True,
    )

    rng = jax.random.PRNGKey(1234)
    rng_model, rng_hidden_states = jax.random.split(rng)
    device_count = jax.device_count()
    hidden_states = jax.random.uniform(
        rng_hidden_states,
        (int(cfg.per_device_batch_size) * device_count, cfg.max_target_length, cfg.base_emb_dim),
        dtype=cfg.dtype,
    )

    devices_array = maxtext_utils.create_device_mesh(cfg)
    mesh = Mesh(devices_array, cfg.mesh_axes)
    variables, expected_output = self.get_expected_output(rng_model, hidden_states, cfg, mesh)
    actual_output, _, _ = self.get_moe_output(variables, hidden_states, cfg, mesh)
    assert_moe_close(actual_output, expected_output, cfg.dtype)

  @pytest.mark.gpu_only
  def test_te_grouped_gemm(self):
    """TransformerEngine grouped_dense matches dense MoE and ragged_dot.

    8-expert top-2 SwiGLU routing (no expert bias) rather than GPT-OSS. TE v1
    copies group_sizes D2H inside its FFI, so this requires one local device;
    shrink Qwen3-MoE dims so the case stays a unit test on GPU.
    """
    _skip_unless_te_single_local_device(self)

    def _build_cfg(use_te_grouped_gemm, run_name):
      return pyconfig.initialize(
          [None, get_test_config_path()],
          run_name=run_name,
          enable_checkpointing=False,
          model_name="qwen3-30b-a3b",
          num_experts=8,
          num_experts_per_tok=2,
          hardware="gpu",
          override_model_config=True,
          dtype="bfloat16",
          megablox=False,
          sparse_matmul=True,
          use_te_grouped_gemm=use_te_grouped_gemm,
          per_device_batch_size=2,
          max_target_length=64,
          base_emb_dim=256,
          base_mlp_dim=256,
          base_moe_mlp_dim=256,
          float32_gate_logits=True,
          skip_jax_distributed_system=True,
      )

    cfg_te = _build_cfg(True, "moe_block_te_grouped_gemm_test")
    cfg_ragged = _build_cfg(False, "moe_block_te_grouped_gemm_ragged_ref")

    rng = jax.random.PRNGKey(1234)
    rng_model, rng_hidden_states = jax.random.split(rng)
    device_count = jax.device_count()
    hidden_states = jax.random.uniform(
        rng_hidden_states,
        (int(cfg_te.per_device_batch_size) * device_count, cfg_te.max_target_length, cfg_te.base_emb_dim),
        dtype=cfg_te.dtype,
    )

    devices_array = maxtext_utils.create_device_mesh(cfg_te)
    mesh = Mesh(devices_array, cfg_te.mesh_axes)

    # Forward against the same dense per-expert loop used by test_ragged_dot / test_megablox.
    with nn_partitioning.axis_rules(cfg_te.logical_axis_rules):
      variables, expected_output = self.get_expected_output(rng_model, hidden_states, cfg_te, mesh)
      actual_output, _, _ = self.get_moe_output(variables, hidden_states, cfg_te, mesh)
    assert_moe_close(actual_output, expected_output, cfg_te.dtype)

    def make_model(cfg):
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

    def loss_and_grad(model, stacked_vars, x):
      def loss_fn(params, hidden):
        out, lb_loss, _ = model.apply({"params": params}, hidden)
        loss = jnp.mean(out.astype(jnp.float32) ** 2)
        if lb_loss is not None:
          loss = loss + lb_loss.astype(jnp.float32)
        return loss, out

      return jax.jit(jax.value_and_grad(loss_fn, argnums=(0, 1), has_aux=True))(stacked_vars["params"], x)

    model_ragged = make_model(cfg_ragged)
    model_te = make_model(cfg_te)
    with jax.set_mesh(mesh), nn_partitioning.axis_rules(cfg_te.logical_axis_rules):
      stacked = linen_wrappers.init_variables(model_ragged, {"params": rng_model, "dropout": rng_model})
      (_, out_ragged), (grads_ragged, dx_ragged) = loss_and_grad(model_ragged, stacked, hidden_states)
      (_, out_te), (grads_te, dx_te) = loss_and_grad(model_te, stacked, hidden_states)

    # Isolates the GEMM: same sparse MoE, TE vs jax.lax.ragged_dot. GPU bf16 is looser than
    # the TPU megablox vs dense threshold in test_gmm_grad_equivalence.
    diff_summary = compare_tree(
        {"output": out_ragged, "state_grad": dx_ragged, "var_grad": grads_ragged},
        {"output": out_te, "state_grad": dx_te, "var_grad": grads_te},
        relative_norm_diff_threshold=5e-2,
    )
    max_logging.log("\n" + diff_summary)

  @pytest.mark.tpu_only
  @pytest.mark.skip(reason="Correctness fails after adding EP. (b/540041424)")
  def test_moe_emb_chunking_gmm_v2(self):
    cfg = pyconfig.initialize(
        [None, get_test_config_path()],
        run_name="moe_block_chunking_gmm_v2_test",
        enable_checkpointing=False,
        model_name="qwen3-30b-a3b",
        num_experts=8,
        num_experts_per_tok=2,
        override_model_config=True,
        base_emb_dim=1024,
        base_mlp_dim=1024,
        base_moe_mlp_dim=1024,
        dtype="bfloat16",
        weight_dtype="bfloat16",
        megablox=False,
        sparse_matmul=True,
        use_tokamax_gmm=True,
        use_gmm_v2=True,
        ici_expert_parallelism=4,
        num_moe_emb_chunks=4,
        use_ring_of_experts=True,
        mlp_bias=True,
        per_device_batch_size=1,
        max_target_length=128,
        float32_gate_logits=True,
    )

    rng = jax.random.PRNGKey(1234)
    rng_model, rng_hidden_states = jax.random.split(rng)
    device_count = jax.device_count()
    hidden_states = jax.random.uniform(
        rng_hidden_states,
        (int(cfg.per_device_batch_size) * device_count, cfg.max_target_length, cfg.base_emb_dim),
        dtype=cfg.dtype,
    )

    devices_array = maxtext_utils.create_device_mesh(cfg)
    mesh = Mesh(devices_array, cfg.mesh_axes)
    with nn_partitioning.axis_rules(cfg.logical_axis_rules):
      variables, expected_output = self.get_expected_output(rng_model, hidden_states, cfg, mesh)
      actual_output, _, _ = self.get_moe_output(variables, hidden_states, cfg, mesh)
      assert_moe_close(actual_output, expected_output, cfg.dtype)

  @pytest.mark.tpu_only
  def test_megablox_expert_parallelism(self):
    cfg = pyconfig.initialize(
        [None, get_test_config_path()],
        run_name="moe_block_megablox_ep_test",
        enable_checkpointing=False,
        model_name="qwen3-30b-a3b",
        num_experts=8,
        num_experts_per_tok=2,
        override_model_config=True,
        base_emb_dim=512,
        base_mlp_dim=256,
        base_moe_mlp_dim=256,
        dtype="bfloat16",
        megablox=True,
        sparse_matmul=True,
        per_device_batch_size=4,  # TODO(b/450900273): sharding error if pdbs=1
        ici_expert_parallelism=4,
        max_target_length=32,
        float32_gate_logits=True,
    )

    rng = jax.random.PRNGKey(2345)
    rng_model, rng_hidden_states = jax.random.split(rng)
    device_count = jax.device_count()
    hidden_states = jax.random.uniform(
        rng_hidden_states,
        (int(cfg.per_device_batch_size) * device_count, cfg.max_target_length, cfg.base_emb_dim),
        dtype=cfg.dtype,
    )

    devices_array = maxtext_utils.create_device_mesh(cfg)
    mesh = Mesh(devices_array, cfg.mesh_axes)
    with nn_partitioning.axis_rules(cfg.logical_axis_rules):
      variables, expected_output = self.get_expected_output(rng_model, hidden_states, cfg, mesh)
      actual_output, _, _ = self.get_moe_output(variables, hidden_states, cfg, mesh)
      assert_moe_close(actual_output, expected_output, cfg.dtype)

  @pytest.mark.tpu_only
  def test_ring_of_expert_and_tensor_parallelism(self):
    cfg = pyconfig.initialize(
        [None, get_test_config_path()],
        run_name="moe_block_ring_ep_tp_test",
        enable_checkpointing=False,
        model_name="qwen3-30b-a3b",
        num_experts=8,
        num_experts_per_tok=2,
        override_model_config=True,
        base_emb_dim=512,
        base_mlp_dim=256,
        base_moe_mlp_dim=256,
        dtype="bfloat16",
        megablox=True,
        sparse_matmul=True,
        per_device_batch_size=4,  # TODO(b/450900273): sharding error if pdbs=1
        ici_expert_parallelism=2,
        use_ring_of_experts=True,
        ici_tensor_parallelism=2,
        max_target_length=32,
        float32_gate_logits=True,
    )

    rng = jax.random.PRNGKey(2345)
    rng_model, rng_hidden_states = jax.random.split(rng)
    device_count = jax.device_count()
    hidden_states = jax.random.uniform(
        rng_hidden_states,
        (int(cfg.per_device_batch_size) * device_count, cfg.max_target_length, cfg.base_emb_dim),
        dtype=cfg.dtype,
    )

    devices_array = maxtext_utils.create_device_mesh(cfg)
    mesh = Mesh(devices_array, cfg.mesh_axes)
    with nn_partitioning.axis_rules(cfg.logical_axis_rules):
      variables, expected_output = self.get_expected_output(rng_model, hidden_states, cfg, mesh)
      actual_output, _, _ = self.get_moe_output(variables, hidden_states, cfg, mesh)
      assert_moe_close(actual_output, expected_output, cfg.dtype)

  @pytest.mark.tpu_only
  def test_moe_fsdp_two_stage_parallelism_tpu_only(self):
    # Use an imperative skip inside the test method instead of a static decorator.
    # Calling jax.device_count() in @unittest.skipIf would force JAX initialization
    # during PyTest's collection phase, locking the TPU or conflicting with CUDA.
    if jax.device_count() != 4:
      self.skipTest("FSDP two stage parallelism test requires exactly 4 devices")

    cfg = pyconfig.initialize(
        [None, get_test_config_path()],
        run_name="moe_block_megablox_ep_test",
        enable_checkpointing=False,
        model_name="qwen3-30b-a3b",
        num_experts=8,
        num_experts_per_tok=2,
        override_model_config=True,
        base_emb_dim=512,
        base_mlp_dim=256,
        base_moe_mlp_dim=256,
        dtype="bfloat16",
        megablox=True,
        sparse_matmul=True,
        per_device_batch_size=4,  # TODO(b/450900273): sharding error if pdbs=1
        ici_fsdp_parallelism=2,
        ici_fsdp_transpose_parallelism=2,
        moe_fsdp_use_two_stage_all_gather=True,
        max_target_length=32,
        float32_gate_logits=True,
    )

    rng = jax.random.PRNGKey(2345)
    rng_model, rng_hidden_states = jax.random.split(rng)
    device_count = jax.device_count()
    hidden_states = jax.random.uniform(
        rng_hidden_states,
        (int(cfg.per_device_batch_size) * device_count, cfg.max_target_length, cfg.base_emb_dim),
        dtype=cfg.dtype,
    )

    devices_array = maxtext_utils.create_device_mesh(cfg)
    mesh = Mesh(devices_array, cfg.mesh_axes)
    with nn_partitioning.axis_rules(cfg.logical_axis_rules):
      variables, expected_output = self.get_expected_output(rng_model, hidden_states, cfg, mesh)
      actual_output, _, _ = self.get_moe_output(variables, hidden_states, cfg, mesh)
      assert_moe_close(actual_output, expected_output, cfg.dtype)

  @pytest.mark.tpu_only
  def test_megablox_context_parallelism(self):
    cfg = pyconfig.initialize(
        [None, get_test_config_path()],
        run_name="moe_block_megablox_cp_test",
        enable_checkpointing=False,
        model_name="qwen3-30b-a3b",
        num_experts=8,
        num_experts_per_tok=2,
        override_model_config=True,
        base_emb_dim=512,
        base_mlp_dim=256,
        base_moe_mlp_dim=256,
        dtype="bfloat16",
        megablox=True,
        sparse_matmul=True,
        per_device_batch_size=1,
        ici_context_parallelism=4,
        max_target_length=32,
        float32_gate_logits=True,
    )

    rng = jax.random.PRNGKey(2345)
    rng_model, rng_hidden_states = jax.random.split(rng)
    device_count = jax.device_count()
    hidden_states = jax.random.uniform(
        rng_hidden_states,
        (int(cfg.per_device_batch_size) * device_count, cfg.max_target_length, cfg.base_emb_dim),
        dtype=cfg.dtype,
    )

    devices_array = maxtext_utils.create_device_mesh(cfg)
    mesh = Mesh(devices_array, cfg.mesh_axes)
    with nn_partitioning.axis_rules(cfg.logical_axis_rules):
      variables, expected_output = self.get_expected_output(rng_model, hidden_states, cfg, mesh)
      actual_output, _, _ = self.get_moe_output(variables, hidden_states, cfg, mesh)
      assert_moe_close(actual_output, expected_output, cfg.dtype)

  @pytest.mark.tpu_only
  def test_megablox_expert_context_parallelism(self):
    cfg = pyconfig.initialize(
        [None, get_test_config_path()],
        run_name="moe_block_megablox_ep_cp_test",
        enable_checkpointing=False,
        model_name="qwen3-30b-a3b",
        num_experts=8,
        num_experts_per_tok=2,
        override_model_config=True,
        base_emb_dim=512,
        base_mlp_dim=256,
        base_moe_mlp_dim=256,
        dtype="bfloat16",
        megablox=True,
        sparse_matmul=True,
        per_device_batch_size=4,
        ici_context_parallelism=2,
        ici_expert_parallelism=2,
        packing=False,
        max_target_length=32,
        float32_gate_logits=True,
    )

    rng = jax.random.PRNGKey(2345)
    rng_model, rng_hidden_states = jax.random.split(rng)
    device_count = jax.device_count()
    hidden_states = jax.random.uniform(
        rng_hidden_states,
        (int(cfg.per_device_batch_size) * device_count, cfg.max_target_length, cfg.base_emb_dim),
        dtype=cfg.dtype,
    )

    devices_array = maxtext_utils.create_device_mesh(cfg)
    mesh = Mesh(devices_array, cfg.mesh_axes)
    with nn_partitioning.axis_rules(cfg.logical_axis_rules):
      variables, expected_output = self.get_expected_output(rng_model, hidden_states, cfg, mesh)
      actual_output, _, _ = self.get_moe_output(variables, hidden_states, cfg, mesh)
      assert_moe_close(actual_output, expected_output, cfg.dtype)

  @pytest.mark.tpu_only
  def test_megablox_expert_tensor_parallelism(self):
    cfg = pyconfig.initialize(
        [None, get_test_config_path()],
        run_name="moe_block_megablox_ep_tp_test",
        enable_checkpointing=False,
        model_name="qwen3-30b-a3b",
        num_experts=8,
        num_experts_per_tok=2,
        override_model_config=True,
        base_emb_dim=512,
        base_mlp_dim=256,
        base_moe_mlp_dim=256,
        dtype="bfloat16",
        megablox=True,
        sparse_matmul=True,
        per_device_batch_size=4,
        ici_tensor_parallelism=2,
        ici_expert_parallelism=2,
        max_target_length=32,
        float32_gate_logits=True,
    )

    rng = jax.random.PRNGKey(2345)
    rng_model, rng_hidden_states = jax.random.split(rng)
    device_count = jax.device_count()
    hidden_states = jax.random.uniform(
        rng_hidden_states,
        (int(cfg.per_device_batch_size) * device_count, cfg.max_target_length, cfg.base_emb_dim),
        dtype=cfg.dtype,
    )

    devices_array = maxtext_utils.create_device_mesh(cfg)
    mesh = Mesh(devices_array, cfg.mesh_axes)
    with nn_partitioning.axis_rules(cfg.logical_axis_rules):
      variables, expected_output = self.get_expected_output(rng_model, hidden_states, cfg, mesh)
      actual_output, _, _ = self.get_moe_output(variables, hidden_states, cfg, mesh)
      assert_moe_close(actual_output, expected_output, cfg.dtype)

  @pytest.mark.tpu_only
  def test_tp_as_ep_matches_dense_reference(self):
    """tp-as-ep (tensor axis as expert parallelism) gives the same output as the dense reference."""
    cfg = pyconfig.initialize(
        [None, get_test_config_path()],
        run_name="moe_block_tp_as_ep_test",
        enable_checkpointing=False,
        model_name="qwen3-30b-a3b",
        num_experts=8,
        num_experts_per_tok=2,
        override_model_config=True,
        base_emb_dim=512,
        base_mlp_dim=256,
        base_moe_mlp_dim=256,
        dtype="bfloat16",
        sparse_matmul=True,
        per_device_batch_size=4,
        ici_tensor_parallelism=2,
        ici_expert_parallelism=2,
        custom_mesh_and_rule="tp-as-ep",
        max_target_length=128,
        float32_gate_logits=True,
    )

    rng = jax.random.PRNGKey(2345)
    rng_model, rng_hidden_states = jax.random.split(rng)
    device_count = jax.device_count()
    hidden_states = jax.random.uniform(
        rng_hidden_states,
        (int(cfg.per_device_batch_size) * device_count, cfg.max_target_length, cfg.base_emb_dim),
        dtype=cfg.dtype,
    )

    devices_array = maxtext_utils.create_device_mesh(cfg)
    mesh = Mesh(devices_array, cfg.mesh_axes)
    with nn_partitioning.axis_rules(cfg.logical_axis_rules):
      variables, expected_output = self.get_expected_output(rng_model, hidden_states, cfg, mesh)
      actual_output, _, _ = self.get_moe_output(variables, hidden_states, cfg, mesh)
      assert_moe_close(actual_output, expected_output, cfg.dtype)


class RoutedMoeSparseCoreRaggedSortTest(parameterized.TestCase):
  """RoutedMoE SparseCore ragged sort, topk-before-EP-all-gather, and routing-map remat tests."""

  @classmethod
  def tearDownClass(cls):
    if hasattr(cls, "_ragged_sort_ref_cache"):
      delattr(cls, "_ragged_sort_ref_cache")
    super().tearDownClass()

  def _run_ragged_sort_loss_and_grad(
      self,
      use_ring_of_experts: bool,
      ragged_buffer_factor: float = -1.0,
      ragged_gather_fallback: bool = False,
      ragged_gather_reduce_fallback: bool = False,
      ragged_sort_use_single_sparsecore: bool = False,
  ):
    """Loss and gradient correctness for the use_ragged_sort flag.

    Compares an EP run with use_ragged_sort=True against the same
    configuration with use_ragged_sort=False, sharing the same model variables
    and inputs. Both the scalar loss and the full pytree of parameter
    gradients must match within bf16 tolerance.
    """

    def _build_cfg(use_ragged_sort: bool):
      # Disable the buffer factor (-1.0) for the non-ragged sort baseline
      effective_buffer_factor = ragged_buffer_factor if use_ragged_sort else -1.0
      return pyconfig.initialize(
          [None, get_test_config_path()],
          run_name=(f"moe_block_use_ragged_sort_{use_ragged_sort}" f"_ring_{use_ring_of_experts}_test"),
          enable_checkpointing=False,
          model_name="qwen3-30b-a3b",
          num_experts=8,
          num_experts_per_tok=2,
          override_model_config=True,
          # emb dim must be >= 2048 (multiple of 1024) for ragged_gather_reduce_v2 on TPU v6e SparseCore.
          base_emb_dim=2048,
          base_mlp_dim=256,
          base_moe_mlp_dim=256,
          dtype="bfloat16",
          megablox=True,
          sparse_matmul=True,
          per_device_batch_size=2,  # Avoids a sharding error at per_device_batch_size=1.
          ici_expert_parallelism=2,
          use_ring_of_experts=use_ring_of_experts,
          max_target_length=32,
          float32_gate_logits=True,
          use_ragged_sort=use_ragged_sort,
          ragged_buffer_factor=effective_buffer_factor,
          ragged_gather_fallback=ragged_gather_fallback,
          ragged_gather_reduce_fallback=ragged_gather_reduce_fallback,
          ragged_sort_use_single_sparsecore=ragged_sort_use_single_sparsecore,
      )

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

    def _loss_and_grad(model, variables, hidden_states):
      def loss_fn(params, x):
        out, lb_loss, _ = model.apply({"params": params}, x)
        loss = jnp.mean(out.astype(jnp.float32) ** 2)
        if lb_loss is not None:
          loss = loss + lb_loss.astype(jnp.float32)
        return loss

      return jax.jit(jax.value_and_grad(loss_fn, argnums=(0, 1)))(variables["params"], hidden_states)

    rng = jax.random.PRNGKey(2345)
    rng_model, rng_hidden_states = jax.random.split(rng)
    device_count = jax.device_count()

    # Reference run: use_ragged_sort=False (cached across tests sharing the same use_ring_of_experts).
    cfg_ref = _build_cfg(use_ragged_sort=False)
    ref_cache = getattr(self.__class__, "_ragged_sort_ref_cache", {})
    cache_key = (device_count, use_ring_of_experts, cfg_ref.base_emb_dim, cfg_ref.max_target_length)
    if cache_key not in ref_cache:
      hidden_states = jax.random.uniform(
          rng_hidden_states,
          (int(cfg_ref.per_device_batch_size) * device_count, cfg_ref.max_target_length, cfg_ref.base_emb_dim),
          dtype=cfg_ref.dtype,
      )
      devices_array_ref = maxtext_utils.create_device_mesh(cfg_ref)
      mesh_ref = Mesh(devices_array_ref, cfg_ref.mesh_axes)
      model_ref = _build_model(cfg_ref, mesh_ref)
      with jax.set_mesh(mesh_ref), nn_partitioning.axis_rules(cfg_ref.logical_axis_rules):
        variables = jax.jit(
            lambda: linen_wrappers.init_variables(model_ref, {"params": rng_model, "dropout": rng_model})
        )()
        loss_ref, (grads_ref, x_grad_ref) = _loss_and_grad(model_ref, variables, hidden_states)
      ref_cache[cache_key] = (variables, hidden_states, *jax.device_get((loss_ref, grads_ref, x_grad_ref)))
      setattr(self.__class__, "_ragged_sort_ref_cache", ref_cache)
    variables, hidden_states, loss_ref, grads_ref, x_grad_ref = ref_cache[cache_key]

    # Target run: use_ragged_sort=True, sharing variables with the reference.
    cfg_rs = _build_cfg(use_ragged_sort=True)
    devices_array_rs = maxtext_utils.create_device_mesh(cfg_rs)
    mesh_rs = Mesh(devices_array_rs, cfg_rs.mesh_axes)
    model_rs = _build_model(cfg_rs, mesh_rs)
    with jax.set_mesh(mesh_rs), nn_partitioning.axis_rules(cfg_rs.logical_axis_rules):
      loss_rs, (grads_rs, x_grad_rs) = _loss_and_grad(model_rs, variables, hidden_states)

    # Loss correctness.
    self.assertTrue(
        jnp.allclose(loss_rs, loss_ref, rtol=1e-2, atol=1e-2),
        msg=f"Loss mismatch: ragged={loss_rs} ref={loss_ref}",
    )

    # Hidden-state gradient correctness. This is the cotangent that flows
    # through `ring_ragged_sort`'s custom_vjp backward (the kernel under
    # test). Without checking this, DCE removes the bwd entirely.
    self.assertEqual(x_grad_ref.shape, x_grad_rs.shape, "Hidden-state grad shape mismatch")
    x_atol = 8e-2 * jnp.max(jnp.abs(x_grad_ref.astype(jnp.float32)))
    self.assertTrue(
        jnp.allclose(x_grad_rs.astype(jnp.float32), x_grad_ref.astype(jnp.float32), rtol=1e-2, atol=x_atol),
        msg=(
            "Hidden-state gradient mismatch: max abs diff="
            f"{jnp.max(jnp.abs(x_grad_rs.astype(jnp.float32) - x_grad_ref.astype(jnp.float32)))}"
        ),
    )

    # Gradient correctness across the full pytree.
    leaves_ref, treedef_ref = jax.tree_util.tree_flatten(grads_ref)
    leaves_rs, treedef_rs = jax.tree_util.tree_flatten(grads_rs)
    self.assertEqual(treedef_ref, treedef_rs, "Gradient pytree structures differ")
    for i, (g_ref, g_rs) in enumerate(zip(leaves_ref, leaves_rs)):
      self.assertEqual(g_ref.shape, g_rs.shape, f"Grad shape mismatch at leaf {i}")
      # Scaled to the leaf: a fixed atol passes a leaf whose whole gradient is below it.
      atol = 8e-2 * jnp.max(jnp.abs(g_ref.astype(jnp.float32)))
      self.assertTrue(
          jnp.allclose(g_rs.astype(jnp.float32), g_ref.astype(jnp.float32), rtol=1e-2, atol=atol),
          msg=(
              f"Gradient mismatch at leaf {i} (shape={g_ref.shape}): "
              f"max abs diff={jnp.max(jnp.abs(g_rs.astype(jnp.float32) - g_ref.astype(jnp.float32)))}, {atol=}"
          ),
      )

  def _run_topk_before_ep_all_gather_loss_and_grad(self, **overrides):
    """moe_topk_before_ep_all_gather=True matches the gathered-logits top-k in loss and gradients."""
    if jax.device_count() < 2:
      self.skipTest("Needs at least 2 devices for ici_expert_parallelism=2.")

    def _build_cfg(topk_before: bool):
      kwargs = {
          "enable_checkpointing": False,
          "model_name": "qwen3-30b-a3b",
          "num_experts": 8,
          "num_experts_per_tok": 2,
          "override_model_config": True,
          "base_emb_dim": 512,
          "base_mlp_dim": 256,
          "base_moe_mlp_dim": 256,
          "dtype": "bfloat16",
          "weight_dtype": "float32",
          "megablox": False,
          "sparse_matmul": True,
          "per_device_batch_size": 2,
          "ici_expert_parallelism": 2,
          "use_ring_of_experts": True,
          "max_target_length": 32,
          "float32_gate_logits": True,
          "load_balance_loss_weight": 0.01,
          "use_ragged_sort": True,
          # CPU ragged_dot needs the truncated (local-expert) group sizes, so no dropless default here.
          "ragged_buffer_factor": 1.5,
          "ragged_gather_fallback": True,
          "ragged_gather_reduce_fallback": True,
          "moe_topk_before_ep_all_gather": topk_before,
      }
      kwargs.update(overrides)
      return pyconfig.initialize(
          [None, get_test_config_path()], run_name=f"moe_topk_before_ep_ag_{topk_before}", **kwargs
      )

    def _loss_and_grad(cfg, variables, hidden_states):
      mesh = Mesh(maxtext_utils.create_device_mesh(cfg), cfg.mesh_axes)
      model = linen_wrappers.to_linen(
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

      def loss_fn(params, x):
        out, lb_loss, _ = model.apply({"params": params}, x)
        return jnp.mean(out.astype(jnp.float32) ** 2) + lb_loss.astype(jnp.float32), lb_loss

      with jax.set_mesh(mesh), nn_partitioning.axis_rules(cfg.logical_axis_rules):
        if variables is None:
          variables = jax.jit(
              lambda: linen_wrappers.init_variables(
                  model, {"params": jax.random.PRNGKey(0), "dropout": jax.random.PRNGKey(0)}
              )
          )()
        (loss, lb_loss), grads = jax.jit(jax.value_and_grad(loss_fn, argnums=(0, 1), has_aux=True))(
            variables["params"], hidden_states
        )
      return variables, loss, lb_loss, grads

    cfg_ref = _build_cfg(topk_before=False)
    hidden_states = jax.random.uniform(
        jax.random.PRNGKey(2345),
        (int(cfg_ref.per_device_batch_size) * jax.device_count(), cfg_ref.max_target_length, cfg_ref.base_emb_dim),
        dtype=cfg_ref.dtype,
    )
    variables, loss_ref, lb_ref, grads_ref = _loss_and_grad(cfg_ref, None, hidden_states)
    _, loss_new, lb_new, grads_new = _loss_and_grad(_build_cfg(topk_before=True), variables, hidden_states)

    # Same routing; only the bf16 accumulation order of the per-sequence probability mean differs.
    np.testing.assert_allclose(lb_new, lb_ref, rtol=1e-3)
    np.testing.assert_allclose(loss_new, loss_ref, rtol=1e-3)
    leaves_ref, treedef_ref = jax.tree_util.tree_flatten(grads_ref)
    leaves_new, treedef_new = jax.tree_util.tree_flatten(grads_new)
    self.assertEqual(treedef_ref, treedef_new)
    for g_ref, g_new in zip(leaves_ref, leaves_new):
      g_ref, g_new = np.asarray(g_ref, np.float32), np.asarray(g_new, np.float32)
      np.testing.assert_allclose(g_new, g_ref, rtol=1e-2, atol=1e-2 * float(np.max(np.abs(g_ref))))

  def test_topk_before_ep_all_gather_loss_and_grad(self):
    self._run_topk_before_ep_all_gather_loss_and_grad()

  def test_topk_before_ep_all_gather_loss_and_grad_token_chunks(self):
    self._run_topk_before_ep_all_gather_loss_and_grad(num_moe_token_chunks=2)

  def test_topk_before_ep_all_gather_loss_and_grad_dropping_buffer(self):
    # Drops tokens, so the dropped set must match too.
    self._run_topk_before_ep_all_gather_loss_and_grad(ragged_buffer_factor=0.5)

  @pytest.mark.tpu_only
  def test_topk_before_ep_all_gather_loss_and_grad_sparse_core(self):
    self._run_topk_before_ep_all_gather_loss_and_grad(
        base_emb_dim=1024 if jax.devices()[0].device_kind == "TPU7x" else 2048,
        dtype="bfloat16",
        weight_dtype="bfloat16",
        megablox=True,
        ragged_buffer_factor=-1.0,
        ragged_gather_fallback=False,
        ragged_gather_reduce_fallback=False,
    )

  def _moe_routing_maps_cfg(self, moe_routing_maps: str, **overrides):
    """Tiny ring-of-experts ragged-sort MoE config (EP2) for the moe_routing_maps test."""
    kwargs = {
        "enable_checkpointing": False,
        "model_name": "qwen3-30b-a3b",
        "num_experts": 8,
        "num_experts_per_tok": 2,
        "override_model_config": True,
        "base_emb_dim": 512,
        "base_mlp_dim": 256,
        "base_moe_mlp_dim": 256,
        "dtype": "bfloat16",
        "weight_dtype": "float32",
        "megablox": False,
        "sparse_matmul": True,
        "per_device_batch_size": 2,
        "ici_expert_parallelism": 2,
        "use_ring_of_experts": True,
        "max_target_length": 32,
        "float32_gate_logits": True,
        "load_balance_loss_weight": 0.01,
        "use_ragged_sort": True,
        "ragged_buffer_factor": 1.5,
        "ragged_gather_fallback": True,
        "ragged_gather_reduce_fallback": True,
        "moe_routing_maps": moe_routing_maps,
        **overrides,
    }
    if kwargs.get("moe_tc_ragged_weights_on_activation"):
      kwargs["moe_tc_routing_checkpoint"] = moe_routing_maps
    return pyconfig.initialize([None, get_test_config_path()], run_name=f"moe_routing_maps_{moe_routing_maps}", **kwargs)

  def _run_moe_routing_maps_remat_loss_and_grad(self, overrides):
    """moe_routing_maps=moe_tc_routing_checkpoint=device under a remat saving only those names: bit-identical results."""
    if jax.device_count() < 2:
      self.skipTest("Needs at least 2 devices for ici_expert_parallelism=2.")

    def _loss_and_grad(cfg, variables, hidden_states):
      mesh = Mesh(maxtext_utils.create_device_mesh(cfg), cfg.mesh_axes)
      model = linen_wrappers.to_linen(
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

      # Same remat as the custom policy with only moe_routing_maps=moe_tc_routing_checkpoint=device.
      @functools.partial(
          jax.checkpoint,
          policy=jax.checkpoint_policies.save_only_these_names("moe_routing_maps", "moe_tc_routing_checkpoint"),
      )
      def apply(params, x):
        return model.apply({"params": params}, x)

      def loss_fn(params, x):
        out, lb_loss, _ = apply(params, x)
        return jnp.mean(out.astype(jnp.float32) ** 2) + lb_loss.astype(jnp.float32), lb_loss

      with jax.set_mesh(mesh), nn_partitioning.axis_rules(cfg.logical_axis_rules):
        if variables is None:
          variables = jax.jit(
              lambda: linen_wrappers.init_variables(
                  model, {"params": jax.random.PRNGKey(0), "dropout": jax.random.PRNGKey(0)}
              )
          )()
        step = jax.jit(jax.value_and_grad(loss_fn, argnums=(0, 1), has_aux=True))
        (loss, lb_loss), grads = step(variables["params"], hidden_states)
      return variables, loss, lb_loss, grads

    cfg_ref = self._moe_routing_maps_cfg("remat", **overrides)
    hidden_states = jax.random.uniform(
        jax.random.PRNGKey(2345),
        (int(cfg_ref.per_device_batch_size) * jax.device_count(), cfg_ref.max_target_length, cfg_ref.base_emb_dim),
        dtype=cfg_ref.dtype,
    )
    variables, loss_ref, lb_ref, grads_ref = _loss_and_grad(cfg_ref, None, hidden_states)
    _, loss_new, lb_new, grads_new = _loss_and_grad(
        self._moe_routing_maps_cfg("device", **overrides), variables, hidden_states
    )

    # Saved values equal the recomputed ones, so every value is bit-identical.
    np.testing.assert_array_equal(loss_new, loss_ref)
    np.testing.assert_array_equal(lb_new, lb_ref)
    leaves_ref, treedef_ref = jax.tree_util.tree_flatten(grads_ref)
    leaves_new, treedef_new = jax.tree_util.tree_flatten(grads_new)
    self.assertEqual(treedef_ref, treedef_new)
    for g_ref, g_new in zip(leaves_ref, leaves_new):
      np.testing.assert_array_equal(np.asarray(g_new), np.asarray(g_ref))

  def test_moe_routing_maps_remat_loss_and_grad_sparsecore_ragged_sort(self):
    """Pure-JAX ragged-sort fallback path runs on CPU without TPU hardware."""
    self._run_moe_routing_maps_remat_loss_and_grad({})

  @pytest.mark.tpu_only
  def test_moe_routing_maps_remat_loss_and_grad_tc_ragged_sort_window_weights_on_activation(self):
    """Window routing + weights on activation saves group sizes and weights on TPU TC ragged sort."""
    self._run_moe_routing_maps_remat_loss_and_grad(
        {"moe_tc_ragged_sort": True, "moe_tc_window_routing": True, "moe_tc_ragged_weights_on_activation": True}
    )

  @pytest.mark.tpu_only
  def test_ragged_sort_loss_and_grad_ring_of_experts(self):
    self._run_ragged_sort_loss_and_grad(use_ring_of_experts=True)

  @pytest.mark.tpu_only
  def test_ragged_sort_loss_and_grad_ring_of_experts_ragged_buffer(self):
    self._run_ragged_sort_loss_and_grad(use_ring_of_experts=True, ragged_buffer_factor=1.5)

  @pytest.mark.tpu_only
  def test_ragged_sort_loss_and_grad_ring_of_experts_fallback(self):
    self._run_ragged_sort_loss_and_grad(
        use_ring_of_experts=True, ragged_gather_fallback=True, ragged_gather_reduce_fallback=True
    )

  @pytest.mark.tpu_only
  def test_ragged_sort_loss_and_grad_no_ring_of_experts(self):
    self._run_ragged_sort_loss_and_grad(use_ring_of_experts=False)

  @pytest.mark.tpu_only
  def test_ragged_sort_loss_and_grad_no_ring_of_experts_ragged_buffer(self):
    self._run_ragged_sort_loss_and_grad(use_ring_of_experts=False, ragged_buffer_factor=1.5)

  @pytest.mark.tpu_only
  def test_ragged_sort_single_sparsecore_ring_of_experts(self):
    self._run_ragged_sort_loss_and_grad(use_ring_of_experts=True, ragged_sort_use_single_sparsecore=True)

  @pytest.mark.tpu_only
  def test_ragged_sort_single_sparsecore_no_ring_of_experts(self):
    self._run_ragged_sort_loss_and_grad(use_ring_of_experts=False, ragged_sort_use_single_sparsecore=True)


class RoutedMoeTcRaggedSortTest(parameterized.TestCase):
  """RoutedMoE TensorCore ragged sort, 3D GMM/dispatch, and FP8 backward fusion tests."""

  _COMBINE = ("expert", 128)
  # TC-vs-TC 3D tests do not call SparseCore (which requires emb_dim >= 2048 on v6e), so emb 1024 (8 x 128)
  # with default 1024-wide embed tiles keeps gmm_fuser and direct 3D blocks active (512 tiles fall back to
  # 2D upstream / relayout windows because direct 3D requires tile == emb_dim or tile % 1024 == 0).
  _TC_3D_SMALL_SHAPES = {"base_emb_dim": 1024, "per_device_batch_size": 1}

  @classmethod
  def tearDownClass(cls):
    if hasattr(cls, "_tc_ragged_sort_ref_cache"):
      delattr(cls, "_tc_ragged_sort_ref_cache")
    super().tearDownClass()

  def _run_tc_ragged_sort_loss_and_grad(
      self,
      ragged_buffer_factor: float = 1.5,
      ref_overrides: dict | None = None,
      common_overrides: dict | None = None,
      randomize_biases: bool = False,
      check_jaxprs=None,
      quantization_rule: list | None = None,
      exact: bool = False,
      cache_target: bool = False,
      **tc_overrides,
  ):
    """Loss and gradient correctness for the moe_tc_ragged_sort flag and its options.

    Compares a ring-of-experts EP run with the TensorCore ragged sort (moe_tc_ragged_sort=True plus
    `tc_overrides`) against a reference run, sharing model variables and inputs. By default the reference is the
    SparseCore ragged sort with the same ragged buffer; `ref_overrides` changes it (e.g. to the TC sort without
    the option under test). `common_overrides` apply to both runs. All variants truncate each shard's slots to
    the same buffer, so loss, hidden-state gradient and parameter gradients must match within bf16 tolerance.
    `randomize_biases` replaces the zero-initialized biases with random values (for mlp_bias=True).
    `check_jaxprs(ref_jaxpr, tc_jaxpr)`, if given, is called with the printed loss-and-grad jaxprs of both runs
    (e.g. to check that a layout option actually changed the collectives).
    `quantization_rule`, if given, qwix-quantizes both models with these rules. `exact` requires loss and all
    gradients to be bit-identical instead of within bf16 tolerance. `cache_target` stores the validated target
    result in the class reference cache when a subsequent test uses it as its reference.
    """

    def _effective_kwargs(moe_tc_ragged_sort: bool):
      """Returns the merged pyconfig kwargs for either the reference or target run."""
      kwargs = {
          "enable_checkpointing": False,
          "model_name": "qwen3-30b-a3b",
          "num_experts": 8,
          "num_experts_per_tok": 2,
          "override_model_config": True,
          "base_emb_dim": 2048,
          "base_mlp_dim": 256,
          "base_moe_mlp_dim": 256,
          "dtype": "bfloat16",
          "megablox": True,
          "sparse_matmul": True,
          "per_device_batch_size": 1,
          "ici_expert_parallelism": 2,
          "use_ring_of_experts": True,
          "max_target_length": 32,
          "float32_gate_logits": True,
          "use_ragged_sort": True,
          "ragged_buffer_factor": ragged_buffer_factor,
          "moe_tc_ragged_sort": moe_tc_ragged_sort,
          **(common_overrides or {}),
      }
      kwargs.update(tc_overrides if moe_tc_ragged_sort else (ref_overrides or {}))
      return kwargs

    def _build_cfg(moe_tc_ragged_sort: bool):
      return pyconfig.initialize(
          [None, get_test_config_path()],
          run_name=f"moe_block_tc_ragged_sort_{moe_tc_ragged_sort}_test",
          **_effective_kwargs(moe_tc_ragged_sort),
      )

    def _build_model(cfg, mesh):
      if not quantization_rule:
        # Same RoutedMoE as QuantizedMoeTest; with quantization=fp8_full it also applies the Qwix FP8 gmm rule.
        return QuantizedMoeTest._build_and_quantize_moe_model(cfg, mesh)  # pylint: disable=protected-access
      model = linen_wrappers.to_linen(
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
      return qwix.quantize_model(model, qwix.QtProvider(quantization_rule))

    def _loss_and_grad_fn(model):
      def loss_fn(params, x):
        out, lb_loss, _ = model.apply({"params": params}, x)
        loss = jnp.mean(out.astype(jnp.float32) ** 2)
        if lb_loss is not None:
          loss = loss + lb_loss.astype(jnp.float32)
        return loss

      return jax.value_and_grad(loss_fn, argnums=(0, 1))

    def _loss_and_grad(model, variables, hidden_states, capture_jaxpr=False):
      jitted = jax.jit(_loss_and_grad_fn(model))
      if not capture_jaxpr:
        return jitted(variables["params"], hidden_states), None
      traced = jitted.trace(variables["params"], hidden_states)
      jaxpr_str = str(traced.jaxpr)
      return traced.lower().compile()(variables["params"], hidden_states), jaxpr_str

    def _jaxpr(model, variables, hidden_states):
      return str(jax.jit(_loss_and_grad_fn(model)).trace(variables["params"], hidden_states).jaxpr)

    rng_model, rng_hidden_states = jax.random.split(jax.random.PRNGKey(2345))

    def _make_cache_key(eff_kwargs):
      return (
          jax.device_count(),
          randomize_biases,
          repr(quantization_rule) if quantization_rule else None,
          tuple(sorted(eff_kwargs.items())),
      )

    # Reference run: keyed by full effective config so a prior test's target (e.g. 3d_gmm default)
    # can directly serve as a later test's reference (e.g. 3d_dispatch default) without recompiling.
    ref_kwargs = _effective_kwargs(moe_tc_ragged_sort=False)
    tc_kwargs = _effective_kwargs(moe_tc_ragged_sort=True)
    cfg_ref = _build_cfg(moe_tc_ragged_sort=False)
    ref_cache = getattr(self.__class__, "_tc_ragged_sort_ref_cache", {})
    cache_key = _make_cache_key(ref_kwargs)
    if cache_key not in ref_cache:
      hidden_states = jax.random.uniform(
          rng_hidden_states,
          (int(cfg_ref.per_device_batch_size) * jax.device_count(), cfg_ref.max_target_length, cfg_ref.base_emb_dim),
          dtype=cfg_ref.dtype,
      )
      mesh_ref = Mesh(maxtext_utils.create_device_mesh(cfg_ref), cfg_ref.mesh_axes)
      model_ref = _build_model(cfg_ref, mesh_ref)
      with jax.set_mesh(mesh_ref), nn_partitioning.axis_rules(cfg_ref.logical_axis_rules):
        variables = jax.jit(
            lambda: linen_wrappers.init_variables(model_ref, {"params": rng_model, "dropout": rng_model})
        )()
        if randomize_biases:
          # Biases are zero-initialized; make them nonzero so the mlp_bias path is actually checked.
          path_leaves, treedef = jax.tree_util.tree_flatten_with_path(variables)
          keys = jax.random.split(jax.random.PRNGKey(7), len(path_leaves))
          variables = jax.tree_util.tree_unflatten(
              treedef,
              [
                  (0.1 * jax.random.normal(k, x.shape, jnp.float32)).astype(x.dtype)
                  if "bias" in jax.tree_util.keystr(path)
                  else x
                  for k, (path, x) in zip(keys, path_leaves)
              ],
          )
        (loss_ref, (grads_ref, x_grad_ref)), jaxpr_ref = _loss_and_grad(
            model_ref, variables, hidden_states, capture_jaxpr=bool(check_jaxprs)
        )
      ref_cache[cache_key] = (variables, hidden_states, *jax.device_get((loss_ref, grads_ref, x_grad_ref)), jaxpr_ref)
      setattr(self.__class__, "_tc_ragged_sort_ref_cache", ref_cache)
    variables, hidden_states, loss_ref, grads_ref, x_grad_ref, jaxpr_ref = ref_cache[cache_key]
    if check_jaxprs and jaxpr_ref is None:
      mesh_ref = Mesh(maxtext_utils.create_device_mesh(cfg_ref), cfg_ref.mesh_axes)
      model_ref = _build_model(cfg_ref, mesh_ref)
      with jax.set_mesh(mesh_ref), nn_partitioning.axis_rules(cfg_ref.logical_axis_rules):
        jaxpr_ref = _jaxpr(model_ref, variables, hidden_states)
      ref_cache[cache_key] = (variables, hidden_states, loss_ref, grads_ref, x_grad_ref, jaxpr_ref)

    # Target run: TensorCore ragged sort, sharing variables with the reference.
    cfg_tc = _build_cfg(moe_tc_ragged_sort=True)
    mesh_tc = Mesh(maxtext_utils.create_device_mesh(cfg_tc), cfg_tc.mesh_axes)
    model_tc = _build_model(cfg_tc, mesh_tc)
    with jax.set_mesh(mesh_tc), nn_partitioning.axis_rules(cfg_tc.logical_axis_rules):
      (loss_tc, (grads_tc, x_grad_tc)), jaxpr_tc = _loss_and_grad(
          model_tc, variables, hidden_states, capture_jaxpr=bool(check_jaxprs)
      )
      if check_jaxprs:
        check_jaxprs(jaxpr_ref, jaxpr_tc)

    # An all-zero gradient (e.g. an fp8 bwd quantization that flushed the cotangent) would pass trivially.
    self.assertGreater(
        float(jnp.max(jnp.abs(x_grad_ref.astype(jnp.float32)))), 0.0, "Reference hidden-state gradient is all zero"
    )
    if exact:
      np.testing.assert_array_equal(np.asarray(loss_tc), np.asarray(loss_ref), err_msg="Loss mismatch")
      np.testing.assert_array_equal(
          np.asarray(x_grad_tc.astype(jnp.float32)),
          np.asarray(x_grad_ref.astype(jnp.float32)),
          err_msg="Hidden-state gradient mismatch",
      )
      leaves_ref, treedef_ref = jax.tree_util.tree_flatten_with_path(grads_ref)
      leaves_tc, treedef_tc = jax.tree_util.tree_flatten_with_path(grads_tc)
      self.assertEqual(treedef_ref, treedef_tc, "Gradient pytree structures differ")
      for (path, g_ref), (_, g_tc) in zip(leaves_ref, leaves_tc):
        np.testing.assert_array_equal(
            np.asarray(g_tc.astype(jnp.float32)),
            np.asarray(g_ref.astype(jnp.float32)),
            err_msg=f"Gradient mismatch at {jax.tree_util.keystr(path)}",
        )
    else:
      self.assertTrue(
          jnp.allclose(loss_tc, loss_ref, rtol=1e-2, atol=1e-2),
          msg=f"Loss mismatch: tc={loss_tc} sc={loss_ref}",
      )

      # The hidden-state cotangent flows through the TC sort's custom_vjp backward (the TC gather-reduce).
      self.assertEqual(x_grad_ref.shape, x_grad_tc.shape, "Hidden-state grad shape mismatch")
      x_ref32 = x_grad_ref.astype(jnp.float32)
      x_tc32 = x_grad_tc.astype(jnp.float32)
      x_atol = 8e-2 * jnp.max(jnp.abs(x_ref32))
      self.assertTrue(
          jnp.allclose(x_tc32, x_ref32, rtol=1e-2, atol=x_atol),
          msg=f"Hidden-state gradient mismatch: max abs diff={jnp.max(jnp.abs(x_tc32 - x_ref32))}",
      )

      leaves_ref, treedef_ref = jax.tree_util.tree_flatten(grads_ref)
      leaves_tc, treedef_tc = jax.tree_util.tree_flatten(grads_tc)
      self.assertEqual(treedef_ref, treedef_tc, "Gradient pytree structures differ")
      for i, (g_ref, g_tc) in enumerate(zip(leaves_ref, leaves_tc)):
        self.assertEqual(g_ref.shape, g_tc.shape, f"Grad shape mismatch at leaf {i}")
        g_ref32 = g_ref.astype(jnp.float32)
        g_tc32 = g_tc.astype(jnp.float32)
        atol = 8e-2 * jnp.max(jnp.abs(g_ref32))
        self.assertTrue(
            jnp.allclose(g_tc32, g_ref32, rtol=1e-2, atol=atol),
            msg=(
                f"Gradient mismatch at leaf {i} (shape={g_ref.shape}): "
                f"max abs diff={jnp.max(jnp.abs(g_tc32 - g_ref32))}, {atol=}"
            ),
        )

    if cache_target:
      tc_cache_key = _make_cache_key(tc_kwargs)
      if tc_cache_key not in ref_cache:
        ref_cache[tc_cache_key] = (variables, hidden_states, *jax.device_get((loss_tc, grads_tc, x_grad_tc)), jaxpr_tc)
        setattr(self.__class__, "_tc_ragged_sort_ref_cache", ref_cache)

  @pytest.mark.tpu_only
  def test_tc_ragged_sort_loss_and_grad(self):
    self._run_tc_ragged_sort_loss_and_grad()

  @pytest.mark.tpu_only
  def test_tc_ragged_sort_loss_and_grad_truncated_buffer(self):
    # A buffer smaller than the balanced load, so shards drop slots exactly as the SparseCore sort does.
    self._run_tc_ragged_sort_loss_and_grad(ragged_buffer_factor=0.75)

  @pytest.mark.tpu_only
  # PR coverage: `test_tc_ragged_sort_weights_on_activation_truncated_flatten` and `ragged_sort_tc_test.py`.
  @pytest.mark.scheduled_only
  def test_tc_ragged_sort_loss_and_grad_flatten(self):
    self._run_tc_ragged_sort_loss_and_grad(moe_tc_ragged_flatten_block_size=256)

  @pytest.mark.tpu_only
  # PR coverage: `ragged_sort_tc_test.py::test_sort_unsort_no_mask_padding` and `test_tc_ragged_sort_loss_and_grad`.
  @pytest.mark.scheduled_only
  def test_tc_ragged_sort_loss_and_grad_no_mask_padding(self):
    self._run_tc_ragged_sort_loss_and_grad(moe_tc_ragged_mask_padding=False)

  @pytest.mark.tpu_only
  # PR coverage: `test_tc_ragged_sort_3d_dispatch_bwd_fusions` (gather/reduce=128) and `ragged_sort_tc_test.py`.
  @pytest.mark.scheduled_only
  def test_tc_ragged_sort_loss_and_grad_small_blocks(self):
    self._run_tc_ragged_sort_loss_and_grad(moe_tc_ragged_gather_block_size=128, moe_tc_ragged_reduce_block_size=128)

  @pytest.mark.tpu_only
  def test_tc_ragged_sort_weights_on_activation(self):
    self._run_tc_ragged_sort_loss_and_grad(moe_tc_ragged_weights_on_activation=True)

  @pytest.mark.tpu_only
  def test_tc_ragged_sort_weights_on_activation_truncated_flatten(self):
    self._run_tc_ragged_sort_loss_and_grad(
        ragged_buffer_factor=0.75, moe_tc_ragged_weights_on_activation=True, moe_tc_ragged_flatten_block_size=256
    )

  @pytest.mark.tpu_only
  @parameterized.named_parameters(("weights_on_output", False), ("weights_on_activation", True))
  def test_tc_ragged_sort_mlp_bias(self, weights_on_activation):
    """With mlp_bias the wo bias must also be weighted by the routing weight (incl. weights on the activation)."""
    self._run_tc_ragged_sort_loss_and_grad(
        common_overrides={"mlp_bias": True},
        randomize_biases=True,
        moe_tc_ragged_weights_on_activation=weights_on_activation,
    )

  @pytest.mark.tpu_only
  @parameterized.named_parameters(
      ("default", 1.5, {}),
      (
          "all_gmm_options",
          0.75,
          {
              "moe_accumulate_wi_dlhs": True,
              "moe_gmm_v2_dlhs_transpose_rhs": True,
              "moe_accumulate_chunk_wgrad": True,
              "num_moe_token_chunks": 2,
              "moe_tc_ragged_weights_on_activation": True,
          },
      ),
  )
  def test_tc_ragged_sort_3d_gmm(self, ragged_buffer_factor, extra):
    """moe_tc_ragged_3d_gmm (3D-layout gmm_v2 / tgmm_v2) matches the TC sort with the 2D gmm_v2 kernels."""
    self._run_tc_ragged_sort_loss_and_grad(
        ragged_buffer_factor=ragged_buffer_factor,
        common_overrides={
            **self._TC_3D_SMALL_SHAPES,
            **_GMM_V2_SMALL_MLP_TILES,
            "use_tokamax_gmm": True,
            "use_gmm_v2": True,
        },
        ref_overrides={"moe_tc_ragged_sort": True, **extra},
        cache_target=not extra,
        moe_tc_ragged_3d_gmm=True,
        **extra,
    )

  @pytest.mark.tpu_only
  @parameterized.named_parameters(
      ("default", 1.5, {}),
      (
          "truncated_rowwise_combine_bwd",
          0.75,
          {
              "moe_tc_ragged_weights_on_activation": True,
              "moe_quantize_combine_bwd_method": "rowwise",
          },
      ),
  )
  def test_tc_ragged_sort_3d_dispatch(self, ragged_buffer_factor, extra):
    """moe_tc_ragged_3d_dispatch (3D-layout token all-gather / combine) matches the 2D dispatch."""
    common = {
        **self._TC_3D_SMALL_SHAPES,
        **_GMM_V2_SMALL_MLP_TILES,
        "use_tokamax_gmm": True,
        "use_gmm_v2": True,
        "moe_tc_ragged_sort": True,
        "moe_tc_ragged_3d_gmm": True,
    }
    # emb 1024 = 8 x 128: token all-gather and combine reduce-scatter must
    # run on (..., 8, 128) tensors with the flag, and (..., 1024) without it.
    collective_3d = re.compile(r"\[(?:\d+,)*8,128\](?:\{[^}]*\})? = (all_gather|reduce_scatter)\[")

    def check_jaxprs(jaxpr_ref, jaxpr_tc):
      self.assertEqual(set(collective_3d.findall(jaxpr_tc)), {"all_gather", "reduce_scatter"})
      self.assertEqual(collective_3d.findall(jaxpr_ref), [])

    self._run_tc_ragged_sort_loss_and_grad(
        ragged_buffer_factor=ragged_buffer_factor,
        common_overrides={**common, **extra},
        ref_overrides={},
        check_jaxprs=check_jaxprs,
        moe_tc_ragged_3d_dispatch=True,
    )

  @pytest.mark.tpu_only
  @parameterized.named_parameters(
      ("prequant_window_routing", {"moe_bwd_prequant_before_unsort": True, "moe_tc_window_routing": True}),
      (
          "fp8_all",
          {
              "fp8": True,
              "moe_bwd_prequant_before_unsort": True,
              "moe_combine_bwd_direct_qarray": True,
              "moe_3d_dlhs_partial_sum": True,
          },
      ),
  )
  def test_tc_ragged_sort_3d_dispatch_bwd_fusions(self, flags):
    """The fused TC unsort / EP combine backward and the 3D DLHS partial_sum match the unfused 3D dispatch."""
    common = {
        **self._TC_3D_SMALL_SHAPES,
        **_GMM_V2_SMALL_MLP_TILES,
        "use_tokamax_gmm": True,
        "use_gmm_v2": True,
        "moe_tc_ragged_sort": True,
        "moe_tc_ragged_3d_gmm": True,
        "moe_tc_ragged_3d_dispatch": True,
        "moe_tc_ragged_weights_on_activation": True,
        "moe_accumulate_wi_dlhs": True,
        "moe_tc_ragged_mask_padding": flags.get("moe_tc_ragged_mask_padding", True),
        # Small TC blocks keep the gather / gather-reduce VMEM scratch (~4 / ~7 MiB at emb 7168) within the
        # default scoped VMEM of every TPU generation; the default 1024-row gather block needs ~29 MiB.
        "moe_tc_ragged_gather_block_size": 128,
        "moe_tc_ragged_reduce_block_size": 128,
    }
    if flags.get("fp8"):
      if pltpu.get_tpu_info().fp8_ops_per_second == 0:
        # gmm_v2 only applies a static lhs scale when it can quantize lhs for an fp8 matmul.
        self.skipTest("A fixed act scale in gmm_v2 needs fp8 matmul hardware.")
      # FP8 with fixed per-tensor scales (the only scales the fused combine supports): exercises the fused fp8
      # QArray TC gather / EP all-gather. The bwd bound is sized to this test's ~1e-8 output cotangents
      # (mean-reduced loss) so e5m2 does not flush them to zero. The router is not covered by the Qwix gmm rule,
      # and float32_gate_logits=True requires quantize_router_proj=False.
      common.update(
          quantization="fp8_full",
          use_qwix_quantization=True,
          weight_quantization_calibration_method="fixed,-224,224",
          act_quantization_calibration_method="fixed,-224,224",
          bwd_quantization_calibration_method="fixed,1e-5",
          quantize_router_proj=False,
      )
    self._run_tc_ragged_sort_loss_and_grad(
        ragged_buffer_factor=0.75,
        common_overrides=common,
        ref_overrides={},
        **{k: v for k, v in flags.items() if k not in ("moe_tc_ragged_mask_padding", "fp8")},
    )

  def _fp8_bwd_fusion_overrides(self, act_calibration_method: str, disable_channelwise_axes: bool):
    """3D TC dispatch overrides plus an fp8 qwix rule (fixed weight / bwd scales) for the fused-unsort tests."""
    common = {
        # Not _TC_3D_SMALL_SHAPES: on TPU7x the prequant bit-identity fails at emb 1024 or per-device batch 1.
        "per_device_batch_size": 2,
        "max_target_length": 64,
        **_GMM_V2_SMALL_MLP_TILES,
        "use_tokamax_gmm": True,
        "use_gmm_v2": True,
        "moe_tc_ragged_sort": True,
        "moe_tc_ragged_3d_gmm": True,
        "moe_tc_ragged_3d_dispatch": True,
        "moe_tc_ragged_weights_on_activation": True,
        "moe_tc_ragged_gather_block_size": 128,
        "moe_tc_ragged_reduce_block_size": 128,
        # No config quantization: the test applies its own qwix rule (which may disable channelwise axes, unlike
        # the config's rule), and use_qwix_quantization routes the gmm through it.
        "use_qwix_quantization": True,
        "weight_quantization_calibration_method": "fixed,-224,224",
        "act_quantization_calibration_method": act_calibration_method,
        # Sized to the ~1e-8 output cotangents (mean-reduced loss) so e5m2 does not flush them to zero.
        "bwd_quantization_calibration_method": "fixed,1e-5",
    }
    rule = [
        qwix.QtRule(
            module_path=".*",
            weight_qtype=jnp.float8_e4m3fn,
            act_qtype=jnp.float8_e4m3fn,
            bwd_qtype=jnp.float8_e5m2,
            weight_calibration_method=common["weight_quantization_calibration_method"],
            act_calibration_method=act_calibration_method,
            bwd_calibration_method=common["bwd_quantization_calibration_method"],
            disable_channelwise_axes=disable_channelwise_axes,
            op_names=("gmm", "ragged_dot"),
        )
    ]
    return common, rule

  @pytest.mark.tpu_only
  @parameterized.named_parameters(
      ("fixed_act", "fixed,-224,224", False, {}),
      ("absmax_act_window_routing", "absmax", True, {"moe_tc_window_routing": True}),
  )
  def test_tc_ragged_sort_3d_dispatch_bwd_prequant_fp8(self, act_calibration_method, disable_channelwise_axes, flags):
    """With a fixed fp8 bwd scale, quantizing the cotangent before the TC unsort-gather is bit-identical to after."""
    if act_calibration_method.startswith("fixed") and pltpu.get_tpu_info().fp8_ops_per_second == 0:
      # gmm_v2 only applies a static lhs scale when it can quantize lhs for an fp8 matmul.
      self.skipTest("A fixed act scale in gmm_v2 needs fp8 matmul hardware.")
    common, rule = self._fp8_bwd_fusion_overrides(act_calibration_method, disable_channelwise_axes)
    self._run_tc_ragged_sort_loss_and_grad(
        ragged_buffer_factor=0.75,
        common_overrides=common,
        ref_overrides={},
        quantization_rule=rule,
        exact=True,
        moe_bwd_prequant_before_unsort=True,
        **flags,
    )

  @parameterized.named_parameters(
      ("per_row_bwd", {"bwd": "absmax"}, False, None, "requires a per-tensor bwd scale"),
      ("per_tensor_dynamic_bwd", {"bwd": "absmax"}, True, None, None),
      ("per_tensor_dynamic_weight_act", {"weight": "absmax", "act": "absmax"}, True, None, None),
      ("dynamic_bwd_with_combine", {"bwd": "absmax"}, True, _COMBINE, "requires a fixed bwd_calibration_method"),
      ("dynamic_weight_with_combine", {"weight": "absmax"}, True, _COMBINE, "requires a fixed weight_calibration_method"),
      ("dynamic_act_with_combine", {"act": "absmax"}, True, _COMBINE, "requires a fixed act_calibration_method"),
      ("fixed_with_combine", {}, False, _COMBINE, None),
  )
  def test_tc_unsort_bwd_rejects_dynamic_scales(self, dynamic, no_channelwise, combine, error):
    """The fused unsort backward refuses scales it can't apply in token order or before the EP all-gather."""
    calibration = {name: dynamic.get(name, "fixed,-224,224") for name in ("weight", "act", "bwd")}
    rule = qwix.QtRule(
        module_path=".*",
        weight_qtype=jnp.float8_e4m3fn,
        act_qtype=jnp.float8_e4m3fn,
        bwd_qtype=jnp.float8_e5m2,
        weight_calibration_method=calibration["weight"],
        act_calibration_method=calibration["act"],
        bwd_calibration_method=calibration["bwd"],
        disable_channelwise_axes=no_channelwise,
        op_names=("gmm",),
    )
    cfg = mblx_ops.TcUnsortCfg(
        unpadded_cap=8, num_out_tokens=4, topk=2, blocks=(128, 0, True, True), mask_padding=True, combine_rs_cfg=combine
    )
    lhs, rhs = jnp.zeros((8, 128), jnp.bfloat16), jnp.zeros((2, 128, 128), jnp.bfloat16)
    if error is None:
      mblx_ops._check_tc_unsort_bwd_supported(lhs, rhs, rule, cfg)  # pylint: disable=protected-access
    else:
      with self.assertRaisesRegex(NotImplementedError, error):
        mblx_ops._check_tc_unsort_bwd_supported(lhs, rhs, rule, cfg)  # pylint: disable=protected-access

  @parameterized.named_parameters(
      ("same_dtype", jnp.bfloat16, jnp.bfloat16, True),
      ("scale_dtype_mismatch", jnp.bfloat16, jnp.float32, False),
  )
  def test_lhs_rhs_share_fixed_scale_requires_same_scale_dtype(self, lhs_dtype, rhs_dtype, expected):
    """A fixed scale is built in the quantized array's dtype, so scales of different dtypes are not shared."""
    rule = qwix.QtRule(
        module_path=".*",
        weight_qtype=jnp.float8_e4m3fn,
        act_qtype=jnp.float8_e4m3fn,
        weight_calibration_method="fixed,-200,200",
        act_calibration_method="fixed,-200,200",
        op_names=("gmm",),
    )
    lhs = qpl.quantize(
        jnp.ones((8, 128), lhs_dtype), jnp.float8_e4m3fn, channelwise_axes=[], calibration_method="fixed,-200,200"
    )
    rhs = qpl.quantize(
        jnp.ones((2, 128, 128), rhs_dtype), jnp.float8_e4m3fn, channelwise_axes=[], calibration_method="fixed,-200,200"
    )
    self.assertEqual(mblx_ops._lhs_rhs_share_fixed_scale(rule, lhs, rhs), expected)  # pylint: disable=protected-access


class RoutedMoeDroplessFallbackTest(parameterized.TestCase):
  """RoutedMoE ragged-sort overflow detection and step/layer dropless fallback tests."""

  @classmethod
  def tearDownClass(cls):
    if hasattr(cls, "_retry_test_ref_cache"):
      delattr(cls, "_retry_test_ref_cache")
    super().tearDownClass()

  @pytest.mark.tpu_only
  @parameterized.named_parameters(
      ("overflow", 0.125, True),
      ("dropless", -1.0, False),
  )
  def test_ragged_sort_overflow_detection(self, ragged_buffer_factor, expect_overflow):
    cfg = pyconfig.initialize(
        [None, get_test_config_path()],
        run_name=f"moe_overflow_detection_{ragged_buffer_factor}",
        enable_checkpointing=False,
        model_name="qwen3-30b-a3b",
        num_experts=8,
        num_experts_per_tok=2,
        override_model_config=True,
        base_emb_dim=2048,
        base_mlp_dim=256,
        base_moe_mlp_dim=256,
        dtype="bfloat16",
        megablox=True,
        sparse_matmul=True,
        per_device_batch_size=2,
        ici_expert_parallelism=2,
        use_ring_of_experts=True,
        max_target_length=64,
        float32_gate_logits=True,
        use_ragged_sort=True,
        ragged_buffer_factor=ragged_buffer_factor,
    )

    rng = jax.random.PRNGKey(2345)
    rng_model, rng_hidden_states = jax.random.split(rng)
    device_count = jax.device_count()
    hidden_states = jax.random.uniform(
        rng_hidden_states,
        (int(cfg.per_device_batch_size) * device_count, cfg.max_target_length, cfg.base_emb_dim),
        dtype=cfg.dtype,
    )

    devices_array = maxtext_utils.create_device_mesh(cfg)
    mesh = Mesh(devices_array, cfg.mesh_axes)
    model = linen_wrappers.to_linen(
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

    cache_attr = "_retry_test_ref_cache"
    ref_cache = getattr(self.__class__, cache_attr, {})
    init_key = ("overflow_detection_vars", device_count, cfg.base_emb_dim, cfg.max_target_length)

    with jax.set_mesh(mesh), nn_partitioning.axis_rules(cfg.logical_axis_rules):
      if init_key not in ref_cache:
        ref_cache[init_key] = jax.jit(
            lambda: linen_wrappers.init_variables(model, {"params": rng_model, "dropout": rng_model})
        )()
        setattr(self.__class__, cache_attr, ref_cache)
      variables = ref_cache[init_key]
      (out_overflow, _, _), mutated = jax.jit(functools.partial(model.apply, mutable=["intermediates"]))(
          {"params": variables["params"]}, hidden_states
      )
      if ragged_buffer_factor == 0.125:
        ref_cache[("no_retry_fwd", device_count, True, 0.125, cfg.max_target_length)] = jax.device_get(out_overflow)
        setattr(self.__class__, cache_attr, ref_cache)

    has_overflow = maxtext_utils.collect_intermediates_by_suffix(mutated, "moe_has_overflow")
    self.assertTrue(has_overflow, "Expected a moe_has_overflow intermediate to be sown.")
    any_overflow = bool(jnp.any(jnp.array([jnp.any(x) for x in has_overflow])))

    if expect_overflow:
      self.assertTrue(any_overflow, "Expected has_overflow=True with a tiny ragged_buffer_factor.")
    else:
      self.assertFalse(any_overflow, "Expected has_overflow=False with a dropless (worst-case) buffer.")

  def _build_retry_test_mesh(self):
    """Builds an EP=2 device mesh for retry unit tests."""
    cfg = pyconfig.initialize(
        [None, get_test_config_path()],
        run_name="moe_retry_test_probe",
        enable_checkpointing=False,
        model_name="qwen3-30b-a3b",
        num_experts=8,
        num_experts_per_tok=2,
        override_model_config=True,
        ici_expert_parallelism=2,
    )
    return Mesh(maxtext_utils.create_device_mesh(cfg), cfg.mesh_axes)

  def _build_retry_test_model(
      self,
      mesh,
      ragged_buffer_factor,
      moe_dropless_fallback: str | None = None,
      force_dropless: bool = False,
      use_ring_of_experts: bool = True,
  ):
    """Builds a qwen3-30b-a3b RoutedMoE with the given ragged buffer/retry settings."""
    cfg = pyconfig.initialize(
        [None, get_test_config_path()],
        run_name=(
            f"moe_retry_test_{ragged_buffer_factor}_{moe_dropless_fallback}_{force_dropless}_{use_ring_of_experts}"
        ),
        enable_checkpointing=False,
        model_name="qwen3-30b-a3b",
        num_experts=8,
        num_experts_per_tok=2,
        override_model_config=True,
        base_emb_dim=2048,
        base_mlp_dim=256,
        base_moe_mlp_dim=256,
        dtype="bfloat16",
        megablox=True,
        sparse_matmul=True,
        per_device_batch_size=2,
        ici_expert_parallelism=2,
        use_ring_of_experts=use_ring_of_experts,
        # 64 tokens -> 8 tokens/chunk across the 8-chunk fallback split (SparseCore sublane bitcast requires >= 8).
        max_target_length=64,
        float32_gate_logits=True,
        use_ragged_sort=True,
        ragged_buffer_factor=ragged_buffer_factor,
        moe_dropless_fallback=moe_dropless_fallback,
    )
    model = linen_wrappers.to_linen(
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
        force_dropless=force_dropless,
    )
    return cfg, model

  def _out_loss_and_grad(self, model, params, hidden_states, return_mutated: bool = False):
    """Computes JIT-compiled forward output, loss, gradients, and optional intermediates."""

    def loss_fn(p):
      if return_mutated:
        (out, lb_loss, _), mutated = model.apply({"params": p}, hidden_states, mutable=["intermediates"])
      else:
        out, lb_loss, _ = model.apply({"params": p}, hidden_states)
        mutated = None
      loss = jnp.mean(out.astype(jnp.float32) ** 2)
      return loss + (lb_loss.astype(jnp.float32) if lb_loss is not None else 0.0), (out, mutated)

    (loss, (out, mutated)), grads = jax.jit(jax.value_and_grad(loss_fn, has_aux=True))(params)
    return out, loss, grads, mutated

  def _get_cached_retry_dropless_ref(self, mesh, use_ring_of_experts: bool = True):
    """Returns cached (cfg_dropless, variables, hidden_states, out_dropless, grads_dropless)."""
    cache_attr = "_retry_test_ref_cache"
    ref_cache = getattr(self.__class__, cache_attr, {})
    device_count = jax.device_count()
    cache_key = ("dropless_grad", device_count, use_ring_of_experts)
    cfg_dropless, model_dropless = self._build_retry_test_model(
        mesh, ragged_buffer_factor=-1.0, use_ring_of_experts=use_ring_of_experts
    )
    if cache_key not in ref_cache:
      rng = jax.random.PRNGKey(2345)
      rng_model, rng_hidden_states = jax.random.split(rng)
      hidden_states = jax.random.uniform(
          rng_hidden_states,
          (
              int(cfg_dropless.per_device_batch_size) * device_count,
              cfg_dropless.max_target_length,
              cfg_dropless.base_emb_dim,
          ),
          dtype=cfg_dropless.dtype,
      )
      with jax.set_mesh(mesh), nn_partitioning.axis_rules(cfg_dropless.logical_axis_rules):
        variables = jax.jit(
            lambda: linen_wrappers.init_variables(model_dropless, {"params": rng_model, "dropout": rng_model})
        )()
        out_dropless, _, grads_dropless, _ = self._out_loss_and_grad(model_dropless, variables["params"], hidden_states)
      ref_cache[cache_key] = (variables, hidden_states, *jax.device_get((out_dropless, grads_dropless)))
      setattr(self.__class__, cache_attr, ref_cache)
    variables, hidden_states, out_dropless, grads_dropless = ref_cache[cache_key]
    return cfg_dropless, variables, hidden_states, out_dropless, grads_dropless

  def _get_cached_retry_forced_dropless_ref(self, mesh, use_ring_of_experts: bool = True):
    """Returns cached (cfg_dropless, variables, hidden_states, forced_routed_experts, out_dropless)."""
    cache_attr = "_retry_test_ref_cache"
    ref_cache = getattr(self.__class__, cache_attr, {})
    device_count = jax.device_count()
    cache_key = ("dropless_forced_fwd", device_count, use_ring_of_experts)
    cfg_dropless, model_dropless = self._build_retry_test_model(
        mesh, ragged_buffer_factor=-1.0, use_ring_of_experts=use_ring_of_experts
    )
    if cache_key not in ref_cache:
      rng = jax.random.PRNGKey(2345)
      rng_model, rng_hidden_states = jax.random.split(rng)
      hidden_states = jax.random.uniform(
          rng_hidden_states,
          (
              int(cfg_dropless.per_device_batch_size) * device_count,
              cfg_dropless.max_target_length,
              cfg_dropless.base_emb_dim,
          ),
          dtype=cfg_dropless.dtype,
      )
      forced_routed_experts = jnp.broadcast_to(
          jnp.arange(cfg_dropless.num_experts_per_tok, dtype=jnp.int32),
          hidden_states.shape[:2] + (cfg_dropless.num_experts_per_tok,),
      )
      with jax.set_mesh(mesh), nn_partitioning.axis_rules(cfg_dropless.logical_axis_rules):
        variables = jax.jit(
            lambda: linen_wrappers.init_variables(model_dropless, {"params": rng_model, "dropout": rng_model})
        )()
        out_dropless, _, _ = jax.jit(model_dropless.apply)(
            {"params": variables["params"]}, hidden_states, forced_routed_experts=forced_routed_experts
        )
      ref_cache[cache_key] = (variables, hidden_states, forced_routed_experts, jax.device_get(out_dropless))
      setattr(self.__class__, cache_attr, ref_cache)
    variables, hidden_states, forced_routed_experts, out_dropless = ref_cache[cache_key]
    return cfg_dropless, variables, hidden_states, forced_routed_experts, out_dropless

  @pytest.mark.tpu_only
  def test_force_dropless_matches_dropless(self):
    """A tiny buffer + force_dropless=True matches dropless output and gradients; without it, they diverge."""
    mesh = self._build_retry_test_mesh()
    cfg_dropless, variables, hidden_states, out_dropless, grads_dropless = self._get_cached_retry_dropless_ref(
        mesh, use_ring_of_experts=True
    )

    _, model_retry = self._build_retry_test_model(
        mesh, ragged_buffer_factor=0.125, moe_dropless_fallback="step", force_dropless=True
    )
    with jax.set_mesh(mesh), nn_partitioning.axis_rules(cfg_dropless.logical_axis_rules):
      out_retry, _, grads_retry, _ = self._out_loss_and_grad(model_retry, variables["params"], hidden_states)

    ref_cache = getattr(self.__class__, "_retry_test_ref_cache", {})
    no_retry_key = ("no_retry_fwd", jax.device_count(), True, 0.125, cfg_dropless.max_target_length)
    if no_retry_key not in ref_cache:
      _, model_no_retry = self._build_retry_test_model(mesh, ragged_buffer_factor=0.125)
      with jax.set_mesh(mesh), nn_partitioning.axis_rules(cfg_dropless.logical_axis_rules):
        out_no_retry, _, _ = jax.jit(model_no_retry.apply)({"params": variables["params"]}, hidden_states)
      ref_cache[no_retry_key] = jax.device_get(out_no_retry)
      setattr(self.__class__, "_retry_test_ref_cache", ref_cache)
    out_no_retry = ref_cache[no_retry_key]

    # Sanity check: the buffer must actually force drops without the flag, else this test proves nothing.
    self.assertFalse(
        jnp.allclose(out_no_retry.astype(jnp.float32), out_dropless.astype(jnp.float32), rtol=1e-2, atol=1e-2),
        msg="moe_dropless_fallback=None unexpectedly matches dropless -- buffer isn't forcing an overflow.",
    )

    assert_moe_close(out_retry, out_dropless, cfg_dropless.dtype)
    for g_retry, g_dropless in zip(jax.tree_util.tree_leaves(grads_retry), jax.tree_util.tree_leaves(grads_dropless)):
      assert_moe_close(g_retry, g_dropless, cfg_dropless.dtype)

  @pytest.mark.tpu_only
  def test_step_dropless_fallback_asymmetric_shard_overflow(self):
    """Overflow flag and replay must fire correctly when only one EP shard overflows, not both."""
    mesh = self._build_retry_test_mesh()
    # num_experts=8, ici_expert_parallelism=2 -> shard 0 owns experts [0, 4).
    # Route every token to experts 0 and 1: shard 0 gets everything and
    # overflows a tiny buffer; shard 1 gets nothing and never overflows.
    cfg_dropless, variables, hidden_states, forced_routed_experts, out_dropless = (
        self._get_cached_retry_forced_dropless_ref(mesh, use_ring_of_experts=True)
    )

    # moe_dropless_fallback="step" with force_dropless=False runs the exact same capped forward as None
    # while sowing moe_has_overflow, so one compile checks both token dropping and the overflow flag.
    _, model_retry = self._build_retry_test_model(mesh, ragged_buffer_factor=0.125, moe_dropless_fallback="step")
    with jax.set_mesh(mesh), nn_partitioning.axis_rules(cfg_dropless.logical_axis_rules):
      (out_no_retry, _, _), mutated = jax.jit(functools.partial(model_retry.apply, mutable=["intermediates"]))(
          {"params": variables["params"]},
          hidden_states,
          forced_routed_experts=forced_routed_experts,
      )
      self.assertFalse(
          jnp.allclose(out_no_retry.astype(jnp.float32), out_dropless.astype(jnp.float32), rtol=1e-2, atol=1e-2),
          msg="moe_dropless_fallback='step' unexpectedly matches dropless -- forced routing isn't overflowing shard 0.",
      )
      has_overflow = maxtext_utils.collect_intermediates_by_suffix(mutated, "moe_has_overflow")
      self.assertTrue(has_overflow, "Expected a moe_has_overflow intermediate to be sown.")
      self.assertTrue(
          bool(jnp.any(jnp.array([jnp.any(x) for x in has_overflow]))),
          "Expected the reduced overflow flag to be True when only shard 0 overflows.",
      )

    # Replay with force_dropless=True matches dropless output.
    _, model_replay = self._build_retry_test_model(
        mesh, ragged_buffer_factor=0.125, moe_dropless_fallback="step", force_dropless=True
    )
    with jax.set_mesh(mesh), nn_partitioning.axis_rules(cfg_dropless.logical_axis_rules):
      out_replay, _, _ = jax.jit(model_replay.apply)(
          {"params": variables["params"]}, hidden_states, forced_routed_experts=forced_routed_experts
      )
    assert_moe_close(out_replay, out_dropless, cfg_dropless.dtype)

  @parameterized.named_parameters(("ring_of_experts", True), ("all_to_all", False))
  @pytest.mark.tpu_only
  def test_layer_dropless_fallback_matches_dropless(self, use_ring_of_experts):
    """A tiny buffer + in-layer fallback matches dropless output and gradients in one pass (no replay)."""
    mesh = self._build_retry_test_mesh()
    cfg_dropless, variables, hidden_states, out_dropless, grads_dropless = self._get_cached_retry_dropless_ref(
        mesh, use_ring_of_experts=use_ring_of_experts
    )

    # ragged_buffer_factor=0.4 (< 1.0) guarantees overflow on the unchunked pass and
    # exercises non-divisor rounding in get_dropless_fallback_num_chunks (ceil(2/0.4)=5 -> 8 chunks for seq=64).
    _, model_no_fallback = self._build_retry_test_model(
        mesh, ragged_buffer_factor=0.4, use_ring_of_experts=use_ring_of_experts
    )
    with jax.set_mesh(mesh), nn_partitioning.axis_rules(cfg_dropless.logical_axis_rules):
      out_no_fallback, _, _ = jax.jit(model_no_fallback.apply)({"params": variables["params"]}, hidden_states)
    self.assertFalse(
        jnp.allclose(out_no_fallback.astype(jnp.float32), out_dropless.astype(jnp.float32), rtol=1e-2, atol=1e-2),
        msg="ragged_buffer_factor=0.4 unexpectedly matches dropless -- buffer isn't forcing an overflow.",
    )

    _, model_fallback = self._build_retry_test_model(
        mesh, ragged_buffer_factor=0.4, moe_dropless_fallback="layer", use_ring_of_experts=use_ring_of_experts
    )
    with jax.set_mesh(mesh), nn_partitioning.axis_rules(cfg_dropless.logical_axis_rules):
      out_fallback, _, grads_fallback, mutated = self._out_loss_and_grad(
          model_fallback, variables["params"], hidden_states, return_mutated=True
      )
    took_fallback = maxtext_utils.collect_intermediates_by_suffix(mutated, "moe_dropless_fallback")
    self.assertTrue(bool(jnp.any(jnp.array([jnp.any(x) for x in took_fallback]))), "Expected the dropless branch.")
    # The fallback absorbed the overflow, so moe_has_overflow must not report dropped tokens.
    has_overflow = maxtext_utils.collect_intermediates_by_suffix(mutated, "moe_has_overflow")
    self.assertFalse(bool(jnp.any(jnp.array([jnp.any(x) for x in has_overflow]))), "No tokens should be dropped.")

    assert_moe_close(out_fallback, out_dropless, cfg_dropless.dtype)
    for g_fallback, g_dropless in zip(
        jax.tree_util.tree_leaves(grads_fallback), jax.tree_util.tree_leaves(grads_dropless)
    ):
      assert_moe_close(g_fallback, g_dropless, cfg_dropless.dtype)

  @parameterized.named_parameters(("ring_of_experts", True), ("all_to_all", False))
  @pytest.mark.tpu_only
  def test_layer_dropless_fallback_asymmetric_shard_overflow(self, use_ring_of_experts):
    """The predicate must fire (on every device) when only one EP shard overflows, and match dropless."""
    mesh = self._build_retry_test_mesh()
    # num_experts=8, ici_expert_parallelism=2 -> shard 0 owns experts [0, 4); route everything there.
    cfg_dropless, variables, hidden_states, forced_routed_experts, out_dropless = (
        self._get_cached_retry_forced_dropless_ref(mesh, use_ring_of_experts=use_ring_of_experts)
    )

    _, model_fallback = self._build_retry_test_model(
        mesh, ragged_buffer_factor=1.5, moe_dropless_fallback="layer", use_ring_of_experts=use_ring_of_experts
    )
    with jax.set_mesh(mesh), nn_partitioning.axis_rules(cfg_dropless.logical_axis_rules):
      (out_fallback, _, _), mutated = jax.jit(functools.partial(model_fallback.apply, mutable=["intermediates"]))(
          {"params": variables["params"]},
          hidden_states,
          forced_routed_experts=forced_routed_experts,
      )
    took_fallback = maxtext_utils.collect_intermediates_by_suffix(mutated, "moe_dropless_fallback")
    self.assertTrue(bool(jnp.any(jnp.array([jnp.any(x) for x in took_fallback]))), "Expected the dropless branch.")
    # The fallback absorbed the overflow, so moe_has_overflow must not report dropped tokens.
    has_overflow = maxtext_utils.collect_intermediates_by_suffix(mutated, "moe_has_overflow")
    self.assertFalse(bool(jnp.any(jnp.array([jnp.any(x) for x in has_overflow]))), "No tokens should be dropped.")
    assert_moe_close(out_fallback, out_dropless, cfg_dropless.dtype)


@jax.jit
def _te_gmm_diff_metrics(actual, expected):
  """Reduce a tensor pair to replicated scalars so sharded arrays work too."""
  a = actual.astype(jnp.float32)
  b = expected.astype(jnp.float32)
  diff = a - b
  return (
      jnp.linalg.norm(diff) / (jnp.linalg.norm(b) + 1e-6),
      jnp.max(jnp.abs(diff)),
      jnp.all(jnp.isfinite(a)),
      jnp.all(jnp.isfinite(b)),
  )


def _assert_te_bf16_close(name, actual, expected, relative_norm_threshold=5e-2):
  """Compare TE vs ragged_dot tensors using relative L2 (bf16-tolerant)."""
  rel_norm, max_diff, actual_finite, expected_finite = _te_gmm_diff_metrics(actual, expected)
  assert bool(actual_finite), f"{name}: TE tensor has NaN/Inf"
  assert bool(expected_finite), f"{name}: reference tensor has NaN/Inf"
  rel_norm = float(rel_norm)
  assert rel_norm < relative_norm_threshold, (
      f"{name}: relative L2 {rel_norm:.4g} >= {relative_norm_threshold} " f"(max_abs_diff={float(max_diff):.4g})"
  )


@pytest.mark.gpu_only
class TeGroupedGemmTest(unittest.TestCase):
  """TransformerEngine grouped_dense vs jax.lax.ragged_dot on 8-expert top-2 SwiGLU MoE.

  Covers paths that are not GPT-OSS-specific: mlp_bias, EP>1, ragged-sort, and
  mixed-dtype wo activations. EP>1 cases run in a single process when TE v2 is
  available (unquantized bf16 on SM90-SM110 with cuBLAS 13.3+/13.4+), or with
  one process per GPU via tools/orchestration/gpu_per_device_run.sh on TE v1.
  """

  def _te_cfg(self, use_te_grouped_gemm, expert_parallelism, mlp_bias=False, **overrides):
    return pyconfig.initialize(
        [None, get_test_config_path()],
        run_name=f"moe_te_gmm_ep{expert_parallelism}_{int(use_te_grouped_gemm)}_{int(mlp_bias)}",
        enable_checkpointing=False,
        model_name="qwen3-30b-a3b",
        hardware="gpu",
        override_model_config=True,
        dtype="bfloat16",
        sparse_matmul=True,
        use_te_grouped_gemm=use_te_grouped_gemm,
        ici_expert_parallelism=expert_parallelism,
        skip_jax_distributed_system=True,
        per_device_batch_size=2,
        max_target_length=16,
        base_emb_dim=64,
        base_mlp_dim=64,
        base_moe_mlp_dim=64,
        mlp_bias=mlp_bias,
        float32_gate_logits=True,
        **{"megablox": False, "num_experts": 8, "num_experts_per_tok": 2, **overrides},
    )

  def _run_te_vs_ragged_dot(
      self,
      expert_parallelism,
      mlp_bias=False,
      forced_routed_experts=None,
      token_mask=None,
      **overrides,
  ):
    """Compares forward, loss and gradients of the TE grouped GEMM path against ragged_dot on shared weights."""
    _skip_unless_te_single_local_device(self)
    fsdp_parallelism = overrides.get("ici_fsdp_parallelism", 1)
    min_devices = expert_parallelism * fsdp_parallelism if fsdp_parallelism > 1 else expert_parallelism
    if jax.device_count() < min_devices:
      self.skipTest(
          f"EP={expert_parallelism}, FSDP={fsdp_parallelism} needs >= {min_devices} devices, got {jax.device_count()}"
      )

    seq_len = 16
    batch_size = max(4, jax.device_count())
    cfg_ref = self._te_cfg(False, expert_parallelism, mlp_bias, **overrides)
    cfg_te = self._te_cfg(True, expert_parallelism, mlp_bias, **overrides)
    devices_array = maxtext_utils.create_device_mesh(cfg_ref)
    mesh = Mesh(devices_array, cfg_ref.mesh_axes)

    def make_model(cfg):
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

    model_ref = make_model(cfg_ref)
    model_te = make_model(cfg_te)
    hidden = jax.random.normal(
        jax.random.PRNGKey(42),
        (batch_size, seq_len, cfg_ref.base_emb_dim),
        dtype=jnp.bfloat16,
    )

    call_kwargs = {}
    if forced_routed_experts is not None:
      call_kwargs["forced_routed_experts"] = forced_routed_experts
    if token_mask is not None:
      call_kwargs["token_mask"] = token_mask

    def make_value_and_grads(model):
      def _loss(x, variables):
        out, *_ = model.apply(variables, x, **call_kwargs)
        return jnp.sum(out.astype(jnp.float32)), out

      return jax.jit(jax.value_and_grad(_loss, argnums=(0, 1), has_aux=True))

    def _unwrap(x):
      while hasattr(x, "value"):
        x = x.value
      return x

    with jax.set_mesh(mesh), nn_partitioning.axis_rules(cfg_ref.logical_axis_rules):
      variables = linen_wrappers.init_variables(model_ref, {"params": jax.random.PRNGKey(0)})
      (loss_ref, out_ref), (dx_ref, dvars_ref) = make_value_and_grads(model_ref)(hidden, variables)
      (loss_te, out_te), (dx_te, dvars_te) = make_value_and_grads(model_te)(hidden, variables)

    _assert_te_bf16_close("forward", out_te, out_ref)
    _assert_te_bf16_close("loss", loss_te, loss_ref)
    _assert_te_bf16_close("dinput", dx_te, dx_ref)
    params_ref = dvars_ref.get("params", dvars_ref.get("moe_variables"))
    params_te = dvars_te.get("params", dvars_te.get("moe_variables"))
    keys = ["wi", "wo"] if overrides.get("prefuse_moe_weights") else ["wi_0", "wi_1", "wo"]
    if mlp_bias:
      keys.extend(["wi_0_bias", "wi_1_bias", "wo_bias"])
    for key in keys:
      _assert_te_bf16_close(f"d{key}", _unwrap(params_te[key]), _unwrap(params_ref[key]))

  def test_mlp_bias(self):
    """Bias is added after GEMM, same as tokamax/megablox/ragged_dot."""
    self._run_te_vs_ragged_dot(1, mlp_bias=True)

  def test_ep2(self):
    """Forward and backward match ragged_dot with EP=2 (single-process on TE v2, or multi-process on TE v1)."""
    self._run_te_vs_ragged_dot(2)

  def test_ep_all_devices(self):
    """Forward and backward match ragged_dot with EP spanning every device."""
    if jax.device_count() < 2:
      self.skipTest(f"EP over all devices needs >= 2 devices, got {jax.device_count()}")
    self._run_te_vs_ragged_dot(jax.device_count())

  def _run_ragged_sort(self, mlp_bias):
    """Forward and backward match ragged_dot with the ragged-sort ring-of-experts path.

    When the ragged buffer holds every routed row, `ring_ragged_sort` keeps rows at their global
    positions and passes a non-zero `group_offset` on every shard after the first. TE and `ragged_dot`
    share `localize_groups`, which `RingOfExpertsMeshTest` checks against a single-device reference.
    """
    if jax.device_count() < 2:
      self.skipTest(f"use_ragged_sort needs EP > 1, got {jax.device_count()} devices")
    self._run_te_vs_ragged_dot(
        jax.device_count(),
        mlp_bias=mlp_bias,
        use_ring_of_experts=True,
        use_ragged_sort=True,
        capacity_factor=3.0,
        ragged_buffer_factor=3.0,
    )

  def test_ragged_sort(self):
    self._run_ragged_sort(mlp_bias=False)

  def test_ragged_sort_mlp_bias(self):
    self._run_ragged_sort(mlp_bias=True)

  def test_f32_wo_activations(self):
    """wo GMM must accept f32 activations against bf16 expert weights."""
    _skip_unless_te_single_local_device(self)
    orig = moe.RoutedMoE.apply_ffn_activation

    def f32_glu(self, layer_w0, layer_w1):
      return orig(self, layer_w0, layer_w1).astype(jnp.float32)

    cfg = self._te_cfg(True, 1)
    devices_array = maxtext_utils.create_device_mesh(cfg)
    mesh = Mesh(devices_array, cfg.mesh_axes)
    x = jax.random.normal(
        jax.random.PRNGKey(42),
        (max(4, jax.device_count()), 16, cfg.base_emb_dim),
        dtype=jnp.bfloat16,
    )

    with mock.patch.object(moe.RoutedMoE, "apply_ffn_activation", f32_glu):
      model = linen_wrappers.to_linen(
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

      def _loss(hidden, variables):
        out, *_ = model.apply(variables, hidden)
        return jnp.sum(out.astype(jnp.float32))

      with jax.set_mesh(mesh), nn_partitioning.axis_rules(cfg.logical_axis_rules):
        variables = linen_wrappers.init_variables(model, {"params": jax.random.PRNGKey(0)})
        loss, _ = jax.jit(jax.value_and_grad(_loss, argnums=0))(x, variables)
    self.assertTrue(np.isfinite(np.asarray(loss, dtype=np.float32)))

  def _skip_unless_te_v2(self, min_devices):
    _skip_unless_te_single_local_device(self)
    if not maxtext_types.is_te_grouped_gemm_v2_supported(jnp.bfloat16):
      self.skipTest("requires TE v2 grouped GEMM (unquantized bf16 on SM90-SM110 with cuBLAS 13.3+/13.4+)")
    if jax.device_count() < min_devices:
      self.skipTest(f"needs >= {min_devices} devices, got {jax.device_count()}")

  def test_v2_ep4_ragged_buffer_parity(self):
    """TE v2 matches ragged_dot on EP=4 with padded ragged buffers, bias, and prefused weights."""
    self._skip_unless_te_v2(4)
    for mlp_bias in (False, True):
      for prefuse in (False, True):
        with self.subTest(mlp_bias=mlp_bias, prefuse_moe_weights=prefuse):
          self._run_te_vs_ragged_dot(
              4,
              mlp_bias=mlp_bias,
              prefuse_moe_weights=prefuse,
              use_ring_of_experts=False,
              ragged_buffer_factor=1.5,
          )

  def test_v2_ep2_fsdp_parity(self):
    """TE v2 matches ragged_dot on EP=2 with FSDP>=2 (EP=2, FSDP=2 on 4 GPUs)."""
    self._skip_unless_te_v2(4)
    for mlp_bias, prefuse in ((False, False), (True, True)):
      with self.subTest(mlp_bias=mlp_bias, prefuse_moe_weights=prefuse):
        self._run_te_vs_ragged_dot(
            2,
            mlp_bias=mlp_bias,
            prefuse_moe_weights=prefuse,
            ici_fsdp_parallelism=-1,
            use_ring_of_experts=False,
            ragged_buffer_factor=1.5,
        )

  def test_v2_empty_shard_and_odd_groups(self):
    """TE v2 handles empty experts, all-empty shards (sum(gs)==0), and odd group sizes."""
    self._skip_unless_te_v2(2)
    batch_size = max(4, jax.device_count())
    seq_len = 16
    with self.subTest("one_rank_empty"):
      forced = jnp.broadcast_to(jnp.array([0, 1], dtype=jnp.int32), (batch_size, seq_len, 2))
      self._run_te_vs_ragged_dot(2, mlp_bias=True, use_ring_of_experts=False, forced_routed_experts=forced)
    with self.subTest("all_ranks_empty"):
      mask = jnp.zeros((batch_size, seq_len), dtype=jnp.bool_)
      self._run_te_vs_ragged_dot(2, mlp_bias=True, use_ring_of_experts=False, token_mask=mask)

    from transformer_engine.jax.dense import grouped_dense  # pylint: disable=import-outside-toplevel

    keys = jax.random.split(jax.random.PRNGKey(7), 2)
    for name, m, gs_list in (("odd_and_zero", 31, [3, 0, 17, 1]), ("all_zero", 16, [0, 0, 0, 0])):
      with self.subTest(name):
        gs = jnp.array(gs_list, dtype=jnp.int32)
        active = int(sum(gs_list))
        x = jax.random.normal(keys[0], (m, 64), dtype=jnp.bfloat16)
        w = jax.random.normal(keys[1], (4, 64, 48), dtype=jnp.bfloat16)
        valid = (jnp.arange(m, dtype=jnp.int32) < jnp.sum(gs, dtype=jnp.int32))[:, None]
        zero = jnp.zeros((), dtype=jnp.bfloat16)

        def _te_loss(inp, kern, _gs=gs, _valid=valid, _zero=zero):
          y = grouped_dense(jnp.where(_valid, inp, _zero), kern, _gs, contracting_dims=((1,), (1,)), bias=None)
          y = jnp.where(_valid, y, _zero)
          return jnp.sum(y.astype(jnp.float32)), y

        def _ref_loss(inp, kern, _gs=gs, _valid=valid, _zero=zero):
          y = jax.lax.ragged_dot(jnp.where(_valid, inp, _zero), kern, _gs)
          y = jnp.where(_valid, y, _zero)
          return jnp.sum(y.astype(jnp.float32)), y

        (_, y_te), (dx_te, dw_te) = jax.jit(jax.value_and_grad(_te_loss, argnums=(0, 1), has_aux=True))(x, w)
        (_, y_ref), (dx_ref, dw_ref) = jax.jit(jax.value_and_grad(_ref_loss, argnums=(0, 1), has_aux=True))(x, w)
        _assert_te_bf16_close(f"{name}_y", y_te, y_ref)
        _assert_te_bf16_close(f"{name}_dx", dx_te, dx_ref)
        _assert_te_bf16_close(f"{name}_dw", dw_te, dw_ref)
        self.assertEqual(float(jnp.max(jnp.abs(y_te[active:].astype(jnp.float32)))), 0.0)


@pytest.mark.gpu_only
class TeGroupedGemmConfigTest(parameterized.TestCase):
  """Config validation for use_te_grouped_gemm."""

  _CONFIG = {
      "run_name": "te_gmm_config_test",
      "enable_checkpointing": False,
      "model_name": "default",
      "megablox": False,
      "use_te_grouped_gemm": True,
      "sparse_matmul": True,
  }

  def _init_config(self, **overrides):
    return pyconfig.initialize([None, get_test_config_path()], **{**self._CONFIG, **overrides})

  @parameterized.named_parameters(
      # The TE backend is unreachable from the dense path, so it must not be silently ignored.
      ("dense", {"sparse_matmul": False}, "requires sparse_matmul=True"),
      ("megablox", {"megablox": True, "use_tokamax_gmm": False}, "is not compatible with megablox"),
      ("tokamax", {"hardware": "tpu", "use_tokamax_gmm": True}, "is not compatible with use_tokamax_gmm"),
      ("quantization", {"quantization": "fp8", "use_qwix_quantization": True}, "does not support quantization"),
      (
          "tc_ragged_sort",
          {
              "ici_expert_parallelism": 2,
              "use_ring_of_experts": True,
              "use_ragged_sort": True,
              "ragged_buffer_factor": 1.5,
              "moe_tc_ragged_sort": True,
          },
          "is not compatible with moe_tc_ragged_sort",
      ),
      ("flat_fsdp_weights", {"moe_flat_fsdp_weights": True}, "is not compatible with moe_flat_fsdp_weights"),
  )
  def test_rejects_unsupported(self, overrides, msg):
    with self.assertRaisesRegex(ValueError, re.escape("use_te_grouped_gemm=True " + msg)):
      self._init_config(**overrides)

  def test_rejects_check_vma(self):
    with mock.patch.object(maxtext_types, "is_te_grouped_gemm_v2_supported", return_value=True):
      with self.assertRaisesRegex(ValueError, "check_vma is not yet supported with use_te_grouped_gemm"):
        self._init_config(check_vma=True, shard_mode="auto")

  def test_requires_single_local_device(self):
    """TE v1 D2H of group_sizes deadlocks if one process drives several GPUs."""
    if jax.local_device_count() <= 1:
      self.skipTest("needs >1 local device to exercise the deadlock guard")
    with (
        mock.patch("jax.distributed.is_initialized", return_value=True),
        mock.patch.object(maxtext_types, "is_te_grouped_gemm_v2_supported", return_value=False),
    ):
      with self.assertRaisesRegex(ValueError, "one local device per process"):
        self._init_config()

  def test_routed_moe_requires_single_local_device_in_mesh(self):
    """When backends are uninitialized at config time, RoutedMoE must still reject a multi-device TE v1 mesh."""
    if jax.local_device_count() <= 1:
      self.skipTest("needs >1 local device to exercise the deadlock guard")
    with (
        mock.patch("jax.distributed.is_initialized", return_value=False),
        mock.patch("jax._src.xla_bridge.backends_are_initialized", return_value=False),
    ):
      cfg = self._init_config(num_experts=4, num_experts_per_tok=2, base_moe_mlp_dim=256, base_mlp_dim=256)
    mesh = Mesh(maxtext_utils.create_device_mesh(cfg), cfg.mesh_axes)
    self.assertGreater(len(mesh.local_devices), 1)
    with (
        mock.patch.object(maxtext_types, "is_te_grouped_gemm_v2_supported", return_value=False),
        self.assertRaisesRegex(ValueError, "one local device per process"),
    ):
      moe.RoutedMoE(
          config=cfg,
          num_experts=cfg.num_experts,
          num_experts_per_tok=cfg.num_experts_per_tok,
          mesh=mesh,
          kernel_init=nd_dense_init(1.0, "fan_in", "truncated_normal"),
          kernel_axes=("embed", "mlp"),
          dtype=cfg.dtype,
          rngs=nnx.Rngs(params=0),
      )


class TeGroupedGemmV2UnitTest(parameterized.TestCase):
  """Fast CPU unit tests for sync-free TE v2 grouped GEMM guards, bias, and tail-NaN masking."""

  _CFG_BASE = {
      "run_name": "te_gmm_v2_unit",
      "enable_checkpointing": False,
      "model_name": "default",
      "hardware": "gpu",
      "dtype": "bfloat16",
      "weight_dtype": "float32",
      "megablox": False,
      "sparse_matmul": True,
      "use_te_grouped_gemm": True,
      "skip_jax_distributed_system": True,
  }

  def _init_cfg(self, **overrides):
    return pyconfig.initialize([None, get_test_config_path()], **{**self._CFG_BASE, **overrides})

  @staticmethod
  def _fake_te_modules(check_fn=None, cc=103, cublas_ver=131000, include_check=True):
    """Builds stub TransformerEngine modules for probing v2 capability and cuBLAS checks."""
    scaling_mode = SimpleNamespace(NO_SCALING="NO_SCALING")
    if check_fn is None:

      def check_fn(mode, dt, has_bias=False):
        return (mode == scaling_mode.NO_SCALING and dt == jnp.bfloat16 and not has_bias, "")

    tex = SimpleNamespace(is_v2_grouped_gemm_supported=check_fn) if include_check else SimpleNamespace()
    quantize = SimpleNamespace(ScalingMode=scaling_mode)
    te_jax = SimpleNamespace(cpp_extensions=tex, quantize=quantize)
    te_root = SimpleNamespace(jax=te_jax)
    ccs = [cc] if isinstance(cc, int) else list(cc)
    te_ext = SimpleNamespace(
        get_device_compute_capability=lambda idx: ccs[min(idx, len(ccs) - 1)],
        get_cublasLt_version=lambda: cublas_ver,
    )
    return {
        "transformer_engine": te_root,
        "transformer_engine.jax": te_jax,
        "transformer_engine.jax.cpp_extensions": tex,
        "transformer_engine.jax.quantize": quantize,
        "transformer_engine_jax": te_ext,
    }

  @staticmethod
  def _make_fake_grouped_dense_modules(recorded_has_bias, inject_tail_nan=True):
    """Builds a stub `grouped_dense` backed by `ragged_dot` that optionally injects tail NaNs."""

    @jax.custom_vjp
    def _fake_ragged(x, kernel, group_sizes):
      valid = (jnp.arange(x.shape[0], dtype=jnp.int32) < jnp.sum(group_sizes, dtype=jnp.int32))[:, None]
      out = jax.lax.ragged_dot(x, kernel, group_sizes)
      if inject_tail_nan:
        # Propagate any unmasked NaN in input tail rows and poison uninitialized output tail rows.
        tail_check = jnp.sum(jnp.where(valid, jnp.zeros((), dtype=jnp.float32), x.astype(jnp.float32)))
        out = out + tail_check.astype(out.dtype)
        out = jnp.where(valid, out, jnp.full((), jnp.nan, dtype=out.dtype))
      return out

    def _fake_ragged_fwd(x, kernel, group_sizes):
      return _fake_ragged(x, kernel, group_sizes), (x, kernel, group_sizes)

    def _fake_ragged_bwd(res, dy):
      x, kernel, group_sizes = res
      valid = (jnp.arange(x.shape[0], dtype=jnp.int32) < jnp.sum(group_sizes, dtype=jnp.int32))[:, None]
      _, vjp_fn = jax.vjp(lambda a, b: jax.lax.ragged_dot(a, b, group_sizes), x, kernel)
      dx, dw = vjp_fn(dy)
      if inject_tail_nan:
        # Propagate any unmasked NaN in tail cotangents and poison uninitialized dgrad tail rows.
        dy_tail = jnp.sum(jnp.where(valid, jnp.zeros((), dtype=jnp.float32), dy.astype(jnp.float32)))
        dw = dw + dy_tail.astype(dw.dtype)
        dx = jnp.where(valid, dx + dy_tail.astype(dx.dtype), jnp.full((), jnp.nan, dtype=dx.dtype))
      return dx, dw, None

    _fake_ragged.defvjp(_fake_ragged_fwd, _fake_ragged_bwd)

    def grouped_dense(x, kernel, group_sizes, contracting_dims=((1,), (1,)), bias=None, preferred_element_type=None):
      assert contracting_dims == ((1,), (1,)), f"unexpected contracting_dims={contracting_dims}"
      assert x.dtype == kernel.dtype, f"dtype mismatch: {x.dtype} vs {kernel.dtype}"
      assert group_sizes.dtype == jnp.int32, f"expected int32 group_sizes, got {group_sizes.dtype}"
      recorded_has_bias.append(bias is not None)
      out = _fake_ragged(x, kernel, group_sizes)
      if bias is not None:
        seg_ids = jnp.repeat(jnp.arange(kernel.shape[0], dtype=jnp.int32), group_sizes, total_repeat_length=x.shape[0])
        valid = (jnp.arange(x.shape[0], dtype=jnp.int32) < jnp.sum(group_sizes, dtype=jnp.int32))[:, None]
        out = jnp.where(valid, out + bias[seg_ids], jnp.zeros((), dtype=out.dtype))
      if preferred_element_type is not None:
        out = out.astype(preferred_element_type)
      return out

    dense_mod = SimpleNamespace(grouped_dense=grouped_dense)
    te_jax = SimpleNamespace(dense=dense_mod)
    return {
        "transformer_engine": SimpleNamespace(jax=te_jax),
        "transformer_engine.jax": te_jax,
        "transformer_engine.jax.dense": dense_mod,
    }

  def test_is_v2_supported_matrix(self):
    fake_gpus = [SimpleNamespace(platform="gpu") for _ in range(4)]
    fake_cpus = [SimpleNamespace(platform="cpu") for _ in range(4)]

    cases = [
        ("gb300_bf16", "bfloat16", fake_gpus, {}, True),
        ("hopper_13_4", "bfloat16", fake_gpus, {"cc": 90, "cublas_ver": 130400}, True),
        ("hopper_13_3", "bfloat16", fake_gpus, {"cc": 90, "cublas_ver": 130300}, False),
        ("b200_13_3", "bfloat16", fake_gpus, {"cc": 100, "cublas_ver": 130300}, True),
        ("b200_13_2", "bfloat16", fake_gpus, {"cc": 100, "cublas_ver": 130200}, False),
        ("a100_sm80", "bfloat16", fake_gpus, {"cc": 80, "cublas_ver": 131000}, False),
        ("sm120", "bfloat16", fake_gpus, {"cc": 120, "cublas_ver": 131000}, False),
        ("fp16", "float16", fake_gpus, {}, False),
        ("fp32", "float32", fake_gpus, {}, False),
        ("cpu", "bfloat16", fake_cpus, {}, False),
        ("old_te_no_fn", "bfloat16", fake_gpus, {"include_check": False}, False),
        ("te_returns_false", "bfloat16", fake_gpus, {"check_fn": lambda *a, **k: (False, "no")}, False),
    ]
    for name, dtype, devs, te_kw, expected in cases:
      with self.subTest(name):
        with (
            mock.patch("jax.local_devices", return_value=devs),
            mock.patch.dict(sys.modules, self._fake_te_modules(**te_kw)),
        ):
          self.assertEqual(maxtext_types.is_te_grouped_gemm_v2_supported(dtype), expected)

    def _raise_enforce(*_args, **_kwargs):
      raise RuntimeError("NVTE_JAX_ENFORCE_V2_GROUPED_GEMM")

    with (
        mock.patch("jax.local_devices", return_value=fake_gpus),
        mock.patch.dict(sys.modules, self._fake_te_modules(check_fn=_raise_enforce)),
    ):
      self.assertFalse(maxtext_types.is_te_grouped_gemm_v2_supported(jnp.bfloat16))

  def test_validate_v2_cublas_bug_range(self):
    for cublas_ver, should_pass in (
        (130600, True),
        (130700, False),
        (130701, False),
        (130800, False),
        (130801, True),
        (131000, True),
    ):
      with self.subTest(cublas_ver=cublas_ver):
        with mock.patch.dict(sys.modules, self._fake_te_modules(cublas_ver=cublas_ver)):
          if should_pass:
            maxtext_types.validate_te_grouped_gemm_v2_runtime()
          else:
            with self.assertRaisesRegex(ValueError, r"13\.8\.1\+"):
              maxtext_types.validate_te_grouped_gemm_v2_runtime()

  # PR coverage: `test_is_v2_supported_matrix`, `test_validate_v2_cublas_bug_range`, and `TeGroupedGemmConfigTest`.
  @pytest.mark.scheduled_only
  def test_config_and_routed_moe_guards(self):
    fake_gpus = [SimpleNamespace(platform="gpu") for _ in range(4)]

    # Single-process multi-GPU (skip_jax_distributed_system=True, distributed uninitialized, backend initialized).
    with (
        mock.patch("jax.distributed.is_initialized", return_value=False),
        mock.patch("jax._src.xla_bridge.backends_are_initialized", return_value=True),
        mock.patch("jax.local_device_count", return_value=4),
        mock.patch("jax.local_devices", return_value=fake_gpus),
        mock.patch.dict(sys.modules, self._fake_te_modules(cc=103, cublas_ver=131000)),
    ):
      self._init_cfg()  # V2 bf16 allowed.
      with self.assertRaisesRegex(ValueError, "one local device per process"):
        self._init_cfg(dtype="float16")
      with self.assertRaisesRegex(ValueError, "one local device per process"):
        self._init_cfg(dtype="float32")
      with self.assertRaisesRegex(ValueError, "check_vma is not yet supported with use_te_grouped_gemm"):
        self._init_cfg(check_vma=True, shard_mode="auto")

    with (
        mock.patch("jax.distributed.is_initialized", return_value=False),
        mock.patch("jax._src.xla_bridge.backends_are_initialized", return_value=True),
        mock.patch("jax.local_device_count", return_value=4),
        mock.patch("jax.local_devices", return_value=fake_gpus),
        mock.patch.dict(sys.modules, self._fake_te_modules(cc=80, cublas_ver=131000)),
        self.assertRaisesRegex(ValueError, "one local device per process"),
    ):
      self._init_cfg()  # V1 rejected even without jax.distributed.

    with (
        mock.patch("jax.distributed.is_initialized", return_value=False),
        mock.patch("jax._src.xla_bridge.backends_are_initialized", return_value=True),
        mock.patch("jax.local_device_count", return_value=4),
        mock.patch("jax.local_devices", return_value=fake_gpus),
        mock.patch.dict(sys.modules, self._fake_te_modules(cc=103, cublas_ver=130700)),
        self.assertRaisesRegex(ValueError, r"13\.8\.1\+"),
    ):
      self._init_cfg()

    with (
        mock.patch("jax.distributed.is_initialized", return_value=False),
        mock.patch("jax._src.xla_bridge.backends_are_initialized", return_value=True),
        mock.patch("jax.local_device_count", return_value=1),
        mock.patch("jax.local_devices", return_value=fake_gpus[:1]),
        mock.patch.dict(sys.modules, self._fake_te_modules(cc=103, cublas_ver=130800)),
        self.assertRaisesRegex(ValueError, r"13\.8\.1\+"),
    ):
      self._init_cfg()

    # Uninitialized JAX must not touch local_devices / local_device_count in _validate_te_grouped_gemm
    # (avoids eager CUDA init), and AoT compile_topology must skip the local-device check.
    cfg_uninit = SimpleNamespace(
        use_te_grouped_gemm=True,
        sparse_matmul=True,
        megablox=False,
        use_tokamax_gmm=False,
        quantization="",
        moe_tc_ragged_sort=False,
        moe_flat_fsdp_weights=False,
        compile_topology="",
        internal_compile=False,
        weight_dtype=maxtext_types.DType.FLOAT32,
        dtype=maxtext_types.DType.BFLOAT16,
    )
    with (
        mock.patch("jax.distributed.is_initialized", return_value=False),
        mock.patch("jax._src.xla_bridge.backends_are_initialized", return_value=False),
        mock.patch("jax.local_device_count", side_effect=AssertionError("must not init JAX")),
        mock.patch("jax.local_devices", side_effect=AssertionError("must not init JAX")),
    ):
      maxtext_types.MaxTextConfig._validate_te_grouped_gemm(cfg_uninit)  # pylint: disable=protected-access
    cfg_aot = SimpleNamespace(**{**vars(cfg_uninit), "compile_topology": "v5e-4"})
    with (
        mock.patch("jax.distributed.is_initialized", return_value=False),
        mock.patch("jax._src.xla_bridge.backends_are_initialized", return_value=True),
        mock.patch("jax.local_device_count", side_effect=AssertionError("must skip AoT")),
        mock.patch("jax.local_devices", side_effect=AssertionError("must skip AoT")),
    ):
      maxtext_types.MaxTextConfig._validate_te_grouped_gemm(cfg_aot)  # pylint: disable=protected-access

    # RoutedMoE.__init__ guard on multi-device mesh.
    if jax.local_device_count() < 2:
      self.skipTest("needs >= 2 local devices")
    cfg = self._init_cfg(num_experts=4, num_experts_per_tok=2, base_emb_dim=16, base_mlp_dim=16, base_moe_mlp_dim=16)
    mesh = Mesh(maxtext_utils.create_device_mesh(cfg), cfg.mesh_axes)
    moe_kwargs = {
        "config": cfg,
        "num_experts": 4,
        "num_experts_per_tok": 2,
        "mesh": mesh,
        "kernel_init": nd_dense_init(1.0, "fan_in", "truncated_normal"),
        "kernel_axes": ("embed", "mlp"),
        "dtype": cfg.dtype,
        "rngs": nnx.Rngs(params=0),
    }
    with (
        mock.patch.object(maxtext_types, "is_te_grouped_gemm_v2_supported", return_value=False),
        self.assertRaisesRegex(ValueError, "one local device per process"),
    ):
      moe.RoutedMoE(**moe_kwargs)
    with mock.patch.object(maxtext_types, "is_te_grouped_gemm_v2_supported", return_value=True):
      moe.RoutedMoE(**moe_kwargs)

  def _compare_tiny_moe_with_mock_te(
      self,
      expert_parallelism,
      mlp_bias=True,
      use_v2=True,
      inject_tail_nan=True,
      poison_wo_input_tail=False,
      forced_routed_experts=None,
      token_mask=None,
      devices=None,
      **overrides,
  ):
    """Compares a tiny RoutedMoE using stubbed TE `grouped_dense` against `ragged_dot`."""
    cfg_kw = {
        "model_name": "qwen3-30b-a3b",
        "override_model_config": True,
        "ici_expert_parallelism": expert_parallelism,
        "per_device_batch_size": 1,
        "max_target_length": 4,
        "base_emb_dim": 16,
        "base_mlp_dim": 16,
        "base_moe_mlp_dim": 16,
        "num_experts": 4,
        "num_experts_per_tok": 2,
        "mlp_bias": mlp_bias,
        "float32_gate_logits": True,
        **overrides,
    }
    cfg_ref = self._init_cfg(use_te_grouped_gemm=False, **cfg_kw)
    cfg_te = self._init_cfg(use_te_grouped_gemm=True, **cfg_kw)
    mesh_devs = maxtext_utils.create_device_mesh(cfg_ref, devices=devices)
    mesh = Mesh(mesh_devs, cfg_ref.mesh_axes)

    def _make(cfg):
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

    batch = max(4, len(mesh.devices.flat))
    hidden = jax.random.normal(jax.random.PRNGKey(11), (batch, 4, 16), dtype=jnp.bfloat16)
    call_kw = {}
    if forced_routed_experts is not None:
      call_kw["forced_routed_experts"] = forced_routed_experts
    if token_mask is not None:
      call_kw["token_mask"] = token_mask

    def _run(model, variables):
      def _loss(x, v):
        out, *_ = model.apply(v, x, **call_kw)
        return jnp.sum(out.astype(jnp.float32)), out

      return jax.jit(jax.value_and_grad(_loss, argnums=(0, 1), has_aux=True))(hidden, variables)

    recorded_has_bias = []
    fake_mods = self._make_fake_grouped_dense_modules(recorded_has_bias, inject_tail_nan=inject_tail_nan)
    orig_act = moe.RoutedMoE.apply_ffn_activation

    def _poisoned_act(layer, w0, w1):
      act = orig_act(layer, w0, w1)
      is_tail = jnp.all(w0 == 0, axis=-1, keepdims=True) & jnp.all(w1 == 0, axis=-1, keepdims=True)
      return jnp.where(is_tail, jnp.full((), jnp.nan, dtype=act.dtype), act)

    with jax.set_mesh(mesh), nn_partitioning.axis_rules(cfg_ref.logical_axis_rules):
      model_ref = _make(cfg_ref)
      variables = linen_wrappers.init_variables(model_ref, {"params": jax.random.PRNGKey(0)})
      # Use non-zero bias values so post-GEMM bias and dbias bugs cannot hide behind zero init.
      if mlp_bias:
        params = dict(variables["params"])
        bkeys = jax.random.split(jax.random.PRNGKey(3), 3)
        for bk, kname in zip(bkeys, ("wi_0_bias", "wi_1_bias", "wo_bias")):
          leaf = params[kname]
          val = jax.random.normal(bk, leaf.value.shape, dtype=leaf.value.dtype) * 0.25
          params[kname] = dataclasses.replace(leaf, value=val) if hasattr(leaf, "__dataclass_fields__") else val
        variables = {**variables, "params": params}
      (loss_ref, out_ref), (dx_ref, dvars_ref) = _run(model_ref, variables)

      with contextlib.ExitStack() as stack:
        stack.enter_context(mock.patch.object(maxtext_types, "is_te_grouped_gemm_v2_supported", return_value=use_v2))
        stack.enter_context(mock.patch.dict(sys.modules, fake_mods))
        if poison_wo_input_tail:
          stack.enter_context(mock.patch.object(moe.RoutedMoE, "apply_ffn_activation", _poisoned_act))
        model_te = _make(cfg_te)
        (loss_te, out_te), (dx_te, dvars_te) = _run(model_te, variables)

    def _unwrap(x):
      while hasattr(x, "value"):
        x = x.value
      return x

    _assert_te_bf16_close("forward", out_te, out_ref, relative_norm_threshold=1e-2)
    _assert_te_bf16_close("loss", loss_te, loss_ref, relative_norm_threshold=1e-2)
    _assert_te_bf16_close("dinput", dx_te, dx_ref, relative_norm_threshold=1e-2)
    keys = ["wi", "wo"] if overrides.get("prefuse_moe_weights") else ["wi_0", "wi_1", "wo"]
    if mlp_bias:
      keys.extend(["wi_0_bias", "wi_1_bias", "wo_bias"])
    pref = dvars_ref.get("params", dvars_ref.get("moe_variables"))
    pte = dvars_te.get("params", dvars_te.get("moe_variables"))
    for k in keys:
      _assert_te_bf16_close(f"d{k}", _unwrap(pte[k]), _unwrap(pref[k]), relative_norm_threshold=2e-2)
    return recorded_has_bias, out_te, {k: _unwrap(pte[k]) for k in keys}

  # PR coverage: `test_is_v2_supported_matrix` and `test_validate_v2_cublas_bug_range`.
  @pytest.mark.scheduled_only
  def test_v2_bias_forwarding_and_tail_nans(self):
    """Uses ring-of-experts (XLA:CPU lacks ragged-all-to-all) so sum(gs) < M on every shard."""
    if jax.device_count() < 4:
      self.skipTest("needs >= 4 devices")
    for prefuse in (False, True):
      with self.subTest(prefuse_moe_weights=prefuse):
        recorded, _, _ = self._compare_tiny_moe_with_mock_te(
            2,
            mlp_bias=True,
            use_v2=True,
            inject_tail_nan=True,
            poison_wo_input_tail=True,
            prefuse_moe_weights=prefuse,
            use_ring_of_experts=True,
        )
        self.assertNotEmpty(recorded)
        self.assertTrue(all(not has_b for has_b in recorded), f"expected bias=None in v2, got {recorded}")

  # PR coverage: `test_is_v2_supported_matrix` and `test_validate_v2_cublas_bug_range`.
  @pytest.mark.scheduled_only
  def test_v2_group_offset_and_tail_nans(self):
    if jax.device_count() < 2:
      self.skipTest("needs >= 2 devices")
    recorded, _, _ = self._compare_tiny_moe_with_mock_te(
        2,
        mlp_bias=True,
        use_v2=True,
        inject_tail_nan=True,
        use_ring_of_experts=True,
        use_ragged_sort=True,
        capacity_factor=3.0,
        ragged_buffer_factor=3.0,
    )
    self.assertNotEmpty(recorded)
    self.assertTrue(all(not has_b for has_b in recorded))

  # PR coverage: `test_is_v2_supported_matrix` and `test_validate_v2_cublas_bug_range`.
  @pytest.mark.scheduled_only
  def test_v2_empty_shard_and_all_empty(self):
    if jax.device_count() < 2:
      self.skipTest("needs >= 2 devices")
    batch = max(4, jax.device_count())
    forced = jnp.broadcast_to(jnp.array([0, 1], dtype=jnp.int32), (batch, 4, 2))
    recorded, _, grads = self._compare_tiny_moe_with_mock_te(
        2, mlp_bias=True, use_v2=True, inject_tail_nan=True, use_ring_of_experts=True, forced_routed_experts=forced
    )
    self.assertTrue(all(not has_b for has_b in recorded))
    # Experts 2 and 3 live on rank 1 with sum(group_sizes) == 0.
    for k in ("wi_0", "wi_1", "wo", "wi_0_bias", "wi_1_bias", "wo_bias"):
      self.assertEqual(float(jnp.max(jnp.abs(grads[k][2:].astype(jnp.float32)))), 0.0, msg=k)

    mask = jnp.zeros((batch, 4), dtype=jnp.bool_)
    _, out_zero, grads_zero = self._compare_tiny_moe_with_mock_te(
        2, mlp_bias=True, use_v2=True, inject_tail_nan=True, use_ring_of_experts=True, token_mask=mask
    )
    self.assertEqual(float(jnp.max(jnp.abs(out_zero.astype(jnp.float32)))), 0.0)
    for k, g in grads_zero.items():
      self.assertEqual(float(jnp.max(jnp.abs(g.astype(jnp.float32)))), 0.0, msg=k)

  # PR coverage: `test_is_v2_supported_matrix` and `test_validate_v2_cublas_bug_range`.
  @pytest.mark.scheduled_only
  def test_v1_bias_passthrough_and_v2_runtime_dtype_guard(self):
    # V1 on a single local device still forwards bias directly to grouped_dense.
    recorded, _, _ = self._compare_tiny_moe_with_mock_te(
        1,
        mlp_bias=True,
        use_v2=False,
        inject_tail_nan=False,
        use_ring_of_experts=False,
        devices=np.array(jax.devices()[:1]),
    )
    self.assertNotEmpty(recorded)
    self.assertTrue(all(recorded), f"expected v1 to forward bias, got {recorded}")

    # Multi-device mesh must reject a trace-time drop to a non-v2 compute_dtype instead of calling v1.
    if jax.local_device_count() < 2:
      self.skipTest("needs >= 2 local devices")
    cfg = self._init_cfg(
        model_name="qwen3-30b-a3b",
        override_model_config=True,
        ici_expert_parallelism=2,
        per_device_batch_size=1,
        max_target_length=4,
        base_emb_dim=16,
        base_mlp_dim=16,
        base_moe_mlp_dim=16,
        num_experts=4,
        num_experts_per_tok=2,
        use_ring_of_experts=False,
    )
    mesh = Mesh(maxtext_utils.create_device_mesh(cfg), cfg.mesh_axes)
    fake_mods = self._make_fake_grouped_dense_modules([], inject_tail_nan=False)
    orig_act = moe.RoutedMoE.apply_ffn_activation

    def _fp8_act(layer, w0, w1):
      return orig_act(layer, w0, w1).astype(jnp.float8_e4m3fn)

    with (
        jax.set_mesh(mesh),
        nn_partitioning.axis_rules(cfg.logical_axis_rules),
        mock.patch.object(
            maxtext_types, "is_te_grouped_gemm_v2_supported", side_effect=lambda dt: jnp.dtype(dt) == jnp.bfloat16
        ),
        mock.patch.dict(sys.modules, fake_mods),
        mock.patch.object(moe.RoutedMoE, "apply_ffn_activation", _fp8_act),
    ):
      model = linen_wrappers.to_linen(
          moe.RoutedMoE,
          name="MoeBlock",
          config=cfg,
          num_experts=4,
          num_experts_per_tok=2,
          mesh=mesh,
          kernel_init=nd_dense_init(1.0, "fan_in", "truncated_normal"),
          kernel_axes=("embed", "mlp"),
          intermediate_dim=16,
          dtype=cfg.dtype,
      )
      variables = linen_wrappers.init_variables(model, {"params": jax.random.PRNGKey(0)})
      x = jnp.ones((max(4, jax.device_count()), 4, 16), dtype=jnp.bfloat16)
      with self.assertRaisesRegex(ValueError, "one local device per process"):
        jax.jit(model.apply)(variables, x)


class RingOfExpertsMeshTest(parameterized.TestCase):
  """Checks forward, input, and weight gradients of ring-of-experts MoE against a single-device reference.

  Ring of experts all-gathers the tokens, so each expert shard's gmm input holds rows for every expert. With
  ragged sort and a full buffer, rows stay at their global positions and `gmm` gets a non-zero `group_offset`.
  Without ragged sort, `permute` rolls the shard's experts to the front. Tests `ragged_dot` and `megablox` in
  interpret mode with `mlp_bias=True`, so a row that gets another expert's bias fails the test.
  """

  _EXPERT_PARALLELISM = 2
  _SEQ_LEN = 8
  _LAYOUTS = {
      # The ragged buffer holds every routed row, so rows keep their global positions.
      "ragged_sort_full": {
          "use_ring_of_experts": True,
          "use_ragged_sort": True,
          "ragged_buffer_factor": _EXPERT_PARALLELISM,
      },
      "ring_of_experts": {"use_ring_of_experts": True},
  }

  _references = {}

  def setUp(self):
    super().setUp()
    if jax.device_count() < self._EXPERT_PARALLELISM:
      self.skipTest(
          f"Needs {self._EXPERT_PARALLELISM} devices, "
          f"e.g. XLA_FLAGS=--xla_force_host_platform_device_count={self._EXPERT_PARALLELISM}."
      )

  def _cfg(self, expert_parallelism, **overrides):
    return pyconfig.initialize(
        [None, get_test_config_path()],
        run_name="ring_of_experts_mesh_test",
        enable_checkpointing=False,
        # hardware="cpu" disables megablox, whereas hardware="gpu" runs it in interpret mode off TPU.
        hardware="gpu",
        dtype="bfloat16",
        weight_dtype="bfloat16",
        sparse_matmul=True,
        ici_expert_parallelism=expert_parallelism,
        skip_jax_distributed_system=True,
        # Two experts per shard give the second shard a non-zero group_offset and distinct local biases.
        num_experts=2 * self._EXPERT_PARALLELISM,
        num_experts_per_tok=1,
        per_device_batch_size=1,
        max_target_length=self._SEQ_LEN,
        base_emb_dim=8,
        base_mlp_dim=8,
        base_moe_mlp_dim=8,
        mlp_bias=True,
        float32_gate_logits=True,
        **{"megablox": False, **overrides},
    )

  def _run(self, cfg, variables=None):
    """Returns the host variables, output, input gradient, and variable gradients."""
    mesh = Mesh(maxtext_utils.create_device_mesh(cfg), cfg.mesh_axes)
    model = linen_wrappers.to_linen(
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
    x = jax.random.normal(
        jax.random.PRNGKey(42),
        (cfg.per_device_batch_size * jax.device_count(), self._SEQ_LEN, cfg.base_emb_dim),
        jnp.bfloat16,
    )

    def loss(x, variables):
      out, *_ = model.apply(variables, x)
      return jnp.sum(out.astype(jnp.float32) ** 2), out

    with jax.set_mesh(mesh), nn_partitioning.axis_rules(cfg.logical_axis_rules):
      if variables is None:
        variables = jax.jit(model.init)({"params": jax.random.PRNGKey(0)}, x)
        # The biases start at zero; make them differ per expert so a bias of the wrong expert shows.
        variables = jax.tree_util.tree_map_with_path(
            lambda path, v: (
                v + 0.1 * jax.random.normal(jax.random.PRNGKey(1), v.shape, v.dtype)
                if "bias" in jax.tree_util.keystr(path)
                else v
            ),
            variables,
        )
        variables = jax.device_get(variables)
      (_, out), (dx, dvars) = jax.jit(jax.value_and_grad(loss, argnums=(0, 1), has_aux=True))(x, variables)
    return variables, jax.device_get(out), jax.device_get(dx), jax.device_get(dvars)

  def _reference(self):
    if "no_ep" not in self._references:
      self._references["no_ep"] = self._run(self._cfg(1))
    return self._references["no_ep"]

  def _assert_close(self, name, actual, expected, threshold=2e-2):
    actual, expected = np.asarray(actual, np.float32), np.asarray(expected, np.float32)
    rel = np.linalg.norm(actual - expected) / (np.linalg.norm(expected) + 1e-6)
    self.assertLess(rel, threshold, f"{name}: relative L2 {rel:.4g}")

  @parameterized.product(layout=tuple(_LAYOUTS), megablox=(False, True))
  def test_matches_no_expert_parallelism(self, layout, megablox):
    variables, out_ref, dx_ref, dvars_ref = self._reference()
    cfg = self._cfg(self._EXPERT_PARALLELISM, megablox=megablox, **self._LAYOUTS[layout])
    _, out, dx, dvars = self._run(cfg, variables)
    self._assert_close("forward", out, out_ref)
    self._assert_close("dinput", dx, dx_ref)
    expected = dict(jax.tree_util.tree_leaves_with_path(dvars_ref))
    for path, grad in jax.tree_util.tree_leaves_with_path(dvars):
      self._assert_close(f"d{jax.tree_util.keystr(path)}", grad, expected[path])


class QuantizedMoeTest(parameterized.TestCase):
  """Tests for quantized Mixture of Experts (MoE) execution and gradients."""

  @classmethod
  def tearDownClass(cls):
    for attr in (
        "_gmm_grad_equivalence_ref_cache",
        "_quantize_token_ag_ref_cache",
        "_quantize_combine_bwd_ref_cache",
    ):
      if hasattr(cls, attr):
        delattr(cls, attr)
    super().tearDownClass()

  @staticmethod
  def _build_and_quantize_moe_model(cfg: Config, mesh: Mesh):
    """Instantiates and optionally applies Qwix FP8 quantization rules to RoutedMoE."""
    model = linen_wrappers.to_linen(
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

    if cfg.quantization:
      if not (cfg.quantization == "fp8_full" and cfg.use_qwix_quantization):
        raise ValueError("Only fp8_full with qwix quantization is supported for MoE testing.")

      quantization_rule = [
          qwix.QtRule(
              module_path=".*",
              weight_qtype=jnp.float8_e4m3fn,
              act_qtype=jnp.float8_e4m3fn,
              bwd_qtype=jnp.float8_e5m2,
              weight_calibration_method=cfg.weight_quantization_calibration_method,
              act_calibration_method=cfg.act_quantization_calibration_method,
              bwd_calibration_method=cfg.bwd_quantization_calibration_method,
              op_names=("gmm", "ragged_dot"),
          ),
      ]
      model = qwix.quantize_model(model, qwix.QtProvider(quantization_rule))

    return model

  @staticmethod
  def _gmm_v2_ep_compiler_options(cfg: Config) -> dict[str, bool] | None:
    """Returns compiler options to bypass an XLA TPU7x gather_fusion bug on libtpu < 0.0.52."""
    if not (
        cfg.ici_expert_parallelism > 1
        and cfg.quantization
        and cfg.use_gmm_v2
        and any("TPU7x" in d.device_kind for d in jax.devices())
    ):
      return None
    try:
      libtpu_version = Version(importlib.metadata.version("libtpu"))
    except (importlib.metadata.PackageNotFoundError, InvalidVersion):
      return None
    if libtpu_version < Version("0.0.52"):
      # Workaround for XLA TPU7x gather_fusion retiling-copy bug fixed in libtpu >= 0.0.52.
      # TODO(b/543017989): Remove once OSS CI upgrades to libtpu >= 0.0.52.
      return {"xla_tpu_offload_all_supported_gathers_to_sparsecore": True}
    return None

  def _run_moe_loss_and_grad(
      self,
      cfg: Config,
      rng_model: jax.Array,
      hidden_states: jax.Array,
      variables=None,
      return_variables: bool = False,
      compiler_options: dict[str, bool] | None = None,
  ):
    """Executes forward pass, loss calculation, and backward gradients for RoutedMoE."""
    devices_array = maxtext_utils.create_device_mesh(cfg)
    mesh = Mesh(devices_array, cfg.mesh_axes)
    model = self._build_and_quantize_moe_model(cfg, mesh)

    def loss_fn(params, x):
      out, lb_loss, _ = model.apply({"params": params}, x)
      loss = jnp.mean(out.astype(jnp.float32) ** 2)
      if lb_loss is not None:
        loss = loss + lb_loss.astype(jnp.float32)
      return loss, out

    jit_kwargs = {"compiler_options": compiler_options} if compiler_options else {}
    loss_and_grad = jax.jit(jax.value_and_grad(loss_fn, argnums=(0, 1), has_aux=True), **jit_kwargs)

    with jax.set_mesh(mesh), nn_partitioning.axis_rules(cfg.logical_axis_rules):
      if variables is None:
        variables = jax.jit(lambda: linen_wrappers.init_variables(model, {"params": rng_model, "dropout": rng_model}))()
      (_, output), (grads, x_grad) = loss_and_grad(variables["params"], hidden_states)

    res = {
        "output": output,
        "state_grad": x_grad,
        "var_grad": grads,
    }
    if return_variables:
      return res, variables
    return res

  @parameterized.named_parameters(
      {
          "testcase_name": f"{base_name}_ep{ici_expert_parallelism}"
          + ("_qag" if shard_embed_moe_on_fsdp else "")
          + (f"_{qwag_granularity}" if qwag_granularity else ""),
          "quantization": quantization,
          "use_tokamax_gmm": use_tokamax_gmm,
          "use_gmm_v2": use_gmm_v2,
          "wa_static": wa_static,
          "ici_expert_parallelism": ici_expert_parallelism,
          "shard_embed_moe_on_fsdp": shard_embed_moe_on_fsdp,
          "moe_weight_quantization_granularity": qwag_granularity or "per_channel",
      }
      for (
          base_name,
          quantization,
          use_tokamax_gmm,
          use_gmm_v2,
          wa_static,
          ici_expert_parallelism,
          shard_embed_moe_on_fsdp,
          qwag_granularity,
      ) in [
          ("megablox_bf16", "", False, False, False, 1, False, None),
          ("megablox_fp8_dynamic", "fp8_full", False, False, False, 1, False, None),
          ("tokamax_v1_fp8_static", "fp8_full", True, False, True, 1, False, None),
          ("tokamax_v2_bf16", "", True, True, False, 1, False, None),
          ("tokamax_v2_fp8_dynamic", "fp8_full", True, True, False, 4, False, None),
          ("tokamax_v2_fp8_static", "fp8_full", True, True, True, 1, True, None),
          # Dynamic (absmax) QWAG.
          ("tokamax_v2_fp8_dynamic", "fp8_full", True, True, False, 1, True, "per_channel"),
          ("tokamax_v2_fp8_dynamic", "fp8_full", True, True, False, 1, True, "per_tensor"),
      ]
  )
  @pytest.mark.tpu_only
  def test_gmm_grad_equivalence(
      self,
      quantization: str,
      use_tokamax_gmm: bool,
      use_gmm_v2: bool,
      wa_static: bool,
      ici_expert_parallelism: int,
      shard_embed_moe_on_fsdp: bool = False,
      moe_weight_quantization_granularity: str = "per_channel",
      **kwargs,
  ):
    calibration_method = "fixed,-224,224" if wa_static else "absmax"
    rng_model, rng_hidden_states = jax.random.split(jax.random.PRNGKey(2345))

    def _build_cfg(
        sparse_matmul,
        quantization,
        ici_expert_parallelism,
        megablox=True,
        use_tokamax_gmm=True,
        use_gmm_v2=True,
        shard_embed_moe_on_fsdp=False,
    ):
      return pyconfig.initialize(
          [None, get_test_config_path()],
          run_name="gmm_grad_equivalence_test",
          moe_weight_quantization_granularity=moe_weight_quantization_granularity,
          enable_checkpointing=False,
          model_name="qwen3-30b-a3b",
          num_experts=8,
          num_experts_per_tok=2,
          override_model_config=True,
          base_emb_dim=512,
          base_mlp_dim=512,
          base_moe_mlp_dim=512,
          weight_dtype="float32",
          dtype="bfloat16",
          per_device_batch_size=1,
          # 256 tokens * topk=2 = 512 rows/shard so tokamax v1 tgmm keeps subchannel_iters == 1.
          max_target_length=256,
          float32_gate_logits=True,
          quantize_router_proj=False,
          ici_expert_parallelism=ici_expert_parallelism,
          sparse_matmul=sparse_matmul,
          megablox=megablox,
          use_tokamax_gmm=use_tokamax_gmm,
          use_gmm_v2=use_gmm_v2,
          shard_embed_moe_on_fsdp=shard_embed_moe_on_fsdp,
          quantization=quantization,
          use_qwix_quantization=True,
          weight_quantization_calibration_method=calibration_method,
          act_quantization_calibration_method=calibration_method,
          bwd_quantization_calibration_method="absmax",
          wi_tile_fwd_batch_seq=128,
          wi_tile_fwd_embed_dim=512,
          wi_tile_fwd_mlp_dim=512,
          wi_tile_dlhs_batch_seq=128,
          wi_tile_dlhs_embed_dim=256,
          wi_tile_dlhs_mlp_dim=512,
          wi_tile_drhs_batch_seq=128,
          wi_tile_drhs_embed_dim=256,
          wi_tile_drhs_mlp_dim=256,
          wo_tile_fwd_batch_seq=128,
          wo_tile_fwd_embed_dim=256,
          wo_tile_fwd_mlp_dim=512,
          wo_tile_dlhs_batch_seq=128,
          wo_tile_dlhs_embed_dim=512,
          wo_tile_dlhs_mlp_dim=256,
          wo_tile_drhs_batch_seq=128,
          wo_tile_drhs_embed_dim=256,
          wo_tile_drhs_mlp_dim=256,
      )

    # Reference run: dense matmul, no quantization, EP=1, no weight all-gather sharding.
    # shard_embed_moe_on_fsdp stays False here: it requires quantization with fixed or absmax weight
    # calibration, which the unquantized reference does not have.
    cfg_ref = _build_cfg(
        sparse_matmul=False,
        quantization="",
        ici_expert_parallelism=1,
        megablox=False,
        use_tokamax_gmm=False,
        use_gmm_v2=False,
    )
    cache_attr = "_gmm_grad_equivalence_ref_cache"
    ref_cache = getattr(self.__class__, cache_attr, {})
    cache_key = (jax.device_count(), cfg_ref.base_emb_dim, cfg_ref.max_target_length)
    if cache_key not in ref_cache:
      # Use normal distribution to generate realistic variances and negative
      # values so quantization scale != 1.0, catching scale-dropping bugs.
      hidden_states = jax.random.normal(
          rng_hidden_states,
          (
              int(cfg_ref.per_device_batch_size) * jax.device_count(),
              cfg_ref.max_target_length,
              cfg_ref.base_emb_dim,
          ),
          dtype=cfg_ref.dtype,
      )
      tree_ref, variables_ref = self._run_moe_loss_and_grad(cfg_ref, rng_model, hidden_states, return_variables=True)
      ref_cache[cache_key] = (hidden_states, jax.device_get(tree_ref), variables_ref)
      setattr(self.__class__, cache_attr, ref_cache)
    hidden_states, tree_ref, variables_ref = ref_cache[cache_key]

    # Target run: custom configuration (sparse, GMM, EP, quantization)
    cfg_tgt = _build_cfg(
        sparse_matmul=True,
        quantization=quantization,
        ici_expert_parallelism=ici_expert_parallelism,
        megablox=True,
        use_tokamax_gmm=use_tokamax_gmm,
        use_gmm_v2=use_gmm_v2,
        shard_embed_moe_on_fsdp=shard_embed_moe_on_fsdp,
    )
    reuse_vars = variables_ref if (ici_expert_parallelism == 1 and not shard_embed_moe_on_fsdp) else None
    tree_tgt = self._run_moe_loss_and_grad(
        cfg_tgt,
        rng_model,
        hidden_states,
        variables=reuse_vars,
        compiler_options=self._gmm_v2_ep_compiler_options(cfg_tgt),
    )

    compare_tree(tree_ref, tree_tgt, 0.22 if quantization else 0.012)

  def test_gmm_v2_ep_compiler_options(self):
    """Verifies TPU7x libtpu < 0.0.52 compiler_options gating for quantized gmm_v2 EP."""
    expected = {"xla_tpu_offload_all_supported_gathers_to_sparsecore": True}
    base_cfg = SimpleNamespace(ici_expert_parallelism=4, quantization="fp8_full", use_gmm_v2=True)
    tpu7x = [SimpleNamespace(device_kind="TPU7x")]

    with mock.patch.object(jax, "devices", return_value=tpu7x):
      for version in ("0.0.51", "0.0.52.dev20261025"):
        with mock.patch.object(importlib.metadata, "version", return_value=version):
          self.assertEqual(self._gmm_v2_ep_compiler_options(base_cfg), expected)

      for version in ("0.0.52", "0.0.55", "invalid"):
        with mock.patch.object(importlib.metadata, "version", return_value=version):
          self.assertIsNone(self._gmm_v2_ep_compiler_options(base_cfg))

      with mock.patch.object(
          importlib.metadata,
          "version",
          side_effect=importlib.metadata.PackageNotFoundError("libtpu"),
      ):
        self.assertIsNone(self._gmm_v2_ep_compiler_options(base_cfg))

      for overrides in (
          {"ici_expert_parallelism": 1},
          {"quantization": ""},
          {"use_gmm_v2": False},
      ):
        cfg = SimpleNamespace(**{**vars(base_cfg), **overrides})
        with mock.patch.object(importlib.metadata, "version", return_value="0.0.51"):
          self.assertIsNone(self._gmm_v2_ep_compiler_options(cfg))

    with (
        mock.patch.object(jax, "devices", return_value=[SimpleNamespace(device_kind="TPU v6 lite")]),
        mock.patch.object(importlib.metadata, "version", return_value="0.0.51"),
    ):
      self.assertIsNone(self._gmm_v2_ep_compiler_options(base_cfg))

  def _run_moe_quantize_token_all_gather(
      self,
      sort_mode: str,
      calibration_method: str,
  ):
    """Tests numerical equivalence of MoeBlock with moe_quantize_token_all_gather (fixed & absmax)."""
    if calibration_method.startswith("fixed") and pltpu.get_tpu_info().fp8_ops_per_second == 0:
      self.skipTest("A fixed act scale in gmm_v2 needs fp8 matmul hardware.")
    ici_expert_parallelism = 4
    use_ragged_sort = sort_mode != "default_sort"
    use_tc_3d = sort_mode.startswith("tc_ragged_sort_3d")
    truncated = sort_mode == "ragged_sort_truncated" or use_tc_3d
    ragged_buffer_factor = 0.75 if truncated else -1.0
    seq_len = 128 if truncated else 64
    is_tpu7x = jax.devices()[0].device_kind == "TPU7x"
    # TensorCore 3D sort and TPU7x SparseCore only need emb_dim=1024; v6e SparseCore needs >= 2048.
    emb_dim = 1024 if (use_tc_3d or (use_ragged_sort and is_tpu7x)) else (2048 if use_ragged_sort else 512)
    rng_model, rng_hidden_states = jax.random.split(jax.random.PRNGKey(42))

    def _build_cfg(moe_quantize_token_all_gather: bool):
      extra_kwargs = {}
      if use_tc_3d:
        extra_kwargs = {
            "moe_tc_ragged_sort": True,
            "moe_tc_ragged_3d_gmm": True,
            "moe_tc_ragged_3d_dispatch": True,
            # The unwindowed variant exercises the `start=tc_routing.start` scale-window branch.
            "moe_tc_window_routing": sort_mode != "tc_ragged_sort_3d_unwindowed",
            "moe_accumulate_wi_dlhs": True,
            "moe_tc_ragged_gather_block_size": 128,
            "moe_tc_ragged_reduce_block_size": 128,
            "moe_pin_sparse_core_all_gathers": True,
        }
      return pyconfig.initialize(
          [None, get_test_config_path()],
          run_name="moe_quantize_token_all_gather_test",
          enable_checkpointing=False,
          model_name="qwen3-30b-a3b",
          num_experts=8,
          num_experts_per_tok=2,
          override_model_config=True,
          base_emb_dim=emb_dim,
          base_mlp_dim=256,
          base_moe_mlp_dim=256,
          weight_dtype="float32",
          dtype="bfloat16",
          per_device_batch_size=1,
          max_target_length=seq_len,
          float32_gate_logits=True,
          quantize_router_proj=False,
          ici_expert_parallelism=ici_expert_parallelism,
          sparse_matmul=True,
          megablox=False,
          use_tokamax_gmm=True,
          use_gmm_v2=True,
          use_ring_of_experts=True,
          use_ragged_sort=use_ragged_sort,
          ragged_buffer_factor=ragged_buffer_factor,
          mlp_bias=not use_tc_3d,
          moe_quantize_token_all_gather=moe_quantize_token_all_gather,
          quantization="fp8_full",
          use_qwix_quantization=True,
          weight_quantization_calibration_method=calibration_method,
          act_quantization_calibration_method=calibration_method,
          bwd_quantization_calibration_method="absmax",
          **_GMM_V2_SMALL_MLP_TILES,
          wi_tile_fwd_batch_seq=128,
          wi_tile_dlhs_batch_seq=128,
          wi_tile_dlhs_embed_dim=256,
          wi_tile_drhs_batch_seq=128,
          wo_tile_fwd_batch_seq=128,
          wo_tile_fwd_embed_dim=256,
          wo_tile_dlhs_batch_seq=128,
          wo_tile_drhs_batch_seq=128,
          **extra_kwargs,
      )

    # tc_ragged_sort_3d and tc_ragged_sort_3d_unwindowed differ only in moe_tc_window_routing,
    # which is bit-identical when moe_quantize_token_all_gather=False, so cache only the shared TC-3D reference
    # (non-TC modes have unique keys and should not retain device buffers in HBM across tests).
    cache_attr = "_quantize_token_ag_ref_cache"
    ref_cache = getattr(self.__class__, cache_attr, {}) if use_tc_3d else None
    cache_key = (jax.device_count(), calibration_method, emb_dim, seq_len) if use_tc_3d else None
    if ref_cache is not None and cache_key in ref_cache:
      hidden_states, tree_ref, variables_ref = ref_cache[cache_key]
    else:
      cfg_ref = _build_cfg(moe_quantize_token_all_gather=False)
      hidden_states = jax.random.normal(
          rng_hidden_states,
          (
              int(cfg_ref.per_device_batch_size) * jax.device_count(),
              cfg_ref.max_target_length,
              cfg_ref.base_emb_dim,
          ),
          dtype=cfg_ref.dtype,
      )
      if calibration_method.startswith("absmax"):
        # Spread per-token magnitudes over ~e^(+-4) so that pairing a row with another token's absmax scale
        # gives an O(1) relative error; with uniform N(0, 1) tokens all absmax scales are within ~10%.
        token_gain = jnp.exp(2.0 * jax.random.normal(jax.random.PRNGKey(7), (*hidden_states.shape[:2], 1)))
        hidden_states = (hidden_states.astype(jnp.float32) * token_gain).astype(cfg_ref.dtype)
      tree_ref, variables_ref = self._run_moe_loss_and_grad(cfg_ref, rng_model, hidden_states, return_variables=True)
      if ref_cache is not None:
        tree_ref = jax.device_get(tree_ref)
        ref_cache[cache_key] = (hidden_states, tree_ref, variables_ref)
        setattr(self.__class__, cache_attr, ref_cache)

    cfg_tgt = _build_cfg(moe_quantize_token_all_gather=True)
    tree_tgt = self._run_moe_loss_and_grad(cfg_tgt, rng_model, hidden_states, variables=variables_ref)

    compare_tree(tree_ref, tree_tgt, relative_norm_diff_threshold=0.22)

  @parameterized.named_parameters(
      {
          "testcase_name": f"{sort_name}_{cal_name}",
          "sort_mode": sort_name,
          "calibration_method": cal_val,
      }
      for sort_name, cal_name, cal_val in [
          ("default_sort", "absmax", "absmax"),
          ("ragged_sort_full", "absmax", "absmax"),
          ("ragged_sort_truncated", "fixed", "fixed,-224,224"),
          ("ragged_sort_truncated", "absmax", "absmax"),
          ("tc_ragged_sort_3d", "fixed", "fixed,-224,224"),
          ("tc_ragged_sort_3d", "absmax", "absmax"),
          ("tc_ragged_sort_3d_unwindowed", "absmax", "absmax"),
      ]
  )
  @pytest.mark.tpu_only
  def test_moe_quantize_token_all_gather(
      self,
      sort_mode: str,
      calibration_method: str,
  ):
    """Tests numerical equivalence of MoeBlock with moe_quantize_token_all_gather (fixed & absmax)."""
    self._run_moe_quantize_token_all_gather(sort_mode, calibration_method)

  @parameterized.named_parameters(
      {
          "testcase_name": f"{sort_name}_fixed",
          "sort_mode": sort_name,
          "calibration_method": "fixed,-224,224",
      }
      for sort_name in [
          "default_sort",
          "ragged_sort_full",
          "tc_ragged_sort_3d_unwindowed",
      ]
  )
  @pytest.mark.tpu_only
  # PR coverage: `test_moe_quantize_token_all_gather` covers all 5 sort modes with per-token `absmax`
  # scales (including `_window_token_scale`) plus `fixed` scalar calibration on both SparseCore and TC-3D.
  @pytest.mark.scheduled_only
  def test_moe_quantize_token_all_gather_scheduled(
      self,
      sort_mode: str,
      calibration_method: str,
  ):
    """Scheduled scalar-fixed sort-mode siblings of `test_moe_quantize_token_all_gather`."""
    self._run_moe_quantize_token_all_gather(sort_mode, calibration_method)

  def test_ste_quantize_tokens_absmax_grad(self):
    """Verifies _ste_quantize_tokens recovers exact STE gradients on argmax, large-magnitude, tiny, and zero rows."""
    x = jnp.array(
        [
            [[1.0, -4.0, 2.0, 0.5], [0.0, 0.0, 0.0, 0.0]],
            [[600.0, -10.0, 3.0, 1.0], [0.25, -0.5, 1.0, -2.0]],
        ],
        dtype=jnp.bfloat16,
    )
    upstream = jnp.array(
        [
            [[2.0, 3.0, -1.5, 0.25], [1.0, -2.0, 0.5, 4.0]],
            [[0.5, -1.0, 2.0, -0.25], [1e-4, -2e-4, 3e-4, -4e-4]],
        ],
        dtype=jnp.bfloat16,
    )

    @jax.custom_vjp
    def mock_gmm_consumer(qa):
      return jnp.sum(qa.qvalue.astype(jnp.float32) * qa.scale.astype(jnp.float32))

    def mock_gmm_consumer_fwd(qa):
      return mock_gmm_consumer(qa), qa

    def mock_gmm_consumer_bwd(residual_qa, g):
      # Mirrors ops.gmm backward: full-precision dlhs scaled by residual_lhs.scale, zero scale cotangent.
      dlhs = (g * upstream.astype(jnp.float32) * residual_qa.scale.astype(jnp.float32)).astype(jnp.bfloat16)
      return (
          qpl.QArray(
              qvalue=dlhs,
              scale=jnp.zeros_like(residual_qa.scale),
              zero_point=None,
              qtype=residual_qa.qtype,
          ),
      )

    mock_gmm_consumer.defvjp(mock_gmm_consumer_fwd, mock_gmm_consumer_bwd)

    def loss_fn(inp):
      qa = moe._ste_quantize_tokens(inp, jnp.float8_e4m3fn, (0, 1), "absmax")  # pylint: disable=protected-access
      self.assertEqual(qa.scale.shape, (2, 2, 1))
      return mock_gmm_consumer(qa)

    grad_x = jax.grad(loss_fn)(x)
    self.assertEqual(grad_x.dtype, x.dtype)
    np.testing.assert_allclose(
        np.asarray(grad_x, dtype=np.float32),
        np.asarray(upstream, dtype=np.float32),
        rtol=2e-2,
        atol=1e-6,
    )

  @parameterized.named_parameters(
      {"testcase_name": "rowwise", "bwd_method": "rowwise"},
      {"testcase_name": "fixed", "bwd_method": "fixed,0.01"},
  )
  @pytest.mark.tpu_only
  def test_moe_quantize_combine_bwd_method(
      self,
      bwd_method: str,
  ):
    """Tests numerical equivalence of MoeBlock with moe_quantize_combine_bwd_method."""
    ici_expert_parallelism = 4
    calibration_method = "fixed,-224,224"
    rng_model, rng_hidden_states = jax.random.split(jax.random.PRNGKey(42))

    def _build_cfg(bwd_method_val: str):
      return pyconfig.initialize(
          [None, get_test_config_path()],
          run_name="moe_quantize_combine_bwd_test",
          enable_checkpointing=False,
          model_name="qwen3-30b-a3b",
          num_experts=8,
          num_experts_per_tok=2,
          override_model_config=True,
          base_emb_dim=2048,
          base_mlp_dim=256,
          base_moe_mlp_dim=256,
          **_GMM_V2_SMALL_MLP_TILES,
          weight_dtype="float32",
          dtype="bfloat16",
          per_device_batch_size=1,
          max_target_length=64,
          float32_gate_logits=True,
          quantize_router_proj=False,
          ici_expert_parallelism=ici_expert_parallelism,
          sparse_matmul=True,
          megablox=False,
          use_tokamax_gmm=True,
          use_gmm_v2=True,
          use_ring_of_experts=True,
          use_ragged_sort=True,
          mlp_bias=True,
          moe_quantize_combine_bwd_method=bwd_method_val,
          quantization="fp8_full",
          use_qwix_quantization=True,
          weight_quantization_calibration_method=calibration_method,
          act_quantization_calibration_method=calibration_method,
          bwd_quantization_calibration_method="absmax",
          wi_tile_fwd_batch_seq=128,
          wi_tile_dlhs_batch_seq=128,
          wi_tile_dlhs_embed_dim=256,
          wi_tile_drhs_batch_seq=128,
          wo_tile_fwd_batch_seq=128,
          wo_tile_fwd_embed_dim=256,
          wo_tile_dlhs_batch_seq=128,
          wo_tile_drhs_batch_seq=128,
      )

    cfg_ref = _build_cfg(bwd_method_val="")
    cache_attr = "_quantize_combine_bwd_ref_cache"
    ref_cache = getattr(self.__class__, cache_attr, {})
    cache_key = (jax.device_count(), cfg_ref.base_emb_dim, cfg_ref.max_target_length)
    if cache_key not in ref_cache:
      hidden_states = jax.random.normal(
          rng_hidden_states,
          (
              int(cfg_ref.per_device_batch_size) * jax.device_count(),
              cfg_ref.max_target_length,
              cfg_ref.base_emb_dim,
          ),
          dtype=cfg_ref.dtype,
      )
      tree_ref, variables_ref = self._run_moe_loss_and_grad(cfg_ref, rng_model, hidden_states, return_variables=True)
      ref_cache[cache_key] = (hidden_states, jax.device_get(tree_ref), variables_ref)
      setattr(self.__class__, cache_attr, ref_cache)
    hidden_states, tree_ref, variables_ref = ref_cache[cache_key]

    cfg_tgt = _build_cfg(bwd_method)
    tree_tgt = self._run_moe_loss_and_grad(cfg_tgt, rng_model, hidden_states, variables=variables_ref)

    compare_tree(tree_ref, tree_tgt, relative_norm_diff_threshold=0.25)


class TcRaggedSortConfigTest(parameterized.TestCase):
  """moe_tc_ragged_sort is rejected unless it can run (truncated-buffer ring-of-experts ragged sort)."""

  _CONFIG = {
      "run_name": "tc_ragged_sort_config_test",
      "num_experts": 8,
      "base_mlp_dim": 64,
      "base_moe_mlp_dim": 64,
      "override_logical_axis_rules": True,
      "ici_expert_parallelism": 2,
      "use_ring_of_experts": True,
      "use_ragged_sort": True,
      "ragged_buffer_factor": 1.5,
  }

  def test_accepts_ring_of_experts_ragged_sort(self):
    self.assertTrue(maxtext_types.MaxTextConfig(**self._CONFIG, moe_tc_ragged_sort=True).moe_tc_ragged_sort)

  @parameterized.named_parameters(
      ("no_ring_of_experts", {"use_ring_of_experts": False}, "requires use_ring_of_experts=True"),
      # ragged_buffer_factor > 0 already requires use_ragged_sort elsewhere.
      ("no_ragged_sort", {"use_ragged_sort": False, "ragged_buffer_factor": -1.0}, "requires use_ragged_sort=True"),
      ("dropless_buffer", {"ragged_buffer_factor": -1.0}, "requires ragged_buffer_factor > 0.0"),
  )
  def test_rejects_unsupported(self, overrides, msg):
    with self.assertRaisesRegex(ValueError, re.escape("moe_tc_ragged_sort=True " + msg)):
      maxtext_types.MaxTextConfig(**{**self._CONFIG, **overrides}, moe_tc_ragged_sort=True)

  _CONFIG_3D = {**_CONFIG, "moe_tc_ragged_sort": True, "use_tokamax_gmm": True, "use_gmm_v2": True}

  def test_accepts_3d_gmm(self):
    self.assertTrue(maxtext_types.MaxTextConfig(**self._CONFIG_3D, moe_tc_ragged_3d_gmm=True).moe_tc_ragged_3d_gmm)

  def test_accepts_3d_gmm_with_gmm_options(self):
    cfg = maxtext_types.MaxTextConfig(
        **self._CONFIG_3D,
        moe_tc_ragged_3d_gmm=True,
        moe_accumulate_wi_dlhs=True,
        moe_accumulate_chunk_wgrad=True,
        moe_gmm_v2_dlhs_transpose_rhs=True,
    )
    self.assertTrue(cfg.moe_tc_ragged_3d_gmm)

  @parameterized.named_parameters(
      ("no_gmm_v2", {"use_gmm_v2": False}, "requires use_tokamax_gmm=True and use_gmm_v2=True"),
      ("mlp_bias", {"mlp_bias": True}, "does not support: mlp_bias"),
      ("emb_chunks", {"num_moe_emb_chunks": 2}, "does not support: num_moe_emb_chunks > 0"),
  )
  def test_3d_gmm_rejects_unsupported(self, overrides, msg):
    with self.assertRaisesRegex(ValueError, re.escape("moe_tc_ragged_3d_gmm=True " + msg)):
      maxtext_types.MaxTextConfig(**{**self._CONFIG_3D, **overrides}, moe_tc_ragged_3d_gmm=True)

  _BWD_PREQUANT_FP8 = {
      "moe_tc_ragged_3d_gmm": True,
      "moe_tc_ragged_3d_dispatch": True,
      "moe_tc_ragged_weights_on_activation": True,
      "moe_bwd_prequant_before_unsort": True,
      "quantization": "fp8_full",
      "use_qwix_quantization": True,
      "quantize_router_proj": False,
      "weight_quantization_calibration_method": "fixed,-224,224",
      "act_quantization_calibration_method": "fixed,-224,224",
      "bwd_quantization_calibration_method": "fixed,-224,224",
  }

  @parameterized.parameters(False, True)
  def test_bwd_prequant_accepts_fixed_calibration(self, combine):
    cfg = maxtext_types.MaxTextConfig(**self._CONFIG_3D, **self._BWD_PREQUANT_FP8, moe_combine_bwd_direct_qarray=combine)
    self.assertTrue(cfg.moe_bwd_prequant_before_unsort)

  @parameterized.product(name=["weight", "act", "bwd"], combine=[False, True])
  def test_bwd_prequant_rejects_dynamic_calibration(self, name, combine):
    overrides = {
        **self._BWD_PREQUANT_FP8,
        "moe_combine_bwd_direct_qarray": combine,
        f"{name}_quantization_calibration_method": "absmax",
    }
    with self.assertRaisesRegex(ValueError, re.escape(f"got {name}_quantization_calibration_method='absmax'")):
      maxtext_types.MaxTextConfig(**self._CONFIG_3D, **overrides)

  def test_bwd_prequant_without_quantization_skips_calibration_check(self):
    overrides = {**self._BWD_PREQUANT_FP8, "quantization": "", "act_quantization_calibration_method": "absmax"}
    self.assertTrue(maxtext_types.MaxTextConfig(**self._CONFIG_3D, **overrides).moe_bwd_prequant_before_unsort)

  def test_combine_bwd_direct_qarray_rejects_combine_bwd_method(self):
    with self.assertRaisesRegex(ValueError, re.escape("moe_quantize_combine_bwd_method='rowwise' has no effect")):
      maxtext_types.MaxTextConfig(
          **self._CONFIG_3D,
          moe_tc_ragged_3d_gmm=True,
          moe_tc_ragged_3d_dispatch=True,
          moe_tc_ragged_weights_on_activation=True,
          moe_bwd_prequant_before_unsort=True,
          moe_combine_bwd_direct_qarray=True,
          moe_quantize_combine_bwd_method="rowwise",
      )

  def test_accepts_3d_dispatch(self):
    cfg = maxtext_types.MaxTextConfig(**self._CONFIG_3D, moe_tc_ragged_3d_gmm=True, moe_tc_ragged_3d_dispatch=True)
    self.assertTrue(cfg.moe_tc_ragged_3d_dispatch)

  _DISPATCH_REQUIRES = "moe_tc_ragged_3d_dispatch=True requires moe_tc_ragged_sort=True and moe_tc_ragged_3d_gmm=True"

  @parameterized.named_parameters(
      ("no_3d_gmm", {}, _DISPATCH_REQUIRES),
      ("no_tc_sort", {"moe_tc_ragged_sort": False, "moe_tc_ragged_3d_gmm": True}, _DISPATCH_REQUIRES),
      # The 3D gmm requirements (here mlp_bias) apply to the 3D dispatch too.
      (
          "mlp_bias",
          {"moe_tc_ragged_3d_gmm": True, "mlp_bias": True},
          "moe_tc_ragged_3d_gmm=True does not support: mlp_bias",
      ),
  )
  def test_3d_dispatch_rejects_unsupported(self, overrides, msg):
    with self.assertRaisesRegex(ValueError, re.escape(msg)):
      maxtext_types.MaxTextConfig(**{**self._CONFIG_3D, **overrides}, moe_tc_ragged_3d_dispatch=True)

  @parameterized.named_parameters(("device", "device"), ("offload", "offload"))
  def test_accepts_routing_weights(self, location):
    cfg = maxtext_types.MaxTextConfig(
        **self._CONFIG_3D, moe_tc_ragged_weights_on_activation=True, moe_tc_routing_checkpoint=location
    )
    self.assertEqual(cfg.moe_tc_routing_checkpoint, location)

  def test_window_routing_requires_tc_ragged_sort(self):
    msg = "moe_tc_window_routing=True requires moe_tc_ragged_sort=True."
    with self.assertRaisesRegex(ValueError, re.escape(msg)):
      maxtext_types.MaxTextConfig(**{**self._CONFIG_3D, "moe_tc_ragged_sort": False}, moe_tc_window_routing=True)

  @parameterized.named_parameters(
      ("no_weights_on_activation", {}),
      ("no_tc_sort", {"moe_tc_ragged_sort": False, "moe_tc_ragged_weights_on_activation": True}),
  )
  def test_routing_weights_rejects_unsupported(self, overrides):
    msg = "moe_tc_routing_checkpoint=device requires moe_tc_ragged_sort=True and moe_tc_ragged_weights_on_activation=True"
    with self.assertRaisesRegex(ValueError, re.escape(msg)):
      maxtext_types.MaxTextConfig(**{**self._CONFIG_3D, **overrides}, moe_tc_routing_checkpoint="device")


class TpAsEpConfigTest(parameterized.TestCase):
  """custom_mesh_and_rule=tp-as-ep is rejected for settings that ignore or override its shardings."""

  _CONFIG = {
      "run_name": "tp_as_ep_config_test",
      "custom_mesh_and_rule": "tp-as-ep",
      "num_experts": 8,
      "base_mlp_dim": 64,
      "base_moe_mlp_dim": 64,
      "sparse_matmul": True,
      "ici_expert_parallelism": 2,
      "ici_tensor_parallelism": 2,
  }

  def test_accepts_tp_as_ep(self):
    self.assertEqual(maxtext_types.MaxTextConfig(**self._CONFIG).custom_mesh_and_rule, maxtext_types.CustomRule.TP_AS_EP)

  @parameterized.named_parameters(
      ("dense_matmul", {"sparse_matmul": False, "megablox": False}, "requires sparse_matmul=True"),
      ("no_tensor_parallelism", {"ici_tensor_parallelism": 1}, "requires tensor parallelism > 1"),
      ("shard_exp_on_fsdp", {"shard_exp_on_fsdp": True}, "is not compatible with shard_exp_on_fsdp=True"),
      ("mlp_bias", {"mlp_bias": True}, "is not compatible with mlp_bias=True"),
      ("use_2d_fsdp_sharding", {"use_2d_fsdp_sharding": True}, "is not compatible with use_2d_fsdp_sharding=True"),
      (
          "use_batch_split_schedule",
          {"use_batch_split_schedule": True},
          "is not compatible with use_batch_split_schedule=True",
      ),
      ("vllm_attention", {"attention": "vllm_rpa"}, "is not supported with vLLM attention"),
      ("indivisible_experts", {"num_experts": 6}, "needs num_experts (6) divisible by expert*tensor parallelism (4)"),
  )
  def test_rejects_unsupported(self, overrides, msg):
    with self.assertRaisesRegex(ValueError, re.escape("custom_mesh_and_rule=tp-as-ep " + msg)):
      maxtext_types.MaxTextConfig(**{**self._CONFIG, **overrides})


class GetRaggedBufferFactorTest(parameterized.TestCase):
  """Tests that RoutedMoE.get_ragged_buffer_factor picks eval_ragged_buffer_factor only under eval axis rules."""

  TRAIN_RULES = (("activation_batch", ("data", "fsdp")),)
  EVAL_RULES = (("activation_batch", ("data",)),)

  def _factor(self, eval_ragged_buffer_factor, eval_rules, active_rules):
    config = SimpleNamespace(
        ragged_buffer_factor=1.5,
        eval_ragged_buffer_factor=eval_ragged_buffer_factor,
        logical_axis_rules=self.TRAIN_RULES,
        logical_axis_rules_for_eval=eval_rules,
    )
    with nn_partitioning.axis_rules(active_rules):
      return moe.RoutedMoE.get_ragged_buffer_factor(SimpleNamespace(config=config))

  @parameterized.named_parameters(
      ("eval_rules_with_override", 3.0, EVAL_RULES, EVAL_RULES, 3.0),
      ("eval_rules_worst_case", -1.0, EVAL_RULES, EVAL_RULES, -1.0),
  )
  def test_get_ragged_buffer_factor(self, eval_factor, eval_rules, active_rules, expected):
    self.assertEqual(self._factor(eval_factor, eval_rules, active_rules), expected)

  @parameterized.named_parameters(
      ("train_rules", TRAIN_RULES, 4.0),
      ("eval_rules", EVAL_RULES, 4.0),
  )
  def test_graphdef_override_wins(self, active_rules, expected):
    # A per-graphdef ragged_buffer_factor_override > 0 (first-phase or eval graphdef) wins over both
    # ragged_buffer_factor and eval_ragged_buffer_factor; an override <= 0 is ignored.
    config = SimpleNamespace(
        ragged_buffer_factor=1.5,
        eval_ragged_buffer_factor=-1.0,
        logical_axis_rules=self.TRAIN_RULES,
        logical_axis_rules_for_eval=self.EVAL_RULES,
    )
    with nn_partitioning.axis_rules(active_rules):
      self.assertEqual(
          moe.RoutedMoE.get_ragged_buffer_factor(SimpleNamespace(config=config, ragged_buffer_factor_override=4.0)),
          expected,
      )
      unset = moe.RoutedMoE.get_ragged_buffer_factor(SimpleNamespace(config=config, ragged_buffer_factor_override=0.0))
    self.assertEqual(unset, 1.5 if active_rules == self.TRAIN_RULES else -1.0)


class DroplessFallbackNumChunksTest(parameterized.TestCase):
  """Tests RoutedMoE.get_dropless_fallback_num_chunks sizing of the in-layer dropless branch."""

  def _chunks(self, ep, factor, seq_len, n_chunks=1, num_experts=256, top_k=8):
    config = SimpleNamespace(num_experts=num_experts)
    module = SimpleNamespace(
        config=config,
        num_experts_per_tok=top_k,
        get_expert_parallelism_size=lambda: ep,
        get_ragged_buffer_factor=lambda: factor,
    )
    return moe.RoutedMoE.get_dropless_fallback_num_chunks(module, seq_len, n_chunks)

  @parameterized.named_parameters(
      # Dropless buffer = EP * balanced -> EP / factor chunks.
      ("dsv3_ep16_factor4", 16, 4.0, 4096, 1, 4),
      ("dsv3_ep32_factor4", 32, 4.0, 4096, 1, 8),
      # EP > E/top_k: the dropless buffer is still EP (not min(EP, E/top_k) = 32) times balanced.
      ("dsv3_ep64_factor4", 64, 4.0, 4096, 1, 16),
      # Fast path already chunked 2x -> fallback needs 2x more chunks.
      ("fast_path_chunked", 32, 4.0, 4096, 2, 16),
      # Target 32/3 -> 11 does not divide 4096; the next divisor is 16.
      ("rounds_up_to_divisor", 32, 3.0, 4096, 1, 16),
      # Buffer already >= worst case: overflow is impossible, no fallback branch.
      ("buffer_covers_worst_case", 4, 4.0, 4096, 1, None),
  )
  def test_num_chunks(self, ep, factor, seq_len, n_chunks, expected):
    self.assertEqual(self._chunks(ep, factor, seq_len, n_chunks), expected)


class GetEinsumTest(parameterized.TestCase):
  """Tests for the quantized einsums RoutedMoE.get_einsum hands to dense_matmul."""

  def _make_moe(self, quant):
    """Builds a small RoutedMoE on the dense_matmul path with the given quantization."""
    cfg = pyconfig.initialize(
        [None, get_test_config_path()],
        run_name="get_einsum_test",
        enable_checkpointing=False,
        decoder_block="mixtral",
        num_experts=4,
        num_experts_per_tok=2,
        base_emb_dim=64,
        base_mlp_dim=32,
        base_moe_mlp_dim=32,
        dtype="float32",
        weight_dtype="float32",
        megablox=False,
        sparse_matmul=False,
        max_target_length=8,
        per_device_batch_size=1,
    )
    devices_array = maxtext_utils.create_device_mesh(cfg)
    return moe.RoutedMoE(
        config=cfg,
        num_experts=cfg.num_experts,
        num_experts_per_tok=cfg.num_experts_per_tok,
        mesh=Mesh(devices_array, cfg.mesh_axes),
        kernel_init=nd_dense_init(1.0, "fan_in", "truncated_normal"),
        kernel_axes=("embed", "mlp"),
        dtype=jnp.float32,
        quant=quant,
        rngs=nnx.Rngs(0),
    )

  def _quantization(self, quantization):
    """Returns the quantization object the config string maps to."""
    return configure_quantization(
        pyconfig.initialize(
            [None, get_test_config_path()],
            enable_checkpointing=False,
            quantization=quantization,
        )
    )

  def test_fp8_einsum_is_bound(self):
    model = self._make_moe(Fp8Quantization())
    einsum_fn = model.get_einsum(einsum_name=moe.WI_0)
    result = einsum_fn("ab,bc->ac", jnp.ones((2, 3)), jnp.ones((3, 4)))
    self.assertEqual(result.shape, (2, 4))

  def test_aqt_einsum_is_bound(self):
    model = self._make_moe(self._quantization("int8"))
    self.assertIsNone(model.quant_einsums)
    einsum_fn = model.get_einsum(einsum_name=moe.WI_0)
    result = einsum_fn("ab,bc->ac", jnp.ones((2, 3)), jnp.ones((3, 4)))
    self.assertEqual(result.shape, (2, 4))

  def test_unregistered_quant_einsum_name_raises(self):
    model = self._make_moe(Fp8Quantization())
    einsum_fn = model.get_einsum(einsum_name="not_registered")
    with self.assertRaises(ValueError) as ctx:
      einsum_fn("ab,bc->ac", jnp.ones((2, 3)), jnp.ones((3, 4)))
    self.assertIn("not_registered", str(ctx.exception))
    self.assertIn("Available names", str(ctx.exception))

  @parameterized.named_parameters(
      ("fp8", "fp8", jnp.float8_e4m3fn),
      ("nanoo_fp8", "nanoo_fp8", jnp.float8_e4m3fnuz),
  )
  def test_fp8_einsum_quantizes_both_operands(self, quantization, e4m3_dtype):
    """The bridged einsum is the plain one with both operands cast to the scheme's e4m3."""
    model = self._make_moe(self._quantization(quantization))
    lhs = jax.random.normal(jax.random.PRNGKey(0), (4, 16), dtype=jnp.float32)
    rhs = jax.random.normal(jax.random.PRNGKey(1), (16, 8), dtype=jnp.float32)

    actual = model.get_einsum(einsum_name=moe.WI_0)("ab,bc->ac", lhs, rhs)

    # The scaling factors start at 1 and are only updated on the backward pass, so a forward
    # call on a freshly built layer quantizes by a plain cast.
    quantized = jnp.einsum(
        "ab,bc->ac", lhs.astype(e4m3_dtype).astype(jnp.float32), rhs.astype(e4m3_dtype).astype(jnp.float32)
    )
    np.testing.assert_array_equal(np.asarray(actual), np.asarray(quantized))
    self.assertFalse(np.array_equal(np.asarray(actual), np.asarray(jnp.einsum("ab,bc->ac", lhs, rhs))))

  @parameterized.named_parameters(("fp8", "fp8"), ("nanoo_fp8", "nanoo_fp8"))
  def test_quantized_dense_matmul_tracks_unquantized(self, quantization):
    """A quantized MoE layer follows the same layer run unquantized, to within e4m3."""
    reference = self._make_moe(None)
    model = self._make_moe(self._quantization(quantization))
    copy_weights(reference, model)

    inputs = jax.random.normal(jax.random.PRNGKey(42), (1, 8, reference.config.base_emb_dim), dtype=jnp.float32)
    expected, _, _ = reference(inputs)
    actual, _, _ = model(inputs)

    self.assertTrue(np.isfinite(actual).all())
    # e4m3 keeps three mantissa bits, and the layer is quantized at each of wi_0, wi_1 and wo,
    # so the agreement is loose; it is the same threshold the qwix MoE test above uses.
    relative_error = np.linalg.norm(actual - expected) / np.linalg.norm(expected)
    self.assertLess(relative_error, 0.22)
    self.assertFalse(np.allclose(actual, expected))


class SparseMatmulQuantizationTest(parameterized.TestCase):
  """The dtypes RoutedMoE hands the grouped matmul on the sparse_matmul path."""

  @parameterized.named_parameters(
      ("fp8", "fp8", False, jnp.float8_e4m3fn),
      ("nanoo_fp8", "nanoo_fp8", False, jnp.float8_e4m3fnuz),
      ("int8", "int8", False, jnp.int8),
      ("unquantized", "", False, None),
      # Under qwix a non-fp8_full scheme declares no gmm rule, so the gmm is left alone.
      ("fp8_under_qwix", "fp8", True, None),
      ("int8_under_qwix", "int8", True, None),
  )
  def test_gmm_quantize_dtypes(self, quantization, use_qwix_quantization, expected_dtype):
    cfg = pyconfig.initialize(
        [None, get_test_config_path()],
        run_name="sparse_matmul_quantization_test",
        enable_checkpointing=False,
        decoder_block="mixtral",
        num_experts=4,
        num_experts_per_tok=2,
        base_emb_dim=64,
        base_mlp_dim=32,
        base_moe_mlp_dim=32,
        dtype="float32",
        weight_dtype="float32",
        sparse_matmul=True,
        megablox=True,
        max_target_length=8,
        per_device_batch_size=1,
        quantization=quantization,
        use_qwix_quantization=use_qwix_quantization,
    )
    devices_array = maxtext_utils.create_device_mesh(cfg)
    model = moe.RoutedMoE(
        config=cfg,
        num_experts=cfg.num_experts,
        num_experts_per_tok=cfg.num_experts_per_tok,
        mesh=Mesh(devices_array, cfg.mesh_axes),
        kernel_init=nd_dense_init(1.0, "fan_in", "truncated_normal"),
        kernel_axes=("embed", "mlp"),
        dtype=jnp.float32,
        quant=configure_quantization(cfg),
        rngs=nnx.Rngs(0),
    )

    calls = []

    def record_gmm(**kwargs):
      calls.append(kwargs)
      return jnp.zeros((kwargs["lhs"].shape[0], kwargs["rhs"].shape[-1]), dtype=kwargs["preferred_element_type"])

    inputs = jax.random.normal(jax.random.PRNGKey(0), (1, 8, cfg.base_emb_dim), dtype=jnp.float32)
    with mock.patch.object(moe.mblx, "gmm", record_gmm):
      with nn_partitioning.axis_rules(cfg.logical_axis_rules):
        model(inputs)

    self.assertNotEmpty(calls)
    for kwargs in calls:
      self.assertEqual(kwargs["lhs_quantize_dtype"], expected_dtype)
      self.assertEqual(kwargs["rhs_quantize_dtype"], expected_dtype)


def make_moe(cfg, mesh, intermediate_dim: int | None = None, weight_quant=None):
  if intermediate_dim is None:
    intermediate_dim = cfg.mlp_dim if cfg.override_model_config else 2048
  return moe.RoutedMoE(
      config=cfg,
      num_experts=cfg.num_experts,
      num_experts_per_tok=cfg.num_experts_per_tok,
      mesh=mesh,
      kernel_init=nd_dense_init(1.0, "fan_in", "truncated_normal"),
      kernel_axes=("embed", "mlp"),
      intermediate_dim=intermediate_dim,
      weight_dtype=cfg.weight_dtype,
      dtype=cfg.dtype,
      weight_quant=weight_quant,
      rngs=nnx.Rngs(params=0),
  )


def copy_weights(src_model, dst_model):
  """Copy wi_0, wi_1, wo, and gate weights from src to dst."""
  dst_model.wi_0 = src_model.wi_0
  dst_model.wi_1 = src_model.wi_1
  dst_model.wo = src_model.wo
  dst_model.gate = src_model.gate


def copy_weights_prefused(src_model, dst_model):
  """Copy weights from a split-weight model into a prefuse_moe_weights=True model.

  Concatenates src wi_0 and wi_1 along the last axis to produce the fused wi.
  """
  wi_fused = jnp.concatenate([src_model.wi_0[...], src_model.wi_1[...]], axis=-1)
  dst_model.wi = nnx.Param(wi_fused)
  dst_model.wo = src_model.wo
  dst_model.gate = src_model.gate


@pytest.mark.tpu_only
@pytest.mark.post_training
class FusedMoeTPUTest(unittest.TestCase):
  """Tests for fused_moe_matmul (vllm_rpa path) in RoutedMoE."""

  _B = 1  # per-device batch size
  _S = 16  # sequence length

  @classmethod
  def tearDownClass(cls):
    if hasattr(cls, "_fused_moe_cache"):
      delattr(cls, "_fused_moe_cache")
    super().tearDownClass()

  @staticmethod
  def _build_with_weights(cfg, mesh, src_model, *, prefused=False):
    """Builds a RoutedMoE without materializing random weights, copying weights from src_model."""
    model = nnx.eval_shape(lambda: make_moe(cfg, mesh))
    # Remove abstract RNG state left by eval_shape before copying concrete weights from src_model.
    nnx.pop(model, nnx.RngState)
    if prefused:
      copy_weights_prefused(src_model, model)
    else:
      copy_weights(src_model, model)
    return model

  @staticmethod
  def _jit_forward(model, cfg, inputs):
    with nn_partitioning.axis_rules(cfg.logical_axis_rules):
      return nnx.jit(lambda m, x: m(x))(model, inputs)

  @classmethod
  def _get_cache(cls):
    cache = getattr(cls, "_fused_moe_cache", None)
    if cache is None:
      cache = {}
      setattr(cls, "_fused_moe_cache", cache)
    return cache

  def setUp(self):
    super().setUp()
    try:
      import tpu_inference  # pylint: disable=import-outside-toplevel,unused-import
    except ImportError:
      self.skipTest("Fused MoE tests require tpu-inference package to be installed.")
    self.rng = jax.random.PRNGKey(42)

  def _get_base_models(self):
    """Lazily builds and caches read-only (dense_cfg, dense_model, fused_cfg, fused_model, inputs)."""
    cache = self._get_cache()
    key = ("base", jax.device_count())
    if key not in cache:
      # Dense reference config (no vllm, einsum-based)
      dense_cfg = pyconfig.initialize(
          [None, get_test_config_path()],
          run_name="fused_moe_dense_ref",
          enable_checkpointing=False,
          model_name="qwen3-30b-a3b",
          override_model_config=True,
          num_experts=8,
          num_experts_per_tok=2,
          base_emb_dim=1024,
          base_mlp_dim=1024,
          base_moe_mlp_dim=1024,
          norm_topk_prob=False,
          dtype="bfloat16",
          sparse_matmul=False,
          megablox=False,
          ici_expert_parallelism=jax.device_count(),
          log_config=False,
          max_target_length=self._S,
          per_device_batch_size=self._B,
      )
      dense_mesh = Mesh(maxtext_utils.create_device_mesh(dense_cfg), dense_cfg.mesh_axes)
      dense_model = nnx.jit(lambda: make_moe(dense_cfg, dense_mesh))()

      # vllm_rpa fused config
      fused_cfg = pyconfig.initialize(
          [None, get_test_config_path("inference/vllm.yml")],
          run_name="fused_moe_vllm",
          enable_checkpointing=False,
          model_name="qwen3-30b-a3b",
          override_model_config=True,
          num_experts=8,
          num_experts_per_tok=2,
          base_emb_dim=1024,
          base_mlp_dim=1024,
          base_moe_mlp_dim=1024,
          norm_topk_prob=False,
          dtype="bfloat16",
          ici_expert_parallelism=jax.device_count(),
          log_config=False,
          max_target_length=self._S,
          per_device_batch_size=self._B,
      )
      fused_mesh = Mesh(maxtext_utils.create_device_mesh(fused_cfg), fused_cfg.mesh_axes)
      fused_model = self._build_with_weights(fused_cfg, fused_mesh, dense_model)

      inputs = jax.random.normal(self.rng, (self._B, self._S, dense_cfg.base_emb_dim), dtype=jnp.bfloat16)
      cache[key] = (dense_cfg, dense_model, fused_cfg, fused_model, inputs)
    return cache[key]

  def _get_dense_out(self):
    cache = self._get_cache()
    key = ("dense_out", jax.device_count())
    if key not in cache:
      dense_cfg, dense_model, _, _, inputs = self._get_base_models()
      dense_out, _, _ = self._jit_forward(dense_model, dense_cfg, inputs)
      cache[key] = jax.device_get(dense_out)
    return cache[key]

  def _get_fused_res(self):
    cache = self._get_cache()
    key = ("fused_res", jax.device_count())
    if key not in cache:
      _, _, fused_cfg, fused_model, inputs = self._get_base_models()
      fused_out, lb_loss, bias_updates = self._jit_forward(fused_model, fused_cfg, inputs)
      cache[key] = (jax.device_get(fused_out), lb_loss, bias_updates)
    return cache[key]

  def _get_sparse_out(self):
    """Lazily builds and caches the sparse Megablox MoE reference output on host."""
    cache = self._get_cache()
    key = ("sparse_out", jax.device_count())
    if key not in cache:
      _, dense_model, _, _, inputs = self._get_base_models()
      sparse_cfg = pyconfig.initialize(
          [None, get_test_config_path()],
          run_name="fused_moe_sparse_ref",
          enable_checkpointing=False,
          model_name="qwen3-30b-a3b",
          override_model_config=True,
          num_experts=8,
          num_experts_per_tok=2,
          base_emb_dim=1024,
          base_mlp_dim=1024,
          base_moe_mlp_dim=1024,
          norm_topk_prob=False,
          dtype="bfloat16",
          sparse_matmul=True,
          megablox=True,
          ici_expert_parallelism=jax.device_count(),
          log_config=False,
          max_target_length=self._S,
          per_device_batch_size=self._B,
      )
      sparse_mesh = Mesh(maxtext_utils.create_device_mesh(sparse_cfg), sparse_cfg.mesh_axes)
      sparse_model = self._build_with_weights(sparse_cfg, sparse_mesh, dense_model)
      sparse_out, _, _ = self._jit_forward(sparse_model, sparse_cfg, inputs)
      cache[key] = jax.device_get(sparse_out)
    return cache[key]

  def _get_prefused_res(self):
    """Lazily builds and caches the prefused vLLM MoE output and auxiliary losses."""
    cache = self._get_cache()
    key = ("prefused_res", jax.device_count())
    if key not in cache:
      _, dense_model, _, _, inputs = self._get_base_models()
      prefused_cfg = pyconfig.initialize(
          [None, get_test_config_path("inference/vllm.yml")],
          run_name="fused_moe_vllm_prefused",
          enable_checkpointing=False,
          model_name="qwen3-30b-a3b",
          override_model_config=True,
          num_experts=8,
          num_experts_per_tok=2,
          base_emb_dim=1024,
          base_mlp_dim=1024,
          base_moe_mlp_dim=1024,
          norm_topk_prob=False,
          dtype="bfloat16",
          ici_expert_parallelism=jax.device_count(),
          log_config=False,
          prefuse_moe_weights=True,
          max_target_length=self._S,
          per_device_batch_size=self._B,
      )
      prefused_mesh = Mesh(maxtext_utils.create_device_mesh(prefused_cfg), prefused_cfg.mesh_axes)
      prefused_model = self._build_with_weights(prefused_cfg, prefused_mesh, dense_model, prefused=True)
      prefused_out, lb_loss, bias_updates = self._jit_forward(prefused_model, prefused_cfg, inputs)
      cache[key] = (jax.device_get(prefused_out), lb_loss, bias_updates)
    return cache[key]

  def test_fused_vs_dense_softmax(self):
    """fused_moe_matmul agrees with dense_matmul under softmax routing; output is (B, S, D) in cfg.dtype."""
    _, _, fused_cfg, _, _ = self._get_base_models()
    dense_out = self._get_dense_out()
    fused_out, lb_loss, bias_updates = self._get_fused_res()

    self.assertEqual(fused_out.shape, (self._B, self._S, fused_cfg.base_emb_dim))
    self.assertEqual(fused_out.dtype, fused_cfg.dtype)
    np.testing.assert_allclose(
        np.array(dense_out, dtype=np.float32),
        np.array(fused_out, dtype=np.float32),
        rtol=1e-2,
        atol=1e-2,
    )
    self.assertIsNone(lb_loss)
    self.assertIsNone(bias_updates)

  def test_fused_vs_sparse_softmax(self):
    """fused_moe_matmul agrees with sparse_matmul (Megablox) under softmax routing."""
    sparse_out = self._get_sparse_out()
    fused_out, lb_loss, bias_updates = self._get_fused_res()

    np.testing.assert_allclose(
        np.array(sparse_out, dtype=np.float32),
        np.array(fused_out, dtype=np.float32),
        rtol=1e-2,
        atol=1e-2,
    )
    self.assertIsNone(lb_loss)
    self.assertIsNone(bias_updates)

  def test_fused_vs_dense_renormalize(self):
    """fused_moe_matmul agrees with dense_matmul when norm_topk_prob=True."""
    _, dense_model, _, _, inputs = self._get_base_models()
    dense_renorm_cfg = pyconfig.initialize(
        [None, get_test_config_path()],
        run_name="fused_moe_dense_renorm",
        enable_checkpointing=False,
        model_name="qwen3-30b-a3b",
        override_model_config=True,
        num_experts=8,
        num_experts_per_tok=2,
        base_emb_dim=1024,
        base_mlp_dim=1024,
        base_moe_mlp_dim=1024,
        dtype="bfloat16",
        sparse_matmul=False,
        megablox=False,
        ici_expert_parallelism=jax.device_count(),
        log_config=False,
        norm_topk_prob=True,
        max_target_length=self._S,
        per_device_batch_size=self._B,
    )
    dense_renorm_mesh = Mesh(maxtext_utils.create_device_mesh(dense_renorm_cfg), dense_renorm_cfg.mesh_axes)
    dense_renorm_model = self._build_with_weights(dense_renorm_cfg, dense_renorm_mesh, dense_model)

    fused_renorm_cfg = pyconfig.initialize(
        [None, get_test_config_path("inference/vllm.yml")],
        run_name="fused_moe_vllm_renorm",
        enable_checkpointing=False,
        model_name="qwen3-30b-a3b",
        override_model_config=True,
        num_experts=8,
        num_experts_per_tok=2,
        base_emb_dim=1024,
        base_mlp_dim=1024,
        base_moe_mlp_dim=1024,
        dtype="bfloat16",
        norm_topk_prob=True,
        ici_expert_parallelism=jax.device_count(),
        log_config=False,
        max_target_length=self._S,
        per_device_batch_size=self._B,
    )
    fused_renorm_mesh = Mesh(maxtext_utils.create_device_mesh(fused_renorm_cfg), fused_renorm_cfg.mesh_axes)
    fused_renorm_model = self._build_with_weights(fused_renorm_cfg, fused_renorm_mesh, dense_model)

    dense_out, _, _ = self._jit_forward(dense_renorm_model, dense_renorm_cfg, inputs)
    fused_out, lb_loss, bias_updates = self._jit_forward(fused_renorm_model, fused_renorm_cfg, inputs)

    np.testing.assert_allclose(
        np.array(dense_out, dtype=np.float32),
        np.array(fused_out, dtype=np.float32),
        rtol=1e-2,
        atol=1e-2,
    )
    self.assertIsNone(lb_loss)
    self.assertIsNone(bias_updates)

  def test_prefused_vs_dense_softmax(self):
    """prefuse_moe_weights=True agrees with dense_matmul under softmax routing."""
    dense_out = self._get_dense_out()
    prefused_out, lb_loss, bias_updates = self._get_prefused_res()

    np.testing.assert_allclose(
        np.array(dense_out, dtype=np.float32),
        np.array(prefused_out, dtype=np.float32),
        rtol=1e-2,
        atol=1e-2,
    )
    self.assertIsNone(lb_loss)
    self.assertIsNone(bias_updates)

  def test_prefused_vs_sparse_softmax(self):
    """prefuse_moe_weights=True agrees with sparse_matmul (Megablox) under softmax routing."""
    sparse_out = self._get_sparse_out()
    prefused_out, lb_loss, bias_updates = self._get_prefused_res()

    np.testing.assert_allclose(
        np.array(sparse_out, dtype=np.float32),
        np.array(prefused_out, dtype=np.float32),
        rtol=1e-2,
        atol=1e-2,
    )
    self.assertIsNone(lb_loss)
    self.assertIsNone(bias_updates)


def _quantize_moe_weight_blockwise(rng, shape, block_size):
  """Absmax-quantizes synthetic (E, K, N) MoE weight per (block_size, block_size) tile."""
  e, k, n = shape
  kb, nb = k // block_size, n // block_size
  w = rng.uniform(-1.0, 1.0, size=shape).astype(np.float32)
  w_blocks = w.reshape(e, kb, block_size, nb, block_size)
  scale = np.max(np.abs(w_blocks), axis=(2, 4)) / 448.0
  scale = np.where(scale == 0, 1.0, scale)
  scale_full = np.repeat(np.repeat(scale, block_size, axis=1), block_size, axis=2)
  w_q = np.clip(np.round(w / scale_full), -448.0, 448.0).astype(ml_dtypes.float8_e4m3fn)
  return w_q, scale.astype(np.float32)


@pytest.mark.tpu_only
@pytest.mark.post_training
class SparseMoeNativeGmmPerChannelAxisTest(unittest.TestCase):
  """Tests that K-axis per-channel scales fall back to dequantize in RoutedMoE."""

  def test_k_axis_only_scale_falls_back_to_dequantize(self):
    block_size = 128
    cfg = pyconfig.initialize(
        [None, get_test_config_path()],
        run_name="moe_native_gmm_k_axis_scale",
        enable_checkpointing=False,
        model_name="qwen3-30b-a3b",
        override_model_config=True,
        num_experts=8,
        num_experts_per_tok=2,
        base_emb_dim=1024,
        base_mlp_dim=1024,
        base_moe_mlp_dim=1024,
        norm_topk_prob=False,
        dtype="bfloat16",
        weight_dtype="float8_e4m3fn",
        weight_block_size=block_size,
        quantization="serve_fp8_weight",
        sparse_matmul=True,
        use_gmm_v2=True,
        use_tokamax_gmm=True,
        megablox=True,
        ici_expert_parallelism=jax.device_count(),
        log_config=False,
        max_target_length=16,
        per_device_batch_size=1,
    )
    devices = maxtext_utils.create_device_mesh(cfg)
    mesh = Mesh(devices, cfg.mesh_axes)
    model = moe.RoutedMoE(
        config=cfg,
        num_experts=cfg.num_experts,
        num_experts_per_tok=cfg.num_experts_per_tok,
        mesh=mesh,
        kernel_init=nd_dense_init(1.0, "fan_in", "truncated_normal"),
        kernel_axes=("embed", "mlp"),
        intermediate_dim=cfg.moe_mlp_dim,
        dtype=cfg.dtype,
        weight_dtype=jnp.float8_e4m3fn,
        quant=configure_quantization(cfg),
        rngs=nnx.Rngs(params=0),
    )

    e, embed, moe_mlp = model.num_experts, model.moe_expert_input_dim, model.intermediate_dim
    rng = np.random.default_rng(5)
    wi_0_q, wi_0_scale_full = _quantize_moe_weight_blockwise(rng, (e, embed, moe_mlp), block_size)
    wi_1_q, wi_1_scale_full = _quantize_moe_weight_blockwise(rng, (e, embed, moe_mlp), block_size)
    wo_q, wo_scale_full = _quantize_moe_weight_blockwise(rng, (e, moe_mlp, embed), block_size)
    # Collapse block-wise grid to K-axis per-channel scale (channel_axis == 0).
    model.wi_0[...] = jnp.asarray(wi_0_q)
    model.wi_0_scale[...] = jnp.asarray(np.max(wi_0_scale_full, axis=2, keepdims=True))
    model.wi_1[...] = jnp.asarray(wi_1_q)
    model.wi_1_scale[...] = jnp.asarray(np.max(wi_1_scale_full, axis=2, keepdims=True))
    model.wo[...] = jnp.asarray(wo_q)
    model.wo_scale[...] = jnp.asarray(np.max(wo_scale_full, axis=2, keepdims=True))

    inputs = jax.random.normal(jax.random.PRNGKey(11), (1, 16, embed), dtype=jnp.bfloat16)
    native_quant = model.quant
    with nn_partitioning.axis_rules(cfg.logical_axis_rules):
      native_out, _, _ = model(inputs)
      model.quant = None  # native_gmm requires isinstance(self.quant, ServeFp8WeightQuantization)
      dequant_out, _, _ = model(inputs)
    model.quant = native_quant

    native_np = np.array(native_out, dtype=np.float32)
    dequant_np = np.array(dequant_out, dtype=np.float32)
    self.assertTrue(np.all(np.isfinite(native_np)))
    # Output should match since K-axis scale falls back to dequantize.
    np.testing.assert_allclose(native_np, dequant_np, rtol=1e-5, atol=1e-5)


@pytest.mark.tpu_only
@pytest.mark.post_training
class SparseMoeNativeGmmPerTensorTest(unittest.TestCase):
  """Covers the per_tensor branch of _maybe_native_gmm_weight (untested by the
  other native-gmm tests). Needs weight_block_size=None for a genuine 1D
  per-expert scale allocation.
  """

  def test_per_tensor_scale_matches_dequantize(self):
    cfg = pyconfig.initialize(
        [None, get_test_config_path()],
        run_name="moe_native_gmm_per_tensor_scale",
        enable_checkpointing=False,
        model_name="qwen3-30b-a3b",
        override_model_config=True,
        num_experts=8,
        num_experts_per_tok=2,
        base_emb_dim=1024,
        base_mlp_dim=1024,
        base_moe_mlp_dim=1024,
        norm_topk_prob=False,
        dtype="bfloat16",
        weight_dtype="float8_e4m3fn",
        weight_block_size=None,
        quantization="serve_fp8_weight",
        sparse_matmul=True,
        use_gmm_v2=True,
        use_tokamax_gmm=True,
        megablox=True,
        ici_expert_parallelism=jax.device_count(),
        log_config=False,
        max_target_length=16,
        per_device_batch_size=1,
    )
    devices = maxtext_utils.create_device_mesh(cfg)
    mesh = Mesh(devices, cfg.mesh_axes)
    model = moe.RoutedMoE(
        config=cfg,
        num_experts=cfg.num_experts,
        num_experts_per_tok=cfg.num_experts_per_tok,
        mesh=mesh,
        kernel_init=nd_dense_init(1.0, "fan_in", "truncated_normal"),
        kernel_axes=("embed", "mlp"),
        intermediate_dim=cfg.moe_mlp_dim,
        dtype=cfg.dtype,
        weight_dtype=jnp.float8_e4m3fn,
        quant=configure_quantization(cfg),
        rngs=nnx.Rngs(params=0),
    )

    e, embed, moe_mlp = model.num_experts, model.moe_expert_input_dim, model.intermediate_dim
    rng = np.random.default_rng(3)

    def _quantize_per_tensor(shape):
      w = rng.uniform(-1.0, 1.0, size=shape).astype(np.float32)
      scale = np.max(np.abs(w), axis=tuple(range(1, w.ndim))) / 448.0  # true 1D (E,)
      scale = np.where(scale == 0, 1.0, scale)
      w_q = np.clip(np.round(w / scale[:, None, None]), -448.0, 448.0).astype(ml_dtypes.float8_e4m3fn)
      return w_q, scale.astype(np.float32)

    wi_0_q, wi_0_scale = _quantize_per_tensor((e, embed, moe_mlp))
    wi_1_q, wi_1_scale = _quantize_per_tensor((e, embed, moe_mlp))
    wo_q, wo_scale = _quantize_per_tensor((e, moe_mlp, embed))
    self.assertEqual(model.wo_scale[...].shape, (e,))  # confirms a true 1D per-expert allocation
    model.wi_0[...] = jnp.asarray(wi_0_q)
    model.wi_0_scale[...] = jnp.asarray(wi_0_scale)
    model.wi_1[...] = jnp.asarray(wi_1_q)
    model.wi_1_scale[...] = jnp.asarray(wi_1_scale)
    model.wo[...] = jnp.asarray(wo_q)
    model.wo_scale[...] = jnp.asarray(wo_scale)

    inputs = jax.random.normal(jax.random.PRNGKey(11), (1, 16, embed), dtype=jnp.bfloat16)
    native_quant = model.quant
    with nn_partitioning.axis_rules(cfg.logical_axis_rules):
      native_out, _, _ = model(inputs)
      model.quant = None
      dequant_out, _, _ = model(inputs)
    model.quant = native_quant

    native_np = np.array(native_out, dtype=np.float32)
    dequant_np = np.array(dequant_out, dtype=np.float32)
    self.assertTrue(np.all(np.isfinite(native_np)))
    relerr = float(np.max(np.abs(native_np - dequant_np)) / (np.max(np.abs(dequant_np)) + 1e-12))
    self.assertLess(relerr, 0.1, f"native (per_tensor) vs dequantize relerr={relerr:.3e}")


@pytest.mark.tpu_only
@pytest.mark.post_training
class FusedMoeNativeFp8Test(unittest.TestCase):
  """Tests native FP8 through fused_moe_matmul -- the real vllm_rpa rollout
  MoE path, gated separately from sparse_matmul+gmm_v2 (native_fused_gmm vs.
  native_gmm in moe.py).
  """

  def _make_model(self, cfg):
    """Builds a RoutedMoE on a real 2-axis ("data", "model") mesh."""
    # fused_moe_func's shard_map hardcodes tpu_inference's ("data", "model")
    # axis names, not MaxText's training-mesh convention -- build the same
    # 2-axis mesh real rollout uses.
    devices = np.array(jax.devices()).reshape(-1, 1)  # (data=N, model=1)
    mesh = Mesh(devices, ("data", "model"))
    model = moe.RoutedMoE(
        config=cfg,
        num_experts=cfg.num_experts,
        num_experts_per_tok=cfg.num_experts_per_tok,
        mesh=mesh,
        kernel_init=nd_dense_init(1.0, "fan_in", "truncated_normal"),
        kernel_axes=("embed", "mlp"),
        intermediate_dim=cfg.moe_mlp_dim,
        dtype=cfg.dtype,
        # RoutedMoE.__init__'s weight_dtype is a separate constructor arg from
        # cfg.weight_dtype -- omitting it silently builds a non-fp8 model.
        weight_dtype=jnp.float8_e4m3fn,
        quant=configure_quantization(cfg),
        rngs=nnx.Rngs(params=0),
    )
    return model, mesh

  def _assign_synthetic_fp8_weights(self, model, block_size, seed=7):
    """Assigns block-wise quantized weights matching a real weight_block_size=128
    checkpoint layout (not a collapsed per-tensor/per-channel special case)."""
    e, embed, moe_mlp = model.num_experts, model.moe_expert_input_dim, model.intermediate_dim
    rng = np.random.default_rng(seed)
    wi_0_q, wi_0_scale = _quantize_moe_weight_blockwise(rng, (e, embed, moe_mlp), block_size)
    wi_1_q, wi_1_scale = _quantize_moe_weight_blockwise(rng, (e, embed, moe_mlp), block_size)
    wo_q, wo_scale = _quantize_moe_weight_blockwise(rng, (e, moe_mlp, embed), block_size)
    model.wi_0[...] = jnp.asarray(wi_0_q)
    model.wi_0_scale[...] = jnp.asarray(wi_0_scale)
    model.wi_1[...] = jnp.asarray(wi_1_q)
    model.wi_1_scale[...] = jnp.asarray(wi_1_scale)
    model.wo[...] = jnp.asarray(wo_q)
    model.wo_scale[...] = jnp.asarray(wo_scale)
    return embed

  def _assign_synthetic_fused_fp8_weights(self, model, block_size, seed=7):
    """Like _assign_synthetic_fp8_weights, but for prefuse_moe_weights=True:
    assigns directly to the single fused model.wi/model.wi_scale (shape
    (E, embed, 2*moe_mlp)), matching what a real prefused rollout checkpoint
    -- and the fused_native_scale branch in RoutedMoE.__call__ -- actually
    reads."""
    e, embed, moe_mlp = model.num_experts, model.moe_expert_input_dim, model.intermediate_dim
    rng = np.random.default_rng(seed)
    wi_q, wi_scale = _quantize_moe_weight_blockwise(rng, (e, embed, 2 * moe_mlp), block_size)
    wo_q, wo_scale = _quantize_moe_weight_blockwise(rng, (e, moe_mlp, embed), block_size)
    model.wi[...] = jnp.asarray(wi_q)
    model.wi_scale[...] = jnp.asarray(wi_scale)
    model.wo[...] = jnp.asarray(wo_q)
    model.wo_scale[...] = jnp.asarray(wo_scale)
    return embed

  def _make_config(self, run_name, **overrides):
    """Base vllm_rpa + serve_fp8_weight config, block_size=128."""
    block_size = 128
    kwargs = dict(  # pylint: disable=use-dict-literal
        run_name=run_name,
        enable_checkpointing=False,
        model_name="qwen3-30b-a3b",
        override_model_config=True,
        num_experts=8,
        num_experts_per_tok=2,
        base_emb_dim=1024,
        base_mlp_dim=1024,
        base_moe_mlp_dim=1024,
        norm_topk_prob=False,
        dtype="bfloat16",
        weight_dtype="float8_e4m3fn",
        weight_block_size=block_size,
        quantization="serve_fp8_weight",
        attention="vllm_rpa",
        # EP=1: real expert parallelism hits an unrelated pre-existing bug in
        # this tpu_inference version's ragged_gather kernel.
        ici_expert_parallelism=1,
        log_config=False,
        max_target_length=16,
        per_device_batch_size=1,
    )
    kwargs.update(overrides)
    return pyconfig.initialize([None, get_test_config_path()], **kwargs), block_size

  def test_native_matches_dequantize_baseline(self):
    """Native FP8 through fused_moe_matmul should closely match the existing
    dequantize-then-requantize baseline."""
    cfg, block_size = self._make_config("fused_moe_native_fp8")
    model, _ = self._make_model(cfg)
    embed = self._assign_synthetic_fp8_weights(model, block_size)

    inputs = jax.random.normal(jax.random.PRNGKey(11), (1, 16, embed), dtype=jnp.bfloat16)
    native_quant = model.quant
    with nn_partitioning.axis_rules(cfg.logical_axis_rules):
      native_out, _, _ = model(inputs)
      model.quant = None
      dequant_out, _, _ = model(inputs)
    model.quant = native_quant

    native_np = np.array(native_out, dtype=np.float32)
    dequant_np = np.array(dequant_out, dtype=np.float32)
    self.assertTrue(np.all(np.isfinite(native_np)))
    relerr = float(np.max(np.abs(native_np - dequant_np)) / (np.max(np.abs(dequant_np)) + 1e-12))
    # Loose tolerance: native skips fused_moe_func's own activation
    # requantization, so the two paths aren't bit-identical.
    self.assertLess(relerr, 0.1, f"native vs dequantize relerr={relerr:.3e}")

  def test_native_matches_dequantize_baseline_prefused(self):
    """Same as test_native_matches_dequantize_baseline, but with
    prefuse_moe_weights=True -- the actual real vLLM serving configuration
    (weight_converter.py fuses wi_0/wi_1 -> wi before rollout sees it), which
    exercises the fused_native_scale branch and prepare_fused_gmm_scale on a
    real block-quantized (not collapsed) scale shape."""
    cfg, block_size = self._make_config("fused_moe_native_fp8_prefused", prefuse_moe_weights=True)
    model, _ = self._make_model(cfg)
    embed = self._assign_synthetic_fused_fp8_weights(model, block_size)

    inputs = jax.random.normal(jax.random.PRNGKey(13), (1, 16, embed), dtype=jnp.bfloat16)
    native_quant = model.quant
    with nn_partitioning.axis_rules(cfg.logical_axis_rules):
      native_out, _, _ = model(inputs)
      model.quant = None
      dequant_out, _, _ = model(inputs)
    model.quant = native_quant

    native_np = np.array(native_out, dtype=np.float32)
    dequant_np = np.array(dequant_out, dtype=np.float32)
    self.assertTrue(np.all(np.isfinite(native_np)))
    relerr = float(np.max(np.abs(native_np - dequant_np)) / (np.max(np.abs(dequant_np)) + 1e-12))
    self.assertLess(relerr, 0.1, f"native vs dequantize relerr={relerr:.3e}")

  def test_fp8_moe_matches_bf16_with_dequantized_weights(self):
    """fp8_moe keeps weight_dtype=bfloat16 and stores only the routed experts in FP8, with
    per-channel scales. The fused kernel then runs FP8 x FP8 on the MXU: it quantizes the
    activations to float8_e4m3fn itself (dynamic, 512-wide blocks along K), which dominates the
    gap to a bf16 model holding the dequantized weights."""
    overrides = {
        "weight_dtype": "bfloat16",
        "quantization": "",
        "prefuse_moe_weights": True,
        "weight_block_size": None,
    }
    cfg, _ = self._make_config("fused_moe_fp8_moe", fp8_moe=True, **overrides)
    ref_cfg, _ = self._make_config("fused_moe_fp8_moe_ref", **overrides)
    devices = np.array(jax.devices()).reshape(-1, 1)
    mesh = Mesh(devices, ("data", "model"))

    def make(c):
      return moe.RoutedMoE(
          config=c,
          num_experts=c.num_experts,
          num_experts_per_tok=c.num_experts_per_tok,
          mesh=mesh,
          kernel_init=moe.nd_dense_init(1.0, "fan_in", "truncated_normal"),
          kernel_axes=("embed", "mlp"),
          dtype=c.dtype,
          weight_dtype=c.weight_dtype,
          quant=quantizations.configure_quantization(c),
          intermediate_dim=c.moe_mlp_dim,
          rngs=nnx.Rngs(params=0),
      )

    model, ref = make(cfg), make(ref_cfg)
    self.assertEqual(model.wi[...].dtype, jnp.float8_e4m3fn)
    self.assertEqual(model.wo[...].dtype, jnp.float8_e4m3fn)
    self.assertEqual(model.gate.kernel[...].dtype, ref.gate.kernel[...].dtype)
    self.assertEqual(ref.wi[...].dtype, jnp.bfloat16)
    self.assertIsNone(getattr(ref, "wi_scale", None))

    for name in ("wi", "wo"):
      q, scale = quantizations.quantize_weight_per_channel(getattr(ref, name)[...])
      self.assertEqual(scale.shape, getattr(model, f"{name}_scale")[...].shape)
      getattr(model, name)[...] = q
      getattr(model, f"{name}_scale")[...] = scale
      getattr(ref, name)[...] = quantizations.dequantize_weight(q, scale, jnp.bfloat16)
    model.gate.kernel[...] = ref.gate.kernel[...]

    inputs = jax.random.normal(jax.random.PRNGKey(14), (1, 16, model.moe_expert_input_dim), dtype=jnp.bfloat16)
    with nn_partitioning.axis_rules(cfg.logical_axis_rules):
      out, _, _ = model(inputs)
      ref_out, _, _ = ref(inputs)
    out_np = np.array(out, dtype=np.float32)
    ref_np = np.array(ref_out, dtype=np.float32)
    # Dynamic float8_e4m3fn activation quantization has 3 mantissa bits (~6% step), so scale atol for O(1) outputs.
    np.testing.assert_allclose(out_np, ref_np, rtol=5e-2, atol=1.2e-1)

  def test_fp4_moe_matches_bf16_with_dequantized_weights(self):
    """moe_quant_dtype='fp4' keeps weight_dtype=bfloat16 and stores only the routed experts in float4_e2m1fn,
    with either per-channel scales (moe_weight_block_size=None) or K-block scales."""
    if pltpu.get_tpu_info().generation < 7:
      self.skipTest("FP4 e2m1fn in gmm_v2 requires TPU v7+.")
    devices = np.array(jax.devices()).reshape(-1, 1)
    mesh = Mesh(devices, ("data", "model"))

    def make(c):
      return moe.RoutedMoE(
          config=c,
          num_experts=c.num_experts,
          num_experts_per_tok=c.num_experts_per_tok,
          mesh=mesh,
          kernel_init=moe.nd_dense_init(1.0, "fan_in", "truncated_normal"),
          kernel_axes=("embed", "mlp"),
          dtype=c.dtype,
          weight_dtype=c.weight_dtype,
          quant=quantizations.configure_quantization(c),
          rngs=nnx.Rngs(params=0),
      )

    for block_size in (None, 512):
      with self.subTest(moe_weight_block_size=block_size):
        overrides = {
            "weight_dtype": "bfloat16",
            "quantization": "",
            "prefuse_moe_weights": True,
            "weight_block_size": None,
            "moe_weight_block_size": block_size,
        }
        cfg, _ = self._make_config(f"fused_moe_fp4_moe_{block_size}", moe_quant_dtype="fp4", **overrides)
        ref_cfg, _ = self._make_config(f"fused_moe_fp4_moe_ref_{block_size}", **overrides)

        model, ref = make(cfg), make(ref_cfg)
        self.assertEqual(model.wi[...].dtype, jnp.float4_e2m1fn)
        self.assertEqual(model.wo[...].dtype, jnp.float4_e2m1fn)
        self.assertEqual(model.gate.kernel[...].dtype, ref.gate.kernel[...].dtype)
        self.assertEqual(ref.wi[...].dtype, jnp.bfloat16)
        self.assertIsNone(getattr(ref, "wi_scale", None))

        for name in ("wi", "wo"):
          q, scale = quantizations.quantize_weight_per_channel(
              getattr(ref, name)[...], weight_dtype=jnp.float4_e2m1fn, block_size=block_size
          )
          self.assertEqual(scale.shape, getattr(model, f"{name}_scale")[...].shape)
          getattr(model, name)[...] = q
          getattr(model, f"{name}_scale")[...] = scale
          getattr(ref, name)[...] = quantizations.dequantize_weight(q, scale, jnp.bfloat16)
        model.gate.kernel[...] = ref.gate.kernel[...]

        inputs = jax.random.normal(jax.random.PRNGKey(14), (1, 16, model.moe_expert_input_dim), dtype=jnp.bfloat16)
        with nn_partitioning.axis_rules(cfg.logical_axis_rules):
          out, _, _ = model(inputs)
          ref_out, _, _ = ref(inputs)
        out_np = np.array(out, dtype=np.float32)
        ref_np = np.array(ref_out, dtype=np.float32)
        # Dynamic float8_e4m3fn activation quantization has 3 mantissa bits (~6% step), so scale atol for O(1) outputs.
        np.testing.assert_allclose(out_np, ref_np, rtol=5e-2, atol=1.2e-1)

  def test_sparse_matmul_gmm_v2_flags_dont_crash_under_vllm_rpa(self):
    """Regression test: sparse_matmul=True + use_gmm_v2=True with
    attention=vllm_rpa used to wrap kernels in a QArray that crashed
    fused_moe_matmul's jnp.concatenate. vllm_rpa always wins the dispatch,
    so this should behave like sparse_matmul=False."""
    cfg, block_size = self._make_config(
        "fused_moe_sparse_matmul_guard",
        sparse_matmul=True,
        use_gmm_v2=True,
        use_tokamax_gmm=True,
        megablox=True,
    )
    model, _ = self._make_model(cfg)
    embed = self._assign_synthetic_fp8_weights(model, block_size)
    inputs = jax.random.normal(jax.random.PRNGKey(12), (1, 16, embed), dtype=jnp.bfloat16)
    with nn_partitioning.axis_rules(cfg.logical_axis_rules):
      out, lb_loss, bias_updates = model(inputs)  # must not raise
    self.assertTrue(np.all(np.isfinite(np.array(out, dtype=np.float32))))
    self.assertIsNone(lb_loss)
    self.assertIsNone(bias_updates)


@pytest.mark.parametrize(
    "model_name,flag",
    [
        ("qwen3-30b-a3b", True),  # flag on: expert stays on E, peeled off the batch dim
        ("qwen3-235b-a22b", True),  # flag on
        ("qwen3-30b-a3b", False),  # flag off (default): batch dim keeps 'expert'
    ],
)
def test_moe_dispatch_keeps_expert_on_expert_dim(model_name, flag):
  """Regression guard for the MoE dispatch/MLP expert-parallel sharding.

  The expert (E) dim is always sharded by the 'expert' mesh axis (via activation_exp).
  With moe_dispatch_no_expert_sharding the batch (B) dim must NOT also take 'expert'
  (which would double-map two tensor dims onto one mesh axis and force an FSDP-style
  fallback instead of expert-parallel AllToAll); with the flag off, the default keeps
  'expert' on the batch dim. Mirrors dense_matmul's axis selection.
  """
  cfg = pyconfig.initialize(
      [None, get_test_config_path()],
      run_name=f"moe_shard_{model_name}_{flag}",
      enable_checkpointing=False,
      model_name=model_name,
      moe_dispatch_no_expert_sharding=flag,
  )
  rules = cfg.logical_axis_rules

  def _as_set(entry):
    if entry is None:
      return set()
    return {entry} if isinstance(entry, str) else set(entry)

  # Mirror _maybe_shard_moe_dispatch: resolve E and batch dims independently (so the shared
  # 'expert' axis isn't deduped off E), then peel 'expert' from the batch dim when the flag is set.
  e_spec = nn_partitioning.logical_to_mesh_axes(("activation_exp",), rules=rules)
  b_spec = nn_partitioning.logical_to_mesh_axes(("activation_batch_moe",), rules=rules)
  if cfg.moe_dispatch_no_expert_sharding:
    b_spec = remove_expert_from_partition_spec(b_spec, dims_to_peel=(0,))

  e_axes, b_axes = _as_set(e_spec[0]), _as_set(b_spec[0])
  assert "expert" in e_axes, "expert dim must be sharded by the 'expert' mesh axis"
  if cfg.moe_dispatch_no_expert_sharding:
    assert "expert" not in b_axes, "flag on: the batch dim must not take 'expert'"
  else:
    assert "expert" in b_axes, "flag off (default): the batch dim keeps 'expert' (activation_batch_moe)"


def test_remove_expert_from_partition_spec():
  """remove_expert_from_partition_spec peels 'expert' only from the requested dims."""
  spec = jax.sharding.PartitionSpec
  assert remove_expert_from_partition_spec(spec("expert", ("data", "fsdp", "expert"), None), dims_to_peel=(1,)) == spec(
      "expert", ("data", "fsdp"), None
  )
  assert remove_expert_from_partition_spec(spec("expert", "expert", None), dims_to_peel=(1,)) == spec(
      "expert", None, None
  )
  assert remove_expert_from_partition_spec(spec(("expert",), None), dims_to_peel=(0, 1)) == spec(None, None)


def test_moe_dispatch_no_expert_sharding_dense_forward():
  """The moe_dispatch_no_expert_sharding peel path runs in dense_matmul (capacity_factor>0)."""
  cfg = pyconfig.initialize(
      [None, get_test_config_path()],
      run_name="moe_dense_no_exp_fwd",
      enable_checkpointing=False,
      model_name="qwen3-30b-a3b",
      num_experts=8,
      num_experts_per_tok=2,
      override_model_config=True,
      base_emb_dim=256,
      base_mlp_dim=256,
      base_moe_mlp_dim=256,
      dtype="bfloat16",
      megablox=False,
      sparse_matmul=False,
      capacity_factor=1.0,
      moe_dispatch_no_expert_sharding=True,
      per_device_batch_size=1,
      max_target_length=16,
  )
  devices = maxtext_utils.create_device_mesh(cfg)
  mesh = Mesh(devices, cfg.mesh_axes)
  model = make_moe(cfg, mesh)
  inputs = jax.random.normal(
      jax.random.PRNGKey(0),
      (int(cfg.per_device_batch_size) * jax.device_count(), cfg.max_target_length, cfg.base_emb_dim),
      dtype=jnp.bfloat16,
  )
  with mesh:
    out, _, _ = model(inputs)
  assert out.shape == inputs.shape


@pytest.mark.tpu_only
class FusedMlpMoETest(unittest.TestCase):
  """Tests that prefuse_moe_weights=True and prefuse_moe_weights=False produce identical outputs for MoE."""

  def __init__(self, *args, **kwargs):
    super().__init__(*args, **kwargs)
    self._B = 1
    self._S = 16

  def setUp(self):
    super().setUp()
    self.rng = jax.random.PRNGKey(0)
    self.ref_cfg = pyconfig.initialize(
        [None, get_test_config_path()],
        run_name="fused_mlp_moe_ref",
        enable_checkpointing=False,
        model_name="qwen3-30b-a3b",
        num_experts=8,
        num_experts_per_tok=2,
        override_model_config=True,
        base_emb_dim=512,
        base_mlp_dim=256,
        base_moe_mlp_dim=256,
        dtype="bfloat16",
        sparse_matmul=True,
        megablox=True,
        prefuse_moe_weights=False,
        ici_expert_parallelism=jax.device_count(),
        max_target_length=self._S,
        per_device_batch_size=self._B,
    )
    ref_devices = maxtext_utils.create_device_mesh(self.ref_cfg)
    self.ref_mesh = Mesh(ref_devices, self.ref_cfg.mesh_axes)
    self.ref_model = make_moe(self.ref_cfg, self.ref_mesh)

  def _inputs(self):
    return jax.random.normal(self.rng, (self._B, self._S, self.ref_cfg.base_emb_dim), dtype=jnp.bfloat16)

  def test_prefuse_moe_weights_matches_unfused(self):
    """prefuse_moe_weights=True output matches prefuse_moe_weights=False with sparse_matmul (Megablox)."""
    fused_cfg = pyconfig.initialize(
        [None, get_test_config_path()],
        run_name="fused_mlp_moe_fused",
        enable_checkpointing=False,
        model_name="qwen3-30b-a3b",
        num_experts=8,
        num_experts_per_tok=2,
        override_model_config=True,
        base_emb_dim=512,
        base_mlp_dim=256,
        base_moe_mlp_dim=256,
        dtype="bfloat16",
        sparse_matmul=True,
        megablox=True,
        prefuse_moe_weights=True,
        ici_expert_parallelism=jax.device_count(),
        max_target_length=self._S,
        per_device_batch_size=self._B,
    )
    fused_devices = maxtext_utils.create_device_mesh(fused_cfg)
    fused_mesh = Mesh(fused_devices, fused_cfg.mesh_axes)
    fused_model = make_moe(fused_cfg, fused_mesh)
    copy_weights_prefused(self.ref_model, fused_model)

    inputs = self._inputs()
    forward = nnx.jit(lambda m, x: m(x)[0])
    ref_out = forward(self.ref_model, inputs)
    fused_out = forward(fused_model, inputs)

    np.testing.assert_allclose(
        np.array(ref_out, dtype=np.float32),
        np.array(fused_out, dtype=np.float32),
        rtol=1e-2,
        atol=1e-2,
    )


class MoePinSparseCoreAllGathersTest(unittest.TestCase):
  """Tests for moe_pin_sparse_core_all_gathers config and model construction."""

  def test_config_moe_pin_sparse_core_all_gathers(self):
    cfg = pyconfig.initialize(
        [None, get_test_config_path()],
        run_name="test_moe_pin_sc",
        enable_checkpointing=False,
        model_name="qwen3-30b-a3b",
        moe_pin_sparse_core_all_gathers=True,
        moe_fsdp_all_gather_sparse_core_id=0,
        moe_ep_all_gather_sparse_core_id=1,
    )
    self.assertTrue(cfg.moe_pin_sparse_core_all_gathers)
    self.assertEqual(cfg.moe_fsdp_all_gather_sparse_core_id, 0)
    self.assertEqual(cfg.moe_ep_all_gather_sparse_core_id, 1)

  def test_moe_pin_sparse_core_with_two_stage_all_gather_raises(self):
    with self.assertRaisesRegex(ValueError, "moe_fsdp_use_two_stage_all_gather"):
      pyconfig.initialize(
          [None, get_test_config_path()],
          run_name="test_moe_pin_sc_two_stage_error",
          enable_checkpointing=False,
          model_name="qwen3-30b-a3b",
          moe_pin_sparse_core_all_gathers=True,
          moe_fsdp_use_two_stage_all_gather=True,
      )

  def test_moe_model_init_with_pin_sparse_core(self):
    cfg = pyconfig.initialize(
        [None, get_test_config_path()],
        run_name="test_moe_pin_sc_model",
        enable_checkpointing=False,
        model_name="qwen3-30b-a3b",
        num_experts=8,
        num_experts_per_tok=2,
        override_model_config=True,
        base_emb_dim=256,
        base_mlp_dim=256,
        base_moe_mlp_dim=256,
        dtype="bfloat16",
        sparse_matmul=True,
        megablox=True,
        moe_pin_sparse_core_all_gathers=True,
        moe_fsdp_all_gather_sparse_core_id=0,
        moe_ep_all_gather_sparse_core_id=1,
        per_device_batch_size=1,
        max_target_length=16,
    )
    devices = maxtext_utils.create_device_mesh(cfg)
    mesh = Mesh(devices, cfg.mesh_axes)
    model = make_moe(cfg, mesh)
    self.assertTrue(model.config.moe_pin_sparse_core_all_gathers)

  # `use_ring_of_experts` (required by `moe_quantize_token_all_gather`) is only a
  # valid config when the EP rank is > 1, so this test needs a multi-device mesh.
  @pytest.mark.tpu_only
  def test_moe_pin_sparse_core_with_quantize_token_all_gather_init(self):
    cfg = pyconfig.initialize(
        [None, get_test_config_path()],
        run_name="test_moe_pin_sc_quant_model",
        enable_checkpointing=False,
        model_name="qwen3-30b-a3b",
        num_experts=8,
        num_experts_per_tok=2,
        override_model_config=True,
        base_emb_dim=256,
        base_mlp_dim=256,
        base_moe_mlp_dim=256,
        dtype="bfloat16",
        sparse_matmul=True,
        megablox=False,
        use_tokamax_gmm=True,
        use_gmm_v2=True,
        ici_expert_parallelism=4,
        use_ring_of_experts=True,
        quantization="fp8_full",
        use_qwix_quantization=True,
        weight_quantization_calibration_method="fixed,-224,224",
        act_quantization_calibration_method="fixed,-224,224",
        moe_pin_sparse_core_all_gathers=True,
        moe_quantize_token_all_gather=True,
        moe_fsdp_all_gather_sparse_core_id=0,
        moe_ep_all_gather_sparse_core_id=1,
        per_device_batch_size=1,
        max_target_length=16,
    )
    devices = maxtext_utils.create_device_mesh(cfg)
    mesh = Mesh(devices, cfg.mesh_axes)
    model = make_moe(cfg, mesh)
    self.assertTrue(model.config.moe_pin_sparse_core_all_gathers)
    self.assertTrue(model.config.moe_quantize_token_all_gather)


class RoutedMoEFp8Test(parameterized.TestCase):
  """Unit tests for RoutedMoE FP8 weight storage and dynamic dequantization scales."""

  def _make_fp8_cfg(self, prefuse_moe_weights=True, weight_block_size=None, weight_dtype="float8_e4m3fn", **overrides):
    return pyconfig.initialize(
        [None, get_test_config_path()],
        run_name="fp8_moe_test",
        enable_checkpointing=False,
        model_name="qwen3-30b-a3b",
        override_model_config=True,
        weight_dtype=weight_dtype,
        dtype="bfloat16",
        base_emb_dim=128,
        base_mlp_dim=64,
        base_moe_mlp_dim=64,
        num_experts=4,
        num_experts_per_tok=2,
        prefuse_moe_weights=prefuse_moe_weights,
        weight_block_size=weight_block_size,
        megablox=False,
        sparse_matmul=False,
        per_device_batch_size=1,
        max_target_length=8,
        **overrides,
    )

  def test_fp8_moe_per_channel_scale_init(self):
    """fp8_moe without weight_block_size keeps one scale per expert and output channel."""
    for prefuse in (True, False):
      cfg = self._make_fp8_cfg(prefuse_moe_weights=prefuse, fp8_moe=True)
      mesh = Mesh(maxtext_utils.create_device_mesh(cfg), cfg.mesh_axes)
      model = make_moe(cfg, mesh, intermediate_dim=cfg.base_moe_mlp_dim)

      wi_out = cfg.base_moe_mlp_dim * (2 if prefuse else 1)
      wi_scales = [model.wi_scale] if prefuse else [model.wi_0_scale, model.wi_1_scale]
      for scale in wi_scales:
        self.assertEqual(scale.shape, (cfg.num_experts, 1, wi_out))
      self.assertEqual(model.wo_scale.shape, (cfg.num_experts, 1, cfg.base_emb_dim))
      self.assertEqual(model.wo[...].dtype, jnp.float8_e4m3fn)
      self.assertEqual(model.wi_scale_axes, (model.wi_kernel_axes[0], None, model.wi_kernel_axes[2]))
      self.assertEqual(model.wo_scale_axes, (model.wo_kernel_axes[0], None, model.wo_kernel_axes[2]))

  def test_fp4_moe_scale_init(self):
    """moe_quant_dtype='fp4' supports per-channel (moe_weight_block_size=None) and K-block scale shapes."""
    for prefuse in (True, False):
      for moe_block_size in (None, 64):
        with self.subTest(prefuse=prefuse, moe_weight_block_size=moe_block_size):
          cfg = self._make_fp8_cfg(
              prefuse_moe_weights=prefuse,
              weight_dtype="bfloat16",
              moe_quant_dtype="fp4",
              moe_weight_block_size=moe_block_size,
          )
          mesh = Mesh(maxtext_utils.create_device_mesh(cfg), cfg.mesh_axes)
          model = make_moe(cfg, mesh, intermediate_dim=cfg.base_moe_mlp_dim)

          wi_out = cfg.base_moe_mlp_dim * (2 if prefuse else 1)
          wi_k_blocks = 1 if moe_block_size is None else cfg.base_emb_dim // moe_block_size
          wo_k_blocks = 1 if moe_block_size is None else cfg.base_moe_mlp_dim // moe_block_size
          wi_scales = [model.wi_scale] if prefuse else [model.wi_0_scale, model.wi_1_scale]
          for scale in wi_scales:
            self.assertEqual(scale.shape, (cfg.num_experts, wi_k_blocks, wi_out))
          self.assertEqual(model.wo_scale.shape, (cfg.num_experts, wo_k_blocks, cfg.base_emb_dim))
          self.assertEqual(model.wo[...].dtype, jnp.float4_e2m1fn)
          expected_wi_k_axis = None if wi_k_blocks == 1 else model.wi_kernel_axes[1]
          expected_wo_k_axis = None if wo_k_blocks == 1 else model.wo_kernel_axes[1]
          self.assertEqual(model.wi_scale_axes, (model.wi_kernel_axes[0], expected_wi_k_axis, model.wi_kernel_axes[2]))
          self.assertEqual(model.wo_scale_axes, (model.wo_kernel_axes[0], expected_wo_k_axis, model.wo_kernel_axes[2]))

  def test_fp4_moe_rejects_indivisible_block_size(self):
    """moe_weight_block_size must divide both contracting dims (emb 128, moe mlp 64)."""
    for moe_block_size in (48, 128, 256):  # 48 divides neither; 128 and 256 exceed the moe mlp dim
      with self.subTest(moe_weight_block_size=moe_block_size):
        cfg = self._make_fp8_cfg(weight_dtype="bfloat16", moe_quant_dtype="fp4", moe_weight_block_size=moe_block_size)
        mesh = Mesh(maxtext_utils.create_device_mesh(cfg), cfg.mesh_axes)
        with self.assertRaisesRegex(ValueError, "must be divisible by moe_weight_block_size"):
          make_moe(cfg, mesh, intermediate_dim=cfg.base_moe_mlp_dim)

  def test_fp8_prefused_per_expert_scale_init(self):
    """Verifies 1D per-expert scale initialization and sharding when prefuse_moe_weights=True."""
    cfg = self._make_fp8_cfg(prefuse_moe_weights=True, weight_block_size=None)
    devices = maxtext_utils.create_device_mesh(cfg)
    mesh = Mesh(devices, cfg.mesh_axes)
    model = make_moe(cfg, mesh, intermediate_dim=cfg.base_moe_mlp_dim)

    self.assertIsNotNone(model.wi_scale)
    self.assertIsNotNone(model.wo_scale)
    self.assertIsNone(model.wi_0_scale)
    self.assertIsNone(model.wi_1_scale)

    # 1D scale shape per expert
    self.assertEqual(model.wi_scale.shape, (cfg.num_experts,))
    self.assertEqual(model.wo_scale.shape, (cfg.num_experts,))
    self.assertEqual(model.wi_scale.dtype, jnp.float32)
    self.assertEqual(model.wo_scale.dtype, jnp.float32)

    # Sharding must be 1D (expert axis only) to avoid rank mismatch with 3D kernel axes
    self.assertEqual(model.wi_scale_axes, (model.wi_kernel_axes[0],))
    self.assertEqual(model.wo_scale_axes, (model.wo_kernel_axes[0],))

  def test_fp8_prefused_block_scale_init(self):
    """Verifies 3D block-grid scale initialization and sharding when block scaling is configured."""
    block_size = [64, 32]
    cfg = self._make_fp8_cfg(prefuse_moe_weights=True, weight_block_size=block_size)
    devices = maxtext_utils.create_device_mesh(cfg)
    mesh = Mesh(devices, cfg.mesh_axes)
    model = make_moe(cfg, mesh, intermediate_dim=cfg.base_moe_mlp_dim)

    # wi has input_dim=128, fused_intermediate_dim=128 (64*2)
    # in_blocks = 128 // 64 = 2; out_blocks = 128 // 32 = 4
    expected_wi_shape = (cfg.num_experts, 128 // block_size[0], (cfg.base_moe_mlp_dim * 2) // block_size[1])
    # wo has in_dim=64, out_dim=128
    # out_blocks = 64 // 32 = 2; in_blocks = 128 // 64 = 2
    expected_wo_shape = (cfg.num_experts, cfg.base_moe_mlp_dim // block_size[1], 128 // block_size[0])

    self.assertEqual(model.wi_scale.shape, expected_wi_shape)
    self.assertEqual(model.wo_scale.shape, expected_wo_shape)
    self.assertEqual(model.wi_scale_axes, model.wi_kernel_axes)
    self.assertEqual(model.wo_scale_axes, model.wo_kernel_axes)

  def test_fp8_unfused_scale_init(self):
    """Verifies scale initialization and sharding when prefuse_moe_weights=False."""
    cfg = self._make_fp8_cfg(prefuse_moe_weights=False, weight_block_size=None)
    devices = maxtext_utils.create_device_mesh(cfg)
    mesh = Mesh(devices, cfg.mesh_axes)
    model = make_moe(cfg, mesh, intermediate_dim=cfg.base_moe_mlp_dim)

    self.assertIsNone(model.wi_scale)
    self.assertIsNotNone(model.wi_0_scale)
    self.assertIsNotNone(model.wi_1_scale)
    self.assertIsNotNone(model.wo_scale)

    self.assertEqual(model.wi_0_scale.shape, (cfg.num_experts,))
    self.assertEqual(model.wi_1_scale.shape, (cfg.num_experts,))
    self.assertEqual(model.wo_scale.shape, (cfg.num_experts,))

    self.assertEqual(model.wi_scale_axes, (model.wi_kernel_axes[0],))
    self.assertEqual(model.wo_scale_axes, (model.wo_kernel_axes[0],))

  def test_fp8_forward_pass_dequantization(self):
    """Verifies dynamic dequantization during MoE forward pass produces valid bfloat16 outputs."""
    cfg = self._make_fp8_cfg(prefuse_moe_weights=True, weight_block_size=None)
    devices = maxtext_utils.create_device_mesh(cfg)
    mesh = Mesh(devices, cfg.mesh_axes)
    model = make_moe(cfg, mesh, intermediate_dim=cfg.base_moe_mlp_dim)

    inputs = jax.random.normal(
        jax.random.PRNGKey(0),
        (cfg.per_device_batch_size, cfg.max_target_length, cfg.base_emb_dim),
        dtype=jnp.bfloat16,
    )
    with jax.set_mesh(mesh):
      out, _, _ = model(inputs)

    self.assertEqual(out.shape, inputs.shape)
    self.assertEqual(out.dtype, jnp.bfloat16)
    self.assertTrue(np.all(np.isfinite(out)))

  def test_fp8_moe_with_weight_quant_config(self):
    """Verifies RoutedMoE initialization when explicit weight_quant is provided."""
    cfg = self._make_fp8_cfg(prefuse_moe_weights=True, weight_block_size=None)
    devices = maxtext_utils.create_device_mesh(cfg)
    mesh = Mesh(devices, cfg.mesh_axes)
    wq = WeightQuantConfig(
        quant_type="fp8",
        weight_dtype=jnp.float8_e4m3fn,
        scale_dtype=jnp.float32,
        block_size=[64, 32],
    )
    model = make_moe(cfg, mesh, intermediate_dim=cfg.base_moe_mlp_dim, weight_quant=wq)
    self.assertIsNotNone(model.weight_quant)
    self.assertEqual(model.weight_quant.block_size, [64, 32])
    expected_wi_shape = (cfg.num_experts, 128 // 64, (cfg.base_moe_mlp_dim * 2) // 32)
    self.assertEqual(model.wi_scale.shape, expected_wi_shape)

  @parameterized.named_parameters(
      {"testcase_name": "rowwise", "bwd_method": "rowwise", "max_mse": 0.05},
      {"testcase_name": "static", "bwd_method": "fixed,57344", "max_mse": 0.1},
  )
  def test_moe_combine_psum_scatter_bwd(self, bwd_method: str, max_mse: float):
    """Verifies _moe_combine_psum_scatter custom VJP on 3D tensors."""
    x = jax.random.normal(jax.random.PRNGKey(0), (2, 4, 32), dtype=jnp.bfloat16)
    cotangent = jax.random.normal(jax.random.PRNGKey(1), (2, 4, 32), dtype=jnp.bfloat16)

    with (
        mock.patch.object(jax.lax, "psum_scatter", side_effect=lambda v, *a, **k: v),
        mock.patch.object(jax.lax, "all_gather", side_effect=lambda v, *a, **k: v),
    ):
      out_ref, vjp_ref = jax.vjp(
          lambda v: _moe_combine_psum_scatter(v, "expert", scatter_dimension=0, tiled=False, bwd_method=""), x
      )
      (d_ref,) = vjp_ref(cotangent)

      out_q, vjp_q = jax.vjp(
          lambda v: _moe_combine_psum_scatter(v, "expert", scatter_dimension=0, tiled=False, bwd_method=bwd_method), x
      )
      (d_q,) = vjp_q(cotangent)

    np.testing.assert_allclose(out_q, out_ref, rtol=1e-5, atol=1e-5)
    self.assertEqual(d_q.dtype, jnp.bfloat16)
    self.assertEqual(d_q.shape, cotangent.shape)
    mse = jnp.mean((d_ref.astype(jnp.float32) - d_q.astype(jnp.float32)) ** 2)
    self.assertLess(float(mse), max_mse)

  @parameterized.named_parameters(
      {"testcase_name": "rowwise", "bwd_method": "rowwise", "scale_shape": (2, 4)},
      {"testcase_name": "static", "bwd_method": "fixed,57344", "scale_shape": None},
  )
  def test_moe_combine_psum_scatter_bwd_3d_dispatch_layout(self, bwd_method: str, scale_shape):
    """The (batch, seq, emb // 128, 128) combine of moe_tc_ragged_3d_dispatch quantizes its backward per token.

    The gathered gradient must match the (batch, seq, emb) layout exactly, with one 'rowwise' scale per token.
    """
    x = jax.random.normal(jax.random.PRNGKey(0), (2, 4, 1024), dtype=jnp.bfloat16)
    cotangent = jax.random.normal(jax.random.PRNGKey(1), (2, 4, 1024), dtype=jnp.bfloat16)
    gathered_shapes = []

    def fake_all_gather(v, *a, **k):
      gathered_shapes.append(v.shape)
      return v

    def combine_vjp(v, ct):
      _, vjp = jax.vjp(lambda u: _moe_combine_psum_scatter(u, "expert", 0, False, bwd_method), v)
      return vjp(ct)[0]

    with (
        mock.patch.object(jax.lax, "psum_scatter", side_effect=lambda v, *a, **k: v),
        mock.patch.object(jax.lax, "all_gather", side_effect=fake_all_gather),
    ):
      d_3d = combine_vjp(x, cotangent)
      gathered_shapes.clear()
      d_4d = combine_vjp(x.reshape(2, 4, 8, 128), cotangent.reshape(2, 4, 8, 128))

    self.assertEqual(d_4d.shape, (2, 4, 8, 128))
    np.testing.assert_array_equal(np.asarray(d_4d.reshape(d_3d.shape), np.float32), np.asarray(d_3d, np.float32))
    expected_shapes = [(2, 4, 8, 128)] if scale_shape is None else [scale_shape, (2, 4, 8, 128)]
    self.assertEqual(gathered_shapes, expected_shapes)

  def test_all_gather_quantized_payload_rowwise_requires_token_axis(self):
    x = jnp.ones((2, 4, 8, 128), jnp.bfloat16)
    with self.assertRaisesRegex(ValueError, "requires gathering along a token axis"):
      _all_gather_quantized_payload(x, "expert", axis=2, tiled=True, method="rowwise", num_feature_axes=2)


class LoadBalanceLossDensityProbTest(unittest.TestCase):
  """RoutedMoE.load_balance_loss with a precomputed per-sequence density_prob."""

  def test_density_prob_matches_probs(self):
    fake = SimpleNamespace(num_experts=8, num_experts_per_tok=2, config=SimpleNamespace(load_balance_loss_weight=0.01))
    logits = jax.random.normal(jax.random.PRNGKey(0), (4, 16, 8), dtype=jnp.float32)
    probs = jax.nn.softmax(logits, axis=-1)
    _, top_k_indices = jax.lax.top_k(logits, 2)

    def from_probs(x):
      return moe.RoutedMoE.load_balance_loss(fake, top_k_indices, jax.nn.softmax(x, axis=-1))

    def from_density_prob(x):
      density_prob = jnp.mean(jax.nn.softmax(x, axis=-1), axis=1)
      return moe.RoutedMoE.load_balance_loss(fake, top_k_indices, None, density_prob=density_prob)

    np.testing.assert_allclose(from_density_prob(logits), from_probs(logits), rtol=1e-6)
    np.testing.assert_allclose(jax.grad(from_density_prob)(logits), jax.grad(from_probs)(logits), rtol=1e-5, atol=1e-10)
    # The density_prob of a batch concatenation is the concatenation of per-shard density_probs.
    halves = [jnp.mean(probs[:2], axis=1), jnp.mean(probs[2:], axis=1)]
    np.testing.assert_allclose(
        moe.RoutedMoE.load_balance_loss(fake, top_k_indices, None, density_prob=jnp.concatenate(halves)),
        moe.RoutedMoE.load_balance_loss(fake, top_k_indices, probs),
        rtol=1e-6,
    )


class RequiredRaggedBufferFactorTest(unittest.TestCase):
  """RoutedMoE.required_ragged_buffer_factor: the factor at which the fullest shard's buffer is exactly full."""

  def _required(self, group_sizes, bsz_times_seq_len, num_ep, expert_shard_id):
    fake = SimpleNamespace(config=SimpleNamespace(num_experts=len(group_sizes)), num_experts_per_tok=2, mesh=None)
    return float(
        moe.RoutedMoE.required_ragged_buffer_factor(
            fake, jnp.array(group_sizes, dtype=jnp.int32), bsz_times_seq_len, num_ep, expert_shard_id
        )
    )

  def test_matches_buffer_size_boundary(self):
    # 8 tokens, top-2, EP=2: balanced_size = (8 // 2) * 2 = 8 rows per shard. Shard 1 owns experts 2, 3 with
    # 6 + 6 = 12 tokens, so it needs factor 12 / 8 = 1.5; shard 0 (1 + 1 = 2 tokens) needs 0.25.
    group_sizes = [1, 1, 6, 6]
    self.assertAlmostEqual(self._required(group_sizes, 8, 2, 1), 1.5)
    self.assertAlmostEqual(self._required(group_sizes, 8, 2, 0), 0.25)
    # The required factor is the smallest that keeps get_ragged_buffer_size >= the shard's token count.
    self.assertEqual(moe.RoutedMoE.get_ragged_buffer_size(8, 2, 4, 2, 1.5), 12)
    self.assertLess(moe.RoutedMoE.get_ragged_buffer_size(8, 2, 4, 2, 1.49), 12)

  def test_return_ra2a_zeros_dropped_token_rows(self):
    # With a capped ragged_buffer_factor > 0, tokens exceeding a shard's buffer are dropped, leaving
    # unwritten gap rows between output_offsets[i] + recv_sizes[i] and output_offsets[i + 1] in the
    # combine ragged_all_to_all output buffer. Masking unwritten segments in the receiver output
    # prevents uninitialized HBM garbage (simulated here by NaN-filled jax.lax.empty) from propagating
    # into unpermute (forward) and routing inputs (backward).
    if jax.device_count() < 2 or jax.device_count() % 2:
      self.skipTest("Needs an even device count >= 2 for ici_expert_parallelism=2.")
    n_fsdp = jax.device_count() // 2
    cfg = _tiny_deepseek_config(
        "rbf_drop_zero_fill",
        use_ring_of_experts=False,
        sparse_matmul=True,
        megablox=False,
        use_ragged_sort=False,
        ragged_buffer_factor=0.25,
        ici_expert_parallelism=2,
        ici_fsdp_parallelism=n_fsdp,
        per_device_batch_size=2,
        max_target_length=4,
        num_experts=4,
        num_experts_per_tok=2,
    )
    mesh = Mesh(maxtext_utils.create_device_mesh(cfg), cfg.mesh_axes)
    with nn_partitioning.axis_rules(cfg.logical_axis_rules):
      block = moe.RoutedMoE(
          config=cfg,
          num_experts=cfg.num_experts,
          num_experts_per_tok=cfg.num_experts_per_tok,
          mesh=mesh,
          kernel_init=nd_dense_init(1.0, "fan_in", "truncated_normal"),
          kernel_axes=("embed", "mlp"),
          intermediate_dim=cfg.moe_mlp_dim,
          dtype=cfg.dtype,
          rngs=nnx.Rngs(0),
      )
    graphdef, params, rest = nnx.split(block, nnx.Param, ...)
    bsz = jax.device_count() * cfg.per_device_batch_size
    batch_sharding = jax.sharding.NamedSharding(mesh, P(("data", "fsdp", "expert"), None, None))
    x = jax.device_put(
        jax.random.normal(jax.random.PRNGKey(0), (bsz, cfg.max_target_length, cfg.base_emb_dim), dtype=jnp.float32),
        batch_sharding,
    )
    # Route all tokens to shard 0 (experts 0, 1) so shard 0 overflows its rbf=0.25 buffer (4 of 16 rows kept)
    # and combine leaves unwritten gaps in both shards' return buffers.
    forced = jax.device_put(
        jnp.broadcast_to(jnp.array([0, 1], dtype=jnp.int32), (bsz, cfg.max_target_length, 2)),
        batch_sharding,
    )

    def _run_with_empty_fn(empty_fn):
      def loss_fn(p, x_in):
        out, _, _ = nnx.merge(graphdef, p, rest)(x_in, forced_routed_experts=forced)
        return jnp.sum(out**2), out

      with (
          jax.set_mesh(mesh),
          nn_partitioning.axis_rules(cfg.logical_axis_rules),
          mock.patch.object(jax.lax, "ragged_all_to_all", side_effect=self._cpu_ragged_all_to_all),
          mock.patch.object(jax.lax, "empty", side_effect=empty_fn),
      ):
        (_, out), (dp, dx) = jax.jit(jax.value_and_grad(loss_fn, argnums=(0, 1), has_aux=True))(params, x)
        return out, dp, dx

    out_nan, dp_nan, dx_nan = _run_with_empty_fn(lambda shape, dtype, **_: jnp.full(shape, jnp.nan, dtype=dtype))
    out_zero, dp_zero, dx_zero = _run_with_empty_fn(lambda shape, dtype, **_: jnp.zeros(shape, dtype=dtype))
    self.assertTrue(bool(jnp.all(jnp.isfinite(out_nan))))
    self.assertTrue(bool(jnp.all(jnp.isfinite(dx_nan))))
    np.testing.assert_array_equal(np.asarray(out_nan), np.asarray(out_zero))
    np.testing.assert_array_equal(np.asarray(dx_nan), np.asarray(dx_zero))
    jax.tree.map(lambda a, b: np.testing.assert_array_equal(np.asarray(a), np.asarray(b)), dp_nan, dp_zero)

  @staticmethod
  def _cpu_ragged_all_to_all(operand, output, input_offsets, send_sizes, output_offsets, recv_sizes, *, axis_name):
    """CPU emulation of jax.lax.ragged_all_to_all via all_gather."""
    del recv_sizes
    me = jax.lax.axis_index(axis_name)
    gathered_op = jax.lax.all_gather(operand, axis_name=axis_name)
    gathered_in_off = jax.lax.all_gather(input_offsets, axis_name=axis_name)
    gathered_send_sz = jax.lax.all_gather(send_sizes, axis_name=axis_name)
    gathered_out_off = jax.lax.all_gather(output_offsets, axis_name=axis_name)
    rows = jnp.arange(output.shape[0])
    for s in range(input_offsets.shape[0]):
      in_off = gathered_in_off[s, me]
      sz = gathered_send_sz[s, me]
      out_off = gathered_out_off[s, me]
      idx = jnp.clip(rows - out_off + in_off, 0, operand.shape[0] - 1)
      mask = ((rows >= out_off) & (rows < out_off + sz)).reshape((output.shape[0],) + (1,) * (output.ndim - 1))
      output = jnp.where(mask, gathered_op[s, idx], output)
    return output

  def test_ra2a_sows_mesh_max_required_rbf(self):
    if jax.device_count() < 4:
      self.skipTest("Requires >= 4 host devices to test EP + FSDP mesh pmax.")
    # 4 experts, top-2, EP=2 (experts {0,1} on shard 0, {2,3} on shard 1), FSDP=device_count//2.
    # Each device has per_device_batch_size=1, seq_len=4 -> local_tokens=4, balanced_size = 4 * 2 = 8 rows/shard.
    # On FSDP replica 0: 8 tokens * top-2 = 16 assignments; route 14 of them to shard 1 (experts 2, 3) and 2 to shard 0
    # -> shard 1 needs 14 / 8 = 1.75 (even with ragged_buffer_factor=1.25 truncating the buffer to 10 rows).
    # On remaining FSDP replicas, route evenly (required = 1.0). Global pmax over (fsdp, expert) must report 1.75.
    n_fsdp = jax.device_count() // 2
    cfg = _tiny_deepseek_config(
        "ra2a_req_rbf",
        use_ring_of_experts=False,
        sparse_matmul=True,
        megablox=True,
        use_ragged_sort=False,
        log_required_ragged_buffer_factor=True,
        ragged_buffer_factor=1.25,
        ici_expert_parallelism=2,
        ici_fsdp_parallelism=n_fsdp,
        per_device_batch_size=1,
        max_target_length=4,
        num_experts=4,
        num_experts_per_tok=2,
    )
    mesh = Mesh(maxtext_utils.create_device_mesh(cfg), cfg.mesh_axes)
    with nn_partitioning.axis_rules(cfg.logical_axis_rules):
      block = moe.RoutedMoE(
          config=cfg,
          num_experts=cfg.num_experts,
          num_experts_per_tok=cfg.num_experts_per_tok,
          mesh=mesh,
          kernel_init=nd_dense_init(1.0, "fan_in", "truncated_normal"),
          kernel_axes=("embed", "mlp"),
          intermediate_dim=cfg.moe_mlp_dim,
          dtype=cfg.dtype,
          rngs=nnx.Rngs(0),
      )
    bsz = jax.device_count() * cfg.per_device_batch_size
    batch_sharding = jax.sharding.NamedSharding(mesh, P(("data", "fsdp", "expert"), None, None))
    x = jax.device_put(
        jax.random.normal(jax.random.PRNGKey(1), (bsz, cfg.max_target_length, cfg.base_emb_dim), dtype=cfg.dtype),
        batch_sharding,
    )
    forced_grid = np.zeros((n_fsdp, 2, cfg.max_target_length, 2), dtype=np.int32)
    forced_grid[..., 0] = 0
    forced_grid[..., 1] = 2
    forced_grid[0, :, :, 0] = 2
    forced_grid[0, :, :, 1] = 3
    forced_grid[0, 0, 0, :] = [0, 1]
    forced = jax.device_put(jnp.asarray(forced_grid.reshape((bsz, cfg.max_target_length, 2))), batch_sharding)
    with (
        jax.set_mesh(mesh),
        nn_partitioning.axis_rules(cfg.logical_axis_rules),
        mock.patch.object(jax.lax, "ragged_all_to_all", side_effect=self._cpu_ragged_all_to_all),
    ):
      out, _, _ = block(x, forced_routed_experts=forced)
    intermediates = nnx.pop(block, nnx.Intermediate)
    self.assertTrue(bool(jnp.all(jnp.isfinite(out))))
    req = float(np.asarray(intermediates["moe_required_rbf"].get_value()[0]))
    self.assertAlmostEqual(req, 14.0 / 8.0, places=5)

  def test_ra2a_ep1_and_unsharded_batch_do_not_sow_required_rbf(self):
    cfg = _tiny_deepseek_config(
        "ra2a_req_rbf_ep1",
        use_ring_of_experts=False,
        sparse_matmul=True,
        megablox=True,
        log_required_ragged_buffer_factor=True,
        ici_expert_parallelism=1,
        ici_fsdp_parallelism=jax.device_count(),
        per_device_batch_size=1,
        max_target_length=4,
        num_experts=4,
        num_experts_per_tok=2,
    )
    mesh = Mesh(maxtext_utils.create_device_mesh(cfg), cfg.mesh_axes)
    with nn_partitioning.axis_rules(cfg.logical_axis_rules):
      block = moe.RoutedMoE(
          config=cfg,
          num_experts=cfg.num_experts,
          num_experts_per_tok=cfg.num_experts_per_tok,
          mesh=mesh,
          kernel_init=nd_dense_init(1.0, "fan_in", "truncated_normal"),
          kernel_axes=("embed", "mlp"),
          intermediate_dim=cfg.moe_mlp_dim,
          dtype=cfg.dtype,
          rngs=nnx.Rngs(0),
      )
    bsz = jax.device_count() * cfg.per_device_batch_size
    x = jax.random.normal(jax.random.PRNGKey(2), (bsz, cfg.max_target_length, cfg.base_emb_dim), dtype=cfg.dtype)
    with jax.set_mesh(mesh), nn_partitioning.axis_rules(cfg.logical_axis_rules):
      block(x)
    intermediates = nnx.pop(block, nnx.Intermediate)
    self.assertNotIn("moe_required_rbf", intermediates)

    if jax.device_count() >= 4:
      # Cover num_ep > 1 with is_batch_sharded_by_expert=False (batch sharded on fsdp only, replicated across expert).
      n_fsdp = jax.device_count() // 2
      cfg_unsharded = _tiny_deepseek_config(
          "ra2a_req_rbf_unsharded",
          use_ring_of_experts=False,
          sparse_matmul=True,
          megablox=True,
          log_required_ragged_buffer_factor=True,
          ici_expert_parallelism=2,
          ici_fsdp_parallelism=n_fsdp,
          per_device_batch_size=1,
          max_target_length=4,
          num_experts=4,
          num_experts_per_tok=2,
      )
      rules_no_ep_batch = [(k, "fsdp" if k == "activation_batch" else v) for k, v in cfg_unsharded.logical_axis_rules]
      mesh2 = Mesh(maxtext_utils.create_device_mesh(cfg_unsharded), cfg_unsharded.mesh_axes)
      with nn_partitioning.axis_rules(rules_no_ep_batch):
        block2 = moe.RoutedMoE(
            config=cfg_unsharded,
            num_experts=cfg_unsharded.num_experts,
            num_experts_per_tok=cfg_unsharded.num_experts_per_tok,
            mesh=mesh2,
            kernel_init=nd_dense_init(1.0, "fan_in", "truncated_normal"),
            kernel_axes=("embed", "mlp"),
            intermediate_dim=cfg_unsharded.moe_mlp_dim,
            dtype=cfg_unsharded.dtype,
            rngs=nnx.Rngs(0),
        )
      # Global batch_size == 1 triggers is_batch_sharded_by_ep(inputs) == False (decode replicated-batch path),
      # where no ragged_all_to_all buffer is allocated and required_rbf stays None.
      rep_sharding = jax.sharding.NamedSharding(mesh2, P(None, None, None))
      x2 = jax.device_put(x[:1], rep_sharding)
      forced2 = jax.device_put(
          jnp.array([[[2, 3], [2, 3], [2, 3], [0, 1]]], dtype=jnp.int32),
          rep_sharding,
      )
      with (
          jax.set_mesh(mesh2),
          nn_partitioning.axis_rules(rules_no_ep_batch),
          mock.patch.object(jax.lax, "ragged_all_to_all", side_effect=self._cpu_ragged_all_to_all),
      ):
        block2(x2, forced_routed_experts=forced2)
      intermediates2 = nnx.pop(block2, nnx.Intermediate)
      self.assertNotIn("moe_required_rbf", intermediates2)

  def test_validator_rules_for_log_required_ragged_buffer_factor(self):
    cfg = _tiny_deepseek_config(
        "val_ra2a_ok",
        use_ring_of_experts=False,
        sparse_matmul=True,
        use_ragged_sort=False,
        log_required_ragged_buffer_factor=True,
    )
    self.assertTrue(cfg.log_required_ragged_buffer_factor)
    with self.assertRaisesRegex(ValueError, "sparse_matmul=True"):
      _tiny_deepseek_config(
          "val_no_sparse",
          use_ring_of_experts=False,
          sparse_matmul=False,
          log_required_ragged_buffer_factor=True,
      )
    with self.assertRaisesRegex(ValueError, "use_ragged_sort=True"):
      _tiny_deepseek_config(
          "val_roe_no_rs",
          compile_topology="v5e-8",
          compile_topology_num_slices=1,
          ici_expert_parallelism=2,
          ici_fsdp_parallelism=4,
          use_ring_of_experts=True,
          sparse_matmul=True,
          use_ragged_sort=False,
          log_required_ragged_buffer_factor=True,
      )


def _flat_fsdp_config(**overrides):
  """Tiny DeepSeek config on the tokamax gmm_v2 fp8 path with the explicit weight all-gather over FSDP."""
  defaults = {
      "ici_expert_parallelism": 2,
      "ici_fsdp_parallelism": jax.device_count() // 2,
      "shard_embed_moe_on_fsdp": True,
      "use_tokamax_gmm": True,
      "use_gmm_v2": True,
      "quantization": "fp8_full",
      "use_qwix_quantization": True,
      "weight_quantization_calibration_method": "fixed,-224,224",
      "act_quantization_calibration_method": "fixed,-224,224",
      "bwd_quantization_calibration_method": "fixed,-1,1",
      # The tiny config sets float32_gate_logits=True, which is rejected with a quantized router projection.
      "quantize_router_proj": False,
      # gmm_v2 only quantizes the lhs (which the fixed act scale requires) when the contraction dim is at least the
      # MXU width; with smaller K it dequantizes the rhs instead and rejects the lhs scale.
      "base_emb_dim": 256,
      "base_moe_mlp_dim": 256,
  }
  # Overrides replace the defaults above (e.g. quantization="" for an unquantized config).
  return _tiny_deepseek_config(
      "flat_fsdp_" + "_".join(f"{k}{v}" for k, v in sorted(overrides.items())), **{**defaults, **overrides}
  )


@pytest.mark.tpu_only
class FlatFsdpWeightsGraphTest(unittest.TestCase):
  """RoutedMoE with moe_flat_fsdp_weights builds an abstract model the training path can shard."""

  def test_abstract_model_and_shardings(self):
    if jax.device_count() < 4 or jax.device_count() % 2:
      self.skipTest("Needs an even number (>= 4) of devices for expert parallelism 2 and FSDP >= 2.")
    cfg = _flat_fsdp_config(moe_flat_fsdp_weights=True)
    mesh = Mesh(maxtext_utils.create_device_mesh(cfg), cfg.mesh_axes)
    # As get_abstract_state_nnx: eval_shape under the axis rules (no global mesh), shardings resolved by MaxText.
    with nn_partitioning.axis_rules(cfg.logical_axis_rules):
      model = nnx.eval_shape(
          lambda: moe.RoutedMoE(
              config=cfg,
              num_experts=cfg.num_experts,
              num_experts_per_tok=cfg.num_experts_per_tok,
              mesh=mesh,
              kernel_init=nd_dense_init(1.0, "fan_in", "truncated_normal"),
              kernel_axes=("embed", "mlp"),
              intermediate_dim=cfg.moe_mlp_dim,
              dtype=cfg.dtype,
              rngs=nnx.Rngs(0),
          )
      )
      # The qwix fix-up in Linen-wrapped init walks the NNX graph, which descends into the kernel axes.
      self.assertIn(("wi_kernel_axes", 0, 0), [path for path, _ in nnx.iter_graph(model)])
      _, abs_state, _ = nnx.split(model, nnx.Param, ...)
      shardings = sharding.nnx_construct_named_sharding(abs_state, mesh)

    num_experts, emb, mlp = cfg.num_experts, cfg.base_emb_dim, cfg.moe_mlp_dim
    for name, shape in (
        ("wi_0", (num_experts * emb, mlp)),
        ("wi_1", (num_experts * emb, mlp)),
        ("wo", (num_experts * mlp, emb)),
    ):
      self.assertEqual(abs_state[name].shape, shape, name)
      self.assertEqual(shardings[name].get_value().spec[0], ("expert", "fsdp"), name)

  def test_unquantized_prefetch_abstract_model_and_shardings(self):
    if jax.device_count() < 4 or jax.device_count() % 2:
      self.skipTest("Needs an even number (>= 4) of devices for expert parallelism 2 and FSDP >= 2.")
    cfg = _flat_fsdp_config(
        moe_flat_fsdp_weights=True,
        prefetch_fsdp_weights=True,
        quantization="",
        use_qwix_quantization=False,
        shard_embed_moe_on_fsdp=False,
        use_tokamax_gmm=False,
        use_gmm_v2=False,
    )
    mesh = Mesh(maxtext_utils.create_device_mesh(cfg), cfg.mesh_axes)
    with nn_partitioning.axis_rules(cfg.logical_axis_rules):
      model = nnx.eval_shape(
          lambda: moe.RoutedMoE(
              config=cfg,
              num_experts=cfg.num_experts,
              num_experts_per_tok=cfg.num_experts_per_tok,
              mesh=mesh,
              kernel_init=nd_dense_init(1.0, "fan_in", "truncated_normal"),
              kernel_axes=("embed", "mlp"),
              intermediate_dim=cfg.moe_mlp_dim,
              dtype=cfg.dtype,
              rngs=nnx.Rngs(0),
          )
      )
      _, abs_state, _ = nnx.split(model, nnx.Param, ...)
      shardings = sharding.nnx_construct_named_sharding(abs_state, mesh)

    num_experts, emb, mlp = cfg.num_experts, cfg.base_emb_dim, cfg.moe_mlp_dim
    for name, shape in (
        ("wi_0", (num_experts * emb, mlp)),
        ("wi_1", (num_experts * emb, mlp)),
        ("wo", (num_experts * mlp, emb)),
    ):
      self.assertEqual(abs_state[name].shape, shape, name)
      self.assertEqual(shardings[name].get_value().spec[0], ("expert", "fsdp"), name)


@pytest.mark.tpu_only
class FlatFsdpWeightsParityTest(unittest.TestCase):
  """RoutedMoE with flat 2D (expert, fsdp) expert weights matches the 3D layout."""

  def setUp(self):
    super().setUp()
    if jax.device_count() < 4 or jax.device_count() % 2:
      self.skipTest("Needs an even number (>= 4) of devices for expert parallelism 2 and FSDP >= 2.")

  def _run(self, **overrides):
    """Runs RoutedMoE forward and backward under fp8 gmm rules, so both layouts take the explicit weight QAG.

    The block runs as an NNX module, as in training: Linen-wrapped params are unboxed with Flax's logical-axis
    resolution, which does not know CompoundLogicalAxis.

    Returns:
      (output, lb_loss, grads, params), with grads and params as pure dicts.
    """
    cfg = _flat_fsdp_config(**overrides)
    mesh = Mesh(maxtext_utils.create_device_mesh(cfg), cfg.mesh_axes)
    rule = qwix.QtRule(
        module_path=".*",
        weight_qtype=jnp.float8_e4m3fn,
        act_qtype=jnp.float8_e4m3fn,
        bwd_qtype=jnp.float8_e5m2,
        weight_calibration_method=cfg.weight_quantization_calibration_method,
        act_calibration_method=cfg.act_quantization_calibration_method,
        bwd_calibration_method=cfg.bwd_quantization_calibration_method,
        op_names=("gmm", "ragged_dot"),
    )
    inputs = jax.random.normal(
        jax.random.PRNGKey(1), (cfg.per_device_batch_size * jax.device_count(), cfg.max_target_length, cfg.base_emb_dim)
    )
    with nn_partitioning.axis_rules(cfg.logical_axis_rules):
      # As create_model: built under the axis rules (no global mesh), shardings resolved by MaxText.
      model = moe.RoutedMoE(
          config=cfg,
          num_experts=cfg.num_experts,
          num_experts_per_tok=cfg.num_experts_per_tok,
          mesh=mesh,
          kernel_init=nd_dense_init(1.0, "fan_in", "truncated_normal"),
          kernel_axes=("embed", "mlp"),
          intermediate_dim=cfg.moe_mlp_dim,
          dtype=cfg.dtype,
          rngs=nnx.Rngs(7),
      )
      # Fixed calibrations keep no quant stats, so the eager init call qwix makes is not needed.
      model = qwix.quantize_model(model, qwix.QtProvider([rule]), inputs, skip_nnx_init=True)
      graphdef, params, rest = nnx.split(model, nnx.Param, ...)
      shardings = sharding.nnx_construct_named_sharding(params, mesh)
      params = jax.tree.map(jax.device_put, params, shardings)

      def loss_fn(params):
        out, lb_loss, _ = nnx.merge(graphdef, params, rest)(inputs)
        return jnp.mean(out**2) + lb_loss, (out, lb_loss)

      with jax.set_mesh(mesh):
        (_, (out, lb_loss)), grads = jax.jit(jax.value_and_grad(loss_fn, has_aux=True))(params)
    return out, lb_loss, nnx.to_pure_dict(grads), nnx.to_pure_dict(params)

  def test_weights_loss_and_grads_match(self):
    out_ref, lb_ref, grads_ref, params_ref = self._run(moe_flat_fsdp_weights=False)
    out, lb, grads, params = self._run(moe_flat_fsdp_weights=True)

    # Same init: each flat [E * rows, cols] weight is the 3D [E, rows, cols] one viewed as 2D.
    for (path, p), p_ref in zip(
        jax.tree_util.tree_leaves_with_path(params), jax.tree_util.tree_leaves(params_ref), strict=True
    ):
      np.testing.assert_array_equal(np.reshape(p, p_ref.shape), p_ref, err_msg=jax.tree_util.keystr(path))

    np.testing.assert_allclose(out, out_ref, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(lb, lb_ref, rtol=1e-6)
    for (path, g), g_ref in zip(
        jax.tree_util.tree_leaves_with_path(grads), jax.tree_util.tree_leaves(grads_ref), strict=True
    ):
      np.testing.assert_allclose(
          np.reshape(g, g_ref.shape), g_ref, rtol=1e-4, atol=1e-6, err_msg=jax.tree_util.keystr(path)
      )


class Fp8MoeFakeQuantTest(unittest.TestCase):
  """fp8_moe_fake_quant makes a bf16 trainer see the routed-expert weights an fp8_moe rollout serves."""

  def _make_config(self, run_name, weight_block_size=None, **overrides):
    return pyconfig.initialize(
        [None, get_test_config_path()],
        run_name=run_name,
        enable_checkpointing=False,
        model_name="qwen3-30b-a3b",
        override_model_config=True,
        base_emb_dim=1024,
        base_mlp_dim=256,
        base_moe_mlp_dim=256,
        dtype="bfloat16",
        weight_dtype="bfloat16",
        weight_block_size=weight_block_size,
        megablox=True,
        sparse_matmul=True,
        per_device_batch_size=1,
        max_target_length=128,
        float32_gate_logits=True,
        log_config=False,
        **{"num_experts": 8, "num_experts_per_tok": 2, **overrides},
    )

  def _build_model(self, cfg, mesh):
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
        weight_dtype=cfg.weight_dtype,
    )

  def test_matches_rollout_weights_with_straight_through_grads(self):
    """The forward pass equals a plain model holding the dequantized quantize_weight_per_channel(w),
    the weights the rollout converter produces; the gradient is the plain model's gradient there."""
    cfg = self._make_config("fp8_moe_fake_quant", fp8_moe_fake_quant=True)
    ref_cfg = self._make_config("fp8_moe_fake_quant_ref")
    mesh = Mesh(maxtext_utils.create_device_mesh(cfg), cfg.mesh_axes)
    model, ref = self._build_model(cfg, mesh), self._build_model(ref_cfg, mesh)

    rng_model, rng_x = jax.random.split(jax.random.PRNGKey(21))
    x = jax.random.normal(
        rng_x, (int(cfg.per_device_batch_size) * jax.device_count(), cfg.max_target_length, cfg.base_emb_dim), cfg.dtype
    )
    params = nn.unbox(linen_wrappers.init_variables(model, rng_model)["params"])

    def rollout_weight(w):
      # Quantize under jit, as the weight converter does: on some TPUs (v5p) the jitted scale
      # differs from the eager one by an ulp. Dequantize outside it, since XLA folds an
      # in-jit fp8 round trip.
      q, scale = jax.jit(quantizations.quantize_weight_per_channel)(w)
      return (q.astype(jnp.float32) * scale).astype(w.dtype)

    ref_params = dict(params)
    for name in ("wi_0", "wi_1", "wo"):
      ref_params[name] = rollout_weight(params[name])
      self.assertFalse(np.array_equal(np.asarray(ref_params[name]), np.asarray(params[name])))

    def loss_and_grad(m, p):
      def loss_fn(p):
        out, _, _ = m.apply({"params": p}, x)
        return jnp.mean(out.astype(jnp.float32) ** 2), out

      return jax.jit(jax.value_and_grad(loss_fn, has_aux=True))(p)

    with nn_partitioning.axis_rules(cfg.logical_axis_rules):
      (_, out), grads = loss_and_grad(model, params)
      (_, ref_out), ref_grads = loss_and_grad(ref, ref_params)

    np.testing.assert_array_equal(np.asarray(out, np.float32), np.asarray(ref_out, np.float32))
    for name in ("wi_0", "wi_1", "wo"):
      np.testing.assert_array_equal(np.asarray(grads[name], np.float32), np.asarray(ref_grads[name], np.float32))
    self.assertTrue(np.any(np.asarray(grads["wo"], np.float32) != 0))

  def test_rejects_fp8_moe_and_block_scales(self):
    for overrides in ({"fp8_moe": True}, {"weight_block_size": 128}, {"moe_weight_block_size": 128}):
      with self.assertRaisesRegex(ValueError, "fp8_moe_fake_quant"):
        self._make_config("fp8_moe_fake_quant_rejected", fp8_moe_fake_quant=True, **overrides)

  def test_fp8_moe_rejects_weight_block_size(self):
    for flag in ("fp8_moe", "rollout_fp8_moe"):
      for block_flag in ("weight_block_size", "moe_weight_block_size"):
        with self.subTest(flag=flag, block_flag=block_flag):
          with self.assertRaisesRegex(ValueError, "requires weight_block_size=None"):
            self._make_config("fp8_moe_block_scale_rejected", **{flag: True, block_flag: 128})

  def test_fp4_moe_fake_quant_matches_rollout_weights_with_straight_through_grads(self):
    """moe_fake_quant_dtype='fp4' forward pass equals a plain model holding the dequantized
    quantize_weight_per_channel(w, weight_dtype=float4_e2m1fn), and the gradient is the plain model's gradient there."""
    for block_size in (None, 128):
      with self.subTest(moe_weight_block_size=block_size):
        cfg = self._make_config(
            f"fp4_moe_fake_quant_{block_size}",
            moe_fake_quant_dtype="fp4",
            moe_weight_block_size=block_size,
        )
        ref_cfg = self._make_config(f"fp4_moe_fake_quant_ref_{block_size}")
        mesh = Mesh(maxtext_utils.create_device_mesh(cfg), cfg.mesh_axes)
        model, ref = self._build_model(cfg, mesh), self._build_model(ref_cfg, mesh)

        rng_model, rng_x = jax.random.split(jax.random.PRNGKey(21))
        x = jax.random.normal(
            rng_x,
            (int(cfg.per_device_batch_size) * jax.device_count(), cfg.max_target_length, cfg.base_emb_dim),
            cfg.dtype,
        )
        params = nn.unbox(model.init(rng_model, x)["params"])

        def rollout_weight(w, bs=block_size):
          q, scale = jax.jit(
              lambda t: quantizations.quantize_weight_per_channel(t, weight_dtype=jnp.float4_e2m1fn, block_size=bs)
          )(w)
          return quantizations.dequantize_weight(q, scale, w.dtype)

        ref_params = dict(params)
        for name in ("wi_0", "wi_1", "wo"):
          ref_params[name] = rollout_weight(params[name])
          self.assertFalse(np.array_equal(np.asarray(ref_params[name]), np.asarray(params[name])))

        def loss_and_grad(m, p, inputs=x):
          def loss_fn(p):
            out, _, _ = m.apply({"params": p}, inputs)
            return jnp.mean(out.astype(jnp.float32) ** 2), out

          return jax.jit(jax.value_and_grad(loss_fn, has_aux=True))(p)

        with nn_partitioning.axis_rules(cfg.logical_axis_rules):
          (_, out), grads = loss_and_grad(model, params)
          (_, ref_out), ref_grads = loss_and_grad(ref, ref_params)

        np.testing.assert_array_equal(np.asarray(out, np.float32), np.asarray(ref_out, np.float32))
        for name in ("wi_0", "wi_1", "wo"):
          np.testing.assert_array_equal(np.asarray(grads[name], np.float32), np.asarray(ref_grads[name], np.float32))
        self.assertTrue(np.any(np.asarray(grads["wo"], np.float32) != 0))

  def test_rejects_moe_quant_dtype_conflicts(self):
    for overrides in ({"moe_quant_dtype": "fp4"}, {"fp8_moe": True}):
      with self.assertRaisesRegex(ValueError, "moe_fake_quant_dtype='fp4'"):
        self._make_config("fp4_moe_fake_quant_rejected", moe_fake_quant_dtype="fp4", **overrides)
    for alias, field in (
        ("fp8_moe", "moe_quant_dtype"),
        ("fp8_moe_fake_quant", "moe_fake_quant_dtype"),
        ("rollout_fp8_moe", "rollout_moe_dtype"),
    ):
      with self.assertRaisesRegex(ValueError, f"{alias}=True conflicts with {field}='fp4'"):
        self._make_config(f"{alias}_conflict_rejected", **{alias: True, field: "fp4"})

  def test_fp8_bools_alias_moe_dtype_enums(self):
    """The legacy fp8 MoE bools set their dtype enums, and the enums set the bools."""
    cfg = self._make_config("fp8_bool_aliases", fp8_moe=True, rollout_fp8_moe=True)
    self.assertEqual(cfg.moe_quant_dtype, "fp8")
    self.assertEqual(cfg.rollout_moe_dtype, "fp8")
    self.assertEqual(cfg.moe_fake_quant_dtype, "bf16")
    cfg = self._make_config("fp8_enum_aliases", moe_quant_dtype="fp8", rollout_moe_dtype="fp8")
    self.assertTrue(cfg.fp8_moe)
    self.assertTrue(cfg.rollout_fp8_moe)
    self.assertFalse(cfg.fp8_moe_fake_quant)
    cfg = self._make_config("fp8_fake_quant_enum_alias", moe_fake_quant_dtype="fp8")
    self.assertTrue(cfg.fp8_moe_fake_quant)
    cfg = self._make_config("fp4_enums", moe_fake_quant_dtype="fp4", rollout_moe_dtype="fp4")
    self.assertFalse(cfg.fp8_moe_fake_quant)
    self.assertFalse(cfg.rollout_fp8_moe)
    self.assertEqual(cfg.rollout_moe_dtype, "fp4")


class RoutedMoeRouterInputAndUpActivationTest(parameterized.TestCase):
  """`moe_router_input_dim` (router reads `gate_inputs`) and `mlp_activations[1]` on the up branch."""

  _EMB, _LATENT, _MLP, _E, _K, _SEQ = 32, 16, 8, 4, 2, 8

  def _cfg(self, **overrides):
    """Tiny mixtral-based RoutedMoE config."""
    kwargs = {
        "run_name": "moe_router_input_dim_test",
        "enable_checkpointing": False,
        "model_name": "mixtral-8x7b",
        "override_model_config": True,
        "base_emb_dim": self._EMB,
        "base_mlp_dim": self._MLP,
        "base_moe_mlp_dim": self._MLP,
        "base_num_decoder_layers": 1,
        "base_num_query_heads": 2,
        "base_num_kv_heads": 2,
        "head_dim": 16,
        "num_experts": self._E,
        "num_experts_per_tok": self._K,
        "per_device_batch_size": 1,
        "max_target_length": self._SEQ,
        "dtype": "float32",
        "weight_dtype": "float32",
        "matmul_precision": "highest",
        "float32_gate_logits": True,
        "megablox": False,
    }
    kwargs.update(overrides)
    return pyconfig.initialize([None, get_test_config_path()], **kwargs)

  @staticmethod
  def _block(cfg):
    """Builds a RoutedMoE and its mesh from `cfg`."""
    mesh = Mesh(maxtext_utils.create_device_mesh(cfg), cfg.mesh_axes)
    block = moe.RoutedMoE(
        config=cfg,
        num_experts=cfg.num_experts,
        num_experts_per_tok=cfg.num_experts_per_tok,
        mesh=mesh,
        kernel_init=nd_dense_init(1.0, "fan_in", "truncated_normal"),
        kernel_axes=("embed", None),
        intermediate_dim=cfg.mlp_dim,
        dtype=cfg.dtype,
        weight_dtype=cfg.weight_dtype,
        rngs=nnx.Rngs(0),
    )
    return block, mesh

  def test_apply_ffn_activation_up_branch(self):
    """`mlp_activations[1]` is applied to the up (`wi_1`) branch; "linear" keeps the old behavior."""
    w0 = jnp.linspace(-30.0, 30.0, 24).reshape(2, 3, 4)
    w1 = jnp.linspace(40.0, -40.0, 24).reshape(2, 3, 4)
    cases = {
        # Every existing config: identity on the up branch (unchanged behavior).
        ("silu", "linear"): jax.nn.silu(w0) * w1,
        # Kimi-K3: SiTU on both branches.
        ("situ_gate", "situ_linear"): linears.situ_gate(w0) * linears.situ_linear(w1),
    }
    for (act0, act1), expected in cases.items():
      ns = SimpleNamespace(
          config=SimpleNamespace(decoder_block=None, mlp_activations_limit=0.0),
          activation_fn=linears._convert_to_activation_function(act0),  # pylint: disable=protected-access
          up_activation_fn=linears._convert_to_activation_function(act1),  # pylint: disable=protected-access
          dtype=jnp.float32,
          is_situ_glu=(act0, act1) == ("situ_gate", "situ_linear"),
      )
      np.testing.assert_allclose(moe.RoutedMoE.apply_ffn_activation(ns, w0, w1), expected, rtol=1e-6)

  def test_up_activation_defaults_to_linear_and_unsupported_paths_reject_it(self):
    """A one-element `mlp_activations` means linear; paths that ignore `mlp_activations[1]` reject it."""
    block, _ = self._block(self._cfg(mlp_activations=["silu"]))
    self.assertEqual(block.up_activation_name, "linear")

    class _WithOverrides:
      """Config proxy: `te_moe_block=True` is rejected by config validation on CPU hosts."""

      def __init__(self, base, **overrides):
        self._base, self._overrides = base, overrides

      def __getattr__(self, name):
        return self._overrides[name] if name in self._overrides else getattr(self._base, name)

    situ_cfg = self._cfg(mlp_activations=["situ_gate", "situ_linear"])
    for overrides, msg in (
        ({"te_moe_block": True}, "fused MoE kernels"),
        ({"attention": "vllm_rpa"}, "fused MoE kernels"),
        ({"decoder_block": DecoderBlockType.GPT_OSS}, "clipped-SwiGLU"),
        ({"mlp_activations_limit": 7.0}, "clipped-SwiGLU"),
    ):
      with self.subTest(**{k: str(v) for k, v in overrides.items()}), self.assertRaisesRegex(ValueError, msg):
        self._block(_WithOverrides(situ_cfg, **overrides))

  @parameterized.named_parameters(("sparse_ragged_dot", True), ("dense", False))
  def test_router_reads_gate_inputs_of_a_different_width(self, sparse_matmul):
    """The router reads `gate_inputs` (width `moe_router_input_dim`); experts read the latent input."""
    cfg = self._cfg(
        moe_expert_input_dim=self._LATENT,
        moe_router_input_dim=self._EMB,
        mlp_activations=["situ_gate", "situ_linear"],
        sparse_matmul=sparse_matmul,
    )
    block, mesh = self._block(cfg)
    self.assertEqual(block.gate.kernel.shape, (self._EMB, self._E))
    self.assertEqual(block.wi_0.shape, (self._E, self._LATENT, self._MLP))

    batch = int(cfg.per_device_batch_size) * jax.device_count()
    k1, k2 = jax.random.split(jax.random.PRNGKey(0))
    x = jax.random.normal(k1, (batch, self._SEQ, self._LATENT), jnp.float32)
    h = jax.random.normal(k2, (batch, self._SEQ, self._EMB), jnp.float32)
    with mesh:
      out, _, _ = block(x, gate_inputs=h)
      with self.assertRaisesRegex(ValueError, "gate_inputs"):
        block(x)

    # Reference: Mixtral routing (top-k on the router logits, softmax over the selected k) on
    # `h`, SiTU experts on `x`.
    logits = jnp.einsum("bsd,de->bse", h, block.gate.kernel[...])
    top_w, top_i = jax.lax.top_k(logits, self._K)
    top_w = jax.nn.softmax(top_w, axis=-1)
    gate = jnp.einsum("bsd,edm->bsem", x, block.wi_0[...])
    up = jnp.einsum("bsd,edm->bsem", x, block.wi_1[...])
    per_expert = jnp.einsum("bsem,emd->bsed", linears.situ_gate(gate) * linears.situ_linear(up), block.wo[...])
    selected = jnp.take_along_axis(per_expert, top_i[..., None], axis=2)
    expected = jnp.einsum("bsk,bskd->bsd", top_w, selected)
    np.testing.assert_allclose(out, expected, rtol=1e-4, atol=1e-5)

  def test_kimi_k3_gate_returns_pre_bias_logits_and_keeps_bias_out_of_params(self):
    """kimi-k3's gate follows DeepSeek-V3: pre-bias scores are returned and the bias is a `MoEBiasVar`."""
    for model_name, bias_type, has_pre_bias in (
        ("kimi-k3", moe.MoEBiasVar, True),
        ("kimi-k2-1t", moe.MoEBiasVar, True),
        ("mixtral-8x7b", nnx.Param, False),
    ):
      with self.subTest(model_name=model_name):
        gate = moe.GateLogit(
            in_features_shape=self._EMB,
            out_features_shape=self._E,
            model_name=model_name,
            mesh=None,
            rngs=nnx.Rngs(0),
            kernel_axes=("embed", None),
            use_bias=True,
            score_func="sigmoid",
        )
        self.assertIs(type(gate.bias), bias_type)
        self.assertEqual("bias" in dict(nnx.state(gate, nnx.Param)), not has_pre_bias)
        _, pre_bias = gate(jnp.ones((1, 2, self._EMB), jnp.float32))
        self.assertEqual(pre_bias is not None, has_pre_bias)

  def test_gate_matmul_precision_defaults_to_matmul_precision(self):
    """Empty `gate_matmul_precision` preserves non-DS4.1 gate precision and StableHLO; setting it overrides only the gate."""
    cfg_default = self._cfg(
        dtype="bfloat16",
        weight_dtype="bfloat16",
        matmul_precision="default",
        float32_gate_logits=True,
        sparse_matmul=False,
        capacity_factor=-1.0,
    )
    self.assertEqual(cfg_default.gate_matmul_precision, "")
    block_default, mesh = self._block(cfg_default)
    self.assertEqual(block_default.gate.dtype, jnp.float32)
    self.assertEqual(block_default.gate.matmul_precision, cfg_default.matmul_precision)

    # Reference block constructed with explicit `matmul_precision` matching pre-flag behavior.
    block_ref, _ = self._block(cfg_default)
    block_ref.gate.matmul_precision = cfg_default.matmul_precision

    x = jnp.ones((jax.device_count(), self._SEQ, self._EMB), dtype=jnp.bfloat16)

    def lower_stablehlo(blk):
      graphdef, state = nnx.split(blk)

      @jax.jit
      def fn(st, inp):
        merged = nnx.merge(graphdef, st)
        out, lb, _ = merged(inp)
        return out, lb

      with jax.set_mesh(mesh):
        return fn.lower(state, x).as_text("stablehlo")

    hlo_default = lower_stablehlo(block_default)
    hlo_ref = lower_stablehlo(block_ref)
    self.assertEqual(hlo_default, hlo_ref)
    dot_lines_default = [ln.strip() for ln in hlo_default.splitlines() if "stablehlo.dot_general" in ln]
    self.assertGreaterEqual(len(dot_lines_default), 4)
    self.assertIn("precision = [DEFAULT, DEFAULT]", dot_lines_default[0])

    # Positive control: overriding `gate_matmul_precision="highest"` upgrades only the router gate dot_general.
    cfg_hi = self._cfg(
        dtype="bfloat16",
        weight_dtype="bfloat16",
        matmul_precision="default",
        gate_matmul_precision="highest",
        float32_gate_logits=True,
        sparse_matmul=False,
        capacity_factor=-1.0,
    )
    block_hi, _ = self._block(cfg_hi)
    self.assertEqual(block_hi.gate.matmul_precision, "highest")
    hlo_hi = lower_stablehlo(block_hi)
    dot_lines_hi = [ln.strip() for ln in hlo_hi.splitlines() if "stablehlo.dot_general" in ln]
    self.assertEqual(len(dot_lines_hi), len(dot_lines_default))
    self.assertIn("precision = [HIGHEST, HIGHEST]", dot_lines_hi[0])
    for expert_dot in dot_lines_hi[1:]:
      self.assertIn("precision = [DEFAULT, DEFAULT]", expert_dot)


class _MoeFsdpBackwardReduceScatterBase(unittest.TestCase):
  """Shared cases for the forward-only scanned weight barrier and the in-shard_map FSDP backward reduce-scatter."""

  @classmethod
  def _has_prim_jaxpr(cls, jaxpr_or_closed, prim_name: str) -> bool:
    jaxpr = jaxpr_or_closed.jaxpr if isinstance(jaxpr_or_closed, ClosedJaxpr) else jaxpr_or_closed
    for eqn in jaxpr.eqns:
      if eqn.primitive.name == prim_name:
        return True
      for sub in jax.tree_util.tree_leaves(eqn.params, is_leaf=lambda p: isinstance(p, (Jaxpr, ClosedJaxpr))):
        if isinstance(sub, (Jaxpr, ClosedJaxpr)) and cls._has_prim_jaxpr(sub, prim_name):
          return True
    return False

  @staticmethod
  def _pad_spec(spec: P, ndim: int) -> tuple[tuple[str, ...], ...]:
    parts = tuple(spec.partitions if isinstance(spec, P) else spec)
    return tuple(sharding.mesh_axes_for_dim(d) for d in parts) + ((),) * (ndim - len(parts))

  def _check_fsdp_all_gather_major_rs(self):
    """Checks `_fsdp_all_gather_major_rs` numerics, gradient sharding and collectives (`check_vma`, co-axes, `dim=-1`)."""
    n_dev = len(jax.devices())
    if n_dev >= 4:
      mesh = Mesh(np.array(jax.devices()[:n_dev]).reshape(n_dev // 2, 2), ("fsdp", "context"))
      gather_axes = ("fsdp", "context")
    else:
      mesh = Mesh(np.array(jax.devices()[:n_dev]), ("fsdp",))
      gather_axes = "fsdp"
    # Choose a per-shard slice size not divisible by 16 (e.g. 36 * n_dev -> 36 % 16 == 4) and >= (8, 128) minor tiles.
    d_non16 = 36 * n_dev
    m_dim = 128
    num_e = 8
    key = jax.random.PRNGKey(0)
    x_full = jax.random.normal(key, (n_dev * 16, d_non16), dtype=jnp.bfloat16) * 0.2
    w_wi_full = (jax.random.normal(jax.random.PRNGKey(1), (num_e, d_non16, m_dim), dtype=jnp.float32) * 0.05).astype(
        jnp.bfloat16
    )
    w_wo_full = (jax.random.normal(jax.random.PRNGKey(2), (num_e, m_dim, d_non16), dtype=jnp.float32) * 0.05).astype(
        jnp.bfloat16
    )
    cot_full = jax.random.normal(jax.random.PRNGKey(3), (n_dev * 16, d_non16), dtype=jnp.bfloat16)

    x_shd = jax.device_put(x_full, jax.sharding.NamedSharding(mesh, P(gather_axes, None)))
    wi_shd = jax.device_put(w_wi_full, jax.sharding.NamedSharding(mesh, P(None, gather_axes, None)))
    wo_shd = jax.device_put(w_wo_full, jax.sharding.NamedSharding(mesh, P(None, None, gather_axes)))
    cot_shd = jax.device_put(cot_full, jax.sharding.NamedSharding(mesh, P(gather_axes, None)))

    @functools.partial(
        jax.shard_map,
        mesh=mesh,
        in_specs=(P(gather_axes, None), P(None, gather_axes, None), P(None, None, gather_axes)),
        out_specs=P(gather_axes, None),
        check_vma=True,
    )
    def sharded_fn(x_loc, wi_loc, wo_loc):
      wi = moe._fsdp_all_gather_major_rs(wi_loc, gather_axes, 1)  # pylint: disable=protected-access
      wo = moe._fsdp_all_gather_major_rs(wo_loc, gather_axes, -1)  # pylint: disable=protected-access
      gs = jnp.full((num_e,), x_loc.shape[0] // num_e, dtype=jnp.int32)
      h = jax.lax.ragged_dot(x_loc, wi, gs, preferred_element_type=jnp.bfloat16)
      return jax.lax.ragged_dot(jax.nn.silu(h), wo, gs, preferred_element_type=jnp.bfloat16)

    def loss_sharded(x_in, wi_in, wo_in):
      return jnp.mean(sharded_fn(x_in, wi_in, wo_in).astype(jnp.float32) * cot_shd.astype(jnp.float32))

    def loss_ref(x_in, wi_in, wo_in):
      chunks = []
      rows_per_shard = x_in.shape[0] // n_dev
      gs = jnp.full((num_e,), rows_per_shard // num_e, dtype=jnp.int32)
      for idx in range(n_dev):
        sl = slice(idx * rows_per_shard, (idx + 1) * rows_per_shard)
        h = jax.lax.ragged_dot(x_in[sl], wi_in, gs, preferred_element_type=jnp.bfloat16)
        chunks.append(jax.lax.ragged_dot(jax.nn.silu(h), wo_in, gs, preferred_element_type=jnp.bfloat16))
      out = jnp.concatenate(chunks, axis=0)
      return jnp.mean(out.astype(jnp.float32) * cot_full.astype(jnp.float32))

    vg_shd = jax.jit(jax.value_and_grad(loss_sharded, argnums=(0, 1, 2)))
    vg_ref = jax.jit(jax.value_and_grad(loss_ref, argnums=(0, 1, 2)))
    val_s, (dx_s, dwi_s, dwo_s) = vg_shd(x_shd, wi_shd, wo_shd)
    val_r, (dx_r, dwi_r, dwo_r) = vg_ref(x_full, w_wi_full, w_wo_full)

    tol = 3e-2
    np.testing.assert_allclose(np.asarray(val_s), np.asarray(val_r), rtol=tol, atol=tol)
    np.testing.assert_allclose(np.asarray(dx_s, np.float32), np.asarray(dx_r, np.float32), rtol=tol, atol=tol)
    np.testing.assert_allclose(np.asarray(dwi_s, np.float32), np.asarray(dwi_r, np.float32), rtol=tol, atol=tol)
    np.testing.assert_allclose(np.asarray(dwo_s, np.float32), np.asarray(dwo_r, np.float32), rtol=tol, atol=tol)
    self.assertEqual(self._pad_spec(dwi_s.sharding.spec, 3), self._pad_spec(P(None, gather_axes, None), 3))
    self.assertEqual(self._pad_spec(dwo_s.sharding.spec, 3), self._pad_spec(P(None, None, gather_axes), 3))

    hlo = vg_shd.lower(x_shd, wi_shd, wo_shd).compile().as_text()
    self.assertIn("reduce-scatter", hlo)
    expert_3d_shapes = (f"[{num_e},{d_non16},{m_dim}]", f"[{num_e},{m_dim},{d_non16}]")
    all_reduce_op_re = re.compile(r"\ball-reduce(?:-start)?\(")
    for line in hlo.splitlines():
      if all_reduce_op_re.search(line) and any(s in line for s in expert_3d_shapes):
        self.fail(f"Unexpected expert-weight all-reduce in HLO: {line}")

  def _run_routed_case(
      self, sub_name, emb_dim, weight_dtype, shard_mode, extra_cfg, wo_fsdp_dim=2, expect_reduce_scatter=True
  ):
    """Checks `RoutedMoE` parity with a data-parallel reference, gradient sharding and backward collectives."""
    n_dev = len(jax.devices())
    common_kwargs = {
        "per_device_batch_size": 1,
        "max_target_length": 32,
        "base_emb_dim": emb_dim,
        "base_mlp_dim": 128,
        "base_moe_mlp_dim": 128,
        "num_experts": 8,
        "num_experts_per_tok": 2,
        "megablox": False,
        "use_tokamax_gmm": False,
        "sparse_matmul": True,
        "dtype": "bfloat16",
        "weight_dtype": weight_dtype,
        "scan_layers": False,
        "shard_mode": shard_mode,
        "log_config": False,
    }
    cfg_overrides = {
        **common_kwargs,
        "ici_fsdp_parallelism": n_dev,
        "ici_data_parallelism": 1,
        **extra_cfg,
    }
    cfg = pyconfig.initialize(
        [None, get_test_config_path()],
        run_name=f"moe_fsdp_rs_{sub_name}",
        **cfg_overrides,
    )
    ref_overrides = {
        **common_kwargs,
        **{k: v for k, v in extra_cfg.items() if not k.startswith("ici_") and k != "use_ring_of_experts"},
        "shard_mode": "auto",
        "ici_fsdp_parallelism": 1,
        "ici_data_parallelism": n_dev,
    }
    ref_cfg = pyconfig.initialize(
        [None, get_test_config_path()],
        run_name=f"moe_fsdp_rs_ref_{sub_name}",
        **ref_overrides,
    )
    mesh = maxtext_utils.get_mesh_from_config(cfg)
    ref_mesh = maxtext_utils.get_mesh_from_config(ref_cfg)
    x_raw = jax.random.normal(
        jax.random.PRNGKey(10),
        (n_dev, cfg.max_target_length, emb_dim),
        dtype=jnp.bfloat16,
    )
    act_pspec = sharding.logical_to_mesh_axes(
        ("activation_batch", "activation_norm_length", "activation_embed"),
        mesh,
        rules=cfg.logical_axis_rules,
    )
    ref_act_pspec = sharding.logical_to_mesh_axes(
        ("activation_batch", "activation_norm_length", "activation_embed"),
        ref_mesh,
        rules=ref_cfg.logical_axis_rules,
    )
    x_shd = jax.device_put(x_raw, jax.sharding.NamedSharding(mesh, act_pspec))
    x_ref = jax.device_put(x_raw, jax.sharding.NamedSharding(ref_mesh, ref_act_pspec))

    with nn_partitioning.axis_rules(cfg.logical_axis_rules):
      model = moe.RoutedMoE(
          config=cfg,
          num_experts=cfg.num_experts,
          num_experts_per_tok=cfg.num_experts_per_tok,
          mesh=mesh,
          kernel_init=nd_dense_init(1.0, "fan_in", "truncated_normal"),
          kernel_axes=("embed", "mlp"),
          intermediate_dim=cfg.moe_mlp_dim,
          dtype=cfg.dtype,
          weight_dtype=cfg.weight_dtype,
          rngs=nnx.Rngs(11),
      )
      graphdef, params, rest = nnx.split(model, nnx.Param, ...)
      param_shardings = sharding.nnx_construct_named_sharding(params, mesh)
      params_shd = jax.tree.map(jax.device_put, params, param_shardings)

      def loss_opt(p, inp):
        out, _, _ = nnx.merge(graphdef, p, rest)(inp)
        return jnp.mean(out.astype(jnp.float32) ** 2)

      with jax.set_mesh(mesh):
        vg_opt = jax.jit(
            jax.value_and_grad(loss_opt, argnums=(0, 1)),
            out_shardings=(
                jax.sharding.NamedSharding(mesh, P()),
                (param_shardings, jax.sharding.NamedSharding(mesh, act_pspec)),
            ),
        )
        loss_o, (grads_o, dx_o) = vg_opt(params_shd, x_shd)
        hlo = vg_opt.lower(params_shd, x_shd).compile().as_text()
        grad_jaxpr = jax.make_jaxpr(jax.grad(loss_opt))(params_shd, x_shd)

    with nn_partitioning.axis_rules(ref_cfg.logical_axis_rules):
      ref_model = moe.RoutedMoE(
          config=ref_cfg,
          num_experts=ref_cfg.num_experts,
          num_experts_per_tok=ref_cfg.num_experts_per_tok,
          mesh=ref_mesh,
          kernel_init=nd_dense_init(1.0, "fan_in", "truncated_normal"),
          kernel_axes=("embed", "mlp"),
          intermediate_dim=ref_cfg.moe_mlp_dim,
          dtype=ref_cfg.dtype,
          weight_dtype=ref_cfg.weight_dtype,
          rngs=nnx.Rngs(11),
      )
      ref_graphdef, ref_params, ref_rest = nnx.split(ref_model, nnx.Param, ...)
      ref_shardings = sharding.nnx_construct_named_sharding(ref_params, ref_mesh)
      ref_params_shd = jax.tree.map(jax.device_put, ref_params, ref_shardings)

      def loss_ref(p, inp):
        out, _, _ = nnx.merge(ref_graphdef, p, ref_rest)(inp)
        return jnp.mean(out.astype(jnp.float32) ** 2)

      with jax.set_mesh(ref_mesh):
        vg_ref = jax.jit(jax.value_and_grad(loss_ref, argnums=(0, 1)))
        loss_r, (grads_r, dx_r) = vg_ref(ref_params_shd, x_ref)
        ref_hlo = vg_ref.lower(ref_params_shd, x_ref).compile().as_text()

    tol = 3e-2
    grads_o_dict = nnx.to_pure_dict(grads_o)
    grads_r_dict = nnx.to_pure_dict(grads_r)
    shd_dict = nnx.to_pure_dict(param_shardings)
    np.testing.assert_allclose(np.asarray(loss_o), np.asarray(loss_r), rtol=tol, atol=tol)
    np.testing.assert_allclose(np.asarray(dx_o, np.float32), np.asarray(dx_r, np.float32), rtol=tol, atol=tol)
    for w_name, fsdp_dim in (("wi_0", 1), ("wi_1", 1), ("wo", wo_fsdp_dim)):
      np.testing.assert_allclose(
          np.asarray(grads_o_dict[w_name], np.float32),
          np.asarray(grads_r_dict[w_name], np.float32),
          rtol=tol,
          atol=tol,
      )
      grad_padded = self._pad_spec(grads_o_dict[w_name].sharding.spec, 3)
      self.assertEqual(grad_padded, self._pad_spec(shd_dict[w_name].spec, 3))
      self.assertIn("fsdp", grad_padded[fsdp_dim])
      self.assertNotIn("fsdp", grad_padded[3 - fsdp_dim])

    # The explicit `psum_scatter` only exists when the weights are all-gathered inside the shard_map.
    self.assertEqual(self._has_prim_jaxpr(grad_jaxpr, "reduce_scatter"), expect_reduce_scatter)
    if not expect_reduce_scatter:
      return

    ep_size = max(1, extra_cfg.get("ici_expert_parallelism", 1))
    local_e = cfg.num_experts // ep_size
    local_expert_3d_shapes = (
        f"[{local_e},{emb_dim},{cfg.moe_mlp_dim}]",
        f"[{local_e},{cfg.moe_mlp_dim},{emb_dim}]",
    )
    ref_expert_3d_shapes = (
        f"[{cfg.num_experts},{emb_dim},{cfg.moe_mlp_dim}]",
        f"[{cfg.num_experts},{cfg.moe_mlp_dim},{emb_dim}]",
    )
    # Positive control: replicated data-parallel reference emits 3D expert-weight all-reduces; FSDP RS path does not.
    ar_re = re.compile(r"\ball-reduce(?:-start)?\(")
    self.assertTrue(
        any(ar_re.search(line) and any(s in line for s in ref_expert_3d_shapes) for line in ref_hlo.splitlines())
    )
    self.assertIn("reduce-scatter", hlo)
    # Only assert zero all-reduce for weights routed through `_fsdp_all_gather_major_rs`: on v5e/v6e,
    # XLA's own tuple `all-reduce-scatter` emitter may lower tiny boundary-aligned `wi` reduce-scatters
    # via an internal `all-reduce` sub-computation.
    fsdp_size = int(mesh.shape["fsdp"])
    wi_uses_rs = (emb_dim // fsdp_size) % 16 != 0
    checked_shapes = local_expert_3d_shapes if wi_uses_rs else (f"[{local_e},{cfg.moe_mlp_dim},{emb_dim}]",)
    for line in hlo.splitlines():
      if ar_re.search(line) and any(s in line for s in checked_shapes):
        self.fail(f"Unexpected expert-weight all-reduce in {sub_name}: {line}")

  def _run_scan_case(self, sub_name, emb_dim, extra_cfg=None):
    """Checks a 2-layer `lax.scan(jax.checkpoint(...))` bfloat16 `RoutedMoE` loop: no backward barrier or expert AR."""
    n_dev = len(jax.devices())
    common_kwargs = {
        "per_device_batch_size": 1,
        "max_target_length": 32,
        "base_emb_dim": emb_dim,
        "base_mlp_dim": 128,
        "base_moe_mlp_dim": 128,
        "num_experts": 8,
        "num_experts_per_tok": 2,
        "megablox": False,
        "use_tokamax_gmm": False,
        "sparse_matmul": True,
        "dtype": "bfloat16",
        "weight_dtype": "bfloat16",
        "scan_layers": True,
        "shard_mode": "auto",
        "log_config": False,
        **(extra_cfg or {}),
    }
    cfg = pyconfig.initialize(
        [None, get_test_config_path()],
        run_name=f"moe_scan_rs_{sub_name}",
        ici_fsdp_parallelism=n_dev,
        ici_data_parallelism=1,
        **common_kwargs,
    )
    ref_cfg = pyconfig.initialize(
        [None, get_test_config_path()],
        run_name=f"moe_scan_rs_ref_{sub_name}",
        ici_fsdp_parallelism=1,
        ici_data_parallelism=n_dev,
        **common_kwargs,
    )
    mesh = maxtext_utils.get_mesh_from_config(cfg)
    ref_mesh = maxtext_utils.get_mesh_from_config(ref_cfg)
    x_raw = jax.random.normal(
        jax.random.PRNGKey(20),
        (n_dev, cfg.max_target_length, emb_dim),
        dtype=jnp.bfloat16,
    )
    x_shd = jax.device_put(x_raw, jax.sharding.NamedSharding(mesh, P("fsdp", None, None)))
    x_ref = jax.device_put(x_raw, jax.sharding.NamedSharding(ref_mesh, P("data", None, None)))

    with nn_partitioning.axis_rules(cfg.logical_axis_rules):
      m0 = moe.RoutedMoE(
          config=cfg,
          num_experts=cfg.num_experts,
          num_experts_per_tok=cfg.num_experts_per_tok,
          mesh=mesh,
          kernel_init=nd_dense_init(1.0, "fan_in", "truncated_normal"),
          kernel_axes=("embed", "mlp"),
          intermediate_dim=cfg.moe_mlp_dim,
          dtype=cfg.dtype,
          weight_dtype=cfg.weight_dtype,
          rngs=nnx.Rngs(21),
      )
      m1 = moe.RoutedMoE(
          config=cfg,
          num_experts=cfg.num_experts,
          num_experts_per_tok=cfg.num_experts_per_tok,
          mesh=mesh,
          kernel_init=nd_dense_init(1.0, "fan_in", "truncated_normal"),
          kernel_axes=("embed", "mlp"),
          intermediate_dim=cfg.moe_mlp_dim,
          dtype=cfg.dtype,
          weight_dtype=cfg.weight_dtype,
          rngs=nnx.Rngs(22),
      )
      graphdef, p0, rest = nnx.split(m0, nnx.Param, ...)
      _, p1, _ = nnx.split(m1, nnx.Param, ...)
      param_shardings = sharding.nnx_construct_named_sharding(p0, mesh)
      p0_leaves, treedef = jax.tree_util.tree_flatten(p0)
      p1_leaves = jax.tree_util.tree_leaves(p1)
      shd_leaves = jax.tree_util.tree_leaves(param_shardings)
      stacked_shd = [jax.sharding.NamedSharding(mesh, P(None, *s.spec)) for s in shd_leaves]
      stacked_opt = [jax.device_put(jnp.stack([a, b], axis=0), ss) for a, b, ss in zip(p0_leaves, p1_leaves, stacked_shd)]

      def scan_body(carry, layer_leaves):
        constrained = [jax.lax.with_sharding_constraint(l, s) for l, s in zip(layer_leaves, shd_leaves)]
        p_layer = jax.tree_util.tree_unflatten(treedef, constrained)
        out, _, _ = nnx.merge(graphdef, p_layer, rest)(carry)
        return carry + out, None

      def scan_fwd_nocheckpoint(stacked_leaves, inp):
        y, _ = jax.lax.scan(scan_body, inp, stacked_leaves)
        return y

      def scan_fwd_opt(stacked_leaves, inp):
        y, _ = jax.lax.scan(jax.checkpoint(scan_body), inp, stacked_leaves)
        return y

      def loss_opt(stacked_leaves, inp):
        return jnp.mean(scan_fwd_opt(stacked_leaves, inp).astype(jnp.float32) ** 2)

      with jax.set_mesh(mesh):
        # Without remat, `vjp_fn` runs pure backward transpose (0 `optimization_barrier`s).
        fwd_jaxpr = jax.make_jaxpr(scan_fwd_nocheckpoint)(stacked_opt, x_shd)
        out_vjp, vjp_fn = jax.vjp(scan_fwd_nocheckpoint, stacked_opt, x_shd)
        bwd_jaxpr = jax.make_jaxpr(vjp_fn)(jnp.ones_like(out_vjp))
        self.assertTrue(self._has_prim_jaxpr(fwd_jaxpr, "optimization_barrier"))
        self.assertFalse(self._has_prim_jaxpr(bwd_jaxpr, "optimization_barrier"))

        vg_opt = jax.jit(jax.value_and_grad(loss_opt, argnums=(0, 1)))
        loss_o, (grads_o_leaves, dx_o) = vg_opt(stacked_opt, x_shd)
        hlo = vg_opt.lower(stacked_opt, x_shd).compile().as_text()

    with nn_partitioning.axis_rules(ref_cfg.logical_axis_rules):
      rm0 = moe.RoutedMoE(
          config=ref_cfg,
          num_experts=ref_cfg.num_experts,
          num_experts_per_tok=ref_cfg.num_experts_per_tok,
          mesh=ref_mesh,
          kernel_init=nd_dense_init(1.0, "fan_in", "truncated_normal"),
          kernel_axes=("embed", "mlp"),
          intermediate_dim=ref_cfg.moe_mlp_dim,
          dtype=ref_cfg.dtype,
          weight_dtype=ref_cfg.weight_dtype,
          rngs=nnx.Rngs(21),
      )
      rm1 = moe.RoutedMoE(
          config=ref_cfg,
          num_experts=ref_cfg.num_experts,
          num_experts_per_tok=ref_cfg.num_experts_per_tok,
          mesh=ref_mesh,
          kernel_init=nd_dense_init(1.0, "fan_in", "truncated_normal"),
          kernel_axes=("embed", "mlp"),
          intermediate_dim=ref_cfg.moe_mlp_dim,
          dtype=ref_cfg.dtype,
          weight_dtype=ref_cfg.weight_dtype,
          rngs=nnx.Rngs(22),
      )
      ref_graphdef, rp0, ref_rest = nnx.split(rm0, nnx.Param, ...)
      _, rp1, _ = nnx.split(rm1, nnx.Param, ...)
      ref_shardings = sharding.nnx_construct_named_sharding(rp0, ref_mesh)
      rp0_leaves, ref_treedef = jax.tree_util.tree_flatten(rp0)
      rp1_leaves = jax.tree_util.tree_leaves(rp1)
      ref_shd_leaves = jax.tree_util.tree_leaves(ref_shardings)
      ref_stacked_shd = [jax.sharding.NamedSharding(ref_mesh, P(None, *s.spec)) for s in ref_shd_leaves]
      stacked_ref = [
          jax.device_put(jnp.stack([a, b], axis=0), ss) for a, b, ss in zip(rp0_leaves, rp1_leaves, ref_stacked_shd)
      ]

      def loss_ref(stacked_leaves, inp):
        def body_fn(carry, layer_leaves):
          p_layer = jax.tree_util.tree_unflatten(ref_treedef, layer_leaves)
          out, _, _ = nnx.merge(ref_graphdef, p_layer, ref_rest)(carry)
          return carry + out, None

        y, _ = jax.lax.scan(jax.checkpoint(body_fn), inp, stacked_leaves)
        return jnp.mean(y.astype(jnp.float32) ** 2)

      with jax.set_mesh(ref_mesh):
        vg_ref = jax.jit(jax.value_and_grad(loss_ref, argnums=(0, 1)))
        loss_r, (grads_r_leaves, dx_r) = vg_ref(stacked_ref, x_ref)

    tol = 3e-2
    np.testing.assert_allclose(np.asarray(loss_o), np.asarray(loss_r), rtol=tol, atol=tol)
    np.testing.assert_allclose(np.asarray(dx_o, np.float32), np.asarray(dx_r, np.float32), rtol=tol, atol=tol)
    grads_o_dict = nnx.to_pure_dict(jax.tree_util.tree_unflatten(treedef, grads_o_leaves))
    grads_r_dict = nnx.to_pure_dict(jax.tree_util.tree_unflatten(ref_treedef, grads_r_leaves))
    for w_name, fsdp_dim in (("wi_0", 2), ("wi_1", 2), ("wo", 3)):
      np.testing.assert_allclose(
          np.asarray(grads_o_dict[w_name], np.float32),
          np.asarray(grads_r_dict[w_name], np.float32),
          rtol=tol,
          atol=tol,
      )
      self.assertEqual(self._pad_spec(grads_o_dict[w_name].sharding.spec, 4)[fsdp_dim], ("fsdp",))

    expert_3d_shapes = (
        f"[{cfg.num_experts},{emb_dim},{cfg.moe_mlp_dim}]",
        f"[{cfg.num_experts},{cfg.moe_mlp_dim},{emb_dim}]",
    )
    self.assertIn("reduce-scatter", hlo)
    if (emb_dim // n_dev) % 128 != 0:
      all_reduce_op_re = re.compile(r"\ball-reduce(?:-start)?\(")
      for line in hlo.splitlines():
        if all_reduce_op_re.search(line) and any(s in line for s in expert_3d_shapes):
          self.fail(f"Unexpected expert-weight all-reduce in {sub_name}: {line}")


class MoeFsdpBackwardReduceScatterTest(_MoeFsdpBackwardReduceScatterBase):
  """CPU-mesh numerics, gradient sharding and collectives of the FSDP backward reduce-scatter path."""

  def setUp(self):
    super().setUp()
    if len(jax.devices()) < 2:
      self.skipTest("Requires at least 2 devices.")

  def test_fsdp_all_gather_major_rs_check_vma_and_no_all_reduce(self):
    self._check_fsdp_all_gather_major_rs()

  def test_routed_moe_non16_fsdp_parity_and_no_all_reduce(self):
    n_dev = len(jax.devices())
    cases = [
        ("non16_f32_auto", 36 * n_dev, "float32", "auto", {}),
        ("non16_f32_explicit", 36 * n_dev, "float32", "explicit", {}),
    ]
    if n_dev >= 4:
      cases.append(
          (
              "non16_cp2_fsdp",
              36 * n_dev,
              "float32",
              "auto",
              {"ici_context_parallelism": 2, "ici_fsdp_parallelism": n_dev // 2},
          )
      )
      cases.append(
          (
              "non16_ep2_fsdp_roe",
              36 * (n_dev // 2),
              "float32",
              "auto",
              {
                  "ici_expert_parallelism": 2,
                  "ici_fsdp_parallelism": n_dev // 2,
                  "num_experts": 16,
                  "use_ring_of_experts": True,
              },
          )
      )
    for sub_name, emb_dim, weight_dtype, shard_mode, extra_cfg in cases:
      with self.subTest(case=sub_name):
        self._run_routed_case(sub_name, emb_dim, weight_dtype, shard_mode, extra_cfg)

  def test_routed_moe_wo_fsdp_on_mlp_reduce_scatters_mlp_dim(self):
    """`moe_wo_fsdp_on_mlp` moves wo's FSDP sharding from its embed dimension (2) to its mlp dimension (1)."""
    n_dev = len(jax.devices())
    extra_cfg = {
        "custom_mesh_and_rule": "cp-as-ep",
        "moe_wo_fsdp_on_mlp": True,
        "base_mlp_dim": 36 * n_dev,
        "base_moe_mlp_dim": 36 * n_dev,
    }
    for sub_name, shard_mode in (("wo_fsdp_on_mlp_auto", "auto"), ("wo_fsdp_on_mlp_explicit", "explicit")):
      with self.subTest(case=sub_name):
        self._run_routed_case(sub_name, 36 * n_dev, "float32", shard_mode, extra_cfg, wo_fsdp_dim=1)

  def test_routed_moe_flag_off_or_non_tpu_hardware_keeps_boundary_all_gather(self):
    """`moe_fsdp_grad_reduce_scatter=False` and non-TPU `hardware` keep the boundary all-gather, same numerics."""
    n_dev = len(jax.devices())
    for sub_name, extra_cfg in (
        ("flag_off", {"moe_fsdp_grad_reduce_scatter": False}),
        ("hardware_gpu", {"hardware": "gpu"}),
        ("hardware_cpu", {"hardware": "cpu"}),
    ):
      with self.subTest(case=sub_name):
        self._run_routed_case(sub_name, 36 * n_dev, "float32", "auto", extra_cfg, expect_reduce_scatter=False)

  def test_scanned_checkpointed_bf16_routed_moe_no_bwd_barrier(self):
    self._run_scan_case("non16_bf16_scan", 36 * len(jax.devices()))

  def test_routed_moe_sublane_align_scales_with_dtype(self):
    """Dim-1 `sublane_align` scales with weight dtype (8 for float32, 16 for bfloat16)."""
    n_dev = len(jax.devices())
    emb_dim = 128 * n_dev
    for dt, mlp_per_shard, expect_reduce_scatter in (
        ("float32", 12, True),
        ("float32", 24, False),
        ("bfloat16", 24, True),
        ("bfloat16", 32, False),
    ):
      mlp_dim = mlp_per_shard * n_dev
      with self.subTest(dtype=dt, mlp_per_shard=mlp_per_shard):
        cfg = pyconfig.initialize(
            [None, get_test_config_path()],
            run_name=f"moe_sublane_align_{dt}_{mlp_per_shard}",
            per_device_batch_size=1,
            max_target_length=32,
            base_emb_dim=emb_dim,
            base_mlp_dim=mlp_dim,
            base_moe_mlp_dim=mlp_dim,
            num_experts=8,
            num_experts_per_tok=2,
            megablox=False,
            use_tokamax_gmm=False,
            sparse_matmul=True,
            dtype=dt,
            weight_dtype=dt,
            scan_layers=False,
            shard_mode="auto",
            ici_fsdp_parallelism=n_dev,
            ici_data_parallelism=1,
            custom_mesh_and_rule="cp-as-ep",
            moe_wo_fsdp_on_mlp=True,
            log_config=False,
        )
        mesh = maxtext_utils.get_mesh_from_config(cfg)
        act_pspec = sharding.logical_to_mesh_axes(
            ("activation_batch", "activation_norm_length", "activation_embed"),
            mesh,
            rules=cfg.logical_axis_rules,
        )
        x_shd = jax.device_put(
            jnp.zeros((n_dev, cfg.max_target_length, emb_dim), dtype=jnp.dtype(dt)),
            jax.sharding.NamedSharding(mesh, act_pspec),
        )
        with nn_partitioning.axis_rules(cfg.logical_axis_rules):
          model = moe.RoutedMoE(
              config=cfg,
              num_experts=cfg.num_experts,
              num_experts_per_tok=cfg.num_experts_per_tok,
              mesh=mesh,
              kernel_init=nd_dense_init(1.0, "fan_in", "truncated_normal"),
              kernel_axes=("embed", "mlp"),
              intermediate_dim=cfg.moe_mlp_dim,
              dtype=cfg.dtype,
              weight_dtype=cfg.weight_dtype,
              rngs=nnx.Rngs(11),
          )
          graphdef, params, rest = nnx.split(model, nnx.Param, ...)
          param_shardings = sharding.nnx_construct_named_sharding(params, mesh)
          params_shd = jax.tree.map(jax.device_put, params, param_shardings)

          def loss_opt(p, inp, gd=graphdef, r=rest):
            out, _, _ = nnx.merge(gd, p, r)(inp)
            return jnp.mean(out.astype(jnp.float32) ** 2)

          with jax.set_mesh(mesh):
            grad_jaxpr = jax.make_jaxpr(jax.grad(loss_opt))(params_shd, x_shd)
        self.assertEqual(self._has_prim_jaxpr(grad_jaxpr, "reduce_scatter"), expect_reduce_scatter)


@pytest.mark.tpu_only
class MoeFsdpBackwardReduceScatterTpuTest(_MoeFsdpBackwardReduceScatterBase):
  """The same cases compiled for TPU, where the tile layout decides whether XLA keeps the reduce-scatter."""

  def setUp(self):
    super().setUp()
    if len(jax.devices()) < 2:
      self.skipTest("Requires at least 2 devices.")
    # XLA folds or rewrites the weight-gradient collectives (AllReduceFolder, SparseCore offload) only at O2;
    # conftest defaults TPU tests to O0 and restores the level after each test.
    jax.config.update("jax_optimization_level", "O2")

  def test_fsdp_all_gather_major_rs_check_vma_and_no_all_reduce(self):
    self._check_fsdp_all_gather_major_rs()

  def test_routed_moe_fsdp_parity_and_no_all_reduce(self):
    n_dev = len(jax.devices())
    tokamax = {"use_tokamax_gmm": True, "max_target_length": 128}
    cases = [
        ("non16_tokamax_tpu", 36 * n_dev, {**tokamax}, 2),
        ("lane_unaligned_64_tpu", 64 * n_dev, {**tokamax}, 2),
        (
            "wo_fsdp_on_mlp_tpu",
            36 * n_dev,
            {
                **tokamax,
                "custom_mesh_and_rule": "cp-as-ep",
                "moe_wo_fsdp_on_mlp": True,
                "base_mlp_dim": 36 * n_dev,
                "base_moe_mlp_dim": 36 * n_dev,
            },
            1,
        ),
    ]
    if n_dev >= 4:
      cases.append(
          (
              "non16_ep2_fsdp_ra2a_tpu",
              68 * (n_dev // 2),
              {**tokamax, "ici_expert_parallelism": 2, "ici_fsdp_parallelism": n_dev // 2, "num_experts": 16},
              2,
          )
      )
    for sub_name, emb_dim, extra_cfg, wo_fsdp_dim in cases:
      with self.subTest(case=sub_name):
        self._run_routed_case(sub_name, emb_dim, "float32", "auto", extra_cfg, wo_fsdp_dim=wo_fsdp_dim)

  def test_scanned_checkpointed_bf16_routed_moe_no_bwd_barrier(self):
    n_dev = len(jax.devices())
    tokamax = {"use_tokamax_gmm": True, "max_target_length": 128}
    for sub_name, emb_dim in (("non16_bf16_scan_tpu", 36 * n_dev), ("aligned128_bf16_scan_tpu", 128 * n_dev)):
      with self.subTest(case=sub_name):
        self._run_scan_case(sub_name, emb_dim, extra_cfg=tokamax)


class LiveMoeDroppedFracPipelineTest(parameterized.TestCase):
  """Tests live moe.py -> train.py `moe_dropped_frac` telemetry and pytree consistency."""

  def test_live_moe_dropped_frac_pipeline_producer_to_consumer(self):
    """Proves non-mocked live moe.py -> train.py 'moe_dropped_frac' telemetry pipeline."""
    mesh = Mesh(np.array(jax.devices()[:1]), ("fsdp",))
    cfg = pyconfig.initialize(
        [None, get_test_config_path()],
        model_name="deepseek4.1-flash",
        override_model_config=True,
        num_experts=4,
        num_experts_per_tok=2,
        base_mlp_dim=32,
        base_moe_mlp_dim=32,
        base_emb_dim=64,
        sparse_matmul=False,
        skip_jax_distributed_system=True,
    )
    object.__setattr__(cfg, "ragged_buffer_factor", 1.0)
    with mesh:
      moe_block = moe.RoutedMoE(
          config=cfg,
          num_experts=4,
          num_experts_per_tok=2,
          mesh=mesh,
          kernel_init=attentions.nd_dense_init(1.0, "fan_in", "truncated_normal"),
          kernel_axes=("expert", "embed", "mlp"),
          rngs=nnx.Rngs(params=0),
          intermediate_dim=32,
      )
      b, s = 2, 8
      inputs = jnp.ones((b, s, 64), dtype=jnp.float32)

      # Positive test: with log_moe_dropped_frac=True, moe_dropped_frac is sowed and logged at step 0.
      object.__setattr__(cfg, "log_moe_dropped_frac", True)
      moe_block(inputs)
      intermediates = nnx.state(moe_block, nnx.Intermediate).to_pure_dict()
      dropped_values = maxtext_utils.collect_intermediates_by_suffix(intermediates, "moe_dropped_frac")
      self.assertGreater(len(dropped_values), 0, "moe_dropped_frac should be sowed by RoutedMoE")
      dropped_frac = jnp.concatenate([x.astype(jnp.float32) for x in dropped_values])
      metrics = {"moe_dropped_frac": dropped_frac}
      log_line = train._maybe_log_step0_moe_dropped_frac(cfg, step=0, start_step=0, metrics=metrics)  # pylint: disable=protected-access
      self.assertIsNotNone(log_line)
      self.assertIn("MOE_DROPPED_FRAC step=0", log_line)
      self.assertIn("ragged_buffer_factor=1.0", log_line)

      # Negative Control 1: step != start_step emits None (strictly step-0 only).
      self.assertIsNone(train._maybe_log_step0_moe_dropped_frac(cfg, step=1, start_step=0, metrics=metrics))  # pylint: disable=protected-access

      # Negative Control 2: with log_moe_dropped_frac=False, moe_dropped_frac is NOT sowed.
      moe_block_clean = moe.RoutedMoE(
          config=cfg,
          num_experts=4,
          num_experts_per_tok=2,
          mesh=mesh,
          kernel_init=attentions.nd_dense_init(1.0, "fan_in", "truncated_normal"),
          kernel_axes=("expert", "embed", "mlp"),
          rngs=nnx.Rngs(params=0),
          intermediate_dim=32,
      )
      object.__setattr__(cfg, "log_moe_dropped_frac", False)
      moe_block_clean(inputs)
      intermediates_clean = nnx.state(moe_block_clean, nnx.Intermediate).to_pure_dict()
      dropped_clean = maxtext_utils.collect_intermediates_by_suffix(intermediates_clean, "moe_dropped_frac")
      self.assertEqual(len(dropped_clean), 0)

  @parameterized.product(
      use_ring_of_experts=[True],
      log_moe_dropped_frac=[False, True],
      num_moe_token_chunks=[1],
  )
  def test_sparse_matmul_dropped_frac_pytree_across_ring_and_chunks(
      self,
      use_ring_of_experts: bool,
      log_moe_dropped_frac: bool,
      num_moe_token_chunks: int,
  ):
    """Verifies RouteOutput.dropped_frac pytree/shape across probe flag on ring_of_experts."""
    self._run_sparse_matmul_dropped_frac_pytree_case(
        use_ring_of_experts=use_ring_of_experts,
        log_moe_dropped_frac=log_moe_dropped_frac,
        num_moe_token_chunks=num_moe_token_chunks,
    )

  @parameterized.parameters(
      (False, False, 1),
      (False, False, 2),
      (False, True, 1),
      (False, True, 2),
      (True, False, 2),
      (True, True, 2),
  )
  @pytest.mark.scheduled_only
  def test_sparse_matmul_dropped_frac_pytree_across_ring_and_chunks_scheduled(
      self,
      use_ring_of_experts: bool,
      log_moe_dropped_frac: bool,
      num_moe_token_chunks: int,
  ):
    """Scheduled: non-ring and multi-chunk variants of dropped_frac pytree verification."""
    self._run_sparse_matmul_dropped_frac_pytree_case(
        use_ring_of_experts=use_ring_of_experts,
        log_moe_dropped_frac=log_moe_dropped_frac,
        num_moe_token_chunks=num_moe_token_chunks,
    )

  def _run_sparse_matmul_dropped_frac_pytree_case(
      self,
      *,
      use_ring_of_experts: bool,
      log_moe_dropped_frac: bool,
      num_moe_token_chunks: int,
  ):
    """Helper verifying RouteOutput.dropped_frac pytree/shape for one parameter tuple."""
    if jax.device_count() < 4:
      self.skipTest("Requires >= 4 host devices to sweep EP and chunked dropped_frac pytrees.")
    n_fsdp = jax.device_count() // 2
    cfg = _tiny_deepseek_config(
        f"dropped_frac_ring_{use_ring_of_experts}_log_{log_moe_dropped_frac}_chunks_{num_moe_token_chunks}",
        sparse_matmul=True,
        megablox=True,
        use_ragged_sort=use_ring_of_experts,
        use_ring_of_experts=use_ring_of_experts,
        log_moe_dropped_frac=log_moe_dropped_frac,
        num_moe_token_chunks=num_moe_token_chunks,
        ragged_buffer_factor=0.5,
        ici_expert_parallelism=2,
        ici_fsdp_parallelism=n_fsdp,
        num_experts=4,
        num_experts_per_tok=2,
        base_emb_dim=64,
        base_mlp_dim=64,
        base_moe_mlp_dim=64,
        max_target_length=8,
        per_device_batch_size=1.0,
        skip_jax_distributed_system=True,
    )
    mesh = Mesh(maxtext_utils.create_device_mesh(cfg), cfg.mesh_axes)
    bsz = int(round(cfg.per_device_batch_size * jax.device_count()))
    batch_sharding = jax.sharding.NamedSharding(mesh, P(("data", "fsdp", "expert"), None, None))
    with nn_partitioning.axis_rules(cfg.logical_axis_rules):
      block = moe.RoutedMoE(
          config=cfg,
          num_experts=cfg.num_experts,
          num_experts_per_tok=cfg.num_experts_per_tok,
          mesh=mesh,
          kernel_init=nd_dense_init(1.0, "fan_in", "truncated_normal"),
          kernel_axes=("embed", "mlp"),
          intermediate_dim=cfg.moe_mlp_dim,
          dtype=cfg.dtype,
          rngs=nnx.Rngs(params=0),
      )
    x = jax.device_put(
        jax.random.normal(
            jax.random.PRNGKey(0),
            (bsz, cfg.max_target_length, cfg.base_emb_dim),
            dtype=cfg.dtype,
        ),
        batch_sharding,
    )
    ra2a_ctx = (
        contextlib.nullcontext()
        if use_ring_of_experts
        else mock.patch.object(
            jax.lax,
            "ragged_all_to_all",
            side_effect=RequiredRaggedBufferFactorTest._cpu_ragged_all_to_all,  # pylint: disable=protected-access
        )
    )
    with (
        jax.set_mesh(mesh),
        nn_partitioning.axis_rules(cfg.logical_axis_rules),
        ra2a_ctx,
    ):
      out, _, _ = block(x)
      self.assertTrue(bool(jnp.all(jnp.isfinite(out))))
      intermediates = nnx.state(block, nnx.Intermediate).to_pure_dict()
      dropped = maxtext_utils.collect_intermediates_by_suffix(intermediates, "moe_dropped_frac")
      if log_moe_dropped_frac:
        self.assertEqual(len(dropped), 1)
        self.assertEqual(dropped[0].shape, (1,))
        val = float(dropped[0][0])
        self.assertGreaterEqual(val, 0.0)
        self.assertLessEqual(val, 1.0)
      else:
        self.assertEqual(len(dropped), 0)

  @parameterized.product(
      use_ring_of_experts=[True],
      num_moe_token_chunks=[1],
  )
  def test_sparse_matmul_dropped_frac_skewed_routing_positive_analytic(
      self,
      use_ring_of_experts: bool,
      num_moe_token_chunks: int,
  ):
    """Asserts exact positive analytical drop fraction (0.75) under skewed routing."""
    self._run_sparse_matmul_dropped_frac_skewed_analytic_case(
        use_ring_of_experts=use_ring_of_experts,
        num_moe_token_chunks=num_moe_token_chunks,
    )

  @parameterized.parameters((False, 1), (False, 2), (True, 2))
  @pytest.mark.scheduled_only
  def test_sparse_matmul_dropped_frac_skewed_routing_positive_analytic_scheduled(
      self,
      use_ring_of_experts: bool,
      num_moe_token_chunks: int,
  ):
    """Scheduled: non-ring and multi-chunk skewed analytical drop-fraction variants."""
    self._run_sparse_matmul_dropped_frac_skewed_analytic_case(
        use_ring_of_experts=use_ring_of_experts,
        num_moe_token_chunks=num_moe_token_chunks,
    )

  def _run_sparse_matmul_dropped_frac_skewed_analytic_case(
      self,
      *,
      use_ring_of_experts: bool,
      num_moe_token_chunks: int,
  ):
    """Helper asserting exact 0.75 drop fraction under skewed routing."""
    if jax.device_count() < 4:
      self.skipTest("Requires >= 4 host devices to exercise skewed EP drop fraction.")
    n_fsdp = jax.device_count() // 2
    cfg = _tiny_deepseek_config(
        f"dropped_frac_skew_{use_ring_of_experts}_chunks_{num_moe_token_chunks}",
        sparse_matmul=True,
        megablox=True,
        use_ragged_sort=use_ring_of_experts,
        use_ring_of_experts=use_ring_of_experts,
        log_moe_dropped_frac=True,
        num_moe_token_chunks=num_moe_token_chunks,
        ragged_buffer_factor=0.5,
        ici_expert_parallelism=2,
        ici_fsdp_parallelism=n_fsdp,
        num_experts=4,
        num_experts_per_tok=2,
        base_emb_dim=64,
        base_mlp_dim=64,
        base_moe_mlp_dim=64,
        max_target_length=8,
        per_device_batch_size=1.0,
        skip_jax_distributed_system=True,
    )
    mesh = Mesh(maxtext_utils.create_device_mesh(cfg), cfg.mesh_axes)
    bsz = int(round(cfg.per_device_batch_size * jax.device_count()))
    batch_sharding = jax.sharding.NamedSharding(mesh, P(("data", "fsdp", "expert"), None, None))
    with nn_partitioning.axis_rules(cfg.logical_axis_rules):
      block = moe.RoutedMoE(
          config=cfg,
          num_experts=cfg.num_experts,
          num_experts_per_tok=cfg.num_experts_per_tok,
          mesh=mesh,
          kernel_init=nd_dense_init(1.0, "fan_in", "truncated_normal"),
          kernel_axes=("embed", "mlp"),
          intermediate_dim=cfg.moe_mlp_dim,
          dtype=cfg.dtype,
          rngs=nnx.Rngs(params=0),
      )
    x = jax.device_put(
        jax.random.normal(
            jax.random.PRNGKey(0),
            (bsz, cfg.max_target_length, cfg.base_emb_dim),
            dtype=cfg.dtype,
        ),
        batch_sharding,
    )
    forced = jax.device_put(
        jnp.broadcast_to(jnp.array([0, 1], dtype=jnp.int32), (bsz, cfg.max_target_length, 2)),
        batch_sharding,
    )
    ra2a_ctx = (
        contextlib.nullcontext()
        if use_ring_of_experts
        else mock.patch.object(
            jax.lax,
            "ragged_all_to_all",
            side_effect=RequiredRaggedBufferFactorTest._cpu_ragged_all_to_all,  # pylint: disable=protected-access
        )
    )
    with (
        jax.set_mesh(mesh),
        nn_partitioning.axis_rules(cfg.logical_axis_rules),
        ra2a_ctx,
    ):
      out, _, _ = block(x, forced_routed_experts=forced)
      self.assertTrue(bool(jnp.all(jnp.isfinite(out))))
      intermediates = nnx.state(block, nnx.Intermediate).to_pure_dict()
      dropped = maxtext_utils.collect_intermediates_by_suffix(intermediates, "moe_dropped_frac")
      self.assertEqual(len(dropped), 1)
      # Routing all tokens to {0, 1} across 4 experts yields load=1.0 per active expert;
      # ragged_buffer_factor=0.5 caps capacity at 0.25, dropping 3/4 = 0.75 of assignments.
      self.assertAlmostEqual(float(dropped[0][0]), 0.75, places=5)

  def test_cp_as_ep_dualcore_expert_parallelism_name(self):
    """Verifies `cp-as-ep-dualcore` sets `fsdp` innermost and maps RoutedMoE EP to ('context', 'expert')."""
    cfg = _tiny_deepseek_config(
        "cp_as_ep_dualcore_ep_name",
        custom_mesh_and_rule="cp-as-ep-dualcore",
        ici_context_parallelism=1,
        ici_fsdp_parallelism=-1,
        ici_expert_parallelism=1,
        num_experts=4,
        num_experts_per_tok=2,
        base_emb_dim=64,
        base_mlp_dim=64,
        base_moe_mlp_dim=64,
        max_target_length=8,
        per_device_batch_size=1.0,
        skip_jax_distributed_system=True,
    )
    self.assertEqual(list(cfg.mesh_axes), ["data", "stage", "context", "expert", "fsdp"])
    mesh = Mesh(maxtext_utils.create_device_mesh(cfg), cfg.mesh_axes)
    with nn_partitioning.axis_rules(cfg.logical_axis_rules):
      block = moe.RoutedMoE(
          config=cfg,
          num_experts=cfg.num_experts,
          num_experts_per_tok=cfg.num_experts_per_tok,
          mesh=mesh,
          kernel_init=nd_dense_init(1.0, "fan_in", "truncated_normal"),
          kernel_axes=("embed", "mlp"),
          intermediate_dim=cfg.moe_mlp_dim,
          dtype=cfg.dtype,
          rngs=nnx.Rngs(params=0),
      )
    self.assertEqual(block._expert_parallelism_name, ("context", "expert"))  # pylint: disable=protected-access

  def test_sparse_matmul_dropped_frac_cp_as_ep_multiaxis(self):
    """Verifies global_dropped_frac handles multi-axis tuple EP names (`cp-as-ep`)."""
    if jax.device_count() < 4:
      self.skipTest("Requires >= 4 host devices to exercise cp-as-ep multi-axis EP.")
    n_fsdp = jax.device_count() // 2
    cfg = _tiny_deepseek_config(
        "dropped_frac_cp_as_ep",
        sparse_matmul=True,
        megablox=True,
        use_ragged_sort=True,
        use_ring_of_experts=True,
        log_moe_dropped_frac=True,
        custom_mesh_and_rule="cp-as-ep",
        ragged_buffer_factor=0.5,
        ici_context_parallelism=2,
        ici_fsdp_parallelism=n_fsdp,
        num_experts=4,
        num_experts_per_tok=2,
        base_emb_dim=64,
        base_mlp_dim=64,
        base_moe_mlp_dim=64,
        max_target_length=8,
        per_device_batch_size=1.0,
        skip_jax_distributed_system=True,
    )
    mesh = Mesh(maxtext_utils.create_device_mesh(cfg), cfg.mesh_axes)
    bsz = int(round(cfg.per_device_batch_size * jax.device_count()))
    batch_sharding = jax.sharding.NamedSharding(mesh, P(("data", "fsdp"), "context", None))
    with nn_partitioning.axis_rules(cfg.logical_axis_rules):
      block = moe.RoutedMoE(
          config=cfg,
          num_experts=cfg.num_experts,
          num_experts_per_tok=cfg.num_experts_per_tok,
          mesh=mesh,
          kernel_init=nd_dense_init(1.0, "fan_in", "truncated_normal"),
          kernel_axes=("embed", "mlp"),
          intermediate_dim=cfg.moe_mlp_dim,
          dtype=cfg.dtype,
          rngs=nnx.Rngs(params=0),
      )
    x = jax.device_put(
        jax.random.normal(
            jax.random.PRNGKey(0),
            (bsz, cfg.max_target_length, cfg.base_emb_dim),
            dtype=cfg.dtype,
        ),
        batch_sharding,
    )
    forced = jax.device_put(
        jnp.broadcast_to(jnp.array([0, 1], dtype=jnp.int32), (bsz, cfg.max_target_length, 2)),
        batch_sharding,
    )
    with jax.set_mesh(mesh), nn_partitioning.axis_rules(cfg.logical_axis_rules):
      out, _, _ = block(x, forced_routed_experts=forced)
      self.assertTrue(bool(jnp.all(jnp.isfinite(out))))
      intermediates = nnx.state(block, nnx.Intermediate).to_pure_dict()
      dropped = maxtext_utils.collect_intermediates_by_suffix(intermediates, "moe_dropped_frac")
      self.assertEqual(len(dropped), 1)
      self.assertAlmostEqual(float(dropped[0][0]), 0.75, places=5)

  @parameterized.product(use_ring_of_experts=[True])
  def test_sparse_matmul_dropped_frac_skewed_dp_shards(self, use_ring_of_experts: bool):
    """Verifies global_dropped_frac reduces across data-parallel shards with different drop rates."""
    self._run_sparse_matmul_dropped_frac_skewed_dp_shards_case(use_ring_of_experts=use_ring_of_experts)

  @parameterized.product(use_ring_of_experts=[False])
  @pytest.mark.scheduled_only
  def test_sparse_matmul_dropped_frac_skewed_dp_shards_scheduled(self, use_ring_of_experts: bool):
    """Scheduled: non-ring ragged_all_to_all variant of DP-skewed global_dropped_frac reduction."""
    self._run_sparse_matmul_dropped_frac_skewed_dp_shards_case(use_ring_of_experts=use_ring_of_experts)

  def _run_sparse_matmul_dropped_frac_skewed_dp_shards_case(self, *, use_ring_of_experts: bool):
    """Helper verifying DP-skewed global_dropped_frac reduction."""
    if jax.device_count() < 4:
      self.skipTest("Requires >= 4 host devices to exercise DP=2 x EP=2 skewed drop rates.")
    n_dp = jax.device_count() // 2
    cfg = _tiny_deepseek_config(
        f"dropped_frac_dp_skew_{use_ring_of_experts}",
        sparse_matmul=True,
        megablox=True,
        use_ragged_sort=use_ring_of_experts,
        use_ring_of_experts=use_ring_of_experts,
        log_moe_dropped_frac=True,
        ragged_buffer_factor=0.5,
        ici_data_parallelism=n_dp,
        ici_expert_parallelism=2,
        ici_fsdp_parallelism=1,
        num_experts=4,
        num_experts_per_tok=2,
        base_emb_dim=64,
        base_mlp_dim=64,
        base_moe_mlp_dim=64,
        max_target_length=8,
        per_device_batch_size=1.0,
        skip_jax_distributed_system=True,
    )
    mesh = Mesh(maxtext_utils.create_device_mesh(cfg), cfg.mesh_axes)
    bsz = int(round(cfg.per_device_batch_size * jax.device_count()))
    batch_sharding = jax.sharding.NamedSharding(mesh, P(("data", "expert"), None, None))
    with nn_partitioning.axis_rules(cfg.logical_axis_rules):
      block = moe.RoutedMoE(
          config=cfg,
          num_experts=cfg.num_experts,
          num_experts_per_tok=cfg.num_experts_per_tok,
          mesh=mesh,
          kernel_init=nd_dense_init(1.0, "fan_in", "truncated_normal"),
          kernel_axes=("embed", "mlp"),
          intermediate_dim=cfg.moe_mlp_dim,
          dtype=cfg.dtype,
          rngs=nnx.Rngs(params=0),
      )
    x = jax.device_put(
        jax.random.normal(
            jax.random.PRNGKey(0),
            (bsz, cfg.max_target_length, cfg.base_emb_dim),
            dtype=cfg.dtype,
        ),
        batch_sharding,
    )
    half = bsz // 2
    balanced_pair = jnp.array(
        [[0, 1], [2, 3], [0, 1], [2, 3], [0, 1], [2, 3], [0, 1], [2, 3]],
        dtype=jnp.int32,
    )
    f_dp0 = jnp.broadcast_to(balanced_pair, (half, cfg.max_target_length, 2))
    f_dp1 = jnp.broadcast_to(jnp.array([0, 1], dtype=jnp.int32), (bsz - half, cfg.max_target_length, 2))
    forced = jax.device_put(jnp.concatenate([f_dp0, f_dp1], axis=0), batch_sharding)
    ra2a_ctx = (
        contextlib.nullcontext()
        if use_ring_of_experts
        else mock.patch.object(
            jax.lax,
            "ragged_all_to_all",
            side_effect=RequiredRaggedBufferFactorTest._cpu_ragged_all_to_all,  # pylint: disable=protected-access
        )
    )
    with jax.set_mesh(mesh), nn_partitioning.axis_rules(cfg.logical_axis_rules), ra2a_ctx:
      out, _, _ = block(x, forced_routed_experts=forced)
      self.assertTrue(bool(jnp.all(jnp.isfinite(out))))
      intermediates = nnx.state(block, nnx.Intermediate).to_pure_dict()
      dropped = maxtext_utils.collect_intermediates_by_suffix(intermediates, "moe_dropped_frac")
      self.assertEqual(len(dropped), 1)
      # DP shard 0 drops 0.50 (buffer_size=4 vs load=8/expert) and DP shard 1 drops 0.75 (24/32); global = 0.625.
      self.assertAlmostEqual(float(dropped[0][0]), 0.625, places=5)

  def test_global_dropped_frac_check_vma_ep1(self):
    """Verifies global_dropped_frac does not fail check_vma=True on size-1 EP axes."""
    if jax.device_count() < 4:
      self.skipTest("Requires >= 4 host devices to test check_vma=True with FSDP.")
    cfg = _tiny_deepseek_config(
        "dropped_frac_check_vma_ep1",
        sparse_matmul=True,
        megablox=False,
        use_ragged_sort=False,
        use_ring_of_experts=False,
        log_moe_dropped_frac=True,
        check_vma=True,
        ici_fsdp_parallelism=jax.device_count(),
        ici_expert_parallelism=1,
        num_experts=4,
        num_experts_per_tok=2,
        base_emb_dim=64,
        base_mlp_dim=64,
        base_moe_mlp_dim=64,
        max_target_length=8,
        per_device_batch_size=1.0,
        skip_jax_distributed_system=True,
    )
    object.__setattr__(cfg, "ragged_buffer_factor", 0.5)
    mesh = Mesh(maxtext_utils.create_device_mesh(cfg), cfg.mesh_axes)
    bsz = int(round(cfg.per_device_batch_size * jax.device_count()))
    batch_sharding = jax.sharding.NamedSharding(mesh, P("fsdp", None, None))
    with nn_partitioning.axis_rules(cfg.logical_axis_rules):
      block = moe.RoutedMoE(
          config=cfg,
          num_experts=cfg.num_experts,
          num_experts_per_tok=cfg.num_experts_per_tok,
          mesh=mesh,
          kernel_init=nd_dense_init(1.0, "fan_in", "truncated_normal"),
          kernel_axes=("embed", "mlp"),
          intermediate_dim=cfg.moe_mlp_dim,
          dtype=cfg.dtype,
          rngs=nnx.Rngs(params=0),
      )
    x = jax.device_put(
        jax.random.normal(
            jax.random.PRNGKey(0),
            (bsz, cfg.max_target_length, cfg.base_emb_dim),
            dtype=cfg.dtype,
        ),
        batch_sharding,
    )
    with jax.set_mesh(mesh), nn_partitioning.axis_rules(cfg.logical_axis_rules):
      out, _, _ = block(x)
      self.assertTrue(bool(jnp.all(jnp.isfinite(out))))
      intermediates = nnx.state(block, nnx.Intermediate).to_pure_dict()
      dropped = maxtext_utils.collect_intermediates_by_suffix(intermediates, "moe_dropped_frac")
      self.assertEqual(len(dropped), 1)
      self.assertAlmostEqual(float(dropped[0][0]), 0.0, places=5)

  def test_moe_dropless_fallback_layer_with_dropped_frac(self):
    """Verifies moe_dropless_fallback='layer' + log_moe_dropped_frac across both lax.cond branches."""
    if jax.device_count() < 4:
      self.skipTest("Requires >= 4 host devices to test EP=2 x FSDP=2 layer fallback with dropped_frac.")
    cfg = _tiny_deepseek_config(
        "dropped_frac_layer_fallback",
        sparse_matmul=True,
        megablox=True,
        use_ragged_sort=True,
        use_ring_of_experts=True,
        moe_dropless_fallback="layer",
        ragged_buffer_factor=0.5,
        log_moe_dropped_frac=True,
        ici_fsdp_parallelism=jax.device_count() // 2,
        ici_expert_parallelism=2,
        num_experts=4,
        num_experts_per_tok=2,
        base_emb_dim=64,
        base_mlp_dim=64,
        base_moe_mlp_dim=64,
        max_target_length=16,
        per_device_batch_size=1.0,
        skip_jax_distributed_system=True,
    )
    mesh = Mesh(maxtext_utils.create_device_mesh(cfg), cfg.mesh_axes)
    bsz = int(round(cfg.per_device_batch_size * jax.device_count()))
    batch_sharding = jax.sharding.NamedSharding(mesh, P(("fsdp", "expert"), None, None))
    with nn_partitioning.axis_rules(cfg.logical_axis_rules):
      block = moe.RoutedMoE(
          config=cfg,
          num_experts=cfg.num_experts,
          num_experts_per_tok=cfg.num_experts_per_tok,
          mesh=mesh,
          kernel_init=nd_dense_init(1.0, "fan_in", "truncated_normal"),
          kernel_axes=("embed", "mlp"),
          intermediate_dim=cfg.moe_mlp_dim,
          dtype=cfg.dtype,
          rngs=nnx.Rngs(params=0),
      )
    x = jax.device_put(
        jax.random.normal(
            jax.random.PRNGKey(0),
            (bsz, cfg.max_target_length, cfg.base_emb_dim),
            dtype=cfg.dtype,
        ),
        batch_sharding,
    )
    overflow_forced = jax.device_put(
        jnp.broadcast_to(jnp.array([0, 1], dtype=jnp.int32), (bsz, cfg.max_target_length, 2)),
        batch_sharding,
    )
    with jax.set_mesh(mesh), nn_partitioning.axis_rules(cfg.logical_axis_rules):
      out_fb, _, _ = block(x, forced_routed_experts=overflow_forced)
      self.assertTrue(bool(jnp.all(jnp.isfinite(out_fb))))
      fb_inter = nnx.state(block, nnx.Intermediate).to_pure_dict()
      fb_flags = maxtext_utils.collect_intermediates_by_suffix(fb_inter, "moe_dropless_fallback")
      fb_dropped = maxtext_utils.collect_intermediates_by_suffix(fb_inter, "moe_dropped_frac")
      self.assertEqual(len(fb_flags), 1)
      self.assertTrue(bool(fb_flags[0][0]))
      self.assertEqual(len(fb_dropped), 1)
      self.assertEqual(fb_dropped[0].shape, (1,))
      self.assertAlmostEqual(float(fb_dropped[0][0]), 0.0, places=5)

    object.__setattr__(cfg, "ragged_buffer_factor", 1.5)
    with nn_partitioning.axis_rules(cfg.logical_axis_rules):
      block_capped = moe.RoutedMoE(
          config=cfg,
          num_experts=cfg.num_experts,
          num_experts_per_tok=cfg.num_experts_per_tok,
          mesh=mesh,
          kernel_init=nd_dense_init(1.0, "fan_in", "truncated_normal"),
          kernel_axes=("embed", "mlp"),
          intermediate_dim=cfg.moe_mlp_dim,
          dtype=cfg.dtype,
          rngs=nnx.Rngs(params=0),
      )
    balanced_pair = jnp.array([[0, 1], [2, 3]], dtype=jnp.int32)
    balanced_seq = jnp.tile(balanced_pair, (cfg.max_target_length // 2, 1))
    balanced_forced = jax.device_put(
        jnp.broadcast_to(balanced_seq, (bsz, cfg.max_target_length, 2)),
        batch_sharding,
    )
    with jax.set_mesh(mesh), nn_partitioning.axis_rules(cfg.logical_axis_rules):
      out_cap, _, _ = block_capped(x, forced_routed_experts=balanced_forced)
      self.assertTrue(bool(jnp.all(jnp.isfinite(out_cap))))
      cap_inter = nnx.state(block_capped, nnx.Intermediate).to_pure_dict()
      cap_flags = maxtext_utils.collect_intermediates_by_suffix(cap_inter, "moe_dropless_fallback")
      cap_dropped = maxtext_utils.collect_intermediates_by_suffix(cap_inter, "moe_dropped_frac")
      self.assertEqual(len(cap_flags), 1)
      self.assertFalse(bool(cap_flags[0][0]))
      self.assertEqual(len(cap_dropped), 1)
      self.assertEqual(cap_dropped[0].shape, (1,))
      self.assertAlmostEqual(float(cap_dropped[0][0]), 0.0, places=5)


class JaxRaggedDotGmmTailMaskTest(parameterized.TestCase):
  """Verifies `jax_ragged_dot_gmm` masks padded tail rows (`>= sum(group_sizes)`) in fwd and bwd."""

  @staticmethod
  def _build_cfg_and_mesh(
      *,
      dtype_name: str,
      use_ragged_sort: bool,
      wi_tile_fwd_batch_seq: int = 32,
      emb_dim: int = 16,
      sparse_matmul: bool = True,
      use_ring_of_experts: bool | None = None,
  ):
    """Builds a minimal `megablox=False` RoutedMoE config and device mesh."""
    n_dev = jax.device_count()
    use_ep = n_dev >= 2 and n_dev % 2 == 0
    ep_size = 2 if use_ep else 1
    fsdp_size = (n_dev // ep_size) if use_ep else 1
    data_size = 1 if use_ep else n_dev
    num_experts = 4 * ep_size
    roe = use_ep if use_ring_of_experts is None else use_ring_of_experts
    cfg = pyconfig.initialize(
        [None, get_test_config_path()],
        run_name="jax_ragged_dot_gmm_tail_mask_test",
        enable_checkpointing=False,
        skip_jax_distributed_system=True,
        model_name="mixtral-8x7b",
        override_model_config=True,
        ici_expert_parallelism=ep_size,
        ici_fsdp_parallelism=fsdp_size,
        ici_data_parallelism=data_size,
        num_experts=num_experts,
        num_experts_per_tok=2,
        base_emb_dim=emb_dim,
        base_mlp_dim=emb_dim,
        base_moe_mlp_dim=emb_dim,
        per_device_batch_size=1,
        max_target_length=8,
        dtype=dtype_name,
        weight_dtype=dtype_name,
        grad_dtype=dtype_name,
        matmul_precision="highest" if dtype_name == "float32" else "default",
        float32_gate_logits=True,
        sparse_matmul=sparse_matmul,
        megablox=False,
        use_ring_of_experts=roe,
        use_ragged_sort=use_ragged_sort,
        ragged_gather_fallback=use_ragged_sort,
        ragged_gather_reduce_fallback=use_ragged_sort,
        wi_tile_fwd_batch_seq=wi_tile_fwd_batch_seq,
        wi_tile_fwd_embed_dim=emb_dim,
        wi_tile_fwd_mlp_dim=emb_dim,
        wo_tile_fwd_batch_seq=wi_tile_fwd_batch_seq,
        wo_tile_fwd_embed_dim=emb_dim,
        wo_tile_fwd_mlp_dim=emb_dim,
    )
    mesh = Mesh(maxtext_utils.create_device_mesh(cfg), cfg.mesh_axes)
    return cfg, mesh, use_ep

  @staticmethod
  def _make_nan_tail_ragged_dot(
      orig_fn,
      *,
      inject_fwd_nan: bool,
      inject_bwd_nan: bool,
      poison_on_lhs_tail_nan: bool = False,
  ):
    """Wraps `jax.lax.ragged_dot` to emulate TPU XLA uninitialized tail rows in fwd and/or bwd."""
    calls = []

    def _wrapped(lhs, rhs, group_sizes, **kwargs):
      calls.append((lhs.shape, rhs.shape))

      @jax.custom_vjp
      def _impl(a, b, gs):
        out = orig_fn(a, b, gs, **kwargs)
        valid = (jnp.arange(out.shape[0], dtype=jnp.int32) < jnp.sum(gs, dtype=jnp.int32))[:, None]
        if poison_on_lhs_tail_nan:
          # Propagate any unmasked NaN in `lhs` tail rows into valid outputs via `0 * NaN = NaN`.
          out = out + jnp.sum(jnp.where(valid, jnp.zeros_like(a), a)) * jnp.zeros((), dtype=out.dtype)
        if inject_fwd_nan:
          out = jnp.where(valid, out, jnp.array(jnp.nan, dtype=out.dtype))
        return out

      def _fwd(a, b, gs):
        out, vjp_fn = jax.vjp(lambda x_l, y_r: orig_fn(x_l, y_r, gs, **kwargs), a, b)
        valid = (jnp.arange(out.shape[0], dtype=jnp.int32) < jnp.sum(gs, dtype=jnp.int32))[:, None]
        tail_probe = jnp.sum(jnp.where(valid, jnp.zeros_like(a), a))
        if poison_on_lhs_tail_nan:
          out = out + tail_probe * jnp.zeros((), dtype=out.dtype)
        if inject_fwd_nan:
          out = jnp.where(valid, out, jnp.array(jnp.nan, dtype=out.dtype))
        return out, (vjp_fn, valid, tail_probe)

      def _bwd(res, g_out):
        vjp_fn, valid, tail_probe = res
        d_a, d_b = vjp_fn(g_out)
        if poison_on_lhs_tail_nan:
          d_b = d_b + tail_probe * jnp.zeros((), dtype=d_b.dtype)
        if inject_bwd_nan:
          d_a = jnp.where(valid, d_a, jnp.array(jnp.nan, dtype=d_a.dtype))
        return d_a, d_b, None

      _impl.defvjp(_fwd, _bwd)
      return _impl(lhs, rhs, group_sizes)

    return _wrapped, calls

  def _run_and_compare(
      self,
      *,
      dtype_name: str,
      use_ragged_sort: bool,
      inject_fwd_nan: bool,
      inject_bwd_nan: bool,
      nan_pad_inputs: bool,
      tol: float,
  ):
    """Compares forward outputs and gradients against a clean reference under tail-NaN injection."""
    if use_ragged_sort and jax.device_count() < 2:
      self.skipTest("use_ragged_sort with group_offset > 0 requires >= 2 devices.")
    wi_tile = 48 if nan_pad_inputs else 32
    cfg, mesh, use_ep = self._build_cfg_and_mesh(
        dtype_name=dtype_name,
        use_ragged_sort=use_ragged_sort,
        wi_tile_fwd_batch_seq=wi_tile,
    )
    batch = cfg.global_batch_size_to_train_on
    x = jax.random.normal(jax.random.PRNGKey(42), (batch, cfg.max_target_length, cfg.emb_dim), dtype=cfg.dtype)
    # Without EP, mask half the tokens so sum(group_sizes) < m inside the unpadded buffer.
    token_mask = None if use_ep else (jnp.arange(cfg.max_target_length)[None, :] < cfg.max_target_length // 2)
    if token_mask is not None:
      token_mask = jnp.broadcast_to(token_mask, (batch, cfg.max_target_length))
      x = jnp.where(token_mask[..., None], x, jnp.zeros_like(x))

    orig_ragged_dot = jax.lax.ragged_dot
    orig_maybe_pad = moe.max_utils.maybe_pad

    def _nan_maybe_pad(inputs, tile_size):
      padded, pad_amt = orig_maybe_pad(inputs, tile_size)
      if pad_amt > 0:
        padded = padded.at[inputs.shape[0] :].set(jnp.array(jnp.nan, dtype=padded.dtype))
      return padded, pad_amt

    with jax.set_mesh(mesh), nn_partitioning.axis_rules(cfg.logical_axis_rules):
      block = moe.RoutedMoE(
          config=cfg,
          num_experts=cfg.num_experts,
          num_experts_per_tok=cfg.num_experts_per_tok,
          mesh=mesh,
          kernel_init=nd_dense_init(1.0, "fan_in", "truncated_normal"),
          kernel_axes=("embed", None),
          intermediate_dim=cfg.moe_mlp_dim,
          dtype=cfg.dtype,
          weight_dtype=cfg.weight_dtype,
          rngs=nnx.Rngs(params=7),
      )
      gdef, params, rest = nnx.split(block, nnx.Param, ...)

      def _run():
        def _loss(p, inp):
          mod = nnx.merge(gdef, p, rest, copy=True)
          out, _, _ = mod(inp, token_mask=token_mask)
          return jnp.mean(out.astype(jnp.float32) ** 2), out

        return jax.jit(jax.value_and_grad(_loss, argnums=(0, 1), has_aux=True))(params, x)

      (loss_ref, out_ref), (gp_ref, gx_ref) = _run()

      wrapped_rd, calls = self._make_nan_tail_ragged_dot(
          orig_ragged_dot,
          inject_fwd_nan=inject_fwd_nan,
          inject_bwd_nan=inject_bwd_nan,
          poison_on_lhs_tail_nan=nan_pad_inputs,
      )
      pad_ctx = (
          mock.patch.object(moe.max_utils, "maybe_pad", side_effect=_nan_maybe_pad)
          if nan_pad_inputs
          else contextlib.nullcontext()
      )
      with mock.patch.object(jax.lax, "ragged_dot", side_effect=wrapped_rd), pad_ctx:
        (loss_got, out_got), (gp_got, gx_got) = _run()

    self.assertGreaterEqual(len(calls), 3)
    self.assertTrue(np.isfinite(float(loss_got)), f"Non-finite loss: {loss_got}")
    np.testing.assert_allclose(float(loss_got), float(loss_ref), rtol=tol, atol=tol)

    self.assertEqual(out_got.dtype, out_ref.dtype)
    out_ref_f = np.asarray(out_ref, dtype=np.float32)
    out_got_f = np.asarray(out_got, dtype=np.float32)
    self.assertTrue(np.all(np.isfinite(out_got_f)), "Non-finite forward output")
    np.testing.assert_allclose(out_got_f, out_ref_f, rtol=tol, atol=tol)

    for name, ref_arr, got_arr in (
        ("dx", gx_ref, gx_got),
        *(
            (jax.tree_util.keystr(path), r, g)
            for (path, r), g in zip(
                jax.tree_util.tree_leaves_with_path(gp_ref),
                jax.tree_util.tree_leaves(gp_got),
            )
        ),
    ):
      self.assertEqual(got_arr.dtype, ref_arr.dtype, f"Grad dtype mismatch for {name}")
      r_f = np.asarray(ref_arr, dtype=np.float32)
      g_f = np.asarray(got_arr, dtype=np.float32)
      self.assertTrue(np.all(np.isfinite(g_f)), f"Non-finite grad for {name}")
      np.testing.assert_allclose(g_f, r_f, rtol=tol, atol=tol, err_msg=f"Grad mismatch for {name}")

  @parameterized.named_parameters(
      ("float32_fwd_bwd_and_nan_inputs", "float32", False, True, True, True, 1e-5),
      ("bfloat16_fwd_and_bwd", "bfloat16", False, True, True, False, 1e-3),
      ("bfloat16_ragged_sort_group_offset", "bfloat16", True, True, True, False, 1e-3),
      ("float32_bwd_only_dlhs", "float32", False, False, True, False, 1e-5),
  )
  def test_masks_tail_nans(
      self,
      dtype_name,
      use_ragged_sort,
      inject_fwd_nan,
      inject_bwd_nan,
      nan_pad_inputs,
      tol,
  ):
    self._run_and_compare(
        dtype_name=dtype_name,
        use_ragged_sort=use_ragged_sort,
        inject_fwd_nan=inject_fwd_nan,
        inject_bwd_nan=inject_bwd_nan,
        nan_pad_inputs=nan_pad_inputs,
        tol=tol,
    )

  @pytest.mark.tpu_only
  def test_tpu_real_ragged_dot_padded_tail_finite_fwd_and_bwd(self):
    """Exercises real TPU XLA `jax.lax.ragged_dot` (`megablox=False`) with padded tails against dense MoE."""
    cfg_sparse, mesh, use_ep = self._build_cfg_and_mesh(
        dtype_name="bfloat16",
        use_ragged_sort=False,
        wi_tile_fwd_batch_seq=128,
        emb_dim=128,
        sparse_matmul=True,
        use_ring_of_experts=False,
    )
    cfg_dense, _, _ = self._build_cfg_and_mesh(
        dtype_name="bfloat16",
        use_ragged_sort=False,
        wi_tile_fwd_batch_seq=128,
        emb_dim=128,
        sparse_matmul=False,
        use_ring_of_experts=False,
    )
    batch = cfg_sparse.global_batch_size_to_train_on
    x = jax.random.normal(
        jax.random.PRNGKey(42), (batch, cfg_sparse.max_target_length, cfg_sparse.emb_dim), dtype=cfg_sparse.dtype
    )
    token_mask = (
        None if use_ep else (jnp.arange(cfg_sparse.max_target_length)[None, :] < cfg_sparse.max_target_length // 2)
    )
    if token_mask is not None:
      token_mask = jnp.broadcast_to(token_mask, (batch, cfg_sparse.max_target_length))
      x = jnp.where(token_mask[..., None], x, jnp.zeros_like(x))

    def _run_block(cfg, params_override=None):
      block = moe.RoutedMoE(
          config=cfg,
          num_experts=cfg.num_experts,
          num_experts_per_tok=cfg.num_experts_per_tok,
          mesh=mesh,
          kernel_init=nd_dense_init(1.0, "fan_in", "truncated_normal"),
          kernel_axes=("embed", None),
          intermediate_dim=cfg.moe_mlp_dim,
          dtype=cfg.dtype,
          weight_dtype=cfg.weight_dtype,
          rngs=nnx.Rngs(params=7),
      )
      gdef, params, rest = nnx.split(block, nnx.Param, ...)
      if params_override is not None:
        params = params_override

      def _loss(p, inp):
        out, _, _ = nnx.merge(gdef, p, rest, copy=True)(inp, token_mask=token_mask)
        return jnp.mean(out.astype(jnp.float32) ** 2), out

      return params, jax.jit(jax.value_and_grad(_loss, argnums=(0, 1), has_aux=True))(params, x)

    with jax.set_mesh(mesh), nn_partitioning.axis_rules(cfg_sparse.logical_axis_rules):
      params_sparse, ((loss_s, out_s), (gp_s, gx_s)) = _run_block(cfg_sparse)
      _, ((loss_d, out_d), (gp_d, gx_d)) = _run_block(cfg_dense, params_override=params_sparse)

    self.assertTrue(np.isfinite(float(loss_s)), f"Non-finite TPU ragged_dot loss: {loss_s}")
    np.testing.assert_allclose(float(loss_s), float(loss_d), rtol=2e-2, atol=2e-2)
    out_s_f, out_d_f = np.asarray(out_s, dtype=np.float32), np.asarray(out_d, dtype=np.float32)
    self.assertTrue(np.all(np.isfinite(out_s_f)), "Non-finite TPU ragged_dot forward output")
    np.testing.assert_allclose(out_s_f, out_d_f, rtol=2e-2, atol=2e-2)
    for name, ref_arr, got_arr in (
        ("dx", gx_d, gx_s),
        *(
            (jax.tree_util.keystr(path), r, g)
            for (path, r), g in zip(
                jax.tree_util.tree_leaves_with_path(gp_d),
                jax.tree_util.tree_leaves(gp_s),
            )
        ),
    ):
      r_f, g_f = np.asarray(ref_arr, dtype=np.float32), np.asarray(got_arr, dtype=np.float32)
      self.assertTrue(np.all(np.isfinite(g_f)), f"Non-finite TPU ragged_dot grad for {name}")
      np.testing.assert_allclose(
          g_f, r_f, rtol=0.0, atol=3e-2 * float(np.max(np.abs(r_f))) + 1e-5, err_msg=f"Grad mismatch for {name}"
      )


if __name__ == "__main__":
  absltest.main()
