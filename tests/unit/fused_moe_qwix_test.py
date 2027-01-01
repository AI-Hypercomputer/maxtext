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

# pylint: disable=missing-class-docstring,missing-function-docstring,unbalanced-tuple-unpacking

"""Tests for RoutedMoE.fused_moe_matmul (tpu-inference's fused MoE kernel) and the qwix boundary around it."""

import functools
import sys
import types
import unittest
from unittest import mock

from absl.testing import parameterized
from flax import nnx
from flax.linen import partitioning as nn_partitioning
import jax
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
import numpy as np
import pytest
import qwix

from maxtext.common import common_types as ctypes
from maxtext.configs import pyconfig
from maxtext.integration.vllm.convert_utils import compute_padded_moe_mlp_dim
from maxtext.kernels.megablox.pallas_mosaic_tpu_v2_gmm_kernel import swigluoai
from maxtext.layers import moe
from maxtext.layers import quantizations
from maxtext.layers.initializers import nd_dense_init
from maxtext.utils import model_creation_utils
from tests.utils.test_helpers import get_test_config_path

# A GPT-OSS MoE small enough for CPU. Its MLP dim, like GPT-OSS's 2880, needs padding for GMM_v2.
_GPT_OSS_EMB_DIM, _GPT_OSS_MLP_DIM, _GPT_OSS_NUM_EXPERTS, _GPT_OSS_TOP_K, _GPT_OSS_TOKENS = 64, 96, 4, 2, 8

# Mesh axes tpu-inference shards the fused kernel's MLP dim over in tensor-parallel mode
# (ShardingAxisNameBase.MLP_TENSOR in tpu_inference/layers/common/sharding.py).
_TPU_INFERENCE_MLP_TENSOR_AXES = ("attn_dp", "attn_dp_expert", "expert", "model", "dcp", "pcp")


def _assert_error_within(actual, ref, bound):
  """Every |actual - ref| stays under `bound`, which broadcasts against the arrays."""
  err = np.abs(np.asarray(actual - ref))
  np.testing.assert_array_less(err, np.broadcast_to(np.asarray(bound) + 1e-6, err.shape))


def _fp8_rule(**kwargs):
  return qwix.QtRule(
      module_path=".*",
      weight_qtype=jnp.float8_e4m3fn,
      act_qtype=jnp.float8_e4m3fn,
      op_names=("dot_general", "gmm", "ragged_dot"),
      **kwargs,
  )


class QuantizeWeightForFusedMoeTest(unittest.TestCase):
  """quantize_weight_for_fused_moe produces what the fused kernel takes."""

  def setUp(self):
    super().setUp()
    self.num_experts, self.in_dim, self.out_dim = 4, 256, 128
    self.kernel = jax.random.normal(jax.random.key(0), (self.num_experts, self.in_dim, self.out_dim), jnp.bfloat16)

  def test_no_rule_keeps_weight(self):
    weight, scale = quantizations.quantize_weight_for_fused_moe(self.kernel, None)
    self.assertIs(weight, self.kernel)
    self.assertIsNone(scale)

  def test_rule_without_weight_qtype_keeps_weight(self):
    rule = qwix.QtRule(module_path=".*", act_qtype=jnp.float8_e4m3fn)
    weight, scale = quantizations.quantize_weight_for_fused_moe(self.kernel, rule)
    self.assertIs(weight, self.kernel)
    self.assertIsNone(scale)

  def test_unsupported_qtype_keeps_weight(self):
    rule = qwix.QtRule(module_path=".*", weight_qtype=jnp.float8_e5m2)
    weight, scale = quantizations.quantize_weight_for_fused_moe(self.kernel, rule)
    self.assertIs(weight, self.kernel)
    self.assertIsNone(scale)

  def test_fp8_channelwise(self):
    weight, scale = quantizations.quantize_weight_for_fused_moe(self.kernel, _fp8_rule())
    self.assertEqual(weight.dtype, jnp.float8_e4m3fn)
    self.assertEqual(weight.shape, self.kernel.shape)
    # one scale per (expert, output column), laid out as the kernel expects
    self.assertEqual(scale.shape, (self.num_experts, 1, 1, self.out_dim))
    self.assertEqual(scale.dtype, jnp.float32)
    dequantized = weight.astype(jnp.float32) * scale[:, 0]
    ref = self.kernel.astype(jnp.float32)
    # fp8 e4m3 keeps 3 mantissa bits: the error is bounded by half an ulp of the column max
    col_max = jnp.max(jnp.abs(ref), axis=1, keepdims=True)
    _assert_error_within(dequantized, ref, col_max / 16)

  def test_fp8_blockwise_from_tile_size(self):
    weight, scale = quantizations.quantize_weight_for_fused_moe(self.kernel, _fp8_rule(tile_size=64))
    self.assertEqual(weight.dtype, jnp.float8_e4m3fn)
    self.assertEqual(scale.shape, (self.num_experts, self.in_dim // 64, 1, self.out_dim))
    blocks = weight.astype(jnp.float32).reshape(self.num_experts, self.in_dim // 64, 64, self.out_dim)
    dequantized = (blocks * scale).reshape(self.kernel.shape)
    ref = self.kernel.astype(jnp.float32)
    block_max = jnp.max(jnp.abs(ref.reshape(blocks.shape)), axis=2, keepdims=True)
    _assert_error_within(dequantized.reshape(blocks.shape), ref.reshape(blocks.shape), block_max / 16)

  def test_int8_channelwise(self):
    rule = qwix.QtRule(module_path=".*", weight_qtype=jnp.int8, op_names=("gmm",))
    weight, scale = quantizations.quantize_weight_for_fused_moe(self.kernel, rule)
    self.assertEqual(weight.dtype, jnp.int8)
    self.assertEqual(scale.shape, (self.num_experts, 1, 1, self.out_dim))
    dequantized = weight.astype(jnp.float32) * scale[:, 0]
    ref = self.kernel.astype(jnp.float32)
    col_max = jnp.max(jnp.abs(ref), axis=1, keepdims=True)
    _assert_error_within(dequantized, ref, col_max / 127)

  def test_fp4_and_int4_channelwise_and_blockwise(self):
    for qtype in (jnp.float4_e2m1fn, jnp.int4):
      for tile_size, expected_blocks in ((None, 1), (64, self.in_dim // 64)):
        with self.subTest(qtype=qtype, tile_size=tile_size):
          rule = qwix.QtRule(module_path=".*", weight_qtype=qtype, tile_size=tile_size, op_names=("gmm",))
          weight, scale = quantizations.quantize_weight_for_fused_moe(self.kernel, rule)
          self.assertEqual(weight.dtype, qtype)
          self.assertEqual(scale.shape, (self.num_experts, expected_blocks, 1, self.out_dim))

  def test_quantize_and_fake_quantize_weight_per_channel_fp4(self):
    for block_size, expected_blocks in ((None, 1), (64, self.in_dim // 64)):
      with self.subTest(block_size=block_size):
        q_w, scale = quantizations.quantize_weight_per_channel(
            self.kernel, weight_dtype=jnp.float4_e2m1fn, block_size=block_size
        )
        self.assertEqual(q_w.dtype, jnp.float4_e2m1fn)
        self.assertEqual(scale.shape, (self.num_experts, expected_blocks, self.out_dim))
        fake_q = quantizations.fake_quantize_weight_per_channel(
            self.kernel, weight_dtype=jnp.float4_e2m1fn, block_size=block_size
        )
        deq = quantizations.dequantize_weight(q_w, scale, compute_dtype=self.kernel.dtype)
        np.testing.assert_array_equal(np.asarray(fake_q), np.asarray(deq))
        grad = jax.grad(
            lambda w, bs=block_size: jnp.sum(
                quantizations.fake_quantize_weight_per_channel(w, weight_dtype=jnp.float4_e2m1fn, block_size=bs)
            )
        )(self.kernel)
        np.testing.assert_array_equal(np.asarray(grad), np.ones_like(np.asarray(self.kernel)))
        sds_w, sds_s = quantizations.quantize_weight_per_channel(
            jax.ShapeDtypeStruct(self.kernel.shape, self.kernel.dtype),
            weight_dtype=jnp.float4_e2m1fn,
            block_size=block_size,
        )
        self.assertEqual(sds_w.dtype, jnp.float4_e2m1fn)
        self.assertEqual(sds_s.shape, (self.num_experts, expected_blocks, self.out_dim))
    q_i4, _ = quantizations.quantize_weight_per_channel(self.kernel, weight_dtype=jnp.int4)
    self.assertEqual(q_i4.dtype, jnp.int4)
    with self.assertRaisesRegex(ValueError, "must be divisible by moe_weight_block_size"):
      quantizations.quantize_weight_per_channel(self.kernel, weight_dtype=jnp.float4_e2m1fn, block_size=63)

  def test_rejects_non_3d_weight(self):
    with self.assertRaises(ValueError):
      quantizations.quantize_weight_for_fused_moe(self.kernel[0], _fp8_rule())

  def test_rule_with_missing_attributes(self):
    """getattr fallback handles rules missing tile_size or calibration_method."""

    class MinimalRule:
      weight_qtype = jnp.float8_e4m3fn

    weight, scale = quantizations.quantize_weight_for_fused_moe(self.kernel, MinimalRule())
    self.assertEqual(weight.dtype, jnp.float8_e4m3fn)
    self.assertEqual(scale.shape, (self.num_experts, 1, 1, self.out_dim))


def _vllm_torchtpu_fp4_kmajor(w, block):
  """Verbatim copy of vllm-torchtpu's `quantize_to_native_fp4_kmajor` (pack=False) on a K-major [E, K, N] weight.

  Kept in JAX rather than ported to NumPy: XLA may lower `abs_max / 6` differently from NumPy's IEEE
  division (e.g. as a multiply by the reciprocal of the constant), and the rollout runs this JAX code.
  """
  size_k = w.shape[-2]
  num_blocks = size_k // block
  blocked = w.astype(jnp.float32).reshape(*w.shape[:-2], num_blocks, block, w.shape[-1])
  fp4_max = float(jnp.finfo(jnp.float4_e2m1fn).max)
  abs_max = jnp.max(jnp.abs(blocked), axis=-2, keepdims=True)
  scale = abs_max / fp4_max
  scale_inv = jnp.where(scale == 0, 0.0, 1.0 / scale)
  quantized = jnp.clip(blocked * scale_inv, -fp4_max, fp4_max).astype(jnp.float4_e2m1fn)
  quantized = quantized.reshape(*w.shape[:-2], size_k, w.shape[-1])
  return quantized, scale.astype(jnp.float32)


def _np_fp4_kmajor(w, block):
  """NumPy (IEEE division) version of the same recipe, for a loose cross-check of the JAX copy."""
  import ml_dtypes  # pylint: disable=import-outside-toplevel

  wf = np.asarray(w, np.float32)
  e, k, n = wf.shape
  blocked = wf.reshape(e, k // block, block, n)
  scale = (np.max(np.abs(blocked), axis=-2, keepdims=True) / np.float32(6.0)).astype(np.float32)
  scale_inv = np.divide(np.float32(1.0), scale, out=np.zeros_like(scale), where=scale != 0).astype(np.float32)
  q = np.clip(blocked * scale_inv, -6.0, 6.0).astype(np.float32).astype(ml_dtypes.float4_e2m1fn)
  return q.reshape(e, k, n), scale


class Fp4VllmParityTest(unittest.TestCase):
  """The FP4 path of quantize_weight_per_channel is byte-identical to vllm-torchtpu's FP4 requantization."""

  def _inputs(self):
    rng = np.random.default_rng(0)
    e, k, n = 3, 128, 40
    w = (rng.standard_normal((e, k, n)) * 0.02).astype(np.float32)
    w[0, :, 3] = 0.0  # all-zero channel: scale 0 and codes 0
    w[1, :64, 5] = 0.0  # all-zero K block (block 64)
    # Channels whose scale is exactly 1 (absmax 6) holding every e2m1 rounding midpoint, so ties must round
    # to even the same way.
    mids = np.array([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, 6.0], np.float32)
    col = np.resize(np.concatenate([mids, -mids]), k)
    w[2, :, 7] = col
    w[2, :, 8] = col * np.float32(0.5)  # scale 0.5: midpoints again after the reciprocal multiply
    w[2, :, 9] = col * np.float32(1.0 / 3.0)  # non power-of-two scale
    return w

  def test_matches_vllm_torchtpu_bytes(self):
    w32 = self._inputs()
    for dtype in (jnp.float32, jnp.bfloat16):
      for block in (None, 32, 64):
        with self.subTest(dtype=dtype, block=block):
          w = jnp.asarray(w32).astype(dtype)
          q, scale = jax.jit(
              lambda t, b=block: quantizations.quantize_weight_per_channel(
                  t, weight_dtype=jnp.float4_e2m1fn, block_size=b
              )
          )(w)
          ref_q, ref_scale = jax.jit(_vllm_torchtpu_fp4_kmajor, static_argnums=1)(w, block or w.shape[1])
          np.testing.assert_array_equal(np.asarray(q).view(np.uint8) & 0xF, np.asarray(ref_q).view(np.uint8) & 0xF)
          np.testing.assert_array_equal(
              np.asarray(scale).view(np.uint32), np.asarray(ref_scale).reshape(np.asarray(scale).shape).view(np.uint32)
          )
          # Against IEEE NumPy: scales within 1 float32 ulp, codes identical except at rounding ties.
          np_q, np_scale = _np_fp4_kmajor(np.asarray(w.astype(jnp.float32)), block or w.shape[1])
          np.testing.assert_array_max_ulp(np.asarray(scale), np_scale.reshape(np.asarray(scale).shape), maxulp=1)
          self.assertLess(np.mean((np.asarray(q).view(np.uint8) & 0xF) != (np.asarray(np_q).view(np.uint8) & 0xF)), 0.05)
          self.assertEqual(float(np.asarray(scale)[0, 0, 3]), 0.0)
          # The straight-through fake quantization sees exactly the same grid.
          fake = quantizations.fake_quantize_weight_per_channel(w, weight_dtype=jnp.float4_e2m1fn, block_size=block)
          deq = quantizations.dequantize_weight(q, scale, compute_dtype=w.dtype)
          np.testing.assert_array_equal(np.asarray(fake), np.asarray(deq))


def _vllm_torchtpu_quantize_tensor(tensor, quant_dtype, axis=-1, block_size=None):
  """JAX copy of vllm-torchtpu's `quantize_tensor` (layers/core/quantization.py) for float dtypes, use_ue8m0=False.

  vllm-torchtpu calls it on the float32 weights (its FP8 MoE requant dequantizes to float32 first), so pass float32.
  """
  block_size = block_size or tensor.shape[axis]
  info = jnp.finfo(quant_dtype)
  axis = axis % tensor.ndim
  moved = jnp.moveaxis(tensor, axis, -1)
  num_blocks = moved.shape[-1] // block_size
  blocked = moved.reshape(*moved.shape[:-1], num_blocks, block_size)
  abs_max = jnp.max(jnp.abs(blocked), axis=-1, keepdims=True)
  # "Use explicit fp32 reciprocal multiply for stable FP8 scale rounding."
  scale = abs_max * jnp.float32(1.0 / float(info.max))
  scale_inv = jnp.where(scale == 0, jnp.zeros_like(scale), 1.0 / scale)
  blocked_q = jnp.clip(blocked * scale_inv, float(info.min), float(info.max))
  tensor_q = jnp.moveaxis(blocked_q.reshape(moved.shape).astype(quant_dtype), -1, axis)
  scale = jnp.moveaxis(scale.astype(jnp.float32)[..., 0], -1, axis)
  return tensor_q, scale


class Fp8VllmParityTest(unittest.TestCase):
  """The FP8 path of quantize_weight_per_channel is byte-identical to vllm-torchtpu's FP8 requantization."""

  def _inputs(self):
    rng = np.random.default_rng(0)
    e, k, n = 3, 128, 40
    w = (rng.standard_normal((e, k, n)) * 0.02).astype(np.float32)
    w[0, :, 3] = 0.0  # all-zero channel: scale 0 and codes 0 (no 1e-12 floor)
    w[1, :64, 5] = 0.0  # all-zero K block (block 64 / 32)
    # A channel holding every e4m3 rounding midpoint below absmax 448 * 2^-10, so ties must round the same way.
    mids = np.array([1.0625, 1.1875, 2.125, 4.25, 8.5, 17.0, 34.0, 68.0, 136.0, 272.0, 448.0], np.float32)
    w[2, :, 7] = np.resize(np.concatenate([mids, -mids]), k) * np.float32(2.0**-10)
    w[2, :, 8] = w[2, :, 7] * np.float32(1.0 / 3.0)  # non power-of-two scale
    return w

  def test_matches_vllm_torchtpu_bytes(self):
    w32 = self._inputs()
    for dtype in (jnp.float32, jnp.bfloat16):
      for block in (None, 32, 64):
        with self.subTest(dtype=dtype, block=block):
          w = jnp.asarray(w32).astype(dtype)
          q, scale = jax.jit(lambda t, b=block: quantizations.quantize_weight_per_channel(t, block_size=b))(w)
          ref_q, ref_scale = jax.jit(
              lambda t, b=block: _vllm_torchtpu_quantize_tensor(t.astype(jnp.float32), jnp.float8_e4m3fn, 1, b)
          )(w)
          self.assertEqual(q.dtype, jnp.float8_e4m3fn)
          self.assertEqual(scale.dtype, jnp.float32)
          np.testing.assert_array_equal(np.asarray(q).view(np.uint8), np.asarray(ref_q).view(np.uint8))
          np.testing.assert_array_equal(
              np.asarray(scale).view(np.uint32), np.asarray(ref_scale).reshape(np.asarray(scale).shape).view(np.uint32)
          )
          self.assertEqual(float(np.asarray(scale)[0, 0, 3]), 0.0)
          np.testing.assert_array_equal(np.asarray(q, np.float32)[0, :, 3], 0.0)
          # The straight-through fake quantization is the dequantized rollout weight, (q * scale) in float32 then
          # cast, as vllm-torchtpu's `dequantize_tensor`. Compared as values: `w_q + (w - w)` turns -0.0 into +0.0.
          fake = jax.jit(lambda t, b=block: quantizations.fake_quantize_weight_per_channel(t, block_size=b))(w)
          kb = np.asarray(scale).shape[1]
          deq = (np.asarray(q, np.float32).reshape(3, kb, -1, 40) * np.asarray(scale)[:, :, None, :]).reshape(w.shape)
          np.testing.assert_array_equal(
              np.asarray(fake, np.float32), np.asarray(jnp.asarray(deq).astype(dtype), np.float32)
          )

  def test_fake_quantize_keeps_straight_through_gradient(self):
    w = jnp.asarray(self._inputs()).astype(jnp.bfloat16)
    grad = jax.grad(lambda t: jnp.sum(quantizations.fake_quantize_weight_per_channel(t).astype(jnp.float32)))(w)
    np.testing.assert_array_equal(np.asarray(grad, np.float32), np.ones(w.shape, np.float32))

  def test_tiny_channel_gets_zero_scale_and_codes(self):
    """A channel with 0 < absmax < qmax * FLT_MIN would get a subnormal scale: it must quantize like a zero channel
    (scale 0, codes 0, no NaN) whether or not the backend flushes float32 subnormals."""
    w = np.zeros((1, 4, 3), np.float32)
    w[0, :, 0] = [5e-38, -3e-38, 2e-38, 0.0]  # normal float32 values; absmax / 448 and absmax / 6 are subnormal
    w[0, :, 1] = [1.0, -2.0, 0.5, 3.0]
    for dtype in (jnp.float8_e4m3fn, jnp.float4_e2m1fn):
      with self.subTest(dtype=dtype):
        q, scale = jax.jit(lambda t, d=dtype: quantizations.quantize_weight_per_channel(t, weight_dtype=d))(
            jnp.asarray(w)
        )
        self.assertEqual(float(np.asarray(scale)[0, 0, 0]), 0.0)
        np.testing.assert_array_equal(np.asarray(q, np.float32)[0, :, 0], 0.0)
        self.assertGreater(float(np.asarray(scale)[0, 0, 1]), 0.0)
        fake = quantizations.fake_quantize_weight_per_channel(jnp.asarray(w), weight_dtype=dtype)
        self.assertFalse(np.any(np.isnan(np.asarray(fake, np.float32))))
        np.testing.assert_array_equal(np.asarray(fake, np.float32)[0, :, 0], 0.0)


class WithoutQwixInterceptionTest(unittest.TestCase):
  """The boundary hides the qwix rule (and its op rewriting) from whatever runs inside."""

  def test_rule_visible_outside_and_hidden_inside(self):
    seen = {}

    class Layer(nnx.Module):

      def __init__(self):
        self.w = nnx.Param(jnp.ones((32, 64), jnp.bfloat16))

      def __call__(self, x):
        seen["outside"] = quantizations.get_fused_moe_rule()

        def opaque(y):
          seen["inside"] = quantizations.get_fused_moe_rule()
          return jnp.dot(y, self.w[...], preferred_element_type=jnp.float32)

        out = quantizations.without_qwix_interception(opaque)(x)
        seen["after"] = quantizations.get_fused_moe_rule()
        return out

    x = jax.random.normal(jax.random.key(0), (8, 32), jnp.bfloat16)
    layer = qwix.quantize_model(Layer(), qwix.QtProvider([_fp8_rule()]), x)
    jaxpr = str(jax.make_jaxpr(layer)(x))

    self.assertIsNotNone(seen["outside"])
    self.assertIsNone(seen["inside"])
    self.assertIsNotNone(seen["after"])
    # the dot inside the boundary is left alone: no fp8 casts anywhere in the trace
    self.assertNotIn("float8", jaxpr)


def _fake_tpu_inference(fused_moe_func):
  """Stand-in for the tpu-inference modules fused_moe_matmul imports, with `fused_moe_func` as the kernel."""
  envs = types.SimpleNamespace(
      ENABLE_RS_KERNEL=False, USE_GMM_FUSED_RS_KERNEL=False, ONEHOT_MOE_PERMUTE_THRESHOLD=0, VLLM_MOE_CHUNK_SIZE=0
  )
  pkg = types.ModuleType("tpu_inference")
  pkg.envs = envs
  layers = types.ModuleType("tpu_inference.layers")
  common = types.ModuleType("tpu_inference.layers.common")
  gmm = types.ModuleType("tpu_inference.layers.common.fused_moe_gmm")
  gmm.fused_moe_func = fused_moe_func
  return {
      "tpu_inference": pkg,
      "tpu_inference.envs": envs,
      "tpu_inference.layers": layers,
      "tpu_inference.layers.common": common,
      "tpu_inference.layers.common.fused_moe_gmm": gmm,
  }


def _emulated_fused_moe_func(
    *,
    hidden_states,
    w1,
    w2,
    w1_scale,
    w2_scale,
    w1_bias,
    w2_bias,
    gating_output,
    topk,
    renormalize,
    mesh,
    use_ep,
    activation,
    scoring_fn,
    **unused_kwargs,
):
  """Pure-JAX stand-in for tpu-inference's unquantized `fused_moe_func`.

  It routes like the kernel (score function over all experts, top-k, renormalization) and, in
  tensor-parallel mode, gives every MLP shard its contiguous chunk of `w1` and `w1_bias`, whose first
  half is the gate and second half the up projection: the layout gmm_v2 reads.
  """
  del unused_kwargs
  assert w1_scale is None and w2_scale is None
  if activation != "swigluoai" or scoring_fn != "softmax":
    raise NotImplementedError(f"Unsupported {activation=}, {scoring_fn=}.")
  weights, experts = jax.lax.top_k(jax.nn.softmax(gating_output.astype(jnp.float32), axis=-1), topk)
  if renormalize:
    weights /= weights.sum(axis=-1, keepdims=True)

  num_shards = 1 if use_ep else int(np.prod([mesh.shape.get(axis, 1) for axis in _TPU_INFERENCE_MLP_TENSOR_AXES]))
  chunk = w1.shape[-1] // num_shards
  x = hidden_states.astype(jnp.float32)
  expert_out = 0.0
  for shard in range(num_shards):
    cols = slice(shard * chunk, (shard + 1) * chunk)
    h = jnp.einsum("td,edn->ten", x, w1[..., cols].astype(jnp.float32))
    if w1_bias is not None:
      h += w1_bias[:, 0, cols]
    act = swigluoai(h[..., : chunk // 2], h[..., chunk // 2 :])
    rows = slice(shard * chunk // 2, (shard + 1) * chunk // 2)
    expert_out += jnp.einsum("ten,end->ted", act, w2[:, rows].astype(jnp.float32))
  if w2_bias is not None:
    expert_out += w2_bias[:, 0]
  selected = jnp.take_along_axis(expert_out, experts[..., None], axis=1)
  return jnp.einsum("tkd,tk->td", selected, weights).astype(hidden_states.dtype)


def _make_moe(cfg, mesh):
  """A RoutedMoE built like GPT-OSS's decoder layer builds it."""
  with jax.set_mesh(mesh), nn_partitioning.axis_rules(cfg.logical_axis_rules):
    return moe.RoutedMoE(
        config=cfg,
        num_experts=cfg.num_experts,
        num_experts_per_tok=cfg.num_experts_per_tok,
        mesh=mesh,
        kernel_init=nd_dense_init(1.0, "fan_in", "truncated_normal"),
        kernel_axes=("embed", None),
        intermediate_dim=cfg.mlp_dim,
        weight_dtype=cfg.weight_dtype,
        dtype=cfg.dtype,
        rngs=nnx.Rngs(params=0),
    )


def _mesh(cfg, **axis_sizes):
  """A mesh over the first devices with `axis_sizes` (e.g. model=2) and every other axis of size 1."""
  shape = [axis_sizes.get(name, 1) for name in cfg.mesh_axes]
  return Mesh(np.asarray(jax.devices()[: int(np.prod(shape))]).reshape(shape), cfg.mesh_axes)


def _randomize_biases(layer, seed):
  """The default bias init is zeros, which would not test where the biases end up."""
  keys = iter(jax.random.split(jax.random.key(seed), 4))
  for bias in (layer.wi_0_bias, layer.wi_1_bias, layer.wo_bias, layer.gate.bias):
    value = bias[...]
    bias.set_value(jax.device_put(jax.random.normal(next(keys), value.shape, value.dtype), value.sharding))


def _load_like_vllm(src, dst, dst_cfg, dst_mesh):
  """Loads the unpadded expert weights of `src` into the padded vLLM layer `dst` like the vLLM loader.

  That is `model_creation_utils.from_pretrained`: it restores the checkpoint sharded like the model,
  then `_fuse_moe_weights` builds a prefused `wi`, one [gate | up] chunk per MLP shard, and
  `_align_checkpoint_to_model_shapes` zero-pads every shard of `wi_0` / `wi_1` / `wo` along the MLP dim.
  The biases keep their unpadded shape.
  """
  with jax.set_mesh(dst_mesh), nn_partitioning.axis_rules(dst_cfg.logical_axis_rules):

    def sharding(logical_axes):
      return NamedSharding(dst_mesh, dst._logical_to_mesh_axes(logical_axes))  # pylint: disable=protected-access

    def target(name, logical_axes):
      value = getattr(dst, name)[...]
      return jax.ShapeDtypeStruct(value.shape, value.dtype, sharding=sharding(logical_axes))

    def restore(name, logical_axes):
      # Like a checkpoint saved in the serving weight dtype.
      return jax.device_put(getattr(src, name)[...].astype(dst.wo[...].dtype), sharding(logical_axes))

    def align(name, logical_axes):
      return model_creation_utils._align_checkpoint_to_model_shapes(  # pylint: disable=protected-access
          restore(name, logical_axes), target(name, logical_axes), logical_axes
      )

    if dst_cfg.prefuse_moe_weights:
      checkpoint = {"wi_0": restore("wi_0", dst.wi_kernel_axes), "wi_1": restore("wi_1", dst.wi_kernel_axes)}
      dst.wi.set_value(
          model_creation_utils._fuse_moe_weights(  # pylint: disable=protected-access
              checkpoint, {"wi": target("wi", dst.wi_kernel_axes)}, dst_cfg
          )["wi"]
      )
    else:
      dst.wi_0.set_value(align("wi_0", dst.wi_kernel_axes))
      dst.wi_1.set_value(align("wi_1", dst.wi_kernel_axes))
    dst.wo.set_value(align("wo", dst.wo_kernel_axes))

  def copy(src_variable, dst_variable):
    value = src_variable[...].astype(dst_variable[...].dtype)
    dst_variable.set_value(jax.device_put(value, NamedSharding(dst_mesh, P())))

  for name in ("wi_0_bias", "wi_1_bias", "wo_bias"):
    copy(getattr(src, name), getattr(dst, name))
  copy(src.gate.kernel, dst.gate.kernel)
  copy(src.gate.bias, dst.gate.bias)


class FusedMoeMatmulTest(parameterized.TestCase):
  """RoutedMoE.fused_moe_matmul hands the kernel pre-quantized weights, outside qwix."""

  num_experts, top_k, emb_dim, mlp_dim, tokens = 4, 2, 64, 128, 16

  def _recording_tpu_inference(self, calls):
    """tpu-inference stand-in whose kernel records its arguments (and the qwix rule it sees) in `calls`."""

    def fused_moe_func(**kwargs):
      calls.append(dict(kwargs, rule_inside=quantizations.get_fused_moe_rule()))
      return jnp.zeros((kwargs["hidden_states"].shape[0], self.emb_dim), jnp.bfloat16)

    return _fake_tpu_inference(fused_moe_func)

  def _make_layer(self, calls, return_routed_experts=False, mesh=None):
    test = self
    config = types.SimpleNamespace(
        mlp_activations=("silu",),
        routed_score_func="softmax",
        norm_topk_prob=True,
        decoder_block=ctypes.DecoderBlockType.MIXTRAL,
        return_routed_experts=return_routed_experts,
    )

    class Layer(nnx.Module):
      """Drives RoutedMoE.fused_moe_matmul with just the attributes it reads."""

      def __init__(self):
        keys = jax.random.split(jax.random.key(0), 3)
        self.w0 = nnx.Param(jax.random.normal(keys[0], (test.num_experts, test.emb_dim, test.mlp_dim), jnp.bfloat16))
        self.w1 = nnx.Param(jax.random.normal(keys[1], (test.num_experts, test.emb_dim, test.mlp_dim), jnp.bfloat16))
        self.wo = nnx.Param(jax.random.normal(keys[2], (test.num_experts, test.mlp_dim, test.emb_dim), jnp.bfloat16))
        self.config = config
        self.num_experts = test.num_experts
        self.num_experts_per_tok = test.top_k
        self.mesh = mesh

      def get_expert_parallelism_size(self):
        return 1

      def __call__(self, inputs, gate_logits):
        with mock.patch.dict(sys.modules, test._recording_tpu_inference(calls)):
          out, _, _ = moe.RoutedMoE.fused_moe_matmul(self, inputs, gate_logits, self.wo[...], self.w0[...], self.w1[...])
        return out

    return Layer()

  def _inputs(self):
    inputs = jax.random.normal(jax.random.key(1), (1, self.tokens, self.emb_dim), jnp.bfloat16)
    gate_logits = jax.random.normal(jax.random.key(2), (1, self.tokens, self.num_experts), jnp.float32)
    return inputs, gate_logits

  def test_unquantized_without_qwix(self):
    calls = []
    inputs, gate_logits = self._inputs()
    self._make_layer(calls)(inputs, gate_logits)
    (call,) = calls
    self.assertEqual(call["w1"].dtype, jnp.bfloat16)
    self.assertEqual(call["w1"].shape, (self.num_experts, self.emb_dim, 2 * self.mlp_dim))
    self.assertIsNone(call["w1_scale"])
    self.assertIsNone(call["w2_scale"])
    self.assertFalse(call["scatter_results"])

  def test_return_routed_experts_records_selected_experts(self):
    calls = []
    inputs, gate_logits = self._inputs()
    layer = self._make_layer(calls, return_routed_experts=True)
    layer(inputs, gate_logits)
    self.assertTrue(hasattr(layer, "selected_experts"))
    self.assertEqual(layer.selected_experts[...].shape, (self.tokens, self.top_k))

  def test_routing_is_not_recorded_by_default(self):
    """Serving pays for neither the duplicate top_k nor the intermediate it feeds."""
    calls = []
    inputs, gate_logits = self._inputs()
    layer = self._make_layer(calls)
    layer(inputs, gate_logits)
    self.assertFalse(hasattr(layer, "selected_experts"))
    # the kernel does its own routing, so the layer's trace holds no second top_k
    jaxpr = str(jax.make_jaxpr(layer)(inputs, gate_logits))
    self.assertNotIn("top_k", jaxpr)

  def test_scatter_results_reflects_dp_mesh_size(self):
    """Any data-parallel attention axis above size 1 makes the kernel reduce-scatter."""
    inputs, gate_logits = self._inputs()
    # each DP axis on its own, then together, against a mesh that declares none of them
    cases = [
        ({"data": 1, "attn_dp": 1, "attn_dp_expert": 1}, False),
        ({"expert": 8, "model": 4}, False),
        ({"data": 2, "attn_dp": 1, "attn_dp_expert": 1}, True),
        ({"data": 1, "attn_dp": 2, "attn_dp_expert": 1}, True),
        ({"data": 1, "attn_dp": 1, "attn_dp_expert": 4}, True),
        ({"data": 2, "attn_dp": 2, "attn_dp_expert": 2, "model": 8}, True),
    ]
    for shape, expected in cases:
      with self.subTest(shape=shape):
        calls = []
        mesh = types.SimpleNamespace(shape=shape)
        self._make_layer(calls, mesh=mesh)(inputs, gate_logits)
        self.assertEqual(calls[0]["scatter_results"], expected)

  def test_fp8_rule_prequantizes_weights_outside_qwix(self):
    calls = []
    inputs, gate_logits = self._inputs()
    layer = qwix.quantize_model(self._make_layer(calls), qwix.QtProvider([_fp8_rule()]), inputs, gate_logits)
    calls.clear()
    layer(inputs, gate_logits)
    (call,) = calls
    # weights arrive quantized, with scales in the kernel's [E, blocks, 1, N] layout
    self.assertEqual(call["w1"].dtype, jnp.float8_e4m3fn)
    self.assertEqual(call["w2"].dtype, jnp.float8_e4m3fn)
    self.assertEqual(call["w1_scale"].shape, (self.num_experts, 1, 1, 2 * self.mlp_dim))
    self.assertEqual(call["w2_scale"].shape, (self.num_experts, 1, 1, self.emb_dim))
    # and the kernel itself runs outside qwix's interception
    self.assertIsNone(call["rule_inside"])

  def test_dot_general_only_rule_keeps_experts_unquantized(self):
    calls = []
    inputs, gate_logits = self._inputs()
    rule = qwix.QtRule(
        module_path=".*", weight_qtype=jnp.float8_e4m3fn, act_qtype=jnp.float8_e4m3fn, op_names=("dot_general",)
    )
    layer = qwix.quantize_model(self._make_layer(calls), qwix.QtProvider([rule]), inputs, gate_logits)
    calls.clear()
    layer(inputs, gate_logits)
    (call,) = calls
    self.assertEqual(call["w1"].dtype, jnp.bfloat16)
    self.assertIsNone(call["w1_scale"])
    self.assertIsNone(call["rule_inside"])

  # GPT-OSS needs four things from this path: its clamped SwiGLU ("swigluoai"), its expert biases, its MLP dim
  # (2880) padded so every tensor-parallel shard satisfies the GMM_v2 kernel's alignment, and valid shardings for
  # those biases under vLLM's logical axis rules.

  def _model_config(self, model_name, config_file="base.yml", **overrides):
    return pyconfig.initialize(
        [None, get_test_config_path(config_file)],
        run_name="fused_moe_matmul_test",
        model_name=model_name,
        enable_checkpointing=False,
        log_config=False,
        **overrides,
    )

  def _small_gpt_oss_config(self, config_file, **overrides):
    return self._model_config(
        "gpt-oss-20b",
        config_file,
        override_model_config=True,
        base_emb_dim=_GPT_OSS_EMB_DIM,
        base_mlp_dim=_GPT_OSS_MLP_DIM,
        base_moe_mlp_dim=_GPT_OSS_MLP_DIM,
        num_experts=_GPT_OSS_NUM_EXPERTS,
        num_experts_per_tok=_GPT_OSS_TOP_K,
        dtype="float32",
        weight_dtype="float32",
        matmul_precision="highest",
        max_target_length=_GPT_OSS_TOKENS,
        per_device_batch_size=1,
        **overrides,
    )

  def test_fused_moe_activation_gpt_oss_uses_swigluoai(self):
    # mlp_activations[0] is "sigmoid", which the kernel rejects.
    self.assertEqual(moe.fused_moe_activation(self._model_config("gpt-oss-20b")), "swigluoai")

  def test_fused_moe_activation_other_models_keep_their_activation(self):
    self.assertEqual(moe.fused_moe_activation(self._model_config("mixtral-8x7b")), "silu")

  def test_fused_moe_activation_rejects_another_gpt_oss_clamp_limit(self):
    # The kernel hardcodes GPT-OSS's limit, so a different one cannot silently run with 7.0.
    cfg = self._model_config("gpt-oss-20b", override_model_config=True, mlp_activations_limit=10.0)
    with self.assertRaisesRegex(NotImplementedError, "mlp_activations_limit"):
      moe.fused_moe_activation(cfg)

  def _gate_and_up_biases(self, num_experts=2, mlp_dim=12):
    gate = jnp.arange(num_experts * mlp_dim, dtype=jnp.float32).reshape(num_experts, mlp_dim)
    return gate + 1.0, -(gate + 1.0)

  @parameterized.parameters((1, 12), (1, 16), (2, 16), (4, 16), (4, 24))
  def test_fuse_moe_biases_per_shard_layout_matches_fused_kernel(self, num_shards, padded_mlp_dim):
    """A bias is a kernel with one input row, so `_fuse_moe_weights` must produce the same layout."""
    gate, up = self._gate_and_up_biases()
    mesh = jax.sharding.AbstractMesh((num_shards,), ("model",))
    target = jax.ShapeDtypeStruct(
        (gate.shape[0], 1, 2 * padded_mlp_dim), jnp.float32, sharding=NamedSharding(mesh, P(None, None, "model"))
    )
    expected = model_creation_utils._fuse_moe_weights(  # pylint: disable=protected-access
        {"wi_0": gate[:, None, :], "wi_1": up[:, None, :]}, {"wi": target}, types.SimpleNamespace(attention="vllm_rpa")
    )["wi"]

    actual = moe.fuse_moe_biases_for_kernel(gate, up, 2 * padded_mlp_dim, num_shards, per_shard_layout=True)

    self.assertEqual(actual.dtype, jnp.float32)
    np.testing.assert_array_equal(actual, expected)

  def test_fuse_moe_biases_concatenated_layout(self):
    """Unfused `wi_0` / `wi_1` (each padded per shard) are concatenated whole by `fused_moe_matmul`."""
    gate, up = self._gate_and_up_biases()
    actual = moe.fuse_moe_biases_for_kernel(gate, up, 32, num_shards=2, per_shard_layout=False)

    def pad_shards(bias):
      return np.concatenate([np.pad(shard, ((0, 0), (0, 2))) for shard in np.split(np.asarray(bias), 2, axis=-1)], -1)

    expected = np.concatenate([pad_shards(gate), pad_shards(up)], axis=-1)[:, None, :]
    np.testing.assert_array_equal(actual, expected)

  def test_fuse_moe_biases_rejects_unshardable_dims(self):
    gate, up = self._gate_and_up_biases()
    with self.assertRaises(ValueError):
      moe.fuse_moe_biases_for_kernel(gate, up, 32, num_shards=5, per_shard_layout=True)

  @parameterized.named_parameters(
      ("unfused", 1, 1, False),
      ("prefused", 1, 1, True),
      ("prefused_tp2", 2, 1, True),
      ("prefused_tp4", 4, 1, True),
      # The expert-parallel kernel reads gate/up as two whole halves, which is how unfused wi_0/wi_1 arrive.
      ("unfused_tp2_ep2", 2, 2, False),
  )
  def test_gpt_oss_matches_dense(self, tp, ep, prefuse):
    """GPT-OSS through `fused_moe_matmul` matches the dense MaxText implementation (the kernel is emulated)."""
    if jax.device_count() < tp * ep:
      self.skipTest(f"Needs {tp * ep} devices (e.g. XLA_FLAGS=--xla_force_host_platform_device_count={tp * ep}).")
    dense_cfg = self._small_gpt_oss_config("base.yml", sparse_matmul=False, megablox=False)
    dense = _make_moe(dense_cfg, _mesh(dense_cfg, fsdp=1))
    _randomize_biases(dense, seed=1)

    # What the vLLM adapter sets up for GPT-OSS: the MLP dim is padded for GMM_v2 on every shard.
    padded_mlp_dim = compute_padded_moe_mlp_dim(_GPT_OSS_MLP_DIM, tp)
    self.assertGreater(padded_mlp_dim, _GPT_OSS_MLP_DIM)
    fused_cfg = self._small_gpt_oss_config(
        "inference/vllm.yml",
        ici_tensor_parallelism=tp,
        ici_expert_parallelism=ep,
        padded_base_moe_mlp_dim=padded_mlp_dim,
        prefuse_moe_weights=prefuse,
    )
    fused_mesh = _mesh(fused_cfg, model=tp, expert=ep)
    fused = _make_moe(fused_cfg, fused_mesh)
    _load_like_vllm(dense, fused, fused_cfg, fused_mesh)

    inputs = jax.random.normal(jax.random.key(2), (1, _GPT_OSS_TOKENS, _GPT_OSS_EMB_DIM), jnp.float32)
    with nn_partitioning.axis_rules(dense_cfg.logical_axis_rules):
      expected, _, _ = dense(inputs)
    calls = []

    def fused_moe_func(**kwargs):
      calls.append(kwargs)
      return _emulated_fused_moe_func(**kwargs)

    with (
        mock.patch.dict(sys.modules, _fake_tpu_inference(fused_moe_func)),
        jax.set_mesh(fused_mesh),
        nn_partitioning.axis_rules(fused_cfg.logical_axis_rules),
    ):
      actual, lb_loss, bias_updates = fused(jax.device_put(inputs, NamedSharding(fused_mesh, P())))

    self.assertLen(calls, 1)
    call = calls[0]
    self.assertEqual(call["activation"], "swigluoai")
    self.assertEqual(call["w1_bias"].shape, (_GPT_OSS_NUM_EXPERTS, 1, 2 * padded_mlp_dim))
    self.assertEqual(call["w2_bias"].shape, (_GPT_OSS_NUM_EXPERTS, 1, _GPT_OSS_EMB_DIM))
    self.assertIsNone(lb_loss)
    self.assertIsNone(bias_updates)
    np.testing.assert_allclose(np.asarray(actual), np.asarray(expected), rtol=1e-5, atol=1e-5)

  def test_gpt_oss_vllm_model_shards_biases_like_kernels(self):
    """The GPT-OSS model builds under vLLM's logical axis rules, as `MaxTextForCausalLM` builds it."""
    cfg = self._model_config(
        "gpt-oss-20b",
        "inference/vllm.yml",
        override_model_config=True,
        base_emb_dim=_GPT_OSS_EMB_DIM,
        base_mlp_dim=_GPT_OSS_MLP_DIM,
        base_moe_mlp_dim=_GPT_OSS_MLP_DIM,
        base_num_query_heads=8,
        base_num_kv_heads=2,
        head_dim=16,
        base_num_decoder_layers=2,
        vocab_size=512,
        num_experts=_GPT_OSS_NUM_EXPERTS,
        num_experts_per_tok=_GPT_OSS_TOP_K,
        padded_base_moe_mlp_dim=256,
        prefuse_moe_weights=True,
        max_target_length=_GPT_OSS_TOKENS,
        per_device_batch_size=1,
    )
    mesh = _mesh(cfg)
    # tpu-inference creates the model under its mesh, so every Variable's sharding becomes a NamedSharding.
    # That rejects a spec that maps one mesh axis to two dimensions, which vLLM's rules produced for the
    # expert biases' ("exp", "activation_mlp").
    with jax.set_mesh(mesh):
      _, abstract_model = model_creation_utils.create_nnx_abstract_model(
          cfg, mesh, model_mode=ctypes.MODEL_MODE_AUTOREGRESSIVE
      )

    moe_block = abstract_model.decoder.layers_0.GptOssMlp
    wi_spec = moe_block.wi.get_value().sharding.spec
    for bias in (moe_block.wi_0_bias, moe_block.wi_1_bias):
      # Sharded like the expert kernels: experts, then the MLP dim.
      self.assertEqual(tuple(bias.get_value().sharding.spec), (wi_spec[0], wi_spec[-1]))


@pytest.mark.tpu_only
@pytest.mark.post_training
class GptOssFusedMoeTPUTest(parameterized.TestCase):
  """GPT-OSS through the real tpu-inference kernel matches the dense MaxText implementation."""

  def setUp(self):
    super().setUp()
    try:
      import tpu_inference  # pylint: disable=import-outside-toplevel,unused-import
    except ImportError:
      self.skipTest("Fused MoE tests require tpu-inference package to be installed.")

  def _config(self, config_file, **overrides):
    # A smaller GPT-OSS MoE. Its MLP dim (360, an eighth of 2880) still needs padding on every shard.
    return pyconfig.initialize(
        [None, get_test_config_path(config_file)],
        run_name="gpt_oss_fused_moe_tpu",
        model_name="gpt-oss-20b",
        override_model_config=True,
        base_emb_dim=256,
        base_mlp_dim=360,
        base_moe_mlp_dim=360,
        num_experts=16,
        dtype="bfloat16",
        weight_dtype="bfloat16",
        enable_checkpointing=False,
        log_config=False,
        max_target_length=16,
        per_device_batch_size=1,
        **overrides,
    )

  @parameterized.named_parameters(("expert_parallel", "expert", False), ("tensor_parallel", "model", True))
  def test_matches_dense(self, axis, prefuse):
    num_devices = jax.device_count()
    dense_cfg = self._config("base.yml", sparse_matmul=False, megablox=False)
    dense = _make_moe(dense_cfg, _mesh(dense_cfg, fsdp=1))
    _randomize_biases(dense, seed=1)

    tp = num_devices if axis == "model" else 1
    fused_cfg = self._config(
        "inference/vllm.yml",
        ici_tensor_parallelism=tp,
        ici_expert_parallelism=num_devices // tp,
        padded_base_moe_mlp_dim=compute_padded_moe_mlp_dim(dense_cfg.mlp_dim, tp),
        prefuse_moe_weights=prefuse,
    )
    fused_mesh = _mesh(fused_cfg, **{axis: num_devices})
    fused = _make_moe(fused_cfg, fused_mesh)
    _load_like_vllm(dense, fused, fused_cfg, fused_mesh)

    inputs = jax.random.normal(jax.random.key(2), (1, 16, dense_cfg.emb_dim), jnp.bfloat16)
    with nn_partitioning.axis_rules(dense_cfg.logical_axis_rules):
      expected, _, _ = dense(inputs)
    with jax.set_mesh(fused_mesh), nn_partitioning.axis_rules(fused_cfg.logical_axis_rules):
      actual, _, _ = fused(jax.device_put(inputs, NamedSharding(fused_mesh, P())))

    # bf16 everywhere: compare the whole output rather than element by element. A missing bias or the
    # wrong activation is off by O(1) relative error.
    actual, expected = np.asarray(actual, np.float32), np.asarray(expected, np.float32)
    self.assertLess(np.linalg.norm(actual - expected) / np.linalg.norm(expected), 2e-2)


def _bf16_cast_fold_inputs():
  """Returns bfloat16 weights `base` and float32 weights `w32` with `w32.astype(bfloat16) == base`.

  Channels 7, 8 and 9 hold every rounding midpoint of FP4, FP8 and int4 at a power-of-two scale (2^-6,
  2^-10, 2^-6), with the absmax repeated in each 32-row block. `w32` nudges the midpoints up by 2^-12
  (far below half a bfloat16 ulp) and the other channels by a random +-2^-12. Quantizing `base` rounds
  the midpoints to even; quantizing the raw `w32` rounds them up, and the random channels get other scales.
  """
  e, k, n = 2, 64, 16
  rng = np.random.default_rng(0)
  base = np.array(jnp.asarray(rng.standard_normal((e, k, n)) * 0.02, jnp.bfloat16).astype(jnp.float32))
  rel = rng.uniform(-(2.0**-12), 2.0**-12, (e, k, n)).astype(np.float32)
  for channel, absmax, mids, unit in (
      (7, 6.0, (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0), 2.0**-6),
      (8, 448.0, (1.0625, 1.1875, 2.125, 4.25, 8.5, 17.0, 34.0, 68.0, 136.0, 272.0), 2.0**-10),
      (9, 7.0, (0.5, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5), 2.0**-6),
  ):
    mids = np.asarray(mids, np.float32)
    pattern = np.concatenate([[absmax], np.stack([mids, -mids], axis=1).ravel()]).astype(np.float32)
    col = np.resize(pattern, k) * np.float32(unit)
    base[:, :, channel] = col
    rel[:, :, channel] = np.where(col == np.float32(absmax * unit), 0.0, 2.0**-12)
  w32 = base * (np.float32(1.0) + rel)
  base = jnp.asarray(base, jnp.bfloat16)
  w32 = jnp.asarray(w32, jnp.float32)
  np.testing.assert_array_equal(np.asarray(w32.astype(jnp.bfloat16)), np.asarray(base))
  return base, w32


def _code_bits(q):
  """The raw codes of a quantized array (4-bit dtypes keep only their low nibble)."""
  bits = np.asarray(q).view(np.uint8)
  return bits & 0xF if q.dtype in (jnp.float4_e2m1fn, jnp.int4) else bits


_QUANT_AFTER_CAST_CASES = (
    ("fp4", jnp.float4_e2m1fn, None),
    ("fp4_block32", jnp.float4_e2m1fn, 32),
    ("fp8", jnp.float8_e4m3fn, None),
    ("int4", jnp.int4, None),
)


@pytest.mark.tpu_only
class QuantizeAfterBf16CastTpuTest(parameterized.TestCase):
  """Under jit, quantizing `w32.astype(bfloat16)` uses the bfloat16 values, not the raw float32 ones.

  This is what the trainer's MoE fake quantization and WeightConverter's FP4/FP8 rollout quantization do.
  On TPU, XLA may treat the float32 -> bfloat16 -> float32 convert pair as excess precision and fold it,
  unless quantize_weight_per_channel puts an optimization barrier on its input. CPU does not fold.
  """

  @parameterized.named_parameters(*_QUANT_AFTER_CAST_CASES)
  def test_quantize_uses_bf16_values(self, dtype, block_size):
    base, w32 = _bf16_cast_fold_inputs()
    quantize = functools.partial(quantizations.quantize_weight_per_channel, weight_dtype=dtype, block_size=block_size)
    ref_q, ref_scale = jax.jit(quantize)(base)
    raw_q, _ = jax.jit(quantize)(w32)
    # The inputs do probe the fold: the raw float32 values land on other codes.
    self.assertTrue(np.any(_code_bits(raw_q) != _code_bits(ref_q)))
    q, scale = jax.jit(lambda w: quantize(w.astype(jnp.bfloat16)))(w32)
    np.testing.assert_array_equal(_code_bits(q), _code_bits(ref_q))
    np.testing.assert_array_equal(np.asarray(scale).view(np.uint32), np.asarray(ref_scale).view(np.uint32))

  @parameterized.named_parameters(*_QUANT_AFTER_CAST_CASES)
  def test_fake_quantize_uses_bf16_values(self, dtype, block_size):
    base, w32 = _bf16_cast_fold_inputs()
    fake_quantize = functools.partial(
        quantizations.fake_quantize_weight_per_channel, weight_dtype=dtype, block_size=block_size
    )
    ref = jax.jit(fake_quantize)(base)
    out = jax.jit(lambda w: fake_quantize(w.astype(jnp.bfloat16)))(w32)
    np.testing.assert_array_equal(np.asarray(out).view(np.uint16), np.asarray(ref).view(np.uint16))


class QuantizeKeepsInputCastTest(parameterized.TestCase):
  """quantize_weight_per_channel fences its input, so CPU CI also notices if the TPU fix is dropped."""

  @parameterized.named_parameters(*_QUANT_AFTER_CAST_CASES)
  def test_input_goes_through_optimization_barrier(self, dtype, block_size):
    w32 = jnp.zeros((2, 64, 16), jnp.float32)
    jaxpr = jax.make_jaxpr(
        lambda w: quantizations.quantize_weight_per_channel(
            w.astype(jnp.bfloat16), weight_dtype=dtype, block_size=block_size
        )
    )(w32)
    first = jaxpr.jaxpr.eqns[1]  # eqns[0] is the caller's cast
    self.assertEqual(first.primitive.name, "optimization_barrier")
    self.assertIs(first.invars[0], jaxpr.jaxpr.eqns[0].outvars[0])


if __name__ == "__main__":
  unittest.main()
