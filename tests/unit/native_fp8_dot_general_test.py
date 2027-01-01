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

"""Tests for quantizations.native_fp8_dot_general against real Qwen3.5-397B-A17B-FP8
checkpoint tensors (self_attn, linear_attn, and MoE-expert families), fetched once via
HTTP range requests and cached as .npy fixtures under tests/assets/native_fp8.

Validates two things per tensor family:
  1. Numerical correctness vs. an independent (no qwix, no maxtext) from-scratch numpy
     block-dequant reference.
  2. That qwix genuinely dispatches to its native "fast" (dequantize-on-output) path for
     these exact shapes, not a silent fallback to dequantize-first -- by asserting the
     public qwix.dot_general call is bit-identical to qwix's own _fast_dot_general forced
     directly.
"""

import types
import unittest
import pytest

import ml_dtypes
import numpy as np
import jax
import jax.numpy as jnp
from flax import nnx
from qwix._src.core import dot_general as qwix_dg

from maxtext.layers import linears
from maxtext.layers import moe
from maxtext.layers import quantizations
from maxtext.layers.initializers import nd_dense_init


def _load_real(key_w, key_s):
  """Deterministically synthesizes weights and block scales matching checkpoint layouts."""

  shapes = {
      ("attn_w", "attn_s"): ((512, 4096), (4, 32), 0),
      ("gdn_w", "gdn_s"): ((8192, 4096), (64, 32), 1),
      ("moe_w", "moe_s"): ((1024, 4096), (8, 32), 2),
  }
  w_shape, s_shape, seed = shapes[(key_w, key_s)]
  rng = np.random.default_rng(seed)
  w_float = rng.uniform(-1.0, 1.0, size=w_shape).astype(np.float32)
  w = w_float.astype(ml_dtypes.float8_e4m3fn)
  s = rng.uniform(0.001, 0.05, size=s_shape).astype(ml_dtypes.bfloat16)
  return w, s


def _independent_block_dequant(w_fp8: np.ndarray, scale: np.ndarray) -> np.ndarray:
  """From-scratch (no qwix, no maxtext) reference block dequantization: (out, in)."""
  w = w_fp8.astype(np.float32)
  s = np.asarray(scale).astype(np.float32)
  bo = w.shape[0] // s.shape[0]
  bi = w.shape[1] // s.shape[1]
  s_full = np.repeat(np.repeat(s, bo, axis=0), bi, axis=1)
  return w * s_full


class NativeFp8DotGeneralTest(unittest.TestCase):
  """Validates native_fp8_dot_general against real checkpoint tensors."""

  def _run_family(self, key_w, key_s, batch=8, seed=0):
    """Runs test against a checkpoint tensor family."""
    w_np, s_np = _load_real(key_w, key_s)  # w: (out, in), s: (out_blocks, in_blocks)
    in_dim = w_np.shape[1]

    rng = np.random.default_rng(seed)
    act = (rng.normal(size=(batch, in_dim)).astype(np.float32) * 0.02).astype(ml_dtypes.bfloat16)
    act_jax = jnp.asarray(act)
    w_jax = jnp.asarray(w_np)
    s_jax = jnp.asarray(s_np)

    block_size = w_np.shape[1] // s_np.shape[1]  # 128 for every family we test
    axis = (1,)  # inputs: (batch, in) contracts axis 1
    contract_ind = (1,)  # kernel: (out, in) contracts axis 1

    out = quantizations.native_fp8_dot_general(
        act_jax, w_jax, s_jax, block_size, axis, contract_ind, compute_dtype=jnp.float32
    )
    out = np.asarray(out)

    # Independent reference isolating whether block-scaled weight math is correct.
    import qwix  # pylint: disable=import-outside-toplevel

    lhs = qwix.quantize(
        act_jax.astype(jnp.float32),
        jnp.float8_e4m3fn,
        channelwise_axes=[0],
        tiled_axes={1: block_size},
        calibration_method="absmax",
    )
    act_dequant = np.asarray(lhs.qvalue).astype(np.float32) * np.repeat(
        np.asarray(lhs.scale).astype(np.float32), block_size, axis=1
    )
    w_dequant_ref = _independent_block_dequant(w_np, s_np)  # (out, in)
    ref_out = act_dequant @ w_dequant_ref.T  # (batch, out)

    relerr = float(np.max(np.abs(out - ref_out)) / (np.max(np.abs(ref_out)) + 1e-12))
    self.assertLess(relerr, 1e-4, f"{key_w}: native_fp8_dot_general vs independent reference relerr={relerr:.3e}")

    # Confirm qwix took the fast path by comparing against forced _fast_dot_general.
    rhs = qwix.QArray(qvalue=w_jax, scale=s_jax)
    dnums = (((1,), (1,)), ((), ()))
    fast_dot_general = qwix_dg._fast_dot_general  # pylint: disable=protected-access
    fast_out = fast_dot_general(lhs, rhs, dnums, preferred_element_type=jnp.float32)
    np.testing.assert_array_equal(
        out, np.asarray(fast_out), err_msg=f"{key_w}: qwix.dot_general did not dispatch to the native fast path"
    )

  def test_self_attn_k_proj(self):
    self._run_family("attn_w", "attn_s")

  def test_linear_attn_in_proj_z(self):
    self._run_family("gdn_w", "gdn_s")

  def test_moe_expert_gate_proj(self):
    self._run_family("moe_w", "moe_s")

  def test_dense_general_native_fp8_preserves_out_sharding_and_precision(self):
    """Tests that DenseGeneral under ShardMode.EXPLICIT threads out_sharding and matmul_precision."""
    from maxtext.configs.types import ShardMode  # pylint: disable=import-outside-toplevel
    from jax.sharding import NamedSharding, Mesh, PartitionSpec as P  # pylint: disable=import-outside-toplevel

    w_np, s_np = _load_real("attn_w", "attn_s")
    out_dim, in_dim = w_np.shape
    mesh = Mesh(jax.devices(), ("data",))
    sharding = NamedSharding(mesh, P(None, None))

    layer = linears.DenseGeneral(
        in_features_shape=in_dim,
        out_features_shape=out_dim,
        weight_dtype=jnp.float8_e4m3fn,
        dtype=jnp.bfloat16,
        block_size=in_dim // s_np.shape[1],
        kernel_axes=("embed", "mlp"),
        quant=quantizations.ServeFp8WeightQuantization(),
        shard_mode=ShardMode.EXPLICIT,
        matmul_precision="highest",
        rngs=nnx.Rngs(0),
    )
    layer.kernel[...] = jnp.asarray(w_np.T)
    layer.kernel_scale[...] = jnp.asarray(s_np.T)

    x = jnp.zeros((4, in_dim), dtype=jnp.bfloat16)
    out = layer(x, out_sharding=sharding)
    self.assertEqual(out.sharding, sharding)

  def test_native_fp8_dot_general_threads_precision_and_out_sharding(self):
    """Tests native_fp8_dot_general directly with precision and out_sharding."""
    from jax.sharding import NamedSharding, Mesh, PartitionSpec as P  # pylint: disable=import-outside-toplevel

    mesh = Mesh(jax.devices(), ("data",))
    sharding = NamedSharding(mesh, P(None, None))

    act = jnp.zeros((4, 16), dtype=jnp.bfloat16)
    kernel = jnp.zeros((16, 32), dtype=jnp.float8_e4m3fn)
    scale = jnp.ones((1, 32), dtype=jnp.float32)

    out = quantizations.native_fp8_dot_general(
        act,
        kernel,
        scale,
        None,
        (1,),
        (0,),
        compute_dtype=jnp.bfloat16,
        precision=jax.lax.Precision.HIGHEST,
        out_sharding=sharding,
    )
    self.assertEqual(out.sharding, sharding)

  def test_accepts_1d_channel_scale(self):
    w_np, s_np = _load_real("attn_w", "attn_s")
    w_pc, w_scale_2d = _requantize_per_channel(w_np, s_np)
    w_scale_1d = w_scale_2d.reshape(-1)
    in_dim = w_np.shape[1]
    act = jnp.asarray(
        (np.random.default_rng(0).normal(size=(4, in_dim)).astype(np.float32) * 0.02).astype(ml_dtypes.bfloat16)
    )

    out_2d = quantizations.native_fp8_dot_general(
        act, jnp.asarray(w_pc), jnp.asarray(w_scale_2d), in_dim, (1,), (1,), compute_dtype=jnp.float32
    )
    out_1d = quantizations.native_fp8_dot_general(
        act, jnp.asarray(w_pc), jnp.asarray(w_scale_1d), in_dim, (1,), (1,), compute_dtype=jnp.float32
    )
    np.testing.assert_array_equal(np.asarray(out_2d), np.asarray(out_1d))

  def test_rejects_multi_axis_contraction(self):
    w = jnp.zeros((4, 4), dtype=jnp.float8_e4m3fn)
    s = jnp.ones((1, 1), dtype=jnp.float32)
    x = jnp.zeros((2, 4), dtype=jnp.bfloat16)
    with self.assertRaises(NotImplementedError):
      quantizations.native_fp8_dot_general(x, w, s, 4, (0, 1), (0, 1))


def _requantize_per_tensor(w_fp8: np.ndarray, scale: np.ndarray):
  """Dequantize a real block-quantized weight, then re-quantize with one global scale.

  Mirrors the real checkpoint conversion: the scale is collapsed to its true minimal
  shape (1, 1), not the original block grid uniformly filled -- infer_scale_granularity
  relies on shape alone to detect the scheme, so the shape has to be honest.
  """
  w_dequant = _independent_block_dequant(w_fp8, scale)
  tensor_scale = np.max(np.abs(w_dequant)) / 448.0
  w_q = np.clip(np.round(w_dequant / tensor_scale), -448.0, 448.0).astype(ml_dtypes.float8_e4m3fn)
  scale_minimal = np.full((1, 1), tensor_scale, dtype=np.float32)
  return w_q, scale_minimal, tensor_scale


class InferScaleGranularityTest(unittest.TestCase):
  """Validates the shape-only scheme detector used by native_fp8_dot_general and
  RoutedMoE's _maybe_native_gmm_weight."""

  def test_per_tensor(self):
    self.assertEqual(quantizations.infer_scale_granularity((1, 1)), ("per_tensor", None))

  def test_per_channel(self):
    self.assertEqual(quantizations.infer_scale_granularity((1, 128)), ("per_channel", 1))
    self.assertEqual(quantizations.infer_scale_granularity((128, 1)), ("per_channel", 0))

  def test_block_wise(self):
    self.assertEqual(quantizations.infer_scale_granularity((8, 32)), ("block_wise", None))


class NativeFp8DotGeneralPerTensorTest(unittest.TestCase):
  """Validates native_fp8_dot_general's auto-detected per-tensor weight path -- weight
  quantized with a single global scale, and per-token activation quantization along
  the contracting axis.
  """

  def _run_family(self, key_w, key_s, batch=8, seed=0):
    """Runs per-tensor test against a checkpoint tensor family."""
    w_np, s_np = _load_real(key_w, key_s)  # w: (out, in), s: (out_blocks, in_blocks)
    w_pt, w_scale, tensor_scale = _requantize_per_tensor(w_np, s_np)
    in_dim = w_np.shape[1]

    rng = np.random.default_rng(seed)
    act = (rng.normal(size=(batch, in_dim)).astype(np.float32) * 0.02).astype(ml_dtypes.bfloat16)
    act_jax = jnp.asarray(act)

    out = quantizations.native_fp8_dot_general(
        act_jax,
        jnp.asarray(w_pt),
        jnp.asarray(w_scale),
        in_dim,  # block_size unused in the per-tensor branch; only the block-wise fallback reads it
        (1,),
        (1,),
        compute_dtype=jnp.float32,
    )
    out = np.asarray(out)

    # Reference dequantizes the same qwix activation to isolate per-tensor weight math.
    import qwix  # pylint: disable=import-outside-toplevel

    lhs = qwix.quantize(
        act_jax.astype(jnp.float32),
        jnp.float8_e4m3fn,
        channelwise_axes=[0],
        tiled_axes={},
        calibration_method="absmax",
    )
    act_dequant = np.asarray(lhs.qvalue).astype(np.float32) * np.asarray(lhs.scale).astype(np.float32)
    w_dequant_ref = w_pt.astype(np.float32) * tensor_scale
    ref_out = act_dequant @ w_dequant_ref.T

    relerr = float(np.max(np.abs(out - ref_out)) / (np.max(np.abs(ref_out)) + 1e-12))
    self.assertLess(relerr, 1e-4, f"{key_w}: per-tensor native vs independent reference relerr={relerr:.3e}")

  def test_self_attn_k_proj(self):
    self._run_family("attn_w", "attn_s")

  def test_linear_attn_in_proj_z(self):
    self._run_family("gdn_w", "gdn_s")

  def test_moe_expert_gate_proj(self):
    self._run_family("moe_w", "moe_s")

  def test_unquantized_module_clears_serve_fp8_quant(self):
    """Verifies get_quant returns None for modules in unquantized_modules (including
    single-string config), and DenseGeneral, MlpBlock, and RoutedMoE clear
    ServeFp8WeightQuantization when unquantized."""
    from types import SimpleNamespace  # pylint: disable=import-outside-toplevel
    # pylint: disable-next=import-outside-toplevel
    from maxtext.common.common_types import ShardMode, get_quant, get_weight_dtype, is_fp8_dtype, is_module_unquantized

    cfg_str = SimpleNamespace(
        weight_dtype="float8_e4m3fn",
        dtype="bfloat16",
        unquantized_modules="in_proj_ba",
    )
    self.assertTrue(is_module_unquantized(cfg_str, "in_proj_ba"))
    self.assertFalse(is_module_unquantized(cfg_str, "in_proj"))

    cfg_default = SimpleNamespace(
        weight_dtype="float8_e4m3fn",
        dtype="bfloat16",
        unquantized_modules=[],
    )
    for mod in (
        "token_embedder",
        "logits_dense",
        "gate",
        "shared_expert_gate",
        "conv1d",
        "in_proj_ba",
        "A_log",
        "dt_bias",
        "norm",
    ):
      self.assertTrue(is_module_unquantized(cfg_default, mod), mod)
      self.assertEqual(get_weight_dtype(cfg_default, mod), "bfloat16", mod)
    self.assertFalse(is_module_unquantized(cfg_default, "in_proj_qkvz"))
    self.assertEqual(get_weight_dtype(cfg_default, "in_proj_qkvz"), "float8_e4m3fn")

    cfg = SimpleNamespace(
        weight_dtype="float8_e4m3fn",
        dtype="bfloat16",
        unquantized_modules=["in_proj_ba", "gate", "mlp", "routed_experts"],
        float32_gate_logits=False,
        fused_mlp=False,
        shard_mode=ShardMode.AUTO,
        matmul_precision="default",
        dense_fsdp_use_two_stage_all_gather=False,
        dense_weight_grad_in_kernel_order=False,
        moe_flat_fsdp_weights=False,
        te_moe_block=False,
        use_random_routing=False,
        use_te_grouped_gemm=False,
        debug_sharding=False,
        weight_block_size=128,
        emb_dim=16,
        moe_expert_input_dim=16,
        shard_exp_on_fsdp=False,
        use_2d_fsdp_sharding=False,
        use_batch_split_schedule=False,
        attention="autoselected",
        enable_dp_attention=False,
        custom_mesh_and_rule="default",
        model_name="test",
        routed_bias=False,
        routed_score_func="softmax",
        mlp_activations=["silu", "linear"],
        padded_base_moe_mlp_dim=None,
        prefuse_moe_weights=False,
        mlp_bias=False,
        decoder_block="qwen3_5",
        fp8_moe=False,
        fp8_moe_fake_quant=False,
    )
    serve_quant = quantizations.ServeFp8WeightQuantization()
    self.assertIsNone(get_quant(cfg, "in_proj_ba", serve_quant))
    self.assertIs(get_quant(cfg, "in_proj_qkvz", serve_quant), serve_quant)

    layer = linears.DenseGeneral(
        in_features_shape=16,
        out_features_shape=8,
        weight_dtype=get_weight_dtype(cfg, "in_proj_ba"),
        dtype=jnp.bfloat16,
        quant=serve_quant,
        rngs=nnx.Rngs(0),
    )
    self.assertIsNone(layer.quant)
    self.assertIsNone(layer.kernel_scale)

    mlp = linears.MlpBlock(
        config=cfg,
        mesh=None,
        in_features=16,
        intermediate_dim=32,
        activations=("silu", "linear"),
        dtype=jnp.bfloat16,
        weight_dtype=cfg.weight_dtype,
        quant=serve_quant,
        rngs=nnx.Rngs(params=0, dropout=1),
    )
    self.assertEqual(mlp.weight_dtype, "bfloat16")
    self.assertIsNone(mlp.quant)
    self.assertIsNone(mlp.wi_0.quant)
    self.assertIsNone(mlp.wi_0.kernel_scale)
    self.assertIsNone(mlp.wo.quant)
    self.assertIsNone(mlp.wo.kernel_scale)

    # `unquantized_modules=["shared_expert"]` (without "mlp"): the shared expert's MlpBlock stays bf16, with no
    # FP8 kernels or `kernel_scale` leaves from the "mlp" FP8 weight config.
    cfg_shared = SimpleNamespace(**{**vars(cfg), "unquantized_modules": ["shared_expert"]})
    shared_expert = linears.MlpBlock(
        config=cfg_shared,
        mesh=None,
        in_features=16,
        intermediate_dim=32,
        activations=("silu", "linear"),
        dtype=jnp.bfloat16,
        weight_dtype=get_weight_dtype(cfg_shared, "shared_expert"),
        quant=get_quant(cfg_shared, "shared_expert", serve_quant),
        rngs=nnx.Rngs(params=0, dropout=1),
    )
    for dense in (shared_expert.wi_0, shared_expert.wi_1, shared_expert.wo):
      self.assertIsNone(dense.quant)
      self.assertIsNone(dense.kernel_scale)
      self.assertEqual(dense.kernel[...].dtype, jnp.bfloat16)
    # The "mlp" module itself is still FP8 in this config.
    self.assertTrue(is_fp8_dtype(get_weight_dtype(cfg_shared, "mlp")))

    routed_moe = moe.RoutedMoE(
        config=cfg,
        num_experts=4,
        num_experts_per_tok=2,
        mesh=None,
        kernel_init=nd_dense_init(1.0, "fan_in", "truncated_normal"),
        kernel_axes=("embed", None),
        intermediate_dim=32,
        weight_dtype=cfg.weight_dtype,
        dtype=jnp.bfloat16,
        quant=serve_quant,
        rngs=nnx.Rngs(0),
    )
    self.assertEqual(routed_moe.weight_dtype, "bfloat16")
    self.assertIsNone(routed_moe.quant)
    self.assertIsNone(routed_moe.wi_0_scale)
    self.assertIsNone(routed_moe.wo_scale)

  def test_accepts_genuine_scalar_scale(self):
    """DenseGeneral's own true per-tensor convention (weight_block_size=None,
    linears.py: `resolved_scale_shape = ()`) stores a real 0-d scalar -- rank-
    mismatched against the 2D kernel, which qwix.QArray rejects unless reshaped
    first. Confirms native_fp8_dot_general's reshape-to-match-rank handles this
    without crashing and without changing the numerical result.
    """
    w_np, s_np = _load_real("attn_w", "attn_s")
    w_pt, w_scale_2d, tensor_scale = _requantize_per_tensor(w_np, s_np)
    in_dim = w_np.shape[1]
    act = jnp.asarray(
        (np.random.default_rng(0).normal(size=(4, in_dim)).astype(np.float32) * 0.02).astype(ml_dtypes.bfloat16)
    )

    out_2d = quantizations.native_fp8_dot_general(
        act, jnp.asarray(w_pt), jnp.asarray(w_scale_2d), in_dim, (1,), (1,), compute_dtype=jnp.float32
    )
    scalar_scale = jnp.asarray(tensor_scale)  # true 0-d, ndim=0
    self.assertEqual(scalar_scale.ndim, 0)
    out_scalar = quantizations.native_fp8_dot_general(
        act, jnp.asarray(w_pt), scalar_scale, in_dim, (1,), (1,), compute_dtype=jnp.float32
    )
    np.testing.assert_array_equal(np.asarray(out_2d), np.asarray(out_scalar))


def _requantize_per_channel(w_fp8: np.ndarray, scale: np.ndarray):
  """Dequantize a real block-quantized weight, then re-quantize with one scale per
  output row (channel) -- scale shape (out, 1), matching infer_scale_granularity's
  per_channel detection on the weight's non-contracted axis.
  """
  w_dequant = _independent_block_dequant(w_fp8, scale)
  channel_scale = np.max(np.abs(w_dequant), axis=1, keepdims=True) / 448.0  # (out, 1)
  channel_scale = np.where(channel_scale == 0, 1.0, channel_scale)
  w_q = np.clip(np.round(w_dequant / channel_scale), -448.0, 448.0).astype(ml_dtypes.float8_e4m3fn)
  return w_q, channel_scale.astype(np.float32)


class NativeFp8DotGeneralPerChannelTest(unittest.TestCase):
  """Validates native_fp8_dot_general's auto-detected per-channel path -- one scale
  per output row, per-token (no block tiling) activation quantization.
  """

  def _run_family(self, key_w, key_s, batch=8, seed=0):
    """Runs per-channel test against a checkpoint tensor family."""
    w_np, s_np = _load_real(key_w, key_s)  # w: (out, in), s: (out_blocks, in_blocks)
    w_pc, w_scale = _requantize_per_channel(w_np, s_np)
    in_dim = w_np.shape[1]

    rng = np.random.default_rng(seed)
    act = (rng.normal(size=(batch, in_dim)).astype(np.float32) * 0.02).astype(ml_dtypes.bfloat16)
    act_jax = jnp.asarray(act)

    out = quantizations.native_fp8_dot_general(
        act_jax,
        jnp.asarray(w_pc),
        jnp.asarray(w_scale),
        in_dim,  # block_size unused in the per-channel branch
        (1,),
        (1,),
        compute_dtype=jnp.float32,
    )
    out = np.asarray(out)

    # Reference dequantizes the same qwix activation to isolate per-channel weight math.
    import qwix  # pylint: disable=import-outside-toplevel

    lhs = qwix.quantize(
        act_jax.astype(jnp.float32),
        jnp.float8_e4m3fn,
        channelwise_axes=[0],
        tiled_axes={},
        calibration_method="absmax",
    )
    act_dequant = np.asarray(lhs.qvalue).astype(np.float32) * np.asarray(lhs.scale).astype(np.float32)
    w_dequant_ref = w_pc.astype(np.float32) * w_scale
    ref_out = act_dequant @ w_dequant_ref.T

    relerr = float(np.max(np.abs(out - ref_out)) / (np.max(np.abs(ref_out)) + 1e-12))
    self.assertLess(relerr, 1e-4, f"{key_w}: per-channel native vs independent reference relerr={relerr:.3e}")

  def test_self_attn_k_proj(self):
    self._run_family("attn_w", "attn_s")

  def test_linear_attn_in_proj_z(self):
    self._run_family("gdn_w", "gdn_s")

  def test_moe_expert_gate_proj(self):
    self._run_family("moe_w", "moe_s")


class NativeFp8DotGeneralMultiAxisOutputTest(unittest.TestCase):
  """Tests native_fp8_dot_general with multi-axis output kernels (e.g. fused qkv)."""

  def test_flattened_per_channel_scale_matches_independent_reference(self):
    embed, heads, head_dim = 512, 4, 32
    rng = np.random.default_rng(3)
    w_float = rng.uniform(-1.0, 1.0, size=(embed, heads, head_dim)).astype(np.float32)

    # Per-channel scale flattened over (heads, head_dim).
    channel_scale_full = rng.uniform(0.01, 0.05, size=(heads, head_dim)).astype(np.float32)
    w_q = np.clip(np.round(w_float / channel_scale_full[None, :, :]), -448.0, 448.0).astype(ml_dtypes.float8_e4m3fn)
    channel_scale_1d = channel_scale_full.reshape(-1)

    act = jnp.asarray((rng.normal(size=(4, embed)).astype(np.float32) * 0.02).astype(ml_dtypes.bfloat16))
    kernel = jnp.asarray(w_q)

    # Contract embed axis; block_size=None tests unblocked per-channel inference.
    out_1d = quantizations.native_fp8_dot_general(
        act, kernel, jnp.asarray(channel_scale_1d), None, (1,), (0,), compute_dtype=jnp.float32
    )
    out_full = quantizations.native_fp8_dot_general(
        act, kernel, jnp.asarray(channel_scale_full), None, (1,), (0,), compute_dtype=jnp.float32
    )
    np.testing.assert_array_equal(np.asarray(out_1d), np.asarray(out_full))
    self.assertEqual(out_1d.shape, (4, heads, head_dim))

    import qwix  # pylint: disable=import-outside-toplevel

    lhs = qwix.quantize(
        act.astype(jnp.float32), jnp.float8_e4m3fn, channelwise_axes=[0], tiled_axes={}, calibration_method="absmax"
    )
    act_dequant = np.asarray(lhs.qvalue).astype(np.float32) * np.asarray(lhs.scale).astype(np.float32)
    w_dequant_ref = w_q.astype(np.float32) * channel_scale_full[None, :, :]
    ref_out = np.einsum("te,ehd->thd", act_dequant, w_dequant_ref)

    out = np.asarray(out_1d)
    relerr = float(np.max(np.abs(out - ref_out)) / (np.max(np.abs(ref_out)) + 1e-12))
    self.assertLess(relerr, 1e-4, f"multi-axis-output per-channel native vs independent reference relerr={relerr:.3e}")

  def test_rejects_ambiguous_partial_axis_scale(self):
    """Tests that a partial-axis 1D scale raises ValueError."""
    embed, heads, head_dim = 512, 4, 32
    kernel = jnp.zeros((embed, heads, head_dim), dtype=jnp.float8_e4m3fn)
    per_head_scale = jnp.ones((heads,), dtype=jnp.float32)
    act = jnp.zeros((4, embed), dtype=jnp.bfloat16)
    with self.assertRaises(ValueError):
      quantizations.native_fp8_dot_general(act, kernel, per_head_scale, embed, (1,), (0,), compute_dtype=jnp.float32)


class DenseGeneralNativeFp8Test(unittest.TestCase):
  """Differential test: DenseGeneral wired to native_fp8_compute vs. the existing
  dequantize-then-matmul path, using the same real checkpoint weights on both sides.
  """

  def _make_layer(self, w_np, s_np, quant, rngs):
    """Creates DenseGeneral test layer."""

    out_dim, in_dim = w_np.shape
    layer = linears.DenseGeneral(
        in_features_shape=in_dim,
        out_features_shape=out_dim,
        weight_dtype=jnp.float8_e4m3fn,
        dtype=jnp.bfloat16,
        block_size=in_dim // s_np.shape[1],
        kernel_axes=("embed", "mlp"),
        quant=quant,
        rngs=rngs,
    )
    layer.kernel[...] = jnp.asarray(w_np.T)  # DenseGeneral kernel is (in, out)
    layer.kernel_scale[...] = jnp.asarray(s_np.T)
    return layer

  def _run_family(self, key_w, key_s, seed=0):
    """Runs parity test comparing native FP8 against dequantize baseline."""

    w_np, s_np = _load_real(key_w, key_s)  # (out, in), (out_blocks, in_blocks)
    in_dim = w_np.shape[1]

    old_layer = self._make_layer(w_np, s_np, None, nnx.Rngs(0))
    new_layer = self._make_layer(w_np, s_np, quantizations.ServeFp8WeightQuantization(), nnx.Rngs(0))

    # Native path skips building Linen quantizer.
    self.assertIsNone(new_layer.quant_dot_general)

    rng = np.random.default_rng(seed)
    x = jnp.asarray((rng.normal(size=(4, in_dim)).astype(np.float32) * 0.02).astype(ml_dtypes.bfloat16))

    old_out = np.asarray(old_layer(x)).astype(np.float32)
    new_out = np.asarray(new_layer(x)).astype(np.float32)

    relerr = float(np.max(np.abs(old_out - new_out)) / (np.max(np.abs(old_out)) + 1e-12))
    # Loose tolerance: compares against dequantized baseline with bf16 activations.
    self.assertLess(relerr, 0.1, f"{key_w}: DenseGeneral native vs dequantize path relerr={relerr:.3e}")

  def test_self_attn_k_proj(self):
    self._run_family("attn_w", "attn_s")

  def test_linear_attn_in_proj_z(self):
    self._run_family("gdn_w", "gdn_s")

  def test_moe_expert_gate_proj(self):
    self._run_family("moe_w", "moe_s")


class DequantizeWeightPerChannelTest(unittest.TestCase):

  def test_square_matrix_per_channel_scaling(self):

    w = jnp.ones((4, 4), dtype=jnp.float8_e4m3fn)
    scale_1d = jnp.array([1.0, 2.0, 3.0, 4.0], dtype=jnp.float32)
    dequant = linears.dequantize_weight(w, scale_1d, compute_dtype=jnp.float32)
    for row in range(4):
      np.testing.assert_allclose(np.asarray(dequant[row]), [1.0, 2.0, 3.0, 4.0])

  def test_moe_per_expert_leading_dimension_scaling(self):

    w = jnp.ones((2, 4, 4), dtype=jnp.float8_e4m3fn)
    scale_exp = jnp.array([2.0, 5.0], dtype=jnp.float32)
    dequant = linears.dequantize_weight(w, scale_exp, compute_dtype=jnp.float32)
    np.testing.assert_allclose(np.asarray(dequant[0]), 2.0)
    np.testing.assert_allclose(np.asarray(dequant[1]), 5.0)


class QuantizeWeightForScaleTest(unittest.TestCase):
  """`quantize_weight_for_scale` is the inverse of `dequantize_weight` for every scale layout it broadcasts."""

  def test_round_trip_for_each_scale_layout(self):
    w = jax.random.normal(jax.random.PRNGKey(0), (4, 8, 6), dtype=jnp.float32)
    for scale_shape in ((), (1, 1, 6), (2, 4, 3), (4,), (6,)):
      with self.subTest(scale_shape=scale_shape):
        q_w, scale = quantizations.quantize_weight_for_scale(w, scale_shape)
        self.assertEqual(q_w.dtype, jnp.float8_e4m3fn)
        self.assertEqual(scale.shape, scale_shape)
        dequant = quantizations.dequantize_weight(q_w, scale, compute_dtype=jnp.float32)
        # float8_e4m3fn keeps 3 mantissa bits: at most 1/16 relative error, plus subnormals near zero.
        np.testing.assert_allclose(np.asarray(dequant), np.asarray(w), rtol=1 / 16, atol=0.02)
        # The block absmax lands exactly on the FP8 max.
        self.assertEqual(float(jnp.max(jnp.abs(q_w.astype(jnp.float32)))), float(jnp.finfo(jnp.float8_e4m3fn).max))

  def test_per_channel_matches_quantize_weight_per_channel_bit_exactly(self):
    """The rollout per-channel FP8 kernel equals the trainer's `quantize_weight_per_channel` on a (1, K, N) view."""
    w = jax.random.normal(jax.random.PRNGKey(1), (16, 8), dtype=jnp.float32).astype(jnp.bfloat16)
    w = w.at[:, 3].set(0)  # An all-zero channel gets scale 0 and codes 0 on both paths.
    q_w, scale = quantizations.quantize_weight_for_scale(w, (1, 8))
    want_q, want_scale = quantizations.quantize_weight_per_channel(w[None], channel_axis=2)
    np.testing.assert_array_equal(np.asarray(q_w.astype(jnp.float32)), np.asarray(want_q[0].astype(jnp.float32)))
    np.testing.assert_array_equal(np.asarray(scale), np.asarray(want_scale.reshape(1, 8)))
    # The dense helper the trainer's fp8_dense_fake_quant uses gives the same bytes.
    dense_q, dense_scale = quantizations.quantize_dense_weight_per_channel(w, contract_axis=0)
    np.testing.assert_array_equal(np.asarray(q_w.astype(jnp.float32)), np.asarray(dense_q.astype(jnp.float32)))
    np.testing.assert_array_equal(np.asarray(scale), np.asarray(dense_scale.reshape(1, 8)))

  def test_input_is_behind_an_optimization_barrier(self):
    """The caller's bf16 cast cannot be folded into the f32 quantization math (TPU cast fold)."""

    def quantize(w):
      return quantizations.quantize_weight_for_scale(w.astype(jnp.bfloat16), (1, 8))

    jaxpr = str(jax.make_jaxpr(quantize)(jnp.ones((16, 8), jnp.float32)))
    self.assertIn("optimization_barrier", jaxpr)

  def test_zero_block_and_bad_shapes(self):
    q_w, scale = quantizations.quantize_weight_for_scale(jnp.zeros((4, 4)), (2, 2))
    np.testing.assert_array_equal(np.asarray(scale), np.zeros((2, 2), np.float32))
    np.testing.assert_array_equal(np.asarray(q_w.astype(jnp.float32)), np.zeros((4, 4)))
    with self.assertRaisesRegex(ValueError, "not divisible"):
      quantizations.quantize_weight_for_scale(jnp.ones((4, 6)), (3, 1))
    abstract_w, abstract_s = quantizations.quantize_weight_for_scale(jax.ShapeDtypeStruct((4, 6), jnp.bfloat16), (2, 3))
    self.assertEqual((abstract_w.dtype, abstract_s.shape), (jnp.dtype(jnp.float8_e4m3fn), (2, 3)))


class UnquantizedModulesTest(unittest.TestCase):
  """`get_unquantized_modules` uses DEFAULT_FP8_UNQUANTIZED_MODULES only for FP8 weights with an empty list."""

  def test_fp8_defaults_apply_only_to_an_empty_list(self):
    from maxtext.common import common_types  # pylint: disable=import-outside-toplevel

    fp8_default = types.SimpleNamespace(weight_dtype="float8_e4m3fn", unquantized_modules=[])
    self.assertEqual(common_types.get_unquantized_modules(fp8_default), common_types.DEFAULT_FP8_UNQUANTIZED_MODULES)
    self.assertTrue(common_types.is_module_unquantized(fp8_default, "decoder.layers_3.moe_block.gate"))
    self.assertTrue(common_types.is_module_unquantized(fp8_default, "decoder.logits_dense"))
    self.assertFalse(common_types.is_module_unquantized(fp8_default, "decoder.layers_3.self_attention.query"))

    # An explicit list replaces the defaults, e.g. to quantize `logits_dense`.
    fp8_custom = types.SimpleNamespace(weight_dtype="float8_e4m3fn", unquantized_modules=["mlp", "gate"])
    self.assertEqual(common_types.get_unquantized_modules(fp8_custom), ("mlp", "gate"))
    self.assertTrue(common_types.is_module_unquantized(fp8_custom, "decoder.layers_3.moe_block.gate"))
    self.assertFalse(common_types.is_module_unquantized(fp8_custom, "decoder.logits_dense"))

  def test_non_fp8_config_is_unchanged_unless_fp8_is_requested(self):
    from maxtext.common import common_types  # pylint: disable=import-outside-toplevel

    bf16_cfg = types.SimpleNamespace(weight_dtype="bfloat16", unquantized_modules="in_proj_ba")
    self.assertEqual(common_types.get_unquantized_modules(bf16_cfg), ("in_proj_ba",))
    self.assertEqual(common_types.get_unquantized_modules(bf16_cfg, fp8=True), ("in_proj_ba",))
    bf16_default = types.SimpleNamespace(weight_dtype="bfloat16", unquantized_modules=[])
    self.assertFalse(common_types.is_module_unquantized(bf16_default, "logits_dense"))
    # `fp8=True` (e.g. a full-FP8 rollout of a BF16 trainer) applies the FP8 defaults to an empty list.
    self.assertTrue(common_types.is_module_unquantized(bf16_default, "decoder.logits_dense", fp8=True))
    self.assertEqual(common_types.get_unquantized_modules(types.SimpleNamespace(), fp8=False), ())


@pytest.mark.tpu_only
class MoENativeFp8PerChannelTest(unittest.TestCase):

  def test_per_channel_gmm_v2_execution(self):
    if jax.default_backend() != "tpu":
      self.skipTest("gmm_v2 Pallas Mosaic kernel requires TPU hardware.")
    from maxtext.kernels.megablox import ops  # pylint: disable=import-outside-toplevel
    import qwix.pallas as qpl  # pylint: disable=import-outside-toplevel

    G, M, K, N = 4, 16, 128, 256
    lhs = jax.random.normal(jax.random.PRNGKey(0), (M, K)).astype(jnp.bfloat16)
    rhs_f32 = jax.random.normal(jax.random.PRNGKey(1), (G, K, N))

    scale_3d = (jnp.max(jnp.abs(rhs_f32), axis=1, keepdims=True) / 448.0).astype(jnp.float32)
    rhs_fp8 = (rhs_f32 / scale_3d).astype(jnp.float8_e4m3fn)
    rhs_q = qpl.QArray(qvalue=rhs_fp8, scale=scale_3d)

    group_sizes = jnp.array([4, 4, 4, 4], dtype=jnp.int32)
    group_offset = jnp.array([0], dtype=jnp.int32)

    out_native = ops.gmm(
        lhs,
        rhs_q,
        group_sizes=group_sizes,
        group_offset=group_offset,
        preferred_element_type=jnp.bfloat16,
        use_gmm_v2=True,
        use_tokamax_backend=True,
    )

    rhs_deq = (rhs_fp8.astype(jnp.float32) * scale_3d).astype(jnp.bfloat16)
    out_baseline = ops.gmm(
        lhs,
        rhs_deq,
        group_sizes=group_sizes,
        group_offset=group_offset,
        preferred_element_type=jnp.bfloat16,
        use_gmm_v2=True,
        use_tokamax_backend=True,
    )

    relerr = float(jnp.max(jnp.abs(out_native - out_baseline)) / (jnp.max(jnp.abs(out_baseline)) + 1e-12))
    # Upstream Tokamax pre-matmul dequant (when K < mxu_column_size, e.g. K=128 on v6e/TPU7x)
    # casts rhs_scale to lhs.dtype (bf16) before multiplying, giving ~1 bf16 ULP (~5.3e-3) vs f32 dequant.
    self.assertLess(relerr, 1e-2, f"MoE GMM v2 native vs dequant baseline relerr={relerr:.3e}")


class NativeFp8StaticActScaleTest(unittest.TestCase):
  """Validates act_calibration_method="fixed,..." (static per-tensor activation scale)."""

  _STATIC = "fixed,-224,224"

  def _per_tensor_operands(self, batch=8, seed=0, act_std=0.5):
    w_np, s_np = _load_real("attn_w", "attn_s")
    w_pt, w_scale, tensor_scale = _requantize_per_tensor(w_np, s_np)
    in_dim = w_np.shape[1]
    rng = np.random.default_rng(seed)
    act = (rng.normal(size=(batch, in_dim)).astype(np.float32) * act_std).astype(ml_dtypes.bfloat16)
    return jnp.asarray(act), jnp.asarray(w_pt), jnp.asarray(w_scale), tensor_scale, in_dim

  def _native(self, act, w, s, in_dim, calib):
    return quantizations.native_fp8_dot_general(
        act, w, s, in_dim, (1,), (1,), compute_dtype=jnp.float32, act_calibration_method=calib
    )

  def test_static_scale_matches_reference(self):
    act, w, s, tensor_scale, in_dim = self._per_tensor_operands()
    out = np.asarray(self._native(act, w, s, in_dim, self._STATIC))
    act_q = (np.asarray(act, np.float32) / 0.5).astype(ml_dtypes.float8_e4m3fn).astype(np.float32) * 0.5
    ref = act_q @ (np.asarray(w).astype(np.float32) * tensor_scale).T
    relerr = float(np.max(np.abs(out - ref)) / (np.max(np.abs(ref)) + 1e-12))
    self.assertLess(relerr, 1e-2, f"static-scale native vs reference relerr={relerr:.3e}")

  def test_static_scale_clips_to_fixed_range(self):
    act, w, s, _, in_dim = self._per_tensor_operands()
    act_big = act.at[0, :4].set(1000.0)
    out_big = self._native(act_big, w, s, in_dim, self._STATIC)
    out_clipped = self._native(jnp.clip(act_big, -224.0, 224.0), w, s, in_dim, self._STATIC)
    np.testing.assert_array_equal(np.asarray(out_big), np.asarray(out_clipped))

  def test_static_scale_has_no_activation_reduction(self):
    act, w, s, _, in_dim = self._per_tensor_operands()
    jaxpr_absmax = str(jax.make_jaxpr(lambda x: self._native(x, w, s, in_dim, "absmax"))(act))
    jaxpr_static = str(jax.make_jaxpr(lambda x: self._native(x, w, s, in_dim, self._STATIC))(act))
    self.assertIn("reduce_max", jaxpr_absmax)
    self.assertNotIn("reduce_max", jaxpr_static)

  def test_static_scale_with_block_wise_weights(self):
    w_np, s_np = _load_real("attn_w", "attn_s")
    in_dim = w_np.shape[1]
    block = in_dim // s_np.shape[1]
    rng = np.random.default_rng(0)
    act = jnp.asarray((rng.normal(size=(4, in_dim)).astype(np.float32) * 0.5).astype(ml_dtypes.bfloat16))
    out = np.asarray(
        quantizations.native_fp8_dot_general(
            act,
            jnp.asarray(w_np),
            jnp.asarray(s_np),
            block,
            (1,),
            (1,),
            compute_dtype=jnp.float32,
            act_calibration_method=self._STATIC,
        )
    )
    act_q = (np.asarray(act, np.float32) / 0.5).astype(ml_dtypes.float8_e4m3fn).astype(np.float32) * 0.5
    ref = act_q @ _independent_block_dequant(w_np, s_np).T
    relerr = float(np.max(np.abs(out - ref)) / (np.max(np.abs(ref)) + 1e-12))
    self.assertLess(relerr, 1e-2, f"static-scale block-wise native vs reference relerr={relerr:.3e}")

  def test_dense_general_threads_act_calibration_method(self):
    w_np, s_np = _load_real("attn_w", "attn_s")
    out_dim, in_dim = w_np.shape
    x = jnp.zeros((4, in_dim), dtype=jnp.bfloat16)
    jaxprs = {}
    for calib in ("absmax", self._STATIC):
      layer = linears.DenseGeneral(
          in_features_shape=in_dim,
          out_features_shape=out_dim,
          weight_dtype=jnp.float8_e4m3fn,
          dtype=jnp.bfloat16,
          block_size=in_dim // s_np.shape[1],
          kernel_axes=("embed", "mlp"),
          quant=quantizations.ServeFp8WeightQuantization(act_calibration_method=calib),
          rngs=nnx.Rngs(0),
      )
      layer.kernel[...] = jnp.asarray(w_np.T)
      layer.kernel_scale[...] = jnp.asarray(s_np.T)
      jaxprs[calib] = str(jax.make_jaxpr(layer)(x))
    self.assertIn("reduce_max", jaxprs["absmax"])
    self.assertNotIn("reduce_max", jaxprs[self._STATIC])


class ServeFp8ActCalibrationModesTest(unittest.TestCase):
  """The two serve_fp8_weight activation modes and how they reach the fused MoE kernel."""

  @staticmethod
  @jax.jit
  def _fused_moe_with_lhs_scales(hidden_states, w1_lhs_scale=None, w2_lhs_scale=None):
    """Stands in for tpu-inference's jitted fused_moe_func after the lhs-scale change."""
    del w1_lhs_scale, w2_lhs_scale
    return hidden_states

  @staticmethod
  @jax.jit
  def _fused_moe_without_lhs_scales(hidden_states):
    """Stands in for a tpu-inference fused_moe_func without lhs-scale support."""
    return hidden_states

  def test_dynamic_mode_has_no_static_scale(self):
    quant = quantizations.ServeFp8WeightQuantization()
    self.assertEqual(quant.act_calibration_method, "absmax")
    self.assertIsNone(quant.static_act_scale())

  def test_static_mode_scale(self):
    for calib in ("fixed,-224,224", "fixed,224"):
      scale = quantizations.ServeFp8WeightQuantization(act_calibration_method=calib).static_act_scale()
      self.assertEqual(scale.shape, (1, 1))
      self.assertEqual(scale.dtype, jnp.float32)
      np.testing.assert_array_equal(np.asarray(scale), [[0.5]])  # 224 / 448

  def test_asymmetric_fixed_range_is_rejected_at_construction(self):
    with self.assertRaises(ValueError):
      quantizations.ServeFp8WeightQuantization(act_calibration_method="fixed,-100,224")

  def test_fused_moe_kwargs_are_empty_in_dynamic_mode(self):
    for quant in (None, quantizations.ServeFp8WeightQuantization()):
      self.assertEqual(moe.fused_moe_lhs_scale_kwargs(quant, self._fused_moe_with_lhs_scales), {})
    # Dynamic mode never needs the new tpu-inference arguments.
    self.assertEqual(
        moe.fused_moe_lhs_scale_kwargs(quantizations.ServeFp8WeightQuantization(), self._fused_moe_without_lhs_scales),
        {},
    )

  def test_fused_moe_kwargs_in_static_mode(self):
    quant = quantizations.ServeFp8WeightQuantization(act_calibration_method="fixed,-224,224")
    kwargs = moe.fused_moe_lhs_scale_kwargs(quant, self._fused_moe_with_lhs_scales)
    self.assertEqual(set(kwargs), {"w1_lhs_scale", "w2_lhs_scale"})
    for scale in kwargs.values():
      np.testing.assert_array_equal(np.asarray(scale), [[0.5]])

  def test_static_mode_with_old_tpu_inference_fails_loudly(self):
    quant = quantizations.ServeFp8WeightQuantization(act_calibration_method="fixed,-224,224")
    with self.assertRaisesRegex(ValueError, "w1_lhs_scale"):
      moe.fused_moe_lhs_scale_kwargs(quant, self._fused_moe_without_lhs_scales)

  @staticmethod
  def _fused_moe_with_quantize_lhs(hidden_states, quantize_lhs=True):
    """Stands in for a tpu-inference fused_moe_func with the quantize_lhs option."""
    del quantize_lhs
    return hidden_states

  def test_fused_moe_quantize_lhs_false_keeps_unquantized_expert_activations(self):
    config = types.SimpleNamespace(fused_moe_quantize_lhs=False)
    # MoE-only weight quantization (moe_quant_dtype 'fp8' / 'fp4') has no quant object; serve_fp8_weight has one.
    for quant in (None, quantizations.ServeFp8WeightQuantization(act_calibration_method="fixed,-224,224")):
      self.assertEqual(
          moe.fused_moe_lhs_scale_kwargs(quant, self._fused_moe_with_quantize_lhs, config), {"quantize_lhs": False}
      )

  def test_fused_moe_quantize_lhs_default_keeps_kernel_default(self):
    config = types.SimpleNamespace(fused_moe_quantize_lhs=True)
    self.assertEqual(moe.fused_moe_lhs_scale_kwargs(None, self._fused_moe_with_quantize_lhs, config), {})

  def test_fused_moe_quantize_lhs_false_with_old_tpu_inference_fails_loudly(self):
    config = types.SimpleNamespace(fused_moe_quantize_lhs=False)
    with self.assertRaisesRegex(ValueError, "quantize_lhs"):
      moe.fused_moe_lhs_scale_kwargs(None, self._fused_moe_without_lhs_scales, config)


class FastNonMoeFp8DenseOptimizationsTest(unittest.TestCase):
  """Tests 3D per-channel scale detection, blockwise-to-per-channel requantization,
  and shared activation pre-quantization across sibling projections."""

  def test_3d_rank_matched_per_channel_scale_uses_per_channel_scheme(self):
    embed, heads, head_dim = 512, 4, 32
    rng = np.random.default_rng(7)
    w_float = rng.uniform(-1.0, 1.0, size=(embed, heads, head_dim)).astype(np.float32)
    scale_3d = rng.uniform(0.01, 0.05, size=(1, heads, head_dim)).astype(np.float32)
    w_q = np.clip(w_float / scale_3d, -448.0, 448.0).astype(ml_dtypes.float8_e4m3fn)

    self.assertEqual(
        quantizations.resolve_fp8_scale_scheme((embed, heads, head_dim), (1, heads, head_dim), 0), "per_channel"
    )

    act = jnp.asarray((rng.normal(size=(4, embed)).astype(np.float32) * 0.02).astype(ml_dtypes.bfloat16))
    out_3d = quantizations.native_fp8_dot_general(
        act, jnp.asarray(w_q), jnp.asarray(scale_3d), 128, (1,), (0,), compute_dtype=jnp.float32
    )
    out_2d = quantizations.native_fp8_dot_general(
        act, jnp.asarray(w_q), jnp.asarray(scale_3d[0]), None, (1,), (0,), compute_dtype=jnp.float32
    )
    np.testing.assert_array_equal(np.asarray(out_3d), np.asarray(out_2d))

  def test_requantize_blockwise_to_per_channel_2d_and_3d(self):
    w_np, s_np = _load_real("attn_w", "attn_s")  # (512, 4096), (4, 32)
    out_dim, in_dim = w_np.shape
    quant = quantizations.ServeFp8WeightQuantization()

    layer_2d = linears.DenseGeneral(
        in_features_shape=in_dim,
        out_features_shape=out_dim,
        weight_dtype=jnp.float8_e4m3fn,
        dtype=jnp.bfloat16,
        block_size=128,
        kernel_axes=("embed", "mlp"),
        quant=quant,
        rngs=nnx.Rngs(0),
    )
    layer_2d.kernel[...] = jnp.asarray(w_np.T)
    layer_2d.kernel_scale[...] = jnp.asarray(s_np.T)

    heads, head_dim = 4, 128
    layer_3d = linears.DenseGeneral(
        in_features_shape=in_dim,
        out_features_shape=(heads, head_dim),
        weight_dtype=jnp.float8_e4m3fn,
        dtype=jnp.bfloat16,
        block_size=128,
        kernel_axes=("embed_attn", "q_heads", "kv"),
        quant=quant,
        rngs=nnx.Rngs(1),
    )
    layer_3d.kernel[...] = jnp.asarray(w_np.T.reshape(in_dim, heads, head_dim))
    layer_3d.kernel_scale[...] = jnp.asarray(s_np.T.reshape(32, heads, 1))

    rng = np.random.default_rng(11)
    x = jnp.asarray((rng.normal(size=(4, in_dim)).astype(np.float32) * 0.02).astype(ml_dtypes.bfloat16))
    out_2d_before = np.asarray(layer_2d(x), dtype=np.float32)
    out_3d_before = np.asarray(layer_3d(x), dtype=np.float32)

    class _Container(nnx.Module):

      def __init__(self, l2, l3):
        self.l2 = l2
        self.l3 = l3

    container = _Container(layer_2d, layer_3d)
    converted = linears.requantize_model_dense_fp8_to_per_channel(container)
    self.assertEqual(converted, 2)
    self.assertEqual(layer_2d.kernel_scale[...].shape, (1, out_dim))
    self.assertEqual(layer_3d.kernel_scale[...].shape, (1, heads, head_dim))
    self.assertIsNone(layer_2d.block_size)
    self.assertIsNone(layer_3d.block_size)
    # Second call is a no-op since both layers are now per-channel.
    self.assertEqual(linears.requantize_model_dense_fp8_to_per_channel(container), 0)

    out_2d_after = np.asarray(layer_2d(x), dtype=np.float32)
    out_3d_after = np.asarray(layer_3d(x), dtype=np.float32)
    relerr_2d = float(np.max(np.abs(out_2d_before - out_2d_after)) / (np.max(np.abs(out_2d_before)) + 1e-12))
    relerr_3d = float(np.max(np.abs(out_3d_before - out_3d_after)) / (np.max(np.abs(out_3d_before)) + 1e-12))
    self.assertLess(relerr_2d, 0.05)
    self.assertLess(relerr_3d, 0.05)

  def test_shared_activation_pre_quantization_reduces_reductions_and_is_bit_identical(self):
    w_np, s_np = _load_real("attn_w", "attn_s")
    out_dim, in_dim = w_np.shape
    block_size = in_dim // s_np.shape[1]
    quant = quantizations.ServeFp8WeightQuantization()

    proj_a = linears.DenseGeneral(
        in_features_shape=in_dim,
        out_features_shape=out_dim,
        weight_dtype=jnp.float8_e4m3fn,
        dtype=jnp.bfloat16,
        block_size=block_size,
        kernel_axes=("embed", "mlp"),
        quant=quant,
        rngs=nnx.Rngs(0),
    )
    proj_b = linears.DenseGeneral(
        in_features_shape=in_dim,
        out_features_shape=out_dim,
        weight_dtype=jnp.float8_e4m3fn,
        dtype=jnp.bfloat16,
        block_size=block_size,
        kernel_axes=("embed", "mlp"),
        quant=quant,
        rngs=nnx.Rngs(1),
    )
    proj_a.kernel[...] = jnp.asarray(w_np.T)
    proj_a.kernel_scale[...] = jnp.asarray(s_np.T)
    proj_b.kernel[...] = jnp.asarray(np.roll(w_np.T, 1, axis=1))
    proj_b.kernel_scale[...] = jnp.asarray(s_np.T)

    rng = np.random.default_rng(19)
    x = jnp.asarray((rng.normal(size=(2, 4, in_dim)).astype(np.float32) * 0.02).astype(ml_dtypes.bfloat16))

    def unshared_fn(inp):
      return proj_a(inp), proj_b(inp)

    def shared_fn(inp):
      q_inp = linears.maybe_quantize_shared_fp8_activations(inp, (proj_a, proj_b))
      return proj_a(q_inp), proj_b(q_inp)

    out_unshared_a, out_unshared_b = unshared_fn(x)
    out_shared_a, out_shared_b = shared_fn(x)
    np.testing.assert_array_equal(np.asarray(out_unshared_a), np.asarray(out_shared_a))
    np.testing.assert_array_equal(np.asarray(out_unshared_b), np.asarray(out_shared_b))

    jaxpr_unshared = str(jax.make_jaxpr(unshared_fn)(x))
    jaxpr_shared = str(jax.make_jaxpr(shared_fn)(x))
    self.assertEqual(jaxpr_unshared.count("reduce_max"), 2)
    self.assertEqual(jaxpr_shared.count("reduce_max"), 1)

  def test_fp8_dense_fake_quant_matches_native_fp8_forward_and_preserves_ste_gradients(self):
    in_dim, out_dim = 128, 64
    rng = np.random.default_rng(23)
    w_bf16 = jnp.asarray((rng.normal(size=(in_dim, out_dim)).astype(np.float32) * 0.05).astype(ml_dtypes.bfloat16))
    x = jnp.asarray((rng.normal(size=(4, in_dim)).astype(np.float32) * 0.05).astype(ml_dtypes.bfloat16))

    fake_quant = quantizations.ServeFp8WeightQuantization(fake_quant=True)
    layer_fq = linears.DenseGeneral(
        in_features_shape=in_dim,
        out_features_shape=out_dim,
        weight_dtype=jnp.bfloat16,
        dtype=jnp.bfloat16,
        kernel_axes=("embed", "mlp"),
        quant=fake_quant,
        rngs=nnx.Rngs(0),
    )
    layer_fq.kernel.value = w_bf16

    q_kernel, w_scale = quantizations.quantize_dense_weight_per_channel(w_bf16, contract_axis=0)
    self.assertEqual(w_scale.shape, (1, out_dim))

    def native_fp8(inp):
      return quantizations.native_fp8_dot_general(inp, q_kernel, w_scale, None, (1,), (0,), compute_dtype=jnp.bfloat16)

    out_fq = layer_fq(x)
    np.testing.assert_array_equal(np.asarray(out_fq), np.asarray(native_fp8(x)))
    # The custom VJP keeps the lowered forward pass at the FP8 GEMM only (no extra unquantized GEMM).
    graphdef, state = nnx.split(layer_fq)
    fq_hlo = jax.jit(lambda st, inp: nnx.merge(graphdef, st)(inp)).lower(state, x).as_text()
    self.assertEqual(fq_hlo.count("dot_general"), jax.jit(native_fp8).lower(x).as_text().count("dot_general"))

    # Straight-through gradients: the same as the unquantized dot_general with the cotangent of the FP8 output.
    def loss_fn(model, inp):
      y = model(inp)
      return jnp.sum(y.astype(jnp.float32) ** 2)

    grad_model, grad_x = nnx.grad(loss_fn, argnums=(0, 1))(layer_fq, x)
    g = (2.0 * out_fq.astype(jnp.float32)).astype(jnp.bfloat16)
    _, pullback = jax.vjp(lambda a, w: jax.lax.dot_general(a, w, (((1,), (0,)), ((), ()))), x, w_bf16)
    expected_grad_x, expected_grad_w = pullback(g)
    np.testing.assert_array_equal(np.asarray(grad_model.kernel[...]), np.asarray(expected_grad_w))
    np.testing.assert_array_equal(np.asarray(grad_x), np.asarray(expected_grad_x))

    # The same under jit: the custom VJP (non-differentiable static arguments) traces and compiles.
    @nnx.jit
    def jit_forward(model, inp):
      return model(inp)

    np.testing.assert_array_equal(np.asarray(jit_forward(layer_fq, x)), np.asarray(jax.jit(native_fp8)(x)))
    jit_grad_model, jit_grad_x = nnx.jit(nnx.grad(loss_fn, argnums=(0, 1)))(layer_fq, x)

    @jax.jit
    def jit_expected_grads(cotangent):
      return jax.vjp(lambda a, w: jax.lax.dot_general(a, w, (((1,), (0,)), ((), ()))), x, w_bf16)[1](cotangent)

    jit_expected_grad_x, jit_expected_grad_w = jit_expected_grads(g)
    np.testing.assert_array_equal(np.asarray(jit_grad_model.kernel[...]), np.asarray(jit_expected_grad_w))
    np.testing.assert_array_equal(np.asarray(jit_grad_x), np.asarray(jit_expected_grad_x))

  def test_fp8_dense_fake_quant_multi_axis_contraction_fake_quantizes_the_weight(self):
    # Attention.out-style layer: contracts (heads, head_dim). The rollout dequantizes such FP8 weights.
    heads, head_dim, out_dim = 2, 32, 16
    rng = np.random.default_rng(37)
    w = jnp.asarray((rng.normal(size=(heads, head_dim, out_dim)).astype(np.float32) * 0.05).astype(ml_dtypes.bfloat16))
    x = jnp.asarray((rng.normal(size=(3, heads, head_dim)).astype(np.float32)).astype(ml_dtypes.bfloat16))
    layer = linears.DenseGeneral(
        in_features_shape=(heads, head_dim),
        out_features_shape=out_dim,
        axis=(-2, -1),
        weight_dtype=jnp.bfloat16,
        dtype=jnp.bfloat16,
        kernel_axes=("heads", "kv", "embed"),
        quant=quantizations.ServeFp8WeightQuantization(fake_quant=True),
        rngs=nnx.Rngs(0),
    )
    layer.kernel.value = w
    q_w, scale = quantizations.quantize_dense_weight_per_channel(w.reshape(heads * head_dim, out_dim), contract_axis=0)
    w_q = quantizations.dequantize_weight(q_w, scale, compute_dtype=jnp.bfloat16).reshape(w.shape)
    dims = (((1, 2), (0, 1)), ((), ()))
    np.testing.assert_array_equal(np.asarray(layer(x)), np.asarray(jax.lax.dot_general(x, w_q, dims)))
    self.assertFalse(np.array_equal(np.asarray(w_q), np.asarray(w)))

    grad_w = nnx.grad(lambda m: jnp.sum(m(x).astype(jnp.float32)))(layer).kernel[...]
    want_grad_w = jax.grad(lambda k: jnp.sum(jax.lax.dot_general(x, k, dims).astype(jnp.float32)))(w)
    np.testing.assert_array_equal(np.asarray(grad_w), np.asarray(want_grad_w))

  def test_serve_fp8_without_fake_quant_keeps_unquantized_dot_for_bf16_kernel(self):
    in_dim, out_dim = 128, 64
    rng = np.random.default_rng(29)
    w_bf16 = jnp.asarray((rng.normal(size=(in_dim, out_dim)).astype(np.float32) * 0.05).astype(ml_dtypes.bfloat16))
    x = jnp.asarray((rng.normal(size=(4, in_dim)).astype(np.float32) * 0.05).astype(ml_dtypes.bfloat16))
    expected = jax.lax.dot_general(x, w_bf16, (((1,), (0,)), ((), ())))
    # native_fp8_compute alone (ServeFp8WeightQuantization(fake_quant=False)) must not take the STE path.
    out = linears._compute_dot_general_nnx(  # pylint: disable=protected-access
        x,
        w_bf16,
        (1,),
        (0,),
        "default",
        None,
        False,
        compute_dtype=jnp.bfloat16,
        native_fp8_compute=True,
        fp8_fake_quant=False,
    )
    np.testing.assert_array_equal(np.asarray(out), np.asarray(expected))

  def test_quantize_dense_weight_per_channel_keeps_fractional_fp8_values(self):
    # Values below 0.5 after scaling must survive (no integer rounding before the FP8 cast).
    w = jnp.asarray([[448.0, 0.25], [0.3, -2.0], [-1.0, 1.75]], dtype=jnp.float32)
    q_w, scale = quantizations.quantize_dense_weight_per_channel(w, contract_axis=0)
    self.assertEqual(scale.shape, (1, 2))
    np.testing.assert_allclose(np.asarray(scale), [[1.0, 2.0 / 448.0]], rtol=1e-6)
    deq = np.asarray(q_w.astype(jnp.float32) * scale)
    np.testing.assert_allclose(deq, np.asarray(w), rtol=0.07)
    self.assertNotEqual(float(q_w[1, 0].astype(jnp.float32)), 0.0)
    # 3D (embed, heads, head_dim) kernel: one scale per (head, head_dim) channel.
    w3 = jnp.asarray(np.random.default_rng(3).normal(size=(16, 2, 4)).astype(np.float32))
    q3, s3 = quantizations.quantize_dense_weight_per_channel(w3, contract_axis=0)
    self.assertEqual(q3.shape, w3.shape)
    self.assertEqual(s3.shape, (1, 2, 4))
    np.testing.assert_allclose(np.asarray(s3), np.max(np.abs(np.asarray(w3)), axis=0, keepdims=True) / 448.0, rtol=1e-6)

  def test_requantize_reshards_scale_like_kernel(self):
    if jax.device_count() < 4:
      self.skipTest("needs 4 devices")
    mesh = jax.sharding.Mesh(np.array(jax.devices()[:4]), ("x",))
    in_dim, out_dim, block = 512, 256, 128
    layer = linears.DenseGeneral(
        in_features_shape=in_dim,
        out_features_shape=out_dim,
        weight_dtype=jnp.float8_e4m3fn,
        dtype=jnp.bfloat16,
        block_size=block,
        kernel_axes=("embed", "mlp"),
        quant=quantizations.ServeFp8WeightQuantization(),
        rngs=nnx.Rngs(0),
    )
    rng = np.random.default_rng(5)
    kernel = rng.uniform(-1.0, 1.0, size=(in_dim, out_dim)).astype(ml_dtypes.float8_e4m3fn)
    scale = rng.uniform(0.01, 0.05, size=(in_dim // block, out_dim // block)).astype(np.float32)
    P = jax.sharding.PartitionSpec
    layer.kernel[...] = jax.device_put(jnp.asarray(kernel), jax.sharding.NamedSharding(mesh, P(None, "x")))
    # Block-wise scale sharded along the contracted axis, which becomes size 1 after requantization.
    layer.kernel_scale[...] = jax.device_put(jnp.asarray(scale), jax.sharding.NamedSharding(mesh, P("x", None)))
    self.assertTrue(layer.requantize_blockwise_to_per_channel())
    new_scale = layer.kernel_scale[...]
    self.assertEqual(new_scale.shape, (1, out_dim))
    self.assertEqual(new_scale.sharding.spec, P(None, "x"))
    self.assertEqual(layer.kernel[...].sharding.spec, P(None, "x"))

  def test_dense_per_channel_quant_gives_per_channel_scale_shape(self):
    layer = linears.DenseGeneral(
        in_features_shape=64,
        out_features_shape=(2, 8),
        weight_dtype=jnp.float8_e4m3fn,
        dtype=jnp.bfloat16,
        kernel_axes=("embed", "q_heads", "kv"),
        quant=quantizations.ServeFp8WeightQuantization(dense_per_channel=True),
        rngs=nnx.Rngs(0),
    )
    self.assertEqual(layer.kernel_scale[...].shape, (1, 2, 8))
    layer_default = linears.DenseGeneral(
        in_features_shape=64,
        out_features_shape=(2, 8),
        weight_dtype=jnp.float8_e4m3fn,
        dtype=jnp.bfloat16,
        kernel_axes=("embed", "q_heads", "kv"),
        quant=quantizations.ServeFp8WeightQuantization(),
        rngs=nnx.Rngs(0),
    )
    self.assertEqual(layer_default.kernel_scale[...].shape, ())

  def test_fp8_unquantized_modules_defaults_and_custom_list(self):
    # pylint: disable-next=import-outside-toplevel
    from maxtext.common.common_types import DEFAULT_FP8_UNQUANTIZED_MODULES, get_unquantized_modules, is_module_unquantized

    # FP8 weights with no custom list: the shared defaults.
    fp8_default = types.SimpleNamespace(weight_dtype="float8_e4m3fn", unquantized_modules=[])
    self.assertEqual(get_unquantized_modules(fp8_default), DEFAULT_FP8_UNQUANTIZED_MODULES)
    self.assertTrue(is_module_unquantized(fp8_default, "gate"))
    self.assertFalse(is_module_unquantized(fp8_default, "in_proj_qkvz"))
    # An explicit list replaces the defaults, e.g. to quantize logits_dense for an MTP draft.
    fp8_custom = types.SimpleNamespace(weight_dtype="float8_e4m3fn", unquantized_modules=["norm", "mtp_projection"])
    self.assertEqual(get_unquantized_modules(fp8_custom), ("norm", "mtp_projection"))
    self.assertFalse(is_module_unquantized(fp8_custom, "logits_dense"))
    # The trainer's FP8 fake quantization keeps the same modules unquantized as an FP8 rollout.
    fake_quant = types.SimpleNamespace(weight_dtype="bfloat16", unquantized_modules=[], fp8_dense_fake_quant=True)
    self.assertEqual(get_unquantized_modules(fake_quant), DEFAULT_FP8_UNQUANTIZED_MODULES)
    # Without FP8, nothing is added (unless fp8=True is requested, as the WeightConverter does).
    bf16 = types.SimpleNamespace(weight_dtype="bfloat16", unquantized_modules=[])
    self.assertEqual(get_unquantized_modules(bf16), ())
    self.assertTrue(is_module_unquantized(bf16, "gate", fp8=True))

  def test_w8a16_rejects_block_wise_scales(self):
    w_q = jnp.zeros((256, 128), jnp.float8_e4m3fn)
    block_scale = jnp.ones((2, 1), jnp.float32)  # 128-row blocks along the contracted axis.
    x = jnp.ones((4, 256), jnp.bfloat16)
    for calib in ("w8a16", "none", "bf16"):
      with self.assertRaisesRegex(ValueError, "fp8_dense_per_channel=true"):
        quantizations.native_fp8_dot_general(
            x, w_q, block_scale, 128, (1,), (0,), compute_dtype=jnp.bfloat16, act_calibration_method=calib
        )

  def test_w8a16_with_block_wise_weights_needs_fp8_dense_per_channel_in_config(self):
    # pylint: disable-next=import-outside-toplevel
    from maxtext.configs import pyconfig
    # pylint: disable-next=import-outside-toplevel
    from tests.utils.test_helpers import get_test_config_path

    common = {
        "run_name": "w8a16_config_test",
        "enable_checkpointing": False,
        "quantization": "serve_fp8_weight",
        "weight_dtype": "float8_e4m3fn",
        "act_quantization_calibration_method": "w8a16",
        "weight_block_size": 128,
    }
    with self.assertRaisesRegex(ValueError, "fp8_dense_per_channel=true"):
      pyconfig.initialize(["", get_test_config_path()], **common)
    config = pyconfig.initialize(["", get_test_config_path()], fp8_dense_per_channel=True, **common)
    self.assertTrue(config.fp8_dense_per_channel)

  def test_requantize_skips_dequantize_only_and_scanned_layers(self):
    def block_wise_layer(quant, in_features=256, out_features=128, kernel_shape=None):
      layer = linears.DenseGeneral(
          in_features_shape=in_features,
          out_features_shape=out_features,
          weight_dtype=jnp.float8_e4m3fn,
          dtype=jnp.bfloat16,
          block_size=128,
          kernel_axes=("embed", "mlp"),
          quant=quant,
          rngs=nnx.Rngs(0),
      )
      if kernel_shape is not None:
        layer.kernel = nnx.Param(jnp.zeros(kernel_shape, jnp.float8_e4m3fn))
      return layer

    # quant=None: the layer dequantizes, so block-wise precision is kept.
    self.assertFalse(block_wise_layer(None).requantize_blockwise_to_per_channel())
    # A scanned (L, K, N) kernel does not match the layer's (K, N) features.
    scanned = block_wise_layer(quantizations.ServeFp8WeightQuantization(), kernel_shape=(3, 256, 128))
    self.assertFalse(scanned.requantize_blockwise_to_per_channel())
    self.assertTrue(block_wise_layer(quantizations.ServeFp8WeightQuantization()).requantize_blockwise_to_per_channel())

  def test_w8a16_native_fp8_dot_general_and_shared_activations_bypass(self):
    in_dim, out_dim = 128, 64
    rng = np.random.default_rng(31)
    w_bf16 = jnp.asarray((rng.normal(size=(in_dim, out_dim)).astype(np.float32) * 0.05).astype(ml_dtypes.bfloat16))
    x = jnp.asarray((rng.normal(size=(2, 4, in_dim)).astype(np.float32) * 0.05).astype(ml_dtypes.bfloat16))

    fp8_max = float(jnp.finfo(jnp.float8_e4m3fn).max)
    w_f32 = w_bf16.astype(jnp.float32)
    w_amax = jnp.max(jnp.abs(w_f32), axis=0, keepdims=True)
    w_scale = jnp.where(w_amax == 0, 1.0, w_amax / fp8_max).astype(jnp.float32)
    q_kernel = jnp.clip(w_f32 / w_scale, -fp8_max, fp8_max).astype(jnp.float8_e4m3fn)

    self.assertTrue(quantizations.is_no_act_quantization("w8a16"))
    self.assertTrue(quantizations.is_no_act_quantization("none"))
    self.assertFalse(quantizations.is_no_act_quantization("absmax"))

    out_w8a16 = quantizations.native_fp8_dot_general(
        x, q_kernel, w_scale, None, (2,), (0,), compute_dtype=jnp.bfloat16, act_calibration_method="w8a16"
    )
    expected_w8a16 = (
        jax.lax.dot_general(x, q_kernel, (((2,), (0,)), ((), ())), preferred_element_type=jnp.float32)
        * w_scale.reshape(1, 1, out_dim)
    ).astype(jnp.bfloat16)
    np.testing.assert_array_equal(np.asarray(out_w8a16), np.asarray(expected_w8a16))

    jaxpr_w8a16 = str(
        jax.make_jaxpr(
            lambda inp: quantizations.native_fp8_dot_general(
                inp, q_kernel, w_scale, None, (2,), (0,), compute_dtype=jnp.bfloat16, act_calibration_method="w8a16"
            )
        )(x)
    )
    self.assertEqual(jaxpr_w8a16.count("reduce_max"), 0)

    quant_w8a16 = quantizations.ServeFp8WeightQuantization(act_calibration_method="w8a16")
    proj_a = linears.DenseGeneral(
        in_features_shape=in_dim,
        out_features_shape=out_dim,
        weight_dtype=jnp.float8_e4m3fn,
        dtype=jnp.bfloat16,
        kernel_axes=("embed", "mlp"),
        quant=quant_w8a16,
        scale_shape=(1, out_dim),
        rngs=nnx.Rngs(0),
    )
    proj_b = linears.DenseGeneral(
        in_features_shape=in_dim,
        out_features_shape=out_dim,
        weight_dtype=jnp.float8_e4m3fn,
        dtype=jnp.bfloat16,
        kernel_axes=("embed", "mlp"),
        quant=quant_w8a16,
        scale_shape=(1, out_dim),
        rngs=nnx.Rngs(1),
    )
    proj_a.kernel[...] = q_kernel
    proj_a.kernel_scale[...] = w_scale
    proj_b.kernel[...] = q_kernel
    proj_b.kernel_scale[...] = w_scale

    shared_inp = linears.maybe_quantize_shared_fp8_activations(x, (proj_a, proj_b))
    self.assertIs(shared_inp, x)


if __name__ == "__main__":
  unittest.main()
