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

"""Tests for the temporary qwen3_5 -> vllm_torch (vllm-torchtpu) weight layout: bf16, FP4 and FP8 routed experts."""

import sys
import unittest

from flax import nnx
from flax.linen import partitioning as nn_partitioning
from flax.traverse_util import flatten_dict
import jax
import jax.numpy as jnp
from jax.sharding import Mesh
import numpy as np
import pytest

from maxtext.common import common_types as ctypes
from maxtext.configs import pyconfig
from maxtext.integration.vllm import vllm_torch_layout
from maxtext.layers import quantizations
from maxtext.utils import maxtext_utils
from maxtext.utils import maxtext_utils_nnx
from maxtext.utils import model_creation_utils
from tests.utils.test_helpers import get_test_config_path

NUM_EXPERTS = 4
EMB = 64
MOE_DIM = 64  # Not a multiple of 128: exercises vllm-torchtpu's [gate | pad | up | pad] padding.
MOE_DIM_ALIGNED = 128
_ROUTED = "mlp.experts.routed_experts."
NUM_LAYERS = 4


def _vllm_torchtpu_quantize_to_native_fp4_kmajor(w, block):
  """Verbatim copy of vllm_torchtpu.layers.core.fused_moe_gmm.quantize_to_native_fp4_kmajor(pack=False)."""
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


def _vllm_torchtpu_quantize_tensor_fp8(w_nk, block):
  """vllm_torchtpu.layers.core.quantization.quantize_tensor(float8_e4m3fn, axis=-1) on vLLM's [E, N, K] layout.

  Followed by `_quantize_and_format_single_moe_weight`'s transposes: returns K-major
  ([E, K, N] float8_e4m3fn, [E, K // B, 1, N] float32).
  """
  w_nk = jnp.asarray(w_nk, jnp.float32)
  size_k = w_nk.shape[-1]
  block = size_k if block is None else block
  blocked = w_nk.reshape(*w_nk.shape[:-1], size_k // block, block)
  fp8_max = float(jnp.finfo(jnp.float8_e4m3fn).max)
  abs_max = jnp.max(jnp.abs(blocked), axis=-1, keepdims=True)
  scale = abs_max * jnp.float32(1.0 / fp8_max)
  scale_inv = jnp.where(scale == 0, jnp.zeros_like(scale), 1.0 / scale)
  q = jnp.clip(blocked * scale_inv, -fp8_max, fp8_max).reshape(w_nk.shape).astype(jnp.float8_e4m3fn)
  q = jnp.swapaxes(q, 1, 2)  # [E, K, N]
  s = jnp.swapaxes(scale[..., 0], 1, 2).astype(jnp.float32)[:, :, None, :]  # [E, K // B, 1, N]
  return q, s


def _vllm_torchtpu_pad_w13_w2(w13_nk, w2_nk):
  """vllm-torchtpu's `_quantize_and_format_single_moe_weight` padding, on vLLM's [E, N, K] layouts."""
  half = w13_nk.shape[1] // 2
  aligned = (half + 127) // 128 * 128
  pad = np.zeros((w13_nk.shape[0], aligned - half, w13_nk.shape[2]), w13_nk.dtype)
  w13_nk = np.concatenate([w13_nk[:, :half], pad, w13_nk[:, half:], pad], axis=1)
  inter = w2_nk.shape[2]
  aligned = (inter + 127) // 128 * 128
  w2_nk = np.concatenate([w2_nk, np.zeros((w2_nk.shape[0], w2_nk.shape[1], aligned - inter), w2_nk.dtype)], axis=2)
  return w13_nk, w2_nk


def _bits(arr):
  """Raw codes of a float4_e2m1fn (low nibble) or float8_e4m3fn (whole byte) array."""
  raw = np.asarray(arr).view(np.uint8)
  return raw & 0xF if arr.dtype == jnp.float4_e2m1fn else raw


def _dequant(q, scale):
  """q [E, K, N] * scale [E, K // B, 1, N]."""
  e, k, n = q.shape
  kb = scale.shape[1]
  qf = np.asarray(q, np.float32).reshape(e, kb, k // kb, n)
  return (qf * np.asarray(scale, np.float32)).reshape(e, k, n)


class Qwen35VllmTorchLayoutTest(unittest.TestCase):
  """Builds a tiny qwen3_5 model and converts its parameters to the vllm_torch layout."""

  @classmethod
  def setUpClass(cls):
    super().setUpClass()
    cls.cfg = cls._make_config()
    mesh = Mesh(maxtext_utils.create_device_mesh(cls.cfg), cls.cfg.mesh_axes)
    rngs = maxtext_utils_nnx.create_nnx_rngs(cls.cfg, rng_key=jax.random.PRNGKey(0))
    with nn_partitioning.axis_rules(cls.cfg.logical_axis_rules):
      model = model_creation_utils.from_config(cls.cfg, mesh=mesh, rngs=rngs, model_mode=ctypes.MODEL_MODE_TRAIN)
    cls.mesh = mesh
    cls.state = nnx.state(model, nnx.Param)
    cls.bf16_out = cls._convert(cls.cfg)

  @staticmethod
  def _make_config(**overrides):
    """Tiny qwen3_5 config (I=64 so the FP4 path pads each w13 half to 128)."""
    kwargs = {
        "run_name": "qwen35_vllm_torch_test",
        "enable_checkpointing": False,
        "log_config": False,
        "skip_jax_distributed_system": True,
        "override_model_config": True,
        "model_name": "qwen3.5-35b-a3b",
        "base_num_decoder_layers": NUM_LAYERS,
        "num_experts": NUM_EXPERTS,
        "num_experts_per_tok": 2,
        "base_emb_dim": EMB,
        "base_num_query_heads": 2,
        "base_num_kv_heads": 2,
        "head_dim": 32,
        "base_mlp_dim": MOE_DIM,
        "base_moe_mlp_dim": MOE_DIM,
        "gdn_key_head_dim": 16,
        "gdn_value_head_dim": 16,
        "gdn_num_key_heads": 2,
        "gdn_num_value_heads": 2,
        "gdn_chunk_size": 4,
        "use_mrope": False,
        "vocab_size": 128,
        "max_target_length": 16,
        "max_prefill_predict_length": 16,
        "per_device_batch_size": 1.0,
        "weight_dtype": "float32",
        "megablox": False,
        "rollout_backend": "vllm_torch",
    }
    kwargs.update(overrides)
    return pyconfig.initialize([sys.argv[0], get_test_config_path()], **kwargs)

  @classmethod
  def _convert(cls, cfg, sampler_tp=1):
    out = vllm_torch_layout.Qwen35VllmTorchLayout(cfg, cls.mesh, sampler_tp).convert(cls.state)
    return {".".join(k): v for k, v in flatten_dict(out).items()}

  def _expert_source(self, layer):
    """The bf16-path w13 [E, H, 2I] / w2 [E, I, H] of `layer`, as float32."""
    p = f"model.layers.{layer}.mlp.experts.routed_experts."
    return np.asarray(self.bf16_out[p + "w13_weight"], np.float32), np.asarray(self.bf16_out[p + "w2_weight"], np.float32)

  def test_bf16_expert_names_shapes_dtypes(self):
    for layer in range(NUM_LAYERS):
      p = f"model.layers.{layer}.mlp.experts.routed_experts."
      self.assertEqual(self.bf16_out[p + "w13_weight"].shape, (NUM_EXPERTS, EMB, 2 * MOE_DIM))
      self.assertEqual(self.bf16_out[p + "w2_weight"].shape, (NUM_EXPERTS, MOE_DIM, EMB))
      self.assertEqual(self.bf16_out[p + "w13_weight"].dtype, jnp.bfloat16)
      self.assertNotIn(p + "w13_weight_scale_inv", self.bf16_out)
    self.assertIn("model.embed_tokens.weight", self.bf16_out)
    self.assertIn("lm_head.weight", self.bf16_out)
    # qwen3_5 cycle of 4: three Gated DeltaNet layers, then one full-attention layer.
    for layer in range(NUM_LAYERS):
      is_attn = layer % 4 == 3
      self.assertEqual(f"model.layers.{layer}.self_attn.qkv_proj.weight" in self.bf16_out, is_attn)
      self.assertEqual(f"model.layers.{layer}.linear_attn.in_proj_qkvz.weight" in self.bf16_out, not is_attn)

  def test_fp4_expert_names_shapes_dtypes_and_rest_unchanged(self):
    for block, (kb13, kb2) in ((None, (1, 1)), (32, (EMB // 32, MOE_DIM_ALIGNED // 32))):
      with self.subTest(moe_weight_block_size=block):
        cfg = self._make_config(rollout_moe_dtype="fp4", moe_weight_block_size=block)
        out = self._convert(cfg)
        for layer in range(NUM_LAYERS):
          p = f"model.layers.{layer}.mlp.experts.routed_experts."
          self.assertEqual(out[p + "w13_weight"].shape, (NUM_EXPERTS, EMB, 2 * MOE_DIM_ALIGNED))
          self.assertEqual(out[p + "w13_weight"].dtype, jnp.float4_e2m1fn)
          self.assertEqual(out[p + "w13_weight_scale_inv"].shape, (NUM_EXPERTS, kb13, 1, 2 * MOE_DIM_ALIGNED))
          self.assertEqual(out[p + "w13_weight_scale_inv"].dtype, jnp.float32)
          self.assertEqual(out[p + "w2_weight"].shape, (NUM_EXPERTS, MOE_DIM_ALIGNED, EMB))
          self.assertEqual(out[p + "w2_weight"].dtype, jnp.float4_e2m1fn)
          self.assertEqual(out[p + "w2_weight_scale_inv"].shape, (NUM_EXPERTS, kb2, 1, EMB))
        # Everything but the routed experts is the bf16 layout, byte for byte.
        expert_keys = {k for k in out if ".mlp.experts.routed_experts." in k}
        self.assertEqual(set(out) - expert_keys, {k for k in self.bf16_out if ".mlp.experts.routed_experts." not in k})
        for k in set(out) - expert_keys:
          np.testing.assert_array_equal(np.asarray(out[k]), np.asarray(self.bf16_out[k]), err_msg=k)

  def test_fp4_matches_vllm_torchtpu_requant_bytes_and_is_close_to_bf16(self):
    for block in (None, 32):
      with self.subTest(moe_weight_block_size=block):
        out = self._convert(self._make_config(rollout_moe_dtype="fp4", moe_weight_block_size=block))
        for layer in range(NUM_LAYERS):
          p = f"model.layers.{layer}.mlp.experts.routed_experts."
          w13, w2 = self._expert_source(layer)  # bf16 values
          # The rollout's own on-load requant of the same bf16 weights: vLLM [E, N, K] -> pad -> K-major quantize.
          w13_nk, w2_nk = _vllm_torchtpu_pad_w13_w2(w13.transpose(0, 2, 1), w2.transpose(0, 2, 1))
          for name, w_nk in (("w13", w13_nk), ("w2", w2_nk)):
            w_kn = jnp.asarray(w_nk.transpose(0, 2, 1))
            ref_q, ref_s = _vllm_torchtpu_quantize_to_native_fp4_kmajor(w_kn, w_kn.shape[1] if block is None else block)
            np.testing.assert_array_equal(_bits(out[p + f"{name}_weight"]), _bits(ref_q), err_msg=f"{p}{name}")
            np.testing.assert_array_equal(
                np.asarray(out[p + f"{name}_weight_scale_inv"]).view(np.uint32),
                np.asarray(ref_s).view(np.uint32),
                err_msg=f"{p}{name} scale",
            )
          # Dequantized FP4 stays within one FP4 step (<= scale) of bf16, and the padding is exactly zero.
          deq13 = _dequant(out[p + "w13_weight"], out[p + "w13_weight_scale_inv"])
          deq2 = _dequant(out[p + "w2_weight"], out[p + "w2_weight_scale_inv"])
          pad = slice(MOE_DIM, MOE_DIM_ALIGNED)
          np.testing.assert_array_equal(deq13[..., pad], 0.0)
          np.testing.assert_array_equal(deq13[..., MOE_DIM_ALIGNED + MOE_DIM :], 0.0)
          np.testing.assert_array_equal(deq2[:, pad, :], 0.0)
          np.testing.assert_array_equal(np.asarray(out[p + "w13_weight_scale_inv"])[..., pad], 0.0)
          deq13 = np.concatenate([deq13[..., :MOE_DIM], deq13[..., MOE_DIM_ALIGNED : MOE_DIM_ALIGNED + MOE_DIM]], -1)
          deq2 = deq2[:, :MOE_DIM, :]
          for deq, ref in ((deq13, w13), (deq2, w2)):
            tol = np.abs(ref).max() / 6.0 + 1e-12
            self.assertLessEqual(float(np.abs(deq - ref).max()), tol)
            rel = np.linalg.norm(deq - ref) / np.linalg.norm(ref)
            self.assertLess(rel, 0.25)

  def test_fp4_matches_maxtext_quantize_and_fake_quant(self):
    """The emitted FP4 bytes are the trainer's FP4 helper's: same codes and scales, and their dequantized
    values are exactly what moe_fake_quant_dtype='fp4' trains with."""
    for block in (None, 32):
      with self.subTest(moe_weight_block_size=block):
        out = self._convert(self._make_config(rollout_moe_dtype="fp4", moe_weight_block_size=block))
        w13, _ = self._expert_source(0)
        w13 = jnp.asarray(w13, jnp.bfloat16)
        kwargs = {"weight_dtype": jnp.float4_e2m1fn, "block_size": block}
        mt_q, mt_s = quantizations.quantize_weight_per_channel(w13, **kwargs)
        q = np.asarray(out["model.layers.0.mlp.experts.routed_experts.w13_weight"])
        q = np.concatenate([q[..., :MOE_DIM], q[..., MOE_DIM_ALIGNED : MOE_DIM_ALIGNED + MOE_DIM]], -1)
        s = np.asarray(out["model.layers.0.mlp.experts.routed_experts.w13_weight_scale_inv"])[:, :, 0]
        s = np.concatenate([s[..., :MOE_DIM], s[..., MOE_DIM_ALIGNED : MOE_DIM_ALIGNED + MOE_DIM]], -1)
        np.testing.assert_array_equal(s.view(np.uint32), np.asarray(mt_s).reshape(s.shape).view(np.uint32))
        np.testing.assert_array_equal(_bits(q), _bits(mt_q))
        fake = quantizations.fake_quantize_weight_per_channel(w13, **kwargs)
        deq = quantizations.dequantize_weight(jnp.asarray(q), jnp.asarray(s).reshape(mt_s.shape), jnp.bfloat16)
        # Compared as values: the straight-through `w_q + (w - w)` turns a dequantized -0.0 into +0.0.
        np.testing.assert_array_equal(np.asarray(fake, np.float32), np.asarray(deq, np.float32))

  def test_fp8_expert_names_shapes_dtypes_and_matches_vllm_torchtpu_requant_bytes(self):
    """rollout_moe_dtype=fp8: FP4's names, shapes and padding with float8_e4m3fn values, bit-identical to the
    rollout's own on-load requant (`quantize_tensor` on vLLM's [E, N, K], then transposed to K-major).
    Per-channel only: the config rejects rollout_moe_dtype=fp8 with moe_weight_block_size (K-block FP8 is
    covered by QuantizeFp8KmajorTest)."""
    out = self._convert(self._make_config(rollout_moe_dtype="fp8"))
    for layer in range(NUM_LAYERS):
      p = f"model.layers.{layer}.mlp.experts.routed_experts."
      self.assertEqual(out[p + "w13_weight"].shape, (NUM_EXPERTS, EMB, 2 * MOE_DIM_ALIGNED))
      self.assertEqual(out[p + "w13_weight"].dtype, jnp.float8_e4m3fn)
      self.assertEqual(out[p + "w13_weight_scale_inv"].shape, (NUM_EXPERTS, 1, 1, 2 * MOE_DIM_ALIGNED))
      self.assertEqual(out[p + "w13_weight_scale_inv"].dtype, jnp.float32)
      self.assertEqual(out[p + "w2_weight"].shape, (NUM_EXPERTS, MOE_DIM_ALIGNED, EMB))
      self.assertEqual(out[p + "w2_weight"].dtype, jnp.float8_e4m3fn)
      self.assertEqual(out[p + "w2_weight_scale_inv"].shape, (NUM_EXPERTS, 1, 1, EMB))
      w13, w2 = self._expert_source(layer)  # bf16 values, MaxText K-major [E, H, 2I] / [E, I, H]
      w13_nk, w2_nk = _vllm_torchtpu_pad_w13_w2(w13.transpose(0, 2, 1), w2.transpose(0, 2, 1))
      for name, w_nk in (("w13", w13_nk), ("w2", w2_nk)):
        ref_q, ref_s = jax.jit(_vllm_torchtpu_quantize_tensor_fp8, static_argnums=1)(w_nk, None)
        np.testing.assert_array_equal(_bits(out[p + name + "_weight"]), _bits(ref_q), err_msg=f"{p}{name}")
        np.testing.assert_array_equal(
            np.asarray(out[p + name + "_weight_scale_inv"]).view(np.uint32),
            np.asarray(ref_s).view(np.uint32),
            err_msg=f"{p}{name} scale",
        )
    expert_keys = {k for k in out if ".mlp.experts.routed_experts." in k}
    self.assertEqual(set(out) - expert_keys, {k for k in self.bf16_out if ".mlp.experts.routed_experts." not in k})
    for k in set(out) - expert_keys:
      np.testing.assert_array_equal(np.asarray(out[k]), np.asarray(self.bf16_out[k]), err_msg=k)

  @pytest.mark.tpu_only
  def test_quantized_experts_use_bf16_cast_of_f32_trainer_weights_under_jit(self):
    """Regression (TPU only): FP4 / FP8 codes come from the bf16 cast of f32 trainer weights, not the raw f32.

    Without an optimization barrier, XLA on TPU (excess precision allowed) folds the f32 -> bf16 -> f32 round
    trip, so the experts are quantized from the raw f32 weights. Weights sitting on a rounding midpoint in
    bf16 then round the other way once a small f32 update moves them off it. CPU does not fold.
    """
    # I = 128 needs no [gate | pad | up | pad] padding, like Qwen3.5-35B-A3B (I = 512); the padding's concat
    # would otherwise materialize the bf16 cast and hide the folding.
    i = MOE_DIM_ALIGNED
    e, h = NUM_EXPERTS, EMB
    rng = np.random.default_rng(0)
    fp4_ref = jax.jit(lambda w: _vllm_torchtpu_quantize_to_native_fp4_kmajor(w, w.shape[1]))
    fp8_ref = jax.jit(lambda w: _vllm_torchtpu_quantize_tensor_fp8(jnp.swapaxes(w.astype(jnp.float32), 1, 2), None))
    # Per dtype: the absmax and the rounding midpoints below it (in units of `unit`, all exact in bf16).
    cases = (
        ("fp4", 6.0, (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0), 2.0**-6, fp4_ref),
        ("fp8", 448.0, (1.0625, 1.1875, 2.125, 4.25, 8.5, 17.0, 34.0, 68.0, 136.0, 272.0), 2.0**-10, fp8_ref),
    )
    for dtype, absmax, mids, unit, ref in cases:
      with self.subTest(rollout_moe_dtype=dtype):
        cfg = self._make_config(rollout_moe_dtype=dtype, base_moe_mlp_dim=i, base_mlp_dim=i)
        layout = vllm_torch_layout.Qwen35VllmTorchLayout(cfg, self.mesh, 1)
        mids = np.asarray(mids, np.float32)

        def midpoint_channel(k, mids=mids, absmax=absmax, unit=unit):
          col = np.resize(np.concatenate([mids, -mids]), k - 1) * np.float32(unit)
          return np.concatenate([[absmax * unit], col]).astype(jnp.bfloat16)

        base_wi = np.asarray((rng.standard_normal((e, h, 2 * i)) * 0.02).astype(jnp.bfloat16))
        base_wo = np.asarray((rng.standard_normal((e, i, h)) * 0.02).astype(jnp.bfloat16))
        base_wi[0, :, 3] = midpoint_channel(h)
        base_wo[1, :, 5] = midpoint_channel(i)

        # f32 "trainer" weights: bf16 values plus updates far below half a bf16 ulp (2^-9 relative), so their
        # bf16 cast is exactly `base`. The midpoint channels move off their ties by 2^-12 relative, alternately
        # up and down; the absmax row stays put.
        def perturb(base, row_mask):
          b32 = base.astype(np.float32)
          w = b32 * (1 + rng.uniform(-(2.0**-12), 2.0**-12, b32.shape).astype(np.float32))
          sign = np.where(np.arange(b32.shape[1]) % 2 == 0, 1.0, -1.0).astype(np.float32)[None, :, None]
          nudged = b32 * (np.float32(1) + sign * np.float32(2.0**-12))
          w[row_mask] = nudged[row_mask]
          w[:, 0, :] = b32[:, 0, :]
          return w

        mask_wi = np.zeros(base_wi.shape, bool)
        mask_wi[0, 1:, 3] = True
        mask_wo = np.zeros(base_wo.shape, bool)
        mask_wo[1, 1:, 5] = True
        wi32, wo32 = perturb(base_wi, mask_wi), perturb(base_wo, mask_wo)
        np.testing.assert_array_equal(wi32.astype(jnp.bfloat16).view(np.uint16), base_wi.view(np.uint16))
        np.testing.assert_array_equal(wo32.astype(jnp.bfloat16).view(np.uint16), base_wo.view(np.uint16))

        def emit(wi, wo, layout=layout):
          out = {}
          layout._quantized_experts(wi, wo, "", out)  # pylint: disable=protected-access
          return out

        out = jax.jit(emit)(jnp.asarray(wi32), jnp.asarray(wo32))
        for name, base, w32 in (("w13", base_wi, wi32), ("w2", base_wo, wo32)):
          q, scale = ref(jnp.asarray(base))  # bf16 in: nothing to fold
          np.testing.assert_array_equal(_bits(out[_ROUTED + name + "_weight"]), _bits(q), err_msg=f"{dtype} {name}")
          np.testing.assert_array_equal(
              np.asarray(out[_ROUTED + name + "_weight_scale_inv"]).view(np.uint32),
              np.asarray(scale).view(np.uint32),
              err_msg=f"{dtype} {name} scale",
          )
          # The check is sensitive: quantizing the raw f32 weights gives different codes on the midpoint channel.
          raw_q, _ = ref(jnp.asarray(w32))
          self.assertGreater(int(np.sum(_bits(raw_q) != _bits(q))), 0, msg=f"{dtype} {name}")

  def test_param_prefix(self):
    out = self._convert(self._make_config(rollout_moe_dtype="fp4", vllm_torch_param_prefix="language_model."))
    self.assertTrue(all(k.startswith("language_model.") for k in out))
    self.assertIn("language_model.model.layers.0.mlp.experts.routed_experts.w13_weight_scale_inv", out)

  def test_mtp_export_bf16_fp8_fp4(self):
    cfg_bf16 = self._make_config(mtp_num_layers=1)
    mesh = Mesh(maxtext_utils.create_device_mesh(cfg_bf16), cfg_bf16.mesh_axes)
    rngs = maxtext_utils_nnx.create_nnx_rngs(cfg_bf16, rng_key=jax.random.PRNGKey(7))
    with nn_partitioning.axis_rules(cfg_bf16.logical_axis_rules):
      model = model_creation_utils.from_config(cfg_bf16, mesh=mesh, rngs=rngs, model_mode=ctypes.MODEL_MODE_TRAIN)
    mtp_state = nnx.state(model, nnx.Param)

    def _conv(cfg):
      nested = vllm_torch_layout.convert_for_vllm_torch(mtp_state, cfg, mesh, sampler_tp=2)
      return {".".join(k): v for k, v in flatten_dict(nested).items()}

    # BF16: 4 top-level mtp.* + 12 mtp.layers.0.* (2 norms + gate + 2 routed + 3 shared + 4 attn) = 16
    bf16_out = _conv(cfg_bf16)
    mtp_bf16 = {k: v for k, v in bf16_out.items() if k.startswith("mtp.")}
    self.assertEqual(len(mtp_bf16), 16, msg=sorted(mtp_bf16))
    self.assertEqual(tuple(mtp_bf16["mtp.pre_fc_norm_embedding.weight"].shape), (EMB,))
    self.assertEqual(tuple(mtp_bf16["mtp.pre_fc_norm_hidden.weight"].shape), (EMB,))
    self.assertEqual(tuple(mtp_bf16["mtp.norm.weight"].shape), (EMB,))
    self.assertEqual(tuple(mtp_bf16["mtp.fc.weight"].shape), (2 * EMB, EMB))
    self.assertEqual(mtp_bf16["mtp.fc.weight"].dtype, jnp.bfloat16)
    self.assertEqual(tuple(mtp_bf16["mtp.layers.0." + _ROUTED + "w13_weight"].shape), (NUM_EXPERTS, EMB, 2 * MOE_DIM))
    self.assertEqual(tuple(mtp_bf16["mtp.layers.0." + _ROUTED + "w2_weight"].shape), (NUM_EXPERTS, MOE_DIM, EMB))

    # FP4 & FP8: +2 scale_inv tensors -> 18 mtp.* tensors, matching reference quantizer bitwise
    for dtype, block, ref_fn in (
        ("fp4", 64, lambda w: _vllm_torchtpu_quantize_to_native_fp4_kmajor(w, 64)),
        ("fp8", None, lambda w: _vllm_torchtpu_quantize_tensor_fp8(np.asarray(w, np.float32).transpose(0, 2, 1), None)),
    ):
      with self.subTest(dtype=dtype):
        cfg_q = self._make_config(mtp_num_layers=1, rollout_moe_dtype=dtype, moe_weight_block_size=block)
        q_out = _conv(cfg_q)
        mtp_q = {k: v for k, v in q_out.items() if k.startswith("mtp.")}
        self.assertEqual(len(mtp_q), 18, msg=sorted(mtp_q))
        w13_q = mtp_q["mtp.layers.0." + _ROUTED + "w13_weight"]
        w13_s = mtp_q["mtp.layers.0." + _ROUTED + "w13_weight_scale_inv"]
        self.assertEqual(tuple(w13_q.shape), (NUM_EXPERTS, EMB, 2 * MOE_DIM_ALIGNED))
        self.assertEqual(w13_s.dtype, jnp.float32)
        # Verify padded BF16 MTP expert matches reference quantizer bitwise
        w13_bf16 = np.asarray(mtp_bf16["mtp.layers.0." + _ROUTED + "w13_weight"])
        w2_bf16 = np.asarray(mtp_bf16["mtp.layers.0." + _ROUTED + "w2_weight"])
        w13_pad_nk, _ = _vllm_torchtpu_pad_w13_w2(w13_bf16.transpose(0, 2, 1), w2_bf16.transpose(0, 2, 1))
        rq, rs = ref_fn(jnp.asarray(w13_pad_nk.transpose(0, 2, 1), jnp.bfloat16))
        np.testing.assert_array_equal(_bits(w13_q), _bits(rq))
        np.testing.assert_array_equal(np.asarray(w13_s).view(np.uint32), np.asarray(rs).view(np.uint32))

    # Prefix propagation applies to mtp.* keys too
    pref_out = _conv(self._make_config(mtp_num_layers=1, rollout_moe_dtype="fp4", vllm_torch_param_prefix="lm."))
    self.assertIn("lm.mtp.fc.weight", pref_out)
    self.assertIn("lm.mtp.layers.0." + _ROUTED + "w13_weight_scale_inv", pref_out)


class QuantizeFp8KmajorTest(unittest.TestCase):
  """quantize_fp8_kmajor is bit-identical to vllm-torchtpu's quantize_tensor, including zero blocks."""

  def test_matches_reference_bitwise(self):
    rng = np.random.default_rng(0)
    w = rng.standard_normal((3, 256, 96)).astype(np.float32)
    w[0, :, 5] = 0.0
    w[1, :128, 7] = 0.0
    w = jnp.asarray(w).astype(jnp.bfloat16)
    for block in (None, 64, 128):
      with self.subTest(block=block):
        q, s = jax.jit(vllm_torch_layout.quantize_fp8_kmajor, static_argnums=1)(w, block)
        w_nk = np.asarray(w, np.float32).transpose(0, 2, 1)
        rq, rs = jax.jit(_vllm_torchtpu_quantize_tensor_fp8, static_argnums=1)(w_nk, block)
        np.testing.assert_array_equal(_bits(q), _bits(rq))
        np.testing.assert_array_equal(np.asarray(s).view(np.uint32), np.asarray(rs).view(np.uint32))
        self.assertEqual(float(np.asarray(s)[0, 0, 0, 5]), 0.0)

  def test_rejects_indivisible_block(self):
    with self.assertRaisesRegex(ValueError, "not divisible"):
      vllm_torch_layout.quantize_fp8_kmajor(jnp.zeros((1, 96, 8)), 64)


class QuantizeFp4KmajorTest(unittest.TestCase):
  """quantize_fp4_kmajor is bit-identical to vllm-torchtpu's quantizer, including zero blocks and ties."""

  def test_matches_reference_bitwise(self):
    rng = np.random.default_rng(0)
    w = rng.standard_normal((3, 256, 96)).astype(np.float32)
    w[0, :, 5] = 0.0  # all-zero channel: scale 0, not 1e-12
    w[1, :128, 7] = 0.0  # all-zero K block
    w = jnp.asarray(w).astype(jnp.bfloat16)
    for block in (None, 64, 128):
      with self.subTest(block=block):
        q, s = jax.jit(vllm_torch_layout.quantize_fp4_kmajor, static_argnums=1)(w, block)
        rq, rs = _vllm_torchtpu_quantize_to_native_fp4_kmajor(w, 256 if block is None else block)
        np.testing.assert_array_equal(_bits(q), _bits(rq))
        np.testing.assert_array_equal(np.asarray(s).view(np.uint32), np.asarray(rs).view(np.uint32))
        self.assertEqual(float(np.asarray(s)[0, 0, 0, 5]), 0.0)

  def test_matches_installed_vllm_torchtpu_if_available(self):
    try:
      from vllm_torchtpu.layers.core import fused_moe_gmm  # pylint: disable=import-outside-toplevel
    except ImportError:
      self.skipTest("vllm_torchtpu not installed")
    w = jnp.asarray(np.random.default_rng(1).standard_normal((2, 128, 64)), jnp.bfloat16)
    q, s = vllm_torch_layout.quantize_fp4_kmajor(w, None)
    rq, rs = fused_moe_gmm.quantize_to_native_fp4_kmajor(w, block=128, pack=False)
    np.testing.assert_array_equal(_bits(q), _bits(rq))
    np.testing.assert_array_equal(np.asarray(s).view(np.uint32), np.asarray(rs).view(np.uint32))

  def test_rejects_indivisible_block(self):
    with self.assertRaisesRegex(ValueError, "not divisible"):
      vllm_torch_layout.quantize_fp4_kmajor(jnp.zeros((1, 96, 8)), 64)


class Qwen35VllmTorchLayoutFp8TrainerFp4RolloutTest(unittest.TestCase):
  """FP8 fake-quant trainer (moe_weight_block_size=None) feeding an FP4 sampler with MOE_REQUANTIZE_BLOCK_SIZE=256.

  `moe_fake_quant_dtype='fp8'` (required by `moe_fp8_native_fwd`) rejects any `moe_weight_block_size`, so the rollout's
  FP4 K-block comes from `rollout_moe_weight_block_size`. Uses H=512 and I=256 so block 256 divides both K dims.
  """

  EMB = 512
  MOE_DIM = 256  # Already a multiple of 128: no [gate | pad | up | pad] padding.
  BLOCK = 256

  @classmethod
  def _make_config(cls, **overrides):
    """Tiny qwen3_5 config with an FP8 fake-quant trainer and an FP4 rollout."""
    kwargs = {
        "run_name": "qwen35_vllm_torch_fp8_trainer_test",
        "enable_checkpointing": False,
        "log_config": False,
        "skip_jax_distributed_system": True,
        "override_model_config": True,
        "model_name": "qwen3.5-35b-a3b",
        "base_num_decoder_layers": NUM_LAYERS,
        "num_experts": NUM_EXPERTS,
        "num_experts_per_tok": 2,
        "base_emb_dim": cls.EMB,
        "base_num_query_heads": 2,
        "base_num_kv_heads": 2,
        "head_dim": 32,
        "base_mlp_dim": cls.MOE_DIM,
        "base_moe_mlp_dim": cls.MOE_DIM,
        "gdn_key_head_dim": 16,
        "gdn_value_head_dim": 16,
        "gdn_num_key_heads": 2,
        "gdn_num_value_heads": 2,
        "gdn_chunk_size": 4,
        "use_mrope": False,
        "vocab_size": 128,
        "max_target_length": 16,
        "max_prefill_predict_length": 16,
        "per_device_batch_size": 1.0,
        "weight_dtype": "float32",
        "megablox": False,
        "rollout_backend": "vllm_torch",
        "moe_fake_quant_dtype": "fp8",
        "rollout_moe_dtype": "fp4",
    }
    kwargs.update(overrides)
    return pyconfig.initialize([sys.argv[0], get_test_config_path()], **kwargs)

  @classmethod
  def setUpClass(cls):
    """Builds the H=512 / I=256 qwen3_5 model once for the class."""
    super().setUpClass()
    cls.cfg = cls._make_config(rollout_moe_weight_block_size=cls.BLOCK)
    mesh = Mesh(maxtext_utils.create_device_mesh(cls.cfg), cls.cfg.mesh_axes)
    rngs = maxtext_utils_nnx.create_nnx_rngs(cls.cfg, rng_key=jax.random.PRNGKey(0))
    with nn_partitioning.axis_rules(cls.cfg.logical_axis_rules):
      model = model_creation_utils.from_config(cls.cfg, mesh=mesh, rngs=rngs, model_mode=ctypes.MODEL_MODE_TRAIN)
    cls.mesh = mesh
    cls.state = nnx.state(model, nnx.Param)

  @classmethod
  def _convert(cls, cfg):
    out = vllm_torch_layout.Qwen35VllmTorchLayout(cfg, cls.mesh, 1).convert(cls.state)
    return {".".join(k): v for k, v in flatten_dict(out).items()}

  def test_config_keeps_trainer_per_channel(self):
    """The trainer stays per-channel while the layout uses the rollout block."""
    self.assertTrue(self.cfg.fp8_moe_fake_quant)
    self.assertIsNone(self.cfg.moe_weight_block_size)
    self.assertEqual(self.cfg.rollout_moe_weight_block_size, self.BLOCK)
    layout = vllm_torch_layout.Qwen35VllmTorchLayout(self.cfg, self.mesh, 1)
    self.assertEqual(layout.moe_block_size, self.BLOCK)

  def test_fp4_block_256_shapes_and_bytes_match_vllm_torchtpu_requant(self):
    out = self._convert(self.cfg)
    bf16 = self._convert(self._make_config(moe_fake_quant_dtype="bf16", rollout_moe_dtype="bf16"))
    for layer in range(NUM_LAYERS):
      p = f"model.layers.{layer}.{_ROUTED}"
      self.assertEqual(out[p + "w13_weight"].dtype, jnp.float4_e2m1fn)
      self.assertEqual(out[p + "w13_weight"].shape, (NUM_EXPERTS, self.EMB, 2 * self.MOE_DIM))
      self.assertEqual(out[p + "w13_weight_scale_inv"].shape, (NUM_EXPERTS, self.EMB // self.BLOCK, 1, 2 * self.MOE_DIM))
      self.assertEqual(out[p + "w2_weight"].shape, (NUM_EXPERTS, self.MOE_DIM, self.EMB))
      self.assertEqual(out[p + "w2_weight_scale_inv"].shape, (NUM_EXPERTS, self.MOE_DIM // self.BLOCK, 1, self.EMB))
      for name in ("w13", "w2"):
        # The sampler's own on-load requant (MOE_REQUANTIZE_BLOCK_SIZE=256) of the same bf16 expert weights.
        w_kn = jnp.asarray(np.asarray(bf16[p + f"{name}_weight"], np.float32))
        ref_q, ref_s = _vllm_torchtpu_quantize_to_native_fp4_kmajor(w_kn, self.BLOCK)
        np.testing.assert_array_equal(_bits(out[p + f"{name}_weight"]), _bits(ref_q), err_msg=f"{p}{name}")
        np.testing.assert_array_equal(
            np.asarray(out[p + f"{name}_weight_scale_inv"]).view(np.uint32),
            np.asarray(ref_s).view(np.uint32),
            err_msg=f"{p}{name} scale",
        )

  def test_without_rollout_block_falls_back_to_per_channel(self):
    """Without rollout_moe_weight_block_size the FP8 trainer can only export per-channel FP4 (one K block)."""
    out = self._convert(self._make_config())
    p = f"model.layers.0.{_ROUTED}"
    self.assertEqual(out[p + "w13_weight_scale_inv"].shape[1], 1)
    self.assertEqual(out[p + "w2_weight_scale_inv"].shape[1], 1)

  def test_moe_weight_block_size_still_rejected_with_fp8_fake_quant(self):
    """The trainer-side block size stays incompatible with FP8 fake quant."""
    with self.assertRaisesRegex(ValueError, "moe_fake_quant_dtype='fp8'"):
      self._make_config(moe_weight_block_size=self.BLOCK)


if __name__ == "__main__":
  unittest.main()
