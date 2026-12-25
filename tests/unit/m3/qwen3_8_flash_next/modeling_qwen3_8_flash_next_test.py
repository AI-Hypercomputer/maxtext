# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Unit tests for the Qwen3.8-Flash-Next m3 model against the PyTorch reference.

Sections:
  * Hyper-connection and normalization layers
  * Gated DeltaNet layer
  * Gated DeltaNet recurrence numerics
  * Qwen Sparse Attention and indexer
  * Sparse MoE block
  * SplitMix64 n-gram hashing and PLE
  * Decoder backbone, scan parity, and m3 registration
  * MTP draft block and integrated loss
"""

import functools
import importlib
import importlib.util
import os
import re
import types
from types import SimpleNamespace
from typing import Any
import unittest
from unittest import mock
import warnings

from absl.testing import absltest
from flax import nnx
import jax
import jax.numpy as jnp
from maxtext.configs import pyconfig  # pylint: disable=no-name-in-module
from maxtext.m3 import models as m3_models
from maxtext.m3.configs.moe_config import MoEConfig
from maxtext.m3.core import sharding as m3_sharding  # pylint: disable=no-name-in-module
from maxtext.m3.core.interfaces import CausalLM, CausalLMOutput
from maxtext.m3.infra import quantization as m3_quantization  # pylint: disable=no-name-in-module
from maxtext.m3.infra import remat as m3_remat  # pylint: disable=no-name-in-module
from maxtext.m3.models.qwen3_8_flash_next import modeling_qwen3_8_flash_next  # pylint: disable=no-name-in-module
from maxtext.utils import globals as maxtext_globals  # pylint: disable=no-name-in-module
from maxtext.utils.vocabulary_tiling import vocab_tiling_nnx_loss
from tests.utils import m3_test_utils
import numpy as np
import optax
import pytest

torch: Any
configuration_qwen4_exp: Any
modeling_qwen4_exp: Any

try:
  import torch  # pylint: disable=g-import-not-at-top
  from transformers.models.qwen4_exp import configuration_qwen4_exp  # pylint: disable=g-import-not-at-top
  from transformers.models.qwen4_exp import modeling_qwen4_exp  # pylint: disable=g-import-not-at-top

  _HAS_QWEN4_EXP = True
except ImportError:
  torch = None
  configuration_qwen4_exp = None
  modeling_qwen4_exp = None
  _HAS_QWEN4_EXP = False

# Tolerances for fp32 JAX-vs-PyTorch parity of the chunked gated delta rule. The two
# implementations accumulate the recurrence in different orders, so isolated elements
# can drift slightly past 1e-5 depending on the CPU backend (observed: 1 / 32768
# elements off by 1.17e-5). Real kernel bugs are orders of magnitude larger.
_GDN_PT_PARITY_RTOL = 1e-4
_GDN_PT_PARITY_ATOL = 5e-5


def _assert_allclose_to_scale(actual: Any, desired: Any, rtol: float = 1e-4, atol_scale: float = 1e-5) -> None:
  """Like assert_allclose, with atol relative to max|desired| (gradients here reach O(100s))."""
  desired = np.asarray(desired)
  np.testing.assert_allclose(np.asarray(actual), desired, rtol=rtol, atol=atol_scale * float(np.abs(desired).max()))


class _SingleDeviceMeshTestCase(absltest.TestCase):
  """Opts standalone submodule unit tests into unsharded single-device construction without leaking a 1-device mesh."""

  def setUp(self):
    super().setUp()
    with warnings.catch_warnings():
      warnings.simplefilter("ignore", UserWarning)
      self.enter_context(m3_sharding.allow_unsharded_construction())


# =================================================================================================
# Hyper-connection and normalization layers
# =================================================================================================


@pytest.mark.cpu_only
class Qwen3_8HyperConnectionTest(_SingleDeviceMeshTestCase):
  """Validates Qwen3.8 hyper-connection primitives against PyTorch reference."""

  @unittest.skipUnless(_HAS_QWEN4_EXP, "requires internal transformers qwen4_exp")
  def test_pytorch_rms_norm_parity(self):
    """Verifies grouped and ungrouped zero-centered RMSNorm match PyTorch."""
    assert torch is not None and modeling_qwen4_exp is not None
    rng = np.random.default_rng(42)
    dim, group_size = 64, 4
    x = rng.standard_normal((2, 4, dim)).astype(np.float32)
    weight = rng.standard_normal((dim,)).astype(np.float32) * 0.5

    pt_norm = modeling_qwen4_exp.Qwen4ExpTextRMSNorm(dim, group_size=group_size, eps=1e-6)
    with torch.no_grad():
      pt_norm.weight.copy_(torch.from_numpy(weight))
    pt_out = pt_norm(torch.from_numpy(x)).detach().cpu().numpy()

    jax_norm = modeling_qwen3_8_flash_next.Qwen3_8RMSNorm(dim, group_size=group_size, eps=1e-6, rngs=nnx.Rngs(0))
    jax_norm.scale[...] = jnp.array(weight)
    jax_out = np.array(jax_norm(jnp.array(x)))
    np.testing.assert_allclose(jax_out, pt_out, rtol=1e-6, atol=1e-6)

    dim_ungrouped = 16
    x_ungrouped = rng.standard_normal((2, 3, dim_ungrouped)).astype(np.float32)
    w_ungrouped = rng.standard_normal((dim_ungrouped,)).astype(np.float32) * 0.5
    pt_zero = modeling_qwen4_exp.Qwen4ExpTextRMSNorm(dim_ungrouped, group_size=None, eps=1e-6)
    with torch.no_grad():
      pt_zero.weight.copy_(torch.from_numpy(w_ungrouped))
    pt_zero_out = pt_zero(torch.from_numpy(x_ungrouped)).detach().cpu().numpy()

    jax_zero = modeling_qwen3_8_flash_next.Qwen3_8RMSNorm(dim_ungrouped, eps=1e-6, rngs=nnx.Rngs(0))
    jax_zero.scale[...] = jnp.array(w_ungrouped)
    jax_zero_out = np.array(jax_zero(jnp.array(x_ungrouped)))
    np.testing.assert_allclose(jax_zero_out, pt_zero_out, rtol=1e-6, atol=1e-6)

    with self.assertRaises(ValueError):
      modeling_qwen3_8_flash_next.Qwen3_8RMSNorm(dim=10, group_size=3)

  @unittest.skipUnless(_HAS_QWEN4_EXP, "requires internal transformers qwen4_exp")
  def test_pytorch_rms_norm_gated_parity(self):
    """Verifies gated RMSNorm with sigmoid and silu activations match PyTorch."""
    assert torch is not None and modeling_qwen4_exp is not None
    rng = np.random.default_rng(42)
    dim = 16
    x = rng.standard_normal((2, 3, dim)).astype(np.float32)
    gate = rng.standard_normal((2, 3, dim)).astype(np.float32)
    weight = rng.standard_normal((dim,)).astype(np.float32)

    for act in ("sigmoid", "silu"):
      pt_gated = modeling_qwen4_exp.Qwen4ExpTextRMSNormGated(dim, eps=1e-6, activation=act)
      with torch.no_grad():
        pt_gated.weight.copy_(torch.from_numpy(weight))
      pt_out = pt_gated(torch.from_numpy(x), gate=torch.from_numpy(gate)).detach().cpu().numpy()

      jax_gated = modeling_qwen3_8_flash_next.Qwen3_8RMSNormGated(dim, eps=1e-6, activation=act, rngs=nnx.Rngs(0))
      jax_gated.scale[...] = jnp.array(weight)
      jax_out = np.array(jax_gated(jnp.array(x), gate=jnp.array(gate)))
      np.testing.assert_allclose(jax_out, pt_out, rtol=1e-6, atol=1e-6)

    with self.assertRaises(ValueError):
      modeling_qwen3_8_flash_next.Qwen3_8RMSNormGated(dim=16, activation="unsupported_gate")

    with self.assertRaises(TypeError):
      getattr(jax_gated, "__call__")(jnp.array(x))  # pylint: disable=no-value-for-parameter

  def test_rms_norm_gated_requires_gate(self):
    """Verifies gate argument is required for Qwen3_8RMSNormGated."""
    dim = 16
    x = jnp.ones((2, 3, dim), dtype=jnp.float32)
    norm = modeling_qwen3_8_flash_next.Qwen3_8RMSNormGated(dim, rngs=nnx.Rngs(0))
    with self.assertRaises(TypeError):
      getattr(norm, "__call__")(x)  # pylint: disable=no-value-for-parameter

  @unittest.skipUnless(_HAS_QWEN4_EXP, "requires internal transformers qwen4_exp")
  def test_pytorch_qwen4_exp_weight_copy_parity(self):
    """Verifies GatedResidual matches PyTorch reference with weight copy."""
    assert torch is not None and modeling_qwen4_exp is not None and configuration_qwen4_exp is not None
    hf_cfg = configuration_qwen4_exp.Qwen4ExpTextConfig(
        hidden_size=16,
        hc_count=4,
        hc_lowrank=8,
        rms_norm_eps=1e-6,
        output_gate_type="sigmoid",
    )
    rng = np.random.default_rng(42)
    emb_dim, hc_count, hc_lowrank = 16, 4, 8
    hc_dim = hc_count * emb_dim
    x = rng.standard_normal((2, 3, hc_dim)).astype(np.float32)

    # 1. use_combine=False (final mixer / mix_input)
    pt_mixer = modeling_qwen4_exp.Qwen4ExpTextGatedResidual(hf_cfg, use_combine=False)
    jax_mixer = modeling_qwen3_8_flash_next.Qwen3_8GatedResidual(
        emb_dim=emb_dim,
        hc_count=hc_count,
        hc_lowrank=hc_lowrank,
        use_combine=False,
        dtype=jnp.float32,
        weight_dtype=jnp.float32,
        rngs=nnx.Rngs(0),
    )
    jax_mixer.hc_norm.scale[...] = jnp.array(pt_mixer.hc_norm.weight.detach().cpu().numpy())
    jax_mixer.input_mix_weight_down.kernel[...] = jnp.array(
        pt_mixer.input_mix_weight_down.weight.detach().cpu().numpy().T
    )
    jax_mixer.input_mix_weight_up.kernel[...] = jnp.array(pt_mixer.input_mix_weight_up.weight.detach().cpu().numpy().T)
    self.assertIsNone(jax_mixer.block_inject_weight)

    pt_mixer_out = pt_mixer(torch.from_numpy(x)).detach().cpu().numpy()
    jax_mixer_out = np.array(jax_mixer.mix_input(jnp.array(x)))
    np.testing.assert_allclose(jax_mixer_out, pt_mixer_out, rtol=1e-6, atol=1e-6)

    # 2. use_combine=True (before_block, combine, apply_block)
    pt_gr = modeling_qwen4_exp.Qwen4ExpTextGatedResidual(hf_cfg, use_combine=True)
    jax_gr = modeling_qwen3_8_flash_next.Qwen3_8GatedResidual(
        emb_dim=emb_dim,
        hc_count=hc_count,
        hc_lowrank=hc_lowrank,
        use_combine=True,
        dtype=jnp.float32,
        weight_dtype=jnp.float32,
        rngs=nnx.Rngs(0),
    )
    jax_gr.hc_norm.scale[...] = jnp.array(pt_gr.hc_norm.weight.detach().cpu().numpy())
    jax_gr.input_mix_weight_down.kernel[...] = jnp.array(pt_gr.input_mix_weight_down.weight.detach().cpu().numpy().T)
    jax_gr.input_mix_weight_up.kernel[...] = jnp.array(pt_gr.input_mix_weight_up.weight.detach().cpu().numpy().T)
    assert jax_gr.block_inject_weight is not None
    assert pt_gr.block_inject_weight is not None
    jax_gr.block_inject_weight.kernel[...] = jnp.array(pt_gr.block_inject_weight.weight.detach().cpu().numpy().T)

    pt_mixed, pt_hyper, pt_inject = pt_gr(torch.from_numpy(x))
    jax_mixed, jax_inject = jax_gr.before_block(jnp.array(x))

    np.testing.assert_allclose(np.array(jax_mixed), pt_mixed.detach().cpu().numpy(), rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(np.array(jax_inject), pt_inject.detach().cpu().numpy(), rtol=1e-6, atol=1e-6)

    # Combine parity with HF decoder-layer algebra
    block_out = rng.standard_normal((2, 3, emb_dim)).astype(np.float32)
    pt_inj = torch.from_numpy(block_out).unsqueeze(-2) * pt_inject.unsqueeze(-1)
    pt_combined = (pt_hyper + pt_inj.flatten(-2)).detach().cpu().numpy()

    jax_combined = np.array(jax_gr.combine(jnp.array(x), jnp.array(block_out), jax_inject))
    np.testing.assert_allclose(jax_combined, pt_combined, rtol=1e-6, atol=1e-6)

    jax_applied = np.array(jax_gr.apply_block(jnp.array(x), lambda m: jnp.array(block_out)))
    np.testing.assert_allclose(jax_applied, pt_combined, rtol=1e-6, atol=1e-6)

    with self.assertRaises(ValueError):
      jax_gr.before_block(jnp.array(x[..., :-1]))

  @unittest.skipUnless(_HAS_QWEN4_EXP, "requires internal transformers qwen4_exp")
  def test_l2norm_parity(self):
    """Verifies l2norm matches PyTorch modeling_qwen4_exp.l2norm."""
    assert torch is not None and modeling_qwen4_exp is not None
    rng = np.random.default_rng(42)
    x = rng.standard_normal((2, 8, 16)).astype(np.float32)
    pt_out = modeling_qwen4_exp.l2norm(torch.from_numpy(x)).detach().cpu().numpy()
    jax_out = np.array(modeling_qwen3_8_flash_next.l2norm(jnp.array(x)))
    np.testing.assert_allclose(jax_out, pt_out, rtol=1e-6, atol=1e-6)

  def test_init_hyper_connection_streams(self):
    """Verifies stream replication across hc_count streams."""
    rng = np.random.default_rng(42)
    emb = rng.standard_normal((2, 5, 16)).astype(np.float32)
    streams = modeling_qwen3_8_flash_next.init_hyper_connection_streams(jnp.array(emb), hc_count=4)
    self.assertEqual(streams.shape, (2, 5, 64))
    for c in range(4):
      np.testing.assert_allclose(np.array(streams[..., c * 16 : (c + 1) * 16]), emb, rtol=1e-6)


# =================================================================================================
# Gated DeltaNet layer
# =================================================================================================


@pytest.mark.cpu_only
class Qwen3_8GDNTest(_SingleDeviceMeshTestCase):
  """Tests Qwen3.8 GDN layer and recurrence kernels against PyTorch reference."""

  def test_qwen3_8_gdn_parameter_tree_contract(self):
    """Verifies shapes and dtypes of all GDN parameters."""
    emb_dim, num_k_heads, num_v_heads = 256, 2, 4
    head_k_dim, head_v_dim = 64, 64
    val_dim = num_v_heads * head_v_dim
    conv_dim = (num_k_heads * head_k_dim) * 2 + val_dim
    mod = modeling_qwen3_8_flash_next.Qwen3_8GatedDeltaNet(
        emb_dim=emb_dim,
        num_k_heads=num_k_heads,
        num_v_heads=num_v_heads,
        head_k_dim=head_k_dim,
        head_v_dim=head_v_dim,
        chunk_size=16,
        output_gate_activation="silu",
        dtype=jnp.float32,
        weight_dtype=jnp.float32,
        rngs=nnx.Rngs(42),
    )
    for p, shape in (
        (mod.in_proj_qkv.kernel[...], (emb_dim, conv_dim)),
        (mod.in_proj_z.kernel[...], (emb_dim, val_dim)),
        (mod.in_proj_b.kernel[...], (emb_dim, num_v_heads)),
        (mod.in_proj_a.kernel[...], (emb_dim, num_v_heads)),
        (mod.conv1d.kernel[...], (4, 1, conv_dim)),
        (mod.A_log[...], (num_v_heads,)),
        (mod.dt_bias[...], (num_v_heads,)),
        (mod.norm.scale[...], (head_v_dim,)),
        (mod.out_proj.kernel[...], (val_dim, emb_dim)),
    ):
      self.assertEqual(p.shape, shape)
    for p in (mod.A_log[...], mod.dt_bias[...], mod.norm.scale[...]):
      self.assertEqual(p.dtype, jnp.float32)

  def test_invalid_head_ratio_raises(self):
    """Verifies that num_v_heads not divisible by num_k_heads raises ValueError."""
    with self.assertRaises(ValueError):
      modeling_qwen3_8_flash_next.Qwen3_8GatedDeltaNet(
          emb_dim=64,
          num_k_heads=3,
          num_v_heads=4,
          output_gate_activation="sigmoid",
          rngs=nnx.Rngs(0),
      )

  def test_chunk_vs_recurrent_and_padding(self):
    """Verifies chunked scan matches recurrent forward across seq lens, including padding."""
    rng = np.random.default_rng(42)
    b, h, d_k, d_v = 2, 4, 32, 32
    for s in (64, 70):
      q, k, v = (jnp.array(rng.standard_normal((b, s, h, d), dtype=np.float32)) for d in (d_k, d_k, d_v))
      beta = jnp.array(rng.uniform(0.1, 0.9, size=(b, s, h)).astype(np.float32))
      g = jnp.array(-rng.uniform(0.01, 0.5, size=(b, s, h)).astype(np.float32))
      chunk_out, chunk_state = modeling_qwen3_8_flash_next.jax_chunk_gated_delta_rule(
          q, k, v, g, beta, chunk_size=64, output_final_state=True
      )
      rec_out, rec_state = modeling_qwen3_8_flash_next.jax_recurrent_gated_delta_rule(
          q, k, v, g, beta, output_final_state=True
      )
      self.assertIsNotNone(chunk_state)
      self.assertIsNotNone(rec_state)
      np.testing.assert_allclose(np.array(chunk_out), np.array(rec_out), rtol=1e-5, atol=1e-5)
      np.testing.assert_allclose(np.array(chunk_state), np.array(rec_state), rtol=1e-5, atol=1e-5)

  def _make_gdn_layer(
      self, conv_kernel_size: int = 4, kernel_backend: str = "auto"
  ) -> modeling_qwen3_8_flash_next.Qwen3_8GatedDeltaNet:
    return modeling_qwen3_8_flash_next.Qwen3_8GatedDeltaNet(
        emb_dim=64,
        num_k_heads=2,
        num_v_heads=4,
        head_k_dim=32,
        head_v_dim=32,
        conv_kernel_size=conv_kernel_size,
        chunk_size=64,
        output_gate_activation="sigmoid",
        kernel_backend=kernel_backend,
        dtype=jnp.float32,
        weight_dtype=jnp.float32,
        rngs=nnx.Rngs(0),
    )

  def test_layer_padding_mask_state(self):
    """Verifies right-padding leaks into neither the outputs nor the state, including through conv1d."""
    b, s_unpad, s_pad, emb_dim = 1, 16, 20, 64
    mod = self._make_gdn_layer(conv_kernel_size=4)
    rng = np.random.default_rng(42)
    x = jnp.array(rng.standard_normal((b, s_pad, emb_dim), dtype=np.float32))
    mask = jnp.concatenate([jnp.ones((b, s_unpad)), jnp.zeros((b, s_pad - s_unpad))], axis=-1)

    out_pad, state_pad = mod(x, attention_mask=mask, output_final_state=True)
    out_unpad, state_unpad = mod(x[:, :s_unpad, :], output_final_state=True)
    self.assertIsNotNone(state_pad)
    self.assertIsNotNone(state_unpad)
    np.testing.assert_allclose(np.array(out_pad[:, :s_unpad, :]), np.array(out_unpad), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(np.array(state_pad), np.array(state_unpad), rtol=1e-5, atol=1e-5)

  def test_layer_single_step_decode(self):
    """Verifies a single recurrent decode step matches the full-sequence forward pass."""
    b, s, emb_dim = 1, 16, 64
    # Kernel size 1 keeps this check valid without a conv cache, which pre-training doesn't need.
    mod = self._make_gdn_layer(conv_kernel_size=1)
    rng = np.random.default_rng(42)
    x = jnp.array(rng.standard_normal((b, s + 1, emb_dim), dtype=np.float32))

    _, prefix_state = mod(x[:, :s, :], output_final_state=True)
    decode_out, decode_state = mod(x[:, s : s + 1, :], initial_state=prefix_state, output_final_state=True)
    full_out, full_state = mod(x, output_final_state=True)
    self.assertIsNotNone(decode_state)
    self.assertIsNotNone(full_state)
    np.testing.assert_allclose(np.array(decode_out), np.array(full_out[:, s : s + 1, :]), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(np.array(decode_state), np.array(full_state), rtol=1e-5, atol=1e-5)

  def test_gdn_call_gqa_chunk_and_recurrent_paths(self):
    """Verifies Qwen3_8GatedDeltaNet.__call__ with H_k < H_v across multi-chunk, s=1 chunk, and s=1 recurrent paths."""
    b, s_prefix, emb_dim = 2, 12, 32
    mod = modeling_qwen3_8_flash_next.Qwen3_8GatedDeltaNet(
        emb_dim=emb_dim,
        num_k_heads=2,
        num_v_heads=6,
        head_k_dim=8,
        head_v_dim=8,
        conv_kernel_size=1,
        chunk_size=8,
        output_gate_activation="sigmoid",
        dtype=jnp.float32,
        weight_dtype=jnp.float32,
        rngs=nnx.Rngs(0),
    )
    rng = np.random.default_rng(17)
    x = jnp.array(rng.standard_normal((b, s_prefix + 1, emb_dim), dtype=np.float32))
    w_out = jnp.array(rng.standard_normal((b, s_prefix + 1, emb_dim), dtype=np.float32))
    w_state = jnp.array(rng.standard_normal((b, 6, 8, 8), dtype=np.float32))

    prefix_out, prefix_state = mod(x[:, :s_prefix, :], output_final_state=True)
    decode_out, decode_state = mod(x[:, s_prefix:, :], initial_state=prefix_state, output_final_state=True)
    split_out = jnp.concatenate([prefix_out, decode_out], axis=1)
    full_out, full_state = mod(x, output_final_state=True)
    self.assertIsNotNone(decode_state)
    self.assertIsNotNone(full_state)
    np.testing.assert_allclose(np.array(split_out), np.array(full_out), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(np.array(decode_state), np.array(full_state), rtol=1e-5, atol=1e-5)

    def split_loss(m: modeling_qwen3_8_flash_next.Qwen3_8GatedDeltaNet, inp: jax.Array) -> jax.Array:
      p_out, p_state = m(inp[:, :s_prefix, :], output_final_state=True)
      d_out, d_state = m(inp[:, s_prefix:, :], initial_state=p_state, output_final_state=True)
      assert d_state is not None
      return jnp.sum(jnp.concatenate([p_out, d_out], axis=1) * w_out) + jnp.sum(d_state * w_state)

    def full_loss(m: modeling_qwen3_8_flash_next.Qwen3_8GatedDeltaNet, inp: jax.Array) -> jax.Array:
      f_out, f_state = m(inp, output_final_state=True)
      assert f_state is not None
      return jnp.sum(f_out * w_out) + jnp.sum(f_state * w_state)

    def assert_grads_close(actual: Any, desired: Any) -> None:
      desired_arr = np.asarray(desired)
      np.testing.assert_allclose(
          np.asarray(actual),
          desired_arr,
          rtol=1e-4,
          atol=max(1e-5, 1e-5 * float(np.abs(desired_arr).max())),
      )

    _, (grads_split, dx_split) = nnx.jit(nnx.value_and_grad(split_loss, argnums=(0, 1)))(mod, x)
    _, (grads_full, dx_full) = nnx.jit(nnx.value_and_grad(full_loss, argnums=(0, 1)))(mod, x)
    assert_grads_close(dx_split, dx_full)
    for g_split, g_full in zip(jax.tree.leaves(grads_split), jax.tree.leaves(grads_full), strict=True):
      assert_grads_close(g_split, g_full)

    # s=1 with initial_state=None (chunk path) vs explicit zero initial_state (recurrent path).
    x1 = x[:, :1, :]
    w_out1 = w_out[:, :1, :]
    zero_state = jnp.zeros((b, 6, 8, 8), dtype=jnp.float32)
    out_s1_chunk, state_s1_chunk = mod(x1, initial_state=None, output_final_state=True)
    out_s1_rec, state_s1_rec = mod(x1, initial_state=zero_state, output_final_state=True)
    np.testing.assert_allclose(np.array(out_s1_chunk), np.array(out_s1_rec), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(np.array(state_s1_chunk), np.array(state_s1_rec), rtol=1e-5, atol=1e-5)

    def s1_chunk_loss(m: modeling_qwen3_8_flash_next.Qwen3_8GatedDeltaNet, inp: jax.Array) -> jax.Array:
      out, st = m(inp, initial_state=None, output_final_state=True)
      assert st is not None
      return jnp.sum(out * w_out1) + jnp.sum(st * w_state)

    def s1_rec_loss(m: modeling_qwen3_8_flash_next.Qwen3_8GatedDeltaNet, inp: jax.Array) -> jax.Array:
      out, st = m(inp, initial_state=zero_state, output_final_state=True)
      assert st is not None
      return jnp.sum(out * w_out1) + jnp.sum(st * w_state)

    _, (grads_c1, dx_c1) = nnx.jit(nnx.value_and_grad(s1_chunk_loss, argnums=(0, 1)))(mod, x1)
    _, (grads_r1, dx_r1) = nnx.jit(nnx.value_and_grad(s1_rec_loss, argnums=(0, 1)))(mod, x1)
    assert_grads_close(dx_c1, dx_r1)
    for g_c1, g_r1 in zip(jax.tree.leaves(grads_c1), jax.tree.leaves(grads_r1), strict=True):
      assert_grads_close(g_c1, g_r1)

    with self.assertRaisesRegex(ValueError, r"Expected query heads \(3\) to match key heads \(2\)"):
      modeling_qwen3_8_flash_next.jax_chunk_gated_delta_rule(
          jnp.zeros((1, 4, 3, 8), dtype=jnp.float32),
          jnp.zeros((1, 4, 2, 8), dtype=jnp.float32),
          jnp.zeros((1, 4, 6, 8), dtype=jnp.float32),
          jnp.zeros((1, 4, 6), dtype=jnp.float32),
          jnp.zeros((1, 4, 6), dtype=jnp.float32),
      )
    with self.assertRaisesRegex(ValueError, r"Expected value heads \(5\) divisible by key heads \(2\)"):
      modeling_qwen3_8_flash_next.jax_chunk_gated_delta_rule(
          jnp.zeros((1, 4, 2, 8), dtype=jnp.float32),
          jnp.zeros((1, 4, 2, 8), dtype=jnp.float32),
          jnp.zeros((1, 4, 5, 8), dtype=jnp.float32),
          jnp.zeros((1, 4, 5), dtype=jnp.float32),
          jnp.zeros((1, 4, 5), dtype=jnp.float32),
      )

  def test_gdn_tokamax_backend_selection(self):
    """Verifies GDN kernel_backend routing, un-repeated GQA, and pre-sigmoid beta_logits."""
    m3_kernels = modeling_qwen3_8_flash_next.m3_kernels
    b, s, emb_dim = 2, 128, 64
    rng = np.random.default_rng(77)
    x = jnp.array(rng.standard_normal((b, s, emb_dim), dtype=np.float32))
    mask = jnp.ones((b, s), dtype=jnp.int32).at[0, 96:].set(0).at[1, 112:].set(0)

    mod_jax = self._make_gdn_layer(kernel_backend="jax")
    mod_auto = self._make_gdn_layer(kernel_backend="auto")
    mod_tk = self._make_gdn_layer(kernel_backend="tokamax")
    nnx.update(mod_auto, nnx.state(mod_jax))
    nnx.update(mod_tk, nnx.state(mod_jax))

    out_jax = mod_jax(x, attention_mask=mask)
    out_auto = mod_auto(x, attention_mask=mask)
    assert isinstance(out_jax, jax.Array) and isinstance(out_auto, jax.Array)
    np.testing.assert_allclose(np.array(out_auto), np.array(out_jax), rtol=1e-6, atol=1e-6)

    with self.assertRaisesRegex(ValueError, "TPU gen >= 6"):
      mod_tk(x, attention_mask=mask)

    # Verify caller passes un-repeated H_k (2, not H_v=4), pre-sigmoid beta logits (masked to -1024.0),
    # and effective segment_ids (with attention_mask zeros applied).
    captured: dict[str, jax.Array | None] = {}

    def _capture_gdn(q_i, k_i, v_i, g_i, b_logits_i, **kw):
      captured["q"] = q_i
      captured["k"] = k_i
      captured["v"] = v_i
      captured["g"] = g_i
      captured["b_logits"] = b_logits_i
      captured["segment_ids"] = kw.get("segment_ids")
      return jnp.zeros_like(v_i)

    with mock.patch.object(m3_kernels, "gated_delta_net", side_effect=_capture_gdn):
      mod_auto(x, attention_mask=mask)
    cap_q, cap_k, cap_v, cap_b = captured["q"], captured["k"], captured["v"], captured["b_logits"]
    assert cap_q is not None and cap_k is not None and cap_v is not None and cap_b is not None
    self.assertEqual(cap_q.shape[2], 2)
    self.assertEqual(cap_k.shape[2], 2)
    self.assertEqual(cap_v.shape[2], 4)
    self.assertIsNone(captured["segment_ids"])
    np.testing.assert_allclose(np.array(cap_b[0, 96:]), -1024.0)
    expected_b = mod_auto.in_proj_b((x * mask[:, :, None]).astype(x.dtype))
    np.testing.assert_allclose(np.array(cap_b[0, :96]), np.array(expected_b[0, :96]), rtol=1e-6)

    seg = jnp.ones((b, s), dtype=jnp.int32).at[0, 48:96].set(2).at[0, 96:].set(0).at[1, 64:112].set(2).at[1, 112:].set(0)
    mask_extra = jnp.ones((b, s), dtype=jnp.int32).at[1, 100:].set(0)
    expected_eff_seg = jnp.where(mask_extra != 0, seg, 0)
    with mock.patch.object(m3_kernels, "gated_delta_net", side_effect=_capture_gdn):
      mod_auto(x, attention_mask=mask_extra, segment_ids=seg)
    cap_seg, cap_b2 = captured["segment_ids"], captured["b_logits"]
    assert cap_seg is not None and cap_b2 is not None
    np.testing.assert_array_equal(np.array(cap_seg), np.array(expected_eff_seg))
    np.testing.assert_allclose(np.array(cap_b2[0, 96:]), -1024.0)
    np.testing.assert_allclose(np.array(cap_b2[1, 100:]), -1024.0)

  def test_gdn_tokamax_xla_parity(self):
    """Verifies Tokamax GDN XLA forward + backward parity against pure-JAX chunked GDN (masked & packed)."""
    m3_kernels = modeling_qwen3_8_flash_next.m3_kernels
    if not m3_kernels.tokamax_gdn_available():
      self.skipTest("tokamax.ops.gated_delta_net is not available in this Tokamax build.")

    b, s, h_k, h_v, d = 2, 128, 2, 4, 32
    rng = np.random.default_rng(77)
    q = jnp.array(rng.standard_normal((b, s, h_k, d), dtype=np.float32))
    k = jnp.array(rng.standard_normal((b, s, h_k, d), dtype=np.float32))
    v = jnp.array(rng.standard_normal((b, s, h_v, d), dtype=np.float32) * 0.2)
    g = jnp.array(-rng.uniform(0.02, 0.3, size=(b, s, h_v)).astype(np.float32))
    b_raw = jnp.array(rng.standard_normal((b, s, h_v)).astype(np.float32))
    cotangent = jnp.array(rng.standard_normal((b, s, h_v, d)).astype(np.float32))

    unpacked_mask = jnp.ones((b, s), dtype=jnp.int32).at[0, 96:].set(0).at[1, 112:].set(0)
    packed_seg = (
        jnp.ones((b, s), dtype=jnp.int32).at[0, 48:104].set(2).at[0, 104:].set(0).at[1, 72:112].set(2).at[1, 112:].set(0)
    )
    # Interior zero-masked gaps inside a constant segment ID (e.g. `[1, ..., 0, ..., 1]`, including at CP boundary 63/64)
    # must reset recurrent state identically to `compute_segment_resets`.
    gap_seg = jnp.ones((b, s), dtype=jnp.int32).at[0, 32:40].set(0).at[0, 63].set(0).at[1, 64:68].set(0)
    cases = (
        ("masked_unpacked", unpacked_mask != 0, None),
        ("packed_multidoc_trailing_zero", packed_seg != 0, packed_seg),
        ("packed_interior_mask_gap", gap_seg != 0, gap_seg),
    )

    for case_name, m_bool, seg_arg in cases:
      k_m = jnp.where(m_bool[:, :, None, None], k, 0.0)
      v_m = jnp.where(m_bool[:, :, None, None], v, 0.0)
      g_m = jnp.where(m_bool[:, :, None], g, 0.0)
      b_m = jnp.where(m_bool[:, :, None], b_raw, jnp.asarray(-1024.0, dtype=jnp.float32))
      out_mask = m_bool[:, :, None, None]

      def _ref_loss(q_i, k_i, v_i, g_i, b_i, m_b=m_bool, o_m=out_mask, s_i=seg_arg):
        q_rep = jnp.repeat(q_i, h_v // h_k, axis=2)
        k_rep = jnp.repeat(k_i, h_v // h_k, axis=2)
        beta_i = jnp.where(m_b[:, :, None], jax.nn.sigmoid(b_i.astype(jnp.float32)), jnp.asarray(0.0, dtype=jnp.float32))
        out, _ = modeling_qwen3_8_flash_next.jax_chunk_gated_delta_rule(
            q_rep, k_rep, v_i, g_i, beta_i, chunk_size=64, use_qk_l2norm_in_kernel=True, segment_ids=s_i
        )
        return jnp.sum(jnp.where(o_m, out.astype(jnp.float32) * cotangent, 0.0)), out

      def _tk_loss(q_i, k_i, v_i, g_i, b_i, o_m=out_mask, s_i=seg_arg):
        out = m3_kernels.gated_delta_net(
            q_i,
            k_i,
            v_i,
            g_i,
            b_i,
            chunk_size=64,
            use_qk_l2norm=True,
            segment_ids=s_i,
            backend="tokamax",
            _implementation="xla",
        )
        assert out is not None
        return jnp.sum(jnp.where(o_m, out.astype(jnp.float32) * cotangent, 0.0)), out

      (ref_val, ref_out), ref_grads = jax.jit(jax.value_and_grad(_ref_loss, argnums=(0, 1, 2, 3, 4), has_aux=True))(
          q, k_m, v_m, g_m, b_m
      )
      (tk_val, tk_out), tk_grads = jax.jit(jax.value_and_grad(_tk_loss, argnums=(0, 1, 2, 3, 4), has_aux=True))(
          q, k_m, v_m, g_m, b_m
      )
      np.testing.assert_allclose(np.array(tk_val), np.array(ref_val), rtol=1e-4, atol=1e-4, err_msg=case_name)
      _assert_allclose_to_scale(
          jnp.where(out_mask, tk_out, 0.0), jnp.where(out_mask, ref_out, 0.0), rtol=1e-4, atol_scale=1e-4
      )
      for g_tk, g_ref in zip(tk_grads, ref_grads):
        self.assertTrue(np.all(np.isfinite(np.array(g_tk))), f"{case_name}: non-finite grad")
        _assert_allclose_to_scale(g_tk, g_ref, rtol=1e-3, atol_scale=1e-4)

    # Also verify packed multi-document, trailing-0, and interior-gap `segment_ids` crossing CP shards on >= 4 devices.
    if jax.device_count() >= 4 and m3_kernels._tokamax_gdn_cp_supported():  # pylint: disable=protected-access
      mesh = m3_sharding.create_mesh(ici={"fsdp": 2, "expert": 2}, devices=jax.devices()[:4])
      for cp_case_name, cp_seg in (("packed_cp", packed_seg), ("packed_interior_mask_gap_cp", gap_seg)):
        m_bool = cp_seg != 0
        out_mask = m_bool[:, :, None, None]
        k_m = jnp.where(out_mask, k, 0.0)
        v_m = jnp.where(out_mask, v, 0.0)
        g_m = jnp.where(m_bool[:, :, None], g, 0.0)
        b_m = jnp.where(m_bool[:, :, None], b_raw, jnp.asarray(-1024.0, dtype=jnp.float32))
        with jax.set_mesh(mesh):

          def _ref_cp_loss(q_i, k_i, v_i, g_i, b_i, m_b=m_bool, o_m=out_mask, s_i=cp_seg):
            q_rep = jnp.repeat(q_i, h_v // h_k, axis=2)
            k_rep = jnp.repeat(k_i, h_v // h_k, axis=2)
            beta_i = jnp.where(
                m_b[:, :, None], jax.nn.sigmoid(b_i.astype(jnp.float32)), jnp.asarray(0.0, dtype=jnp.float32)
            )
            out = m3_kernels.context_parallel_chunk_gated_delta_rule(
                q_rep,
                k_rep,
                v_i,
                g_i,
                beta_i,
                batch_axes=("fsdp",),
                length_axes=("expert",),
                chunk_size=64,
                use_qk_l2norm_in_kernel=True,
                segment_ids=s_i,
            )
            return jnp.sum(jnp.where(o_m, out.astype(jnp.float32) * cotangent, 0.0)), out

          def _tk_cp_loss(q_i, k_i, v_i, g_i, b_i, o_m=out_mask, s_i=cp_seg):
            out = m3_kernels.gated_delta_net(
                q_i,
                k_i,
                v_i,
                g_i,
                b_i,
                chunk_size=64,
                use_qk_l2norm=True,
                batch_axes=("fsdp",),
                length_axes=("expert",),
                segment_ids=s_i,
                backend="tokamax",
                mesh=mesh,
                _implementation="xla",
            )
            assert out is not None
            return jnp.sum(jnp.where(o_m, out.astype(jnp.float32) * cotangent, 0.0)), out

          (ref_val, ref_out), ref_grads = jax.jit(
              jax.value_and_grad(_ref_cp_loss, argnums=(0, 1, 2, 3, 4), has_aux=True)
          )(q, k_m, v_m, g_m, b_m)
          (tk_val, tk_out), tk_grads = jax.jit(jax.value_and_grad(_tk_cp_loss, argnums=(0, 1, 2, 3, 4), has_aux=True))(
              q, k_m, v_m, g_m, b_m
          )
          np.testing.assert_allclose(np.array(tk_val), np.array(ref_val), rtol=1e-4, atol=1e-4, err_msg=cp_case_name)
          _assert_allclose_to_scale(
              jnp.where(out_mask, tk_out, 0.0), jnp.where(out_mask, ref_out, 0.0), rtol=1e-4, atol_scale=1e-4
          )
          for g_tk, g_ref in zip(tk_grads, ref_grads):
            self.assertTrue(np.all(np.isfinite(np.array(g_tk))), f"{cp_case_name}: non-finite grad")
            _assert_allclose_to_scale(g_tk, g_ref, rtol=1e-3, atol_scale=1e-4)

  @unittest.skipUnless(_HAS_QWEN4_EXP, "requires internal transformers qwen4_exp")
  def test_chunk_gated_delta_rule_pytorch_parity(self):
    """Verifies JAX chunked gated delta rule matches PyTorch reference kernel."""
    if torch is None or modeling_qwen4_exp is None:
      self.fail("torch and modeling_qwen4_exp must not be None")
    rng = np.random.default_rng(42)
    b, s, h, d_k, d_v = 2, 128, 4, 32, 32
    q, k, v = (rng.standard_normal((b, s, h, d), dtype=np.float32) for d in (d_k, d_k, d_v))
    beta = rng.uniform(0.1, 0.9, size=(b, s, h)).astype(np.float32)
    g = -rng.uniform(0.01, 0.5, size=(b, s, h)).astype(np.float32)

    t_inputs = tuple(torch.from_numpy(x) for x in (q, k, v, g, beta))
    pt_out, pt_state = modeling_qwen4_exp.torch_chunk_gated_delta_rule(
        *t_inputs, chunk_size=64, output_final_state=True, use_qk_l2norm_in_kernel=True
    )
    j_inputs = tuple(jnp.array(x) for x in (q, k, v, g, beta))
    jax_out, jax_state = modeling_qwen3_8_flash_next.jax_chunk_gated_delta_rule(
        *j_inputs, chunk_size=64, output_final_state=True
    )
    self.assertIsNotNone(jax_state)
    self.assertIsNotNone(pt_state)
    if jax_state is None or pt_state is None:
      self.fail("jax_state and pt_state must not be None")
    self.assertEqual(jax_state.dtype, jnp.float32)
    np.testing.assert_allclose(
        np.array(jax_out), pt_out.detach().cpu().numpy(), rtol=_GDN_PT_PARITY_RTOL, atol=_GDN_PT_PARITY_ATOL
    )
    np.testing.assert_allclose(
        np.array(jax_state), pt_state.detach().cpu().numpy(), rtol=_GDN_PT_PARITY_RTOL, atol=_GDN_PT_PARITY_ATOL
    )

  @unittest.skipUnless(_HAS_QWEN4_EXP, "requires internal transformers qwen4_exp")
  def test_qwen3_8_gdn_layer_pytorch_weight_copy_parity(self):
    """Verifies full Qwen3_8GatedDeltaNet matches PyTorch module under weight copy."""
    if torch is None or modeling_qwen4_exp is None or configuration_qwen4_exp is None:
      self.fail("torch, modeling_qwen4_exp, and configuration_qwen4_exp must not be None")
    emb_dim, num_k_heads, num_v_heads, head_k_dim, head_v_dim, seq_len = 64, 2, 4, 32, 32, 512
    hf_cfg = configuration_qwen4_exp.Qwen4ExpTextConfig(
        hidden_size=emb_dim,
        linear_num_key_heads=num_k_heads,
        linear_num_value_heads=num_v_heads,
        linear_key_head_dim=head_k_dim,
        linear_value_head_dim=head_v_dim,
        linear_conv_kernel_dim=4,
        output_gate_type="sigmoid",
    )
    pt_gdn = modeling_qwen4_exp.Qwen4ExpTextGatedDeltaNet(hf_cfg, layer_idx=0)
    jax_gdn = modeling_qwen3_8_flash_next.Qwen3_8GatedDeltaNet(
        emb_dim=emb_dim,
        num_k_heads=num_k_heads,
        num_v_heads=num_v_heads,
        head_k_dim=head_k_dim,
        head_v_dim=head_v_dim,
        conv_kernel_size=4,
        chunk_size=64,
        output_gate_activation="sigmoid",
        dtype=jnp.float32,
        weight_dtype=jnp.float32,
        rngs=nnx.Rngs(0),
    )
    for j_p, p_p in (
        (jax_gdn.in_proj_qkv.kernel, pt_gdn.in_proj_qkv.weight.T),
        (jax_gdn.in_proj_z.kernel, pt_gdn.in_proj_z.weight.T),
        (jax_gdn.in_proj_b.kernel, pt_gdn.in_proj_b.weight.T),
        (jax_gdn.in_proj_a.kernel, pt_gdn.in_proj_a.weight.T),
        (jax_gdn.out_proj.kernel, pt_gdn.out_proj.weight.T),
        (jax_gdn.A_log, pt_gdn.A_log),
        (jax_gdn.dt_bias, pt_gdn.dt_bias),
        (jax_gdn.norm.scale, pt_gdn.norm.weight),
    ):
      j_p[...] = jnp.array(p_p.detach().cpu().numpy())
    jax_gdn.conv1d.kernel[...] = jnp.array(pt_gdn.conv1d.weight.detach().cpu().permute(2, 1, 0).numpy())

    rng = np.random.default_rng(123)
    x = rng.standard_normal((2, seq_len, emb_dim)).astype(np.float32)
    pt_out = pt_gdn(torch.from_numpy(x)).detach().cpu().numpy()
    jax_out = np.array(jax_gdn(jnp.array(x)))
    np.testing.assert_allclose(jax_out, pt_out, rtol=_GDN_PT_PARITY_RTOL, atol=_GDN_PT_PARITY_ATOL)

  def test_block_doubling_unit_lower_inverse_parity_and_validation(self):
    """Verifies the block-doubling unit-lower inverse matches solve_triangular / fp64 in kernel and layer."""
    rng = np.random.default_rng(7)
    for c_size in (16, 64):
      raw = rng.standard_normal((2, 3, c_size, c_size), dtype=np.float32) * 0.1
      s_mat = jnp.tril(jnp.array(raw), k=-1)
      rhs = jnp.array(rng.standard_normal((2, 3, c_size, 24), dtype=np.float32))
      expected = jax.scipy.linalg.solve_triangular(
          jnp.eye(c_size, dtype=jnp.float32) + s_mat, rhs, lower=True, unit_diagonal=True
      )
      actual = jnp.matmul(
          modeling_qwen3_8_flash_next._block_doubling_unit_lower_inverse(s_mat, c_size),  # pylint: disable=protected-access
          rhs,
          precision=jax.lax.Precision.HIGHEST,
      )
      np.testing.assert_allclose(np.array(actual), np.array(expected), rtol=1e-5, atol=1e-5)

    # Correlated keys + weak decay: entries of (I+S) stay <= 1 but the Neumann powers N^(2^j) blow up to 1e7+, so a
    # product-form inverse cancels catastrophically in float32. Block doubling must stay accurate vs an fp64 solve.
    d_k = 32
    for c_size in (16, 48, 64):
      rhs64 = rng.standard_normal((c_size, 24))
      for case_name, key_cos, beta_val, g_val in (
          ("identical_keys_weak_decay", 1.0, 0.9, -0.05),
          ("correlated_keys_weak_decay", 0.5, 0.9, -0.05),
          ("identical_keys_no_decay", 1.0, 1.0, 0.0),
      ):
        with self.subTest(case_name=case_name, chunk_size=c_size):
          base = rng.standard_normal((1, d_k))
          keys = np.sqrt(key_cos) * base + np.sqrt(1.0 - key_cos) * rng.standard_normal((c_size, d_k))
          keys = keys / np.linalg.norm(keys, axis=-1, keepdims=True)
          g_cumsum = np.cumsum(np.full((c_size,), g_val))
          decay = np.tril(np.exp(np.tril(g_cumsum[:, None] - g_cumsum[None, :])), k=-1)
          s64 = np.tril((beta_val * keys) @ keys.T * decay, k=-1)
          s32 = jnp.array(s64, dtype=jnp.float32)
          expected = np.linalg.solve(np.eye(c_size) + s64, rhs64)
          actual = jnp.matmul(
              modeling_qwen3_8_flash_next._block_doubling_unit_lower_inverse(s32, c_size),  # pylint: disable=protected-access
              jnp.array(rhs64, dtype=jnp.float32),
              precision=jax.lax.Precision.HIGHEST,
          )
          np.testing.assert_allclose(np.array(actual), expected, rtol=1e-5, atol=1e-5)

    with self.assertRaises(ValueError):
      q0 = jnp.zeros((1, 16, 2, 16), dtype=jnp.float32)
      b0 = jnp.zeros((1, 16, 2), dtype=jnp.float32)
      modeling_qwen3_8_flash_next.jax_chunk_gated_delta_rule(q0, q0, q0, b0, b0, chunk_inverse="invalid")
    with self.assertRaises(ValueError):
      modeling_qwen3_8_flash_next.Qwen3_8GatedDeltaNet(
          output_gate_activation="silu", chunk_inverse="invalid", rngs=nnx.Rngs(0)
      )

    emb_dim = 64
    kw = {
        "emb_dim": emb_dim,
        "num_k_heads": 2,
        "num_v_heads": 4,
        "head_k_dim": 32,
        "head_v_dim": 32,
        "chunk_size": 16,
        "output_gate_activation": "silu",
        "dtype": jnp.float32,
        "weight_dtype": jnp.float32,
    }
    mod_solve = modeling_qwen3_8_flash_next.Qwen3_8GatedDeltaNet(**kw, chunk_inverse="solve", rngs=nnx.Rngs(5))
    mod_block_doubling = modeling_qwen3_8_flash_next.Qwen3_8GatedDeltaNet(
        **kw, chunk_inverse="block_doubling", rngs=nnx.Rngs(5)
    )
    nnx.update(mod_block_doubling, nnx.state(mod_solve))

    x = jnp.array(rng.standard_normal((2, 70, emb_dim), dtype=np.float32))
    out_s, st_s = mod_solve(x, output_final_state=True)
    out_n, st_n = mod_block_doubling(x, output_final_state=True)
    np.testing.assert_allclose(np.array(out_n), np.array(out_s), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(np.array(st_n), np.array(st_s), rtol=1e-5, atol=1e-5)

    def loss_fn(mod: modeling_qwen3_8_flash_next.Qwen3_8GatedDeltaNet, inp: jax.Array) -> jax.Array:
      out = mod(inp)
      assert isinstance(out, jax.Array)
      return jnp.sum(out * jnp.arange(1, emb_dim + 1, dtype=jnp.float32))

    _, (grads_s, dx_s) = nnx.value_and_grad(loss_fn, argnums=(0, 1))(mod_solve, x)
    _, (grads_n, dx_n) = nnx.value_and_grad(loss_fn, argnums=(0, 1))(mod_block_doubling, x)
    _assert_allclose_to_scale(dx_n, dx_s)
    _assert_allclose_to_scale(grads_n.in_proj_qkv.kernel[...], grads_s.in_proj_qkv.kernel[...])

  def test_bf16_gdn_kernels_avoid_l2norm_bf16_roundtrip(self):
    """Verifies bfloat16 GDN chunked and recurrent kernels keep Q/K L2 normalization in float32."""
    rng = np.random.default_rng(42)
    b, s, h, d_k, d_v = 1, 64, 2, 32, 32
    q_bf16 = jnp.array(rng.standard_normal((b, s, h, d_k)), dtype=jnp.bfloat16)
    k_bf16 = jnp.array(rng.standard_normal((b, s, h, d_k)), dtype=jnp.bfloat16)
    v_bf16 = jnp.array(rng.standard_normal((b, s, h, d_v)), dtype=jnp.bfloat16)
    beta = jnp.array(rng.uniform(0.1, 0.9, size=(b, s, h)), dtype=jnp.float32)
    g = jnp.array(-rng.uniform(0.01, 0.3, size=(b, s, h)), dtype=jnp.float32)

    _, chunk_state_bf16 = modeling_qwen3_8_flash_next.jax_chunk_gated_delta_rule(
        q_bf16, k_bf16, v_bf16, g, beta, chunk_size=32, output_final_state=True, use_qk_l2norm_in_kernel=True
    )
    _, chunk_state_f32 = modeling_qwen3_8_flash_next.jax_chunk_gated_delta_rule(
        q_bf16.astype(jnp.float32),
        k_bf16.astype(jnp.float32),
        v_bf16.astype(jnp.float32),
        g,
        beta,
        chunk_size=32,
        output_final_state=True,
        use_qk_l2norm_in_kernel=True,
    )
    _, rec_state_bf16 = modeling_qwen3_8_flash_next.jax_recurrent_gated_delta_rule(
        q_bf16, k_bf16, v_bf16, g, beta, output_final_state=True, use_qk_l2norm_in_kernel=True
    )
    _, rec_state_f32 = modeling_qwen3_8_flash_next.jax_recurrent_gated_delta_rule(
        q_bf16.astype(jnp.float32),
        k_bf16.astype(jnp.float32),
        v_bf16.astype(jnp.float32),
        g,
        beta,
        output_final_state=True,
        use_qk_l2norm_in_kernel=True,
    )
    assert chunk_state_bf16 is not None and chunk_state_f32 is not None
    assert rec_state_bf16 is not None and rec_state_f32 is not None
    np.testing.assert_allclose(np.asarray(chunk_state_bf16), np.asarray(chunk_state_f32), rtol=0.0, atol=1e-6)
    np.testing.assert_allclose(np.asarray(rec_state_bf16), np.asarray(rec_state_f32), rtol=0.0, atol=1e-6)


# =================================================================================================
# Gated DeltaNet recurrence numerics
# =================================================================================================


@pytest.mark.cpu_only
class Qwen3_8GDNNumericsTest(_SingleDeviceMeshTestCase):
  """Validates numerical stability and PyTorch parity at long sequences."""

  @unittest.skipUnless(_HAS_QWEN4_EXP, "requires internal transformers qwen4_exp")
  def test_chunked_scan_numerics_long_seq(self):
    """Verifies JAX vs PyTorch chunked scan parity at seq_len=8192."""
    if torch is None or modeling_qwen4_exp is None:
      self.fail("torch and modeling_qwen4_exp must not be None")
    rng = np.random.default_rng(2026)
    b, seq_len, h, d_k, d_v = 1, 8192, 2, 32, 32
    q, k, v = (rng.standard_normal((b, seq_len, h, d), dtype=np.float32) * 0.1 for d in (d_k, d_k, d_v))
    beta = rng.uniform(0.1, 0.9, size=(b, seq_len, h)).astype(np.float32)
    g = -rng.uniform(0.01, 0.2, size=(b, seq_len, h)).astype(np.float32)

    t_inputs = tuple(torch.from_numpy(x) for x in (q, k, v, g, beta))
    pt_out, pt_state = modeling_qwen4_exp.torch_chunk_gated_delta_rule(
        *t_inputs, chunk_size=64, output_final_state=True, use_qk_l2norm_in_kernel=True
    )
    j_inputs = tuple(jnp.array(x) for x in (q, k, v, g, beta))
    jax_out, jax_state = modeling_qwen3_8_flash_next.jax_chunk_gated_delta_rule(
        *j_inputs, chunk_size=64, output_final_state=True
    )
    self.assertIsNotNone(jax_state)
    self.assertIsNotNone(pt_state)
    if jax_state is None or pt_state is None:
      self.fail("jax_state and pt_state must not be None")
    np.testing.assert_allclose(
        np.array(jax_out), pt_out.detach().cpu().numpy(), rtol=_GDN_PT_PARITY_RTOL, atol=_GDN_PT_PARITY_ATOL
    )
    np.testing.assert_allclose(
        np.array(jax_state), pt_state.detach().cpu().numpy(), rtol=_GDN_PT_PARITY_RTOL, atol=_GDN_PT_PARITY_ATOL
    )

  def test_chunk_gated_delta_rule_backward_grad_finite_large_decay(self):
    """Checks backward grad through chunked scan is finite under large decay."""
    rng = np.random.default_rng(2026)
    b, s, h, d_k, d_v = 1, 128, 2, 32, 32
    q, k, v = (jnp.array(rng.standard_normal((b, s, h, d), dtype=np.float32) * 0.1) for d in (d_k, d_k, d_v))
    beta = jnp.array(rng.uniform(0.1, 0.9, size=(b, s, h)).astype(np.float32))
    g = jnp.full((b, s, h), -5.0, dtype=jnp.float32)

    def loss_fn(q_in: jax.Array, k_in: jax.Array, v_in: jax.Array, g_in: jax.Array, beta_in: jax.Array) -> jax.Array:
      out, _ = modeling_qwen3_8_flash_next.jax_chunk_gated_delta_rule(q_in, k_in, v_in, g_in, beta_in, chunk_size=64)
      return jnp.sum(out)

    grads = jax.grad(loss_fn, argnums=(0, 1, 2, 3, 4))(q, k, v, g, beta)
    for grad in grads:
      self.assertTrue(np.all(np.isfinite(np.array(grad))))

  def test_block_doubling_chunked_scan_numerics_long_seq_and_grad(self):
    """Checks the block-doubling chunk inverse matches solve_triangular at seq_len=8192 and under large decay."""
    rng = np.random.default_rng(2027)
    b, seq_len, h, d_k, d_v = 1, 8192, 2, 32, 32
    q, k, v = (jnp.array(rng.standard_normal((b, seq_len, h, d), dtype=np.float32) * 0.1) for d in (d_k, d_k, d_v))
    beta = jnp.array(rng.uniform(0.1, 0.9, size=(b, seq_len, h)).astype(np.float32))
    g = jnp.array(-rng.uniform(0.01, 0.2, size=(b, seq_len, h)).astype(np.float32))

    def jit_forward(inv_mode: str):
      return jax.jit(
          functools.partial(
              modeling_qwen3_8_flash_next.jax_chunk_gated_delta_rule,
              chunk_size=64,
              output_final_state=True,
              chunk_inverse=inv_mode,
          )
      )

    solve_out, solve_state = jit_forward("solve")(q, k, v, g, beta)
    block_doubling_out, block_doubling_state = jit_forward("block_doubling")(q, k, v, g, beta)
    np.testing.assert_allclose(np.array(block_doubling_out), np.array(solve_out), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(np.array(block_doubling_state), np.array(solve_state), rtol=1e-5, atol=1e-5)

    s_short = 128
    q_s, k_s, v_s = (x[:, :s_short] for x in (q, k, v))
    beta_s = beta[:, :s_short]
    g_s = jnp.full((b, s_short, h), -5.0, dtype=jnp.float32)

    def make_loss(inv_mode: str):
      def _loss(q_in: jax.Array, k_in: jax.Array, v_in: jax.Array, g_in: jax.Array, b_in: jax.Array) -> jax.Array:
        out, _ = modeling_qwen3_8_flash_next.jax_chunk_gated_delta_rule(
            q_in, k_in, v_in, g_in, b_in, chunk_size=64, chunk_inverse=inv_mode
        )
        return jnp.sum(out)

      return _loss

    grads_solve = jax.jit(jax.grad(make_loss("solve"), argnums=(0, 1, 2, 3, 4)))(q_s, k_s, v_s, g_s, beta_s)
    grads_block_doubling = jax.jit(jax.grad(make_loss("block_doubling"), argnums=(0, 1, 2, 3, 4)))(
        q_s, k_s, v_s, g_s, beta_s
    )
    for g_solve, g_block_doubling in zip(grads_solve, grads_block_doubling):
      self.assertTrue(np.all(np.isfinite(np.array(g_block_doubling))))
      np.testing.assert_allclose(np.array(g_block_doubling), np.array(g_solve), rtol=1e-5, atol=1e-5)

  def test_block_doubling_inverse_analytical_vjp_matches_solve_triangular(self):
    """Checks the 2-matmul VJP of the block-doubling inverse against solve_triangular, and its bfloat16 cotangent."""
    rng = np.random.default_rng(2028)
    for c_size in (1, 12, 64):
      keys = rng.standard_normal((2, 3, c_size, 16)).astype(np.float32)
      keys = 0.7 * rng.standard_normal((2, 3, 1, 16)).astype(np.float32) + 0.3 * keys
      keys = jnp.array(keys / np.linalg.norm(keys, axis=-1, keepdims=True))
      s_mat = jnp.tril(jnp.matmul(0.5 * keys, jnp.swapaxes(keys, -1, -2), precision=jax.lax.Precision.HIGHEST), k=-1)
      cotangent = jnp.array(rng.standard_normal(s_mat.shape).astype(np.float32))
      eye = jnp.broadcast_to(jnp.eye(c_size, dtype=jnp.float32), s_mat.shape)

      def solve(s: jax.Array, eye: jax.Array = eye) -> jax.Array:
        return jax.scipy.linalg.solve_triangular(eye + s.astype(jnp.float32), eye, lower=True, unit_diagonal=True)

      def block_doubling(s: jax.Array, c_size: int = c_size) -> jax.Array:
        return modeling_qwen3_8_flash_next._block_doubling_unit_lower_inverse(s, c_size)  # pylint: disable=protected-access

      def value_and_grad(fn: Any, s: jax.Array, cotangent: jax.Array = cotangent) -> tuple[jax.Array, jax.Array]:
        return jax.jit(jax.value_and_grad(lambda x: jnp.sum(fn(x) * cotangent)))(s)

      val, grad = value_and_grad(block_doubling, s_mat)
      ref_val, ref_grad = value_and_grad(solve, s_mat)
      np.testing.assert_allclose(np.array(val), np.array(ref_val), rtol=1e-5, atol=1e-5)
      np.testing.assert_allclose(np.array(grad), np.array(ref_grad), rtol=1e-5, atol=1e-5)

      s_bf16 = s_mat.astype(jnp.bfloat16)
      _, grad_bf16 = value_and_grad(block_doubling, s_bf16)
      _, ref_grad_bf16 = value_and_grad(solve, s_bf16)
      self.assertEqual(grad_bf16.dtype, jnp.bfloat16)
      np.testing.assert_allclose(
          np.array(grad_bf16, np.float32), np.array(ref_grad_bf16, np.float32), rtol=2e-2, atol=2e-2
      )

  def test_chunk_gated_delta_rule_gqa_matches_repeated_key_heads(self):
    """Checks H_k < H_v query/key heads match explicitly repeated heads in the chunk rule and its gradients."""
    rng = np.random.default_rng(2029)
    b, s, h_k, rep, d_k, d_v, chunk = 2, 40, 2, 2, 16, 16, 16
    h_v = h_k * rep
    q, k = (jnp.array(rng.standard_normal((b, s, h_k, d_k), dtype=np.float32) * 0.1) for _ in range(2))
    v = jnp.array(rng.standard_normal((b, s, h_v, d_v), dtype=np.float32) * 0.1)
    beta = jnp.array(rng.uniform(0.1, 0.9, size=(b, s, h_v)).astype(np.float32))
    g = jnp.array(-rng.uniform(0.01, 0.2, size=(b, s, h_v)).astype(np.float32))
    state = jnp.array(rng.standard_normal((b, h_v, d_k, d_v), dtype=np.float32) * 0.1)
    cotangent = jnp.array(rng.standard_normal((b, s, h_v, d_v), dtype=np.float32))

    for chunk_inverse in ("block_doubling", "solve"):
      with self.subTest(chunk_inverse=chunk_inverse):

        def loss_fn(
            q_in: jax.Array,
            k_in: jax.Array,
            v_in: jax.Array,
            g_in: jax.Array,
            b_in: jax.Array,
            chunk_inverse: str = chunk_inverse,
        ) -> tuple[jax.Array, tuple[jax.Array, jax.Array | None]]:
          out, final_state = modeling_qwen3_8_flash_next.jax_chunk_gated_delta_rule(
              q_in,
              k_in,
              v_in,
              g_in,
              b_in,
              chunk_size=chunk,
              initial_state=state,
              output_final_state=True,
              chunk_inverse=chunk_inverse,
          )
          assert final_state is not None
          return jnp.sum(out * cotangent) + jnp.sum(final_state), (out, final_state)

        def repeated_loss_fn(
            q_in: jax.Array, k_in: jax.Array, v_in: jax.Array, g_in: jax.Array, b_in: jax.Array, loss_fn: Any = loss_fn
        ) -> tuple[jax.Array, tuple[jax.Array, jax.Array | None]]:
          return loss_fn(jnp.repeat(q_in, rep, axis=2), jnp.repeat(k_in, rep, axis=2), v_in, g_in, b_in)

        grad_fn = jax.jit(jax.value_and_grad(loss_fn, argnums=(0, 1, 2, 3, 4), has_aux=True))
        ref_grad_fn = jax.jit(jax.value_and_grad(repeated_loss_fn, argnums=(0, 1, 2, 3, 4), has_aux=True))
        (_, (out, final_state)), grads = grad_fn(q, k, v, g, beta)
        (_, (ref_out, ref_final_state)), ref_grads = ref_grad_fn(q, k, v, g, beta)
        np.testing.assert_allclose(np.array(out), np.array(ref_out), rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(np.array(final_state), np.array(ref_final_state), rtol=1e-5, atol=1e-5)
        for grad, ref_grad in zip(grads, ref_grads):
          np.testing.assert_allclose(np.array(grad), np.array(ref_grad), rtol=1e-5, atol=1e-5)

  def test_block_doubling_chunk_inverse_correlated_keys_weak_decay(self):
    """Checks the MXU chunk inverse matches solve_triangular for correlated keys with weak decay.

    Identical or strongly correlated l2-normed keys with beta ~0.9 and g ~-0.05 keep (I+S)^-1 at O(1) while the
    Neumann powers N^(2^j) grow past 1e7, which breaks a product-form inverse in float32; the block-doubling inverse
    must stay at solve parity in outputs, final state and gradients.
    """
    rng = np.random.default_rng(2028)
    b, s, h, d_k, d_v = 1, 256, 2, 32, 32
    base_key = rng.standard_normal((1, 1, h, d_k)).astype(np.float32)
    q = jnp.array(rng.standard_normal((b, s, h, d_k), dtype=np.float32))
    v = jnp.array(rng.standard_normal((b, s, h, d_v), dtype=np.float32) * 0.1)
    beta = jnp.full((b, s, h), 0.9, dtype=jnp.float32)
    g = jnp.full((b, s, h), -0.05, dtype=jnp.float32)

    def make_loss(inv_mode: str):
      def _loss(q_in: jax.Array, k_in: jax.Array, v_in: jax.Array, g_in: jax.Array, b_in: jax.Array) -> jax.Array:
        out, _ = modeling_qwen3_8_flash_next.jax_chunk_gated_delta_rule(
            q_in, k_in, v_in, g_in, b_in, chunk_size=64, chunk_inverse=inv_mode
        )
        return jnp.sum(out)

      return _loss

    # Jitted once per inverse mode and reused across both key cases (same shapes); eager dispatch would compile
    # every primitive of the chunked recurrence separately.
    inv_modes = ("solve", "block_doubling")
    fwd = {
        inv_mode: jax.jit(
            functools.partial(
                modeling_qwen3_8_flash_next.jax_chunk_gated_delta_rule,
                chunk_size=64,
                output_final_state=True,
                chunk_inverse=inv_mode,
            )
        )
        for inv_mode in inv_modes
    }
    grad_fn = {inv_mode: jax.jit(jax.grad(make_loss(inv_mode), argnums=(0, 1, 2, 3, 4))) for inv_mode in inv_modes}

    for case_name, key_noise in (("identical_keys", 0.0), ("correlated_keys", 0.3)):
      with self.subTest(case_name=case_name):
        k = jnp.array(base_key + key_noise * rng.standard_normal((b, s, h, d_k)).astype(np.float32))
        results = {inv_mode: fwd[inv_mode](q, k, v, g, beta) for inv_mode in inv_modes}
        for got, want in zip(results["block_doubling"], results["solve"]):
          self.assertTrue(np.all(np.isfinite(np.array(got))))
          np.testing.assert_allclose(np.array(got), np.array(want), rtol=1e-4, atol=1e-4)
        grads_solve = grad_fn["solve"](q, k, v, g, beta)
        grads_block_doubling = grad_fn["block_doubling"](q, k, v, g, beta)
        for g_solve, g_block_doubling in zip(grads_solve, grads_block_doubling):
          self.assertTrue(np.all(np.isfinite(np.array(g_block_doubling))))
          # Two different fp32 inverse algorithms through a 256-step recurrence differ by accumulation-order noise
          # (~1e-7 absolute); the product-form inverse this guards against is off by O(1) here.
          _assert_allclose_to_scale(g_block_doubling, g_solve, atol_scale=1e-4)

  @staticmethod
  def _seg_cat(bs: int, *runs: tuple[int, int]) -> jax.Array:
    return jnp.concatenate([jnp.full((bs, n), v, dtype=jnp.int32) for v, n in runs], axis=1)

  def test_chunk_packed_segment_reset_forward_and_grad(self):
    """Verifies chunked `segment_ids` resets match concatenated unpacked runs in forward, state, and grads."""
    rng = np.random.default_rng(2029)
    b, h, d_k, d_v, chunk_size = 2, 4, 16, 24, 16
    lens = [16, 9, 11]
    q_p, k_p = (jnp.array(rng.standard_normal((b, sum(lens), h, d_k), dtype=np.float32)) for _ in range(2))
    v_p = jnp.array(rng.standard_normal((b, sum(lens), h, d_v), dtype=np.float32))
    g_p = jnp.array(-rng.uniform(0.02, 0.4, size=(b, sum(lens), h)).astype(np.float32))
    b_p = jnp.array(rng.uniform(0.1, 0.9, size=(b, sum(lens), h)).astype(np.float32))
    seg_p = self._seg_cat(b, *((idx + 1, l) for idx, l in enumerate(lens)))
    cot = jnp.array(rng.standard_normal(v_p.shape, dtype=np.float32))
    rule = modeling_qwen3_8_flash_next.jax_chunk_gated_delta_rule
    splits = [int(x) for x in np.cumsum(lens[:-1])]

    def _loss_packed(*a):
      o, st = rule(*a, chunk_size=chunk_size, output_final_state=True, segment_ids=seg_p)
      return jnp.sum(o * cot), (o, st)

    def _loss_unpacked(*a):
      res = [
          rule(*ds, chunk_size=chunk_size, output_final_state=True)
          for ds in zip(*(jnp.split(x, splits, axis=1) for x in a))
      ]
      o = jnp.concatenate([r[0] for r in res], axis=1)
      return jnp.sum(o * cot), (o, res[-1][1])

    vg_packed = jax.jit(jax.value_and_grad(_loss_packed, argnums=(0, 1, 2, 3, 4), has_aux=True))
    (_, (out_want, last_state_want)), g_want_all = jax.jit(
        jax.value_and_grad(_loss_unpacked, argnums=(0, 1, 2, 3, 4), has_aux=True)
    )(q_p, k_p, v_p, g_p, b_p)
    (_, (out_bd, st_bd)), g_got_bd = vg_packed(q_p, k_p, v_p, g_p, b_p)
    np.testing.assert_allclose(np.array(out_bd), np.array(out_want), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(np.array(st_bd), np.array(last_state_want), rtol=1e-5, atol=1e-5)
    for g_got, g_want in zip(g_got_bd, g_want_all):
      np.testing.assert_allclose(np.array(g_got), np.array(g_want), rtol=1e-5, atol=1e-5)

    out_solve, st_solve = jax.jit(
        lambda *a: rule(*a, chunk_size=chunk_size, output_final_state=True, chunk_inverse="solve", segment_ids=seg_p)
    )(q_p, k_p, v_p, g_p, b_p)
    np.testing.assert_allclose(np.array(out_solve), np.array(out_want), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(np.array(st_solve), np.array(last_state_want), rtol=1e-5, atol=1e-5)

    out_leaked, _ = jax.jit(lambda *a: rule(*a, chunk_size=chunk_size, segment_ids=None))(q_p, k_p, v_p, g_p, b_p)
    self.assertGreater(float(jnp.max(jnp.abs(out_leaked[:, lens[0] :] - out_want[:, lens[0] :]))), 1e-2)
    for grad in vg_packed(q_p, k_p, v_p, jnp.full_like(g_p, -5.0), b_p)[1]:
      self.assertTrue(np.all(np.isfinite(np.array(grad))))

  def test_chunk_packed_padding_and_mixed_decay_numerics(self):
    """Verifies leading/interior padding with initial_state and steep/weak decay f32 cumsum stability."""
    rng = np.random.default_rng(2030)
    b, h, d_k, d_v, chunk_size = 2, 4, 16, 24, 16
    rule = modeling_qwen3_8_flash_next.jax_chunk_gated_delta_rule
    q_lp, k_lp = (
        jnp.pad(jnp.array(rng.standard_normal((b, 24, h, d_k), dtype=np.float32)), ((0, 0), (3, 0), (0, 0), (0, 0)))
        for _ in range(2)
    )
    v_lp = jnp.pad(jnp.array(rng.standard_normal((b, 24, h, d_v), dtype=np.float32)), ((0, 0), (3, 0), (0, 0), (0, 0)))
    g_lp = jnp.pad(jnp.array(-rng.uniform(0.02, 0.4, size=(b, 24, h)).astype(np.float32)), ((0, 0), (3, 0), (0, 0)))
    b_lp = jnp.pad(jnp.array(rng.uniform(0.1, 0.9, size=(b, 24, h)).astype(np.float32)), ((0, 0), (3, 0), (0, 0)))
    init_st = jnp.array(rng.standard_normal((b, h, d_k, d_v), dtype=np.float32))
    seg_lp = self._seg_cat(b, (0, 3), (1, 9), (0, 2), (2, 13))
    cot_lp = jnp.array(rng.standard_normal(v_lp.shape, dtype=np.float32))

    def _run_lp_packed(inp):
      o, st = rule(*inp[:5], chunk_size=chunk_size, initial_state=inp[5], output_final_state=True, segment_ids=seg_lp)
      assert st is not None
      return jnp.sum(o * cot_lp) + jnp.sum(st), (o, st)

    def _run_lp_ref(inp):
      q_i, k_i, v_i, g_i, b_i, s_i = inp
      o1, _ = rule(
          q_i[:, 3:12], k_i[:, 3:12], v_i[:, 3:12], g_i[:, 3:12], b_i[:, 3:12], chunk_size=chunk_size, initial_state=s_i
      )
      o2, st2 = rule(
          q_i[:, 14:], k_i[:, 14:], v_i[:, 14:], g_i[:, 14:], b_i[:, 14:], chunk_size=chunk_size, output_final_state=True
      )
      assert st2 is not None
      o = jnp.concatenate([jnp.zeros((b, 3, h, d_v)), o1, jnp.zeros((b, 2, h, d_v)), o2], axis=1)
      return jnp.sum(o * cot_lp) + jnp.sum(st2), (o, st2)

    lp_inputs = (q_lp, k_lp, v_lp, g_lp, b_lp, init_st)
    (_, (op, sp)), gp = jax.jit(jax.value_and_grad(_run_lp_packed, has_aux=True))(lp_inputs)
    (_, (or_, sr_)), gr_ = jax.jit(jax.value_and_grad(_run_lp_ref, has_aux=True))(lp_inputs)
    np.testing.assert_allclose(np.array(op), np.array(or_), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(np.array(sp), np.array(sr_), rtol=1e-5, atol=1e-5)
    for g1, g2 in zip(gp, gr_):
      np.testing.assert_allclose(np.array(g1), np.array(g2), rtol=1e-5, atol=1e-5)
    m_pad = (seg_lp == 0)[:, :, None, None]
    (_, (on, sn)), gn = jax.jit(jax.value_and_grad(_run_lp_packed, has_aux=True))(
        (jnp.where(m_pad, jnp.nan, q_lp), jnp.where(m_pad, jnp.inf, k_lp), *lp_inputs[2:])
    )
    np.testing.assert_allclose(np.array(on), np.array(op), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(np.array(sn), np.array(sp), rtol=1e-5, atol=1e-5)
    for g1, g2 in zip(gn, gp):
      np.testing.assert_allclose(np.array(g1), np.array(g2), rtol=1e-5, atol=1e-5)

    # Steep seg 1 (-100) + weak seg 2 (-1e-4) + trailing pad [0]*16 in one chunk must not cancel in f32 cumsum.
    cs_m = 64
    qm, km, vm = (jnp.array(rng.standard_normal((1, cs_m, 1, 4), dtype=np.float32)) for _ in range(3))
    bm = jax.nn.sigmoid(jnp.array(rng.standard_normal((1, cs_m, 1), dtype=np.float32)))
    gm = jnp.concatenate([jnp.full((1, 32, 1), -100.0), jnp.full((1, 32, 1), -1e-4)], axis=1)
    seg_m = self._seg_cat(1, (1, 32), (2, 16), (0, 16))
    cot_m = jnp.array(rng.standard_normal((1, 16, 1, 4), dtype=np.float32))

    def _run_mix(inp, inv_m, seg_in, out_sl):
      o, st = rule(*inp, chunk_size=cs_m, chunk_inverse=inv_m, segment_ids=seg_in, output_final_state=True)
      assert st is not None
      return jnp.sum(o[:, out_sl] * cot_m) + jnp.sum(st), (o, st)

    (_, (om_ref, stm_ref)), gm_ref = jax.jit(
        jax.value_and_grad(lambda x: _run_mix(x, "block_doubling", None, slice(None)), has_aux=True)
    )((qm[:, 32:48], km[:, 32:48], vm[:, 32:48], gm[:, 32:48], bm[:, 32:48]))
    for inv_m in ("block_doubling", "solve"):
      (_, (om_p, stm_p)), gm_p = jax.jit(
          jax.value_and_grad(lambda x, im=inv_m: _run_mix(x, im, seg_m, slice(32, 48)), has_aux=True)
      )((qm, km, vm, gm, bm))
      np.testing.assert_allclose(np.array(om_p[:, 32:48]), np.array(om_ref), rtol=1e-5, atol=1e-5)
      np.testing.assert_allclose(np.array(stm_p), np.array(stm_ref), rtol=1e-5, atol=1e-5)
      np.testing.assert_allclose(np.array(gm_p[3][:, 32:48]), np.array(gm_ref[3]), rtol=1e-5, atol=1e-5)

  def test_context_parallel_packed_conv1d_and_delta_rule(self):
    """Verifies context-parallel causal conv1d and chunk GDN isolate segments across shards, incl. reused IDs."""
    devs = jax.devices()
    if len(devs) < 4:
      self.skipTest(f"Requires >= 4 JAX devices, got {len(devs)}.")
    rng = np.random.default_rng(2032)
    b, c, w_k, s_conv = 2, 8, 4, 32
    x_c = jnp.array(rng.standard_normal((b, s_conv, c), dtype=np.float32))
    ker_c = jnp.array(rng.standard_normal((w_k, 1, c), dtype=np.float32))
    cot_c = jnp.array(rng.standard_normal((b, s_conv, c), dtype=np.float32))
    # Shards (8 each): [1*10, 2*5, 1*9 (crosses shard1->2 after seg2), 0*4, 1*4 (reused across pad)].
    seg_conv = self._seg_cat(b, (1, 10), (2, 5), (1, 9), (0, 4), (1, 4))

    def _conv_seg(sl, xi, ki):
      xp = jnp.pad(xi[:, sl], ((0, 0), (w_k - 1, 0), (0, 0)))
      return jax.lax.conv_general_dilated(
          xp,
          ki,
          (1,),
          "VALID",
          dimension_numbers=("NWC", "WIO", "NWC"),
          feature_group_count=c,
          precision=jax.lax.Precision.HIGHEST,
      )

    def _conv_ref(xi, ki):
      return jnp.concatenate(
          [
              _conv_seg(slice(0, 10), xi, ki),
              _conv_seg(slice(10, 15), xi, ki),
              _conv_seg(slice(15, 24), xi, ki),
              jnp.zeros((b, 4, c), dtype=jnp.float32),
              _conv_seg(slice(28, 32), xi, ki),
          ],
          axis=1,
      )

    def _vg_aux(fn, cot, argnums, *args):
      def _loss(*a):
        o = fn(*a)
        return jnp.sum(o * cot), o

      return jax.jit(jax.value_and_grad(_loss, argnums=argnums, has_aux=True))(*args)

    (_, out_c_ref), (dx_c_ref, dk_c_ref) = _vg_aux(_conv_ref, cot_c, (0, 1), x_c, ker_c)

    b_g, s_g, h_k, h_v, d_k, d_v, cs_g = 2, 64, 2, 4, 8, 12, 8
    inputs_g = tuple(
        jnp.array(arr, dtype=jnp.float32)
        for arr in (
            rng.standard_normal((b_g, s_g, h_k, d_k)),
            rng.standard_normal((b_g, s_g, h_k, d_k)),
            rng.standard_normal((b_g, s_g, h_v, d_v)),
            -rng.uniform(0.05, 0.4, size=(b_g, s_g, h_v)),
            jax.nn.sigmoid(rng.standard_normal((b_g, s_g, h_v))),
        )
    )
    # Shards (16 each): s0=[1*16], s1=[1*8, 2*8], s2=[0*16] (full-pad shard), s3=[1*16] (reused ID across gap).
    seg_g = self._seg_cat(b_g, (1, 24), (2, 8), (0, 16), (1, 16))
    cot_g = jnp.array(rng.standard_normal((b_g, s_g, h_v, d_v), dtype=np.float32))
    rule = modeling_qwen3_8_flash_next.jax_chunk_gated_delta_rule
    cp_conv = modeling_qwen3_8_flash_next.m3_kernels.context_parallel_causal_conv1d
    cp_gdn = modeling_qwen3_8_flash_next.m3_kernels.context_parallel_chunk_gated_delta_rule
    (_, out_g_ref), grads_g_ref = _vg_aux(
        lambda *a: rule(*a, chunk_size=cs_g, segment_ids=seg_g)[0], cot_g, (0, 1, 2, 3, 4), *inputs_g
    )

    for ici, la in (({"context": 4}, ("context",)), ({"context": 2, "expert": 2}, ("context", "expert"))):
      mesh = m3_sharding.create_mesh(ici=ici, devices=devs[:4])
      with jax.set_mesh(mesh):
        kw_c = {"batch_axes": (), "length_axes": la, "dtype": jnp.float32, "precision": jax.lax.Precision.HIGHEST}
        (_, out_c), (dx_c, dk_c) = _vg_aux(
            lambda xi, ki, kw=kw_c: cp_conv(xi, ki, segment_ids=seg_conv, **kw), cot_c, (0, 1), x_c, ker_c
        )
        out_c_leak = jax.jit(lambda xi, ki, kw=kw_c: cp_conv(xi, ki, segment_ids=None, **kw))(x_c, ker_c)
        (_, out_g), grads_g = _vg_aux(
            lambda *a, l=la: cp_gdn(*a, batch_axes=(), length_axes=l, chunk_size=cs_g, segment_ids=seg_g),
            cot_g,
            (0, 1, 2, 3, 4),
            *inputs_g,
        )
        out_g_leak = jax.jit(
            lambda *a, l=la: cp_gdn(*a, batch_axes=(), length_axes=l, chunk_size=cs_g, segment_ids=None)
        )(
            *inputs_g
        )  # pyrefly: ignore[bad-argument-type]
      np.testing.assert_allclose(np.array(out_c), np.array(out_c_ref), rtol=1e-5, atol=1e-5, err_msg=str(ici))
      np.testing.assert_allclose(np.array(dx_c), np.array(dx_c_ref), rtol=1e-5, atol=1e-5, err_msg=str(ici))
      np.testing.assert_allclose(np.array(dk_c), np.array(dk_c_ref), rtol=1e-5, atol=1e-5, err_msg=str(ici))
      self.assertGreater(float(jnp.max(jnp.abs(out_c_leak[:, 15:18] - out_c_ref[:, 15:18]))), 1e-2)
      np.testing.assert_allclose(np.array(out_g), np.array(out_g_ref), rtol=1e-5, atol=1e-5, err_msg=str(ici))
      for gg, gr in zip(grads_g, grads_g_ref):
        np.testing.assert_allclose(np.array(gg), np.array(gr), rtol=1e-5, atol=1e-5, err_msg=str(ici))
      self.assertGreater(float(jnp.max(jnp.abs(out_g_leak[:, 48:] - out_g_ref[:, 48:]))), 1e-2)

  @staticmethod
  def _make_packed_gdn_fixture(seed: int, batch_size: int):
    """Builds a Qwen3_8GatedDeltaNet module and packed multi-document inputs with padding."""
    rng = np.random.default_rng(seed)
    emb_dim = 64
    mod = modeling_qwen3_8_flash_next.Qwen3_8GatedDeltaNet(
        emb_dim=emb_dim,
        num_k_heads=2,
        num_v_heads=4,
        head_k_dim=16,
        head_v_dim=24,
        conv_kernel_size=4,
        chunk_size=16,
        output_gate_activation="sigmoid",
        dtype=jnp.float32,
        weight_dtype=jnp.float32,
        rngs=nnx.Rngs(7),
    )
    lens, pad_mid, pad_end = [9, 14, 11], 3, 5
    xs = [
        jnp.array(rng.standard_normal((batch_size, n, emb_dim), dtype=np.float32))
        for n in (lens[0], lens[1], pad_mid, lens[2], pad_end)
    ]
    x_pack = jnp.concatenate(xs, axis=1)
    seg_pack = Qwen3_8GDNNumericsTest._seg_cat(
        batch_size, (1, lens[0]), (2, lens[1]), (0, pad_mid), (3, lens[2]), (0, pad_end)
    )
    return rng, mod, (xs[0], xs[1], xs[3]), lens, (pad_mid, pad_end), x_pack, seg_pack, (seg_pack != 0).astype(jnp.int32)

  def test_recurrent_packed_segment_reset_forward_and_grad(self):
    """Verifies recurrent `segment_ids` resets match chunked and unpacked forward, state, and grads."""
    rng = np.random.default_rng(2033)
    b, h, d_k, d_v = 2, 4, 16, 24
    lens = [9, 11, 7]
    docs = [
        tuple(
            jnp.array(arr, dtype=jnp.float32)
            for arr in (
                rng.standard_normal((b, l, h, d_k)),
                rng.standard_normal((b, l, h, d_k)),
                rng.standard_normal((b, l, h, d_v)),
                -rng.uniform(0.02, 0.4, size=(b, l, h)),
                rng.uniform(0.1, 0.9, size=(b, l, h)),
            )
        )
        for l in lens
    ]
    q_p, k_p, v_p, g_p, b_p = (jnp.concatenate([d[i] for d in docs], axis=1) for i in range(5))
    seg_p = self._seg_cat(b, *((idx + 1, l) for idx, l in enumerate(lens)))
    rec = modeling_qwen3_8_flash_next.jax_recurrent_gated_delta_rule
    unp = [rec(*doc, output_final_state=True) for doc in docs]
    out_want = jnp.concatenate([o for o, _ in unp], axis=1)
    out_rec, st_rec = rec(q_p, k_p, v_p, g_p, b_p, output_final_state=True, segment_ids=seg_p)
    np.testing.assert_allclose(np.array(out_rec), np.array(out_want), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(np.array(st_rec), np.array(unp[-1][1]), rtol=1e-5, atol=1e-5)
    out_leak, _ = rec(q_p, k_p, v_p, g_p, b_p, segment_ids=None)
    self.assertGreater(float(jnp.max(jnp.abs(out_leak[:, lens[0] :] - out_want[:, lens[0] :]))), 1e-2)

    init_st = jnp.array(rng.standard_normal((b, h, d_k, d_v), dtype=np.float32))
    q_lp, k_lp, v_lp = (jnp.pad(x[:, :24], ((0, 0), (3, 0), (0, 0), (0, 0))) for x in (q_p, k_p, v_p))
    g_lp, b_lp = (jnp.pad(x[:, :24], ((0, 0), (3, 0), (0, 0))) for x in (g_p, b_p))
    seg_lp = self._seg_cat(b, (0, 3), (1, 9), (0, 2), (2, 13))
    cot_lp = jnp.array(rng.standard_normal(v_lp.shape, dtype=np.float32))

    def _run_vg(fn, inp, **extra):
      def _loss(x):
        o, st = fn(*x[:5], initial_state=x[5], output_final_state=True, segment_ids=seg_lp, **extra)
        assert st is not None
        return jnp.sum(o * cot_lp) + jnp.sum(st), (o, st)

      return jax.jit(jax.value_and_grad(_loss, has_aux=True))(inp)

    lp_inp = (q_lp, k_lp, v_lp, g_lp, b_lp, init_st)
    (_, (or_, sr_)), gr_ = _run_vg(rec, lp_inp)
    (_, (oc_, sc_)), gc_ = _run_vg(modeling_qwen3_8_flash_next.jax_chunk_gated_delta_rule, lp_inp, chunk_size=16)
    np.testing.assert_allclose(np.array(or_), np.array(oc_), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(np.array(sr_), np.array(sc_), rtol=1e-5, atol=1e-5)
    for g1, g2 in zip(gr_, gc_):
      np.testing.assert_allclose(np.array(g1), np.array(g2), rtol=1e-5, atol=1e-5)
    m_pad = (seg_lp == 0)[:, :, None, None]
    (_, (orn, srn)), grn = _run_vg(rec, (jnp.where(m_pad, jnp.nan, q_lp), jnp.where(m_pad, jnp.inf, k_lp), *lp_inp[2:]))
    np.testing.assert_allclose(np.array(orn), np.array(or_), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(np.array(srn), np.array(sr_), rtol=1e-5, atol=1e-5)
    for g1, g2 in zip(grn, gr_):
      np.testing.assert_allclose(np.array(g1), np.array(g2), rtol=1e-5, atol=1e-5)

  def test_gdn_layer_packed_sequences_forward_and_grads(self):
    """Verifies `Qwen3_8GatedDeltaNet` packed forward, final state, grads, and negative control match unpacked."""
    b, emb_dim = 2, 64
    rng, mod, (x1, x2, x3), lens, (pad_mid, pad_end), x_pack, seg_pack, conv_mask = self._make_packed_gdn_fixture(2030, b)
    with jax.default_matmul_precision("highest"):
      cot1, cot2, cot3 = (jnp.array(rng.standard_normal((b, l, emb_dim), dtype=np.float32)) for l in lens)
      cot_mid = jnp.array(rng.standard_normal((b, pad_mid, emb_dim), dtype=np.float32))
      cot_end = jnp.array(rng.standard_normal((b, pad_end, emb_dim), dtype=np.float32))
      cot_pack = jnp.concatenate([cot1, cot2, cot_mid, cot3, cot_end], axis=1)

      def _packed_loss(m_i, xi):
        o, st = m_i(xi, attention_mask=conv_mask, segment_ids=seg_pack, output_final_state=True)
        return jnp.sum(o * cot_pack), (o, st)

      def _unpacked_loss(m_i, a_i, c_i, d_i):
        o1, _ = m_i(a_i, output_final_state=True)
        o2, _ = m_i(c_i, output_final_state=True)
        o3, st3 = m_i(d_i, output_final_state=True)
        return jnp.sum(o1 * cot1) + jnp.sum(o2 * cot2) + jnp.sum(o3 * cot3), (o1, o2, o3, st3)

      (_, (out_pack, state_pack)), (g_mod_pack, gx_pack) = nnx.jit(
          nnx.value_and_grad(_packed_loss, argnums=(0, 1), has_aux=True)
      )(mod, x_pack)
      (_, (out1, out2, out3, state3)), (g_mod_unp, gx1, gx2, gx3) = nnx.jit(
          nnx.value_and_grad(_unpacked_loss, argnums=(0, 1, 2, 3), has_aux=True)
      )(mod, x1, x2, x3)
      z_mid = jnp.zeros((b, pad_mid, emb_dim), dtype=np.float32)
      z_end = jnp.zeros((b, pad_end, emb_dim), dtype=np.float32)
      out_want = jnp.concatenate([out1, out2, z_mid, out3, z_end], axis=1)
      np.testing.assert_allclose(np.array(out_pack), np.array(out_want), rtol=1e-5, atol=1e-5)
      np.testing.assert_allclose(np.array(state_pack), np.array(state3), rtol=1e-5, atol=1e-5)

      out_no_seg = nnx.jit(lambda m, xi: m(xi, attention_mask=conv_mask, segment_ids=None))(mod, x_pack)
      self.assertGreater(float(jnp.max(jnp.abs(out_no_seg[:, lens[0] : lens[0] + lens[1]] - out2))), 1e-2)
      _assert_allclose_to_scale(gx_pack[:, : lens[0]], gx1, rtol=1e-5, atol_scale=1e-5)
      _assert_allclose_to_scale(gx_pack[:, lens[0] : lens[0] + lens[1]], gx2, rtol=1e-5, atol_scale=1e-5)
      p_mid = lens[0] + lens[1]
      s3 = p_mid + pad_mid
      _assert_allclose_to_scale(gx_pack[:, s3 : s3 + lens[2]], gx3, rtol=1e-5, atol_scale=1e-5)
      np.testing.assert_array_equal(np.array(gx_pack[:, p_mid:s3]), 0.0)
      np.testing.assert_array_equal(np.array(gx_pack[:, s3 + lens[2] :]), 0.0)
      for p_got, p_want in zip(jax.tree_util.tree_leaves(g_mod_pack), jax.tree_util.tree_leaves(g_mod_unp)):
        _assert_allclose_to_scale(p_got, p_want, rtol=1e-5, atol_scale=1e-5)

  def test_gdn_layer_packed_conv_and_decoder_isolation(self):
    """Verifies conv1d precision, reused IDs, mask gaps, and `Qwen3_8DecoderLayer` packed isolation."""
    b, emb_dim = 2, 64
    rng, mod, (x1, x2, _), lens, _, _, _, _ = self._make_packed_gdn_fixture(2034, b)
    qkv_p = jnp.array(rng.standard_normal((b, 16, mod.conv1d.in_features), dtype=np.float32))
    w_c = jnp.squeeze(mod.conv1d.kernel[...], axis=1).astype(jnp.float32)
    x_cp = jnp.pad(qkv_p, ((0, 0), (w_c.shape[0] - 1, 0), (0, 0)))
    ref_conv = sum(x_cp[:, k : k + 16, :] * w_c[k] for k in range(w_c.shape[0]))
    np.testing.assert_allclose(
        np.array(nnx.jit(lambda c, x: c(x))(mod.conv1d, qkv_p)), np.array(ref_conv), rtol=1e-5, atol=1e-5
    )
    self.assertEqual(mod.conv1d.precision, jax.lax.Precision.HIGHEST)
    cfg = _get_mini_config(
        base_output_directory="/tmp/maxtext_test_out",
        scan_layers=False,
        base_num_decoder_layers=4,
        dtype="float32",
        weight_dtype="float32",
    )
    layer = modeling_qwen3_8_flash_next.Qwen3_8DecoderLayer(cfg, layer_idx=0, include_ple=False, rngs=nnx.Rngs(11))
    self.assertEqual(layer.layer_type, "linear_attention")
    self.assertIsNone(
        modeling_qwen3_8_flash_next.Qwen3_8GatedDeltaNet(
            emb_dim=64,
            num_k_heads=2,
            num_v_heads=4,
            head_k_dim=16,
            head_v_dim=24,
            conv_kernel_size=4,
            chunk_size=16,
            output_gate_activation="sigmoid",
            dtype=jnp.bfloat16,
            weight_dtype=jnp.bfloat16,
            rngs=nnx.Rngs(12),
        ).conv1d.precision
    )
    self.assertIsNone(
        modeling_qwen3_8_flash_next.Qwen3_8DecoderLayer(
            _get_mini_config(
                base_output_directory="/tmp/maxtext_test_out",
                scan_layers=False,
                base_num_decoder_layers=4,
                dtype="bfloat16",
            ),
            layer_idx=0,
            include_ple=False,
            rngs=nnx.Rngs(12),
        ).linear_attn.conv1d.precision
    )

    with jax.default_matmul_precision("highest"):

      @nnx.jit
      def _fwd(m, x_in, mask, seg):
        return m(x_in, attention_mask=mask, segment_ids=seg)

      out2 = _fwd(mod, x2, None, None)
      x_reuse = jnp.concatenate([x1, jnp.array(rng.standard_normal((b, 1, emb_dim), dtype=np.float32)), x2], axis=1)
      seg_reuse = self._seg_cat(b, (1, lens[0]), (2, 1), (1, lens[1]))
      np.testing.assert_allclose(
          np.array(_fwd(mod, x_reuse, None, seg_reuse)[:, lens[0] + 1 :]), np.array(out2), rtol=1e-5, atol=1e-5
      )
      mask_gap = self._seg_cat(b, (1, lens[0]), (0, 1), (1, lens[1]))
      np.testing.assert_allclose(
          np.array(_fwd(mod, x_reuse, mask_gap, jnp.ones_like(mask_gap))[:, lens[0] + 1 :]),
          np.array(out2),
          rtol=1e-5,
          atol=1e-5,
      )

      hc_emb = int(cfg.hc_count) * int(cfg.emb_dim)
      h1_a = jnp.array(rng.standard_normal((1, 10, hc_emb), dtype=np.float32))
      h1_b = jnp.array(rng.standard_normal((1, 10, hc_emb), dtype=np.float32) * 5.0)
      h2 = jnp.array(rng.standard_normal((1, 12, hc_emb), dtype=np.float32))
      seg_dl = self._seg_cat(1, (1, 10), (2, 12))
      cm_dl = jnp.ones((1, 22), dtype=jnp.int32)

      @nnx.jit
      def _run_layer(lyr, h, cm, seg):
        return lyr(h, conv_mask=cm, segment_ids=seg)

      out_dl_a = _run_layer(layer, jnp.concatenate([h1_a, h2], axis=1), cm_dl, seg_dl)
      out_dl_b = _run_layer(layer, jnp.concatenate([h1_b, h2], axis=1), cm_dl, seg_dl)
      np.testing.assert_allclose(np.array(out_dl_a[:, 10:]), np.array(out_dl_b[:, 10:]), rtol=1e-5, atol=1e-5)
      np.testing.assert_allclose(
          np.array(out_dl_a[:, 10:]), np.array(_run_layer(layer, h2, None, None)), rtol=1e-5, atol=1e-5
      )
      out_dl_a_leak = _run_layer(layer, jnp.concatenate([h1_a, h2], axis=1), cm_dl, None)
      out_dl_b_leak = _run_layer(layer, jnp.concatenate([h1_b, h2], axis=1), cm_dl, None)
      self.assertGreater(float(jnp.max(jnp.abs(out_dl_a_leak[:, 10:] - out_dl_b_leak[:, 10:]))), 1e-2)

  def test_gdn_layer_packed_sequences_4_device_sharded_forward_and_grads(self):
    """Verifies 4-device data-sharded packed GDN forward and gradients match unsharded execution."""
    devs = jax.devices()
    if len(devs) < 4:
      self.skipTest(f"Requires >= 4 JAX devices, got {len(devs)}.")
    rng, mod, _, _, _, x_pack, seg_pack, conv_mask = self._make_packed_gdn_fixture(2031, 4)
    cot = jnp.array(rng.standard_normal(x_pack.shape, dtype=np.float32))

    with jax.default_matmul_precision("highest"):

      def _loss_and_out(mi, xi, mk, sg, ci):
        o = mi(xi, attention_mask=mk, segment_ids=sg)
        return jnp.sum(o * ci), o

      @nnx.jit
      def _step(m, x_in, m_in, s_in, c_in):
        return nnx.value_and_grad(_loss_and_out, argnums=(0, 1), has_aux=True)(m, x_in, m_in, s_in, c_in)

      (_, out_unsharded), (g_mod_unsharded, gx_unsharded) = _step(mod, x_pack, conv_mask, seg_pack, cot)
      mesh = jax.sharding.Mesh(np.array(devs[:4]), ("data",))
      sh_tok = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec("data", None, None))
      sh_seg = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec("data", None))
      mod_sharded = nnx.jit(
          lambda m: jax.tree.map(
              lambda x: jax.device_put(x, jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())), m
          )
      )(mod)
      (_, out_sharded), (g_mod_sharded, gx_sharded) = _step(
          mod_sharded,
          jax.device_put(x_pack, sh_tok),
          jax.device_put(conv_mask, sh_seg),
          jax.device_put(seg_pack, sh_seg),
          jax.device_put(cot, sh_tok),
      )
    np.testing.assert_allclose(np.array(out_sharded), np.array(out_unsharded), rtol=1e-5, atol=1e-5)
    _assert_allclose_to_scale(gx_sharded, gx_unsharded, rtol=1e-5, atol_scale=1e-5)
    for p_got, p_want in zip(jax.tree_util.tree_leaves(g_mod_sharded), jax.tree_util.tree_leaves(g_mod_unsharded)):
      _assert_allclose_to_scale(p_got, p_want, rtol=1e-5, atol_scale=1e-5)

  @staticmethod
  def _make_chunk_remat_inputs(seed: int, b: int, s: int, h_k: int, h_v: int, d_k: int, d_v: int, seg: jax.Array):
    """Builds random chunked-GDN tensors and cotangents for `remat_chunks` parity tests."""
    rng = np.random.default_rng(seed)
    q, k = (jnp.array(rng.standard_normal((b, s, h_k, d_k), dtype=np.float32)) for _ in range(2))
    v = jnp.array(rng.standard_normal((b, s, h_v, d_v), dtype=np.float32))
    g = -jnp.abs(jnp.array(rng.standard_normal((b, s, h_v), dtype=np.float32))) * 0.4
    beta = jax.nn.sigmoid(jnp.array(rng.standard_normal((b, s, h_v), dtype=np.float32)))
    init_state = jnp.array(rng.standard_normal((b, h_v, d_k, d_v), dtype=np.float32))
    cot_out = jnp.array(rng.standard_normal((b, s, h_v, d_v), dtype=np.float32))
    cot_st = jnp.array(rng.standard_normal((b, h_v, d_k, d_v), dtype=np.float32))
    return q, k, v, g, beta, init_state, seg, cot_out, cot_st

  def _assert_chunk_remat_matches(
      self, q, k, v, g, beta, init_state, chunk_size, inv_mode, seg_arg, cot_out, cot_st, tol, solve_ref=False
  ):
    """Asserts forward, state, and grad parity between `remat_chunks=True` and `remat_chunks=False`."""
    rule = modeling_qwen3_8_flash_next.jax_chunk_gated_delta_rule

    def _run(q_a, k_a, inv_m, rm_flag):
      def _loss(inp):
        o, st = rule(
            *inp[:5],
            chunk_size=chunk_size,
            initial_state=inp[5],
            output_final_state=True,
            chunk_inverse=inv_m,
            segment_ids=seg_arg,
            remat_chunks=rm_flag,
        )
        assert st is not None
        return jnp.sum(o.astype(jnp.float32) * cot_out) + jnp.sum(st * cot_st), (o, st)

      return jax.jit(jax.value_and_grad(_loss, has_aux=True))((q_a, k_a, v, g, beta, init_state))

    (loss_t, (out_t, st_t)), gt_all = _run(q, k, inv_mode, True)
    (loss_f, (out_f, st_f)), gf_all = _run(q, k, inv_mode, False)
    for arr_t, arr_f in ((loss_t, loss_f), (out_t, out_f), (st_t, st_f)):
      np.testing.assert_array_equal(np.array(arr_t), np.array(arr_f))
    for gt, gf in zip(gt_all, gf_all):
      np.testing.assert_allclose(np.array(gt), np.array(gf), rtol=tol[0], atol=tol[1])
    if solve_ref:
      rep = v.shape[2] // k.shape[2]
      (_, (o_ref, st_ref)), g_ref = _run(jnp.repeat(q, rep, axis=2), jnp.repeat(k, rep, axis=2), "solve", False)
      for a, b_ in ((out_t, o_ref), (st_t, st_ref), (gt_all[2], g_ref[2])):
        np.testing.assert_allclose(np.array(a), np.array(b_), rtol=1e-5, atol=1e-5)

  def test_chunk_gated_delta_rule_remat_chunks_parity_and_residual_reduction(self):
    """Verifies `remat_chunks=True` matches `remat_chunks=False` across fp32/bf16 and drops (C, C) scan residuals."""
    b, s, h, d_k, d_v, chunk_size = 2, 32, 2, 8, 12, 16
    seg = self._seg_cat(b, (1, 7), (2, 13), (0, 2), (3, 10))
    q, k, v, g, beta, init_state, _, cot_out, cot_st = self._make_chunk_remat_inputs(3041, b, s, h, h, d_k, d_v, seg)
    for dt in (jnp.float32, jnp.bfloat16):
      q_dt, k_dt, v_dt, b_dt = (x.astype(dt) for x in (q, k, v, beta))
      tol = (1e-6, 1e-6) if dt == jnp.float32 else (1e-2, 1e-3)
      self._assert_chunk_remat_matches(
          q_dt, k_dt, v_dt, g, b_dt, init_state, chunk_size, "block_doubling", seg, cot_out, cot_st, tol
      )

    rule = modeling_qwen3_8_flash_next.jax_chunk_gated_delta_rule

    def _residual_stats(remat_flag: bool) -> tuple[int, int]:
      _, f_vjp = jax.vjp(
          lambda *a: rule(*a, chunk_size=chunk_size, segment_ids=seg, remat_chunks=remat_flag)[0], q, k, v, g, beta
      )
      leaves = [x for x in jax.tree_util.tree_leaves(f_vjp) if isinstance(x, jax.Array)]
      cc_tensors = [x for x in leaves if x.ndim >= 2 and x.shape[-2:] == (chunk_size, chunk_size)]
      return len(cc_tensors), sum(int(x.size) * int(x.dtype.itemsize) for x in leaves)

    cc_no_remat, bytes_no_remat = _residual_stats(False)
    cc_remat, bytes_remat = _residual_stats(True)
    self.assertGreater(cc_no_remat, 0)
    self.assertEqual(cc_remat, 0)
    self.assertLess(bytes_remat, bytes_no_remat // 2)

  def test_chunk_gqa_and_solve_remat_chunks_parity(self):
    """Verifies GQA (`h_k < h_v`), `solve`, and unsegmented `remat_chunks=True` vs `False` parity."""
    b, s, h_k, h_v, d_k, d_v, chunk_size = 2, 32, 2, 4, 8, 12, 16
    seg = self._seg_cat(b, (1, 7), (2, 13), (0, 2), (3, 10))
    q_k, k_k, v_v, g_v, b_v, st_v, _, co, cs = self._make_chunk_remat_inputs(3042, b, s, h_k, h_v, d_k, d_v, seg)
    for inv_mode, seg_arg, check_ref in (
        ("solve", seg, False),
        ("block_doubling", None, False),
        ("block_doubling", seg, True),
    ):
      self._assert_chunk_remat_matches(
          q_k, k_k, v_v, g_v, b_v, st_v, chunk_size, inv_mode, seg_arg, co, cs, (1e-6, 1e-6), solve_ref=check_ref
      )

  def test_context_parallel_remat_chunks_parity(self):
    """Verifies context-parallel `remat_chunks=True` matches `remat_chunks=False` forward and grads."""
    devs = jax.devices()
    if len(devs) < 4:
      self.skipTest(f"Requires >= 4 JAX devices, got {len(devs)}.")
    b, s, h_k, h_v, d_k, d_v = 2, 32, 2, 4, 8, 12
    seg = self._seg_cat(b, (1, 7), (2, 13), (0, 2), (3, 10))
    q_k, k_k, v_v, g_v, b_v, _, _, co, _ = self._make_chunk_remat_inputs(3043, b, s, h_k, h_v, d_k, d_v, seg)
    cp_gdn = modeling_qwen3_8_flash_next.m3_kernels.context_parallel_chunk_gated_delta_rule
    mesh = m3_sharding.create_mesh(ici={"context": 4}, devices=devs[:4])
    with jax.set_mesh(mesh):

      def _cp_vg(remat_flag: bool):
        def _loss(*a):
          o = cp_gdn(*a, batch_axes=(), length_axes=("context",), chunk_size=8, segment_ids=seg, remat_chunks=remat_flag)
          return jnp.sum(o * co), o

        return jax.jit(jax.value_and_grad(_loss, argnums=(0, 1, 2, 3, 4), has_aux=True))(q_k, k_k, v_v, g_v, b_v)

      (_, out_cp_t), grads_cp_t = _cp_vg(True)
      (_, out_cp_f), grads_cp_f = _cp_vg(False)
    np.testing.assert_array_equal(np.array(out_cp_t), np.array(out_cp_f))
    for gt, gf in zip(grads_cp_t, grads_cp_f):
      np.testing.assert_allclose(np.array(gt), np.array(gf), rtol=1e-6, atol=1e-6)

  def test_gdn_layer_remat_chunks_param_paths(self):
    """Verifies `Qwen3_8GatedDeltaNet` `remat_chunks` preserves `nnx.Param` paths and matches `remat_chunks=False`."""
    rng = np.random.default_rng(4052)
    b, s, emb_dim = 2, 32, 64
    kw = {
        "emb_dim": emb_dim,
        "num_k_heads": 2,
        "num_v_heads": 4,
        "head_k_dim": 16,
        "head_v_dim": 24,
        "conv_kernel_size": 4,
        "chunk_size": 16,
        "output_gate_activation": "sigmoid",
        "dtype": jnp.float32,
        "weight_dtype": jnp.float32,
    }
    mod_remat = modeling_qwen3_8_flash_next.Qwen3_8GatedDeltaNet(remat_chunks=True, rngs=nnx.Rngs(19), **kw)
    mod_no_remat = modeling_qwen3_8_flash_next.Qwen3_8GatedDeltaNet(remat_chunks=False, rngs=nnx.Rngs(19), **kw)
    self.assertEqual(
        [(p, v.shape, v.dtype) for p, v in nnx.to_flat_state(nnx.state(mod_remat, nnx.Param))],
        [(p, v.shape, v.dtype) for p, v in nnx.to_flat_state(nnx.state(mod_no_remat, nnx.Param))],
    )
    x = jnp.array(rng.standard_normal((b, s, emb_dim), dtype=np.float32))
    seg = self._seg_cat(b, (1, 14), (2, 18))
    cot = jnp.array(rng.standard_normal((b, s, emb_dim), dtype=np.float32))
    with jax.default_matmul_precision("highest"):

      @nnx.jit
      def _layer_vg(m, x_in):
        return nnx.value_and_grad(lambda mi, xi: jnp.sum(mi(xi, segment_ids=seg) * cot), argnums=(0, 1))(m, x_in)

      loss_r, (gm_r, gx_r) = _layer_vg(mod_remat, x)
      loss_n, (gm_n, gx_n) = _layer_vg(mod_no_remat, x)
      np.testing.assert_array_equal(np.array(loss_r), np.array(loss_n))
      for pr, pn in zip((gx_r, *jax.tree_util.tree_leaves(gm_r)), (gx_n, *jax.tree_util.tree_leaves(gm_n))):
        _assert_allclose_to_scale(pr, pn, rtol=1e-6, atol_scale=1e-6)
      np.testing.assert_array_equal(
          np.array(mod_remat(x, segment_ids=seg, remat_chunks=False)),
          np.array(mod_no_remat(x, segment_ids=seg, remat_chunks=True)),
      )

  def test_decoder_and_mtp_remat_chunks_composition(self):
    """Verifies `Qwen3_8Decoder` and `Qwen3_8MTPBlock` keep `remat_chunks` synced across `set_remat` transitions."""
    rng = np.random.default_rng(4053)
    toks = jnp.ones((2, 16), dtype=jnp.int32)
    seg_d = self._seg_cat(2, (1, 7), (2, 9))
    cot_d = jnp.array(rng.standard_normal((2, 16, 64), dtype=np.float32))
    cfg = _create_mini_config(
        num_layers=8, scan_layers=True, remat_policy="custom", tensors_on_device=["moe_routed_output"], dtype=jnp.float32
    )
    dec = modeling_qwen3_8_flash_next.Qwen3_8Decoder(cfg, rngs=nnx.Rngs(params=23))
    self.assertIsNotNone(dec.cycles)

    def _gdn_flags(m):
      cycles = (m.first_cycle, *((m.cycles,) if m.cycles is not None else ()))
      return [getattr(cyc, f"gdn_{i}").linear_attn.remat_chunks for cyc in cycles for i in range(3)]

    self.assertEqual(_gdn_flags(dec), [False] * 6)
    pol_fn = jax.checkpoint_policies.save_and_offload_only_these_names(
        names_which_can_be_saved=["moe_routed_output"],
        names_which_can_be_offloaded=[],
        offload_src="device",
        offload_dst="pinned_host",
    )
    dec.set_remat(pol_fn)
    self.assertEqual(_gdn_flags(dec), [True] * 6)
    loss_d, grads_d = nnx.jit(nnx.value_and_grad(lambda dm: jnp.sum(dm(toks, decoder_segment_ids=seg_d) * cot_d)))(dec)
    self.assertTrue(bool(jnp.isfinite(loss_d)))
    self.assertTrue(all(np.all(np.isfinite(np.array(x))) for x in jax.tree_util.tree_leaves(grads_d)))
    for pol, want in ((None, False), (jax.checkpoint_policies.nothing_saveable, True)):
      dec.set_remat(pol)
      self.assertEqual(_gdn_flags(dec), [want] * 6)

    cfg_unscan = _create_mini_config(num_layers=4, scan_layers=False, remat_policy="full", dtype=jnp.float32)
    dec_unscan = modeling_qwen3_8_flash_next.Qwen3_8Decoder(cfg_unscan, rngs=nnx.Rngs(params=23))
    self.assertIsNone(dec_unscan.cycles)
    mtp = modeling_qwen3_8_flash_next.Qwen3_8MTPBlock(cfg_unscan, rngs=nnx.Rngs(params=29))
    self.assertEqual(_gdn_flags(dec_unscan), [False] * 3)
    for pol, want in ((jax.checkpoint_policies.nothing_saveable, True), (None, False)):
      dec_unscan.set_remat(pol)
      mtp.set_remat(pol)
      self.assertEqual(_gdn_flags(dec_unscan), [want] * 3)
      self.assertEqual(mtp.remat, want)


# =================================================================================================
# Qwen Sparse Attention and indexer
# =================================================================================================


def _make_hf_config(**kwargs) -> Any:
  """Constructs a test Qwen4ExpTextConfig."""
  if configuration_qwen4_exp is None:
    raise RuntimeError("transformers.models.qwen4_exp is not available")
  rope = {
      "rope_type": "default",
      "rope_theta": 10000.0,
      "partial_rotary_factor": 0.25,
      "mrope_interleaved": True,
      "mrope_section": [2, 1, 1],
  }
  cfg = {
      "hidden_size": 64,
      "num_attention_heads": 4,
      "num_key_value_heads": 2,
      "head_dim": 32,
      "indexer_n_heads": 2,
      "indexer_kv_heads": 1,
      "indexer_head_dim": 32,
      "indexer_budget": 16,
      "indexer_compress_ratio": 4,
      "rms_norm_eps": 1e-6,
      "attention_bias": False,
      "attention_dropout": 0.0,
      "rope_parameters": rope,
  }
  cfg.update(kwargs)
  return configuration_qwen4_exp.Qwen4ExpTextConfig(**cfg)


def _copy_weights(pt: Any, jx: modeling_qwen3_8_flash_next.Qwen3_8SparseAttention):
  """Copies PyTorch attention weights to JAX QSA module."""

  def cv(t: Any) -> jax.Array:
    return jnp.array(t.detach().cpu().numpy())

  jx.q_proj.kernel[...] = cv(pt.q_proj.weight.T)
  jx.k_proj.kernel[...] = cv(pt.k_proj.weight.T)
  jx.v_proj.kernel[...] = cv(pt.v_proj.weight.T)
  jx.o_proj.kernel[...] = cv(pt.o_proj.weight.T)
  jx.q_norm.scale[...] = cv(pt.q_norm.weight)
  jx.k_norm.scale[...] = cv(pt.k_norm.weight)
  jx.indexer.index_qk_proj.kernel[...] = cv(pt.indexer.index_qk_proj.weight.T)
  jx.indexer.q_layernorm.scale[...] = cv(pt.indexer.q_layernorm.weight)
  jx.indexer.k_layernorm.scale[...] = cv(pt.indexer.k_layernorm.weight)


@pytest.mark.cpu_only
class Qwen3_8QSAAttentionTest(_SingleDeviceMeshTestCase):
  """Tests QSA attention, indexer, and mRoPE against PyTorch reference."""

  def _make_jax_qsa(
      self, emb_dim: int = 64, rng_seed: int = 0, token_budget: int = 16
  ) -> modeling_qwen3_8_flash_next.Qwen3_8SparseAttention:
    """Constructs a test JAX QSA module."""
    args = (emb_dim, 4, 2, 32, 0.25, 10000.0, (2, 1, 1), 2, 1, 32, token_budget, 4, 1e-6, jnp.float32, jnp.float32)
    return modeling_qwen3_8_flash_next.Qwen3_8SparseAttention(*args, rngs=nnx.Rngs(rng_seed))

  def test_qsa_parameter_tree_contract(self):
    """Verifies shapes and dtypes of all QSA parameters."""
    m = self._make_jax_qsa()
    self.assertEqual((m.q_proj.kernel[...].shape, m.k_proj.kernel[...].shape), ((64, 256), (64, 64)))
    self.assertEqual((m.v_proj.kernel[...].shape, m.o_proj.kernel[...].shape), ((64, 64), (128, 64)))
    self.assertEqual((m.q_norm.scale[...].shape, m.k_norm.scale[...].shape), ((32,), (32,)))
    self.assertEqual(
        (m.indexer.index_qk_proj.kernel[...].shape, m.indexer.q_layernorm.scale[...].shape), ((64, 96), (32,))
    )
    self.assertEqual((m.indexer.k_layernorm.scale[...].shape, m.q_proj.kernel[...].dtype), ((32,), jnp.float32))

  def test_dense_qsa_zeroes_padded_query_output_and_dv_grad(self):
    """Verifies dense QSA masks post-softmax probs so padded queries output 0 and leak zero dV grad."""
    jax_attn = self._make_jax_qsa(emb_dim=64, rng_seed=0, token_budget=16)
    self.assertEqual(jax_attn.attention_kernel, "dense")
    b, s, emb_dim = 1, 8, 64
    x = jnp.array(np.random.default_rng(7).standard_normal((b, s, emb_dim), dtype=np.float32))
    pos = jnp.broadcast_to(jnp.arange(s, dtype=jnp.int32)[None, :], (b, s))
    seg_ids = jnp.array([[1, 1, 1, 1, 0, 0, 0, 0]], dtype=jnp.int32)

    out = jax_attn(x, position_ids=pos, segment_ids=seg_ids)
    assert isinstance(out, jax.Array)
    np.testing.assert_array_equal(np.asarray(out[:, 4:, :]), 0.0)

    def pad_loss(inp: jax.Array) -> jax.Array:
      y = jax_attn(inp, position_ids=pos, segment_ids=seg_ids)
      assert isinstance(y, jax.Array)
      return jnp.sum(y[:, 4:, :])

    dx = jax.grad(pad_loss)(x)
    self.assertTrue(bool(jnp.all(jnp.isfinite(dx))))
    np.testing.assert_array_equal(np.asarray(dx[:, :4, :]), 0.0)

  def _make_pt_and_jax(
      self, seed: int = 0, token_budget: int = 16
  ) -> tuple[Any, Any, modeling_qwen3_8_flash_next.Qwen3_8SparseAttention]:
    """Constructs parity-initialized PyTorch and JAX attention modules."""
    if torch is None or modeling_qwen4_exp is None or configuration_qwen4_exp is None:
      raise RuntimeError("PyTorch and transformers.models.qwen4_exp must be available")
    torch.manual_seed(seed)
    cfg = _make_hf_config(indexer_budget=token_budget)
    pt_r = modeling_qwen4_exp.Qwen4ExpTextRotaryEmbedding(cfg)
    pt_a = modeling_qwen4_exp.Qwen4ExpTextAttention(cfg, layer_idx=3)
    jax_a = self._make_jax_qsa(rng_seed=seed, token_budget=token_budget)
    _copy_weights(pt_a, jax_a)
    return pt_r, pt_a, jax_a

  @unittest.skipUnless(_HAS_QWEN4_EXP, "requires internal transformers qwen4_exp")
  def test_rotary_embedding_and_partial_mrope_pytorch_parity(self):
    """Verifies partial interleaved mRoPE matches PyTorch reference."""
    if torch is None or modeling_qwen4_exp is None or configuration_qwen4_exp is None:
      self.fail("transformers qwen4_exp reference modules are missing")
    hf_cfg = _make_hf_config()
    pt_rope = modeling_qwen4_exp.Qwen4ExpTextRotaryEmbedding(hf_cfg)
    jax_rope = modeling_qwen3_8_flash_next.Qwen3_8RotaryEmbedding(32, 0.25, 10000.0, (2, 1, 1))
    b, s = 2, 16
    pos_2d = np.tile(np.arange(s), (b, 1))
    pos_3d = np.stack([pos_2d, pos_2d + 7, pos_2d * 2], axis=0)
    x_np = np.ones((b, s, 32), dtype=np.float32)

    for case_name, pos in (("2d", pos_2d), ("3d", pos_3d)):
      with self.subTest(case_name=case_name):
        pt_cos, pt_sin = pt_rope(torch.from_numpy(x_np), torch.from_numpy(pos))
        jax_cos, jax_sin = jax_rope(jnp.array(x_np), jnp.array(pos))
        np.testing.assert_allclose(np.array(jax_cos), pt_cos.detach().cpu().numpy(), rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(np.array(jax_sin), pt_sin.detach().cpu().numpy(), rtol=1e-6, atol=1e-6)

  @unittest.skipUnless(_HAS_QWEN4_EXP, "requires internal transformers qwen4_exp")
  def test_qsa_attention_pytorch_weight_copy_parity_at_32(self):
    """Verifies output and selected-block parity vs HF attention at seq_len=32."""
    if torch is None or modeling_qwen4_exp is None or configuration_qwen4_exp is None:
      self.fail("transformers qwen4_exp reference modules are missing")
    b, s, emb_dim = 1, 32, 64
    pt_rope, pt_attn, jax_attn = self._make_pt_and_jax(seed=0)

    x = np.random.default_rng(42).standard_normal((b, s, emb_dim)).astype(np.float32)
    pos = np.tile(np.arange(s), (b, 1))

    pt_cos, pt_sin = pt_rope(torch.from_numpy(x), torch.from_numpy(pos))
    if hasattr(modeling_qwen4_exp, "create_compression_mask"):
      pt_attn_mask = torch.arange(s + 1, dtype=torch.long).unsqueeze(0).expand(b, -1)
    else:
      mask = torch.tril(torch.ones((b, 1, s, s), dtype=torch.bool))
      pt_attn_mask = torch.where(mask, torch.zeros((), dtype=torch.float32), torch.finfo(torch.float32).min)

    pt_out, _ = pt_attn(torch.from_numpy(x), (pt_cos, pt_sin), attention_mask=pt_attn_mask)
    jax_out, jax_blocks = jax_attn(jnp.array(x), position_ids=jnp.array(pos), return_selected_blocks=True)

    pt_tok_mask = pt_attn.indexer(torch.from_numpy(x), (pt_cos, pt_sin), pt_attn_mask, None)
    pt_tok_mask_arr = pt_tok_mask.detach().cpu().numpy()
    for q_idx in range(s):
      n_complete = (q_idx + 1) // 4
      if n_complete > 0:
        if pt_tok_mask_arr.ndim == 3:
          hf_sel = {int(t) // 4 for t in pt_tok_mask_arr[0, q_idx] if 0 <= int(t) < n_complete * 4}
        else:
          pt_tok_mask_np = pt_tok_mask_arr if pt_tok_mask_arr.dtype == np.bool_ else (pt_tok_mask_arr == 0.0)
          hf_sel = {m for m in range(n_complete) if np.all(pt_tok_mask_np[0, 0, q_idx, m * 4 : (m + 1) * 4])}
        jax_sel = {int(idx) for idx in np.array(jax_blocks[0, q_idx]) if idx >= 0}
        self.assertEqual(hf_sel, jax_sel)
    np.testing.assert_allclose(np.array(jax_out), pt_out.detach().cpu().numpy(), rtol=1e-5, atol=1e-5)

  def test_indexer_packed_sequence_and_partial_block_handling(self):
    """Verifies packed-sequence isolation and partial block selection (block_topk < n_complete)."""
    b, s, emb_dim = 1, 28, 64
    # Document A = 1 on [0..7] (blocks 0, 1), Document B = 2 on [8..25], Padding = 0 on [26..27]
    seg_ids = np.zeros((b, s), dtype=np.int32)
    seg_ids[0, :8], seg_ids[0, 8:25] = 1, 2

    x = np.random.default_rng(123).standard_normal((b, s, emb_dim)).astype(np.float32)
    pos = np.tile(np.arange(s), (b, 1))

    # indexer_budget=8 gives block_topk = 8 // 4 = 2.
    # At query t=20, Document B has 3 candidate blocks: [8..11] (2), [12..15] (3), [16..19] (4).
    # Since block_topk = 2 < 3, top-k selection picks exactly 2 blocks from {2, 3, 4}.
    jax_attn = self._make_jax_qsa(emb_dim=emb_dim, rng_seed=1, token_budget=8)

    pt_out: Any = None
    pt_tok_mask_np: Any = None
    if _HAS_QWEN4_EXP:
      if torch is None or modeling_qwen4_exp is None or configuration_qwen4_exp is None:
        self.fail("transformers qwen4_exp reference modules are missing")
      pt_rope, pt_attn, _ = self._make_pt_and_jax(seed=1, token_budget=8)
      _copy_weights(pt_attn, jax_attn)

      if hasattr(modeling_qwen4_exp, "create_compression_mask"):
        pt_x_packed = torch.from_numpy(x[:, :25])
        pt_cos, pt_sin = pt_rope(pt_x_packed, torch.from_numpy(pos[:, :25]))
        cu_seq_lens = torch.tensor([0, 8, 25], dtype=torch.int32)
        pt_comp_mask = modeling_qwen4_exp.create_compression_mask(
            pt_attn.config, pt_x_packed, attention_mask=None, group_size=4, cu_seq_lens_q=cu_seq_lens
        )
        pt_out, _ = pt_attn(pt_x_packed, (pt_cos, pt_sin), attention_mask=pt_comp_mask)
        pt_tok_mask = pt_attn.indexer(pt_x_packed, (pt_cos, pt_sin), pt_comp_mask, None)
        pt_tok_mask_np = pt_tok_mask.detach().cpu().numpy()
      else:
        pt_cos, pt_sin = pt_rope(torch.from_numpy(x), torch.from_numpy(pos))
        same = (seg_ids[:, :, None] == seg_ids[:, None, :]) & (seg_ids[:, :, None] != 0)
        pt_valid = same & np.tril(np.ones((s, s), dtype=bool))[None, :, :]
        pt_float_mask = torch.where(
            torch.from_numpy(pt_valid[:, None, :, :]),
            torch.zeros((), dtype=torch.float32),
            torch.finfo(torch.float32).min,
        )
        pt_out, _ = pt_attn(torch.from_numpy(x), (pt_cos, pt_sin), attention_mask=pt_float_mask)
        pt_tok_mask = pt_attn.indexer(torch.from_numpy(x), (pt_cos, pt_sin), pt_float_mask, None)
        pt_tok_mask_arr = pt_tok_mask.detach().cpu().numpy()
        pt_tok_mask_np = pt_tok_mask_arr if pt_tok_mask_arr.dtype == np.bool_ else (pt_tok_mask_arr == 0.0)

    jax_out, jax_blocks = jax_attn(
        jnp.array(x), position_ids=jnp.array(pos), segment_ids=jnp.array(seg_ids), return_selected_blocks=True
    )
    cos, sin = jax_attn.rotary_emb(jnp.array(x), jnp.array(pos))
    tok_mask, _ = jax_attn.indexer(jnp.array(x), (cos, sin), segment_ids=jnp.array(seg_ids))
    tok_mask_np = np.array(tok_mask)[0, 0, 20]

    num_blocks = s // 4
    jax_active_blocks = {m for m in range(num_blocks) if np.all(tok_mask_np[m * 4 : (m + 1) * 4])}

    # Pure-JAX invariants:
    self.assertLen(jax_active_blocks, 2)
    self.assertTrue(jax_active_blocks.issubset({2, 3, 4}))
    self.assertNotIn(0, jax_active_blocks)
    self.assertNotIn(1, jax_active_blocks)
    self.assertFalse(np.any(tok_mask_np[:8]))  # Document A tokens NEVER visible
    self.assertTrue(tok_mask_np[20])  # Tail token visible
    self.assertFalse(np.any(tok_mask_np[21:]))  # Future tokens not visible
    selected_jax_blocks = {int(idx) + 2 for idx in np.array(jax_blocks[0, 20]) if idx >= 0}
    self.assertEqual(selected_jax_blocks, jax_active_blocks)

    if _HAS_QWEN4_EXP:
      if pt_tok_mask_np.ndim == 3:
        hf_active_blocks = {int(t) // 4 for t in pt_tok_mask_np[0, 20] if 8 <= int(t) < 20}
      else:
        hf_active_blocks = {m for m in range(num_blocks) if np.all(pt_tok_mask_np[0, 0, 20, m * 4 : (m + 1) * 4])}
      self.assertEqual(jax_active_blocks, hf_active_blocks)
      np.testing.assert_allclose(np.array(jax_out)[:, :25], pt_out[:, :25].detach().cpu().numpy(), rtol=1e-5, atol=1e-5)

  def test_attention_mask_folding_and_init_validations(self):
    """Verifies 2D mask folding equivalence, 4D mask rejection, and init validation raises."""
    b, s, emb_dim = 2, 16, 64
    x = np.random.default_rng(0).standard_normal((b, s, emb_dim)).astype(np.float32)
    pos = np.tile(np.arange(s), (b, 1))

    # 1. 2D mask folding equivalence
    mask_2d = np.ones((b, s), dtype=np.int32)
    mask_2d[0, 12:] = 0
    mask_2d[1, 14:] = 0

    jax_attn = self._make_jax_qsa(emb_dim=emb_dim, rng_seed=42)
    out_mask, blocks_mask = jax_attn(
        jnp.array(x), position_ids=jnp.array(pos), attention_mask=jnp.array(mask_2d), return_selected_blocks=True
    )
    folded_seg = (mask_2d != 0).astype(np.int32)
    out_seg, blocks_seg = jax_attn(
        jnp.array(x), position_ids=jnp.array(pos), segment_ids=jnp.array(folded_seg), return_selected_blocks=True
    )
    np.testing.assert_allclose(np.array(out_mask), np.array(out_seg), rtol=1e-6, atol=1e-6)
    np.testing.assert_array_equal(np.array(blocks_mask), np.array(blocks_seg))

    # 2. 4D mask rejection
    mask_4d = jnp.zeros((b, 1, s, s), dtype=jnp.float32)
    with self.assertRaises(ValueError):
      jax_attn(jnp.array(x), attention_mask=mask_4d)

    cos, sin = jax_attn.rotary_emb(jnp.array(x), jnp.array(pos))
    with self.assertRaises(ValueError):
      jax_attn.indexer(jnp.array(x), (cos, sin), attention_mask=mask_4d)

    # 3. Init validation raises
    # Qwen3_8RotaryEmbedding: length != 3 or sum != dim // 2
    with self.assertRaises(ValueError):
      modeling_qwen3_8_flash_next.Qwen3_8RotaryEmbedding(head_dim=32, mrope_section=(2, 2))
    with self.assertRaises(ValueError):
      modeling_qwen3_8_flash_next.Qwen3_8RotaryEmbedding(head_dim=32, mrope_section=(2, 2, 1))
    with self.assertRaises(ValueError):
      modeling_qwen3_8_flash_next.Qwen3_8RotaryEmbedding(head_dim=64, mrope_section=(11, 11, 10))

    # Qwen3_8QSAIndexer: index_kv_heads != 1, compress_ratio <= 0, token_budget < compress_ratio
    with self.assertRaises(ValueError):
      modeling_qwen3_8_flash_next.Qwen3_8QSAIndexer(index_kv_heads=2, rngs=nnx.Rngs(0))
    with self.assertRaises(ValueError):
      modeling_qwen3_8_flash_next.Qwen3_8QSAIndexer(compress_ratio=0, rngs=nnx.Rngs(0))
    with self.assertRaises(ValueError):
      modeling_qwen3_8_flash_next.Qwen3_8QSAIndexer(token_budget=2, compress_ratio=4, rngs=nnx.Rngs(0))

    # Qwen3_8SparseAttention: num_query_heads % num_kv_heads != 0
    with self.assertRaises(ValueError):
      modeling_qwen3_8_flash_next.Qwen3_8SparseAttention(num_query_heads=5, num_kv_heads=2, rngs=nnx.Rngs(0))

  def test_indexer_reshape_mask_mode_bit_exact_parity(self):
    """Verifies mask_mode='reshape' is bit-identical to 'gather' across budget and packing modes."""
    with self.assertRaises(ValueError):
      modeling_qwen3_8_flash_next.Qwen3_8QSAIndexer(mask_mode="invalid", rngs=nnx.Rngs(0))

    b, emb_dim = 2, 64
    rng = np.random.default_rng(7)
    rope = modeling_qwen3_8_flash_next.Qwen3_8RotaryEmbedding(32, 0.25, 10000.0, (2, 1, 1))

    # Case 1: s <= token_budget (unpacked and packed)
    s_short = 32
    x_short = jnp.array(rng.standard_normal((b, s_short, emb_dim), dtype=np.float32))
    pos_short = jnp.tile(jnp.arange(s_short), (b, 1))
    cos_s, sin_s = rope(x_short, pos_short)

    idx_gather_le = modeling_qwen3_8_flash_next.Qwen3_8QSAIndexer(
        emb_dim, 2, 1, 32, 64, 4, 1e-6, jnp.float32, jnp.float32, mask_mode="gather", rngs=nnx.Rngs(3)
    )
    idx_reshape_le = modeling_qwen3_8_flash_next.Qwen3_8QSAIndexer(
        emb_dim, 2, 1, 32, 64, 4, 1e-6, jnp.float32, jnp.float32, mask_mode="reshape", rngs=nnx.Rngs(3)
    )
    nnx.update(idx_reshape_le, nnx.state(idx_gather_le))

    seg_short = jnp.ones((b, s_short), dtype=jnp.int32).at[0, 16:28].set(2).at[0, 28:].set(0)
    mask_short = jnp.ones((b, s_short), dtype=jnp.int32).at[1, 24:].set(0)
    for seg_in, mask_in in ((None, None), (seg_short, None), (seg_short, mask_short)):
      m_g, b_g = idx_gather_le(x_short, (cos_s, sin_s), attention_mask=mask_in, segment_ids=seg_in)
      m_r, b_r = idx_reshape_le(x_short, (cos_s, sin_s), attention_mask=mask_in, segment_ids=seg_in)
      np.testing.assert_array_equal(np.array(m_r), np.array(m_g))
      np.testing.assert_array_equal(np.array(b_r), np.array(b_g))

    m_none, b_none = idx_reshape_le(x_short, (cos_s, sin_s), return_token_mask=False)
    self.assertIsNone(m_none)
    np.testing.assert_array_equal(np.array(b_none), np.array(idx_gather_le(x_short, (cos_s, sin_s))[1]))

    # Case 2: s > token_budget (unpacked non-multiple of compress_ratio, and packed fallback)
    s_long = 70
    x_long = jnp.array(rng.standard_normal((b, s_long, emb_dim), dtype=np.float32))
    pos_long = jnp.tile(jnp.arange(s_long), (b, 1))
    cos_l, sin_l = rope(x_long, pos_long)

    idx_gather_gt = modeling_qwen3_8_flash_next.Qwen3_8QSAIndexer(
        emb_dim, 2, 1, 32, 16, 4, 1e-6, jnp.float32, jnp.float32, mask_mode="gather", rngs=nnx.Rngs(5)
    )
    idx_reshape_gt = modeling_qwen3_8_flash_next.Qwen3_8QSAIndexer(
        emb_dim, 2, 1, 32, 16, 4, 1e-6, jnp.float32, jnp.float32, mask_mode="reshape", rngs=nnx.Rngs(5)
    )
    nnx.update(idx_reshape_gt, nnx.state(idx_gather_gt))

    m_g_unpacked, b_g_unpacked = idx_gather_gt(x_long, (cos_l, sin_l))
    m_r_unpacked, b_r_unpacked = idx_reshape_gt(x_long, (cos_l, sin_l))
    np.testing.assert_array_equal(np.array(m_r_unpacked), np.array(m_g_unpacked))
    np.testing.assert_array_equal(np.array(b_r_unpacked), np.array(b_g_unpacked))

    seg_long = jnp.ones((b, s_long), dtype=jnp.int32).at[0, 30:60].set(2).at[0, 60:].set(0)
    m_g_packed, b_g_packed = idx_gather_gt(x_long, (cos_l, sin_l), segment_ids=seg_long)
    m_r_packed, b_r_packed = idx_reshape_gt(x_long, (cos_l, sin_l), segment_ids=seg_long)
    np.testing.assert_array_equal(np.array(m_r_packed), np.array(m_g_packed))
    np.testing.assert_array_equal(np.array(b_r_packed), np.array(b_g_packed))

  def test_indexer_reshape_packed_multi_doc_parity(self):
    """Verifies gather-free packed reshape matches gather bit-identically at S=64 and S=512 with >=3 unequal docs."""
    b, emb_dim = 2, 64
    rng = np.random.default_rng(29)
    rope = modeling_qwen3_8_flash_next.Qwen3_8RotaryEmbedding(32, 0.25, 10000.0, (2, 1, 1))

    for s, budget, doc_splits_b0, doc_splits_b1 in (
        (64, 16, (0, 17, 39, 58), (0, 11, 29, 53, 64)),
        (512, 64, (0, 93, 247, 419, 490), (0, 130, 311, 477, 512)),
    ):
      with self.subTest(seq_len=s, token_budget=budget):
        x = jnp.array(rng.standard_normal((b, s, emb_dim), dtype=np.float32))
        pos = jnp.tile(jnp.arange(s), (b, 1))
        cos, sin = rope(x, pos)

        seg_np = np.zeros((b, s), dtype=np.int32)
        for doc_id, (start, end) in enumerate(zip(doc_splits_b0[:-1], doc_splits_b0[1:]), start=1):
          seg_np[0, start:end] = doc_id
        for doc_id, (start, end) in enumerate(zip(doc_splits_b1[:-1], doc_splits_b1[1:]), start=1):
          seg_np[1, start:end] = doc_id
        seg = jnp.array(seg_np)
        attn_mask = (seg != 0).astype(jnp.int32)

        idx_gather = modeling_qwen3_8_flash_next.Qwen3_8QSAIndexer(
            emb_dim, 2, 1, 32, budget, 4, 1e-6, jnp.float32, jnp.float32, mask_mode="gather", rngs=nnx.Rngs(31)
        )
        idx_reshape = modeling_qwen3_8_flash_next.Qwen3_8QSAIndexer(
            emb_dim, 2, 1, 32, budget, 4, 1e-6, jnp.float32, jnp.float32, mask_mode="reshape", rngs=nnx.Rngs(31)
        )
        nnx.update(idx_reshape, nnx.state(idx_gather))

        for mask_in in (None, attn_mask):
          m_g, b_g = idx_gather(x, (cos, sin), attention_mask=mask_in, segment_ids=seg)
          m_r, b_r = idx_reshape(x, (cos, sin), attention_mask=mask_in, segment_ids=seg)
          np.testing.assert_array_equal(np.array(m_r), np.array(m_g))
          np.testing.assert_array_equal(np.array(b_r), np.array(b_g))

  def test_flash_attention_kernel_parity_and_validation(self):
    """Verifies attention_kernel='flash' matches 'dense' for both s <= token_budget and s > token_budget."""
    with self.assertRaises(ValueError):
      modeling_qwen3_8_flash_next.Qwen3_8SparseAttention(attention_kernel="invalid", rngs=nnx.Rngs(0))

    b, s, emb_dim = 2, 32, 64
    args_64 = (emb_dim, 4, 2, 32, 0.25, 10000.0, (2, 1, 1), 2, 1, 32, 64, 4, 1e-6, jnp.float32, jnp.float32)
    dense_attn = modeling_qwen3_8_flash_next.Qwen3_8SparseAttention(*args_64, attention_kernel="dense", rngs=nnx.Rngs(11))
    flash_attn = modeling_qwen3_8_flash_next.Qwen3_8SparseAttention(
        *args_64, indexer_mask_mode="reshape", attention_kernel="flash", rngs=nnx.Rngs(11)
    )
    nnx.update(flash_attn, nnx.state(dense_attn))

    rng = np.random.default_rng(19)
    x = jnp.array(rng.standard_normal((b, s, emb_dim), dtype=np.float32))
    pos = jnp.tile(jnp.arange(s), (b, 1))
    mask_2d = jnp.ones((b, s), dtype=jnp.int32).at[0, 26:].set(0).at[1, 29:].set(0)
    seg_2d = jnp.ones((b, s), dtype=jnp.int32).at[0, 12:24].set(2).at[0, 24:].set(0).at[1, 20:].set(2)

    # Forward (with selected blocks) and backward run as one jitted program per module and case; eager dispatch
    # compiles every primitive of the indexer and attention separately.
    @nnx.jit
    def fwd_and_grad(
        mod: modeling_qwen3_8_flash_next.Qwen3_8SparseAttention,
        inp: jax.Array,
        mask_in: jax.Array | None,
        seg_in: jax.Array | None,
        valid: jax.Array,
    ):
      out, blk = mod(inp, position_ids=pos, attention_mask=mask_in, segment_ids=seg_in, return_selected_blocks=True)

      def loss_fn(m: modeling_qwen3_8_flash_next.Qwen3_8SparseAttention, i: jax.Array) -> jax.Array:
        o = m(i, position_ids=pos, attention_mask=mask_in, segment_ids=seg_in)
        assert isinstance(o, jax.Array)
        return jnp.sum(jnp.where(valid[:, :, None], o, 0.0) * jnp.arange(1, emb_dim + 1, dtype=jnp.float32))

      _, (grads, dx) = nnx.value_and_grad(loss_fn, argnums=(0, 1))(mod, inp)
      return out, blk, grads, dx

    for case_name, mask_in, seg_in in (
        ("unpacked", None, None),
        ("mask_2d", mask_2d, None),
        ("packed_seg", None, seg_2d),
    ):
      with self.subTest(case_name=case_name):
        # Padding positions attend to nothing under flash; only non-padding outputs must match dense.
        valid = jnp.ones((b, s), dtype=bool)
        if mask_in is not None:
          valid &= mask_in != 0
        if seg_in is not None:
          valid &= seg_in != 0
        out_d, blk_d, grads_d, dx_d = fwd_and_grad(dense_attn, x, mask_in, seg_in, valid)
        out_f, blk_f, grads_f, dx_f = fwd_and_grad(flash_attn, x, mask_in, seg_in, valid)
        np.testing.assert_array_equal(np.array(blk_f), np.array(blk_d))
        self.assertTrue(np.all(np.isfinite(np.array(out_f))))
        np.testing.assert_allclose(
            np.array(out_f)[np.array(valid)], np.array(out_d)[np.array(valid)], rtol=1e-4, atol=1e-4
        )
        self.assertTrue(np.all(np.isfinite(np.array(dx_f))))
        _assert_allclose_to_scale(dx_f, dx_d)
        _assert_allclose_to_scale(grads_f.q_proj.kernel[...], grads_d.q_proj.kernel[...])

  def _check_flash_block_sparse_dispatch_parity(self, dt: Any, rng_seed: int, packed_only: bool | None = None) -> None:
    """Verifies `s > token_budget` block-sparse flash attention forward/backward parity against dense."""
    b, s_long, emb_dim, budget_short = 2, 48, 64, 16
    rng = np.random.default_rng(rng_seed)
    pos_long = jnp.tile(jnp.arange(s_long, dtype=jnp.int32), (b, 1))
    args_long = (emb_dim, 4, 2, 32, 0.25, 10000.0, (2, 1, 1), 2, 1, 32, budget_short, 4, 1e-6, dt, jnp.float32)
    dense_long = modeling_qwen3_8_flash_next.Qwen3_8SparseAttention(
        *args_long, attention_kernel="dense", rngs=nnx.Rngs(23)
    )
    flash_long = modeling_qwen3_8_flash_next.Qwen3_8SparseAttention(
        *args_long, indexer_mask_mode="reshape", attention_kernel="flash", rngs=nnx.Rngs(23)
    )
    nnx.update(flash_long, nnx.state(dense_long))

    x_long = jnp.array(rng.standard_normal((b, s_long, emb_dim), dtype=np.float32), dtype=dt)
    mask_long = jnp.ones((b, s_long), dtype=jnp.int32).at[0, 40:].set(0).at[1, 44:].set(0)
    seg_long = jnp.ones((b, s_long), dtype=jnp.int32).at[0, 18:36].set(2).at[0, 36:].set(0).at[1, 22:].set(2)
    all_cases = (
        ("unpacked", None, None),
        ("mask_2d", mask_long, None),
        ("packed_seg", None, seg_long),
        ("both_mask_and_seg", mask_long, seg_long),
    )
    cases = all_cases if packed_only is None else (all_cases[2:] if packed_only else all_cases[:2])

    for case_name, mask_in, seg_in in cases:
      with self.subTest(mode="block_sparse", dtype=str(dt), case_name=case_name):
        valid_l = jnp.ones((b, s_long), dtype=bool)
        if mask_in is not None:
          valid_l &= mask_in != 0
        if seg_in is not None:
          valid_l &= seg_in != 0
        out_d, blk_d = dense_long(
            x_long, position_ids=pos_long, attention_mask=mask_in, segment_ids=seg_in, return_selected_blocks=True
        )
        out_f, blk_f = flash_long(
            x_long, position_ids=pos_long, attention_mask=mask_in, segment_ids=seg_in, return_selected_blocks=True
        )
        np.testing.assert_array_equal(np.array(blk_f), np.array(blk_d))
        self.assertTrue(np.all(np.isfinite(np.array(out_f, dtype=np.float32))))
        if dt == jnp.float32:
          np.testing.assert_allclose(
              np.array(out_f)[np.array(valid_l)], np.array(out_d)[np.array(valid_l)], rtol=1e-4, atol=1e-4
          )
        else:
          _assert_allclose_to_scale(
              jnp.where(valid_l[:, :, None], out_f, 0.0),
              jnp.where(valid_l[:, :, None], out_d, 0.0),
              rtol=2e-2,
              atol_scale=2e-2,
          )

        def loss_long(
            mod: modeling_qwen3_8_flash_next.Qwen3_8SparseAttention,
            inp: jax.Array,
            mask_in: jax.Array | None = mask_in,
            seg_in: jax.Array | None = seg_in,
            valid_l: jax.Array = valid_l,
        ) -> jax.Array:
          out = mod(inp, position_ids=pos_long, attention_mask=mask_in, segment_ids=seg_in)
          assert isinstance(out, jax.Array)
          w_out = jnp.arange(1, emb_dim + 1, dtype=jnp.float32) / float(emb_dim)
          return jnp.sum(jnp.where(valid_l[:, :, None], out.astype(jnp.float32), 0.0) * w_out)

        _, (grads_d, dx_d) = nnx.value_and_grad(loss_long, argnums=(0, 1))(dense_long, x_long)
        _, (grads_f, dx_f) = nnx.value_and_grad(loss_long, argnums=(0, 1))(flash_long, x_long)
        self.assertTrue(np.all(np.isfinite(np.array(dx_f, dtype=np.float32))))
        tol = 1e-4 if dt == jnp.float32 else 2.5e-2
        _assert_allclose_to_scale(dx_f, dx_d, rtol=tol, atol_scale=tol)
        _assert_allclose_to_scale(grads_f.q_proj.kernel[...], grads_d.q_proj.kernel[...], rtol=tol, atol_scale=tol)
        _assert_allclose_to_scale(grads_f.k_proj.kernel[...], grads_d.k_proj.kernel[...], rtol=tol, atol_scale=tol)
        _assert_allclose_to_scale(grads_f.v_proj.kernel[...], grads_d.v_proj.kernel[...], rtol=tol, atol_scale=tol)

  def test_flash_block_sparse_attention_dispatch_parity_fp32(self):
    """Verifies `s > token_budget` block-sparse flash attention fp32 parity against dense."""
    self._check_flash_block_sparse_dispatch_parity(jnp.float32, rng_seed=29)

  def test_flash_block_sparse_attention_dispatch_parity_bf16_unpacked(self):
    """Verifies `s > token_budget` block-sparse flash attention bf16 unpacked and 2D-masked parity."""
    self._check_flash_block_sparse_dispatch_parity(jnp.bfloat16, rng_seed=31, packed_only=False)

  def test_flash_block_sparse_attention_dispatch_parity_bf16_packed(self):
    """Verifies `s > token_budget` block-sparse flash attention bf16 packed-segment parity."""
    self._check_flash_block_sparse_dispatch_parity(jnp.bfloat16, rng_seed=31, packed_only=True)

  def _check_qsa_nondivisible_or_multiword_case(
      self, *, s_case: int, budget_case: int, bq_case: int, bkv_case: int, rng_seed: int
  ) -> None:
    """Verifies block-sparse flash parity against dense and corrupt-index negative control."""
    rng = np.random.default_rng(rng_seed)
    b, emb_dim = 2, 64
    args_c = (emb_dim, 4, 2, 32, 0.25, 10000.0, (2, 1, 1), 2, 1, 32, budget_case, 4, 1e-6, jnp.float32, jnp.float32)
    dense_c = modeling_qwen3_8_flash_next.Qwen3_8SparseAttention(*args_c, attention_kernel="dense", rngs=nnx.Rngs(31))
    flash_c = modeling_qwen3_8_flash_next.Qwen3_8SparseAttention(*args_c, attention_kernel="flash", rngs=nnx.Rngs(31))
    nnx.update(flash_c, nnx.state(dense_c))
    x_c = jnp.array(rng.standard_normal((b, s_case, emb_dim), dtype=np.float32))
    pos_c = jnp.tile(jnp.arange(s_case, dtype=jnp.int32), (b, 1))
    out_d, blk_d = dense_c(x_c, position_ids=pos_c, return_selected_blocks=True)
    out_f, blk_f = flash_c(x_c, position_ids=pos_c, return_selected_blocks=True)
    np.testing.assert_array_equal(np.array(blk_f), np.array(blk_d))
    np.testing.assert_allclose(np.array(out_f), np.array(out_d), rtol=1e-4, atol=1e-4)

    cos_c, sin_c = flash_c.rotary_emb(x_c, pos_c)
    q_gate = flash_c.q_proj(x_c).reshape(b, s_case, 4, 64)
    q_st = flash_c.q_norm(q_gate[..., :32])
    k_st = flash_c.k_norm(flash_c.k_proj(x_c).reshape(b, s_case, 2, 32))
    v_st = flash_c.v_proj(x_c).reshape(b, s_case, 2, 32)
    q_st, k_st = modeling_qwen3_8_flash_next.apply_rotary_pos_emb(q_st, k_st, cos=cos_c, sin=sin_c, unsqueeze_dim=2)
    ctx_good = flash_c.flash_block_sparse_attention(q_st, k_st, v_st, blk_f, block_q=bq_case, block_kv=bkv_case)
    blk_corrupt = jnp.full_like(blk_f, -1)
    ctx_corrupt = flash_c.flash_block_sparse_attention(q_st, k_st, v_st, blk_corrupt, block_q=bq_case, block_kv=bkv_case)
    self.assertGreater(float(jnp.max(jnp.abs(ctx_good - ctx_corrupt))), 0.05)

  def test_qsa_flash_block_sparse_tail_packing_sharding_and_negative_controls(self):
    """Verifies 32-bit bitmap packing with duplicate/-1 slots and non-multiple-of-c tail block (`s=70`)."""
    rng = np.random.default_rng(41)
    b, s, topk, num_blocks, num_words = 2, 16, 12, 80, 3
    raw_idx = rng.integers(-2, num_blocks, size=(b, s, topk), dtype=np.int32)
    raw_idx[:, :, -2:] = raw_idx[:, :, :2]
    sel_idx = jnp.array(raw_idx, dtype=jnp.int32)
    packed = modeling_qwen3_8_flash_next.pack_qsa_block_mask_32bit(sel_idx, num_words)
    self.assertEqual(packed.shape, (b, s, num_words))
    self.assertEqual(packed.dtype, jnp.uint32)
    bits = ((packed[:, :, :, None] >> jnp.arange(32, dtype=jnp.uint32)) & jnp.uint32(1)) != 0
    unpacked_bool = bits.reshape(b, s, num_words * 32)[:, :, :num_blocks]
    m_local = jnp.arange(num_blocks, dtype=jnp.int32)[None, None, :]
    ref_bool = jnp.any((sel_idx[:, :, :, None] == m_local) & (sel_idx[:, :, :, None] >= 0), axis=2)
    np.testing.assert_array_equal(np.array(unpacked_bool), np.array(ref_bool))
    self._check_qsa_nondivisible_or_multiword_case(s_case=70, budget_case=20, bq_case=20, bkv_case=20, rng_seed=41)

  def test_qsa_flash_block_sparse_multiword_s256_and_corrupt_control(self):
    """Verifies multi-word `fast_unpacked` slice (`s=256, b_kv=128`) and corrupt-index negative control."""
    self._check_qsa_nondivisible_or_multiword_case(s_case=256, budget_case=64, bq_case=64, bkv_case=128, rng_seed=42)

  def test_qsa_flash_block_sparse_packed_2doc_isolation(self):
    """Verifies packed 2-doc output and gradients match concatenated per-doc runs and leak without `segment_ids`."""
    rng = np.random.default_rng(43)
    emb_dim, len1, len2 = 64, 28, 24
    args_p = (emb_dim, 4, 2, 32, 0.25, 10000.0, (2, 1, 1), 2, 1, 32, 16, 4, 1e-6, jnp.float32, jnp.float32)
    flash_p = modeling_qwen3_8_flash_next.Qwen3_8SparseAttention(*args_p, attention_kernel="flash", rngs=nnx.Rngs(53))
    x1 = jnp.array(rng.standard_normal((1, len1, emb_dim), dtype=np.float32))
    x2 = jnp.array(rng.standard_normal((1, len2, emb_dim), dtype=np.float32))
    x_pack = jnp.concatenate([x1, x2], axis=1)
    pos1 = jnp.arange(len1, dtype=jnp.int32)[None, :]
    pos2 = jnp.arange(len2, dtype=jnp.int32)[None, :]
    pos_pack = jnp.concatenate([pos1, pos2], axis=1)
    seg_pack = jnp.concatenate([jnp.ones((1, len1), dtype=jnp.int32), jnp.full((1, len2), 2, dtype=jnp.int32)], axis=1)
    w_probe = jnp.arange(1, emb_dim + 1, dtype=jnp.float32) / float(emb_dim)

    def packed_loss(
        mod: modeling_qwen3_8_flash_next.Qwen3_8SparseAttention, inp: jax.Array
    ) -> tuple[jax.Array, jax.Array]:
      out = mod(inp, position_ids=pos_pack, segment_ids=seg_pack)
      assert isinstance(out, jax.Array)
      return jnp.sum(out * w_probe), out

    def unpacked_loss(
        mod: modeling_qwen3_8_flash_next.Qwen3_8SparseAttention, inp1: jax.Array, inp2: jax.Array
    ) -> tuple[jax.Array, jax.Array]:
      out1 = mod(inp1, position_ids=pos1)
      out2 = mod(inp2, position_ids=pos2)
      assert isinstance(out1, jax.Array) and isinstance(out2, jax.Array)
      out_cat = jnp.concatenate([out1, out2], axis=1)
      return jnp.sum(out_cat * w_probe), out_cat

    (_, out_pack), (g_pack, dx_pack) = nnx.value_and_grad(packed_loss, argnums=(0, 1), has_aux=True)(flash_p, x_pack)
    (_, out_cat), (g_cat, dx1, dx2) = nnx.value_and_grad(unpacked_loss, argnums=(0, 1, 2), has_aux=True)(flash_p, x1, x2)
    dx_cat = jnp.concatenate([dx1, dx2], axis=1)
    np.testing.assert_allclose(np.array(out_pack), np.array(out_cat), rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(np.array(dx_pack), np.array(dx_cat), rtol=1e-4, atol=1e-4)
    _assert_allclose_to_scale(g_pack.q_proj.kernel[...], g_cat.q_proj.kernel[...])

    out_leaked = flash_p(x_pack, position_ids=pos_pack, segment_ids=None)
    assert isinstance(out_leaked, jax.Array)
    self.assertGreater(float(jnp.max(jnp.abs(out_leaked[:, len1:, :] - out_cat[:, len1:, :]))), 0.05)

  def test_qsa_indexer_token_mask_free_parity_and_jaxpr(self):
    """Verifies `Qwen3_8QSAIndexer(return_token_mask=False)` bit-exact parity and zero `bool[B, S, S]` allocation."""
    rng = np.random.default_rng(45)
    emb_dim, b_ix, s_ix = 64, 2, 48
    args_p = (emb_dim, 4, 2, 32, 0.25, 10000.0, (2, 1, 1), 2, 1, 32, 16, 4, 1e-6, jnp.float32, jnp.float32)
    flash_p = modeling_qwen3_8_flash_next.Qwen3_8SparseAttention(*args_p, attention_kernel="flash", rngs=nnx.Rngs(53))
    x_ix = jnp.array(rng.standard_normal((b_ix, s_ix, emb_dim), dtype=np.float32))
    pos_ix = jnp.tile(jnp.arange(s_ix, dtype=jnp.int32), (b_ix, 1))
    cos_ix, sin_ix = flash_p.rotary_emb(x_ix, pos_ix)
    mask_ix = jnp.ones((b_ix, s_ix), dtype=jnp.int32).at[0, 38:].set(0).at[1, :6].set(0)
    seg_ix = jnp.ones((b_ix, s_ix), dtype=jnp.int32).at[:, 20:36].set(2).at[:, 36:].set(3)
    for m_in, s_in in ((None, None), (mask_ix, None), (None, seg_ix), (mask_ix, seg_ix)):
      tmask_t, blk_t = flash_p.indexer(
          x_ix, (cos_ix, sin_ix), attention_mask=m_in, segment_ids=s_in, return_token_mask=True
      )
      tmask_f, blk_f = flash_p.indexer(
          x_ix, (cos_ix, sin_ix), attention_mask=m_in, segment_ids=s_in, return_token_mask=False
      )
      self.assertIsNotNone(tmask_t)
      self.assertIsNone(tmask_f)
      np.testing.assert_array_equal(np.array(blk_f), np.array(blk_t))
    ix_jaxpr = str(
        jax.make_jaxpr(
            lambda x_i, m_i, s_i: flash_p.indexer(
                x_i, (cos_ix, sin_ix), attention_mask=m_i, segment_ids=s_i, return_token_mask=False
            )[1]
        )(x_ix, mask_ix, seg_ix)
    )
    self.assertNotIn("bool[2,48,48]", ix_jaxpr)

  def test_qsa_flash_block_sparse_outer_scan_remat_no_branch_residuals(self):
    """Verifies outer `lax.scan` + custom remat policies never stack 6D/7D branch residuals or dense masks."""
    rng = np.random.default_rng(47)
    emb_dim, b_rm, s_rm = 64, 2, 48
    pos_rm = jnp.tile(jnp.arange(s_rm, dtype=jnp.int32), (b_rm, 1))
    seg_rm = jnp.ones((b_rm, s_rm), dtype=jnp.int32).at[:, 24:].set(2)
    args_rm = (emb_dim, 4, 2, 32, 0.25, 10000.0, (2, 1, 1), 2, 1, 32, 16, 4, 1e-6, jnp.float32, jnp.float32)
    flash_rm = modeling_qwen3_8_flash_next.Qwen3_8SparseAttention(*args_rm, attention_kernel="flash", rngs=nnx.Rngs(73))
    gd_rm, params_rm, rest_rm = nnx.split(flash_rm, nnx.Param, ...)
    stacked_params = jax.tree.map(lambda p: jnp.stack([p, p], axis=0), params_rm)
    x_rm = jnp.array(rng.standard_normal((b_rm, s_rm, emb_dim), dtype=np.float32))

    for pol in (
        jax.checkpoint_policies.save_only_these_names("query_proj"),
        jax.checkpoint_policies.nothing_saveable,
        jax.checkpoint_policies.everything_saveable,
    ):

      def scanned_loss(
          h_in: jax.Array,
          sp_in: Any,
          pol_fn: Any = pol,
      ) -> jax.Array:
        def body_fn(carry: jax.Array, p_slice: Any) -> tuple[jax.Array, None]:
          @functools.partial(jax.checkpoint, policy=pol_fn, prevent_cse=True)
          def _step(c_in: jax.Array, ps: Any) -> jax.Array:
            mod = nnx.merge(gd_rm, ps, rest_rm)
            out = mod(c_in, position_ids=pos_rm, segment_ids=seg_rm)
            assert isinstance(out, jax.Array)
            return c_in + out

          return _step(carry, p_slice), None

        h_out, _ = jax.lax.scan(body_fn, h_in, sp_in)
        return jnp.sum(h_out)

      jaxpr_str = str(jax.make_jaxpr(jax.grad(scanned_loss, argnums=(0, 1)))(x_rm, stacked_params))
      for forbidden in (
          "f32[3,3,",
          "f32[4,4,",
          "f32[3,2,12,2,2,12]",
          "f32[4,2,16,2,2,16]",
          "f32[2,4,48,48]",
          "bool[2,48,48]",
      ):
        self.assertNotIn(forbidden, jaxpr_str)

  def test_qsa_flash_block_sparse_4device_sharded_parity(self):
    """Verifies 4-device CPU sharded parity (data=2, tensor=2) and TP head sharding for s > token_budget."""
    if len(jax.devices()) < 4:
      self.skipTest("Requires >= 4 JAX devices")
    rng = np.random.default_rng(61)
    emb_dim = 64
    mesh = jax.sharding.Mesh(np.array(jax.devices()[:4]).reshape(2, 2), ("data", "tensor"))
    P = jax.sharding.PartitionSpec

    def ns(spec: jax.sharding.PartitionSpec) -> jax.sharding.NamedSharding:
      return jax.sharding.NamedSharding(mesh, spec)

    b_sh, s_sh = 2, 48
    args_sh = (emb_dim, 4, 2, 32, 0.25, 10000.0, (2, 1, 1), 2, 1, 32, 16, 4, 1e-6, jnp.float32, jnp.float32)
    x_np = rng.standard_normal((b_sh, s_sh, emb_dim), dtype=np.float32)
    with jax.set_mesh(mesh), nnx.use_eager_sharding(True):
      dense_sh = modeling_qwen3_8_flash_next.Qwen3_8SparseAttention(*args_sh, attention_kernel="dense", rngs=nnx.Rngs(61))
      flash_sh = modeling_qwen3_8_flash_next.Qwen3_8SparseAttention(*args_sh, attention_kernel="flash", rngs=nnx.Rngs(61))
      nnx.update(flash_sh, nnx.state(dense_sh))
      m3_sharding.end_eager_placement(dense_sh)
      m3_sharding.end_eager_placement(flash_sh)
    with jax.set_mesh(mesh):
      w_probe = jax.device_put(jnp.arange(1, emb_dim + 1, dtype=jnp.float32) / float(emb_dim), ns(P(None)))
      x_sh = jax.device_put(jnp.asarray(x_np), ns(P("data", None, None)))
      pos_sh = jax.device_put(jnp.tile(jnp.arange(s_sh, dtype=jnp.int32), (b_sh, 1)), ns(P("data", None)))
      seg_sh = jax.device_put(jnp.ones((b_sh, s_sh), dtype=jnp.int32).at[:, 24:].set(2), ns(P("data", None)))
      out_sh_d = dense_sh(x_sh, position_ids=pos_sh, segment_ids=seg_sh)
      out_sh_f = flash_sh(x_sh, position_ids=pos_sh, segment_ids=seg_sh)
      np.testing.assert_allclose(np.array(out_sh_f), np.array(out_sh_d), rtol=1e-4, atol=1e-4)

      def sh_loss(
          mod: modeling_qwen3_8_flash_next.Qwen3_8SparseAttention,
          inp: jax.Array,
      ) -> jax.Array:
        out = mod(inp, position_ids=pos_sh, segment_ids=seg_sh)
        assert isinstance(out, jax.Array)
        return jnp.sum(out * w_probe)

      sh_grad_fn = nnx.jit(nnx.value_and_grad(sh_loss, argnums=(0, 1)))
      _, (g_sh_d, dx_sh_d) = sh_grad_fn(dense_sh, x_sh)
      _, (g_sh_f, dx_sh_f) = sh_grad_fn(flash_sh, x_sh)
      np.testing.assert_allclose(np.array(dx_sh_f), np.array(dx_sh_d), rtol=1e-4, atol=1e-4)
      _assert_allclose_to_scale(g_sh_f.q_proj.kernel[...], g_sh_d.q_proj.kernel[...])

      # Verify TP head sharding (h_kv=2 -> 1 per TP rank on tensor=2) inside flash_block_sparse_attention HLO.
      q_sh = jax.device_put(jnp.ones((b_sh, s_sh, 4, 32), dtype=jnp.float32), ns(P("data", None, "tensor", None)))
      k_sh = jax.device_put(jnp.ones((b_sh, s_sh, 2, 32), dtype=jnp.float32), ns(P("data", None, "tensor", None)))
      v_sh = jax.device_put(jnp.ones((b_sh, s_sh, 2, 32), dtype=jnp.float32), ns(P("data", None, "tensor", None)))
      blk_sh = jax.device_put(jnp.zeros((b_sh, s_sh, 4), dtype=jnp.int32), ns(P("data", None, None)))
      hlo_tp = (
          jax.jit(
              lambda q_i, k_i, v_i, b_i: jnp.sum(
                  jax.grad(
                      lambda qq, kk, vv: jnp.sum(
                          flash_sh.flash_block_sparse_attention(qq, kk, vv, b_i, block_q=16, block_kv=16)
                      ),
                      argnums=(0, 1, 2),
                  )(q_i, k_i, v_i)[0]
              )
          )
          .lower(q_sh, k_sh, v_sh, blk_sh)
          .compile()
          .as_text()
          or ""
      )
      self.assertIn("f32[1,16,1,2,16]", hlo_tp)
      self.assertNotIn("f32[1,16,2,2,16]", hlo_tp)
      self.assertNotRegex(hlo_tp, r"\ball-to-all(?:-start)?\(")

  def test_qsa_flash_block_sparse_sequence_sharding_and_custom_strategy(self):
    """Verifies flash_block_sparse_attention preserves length_axes sharding and respects custom Sharding."""
    if len(jax.devices()) < 4:
      self.skipTest("Requires 4 devices.")
    rng = np.random.default_rng(1309)
    b, s, h_q, d = 2, 64, 4, 32
    q_np = rng.standard_normal((b, s, h_q, d), dtype=np.float32)
    k_np = rng.standard_normal((b, s, 2, d), dtype=np.float32)
    v_np = rng.standard_normal((b, s, 2, d), dtype=np.float32)
    blk_np = rng.integers(0, s // 4, size=(b, s, 4), dtype=np.int32)
    seg_np = np.ones((b, s), dtype=np.int32)
    seg_np[:, 40:] = 2
    w_out = jnp.array(rng.standard_normal((b, s, h_q * d), dtype=np.float32))

    mod_default = modeling_qwen3_8_flash_next.Qwen3_8SparseAttention(
        emb_dim=64,
        num_query_heads=h_q,
        num_kv_heads=2,
        head_dim=d,
        mrope_section=(2, 1, 1),
        index_n_heads=2,
        index_kv_heads=1,
        index_head_dim=16,
        token_budget=16,
        compress_ratio=4,
        dtype=jnp.float32,
        weight_dtype=jnp.float32,
        attention_kernel="flash",
        rngs=nnx.Rngs(params=0),
    )

    def unsharded_loss(q_i, k_i, v_i, seg_i):
      out = mod_default.flash_block_sparse_attention(
          q_i, k_i, v_i, jnp.asarray(blk_np), segment_ids=seg_i, block_q=16, block_kv=16
      )
      return jnp.sum(out * w_out)

    q_ref, k_ref, v_ref = jnp.asarray(q_np), jnp.asarray(k_np), jnp.asarray(v_np)
    seg_ref = jnp.asarray(seg_np)
    loss_ref, (dq_ref, dk_ref, dv_ref) = jax.jit(jax.value_and_grad(unsharded_loss, argnums=(0, 1, 2)))(
        q_ref, k_ref, v_ref, seg_ref
    )

    # 1. Context + Tensor (2, 2) mesh: query & packed bitmap stay sharded on `context` (0 query all-gathers)
    #    and also handles GQA head repetition when head_shards (2) > num_kv_heads (1).
    P = jax.sharding.PartitionSpec
    mesh_ct = jax.sharding.Mesh(np.array(jax.devices()[:4]).reshape(2, 2), ("context", "tensor"))

    def ns_ct(spec):
      return jax.sharding.NamedSharding(mesh_ct, spec)

    with jax.set_mesh(mesh_ct):
      mod_ct = modeling_qwen3_8_flash_next.Qwen3_8SparseAttention(
          emb_dim=64,
          num_query_heads=h_q,
          num_kv_heads=2,
          head_dim=d,
          mrope_section=(2, 1, 1),
          index_n_heads=2,
          index_kv_heads=1,
          index_head_dim=16,
          token_budget=16,
          compress_ratio=4,
          dtype=jnp.float32,
          weight_dtype=jnp.float32,
          attention_kernel="flash",
          rngs=nnx.Rngs(params=0),
      )
      m3_sharding.end_eager_placement(mod_ct)
      q_ct = jax.device_put(q_np, ns_ct(P(None, "context", "tensor", None)))
      k_ct = jax.device_put(k_np, ns_ct(P(None, None, "tensor", None)))
      v_ct = jax.device_put(v_np, ns_ct(P(None, None, "tensor", None)))
      blk_ct = jax.device_put(blk_np, ns_ct(P(None, "context", None)))
      seg_ct = jax.device_put(seg_np, ns_ct(P(None, "context")))

      w_ct = jax.device_put(np.asarray(w_out), ns_ct(P(None, "context", None)))
      loss_ct, (dq_ct, dk_ct, dv_ct) = jax.jit(
          jax.value_and_grad(
              lambda qq, kk, vv: jnp.sum(
                  mod_ct.flash_block_sparse_attention(qq, kk, vv, blk_ct, segment_ids=seg_ct, block_q=16, block_kv=16)
                  * w_ct
              ),
              argnums=(0, 1, 2),
          )
      )(q_ct, k_ct, v_ct)
      np.testing.assert_allclose(float(loss_ct), float(loss_ref), rtol=1e-4, atol=1e-4)
      np.testing.assert_allclose(np.asarray(dq_ct), np.asarray(dq_ref), rtol=1e-4, atol=1e-4)
      np.testing.assert_allclose(np.asarray(dk_ct), np.asarray(dk_ref), rtol=1e-4, atol=1e-4)
      np.testing.assert_allclose(np.asarray(dv_ct), np.asarray(dv_ref), rtol=1e-4, atol=1e-4)

      # Unpacked forward HLO with pre-replicated KV has zero all-gathers (positive control: forcing None on Q emits one).
      fwd_hlo = (
          jax.jit(lambda qq, kk, vv, bb: mod_ct.flash_block_sparse_attention(qq, kk, vv, bb, block_q=16, block_kv=16))
          .lower(q_ct, k_ct, v_ct, blk_ct)
          .compile()
          .as_text()
          or ""
      )
      pos_hlo = (
          jax.jit(lambda qq: jnp.sum(jax.lax.with_sharding_constraint(qq, P(None, None, "tensor", None))))
          .lower(q_ct)
          .compile()
          .as_text()
          or ""
      )
      self.assertRegex(pos_hlo, r"\ball-gather(?:-start)?\(")
      self.assertNotRegex(fwd_hlo, r"\ball-gather(?:-start)?\(")
      # Each context shard only holds 2 local Q tiles (32 tokens = 2 * 16), never all 4 Q tiles.
      self.assertIn("f32[2,2,16,1,2,32]", fwd_hlo)
      self.assertNotIn("f32[4,2,16,1,2,32]", fwd_hlo)

      # Eager call on SingleDeviceSharding inputs inside `with jax.set_mesh` also succeeds cleanly.
      out_eager = mod_ct.flash_block_sparse_attention(q_ref, k_ref, v_ref, jnp.asarray(blk_np), block_q=16, block_kv=16)
      self.assertEqual(out_eager.shape, (b, s, h_q * d))

    # GQA head repetition when head_shards (2) > num_kv_heads (1), compared against unsharded reference.
    k1_ref, v1_ref = k_ref[:, :, :1, :], v_ref[:, :, :1, :]
    l1_ref, (dq1_ref, dk1_ref, dv1_ref) = jax.jit(
        jax.value_and_grad(
            lambda qq, kk, vv: jnp.sum(
                mod_default.flash_block_sparse_attention(qq, kk, vv, jnp.asarray(blk_np), block_q=16, block_kv=16) * w_out
            ),
            argnums=(0, 1, 2),
        )
    )(q_ref, k1_ref, v1_ref)
    with jax.set_mesh(mesh_ct):
      k1_ct = jax.device_put(k1_np := k_np[:, :, :1, :], ns_ct(P(None, None, None, None)))
      v1_ct = jax.device_put(v_np[:, :, :1, :], ns_ct(P(None, None, None, None)))
      del k1_np
      l1_ct, (dq1_ct, dk1_ct, dv1_ct) = jax.jit(
          jax.value_and_grad(
              lambda qq, kk, vv: jnp.sum(
                  mod_ct.flash_block_sparse_attention(qq, kk, vv, blk_ct, block_q=16, block_kv=16) * w_ct
              ),
              argnums=(0, 1, 2),
          )
      )(q_ct, k1_ct, v1_ct)
      np.testing.assert_allclose(float(l1_ct), float(l1_ref), rtol=1e-4, atol=1e-4)
      np.testing.assert_allclose(np.asarray(dq1_ct), np.asarray(dq1_ref), rtol=1e-4, atol=1e-4)
      np.testing.assert_allclose(np.asarray(dk1_ct), np.asarray(dk1_ref), rtol=1e-4, atol=1e-4)
      np.testing.assert_allclose(np.asarray(dv1_ct), np.asarray(dv1_ref), rtol=1e-4, atol=1e-4)

    # 2. EPasCP (`batch -> fsdp`, `length -> expert`) + `tensor_sequence` head sharding.
    ep_cp = m3_sharding.EPasCP()
    loss_unpacked_ref, (dq_u_ref, dk_u_ref, dv_u_ref) = jax.jit(
        jax.value_and_grad(
            lambda qq, kk, vv: jnp.sum(
                mod_default.flash_block_sparse_attention(qq, kk, vv, jnp.asarray(blk_np), block_q=16, block_kv=16) * w_out
            ),
            argnums=(0, 1, 2),
        )
    )(q_ref, k_ref, v_ref)
    mesh_ep = jax.sharding.Mesh(np.array(jax.devices()[:4]).reshape(2, 2), ("fsdp", "expert"))

    def ns_ep(spec):
      return jax.sharding.NamedSharding(mesh_ep, spec)

    with jax.set_mesh(mesh_ep):
      mod_epcp = modeling_qwen3_8_flash_next.Qwen3_8SparseAttention(
          emb_dim=64,
          num_query_heads=h_q,
          num_kv_heads=2,
          head_dim=d,
          mrope_section=(2, 1, 1),
          index_n_heads=2,
          index_kv_heads=1,
          index_head_dim=16,
          token_budget=16,
          compress_ratio=4,
          dtype=jnp.float32,
          weight_dtype=jnp.float32,
          sharding=ep_cp,
          attention_kernel="flash",
          rngs=nnx.Rngs(params=0),
      )
      m3_sharding.end_eager_placement(mod_epcp)
      q_ep = jax.device_put(q_np, ns_ep(P("fsdp", "expert", None, None)))
      k_ep = jax.device_put(k_np, ns_ep(P("fsdp", None, None, None)))
      v_ep = jax.device_put(v_np, ns_ep(P("fsdp", None, None, None)))
      blk_ep = jax.device_put(blk_np, ns_ep(P("fsdp", "expert", None)))
      w_ep = jax.device_put(np.asarray(w_out), ns_ep(P("fsdp", "expert", None)))
      l_ep, (dq_ep, dk_ep, dv_ep) = jax.jit(
          jax.value_and_grad(
              lambda qq, kk, vv: jnp.sum(
                  mod_epcp.flash_block_sparse_attention(qq, kk, vv, blk_ep, block_q=16, block_kv=16) * w_ep
              ),
              argnums=(0, 1, 2),
          )
      )(q_ep, k_ep, v_ep)
    with jax.set_mesh(mesh_ep):
      np.testing.assert_allclose(float(l_ep), float(loss_unpacked_ref), rtol=1e-4, atol=1e-4)
      np.testing.assert_allclose(np.asarray(dq_ep), np.asarray(dq_u_ref), rtol=1e-4, atol=1e-4)
      np.testing.assert_allclose(np.asarray(dk_ep), np.asarray(dk_u_ref), rtol=1e-4, atol=1e-4)
      np.testing.assert_allclose(np.asarray(dv_ep), np.asarray(dv_u_ref), rtol=1e-4, atol=1e-4)
      ep_hlo = (
          jax.jit(lambda qq, kk, vv, bb: mod_epcp.flash_block_sparse_attention(qq, kk, vv, bb, block_q=16, block_kv=16))
          .lower(q_ep, k_ep, v_ep, blk_ep)
          .compile()
          .as_text()
          or ""
      )
      self.assertNotRegex(ep_hlo, r"\ball-gather(?:-start)?\(")
      self.assertIn("f32[2,1,16,2,2,32]", ep_hlo)

    # 3. `tensor_sequence` head sharding via `get_heads_mesh_axes`.
    mesh_tsp = jax.sharding.Mesh(np.array(jax.devices()[:4]).reshape(2, 2), ("fsdp", "tensor_sequence"))

    def ns_tsp(spec):
      return jax.sharding.NamedSharding(mesh_tsp, spec)

    with jax.set_mesh(mesh_tsp):
      q_tsp = jax.device_put(q_ref, ns_tsp(P("fsdp", None, "tensor_sequence", None)))
      k_tsp = jax.device_put(k_ref, ns_tsp(P("fsdp", None, "tensor_sequence", None)))
      v_tsp = jax.device_put(v_ref, ns_tsp(P("fsdp", None, "tensor_sequence", None)))
      blk_tsp = jax.device_put(jnp.asarray(blk_np), ns_tsp(P("fsdp", None, None)))
      tsp_hlo = (
          jax.jit(
              lambda qq, kk, vv, bb: mod_default.flash_block_sparse_attention(qq, kk, vv, bb, block_q=16, block_kv=16)
          )
          .lower(q_tsp, k_tsp, v_tsp, blk_tsp)
          .compile()
          .as_text()
          or ""
      )
      self.assertIn("f32[4,1,16,1,2,32]", tsp_hlo)
      self.assertNotIn("f32[4,1,16,2,2,32]", tsp_hlo)

  @unittest.skipIf(
      importlib.util.find_spec("libtpu") is None or os.getenv("JAX_PLATFORMS") == "proxy",
      "requires libtpu virtual TPU topology support",
  )
  def test_qsa_flash_attention_virtual_tpu7x_tpu_custom_call(self):
    """Verifies virtual TPU7x _flash_attention lowers to tpu_custom_call when batch_axes == ()."""
    topo_mod = importlib.import_module("jax.experimental.topologies")
    tpu_topo = topo_mod.get_topology_desc(platform="tpu", topology_name="tpu7x:2x2x1")
    emb_dim = 64
    attn_short = modeling_qwen3_8_flash_next.Qwen3_8SparseAttention(
        emb_dim=emb_dim,
        num_query_heads=4,
        num_kv_heads=2,
        head_dim=128,
        mrope_section=(8, 4, 4),
        index_n_heads=2,
        index_kv_heads=1,
        index_head_dim=32,
        token_budget=256,
        compress_ratio=4,
        dtype=jnp.bfloat16,
        weight_dtype=jnp.float32,
        attention_kernel="flash",
        rngs=nnx.Rngs(params=13),
    )
    mesh_tpu_ct = jax.sharding.Mesh(
        np.array(tpu_topo.devices).reshape(4, 2),
        ("context", "tensor"),
    )
    P = jax.sharding.PartitionSpec
    gd_s, p_s, r_s = nnx.split(attn_short, nnx.Param, ...)
    p_abs = jax.tree.map(
        lambda v: jax.ShapeDtypeStruct(v.shape, v.dtype, sharding=jax.sharding.NamedSharding(mesh_tpu_ct, P())),
        p_s,
    )
    x_abs = jax.ShapeDtypeStruct(
        (2, 256, emb_dim),
        jnp.bfloat16,
        sharding=jax.sharding.NamedSharding(mesh_tpu_ct, P(None, "context", None)),
    )
    with jax.set_mesh(mesh_tpu_ct):
      splash_tpu_hlo = jax.jit(lambda pp, xi: nnx.merge(gd_s, pp, r_s)(xi)).lower(p_abs, x_abs).compile().as_text() or ""
    self.assertIn("tpu_custom_call", splash_tpu_hlo)

  def test_qsa_pack_32bit_scatter_free(self):
    """Verifies scatter-free and sort-free 32-bit QSA block-mask packing across <=16 and >16 words."""
    rng = np.random.default_rng(1709)
    for num_words in (3, 20):
      max_blk = num_words * 32
      raw = rng.integers(-4, max_blk + 8, size=(2, 12, 64), dtype=np.int32)
      raw[0, 0, :32] = 31
      raw[0, 0, 32:] = max_blk - 1
      raw[1, 0, :] = -1
      sel = jnp.asarray(raw, dtype=jnp.int32)
      pack_jit = jax.jit(lambda x, nw=num_words: modeling_qwen3_8_flash_next.pack_qsa_block_mask_32bit(x, nw))
      packed = pack_jit(sel)
      self.assertEqual(packed.shape, (2, 12, num_words))
      self.assertEqual(packed.dtype, jnp.uint32)
      bits = ((packed[:, :, :, None] >> jnp.arange(32, dtype=jnp.uint32)) & jnp.uint32(1)) != 0
      unpacked_bits = bits.reshape(2, 12, max_blk)
      m_grid = jnp.arange(max_blk, dtype=jnp.int32)[None, None, :]
      ref_bits = jnp.any((sel[:, :, :, None] == m_grid) & (sel[:, :, :, None] >= 0), axis=2)
      np.testing.assert_array_equal(np.asarray(unpacked_bits), np.asarray(ref_bits))

      pack_hlo = pack_jit.lower(sel).compile().as_text() or ""
      self.assertNotIn("scatter(", pack_hlo)
      self.assertNotIn("sort(", pack_hlo)

  _qsa_remat_ref_cache: dict[tuple[float, bool], tuple[Any, float, Any]] = {}

  def _check_qsa_saved_bitmap_remat(self, pol_name: str, aux_coeff: float, packed_segments: bool) -> None:
    """Verifies scanned Qwen3.8 remat loss/grad parity, saved bitmap tags, and zero backward indexer recompute."""
    rng = np.random.default_rng(1713)
    toks_r = jnp.asarray(rng.integers(1, 64, size=(2, 48), dtype=np.int32))
    tgts_r = jnp.asarray(rng.integers(1, 64, size=(2, 48), dtype=np.int32))
    seg_arg = jnp.ones((2, 48), dtype=jnp.int32).at[:, 24:].set(2) if packed_segments else None

    cache_key = (aux_coeff, packed_segments)
    cached = type(self)._qsa_remat_ref_cache.get(cache_key)
    if cached is None:
      cfg_none = _get_mini_config(
          scan_layers=True,
          base_num_decoder_layers=8,
          use_ple_layer=False,
          qsa_attention_kernel="flash",
          index_select_budget=16,
          remat_policy="none",
      )
      m_none = m3_models.create_model(cfg_none, mesh=None)
      ref_state = nnx.state(m_none)
      gd_n, p_n, rest_n = nnx.split(m_none, nnx.Param, ...)

      def _ref_loss(params: Any) -> jax.Array:
        loss_val, _ = modeling_qwen3_8_flash_next.compute_total_loss(
            nnx.merge(gd_n, params, rest_n),
            toks_r,
            tgts_r,
            segment_ids=seg_arg,
            router_aux_coeff=aux_coeff,
            use_mtp=False,
        )
        return loss_val

      l_ref_arr, g_ref = jax.jit(jax.value_and_grad(_ref_loss))(p_n)
      cached = (ref_state, float(l_ref_arr), g_ref)
      type(self)._qsa_remat_ref_cache[cache_key] = cached

    ref_state, l_ref, g_ref = cached
    cfg_pol = _get_mini_config(
        scan_layers=True,
        base_num_decoder_layers=8,
        use_ple_layer=False,
        qsa_attention_kernel="flash",
        index_select_budget=16,
        remat_policy=pol_name,
    )
    m_pol = m3_models.create_model(cfg_pol, mesh=None)
    m_pol = m3_remat.maybe_apply_remat(m_pol, cfg_pol)
    nnx.update(m_pol, ref_state)
    gd_p, p_p, rest_p = nnx.split(m_pol, nnx.Param, ...)

    def _pol_loss(params: Any) -> jax.Array:
      loss_val, _ = modeling_qwen3_8_flash_next.compute_total_loss(
          nnx.merge(gd_p, params, rest_p),
          toks_r,
          tgts_r,
          segment_ids=seg_arg,
          router_aux_coeff=aux_coeff,
          use_mtp=False,
      )
      return loss_val

    pol_vag = jax.value_and_grad(_pol_loss)
    l_pol, g_pol = jax.jit(pol_vag)(p_p)
    np.testing.assert_allclose(float(l_pol), float(l_ref), rtol=1e-5, atol=1e-5)
    jax.tree.map(lambda a, b: np.testing.assert_allclose(a, b, rtol=1e-4, atol=1e-4), g_pol, g_ref)

    def _all_jaxpr_text(jpr: Any) -> str:
      parts = [str(jpr)]
      for eq in jpr.eqns:
        for val in eq.params.values():
          if hasattr(val, "jaxpr"):
            parts.append(_all_jaxpr_text(val.jaxpr))
          elif isinstance(val, (list, tuple)):
            for item in val:
              if hasattr(item, "jaxpr"):
                parts.append(_all_jaxpr_text(item.jaxpr))
      return "\n".join(parts)

    fwd_txt = _all_jaxpr_text(jax.make_jaxpr(_pol_loss)(p_p).jaxpr)
    bwd_txt = _all_jaxpr_text(jax.make_jaxpr(pol_vag)(p_p).jaxpr)
    self.assertIn("qsa_packed_mask", fwd_txt)
    if packed_segments:
      self.assertIn("qsa_local_pos", fwd_txt)
    # Positive control: rematerialized sublayers + VJP run > 2x forward dot_general ops,
    # whereas detached QSA index_qk_proj ([2, 48, 96]) is NEVER recomputed or differentiated in backward.
    self.assertGreater(bwd_txt.count("dot_general["), 2 * fwd_txt.count("dot_general["))
    self.assertGreater(fwd_txt.count("[2,48,96]"), 0)
    self.assertLessEqual(bwd_txt.count("[2,48,96]"), fwd_txt.count("[2,48,96]"))

  # Explicit per-case methods distribute across shards without adding new parameterized dep under Bazel strict_deps.
  def test_qsa_saved_bitmap_remat_custom_aux_unpacked(self):
    """Verifies `remat_policy='custom'` with router aux loss on unpacked sequences."""
    self._check_qsa_saved_bitmap_remat("custom", 0.01, False)

  def test_qsa_saved_bitmap_remat_custom_aux_packed(self):
    """Verifies `remat_policy='custom'` with router aux loss on multi-segment packed sequences."""
    self._check_qsa_saved_bitmap_remat("custom", 0.01, True)

  def test_qsa_saved_bitmap_remat_custom_noaux_unpacked(self):
    """Verifies `remat_policy='custom'` without router aux loss on unpacked sequences."""
    self._check_qsa_saved_bitmap_remat("custom", 0.0, False)

  def test_qsa_saved_bitmap_remat_custom_noaux_packed(self):
    """Verifies `remat_policy='custom'` without router aux loss on multi-segment packed sequences."""
    self._check_qsa_saved_bitmap_remat("custom", 0.0, True)

  def test_qsa_saved_bitmap_remat_full_aux_unpacked(self):
    """Verifies `remat_policy='full'` with router aux loss on unpacked sequences."""
    self._check_qsa_saved_bitmap_remat("full", 0.01, False)

  def test_qsa_saved_bitmap_remat_full_aux_packed(self):
    """Verifies `remat_policy='full'` with router aux loss on multi-segment packed sequences."""
    self._check_qsa_saved_bitmap_remat("full", 0.01, True)

  def test_qsa_saved_bitmap_remat_full_noaux_unpacked(self):
    """Verifies `remat_policy='full'` without router aux loss on unpacked sequences."""
    self._check_qsa_saved_bitmap_remat("full", 0.0, False)

  def test_qsa_saved_bitmap_remat_full_noaux_packed(self):
    """Verifies `remat_policy='full'` without router aux loss on multi-segment packed sequences."""
    self._check_qsa_saved_bitmap_remat("full", 0.0, True)

  def test_qsa_epcp_sharded_kv_and_context_tensor_splash_4dev(self):
    """Verifies 4-device ('context', 'tensor') Splash batch_axes==() and ('fsdp', 'expert') EP=CP KV parity."""
    if len(jax.devices()) < 4:
      self.skipTest("Requires >= 4 devices (set XLA_FLAGS=--xla_force_host_platform_device_count=4).")
    rng = np.random.default_rng(1719)
    emb_dim = 64

    # 1. _flash_attention (s <= token_budget) on 4-device ('context', 'tensor') where batch_axes == ().
    mesh_ct = jax.sharding.Mesh(np.array(jax.devices()[:4]).reshape(2, 2), ("context", "tensor"))
    x_ct = jax.device_put(
        jnp.ones((1, 128, emb_dim), dtype=jnp.bfloat16),
        jax.sharding.NamedSharding(mesh_ct, jax.sharding.PartitionSpec(None, "context", None)),
    )
    with jax.set_mesh(mesh_ct), nnx.use_eager_sharding(True):
      attn_short = modeling_qwen3_8_flash_next.Qwen3_8SparseAttention(
          emb_dim=emb_dim,
          num_query_heads=4,
          num_kv_heads=2,
          head_dim=128,
          mrope_section=(8, 4, 4),
          index_n_heads=2,
          index_kv_heads=1,
          index_head_dim=32,
          token_budget=256,
          compress_ratio=4,
          dtype=jnp.bfloat16,
          weight_dtype=jnp.float32,
          attention_kernel="flash",
          rngs=nnx.Rngs(params=13),
      )
      m3_sharding.end_eager_placement(attn_short)
      out_ct = nnx.jit(lambda m, xi: m(xi))(attn_short, x_ct)
      self.assertEqual(out_ct.shape, (1, 128, emb_dim))

    # 2. Full Qwen3_8SparseAttention.__call__ on 4-device ('fsdp', 'expert') EP=CP mesh (kv_sharded_on_length=True).
    class _EpCpFullSharding(modeling_qwen3_8_flash_next.DefaultSharding):
      """EP=CP sharding mapping activation batch to fsdp and length to expert."""

      def map_axis(self, axis, tensor_name, tensor_type):
        if tensor_type == modeling_qwen3_8_flash_next.TensorType.ACTIVATION:
          if axis == "batch":
            return ("data", "fsdp", "fsdp_transpose")
          if axis == "length":
            return ("context", "expert")
        return super().map_axis(axis, tensor_name, tensor_type)

    ep_shd = _EpCpFullSharding()
    b_ep, s_ep = 2, 64
    args_ep = (emb_dim, 4, 2, 32, 0.25, 10000.0, (2, 1, 1), 2, 1, 32, 16, 4, 1e-6, jnp.float32, jnp.float32)
    dense_ep = modeling_qwen3_8_flash_next.Qwen3_8SparseAttention(
        *args_ep, sharding=ep_shd, attention_kernel="dense", rngs=nnx.Rngs(91)
    )
    x_ep_np = rng.standard_normal((b_ep, s_ep, emb_dim), dtype=np.float32)
    w_ep_probe = jnp.arange(1, emb_dim + 1, dtype=jnp.float32) / float(emb_dim)
    pos_ep0 = jnp.tile(jnp.arange(s_ep, dtype=jnp.int32), (b_ep, 1))
    seg_ep0 = jnp.ones((b_ep, s_ep), dtype=jnp.int32).at[:, 36:].set(2)

    l_d_u, (g_d_u, dx_d_u) = nnx.jit(
        nnx.value_and_grad(lambda m, xi: jnp.sum(m(xi, position_ids=pos_ep0) * w_ep_probe), argnums=(0, 1))
    )(dense_ep, jnp.asarray(x_ep_np))
    l_d_p, (g_d_p, dx_d_p) = nnx.jit(
        nnx.value_and_grad(
            lambda m, xi: jnp.sum(m(xi, position_ids=pos_ep0, segment_ids=seg_ep0) * w_ep_probe), argnums=(0, 1)
        )
    )(dense_ep, jnp.asarray(x_ep_np))

    mesh_ep4 = jax.sharding.Mesh(np.array(jax.devices()[:4]).reshape(2, 2), ("fsdp", "expert"))
    P = jax.sharding.PartitionSpec

    def _ns_ep4(sp):
      return jax.sharding.NamedSharding(mesh_ep4, sp)

    with jax.set_mesh(mesh_ep4), nnx.use_eager_sharding(True):
      flash_ep = modeling_qwen3_8_flash_next.Qwen3_8SparseAttention(
          *args_ep, sharding=ep_shd, attention_kernel="flash", rngs=nnx.Rngs(91)
      )
      for src_v, dst_v in zip(
          jax.tree_util.tree_leaves(nnx.state(dense_ep, nnx.Param), is_leaf=lambda v: isinstance(v, nnx.Variable)),
          jax.tree_util.tree_leaves(nnx.state(flash_ep, nnx.Param), is_leaf=lambda v: isinstance(v, nnx.Variable)),
      ):
        dst_v.set_value(jax.device_put(np.asarray(src_v.get_value()), dst_v.get_value().sharding))
      m3_sharding.end_eager_placement(flash_ep)
    with jax.set_mesh(mesh_ep4):
      w_ep_probe = jax.device_put(w_ep_probe, _ns_ep4(P(None)))
      x_ep_sh = jax.device_put(jnp.asarray(x_ep_np), _ns_ep4(P("fsdp", "expert", None)))
      pos_ep_sh = jax.device_put(pos_ep0, _ns_ep4(P("fsdp", "expert")))
      seg_ep_sh = jax.device_put(seg_ep0, _ns_ep4(P("fsdp", "expert")))
      l_f_u, (g_f_u, dx_f_u) = nnx.jit(
          nnx.value_and_grad(lambda m, xi: jnp.sum(m(xi, position_ids=pos_ep_sh) * w_ep_probe), argnums=(0, 1))
      )(flash_ep, x_ep_sh)
      l_f_p, (g_f_p, dx_f_p) = nnx.jit(
          nnx.value_and_grad(
              lambda m, xi: jnp.sum(m(xi, position_ids=pos_ep_sh, segment_ids=seg_ep_sh) * w_ep_probe),
              argnums=(0, 1),
          )
      )(flash_ep, x_ep_sh)
      np.testing.assert_allclose(float(l_f_u), float(l_d_u), rtol=1e-4, atol=1e-4)
      np.testing.assert_allclose(float(l_f_p), float(l_d_p), rtol=1e-4, atol=1e-4)
      np.testing.assert_allclose(np.asarray(dx_f_u), np.asarray(dx_d_u), rtol=1e-4, atol=1e-4)
      np.testing.assert_allclose(np.asarray(dx_f_p), np.asarray(dx_d_p), rtol=1e-4, atol=1e-4)
      _assert_allclose_to_scale(g_f_u.k_proj.kernel[...], g_d_u.k_proj.kernel[...])
      _assert_allclose_to_scale(g_f_u.v_proj.kernel[...], g_d_u.v_proj.kernel[...])
      _assert_allclose_to_scale(g_f_p.k_proj.kernel[...], g_d_p.k_proj.kernel[...])
      _assert_allclose_to_scale(g_f_p.v_proj.kernel[...], g_d_p.v_proj.kernel[...])

      # Unpacked indexer under EP=CP emits zero cross-expert all-reduce ops.
      cos_ep, sin_ep = flash_ep.rotary_emb(x_ep_sh, pos_ep_sh)
      gd_ix, p_ix, r_ix = nnx.split(flash_ep.indexer, nnx.Param, ...)
      p_ix_sh = jax.tree.map(lambda a: jax.device_put(a, _ns_ep4(P())), p_ix)
      ix_ep_hlo = (
          jax.jit(lambda pp, xi, ci, si: nnx.merge(gd_ix, pp, r_ix)(xi, (ci, si), return_token_mask=False)[1])
          .lower(p_ix_sh, x_ep_sh, cos_ep, sin_ep)
          .compile()
          .as_text()
          or ""
      )
      self.assertEqual(len(re.findall(r"=\s*[^=]*\ball-reduce(?:-start)?\(", ix_ep_hlo)), 0)

      # Block-sparse backward with kv_sharded_on_length=True must reduce-scatter dK/dV with zero all-reduce.
      q_ep_sh = jax.device_put(
          jnp.asarray(rng.standard_normal((b_ep, s_ep, 4, 32), dtype=np.float32)),
          _ns_ep4(P("fsdp", "expert", None, None)),
      )
      k_ep_sh = jax.device_put(
          jnp.asarray(rng.standard_normal((b_ep, s_ep, 2, 32), dtype=np.float32)),
          _ns_ep4(P("fsdp", "expert", None, None)),
      )
      v_ep_sh = jax.device_put(
          jnp.asarray(rng.standard_normal((b_ep, s_ep, 2, 32), dtype=np.float32)),
          _ns_ep4(P("fsdp", "expert", None, None)),
      )
      blk_ep_sh = jax.device_put(jnp.zeros((b_ep, s_ep, 4), dtype=jnp.int32), _ns_ep4(P("fsdp", "expert", None)))
      do_ep_sh = jax.device_put(
          jnp.asarray(rng.standard_normal((b_ep, s_ep, 4 * 32), dtype=np.float32)), _ns_ep4(P("fsdp", "expert", None))
      )

      def _bsa_vjp(qq, kk, vv, bb, do):
        _, vjp_fn = jax.vjp(
            lambda q_i, k_i, v_i: flash_ep.flash_block_sparse_attention(
                q_i, k_i, v_i, bb, block_q=16, block_kv=16, kv_sharded_on_length=True
            ),
            qq,
            kk,
            vv,
        )
        return vjp_fn(do)

      bsa_bwd_hlo = jax.jit(_bsa_vjp).lower(q_ep_sh, k_ep_sh, v_ep_sh, blk_ep_sh, do_ep_sh).compile().as_text() or ""
      self.assertGreaterEqual(len(re.findall(r"\breduce-scatter(?:-start)?\(", bsa_bwd_hlo)), 2)
      self.assertEqual(len(re.findall(r"=\s*[^=]*\ball-reduce(?:-start)?\(", bsa_bwd_hlo)), 0)


# =================================================================================================
# Sparse MoE block
# =================================================================================================


@pytest.mark.cpu_only
class Qwen3_8MoETest(_SingleDeviceMeshTestCase):

  def _make_moe(self, **kwargs) -> modeling_qwen3_8_flash_next.Qwen3_8SparseMoeBlock:
    """Helper to instantiate Qwen3_8SparseMoeBlock with test defaults."""
    cfg = {
        "emb_dim": 32,
        "moe_mlp_dim": 16,
        "shared_expert_intermediate_size": 16,
        "num_experts": 8,
        "num_experts_per_tok": 2,
        "norm_topk_prob": True,
        "routed_scaling_factor": 1.0,
        "dtype": jnp.float32,
        "weight_dtype": jnp.float32,
        "rngs": nnx.Rngs(42),
    }
    cfg.update(kwargs)
    return modeling_qwen3_8_flash_next.Qwen3_8SparseMoeBlock(**cfg)

  def test_moe_parameter_tree_contract(self):
    mod = self._make_moe(emb_dim=64, moe_mlp_dim=32, shared_expert_intermediate_size=48, num_experts=16)
    for p, shape in [
        (mod.gate.linear.kernel.value, (64, 16)),
        (mod.experts.gate_up_proj.value, (16, 64, 2, 32)),
        (mod.experts.down_proj.value, (16, 32, 64)),
        (mod.shared_expert.gate_proj.kernel.value, (64, 48)),
        (mod.shared_expert.up_proj.kernel.value, (64, 48)),
        (mod.shared_expert.down_proj.kernel.value, (48, 64)),
        (mod.shared_expert_gate.kernel.value, (64, 1)),
    ]:
      self.assertEqual(p.shape, shape)
      self.assertEqual(p.dtype, jnp.float32)

    with self.assertRaises(ValueError):
      self._make_moe(shared_expert_intermediate_size=0)

  def test_router_topk_normalization_and_shapes(self):
    b, s, d, k = 2, 4, 32, 2
    mod = self._make_moe(emb_dim=d, num_experts_per_tok=k, norm_topk_prob=True)
    x = jax.random.normal(jax.random.key(0), (b, s, d))

    out = mod(x)
    self.assertIsInstance(out, jax.Array)
    self.assertEqual(out.shape, (b, s, d))
    self.assertTrue(np.all(np.isfinite(out)))

    res = mod(x, return_router_topk=True)
    self.assertIsInstance(res, tuple)
    comb, weights, indices, probs = res
    self.assertEqual(comb.shape, (b, s, d))
    self.assertEqual(weights.shape, (b, s, k))
    self.assertEqual(indices.shape, (b, s, k))
    self.assertEqual(probs.shape, (b, s, mod.num_experts))
    np.testing.assert_allclose(comb, out, atol=1e-5)

    # Probabilities normalized to 1.0 along top_k
    sum_weights = jnp.sum(weights, axis=-1)
    np.testing.assert_allclose(sum_weights, np.ones((b, s)), atol=1e-5)
    # Full router probs normalized to 1.0 along num_experts and non-negative
    sum_probs = jnp.sum(probs, axis=-1)
    np.testing.assert_allclose(sum_probs, np.ones((b, s)), atol=1e-5)
    self.assertTrue(np.all(probs >= 0.0))
    # Expert indices are within valid range [0, num_experts - 1]
    self.assertTrue(np.all((indices >= 0) & (indices < mod.num_experts)))

  def test_experts_ragged_dot_matches_reference_forward(self):
    n, d, m, e, k = 8, 32, 16, 12, 2
    experts = modeling_qwen3_8_flash_next.Qwen3_8Experts(
        num_experts=e, emb_dim=d, moe_mlp_dim=m, dtype=jnp.float32, weight_dtype=jnp.float32, rngs=nnx.Rngs(0)
    )
    x = jax.random.normal(jax.random.key(1), (n, d))

    # Random top-k routing
    top_k_idx = jax.random.randint(jax.random.key(2), (n, k), 0, e)
    top_k_w = jax.random.uniform(jax.random.key(3), (n, k))
    top_k_w = top_k_w / jnp.sum(top_k_w, axis=-1, keepdims=True)

    actual = experts(x, top_k_idx, top_k_w)
    expected = experts.reference_forward(x, top_k_idx, top_k_w)
    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-5)

    # Skewed load with group_size == 0 for several experts
    skewed_idx = jnp.zeros((n, k), dtype=jnp.int32).at[:, 1].set(1)
    actual_skewed = experts(x, skewed_idx, top_k_w)
    expected_skewed = experts.reference_forward(x, skewed_idx, top_k_w)
    np.testing.assert_allclose(actual_skewed, expected_skewed, rtol=1e-5, atol=1e-5)

  def test_reference_forward_ignores_out_of_bounds_sentinel_indices(self):
    """Verifies reference_forward masks out-of-bounds sentinel indices (-1, num_experts) matching live executors."""
    n, d, m, e, k = 4, 16, 8, 6, 2
    experts = modeling_qwen3_8_flash_next.Qwen3_8Experts(
        num_experts=e, emb_dim=d, moe_mlp_dim=m, dtype=jnp.float32, weight_dtype=jnp.float32, rngs=nnx.Rngs(0)
    )
    x = jax.random.normal(jax.random.key(11), (n, d), dtype=jnp.float32)
    top_k_w = jnp.full((n, k), 0.5, dtype=jnp.float32)
    # Token 0: all -1 sentinels; Token 1: all E sentinels; Token 2: one valid + one -1; Token 3: valid.
    sentinel_idx = jnp.array([[-1, -1], [e, e], [2, -1], [0, 3]], dtype=jnp.int32)

    ref_out = experts.reference_forward(x, sentinel_idx, top_k_w)
    exec_out = experts(x, sentinel_idx, top_k_w)
    np.testing.assert_array_equal(np.asarray(ref_out[:2]), 0.0)
    np.testing.assert_allclose(np.asarray(ref_out), np.asarray(exec_out), rtol=1e-5, atol=1e-5)

  def test_direct_in_mesh_init_uses_sharded_gmm_executor(self):
    if len(jax.devices()) < 4:
      self.skipTest("Needs 4 devices (e.g. XLA_FLAGS=--xla_force_host_platform_device_count=4).")
    n, d, m, e, k = 16, 32, 16, 8, 2
    mesh = jax.sharding.Mesh(np.array(jax.devices()[:4]).reshape(2, 2), ("expert", "tensor"))
    with jax.set_mesh(mesh):
      moe_block = self._make_moe(
          emb_dim=d, moe_mlp_dim=m, shared_expert_intermediate_size=m, num_experts=e, num_experts_per_tok=k
      )
      self.assertEqual(moe_block.experts.executor.kind, "gmm_v2")
      self.assertEqual(moe_block.experts.executor.experts, "expert")
      self.assertEqual(moe_block.experts.executor.mlp, "tensor")
      x = jax.random.normal(jax.random.key(21), (n, d), dtype=jnp.float32)
      top_k_idx = jax.random.randint(jax.random.key(22), (n, k), 0, e)
      top_k_w = jax.random.uniform(jax.random.key(23), (n, k), dtype=jnp.float32)
      top_k_w = top_k_w / jnp.sum(top_k_w, axis=-1, keepdims=True)
      actual = jax.jit(lambda mod, inp, idx, w: mod(inp, idx, w))(moe_block.experts, x, top_k_idx, top_k_w)
      expected = moe_block.experts.reference_forward(x, top_k_idx, top_k_w)
      np.testing.assert_allclose(np.asarray(actual), np.asarray(expected), rtol=1e-4, atol=1e-4)

    # Outside a mesh, direct init without sharding/executor keeps the unsharded ragged_dot default.
    with jax.sharding.set_mesh(None), m3_sharding.allow_unsharded_construction():
      unsharded = modeling_qwen3_8_flash_next.Qwen3_8Experts(
          num_experts=e, emb_dim=d, moe_mlp_dim=m, dtype=jnp.float32, weight_dtype=jnp.float32, rngs=nnx.Rngs(0)
      )
      self.assertEqual(unsharded.executor.kind, "ragged_dot")

  def test_experts_shard_map_matches_reference_forward_on_cpu_mesh(self):
    if len(jax.devices()) < 4:
      self.skipTest("Needs 4 devices (e.g. XLA_FLAGS=--xla_force_host_platform_device_count=4).")
    n, d, m, e, k = 16, 32, 16, 12, 2
    with jax.sharding.set_mesh(None), m3_sharding.allow_unsharded_construction():
      experts = modeling_qwen3_8_flash_next.Qwen3_8Experts(
          num_experts=e, emb_dim=d, moe_mlp_dim=m, dtype=jnp.float32, weight_dtype=jnp.float32, rngs=nnx.Rngs(7)
      )
    x = jax.random.normal(jax.random.key(11), (n, d))
    top_k_idx = jax.random.randint(jax.random.key(12), (n, k), 0, e)
    top_k_w = jax.random.uniform(jax.random.key(13), (n, k))
    top_k_w = top_k_w / jnp.sum(top_k_w, axis=-1, keepdims=True)

    def ref_loss_fn(mod, inp):
      return jnp.sum(mod.reference_forward(inp, top_k_idx, top_k_w) * jnp.arange(1, d + 1, dtype=jnp.float32))

    ref_out = experts.reference_forward(x, top_k_idx, top_k_w)
    ref_loss, (ref_grads, ref_dx) = nnx.value_and_grad(ref_loss_fn, argnums=(0, 1))(experts, x)

    mesh = jax.sharding.Mesh(np.array(jax.devices()[:4]), ("fsdp",))
    token_sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec("fsdp", None))

    x_sharded = jax.device_put(x, token_sharding)
    idx_sharded = jax.device_put(top_k_idx, token_sharding)
    w_sharded = jax.device_put(top_k_w, token_sharding)
    gu_sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(None, "fsdp", None, None))
    dn_sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(None, None, "fsdp"))
    experts.gate_up_proj.value = jax.device_put(experts.gate_up_proj.value, gu_sharding)
    experts.down_proj.value = jax.device_put(experts.down_proj.value, dn_sharding)

    with jax.set_mesh(mesh):
      actual_out = jax.jit(lambda mod, inp, idx, w: mod(inp, idx, w))(experts, x_sharded, idx_sharded, w_sharded)

      def sharded_loss_fn(mod, inp):
        return jnp.sum(mod(inp, idx_sharded, w_sharded) * jnp.arange(1, d + 1, dtype=jnp.float32))

      actual_loss, (actual_grads, actual_dx) = jax.jit(nnx.value_and_grad(sharded_loss_fn, argnums=(0, 1)))(
          experts, x_sharded
      )

    np.testing.assert_allclose(np.asarray(actual_out), np.asarray(ref_out), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(np.asarray(actual_loss), np.asarray(ref_loss), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(np.asarray(actual_dx), np.asarray(ref_dx), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(
        np.asarray(actual_grads.gate_up_proj.value), np.asarray(ref_grads.gate_up_proj.value), rtol=1e-5, atol=1e-5
    )
    np.testing.assert_allclose(
        np.asarray(actual_grads.down_proj.value), np.asarray(ref_grads.down_proj.value), rtol=1e-5, atol=1e-5
    )

  @unittest.skipUnless(_HAS_QWEN4_EXP, "requires internal transformers qwen4_exp")
  def test_pytorch_moe_weight_copy_parity(self):
    if torch is None or modeling_qwen4_exp is None or configuration_qwen4_exp is None:
      self.fail("transformers qwen4_exp reference modules are missing")
    torch.manual_seed(0)
    b, s, h, i, e, k, shared = 2, 3, 32, 16, 8, 2, 16
    hf_cfg = configuration_qwen4_exp.Qwen4ExpTextConfig(
        hidden_size=h,
        moe_intermediate_size=i,
        shared_expert_intermediate_size=shared,
        num_experts=e,
        num_experts_per_tok=k,
        norm_topk_prob=True,
        hidden_act="silu",
    )
    pt_moe = modeling_qwen4_exp.Qwen4ExpTextSparseMoeBlock(hf_cfg)
    torch.manual_seed(0)
    with torch.no_grad():
      for p in pt_moe.parameters():
        torch.nn.init.normal_(p, mean=0.0, std=0.02)
    jax_moe = modeling_qwen3_8_flash_next.Qwen3_8SparseMoeBlock(
        emb_dim=h,
        moe_mlp_dim=i,
        shared_expert_intermediate_size=shared,
        num_experts=e,
        num_experts_per_tok=k,
        norm_topk_prob=True,
        dtype=jnp.float32,
        weight_dtype=jnp.float32,
        rngs=nnx.Rngs(0),
    )

    # Weight copy with HF -> MaxText layout transpositions:
    # gate_up_proj: HF (E, 2I, H) -> MaxText (E, H, 2, I)
    # down_proj: HF (E, H, I) -> MaxText (E, I, H)
    jax_moe.gate.linear.kernel.value = jnp.array(pt_moe.gate.weight.detach().cpu().numpy().T)
    jax_moe.experts.gate_up_proj.value = jnp.swapaxes(
        jnp.array(pt_moe.experts.gate_up_proj.detach().cpu().numpy()), -1, -2
    ).reshape(e, h, 2, i)
    jax_moe.experts.down_proj.value = jnp.swapaxes(jnp.array(pt_moe.experts.down_proj.detach().cpu().numpy()), -1, -2)
    jax_moe.shared_expert.gate_proj.kernel.value = jnp.array(
        pt_moe.shared_expert.gate_proj.weight.detach().cpu().numpy().T
    )
    jax_moe.shared_expert.up_proj.kernel.value = jnp.array(pt_moe.shared_expert.up_proj.weight.detach().cpu().numpy().T)
    jax_moe.shared_expert.down_proj.kernel.value = jnp.array(
        pt_moe.shared_expert.down_proj.weight.detach().cpu().numpy().T
    )
    jax_moe.shared_expert_gate.kernel.value = jnp.array(pt_moe.shared_expert_gate.weight.detach().cpu().numpy().T)

    rng = np.random.default_rng(42)
    x = rng.standard_normal((b, s, h)).astype(np.float32)

    pt_out = pt_moe(torch.from_numpy(x)).detach().cpu().numpy()
    pt_logits, pt_w, pt_idx = pt_moe.gate(torch.from_numpy(x))
    pt_probs = torch.nn.functional.softmax(pt_logits, dim=-1).detach().cpu().numpy()

    jax_out, jax_w, jax_idx, jax_probs = jax_moe(jnp.array(x), return_router_topk=True)

    np.testing.assert_allclose(np.array(jax_probs), pt_probs.reshape(b, s, e), rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(np.array(jax_w), pt_w.detach().cpu().numpy().reshape(b, s, k), rtol=1e-6, atol=1e-6)
    np.testing.assert_array_equal(np.array(jax_idx), pt_idx.detach().cpu().numpy().reshape(b, s, k))
    np.testing.assert_allclose(np.array(jax_out), pt_out, rtol=1e-6, atol=1e-6)

  def test_shared_expert_gating_behavior(self):
    b, s, d = 2, 4, 32
    mod = self._make_moe(emb_dim=d)
    # Use positive inputs so uniform gate weights reliably saturate sigmoid to 0 or 1.
    x = jnp.abs(jax.random.normal(jax.random.key(2), (b, s, d))) + 0.1

    flat_x = x.reshape(-1, d)
    _, weights, indices, _ = mod(x, return_router_topk=True)
    k = mod.num_experts_per_tok
    routed_only = mod.experts(flat_x, indices.reshape(-1, k), weights.reshape(-1, k)).reshape(b, s, d)
    shared_only = mod.shared_expert(flat_x).reshape(b, s, d)

    # Large negative gate bias zeroes out shared expert
    mod.shared_expert_gate.kernel.value = jnp.full_like(mod.shared_expert_gate.kernel.value, -100.0)
    out_zero = mod(x)
    self.assertIsInstance(out_zero, jax.Array)
    np.testing.assert_allclose(out_zero, routed_only, atol=1e-4)

    # Large positive gate bias passes 100% of shared expert
    mod.shared_expert_gate.kernel.value = jnp.full_like(mod.shared_expert_gate.kernel.value, 100.0)
    out_one = mod(x)
    self.assertIsInstance(out_one, jax.Array)
    np.testing.assert_allclose(out_one, routed_only + shared_only, atol=1e-4)

  def test_moe_backward_gradients_finite_and_nonzero(self):
    b, s, d = 2, 4, 32
    mod = self._make_moe(emb_dim=d, moe_mlp_dim=16, shared_expert_intermediate_size=16)
    x = jax.random.normal(jax.random.key(0), (b, s, d))

    def loss_fn(m, inp):
      return jnp.sum(m(inp))

    loss_val, (grads, grad_x) = nnx.value_and_grad(loss_fn, argnums=(0, 1))(mod, x)
    self.assertTrue(jnp.isfinite(loss_val))
    self.assertTrue(jnp.all(jnp.isfinite(grad_x)))
    self.assertTrue(jnp.any(grad_x != 0.0))

    for p in jax.tree_util.tree_leaves(grads):
      self.assertTrue(jnp.all(jnp.isfinite(jnp.asarray(p))))

    for g in (
        grads.gate.linear.kernel,
        grads.experts.gate_up_proj,
        grads.experts.down_proj,
        grads.shared_expert.gate_proj.kernel,
        grads.shared_expert.up_proj.kernel,
        grads.shared_expert.down_proj.kernel,
        grads.shared_expert_gate.kernel,
    ):
      self.assertTrue(jnp.any(jnp.asarray(getattr(g, "value", g)) != 0.0))


# =================================================================================================
# SplitMix64 n-gram hashing and PLE
# =================================================================================================


@pytest.mark.cpu_only
class Qwen3_8PLETest(_SingleDeviceMeshTestCase):

  def test_splitmix64_known_vectors(self):
    multipliers, moduli, table_offsets, padded_vocab_size = modeling_qwen3_8_flash_next.compute_ple_buffers(
        ngram_size=3,
        heads_per_ngram=8,
        ngram_vocab_size_base=20_000_000,
        make_ngram_vocab_size_divisible_by=128,
        seed=1234,
    )
    expected_multipliers = [23703573157769, 20109073645365, 8052911324071]
    expected_moduli = [
        int(x)
        for x in (
            "20000003,20000023,20000033,20000047,20000059,20000063,20000069,20000077,"
            "20000081,20000093,20000107,20000147,20000153,20000159,20000161,20000171"
        ).split(",")
    ]
    expected_offsets = [
        int(x)
        for x in (
            "0,20000003,40000026,60000059,80000106,100000165,120000228,140000297,"
            "160000374,180000455,200000548,220000655,240000802,260000955,280001114,"
            "300001275"
        ).split(",")
    ]
    self.assertEqual(multipliers, expected_multipliers)
    self.assertEqual(moduli, expected_moduli)
    self.assertEqual(table_offsets, expected_offsets)
    self.assertEqual(padded_vocab_size, 320_001_536)
    self.assertEqual(2560 // 16, 160)
    self.assertTrue(modeling_qwen3_8_flash_next._is_prime(20000003))  # pylint: disable=protected-access
    self.assertFalse(modeling_qwen3_8_flash_next._is_prime(20000001))  # pylint: disable=protected-access

  def test_ple_parameter_tree_contract(self):
    mod = modeling_qwen3_8_flash_next.Qwen3_8PLELayer(
        eos_token_id=3,
        emb_dim=32,
        vocab_size=1000,
        ple_embed_dim=64,
        heads_per_ngram=2,
        ngram_vocab_size_base=100,
        make_ngram_vocab_size_divisible_by=16,
        dtype=jnp.float32,
        weight_dtype=jnp.float32,
        rngs=nnx.Rngs(42),
    )
    self.assertIsNotNone(mod.ple_embedding.ngram_embedding)
    self.assertEqual(mod.ple_embedding.ngram_embedding.embedding.value.shape, (432, 16))
    self.assertEqual(mod.key_proj.kernel.value.shape, (64, 128))
    self.assertEqual(mod.value_proj.kernel.value.shape, (64, 32))
    self.assertEqual(mod.norm_key.scale.value.shape, (128,))
    self.assertEqual(mod.conv1d.kernel.value.shape, (4, 1, 128))
    np.testing.assert_array_equal(mod.conv1d.kernel.value, 0.0)

    # Ensure static integer buffers are NOT in nnx.Param state
    params = nnx.state(mod, nnx.Param)
    self.assertIn("embedding", params["ple_embedding"]["ngram_embedding"])
    self.assertNotIn("layer_multipliers", params["ple_embedding"])
    self.assertNotIn("head_vocab_sizes", params["ple_embedding"])

  def test_r2_uint32_invariants_raise_on_overflow(self):
    with self.assertRaises(ValueError):
      modeling_qwen3_8_flash_next.Qwen3_8NGramEmbedding(
          eos_token_id=3, ngram_vocab_size_base=(1 << 31) + 1, rngs=nnx.Rngs(0)
      )
    with self.assertRaises(ValueError):
      modeling_qwen3_8_flash_next.Qwen3_8NGramEmbedding(
          eos_token_id=3, ngram_vocab_size_base=(1 << 28) + 1, rngs=nnx.Rngs(0)
      )
    with self.assertRaises(ValueError):
      modeling_qwen3_8_flash_next.Qwen3_8NGramEmbedding(eos_token_id=1 << 24, rngs=nnx.Rngs(0))
    with self.assertRaises(ValueError):
      modeling_qwen3_8_flash_next.Qwen3_8NGramEmbedding(eos_token_id=3, vocab_size=(1 << 24) + 1, rngs=nnx.Rngs(0))

  @unittest.skipUnless(_HAS_QWEN4_EXP, "requires internal transformers qwen4_exp")
  def test_pytorch_ple_weight_copy_parity(self):
    self.assertIsNotNone(torch)
    self.assertIsNotNone(modeling_qwen4_exp)
    self.assertIsNotNone(configuration_qwen4_exp)
    cfg_args = {
        "vocab_size": 1024,
        "ple_embed_dim": 32,
        "heads_per_ngram": 2,
        "ngram_vocab_size_base": 1000,
        "make_ngram_vocab_size_divisible_by": 4,
        "eos_token_id": 3,
    }
    hf_cfg = configuration_qwen4_exp.Qwen4ExpTextConfig(hidden_size=16, hc_count=4, **cfg_args)
    hf_ple = modeling_qwen4_exp.Qwen4ExpTextPLELayer(hf_cfg, layer_idx=1, ple_layer_index=0)
    jax_ple = modeling_qwen3_8_flash_next.Qwen3_8PLELayer(
        emb_dim=16, dtype=jnp.float32, weight_dtype=jnp.float32, rngs=nnx.Rngs(0), **cfg_args
    )

    # 1. Assert buffer arrays match 100% identically
    emb_j, emb_h = jax_ple.ple_embedding, hf_ple.ple_embedding
    self.assertEqual(list(emb_j.layer_multipliers), emb_h.layer_multipliers.tolist())
    self.assertEqual(list(emb_j.head_vocab_sizes), emb_h.ngram_heads_vocab_sizes.tolist())
    self.assertEqual(list(emb_j.head_offsets), emb_h.ngram_heads_offsets.tolist())
    self.assertEqual(emb_j.padded_vocab_size, emb_h.ngram_embedding.num_embeddings)

    # 2. Copy weights from PyTorch to JAX
    for j_w, p_w, tr in [
        (emb_j.ngram_embedding.embedding, emb_h.ngram_embedding.weight, None),
        (jax_ple.conv1d.kernel, hf_ple.conv1d.weight, (2, 1, 0)),
        (jax_ple.norm_key.scale, hf_ple.norm_key.weight, None),
        (jax_ple.norm_query.scale, hf_ple.norm_query.weight, None),
        (jax_ple.norm_conv.scale, hf_ple.norm_conv.weight, None),
        (jax_ple.key_proj.kernel, hf_ple.key_proj.weight, (1, 0)),
        (jax_ple.value_proj.kernel, hf_ple.value_proj.weight, (1, 0)),
    ]:
      arr = p_w.detach().cpu().numpy()
      j_w.value = jnp.array(arr.transpose(tr) if tr else arr)

    # 3. Test on batch with eos_token_id=3 in the middle of sequences
    input_ids = np.array([[10, 20, 3, 40, 50, 60, 3, 70], [5, 3, 15, 25, 35, 45, 55, 65]], dtype=np.int64)
    rng = np.random.default_rng(42)
    hidden_states = rng.standard_normal((2, 8, 4 * 16)).astype(np.float32)

    pt_emb = hf_ple.ple_embedding(torch.from_numpy(input_ids), past_key_values=None).detach().cpu().numpy()
    jax_emb = np.array(jax_ple.ple_embedding(jnp.array(input_ids)))
    np.testing.assert_allclose(jax_emb, pt_emb, atol=1e-5, rtol=1e-5)

    pt_out = hf_ple(torch.from_numpy(hidden_states), torch.from_numpy(input_ids), None).detach().cpu().numpy()
    jax_out = np.array(jax_ple(jnp.array(hidden_states), jnp.array(input_ids)))
    np.testing.assert_allclose(jax_out, pt_out, atol=1e-5, rtol=1e-5)

  def test_ngram_ids_empty_sequence(self):
    """Verifies an empty sequence yields no n-gram positions rather than the prepended context."""
    mod = modeling_qwen3_8_flash_next.Qwen3_8PLELayer(
        eos_token_id=3,
        emb_dim=16,
        vocab_size=1000,
        ple_embed_dim=32,
        heads_per_ngram=2,
        ngram_vocab_size_base=100,
        dtype=jnp.float32,
        weight_dtype=jnp.float32,
        rngs=nnx.Rngs(0),
    )
    num_heads = 2 * 2  # (ngram_size - 1) n-gram orders x heads_per_ngram.
    self.assertEqual(mod.ple_embedding.compute_ngram_ids(jnp.zeros((2, 0), dtype=jnp.int32)).shape, (2, 0, num_heads))
    self.assertEqual(mod.ple_embedding.compute_ngram_ids(jnp.zeros((2, 5), dtype=jnp.int32)).shape, (2, 5, num_heads))

  def test_conv_mask_right_padding_does_not_leak(self):
    """Verifies the dilated short conv leaks nothing into right-padded positions."""
    b, s, s_valid, d, hc = 1, 12, 3, 16, 4
    mod = modeling_qwen3_8_flash_next.Qwen3_8PLELayer(
        eos_token_id=3,
        emb_dim=d,
        vocab_size=1000,
        ple_embed_dim=32,
        heads_per_ngram=2,
        ngram_vocab_size_base=100,
        dtype=jnp.float32,
        weight_dtype=jnp.float32,
        rngs=nnx.Rngs(0),
    )
    mod.conv1d.kernel.value = jnp.ones_like(mod.conv1d.kernel.value)
    rng = np.random.default_rng(0)
    input_ids = jnp.array(rng.integers(4, 1000, size=(b, s)), dtype=jnp.int32)
    hidden = jnp.array(rng.standard_normal((b, s, hc * d)), dtype=jnp.float32)
    mask = jnp.concatenate([jnp.ones((b, s_valid)), jnp.zeros((b, s - s_valid))], axis=-1)

    out_masked = mod(hidden, input_ids, conv_mask=mask)
    out_unpadded = mod(hidden[:, :s_valid], input_ids[:, :s_valid])
    np.testing.assert_allclose(np.array(out_masked[:, s_valid:]), 0.0, atol=1e-6)
    np.testing.assert_allclose(np.array(out_masked[:, :s_valid]), np.array(out_unpadded), rtol=1e-5, atol=1e-5)

  def test_rank_handling_and_conv_mask(self):
    b, s, d, hc = 2, 4, 16, 4
    mod = modeling_qwen3_8_flash_next.Qwen3_8PLELayer(
        eos_token_id=3,
        emb_dim=d,
        vocab_size=1000,
        ple_embed_dim=32,
        heads_per_ngram=2,
        ngram_vocab_size_base=100,
        dtype=jnp.float32,
        weight_dtype=jnp.float32,
        rngs=nnx.Rngs(0),
    )
    mod.conv1d.kernel.value = jnp.ones_like(mod.conv1d.kernel.value)
    input_ids = jnp.zeros((b, s), dtype=jnp.int32)
    h_4d = jnp.ones((b, s, hc, d))
    h_3d = jnp.ones((b, s, hc * d))

    self.assertEqual(mod(h_4d, input_ids).shape, (b, s, hc, d))
    self.assertEqual(mod(h_3d, input_ids).shape, (b, s, hc * d))

    mask = jnp.array([[0.0, 1.0, 1.0, 1.0], [1.0, 1.0, 1.0, 1.0]])
    out_masked = mod(h_3d, input_ids, conv_mask=mask)
    np.testing.assert_allclose(out_masked[0, 0], 0.0, atol=1e-6)
    self.assertFalse(np.allclose(out_masked[1, 0], 0.0, atol=1e-3))


# =================================================================================================
# Decoder backbone, scan parity, and m3 registration
# =================================================================================================


def _get_mini_config(
    scan_layers: bool = False,
    dtype: str = "float32",
    weight_dtype: str = "float32",
    **kwargs,
):
  """Builds a test config initialized from the qwen3.8-flash-next-mini `ModelConfig` preset."""
  return pyconfig.initialize(
      [None, f"{maxtext_globals.MAXTEXT_CONFIGS_DIR}/base.yml"],
      model_name="qwen3.8-flash-next-mini",
      override_model_config=True,
      scan_layers=scan_layers,
      packing=False,
      dtype=dtype,
      weight_dtype=weight_dtype,
      run_name="backbone_test",
      **kwargs,
  )


def _copy_hf_weights_to_jax(hf_model, jax_model):
  """Copies weights from PyTorch Qwen4ExpForCausalLM to Qwen3_8FlashNextModel."""
  d, pm = jax_model.decoder, hf_model.model

  def to_j(t, tr=False):
    return jnp.array(t.detach().cpu().numpy().T if tr else t.detach().cpu().numpy())

  def cp(dst, src, *keys, tr=True, attr="kernel"):
    for k in keys:
      getattr(getattr(dst, k), attr)[...] = to_j(getattr(src, k).weight, tr)

  def cp_stacked(dst, srcs, *keys, tr=True, attr="kernel"):
    for k in keys:
      getattr(getattr(dst, k), attr)[...] = jnp.stack([to_j(getattr(s, k).weight, tr) for s in srcs], axis=0)

  def copy_layer(jl, pl):
    for jh, ph in (
        (jl.attn_hyper_connection, pl.attn_hyper_connection),
        (jl.mlp_hyper_connection, pl.mlp_hyper_connection),
    ):
      cp(jh, ph, "input_mix_weight_down", "input_mix_weight_up", "block_inject_weight")
      cp(jh, ph, "hc_norm", tr=False, attr="scale")
    if jl.ple is not None:
      jl.ple.ple_embedding.ngram_embedding.embedding[...] = to_j(pl.ple.ple_embedding.ngram_embedding.weight)
      jl.ple.conv1d.kernel[...] = jnp.array(pl.ple.conv1d.weight.detach().cpu().permute(2, 1, 0).numpy())
      cp(jl.ple, pl.ple, "norm_key", "norm_query", "norm_conv", tr=False, attr="scale")
      cp(jl.ple, pl.ple, "key_proj", "value_proj")
    if jl.layer_type == "linear_attention":
      cp(jl.linear_attn, pl.linear_attn, "in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a", "out_proj")
      jl.linear_attn.A_log[...], jl.linear_attn.dt_bias[...] = to_j(pl.linear_attn.A_log), to_j(pl.linear_attn.dt_bias)
      cp(jl.linear_attn, pl.linear_attn, "norm", tr=False, attr="scale")
      jl.linear_attn.conv1d.kernel[...] = jnp.array(pl.linear_attn.conv1d.weight.detach().cpu().permute(2, 1, 0).numpy())
    else:
      cp(jl.self_attn, pl.self_attn, "q_proj", "k_proj", "v_proj", "o_proj")
      cp(jl.self_attn, pl.self_attn, "q_norm", "k_norm", tr=False, attr="scale")
      cp(jl.self_attn.indexer, pl.self_attn.indexer, "q_layernorm", "k_layernorm", tr=False, attr="scale")
      cp(jl.self_attn.indexer, pl.self_attn.indexer, "index_qk_proj")
    for d_l, w in (
        (jl.mlp.gate.linear, pl.mlp.gate.weight),
        (jl.mlp.shared_expert_gate, pl.mlp.shared_expert_gate.weight),
    ):
      d_l.kernel[...] = to_j(w, True)
    jl.mlp.experts.down_proj[...] = jnp.swapaxes(to_j(pl.mlp.experts.down_proj), -1, -2)
    jl.mlp.experts.gate_up_proj[...] = jnp.swapaxes(to_j(pl.mlp.experts.gate_up_proj), -1, -2).reshape(
        jl.mlp.experts.gate_up_proj.shape
    )
    cp(jl.mlp.shared_expert, pl.mlp.shared_expert, "gate_proj", "up_proj", "down_proj")

  def copy_stacked_slot(jl, pls):
    for jh_name in ("attn_hyper_connection", "mlp_hyper_connection"):
      jh = getattr(jl, jh_name)
      phs = [getattr(pl, jh_name) for pl in pls]
      cp_stacked(jh, phs, "input_mix_weight_down", "input_mix_weight_up", "block_inject_weight")
      cp_stacked(jh, phs, "hc_norm", tr=False, attr="scale")
    if jl.layer_type == "linear_attention":
      pls_la = [pl.linear_attn for pl in pls]
      cp_stacked(jl.linear_attn, pls_la, "in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a", "out_proj")
      jl.linear_attn.A_log[...] = jnp.stack([to_j(p.A_log) for p in pls_la], axis=0)
      jl.linear_attn.dt_bias[...] = jnp.stack([to_j(p.dt_bias) for p in pls_la], axis=0)
      cp_stacked(jl.linear_attn, pls_la, "norm", tr=False, attr="scale")
      jl.linear_attn.conv1d.kernel[...] = jnp.stack(
          [jnp.array(p.conv1d.weight.detach().cpu().permute(2, 1, 0).numpy()) for p in pls_la], axis=0
      )
    else:
      pls_sa = [pl.self_attn for pl in pls]
      cp_stacked(jl.self_attn, pls_sa, "q_proj", "k_proj", "v_proj", "o_proj")
      cp_stacked(jl.self_attn, pls_sa, "q_norm", "k_norm", tr=False, attr="scale")
      pls_idx = [p.indexer for p in pls_sa]
      cp_stacked(jl.self_attn.indexer, pls_idx, "q_layernorm", "k_layernorm", tr=False, attr="scale")
      cp_stacked(jl.self_attn.indexer, pls_idx, "index_qk_proj")
    jl.mlp.gate.linear.kernel[...] = jnp.stack([to_j(pl.mlp.gate.weight, True) for pl in pls], axis=0)
    jl.mlp.shared_expert_gate.kernel[...] = jnp.stack(
        [to_j(pl.mlp.shared_expert_gate.weight, True) for pl in pls], axis=0
    )
    jl.mlp.experts.down_proj[...] = jnp.stack(
        [jnp.swapaxes(to_j(pl.mlp.experts.down_proj), -1, -2) for pl in pls], axis=0
    )
    jl.mlp.experts.gate_up_proj[...] = jnp.stack(
        [
            jnp.swapaxes(to_j(pl.mlp.experts.gate_up_proj), -1, -2).reshape(jl.mlp.experts.gate_up_proj.shape[1:])
            for pl in pls
        ],
        axis=0,
    )
    cp_stacked(jl.mlp.shared_expert, [pl.mlp.shared_expert for pl in pls], "gate_proj", "up_proj", "down_proj")

  d.token_embedder.embedding[...] = to_j(pm.embed_tokens.weight)
  jax_model.lm_head.kernel[...] = to_j(hf_model.lm_head.weight, True)
  cp(d.hyper_connection_mixer, pm.hyper_connection_mixer, "input_mix_weight_down", "input_mix_weight_up")
  cp(d.hyper_connection_mixer, pm.hyper_connection_mixer, "hc_norm", tr=False, attr="scale")
  slot_names = ("gdn_0", "gdn_1", "gdn_2", "qsa_3")
  for k, name in enumerate(slot_names):
    copy_layer(getattr(d.first_cycle, name), pm.layers[k])
  if d.cycles is not None:
    for k, name in enumerate(slot_names):
      copy_stacked_slot(getattr(d.cycles, name), [pm.layers[4 * c + k] for c in range(1, d.num_cycles)])


def _make_matching_hf_config(c) -> Any:
  """Constructs matching HuggingFace configuration from MaxText mini config."""
  if configuration_qwen4_exp is None:
    raise RuntimeError("transformers qwen4_exp not available")
  l = int(c.num_decoder_layers)
  rp = {
      "rope_theta": float(c.rope_max_timescale),
      "partial_rotary_factor": float(c.partial_rotary_factor),
      "mrope_interleaved": True,
      "mrope_section": list(c.mrope_section),
  }
  return configuration_qwen4_exp.Qwen4ExpTextConfig(
      vocab_size=int(c.vocab_size),
      hidden_size=int(c.emb_dim),
      num_hidden_layers=l,
      head_dim=int(c.head_dim),
      num_attention_heads=int(c.num_query_heads),
      num_key_value_heads=int(c.num_kv_heads),
      hc_count=int(c.hc_count),
      shared_expert_intermediate_size=int(c.mlp_dim),
      moe_intermediate_size=int(c.moe_mlp_dim),
      attention_bias=False,
      num_experts=int(c.num_experts),
      num_experts_per_tok=int(c.num_experts_per_tok),
      hc_lowrank=int(c.hc_lowrank),
      norm_topk_prob=bool(c.norm_topk_prob),
      output_gate_type=str(c.gdn_output_gate_activation),
      attention_dropout=0.0,
      layer_types=(["linear_attention"] * 3 + ["full_attention"]) * (l // 4),
      rope_parameters=rp,
      ple_layer_ids=[2],
      linear_num_key_heads=int(c.gdn_num_key_heads),
      linear_num_value_heads=int(c.gdn_num_value_heads),
      linear_key_head_dim=int(c.gdn_key_head_dim),
      linear_value_head_dim=int(c.gdn_value_head_dim),
      linear_conv_kernel_dim=int(c.gdn_conv_kernel_dim),
      indexer_compress_ratio=int(c.index_select_block_size),
      indexer_n_heads=int(c.index_n_heads),
      indexer_kv_heads=int(c.index_kv_heads),
      indexer_head_dim=int(c.index_head_dim),
      indexer_budget=int(c.index_select_budget),
      rms_norm_eps=float(c.normalization_layer_epsilon),
      seed=int(c.ple_seed),
      ple_embed_dim=int(c.ple_embed_dim),
      ple_conv_kernel_size=int(c.ple_conv_kernel_size),
      ngram_size=int(c.ngram_size),
      heads_per_ngram=int(c.heads_per_ngram),
      ngram_vocab_size_base=int(c.ngram_vocab_size_base),
      eos_token_id=int(c.ple_eos_token_id),
      make_ngram_vocab_size_divisible_by=int(c.make_ngram_vocab_size_divisible_by),
  )


def _jit_forward(**call_kwargs):
  """Returns `nnx.jit((model, tokens, positions, segment_ids) -> model(...))` with static `call_kwargs`.

  The backbone tests run 4-8 layer GDN + MoE + QSA models; eager calls dispatch every op separately (minutes per
  forward on CPU), while a jitted forward compiles once per model graph.
  """
  return nnx.jit(lambda m, t, p, s: m.forward_with_details(t, decoder_positions=p, decoder_segment_ids=s, **call_kwargs))


@pytest.mark.cpu_only
class Qwen3_8BackboneTest(_SingleDeviceMeshTestCase):
  """Backbone tests for scanned/unscanned parity and PyTorch reference match."""

  def test_scanned_vs_unscanned_parity_2_cycles(self):
    """Verifies scanned vs unscanned parity, 2-segment inputs, and registry dispatch."""
    cu, cs = (_get_mini_config(scan_layers=s, base_num_decoder_layers=8) for s in (False, True))
    mu, ms = (m3_models.create_model(c, mesh=None) for c in (cu, cs))
    self.assertIsInstance(mu, modeling_qwen3_8_flash_next.Qwen3_8FlashNextModel)
    self.assertTrue({"qwen3.8-flash-next", "qwen3.8-flash-next-mini", "qwen4-35b-a3b"}.issubset(m3_models.MODEL_REGISTRY))
    modeling_qwen3_8_flash_next.copy_unscanned_to_scanned(mu, ms)
    toks = jnp.array([[3, 17, 42, 88, 3, 50, 61, 99]], dtype=jnp.int32)
    pos, cmask = jnp.broadcast_to(jnp.arange(8, dtype=jnp.int32), (1, 8)), jnp.ones((1, 8), dtype=jnp.int32)
    fwd_aux, fwd = _jit_forward(return_aux=True), _jit_forward()
    (lu, au), (ls, as_) = (fwd_aux(m, toks, pos, cmask) for m in (mu, ms))
    # 8 fp32 layers of GDN + MoE + QSA accumulate rounding near 1e-5, so cross-path checks use atol=5e-5.
    np.testing.assert_allclose(lu, ls, atol=5e-5, rtol=1e-5)
    jax.tree.map(lambda u, s: np.testing.assert_allclose(u, s, atol=5e-5, rtol=1e-5), au, as_)
    s2 = cmask.at[:, 4:].set(2)
    np.testing.assert_allclose(fwd(mu, toks, None, s2), fwd(ms, toks, None, s2), atol=5e-5, rtol=1e-5)

    logits_hs, pre_mixer = _jit_forward(return_hidden_states=True)(mu, toks, pos, cmask)
    self.assertEqual(pre_mixer.shape, (1, 8, int(cu.hc_count) * int(cu.emb_dim)))
    np.testing.assert_allclose(
        mu.lm_head(mu.decoder.hyper_connection_mixer.mix_input(pre_mixer)), logits_hs, atol=1e-5, rtol=1e-5
    )
    np.testing.assert_allclose(logits_hs, lu, atol=1e-5, rtol=1e-5)

  def test_scanned_vs_unscanned_bfloat16_parity(self):
    """Verifies scanned vs unscanned parity under bfloat16."""
    cu = _get_mini_config(
        scan_layers=False,
        base_num_decoder_layers=8,
        dtype="bfloat16",
        weight_dtype="bfloat16",
        num_experts=2,
        num_experts_per_tok=2,
        index_select_budget=64,
    )
    cs = _get_mini_config(
        scan_layers=True,
        base_num_decoder_layers=8,
        dtype="bfloat16",
        weight_dtype="bfloat16",
        num_experts=2,
        num_experts_per_tok=2,
        index_select_budget=64,
    )
    mu, ms = (m3_models.create_model(c, mesh=None) for c in (cu, cs))
    modeling_qwen3_8_flash_next.copy_unscanned_to_scanned(mu, ms)
    toks = jnp.array([[3, 17, 42, 88]], dtype=jnp.int32)
    pos, cmask = jnp.broadcast_to(jnp.arange(4, dtype=jnp.int32), (1, 4)), jnp.ones((1, 4), dtype=jnp.int32)
    fwd = _jit_forward()
    out_u = fwd(mu, toks, pos, cmask)
    out_s = fwd(ms, toks, pos, cmask)
    self.assertEqual(out_u.dtype, jnp.bfloat16)
    self.assertEqual(out_s.dtype, jnp.bfloat16)
    self.assertTrue(jnp.all(jnp.isfinite(out_u)))
    self.assertTrue(jnp.all(jnp.isfinite(out_s)))
    # Scanned and unscanned paths compile to different XLA programs, so bf16
    # rounding diverges across 4 layers and a handful of elements drift by up to
    # ~0.2. Exact cross-path logic is covered by the fp32 parity test above; here
    # bound the element-wise and mean error so gross bf16 regressions still fail
    # without depending on exact fusion decisions.
    # TODO: Follow up with the XLA team on the bf16 drift introduced by the
    # ReshapeMover change that keeps data-reordering rearranges before widening converts,
    # and tighten these bounds again if it is resolved.
    out_u32, out_s32 = np.asarray(out_u, np.float32), np.asarray(out_s, np.float32)
    np.testing.assert_allclose(out_u32, out_s32, atol=2.5e-1, rtol=1e-1)
    self.assertLess(float(np.mean(np.abs(out_u32 - out_s32))), 5e-2)

  def test_scanned_cycles_fail_fast_validation(self):
    """Verifies fail-fast validation in scanned cycle construction."""
    with self.assertRaises(ValueError):
      c = _get_mini_config(scan_layers=True, ple_layer_id=2)
      m3_models.create_model(c, mesh=None)
    with self.assertRaises(ValueError):
      c = _get_mini_config(scan_layers=True, inhomogeneous_layer_cycle_interval=2)
      m3_models.create_model(c, mesh=None)
    with self.assertRaises(ValueError):
      c = _get_mini_config(scan_layers=True, base_num_decoder_layers=6)
      m3_models.create_model(c, mesh=None)

  def test_qwen4_35b_a3b_preset_and_m3_guard(self):
    """Verifies YAML-free `qwen4-35b-a3b` preset resolution, `use_m3_model` guard, and `mtp_num_layers=0` forward."""
    base_yml = f"{maxtext_globals.MAXTEXT_CONFIGS_DIR}/base.yml"
    full_cfg = pyconfig.initialize(
        [None, base_yml],
        model_name="qwen4-35b-a3b",
        run_name="qwen4_preset_test",
        skip_jax_distributed_system=True,
    )
    self.assertTrue(full_cfg.use_m3_model)
    self.assertEqual(full_cfg.emb_dim, 2048)
    self.assertEqual(full_cfg.num_decoder_layers, 40)
    self.assertEqual(full_cfg.num_experts, 256)
    self.assertEqual(full_cfg.num_experts_per_tok, 8)
    self.assertEqual(full_cfg.hc_lowrank, 256)
    self.assertEqual(full_cfg.ngram_vocab_size_base, 10_000_000)
    self.assertEqual(full_cfg.make_ngram_vocab_size_divisible_by, 512)
    self.assertEqual(full_cfg.mtp_num_layers, 0)
    preset = m3_models.get_model_config("qwen4-35b-a3b")
    self.assertEqual(type(preset).from_config(full_cfg), preset)

    with self.assertRaisesRegex(ValueError, "qwen4-35b-a3b requires use_m3_model=True"):
      pyconfig.initialize(
          [None, base_yml],
          model_name="qwen4-35b-a3b",
          override_model_config=True,
          use_m3_model=False,
          run_name="qwen4_guard_test",
          skip_jax_distributed_system=True,
      )

    cs = m3_test_utils.tiny_config(
        "qwen4-35b-a3b",
        scan_layers=True,
        packing=False,
        dtype="float32",
        weight_dtype="float32",
        run_name="qwen4_mini_test",
    )
    ms = m3_models.create_model(cs, mesh=None)
    self.assertIsInstance(ms, modeling_qwen3_8_flash_next.Qwen3_8FlashNextModel)
    self.assertIsNone(ms.mtp)
    toks = jnp.array([[3, 17, 42, 88, 3, 50, 61, 99]], dtype=jnp.int32)
    pos, cmask = jnp.broadcast_to(jnp.arange(8, dtype=jnp.int32), (1, 8)), jnp.ones((1, 8), dtype=jnp.int32)
    ls = _jit_forward()(ms, toks, pos, cmask)
    self.assertEqual(ls.shape, (1, 8, cs.vocab_size))
    self.assertTrue(np.all(np.isfinite(np.array(ls))))

  def test_copy_unscanned_to_scanned_validation(self):
    """Verifies copy_unscanned_to_scanned rejects mismatched layer counts and PLE placement."""
    ms = m3_models.create_model(_get_mini_config(scan_layers=True, base_num_decoder_layers=4), mesh=None)
    for cu in (
        _get_mini_config(scan_layers=False, base_num_decoder_layers=8),
        _get_mini_config(scan_layers=False, base_num_decoder_layers=4, use_ple_layer=False),
    ):
      with self.assertRaises(ValueError):
        modeling_qwen3_8_flash_next.copy_unscanned_to_scanned(m3_models.create_model(cu, mesh=None), ms)
    with self.assertRaises(ValueError):
      modeling_qwen3_8_flash_next.copy_unscanned_to_scanned(ms, ms)

  def test_scan_remat_matches_no_remat(self):
    """Verifies the checkpointed scanned cycle (remat) matches the uncheckpointed one (loss and gradients)."""
    cfgs = [_get_mini_config(scan_layers=True, base_num_decoder_layers=8, remat_policy=p) for p in ("full", "none")]
    m_remat, m_plain = (m3_models.create_model(c, mesh=None) for c in cfgs)
    m_remat.decoder.set_remat(jax.checkpoint_policies.nothing_saveable)
    nnx.update(m_plain, nnx.state(m_remat))
    self.assertTrue(m_remat.decoder.remat)
    self.assertFalse(m_plain.decoder.remat)
    toks = jnp.array([[3, 17, 42, 88, 3, 50, 61, 99]], dtype=jnp.int32)
    targets = jnp.array([[17, 42, 88, 3, 50, 61, 99, 5]], dtype=jnp.int32)
    seg = jnp.ones((1, 8), dtype=jnp.int32).at[:, 4:].set(2)

    def loss_fn(model):
      loss, _ = modeling_qwen3_8_flash_next.compute_total_loss(
          model, toks, targets, segment_ids=seg, router_aux_coeff=0.01, use_mtp=False
      )
      return loss

    def loss_and_grad(model, expect_remat):
      with mock.patch.object(jax, "checkpoint", wraps=jax.checkpoint) as checkpoint:
        # A fresh nnx.jit per call so tracing (where jax.checkpoint is applied) happens inside this patch.
        out = nnx.jit(nnx.value_and_grad(loss_fn))(model)
      # The scan body is the only jax.checkpoint in the model, so only the remat path may wrap it.
      self.assertEqual(checkpoint.called, expect_remat)
      return out

    (l_remat, g_remat), (l_plain, g_plain) = loss_and_grad(m_remat, True), loss_and_grad(m_plain, False)
    np.testing.assert_allclose(l_remat, l_plain, atol=1e-6, rtol=1e-6)
    # Recomputing the cycle in the backward pass changes XLA's fusion/accumulation order, so allow f32 noise.
    jax.tree.map(lambda a, b: np.testing.assert_allclose(a, b, atol=1e-4, rtol=1e-4), g_remat, g_plain)

  def test_shard_batch_skips_indivisible_batches(self):
    """Verifies shard_batch constrains evenly divisible batches and leaves indivisible ones unconstrained."""
    if len(jax.devices()) < 4:
      self.skipTest("Needs 4 devices (e.g. XLA_FLAGS=--xla_force_host_platform_device_count=4).")
    mesh = jax.sharding.Mesh(np.array(jax.devices()[:4]), ("fsdp",))
    with jax.set_mesh(mesh):
      for batch, constrained in ((8, True), (3, False), (1, False)):
        jaxpr = str(jax.make_jaxpr(modeling_qwen3_8_flash_next.shard_batch)(jnp.zeros((batch, 16))))
        self.assertEqual("sharding_constraint" in jaxpr, constrained, msg=f"batch={batch}")

    class _EpCpBatchLenSharding(modeling_qwen3_8_flash_next.DefaultSharding):
      """Maps activation batch onto fsdp and length onto expert."""

      def map_axis(self, axis, tensor_name, tensor_type):
        if tensor_type == modeling_qwen3_8_flash_next.TensorType.ACTIVATION:
          if axis == "batch":
            return ("fsdp",)
          if axis == "length":
            return ("expert",)
        return super().map_axis(axis, tensor_name, tensor_type)

    mesh_ep = jax.sharding.Mesh(np.array(jax.devices()[:4]).reshape(2, 2), ("fsdp", "expert"))
    ep_sharding = _EpCpBatchLenSharding()
    with jax.set_mesh(mesh_ep):
      jaxpr_ep = str(
          jax.make_jaxpr(lambda a: modeling_qwen3_8_flash_next.shard_batch(a, ep_sharding))(jnp.zeros((4, 16, 8)))
      )
      self.assertIn("spec=P('fsdp', 'expert', None)", jaxpr_ep)

  @unittest.skipUnless(_HAS_QWEN4_EXP, "requires internal transformers qwen4_exp")
  def test_pytorch_full_model_weight_copy_parity(self):
    """Verifies fp32 forward parity against HuggingFace Qwen4ExpForCausalLM."""
    self.assertIsNotNone(torch)
    self.assertIsNotNone(modeling_qwen4_exp)
    self.assertIsNotNone(configuration_qwen4_exp)
    cu, cs = (_get_mini_config(scan_layers=s, base_num_decoder_layers=8) for s in (False, True))
    mu, ms = (m3_models.create_model(c, mesh=None) for c in (cu, cs))
    torch.manual_seed(0)
    hf_model = modeling_qwen4_exp.Qwen4ExpForCausalLM(_make_matching_hf_config(cu)).eval()
    with torch.no_grad():
      for layer in hf_model.model.layers:
        if hasattr(layer, "ple") and layer.ple is not None:
          layer.ple.conv1d.weight.normal_(std=0.02)
      for mod in hf_model.modules():
        if type(mod).__name__.endswith("RMSNorm") and hasattr(mod, "weight") and mod.weight is not None:
          mod.weight.normal_(std=0.02)
    _copy_hf_weights_to_jax(hf_model, mu)
    modeling_qwen3_8_flash_next.copy_unscanned_to_scanned(mu, ms)
    input_ids = np.array([[10, 20, 3, 40, 50, 60, 3, 70], [5, 3, 15, 25, 35, 45, 55, 65]], dtype=np.int64)
    hf_masks = {}
    for idx in (3, 7):
      hf_model.model.layers[idx].self_attn.indexer.register_forward_hook(
          lambda _, __, o, i=idx: hf_masks.__setitem__(i, o)
      )
    pt_out = hf_model(torch.from_numpy(input_ids), output_router_logits=True)
    fwd_aux = _jit_forward(return_aux=True)
    (lu, au), (ls, as_) = (fwd_aux(m, jnp.array(input_ids, dtype=jnp.int32), None, None) for m in (mu, ms))
    for out in (lu, ls):
      np.testing.assert_allclose(np.array(out), pt_out.logits.detach().cpu().numpy(), atol=5e-5, rtol=1e-5)
    for i, topk in enumerate(
        torch.topk(l.view(2, 8, -1), k=2, dim=-1).indices.cpu().numpy() for l in pt_out.router_logits
    ):
      for aux in (au, as_):
        np.testing.assert_array_equal(np.array(aux[i]["router_indices"]), topk)
    for l_idx in (3, 7):
      mask, jax_b = hf_masks[l_idx].detach().cpu().numpy(), np.array(au[l_idx]["selected_block_indices"])
      for b, q in ((b, q) for b in range(2) for q in range(3, 8)):
        n_complete = (q + 1) // 4
        if mask.ndim == 3:
          hf_sel = {int(t) // 4 for t in mask[b, q] if 0 <= int(t) < n_complete * 4}
        else:
          bool_mask = mask if mask.dtype == bool else (mask == 0.0)
          hf_sel = {m for m in range(n_complete) if np.all(bool_mask[b, 0, q, m * 4 : (m + 1) * 4])}
        self.assertEqual(hf_sel, {int(idx) for idx in jax_b[b, q] if idx >= 0})

  def test_kernel_path_flags_match_defaults_end_to_end(self):
    """Verifies the TPU kernel-path config flags match the reference paths end-to-end on the mini backbone."""
    common_kw = {
        "scan_layers": True,
        "base_num_decoder_layers": 4,
        "num_experts": 2,
        "num_experts_per_tok": 2,
        "use_ple_layer": False,
        "index_select_budget": 64,
        "sparse_matmul": True,
    }
    cfg_default = _get_mini_config(**common_kw)
    self.assertEqual(
        (
            cfg_default.gdn_chunk_inverse,
            cfg_default.qsa_indexer_mask,
            cfg_default.qsa_attention_kernel,
        ),
        ("block_doubling", "gather", "dense"),
    )
    # Reference paths (triangular solve, gather mask, dense attention, dense MoE) vs. the TPU kernel paths.
    cfg_base = _get_mini_config(**common_kw, gdn_chunk_inverse="solve")
    cfg_opt = _get_mini_config(
        **common_kw,
        gdn_chunk_inverse="block_doubling",
        qsa_indexer_mask="reshape",
        qsa_attention_kernel="flash",
    )
    mod_base = m3_models.create_model(cfg_base, mesh=None)
    mod_opt = m3_models.create_model(cfg_opt, mesh=None)
    nnx.update(mod_opt, nnx.state(mod_base))

    toks = jnp.array([[3, 17, 42, 88, 3, 50, 61, 99]], dtype=jnp.int32)
    pos = jnp.broadcast_to(jnp.arange(8, dtype=jnp.int32), (1, 8))
    seg = jnp.array([[1, 1, 1, 1, 2, 2, 2, 2]], dtype=jnp.int32)

    fwd_aux = _jit_forward(return_aux=True)
    logits_base, aux_base = fwd_aux(mod_base, toks, pos, seg)
    logits_opt, aux_opt = fwd_aux(mod_opt, toks, pos, seg)
    np.testing.assert_allclose(np.array(logits_opt), np.array(logits_base), rtol=1e-4, atol=1e-4)
    jax.tree.map(
        lambda b, o: np.testing.assert_allclose(np.array(o), np.array(b), rtol=1e-4, atol=1e-4), aux_base, aux_opt
    )


# =================================================================================================
# MTP draft block and integrated loss
# =================================================================================================


# pylint: disable=no-name-in-module


def _create_mini_config(
    num_layers: int = 4, mtp_num_layers: int = 1, scan_layers: bool = False, dtype=jnp.float32, **kwargs: Any
) -> types.SimpleNamespace:
  """Creates a mini-twin config SimpleNamespace for fast MTP and loss unit testing."""
  base = {
      "emb_dim": 64,
      "num_decoder_layers": num_layers,
      "vocab_size": 128,
      "eos_token_id": 127,
      "ple_eos_token_id": 127,
      "hc_count": 4,
      "hc_lowrank": 16,
      "scan_layers": scan_layers,
      "dtype": dtype,
      "weight_dtype": dtype,
      "normalization_layer_epsilon": 1e-6,
      "inhomogeneous_layer_cycle_interval": 4,
      "gdn_num_key_heads": 2,
      "gdn_num_value_heads": 4,
      "gdn_key_head_dim": 16,
      "gdn_value_head_dim": 16,
      "gdn_conv_kernel_dim": 4,
      "gdn_chunk_size": 16,
      "num_query_heads": 4,
      "num_kv_heads": 1,
      "head_dim": 16,
      "partial_rotary_factor": 0.25,
      "rope_max_timescale": 1e4,
      "mrope_section": (1, 1, 0),
      "index_n_heads": 2,
      "index_kv_heads": 1,
      "index_head_dim": 16,
      "index_select_budget": 32,
      "index_select_block_size": 4,
      "moe_mlp_dim": 32,
      "mlp_dim": 32,
      "num_experts": 4,
      "num_experts_per_tok": 2,
      "norm_topk_prob": True,
      "routed_scaling_factor": 1.0,
      "use_ple_layer": False,
      "heads_per_ngram": 2,
      "ple_seed": 0,
      "ple_kernel_size": 3,
      "split_ngram_parts": 2,
      "ple_hash_seed": 0,
      "ngram_vocab_size_base": 500,
      "mtp_num_layers": mtp_num_layers,
      "mtp_num_streams": 4,
      "mtp_loss_scaling_factor": 0.1,
      "load_balance_loss_weight": 0.001,
      "gdn_output_gate_activation": "silu",
      "gdn_chunk_inverse": "block_doubling",
      "gdn_kernel_backend": "auto",
      "qsa_indexer_mask": "gather",
      "qsa_attention_kernel": "dense",
      "ple_layer_ids": [],
  }
  base.update(kwargs)
  return types.SimpleNamespace(**base)


def _copy_layer_and_mixer_weights(pt_layer, pt_mixer, jx_layer, jx_mixer):
  """Copies decoder layer and mixer parameters from PyTorch to JAX modules."""

  def to_j(t, tr=False):
    return jnp.array(t.detach().cpu().numpy().T if tr else t.detach().cpu().numpy())

  def cp(dst, src, *keys, tr=True, attr="kernel"):
    for k in keys:
      getattr(getattr(dst, k), attr).value = to_j(getattr(src, k).weight, tr)

  for jh, ph in (
      (jx_layer.attn_hyper_connection, pt_layer.attn_hyper_connection),
      (jx_layer.mlp_hyper_connection, pt_layer.mlp_hyper_connection),
  ):
    cp(jh, ph, "input_mix_weight_down", "input_mix_weight_up", "block_inject_weight")
    cp(jh, ph, "hc_norm", tr=False, attr="scale")
  cp(jx_layer.self_attn, pt_layer.self_attn, "q_proj", "k_proj", "v_proj", "o_proj")
  cp(jx_layer.self_attn, pt_layer.self_attn, "q_norm", "k_norm", tr=False, attr="scale")
  cp(jx_layer.self_attn.indexer, pt_layer.self_attn.indexer, "q_layernorm", "k_layernorm", tr=False, attr="scale")
  cp(jx_layer.self_attn.indexer, pt_layer.self_attn.indexer, "index_qk_proj")
  for d_l, w in (
      (jx_layer.mlp.gate.linear, pt_layer.mlp.gate.weight),
      (jx_layer.mlp.shared_expert_gate, pt_layer.mlp.shared_expert_gate.weight),
  ):
    d_l.kernel.value = to_j(w, True)
  jx_layer.mlp.experts.down_proj.value = jnp.swapaxes(to_j(pt_layer.mlp.experts.down_proj), -1, -2)
  jx_layer.mlp.experts.gate_up_proj.value = jnp.swapaxes(to_j(pt_layer.mlp.experts.gate_up_proj), -1, -2).reshape(
      jx_layer.mlp.experts.gate_up_proj.shape
  )
  cp(jx_layer.mlp.shared_expert, pt_layer.mlp.shared_expert, "gate_proj", "up_proj", "down_proj")
  cp(jx_mixer, pt_mixer, "input_mix_weight_down", "input_mix_weight_up")
  cp(jx_mixer, pt_mixer, "hc_norm", tr=False, attr="scale")


@pytest.mark.cpu_only
class Qwen3_8MTPLossTest(_SingleDeviceMeshTestCase):

  def test_mtp_block_shapes_and_parity(self):
    cfg = _create_mini_config()
    block = modeling_qwen3_8_flash_next.Qwen3_8MTPBlock(cfg, rngs=nnx.Rngs(params=0))
    self.assertEqual((block.pre_fc_norm_embedding.scale.shape, block.pre_fc_norm_hidden.scale.shape), ((64,), (256,)))
    self.assertEqual((block.fc_embedding.kernel.shape, block.fc_hidden.kernel.shape), ((64, 64), (64, 64)))
    b, s, c, d = 2, 8, 4, 64
    hc_hidden = jax.random.normal(jax.random.PRNGKey(1), (b, s, c * d))
    next_embeds = jax.random.normal(jax.random.PRNGKey(2), (b, s, d))
    out = block(hc_hidden, next_embeds)
    assert isinstance(out, jax.Array)
    self.assertEqual(out.shape, (b, s, d))
    e_proj = block.fc_embedding(block.pre_fc_norm_embedding(next_embeds))
    h_proj = block.fc_hidden(block.pre_fc_norm_hidden(hc_hidden).reshape(b, s, c, d))
    h_mtp_in = (h_proj + jnp.expand_dims(e_proj, axis=-2)).reshape(b, s, c * d)
    ref_out = block.hyper_connection_mixer.mix_input(block.layers_0(h_mtp_in, return_aux=False))
    np.testing.assert_allclose(out, ref_out, rtol=1e-5, atol=1e-5)

  @unittest.skipUnless(_HAS_QWEN4_EXP, "requires internal transformers qwen4_exp")
  def test_pytorch_weight_copy_parity(self):
    assert torch is not None and modeling_qwen4_exp is not None and configuration_qwen4_exp is not None
    cfg, (b, s, c, dim) = _create_mini_config(), (2, 4, 4, 64)
    rp = {
        "rope_theta": float(cfg.rope_max_timescale),
        "partial_rotary_factor": float(cfg.partial_rotary_factor),
        "mrope_interleaved": True,
        "mrope_section": list(cfg.mrope_section),
    }
    hf_cfg = configuration_qwen4_exp.Qwen4ExpTextConfig(
        vocab_size=cfg.vocab_size,
        hidden_size=dim,
        num_hidden_layers=4,
        head_dim=cfg.head_dim,
        num_attention_heads=cfg.num_query_heads,
        num_key_value_heads=cfg.num_kv_heads,
        hc_count=c,
        shared_expert_intermediate_size=cfg.mlp_dim,
        moe_intermediate_size=cfg.moe_mlp_dim,
        attention_bias=False,
        num_experts=cfg.num_experts,
        num_experts_per_tok=cfg.num_experts_per_tok,
        hc_lowrank=cfg.hc_lowrank,
        norm_topk_prob=cfg.norm_topk_prob,
        output_gate_type=cfg.gdn_output_gate_activation,
        attention_dropout=0.0,
        layer_types=["linear_attention", "linear_attention", "linear_attention", "full_attention"],
        rope_parameters=rp,
        ple_layer_ids=[],
        linear_num_key_heads=cfg.gdn_num_key_heads,
        linear_num_value_heads=cfg.gdn_num_value_heads,
        linear_key_head_dim=cfg.gdn_key_head_dim,
        linear_value_head_dim=cfg.gdn_value_head_dim,
        linear_conv_kernel_dim=cfg.gdn_conv_kernel_dim,
        indexer_compress_ratio=cfg.index_select_block_size,
        indexer_n_heads=cfg.index_n_heads,
        indexer_kv_heads=cfg.index_kv_heads,
        indexer_head_dim=cfg.index_head_dim,
        indexer_budget=cfg.index_select_budget,
        rms_norm_eps=cfg.normalization_layer_epsilon,
        seed=cfg.ple_seed,
    )
    torch.manual_seed(42)
    pt_norm_emb, pt_norm_hid = (
        modeling_qwen4_exp.Qwen4ExpTextRMSNorm(d, group_size=None, eps=1e-6) for d in (dim, c * dim)
    )
    pt_fc_emb, pt_fc_hid = (torch.nn.Linear(dim, dim, bias=False) for _ in range(2))
    pt_layer = modeling_qwen4_exp.Qwen4ExpTextDecoderLayer(hf_cfg, layer_idx=3)
    pt_mixer = modeling_qwen4_exp.Qwen4ExpTextGatedResidual(hf_cfg, use_combine=False)

    with torch.no_grad():
      for p in (*pt_layer.parameters(), *pt_mixer.parameters()):
        p.normal_(std=0.02)

    jx_block = modeling_qwen3_8_flash_next.Qwen3_8MTPBlock(cfg, rngs=nnx.Rngs(params=0))
    jx_block.pre_fc_norm_embedding.scale.value = jnp.array(pt_norm_emb.weight.detach().cpu().numpy())
    jx_block.pre_fc_norm_hidden.scale.value = jnp.array(pt_norm_hid.weight.detach().cpu().numpy())
    jx_block.fc_embedding.kernel.value = jnp.array(pt_fc_emb.weight.detach().cpu().numpy().T)
    jx_block.fc_hidden.kernel.value = jnp.array(pt_fc_hid.weight.detach().cpu().numpy().T)
    _copy_layer_and_mixer_weights(pt_layer, pt_mixer, jx_block.layers_0, jx_block.hyper_connection_mixer)

    pt_hc, pt_nxt = torch.randn(b, s, c * dim), torch.randn(b, s, dim)
    pt_fused = pt_fc_hid(pt_norm_hid(pt_hc).view(b, s, c, dim)) + pt_fc_emb(pt_norm_emb(pt_nxt)).unsqueeze(-2)
    pt_mtp_in = pt_fused.view(b, s, c * dim)
    cos, sin = modeling_qwen4_exp.Qwen4ExpTextRotaryEmbedding(hf_cfg)(
        pt_mtp_in, torch.arange(s).unsqueeze(0).expand(b, -1)
    )
    if hasattr(modeling_qwen4_exp, "create_compression_mask"):
      pt_mask = torch.arange(s + 1, dtype=torch.long).unsqueeze(0).expand(b, -1)
    else:
      mask = torch.tril(torch.ones((b, 1, s, s), dtype=torch.bool))
      pt_mask = torch.where(mask, torch.zeros((), dtype=torch.float32), torch.finfo(torch.float32).min)
    pt_out = pt_mixer(pt_layer(pt_mtp_in, position_embeddings=(cos, sin), attention_mask=pt_mask)).detach().cpu().numpy()

    jx_out = np.array(
        jx_block(
            jnp.array(pt_hc.numpy()),
            jnp.array(pt_nxt.numpy()),
            positions=jnp.broadcast_to(jnp.arange(s, dtype=jnp.int32), (b, s)),
        )
    )
    self.assertGreater(np.max(np.abs(pt_out)), 0.0)
    np.testing.assert_allclose(jx_out, pt_out, rtol=1e-5, atol=1e-5)

  def test_checkpoint_pinned_shape_contract(self):
    cfg = _create_mini_config(
        emb_dim=2560,
        hc_count=4,
        hc_lowrank=320,
        head_dim=256,
        mrope_section=(11, 11, 10),
        index_head_dim=128,
        num_query_heads=24,
        num_kv_heads=2,
        index_n_heads=4,
        index_kv_heads=1,
        num_experts=512,
        num_experts_per_tok=10,
        moe_mlp_dim=640,
        mlp_dim=640,
        use_ple_layer=True,
    )
    shapes = nnx.eval_shape(lambda: modeling_qwen3_8_flash_next.Qwen3_8MTPBlock(cfg, rngs=nnx.Rngs(params=0)))
    self.assertIsNone(shapes.layers_0.ple)
    self.assertEqual((shapes.fc_embedding.kernel.shape, shapes.fc_hidden.kernel.shape), ((2560, 2560), (2560, 2560)))
    self.assertEqual(
        (shapes.pre_fc_norm_embedding.scale.shape, shapes.pre_fc_norm_hidden.scale.shape), ((2560,), (10240,))
    )
    self.assertEqual(
        (
            shapes.hyper_connection_mixer.hc_norm.scale.shape,
            shapes.hyper_connection_mixer.input_mix_weight_down.kernel.shape,
            shapes.hyper_connection_mixer.input_mix_weight_up.kernel.shape,
        ),
        ((10240,), (10240, 320), (320, 10240)),
    )
    self.assertEqual(
        (shapes.layers_0.self_attn.q_norm.scale.shape, shapes.layers_0.self_attn.k_norm.scale.shape), ((256,), (256,))
    )
    self.assertEqual(
        (
            shapes.layers_0.self_attn.indexer.q_layernorm.scale.shape,
            shapes.layers_0.self_attn.indexer.k_layernorm.scale.shape,
        ),
        ((128,), (128,)),
    )
    self.assertEqual(
        (
            shapes.layers_0.mlp.experts.gate_up_proj.shape,
            shapes.layers_0.mlp.experts.down_proj.shape,
            shapes.layers_0.mlp.gate.linear.kernel.shape,
            shapes.layers_0.mlp.shared_expert_gate.kernel.shape,
            shapes.layers_0.mlp.shared_expert.gate_proj.kernel.shape,
            shapes.layers_0.mlp.shared_expert.up_proj.kernel.shape,
            shapes.layers_0.mlp.shared_expert.down_proj.kernel.shape,
        ),
        (
            (512, 2560, 2, 640),
            (512, 640, 2560),
            (2560, 512),
            (2560, 1),
            (2560, 640),
            (2560, 640),
            (640, 2560),
        ),
    )

  def test_phase_gating(self):
    cfg = _create_mini_config()
    model = modeling_qwen3_8_flash_next.Qwen3_8FlashNextModel(cfg, rngs=nnx.Rngs(params=0))
    self.assertIsNotNone(model.mtp)
    tokens = jax.random.randint(jax.random.PRNGKey(3), (2, 8), 0, 128)
    out = model(tokens)
    self.assertIsNotNone(out.logits)
    assert out.logits is not None
    self.assertEqual(out.logits.shape, (2, 8, 128))
    self.assertEqual(model.forward_with_details(tokens, return_mtp=False).shape, (2, 8, 128))
    logits, mtp_logits = model.forward_with_details(tokens, return_mtp=True)
    self.assertEqual((logits.shape, mtp_logits.shape), ((2, 8, 128), (2, 8, 128)))
    logits_aux, aux_dict = model.forward_with_details(tokens, return_mtp=True, return_aux=True)
    self.assertEqual(logits_aux.shape, (2, 8, 128))
    self.assertTrue({"layer_aux", "mtp_logits", "mtp_aux"}.issubset(aux_dict))
    self.assertIn("router_probs", aux_dict["mtp_aux"])

  def test_cross_entropy_loss(self):
    logits, targets = jnp.zeros((2, 4, 8), dtype=jnp.float32), jnp.zeros((2, 4), dtype=jnp.int32)
    np.testing.assert_allclose(modeling_qwen3_8_flash_next.cross_entropy_loss(logits, targets), np.log(8.0), rtol=1e-5)
    mask = jnp.array([[1.0, 1.0, 0.0, 0.0], [1.0, 1.0, 1.0, 1.0]], dtype=jnp.float32)
    np.testing.assert_allclose(
        modeling_qwen3_8_flash_next.cross_entropy_loss(logits, targets, mask=mask), np.log(8.0), rtol=1e-5
    )
    with self.assertRaises(ValueError):
      modeling_qwen3_8_flash_next.cross_entropy_loss(jnp.array([]), jnp.array([]))
    with self.assertRaises(ValueError):
      modeling_qwen3_8_flash_next.cross_entropy_loss(jnp.zeros((2, 4, 8)), jnp.zeros((2, 5), dtype=jnp.int32))
    with self.assertRaises(ValueError):
      modeling_qwen3_8_flash_next.cross_entropy_loss(
          jnp.zeros((2, 4, 8)), jnp.zeros((2, 4), dtype=jnp.int32), mask=jnp.zeros((2, 5))
      )

  def test_router_load_balancing_loss(self):
    b, s, e = 2, 4, 4
    r_probs, r_idx = jnp.full((b, s, e), 1.0 / e, dtype=jnp.float32), jnp.tile(
        jnp.array([0, 1], dtype=jnp.int32), (b, s, 1)
    )
    aux = [{"router_probs": r_probs, "router_indices": r_idx}]
    lb_loss = modeling_qwen3_8_flash_next.router_load_balancing_loss(aux, num_experts=e)
    self.assertTrue(jnp.isfinite(lb_loss) and lb_loss > 0.0)
    for bad_aux in (None, [], [{"bad": 1}]):
      with self.assertRaises(ValueError):
        modeling_qwen3_8_flash_next.router_load_balancing_loss(bad_aux, 4)

  def test_router_load_balancing_loss_hf_equivalence(self):
    b, s, e, k = 2, 8, 4, 2
    rng = np.random.default_rng(42)
    layer_aux = []
    for _ in range(3):
      logits = rng.standard_normal((b, s, e)).astype(np.float32)
      probs = np.exp(logits) / np.sum(np.exp(logits), axis=-1, keepdims=True)
      indices = np.argsort(-probs, axis=-1)[:, :, :k].astype(np.int32)
      layer_aux.append({"router_probs": jnp.array(probs), "router_indices": jnp.array(indices)})
    mtp_logits = rng.standard_normal((b, s, e)).astype(np.float32)
    mtp_probs = np.exp(mtp_logits) / np.sum(np.exp(mtp_logits), axis=-1, keepdims=True)
    mtp_indices = np.argsort(-mtp_probs, axis=-1)[:, :, :k].astype(np.int32)
    mtp_aux = {"router_probs": jnp.array(mtp_probs), "router_indices": jnp.array(mtp_indices)}

    mask = jnp.array([[1, 1, 1, 1, 1, 1, 0, 0], [1, 1, 1, 1, 0, 0, 0, 0]], dtype=jnp.float32)
    mtp_mask = jnp.pad(mask[:, 1:], ((0, 0), (0, 1)))

    aux_dict = {"layer_aux": layer_aux, "mtp_aux": mtp_aux}
    jax_loss = modeling_qwen3_8_flash_next.router_load_balancing_loss(
        aux_dict, num_experts=e, mask=mask, mtp_mask=mtp_mask
    )

    items = [(lay, mask) for lay in layer_aux] + [(mtp_aux, mtp_mask)]
    tokens_sum = np.zeros(e, dtype=np.float64)
    probs_sum = np.zeros(e, dtype=np.float64)
    total_tokens = 0.0
    for l_aux, l_mask in items:
      rp = np.array(l_aux["router_probs"], dtype=np.float64)
      ri = np.array(l_aux["router_indices"])
      lm = np.array(l_mask, dtype=np.float64)
      one_hot = np.zeros((*ri.shape, e), dtype=np.float64)
      np.put_along_axis(one_hot, np.expand_dims(ri, -1), 1.0, axis=-1)
      tokens_sum += np.sum(one_hot * lm[:, :, None, None], axis=(0, 1, 2))
      probs_sum += np.sum(rp * lm[:, :, None], axis=(0, 1))
      total_tokens += np.sum(lm)

    ref_loss = e * np.sum((tokens_sum / total_tokens) * (probs_sum / total_tokens))
    np.testing.assert_allclose(float(jax_loss), ref_loss, rtol=1e-5, atol=1e-5)

  def test_compute_total_loss_and_gradients(self):
    cfg = _create_mini_config()
    model = modeling_qwen3_8_flash_next.Qwen3_8FlashNextModel(cfg, rngs=nnx.Rngs(params=0))
    inp, tgt = (jax.random.randint(jax.random.PRNGKey(k), (2, 16), 0, 128) for k in (4, 5))
    # The backward pass compiles as one program; eager dispatch would compile each of its primitives separately.
    (total_l, metrics), grads = nnx.jit(
        nnx.value_and_grad(
            lambda m: modeling_qwen3_8_flash_next.compute_total_loss(
                m, inp, tgt, router_aux_coeff=0.001, mtp_loss_coeff=0.1, use_mtp=True
            ),
            has_aux=True,
        )
    )(model)
    self.assertTrue(jnp.isfinite(total_l))
    self.assertTrue({"total_loss", "primary_loss", "router_loss", "mtp_loss"}.issubset(metrics))
    self.assertGreater(jnp.sum(jnp.abs(grads.lm_head.kernel[...])), 0.0)
    self.assertGreater(jnp.sum(jnp.abs(grads.mtp.fc_embedding.kernel[...])), 0.0)
    self.assertGreater(jnp.sum(jnp.abs(grads.decoder.first_cycle.gdn_0.mlp.experts.gate_up_proj[...])), 0.0)
    self.assertGreater(jnp.sum(jnp.abs(grads.decoder.first_cycle.gdn_0.mlp.gate.linear.kernel[...])), 0.0)
    self.assertGreater(jnp.sum(jnp.abs(grads.mtp.layers_0.mlp.gate.linear.kernel[...])), 0.0)

  def test_compute_total_loss_single_token(self):
    cfg = _create_mini_config(num_layers=4)
    model = modeling_qwen3_8_flash_next.Qwen3_8FlashNextModel(cfg, rngs=nnx.Rngs(params=0))
    toks = jnp.array([[5]], dtype=jnp.int32)
    total_l, mets = modeling_qwen3_8_flash_next.compute_total_loss(model, toks, toks, use_mtp=True)
    self.assertTrue(jnp.isfinite(total_l))
    self.assertEqual(float(mets["mtp_loss"]), 0.0)

  def test_compute_total_loss_scanned(self):
    cfg_unscanned = _create_mini_config(num_layers=8, scan_layers=False)
    cfg_scanned = _create_mini_config(num_layers=8, scan_layers=True)
    unscanned_model = modeling_qwen3_8_flash_next.Qwen3_8FlashNextModel(cfg_unscanned, rngs=nnx.Rngs(params=0))
    scanned_model = modeling_qwen3_8_flash_next.Qwen3_8FlashNextModel(cfg_scanned, rngs=nnx.Rngs(params=42))
    modeling_qwen3_8_flash_next.copy_unscanned_to_scanned(unscanned_model, scanned_model)
    toks = jax.random.randint(jax.random.PRNGKey(6), (2, 8), 0, 128)
    loss_u, mets_u = modeling_qwen3_8_flash_next.compute_total_loss(
        unscanned_model, toks, toks, router_aux_coeff=0.001, use_mtp=True
    )
    loss_s, mets_s = modeling_qwen3_8_flash_next.compute_total_loss(
        scanned_model, toks, toks, router_aux_coeff=0.001, use_mtp=True
    )
    self.assertTrue(jnp.isfinite(loss_s))
    np.testing.assert_allclose(loss_u, loss_s, rtol=1e-5, atol=1e-5)
    for k, val_u in mets_u.items():
      np.testing.assert_allclose(val_u, mets_s[k], rtol=1e-5, atol=1e-5)

  def test_packed_document_boundary_mtp_loss(self):
    cfg = _create_mini_config()
    model = modeling_qwen3_8_flash_next.Qwen3_8FlashNextModel(cfg, rngs=nnx.Rngs(params=0))
    toks, seg_ids = jnp.array([[10, 20, 30, 40]], dtype=jnp.int32), jnp.array([[1, 1, 2, 0]], dtype=jnp.int32)
    toks_modified = jnp.array([[10, 20, 99, 40]], dtype=jnp.int32)
    _, m1 = modeling_qwen3_8_flash_next.compute_total_loss(model, toks, toks, segment_ids=seg_ids, use_mtp=True)
    _, m2 = modeling_qwen3_8_flash_next.compute_total_loss(
        model, toks_modified, toks_modified, segment_ids=seg_ids, use_mtp=True
    )
    np.testing.assert_allclose(float(m1["mtp_loss"]), float(m2["mtp_loss"]), rtol=1e-5)
    _, u1 = modeling_qwen3_8_flash_next.compute_total_loss(model, toks, toks, use_mtp=True)
    _, u2 = modeling_qwen3_8_flash_next.compute_total_loss(model, toks_modified, toks_modified, use_mtp=True)
    self.assertNotEqual(float(u1["mtp_loss"]), float(u2["mtp_loss"]))

  def test_document_boundary_next_tokens_masking(self):
    cfg = _create_mini_config()
    model = modeling_qwen3_8_flash_next.Qwen3_8FlashNextModel(cfg, rngs=nnx.Rngs(params=0))
    toks = jnp.array([[10, 20, 30, 40]], dtype=jnp.int32)
    seg_ids = jnp.array([[1, 1, 2, 0]], dtype=jnp.int32)
    logits, mtp_logits = model.forward_with_details(toks, decoder_segment_ids=seg_ids, return_mtp=True)
    self.assertEqual(logits.shape, (1, 4, 128))
    self.assertEqual(mtp_logits.shape, (1, 4, 128))
    same_seg = (seg_ids != 0) & (seg_ids == jnp.pad(seg_ids[:, 1:], ((0, 0), (0, 1))))
    self.assertTrue(bool(same_seg[0, 0]))
    self.assertFalse(bool(same_seg[0, 1]))
    self.assertFalse(bool(same_seg[0, 2]))
    self.assertFalse(bool(same_seg[0, 3]))

  def test_validations_and_error_handling(self):
    with self.assertRaises(ValueError):
      modeling_qwen3_8_flash_next.Qwen3_8FlashNextModel(_create_mini_config(mtp_num_layers=2), rngs=nnx.Rngs(params=0))
    model = modeling_qwen3_8_flash_next.Qwen3_8FlashNextModel(_create_mini_config(), rngs=nnx.Rngs(params=0))
    toks = jnp.array([[1, 2, 3, 4]], dtype=jnp.int32)
    with self.assertRaises(ValueError):
      model.forward_with_details(toks, return_mtp=True, return_hidden_states=True)

    block = modeling_qwen3_8_flash_next.Qwen3_8MTPBlock(_create_mini_config(), rngs=nnx.Rngs(params=0))
    with self.assertRaises(ValueError):
      block(jnp.zeros((2, 4, 100)), jnp.zeros((2, 4, 64)))
    with self.assertRaises(ValueError):
      block(jnp.zeros((2, 4, 256)), jnp.zeros((2, 4, 100)))

    cfg_no_aux = _create_mini_config()
    delattr(cfg_no_aux, "load_balance_loss_weight")
    model_no_aux = modeling_qwen3_8_flash_next.Qwen3_8FlashNextModel(cfg_no_aux, rngs=nnx.Rngs(params=0))
    with self.assertRaises(ValueError):
      modeling_qwen3_8_flash_next.compute_total_loss(model_no_aux, toks, toks)

    cfg_no_mtp = _create_mini_config()
    delattr(cfg_no_mtp, "mtp_loss_scaling_factor")
    model_no_mtp = modeling_qwen3_8_flash_next.Qwen3_8FlashNextModel(cfg_no_mtp, rngs=nnx.Rngs(params=0))
    with self.assertRaises(ValueError):
      modeling_qwen3_8_flash_next.compute_total_loss(model_no_mtp, toks, toks, router_aux_coeff=0.001)

  def test_qwen3_8_experts_lecun_normal_std_scales_by_fan_in_not_num_experts(self):
    """Verifies 4D gate_up_proj and 3D down_proj initializers treat expert/split dims as batch axes."""
    num_experts, emb_dim, moe_mlp_dim = 32, 256, 128
    experts = modeling_qwen3_8_flash_next.Qwen3_8Experts(
        num_experts=num_experts,
        emb_dim=emb_dim,
        moe_mlp_dim=moe_mlp_dim,
        dtype=jnp.float32,
        weight_dtype=jnp.float32,
        rngs=nnx.Rngs(params=123),
    )
    gu_std = float(jnp.std(experts.gate_up_proj[...]))
    dn_std = float(jnp.std(experts.down_proj[...]))
    np.testing.assert_allclose(gu_std, 1.0 / np.sqrt(emb_dim), rtol=0.1)
    np.testing.assert_allclose(dn_std, 1.0 / np.sqrt(moe_mlp_dim), rtol=0.1)

  def test_top_k_dense_vjp_matches_lax_top_k(self):
    logits = jax.random.normal(jax.random.PRNGKey(17), (2, 8, 16), dtype=jnp.float32)
    probs = jax.nn.softmax(logits, axis=-1)
    cotangent = jax.random.normal(jax.random.PRNGKey(18), (2, 8, 4), dtype=jnp.float32)

    def _ref(p):
      vals, _ = jax.lax.top_k(p, 4)
      return jnp.sum(vals * cotangent)

    def _dense(p):
      vals, _ = modeling_qwen3_8_flash_next._top_k_dense_vjp(p, 4)  # pylint: disable=protected-access
      return jnp.sum(vals * cotangent)

    ref_vals, ref_ids = jax.lax.top_k(probs, 4)
    dense_vals, dense_ids = modeling_qwen3_8_flash_next._top_k_dense_vjp(probs, 4)  # pylint: disable=protected-access
    np.testing.assert_array_equal(np.asarray(dense_ids), np.asarray(ref_ids))
    np.testing.assert_allclose(np.asarray(dense_vals), np.asarray(ref_vals), rtol=0.0, atol=0.0)

    grad_ref = jax.grad(_ref)(probs)
    grad_dense = jax.grad(_dense)(probs)
    np.testing.assert_allclose(np.asarray(grad_dense), np.asarray(grad_ref), rtol=1e-6, atol=1e-6)

  def test_compact_router_aux_matches_legacy_loss_and_grads(self):
    def _check_variant(scan_layers: bool, use_mtp: bool) -> None:
      cfg = _create_mini_config(num_layers=8, scan_layers=scan_layers, dtype="float32", weight_dtype="float32")
      model = modeling_qwen3_8_flash_next.Qwen3_8FlashNextModel(cfg, rngs=nnx.Rngs(params=0))
      inp = jax.random.randint(jax.random.PRNGKey(21), (2, 8), 1, 128, dtype=jnp.int32)
      tgt = jax.random.randint(jax.random.PRNGKey(22), (2, 8), 1, 128, dtype=jnp.int32)
      seg_ids = jnp.array([[1, 1, 1, 2, 2, 2, 2, 0], [1, 1, 1, 1, 1, 0, 0, 0]], dtype=jnp.int32)
      tgt_mask = jnp.array([[1, 1, 0, 1, 1, 1, 1, 1], [1, 1, 1, 1, 0, 1, 0, 0]], dtype=jnp.float32)

      eff_mask = tgt_mask * (seg_ids != 0).astype(jnp.float32)
      mtp_m = tgt_mask[:, 1:] * ((seg_ids[:, :-1] == seg_ids[:, 1:]) & (seg_ids[:, :-1] != 0)).astype(jnp.float32)
      mtp_aux_mask = jnp.pad(mtp_m, ((0, 0), (0, 1)))
      _, compact_aux = model.forward_with_details(
          inp,
          None,
          seg_ids,
          return_aux=True,
          return_mtp=use_mtp,
          compact_router_aux=True,
          router_aux_mask=eff_mask,
          mtp_router_aux_mask=mtp_aux_mask if use_mtp else None,
      )
      compact_layers = compact_aux["layer_aux"] if use_mtp else compact_aux
      self.assertLen(compact_layers, 8)
      for layer_stat in compact_layers:
        self.assertIn("tokens_per_expert_sum", layer_stat)
        self.assertIn("router_prob_sum", layer_stat)
        self.assertIn("total_rows", layer_stat)
        self.assertNotIn("router_probs", layer_stat)
        self.assertNotIn("router_indices", layer_stat)
        self.assertEqual(layer_stat["router_prob_sum"].shape, (cfg.num_experts,))

      def _legacy_loss(m):
        out = m.forward_with_details(inp, None, seg_ids, return_aux=True, return_mtp=use_mtp, compact_router_aux=False)
        logits, aux = out[0], out[1]
        p_loss = modeling_qwen3_8_flash_next.cross_entropy_loss(logits, tgt, mask=eff_mask)
        r_loss = modeling_qwen3_8_flash_next.router_load_balancing_loss(
            aux, cfg.num_experts, mask=tgt_mask, mtp_mask=mtp_aux_mask if use_mtp else None, segment_ids=seg_ids
        )
        tot = p_loss + 0.01 * r_loss
        if use_mtp:
          tot = tot + 0.1 * modeling_qwen3_8_flash_next.cross_entropy_loss(
              aux["mtp_logits"][:, :-1, :], tgt[:, 1:], mask=mtp_m
          )
        return tot, r_loss

      def _compact_loss(m):
        return modeling_qwen3_8_flash_next.compute_total_loss(
            m, inp, tgt, target_mask=tgt_mask, segment_ids=seg_ids, router_aux_coeff=0.01, use_mtp=use_mtp
        )

      (compact_tot, compact_mets), compact_grads = nnx.value_and_grad(_compact_loss, has_aux=True)(model)
      (legacy_tot, legacy_rloss), legacy_grads = nnx.value_and_grad(_legacy_loss, has_aux=True)(model)

      np.testing.assert_allclose(float(compact_mets["router_loss"]), float(legacy_rloss), rtol=1e-6, atol=1e-6)
      np.testing.assert_allclose(float(compact_tot), float(legacy_tot), rtol=1e-6, atol=1e-6)
      for (path, g_c), (path_l, g_l) in zip(
          jax.tree_util.tree_leaves_with_path(compact_grads),
          jax.tree_util.tree_leaves_with_path(legacy_grads),
          strict=True,
      ):
        self.assertEqual(path, path_l)
        np.testing.assert_allclose(
            np.asarray(g_c), np.asarray(g_l), rtol=1e-5, atol=1e-5, err_msg=f"Grad mismatch at {path}"
        )

    for scan_layers in (False, True):
      for use_mtp in (False, True):
        _check_variant(scan_layers, use_mtp)

  def test_hoisted_rope_matches_per_layer_rope(self):
    cfg = _create_mini_config(num_layers=8, scan_layers=True, dtype="float32", weight_dtype="float32")
    model = modeling_qwen3_8_flash_next.Qwen3_8FlashNextModel(cfg, rngs=nnx.Rngs(params=0))
    qsa = model.decoder.first_cycle.qsa_3.self_attn
    x = jax.random.normal(jax.random.PRNGKey(31), (2, 8, cfg.emb_dim), dtype=jnp.float32)
    for pos in (
        jnp.broadcast_to(jnp.arange(8, dtype=jnp.int32)[None, :], (2, 8)),
        jnp.broadcast_to(jnp.arange(8, dtype=jnp.int32)[None, None, :], (3, 2, 8)),
    ):
      cos_sin = qsa.rotary_emb(x, pos)
      out_inline = qsa(x, position_ids=pos)
      out_hoisted = qsa(x, position_ids=pos, position_embeddings=cos_sin)
      np.testing.assert_allclose(np.asarray(out_hoisted), np.asarray(out_inline), rtol=1e-6, atol=1e-6)

  def test_hc_128_lane_stage_c_parity(self):
    rng = np.random.default_rng(3803)
    b, s, emb_dim, hc_count, hc_lowrank = 2, 8, 256, 4, 32
    hc_dim = emb_dim * hc_count
    x_hc = jnp.asarray(rng.standard_normal((b, s, hc_dim)).astype(np.float32) * 0.25)
    blk_out = jnp.asarray(rng.standard_normal((b, s, emb_dim)).astype(np.float32) * 0.25)
    cot_hc = jnp.asarray(rng.standard_normal((b, s, hc_dim)).astype(np.float32))
    cot_mix = jnp.asarray(rng.standard_normal((b, s, emb_dim)).astype(np.float32))

    hc_mod = modeling_qwen3_8_flash_next.Qwen3_8GatedResidual(
        emb_dim=emb_dim,
        hc_count=hc_count,
        hc_lowrank=hc_lowrank,
        dtype=jnp.float32,
        weight_dtype=jnp.float32,
        rngs=nnx.Rngs(303),
    )
    hc_mod.hc_norm.scale[...] = jnp.asarray(rng.standard_normal((hc_dim,)).astype(np.float32) * 0.1)
    gdef_hc, params_hc, rest_hc = nnx.split(hc_mod, nnx.Param, ...)

    def _hc_fast_loss(pp, xx, bo):
      m = nnx.merge(gdef_hc, pp, rest_hc)
      mixed, inj = m.before_block(xx)
      comb = m.combine(xx, bo, inj)
      return jnp.sum(mixed * cot_mix) + jnp.sum(comb * cot_hc)

    def _hc_ref_loss(pp, xx, bo):
      m = nnx.merge(gdef_hc, pp, rest_hc)
      assert m.block_inject_weight is not None
      scale_f32 = 1.0 + m.hc_norm.scale[...].astype(jnp.float32)
      normed = (m.hc_norm._norm(xx.astype(jnp.float32)) * scale_f32).astype(xx.dtype)  # pylint: disable=protected-access
      raw_down = m.input_mix_weight_down(normed)
      raw_inj = m.block_inject_weight(normed)
      inj = (2.0 * jax.nn.sigmoid(raw_inj / hc_count)).astype(xx.dtype)
      w_down = jax.nn.silu(raw_down / hc_count)
      w_up = jax.nn.sigmoid(m.input_mix_weight_up(w_down))
      mixed = jnp.mean(
          w_up.reshape(b, s, hc_count, emb_dim) * normed.reshape(b, s, hc_count, emb_dim),
          axis=-2,
      ).astype(xx.dtype)
      comb = (xx + (bo[..., None, :] * inj[..., :, None]).reshape(b, s, hc_dim)).astype(xx.dtype)
      return jnp.sum(mixed * cot_mix) + jnp.sum(comb * cot_hc)

    v_fast, g_fast = jax.jit(jax.value_and_grad(_hc_fast_loss, argnums=(0, 1, 2)))(params_hc, x_hc, blk_out)
    v_ref, g_ref = jax.jit(jax.value_and_grad(_hc_ref_loss, argnums=(0, 1, 2)))(params_hc, x_hc, blk_out)
    np.testing.assert_allclose(float(v_fast), float(v_ref), rtol=1e-5, atol=1e-5)
    for (kp, ga), (_, gr) in zip(
        jax.tree_util.tree_leaves_with_path(g_fast),
        jax.tree_util.tree_leaves_with_path(g_ref),
        strict=True,
    ):
      np.testing.assert_allclose(np.asarray(ga), np.asarray(gr), rtol=1e-5, atol=1e-5, err_msg=f"HC grad mismatch {kp}")

  def test_maybe_quantize_fp8_on_mini_qwen3_8(self):
    mesh_1 = m3_sharding.create_mesh(devices=jax.devices()[:1])
    with jax.set_mesh(mesh_1):
      for scan_layers in (False, True):
        cfg = _create_mini_config(
            num_layers=8,
            scan_layers=scan_layers,
            dtype="bfloat16",
            weight_dtype="bfloat16",
            use_ple_layer=True,
            ple_layer_id=1,
            ple_embed_dim=64,
            ple_conv_kernel_size=4,
            ngram_size=3,
            make_ngram_vocab_size_divisible_by=4,
        )
        model = modeling_qwen3_8_flash_next.Qwen3_8FlashNextModel(cfg, rngs=nnx.Rngs(params=0))
        qcfg = SimpleNamespace(
            quantization="fp8",
            use_qwix_quantization=True,
            quantize_router_proj=False,
            micro_batch_size_to_train_on=1,
            max_target_length=16,
        )
        the_plan = m3_quantization.plan(model, quantize_routers=False)
        # `_m3_stacked_layers` must stay in NNX GraphDef across split/merge round-trips (`eval_shape`/`jit`/`clone`).
        roundtrip_plan = m3_quantization.plan(nnx.merge(*nnx.split(model)), quantize_routers=False)
        self.assertEqual(roundtrip_plan.uncovered, ())
        self.assertEqual(roundtrip_plan.quantized, the_plan.quantized)
        self.assertEqual(roundtrip_plan.skipped, the_plan.skipped)
        self.assertTrue(any(p.endswith("/ple/key_proj") for p in the_plan.quantized), the_plan.quantized)
        self.assertTrue(any(p.endswith("/ple/value_proj") for p in the_plan.quantized), the_plan.quantized)
        self.assertTrue(any(p.endswith("/ple/ple_embedding") for p in the_plan.skipped), the_plan.skipped)
        self.assertIn("model-skipped", the_plan.describe())
        ex_args = m3_quantization.example_inputs(qcfg)
        qmodel = m3_quantization.maybe_quantize(model, qcfg, *ex_args)
        toks = jnp.ones((1, 16), dtype=jnp.int32)
        logits = qmodel(toks).logits
        self.assertIsNotNone(logits)
        self.assertEqual(logits.shape, (1, 16, cfg.vocab_size))

  def test_legacy_qwix_maybe_quantize_model_skips_model_submodules(self):
    """Covers `_get_model_skip_submodules_rule` and `layers.quantizations.maybe_quantize_model` on Qwen3.8."""
    from maxtext.layers import quantizations as legacy_quantizations  # pylint: disable=import-outside-toplevel

    mesh_1 = m3_sharding.create_mesh(devices=jax.devices()[:1])
    cfg = _get_mini_config(
        scan_layers=True,
        base_num_decoder_layers=8,
        dtype="bfloat16",
        weight_dtype="bfloat16",
        quantization="fp8_full",
        use_qwix_quantization=True,
        quantize_router_proj=False,
        per_device_batch_size=1.0,
        max_target_length=16,
    )
    with jax.set_mesh(mesh_1):
      model = m3_models.create_model(cfg, mesh=mesh_1, rngs=nnx.Rngs(0))
      skip_rule = legacy_quantizations._get_model_skip_submodules_rule(model)  # pylint: disable=protected-access
      self.assertIsNotNone(skip_rule)
      self.assertIn("ple_embedding", skip_rule.module_path)
      qmodel = legacy_quantizations.maybe_quantize_model(model, cfg)
      toks = jnp.ones((1, 16), dtype=jnp.int32)
      logits = qmodel(toks).logits
      self.assertIsNotNone(logits)
      self.assertEqual(logits.shape, (1, 16, cfg.vocab_size))

  def test_defer_lm_head_to_loss_opt_in_and_distillation_safety(self):
    """Default __call__ always returns logits; return_logits=False skips lm_head across CausalLM and detail modes."""
    cfg = _create_mini_config()
    model = modeling_qwen3_8_flash_next.Qwen3_8FlashNextModel(cfg, rngs=nnx.Rngs(params=0))
    self.assertIsInstance(model, CausalLM)
    self.assertTrue(getattr(model, "SUPPORTS_DEFER_LM_HEAD_TO_LOSS", False))
    toks = jax.random.randint(jax.random.PRNGKey(9), (2, 8), 0, cfg.vocab_size)
    pos = jnp.broadcast_to(jnp.arange(8, dtype=jnp.int32), (2, 8))

    out = model(toks, pos, targets=toks)
    self.assertIsNotNone(out.logits)
    assert out.logits is not None
    logits = out.logits
    self.assertEqual(logits.shape, (2, 8, cfg.vocab_size))

    deferred_out = model(toks, pos, targets=toks, return_logits=False)
    self.assertIsNone(deferred_out.logits)
    self.assertIsNotNone(deferred_out.hidden_states)
    assert deferred_out.hidden_states is not None
    self.assertEqual(deferred_out.hidden_states.shape, (2, 8, cfg.emb_dim))
    reprojected = model.apply_output_head(deferred_out.hidden_states)
    reprojected_2d = model.apply_output_head(deferred_out.hidden_states.reshape(-1, cfg.emb_dim)).reshape(logits.shape)
    np.testing.assert_allclose(np.array(reprojected), np.array(logits), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(np.array(reprojected_2d), np.array(logits), rtol=1e-5, atol=1e-5)

    # Also verify return_logits=False skips lm_head when return_aux / return_hidden_states / return_mtp are set.
    def_aux_h, _ = model.forward_with_details(toks, pos, return_aux=True, return_logits=False)
    self.assertEqual(def_aux_h.shape, (2, 8, cfg.emb_dim))
    np.testing.assert_allclose(np.array(model.lm_head(def_aux_h)), np.array(logits), rtol=1e-5, atol=1e-5)

    def_hs_h, _ = model.forward_with_details(toks, pos, return_hidden_states=True, return_logits=False)
    self.assertEqual(def_hs_h.shape, (2, 8, cfg.emb_dim))
    np.testing.assert_allclose(np.array(model.lm_head(def_hs_h)), np.array(logits), rtol=1e-5, atol=1e-5)

    logits_mtp, mtp_logits = model.forward_with_details(toks, pos, return_mtp=True)
    def_mtp_h, def_mtp_out = model.forward_with_details(toks, pos, return_mtp=True, return_logits=False)
    self.assertEqual(def_mtp_h.shape, (2, 8, cfg.emb_dim))
    self.assertEqual(def_mtp_out.shape, (2, 8, cfg.emb_dim))
    np.testing.assert_allclose(np.array(model.lm_head(def_mtp_h)), np.array(logits_mtp), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(np.array(model.lm_head(def_mtp_out)), np.array(mtp_logits), rtol=1e-5, atol=1e-5)

  def _assert_compute_total_loss_fused_ce_parity(self, m_ref, m_fused, vocab_size: int, seed: int):
    """Asserts `compute_total_loss` with Tokamax linear CE matches dense CE in forward loss and all grads."""
    m3_kernels = modeling_qwen3_8_flash_next.m3_kernels
    nnx.update(m_fused, nnx.state(m_ref))

    toks = jax.random.randint(jax.random.PRNGKey(seed), (2, 8), 0, vocab_size, dtype=jnp.int32)
    targets = jax.random.randint(jax.random.PRNGKey(seed + 1), (2, 8), 0, vocab_size, dtype=jnp.int32)
    seg_ids = jnp.array([[1, 1, 1, 2, 2, 2, 0, 0], [1, 1, 2, 2, 2, 2, 2, 0]], dtype=jnp.int32)

    gd_ref, p_ref, rest_ref = nnx.split(m_ref, nnx.Param, ...)
    gd_fused, p_fused, rest_fused = nnx.split(m_fused, nnx.Param, ...)

    def _run(gd, params, rest):
      return modeling_qwen3_8_flash_next.compute_total_loss(
          nnx.merge(gd, params, rest),
          toks,
          targets,
          segment_ids=seg_ids,
          use_mtp=True,
      )

    (ref_loss, ref_metrics), ref_grads = jax.jit(jax.value_and_grad(lambda p: _run(gd_ref, p, rest_ref), has_aux=True))(
        p_ref
    )

    orig_linear_ce = m3_kernels.linear_cross_entropy
    tk_mod = m3_kernels._import_tokamax(required=True)  # pylint: disable=protected-access
    assert tk_mod is not None
    lce_calls = 0

    def _xla_linear_ce(*args, **kwargs):
      nonlocal lce_calls
      lce_calls += 1
      kwargs["_implementation"] = "xla"
      return orig_linear_ce(*args, **kwargs)

    with (
        mock.patch.object(m3_kernels, "_tokamax_tpu_op_supported", return_value=True),
        mock.patch.object(m3_kernels, "_tpu_generation_at_least", return_value=True),
        mock.patch.object(m3_kernels, "linear_cross_entropy", side_effect=_xla_linear_ce),
        mock.patch.object(
            tk_mod, "linear_softmax_cross_entropy_loss", wraps=tk_mod.linear_softmax_cross_entropy_loss
        ) as tk_spy,
    ):
      (fused_loss, fused_metrics), fused_grads = jax.jit(
          jax.value_and_grad(lambda p: _run(gd_fused, p, rest_fused), has_aux=True)
      )(p_fused)

    self.assertEqual(lce_calls, 2)
    self.assertEqual(tk_spy.call_count, 2)
    np.testing.assert_allclose(np.asarray(fused_loss), np.asarray(ref_loss), rtol=1e-4, atol=1e-4)
    for k in ("total_loss", "primary_loss", "mtp_loss", "router_loss"):
      np.testing.assert_allclose(
          np.asarray(fused_metrics[k]), np.asarray(ref_metrics[k]), rtol=1e-4, atol=1e-4, err_msg=f"metric {k}"
      )
    for (kp, gf), (_, gr) in zip(
        jax.tree_util.tree_leaves_with_path(fused_grads),
        jax.tree_util.tree_leaves_with_path(ref_grads),
        strict=True,
    ):
      np.testing.assert_allclose(np.asarray(gf), np.asarray(gr), rtol=1e-4, atol=1e-4, err_msg=f"grad mismatch {kp}")

  def test_compute_total_loss_tokamax_linear_ce_mtp_fwd_and_grad_parity(self):
    """compute_total_loss with use_tokamax_linear_ce=True matches dense CE on primary and padded MTP losses."""
    if not modeling_qwen3_8_flash_next.m3_kernels.tokamax_linear_ce_available():
      self.skipTest("tokamax.linear_softmax_cross_entropy_loss is not available.")

    cfg_ref = _create_mini_config(
        emb_dim=128,
        vocab_size=256,
        num_layers=4,
        mtp_num_layers=1,
        dtype=jnp.float32,
        load_balance_loss_weight=0.01,
        mtp_loss_scaling_factor=0.3,
        use_tokamax_linear_ce=False,
    )
    cfg_fused = _create_mini_config(
        emb_dim=128,
        vocab_size=256,
        num_layers=4,
        mtp_num_layers=1,
        dtype=jnp.float32,
        load_balance_loss_weight=0.01,
        mtp_loss_scaling_factor=0.3,
        use_tokamax_linear_ce=True,
    )
    m_ref = modeling_qwen3_8_flash_next.Qwen3_8FlashNextModel(cfg_ref, rngs=nnx.Rngs(params=0))
    m_fused = modeling_qwen3_8_flash_next.Qwen3_8FlashNextModel(cfg_fused, rngs=nnx.Rngs(params=0))
    self._assert_compute_total_loss_fused_ce_parity(m_ref, m_fused, cfg_ref.vocab_size, seed=31)

  def test_compute_total_loss_tokamax_linear_ce_typed_config(self):
    """Typed `(Qwen3_8FlashNextConfig, TrainingConfig)` honors `use_tokamax_linear_ce` in `compute_total_loss`."""
    if not modeling_qwen3_8_flash_next.m3_kernels.tokamax_linear_ce_available():
      self.skipTest("tokamax.linear_softmax_cross_entropy_loss is not available.")

    from maxtext.configs import types as config_types  # pylint: disable=import-outside-toplevel
    from maxtext.m3.configs.training_config import (  # pylint: disable=import-outside-toplevel
        TrainingConfig,
        TransformConfig,
    )
    from maxtext.m3.models.qwen3_8_flash_next.qwen3_8_config import (  # pylint: disable=import-outside-toplevel
        Qwen3_8FlashNextConfig,
    )

    typed_cfg = Qwen3_8FlashNextConfig.qwen3_8_flash_next_mini().model_copy(
        update={
            "hidden_size": 128,
            "vocab_size": 256,
            "ple_embed_dim": 128,
            "num_nextn_predict_layers": 1,
            "compute_dtype": config_types.DType.FLOAT32,
            "param_dtype": config_types.DType.FLOAT32,
            "router_aux_loss_coef": 0.01,
            "mtp_loss_scaling_factor": 0.3,
        }
    )
    train_base = TrainingConfig(
        moe=MoEConfig(kernel="dense"),
        transforms=TransformConfig(scan_layers=False),
        use_tokamax_linear_ce=False,
    )
    train_fused = train_base.model_copy(update={"use_tokamax_linear_ce": True})

    m_ref = modeling_qwen3_8_flash_next.Qwen3_8FlashNextModel(typed_cfg, rngs=nnx.Rngs(params=0), train_cfg=train_base)
    m_fused = modeling_qwen3_8_flash_next.Qwen3_8FlashNextModel(typed_cfg, rngs=nnx.Rngs(params=0), train_cfg=train_fused)
    self._assert_compute_total_loss_fused_ce_parity(m_ref, m_fused, typed_cfg.vocab_size, seed=41)

  def test_fp8_full_exempts_gdn_gates_and_shared_expert_gate(self):
    """Verifies Qwix `fp8_full` skips `in_proj_a`/`in_proj_b` and `shared_expert_gate` while quantizing QKV."""
    mesh_1 = m3_sharding.create_mesh(devices=jax.devices()[:1])
    with jax.set_mesh(mesh_1):
      cfg = _create_mini_config(
          num_layers=8,
          scan_layers=True,
          dtype="bfloat16",
          weight_dtype="bfloat16",
          quantization="fp8_full",
      )
      model = modeling_qwen3_8_flash_next.Qwen3_8FlashNextModel(cfg, rngs=nnx.Rngs(params=0))
      qcfg = SimpleNamespace(
          quantization="fp8_full",
          use_qwix_quantization=True,
          quantize_router_proj=False,
          micro_batch_size_to_train_on=1,
          max_target_length=16,
      )
      ex_args = m3_quantization.example_inputs(qcfg)
      qmodel = m3_quantization.maybe_quantize(model, qcfg, *ex_args)
      unquantized_paths = (
          "decoder/first_cycle/gdn_0/linear_attn/in_proj_a",
          "decoder/first_cycle/gdn_0/linear_attn/in_proj_b",
          "decoder/first_cycle/gdn_0/mlp/shared_expert_gate",
          "decoder/cycles/gdn_0/linear_attn/in_proj_a",
          "decoder/cycles/gdn_0/linear_attn/in_proj_b",
          "decoder/cycles/gdn_0/mlp/shared_expert_gate",
      )
      fp8_counts = m3_quantization.quantized_matmuls_by_module(qmodel, unquantized_paths, jnp.float8_e4m3fn, *ex_args)
      for path, cnt in fp8_counts.items():
        self.assertEqual(cnt, 0, msg=f"Expected 0 FP8 matmuls on {path}, got {cnt}")
      quant_counts = m3_quantization.quantized_matmuls_by_module(
          qmodel, ("decoder/first_cycle/gdn_0/linear_attn/in_proj_qkv",), jnp.float8_e4m3fn, *ex_args
      )
      self.assertGreater(quant_counts["decoder/first_cycle/gdn_0/linear_attn/in_proj_qkv"], 0)


@pytest.mark.cpu_only
class Qwen3_8CausalLMContractTest(absltest.TestCase):  # pylint: disable=invalid-name
  """Verifies `Qwen3_8FlashNextModel` `trainable_mask`, aux-loss invariance, guards, and tiled head grads."""

  def test_causal_lm_contract_masks_guards_and_vocab_tiling_grads(self):
    mesh = m3_sharding.create_mesh(devices=jax.devices()[:1])
    cfg = m3_test_utils.tiny_model_config("qwen3.8-flash-next", compute_dtype="float32", param_dtype="float32")
    moe = MoEConfig(kernel="ragged_dot") if cfg.uses_moe_executor() else None
    model = m3_models.create_model(cfg, mesh, moe=moe, rngs=nnx.Rngs(0))
    assert isinstance(model, modeling_qwen3_8_flash_next.Qwen3_8FlashNextModel)
    vocab_size = int(cfg.vocab_size)

    # 1. `trainable_mask` freezes decoder & MTP `*.self_attn.indexer.*` only.
    params = nnx.state(model, nnx.Param)
    mask = model.trainable_mask(params)
    self.assertEqual(jax.tree.structure(mask), jax.tree.structure(params))
    dec_indexer_flags, mtp_indexer_flags, other_attn_flags, other_flags = [], [], [], []
    for path, is_trainable in jax.tree_util.tree_leaves_with_path(mask):
      self.assertIsInstance(is_trainable, bool)
      key = jax.tree_util.keystr(path, simple=True, separator=".")
      if ".self_attn.indexer." in f".{key}":
        if key.startswith("decoder."):
          dec_indexer_flags.append(is_trainable)
        elif key.startswith("mtp.layers_0.self_attn.indexer."):
          mtp_indexer_flags.append(is_trainable)
        else:
          self.fail(f"Unexpected indexer parameter path outside decoder/mtp.layers_0: {key}")
      elif ".self_attn." in f".{key}":
        other_attn_flags.append(is_trainable)
      else:
        other_flags.append(is_trainable)
    self.assertNotEmpty(dec_indexer_flags)
    self.assertNotEmpty(mtp_indexer_flags)
    self.assertNotEmpty(other_attn_flags)
    self.assertNotEmpty(other_flags)
    self.assertFalse(any(dec_indexer_flags))
    self.assertFalse(any(mtp_indexer_flags))
    self.assertTrue(all(other_attn_flags))
    self.assertTrue(all(other_flags))

    # 2. `moe_lb_loss` is invariant to target `weights` while `mtp_loss` responds, and unsupported inputs fail fast.
    inputs = jax.random.randint(jax.random.key(7), (2, 8), 1, vocab_size, dtype=jnp.int32)
    targets = jnp.roll(inputs, shift=-1, axis=-1)
    positions = jnp.broadcast_to(jnp.arange(8, dtype=jnp.int32), (2, 8))
    segment_ids = jnp.ones((2, 8), dtype=jnp.int32)
    full_weights = jnp.ones((2, 8), dtype=jnp.float32)
    prompt_masked_weights = jnp.array([[0, 0, 0, 0, 1, 1, 1, 1], [0, 0, 0, 0, 0, 0, 0, 0]], dtype=jnp.float32)

    @nnx.jit
    def _run_forward(m: CausalLM, w: jax.Array) -> CausalLMOutput:
      return m(inputs, positions, segment_ids, targets=targets, weights=w, return_logits=False)

    with jax.set_mesh(mesh):
      out_full = _run_forward(model, full_weights)
      out_masked = _run_forward(model, prompt_masked_weights)
    self.assertIsNone(out_full.logits)
    self.assertIsNone(out_masked.logits)
    assert out_full.aux_loss is not None
    self.assertTrue(bool(jnp.isfinite(out_full.aux_loss)))
    self.assertGreater(float(out_full.aux_metrics["moe_lb_loss"]), 0.0)
    self.assertNotAlmostEqual(
        float(out_masked.aux_metrics["mtp_loss"]), float(out_full.aux_metrics["mtp_loss"]), places=4
    )
    np.testing.assert_allclose(
        np.asarray(out_masked.aux_metrics["moe_lb_loss"]),
        np.asarray(out_full.aux_metrics["moe_lb_loss"]),
        rtol=1e-6,
        atol=1e-6,
    )
    with self.assertRaisesRegex(ValueError, "multimodal extras"):
      model(inputs, positions, segment_ids, extras={"images": jnp.zeros((2, 1))})
    with self.assertRaisesRegex(NotImplementedError, "num_vocab_tiling"):
      model(
          inputs,
          positions,
          segment_ids,
          targets=targets,
          return_logits=False,
          train_cfg=SimpleNamespace(use_tokamax_linear_ce=False, num_vocab_tiling=2),
      )
    with self.assertRaises(TypeError):
      model(inputs, positions, segment_ids, return_aux=True)  # type: ignore[call-arg]
    with self.assertRaises(TypeError):
      model(inputs, positions, segment_ids, defer_lm_head_to_loss=True)  # type: ignore[call-arg]

    # 3. Untied `lm_head` gets exact non-zero gradients under `vocab_tiling_nnx_loss`.
    with jax.set_mesh(mesh):
      model.mesh = mesh
      tiling_cfg = m3_test_utils.tiny_config("qwen3-0.6b", vocab_size=vocab_size, num_vocab_tiling=2)
      r_inputs = inputs[:1]
      r_targets = targets[:1]
      r_pos = positions[:1]
      r_seg = jnp.array([[1, 1, 1, 1, 1, 1, 1, 0]], dtype=jnp.int32)
      r_data = {"targets": r_targets, "targets_segmentation": r_seg}
      r_gd, r_params, r_rest = nnx.split(model, nnx.Param, ...)

      def _untiled_ce(p):
        m = nnx.merge(r_gd, p, r_rest)
        logits = m(r_inputs, r_pos, r_seg, return_logits=True).logits
        assert logits is not None
        ce = optax.softmax_cross_entropy_with_integer_labels(logits.astype(jnp.float32), r_targets)
        return jnp.sum(ce * (r_seg != 0).astype(jnp.float32))

      def _tiled_ce(p):
        m = nnx.merge(r_gd, p, r_rest)
        hidden = m(r_inputs, r_pos, r_seg, return_logits=False).hidden_states
        total_loss, _ = vocab_tiling_nnx_loss(m, hidden, r_data, tiling_cfg, is_train=True)
        return total_loss

      val_u, grad_u = jax.jit(jax.value_and_grad(_untiled_ce))(r_params)
      val_t, grad_t = jax.jit(jax.value_and_grad(_tiled_ce))(r_params)
      np.testing.assert_allclose(float(val_t), float(val_u), rtol=1e-4, atol=1e-4)
      head_u = nnx.to_pure_dict(grad_u)["lm_head"]["kernel"]
      head_t = nnx.to_pure_dict(grad_t)["lm_head"]["kernel"]
      self.assertGreater(float(jnp.max(jnp.abs(head_t))), 0.0)
      np.testing.assert_allclose(np.asarray(head_t), np.asarray(head_u), rtol=1e-4, atol=1e-4)


if __name__ == "__main__":
  absltest.main()
