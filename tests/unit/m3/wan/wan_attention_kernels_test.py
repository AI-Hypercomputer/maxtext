# Copyright 2023–2026 Google LLC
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

"""Tests for the Wan training attention kernels (`attention="wan_flash"`).

`fixed_max_flash_attention` (self attention) and `short_kv_cross_attention` (cross attention to the text tokens)
against a float32 softmax reference, forward and gradients, and the `wan_flash` path of `WanModel` against
`dot_product`. The kernels are Pallas TPU kernels: everything but the static block / padding helpers is TPU only.
"""

import unittest
from unittest import mock

import pytest

pytest.importorskip("diffusers")  # maxtext.m3.models.wan needs diffusers (TPU pre-training requirements).

# pylint: disable=wrong-import-position
from absl.testing import parameterized
from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np

from maxtext.m3.models.wan import WanModel, utils_wan
from maxtext.m3.models.wan import fixed_max_flash_attention
from maxtext.m3.models.wan import short_kv_cross_attention

# pylint: enable=wrong-import-position

_D = 128  # both kernels need head_dim 128


def _rel_l2(actual, expected):
  actual, expected = np.asarray(actual, np.float64), np.asarray(expected, np.float64)
  return float(np.linalg.norm(actual - expected) / max(np.linalg.norm(expected), 1e-30))


def _softmax_attention(q, k, v, scale, keep_kv=None, keep_q=None):
  """float32 softmax(scale q k^T) v over [B, H, S, D]; `keep_kv` [T] masks keys, `keep_q` [S] pairs q / k segments."""
  s = jnp.einsum("bhqd,bhkd->bhqk", q.astype(jnp.float32), k.astype(jnp.float32)) * scale
  if keep_kv is not None:
    allowed = keep_kv[None, :] if keep_q is None else keep_q[:, None] == keep_kv[None, :]
    s = jnp.where(allowed, s, -jnp.inf)
  return jnp.einsum("bhqk,bhkd->bhqd", jax.nn.softmax(s, axis=-1), v.astype(jnp.float32))


def _qkv(shape_q, shape_kv=None, seed=0):
  keys = jax.random.split(jax.random.key(seed), 4)
  shape_kv = shape_kv or shape_q
  q = jax.random.normal(keys[0], shape_q, jnp.float32).astype(jnp.bfloat16)
  k = jax.random.normal(keys[1], shape_kv, jnp.float32).astype(jnp.bfloat16)
  v = jax.random.normal(keys[2], shape_kv, jnp.float32).astype(jnp.bfloat16)
  w = jax.random.normal(keys[3], shape_q, jnp.float32)  # cotangent weights
  return q, k, v, w


class WanFlashConfigTest(unittest.TestCase):
  """Static padded-length / block choices (pure Python, any backend)."""

  def test_padded_len(self):
    self.assertEqual(fixed_max_flash_attention.padded_len(18_480), 18_560)  # Wan 2.2 TI2V-5B 720p: 145 x 128
    self.assertEqual(fixed_max_flash_attention.padded_len(75_600), 75_776)  # Wan 2.1 14B 720p: 16 x 4736
    self.assertEqual(fixed_max_flash_attention.padded_len(4_096), 4_096)

  def test_wan22_backward_blocks(self):
    cfg = fixed_max_flash_attention.make_config(18_480, 18_480)
    self.assertEqual(cfg.s, 18_560)
    self.assertTrue(cfg.tiled)
    self.assertTrue(cfg.inpad)  # the kernels pad in their loads; no XLA pad / slice


@pytest.mark.tpu_only
class WanFlashAttentionTest(parameterized.TestCase):
  """`fixed_max_flash_attention` matches the float32 reference (forward and q / k / v gradients)."""

  @parameterized.named_parameters(
      ("aligned", 1024, None, False),
      ("padded_in_kernel", 1040, 1000, False),  # S % 16 == 0: in-kernel padding, padding suffix of 40 tokens
      ("padded_by_xla", 1001, None, False),  # S % 16 != 0: jnp.pad / slice around the kernels
      ("online_softmax_fallback", 1040, 1000, True),
  )
  def test_matches_reference(self, seq_len, seq_real, force_fallback):
    q, k, v, w = _qkv((2, 2, seq_len, _D))
    real = seq_len if seq_real is None else seq_real
    scale = _D**-0.5
    # Reference: real rows attend to real keys only; compare (and differentiate) the real rows.
    keep = jnp.arange(seq_len) < real

    def kernel_loss(q, k, v):
      o = fixed_max_flash_attention.fixed_max_flash_attention(q, k * scale, v, seq_real=seq_real)
      return jnp.sum(o[:, :, :real].astype(jnp.float32) * w[:, :, :real]), o

    def reference_loss(q, k, v):
      o = _softmax_attention(q, k, v, scale, keep_kv=keep, keep_q=keep)
      return jnp.sum(o[:, :, :real] * w[:, :, :real]), o

    with mock.patch.object(fixed_max_flash_attention, "FORCE_FALLBACK", force_fallback):
      (_, out), grads = jax.jit(jax.value_and_grad(kernel_loss, argnums=(0, 1, 2), has_aux=True))(q, k, v)
    (_, out_ref), grads_ref = jax.jit(jax.value_and_grad(reference_loss, argnums=(0, 1, 2), has_aux=True))(q, k, v)
    self.assertLess(_rel_l2(out[:, :, :real], out_ref[:, :, :real]), 1e-2)
    for name, g, g_ref in zip("qkv", grads, grads_ref):
      if name != "q":  # padding rows never reach real keys / values, so dk / dv of real tokens are exact
        g, g_ref = g[:, :, :real], g_ref[:, :, :real]
      self.assertLess(_rel_l2(g, g_ref), 2e-2, name)
    self.assertTrue(np.all(np.isfinite(np.asarray(out, np.float32))))


@pytest.mark.tpu_only
class WanCrossAttentionTest(parameterized.TestCase):
  """`short_kv_cross_attention` ([B, S, H*D] layout) matches the float32 reference."""

  @parameterized.named_parameters(
      ("text_512", 1000, 512), ("text_77_padded", 1024, 77), ("short_video", 60, 32), ("multi_block", 9000, 512)
  )
  def test_matches_reference(self, seq_len, text_len):
    heads, scale = 3, 0.1
    q, k, v, w = _qkv((2, seq_len, heads * _D), (2, text_len, heads * _D))

    def heads_first(x):
      return x.reshape(*x.shape[:2], heads, _D).transpose(0, 2, 1, 3)

    def kernel_loss(q, k, v):
      o = short_kv_cross_attention.short_kv_cross_attention(q, k, v, scale=scale, heads=heads)
      return jnp.sum(o.astype(jnp.float32) * w), o

    def reference_loss(q, k, v):
      o = _softmax_attention(heads_first(q), heads_first(k), heads_first(v), scale)
      o = o.transpose(0, 2, 1, 3).reshape(q.shape)
      return jnp.sum(o * w), o

    (_, out), grads = jax.jit(jax.value_and_grad(kernel_loss, argnums=(0, 1, 2), has_aux=True))(q, k, v)
    (_, out_ref), grads_ref = jax.jit(jax.value_and_grad(reference_loss, argnums=(0, 1, 2), has_aux=True))(q, k, v)
    self.assertEqual(out.shape, q.shape)
    self.assertLess(_rel_l2(out, out_ref), 1e-2)
    for name, g, g_ref in zip("qkv", grads, grads_ref):
      self.assertLess(_rel_l2(g, g_ref), 2e-2, name)


# Tiny Wan transformer with the kernels' head_dim 128; 2 x 10 x 12 latents -> 2 x 5 x 6 = 60 video tokens, which
# `WanModel` pads once to the kernel's length (`pad_tokens_for_wan_flash`) and slices off before the head.
_MODEL_CONFIG = {
    "attention_head_dim": _D,
    "cross_attn_norm": True,
    "eps": 1e-6,
    "ffn_dim": 512,
    "freq_dim": 32,
    "in_channels": 4,
    "num_attention_heads": 2,
    "num_layers": 2,
    "out_channels": 4,
    "patch_size": [1, 2, 2],
    "qk_norm": "rms_norm_across_heads",
    "rope_max_seq_len": 64,
    "text_dim": 64,
}


@pytest.mark.tpu_only
class WanFlashModelTest(parameterized.TestCase):
  """`WanModel(attention="wan_flash")` matches `dot_product` on the same weights: output and parameter gradients."""

  @parameterized.named_parameters(("pad_tokens_once", True), ("pad_in_kernel", False))
  def test_matches_dot_product(self, pad_tokens):
    latents = jax.random.normal(jax.random.key(0), (2, _MODEL_CONFIG["in_channels"], 2, 10, 12))
    timestep = jnp.array([500.0, 20.0])
    text = jax.random.normal(jax.random.key(1), (2, 32, _MODEL_CONFIG["text_dim"]))
    mesh = jax.sharding.Mesh(np.asarray(jax.devices()[:1]).reshape((1, 1, 1, 1)), utils_wan.WAN_MESH_AXES)
    sharding = utils_wan.WanSharding.from_rules(utils_wan.yml_rules("logical_axis_rules"))
    with jax.set_mesh(mesh):
      dot = WanModel(rngs=nnx.Rngs(0), attention="dot_product", sharding=sharding, scan_layers=False, **_MODEL_CONFIG)
      fast = WanModel(
          rngs=nnx.Rngs(0),
          attention="wan_flash",
          flash_min_seq_length=0,
          attention_config={"pad_tokens_for_wan_flash": pad_tokens},
          sharding=sharding,
          scan_layers=False,
          **_MODEL_CONFIG,
      )
      nnx.update(fast, nnx.state(dot, nnx.Param))

      @nnx.jit
      def loss_and_grads(model):
        def loss(model):
          out = model(latents, timestep, text)
          return jnp.mean(jnp.square(out.astype(jnp.float32))), out

        return nnx.value_and_grad(loss, has_aux=True)(model)

      (_, out_ref), grads_ref = loss_and_grads(dot)
      (_, out), grads = loss_and_grads(fast)
    self.assertEqual(out.shape, latents.shape)
    self.assertLess(_rel_l2(out, out_ref), 2e-2)
    for (path, g), (_, g_ref) in zip(nnx.to_flat_state(grads), nnx.to_flat_state(grads_ref)):
      self.assertLess(_rel_l2(g[...], g_ref[...]), 5e-2, str(path))


if __name__ == "__main__":
  unittest.main()
