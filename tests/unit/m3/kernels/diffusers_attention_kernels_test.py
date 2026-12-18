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

"""Tests for the diffusion attention kernels in `maxtext.m3.kernels.diffusers`.

`fixed_max_flash_attention` (self attention) and `short_kv_cross_attention` (cross attention to the text tokens).
The static block / padding / VMEM choices (incl. the TPU v7x config) and the residual naming run on any backend; the
numerics (forward and q / k / v gradients against a float32 softmax reference) are Pallas TPU only.
"""

import unittest
from unittest import mock

from absl.testing import parameterized
import jax
from jax.ad_checkpoint import checkpoint_policies
import jax.numpy as jnp
import numpy as np
import pytest

from maxtext.m3.kernels.diffusers import fixed_max_flash_attention as fm
from maxtext.m3.kernels.diffusers import short_kv_cross_attention as xa

_D = 128  # both kernels need head_dim 128
_MIB = 1024 * 1024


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


def _largest_group_rows(cfg):
  return fm._group_sizes(cfg.s // cfg.bq_b, cfg.bwd_groups)[0] * cfg.bq_b  # pylint: disable=protected-access


class FixedMaxConfigTest(parameterized.TestCase):
  """Static padded-length / block / VMEM choices of `fixed_max_flash_attention` (pure Python, any backend)."""

  def test_padded_len(self):
    self.assertEqual(fm.padded_len(18_480), 18_560)  # Wan 2.2 TI2V-5B 720p: 145 x 128
    self.assertEqual(fm.padded_len(75_600), 75_776)  # Wan 2.1 14B 720p: 16 x 4736
    self.assertEqual(fm.padded_len(4_096), 4_096)
    for s in (1, 60, 1001, 9000):
      self.assertEqual(fm.padded_len(s) % 128, 0)
      self.assertGreaterEqual(fm.padded_len(s), s)

  def test_make_config_validates_seq_real(self):
    with self.assertRaises(ValueError):
      fm.make_config(1024, 0)
    with self.assertRaises(ValueError):
      fm.make_config(1024, 1025)

  @mock.patch.object(fm, "is_v7x", return_value=False)
  def test_v6e_wan22_config(self, _):
    cfg = fm.make_config(18_480, 18_480)
    self.assertEqual(cfg.s, 18_560)
    self.assertTrue(cfg.tiled)
    self.assertTrue(cfg.inpad)  # the kernels pad in their loads; no XLA pad / slice
    self.assertEqual((cfg.bq_b, cfg.bkv_b), (3712, 3712))
    self.assertEqual(cfg.bwd_groups, 1)
    self.assertEqual(cfg.vmem_limit, fm.VMEM_LIMIT)

  @mock.patch.object(fm, "is_v7x", return_value=False)
  def test_v6e_wan21_config(self, _):
    cfg = fm.make_config(75_600, 75_600)
    self.assertEqual(cfg.s, 75_776)
    self.assertTrue(cfg.tiled)
    self.assertEqual((cfg.bq, cfg.bkv), (4736, 4736))
    self.assertEqual((cfg.bq_b, cfg.bkv_b), (2048, 4736))
    self.assertEqual(cfg.bwd_groups, 1)

  @parameterized.named_parameters(("wan22_ti2v_5b", 18_480), ("wan21_14b", 75_600), ("short", 1_040))
  def test_v7x_config_fits_vmem(self, seq_len):
    """On v7x (64 MiB VMEM per TensorCore) the forward P^T scratch and the tiled backward fit the v7x budgets."""
    with mock.patch.object(fm, "is_v7x", return_value=True):
      cfg = fm.make_config(seq_len, seq_len)
    tun = fm.V7X_TUNABLES
    self.assertEqual(cfg.vmem_limit, tun["VMEM_MIB"] * _MIB)
    self.assertLess(cfg.vmem_limit, 64 * _MIB)
    self.assertTrue(cfg.tiled)
    self.assertLessEqual(cfg.bq * cfg.bkv * 2, tun["FWD_P_VMEM_MAX"])
    self.assertLessEqual(cfg.bwd_groups, tun["BWD_Q_GROUPS_MAX"])
    vmem = fm._tiled_vmem(  # pylint: disable=protected-access
        _largest_group_rows(cfg), cfg.bq_b, cfg.bkv_b, cfg.bq_compute_b, cfg.bwd_groups > 1
    )
    self.assertLessEqual(vmem, tun["TILED_VMEM_MAX"])

  def test_v7x_wan21_splits_backward_into_q_groups(self):
    """Wan 2.1's whole-head f32 dq^T (38.8 MB) does not fit next to the v7x backward blocks: q groups."""
    with mock.patch.object(fm, "is_v7x", return_value=True):
      cfg = fm.make_config(75_600, 75_600)
    self.assertGreater(cfg.bwd_groups, 1)

  def test_group_sizes(self):
    self.assertEqual(fm._group_sizes(8, 1), [8])  # pylint: disable=protected-access
    self.assertEqual(fm._group_sizes(8, 3), [3, 3, 2])  # pylint: disable=protected-access
    self.assertEqual(sum(fm._group_sizes(37, 4)), 37)  # pylint: disable=protected-access

  def test_seq_real_scope(self):
    self.assertIsNone(fm.current_seq_real())
    with fm.seq_real_scope(1000):
      self.assertEqual(fm.current_seq_real(), 1000)
      with fm.seq_real_scope(None):
        self.assertIsNone(fm.current_seq_real())
      self.assertEqual(fm.current_seq_real(), 1000)
    self.assertIsNone(fm.current_seq_real())

  def test_rejects_bad_shapes(self):
    q = jnp.zeros((1, 1, 256, 64), jnp.bfloat16)
    with self.assertRaisesRegex(ValueError, "head_dim"):
      fm.fixed_max_flash_attention(q, q, q)
    q = jnp.zeros((1, 1, 256, _D), jnp.bfloat16)
    with self.assertRaisesRegex(ValueError, "shapes must match"):
      fm.fixed_max_flash_attention(q, q[:, :, :128], q)


class ShortKvConfigTest(unittest.TestCase):
  """Static block / head-group / key-padding helpers of `short_kv_cross_attention` (any backend)."""

  def test_pick_bq(self):
    self.assertEqual(xa._pick_bq(60, xa.BQ_FWD), 128)  # pylint: disable=protected-access
    for s in (1000, 9000, 18_560, 75_776):
      bq = xa._pick_bq(s, xa.BQ_FWD)  # pylint: disable=protected-access
      self.assertEqual(bq % 128, 0)
      self.assertLessEqual(bq, xa.BQ_FWD)
    # Longer text (T > 512) scales the cap down so the (T, bq) f32 temporaries fit VMEM.
    self.assertLessEqual(xa._pick_bq(75_776, xa.BQ_FWD, t_pad=2048), xa.BQ_FWD // 4)  # pylint: disable=protected-access

  def test_pick_group(self):
    self.assertEqual(xa._pick_group(24, 3), 3)  # pylint: disable=protected-access
    self.assertEqual(xa._pick_group(40, 3), 2)  # pylint: disable=protected-access
    self.assertEqual(xa._pick_group(1, 3), 1)  # pylint: disable=protected-access

  def test_key_bias(self):
    self.assertIsNone(xa._key_bias(512, 512))  # pylint: disable=protected-access
    bias = np.asarray(xa._key_bias(128, 77))  # pylint: disable=protected-access
    self.assertEqual(bias.shape, (128, 1))
    self.assertTrue(np.all(bias[:77] == 0.0))
    self.assertTrue(np.all(np.isneginf(bias[77:])))


class ResidualNameTest(parameterized.TestCase):
  """The kernels tag their saved residuals with `residual_checkpoint_name`, so remat policies can save / offload them."""

  def _residual_names(self, attention, *args):
    def loss(*xs):
      return jnp.sum(attention(*xs).astype(jnp.float32))

    policy = checkpoint_policies.save_only_these_names("self_attn")
    jaxpr = jax.make_jaxpr(jax.grad(jax.checkpoint(loss, policy=policy), argnums=(0, 1, 2)))(*args)
    return str(jaxpr)

  def test_fixed_max_tags_residuals(self):
    q = jax.ShapeDtypeStruct((1, 1, 1024, _D), jnp.bfloat16)
    text = self._residual_names(
        lambda q, k, v: fm.fixed_max_flash_attention(q, k, v, residual_checkpoint_name="self_attn"), q, q, q
    )
    self.assertIn("self_attn", text)

  def test_short_kv_tags_residuals(self):
    q = jax.ShapeDtypeStruct((1, 1024, 2 * _D), jnp.bfloat16)
    k = jax.ShapeDtypeStruct((1, 512, 2 * _D), jnp.bfloat16)
    text = self._residual_names(
        lambda q, k, v: xa.short_kv_cross_attention(q, k, v, heads=2, residual_checkpoint_name="self_attn"), q, k, k
    )
    self.assertIn("self_attn", text)


@pytest.mark.tpu_only
class FixedMaxAttentionTest(parameterized.TestCase):
  """`fixed_max_flash_attention` matches the float32 reference (forward and q / k / v gradients)."""

  def _check(self, seq_len, seq_real=None, force_fallback=False, heads=2):
    """Compares the kernel's output and q / k / v gradients on the real rows with the float32 reference."""
    q, k, v, w = _qkv((2, heads, seq_len, _D))
    real = seq_len if seq_real is None else seq_real
    scale = _D**-0.5
    # Reference: real rows attend to real keys only; compare (and differentiate) the real rows.
    keep = jnp.arange(seq_len) < real

    def kernel_loss(q, k, v):
      o = fm.fixed_max_flash_attention(q, k * scale, v, seq_real=seq_real)
      return jnp.sum(o[:, :, :real].astype(jnp.float32) * w[:, :, :real]), o

    def reference_loss(q, k, v):
      o = _softmax_attention(q, k, v, scale, keep_kv=keep, keep_q=keep)
      return jnp.sum(o[:, :, :real] * w[:, :, :real]), o

    with mock.patch.object(fm, "FORCE_FALLBACK", force_fallback):
      (_, out), grads = jax.jit(jax.value_and_grad(kernel_loss, argnums=(0, 1, 2), has_aux=True))(q, k, v)
    (_, out_ref), grads_ref = jax.jit(jax.value_and_grad(reference_loss, argnums=(0, 1, 2), has_aux=True))(q, k, v)
    self.assertLess(_rel_l2(out[:, :, :real], out_ref[:, :, :real]), 1e-2)
    for name, g, g_ref in zip("qkv", grads, grads_ref):
      if name != "q":  # padding rows never reach real keys / values, so dk / dv of real tokens are exact
        g, g_ref = g[:, :, :real], g_ref[:, :, :real]
      self.assertLess(_rel_l2(g, g_ref), 2e-2, name)
    self.assertTrue(np.all(np.isfinite(np.asarray(out, np.float32))))

  @parameterized.named_parameters(
      ("aligned", 1024, None, False),
      ("padded_in_kernel", 1040, 1000, False),  # S % 16 == 0: in-kernel padding, padding suffix of 40 tokens
      ("padded_by_xla", 1001, None, False),  # S % 16 != 0: jnp.pad / slice around the kernels
      ("online_softmax_fallback", 1040, 1000, True),
  )
  def test_matches_reference(self, seq_len, seq_real, force_fallback):
    """Forward and gradients for aligned, in-kernel padded, XLA padded and online-softmax-fallback cases."""
    self._check(seq_len, seq_real, force_fallback)

  def test_q_grouped_backward_matches_reference(self):
    """Forces the q-grouped tiled backward (the v7x path for long sequences) through a tight VMEM budget."""
    if fm.is_v7x():
      self.skipTest("the forced budget is for the module (non-v7x) tunables")
    seq_len, groups = 16_384, 4
    bq_b, bkv_b = fm._block(seq_len, 2048), fm._block(seq_len, 4736)  # pylint: disable=protected-access
    rows = fm._group_sizes(seq_len // bq_b, groups)[0] * bq_b  # pylint: disable=protected-access
    budget = fm._tiled_vmem(rows, bq_b, bkv_b, min(fm.BQ_COMPUTE_B, bq_b), True)  # pylint: disable=protected-access
    with mock.patch.object(fm, "BWD_Q_GROUPS_MAX", groups), mock.patch.object(fm, "TILED_VMEM_MAX", budget):
      cfg = fm.make_config(seq_len, seq_len)
      self.assertTrue(cfg.tiled)
      self.assertGreater(cfg.bwd_groups, 1)
      self._check(seq_len, heads=1)


@pytest.mark.tpu_only
class ShortKvCrossAttentionTest(parameterized.TestCase):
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
      o = xa.short_kv_cross_attention(q, k, v, scale=scale, heads=heads)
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


if __name__ == "__main__":
  unittest.main()
