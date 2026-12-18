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

"""Tests for the Wan training attention kernels (`maxtext.m3.models.wan`).

`fixed_max_flash_attention` (self attention) and `short_kv_cross_attention` (cross attention to the text tokens), and
the shared `core.kernels.tpu_vmem_capacity_bytes` that selects their chip presets. The static block / padding / VMEM
choices and the residual naming run on any backend; the numerics (forward and q / k / v gradients against a float32
softmax reference) are Pallas TPU only.
"""

import dataclasses
import unittest
from unittest import mock

import pytest

pytest.importorskip("diffusers")  # maxtext.m3.models.wan needs diffusers (TPU pre-training requirements).

# pylint: disable=wrong-import-position
from absl.testing import parameterized
import jax
from jax.ad_checkpoint import checkpoint_policies
import jax.numpy as jnp
import numpy as np

from maxtext.m3.core import kernels as core_kernels
from maxtext.m3.models.wan import fixed_max_flash_attention as fm
from maxtext.m3.models.wan import short_kv_cross_attention as xa

# pylint: enable=wrong-import-position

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


def _capacity(mib):
  """Patches the common VMEM-capacity lookup (both kernels call it through `core_kernels`)."""
  return mock.patch.object(core_kernels, "tpu_vmem_capacity_bytes", return_value=None if mib is None else mib * _MIB)


class TpuVmemCapacityTest(parameterized.TestCase):
  """`core.kernels.tpu_vmem_capacity_bytes` off a live TPU: from the (virtual) mesh's `device_kind` (CPU AOT)."""

  @parameterized.named_parameters(
      ("v4", "TPU v4", 16),
      ("v5e", "TPU v5 lite", 128),
      ("v5p", "TPU v5p", 64),
      ("v6e", "TPU v6 lite", 128),
      ("v7x", "TPU7x", 64),
      ("no_tpu_mesh", "", None),
      ("cpu", "cpu", None),
  )
  def test_capacity_from_mesh_device_kind(self, kind, mib):
    with (
        mock.patch.object(core_kernels.jax, "default_backend", return_value="cpu"),
        mock.patch.object(core_kernels, "_mesh_device_kind", return_value=kind),
    ):
      self.assertEqual(core_kernels.tpu_vmem_capacity_bytes(), None if mib is None else mib * _MIB)


class FixedMaxConfigTest(parameterized.TestCase):
  """Static padded-length / block / VMEM choices of `fixed_max_flash_attention` (pure Python, any backend)."""

  def test_padded_len(self):
    t = fm.DEFAULT_TUNABLES
    self.assertEqual(fm.padded_len(18_480, t), 18_560)  # Wan 2.2 TI2V-5B 720p: 145 x 128
    self.assertEqual(fm.padded_len(75_600, t), 75_776)  # Wan 2.1 14B 720p: 16 x 4736
    self.assertEqual(fm.padded_len(4_096, t), 4_096)
    for s in (1, 60, 1001, 9000):
      self.assertEqual(fm.padded_len(s, t) % fm.NUM_LANES, 0)
      self.assertGreaterEqual(fm.padded_len(s, t), s)

  def test_make_config_validates_seq_real(self):
    with self.assertRaisesRegex(ValueError, "seq_real"):
      fm.make_config(1024, 0, fm.DEFAULT_TUNABLES)
    with self.assertRaisesRegex(ValueError, "seq_real"):
      fm.make_config(1024, 1025, fm.DEFAULT_TUNABLES)

  def test_wan22_default_config(self):
    cfg = fm.make_config(18_480, 18_480, fm.DEFAULT_TUNABLES)
    self.assertEqual(cfg.s, 18_560)
    self.assertTrue(cfg.inpad)  # the kernels pad in their loads; no XLA pad / slice
    self.assertEqual((cfg.bq_b, cfg.bkv_b), (3712, 3712))
    self.assertEqual(cfg.bwd_groups, 1)
    self.assertEqual(cfg.vmem_limit, 100 * _MIB)

  def test_wan21_default_config(self):
    cfg = fm.make_config(75_600, 75_600, fm.DEFAULT_TUNABLES)
    self.assertEqual(cfg.s, 75_776)
    self.assertEqual((cfg.bq, cfg.bkv), (4736, 4736))
    self.assertEqual((cfg.bq_b, cfg.bkv_b), (2048, 4736))
    self.assertEqual(cfg.bwd_groups, 1)

  @parameterized.named_parameters(
      ("v6e", 128, fm.DEFAULT_TUNABLES), ("v7x", 64, fm.SMALL_VMEM_TUNABLES), ("unknown", None, fm.DEFAULT_TUNABLES)
  )
  def test_default_tunables_by_capacity(self, mib, preset):
    with _capacity(mib):
      self.assertIs(fm.default_tunables(), preset)

  def test_unsupported_small_vmem_raises(self):
    with _capacity(16), self.assertRaisesRegex(ValueError, "VMEM per TensorCore"):
      fm.default_tunables()

  def test_tunables_are_frozen_and_used_as_given(self):
    with self.assertRaises(dataclasses.FrozenInstanceError):
      fm.DEFAULT_TUNABLES.vmem_mib = 1  # pytype: disable=attribute-error
    custom = dataclasses.replace(fm.SMALL_VMEM_TUNABLES, vmem_mib=40)
    with _capacity(128):  # an explicit value is not merged with the chip preset
      self.assertEqual(fm.make_config(1024, 1024, custom).vmem_limit, 40 * _MIB)

  @parameterized.named_parameters(("wan22_ti2v_5b", 18_480), ("wan21_14b", 75_600), ("short", 1_040))
  def test_small_vmem_config_fits_vmem(self, seq_len):
    """On 64 MiB chips (v7x) the forward P^T scratch and the tiled backward fit the SMALL_VMEM_TUNABLES budgets."""
    t = fm.SMALL_VMEM_TUNABLES
    cfg = fm.make_config(seq_len, seq_len, t)
    self.assertEqual(cfg.vmem_limit, t.vmem_mib * _MIB)
    self.assertLess(cfg.vmem_limit, 64 * _MIB)
    self.assertLessEqual(cfg.bq * cfg.bkv * 2, t.fwd_p_vmem_max)
    self.assertLessEqual(cfg.bwd_groups, t.bwd_q_groups_max)
    vmem = fm._tiled_vmem(  # pylint: disable=protected-access
        _largest_group_rows(cfg), cfg.bq_b, cfg.bkv_b, cfg.bq_compute_b, cfg.bwd_groups > 1
    )
    self.assertLessEqual(vmem, t.tiled_vmem_max)

  def test_small_vmem_wan21_splits_backward_into_q_groups(self):
    """Wan 2.1's whole-head f32 dq^T (38.8 MB) does not fit next to the 64 MiB-chip backward blocks: q groups."""
    self.assertGreater(fm.make_config(75_600, 75_600, fm.SMALL_VMEM_TUNABLES).bwd_groups, 1)

  def test_long_sequence_uses_q_groups(self):
    """Where one dq^T does not fit (here forced by a tight budget) the backward splits the q blocks into groups."""
    tight = dataclasses.replace(fm.DEFAULT_TUNABLES, tiled_vmem_max=60 * _MIB)  # one dq^T needs ~83 MiB here
    self.assertGreater(fm.make_config(75_600, 75_600, tight).bwd_groups, 1)

  def test_too_long_sequence_raises(self):
    tiny = dataclasses.replace(fm.DEFAULT_TUNABLES, tiled_vmem_max=1 * _MIB)
    with self.assertRaisesRegex(ValueError, "too long"):
      fm.make_config(75_600, 75_600, tiny)

  def test_group_sizes(self):
    self.assertEqual(fm._group_sizes(8, 1), [8])  # pylint: disable=protected-access
    self.assertEqual(fm._group_sizes(8, 3), [3, 3, 2])  # pylint: disable=protected-access
    self.assertEqual(sum(fm._group_sizes(37, 4)), 37)  # pylint: disable=protected-access

  def test_rejects_bad_shapes(self):
    q = jnp.zeros((1, 1, 256, 64), jnp.bfloat16)
    kwargs = {"seq_real": 256, "scale": 1.0, "residual_checkpoint_name": None}
    with self.assertRaisesRegex(ValueError, "head_dim"):
      fm.fixed_max_flash_attention(q, q, q, **kwargs)
    q = jnp.zeros((1, 1, 256, _D), jnp.bfloat16)
    with self.assertRaisesRegex(ValueError, "shapes must match"):
      fm.fixed_max_flash_attention(q, q[:, :, :128], q, **kwargs)


class ShortKvConfigTest(parameterized.TestCase):
  """Static block / head-group / key-padding helpers, presets and validation of `short_kv_cross_attention`."""

  def test_pick_bq(self):
    t = xa.DEFAULT_TUNABLES
    self.assertEqual(xa._pick_bq(60, t.bq_fwd, t.bq_ref_t, t), 128)  # pylint: disable=protected-access
    for s in (1000, 9000, 18_560, 75_776):
      bq = xa._pick_bq(s, t.bq_fwd, t.bq_ref_t, t)  # pylint: disable=protected-access
      self.assertEqual(bq % xa.NUM_LANES, 0)
      self.assertLessEqual(bq, t.bq_fwd)
    # Longer text (T > bq_ref_t) scales the cap down so the (T, bq) f32 temporaries fit VMEM.
    self.assertLessEqual(xa._pick_bq(75_776, t.bq_fwd, 4 * t.bq_ref_t, t), t.bq_fwd // 4)  # pylint: disable=protected-access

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

  def test_rejects_bad_inputs(self):
    q = jnp.zeros((1, 64, 2 * _D), jnp.bfloat16)
    k = jnp.zeros((1, 32, 2 * _D), jnp.bfloat16)
    kw = {"scale": 0.1, "heads": 2, "residual_checkpoint_name": None}
    with self.assertRaisesRegex(ValueError, "at least one query"):
      xa.short_kv_cross_attention(q[:, :0], k, k, **kw)
    with self.assertRaisesRegex(ValueError, "at least one key"):
      xa.short_kv_cross_attention(q, k[:, :0], k[:, :0], **kw)
    with self.assertRaisesRegex(ValueError, "heads=0"):
      xa.short_kv_cross_attention(q, k, k, **{**kw, "heads": 0})
    with self.assertRaisesRegex(ValueError, "head_dim"):
      xa.short_kv_cross_attention(q[:, :, :64], k[:, :, :64], k[:, :, :64], **{**kw, "heads": 1})  # head_dim 64
    with self.assertRaisesRegex(ValueError, "not divisible"):
      xa.short_kv_cross_attention(q, k, k, **{**kw, "heads": 3})
    with self.assertRaisesRegex(ValueError, "bad shapes"):
      xa.short_kv_cross_attention(q, k, k[:, :16], **kw)
    long_k = jnp.zeros((1, xa.MAX_T + 1, 2 * _D), jnp.bfloat16)
    with self.assertRaisesRegex(ValueError, "MAX_T"):
      xa.short_kv_cross_attention(q, long_k, long_k, **kw)
    # Not [B, S|T, H*D]: a 2D k (would index k.shape[2]) or a 4D k whose third dim happens to equal H*D.
    with self.assertRaisesRegex(ValueError, r"\[B, S\|T, H\*D\]"):
      xa.short_kv_cross_attention(q, k[0], k[0], **kw)
    k4 = jnp.zeros((1, 32, 2 * _D, 1), jnp.bfloat16)
    with self.assertRaisesRegex(ValueError, r"\[B, S\|T, H\*D\]"):
      xa.short_kv_cross_attention(q, k4, k4, **kw)
    # H*D = 0: head_dim 0 is a multiple of 128 but must still be rejected.
    with self.assertRaisesRegex(ValueError, "positive multiple"):
      xa.short_kv_cross_attention(q[:, :, :0], k[:, :, :0], k[:, :, :0], **kw)

  @parameterized.named_parameters(("v6e", 128, 64), ("v7x", 64, 62), ("unknown", None, 64))
  def test_vmem_limit_by_capacity(self, capacity_mib, limit_mib):
    with _capacity(capacity_mib):
      self.assertEqual(xa.default_tunables().vmem_limit, limit_mib * _MIB)

  def test_unsupported_small_vmem_raises(self):
    q = jnp.zeros((1, 64, 2 * _D), jnp.bfloat16)
    with _capacity(16), self.assertRaisesRegex(ValueError, "VMEM per TensorCore"):
      xa.short_kv_cross_attention(q, q[:, :32], q[:, :32], scale=0.1, heads=2, residual_checkpoint_name=None)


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
        lambda q, k, v: fm.fixed_max_flash_attention(
            q, k, v, seq_real=1024, scale=1.0, residual_checkpoint_name="self_attn"
        ),
        q,
        q,
        q,
    )
    self.assertIn("self_attn", text)

  def test_short_kv_tags_residuals(self):
    q = jax.ShapeDtypeStruct((1, 1024, 2 * _D), jnp.bfloat16)
    k = jax.ShapeDtypeStruct((1, 512, 2 * _D), jnp.bfloat16)
    text = self._residual_names(
        lambda q, k, v: xa.short_kv_cross_attention(q, k, v, scale=0.1, heads=2, residual_checkpoint_name="self_attn"),
        q,
        k,
        k,
    )
    self.assertIn("self_attn", text)


@pytest.mark.tpu_only
class FixedMaxAttentionTest(parameterized.TestCase):
  """`fixed_max_flash_attention` matches the float32 reference (forward and q / k / v gradients)."""

  def _check(self, seq_len, seq_real=None, heads=2, batch=2, scale_mode="prescaled", tunables=None):
    """Compares the kernel's output and q / k / v gradients on the real rows with the float32 reference.

    scale_mode: "prescaled" (k * scale with scale=1.0, as Wan calls it), "inv_sqrt_d" (scale=1/sqrt(D) applied by the
    kernel) or "explicit" (scale=0.05).
    """
    q, k, v, w = _qkv((batch, heads, seq_len, _D))
    real = seq_len if seq_real is None else seq_real
    scale = 0.05 if scale_mode == "explicit" else _D**-0.5
    # Reference: real rows attend to real keys only; compare (and differentiate) the real rows.
    keep = jnp.arange(seq_len) < real

    def kernel_loss(q, k, v):
      kernel_scale = scale
      if scale_mode == "prescaled":
        k, kernel_scale = k * scale, 1.0
      o = fm.fixed_max_flash_attention(
          q, k, v, seq_real=real, scale=kernel_scale, residual_checkpoint_name=None, tunables=tunables
      )
      return jnp.sum(o[:, :, :real].astype(jnp.float32) * w[:, :, :real]), o

    def reference_loss(q, k, v):
      o = _softmax_attention(q, k, v, scale, keep_kv=keep, keep_q=keep)
      return jnp.sum(o[:, :, :real] * w[:, :, :real]), o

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
    tunables = dataclasses.replace(fm.default_tunables(), force_fallback=force_fallback)
    self._check(seq_len, seq_real, tunables=tunables)

  @parameterized.named_parameters(("inv_sqrt_d", "inv_sqrt_d"), ("explicit_scale", "explicit"))
  def test_scale_argument(self, scale_mode):
    """The kernel applies a given scale to q (the other cases pass pre-scaled k with scale=1.0)."""
    self._check(1040, 1000, scale_mode=scale_mode)

  def test_q_grouped_backward_matches_reference(self):
    """Forces the q-grouped tiled backward through a tight VMEM budget, with in-kernel padding, a padding suffix
    (seq_real < S, so the last group writes a partial tail block of dq) and two heads."""
    base = fm.default_tunables()
    if base is not fm.DEFAULT_TUNABLES:
      self.skipTest("the forced budget is derived from DEFAULT_TUNABLES (>= 128 MiB VMEM chips)")
    seq_len, seq_real, groups = 16_368, 16_200, 4  # S_pad = 16,384: 8 q blocks of 2048, 4 groups of 2
    sp = fm.padded_len(seq_len, base)
    bq_b, bkv_b = fm._block(sp, 2048), fm._block(sp, 4736)  # pylint: disable=protected-access
    rows = fm._group_sizes(sp // bq_b, groups)[0] * bq_b  # pylint: disable=protected-access
    budget = fm._tiled_vmem(rows, bq_b, bkv_b, min(base.bq_compute_b, bq_b), True)  # pylint: disable=protected-access
    tunables = dataclasses.replace(base, bwd_q_groups_max=groups, tiled_vmem_max=budget)
    cfg = fm.make_config(seq_len, seq_real, tunables)
    self.assertEqual(cfg.bwd_groups, groups)
    self.assertTrue(cfg.inpad)
    self._check(seq_len, seq_real, heads=2, batch=1, tunables=tunables)


@pytest.mark.tpu_only
class ShortKvCrossAttentionTest(parameterized.TestCase):
  """`short_kv_cross_attention` ([B, S, H*D] layout) matches the float32 reference."""

  @parameterized.named_parameters(
      ("text_512", 1000, 512, 0.1),
      ("text_77_padded", 1024, 77, 0.1),
      ("short_video", 60, 32, 0.1),
      ("multi_block", 9000, 512, 0.1),
      ("inv_sqrt_d_scale", 1000, 512, _D**-0.5),
  )
  def test_matches_reference(self, seq_len, text_len, scale):
    heads = 3
    q, k, v, w = _qkv((2, seq_len, heads * _D), (2, text_len, heads * _D))
    ref_scale = scale

    def heads_first(x):
      return x.reshape(*x.shape[:2], heads, _D).transpose(0, 2, 1, 3)

    def kernel_loss(q, k, v):
      o = xa.short_kv_cross_attention(q, k, v, scale=scale, heads=heads, residual_checkpoint_name=None)
      return jnp.sum(o.astype(jnp.float32) * w), o

    def reference_loss(q, k, v):
      o = _softmax_attention(heads_first(q), heads_first(k), heads_first(v), ref_scale)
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
