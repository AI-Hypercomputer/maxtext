# Copyright 2023–2027 Google LLC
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
"""Tests for the block-masked JAX flash attention custom VJP."""

from __future__ import annotations

from absl.testing import absltest
from absl.testing import parameterized
import jax
import jax.numpy as jnp
from maxtext.kernels.attention import jax_flash_attention
import numpy as np

_MASK_VALUE = -0.7 * float(np.finfo(np.float32).max)


def _reference_attention(q, k, v, segment_ids, mask, cap, sinks=None):
  """Dense attention with a runtime mask, segment ids, GQA, and optional sinks."""
  num_q_heads, num_kv_heads = q.shape[1], k.shape[1]
  k = jnp.repeat(k, num_q_heads // num_kv_heads, axis=1)
  v = jnp.repeat(v, num_q_heads // num_kv_heads, axis=1)
  logits = jnp.einsum("bhqd,bhkd->bhqk", q, k)
  if cap is not None:
    logits = jnp.tanh(logits / cap) * cap
  full_mask = mask[:, None] if mask.ndim == 3 else mask[None, None]
  if segment_ids is not None:
    seg_mask = segment_ids.q[:, :, None] == segment_ids.kv[:, None, :]
    full_mask = jnp.logical_and(full_mask, seg_mask[:, None])
  logits = jnp.where(full_mask, logits, _MASK_VALUE)
  if sinks is not None:
    sink_logits = jnp.broadcast_to(sinks[None, :, None, None], (*logits.shape[:-1], 1))
    probs = jax.nn.softmax(jnp.concatenate([logits, sink_logits], axis=-1), axis=-1)[..., :-1]
  else:
    probs = jax.nn.softmax(logits, axis=-1)
  return jnp.einsum("bhqk,bhkd->bhqd", probs, v)


class FlashAttentionBlockMaskedCustomVjpTest(parameterized.TestCase):

  @parameterized.named_parameters(
      {
          "testcase_name": "mha_3d_mask",
          "num_q_heads": 4,
          "num_kv_heads": 4,
          "mask_ndim": 3,
          "segments": True,
          "cap": None,
      },
      {
          "testcase_name": "mqa_3d_mask",
          "num_q_heads": 4,
          "num_kv_heads": 1,
          "mask_ndim": 3,
          "segments": True,
          "cap": None,
      },
      {
          "testcase_name": "gqa_2d_mask",
          "num_q_heads": 4,
          "num_kv_heads": 2,
          "mask_ndim": 2,
          "segments": False,
          "cap": None,
      },
      {
          "testcase_name": "batch_equals_heads",
          "num_q_heads": 2,
          "num_kv_heads": 2,
          "mask_ndim": 3,
          "segments": True,
          "cap": None,
      },
      {"testcase_name": "soft_cap", "num_q_heads": 4, "num_kv_heads": 4, "mask_ndim": 3, "segments": False, "cap": 5.0},
      # Production runs in bfloat16. This case checks that the custom VJP
      # returns cotangents in the input dtype and stays close to float32.
      {
          "testcase_name": "gqa_3d_mask_bf16",
          "num_q_heads": 4,
          "num_kv_heads": 2,
          "mask_ndim": 3,
          "segments": True,
          "cap": None,
          "dtype": jnp.bfloat16,
      },
      # q_len above _LONG_SEQUENCE_THRESHOLD (4096) runs the long-sequence
      # forward kernel. No segments: kv_len is too short for a second segment.
      {
          "testcase_name": "gqa_3d_mask_bf16_long_seq",
          "num_q_heads": 4,
          "num_kv_heads": 2,
          "mask_ndim": 3,
          "segments": False,
          "cap": None,
          "dtype": jnp.bfloat16,
          "q_len": 4128,
      },
      {
          "testcase_name": "mha_3d_mask_sinks",
          "num_q_heads": 4,
          "num_kv_heads": 4,
          "mask_ndim": 3,
          "segments": True,
          "cap": None,
          "use_sinks": True,
      },
      {
          "testcase_name": "mqa_3d_mask_sinks",
          "num_q_heads": 4,
          "num_kv_heads": 1,
          "mask_ndim": 3,
          "segments": True,
          "cap": None,
          "use_sinks": True,
      },
      {
          "testcase_name": "soft_cap_sinks",
          "num_q_heads": 4,
          "num_kv_heads": 4,
          "mask_ndim": 3,
          "segments": False,
          "cap": 5.0,
          "use_sinks": True,
      },
      {
          "testcase_name": "gqa_3d_mask_bf16_sinks",
          "num_q_heads": 4,
          "num_kv_heads": 2,
          "mask_ndim": 3,
          "segments": True,
          "cap": None,
          "dtype": jnp.bfloat16,
          "use_sinks": True,
      },
      {
          "testcase_name": "gqa_3d_mask_bf16_long_seq_sinks",
          "num_q_heads": 4,
          "num_kv_heads": 2,
          "mask_ndim": 3,
          "segments": False,
          "cap": None,
          "dtype": jnp.bfloat16,
          "q_len": 4128,
          "use_sinks": True,
      },
  )
  def test_matches_dense_reference(
      self,
      num_q_heads,
      num_kv_heads,
      mask_ndim,
      segments,
      cap,
      dtype=jnp.float32,
      q_len=32,
      use_sinks=False,
  ):
    batch, kv_len, head_dim, v_head_dim = 2, 64, 16, 8
    keys = jax.random.split(jax.random.key(0), 6)
    q = jax.random.normal(keys[0], (batch, num_q_heads, q_len, head_dim), jnp.float32)
    k = jax.random.normal(keys[1], (batch, num_kv_heads, kv_len, head_dim), jnp.float32)
    v = jax.random.normal(keys[2], (batch, num_kv_heads, kv_len, v_head_dim), jnp.float32)
    cotangent = jax.random.normal(keys[3], (batch, num_q_heads, q_len, v_head_dim), jnp.float32)
    sinks = jax.random.normal(keys[5], (num_q_heads,), jnp.float32) if use_sinks else None
    # Round the inputs to `dtype` once, so that the reference and the kernel
    # see the same values and the test measures only the kernel error.
    q, k, v = (x.astype(dtype).astype(jnp.float32) for x in (q, k, v))
    if sinks is not None:
      sinks = sinks.astype(dtype).astype(jnp.float32)

    mask_shape = (batch, q_len, kv_len) if mask_ndim == 3 else (q_len, kv_len)
    mask = jax.random.bernoulli(keys[4], 0.5, mask_shape)
    # Keep the diagonal so that no query row is fully masked.
    mask = jnp.logical_or(mask, jnp.eye(q_len, kv_len, dtype=jnp.bool_))

    segment_ids = None
    if segments:
      q_seg = jnp.broadcast_to((jnp.arange(q_len) >= q_len // 2).astype(jnp.int32), (batch, q_len))
      kv_seg = jnp.broadcast_to((jnp.arange(kv_len) >= q_len // 2).astype(jnp.int32), (batch, kv_len))
      segment_ids = jax_flash_attention.SegmentIds(q=q_seg, kv=kv_seg)

    def loss_and_out(fn, q, k, v, sinks):
      out = fn(q, k, v, sinks)
      return jnp.sum(out.astype(jnp.float32) * cotangent), out

    def flash(q, k, v, sinks):
      sinks_in = None if sinks is None else sinks.astype(dtype)
      out, _ = jax_flash_attention.flash_attention_block_masked_custom_vjp(
          q.astype(dtype),
          k.astype(dtype),
          v.astype(dtype),
          segment_ids,
          mask,
          16,
          16,
          _MASK_VALUE,
          cap,
          sinks_in,
      )
      return out

    def reference(q, k, v, sinks):
      return _reference_attention(q, k, v, segment_ids, mask, cap, sinks)

    def assert_close(actual, expected, err_msg):
      actual = np.asarray(actual, np.float32)
      expected = np.asarray(expected, np.float32)
      if dtype == jnp.float32:
        np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-4, err_msg=err_msg)
      else:
        # The kernel rounds p to bfloat16 for P @ V, so a few elements can
        # differ a lot. Check the error over the whole array. Plain autodiff
        # through flash_attention_block_masked is at about 2% on these cases,
        # and a bfloat16 logsumexp or bfloat16 logits push the custom VJP to
        # about 2%, so 1% catches both.
        rel_err = np.linalg.norm(actual - expected) / np.linalg.norm(expected)
        self.assertLess(rel_err, 1e-2, msg=err_msg)

    argnums = (0, 1, 2, 3) if use_sinks else (0, 1, 2)
    names = ("q", "k", "v", "sinks") if use_sinks else ("q", "k", "v")
    (_, flash_out), flash_grads = jax.jit(
        jax.value_and_grad(lambda *a: loss_and_out(flash, *a), argnums=argnums, has_aux=True)
    )(q, k, v, sinks)
    (_, ref_out), reference_grads = jax.jit(
        jax.value_and_grad(lambda *a: loss_and_out(reference, *a), argnums=argnums, has_aux=True)
    )(q, k, v, sinks)
    assert_close(flash_out, ref_out, "out")
    for name, actual, expected in zip(names, flash_grads, reference_grads):
      assert_close(actual, expected, f"d{name}")

  @parameterized.named_parameters(
      ("no_sinks", False),
      ("with_sinks", True),
  )
  def test_cotangents_keep_input_dtype(self, use_sinks):
    """The backward pass must not return float32 cotangents for bf16 inputs."""
    batch, num_heads, q_len, kv_len, head_dim = 1, 4, 32, 32, 16
    keys = jax.random.split(jax.random.key(1), 4)
    q = jax.random.normal(keys[0], (batch, num_heads, q_len, head_dim), jnp.bfloat16)
    k = jax.random.normal(keys[1], (batch, num_heads, kv_len, head_dim), jnp.bfloat16)
    v = jax.random.normal(keys[2], (batch, num_heads, kv_len, head_dim), jnp.bfloat16)
    sinks = jax.random.normal(keys[3], (num_heads,), jnp.bfloat16) if use_sinks else None
    mask = jnp.tril(jnp.ones((q_len, kv_len), jnp.bool_))

    def grad_fn(q_, k_, v_, sinks_):
      def loss(q_in, k_in, v_in, sinks_in):
        out, _ = jax_flash_attention.flash_attention_block_masked_custom_vjp(
            q_in, k_in, v_in, None, mask, 16, 16, _MASK_VALUE, None, sinks_in
        )
        return jnp.sum(out.astype(jnp.float32))

      argnums = (0, 1, 2, 3) if use_sinks else (0, 1, 2)
      return jax.grad(loss, argnums=argnums)(q_, k_, v_, sinks_)

    names = ("q", "k", "v", "sinks") if use_sinks else ("q", "k", "v")
    for name, cotangent in zip(names, jax.jit(grad_fn)(q, k, v, sinks)):
      self.assertEqual(cotangent.dtype, jnp.bfloat16, msg=f"d{name}")

  def test_row_without_keys_in_first_active_tile_bf16(self):
    """Query rows with no key in their first active tile must not produce NaN.

    With sparse masks (such as an indexer mask), a tile can be active because
    some rows attend to keys in it while other rows in the same block have none.
    With bfloat16 inputs and float32 logits in the custom VJP forward, those
    rows must still produce finite outputs and gradients matching the reference.
    """
    batch, num_heads, q_len, kv_len, head_dim, block = 1, 2, 32, 64, 16, 16
    keys = jax.random.split(jax.random.key(2), 4)
    q, k, v = (
        jax.random.normal(keys[i], (batch, num_heads, length, head_dim), jnp.bfloat16).astype(jnp.float32)
        for i, length in enumerate((q_len, kv_len, kv_len))
    )
    cotangent = jax.random.normal(keys[3], (batch, num_heads, q_len, head_dim), jnp.float32)
    # Sparse, indexer-like mask. In query block 0, row 0 selects only key 20 (kv
    # block 1) and rows 1..15 select only key 40 (kv block 2). kv block 0 is
    # skipped, and kv block 1 is active only because of row 0. Rows 16..31 are
    # causal.
    mask = np.zeros((q_len, kv_len), np.bool_)
    mask[0, 20] = True
    mask[1:block, 40] = True
    mask[block:, :] = np.tril(np.ones((q_len, kv_len), np.bool_))[block:, :]
    mask = jnp.asarray(mask)

    def flash(q, k, v):
      out, _ = jax_flash_attention.flash_attention_block_masked_custom_vjp(
          q.astype(jnp.bfloat16),
          k.astype(jnp.bfloat16),
          v.astype(jnp.bfloat16),
          None,
          mask,
          block,
          block,
          _MASK_VALUE,
          None,
      )
      return out.astype(jnp.float32)

    def reference(q, k, v):
      return _reference_attention(q, k, v, None, mask, None)

    def loss(fn, q, k, v):
      return jnp.sum(fn(q, k, v) * cotangent)

    out = jax.jit(flash)(q, k, v)
    self.assertTrue(bool(jnp.all(jnp.isfinite(out))), msg="NaN or Inf in the output")
    flash_grads = jax.jit(jax.grad(lambda *a: loss(flash, *a), argnums=(0, 1, 2)))(q, k, v)
    reference_grads = jax.grad(lambda *a: loss(reference, *a), argnums=(0, 1, 2))(q, k, v)
    for name, grad in zip("qkv", flash_grads):
      self.assertTrue(bool(jnp.all(jnp.isfinite(grad))), msg=f"NaN or Inf in d{name}")
    # Every row has at least one active key, so all rows must match the reference.
    for name, actual, expected in [("out", out, reference(q, k, v))] + list(zip("qkv", flash_grads, reference_grads)):
      rel_err = np.linalg.norm(np.asarray(actual) - np.asarray(expected)) / np.linalg.norm(np.asarray(expected))
      self.assertLess(rel_err, 1e-2, msg=name)

  @parameterized.named_parameters(
      {
          "testcase_name": "f32_inputs_bf16_logits",
          "input_dtype": jnp.float32,
          "logits_dtype": jnp.bfloat16,
      },
      {
          "testcase_name": "bf16_inputs_f32_logits",
          "input_dtype": jnp.bfloat16,
          "logits_dtype": jnp.float32,
      },
  )
  def test_row_without_keys_in_first_active_tile_fuse_logits(self, input_dtype, logits_dtype):
    """Fused-logits forward must stay finite when input and logits dtypes differ."""
    batch, num_heads, q_len, kv_len, head_dim, block = 1, 2, 32, 64, 16, 16
    keys = jax.random.split(jax.random.key(3), 3)
    q, k, v = (
        jax.random.normal(keys[i], (batch, num_heads, length, head_dim), input_dtype).astype(jnp.float32)
        for i, length in enumerate((q_len, kv_len, kv_len))
    )
    mask = np.zeros((q_len, kv_len), np.bool_)
    mask[0, 20] = True
    mask[1:block, 40] = True
    mask[block:, :] = np.tril(np.ones((q_len, kv_len), np.bool_))[block:, :]
    mask = jnp.asarray(mask)

    out = jax.jit(
        lambda q, k, v: jax_flash_attention.flash_attention_block_masked(
            q.astype(input_dtype),
            k.astype(input_dtype),
            v.astype(input_dtype),
            segment_ids=None,
            block_kv=block,
            block_q=block,
            mask=mask,
            mask_value=_MASK_VALUE,
            logits_dtype=logits_dtype,
            fuse_logits=True,
        )
    )(q, k, v)
    out_f32 = out.astype(jnp.float32)
    self.assertTrue(bool(jnp.all(jnp.isfinite(out_f32))), msg="NaN or Inf in the output")
    expected = _reference_attention(q, k, v, None, mask, None)
    rel_err = np.linalg.norm(np.asarray(out_f32) - np.asarray(expected)) / np.linalg.norm(np.asarray(expected))
    self.assertLess(rel_err, 1e-2)

  def test_fuse_logits_with_sinks_matches_reference(self):
    """Direct flash_attention_block_masked(..., fuse_logits=True, sinks=...) matches reference."""
    batch, num_q_heads, num_kv_heads, q_len, kv_len, head_dim, block = (
        2,
        4,
        2,
        32,
        64,
        16,
        16,
    )
    keys = jax.random.split(jax.random.key(4), 6)
    q = jax.random.normal(keys[0], (batch, num_q_heads, q_len, head_dim), jnp.float32)
    k = jax.random.normal(keys[1], (batch, num_kv_heads, kv_len, head_dim), jnp.float32)
    v = jax.random.normal(keys[2], (batch, num_kv_heads, kv_len, head_dim), jnp.float32)
    sinks = jax.random.normal(keys[3], (num_q_heads,), jnp.float32)
    cotangent = jax.random.normal(keys[4], (batch, num_q_heads, q_len, head_dim), jnp.float32)
    mask = jnp.logical_or(
        jax.random.bernoulli(keys[5], 0.5, (batch, q_len, kv_len)),
        jnp.eye(q_len, kv_len, dtype=jnp.bool_),
    )

    def flash_loss(q_, k_, v_, sinks_):
      out = jax_flash_attention.flash_attention_block_masked(
          q_,
          k_,
          v_,
          segment_ids=None,
          block_kv=block,
          block_q=block,
          mask=mask,
          mask_value=_MASK_VALUE,
          logits_dtype=jnp.float32,
          fuse_logits=True,
          sinks=sinks_,
      )
      return jnp.sum(out * cotangent), out

    def ref_loss(q_, k_, v_, sinks_):
      out = _reference_attention(q_, k_, v_, None, mask, None, sinks_)
      return jnp.sum(out * cotangent), out

    (_, actual_out), actual_grads = jax.jit(jax.value_and_grad(flash_loss, argnums=(0, 1, 2, 3), has_aux=True))(
        q, k, v, sinks
    )
    (_, expected_out), expected_grads = jax.jit(jax.value_and_grad(ref_loss, argnums=(0, 1, 2, 3), has_aux=True))(
        q, k, v, sinks
    )

    np.testing.assert_allclose(np.asarray(actual_out), np.asarray(expected_out), rtol=1e-4, atol=1e-4)
    for name, actual_g, expected_g in zip(("q", "k", "v", "sinks"), actual_grads, expected_grads):
      np.testing.assert_allclose(
          np.asarray(actual_g),
          np.asarray(expected_g),
          rtol=1e-4,
          atol=1e-4,
          err_msg=f"d{name}",
      )

  def test_fully_masked_rows_with_sinks_produce_zero_output_and_finite_grads(
      self,
  ):
    """Fully masked rows with sinks yield zero output and exact finite grads."""
    batch, num_heads, q_len, kv_len, head_dim, block = 1, 2, 32, 32, 16, 16
    keys = jax.random.split(jax.random.key(5), 5)
    q = jax.random.normal(keys[0], (batch, num_heads, q_len, head_dim), jnp.float32)
    k = jax.random.normal(keys[1], (batch, num_heads, kv_len, head_dim), jnp.float32)
    v = jax.random.normal(keys[2], (batch, num_heads, kv_len, head_dim), jnp.float32)
    sinks = jax.random.normal(keys[3], (num_heads,), jnp.float32)
    cotangent = jax.random.normal(keys[4], (batch, num_heads, q_len, head_dim), jnp.float32)

    # First query block is fully masked; row 16 in block 1 is also fully masked.
    mask = np.zeros((q_len, kv_len), np.bool_)
    tril = np.tril(np.ones((q_len, kv_len), np.bool_))
    mask[block + 1 :, :] = tril[block + 1 :, :]
    mask = jnp.asarray(mask)

    def flash(q, k, v, sinks):
      out, _ = jax_flash_attention.flash_attention_block_masked_custom_vjp(
          q, k, v, None, mask, block, block, _MASK_VALUE, None, sinks
      )
      return out

    def flash_loss(q, k, v, sinks):
      out = flash(q, k, v, sinks)
      return jnp.sum(out * cotangent), out

    def ref_loss(q, k, v, sinks):
      out = _reference_attention(q, k, v, None, mask, None, sinks)
      return jnp.sum(out * cotangent), out

    (_, out), flash_grads = jax.jit(jax.value_and_grad(flash_loss, argnums=(0, 1, 2, 3), has_aux=True))(q, k, v, sinks)
    (_, expected), ref_grads = jax.jit(jax.value_and_grad(ref_loss, argnums=(0, 1, 2, 3), has_aux=True))(q, k, v, sinks)

    np.testing.assert_array_equal(np.asarray(out[:, :, : block + 1, :]), 0.0)
    np.testing.assert_allclose(np.asarray(out), np.asarray(expected), rtol=1e-4, atol=1e-4)
    for name, actual, expected_g in zip(("q", "k", "v", "sinks"), flash_grads, ref_grads):
      self.assertTrue(bool(jnp.all(jnp.isfinite(actual))), msg=f"NaN/Inf in d{name}")
      np.testing.assert_allclose(
          np.asarray(actual),
          np.asarray(expected_g),
          rtol=1e-4,
          atol=1e-4,
          err_msg=f"d{name}",
      )

  def test_mixed_dtype_and_extreme_sinks(self):
    """Mixed bf16 Q/K/V and fp32 extreme sinks keep dtypes and stay finite."""
    batch, num_heads, q_len, kv_len, head_dim = 2, 4, 32, 32, 16
    keys = jax.random.split(jax.random.key(6), 4)
    q = jax.random.normal(keys[0], (batch, num_heads, q_len, head_dim), jnp.bfloat16)
    k = jax.random.normal(keys[1], (batch, num_heads, kv_len, head_dim), jnp.bfloat16)
    v = jax.random.normal(keys[2], (batch, num_heads, kv_len, head_dim), jnp.bfloat16)
    sinks = jnp.array([-50.0, 50.0, -2.0, 2.0], dtype=jnp.float32)
    cotangent = jax.random.normal(keys[3], (batch, num_heads, q_len, head_dim), jnp.float32)
    mask = jnp.tril(jnp.ones((q_len, kv_len), jnp.bool_))

    def flash_loss(q_, k_, v_, sinks_):
      out, _ = jax_flash_attention.flash_attention_block_masked_custom_vjp(
          q_, k_, v_, None, mask, 16, 16, _MASK_VALUE, None, sinks_
      )
      return jnp.sum(out.astype(jnp.float32) * cotangent), out

    def ref_loss(q_, k_, v_, sinks_):
      out = _reference_attention(q_, k_, v_, None, mask, None, sinks_)
      return jnp.sum(out * cotangent), out

    (_, flash_out), flash_grads = jax.jit(jax.value_and_grad(flash_loss, argnums=(0, 1, 2, 3), has_aux=True))(
        q, k, v, sinks
    )
    (_, ref_out), ref_grads = jax.jit(jax.value_and_grad(ref_loss, argnums=(0, 1, 2, 3), has_aux=True))(
        q.astype(jnp.float32),
        k.astype(jnp.float32),
        v.astype(jnp.float32),
        sinks,
    )

    self.assertEqual(flash_out.dtype, jnp.bfloat16)
    for name, g, expected_dtype in zip(
        ("q", "k", "v", "sinks"),
        flash_grads,
        (jnp.bfloat16, jnp.bfloat16, jnp.bfloat16, jnp.float32),
    ):
      self.assertEqual(g.dtype, expected_dtype, msg=f"d{name}")
      self.assertTrue(bool(jnp.all(jnp.isfinite(g))), msg=f"NaN/Inf in d{name}")

    for name, actual, expected in [("out", flash_out, ref_out)] + list(
        zip(("q", "k", "v", "sinks"), flash_grads, ref_grads)
    ):
      actual_f32 = np.asarray(actual, np.float32)
      expected_f32 = np.asarray(expected, np.float32)
      rel_err = np.linalg.norm(actual_f32 - expected_f32) / np.linalg.norm(expected_f32)
      self.assertLess(rel_err, 1e-2, msg=name)

  def test_sinks_invalid_shape_raises(self):
    """Mismatched sinks shape fails fast with ValueError."""
    q = jnp.zeros((1, 4, 16, 8), jnp.float32)
    k = jnp.zeros((1, 2, 16, 8), jnp.float32)
    v = jnp.zeros((1, 2, 16, 8), jnp.float32)
    mask = jnp.ones((16, 16), jnp.bool_)
    bad_sinks = jnp.zeros((2,), jnp.float32)
    with self.assertRaisesRegex(ValueError, r"sinks must have shape \(4,\)"):
      jax_flash_attention.flash_attention_block_masked_custom_vjp(
          q, k, v, None, mask, 16, 16, _MASK_VALUE, None, bad_sinks
      )


if __name__ == "__main__":
  absltest.main()
