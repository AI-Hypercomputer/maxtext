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
"""Tests for the block-masked JAX flash attention custom VJP."""

from __future__ import annotations

from absl.testing import absltest
from absl.testing import parameterized
import jax
import jax.numpy as jnp
from maxtext.kernels.attention import jax_flash_attention
import numpy as np

_MASK_VALUE = -0.7 * float(np.finfo(np.float32).max)


def _reference_attention(q, k, v, segment_ids, mask, cap):
  """Dense attention with a runtime mask, segment ids and GQA broadcasting."""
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
  return jnp.einsum("bhqk,bhkd->bhqd", jax.nn.softmax(logits, axis=-1), v)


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
  )
  def test_matches_dense_reference(
      self, num_q_heads, num_kv_heads, mask_ndim, segments, cap, dtype=jnp.float32, q_len=32
  ):
    batch, kv_len, head_dim, v_head_dim = 2, 64, 16, 8
    keys = jax.random.split(jax.random.key(0), 5)
    q = jax.random.normal(keys[0], (batch, num_q_heads, q_len, head_dim), jnp.float32)
    k = jax.random.normal(keys[1], (batch, num_kv_heads, kv_len, head_dim), jnp.float32)
    v = jax.random.normal(keys[2], (batch, num_kv_heads, kv_len, v_head_dim), jnp.float32)
    cotangent = jax.random.normal(keys[3], (batch, num_q_heads, q_len, v_head_dim), jnp.float32)
    # Round the inputs to `dtype` once, so that the reference and the kernel
    # see the same values and the test measures only the kernel error.
    q, k, v = (x.astype(dtype).astype(jnp.float32) for x in (q, k, v))

    mask_shape = (batch, q_len, kv_len) if mask_ndim == 3 else (q_len, kv_len)
    mask = jax.random.bernoulli(keys[4], 0.5, mask_shape)
    # Keep the diagonal so that no query row is fully masked.
    mask = jnp.logical_or(mask, jnp.eye(q_len, kv_len, dtype=jnp.bool_))

    segment_ids = None
    if segments:
      q_seg = jnp.broadcast_to((jnp.arange(q_len) >= q_len // 2).astype(jnp.int32), (batch, q_len))
      kv_seg = jnp.broadcast_to((jnp.arange(kv_len) >= q_len // 2).astype(jnp.int32), (batch, kv_len))
      segment_ids = jax_flash_attention.SegmentIds(q=q_seg, kv=kv_seg)

    def loss(fn, q, k, v):
      return jnp.sum(fn(q, k, v).astype(jnp.float32) * cotangent)

    def flash(q, k, v):
      out, _ = jax_flash_attention.flash_attention_block_masked_custom_vjp(
          q.astype(dtype), k.astype(dtype), v.astype(dtype), segment_ids, mask, 16, 16, _MASK_VALUE, cap
      )
      return out

    def reference(q, k, v):
      return _reference_attention(q, k, v, segment_ids, mask, cap)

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

    assert_close(jax.jit(flash)(q, k, v), reference(q, k, v), "out")
    flash_grads = jax.jit(jax.grad(lambda *a: loss(flash, *a), argnums=(0, 1, 2)))(q, k, v)
    reference_grads = jax.grad(lambda *a: loss(reference, *a), argnums=(0, 1, 2))(q, k, v)
    for name, actual, expected in zip("qkv", flash_grads, reference_grads):
      assert_close(actual, expected, f"d{name}")

  def test_cotangents_keep_input_dtype(self):
    """The backward pass must not return float32 cotangents for bf16 inputs."""
    batch, num_heads, q_len, kv_len, head_dim = 1, 2, 32, 32, 16
    keys = jax.random.split(jax.random.key(1), 3)
    q = jax.random.normal(keys[0], (batch, num_heads, q_len, head_dim), jnp.bfloat16)
    k = jax.random.normal(keys[1], (batch, num_heads, kv_len, head_dim), jnp.bfloat16)
    v = jax.random.normal(keys[2], (batch, num_heads, kv_len, head_dim), jnp.bfloat16)
    mask = jnp.tril(jnp.ones((q_len, kv_len), jnp.bool_))

    def loss(q, k, v):
      out, _ = jax_flash_attention.flash_attention_block_masked_custom_vjp(q, k, v, None, mask, 16, 16, _MASK_VALUE, None)
      return jnp.sum(out.astype(jnp.float32))

    _, vjp_fn = jax.vjp(loss, q, k, v)
    for name, cotangent in zip("qkv", vjp_fn(jnp.float32(1.0))):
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


if __name__ == "__main__":
  absltest.main()
