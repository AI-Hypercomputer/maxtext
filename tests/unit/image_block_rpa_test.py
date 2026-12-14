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

"""Unit tests for attentions.image_block_rpa_inputs (bidirectional image blocks over RPA)."""

import unittest

import jax
import jax.numpy as jnp
import numpy as np

from maxtext.layers import attentions


def _dense_rpa_reference(
    q: np.ndarray,
    k_cache: np.ndarray,
    v_cache: np.ndarray,
    kv_lens: np.ndarray,
    page_indices: np.ndarray,
    cu_q_lens: np.ndarray,
    num_seqs: int,
    *,
    causal: bool,
    sliding_window: int | None = None,
) -> np.ndarray:
  """Dense float64 reference for ragged paged attention with 1 token per page."""
  num_tokens, num_heads, head_dim = q.shape
  pages_per_seq = page_indices.size // kv_lens.size
  table = page_indices.reshape(kv_lens.size, pages_per_seq)
  out = np.zeros((num_tokens, num_heads, head_dim), dtype=np.float64)
  for s in range(int(num_seqs)):
    q_start, q_end = int(cu_q_lens[s]), int(cu_q_lens[s + 1])
    kv_len = int(kv_lens[s])
    q_len = q_end - q_start
    if q_len == 0 or kv_len == 0:
      continue
    pages = table[s, :kv_len]
    ks = k_cache[pages]  # [kv_len, num_heads, head_dim]
    vs = v_cache[pages]
    qs = q[q_start:q_end]  # [q_len, num_heads, head_dim]
    logits = np.einsum("qhd,khd->hqk", qs, ks)
    q_pos = np.arange(kv_len - q_len, kv_len)[:, None]
    k_pos = np.arange(kv_len)[None, :]
    allowed = np.ones((q_len, kv_len), dtype=bool)
    if causal:
      allowed &= k_pos <= q_pos
    if sliding_window is not None:
      allowed &= k_pos > q_pos - sliding_window
    logits = np.where(allowed[None, :, :], logits, -1e30)
    logits -= np.max(logits, axis=-1, keepdims=True)
    probs = np.exp(logits)
    probs /= probs.sum(axis=-1, keepdims=True)
    out[q_start:q_end] = np.einsum("hqk,khd->qhd", probs, vs)
  return out


class ImageBlockRpaInputsTest(unittest.TestCase):
  """Tests for attentions.image_block_rpa_inputs."""

  def test_single_and_multiple_image_blocks_across_requests(self):
    # Request 0: 2 cached prefix tokens + 6 new tokens [T, I, I, T, I, T] -> blocks at positions [3..4] and [6].
    # Request 1: 0 cached tokens + 4 new tokens [I, I, I, T] -> block at positions [0..2].
    # 2 trailing padding tokens (even if marked True, must be ignored).
    is_image = jnp.array([False, True, True, False, True, False, True, True, True, False, True, True])
    seq_lens = jnp.array([8, 4, 0, 0], dtype=jnp.int32)
    block_tables = jnp.array(
        [
            10,
            11,
            12,
            13,
            14,
            15,
            16,
            17,
            20,
            21,
            22,
            23,
            0,
            0,
            0,
            0,
            30,
            31,
            32,
            33,
            0,
            0,
            0,
            0,
            40,
            41,
            42,
            43,
            0,
            0,
            0,
            0,
        ],
        dtype=jnp.int32,
    )
    query_start_loc = jnp.array([0, 6, 10, 10, 10], dtype=jnp.int32)
    request_distribution = jnp.array([0, 0, 2], dtype=jnp.int32)

    order, kv_lens, page_indices, cu_q_lens, distribution, in_block = jax.jit(attentions.image_block_rpa_inputs)(
        is_image, seq_lens, block_tables, query_start_loc, request_distribution
    )

    np.testing.assert_array_equal(
        in_block, np.array([False, True, True, False, True, False, True, True, True, False, False, False])
    )
    np.testing.assert_array_equal(distribution, np.array([0, 0, 3], dtype=np.int32))
    # Block 0: req 0 positions 3..4 (end=5, len=2).
    # Block 1: req 0 position 6 (end=7, len=1).
    # Block 2: req 1 positions 0..2 (end=3, len=3).
    np.testing.assert_array_equal(kv_lens, np.array([5, 7, 3, 0], dtype=np.int32))
    np.testing.assert_array_equal(cu_q_lens, np.array([0, 2, 3, 6, 6], dtype=np.int32))
    # Block 0 and 1 inherit req 0's page table (10..17); block 2 inherits req 1's page table (20..23).
    tables = np.asarray(page_indices).reshape(4, 8)
    np.testing.assert_array_equal(tables[0], np.arange(10, 18))
    np.testing.assert_array_equal(tables[1], np.arange(10, 18))
    np.testing.assert_array_equal(tables[2, :4], np.arange(20, 24))
    # First 6 entries of order are the 6 in-block tokens in original order; argsort(order) restores them.
    np.testing.assert_array_equal(order[:6], np.array([1, 2, 4, 6, 7, 8], dtype=np.int32))
    tokens = np.arange(12)
    np.testing.assert_array_equal(tokens[np.asarray(order)][np.argsort(np.asarray(order))], tokens)

  def test_text_only_step_produces_zero_blocks(self):
    is_image = jnp.zeros((6,), dtype=bool)
    seq_lens = jnp.array([4, 2], dtype=jnp.int32)
    block_tables = jnp.arange(8, dtype=jnp.int32)
    query_start_loc = jnp.array([0, 4, 6], dtype=jnp.int32)
    request_distribution = jnp.array([0, 0, 2], dtype=jnp.int32)

    _, kv_lens, _, cu_q_lens, distribution, in_block = attentions.image_block_rpa_inputs(
        is_image, seq_lens, block_tables, query_start_loc, request_distribution
    )

    np.testing.assert_array_equal(in_block, np.zeros((6,), dtype=bool))
    np.testing.assert_array_equal(distribution, np.array([0, 0, 0], dtype=np.int32))
    np.testing.assert_array_equal(kv_lens, np.array([0, 0], dtype=np.int32))
    np.testing.assert_array_equal(cu_q_lens, np.array([0, 0, 0], dtype=np.int32))

  def test_overflow_blocks_past_max_num_seqs_fall_back_to_causal(self):
    # max_num_seqs = 2, but request 0 has 3 separate image blocks: [I, T, I, T, I].
    is_image = jnp.array([True, False, True, False, True])
    seq_lens = jnp.array([5, 0], dtype=jnp.int32)
    block_tables = jnp.arange(10, dtype=jnp.int32)
    query_start_loc = jnp.array([0, 5, 5], dtype=jnp.int32)
    request_distribution = jnp.array([0, 0, 1], dtype=jnp.int32)

    _, kv_lens, _, cu_q_lens, distribution, in_block = attentions.image_block_rpa_inputs(
        is_image, seq_lens, block_tables, query_start_loc, request_distribution
    )

    np.testing.assert_array_equal(in_block, np.array([True, False, True, False, False]))
    np.testing.assert_array_equal(distribution, np.array([0, 0, 2], dtype=np.int32))
    np.testing.assert_array_equal(kv_lens, np.array([1, 3], dtype=np.int32))
    np.testing.assert_array_equal(cu_q_lens, np.array([0, 1, 2], dtype=np.int32))

  def test_two_call_attention_matches_dense_bidirectional_reference(self):
    # Two requests in one step, request 0 with two image blocks and request 1 with one image block.
    rng = np.random.default_rng(0)
    num_tokens, num_heads, head_dim = 14, 2, 4
    sliding_window = 5
    # Req 0 (len 9): [T, I, I, I, T, I, I, T, T] -> blocks [1..3], [5..6]
    # Req 1 (len 5): [T, I, I, I, T]             -> block  [1..3]
    is_image = np.array(
        [False, True, True, True, False, True, True, False, False, False, True, True, True, False],
        dtype=bool,
    )
    seq_lens = np.array([9, 5, 0], dtype=np.int32)
    block_tables = np.array(
        [
            0,
            1,
            2,
            3,
            4,
            5,
            6,
            7,
            8,
            9,
            10,
            11,
            12,
            13,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
        ],
        dtype=np.int32,
    )
    query_start_loc = np.array([0, 9, 14, 14], dtype=np.int32)
    request_distribution = np.array([0, 0, 2], dtype=np.int32)

    q = rng.normal(size=(num_tokens, num_heads, head_dim))
    k = rng.normal(size=(num_tokens, num_heads, head_dim))
    v = rng.normal(size=(num_tokens, num_heads, head_dim))

    # Two-call RPA scheme: causal call + non-causal call over image_block_rpa_inputs.
    causal_out = _dense_rpa_reference(
        q, k, v, seq_lens, block_tables, query_start_loc, 2, causal=True, sliding_window=sliding_window
    )
    order, b_kv_lens, b_pages, b_cu_q, b_dist, in_block = attentions.image_block_rpa_inputs(
        jnp.asarray(is_image),
        jnp.asarray(seq_lens),
        jnp.asarray(block_tables),
        jnp.asarray(query_start_loc),
        jnp.asarray(request_distribution),
    )
    order_np = np.asarray(order)
    block_out = _dense_rpa_reference(
        q[order_np],
        k,
        v,
        np.asarray(b_kv_lens),
        np.asarray(b_pages),
        np.asarray(b_cu_q),
        int(b_dist[2]),
        causal=False,
        sliding_window=sliding_window,
    )
    two_call_out = np.where(np.asarray(in_block)[:, None, None], block_out[np.argsort(order_np)], causal_out)

    # Direct dense reference with MaxText's causal + bidirectional-within-image-block + sliding-window mask.
    expected = np.zeros_like(two_call_out)
    for start, end in ((0, 9), (9, 14)):
      length = end - start
      img = is_image[start:end]
      # Assign each contiguous run of image tokens a distinct block id (0 for text).
      block_id = np.zeros(length, dtype=np.int32)
      cur = 0
      for i in range(length):
        if img[i]:
          if i == 0 or not img[i - 1]:
            cur += 1
          block_id[i] = cur
      q_pos = np.arange(length)[:, None]
      k_pos = np.arange(length)[None, :]
      same_img_block = (block_id[:, None] > 0) & (block_id[:, None] == block_id[None, :])
      allowed = ((k_pos <= q_pos) | same_img_block) & (k_pos > q_pos - sliding_window)
      logits = np.einsum("qhd,khd->hqk", q[start:end], k[start:end])
      logits = np.where(allowed[None, :, :], logits, -1e30)
      logits -= np.max(logits, axis=-1, keepdims=True)
      probs = np.exp(logits)
      probs /= probs.sum(axis=-1, keepdims=True)
      expected[start:end] = np.einsum("hqk,khd->qhd", probs, v[start:end])

    np.testing.assert_allclose(two_call_out, expected, rtol=1e-12, atol=1e-12)


if __name__ == "__main__":
  unittest.main()
