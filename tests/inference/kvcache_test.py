# Copyright 2023–2025 Google LLC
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

"""Tests for KVCache."""

import unittest

from absl.testing import parameterized
from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np

from maxtext.common.common_types import MODEL_MODE_PREFILL, MODEL_MODE_AUTOREGRESSIVE
from maxtext.inference import kvcache


class MlaKVCacheTest(unittest.TestCase):
  """Tests for MLA KVCache."""

  def setUp(self):
    super().setUp()
    self.rng = jax.random.PRNGKey(42)
    self.batchsize = 4
    self.prefill_len = 100
    self.target_len = 196
    self.dtype = jnp.bfloat16
    self.kv_lora_rank = 512
    self.k_rope_head_dim = 64

  def test_update_kv_cache(self):
    test_module = kvcache.MlaKVCache(
        max_prefill_length=self.prefill_len,
        max_target_length=self.target_len,
        batch=self.batchsize,
        key_seq_len=self.prefill_len,
        value_seq_len=self.prefill_len,
        key_head_size=self.kv_lora_rank,
        value_head_size=self.k_rope_head_dim,
        dtype=self.dtype,
        model_mode=MODEL_MODE_PREFILL,
    )
    low_rank_main = jnp.ones((self.batchsize, self.prefill_len, self.kv_lora_rank), dtype=self.dtype) * 0.02
    key_rope = (
        jnp.ones(
            (self.batchsize, self.prefill_len, 1, self.k_rope_head_dim),
            dtype=self.dtype,
        )
        * 0.03
    )
    decoder_segment_ids = None
    model_mode = MODEL_MODE_PREFILL

    # Prefill step.
    _ = test_module(
        low_rank_main,
        key_rope,
        decoder_segment_ids,
        model_mode,
    )
    prefill_low_rank_main = jnp.transpose(
        test_module.cached_prefill_key[...],
        test_module.key_axis_order,
    )
    prefill_key_rope = jnp.transpose(
        test_module.cached_prefill_value[...],
        test_module.key_axis_order,
    )
    ar_low_rank_main = jnp.transpose(test_module.cached_ar_key[...], test_module.key_axis_order)
    ar_key_rope = jnp.transpose(test_module.cached_ar_value[...], test_module.key_axis_order)

    # Ensure prefill cache variables have correct shapes and values
    self.assertEqual(
        prefill_low_rank_main.shape,
        (self.batchsize, self.prefill_len, 1, self.kv_lora_rank),
    )
    self.assertEqual(
        prefill_key_rope.shape,
        (self.batchsize, self.prefill_len, 1, self.k_rope_head_dim),
    )
    self.assertEqual(prefill_low_rank_main[0][0][0][0], low_rank_main[0][0][0])
    self.assertEqual(prefill_key_rope[0][0][0][0], key_rope[0][0][0][0])

    # Ensure ar cache variables are initialized with right shape and 0 values
    self.assertEqual(
        ar_low_rank_main.shape,
        (self.batchsize, (self.target_len - self.prefill_len), 1, self.kv_lora_rank),
    )
    self.assertEqual(
        ar_key_rope.shape,
        (self.batchsize, (self.target_len - self.prefill_len), 1, self.k_rope_head_dim),
    )
    self.assertEqual(ar_low_rank_main[0][0][0][0], 0.0)
    self.assertEqual(ar_key_rope[0][0][0][0], 0.0)

    # Autoregressive step. Prefill remains same but updates autoregressive
    # variables
    model_mode = MODEL_MODE_AUTOREGRESSIVE
    low_rank_main_1 = jnp.ones((self.batchsize, 1, self.kv_lora_rank), dtype=self.dtype) * 0.04
    key_rope_1 = jnp.ones((self.batchsize, 1, 1, self.k_rope_head_dim), dtype=self.dtype) * 0.05
    _ = test_module(
        low_rank_main_1,
        key_rope_1,
        decoder_segment_ids,
        model_mode,
    )
    prefill_low_rank_main = jnp.transpose(
        test_module.cached_prefill_key[...],
        test_module.key_axis_order,
    )
    prefill_key_rope = jnp.transpose(
        test_module.cached_prefill_value[...],
        test_module.key_axis_order,
    )
    ar_low_rank_main = jnp.transpose(test_module.cached_ar_key[...], test_module.key_axis_order)
    ar_key_rope = jnp.transpose(test_module.cached_ar_value[...], test_module.key_axis_order)

    # Ensure prefill cache variables are same as before
    self.assertEqual(
        prefill_low_rank_main.shape,
        (self.batchsize, self.prefill_len, 1, self.kv_lora_rank),
    )
    self.assertEqual(
        prefill_key_rope.shape,
        (self.batchsize, self.prefill_len, 1, self.k_rope_head_dim),
    )
    self.assertEqual(prefill_low_rank_main[0][0][0][0], low_rank_main[0][0][0])
    self.assertEqual(prefill_key_rope[0][0][0][0], key_rope[0][0][0][0])

    # Ensure ar cache variables have correct shapes and are correctly populated
    ar_cache_len = self.target_len - self.prefill_len
    self.assertEqual(
        ar_low_rank_main.shape,
        (self.batchsize, ar_cache_len, 1, self.kv_lora_rank),
    )
    self.assertEqual(
        ar_key_rope.shape,
        (self.batchsize, ar_cache_len, 1, self.k_rope_head_dim),
    )
    self.assertEqual(ar_low_rank_main[0][0][0][0], low_rank_main_1[0][0][0])
    self.assertEqual(ar_key_rope[0][0][0][0], key_rope_1[0][0][0][0])


class KVCacheRaggedUpdateTest(parameterized.TestCase):
  """Checks that the ragged branch of `KVCache.update_ar_key_value` writes every batch row at its own length."""

  _BATCH = 4
  _HEADS = 2
  _HEAD_DIM = 8
  _PREFILL_LEN = 4
  _TARGET_LEN = 20  # 16 AR cache positions

  def _make_cache(self, ar_cache_axis_order):
    return kvcache.KVCache(
        max_prefill_length=self._PREFILL_LEN,
        max_target_length=self._TARGET_LEN,
        batch=self._BATCH,
        key_seq_len=1,
        value_seq_len=1,
        key_heads=self._HEADS,
        value_heads=self._HEADS,
        key_head_size=self._HEAD_DIM,
        value_head_size=self._HEAD_DIM,
        dtype=jnp.float32,
        ar_cache_axis_order=ar_cache_axis_order,
        model_mode=MODEL_MODE_AUTOREGRESSIVE,
    )

  @parameterized.named_parameters(
      ("default_layout", (1, 2, 0, 3)),
      ("mlperf_layout", (0, 2, 1, 3)),
  )
  def test_ragged_update_writes_every_batch_row_at_its_length(self, ar_cache_axis_order):
    # Without a mesh, the cache variables must be created without eager sharding.
    with nnx.use_eager_sharding(False):
      cache = self._make_cache(ar_cache_axis_order)
    # One new token per sequence, in logical [batch, sequence, heads, d_kv] order, distinct for every batch row.
    key = (1.0 + jnp.arange(self._BATCH, dtype=jnp.float32))[:, None, None, None] * jnp.ones(
        (self._BATCH, 1, self._HEADS, self._HEAD_DIM), jnp.float32
    )
    value = -key
    lengths = jnp.array([0, 3, 7, 15], jnp.int32)
    before = {
        name: np.asarray(kvcache.reverse_transpose(getattr(cache, name).get_value(), ar_cache_axis_order))
        for name in ("cached_ar_key", "cached_ar_value")
    }

    cache.update_ar_key_value(
        key,
        value,
        cache.ar_key_vars,
        cache.ar_value_vars,
        one_hot_indices=jnp.array([0], jnp.int32),
        lengths=lengths,
        use_ragged_attention=True,
    )

    for name, token in (("cached_ar_key", key), ("cached_ar_value", value)):
      with self.subTest(name):
        after = np.asarray(kvcache.reverse_transpose(getattr(cache, name).get_value(), ar_cache_axis_order))
        expected = before[name].copy()
        for b in range(self._BATCH):
          expected[b, int(lengths[b])] = np.asarray(token[b, 0])
        np.testing.assert_array_equal(after, expected)
