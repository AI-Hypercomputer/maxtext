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


"""Tests for Attentions."""

import functools
import itertools
import math
import os
import random
import sys
import types
import unittest
import warnings
import copy
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
from flax import linen as nn
from flax import nnx
from flax.linen import partitioning as nn_partitioning
import jax
import jax.numpy as jnp
from jax.experimental.pallas.ops.tpu.splash_attention import splash_attention_mask
from jax.sharding import AxisType, Mesh, NamedSharding, PartitionSpec
from maxtext.utils import max_utils
from maxtext.utils import maxtext_utils
from maxtext.utils import sharding
from maxtext.common.gcloud_stub import is_decoupled

from maxtext.common.common_types import (
    AttentionType,
    DECODING_ACTIVE_SEQUENCE_INDICATOR,
    DecoderBlockType,
    LENGTH,
    MODEL_MODE_AUTOREGRESSIVE,
    MODEL_MODE_PREFILL,
    MODEL_MODE_TRAIN,
    DEFAULT_MASK_VALUE,
    Q_LENGTH,
    ShardMode,
)
from maxtext.layers.attention_mla import IndexerShareState, MLA
from maxtext.layers import attention_compressed
from maxtext.layers.attention_compressed import CompressedAttention
from maxtext.layers import attention_op
from maxtext.layers.attention_op import (
    AttentionOp,
    BlockCausalMask,
    ChunkedCausalMask,
    _cudnn_supports_packed_layout,
    _extract_cudnn_packed_seqlens_and_offsets,
    _generate_block_causal_attention_mask,
    _generate_chunk_attention_mask,
    _make_bidirectional_block_mask,
    _resolve_attention_type,
)
from maxtext.layers import attentions
from maxtext.layers.attentions import Attention, fp8_kv_fake_quant
from maxtext.layers import embeddings
from maxtext.layers import quantizations
from maxtext.kernels.attention import jax_flash_attention
from maxtext.kernels.attention import splash_attention_kernel as maxtext_splash_attention_kernel
from maxtext.configs import pyconfig
from maxtext.models.qwen3 import Qwen3NextGatedDeltaNet
import numpy as np
import pytest
import qwix

from tests.utils import attention_test_util
from tests.utils import hlo_test_utils
from tests.utils.test_helpers import get_test_config_path


class JaxFlashAttentionTest(unittest.TestCase):
  """Tests for JAX flash attention."""

  def test_flash_attention_block_masked_soft_cap(self):
    cap = 1.0
    mask_value = -1.0e9
    query = jnp.array([[[[10.0], [10.0]]]], dtype=jnp.float32)
    key = jnp.array([[[[10.0], [0.0]]]], dtype=jnp.float32)
    value = jnp.array([[[[1.0], [3.0]]]], dtype=jnp.float32)
    mask = jnp.array([[True, True], [True, False]])
    mask_obj = splash_attention_mask.NumpyMask(mask)

    output = jax_flash_attention.flash_attention_block_masked(
        query,
        key,
        value,
        segment_ids=None,
        block_kv=2,
        block_q=1,
        mask=mask_obj,
        mask_value=mask_value,
        cap=cap,
    )

    logits = jnp.einsum("bhqd,bhkd->bhqk", query, key)
    logits = jnp.tanh(logits / cap) * cap
    logits = jnp.where(mask[None, None, :, :], logits, mask_value)
    expected = jnp.einsum("bhqk,bhkd->bhqd", jax.nn.softmax(logits, axis=-1), value)
    np.testing.assert_allclose(
        np.asarray(output),
        np.asarray(expected),
        rtol=1e-2,
        atol=1e-2,
    )

  def test_flash_attention_block_masked_per_example_mask(self):
    batch, heads, q_len, kv_len, head_dim = 2, 2, 8, 16, 4
    rng = np.random.default_rng(0)
    query = jnp.asarray(rng.normal(size=(batch, heads, q_len, head_dim)), dtype=jnp.float32)
    key = jnp.asarray(rng.normal(size=(batch, heads, kv_len, head_dim)), dtype=jnp.float32)
    value = jnp.asarray(rng.normal(size=(batch, heads, kv_len, head_dim)), dtype=jnp.float32)
    mask = np.tril(np.ones((batch, q_len, kv_len), dtype=bool), k=kv_len - q_len)
    mask[1, :, ::3] = False  # each batch item gets a different sparsity pattern
    mask = jnp.asarray(mask)

    def block_masked_qkv(q, k, v):
      return jax_flash_attention.flash_attention_block_masked(
          q,
          k,
          v,
          segment_ids=None,
          block_kv=4,
          block_q=4,
          mask=mask,
          mask_value=-1.0e9,
          logits_dtype=jnp.float32,
          loop_unroll=False,
          fuse_logits=False,
      )

    def block_masked(q):
      return block_masked_qkv(q, key, value)

    def dense_qkv(q, k, v):
      logits = jnp.einsum("bhqd,bhkd->bhqk", q, k)
      logits = jnp.where(mask[:, None, :, :], logits, -1.0e9)
      return jnp.einsum("bhqk,bhkd->bhqd", jax.nn.softmax(logits, axis=-1), v)

    def dense(q):
      return dense_qkv(q, key, value)

    np.testing.assert_allclose(np.asarray(block_masked(query)), np.asarray(dense(query)), rtol=1e-4, atol=1e-4)

    grads_block = jax.grad(lambda q, k, v: jnp.sum(block_masked_qkv(q, k, v) ** 2), argnums=(0, 1, 2))(query, key, value)
    grads_dense = jax.grad(lambda q, k, v: jnp.sum(dense_qkv(q, k, v) ** 2), argnums=(0, 1, 2))(query, key, value)
    for grad_block, grad_dense in zip(grads_block, grads_dense):
      np.testing.assert_allclose(np.asarray(grad_block), np.asarray(grad_dense), rtol=1e-3, atol=1e-3)

    output, stats = jax_flash_attention.flash_attention_block_masked(
        query,
        key,
        value,
        segment_ids=None,
        block_kv=4,
        block_q=4,
        mask=mask,
        mask_value=-1.0e9,
        logits_dtype=jnp.float32,
        loop_unroll=False,
        fuse_logits=False,
        save_residuals=True,
    )
    np.testing.assert_allclose(np.asarray(output), np.asarray(dense(query)), rtol=1e-4, atol=1e-4)
    dense_logits = jnp.einsum("bhqd,bhkd->bhqk", query, key)
    dense_max_logits = jnp.max(jnp.where(mask[:, None, :, :], dense_logits, -1.0e9), axis=-1)
    np.testing.assert_allclose(np.asarray(stats["max_logits"]), np.asarray(dense_max_logits), rtol=1e-4, atol=1e-4)

  def test_flash_attention_block_masked_non_divisible_blocks(self):
    batch, heads, seq_len, head_dim = 1, 1, 192, 4
    rng = np.random.default_rng(0)
    query = jnp.asarray(rng.normal(size=(batch, heads, seq_len, head_dim)), dtype=jnp.float32)
    key = jnp.asarray(rng.normal(size=(batch, heads, seq_len, head_dim)), dtype=jnp.float32)
    value = jnp.asarray(rng.normal(size=(batch, heads, seq_len, head_dim)), dtype=jnp.float32)
    mask = jnp.ones((seq_len, seq_len), dtype=bool)

    with self.assertRaisesRegex(ValueError, "must be divisible by block_q"):
      jax_flash_attention.flash_attention_block_masked(
          query,
          key,
          value,
          segment_ids=None,
          block_kv=64,
          block_q=128,
          mask=mask,
          mask_value=-1.0e9,
      )

    with self.assertRaisesRegex(ValueError, "must be divisible by block_kv"):
      jax_flash_attention.flash_attention_block_masked(
          query,
          key,
          value,
          segment_ids=None,
          block_kv=128,
          block_q=64,
          mask=mask,
          mask_value=-1.0e9,
      )

  def test_flash_attention_block_masked_causal_mask(self):
    cap = 1.0
    mask_value = -1.0e9
    query = jnp.array([[[[10.0], [10.0]]]], dtype=jnp.float32)
    key = jnp.array([[[[10.0], [0.0]]]], dtype=jnp.float32)
    value = jnp.array([[[[1.0], [3.0]]]], dtype=jnp.float32)
    mask_obj = splash_attention_mask.CausalMask((2, 2))

    output = jax_flash_attention.flash_attention_block_masked(
        query,
        key,
        value,
        segment_ids=None,
        block_kv=2,
        block_q=1,
        mask=mask_obj,
        mask_value=mask_value,
        cap=cap,
    )

    mask_arr = mask_obj[:, :]
    logits = jnp.einsum("bhqd,bhkd->bhqk", query, key)
    logits = jnp.tanh(logits / cap) * cap
    logits = jnp.where(mask_arr[None, None, :, :], logits, mask_value)
    expected = jnp.einsum("bhqk,bhkd->bhqd", jax.nn.softmax(logits, axis=-1), value)
    np.testing.assert_allclose(
        np.asarray(output),
        np.asarray(expected),
        rtol=1e-2,
        atol=1e-2,
    )

  def test_flash_attention_block_masked_long_sequence(self):
    batch, heads, q_len, kv_len, head_dim = 1, 1, 8192, 8192, 32
    block_q, block_kv = 2048, 2048
    cap = 50.0
    mask_value = -1.0e9

    rng = np.random.default_rng(456)
    query = jnp.asarray(rng.normal(size=(batch, heads, q_len, head_dim)) / np.sqrt(head_dim), dtype=jnp.float32)
    key = jnp.asarray(rng.normal(size=(batch, heads, kv_len, head_dim)), dtype=jnp.float32)
    value = jnp.asarray(rng.normal(size=(batch, heads, kv_len, head_dim)), dtype=jnp.float32)
    mask_obj = splash_attention_mask.CausalMask((q_len, kv_len))

    output, stats = jax_flash_attention.flash_attention_block_masked(
        query,
        key,
        value,
        segment_ids=None,
        block_kv=block_kv,
        block_q=block_q,
        mask=mask_obj,
        mask_value=mask_value,
        cap=cap,
        save_residuals=True,
        logits_dtype=jnp.float32,
        loop_unroll=False,
    )

    mask_arr = mask_obj[:, :]
    logits = jnp.einsum("bhqd,bhkd->bhqk", query, key)
    logits = jnp.tanh(logits / cap) * cap
    logits = jnp.where(mask_arr[None, None, :, :], logits, mask_value)
    expected_output = jnp.einsum("bhqk,bhkd->bhqd", jax.nn.softmax(logits, axis=-1), value)
    expected_max_logits = jnp.max(logits, axis=-1)
    expected_logsumexp = jax.nn.logsumexp(logits, axis=-1)

    np.testing.assert_allclose(
        np.asarray(output),
        np.asarray(expected_output),
        rtol=1e-3,
        atol=1e-3,
    )
    np.testing.assert_allclose(
        np.asarray(stats["max_logits"]),
        np.asarray(expected_max_logits),
        rtol=1e-3,
        atol=1e-3,
    )
    np.testing.assert_allclose(
        np.asarray(stats["logsumexp"]),
        np.asarray(expected_logsumexp),
        rtol=1e-3,
        atol=1e-3,
    )

  def test_flash_attention_block_masked_long_sequence_no_residuals(self):
    batch, heads, q_len, kv_len, head_dim = 1, 1, 8192, 8192, 32
    block_q, block_kv = 2048, 2048
    mask_value = -1.0e9

    rng = np.random.default_rng(789)
    query = jnp.asarray(rng.normal(size=(batch, heads, q_len, head_dim)) / np.sqrt(head_dim), dtype=jnp.float32)
    key = jnp.asarray(rng.normal(size=(batch, heads, kv_len, head_dim)), dtype=jnp.float32)
    value = jnp.asarray(rng.normal(size=(batch, heads, kv_len, head_dim)), dtype=jnp.float32)
    mask_obj = splash_attention_mask.CausalMask((q_len, kv_len))

    output = jax_flash_attention.flash_attention_block_masked(
        query,
        key,
        value,
        segment_ids=None,
        block_kv=block_kv,
        block_q=block_q,
        mask=mask_obj,
        mask_value=mask_value,
        cap=None,
        save_residuals=False,
        logits_dtype=jnp.float32,
        loop_unroll=False,
    )

    mask_arr = mask_obj[:, :]
    logits = jnp.einsum("bhqd,bhkd->bhqk", query, key)
    logits = jnp.where(mask_arr[None, None, :, :], logits, mask_value)
    expected_output = jnp.einsum("bhqk,bhkd->bhqd", jax.nn.softmax(logits, axis=-1), value)

    np.testing.assert_allclose(
        np.asarray(output),
        np.asarray(expected_output),
        rtol=1e-3,
        atol=1e-3,
    )

  def test_flash_attention_bwd_mha(self):
    batch, heads, q_len, kv_len, head_dim = 2, 2, 32, 32, 16
    block_q, block_kv = 16, 16
    rng = np.random.default_rng(42)

    q = jnp.asarray(rng.normal(size=(batch, heads, q_len, head_dim)), dtype=jnp.float32)
    k = jnp.asarray(rng.normal(size=(batch, heads, kv_len, head_dim)), dtype=jnp.float32)
    v = jnp.asarray(rng.normal(size=(batch, heads, kv_len, head_dim)), dtype=jnp.float32)
    do = jnp.asarray(rng.normal(size=(batch, heads, q_len, head_dim)), dtype=jnp.float32)

    mask = jnp.ones((q_len, kv_len), dtype=bool)

    output, stats = jax_flash_attention.flash_attention_block_masked(
        q,
        k,
        v,
        segment_ids=None,
        block_kv=block_kv,
        block_q=block_q,
        mask=mask,
        mask_value=-1e30,
        save_residuals=True,
        logits_dtype=jnp.float32,
        loop_unroll=False,
    )

    dq, dk, dv = jax_flash_attention.flash_attention_bwd(
        q=q,
        k=k,
        v=v,
        o=output,
        do=do,
        logsumexp=stats["logsumexp"],
        mask=mask,
        block_q=block_q,
        block_kv=block_kv,
        dtype=jnp.float32,
    )

    def dense_attn(query, key, value):
      logits = jnp.einsum("bhqd,bhkd->bhqk", query, key)
      probs = jax.nn.softmax(logits, axis=-1)
      return jnp.einsum("bhqk,bhkd->bhqd", probs, value)

    grad_fn = jax.grad(
        lambda q_, k_, v_: jnp.sum(dense_attn(q_, k_, v_) * do),
        argnums=(0, 1, 2),
    )
    dq_ref, dk_ref, dv_ref = grad_fn(q, k, v)

    np.testing.assert_allclose(np.asarray(dq), np.asarray(dq_ref), rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(np.asarray(dk), np.asarray(dk_ref), rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(np.asarray(dv), np.asarray(dv_ref), rtol=1e-4, atol=1e-4)

  def test_flash_attention_bwd_gqa(self):
    batch, q_heads, kv_heads, q_len, kv_len, head_dim = 2, 4, 2, 32, 32, 16
    block_q, block_kv = 16, 16
    rng = np.random.default_rng(123)

    q = jnp.asarray(rng.normal(size=(batch, q_heads, q_len, head_dim)), dtype=jnp.float32)
    k = jnp.asarray(rng.normal(size=(batch, kv_heads, kv_len, head_dim)), dtype=jnp.float32)
    v = jnp.asarray(rng.normal(size=(batch, kv_heads, kv_len, head_dim)), dtype=jnp.float32)
    do = jnp.asarray(rng.normal(size=(batch, q_heads, q_len, head_dim)), dtype=jnp.float32)

    mask = jnp.ones((q_len, kv_len), dtype=bool)

    output, stats = jax_flash_attention.flash_attention_block_masked(
        q,
        k,
        v,
        segment_ids=None,
        block_kv=block_kv,
        block_q=block_q,
        mask=mask,
        mask_value=-1e30,
        save_residuals=True,
        logits_dtype=jnp.float32,
        loop_unroll=False,
    )

    dq, dk, dv = jax_flash_attention.flash_attention_bwd(
        q=q,
        k=k,
        v=v,
        o=output,
        do=do,
        logsumexp=stats["logsumexp"],
        mask=mask,
        block_q=block_q,
        block_kv=block_kv,
        dtype=jnp.float32,
    )

    def dense_gqa(query, key, value):
      head_mult = q_heads // kv_heads
      key_rep = jnp.repeat(key, head_mult, axis=1)
      value_rep = jnp.repeat(value, head_mult, axis=1)
      logits = jnp.einsum("bhqd,bhkd->bhqk", query, key_rep)
      probs = jax.nn.softmax(logits, axis=-1)
      return jnp.einsum("bhqk,bhkd->bhqd", probs, value_rep)

    grad_fn = jax.grad(
        lambda q_, k_, v_: jnp.sum(dense_gqa(q_, k_, v_) * do),
        argnums=(0, 1, 2),
    )
    dq_ref, dk_ref, dv_ref = grad_fn(q, k, v)

    np.testing.assert_allclose(np.asarray(dq), np.asarray(dq_ref), rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(np.asarray(dk), np.asarray(dk_ref), rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(np.asarray(dv), np.asarray(dv_ref), rtol=1e-4, atol=1e-4)

  def test_flash_attention_bwd_causal(self):
    batch, heads, q_len, kv_len, head_dim = 1, 2, 32, 32, 16
    block_q, block_kv = 16, 16
    rng = np.random.default_rng(456)

    q = jnp.asarray(rng.normal(size=(batch, heads, q_len, head_dim)), dtype=jnp.float32)
    k = jnp.asarray(rng.normal(size=(batch, heads, kv_len, head_dim)), dtype=jnp.float32)
    v = jnp.asarray(rng.normal(size=(batch, heads, kv_len, head_dim)), dtype=jnp.float32)
    do = jnp.asarray(rng.normal(size=(batch, heads, q_len, head_dim)), dtype=jnp.float32)

    mask_obj = splash_attention_mask.CausalMask((q_len, kv_len))
    mask_arr = mask_obj[:, :]

    output, stats = jax_flash_attention.flash_attention_block_masked(
        q,
        k,
        v,
        segment_ids=None,
        block_kv=block_kv,
        block_q=block_q,
        mask=mask_obj,
        mask_value=-1e30,
        save_residuals=True,
        logits_dtype=jnp.float32,
        loop_unroll=False,
    )

    dq, dk, dv = jax_flash_attention.flash_attention_bwd(
        q=q,
        k=k,
        v=v,
        o=output,
        do=do,
        logsumexp=stats["logsumexp"],
        mask=mask_obj,
        block_q=block_q,
        block_kv=block_kv,
        dtype=jnp.float32,
        is_causal=True,
    )

    def dense_causal(query, key, value):
      logits = jnp.einsum("bhqd,bhkd->bhqk", query, key)
      logits = jnp.where(mask_arr[None, None, :, :], logits, -1e30)
      probs = jax.nn.softmax(logits, axis=-1)
      return jnp.einsum("bhqk,bhkd->bhqd", probs, value)

    grad_fn = jax.grad(
        lambda q_, k_, v_: jnp.sum(dense_causal(q_, k_, v_) * do),
        argnums=(0, 1, 2),
    )
    dq_ref, dk_ref, dv_ref = grad_fn(q, k, v)

    np.testing.assert_allclose(np.asarray(dq), np.asarray(dq_ref), rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(np.asarray(dk), np.asarray(dk_ref), rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(np.asarray(dv), np.asarray(dv_ref), rtol=1e-4, atol=1e-4)

  def test_flash_attention_bwd_soft_cap(self):
    batch, heads, q_len, kv_len, head_dim = 1, 2, 32, 32, 16
    block_q, block_kv = 16, 16
    cap = 5.0
    rng = np.random.default_rng(789)

    q = jnp.asarray(rng.normal(size=(batch, heads, q_len, head_dim)), dtype=jnp.float32)
    k = jnp.asarray(rng.normal(size=(batch, heads, kv_len, head_dim)), dtype=jnp.float32)
    v = jnp.asarray(rng.normal(size=(batch, heads, kv_len, head_dim)), dtype=jnp.float32)
    do = jnp.asarray(rng.normal(size=(batch, heads, q_len, head_dim)), dtype=jnp.float32)

    mask = jnp.ones((q_len, kv_len), dtype=bool)

    output, stats = jax_flash_attention.flash_attention_block_masked(
        q,
        k,
        v,
        segment_ids=None,
        block_kv=block_kv,
        block_q=block_q,
        mask=mask,
        mask_value=-1e30,
        cap=cap,
        save_residuals=True,
        logits_dtype=jnp.float32,
        loop_unroll=False,
    )

    dq, dk, dv = jax_flash_attention.flash_attention_bwd(
        q=q,
        k=k,
        v=v,
        o=output,
        do=do,
        logsumexp=stats["logsumexp"],
        mask=mask,
        cap=cap,
        block_q=block_q,
        block_kv=block_kv,
        dtype=jnp.float32,
    )

    def dense_capped(query, key, value):
      logits = jnp.einsum("bhqd,bhkd->bhqk", query, key)
      logits = jnp.tanh(logits / cap) * cap
      probs = jax.nn.softmax(logits, axis=-1)
      return jnp.einsum("bhqk,bhkd->bhqd", probs, value)

    grad_fn = jax.grad(
        lambda q_, k_, v_: jnp.sum(dense_capped(q_, k_, v_) * do),
        argnums=(0, 1, 2),
    )
    dq_ref, dk_ref, dv_ref = grad_fn(q, k, v)

    np.testing.assert_allclose(np.asarray(dq), np.asarray(dq_ref), rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(np.asarray(dk), np.asarray(dk_ref), rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(np.asarray(dv), np.asarray(dv_ref), rtol=1e-4, atol=1e-4)

  def test_flash_attention_bwd_segment_ids(self):
    batch, heads, q_len, kv_len, head_dim = 1, 2, 32, 32, 16
    block_q, block_kv = 16, 16
    rng = np.random.default_rng(999)

    q = jnp.asarray(rng.normal(size=(batch, heads, q_len, head_dim)), dtype=jnp.float32)
    k = jnp.asarray(rng.normal(size=(batch, heads, kv_len, head_dim)), dtype=jnp.float32)
    v = jnp.asarray(rng.normal(size=(batch, heads, kv_len, head_dim)), dtype=jnp.float32)
    do = jnp.asarray(rng.normal(size=(batch, heads, q_len, head_dim)), dtype=jnp.float32)

    q_seg = jnp.array([[0] * 16 + [1] * 16], dtype=jnp.int32)
    kv_seg = jnp.array([[0] * 16 + [1] * 16], dtype=jnp.int32)
    segment_ids = jax_flash_attention.SegmentIds(q=q_seg, kv=kv_seg)

    mask = jnp.ones((q_len, kv_len), dtype=bool)

    output, stats = jax_flash_attention.flash_attention_block_masked(
        q,
        k,
        v,
        segment_ids=segment_ids,
        block_kv=block_kv,
        block_q=block_q,
        mask=mask,
        mask_value=-1e30,
        save_residuals=True,
        logits_dtype=jnp.float32,
        loop_unroll=False,
    )

    dq, dk, dv = jax_flash_attention.flash_attention_bwd(
        q=q,
        k=k,
        v=v,
        o=output,
        do=do,
        logsumexp=stats["logsumexp"],
        mask=mask,
        segment_ids=segment_ids,
        block_q=block_q,
        block_kv=block_kv,
        dtype=jnp.float32,
    )

    def dense_segmented(query, key, value):
      logits = jnp.einsum("bhqd,bhkd->bhqk", query, key)
      seg_mask = q_seg[:, None, :, None] == kv_seg[:, None, None, :]
      logits = jnp.where(seg_mask, logits, -1e30)
      probs = jax.nn.softmax(logits, axis=-1)
      return jnp.einsum("bhqk,bhkd->bhqd", probs, value)

    grad_fn = jax.grad(
        lambda q_, k_, v_: jnp.sum(dense_segmented(q_, k_, v_) * do),
        argnums=(0, 1, 2),
    )
    dq_ref, dk_ref, dv_ref = grad_fn(q, k, v)

    np.testing.assert_allclose(np.asarray(dq), np.asarray(dq_ref), rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(np.asarray(dk), np.asarray(dk_ref), rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(np.asarray(dv), np.asarray(dv_ref), rtol=1e-4, atol=1e-4)

  def test_flash_attention_bwd_3d_mqa(self):
    q_heads, q_len, kv_len, head_dim = 4, 32, 32, 16
    block_q, block_kv = 16, 16
    rng = np.random.default_rng(101)

    q = jnp.asarray(rng.normal(size=(q_heads, q_len, head_dim)), dtype=jnp.float32)
    k = jnp.asarray(rng.normal(size=(kv_len, head_dim)), dtype=jnp.float32)
    v = jnp.asarray(rng.normal(size=(kv_len, head_dim)), dtype=jnp.float32)
    do = jnp.asarray(rng.normal(size=(q_heads, q_len, head_dim)), dtype=jnp.float32)

    mask = jnp.ones((q_len, kv_len), dtype=bool)

    output, stats = jax_flash_attention.flash_attention_block_masked(
        q[None, :],
        k[None, None, :],
        v[None, None, :],
        segment_ids=None,
        block_kv=block_kv,
        block_q=block_q,
        mask=mask,
        mask_value=-1e30,
        save_residuals=True,
        logits_dtype=jnp.float32,
        loop_unroll=False,
    )
    output_3d = jnp.squeeze(output, axis=0)
    lse_3d = jnp.squeeze(stats["logsumexp"], axis=0)

    dq, dk, dv = jax_flash_attention.flash_attention_bwd(
        q=q,
        k=k,
        v=v,
        o=output_3d,
        do=do,
        logsumexp=lse_3d,
        mask=mask,
        block_q=block_q,
        block_kv=block_kv,
        dtype=jnp.float32,
    )

    self.assertEqual(dq.shape, q.shape)
    self.assertEqual(dk.shape, k.shape)
    self.assertEqual(dv.shape, v.shape)

    def dense_mqa(query, key, value):
      logits = jnp.einsum("hqd,kd->hqk", query, key)
      probs = jax.nn.softmax(logits, axis=-1)
      return jnp.einsum("hqk,kd->hqd", probs, value)

    grad_fn = jax.grad(
        lambda q_, k_, v_: jnp.sum(dense_mqa(q_, k_, v_) * do),
        argnums=(0, 1, 2),
    )
    dq_ref, dk_ref, dv_ref = grad_fn(q, k, v)

    np.testing.assert_allclose(np.asarray(dq), np.asarray(dq_ref), rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(np.asarray(dk), np.asarray(dk_ref), rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(np.asarray(dv), np.asarray(dv_ref), rtol=1e-4, atol=1e-4)


class SplashLocalMaskTest(unittest.TestCase):
  """Tests for Splash local masks."""

  def test_local_window_matches_dense_mask(self):
    seq_len = 8
    window_size = 3
    mask = splash_attention_mask.CausalMask((seq_len, seq_len)) & splash_attention_mask.LocalMask(
        (seq_len, seq_len),
        window_size=(window_size - 1, window_size),
        offset=0,
    )
    q_sequence = np.arange(seq_len)[:, None]
    kv_sequence = np.arange(seq_len)[None, :]
    expected_mask = (kv_sequence <= q_sequence) & (kv_sequence > q_sequence - window_size)

    np.testing.assert_array_equal(mask[:, :], expected_mask)


class SplashHostMaskInfoTest(unittest.TestCase):
  """MaxText's Splash kernel built with host_mask_info, as deepseek_batchsplit.init_splash_kernel builds it.

  Building a kernel runs no Pallas call, so these run on CPU.
  """

  SEQ_LEN = 512
  NUM_HEADS = 2

  def _static_masks(self):
    """deepseek_batchsplit's per-head causal masks, and a NumPy mask (which make_splash_mha wraps in NumpyMasks)."""
    causal = splash_attention_mask.CausalMask((self.SEQ_LEN, self.SEQ_LEN))
    return {
        "causal": splash_attention_mask.MultiHeadMask((causal,) * self.NUM_HEADS),
        "numpy": np.tril(np.ones((self.NUM_HEADS, self.SEQ_LEN, self.SEQ_LEN), dtype=np.bool_)),
    }

  def _block_sizes(self, fused_bwd):
    """128-blocks with the backward's: a fused backward builds no dq mask information."""
    blocks = {"block_q": 128, "block_kv": 128, "block_q_dkv": 128, "block_kv_dkv": 128}
    if not fused_bwd:
      blocks.update(block_q_dq=128, block_kv_dq=128)
    return maxtext_splash_attention_kernel.BlockSizes(**blocks, use_fused_bwd_kernel=fused_bwd)

  def _make(self, mask, block_sizes, **kwargs):
    return maxtext_splash_attention_kernel.make_splash_mha(
        mask=mask, block_sizes=block_sizes, head_shards=1, q_seq_shards=1, save_residuals=True, **kwargs
    )

  def _leaves_built_while_tracing(self, mask, block_sizes):
    """The leaves of a kernel built with host_mask_info inside a function JAX traces."""
    leaves = []

    def build():
      leaves.extend(jax.tree.leaves(self._make(mask, block_sizes, host_mask_info=True)))
      return jnp.zeros(())

    jax.make_jaxpr(build)()
    return leaves

  def test_static_mask_info_stays_in_numpy(self):
    """Every leaf (the forward's, dq's and dkv's mask information) is a NumPy array equal to the default build's, of
    its dtype and in the same tree; built while JAX traces, it holds no tracer, as building it runs no JAX operation."""
    for fused_bwd in (False, True):
      block_sizes = self._block_sizes(fused_bwd)
      for name, mask in self._static_masks().items():
        with self.subTest(mask=name, fused_bwd=fused_bwd):
          host_leaves, host_tree = jax.tree.flatten(self._make(mask, block_sizes, host_mask_info=True))
          default_leaves, default_tree = jax.tree.flatten(self._make(mask, block_sizes))
          self.assertEqual(host_tree, default_tree)
          self.assertTrue(host_leaves)
          for host_leaf, default_leaf in zip(host_leaves, default_leaves):
            self.assertIs(type(host_leaf), np.ndarray)
            self.assertIsInstance(default_leaf, jax.Array)
            self.assertEqual(host_leaf.dtype, default_leaf.dtype)
            np.testing.assert_array_equal(host_leaf, default_leaf)
          traced = self._leaves_built_while_tracing(mask, block_sizes)
          self.assertEqual({type(leaf) for leaf in traced}, {np.ndarray})

  def test_refuses_a_jax_array_mask(self):
    """A jax.Array mask's block information can only be computed by JAX, as the default build does: refused."""
    mask = jnp.asarray(self._static_masks()["numpy"])
    block_sizes = self._block_sizes(fused_bwd=False)
    self.assertTrue(jax.tree.leaves(self._make(mask, block_sizes)))
    with self.assertRaisesRegex(ValueError, "host_mask_info needs a static mask"):
      self._make(mask, block_sizes, host_mask_info=True)


class BidirectionalBlockMaskTest(unittest.TestCase):
  """Test for make_bidirectional_block_mask."""

  def test_one_block_mask(self):
    bidirectional_mask = np.asarray([[0, 1, 1, 1, 0, 0]])
    # pylint: disable=protected-access
    block_mask = _make_bidirectional_block_mask(bidirectional_mask)
    expected_mask = np.asarray(
        [
            [
                [False, False, False, False, False, False],
                [False, True, True, True, False, False],
                [False, True, True, True, False, False],
                [False, True, True, True, False, False],
                [False, False, False, False, False, False],
                [False, False, False, False, False, False],
            ]
        ]
    )
    np.testing.assert_array_equal(block_mask, expected_mask)

  def test_two_blocks_mask(self):
    bidirectional_mask = np.asarray([[0, 1, 1, 0, 1, 1]])
    # pylint: disable=protected-access
    block_mask = _make_bidirectional_block_mask(bidirectional_mask)
    expected_mask = np.asarray(
        [
            [
                [False, False, False, False, False, False],
                [False, True, True, False, False, False],
                [False, True, True, False, False, False],
                [False, False, False, False, False, False],
                [False, False, False, False, True, True],
                [False, False, False, False, True, True],
            ]
        ]
    )
    np.testing.assert_array_equal(block_mask, expected_mask)

  def test_batch_block_masks(self):
    bidirectional_mask = np.asarray([[0, 1, 1, 1, 0, 0], [0, 1, 1, 0, 1, 1]])
    # pylint: disable=protected-access
    block_mask = _make_bidirectional_block_mask(bidirectional_mask)
    expected_mask = np.asarray(
        [
            [
                [False, False, False, False, False, False],
                [False, True, True, True, False, False],
                [False, True, True, True, False, False],
                [False, True, True, True, False, False],
                [False, False, False, False, False, False],
                [False, False, False, False, False, False],
            ],
            [
                [False, False, False, False, False, False],
                [False, True, True, False, False, False],
                [False, True, True, False, False, False],
                [False, False, False, False, False, False],
                [False, False, False, False, True, True],
                [False, False, False, False, True, True],
            ],
        ]
    )
    np.testing.assert_array_equal(block_mask, expected_mask)

  def test_empty_block_mask(self):
    bidirectional_mask = np.asarray([[0, 0, 0, 0, 0, 0]])
    # pylint: disable=protected-access
    block_mask = _make_bidirectional_block_mask(bidirectional_mask)
    expected_mask = np.zeros(
        (bidirectional_mask.shape[0], bidirectional_mask.shape[1], bidirectional_mask.shape[1]), dtype=bool
    )
    np.testing.assert_array_equal(block_mask, expected_mask)

  def test_full_block_mask(self):
    bidirectional_mask = np.asarray([[1, 1, 1, 1, 1, 1]])
    # pylint: disable=protected-access
    block_mask = _make_bidirectional_block_mask(bidirectional_mask)
    expected_mask = np.ones(
        (bidirectional_mask.shape[0], bidirectional_mask.shape[1], bidirectional_mask.shape[1]), dtype=bool
    )
    np.testing.assert_array_equal(block_mask, expected_mask)

  def test_combine_with_causal_mask(self):
    seq_len = 6
    row_ids = np.arange(seq_len, dtype=np.int32)[:, None]
    col_ids = np.arange(seq_len, dtype=np.int32)[None, :]
    causal_mask = (col_ids <= row_ids)[None, None, None, :, :]
    bidirectional_mask = np.asarray([[0, 1, 1, 1, 0, 0], [0, 1, 1, 0, 1, 1]])
    # pylint: disable=protected-access
    image_mask = _make_bidirectional_block_mask(bidirectional_mask)
    combined_mask = causal_mask | image_mask[:, None, None, ...]
    expected_mask = np.asarray(
        [
            [
                [
                    [
                        [True, False, False, False, False, False],
                        [True, True, True, True, False, False],
                        [True, True, True, True, False, False],
                        [True, True, True, True, False, False],
                        [True, True, True, True, True, False],
                        [True, True, True, True, True, True],
                    ]
                ]
            ],
            [
                [
                    [
                        [True, False, False, False, False, False],
                        [True, True, True, False, False, False],
                        [True, True, True, False, False, False],
                        [True, True, True, True, False, False],
                        [True, True, True, True, True, True],
                        [True, True, True, True, True, True],
                    ]
                ]
            ],
        ]
    )
    np.testing.assert_array_equal(combined_mask, expected_mask)


class ChunkedCausalMaskTest(unittest.TestCase):
  """Test for the ChunkedCausalMask."""

  def test_basic_chunking(self):
    """Tests the mask with a simple chunk size."""
    seq_len = 8
    chunk_size = 4
    mask = ChunkedCausalMask(shape=(seq_len, seq_len), chunk_size=chunk_size)

    # Manually compute the expected mask
    # Causal within chunks (0-3, 4-7)
    expected_mask = np.zeros((seq_len, seq_len), dtype=np.bool_)
    for r in range(seq_len):
      for c in range(seq_len):
        q_chunk = r // chunk_size
        kv_chunk = c // chunk_size
        if q_chunk == kv_chunk and r >= c:
          expected_mask[r, c] = True

    # Get the actual mask by slicing
    actual_mask = mask[:, :]

    np.testing.assert_array_equal(actual_mask, expected_mask)
    # Make sure _generate_chunk_attention_mask also produces the same mask
    # pylint: disable=protected-access
    actual_mask = _generate_chunk_attention_mask(mask_shape=mask.shape, chunk_size=chunk_size)
    np.testing.assert_array_equal(actual_mask, expected_mask)

  def test_full_length_chunk(self):
    """Tests when chunk size equals sequence length (should be causal)."""
    seq_len = 6
    chunk_size = 6  # Same as seq_len
    mask = ChunkedCausalMask(shape=(seq_len, seq_len), chunk_size=chunk_size)

    # Expected mask is a standard lower triangular causal mask
    expected_mask = np.tril(np.ones((seq_len, seq_len), dtype=np.bool_))

    actual_mask = mask[:, :]
    np.testing.assert_array_equal(actual_mask, expected_mask)
    # Make sure _generate_chunk_attention_mask also produces the same mask
    # pylint: disable=protected-access
    actual_mask = _generate_chunk_attention_mask(mask_shape=mask.shape, chunk_size=chunk_size)
    np.testing.assert_array_equal(actual_mask, expected_mask)

  def test_single_token_chunk(self):
    """Tests when chunk size is 1 (only attend to self)."""
    seq_len = 5
    chunk_size = 1
    mask = ChunkedCausalMask(shape=(seq_len, seq_len), chunk_size=chunk_size)

    # Expected mask is just the identity matrix
    expected_mask = np.eye(seq_len, dtype=np.bool_)

    actual_mask = mask[:, :]
    np.testing.assert_array_equal(actual_mask, expected_mask)
    # Make sure _generate_chunk_attention_mask also produces the same mask
    # pylint: disable=protected-access
    actual_mask = _generate_chunk_attention_mask(mask_shape=mask.shape, chunk_size=chunk_size)
    np.testing.assert_array_equal(actual_mask, expected_mask)

  def test_non_square_shape(self):
    """Tests with different query and key sequence lengths."""
    q_len = 6
    kv_len = 8
    chunk_size = 3
    mask = ChunkedCausalMask(shape=(q_len, kv_len), chunk_size=chunk_size)

    # Manually compute expected mask
    expected_mask = np.zeros((q_len, kv_len), dtype=np.bool_)
    for r in range(q_len):
      for c in range(kv_len):
        q_chunk = r // chunk_size
        kv_chunk = c // chunk_size
        if q_chunk == kv_chunk and r >= c:
          expected_mask[r, c] = True

    actual_mask = mask[:, :]
    np.testing.assert_array_equal(actual_mask, expected_mask)
    # Make sure _generate_chunk_attention_mask also produces the same mask
    # pylint: disable=protected-access
    actual_mask = _generate_chunk_attention_mask(mask_shape=mask.shape, chunk_size=chunk_size)
    np.testing.assert_array_equal(actual_mask, expected_mask)

  def test_value_error_on_zero_chunk_size(self):
    """Tests that a ValueError is raised for chunk_size <= 0."""
    with self.assertRaises(ValueError):
      ChunkedCausalMask(shape=(4, 4), chunk_size=0)
    with self.assertRaises(ValueError):
      ChunkedCausalMask(shape=(4, 4), chunk_size=-2)
    with self.assertRaises(ValueError):
      # pylint: disable=protected-access
      _generate_chunk_attention_mask(mask_shape=(4, 4), chunk_size=0)


def _create_mock_flash_op(
    *,
    attention_type=AttentionType.BLOCK_DIFFUSION,
    context_parallel_size=1,
    context_parallel_load_balance=False,
    max_target_length=8,
    block_size=4,
    eval_block_size=None,
    eval_qkv_layout="HEAD_DIM_MINOR",
    use_tokamax_splash=False,
):
  """Helper method to construct a mock AttentionOp for flash testing."""
  # `eval_sa_*` mirrors base.yml: the evaluation knobs fall back to the
  # training block sizes/layouts unless a test overrides them.
  eval_block_size = block_size if eval_block_size is None else eval_block_size
  config = types.SimpleNamespace(
      causal_block_size=4,
      context_parallel_strategy="all_gather",
      context_parallel_load_balance=context_parallel_load_balance,
      context_sharding="context",
      sa_block_q=block_size,
      sa_block_kv=block_size,
      sa_block_kv_compute=block_size,
      eval_sa_block_q=eval_block_size,
      eval_sa_block_kv=eval_block_size,
      eval_sa_block_kv_compute=eval_block_size,
      sa_block_q_dkv=block_size,
      sa_block_kv_dkv=block_size,
      sa_block_kv_dkv_compute=block_size,
      sa_block_q_dq=block_size,
      sa_block_kv_dq=block_size,
      sa_use_fused_bwd_kernel=True,
      sa_q_layout="HEAD_DIM_MINOR",
      sa_k_layout="HEAD_DIM_MINOR",
      sa_v_layout="HEAD_DIM_MINOR",
      eval_sa_q_layout=eval_qkv_layout,
      eval_sa_k_layout=eval_qkv_layout,
      eval_sa_v_layout=eval_qkv_layout,
      use_splash_scheduler=False,
      sa_fuse_reciprocal=False,
      sa_use_base2_exp=False,
      sa_qk_diag_skip=False,
      sa_sv_diag_skip=False,
      sa_qk_diag_grid=2,
      use_tokamax_splash=use_tokamax_splash,
      use_jax_splash=False,
      cost_estimate_flops_fwd=-1,
      cost_estimate_flops_bwd=-1,
      dq_reduction_steps=-1,
      sa_dq_accum_float32=False,
      use_max_logit_estimate=-1,
      shard_mode="none",
      debug_sharding=False,
  )
  device = types.SimpleNamespace(platform="cpu")
  mesh = types.SimpleNamespace(
      devices=np.asarray([device] * context_parallel_size, dtype=object),
      shape={"context": context_parallel_size},
  )
  return AttentionOp(
      config=config,
      num_query_heads=1,
      num_kv_heads=1,
      max_target_length=max_target_length,
      mesh=mesh,
      attention_kernel="flash",
      attention_type=attention_type,
  )


def _stub_mesh_axes(q_axis="context"):
  """Stands in for `AttentionOp._logical_to_mesh_axes` with no ambient rules bound.

  The query sequence resolves to *q_axis* so `_context_parallel_size` reads the
  intended cp_size off the stub mesh; every other logical name is replicated.
  Point *q_axis* at an axis other than `context_sharding` to emulate the eval
  rules sharding the query somewhere the input pipeline never reordered for.
  """

  def resolve(logical_name):
    return PartitionSpec(q_axis) if logical_name == (Q_LENGTH,) else None

  return resolve


@jax.tree_util.register_pytree_node_class
class _FakeSplashKernel:
  """Minimal pytree stub that records Tokamax Splash kernel inputs."""

  def __init__(self, return_q: bool = False):
    self.calls = []
    self._return_q = return_q

  def __call__(self, q, k, v, d, sinks=None, **kwargs):
    del d, sinks
    self.calls.append(
        (
            q.dtype,
            k.dtype,
            v.dtype,
            {name: None if val is None else (val.dtype, val.shape) for name, val in kwargs.items()},
        )
    )
    return q.astype(jnp.bfloat16) if self._return_q else jnp.zeros_like(q, dtype=jnp.bfloat16)

  def tree_flatten(self):
    return (), self

  @classmethod
  def tree_unflatten(cls, aux_data, children):
    del children
    return aux_data


class BlockCausalMaskTest(unittest.TestCase):
  """Tests the shared dense and Splash block-causal masks."""

  def _make_op(self, sequence_length, *, attention_type=AttentionType.BLOCK_DIFFUSION):
    """Builds a minimal dot-product attention operator."""
    config = types.SimpleNamespace(
        causal_block_size=4,
        context_parallel_load_balance=False,
        context_sharding="context",
        shard_mode="auto",
        debug_sharding=False,
        eval_interval=-1,
    )
    mesh = Mesh(jax.devices()[:1], ["context"])
    kwargs = {}
    if attention_type is not None:
      kwargs["attention_type"] = attention_type
    return AttentionOp(
        config=config,
        num_query_heads=1,
        num_kv_heads=1,
        max_target_length=sequence_length,
        mesh=mesh,
        attention_kernel="dot_product",
        **kwargs,
    )

  def _make_flash_op(
      self,
      *,
      attention_type=AttentionType.BLOCK_DIFFUSION,
      context_parallel_size=1,
      context_parallel_load_balance=False,
      mesh_shape=None,
      eval_block_size=4,
      eval_qkv_layout="HEAD_DIM_MINOR",
      use_tokamax_splash=False,
      sa_qk_diag_skip=False,
      sa_sv_diag_skip=False,
      sa_qk_diag_grid=2,
      **config_overrides,
  ):
    """Builds a minimal flash-attention operator for dispatch tests."""
    config = types.SimpleNamespace(
        causal_block_size=4,
        context_parallel_strategy="all_gather",
        context_parallel_load_balance=context_parallel_load_balance,
        context_sharding="context",
        ulysses_context_sharding="ulysses",
        sa_block_q=4,
        sa_block_kv=4,
        sa_block_kv_compute=4,
        # `eval_sa_*` mirrors base.yml: it defaults to the training values and
        # only differs when a test asks for evaluation-specific blocks.
        eval_sa_block_q=eval_block_size,
        eval_sa_block_kv=eval_block_size,
        eval_sa_block_kv_compute=eval_block_size,
        sa_block_q_dkv=4,
        sa_block_kv_dkv=4,
        sa_block_kv_dkv_compute=4,
        sa_block_q_dq=4,
        sa_block_kv_dq=4,
        sa_use_fused_bwd_kernel=True,
        sa_q_layout="HEAD_DIM_MINOR",
        sa_k_layout="HEAD_DIM_MINOR",
        sa_v_layout="HEAD_DIM_MINOR",
        eval_sa_q_layout=eval_qkv_layout,
        eval_sa_k_layout=eval_qkv_layout,
        eval_sa_v_layout=eval_qkv_layout,
        use_splash_scheduler=False,
        sa_fuse_reciprocal=False,
        sa_use_base2_exp=False,
        sa_qk_diag_skip=sa_qk_diag_skip,
        sa_sv_diag_skip=sa_sv_diag_skip,
        sa_qk_diag_grid=sa_qk_diag_grid,
        use_tokamax_splash=use_tokamax_splash,
        use_jax_splash=False,
        cost_estimate_flops_fwd=-1,
        cost_estimate_flops_bwd=-1,
        dq_reduction_steps=-1,
        sa_dq_accum_float32=False,
        local_sliding_window_size=4,
    )
    for override_key, override_val in config_overrides.items():
      setattr(config, override_key, override_val)
    device = types.SimpleNamespace(platform="cpu")
    mesh = types.SimpleNamespace(
        devices=np.asarray([device], dtype=object),
        shape={"context": context_parallel_size} if mesh_shape is None else mesh_shape,
    )
    return AttentionOp(
        config=config,
        num_query_heads=1,
        num_kv_heads=1,
        max_target_length=8,
        mesh=mesh,
        attention_kernel="flash",
        attention_type=attention_type,
    )

  def test_dense_and_splash_masks_match(self):
    sequence_length = 10
    block_size = 4
    query_positions = np.arange(sequence_length)[:, None]
    key_positions = np.arange(sequence_length)[None, :]
    expected = query_positions // block_size >= key_positions // block_size

    splash_mask = BlockCausalMask((sequence_length, sequence_length), block_size)
    dense_mask = _generate_block_causal_attention_mask((sequence_length, sequence_length), block_size)

    np.testing.assert_array_equal(splash_mask[:, :], expected)
    np.testing.assert_array_equal(dense_mask, expected)
    self.assertTrue(expected[1, 3])
    self.assertFalse(expected[3, 4])
    self.assertTrue(expected[4, 3])
    self.assertTrue(expected[8, 9])

  def test_splash_mask_equality_and_hash(self):
    mask = BlockCausalMask((8, 8), 4)
    equivalent_mask = BlockCausalMask((8, 8), 4)

    self.assertEqual(mask, equivalent_mask)
    self.assertEqual(hash(mask), hash(equivalent_mask))
    self.assertNotEqual(mask, object())

  def test_rectangular_dense_mask_respects_query_offset(self):
    dense_mask = _generate_block_causal_attention_mask(
        mask_shape=(3, 8),
        causal_block_size=4,
        q_offset=2,
    )
    query_positions = np.arange(2, 5)[:, None]
    key_positions = np.arange(8)[None, :]
    expected = query_positions // 4 >= key_positions // 4

    np.testing.assert_array_equal(dense_mask, expected)

  def test_dot_product_mask_respects_segment_boundaries(self):
    sequence_length = 12
    query = jnp.zeros((1, sequence_length, 1, 8))
    key = jnp.zeros((1, sequence_length, 1, 8))
    segment_ids = jnp.asarray([[1] * 8 + [2] * 4], dtype=jnp.int32)

    mask = self._make_op(sequence_length).generate_attention_mask(
        query,
        key,
        segment_ids,
        MODEL_MODE_TRAIN,
    )

    positions = np.arange(sequence_length)
    expected = (positions[:, None] // 4 >= positions[None, :] // 4) & (
        np.asarray(segment_ids[0])[:, None] == np.asarray(segment_ids[0])[None, :]
    )
    np.testing.assert_array_equal(np.asarray(mask == 0.0)[0, 0, 0], expected)

  def test_dot_product_mask_uses_original_load_balanced_positions(self):
    sequence_length = 8
    positions = jnp.asarray([[0, 1, 6, 7, 2, 3, 4, 5]], dtype=jnp.int32)
    query = jnp.zeros((1, sequence_length, 1, 8))
    key = jnp.zeros((1, sequence_length, 1, 8))
    segment_ids = jnp.ones((1, sequence_length), dtype=jnp.int32)
    config = types.SimpleNamespace(
        causal_block_size=4,
        context_parallel_load_balance=True,
        context_sharding="context",
        ulysses_context_sharding="context_usp_ulysses",
        logical_axis_rules=[["activation_q_length", ["context"]]],
        shard_mode="auto",
        debug_sharding=False,
        eval_interval=-1,
    )
    devices = jax.devices()
    if len(devices) < 2:
      self.skipTest("Need at least 2 devices to test chunk mask")
    mesh = Mesh(devices[:2], ["context"])
    with nn_partitioning.axis_rules(config.logical_axis_rules):
      op = AttentionOp(
          config=config,
          num_query_heads=1,
          num_kv_heads=1,
          max_target_length=sequence_length,
          mesh=mesh,
          attention_kernel="dot_product",
          attention_type=AttentionType.BLOCK_DIFFUSION,
      )

      mask = op.generate_attention_mask(
          query,
          key,
          segment_ids,
          MODEL_MODE_TRAIN,
          segment_positions=positions,
      )

    expected = np.asarray(positions[0])[:, None] // 4 >= np.asarray(positions[0])[None, :] // 4
    np.testing.assert_array_equal(np.asarray(mask == 0.0)[0, 0, 0], expected)

  def test_autoregressive_mask_is_unchanged(self):
    key_length = 8
    query = jnp.zeros((1, 1, 1, 8))
    key = jnp.zeros((1, key_length, 1, 8))
    segment_ids = jnp.asarray([[1, 1, 0, 1, 0, 0, 1, 0]], dtype=jnp.int32)

    default_mask = self._make_op(key_length, attention_type=None).generate_attention_mask(
        query,
        key,
        segment_ids,
        MODEL_MODE_AUTOREGRESSIVE,
    )
    block_diffusion_mask = self._make_op(key_length).generate_attention_mask(
        query,
        key,
        segment_ids,
        MODEL_MODE_AUTOREGRESSIVE,
    )

    np.testing.assert_array_equal(block_diffusion_mask, default_mask)
    np.testing.assert_array_equal(
        np.asarray(default_mask == 0.0)[0, 0, 0, 0],
        np.asarray(segment_ids[0] == DECODING_ACTIVE_SEQUENCE_INDICATOR),
    )

  def test_invalid_block_size_raises(self):
    with self.assertRaises(ValueError):
      BlockCausalMask((4, 4), 0)
    with self.assertRaises(ValueError):
      _generate_block_causal_attention_mask((4, 4), -1)

  def test_attention_op_rejects_invalid_block_diffusion_configuration(self):
    kwargs = {
        "num_query_heads": 1,
        "num_kv_heads": 1,
        "max_target_length": 8,
        "mesh": types.SimpleNamespace(shape={}),
        "attention_type": AttentionType.BLOCK_DIFFUSION,
    }

    with self.assertRaisesRegex(ValueError, "causal_block_size must be positive"):
      AttentionOp(
          config=types.SimpleNamespace(causal_block_size=0),
          attention_kernel="dot_product",
          **kwargs,
      )
    with self.assertRaisesRegex(ValueError, "supported only by dot_product attention"):
      AttentionOp(
          config=types.SimpleNamespace(causal_block_size=4),
          attention_kernel="paged",
          **kwargs,
      )

  def test_flash_attention_dispatch_on_non_tpu(self):
    query = jnp.zeros((1, 8, 1, 8))
    block_op = self._make_flash_op()

    with self.assertRaisesRegex(ValueError, "supported only by TPU Splash"):
      block_op.apply_attention(
          query,
          query,
          query,
          decoder_segment_ids=None,
          segment_positions=None,
          lengths=None,
          model_mode=MODEL_MODE_TRAIN,
      )

    global_op = self._make_flash_op(attention_type=AttentionType.GLOBAL)
    expected = (query, None, None)
    with mock.patch.object(global_op, "apply_attention_dot", return_value=expected) as apply_dot:
      actual = global_op.apply_attention(
          query[:, :1],
          query,
          query,
          decoder_segment_ids=None,
          segment_positions=None,
          lengths=None,
          model_mode=MODEL_MODE_AUTOREGRESSIVE,
      )

    self.assertIs(actual, expected)
    apply_dot.assert_called_once()

  def test_tpu_splash_selects_block_causal_masks(self):
    query = jnp.zeros((1, 8, 1, 8))
    cases = (
        (AttentionType.BLOCK_DIFFUSION, 1, False, BlockCausalMask),
        (AttentionType.BLOCK_DIFFUSION, 2, True, attention_op.LoadBalancedBlockCausalMask),
        (AttentionType.GLOBAL, 2, True, attention_op.LoadBalancedCausalMask),
    )

    for attention_type, cp_size, load_balanced, expected_mask_type in cases:
      with self.subTest(attention_type=attention_type, cp_size=cp_size):
        op = self._make_flash_op(
            attention_type=attention_type,
            context_parallel_size=cp_size,
            context_parallel_load_balance=load_balanced,
        )
        selected_mask = self._capture_splash_mask(op, query)
        self.assertIsInstance(selected_mask, expected_mask_type)

  def test_tpu_splash_uses_eval_block_sizes_on_eval_batch(self):
    # `AttentionOp` snapshots the block sizes/layouts at construction, so the
    # eval overrides have to be part of the config before the op is built.
    op = self._make_flash_op(
        attention_type=AttentionType.GLOBAL,
        eval_block_size=8,
        eval_qkv_layout="SEQ_MINOR",
    )
    op.config.logical_axis_rules_for_eval = (("activation_batch", "data"),)

    def capture_block_sizes():
      with (
          mock.patch.object(AttentionOp, "_logical_to_mesh_axes", side_effect=_stub_mesh_axes("context")),
          mock.patch.object(
              attention_op.splash_attention_kernel, "BlockSizes", side_effect=RuntimeError("blocks captured")
          ) as make_block_sizes,
          self.assertRaisesRegex(RuntimeError, "blocks captured"),
      ):
        query = jnp.zeros((2, 16, 1, 8))
        op.tpu_flash_attention(query, query, query, decoder_segment_ids=None)
      return make_block_sizes.call_args.kwargs

    qkv_layout = attention_op.splash_attention_kernel.QKVLayout
    train_kw = capture_block_sizes()
    self.assertEqual((train_kw["block_q"], train_kw["q_layout"]), (4, qkv_layout["HEAD_DIM_MINOR"]))
    with nn_partitioning.axis_rules(op.config.logical_axis_rules_for_eval):
      eval_kw = capture_block_sizes()
    self.assertEqual((eval_kw["block_q"], eval_kw["q_layout"]), (8, qkv_layout["SEQ_MINOR"]))

  def test_tpu_tokamax_splash_wires_diag_skip_flags(self):
    def capture_splash_config(op, query, key):
      with (
          mock.patch.object(AttentionOp, "_logical_to_mesh_axes", side_effect=_stub_mesh_axes("context")),
          mock.patch.object(
              attention_op.tokamax_splash_kernel, "SplashConfig", side_effect=RuntimeError("splash config captured")
          ) as make_splash_config,
          self.assertRaisesRegex(RuntimeError, "splash config captured"),
      ):
        op.tpu_flash_attention(query, key, key, decoder_segment_ids=None)
      return make_splash_config.call_args.kwargs

    query = jnp.zeros((2, 16, 1, 8))
    decode_query = jnp.zeros((2, 4, 1, 8))
    # (attention_type, query, cp_size, load_balanced, expect_diag_skip)
    cases = (
        (AttentionType.GLOBAL, query, 1, False, True),
        (AttentionType.MLA, query, 1, False, True),
        # Tokamax rejects diagonal skipping for any mask other than a pure CausalMask.
        (AttentionType.COMPRESSED, query, 1, False, False),
        (AttentionType.BLOCK_DIFFUSION, query, 1, False, False),
        (AttentionType.GLOBAL, query, 2, True, False),
        (AttentionType.GLOBAL, decode_query, 1, False, False),
    )
    for attention_type, q, cp_size, load_balanced, expect_diag_skip in cases:
      with self.subTest(attention_type=attention_type, q_len=q.shape[1], cp_size=cp_size):
        op = self._make_flash_op(
            attention_type=attention_type,
            context_parallel_size=cp_size,
            context_parallel_load_balance=load_balanced,
            use_tokamax_splash=True,
            sa_qk_diag_skip=True,
            sa_sv_diag_skip=True,
            sa_qk_diag_grid=4,
        )
        kw = capture_splash_config(op, q, query)
        if expect_diag_skip:
          self.assertEqual((kw["qk_diag_skip"], kw["sv_diag_skip"], kw["qk_diag_grid"]), (True, True, 4))
        else:
          self.assertNotIn("qk_diag_skip", kw)
          self.assertNotIn("sv_diag_skip", kw)

  @unittest.skipUnless(
      hasattr(attention_op.tokamax_splash_kernel, "SplashQuantConfig"),
      "Requires Tokamax with SplashQuantConfig",
  )
  def test_tpu_tokamax_splash_wires_quant_mode_flags(self):
    query = jnp.ones((1, 16, 2, 8), dtype=jnp.bfloat16)
    key = jnp.ones((1, 16, 2, 8), dtype=jnp.bfloat16)
    op = self._make_flash_op(
        attention_type=AttentionType.GLOBAL,
        use_tokamax_splash=True,
        sa_use_base2_exp=True,
        use_max_logit_estimate=False,
        shard_mode="auto",
        debug_sharding=False,
        sa_quant_mode="cast",
        sa_fwd_pv_quant_mode="per_tensor",
        sa_bwd_dq_quant_mode="per_axis",
    )
    op.mesh = Mesh(np.array(jax.devices()[:1]).reshape((1, 1, 1, 1)), ("data", "tensor", "context", "kv"))
    fake_kernel = _FakeSplashKernel()

    stub_qkv_spec = PartitionSpec("data", "tensor", "context", "kv")
    with (
        mock.patch.object(
            AttentionOp,
            "_logical_to_mesh_axes",
            side_effect=lambda names: stub_qkv_spec if len(names) == 4 else PartitionSpec(*((None,) * len(names))),
        ),
        mock.patch.object(
            attention_op.tokamax_splash_kernel,
            "make_splash_mha",
            return_value=fake_kernel,
        ) as make_splash_mha,
        mock.patch.object(jax, "shard_map", wraps=jax.shard_map) as shard_map_mock,
    ):
      out, _ = op.tpu_flash_attention(query, key, key, decoder_segment_ids=None)

    self.assertEqual(out.shape, query.shape)
    reduced_qkv_spec = PartitionSpec(None, "tensor", "context", "kv")
    reduced_tensor_spec = PartitionSpec(None, "tensor", None, None)
    reduced_axis_spec = PartitionSpec(None, "tensor", None, "kv")
    self.assertEqual(
        shard_map_mock.call_args.kwargs["in_specs"][-9:],
        (
            None,
            None,
            reduced_tensor_spec,
            reduced_qkv_spec,
            None,
            reduced_qkv_spec,
            reduced_axis_spec,
            reduced_qkv_spec,
            None,
        ),
    )
    sa_config = make_splash_mha.call_args.kwargs["config"]
    qs_enum = attention_op.tokamax_splash_kernel.QuantizationStrategy
    self.assertTrue(sa_config.q_prescaled_log2e)
    self.assertEqual(sa_config.quant_config.p_fwd, qs_enum.PER_TENSOR)
    self.assertEqual(sa_config.quant_config.p_bwd, qs_enum.CAST)
    self.assertEqual(sa_config.quant_config.do_dp, qs_enum.CAST)
    self.assertEqual(sa_config.quant_config.do_dv, qs_enum.CAST)
    self.assertEqual(sa_config.quant_config.ds_dq, qs_enum.PER_AXIS)
    self.assertEqual(sa_config.quant_config.ds_dk, qs_enum.CAST)
    self.assertEqual(len(fake_kernel.calls), 1)
    q_dtype, k_dtype, v_dtype, kw_info = fake_kernel.calls[0]
    self.assertEqual(q_dtype, jnp.float8_e4m3fn)
    self.assertEqual(k_dtype, jnp.float8_e4m3fn)
    self.assertEqual(v_dtype, jnp.float8_e4m3fn)
    self.assertIsNone(kw_info["q_scales"])
    self.assertIsNone(kw_info["k_scales"])
    self.assertEqual(kw_info["v_scales"], (jnp.bfloat16, (2, 1, 1)))
    self.assertEqual(kw_info["q_dk"], (jnp.float8_e4m3fn, (2, 16, 8)))
    self.assertEqual(kw_info["k_dq"], (jnp.float8_e4m3fn, (2, 16, 8)))
    self.assertEqual(kw_info["k_dq_scales"], (jnp.bfloat16, (2, 1, 8)))
    self.assertEqual(kw_info["v_dp"], (jnp.float8_e4m3fn, (2, 16, 8)))

  @unittest.skipUnless(
      hasattr(attention_op.tokamax_splash_kernel, "SplashQuantConfig"),
      "Requires Tokamax with SplashQuantConfig",
  )
  def test_tpu_tokamax_splash_quantized_fwd_unquantized_bwd(self):
    query = jnp.ones((2, 16, 2, 8), dtype=jnp.bfloat16)
    key = jnp.ones((2, 16, 2, 8), dtype=jnp.bfloat16)
    op = self._make_flash_op(
        attention_type=AttentionType.GLOBAL,
        use_tokamax_splash=True,
        sa_use_base2_exp=True,
        use_max_logit_estimate=False,
        shard_mode="auto",
        debug_sharding=False,
        sa_quant_mode="unquantized",
        sa_fwd_qk_quant_mode="per_axis",
        sa_fwd_pv_quant_mode="per_axis",
    )
    op.mesh = Mesh(jax.devices()[:1], ["context"])
    fake_kernel = _FakeSplashKernel()

    with (
        mock.patch.object(
            AttentionOp, "_logical_to_mesh_axes", side_effect=lambda names: PartitionSpec(*((None,) * len(names)))
        ),
        mock.patch.object(attention_op.tokamax_splash_kernel, "make_splash_mha", return_value=fake_kernel),
    ):
      op.tpu_flash_attention(query, key, key, decoder_segment_ids=None, model_mode=MODEL_MODE_TRAIN)

    self.assertEqual(len(fake_kernel.calls), 1)
    q_dtype, k_dtype, v_dtype, kw_info = fake_kernel.calls[0]
    self.assertEqual((q_dtype, k_dtype, v_dtype), (jnp.float8_e4m3fn, jnp.float8_e4m3fn, jnp.float8_e4m3fn))
    self.assertEqual(kw_info["q_scales"], (jnp.bfloat16, (2, 16, 1)))
    self.assertEqual(kw_info["k_scales"], (jnp.bfloat16, (2, 16, 1)))
    self.assertEqual(kw_info["v_scales"], (jnp.bfloat16, (2, 1, 8)))
    self.assertEqual(kw_info["q_dk"], (jnp.bfloat16, (2, 16, 8)))
    self.assertEqual(kw_info["k_dq"], (jnp.bfloat16, (2, 16, 8)))
    self.assertEqual(kw_info["v_dp"], (jnp.bfloat16, (2, 16, 8)))
    self.assertIsNone(kw_info["q_dk_scales"])
    self.assertIsNone(kw_info["k_dq_scales"])
    self.assertIsNone(kw_info["v_dp_scales"])

  @unittest.skipUnless(
      hasattr(attention_op.tokamax_splash_kernel, "SplashQuantConfig"),
      "Requires Tokamax with SplashQuantConfig",
  )
  def test_tpu_tokamax_splash_prescales_log2e_after_q_dk(self):
    query = jnp.ones((2, 16, 2, 8), dtype=jnp.bfloat16) * 2.0
    key = jnp.ones((2, 16, 2, 8), dtype=jnp.bfloat16)
    op = self._make_flash_op(
        attention_type=AttentionType.GLOBAL,
        use_tokamax_splash=True,
        sa_use_base2_exp=True,
        sa_q_prescaled_log2e=True,
        use_max_logit_estimate=False,
        shard_mode="auto",
        debug_sharding=False,
        sa_quant_mode="unquantized",
        sa_bwd_dk_quant_mode="per_axis",
    )
    op.mesh = Mesh(jax.devices()[:1], ["context"])
    fake_kernel = _FakeSplashKernel(return_q=True)
    orig_apply_quant = attention_op.tokamax_splash_kernel.base.apply_quantization
    quant_inputs = []

    def _wrapped_apply_quant(x, *args, **kwargs):
      quant_inputs.append(np.asarray(x, np.float32))
      return orig_apply_quant(x, *args, **kwargs)

    with (
        mock.patch.object(
            AttentionOp, "_logical_to_mesh_axes", side_effect=lambda names: PartitionSpec(*((None,) * len(names)))
        ),
        mock.patch.object(attention_op.tokamax_splash_kernel, "make_splash_mha", return_value=fake_kernel),
        mock.patch.object(
            attention_op.tokamax_splash_kernel.base, "apply_quantization", side_effect=_wrapped_apply_quant
        ),
    ):
      out_train, _ = op.tpu_flash_attention(query, key, key, decoder_segment_ids=None, model_mode=MODEL_MODE_TRAIN)
      out_prefill, _ = op.tpu_flash_attention(query, key, key, decoder_segment_ids=None, model_mode=MODEL_MODE_PREFILL)

    expected_scaled_q = (query.astype(jnp.float32) * np.log2(np.e)).astype(jnp.bfloat16)
    np.testing.assert_allclose(np.asarray(out_train, np.float32), np.asarray(expected_scaled_q, np.float32), rtol=1e-2)
    np.testing.assert_allclose(np.asarray(out_prefill, np.float32), np.asarray(expected_scaled_q, np.float32), rtol=1e-2)
    self.assertEqual(len(quant_inputs), 1)
    np.testing.assert_allclose(quant_inputs[0], np.asarray(jnp.transpose(query, (0, 2, 1, 3)), np.float32), rtol=1e-3)
    self.assertEqual(len(fake_kernel.calls), 2)
    self.assertEqual(fake_kernel.calls[0][3]["q_dk"], (jnp.float8_e4m3fn, (2, 16, 8)))
    self.assertEqual(fake_kernel.calls[0][3]["q_dk_scales"], (jnp.bfloat16, (2, 1, 8)))
    self.assertNotIn("q_dk", fake_kernel.calls[1][3])

  def test_tpu_halo_flash_attention_prescales_log2e(self):
    query = jnp.ones((1, 256, 2, 8), dtype=jnp.bfloat16) * 2.0
    key = jnp.ones((1, 256, 2, 8), dtype=jnp.bfloat16)
    expected_scaled_q = (query.astype(jnp.float32) * np.log2(np.e)).astype(jnp.bfloat16)
    block_names = ("q", "kv", "kv_compute", "q_dkv", "kv_dkv", "kv_dkv_compute", "q_dq", "kv_dq")
    for local_use_base2_exp in (True, False):
      with self.subTest(local_use_base2_exp=local_use_base2_exp):
        cfg = pyconfig.initialize(
            [sys.argv[0], get_test_config_path()],
            run_name="test_halo_log2e",
            enable_checkpointing=False,
            skip_jax_distributed_system=True,
            per_device_batch_size=1.0,
            attention="flash",
            use_tokamax_splash=True,
            sa_use_base2_exp=True,
            sa_q_prescaled_log2e=True,
            local_sa_use_base2_exp=local_use_base2_exp,
            local_context_parallel_strategy="halo",
            context_parallel_load_balance=False,
            sliding_window_size=128,
            max_target_length=256,
            **{f"sa_block_{name}": 128 for name in block_names},
        )
        op = AttentionOp(
            config=cfg,
            mesh=Mesh(jax.devices()[:1], [cfg.context_sharding]),
            attention_kernel="flash",
            max_target_length=256,
            num_query_heads=2,
            num_kv_heads=2,
            attention_type=AttentionType.LOCAL_SLIDING,
            sliding_window_size=128,
        )
        fake_kernel = _FakeSplashKernel(return_q=True)
        with (
            mock.patch.object(
                AttentionOp, "_logical_to_mesh_axes", side_effect=lambda names: PartitionSpec(*((None,) * len(names)))
            ),
            mock.patch.object(
                attention_op.tokamax_splash_kernel, "make_splash_mha", return_value=fake_kernel
            ) as make_splash_mha,
        ):
          out, _ = op.tpu_halo_flash_attention(query, key, key, decoder_segment_ids=None, model_mode=MODEL_MODE_TRAIN)
        self.assertEqual(make_splash_mha.call_args.kwargs["config"].q_prescaled_log2e, local_use_base2_exp)
        expected = expected_scaled_q if local_use_base2_exp else query
        np.testing.assert_allclose(np.asarray(out, np.float32), np.asarray(expected, np.float32), rtol=1e-2)

  def _capture_splash_mask(self, op, query, q_axis="context"):
    """Runs `tpu_flash_attention` far enough to see which mask it built."""
    with (
        mock.patch.object(AttentionOp, "_logical_to_mesh_axes", side_effect=_stub_mesh_axes(q_axis)),
        mock.patch.object(
            attention_op.splash_attention_mask,
            "MultiHeadMask",
            side_effect=RuntimeError("mask captured"),
        ) as make_multi_head_mask,
        self.assertRaisesRegex(RuntimeError, "mask captured"),
    ):
      op.tpu_flash_attention(query, query, query, decoder_segment_ids=None)
    return make_multi_head_mask.call_args.kwargs["masks"][0]

  def test_tpu_splash_load_balances_only_when_the_loader_reordered(self):
    """The LB mask requires the batch to carry the loader's DUAL_CHUNK_SWAP order.

    The input pipeline reorders once, for `mesh[context_sharding]` under the
    *train* rules. `custom_mesh_and_rule_for_eval` can leave the query sharded a
    different number of ways at eval, and the LoadBalanced* masks bake the
    permutation into a static `q_sequence` - applying one to an unpermuted batch
    lets rows attend to the future instead of raising. So the kernel may only
    load balance when its own shard count equals the one the loader used;
    otherwise it falls back to the plain causal mask, correct at any count.

    Note the criterion is the count, not the axis name: the last case shards the
    query on `expert` while the loader reordered off `context`, and 4 == 4 makes
    that permutation valid.
    """
    query = jnp.zeros((1, 8, 1, 8))
    cases = (
        # q axis (eval rules), mesh, reorder extent (train rules), expected mask
        ("context", {"context": 4}, 4, attention_op.LoadBalancedCausalMask),
        ("expert", {"context": 1, "expert": 4}, 1, splash_attention_mask.CausalMask),
        ("expert", {"context": 2, "expert": 4}, 2, splash_attention_mask.CausalMask),
        ("expert", {"context": 4, "expert": 4}, 4, attention_op.LoadBalancedCausalMask),
    )

    for q_axis, mesh_shape, reorder_size, expected_mask_type in cases:
      with self.subTest(q_axis=q_axis, mesh_shape=mesh_shape):
        op = self._make_flash_op(
            attention_type=AttentionType.GLOBAL,
            context_parallel_load_balance=True,
            mesh_shape=mesh_shape,
        )
        self.assertEqual(max_utils.reordered_cp_size(op.config, op.mesh), reorder_size)
        selected_mask = self._capture_splash_mask(op, query, q_axis=q_axis)
        self.assertIsInstance(selected_mask, expected_mask_type)

  def test_tpu_splash_skips_load_balancing_when_flag_is_off(self):
    """With the flag off the loader never reorders, so neither may the kernel."""
    op = self._make_flash_op(
        attention_type=AttentionType.GLOBAL,
        context_parallel_size=4,
        context_parallel_load_balance=False,
    )
    selected_mask = self._capture_splash_mask(op, jnp.zeros((1, 8, 1, 8)))
    self.assertIsInstance(selected_mask, splash_attention_mask.CausalMask)


class HCAStaticMaskTest(unittest.TestCase):
  """Tests the HCAStaticMask and its equivalence with the compressor mask."""

  def _make_flash_op(self, **kwargs):
    kwargs.setdefault("attention_type", AttentionType.COMPRESSED)
    kwargs.setdefault("max_target_length", 512)
    kwargs.setdefault("block_size", 128)
    kwargs.setdefault("use_tokamax_splash", True)
    return _create_mock_flash_op(**kwargs)

  def _make_dot_product_op(self, max_target_length, sliding_window_size=128):
    """Creates a mock dot_product AttentionOp instance with CPU mesh."""
    devices = np.array(jax.devices()[:1]).reshape((1,))
    mesh = jax.sharding.Mesh(devices, ("data",))
    config = types.SimpleNamespace(
        causal_block_size=4,
        context_parallel_load_balance=False,
        context_sharding="context",
        shard_mode="none",
        debug_sharding=False,
    )
    return AttentionOp(
        config=config,
        num_query_heads=1,
        num_kv_heads=1,
        max_target_length=max_target_length,
        mesh=mesh,
        attention_kernel="dot_product",
        attention_type=AttentionType.COMPRESSED,
        sliding_window_size=sliding_window_size,
    )

  def test_compute_hca_padding(self):
    """Pins the padding arithmetic the layer and these tests both depend on."""
    test_cases = [
        # (q_len, comp_len, block_q, block_kv, expected_pad_q, expected_pad_kv_total)
        (512, 4, 128, 128, 0, 124),  # aligned query, compressed blocks force KV padding
        (489, 3, 128, 128, 23, 20),  # unaligned query and unaligned KV total
        (512, 0, 128, 128, 0, 0),  # nothing to pad
        (384, 128, 128, 128, 0, 0),  # KV total already a block multiple
        (500, 12, 128, 128, 12, 128),  # KV aligned but query is not, so a full pad block is added
    ]
    for q_len, comp_len, block_q, block_kv, expected_pad_q, expected_pad_kv in test_cases:
      with self.subTest(q_len=q_len, comp_len=comp_len):
        pad_q, pad_kv_total = attention_compressed.compute_hca_padding(
            q_len=q_len, comp_len=comp_len, block_q=block_q, block_kv=block_kv
        )
        self.assertEqual(pad_q, expected_pad_q)
        self.assertEqual(pad_kv_total, expected_pad_kv)
        self.assertEqual((q_len + pad_q) % block_q, 0)
        self.assertEqual((q_len + comp_len + pad_kv_total) % block_kv, 0)

  def test_hca_static_mask_matches_compressor_mask(self):
    test_cases = [
        # (seq_len, compress_ratio, local_window)
        (512, 128, 128),
        (1024, 128, 128),
        (512, 128, None),  # full causal local attention
        (384, 128, 128),
        (489, 128, 128),  # unaligned S=489 (pad_q=23, pad_kv=20)
        (1017, 128, 128),  # unaligned S=1017 (pad_q=7, pad_kv=121)
    ]
    block_q = 128
    block_kv = 128

    for seq_len, compress_ratio, local_window in test_cases:
      with self.subTest(seq_len=seq_len, ratio=compress_ratio, window=local_window):
        comp_len = max(0, seq_len // max(1, compress_ratio))
        pad_q, pad_kv = attention_compressed.compute_hca_padding(
            q_len=seq_len,
            comp_len=comp_len,
            block_q=block_q,
            block_kv=block_kv,
        )
        padded_q_len = seq_len + pad_q
        total_kv_len = seq_len + pad_kv + comp_len
        shape = (padded_q_len, total_kv_len)

        mask = attention_op.HCAStaticMask(
            shape=shape,
            local_kv_len=seq_len,
            compressed_kv_len=comp_len,
            pad_kv_total=pad_kv,
            compress_ratio=compress_ratio,
            local_window=local_window,
        )

        op = self._make_dot_product_op(seq_len, sliding_window_size=local_window)

        position_ids = jnp.arange(seq_len)[None, :]
        usable_len = comp_len * compress_ratio
        if comp_len > 0:
          block_positions = position_ids[:, :usable_len:compress_ratio]
          future_mask = (block_positions[:, None, None, :] + compress_ratio) > (position_ids[:, None, :, None] + 1)
          compressed_causal_mask = jnp.where(future_mask, DEFAULT_MASK_VALUE, 0.0)
        else:
          compressed_causal_mask = jnp.zeros((1, 1, seq_len, 0))

        dummy_q = jnp.zeros((1, seq_len, 1, 128))
        dummy_k = jnp.zeros((1, seq_len + comp_len, 1, 128))
        ref_mask = op.generate_attention_mask(
            dummy_q,
            dummy_k,
            decoder_segment_ids=None,
            model_mode=MODEL_MODE_TRAIN,
            compressed_mask=compressed_causal_mask,
            pad_kv_total=pad_kv,
        )
        expected_mask = np.array(ref_mask[0, 0] == 0.0)

        actual_mask = mask[:, :]
        # Real query rows (0..seq_len) must match dot product reference mask
        np.testing.assert_array_equal(actual_mask[:seq_len, :], expected_mask)

        # Every row (including padded query rows) must have at least one active connection
        self.assertTrue(
            np.all(np.any(actual_mask, axis=-1)),
            "Found an all-False softmax row in HCAStaticMask (would cause NaN in softmax).",
        )

  def test_hca_static_mask_raises_on_unpadded_kv_with_padded_query(self):
    """Verifies that HCAStaticMask rejects configurations where query is padded but pad_kv_total <= 0."""
    with self.assertRaises(ValueError):
      attention_op.HCAStaticMask(
          shape=(1024, 1017 + 7),
          local_kv_len=1017,
          pad_kv_total=0,
          compress_ratio=128,
      )

  def test_hca_static_mask_padded_query_rows_mapping(self):
    """Verifies that padded query rows map circularly to pad_cols without bleeding into real tokens."""
    seq_len = 489
    compress_ratio = 128
    comp_len = seq_len // compress_ratio
    pad_q, pad_kv = attention_compressed.compute_hca_padding(
        q_len=seq_len,
        comp_len=comp_len,
        block_q=128,
        block_kv=128,
    )
    pad_q_len = seq_len + pad_q
    total_kv_len = seq_len + pad_kv + comp_len
    mask = attention_op.HCAStaticMask(
        shape=(pad_q_len, total_kv_len),
        local_kv_len=seq_len,
        compressed_kv_len=comp_len,
        pad_kv_total=pad_kv,
        compress_ratio=compress_ratio,
        local_window=128,
    )
    actual_mask = mask[:, :]
    for row in range(seq_len, pad_q_len):
      expected_col = seq_len + ((row - seq_len) % pad_kv)
      self.assertTrue(
          actual_mask[row, expected_col],
          f"Padded query row {row} must map to padding KV column {expected_col} in pad_m.",
      )
      self.assertEqual(np.sum(actual_mask[row]), 1)
      self.assertFalse(
          np.any(actual_mask[row, :seq_len]),
          f"Padded query row {row} must not attend to real local KV tokens.",
      )
      self.assertFalse(
          np.any(actual_mask[row, seq_len + pad_kv :]),
          f"Padded query row {row} must not attend to compressed KV tokens.",
      )

  def test_hca_static_mask_equality_and_hash(self):
    mask1 = attention_op.HCAStaticMask(
        shape=(512, 640),
        local_kv_len=512,
        compressed_kv_len=4,
        pad_kv_total=124,
        compress_ratio=128,
        local_window=128,
    )
    mask2 = attention_op.HCAStaticMask(
        shape=(512, 640),
        local_kv_len=512,
        compressed_kv_len=4,
        pad_kv_total=124,
        compress_ratio=128,
        local_window=128,
    )
    mask_diff_pad = attention_op.HCAStaticMask(
        shape=(512, 640),
        local_kv_len=512,
        compressed_kv_len=4,
        pad_kv_total=0,
        compress_ratio=128,
        local_window=128,
    )

    self.assertEqual(mask1, mask2)
    self.assertEqual(hash(mask1), hash(mask2))
    self.assertNotEqual(mask1, mask_diff_pad)
    self.assertNotEqual(mask1, object())

  def test_zero_division_guard(self):
    with self.assertRaisesRegex(ValueError, "compress_ratio must be positive"):
      attention_op.HCAStaticMask(
          shape=(128, 128),
          local_kv_len=128,
          compressed_kv_len=1,
          compress_ratio=0,
          local_window=128,
      )
    with self.assertRaisesRegex(ValueError, "compress_ratio must be positive"):
      attention_op.HCAStaticMask(
          shape=(128, 128),
          local_kv_len=128,
          compressed_kv_len=1,
          compress_ratio=-1,
          local_window=128,
      )

  def test_csa_flash_requires_indexer_mask(self):
    op = self._make_flash_op(
        attention_type=AttentionType.COMPRESSED,
        max_target_length=512,
    )
    query = jnp.zeros((1, 512, 1, 128))
    key = jnp.zeros((1, 640, 1, 128))
    with self.assertRaisesRegex(ValueError, "indexer_mask must be provided for CSA"):
      op.tpu_flash_attention(query, key, key, decoder_segment_ids=None, compress_ratio=4)

  def test_hca_flash_constructs_hcastaticmask(self):
    op = self._make_flash_op(
        attention_type=AttentionType.COMPRESSED,
        max_target_length=512,
        use_tokamax_splash=True,
    )
    query = jnp.zeros((1, 512, 1, 128))
    key = jnp.zeros((1, 640, 1, 128))
    with (
        # The kernel's shard_map spec comes from `manual_sharding_spec`, which takes a sharding on a real mesh.
        unittest.mock.patch.object(op, "mesh", Mesh(np.array(jax.devices()[:1]), ("context",))),
        unittest.mock.patch.object(op, "_maybe_shard_with_pspec", side_effect=lambda x, p: x),
        unittest.mock.patch.object(op, "_logical_to_mesh_axes", return_value=PartitionSpec(None)),
        unittest.mock.patch.object(
            jax, "shard_map", side_effect=lambda f, **kwargs: (lambda *args, **kw: (jnp.zeros_like(query), None))
        ),
        unittest.mock.patch.object(
            attention_op,
            "HCAStaticMask",
            wraps=attention_op.HCAStaticMask,
        ) as mock_mask,
    ):
      op.tpu_flash_attention(query, key, key, decoder_segment_ids=None, compress_ratio=128)
      mock_mask.assert_called_once()
      self.assertEqual(mock_mask.call_args.kwargs["compress_ratio"], 128)

  def test_packed_positions_and_segment_ids_vs_generate_attention_mask(self):
    """Verifies segment-id based document packing with positions on CPU ground truth generate_attention_mask."""
    l1, l2 = 200, 312
    total_len = l1 + l2
    compress_ratio = 128
    comp_len = total_len // compress_ratio  # 4
    op = self._make_dot_product_op(total_len, sliding_window_size=128)

    pos = jnp.concatenate([jnp.arange(l1, dtype=jnp.int32), jnp.arange(l2, dtype=jnp.int32)], axis=0)[None, :]
    seg = jnp.concatenate([jnp.ones(l1, dtype=jnp.int32), jnp.full(l2, 2, dtype=jnp.int32)], axis=0)[None, :]

    # Derive compressed segment IDs matching CompressedAttention runtime logic:
    #   Block 0: 0..127   (Doc 1)          -> seg 1
    #   Block 1: 128..255 (Doc 1 & Doc 2)  -> seg -1 (straddling block invalidated)
    #   Block 2: 256..383 (Doc 2)          -> seg 2
    #   Block 3: 384..511 (Doc 2)          -> seg 2
    chunked_seg = seg.reshape((1, comp_len, compress_ratio))
    min_seg = jnp.min(chunked_seg, axis=-1)
    max_seg = jnp.max(chunked_seg, axis=-1)
    comp_seg = jnp.where(min_seg == max_seg, min_seg, -1)
    seg_kv = jnp.concatenate([seg, comp_seg], axis=1)

    usable_len = comp_len * compress_ratio
    block_positions = pos[:, :usable_len:compress_ratio]
    future_mask = (block_positions[:, None, None, :] + compress_ratio) > (pos[:, None, :, None] + 1)
    compressed_causal_mask = jnp.where(future_mask, DEFAULT_MASK_VALUE, 0.0)

    dummy_q = jnp.zeros((1, total_len, 1, 128))
    dummy_k = jnp.zeros((1, total_len + comp_len, 1, 128))

    mask = op.generate_attention_mask(
        dummy_q,
        dummy_k,
        decoder_segment_ids=seg,
        decoder_segment_ids_kv=seg_kv,
        segment_positions=pos,
        model_mode=MODEL_MODE_TRAIN,
        compressed_mask=compressed_causal_mask,
        pad_kv_total=0,
    )
    mask_matrix = np.squeeze(np.array(mask == 0.0))

    # 1. Uncompressed local token cross-document isolation
    # Assert Doc 1 (rows 0..199) cannot attend to Doc 2 (cols 200..511)
    self.assertFalse(np.any(mask_matrix[:l1, l1:total_len]))
    # Assert Doc 2 (rows 200..511) cannot attend to Doc 1 (cols 0..199)
    self.assertFalse(np.any(mask_matrix[l1:total_len, :l1]))

    # 2. Compressed block cross-document isolation
    # Doc 1 cannot attend to Block 1 (straddled) or Blocks 2, 3 (Doc 2)
    self.assertFalse(np.any(mask_matrix[:l1, total_len + 1 :]))
    # Doc 2 cannot attend to Block 0 (Doc 1) or Block 1 (straddled)
    self.assertFalse(np.any(mask_matrix[l1:total_len, total_len : total_len + 2]))

    # 3. Straddled boundary isolation: no query from any document may attend to Block 1
    self.assertFalse(np.any(mask_matrix[:, total_len + 1]))

    # 4. Valid compressed connections must remain reachable, so the assertions above are not
    # vacuously satisfied by an all-masked matrix. With block_positions = [0, 128, 56, 184],
    # the compressed causal mask admits Doc 1 rows 127..199 for Block 0 and Doc 2 rows
    # 383..511 for Blocks 2, 3.
    self.assertTrue(np.any(mask_matrix[:l1, total_len]))
    self.assertTrue(np.any(mask_matrix[l1:total_len, total_len + 2 :]))

  def test_compressed_flash_missing_or_invalid_compress_ratio_raises(self):
    op = self._make_flash_op(
        attention_type=AttentionType.COMPRESSED,
        max_target_length=512,
    )
    query = jnp.zeros((1, 512, 1, 128))
    key = jnp.zeros((1, 516, 1, 128))
    with self.assertRaisesRegex(ValueError, "compress_ratio must be provided for AttentionType.COMPRESSED"):
      op.tpu_flash_attention(query, key, key, decoder_segment_ids=None, compress_ratio=None)
    with self.assertRaisesRegex(ValueError, "compress_ratio must be provided for AttentionType.COMPRESSED"):
      op.tpu_flash_attention(query, key, key, decoder_segment_ids=None, compress_ratio=0)


class TokamaxAllGatherKernelSpecTest(parameterized.TestCase):
  """Checks the shard_map spec of the Tokamax Splash kernel on the all-gather context-parallel path."""

  @parameterized.named_parameters(
      ("local_sliding", AttentionType.LOCAL_SLIDING, False),
      ("local_sliding_load_balance", AttentionType.LOCAL_SLIDING, True),
      ("chunk", AttentionType.CHUNK, False),
      ("chunk_load_balance", AttentionType.CHUNK, True),
  )
  def test_partial_mask_blocks_stay_replicated(self, attention_type, load_balance):
    """`partial_mask_blocks` stays replicated while the rest of the mask metadata follows the query shards.

    `CausalMask & LocalMask` and `CausalMask & ChunkedCausalMask` have no `mask_function`, so the kernel carries the
    deduplicated partial blocks of the whole mask, and `mask_next` indexes them globally.
    """
    if len(jax.devices()) < 2:
      self.skipTest("Requires at least 2 devices for a context mesh.")
    block_names = ("q", "kv", "kv_compute", "q_dkv", "kv_dkv", "kv_dkv_compute", "q_dq", "kv_dq")
    cfg = pyconfig.initialize(
        [sys.argv[0], get_test_config_path()],
        run_name="test_tokamax_all_gather_kernel_spec",
        enable_checkpointing=False,
        per_device_batch_size=1.0,
        attention="flash",
        use_tokamax_splash=True,
        context_parallel_strategy="all_gather",
        ici_context_parallelism=2,
        context_parallel_load_balance=load_balance,
        max_target_length=1024,
        sliding_window_size=128,
        chunk_attn_window_size=192,
        **{f"sa_block_{name}": 128 for name in block_names},
    )
    mesh = Mesh(maxtext_utils.create_device_mesh(cfg), cfg.mesh_axes)
    shard_map_kwargs = {}

    def fake_shard_map(f, **kwargs):
      del f
      shard_map_kwargs.update(kwargs)
      return lambda query, *args: (jnp.zeros_like(query), None)

    with jax.set_mesh(mesh), nn_partitioning.axis_rules(cfg.logical_axis_rules):
      op = AttentionOp(
          config=cfg,
          mesh=mesh,
          attention_kernel="flash",
          max_target_length=cfg.max_target_length,
          num_query_heads=4,
          num_kv_heads=4,
          attention_type=attention_type,
          sliding_window_size=cfg.sliding_window_size,
          chunk_attn_window_size=cfg.chunk_attn_window_size,
      )
      q_seq_spec = op._logical_to_mesh_axes((Q_LENGTH,))  # pylint: disable=protected-access
      query = jnp.zeros((cfg.global_batch_size_to_train_on, cfg.max_target_length, 4, 128), jnp.bfloat16)
      with mock.patch.object(jax, "shard_map", side_effect=fake_shard_map):
        op.tpu_flash_attention(query, query, query, None, model_mode=MODEL_MODE_TRAIN)

    kernel_specs = [
        spec
        for spec in shard_map_kwargs["in_specs"]
        if isinstance(spec, attention_op.tokamax_splash_kernel.SplashAttentionKernel)
    ]
    self.assertLen(kernel_specs, 1, msg="The kernel's in_spec must come from `manual_sharding_spec`, one per leaf.")
    for mask_info in (kernel_specs[0].fwd_mask_info, kernel_specs[0].dkv_mask_info):
      self.assertEqual(mask_info.partial_mask_blocks, PartitionSpec())
      self.assertEqual(mask_info.block_mask, q_seq_spec)

  @unittest.skipUnless(
      hasattr(attention_op.tokamax_splash_kernel, "SplashQuantConfig"),
      "Requires Tokamax with SplashQuantConfig",
  )
  @parameterized.named_parameters(
      ("per_axis", {"sa_quant_mode": "per_axis"}),
      ("per_tensor_and_cast", {"sa_quant_mode": "per_tensor", "sa_fwd_qk_quant_mode": "cast"}),
  )
  def test_load_balanced_all_gather_reorders_kv_quant_operands(self, quant_overrides):
    """Verifies KV sequence-aligned quant operands/scales are restored to contiguous order."""
    cp_size = 2
    if len(jax.devices()) < cp_size:
      self.skipTest(f"Requires at least {cp_size} devices for a context mesh.")
    seq_len = 16
    tokens = jnp.arange(1, seq_len + 1, dtype=jnp.float32)
    q_contig = jnp.broadcast_to((tokens * 0.25)[None, :, None, None], (1, seq_len, 2, 8)).astype(jnp.bfloat16)
    k_contig = (
        jnp.broadcast_to((tokens * 0.5)[None, :, None, None], (1, seq_len, 2, 8))
        .at[:, :, :, 1]
        .set((tokens**2 * 0.5)[None, :, None])
        .astype(jnp.bfloat16)
    )
    v_contig = (
        jnp.broadcast_to((tokens * 0.75)[None, :, None, None], (1, seq_len, 2, 8))
        .at[:, :, :, 1]
        .set((tokens**2 * 0.75)[None, :, None])
        .astype(jnp.bfloat16)
    )
    q_lb = max_utils.reorder_sequence(q_contig, cp_size=cp_size, seq_dim=1)
    k_lb = max_utils.reorder_sequence(k_contig, cp_size=cp_size, seq_dim=1)
    v_lb = max_utils.reorder_sequence(v_contig, cp_size=cp_size, seq_dim=1)

    block_names = ("q", "kv", "kv_compute", "q_dkv", "kv_dkv", "kv_dkv_compute", "q_dq", "kv_dq")
    cfg = pyconfig.initialize(
        [sys.argv[0], get_test_config_path()],
        run_name="test_tokamax_all_gather_quant_reorder",
        enable_checkpointing=False,
        skip_jax_distributed_system=True,
        hardware="cpu",
        per_device_batch_size=1.0,
        attention="flash",
        use_tokamax_splash=True,
        use_jax_splash=False,
        sa_use_base2_exp=True,
        use_max_logit_estimate=False,
        dtype="bfloat16",
        context_parallel_strategy="all_gather",
        ici_context_parallelism=cp_size,
        context_parallel_load_balance=True,
        max_target_length=seq_len,
        base_emb_dim=16,
        base_num_query_heads=2,
        base_num_kv_heads=2,
        head_dim=8,
        shard_mode="auto",
        debug_sharding=False,
        **{f"sa_block_{name}": 128 for name in block_names},
        **quant_overrides,
    )
    mesh = Mesh(np.array(jax.devices()[:cp_size]), ("context",))
    op = AttentionOp(
        config=cfg,
        mesh=mesh,
        attention_kernel="flash",
        max_target_length=seq_len,
        num_query_heads=2,
        num_kv_heads=2,
        attention_type=AttentionType.GLOBAL,
    )
    is_per_axis = quant_overrides["sa_quant_mode"] == "per_axis"

    @jax.tree_util.register_pytree_node_class
    class _OrderCaptureKernel:
      """Packs received KV/Q quant operands into output channels so token order is observable."""

      def __call__(self, q, k, v, d, sinks=None, **kwargs):
        del d, sinks
        shard_idx = jax.lax.axis_index("context")
        shard_len = q.shape[1]
        assert shard_len == seq_len // cp_size

        def kv_slice(x):
          return jax.lax.dynamic_slice_in_dim(x, shard_idx * shard_len, shard_len, axis=1)

        if is_per_axis:
          assert kwargs["v_scales"].shape == (2, 1, 8)
          assert kwargs["q_dk_scales"].shape == (2, 1, 8)
          assert kwargs["k_dq_scales"].shape == (2, 1, 8)
          return jnp.stack(
              [
                  kv_slice(k)[:, :, 0].astype(jnp.bfloat16),
                  kv_slice(v)[:, :, 0].astype(jnp.bfloat16),
                  kv_slice(kwargs["k_scales"])[:, :, 0].astype(jnp.bfloat16),
                  kv_slice(kwargs["k_dq"])[:, :, 0].astype(jnp.bfloat16),
                  kv_slice(kwargs["v_dp"])[:, :, 0].astype(jnp.bfloat16),
                  kv_slice(kwargs["v_dp_scales"])[:, :, 0].astype(jnp.bfloat16),
                  kwargs["q_scales"][:, :, 0].astype(jnp.bfloat16),
                  kwargs["q_dk"][:, :, 0].astype(jnp.bfloat16),
              ],
              axis=-1,
          )
        assert kwargs["q_scales"] is None
        assert kwargs["k_scales"] is None
        assert kwargs["v_scales"].shape == (2, 1, 1)
        assert kwargs["k_dq_scales"].shape == (2, 1, 1)
        assert kwargs["v_dp_scales"].shape == (2, 1, 1)
        return jnp.broadcast_to(kv_slice(kwargs["k_dq"])[:, :, :1].astype(jnp.bfloat16), q.shape)

      def manual_sharding_spec(self, sharding_spec):
        del sharding_spec
        return self

      def tree_flatten(self):
        return (), self

      @classmethod
      def tree_unflatten(cls, aux_data, children):
        del children
        return aux_data

    with (
        mock.patch.object(
            AttentionOp,
            "_logical_to_mesh_axes",
            side_effect=lambda names: PartitionSpec(*("context" if n in (LENGTH, Q_LENGTH) else None for n in names)),
        ),
        mock.patch.object(attention_op.tokamax_splash_kernel, "make_splash_mha", return_value=_OrderCaptureKernel()),
    ):
      out, _ = op.tpu_flash_attention(q_lb, k_lb, v_lb, decoder_segment_ids=None, model_mode=MODEL_MODE_TRAIN)

    fp8 = jnp.float8_e4m3fn
    qs = attention_op.tokamax_splash_kernel.QuantizationStrategy
    apply_q = attention_op.tokamax_splash_kernel.base.apply_quantization
    k_c_t = jnp.transpose(k_contig, (0, 2, 1, 3))
    v_c_t = jnp.transpose(v_contig, (0, 2, 1, 3))
    out_np = np.asarray(out, dtype=np.float32)
    if is_per_axis:
      q_lb_t = jnp.transpose(q_lb, (0, 2, 1, 3))
      exp_k, exp_k_scales = apply_q(k_c_t, fp8, qs.PER_AXIS, contract_axis=-1)
      exp_v, _ = apply_q(v_c_t, fp8, qs.PER_AXIS, contract_axis=-2)
      exp_k_dq, _ = apply_q(k_c_t, fp8, qs.PER_AXIS, contract_axis=-2)
      exp_v_dp, exp_v_dp_scales = apply_q(v_c_t, fp8, qs.PER_AXIS, contract_axis=-1)
      _, exp_q_scales = apply_q(q_lb_t, fp8, qs.PER_AXIS, contract_axis=-1, apply_log2e_scaling=True)
      exp_q_dk, _ = apply_q(q_lb_t, fp8, qs.PER_AXIS, contract_axis=-2)
      for ch, expected in enumerate(
          (exp_k, exp_v, exp_k_scales, exp_k_dq, exp_v_dp, exp_v_dp_scales, exp_q_scales, exp_q_dk)
      ):
        assert expected is not None
        np.testing.assert_array_equal(
            out_np[0, :, 0, ch], np.asarray(expected[0, 0, :, 0].astype(jnp.bfloat16), np.float32)
        )
    else:
      exp_k_dq, _ = apply_q(k_c_t, fp8, qs.PER_TENSOR, contract_axis=-2)
      np.testing.assert_array_equal(out_np[0, :, 0, 0], np.asarray(exp_k_dq[0, 0, :, 0].astype(jnp.bfloat16), np.float32))


class AttentionTypeResolutionTest(unittest.TestCase):

  def test_config_selects_block_diffusion_without_model_dispatch(self):
    config = types.SimpleNamespace(attention_type=AttentionType.BLOCK_DIFFUSION.value)

    self.assertEqual(_resolve_attention_type(config, None), AttentionType.BLOCK_DIFFUSION)
    self.assertEqual(_resolve_attention_type(config, AttentionType.GLOBAL), AttentionType.BLOCK_DIFFUSION)
    self.assertEqual(_resolve_attention_type(config, AttentionType.FULL), AttentionType.FULL)
    self.assertEqual(_resolve_attention_type(config, AttentionType.LOCAL_SLIDING), AttentionType.LOCAL_SLIDING)
    self.assertEqual(
        _resolve_attention_type(types.SimpleNamespace(attention_type=AttentionType.GLOBAL.value), AttentionType.FULL),
        AttentionType.FULL,
    )
    self.assertEqual(_resolve_attention_type(types.SimpleNamespace(), None), AttentionType.GLOBAL)

  def test_attention_op_honors_config_without_overriding_specialized_layers(self):
    config = types.SimpleNamespace(
        attention_type=AttentionType.BLOCK_DIFFUSION.value,
        causal_block_size=4,
    )
    op = AttentionOp(
        config=config,
        num_query_heads=1,
        num_kv_heads=1,
        max_target_length=8,
        mesh=types.SimpleNamespace(shape={}),
        attention_kernel="dot_product",
        attention_type=AttentionType.GLOBAL,
    )

    self.assertEqual(op.attention_type, AttentionType.BLOCK_DIFFUSION)

    full_op = AttentionOp(
        config=config,
        num_query_heads=1,
        num_kv_heads=1,
        max_target_length=8,
        mesh=types.SimpleNamespace(shape={}),
        attention_kernel="dot_product",
        attention_type=AttentionType.FULL,
    )

    self.assertEqual(full_op.attention_type, AttentionType.FULL)

  def test_config_selects_full_without_model_dispatch(self):
    config = types.SimpleNamespace(attention_type=AttentionType.FULL.value)

    self.assertEqual(_resolve_attention_type(config, None), AttentionType.FULL)
    self.assertEqual(_resolve_attention_type(config, AttentionType.GLOBAL), AttentionType.FULL)
    self.assertEqual(_resolve_attention_type(config, AttentionType.LOCAL_SLIDING), AttentionType.LOCAL_SLIDING)
    self.assertEqual(_resolve_attention_type(config, AttentionType.CHUNK), AttentionType.CHUNK)

  def test_ulysses_attention_op_accepts_full_and_selects_masks(self):
    fake_device = types.SimpleNamespace(platform="tpu")
    fake_mesh = types.SimpleNamespace(
        devices=np.array([fake_device] * 4),
        shape={"context": 4},
        axis_names=("context",),
    )

    def make_cfg(attn_type):
      return types.SimpleNamespace(
          attention_type=attn_type,
          context_parallel_strategy="ulysses",
          local_context_parallel_strategy="",
          context_parallel_load_balance=False,
          context_sharding="context",
          use_tokamax_splash=True,
          use_jax_splash=False,
          enable_dropout=False,
          sa_block_q=128,
          sa_block_kv=128,
          sa_block_kv_compute=128,
          eval_sa_block_q=128,
          eval_sa_block_kv=128,
          eval_sa_block_kv_compute=128,
          sa_block_q_dkv=128,
          sa_block_kv_dkv=128,
          sa_block_kv_dkv_compute=128,
          sa_block_q_dq=128,
          sa_block_kv_dq=128,
          sa_use_fused_bwd_kernel=True,
          sa_q_layout="HEAD_DIM_MINOR",
          sa_k_layout="HEAD_DIM_MINOR",
          sa_v_layout="HEAD_DIM_MINOR",
          eval_sa_q_layout="HEAD_DIM_MINOR",
          eval_sa_k_layout="HEAD_DIM_MINOR",
          eval_sa_v_layout="HEAD_DIM_MINOR",
          use_splash_scheduler=False,
          sa_fuse_reciprocal=False,
          sa_use_base2_exp=False,
          sa_qk_diag_skip=True,
          sa_sv_diag_skip=True,
          sa_qk_diag_grid=2,
          cost_estimate_flops_fwd=-1,
          cost_estimate_flops_bwd=-1,
          dq_reduction_steps=0,
          sa_dq_accum_float32=False,
          use_max_logit_estimate=0,
          shard_mode="auto",
          logical_axis_rules=[("activation_length", "context")],
      )

    with nn_partitioning.axis_rules([("activation_length", "context")]):
      with self.assertRaisesRegex(ValueError, "global causal or full attention"):
        AttentionOp(
            config=make_cfg("chunk"),
            num_query_heads=8,
            num_kv_heads=4,
            max_target_length=256,
            mesh=fake_mesh,
            attention_kernel="flash",
            attention_type=AttentionType.CHUNK,
            chunk_attn_window_size=128,
        )

      query = jnp.zeros((1, 256, 8, 64), dtype=jnp.float32)

      def check_mask(attn_type_str, expected_mask_cls):
        op = AttentionOp(
            config=make_cfg(attn_type_str),
            num_query_heads=8,
            num_kv_heads=4,
            max_target_length=256,
            mesh=fake_mesh,
            attention_kernel="flash",
            attention_type=AttentionType.GLOBAL,
        )
        self.assertEqual(op.attention_type, AttentionType(attn_type_str))
        captured_calls = []

        def fake_make_splash_mha(mask, config, q_seq_shards):
          del q_seq_shards
          captured_calls.append((mask, config))
          return jax.tree_util.Partial(lambda *a, **k: None)

        with (
            mock.patch.object(
                attention_op.tokamax_splash_kernel,
                "make_splash_mha",
                side_effect=fake_make_splash_mha,
            ),
            mock.patch.object(op, "_maybe_shard_with_pspec", side_effect=lambda x, _: x),
            mock.patch.object(
                attention_op.jax,
                "shard_map",
                return_value=lambda *args: (query, None),
            ),
        ):
          op.tpu_flash_attention(
              query,
              query,
              query,
              decoder_segment_ids=None,
              model_mode=MODEL_MODE_TRAIN,
          )
        self.assertEqual(len(captured_calls), 1)
        captured_mask, captured_config = captured_calls[0]
        self.assertIsInstance(captured_mask, expected_mask_cls)
        self.assertEqual(captured_mask.shape, (256, 256))
        expect_diag_skip = attn_type_str == "global"
        self.assertEqual(captured_config.qk_diag_skip, expect_diag_skip)
        self.assertEqual(captured_config.sv_diag_skip, expect_diag_skip)

      check_mask("global", attention_op.tokamax_splash_mask.CausalMask)
      check_mask("full", attention_op.tokamax_splash_mask.FullMask)


class LoadBalancedMaskTest(unittest.TestCase):
  """Tests for load-balanced Splash masks."""

  def test_load_balanced_local_window(self):
    seq_len = 8
    window_size = 3
    q_sequence = np.asarray([0, 1, 6, 7, 2, 3, 4, 5])
    kv_sequence = np.arange(seq_len)
    causal_mask = attention_op.LoadBalancedCausalMask(shape=(seq_len, seq_len), cp_size=2)
    local_mask = attention_op.LoadBalancedLocalMask(
        shape=(seq_len, seq_len),
        window_size=(window_size - 1, window_size),
        offset=0,
        cp_size=2,
    )

    expected_mask = (kv_sequence[None, :] <= q_sequence[:, None]) & (
        kv_sequence[None, :] > q_sequence[:, None] - window_size
    )

    np.testing.assert_array_equal((causal_mask & local_mask)[:, :], expected_mask)

  def test_load_balanced_chunk_window(self):
    seq_len = 8
    chunk_size = 2
    q_sequence = np.asarray([0, 1, 6, 7, 2, 3, 4, 5])
    kv_sequence = np.arange(seq_len)
    causal_mask = attention_op.LoadBalancedCausalMask(shape=(seq_len, seq_len), cp_size=2)
    chunk_mask = attention_op.LoadBalancedChunkedCausalMask(
        shape=(seq_len, seq_len),
        chunk_size=chunk_size,
        cp_size=2,
    )

    expected_mask = (kv_sequence[None, :] <= q_sequence[:, None]) & (
        q_sequence[:, None] // chunk_size == kv_sequence[None, :] // chunk_size
    )

    np.testing.assert_array_equal((causal_mask & chunk_mask)[:, :], expected_mask)

  def test_load_balanced_block_causal_mask(self):
    sequence_length = 8
    block_size = 2
    mask = attention_op.LoadBalancedBlockCausalMask(
        shape=(sequence_length, sequence_length),
        causal_block_size=block_size,
        cp_size=2,
    )
    query_positions = mask.q_sequence[:, None]
    key_positions = np.arange(sequence_length)[None, :]
    expected = query_positions // block_size >= key_positions // block_size

    np.testing.assert_array_equal(mask[:, :], expected)

  def test_dot_product_local_mask_uses_segment_positions(self):
    config = types.SimpleNamespace(
        context_parallel_load_balance=True,
        context_sharding="context",
        ulysses_context_sharding="context_usp_ulysses",
        using_pipeline_parallelism=False,
        logical_axis_rules=[["segment_ids_batch", ["context"]]],
        shard_mode="auto",
        debug_sharding=False,
        eval_interval=-1,
    )
    devices = jax.devices()
    if len(devices) < 4:
      self.skipTest("Need at least 4 devices to test chunk mask")
    mesh = Mesh(devices[:4], ["context"])
    seq_len = 16
    sliding_window_size = 4
    positions = jnp.asarray(attention_op.LoadBalancedCausalMask(shape=(seq_len, seq_len), cp_size=4).q_sequence[None, :])
    query = jnp.zeros((1, seq_len, 1, 128))
    key = jnp.zeros((1, seq_len, 1, 128))
    decoder_segment_ids = jnp.ones((1, seq_len), dtype=jnp.int32)
    # Only `activation_q_length` -> context is made ambient: it shards the query length, which is
    # what the cp gate reads. The config's `segment_ids_batch` -> context rule is left out because
    # it cannot partition this test's batch of 1 across the 4-way context mesh.
    with nn_partitioning.axis_rules([["activation_q_length", ["context"]]]):
      op = AttentionOp(
          config=config,
          num_query_heads=1,
          num_kv_heads=1,
          max_target_length=seq_len,
          mesh=mesh,
          attention_kernel="dot_product",
          attention_type=AttentionType.LOCAL_SLIDING,
          sliding_window_size=sliding_window_size,
      )

      mask = op.generate_attention_mask(
          query,
          key,
          decoder_segment_ids,
          MODEL_MODE_TRAIN,
          segment_positions=positions,
      )

    expected_mask = np.zeros((seq_len, seq_len), dtype=np.bool_)
    for r, q_pos in enumerate(np.asarray(positions[0])):
      for c, kv_pos in enumerate(np.asarray(positions[0])):
        if q_pos - sliding_window_size < kv_pos <= q_pos:
          expected_mask[r, c] = True

    np.testing.assert_array_equal(np.asarray(mask == 0.0)[0, 0, 0], expected_mask)

  def test_dot_product_chunk_mask_uses_segment_positions(self):
    config = types.SimpleNamespace(
        context_parallel_load_balance=True,
        context_sharding="context",
        ulysses_context_sharding="context_usp_ulysses",
        using_pipeline_parallelism=False,
        logical_axis_rules=[["segment_ids_batch", ["context"]]],
        shard_mode="auto",
        debug_sharding=False,
        eval_interval=-1,
    )
    devices = jax.devices()
    if len(devices) < 4:
      self.skipTest("Need at least 4 devices to test chunk mask")
    mesh = Mesh(devices[:4], ["context"])
    seq_len = 16
    chunk_size = 4
    positions = jnp.asarray(attention_op.LoadBalancedCausalMask(shape=(seq_len, seq_len), cp_size=4).q_sequence[None, :])
    query = jnp.zeros((1, seq_len, 1, 128))
    key = jnp.zeros((1, seq_len, 1, 128))
    decoder_segment_ids = jnp.ones((1, seq_len), dtype=jnp.int32)
    # Only `activation_q_length` -> context is made ambient: it shards the query length, which is
    # what the cp gate reads. The config's `segment_ids_batch` -> context rule is left out because
    # it cannot partition this test's batch of 1 across the 4-way context mesh.
    with nn_partitioning.axis_rules([["activation_q_length", ["context"]]]):
      op = AttentionOp(
          config=config,
          num_query_heads=1,
          num_kv_heads=1,
          max_target_length=seq_len,
          mesh=mesh,
          attention_kernel="dot_product",
          attention_type=AttentionType.CHUNK,
          chunk_attn_window_size=chunk_size,
      )

      mask = op.generate_attention_mask(
          query,
          key,
          decoder_segment_ids,
          MODEL_MODE_TRAIN,
          segment_positions=positions,
      )

    expected_mask = np.zeros((seq_len, seq_len), dtype=np.bool_)
    for r, q_pos in enumerate(np.asarray(positions[0])):
      for c, kv_pos in enumerate(np.asarray(positions[0])):
        if q_pos >= kv_pos and q_pos // chunk_size == kv_pos // chunk_size:
          expected_mask[r, c] = True

    np.testing.assert_array_equal(np.asarray(mask == 0.0)[0, 0, 0], expected_mask)


# Records every lazy_init on the bridged TE attention module.
_TE_BRIDGE_LAZY_INITS = []
# rngs handed to each ToNNX wrapper, so a test can assert the bridge can still initialize.
_TE_BRIDGE_RNGS = []
# Records kwargs passed to TE DotProductAttention constructor.
_TE_DPA_KWARGS = []


class CudnnTePackedSequenceDescriptorTest(unittest.TestCase):
  """Tests packed Transformer Engine attention metadata handling."""

  def _call_te_attention(
      self,
      sequence_descriptor,
      config=None,
      mesh=None,
      attention_type=AttentionType.GLOBAL,
      chunk_attn_window_size=None,
      sinks=None,
      decoder_segment_ids=None,
      batch_size=1,
      pass_segment_positions=True,
  ):
    """Runs TE attention with fake Transformer Engine modules."""
    sequence_descriptor.calls = []
    _TE_BRIDGE_LAZY_INITS.clear()
    _TE_BRIDGE_RNGS.clear()
    _TE_DPA_KWARGS.clear()

    class FakeWrappedAttention:
      """Stands in for the ToNNX-wrapped TE DotProductAttention."""

      def lazy_init(self, *args, **kwargs):  # pylint: disable=unused-argument
        # Recorded, not forbidden, so a single test can assert on it. TE's
        # DotProductAttention declares no variables, so priming the bridge only
        # bought a second full forward trace per layer.
        _TE_BRIDGE_LAZY_INITS.append(kwargs.get("sequence_descriptor"))
        return self

      def __call__(self, *args, **kwargs):
        del args
        return kwargs["sequence_descriptor"]

    def fake_to_nnx(*args, **kwargs):
      del args
      _TE_BRIDGE_RNGS.append(kwargs.get("rngs"))
      return FakeWrappedAttention()

    def fake_dpa(**kwargs):
      _TE_DPA_KWARGS.append(kwargs)
      return mock.Mock()

    transformer_module = types.ModuleType("transformer_engine.jax.flax.transformer")
    transformer_module.DotProductAttention = fake_dpa
    attention_module = types.ModuleType("transformer_engine.jax.attention")
    attention_module.SequenceDescriptor = sequence_descriptor
    fake_modules = {
        "transformer_engine": types.ModuleType("transformer_engine"),
        "transformer_engine.jax": types.ModuleType("transformer_engine.jax"),
        "transformer_engine.jax.flax": types.ModuleType("transformer_engine.jax.flax"),
        "transformer_engine.jax.flax.transformer": transformer_module,
        "transformer_engine.jax.attention": attention_module,
    }

    if config is None:
      config = types.SimpleNamespace(
          context_sharding="context",
          context_parallel_strategy="ring",
          context_parallel_load_balance=False,
          packing=True,
          dataset_type="grain",
          max_segments_per_seq=4,
          head_dim=2,
          attention_kernel="cudnn_flash_te",
      )
    if mesh is None:
      mesh = types.SimpleNamespace(shape={"context": 1})
    attention = AttentionOp(
        config=config,
        mesh=mesh,
        attention_kernel="cudnn_flash_te",
        max_target_length=4,
        num_query_heads=2,
        num_kv_heads=2,
        dtype=jnp.float32,
        attention_type=attention_type,
        chunk_attn_window_size=chunk_attn_window_size,
    )
    query = jnp.zeros((batch_size, 4, 2, 2), dtype=jnp.float32)
    key = jnp.zeros((batch_size, 4, 2, 2), dtype=jnp.float32)
    value = jnp.zeros((batch_size, 4, 2, 2), dtype=jnp.float32)
    segment_positions = (
        jnp.broadcast_to(jnp.arange(4, dtype=jnp.int32)[None, :], (batch_size, 4)) if pass_segment_positions else None
    )

    with (
        mock.patch.dict(sys.modules, fake_modules),
        mock.patch.object(attention_op.nnx_wrappers, "ToNNX", side_effect=fake_to_nnx),
        # The real one reads NNX state off the wrapped module, which the fake does not have.
        mock.patch.object(attention_op, "_inject_te_softmax_offset"),
    ):
      output = attention.cudnn_flash_attention(
          query=query,
          key=key,
          value=value,
          decoder_segment_ids=decoder_segment_ids,
          segment_positions=segment_positions,
          sinks=sinks,
      )

    return output, sequence_descriptor.calls

  def test_te_attention_bridge_is_not_lazy_initialized(self):
    """Without attention sinks the TE bridge must not be primed with a throwaway pass.

    TE's DotProductAttention then declares no variables, so priming it initialized
    nothing while costing a second complete forward trace at max_target_length, plus
    dummy tensors including a (1, 1, 1, max_target_length, max_target_length) mask.
    Scanned that was one extra trace; unrolled it was one per layer.
    """

    class SequenceDescriptor:
      calls = []
      reject_thd_kwargs = False

      @classmethod
      def from_segment_ids_and_pos(cls, **kwargs):
        cls.calls.append(kwargs)
        return kwargs

    self._call_te_attention(SequenceDescriptor)
    self.assertEqual(
        _TE_BRIDGE_LAZY_INITS,
        [],
        "cudnn_flash_attention must not lazy_init the bridged TE DotProductAttention; "
        "it has no variables to initialize and the extra trace costs compile time per "
        "unrolled layer.",
    )
    self.assertIsNone(_TE_BRIDGE_RNGS[0], "with nothing to initialize the bridge should not be handed RNGs")

  def test_te_attention_bridge_is_lazy_initialized_for_attention_sinks(self):
    """With sinks, TE declares softmax_offset, and grafting it needs that to exist.

    This is the one case where skipping lazy_init would leave the bridge with no state
    for `_inject_te_softmax_offset` to overwrite.
    """

    class SequenceDescriptor:
      calls = []
      reject_thd_kwargs = False

      @classmethod
      def from_segment_ids_and_pos(cls, **kwargs):
        cls.calls.append(kwargs)
        return kwargs

    self._call_te_attention(SequenceDescriptor, sinks=jnp.zeros((2,), dtype=jnp.float32))
    self.assertEqual(len(_TE_BRIDGE_LAZY_INITS), 1, "attention sinks still need the bridge initialized")
    self.assertIsNotNone(
        _TE_BRIDGE_RNGS[0],
        "lazy_init draws a params key for TE's softmax_offset, so the bridge needs an Rngs "
        "even when AttentionOp holds none because attention dropout is off.",
    )

  def test_packed_attention_sequence_descriptor_uses_thd_metadata_with_legacy_fallback(self):
    class SequenceDescriptor:
      calls = []
      reject_thd_kwargs = False

      @classmethod
      def from_segment_ids_and_pos(cls, **kwargs):
        cls.calls.append(kwargs)
        if cls.reject_thd_kwargs and "is_thd" in kwargs:
          raise TypeError("older Transformer Engine does not accept THD metadata")
        return kwargs

    # One descriptor per attention call. This used to be two: a second, identical
    # descriptor was built purely to feed a lazy_init of the TE bridge, which was
    # removed once TE's DotProductAttention was confirmed to declare no variables
    # . The fallback behaviour under test is unchanged.
    output, descriptor_calls = self._call_te_attention(SequenceDescriptor)

    self.assertEqual(len(descriptor_calls), 1)
    for call in descriptor_calls:
      self.assertTrue(call["is_thd"])
      self.assertFalse(call["is_segment_ids_reordered"])
    self.assertIs(output, descriptor_calls[0])

    # Legacy TE rejects the THD kwargs, so each descriptor costs two calls: the THD
    # attempt and the fallback.
    SequenceDescriptor.reject_thd_kwargs = True
    output, descriptor_calls = self._call_te_attention(SequenceDescriptor)
    self.assertEqual(len(descriptor_calls), 2)
    self.assertIn("is_thd", descriptor_calls[0])
    self.assertNotIn("is_thd", descriptor_calls[1])
    self.assertIs(output, descriptor_calls[1])

  def test_context_parallel_chunk_attention_rejected(self):
    class SequenceDescriptor:
      pass

    config = types.SimpleNamespace(
        context_sharding="context",
        context_parallel_strategy="all_gather",
        context_parallel_load_balance=False,
        packing=False,
        dataset_type="synthetic",
        max_segments_per_seq=1,
        head_dim=2,
        attention_kernel="cudnn_flash_te",
    )
    mesh = types.SimpleNamespace(shape={"context": 2})
    with self.assertRaisesRegex(ValueError, "Chunk attention"):
      self._call_te_attention(
          SequenceDescriptor,
          config=config,
          mesh=mesh,
          attention_type=AttentionType.CHUNK,
          chunk_attn_window_size=2,
      )

  def test_explicit_shard_mode_uses_auto_axes_and_preserves_auto(self):
    """Wraps TE DotProductAttention in auto_axes only under ShardMode.EXPLICIT."""
    if jax.device_count() < 4:
      self.skipTest(f"needs >= 4 devices, got {jax.device_count()}")

    @jax.tree_util.register_pytree_node_class
    class FakeSequenceDescriptor:
      """Minimal pytree matching TE SequenceDescriptor."""

      def __init__(self, seg_ids, seg_pos):
        self.seg_ids = seg_ids
        self.seg_pos = seg_pos

      def tree_flatten(self):
        return ((self.seg_ids, self.seg_pos), None)

      @classmethod
      def tree_unflatten(cls, aux_data, children):
        del aux_data
        return cls(*children)

      @classmethod
      def from_segment_ids_and_pos(cls, segment_ids, segment_pos=None, **_kwargs):
        return cls(segment_ids, segment_pos)

    @jax.custom_vjp
    def fake_fused_attn(q, k, v):
      # Mirrors TE FusedAttnFwdPrimitive.abstract rank-changing aval.update calls.
      _ = jax.typeof(q).update(shape=(0,), dtype=jnp.float32)
      _ = jax.typeof(q).update(shape=(16,), dtype=jnp.uint8)
      scores = jnp.einsum("bshd,bthd->bhst", q.astype(jnp.float32), k.astype(jnp.float32))
      return jnp.einsum("bhst,bthv->bshv", jax.nn.softmax(scores, axis=-1), v.astype(jnp.float32)).astype(q.dtype)

    def _fwd(q, k, v):
      return fake_fused_attn(q, k, v), (q, k, v)

    def _bwd(res, dy):
      q, k, v = res
      # Mirrors TE FusedAttnBwdPrimitive.abstract rank-changing aval.update calls.
      _ = jax.typeof(q).update(shape=(16,), dtype=jnp.uint8)
      _ = jax.typeof(q).update(shape=(0,), dtype=jnp.float32)
      _, vjp_fn = jax.vjp(
          lambda a, b, c: jnp.einsum(
              "bhst,bthv->bshv",
              jax.nn.softmax(jnp.einsum("bshd,bthd->bhst", a.astype(jnp.float32), b.astype(jnp.float32)), axis=-1),
              c.astype(jnp.float32),
          ).astype(a.dtype),
          q,
          k,
          v,
      )
      return vjp_fn(dy)

    fake_fused_attn.defvjp(_fwd, _bwd)

    class FakeDotProductAttention(nn.Module):
      """Minimal Linen stand-in for TE DotProductAttention."""

      head_dim: int
      num_attention_heads: int
      num_gqa_groups: int
      attn_mask_type: str
      attn_bias_type: str
      attention_dropout: float
      dropout_rng_name: str
      dtype: object
      float32_logits: bool
      qkv_layout: str
      scale_factor: float
      transpose_batch_sequence: bool
      window_size: object
      context_parallel_causal_load_balanced: bool
      context_parallel_axis: str
      context_parallel_strategy: str
      max_segments_per_seq: int
      softmax_type: str

      @nn.compact
      def __call__(self, q, k, v, sequence_descriptor=None):
        del sequence_descriptor
        out = fake_fused_attn(q, k, v)
        if self.softmax_type == "learnable":
          offset = self.param("softmax_offset", nn.initializers.zeros, (1, q.shape[2], 1, 1), jnp.float32)
          out = out + offset.transpose(0, 2, 1, 3).astype(out.dtype)
        if self.attention_dropout > 0.0:
          key = self.make_rng(self.dropout_rng_name)
          keep = jax.random.bernoulli(key, 1.0 - self.attention_dropout, out.shape)
          out = out * keep.astype(out.dtype)
        return out

    transformer_module = types.ModuleType("transformer_engine.jax.flax.transformer")
    transformer_module.DotProductAttention = FakeDotProductAttention
    attention_module = types.ModuleType("transformer_engine.jax.attention")
    attention_module.SequenceDescriptor = FakeSequenceDescriptor
    fake_modules = {
        "transformer_engine": types.ModuleType("transformer_engine"),
        "transformer_engine.jax": types.ModuleType("transformer_engine.jax"),
        "transformer_engine.jax.flax": types.ModuleType("transformer_engine.jax.flax"),
        "transformer_engine.jax.flax.transformer": transformer_module,
        "transformer_engine.jax.attention": attention_module,
    }

    def _make_op(mesh, shard_mode, *, packing=False, head_dim=6, dropout_rate=0.0, rngs=None):
      cfg = types.SimpleNamespace(
          context_sharding="context",
          context_parallel_strategy="ring",
          context_parallel_load_balance=False,
          packing=packing,
          dataset_type="grain" if packing else "synthetic",
          max_segments_per_seq=4 if packing else 1,
          head_dim=head_dim,
          attention_kernel="cudnn_flash_te",
          shard_mode=shard_mode,
          enable_batch_split=False,
          debug_sharding=False,
      )
      return AttentionOp(
          config=cfg,
          mesh=mesh,
          attention_kernel="cudnn_flash_te",
          max_target_length=4,
          num_query_heads=2,
          num_kv_heads=2,
          dtype=jnp.bfloat16,
          dropout_rate=dropout_rate,
          attention_type=AttentionType.MLA,
          rngs=rngs,
      )

    exp_mesh = jax.make_mesh(
        (2, 2, 1),
        ("fsdp", "expert", "context"),
        axis_types=(AxisType.Explicit, AxisType.Explicit, AxisType.Explicit),
        devices=jax.devices()[:4],
    )
    auto_mesh = jax.make_mesh(
        (2, 2, 1),
        ("fsdp", "expert", "context"),
        axis_types=(AxisType.Auto, AxisType.Auto, AxisType.Auto),
        devices=jax.devices()[:4],
    )
    qkv_spec = PartitionSpec(("fsdp", "expert"), None, None, None)
    seg_spec = PartitionSpec(("fsdp", "expert"), None)
    keys = jax.random.split(jax.random.PRNGKey(0), 3)
    q_base = jax.random.normal(keys[0], (4, 4, 2, 6), dtype=jnp.bfloat16)
    k_base = jax.random.normal(keys[1], (4, 4, 2, 6), dtype=jnp.bfloat16)
    v_base = jax.random.normal(keys[2], (4, 4, 2, 4), dtype=jnp.bfloat16)  # MLA-style q_head_dim != v_head_dim.
    seg_base = jnp.ones((4, 4), dtype=jnp.int32)
    pos_base = jnp.broadcast_to(jnp.arange(4, dtype=jnp.int32)[None, :], (4, 4))

    with mock.patch.dict(sys.modules, fake_modules):
      # AUTO mode must not invoke auto_axes.
      with (
          jax.set_mesh(auto_mesh),
          mock.patch.object(jax.sharding, "auto_axes", side_effect=AssertionError("unexpected auto_axes in AUTO mode")),
      ):
        op_auto = _make_op(auto_mesh, ShardMode.AUTO)
        qa = jax.device_put(q_base, NamedSharding(auto_mesh, qkv_spec))
        ka = jax.device_put(k_base, NamedSharding(auto_mesh, qkv_spec))
        va = jax.device_put(v_base, NamedSharding(auto_mesh, qkv_spec))
        (_, (out_auto,)), grads_auto = jax.jit(
            jax.value_and_grad(
                lambda q_, k_, v_: (
                    jnp.sum((y := op_auto.cudnn_flash_attention(q_, k_, v_, None, None)).astype(jnp.float32)),
                    (y,),
                ),
                argnums=(0, 1, 2),
                has_aux=True,
            )
        )(qa, ka, va)

      # EXPLICIT mode: synthetic (array mask), packed (SequenceDescriptor pytree), and sinks + dropout.
      with jax.set_mesh(exp_mesh):
        qe = jax.device_put(q_base, NamedSharding(exp_mesh, qkv_spec))
        ke = jax.device_put(k_base, NamedSharding(exp_mesh, qkv_spec))
        ve = jax.device_put(v_base, NamedSharding(exp_mesh, qkv_spec))
        sege = jax.device_put(seg_base, NamedSharding(exp_mesh, seg_spec))
        pose = jax.device_put(pos_base, NamedSharding(exp_mesh, seg_spec))

        for packing in (False, True):
          with self.subTest(packing=packing):
            op_exp = _make_op(exp_mesh, ShardMode.EXPLICIT, packing=packing)
            seen_specs = []

            def _exp_loss(q_, k_, v_, s_, p_, _op=op_exp):
              y = _op.cudnn_flash_attention(q_, k_, v_, s_, p_)
              seen_specs.append(jax.typeof(y).sharding.spec)  # pylint: disable=cell-var-from-loop
              return jnp.sum(y.astype(jnp.float32)), y

            (_, out_exp), grads_exp = jax.jit(jax.value_and_grad(_exp_loss, argnums=(0, 1, 2), has_aux=True))(
                qe, ke, ve, sege if packing else None, pose if packing else None
            )
            self.assertEqual(out_exp.shape, (4, 4, 2, 4))
            self.assertEqual(seen_specs, [qkv_spec])
            self.assertEqual(out_exp.sharding.spec, qkv_spec)
            np.testing.assert_allclose(np.asarray(out_exp, np.float32), np.asarray(out_auto, np.float32), atol=1e-2)
            for ge, ga in zip(grads_exp, grads_auto):
              self.assertEqual(ge.sharding.spec, qkv_spec)
              np.testing.assert_allclose(np.asarray(ge, np.float32), np.asarray(ga, np.float32), atol=1e-2)

        with self.subTest("sinks_and_dropout"):
          sinks = jax.device_put(
              jnp.array([0.1, -0.2], dtype=jnp.float32), NamedSharding(exp_mesh, PartitionSpec("expert"))
          )
          v_same = jax.device_put(k_base, NamedSharding(exp_mesh, qkv_spec))

          @jax.jit
          def _run_sinks(q_, k_, v_, s_):
            def _loss(qi, ki, vi, si):
              rngs = nnx.Rngs(params=0, aqt=1, dropout=2)
              op_s = _make_op(exp_mesh, ShardMode.EXPLICIT, head_dim=6, dropout_rate=0.1, rngs=rngs)
              y = op_s.cudnn_flash_attention(qi, ki, vi, None, None, sinks=si)
              return (
                  jnp.sum(y.astype(jnp.float32)),
                  (rngs.params.count[...], rngs.aqt.count[...], rngs.dropout.count[...]),
              )

            (_, counts), (dq_i, ds_i) = jax.value_and_grad(_loss, argnums=(0, 3), has_aux=True)(q_, k_, v_, s_)
            return dq_i, ds_i, counts

          dq_s, ds, (params_count, aqt_count, dropout_count) = _run_sinks(qe, ke, v_same, sinks)
          self.assertEqual(dq_s.sharding.spec, qkv_spec)
          self.assertEqual(ds.sharding.spec, PartitionSpec("expert"))
          self.assertTrue(bool(jnp.all(jnp.isfinite(ds))))
          self.assertEqual(int(params_count), 1)
          self.assertEqual(int(aqt_count), 1)
          self.assertEqual(int(dropout_count), 0)

        with self.subTest("mixed_manual_explicit"):
          op_mix = _make_op(exp_mesh, ShardMode.EXPLICIT, packing=True)
          mix_seg_spec = PartitionSpec("fsdp", None)
          # (batch=4, seq=4, heads=2, dim=6/4): shard_map makes `fsdp` Manual while `expert` stays Explicit.
          qm = jax.device_put(q_base, NamedSharding(exp_mesh, PartitionSpec("fsdp", None, "expert", None)))
          km = jax.device_put(k_base, NamedSharding(exp_mesh, PartitionSpec("fsdp", None, "expert", None)))
          vm = jax.device_put(v_base, NamedSharding(exp_mesh, PartitionSpec("fsdp", None, "expert", None)))
          segm = jax.device_put(seg_base, NamedSharding(exp_mesh, mix_seg_spec))
          posm = jax.device_put(pos_base, NamedSharding(exp_mesh, mix_seg_spec))
          inner_specs = []

          @functools.partial(
              jax.shard_map,
              mesh=exp_mesh.abstract_mesh,
              axis_names=frozenset({"fsdp"}),
              in_specs=(
                  PartitionSpec("fsdp", None, None, None),
                  PartitionSpec("fsdp", None, None, None),
                  PartitionSpec("fsdp", None, None, None),
                  PartitionSpec("fsdp", None),
                  PartitionSpec("fsdp", None),
              ),
              out_specs=PartitionSpec("fsdp", None, None, None),
              check_vma=False,
          )
          def _partial_smap(ql, kl, vl, segl, posl):
            yl = op_mix.cudnn_flash_attention(ql, kl, vl, segl, posl)
            inner_specs.append(jax.typeof(yl).sharding.spec)
            return yl

          ym = jax.jit(_partial_smap)(qm, km, vm, segm, posm)
          self.assertEqual(inner_specs, [PartitionSpec(None, None, "expert", None)])
          self.assertEqual(ym.sharding.spec, PartitionSpec("fsdp", None, "expert", None))
          np.testing.assert_allclose(np.asarray(ym, np.float32), np.asarray(out_auto, np.float32), atol=1e-2)

  def test_explicit_shard_mode_custom_partitioning_via_aot_compile_step(self):
    """Compiles a TE-style custom_partitioning op via aot_compile_step under an Explicit mesh."""
    if jax.device_count() < 4:
      self.skipTest(f"needs >= 4 devices, got {jax.device_count()}")

    # pylint: disable=import-outside-toplevel
    from jax.experimental.custom_partitioning import SdyShardingRule, custom_partitioning
    from jax.extend import core as jax_core
    from jax.interpreters import mlir
    from maxtext.utils import train_utils

    partition_meshes = []

    def _impl(q, k, v, mask):
      # Extra op inside the callback mirrors TE's `generate_cu_seqlen`, which previously gained an
      # unstripped `Sharding` custom call when compiled under an ambient Explicit abstract mesh.
      lens = jnp.cumsum(jnp.sum(mask, axis=(1, 2, 3, 4), dtype=jnp.int32))
      scores = jnp.einsum("bshd,bthd->bhst", q.astype(jnp.float32), k.astype(jnp.float32))
      out = jnp.einsum("bhst,bthv->bshv", jax.nn.softmax(scores, axis=-1), v.astype(jnp.float32))
      return (out + 0.0 * lens[:, None, None, None]).astype(q.dtype)

    outer_p = jax_core.Primitive("test_te_fused_attn_explicit_wrapper")
    sys.modules["jax._src.dispatch"].prim_requires_devices_during_lowering.add(outer_p)
    self.addCleanup(sys.modules["jax._src.dispatch"].prim_requires_devices_during_lowering.discard, outer_p)
    outer_p.def_impl(_impl)

    def _abstract(q_aval, _k_aval, v_aval, _m_aval):
      _ = q_aval.update(shape=(0,), dtype=jnp.float32)
      return q_aval.update(shape=(*q_aval.shape[:-1], v_aval.shape[-1]), dtype=q_aval.dtype)

    outer_p.def_abstract_eval(_abstract)

    def _partition(_mesh, arg_shapes, result_shape):
      cur = jax.sharding.get_abstract_mesh()
      partition_meshes.append((cur.axis_names, cur.axis_types))
      q_sh = arg_shapes[0].sharding
      m_sh = NamedSharding(q_sh.mesh, PartitionSpec(q_sh.spec[0], None, None, None, None))
      arg_shardings = (q_sh, arg_shapes[1].sharding, arg_shapes[2].sharding, m_sh)
      return _mesh, _impl, q_sh, arg_shardings

    outer_lower = custom_partitioning(_impl)
    outer_lower.def_partition(
        partition=_partition,
        sharding_rule=SdyShardingRule(
            (("b", "s", "h", "d"), ("b", "t", "h", "d"), ("b", "t", "h", "v"), ("b", "w", "x", "y", "z")),
            (("b", "s", "h", "v"),),
        ),
    )
    mlir.register_lowering(outer_p, mlir.lower_fun(outer_lower, multiple_results=False))

    class FakeCpDpa(nn.Module):
      """TE DotProductAttention stub backed by a custom_partitioning primitive."""

      head_dim: int
      num_attention_heads: int
      num_gqa_groups: int
      attn_mask_type: str
      attn_bias_type: str
      attention_dropout: float
      dropout_rng_name: str
      dtype: object
      float32_logits: bool
      qkv_layout: str
      scale_factor: float
      transpose_batch_sequence: bool
      window_size: object
      context_parallel_causal_load_balanced: bool
      context_parallel_axis: str
      context_parallel_strategy: str
      max_segments_per_seq: int
      softmax_type: str

      @nn.compact
      def __call__(self, q, k, v, sequence_descriptor=None):
        return outer_p.bind(q, k, v, sequence_descriptor)

    transformer_module = types.ModuleType("transformer_engine.jax.flax.transformer")
    transformer_module.DotProductAttention = FakeCpDpa
    attention_module = types.ModuleType("transformer_engine.jax.attention")
    attention_module.SequenceDescriptor = object
    fake_modules = {
        "transformer_engine": types.ModuleType("transformer_engine"),
        "transformer_engine.jax": types.ModuleType("transformer_engine.jax"),
        "transformer_engine.jax.flax": types.ModuleType("transformer_engine.jax.flax"),
        "transformer_engine.jax.flax.transformer": transformer_module,
        "transformer_engine.jax.attention": attention_module,
    }

    exp_mesh = jax.make_mesh(
        (2, 2, 1),
        ("fsdp", "expert", "context"),
        axis_types=(AxisType.Explicit, AxisType.Explicit, AxisType.Explicit),
        devices=jax.devices()[:4],
    )
    qkv_spec = PartitionSpec(("fsdp", "expert"), None, None, None)
    qkv_sh = NamedSharding(exp_mesh, qkv_spec)
    cfg = types.SimpleNamespace(
        context_sharding="context",
        context_parallel_strategy="ring",
        context_parallel_load_balance=False,
        packing=False,
        dataset_type="synthetic",
        max_segments_per_seq=1,
        head_dim=6,
        attention_kernel="cudnn_flash_te",
        shard_mode=ShardMode.EXPLICIT,
        enable_batch_split=False,
        debug_sharding=False,
    )
    op = AttentionOp(
        config=cfg,
        mesh=exp_mesh,
        attention_kernel="cudnn_flash_te",
        max_target_length=4,
        num_query_heads=2,
        num_kv_heads=2,
        dtype=jnp.bfloat16,
        attention_type=AttentionType.MLA,
    )
    p_step = jax.jit(lambda q_, k_, v_: op.cudnn_flash_attention(q_, k_, v_, None, None))
    keys = jax.random.split(jax.random.PRNGKey(1), 3)
    for v_dim in (6, 4):
      with self.subTest(v_dim=v_dim):
        partition_meshes.clear()
        q_arr = jax.device_put(jax.random.normal(keys[0], (4, 4, 2, 6), dtype=jnp.bfloat16), qkv_sh)
        k_arr = jax.device_put(jax.random.normal(keys[1], (4, 4, 2, 6), dtype=jnp.bfloat16), qkv_sh)
        v_arr = jax.device_put(jax.random.normal(keys[2], (4, 4, 2, v_dim), dtype=jnp.bfloat16), qkv_sh)
        lower_args = tuple(jax.ShapeDtypeStruct(a.shape, a.dtype, sharding=qkv_sh) for a in (q_arr, k_arr, v_arr))
        with mock.patch.dict(sys.modules, fake_modules), jax.set_mesh(exp_mesh):
          train_utils.aot_compile_step(p_step, lower_args)
          self.assertEqual(len(partition_meshes), 1)
          self.assertEqual(partition_meshes[0][0], exp_mesh.axis_names)
          self.assertEqual(partition_meshes[0][1], (AxisType.Auto,) * 3)
          # Subsequent call with concrete arrays inside set_mesh must hit the compiled cache.
          out = p_step(q_arr, k_arr, v_arr)
          self.assertEqual(len(partition_meshes), 1)
          self.assertEqual(out.shape, (4, 4, 2, v_dim))
          self.assertEqual(out.sharding.spec, qkv_spec)
          self.assertTrue(bool(jnp.all(jnp.isfinite(out))))

  def test_synthetic_packed_uses_thd_layout_when_max_segments_ge_2(self):
    """Synthetic data with packing=True and max_segments_per_seq >= 2 must use THD."""

    class SequenceDescriptor:
      calls = []

      @classmethod
      def from_segment_ids_and_pos(cls, **kwargs):
        cls.calls.append(kwargs)
        return kwargs

    config = types.SimpleNamespace(
        context_sharding="context",
        context_parallel_strategy="ring",
        context_parallel_load_balance=False,
        packing=True,
        dataset_type="synthetic",
        max_segments_per_seq=4,
        head_dim=2,
        attention_kernel="cudnn_flash_te",
    )
    seg_ids = jnp.array([[1, 1, 2, 2]], dtype=jnp.int32)
    output, descriptor_calls = self._call_te_attention(
        SequenceDescriptor,
        config=config,
        decoder_segment_ids=seg_ids,
    )

    self.assertEqual(len(_TE_DPA_KWARGS), 1)
    self.assertEqual(_TE_DPA_KWARGS[0]["qkv_layout"], "THD_THD_THD")
    self.assertEqual(_TE_DPA_KWARGS[0]["max_segments_per_seq"], 4)
    self.assertEqual(len(descriptor_calls), 1)
    self.assertTrue(descriptor_calls[0]["is_thd"])
    self.assertFalse(descriptor_calls[0]["is_segment_ids_reordered"])
    np.testing.assert_array_equal(np.asarray(descriptor_calls[0]["segment_ids"]), np.asarray(seg_ids))
    self.assertIs(output, descriptor_calls[0])

  def test_synthetic_single_segment_or_unpacked_keeps_bshd_layout(self):
    """Single-segment synthetic configs (packing=False or max_segments_per_seq < 2) stay on BSHD."""

    class SequenceDescriptor:
      calls = []

      @classmethod
      def from_segment_ids_and_pos(cls, **kwargs):
        cls.calls.append(kwargs)
        return kwargs

    for packing, max_segs in ((True, -1), (True, 1), (False, 4)):
      with self.subTest(packing=packing, max_segments_per_seq=max_segs):
        config = types.SimpleNamespace(
            context_sharding="context",
            context_parallel_strategy="ring",
            context_parallel_load_balance=False,
            packing=packing,
            dataset_type="synthetic",
            max_segments_per_seq=max_segs,
            head_dim=2,
            attention_kernel="cudnn_flash_te",
            shard_mode="auto",
            debug_sharding=False,
        )
        mesh = Mesh(np.array(jax.devices()[:1]), ("context",))
        output, descriptor_calls = self._call_te_attention(SequenceDescriptor, config=config, mesh=mesh)
        self.assertEqual(len(_TE_DPA_KWARGS), 1)
        self.assertEqual(_TE_DPA_KWARGS[0]["qkv_layout"], "BSHD_BSHD_BSHD")
        self.assertEqual(_TE_DPA_KWARGS[0]["max_segments_per_seq"], 1)
        self.assertEqual(descriptor_calls, [])
        self.assertEqual(output.dtype, jnp.uint8)
        # Single-segment causal mask: column 0 is unmasked (0) for all 4 tokens.
        self.assertEqual(int(jnp.sum(jnp.logical_not(output[0, 0, 0, :, 0]))), 4)

  def test_packed_attention_sinks_dummy_descriptor_matches_prefill_batch_size(self):
    """lazy_init dummy THD SequenceDescriptor matches dummy_query_prefill batch size 1."""

    class SequenceDescriptor:
      calls = []

      @classmethod
      def from_segment_ids_and_pos(cls, **kwargs):
        cls.calls.append(kwargs)
        return kwargs

    config = types.SimpleNamespace(
        context_sharding="context",
        context_parallel_strategy="ring",
        context_parallel_load_balance=False,
        packing=True,
        dataset_type="synthetic",
        max_segments_per_seq=4,
        head_dim=2,
        attention_kernel="cudnn_flash_te",
    )
    self._call_te_attention(
        SequenceDescriptor,
        config=config,
        sinks=jnp.zeros((2,), dtype=jnp.float32),
        batch_size=4,
    )
    self.assertEqual(len(_TE_BRIDGE_LAZY_INITS), 1)
    dummy_desc = _TE_BRIDGE_LAZY_INITS[0]
    self.assertEqual(dummy_desc["segment_ids"].shape, (1, 4))
    self.assertEqual(dummy_desc["segment_pos"].shape, (1, 4))

  def test_packed_thd_defaults_none_segment_positions(self):
    """Packed THD defaults missing segment_positions on non-CP callers and rejects None under ring CP."""

    class SequenceDescriptor:
      calls = []

      @classmethod
      def from_segment_ids_and_pos(cls, **kwargs):
        cls.calls.append(kwargs)
        return kwargs

    config = types.SimpleNamespace(
        context_sharding="context",
        context_parallel_strategy="ring",
        context_parallel_load_balance=False,
        packing=True,
        dataset_type="synthetic",
        max_segments_per_seq=4,
        head_dim=2,
        attention_kernel="cudnn_flash_te",
    )
    seg_ids = jnp.array([[1, 1, 2, 2], [1, 2, 2, 0]], dtype=jnp.int32)
    _, descriptor_calls = self._call_te_attention(
        SequenceDescriptor,
        config=config,
        decoder_segment_ids=seg_ids,
        batch_size=2,
        pass_segment_positions=False,
    )
    self.assertEqual(len(_TE_DPA_KWARGS), 1)
    self.assertEqual(_TE_DPA_KWARGS[0]["qkv_layout"], "THD_THD_THD")
    self.assertEqual(len(descriptor_calls), 1)
    expected_pos = np.array([[0, 1, 2, 3], [0, 1, 2, 3]], dtype=np.int32)
    np.testing.assert_array_equal(np.asarray(descriptor_calls[0]["segment_pos"]), expected_pos)

    cp_config = types.SimpleNamespace(**{**vars(config), "context_parallel_load_balance": True})
    cp_mesh = types.SimpleNamespace(shape={"context": 2})
    with self.assertRaisesRegex(ValueError, "segment_positions is required"):
      self._call_te_attention(
          SequenceDescriptor,
          config=cp_config,
          mesh=cp_mesh,
          decoder_segment_ids=seg_ids,
          batch_size=2,
          pass_segment_positions=False,
      )


class CudnnFlashJaxTrainingTest(unittest.TestCase):

  @classmethod
  def setUpClass(cls):
    super().setUpClass()
    cls._base_cfg = pyconfig.initialize(
        [sys.argv[0], get_test_config_path()],
        hardware="cpu",
        per_device_batch_size=1,
        ici_fsdp_parallelism=1,
        max_target_length=8,
        packing=True,
        max_segments_per_seq=4,
        base_num_query_heads=2,
        base_num_kv_heads=2,
        head_dim=4,
        skip_jax_distributed_system=True,
    )
    cls._mesh = Mesh(np.array(jax.devices()[:1]), ("data",))

  def _make_attention_op(
      self,
      *,
      attention_type=AttentionType.GLOBAL,
      packing=True,
      max_segments_per_seq=4,
      dataset_type="grain",
      mesh=None,
  ):
    """Builds a configured AttentionOp instance for cuDNN tests."""
    config = self._base_cfg.replace(
        packing=packing,
        max_segments_per_seq=max_segments_per_seq,
        dataset_type=dataset_type,
    )
    return AttentionOp(
        config=config,
        mesh=self._mesh if mesh is None else mesh,
        attention_kernel="cudnn_flash_jax",
        max_target_length=8,
        num_query_heads=2,
        num_kv_heads=2,
        attention_type=attention_type,
    )

  _CUDNN_MOD = "jax._src.cudnn.fused_attention_stablehlo"

  def _mock_fused_attention_module(self, captured, *, is_hopper=True):
    """Creates a mocked cuDNN fused-attention module recording call kwargs."""
    fused_attention_module = types.ModuleType(self._CUDNN_MOD)
    fused_attention_module.MaskType = types.SimpleNamespace(
        NO_MASK="no_mask",
        PADDING="padding",
        CAUSAL="causal",
        PADDING_CAUSAL="padding_causal",
    )
    fused_attention_module.check_compute_capability = lambda _: is_hopper

    def mock_dot_product_attention(query, key, value, **kwargs):
      captured["query_shape"] = query.shape
      captured["key_shape"] = key.shape
      captured["value_shape"] = value.shape
      captured["kwargs"] = kwargs
      lse = jnp.zeros(
          (query.shape[0], query.shape[2], query.shape[1]),
          dtype=jnp.float32,
      )
      return jnp.zeros_like(query), lse

    fused_attention_module.dot_product_attention = mock_dot_product_attention
    return fused_attention_module

  def test_packed_training_segments_and_padding(self):
    query = jnp.ones((3, 8, 2, 4), dtype=jnp.bfloat16)
    key = jnp.ones((3, 8, 2, 4), dtype=jnp.bfloat16)
    value = jnp.ones((3, 8, 2, 4), dtype=jnp.bfloat16)
    # Row 0: 2 segments + trailing 0s;
    # row 1: leading/interior 0s + trailing -1; row 2: all padding.
    decoder_segment_ids = jnp.array(
        [
            [1, 1, 1, 2, 2, 0, 0, 0],
            [0, 1, 1, 0, 2, 2, 2, -1],
            [0, 0, 0, 0, 0, 0, 0, 0],
        ],
        dtype=jnp.int32,
    )

    assert_eq = np.testing.assert_array_equal
    expected_seqlens = np.array(
        [
            [3, 2, -1, -1],
            [2, 3, -1, -1],
            [-1, -1, -1, -1],
        ],
        dtype=np.int32,
    )
    expected_offsets = np.array(
        [
            [0, 3, -1, -1, -1],
            [1, 4, -1, -1, -1],
            [-1, -1, -1, -1, -1],
        ],
        dtype=np.int32,
    )
    jit_seqlens, jit_offsets = jax.jit(
        _extract_cudnn_packed_seqlens_and_offsets,
        static_argnums=(1,),
    )(decoder_segment_ids, 4)
    assert_eq(np.asarray(jit_seqlens), expected_seqlens)
    assert_eq(np.asarray(jit_offsets), expected_offsets)

    for attn_type, expected_mask in (
        (AttentionType.GLOBAL, "padding_causal"),
        (AttentionType.FULL, "padding"),
    ):
      for mode in (MODEL_MODE_TRAIN, MODEL_MODE_PREFILL):
        with self.subTest(attention_type=attn_type, model_mode=mode):
          captured = {}
          attn = self._make_attention_op(attention_type=attn_type, packing=True, max_segments_per_seq=4)
          fused_mod = self._mock_fused_attention_module(captured)

          def _run(q, k, v, s, fn=attn.cudnn_jax_flash_attention, m=mode):
            return fn(q, k, v, s, model_mode=m)

          with mock.patch.dict(sys.modules, {self._CUDNN_MOD: fused_mod}):
            out_eager, _ = _run(query, key, value, decoder_segment_ids)
            kwargs = dict(captured["kwargs"])
            out_jit, _ = jax.jit(_run)(query, key, value, decoder_segment_ids)

          np.testing.assert_allclose(np.asarray(out_jit), np.asarray(out_eager))
          self.assertEqual(kwargs["mask_type"], expected_mask)

          for key_name in ("q_seqlen", "kv_seqlen"):
            self.assertEqual(kwargs[key_name].shape, (3, 4))
            self.assertEqual(kwargs[key_name].dtype, jnp.int32)
            assert_eq(np.asarray(kwargs[key_name]), expected_seqlens)
          for key_name in ("q_offsets", "kv_offsets"):
            self.assertEqual(kwargs[key_name].shape, (3, 5))
            self.assertEqual(kwargs[key_name].dtype, jnp.int32)
            assert_eq(np.asarray(kwargs[key_name]), expected_offsets)
            # JAX's _fix_seqlen_offsets shifts non-negative entries across batch,
            # so valid counts must match and trailing offset col must be -1.
            np.testing.assert_array_equal(
                np.sum(np.asarray(kwargs[key_name]) >= 0, axis=-1),
                np.sum(np.asarray(kwargs["q_seqlen"]) >= 0, axis=-1),
            )
            np.testing.assert_array_equal(
                np.asarray(kwargs[key_name])[:, -1],
                np.full((3,), -1, dtype=np.int32),
            )

  def test_unpacked_and_single_segment_trailing_padding(self):
    query = jnp.ones((2, 5, 2, 4), dtype=jnp.bfloat16)
    key = jnp.ones((2, 5, 2, 4), dtype=jnp.bfloat16)
    value = jnp.ones((2, 5, 2, 4), dtype=jnp.bfloat16)

    train_kw = {"model_mode": MODEL_MODE_TRAIN}
    for attn_type, expected_unpacked, expected_padded in (
        (AttentionType.GLOBAL, "causal", "padding_causal"),
        (AttentionType.FULL, "no_mask", "padding"),
    ):
      attn_kw = {
          "attention_type": attn_type,
          "packing": False,
          "max_segments_per_seq": -1,
      }
      attn = self._make_attention_op(**attn_kw)
      captured = {}
      fused_mod = self._mock_fused_attention_module(captured)
      with mock.patch.dict(sys.modules, {self._CUDNN_MOD: fused_mod}):
        attn.cudnn_jax_flash_attention(query, key, value, None, **train_kw)
        self.assertEqual(captured["kwargs"]["mask_type"], expected_unpacked)
        self.assertNotIn("q_seqlen", captured["kwargs"])
        self.assertNotIn("q_offsets", captured["kwargs"])

        captured.clear()
        seg_rows = [[1, 1, 1, 0, 0], [1, 1, -1, -1, -1]]
        seg_ids = jnp.array(seg_rows, dtype=jnp.int32)
        attn.cudnn_jax_flash_attention(query, key, value, seg_ids, **train_kw)
        self.assertEqual(captured["kwargs"]["mask_type"], expected_padded)
        self.assertNotIn("q_offsets", captured["kwargs"])
        self.assertNotIn("kv_offsets", captured["kwargs"])
        for key_name in ("q_seqlen", "kv_seqlen"):
          self.assertEqual(captured["kwargs"][key_name].dtype, jnp.int32)
          np.testing.assert_array_equal(
              np.asarray(captured["kwargs"][key_name]),
              np.array([3, 2], dtype=np.int32),
          )

    # Broadcasts (1, T) segment ids to query batch size.
    captured = {}
    fused_mod = self._mock_fused_attention_module(captured)
    attention = self._make_attention_op(packing=False, max_segments_per_seq=1)
    with mock.patch.dict(sys.modules, {self._CUDNN_MOD: fused_mod}):
      attention.cudnn_jax_flash_attention(
          query,
          key,
          value,
          jnp.array([[1, 1, 1, 1, 0]], dtype=jnp.int32),
          model_mode=MODEL_MODE_TRAIN,
      )
    np.testing.assert_array_equal(
        np.asarray(captured["kwargs"]["q_seqlen"]),
        np.array([4, 4], dtype=np.int32),
    )

  def test_large_packed_training_requires_max_segments_unless_synthetic(self):
    query = jnp.ones((1, 512, 2, 4), dtype=jnp.bfloat16)
    seg_ids = jnp.ones((1, 512), dtype=jnp.int32)
    qkv = (query, query, query)
    train_kw = {"model_mode": MODEL_MODE_TRAIN}
    grain_kw = {
        "packing": True,
        "max_segments_per_seq": -1,
        "dataset_type": "grain",
    }
    grain_attn = self._make_attention_op(**grain_kw)
    fused_mod = self._mock_fused_attention_module({})
    with mock.patch.dict(sys.modules, {self._CUDNN_MOD: fused_mod}):
      with self.assertRaisesRegex(ValueError, "max_segments_per_seq"):
        grain_attn.cudnn_jax_flash_attention(*qkv, seg_ids, **train_kw)

    captured = {}
    synth_kw = {
        "packing": True,
        "max_segments_per_seq": -1,
        "dataset_type": "synthetic",
    }
    synthetic_attn = self._make_attention_op(**synth_kw)
    fused_mod = self._mock_fused_attention_module(captured)
    with mock.patch.dict(sys.modules, {self._CUDNN_MOD: fused_mod}):
      synthetic_attn.cudnn_jax_flash_attention(*qkv, seg_ids, **train_kw)
    self.assertEqual(captured["kwargs"]["mask_type"], "padding_causal")
    self.assertEqual(captured["kwargs"]["q_seqlen"].shape, (1,))
    self.assertNotIn("q_offsets", captured["kwargs"])

  def test_apply_attention_dispatch_and_pre_hopper_fallback_isolation(self):
    cfg = pyconfig.initialize(
        [sys.argv[0], get_test_config_path()],
        hardware="cpu",
        per_device_batch_size=1,
        ici_fsdp_parallelism=1,
        max_target_length=8,
        packing=True,
        max_segments_per_seq=4,
        base_num_query_heads=2,
        base_num_kv_heads=2,
        head_dim=4,
        skip_jax_distributed_system=True,
    )
    mesh = Mesh(np.array(jax.devices()[:1]), ("data",))
    cudnn_op = AttentionOp(
        config=cfg,
        mesh=mesh,
        attention_kernel="cudnn_flash_jax",
        max_target_length=8,
        num_query_heads=2,
        num_kv_heads=2,
    )
    dot_op = AttentionOp(
        config=cfg,
        mesh=mesh,
        attention_kernel="dot_product",
        max_target_length=8,
        num_query_heads=2,
        num_kv_heads=2,
    )

    k1, k2, k3 = jax.random.split(jax.random.key(0), 3)
    query = jax.random.normal(k1, (1, 8, 2, 4), dtype=jnp.float32)
    key = jax.random.normal(k2, (1, 8, 2, 4), dtype=jnp.float32)
    value = jax.random.normal(k3, (1, 8, 2, 4), dtype=jnp.float32)
    decoder_segment_ids = jnp.array([[1, 1, 1, 2, 2, 2, 0, 0]], dtype=jnp.int32)

    # Hopper+: routes to cudnn_jax_flash_attention with packed offsets/seqlens.
    captured = {}
    hopper_mod = self._mock_fused_attention_module(captured, is_hopper=True)
    with mock.patch.dict(sys.modules, {self._CUDNN_MOD: hopper_mod}):
      cudnn_op.apply_attention(
          query,
          key,
          value,
          decoder_segment_ids=decoder_segment_ids,
          segment_positions=None,
          lengths=None,
          model_mode=MODEL_MODE_TRAIN,
      )
    self.assertIn("q_offsets", captured["kwargs"])
    self.assertEqual(captured["kwargs"]["mask_type"], "padding_causal")

    # Pre-Hopper (< sm90): warns and falls back to dot with no leak.
    ampere_captured = {}
    mock_mod = self._mock_fused_attention_module
    ampere_mod = mock_mod(ampere_captured, is_hopper=False)
    with mock.patch.dict(sys.modules, {self._CUDNN_MOD: ampere_mod}):
      with self.assertWarnsRegex(RuntimeWarning, "Hopper"):
        out_cudnn, _, _ = cudnn_op.apply_attention(
            query,
            key,
            value,
            decoder_segment_ids=decoder_segment_ids,
            segment_positions=None,
            lengths=None,
            model_mode=MODEL_MODE_TRAIN,
        )
      self.assertEqual(ampere_captured, {})

      out_ref, _, _ = dot_op.apply_attention(
          query,
          key,
          value,
          decoder_segment_ids=decoder_segment_ids,
          segment_positions=None,
          lengths=None,
          model_mode=MODEL_MODE_TRAIN,
      )
      tol = {"rtol": 1e-6, "atol": 1e-6}
      assert_close = np.testing.assert_allclose
      assert_close(np.asarray(out_cudnn), np.asarray(out_ref), **tol)

      # Perturb seg 1 KV & padding KV; seg 2 outputs (3..5) stay identical.
      key_perturbed = key.at[:, :3].add(10.0).at[:, 6:].add(10.0)
      value_perturbed = value.at[:, :3].add(10.0).at[:, 6:].add(10.0)
      with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        out_perturbed, _, _ = cudnn_op.apply_attention(
            query,
            key_perturbed,
            value_perturbed,
            decoder_segment_ids=decoder_segment_ids,
            segment_positions=None,
            lengths=None,
            model_mode=MODEL_MODE_TRAIN,
        )
      got_seg2 = np.asarray(out_cudnn[:, 3:6])
      ref_seg2 = np.asarray(out_perturbed[:, 3:6])
      np.testing.assert_array_equal(got_seg2, ref_seg2)

      # Verify LOCAL_SLIDING fallback and BLOCK_DIFFUSION ValueError.
      sliding_op = AttentionOp(
          config=cfg,
          mesh=mesh,
          attention_kernel="cudnn_flash_jax",
          max_target_length=8,
          num_query_heads=2,
          num_kv_heads=2,
          attention_type=AttentionType.LOCAL_SLIDING,
          sliding_window_size=2,
      )
      with self.assertWarnsRegex(RuntimeWarning, "local_sliding"):
        sliding_op.apply_attention(
            query,
            key,
            value,
            decoder_segment_ids=decoder_segment_ids,
            segment_positions=None,
            lengths=None,
            model_mode=MODEL_MODE_TRAIN,
        )

      block_err = "Block-diffusion attention is supported only"
      with self.assertRaisesRegex(ValueError, block_err):
        AttentionOp(
            config=cfg,
            mesh=mesh,
            attention_kernel="cudnn_flash_jax",
            max_target_length=8,
            num_query_heads=2,
            num_kv_heads=2,
            attention_type=AttentionType.BLOCK_DIFFUSION,
        )

  def test_pre_hopper_large_packed_and_unpacked_dispatch(self):
    base_cfg = pyconfig.initialize(
        [sys.argv[0], get_test_config_path()],
        hardware="cpu",
        per_device_batch_size=1,
        ici_fsdp_parallelism=1,
        max_target_length=512,
        packing=True,
        max_segments_per_seq=-1,
        base_num_query_heads=2,
        base_num_kv_heads=2,
        head_dim=4,
        skip_jax_distributed_system=True,
    )
    grain_cfg = base_cfg.replace(dataset_type="grain")
    unpacked_cfg = base_cfg.replace(packing=False, dataset_type="grain")
    mesh = Mesh(np.array(jax.devices()[:1]), ("data",))

    k1, k2, k3 = jax.random.split(jax.random.key(1), 3)
    query = jax.random.normal(k1, (1, 512, 2, 4), dtype=jnp.float32)
    key = jax.random.normal(k2, (1, 512, 2, 4), dtype=jnp.float32)
    value = jax.random.normal(k3, (1, 512, 2, 4), dtype=jnp.float32)
    seg_ids = jnp.concatenate(
        [
            jnp.ones((1, 200), dtype=jnp.int32),
            jnp.full((1, 200), 2, dtype=jnp.int32),
            jnp.zeros((1, 112), dtype=jnp.int32),
        ],
        axis=1,
    )

    cudnn_op = AttentionOp(
        config=grain_cfg,
        mesh=mesh,
        attention_kernel="cudnn_flash_jax",
        max_target_length=512,
        num_query_heads=2,
        num_kv_heads=2,
    )
    dot_op = AttentionOp(
        config=grain_cfg,
        mesh=mesh,
        attention_kernel="dot_product",
        max_target_length=512,
        num_query_heads=2,
        num_kv_heads=2,
    )

    # Pre-Hopper with seq_len=512, packing=True, max_segments_per_seq=-1:
    # falls back with RuntimeWarning instead of raising ValueError.
    ampere_captured = {}
    mock_mod = self._mock_fused_attention_module
    ampere_mod = mock_mod(ampere_captured, is_hopper=False)
    with mock.patch.dict(sys.modules, {self._CUDNN_MOD: ampere_mod}):
      with self.assertWarnsRegex(RuntimeWarning, "Hopper"):
        out_cudnn, _, _ = cudnn_op.apply_attention(
            query,
            key,
            value,
            decoder_segment_ids=seg_ids,
            segment_positions=None,
            lengths=None,
            model_mode=MODEL_MODE_TRAIN,
        )
      self.assertEqual(ampere_captured, {})
      out_ref, _, _ = dot_op.apply_attention(
          query,
          key,
          value,
          decoder_segment_ids=seg_ids,
          segment_positions=None,
          lengths=None,
          model_mode=MODEL_MODE_TRAIN,
      )
      tol = {"rtol": 1e-6, "atol": 1e-6}
      assert_close = np.testing.assert_allclose
      assert_close(np.asarray(out_cudnn), np.asarray(out_ref), **tol)

    # Hopper+ with same unresolved packed config still raises ValueError.
    hopper_mod = self._mock_fused_attention_module({}, is_hopper=True)
    with mock.patch.dict(sys.modules, {self._CUDNN_MOD: hopper_mod}):
      with self.assertRaisesRegex(ValueError, "max_segments_per_seq"):
        cudnn_op.apply_attention(
            query,
            key,
            value,
            decoder_segment_ids=seg_ids,
            segment_positions=None,
            lengths=None,
            model_mode=MODEL_MODE_TRAIN,
        )

    # Pre-Hopper with packing=False stays on cuDNN using rank-1 seqlens.
    unpacked_op = AttentionOp(
        config=unpacked_cfg,
        mesh=mesh,
        attention_kernel="cudnn_flash_jax",
        max_target_length=512,
        num_query_heads=2,
        num_kv_heads=2,
    )
    unpacked_captured = {}
    ampere_mod = mock_mod(unpacked_captured, is_hopper=False)
    single_seg = jnp.concatenate(
        [
            jnp.ones((1, 400), dtype=jnp.int32),
            jnp.zeros((1, 112), dtype=jnp.int32),
        ],
        axis=1,
    )
    with mock.patch.dict(sys.modules, {self._CUDNN_MOD: ampere_mod}):
      unpacked_op.apply_attention(
          query,
          key,
          value,
          decoder_segment_ids=single_seg,
          segment_positions=None,
          lengths=None,
          model_mode=MODEL_MODE_TRAIN,
      )
    self.assertEqual(unpacked_captured["kwargs"]["mask_type"], "padding_causal")
    self.assertNotIn("q_offsets", unpacked_captured["kwargs"])
    np.testing.assert_array_equal(
        np.asarray(unpacked_captured["kwargs"]["q_seqlen"]),
        np.array([400], dtype=np.int32),
    )

  def test_short_synthetic_uses_rank1_seqlens_without_pre_hopper_fallback(self):
    query = jnp.ones((2, 8, 2, 4), dtype=jnp.bfloat16)
    seg_ids = jnp.ones((2, 8), dtype=jnp.int32)
    attn = self._make_attention_op(packing=True, max_segments_per_seq=-1, dataset_type="synthetic")

    for is_hopper in (True, False):
      with self.subTest(is_hopper=is_hopper):
        captured = {}
        fused_mod = self._mock_fused_attention_module(captured, is_hopper=is_hopper)
        with mock.patch.dict(sys.modules, {self._CUDNN_MOD: fused_mod}), warnings.catch_warnings(record=True) as caught:
          warnings.simplefilter("always", RuntimeWarning)
          attn.apply_attention(
              query,
              query,
              query,
              decoder_segment_ids=seg_ids,
              segment_positions=None,
              lengths=None,
              model_mode=MODEL_MODE_TRAIN,
          )
        runtime_warns = [w for w in caught if issubclass(w.category, RuntimeWarning)]
        self.assertEqual(runtime_warns, [])
        self.assertEqual(captured["kwargs"]["mask_type"], "padding_causal")
        self.assertNotIn("q_offsets", captured["kwargs"])
        self.assertNotIn("kv_offsets", captured["kwargs"])
        np.testing.assert_array_equal(
            np.asarray(captured["kwargs"]["q_seqlen"]),
            np.array([8, 8], dtype=jnp.int32),
        )

  @pytest.mark.gpu_only
  def test_gpu_packed_and_padded_forward_grad_parity(self):
    if not jax.local_devices() or jax.local_devices()[0].platform != "gpu":
      self.skipTest("Requires GPU")

    head_dim = 64
    seq_len = 16
    base_cfg = pyconfig.initialize(
        [sys.argv[0], get_test_config_path()],
        hardware="gpu",
        per_device_batch_size=2,
        ici_fsdp_parallelism=1,
        max_target_length=seq_len,
        packing=True,
        max_segments_per_seq=4,
        base_num_query_heads=2,
        base_num_kv_heads=2,
        head_dim=head_dim,
        dtype="bfloat16",
        float32_logits=True,
        skip_jax_distributed_system=True,
    )
    mesh = Mesh(np.array(jax.devices()[:1]), ("data",))

    k1, k2, k3, k4 = jax.random.split(jax.random.key(7), 4)
    scale = 1.0 / math.sqrt(head_dim)
    query = (jax.random.normal(k1, (2, seq_len, 2, head_dim), dtype=jnp.float32) * scale).astype(jnp.bfloat16)
    key = jax.random.normal(k2, (2, seq_len, 2, head_dim), dtype=jnp.float32).astype(jnp.bfloat16)
    value = jax.random.normal(k3, (2, seq_len, 2, head_dim), dtype=jnp.float32).astype(jnp.bfloat16)
    cotangent = jax.random.normal(k4, (2, seq_len, 2, head_dim), dtype=jnp.float32) * scale

    single_seg = jnp.array(
        [
            [1] * 12 + [0] * 4,
            [1] * 9 + [0] * 7,
        ],
        dtype=jnp.int32,
    )
    packed_seg = jnp.array(
        [
            [1, 1, 1, 1, 0, 2, 2, 2, 2, 2, 0, 0, 0, 0, 0, 0],
            [1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 0, 0, 0, 0, 0],
        ],
        dtype=jnp.int32,
    )
    is_hopper = _cudnn_supports_packed_layout()

    cases = (
        ("unpacked_global", AttentionType.GLOBAL, False, -1, single_seg, False),
        ("unpacked_full", AttentionType.FULL, False, -1, single_seg, False),
        ("packed_global", AttentionType.GLOBAL, True, 4, packed_seg, not is_hopper),
        ("packed_full", AttentionType.FULL, True, 4, packed_seg, not is_hopper),
    )
    for name, attn_type, packing, max_segs, seg_ids, expect_fallback in cases:
      with self.subTest(case=name):
        cfg = base_cfg.replace(packing=packing, max_segments_per_seq=max_segs, dataset_type="grain")
        cudnn_op = AttentionOp(
            config=cfg,
            mesh=mesh,
            attention_kernel="cudnn_flash_jax",
            max_target_length=seq_len,
            num_query_heads=2,
            num_kv_heads=2,
            dtype=jnp.bfloat16,
            float32_logits=True,
            attention_type=attn_type,
        )
        dot_op = AttentionOp(
            config=cfg,
            mesh=mesh,
            attention_kernel="dot_product",
            max_target_length=seq_len,
            num_query_heads=2,
            num_kv_heads=2,
            dtype=jnp.float32,
            float32_qk_product=True,
            float32_logits=True,
            attention_type=attn_type,
        )
        valid_mask = (seg_ids > 0)[:, :, None, None]

        def _make_fwd_bwd(op, s=seg_ids, m=valid_mask):
          def _loss_and_out(q, k, v):
            out = op(
                q,
                k,
                v,
                decoder_segment_ids=s,
                inputs_positions=None,
                model_mode=MODEL_MODE_TRAIN,
            )
            masked_out = jnp.where(m, out, 0)
            loss = jnp.sum(masked_out.astype(jnp.float32) * cotangent)
            return loss, masked_out

          return jax.jit(jax.value_and_grad(_loss_and_out, argnums=(0, 1, 2), has_aux=True))

        with jax.set_mesh(mesh), nn_partitioning.axis_rules(cfg.logical_axis_rules):
          if expect_fallback:
            with self.assertWarnsRegex(RuntimeWarning, "Hopper"):
              (_, out_cudnn), grads_cudnn = _make_fwd_bwd(cudnn_op)(query, key, value)
          else:
            with warnings.catch_warnings(record=True) as caught:
              warnings.simplefilter("always", RuntimeWarning)
              (_, out_cudnn), grads_cudnn = _make_fwd_bwd(cudnn_op)(query, key, value)
            runtime_warns = [w for w in caught if issubclass(w.category, RuntimeWarning)]
            self.assertEqual(runtime_warns, [])

          (_, out_ref), grads_ref = _make_fwd_bwd(dot_op)(
              query.astype(jnp.float32),
              key.astype(jnp.float32),
              value.astype(jnp.float32),
          )

        np.testing.assert_allclose(
            np.asarray(out_cudnn, np.float32),
            np.asarray(out_ref, np.float32),
            rtol=2e-2,
            atol=2e-2,
        )
        for grad_name, g_cudnn, g_ref in zip(("dq", "dk", "dv"), grads_cudnn, grads_ref):
          np.testing.assert_allclose(
              np.asarray(jnp.where(valid_mask, g_cudnn, 0), np.float32),
              np.asarray(jnp.where(valid_mask, g_ref, 0), np.float32),
              rtol=2e-2,
              atol=2e-2,
              err_msg=f"{name}: {grad_name} mismatch",
          )


class CudnnFlashJaxInferenceTest(unittest.TestCase):

  def _make_attention_op(self):
    config = types.SimpleNamespace(ici_context_autoregressive_parallelism=0)
    mesh = types.SimpleNamespace()
    return AttentionOp(
        config=config,
        mesh=mesh,
        attention_kernel="cudnn_flash_jax",
        max_target_length=128,
        num_query_heads=2,
        num_kv_heads=2,
    )

  def test_align_qkv_broadcasts_kv_batch(self):
    attention = self._make_attention_op()
    query = jnp.ones((8, 1, 2, 64))
    key = jnp.ones((1, 4, 2, 64))
    value = jnp.ones((1, 4, 2, 64))
    with mock.patch("jax.lax.with_sharding_constraint", side_effect=lambda x, _: x):
      # pylint: disable=protected-access
      _, aligned_key, aligned_value = attention._align_qkv_for_cudnn_flash(query, key, value)
    self.assertEqual(aligned_key.shape[0], 8)
    self.assertEqual(aligned_value.shape[0], 8)

  def test_align_qkv_raises_on_invalid_batch(self):
    attention = self._make_attention_op()
    query = jnp.ones((8, 1, 2, 64))
    key = jnp.ones((2, 4, 2, 64))
    value = jnp.ones((2, 4, 2, 64))
    with self.assertRaises(ValueError):
      # pylint: disable=protected-access
      attention._align_qkv_for_cudnn_flash(query, key, value)

  def test_cudnn_jax_flash_attention_broadcasts_ar_lengths(self):
    attention = self._make_attention_op()
    query = jnp.zeros((8, 1, 2, 64))
    key = jnp.zeros((8, 4, 2, 64))
    value = jnp.zeros((8, 4, 2, 64))
    decoder_segment_ids = jnp.ones((1, 4))
    mock_dot_product_attention = mock.Mock(return_value=(jnp.zeros((8, 1, 2, 64)), jnp.zeros((8, 2))))
    fused_attention_module = types.ModuleType("jax._src.cudnn.fused_attention_stablehlo")
    fused_attention_module.dot_product_attention = mock_dot_product_attention
    fused_attention_module.MaskType = types.SimpleNamespace(PADDING="padding", CAUSAL="causal")
    with mock.patch.dict(
        sys.modules,
        {"jax._src.cudnn.fused_attention_stablehlo": fused_attention_module},
    ):
      attention.cudnn_jax_flash_attention(
          query,
          key,
          value,
          decoder_segment_ids,
          model_mode=MODEL_MODE_AUTOREGRESSIVE,
      )
    q_seqlen = mock_dot_product_attention.call_args.kwargs["q_seqlen"]
    kv_seqlen = mock_dot_product_attention.call_args.kwargs["kv_seqlen"]
    self.assertEqual(q_seqlen.shape, (8,))
    self.assertEqual(kv_seqlen.shape, (8,))

  def test_cudnn_jax_flash_attention_ar_lengths_sharding(self):
    devices = jax.devices()
    mesh_size = min(4, len(devices))
    cfg = pyconfig.initialize(
        [sys.argv[0], get_test_config_path()],
        hardware="cpu",
        per_device_batch_size=2,
        ici_data_parallelism=mesh_size,
        ici_fsdp_parallelism=1,
        max_target_length=8,
        base_num_query_heads=2,
        base_num_kv_heads=2,
        head_dim=4,
        skip_jax_distributed_system=True,
    )
    mesh = Mesh(np.array(devices[:mesh_size]), ("data",))
    attention = AttentionOp(
        config=cfg,
        mesh=mesh,
        attention_kernel="cudnn_flash_jax",
        max_target_length=8,
        num_query_heads=2,
        num_kv_heads=2,
    )
    batch = 2 * mesh_size
    query = jnp.zeros((batch, 1, 2, 4), dtype=jnp.bfloat16)
    key = jnp.zeros((batch, 4, 2, 4), dtype=jnp.bfloat16)
    value = jnp.zeros((batch, 4, 2, 4), dtype=jnp.bfloat16)

    for seg_ids, expected_val in (
        (None, 4),
        (jnp.array([[1, 1, 1, 0]], dtype=jnp.int32), 3),
    ):
      with self.subTest(decoder_segment_ids=seg_ids is not None):
        mock_dot_product_attention = mock.Mock(return_value=(jnp.zeros_like(query), jnp.zeros((batch, 2, 1))))
        fused_attention_module = types.ModuleType("jax._src.cudnn.fused_attention_stablehlo")
        fused_attention_module.dot_product_attention = mock_dot_product_attention
        fused_attention_module.MaskType = types.SimpleNamespace(PADDING="padding", CAUSAL="causal")
        # pylint: disable=protected-access
        with (
            jax.set_mesh(mesh),
            nn_partitioning.axis_rules(cfg.logical_axis_rules),
            mock.patch.dict(sys.modules, {"jax._src.cudnn.fused_attention_stablehlo": fused_attention_module}),
            mock.patch.object(attention, "_maybe_shard_with_pspec", wraps=attention._maybe_shard_with_pspec) as shard_spy,
        ):
          attention.cudnn_jax_flash_attention(
              query,
              key,
              value,
              seg_ids,
              model_mode=MODEL_MODE_AUTOREGRESSIVE,
          )
        shard_spy.assert_called_once()
        _, passed_pspec = shard_spy.call_args.args
        self.assertEqual(passed_pspec, PartitionSpec(("data",)))
        q_seqlen = mock_dot_product_attention.call_args.kwargs["q_seqlen"]
        np.testing.assert_array_equal(np.asarray(q_seqlen), np.full((batch,), expected_val, dtype=np.int32))

  def test_cudnn_flash_full_attention_type_handling(self):
    gpu_device = types.SimpleNamespace(platform="gpu")
    gpu_mesh = types.SimpleNamespace(devices=np.array([gpu_device]), shape={"context": 1})
    config = types.SimpleNamespace(
        attention_type="full",
        context_sharding="context",
        ulysses_context_sharding="context_usp_ulysses",
        context_parallel_strategy="all_gather",
        local_context_parallel_strategy="",
        ici_context_autoregressive_parallelism=0,
    )
    dummy_qkv = jnp.zeros((1, 4, 2, 64))
    te_op = AttentionOp(
        config=config,
        mesh=gpu_mesh,
        attention_kernel="cudnn_flash_te",
        max_target_length=4,
        num_query_heads=2,
        num_kv_heads=2,
        attention_type=AttentionType.GLOBAL,
    )
    self.assertEqual(te_op.attention_type, AttentionType.FULL)
    with self.assertRaisesRegex(ValueError, "attention_kernel='cudnn_flash_te'"):
      te_op(
          dummy_qkv,
          dummy_qkv,
          dummy_qkv,
          decoder_segment_ids=None,
          inputs_positions=None,
          model_mode=MODEL_MODE_TRAIN,
      )

    jax_op = AttentionOp(
        config=config,
        mesh=gpu_mesh,
        attention_kernel="cudnn_flash_jax",
        max_target_length=4,
        num_query_heads=2,
        num_kv_heads=2,
        attention_type=AttentionType.GLOBAL,
    )
    self.assertEqual(jax_op.attention_type, AttentionType.FULL)
    mock_dot_product_attention = mock.Mock(return_value=(jnp.zeros((1, 4, 2, 64)), jnp.zeros((1, 2, 4))))
    fused_attention_module = types.ModuleType("jax._src.cudnn.fused_attention_stablehlo")
    fused_attention_module.dot_product_attention = mock_dot_product_attention
    fused_attention_module.MaskType = types.SimpleNamespace(
        NO_MASK="no_mask", PADDING="padding", CAUSAL="causal", PADDING_CAUSAL="padding_causal"
    )
    with mock.patch.dict(
        sys.modules,
        {"jax._src.cudnn.fused_attention_stablehlo": fused_attention_module},
    ):
      jax_op(
          dummy_qkv,
          dummy_qkv,
          dummy_qkv,
          decoder_segment_ids=None,
          inputs_positions=None,
          model_mode=MODEL_MODE_TRAIN,
      )
    self.assertEqual(mock_dot_product_attention.call_args.kwargs["mask_type"], "no_mask")

  def test_cudnn_flash_jax_mla_routing_and_fallbacks(self):
    gpu_device = types.SimpleNamespace(platform="gpu")
    gpu_mesh = types.SimpleNamespace(devices=np.array([gpu_device]), shape={"context": 1})
    seg_ids = jnp.array([[1, 1, 2, 2]], dtype=jnp.int32)

    cases = (
        ("unpacked_mla_no_segs", AttentionType.MLA, 192, 128, False, -1, None, True, 91000, None, "causal"),
        ("unpacked_mla_with_segs", AttentionType.MLA, 192, 128, False, -1, seg_ids, True, 91000, None, "padding_causal"),
        (
            "packed_mla_falls_back",
            AttentionType.MLA,
            192,
            128,
            True,
            4,
            seg_ids,
            True,
            91000,
            "mismatched Q/K and V head dims",
            None,
        ),
        (
            "pre_hopper_mla_falls_back",
            AttentionType.MLA,
            192,
            128,
            False,
            -1,
            None,
            False,
            91000,
            "Hopper\\+.*cuDNN >= 9\\.10",
            None,
        ),
        (
            "old_cudnn_mla_falls_back",
            AttentionType.MLA,
            192,
            128,
            False,
            -1,
            None,
            True,
            90800,
            "Hopper\\+.*cuDNN >= 9\\.10",
            None,
        ),
        (
            "pre_hopper_large_head_dim_falls_back",
            AttentionType.GLOBAL,
            192,
            192,
            False,
            -1,
            None,
            False,
            91000,
            "Hopper\\+",
            None,
        ),
    )

    for (
        name,
        attn_type,
        qk_dim,
        v_dim,
        packing,
        max_segs,
        decoder_seg_ids,
        is_hopper,
        cudnn_ver,
        expect_warn,
        expect_mask,
    ) in cases:
      with self.subTest(case=name):
        config = types.SimpleNamespace(
            attention_type=attn_type.value,
            context_sharding="context",
            ulysses_context_sharding="context_usp_ulysses",
            context_parallel_strategy="all_gather",
            local_context_parallel_strategy="",
            ici_context_autoregressive_parallelism=0,
            packing=packing,
            max_segments_per_seq=max_segs,
            dataset_type="grain",
        )
        jax_op = AttentionOp(
            config=config,
            mesh=gpu_mesh,
            attention_kernel="cudnn_flash_jax",
            max_target_length=4,
            num_query_heads=2,
            num_kv_heads=2,
            attention_type=attn_type,
        )
        q = jnp.zeros((1, 4, 2, qk_dim), dtype=jnp.bfloat16)
        k = jnp.zeros((1, 4, 2, qk_dim), dtype=jnp.bfloat16)
        v = jnp.zeros((1, 4, 2, v_dim), dtype=jnp.bfloat16)
        mock_dot_product_attention = mock.Mock(return_value=(jnp.zeros_like(v), jnp.zeros((1, 2, 4))))
        fused_attention_module = types.ModuleType("jax._src.cudnn.fused_attention_stablehlo")
        fused_attention_module.dot_product_attention = mock_dot_product_attention
        fused_attention_module.MaskType = types.SimpleNamespace(
            NO_MASK="no_mask", PADDING="padding", CAUSAL="causal", PADDING_CAUSAL="padding_causal"
        )
        fused_attention_module.check_compute_capability = mock.Mock(return_value=is_hopper)
        fused_attention_module.check_cudnn_version = mock.Mock(return_value=cudnn_ver)
        with (
            mock.patch.dict(sys.modules, {"jax._src.cudnn.fused_attention_stablehlo": fused_attention_module}),
            mock.patch.object(jax_op, "apply_attention_dot", return_value=(jnp.zeros_like(v), None, None)) as dot_mock,
        ):
          if expect_warn is not None:
            with self.assertWarnsRegex(RuntimeWarning, expect_warn):
              jax_op(q, k, v, decoder_segment_ids=decoder_seg_ids, inputs_positions=None, model_mode=MODEL_MODE_TRAIN)
            dot_mock.assert_called_once()
            mock_dot_product_attention.assert_not_called()
          else:
            with warnings.catch_warnings(record=True) as caught:
              warnings.simplefilter("always", RuntimeWarning)
              jax_op(q, k, v, decoder_segment_ids=decoder_seg_ids, inputs_positions=None, model_mode=MODEL_MODE_TRAIN)
            self.assertEqual([w for w in caught if issubclass(w.category, RuntimeWarning)], [])
            dot_mock.assert_not_called()
            mock_dot_product_attention.assert_called_once()
            self.assertEqual(mock_dot_product_attention.call_args.kwargs["mask_type"], expect_mask)


class FlashAttentionKvHeadShardingTest(unittest.TestCase):
  """Tests K/V head sharding for TPU flash attention."""

  def test_replicates_kv_head_axis_for_mqa(self):
    # pylint: disable=protected-access
    mesh = types.SimpleNamespace(shape={"expert": 8, "tensor": 8})
    spec = jax.sharding.PartitionSpec("expert", "tensor", None, None)

    self.assertEqual(
        attention_op._replicate_indivisible_mqa_kv_head_axis(spec, 1, mesh),
        jax.sharding.PartitionSpec("expert", None, None, None),
    )

  def test_keeps_kv_head_axis_when_kv_heads_divide_shards(self):
    # pylint: disable=protected-access
    mesh = types.SimpleNamespace(shape={"expert": 8, "tensor": 8})
    spec = jax.sharding.PartitionSpec("expert", "tensor", None, None)

    self.assertEqual(attention_op._replicate_indivisible_mqa_kv_head_axis(spec, 8, mesh), spec)

  def test_indivisible_non_mqa_gqa_raises_error(self):
    """Non-MQA with indivisible K/V heads must raise exception explicitly."""
    # pylint: disable=protected-access
    # Mesh includes all axes named in the spec to avoid relying on .get(axis, 1) fallback
    mesh = types.SimpleNamespace(shape={"expert": 1, "tensor": 4})
    spec = jax.sharding.PartitionSpec("expert", "tensor", None, None)

    # Case 1: 2 kv_heads with 4 shards (2 % 4 != 0 = indivisible) -> must raise ValueError exception
    with self.assertRaisesRegex(ValueError, r"K/V heads \(2\) must be divisible by the shard count \(4\)"):
      attention_op._replicate_indivisible_mqa_kv_head_axis(spec, 2, mesh)

    # Case 2: 3 kv_heads with 4 shards (3 % 4 != 0 = indivisible) -> must raise ValueError exception
    with self.assertRaisesRegex(ValueError, r"K/V heads \(3\) must be divisible by the shard count \(4\)"):
      attention_op._replicate_indivisible_mqa_kv_head_axis(spec, 3, mesh)

    # Case 3: 8 kv_heads with 4 shards (8 % 4 == 0 = divisible) -> should NOT raise exception
    self.assertEqual(attention_op._replicate_indivisible_mqa_kv_head_axis(spec, 8, mesh), spec)

  def test_tuple_kv_head_spec_counts_every_mesh_axis(self):
    """A kv head axis sharded over several mesh axes is split by their product."""
    # pylint: disable=protected-access
    mesh = types.SimpleNamespace(shape={"expert": 8, "tensor": 2, "autoregressive": 2})
    spec = jax.sharding.PartitionSpec("expert", ("tensor", "autoregressive"), None, None)

    self.assertEqual(
        attention_op._replicate_indivisible_mqa_kv_head_axis(spec, 1, mesh),
        jax.sharding.PartitionSpec("expert", None, None, None),
    )
    # 2 kv heads clear each axis alone but not their product of 4.
    with self.assertRaisesRegex(ValueError, "must be divisible"):
      attention_op._replicate_indivisible_mqa_kv_head_axis(spec, 2, mesh)

  def test_keeps_spec_when_kv_head_axis_is_not_sharded(self):
    """A kv head axis whose mesh axes have size 1 shards nothing, so any head count is kept as is."""
    # pylint: disable=protected-access
    mesh = types.SimpleNamespace(shape={"expert": 8, "tensor": 1})
    spec = jax.sharding.PartitionSpec("expert", "tensor", None, None)

    self.assertEqual(attention_op._replicate_indivisible_mqa_kv_head_axis(spec, 1, mesh), spec)
    self.assertEqual(attention_op._replicate_indivisible_mqa_kv_head_axis(spec, 3, mesh), spec)


@pytest.mark.tpu_only
class FlashAttentionShardedHeadAxisTest(parameterized.TestCase):
  """Tests TPU flash attention (Pallas and Tokamax splash) over a tensor-sharded head axis on TPU."""

  _TENSOR_PARALLELISM = 4
  _SEQUENCE_LENGTH = 128
  _HEAD_DIM = 64

  def setUp(self):
    super().setUp()
    device_count = len(jax.devices())
    if device_count < self._TENSOR_PARALLELISM or device_count % self._TENSOR_PARALLELISM:
      self.skipTest(
          f"Needs a device count that is a positive multiple of {self._TENSOR_PARALLELISM}, got {device_count}."
      )

  def _build_op(self, *, num_query_heads, num_kv_heads, use_tokamax_splash=False):
    """Builds a flash-attention AttentionOp over a tensor-parallel mesh."""
    seq = self._SEQUENCE_LENGTH
    config = pyconfig.initialize(
        [sys.argv[0], get_test_config_path()],
        per_device_batch_size=1.0,
        run_name="flash_sharded_head_axis_test",
        enable_checkpointing=False,
        max_target_length=seq,
        base_num_query_heads=num_query_heads,
        base_num_kv_heads=num_kv_heads,
        head_dim=self._HEAD_DIM,
        attention="flash",
        use_jax_splash=False,
        use_tokamax_splash=use_tokamax_splash,
        ici_tensor_parallelism=self._TENSOR_PARALLELISM,
        ici_fsdp_parallelism=-1,
        sa_block_q=seq,
        sa_block_kv=seq,
        sa_block_kv_compute=seq,
        sa_block_q_dkv=seq,
        sa_block_kv_dkv=seq,
        sa_block_kv_dkv_compute=seq,
        sa_block_q_dq=seq,
        sa_block_kv_dq=seq,
    )
    mesh = Mesh(maxtext_utils.create_device_mesh(config), config.mesh_axes)
    self.assertEqual(mesh.shape["tensor"], self._TENSOR_PARALLELISM)
    op = AttentionOp(
        config=config,
        mesh=mesh,
        attention_kernel="flash",
        max_target_length=config.max_target_length,
        num_query_heads=config.num_query_heads,
        num_kv_heads=config.num_kv_heads,
        dtype=jnp.float32,
        rngs=nnx.Rngs(params=0),
    )
    return config, mesh, op

  def _random_qkv(self, batch, num_query_heads, num_kv_heads):
    def shape(heads):
      return (batch, self._SEQUENCE_LENGTH, heads, self._HEAD_DIM)

    return (
        jax.random.normal(jax.random.PRNGKey(0), shape(num_query_heads), jnp.float32),
        jax.random.normal(jax.random.PRNGKey(1), shape(num_kv_heads), jnp.float32),
        jax.random.normal(jax.random.PRNGKey(2), shape(num_kv_heads), jnp.float32),
    )

  @staticmethod
  def _reference_causal_attention(query, key, value):
    """Computes unsharded dense causal GQA."""
    group_size = query.shape[2] // key.shape[2]
    logits = jnp.einsum("bqhd,bkhd->bhqk", query, jnp.repeat(key, group_size, axis=2))
    causal = jnp.tril(jnp.ones((query.shape[1], key.shape[1]), dtype=bool))
    probs = jax.nn.softmax(jnp.where(causal[None, None], logits, DEFAULT_MASK_VALUE), axis=-1)
    return jnp.einsum("bhqk,bkhd->bqhd", probs, jnp.repeat(value, group_size, axis=2))

  def _assert_relative_error_below(self, actual, expected, tolerance, name):
    """TPU runs these float32 matmuls at bf16-pass precision, so compare by relative L2 error."""
    actual, expected = np.asarray(jax.device_get(actual)), np.asarray(jax.device_get(expected))
    self.assertLess(np.linalg.norm(actual - expected) / np.linalg.norm(expected), tolerance, name)

  @parameterized.named_parameters(
      {"testcase_name": "pallas_splash", "use_tokamax_splash": False},
      {"testcase_name": "tokamax_splash", "use_tokamax_splash": True},
  )
  def test_mqa_over_sharded_head_axis_matches_unsharded_reference(self, use_tokamax_splash):
    num_query_heads = self._TENSOR_PARALLELISM
    config, mesh, op = self._build_op(
        num_query_heads=num_query_heads, num_kv_heads=1, use_tokamax_splash=use_tokamax_splash
    )
    query, key, value = self._random_qkv(config.global_batch_size_to_train_on, num_query_heads, 1)

    with jax.set_mesh(mesh), nn_partitioning.axis_rules(config.logical_axis_rules):
      out, _ = op.tpu_flash_attention(query, key, value, None, None, None)

    self._assert_relative_error_below(out, self._reference_causal_attention(query, key, value), 2e-2, "output")

  @parameterized.named_parameters(
      {"testcase_name": "pallas_splash", "use_tokamax_splash": False},
      {"testcase_name": "tokamax_splash", "use_tokamax_splash": True},
  )
  def test_mqa_over_sharded_head_axis_matches_unsharded_reference_gradients(self, use_tokamax_splash):
    num_query_heads = self._TENSOR_PARALLELISM
    config, mesh, op = self._build_op(
        num_query_heads=num_query_heads, num_kv_heads=1, use_tokamax_splash=use_tokamax_splash
    )
    query, key, value = self._random_qkv(config.global_batch_size_to_train_on, num_query_heads, 1)

    def flash_loss(q, k, v):
      out, _ = op.tpu_flash_attention(q, k, v, None, None, None)
      return jnp.sum(out * out)

    def reference_loss(q, k, v):
      return jnp.sum(self._reference_causal_attention(q, k, v) ** 2)

    with jax.set_mesh(mesh), nn_partitioning.axis_rules(config.logical_axis_rules):
      flash_grads = jax.grad(flash_loss, argnums=(0, 1, 2))(query, key, value)
    reference_grads = jax.grad(reference_loss, argnums=(0, 1, 2))(query, key, value)

    for name, flash_grad, reference_grad in zip(("query", "key", "value"), flash_grads, reference_grads):
      self._assert_relative_error_below(flash_grad, reference_grad, 5e-2, f"{name} gradient")

  def test_indivisible_non_mqa_gqa_over_sharded_head_axis_is_rejected(self):
    config, mesh, op = self._build_op(num_query_heads=8, num_kv_heads=2)
    query, key, value = self._random_qkv(config.global_batch_size_to_train_on, 8, 2)

    with jax.set_mesh(mesh), nn_partitioning.axis_rules(config.logical_axis_rules):
      with self.assertRaisesRegex(ValueError, r"K/V heads \(2\) must be divisible by the shard count"):
        op.tpu_flash_attention(query, key, value, None, None, None)


class MqaTensorParallelAttentionTest(parameterized.TestCase):
  """Tests that MQA attention over a tensor-parallel mesh matches the unsharded result on CPU, in every model mode."""

  _TENSOR_PARALLELISM = 4
  _SEQUENCE_LENGTH = 64
  _DECODE_STEPS = 3

  def setUp(self):
    super().setUp()
    device_count = len(jax.devices())
    if device_count < self._TENSOR_PARALLELISM or device_count % self._TENSOR_PARALLELISM:
      self.skipTest(
          f"Needs a device count that is a positive multiple of {self._TENSOR_PARALLELISM}, got {device_count}."
      )

  def _setup(self, tensor_parallelism, num_kv_heads, model_mode, dtype=jnp.float32, **config_overrides):
    """Builds a dot-product Attention layer on a real mesh; returns it with its config and mesh."""
    config = pyconfig.initialize(
        [sys.argv[0], get_test_config_path()],
        run_name="mqa_tensor_parallel_attention_test",
        enable_checkpointing=False,
        per_device_batch_size=1.0,
        # The KV cache needs max_target_length > max_prefill_predict_length.
        max_target_length=2 * self._SEQUENCE_LENGTH,
        max_prefill_predict_length=self._SEQUENCE_LENGTH,
        base_emb_dim=64,
        base_num_query_heads=self._TENSOR_PARALLELISM,
        base_num_kv_heads=num_kv_heads,
        head_dim=16,
        dtype=jnp.dtype(dtype).name,
        weight_dtype="float32",
        attention="dot_product",
        ici_tensor_parallelism=tensor_parallelism,
        ici_fsdp_parallelism=-1,
        **config_overrides,
    )
    mesh = Mesh(maxtext_utils.create_device_mesh(config), config.mesh_axes)
    self.assertEqual(mesh.shape["tensor"], tensor_parallelism)
    inputs_shape = (config.global_batch_size_to_train_on, config.max_target_length, config.emb_dim)
    with jax.set_mesh(mesh), nn_partitioning.axis_rules(config.logical_axis_rules):
      attention = Attention(
          config=config,
          num_query_heads=config.num_query_heads,
          num_kv_heads=config.num_kv_heads,
          head_dim=config.head_dim,
          max_target_length=config.max_target_length,
          max_prefill_predict_length=config.max_prefill_predict_length,
          inputs_q_shape=inputs_shape,
          inputs_kv_shape=inputs_shape,
          mesh=mesh,
          attention_kernel="dot_product",
          dtype=dtype,
          dropout_rate=0.0,
          model_mode=model_mode,
          kv_quant=quantizations.configure_kv_quant(config),
          rngs=nnx.Rngs(params=0, dropout=0),
      )
    return config, mesh, attention

  def _inputs(self, config, length):
    batch = config.global_batch_size_to_train_on
    inputs = jax.random.normal(jax.random.PRNGKey(0), (batch, length, config.emb_dim), jnp.float32)
    positions = jnp.broadcast_to(jnp.arange(length), (batch, length))
    return inputs, positions, jnp.ones((batch, length), jnp.int32)

  def _forward(self, tensor_parallelism, model_mode=MODEL_MODE_TRAIN, num_kv_heads=1):
    """Runs one forward pass over a prefill-length sequence in `model_mode`."""
    config, mesh, attention = self._setup(tensor_parallelism, num_kv_heads, model_mode)
    inputs, positions, segment_ids = self._inputs(config, self._SEQUENCE_LENGTH)
    with jax.set_mesh(mesh), nn_partitioning.axis_rules(config.logical_axis_rules):
      out, _ = attention(
          inputs,
          inputs,
          decoder_segment_ids=segment_ids,
          inputs_positions=positions,
          deterministic=True,
          model_mode=model_mode,
      )
    return jax.device_get(out)

  def _decode(self, tensor_parallelism, num_kv_heads=1, **setup_kwargs):
    """Prefills a prompt, then decodes one token at a time from the KV cache.

    Returns the train-mode outputs for the decoded positions alongside the decode outputs, both
    from the same layer, so causal attention makes them directly comparable.
    """
    config, mesh, attention = self._setup(tensor_parallelism, num_kv_heads, MODEL_MODE_PREFILL, **setup_kwargs)
    prefill, total = self._SEQUENCE_LENGTH, self._SEQUENCE_LENGTH + self._DECODE_STEPS
    inputs, positions, segment_ids = self._inputs(config, total)
    with jax.set_mesh(mesh), nn_partitioning.axis_rules(config.logical_axis_rules):
      full, _ = attention(
          inputs,
          inputs,
          decoder_segment_ids=segment_ids,
          inputs_positions=positions,
          deterministic=True,
          model_mode=MODEL_MODE_TRAIN,
      )
      attention(
          inputs[:, :prefill],
          inputs[:, :prefill],
          decoder_segment_ids=segment_ids[:, :prefill],
          inputs_positions=positions[:, :prefill],
          deterministic=True,
          model_mode=MODEL_MODE_PREFILL,
      )
      decoded = []
      for idx in range(prefill, total):
        out, _ = attention(
            inputs[:, idx : idx + 1],
            inputs[:, idx : idx + 1],
            inputs_positions=positions[:, idx : idx + 1],
            deterministic=True,
            model_mode=MODEL_MODE_AUTOREGRESSIVE,
        )
        decoded.append(out)
    return jax.device_get(full[:, prefill:]), jax.device_get(jnp.concatenate(decoded, axis=1))

  def test_mqa_over_tensor_parallel_mesh_matches_unsharded(self):
    np.testing.assert_allclose(
        self._forward(tensor_parallelism=self._TENSOR_PARALLELISM),
        self._forward(tensor_parallelism=1),
        rtol=1e-5,
        atol=1e-5,
    )

  def _train_gradients(self, tensor_parallelism):
    """Returns the input gradient and every parameter gradient of one train-mode pass."""
    config, mesh, attention = self._setup(tensor_parallelism, num_kv_heads=1, model_mode=MODEL_MODE_TRAIN)
    inputs, positions, segment_ids = self._inputs(config, self._SEQUENCE_LENGTH)
    cotangent = jax.random.normal(jax.random.PRNGKey(1), inputs.shape, jnp.float32)

    def loss_fn(attention, inputs):
      out, _ = attention(
          inputs,
          inputs,
          decoder_segment_ids=segment_ids,
          inputs_positions=positions,
          deterministic=True,
          model_mode=MODEL_MODE_TRAIN,
      )
      return jnp.sum(out * cotangent)

    with jax.set_mesh(mesh), nn_partitioning.axis_rules(config.logical_axis_rules):
      param_grads, input_grad = nnx.jit(nnx.grad(loss_fn, argnums=(0, 1)))(attention, inputs)
    return jax.device_get(input_grad), {
        jax.tree_util.keystr(path): jax.device_get(g) for path, g in jax.tree_util.tree_leaves_with_path(param_grads)
    }

  def test_mqa_over_tensor_parallel_mesh_matches_unsharded_gradients(self):
    input_grad, param_grads = self._train_gradients(self._TENSOR_PARALLELISM)
    unsharded_input_grad, unsharded_param_grads = self._train_gradients(1)
    np.testing.assert_allclose(input_grad, unsharded_input_grad, rtol=1e-5, atol=1e-5)
    self.assertEqual(param_grads.keys(), unsharded_param_grads.keys())
    for name, grad in param_grads.items():
      np.testing.assert_allclose(grad, unsharded_param_grads[name], rtol=1e-4, atol=1e-4, err_msg=name)

  def test_mqa_prefill_over_tensor_parallel_mesh_matches_unsharded_train(self):
    np.testing.assert_allclose(
        self._forward(tensor_parallelism=self._TENSOR_PARALLELISM, model_mode=MODEL_MODE_PREFILL),
        self._forward(tensor_parallelism=1),
        rtol=1e-5,
        atol=1e-5,
    )

  # MHA covers the attention-mask sharding, which is shared by every head layout.
  @parameterized.named_parameters(
      {"testcase_name": "mqa", "num_kv_heads": 1},
      {"testcase_name": "mha", "num_kv_heads": _TENSOR_PARALLELISM},
  )
  def test_decode_over_tensor_parallel_mesh_matches_unsharded(self, num_kv_heads):
    full, decoded = self._decode(self._TENSOR_PARALLELISM, num_kv_heads=num_kv_heads)
    np.testing.assert_allclose(decoded, full, rtol=1e-5, atol=1e-5)
    _, unsharded_decoded = self._decode(1, num_kv_heads=num_kv_heads)
    np.testing.assert_allclose(decoded, unsharded_decoded, rtol=1e-5, atol=1e-5)

  def test_mqa_decode_with_quantized_kv_cache(self):
    # The quantized cache locates the head axis by name, which is CACHE_HEADS_NONE for MQA.
    # Its scales are bfloat16, so the model runs in bfloat16 and int8 rounding sets the tolerance.
    full, decoded = self._decode(
        self._TENSOR_PARALLELISM, dtype=jnp.bfloat16, quantize_kvcache=True, kv_quant_dtype="int8"
    )
    np.testing.assert_allclose(decoded.astype(np.float32), full.astype(np.float32), rtol=5e-2, atol=5e-2)

  def test_indivisible_gqa_kv_cache_is_rejected_before_xla(self):
    with self.assertRaisesRegex(ValueError, "num_kv_heads \\(2\\).*must be divisible by 4"):
      self._setup(self._TENSOR_PARALLELISM, num_kv_heads=2, model_mode=MODEL_MODE_PREFILL)


class AttentionTest(parameterized.TestCase):
  """Test for the Attention"""

  @classmethod
  def tearDownClass(cls):
    if hasattr(cls, "_cp_generic_cache"):
      delattr(cls, "_cp_generic_cache")
    super().tearDownClass()

  # Note: if you are changing these configs, please make sure to change the configs in
  # context_parallelism.py as well, since we are using the same configs for both
  # tests to get the same mesh and other config
  config_arguments = {
      "per_device_batch_size": 1.0,
      "run_name": "test",
      "enable_checkpointing": False,
      "base_emb_dim": 512,
      "base_num_query_heads": 4,
      "base_num_kv_heads": 4,
      "max_target_length": 512,
      "sa_block_q": 128,
      "sa_block_kv": 128,
      "sa_block_kv_compute": 128,
      "sa_block_q_dkv": 128,
      "sa_block_kv_dkv": 128,
      "sa_block_kv_dkv_compute": 128,
      "sa_block_q_dq": 128,
      "sa_block_kv_dq": 128,
  }

  def setUp(self):
    """Initializes the configuration for each test"""
    super().setUp()
    if not is_decoupled() and hasattr(jax.config, "jax_remove_size_one_mesh_axis_from_type"):
      previous_flag = jax.config.jax_remove_size_one_mesh_axis_from_type
      jax.config.update("jax_remove_size_one_mesh_axis_from_type", True)
      self.addCleanup(jax.config.update, "jax_remove_size_one_mesh_axis_from_type", previous_flag)
    config = pyconfig.initialize(
        [sys.argv[0], get_test_config_path()],
        **self.config_arguments,
    )
    self.cfg = config

    self.rng = jax.random.PRNGKey(0)
    self.nnx_rng = nnx.Rngs(params=0, dropout=jax.random.PRNGKey(42))

    devices_array = maxtext_utils.create_device_mesh(self.cfg)
    self.mesh = Mesh(devices_array, self.cfg.mesh_axes)
    self.global_batch_size = self.cfg.global_batch_size_to_train_on
    self.num_kv_heads = self.cfg.num_kv_heads
    self.num_query_heads = self.cfg.num_query_heads
    self.max_target_length = self.cfg.max_target_length
    self.max_prefill_predict_length = self.cfg.max_prefill_predict_length
    self.head_dim = self.cfg.head_dim
    self.embed_dim = self.cfg.base_emb_dim
    self.dtype = self.cfg.dtype
    self.attention_type = self.cfg.attention_type

    dummy_inputs_q = jnp.ones((self.global_batch_size, self.max_target_length, self.embed_dim))
    dummy_inputs_kv = jnp.ones((self.global_batch_size, self.max_target_length, self.embed_dim))
    self._attention_as_mha_generic = Attention(
        config=self.cfg,
        num_query_heads=self.num_query_heads,
        num_kv_heads=self.num_kv_heads,
        head_dim=self.head_dim,
        max_target_length=self.max_target_length,
        max_prefill_predict_length=self.max_prefill_predict_length,
        inputs_q_shape=dummy_inputs_q.shape,
        inputs_kv_shape=dummy_inputs_kv.shape,
        mesh=self.mesh,
        attention_kernel="dot_product",
        dtype=self.dtype,
        dropout_rate=self.cfg.dropout_rate,
        attention_type=self.attention_type,
        model_mode=MODEL_MODE_PREFILL,
        rngs=self.nnx_rng,
    )

  def get_data(self, dtype):
    """get data"""
    lnx = jax.random.normal(
        self.rng,
        shape=(self.global_batch_size, self.max_target_length, self.embed_dim),
        dtype=dtype,
    )

    decoder_segment_ids = jax.random.randint(self.rng, (self.global_batch_size, self.max_target_length), 0, 4)
    decoder_positions = jax.random.randint(
        self.rng, (self.global_batch_size, self.max_target_length), 0, self.max_target_length
    )

    return lnx, decoder_segment_ids, decoder_positions

  def get_packed_data(self, dtype):
    """get packed data"""
    lnx, _, _ = self.get_data(dtype)
    # Uneven segment lengths so boundaries don't line up with splash blocks, reorder chunks, or the CP shard split.
    segment_lengths = (80, 240, 112, 80)
    segment_ids = jnp.concatenate(
        [jnp.full((length,), segment, dtype=jnp.int32) for segment, length in enumerate(segment_lengths, start=1)]
    )
    positions = jnp.concatenate([jnp.arange(length, dtype=jnp.int32) for length in segment_lengths])
    decoder_segment_ids = jnp.broadcast_to(segment_ids, (self.global_batch_size, self.max_target_length))
    decoder_positions = jnp.broadcast_to(positions, (self.global_batch_size, self.max_target_length))

    return lnx, decoder_segment_ids, decoder_positions

  def get_structured_data(self, dtype):
    """get structured data"""
    lnx = jax.random.normal(
        self.rng,
        shape=(self.global_batch_size, self.max_target_length, self.embed_dim),
        dtype=dtype,
    )

    decoder_positions = jnp.stack(
        [jnp.arange(self.max_target_length, dtype=jnp.int32) for _ in range(self.global_batch_size)]
    )

    decoder_segment_ids = (
        jax.numpy.zeros((self.global_batch_size, self.max_target_length)) + DECODING_ACTIVE_SEQUENCE_INDICATOR
    )

    return lnx, decoder_segment_ids, decoder_positions

  def test_model_mode_prefill_dtype_float32(self):
    self._test_model_mode_prefill_dtype(jnp.float32)

  def test_model_mode_prefill_dtype_bfloat16(self):
    """test model mode prefill for dtype bfloat16"""
    self._test_model_mode_prefill_dtype(jnp.bfloat16)

  def _test_model_mode_prefill_dtype(self, dtype):
    """test model mode prefill for specified dtype"""
    lnx, decoder_segment_ids, decoder_positions = self.get_data(dtype)
    prefill_length = self.cfg.max_prefill_predict_length
    lnx_prefill = lnx[:, 0:prefill_length, :]
    decoder_segment_ids_prefill = decoder_segment_ids[:, 0:prefill_length]
    decoder_positions_prefill = decoder_positions[:, 0:prefill_length]

    dummy_inputs_q = jnp.ones((self.global_batch_size, self.max_target_length, self.embed_dim))
    dummy_inputs_kv = jnp.ones((self.global_batch_size, self.max_target_length, self.embed_dim))
    attention_as_mha_generic = Attention(
        config=self.cfg,
        num_query_heads=self.num_query_heads,
        num_kv_heads=self.num_kv_heads,
        head_dim=self.head_dim,
        max_target_length=self.max_target_length,
        max_prefill_predict_length=self.cfg.max_prefill_predict_length,
        inputs_q_shape=dummy_inputs_q.shape,
        inputs_kv_shape=dummy_inputs_kv.shape,
        mesh=self.mesh,
        attention_kernel="dot_product",
        dtype=dtype,
        dropout_rate=self.cfg.dropout_rate,
        model_mode=MODEL_MODE_PREFILL,
        rngs=self.nnx_rng,
    )

    mha_prefill, _ = nnx.jit(
        lambda mod, x, seg, pos: mod(
            x, x, decoder_segment_ids=seg, inputs_positions=pos, deterministic=True, model_mode=MODEL_MODE_PREFILL
        )
    )(attention_as_mha_generic, lnx_prefill, decoder_segment_ids_prefill, decoder_positions_prefill)

    self.assertEqual(dtype, mha_prefill.dtype)

  @pytest.mark.tpu_only
  def test_tpu_kernel_attention_mha(self):
    self.tpu_kernel_attention_helper(self.num_kv_heads)

  @pytest.mark.tpu_only
  def test_tpu_kernel_attention_gqa(self):
    self.tpu_kernel_attention_helper(self.num_kv_heads // 2)

  @pytest.mark.tpu_only
  def test_tpu_kernel_attention_mqa(self):
    self.tpu_kernel_attention_helper(1)

  @pytest.mark.tpu_only
  def test_tpu_kernel_attention_gqa_share_kv(self):
    self.tpu_kernel_attention_helper(self.num_kv_heads // 2, share_kv_projections=True)

  def tpu_kernel_attention_helper(self, num_kv_heads, share_kv_projections=False):
    """Test equivalence between dot_product and TPU accelerated"""

    lnx, decoder_segment_ids, decoder_positions = self.get_data(self.dtype)

    dummy_inputs_q = jnp.ones((self.global_batch_size, self.max_target_length, self.embed_dim))
    dummy_inputs_kv = jnp.ones((self.global_batch_size, self.max_target_length, self.embed_dim))
    attention_as_mha_generic = Attention(
        config=self.cfg,
        num_query_heads=self.num_query_heads,
        num_kv_heads=num_kv_heads,
        head_dim=self.head_dim,
        max_target_length=self.max_target_length,
        max_prefill_predict_length=self.cfg.max_prefill_predict_length,
        inputs_q_shape=dummy_inputs_q.shape,
        inputs_kv_shape=dummy_inputs_kv.shape,
        mesh=self.mesh,
        attention_kernel="dot_product",
        dtype=self.dtype,
        dropout_rate=self.cfg.dropout_rate,
        share_kv_projections=share_kv_projections,
        rngs=self.nnx_rng,
    )

    generic_state = nnx.state(attention_as_mha_generic)
    run_train = nnx.jit(
        lambda mod, x, seg, pos: mod(
            x, x, decoder_segment_ids=seg, inputs_positions=pos, deterministic=True, model_mode=MODEL_MODE_TRAIN
        )[0]
    )

    mha_generic_output = run_train(attention_as_mha_generic, lnx, decoder_segment_ids, decoder_positions)

    dummy_inputs_q = jnp.ones((self.global_batch_size, self.max_target_length, self.embed_dim))
    dummy_inputs_kv = jnp.ones((self.global_batch_size, self.max_target_length, self.embed_dim))
    attention_as_mha_flash = Attention(
        config=self.cfg,
        num_query_heads=self.num_query_heads,
        num_kv_heads=num_kv_heads,
        head_dim=self.head_dim,
        max_target_length=self.max_target_length,
        max_prefill_predict_length=self.cfg.max_prefill_predict_length,
        inputs_q_shape=dummy_inputs_q.shape,
        inputs_kv_shape=dummy_inputs_kv.shape,
        mesh=self.mesh,
        attention_kernel="flash",
        dtype=self.dtype,
        dropout_rate=self.cfg.dropout_rate,
        share_kv_projections=share_kv_projections,
        rngs=self.nnx_rng,
    )
    nnx.update(attention_as_mha_flash, generic_state)

    mha_generic_flash_output = run_train(attention_as_mha_flash, lnx, decoder_segment_ids, decoder_positions)

    self.assertTrue(
        jax.numpy.allclose(mha_generic_output, mha_generic_flash_output, rtol=1e-01, atol=1e-01, equal_nan=False)
    )

  def test_share_kv_projections(self):
    """Test that kv projections are shared."""
    dummy_inputs_q = jnp.ones((self.global_batch_size, self.max_target_length, self.embed_dim))
    dummy_inputs_kv = jnp.ones((self.global_batch_size, self.max_target_length, self.embed_dim))
    attention_share_kv = Attention(
        config=self.cfg,
        num_query_heads=self.num_query_heads,
        num_kv_heads=self.num_kv_heads,
        head_dim=self.head_dim,
        max_target_length=self.max_target_length,
        max_prefill_predict_length=self.cfg.max_prefill_predict_length,
        inputs_q_shape=dummy_inputs_q.shape,
        inputs_kv_shape=dummy_inputs_kv.shape,
        mesh=self.mesh,
        attention_kernel="dot_product",
        dtype=self.dtype,
        dropout_rate=self.cfg.dropout_rate,
        share_kv_projections=True,
        rngs=self.nnx_rng,
    )

    self.assertFalse(hasattr(attention_share_kv, "value"))
    self.assertTrue(hasattr(attention_share_kv, "key"))

    # 1. Check NNX state
    state_shared = nnx.state(attention_share_kv)
    self.assertNotIn("value", state_shared)
    self.assertIn("key", state_shared)

    # 2. Forward Pass Verification
    lnx, decoder_segment_ids, decoder_positions = self.get_data(self.dtype)

    output_shared, _ = attention_share_kv(
        lnx,
        lnx,
        decoder_segment_ids=decoder_segment_ids,
        inputs_positions=decoder_positions,
        deterministic=True,
        model_mode=MODEL_MODE_TRAIN,
    )

    self.assertEqual(output_shared.shape, (self.global_batch_size, self.max_target_length, self.embed_dim))

    # 3. Equivalence Check with standard unshared Attention
    attention_no_share = Attention(
        config=self.cfg,
        num_query_heads=self.num_query_heads,
        num_kv_heads=self.num_kv_heads,
        head_dim=self.head_dim,
        max_target_length=self.max_target_length,
        max_prefill_predict_length=self.cfg.max_prefill_predict_length,
        inputs_q_shape=dummy_inputs_q.shape,
        inputs_kv_shape=dummy_inputs_kv.shape,
        mesh=self.mesh,
        attention_kernel="dot_product",
        dtype=self.dtype,
        dropout_rate=self.cfg.dropout_rate,
        share_kv_projections=False,
        rngs=self.nnx_rng,
    )

    # Force unshared layer to copy weights from shared layer, mapping 'key' to 'value'
    attention_no_share.query.kernel[...] = attention_share_kv.query.kernel[...]
    attention_no_share.key.kernel[...] = attention_share_kv.key.kernel[...]
    attention_no_share.value.kernel[...] = attention_share_kv.key.kernel[...]
    attention_no_share.out.kernel[...] = attention_share_kv.out.kernel[...]

    output_no_share, _ = attention_no_share(
        lnx,
        lnx,
        decoder_segment_ids=decoder_segment_ids,
        inputs_positions=decoder_positions,
        deterministic=True,
        model_mode=MODEL_MODE_TRAIN,
    )

    self.assertTrue(jax.numpy.allclose(output_shared, output_no_share, rtol=1e-04, atol=1e-04, equal_nan=False))

  def _get_cp_generic_ref(self, dtype, max_target_length, packing, need_grad=False, layer_kwargs=None, **overrides):
    """Returns cached (lnx, decoder_segment_ids, decoder_positions, generic_state, output, grad) for dot_product.

    `overrides` (e.g. head counts or attention_type) are applied to the reference config so its weights match the CP
    module's. `layer_kwargs` (e.g. `attention_type` and `sliding_window_size` for a sliding-window layer) are passed
    to the reference `Attention` layer.
    """
    layer_kwargs = layer_kwargs or {}
    cache = getattr(self.__class__, "_cp_generic_cache", {})
    key = (str(dtype), max_target_length, packing, tuple(sorted(layer_kwargs.items())), tuple(sorted(overrides.items())))
    entry = cache.get(key)
    if entry is None:
      cfg_ref = (
          self.cfg
          if max_target_length == self.max_target_length and not overrides
          else pyconfig.initialize(
              [sys.argv[0], get_test_config_path()],
              **{**self.config_arguments, "max_target_length": max_target_length, **overrides},
          )
      )
      prev_len = self.max_target_length
      self.max_target_length = max_target_length
      try:
        if packing:
          lnx, decoder_segment_ids, decoder_positions = self.get_packed_data(dtype)
        else:
          lnx, decoder_segment_ids, decoder_positions = self.get_data(dtype)
      finally:
        self.max_target_length = prev_len
      attention_as_mha_generic = Attention(
          config=cfg_ref,
          num_query_heads=cfg_ref.num_query_heads,
          num_kv_heads=cfg_ref.num_kv_heads,
          head_dim=cfg_ref.head_dim,
          max_target_length=cfg_ref.max_target_length,
          max_prefill_predict_length=cfg_ref.max_prefill_predict_length,
          inputs_q_shape=lnx.shape,
          inputs_kv_shape=lnx.shape,
          mesh=self.mesh,
          attention_kernel="dot_product",
          dtype=dtype,
          dropout_rate=cfg_ref.dropout_rate,
          rngs=nnx.Rngs(params=0, dropout=jax.random.PRNGKey(42)),
          **layer_kwargs,
      )
      generic_state = nnx.state(attention_as_mha_generic)
      entry = {
          "lnx": lnx,
          "seg": decoder_segment_ids,
          "pos": decoder_positions,
          "module": attention_as_mha_generic,
          "state": generic_state,
          "output": None,
          "grad": None,
      }
      cache[key] = entry
      setattr(self.__class__, "_cp_generic_cache", cache)

    if not need_grad and entry["output"] is None:
      gdef, state = nnx.split(entry["module"])
      out, _ = jax.jit(
          lambda state_in, x_in, seg_in, pos_in: nnx.merge(gdef, state_in)(
              x_in,
              x_in,
              decoder_segment_ids=seg_in,
              inputs_positions=pos_in,
              deterministic=True,
              model_mode=MODEL_MODE_TRAIN,
          )
      )(state, entry["lnx"], entry["seg"], entry["pos"])
      entry["output"] = jax.device_get(out)

    if need_grad and entry["grad"] is None:
      gdef, state = nnx.split(entry["module"])

      @jax.jit
      def _generic_out_and_grad(state_in, x_in):
        def generic_loss(x):
          m = nnx.merge(gdef, state_in)
          out, _ = m(
              x,
              x,
              decoder_segment_ids=entry["seg"],
              inputs_positions=entry["pos"],
              deterministic=True,
              model_mode=MODEL_MODE_TRAIN,
          )
          return jnp.mean(out.astype(jnp.float32) ** 2), out

        return jax.value_and_grad(generic_loss, has_aux=True)(x_in)

      (_, out), grad = _generic_out_and_grad(state, entry["lnx"])
      entry["output"] = jax.device_get(out)
      entry["grad"] = jax.device_get(grad)

    return entry["lnx"], entry["seg"], entry["pos"], entry["state"], entry["output"], entry["grad"]

  @parameterized.named_parameters(
      {
          "testcase_name": "cp_no_load_balance",
          "ici_context_parallelism": 4,
          "context_parallel_load_balance": False,
          "ici_expert_parallelism": 1,
          "shard_mode": "auto",
      },
      {
          "testcase_name": "cp_ep_with_load_balance_explicit",
          "ici_context_parallelism": 2,
          "context_parallel_load_balance": True,
          "ici_expert_parallelism": 2,
          "shard_mode": "explicit",
      },
  )
  @pytest.mark.tpu_only
  def test_tpu_flash_attention_context_parallel(
      self,
      ici_context_parallelism,
      context_parallel_load_balance,
      ici_expert_parallelism,
      shard_mode,
  ):
    """Test equivalence between dot_product and flash attention + context/expert parallelism"""

    num_kv_heads = self.num_kv_heads
    lnx, decoder_segment_ids, decoder_positions, generic_state, mha_generic_output, _ = self._get_cp_generic_ref(
        self.dtype, self.max_target_length, packing=False, need_grad=False
    )

    # Test with Context Parallelism
    cfg_cp = pyconfig.initialize(
        [sys.argv[0], get_test_config_path()],
        **self.config_arguments,
        ici_context_parallelism=ici_context_parallelism,
        context_parallel_load_balance=context_parallel_load_balance,
        ici_expert_parallelism=ici_expert_parallelism,
        shard_mode=shard_mode,
    )
    devices_array_cp = maxtext_utils.create_device_mesh(cfg_cp)
    axis_type = AxisType.Explicit if shard_mode == "explicit" else AxisType.Auto
    axis_names = [axis_type for _ in cfg_cp.mesh_axes]
    mesh_cp = Mesh(devices_array_cp, cfg_cp.mesh_axes, axis_types=tuple(axis_names))
    attention_as_mha_flash_cp = Attention(
        config=cfg_cp,
        num_query_heads=cfg_cp.num_query_heads,
        num_kv_heads=num_kv_heads,
        head_dim=cfg_cp.head_dim,
        max_target_length=cfg_cp.max_target_length,
        max_prefill_predict_length=cfg_cp.max_prefill_predict_length,
        inputs_q_shape=lnx.shape,
        inputs_kv_shape=lnx.shape,
        mesh=mesh_cp,
        attention_kernel="flash",
        dtype=self.dtype,
        dropout_rate=cfg_cp.dropout_rate,
        model_mode=MODEL_MODE_PREFILL,
        rngs=self.nnx_rng,
    )
    nnx.update(attention_as_mha_flash_cp, generic_state)

    mha_generic_flash_cp_output = attention_test_util.forward_with_context_expert_parallelism(
        cfg_cp,
        mesh_cp,
        attention_as_mha_flash_cp,
        lnx,
        decoder_segment_ids,
        decoder_positions,
    )

    # This removes all sharding information and makes them standard NumPy arrays.
    mha_generic_output = jax.device_get(mha_generic_output)
    mha_generic_flash_cp_output = jax.device_get(mha_generic_flash_cp_output)

    self.assertTrue(
        jax.numpy.allclose(mha_generic_output, mha_generic_flash_cp_output, rtol=1e-01, atol=1e-01, equal_nan=False),
        msg="Logits from generic dot product and flash attention + context/expert parallelism are not close.\n"
        f"ici_context_parallelism={ici_context_parallelism}, context_parallel_load_balance={context_parallel_load_balance},"
        f" ici_expert_parallelism={ici_expert_parallelism}.",
    )

  @parameterized.named_parameters(
      {"testcase_name": "no_load_balance", "context_parallel_load_balance": False},
      {"testcase_name": "load_balance", "context_parallel_load_balance": True},
  )
  @pytest.mark.tpu_only
  def test_tpu_flash_attention_packed_all_gather_context_parallel(self, context_parallel_load_balance):
    """Test equivalence between packed dot_product and packed flash attention + all-gather context parallelism."""
    lnx = jax.random.normal(
        self.rng,
        shape=(self.global_batch_size, self.max_target_length, self.embed_dim),
        dtype=self.dtype,
    )
    tokens_per_segment = self.max_target_length // 4
    segment_ids = jnp.repeat(jnp.arange(1, 5, dtype=jnp.int32), tokens_per_segment)
    positions = jnp.tile(jnp.arange(tokens_per_segment, dtype=jnp.int32), 4)
    decoder_segment_ids = jnp.broadcast_to(segment_ids, (self.global_batch_size, self.max_target_length))
    decoder_positions = jnp.broadcast_to(positions, (self.global_batch_size, self.max_target_length))
    ref_cache = getattr(self.__class__, "_cp_generic_cache", {})
    packed_ref_key = ("packed_all_gather", str(self.dtype), self.max_target_length)
    if packed_ref_key not in ref_cache:
      gdef, st = nnx.split(self._attention_as_mha_generic)
      out, _ = jax.jit(
          lambda s, x, seg, pos: nnx.merge(gdef, s)(
              x,
              x,
              decoder_segment_ids=seg,
              inputs_positions=pos,
              deterministic=True,
              model_mode=MODEL_MODE_TRAIN,
          )
      )(st, lnx, decoder_segment_ids, decoder_positions)
      ref_cache[packed_ref_key] = (jax.device_get(out), st)
      setattr(self.__class__, "_cp_generic_cache", ref_cache)
    mha_generic_output, generic_state = ref_cache[packed_ref_key]

    cfg_cp = pyconfig.initialize(
        [sys.argv[0], get_test_config_path()],
        **self.config_arguments,
        ici_context_parallelism=4,
        context_parallel_strategy="all_gather",
        context_parallel_load_balance=context_parallel_load_balance,
        packing=True,
    )
    devices_array_cp = maxtext_utils.create_device_mesh(cfg_cp)
    mesh_cp = Mesh(devices_array_cp, cfg_cp.mesh_axes)
    attention_as_mha_flash_cp = Attention(
        config=cfg_cp,
        num_query_heads=cfg_cp.num_query_heads,
        num_kv_heads=cfg_cp.num_kv_heads,
        head_dim=cfg_cp.head_dim,
        max_target_length=cfg_cp.max_target_length,
        max_prefill_predict_length=cfg_cp.max_prefill_predict_length,
        inputs_q_shape=lnx.shape,
        inputs_kv_shape=lnx.shape,
        mesh=mesh_cp,
        attention_kernel="flash",
        dtype=self.dtype,
        dropout_rate=cfg_cp.dropout_rate,
        model_mode=MODEL_MODE_PREFILL,
        rngs=self.nnx_rng,
    )
    nnx.update(attention_as_mha_flash_cp, generic_state)

    mha_generic_flash_cp_output = attention_test_util.forward_with_context_expert_parallelism(
        cfg_cp,
        mesh_cp,
        attention_as_mha_flash_cp,
        lnx,
        decoder_segment_ids,
        decoder_positions,
    )

    self.assertTrue(
        jax.numpy.allclose(
            mha_generic_output,
            jax.device_get(mha_generic_flash_cp_output),
            rtol=1e-01,
            atol=1e-01,
            equal_nan=False,
        ),
        msg="Logits from packed generic dot product and packed flash attention + all-gather context parallelism "
        f"are not close. context_parallel_load_balance={context_parallel_load_balance}.",
    )

  @parameterized.named_parameters(
      {
          "testcase_name": "local_sliding_cp2",
          "attention_type": AttentionType.LOCAL_SLIDING,
          "ici_context_parallelism": 2,
          "context_parallel_load_balance": False,
          "packing": False,
      },
      {
          "testcase_name": "local_sliding_cp2_load_balance",
          "attention_type": AttentionType.LOCAL_SLIDING,
          "ici_context_parallelism": 2,
          "context_parallel_load_balance": True,
          "packing": False,
      },
      {
          "testcase_name": "local_sliding_cp4_load_balance_packed",
          "attention_type": AttentionType.LOCAL_SLIDING,
          "ici_context_parallelism": 4,
          "context_parallel_load_balance": True,
          "packing": True,
      },
      {
          "testcase_name": "chunk_cp2",
          "attention_type": AttentionType.CHUNK,
          "ici_context_parallelism": 2,
          "context_parallel_load_balance": False,
          "packing": False,
      },
      {
          "testcase_name": "chunk_cp4_load_balance",
          "attention_type": AttentionType.CHUNK,
          "ici_context_parallelism": 4,
          "context_parallel_load_balance": True,
          "packing": False,
      },
  )
  @pytest.mark.tpu_only
  def test_tpu_flash_attention_all_gather_context_parallel_local_masks_grad(
      self,
      attention_type,
      ici_context_parallelism,
      context_parallel_load_balance,
      packing,
  ):
    """Tests output and input-gradient parity with dot_product for sliding-window and chunk layers on the Tokamax
    all-gather CP path.

    Their masks (`CausalMask & LocalMask`, `CausalMask & ChunkedCausalMask`) have no `mask_function`, so the kernel
    carries `partial_mask_blocks`, which must stay replicated across the context shards.
    """
    if attention_type == AttentionType.LOCAL_SLIDING:
      window_overrides = {"sliding_window_size": 128}
    else:
      window_overrides = {"chunk_attn_window_size": 192}
    cfg_cp = pyconfig.initialize(
        [sys.argv[0], get_test_config_path()],
        **self.config_arguments,
        **window_overrides,
        attention="flash",
        context_parallel_strategy="all_gather",
        context_parallel_load_balance=context_parallel_load_balance,
        ici_context_parallelism=ici_context_parallelism,
        use_tokamax_splash=True,
        use_jax_splash=False,
        packing=packing,
        dtype="float32",
    )
    layer_kwargs = {"attention_type": attention_type, "sliding_window_size": cfg_cp.sliding_window_size or None}
    devices_array_cp = maxtext_utils.create_device_mesh(cfg_cp)
    mesh_cp = Mesh(devices_array_cp, cfg_cp.mesh_axes)
    lnx, decoder_segment_ids, decoder_positions, generic_state, generic_output, generic_grad = self._get_cp_generic_ref(
        cfg_cp.dtype,
        cfg_cp.max_target_length,
        packing=packing,
        need_grad=True,
        layer_kwargs=layer_kwargs,
        **window_overrides,
    )

    with nn_partitioning.axis_rules(cfg_cp.logical_axis_rules):
      attention_flash_cp = Attention(
          config=cfg_cp,
          num_query_heads=cfg_cp.num_query_heads,
          num_kv_heads=cfg_cp.num_kv_heads,
          head_dim=cfg_cp.head_dim,
          max_target_length=cfg_cp.max_target_length,
          max_prefill_predict_length=cfg_cp.max_prefill_predict_length,
          inputs_q_shape=lnx.shape,
          inputs_kv_shape=lnx.shape,
          mesh=mesh_cp,
          attention_kernel="flash",
          dtype=cfg_cp.dtype,
          dropout_rate=cfg_cp.dropout_rate,
          model_mode=MODEL_MODE_PREFILL,
          rngs=self.nnx_rng,
          **layer_kwargs,
      )
    nnx.update(attention_flash_cp, generic_state)
    flash_gdef, flash_state = nnx.split(attention_flash_cp)

    def flash_loss(state_in, x_in, seg_in, pos_in):
      if context_parallel_load_balance:
        x_in, seg_in, pos_in = (
            max_utils.reorder_sequence(t, cp_size=ici_context_parallelism) for t in (x_in, seg_in, pos_in)
        )
      output, _ = nnx.merge(flash_gdef, state_in)(
          x_in,
          x_in,
          decoder_segment_ids=seg_in,
          inputs_positions=pos_in,
          deterministic=True,
          model_mode=MODEL_MODE_TRAIN,
      )
      return jnp.mean(output.astype(jnp.float32) ** 2), output

    with jax.set_mesh(mesh_cp), nn_partitioning.axis_rules(cfg_cp.logical_axis_rules):
      (_, flash_output), flash_grad = jax.jit(jax.value_and_grad(flash_loss, argnums=1, has_aux=True))(
          flash_state, lnx, decoder_segment_ids, decoder_positions
      )
    if context_parallel_load_balance:
      flash_output = max_utils.reorder_sequence(
          tensor=flash_output, cp_size=ici_context_parallelism, seq_dim=1, to_contiguous=True
      )
    flash_output = jax.device_get(flash_output)
    flash_grad = jax.device_get(flash_grad)

    test_case = (
        f"attention_type={attention_type}, ici_context_parallelism={ici_context_parallelism}, "
        f"context_parallel_load_balance={context_parallel_load_balance}, packing={packing}."
    )
    self.assertTrue(
        jax.numpy.allclose(generic_output, flash_output, rtol=1e-02, atol=1e-02, equal_nan=False),
        msg="Logits from generic dot product and flash attention + all-gather context parallelism are not close. "
        + test_case,
    )
    # The input gradients peak near 3e-5, and Tokamax's default f32 matmul precision leaves errors around 1e-7 on them
    # even without context parallelism, so atol=1e-7 trips on single small entries.
    self.assertTrue(
        jax.numpy.allclose(generic_grad, flash_grad, rtol=1e-02, atol=1e-06, equal_nan=False),
        msg="Input gradients from generic dot product and flash attention + all-gather context parallelism are not "
        "close. " + test_case,
    )

  @unittest.skipUnless(
      hasattr(attention_op.tokamax_splash_kernel, "SplashQuantConfig"),
      "Requires Tokamax with SplashQuantConfig",
  )
  @parameterized.named_parameters(
      {
          "testcase_name": "cp2_lb_packed_per_axis",
          "ici_context_parallelism": 2,
          "context_parallel_load_balance": True,
          "context_parallel_attention_load_balance": False,
          "packing": True,
          "quant_overrides": {"sa_quant_mode": "per_axis"},
      },
      {
          "testcase_name": "cp4_lb_selective_per_axis",
          "ici_context_parallelism": 4,
          "context_parallel_load_balance": True,
          "context_parallel_attention_load_balance": False,
          "packing": False,
          "quant_overrides": {
              "sa_quant_mode": "per_axis",
              "sa_fwd_pv_quant_mode": "unquantized",
              "sa_bwd_dp_quant_mode": "unquantized",
          },
      },
      {
          "testcase_name": "cp4_attn_lb_per_axis",
          "ici_context_parallelism": 4,
          "context_parallel_load_balance": False,
          "context_parallel_attention_load_balance": True,
          "packing": False,
          "quant_overrides": {"sa_quant_mode": "per_axis"},
      },
      {
          "testcase_name": "cp4_lb_per_tensor_and_cast",
          "ici_context_parallelism": 4,
          "context_parallel_load_balance": True,
          "context_parallel_attention_load_balance": False,
          "packing": False,
          "quant_overrides": {
              "sa_quant_mode": "per_tensor",
              "sa_fwd_qk_quant_mode": "cast",
          },
      },
  )
  @pytest.mark.tpu_only
  def test_tpu_flash_attention_all_gather_quantized_grad(
      self,
      ici_context_parallelism,
      context_parallel_load_balance,
      context_parallel_attention_load_balance,
      packing,
      quant_overrides,
  ):
    """Tests output and input-gradient parity for quantized load-balanced all-gather CP."""
    if jax.device_count() < ici_context_parallelism:
      self.skipTest(f"Requires at least {ici_context_parallelism} TPU devices.")
    gqa_overrides = {"base_num_kv_heads": 2}
    lnx, decoder_segment_ids, decoder_positions, generic_state, ref_out, ref_grad = self._get_cp_generic_ref(
        "bfloat16",
        self.max_target_length,
        packing=packing,
        need_grad=True,
        **gqa_overrides,
    )
    common_flash = {
        **self.config_arguments,
        **gqa_overrides,
        "attention": "flash",
        "context_parallel_strategy": "all_gather",
        "use_tokamax_splash": True,
        "use_jax_splash": False,
        "sa_use_base2_exp": True,
        "use_max_logit_estimate": False,
        "packing": packing,
        "dtype": "bfloat16",
        **quant_overrides,
    }
    cfg_cp = pyconfig.initialize(
        [sys.argv[0], get_test_config_path()],
        **common_flash,
        ici_context_parallelism=ici_context_parallelism,
        context_parallel_load_balance=context_parallel_load_balance,
        context_parallel_attention_load_balance=context_parallel_attention_load_balance,
    )
    cfg_single = pyconfig.initialize(
        [sys.argv[0], get_test_config_path()],
        **common_flash,
        ici_context_parallelism=1,
        context_parallel_load_balance=False,
        context_parallel_attention_load_balance=False,
    )

    def _run_flash(cfg, reorder_input):
      mesh = Mesh(maxtext_utils.create_device_mesh(cfg), cfg.mesh_axes)
      with nn_partitioning.axis_rules(cfg.logical_axis_rules):
        attn = Attention(
            config=cfg,
            num_query_heads=cfg.num_query_heads,
            num_kv_heads=cfg.num_kv_heads,
            head_dim=cfg.head_dim,
            max_target_length=cfg.max_target_length,
            max_prefill_predict_length=cfg.max_prefill_predict_length,
            inputs_q_shape=lnx.shape,
            inputs_kv_shape=lnx.shape,
            mesh=mesh,
            attention_kernel="flash",
            dtype=cfg.dtype,
            dropout_rate=cfg.dropout_rate,
            model_mode=MODEL_MODE_TRAIN,
            rngs=self.nnx_rng,
        )
      nnx.update(attn, generic_state)
      gdef, state = nnx.split(attn)

      def _loss(state_in, x_in, seg_in, pos_in):
        if reorder_input:
          x_in, seg_in, pos_in = (
              max_utils.reorder_sequence(t, cp_size=cfg.ici_context_parallelism) for t in (x_in, seg_in, pos_in)
          )
        output, _ = nnx.merge(gdef, state_in)(
            x_in,
            x_in,
            decoder_segment_ids=seg_in,
            inputs_positions=pos_in,
            deterministic=True,
            model_mode=MODEL_MODE_TRAIN,
        )
        return jnp.mean(output.astype(jnp.float32) ** 2), output

      with jax.set_mesh(mesh), nn_partitioning.axis_rules(cfg.logical_axis_rules):
        (_, out), grad = jax.jit(jax.value_and_grad(_loss, argnums=1, has_aux=True))(
            state, lnx, decoder_segment_ids, decoder_positions
        )
      if reorder_input and cfg.ici_context_parallelism > 1:
        out = max_utils.reorder_sequence(tensor=out, cp_size=cfg.ici_context_parallelism, seq_dim=1, to_contiguous=True)
      return np.asarray(jax.device_get(out), dtype=np.float32), np.asarray(jax.device_get(grad), dtype=np.float32)

    cp_out, cp_grad = _run_flash(cfg_cp, reorder_input=context_parallel_load_balance)
    single_out, single_grad = _run_flash(cfg_single, reorder_input=False)
    ref_out_np = np.asarray(ref_out, dtype=np.float32)
    ref_grad_np = np.asarray(ref_grad, dtype=np.float32)

    self.assertTrue(np.all(np.isfinite(cp_out)))
    self.assertTrue(np.all(np.isfinite(cp_grad)))
    self.assertLess(float(np.linalg.norm(cp_out - ref_out_np) / np.linalg.norm(ref_out_np)), 0.05)
    self.assertLess(float(np.linalg.norm(cp_grad - ref_grad_np) / np.linalg.norm(ref_grad_np)), 0.08)
    self.assertLess(float(np.linalg.norm(cp_out - single_out) / np.linalg.norm(single_out)), 0.015)
    self.assertLess(float(np.linalg.norm(cp_grad - single_grad) / np.linalg.norm(single_grad)), 0.025)

  @parameterized.named_parameters(
      {"testcase_name": "no_load_balance", "context_parallel_load_balance": False, "packing": False},
  )
  @pytest.mark.tpu_only
  def test_tpu_flash_attention_ring_context_parallel(self, context_parallel_load_balance, packing):
    """Test equivalence between dot_product and flash attention + ring context parallelism"""

    cfg_cp = pyconfig.initialize(
        [sys.argv[0], get_test_config_path()],
        **self.config_arguments,
        attention="flash",
        context_parallel_strategy="ring",
        context_parallel_load_balance=context_parallel_load_balance,
        ici_context_parallelism=2,
        use_tokamax_splash=True,
        use_jax_splash=False,
        packing=packing,
        dtype="float32",
    )
    devices_array_cp = maxtext_utils.create_device_mesh(cfg_cp)
    mesh_cp = Mesh(devices_array_cp, cfg_cp.mesh_axes)
    lnx, decoder_segment_ids, decoder_positions, generic_state, mha_generic_output, _ = self._get_cp_generic_ref(
        cfg_cp.dtype, cfg_cp.max_target_length, packing=packing, need_grad=False
    )

    with nn_partitioning.axis_rules(cfg_cp.logical_axis_rules):
      attention_as_mha_flash_cp = Attention(
          config=cfg_cp,
          num_query_heads=cfg_cp.num_query_heads,
          num_kv_heads=cfg_cp.num_kv_heads,
          head_dim=cfg_cp.head_dim,
          max_target_length=cfg_cp.max_target_length,
          max_prefill_predict_length=cfg_cp.max_prefill_predict_length,
          inputs_q_shape=lnx.shape,
          inputs_kv_shape=lnx.shape,
          mesh=mesh_cp,
          attention_kernel="flash",
          dtype=cfg_cp.dtype,
          dropout_rate=cfg_cp.dropout_rate,
          model_mode=MODEL_MODE_PREFILL,
          rngs=self.nnx_rng,
      )
    nnx.update(attention_as_mha_flash_cp, generic_state)

    mha_generic_flash_cp_output = attention_test_util.forward_with_context_expert_parallelism(
        cfg_cp,
        mesh_cp,
        attention_as_mha_flash_cp,
        lnx,
        decoder_segment_ids,
        decoder_positions,
    )

    mha_generic_flash_cp_output = jax.device_get(mha_generic_flash_cp_output)

    self.assertTrue(
        jax.numpy.allclose(mha_generic_output, mha_generic_flash_cp_output, rtol=1e-02, atol=1e-02, equal_nan=False),
        msg="Logits from generic dot product and flash attention + ring context parallelism are not close. "
        f"context_parallel_load_balance={context_parallel_load_balance}, packing={packing}.",
    )

  @parameterized.named_parameters(
      {
          "testcase_name": "load_balance_dq_reduction_unroll",
          "context_parallel_load_balance": True,
          "max_target_length": 1024,
          "dq_reduction_steps": 3,
          "ring_scan_unroll": 2,
          "packing": False,
      },
      {
          "testcase_name": "packed_load_balance",
          "context_parallel_load_balance": True,
          "max_target_length": 512,
          "dq_reduction_steps": 0,
          "ring_scan_unroll": 1,
          "packing": True,
      },
  )
  @pytest.mark.tpu_only
  def test_tpu_flash_attention_ring_context_parallel_grad(
      self,
      context_parallel_load_balance,
      max_target_length,
      dq_reduction_steps,
      ring_scan_unroll,
      packing,
  ):
    """Test forward logit and gradient equivalence between dot_product and flash attention + ring context parallelism."""

    cfg_cp = pyconfig.initialize(
        [sys.argv[0], get_test_config_path()],
        **{**self.config_arguments, "max_target_length": max_target_length},
        attention="flash",
        context_parallel_strategy="ring",
        context_parallel_load_balance=context_parallel_load_balance,
        ici_context_parallelism=2,
        use_tokamax_splash=True,
        use_jax_splash=False,
        packing=packing,
        dtype="float32",
        dq_reduction_steps=dq_reduction_steps,
        ring_scan_unroll=ring_scan_unroll,
    )
    devices_array_cp = maxtext_utils.create_device_mesh(cfg_cp)
    mesh_cp = Mesh(devices_array_cp, cfg_cp.mesh_axes)
    lnx, decoder_segment_ids, decoder_positions, generic_state, generic_output, generic_grad = self._get_cp_generic_ref(
        cfg_cp.dtype, cfg_cp.max_target_length, packing=packing, need_grad=True
    )

    with nn_partitioning.axis_rules(cfg_cp.logical_axis_rules):
      attention_as_mha_flash_cp = Attention(
          config=cfg_cp,
          num_query_heads=cfg_cp.num_query_heads,
          num_kv_heads=cfg_cp.num_kv_heads,
          head_dim=cfg_cp.head_dim,
          max_target_length=cfg_cp.max_target_length,
          max_prefill_predict_length=cfg_cp.max_prefill_predict_length,
          inputs_q_shape=lnx.shape,
          inputs_kv_shape=lnx.shape,
          mesh=mesh_cp,
          attention_kernel="flash",
          dtype=cfg_cp.dtype,
          dropout_rate=cfg_cp.dropout_rate,
          model_mode=MODEL_MODE_PREFILL,
          rngs=self.nnx_rng,
      )
    nnx.update(attention_as_mha_flash_cp, generic_state)

    ring_gdef, ring_state = nnx.split(attention_as_mha_flash_cp)

    def ring_loss(state_in, x_in, seg_in, pos_in):
      if context_parallel_load_balance:
        context_parallel_size = cfg_cp.ici_context_parallelism
        x_in = max_utils.reorder_sequence(x_in, cp_size=context_parallel_size)
        ring_decoder_segment_ids = max_utils.reorder_sequence(seg_in, cp_size=context_parallel_size)
        ring_decoder_positions = max_utils.reorder_sequence(pos_in, cp_size=context_parallel_size)
      else:
        ring_decoder_segment_ids = seg_in
        ring_decoder_positions = pos_in
      output, _ = nnx.merge(ring_gdef, state_in)(
          x_in,
          x_in,
          decoder_segment_ids=ring_decoder_segment_ids,
          inputs_positions=ring_decoder_positions,
          deterministic=True,
          model_mode=MODEL_MODE_TRAIN,
      )
      return jnp.mean(output.astype(jnp.float32) ** 2), output

    with jax.set_mesh(mesh_cp), nn_partitioning.axis_rules(cfg_cp.logical_axis_rules):
      (_, ring_output), ring_grad = jax.jit(jax.value_and_grad(ring_loss, argnums=1, has_aux=True))(
          ring_state, lnx, decoder_segment_ids, decoder_positions
      )
    if context_parallel_load_balance and cfg_cp.ici_context_parallelism > 1:
      ring_output = max_utils.reorder_sequence(
          tensor=ring_output, cp_size=cfg_cp.ici_context_parallelism, seq_dim=1, to_contiguous=True
      )
    ring_output = jax.device_get(ring_output)
    ring_grad = jax.device_get(ring_grad)

    self.assertTrue(
        jax.numpy.allclose(generic_output, ring_output, rtol=1e-02, atol=1e-02, equal_nan=False),
        msg="Logits from generic dot product and flash attention + ring context parallelism are not close. "
        f"context_parallel_load_balance={context_parallel_load_balance}, packing={packing}.",
    )
    self.assertTrue(
        jax.numpy.allclose(generic_grad, ring_grad, rtol=1e-02, atol=1e-06, equal_nan=False),
        msg="Input gradients from generic dot product and flash attention + ring context parallelism are not close. "
        f"context_parallel_load_balance={context_parallel_load_balance}, "
        f"dq_reduction_steps={dq_reduction_steps}, ring_scan_unroll={ring_scan_unroll}, packing={packing}.",
    )

  def _ulysses_test_config(self, ici_context_parallelism, packing=False, attention_type="global", **heads):
    return pyconfig.initialize(
        [sys.argv[0], get_test_config_path()],
        **{**self.config_arguments, **heads},
        attention="flash",
        attention_type=attention_type,
        context_parallel_strategy="ulysses",
        context_parallel_load_balance=False,
        ici_context_parallelism=ici_context_parallelism,
        use_tokamax_splash=True,
        use_jax_splash=False,
        packing=packing,
        dtype="float32",
    )

  def _ulysses_test_modules(self, cfg_cp, mesh_cp, lnx, build_generic=False):
    """Builds the dot-product reference (when requested) and the Ulysses flash attention modules."""
    attention_as_mha_generic = None
    if build_generic:
      attention_as_mha_generic = Attention(
          config=self.cfg,
          num_query_heads=cfg_cp.num_query_heads,
          num_kv_heads=cfg_cp.num_kv_heads,
          head_dim=cfg_cp.head_dim,
          max_target_length=cfg_cp.max_target_length,
          max_prefill_predict_length=cfg_cp.max_prefill_predict_length,
          inputs_q_shape=lnx.shape,
          inputs_kv_shape=lnx.shape,
          mesh=self.mesh,
          attention_kernel="dot_product",
          dtype=cfg_cp.dtype,
          dropout_rate=cfg_cp.dropout_rate,
          rngs=self.nnx_rng,
      )
    with nn_partitioning.axis_rules(cfg_cp.logical_axis_rules):
      attention_as_mha_flash_cp = Attention(
          config=cfg_cp,
          num_query_heads=cfg_cp.num_query_heads,
          num_kv_heads=cfg_cp.num_kv_heads,
          head_dim=cfg_cp.head_dim,
          max_target_length=cfg_cp.max_target_length,
          max_prefill_predict_length=cfg_cp.max_prefill_predict_length,
          inputs_q_shape=lnx.shape,
          inputs_kv_shape=lnx.shape,
          mesh=mesh_cp,
          attention_kernel="flash",
          dtype=cfg_cp.dtype,
          dropout_rate=cfg_cp.dropout_rate,
          model_mode=MODEL_MODE_PREFILL,
          rngs=self.nnx_rng,
      )
    return attention_as_mha_generic, attention_as_mha_flash_cp

  @parameterized.named_parameters(
      {"testcase_name": "ulysses_size_2", "ici_context_parallelism": 2, "packing": False},
      {"testcase_name": "ulysses_size_4", "ici_context_parallelism": 4, "packing": False},
      {"testcase_name": "ulysses_size_4_packed", "ici_context_parallelism": 4, "packing": True},
      # 2 KV heads at Ulysses size 4: each KV head is repeated to two context ranks.
      {
          "testcase_name": "ulysses_size_4_packed_kv_repeated",
          "ici_context_parallelism": 4,
          "packing": True,
          "kv_heads": 2,
      },
      # Global MQA (1 KV head) at Ulysses size 4: the single KV head is repeated across all 4 context ranks.
      {
          "testcase_name": "ulysses_size_4_packed_mqa",
          "ici_context_parallelism": 4,
          "packing": True,
          "kv_heads": 1,
      },
      {
          "testcase_name": "ulysses_size_4_full",
          "ici_context_parallelism": 4,
          "packing": False,
          "attention_type": "full",
      },
      {
          "testcase_name": "ulysses_size_4_full_packed",
          "ici_context_parallelism": 4,
          "packing": True,
          "attention_type": "full",
      },
  )
  @pytest.mark.tpu_only
  def test_tpu_flash_attention_ulysses_context_parallel(
      self,
      ici_context_parallelism,
      packing,
      kv_heads=None,
      attention_type="global",
  ):
    """Tests forward logits and input-gradient parity between dot_product and Ulysses flash CP."""

    heads = {} if kv_heads is None else {"base_num_query_heads": 8, "base_num_kv_heads": kv_heads}
    cfg_cp = self._ulysses_test_config(ici_context_parallelism, packing=packing, attention_type=attention_type, **heads)
    devices_array_cp = maxtext_utils.create_device_mesh(cfg_cp)
    mesh_cp = Mesh(devices_array_cp, cfg_cp.mesh_axes)
    ref_overrides = {**heads, **({} if attention_type == "global" else {"attention_type": attention_type})}
    lnx, decoder_segment_ids, decoder_positions, generic_state, mha_generic_output, generic_grad = (
        self._get_cp_generic_ref(cfg_cp.dtype, cfg_cp.max_target_length, packing=packing, need_grad=True, **ref_overrides)
    )
    _, attention_as_mha_flash_cp = self._ulysses_test_modules(cfg_cp, mesh_cp, lnx)
    nnx.update(attention_as_mha_flash_cp, generic_state)

    ulysses_gdef, ulysses_state = nnx.split(attention_as_mha_flash_cp)

    def ulysses_loss(state_in, x_in, seg_in, pos_in):
      output, _ = nnx.merge(ulysses_gdef, state_in)(
          x_in,
          x_in,
          decoder_segment_ids=seg_in,
          inputs_positions=pos_in,
          deterministic=True,
          model_mode=MODEL_MODE_TRAIN,
      )
      return jnp.mean(output.astype(jnp.float32) ** 2), output

    with jax.set_mesh(mesh_cp), nn_partitioning.axis_rules(cfg_cp.logical_axis_rules):
      (_, mha_generic_flash_cp_output), ulysses_grad = jax.jit(jax.value_and_grad(ulysses_loss, argnums=1, has_aux=True))(
          ulysses_state, lnx, decoder_segment_ids, decoder_positions
      )
    mha_generic_flash_cp_output = jax.device_get(mha_generic_flash_cp_output)
    ulysses_grad = jax.device_get(ulysses_grad)

    self.assertTrue(
        jax.numpy.allclose(mha_generic_output, mha_generic_flash_cp_output, rtol=1e-02, atol=1e-02, equal_nan=False),
        msg="Logits from generic dot product and flash attention + Ulysses context parallelism are not close. "
        f"ici_context_parallelism={ici_context_parallelism}, packing={packing}, attention_type={attention_type}.",
    )
    self.assertTrue(
        jax.numpy.allclose(generic_grad, ulysses_grad, rtol=1e-02, atol=1e-06, equal_nan=False),
        msg="Input gradients from generic dot product and flash attention + Ulysses context parallelism are not close. "
        f"ici_context_parallelism={ici_context_parallelism}, packing={packing}, attention_type={attention_type}.",
    )

  @pytest.mark.tpu_only
  def test_tpu_flash_attention_ulysses_hlo_uses_all_to_all(self):
    """Checks compiled TPU Ulysses attention HLO uses all-to-all collectives."""

    cfg_cp = self._ulysses_test_config(4)
    devices_array_cp = maxtext_utils.create_device_mesh(cfg_cp)
    mesh_cp = Mesh(devices_array_cp, cfg_cp.mesh_axes)
    lnx, decoder_segment_ids, decoder_positions = self.get_data(cfg_cp.dtype)
    _, attention_as_mha_flash_cp = self._ulysses_test_modules(cfg_cp, mesh_cp, lnx)

    def attention_forward(x, pos, seg):
      output, _ = attention_as_mha_flash_cp(
          x,
          x,
          decoder_segment_ids=seg,
          inputs_positions=pos,
          deterministic=True,
          model_mode=MODEL_MODE_TRAIN,
      )
      return output

    def attention_loss(x, pos, seg):
      return jnp.sum(attention_forward(x, pos, seg).astype(jnp.float32))

    hlo_texts = []
    for lowered_fn in (attention_forward, jax.grad(attention_loss)):
      # The mesh and axis-rules contexts wrap the jit from outside because
      # jax.set_mesh raises inside a traced function, and the output keeps its
      # natural sequence sharding so the only full-sequence gathers in the
      # program are the ones the attention path itself emits.
      with jax.set_mesh(mesh_cp), nn_partitioning.axis_rules(cfg_cp.logical_axis_rules):
        input_sharding = NamedSharding(
            mesh_cp,
            nn_partitioning.logical_to_mesh_axes(
                ("activation_batch", "activation_length", "activation_embed"), nn_partitioning.get_axis_rules()
            ),
        )
        metadata_sharding = NamedSharding(
            mesh_cp, nn_partitioning.logical_to_mesh_axes((None, "activation_length"), nn_partitioning.get_axis_rules())
        )
        lowered = jax.jit(lowered_fn).lower(
            jax.device_put(lnx, input_sharding),
            jax.device_put(decoder_positions, metadata_sharding),
            jax.device_put(decoder_segment_ids, metadata_sharding),
        )
        hlo_texts.append(lowered.compile().as_text())

    sequence_lengths = (cfg_cp.max_target_length,)
    for hlo_text in hlo_texts:
      self.assertGreater(len(hlo_test_utils.collective_lines(hlo_text, "all-to-all")), 0)
      self.assertLen(hlo_test_utils.attention_sequence_all_gather_lines(hlo_text, sequence_lengths), 0)
      # The int32 segment-ID gathers are the only intended full-sequence gathers.
      self.assertGreater(
          len(hlo_test_utils.attention_sequence_all_gather_lines(hlo_text, sequence_lengths, dtypes=("s32",))), 0
      )
      self.assertLen(hlo_test_utils.collective_lines(hlo_text, "collective-permute"), 0)

  def _usp_test_config(self, packing=False, context_parallel_load_balance=False):
    return pyconfig.initialize(
        [sys.argv[0], get_test_config_path()],
        **self.config_arguments,
        attention="flash",
        context_parallel_strategy="usp",
        context_parallel_load_balance=context_parallel_load_balance,
        ici_context_parallelism=2,
        ici_context_usp_ulysses_parallelism=2,
        use_tokamax_splash=True,
        use_jax_splash=False,
        packing=packing,
        dtype="float32",
    )

  @parameterized.named_parameters(
      {"testcase_name": "usp_2x2", "context_parallel_load_balance": False, "packing": False},
      {"testcase_name": "usp_2x2_packed_load_balance", "context_parallel_load_balance": True, "packing": True},
  )
  @pytest.mark.tpu_only
  def test_tpu_flash_attention_usp_context_parallel(self, context_parallel_load_balance, packing):
    """Tests forward logits and input-gradient parity between dot_product and USP flash CP."""

    cfg_cp = self._usp_test_config(packing=packing, context_parallel_load_balance=context_parallel_load_balance)
    devices_array_cp = maxtext_utils.create_device_mesh(cfg_cp)
    mesh_cp = Mesh(devices_array_cp, cfg_cp.mesh_axes)
    lnx, decoder_segment_ids, decoder_positions, generic_state, mha_generic_output, generic_grad = (
        self._get_cp_generic_ref(cfg_cp.dtype, cfg_cp.max_target_length, packing=packing, need_grad=True)
    )
    _, attention_as_mha_flash_cp = self._ulysses_test_modules(cfg_cp, mesh_cp, lnx)
    nnx.update(attention_as_mha_flash_cp, generic_state)

    usp_gdef, usp_state = nnx.split(attention_as_mha_flash_cp)

    def usp_loss(state_in, x_in, seg_in, pos_in):
      if context_parallel_load_balance:
        context_parallel_size = cfg_cp.ici_context_parallelism
        x_in = max_utils.reorder_sequence(x_in, cp_size=context_parallel_size)
        usp_decoder_segment_ids = max_utils.reorder_sequence(seg_in, cp_size=context_parallel_size)
        usp_decoder_positions = max_utils.reorder_sequence(pos_in, cp_size=context_parallel_size)
      else:
        usp_decoder_segment_ids = seg_in
        usp_decoder_positions = pos_in
      output, _ = nnx.merge(usp_gdef, state_in)(
          x_in,
          x_in,
          decoder_segment_ids=usp_decoder_segment_ids,
          inputs_positions=usp_decoder_positions,
          deterministic=True,
          model_mode=MODEL_MODE_TRAIN,
      )
      return jnp.mean(output.astype(jnp.float32) ** 2), output

    with jax.set_mesh(mesh_cp), nn_partitioning.axis_rules(cfg_cp.logical_axis_rules):
      (_, mha_generic_flash_cp_output), usp_grad = jax.jit(jax.value_and_grad(usp_loss, argnums=1, has_aux=True))(
          usp_state, lnx, decoder_segment_ids, decoder_positions
      )
    if context_parallel_load_balance and cfg_cp.ici_context_parallelism > 1:
      mha_generic_flash_cp_output = max_utils.reorder_sequence(
          tensor=mha_generic_flash_cp_output,
          cp_size=cfg_cp.ici_context_parallelism,
          seq_dim=1,
          to_contiguous=True,
      )
    mha_generic_flash_cp_output = jax.device_get(mha_generic_flash_cp_output)
    usp_grad = jax.device_get(usp_grad)

    self.assertTrue(
        jax.numpy.allclose(mha_generic_output, mha_generic_flash_cp_output, rtol=1e-02, atol=1e-02, equal_nan=False),
        msg="Logits from generic dot product and flash attention + USP context parallelism are not close. "
        f"context_parallel_load_balance={context_parallel_load_balance}, packing={packing}.",
    )
    self.assertTrue(
        jax.numpy.allclose(generic_grad, usp_grad, rtol=1e-02, atol=1e-06, equal_nan=False),
        msg="Input gradients from generic dot product and flash attention + USP context parallelism are not close. "
        f"context_parallel_load_balance={context_parallel_load_balance}, packing={packing}.",
    )

  @pytest.mark.tpu_only
  def test_tpu_flash_attention_usp_hlo_uses_all_to_all_and_permute(self):
    """Checks compiled TPU USP attention HLO uses all-to-all and collective-permute."""

    cfg_cp = self._usp_test_config()
    devices_array_cp = maxtext_utils.create_device_mesh(cfg_cp)
    mesh_cp = Mesh(devices_array_cp, cfg_cp.mesh_axes)
    lnx, decoder_segment_ids, decoder_positions = self.get_data(cfg_cp.dtype)
    _, attention_as_mha_flash_cp = self._ulysses_test_modules(cfg_cp, mesh_cp, lnx)

    def attention_forward(x, pos, seg):
      output, _ = attention_as_mha_flash_cp(
          x,
          x,
          decoder_segment_ids=seg,
          inputs_positions=pos,
          deterministic=True,
          model_mode=MODEL_MODE_TRAIN,
      )
      return output

    def attention_loss(x, pos, seg):
      return jnp.sum(attention_forward(x, pos, seg).astype(jnp.float32))

    hlo_texts = []
    for lowered_fn in (attention_forward, jax.grad(attention_loss)):
      # The mesh and axis-rules contexts wrap the jit from outside because
      # jax.set_mesh raises inside a traced function, and the output keeps its
      # natural sequence sharding so the only full-sequence gathers in the
      # program are the ones the attention path itself emits.
      with jax.set_mesh(mesh_cp), nn_partitioning.axis_rules(cfg_cp.logical_axis_rules):
        input_sharding = NamedSharding(
            mesh_cp,
            nn_partitioning.logical_to_mesh_axes(
                ("activation_batch", "activation_length", "activation_embed"), nn_partitioning.get_axis_rules()
            ),
        )
        metadata_sharding = NamedSharding(
            mesh_cp, nn_partitioning.logical_to_mesh_axes((None, "activation_length"), nn_partitioning.get_axis_rules())
        )
        lowered = jax.jit(lowered_fn).lower(
            jax.device_put(lnx, input_sharding),
            jax.device_put(decoder_positions, metadata_sharding),
            jax.device_put(decoder_segment_ids, metadata_sharding),
        )
        hlo_texts.append(lowered.compile().as_text())

    full_sequence_length = cfg_cp.max_target_length
    ring_local_sequence_length = full_sequence_length // cfg_cp.ici_context_parallelism
    # The gradient program legitimately all-gathers the shared input's gradient
    # over the Ulysses axis, so the ring-local length is only checked in the
    # forward program.
    sequence_lengths_per_program = ((full_sequence_length, ring_local_sequence_length), (full_sequence_length,))
    for hlo_text, sequence_lengths in zip(hlo_texts, sequence_lengths_per_program):
      self.assertGreater(len(hlo_test_utils.collective_lines(hlo_text, "all-to-all")), 0)
      self.assertGreater(len(hlo_test_utils.collective_lines(hlo_text, "collective-permute")), 0)
      self.assertLen(hlo_test_utils.attention_sequence_all_gather_lines(hlo_text, sequence_lengths), 0)
      # The int32 segment-ID gather over the Ulysses axis spans one ring-local
      # sequence block; it is the only intended sequence all-gather.
      self.assertGreater(
          len(
              hlo_test_utils.attention_sequence_all_gather_lines(hlo_text, (ring_local_sequence_length,), dtypes=("s32",))
          ),
          0,
      )
      self.assertLen(
          hlo_test_utils.attention_sequence_all_gather_lines(hlo_text, (full_sequence_length,), dtypes=("s32",)), 0
      )

  def test_dot_product_cache_axis_order(self):
    all_axis_orders = tuple(itertools.permutations(range(4)))
    for axis_order in random.choices(all_axis_orders, k=2):
      self.dot_product_attention_helper(prefill_cache_axis_order=axis_order, ar_cache_axis_order=axis_order)
      print(f"passed test for {axis_order=}")

  def dot_product_attention_helper(self, prefill_cache_axis_order, ar_cache_axis_order):
    for compute_axis_order in [(0, 1, 2, 3), (0, 2, 1, 3)]:
      self._dot_product_attention(
          prefill_cache_axis_order,
          ar_cache_axis_order,
          compute_axis_order=compute_axis_order,
      )
      print(f"passed subtest for {compute_axis_order=}")

  def _dot_product_attention(
      self,
      prefill_cache_axis_order,
      ar_cache_axis_order,
      compute_axis_order,
  ):
    """Test equalvant between different layout control in dot_product"""

    rtol, atol = 1e-02, 1e-02

    config = pyconfig.initialize(
        [sys.argv[0], get_test_config_path()],
        **{**self.config_arguments, "attention": "dot_product"},
    )

    prefill_length = config.max_prefill_predict_length
    decode_total_length = config.max_target_length
    lnx, decoder_segment_ids, decoder_positions = self.get_structured_data(config.dtype)
    lnx_prefill = lnx[:, 0:prefill_length, :]
    decoder_segment_ids_prefill = decoder_segment_ids[:, 0:prefill_length]
    decoder_positions_prefill = decoder_positions[:, 0:prefill_length]

    dummy_inputs_q = jnp.ones((self.global_batch_size, config.max_target_length, config.base_emb_dim))
    dummy_inputs_kv = jnp.ones((self.global_batch_size, config.max_target_length, config.base_emb_dim))
    attention_w_layout = Attention(
        mesh=self.mesh,
        config=config,
        num_query_heads=config.num_query_heads,
        num_kv_heads=config.num_kv_heads,
        head_dim=config.head_dim,
        inputs_q_shape=dummy_inputs_q.shape,
        inputs_kv_shape=dummy_inputs_kv.shape,
        max_target_length=config.max_target_length,
        max_prefill_predict_length=config.max_prefill_predict_length,
        attention_kernel=config.attention,
        dtype=config.dtype,
        prefill_cache_axis_order=prefill_cache_axis_order,
        ar_cache_axis_order=ar_cache_axis_order,
        compute_axis_order=compute_axis_order,
        model_mode=MODEL_MODE_PREFILL,
        rngs=self.nnx_rng,
    )

    @nnx.jit(static_argnames=("model_mode",))
    def run_attn(mod, x, seg, pos, model_mode):
      return mod(
          x,
          x,
          decoder_segment_ids=seg,
          inputs_positions=pos,
          deterministic=True,
          model_mode=model_mode,
      )[0]

    attention_w_layout_full = run_attn(attention_w_layout, lnx, decoder_segment_ids, decoder_positions, MODEL_MODE_TRAIN)

    attention_w_layout_prefill = run_attn(
        attention_w_layout,
        lnx_prefill,
        decoder_segment_ids_prefill,
        decoder_positions_prefill,
        MODEL_MODE_PREFILL,
    )
    self.assertTrue(
        jax.numpy.allclose(
            attention_w_layout_full[:, :prefill_length, :],
            attention_w_layout_prefill,
            rtol=rtol,
            atol=atol,
            equal_nan=False,
        )
    )

    for idx in range(prefill_length, min(prefill_length + 3, decode_total_length)):
      lnx_idx = lnx[:, idx : idx + 1, :]
      decoder_positions_idx = decoder_positions[:, idx : idx + 1]

      attention_w_layout_idx = run_attn(
          attention_w_layout, lnx_idx, None, decoder_positions_idx, MODEL_MODE_AUTOREGRESSIVE
      )

      attention_w_layout_full_this_idx = attention_w_layout_full[:, idx : idx + 1, :]
      self.assertTrue(attention_w_layout_full_this_idx.shape == attention_w_layout_idx.shape)
      self.assertTrue(
          jax.numpy.allclose(
              attention_w_layout_full_this_idx, attention_w_layout_idx, rtol=rtol, atol=atol, equal_nan=False
          )
      )

  def test_dot_product_reshape_q(self):
    for compute_axis_order in [(0, 1, 2, 3), (0, 2, 1, 3)]:
      self._dot_product_attention_reshape_q(
          compute_axis_order=compute_axis_order,
      )
      print(f"test passed for compute_axis_order: {compute_axis_order}")

  def _dot_product_attention_reshape_q(self, compute_axis_order):
    """Test equalvant between q and reshape q in dot_product"""

    rtol, atol = 1e-02, 1e-02

    config = pyconfig.initialize(
        [sys.argv[0], get_test_config_path()],
        **{**self.config_arguments, "attention": "dot_product"},
    )

    prefill_length = config.max_prefill_predict_length
    decode_total_length = config.max_target_length
    lnx, decoder_segment_ids, decoder_positions = self.get_structured_data(config.dtype)

    lnx_prefill = lnx[:, 0:prefill_length, :]
    decoder_segment_ids_prefill = decoder_segment_ids[:, 0:prefill_length]
    decoder_positions_prefill = decoder_positions[:, 0:prefill_length]

    dummy_inputs_q = jnp.ones((self.global_batch_size, config.max_target_length, config.base_emb_dim))
    dummy_inputs_kv = jnp.ones((self.global_batch_size, config.max_target_length, config.base_emb_dim))

    attention_wo_reshape_q = Attention(
        mesh=self.mesh,
        config=config,
        num_query_heads=config.num_query_heads,
        num_kv_heads=config.num_kv_heads,
        head_dim=config.head_dim,
        max_target_length=config.max_target_length,
        max_prefill_predict_length=config.max_prefill_predict_length,
        inputs_q_shape=dummy_inputs_q.shape,
        inputs_kv_shape=dummy_inputs_kv.shape,
        attention_kernel=config.attention,
        dtype=config.dtype,
        compute_axis_order=compute_axis_order,
        reshape_q=False,
        model_mode=MODEL_MODE_PREFILL,
        rngs=self.nnx_rng,
    )

    attention_w_reshape_q = Attention(
        mesh=self.mesh,
        config=config,
        num_query_heads=config.num_query_heads,
        num_kv_heads=config.num_kv_heads,
        head_dim=config.head_dim,
        max_target_length=config.max_target_length,
        max_prefill_predict_length=config.max_prefill_predict_length,
        inputs_q_shape=dummy_inputs_q.shape,
        inputs_kv_shape=dummy_inputs_kv.shape,
        attention_kernel=config.attention,
        dtype=config.dtype,
        compute_axis_order=compute_axis_order,
        reshape_q=True,
        model_mode=MODEL_MODE_PREFILL,
        rngs=self.nnx_rng,
    )

    attention_wo_reshape_q_state = nnx.state(attention_wo_reshape_q)
    nnx.update(attention_w_reshape_q, attention_wo_reshape_q_state)

    @nnx.jit(static_argnames=("model_mode",))
    def run_attn(mod, x, seg, pos, model_mode):
      return mod(
          x,
          x,
          decoder_segment_ids=seg,
          inputs_positions=pos,
          deterministic=True,
          model_mode=model_mode,
      )[0]

    attention_wo_reshape_q_full = run_attn(
        attention_wo_reshape_q, lnx, decoder_segment_ids, decoder_positions, MODEL_MODE_TRAIN
    )

    attention_w_reshape_q_full = run_attn(
        attention_w_reshape_q, lnx, decoder_segment_ids, decoder_positions, MODEL_MODE_TRAIN
    )

    attention_wo_reshape_q_prefill = run_attn(
        attention_wo_reshape_q,
        lnx_prefill,
        decoder_segment_ids_prefill,
        decoder_positions_prefill,
        MODEL_MODE_PREFILL,
    )
    self.assertTrue(
        jax.numpy.allclose(
            attention_wo_reshape_q_full[:, :prefill_length, :],
            attention_wo_reshape_q_prefill,
            rtol=rtol,
            atol=atol,
            equal_nan=False,
        )
    )

    attention_w_reshape_q_prefill = run_attn(
        attention_w_reshape_q,
        lnx_prefill,
        decoder_segment_ids_prefill,
        decoder_positions_prefill,
        MODEL_MODE_PREFILL,
    )
    self.assertTrue(
        jax.numpy.allclose(
            attention_w_reshape_q_full[:, :prefill_length, :],
            attention_w_reshape_q_prefill,
            rtol=rtol,
            atol=atol,
            equal_nan=False,
        )
    )

    self.assertTrue(
        jax.numpy.allclose(
            attention_wo_reshape_q_prefill,
            attention_w_reshape_q_prefill,
            rtol=rtol,
            atol=atol,
            equal_nan=False,
        )
    )
    self.assertTrue(
        jax.numpy.allclose(
            attention_wo_reshape_q_full[:, :prefill_length, :],
            attention_w_reshape_q_full[:, :prefill_length, :],
            rtol=rtol,
            atol=atol,
            equal_nan=False,
        )
    )

    for idx in range(prefill_length, min(prefill_length + 3, decode_total_length)):
      lnx_idx = lnx[:, idx : idx + 1, :]
      decoder_positions_idx = decoder_positions[:, idx : idx + 1]

      attention_wo_reshape_q_idx = run_attn(
          attention_wo_reshape_q, lnx_idx, None, decoder_positions_idx, MODEL_MODE_AUTOREGRESSIVE
      )

      attention_wo_reshape_q_full_this_idx = attention_wo_reshape_q_full[:, idx : idx + 1, :]
      self.assertTrue(attention_wo_reshape_q_full_this_idx.shape == attention_wo_reshape_q_idx.shape)
      self.assertTrue(
          jax.numpy.allclose(
              attention_wo_reshape_q_full_this_idx, attention_wo_reshape_q_idx, rtol=rtol, atol=atol, equal_nan=False
          )
      )

      attention_w_reshape_q_idx = run_attn(
          attention_w_reshape_q, lnx_idx, None, decoder_positions_idx, MODEL_MODE_AUTOREGRESSIVE
      )

      attention_w_reshape_q_full_this_idx = attention_w_reshape_q_full[:, idx : idx + 1, :]
      self.assertTrue(attention_w_reshape_q_full_this_idx.shape == attention_w_reshape_q_idx.shape)
      self.assertTrue(
          jax.numpy.allclose(
              attention_w_reshape_q_full_this_idx, attention_w_reshape_q_idx, rtol=rtol, atol=atol, equal_nan=False
          )
      )

      self.assertTrue(
          jax.numpy.allclose(attention_w_reshape_q_idx, attention_wo_reshape_q_idx, rtol=rtol, atol=atol, equal_nan=False)
      )

  def test_sliding_window_attention(self):
    """Test sliding window attention"""

    lnx, decoder_segment_ids, decoder_positions = self.get_structured_data(self.dtype)

    dummy_inputs_q = jnp.ones((self.global_batch_size, self.max_target_length, self.embed_dim))
    dummy_inputs_kv = jnp.ones((self.global_batch_size, self.max_target_length, self.embed_dim))

    # Global Attention
    global_attn = Attention(
        config=self.cfg,
        num_query_heads=self.num_query_heads,
        num_kv_heads=self.num_kv_heads,
        head_dim=self.head_dim,
        max_target_length=self.max_target_length,
        max_prefill_predict_length=self.max_prefill_predict_length,
        mesh=self.mesh,
        inputs_q_shape=dummy_inputs_q.shape,
        inputs_kv_shape=dummy_inputs_kv.shape,
        attention_kernel="dot_product",
        dtype=self.dtype,
        dropout_rate=self.cfg.dropout_rate,
        attention_type=AttentionType.GLOBAL,
        model_mode=MODEL_MODE_TRAIN,
        rngs=self.nnx_rng,
    )

    # Attention with sliding window of size 8
    sliding_attn = Attention(
        config=self.cfg,
        num_query_heads=self.num_query_heads,
        num_kv_heads=self.num_kv_heads,
        head_dim=self.head_dim,
        max_target_length=self.max_target_length,
        max_prefill_predict_length=self.max_prefill_predict_length,
        mesh=self.mesh,
        inputs_q_shape=dummy_inputs_q.shape,
        inputs_kv_shape=dummy_inputs_kv.shape,
        attention_kernel="dot_product",
        dtype=self.dtype,
        dropout_rate=self.cfg.dropout_rate,
        attention_type=AttentionType.LOCAL_SLIDING,
        sliding_window_size=8,
        model_mode=MODEL_MODE_TRAIN,
        rngs=self.nnx_rng,
    )

    # To share parameters, we copy the state from sliding_attn to global_attn.
    sliding_attn_state = nnx.state(sliding_attn)
    nnx.update(global_attn, sliding_attn_state)

    global_attn_output, _ = global_attn(
        lnx,
        lnx,
        decoder_segment_ids=decoder_segment_ids,
        inputs_positions=decoder_positions,
        deterministic=True,
        model_mode=MODEL_MODE_TRAIN,
    )

    sliding_window_output, _ = sliding_attn(
        lnx,
        lnx,
        decoder_segment_ids=decoder_segment_ids,
        inputs_positions=decoder_positions,
        deterministic=True,
        model_mode=MODEL_MODE_TRAIN,
    )

    # Test if sliding window attention is different from global attention
    self.assertFalse(
        jax.numpy.allclose(
            sliding_window_output.astype(jnp.bfloat16), global_attn_output.astype(jnp.bfloat16), rtol=1e-04, atol=1e-04
        )
    )

    # Attention with sliding window of size max_target_length
    # This should be equivalent to global attention.
    sliding_attn_full_window = Attention(
        config=self.cfg,
        num_query_heads=self.num_query_heads,
        num_kv_heads=self.num_kv_heads,
        head_dim=self.head_dim,
        max_target_length=self.max_target_length,
        max_prefill_predict_length=self.max_prefill_predict_length,
        mesh=self.mesh,
        inputs_q_shape=dummy_inputs_q.shape,
        inputs_kv_shape=dummy_inputs_kv.shape,
        attention_kernel="dot_product",
        dtype=self.dtype,
        dropout_rate=self.cfg.dropout_rate,
        attention_type=AttentionType.LOCAL_SLIDING,
        sliding_window_size=self.max_target_length,
        model_mode=MODEL_MODE_TRAIN,
        rngs=self.nnx_rng,
    )

    nnx.update(sliding_attn_full_window, sliding_attn_state)

    sliding_window_output_full, _ = sliding_attn_full_window(
        lnx,
        lnx,
        decoder_segment_ids=decoder_segment_ids,
        inputs_positions=decoder_positions,
        deterministic=True,
        model_mode=MODEL_MODE_TRAIN,
    )

    print(f"{sliding_window_output_full.astype(jnp.bfloat16)=}")
    print(f"{global_attn_output.astype(jnp.bfloat16)=}")

    # Test if sliding window attention with max_target_length size is the same as global attention
    self.assertTrue(
        jax.numpy.allclose(
            sliding_window_output_full.astype(jnp.bfloat16),
            global_attn_output.astype(jnp.bfloat16),
            rtol=1e-04,
            atol=1e-04,
        )
    )

  @staticmethod
  def _stub_tpu_inference_attention(mock_rpa_ops=None, mock_dcp_forward=None, mock_quantize_kv=None):
    """Creates stubbed tpu_inference modules for testing forward_serve_vllm."""
    pkg = types.ModuleType("tpu_inference")
    layers = types.ModuleType("tpu_inference.layers")
    common = types.ModuleType("tpu_inference.layers.common")
    attn_iface = types.ModuleType("tpu_inference.layers.common.attention_interface")
    cp_attn = types.ModuleType("tpu_inference.layers.common.cp_attention")
    quant_mod = types.ModuleType("tpu_inference.layers.common.quantization")
    attn_iface.sharded_ragged_paged_attention = mock_rpa_ops or mock.MagicMock()
    cp_attn.dcp_forward = mock_dcp_forward or mock.MagicMock()
    if mock_quantize_kv is None:

      def _default_quantize_kv(dtype, key, value=None, k_scale=1.0, v_scale=1.0):
        finfo = jnp.finfo(dtype)
        k_q = jnp.clip(key / k_scale, float(finfo.min), float(finfo.max)).astype(dtype)
        v_q = None if value is None else jnp.clip(value / v_scale, float(finfo.min), float(finfo.max)).astype(dtype)
        return k_q, v_q

      quant_mod.quantize_kv = mock.MagicMock(side_effect=_default_quantize_kv)
    else:
      quant_mod.quantize_kv = mock_quantize_kv
    return {
        "tpu_inference": pkg,
        "tpu_inference.layers": layers,
        "tpu_inference.layers.common": common,
        "tpu_inference.layers.common.attention_interface": attn_iface,
        "tpu_inference.layers.common.cp_attention": cp_attn,
        "tpu_inference.layers.common.quantization": quant_mod,
    }

  def test_forward_serve_vllm(self):
    """Tests the forward_serve_vllm method with mocked RPA attention."""
    mock_sharded_ragged_paged_attention = mock.MagicMock()
    # Setup config for vLLM RPA
    vllm_config_arguments = self.config_arguments.copy()
    vllm_config_arguments["attention"] = "vllm_rpa"
    vllm_config_arguments["chunk_attn_window_size"] = 128
    config = pyconfig.initialize(
        [sys.argv[0], get_test_config_path()],
        **vllm_config_arguments,
    )

    seq_len = self.max_target_length

    # Create Attention instance
    dummy_inputs_q = jnp.ones((self.global_batch_size, seq_len, self.embed_dim))
    dummy_inputs_kv = jnp.ones((self.global_batch_size, seq_len, self.embed_dim))
    attention_vllm = Attention(
        config=config,
        num_query_heads=self.num_query_heads,
        num_kv_heads=self.num_kv_heads,
        head_dim=self.head_dim,
        max_target_length=self.max_target_length,
        max_prefill_predict_length=self.max_prefill_predict_length,
        inputs_q_shape=dummy_inputs_q.shape,
        inputs_kv_shape=dummy_inputs_kv.shape,
        mesh=self.mesh,
        attention_kernel="dot_product",
        dtype=self.dtype,
        model_mode=MODEL_MODE_AUTOREGRESSIVE,
        rngs=self.nnx_rng,
    )

    # Prepare inputs
    lnx, decoder_segment_ids, decoder_positions = self.get_structured_data(self.dtype)
    mock_kv_cache = [jnp.ones((1,))]

    mock_attention_metadata = mock.Mock()
    mock_attention_metadata.seq_lens = jnp.array([1] * self.global_batch_size)
    mock_attention_metadata.block_tables = jnp.array([[0]] * self.global_batch_size)
    mock_attention_metadata.query_start_loc = jnp.array(list(range(self.global_batch_size)))
    mock_attention_metadata.request_distribution = jnp.array([self.global_batch_size])

    # Mock the return value of sharded_ragged_paged_attention
    total_tokens = self.global_batch_size * seq_len
    mock_output_shape = (total_tokens, self.num_query_heads, self.head_dim)
    mock_output = jnp.ones(mock_output_shape, dtype=self.dtype)
    mock_updated_kv_cache = [jnp.zeros((1,))]

    mock_sharded_ragged_paged_attention.return_value = (mock_output, mock_updated_kv_cache)

    with mock.patch.dict(
        sys.modules, self._stub_tpu_inference_attention(mock_rpa_ops=mock_sharded_ragged_paged_attention)
    ):
      # Call the attention layer
      output, updated_kv_cache = attention_vllm(
          lnx,
          lnx,
          decoder_segment_ids=decoder_segment_ids,
          inputs_positions=decoder_positions,
          deterministic=True,
          model_mode=MODEL_MODE_AUTOREGRESSIVE,
          kv_cache=mock_kv_cache,
          attention_metadata=mock_attention_metadata,
      )

    # Assertions
    mock_sharded_ragged_paged_attention.assert_called_once()
    self.assertEqual(updated_kv_cache, mock_updated_kv_cache)

    # The output of forward_serve_vllm is reshaped back to (batch, seq, ...)
    reshaped_mock_output = mock_output.reshape(self.global_batch_size, seq_len, self.num_query_heads, self.head_dim)
    expected_output = attention_vllm.out_projection(reshaped_mock_output)
    self.assertTrue(jnp.allclose(output, expected_output))
    self.assertEqual(output.shape, (self.global_batch_size, seq_len, self.embed_dim))

  def test_forward_serve_vllm_batched_rpa(self):
    """Tests the forward_serve_vllm method with mocked batched RPA attention."""
    mock_sharded_ragged_paged_attention = mock.MagicMock()
    # Setup config for vLLM Batched RPA
    vllm_config_arguments = self.config_arguments.copy()
    vllm_config_arguments["attention"] = "vllm_batched_rpa"
    vllm_config_arguments["chunk_attn_window_size"] = 128
    config = pyconfig.initialize(
        [sys.argv[0], get_test_config_path()],
        **vllm_config_arguments,
    )

    seq_len = self.max_target_length

    # Create Attention instance
    dummy_inputs_q = jnp.ones((self.global_batch_size, seq_len, self.embed_dim))
    dummy_inputs_kv = jnp.ones((self.global_batch_size, seq_len, self.embed_dim))
    attention_vllm = Attention(
        config=config,
        num_query_heads=self.num_query_heads,
        num_kv_heads=self.num_kv_heads,
        head_dim=self.head_dim,
        max_target_length=self.max_target_length,
        max_prefill_predict_length=self.max_prefill_predict_length,
        inputs_q_shape=dummy_inputs_q.shape,
        inputs_kv_shape=dummy_inputs_kv.shape,
        mesh=self.mesh,
        attention_kernel="dot_product",
        dtype=self.dtype,
        model_mode=MODEL_MODE_AUTOREGRESSIVE,
        rngs=self.nnx_rng,
    )

    # Prepare inputs
    lnx, decoder_segment_ids, decoder_positions = self.get_structured_data(self.dtype)
    mock_kv_cache = [jnp.ones((1,))]

    mock_attention_metadata = mock.Mock()
    mock_attention_metadata.seq_lens = jnp.array([1] * self.global_batch_size)
    mock_attention_metadata.block_tables = jnp.array([[0]] * self.global_batch_size)
    mock_attention_metadata.query_start_loc = jnp.array(list(range(self.global_batch_size)))
    mock_attention_metadata.request_distribution = jnp.array([self.global_batch_size])

    # Mock the return value of sharded_ragged_paged_attention
    total_tokens = self.global_batch_size * seq_len
    mock_output_shape = (total_tokens, self.num_query_heads, self.head_dim)
    mock_output = jnp.ones(mock_output_shape, dtype=self.dtype)
    mock_updated_kv_cache = [jnp.zeros((1,))]

    mock_sharded_ragged_paged_attention.return_value = (mock_output, mock_updated_kv_cache)

    with mock.patch.dict(
        sys.modules, self._stub_tpu_inference_attention(mock_rpa_ops=mock_sharded_ragged_paged_attention)
    ):
      # Call the attention layer
      output, updated_kv_cache = attention_vllm(
          lnx,
          lnx,
          decoder_segment_ids=decoder_segment_ids,
          inputs_positions=decoder_positions,
          deterministic=True,
          model_mode=MODEL_MODE_AUTOREGRESSIVE,
          kv_cache=mock_kv_cache,
          attention_metadata=mock_attention_metadata,
      )

    # Assertions
    mock_sharded_ragged_paged_attention.assert_called_once()
    self.assertEqual(updated_kv_cache, mock_updated_kv_cache)
    self.assertEqual(os.environ.get("USE_BATCHED_RPA_KERNEL"), "1")

    # The output of forward_serve_vllm is reshaped back to (batch, seq, ...)
    reshaped_mock_output = mock_output.reshape(self.global_batch_size, seq_len, self.num_query_heads, self.head_dim)
    expected_output = attention_vllm.out_projection(reshaped_mock_output)
    self.assertTrue(jnp.allclose(output, expected_output))
    self.assertEqual(output.shape, (self.global_batch_size, seq_len, self.embed_dim))

  def test_forward_serve_vllm_dcp(self):
    """Tests that forward_serve_vllm dispatches to dcp_forward when mesh has dcp > 1."""
    mock_rpa_ops = mock.MagicMock()
    mock_dcp_forward = mock.MagicMock()

    vllm_config_arguments = self.config_arguments.copy()
    vllm_config_arguments["attention"] = "vllm_rpa"
    config = pyconfig.initialize(
        [sys.argv[0], get_test_config_path()],
        **vllm_config_arguments,
    )

    seq_len = self.max_target_length
    dummy_inputs_q = jnp.ones((self.global_batch_size, seq_len, self.embed_dim))
    dummy_inputs_kv = jnp.ones((self.global_batch_size, seq_len, self.embed_dim))
    attention_vllm = Attention(
        config=config,
        num_query_heads=self.num_query_heads,
        num_kv_heads=self.num_kv_heads,
        head_dim=self.head_dim,
        max_target_length=self.max_target_length,
        max_prefill_predict_length=self.max_prefill_predict_length,
        inputs_q_shape=dummy_inputs_q.shape,
        inputs_kv_shape=dummy_inputs_kv.shape,
        mesh=self.mesh,
        attention_kernel="dot_product",
        dtype=self.dtype,
        model_mode=MODEL_MODE_AUTOREGRESSIVE,
        rngs=self.nnx_rng,
    )

    total_tokens = self.global_batch_size * seq_len
    query = jnp.ones((self.global_batch_size, seq_len, self.num_query_heads, self.head_dim), dtype=self.dtype)
    key = jnp.ones((self.global_batch_size, seq_len, self.num_kv_heads, self.head_dim), dtype=self.dtype)
    value = jnp.ones((self.global_batch_size, seq_len, self.num_kv_heads, self.head_dim), dtype=self.dtype)
    mock_kv_cache = [jnp.ones((1,))]
    mock_attention_metadata = mock.Mock()
    mock_output = jnp.ones((total_tokens, self.num_query_heads, self.head_dim), dtype=self.dtype)
    mock_updated_kv_cache = [jnp.zeros((1,))]
    mock_dcp_forward.return_value = (mock_updated_kv_cache, mock_output)

    attention_vllm.mesh = types.SimpleNamespace(shape={"dcp": 2})

    with mock.patch.dict(
        sys.modules,
        self._stub_tpu_inference_attention(mock_rpa_ops=mock_rpa_ops, mock_dcp_forward=mock_dcp_forward),
    ):
      output, updated_kv_cache = attention_vllm.forward_serve_vllm(
          query,
          key,
          value,
          rpa_kv_cache=mock_kv_cache,
          rpa_metadata=mock_attention_metadata,
      )

    mock_dcp_forward.assert_called_once()
    mock_rpa_ops.assert_not_called()
    self.assertEqual(updated_kv_cache, mock_updated_kv_cache)
    self.assertTrue(jnp.allclose(output, mock_output))

    from maxtext.layers import initializers, moe  # pylint: disable=import-outside-toplevel

    moe_layer = moe.RoutedMoE(
        config=config,
        num_experts=4,
        num_experts_per_tok=2,
        mesh=types.SimpleNamespace(shape={"dcp": 2}),
        kernel_init=initializers.nd_dense_init(1.0, "fan_in", "truncated_normal"),
        kernel_axes=("embed", "mlp"),
        intermediate_dim=64,
        weight_dtype=self.dtype,
        dtype=self.dtype,
        quant=None,
        rngs=self.nnx_rng,
    )
    self.assertEqual(moe_layer._expert_parallelism_name, ("attn_dp_expert", "expert", "dcp"))  # pylint: disable=protected-access

  def test_forward_serve_vllm_fp8_kv_cache(self):
    """Tests that forward_serve_vllm quantizes K/V and passes scales when rpa_kv_cache is FP8."""
    mock_rpa_ops = mock.MagicMock()

    vllm_config_arguments = self.config_arguments.copy()
    vllm_config_arguments["attention"] = "vllm_rpa"
    config = pyconfig.initialize(
        [sys.argv[0], get_test_config_path()],
        **vllm_config_arguments,
    )

    seq_len = self.max_target_length
    dummy_inputs_q = jnp.ones((self.global_batch_size, seq_len, self.embed_dim))
    dummy_inputs_kv = jnp.ones((self.global_batch_size, seq_len, self.embed_dim))
    attention_vllm = Attention(
        config=config,
        num_query_heads=self.num_query_heads,
        num_kv_heads=self.num_kv_heads,
        head_dim=self.head_dim,
        max_target_length=self.max_target_length,
        max_prefill_predict_length=self.max_prefill_predict_length,
        inputs_q_shape=dummy_inputs_q.shape,
        inputs_kv_shape=dummy_inputs_kv.shape,
        mesh=self.mesh,
        attention_kernel="dot_product",
        dtype=self.dtype,
        model_mode=MODEL_MODE_AUTOREGRESSIVE,
        rngs=self.nnx_rng,
    )
    attention_vllm._k_scale = 2.0  # pylint: disable=protected-access
    attention_vllm._v_scale = 0.5  # pylint: disable=protected-access

    total_tokens = self.global_batch_size * seq_len
    query = jnp.ones((self.global_batch_size, seq_len, self.num_query_heads, self.head_dim), dtype=self.dtype)
    key = jnp.full((self.global_batch_size, seq_len, self.num_kv_heads, self.head_dim), 4.0, dtype=self.dtype)
    value = jnp.full((self.global_batch_size, seq_len, self.num_kv_heads, self.head_dim), 1.5, dtype=self.dtype)
    mock_kv_cache = jnp.zeros((1,), dtype=jnp.float8_e4m3fn)
    mock_attention_metadata = mock.Mock()
    mock_output = jnp.ones((total_tokens, self.num_query_heads, self.head_dim), dtype=self.dtype)
    mock_updated_kv_cache = jnp.zeros((1,), dtype=jnp.float8_e4m3fn)
    mock_rpa_ops.return_value = (mock_output, mock_updated_kv_cache)

    stubbed_modules = self._stub_tpu_inference_attention(mock_rpa_ops=mock_rpa_ops)
    mock_quantize_kv = stubbed_modules["tpu_inference.layers.common.quantization"].quantize_kv

    with mock.patch.dict(sys.modules, stubbed_modules):
      output, updated_kv_cache = attention_vllm.forward_serve_vllm(
          query,
          key,
          value,
          rpa_kv_cache=mock_kv_cache,
          rpa_metadata=mock_attention_metadata,
      )

    mock_quantize_kv.assert_called_once()
    mock_rpa_ops.assert_called_once()
    rpa_args = mock_rpa_ops.call_args[0]
    self.assertEqual(rpa_args[1].dtype, self.dtype)
    self.assertEqual(rpa_args[2].dtype, jnp.float8_e4m3fn)
    self.assertEqual(rpa_args[3].dtype, jnp.float8_e4m3fn)
    self.assertTrue(jnp.allclose(rpa_args[2].astype(jnp.float32), 2.0))
    self.assertTrue(jnp.allclose(rpa_args[3].astype(jnp.float32), 3.0))
    self.assertIsNone(rpa_args[12])  # q_scale
    self.assertEqual(rpa_args[13], 2.0)  # k_scale
    self.assertEqual(rpa_args[14], 0.5)  # v_scale
    self.assertEqual(updated_kv_cache, mock_updated_kv_cache)
    self.assertTrue(jnp.allclose(output, mock_output))

  def test_forward_serve_vllm_dcp_fp8_kv_cache(self):
    """Tests that forward_serve_vllm passes quantized FP8 K/V and scales to dcp_forward."""
    mock_rpa_ops = mock.MagicMock()
    mock_dcp_forward = mock.MagicMock()

    vllm_config_arguments = self.config_arguments.copy()
    vllm_config_arguments["attention"] = "vllm_rpa"
    config = pyconfig.initialize(
        [sys.argv[0], get_test_config_path()],
        **vllm_config_arguments,
    )

    seq_len = self.max_target_length
    dummy_inputs_q = jnp.ones((self.global_batch_size, seq_len, self.embed_dim))
    dummy_inputs_kv = jnp.ones((self.global_batch_size, seq_len, self.embed_dim))
    attention_vllm = Attention(
        config=config,
        num_query_heads=self.num_query_heads,
        num_kv_heads=self.num_kv_heads,
        head_dim=self.head_dim,
        max_target_length=self.max_target_length,
        max_prefill_predict_length=self.max_prefill_predict_length,
        inputs_q_shape=dummy_inputs_q.shape,
        inputs_kv_shape=dummy_inputs_kv.shape,
        mesh=self.mesh,
        attention_kernel="dot_product",
        dtype=self.dtype,
        model_mode=MODEL_MODE_AUTOREGRESSIVE,
        rngs=self.nnx_rng,
    )

    total_tokens = self.global_batch_size * seq_len
    query = jnp.ones((self.global_batch_size, seq_len, self.num_query_heads, self.head_dim), dtype=self.dtype)
    key = jnp.ones((self.global_batch_size, seq_len, self.num_kv_heads, self.head_dim), dtype=self.dtype)
    value = jnp.ones((self.global_batch_size, seq_len, self.num_kv_heads, self.head_dim), dtype=self.dtype)
    mock_kv_cache = [jnp.zeros((1,), dtype=jnp.float8_e4m3fn)]
    mock_attention_metadata = mock.Mock()
    mock_output = jnp.ones((total_tokens, self.num_query_heads, self.head_dim), dtype=self.dtype)
    mock_updated_kv_cache = [jnp.zeros((1,), dtype=jnp.float8_e4m3fn)]
    mock_dcp_forward.return_value = (mock_updated_kv_cache, mock_output)

    attention_vllm.mesh = types.SimpleNamespace(shape={"dcp": 2})

    stubbed_modules = self._stub_tpu_inference_attention(mock_rpa_ops=mock_rpa_ops, mock_dcp_forward=mock_dcp_forward)
    mock_quantize_kv = stubbed_modules["tpu_inference.layers.common.quantization"].quantize_kv

    with mock.patch.dict(sys.modules, stubbed_modules):
      output, updated_kv_cache = attention_vllm.forward_serve_vllm(
          query,
          key,
          value,
          rpa_kv_cache=mock_kv_cache,
          rpa_metadata=mock_attention_metadata,
      )

    mock_quantize_kv.assert_called_once()
    mock_dcp_forward.assert_called_once()
    dcp_args, dcp_kwargs = mock_dcp_forward.call_args
    self.assertEqual(dcp_args[1].dtype, self.dtype)
    self.assertEqual(dcp_args[2].dtype, jnp.float8_e4m3fn)
    self.assertEqual(dcp_args[3].dtype, jnp.float8_e4m3fn)
    self.assertIsNone(dcp_kwargs["q_scale"])
    self.assertEqual(dcp_kwargs["k_scale"], 1.0)
    self.assertEqual(dcp_kwargs["v_scale"], 1.0)
    self.assertEqual(updated_kv_cache, mock_updated_kv_cache)
    self.assertTrue(jnp.allclose(output, mock_output))


class MLATest(attention_test_util.MLATestBase):
  """Test for the Multi-Headed Latent Attention"""

  config_arguments = {
      "per_device_batch_size": 1.0,
      "run_name": "test",
      "enable_checkpointing": False,
      "base_emb_dim": 256,
      "base_num_query_heads": 4,
      "base_num_kv_heads": 4,
      "max_target_length": 32,
      "max_prefill_predict_length": 16,
      "attention_type": AttentionType.MLA.value,
      "head_dim": 32,
      "q_lora_rank": 4,
      "kv_lora_rank": 8,
      "qk_nope_head_dim": 16,
      "qk_rope_head_dim": 8,
      "v_head_dim": 32,
      "dtype": "float32",
      "mla_naive_kvcache": False,
  }

  @classmethod
  def tearDownClass(cls):
    if hasattr(cls, "_mla_cp_generic_cache"):
      delattr(cls, "_mla_cp_generic_cache")
    super().tearDownClass()

  def _get_mla_cp_generic_ref(self, config_arguments, *, structured_data=False, need_grad=False):
    """Returns cached single-device dot_product MLA reference for CP tests."""
    cache = getattr(self.__class__, "_mla_cp_generic_cache", None)
    if cache is None:
      cache = {}
      setattr(self.__class__, "_mla_cp_generic_cache", cache)
    use_indexer = bool(config_arguments.get("use_indexer", False))
    # `sa_block_*` only affect flash/splash kernels, and `indexer_loss_scaling_factor` only
    # controls whether `self.indexer_loss` is sown (when `use_index_share=False` it does not
    # change forward output or `d(mean(output^2))/dx`), so exclude both from the cache key.
    use_index_share = bool(config_arguments.get("use_index_share", False))
    key = (
        structured_data,
        tuple(
            sorted(
                (k, v)
                for k, v in config_arguments.items()
                if not k.startswith("sa_block_") and (use_index_share or k != "indexer_loss_scaling_factor")
            )
        ),
    )
    entry = cache.get(key)
    if entry is None:
      cfg, mla = self.init_mla(config_arguments, rope_type="default")
      if structured_data:
        lnx, decoder_segment_ids, decoder_positions = self.get_structured_data(cfg, cfg.dtype)
      else:
        lnx, decoder_segment_ids, decoder_positions = self.get_data(cfg, cfg.dtype)
      generic_graphdef, generic_state = nnx.split(mla)
      entry = {
          "cfg": cfg,
          "lnx": lnx,
          "decoder_segment_ids": decoder_segment_ids,
          "decoder_positions": decoder_positions,
          "graphdef": generic_graphdef,
          "state": generic_state,
          "output": None,
          "output_jit": None,
          "grad": None,
      }
      cache[key] = entry
    generic_graphdef = entry["graphdef"]
    if need_grad:
      if entry["grad"] is None:

        def generic_loss_with_aux(x, st, seg, pos):
          """Computes mean-squared MLA dot-product loss and returns the output as aux."""
          output, _ = nnx.merge(generic_graphdef, st)(
              x,
              x,
              decoder_segment_ids=seg,
              inputs_positions=pos,
              deterministic=True,
              model_mode=MODEL_MODE_TRAIN,
          )
          return jnp.mean(output.astype(jnp.float32) ** 2), output

        (_, generic_output), generic_grad = jax.jit(jax.value_and_grad(generic_loss_with_aux, argnums=0, has_aux=True))(
            entry["lnx"], entry["state"], entry["decoder_segment_ids"], entry["decoder_positions"]
        )
        entry["output_jit"] = jax.device_get(generic_output)
        entry["grad"] = jax.device_get(generic_grad)
        if not use_indexer and entry["output"] is None:
          entry["output"] = entry["output_jit"]
      # Return the jitted forward output so jitted CP value_and_grad callers match execution mode
      # (for use_indexer=True, bf16 top_k ties can differ between eager and jitted lowering).
      return {**entry, "output": entry["output_jit"]}

    if entry["output"] is None:
      if use_indexer:
        generic_output, _ = nnx.merge(generic_graphdef, entry["state"])(
            entry["lnx"],
            entry["lnx"],
            decoder_segment_ids=entry["decoder_segment_ids"],
            inputs_positions=entry["decoder_positions"],
            deterministic=True,
            model_mode=MODEL_MODE_TRAIN,
        )
      else:
        generic_output, _ = jax.jit(
            lambda x, st, seg, pos: nnx.merge(generic_graphdef, st)(
                x,
                x,
                decoder_segment_ids=seg,
                inputs_positions=pos,
                deterministic=True,
                model_mode=MODEL_MODE_TRAIN,
            )
        )(entry["lnx"], entry["state"], entry["decoder_segment_ids"], entry["decoder_positions"])
      entry["output"] = jax.device_get(generic_output)
    return entry

  @parameterized.named_parameters(
      {"testcase_name": "RoPE_Yarn_Autoregression", "rope_type": "yarn"},
      {"testcase_name": "Default_Autoregression", "rope_type": "default"},
  )
  def test_mla_autoregression(self, rope_type):
    cfg, mla = self.init_mla(self.config_arguments, rope_type)
    prefill_length = cfg.max_prefill_predict_length
    decode_total_length = cfg.max_target_length
    lnx, decoder_segment_ids, decoder_positions = self.get_structured_data(cfg, cfg.dtype)

    @nnx.jit(static_argnames=("model_mode",))
    def call_mla(model, x, seg, pos, model_mode):
      return model(
          x,
          x,
          decoder_segment_ids=seg,
          inputs_positions=pos,
          deterministic=True,
          model_mode=model_mode,
      )

    mla_full, _ = call_mla(mla, lnx, decoder_segment_ids, decoder_positions, MODEL_MODE_TRAIN)

    lnx_prefill = lnx[:, 0:prefill_length, :]
    decoder_segment_ids_prefill = decoder_segment_ids[:, 0:prefill_length]
    decoder_positions_prefill = decoder_positions[:, 0:prefill_length]

    mla_prefill, _ = call_mla(
        mla, lnx_prefill, decoder_segment_ids_prefill, decoder_positions_prefill, MODEL_MODE_PREFILL
    )

    self.assertTrue(
        jax.numpy.allclose(mla_prefill, mla_full[:, :prefill_length, :], rtol=1e-02, atol=1e-02, equal_nan=False)
    )

    for idx in range(prefill_length, min(prefill_length + 3, decode_total_length)):
      lnx_idx = lnx[:, idx : idx + 1, :]
      decoder_positions_idx = decoder_positions[:, idx : idx + 1]
      mla_idx, _ = call_mla(mla, lnx_idx, None, decoder_positions_idx, MODEL_MODE_AUTOREGRESSIVE)

      mla_full_this_idx = mla_full[:, idx : idx + 1, :]
      self.assertEqual(mla_full_this_idx.shape, mla_idx.shape)
      self.assertTrue(jax.numpy.allclose(mla_full_this_idx, mla_idx, rtol=2e-02, atol=2e-02, equal_nan=False))

  @parameterized.named_parameters(
      {"testcase_name": "target_le_topk", "prefill_len": 4, "target_len": 8},
      {"testcase_name": "prefill_less_than_topk", "prefill_len": 4, "target_len": 12},
      {"testcase_name": "prefill_greater_than_topk", "prefill_len": 12, "target_len": 16},
  )
  def test_indexer_autoregression(self, prefill_len, target_len):
    config_arguments = self.config_arguments.copy()
    config_arguments.update(
        {
            "use_indexer": True,
            "indexer_n_heads": 4,
            "indexer_head_dim": 64,
            "indexer_topk": 8,
            "attention": "dot_product",
            "max_target_length": target_len,
            "max_prefill_predict_length": prefill_len,
            "per_device_batch_size": 1,
        }
    )
    cfg, mla = self.init_mla(config_arguments, "yarn")
    prefill_length = cfg.max_prefill_predict_length
    decode_total_length = cfg.max_target_length
    lnx, decoder_segment_ids, decoder_positions = self.get_structured_data(cfg, cfg.dtype)

    @nnx.jit(static_argnames=("model_mode",))
    def call_mla(model, x, seg, pos, model_mode):
      return model(
          x,
          x,
          decoder_segment_ids=seg,
          inputs_positions=pos,
          deterministic=True,
          model_mode=model_mode,
      )

    mla_full, _ = call_mla(mla, lnx, decoder_segment_ids, decoder_positions, MODEL_MODE_TRAIN)

    lnx_prefill = lnx[:, 0:prefill_length, :]
    decoder_segment_ids_prefill = decoder_segment_ids[:, 0:prefill_length]
    decoder_positions_prefill = decoder_positions[:, 0:prefill_length]

    mla_prefill, _ = call_mla(
        mla, lnx_prefill, decoder_segment_ids_prefill, decoder_positions_prefill, MODEL_MODE_PREFILL
    )

    self.assertTrue(
        jax.numpy.allclose(mla_prefill, mla_full[:, :prefill_length, :], rtol=1e-02, atol=1e-02, equal_nan=False)
    )

    for idx in range(prefill_length, decode_total_length):
      lnx_idx = lnx[:, idx : idx + 1, :]
      decoder_positions_idx = decoder_positions[:, idx : idx + 1]
      mla_idx, _ = call_mla(mla, lnx_idx, None, decoder_positions_idx, MODEL_MODE_AUTOREGRESSIVE)

      mla_full_this_idx = mla_full[:, idx : idx + 1, :]
      self.assertEqual(mla_full_this_idx.shape, mla_idx.shape)
      self.assertTrue(jax.numpy.allclose(mla_full_this_idx, mla_idx, rtol=2e-02, atol=2e-02, equal_nan=False))

  def test_sliced_mla_projections(self):
    config_arguments = self.config_arguments.copy()

    # Enable sliced projections for one config
    config_arguments_sliced = config_arguments.copy()
    config_arguments_sliced["use_sliced_mla_proj"] = True

    cfg_normal, mla_normal = self.init_mla(config_arguments, rope_type="default")
    _, mla_sliced = self.init_mla(config_arguments_sliced, rope_type="default")

    # Sync weights
    nnx.update(mla_sliced, nnx.state(mla_normal))

    # Test TRAIN mode with gradient comparison
    lnx, decoder_segment_ids, decoder_positions = self.get_structured_data(cfg_normal, cfg_normal.dtype)

    def loss_fn(model, x):
      out, _ = model(
          x,
          x,
          decoder_segment_ids=decoder_segment_ids,
          inputs_positions=decoder_positions,
          deterministic=True,
          model_mode=MODEL_MODE_TRAIN,
      )
      return jnp.mean(out.astype(jnp.float32) ** 2), out

    loss_and_grad = nnx.jit(nnx.value_and_grad(loss_fn, argnums=(0, 1), has_aux=True))
    (loss_normal, out_normal_train), (grad_model_normal, grad_x_normal) = loss_and_grad(mla_normal, lnx)
    (loss_sliced, out_sliced_train), (grad_model_sliced, grad_x_sliced) = loss_and_grad(mla_sliced, lnx)

    self.assertTrue(jnp.allclose(loss_normal, loss_sliced, rtol=1e-05, atol=1e-05, equal_nan=False))
    self.assertTrue(jnp.allclose(out_normal_train, out_sliced_train, rtol=1e-05, atol=1e-05, equal_nan=False))
    self.assertTrue(jnp.allclose(grad_x_normal, grad_x_sliced, rtol=1e-05, atol=1e-05, equal_nan=False))

    grad_model_close = jax.tree_util.tree_map(
        lambda x, y: jnp.allclose(x, y, rtol=1e-05, atol=1e-05, equal_nan=False),
        grad_model_normal,
        grad_model_sliced,
    )
    self.assertTrue(jax.tree_util.tree_all(grad_model_close))

    # Test PREFILL mode followed by AUTOREGRESSIVE mode to test caching
    prefill_length = cfg_normal.max_prefill_predict_length
    decode_total_length = cfg_normal.max_target_length

    # Re-initialize to ensure clean cache
    cfg_normal, mla_normal = self.init_mla(config_arguments, rope_type="default")
    _, mla_sliced = self.init_mla(config_arguments_sliced, rope_type="default")
    nnx.update(mla_sliced, nnx.state(mla_normal))

    @nnx.jit(static_argnames=("model_mode",))
    def call_mla(model, x, seg, pos, model_mode):
      return model(
          x,
          x,
          decoder_segment_ids=seg,
          inputs_positions=pos,
          deterministic=True,
          model_mode=model_mode,
      )

    lnx_prefill = lnx[:, 0:prefill_length, :]
    decoder_segment_ids_prefill = decoder_segment_ids[:, 0:prefill_length]
    decoder_positions_prefill = decoder_positions[:, 0:prefill_length]

    out_normal_prefill, _ = call_mla(
        mla_normal, lnx_prefill, decoder_segment_ids_prefill, decoder_positions_prefill, MODEL_MODE_PREFILL
    )
    out_sliced_prefill, _ = call_mla(
        mla_sliced, lnx_prefill, decoder_segment_ids_prefill, decoder_positions_prefill, MODEL_MODE_PREFILL
    )

    self.assertTrue(jnp.allclose(out_normal_prefill, out_sliced_prefill, rtol=1e-05, atol=1e-05, equal_nan=False))

    # Run autoregressive steps
    for idx in range(prefill_length, min(prefill_length + 3, decode_total_length)):
      lnx_idx = lnx[:, idx : idx + 1, :]
      decoder_positions_idx = decoder_positions[:, idx : idx + 1]

      out_normal_idx, _ = call_mla(mla_normal, lnx_idx, None, decoder_positions_idx, MODEL_MODE_AUTOREGRESSIVE)
      out_sliced_idx, _ = call_mla(mla_sliced, lnx_idx, None, decoder_positions_idx, MODEL_MODE_AUTOREGRESSIVE)

      self.assertTrue(jnp.allclose(out_normal_idx, out_sliced_idx, rtol=1e-05, atol=1e-05, equal_nan=False))

  def test_projection_initialization(self):
    """Tests that MLA and Attention layers initialize the correct projection weights."""
    # 1. Initialize a standard Attention layer for comparison
    # Create a copy of the arguments and override the attention_type for the base model
    attention_config_args = self.config_arguments.copy()
    attention_config_args["attention_type"] = AttentionType.GLOBAL.value
    attention_cfg = pyconfig.initialize(
        [sys.argv[0], get_test_config_path()],
        **attention_config_args,
    )
    dummy_inputs_q = jnp.ones(
        (attention_cfg.global_batch_size_to_train_on, attention_cfg.max_target_length, attention_cfg.base_emb_dim)
    )
    dummy_inputs_kv = jnp.ones(
        (attention_cfg.global_batch_size_to_train_on, attention_cfg.max_target_length, attention_cfg.base_emb_dim)
    )

    base_attention = Attention(
        config=attention_cfg,
        num_query_heads=attention_cfg.num_query_heads,
        num_kv_heads=attention_cfg.num_kv_heads,
        head_dim=attention_cfg.head_dim,
        max_target_length=attention_cfg.max_target_length,
        max_prefill_predict_length=attention_cfg.max_prefill_predict_length,
        inputs_q_shape=dummy_inputs_q.shape,
        inputs_kv_shape=dummy_inputs_kv.shape,
        mesh=self.mesh,
        attention_kernel="dot_product",
        dtype=attention_cfg.dtype,
        rngs=self.nnx_rng,
    )

    # 2. Assert that the base Attention layer HAS all its standard projections
    self.assertTrue(hasattr(base_attention, "query"), "Base Attention should have 'query' projection.")
    self.assertTrue(hasattr(base_attention, "key"), "Base Attention should have 'key' projection.")
    self.assertTrue(hasattr(base_attention, "value"), "Base Attention should have 'value' projection.")
    self.assertTrue(hasattr(base_attention, "out"), "Base Attention should have 'out' projection.")

    # 3. Initialize the MLA layer
    mla_config_args = self.config_arguments.copy()
    _, mla_layer = self.init_mla(mla_config_args, rope_type="default")

    # 4. Assert that the MLA layer DOES NOT HAVE the base projections
    self.assertFalse(hasattr(mla_layer, "query"), "MLA should not have 'query' projection.")
    self.assertFalse(hasattr(mla_layer, "key"), "MLA should not have 'key' projection.")
    self.assertFalse(hasattr(mla_layer, "value"), "MLA should not have 'value' projection.")

    # 5. Assert that the MLA layer HAS all of its own specific projections AND the common 'out' projection
    self.assertTrue(hasattr(mla_layer, "wq_a"), "MLA should have 'wq_a' projection.")
    self.assertTrue(hasattr(mla_layer, "wq_b"), "MLA should have 'wq_b' projection.")
    self.assertTrue(hasattr(mla_layer, "wkv_a"), "MLA should have 'wkv_a' projection.")
    self.assertTrue(hasattr(mla_layer, "wkv_b"), "MLA should have 'wkv_b' projection.")
    self.assertTrue(hasattr(mla_layer, "q_norm"), "MLA should have 'q_norm' projection.")
    self.assertTrue(hasattr(mla_layer, "kv_norm"), "MLA should have 'kv_norm' projection.")
    self.assertTrue(hasattr(mla_layer, "out"), "MLA should have 'out' projection.")

  @parameterized.named_parameters(
      {
          "testcase_name": "cp_no_load_balance",
          "ici_context_parallelism": 4,
          "context_parallel_load_balance": False,
          "ici_expert_parallelism": 1,
          "shard_mode": "auto",
      },
      {
          "testcase_name": "cp_ep_with_load_balance_explicit",
          "ici_context_parallelism": 2,
          "context_parallel_load_balance": True,
          "ici_expert_parallelism": 2,
          "shard_mode": "explicit",
      },
  )
  @pytest.mark.tpu_only
  def test_tpu_flash_attention_context_parallel(
      self,
      ici_context_parallelism,
      context_parallel_load_balance,
      ici_expert_parallelism,
      shard_mode,
  ):
    """Test equivalence between dot_product and flash attention + context/expert parallelism"""

    config_arguments = {
        "per_device_batch_size": 1.0,
        "run_name": "test",
        "enable_checkpointing": False,
        "base_emb_dim": 256,
        "base_num_query_heads": 4,
        "base_num_kv_heads": 4,
        "max_target_length": 512,
        "sa_block_q": 128,
        "sa_block_kv": 128,
        "sa_block_kv_compute": 128,
        "sa_block_q_dkv": 128,
        "sa_block_kv_dkv": 128,
        "sa_block_kv_dkv_compute": 128,
        "sa_block_q_dq": 128,
        "sa_block_kv_dq": 128,
        "attention_type": AttentionType.MLA.value,
        "q_lora_rank": 4,
        "kv_lora_rank": 4,
        "qk_nope_head_dim": 128,
        "qk_rope_head_dim": 64,
        "v_head_dim": 128,
        "shard_mode": shard_mode,
    }

    ref = self._get_mla_cp_generic_ref(config_arguments, structured_data=False, need_grad=False)
    cfg = ref["cfg"]
    lnx = ref["lnx"]
    decoder_segment_ids = ref["decoder_segment_ids"]
    decoder_positions = ref["decoder_positions"]
    mla_generic_output = ref["output"]
    generic_state = ref["state"]

    # Test with Context Parallelism
    cfg_cp = pyconfig.initialize(
        [sys.argv[0], get_test_config_path()],
        **config_arguments,
        rope_type=cfg.rope_type,
        ici_context_parallelism=ici_context_parallelism,
        context_parallel_load_balance=context_parallel_load_balance,
        ici_expert_parallelism=ici_expert_parallelism,
    )
    devices_array_cp = maxtext_utils.create_device_mesh(cfg_cp)
    axis_type = AxisType.Explicit if shard_mode == "explicit" else AxisType.Auto
    axis_names = [axis_type for _ in cfg_cp.mesh_axes]
    mesh_cp = Mesh(devices_array_cp, cfg_cp.mesh_axes, axis_types=tuple(axis_names))
    attention_as_mla_flash_cp = MLA(
        config=cfg_cp,
        num_query_heads=cfg_cp.num_query_heads,
        num_kv_heads=cfg_cp.num_kv_heads,
        head_dim=cfg_cp.head_dim,
        inputs_q_shape=lnx.shape,
        inputs_kv_shape=lnx.shape,
        max_target_length=cfg_cp.max_target_length,
        max_prefill_predict_length=cfg_cp.max_prefill_predict_length,
        mesh=mesh_cp,
        attention_kernel="flash",
        dtype=cfg_cp.dtype,
        dropout_rate=cfg_cp.dropout_rate,
        attention_type=cfg_cp.attention_type,
        q_lora_rank=cfg_cp.q_lora_rank,
        kv_lora_rank=cfg_cp.kv_lora_rank,
        qk_nope_head_dim=cfg_cp.qk_nope_head_dim,
        qk_rope_head_dim=cfg_cp.qk_rope_head_dim,
        v_head_dim=cfg_cp.v_head_dim,
        model_mode=MODEL_MODE_PREFILL,
        rngs=self.nnx_rng,
    )
    nnx.update(attention_as_mla_flash_cp, generic_state)
    mla_generic_flash_cp_output = attention_test_util.forward_with_context_expert_parallelism(
        cfg_cp,
        mesh_cp,
        attention_as_mla_flash_cp,
        lnx,
        decoder_segment_ids,
        decoder_positions,
    )

    # This removes all sharding information and makes them standard NumPy arrays.
    mla_generic_flash_cp_output = jax.device_get(mla_generic_flash_cp_output)

    self.assertTrue(
        jax.numpy.allclose(mla_generic_output, mla_generic_flash_cp_output, rtol=1e-01, atol=1e-01, equal_nan=False),
        msg="MLA Logits from generic dot product and flash attention + context/expert parallelism are not close.\n"
        f"ici_context_parallelism={ici_context_parallelism}, context_parallel_load_balance={context_parallel_load_balance},"
        f" ici_expert_parallelism={ici_expert_parallelism}.",
    )

  @parameterized.named_parameters(
      {"testcase_name": "no_load_balance", "context_parallel_load_balance": False},
      {"testcase_name": "load_balance", "context_parallel_load_balance": True},
  )
  @pytest.mark.tpu_only
  def test_tpu_flash_attention_ring_context_parallel(self, context_parallel_load_balance):
    """Tests forward logits and input-gradient parity between dot_product and MLA ring flash CP."""

    config_arguments = {
        "per_device_batch_size": 1.0,
        "run_name": "test",
        "enable_checkpointing": False,
        "base_emb_dim": 256,
        "base_num_query_heads": 4,
        "base_num_kv_heads": 4,
        "max_target_length": 512,
        "sa_block_q": 128,
        "sa_block_kv": 128,
        "sa_block_kv_compute": 128,
        "sa_block_q_dkv": 128,
        "sa_block_kv_dkv": 128,
        "sa_block_kv_dkv_compute": 128,
        "attention_type": AttentionType.MLA.value,
        "q_lora_rank": 4,
        "kv_lora_rank": 4,
        "qk_nope_head_dim": 128,
        "qk_rope_head_dim": 64,
        "v_head_dim": 128,
        "dtype": "float32",
    }

    ref = self._get_mla_cp_generic_ref(config_arguments, structured_data=False, need_grad=True)
    cfg = ref["cfg"]
    lnx = ref["lnx"]
    decoder_segment_ids = ref["decoder_segment_ids"]
    decoder_positions = ref["decoder_positions"]
    mla_generic_output = ref["output"]
    generic_grad = ref["grad"]

    cfg_cp = pyconfig.initialize(
        [sys.argv[0], get_test_config_path()],
        **config_arguments,
        attention="flash",
        rope_type=cfg.rope_type,
        context_parallel_strategy="ring",
        context_parallel_load_balance=context_parallel_load_balance,
        ici_context_parallelism=2,
        use_tokamax_splash=True,
        use_jax_splash=False,
        packing=False,
    )
    devices_array_cp = maxtext_utils.create_device_mesh(cfg_cp)
    mesh_cp = Mesh(devices_array_cp, cfg_cp.mesh_axes)
    with nn_partitioning.axis_rules(cfg_cp.logical_axis_rules):
      attention_as_mla_flash_cp = MLA(
          config=cfg_cp,
          num_query_heads=cfg_cp.num_query_heads,
          num_kv_heads=cfg_cp.num_kv_heads,
          head_dim=cfg_cp.head_dim,
          inputs_q_shape=lnx.shape,
          inputs_kv_shape=lnx.shape,
          max_target_length=cfg_cp.max_target_length,
          max_prefill_predict_length=cfg_cp.max_prefill_predict_length,
          mesh=mesh_cp,
          attention_kernel="flash",
          dtype=cfg_cp.dtype,
          dropout_rate=cfg_cp.dropout_rate,
          attention_type=AttentionType(cfg_cp.attention_type),
          q_lora_rank=cfg_cp.q_lora_rank,
          kv_lora_rank=cfg_cp.kv_lora_rank,
          qk_nope_head_dim=cfg_cp.qk_nope_head_dim,
          qk_rope_head_dim=cfg_cp.qk_rope_head_dim,
          v_head_dim=cfg_cp.v_head_dim,
          model_mode=MODEL_MODE_PREFILL,
          rngs=self.nnx_rng,
      )
    nnx.update(attention_as_mla_flash_cp, ref["state"])
    ring_graphdef, ring_state = nnx.split(attention_as_mla_flash_cp)

    def ring_loss(x, st, seg, pos):
      if context_parallel_load_balance:
        context_parallel_size = cfg_cp.ici_context_parallelism
        x = max_utils.reorder_sequence(x, cp_size=context_parallel_size)
        seg = max_utils.reorder_sequence(seg, cp_size=context_parallel_size)
        pos = max_utils.reorder_sequence(pos, cp_size=context_parallel_size)
      ring_merged = nnx.merge(ring_graphdef, st)
      output, _ = ring_merged(
          x,
          x,
          decoder_segment_ids=seg,
          inputs_positions=pos,
          deterministic=True,
          model_mode=MODEL_MODE_TRAIN,
      )
      return jnp.mean(output.astype(jnp.float32) ** 2), output

    with jax.set_mesh(mesh_cp), nn_partitioning.axis_rules(cfg_cp.logical_axis_rules):
      (_, mla_generic_flash_cp_output), ring_grad = jax.jit(jax.value_and_grad(ring_loss, argnums=0, has_aux=True))(
          lnx, ring_state, decoder_segment_ids, decoder_positions
      )
    if context_parallel_load_balance and cfg_cp.ici_context_parallelism > 1:
      mla_generic_flash_cp_output = max_utils.reorder_sequence(
          tensor=mla_generic_flash_cp_output,
          cp_size=cfg_cp.ici_context_parallelism,
          seq_dim=1,
          to_contiguous=True,
      )
    mla_generic_flash_cp_output = jax.device_get(mla_generic_flash_cp_output)
    ring_grad = jax.device_get(ring_grad)

    self.assertTrue(
        jax.numpy.allclose(mla_generic_output, mla_generic_flash_cp_output, rtol=1e-02, atol=1e-02, equal_nan=False),
        msg="MLA logits from generic dot product and flash attention + ring context parallelism are not close. "
        f"context_parallel_load_balance={context_parallel_load_balance}.",
    )
    self.assertTrue(
        jax.numpy.allclose(generic_grad, ring_grad, rtol=1e-02, atol=1e-06, equal_nan=False),
        msg="MLA input gradients from generic dot product and flash attention + ring context parallelism are not close. "
        f"context_parallel_load_balance={context_parallel_load_balance}.",
    )

  @parameterized.named_parameters(
      {
          "testcase_name": "no_lb_cp2",
          "context_parallel_load_balance": False,
          "ici_context_parallelism": 2,
          "indexer_topk": 256,
      },
      {
          "testcase_name": "lb_cp4_smallk",
          "context_parallel_load_balance": True,
          "ici_context_parallelism": 4,
          "indexer_topk": 32,
      },
  )
  @pytest.mark.tpu_only
  def test_tpu_dot_product_context_parallel_with_indexer(
      self, context_parallel_load_balance, ici_context_parallelism=2, indexer_topk=256
  ):
    """Test equivalence between single-device dot_product MLA + Indexer and multi-device dot_product + CP + Indexer"""
    config_arguments = {
        "per_device_batch_size": 1.0,
        "run_name": "test",
        "enable_checkpointing": False,
        "base_emb_dim": 256,
        "base_num_query_heads": 4,
        "base_num_kv_heads": 4,
        "max_target_length": 512,
        "attention_type": AttentionType.MLA.value,
        "use_indexer": True,
        "indexer_loss_scaling_factor": 0.0,
        "indexer_topk": indexer_topk,
        "q_lora_rank": 4,
        "kv_lora_rank": 4,
        "qk_nope_head_dim": 128,
        "qk_rope_head_dim": 64,
        "v_head_dim": 128,
        "dtype": "float32",
    }

    # Jit both sides to avoid ~300 per-op eager TPU compiles; `need_grad=True` returns the jitted reference forward
    # (shared with the flash all-gather CP cases). Jitting can perturb borderline `top_k` ties (the flash
    # `no_lb_cp2_seq384` case fails parity under jit), but these configs match under jit.
    ref = self._get_mla_cp_generic_ref(
        {**config_arguments, "attention": "dot_product"}, structured_data=True, need_grad=True
    )
    cfg = ref["cfg"]
    lnx = ref["lnx"]
    decoder_segment_ids = ref["decoder_segment_ids"]
    decoder_positions = ref["decoder_positions"]
    mla_generic_output = ref["output"]
    generic_state = ref["state"]

    cfg_cp = pyconfig.initialize(
        [sys.argv[0], get_test_config_path()],
        **config_arguments,
        attention="dot_product",
        rope_type=cfg.rope_type,
        context_parallel_strategy="all_gather",
        context_parallel_load_balance=context_parallel_load_balance,
        ici_context_parallelism=ici_context_parallelism,
    )
    devices_array_cp = maxtext_utils.create_device_mesh(cfg_cp)
    mesh_cp = Mesh(devices_array_cp, cfg_cp.mesh_axes)
    with nn_partitioning.axis_rules(cfg_cp.logical_axis_rules):
      attention_as_mla_cp = MLA(
          config=cfg_cp,
          num_query_heads=cfg_cp.num_query_heads,
          num_kv_heads=cfg_cp.num_kv_heads,
          head_dim=cfg_cp.head_dim,
          inputs_q_shape=lnx.shape,
          inputs_kv_shape=lnx.shape,
          max_target_length=cfg_cp.max_target_length,
          max_prefill_predict_length=cfg_cp.max_prefill_predict_length,
          mesh=mesh_cp,
          attention_kernel="dot_product",
          dtype=cfg_cp.dtype,
          dropout_rate=cfg_cp.dropout_rate,
          attention_type=AttentionType(cfg_cp.attention_type),
          q_lora_rank=cfg_cp.q_lora_rank,
          kv_lora_rank=cfg_cp.kv_lora_rank,
          qk_nope_head_dim=cfg_cp.qk_nope_head_dim,
          qk_rope_head_dim=cfg_cp.qk_rope_head_dim,
          v_head_dim=cfg_cp.v_head_dim,
          model_mode=MODEL_MODE_PREFILL,
          rngs=self.nnx_rng,
      )
    nnx.update(attention_as_mla_cp, generic_state)

    mla_cp_output = attention_test_util.forward_with_context_expert_parallelism(
        cfg_cp,
        mesh_cp,
        attention_as_mla_cp,
        lnx,
        decoder_segment_ids,
        decoder_positions,
        jit_indexer=True,
    )

    mla_cp_output = jax.device_get(mla_cp_output)

    tol = 1e-02 if context_parallel_load_balance else 2e-02
    self.assertTrue(
        jax.numpy.allclose(mla_generic_output, mla_cp_output, rtol=tol, atol=tol, equal_nan=False),
        msg=(
            "MLA+Indexer logits from single-device dot product and multi-device dot product context parallelism are"
            f" not close. context_parallel_load_balance={context_parallel_load_balance}."
        ),
    )

  @parameterized.named_parameters(
      {
          "testcase_name": "no_lb_cp2",
          "context_parallel_load_balance": False,
          "ici_context_parallelism": 2,
          "indexer_topk": 256,
          "check_grad": True,
      },
      {
          "testcase_name": "lb_cp4_smallk",
          "context_parallel_load_balance": True,
          "ici_context_parallelism": 4,
          "indexer_topk": 32,
          "check_grad": True,
      },
  )
  @pytest.mark.tpu_only
  def test_tpu_flash_attention_context_parallel_with_indexer(
      self, context_parallel_load_balance, ici_context_parallelism=2, indexer_topk=256, check_grad=True
  ):
    self._check_flash_attention_context_parallel_with_indexer(
        context_parallel_load_balance,
        ici_context_parallelism=ici_context_parallelism,
        indexer_topk=indexer_topk,
        check_grad=check_grad,
    )

  # Slow (~22-29 s per TPU flavor, eager because jitting perturbs top_k ties); it only guards the
  # `math.gcd(block_q, shard_len)` clamp in attention_op for CP shard lengths that 128 does not divide
  # (384 / cp2 = 192 -> block 64), so it runs on scheduled CI only.
  @pytest.mark.scheduled_only
  @pytest.mark.tpu_only
  def test_tpu_flash_attention_context_parallel_with_indexer_no_lb_cp2_seq384(self):
    self._check_flash_attention_context_parallel_with_indexer(
        context_parallel_load_balance=False,
        ici_context_parallelism=2,
        indexer_topk=256,
        max_target_length=384,
        check_grad=False,
    )

  def _check_flash_attention_context_parallel_with_indexer(
      self,
      context_parallel_load_balance,
      ici_context_parallelism=2,
      indexer_topk=256,
      max_target_length=512,
      check_grad=True,
  ):
    """Tests forward logits (and input gradients) for all-gather flash CP MLA + Indexer."""
    config_arguments = {
        "per_device_batch_size": 1.0,
        "run_name": "test",
        "enable_checkpointing": False,
        "base_emb_dim": 256,
        "base_num_query_heads": 4,
        "base_num_kv_heads": 4,
        "max_target_length": max_target_length,
        "sa_block_q": 128,
        "sa_block_kv": 128,
        "sa_block_kv_compute": 128,
        "sa_block_q_dkv": 128,
        "sa_block_kv_dkv": 128,
        "sa_block_kv_dkv_compute": 128,
        "attention_type": AttentionType.MLA.value,
        "use_indexer": True,
        "indexer_loss_scaling_factor": 0.1,
        "indexer_topk": indexer_topk,
        "q_lora_rank": 4,
        "kv_lora_rank": 4,
        "qk_nope_head_dim": 128,
        "qk_rope_head_dim": 64,
        "v_head_dim": 128,
        "dtype": "float32",
    }

    ref = self._get_mla_cp_generic_ref(
        {**config_arguments, "attention": "dot_product"}, structured_data=True, need_grad=check_grad
    )
    cfg = ref["cfg"]
    lnx = ref["lnx"]
    decoder_segment_ids = ref["decoder_segment_ids"]
    decoder_positions = ref["decoder_positions"]
    mla_generic_output = ref["output"]
    generic_grad = ref["grad"]

    cfg_cp = pyconfig.initialize(
        [sys.argv[0], get_test_config_path()],
        **config_arguments,
        attention="flash",
        rope_type=cfg.rope_type,
        context_parallel_strategy="all_gather",
        context_parallel_load_balance=context_parallel_load_balance,
        ici_context_parallelism=ici_context_parallelism,
        use_tokamax_splash=True,
        use_jax_splash=False,
        packing=False,
    )
    devices_array_cp = maxtext_utils.create_device_mesh(cfg_cp)
    mesh_cp = Mesh(devices_array_cp, cfg_cp.mesh_axes)
    with nn_partitioning.axis_rules(cfg_cp.logical_axis_rules):
      attention_as_mla_flash_cp = MLA(
          config=cfg_cp,
          num_query_heads=cfg_cp.num_query_heads,
          num_kv_heads=cfg_cp.num_kv_heads,
          head_dim=cfg_cp.head_dim,
          inputs_q_shape=lnx.shape,
          inputs_kv_shape=lnx.shape,
          max_target_length=cfg_cp.max_target_length,
          max_prefill_predict_length=cfg_cp.max_prefill_predict_length,
          mesh=mesh_cp,
          attention_kernel="flash",
          dtype=cfg_cp.dtype,
          dropout_rate=cfg_cp.dropout_rate,
          attention_type=AttentionType(cfg_cp.attention_type),
          q_lora_rank=cfg_cp.q_lora_rank,
          kv_lora_rank=cfg_cp.kv_lora_rank,
          qk_nope_head_dim=cfg_cp.qk_nope_head_dim,
          qk_rope_head_dim=cfg_cp.qk_rope_head_dim,
          v_head_dim=cfg_cp.v_head_dim,
          model_mode=MODEL_MODE_PREFILL,
          rngs=self.nnx_rng,
      )
    nnx.update(attention_as_mla_flash_cp, ref["state"])
    tol = 1e-02 if context_parallel_load_balance else 2e-02

    if check_grad:
      cp_graphdef, cp_state = nnx.split(attention_as_mla_flash_cp)

      def cp_loss(x, st, seg, pos):
        """Computes mean-squared MLA CP loss and returns the forward output as aux."""
        if context_parallel_load_balance:
          context_parallel_size = cfg_cp.ici_context_parallelism
          x = max_utils.reorder_sequence(x, cp_size=context_parallel_size)
          seg = max_utils.reorder_sequence(seg, cp_size=context_parallel_size)
          pos = max_utils.reorder_sequence(pos, cp_size=context_parallel_size)
        cp_merged = nnx.merge(cp_graphdef, st)
        output, _ = cp_merged(
            x,
            x,
            decoder_segment_ids=seg,
            inputs_positions=pos,
            deterministic=True,
            model_mode=MODEL_MODE_TRAIN,
        )
        return jnp.mean(output.astype(jnp.float32) ** 2), output

      with jax.set_mesh(mesh_cp), nn_partitioning.axis_rules(cfg_cp.logical_axis_rules):
        (_, mla_generic_flash_cp_output), cp_grad = jax.jit(jax.value_and_grad(cp_loss, argnums=0, has_aux=True))(
            lnx, cp_state, decoder_segment_ids, decoder_positions
        )
      if context_parallel_load_balance and cfg_cp.ici_context_parallelism > 1:
        mla_generic_flash_cp_output = max_utils.reorder_sequence(
            tensor=mla_generic_flash_cp_output,
            cp_size=cfg_cp.ici_context_parallelism,
            seq_dim=1,
            to_contiguous=True,
        )
      mla_generic_flash_cp_output = jax.device_get(mla_generic_flash_cp_output)
      cp_grad = jax.device_get(cp_grad)
      self.assertTrue(
          jax.numpy.allclose(generic_grad, cp_grad, rtol=1e-02, atol=1e-06, equal_nan=False),
          msg=(
              "MLA+Indexer input gradients from generic dot product and flash attention + all-gather context"
              f" parallelism are not close. context_parallel_load_balance={context_parallel_load_balance}."
          ),
      )
    else:
      mla_generic_flash_cp_output = attention_test_util.forward_with_context_expert_parallelism(
          cfg_cp,
          mesh_cp,
          attention_as_mla_flash_cp,
          lnx,
          decoder_segment_ids,
          decoder_positions,
      )
      mla_generic_flash_cp_output = jax.device_get(mla_generic_flash_cp_output)

    self.assertTrue(
        jax.numpy.allclose(mla_generic_output, mla_generic_flash_cp_output, rtol=tol, atol=tol, equal_nan=False),
        msg=(
            "MLA+Indexer logits from generic dot product and flash attention + all-gather context parallelism are not"
            f" close. context_parallel_load_balance={context_parallel_load_balance}."
        ),
    )

  @parameterized.named_parameters(
      {
          "testcase_name": "no_lb_cp2",
          "context_parallel_load_balance": False,
          "ici_context_parallelism": 2,
          "indexer_topk": 256,
      },
      {
          "testcase_name": "lb_cp4_smallk",
          "context_parallel_load_balance": True,
          "ici_context_parallelism": 4,
          "indexer_topk": 32,
      },
  )
  @pytest.mark.tpu_only
  def test_tpu_flash_attention_ring_context_parallel_with_indexer(
      self, context_parallel_load_balance, ici_context_parallelism=2, indexer_topk=256
  ):
    """Tests forward logits and input gradients for ring flash CP MLA + Indexer."""
    config_arguments = {
        "per_device_batch_size": 1.0,
        "run_name": "test",
        "enable_checkpointing": False,
        "base_emb_dim": 256,
        "base_num_query_heads": 4,
        "base_num_kv_heads": 4,
        "max_target_length": 512,
        "sa_block_q": 128,
        "sa_block_kv": 128,
        "sa_block_kv_compute": 128,
        "sa_block_q_dkv": 128,
        "sa_block_kv_dkv": 128,
        "sa_block_kv_dkv_compute": 128,
        "attention_type": AttentionType.MLA.value,
        "use_indexer": True,
        "indexer_loss_scaling_factor": 0.1,
        "indexer_topk": indexer_topk,
        "q_lora_rank": 4,
        "kv_lora_rank": 4,
        "qk_nope_head_dim": 128,
        "qk_rope_head_dim": 64,
        "v_head_dim": 128,
        "dtype": "float32",
    }

    ref = self._get_mla_cp_generic_ref(
        {**config_arguments, "attention": "dot_product"}, structured_data=True, need_grad=True
    )
    cfg = ref["cfg"]
    lnx = ref["lnx"]
    decoder_segment_ids = ref["decoder_segment_ids"]
    decoder_positions = ref["decoder_positions"]
    mla_generic_output = ref["output"]
    generic_grad = ref["grad"]

    cfg_cp = pyconfig.initialize(
        [sys.argv[0], get_test_config_path()],
        **config_arguments,
        attention="flash",
        rope_type=cfg.rope_type,
        context_parallel_strategy="ring",
        context_parallel_load_balance=context_parallel_load_balance,
        ici_context_parallelism=ici_context_parallelism,
        use_tokamax_splash=True,
        use_jax_splash=False,
        packing=False,
    )
    devices_array_cp = maxtext_utils.create_device_mesh(cfg_cp)
    mesh_cp = Mesh(devices_array_cp, cfg_cp.mesh_axes)
    with nn_partitioning.axis_rules(cfg_cp.logical_axis_rules):
      attention_as_mla_flash_cp = MLA(
          config=cfg_cp,
          num_query_heads=cfg_cp.num_query_heads,
          num_kv_heads=cfg_cp.num_kv_heads,
          head_dim=cfg_cp.head_dim,
          inputs_q_shape=lnx.shape,
          inputs_kv_shape=lnx.shape,
          max_target_length=cfg_cp.max_target_length,
          max_prefill_predict_length=cfg_cp.max_prefill_predict_length,
          mesh=mesh_cp,
          attention_kernel="flash",
          dtype=cfg_cp.dtype,
          dropout_rate=cfg_cp.dropout_rate,
          attention_type=AttentionType(cfg_cp.attention_type),
          q_lora_rank=cfg_cp.q_lora_rank,
          kv_lora_rank=cfg_cp.kv_lora_rank,
          qk_nope_head_dim=cfg_cp.qk_nope_head_dim,
          qk_rope_head_dim=cfg_cp.qk_rope_head_dim,
          v_head_dim=cfg_cp.v_head_dim,
          model_mode=MODEL_MODE_PREFILL,
          rngs=self.nnx_rng,
      )
    nnx.update(attention_as_mla_flash_cp, ref["state"])
    ring_graphdef, ring_state = nnx.split(attention_as_mla_flash_cp)

    def ring_loss(x, st, seg, pos):
      if context_parallel_load_balance:
        context_parallel_size = cfg_cp.ici_context_parallelism
        x = max_utils.reorder_sequence(x, cp_size=context_parallel_size)
        seg = max_utils.reorder_sequence(seg, cp_size=context_parallel_size)
        pos = max_utils.reorder_sequence(pos, cp_size=context_parallel_size)
      ring_merged = nnx.merge(ring_graphdef, st)
      output, _ = ring_merged(
          x,
          x,
          decoder_segment_ids=seg,
          inputs_positions=pos,
          deterministic=True,
          model_mode=MODEL_MODE_TRAIN,
      )
      return jnp.mean(output.astype(jnp.float32) ** 2), output

    with jax.set_mesh(mesh_cp), nn_partitioning.axis_rules(cfg_cp.logical_axis_rules):
      (_, mla_generic_flash_cp_output), ring_grad = jax.jit(jax.value_and_grad(ring_loss, argnums=0, has_aux=True))(
          lnx, ring_state, decoder_segment_ids, decoder_positions
      )
    if context_parallel_load_balance and cfg_cp.ici_context_parallelism > 1:
      mla_generic_flash_cp_output = max_utils.reorder_sequence(
          tensor=mla_generic_flash_cp_output,
          cp_size=cfg_cp.ici_context_parallelism,
          seq_dim=1,
          to_contiguous=True,
      )
    mla_generic_flash_cp_output = jax.device_get(mla_generic_flash_cp_output)
    ring_grad = jax.device_get(ring_grad)

    tol = 1e-02 if context_parallel_load_balance else 2e-02
    self.assertTrue(
        jax.numpy.allclose(mla_generic_output, mla_generic_flash_cp_output, rtol=tol, atol=tol, equal_nan=False),
        msg="MLA+Indexer logits from generic dot product and flash attention + ring context parallelism are not close. "
        f"context_parallel_load_balance={context_parallel_load_balance}.",
    )
    self.assertTrue(
        jax.numpy.allclose(generic_grad, ring_grad, rtol=1e-02, atol=1e-06, equal_nan=False),
        msg=(
            "MLA+Indexer input gradients from generic dot product and flash attention + ring context parallelism are"
            f" not close. context_parallel_load_balance={context_parallel_load_balance}."
        ),
    )

  def get_indexer_test_data(self, batch_size, q_len, kv_len, num_heads, head_dim):
    """Helper to generate random data for indexer tests."""
    key_q, key_k, key_is = jax.random.split(self.rng, 3)
    query = jax.random.normal(key_q, (batch_size, q_len, num_heads, head_dim))
    key = jax.random.normal(key_k, (batch_size, kv_len, num_heads, head_dim))
    indexer_score = jax.random.normal(key_is, (batch_size, q_len, kv_len))
    return query, key, indexer_score

  def get_causal_mask_for_indexer(self, batch_size, q_len, kv_len):
    """Helper to generate a causal mask with DEFAULT_MASK_VALUE."""
    row_ids = jnp.arange(q_len)[:, None]
    col_ids = jnp.arange(kv_len)[None, :]
    attention_mask = jnp.where(col_ids <= row_ids, 0.0, DEFAULT_MASK_VALUE)
    attention_mask = jnp.broadcast_to(attention_mask, (batch_size, q_len, kv_len))
    return attention_mask

  def test_indexer_loss(self):
    """Test indexer loss computation."""
    mla_config_args = self.config_arguments.copy()
    mla_config_args["use_indexer"] = True
    mla_config_args["attention"] = "dot_product"
    _, mla = self.init_mla(mla_config_args, rope_type="default")

    batch_size = 2
    q_len = 3
    kv_len = 4
    num_heads = 5
    head_dim = 6
    scaling_factor = 0.5

    query, key, indexer_score = self.get_indexer_test_data(batch_size, q_len, kv_len, num_heads, head_dim)

    # Causal mask
    attention_mask = self.get_causal_mask_for_indexer(batch_size, q_len, kv_len)
    indexer_score += attention_mask

    topk_values, _ = jax.lax.top_k(indexer_score, k=2)
    indexer_mask = mla.indexer.generate_mask(indexer_score, topk_values) + attention_mask

    loss_dense = mla.calculate_indexer_loss(
        indexer_score=indexer_score,
        query=query,
        key=key,
        attention_mask=attention_mask,
        indexer_mask=indexer_mask,
        sparse_loss=False,
        scaling_factor=scaling_factor,
    )

    loss_sparse = mla.calculate_indexer_loss(
        indexer_score=indexer_score,
        query=query,
        key=key,
        attention_mask=attention_mask,
        indexer_mask=indexer_mask,
        sparse_loss=True,
        scaling_factor=scaling_factor,
    )

    np.testing.assert_array_less(0.0, loss_dense)
    np.testing.assert_array_less(0.0, loss_sparse)

  def test_indexer_loss_kl_divergence_zero(self):
    """Test that KL divergence is 0 when target and pred distributions match exactly."""
    mla_config_args = self.config_arguments.copy()
    mla_config_args["use_indexer"] = True
    mla_config_args["attention"] = "dot_product"
    _, mla = self.init_mla(mla_config_args, rope_type="default")

    batch_size = 2
    q_len = 3
    kv_len = 4
    num_heads = 5
    head_dim = 6

    # Setup perfectly matching distributions
    # Make query and key such that einsum yields zeros (so softmax gives uniform distribution over unmasked)
    query = jnp.zeros((batch_size, q_len, num_heads, head_dim))
    key = jnp.zeros((batch_size, kv_len, num_heads, head_dim))

    # Causal mask
    attention_mask = self.get_causal_mask_for_indexer(batch_size, q_len, kv_len)

    # Indexer score matches the shape and is uniform
    indexer_score = jnp.zeros((batch_size, q_len, kv_len)) + attention_mask

    topk_values, _ = jax.lax.top_k(indexer_score, k=2)
    indexer_mask = mla.indexer.generate_mask(indexer_score, topk_values) + attention_mask

    loss = mla.calculate_indexer_loss(
        indexer_score=indexer_score,
        query=query,
        key=key,
        attention_mask=attention_mask,
        indexer_mask=indexer_mask,
        sparse_loss=False,
        scaling_factor=1.0,
    )

    np.testing.assert_allclose(loss, 0.0, atol=1e-5)

  def test_indexer_with_approx_top_k(self):
    """Verify indexer runs with both approx and exact top-k."""
    for use_approx in [False, True]:
      with self.subTest(indexer_use_approx_top_k=use_approx):
        mla_config_args = self.config_arguments.copy()
        mla_config_args["use_indexer"] = True
        mla_config_args["indexer_use_approx_top_k"] = use_approx
        mla_config_args["indexer_topk"] = 4  # Force indexer to run instead of returning early
        mla_config_args["attention"] = "dot_product"

        cfg, mla = self.init_mla(mla_config_args, rope_type="default")

        lnx, decoder_segment_ids, decoder_positions = self.get_structured_data(cfg, cfg.dtype)

        # Run forward pass which triggers indexer
        out, _ = mla(
            lnx,
            lnx,
            decoder_segment_ids=decoder_segment_ids,
            inputs_positions=decoder_positions,
            deterministic=True,
            model_mode=MODEL_MODE_TRAIN,
        )
        self.assertIsNotNone(out)

  def test_approx_top_k_recall(self):
    """Verify that approx_max_k meets the specified recall target compared to exact top_k."""
    jax_rng = jax.random.PRNGKey(0)

    # We need a large enough N to make the approximation meaningful.
    # Use shape [batch=4, queries=16, N=1024]
    batch, queries, N = 4, 16, 1024
    K = 64
    recall_target = 0.95

    # Generate random scores
    scores = jax.random.normal(jax_rng, (batch, queries, N))

    # 1. Run exact Top-K
    _, true_indices = jax.lax.top_k(scores, k=K)  # [batch, queries, K]

    # 2. Run approx Top-K
    _, approx_indices = jax.lax.approx_max_k(scores, k=K, recall_target=recall_target)  # [batch, queries, K]

    # 3. Calculate Recall
    # Broadcast compare true_indices [B, Q, K, 1] and approx_indices [B, Q, 1, K]
    matches = (true_indices[..., None] == approx_indices[..., None, :]).any(axis=-1)  # [B, Q, K]
    num_matches = matches.sum(axis=-1)  # [B, Q]
    actual_recalls = num_matches / K  # [B, Q]
    mean_recall = jnp.mean(actual_recalls)

    print(f"\nApprox Top-K Recall Target: {recall_target}, Actual Mean Recall: {mean_recall:.4f}")

    # Assert that the actual recall is equal or exceeds the target.
    self.assertGreaterEqual(mean_recall, recall_target)

  def test_indexer_gradients(self):
    # Test that gradients do NOT flow back to inputs
    bsz, seqlen = 2, 8
    inputs_positions = jnp.broadcast_to(jnp.arange(seqlen)[None, :], (bsz, seqlen))

    for sparse_training in [False, True]:
      with self.subTest(indexer_sparse_training=sparse_training):
        argv = [
            "",
            get_test_config_path(),
            "run_name=test",
            "attention_type=mla",
            "attention=dot_product",
            "use_indexer=True",
            f"indexer_sparse_training={sparse_training}",
            "max_target_length=16",
            "indexer_topk=4",
            "indexer_n_heads=2",
            "indexer_head_dim=8",
            "emb_dim=16",
            "qk_rope_head_dim=4",
            "q_lora_rank=16",
        ]
        config = pyconfig.initialize(argv)
        rngs = nnx.Rngs(0)
        mesh = jax.sharding.Mesh(jax.devices(), ("data",))
        rope = embeddings.RotaryEmbedding(
            min_timescale=1,
            max_timescale=10000,
            mesh=mesh,
            embedding_dims=config.qk_rope_head_dim,
            fprop_dtype=jnp.float32,
            rngs=rngs,
        )
        rope.interleave = False

        mla = MLA(
            config=config,
            num_query_heads=config.num_query_heads,
            num_kv_heads=config.num_kv_heads,
            head_dim=config.head_dim,
            max_target_length=config.max_target_length,
            mesh=mesh,
            attention_kernel="dot_product",
            inputs_q_shape=(bsz, seqlen, config.emb_dim),
            inputs_kv_shape=(bsz, seqlen, config.emb_dim),
            dtype=jnp.float32,
            weight_dtype=jnp.float32,
            q_lora_rank=config.q_lora_rank,
            kv_lora_rank=config.kv_lora_rank,
            qk_nope_head_dim=config.qk_nope_head_dim,
            qk_rope_head_dim=config.qk_rope_head_dim,
            v_head_dim=config.v_head_dim,
            rngs=rngs,
        )

        inputs_q = jnp.ones((bsz, seqlen, config.emb_dim))
        inputs_kv = jnp.ones((bsz, seqlen, config.emb_dim))
        low_rank_q = jnp.ones((bsz, seqlen, config.q_lora_rank))

        def full_indexer_loss_fn(inputs_q, inputs_kv, low_rank_q, mla, sparse_training=sparse_training):
          # 1. Main model projections
          # We ignore the low_rank_q returned here and use the explicitly passed one
          # to directly verify its gradients.
          query, _ = mla.mla_query_projection(inputs_q, inputs_positions, MODEL_MODE_TRAIN)
          key, _, _ = mla.mla_kv_projection(inputs_kv, inputs_positions, None, MODEL_MODE_TRAIN, None)

          # 2. Indexer forward
          indexer_mask, _, indexer_score = mla.indexer(
              inputs_q=inputs_q,
              low_rank_q=low_rank_q,
              inputs_kv=inputs_kv,
              inputs_positions=inputs_positions,
          )

          # 3. Calculate full KL loss
          loss = mla.calculate_indexer_loss(
              indexer_score=indexer_score,
              query=query,
              key=key,
              attention_mask=None,
              indexer_mask=indexer_mask,
              sparse_loss=sparse_training,
              scaling_factor=1.0,
          )
          return loss

        # Calculate gradients with respect to input embeddings and low_rank_q
        grad_fn = nnx.grad(full_indexer_loss_fn, argnums=(0, 1, 2))
        grad_q, grad_kv, grad_low_rank_q = grad_fn(inputs_q, inputs_kv, low_rank_q, mla)

        # Gradients should be exactly zero because:
        # a) Indexer inputs are detached in Indexer.__call__
        # b) Main model query/key are detached in calculate_indexer_loss
        self.assertTrue(jnp.all(grad_q == 0.0))
        self.assertTrue(jnp.all(grad_kv == 0.0))
        self.assertTrue(jnp.all(grad_low_rank_q == 0.0))

  def old_generate_mask(self, topk_indices, s, dtype=jnp.float32):
    """Old baseline implementation using pairwise broadcast comparison.

    Retained exclusively in unit tests as a ground-truth reference for cross-checking mathematical equivalence.
    """
    is_topk = (jnp.arange(s) == topk_indices[..., None]).any(axis=-2)
    val_true = jnp.array(0.0, dtype=dtype)
    val_false = jnp.array(DEFAULT_MASK_VALUE, dtype=dtype)
    return jnp.where(is_topk, val_true, val_false)

  def test_generate_mask_threshold_equivalence(self):
    """Verifies that TPU-native threshold cutoff masking matches exact top-k selection when scores are unique."""
    mla_config_args = self.config_arguments.copy()
    mla_config_args["use_indexer"] = True
    mla_config_args["indexer_topk"] = 64
    mla_config_args["attention"] = "dot_product"

    _, mla = self.init_mla(mla_config_args, rope_type="default")

    jax_rng = jax.random.PRNGKey(0)
    b, t, s, k = 2, 128, 1024, 64
    dtype = jnp.float32

    scores = jax.random.normal(jax_rng, (b, t, s), dtype=dtype)
    # Add tiny position-dependent epsilon so all scores are strictly unique (preventing sorting tie-breaker divergence)
    scores = scores + jnp.arange(s, dtype=dtype) * (1e-6 / s)
    topk_values, topk_indices = jax.lax.top_k(scores, k=k)

    # Call original broadcast Indexer logic for cross-checking
    mask_original = self.old_generate_mask(topk_indices, s, dtype=dtype)

    # Call actual optimized Indexer logic
    mask_threshold = mla.indexer.generate_mask(scores, topk_values)

    self.assertTrue(jnp.allclose(mask_original, mask_threshold, atol=1e-5))

  def test_generate_mask_threshold_ties_exact_k(self):
    """Verifies that prefix-sum pruning guarantees exactly k unmasked tokens even with boundary ties."""
    mla_config_args = self.config_arguments.copy()
    mla_config_args["use_indexer"] = True
    mla_config_args["indexer_topk"] = 3
    mla_config_args["attention"] = "dot_product"
    mla_config_args["indexer_mask_exact_topk"] = True

    _, mla = self.init_mla(mla_config_args, rope_type="default")

    k = 3
    dtype = jnp.float32
    scores = jnp.array(
        [
            [
                [0.9, 0.8, 0.5, 0.5, 0.1, 0.0, -1.0, -2.0, -3.0, -4.0],
                [0.5, 0.5, 0.9, 0.8, 0.1, 0.0, -1.0, -2.0, -3.0, -4.0],
            ]
        ],
        dtype=dtype,
    )

    topk_values, topk_indices = jax.lax.top_k(scores, k=k)
    mask = mla.indexer.generate_mask(scores, topk_values)
    mask_original = self.old_generate_mask(topk_indices, s=scores.shape[-1], dtype=dtype)

    val_true = jnp.array(0.0, dtype=dtype)

    self.assertFalse(jnp.isnan(mask).any())
    self.assertEqual(jnp.sum(mask[0, 0] == val_true), 3)  # Exactly 3 tokens (exact k) unmasked
    self.assertEqual(jnp.sum(mask[0, 1] == val_true), 3)  # Exactly 3 tokens (exact k) unmasked

    # Assert equivalence to original broadcast baseline
    self.assertTrue(jnp.allclose(mask_original, mask, atol=1e-5))

    # Assert exact unmasked elements
    np.testing.assert_array_equal(
        mask[0, 0] == val_true,
        [True, True, True, False, False, False, False, False, False, False],
    )
    np.testing.assert_array_equal(
        mask[0, 1] == val_true,
        [True, False, True, True, False, False, False, False, False, False],
    )

  def test_generate_mask_threshold_ties_unsorted(self):
    """Verifies that elements strictly greater than cutoff are preserved even if they appear after ties."""
    mla_config_args = self.config_arguments.copy()
    mla_config_args["use_indexer"] = True
    mla_config_args["indexer_topk"] = 3
    mla_config_args["attention"] = "dot_product"
    mla_config_args["indexer_mask_exact_topk"] = True

    _, mla = self.init_mla(mla_config_args, rope_type="default")

    k = 3
    dtype = jnp.float32
    scores = jnp.array(
        [
            [
                # 0.9 is strictly greater but appears after three 0.5s.
                # If cumsum was used unconditionally on (score >= cutoff), 0.9 would get rank 4 and be masked out!
                # Correct behavior: keep 0.9, and the first two 0.5s to reach exactly k=3.
                [0.5, 0.5, 0.5, 0.9, 0.1, 0.0, -1.0, -2.0, -3.0, -4.0],
            ]
        ],
        dtype=dtype,
    )

    topk_values, topk_indices = jax.lax.top_k(scores, k=k)
    mask = mla.indexer.generate_mask(scores, topk_values)
    mask_original = self.old_generate_mask(topk_indices, s=scores.shape[-1], dtype=dtype)

    val_true = jnp.array(0.0, dtype=dtype)

    self.assertFalse(jnp.isnan(mask).any())
    self.assertEqual(jnp.sum(mask[0, 0] == val_true), 3)  # Exactly 3 tokens unmasked

    # Assert equivalence to original broadcast baseline
    self.assertTrue(jnp.allclose(mask_original, mask, atol=1e-5))

    np.testing.assert_array_equal(
        mask[0, 0] == val_true,
        [True, True, False, True, False, False, False, False, False, False],
    )

  def test_generate_mask_approx_k_overflow(self):
    """Verifies exact-k guarantee when approx_top_k underestimates the threshold."""
    mla_config_args = self.config_arguments.copy()
    mla_config_args["use_indexer"] = True
    mla_config_args["indexer_topk"] = 3
    mla_config_args["attention"] = "dot_product"
    mla_config_args["indexer_mask_exact_topk"] = True

    _, mla = self.init_mla(mla_config_args, rope_type="default")

    dtype = jnp.float32
    scores = jnp.array(
        [
            [
                # Simulating approx_max_k returning an underestimated threshold of 0.5.
                # However, 0.9, 0.8, 0.7, 0.6 (4 elements) are strictly > 0.5.
                [0.9, 0.8, 0.7, 0.6, 0.5, 0.0, -1.0, -2.0, -3.0, -4.0],
            ]
        ],
        dtype=dtype,
    )

    # Artificially supply a threshold of 0.5 at the end
    topk_values = jnp.array([[[1.0, 1.0, 0.5]]], dtype=dtype)
    mask = mla.indexer.generate_mask(scores, topk_values)

    val_true = jnp.array(0.0, dtype=dtype)

    self.assertFalse(jnp.isnan(mask).any())
    self.assertEqual(jnp.sum(mask[0, 0] == val_true), 3)  # Exactly 3 tokens unmasked

    # It should keep the first 3 elements that are > 0.5 which are 0.9, 0.8, 0.7
    np.testing.assert_array_equal(
        mask[0, 0] == val_true,
        [True, True, True, False, False, False, False, False, False, False],
    )

  def test_generate_mask_threshold_ties_raw(self):
    """Verifies that raw thresholding allows more than k unmasked tokens under boundary ties."""
    mla_config_args = self.config_arguments.copy()
    mla_config_args["use_indexer"] = True
    mla_config_args["indexer_topk"] = 3
    mla_config_args["attention"] = "dot_product"
    mla_config_args["indexer_mask_exact_topk"] = False

    _, mla = self.init_mla(mla_config_args, rope_type="default")

    k = 3
    dtype = jnp.float32
    scores = jnp.array(
        [
            [
                [0.9, 0.8, 0.5, 0.5, 0.1, 0.0, -1.0, -2.0, -3.0, -4.0],
                [0.7, 0.6, 0.5, 0.2, 0.1, 0.0, -1.0, -2.0, -3.0, -4.0],
            ]
        ],
        dtype=dtype,
    )

    topk_values, _ = jax.lax.top_k(scores, k=k)
    mask = mla.indexer.generate_mask(scores, topk_values)

    self.assertFalse(jnp.isnan(mask).any())
    self.assertEqual(jnp.sum(mask[0, 0] == 0.0), 4)  # 4 tokens unmasked (tied >= 0.5)
    self.assertEqual(jnp.sum(mask[0, 1] == 0.0), 3)  # Exactly 3 tokens unmasked (no boundary ties)

  def test_generate_mask_sequence_smaller_than_k(self):
    """Verifies that the indexer handles sequence length smaller than or equal to k by returning None."""
    mla_config_args = self.config_arguments.copy()
    mla_config_args["use_indexer"] = True
    mla_config_args["indexer_topk"] = 10  # k = 10
    mla_config_args["attention"] = "dot_product"

    cfg, mla = self.init_mla(mla_config_args, rope_type="default")

    dtype = jnp.float32
    inputs_q = jnp.zeros((1, 5, cfg.emb_dim), dtype=dtype)
    inputs_kv = jnp.zeros((1, 5, cfg.emb_dim), dtype=dtype)  # s = 5 <= k
    low_rank_q = jnp.zeros((1, 5, cfg.q_lora_rank), dtype=dtype)
    inputs_positions = jnp.zeros((1, 5), dtype=jnp.int32)

    mask, indices, score = mla.indexer(
        inputs_q=inputs_q,
        low_rank_q=low_rank_q,
        inputs_kv=inputs_kv,
        inputs_positions=inputs_positions,
    )

    self.assertIsNone(mask)
    self.assertIsNone(indices)
    self.assertIsNone(score)

  def test_indexer_short_sequence_mask_contract_by_mode(self):
    """Verifies short-sequence Indexer returns None in AR mode while keeping attention_mask in train/prefill."""
    mla_config_args = self.config_arguments.copy()
    mla_config_args.update(
        {
            "use_indexer": True,
            "use_index_share": False,
            "indexer_n_heads": 4,
            "indexer_head_dim": 32,
            "indexer_topk": 16,
            "attention": "dot_product",
            "max_prefill_predict_length": 4,
            "max_target_length": 8,
            "per_device_batch_size": 1,
        }
    )
    cfg, mla = self.init_mla(mla_config_args, rope_type="default")
    batch = cfg.global_batch_size_to_train_on
    dtype = jnp.float32

    # Train mode keeps attention_mask non-None (required by tpu_tokamax_ring).
    train_mask = jnp.zeros((batch, 5, 5), dtype=dtype)
    mask_train, _, score_train = mla.indexer(
        inputs_q=jnp.zeros((batch, 5, cfg.emb_dim), dtype=dtype),
        low_rank_q=jnp.zeros((batch, 5, cfg.q_lora_rank), dtype=dtype),
        inputs_kv=jnp.zeros((batch, 5, cfg.emb_dim), dtype=dtype),
        inputs_positions=jnp.broadcast_to(jnp.arange(5, dtype=jnp.int32), (batch, 5)),
        attention_mask=train_mask,
        model_mode=MODEL_MODE_TRAIN,
    )
    self.assertIs(mask_train, train_mask)
    self.assertIs(score_train, train_mask)

    # Prefill mode keeps attention_mask non-None and populates IndexerKVCache_0.
    prefill_mask = jnp.zeros((batch, 4, 4), dtype=dtype)
    mask_prefill, cached_s_prefill, score_prefill = mla.indexer(
        inputs_q=jnp.zeros((batch, 4, cfg.emb_dim), dtype=dtype),
        low_rank_q=jnp.zeros((batch, 4, cfg.q_lora_rank), dtype=dtype),
        inputs_kv=jnp.zeros((batch, 4, cfg.emb_dim), dtype=dtype),
        inputs_positions=jnp.broadcast_to(jnp.arange(4, dtype=jnp.int32), (batch, 4)),
        attention_mask=prefill_mask,
        decoder_segment_ids=jnp.ones((batch, 4), dtype=jnp.int32),
        kv_cache=mla.IndexerKVCache_0,
        model_mode=MODEL_MODE_PREFILL,
    )
    self.assertIs(mask_prefill, prefill_mask)
    self.assertIs(score_prefill, prefill_mask)
    self.assertEqual(cached_s_prefill.shape, (batch, 4))

    # AR mode receives a width-1 attention_mask; returning None avoids an empty AR slice in AttentionOp.
    ar_mask = jnp.zeros((batch, 1, 1), dtype=dtype)
    mask_ar, cached_s_ar, score_ar = mla.indexer(
        inputs_q=jnp.zeros((batch, 1, cfg.emb_dim), dtype=dtype),
        low_rank_q=jnp.zeros((batch, 1, cfg.q_lora_rank), dtype=dtype),
        inputs_kv=jnp.zeros((batch, 1, cfg.emb_dim), dtype=dtype),
        inputs_positions=jnp.full((batch, 1), 4, dtype=jnp.int32),
        attention_mask=ar_mask,
        decoder_segment_ids=jnp.ones((batch, 1), dtype=jnp.int32),
        kv_cache=mla.IndexerKVCache_0,
        model_mode=MODEL_MODE_AUTOREGRESSIVE,
    )
    self.assertIsNone(mask_ar)
    self.assertIsNone(score_ar)
    self.assertEqual(cached_s_ar.shape, (batch, 8))

  def test_mla_indexer_loss_chunking_parity(self):
    """Tests that MLA calculate_indexer_loss produces identically the same loss regardless of head_chunk_size."""
    rng = jax.random.PRNGKey(0)
    batch_size = 2
    q_len = 16
    s_len = 16
    heads = 4
    dim = 8

    # Mock inputs
    indexer_score = jax.random.normal(rng, (batch_size, q_len, s_len))
    query = jax.random.normal(rng, (batch_size, q_len, heads, dim))
    key = jax.random.normal(rng, (batch_size, s_len, heads, dim))
    attention_mask = None
    indexer_mask = jax.random.uniform(rng, (batch_size, q_len, s_len)) < 0.2

    # Initialize a dummy config
    cfg = pyconfig.initialize(
        [
            None,
            "maxtext/configs/base.yml",
            "attention=dot_product",
            "num_query_heads=4",
            "num_kv_heads=4",
            "head_dim=8",
            "indexer_topk=4",
            "attention_type=mla",
        ]
    )

    mla = MLA(
        config=cfg,
        num_query_heads=heads,
        num_kv_heads=heads,
        head_dim=dim,
        dtype=jnp.float32,
        weight_dtype=jnp.float32,
        q_lora_rank=8,
        kv_lora_rank=8,
        qk_rope_head_dim=8,
        qk_nope_head_dim=8,
        v_head_dim=8,
        max_position_embeddings=128,
        original_max_position_embeddings=128,
        max_target_length=128,
        attention_kernel="dot_product",
        mesh=None,
        inputs_q_shape=(2, 16, 8),
        inputs_kv_shape=(2, 16, 8),
        rngs=nnx.Rngs(0),
    )

    # 1. Native Evaluation (No Chunking)
    cfg_dense = copy.deepcopy(cfg)
    object.__setattr__(cfg_dense, "mla_qk_head_chunk_size", 0)
    mla.config = cfg_dense

    loss_native = mla.calculate_indexer_loss(
        indexer_score=indexer_score,
        query=query,
        key=key,
        attention_mask=attention_mask,
        indexer_mask=indexer_mask,
        sparse_loss=True,
        scaling_factor=1.0,
    )

    # 2. Chunked Evaluation
    cfg_chunked = copy.deepcopy(cfg)
    object.__setattr__(cfg_chunked, "mla_qk_head_chunk_size", 2)
    mla.config = cfg_chunked

    loss_chunked = mla.calculate_indexer_loss(
        indexer_score=indexer_score,
        query=query,
        key=key,
        attention_mask=attention_mask,
        indexer_mask=indexer_mask,
        sparse_loss=True,
        scaling_factor=1.0,
    )

    np.testing.assert_allclose(loss_native, loss_chunked, rtol=1e-5, atol=1e-5)

  def test_mla_return_indexer_state_and_index_share_tuple_contract(self):
    """Verifies MLA.__call__ returns a 2-tuple by default and a 3-tuple when return_indexer_state=True."""
    # 1. Standard MLA (use_index_share=False), including @nnx.jit and forward_with_context_expert_parallelism callers.
    std_args = {
        **self.config_arguments,
        "attention": "dot_product",
        "max_target_length": 16,
        "max_prefill_predict_length": 8,
        "base_emb_dim": 64,
        "base_num_query_heads": 4,
        "base_num_kv_heads": 4,
        "head_dim": 32,
        "q_lora_rank": 16,
        "kv_lora_rank": 16,
        "qk_nope_head_dim": 16,
        "qk_rope_head_dim": 16,
        "v_head_dim": 32,
        "use_indexer": True,
        "use_index_share": False,
        "indexer_n_heads": 4,
        "indexer_head_dim": 32,
        "indexer_topk": 4,
    }
    cfg, mla = self.init_mla(std_args, rope_type="default")
    lnx, decoder_segment_ids, decoder_positions = self.get_structured_data(cfg, cfg.dtype)

    with jax.set_mesh(mla.mesh), nn_partitioning.axis_rules(cfg.logical_axis_rules):
      res_default = mla(
          lnx,
          lnx,
          decoder_segment_ids=decoder_segment_ids,
          inputs_positions=decoder_positions,
          deterministic=True,
          model_mode=MODEL_MODE_TRAIN,
      )
      self.assertIsInstance(res_default, tuple)
      self.assertLen(res_default, 2)
      out_2, kv_cache_2 = res_default
      self.assertIsNone(kv_cache_2)
      self.assertEqual(out_2.shape, lnx.shape)

      @nnx.jit
      def _jitted_mla_generic(module, x, seg_ids, pos):
        mla_generic_output, _ = module(
            x,
            x,
            decoder_segment_ids=seg_ids,
            inputs_positions=pos,
            deterministic=True,
            model_mode=MODEL_MODE_TRAIN,
        )
        return mla_generic_output

      out_jit = _jitted_mla_generic(mla, lnx, decoder_segment_ids, decoder_positions)
      np.testing.assert_allclose(np.asarray(out_jit), np.asarray(out_2), rtol=1e-5, atol=1e-5)

      batch_spec = nn_partitioning.logical_to_mesh_axes(
          ("activation_batch", "activation_length", "activation_embed"),
          nn_partitioning.get_axis_rules(),
      )
      pos_spec = nn_partitioning.logical_to_mesh_axes((None, "activation_length"), nn_partitioning.get_axis_rules())
      lnx_sharded = jax.device_put(lnx, NamedSharding(mla.mesh, batch_spec))
      seg_sharded = jax.device_put(decoder_segment_ids, NamedSharding(mla.mesh, pos_spec))
      pos_sharded = jax.device_put(decoder_positions, NamedSharding(mla.mesh, pos_spec))

      @nnx.jit(static_argnames=("model_mode", "deterministic"))
      def _jitted_attention_call(module, q, k, **kwargs):
        return module(q, k, **kwargs)

      executable = _jitted_attention_call.lower(
          mla,
          lnx_sharded,
          lnx_sharded,
          decoder_segment_ids=seg_sharded,
          inputs_positions=pos_sharded,
          deterministic=True,
          model_mode=MODEL_MODE_TRAIN,
      ).compile()

      def _executable_wrapper(q, k, **kwargs):
        kwargs.pop("deterministic", None)
        kwargs.pop("model_mode", None)
        return executable(mla, q, k, **kwargs)

      res_3 = mla(
          lnx,
          lnx,
          decoder_segment_ids=decoder_segment_ids,
          inputs_positions=decoder_positions,
          deterministic=True,
          model_mode=MODEL_MODE_TRAIN,
          return_indexer_state=True,
      )
      self.assertIsInstance(res_3, tuple)
      self.assertLen(res_3, 3)
      out_3, kv_cache_3, idx_state_3 = res_3  # pylint: disable=unbalanced-tuple-unpacking
      self.assertIsNone(kv_cache_3)
      self.assertIsNone(idx_state_3)
      np.testing.assert_allclose(np.asarray(out_3), np.asarray(out_2), rtol=1e-6, atol=1e-6)

    out_cp_helper = attention_test_util.forward_with_context_expert_parallelism(
        cfg,
        mla.mesh,
        _executable_wrapper,
        lnx,
        decoder_segment_ids,
        decoder_positions,
    )
    np.testing.assert_allclose(np.asarray(out_cp_helper), np.asarray(out_2), rtol=1e-5, atol=1e-5)

    # 2. Cross-layer IndexShare MLA (use_index_share=True): default call still returns 2-tuple unless opted in.
    index_share_args = {
        **std_args,
        "decoder_block": "glm5",
        "use_index_share": True,
        "index_share_pattern": "FS",
        "base_num_decoder_layers": 2,
        "scan_layers": False,
        "prune_shared_indexers": True,
        "stack_prefill_result_cache": False,
    }
    cfg_is = pyconfig.initialize([sys.argv[0], get_test_config_path()], **index_share_args, rope_type="yarn")
    mesh_is = Mesh(maxtext_utils.create_device_mesh(cfg_is), cfg_is.mesh_axes)
    lnx_is, seg_is, pos_is = self.get_structured_data(cfg_is, cfg_is.dtype)

    mla_kw = {
        "config": cfg_is,
        "num_query_heads": cfg_is.num_query_heads,
        "num_kv_heads": cfg_is.num_kv_heads,
        "head_dim": cfg_is.head_dim,
        "inputs_q_shape": lnx_is.shape,
        "inputs_kv_shape": lnx_is.shape,
        "max_target_length": cfg_is.max_target_length,
        "max_prefill_predict_length": cfg_is.max_prefill_predict_length,
        "mesh": mesh_is,
        "attention_kernel": "dot_product",
        "dtype": cfg_is.dtype,
        "dropout_rate": cfg_is.dropout_rate,
        "attention_type": cfg_is.attention_type,
        "q_lora_rank": cfg_is.q_lora_rank,
        "kv_lora_rank": cfg_is.kv_lora_rank,
        "qk_nope_head_dim": cfg_is.qk_nope_head_dim,
        "qk_rope_head_dim": cfg_is.qk_rope_head_dim,
        "v_head_dim": cfg_is.v_head_dim,
        "model_mode": MODEL_MODE_TRAIN,
    }
    with jax.set_mesh(mesh_is), nn_partitioning.axis_rules(cfg_is.logical_axis_rules):
      mla_full = MLA(**mla_kw, is_shared_layer=False, served_group_size=2, rngs=nnx.Rngs(params=7))
      mla_shared = MLA(**mla_kw, is_shared_layer=True, served_group_size=1, rngs=nnx.Rngs(params=8))
      self.assertIsNone(mla_shared.indexer)

      res_full_2 = mla_full(
          lnx_is,
          lnx_is,
          decoder_segment_ids=seg_is,
          inputs_positions=pos_is,
          deterministic=True,
          model_mode=MODEL_MODE_TRAIN,
      )
      self.assertLen(res_full_2, 2)
      out_full_2, _ = res_full_2
      out_full_jit = _jitted_mla_generic(mla_full, lnx_is, seg_is, pos_is)
      np.testing.assert_allclose(np.asarray(out_full_jit), np.asarray(out_full_2), rtol=1e-5, atol=1e-5)

      @nnx.jit(static_argnames=("return_indexer_state",))
      def _jitted_with_flag(module, x, seg_ids, pos, *, return_indexer_state: bool = False):
        return module(
            x,
            x,
            decoder_segment_ids=seg_ids,
            inputs_positions=pos,
            deterministic=True,
            model_mode=MODEL_MODE_TRAIN,
            return_indexer_state=return_indexer_state,
        )

      res_full_jit_2 = _jitted_with_flag(mla_full, lnx_is, seg_is, pos_is, return_indexer_state=False)
      self.assertLen(res_full_jit_2, 2)
      res_full_3 = _jitted_with_flag(mla_full, lnx_is, seg_is, pos_is, return_indexer_state=True)
      self.assertLen(res_full_3, 3)
      out_full_3, _, donor_state = res_full_3  # pylint: disable=unbalanced-tuple-unpacking
      self.assertIsInstance(donor_state, IndexerShareState)
      self.assertEqual(
          donor_state.topk_indices.shape,
          (cfg_is.global_batch_size_to_train_on, cfg_is.max_target_length, cfg_is.indexer_topk),
      )
      np.testing.assert_allclose(np.asarray(out_full_3), np.asarray(out_full_2), rtol=1e-5, atol=1e-5)

      res_shared_2 = mla_shared(
          lnx_is,
          lnx_is,
          decoder_segment_ids=seg_is,
          inputs_positions=pos_is,
          deterministic=True,
          model_mode=MODEL_MODE_TRAIN,
          cached_indexer_state=donor_state,
      )
      self.assertLen(res_shared_2, 2)
      out_shared_2, _ = res_shared_2

      res_shared_3 = mla_shared(
          lnx_is,
          lnx_is,
          decoder_segment_ids=seg_is,
          inputs_positions=pos_is,
          deterministic=True,
          model_mode=MODEL_MODE_TRAIN,
          cached_indexer_state=donor_state,
          return_indexer_state=True,
      )
      self.assertLen(res_shared_3, 3)
      out_shared_3, _, shared_state = res_shared_3  # pylint: disable=unbalanced-tuple-unpacking
      self.assertIsInstance(shared_state, IndexerShareState)
      np.testing.assert_array_equal(np.asarray(shared_state.topk_indices), np.asarray(donor_state.topk_indices))
      np.testing.assert_allclose(np.asarray(out_shared_3), np.asarray(out_shared_2), rtol=1e-6, atol=1e-6)


class Qwen3NextGatedDeltaNetTest(unittest.TestCase):
  """Test for the Gated Delta Net in Qwen3-Next"""

  def setUp(self):
    super().setUp()
    self.config_arguments = {
        "per_device_batch_size": 1.0,
        "run_name": "test",
        "enable_checkpointing": False,
        "max_prefill_predict_length": 16,
        "max_target_length": 32,
        "base_emb_dim": 128,  # changed to base_emb_dim so it properly overrides the default 2048
        "gdn_num_value_heads": 4,
        "gdn_num_key_heads": 4,
        "gdn_key_head_dim": 32,
        "gdn_value_head_dim": 32,
        "gdn_conv_kernel_dim": 4,
        "gdn_chunk_size": 16,
        "dtype": "bfloat16",
    }
    self.cfg = pyconfig.initialize(
        [sys.argv[0], get_test_config_path()],
        **self.config_arguments,
    )
    devices_array = maxtext_utils.create_device_mesh(self.cfg)
    self.mesh = Mesh(devices_array, self.cfg.mesh_axes)
    self.rng = jax.random.PRNGKey(0)
    self.nnx_rng = nnx.Rngs(params=0, dropout=jax.random.PRNGKey(42))

  def get_structured_data(self, dtype):
    """get structured data for GDN (only requires hidden states)"""
    lnx = jax.random.normal(
        self.rng,
        shape=(self.cfg.global_batch_size_to_train_on, self.cfg.max_target_length, self.cfg.emb_dim),
        dtype=dtype,
    )
    return lnx

  @pytest.mark.cpu_only
  def test_train_path_checks_all_batch_sharding_specs(self):
    """The non-paged GDN path makes every batch-sharded spec shape-compatible."""
    lnx = self.get_structured_data(self.cfg.dtype)
    gdn = Qwen3NextGatedDeltaNet(
        config=self.cfg,
        inputs_shape=lnx.shape,
        mesh=self.mesh,
        dtype=self.cfg.dtype,
        model_mode=MODEL_MODE_TRAIN,
        rngs=self.nnx_rng,
    )

    with mock.patch(
        "maxtext.models.qwen3.remove_incompatible_mesh_axes_from_partition_spec",
        wraps=sharding.remove_incompatible_mesh_axes_from_partition_spec,
    ) as make_compatible:
      output, _ = gdn(lnx, model_mode=MODEL_MODE_TRAIN)

    self.assertEqual(output.shape, lnx.shape)
    self.assertEqual(make_compatible.call_count, 4)
    self.assertEqual([len(call.args[1]) for call in make_compatible.call_args_list], [4, 4, 3, 4])
    self.assertTrue(all(call.kwargs["dims"] == (0,) for call in make_compatible.call_args_list))
    self.assertTrue(all(call.kwargs["allow_remove_axes"] for call in make_compatible.call_args_list))

  @pytest.mark.cpu_only
  @pytest.mark.post_training
  def test_paged_state_truncates_metadata_to_active_requests(self):
    """The paged-state bridge trims maximum-size metadata buffers."""
    gdn_attention = pytest.importorskip("tpu_inference.layers.common.gdn_attention")

    cfg = pyconfig.initialize(
        [sys.argv[0], get_test_config_path("inference/vllm.yml")],
        run_name="paged_gdn_metadata_test",
        enable_checkpointing=False,
        log_config=False,
        base_emb_dim=16,
        gdn_num_value_heads=2,
        gdn_num_key_heads=2,
        gdn_key_head_dim=4,
        gdn_value_head_dim=4,
        gdn_conv_kernel_dim=4,
        gdn_chunk_size=4,
        dtype="float32",
        weight_dtype="float32",
        max_prefill_predict_length=2,
        max_target_length=4,
        per_device_batch_size=1.0,
    )
    devices_array = maxtext_utils.create_device_mesh(cfg)
    mesh = Mesh(devices_array, cfg.mesh_axes)
    hidden_states = jnp.ones((1, 1, cfg.emb_dim), dtype=cfg.dtype)
    gdn = Qwen3NextGatedDeltaNet(
        config=cfg,
        inputs_shape=hidden_states.shape,
        mesh=mesh,
        dtype=cfg.dtype,
        model_mode=MODEL_MODE_AUTOREGRESSIVE,
        rngs=nnx.Rngs(params=0, dropout=1),
    )

    num_blocks = 2
    key_dim = cfg.gdn_num_key_heads * cfg.gdn_key_head_dim
    value_dim = cfg.gdn_num_value_heads * cfg.gdn_value_head_dim
    conv_dim = 2 * key_dim + value_dim
    conv_state = jnp.zeros((num_blocks, cfg.gdn_conv_kernel_dim - 1, conv_dim), dtype=cfg.dtype)
    recurrent_state = jnp.zeros(
        (num_blocks, cfg.gdn_num_value_heads, cfg.gdn_key_head_dim, cfg.gdn_value_head_dim),
        dtype=cfg.dtype,
    )
    attention_metadata = types.SimpleNamespace(
        padded_num_reqs=1,
        mamba=types.SimpleNamespace(
            state_indices=jnp.array([1, 101, 102], dtype=jnp.int32),
            read_offsets=None,
        ),
        query_start_loc=jnp.array([0, 1, 101, 201], dtype=jnp.int32),
        request_distribution=jnp.array([0, 0, 1], dtype=jnp.int32),
        seq_lens=jnp.array([1, 101, 102], dtype=jnp.int32),
    )

    with mock.patch.object(gdn_attention, "run_jax_gdn_attention", autospec=True) as mock_run_gdn:
      mock_run_gdn.return_value = (
          (conv_state, recurrent_state),
          jnp.zeros((hidden_states.shape[1], value_dim), dtype=cfg.dtype),
      )
      output, new_cache = gdn(
          hidden_states,
          model_mode=MODEL_MODE_AUTOREGRESSIVE,
          kv_cache=(conv_state, recurrent_state),
          attention_metadata=attention_metadata,
      )

    mock_run_gdn.assert_called_once()
    self.assertEqual(len(mock_run_gdn.call_args.args), 18)
    self.assertEqual(set(mock_run_gdn.call_args.kwargs), {"mesh", "read_state_indices"})
    self.assertIs(mock_run_gdn.call_args.kwargs["mesh"], mesh)
    np.testing.assert_array_equal(mock_run_gdn.call_args.args[9], jnp.array([1], dtype=jnp.int32))
    # Resident per-request slots read and write the same slot.
    np.testing.assert_array_equal(mock_run_gdn.call_args.kwargs["read_state_indices"], jnp.array([1], dtype=jnp.int32))
    np.testing.assert_array_equal(mock_run_gdn.call_args.args[10], jnp.array([0, 1], dtype=jnp.int32))
    np.testing.assert_array_equal(mock_run_gdn.call_args.args[12], jnp.array([1], dtype=jnp.int32))
    self.assertEqual(output.shape, hidden_states.shape)
    self.assertEqual(new_cache[0].shape, conv_state.shape)
    self.assertEqual(new_cache[1].shape, recurrent_state.shape)

  def test_autoregression(self):
    cfg = self.cfg
    prefill_length = cfg.max_prefill_predict_length
    decode_total_length = cfg.max_target_length

    # 1. Init Data
    lnx = self.get_structured_data(cfg.dtype)

    # 2. Init GDN Layer
    gdn = Qwen3NextGatedDeltaNet(
        config=cfg,
        inputs_shape=lnx.shape,
        mesh=self.mesh,
        dtype=cfg.dtype,
        model_mode=MODEL_MODE_PREFILL,
        rngs=self.nnx_rng,
    )

    @nnx.jit(static_argnames=("model_mode",))
    def run_gdn(mod, x, model_mode):
      return mod(x, model_mode=model_mode)[0]

    # 3. Full / Train mode
    gdn_full = run_gdn(gdn, lnx, MODEL_MODE_TRAIN)

    # 4. Prefill mode
    lnx_prefill = lnx[:, 0:prefill_length, :]

    gdn_prefill = run_gdn(gdn, lnx_prefill, MODEL_MODE_PREFILL)

    self.assertTrue(
        jax.numpy.allclose(gdn_prefill, gdn_full[:, :prefill_length, :], rtol=1e-02, atol=1e-02, equal_nan=False)
    )

    # 5. Autoregressive mode
    for idx in range(prefill_length, min(prefill_length + 4, decode_total_length)):
      lnx_idx = lnx[:, idx : idx + 1, :]

      gdn_idx = run_gdn(gdn, lnx_idx, MODEL_MODE_AUTOREGRESSIVE)

      gdn_full_this_idx = gdn_full[:, idx : idx + 1, :]
      self.assertEqual(gdn_full_this_idx.shape, gdn_idx.shape)

      self.assertTrue(jax.numpy.allclose(gdn_full_this_idx, gdn_idx, rtol=1e-02, atol=1e-02, equal_nan=False))


class DeepSeekV4AttentionMaskingTest(unittest.TestCase):
  """Tests to validate AttentionOp masking logic for DeepSeek-V4 attention patterns."""

  def setUp(self):
    self.config = pyconfig.initialize(
        [sys.argv[0], get_test_config_path()],
        per_device_batch_size=1.0,
        run_name="test",
        enable_checkpointing=False,
    )

  def test_generate_attention_mask_local_sliding(self):
    """Verifies AttentionType.LOCAL_SLIDING enforces both causal and sliding window constraints."""

    # Test with multiple heads and different sequence lengths
    for s_len in [1, 8, 128]:
      op = AttentionOp(
          config=self.config,
          num_query_heads=4,
          num_kv_heads=1,
          max_target_length=256,
          mesh=None,
          attention_kernel="dot_product",
          attention_type=AttentionType.LOCAL_SLIDING,
          sliding_window_size=3,
      )

      batch_size = 1
      q_dummy = jnp.zeros((batch_size, s_len, 1, 128))
      k_dummy = jnp.zeros((batch_size, s_len, 1, 128))

      mask = op.generate_attention_mask(
          query=q_dummy,
          key=k_dummy,
          decoder_segment_ids=None,
          model_mode="train",
      )

      self.assertEqual(mask.shape, (1, 1, 1, s_len, s_len))
      mask_np = np.array(mask)[0, 0, 0]

      # Expected float mask for window_size=3
      # Row 0: [0.0, INF, INF, INF, INF, ...]
      # Row 1: [0.0, 0.0, INF, INF, INF, ...]
      # Row 2: [0.0, 0.0, 0.0, INF, INF, ...]
      # Row 3: [INF, 0.0, 0.0, 0.0, INF, ...]
      if s_len > 1:
        self.assertEqual(mask_np[0, 1], DEFAULT_MASK_VALUE)  # strict causal
      self.assertEqual(mask_np[0, 0], 0.0)

      if s_len >= 4:
        self.assertEqual(mask_np[3, 0], DEFAULT_MASK_VALUE)  # sliding window size=3
        self.assertEqual(mask_np[3, 1], 0.0)

  def test_generate_attention_mask_compressed(self):
    """Verifies AttentionType.COMPRESSED stitches sliding window and float compressed_mask."""

    batch_size = 1
    s_len = 8
    c_len = 2
    kv_len = s_len + c_len

    op = AttentionOp(
        config=self.config,
        num_query_heads=4,
        num_kv_heads=1,
        max_target_length=128,
        mesh=None,
        attention_kernel="dot_product",
        attention_type=AttentionType.COMPRESSED,
        sliding_window_size=3,
    )

    q_dummy = jnp.zeros((batch_size, s_len, 1, 128))
    k_dummy = jnp.zeros((batch_size, kv_len, 1, 128))

    # Simulate a compressed float mask [batch, 1, s_len, c_len]
    # In practice, this exactly mirrors what both HCA and CSA output:
    # - HCA emits a simple mask blocking future blocks (batch, 1, seq_len, c_len)
    # - CSA emits a sparse mask where only top-K blocks are 0.0, rest are -inf.
    # We simulate this by making Block 0 invalid (-inf), and Block 1 valid (0.0).
    compressed_mask = np.zeros((batch_size, 1, s_len, c_len), dtype=np.float32)
    compressed_mask[:, :, :, 0] = DEFAULT_MASK_VALUE
    compressed_mask = jnp.array(compressed_mask)

    mask = op.generate_attention_mask(
        query=q_dummy,
        key=k_dummy,
        decoder_segment_ids=None,
        model_mode="train",
        compressed_mask=compressed_mask,
    )

    # Returned float mask should dynamically inherit the dimensionality of compressed_mask
    # Because compressed_mask was 4D, the final mask should also be 4D: [batch, 1, s_len, kv_len]
    self.assertEqual(mask.shape, (batch_size, 1, s_len, kv_len))
    mask_np = np.array(mask)[0, 0]

    # Uncompressed block (first s_len cols) follows sliding window float mask
    self.assertEqual(mask_np[0, 1], DEFAULT_MASK_VALUE)
    self.assertEqual(mask_np[0, 0], 0.0)
    self.assertEqual(mask_np[3, 0], DEFAULT_MASK_VALUE)
    self.assertEqual(mask_np[3, 1], 0.0)

    # Compressed block (last c_len cols) follows compressed_mask strictly
    np.testing.assert_allclose(mask_np[:, s_len], DEFAULT_MASK_VALUE)
    np.testing.assert_allclose(mask_np[:, s_len + 1], 0.0)

  def test_generate_attention_mask_packed_sequences(self):
    """Verifies that AttentionType.COMPRESSED properly handles packed document sequences.

    In packed sequence training (e.g. C4), multiple documents are concatenated in a single sequence buffer.
    segment_positions resets to 0 at the start of each packed document.
    Tokens in subsequent documents must be able to attend to preceding tokens in the same document within the sliding window,
    and cross-document attention must be masked out.
    """
    batch_size = 1
    # Document 1: 4 tokens (buffer indices 0..3), Document 2: 4 tokens (buffer indices 4..7)
    s_len = 8
    c_len = 2
    kv_len = s_len + c_len
    sliding_window_size = 3

    op = AttentionOp(
        config=self.config,
        num_query_heads=4,
        num_kv_heads=1,
        max_target_length=128,
        mesh=None,
        attention_kernel="dot_product",
        attention_type=AttentionType.COMPRESSED,
        sliding_window_size=sliding_window_size,
    )

    q_dummy = jnp.zeros((batch_size, s_len, 1, 128))
    k_dummy = jnp.zeros((batch_size, kv_len, 1, 128))

    # Document 1 has segment_id=1, Document 2 has segment_id=2
    decoder_segment_ids = jnp.array([[1, 1, 1, 1, 2, 2, 2, 2]], dtype=jnp.int32)
    # Positions reset to 0 for Document 2
    segment_positions = jnp.array([[0, 1, 2, 3, 0, 1, 2, 3]], dtype=jnp.int32)

    compressed_mask = jnp.zeros((batch_size, 1, s_len, c_len), dtype=jnp.float32)

    mask = op.generate_attention_mask(
        query=q_dummy,
        key=k_dummy,
        decoder_segment_ids=decoder_segment_ids,
        model_mode="train",
        compressed_mask=compressed_mask,
        segment_positions=segment_positions,
    )

    self.assertEqual(mask.shape, (batch_size, 1, 1, s_len, kv_len))
    mask_np = np.array(mask)[0, 0, 0]

    # --- Document 1 Verification (Tokens 0..3) ---
    # Token 0 attends to Token 0 (self), blocked from future tokens (1..7)
    self.assertEqual(mask_np[0, 0], 0.0)
    self.assertEqual(mask_np[0, 1], DEFAULT_MASK_VALUE)

    # Token 3 attends to Tokens 1..3 within window of size 3, blocked from Token 0 (out of window)
    self.assertEqual(mask_np[3, 0], DEFAULT_MASK_VALUE)  # out of window (3 - 0 >= 3)
    self.assertEqual(mask_np[3, 1], 0.0)
    self.assertEqual(mask_np[3, 2], 0.0)
    self.assertEqual(mask_np[3, 3], 0.0)
    self.assertEqual(mask_np[3, 4], DEFAULT_MASK_VALUE)  # future

    # --- Document 2 Verification (Tokens 4..7) ---
    # Token 4 (1st token of Doc 2) must NOT attend to Doc 1 tokens (0..3)
    for j in range(4):
      self.assertEqual(mask_np[4, j], DEFAULT_MASK_VALUE, msg=f"Token 4 should not attend to Doc 1 token {j}")
    # Token 4 attends to itself
    self.assertEqual(mask_np[4, 4], 0.0)
    self.assertEqual(mask_np[4, 5], DEFAULT_MASK_VALUE)  # future

    # Token 5 attends to Token 4 and Token 5 (self)
    self.assertEqual(mask_np[5, 3], DEFAULT_MASK_VALUE)  # Doc 1 token
    self.assertEqual(mask_np[5, 4], 0.0)
    self.assertEqual(mask_np[5, 5], 0.0)
    self.assertEqual(mask_np[5, 6], DEFAULT_MASK_VALUE)  # future

    # Token 7 attends to Tokens 5, 6, 7 (within window 3 in Doc 2), blocked from Token 4 (out of window) and Doc 1
    self.assertEqual(mask_np[7, 3], DEFAULT_MASK_VALUE)  # Doc 1 token
    self.assertEqual(mask_np[7, 4], DEFAULT_MASK_VALUE)  # out of window (7 - 4 >= 3)
    self.assertEqual(mask_np[7, 5], 0.0)
    self.assertEqual(mask_np[7, 6], 0.0)
    self.assertEqual(mask_np[7, 7], 0.0)

  def test_generate_attention_mask_compressed_all_modes(self):
    """Verifies AttentionType.COMPRESSED across train, prefill, and autoregressive modes."""
    batch_size = 2
    s_len = 8
    c_len = 2
    kv_len = s_len + c_len

    op = AttentionOp(
        config=self.config,
        num_query_heads=4,
        num_kv_heads=1,
        max_target_length=128,
        mesh=None,
        attention_kernel="dot_product",
        attention_type=AttentionType.COMPRESSED,
        sliding_window_size=3,
    )

    # 1. Training mode (batch_size=2, 4D compressed_mask)
    q_train = jnp.zeros((batch_size, s_len, 1, 128))
    k_train = jnp.zeros((batch_size, kv_len, 1, 128))
    c_mask_4d = jnp.zeros((batch_size, 1, s_len, c_len), dtype=jnp.float32)
    mask_train = op.generate_attention_mask(
        query=q_train,
        key=k_train,
        decoder_segment_ids=None,
        model_mode="train",
        compressed_mask=c_mask_4d,
    )
    self.assertEqual(mask_train.shape, (batch_size, 1, s_len, kv_len))
    mask_train_np = np.array(mask_train)[0, 0]
    self.assertEqual(mask_train_np[0, 0], 0.0)
    self.assertEqual(mask_train_np[0, 1], DEFAULT_MASK_VALUE)
    self.assertEqual(mask_train_np[3, 0], DEFAULT_MASK_VALUE)
    self.assertEqual(mask_train_np[3, 1], 0.0)
    np.testing.assert_allclose(mask_train_np[:, s_len:], 0.0)

    # 2. Prefill mode (batch_size=2, 5D compressed_mask with segment_positions)
    c_mask_5d = jnp.zeros((batch_size, 1, 1, s_len, c_len), dtype=jnp.float32)
    seg_pos = jnp.arange(s_len)[None, :].repeat(batch_size, axis=0)
    mask_prefill = op.generate_attention_mask(
        query=q_train,
        key=k_train,
        decoder_segment_ids=None,
        model_mode="prefill",
        compressed_mask=c_mask_5d,
        segment_positions=seg_pos,
    )
    self.assertEqual(mask_prefill.shape, (batch_size, 1, 1, s_len, kv_len))
    mask_prefill_np = np.array(mask_prefill)[0, 0, 0]
    self.assertEqual(mask_prefill_np[0, 0], 0.0)
    self.assertEqual(mask_prefill_np[0, 1], DEFAULT_MASK_VALUE)
    self.assertEqual(mask_prefill_np[3, 0], DEFAULT_MASK_VALUE)
    self.assertEqual(mask_prefill_np[3, 1], 0.0)
    np.testing.assert_allclose(mask_prefill_np[:, s_len:], 0.0)

    # 3. Autoregressive mode (q_seq_len=1, batch_size=2, decoder_segment_ids)
    q_ar = jnp.zeros((batch_size, 1, 1, 128))
    k_ar = jnp.zeros((batch_size, kv_len, 1, 128))
    c_mask_ar = jnp.zeros((batch_size, 1, 1, c_len), dtype=jnp.float32)
    seg_ids = jnp.ones((batch_size, kv_len), dtype=jnp.int32)
    mask_ar = op.generate_attention_mask(
        query=q_ar,
        key=k_ar,
        decoder_segment_ids=seg_ids,
        model_mode="autoregressive",
        compressed_mask=c_mask_ar,
    )
    self.assertEqual(mask_ar.shape, (batch_size, 1, 1, 1, kv_len))
    mask_ar_np = np.array(mask_ar)[0, 0, 0, 0]
    np.testing.assert_allclose(mask_ar_np[s_len:], 0.0)

    # 4. Compressed mask is None (fallback to uncompressed mask shape)
    mask_none = op.generate_attention_mask(
        query=q_train,
        key=k_train,
        decoder_segment_ids=None,
        model_mode="train",
        compressed_mask=None,
    )
    self.assertEqual(mask_none.ndim, 4)
    self.assertEqual(mask_none.shape[-1], kv_len)
    mask_none_np = np.array(mask_none)[0, 0]
    self.assertEqual(mask_none_np[0, 0], 0.0)
    self.assertEqual(mask_none_np[0, 1], DEFAULT_MASK_VALUE)

  def test_generate_attention_mask_compressed_chunked_prefill(self):
    """Verifies AttentionType.COMPRESSED with chunked prefill where q_seq_len < s_len and segment_positions is provided."""
    batch_size = 1
    q_len = 4
    s_len = 8
    c_len = 2
    kv_len = s_len + c_len
    sliding_window_size = 3

    op = AttentionOp(
        config=self.config,
        num_query_heads=4,
        num_kv_heads=1,
        max_target_length=128,
        mesh=None,
        attention_kernel="dot_product",
        attention_type=AttentionType.COMPRESSED,
        sliding_window_size=sliding_window_size,
    )

    q_dummy = jnp.zeros((batch_size, q_len, 1, 128))
    k_dummy = jnp.zeros((batch_size, kv_len, 1, 128))
    # previous_chunk has 4 tokens processed previously -> next_pos = 4
    previous_chunk = jnp.zeros((batch_size, 4, 1, 128))
    # segment_positions only covers the current query chunk tokens [4, 5, 6, 7]
    segment_positions = jnp.arange(4, 8, dtype=jnp.int32)[None, :]
    compressed_mask = jnp.zeros((batch_size, 1, 1, q_len, c_len), dtype=jnp.float32)

    mask = op.generate_attention_mask(
        query=q_dummy,
        key=k_dummy,
        decoder_segment_ids=None,
        model_mode="prefill",
        previous_chunk=previous_chunk,
        compressed_mask=compressed_mask,
        segment_positions=segment_positions,
    )

    self.assertEqual(mask.shape, (batch_size, 1, 1, q_len, kv_len))
    mask_np = np.array(mask)[0, 0, 0]

    # Row 0 (query token at global pos 4):
    # Within sliding window of size 3: keys at positions 2, 3, 4 are valid (dist: 2, 1, 0).
    # Keys 0, 1 are out-of-window (dist: 4, 3 >= 3). Keys 5, 6, 7 are future (dist < 0).
    self.assertEqual(mask_np[0, 0], DEFAULT_MASK_VALUE)
    self.assertEqual(mask_np[0, 1], DEFAULT_MASK_VALUE)
    self.assertEqual(mask_np[0, 2], 0.0)
    self.assertEqual(mask_np[0, 3], 0.0)
    self.assertEqual(mask_np[0, 4], 0.0)
    self.assertEqual(mask_np[0, 5], DEFAULT_MASK_VALUE)
    self.assertEqual(mask_np[0, 6], DEFAULT_MASK_VALUE)
    self.assertEqual(mask_np[0, 7], DEFAULT_MASK_VALUE)

    # Row 3 (query token at global pos 7):
    # Within sliding window 3: keys 5, 6, 7 are valid (dist: 2, 1, 0). Keys 0..4 are out of window.
    self.assertEqual(mask_np[3, 4], DEFAULT_MASK_VALUE)
    self.assertEqual(mask_np[3, 5], 0.0)
    self.assertEqual(mask_np[3, 6], 0.0)
    self.assertEqual(mask_np[3, 7], 0.0)

    # Compressed KV blocks (indices s_len..kv_len-1) match compressed_mask (all 0.0)
    np.testing.assert_allclose(mask_np[:, s_len:], 0.0)

  def test_generate_attention_mask_compressed_ar_without_segment_ids(self):
    """Verifies AttentionType.COMPRESSED autoregressive decode when decoder_segment_ids is None."""
    batch_size = 1
    q_len = 1
    s_len = 8
    c_len = 2
    kv_len = s_len + c_len
    sliding_window_size = 3

    op = AttentionOp(
        config=self.config,
        num_query_heads=4,
        num_kv_heads=1,
        max_target_length=128,
        mesh=None,
        attention_kernel="dot_product",
        attention_type=AttentionType.COMPRESSED,
        sliding_window_size=sliding_window_size,
    )

    q_dummy = jnp.zeros((batch_size, q_len, 1, 128))
    k_dummy = jnp.zeros((batch_size, kv_len, 1, 128))
    # Query is at position s_len - 1 = 7 in the uncompressed cache
    segment_positions = jnp.array([[s_len - 1]], dtype=jnp.int32)
    compressed_mask = jnp.zeros((batch_size, 1, 1, q_len, c_len), dtype=jnp.float32)

    mask = op.generate_attention_mask(
        query=q_dummy,
        key=k_dummy,
        decoder_segment_ids=None,
        model_mode="autoregressive",
        compressed_mask=compressed_mask,
        segment_positions=segment_positions,
    )

    self.assertEqual(mask.shape, (batch_size, 1, 1, q_len, kv_len))
    mask_np = np.array(mask)[0, 0, 0, 0]

    # Query token at position 7:
    # Within sliding window 3: keys 5, 6, 7 are valid (dist: 2, 1, 0).
    # Keys 0..4 are out-of-window (dist >= 3).
    self.assertEqual(mask_np[0], DEFAULT_MASK_VALUE)
    self.assertEqual(mask_np[4], DEFAULT_MASK_VALUE)
    self.assertEqual(mask_np[5], 0.0)
    self.assertEqual(mask_np[6], 0.0)
    self.assertEqual(mask_np[7], 0.0)

    # Compressed KV blocks are valid
    np.testing.assert_allclose(mask_np[s_len:], 0.0)

  def test_generate_attention_mask_compressed_load_balanced_context_parallel(self):
    """Verifies that AttentionType.COMPRESSED correctly uses segment_positions under load-balanced CP."""
    config = types.SimpleNamespace(
        context_parallel_load_balance=True,
        context_sharding="context",
        ulysses_context_sharding="context_usp_ulysses",
        using_pipeline_parallelism=False,
        logical_axis_rules=[["segment_ids_batch", ["context"]]],
        shard_mode="auto",
        debug_sharding=False,
        eval_interval=-1,
    )
    devices = jax.devices()
    if len(devices) < 4:
      self.skipTest("Need at least 4 devices to test load balanced CP")
    mesh = Mesh(devices[:4], ["context"])
    seq_len = 16
    c_len = 2
    kv_len = seq_len + c_len
    sliding_window_size = 4
    positions = jnp.asarray(attention_op.LoadBalancedCausalMask(shape=(seq_len, seq_len), cp_size=4).q_sequence[None, :])
    query = jnp.zeros((1, seq_len, 1, 128))
    key = jnp.zeros((1, kv_len, 1, 128))
    decoder_segment_ids = jnp.ones((1, seq_len), dtype=jnp.int32)
    compressed_mask = jnp.zeros((1, 1, seq_len, c_len), dtype=jnp.float32)

    # Only `activation_q_length` -> context is made ambient: it shards the query length, which is
    # what the cp gate reads. The config's `segment_ids_batch` -> context rule is left out because
    # it cannot partition this test's batch of 1 across the 4-way context mesh.
    with nn_partitioning.axis_rules([["activation_q_length", ["context"]]]):
      op = AttentionOp(
          config=config,
          num_query_heads=1,
          num_kv_heads=1,
          max_target_length=kv_len,
          mesh=mesh,
          attention_kernel="dot_product",
          attention_type=AttentionType.COMPRESSED,
          sliding_window_size=sliding_window_size,
      )

      mask = op.generate_attention_mask(
          query,
          key,
          decoder_segment_ids,
          MODEL_MODE_TRAIN,
          compressed_mask=compressed_mask,
          segment_positions=positions,
      )

    expected_uncompressed_mask = np.zeros((seq_len, seq_len), dtype=np.bool_)
    for r, q_pos in enumerate(np.asarray(positions[0])):
      for c, kv_pos in enumerate(np.asarray(positions[0])):
        if q_pos - sliding_window_size < kv_pos <= q_pos:
          expected_uncompressed_mask[r, c] = True

    mask_np = np.asarray(mask)[0, 0, 0] if mask.ndim == 5 else np.asarray(mask)[0, 0]
    np.testing.assert_array_equal(mask_np[:, :seq_len] == 0.0, expected_uncompressed_mask)
    np.testing.assert_array_equal(mask_np[:, seq_len:], 0.0)


class CompressedAttentionTest(parameterized.TestCase):
  """Parity and compilation tests for CompressedAttention (DeepSeek-V4)."""

  @classmethod
  def tearDownClass(cls):
    if hasattr(cls, "_run_compressed_cache"):
      delattr(cls, "_run_compressed_cache")
    super().tearDownClass()

  def setUp(self):
    """Setup test dependencies and configuration."""
    super().setUp()
    if not is_decoupled() and hasattr(jax.config, "jax_remove_size_one_mesh_axis_from_type"):
      previous_flag = jax.config.jax_remove_size_one_mesh_axis_from_type
      jax.config.update("jax_remove_size_one_mesh_axis_from_type", True)
      self.addCleanup(jax.config.update, "jax_remove_size_one_mesh_axis_from_type", previous_flag)

  @parameterized.named_parameters(
      {"testcase_name": "csa_ratio4_dot_product", "compress_ratio": 4, "attention_kernel": "dot_product"},
      {"testcase_name": "hca_ratio128_dot_product", "compress_ratio": 128, "attention_kernel": "dot_product"},
  )
  def test_compressed_attention_run(self, compress_ratio, attention_kernel):
    self._run_compressed_attention(compress_ratio, attention_kernel)

  @parameterized.named_parameters(
      {"testcase_name": "csa_ratio4", "compress_ratio": 4},
      {"testcase_name": "hca_ratio128", "compress_ratio": 128},
  )
  @pytest.mark.tpu_only
  def test_compressed_attention_flash_vs_dot_product(self, compress_ratio):
    """Direct forward-value numerical equivalence between dot_product and flash attention."""
    out_dot = self._run_compressed_attention(compress_ratio, "dot_product")
    out_flash = self._run_compressed_attention(compress_ratio, "flash")
    np.testing.assert_allclose(np.array(out_flash), np.array(out_dot), rtol=1e-2, atol=1e-2)

  # TODO(b/562604480): Re-enable on TPU7x once the splash backward pass matches dot_product.
  # On TPU7x the flash gradient diverges from dot_product on the highest-magnitude entries
  # (~1131 elements, up to 2.2e-6 absolute / 3.4x relative), which is where the dK/dV
  # accumulation spans the most query blocks. Measured on v6e-8 for the same config, those
  # same entries agree to 6e-3 relative (max abs diff 7.9e-9), so this is a TPU7x kernel
  # precision gap rather than a masking/logic difference. No honest tolerance can absorb it:
  # the divergence is ~100% of the largest gradient entries (max |grad| is only 2.2e-6).
  @pytest.mark.skip_on_tpu7x
  @pytest.mark.tpu_only
  def test_hca_flash_vs_dot_product_unaligned_grads(self):
    """Verifies gradient numerical equivalence between dot_product and flash attention on unaligned sequences (S=489)."""
    # --- Case 1: Unpacked single sequence S=489 ---
    seq_len = 489
    compress_ratio = 128
    cfg = self._get_test_config(max_target_length=seq_len)

    attn_dot = self._create_compressed_attention_layer(cfg, compress_ratio=compress_ratio, attention_kernel="dot_product")
    attn_flash = self._create_compressed_attention_layer(cfg, compress_ratio=compress_ratio, attention_kernel="flash")
    gdef_dot, state_dot = nnx.split(attn_dot)
    gdef_flash, state_flash = nnx.split(attn_flash)

    @jax.jit
    def dot_out_and_grad(state_in, inp, seg_ids, pos_ids):
      def loss_fn(x_in):
        m = nnx.merge(gdef_dot, state_in)
        out, _ = m(
            x_in,
            x_in,
            decoder_segment_ids=seg_ids,
            inputs_positions=pos_ids,
            deterministic=True,
            model_mode=MODEL_MODE_TRAIN,
        )
        return jnp.mean(out**2), out

      (_, out), grad = jax.value_and_grad(loss_fn, has_aux=True)(inp)
      return out, grad

    @jax.jit
    def flash_out_and_grad(state_in, inp, seg_ids, pos_ids):
      def loss_fn(x_in):
        m = nnx.merge(gdef_flash, state_in)
        out, _ = m(
            x_in,
            x_in,
            decoder_segment_ids=seg_ids,
            inputs_positions=pos_ids,
            deterministic=True,
            model_mode=MODEL_MODE_TRAIN,
        )
        return jnp.mean(out**2), out

      (_, out), grad = jax.value_and_grad(loss_fn, has_aux=True)(inp)
      return out, grad

    batch_size = cfg.global_batch_size_to_train_on
    x = jax.random.normal(jax.random.PRNGKey(0), (batch_size, seq_len, cfg.base_emb_dim))
    pos = jnp.arange(seq_len, dtype=jnp.int32)[None, :].repeat(batch_size, axis=0)
    seg = jnp.ones((batch_size, seq_len), dtype=jnp.int32)

    out_dot, grad_dot = dot_out_and_grad(state_dot, x, seg, pos)
    out_flash, grad_flash = flash_out_and_grad(state_flash, x, seg, pos)
    np.testing.assert_allclose(np.array(out_flash), np.array(out_dot), rtol=1e-2, atol=1e-2)

    self.assertTrue(np.all(np.isfinite(np.array(grad_dot))), "Dot grad contains NaN/Inf for unpacked S=489")
    self.assertTrue(np.all(np.isfinite(np.array(grad_flash))), "Flash grad contains NaN/Inf for unpacked S=489")
    np.testing.assert_allclose(np.array(grad_flash), np.array(grad_dot), rtol=1e-2, atol=1e-6)

    # --- Case 2: Packed unaligned sequence L1=200, L2=289 (Total=489) ---
    l1, l2 = 200, 289
    total_len = l1 + l2
    x_packed = jax.random.normal(jax.random.PRNGKey(42), (batch_size, total_len, cfg.base_emb_dim))
    pos_packed = jnp.broadcast_to(
        jnp.concatenate([jnp.arange(l1, dtype=jnp.int32), jnp.arange(l2, dtype=jnp.int32)], axis=0)[None, :],
        (batch_size, total_len),
    )
    seg_packed = jnp.broadcast_to(
        jnp.concatenate([jnp.ones(l1, dtype=jnp.int32), jnp.full(l2, 2, dtype=jnp.int32)], axis=0)[None, :],
        (batch_size, total_len),
    )

    out_dot_p, grad_dot_packed = dot_out_and_grad(state_dot, x_packed, seg_packed, pos_packed)
    out_flash_p, grad_flash_packed = flash_out_and_grad(state_flash, x_packed, seg_packed, pos_packed)
    np.testing.assert_allclose(np.array(out_flash_p), np.array(out_dot_p), rtol=1e-2, atol=1e-2)

    self.assertTrue(
        np.all(np.isfinite(np.array(grad_dot_packed))), "Dot grad contains NaN/Inf for packed unaligned S=489"
    )
    self.assertTrue(
        np.all(np.isfinite(np.array(grad_flash_packed))), "Flash grad contains NaN/Inf for packed unaligned S=489"
    )
    np.testing.assert_allclose(np.array(grad_flash_packed), np.array(grad_dot_packed), rtol=1e-2, atol=1e-6)

  @pytest.mark.tpu_only
  def test_hca_flash_vs_dot_product_packed_crossing_window(self):
    """Verifies numerical equivalence between dot_product and flash attention on packed sequences crossing compression

    windows.
    """
    l1, l2 = 200, 312
    total_len = l1 + l2
    compress_ratio = 128
    cfg_dot = self._get_test_config(
        max_target_length=total_len,
    )
    attn_dot = self._create_compressed_attention_layer(
        cfg_dot, compress_ratio=compress_ratio, attention_kernel="dot_product"
    )

    cfg_flash = self._get_test_config(
        max_target_length=total_len,
    )
    attn_flash = self._create_compressed_attention_layer(
        cfg_flash, compress_ratio=compress_ratio, attention_kernel="flash"
    )

    batch_size = cfg_dot.global_batch_size_to_train_on

    # Generate random inputs and packed metadata
    x = jax.random.normal(jax.random.PRNGKey(42), (batch_size, total_len, cfg_dot.base_emb_dim))
    pos = jnp.broadcast_to(
        jnp.concatenate([jnp.arange(l1, dtype=jnp.int32), jnp.arange(l2, dtype=jnp.int32)], axis=0)[None, :],
        (batch_size, total_len),
    )
    seg = jnp.broadcast_to(
        jnp.concatenate([jnp.ones(l1, dtype=jnp.int32), jnp.full(l2, 2, dtype=jnp.int32)], axis=0)[None, :],
        (batch_size, total_len),
    )

    run_compressed = nnx.jit(
        lambda mod, x_in, seg_in, pos_in: mod(
            x_in,
            x_in,
            decoder_segment_ids=seg_in,
            inputs_positions=pos_in,
            deterministic=True,
            model_mode=MODEL_MODE_TRAIN,
        )[0]
    )
    out_dot = run_compressed(attn_dot, x, seg, pos)
    out_flash = run_compressed(attn_flash, x, seg, pos)

    np.testing.assert_allclose(
        np.array(out_flash),
        np.array(out_dot),
        rtol=1e-2,
        atol=1e-2,
        err_msg="Static flash attention does not match dot_product on packed sequence crossing compression window.",
    )

  def _get_test_config(self, max_target_length):
    """Initializes and returns a MaxTextConfig for document packing tests."""
    config_arguments = {
        "per_device_batch_size": 1.0,
        "run_name": "test_packing_equivalence",
        "enable_checkpointing": False,
        "ici_fsdp_parallelism": 1,
        "ici_data_parallelism": -1,
        "ici_tensor_parallelism": 1,
        "ici_autoregressive_parallelism": 1,
        "max_target_length": max_target_length,
        "max_prefill_predict_length": max_target_length,
        "attention_type": AttentionType.COMPRESSED.value,
        "head_dim": 128,
        "q_lora_rank": 32,
        "kv_lora_rank": 32,
        "dtype": "float32",
        "use_tokamax_splash": True,
        "o_groups": 2,
        "o_lora_rank": 32,
        "compressed_rope_max_timescale": 160000,
        "rope_max_timescale": 10000,
        "qk_rope_head_dim": 64,
        "override_model_config": True,
        "base_emb_dim": 256,
        "base_num_kv_heads": 1,
        "base_num_query_heads": 4,
    }
    return pyconfig.initialize(
        [sys.argv[0], get_test_config_path()],
        **config_arguments,
    )

  def _create_compressed_attention_layer(self, cfg, compress_ratio, attention_kernel):
    """Instantiates a CompressedAttention layer with test configuration."""
    devices_array = maxtext_utils.create_device_mesh(cfg)
    mesh = Mesh(devices_array, cfg.mesh_axes)
    return CompressedAttention(
        config=cfg,
        num_query_heads=cfg.num_query_heads,
        num_kv_heads=cfg.num_kv_heads,
        head_dim=cfg.head_dim,
        inputs_q_shape=(cfg.global_batch_size_to_train_on, cfg.max_target_length, cfg.base_emb_dim),
        inputs_kv_shape=(cfg.global_batch_size_to_train_on, cfg.max_target_length, cfg.base_emb_dim),
        max_target_length=cfg.max_target_length,
        max_prefill_predict_length=cfg.max_prefill_predict_length,
        mesh=mesh,
        attention_kernel=attention_kernel,
        dtype=cfg.dtype,
        dropout_rate=cfg.dropout_rate,
        attention_type=AttentionType(cfg.attention_type),
        q_lora_rank=cfg.q_lora_rank,
        compress_ratio=compress_ratio,
        rngs=nnx.Rngs(params=0, dropout=jax.random.PRNGKey(42)),
    )

  @parameterized.named_parameters(
      {
          "testcase_name": "csa_dot_product",
          "compress_ratio": 4,
          "attention_kernel": "dot_product",
          "l1": 32,
          "l2": 32,
      },
      {
          "testcase_name": "hca_dot_product",
          "compress_ratio": 128,
          "attention_kernel": "dot_product",
          "l1": 128,
          "l2": 128,
      },
  )
  def test_packed_vs_unpacked_equivalence_dot_product(self, compress_ratio, attention_kernel, l1, l2):
    """Asserts numerical equivalence between packed and unpacked dot_product CompressedAttention."""
    self._assert_packed_vs_unpacked_equivalence(compress_ratio, attention_kernel, l1, l2)

  @parameterized.named_parameters(
      {
          "testcase_name": "csa_flash",
          "compress_ratio": 4,
          "attention_kernel": "flash",
          "l1": 64,
          "l2": 64,
      },
      {
          "testcase_name": "hca_flash",
          "compress_ratio": 128,
          "attention_kernel": "flash",
          "l1": 256,
          "l2": 256,
      },
  )
  @pytest.mark.tpu_only
  def test_packed_vs_unpacked_equivalence(self, compress_ratio, attention_kernel, l1, l2):
    """Asserts numerical equivalence between packed and unpacked flash CompressedAttention."""
    self._assert_packed_vs_unpacked_equivalence(compress_ratio, attention_kernel, l1, l2)

  def _assert_packed_vs_unpacked_equivalence(self, compress_ratio, attention_kernel, l1, l2):
    """Runs packed vs independent unpacked forward passes and checks document isolation."""
    total_len = l1 + l2

    cfg = self._get_test_config(
        max_target_length=total_len,
    )
    attn = self._create_compressed_attention_layer(cfg, compress_ratio=compress_ratio, attention_kernel=attention_kernel)
    gdef_attn, state_attn = nnx.split(attn)
    batch_size = cfg.global_batch_size_to_train_on

    # Generate distinct random tokens for Document 1 and Document 2
    key1, key2 = jax.random.split(jax.random.PRNGKey(42))
    x1 = jax.random.normal(key1, (batch_size, l1, cfg.base_emb_dim))
    x2 = jax.random.normal(key2, (batch_size, l2, cfg.base_emb_dim))

    pos1 = jnp.broadcast_to(jnp.arange(l1, dtype=jnp.int32)[None, :], (batch_size, l1))
    pos2 = jnp.broadcast_to(jnp.arange(l2, dtype=jnp.int32)[None, :], (batch_size, l2))
    seg1 = jnp.ones((batch_size, l1), dtype=jnp.int32)
    seg2 = jnp.ones((batch_size, l2), dtype=jnp.int32)

    @jax.jit
    def run_attn(state_in, x_in, seg_ids, pos_ids):
      m = nnx.merge(gdef_attn, state_in)
      return m(
          x_in,
          x_in,
          decoder_segment_ids=seg_ids,
          inputs_positions=pos_ids,
          deterministic=True,
          model_mode=MODEL_MODE_TRAIN,
      )

    # --- 1. UNPACKED (INDEPENDENT) PASSES ---
    out1_unpacked, _ = run_attn(state_attn, x1, seg1, pos1)
    out2_unpacked, _ = run_attn(state_attn, x2, seg2, pos2)
    expected_unpacked = jnp.concatenate([out1_unpacked, out2_unpacked], axis=1)  # [B, L1 + L2, D]

    # --- 2. PACKED (CONCATENATED) PASS ---
    x_packed = jnp.concatenate([x1, x2], axis=1)
    pos_packed = jnp.concatenate([pos1, pos2], axis=1)
    seg_packed = jnp.concatenate([jnp.full_like(seg1, 1), jnp.full_like(seg2, 2)], axis=1)

    out_packed, _ = run_attn(state_attn, x_packed, seg_packed, pos_packed)

    # --- 3. ASSERT EXACT NUMERICAL EQUIVALENCE ---
    # Document 1 outputs must match
    np.testing.assert_allclose(
        np.array(out_packed[:, :l1, :]),
        np.array(out1_unpacked),
        rtol=5e-3,
        atol=5e-3,
        err_msg="Document 1 output in packed sequence does not match unpacked execution.",
    )

    # Document 2 outputs must match
    np.testing.assert_allclose(
        np.array(out_packed[:, l1:, :]),
        np.array(out2_unpacked),
        rtol=5e-3,
        atol=5e-3,
        err_msg="Document 2 output in packed sequence does not match unpacked execution.",
    )

    # Full concatenated sequence must match
    np.testing.assert_allclose(
        np.array(out_packed),
        np.array(expected_unpacked),
        rtol=5e-3,
        atol=5e-3,
    )

    # --- 4. ADVERSARIAL LEAKAGE CHECK ---
    # Mutating Document 1 by +1000.0 must have zero effect on Document 2 in the packed pass
    x_packed_corrupted = x_packed.at[:, :l1, :].set(x_packed[:, :l1, :] + 1000.0)
    out_packed_corrupted, _ = run_attn(state_attn, x_packed_corrupted, seg_packed, pos_packed)

    np.testing.assert_allclose(
        np.array(out_packed_corrupted[:, l1:, :]),
        np.array(out2_unpacked),
        rtol=5e-3,
        atol=5e-3,
        err_msg="Adversarial corruption in Doc 1 leaked into Doc 2 in packed sequence.",
    )

  def _run_compressed_attention(self, compress_ratio, attention_kernel, seq_len=None):
    """Runs CompressedAttention forward pass with specified compression ratio and kernel."""
    target_length = seq_len if seq_len is not None else 512
    cache = getattr(self.__class__, "_run_compressed_cache", {})
    cache_key = (compress_ratio, attention_kernel, target_length)
    if cache_key in cache:
      return cache[cache_key]
    # Setup test config
    config_arguments = {
        "per_device_batch_size": 1.0,
        "run_name": "test_compressed",
        "enable_checkpointing": False,
        "ici_fsdp_parallelism": 1,
        "ici_data_parallelism": -1,
        "ici_tensor_parallelism": 1,
        "ici_autoregressive_parallelism": 1,
        "max_target_length": target_length,
        "max_prefill_predict_length": target_length,
        "attention_type": AttentionType.COMPRESSED.value,
        "head_dim": 128,
        "q_lora_rank": 32,
        "kv_lora_rank": 32,
        "dtype": "float32",
        "use_tokamax_splash": True,
        "o_groups": 2,
        "o_lora_rank": 32,
        "compressed_rope_max_timescale": 160000,
        "rope_max_timescale": 10000,
        "qk_rope_head_dim": 64,
        "override_model_config": True,
        "base_emb_dim": 256,
        "base_num_kv_heads": 1,
        "base_num_query_heads": 4,
    }
    cfg = pyconfig.initialize(
        [sys.argv[0], get_test_config_path()],
        **config_arguments,
    )
    devices_array = maxtext_utils.create_device_mesh(cfg)
    mesh = Mesh(devices_array, cfg.mesh_axes)

    batch_size = cfg.global_batch_size_to_train_on
    cur_seq_len = cfg.max_target_length
    embed_dim = cfg.base_emb_dim

    # Inputs shape: [batch, seq_len, embed_dim]
    lnx = jax.random.normal(
        jax.random.PRNGKey(0),
        shape=(batch_size, cur_seq_len, embed_dim),
        dtype=jnp.float32,
    )
    decoder_positions = jnp.stack([jnp.arange(cur_seq_len, dtype=jnp.int32) for _ in range(batch_size)])
    decoder_segment_ids = jnp.ones((batch_size, cur_seq_len), dtype=jnp.int32)

    # Instantiate CompressedAttention
    attn = CompressedAttention(
        config=cfg,
        num_query_heads=cfg.num_query_heads,
        num_kv_heads=cfg.num_kv_heads,
        head_dim=cfg.head_dim,
        inputs_q_shape=lnx.shape,
        inputs_kv_shape=lnx.shape,
        max_target_length=cfg.max_target_length,
        max_prefill_predict_length=cfg.max_prefill_predict_length,
        mesh=mesh,
        attention_kernel=attention_kernel,
        dtype=cfg.dtype,
        dropout_rate=cfg.dropout_rate,
        attention_type=AttentionType(cfg.attention_type),
        q_lora_rank=cfg.q_lora_rank,
        compress_ratio=compress_ratio,
        rngs=nnx.Rngs(params=0, dropout=jax.random.PRNGKey(42)),
    )

    # Run forward pass (train mode)
    output, _ = nnx.jit(
        lambda mod, x_in, seg_in, pos_in: mod(
            x_in,
            x_in,
            decoder_segment_ids=seg_in,
            inputs_positions=pos_in,
            deterministic=True,
            model_mode=MODEL_MODE_TRAIN,
        )
    )(attn, lnx, decoder_segment_ids, decoder_positions)

    self.assertEqual(output.shape, (batch_size, cur_seq_len, embed_dim))
    cache[cache_key] = jax.device_get(output)
    setattr(self.__class__, "_run_compressed_cache", cache)
    return cache[cache_key]


class KVHeadShardingTest(parameterized.TestCase):
  """Tests that KV heads must divide the mesh axes that shard `kv_heads`.

  Attention heads are atomic under tensor parallelism, so a mesh that shards
  `kv_heads` more ways than there are heads has to be rejected. The mesh is
  faked here to keep the test hermetic on a single-device host; only
  `mesh.shape` is consulted when resolving logical axes onto mesh axes.
  """

  _KV_KERNEL_AXES = ("embed", "kv_heads", "kv_head_dim")
  _NUM_KV_HEADS = 2
  _EMBED_DIM = 16
  _INDIVISIBLE = r"num_kv_heads \(2\).*must be divisible"

  def setUp(self):
    """Builds an attention layer with two KV heads on a single-device mesh."""
    super().setUp()
    self.cfg = pyconfig.initialize(
        [sys.argv[0], get_test_config_path()],
        per_device_batch_size=1.0,
        run_name="test",
        enable_checkpointing=False,
        max_target_length=128,
    )
    self.inputs_kv_shape = (1, self.cfg.max_target_length, self._EMBED_DIM)
    mesh = Mesh(maxtext_utils.create_device_mesh(self.cfg), self.cfg.mesh_axes)
    # A single-device mesh shards nothing, so construction always succeeds; each
    # test then swaps in a fake mesh to exercise the sharding check.
    self.attention = Attention(
        config=self.cfg,
        num_query_heads=self._NUM_KV_HEADS * 2,
        num_kv_heads=self._NUM_KV_HEADS,
        head_dim=self.cfg.head_dim,
        max_target_length=self.cfg.max_target_length,
        max_prefill_predict_length=self.cfg.max_prefill_predict_length,
        inputs_q_shape=self.inputs_kv_shape,
        inputs_kv_shape=self.inputs_kv_shape,
        mesh=mesh,
        attention_kernel="dot_product",
        dtype=self.cfg.dtype,
        dropout_rate=self.cfg.dropout_rate,
        attention_type=self.cfg.attention_type,
        model_mode=MODEL_MODE_PREFILL,
        rngs=nnx.Rngs(params=0, dropout=jax.random.PRNGKey(42)),
    )

  def _set_mesh_shape(self, **mesh_shape):
    """Replaces the attention mesh with one reporting `mesh_shape`."""
    self.attention.mesh = types.SimpleNamespace(shape=mesh_shape)

  def _use_ulysses(self):
    """Returns a context manager putting the layer on Ulysses context parallelism.

    Patched into the config's flat dictionary rather than assigned as an
    attribute, because `HyperParameters` is read-only after initialization.
    Not built through `pyconfig` either, because a genuine Ulysses config
    additionally demands TPU hardware, flash attention with Tokamax Splash and
    several other options that are irrelevant here.
    """
    return mock.patch.dict(
        self.attention.config.get_keys(),
        {"context_parallel_strategy": "ulysses"},
    )

  @parameterized.named_parameters(
      # `kv_heads` maps to tensor x tensor_sequence x autoregressive, so each of
      # those axes, and their product, constrains the KV head count.
      ("tensor", {"tensor": 4}),
      ("tensor_sequence", {"tensor_sequence": 4}),
      ("autoregressive", {"autoregressive": 4}),
      (
          "product_of_axes",
          {"tensor": 2, "tensor_sequence": 2, "autoregressive": 2},
      ),
  )
  def test_indivisible_kv_heads_rejected(self, mesh_shape):
    self._set_mesh_shape(**mesh_shape)
    with self.assertRaisesRegex(ValueError, self._INDIVISIBLE):
      self.attention.init_kv_w(inputs_kv_shape=self.inputs_kv_shape)

  @parameterized.named_parameters(
      ("exactly_divisible", {"tensor": 2}),
      ("size_one_axes_ignored", {"tensor": 2, "tensor_sequence": 1}),
      # fsdp shards `embed`, not `kv_heads`, so it places no constraint.
      ("axis_that_does_not_shard_kv_heads", {"fsdp": 4}),
      ("unsharded", {}),
  )
  def test_divisible_kv_heads_accepted(self, mesh_shape):
    # The validator is called directly rather than through `init_kv_w`, which
    # would go on to initialize parameters against the fake mesh.
    self._set_mesh_shape(**mesh_shape)
    self.attention._validate_kv_head_sharding(self._KV_KERNEL_AXES)  # pylint: disable=protected-access

  def test_replicated_kernel_axes_skip_validation(self):
    """A replicated KV projection is unconstrained even on an over-sharded mesh."""
    self._set_mesh_shape(tensor=4)
    self.attention._validate_kv_head_sharding((None, None, None))  # pylint: disable=protected-access

  def test_context_axis_ignored_without_ulysses(self):
    """Only Ulysses shards KV heads over the context axis."""
    self._set_mesh_shape(context=4)
    self.attention._validate_kv_head_sharding(self._KV_KERNEL_AXES)  # pylint: disable=protected-access

  def test_ulysses_context_axis_rejected(self):
    """Ulysses shards KV heads over context via all-to-all, not a logical rule.

    Two KV heads and a context axis of 3 neither split evenly nor repeat
    evenly, so the context axis counts against the KV heads.
    """
    self._set_mesh_shape(context=3)
    with (
        self._use_ulysses(),
        self.assertRaisesRegex(ValueError, r"num_kv_heads \(2\).*must be divisible by 3"),
    ):
      self.attention.init_kv_w(inputs_kv_shape=self.inputs_kv_shape)

  def test_ulysses_multiplies_with_tensor_parallelism(self):
    """The binding constraint is the product of the context and tensor axes.

    Six KV heads clear `context`=2 and `tensor`=2 individually, and `types.py`
    only checks the context factor, so the combined degree of 4 is caught here.
    The 3 KV heads left per device by `tensor` cannot be repeated evenly over
    `context` either.
    """
    self._set_mesh_shape(context=2, tensor=2)
    self.attention.num_kv_heads = 6
    with (
        self._use_ulysses(),
        self.assertRaisesRegex(ValueError, r"num_kv_heads \(6\).*must be divisible by 4"),
    ):
      self.attention._validate_kv_head_sharding(self._KV_KERNEL_AXES)  # pylint: disable=protected-access

  def test_ulysses_divisible_accepted(self):
    self._set_mesh_shape(context=2)
    with self._use_ulysses():
      self.attention._validate_kv_head_sharding(self._KV_KERNEL_AXES)  # pylint: disable=protected-access

  @parameterized.named_parameters(
      ("two_heads_context_4", {"context": 4}),
      ("two_heads_context_8", {"context": 8}),
      # `tensor` leaves one KV head per device, which Ulysses repeats to both context ranks.
      ("one_local_head_context_2", {"context": 2, "tensor": 2}),
  )
  def test_ulysses_repeated_kv_heads_accepted(self, mesh_shape):
    """A context axis that is a multiple of the local KV heads repeats them instead of splitting them."""
    self._set_mesh_shape(**mesh_shape)
    with self._use_ulysses():
      self.attention._validate_kv_head_sharding(self._KV_KERNEL_AXES)  # pylint: disable=protected-access

  def test_ulysses_mqa_single_kv_head_accepted_when_unsharded_and_rejected_when_tensor_sharded(self):
    self.attention.num_kv_heads = 1
    self._set_mesh_shape(context=4)
    with self._use_ulysses():
      self.attention._validate_kv_head_sharding(self._KV_KERNEL_AXES)  # pylint: disable=protected-access
    self._set_mesh_shape(context=4, tensor=2)
    with (
        self._use_ulysses(),
        self.assertRaisesRegex(ValueError, r"num_kv_heads \(1\).*must be divisible by 8"),
    ):
      self.attention._validate_kv_head_sharding(self._KV_KERNEL_AXES)  # pylint: disable=protected-access

  def test_context_autoregressive_parallelism_replicates_kv_kernel(self):
    """Context-autoregressive parallelism leaves the K/V kernel unsharded, so no head count check applies."""
    # Sharding `kv_heads` 4 ways would reject the 2 KV heads; the replicated kernel must not.
    self._set_mesh_shape(tensor=4)
    with mock.patch.dict(self.attention.config.get_keys(), {"ici_context_autoregressive_parallelism": 2}):
      kv_proj = self.attention.init_kv_w(inputs_kv_shape=self.inputs_kv_shape)
    self.assertEqual(kv_proj.kernel_axes, (None, None, None))

  def test_ulysses_mqa_kv_kernel_replicated_when_unsharded_and_rejected_when_tensor_sharded(self):
    """Replicating the MQA K/V kernel keeps Ulysses rejecting a tensor-sharded single KV head."""
    self.attention.num_kv_heads = 1
    self._set_mesh_shape(context=4)
    with self._use_ulysses():
      kv_proj = self.attention.init_kv_w(inputs_kv_shape=self.inputs_kv_shape)
    self.assertEqual(kv_proj.kernel_axes, ("embed_attn", None, "kv_head_dim"))
    self._set_mesh_shape(context=4, tensor=2)
    with (
        self._use_ulysses(),
        self.assertRaisesRegex(ValueError, r"num_kv_heads \(1\).*must be divisible by 8"),
    ):
      self.attention.init_kv_w(inputs_kv_shape=self.inputs_kv_shape)

  def test_halo_mqa_kv_kernel_rejected_on_local_layers_when_tensor_sharded(self):
    """Halo does not replicate the MQA K/V head, so its local sliding layers keep rejecting a tensor-sharded one."""
    self.attention.num_kv_heads = 1
    self._set_mesh_shape(context=4, tensor=2)
    with mock.patch.dict(self.attention.config.get_keys(), {"local_context_parallel_strategy": "halo"}):
      kv_proj = self.attention.init_kv_w(inputs_kv_shape=self.inputs_kv_shape)
      self.assertEqual(kv_proj.kernel_axes, ("embed_attn", None, "kv_head_dim"))
      with (
          mock.patch.object(self.attention, "attention_type", AttentionType.LOCAL_SLIDING),
          self.assertRaisesRegex(ValueError, r"num_kv_heads \(1\).*must be divisible by 2"),
      ):
        self.attention.init_kv_w(inputs_kv_shape=self.inputs_kv_shape)


class MLAAbsorbedMQATest(attention_test_util.MLATestBase):
  """Comprehensive unit test suite for Absorbed-Query Latent MQA (PR 1 / Milestone 2)."""

  config_arguments = {
      "per_device_batch_size": 1.0,
      "run_name": "test_mla_absorbed_mqa",
      "enable_checkpointing": False,
      "max_target_length": 32,
      "max_prefill_predict_length": 16,
      "attention_type": AttentionType.MLA.value,
      # Small dims (DeepSeek-V3 uses kv_lora_rank 512, qk_nope 192, qk_rope 64, v 256): dense-vs-absorbed
      # parity is algebraic and size-independent. kv_lora_rank > qk_nope_head_dim keeps the absorbed latent wider.
      "head_dim": 48,
      "q_lora_rank": 0,
      "kv_lora_rank": 64,
      "qk_nope_head_dim": 32,
      "qk_rope_head_dim": 16,
      "v_head_dim": 32,
      "base_num_query_heads": 8,
      "base_num_kv_heads": 8,
      "attention": "dot_product",
      "dtype": "float32",
      "mla_naive_kvcache": False,
  }

  def test_mla_absorbed_mqa_parity(self):
    """Verifies numerical parity between dense MLA and Absorbed-Query Latent MQA in FP32 and BF16."""
    # 1. FP32 Full Layer Forward Pass Parity
    cfg_fp32, mla_dense = self.init_mla(self.config_arguments, rope_type="default")
    cfg_fp32_mqa = self.config_arguments.copy()
    cfg_fp32_mqa["use_mla_absorbed_mqa"] = True
    _, mla_mqa = self.init_mla(cfg_fp32_mqa, rope_type="default")

    nnx.update(mla_mqa, nnx.state(mla_dense))

    lnx, decoder_segment_ids, decoder_positions = self.get_structured_data(cfg_fp32, "float32")
    with jax.set_mesh(mla_dense.mesh), nn_partitioning.axis_rules(cfg_fp32.logical_axis_rules):
      out_dense, _ = mla_dense(
          lnx,
          lnx,
          decoder_segment_ids=decoder_segment_ids,
          inputs_positions=decoder_positions,
          deterministic=True,
          model_mode=MODEL_MODE_TRAIN,
      )
      out_mqa, _ = mla_mqa(
          lnx,
          lnx,
          decoder_segment_ids=decoder_segment_ids,
          inputs_positions=decoder_positions,
          deterministic=True,
          model_mode=MODEL_MODE_TRAIN,
      )

    max_diff_fp32 = float(jnp.max(jnp.abs(out_dense - out_mqa)))
    self.assertLessEqual(max_diff_fp32, 1e-5, f"FP32 parity failed: {max_diff_fp32} > 1e-5")

    # 2. BF16 Parity Verification on Real Modules (catching D5)
    cfg_bf16_args = self.config_arguments.copy()
    cfg_bf16_args["dtype"] = "bfloat16"
    cfg_bf16_args["weight_dtype"] = "bfloat16"
    cfg_bf16_dense, mla_dense_bf16 = self.init_mla(cfg_bf16_args, rope_type="default")

    cfg_bf16_mqa_args = cfg_bf16_args.copy()
    cfg_bf16_mqa_args["use_mla_absorbed_mqa"] = True
    _, mla_mqa_bf16 = self.init_mla(cfg_bf16_mqa_args, rope_type="default")
    nnx.update(mla_mqa_bf16, nnx.state(mla_dense_bf16))

    lnx_bf16, decoder_segment_ids, decoder_positions = self.get_structured_data(cfg_bf16_dense, "bfloat16")
    with jax.set_mesh(mla_dense_bf16.mesh), nn_partitioning.axis_rules(cfg_bf16_dense.logical_axis_rules):
      out_dense_bf16, _ = mla_dense_bf16(
          lnx_bf16,
          lnx_bf16,
          decoder_segment_ids=decoder_segment_ids,
          inputs_positions=decoder_positions,
          deterministic=True,
          model_mode=MODEL_MODE_TRAIN,
      )
      out_mqa_bf16, _ = mla_mqa_bf16(
          lnx_bf16,
          lnx_bf16,
          decoder_segment_ids=decoder_segment_ids,
          inputs_positions=decoder_positions,
          deterministic=True,
          model_mode=MODEL_MODE_TRAIN,
      )

    max_diff_bf16 = float(jnp.max(jnp.abs(out_dense_bf16.astype(jnp.float32) - out_mqa_bf16.astype(jnp.float32))))
    self.assertLessEqual(max_diff_bf16, 5e-2, f"BF16 parity failed: {max_diff_bf16} > 5e-2")

  def test_mla_absorbed_mqa_grad_parity(self):
    """Verifies train-mode gradient parity (w.r.t. all params and inputs) between dense MLA and absorbed MQA."""
    cfg, mla_dense = self.init_mla(self.config_arguments, rope_type="default")
    cfg_mqa_args = self.config_arguments.copy()
    cfg_mqa_args["use_mla_absorbed_mqa"] = True
    _, mla_mqa = self.init_mla(cfg_mqa_args, rope_type="default")
    nnx.update(mla_mqa, nnx.state(mla_dense))

    lnx, decoder_segment_ids, decoder_positions = self.get_structured_data(cfg, "float32")
    # Random cotangent so every output element contributes a distinct gradient signal.
    cotangent = jax.random.normal(jax.random.PRNGKey(7), lnx.shape, dtype=jnp.float32)

    def loss_fn(model, x):
      out, _ = model(
          x,
          x,
          decoder_segment_ids=decoder_segment_ids,
          inputs_positions=decoder_positions,
          deterministic=True,
          model_mode=MODEL_MODE_TRAIN,
      )
      return jnp.sum(out * cotangent)

    grad_fn = nnx.value_and_grad(loss_fn, argnums=(0, 1))
    with jax.set_mesh(mla_dense.mesh), nn_partitioning.axis_rules(cfg.logical_axis_rules):
      loss_dense, (param_grads_dense, input_grad_dense) = grad_fn(mla_dense, lnx)
      loss_mqa, (param_grads_mqa, input_grad_mqa) = grad_fn(mla_mqa, lnx)

    self.assertAlmostEqual(float(loss_dense), float(loss_mqa), delta=1e-3 * max(1.0, abs(float(loss_dense))))

    def assert_close(name, g_dense, g_mqa):
      g_dense = jnp.asarray(g_dense, dtype=jnp.float32)
      g_mqa = jnp.asarray(g_mqa, dtype=jnp.float32)
      self.assertEqual(g_dense.shape, g_mqa.shape, f"Gradient shape mismatch for {name}")
      self.assertFalse(jnp.isnan(g_mqa).any(), f"NaN gradient for {name}")
      scale = max(1.0, float(jnp.max(jnp.abs(g_dense))))
      max_diff = float(jnp.max(jnp.abs(g_dense - g_mqa)))
      self.assertLessEqual(max_diff, 1e-4 * scale, f"Gradient parity failed for {name}: {max_diff} > {1e-4 * scale}")

    assert_close("inputs", input_grad_dense, input_grad_mqa)

    flat_dense = dict(jax.tree_util.tree_flatten_with_path(param_grads_dense)[0])
    flat_mqa = dict(jax.tree_util.tree_flatten_with_path(param_grads_mqa)[0])
    self.assertEqual(set(flat_dense.keys()), set(flat_mqa.keys()))
    self.assertNotEmpty(flat_dense)
    for path, g_dense in flat_dense.items():
      assert_close(jax.tree_util.keystr(path), g_dense, flat_mqa[path])

  def test_mla_absorbed_mqa_kv_cache_footprint(self):
    """Verifies the latent MQA KV cache footprint vs dense MLA on real modules (catching D3).

    At DeepSeek-V3 dims (64 heads, d_c=512, d_nope=192, d_rope=64, d_v=256) this is 32768 vs 576 elements per token,
    i.e. the ~57x reduction.
    """
    cfg_dense, mla_dense = self.init_mla(self.config_arguments, rope_type="default")
    cfg_mqa_args = self.config_arguments.copy()
    cfg_mqa_args["use_mla_absorbed_mqa"] = True
    _, mla_mqa = self.init_mla(cfg_mqa_args, rope_type="default")

    b, s = 1, 16
    d_c = cfg_dense.kv_lora_rank
    d_rope = cfg_dense.qk_rope_head_dim
    d_nope = cfg_dense.qk_nope_head_dim
    d_v = mla_dense.v_head_dim
    num_heads = mla_dense.num_query_heads

    low_rank_main = jnp.ones((b, s, d_c), dtype=jnp.float32)
    key_rope = jnp.ones((b, s, 1, d_rope), dtype=jnp.float32)

    # 1. Uncompressed Dense MLA KV projection on real module
    key_dense, val_dense = mla_dense.mla_get_key_value(low_rank_main, key_rope, MODEL_MODE_PREFILL)
    self.assertEqual(key_dense.shape, (b, s, num_heads, d_nope + d_rope))
    self.assertEqual(val_dense.shape, (b, s, num_heads, d_v))

    # 2. Latent MQA KV projection on real module
    key_mqa, val_mqa = mla_mqa.get_kv_latent(low_rank_main, key_rope)
    self.assertEqual(key_mqa.shape, (b, s, 1, d_c + d_rope))
    self.assertEqual(val_mqa.shape, (b, s, 1, d_c))
    # A single latent KV entry of width d_c + d_rope is cached per token and shared across all heads.
    mqa_elements_per_token = key_mqa.size // (b * s)
    self.assertEqual(mqa_elements_per_token, d_c + d_rope)

    # 3. Dense MLA caches per-head K and V.
    dense_elements_per_token = (key_dense.size + val_dense.size) // (b * s)
    self.assertEqual(dense_elements_per_token, num_heads * (d_nope + d_rope + d_v))
    self.assertLess(mqa_elements_per_token, dense_elements_per_token)

  def test_mla_absorbed_mqa_shapes_and_identities(self):
    """Verifies shapes, scale factor preservation, and linear associativity identities."""
    _, mla = self.init_mla(self.config_arguments, rope_type="default")
    b, t, s, h = 1, 4, 16, mla.num_query_heads
    d_c, d_nope, d_rope, d_v = mla.kv_lora_rank, mla.qk_nope_head_dim, mla.qk_rope_head_dim, mla.v_head_dim

    rng = jax.random.PRNGKey(101)
    k1, k2, k3, k4, k5, k6 = jax.random.split(rng, 6)
    q_n = jax.random.normal(k1, (b, t, h, d_nope)) / math.sqrt(d_nope)
    q_p = jax.random.normal(k2, (b, t, h, d_rope)) / math.sqrt(d_rope)
    c_k = jax.random.normal(k3, (b, s, d_c)) / math.sqrt(d_c)
    k_p = jax.random.normal(k4, (b, s, 1, d_rope)) / math.sqrt(d_rope)
    w_k = jax.random.normal(k5, (d_c, h, d_nope)) / math.sqrt(d_c)
    w_v = jax.random.normal(k6, (d_c, h, d_v)) / math.sqrt(d_c)

    # Helper method shapes
    q_mqa = mla.absorb_query(q_n, q_p, w_k)
    self.assertEqual(q_mqa.shape, (b, t, h, d_c + d_rope))

    kv_latent, val_latent = mla.get_kv_latent(c_k, k_p)
    self.assertEqual(kv_latent.shape, (b, s, 1, d_c + d_rope))
    self.assertEqual(val_latent.shape, (b, s, 1, d_c))

    out_latent = jax.random.normal(rng, (b, t, h, d_c))
    out_absorbed = mla.absorb_output(out_latent, w_v)
    self.assertEqual(out_absorbed.shape, (b, t, h, d_v))

    # Softmax scale base uses 1/sqrt(qk_nope_head_dim + qk_rope_head_dim), NOT 1/sqrt(kv_lora_rank + qk_rope_head_dim)
    # (catching D4).
    expected_base_scale = (mla.qk_nope_head_dim + mla.qk_rope_head_dim) ** -0.5
    if mla.max_position_embeddings > mla.original_max_position_embeddings:
      mscale = 0.1 * mla.mscale * math.log(mla.rope_factor) + 1.0
      expected_scale = expected_base_scale * mscale * mscale
      wrong_scale = ((mla.kv_lora_rank + mla.qk_rope_head_dim) ** -0.5) * mscale * mscale
    else:
      expected_scale = expected_base_scale
      wrong_scale = (mla.kv_lora_rank + mla.qk_rope_head_dim) ** -0.5
    self.assertAlmostEqual(mla.softmax_scale, expected_scale, places=6)
    self.assertNotAlmostEqual(mla.softmax_scale, wrong_scale, places=6)

    # Linear associativity: (Q_nope W_UK) @ C_KV^T == Q_nope @ (C_KV W_UK)^T
    q_absorbed_slice = q_mqa[..., :d_c]
    score_absorbed = jnp.einsum("bthc, bsc -> bhts", q_absorbed_slice, c_k)
    k_nope_ref = jnp.einsum("bsc, chd -> bshd", c_k, w_k)
    score_standard = jnp.einsum("bthd, bshd -> bhts", q_n, k_nope_ref)
    diff = float(jnp.max(jnp.abs(score_absorbed - score_standard)))
    self.assertLessEqual(diff, 1e-5)

  def test_mla_absorbed_mqa_prefill_to_decode_parity(self):
    """Verifies prefill-to-autoregressive-decode parity between dense MLA and absorbed MLA (catching A1 / D1)."""
    cfg_dense, mla_dense = self.init_mla(self.config_arguments, rope_type="default")
    cfg_mqa_args = self.config_arguments.copy()
    cfg_mqa_args["use_mla_absorbed_mqa"] = True
    _, mla_mqa = self.init_mla(cfg_mqa_args, rope_type="default")
    nnx.update(mla_mqa, nnx.state(mla_dense))

    prefill_length = cfg_dense.max_prefill_predict_length
    decode_total_length = cfg_dense.max_target_length
    lnx, decoder_segment_ids, decoder_positions = self.get_structured_data(cfg_dense, "float32")

    # 1. Prefill Parity
    lnx_prefill = lnx[:, 0:prefill_length, :]
    decoder_segment_ids_prefill = decoder_segment_ids[:, 0:prefill_length]
    decoder_positions_prefill = decoder_positions[:, 0:prefill_length]

    out_prefill_dense, _ = mla_dense(
        lnx_prefill,
        lnx_prefill,
        decoder_segment_ids=decoder_segment_ids_prefill,
        inputs_positions=decoder_positions_prefill,
        deterministic=True,
        model_mode=MODEL_MODE_PREFILL,
    )
    out_prefill_mqa, _ = mla_mqa(
        lnx_prefill,
        lnx_prefill,
        decoder_segment_ids=decoder_segment_ids_prefill,
        inputs_positions=decoder_positions_prefill,
        deterministic=True,
        model_mode=MODEL_MODE_PREFILL,
    )
    diff_prefill = float(jnp.max(jnp.abs(out_prefill_dense - out_prefill_mqa)))
    self.assertLessEqual(diff_prefill, 1e-4, f"Prefill parity failed: {diff_prefill} > 1e-4")

    # 2. Autoregressive Decode Step-by-Step Parity
    for idx in range(prefill_length, min(prefill_length + 3, decode_total_length)):
      lnx_idx = lnx[:, idx : idx + 1, :]
      decoder_positions_idx = decoder_positions[:, idx : idx + 1]

      out_ar_dense, _ = mla_dense(
          lnx_idx,
          lnx_idx,
          inputs_positions=decoder_positions_idx,
          deterministic=True,
          model_mode=MODEL_MODE_AUTOREGRESSIVE,
      )
      out_ar_mqa, _ = mla_mqa(
          lnx_idx,
          lnx_idx,
          inputs_positions=decoder_positions_idx,
          deterministic=True,
          model_mode=MODEL_MODE_AUTOREGRESSIVE,
      )
      diff_ar = float(jnp.max(jnp.abs(out_ar_dense - out_ar_mqa)))
      self.assertLessEqual(diff_ar, 1e-4, f"AR decode parity failed at step {idx}: {diff_ar} > 1e-4")

  def test_mla_absorbed_mqa_sliced_proj(self):
    """Verifies that use_sliced_mla_proj works with exact parity under use_mla_absorbed_mqa."""
    cfg = self.config_arguments.copy()
    cfg["use_mla_absorbed_mqa"] = True
    cfg["q_lora_rank"] = 64
    cfg["use_sliced_mla_proj"] = False

    cfg_sliced = cfg.copy()
    cfg_sliced["use_sliced_mla_proj"] = True

    cfg_obj_normal, mla_normal = self.init_mla(cfg, rope_type="default")
    _, mla_sliced = self.init_mla(cfg_sliced, rope_type="default")
    nnx.update(mla_sliced, nnx.state(mla_normal))

    lnx, decoder_segment_ids, decoder_positions = self.get_structured_data(cfg_obj_normal, "float32")
    out_normal, _ = mla_normal(
        lnx,
        lnx,
        decoder_segment_ids=decoder_segment_ids,
        inputs_positions=decoder_positions,
        deterministic=True,
        model_mode=MODEL_MODE_TRAIN,
    )
    out_sliced, _ = mla_sliced(
        lnx,
        lnx,
        decoder_segment_ids=decoder_segment_ids,
        inputs_positions=decoder_positions,
        deterministic=True,
        model_mode=MODEL_MODE_TRAIN,
    )

    diff = float(jnp.max(jnp.abs(out_normal - out_sliced)))
    self.assertLessEqual(diff, 1e-5, f"Sliced vs Unsliced Absorbed MQA diff too large: {diff}")

  def test_incompatible_attention_flash(self):
    """Asserts ValueError when use_mla_absorbed_mqa is combined with flash attention (catching A2 / D6)."""
    cfg_args = self.config_arguments.copy()
    cfg_args.update({"use_mla_absorbed_mqa": True, "attention": "flash"})
    with self.assertRaisesRegex(ValueError, "requires `attention` to be 'dot_product' or 'autoselected'"):
      pyconfig.initialize([sys.argv[0], get_test_config_path()], **cfg_args)

  def test_incompatible_attention_paged(self):
    """Asserts ValueError when use_mla_absorbed_mqa is combined with paged attention (catching A3 / D6)."""
    cfg_args = self.config_arguments.copy()
    cfg_args.update({"use_mla_absorbed_mqa": True, "attention": "paged"})
    with self.assertRaisesRegex(ValueError, "requires `attention` to be 'dot_product' or 'autoselected'"):
      pyconfig.initialize([sys.argv[0], get_test_config_path()], **cfg_args)

  def test_incompatible_naive_kvcache(self):
    """Asserts ValueError when use_mla_absorbed_mqa is combined with naive KV cache (catching A3 / D6)."""
    cfg_args = self.config_arguments.copy()
    cfg_args.update({"use_mla_absorbed_mqa": True, "mla_naive_kvcache": True})
    with self.assertRaisesRegex(ValueError, "incompatible with `mla_naive_kvcache=True`"):
      pyconfig.initialize([sys.argv[0], get_test_config_path()], **cfg_args)

  def test_incompatible_kv_quant(self):
    """Asserts ValueError when use_mla_absorbed_mqa is combined with kv cache quantization (catching A4 / D6)."""
    cfg_args = self.config_arguments.copy()
    cfg_args.update({"use_mla_absorbed_mqa": True, "quantize_kvcache": True})
    with self.assertRaisesRegex(ValueError, "incompatible with quantization"):
      pyconfig.initialize([sys.argv[0], get_test_config_path()], **cfg_args)

  def test_incompatible_attention_type(self):
    """Asserts ValueError when use_mla_absorbed_mqa is combined with non-MLA attention (catching C4 / D6)."""
    cfg_args = self.config_arguments.copy()
    cfg_args.update({"use_mla_absorbed_mqa": True, "attention_type": "global"})
    with self.assertRaisesRegex(ValueError, "requires `attention_type='mla'`"):
      pyconfig.initialize([sys.argv[0], get_test_config_path()], **cfg_args)

  def test_incompatible_fp8_options(self):
    """Asserts ValueError when use_mla_absorbed_mqa is combined with splash quantization (catching A7 / D6)."""
    cfg_args = self.config_arguments.copy()
    cfg_args.update({"use_mla_absorbed_mqa": True, "sa_fwd_qk_quant_mode": "cast"})
    with self.assertRaisesRegex(ValueError, "incompatible with quantization or FP8"):
      pyconfig.initialize([sys.argv[0], get_test_config_path()], **cfg_args)

  def test_incompatible_weight_quantization(self):
    """Asserts ValueError when use_mla_absorbed_mqa is combined with weight quantization (catching A7 / C4 / D6)."""
    cfg_args = self.config_arguments.copy()
    cfg_args.update({"use_mla_absorbed_mqa": True, "quantization": "int8"})
    with self.assertRaisesRegex(ValueError, "incompatible with quantization"):
      pyconfig.initialize([sys.argv[0], get_test_config_path()], **cfg_args)

  def test_mla_absorbed_mqa_sharded_mesh_compilation(self):
    """Verifies that MLA absorbed MQA compiles and executes across modes on a sharded mesh (catching B2 / D6)."""
    cfg_args = self.config_arguments.copy()
    cfg_args.update({"use_mla_absorbed_mqa": True})
    cfg, mla = self.init_mla(cfg_args, rope_type="default")
    lnx, decoder_segment_ids, decoder_positions = self.get_structured_data(cfg, "float32")

    @nnx.jit
    def fwd_train(m, x, seg, pos):
      return m(x, x, decoder_segment_ids=seg, inputs_positions=pos, deterministic=True, model_mode=MODEL_MODE_TRAIN)

    out_train, _ = fwd_train(mla, lnx, decoder_segment_ids, decoder_positions)
    self.assertEqual(out_train.shape, lnx.shape)
    self.assertFalse(jnp.isnan(out_train).any())

    # Prefill mode
    prefill_len = cfg.max_prefill_predict_length
    lnx_prefill = lnx[:, :prefill_len, :]
    pos_prefill = decoder_positions[:, :prefill_len]
    seg_prefill = decoder_segment_ids[:, :prefill_len]

    @nnx.jit
    def fwd_prefill(m, x, seg, pos):
      return m(x, x, decoder_segment_ids=seg, inputs_positions=pos, deterministic=True, model_mode=MODEL_MODE_PREFILL)

    out_prefill, _ = fwd_prefill(mla, lnx_prefill, seg_prefill, pos_prefill)
    self.assertEqual(out_prefill.shape, lnx_prefill.shape)
    self.assertFalse(jnp.isnan(out_prefill).any())

    # AR decode mode
    lnx_ar = lnx[:, prefill_len : prefill_len + 1, :]
    pos_ar = decoder_positions[:, prefill_len : prefill_len + 1]

    @nnx.jit
    def fwd_decode(m, x, pos):
      return m(x, x, inputs_positions=pos, deterministic=True, model_mode=MODEL_MODE_AUTOREGRESSIVE)

    out_ar, _ = fwd_decode(mla, lnx_ar, pos_ar)
    self.assertEqual(out_ar.shape, lnx_ar.shape)
    self.assertFalse(jnp.isnan(out_ar).any())

  def test_non_absorbed_mqa_retains_sharding_and_behavior(self):
    """Verifies non-absorbed MQA models (like Gemma-2B) retain expected shapes and sharding behavior (catching B1)."""
    cfg_args = self.config_arguments.copy()
    cfg_args.update(
        {
            "base_num_query_heads": 8,
            "base_num_kv_heads": 1,
            "attention_type": AttentionType.GLOBAL.value,
            "use_mla_absorbed_mqa": False,
        }
    )
    cfg = pyconfig.initialize(
        [sys.argv[0], get_test_config_path()],
        **cfg_args,
    )
    devices_array = maxtext_utils.create_device_mesh(cfg)
    mesh = Mesh(devices_array, cfg.mesh_axes)
    dummy_inputs = jnp.ones((cfg.global_batch_size_to_train_on, cfg.max_target_length, cfg.base_emb_dim))

    attn_mqa = Attention(
        config=cfg,
        num_query_heads=cfg.num_query_heads,
        num_kv_heads=cfg.num_kv_heads,
        head_dim=cfg.head_dim,
        max_target_length=cfg.max_target_length,
        max_prefill_predict_length=cfg.max_prefill_predict_length,
        inputs_q_shape=dummy_inputs.shape,
        inputs_kv_shape=dummy_inputs.shape,
        mesh=mesh,
        attention_kernel="dot_product",
        dtype=cfg.dtype,
        attention_type=AttentionType.GLOBAL.value,
        model_mode=MODEL_MODE_PREFILL,
        rngs=self.nnx_rng,
    )
    # AttentionOp should not have is_absorbed_mqa set to True
    self.assertFalse(attn_mqa.attention_op.is_absorbed_mqa)
    self.assertEqual(attn_mqa.attention_op.num_kv_heads, 1)

    lnx, decoder_segment_ids, decoder_positions = self.get_structured_data(cfg, "float32")
    out, _ = attn_mqa(
        lnx,
        lnx,
        decoder_segment_ids=decoder_segment_ids,
        inputs_positions=decoder_positions,
        deterministic=True,
        model_mode=MODEL_MODE_TRAIN,
    )
    self.assertEqual(out.shape, lnx.shape)
    self.assertFalse(jnp.isnan(out).any())

  def test_incompatible_qwix_quantization(self):
    """Asserts ValueError when use_mla_absorbed_mqa is combined with qwix quantization (catching A7 / C4)."""
    cfg_args = self.config_arguments.copy()
    cfg_args.update({"use_mla_absorbed_mqa": True, "use_qwix_quantization": True})
    with self.assertRaisesRegex(ValueError, "incompatible with quantization"):
      pyconfig.initialize([sys.argv[0], get_test_config_path()], **cfg_args)

  def test_incompatible_manual_quantization(self):
    """Asserts ValueError when use_mla_absorbed_mqa is combined with manual quantization (catching A7 / C4)."""
    cfg_args = self.config_arguments.copy()
    cfg_args.update({"use_mla_absorbed_mqa": True, "use_manual_quantization": True})
    with self.assertRaisesRegex(ValueError, "incompatible with quantization"):
      pyconfig.initialize([sys.argv[0], get_test_config_path()], **cfg_args)

  def test_mla_absorbed_mqa_indexer_loss_parity(self):
    """Verifies that absorbed MLA calculate_indexer_loss matches dense MLA bit-for-bit across scan modes (catching C2)."""
    cfg_dense_args = self.config_arguments.copy()
    cfg_dense_args.update(
        {
            "use_mla_absorbed_mqa": False,
            "use_indexer": True,
            "indexer_n_heads": 4,
            "indexer_head_dim": 64,
            "indexer_topk": 4,
            "q_lora_rank": 16,
            "indexer_loss_scaling_factor": 0.1,
        }
    )
    cfg_dense, mla_dense = self.init_mla(cfg_dense_args, rope_type="default")
    cfg_mqa_args = cfg_dense_args.copy()
    cfg_mqa_args["use_mla_absorbed_mqa"] = True
    _, mla_mqa = self.init_mla(cfg_mqa_args, rope_type="default")
    nnx.update(mla_mqa, nnx.state(mla_dense))

    lnx, decoder_segment_ids, decoder_positions = self.get_structured_data(cfg_dense, "float32")

    # Native implementation parity
    _, _ = mla_dense(
        lnx,
        lnx,
        decoder_segment_ids=decoder_segment_ids,
        inputs_positions=decoder_positions,
        deterministic=True,
        model_mode=MODEL_MODE_TRAIN,
    )
    loss_dense = float(mla_dense.indexer_loss[...])

    _, _ = mla_mqa(
        lnx,
        lnx,
        decoder_segment_ids=decoder_segment_ids,
        inputs_positions=decoder_positions,
        deterministic=True,
        model_mode=MODEL_MODE_TRAIN,
    )
    loss_mqa = float(mla_mqa.indexer_loss[...])
    self.assertAlmostEqual(loss_dense, loss_mqa, places=6)

    # Chunked head scan parity
    cfg_chunk_args = cfg_dense_args.copy()
    cfg_chunk_args["mla_qk_head_chunk_size"] = 2
    _, mla_dense_chunk = self.init_mla(cfg_chunk_args, rope_type="default")
    cfg_mqa_chunk_args = cfg_mqa_args.copy()
    cfg_mqa_chunk_args["mla_qk_head_chunk_size"] = 2
    _, mla_mqa_chunk = self.init_mla(cfg_mqa_chunk_args, rope_type="default")
    nnx.update(mla_mqa_chunk, nnx.state(mla_dense_chunk))

    _, _ = mla_dense_chunk(
        lnx,
        lnx,
        decoder_segment_ids=decoder_segment_ids,
        inputs_positions=decoder_positions,
        deterministic=True,
        model_mode=MODEL_MODE_TRAIN,
    )
    loss_dense_chunk = float(mla_dense_chunk.indexer_loss[...])

    _, _ = mla_mqa_chunk(
        lnx,
        lnx,
        decoder_segment_ids=decoder_segment_ids,
        inputs_positions=decoder_positions,
        deterministic=True,
        model_mode=MODEL_MODE_TRAIN,
    )
    loss_mqa_chunk = float(mla_mqa_chunk.indexer_loss[...])
    self.assertAlmostEqual(loss_dense_chunk, loss_mqa_chunk, places=6)

    # Sparse loss=True and attention_mask=None coverage across native and chunked head scan modes
    b, q_len, s_len, heads = 1, 8, 8, cfg_dense.num_query_heads
    d_dense = cfg_dense.qk_nope_head_dim + cfg_dense.qk_rope_head_dim
    d_mqa = cfg_dense.kv_lora_rank + cfg_dense.qk_rope_head_dim
    q_dummy_dense = jnp.ones((b, q_len, heads, d_dense), dtype=jnp.float32) * 0.1
    k_dummy_dense = jnp.ones((b, s_len, heads, d_dense), dtype=jnp.float32) * 0.1
    q_dummy_mqa = jnp.ones((b, q_len, heads, d_mqa), dtype=jnp.float32) * 0.1
    k_dummy_mqa = jnp.ones((b, s_len, 1, d_mqa), dtype=jnp.float32) * 0.1
    idx_score = jnp.zeros((b, q_len, s_len), dtype=jnp.float32)
    idx_mask = jnp.zeros((b, q_len, s_len), dtype=jnp.float32)

    for model_pair in ((mla_dense, mla_mqa), (mla_dense_chunk, mla_mqa_chunk)):
      m_d, m_q = model_pair
      for sparse_flag in (True, False):
        loss_d = m_d.calculate_indexer_loss(
            indexer_score=idx_score,
            query=q_dummy_dense,
            key=k_dummy_dense,
            attention_mask=None,
            indexer_mask=idx_mask,
            sparse_loss=sparse_flag,
            scaling_factor=0.1,
        )
        loss_q = m_q.calculate_indexer_loss(
            indexer_score=idx_score,
            query=q_dummy_mqa,
            key=k_dummy_mqa,
            attention_mask=None,
            indexer_mask=idx_mask,
            sparse_loss=sparse_flag,
            scaling_factor=0.1,
        )
        self.assertFalse(jnp.isnan(loss_d))
        self.assertFalse(jnp.isnan(loss_q))

  def test_apply_attention_dot_kv_quant_sharding_paths(self):
    """Verifies quantized-KV (qwix.QArray) sharding branches in apply_attention_dot for prefill and decode."""
    cfg_args = self.config_arguments.copy()
    cfg_args.update(
        {
            "attention_type": AttentionType.GLOBAL.value,
            "use_mla_absorbed_mqa": False,
            "head_dim": 64,
            "base_num_query_heads": 4,
            "base_num_kv_heads": 4,
            "dtype": "bfloat16",
            "quantize_kvcache": True,
            "kv_quant_dtype": "int8",
            "float32_qk_product": False,
        }
    )
    cfg = pyconfig.initialize([sys.argv[0], get_test_config_path()], **cfg_args)
    devices_array = maxtext_utils.create_device_mesh(cfg)
    mesh = Mesh(devices_array, cfg.mesh_axes)
    kv_quant = attention_op.KVQuant(cfg)
    op = AttentionOp(
        config=cfg,
        mesh=mesh,
        attention_kernel="dot_product",
        max_target_length=cfg.max_target_length,
        max_prefill_predict_length=cfg.max_prefill_predict_length,
        float32_qk_product=False,
        float32_logits=True,
        num_query_heads=cfg.num_query_heads,
        num_kv_heads=cfg.num_kv_heads,
        kv_quant=kv_quant,
        dtype=jnp.bfloat16,
        attention_type=AttentionType.GLOBAL,
        rngs=self.nnx_rng,
    )

    batch_size = cfg.global_batch_size_to_train_on

    def make_kv_tensor(seq_len, seed):
      qval = jax.random.randint(
          jax.random.PRNGKey(seed), (batch_size, seq_len, cfg.num_kv_heads, cfg.head_dim), -127, 128, dtype=jnp.int8
      )
      scale = jnp.full((batch_size, seq_len, cfg.num_kv_heads, 1), 0.01, dtype=jnp.bfloat16)
      return qwix.QArray(qval, scale)

    with jax.set_mesh(mesh), nn_partitioning.axis_rules(cfg.logical_axis_rules):
      # 1. Prefill mode (q_seq_len > 1) with quantized K/V
      prefill_len = cfg.max_prefill_predict_length
      q_prefill = jnp.ones((batch_size, prefill_len, cfg.num_query_heads, cfg.head_dim), dtype=jnp.bfloat16)
      k_prefill = make_kv_tensor(prefill_len, 0)
      v_prefill = make_kv_tensor(prefill_len, 1)
      seg_prefill = jnp.ones((batch_size, prefill_len), dtype=jnp.int32)
      out_prefill, _, _ = op.apply_attention_dot(
          query=q_prefill,
          key=k_prefill,
          value=v_prefill,
          decoder_segment_ids=seg_prefill,
          model_mode=MODEL_MODE_PREFILL,
      )
      self.assertEqual(out_prefill.shape, q_prefill.shape)
      self.assertFalse(jnp.isnan(out_prefill).any())

      # 2. Decode mode (q_seq_len == 1, is_partition_in_decode == True) with quantized K/V
      target_len = cfg.max_target_length
      q_ar = jnp.ones((batch_size, 1, cfg.num_query_heads, cfg.head_dim), dtype=jnp.bfloat16)
      k_ar = make_kv_tensor(target_len, 2)
      v_ar = make_kv_tensor(target_len, 3)
      seg_ar = jnp.ones((batch_size, target_len), dtype=jnp.int32)
      out_ar, _, _ = op.apply_attention_dot(
          query=q_ar,
          key=k_ar,
          value=v_ar,
          decoder_segment_ids=seg_ar,
          model_mode=MODEL_MODE_AUTOREGRESSIVE,
      )
      self.assertEqual(out_ar.shape, q_ar.shape)
      self.assertFalse(jnp.isnan(out_ar).any())

      # Quantized attention should match attention on explicitly dequantized K/V up to bf16 rounding.
      out_ar_dense, _, _ = op.apply_attention_dot(
          query=q_ar,
          key=qwix.dequantize(k_ar),
          value=qwix.dequantize(v_ar),
          decoder_segment_ids=seg_ar,
          model_mode=MODEL_MODE_AUTOREGRESSIVE,
      )
      out_ar, out_ar_dense = np.asarray(out_ar, np.float32), np.asarray(out_ar_dense, np.float32)
      self.assertLess(np.linalg.norm(out_ar - out_ar_dense) / np.linalg.norm(out_ar_dense), 2e-2)

  def test_compute_local_attention_stop_gradient_on_local_max(self):
    """Verifies compute_local_attention stops gradients through local_max like jax.nn.softmax."""
    cfg_args = self.config_arguments.copy()
    cfg_args.update(
        {
            "attention_type": AttentionType.GLOBAL.value,
            "use_mla_absorbed_mqa": False,
            "head_dim": 16,
            "base_num_query_heads": 4,
            "base_num_kv_heads": 4,
            "dtype": "float32",
        }
    )
    cfg = pyconfig.initialize([sys.argv[0], get_test_config_path()], **cfg_args)
    devices_array = maxtext_utils.create_device_mesh(cfg)
    mesh = Mesh(devices_array, cfg.mesh_axes)
    op = AttentionOp(
        config=cfg,
        mesh=mesh,
        attention_kernel="dot_product",
        max_target_length=cfg.max_target_length,
        max_prefill_predict_length=cfg.max_prefill_predict_length,
        float32_qk_product=True,
        float32_logits=True,
        num_query_heads=cfg.num_query_heads,
        num_kv_heads=cfg.num_kv_heads,
        dtype=jnp.float32,
        attention_type=AttentionType.GLOBAL,
        rngs=self.nnx_rng,
    )

    k1, k2 = jax.random.split(jax.random.PRNGKey(0))
    attn_weights = jax.random.normal(k1, (2, cfg.num_kv_heads, 1, 8, 8), dtype=jnp.float32)
    value = jax.random.normal(k2, (2, 8, cfg.num_kv_heads, cfg.head_dim), dtype=jnp.float32)

    def loss_fn(w, v):
      local_out, _, local_sum = op.compute_local_attention(w, v, q_seq_len=8, model_mode=MODEL_MODE_TRAIN)
      return jnp.sum((local_out / local_sum) ** 2)

    def ref_loss_fn(w, v):
      probs = jax.nn.softmax(w, axis=-1)
      out = jnp.einsum("bngts,bsnd->btngd", probs, v).reshape(2, 8, cfg.num_query_heads, cfg.head_dim)
      return jnp.sum(out**2)

    with jax.set_mesh(mesh), nn_partitioning.axis_rules(cfg.logical_axis_rules):
      grad_jaxpr = jax.make_jaxpr(jax.grad(loss_fn, argnums=(0, 1)))(attn_weights, value)
      prim_names = {eqn.primitive.name for eqn in grad_jaxpr.jaxpr.eqns}
      self.assertNotIn("eq", prim_names)

      g_w, g_v = jax.grad(loss_fn, argnums=(0, 1))(attn_weights, value)
      ref_g_w, ref_g_v = jax.grad(ref_loss_fn, argnums=(0, 1))(attn_weights, value)
      np.testing.assert_allclose(g_w, ref_g_w, rtol=1e-5, atol=1e-5)
      np.testing.assert_allclose(g_v, ref_g_v, rtol=1e-5, atol=1e-5)


class Fp8KvFakeQuantTest(parameterized.TestCase):
  """`fp8_kv_fake_quant`: unit-scale FP8 K/V in the forward pass, straight-through gradients."""

  def test_forward_clips_and_rounds_to_fp8(self):
    x = jnp.asarray([[-1000.0, -448.0, -0.3, 0.0, 0.1234, 1.7, 300.0, 1000.0]], jnp.float32)
    for fn in (fp8_kv_fake_quant, jax.jit(fp8_kv_fake_quant, static_argnums=1)):
      y = fn(x, jnp.bfloat16)
      self.assertEqual(y.dtype, x.dtype)
      want = jnp.clip(x.astype(jnp.bfloat16), -448.0, 448.0).astype(jnp.float8_e4m3fn).astype(jnp.float32)
      np.testing.assert_array_equal(np.asarray(y), np.asarray(want))
      self.assertEqual(float(y[0, 0]), -448.0)
      self.assertEqual(float(y[0, -1]), 448.0)
      self.assertNotEqual(float(y[0, 4]), 0.1234)  # Rounded to the FP8 grid.

  def test_gradient_is_straight_through(self):
    x = jax.random.normal(jax.random.PRNGKey(0), (2, 3, 4), jnp.float32) * 600.0
    weights = jax.random.normal(jax.random.PRNGKey(1), x.shape, jnp.float32)
    grad_fn = jax.jit(jax.grad(lambda v: jnp.sum(fp8_kv_fake_quant(v, jnp.bfloat16) * weights)))
    # The clip and the cast are both treated as the identity, also for clipped values.
    np.testing.assert_array_equal(np.asarray(grad_fn(x)), np.asarray(weights))


class Fp8KvFakeQuantAttentionTest(parameterized.TestCase):
  """`fp8_kv_fake_quant` only changes train mode, and does nothing when off."""

  # Reuse the dot-product Attention builder (tensor_parallelism=1 here).
  # pylint: disable=protected-access
  _TENSOR_PARALLELISM = MqaTensorParallelAttentionTest._TENSOR_PARALLELISM
  _SEQUENCE_LENGTH = 16
  _setup = MqaTensorParallelAttentionTest._setup
  _inputs = MqaTensorParallelAttentionTest._inputs
  # pylint: enable=protected-access

  def _layer(self, model_mode, **overrides):
    """Builds a dot-product Attention layer for `model_mode`; returns a function running one forward pass."""
    config, mesh, attention = self._setup(1, 1, model_mode, **overrides)
    inputs, positions, segment_ids = self._inputs(config, self._SEQUENCE_LENGTH)

    def run():
      with jax.set_mesh(mesh), nn_partitioning.axis_rules(config.logical_axis_rules):
        out, _ = attention(
            inputs,
            inputs,
            decoder_segment_ids=segment_ids,
            inputs_positions=positions,
            deterministic=True,
            model_mode=model_mode,
        )
      return np.asarray(jax.device_get(out))

    return run

  def test_fp8_kv_fake_quant_changes_train_mode_only(self):
    run_train = self._layer(MODEL_MODE_TRAIN, fp8_kv_fake_quant=True)
    with mock.patch.object(attentions, "fp8_kv_fake_quant", wraps=fp8_kv_fake_quant) as spy:
      fake_quant = run_train()
    self.assertEqual(spy.call_count, 2)  # K and V.
    # The same layer with the fake quantization replaced by the identity is the bf16/f32 baseline.
    with mock.patch.object(attentions, "fp8_kv_fake_quant", side_effect=lambda x, dtype: x):
      baseline = run_train()
    self.assertFalse(np.array_equal(fake_quant, baseline))
    # FP8 rounding of K/V is a small perturbation of the attention output.
    self.assertLess(np.linalg.norm(fake_quant - baseline) / np.linalg.norm(baseline), 0.1)
    # Prefill writes the KV cache instead; the trainer-only option does not apply there.
    run_prefill = self._layer(MODEL_MODE_PREFILL, fp8_kv_fake_quant=True)
    with mock.patch.object(attentions, "fp8_kv_fake_quant", wraps=fp8_kv_fake_quant) as spy:
      run_prefill()
    spy.assert_not_called()


class BidirectionalMaskDispatchAndWindowTest(unittest.TestCase):
  """Tests TPU splash and local sliding-window handling for `bidirectional_mask`."""

  def _make_op(
      self,
      attention_kernel,
      *,
      decoder_block="gemma4",
      attention_type=AttentionType.LOCAL_SLIDING,
      sliding_window_size=2,
      max_target_length=128,
  ):
    """Builds an `AttentionOp` for bidirectional-mask dispatch and mask tests."""
    cfg = pyconfig.initialize(
        [sys.argv[0], get_test_config_path()],
        run_name="bidir_test",
        enable_checkpointing=False,
        decoder_block=decoder_block,
        attention=attention_kernel,
        max_target_length=max_target_length,
    )
    mesh = Mesh(maxtext_utils.create_device_mesh(cfg), cfg.mesh_axes)
    op = AttentionOp(
        config=cfg,
        mesh=mesh,
        attention_kernel=attention_kernel,
        max_target_length=max_target_length,
        num_query_heads=2,
        num_kv_heads=2,
        attention_type=attention_type,
        sliding_window_size=sliding_window_size,
    )
    return op

  def _attach_fake_tpu_mesh(self, op):
    fake_tpu_device = types.SimpleNamespace(platform="tpu")
    op.mesh = types.SimpleNamespace(
        devices=np.array([fake_tpu_device]), shape=op.mesh.shape, axis_names=op.mesh.axis_names
    )

  def test_tpu_autoselected_falls_back_to_dot_product_with_bidirectional_mask(self):
    op = self._make_op("autoselected", max_target_length=128)
    self._attach_fake_tpu_mesh(op)
    q = jnp.zeros((1, 128, 2, 8), dtype=jnp.float32)
    bidir = jnp.ones((1, 128), dtype=bool)
    sentinel = (jnp.zeros_like(q), None, None)
    with (
        mock.patch.object(op, "apply_attention_dot", return_value=sentinel) as dot_mock,
        mock.patch.object(op, "tpu_flash_attention", side_effect=AssertionError("must not call splash")),
        self.assertWarns(RuntimeWarning),
    ):
      out = op.apply_attention(q, q, q, None, None, None, MODEL_MODE_TRAIN, bidirectional_mask=bidir)
    self.assertIs(out, sentinel)
    dot_mock.assert_called_once()
    self.assertIs(dot_mock.call_args.kwargs["bidirectional_mask"], bidir)

    with (
        mock.patch.object(op, "apply_attention_dot", side_effect=AssertionError("must not fall back")),
        mock.patch.object(op, "tpu_flash_attention", return_value=(sentinel[0], None)) as flash_mock,
    ):
      out_none = op.apply_attention(q, q, q, None, None, None, MODEL_MODE_TRAIN, bidirectional_mask=None)
    self.assertIs(out_none[0], sentinel[0])
    flash_mock.assert_called_once()

    with (
        mock.patch.object(AttentionOp, "context_parallel_strategy", new_callable=mock.PropertyMock, return_value="halo"),
        mock.patch.object(op, "_context_parallel_size", return_value=2),
        mock.patch.object(op, "apply_attention_dot", side_effect=AssertionError("halo CP must not fall back")),
        mock.patch.object(op, "tpu_flash_attention", return_value=(sentinel[0], None)) as halo_flash_mock,
    ):
      op.apply_attention(q, q, q, None, None, None, MODEL_MODE_TRAIN, bidirectional_mask=bidir)
    halo_flash_mock.assert_called_once()

    full_op = self._make_op("autoselected", attention_type=AttentionType.FULL, sliding_window_size=None)
    self._attach_fake_tpu_mesh(full_op)
    with (
        mock.patch.object(full_op, "apply_attention_dot", side_effect=AssertionError("FULL must not fall back")),
        mock.patch.object(full_op, "tpu_flash_attention", return_value=(sentinel[0], None)) as full_flash_mock,
    ):
      full_op.apply_attention(q, q, q, None, None, None, MODEL_MODE_TRAIN, bidirectional_mask=bidir)
    full_flash_mock.assert_called_once()

  def test_tpu_flash_attention_rejects_bidirectional_mask(self):
    op = self._make_op("flash", max_target_length=128)
    self._attach_fake_tpu_mesh(op)
    q = jnp.zeros((1, 128, 2, 8), dtype=jnp.float32)
    bidir = jnp.ones((1, 128), dtype=bool)
    with (
        mock.patch.object(op, "apply_attention_dot", side_effect=AssertionError("flash must not fall back")),
        self.assertRaisesRegex(ValueError, "bidirectional_mask"),
    ):
      op.apply_attention(q, q, q, None, None, None, MODEL_MODE_TRAIN, bidirectional_mask=bidir)

    full_op = self._make_op("flash", attention_type=AttentionType.FULL, sliding_window_size=None)
    self._attach_fake_tpu_mesh(full_op)
    with (
        mock.patch.object(full_op, "_splash_blocks", side_effect=RuntimeError("reached_splash")),
        self.assertRaisesRegex(RuntimeError, "reached_splash"),
    ):
      full_op.apply_attention(q, q, q, None, None, None, MODEL_MODE_TRAIN, bidirectional_mask=bidir)

  def test_local_sliding_clamps_bidirectional_image_block_lower_bound(self):
    q = jnp.zeros((1, 5, 2, 8), dtype=jnp.float32)
    # Image block spans [1, 2, 3, 4]; with window=2, clamped q=4 sees {3, 4}.
    bidir = jnp.array([[False, True, True, True, True]])
    for decoder_block in (DecoderBlockType.GEMMA4, DecoderBlockType.GEMMA3):
      with self.subTest(decoder_block=decoder_block.value):
        op = self._make_op("dot_product", decoder_block=decoder_block.value, sliding_window_size=2, max_target_length=6)
        mask = op.generate_attention_mask(q, q, None, MODEL_MODE_TRAIN, bidirectional_mask=bidir)
        allowed = np.asarray(mask[0, 0, 0] == 0.0)
        self.assertFalse(allowed[4, 1])
        self.assertFalse(allowed[4, 2])
        self.assertTrue(allowed[4, 3])
        self.assertTrue(allowed[4, 4])
        # Bidirectional forward edge within the image block remains allowed.
        self.assertTrue(allowed[1, 4])

    gemma_op = self._make_op(
        "dot_product", decoder_block=DecoderBlockType.GEMMA4.value, sliding_window_size=4, max_target_length=6
    )
    seg_ids = jnp.asarray([[1, 1, 2, 2, 0]], dtype=jnp.int32)
    seg_mask = gemma_op.generate_attention_mask(q, q, seg_ids, MODEL_MODE_TRAIN, bidirectional_mask=bidir)
    seg_allowed = np.asarray(seg_mask[0, 0, 0] == 0.0)
    self.assertFalse(seg_allowed[1, 2])
    self.assertFalse(seg_allowed[2, 1])
    self.assertFalse(seg_allowed[3, 4])
    self.assertTrue(seg_allowed[2, 3])
    self.assertTrue(seg_allowed[3, 2])

    positions = jnp.arange(5, dtype=jnp.int32)[None, :]
    with (
        mock.patch.object(gemma_op, "_load_balanced_context_parallel", return_value=True),
        self.assertRaisesRegex(ValueError, "load-balanced context parallelism"),
    ):
      gemma_op.generate_attention_mask(
          q,
          q,
          None,
          MODEL_MODE_TRAIN,
          segment_positions=positions,
          bidirectional_mask=bidir,
          sequence_load_balanced=True,
      )

    full_op = self._make_op(
        "dot_product", attention_type=AttentionType.FULL, sliding_window_size=None, max_target_length=6
    )
    self.assertIsNone(full_op.generate_attention_mask(q, q, None, MODEL_MODE_TRAIN, bidirectional_mask=bidir))


class AttentionNormDtypeTest(unittest.TestCase):
  """Tests that `Attention` Q/K/V norms inherit the module `dtype` rather than `config.dtype`."""

  def _make_attention_abstract(self, cfg, mesh, *, dtype, is_vision: bool):
    """Builds an abstract `Attention` module with the given module `dtype` and `is_vision` flag."""
    shape = (1, 8, 16)
    return nnx.eval_shape(
        lambda: Attention(
            config=cfg,
            num_query_heads=2,
            num_kv_heads=2,
            head_dim=8,
            max_target_length=8,
            mesh=mesh,
            attention_kernel="dot_product",
            inputs_q_shape=shape,
            inputs_kv_shape=shape,
            dtype=dtype,
            weight_dtype=jnp.float32,
            dropout_rate=0.0,
            attention_type=AttentionType.FULL,
            use_qk_norm=True,
            use_v_norm=True,
            is_vision=is_vision,
            rngs=nnx.Rngs(0),
        )
    )

  def test_norms_follow_module_dtype(self):
    for cfg_dtype, mm_dtype in (("bfloat16", "float32"), ("float32", "bfloat16")):
      cfg = pyconfig.initialize(
          [sys.argv[0], get_test_config_path()],
          run_name="attention_norm_dtype_test",
          model_name="qwen3-vl-2b",
          override_model_config=True,
          scan_layers=False,
          enable_checkpointing=False,
          dtype=cfg_dtype,
          dtype_mm=mm_dtype,
          weight_dtype="float32",
          v_norm_with_scale=False,
          hidden_size_for_vit=16,
          num_attention_heads_for_vit=2,
          max_target_length=8,
      )
      mesh = Mesh(maxtext_utils.create_device_mesh(cfg), cfg.mesh_axes)
      x_spec = jax.ShapeDtypeStruct((1, 8, 2, 8), jnp.dtype(cfg_dtype))
      cases = (
          (True, cfg.dtype_mm),
          (False, cfg.dtype_mm),
          (False, cfg.dtype),
      )
      with jax.set_mesh(mesh), nn_partitioning.axis_rules(cfg.logical_axis_rules):
        for is_vision, module_dtype in cases:
          expected = jnp.dtype(module_dtype)
          with self.subTest(cfg_dtype=cfg_dtype, module_dtype=module_dtype, is_vision=is_vision):
            attn = self._make_attention_abstract(cfg, mesh, dtype=module_dtype, is_vision=is_vision)
            self.assertEqual(jnp.dtype(attn.query_norm.dtype), expected)
            self.assertEqual(jnp.dtype(attn.key_norm.dtype), expected)
            self.assertEqual(jnp.dtype(attn.value_norm.dtype), expected)
            q_out, k_out, v_out = nnx.eval_shape(
                lambda m, x: (m.query_norm(x), m.key_norm(x), m.value_norm(x)), attn, x_spec
            )
            self.assertEqual(q_out.dtype, expected)
            self.assertEqual(k_out.dtype, expected)
            self.assertEqual(v_out.dtype, expected)


if __name__ == "__main__":
  absltest.main()
