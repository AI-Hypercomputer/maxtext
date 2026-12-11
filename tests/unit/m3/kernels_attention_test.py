# Copyright 2023–2026 Google LLC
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

"""Tests for the m3 attention kernels (`maxtext.m3.kernels.attention`)."""

import unittest

from absl.testing import parameterized
import jax
import jax.numpy as jnp
from jax.experimental.pallas.ops.tpu.splash_attention import splash_attention_kernel
from jax.sharding import PartitionSpec as P
import numpy as np
import pytest

from maxtext.m3.kernels.attention import common
from maxtext.m3.kernels.attention import dot_product_attention
from maxtext.m3.kernels.attention import ring_attention
from maxtext.m3.kernels.attention import splash_attention

_MESH_AXES = ("data", "fsdp", "context", "tensor")  # `mesh_axes` of wan2.1-t2v-14b.yml
# The kernels take resolved specs. q is sequence-sharded over `context`; `_KV_SHARDED` shards KV the same way (what
# the ring kernels rotate), `_KV_FULL` keeps it whole on every shard (what the non-ring flash kernels need).
_Q_SPEC = P("data", "tensor", "context", None)
_KV_SHARDED = P("data", "tensor", "context", None)
_KV_FULL = P("data", "tensor", None, None)
_OUT_SPEC = P("data", "context", "tensor")
_BLOCK_SIZES = splash_attention_kernel.BlockSizes(
    block_q=128,
    block_kv_compute=128,
    block_kv=128,
    block_q_dkv=128,
    block_kv_dkv=128,
    block_kv_dkv_compute=128,
    block_q_dq=128,
    block_kv_dq=128,
)
_BATCH, _HEADS, _HEAD_DIM = 2, 4, 128


def _qkv(seq_len, head_dim=_HEAD_DIM, batch=_BATCH, heads=_HEADS):
  """Random [B, H, S, D] float32 q, k, v; k is pre-scaled by 1/sqrt(D) like the kernel adapters do."""
  rng = np.random.default_rng(0)
  q, k, v = (rng.standard_normal((batch, heads, seq_len, head_dim), dtype=np.float32) for _ in range(3))
  return q, k * head_dim**-0.5, v


def _reference(q, k, v):
  """NumPy softmax(q k^T) v for [B, H, S, D] inputs (k already scaled), returned as [B, S, H * D]."""
  logits = np.einsum("bhqd,bhkd->bhqk", q.astype(np.float64), k.astype(np.float64))
  probs = np.exp(logits - logits.max(-1, keepdims=True))
  probs /= probs.sum(-1, keepdims=True)
  out = np.einsum("bhqk,bhkd->bhqd", probs, v.astype(np.float64))
  b, h, s, d = out.shape
  return out.transpose(0, 2, 1, 3).reshape(b, s, h * d)


class SelectFlashBlockSizesTest(unittest.TestCase):
  """`common.select_flash_block_sizes` keeps configured self-attention blocks and derives cross-attention ones."""

  def test_self_attention_returns_configured_blocks(self):
    q, k, _ = _qkv(256)
    self.assertIs(common.select_flash_block_sizes(q, k, _BLOCK_SIZES, jnp.float32, "flash"), _BLOCK_SIZES)

  def test_tokamax_requires_fused_backward(self):
    q, k, _ = _qkv(256)
    block_sizes = common.select_flash_block_sizes(q, k, _BLOCK_SIZES, jnp.float32, "tokamax_flash")
    self.assertTrue(block_sizes.use_fused_bwd_kernel)
    self.assertIsNone(block_sizes.block_q_dq)

  def test_cross_attention_derives_kv_blocks_from_kv_length(self):
    q, _, _ = _qkv(512)
    k, _, _ = _qkv(77)
    block_sizes = common.select_flash_block_sizes(q, k, _BLOCK_SIZES, jnp.float32, "flash")
    self.assertEqual(block_sizes.block_q, 128)
    self.assertEqual(block_sizes.block_kv, 77)


class PaddingTest(unittest.TestCase):
  """Sequence/head-dim padding and the segment ids that mask it."""

  def test_pad_data_for_flash(self):
    x = jnp.ones((1, 2, 100, 64))
    padded, kv_size, seq_len = common.pad_data_for_flash(x, heads=2, flash_block_size=128)
    self.assertEqual(padded.shape, (1, 2, 128, 128))
    self.assertEqual((kv_size, seq_len), (64, 100))

  def test_build_padding_segment_ids(self):
    segment_ids = common.build_padding_segment_ids(3, 4, 2, 4, attention_mask=None)
    np.testing.assert_array_equal(segment_ids.q, [1, 1, 1, 0])
    np.testing.assert_array_equal(segment_ids.kv, [1, 1, 0, 0])


class DotProductAttentionTest(parameterized.TestCase):
  """The `dot_product` kernel (runs on CPU) matches the NumPy reference."""

  @parameterized.named_parameters(
      ("split_head_dim", True, False),
      ("heads_in_batch", False, False),
      ("memory_efficient", False, True),
  )
  def test_matches_reference(self, split_head_dim, use_memory_efficient_attention):
    head_dim = 16
    q, k, v = _qkv(64, head_dim=head_dim)

    def flat(x):  # [B, H, S, D] -> [B, S, H * D], the layout the model feeds the kernel
      return jnp.asarray(x.transpose(0, 2, 1, 3).reshape(_BATCH, 64, _HEADS * head_dim))

    out = dot_product_attention.apply_attention_dot(
        flat(q),
        flat(k * head_dim**0.5),  # unscaled k: the kernel applies `scale` itself
        flat(v),
        dtype=jnp.float32,
        heads=_HEADS,
        dim_head=head_dim,
        scale=head_dim**-0.5,
        split_head_dim=split_head_dim,
        float32_qk_product=True,
        use_memory_efficient_attention=use_memory_efficient_attention,
    )
    out = np.asarray(out)
    if use_memory_efficient_attention:
      # This path returns heads folded into the batch, [B * H, S, D], without merging them back.
      out = out.reshape(_BATCH, _HEADS, 64, head_dim).transpose(0, 2, 1, 3).reshape(_BATCH, 64, _HEADS * head_dim)
    np.testing.assert_allclose(out, _reference(q, k, v), rtol=1e-4, atol=1e-4)


def _flash(kernel, kv_spec):
  """Returns `tpu_flash_attention` with `kernel`; `kv_spec` picks whether KV is sequence-sharded or whole."""

  def run(q, k, v, mesh):
    return splash_attention.tpu_flash_attention(
        q,
        k,
        v,
        _HEADS,
        mesh,
        _Q_SPEC,
        kv_spec,
        _BLOCK_SIZES,
        jnp.float32,
        attention_kernel=kernel,
        out_spec=_OUT_SPEC,
    )

  return run


def _ulysses_ring(q, k, v, mesh):
  return ring_attention.ulysses_ring_attention(
      q,
      k,
      v,
      _HEADS,
      mesh,
      _Q_SPEC,
      _KV_SHARDED,
      _BLOCK_SIZES,
      jnp.float32,
      ulysses_shards=2,
      out_spec=_OUT_SPEC,
  )


@pytest.mark.tpu_only
class TpuKernelTest(parameterized.TestCase):
  """The Splash / Tokamax kernels (TPU only) match the reference on a sequence-sharded `context` mesh."""

  def _run(self, fn, context, mesh_style="abstract"):
    """`mesh_style`: "abstract" -- under `jax.set_mesh`, the kernel gets the traced `get_abstract_mesh()` (as from
    `WanModel`); "concrete" -- under `jax.set_mesh`, the `Mesh` itself; "legacy" -- under `with mesh:`."""
    if len(jax.devices()) < context:
      self.skipTest(f"needs {context} devices, found {len(jax.devices())}")
    mesh = jax.sharding.Mesh(np.asarray(jax.devices()[:context]).reshape((1, 1, context, 1)), _MESH_AXES)
    q, k, v = _qkv(512)

    def kernel_mesh():
      return jax.sharding.get_abstract_mesh() if mesh_style == "abstract" else mesh

    with mesh if mesh_style == "legacy" else jax.set_mesh(mesh):
      with jax.default_matmul_precision("float32"):
        out = jax.jit(lambda q, k, v: fn(q, k, v, kernel_mesh()))(q, k, v)
    np.testing.assert_allclose(np.asarray(out), _reference(q, k, v), rtol=2e-3, atol=2e-3)

  @parameterized.named_parameters(("flash", "flash"), ("tokamax_flash", "tokamax_flash"))
  def test_flash(self, kernel):
    self._run(_flash(kernel, _KV_FULL), context=min(4, len(jax.devices())))

  def test_tokamax_ring(self):
    self._run(_flash("tokamax_ring", _KV_SHARDED), context=4)

  @parameterized.parameters("abstract", "concrete", "legacy")
  def test_ulysses_ring(self, mesh_style):
    """2 Ulysses x 2 ring shards on a private (ring, ulysses) mesh; works under every mesh context style."""
    self._run(_ulysses_ring, context=4, mesh_style=mesh_style)


if __name__ == "__main__":
  unittest.main()
