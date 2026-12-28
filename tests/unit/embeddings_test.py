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

"""Tests for embeddings.py."""

import math
import sys
import unittest
from flax import nnx
import jax
import jax.numpy as jnp
from jax.sharding import AxisType, Mesh, NamedSharding, PartitionSpec as P
import numpy as np

from maxtext.layers import embeddings
from maxtext.configs import pyconfig
from maxtext.utils import maxtext_utils
from tests.utils.test_helpers import get_test_config_path


class EmbedTest(unittest.TestCase):
  """Tests for Embed."""

  def setUp(self):
    super().setUp()
    self.rngs = nnx.Rngs(params=0)

    config_arguments = {
        "per_device_batch_size": 1.0,
        "run_name": "test",
        "enable_checkpointing": False,
        "max_target_length": 128,
    }
    argv = [sys.argv[0], get_test_config_path()]
    self.cfg = pyconfig.initialize(argv, **config_arguments)

    devices_array = maxtext_utils.create_device_mesh(self.cfg)
    self.mesh = jax.sharding.Mesh(devices_array, self.cfg.mesh_axes)

  def test_basic_call(self):
    num_embeddings = 100
    num_features = 16
    batch_size = 2
    seq_len = 3

    layer = embeddings.Embed(
        num_embeddings=num_embeddings,
        num_features=num_features,
        config=self.cfg,
        mesh=self.mesh,
        rngs=self.rngs,
    )

    inputs = jnp.zeros((batch_size, seq_len), dtype=jnp.int32)
    outputs = layer(inputs)

    self.assertEqual(outputs.shape, (batch_size, seq_len, num_features))

  def test_attend(self):
    num_embeddings = 100
    num_features = 16
    batch_size = 2
    seq_len = 3

    layer = embeddings.Embed(
        num_embeddings=num_embeddings,
        num_features=num_features,
        config=self.cfg,
        mesh=self.mesh,
        rngs=self.rngs,
    )

    query = jnp.ones((batch_size, seq_len, num_features))
    outputs = layer.attend(query)

    self.assertEqual(outputs.shape, (batch_size, seq_len, num_embeddings))

  def test_attend_on_embedding_matches_transposed_dot(self):
    """`attend_on_embedding` contracts over the table's feature axis directly.

    Expressing the transpose as dimension numbers instead of materializing
    `table.T` is what lets the input lookup and the tied output head share one
    bf16 cast under `shard_mode: explicit`. The contraction is the same, so the
    logits match; the tolerance only allows a backend a different accumulation
    order.
    """
    table = jax.random.normal(jax.random.PRNGKey(0), (32, 8))
    for query_shape in ((8,), (3, 8), (2, 3, 8)):
      with self.subTest(query_shape=query_shape):
        query = jax.random.normal(jax.random.PRNGKey(1), query_shape)
        expected = jnp.dot(query, jnp.asarray(table, jnp.bfloat16).T, preferred_element_type=jnp.float32)
        got = embeddings.attend_on_embedding(query, table, jnp.float32, self.cfg)
        self.assertEqual(got.shape, expected.shape)
        np.testing.assert_allclose(got, expected, rtol=1e-5, atol=1e-6)

  def test_attend_on_embedding_weight_gradient_in_table_order(self):
    """The tied head's table gradient comes out in the table's own axis order.

    With `table.T` the gradient is built transposed and handed back through a
    second transpose, which under explicit sharding survives to codegen. The
    gradient itself must be unchanged.
    """
    table = jax.random.normal(jax.random.PRNGKey(0), (32, 8))
    query = jax.random.normal(jax.random.PRNGKey(1), (2, 3, 8))

    def loss(t, attend):
      return jnp.sum(jnp.sin(attend(query, t)))

    got = jax.grad(loss)(table, lambda q, t: embeddings.attend_on_embedding(q, t, jnp.float32, self.cfg))
    expected = jax.grad(loss)(
        table, lambda q, t: jnp.dot(q, jnp.asarray(t, jnp.bfloat16).T, preferred_element_type=jnp.float32)
    )
    self.assertEqual(got.shape, table.shape)
    np.testing.assert_allclose(got, expected, rtol=1e-5, atol=1e-6)

  def test_attend_on_embedding_preserves_float32_table(self):
    """When `config.dtype` is float32, `attend_on_embedding` does not round the table through bfloat16."""
    fp32_cfg = pyconfig.initialize(
        [sys.argv[0], get_test_config_path()],
        run_name="test_fp32",
        enable_checkpointing=False,
        max_target_length=128,
        dtype="float32",
    )
    table = jnp.full((8, 4), 1.0 + 1e-4, dtype=jnp.float32)
    query = jnp.ones((1, 4), dtype=jnp.float32)
    got = embeddings.attend_on_embedding(query, table, jnp.float32, fp32_cfg)
    expected = jnp.dot(query, table.T)
    np.testing.assert_allclose(got, expected, rtol=1e-6, atol=1e-6)
    self.assertFalse(np.allclose(got, jnp.full_like(got, 4.0), atol=1e-5))


class RotaryEmbeddingTest(unittest.TestCase):
  """Tests for RotaryEmbedding."""

  def setUp(self):
    super().setUp()
    self.rngs = nnx.Rngs(params=0)

    config_arguments = {
        "per_device_batch_size": 1.0,
        "run_name": "test",
        "enable_checkpointing": False,
        "max_target_length": 128,
    }
    argv = [sys.argv[0], get_test_config_path()]
    self.cfg = pyconfig.initialize(argv, **config_arguments)

    devices_array = maxtext_utils.create_device_mesh(self.cfg)
    self.mesh = jax.sharding.Mesh(devices_array, self.cfg.mesh_axes)

  def test_basic_call(self):
    layer = embeddings.RotaryEmbedding(
        min_timescale=1,
        max_timescale=10000,
        mesh=self.mesh,
        embedding_dims=4,
        rngs=self.rngs,
    )

    inputs = jnp.ones((1, 2, 1, 4))
    position = jnp.array([[0, 1]])

    outputs = layer(inputs, position=position)

    self.assertEqual(outputs.shape, (1, 2, 1, 4))

    # Snapshot verification
    expected = jnp.array([[[[1.0, 1.0, 1.0, 1.0]], [[-0.300781, 0.988281, 1.38281, 1.00781]]]])
    np.testing.assert_allclose(outputs, expected, atol=1e-5)

  def test_matches_rotate_half_formula(self):
    """The split-half form equals x * cos + rotate_half(x) * sin on the duplicated half-width sin / cos."""
    for dims, dtype, atol in ((8, jnp.float32, 1e-6), (64, jnp.float32, 1e-6), (64, jnp.bfloat16, 2e-2)):
      layer = embeddings.RotaryEmbedding(
          min_timescale=1,
          max_timescale=10000,
          mesh=self.mesh,
          embedding_dims=dims,
          cast_as_fprop_dtype=False,
          rngs=self.rngs,
      )
      inputs = jax.random.normal(jax.random.PRNGKey(dims), (2, 16, 3, dims), dtype)
      position = jnp.broadcast_to(jnp.arange(16)[None, :], (2, 16))

      sinusoid = position[:, :, None, None] / layer.timescale
      sin_half, cos_half = jnp.sin(sinusoid).astype(dtype), jnp.cos(sinusoid).astype(dtype)
      expected = layer.apply_rotary(
          inputs, jnp.concatenate([cos_half, cos_half], axis=-1), jnp.concatenate([sin_half, sin_half], axis=-1)
      )

      outputs = layer(inputs, position=position)
      self.assertEqual(outputs.shape, inputs.shape)
      np.testing.assert_allclose(np.asarray(outputs, np.float32), np.asarray(expected, np.float32), rtol=0, atol=atol)


class LLaMARotaryEmbeddingTest(unittest.TestCase):

  def setUp(self):
    super().setUp()
    self.rngs = nnx.Rngs(params=0)

    config_arguments = {
        "per_device_batch_size": 1.0,
        "run_name": "test",
        "enable_checkpointing": False,
        "max_target_length": 128,
    }
    argv = [sys.argv[0], get_test_config_path()]
    self.cfg = pyconfig.initialize(argv, **config_arguments)

    devices_array = maxtext_utils.create_device_mesh(self.cfg)
    self.mesh = jax.sharding.Mesh(devices_array, self.cfg.mesh_axes)

  def test_basic_call(self):
    layer = embeddings.LLaMARotaryEmbedding(
        min_timescale=1,
        max_timescale=10000,
        mesh=self.mesh,
        embedding_dims=4,
        use_scale=True,
        rngs=self.rngs,
    )
    inputs = jnp.ones((1, 2, 1, 4))
    position = jnp.array([[0, 1]])
    outputs = layer(inputs, position=position)
    self.assertEqual(outputs.shape, (1, 2, 1, 4))

    # Snapshot verification
    expected = jnp.array([[[[1.0, 1.0, 1.0, 1.0]], [[-0.300781, 1.38281, 0.988281, 1.00781]]]])
    np.testing.assert_allclose(outputs, expected, atol=1e-5)


class YarnRotaryEmbeddingTest(unittest.TestCase):

  def setUp(self):
    super().setUp()
    self.rngs = nnx.Rngs(params=0)

    config_arguments = {
        "per_device_batch_size": 1.0,
        "run_name": "test",
        "enable_checkpointing": False,
        "max_target_length": 128,
    }
    argv = [sys.argv[0], get_test_config_path()]
    self.cfg = pyconfig.initialize(argv, **config_arguments)

    devices_array = maxtext_utils.create_device_mesh(self.cfg)
    self.mesh = jax.sharding.Mesh(devices_array, self.cfg.mesh_axes)

  def test_basic_call(self):
    layer = embeddings.YarnRotaryEmbedding(
        embedding_dims=4,
        mesh=self.mesh,
        max_position_embeddings=16384,
        original_max_position_embeddings=4096,
        rngs=self.rngs,
    )
    inputs = jnp.ones((1, 2, 1, 4))
    position = jnp.array([[0, 1]])
    outputs = layer(inputs, position=position)
    self.assertEqual(outputs.shape, (1, 2, 1, 4))

    # Snapshot verification
    expected = jnp.array([[[[1.0, 1.0, 1.0, 1.0]], [[-0.300781, 0.996094, 1.38281, 1.00781]]]])
    np.testing.assert_allclose(outputs, expected, atol=1e-5)

  def test_pairwise_call(self):
    layer = embeddings.YarnRotaryEmbedding(
        embedding_dims=4,
        mesh=self.mesh,
        max_position_embeddings=16384,
        original_max_position_embeddings=4096,
        interleave=True,
        pairwise=True,
        rngs=self.rngs,
    )
    inputs = jnp.ones((1, 2, 1, 4))
    position = jnp.array([[0, 1]])
    outputs = layer(inputs, position=position)
    self.assertEqual(outputs.shape, (1, 2, 1, 4))

    # Compare against default implementation (pairwise=False, interleave=True)
    default_layer = embeddings.YarnRotaryEmbedding(
        embedding_dims=4,
        mesh=self.mesh,
        max_position_embeddings=16384,
        original_max_position_embeddings=4096,
        interleave=True,
        pairwise=False,
        rngs=self.rngs,
    )
    default_outputs = default_layer(inputs, position=position)
    # Default YaRN RoPE returns concatenated layout [real0, real1, imag0, imag1];
    # pairwise=True returns interleaved layout [real0, imag0, real1, imag1].
    # Convert default concatenated layout to interleaved layout for comparison.
    expected_interleaved = jnp.stack([default_outputs[..., :2], default_outputs[..., 2:]], axis=-1).reshape(
        default_outputs.shape
    )
    np.testing.assert_allclose(outputs, expected_interleaved, atol=1e-5)

  def test_pairwise_requires_interleave(self):
    with self.assertRaises(ValueError):
      embeddings.YarnRotaryEmbedding(
          embedding_dims=4,
          mesh=self.mesh,
          max_position_embeddings=16384,
          original_max_position_embeddings=4096,
          interleave=False,
          pairwise=True,
          rngs=self.rngs,
      )

  def test_dot_pairwise_requires_pairwise(self):
    with self.assertRaises(ValueError):
      embeddings.YarnRotaryEmbedding(
          embedding_dims=4,
          mesh=self.mesh,
          max_position_embeddings=16384,
          original_max_position_embeddings=4096,
          interleave=True,
          pairwise=False,
          dot_pairwise=True,
          rngs=self.rngs,
      )

  def test_direct_position_freqs_and_dot_pairwise_parity(self):
    rng = jax.random.PRNGKey(42)
    inputs = jax.random.normal(rng, (2, 8, 4, 64), dtype=jnp.bfloat16)
    position = jnp.broadcast_to(jnp.arange(8, dtype=jnp.int32)[None, :], (2, 8))
    cotangent = jax.random.normal(jax.random.PRNGKey(7), inputs.shape, dtype=jnp.bfloat16)

    ref_layer = embeddings.YarnRotaryEmbedding(
        embedding_dims=64,
        mesh=self.mesh,
        max_position_embeddings=16384,
        original_max_position_embeddings=4096,
        interleave=True,
        pairwise=True,
        fprop_dtype=jnp.bfloat16,
        rngs=self.rngs,
    )
    ref_out, ref_vjp = jax.vjp(lambda x: ref_layer(x, position=position), inputs)
    (ref_grad,) = ref_vjp(cotangent)

    for direct_freqs, dot_pw in ((True, False), (False, True), (True, True)):
      layer = embeddings.YarnRotaryEmbedding(
          embedding_dims=64,
          mesh=self.mesh,
          max_position_embeddings=16384,
          original_max_position_embeddings=4096,
          interleave=True,
          pairwise=True,
          direct_position_freqs=direct_freqs,
          dot_pairwise=dot_pw,
          fprop_dtype=jnp.bfloat16,
          rngs=self.rngs,
      )
      out, vjp_fn = jax.vjp(lambda x, l=layer: l(x, position=position), inputs)
      (grad,) = vjp_fn(cotangent)
      np.testing.assert_allclose(
          np.asarray(out, dtype=np.float32),
          np.asarray(ref_out, dtype=np.float32),
          rtol=1e-2,
          atol=1e-2,
      )
      np.testing.assert_allclose(
          np.asarray(grad, dtype=np.float32),
          np.asarray(ref_grad, dtype=np.float32),
          rtol=1e-2,
          atol=1e-2,
      )

  def test_direct_position_freqs_non_pairwise_parity(self):
    inputs = jax.random.normal(jax.random.PRNGKey(42), (2, 8, 4, 64), dtype=jnp.float32)
    position = jnp.broadcast_to(jnp.arange(8, dtype=jnp.int32)[None, :], (2, 8))
    for interleave in (True, False):
      outs = []
      for direct_freqs in (False, True):
        layer = embeddings.YarnRotaryEmbedding(
            embedding_dims=64,
            mesh=self.mesh,
            max_position_embeddings=16384,
            original_max_position_embeddings=4096,
            interleave=interleave,
            direct_position_freqs=direct_freqs,
            fprop_dtype=jnp.float32,
            rngs=self.rngs,
        )
        outs.append(layer(inputs, position=position))
      np.testing.assert_allclose(outs[1], outs[0], rtol=1e-5, atol=1e-5)

  def test_non_interleaved_call(self):
    layer = embeddings.YarnRotaryEmbedding(
        embedding_dims=4,
        mesh=self.mesh,
        max_position_embeddings=16384,
        original_max_position_embeddings=4096,
        interleave=False,
        rngs=self.rngs,
    )
    inputs = jnp.ones((1, 2, 1, 4))
    position = jnp.array([[0, 1]])
    outputs = layer(inputs, position=position)
    self.assertEqual(outputs.shape, (1, 2, 1, 4))

    # Compare against default implementation (interleave=True)
    default_layer = embeddings.YarnRotaryEmbedding(
        embedding_dims=4,
        mesh=self.mesh,
        max_position_embeddings=16384,
        original_max_position_embeddings=4096,
        interleave=True,
        rngs=self.rngs,
    )
    default_outputs = default_layer(inputs, position=position)
    # For all-ones input, the output of non-interleaved RoPE matches interleaved RoPE
    np.testing.assert_allclose(outputs, default_outputs, atol=1e-5)

  def test_explicit_shard_mode_call(self):
    layer = embeddings.YarnRotaryEmbedding(
        embedding_dims=4,
        mesh=self.mesh,
        max_position_embeddings=16384,
        original_max_position_embeddings=4096,
        shard_mode=maxtext_utils.ShardMode.EXPLICIT,
        rngs=self.rngs,
    )
    inputs = jnp.ones((1, 2, 1, 4))
    position = jnp.array([[0, 1]])
    outputs = layer(inputs, position=position)
    self.assertEqual(outputs.shape, (1, 2, 1, 4))

    # Compare against default shard_mode (AUTO) implementation
    default_layer = embeddings.YarnRotaryEmbedding(
        embedding_dims=4,
        mesh=self.mesh,
        max_position_embeddings=16384,
        original_max_position_embeddings=4096,
        rngs=self.rngs,
    )
    default_outputs = default_layer(inputs, position=position)
    np.testing.assert_allclose(outputs, default_outputs, atol=1e-5)

  def test_direct_position_freqs_matches_indexing_the_table(self):
    """`direct_position_freqs` computes the rows the table lookup would read, bit for bit.

    Row `p` of `freqs_cis` is `exp(1j * p * inv_freqs)`, so for every in-range position
    the direct computation and the table lookup agree exactly — `arange(max_position_embeddings)[p]`
    is exactly `float(p)` for every representable position — on every rotation path.
    """
    inputs = jax.random.normal(jax.random.PRNGKey(0), (1, 128, 2, 64), dtype=jnp.float32)
    for interleave, pairwise in ((True, False), (False, False), (True, True)):
      table_layer, direct_layer = (
          embeddings.YarnRotaryEmbedding(
              embedding_dims=64,
              mesh=self.mesh,
              max_position_embeddings=163840,
              original_max_position_embeddings=4096,
              interleave=interleave,
              pairwise=pairwise,
              direct_position_freqs=direct,
              fprop_dtype=jnp.float32,
              rngs=self.rngs,
          )
          for direct in (False, True)
      )
      self.assertEqual(table_layer.freqs_cis.shape, (163840, 32))
      # Sample the bottom, the middle and the very top of the table.
      for lo in (0, 4096, 163840 - 128):
        with self.subTest(interleave=interleave, pairwise=pairwise, lo=lo):
          position = jnp.arange(lo, lo + 128, dtype=jnp.int32)[jnp.newaxis, :]
          np.testing.assert_array_equal(direct_layer(inputs, position=position), table_layer(inputs, position=position))

  def test_pairwise_explicit_shard_mode_call(self):
    layer = embeddings.YarnRotaryEmbedding(
        embedding_dims=4,
        mesh=self.mesh,
        max_position_embeddings=16384,
        original_max_position_embeddings=4096,
        interleave=True,
        pairwise=True,
        shard_mode=maxtext_utils.ShardMode.EXPLICIT,
        rngs=self.rngs,
    )
    inputs = jnp.ones((1, 2, 1, 4))
    position = jnp.array([[0, 1]])
    outputs = layer(inputs, position=position)
    self.assertEqual(outputs.shape, (1, 2, 1, 4))

    # Compare against default implementation (pairwise=False, interleave=True)
    default_layer = embeddings.YarnRotaryEmbedding(
        embedding_dims=4,
        mesh=self.mesh,
        max_position_embeddings=16384,
        original_max_position_embeddings=4096,
        interleave=True,
        pairwise=False,
        shard_mode=maxtext_utils.ShardMode.EXPLICIT,
        rngs=self.rngs,
    )
    default_outputs = default_layer(inputs, position=position)
    # Convert default concatenated layout to interleaved layout for comparison
    expected_interleaved = jnp.stack([default_outputs[..., :2], default_outputs[..., 2:]], axis=-1).reshape(
        default_outputs.shape
    )
    np.testing.assert_allclose(outputs, expected_interleaved, atol=1e-5)

  @staticmethod
  def _reference_complex_yarn_rope(layer, inputs, position):
    """Reference complex RoPE matching pre-rewrite YarnRotaryEmbedding semantics."""
    b, s, n, h = inputs.shape
    half_dim = h // 2
    if layer.direct_position_freqs:
      angles = position.astype(jnp.float32)[:, :, None, None] * layer.inv_freqs[None, None, None, :]
      freqs = jax.lax.complex(jnp.cos(angles), jnp.sin(angles))
    else:
      freqs = layer.freqs_cis.at[position].get()[:, :, None, :]

    if layer.interleave:
      inputs_reshaped = inputs.reshape(b, s, n, half_dim, 2)
      first_half, second_half = inputs_reshaped[..., 0], inputs_reshaped[..., 1]
    else:
      first_half, second_half = jnp.split(inputs, 2, axis=-1)

    rotated = jnp.multiply(first_half + 1j * second_half, freqs)
    if layer.pairwise:
      output = jnp.stack([jnp.real(rotated), jnp.imag(rotated)], axis=-1).reshape(b, s, n, h)
    else:
      output = jnp.concatenate([jnp.real(rotated), jnp.imag(rotated)], axis=-1)

    if layer.attention_scaling:
      scaling = 1.0 if layer.rope_factor <= 1 else (0.1 * math.log(layer.rope_factor) + 1.0)
      output = output * scaling
    if layer.cast_as_fprop_dtype:
      output = output.astype(layer.fprop_dtype)
    return output

  def test_interleave_non_pairwise_bfloat16_fwd_and_vjp_parity(self):
    inputs_bf16 = jax.random.normal(jax.random.PRNGKey(11), (2, 8, 4, 64), dtype=jnp.bfloat16)
    cotangent_bf16 = jax.random.normal(jax.random.PRNGKey(29), inputs_bf16.shape, dtype=jnp.bfloat16)
    position = jnp.array(
        [[0, 1, 5, 17, 100, 3, 42, 7], [10, 2, 0, 99, 8, 63, 4, 1]],
        dtype=jnp.int32,
    )

    for dtype, direct_freqs, attention_scaling, cast_as_fprop in (
        (jnp.bfloat16, False, False, True),
        (jnp.bfloat16, True, False, True),
        (jnp.bfloat16, False, True, True),
        (jnp.bfloat16, False, False, False),
        (jnp.float32, False, False, True),
        (jnp.float32, True, True, True),
    ):
      inputs = inputs_bf16.astype(dtype)
      out_dtype = dtype if cast_as_fprop else jnp.float32
      cotangent = cotangent_bf16.astype(out_dtype)
      with self.subTest(
          dtype=dtype,
          direct_position_freqs=direct_freqs,
          attention_scaling=attention_scaling,
          cast_as_fprop_dtype=cast_as_fprop,
      ):
        layer = embeddings.YarnRotaryEmbedding(
            embedding_dims=64,
            mesh=self.mesh,
            max_position_embeddings=256,
            original_max_position_embeddings=64,
            interleave=True,
            pairwise=False,
            attention_scaling=attention_scaling,
            direct_position_freqs=direct_freqs,
            cast_as_fprop_dtype=cast_as_fprop,
            fprop_dtype=dtype,
            rngs=self.rngs,
        )

        @jax.jit
        def _run(x, ct, l=layer):
          out, vjp_fn = jax.vjp(lambda inp: l(inp, position=position), x)
          (grad,) = vjp_fn(ct)
          ref_out, ref_vjp = jax.vjp(lambda inp: self._reference_complex_yarn_rope(l, inp, position), x)
          (ref_grad,) = ref_vjp(ct)
          return out, grad, ref_out, ref_grad

        out, grad, ref_out, ref_grad = _run(inputs, cotangent)
        np.testing.assert_allclose(
            np.asarray(out, dtype=np.float32),
            np.asarray(ref_out, dtype=np.float32),
            rtol=1e-5,
            atol=1e-5,
        )
        np.testing.assert_allclose(
            np.asarray(grad, dtype=np.float32),
            np.asarray(ref_grad, dtype=np.float32),
            rtol=1e-5,
            atol=1e-5,
        )

    # Regression for bfloat16 backward double-rounding: choose large near-cancelling cotangents
    # (g_real * cos ~= -g_imag * sin) where rounding each rotated term to bf16 before summing
    # introduces ~0.5 error, whereas float32 accumulation before a single cast matches exact RoPE.
    cancel_layer = embeddings.YarnRotaryEmbedding(
        embedding_dims=64,
        mesh=self.mesh,
        max_position_embeddings=256,
        original_max_position_embeddings=64,
        interleave=True,
        pairwise=False,
        fprop_dtype=jnp.bfloat16,
        rngs=self.rngs,
    )
    angles = position.astype(jnp.float32)[:, :, None, None] * cancel_layer.inv_freqs[None, None, None, :]
    g_real = (128.0 * jnp.sin(angles) + 0.5).astype(jnp.bfloat16)
    g_imag = (-128.0 * jnp.cos(angles)).astype(jnp.bfloat16)
    cancel_ct = jnp.broadcast_to(jnp.concatenate([g_real, g_imag], axis=-1), inputs_bf16.shape)

    @jax.jit
    def _run_cancel(x, ct):
      _, vjp_fn = jax.vjp(lambda inp: cancel_layer(inp, position=position), x)
      (grad,) = vjp_fn(ct)
      _, ref_vjp = jax.vjp(lambda inp: self._reference_complex_yarn_rope(cancel_layer, inp, position), x)
      (ref_grad,) = ref_vjp(ct)
      return grad, ref_grad

    cancel_grad, ref_cancel_grad = _run_cancel(inputs_bf16, cancel_ct)
    np.testing.assert_allclose(
        np.asarray(cancel_grad, dtype=np.float32),
        np.asarray(ref_cancel_grad, dtype=np.float32),
        rtol=1e-5,
        atol=1e-5,
    )

    # Verify forward and VJP compose cleanly under jax.vmap (as in pipeline stages).
    vmap_inputs = jnp.stack([inputs_bf16, -inputs_bf16], axis=0)
    vmap_pos = jnp.stack([position, position + 1], axis=0)
    vmap_ct = jnp.stack([cotangent_bf16, cotangent_bf16], axis=0)

    @jax.jit
    def _run_vmap(xs, ps, cts):
      def _stage(x, p):
        return cancel_layer(x, position=p)

      def _ref_stage(x, p):
        return self._reference_complex_yarn_rope(cancel_layer, x, p)

      out, vjp_fn = jax.vjp(jax.vmap(_stage), xs, ps)
      grad_x, _ = vjp_fn(cts)
      ref_out, ref_vjp = jax.vjp(jax.vmap(_ref_stage), xs, ps)
      ref_grad_x, _ = ref_vjp(cts)
      return out, grad_x, ref_out, ref_grad_x

    vmap_out, vmap_grad, ref_vmap_out, ref_vmap_grad = _run_vmap(vmap_inputs, vmap_pos, vmap_ct)
    np.testing.assert_allclose(
        np.asarray(vmap_out, dtype=np.float32),
        np.asarray(ref_vmap_out, dtype=np.float32),
        rtol=1e-5,
        atol=1e-5,
    )
    np.testing.assert_allclose(
        np.asarray(vmap_grad, dtype=np.float32),
        np.asarray(ref_vmap_grad, dtype=np.float32),
        rtol=1e-5,
        atol=1e-5,
    )

  def test_position_clamping_parity_with_freqs_cis_gather(self):
    inputs = jax.random.normal(jax.random.PRNGKey(13), (2, 10, 2, 8), dtype=jnp.float32)
    position = jnp.array(
        [
            [-100, -17, -16, -5, -1, 0, 1, 15, 16, 1000],
            [-32, -16, -8, -1, 0, 7, 15, 16, 17, 500],
        ],
        dtype=jnp.int32,
    )

    for interleave, pairwise, dot_pairwise in (
        (True, False, False),
        (False, False, False),
        (True, True, False),
        (True, True, True),
    ):
      with self.subTest(interleave=interleave, pairwise=pairwise, dot_pairwise=dot_pairwise):
        layer = embeddings.YarnRotaryEmbedding(
            embedding_dims=8,
            mesh=self.mesh,
            max_position_embeddings=16,
            original_max_position_embeddings=8,
            interleave=interleave,
            pairwise=pairwise,
            dot_pairwise=dot_pairwise,
            direct_position_freqs=False,
            fprop_dtype=jnp.float32,
            rngs=self.rngs,
        )
        got = jax.jit(lambda x, pos, l=layer: l(x, position=pos))(inputs, position)
        want = jax.jit(lambda x, pos, l=layer: self._reference_complex_yarn_rope(l, x, pos))(inputs, position)
        np.testing.assert_allclose(np.asarray(got), np.asarray(want), rtol=1e-5, atol=1e-5)

    # Negative control: direct_position_freqs=True does not clamp out-of-range positions.
    direct_layer = embeddings.YarnRotaryEmbedding(
        embedding_dims=8,
        mesh=self.mesh,
        max_position_embeddings=16,
        original_max_position_embeddings=8,
        interleave=True,
        pairwise=False,
        direct_position_freqs=True,
        fprop_dtype=jnp.float32,
        rngs=self.rngs,
    )
    clamped_layer = embeddings.YarnRotaryEmbedding(
        embedding_dims=8,
        mesh=self.mesh,
        max_position_embeddings=16,
        original_max_position_embeddings=8,
        interleave=True,
        pairwise=False,
        direct_position_freqs=False,
        fprop_dtype=jnp.float32,
        rngs=self.rngs,
    )
    oob_pos = jnp.array([[16, 100, -1, -20], [17, 25, 0, 15]], dtype=jnp.int32)
    oob_inputs = inputs[:, :4, :, :]
    self.assertFalse(
        np.allclose(
            np.asarray(direct_layer(oob_inputs, position=oob_pos)),
            np.asarray(clamped_layer(oob_inputs, position=oob_pos)),
            atol=1e-3,
        )
    )

  def test_explicit_mesh_mismatched_position_sharding(self):
    if len(jax.devices()) < 4:
      self.skipTest("Requires at least 4 JAX devices for 2D explicit mesh.")

    explicit_mesh = Mesh(
        np.array(jax.devices()[:4]).reshape(2, 2),
        ("data", "tensor"),
        axis_types=(AxisType.Explicit, AxisType.Explicit),
    )
    raw_inputs = jax.random.normal(jax.random.PRNGKey(31), (4, 8, 4, 16), dtype=jnp.bfloat16)
    raw_cotangent = jax.random.normal(jax.random.PRNGKey(37), raw_inputs.shape, dtype=jnp.bfloat16)
    raw_pos_full = jnp.broadcast_to(jnp.arange(8, dtype=jnp.int32)[None, :], (4, 8))
    raw_pos_bcast = jnp.arange(8, dtype=jnp.int32)[None, :]

    # Cover activation_norm_length vs activation_length mismatch (axis 1) across all rotation paths,
    # plus reverse mismatch, broadcast batch dim, and position=None on the rewritten path.
    in_head = P("data", None, "tensor", None)
    in_seq = P("data", "tensor", None, None)
    pos_seq = P("data", "tensor")
    test_cases = (
        ("pos_seq_sharded_interleave", in_head, pos_seq, raw_pos_full, True, False, False, False),
        ("pos_seq_sharded_interleave_direct", in_head, pos_seq, raw_pos_full, True, False, False, True),
        ("pos_seq_sharded_non_interleave", in_head, pos_seq, raw_pos_full, False, False, False, False),
        ("pos_seq_sharded_pairwise", in_head, pos_seq, raw_pos_full, True, True, False, False),
        ("pos_seq_sharded_dot_pairwise", in_head, pos_seq, raw_pos_full, True, True, True, False),
        ("pos_seq_unsharded_inputs_seq_sharded", in_seq, P("data", None), raw_pos_full, True, False, False, False),
        ("pos_broadcast_batch_dim", in_seq, P(None, None), raw_pos_bcast, True, False, False, False),
        ("pos_none_inputs_seq_sharded", in_seq, None, None, True, False, False, False),
    )

    ref_cache = {}
    for case_name, in_spec, pos_spec, raw_pos, interleave, pairwise, dot_pairwise, direct_freqs in test_cases:
      with self.subTest(case=case_name):
        ref_key = (interleave, pairwise, dot_pairwise, direct_freqs)
        if ref_key not in ref_cache:
          auto_layer = embeddings.YarnRotaryEmbedding(
              embedding_dims=16,
              mesh=self.mesh,
              max_position_embeddings=64,
              original_max_position_embeddings=32,
              interleave=interleave,
              pairwise=pairwise,
              dot_pairwise=dot_pairwise,
              direct_position_freqs=direct_freqs,
              fprop_dtype=jnp.bfloat16,
              shard_mode=maxtext_utils.ShardMode.AUTO,
              rngs=self.rngs,
          )

          @jax.jit
          def _run_auto(x, pos, ct, l=auto_layer):
            out, vjp_fn = jax.vjp(lambda inp: l(inp, position=pos), x)
            (grad,) = vjp_fn(ct)
            return out, grad

          ref_cache[ref_key] = _run_auto(raw_inputs, raw_pos_full, raw_cotangent)
        ref_out, ref_grad = ref_cache[ref_key]

        explicit_layer = embeddings.YarnRotaryEmbedding(
            embedding_dims=16,
            mesh=explicit_mesh,
            max_position_embeddings=64,
            original_max_position_embeddings=32,
            interleave=interleave,
            pairwise=pairwise,
            dot_pairwise=dot_pairwise,
            direct_position_freqs=direct_freqs,
            fprop_dtype=jnp.bfloat16,
            shard_mode=maxtext_utils.ShardMode.EXPLICIT,
            rngs=self.rngs,
        )
        in_sharding = NamedSharding(explicit_mesh, in_spec)
        sharded_inputs = jax.device_put(raw_inputs, in_sharding)
        sharded_cotangent = jax.device_put(raw_cotangent, in_sharding)
        sharded_pos = None if raw_pos is None else jax.device_put(raw_pos, NamedSharding(explicit_mesh, pos_spec))

        @jax.jit
        def _run_explicit(x, pos, ct, l=explicit_layer):
          out, vjp_fn = jax.vjp(lambda inp: l(inp, position=pos), x)
          (grad,) = vjp_fn(ct)
          return out, grad

        with jax.set_mesh(explicit_mesh):
          out, grad = _run_explicit(sharded_inputs, sharded_pos, sharded_cotangent)

        self.assertEqual(out.sharding.spec, in_spec)
        self.assertEqual(grad.sharding.spec, in_spec)
        np.testing.assert_allclose(
            np.asarray(out, dtype=np.float32),
            np.asarray(ref_out, dtype=np.float32),
            rtol=1e-2,
            atol=1e-2,
        )
        np.testing.assert_allclose(
            np.asarray(grad, dtype=np.float32),
            np.asarray(ref_grad, dtype=np.float32),
            rtol=1e-2,
            atol=1e-2,
        )


if __name__ == "__main__":
  unittest.main()
