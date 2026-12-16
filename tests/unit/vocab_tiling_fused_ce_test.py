# Copyright 2026 Google LLC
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

"""Unit tests for fused integer-label masked cross-entropy in vocab tiling."""

import unittest

import jax
import jax.numpy as jnp
import numpy as np

from maxtext.utils import max_utils
from maxtext.utils import vocabulary_tiling


class VocabTilingFusedCeTest(unittest.TestCase):

  def _ref_ce(self, logits, labels, mask, z_loss):
    one_hot = jax.nn.one_hot(labels, logits.shape[-1])
    xent, z = max_utils.cross_entropy_with_logits(logits, one_hot, z_loss=z_loss)
    m = mask.astype(jnp.float32)
    return jnp.sum(xent * m), jnp.sum(z * m)

  def test_fwd_and_bwd_parity_with_and_without_z_loss(self):
    key = jax.random.PRNGKey(0)
    logits = jax.random.normal(key, (4, 12, 32), dtype=jnp.float32)
    labels = jax.random.randint(jax.random.PRNGKey(1), (4, 12), 0, 32)
    mask = (jax.random.uniform(jax.random.PRNGKey(2), (4, 12)) > 0.25).astype(jnp.int32)

    for z_loss in (0.0, 1e-4):
      def fused_fn(lg):
        tot, z = vocabulary_tiling._fused_masked_ce_with_integer_labels(lg, labels, mask, z_loss)
        return tot, z

      def ref_fn(lg):
        tot, z = self._ref_ce(lg, labels, mask, z_loss)
        return tot, z

      (f_tot, f_z), f_grad = jax.value_and_grad(fused_fn, has_aux=True)(logits)
      (r_tot, r_z), r_grad = jax.value_and_grad(ref_fn, has_aux=True)(logits)
      np.testing.assert_allclose(np.asarray(f_tot), np.asarray(r_tot), rtol=1e-5, atol=1e-5)
      np.testing.assert_allclose(np.asarray(f_z), np.asarray(r_z), rtol=1e-5, atol=1e-5)
      np.testing.assert_allclose(np.asarray(f_grad), np.asarray(r_grad), rtol=1e-5, atol=1e-5)

  def test_bf16_logits_preserves_grad_dtype(self):
    logits = jax.random.normal(jax.random.PRNGKey(3), (2, 8, 24), dtype=jnp.bfloat16)
    labels = jax.random.randint(jax.random.PRNGKey(4), (2, 8), 0, 24)
    mask = jnp.ones((2, 8), dtype=jnp.bool_)

    (tot, _), grad = jax.value_and_grad(
        lambda lg: vocabulary_tiling._fused_masked_ce_with_integer_labels(lg, labels, mask, 1e-4),
        has_aux=True,
    )(logits)
    self.assertEqual(tot.dtype, jnp.float32)
    self.assertEqual(grad.dtype, jnp.bfloat16)
    self.assertTrue(bool(jnp.all(jnp.isfinite(grad))))

  def test_out_of_bounds_labels_produce_finite_loss_and_grad_matching_one_hot(self):
    vocab_size = 16
    logits = jax.random.normal(jax.random.PRNGKey(5), (6, vocab_size), dtype=jnp.float32)
    # Include negative ignore indices (-100, -1) and >= vocab_size on masked-out rows.
    labels = jnp.array([1, 2, -100, vocab_size, -1, 3], dtype=jnp.int32)
    mask = jnp.array([1, 1, 0, 0, 0, 1], dtype=jnp.int32)

    (f_tot, f_z), f_grad = jax.value_and_grad(
        lambda lg: vocabulary_tiling._fused_masked_ce_with_integer_labels(lg, labels, mask, 1e-4),
        has_aux=True,
    )(logits)
    (r_tot, r_z), r_grad = jax.value_and_grad(
        lambda lg: self._ref_ce(lg, labels, mask, 1e-4),
        has_aux=True,
    )(logits)

    self.assertTrue(bool(jnp.isfinite(f_tot)))
    self.assertTrue(bool(jnp.isfinite(f_z)))
    self.assertTrue(bool(jnp.all(jnp.isfinite(f_grad))))
    np.testing.assert_allclose(np.asarray(f_tot), np.asarray(r_tot), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(np.asarray(f_z), np.asarray(r_z), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(np.asarray(f_grad), np.asarray(r_grad), rtol=1e-5, atol=1e-5)


if __name__ == "__main__":
  unittest.main()
