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

"""Unit tests for single-pass gradient clipping with cached global L2 norms."""

import unittest

import jax
import jax.numpy as jnp
import numpy as np

from maxtext.utils import max_utils
from maxtext.utils import maxtext_utils
from maxtext.utils.maxtext_utils import OVERWRITE_WITH_GRADIENT


class GradClipWithNormTest(unittest.TestCase):
  """Verifies parity of apply_gradient_clipping_with_norm across standard and edge cases."""

  def _assert_parity(self, raw_grads, threshold):
    ref_grads = maxtext_utils.apply_gradient_clipping(raw_grads, None, threshold)
    ref_raw_norm = max_utils.l2norm_pytree(raw_grads)
    ref_clipped_norm = max_utils.l2norm_pytree(ref_grads)

    grads, raw_norm, clipped_norm = maxtext_utils.apply_gradient_clipping_with_norm(raw_grads, None, threshold)

    jax.tree_util.tree_map(
        lambda a, b: np.testing.assert_allclose(
            np.asarray(a, dtype=np.float32), np.asarray(b, dtype=np.float32), rtol=1e-5, atol=1e-6
        ),
        grads,
        ref_grads,
    )
    np.testing.assert_allclose(float(raw_norm), float(ref_raw_norm), rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(float(clipped_norm), float(ref_clipped_norm), rtol=1e-5, atol=1e-6)

  def test_clipped_and_unclipped(self):
    grads_large = {"a": jnp.array([3.0, 4.0], dtype=jnp.float32), "b": jnp.array([0.0, 12.0], dtype=jnp.float32)}
    self._assert_parity(grads_large, threshold=1.0)
    self._assert_parity(grads_large, threshold=100.0)

  def test_zero_gradients(self):
    grads_zero = {"a": jnp.zeros((4, 4), dtype=jnp.float32)}
    self._assert_parity(grads_zero, threshold=1.0)

  def test_bfloat16_gradients(self):
    grads_bf16 = {"a": jnp.array([3.0, 4.0], dtype=jnp.bfloat16), "b": jnp.array([1.5, -2.5], dtype=jnp.bfloat16)}
    grads, raw_norm, clipped_norm = maxtext_utils.apply_gradient_clipping_with_norm(grads_bf16, None, 1.0)
    ref_grads = maxtext_utils.apply_gradient_clipping(grads_bf16, None, 1.0)
    self.assertEqual(grads["a"].dtype, jnp.bfloat16)
    self.assertEqual(grads["b"].dtype, jnp.bfloat16)
    jax.tree_util.tree_map(
        lambda a, b: np.testing.assert_allclose(
            np.asarray(a, dtype=np.float32), np.asarray(b, dtype=np.float32), rtol=1e-2, atol=1e-2
        ),
        grads,
        ref_grads,
    )
    np.testing.assert_allclose(float(raw_norm), float(max_utils.l2norm_pytree(grads_bf16)), rtol=1e-5)
    np.testing.assert_allclose(float(clipped_norm), 1.0, rtol=1e-5)

  def test_inf_and_nan_gradients_match_optax_and_return_nan_clipped_norm(self):
    for bad_val in (jnp.inf, jnp.nan):
      grads_bad = {
          "a": jnp.array([bad_val, 1.0], dtype=jnp.float32),
          "b": jnp.array([3.0, 4.0], dtype=jnp.float32),
      }
      ref_grads = maxtext_utils.apply_gradient_clipping(dict(grads_bad), None, 1.0)
      grads, raw_norm, clipped_norm = maxtext_utils.apply_gradient_clipping_with_norm(dict(grads_bad), None, 1.0)
      self.assertFalse(bool(jnp.isfinite(raw_norm)))
      self.assertTrue(bool(jnp.isnan(clipped_norm)))
      for key in ("a", "b"):
        np.testing.assert_array_equal(np.asarray(grads[key]), np.asarray(ref_grads[key]))

  def test_overwrite_with_gradient_preserves_fp8_stats_and_returns_none_norms(self):
    fp8_stats = {"amax": jnp.array([2.5], dtype=jnp.float32)}
    raw_grads = {"w": jnp.array([6.0, 8.0], dtype=jnp.float32), OVERWRITE_WITH_GRADIENT: fp8_stats}
    grads, raw_norm, clipped_norm = maxtext_utils.apply_gradient_clipping_with_norm(raw_grads, None, 1.0)
    self.assertIsNone(raw_norm)
    self.assertIsNone(clipped_norm)
    self.assertIn(OVERWRITE_WITH_GRADIENT, raw_grads)
    self.assertIn(OVERWRITE_WITH_GRADIENT, grads)
    np.testing.assert_array_equal(np.asarray(grads[OVERWRITE_WITH_GRADIENT]["amax"]), np.asarray([2.5], dtype=np.float32))
    np.testing.assert_allclose(np.asarray(grads["w"]), np.asarray([0.6, 0.8], dtype=np.float32), rtol=1e-5)


if __name__ == "__main__":
  unittest.main()
