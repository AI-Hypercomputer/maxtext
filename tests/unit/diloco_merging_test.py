# Copyright 2023-2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Unit tests for DiLoCo parameter merging and learner interpolation utilities."""

import itertools

from absl.testing import absltest
from absl.testing import parameterized
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from maxtext.trainers.diloco.utils import fragment_transfer
from maxtext.trainers.diloco.utils import merging

pytestmark = [pytest.mark.tpu_only]


def _sample_tree(seed: int, dtype=jnp.float32) -> dict[str, jax.Array | dict[str, jax.Array]]:
  rng = np.random.default_rng(seed)
  return {
      "kernel": jnp.asarray(rng.normal(size=(4, 6)), dtype=dtype),
      "bias": jnp.asarray(rng.normal(size=(6,)), dtype=dtype),
      "nested": {"scale": jnp.asarray(rng.normal(size=()), dtype=dtype)},
  }


class LerpTest(parameterized.TestCase):

  def test_permutation_invariance(self):
    params = [_sample_tree(i) for i in range(4)]
    weights = [0.5, 1.5, 2.0, 0.25]
    baseline = merging.lerp(params, weights)
    for perm in itertools.permutations(range(len(params))):
      permuted_params = [params[i] for i in perm]
      permuted_weights = [weights[i] for i in perm]
      actual = merging.lerp(permuted_params, permuted_weights)
      jax.tree.map(lambda a, b: np.testing.assert_allclose(a, b, rtol=1e-6, atol=1e-6), actual, baseline)

  def test_idempotence(self):
    tree = _sample_tree(0)
    weights = [0.2, 3.7, 1.1]
    merged = merging.lerp([tree, tree, tree], weights)
    jax.tree.map(lambda a, b: np.testing.assert_allclose(a, b, rtol=1e-6, atol=1e-6), merged, tree)

  @parameterized.parameters(
      ([0.0, 0.0],),
      ([-1.0, 1.0],),
      ([-2.0, -0.5],),
  )
  def test_non_positive_weight_sum_raises(self, bad_weights):
    params = [_sample_tree(0), _sample_tree(1)]
    with self.assertRaisesRegex(ValueError, "positive sum of weights"):
      merging.lerp(params, bad_weights)
    with self.assertRaisesRegex(ValueError, "positive sum of weights"):
      merging.lerp(params, jnp.asarray(bad_weights))

  def test_empty_and_mismatched_lengths_raise(self):
    tree = _sample_tree(0)
    with self.assertRaisesRegex(ValueError, "at least one parameter tree"):
      merging.lerp([], [])
    with self.assertRaisesRegex(ValueError, "lengths must match"):
      merging.lerp([tree, tree], [1.0])
    with self.assertRaisesRegex(ValueError, "1-D weights"):
      merging.lerp([tree, tree], jnp.ones((2, 1)))

  def test_jit_parity(self):
    params = [_sample_tree(i) for i in range(3)]
    weights = jnp.asarray([1.0, 2.5, 0.5], dtype=jnp.float32)
    eager = merging.lerp(params, weights)
    jitted = jax.jit(merging.lerp)(params, weights)
    jax.tree.map(lambda a, b: np.testing.assert_allclose(a, b, rtol=1e-6, atol=1e-6), jitted, eager)


class DecoupledLerpTest(parameterized.TestCase):

  def test_colinear_positive_updates_match_lerp(self):
    base = _sample_tree(42)
    scales = [0.5, 2.0, 3.5]
    weights = [0.4, 1.2, 0.9]
    params = [jax.tree.map(lambda x, s=s: s * x, base) for s in scales]
    expected = merging.lerp(params, weights)
    actual = merging.decoupled_lerp(params, weights, eps=1e-8)
    jax.tree.map(lambda a, b: np.testing.assert_allclose(a, b, rtol=1e-5, atol=1e-5), actual, expected)

  def test_separates_norm_and_direction_on_non_colinear_vectors(self):
    p0 = {"v": jnp.asarray([3.0, 0.0], dtype=jnp.float32)}
    p1 = {"v": jnp.asarray([0.0, 5.0], dtype=jnp.float32)}
    weights = [1.0, 1.0]
    merged = merging.decoupled_lerp([p0, p1], weights, eps=1e-8)
    # Average magnitude is (3 + 5) / 2 = 4; normalized average direction is [1/sqrt(2), 1/sqrt(2)].
    expected_norm = 4.0
    expected_vec = np.asarray([expected_norm / np.sqrt(2.0), expected_norm / np.sqrt(2.0)], dtype=np.float32)
    np.testing.assert_allclose(merged["v"], expected_vec, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(np.linalg.norm(merged["v"]), expected_norm, rtol=1e-6, atol=1e-6)

  def test_eps_clamping_on_zero_vectors(self):
    zeros = {"w": jnp.zeros((4, 6), dtype=jnp.float32)}
    merged = merging.decoupled_lerp([zeros, zeros], [1.0, 2.0], eps=1e-6)
    np.testing.assert_array_equal(merged["w"], np.zeros((4, 6), dtype=np.float32))
    self.assertTrue(bool(jnp.all(jnp.isfinite(merged["w"]))))

  def test_invalid_inputs_raise(self):
    tree = _sample_tree(0)
    with self.assertRaisesRegex(ValueError, "positive sum of weights"):
      merging.decoupled_lerp([tree, tree], [0.0, 0.0])
    with self.assertRaisesRegex(ValueError, "lengths must match"):
      merging.decoupled_lerp([tree, tree], [1.0, 2.0, 3.0])
    with self.assertRaisesRegex(ValueError, "positive eps"):
      merging.decoupled_lerp([tree, tree], [1.0, 1.0], eps=0.0)

  def test_jit_parity(self):
    params = [_sample_tree(i) for i in range(3)]
    weights = jnp.asarray([0.7, 1.3, 2.0], dtype=jnp.float32)
    eager = merging.decoupled_lerp(params, weights, eps=1e-8)
    jitted = jax.jit(merging.decoupled_lerp)(params, weights, eps=1e-8)
    jax.tree.map(lambda a, b: np.testing.assert_allclose(a, b, rtol=1e-6, atol=1e-6), jitted, eager)


class InterpolateToLearnerTest(parameterized.TestCase):

  def test_boundary_values_and_opt_state_identity(self):
    inner = _sample_tree(0)
    synced = _sample_tree(1)
    opt_state = {"mu": _sample_tree(2), "step": jnp.asarray(17, dtype=jnp.int32)}

    params_zero, opt_zero = merging.interpolate_to_learner(inner, opt_state, synced, alpha=0.0)
    self.assertIs(opt_zero, opt_state)
    jax.tree.map(lambda a, b: np.testing.assert_allclose(a, b, rtol=1e-6, atol=1e-6), params_zero, synced)

    params_one, opt_one = merging.interpolate_to_learner(inner, opt_state, synced, alpha=1.0)
    self.assertIs(opt_one, opt_state)
    jax.tree.map(lambda a, b: np.testing.assert_allclose(a, b, rtol=1e-6, atol=1e-6), params_one, inner)

  @parameterized.parameters(0.0, 0.25, 0.5, 0.75, 1.0)
  def test_convex_bounds_and_formula(self, alpha):
    inner = _sample_tree(3)
    synced = _sample_tree(4)
    opt_state = {"nu": _sample_tree(5)}
    blended, returned_opt = merging.interpolate_to_learner(inner, opt_state, synced, alpha=alpha)
    self.assertIs(returned_opt, opt_state)

    def _check_leaf(b, i, s):
      expected = alpha * np.asarray(i) + (1.0 - alpha) * np.asarray(s)
      np.testing.assert_allclose(b, expected, rtol=1e-6, atol=1e-6)
      lo = np.minimum(np.asarray(i), np.asarray(s)) - 1e-6
      hi = np.maximum(np.asarray(i), np.asarray(s)) + 1e-6
      self.assertTrue(bool(np.all(np.asarray(b) >= lo)))
      self.assertTrue(bool(np.all(np.asarray(b) <= hi)))

    jax.tree.map(_check_leaf, blended, inner, synced)

  def test_jit_parity_and_opt_state_unchanged(self):
    inner = _sample_tree(6)
    synced = _sample_tree(7)
    opt_state = {"mu": _sample_tree(8)}
    eager_params, eager_opt = merging.interpolate_to_learner(inner, opt_state, synced, alpha=0.25)
    jitted_params, jitted_opt = jax.jit(merging.interpolate_to_learner)(
        inner, opt_state, synced, jnp.asarray(0.25, dtype=jnp.float32)
    )
    jax.tree.map(lambda a, b: np.testing.assert_allclose(a, b, rtol=1e-6, atol=1e-6), jitted_params, eager_params)
    jax.tree.map(np.testing.assert_array_equal, jitted_opt, eager_opt)
    jax.tree.map(np.testing.assert_array_equal, jitted_opt, opt_state)


class OuterNesterovParityTest(parameterized.TestCase):

  @parameterized.parameters(
      (2, 1.0),
      (2, 3.5),
      (3, 0.25),
  )
  def test_uniform_lerp_outer_nesterov_matches_fragment_transfer(self, num_replicas, uniform_weight):
    lr, momentum = 0.7, 0.9
    rng = np.random.default_rng(123)
    outer = {
        "a": jnp.asarray(rng.normal(size=(4, 6)), dtype=jnp.float32),
        "b": jnp.asarray(rng.normal(size=(8,)), dtype=jnp.float32),
    }
    trace = jax.tree.map(lambda x: jnp.asarray(0.1 * rng.normal(size=x.shape), dtype=jnp.float32), outer)
    learners = [
        jax.tree.map(lambda x: x + jnp.asarray(0.05 * rng.normal(size=x.shape), dtype=jnp.float32), outer)
        for _ in range(num_replicas)
    ]

    # Reference path: fragment_transfer.nesterov_outer_step (donates trace, so pass a copy).
    ref_outer, ref_trace = fragment_transfer.nesterov_outer_step(
        outer,
        jax.tree.map(jnp.copy, trace),
        learners,
        learning_rate=lr,
        momentum=momentum,
    )

    # Weighted-merge path with uniform weights: pseudo_grad = lerp([outer - learner_m], [c, ..., c]).
    pseudo_grads = [jax.tree.map(jnp.subtract, outer, learner) for learner in learners]
    merged_pg = merging.lerp(pseudo_grads, [uniform_weight] * num_replicas)
    new_trace = jax.tree.map(lambda m, g: momentum * m + g, trace, merged_pg)
    new_outer = jax.tree.map(lambda o, g, m: o - lr * (g + momentum * m), outer, merged_pg, new_trace)

    jax.tree.map(lambda a, b: np.testing.assert_allclose(a, b, rtol=1e-6, atol=1e-6), new_outer, ref_outer)
    jax.tree.map(lambda a, b: np.testing.assert_allclose(a, b, rtol=1e-6, atol=1e-6), new_trace, ref_trace)


if __name__ == "__main__":
  absltest.main()
