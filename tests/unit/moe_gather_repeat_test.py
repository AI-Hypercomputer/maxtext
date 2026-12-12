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

"""Unit tests for fused gather-repeat in MoE permute and inverse-perm reuse in unpermute."""

from absl.testing import absltest
import jax
import jax.numpy as jnp
from maxtext.layers import moe
import numpy as np


def _collect_prims(closed_or_jaxpr) -> set[str]:
  jpr = getattr(closed_or_jaxpr, "jaxpr", closed_or_jaxpr)
  names: set[str] = set()
  for eqn in jpr.eqns:
    names.add(eqn.primitive.name)
    for v in eqn.params.values():
      if hasattr(v, "eqns") or hasattr(v, "jaxpr"):
        names.update(_collect_prims(v))
  return names


class GatherRepeatActivationsTest(absltest.TestCase):
  """Tests for fused gather-repeat in MoE permute and inverse-perm reuse in unpermute."""

  def test_gather_repeat_equivalence_fwd_and_bwd(self):
    key = jax.random.PRNGKey(42)
    num_tokens, emb_dim = 16, 32

    def _check_case(inputs, sort_indices, weights, num_experts_per_tok, *, use_custom_vjp, inv_sort_indices, dtype):
      def ref_fn(x):
        rep = jnp.repeat(x, num_experts_per_tok, axis=0)
        sorted_x = moe._sort_activations(rep, sort_indices, use_custom_vjp=use_custom_vjp)  # pylint: disable=protected-access
        return jnp.sum((sorted_x * weights).astype(jnp.float32))

      def opt_fn(x):
        sorted_x = moe._gather_repeat_activations(  # pylint: disable=protected-access
            x,
            sort_indices,
            num_experts_per_tok,
            use_custom_vjp=use_custom_vjp,
            inv_sort_indices=inv_sort_indices,
        )
        return jnp.sum((sorted_x * weights).astype(jnp.float32))

      ref_val, ref_grad = jax.jit(jax.value_and_grad(ref_fn))(inputs)
      opt_val, opt_grad = jax.jit(jax.value_and_grad(opt_fn))(inputs)
      np.testing.assert_allclose(np.array(opt_val), np.array(ref_val), rtol=0, atol=0)
      rtol, atol = (1e-5, 1e-5) if dtype == jnp.float32 else (2e-2, 1e-1)
      np.testing.assert_allclose(
          np.array(opt_grad, dtype=np.float32),
          np.array(ref_grad, dtype=np.float32),
          rtol=rtol,
          atol=atol,
      )

    for dtype in (jnp.bfloat16, jnp.float32):
      for num_experts_per_tok in (1, 2, 8):
        for use_custom_vjp in (True, False):
          for use_precomputed_inv in (False, True):
            key, k1, k2, k3 = jax.random.split(key, 4)
            inputs = jax.random.normal(k1, (num_tokens, emb_dim), dtype=dtype)
            sort_indices = jax.random.permutation(k2, num_tokens * num_experts_per_tok)
            inv_sort_indices = jnp.argsort(sort_indices) if use_precomputed_inv else None
            weights = jax.random.normal(k3, (num_tokens * num_experts_per_tok, emb_dim), dtype=dtype)
            _check_case(
                inputs,
                sort_indices,
                weights,
                num_experts_per_tok,
                use_custom_vjp=use_custom_vjp,
                inv_sort_indices=inv_sort_indices,
                dtype=dtype,
            )

  def test_sort_activations_with_inv_skips_backward_argsort(self):
    key = jax.random.PRNGKey(7)
    inputs = jax.random.normal(key, (32, 16), dtype=jnp.bfloat16)
    sort_indices = jax.random.permutation(jax.random.PRNGKey(8), 32)
    inv_sort_indices = jnp.argsort(sort_indices)

    def fn_with_inv(x, perm, inv_perm):
      y = moe._sort_activations(x, perm, use_custom_vjp=True, inv_sort_indices=inv_perm)  # pylint: disable=protected-access
      return jnp.sum(y.astype(jnp.float32))

    def fn_without_inv(x, perm):
      y = moe._sort_activations(x, perm, use_custom_vjp=True)  # pylint: disable=protected-access
      return jnp.sum(y.astype(jnp.float32))

    g_with = jax.jit(jax.grad(fn_with_inv))(inputs, sort_indices, inv_sort_indices)
    g_without = jax.jit(jax.grad(fn_without_inv))(inputs, sort_indices)
    np.testing.assert_allclose(np.array(g_with, dtype=np.float32), np.array(g_without, dtype=np.float32), rtol=0, atol=0)

    prims_with = _collect_prims(jax.make_jaxpr(jax.grad(fn_with_inv))(inputs, sort_indices, inv_sort_indices))
    prims_without = _collect_prims(jax.make_jaxpr(jax.grad(fn_without_inv))(inputs, sort_indices))
    self.assertNotIn("sort", prims_with)
    self.assertIn("sort", prims_without)

  def test_transposed_revert_indices_inverse_identity(self):
    num_tokens, num_experts_per_tok = 16, 8
    sorted_selected_experts = jax.random.permutation(jax.random.PRNGKey(9), num_tokens * num_experts_per_tok)
    revert_indices = jnp.reshape(
        jnp.argsort(sorted_selected_experts),
        (num_tokens, num_experts_per_tok),
    ).T.reshape(-1)
    inv_revert_indices = (sorted_selected_experts % num_experts_per_tok) * num_tokens + (
        sorted_selected_experts // num_experts_per_tok
    )
    np.testing.assert_array_equal(
        np.array(revert_indices[inv_revert_indices]), np.arange(num_tokens * num_experts_per_tok)
    )
    np.testing.assert_array_equal(
        np.array(inv_revert_indices[revert_indices]), np.arange(num_tokens * num_experts_per_tok)
    )


if __name__ == "__main__":
  absltest.main()
