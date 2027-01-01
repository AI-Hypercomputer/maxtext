# Copyright 2023–2027 Google LLC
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

from types import SimpleNamespace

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

    def _check_case(inputs, sort_indices, weights, num_experts_per_tok, *, use_custom_vjp, dtype):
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
          key, k1, k2, k3 = jax.random.split(key, 4)
          inputs = jax.random.normal(k1, (num_tokens, emb_dim), dtype=dtype)
          sort_indices = jax.random.permutation(k2, num_tokens * num_experts_per_tok)
          weights = jax.random.normal(k3, (num_tokens * num_experts_per_tok, emb_dim), dtype=dtype)
          _check_case(inputs, sort_indices, weights, num_experts_per_tok, use_custom_vjp=use_custom_vjp, dtype=dtype)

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
    # Without a precomputed inverse, it is derived via `argsort` on TPU and a unique-index scatter elsewhere.
    inverse_prims = {"sort", "scatter"}
    self.assertFalse(inverse_prims & prims_with)
    self.assertTrue(inverse_prims & prims_without)

  def test_transposed_revert_indices_inverse_identity(self):
    key = jax.random.PRNGKey(9)
    for num_tokens in (7, 16):
      for num_experts_per_tok in (1, 2, 3, 4, 6, 8):
        with self.subTest(num_tokens=num_tokens, num_experts_per_tok=num_experts_per_tok):
          key, subkey = jax.random.split(key)
          sorted_selected_experts = jax.random.permutation(subkey, num_tokens * num_experts_per_tok)
          revert_indices = jnp.reshape(
              jnp.argsort(sorted_selected_experts),
              (num_tokens, num_experts_per_tok),
          ).T.reshape(-1)
          inv_revert_indices = (sorted_selected_experts % num_experts_per_tok) * num_tokens + (
              sorted_selected_experts // num_experts_per_tok
          )
          expected = np.arange(num_tokens * num_experts_per_tok)
          np.testing.assert_array_equal(np.array(revert_indices[inv_revert_indices]), expected)
          np.testing.assert_array_equal(np.array(inv_revert_indices[revert_indices]), expected)

  def test_gather_repeat_bwd_layout_by_k(self):
    """Custom backward uses (k, num_tokens, emb) when k % 8 != 0, else (num_tokens, k, emb)."""
    num_tokens, emb = 16, 32
    cases = (
        (2, "tensor<2x16x32xbf16>", "tensor<16x2x32xbf16>"),
        (4, "tensor<4x16x32xbf16>", "tensor<16x4x32xbf16>"),
        (8, "tensor<16x8x32xbf16>", "tensor<8x16x32xbf16>"),
    )
    for k, want_type, unwanted_type in cases:
      with self.subTest(k=k):
        x_spec = jax.ShapeDtypeStruct((num_tokens, emb), jnp.bfloat16)
        idx_spec = jax.ShapeDtypeStruct((num_tokens * k,), jnp.int32)
        g_spec = jax.ShapeDtypeStruct((num_tokens * k, emb), jnp.bfloat16)

        def bwd_fn(x, idx, g, kk=k):
          def fwd(inp):
            return moe._gather_repeat_activations(inp, idx, kk, use_custom_vjp=True)  # pylint: disable=protected-access

          _, vjp_fn = jax.vjp(fwd, x)
          return vjp_fn(g)[0]

        stablehlo = jax.jit(bwd_fn).lower(x_spec, idx_spec, g_spec).as_text()
        self.assertIn(want_type, stablehlo)
        self.assertNotIn(unwanted_type, stablehlo)

  def test_gather_repeat_second_order_ad_inv_revert_indices(self):
    """Differentiating through custom backward exercises `inv_revert_indices` in `_sort_activations_custom_with_inv`."""
    key = jax.random.PRNGKey(17)
    num_tokens, emb_dim = 16, 32
    for dtype, rtol, atol in ((jnp.float32, 1e-5, 1e-5), (jnp.bfloat16, 2e-2, 1e-1)):
      for k in (2, 4, 8):
        with self.subTest(dtype=dtype, k=k):
          key, k1, k2, k3, k4 = jax.random.split(key, 5)
          inputs = jax.random.normal(k1, (num_tokens, emb_dim), dtype=dtype)
          sort_indices = jax.random.permutation(k2, num_tokens * k)
          grads = jax.random.normal(k3, (num_tokens * k, emb_dim), dtype=dtype)
          tangent = jax.random.normal(k4, (num_tokens, emb_dim), dtype=dtype)

          def bwd_ref_loss(g, inp=inputs, idx=sort_indices, kk=k, v=tangent):
            def fwd(x):
              rep = jnp.repeat(x, kk, axis=0)
              return moe._sort_activations(rep, idx, use_custom_vjp=True)  # pylint: disable=protected-access

            _, vjp_fn = jax.vjp(fwd, inp)
            (dx,) = vjp_fn(g)
            return jnp.sum((dx * v).astype(jnp.float32))

          def bwd_opt_loss(g, inp=inputs, idx=sort_indices, kk=k, v=tangent):
            def fwd(x):
              return moe._gather_repeat_activations(x, idx, kk, use_custom_vjp=True)  # pylint: disable=protected-access

            _, vjp_fn = jax.vjp(fwd, inp)
            (dx,) = vjp_fn(g)
            return jnp.sum((dx * v).astype(jnp.float32))

          ref_dg = jax.jit(jax.grad(bwd_ref_loss))(grads)
          opt_dg = jax.jit(jax.grad(bwd_opt_loss))(grads)
          np.testing.assert_allclose(
              np.array(opt_dg, dtype=np.float32),
              np.array(ref_dg, dtype=np.float32),
              rtol=rtol,
              atol=atol,
          )


class PermuteUnpermuteWiringTest(absltest.TestCase):
  """`RoutedMoE.permute` + `RoutedMoE.unpermute` on the default path match a dense reference, fwd and bwd."""

  def _fake_moe(self, selected, weights, num_experts, num_experts_per_tok):
    return SimpleNamespace(
        config=SimpleNamespace(
            decoder_block=None,
            load_balance_loss_weight=0.0,
            num_experts=num_experts,
            use_ragged_sort=False,
            use_ring_of_experts=False,
            moe_use_direct_token_gather=False,
            moe_sc_gather_reduce=False,
            prefetch_fsdp_weights=False,
            matmul_precision="highest",
            float32_weight_sum=False,
        ),
        dtype=jnp.float32,
        is_hash_routing=False,
        num_experts=num_experts,
        num_experts_per_tok=num_experts_per_tok,
        get_expert_parallelism_size=lambda: 1,
        get_topk=lambda *_args, **_kwargs: (weights, selected),
        should_update_load_balance=lambda: False,
    )

  def test_permute_unpermute_matches_dense_reference(self):
    batch, seq, emb, num_experts = 2, 8, 16, 16
    rng = np.random.default_rng(0)
    gate_logits = jnp.zeros((batch, seq, num_experts), dtype=jnp.float32)
    # Each expert scales its tokens by (1 + expert_id), so a misrouted slot changes the result.
    expert_scale = 1.0 + jnp.arange(num_experts, dtype=jnp.float32)
    # k=2 takes the transposed (K, B, E) combine (k % 8 != 0); k=8 takes the standard (B, K, E) combine.
    for k in (2, 8):
      selected = jnp.asarray(
          np.stack([rng.permutation(num_experts)[:k] for _ in range(batch * seq)]).reshape(batch, seq, k),
          dtype=jnp.int32,
      )
      x = jnp.asarray(rng.standard_normal((batch, seq, emb)), dtype=jnp.float32)
      w = jnp.asarray(rng.standard_normal((batch, seq, k)), dtype=jnp.float32)
      cot = jnp.asarray(rng.standard_normal((batch, seq, emb)), dtype=jnp.float32)

      def ref_fn(x_in, w_in, sel=selected):
        return jnp.einsum("bsk,bse->bse", w_in * expert_scale[sel], x_in)

      for use_custom_sort_vjp in (True, False):
        with self.subTest(k=k, use_custom_sort_vjp=use_custom_sort_vjp):

          def moe_fn(x_in, w_in, sel=selected, kk=k, custom=use_custom_sort_vjp):
            fake = self._fake_moe(sel, w_in, num_experts, kk)
            sorted_inputs, sorted_selected_experts, weights, _, sorted_experts, *_ = moe.RoutedMoE.permute(
                fake, x_in, gate_logits, gate_logits, use_custom_sort_vjp=custom
            )
            intermediate = sorted_inputs * expert_scale[sorted_experts][:, None]
            return moe.RoutedMoE.unpermute(
                fake, intermediate, sorted_selected_experts, weights, batch, seq, use_custom_sort_vjp=custom
            )

          np.testing.assert_allclose(moe_fn(x, w), ref_fn(x, w), rtol=1e-5, atol=1e-5)
          got_dx, got_dw = jax.grad(lambda a, b, f=moe_fn, c=cot: jnp.sum(f(a, b) * c), argnums=(0, 1))(x, w)
          want_dx, want_dw = jax.grad(lambda a, b, f=ref_fn, c=cot: jnp.sum(f(a, b) * c), argnums=(0, 1))(x, w)
          np.testing.assert_allclose(got_dx, want_dx, rtol=1e-5, atol=1e-5)
          np.testing.assert_allclose(got_dw, want_dw, rtol=1e-5, atol=1e-5)


if __name__ == "__main__":
  absltest.main()
