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

"""Unit tests for router-level `forced_routed_experts` replay in `maxtext.m3.core.moe`."""

from absl.testing import absltest
from absl.testing import parameterized
import jax
import jax.numpy as jnp
import numpy as np

# pylint: disable=too-many-positional-arguments
from maxtext.m3.core import moe as m3_moe


def _make_expert_weights(
    num_experts: int = 4, embed: int = 16, mlp: int = 12, *, dtype=jnp.float32, seed: int = 10
) -> tuple[jax.Array, jax.Array, jax.Array]:
  """Builds deterministic `(wi_0, wi_1, wo)` expert weight tensors."""
  k0, k1, k2 = jax.random.split(jax.random.key(seed), 3)
  return tuple(
      (jax.random.normal(k, shape, dtype=jnp.float32) * 0.15).astype(dtype)
      for k, shape in zip((k0, k1, k2), ((num_experts, embed, mlp), (num_experts, embed, mlp), (num_experts, mlp, embed)))
  )


class NaturalTopKExactEquivalenceTest(parameterized.TestCase):
  """Verifies 0.0 max abs diff forward & backward when `forced_routed_experts == natural_top_k`."""

  @parameterized.named_parameters(
      ("softmax_norm", "softmax", True, 1.5, False, 0.0),
      ("topk_softmax_unnorm", "topk_softmax", False, 1.0, False, 0.0),
      ("sigmoid_norm_bias_groups", "sigmoid", True, 2.5, True, 1e-20),
  )
  def test_route_top_k_natural_replay_exact_zero_diff_fwd_and_bwd(
      self, scoring, norm_topk_prob, scale, use_bias_groups, eps
  ):
    k0, k1, k2 = jax.random.split(jax.random.key(42), 3)
    num_experts, top_k = 8, 2
    logits = jax.random.normal(k0, (3, 4, num_experts), dtype=jnp.float32)
    logits = logits + jnp.arange(num_experts, dtype=jnp.float32) * 1e-2
    cot_w = jax.random.normal(k2, (3, 4, top_k), dtype=jnp.float32)
    kw = {"scoring": scoring, "norm_topk_prob": norm_topk_prob, "routed_scaling_factor": scale, "eps": eps}
    if use_bias_groups:
      bias = jax.random.normal(k1, (num_experts,), dtype=jnp.float32) * 0.1
      kw.update({"e_score_correction_bias": bias, "num_group": 4, "topk_group": 2})

    nat_w, nat_idx, nat_probs = m3_moe.route_top_k(logits, top_k, forced_routed_experts=None, **kw)
    rep_w, rep_idx, rep_probs = m3_moe.route_top_k(logits, top_k, forced_routed_experts=nat_idx, **kw)
    self.assertEqual(float(jnp.max(jnp.abs(rep_w - nat_w))), 0.0)
    self.assertTrue(bool(jnp.array_equal(rep_idx, nat_idx)))
    self.assertEqual(float(jnp.max(jnp.abs(rep_probs - nat_probs))), 0.0)

    def _loss(l_in, forced):
      return jnp.sum(m3_moe.route_top_k(l_in, top_k, forced_routed_experts=forced, **kw)[0] * cot_w)

    grad_nat = jax.jit(lambda l: jax.grad(_loss)(l, None))(logits)
    grad_rep = jax.jit(lambda l: jax.grad(_loss)(l, nat_idx))(logits)
    self.assertEqual(float(jnp.max(jnp.abs(grad_rep - grad_nat))), 0.0)


class ForcedExpertOverrideAndNegativeControlTest(parameterized.TestCase):
  """Verifies non-natural forced expert override matches manual math and shifts away from natural top-k."""

  @parameterized.named_parameters(
      ("softmax_norm", "softmax", True, 1.4),
      ("topk_softmax", "topk_softmax", False, 1.0),
      ("sigmoid_norm", "sigmoid", True, 2.5),
  )
  def test_route_top_k_non_natural_override_matches_manual_and_differs_from_natural(self, scoring, norm_topk_prob, scale):
    num_experts, top_k = 4, 2
    k0, k1, k2 = jax.random.split(jax.random.key(303), 3)
    x = jax.random.normal(k0, (4, 3, 16), dtype=jnp.float32)
    logits = jax.random.normal(k1, (4, 3, num_experts), dtype=jnp.float32)
    cotangent = jax.random.normal(k2, x.shape, dtype=jnp.float32)
    wi_0, wi_1, wo = _make_expert_weights(num_experts=num_experts, embed=16, mlp=12, seed=31)
    kw = {"scoring": scoring, "norm_topk_prob": norm_topk_prob, "routed_scaling_factor": scale}
    nat_w, nat_idx, _ = m3_moe.route_top_k(logits, top_k, **kw)
    forced_idx = (nat_idx + 2) % num_experts

    def manual_reference(x_in, l_in, w0, w1, w_out):
      l_f32 = l_in.astype(jnp.float32)
      if scoring == "softmax":
        w = jnp.take_along_axis(jax.nn.softmax(l_f32, axis=-1), forced_idx, axis=-1)
      elif scoring == "topk_softmax":
        w = jax.nn.softmax(jnp.take_along_axis(l_f32, forced_idx, axis=-1), axis=-1)
      else:
        w = jnp.take_along_axis(jax.nn.sigmoid(l_f32), forced_idx, axis=-1)
      w = (w / jnp.sum(w, axis=-1, keepdims=True) if norm_topk_prob else w) * scale
      prec = jax.lax.Precision.HIGHEST
      hid = jax.nn.silu(jnp.einsum("bsd,edm->bsem", x_in, w0, precision=prec)) * jnp.einsum(
          "bsd,edm->bsem", x_in, w1, precision=prec
      )
      chosen = jnp.take_along_axis(
          jnp.einsum("bsem,emd->bsed", hid, w_out, precision=prec), forced_idx[..., None], axis=2
      )
      return jnp.sum(chosen * w[..., None], axis=2)

    def _run_step(fn):
      return jax.jit(
          jax.value_and_grad(
              lambda x_i, l_i, w0, w1, w_o: (jnp.sum(fn(x_i, l_i, w0, w1, w_o) * cotangent), fn(x_i, l_i, w0, w1, w_o)),
              argnums=(0, 1, 2, 3, 4),
              has_aux=True,
          )
      )(x, logits, wi_0, wi_1, wo)

    (_, ref_y), ref_grads = _run_step(manual_reference)
    nat_y = m3_moe.DENSE(x, nat_w, nat_idx, wi_0, wi_1, wo)
    self.assertGreater(float(jnp.max(jnp.abs(ref_y - nat_y))), 1e-2)

    (_, got_y), got_grads = _run_step(
        lambda x_i, l_i, w0, w1, w_o: m3_moe.DENSE(
            x_i, *m3_moe.route_top_k(l_i, top_k, forced_routed_experts=forced_idx, **kw)[:2], w0, w1, w_o
        )
    )
    np.testing.assert_allclose(np.asarray(got_y), np.asarray(ref_y), rtol=1e-5, atol=1e-5)
    for g_got, g_ref in zip(got_grads, ref_grads):
      np.testing.assert_allclose(np.asarray(g_got), np.asarray(g_ref), rtol=1e-5, atol=1e-5)


class ValidationFailClosedTest(parameterized.TestCase):
  """Verifies fail-closed validation on invalid shape, rank, dtype, and out-of-range expert IDs."""

  def test_router_replay_validation_and_jit_masking(self):
    probs = jnp.full((2, 3, 4), 0.25, dtype=jnp.float32)
    with self.assertRaisesRegex(ValueError, "rank"):
      m3_moe.apply_forced_routed_experts(probs, jnp.zeros((6, 2), dtype=jnp.int32))
    with self.assertRaisesRegex(ValueError, "top_k"):
      m3_moe.apply_forced_routed_experts(probs, jnp.zeros((2, 3, 0), dtype=jnp.int32))
    with self.assertRaisesRegex(ValueError, "forced_routed_experts shape"):
      m3_moe.route_top_k(probs, 2, forced_routed_experts=jnp.zeros((2, 4, 2), dtype=jnp.int32))
    with self.assertRaisesRegex(ValueError, "forced_routed_experts shape"):
      m3_moe.route_top_k(probs, 2, forced_routed_experts=jnp.zeros((2, 3, 3), dtype=jnp.int32))
    with self.assertRaisesRegex(ValueError, "integer dtype"):
      m3_moe.apply_forced_routed_experts(probs, jnp.zeros((2, 3, 2), dtype=jnp.float32))
    with self.assertRaisesRegex(ValueError, "integer dtype"):
      m3_moe.apply_forced_routed_experts(probs, jnp.zeros((2, 3, 2), dtype=jnp.bool_))

    vf = jnp.zeros((2, 3, 2), dtype=jnp.int32)
    bad_neg, bad_hi = vf.at[0, 1, 0].set(-2), vf.at[1, 0, 1].set(4)
    with self.assertRaisesRegex(ValueError, r"must be in \[-1, 4\)"):
      m3_moe.route_top_k(probs, 2, forced_routed_experts=bad_neg)
    with self.assertRaisesRegex(ValueError, r"must be in \[-1, 4\)"):
      m3_moe.apply_forced_routed_experts(probs, bad_hi)

    jit_w, jit_idx = jax.jit(m3_moe.apply_forced_routed_experts)(probs, bad_hi.at[0, 1, 0].set(-2))
    self.assertEqual((int(jit_idx[0, 1, 0]), int(jit_idx[1, 0, 1])), (-1, -1))
    self.assertEqual((float(jit_w[0, 1, 0]), float(jit_w[1, 0, 1])), (0.0, 0.0))

    with jax.enable_x64():
      w_i64, idx_i64 = jax.jit(lambda f: m3_moe.apply_forced_routed_experts(probs[:1, :1], f, norm_topk_prob=True))(
          jnp.array([[[1 << 32, 2]]], dtype=jnp.int64)
      )
      np.testing.assert_array_equal(np.asarray(idx_i64), np.array([[[-1, 2]]], dtype=np.int32))
      np.testing.assert_allclose(np.asarray(w_i64), np.array([[[0.0, 1.0]]], dtype=np.float32), rtol=1e-6, atol=1e-6)

    jaxpr = jax.make_jaxpr(lambda l, f: m3_moe.route_top_k(l, 2, scoring="sigmoid", forced_routed_experts=f)[0])(
        probs, vf
    )
    self.assertEqual([e.primitive.name for e in jaxpr.jaxpr.eqns if "reduce_m" in e.primitive.name], [])
    sig_kw = {"scoring": "sigmoid", "forced_routed_experts": vf}
    for bk in (
        {"num_group": 0},
        {"num_group": 3},
        {"num_group": 2, "topk_group": 3},
        {"e_score_correction_bias": jnp.ones(99)},
    ):
      with self.assertRaises(ValueError):
        m3_moe.route_top_k(probs, 2, **sig_kw, **bk)
    m3_moe.route_top_k(probs, 2, num_group=2, e_score_correction_bias=probs[0, 0], **sig_kw)


class SentinelPaddingAndUnderflowTest(parameterized.TestCase):
  """Verifies `-1` router slot masking, all-`-1` zero output, and sigmoid underflow safety."""

  @parameterized.named_parameters(
      ("softmax_norm", "softmax", True, 1.5, 0.0),
      ("topk_softmax", "topk_softmax", False, 1.0, 0.0),
      ("sigmoid_norm_eps", "sigmoid", True, 2.5, 1e-20),
  )
  def test_route_top_k_minus_one_padding_and_sigmoid_underflow(self, scoring, norm_topk_prob, scale, eps):
    x = jax.random.normal(jax.random.key(431), (2, 3, 8), dtype=jnp.float32)
    logits = jax.random.normal(jax.random.key(432), (2, 3, 4), dtype=jnp.float32)
    wi_0, wi_1, wo = _make_expert_weights(num_experts=4, embed=8, mlp=6, seed=433)
    forced_idx = jnp.array([[[-1, -1], [2, -1], [1, 3]], [[3, 1], [2, 3], [-1, 3]]], dtype=jnp.int32)
    kw = {"scoring": scoring, "norm_topk_prob": norm_topk_prob, "routed_scaling_factor": scale, "eps": eps}
    w_routed, idx_routed, _ = m3_moe.route_top_k(logits, 2, forced_routed_experts=forced_idx, **kw)
    self.assertTrue(bool(jnp.all(jnp.isfinite(w_routed))))
    self.assertTrue(bool(jnp.array_equal(idx_routed, forced_idx)))
    self.assertEqual(float(jnp.max(jnp.abs(jnp.where(forced_idx < 0, w_routed, 0.0)))), 0.0)
    np.testing.assert_allclose(float(w_routed[0, 1, 0]), scale, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(float(w_routed[1, 2, 1]), scale, rtol=1e-6, atol=1e-6)

    if scoring == "softmax":
      all_unset = jnp.full((2, 3, 2), -1, dtype=jnp.int32)
      w_unset, idx_unset, probs_unset = m3_moe.route_top_k(logits, 2, forced_routed_experts=all_unset, **kw)
      np.testing.assert_array_equal(np.asarray(m3_moe.DENSE(x, w_unset, idx_unset, wi_0, wi_1, wo)), np.zeros_like(x))
      self.assertEqual(float(m3_moe.load_balance_loss(idx_unset, probs_unset)), 0.0)

    if scoring == "sigmoid":
      underflow_logits = jnp.full((2, 2, 4), -105.0, dtype=jnp.float32)
      for forced in (None, jnp.broadcast_to(jnp.array([0, -1], dtype=jnp.int32), (2, 2, 2))):
        w_uf, _, probs_uf = m3_moe.route_top_k(
            underflow_logits, 2, scoring="sigmoid", norm_topk_prob=True, eps=0.0, forced_routed_experts=forced
        )
        self.assertTrue(bool(jnp.all(jnp.isfinite(w_uf))) and bool(jnp.all(jnp.isfinite(probs_uf))))
        np.testing.assert_array_equal(np.asarray(w_uf), np.zeros((2, 2, 2), dtype=jnp.float32))
        grad_uf = jax.grad(
            lambda l, f=forced: jnp.sum(
                m3_moe.route_top_k(l, 2, scoring="sigmoid", norm_topk_prob=True, eps=0.0, forced_routed_experts=f)[0]
            )
        )(underflow_logits)
        np.testing.assert_array_equal(np.asarray(grad_uf), np.zeros_like(np.asarray(underflow_logits)))

  def test_extreme_negative_logits_minus_one_padding(self):
    el, ef = jnp.array([[[-2e38, 0.0], [-5.0, -5.0]]], jnp.float32), jnp.array([[[0, -1], [-1, -1]]], jnp.int32)
    w_ext, i_ext, _ = jax.jit(lambda l, f: m3_moe.route_top_k(l, 2, scoring="topk_softmax", forced_routed_experts=f))(
        el, ef
    )
    np.testing.assert_array_equal(np.asarray(i_ext), np.asarray(ef))
    np.testing.assert_allclose(np.asarray(w_ext), np.array([[[1.0, 0.0], [0.0, 0.0]]], jnp.float32))
    neg = jax.nn.softmax(jnp.where(ef[0, :1] >= 0, el[0, :1], jnp.finfo(jnp.float32).min / 2.0), axis=-1)
    self.assertEqual(float(neg[0, 0]), 0.0)
    g_ext = jax.jit(jax.grad(lambda s: jnp.sum(m3_moe.apply_forced_routed_experts(s, ef, scores_are_logits=True)[0])))(el)
    np.testing.assert_array_equal(np.asarray(g_ext), np.zeros_like(np.asarray(el)))


if __name__ == "__main__":
  absltest.main()
