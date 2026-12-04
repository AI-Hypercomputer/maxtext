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

"""Parity of `jax_factored_chunk_kimi_delta_rule` with the token-by-token KDA recurrence (`ming.kda_recurrence`).

Run:
  JAX_PLATFORMS=cpu python3 -m pytest tests/unit/kda_factored_chunk_test.py
"""

import unittest

import jax
import jax.numpy as jnp
import numpy as np
from absl.testing import parameterized

from maxtext.layers import attention_kda
from maxtext.models import ming

LOWER_BOUND = -5.0
B, H, D = 2, 3, 16


def make_inputs(seq_len, regime, seed=0, padded=True):
  """Returns (q, k, v, g, beta, initial_state) as the Ming KDA layer feeds its core, and the valid mask."""
  rng = np.random.default_rng(seed)

  def normal(*shape):
    return jnp.asarray(rng.standard_normal(shape), jnp.float32)

  q_raw, k_raw, v, g_raw = (normal(B, seq_len, H, D) for _ in range(4))
  beta = jax.nn.sigmoid(normal(B, seq_len, H))
  if regime == "max_decay":  # g ~ lower bound everywhere: the largest factored exponents
    g_raw = jnp.abs(g_raw) * 10 + 5
  elif regime == "no_decay_correlated_keys":  # g ~ 0, near-identical keys, beta ~ 1: worst case for the WY inverse
    g_raw = -jnp.abs(g_raw) * 10 - 5
    k_raw = k_raw[:, :1] + 0.05 * k_raw
    beta = jnp.full_like(beta, 0.999)
  a_log = jnp.log(jnp.asarray(rng.uniform(1, 16, (H,)), jnp.float32))
  dt_bias = 0.1 * normal(H * D)
  q = ming.l2_normalize(q_raw) * D**-0.5
  k = ming.l2_normalize(k_raw)
  g = ming.kda_gate(g_raw, a_log, dt_bias, LOWER_BOUND)
  lengths = np.array([seq_len, max(1, seq_len // 2)]) if padded else np.array([seq_len, seq_len])
  valid = jnp.asarray(np.arange(seq_len)[None] < lengths[:, None])
  mask = valid[..., None, None]
  # Padding as in MingKimiDeltaAttention: k = 0 (no write), g = 0 (no decay).
  k, v, g = jnp.where(mask, k, 0.0), jnp.where(mask, v, 0.0), jnp.where(mask, g, 0.0)
  state = 0.1 * normal(B, H, D, D)
  return (q, k, v, g, beta, state), np.asarray(valid)


def rel_err(x, ref):
  return float(np.abs(np.asarray(x) - np.asarray(ref)).max() / (np.abs(np.asarray(ref)).max() + 1e-30))


class FactoredChunkKdaTest(parameterized.TestCase):

  @parameterized.product(
      regime=["random", "max_decay", "no_decay_correlated_keys"],
      seq_len=[32, 37, 5],  # multiple of the chunk, ragged tail, shorter than one chunk
      chunk_size=[16, 4],
  )
  def test_matches_recurrence(self, regime, seq_len, chunk_size):
    args, valid = make_inputs(seq_len, regime)
    weight = jnp.asarray(np.random.default_rng(1).standard_normal((B, seq_len, H, D)), jnp.float32)
    weight = weight * valid[..., None, None]  # outputs at padded positions are don't-care
    state_weight = jnp.asarray(np.random.default_rng(2).standard_normal((B, H, D, D)), jnp.float32)

    def factored(*a):
      return attention_kda.jax_factored_chunk_kimi_delta_rule(
          *a[:5], chunk_size=chunk_size, initial_state=a[5], g_lower_bound=LOWER_BOUND
      )

    def loss(fn):
      def f(*a):
        o, s = fn(*a)
        return jnp.sum(o * weight) + jnp.sum(s * state_weight)

      return f

    o_ref, s_ref = ming.kda_recurrence(*args)
    o, s = factored(*args)
    self.assertEqual(o.shape, o_ref.shape)
    self.assertLess(rel_err(o * valid[..., None, None], o_ref * valid[..., None, None]), 2e-4)
    self.assertLess(rel_err(s, s_ref), 2e-4)

    grads_ref = jax.grad(loss(ming.kda_recurrence), argnums=tuple(range(6)))(*args)
    grads = jax.grad(loss(factored), argnums=tuple(range(6)))(*args)
    for name, got, want in zip(("q", "k", "v", "g", "beta", "state"), grads, grads_ref):
      self.assertTrue(np.isfinite(np.asarray(got)).all(), msg=name)
      self.assertLess(rel_err(got, want), 1e-3, msg=f"grad wrt {name}")

  def test_padding_leaves_state_untouched(self):
    args, _ = make_inputs(32, "random")
    q, k, v, g, beta, state = args
    _, s_full = attention_kda.jax_factored_chunk_kimi_delta_rule(
        q, k, v, g, beta, initial_state=state, g_lower_bound=LOWER_BOUND
    )
    # Row 1 is valid for the first 16 tokens only: its final state equals the state after those 16 tokens.
    _, s_half = attention_kda.jax_factored_chunk_kimi_delta_rule(
        q[:, :16], k[:, :16], v[:, :16], g[:, :16], beta[:, :16], initial_state=state, g_lower_bound=LOWER_BOUND
    )
    np.testing.assert_allclose(np.asarray(s_full[1]), np.asarray(s_half[1]), rtol=1e-5, atol=1e-6)

  def test_rejects_unrepresentable_chunk(self):
    args, _ = make_inputs(64, "random")
    with self.assertRaisesRegex(ValueError, "float32 range"):
      attention_kda.jax_factored_chunk_kimi_delta_rule(*args[:5], chunk_size=64, g_lower_bound=LOWER_BOUND)
    with self.assertRaisesRegex(ValueError, "power of two"):
      attention_kda.jax_factored_chunk_kimi_delta_rule(*args[:5], chunk_size=12, g_lower_bound=LOWER_BOUND)
    with self.assertRaisesRegex(ValueError, "bounded gate"):
      attention_kda.jax_factored_chunk_kimi_delta_rule(*args[:5], chunk_size=16, g_lower_bound=None)


if __name__ == "__main__":
  unittest.main()
