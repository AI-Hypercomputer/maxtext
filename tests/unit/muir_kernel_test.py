# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Unit tests for Muir linear attention sequential, chunkwise, and Pallas kernels."""

from absl.testing import absltest
import jax
import jax.numpy as jnp
from maxtext.kernels.muir import dispatch
from maxtext.kernels.muir import jax_chunkwise
from maxtext.kernels.muir import jax_sequential
from maxtext.kernels.muir import pl_chunkwise
import numpy as np


def _make_inputs(
    seed: int = 0,
    batch: int = 1,
    num_heads: int = 2,
    seq_len: int = 256,
    head_dim: int = 128,
    dtype=jnp.float32,
):
  """Generates synthetic Muir kernel inputs for numerical parity tests."""
  keys = jax.random.split(jax.random.PRNGKey(seed), 7)
  q = jax_sequential.l2_normalize(jax.random.normal(keys[0], (batch, num_heads, seq_len, head_dim))).astype(dtype)
  k = jax_sequential.l2_normalize(jax.random.normal(keys[1], (batch, num_heads, seq_len, head_dim))).astype(dtype)
  beta = (2.0 * jax.nn.sigmoid(jax.random.normal(keys[2], (batch, num_heads, seq_len, head_dim)))).astype(jnp.float32)
  k_hat = (k.astype(jnp.float32) * beta).astype(dtype)
  v_hat = (jax.random.normal(keys[3], (batch, num_heads, seq_len, head_dim)) * 0.5).astype(dtype)
  log_alpha = -jax.nn.softplus(jax.random.normal(keys[4], (batch, num_heads, seq_len, head_dim)) - 2.0).astype(
      jnp.float32
  )
  z_g = jax.random.normal(keys[5], (batch, num_heads, seq_len, head_dim)).astype(dtype)
  w_rms = (1.0 + 0.1 * jax.random.normal(keys[6], (num_heads, head_dim))).astype(jnp.float32)
  return q, k, k_hat, v_hat, log_alpha, z_g, w_rms


class MuirKernelTest(absltest.TestCase):
  """Tests forward and backward parity across sequential, JAX chunkwise, and Pallas."""

  def test_forward_and_backward_parity_across_all_backends(self):
    q_hat, k, k_hat, v_hat, log_alpha, z_g, w_rms = _make_inputs(
        seed=7,
        batch=1,
        num_heads=2,
        seq_len=256,
        head_dim=128,
        dtype=jnp.float32,
    )
    s_init = jax.random.normal(jax.random.PRNGKey(99), (1, 2, 128, 128), dtype=jnp.float32) * 0.1

    def _loss_fn(impl_name, remat=False):
      def fn(qh, kn, kh, vh, la, zg, wr, s0):
        out, sf = dispatch.muir_chunkwise(
            qh,
            kn,
            kh,
            vh,
            la,
            init_state=s0,
            output_final_state=True,
            chunk_size=128,
            high_prec=True,
            rms_scale=wr,
            out_gate=zg,
            implementation=impl_name,
            rematerialize=remat,
        )
        assert sf is not None
        return jnp.mean(out * 1.3) + 0.25 * jnp.mean(sf)

      return jax.value_and_grad(fn, argnums=(0, 1, 2, 3, 4, 5, 6, 7))(
          q_hat, k, k_hat, v_hat, log_alpha, z_g, w_rms, s_init
      )

    loss_seq, grads_seq = _loss_fn("jax_sequential")
    loss_chk, grads_chk = _loss_fn("jax_chunkwise")
    loss_pl, grads_pl = _loss_fn("pl_chunkwise", remat=False)
    loss_pl_remat, grads_pl_remat = _loss_fn("pl_chunkwise", remat=True)

    np.testing.assert_allclose(loss_chk, loss_seq, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(loss_pl, loss_seq, rtol=2e-3, atol=2e-3)
    np.testing.assert_allclose(loss_pl_remat, loss_pl, rtol=1e-5, atol=1e-5)

    for g_c, g_s in zip(grads_chk, grads_seq):
      np.testing.assert_allclose(g_c, g_s, rtol=5e-4, atol=5e-4)
    for g_p, g_s in zip(grads_pl, grads_seq):
      np.testing.assert_allclose(g_p, g_s, rtol=5e-3, atol=5e-3)
    for g_pr, g_p in zip(grads_pl_remat, grads_pl):
      np.testing.assert_allclose(g_pr, g_p, rtol=1e-4, atol=1e-4)

  def test_bfloat16_two_limb_forward_and_backward_parity(self):
    q_hat, k, k_hat, v_hat, log_alpha, z_g, w_rms = _make_inputs(
        seed=23,
        batch=1,
        num_heads=2,
        seq_len=256,
        head_dim=128,
        dtype=jnp.bfloat16,
    )
    s_init = jax.random.normal(jax.random.PRNGKey(101), (1, 2, 128, 128), dtype=jnp.float32) * 0.1

    def _loss_fn(impl_name, remat=False):
      def fn(qh, kn, kh, vh, la, zg, wr, s0):
        out, sf = dispatch.muir_chunkwise(
            qh,
            kn,
            kh,
            vh,
            la,
            init_state=s0,
            output_final_state=True,
            chunk_size=128,
            high_prec=False,
            rms_scale=wr,
            out_gate=zg,
            implementation=impl_name,
            rematerialize=remat,
        )
        assert sf is not None
        self.assertEqual(out.dtype, jnp.bfloat16)
        return jnp.mean(out.astype(jnp.float32) * 1.3) + 0.25 * jnp.mean(sf)

      return jax.value_and_grad(fn, argnums=(0, 1, 2, 3, 4, 5, 6, 7))(
          q_hat, k, k_hat, v_hat, log_alpha, z_g, w_rms, s_init
      )

    loss_seq, grads_seq = _loss_fn("jax_sequential")
    loss_chk, grads_chk = _loss_fn("jax_chunkwise")
    loss_pl, grads_pl = _loss_fn("pl_chunkwise", remat=False)
    loss_pl_remat, grads_pl_remat = _loss_fn("pl_chunkwise", remat=True)

    np.testing.assert_allclose(loss_chk, loss_seq, rtol=2e-2, atol=2e-2)
    np.testing.assert_allclose(loss_pl, loss_seq, rtol=2e-2, atol=2e-2)
    np.testing.assert_allclose(loss_pl_remat, loss_pl, rtol=5e-3, atol=5e-3)

    for g_c, g_s in zip(grads_chk, grads_seq):
      np.testing.assert_allclose(
          g_c.astype(jnp.float32),
          g_s.astype(jnp.float32),
          rtol=3e-2,
          atol=3e-2,
      )
    for g_p, g_s in zip(grads_pl, grads_seq):
      np.testing.assert_allclose(
          g_p.astype(jnp.float32),
          g_s.astype(jnp.float32),
          rtol=3e-2,
          atol=3e-2,
      )
    for g_pr, g_p in zip(grads_pl_remat, grads_pl):
      np.testing.assert_allclose(
          g_pr.astype(jnp.float32),
          g_p.astype(jnp.float32),
          rtol=1e-2,
          atol=1e-2,
      )

  def test_unaligned_shapes_and_extreme_decay_stability(self):
    q_hat, k, k_hat, v_hat, log_alpha, z_g, _ = _make_inputs(
        seed=13,
        batch=1,
        num_heads=2,
        seq_len=70,
        head_dim=64,
        dtype=jnp.float32,
    )
    # Inject extreme negative decays (-150.0) to check boundary pivoting safety.
    log_alpha = log_alpha.at[:, :, 15:25, :16].set(-150.0)
    w_rms_1d = jnp.ones((64,), dtype=jnp.float32)

    out_seq, s_seq = jax_sequential.muir_jax_sequential_premerged(
        q_hat,
        k,
        k_hat,
        v_hat,
        log_alpha,
        output_final_state=True,
        rms_scale=w_rms_1d,
        out_gate=z_g,
    )
    out_chk, s_chk = jax_chunkwise.muir_jax_chunkwise(
        q_hat,
        k,
        k_hat,
        v_hat,
        log_alpha,
        chunk_size=64,
        high_prec=True,
        output_final_state=True,
        rms_scale=w_rms_1d,
        out_gate=z_g,
    )
    out_pl, s_pl = pl_chunkwise.muir_pl_chunkwise(
        q_hat,
        k,
        k_hat,
        v_hat,
        log_alpha,
        chunk_size=128,
        high_prec=True,
        output_final_state=True,
        rms_scale=w_rms_1d,
        out_gate=z_g,
    )

    self.assertTrue(bool(jnp.all(jnp.isfinite(out_chk))))
    self.assertTrue(bool(jnp.all(jnp.isfinite(out_pl))))
    np.testing.assert_allclose(out_chk, out_seq, rtol=3e-4, atol=3e-4)
    np.testing.assert_allclose(s_chk, s_seq, rtol=3e-4, atol=3e-4)
    np.testing.assert_allclose(out_pl, out_seq, rtol=2e-3, atol=2e-3)
    np.testing.assert_allclose(s_pl, s_seq, rtol=2e-3, atol=2e-3)


if __name__ == "__main__":
  absltest.main()
