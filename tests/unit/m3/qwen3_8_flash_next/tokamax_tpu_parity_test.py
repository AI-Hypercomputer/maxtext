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

"""TPU parity tests for m3 Tokamax kernels (Splash Attention and MoE GMM v2)."""

from absl.testing import absltest
from flax import nnx
import jax
from jax import numpy as jnp
from maxtext.m3.core import kernels as m3_kernels
from maxtext.m3.core.sharding import DefaultSharding, create_mesh
from maxtext.m3.models.qwen3_8_flash_next import modeling_qwen3_8_flash_next
import numpy as np
import pytest

pytestmark = pytest.mark.tpu_only


def _rel_err(a: jax.Array, b: jax.Array) -> tuple[float, float]:
  a_np = np.asarray(a, dtype=np.float32)
  b_np = np.asarray(b, dtype=np.float32)
  assert np.all(np.isfinite(a_np)), "Non-finite values in actual!"
  assert np.all(np.isfinite(b_np)), "Non-finite values in reference!"
  abs_diff = float(np.max(np.abs(a_np - b_np)))
  denom = float(np.max(np.abs(b_np))) + 1e-8
  return abs_diff, abs_diff / denom


class TokamaxTpuParityTest(absltest.TestCase):
  """TPU forward + backward parity tests for m3 Tokamax kernels."""

  def setUp(self):
    """Initializes a 2D TPU mesh across available devices (works on 4-core and 8-core runners)."""
    super().setUp()
    if jax.default_backend() != "tpu":
      self.skipTest("Requires TPU backend")
    self.devs = jax.devices()
    n_devs = len(self.devs)
    if n_devs < 2 or n_devs % 2 != 0:
      self.skipTest(f"Requires an even number of >= 2 TPU devices; got {n_devs}.")
    self.mesh = create_mesh(ici={"fsdp": 2, "expert": n_devs // 2}, devices=self.devs)
    self.sharding = DefaultSharding()

  def test_moe_grouped_matmul_public_mosaic_and_gmm_v2(self):
    """Verifies bfloat16 and float32 forward + backward parity for `tokamax` and `gmm_v2`."""
    rng = np.random.default_rng(43)
    m_dim, k_dim, n_dim, n_exp = 512, 512, 256, 8
    gs = jnp.array([64, 128, 0, 96, 32, 64, 64, 64], dtype=jnp.int32)
    lhs_bf = jnp.array(rng.standard_normal((m_dim, k_dim)) * 0.1, dtype=jnp.bfloat16)
    rhs_bf = jnp.array(rng.standard_normal((n_exp, k_dim, n_dim)) * 0.1, dtype=jnp.bfloat16)

    for backend_name in ("tokamax", "gmm_v2"):
      if backend_name == "gmm_v2" and (
          not m3_kernels._tpu_generation_at_least(5, self.mesh) or not m3_kernels.tokamax_gmm_v2_available()  # pylint: disable=protected-access
      ):
        continue

      @jax.jit
      def _gmm_tk(l, r, bk=backend_name):
        return jax.value_and_grad(
            lambda x, w: jnp.sum(m3_kernels.grouped_matmul(x, w, gs, backend=bk, is_tpu=True).astype(jnp.float32)),
            argnums=(0, 1),
        )(l, r)

      @jax.jit
      def _gmm_ref(l, r):
        return jax.value_and_grad(
            lambda x, w: jnp.sum(
                m3_kernels.grouped_matmul(x, w, gs, backend="ragged_dot", is_tpu=True).astype(jnp.float32)
            ),
            argnums=(0, 1),
        )(l, r)

      val_tk, (dl_tk, dr_tk) = _gmm_tk(lhs_bf, rhs_bf)
      val_ref, (dl_ref, dr_ref) = _gmm_ref(lhs_bf, rhs_bf)
      _, rel_v = _rel_err(val_tk, val_ref)
      _, rel_dl = _rel_err(dl_tk, dl_ref)
      _, rel_dr = _rel_err(dr_tk, dr_ref)
      self.assertLess(rel_v, 0.05)
      self.assertLess(rel_dl, 0.05)
      self.assertLess(rel_dr, 0.05)

    # Verify float32 gmm_v2 preserves full float32 precision in both fwd and bwd (not truncated to bfloat16).
    lhs_f32 = jnp.array(rng.standard_normal((256, 256)) * 0.1, dtype=jnp.float32)
    rhs_f32 = jnp.array(rng.standard_normal((4, 256, 256)) * 0.1, dtype=jnp.float32)
    gs_f32 = jnp.array([64, 64, 64, 64], dtype=jnp.int32)
    val_f32, (dl_f32, dr_f32) = jax.jit(
        jax.value_and_grad(
            lambda x, w: jnp.sum(m3_kernels.grouped_matmul(x, w, gs_f32, backend="gmm_v2", is_tpu=True)),
            argnums=(0, 1),
        )
    )(lhs_f32, rhs_f32)
    ref_f32, (rdl_f32, rdr_f32) = jax.jit(
        jax.value_and_grad(
            lambda x, w: jnp.sum(m3_kernels.grouped_matmul(x, w, gs_f32, backend="ragged_dot", is_tpu=True)),
            argnums=(0, 1),
        )
    )(lhs_f32, rhs_f32)
    _, rel_v = _rel_err(val_f32, ref_f32)
    _, rel_dl_f = _rel_err(dl_f32, rdl_f32)
    _, rel_dr_f = _rel_err(dr_f32, rdr_f32)
    self.assertLess(rel_v, 1e-3)
    self.assertLess(rel_dl_f, 1e-3)
    self.assertLess(rel_dr_f, 1e-3)

  def test_upstream_splash_attention_block512(self):
    """Verifies Splash Attention (preferring upstream Tokamax) fwd + bwd parity against dense QSA."""
    self.assertTrue(m3_kernels.splash_available())
    rng = np.random.default_rng(44)
    with jax.set_mesh(self.mesh):
      qsa_f = modeling_qwen3_8_flash_next.Qwen3_8SparseAttention(
          emb_dim=256,
          num_query_heads=4,
          num_kv_heads=2,
          head_dim=128,
          partial_rotary_factor=0.25,
          rope_theta=10000.0,
          mrope_section=(8, 4, 4),
          index_n_heads=2,
          index_kv_heads=1,
          index_head_dim=64,
          token_budget=1024,
          compress_ratio=4,
          eps=1e-6,
          dtype=jnp.bfloat16,
          weight_dtype=jnp.bfloat16,
          attention_kernel="flash",
          sa_block_q=512,
          sa_block_kv=512,
          sharding=self.sharding,
          rngs=nnx.Rngs(0),
      )
      qsa_d = modeling_qwen3_8_flash_next.Qwen3_8SparseAttention(
          emb_dim=256,
          num_query_heads=4,
          num_kv_heads=2,
          head_dim=128,
          partial_rotary_factor=0.25,
          rope_theta=10000.0,
          mrope_section=(8, 4, 4),
          index_n_heads=2,
          index_kv_heads=1,
          index_head_dim=64,
          token_budget=1024,
          compress_ratio=4,
          eps=1e-6,
          dtype=jnp.bfloat16,
          weight_dtype=jnp.bfloat16,
          attention_kernel="dense",
          sharding=self.sharding,
          rngs=nnx.Rngs(0),
      )
      nnx.update(qsa_d, nnx.state(qsa_f))
      x_qsa = jnp.array(rng.standard_normal((2, 1024, 256)) * 0.2, dtype=jnp.bfloat16)
      pos_qsa = jnp.broadcast_to(jnp.arange(1024, dtype=jnp.int32), (2, 1024))
      val_f, dx_f = nnx.jit(
          nnx.value_and_grad(lambda m, inp: jnp.sum(m(inp, position_ids=pos_qsa).astype(jnp.float32)), argnums=1)
      )(qsa_f, x_qsa)
      val_d, dx_d = nnx.jit(
          nnx.value_and_grad(lambda m, inp: jnp.sum(m(inp, position_ids=pos_qsa).astype(jnp.float32)), argnums=1)
      )(qsa_d, x_qsa)
      _, rel_v_qsa = _rel_err(val_f, val_d)
      _, rel_qsa = _rel_err(dx_f, dx_d)
      self.assertLess(rel_v_qsa, 0.05)
      self.assertLess(rel_qsa, 0.05)


if __name__ == "__main__":
  absltest.main()
