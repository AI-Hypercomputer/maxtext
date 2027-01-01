# Copyright 2023–2027 Google LLC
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

"""TPU parity tests for m3 Tokamax kernels (Splash Attention, MoE GMM v2, Linear CE, GDN)."""

import functools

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
    """Skips cleanly when no TPU backend is active."""
    super().setUp()
    if jax.default_backend() != "tpu":
      self.skipTest("Requires TPU backend")

  def _require_tpu_gen5(self, *, require_gmm_v2: bool = True) -> None:
    """Skips on TPU gen < 5 and asserts upstream Tokamax GMM kernels are available on gen >= 5."""
    if not m3_kernels._tpu_generation_at_least(5, mesh=None):  # pylint: disable=protected-access
      self.skipTest("Requires TPU gen >= 5")
    self.assertTrue(m3_kernels.tokamax_available())
    if require_gmm_v2:
      self.assertTrue(m3_kernels.tokamax_gmm_v2_available())

  def _run_gmm_parity(
      self,
      *,
      backend_name: str,
      dtype: jnp.dtype,
      preferred_element_type: jnp.dtype | None,
      m_dim: int,
      k_dim: int,
      n_dim: int,
      gs: jax.Array,
      tol: float,
      seed: int,
  ) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Runs fwd + bwd grouped_matmul parity against `ragged_dot` with random cotangent and unassigned tail rows."""
    rng = np.random.default_rng(seed)
    n_exp = int(gs.shape[0])
    valid_count = int(jnp.sum(gs))
    self.assertLess(valid_count, m_dim)

    lhs = jnp.array(rng.standard_normal((m_dim, k_dim)) * 0.1, dtype=dtype)
    rhs = jnp.array(rng.standard_normal((n_exp, k_dim, n_dim)) * 0.1, dtype=dtype)
    cotangent = jnp.array(rng.standard_normal((m_dim, n_dim)), dtype=jnp.float32)

    @functools.partial(jax.jit, static_argnums=(2,))
    def _run_one(l, r, bk):
      def _loss(x, w):
        out = m3_kernels.grouped_matmul(x, w, gs, backend=bk, is_tpu=True, preferred_element_type=preferred_element_type)
        return jnp.sum(out.astype(jnp.float32) * cotangent), out

      (_, out), (dl, dr) = jax.value_and_grad(_loss, argnums=(0, 1), has_aux=True)(l, r)
      return out, dl, dr

    out_tk, dl_tk, dr_tk = _run_one(lhs, rhs, backend_name)
    out_ref, dl_ref, dr_ref = _run_one(lhs, rhs, "ragged_dot")

    _, rel_out = _rel_err(out_tk, out_ref)
    _, rel_dl = _rel_err(dl_tk, dl_ref)
    _, rel_dr = _rel_err(dr_tk, dr_ref)
    self.assertLess(rel_out, tol)
    self.assertLess(rel_dl, tol)
    self.assertLess(rel_dr, tol)
    np.testing.assert_array_equal(np.asarray(out_tk[valid_count:], dtype=np.float32), 0.0)
    np.testing.assert_array_equal(np.asarray(dl_tk[valid_count:], dtype=np.float32), 0.0)
    return out_tk, dl_tk, dr_tk

  def test_moe_grouped_matmul_tokamax_mosaic_bf16(self):
    """Verifies bfloat16 fwd + bwd parity and zero tail rows for `tokamax` (`mosaic`)."""
    self._require_tpu_gen5(require_gmm_v2=False)
    gs = jnp.array([64, 128, 0, 96, 32, 64, 48, 32], dtype=jnp.int32)
    self._run_gmm_parity(
        backend_name="tokamax",
        dtype=jnp.bfloat16,
        preferred_element_type=None,
        m_dim=512,
        k_dim=512,
        n_dim=256,
        gs=gs,
        tol=0.05,
        seed=43,
    )

  def test_moe_grouped_matmul_gmm_v2_bf16(self):
    """Verifies bfloat16 fwd + bwd parity and zero tail rows for `gmm_v2` (`mosaic_tpu_v2`)."""
    self._require_tpu_gen5()
    gs = jnp.array([64, 128, 0, 96, 32, 64, 48, 32], dtype=jnp.int32)
    out_tk, dl_tk, dr_tk = self._run_gmm_parity(
        backend_name="gmm_v2",
        dtype=jnp.bfloat16,
        preferred_element_type=None,
        m_dim=512,
        k_dim=512,
        n_dim=256,
        gs=gs,
        tol=0.05,
        seed=44,
    )
    self.assertEqual(out_tk.dtype, jnp.bfloat16)
    self.assertEqual(dl_tk.dtype, jnp.bfloat16)
    self.assertEqual(dr_tk.dtype, jnp.bfloat16)

  def test_moe_grouped_matmul_gmm_v2_bf16_f32_out(self):
    """Verifies bfloat16 inputs with `preferred_element_type=float32` preserve dtypes and parity on `gmm_v2`."""
    self._require_tpu_gen5()
    gs = jnp.array([64, 128, 0, 96, 32, 64, 48, 32], dtype=jnp.int32)
    out_tk, dl_tk, dr_tk = self._run_gmm_parity(
        backend_name="gmm_v2",
        dtype=jnp.bfloat16,
        preferred_element_type=jnp.float32,
        m_dim=512,
        k_dim=512,
        n_dim=256,
        gs=gs,
        tol=0.05,
        seed=45,
    )
    self.assertEqual(out_tk.dtype, jnp.float32)
    self.assertEqual(dl_tk.dtype, jnp.bfloat16)
    self.assertEqual(dr_tk.dtype, jnp.bfloat16)

  def test_moe_grouped_matmul_gmm_v2_f32(self):
    """Verifies float32 `gmm_v2` preserves full float32 precision and zero tail rows in fwd + bwd."""
    self._require_tpu_gen5()
    gs_f32 = jnp.array([64, 48, 64, 48], dtype=jnp.int32)
    out_f32, dl_f32, dr_f32 = self._run_gmm_parity(
        backend_name="gmm_v2",
        dtype=jnp.float32,
        preferred_element_type=None,
        m_dim=256,
        k_dim=256,
        n_dim=256,
        gs=gs_f32,
        tol=1e-3,
        seed=46,
    )
    self.assertEqual(out_f32.dtype, jnp.float32)
    self.assertEqual(dl_f32.dtype, jnp.float32)
    self.assertEqual(dr_f32.dtype, jnp.float32)

  def test_upstream_splash_attention_block512(self):
    """Verifies Splash Attention (upstream Tokamax on gen >= 5) fwd + bwd parity against dense QSA."""
    devs = jax.devices()
    n_devs = len(devs)
    if n_devs < 2 or n_devs % 2 != 0:
      self.skipTest(f"Requires an even number of >= 2 TPU devices; got {n_devs}.")
    mesh = create_mesh(ici={"fsdp": 2, "expert": n_devs // 2}, devices=devs)
    sharding = DefaultSharding()

    if m3_kernels._tpu_generation_at_least(5, mesh=None):  # pylint: disable=protected-access
      self.assertTrue(m3_kernels.splash_is_upstream())
    else:
      self.assertTrue(m3_kernels.splash_available())

    rng = np.random.default_rng(47)
    with jax.set_mesh(mesh):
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
          sharding=sharding,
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
          sharding=sharding,
          rngs=nnx.Rngs(0),
      )
      nnx.update(qsa_d, nnx.state(qsa_f))
      x_qsa = jnp.array(rng.standard_normal((2, 1024, 256)) * 0.2, dtype=jnp.bfloat16)
      pos_qsa = jnp.broadcast_to(jnp.arange(1024, dtype=jnp.int32), (2, 1024))
      cotangent = jnp.array(rng.standard_normal((2, 1024, 256)), dtype=jnp.float32)

      def _loss(m, inp):
        out = m(inp, position_ids=pos_qsa)
        return jnp.sum(out.astype(jnp.float32) * cotangent), out

      (_, out_f), (grads_f, dx_f) = nnx.jit(nnx.value_and_grad(_loss, argnums=(0, 1), has_aux=True))(qsa_f, x_qsa)
      (_, out_d), (grads_d, dx_d) = nnx.jit(nnx.value_and_grad(_loss, argnums=(0, 1), has_aux=True))(qsa_d, x_qsa)
      _, rel_out_qsa = _rel_err(out_f, out_d)
      _, rel_dx_qsa = _rel_err(dx_f, dx_d)
      self.assertLess(rel_out_qsa, 0.05)
      self.assertLess(rel_dx_qsa, 0.05)

      leaves_f = jax.tree_util.tree_leaves_with_path(grads_f)
      leaves_d = jax.tree_util.tree_leaves_with_path(grads_d)
      self.assertEqual([p for p, _ in leaves_f], [p for p, _ in leaves_d])
      for (path, gf), (_, gd) in zip(leaves_f, leaves_d):
        abs_g, rel_g = _rel_err(gf, gd)
        self.assertTrue(
            rel_g < 0.05 or abs_g < 1e-3,
            f"Param gradient mismatch at {path}: abs_err={abs_g}, rel_err={rel_g}",
        )

  def test_fused_linear_cross_entropy_mosaic_tpu_fsdp_expert_sharded(self):
    """Verifies fused linear cross-entropy fwd + bwd parity on TPU gen >= 5."""
    self._require_tpu_gen5(require_gmm_v2=False)
    self.assertTrue(m3_kernels.tokamax_linear_ce_available())
    devs = jax.devices()
    n_devs = len(devs)
    if n_devs < 2 or n_devs % 2 != 0:
      self.skipTest(f"Requires an even number of >= 2 TPU devices; got {n_devs}.")
    mesh = create_mesh(ici={"fsdp": 2, "expert": n_devs // 2}, devices=devs)
    sharding = DefaultSharding()
    rng = np.random.default_rng(45)
    b_ce = n_devs
    s_ce, h_ce, v_ce = 1024, 512, 4096  # exercises default mosaic_tpu implementation
    h_in = jnp.array(rng.standard_normal((b_ce, s_ce, h_ce)) * 0.1, dtype=jnp.bfloat16)
    w_in = jnp.array(rng.standard_normal((h_ce, v_ce)) * 0.05, dtype=jnp.bfloat16)
    t_in = jnp.array(rng.integers(0, v_ce, size=(b_ce, s_ce)), dtype=jnp.int32)
    m_in = jnp.ones((b_ce, s_ce), dtype=bool).at[:, -128:].set(False)
    t_oob = jnp.where(m_in, t_in, -1)

    with jax.set_mesh(mesh):

      @jax.jit
      def _ce_tk(hi, wi):
        return jax.value_and_grad(
            lambda x, w: m3_kernels.linear_cross_entropy(
                x, t_oob, w, mask=m_in, sharding=sharding, mesh=mesh, reduction="sum", backend="tokamax"
            ),
            argnums=(0, 1),
        )(hi, wi)

      @jax.jit
      def _ce_ref(hi, wi):
        return jax.value_and_grad(
            lambda x, w: m3_kernels.linear_cross_entropy(
                x, t_oob, w, mask=m_in, sharding=sharding, mesh=mesh, reduction="sum", backend="jax"
            ),
            argnums=(0, 1),
        )(hi, wi)

      l_tk, (dh_tk, dw_tk) = _ce_tk(h_in, w_in)
      l_ref, (dh_ref, dw_ref) = _ce_ref(h_in, w_in)
      _, rel_l = _rel_err(l_tk, l_ref)
      _, rel_dh = _rel_err(dh_tk, dh_ref)
      _, rel_dw = _rel_err(dw_tk, dw_ref)
      self.assertLess(rel_l, 1e-3)
      self.assertLess(rel_dh, 0.05)
      self.assertLess(rel_dw, 0.05)

  def test_gdn_tokamax_mosaic_cp_and_zero_mask_finiteness(self):
    """Verifies Tokamax GDN sequence-CP fwd + bwd parity (steep gates, zero masks, packed segments) on gen >= 6."""
    if not m3_kernels._tpu_generation_at_least(6, mesh=None):  # pylint: disable=protected-access
      self.skipTest("Tokamax Mosaic GDN requires TPU gen >= 6.")
    if not m3_kernels.tokamax_gdn_available():
      self.skipTest("tokamax.ops.gated_delta_net is not available in this Tokamax build.")
    devs = jax.devices()
    n_devs = len(devs)
    if n_devs < 4 or n_devs % 2 != 0:
      self.skipTest(f"Requires an even number of >= 4 TPU devices for FSDP+CP; got {n_devs}.")
    cp_size = n_devs // 2
    mesh = create_mesh(ici={"fsdp": 2, "expert": cp_size}, devices=devs)
    b, s, h_k, h_v, d = 4, max(1024, cp_size * 256), 2, 4, 128
    rng = np.random.default_rng(42)
    q0 = jnp.array(rng.standard_normal((b, s, h_k, d)), dtype=jnp.bfloat16)
    k0 = jnp.array(rng.standard_normal((b, s, h_k, d)), dtype=jnp.bfloat16)
    v0 = jnp.array(rng.standard_normal((b, s, h_v, d)) * 0.2, dtype=jnp.bfloat16)
    g_mild = jnp.array(-rng.uniform(0.02, 0.3, size=(b, s, h_v)), dtype=jnp.float32)
    g_qwen_init = jnp.array(
        -np.exp(np.log(rng.uniform(0.01, 16.0, size=(1, 1, h_v))))
        * np.logaddexp(0.0, rng.standard_normal((b, s, h_v)) * 0.5 + 1.0),
        dtype=jnp.float32,
    )
    b_logits0 = jnp.array(rng.standard_normal((b, s, h_v)), dtype=jnp.bfloat16)
    cotangent = jnp.array(rng.standard_normal((b, s, h_v, d)), dtype=jnp.float32)

    # Packed multi-document segment IDs with boundaries crossing CP shards + trailing zeros.
    packed_seg_np = np.zeros((b, s), dtype=np.int32)
    for bi in range(b):
      if bi % 2 == 0:
        split1 = s // 2 + 64
        packed_seg_np[bi, :split1] = 1
        packed_seg_np[bi, split1 : s - 128] = 2
      else:
        split1 = s // 4 + 32
        split2 = (3 * s) // 4 - 32
        packed_seg_np[bi, :split1] = 1
        packed_seg_np[bi, split1:split2] = 2
        packed_seg_np[bi, split2 : s - 96] = 3
    packed_seg = jnp.array(packed_seg_np, dtype=jnp.int32)

    with jax.set_mesh(mesh):

      @jax.jit
      def _run_tk(qi, ki, vi, gi, bi, mask_in, seg_in):
        def _loss(q_, k_, v_, g_, b_):
          out = m3_kernels.gated_delta_net(
              q_,
              k_,
              v_,
              g_,
              b_,
              chunk_size=64,
              use_qk_l2norm=True,
              batch_axes=("fsdp",),
              length_axes=("expert",),
              segment_ids=seg_in,
              backend="tokamax",
              mesh=mesh,
          )
          assert out is not None
          return jnp.sum(jnp.where(mask_in, out.astype(jnp.float32) * cotangent, 0.0)), out

        (loss, out), grads = jax.value_and_grad(_loss, argnums=(0, 1, 2, 3, 4), has_aux=True)(qi, ki, vi, gi, bi)
        return loss, out, grads

      @jax.jit
      def _run_ref(qi, ki, vi, gi, bi, mask_in, seg_in):
        def _loss(q_, k_, v_, g_, b_):
          q_rep = jnp.repeat(q_, h_v // h_k, axis=2)
          k_rep = jnp.repeat(k_, h_v // h_k, axis=2)
          beta_ = jax.nn.sigmoid(b_.astype(jnp.float32))
          out = m3_kernels.context_parallel_chunk_gated_delta_rule(
              q_rep,
              k_rep,
              v_,
              g_,
              beta_,
              batch_axes=("fsdp",),
              length_axes=("expert",),
              chunk_size=64,
              use_qk_l2norm_in_kernel=True,
              chunk_inverse="block_doubling",
              segment_ids=seg_in,
          )
          return jnp.sum(jnp.where(mask_in, out.astype(jnp.float32) * cotangent, 0.0)), out

        (loss, out), grads = jax.value_and_grad(_loss, argnums=(0, 1, 2, 3, 4), has_aux=True)(qi, ki, vi, gi, bi)
        return loss, out, grads

      tail_mask = jnp.ones((b, s), dtype=bool).at[:, -128:].set(False)
      for case_name, g_base, mask_2d, seg_arg in (
          ("unmasked_mild_g", g_mild, None, None),
          ("qwen38_init_steep_g_neg25", g_qwen_init, None, None),
          ("zero_masked_tail_steep_g", g_qwen_init, tail_mask, None),
          ("packed_multidoc_trailing_zero_cp", g_qwen_init, packed_seg != 0, packed_seg),
      ):
        if mask_2d is not None:
          q = q0
          k = jnp.where(mask_2d[:, :, None, None], k0, jnp.zeros((), dtype=k0.dtype))
          v = jnp.where(mask_2d[:, :, None, None], v0, jnp.zeros((), dtype=v0.dtype))
          g = jnp.where(mask_2d[:, :, None], g_base, jnp.zeros((), dtype=g_base.dtype))
          b_log = jnp.where(mask_2d[:, :, None], b_logits0, jnp.asarray(-1024.0, dtype=b_logits0.dtype))
          out_mask = mask_2d[:, :, None, None]
        else:
          q, k, v, g, b_log = q0, k0, v0, g_base, b_logits0
          out_mask = jnp.ones((b, s, 1, 1), dtype=bool)

        _, tk_out, tk_grads = _run_tk(q, k, v, g, b_log, out_mask, seg_arg)
        _, ref_out, ref_grads = _run_ref(q, k, v, g, b_log, out_mask, seg_arg)
        _, rel_o = _rel_err(jnp.where(out_mask, tk_out, 0.0), jnp.where(out_mask, ref_out, 0.0))
        self.assertLess(rel_o, 0.05)
        for name, gt, gr in zip(("dq", "dk", "dv", "dg", "dbeta_logits"), tk_grads, ref_grads):
          self.assertTrue(
              np.all(np.isfinite(np.asarray(gt, dtype=np.float32))),
              f"GDN [{case_name}] grad {name} has non-finite values!",
          )
          _, rel_g = _rel_err(gt, gr)
          self.assertLess(rel_g, 0.08, f"GDN [{case_name}] grad {name} rel_err {rel_g:.4e} > 0.08")


if __name__ == "__main__":
  absltest.main()
