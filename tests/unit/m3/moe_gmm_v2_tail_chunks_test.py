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

"""Unit tests for wiring moe_gmm_v2_tail_chunks in m3 MoE."""

from types import SimpleNamespace
import unittest
from unittest import mock

import jax
import jax.numpy as jnp
import numpy as np

from maxtext.kernels.megablox import pallas_mosaic_tpu_v2_gmm_kernel as gmm_v2
from maxtext.kernels.megablox import pallas_mosaic_tpu_v2_tgmm_kernel as tgmm_v2
from maxtext.m3.core import moe as m3_moe
from maxtext.m3.core.sharding import DefaultSharding


class MoeGmmV2TailChunksTest(unittest.TestCase):

  def test_moe_from_config_wires_tail_chunks_flag(self):
    cfg_off = SimpleNamespace(
        num_experts=8,
        sparse_matmul=True,
        use_tokamax_gmm=True,
        use_gmm_v2=True,
        moe_gmm_v2_tail_chunks=False,
    )
    exec_off = m3_moe.moe_from_config(cfg_off, DefaultSharding())
    self.assertEqual(exec_off.kind, "gmm_v2")
    self.assertFalse(exec_off.gmm_v2_tail_chunks)

    cfg_on = SimpleNamespace(
        num_experts=8,
        sparse_matmul=True,
        use_tokamax_gmm=True,
        use_gmm_v2=True,
        moe_gmm_v2_tail_chunks=True,
    )
    exec_on = m3_moe.moe_from_config(cfg_on, DefaultSharding())
    self.assertEqual(exec_on.kind, "gmm_v2")
    self.assertTrue(exec_on.gmm_v2_tail_chunks)

  def test_grouped_matmul_forwards_tail_chunks_in_fwd_and_bwd(self):
    lhs = jnp.ones((16, 32), dtype=jnp.bfloat16)
    rhs = jnp.ones((2, 32, 32), dtype=jnp.bfloat16)
    group_sizes = jnp.array([8, 8], dtype=jnp.int32)

    for expected_flag in (False, True):
      seen_tail_chunks = []

      def _fake_gmm_v2(
          *,
          lhs,
          rhs,
          group_sizes,
          rhs_scale=None,
          tile_info=None,
          preferred_element_type=None,
          maybe_quantize_lhs=False,
          transpose_rhs=False,
          tail_chunks=False,
      ):
        del rhs_scale, tile_info, maybe_quantize_lhs
        seen_tail_chunks.append(tail_chunks)
        eff_rhs = rhs.swapaxes(1, 2) if transpose_rhs else rhs
        out_dt = preferred_element_type or lhs.dtype
        return jax.lax.ragged_dot(lhs, eff_rhs, group_sizes, preferred_element_type=jnp.float32).astype(out_dt)

      def _fake_tgmm_v2(
          *,
          lhs,
          rhs,
          group_sizes,
          num_actual_groups=None,
          rhs_scale=None,
          precision=None,
          preferred_element_type=None,
          tile_info=None,
      ):
        del rhs_scale, precision, tile_info
        g = num_actual_groups or group_sizes.shape[0]
        out_dt = preferred_element_type or lhs.dtype
        return jnp.zeros((g, lhs.shape[1], rhs.shape[1]), dtype=out_dt)

      with (
          mock.patch.object(gmm_v2, "gmm_v2", side_effect=_fake_gmm_v2),
          mock.patch.object(tgmm_v2, "tgmm_v2", side_effect=_fake_tgmm_v2),
      ):
        def _loss(l, r):
          out = m3_moe.grouped_matmul(
              l,
              r,
              group_sizes,
              backend="gmm_v2",
              is_tpu=True,
              tail_chunks=expected_flag,
          )
          return jnp.sum(out.astype(jnp.float32))

        jax.value_and_grad(_loss, argnums=(0, 1))(lhs, rhs)

      self.assertEqual(seen_tail_chunks, [expected_flag, expected_flag])

  @unittest.skipUnless(jax.default_backend() == "tpu", "Requires TPU backend")
  def test_tpu_gmm_v2_tail_chunks_parity(self):
    lhs = jax.random.normal(jax.random.PRNGKey(0), (512, 256), dtype=jnp.bfloat16)
    rhs = jax.random.normal(jax.random.PRNGKey(1), (4, 256, 512), dtype=jnp.bfloat16)
    group_sizes = jnp.array([130, 126, 140, 116], dtype=jnp.int32)

    def _run(tc):
      def _loss(l, r):
        out = m3_moe.grouped_matmul(l, r, group_sizes, backend="gmm_v2", is_tpu=True, tail_chunks=tc)
        return jnp.sum(out.astype(jnp.float32))

      return jax.value_and_grad(_loss, argnums=(0, 1))(lhs, rhs)

    val_off, (dl_off, dr_off) = _run(False)
    val_on, (dl_on, dr_on) = _run(True)
    np.testing.assert_allclose(np.asarray(val_on), np.asarray(val_off), rtol=1e-3, atol=1e-3)
    np.testing.assert_allclose(
        np.asarray(dl_on, dtype=np.float32), np.asarray(dl_off, dtype=np.float32), rtol=1e-2, atol=1e-2
    )
    np.testing.assert_allclose(
        np.asarray(dr_on, dtype=np.float32), np.asarray(dr_off, dtype=np.float32), rtol=1e-2, atol=1e-2
    )


if __name__ == "__main__":
  unittest.main()
