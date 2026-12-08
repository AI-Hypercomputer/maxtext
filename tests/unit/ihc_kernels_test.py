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

"""Unit tests for VPU-native Pallas iHC kernels (`ihc_kernels.py`) and `Hy4HyperConnection`."""

from absl.testing import absltest
from flax import nnx
from flax.linen import partitioning as nn_partitioning
import jax
import jax.numpy as jnp
import numpy as np

from maxtext.common.common_types import MODEL_MODE_TRAIN
from maxtext.configs import pyconfig
from maxtext.kernels.mhc import ihc_kernels
from maxtext.models import hy4
from maxtext.utils import maxtext_utils
from tests.utils.test_helpers import get_test_config_path


_BATCH = 2
_SEQ_LEN = 64
_STREAMS = 4
_DIM = 256


def _make_config(*, use_mhc_pallas_kernel=True, base_emb_dim=_DIM, max_target_length=_SEQ_LEN, **overrides):
  """Builds a small HY4 config on a 4-device `(fsdp=2, context=2)` mesh."""
  kwargs = {
      "run_name": "ihc_kernels_test",
      "enable_checkpointing": False,
      "skip_jax_distributed_system": True,
      "hardware": "cpu",
      "decoder_block": "hy4",
      "mhc_expansion_rate": _STREAMS,
      "enable_mhc_lite": False,
      "use_mhc_pallas_kernel": use_mhc_pallas_kernel,
      "ici_fsdp_parallelism": 2,
      "ici_context_parallelism": 2,
      "per_device_batch_size": 0.5,
      "max_target_length": max_target_length,
      "base_emb_dim": base_emb_dim,
      "base_num_query_heads": 4,
      "base_num_kv_heads": 4,
      "dtype": "bfloat16",
      "weight_dtype": "float32",
      "matmul_precision": "highest",
  }
  kwargs.update(overrides)
  return pyconfig.initialize([None, get_test_config_path()], **kwargs)


def _rel_l2(a, b):
  a_f = np.asarray(a, dtype=np.float32)
  b_f = np.asarray(b, dtype=np.float32)
  return float(np.linalg.norm(a_f - b_f) / max(np.linalg.norm(b_f), 1e-8))


class IhcKernelsTest(absltest.TestCase):
  """Tests VPU-native FP32 Pallas iHC kernels and `Hy4HyperConnection` wiring."""

  def test_config_validation(self):
    cfg_hy4 = _make_config(use_mhc_pallas_kernel=True)
    self.assertTrue(cfg_hy4.use_mhc_pallas_kernel)

    with self.assertRaises(ValueError):
      _make_config(decoder_block="llama2", use_mhc_pallas_kernel=True, enable_mhc_lite=False)

  def test_ihc_pallas_forward_and_grad_parity_4dev(self):
    """4-device sharded forward + full VJP parity between Pallas iHC (interpret) and pure JAX."""
    if jax.device_count() < 4:
      self.skipTest("Needs 4 devices.")
    cfg = _make_config(use_mhc_pallas_kernel=True)
    mesh = maxtext_utils.get_mesh_from_config(cfg)

    with mesh, nn_partitioning.axis_rules(cfg.logical_axis_rules):
      hc = hy4.Hy4HyperConnection(cfg, mesh=mesh, rngs=nnx.Rngs(params=0))
      key_x, key_w, key_c = jax.random.split(jax.random.PRNGKey(42), 3)
      x_np = np.asarray(jax.random.normal(key_x, (_BATCH, _SEQ_LEN, _STREAMS, _DIM), jnp.bfloat16))
      w_np = np.asarray(jax.random.normal(key_w, (_DIM, _DIM), jnp.float32) * 0.05)
      cot_np = np.asarray(jax.random.normal(key_c, (_BATCH, _SEQ_LEN, _STREAMS, _DIM), jnp.bfloat16))

      x_sh = jax.device_put(
          x_np, jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec("fsdp", "context", None, None))
      )
      cot_sh = jax.device_put(
          cot_np, jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec("fsdp", "context", None, None))
      )
      w_sh = jax.device_put(w_np, jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(None, None)))
      fn_sh = jax.device_put(hc.fn[...], jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(None, None)))
      sc_sh = jax.device_put(hc.scale[...], jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(None)))
      bs_sh = jax.device_put(hc.base[...], jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(None)))
      token_pspec = jax.sharding.PartitionSpec("fsdp", "context", None)

      graphdef, params, rest = nnx.split(hc, nnx.Param, ...)

      def ref_loss(x_in, fn_in, sc_in, bs_in, w_in):
        params_in = nnx.State({"fn": fn_in, "scale": sc_in, "base": bs_in})
        hc_ref = nnx.merge(graphdef, params_in, rest)
        branch_in, post = hc_ref.compute_pre_post(x_in)
        branch_out = (branch_in.astype(jnp.float32) @ w_in).astype(jnp.bfloat16)
        out = hc_ref.apply_residual(x_in, branch_out, post)
        return jnp.sum(out.astype(jnp.float32) * cot_sh.astype(jnp.float32)), (branch_in, out)

      del params

      def pallas_loss(x_in, fn_in, sc_in, bs_in, w_in):
        branch_in, apply_post = ihc_kernels.ihc_pre_and_post_sharded(
            x_in,
            fn_in,
            sc_in,
            bs_in,
            mesh=mesh,
            token_pspec=token_pspec,
            streams=_STREAMS,
            dim=_DIM,
            norm_eps=hc.rms_norm_eps,
            eps=hc.hc_eps,
            post_magnitude=hc.hc_magnitude,
            report_cost_estimate=False,
            interpret=True,
        )
        branch_out = (branch_in.astype(jnp.float32) @ w_in).astype(jnp.bfloat16)
        out = apply_post(branch_out)
        return jnp.sum(out.astype(jnp.float32) * cot_sh.astype(jnp.float32)), (branch_in, out)

      (_, (bin_ref, out_ref)), grads_ref = jax.jit(jax.value_and_grad(ref_loss, argnums=(0, 1, 2, 3, 4), has_aux=True))(
          x_sh, fn_sh, sc_sh, bs_sh, w_sh
      )
      (_, (bin_pal, out_pal)), grads_pal = jax.jit(
          jax.value_and_grad(pallas_loss, argnums=(0, 1, 2, 3, 4), has_aux=True)
      )(x_sh, fn_sh, sc_sh, bs_sh, w_sh)

    self.assertLess(_rel_l2(bin_pal, bin_ref), 1e-2)
    self.assertLess(_rel_l2(out_pal, out_ref), 1e-2)
    for name, g_pal, g_ref in zip(("dx", "dfn", "dscale", "dbase", "dw"), grads_pal, grads_ref):
      err = _rel_l2(g_pal, g_ref)
      self.assertTrue(np.isfinite(np.asarray(g_pal, dtype=np.float32)).all(), f"{name} has non-finite values")
      self.assertLess(err, 1e-2, f"{name} rel_l2={err:.3e}")

  def test_hy4_hyper_connection_fused_pre_post_and_fallbacks(self):
    """Checks `Hy4HyperConnection.fused_pre_post` dispatch and eligibility fallbacks."""
    if jax.device_count() < 4:
      self.skipTest("Needs 4 devices.")
    cfg = _make_config(use_mhc_pallas_kernel=True)
    mesh = maxtext_utils.get_mesh_from_config(cfg)

    with mesh, nn_partitioning.axis_rules(cfg.logical_axis_rules):
      hc = hy4.Hy4HyperConnection(cfg, mesh=mesh, rngs=nnx.Rngs(params=1))
      x = jax.random.normal(jax.random.PRNGKey(3), (_BATCH, _SEQ_LEN, _STREAMS, _DIM), jnp.bfloat16)
      x_sh = jax.device_put(
          x, jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec("fsdp", "context", None, None))
      )

      fused = hc.fused_pre_post(x_sh, model_mode=MODEL_MODE_TRAIN, interpret=True)
      self.assertIsNotNone(fused)
      bin_pal, apply_post = fused
      out_pal = apply_post(bin_pal)

      bin_ref, post_ref = hc.compute_pre_post(x_sh)
      out_ref = hc.apply_residual(x_sh, bin_ref, post_ref)
      self.assertLess(_rel_l2(bin_pal, bin_ref), 1e-2)
      self.assertLess(_rel_l2(out_pal, out_ref), 1e-2)

      # Non-bf16 falls back to None.
      self.assertIsNone(hc.fused_pre_post(x_sh.astype(jnp.float32), model_mode=MODEL_MODE_TRAIN, interpret=True))

      # Local tokens not a multiple of IHC_FWD_BLOCK_TOKENS falls back to None.
      x_short = jax.device_put(
          x[:, :16, :, :], jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec("fsdp", "context", None, None))
      )
      self.assertIsNone(hc.fused_pre_post(x_short, model_mode=MODEL_MODE_TRAIN, interpret=True))

    # Disabled flag falls back to None.
    cfg_off = _make_config(use_mhc_pallas_kernel=False)
    mesh_off = maxtext_utils.get_mesh_from_config(cfg_off)
    with mesh_off, nn_partitioning.axis_rules(cfg_off.logical_axis_rules):
      hc_off = hy4.Hy4HyperConnection(cfg_off, mesh=mesh_off, rngs=nnx.Rngs(params=1))
      self.assertIsNone(hc_off.fused_pre_post(x_sh, model_mode=MODEL_MODE_TRAIN, interpret=True))


if __name__ == "__main__":
  absltest.main()
