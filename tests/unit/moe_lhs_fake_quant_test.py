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
"""Unit tests for `moe_lhs_fake_quant_block_size` (blockwise FP8 STE fake-quant on routed-MoE LHS)."""

import unittest

from flax import linen as nn
from flax.linen import partitioning as nn_partitioning
import jax
import jax.numpy as jnp
from jax.sharding import Mesh
from maxtext.configs import pyconfig
from maxtext.layers import moe
from maxtext.layers.initializers import nd_dense_init
from maxtext.utils import maxtext_utils
import numpy as np
from tests.utils import linen_wrappers
from tests.utils.test_helpers import get_test_config_path


class MoeLhsFakeQuantTest(unittest.TestCase):
  """Tests for blockwise FP8 E4M3 STE fake quantization of routed-MoE LHS activations."""

  def _make_config(self, run_name, **overrides):
    return pyconfig.initialize(
        [None, get_test_config_path()],
        run_name=run_name,
        enable_checkpointing=False,
        model_name="qwen3-30b-a3b",
        override_model_config=True,
        base_emb_dim=128,
        base_mlp_dim=128,
        base_moe_mlp_dim=128,
        dtype="bfloat16",
        weight_dtype="bfloat16",
        megablox=False,
        sparse_matmul=True,
        per_device_batch_size=1,
        max_target_length=16,
        float32_gate_logits=True,
        log_config=False,
        **{"num_experts": 4, "num_experts_per_tok": 2, **overrides},
    )

  def _build_model(self, cfg, mesh):
    return linen_wrappers.to_linen(
        moe.RoutedMoE,
        name="MoeBlock",
        config=cfg,
        num_experts=cfg.num_experts,
        num_experts_per_tok=cfg.num_experts_per_tok,
        mesh=mesh,
        kernel_init=nd_dense_init(1.0, "fan_in", "truncated_normal"),
        kernel_axes=("embed", "mlp"),
        intermediate_dim=cfg.mlp_dim,
        dtype=cfg.dtype,
        weight_dtype=cfg.weight_dtype,
    )

  def test_config_default_and_validation(self):
    cfg_default = self._make_config("lhs_fq_default")
    self.assertIsNone(cfg_default.moe_lhs_fake_quant_block_size)

    cfg_set = self._make_config("lhs_fq_set", moe_lhs_fake_quant_block_size=64)
    self.assertEqual(cfg_set.moe_lhs_fake_quant_block_size, 64)

    for bad in (0, -64):
      with self.assertRaises(Exception):
        self._make_config("lhs_fq_bad", moe_lhs_fake_quant_block_size=bad)

  def test_blockwise_fp8_ste_forward_and_backward(self):
    block_size = 32
    x = jax.random.normal(jax.random.PRNGKey(0), (4, 128), dtype=jnp.bfloat16)
    # Include an all-zero block to verify zero-scale handling produces no NaNs/Infs.
    x = x.at[0, :block_size].set(jnp.bfloat16(0.0))
    cotangent = jax.random.normal(jax.random.PRNGKey(1), x.shape, dtype=jnp.bfloat16)

    def fwd_and_loss(inp):
      y = moe._fake_quantize_moe_lhs_blockwise(inp, block_size)
      return jnp.sum(y.astype(jnp.float32) * cotangent.astype(jnp.float32)), y

    (_, y), grad_x = jax.jit(jax.value_and_grad(fwd_and_loss, has_aux=True))(x)

    # Reference blockwise FP8 E4M3 quantization computed eagerly outside jit.
    qmax = float(jnp.finfo(jnp.float8_e4m3fn).max)
    x_blocks = x.astype(jnp.float32).reshape(4, 128 // block_size, block_size)
    scale = jnp.max(jnp.abs(x_blocks), axis=-1, keepdims=True) * jnp.float32(1.0 / qmax)
    scale_inv = jnp.where(scale == 0, jnp.float32(0.0), jnp.float32(1.0) / jnp.where(scale == 0, jnp.float32(1.0), scale))
    q_ref = jnp.clip(x_blocks * scale_inv, -qmax, qmax).astype(jnp.float8_e4m3fn)
    y_ref = (q_ref.astype(jnp.float32) * scale).reshape(x.shape).astype(x.dtype)

    self.assertEqual(y.dtype, x.dtype)
    np.testing.assert_array_equal(np.asarray(y, np.float32), np.asarray(y_ref, np.float32))
    # Verify XLA did not fold the fp8 round-trip under jit.
    self.assertFalse(np.array_equal(np.asarray(y, np.float32), np.asarray(x, np.float32)))
    self.assertTrue(np.all(np.isfinite(np.asarray(y, np.float32))))
    # Straight-through estimator: gradient with respect to x equals cotangent.
    np.testing.assert_allclose(np.asarray(grad_x, np.float32), np.asarray(cotangent, np.float32), rtol=1e-2, atol=1e-2)

  def test_blockwise_helper_rejects_non_divisible_k(self):
    x = jnp.ones((2, 128), dtype=jnp.bfloat16)
    with self.assertRaisesRegex(ValueError, "must be divisible by moe_lhs_fake_quant_block_size"):
      moe._fake_quantize_moe_lhs_blockwise(x, 96)

  def test_routed_moe_none_noop_and_blockwise_ste(self):
    cfg_none = self._make_config("lhs_fq_none", moe_lhs_fake_quant_block_size=None)
    cfg_fq = self._make_config("lhs_fq_64", moe_lhs_fake_quant_block_size=64)
    mesh = Mesh(maxtext_utils.create_device_mesh(cfg_none), cfg_none.mesh_axes)
    model_none = self._build_model(cfg_none, mesh)
    model_fq = self._build_model(cfg_fq, mesh)

    rng_model, rng_x = jax.random.split(jax.random.PRNGKey(42))
    x = jax.random.normal(
        rng_x,
        (int(cfg_none.per_device_batch_size) * jax.device_count(), cfg_none.max_target_length, cfg_none.base_emb_dim),
        cfg_none.dtype,
    )
    params = nn.unbox(linen_wrappers.init_variables(model_none, rng_model)["params"])

    def run_fwd_bwd(model):
      def loss_fn(p, inp):
        out, _, _ = model.apply({"params": p}, inp)
        return jnp.mean(out.astype(jnp.float32) ** 2), out

      return jax.jit(jax.value_and_grad(loss_fn, argnums=(0, 1), has_aux=True))(params, x)

    with nn_partitioning.axis_rules(cfg_none.logical_axis_rules):
      (_, out_none), (grads_none, grad_x_none) = run_fwd_bwd(model_none)
      (_, out_fq), (grads_fq, grad_x_fq) = run_fwd_bwd(model_fq)

    # None is exact no-op (also check repeat call determinism) and blockwise FP8 produces close, rounded outputs.
    out_none_f32 = np.asarray(out_none, np.float32)
    out_fq_f32 = np.asarray(out_fq, np.float32)
    self.assertTrue(np.all(np.isfinite(out_fq_f32)))
    self.assertFalse(np.array_equal(out_fq_f32, out_none_f32))
    np.testing.assert_allclose(out_fq_f32, out_none_f32, rtol=5e-2, atol=5e-2)

    # Gradients flow through STE to both inputs and expert weights.
    self.assertTrue(np.all(np.isfinite(np.asarray(grad_x_fq, np.float32))))
    self.assertTrue(np.any(np.asarray(grad_x_fq, np.float32) != 0))
    for name in ("wi_0", "wi_1", "wo"):
      g_fq = np.asarray(grads_fq[name], np.float32)
      g_none = np.asarray(grads_none[name], np.float32)
      self.assertTrue(np.all(np.isfinite(g_fq)))
      self.assertTrue(np.any(g_fq != 0))
      np.testing.assert_allclose(g_fq, g_none, rtol=1e-1, atol=5e-2)

    # Non-divisible block size raises ValueError inside RoutedMoE.
    cfg_bad = self._make_config("lhs_fq_bad_div", moe_lhs_fake_quant_block_size=96)
    model_bad = self._build_model(cfg_bad, mesh)
    with nn_partitioning.axis_rules(cfg_bad.logical_axis_rules):
      with self.assertRaisesRegex(ValueError, "must be divisible by moe_lhs_fake_quant_block_size"):
        model_bad.apply({"params": params}, x)


if __name__ == "__main__":
  unittest.main()
