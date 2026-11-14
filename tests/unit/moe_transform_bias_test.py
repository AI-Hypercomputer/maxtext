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

"""Unit tests for RoutedMoE.transform_bias one-hot projection."""

import functools
from types import SimpleNamespace

from absl.testing import absltest
from absl.testing import parameterized
import flax.linen as nn
import jax
from jax.sharding import Mesh
from jax.sharding import PartitionSpec as P
import jax.numpy as jnp
from maxtext.layers import moe
import numpy as np
import qwix


class MoeTransformBiasTest(parameterized.TestCase):
  """Tests for the one-hot bias lookup behind RoutedMoE.transform_bias."""

  # pylint: disable=protected-access

  def test_transform_bias_uses_one_hot_lookup_only_on_tpu(self):
    experts_idx = jnp.array([0, 3, 7, 2, 5, 3], dtype=jnp.int32)
    bias = jax.random.normal(jax.random.PRNGKey(0), (8, 16), dtype=jnp.float32)
    for hardware, expect_matmul in (
        ("tpu", True),
        ("gpu", False),
        ("gpu_multiprocess", False),
        ("cpu", False),
    ):
      with self.subTest(hardware=hardware):
        module = SimpleNamespace(config=SimpleNamespace(hardware=hardware))
        out, out_none = moe.RoutedMoE.transform_bias(module, experts_idx, bias, None)
        self.assertIsNone(out_none)
        np.testing.assert_array_equal(np.asarray(out), np.asarray(bias[experts_idx]))
        primitives = {
            eqn.primitive.name
            for eqn in jax.make_jaxpr(lambda b, m=module: moe.RoutedMoE.transform_bias(m, experts_idx, b))(bias).eqns
        }
        self.assertEqual("dot_general" in primitives, expect_matmul)
        self.assertEqual("gather" in primitives, not expect_matmul)

  @parameterized.product(
      dtype=[jnp.bfloat16, jnp.float16, jnp.float32],
      num_experts=[8, 32],
      idx_shape=[(128,), (16, 8)],
  )
  def test_transform_bias_fwd_and_bwd_parity(self, dtype, num_experts, idx_shape):
    key = jax.random.PRNGKey(0)
    k_idx, k_b0, k_b1, k_c0, k_c1 = jax.random.split(key, 5)
    experts_idx = jax.random.randint(k_idx, idx_shape, 0, num_experts, dtype=jnp.int32)
    b0 = jax.random.normal(k_b0, (num_experts, 64), dtype=dtype)
    b1 = jax.random.normal(k_b1, (num_experts, 48), dtype=dtype)
    cot0 = jax.random.normal(k_c0, (*idx_shape, 64), dtype=dtype)
    cot1 = jax.random.normal(k_c1, (*idx_shape, 48), dtype=dtype)

    out0, out_none, out1 = moe._one_hot_bias_lookup(experts_idx, b0, None, b1)
    self.assertIsNone(out_none)
    np.testing.assert_array_equal(np.asarray(out0), np.asarray(b0[experts_idx]))
    np.testing.assert_array_equal(np.asarray(out1), np.asarray(b1[experts_idx]))

    def loss_opt(b0_, b1_):
      t0, _, t1 = moe._one_hot_bias_lookup(experts_idx, b0_, None, b1_)
      assert t0 is not None and t1 is not None
      return jnp.sum(t0 * cot0, dtype=jnp.float32) + jnp.sum(t1 * cot1, dtype=jnp.float32)

    def loss_ref(b0_f32, b1_f32):
      return jnp.sum(b0_f32[experts_idx] * cot0.astype(jnp.float32)) + jnp.sum(
          b1_f32[experts_idx] * cot1.astype(jnp.float32)
      )

    db0_opt, db1_opt = jax.jit(jax.grad(loss_opt, argnums=(0, 1)))(b0, b1)
    db0_ref, db1_ref = jax.jit(jax.grad(loss_ref, argnums=(0, 1)))(b0.astype(jnp.float32), b1.astype(jnp.float32))
    self.assertEqual(db0_opt.dtype, dtype)
    self.assertEqual(db1_opt.dtype, dtype)
    tol = 1e-2 if dtype in (jnp.bfloat16, jnp.float16) else 1e-5
    np.testing.assert_allclose(
        np.asarray(db0_opt, np.float32),
        np.asarray(db0_ref.astype(dtype), np.float32),
        rtol=tol,
        atol=tol,
    )
    np.testing.assert_allclose(
        np.asarray(db1_opt, np.float32),
        np.asarray(db1_ref.astype(dtype), np.float32),
        rtol=tol,
        atol=tol,
    )

  def test_transform_bias_shard_map_check_vma(self):
    devices = np.array(jax.devices())
    n_dev = devices.size
    if n_dev >= 2 and n_dev % 2 == 0:
      mesh = Mesh(devices.reshape(2, n_dev // 2), ("fsdp", "tensor"))
      fsdp_size = 2
    else:
      mesh = Mesh(devices.reshape(n_dev, 1), ("fsdp", "tensor"))
      fsdp_size = n_dev
    experts_idx = jax.device_put(
        jax.random.randint(jax.random.PRNGKey(1), (fsdp_size * 16,), 0, 8, dtype=jnp.int32),
        jax.sharding.NamedSharding(mesh, P("fsdp")),
    )
    bias = jax.device_put(
        jax.random.normal(jax.random.PRNGKey(2), (8, 64), dtype=jnp.bfloat16),
        jax.sharding.NamedSharding(mesh, P(None, "tensor")),
    )
    cot = jax.device_put(
        jax.random.normal(jax.random.PRNGKey(3), (fsdp_size * 16, 64), dtype=jnp.bfloat16),
        jax.sharding.NamedSharding(mesh, P("fsdp", "tensor")),
    )

    @functools.partial(
        jax.shard_map,
        mesh=mesh,
        in_specs=(P("fsdp"), P(None, "tensor")),
        out_specs=P("fsdp", "tensor"),
        check_vma=True,
    )
    def run_opt(idx, b):
      (out,) = moe._one_hot_bias_lookup(idx, b)
      assert out is not None
      return out

    @functools.partial(
        jax.shard_map,
        mesh=mesh,
        in_specs=(P("fsdp"), P(None, "tensor")),
        out_specs=P("fsdp", "tensor"),
        check_vma=True,
    )
    def run_ref(idx, b):
      return b[idx]

    y_opt, vjp_opt = jax.vjp(run_opt, experts_idx, bias)
    y_ref, vjp_ref = jax.vjp(run_ref, experts_idx, bias)
    np.testing.assert_array_equal(np.asarray(y_opt), np.asarray(y_ref))
    _, db_opt = vjp_opt(cot)
    _, db_ref = vjp_ref(cot)
    np.testing.assert_allclose(
        np.asarray(db_opt, np.float32),
        np.asarray(db_ref, np.float32),
        rtol=1e-2,
        atol=1e-2,
    )

  def test_transform_bias_bypasses_qwix_interception(self):
    class _DummyBiasModule(nn.Module):
      """Minimal module holding a bias parameter to test Qwix dot_general interception."""

      @nn.compact
      def __call__(self, experts_idx):  # pylint: disable=arguments-differ
        bias = self.param(
            "wi_0_bias",
            lambda rng, shape: jnp.linspace(0.1234567, 1.9876543, int(np.prod(shape)), dtype=jnp.float32).reshape(shape),
            (8, 16),
        )

        @jax.checkpoint
        def _rematted(idx, b):
          (out,) = moe._one_hot_bias_lookup(idx, b)
          return out

        return _rematted(experts_idx, bias)

    experts_idx = jnp.array([0, 3, 7, 2, 5, 3], dtype=jnp.int32)
    cot = jnp.linspace(-0.7654321, 1.3456789, 6 * 16, dtype=jnp.float32).reshape(6, 16)
    ref_mod = _DummyBiasModule()
    params = ref_mod.init(jax.random.PRNGKey(0), experts_idx)

    rule = qwix.QtRule(
        module_path=".*",
        weight_qtype=jnp.float8_e4m3fn,
        act_qtype=jnp.float8_e4m3fn,
        bwd_qtype=jnp.float8_e5m2,
        op_names=("dot_general",),
    )
    q_mod = qwix.quantize_model(ref_mod, qwix.QtProvider([rule]))
    q_params = q_mod.init(jax.random.PRNGKey(0), experts_idx)

    def loss_and_out(mod, p):
      out = mod.apply(p, experts_idx)
      return jnp.sum(out * cot), out

    (_, ref_out), ref_grads = jax.jit(jax.value_and_grad(functools.partial(loss_and_out, ref_mod), has_aux=True))(params)
    (_, q_out), q_grads = jax.jit(jax.value_and_grad(functools.partial(loss_and_out, q_mod), has_aux=True))(q_params)
    np.testing.assert_array_equal(np.asarray(q_out), np.asarray(ref_out))
    np.testing.assert_array_equal(
        np.asarray(q_grads["params"]["wi_0_bias"]),
        np.asarray(ref_grads["params"]["wi_0_bias"]),
    )


if __name__ == "__main__":
  absltest.main()
