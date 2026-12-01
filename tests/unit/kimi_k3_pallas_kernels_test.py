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

"""CPU interpret-mode numerical parity tests for Kimi-K3 Pallas TPU kernels."""

from absl.testing import absltest
from absl.testing import parameterized
import jax
from jax import lax
import jax.numpy as jnp
from jax.sharding import AxisType, NamedSharding, PartitionSpec as P
import numpy as np

from maxtext.kernels import attn_res_pallas
from maxtext.kernels import kda_boundary_pallas
from maxtext.kernels import situ_pallas
from maxtext.layers import linears
from maxtext.layers import attn_res


class KimiK3PallasKernelsTest(parameterized.TestCase):
  """Verifies forward and custom-VJP backward parity against pure-JAX references."""

  @parameterized.product(dtype=[jnp.float32, jnp.bfloat16], num_committed=[0, 1, 3, 5])
  def test_attn_res_pallas_fwd_bwd_parity(self, dtype, num_committed):
    rng = np.random.default_rng(0)
    b, s, m, d = 2, 16, 5, 256
    blocks = jnp.asarray(rng.standard_normal((b, s, m, d))).astype(dtype)
    prefix = jnp.asarray(rng.standard_normal((b, s, d))).astype(dtype)
    proj_w = jnp.asarray(rng.standard_normal((d, 1)) * 0.1).astype(dtype)
    norm_w = jnp.asarray(1.0 + rng.standard_normal((d,)) * 0.1).astype(dtype)
    ct = jnp.asarray(rng.standard_normal((b, s, d))).astype(dtype)
    nc = jnp.int32(num_committed)

    def ref_fn(bl, pr, pw, nw):
      y = attn_res._apply_attn_res_masked(pr, bl, nc, pw, nw, epsilon=1e-5)  # pylint: disable=protected-access
      return jnp.sum(y.astype(jnp.float32) * ct.astype(jnp.float32))

    def got_fn(bl, pr, pw, nw):
      y = attn_res_pallas.maybe_attn_res_pallas(pr, bl, pw, nw, epsilon=1e-5, num_committed=nc, interpret=True)
      self.assertIsNotNone(y)
      return jnp.sum(y.astype(jnp.float32) * ct.astype(jnp.float32))

    ref_y = attn_res._apply_attn_res_masked(prefix, blocks, nc, proj_w, norm_w, epsilon=1e-5)  # pylint: disable=protected-access
    got_y = attn_res_pallas.maybe_attn_res_pallas(
        prefix, blocks, proj_w, norm_w, epsilon=1e-5, num_committed=nc, interpret=True
    )
    atol = 1e-4 if dtype == jnp.float32 else 2e-2
    np.testing.assert_allclose(np.asarray(got_y.astype(jnp.float32)), np.asarray(ref_y.astype(jnp.float32)), atol=atol)

    _, ref_grads = jax.value_and_grad(ref_fn, argnums=(0, 1, 2, 3))(blocks, prefix, proj_w, norm_w)
    _, got_grads = jax.value_and_grad(got_fn, argnums=(0, 1, 2, 3))(blocks, prefix, proj_w, norm_w)
    for g_got, g_ref in zip(got_grads, ref_grads):
      np.testing.assert_allclose(
          np.asarray(g_got.astype(jnp.float32)),
          np.asarray(g_ref.astype(jnp.float32)),
          rtol=1e-2 if dtype == jnp.bfloat16 else 1e-4,
          atol=atol,
      )

  @parameterized.product(activation=["silu", "none"], use_mask=[False, True])
  def test_short_conv1d_pallas_fwd_bwd_parity(self, activation, use_mask):
    rng = np.random.default_rng(1)
    b, t, c, k = 2, 256, 256, 4
    x = jnp.asarray(rng.standard_normal((b, t, c))).astype(jnp.bfloat16)
    w = jnp.asarray(rng.standard_normal((k, 1, c)) * 0.5).astype(jnp.float32)
    ct = jnp.asarray(rng.standard_normal((b, t, c))).astype(jnp.bfloat16)
    mask = (jnp.arange(t)[None, :] < jnp.array([[200], [130]])) if use_mask else None

    def ref_fn(x_, w_):
      x32 = x_.astype(jnp.float32)
      if mask is not None:
        x32 = jnp.where(mask[..., None], x32, 0.0)
      xc = jnp.pad(x32, ((0, 0), (k - 1, 0), (0, 0)))
      y = lax.conv_general_dilated(
          xc, w_, window_strides=(1,), padding="VALID", dimension_numbers=("NWC", "WIO", "NWC"), feature_group_count=c
      )
      if activation == "silu":
        y = jax.nn.silu(y)
      return jnp.sum(y.astype(jnp.bfloat16).astype(jnp.float32) * ct.astype(jnp.float32))

    def got_fn(x_, w_):
      y = kda_boundary_pallas.maybe_short_conv1d_pallas(
          x_, w_, activation=activation, out_dtype=jnp.bfloat16, valid_mask=mask, interpret=True
      )
      self.assertIsNotNone(y)
      return jnp.sum(y.astype(jnp.float32) * ct.astype(jnp.float32))

    _, (rdx, rdw) = jax.value_and_grad(ref_fn, argnums=(0, 1))(x, w)
    _, (gdx, gdw) = jax.value_and_grad(got_fn, argnums=(0, 1))(x, w)
    np.testing.assert_allclose(
        np.asarray(gdx.astype(jnp.float32)), np.asarray(rdx.astype(jnp.float32)), atol=2e-2, rtol=1e-2
    )
    np.testing.assert_allclose(np.asarray(gdw), np.asarray(rdw), atol=1e-3, rtol=1e-3)

  def test_gated_rmsnorm_pallas_fwd_bwd_parity(self):
    rng = np.random.default_rng(2)
    b, t, h, d = 2, 16, 4, 128
    o = jnp.asarray(rng.standard_normal((b, t, h, d))).astype(jnp.bfloat16)
    g = jnp.asarray(rng.standard_normal((b, t, h, d))).astype(jnp.bfloat16)
    scale = jnp.asarray(1.0 + 0.1 * rng.standard_normal((d,))).astype(jnp.float32)
    ct = jnp.asarray(rng.standard_normal((b, t, h, d))).astype(jnp.bfloat16)

    def ref_fn(o_, g_, s_):
      o32 = o_.astype(jnp.float32)
      on = o32 * lax.rsqrt(jnp.mean(o32 * o32, axis=-1, keepdims=True) + 1e-5) * s_
      y = (on * jax.nn.sigmoid(g_.astype(jnp.float32))).astype(jnp.bfloat16)
      return jnp.sum(y.astype(jnp.float32) * ct.astype(jnp.float32))

    def got_fn(o_, g_, s_):
      y = kda_boundary_pallas.maybe_gated_rmsnorm_pallas(o_, g_, s_, epsilon=1e-5, out_dtype=jnp.bfloat16, interpret=True)
      self.assertIsNotNone(y)
      return jnp.sum(y.astype(jnp.float32) * ct.astype(jnp.float32))

    _, ref_g = jax.value_and_grad(ref_fn, argnums=(0, 1, 2))(o, g, scale)
    _, got_g = jax.value_and_grad(got_fn, argnums=(0, 1, 2))(o, g, scale)
    for a, b_ref in zip(got_g, ref_g):
      np.testing.assert_allclose(
          np.asarray(a.astype(jnp.float32)), np.asarray(b_ref.astype(jnp.float32)), atol=1e-2, rtol=1e-2
      )

  def test_explicit_sharding_multidevice_parity(self):
    if jax.device_count() < 4:
      self.skipTest("Needs 4 devices.")
    mesh = jax.make_mesh((2, 2), ("data", "fsdp"), axis_types=(AxisType.Explicit, AxisType.Explicit))
    rng = np.random.default_rng(3)
    with jax.set_mesh(mesh):
      b, s, m, d = 4, 16, 5, 256
      blocks = jax.device_put(
          jnp.asarray(rng.standard_normal((b, s, m, d))).astype(jnp.bfloat16),
          NamedSharding(mesh, P(("data", "fsdp"), None, None, None)),
      )
      prefix = jax.device_put(
          jnp.asarray(rng.standard_normal((b, s, d))).astype(jnp.bfloat16),
          NamedSharding(mesh, P(("data", "fsdp"), None, None)),
      )
      proj_w = jax.device_put(
          jnp.asarray(rng.standard_normal((d, 1)) * 0.1).astype(jnp.bfloat16),
          NamedSharding(mesh, P(None, None)),
      )
      norm_w = jax.device_put(
          jnp.asarray(1.0 + rng.standard_normal((d,)) * 0.1).astype(jnp.bfloat16),
          NamedSharding(mesh, P(None)),
      )
      got_y = jax.jit(
          lambda bl, pr, pw, nw: attn_res_pallas.maybe_attn_res_pallas(
              pr, bl, pw, nw, epsilon=1e-5, num_committed=jnp.int32(3), interpret=True
          )
      )(blocks, prefix, proj_w, norm_w)
      ref_y = jax.jit(
          lambda bl, pr, pw, nw: attn_res._apply_attn_res_masked(  # pylint: disable=protected-access
              pr, bl, jnp.int32(3), pw, nw, epsilon=1e-5
          )
      )(blocks, prefix, proj_w, norm_w)
      np.testing.assert_allclose(np.asarray(got_y.astype(jnp.float32)), np.asarray(ref_y.astype(jnp.float32)), atol=2e-2)

  def test_situ_weighted_pallas_fwd_bwd_parity(self):
    rng = np.random.default_rng(7)
    g = jnp.asarray(rng.standard_normal((256, 512))).astype(jnp.bfloat16)
    u = jnp.asarray(rng.standard_normal((256, 512))).astype(jnp.bfloat16)
    w = jnp.asarray(rng.uniform(0.1, 1.0, (256,))).astype(jnp.float32)
    dy = jnp.asarray(rng.standard_normal((256, 512))).astype(jnp.bfloat16)

    def ref_fn(ga, ua, wa):
      return (linears.situ_and_mul(ga, ua, dtype=ga.dtype) * wa[:, None]).astype(ga.dtype)

    def got_fn(ga, ua, wa):
      return situ_pallas.maybe_situ_weighted_pallas(ga, ua, wa, out_dtype=ga.dtype, interpret=True)

    ref_y, ref_vjp = jax.vjp(ref_fn, g, u, w)
    got_y, got_vjp = jax.vjp(got_fn, g, u, w)
    np.testing.assert_allclose(np.asarray(got_y.astype(jnp.float32)), np.asarray(ref_y.astype(jnp.float32)), atol=4e-2)
    for got_g, ref_g in zip(got_vjp(dy), ref_vjp(dy)):
      np.testing.assert_allclose(
          np.asarray(got_g.astype(jnp.float32)), np.asarray(ref_g.astype(jnp.float32)), atol=8e-2, rtol=2e-2
      )


if __name__ == "__main__":
  absltest.main()
