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

"""Unit tests for Gated RMSNorm custom VJP and Pallas kernel."""

from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from maxtext.m3.core.sharding import DefaultSharding
from maxtext.m3.models.qwen3_8_flash_next import gdn_rmsnorm_gated_pallas as rmg_pallas
from maxtext.m3.models.qwen3_8_flash_next.modeling_qwen3_8_flash_next import Qwen3_8RMSNormGated
from maxtext.m3.models.qwen3_8_flash_next.modeling_qwen3_8_flash_next import _rms_norm_gated_op


def _rel_l2(a, b):
  af = np.asarray(a, dtype=np.float32)
  bf = np.asarray(b, dtype=np.float32)
  return float(np.linalg.norm(af - bf) / (np.linalg.norm(bf) + 1e-12))


def _orig_autodiff_rms_norm_gated(x, gate, scale, eps, activation):
  orig_dtype = x.dtype
  x_f32 = x.astype(jnp.float32)
  variance = jnp.mean(jnp.square(x_f32), axis=-1, keepdims=True)
  x_norm = x_f32 * jax.lax.rsqrt(variance + eps)
  hidden = scale * x_norm.astype(orig_dtype)
  act_fn = jax.nn.sigmoid if activation == "sigmoid" else jax.nn.silu
  gate_act = act_fn(gate.astype(jnp.float32))
  return (hidden * gate_act).astype(orig_dtype)


@pytest.mark.parametrize("activation", ["silu", "sigmoid"])
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.bfloat16])
@pytest.mark.parametrize("shape", [(2, 16, 4, 128), (1, 13, 3, 128)])
def test_jax_vjp_and_pallas_match_original_autodiff(activation, dtype, shape):
  k0, k1, k2, k3 = jax.random.split(jax.random.PRNGKey(42), 4)
  x = jax.random.normal(k0, shape, dtype=dtype) * 0.7
  g = jax.random.normal(k1, shape, dtype=dtype) * 0.7
  sc = jnp.ones((shape[-1],), dtype=jnp.float32) + jax.random.normal(k2, (shape[-1],), dtype=jnp.float32) * 0.1
  dout = jax.random.normal(k3, shape, dtype=dtype) * 0.2

  def orig_loss(x_, g_, sc_):
    y = _orig_autodiff_rms_norm_gated(x_, g_, sc_, 1e-6, activation)
    return jnp.sum(y.astype(jnp.float32) * dout.astype(jnp.float32)), y

  def vjp_loss(x_, g_, sc_):
    y = _rms_norm_gated_op(x_, g_, sc_, 1e-6, activation)
    return jnp.sum(y.astype(jnp.float32) * dout.astype(jnp.float32)), y

  def pal_loss(x_, g_, sc_):
    y = rmg_pallas.rms_norm_gated_pallas(x_, g_, sc_, eps=1e-6, activation=activation, interpret=True)
    return jnp.sum(y.astype(jnp.float32) * dout.astype(jnp.float32)), y

  (_, y_ref), (dx_ref, dg_ref, dsc_ref) = jax.value_and_grad(orig_loss, argnums=(0, 1, 2), has_aux=True)(x, g, sc)
  (_, y_vjp), (dx_vjp, dg_vjp, dsc_vjp) = jax.value_and_grad(vjp_loss, argnums=(0, 1, 2), has_aux=True)(x, g, sc)
  (_, y_pal), (dx_pal, dg_pal, dsc_pal) = jax.value_and_grad(pal_loss, argnums=(0, 1, 2), has_aux=True)(x, g, sc)

  tol = 1e-5 if dtype == jnp.float32 else 2e-3
  for y, dx, dg, dsc in ((y_vjp, dx_vjp, dg_vjp, dsc_vjp), (y_pal, dx_pal, dg_pal, dsc_pal)):
    assert _rel_l2(y, y_ref) < tol
    assert _rel_l2(dx, dx_ref) < tol
    assert _rel_l2(dg, dg_ref) < tol
    assert _rel_l2(dsc, dsc_ref) < tol


@pytest.mark.parametrize("activation", ["silu", "sigmoid"])
def test_module_fwd_bwd_parity_across_all_kernels(activation):
  shape = (2, 12, 4, 128)
  k0, k1, k2 = jax.random.split(jax.random.PRNGKey(7), 3)
  x = jax.random.normal(k0, shape, dtype=jnp.bfloat16) * 0.5
  g = jax.random.normal(k1, shape, dtype=jnp.bfloat16) * 0.5
  dout = jax.random.normal(k2, shape, dtype=jnp.bfloat16) * 0.2

  mesh = jax.sharding.Mesh(np.asarray(jax.devices()[:1]), ("data",))

  def run_kernel(kernel_name):
    with jax.set_mesh(mesh):
      mod = Qwen3_8RMSNormGated(128, eps=1e-6, activation=activation, kernel=kernel_name)
      gd, params, rest = nnx.split(mod, nnx.Param, ...)

      def loss_fn(p, x_, g_):
        m = nnx.merge(gd, p, rest, copy=True)
        y = m(x_, g_)
        return jnp.sum(y.astype(jnp.float32) * dout.astype(jnp.float32)), y

      (_, y), (dp, dx, dg) = jax.value_and_grad(loss_fn, argnums=(0, 1, 2), has_aux=True)(params, x, g)
    return y, dp["scale"].get_value(), dx, dg

  y_jax, dsc_jax, dx_jax, dg_jax = run_kernel("jax")
  for mode in ("jax_vjp", "pallas"):
    y, dsc, dx, dg = run_kernel(mode)
    assert _rel_l2(y, y_jax) < 2e-3
    assert _rel_l2(dx, dx_jax) < 2e-3
    assert _rel_l2(dg, dg_jax) < 2e-3
    assert _rel_l2(dsc, dsc_jax) < 2e-3


def test_rms_norm_gated_pallas_sharded_mesh_with_sequence_axis_parity():
  if len(jax.devices()) < 8:
    pytest.skip("Need >=8 devices for (fsdp, context, tensor) mesh parity test")
  mesh = jax.sharding.Mesh(np.asarray(jax.devices()[:8]).reshape(2, 2, 2), ("fsdp", "context", "tensor"))
  shape = (4, 16, 4, 128)
  k0, k1, k2, k3 = jax.random.split(jax.random.PRNGKey(99), 4)
  x = jax.random.normal(k0, shape, dtype=jnp.bfloat16) * 0.7
  g = jax.random.normal(k1, shape, dtype=jnp.bfloat16) * 0.7
  sc = jnp.ones((128,), dtype=jnp.float32) + jax.random.normal(k2, (128,), dtype=jnp.float32) * 0.1
  dout = jax.random.normal(k3, shape, dtype=jnp.bfloat16) * 0.2

  def ref_loss(x_, g_, sc_):
    y = _orig_autodiff_rms_norm_gated(x_, g_, sc_, 1e-6, "silu")
    return jnp.sum(y.astype(jnp.float32) * dout.astype(jnp.float32)), y

  def pal_loss(x_, g_, sc_):
    y = rmg_pallas.rms_norm_gated_pallas(
        x_, g_, sc_, eps=1e-6, activation="silu", sharding=DefaultSharding(), interpret=True
    )
    return jnp.sum(y.astype(jnp.float32) * dout.astype(jnp.float32)), y

  with jax.set_mesh(mesh):
    (_, y_ref), (dx_ref, dg_ref, dsc_ref) = jax.jit(
        jax.value_and_grad(ref_loss, argnums=(0, 1, 2), has_aux=True)
    )(x, g, sc)
    (_, y_pal), (dx_pal, dg_pal, dsc_pal) = jax.jit(
        jax.value_and_grad(pal_loss, argnums=(0, 1, 2), has_aux=True)
    )(x, g, sc)

  assert _rel_l2(y_pal, y_ref) < 2e-3
  assert _rel_l2(dx_pal, dx_ref) < 2e-3
  assert _rel_l2(dg_pal, dg_ref) < 2e-3
  assert _rel_l2(dsc_pal, dsc_ref) < 2e-3
