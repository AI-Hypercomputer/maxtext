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

"""CPU tests of the prefetched FP8 dense (kernel quantized and gathered once) with fake per-device FP8 ops.

Run with `XLA_FLAGS=--xla_force_host_platform_device_count=4`.
"""

import re
import unittest

import pytest
import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import NamedSharding, PartitionSpec as P

from maxtext.layers import te_fp8_dense


def _fake_ops() -> te_fp8_dense.Fp8DenseOps:
  """Unquantized activations/gradients and a dequantized kernel, so results match a plain einsum."""

  def ident(t, _):
    return t, t

  def kernel_tensor(data, scale_inv, dq_dtype, _):
    k = (data.astype(jnp.float32) * scale_inv[0]).astype(dq_dtype)
    return k, k

  def gemm(lhs, rhs, contracting_dims):
    return jax.lax.dot_general(lhs, rhs, (contracting_dims, ((), ())), preferred_element_type=jnp.float32).astype(
        lhs.dtype
    )

  return te_fp8_dense.Fp8DenseOps(quantize_x=ident, quantize_grad=ident, kernel_tensor=kernel_tensor, gemm=gemm)


def _mesh(shape, names):
  return jax.make_mesh(shape, names, axis_types=(jax.sharding.AxisType.Auto,) * len(shape))


def _global_fake_quant(kernel):
  amax = jnp.max(jnp.abs(kernel)).astype(jnp.float32).reshape((1,))
  scale = te_fp8_dense.current_scale_from_amax(amax, jnp.float8_e4m3fn)
  q = te_fp8_dense.quantize_with_scale(kernel, scale, jnp.float8_e4m3fn)
  return q, 1.0 / scale


def _strip(spec) -> tuple:
  spec = tuple(spec)
  while spec and spec[-1] is None:
    spec = spec[:-1]
  return spec


def _count(hlo: str, op: str) -> int:
  return len(re.findall(rf"= [^=]*? {op}(?:-start)?\(", hlo))


class Fp8ScaleTest(unittest.TestCase):

  def test_scale_matches_te_current_scaling(self):
    amax = jnp.array([0.0, jnp.inf, jnp.nan, 1.5, 448.0], jnp.float32)
    got = te_fp8_dense.current_scale_from_amax(amax, jnp.float8_e4m3fn)
    np.testing.assert_array_equal(np.asarray(got), np.array([1.0, 1.0, 1.0, 448.0 / 1.5, 1.0], np.float32))

  def test_quantize_saturates(self):
    x = jnp.array([1000.0, -1000.0, 1.0], jnp.float32)
    q = te_fp8_dense.quantize_with_scale(x, jnp.ones((1,)), jnp.float8_e4m3fn).astype(jnp.float32)
    np.testing.assert_array_equal(np.asarray(q), np.array([448.0, -448.0, 1.0], np.float32))


class PrefetchedFp8DenseTest(unittest.TestCase):

  CASES = (
      # (name, mesh shape, mesh names, kernel shape, kernel spec, x shape, x spec, num_contracting)
      ("ep4_2d", (4,), ("expert",), (64, 32), P("expert", None), (8, 16, 64), P("expert", None, None), 1),
      (
          "fsdp2_ep2_2d",
          (2, 2),
          ("fsdp", "expert"),
          (64, 32),
          P(("fsdp", "expert"), None),
          (8, 16, 64),
          P(("fsdp", "expert"), None, None),
          1,
      ),
      (
          "fsdp2_ep2_3d_out",
          (2, 2),
          ("fsdp", "expert"),
          (8, 16, 64),
          P(None, None, ("fsdp", "expert")),
          (4, 8, 8, 16),
          P("fsdp", "expert", None, None),
          2,
      ),
      (
          "data2_ep2_seq",
          (2, 2),
          ("data", "expert"),
          (64, 32),
          P("expert", None),
          (4, 16, 64),
          P("data", "expert", None),
          1,
      ),
  )

  def _setup(self, mesh_shape, names, kshape, kspec, xshape, xspec):
    mesh = _mesh(mesh_shape, names)
    k = jax.random.normal(jax.random.key(0), kshape, jnp.float32)
    x = jax.random.normal(jax.random.key(1), xshape, jnp.float32)
    k = jax.device_put(k, NamedSharding(mesh, kspec))
    x = jax.device_put(x, NamedSharding(mesh, xspec))
    return mesh, k, x

  @pytest.mark.scheduled_only
  def test_prefetch_matches_global_quantize(self):
    for name, mesh_shape, names, kshape, kspec, xshape, xspec, nc in self.CASES:
      with self.subTest(name):
        mesh, k, x = self._setup(mesh_shape, names, kshape, kspec, xshape, xspec)
        partial = te_fp8_dense.token_partial_axes(mesh, xspec, nc)
        pk = jax.jit(lambda k, m=mesh, s=kspec, p=partial: te_fp8_dense.prefetch_fp8_kernel(k, m, s, p))(k)
        q_ref, sinv_ref = _global_fake_quant(k)
        np.testing.assert_array_equal(np.asarray(pk.data.astype(jnp.float32)), np.asarray(q_ref.astype(jnp.float32)))
        np.testing.assert_allclose(np.asarray(pk.scale_inv), np.asarray(sinv_ref), rtol=0, atol=0)
        r = int(np.prod([mesh.shape[a] for a in partial]))
        self.assertEqual(pk.wgrad_carrier.shape, (r, *kshape))
        del x

  def test_fwd_bwd_match_reference_ci(self):
    """The FSDP x EP case of `test_fwd_bwd_match_reference` (which runs every case nightly)."""
    self._check_fwd_bwd(self.CASES[1:2])

  @pytest.mark.scheduled_only
  def test_fwd_bwd_match_reference(self):
    """Forward output and input/kernel gradients match a dequantized-kernel reference on every mesh case."""
    self._check_fwd_bwd(self.CASES)

  def _check_fwd_bwd(self, cases):
    """Checks `y`, `dx` and `dk` of the prefetched dense against the reference for each case in `cases`."""
    ops = _fake_ops()
    for name, mesh_shape, names, kshape, kspec, xshape, xspec, nc in cases:
      with self.subTest(name):
        mesh, k, x = self._setup(mesh_shape, names, kshape, kspec, xshape, xspec)
        partial = te_fp8_dense.token_partial_axes(mesh, xspec, nc)
        x_contract = tuple(range(x.ndim - nc, x.ndim))
        k_contract = tuple(range(nc))
        n_tok = x.ndim - nc
        cot = jax.random.normal(jax.random.key(2), xshape[:n_tok] + kshape[nc:], jnp.float32)

        def loss(x, k, mesh=mesh, kspec=kspec, xspec=xspec, partial=partial, nc=nc, cot=cot):
          pk = te_fp8_dense.prefetch_fp8_kernel(k, mesh, kspec, partial)
          y = te_fp8_dense.prefetched_fp8_dense(x, pk, mesh, xspec, num_contracting=nc, ops=ops)
          return jnp.sum(y * cot), y

        (_, y), (dx, dk) = jax.jit(jax.value_and_grad(loss, argnums=(0, 1), has_aux=True))(x, k)

        q_ref, sinv_ref = _global_fake_quant(k)
        k_deq = q_ref.astype(jnp.float32) * sinv_ref[0]
        y_ref = jax.lax.dot_general(x, k_deq, ((x_contract, k_contract), ((), ())))
        tok = tuple(range(n_tok))
        dx_ref = jax.lax.dot_general(cot, k_deq, ((tuple(range(n_tok, cot.ndim)), tuple(range(nc, k.ndim))), ((), ())))
        dk_ref = jax.lax.dot_general(x, cot, ((tok, tok), ((), ())))  # straight-through kernel gradient
        np.testing.assert_allclose(np.asarray(y), np.asarray(y_ref), rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(np.asarray(dx), np.asarray(dx_ref), rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(np.asarray(dk), np.asarray(dk_ref), rtol=1e-5, atol=1e-4)
        self.assertEqual(_strip(dk.sharding.spec), _strip(kspec))

  def test_shared_prefetch_gathers_and_reduces_once(self):
    """Two microbatches sharing one prefetch: 1 kernel all-gather and 1 reduce-scatter (vs 2 each)."""
    ops = _fake_ops()
    mesh, k, x = self._setup((4,), ("expert",), (64, 32), P("expert", None), (8, 16, 64), P("expert", None, None))
    xspec, kspec = P("expert", None, None), P("expert", None)
    x1 = x * 0.5
    partial = te_fp8_dense.token_partial_axes(mesh, xspec, 1)

    def dense(xi, pk):
      return te_fp8_dense.prefetched_fp8_dense(xi, pk, mesh, xspec, num_contracting=1, ops=ops)

    def loss_shared(x0, x1, k):
      pk = te_fp8_dense.prefetch_fp8_kernel(k, mesh, kspec, partial)
      return jnp.sum(dense(x0, pk) ** 2) + jnp.sum(dense(x1, pk) ** 2)

    def loss_per_call(x0, x1, k):
      pk0 = te_fp8_dense.prefetch_fp8_kernel(k, mesh, kspec, partial)
      pk1 = te_fp8_dense.prefetch_fp8_kernel(k, mesh, kspec, partial)
      return jnp.sum(dense(x0, pk0) ** 2) + jnp.sum(dense(x1, pk1) ** 2)

    counts = {}
    grads = {}
    for name, fn in (("shared", loss_shared), ("per_call", loss_per_call)):
      g = jax.jit(jax.grad(fn, argnums=2))
      hlo = g.lower(x, x1, k).compile().as_text()
      counts[name] = (_count(hlo, "all-gather"), _count(hlo, "reduce-scatter"), _count(hlo, "all-reduce"))
      grads[name] = g(x, x1, k)
    np.testing.assert_allclose(np.asarray(grads["shared"]), np.asarray(grads["per_call"]), rtol=1e-5, atol=1e-4)
    ag_s, rs_s, ar_s = counts["shared"]
    _, rs_p, _ = counts["per_call"]
    # Shared: one FP8 kernel all-gather, one weight-gradient reduce-scatter, and only the scalar amax all-reduce.
    self.assertEqual((ag_s, rs_s), (1, 1), counts)
    self.assertLessEqual(ar_s, 1, counts)
    # Separate prefetches reduce each microbatch's gradient on its own (XLA may still CSE the identical gathers).
    self.assertEqual(rs_p, 2, counts)

  def test_rejects_unsharded_token_axes_and_bad_carrier(self):
    ops = _fake_ops()
    mesh = _mesh((2, 2), ("tensor", "expert"))
    k = jnp.ones((64, 32), jnp.float32)
    with self.assertRaisesRegex(ValueError, "every mesh axis of size > 1"):
      te_fp8_dense.prefetch_fp8_kernel(k, mesh, P("expert", None), ("expert",))
    mesh4 = _mesh((4,), ("expert",))
    pk = te_fp8_dense.prefetch_fp8_kernel(k, mesh4, P("expert", None), ("expert",))
    bad = pk._replace(wgrad_carrier=pk.wgrad_carrier[:1])
    with self.assertRaisesRegex(ValueError, "wgrad_carrier shape"):
      te_fp8_dense.prefetched_fp8_dense(jnp.ones((8, 64)), bad, mesh4, P("expert", None), num_contracting=1, ops=ops)

  def test_maybe_wrapper_without_transformer_engine_returns_none(self):
    try:
      import transformer_engine  # pylint: disable=import-outside-toplevel,unused-import

      self.skipTest("TransformerEngine installed; covered by the GPU test.")
    except ImportError:
      pass
    mesh = _mesh((4,), ("expert",))
    with jax.set_mesh(mesh):
      out = te_fp8_dense.maybe_te_fp8_prefetched_dense(
          jnp.ones((8, 16, 64)), jnp.ones((64, 32)), ((2,), (0,)), ("embed", "mlp"), quantizer_set=None
      )
    self.assertIsNone(out)


if __name__ == "__main__":
  unittest.main()
