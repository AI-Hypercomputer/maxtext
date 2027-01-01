# Copyright 2023–2027 Google LLC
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

"""TPU tests: 3D-layout gmm_v2 / tgmm_v2 match the 2D kernels (bf16 and fp8); gmm_v2 is exact on a partial last K tile."""

import functools

from absl.testing import absltest
from absl.testing import parameterized
import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import numpy as np
import qwix
import qwix.pallas as qpl

from maxtext.kernels.megablox import ops
from maxtext.kernels.megablox import pallas_mosaic_tpu_v2_gmm_kernel as gmm_v2
from maxtext.kernels.megablox import pallas_mosaic_tpu_v2_tgmm_kernel as tgmm_v2
from maxtext.kernels.ragged import ragged_sort_tc
import pytest

pytestmark = pytest.mark.tpu_only  # Pallas TPU kernels.

FP8 = jnp.float8_e4m3fn
# D=3072 (d0=24 > 16, 24 % 8 == 0) is the smallest width exercising the chunked 3D-lhs K-tile path (3 chunks of d0=8).
M, D, F, E = 1024, 3072, 512, 4
GROUP_SIZES = np.array([150, 0, 537, 130], np.int32)  # sum 817 < M: empty group, multi-tile (>512), padding rows.


def _to3d(x):
  return x.reshape(x.shape[0], -1, 128)


def _rand(key, shape, dtype, scale=1.0):
  return (jax.random.normal(key, shape, jnp.float32) * scale).astype(dtype)


def _f32(x):
  return np.asarray(x.astype(jnp.float32))


def _assert_close_chunked_k(got, want, rtol=2e-2, max_mismatch_frac=None):
  """For outputs of the chunked 3D-lhs path (8-bit operands, 3D lhs K tile D=3072).

  The kernel relayouts that K tile in D0 chunks and accumulates the chunk matmuls;
  on some TPU generations this rounds differently from one K-wide matmul (about one
  bf16 ulp on a few elements), so compare with a tolerance instead of bit-exactly.
  """
  g, w = _f32(got), _f32(want)
  np.testing.assert_allclose(g, w, rtol=rtol, atol=rtol * float(np.max(np.abs(w))))
  if max_mismatch_frac is not None:
    assert np.mean(g != w) <= max_mismatch_frac, np.mean(g != w)


class Gmm3dTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    self.assertEqual(jax.devices()[0].platform, "tpu")
    self.gs = jnp.asarray(GROUP_SIZES)

  @parameterized.parameters(("bfloat16", 1024), ("float8_e4m3fn", D))
  def test_gmm_3d_lhs(self, lhs_dtype, tile_k):
    """wi fwd (fp8 tokens x fp8 weight) / wo dlhs: 3D lhs, 2D out."""
    lhs_dtype = jnp.dtype(lhs_dtype)
    d_k = 2048 if tile_k == 1024 else D
    k0, k1, k2 = jax.random.split(jax.random.key(0), 3)
    lhs = _rand(k0, (M, d_k), lhs_dtype, 4.0)
    rhs = _rand(k1, (E, d_k, F), FP8 if lhs_dtype == FP8 else jnp.bfloat16, 4.0)
    rhs_scale = None
    if lhs_dtype == FP8:
      rhs_scale = jnp.abs(_rand(k2, (E, 1, 1, F), jnp.float32)) * 0.01
    tiles = gmm_v2.TileSizes(tile_m=512, tile_k=tile_k, tile_n=512)
    f = functools.partial(gmm_v2.gmm_v2, tile_info=tiles, preferred_element_type=jnp.bfloat16, maybe_quantize_lhs=False)
    want = jax.jit(f)(lhs, rhs, self.gs, rhs_scale)
    got = jax.jit(f)(_to3d(lhs), rhs, self.gs, rhs_scale)
    if lhs_dtype == FP8 and tile_k == D:
      _assert_close_chunked_k(got, want, max_mismatch_frac=1e-3)
    else:
      np.testing.assert_array_equal(_f32(got), _f32(want))
    self.assertTrue(np.all(_f32(got)[GROUP_SIZES.sum() :] == 0))

  @parameterized.parameters(("bfloat16", 1024, True), ("float8_e4m3fn", 1536, False))
  def test_gmm_3d_out(self, lhs_dtype, tile_n, quantize_lhs):
    """wo fwd (bf16 act, quantized in-kernel) / wi dlhs (fp8 grad): 2D lhs, 3D bf16 out."""
    lhs_dtype = jnp.dtype(lhs_dtype)
    if quantize_lhs and lhs_dtype == FP8:
      self.skipTest("fp8 lhs is already quantized")
    k0, k1, k2 = jax.random.split(jax.random.key(1), 3)
    lhs = _rand(k0, (M, F), lhs_dtype, 4.0)
    rhs_q = lhs_dtype == FP8 or quantize_lhs
    rhs = _rand(k1, (E, F, D), FP8 if rhs_q else jnp.bfloat16, 4.0)
    rhs_scale = jnp.abs(_rand(k2, (E, 1, 1, D), jnp.float32)) * 0.01 if rhs_q else None
    lhs_scale = jnp.full((1, 1), 0.02, jnp.float32) if quantize_lhs else None
    tiles = gmm_v2.TileSizes(tile_m=512, tile_k=F, tile_n=tile_n)
    f = functools.partial(
        gmm_v2.gmm_v2, tile_info=tiles, preferred_element_type=jnp.bfloat16, maybe_quantize_lhs=quantize_lhs
    )
    want = jax.jit(f)(lhs, rhs, self.gs, rhs_scale, lhs_scale=lhs_scale)
    got = jax.jit(functools.partial(f, out_is_3d=True))(lhs, rhs, self.gs, rhs_scale, lhs_scale=lhs_scale)
    self.assertEqual(got.shape, (M, D // 128, 128))
    np.testing.assert_array_equal(_f32(got.reshape(M, D)), _f32(want))

  def test_gmm_3d_lhs_and_out(self):
    """dx = dgate @ W^T with 3D in and 3D out (both D-sized)."""
    d_1024 = 2048
    k0, k1 = jax.random.split(jax.random.key(2))
    lhs = _rand(k0, (M, d_1024), jnp.bfloat16)
    rhs = _rand(k1, (E, d_1024, d_1024), jnp.bfloat16, 0.05)
    tiles = gmm_v2.TileSizes(tile_m=256, tile_k=1024, tile_n=1024)
    f = functools.partial(gmm_v2.gmm_v2, tile_info=tiles, preferred_element_type=jnp.bfloat16)
    want = jax.jit(f)(lhs, rhs, self.gs)
    got = jax.jit(functools.partial(f, out_is_3d=True))(_to3d(lhs), rhs, self.gs)
    np.testing.assert_array_equal(_f32(got.reshape(M, d_1024)), _f32(want))

  def test_gmm_3d_lhs_full_k_wi_fwd(self):
    """wi fwd tiles 512 / 3072 / 1024 (fp8): the 3D lhs K tile is relayouted in chunks."""
    k0, k1, k2 = jax.random.split(jax.random.key(7), 3)
    f_mlp = 1024
    lhs = _rand(k0, (M, D), FP8, 4.0)
    rhs = _rand(k1, (E, D, f_mlp), FP8, 4.0)
    rhs_scale = jnp.abs(_rand(k2, (E, 1, 1, f_mlp), jnp.float32)) * 0.01
    tiles = gmm_v2.TileSizes(tile_m=512, tile_k=D, tile_n=f_mlp)
    f = functools.partial(gmm_v2.gmm_v2, tile_info=tiles, preferred_element_type=jnp.bfloat16, maybe_quantize_lhs=False)
    want = jax.jit(f)(lhs, rhs, self.gs, rhs_scale)
    got = jax.jit(f)(_to3d(lhs), rhs, self.gs, rhs_scale)
    _assert_close_chunked_k(got, want, max_mismatch_frac=1e-3)
    self.assertTrue(np.all(_f32(got)[GROUP_SIZES.sum() :] == 0))

  @parameterized.parameters(("bfloat16", "lhs", 1024), ("float8_e4m3fn", "rhs", 1536))
  def test_tgmm_3d(self, dtype, which, tile):
    """dWi (3D lhs tokens) / dWo (3D rhs grad)."""
    dtype = jnp.dtype(dtype)
    k0, k1 = jax.random.split(jax.random.key(3))
    x = _rand(k0, (M, D), dtype, 4.0)
    y = _rand(k1, (M, F), dtype, 4.0)
    # Keep the (double-buffered f32) output tile within VMEM for full-D tiles.
    tm, tf = (512, F) if tile < D else (256, 256)
    if which == "lhs":
      lhs, rhs = x, y
      tiles = gmm_v2.TileSizes(tile_m=tm, tile_k=tile, tile_n=tf)
      lhs3, rhs3 = _to3d(lhs), rhs
    else:
      lhs, rhs = y, x
      tiles = gmm_v2.TileSizes(tile_m=tm, tile_k=tf, tile_n=tile)
      lhs3, rhs3 = lhs, _to3d(rhs)
    f = functools.partial(tgmm_v2.tgmm_v2, num_actual_groups=E, tile_info=tiles, preferred_element_type=jnp.float32)
    want = jax.jit(f)(lhs, rhs, self.gs)
    got = jax.jit(f)(lhs3, rhs3, self.gs)
    np.testing.assert_array_equal(np.asarray(got), np.asarray(want))

  @parameterized.parameters(("bfloat16", 1024), ("float8_e4m3fn", D))
  def test_gmm_3d_lhs_transpose_rhs(self, lhs_dtype, tile_k):
    """wo dlhs with native transpose_rhs: 3D lhs (the 3D grad), rhs [g, n, k] contracted on its last dim."""
    lhs_dtype = jnp.dtype(lhs_dtype)
    d_k = 2048 if tile_k == 1024 else D
    k0, k1 = jax.random.split(jax.random.key(8))
    lhs = _rand(k0, (M, d_k), lhs_dtype, 4.0)
    # wo [g, mlp, emb]: dlhs = grad @ wo^T (fp8 grad x fp8 weight, or bf16 x bf16).
    rhs_t = _rand(k1, (E, F, d_k), FP8 if lhs_dtype == FP8 else jnp.bfloat16, 0.05 if lhs_dtype != FP8 else 4.0)
    tiles = gmm_v2.TileSizes(tile_m=512, tile_k=tile_k, tile_n=F)
    f = functools.partial(gmm_v2.gmm_v2, tile_info=tiles, preferred_element_type=jnp.bfloat16, maybe_quantize_lhs=False)
    want = jax.jit(f)(lhs, rhs_t.swapaxes(1, 2), self.gs)
    got = jax.jit(functools.partial(f, transpose_rhs=True))(_to3d(lhs), rhs_t, self.gs)
    if lhs_dtype == FP8 and tile_k == D:
      _assert_close_chunked_k(got, want, max_mismatch_frac=1e-3)
    else:
      np.testing.assert_array_equal(_f32(got), _f32(want))

  @parameterized.parameters((1024, "bfloat16", False), (1536, "float32", True))
  def test_gmm_3d_out_partial_sum(self, tile_n, ps_dtype, transpose_rhs):
    """wi_0 dlhs accumulated onto the wi_1 dlhs (3D partial_sum), optionally with native transpose_rhs."""
    ps_dtype = jnp.dtype(ps_dtype)
    k0, k1, k2 = jax.random.split(jax.random.key(9), 3)
    lhs = _rand(k0, (M, F), FP8, 4.0)
    rhs_t = _rand(k1, (E, D, F), jnp.bfloat16, 0.05)  # wi [g, emb, mlp]: dlhs = grad @ wi^T.
    ps = _rand(k2, (M, D), ps_dtype)
    lhs_scale = jnp.full((1, 1), 0.02, jnp.float32)
    tiles = gmm_v2.TileSizes(tile_m=256, tile_k=F, tile_n=tile_n)
    f = functools.partial(gmm_v2.gmm_v2, tile_info=tiles, preferred_element_type=ps_dtype, maybe_quantize_lhs=False)
    rhs = rhs_t if transpose_rhs else rhs_t.swapaxes(1, 2)
    want = jax.jit(functools.partial(f, transpose_rhs=transpose_rhs))(
        lhs, rhs, self.gs, partial_sum=ps, lhs_scale=lhs_scale
    )
    got = jax.jit(functools.partial(f, transpose_rhs=transpose_rhs, out_is_3d=True))(
        lhs, rhs, self.gs, partial_sum=_to3d(ps), lhs_scale=lhs_scale
    )
    self.assertEqual(got.shape, (M, D // 128, 128))
    np.testing.assert_array_equal(_f32(got.reshape(M, D)), _f32(want))

  @parameterized.parameters(("1024", "none"), ("window", "all"))
  def test_ops_gmm_3d_vjp(self, tiles, option):
    """ops.gmm custom VJP (fp8 QArray lhs path as in moe) with 3D lhs / out, alone and with the gmm options.

    accumulate_wi_dlhs: the wi_0 gmm returns its lhs for wi_1 and accumulates its dlhs onto wi_1's (partial_sum);
    dlhs_transpose_rhs: native transpose_rhs in the dlhs gmms; chunk_wgrad: two token chunks where the first
    returns the (quantized) weights it consumed and the second reuses them (tgmm partial_sum).
    """
    accum_wi = option in ("accumulate_wi_dlhs", "all")
    dlhs_tr = option in ("dlhs_transpose_rhs", "all")
    chunk_wgrad = option in ("chunk_wgrad", "all")
    rule = qwix.QtRule(
        weight_qtype=FP8,
        act_qtype=FP8,
        bwd_qtype=FP8,
        weight_calibration_method="fixed,-224,224",
        act_calibration_method="fixed,-224,224",
        bwd_calibration_method="fixed,0.00125",
        disable_channelwise_axes=True,
    )
    k0, k1, k2, k3, k4 = jax.random.split(jax.random.key(4), 5)
    x = _rand(k0, (M, D), jnp.bfloat16)
    w0 = _rand(k1, (E, D, F), jnp.bfloat16, 0.05)
    w1 = _rand(k4, (E, D, F), jnp.bfloat16, 0.05)
    wo = _rand(k2, (E, F, D), jnp.bfloat16, 0.05)
    douts = [_rand(k, (M, D), jnp.bfloat16, 1e-3) for k in jax.random.split(k3, 2)]
    if tiles == "window":
      # Embed tiles 1536 / 768 (tile_d0 12 / 6): full-D0 window blocks (6 hits sub-word fp8 load boundaries).
      tiling = (512, D, 512, 512, 512, 1536, 512, 768, 512)
      tiling_o = (512, 512, 1536, 512, 768, 512, 512, 512, 768)
    else:
      tiling = (512, D, 512, 512, 512, 1024, 512, 1024, 512)
      tiling_o = (512, 512, 1024, 512, 1024, 512, 512, 512, 1024)
    xq2 = qpl.quantize(x, FP8, channelwise_axes=[], calibration_method="fixed,-224,224")
    xq3 = qpl.QArray(qvalue=_to3d(xq2.qvalue), scale=xq2.scale, zero_point=None, qtype=xq2.qtype)
    common = {
        "preferred_element_type": jnp.bfloat16,
        "use_qwix_quantization": True,
        "qwix_rule": rule,
        "use_tokamax_backend": True,
        "use_gmm_v2": True,
        "use_dlhs_transpose_rhs": dlhs_tr,
        "fuse_dlhs_scale": accum_wi,
    }

    def chunk(xq, w0, w1, wo, is3d, return_rhs):
      def mm(lhs, w, tiling, **kw):
        out = ops.gmm(lhs, w, self.gs, tiling=tiling, return_rhs=return_rhs, **kw, **common)
        return out if return_rhs else (out, w)

      x1 = xq
      if accum_wi:
        res = ops.gmm(xq, w0, self.gs, tiling=tiling, return_lhs=True, return_rhs=return_rhs, **common)
        h0, x1, w0 = res if return_rhs else (*res, w0)
      else:
        h0, w0 = mm(xq, w0, tiling)
      h1, w1 = mm(x1, w1, tiling)
      h = (jax.nn.silu(h0.astype(jnp.float32)) * h1.astype(jnp.float32)).astype(jnp.bfloat16)
      out, wo = mm(h, wo, tiling_o, out_is_3d=is3d)
      return out, (w0, w1, wo)

    def fwd(xq, w0, w1, wo, is3d):
      if not chunk_wgrad:
        return (chunk(xq, w0, w1, wo, is3d, False)[0],)
      out_a, (w0, w1, wo) = chunk(xq, w0, w1, wo, is3d, True)
      out_b, _ = chunk(xq, w0, w1, wo, is3d, False)
      return out_a, out_b

    def run(xq, is3d):
      def f(xq, w0, w1, wo):
        outs, vjp = jax.vjp(lambda *a: fwd(*a, is3d), xq, w0, w1, wo)
        cts = tuple(_to3d(d) if is3d else d for d in douts[: len(outs)])
        return outs, vjp(cts)

      return jax.jit(f)(xq, w0, w1, wo)

    outs2, (dx2, dw02, dw12, dwo2) = run(xq2, False)
    outs3, (dx3, dw03, dw13, dwo3) = run(xq3, True)
    for out3, out2 in zip(outs3, outs2):
      self.assertEqual(out3.shape, (M, D // 128, 128))
      _assert_close_chunked_k(out3.reshape(M, D), out2)
    # The wi fwd (tile_k D=3072, fp8 x fp8) takes the chunked path; its rounding propagates to all outputs.
    dx3_deq = dx3.qvalue.reshape(M, D).astype(jnp.float32) * dx3.scale
    dx2_deq = dx2.qvalue.astype(jnp.float32) * dx2.scale
    _assert_close_chunked_k(dx3_deq, dx2_deq, rtol=0.15)  # fp8 qvalue: ~1 e4m3 ulp.
    _assert_close_chunked_k(dw03, dw02)
    _assert_close_chunked_k(dw13, dw12)
    _assert_close_chunked_k(dwo3, dwo2)
    self.assertGreater(float(jnp.max(jnp.abs(dx2.qvalue.astype(jnp.float32)))), 0.0)

  def test_tc_sort_unsort_3d(self):
    """TC ragged sort -> weights on activation -> unsort: keep_3d matches 2D (values and grads)."""
    n_tok, topk, n_exp, buf = 512, 8, 16, 3072  # buf < n_tok * topk: truncated buffer.
    k0, k1, k2 = jax.random.split(jax.random.key(5), 3)
    h = _rand(k0, (n_tok, D), jnp.bfloat16)
    idx = jax.random.randint(k1, (n_tok, topk), 0, n_exp, jnp.int32)
    w = jax.nn.softmax(jax.random.normal(k2, (n_tok, topk), jnp.float32), axis=-1)

    def f(h, w, keep_3d):
      x, gs, _, routing = ragged_sort_tc.ring_ragged_sort_tc(
          h, idx, n_exp, topk, "ep", 1, buf, flatten_block_size=256, keep_3d=keep_3d
      )
      w_rows = ragged_sort_tc.tc_buffer_row_weights(routing, w.reshape(-1), x.shape[0])
      w_rows = w_rows.reshape(-1, *([1] * (x.ndim - 1)))
      y = (x.astype(jnp.float32) * w_rows).astype(x.dtype)
      out = ragged_sort_tc.ring_ragged_unsort_tc(y, routing, topk, w.reshape(-1), flatten_block_size=256, prescaled=True)
      return out, gs

    def run(keep_3d):
      def g(h, w):
        (out, gs), vjp = jax.vjp(lambda a, b: f(a, b, keep_3d), h, w)
        ct = jnp.ones_like(out) * 0.01
        return out, gs, vjp((ct, np.zeros(gs.shape, jax.dtypes.float0)))

      return jax.jit(g)(h, w)

    out2, gs2, (dh2, dw2) = run(False)
    out3, gs3, (dh3, dw3) = run(True)
    np.testing.assert_array_equal(np.asarray(gs3), np.asarray(gs2))
    np.testing.assert_array_equal(_f32(out3), _f32(out2))
    np.testing.assert_array_equal(_f32(dh3), _f32(dh2))
    # dw reduces ct * x over the hidden dim, which XLA orders differently for [cap, 24, 128] vs
    # [cap, 3072] (in moe the weights multiply the 2D (cap, mlp) activation, so this is test-only).
    np.testing.assert_allclose(np.asarray(dw3), np.asarray(dw2), rtol=1e-5, atol=1e-6)
    self.assertGreater(float(jnp.max(jnp.abs(out2.astype(jnp.float32)))), 0.0)

  @parameterized.parameters((True,))
  def test_shared_fixed_scale_bwd_is_bit_exact(self, use_gmm_v2):
    """Flag 1 (shared lhs/rhs fixed scale + shared quantized grad) is bit-identical to the unshared bwd.

    "fixed,-224,224" and "fixed,-224.0,224.0" give the same qwix scale, but _lhs_rhs_share_fixed_scale compares
    the strings, so the second spelling turns the shortcut (and share_quantized_grad) off without mocking.
    """
    if use_gmm_v2 and pltpu.get_tpu_info().fp8_ops_per_second == 0:
      self.skipTest("A fixed act scale in gmm_v2 needs fp8 matmul hardware.")
    m_sz, d_sz, f_sz = 512, 1024, 256
    gs = np.array([100, 0, 157, 140], np.int32)  # sum 397 < m_sz: empty group + padding rows.
    gs_jnp = jnp.asarray(gs)
    k0, k1 = jax.random.split(jax.random.key(11))
    lhs = _rand(k0, (m_sz, d_sz), jnp.bfloat16)
    rhs = _rand(k1, (E, d_sz, f_sz), jnp.bfloat16, 0.05)
    tiling = (128, 1024, 256, 128, 256, 256, 128, 256, 256)

    def rule(act_cal):
      return qwix.QtRule(
          weight_qtype=FP8,
          act_qtype=FP8,
          bwd_qtype=jnp.float8_e5m2,
          weight_calibration_method="fixed,-224,224",
          act_calibration_method=act_cal,  # same scale, different string
          bwd_calibration_method="fixed,-64,64",
      )

    def loss(lhs, rhs, r):
      out = ops.gmm(
          lhs,
          rhs,
          gs_jnp,
          tiling=tiling,
          preferred_element_type=jnp.bfloat16,
          use_qwix_quantization=True,
          qwix_rule=r,
          use_tokamax_backend=True,
          use_gmm_v2=use_gmm_v2,
      )
      return jnp.sum(out.astype(jnp.float32) ** 2)

    grad_fn = jax.jit(jax.grad(loss, argnums=(0, 1)), static_argnums=2)
    dlhs_on, drhs_on = grad_fn(lhs, rhs, rule("fixed,-224,224"))
    dlhs_off, drhs_off = grad_fn(lhs, rhs, rule("fixed,-224.0,224.0"))
    # Rows past sum(group_sizes) are padding the gmm backward may leave unwritten (garbage), so compare valid rows.
    valid = int(gs.sum())
    for on, off in ((dlhs_on[:valid], dlhs_off[:valid]), (drhs_on, drhs_off)):
      self.assertTrue(bool(jnp.any(on != 0)))
      np.testing.assert_array_equal(_f32(on), _f32(off))


K_TAIL_G, K_TAIL_M, K_TAIL_N = 8, 512, 256
# sum 211 < K_TAIL_M: padding rows, one empty group.
K_TAIL_GROUP_SIZES = np.array([26, 31, 0, 30, 29, 28, 32, 35], np.int32)


def _poison_hbm():
  """Fills and frees ~2 GiB of HBM with NaN, so stale memory the kernel reads past an operand's end is NaN."""
  xs = [jnp.full((64, 1024, 1024), jnp.nan, jnp.float32) for _ in range(8)]
  jax.block_until_ready(xs)
  del xs


@functools.cache
def _get_poison_vmem_fn():
  """Builds and caches the jitted Pallas kernel that fills 3/4 of VMEM with NaN."""
  vmem_bytes = pltpu.get_tpu_info().vmem_capacity_bytes
  chunk = 512
  rows = vmem_bytes * 3 // 4 // (128 * 4) // chunk * chunk

  def kernel(out_ref, scratch_ref):
    def fill(i, carry):
      scratch_ref[pl.ds(pl.multiple_of(i * chunk, chunk), chunk), :] = jnp.full((chunk, 128), jnp.nan, jnp.float32)
      return carry

    jax.lax.fori_loop(0, rows // chunk, fill, 0)
    out_ref[...] = scratch_ref[:8, :]

  return jax.jit(
      pl.pallas_call(
          kernel,
          out_shape=jax.ShapeDtypeStruct((8, 128), jnp.float32),
          scratch_shapes=[pltpu.VMEM((rows, 128), jnp.float32)],
          compiler_params=pltpu.CompilerParams(vmem_limit_bytes=vmem_bytes * 7 // 8),
      )
  )


def _poison_vmem():
  """Fills 3/4 of VMEM with NaN. VMEM is not cleared between kernels, so VMEM a later kernel reads unfilled is NaN."""
  jax.block_until_ready(_get_poison_vmem_fn()())


def _k_tail_reference(lhs, rhs, transpose_rhs):
  lhs, rhs = np.asarray(lhs, np.float32), np.asarray(rhs, np.float32)
  if transpose_rhs:
    rhs = rhs.swapaxes(1, 2)
  out = np.zeros((K_TAIL_M, K_TAIL_N), np.float32)
  start = 0
  for g, size in enumerate(K_TAIL_GROUP_SIZES):
    out[start : start + size] = lhs[start : start + size] @ rhs[g]
    start += size
  return out


class GmmV2KTailTest(parameterized.TestCase):
  """tile_k does not divide size_k: the partial last K tile must mask lhs as well as rhs (stale VMEM is not zero)."""

  @parameterized.parameters(((256, 384), False), ((384, 256), True))
  def test_partial_k_tile_matches_reference(self, size_k_tile_k, transpose_rhs):
    size_k, tile_k = size_k_tile_k
    lhs = jax.random.normal(jax.random.PRNGKey(0), (K_TAIL_M, size_k), jnp.float32).astype(jnp.bfloat16)
    rhs_shape = (K_TAIL_G, K_TAIL_N, size_k) if transpose_rhs else (K_TAIL_G, size_k, K_TAIL_N)
    rhs = (jax.random.normal(jax.random.PRNGKey(1), rhs_shape, jnp.float32) * 0.05).astype(jnp.bfloat16)
    group_sizes = jnp.asarray(K_TAIL_GROUP_SIZES)
    tiles = gmm_v2.TileSizes(tile_m=128, tile_k=tile_k, tile_n=K_TAIL_N)

    _poison_hbm()
    out = jax.jit(
        lambda lhs, rhs: gmm_v2.gmm_v2(
            lhs, rhs, group_sizes, tile_info=tiles, preferred_element_type=jnp.float32, transpose_rhs=transpose_rhs
        )
    )(lhs, rhs)

    num_valid = int(K_TAIL_GROUP_SIZES.sum())
    np.testing.assert_allclose(
        np.asarray(out)[:num_valid], _k_tail_reference(lhs, rhs, transpose_rhs)[:num_valid], rtol=1e-5, atol=1e-5
    )

  @parameterized.parameters(True, False)
  def test_partial_k_tile_with_rhs_scale(self, maybe_quantize_lhs):
    """A per-channel fp8 rhs on K=256 with MoE's default tile_k=1024, as in FlatFsdpWeightsParityTest.

    The rhs scale has one K block, but the kernel's scale block spans tile_k / size_k = 4 of them, so scale rows 1-3
    are VMEM the pipeline never fills. The K blocks past size_k must not read them, even to scale a zero product.
    """
    size_k, tile_k = 256, 1024
    lhs = jax.random.normal(jax.random.PRNGKey(0), (K_TAIL_M, size_k), jnp.float32).astype(jnp.bfloat16)
    rhs = jax.random.normal(jax.random.PRNGKey(1), (K_TAIL_G, size_k, K_TAIL_N), jnp.float32) * 0.05
    rhs_scale = jnp.max(jnp.abs(rhs), axis=1, keepdims=True) / float(jnp.finfo(FP8).max)
    rhs_q = (rhs / rhs_scale).astype(FP8)
    rhs_scale = rhs_scale[:, :, None, :]  # [G, 1 K block, 1, N]
    group_sizes = jnp.asarray(K_TAIL_GROUP_SIZES)

    def run(tile_k):
      tiles = gmm_v2.TileSizes(tile_m=128, tile_k=tile_k, tile_n=K_TAIL_N)
      return jax.jit(
          lambda lhs, rhs_q, rhs_scale: gmm_v2.gmm_v2(
              lhs,
              rhs_q,
              group_sizes,
              rhs_scale=rhs_scale,
              tile_info=tiles,
              preferred_element_type=jnp.float32,
              maybe_quantize_lhs=maybe_quantize_lhs,
          )
      )(lhs, rhs_q, rhs_scale)

    want = run(size_k)  # A single full K tile: no K blocks past size_k.
    _poison_vmem()
    got = run(tile_k)

    num_valid = int(K_TAIL_GROUP_SIZES.sum())
    got, want = np.asarray(got)[:num_valid], np.asarray(want)[:num_valid]
    self.assertTrue(np.isfinite(got).all(), f"{np.isnan(got).any(axis=1).sum()} of {num_valid} valid rows have NaN")
    # The quantized-lhs path accumulates in bf16.
    np.testing.assert_allclose(got, want, rtol=1e-2, atol=1e-2)


if __name__ == "__main__":
  absltest.main()
