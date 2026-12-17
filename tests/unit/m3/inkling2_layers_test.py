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

"""Unit tests for Inkling-2 RMSNorm, short convolutions, AttnRes, and MessageGate."""

import math

from absl.testing import absltest
from flax import nnx
import jax
import jax.numpy as jnp
from jax.sharding import PartitionSpec as P
import numpy as np
from maxtext.m3.core import sharding as m3_sharding
from maxtext.m3.models.inkling2 import inkling2_layers as il
from tests.unit.m3 import inkling2_golden_loader as golden_loader

_P = jax.lax.Precision.HIGHEST


def _u_rms(x):
  return x * jax.lax.rsqrt(jnp.mean(jnp.square(x), axis=-1, keepdims=True) + 1e-6)


def _loss(y):
  return jnp.sum(y * jnp.cos(jnp.arange(y.size, dtype=jnp.float32).reshape(y.shape) * 0.3 + 0.1))


def _ref_sc(k, a):
  return (sum(jnp.pad(a, ((0, 0), (3, 0), (0, 0)))[:, i : i + 5] * k[i] for i in range(4)) + a) / math.sqrt(5.0)


def _ref_dc(sw, wp, a, d):
  xp = jnp.pad(a, ((0, 0), (3, 0), (0, 0)))
  win = jnp.stack([xp[:, 3 - lag : 8 - lag] for lag in range(4)], axis=-1).reshape(2, 5, 2, 4, 4)
  dyn = jnp.matmul(d, wp, precision=_P).reshape(2, 5, 2, 1, 4)
  return ((win * (sw.T.reshape(1, 1, 2, 4, 4) + dyn)).sum(-1).reshape(2, 5, 8) + a) / 3.0


def _ref_ar(q, bs, ps):
  nrm = _u_rms(jnp.concatenate([bs, ps[..., None, :]], axis=-2))
  w = jax.nn.softmax(jnp.einsum("qd,btsd->btqs", q, nrm, precision=_P) * (8**-0.5), -1)
  return jnp.einsum("btqs,btsd->btqd", w, nrm, precision=_P)


def _ref_mg(wd, wf, wm, h, m):
  u = jnp.matmul(jnp.concatenate([_u_rms(h), _u_rms(m)], axis=-1), wd, precision=_P)
  return (1.0 - jnp.tanh(jnp.matmul(u, wf, precision=_P))) * h + jnp.tanh(jnp.matmul(u, wm, precision=_P)) * m


def _close(a, b, tol=1e-12):
  np.testing.assert_allclose(np.asarray(a), np.asarray(b), atol=tol, rtol=tol)


def _diff(a, b):
  return float(np.max(np.abs(np.asarray(a) - np.asarray(b))))


class Inkling2LayersTest(absltest.TestCase):
  """Golden, gradient, packed-segment, decode-state, sharding, and negative-control tests."""

  def _check_vg(self, ref_fn, args, ref_args, *, fn=None, pick=None):
    call = (lambda *a: a[0](*a[1:])) if fn is None else fn
    val, grads = nnx.value_and_grad(lambda *a: _loss(call(*a)), argnums=tuple(range(len(args))))(*args)
    r_val, r_grads = jax.value_and_grad(lambda *a: _loss(ref_fn(*a)), argnums=tuple(range(len(ref_args))))(*ref_args)
    _close(val, r_val, 1e-5)
    for a_g, r_g in zip(jax.tree.leaves(grads if pick is None else pick(grads)), jax.tree.leaves(r_grads), strict=True):
      a_np = np.asarray(a_g, np.float32)
      self.assertTrue(np.all(np.isfinite(a_np)) and np.max(np.abs(a_np)) > 0.0)
      _close(a_np, np.asarray(r_g, np.float32), 1e-5)

  def test_f64_golden_parity_and_negative_controls(self):
    if (raw_golden := golden_loader.load_golden_npz()) is None:
      self.skipTest("Inkling-2 golden .npz unavailable offline.")
    with jax.enable_x64(), m3_sharding.allow_unsharded_construction():
      g = {k: jnp.asarray(v, jnp.float64) for k, v in raw_golden.items()}
      rngs = nnx.Rngs(0)
      sc = il.Inkling2StaticShortConvolution(16, kernel_size=4, param_dtype=jnp.float64, rngs=rngs)
      k_f64 = g["f64_static_conv/w/conv1d.weight"].squeeze(1).T
      sc.conv1d_kernel[...], x_sc = k_f64, g["f64_static_conv/in_x"]
      _close(sc(x_sc), g["f64_static_conv/out"])
      sc.conv1d_kernel[...] = k_f64[::-1]
      self.assertGreater(_diff(sc(x_sc), g["f64_static_conv/out"]), 1e-2)
      dc = il.Inkling2DynamicShortConvolution(8, 16, num_heads=1, kernel_size=4, param_dtype=jnp.float64, rngs=rngs)
      sw, wp = g["f64_dynamic_conv/w/static_weight"], g["f64_dynamic_conv/w/weight_proj.weight"].T
      dc.static_weight[...], dc.weight_proj.kernel[...] = sw, wp
      x_dc, d_dc = g["f64_dynamic_conv/in_x"], g["f64_dynamic_conv/in_dyn"]
      _close(dc(x_dc, d_dc), g["f64_dynamic_conv/out"])
      dc.static_weight[...], dc.weight_proj.kernel[...] = sw[::-1], wp[:, ::-1]
      self.assertGreater(_diff(dc(x_dc, d_dc), g["f64_dynamic_conv/out"]), 1e-2)
      bar = il.Inkling2BlockAttentionResidual(16, 3, param_dtype=jnp.float64)
      bar.query[...], bs, ps = g["f64_attnres/w/query"], g["f64_attnres/in_bs"], g["f64_attnres/in_ps"]
      exp_ar = jnp.stack([g[f"f64_attnres/out_{i}"] for i in range(3)], axis=2)
      _close(bar(bs, ps), exp_ar)
      bar1 = il.Inkling2BlockAttentionResidual(16, 1, param_dtype=jnp.float64)
      bar1.query[...] = bar.query[...][0]
      _close(bar1(bs, ps), g["f64_attnres/out_0"])
      stk = jnp.concatenate([bs, ps[..., None, :]], axis=-2)
      logits = jnp.einsum("qd,btsd->btqs", bar.query[...], il.unweighted_rms_norm(stk), precision=_P)
      self.assertGreater(
          _diff(jnp.einsum("btqs,btsd->btqd", jax.nn.softmax(logits * 0.25, -1), stk, precision=_P), exp_ar), 1e-2
      )

  def test_forward_backward_parity_bf16_dtypes_and_gate_swap(self):
    with m3_sharding.allow_unsharded_construction():
      rngs, ks, n = nnx.Rngs(11), jax.random.split(jax.random.PRNGKey(22), 10), jax.random.normal
      rn_bf = il.Inkling2RMSNorm(8, param_dtype=jnp.bfloat16)
      sc_p = il.Inkling2StaticShortConvolution(8, kernel_size=4, rngs=rngs)
      dc_bf = il.Inkling2DynamicShortConvolution(8, 12, num_heads=2, kernel_size=4, param_dtype=jnp.bfloat16, rngs=rngs)
      bar_p, mar_p = il.Inkling2BlockAttentionResidual(8, 3), il.Inkling2MessageAttentionResidual(3, 8)
      mg_bf = il.Inkling2MessageGate(8, gate_rank=4, param_dtype=jnp.bfloat16, rngs=rngs)
      self.assertEqual([p.dtype for p in (sc_p.conv1d_kernel, bar_p.query, mar_p.query)], [jnp.float32] * 3)
      self.assertEqual([mg_bf.forget_gate_proj.kernel.dtype, mg_bf.message_gate_proj.kernel.dtype], [jnp.float32] * 2)
      bf_p = (rn_bf.weight, dc_bf.static_weight, dc_bf.weight_proj.kernel, mg_bf.down_proj.kernel)
      self.assertEqual([p.dtype for p in bf_p], [jnp.bfloat16] * 4)
      x_bf, m_bf = n(ks[0], (2, 5, 8), jnp.bfloat16), n(ks[1], (2, 5, 8), jnp.bfloat16)
      self.assertEqual((rn_bf(x_bf).dtype, mg_bf(x_bf, m_bf).dtype), (jnp.bfloat16, jnp.float32))
      _, bf_g = nnx.value_and_grad(lambda mod, a, b: _loss(mod(a, b)))(mg_bf, x_bf, m_bf)
      self.assertTrue(all(np.all(np.isfinite(g)) and np.max(np.abs(g)) > 0.0 for g in jax.tree.leaves(bf_g)))
      x32, dyn32, bs32, m32 = n(ks[2], (2, 5, 8)), n(ks[3], (2, 5, 12)), n(ks[4], (2, 5, 2, 8)), n(ks[5], (2, 5, 8))
      rn = il.Inkling2RMSNorm(8, param_dtype=jnp.float32)
      rn.weight[...] = 1.0 + 0.2 * n(ks[7], (8,))
      self._check_vg(lambda w, a: _u_rms(a) * w, (rn, x32), (rn.weight[...], x32))
      self._check_vg(_ref_sc, (sc_p, x32), (sc_p.conv1d_kernel[...], x32))
      dc = il.Inkling2DynamicShortConvolution(8, 12, num_heads=2, kernel_size=4, param_dtype=jnp.float32, rngs=rngs)
      dc.static_weight[...] = 0.2 * n(ks[8], (4, 8))
      self._check_vg(_ref_dc, (dc, x32, dyn32), (dc.static_weight[...], dc.weight_proj.kernel[...], x32, dyn32))
      bar_p.query[...], mar_p.query[...] = 0.3 * n(ks[9], (3, 8)), 0.3 * n(ks[7], (3, 4, 8))
      self._check_vg(_ref_ar, (bar_p, bs32, x32), (bar_p.query[...], bs32, x32))
      kw = {"fn": lambda m, b, p: m(b, p, 1), "pick": lambda g: (g[0].query[...][1], g[1], g[2])}
      self._check_vg(_ref_ar, (mar_p, bs32, x32), (mar_p.query[...][1], bs32, x32), **kw)
      mg = il.Inkling2MessageGate(8, gate_rank=4, param_dtype=jnp.float32, gate_param_dtype=jnp.float32, rngs=rngs)
      fg, mgk = mg.forget_gate_proj, mg.message_gate_proj
      self._check_vg(_ref_mg, (mg, x32, m32), (mg.down_proj.kernel[...], fg.kernel[...], mgk.kernel[...], x32, m32))
      ref_out = mg(x32, m32)
      fg.kernel[...], mgk.kernel[...] = mgk.kernel[...], fg.kernel[...]
      self.assertGreater(_diff(mg(x32, m32), ref_out), 1e-2)

  def test_packed_segments_padding_and_decode_conv_state(self):
    with m3_sharding.allow_unsharded_construction():
      rngs, ks = nnx.Rngs(5), jax.random.split(jax.random.PRNGKey(6), 3)
      sc = il.Inkling2StaticShortConvolution(8, kernel_size=4, rngs=rngs)
      dc = il.Inkling2DynamicShortConvolution(8, 12, num_heads=2, kernel_size=4, param_dtype=jnp.float32, rngs=rngs)
      dc.static_weight[...] = jax.random.normal(ks[0], (4, 8))
      x, dyn = jax.random.normal(ks[1], (1, 6, 8)), jax.random.normal(ks[2], (1, 6, 12))
      seg = jnp.array([[1, 1, 1, 2, 2, 0]], jnp.int32)

      def _run(is_dyn, a, d, **kw):
        return dc(a, d, **kw) if is_dyn else sc(a, **kw)

      for is_dyn in (False, True):
        with self.subTest(dynamic=is_dyn):
          packed = _run(is_dyn, x, dyn, segment_ids=seg)
          _close(packed[:, :3], _run(is_dyn, x[:, :3], dyn[:, :3]), 1e-6)
          _close(packed[:, 3:5], _run(is_dyn, x[:, 3:5], dyn[:, 3:5]), 1e-6)
          self.assertGreater(_diff(_run(is_dyn, x, dyn)[:, 3:5], packed[:, 3:5]), 1e-2)
          _, s_clean = _run(is_dyn, x[:, :3], dyn[:, :3], segment_ids=jnp.ones((1, 3), jnp.int32), return_state=True)
          kw_pad = {"segment_ids": jnp.zeros((1, 1), jnp.int32), "conv_state": s_clean, "return_state": True}
          pad_out, s_after = _run(is_dyn, x[:, 5:6], dyn[:, 5:6], **kw_pad)
          np.testing.assert_array_equal(np.asarray(s_after), np.asarray(s_clean))
          _close(pad_out, x[:, 5:6] / (3.0 if is_dyn else math.sqrt(5.0)), 1e-6)
          prefill_out, state = _run(is_dyn, x[:, :2], dyn[:, :2], return_state=True)
          chunks = [prefill_out]
          for t in range(2, 5):
            step_out, state = _run(is_dyn, x[:, t : t + 1], dyn[:, t : t + 1], conv_state=state, return_state=True)
            chunks.append(step_out)
          _close(jnp.concatenate(chunks, axis=1), _run(is_dyn, x[:, :5], dyn[:, :5]), 1e-6)
          z2, s2, x5, d5 = jnp.zeros((1, 2, 8)), jnp.full((1, 2), 2, jnp.int32), x[:, 5:6], dyn[:, 5:6]
          _, s_packed = _run(is_dyn, x, dyn, segment_ids=seg, return_state=True)
          np.testing.assert_array_equal(np.asarray(s_packed), np.asarray(jnp.concatenate([z2[:, :1], x[:, 3:5]], 1)))
          _, iso_s = _run(is_dyn, x[:, 3:5], dyn[:, 3:5], segment_ids=s2, return_state=True)
          dec_s2 = _run(is_dyn, x5, d5, segment_ids=s2[:, :1], conv_state=s_packed)
          _close(dec_s2, _run(is_dyn, x5, d5, segment_ids=s2[:, :1], conv_state=iso_s), 1e-6)
          for s_case, n_t, cs, exp_s in (
              (jnp.array([[1, 1, 1, 0, 0]], jnp.int32), 5, None, s_clean),
              (jnp.array([[1, 0, 1]], jnp.int32), 3, s_clean, jnp.concatenate([z2, x[:, 2:3]], axis=1)),
              (jnp.array([[0, 1]], jnp.int32), 2, s_clean, jnp.concatenate([z2, x[:, 1:2]], axis=1)),
              (jnp.zeros((1, 2), jnp.int32), 2, s_clean, s_clean),
              (jnp.zeros((1, 0), jnp.int32), 0, s_clean, s_clean),
          ):
            _, st = _run(is_dyn, x[:, :n_t], dyn[:, :n_t], segment_ids=s_case, conv_state=cs, return_state=True)
            np.testing.assert_array_equal(np.asarray(st), np.asarray(exp_s))

  def test_sharding_metadata_all_modules(self):
    mesh = m3_sharding.create_mesh(ici={"fsdp": 2, "tensor": 2}, devices=jax.devices()[:4])
    with m3_sharding.enter_mesh_scope(mesh):
      rngs = nnx.Rngs(9)
      sc_cc = il.Inkling2StaticShortConvolution(8, channel_sharding_axis="conv_channels", rngs=rngs)
      sc_kv = il.Inkling2StaticShortConvolution(8, channel_sharding_axis="kv_heads", rngs=rngs)
      dc = il.Inkling2DynamicShortConvolution(8, 12, num_heads=2, rngs=rngs)
      mods = [il.Inkling2RMSNorm(8), sc_cc, sc_kv, dc, il.Inkling2BlockAttentionResidual(8, 1)]
      mods += [il.Inkling2BlockAttentionResidual(8, 3), il.Inkling2MessageAttentionResidual(2, 8)]
      mods.append(il.Inkling2MessageGate(8, 4, rngs=rngs))
      metas = [n.get_metadata() for m in mods for _, n in nnx.iter_graph(m) if isinstance(n, nnx.Param)]
      self.assertTrue(metas and all(m.get("out_sharding") is not None and m.get("eager_sharding") for m in metas))
      self.assertEqual(sc_cc.conv1d_kernel.get_metadata()["out_sharding"], P(None, ("fsdp", "fsdp_transpose", "expert")))
      self.assertEqual(sc_kv.conv1d_kernel.get_metadata()["out_sharding"], P(None, ("tensor", "tensor_sequence")))
      wp_sh = dc.weight_proj.kernel.get_metadata()["out_sharding"]
      self.assertEqual(wp_sh, P(("fsdp", "fsdp_transpose", "context", "expert"), ("tensor", "tensor_sequence")))


if __name__ == "__main__":
  absltest.main()
