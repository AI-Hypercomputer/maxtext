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

"""Unit tests for Inkling-2 relative-position attention, sinks, clipping, and decode cache."""

from absl.testing import absltest
from flax import nnx
import jax
from jax.experimental import checkify
import jax.numpy as jnp
from maxtext.configs.components import DType
from maxtext.m3.core import sharding as m3_sharding
from maxtext.m3.models.inkling2 import Inkling2Config, inkling2_attention as ia, inkling2_layers as il
import numpy as np
from tests.unit.m3 import inkling2_golden_loader as golden_loader, inkling2_provenance_test as prov

_FWD = nnx.jit(lambda mod, a: mod(a))
_SEP_VG = nnx.jit(
    nnx.value_and_grad(lambda m, a, b, d: jnp.sum(m(a, k_input=b, v_input=d).astype(jnp.float32)), argnums=(0, 1, 2, 3))
)


def _weighted_loss(m, a, w=1.0, seg=None):
  o = m(a, segment_ids=seg)
  return jnp.sum(o * w), o


_WEIGHTED_VG = nnx.jit(nnx.value_and_grad(_weighted_loss, argnums=(1, 0), has_aux=True))


def _tiny_cfg(**kw) -> Inkling2Config:
  ov = {"hidden_size": 16, "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 8}
  return Inkling2Config.inkling2_tiny(**(ov | {"sliding_window_size": 4, "d_rel": 4, "rel_extent": 4} | kw))


def _f64_cfg(**kw) -> Inkling2Config:
  ov = {"model_type": "inkling2_text", "num_hidden_layers": 2, "log_scaling_n_floor": 2, "loop_num_passes": 1}
  ov |= {"qk_l2_clip_threshold": 1.5, "rel_l2_clip_threshold": 1.2, "layer_types": None, "loop_gate_rank": None}
  return _tiny_cfg(**(ov | {"loop_layer_index_start": None, "loop_layer_index_end": None} | kw))


def _load_w(m: ia.Inkling2Attention, w: dict[str, jax.Array], pfx: str, zero_sinks: bool = False) -> None:
  """Loads attention weights from a flattened state dictionary into `m`."""
  r, rp = m.relative_position_bias, f"{pfx}relative_position_bias"
  m.q_proj.kernel[...], m.q_norm.scale[...] = w[f"{pfx}q_proj.linear.weight"].T, w[f"{pfx}q_proj.norm.scale"]
  m.k_proj.kernel[...], m.v_proj.kernel[...] = w[f"{pfx}k_proj.linear.weight"].T, w[f"{pfx}v_proj.linear.weight"].T
  for sc, side in ((m.k_sconv, "k_proj.sconv"), (m.v_sconv, "v_proj.sconv")):
    if m.is_sliding:
      sc.conv1d_kernel[...] = w[f"{pfx}{side}.conv1d.weight"][:, 0, :].T
    else:
      sc.static_weight[...] = w[f"{pfx}{side}.static_weight"]
      sc.weight_proj.kernel[...] = w[f"{pfx}{side}.weight_proj.weight"].T
  m.gate_proj.kernel[...], m.o_proj.kernel[...] = w[f"{pfx}o_proj.gate_proj.weight"].T, w[f"{pfx}o_proj.linear.weight"].T
  r.linear.kernel[...], r.norm.scale[...] = w[f"{rp}.linear.weight"].T, w[f"{rp}.norm.scale"]
  m.sink_proj.kernel[...], r.proj[...] = w[f"{pfx}sink_proj.weight"].T * (0.0 if zero_sinks else 1.0), w[f"{rp}.proj"]


def _load_f64_attn(g, cfg: Inkling2Config, bs: int = 8, zero_sinks: bool = False) -> ia.Inkling2Attention:
  m = ia.Inkling2Attention(
      cfg, False, param_dtype=jnp.float64, compute_dtype=jnp.float64, attention_block_size=bs, rngs=nnx.Rngs(0)
  )
  _load_w(
      m, {k[15:]: jnp.asarray(v, jnp.float64) for k, v in g.items() if k.startswith("f64_rel_attn/w/")}, "", zero_sinks
  )
  return m


def _dense_attn_ref(q, k, v, pos, *, seg, rel_logits, sinks, scaling: float, win: int = 0):
  b, t, h, rep = *q.shape[:3], q.shape[2] // k.shape[2]
  kr, vr, rd = jnp.repeat(k, rep, axis=2), jnp.repeat(v, rep, axis=2), pos[:, :, None] - pos[:, None, :]
  valid = (seg[:, :, None] != 0) & (seg[:, None, :] == seg[:, :, None]) & (rd >= 0) & ((rd < win) if win > 0 else True)
  idx = jnp.broadcast_to(jnp.clip(rd, 0, rel_logits.shape[-1] - 1)[:, None], (b, h, t, t))
  bias = jnp.where(((rd >= 0) & (rd < rel_logits.shape[-1]))[:, None], jnp.take_along_axis(rel_logits, idx, -1), 0.0)
  p_h = jax.lax.Precision.HIGHEST
  logits = jnp.where(valid[:, None], jnp.einsum("bthd,bshd->bhts", q, kr, precision=p_h) * scaling + bias, -jnp.inf)
  probs = jax.nn.softmax(jnp.concatenate([logits, sinks], -1), -1)[..., :-1]
  return jnp.einsum("bhts,bshd->bthd", probs, vr, precision=p_h)


def _close(a, b, tol=1e-5):
  np.testing.assert_allclose(np.asarray(a, np.float64), np.asarray(b, np.float64), atol=tol, rtol=tol)


def _ref_loss(q, k, v, rel, sinks, pos, seg, w_out, win: int):
  out = _dense_attn_ref(q, k, v, pos, seg=seg, rel_logits=rel, sinks=sinks, scaling=4**-0.5, win=win)
  return jnp.sum(out * w_out), out


def _ba_loss(q, k, v, rel, sinks, pos, seg, w_out, win: int, cal: bool):
  """Weighted scalar loss and output for `blocked_attention_with_bias_and_sinks`."""
  out = ia.blocked_attention_with_bias_and_sinks(
      q,
      k,
      v,
      pos,
      pos,
      q_segment_ids=seg,
      kv_segment_ids=seg,
      rel_logits=rel,
      sinks=sinks,
      scaling=4**-0.5,
      block_size=4,
      window_size=win,
      causal_aligned=cal,
  )
  return jnp.sum(out * w_out), out


_REF_VG = jax.jit(jax.value_and_grad(_ref_loss, argnums=(0, 1, 2, 3, 4), has_aux=True), static_argnums=8)
_BA_VG = jax.jit(jax.value_and_grad(_ba_loss, argnums=(0, 1, 2, 3, 4), has_aux=True), static_argnums=(8, 9))


class Inkling2AttentionTest(absltest.TestCase):

  def test_f64_and_sliding_window_hf_goldens(self):
    if (g := golden_loader.load_golden_npz()) is None:
      self.skipTest("Inkling-2 golden .npz unavailable offline.")
    with jax.enable_x64(), m3_sharding.allow_unsharded_construction():
      x, mask = jnp.asarray(g["f64_rel_attn/in_x"], jnp.float64), jnp.asarray(g["f64_rel_attn/in_mask"], jnp.float64)
      ref = np.asarray(g["f64_rel_attn/out"], np.float64)
      fwd = nnx.jit(lambda m, p=None: m(x, attention_mask=mask, position_ids=p))
      for bs in (8, 2):
        _close(fwd(_load_f64_attn(g, _f64_cfg(), bs)), ref, 1e-12)
      for name, bad in (
          ("rev_pos", fwd(_load_f64_attn(g, _f64_cfg()), jnp.arange(5, -1, -1, dtype=jnp.int32)[None])),
          ("no_log_scale", fwd(_load_f64_attn(g, _f64_cfg(log_scaling_alpha=0.0)))),
          ("zero_sinks", fwd(_load_f64_attn(g, _f64_cfg(), zero_sinks=True))),
          ("no_l2_clip", fwd(_load_f64_attn(g, _f64_cfg(qk_l2_clip_threshold=1e9, rel_l2_clip_threshold=1e9)))),
      ):
        self.assertGreater(float(np.max(np.abs(np.asarray(bad) - ref))), 1e-2, name)

    with m3_sharding.allow_unsharded_construction():
      cfg = Inkling2Config.inkling2_tiny(param_dtype=DType.FLOAT32, compute_dtype=DType.FLOAT32)
      w = {k: jnp.asarray(v, jnp.float32) for k, v in prov.build_tiny_weights_numpy(looped=True).items()}
      ln = il.Inkling2RMSNorm(cfg.hidden_size, cfg.rms_norm_eps, param_dtype=jnp.float32)
      ln.weight[...] = w["model.layers.0.input_layernorm.weight"]
      x_swa = ln(jnp.asarray(g["loop/comp_embed"], jnp.float32))
      m_swa = ia.Inkling2Attention(cfg, True, attention_block_size=4, rngs=nnx.Rngs(0))
      _load_w(m_swa, w, "model.layers.0.self_attn.")
      ref_swa = np.asarray(g["loop/comp_layer0_sliding_attn"], np.float32)
      _close(_FWD(m_swa, x_swa), ref_swa, 1e-5)
      m_full = ia.Inkling2Attention(
          cfg.model_copy(update={"sliding_window_size": 12}), True, attention_block_size=4, rngs=nnx.Rngs(0)
      )
      rp_k = "model.layers.0.self_attn.relative_position_bias.proj"
      _load_w(m_full, dict(w) | {rp_k: jnp.pad(w[rp_k], ((0, 0), (0, 6)))}, "model.layers.0.self_attn.")
      self.assertGreater(float(np.max(np.abs(np.asarray(_FWD(m_full, x_swa)) - ref_swa))), 1e-2)

  def test_l2_clip_zero_grad_and_padding_finite(self):
    val, grad = jax.jit(jax.value_and_grad(lambda z: jnp.sum(ia.l2_clip(z, 1.5))))(jnp.zeros((2, 3, 8), jnp.float32))
    self.assertTrue(float(val) == 0.0 and np.allclose(grad, 1.0, atol=1e-6))
    with m3_sharding.allow_unsharded_construction():
      cfg = _tiny_cfg(param_dtype=DType.FLOAT32, compute_dtype=DType.FLOAT32)
      self.assertRaises(ValueError, ia.Inkling2Attention, cfg, True, attention_block_size=0, rngs=nnx.Rngs(0))
      seg, x = jnp.array([[1, 1, 0, 0]], jnp.int32), jax.random.normal(jax.random.PRNGKey(2), (1, 4, cfg.hidden_size))
      for sl in (True, False):
        (y, out), (gx, gp) = _WEIGHTED_VG(ia.Inkling2Attention(cfg, sl, rngs=nnx.Rngs(1)), x, 1.0, seg)
        np.testing.assert_array_equal(np.asarray(out[:, 2:]), 0.0)
        self.assertTrue(all(np.all(np.isfinite(v)) for v in (y, gx, *jax.tree.leaves(gp))))

  def test_chunked_dense_parity_grad_and_separable_qkv(self):
    ks = jax.random.split(jax.random.PRNGKey(7), 6)
    q, k, v = [jax.random.normal(ks[i], (1, 6, nh, 4)) for i, nh in enumerate((2, 1, 1))]
    rel, sinks = jax.random.normal(ks[3], (1, 2, 6, 4)), jax.random.normal(ks[4], (1, 2, 6, 1))
    w_out = jax.random.normal(ks[5], q.shape)
    pos, seg = (jnp.array(r, jnp.int32) for r in ([[0, 1, 2, 0, 1, 0]], [[1, 1, 1, 2, 2, 0]]))
    ba = ia.blocked_attention_with_bias_and_sinks
    kw = {"q_segment_ids": seg, "kv_segment_ids": seg, "rel_logits": rel, "sinks": sinks, "scaling": 4**-0.5}
    kw2, _ba = kw | {"block_size": 4, "window_size": 2}, jax.jit(
        ba, static_argnames=("block_size", "window_size", "scaling", "causal_aligned")
    )

    outs = {}
    for w in (0, 2):
      (_, o_ref), grads_ref = _REF_VG(q, k, v, rel, sinks, pos, seg, w_out, w)
      for ca in (False, True):
        (_, got), grads = _BA_VG(q, k, v, rel, sinks, pos, seg, w_out, w, ca)
        for a, b in zip((got, *grads), (o_ref, *grads_ref), strict=True):
          _close(a, b)
        gq, gk, gv, grel, gsinks = grads
        np.testing.assert_array_equal(
            [float(jnp.max(jnp.abs(t))) for t in (gq[:, 5], gk[:, 5], gv[:, 5], grel[:, :, 5], gsinks[:, :, 5])], 0.0
        )
        nz = [float(jnp.max(jnp.abs(a))) for a in (gq[:, :5], gk[:, :5], gv[:, :5], grel[:, :, :5], gsinks[:, :, :5])]
        self.assertGreater(min(nz), 1e-4)
        outs[(ca, w)] = got

    bm3 = jnp.ones((1, 6, 6), jnp.bool_).at[:, 2, 1].set(False)
    got_add = _ba(q, k, v, pos, pos, attention_mask=jnp.where(bm3[:, None], 0.0, -jnp.inf), **kw2)
    for m_in in (bm3, jnp.broadcast_to(bm3[:, None], (1, 2, 6, 6))):
      _close(_ba(q, k, v, pos, pos, attention_mask=m_in, causal_aligned=True, **kw2), got_add, 1e-6)
    min_d = min(float(np.max(np.abs(np.asarray(a) - np.asarray(outs[(False, 2)])))) for a in (got_add, outs[(False, 0)]))
    self.assertGreater(min_d, 1e-2)
    self.assertRaisesRegex(ValueError, r"Invalid block_size=.*t_kv=", ba, q, k[:, :0], v[:, :0], pos, pos[:, :0], **kw2)

    qkv = [jax.random.normal(k_i, (1, 2, 16)) for k_i in jax.random.split(ks[0], 3)]
    with m3_sharding.allow_unsharded_construction():
      for sl, dt in ((True, jnp.float32), (False, jnp.bfloat16)):
        cp = (DType.FLOAT32, DType.BFLOAT16) if dt == jnp.float32 else (DType.BFLOAT16, DType.FLOAT32)
        cfg = _tiny_cfg(conv_kernel_size=2, param_dtype=cp[0] if sl else cp[1], compute_dtype=cp[0])
        m = ia.Inkling2Attention(cfg, sl, conv_param_dtype=dt, rngs=nnx.Rngs(3))
        y, (gp, gq, gk, gv) = _SEP_VG(m, *(a.astype(dt) for a in qkv))
        self.assertTrue(y.dtype == jnp.float32 and min(float(jnp.max(jnp.abs(g))) for g in (gq, gk, gv)) > 1e-4)
        self.assertTrue(all(np.all(np.isfinite(np.asarray(g, np.float32))) for g in (gq, gk, gv, *jax.tree.leaves(gp))))
        self.assertEqual(m.q_proj.precision, jax.lax.Precision.HIGHEST if cp[0] == DType.FLOAT32 else None)

  def test_custom_position_ids_and_causal_aligned(self):
    ks = jax.random.split(jax.random.PRNGKey(7), 5)
    q, k, v = [jax.random.normal(ks[i], (1, 6, nh, 4)) for i, nh in enumerate((2, 1, 1))]
    rel, sinks = jax.random.normal(ks[3], (1, 2, 6, 4)), jax.random.normal(ks[4], (1, 2, 6, 1))
    pos, seg = (jnp.array(r, jnp.int32) for r in ([[0, 1, 2, 0, 1, 0]], [[1, 1, 1, 2, 2, 0]]))
    ba, ar = ia.blocked_attention_with_bias_and_sinks, self.assertRaisesRegex
    kw = {"q_segment_ids": seg, "kv_segment_ids": seg, "rel_logits": rel, "sinks": sinks, "scaling": 4**-0.5}
    ar(
        ValueError,
        r"causal_aligned=True requires t_q == t_kv",
        ba,
        q,
        k[:, :5],
        v[:, :5],
        pos,
        pos[:, :5],
        block_size=4,
        window_size=2,
        causal_aligned=True,
        **kw,
    )

    ba_chk = jax.jit(
        checkify.checkify(
            lambda qp, kp, qs, ks_, ca_: ba(
                q,
                k,
                v,
                qp,
                kp,
                q_segment_ids=qs,
                kv_segment_ids=ks_,
                rel_logits=rel,
                sinks=sinks,
                scaling=4**-0.5,
                block_size=4,
                window_size=2,
                causal_aligned=ca_,
            ),
            errors=checkify.user_checks,
        ),
        static_argnums=4,
    )
    ba_chk(pos, pos, seg, seg, True)[0].throw()
    for bad_p in (jnp.array([[5, 4, 3, 2, 1, 0]], jnp.int32), jnp.array([[0, 0, 1, 1, 2, 2]], jnp.int32)):
      ar(checkify.JaxRuntimeError, r"causal_aligned=True", ba_chk(bad_p, bad_p, seg, seg, True)[0].throw)
    ar(checkify.JaxRuntimeError, r"causal_aligned=True", ba_chk(pos, pos[:, ::-1], seg, seg, True)[0].throw)

    fwd_pos = nnx.jit(lambda mod, a, p: mod(a, position_ids=p))
    x_pos = jax.random.normal(ks[0], (1, 6, 16))
    with m3_sharding.allow_unsharded_construction():
      for sl in (True, False):
        m_tile = ia.Inkling2Attention(
            _tiny_cfg(compute_dtype=DType.FLOAT32), sl, attention_block_size=4, rngs=nnx.Rngs(3)
        )
        m_full = ia.Inkling2Attention(
            _tiny_cfg(compute_dtype=DType.FLOAT32), sl, attention_block_size=6, rngs=nnx.Rngs(3)
        )
        for p_in in (jnp.array([[5, 4, 3, 2, 1, 0]], jnp.int32), jnp.array([[0, 0, 1, 1, 2, 2]], jnp.int32)):
          _close(fwd_pos(m_tile, x_pos, p_in), fwd_pos(m_full, x_pos, p_in), 1e-5)

  def test_decode_cache_matches_prefill(self):
    with m3_sharding.allow_unsharded_construction():
      cfg = _tiny_cfg(param_dtype=DType.FLOAT32, compute_dtype=DType.FLOAT32)
      x, x_bf = (xb := jax.random.normal(jax.random.PRNGKey(11), (2, 6, 16)))[:1], xb[:1].astype(jnp.bfloat16)
      seg_r, seg_1 = jnp.array([[1, 1, 1, 1], [1, 1, 0, 0]], jnp.int32), jnp.ones((2, 1), jnp.int32)
      cache_fn = nnx.jit(lambda mod, a, c, s=None: mod(a, segment_ids=s, cache=c))
      chk_fn = nnx.jit(checkify.checkify(lambda mod, a, c: mod(a, cache=c), errors=checkify.user_checks))
      for sl in (True, False):
        m, steps = ia.Inkling2Attention(cfg, sl, rngs=nnx.Rngs(4)), []
        prefill, cache = _FWD(m, x), m.init_cache(1, 8, jnp.float32)
        for t in range(6):
          yt, cache = cache_fn(m, x[:, t : t + 1], cache)
          steps.append(yt)
        _close(jnp.concatenate(steps, 1), prefill)
        pr, cr = cache_fn(m, xb[:, :4], m.init_cache(2, 8, jnp.float32), seg_r)
        dr, cr = cache_fn(m, xb[:, 4:5], cr, seg_1)
        d5, _ = cache_fn(m, xb[:, 5:6], cr, seg_1)
        _close(jnp.concatenate([pr[:1], dr[:1], d5[:1]], 1), prefill)
        _close(jnp.concatenate([pr[1:2, :2], dr[1:2]], 1), _FWD(m, jnp.concatenate([xb[1:2, :2], xb[1:2, 4:5]], 1)))
        self.assertEqual(cr.write_index.tolist(), [5, 3])
        md = ia.Inkling2Attention(_tiny_cfg(), sl, rngs=nnx.Rngs(6))
        yu, (yc, _) = _FWD(md, x_bf), cache_fn(md, x_bf, (cd := md.init_cache(1, 8)))
        self.assertEqual((yu.dtype, yc.dtype, cd.k_cache.dtype), (jnp.bfloat16,) * 3)
        _close(yc.astype(jnp.float32), yu.astype(jnp.float32), 5e-3 if sl else 1e-5)

      mg, ms = ia.Inkling2Attention(cfg, False, rngs=nnx.Rngs(4)), ia.Inkling2Attention(cfg, True, rngs=nnx.Rngs(4))
      err, (_, cg) = chk_fn(mg, x[:, :1], mg.init_cache(1, 1, jnp.float32))
      err.throw()
      self.assertRaisesRegex(checkify.JaxRuntimeError, r"Global KV cache overflow", chk_fn(mg, x[:, 1:2], cg)[0].throw)
      self.assertRaisesRegex(ValueError, r"causal_aligned=True", mg, x[:, :1], cache=cg, causal_aligned=True)
      cs = ms.init_cache(1, 8, jnp.float32)
      for t in range(5):
        err_s, (_, cs) = chk_fn(ms, x[:, t : t + 1], cs)
        err_s.throw()

  def test_sharding_metadata_and_multidevice_jit(self):
    cfg = _tiny_cfg(num_key_value_heads=2, param_dtype=DType.FLOAT32, compute_dtype=DType.FLOAT32)
    ks = jax.random.split(jax.random.PRNGKey(14), 2)
    x_all, w_all = jax.random.normal(ks[0], (2, 5, cfg.hidden_size)), jax.random.normal(ks[1], (2, 5, cfg.hidden_size))
    sharded_runs = []
    with m3_sharding.enter_mesh_scope(m3_sharding.create_mesh(ici={"fsdp": 2, "tensor": 2}, devices=jax.devices()[:4])):
      for sl in (True, False):
        m = ia.Inkling2Attention(cfg, sl, rngs=nnx.Rngs(5))
        metas = [n.get_metadata() for _, n in nnx.iter_graph(m) if isinstance(n, nnx.Param)]
        self.assertTrue(metas and all(mt.get("out_sharding") is not None and mt.get("eager_sharding") for mt in metas))
        st = jax.device_get(nnx.state(m))
        (_, y_s2), (gx_s2, gp_s2) = _WEIGHTED_VG(m, x_all, w_all)
        (_, y_s1), (gx_s1, gp_s1) = _WEIGHTED_VG(m, x_all[:1], w_all[:1])
        self.assertTrue(y_s1.shape == (1, 5, cfg.hidden_size))
        self.assertTrue(all(np.all(np.isfinite(v)) for v in jax.tree.leaves(jax.device_get(gp_s1))))
        sharded_runs.append(
            (sl, st, np.asarray(y_s2), np.asarray(gx_s2), jax.device_get(gp_s2), np.asarray(y_s1), np.asarray(gx_s1))
        )

    with m3_sharding.allow_unsharded_construction():
      for sl, st, y_s2, gx_s2, gp_s2, y_s1, gx_s1 in sharded_runs:
        ref_m = ia.Inkling2Attention(cfg, sl, rngs=nnx.Rngs(0))
        nnx.update(ref_m, st)
        (_, y_u2), (gx_u2, gp_u2) = _WEIGHTED_VG(ref_m, x_all, w_all)
        for gs, gu in zip((y_s2, gx_s2, *jax.tree.leaves(gp_s2)), (y_u2, gx_u2, *jax.tree.leaves(gp_u2)), strict=True):
          _close(gs, gu, 1e-5)
        _close(y_s1, y_u2[:1], 1e-5)
        _close(gx_s1, gx_u2[:1], 1e-5)

  def test_decode_cache_segment_switch_and_mixed_batch(self):
    with m3_sharding.allow_unsharded_construction():
      cfg = _tiny_cfg(param_dtype=DType.FLOAT32, compute_dtype=DType.FLOAT32)
      x = jax.random.normal(jax.random.PRNGKey(13), (6, 8, cfg.hidden_size))
      x = x.at[5, 6:].set(x[0, 6:])
      x_pre = x[:, :6].at[5].set(-x[0, :6])
      seg_pre = jnp.array(
          [
              [1, 1, 1, 1, 1, 1],
              [1, 1, 1, 1, 2, 2],
              [1, 1, 1, 1, 1, 1],
              [0, 0, 0, 0, 0, 0],
              [1, 1, 1, 1, 1, 1],
              [1, 1, 1, 1, 1, 1],
          ],
          jnp.int32,
      )
      seg_step = jnp.array([[2, 2], [2, 2], [0, 0], [1, 1], [0, 2], [2, 2]], jnp.int32)
      full_seg = jnp.concatenate([seg_pre, seg_step], axis=1)
      pos = jnp.broadcast_to(jnp.arange(8, dtype=jnp.int32), (6, 8)).at[3, 6:].set(jnp.arange(2, dtype=jnp.int32))
      cache_fn = nnx.jit(lambda mod, a, c, s: mod(a, segment_ids=s, cache=c))
      ref_fn = nnx.jit(lambda mod, a, s, p: mod(a, segment_ids=s, position_ids=p))
      iso_fn = nnx.jit(lambda mod, a, s: mod(a, segment_ids=s))
      for sl in (True, False):
        with self.subTest(is_sliding=sl):
          m = ia.Inkling2Attention(cfg, sl, rngs=nnx.Rngs(4))
          _, c_pre = cache_fn(m, x_pre, m.init_cache(6, 10, jnp.float32), seg_pre)
          y_step, c_step = cache_fn(m, x[:, 6:], c_pre, seg_step)
          ref = ref_fn(m, x, full_seg, pos)
          iso = iso_fn(m, x[3:4, 6:], seg_step[3:4])
          for r in (0, 1, 3, 4):
            _close(y_step[r], ref[r, 6:], 1e-6)
          _close(y_step[3:4], iso, 1e-6)
          _close(y_step[5], y_step[0], 1e-6)
          np.testing.assert_array_equal(np.asarray(y_step[2]), 0.0)
          for a, b in zip(c_pre, c_step, strict=True):
            np.testing.assert_array_equal(np.asarray(a[2]), np.asarray(b[2]))
          self.assertEqual(c_step.write_index.tolist(), [8, 8, 6, 2, 7, 8])
          y_1, c_1 = cache_fn(m, x[:, 6:7], c_pre, seg_step[:, :1])
          for r in (0, 1, 3, 5):
            _close(y_1[r], ref[r, 6:7], 1e-6)
          _close(y_1[3:4], iso[:, :1], 1e-6)
          for a, b in zip(c_pre, c_1, strict=True):
            np.testing.assert_array_equal(np.asarray(a[2]), np.asarray(b[2]))


if __name__ == "__main__":
  absltest.main()
