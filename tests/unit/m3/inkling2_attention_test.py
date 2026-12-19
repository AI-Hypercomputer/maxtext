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
import jax.numpy as jnp
from maxtext.configs.components import DType
from maxtext.m3.core import sharding as m3_sharding
from maxtext.m3.models.inkling2 import Inkling2Config, inkling2_attention as ia
import numpy as np
from tests.unit.m3 import inkling2_golden_loader as golden_loader


def _f64_cfg(**kw) -> Inkling2Config:
  """Builds tiny attention config matching the float64 golden checkpoint shape."""
  ov = {"model_type": "inkling2_text", "hidden_size": 16, "num_hidden_layers": 2, "num_attention_heads": 2, "head_dim": 8}
  ov |= {"num_key_value_heads": 1, "sliding_window_size": 4, "rel_extent": 4, "log_scaling_n_floor": 2}
  ov |= {"loop_num_passes": 1, "qk_l2_clip_threshold": 1.5, "rel_l2_clip_threshold": 1.2, "layer_types": None}
  ov |= {"loop_gate_rank": None, "loop_layer_index_start": None, "loop_layer_index_end": None} | kw
  return Inkling2Config.inkling2_tiny(**ov)


def _load_f64_attn(golden, cfg: Inkling2Config, block_size: int = 1024) -> ia.Inkling2Attention:
  """Loads the float64 golden weights into a global `Inkling2Attention` module."""
  m = ia.Inkling2Attention(cfg, False, param_dtype=jnp.float64, attention_block_size=block_size, rngs=nnx.Rngs(0))
  w = {k[15:]: jnp.asarray(v, jnp.float64) for k, v in golden.items() if k.startswith("f64_rel_attn/w/")}
  r, rp = m.relative_position_bias, "relative_position_bias"
  m.q_proj.kernel[...], m.q_norm.scale[...] = w["q_proj.linear.weight"].T, w["q_proj.norm.scale"]
  m.k_proj.kernel[...], m.v_proj.kernel[...] = w["k_proj.linear.weight"].T, w["v_proj.linear.weight"].T
  for sc, p in ((m.k_sconv, "k_proj.sconv"), (m.v_sconv, "v_proj.sconv")):
    sc.static_weight[...], sc.weight_proj.kernel[...] = w[f"{p}.static_weight"], w[f"{p}.weight_proj.weight"].T
  m.gate_proj.kernel[...], m.o_proj.kernel[...] = w["o_proj.gate_proj.weight"].T, w["o_proj.linear.weight"].T
  r.linear.kernel[...], r.norm.scale[...] = w[f"{rp}.linear.weight"].T, w[f"{rp}.norm.scale"]
  m.sink_proj.kernel[...], r.proj[...] = w["sink_proj.weight"].T, w[f"{rp}.proj"]
  return m


def _dense_attn_ref(q, k, v, pos, *, seg, rel_logits, sinks, scaling: float, win: int = 0):
  """Computes materialized GQA softmax attention with relative bias and sinks."""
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


class Inkling2AttentionTest(absltest.TestCase):

  def test_f64_rel_attn_golden_and_negatives(self):
    if (g := golden_loader.load_golden_npz()) is None:
      self.skipTest("Inkling-2 golden .npz unavailable offline.")
    with jax.enable_x64(), m3_sharding.allow_unsharded_construction():
      x, mask = jnp.asarray(g["f64_rel_attn/in_x"], jnp.float64), jnp.asarray(g["f64_rel_attn/in_mask"], jnp.float64)
      ref = np.asarray(g["f64_rel_attn/out"], np.float64)

      def _run(c, zero_sinks=False, block_size: int = 1024, **kw):
        mod = _load_f64_attn(g, c, block_size=block_size)
        mod.sink_proj.kernel[...] *= 0.0 if zero_sinks else 1.0
        return mod(x, attention_mask=mask, **kw)

      for bs in (8, 2):
        _close(_run(_f64_cfg(), block_size=bs), ref, 1e-12)

      for name, bad in (
          ("rev_pos", _run(_f64_cfg(), position_ids=jnp.arange(5, -1, -1, dtype=jnp.int32)[None])),
          ("no_log_scale", _run(_f64_cfg(log_scaling_alpha=0.0))),
          ("zero_sinks", _run(_f64_cfg(), zero_sinks=True)),
          ("no_l2_clip", _run(_f64_cfg(qk_l2_clip_threshold=1e9, rel_l2_clip_threshold=1e9))),
      ):
        self.assertGreater(float(np.max(np.abs(np.asarray(bad) - ref))), 1e-2, name)

  def test_l2_clip_zero_grad_and_padding_finite(self):
    val, grad = jax.value_and_grad(lambda z: jnp.sum(ia.l2_clip(z, 1.5)))(jnp.zeros((2, 3, 8), jnp.float32))
    self.assertTrue(float(val) == 0.0 and np.allclose(grad, 1.0, atol=1e-6))
    with m3_sharding.allow_unsharded_construction():
      cfg = Inkling2Config.inkling2_tiny(param_dtype=DType.FLOAT32, compute_dtype=DType.FLOAT32)
      self.assertRaises(ValueError, ia.Inkling2Attention, cfg, True, attention_block_size=0, rngs=nnx.Rngs(0))
      seg, x = jnp.array([[1, 1, 0, 0]], jnp.int32), jax.random.normal(jax.random.PRNGKey(2), (1, 4, cfg.hidden_size))
      for sl in (True, False):
        m = ia.Inkling2Attention(cfg, sl, rngs=nnx.Rngs(1))
        np.testing.assert_array_equal(np.asarray(m(x, segment_ids=seg)[:, 2:]), 0.0)
        y, (gx, gp) = nnx.value_and_grad(lambda mod, a: jnp.sum(mod(a, segment_ids=seg)), argnums=(1, 0))(m, x)
        self.assertTrue(all(np.all(np.isfinite(v)) for v in (y, gx, *jax.tree.leaves(gp))))

  def test_chunked_dense_parity_and_separable_qkv_grad(self):
    ks = jax.random.split(jax.random.PRNGKey(7), 5)
    q, k, v = [jax.random.normal(ks[i], (1, 10, nh, 8)) for i, nh in enumerate((4, 2, 2))]
    rel, sinks = jax.random.normal(ks[3], (1, 4, 10, 6)), jax.random.normal(ks[4], (1, 4, 10, 1))
    pos, seg = (jnp.array(r, jnp.int32) for r in ([[0, 1, 2, 3, 4, 0, 1, 2, 0, 0]], [[1, 1, 1, 1, 1, 2, 2, 2, 0, 0]]))
    kw = {"q_segment_ids": seg, "kv_segment_ids": seg, "rel_logits": rel, "sinks": sinks, "scaling": 8**-0.5}
    _ba, kw4 = ia.blocked_attention_with_bias_and_sinks, kw | {"block_size": 3, "window_size": 4}
    for win in (0, 4):
      got = _ba(q, k, v, pos, pos, block_size=3, window_size=win, **kw)
      _close(got, _dense_attn_ref(q, k, v, pos, seg=seg, rel_logits=rel, sinks=sinks, scaling=8**-0.5, win=win))
    bm3 = jnp.ones((1, 10, 10), jnp.bool_).at[:, 2:5, 1].set(False)
    got_add = _ba(q, k, v, pos, pos, attention_mask=jnp.where(bm3[:, None], 0.0, -jnp.inf), **kw4)
    for m_in in (bm3, jnp.broadcast_to(bm3[:, None], (1, 4, 10, 10))):
      _close(_ba(q, k, v, pos, pos, attention_mask=m_in, **kw4), got_add, 1e-6)
    self.assertGreater(float(np.max(np.abs(np.asarray(got_add) - np.asarray(got)))), 1e-2)
    self.assertRaisesRegex(ValueError, r"Invalid block_size=.*t_kv=", _ba, q, k[:, :0], v[:, :0], pos, pos[:, :0], **kw4)
    with m3_sharding.allow_unsharded_construction():
      for sl, dt in ((True, jnp.float32), (True, jnp.bfloat16), (False, jnp.float32), (False, jnp.bfloat16)):
        cp = (DType.FLOAT32, DType.BFLOAT16) if dt == jnp.float32 else (DType.BFLOAT16, DType.FLOAT32)
        cfg = Inkling2Config.inkling2_tiny(param_dtype=cp[0] if sl else cp[1], compute_dtype=cp[0])
        m = ia.Inkling2Attention(cfg, sl, conv_param_dtype=dt, rngs=nnx.Rngs(3))
        qi, ki, vi = (jax.random.normal(k_i, (1, 6, cfg.hidden_size), dt) for k_i in jax.random.split(ks[0], 3))
        y, (gp, gq, gk, gv) = nnx.value_and_grad(
            lambda mod, a, b, d: jnp.sum(mod(a, k_input=b, v_input=d).astype(jnp.float32)), argnums=(0, 1, 2, 3)
        )(m, qi, ki, vi)
        self.assertTrue(y.dtype == jnp.float32 and min(float(jnp.max(jnp.abs(g))) for g in (gq, gk, gv)) > 1e-4)
        self.assertTrue(all(np.all(np.isfinite(np.asarray(g, np.float32))) for g in (gq, gk, gv, *jax.tree.leaves(gp))))
        self.assertEqual(m.q_proj.precision, jax.lax.Precision.HIGHEST if cp[0] == DType.FLOAT32 else None)

  def test_decode_cache_matches_prefill(self):
    with m3_sharding.allow_unsharded_construction():
      cfg = Inkling2Config.inkling2_tiny(sliding_window_size=4, param_dtype=DType.FLOAT32, compute_dtype=DType.FLOAT32)
      xb = jax.random.normal(jax.random.PRNGKey(11), (2, 7, cfg.hidden_size))
      x, x_bf = xb[:1], xb[:1, :5].astype(jnp.bfloat16)
      seg_r, seg_1 = jnp.array([[1, 1, 1, 1], [1, 1, 0, 0]], jnp.int32), jnp.ones((2, 1), jnp.int32)
      step_fn = nnx.jit(lambda mod, xt, c: mod(xt, cache=c))
      for sl in (True, False):
        m, steps = ia.Inkling2Attention(cfg, sl, rngs=nnx.Rngs(4)), []
        prefill, cache = m(x), m.init_cache(1, 8, jnp.float32)
        for t in range(7):
          yt, cache = step_fn(m, x[:, t : t + 1], cache)
          steps.append(yt)
        _close(jnp.concatenate(steps, 1), prefill)
        p_hi, c_hi = m(x[:, :5], cache=m.init_cache(1, 8, jnp.float32))
        d5, c_hi = step_fn(m, x[:, 5:6], c_hi)
        _close(jnp.concatenate([p_hi, d5, step_fn(m, x[:, 6:7], c_hi)[0]], 1), prefill)
        pr, cr = m(xb[:, :4], segment_ids=seg_r, cache=m.init_cache(2, 8, jnp.float32))
        dr, cr = m(xb[:, 4:5], segment_ids=seg_1, cache=cr)
        _close(jnp.concatenate([pr[:1], dr[:1]], 1), prefill[:, :5])
        _close(jnp.concatenate([pr[1:2, :2], dr[1:2]], 1), m(jnp.concatenate([xb[1:2, :2], xb[1:2, 4:5]], 1)))
        self.assertEqual(cr.write_index.tolist(), [5, 3])
        md = ia.Inkling2Attention(Inkling2Config.inkling2_tiny(), sl, rngs=nnx.Rngs(6))
        yu, (yc, _) = md(x_bf), md(x_bf, cache=(cd := md.init_cache(1, 8)))
        self.assertEqual((yu.dtype, yc.dtype, cd.k_cache.dtype), (jnp.bfloat16,) * 3)
        _close(yc.astype(jnp.float32), yu.astype(jnp.float32), 5e-3 if sl else 1e-5)

  def test_sharding_metadata_and_multidevice_jit(self):
    with m3_sharding.enter_mesh_scope(m3_sharding.create_mesh(ici={"fsdp": 2, "tensor": 2}, devices=jax.devices()[:4])):
      cfg = Inkling2Config.inkling2_tiny(param_dtype=DType.FLOAT32)
      mods = [ia.Inkling2Attention(cfg, sl, rngs=nnx.Rngs(5)) for sl in (True, False)]
      metas = [n.get_metadata() for m in mods for _, n in nnx.iter_graph(m) if isinstance(n, nnx.Param)]
      self.assertTrue(metas and all(mt.get("out_sharding") is not None and mt.get("eager_sharding") for mt in metas))
      x_all, jit_fn = jax.random.normal(jax.random.PRNGKey(14), (2, 5, cfg.hidden_size)), nnx.jit(lambda mod, a: mod(a))
      outs = [(b, jit_fn(m, x_all[:b])) for b in (1, 2) for m in mods]
      self.assertTrue(all(o.shape == (b, 5, cfg.hidden_size) and np.all(np.isfinite(o)) for b, o in outs))


if __name__ == "__main__":
  absltest.main()
