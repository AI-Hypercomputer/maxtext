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

"""Unit tests for router-level `forced_routed_experts` replay in `maxtext.m3.core.moe`."""

import dataclasses
import functools
import re
from types import SimpleNamespace
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import jax
import jax.numpy as jnp
from jax.sharding import NamedSharding
import numpy as np

from maxtext.kernels.megablox import pallas_mosaic_tpu_v2_gmm_kernel as gmm_v2
# pylint: disable=too-many-positional-arguments
from maxtext.kernels.megablox import pallas_mosaic_tpu_v2_tgmm_kernel as tgmm_v2
from maxtext.m3.core import kernels as m3_kernels
from maxtext.m3.core import moe as m3_moe
from maxtext.m3.core.sharding import DefaultSharding, create_mesh


def _make_expert_weights(
    num_experts: int = 4, embed: int = 16, mlp: int = 12, *, dtype=jnp.float32, seed: int = 10
) -> tuple[jax.Array, jax.Array, jax.Array]:
  """Builds deterministic `(wi_0, wi_1, wo)` expert weight tensors."""
  k0, k1, k2 = jax.random.split(jax.random.key(seed), 3)
  return tuple(
      (jax.random.normal(k, shape, dtype=jnp.float32) * 0.15).astype(dtype)
      for k, shape in zip((k0, k1, k2), ((num_experts, embed, mlp), (num_experts, embed, mlp), (num_experts, mlp, embed)))
  )


def _normalize_hlo(hlo_text: str) -> str:
  """Strips module header, debug-location tables, and monotonic SSA counters."""
  kept, skip, mapping = [], False, {}
  for line in hlo_text.splitlines():
    st = line.strip()
    if st in ("FileNames", "FunctionNames", "FileLocations", "StackFrames"):
      skip = True
    elif skip and (not st or st.startswith("ENTRY ") or (st.startswith("%") and st.endswith("{"))):
      skip = False
    if st.startswith("HloModule ") or skip:
      continue
    kept.append(re.sub(r",?\s*stack_frame_id=\d+", "", re.sub(r",?\s*metadata=\{[^}]*\}", "", line)))
  return re.sub(
      r"(%[A-Za-z_][A-Za-z0-9_.-]*?)\.\d+\b",
      lambda m: mapping.setdefault(m.group(0), f"{m.group(1)}.N{len(mapping)}"),
      "\n".join(kept),
  )


def _jit_val_grad(fn, cotangent, *args, argnums=(0, 1, 2, 3, 4)):
  """JIT-compiles `fn` returning `(output, grads)` against `cotangent`."""

  def _loss(*a):
    y = fn(*a)
    return jnp.sum(y * cotangent), y

  (_, out), grads = jax.jit(jax.value_and_grad(_loss, argnums=argnums, has_aux=True))(*args)
  return out, grads


class NoneReplayZeroOverheadTest(parameterized.TestCase):
  """Verifies `forced_routed_experts=None` is a zero-overhead no-op with identical HLO."""

  def test_none_forced_routed_experts_matches_base_hlo_and_grads(self):
    if jax.device_count() < 4:
      self.skipTest(f"Requires >= 4 CPU devices; got {jax.device_count()}.")
    mesh = create_mesh(ici={"fsdp": 1, "expert": 2, "tensor": 2}, devices=jax.devices()[:4])
    x = jax.random.normal(jax.random.key(0), (4, 4, 16), dtype=jnp.float32)
    logits = jax.random.normal(jax.random.key(1), (4, 4, 4), dtype=jnp.float32)
    weights, indices, _ = m3_moe.route_top_k(logits, 2, scoring="softmax", norm_topk_prob=True)
    wi_0, wi_1, wo = _make_expert_weights(num_experts=4, embed=16, mlp=12)
    ex = m3_moe.MoEExecutor(
        kind="tokamax", batch=("data", "fsdp", "expert"), experts="expert", mlp="tensor", length="context"
    )
    with jax.set_mesh(mesh):
      fn_def, fn_none = jax.jit(ex), jax.jit(functools.partial(ex, forced_routed_experts=None))
      hlo_def = _normalize_hlo(fn_def.lower(x, weights, indices, wi_0, wi_1, wo).compile().as_text())
      self.assertEqual(hlo_def, _normalize_hlo(fn_none.lower(x, weights, indices, wi_0, wi_1, wo).compile().as_text()))
      fn_forced = jax.jit(lambda x_i, p_i, f_i, w0, w1, w_o: ex(x_i, p_i, None, w0, w1, w_o, f_i))
      self.assertNotEqual(
          hlo_def,
          _normalize_hlo(
              fn_forced.lower(x, jax.nn.softmax(logits, axis=-1), indices, wi_0, wi_1, wo).compile().as_text()
          ),
      )
      g_def = jax.jit(jax.grad(lambda *a: jnp.sum(ex(a[0], a[1], indices, *a[2:])), argnums=(0, 1, 2)))
      g_none = jax.jit(
          jax.grad(lambda *a: jnp.sum(ex(a[0], a[1], indices, *a[2:], forced_routed_experts=None)), argnums=(0, 1, 2))
      )
      self.assertEqual(
          _normalize_hlo(g_def.lower(x, weights, wi_0, wi_1, wo).compile().as_text()),
          _normalize_hlo(g_none.lower(x, weights, wi_0, wi_1, wo).compile().as_text()),
      )
      self.assertEqual(
          float(
              jnp.max(jnp.abs(fn_def(x, weights, indices, wi_0, wi_1, wo) - fn_none(x, weights, indices, wi_0, wi_1, wo)))
          ),
          0.0,
      )
      for gd, gn in zip(g_def(x, weights, wi_0, wi_1, wo), g_none(x, weights, wi_0, wi_1, wo)):
        self.assertEqual(float(jnp.max(jnp.abs(gd - gn))), 0.0)

  def test_fused_none_forced_routed_experts_matches_base_hlo(self):
    if jax.device_count() < 4:
      self.skipTest(f"Requires >= 4 CPU devices; got {jax.device_count()}.")
    x = jax.random.normal(jax.random.key(0), (4, 4, 16), dtype=jnp.float32)
    logits = jax.random.normal(jax.random.key(1), (4, 4, 4), dtype=jnp.float32)
    weights, indices, probs = m3_moe.route_top_k(logits, 2, scoring="softmax", norm_topk_prob=True)
    wi_0, wi_1, wo = _make_expert_weights(num_experts=4, embed=16, mlp=12)
    w_gu_4d, w_gu_3d = jnp.stack([wi_0, wi_1], axis=2), jnp.concatenate([wi_0, wi_1], axis=-1)
    cases = (
        (
            create_mesh(ici={"fsdp": 1, "expert": 2, "tensor": 2}, devices=jax.devices()[:4]),
            m3_moe.MoEExecutor(
                kind="tokamax", batch=("data", "fsdp", "expert"), experts="expert", mlp="tensor", length="context"
            ),
            w_gu_4d,
        ),
        (create_mesh(devices=jax.devices()[:1]), m3_moe.RAGGED_DOT, w_gu_3d),
    )
    for mesh, ex, w_gu in cases:
      with jax.set_mesh(mesh):
        c_def = jax.jit(ex.fused).lower(x, weights, indices, w_gu, wo).compile()
        c_none = (
            jax.jit(functools.partial(ex.fused, forced_routed_experts=None))
            .lower(x, weights, indices, w_gu, wo)
            .compile()
        )
        self.assertEqual(_normalize_hlo(c_def.as_text()), _normalize_hlo(c_none.as_text()))
        self.assertEqual(
            float(jnp.max(jnp.abs(c_def(x, weights, indices, w_gu, wo) - c_none(x, weights, indices, w_gu, wo)))), 0.0
        )
        h_forced = _normalize_hlo(
            jax.jit(lambda x_i, p_i, f_i, gu, dn, cur=ex: cur.fused(x_i, p_i, None, gu, dn, forced_routed_experts=f_i))
            .lower(x, probs, indices, w_gu, wo)
            .compile()
            .as_text()
        )
        self.assertNotEqual(_normalize_hlo(c_def.as_text()), h_forced)
        g_def_c = (
            jax.jit(
                jax.grad(lambda xi, wi, gu, dn, cur=ex: jnp.sum(cur.fused(xi, wi, indices, gu, dn)), argnums=(0, 1, 2, 3))
            )
            .lower(x, weights, w_gu, wo)
            .compile()
        )
        g_none_c = (
            jax.jit(
                jax.grad(
                    lambda xi, wi, gu, dn, cur=ex: jnp.sum(
                        cur.fused(xi, wi, indices, gu, dn, forced_routed_experts=None)
                    ),
                    argnums=(0, 1, 2, 3),
                )
            )
            .lower(x, weights, w_gu, wo)
            .compile()
        )
        self.assertEqual(_normalize_hlo(g_def_c.as_text()), _normalize_hlo(g_none_c.as_text()))
        for gd, gn in zip(g_def_c(x, weights, w_gu, wo), g_none_c(x, weights, w_gu, wo)):
          self.assertEqual(float(jnp.max(jnp.abs(gd - gn))), 0.0)


class NaturalTopKExactEquivalenceTest(parameterized.TestCase):
  """Verifies 0.0 max abs diff forward & backward when `forced_routed_experts == natural_top_k`."""

  @parameterized.named_parameters(
      ("softmax_norm", "softmax", True, 1.5, False, 0.0),
      ("topk_softmax_unnorm", "topk_softmax", False, 1.0, False, 0.0),
      ("sigmoid_norm_bias_groups", "sigmoid", True, 2.5, True, 1e-20),
  )
  def test_route_top_k_natural_replay_exact_zero_diff_fwd_and_bwd(
      self, scoring, norm_topk_prob, scale, use_bias_groups, eps
  ):
    k0, k1, k2 = jax.random.split(jax.random.key(42), 3)
    num_experts, top_k = 8, 2
    logits = jax.random.normal(k0, (3, 4, num_experts), dtype=jnp.float32)
    logits = logits + jnp.arange(num_experts, dtype=jnp.float32) * 1e-2
    cot_w = jax.random.normal(k2, (3, 4, top_k), dtype=jnp.float32)
    kw = {"scoring": scoring, "norm_topk_prob": norm_topk_prob, "routed_scaling_factor": scale, "eps": eps}
    if use_bias_groups:
      bias = jax.random.normal(k1, (num_experts,), dtype=jnp.float32) * 0.1
      kw.update({"e_score_correction_bias": bias, "num_group": 4, "topk_group": 2})

    nat_w, nat_idx, nat_probs = m3_moe.route_top_k(logits, top_k, forced_routed_experts=None, **kw)
    rep_w, rep_idx, rep_probs = m3_moe.route_top_k(logits, top_k, forced_routed_experts=nat_idx, **kw)
    self.assertEqual(float(jnp.max(jnp.abs(rep_w - nat_w))), 0.0)
    self.assertTrue(bool(jnp.array_equal(rep_idx, nat_idx)))
    self.assertEqual(float(jnp.max(jnp.abs(rep_probs - nat_probs))), 0.0)

    def _loss(l_in, forced):
      return jnp.sum(m3_moe.route_top_k(l_in, top_k, forced_routed_experts=forced, **kw)[0] * cot_w)

    grad_nat = jax.jit(lambda l: jax.grad(_loss)(l, None))(logits)
    grad_rep = jax.jit(lambda l: jax.grad(_loss)(l, nat_idx))(logits)
    self.assertEqual(float(jnp.max(jnp.abs(grad_rep - grad_nat))), 0.0)

  @parameterized.named_parameters(
      ("dense_sep", "dense"),
      ("tokamax_ep2_tp2_sep", "tokamax_ep2"),
      ("tokamax_ep4_overflow_sep", "tokamax_ep4_ov"),
  )
  def test_executor_natural_top_k_exact_zero_diff_fwd_and_bwd(self, mode):
    if mode != "dense" and jax.device_count() < 4:
      self.skipTest(f"Requires >= 4 CPU devices; got {jax.device_count()}.")
    num_experts, top_k = 8, 2
    k0, k1, k2 = jax.random.split(jax.random.key(101), 3)
    x = jax.random.normal(k0, (4, 4, 16), dtype=jnp.float32)
    logits = (
        jax.random.normal(k1, (4, 4, num_experts), dtype=jnp.float32) + jnp.arange(num_experts, dtype=jnp.float32) * 1e-2
    )
    cot = jax.random.normal(k2, x.shape, dtype=jnp.float32)
    wi_0, wi_1, wo = _make_expert_weights(num_experts=num_experts, embed=16, mlp=12, seed=17)
    if mode == "dense":
      mesh, ex = create_mesh(devices=jax.devices()[:1]), m3_moe.DENSE
    elif mode == "tokamax_ep2":
      mesh = create_mesh(ici={"fsdp": 1, "expert": 2, "tensor": 2}, devices=jax.devices()[:4])
      ex = m3_moe.MoEExecutor(kind="tokamax", batch=("data", "fsdp"), experts="expert", mlp="tensor", length="context")
    else:
      mesh = create_mesh(ici={"fsdp": 1, "expert": 4, "tensor": 1}, devices=jax.devices()[:4])
      ex = m3_moe.MoEExecutor(
          kind="tokamax", batch=("data", "fsdp", "expert"), experts="expert", mlp="tensor", dropless_buffer_factor=1.25
      )

    kw = {"scoring": "softmax", "norm_topk_prob": True, "routed_scaling_factor": 1.5}
    nat_w, nat_idx, nat_probs = jax.jit(lambda l: m3_moe.route_top_k(l, top_k, **kw))(logits)
    zero_w = jnp.zeros_like(nat_w)
    with jax.set_mesh(mesh):

      def _rep_fwd(x_i, w_i, fi_i, p_i, w0, w1, w_o):
        return ex(
            x_i,
            w_i,
            fi_i,
            w0,
            w1,
            w_o,
            forced_routed_experts=fi_i,
            router_probs=p_i,
            norm_topk_prob=True,
            routed_scaling_factor=1.5,
        )

      def _nat(x_i, l_i, w0, w1, w_o):
        return ex(x_i, *m3_moe.route_top_k(l_i, top_k, **kw)[:2], w0, w1, w_o)

      def _rep(x_i, l_i, fi_i, w0, w1, w_o):
        return _rep_fwd(x_i, zero_w, fi_i, jax.nn.softmax(l_i, axis=-1), w0, w1, w_o)

      out_n = jax.jit(ex)(x, nat_w, nat_idx, wi_0, wi_1, wo)
      out_e = jax.jit(_rep_fwd)(x, zero_w, nat_idx, nat_probs, wi_0, wi_1, wo)
      _, g_n = _jit_val_grad(_nat, cot, x, logits, wi_0, wi_1, wo)
      _, g_e = _jit_val_grad(_rep, cot, x, logits, nat_idx, wi_0, wi_1, wo, argnums=(0, 1, 3, 4, 5))
      self.assertEqual(float(jnp.max(jnp.abs(out_e - out_n))), 0.0)
      for ge, gn in zip(g_e, g_n):
        self.assertLessEqual(float(jnp.max(jnp.abs(ge - gn))), 1e-6)

  def test_explicit_mesh_and_sequence_sharding_partition_forced_routed_experts(self):
    if jax.device_count() < 4:
      self.skipTest(f"Requires >= 4 CPU devices; got {jax.device_count()}.")
    mesh_exp = create_mesh(ici={"context": 2, "expert": 2}, devices=jax.devices()[:4], explicit=True)
    sharding = DefaultSharding()
    ex = m3_moe.moe_from_config(
        SimpleNamespace(num_experts=4, sparse_matmul=True, use_tokamax_gmm=True, use_gmm_v2=True), sharding
    )
    self.assertEqual(ex.length, "context")
    x = jax.random.normal(jax.random.key(7), (4, 4, 16), dtype=jnp.float32)
    logits = jax.random.normal(jax.random.key(8), (4, 4, 4), dtype=jnp.float32) + jnp.arange(4, dtype=jnp.float32) * 1e-2
    cot = jax.random.normal(jax.random.key(9), x.shape, dtype=jnp.float32)
    wi_0, wi_1, wo = _make_expert_weights(num_experts=4, embed=16, mlp=12, seed=21)
    nat_w, nat_idx, nat_probs = m3_moe.route_top_k(logits, 2, scoring="softmax", norm_topk_prob=True)
    with jax.set_mesh(mesh_exp):
      tok_s = NamedSharding(mesh_exp, sharding("tokens", ("batch", "length", "embed"), m3_moe.TensorType.ACTIVATION))
      w0_s = NamedSharding(mesh_exp, sharding("wi_0", ("experts", "expert_embed", "expert_mlp")))
      wo_s = NamedSharding(mesh_exp, sharding("wo", ("experts", "expert_mlp", "expert_embed")))
      args = tuple(
          jax.device_put(a, s)
          for a, s in zip((x, nat_probs, nat_idx, wi_0, wi_1, wo), (tok_s, tok_s, tok_s, w0_s, w0_s, wo_s))
      )
      w_d, cot_d = jnp.zeros_like(jax.device_put(nat_w, tok_s)), jax.device_put(cot, tok_s)
      out_n, g_n = _jit_val_grad(
          lambda x_i, p_i, f_i, w0, w1, w_o: ex(
              x_i, *m3_moe.apply_forced_routed_experts(p_i, f_i, norm_topk_prob=True), w0, w1, w_o
          ),
          cot_d,
          *args,
          argnums=(0, 1, 3, 4, 5),
      )
      out_r, g_r = _jit_val_grad(
          lambda x_i, p_i, f_i, w0, w1, w_o: ex(
              x_i, w_d, f_i, w0, w1, w_o, forced_routed_experts=f_i, router_probs=p_i, norm_topk_prob=True
          ),
          cot_d,
          *args,
          argnums=(0, 1, 3, 4, 5),
      )
      self.assertEqual(float(jnp.max(jnp.abs(np.asarray(out_r) - np.asarray(out_n)))), 0.0)
      for gr, gn in zip(g_r, g_n):
        self.assertLessEqual(float(jnp.max(jnp.abs(np.asarray(gr) - np.asarray(gn)))), 1e-6)


class ForcedExpertOverrideAndNegativeControlTest(parameterized.TestCase):
  """Verifies non-natural forced expert override matches manual math and shifts away from natural top-k."""

  @parameterized.named_parameters(
      ("softmax_norm", "softmax", True, 1.4),
      ("topk_softmax", "topk_softmax", False, 1.0),
      ("sigmoid_norm", "sigmoid", True, 2.5),
  )
  def test_route_top_k_non_natural_override_matches_manual_and_differs_from_natural(self, scoring, norm_topk_prob, scale):
    num_experts, top_k = 4, 2
    k0, k1, k2 = jax.random.split(jax.random.key(303), 3)
    x = jax.random.normal(k0, (4, 3, 16), dtype=jnp.float32)
    logits = jax.random.normal(k1, (4, 3, num_experts), dtype=jnp.float32)
    cotangent = jax.random.normal(k2, x.shape, dtype=jnp.float32)
    wi_0, wi_1, wo = _make_expert_weights(num_experts=num_experts, embed=16, mlp=12, seed=31)
    kw = {"scoring": scoring, "norm_topk_prob": norm_topk_prob, "routed_scaling_factor": scale}
    nat_w, nat_idx, _ = m3_moe.route_top_k(logits, top_k, **kw)
    forced_idx = (nat_idx + 2) % num_experts

    def manual_reference(x_in, l_in, w0, w1, w_out):
      l_f32 = l_in.astype(jnp.float32)
      if scoring == "softmax":
        w = jnp.take_along_axis(jax.nn.softmax(l_f32, axis=-1), forced_idx, axis=-1)
      elif scoring == "topk_softmax":
        w = jax.nn.softmax(jnp.take_along_axis(l_f32, forced_idx, axis=-1), axis=-1)
      else:
        w = jnp.take_along_axis(jax.nn.sigmoid(l_f32), forced_idx, axis=-1)
      w = (w / jnp.sum(w, axis=-1, keepdims=True) if norm_topk_prob else w) * scale
      prec = jax.lax.Precision.HIGHEST
      hid = jax.nn.silu(jnp.einsum("bsd,edm->bsem", x_in, w0, precision=prec)) * jnp.einsum(
          "bsd,edm->bsem", x_in, w1, precision=prec
      )
      chosen = jnp.take_along_axis(
          jnp.einsum("bsem,emd->bsed", hid, w_out, precision=prec), forced_idx[..., None], axis=2
      )
      return jnp.sum(chosen * w[..., None], axis=2)

    def _run_step(fn):
      return jax.jit(
          jax.value_and_grad(
              lambda x_i, l_i, w0, w1, w_o: (jnp.sum(fn(x_i, l_i, w0, w1, w_o) * cotangent), fn(x_i, l_i, w0, w1, w_o)),
              argnums=(0, 1, 2, 3, 4),
              has_aux=True,
          )
      )(x, logits, wi_0, wi_1, wo)

    (_, ref_y), ref_grads = _run_step(manual_reference)
    nat_y = m3_moe.DENSE(x, nat_w, nat_idx, wi_0, wi_1, wo)
    self.assertGreater(float(jnp.max(jnp.abs(ref_y - nat_y))), 1e-2)

    (_, got_y), got_grads = _run_step(
        lambda x_i, l_i, w0, w1, w_o: m3_moe.DENSE(
            x_i, *m3_moe.route_top_k(l_i, top_k, forced_routed_experts=forced_idx, **kw)[:2], w0, w1, w_o
        )
    )
    np.testing.assert_allclose(np.asarray(got_y), np.asarray(ref_y), rtol=1e-5, atol=1e-5)
    for g_got, g_ref in zip(got_grads, ref_grads):
      np.testing.assert_allclose(np.asarray(g_got), np.asarray(g_ref), rtol=1e-5, atol=1e-5)

  @parameterized.named_parameters(("dense", False), ("tokamax_ep2_tp2", True))
  def test_executor_non_natural_override_and_negative_control(self, sharded: bool):
    if sharded and jax.device_count() < 4:
      self.skipTest(f"Requires >= 4 CPU devices; got {jax.device_count()}.")
    k0, k1, k2 = jax.random.split(jax.random.key(309), 3)
    x = jax.random.normal(k0, (2, 3, 8), dtype=jnp.float32)
    probs = jax.nn.softmax(jax.random.normal(k1, (2, 3, 4), dtype=jnp.float32), axis=-1)
    cot = jax.random.normal(k2, x.shape, dtype=jnp.float32)
    wi_0, wi_1, wo = _make_expert_weights(num_experts=4, embed=8, mlp=6, seed=33)
    _, nat_idx = jax.lax.top_k(probs, 2)
    forced_idx = (nat_idx + 2) % 4
    kw = {"norm_topk_prob": True, "routed_scaling_factor": 1.4}
    ref_y, ref_g = _jit_val_grad(
        lambda xi, pi, w0, w1, wo_i: m3_moe.DENSE(
            xi, *m3_moe.apply_forced_routed_experts(pi, forced_idx, **kw), w0, w1, wo_i
        ),
        cot,
        x,
        probs,
        wi_0,
        wi_1,
        wo,
    )
    mesh = (
        create_mesh(ici={"fsdp": 1, "expert": 2, "tensor": 2}, devices=jax.devices()[:4])
        if sharded
        else create_mesh(devices=jax.devices()[:1])
    )
    ex_cur = (
        m3_moe.MoEExecutor(
            kind="tokamax", batch=("data", "fsdp"), experts="expert", mlp="tensor", dropless_buffer_factor=1.25
        )
        if sharded
        else m3_moe.DENSE
    )
    with jax.set_mesh(mesh):
      nat_w, _ = m3_moe.apply_forced_routed_experts(probs, nat_idx, **kw)
      self.assertGreater(float(jnp.max(jnp.abs(ref_y - jax.jit(ex_cur)(x, nat_w, nat_idx, wi_0, wi_1, wo)))), 1e-2)
      got_y, got_g = _jit_val_grad(
          lambda xi, pi, w0, w1, wo_i: ex_cur(xi, pi, None, w0, w1, wo_i, forced_routed_experts=forced_idx, **kw),
          cot,
          x,
          probs,
          wi_0,
          wi_1,
          wo,
      )
      np.testing.assert_allclose(np.asarray(got_y), np.asarray(ref_y), rtol=1e-5, atol=1e-5)
      for gg, gr in zip(got_g, ref_g):
        np.testing.assert_allclose(np.asarray(gg), np.asarray(gr), rtol=1e-5, atol=1e-5)


class ValidationFailClosedTest(parameterized.TestCase):
  """Verifies fail-closed validation on invalid shape, rank, dtype, and out-of-range expert IDs."""

  def test_router_replay_validation_and_jit_masking(self):
    probs = jnp.full((2, 3, 4), 0.25, dtype=jnp.float32)
    with self.assertRaisesRegex(ValueError, "rank"):
      m3_moe.apply_forced_routed_experts(probs, jnp.zeros((6, 2), dtype=jnp.int32))
    with self.assertRaisesRegex(ValueError, "top_k"):
      m3_moe.apply_forced_routed_experts(probs, jnp.zeros((2, 3, 0), dtype=jnp.int32))
    with self.assertRaisesRegex(ValueError, "forced_routed_experts shape"):
      m3_moe.route_top_k(probs, 2, forced_routed_experts=jnp.zeros((2, 4, 2), dtype=jnp.int32))
    with self.assertRaisesRegex(ValueError, "forced_routed_experts shape"):
      m3_moe.route_top_k(probs, 2, forced_routed_experts=jnp.zeros((2, 3, 3), dtype=jnp.int32))
    with self.assertRaisesRegex(ValueError, "integer dtype"):
      m3_moe.apply_forced_routed_experts(probs, jnp.zeros((2, 3, 2), dtype=jnp.float32))
    with self.assertRaisesRegex(ValueError, "integer dtype"):
      m3_moe.apply_forced_routed_experts(probs, jnp.zeros((2, 3, 2), dtype=jnp.bool_))

    vf = jnp.zeros((2, 3, 2), dtype=jnp.int32)
    bad_neg, bad_hi = vf.at[0, 1, 0].set(-2), vf.at[1, 0, 1].set(4)
    with self.assertRaisesRegex(ValueError, r"must be in \[-1, 4\)"):
      m3_moe.route_top_k(probs, 2, forced_routed_experts=bad_neg)
    with self.assertRaisesRegex(ValueError, r"must be in \[-1, 4\)"):
      m3_moe.apply_forced_routed_experts(probs, bad_hi)

    jit_w, jit_idx = jax.jit(m3_moe.apply_forced_routed_experts)(probs, bad_hi.at[0, 1, 0].set(-2))
    self.assertEqual((int(jit_idx[0, 1, 0]), int(jit_idx[1, 0, 1])), (-1, -1))
    self.assertEqual((float(jit_w[0, 1, 0]), float(jit_w[1, 0, 1])), (0.0, 0.0))

    with jax.enable_x64():
      w_i64, idx_i64 = jax.jit(lambda f: m3_moe.apply_forced_routed_experts(probs[:1, :1], f, norm_topk_prob=True))(
          jnp.array([[[1 << 32, 2]]], dtype=jnp.int64)
      )
      np.testing.assert_array_equal(np.asarray(idx_i64), np.array([[[-1, 2]]], dtype=np.int32))
      np.testing.assert_allclose(np.asarray(w_i64), np.array([[[0.0, 1.0]]], dtype=np.float32), rtol=1e-6, atol=1e-6)

    jaxpr = jax.make_jaxpr(lambda l, f: m3_moe.route_top_k(l, 2, scoring="sigmoid", forced_routed_experts=f)[0])(
        probs, vf
    )
    self.assertEqual([e.primitive.name for e in jaxpr.jaxpr.eqns if "reduce_m" in e.primitive.name], [])
    sig_kw = {"scoring": "sigmoid", "forced_routed_experts": vf}
    for bk in (
        {"num_group": 0},
        {"num_group": 3},
        {"num_group": 2, "topk_group": 3},
        {"e_score_correction_bias": jnp.ones(99)},
    ):
      with self.assertRaises(ValueError):
        m3_moe.route_top_k(probs, 2, **sig_kw, **bk)
    m3_moe.route_top_k(probs, 2, num_group=2, e_score_correction_bias=probs[0, 0], **sig_kw)

  def test_executor_validation_fail_closed(self):
    x, probs = jnp.ones((2, 3, 8), dtype=jnp.float32), jnp.full((2, 3, 4), 0.25, dtype=jnp.float32)
    weights, indices = jnp.full((2, 3, 2), 0.5, dtype=jnp.float32), jnp.zeros((2, 3, 2), dtype=jnp.int32)
    wi_0, wi_1, wo = _make_expert_weights(num_experts=4, embed=8, mlp=6)
    with self.assertRaisesRegex(ValueError, "Expected 3D forced_routed_experts"):
      m3_moe.routed_experts(x, weights, indices, wi_0, wi_1, wo, forced_routed_experts=jnp.zeros((6, 2), dtype=jnp.int32))
    with self.assertRaisesRegex(ValueError, "indices shape .* must match forced_routed_experts shape"):
      m3_moe.routed_experts(
          x, weights, indices, wi_0, wi_1, wo, forced_routed_experts=jnp.zeros((2, 3, 3), dtype=jnp.int32)
      )
    with self.assertRaisesRegex(ValueError, r"must be in \[-1, 4\)"):
      m3_moe.routed_experts(x, weights, indices, wi_0, wi_1, wo, forced_routed_experts=indices.at[0, 1, 0].set(-2))
    with self.assertRaisesRegex(ValueError, "indices must be provided when forced_routed_experts is None"):
      m3_moe.routed_experts(x, weights, None, wi_0, wi_1, wo)
    with self.assertRaisesRegex(ValueError, "requires full-expert router_probs"):
      m3_moe.routed_experts(x, probs, indices, wi_0, wi_1, wo, forced_routed_experts=indices, scores_are_logits=True)
    w2_0, w2_1, wo2 = _make_expert_weights(num_experts=2, embed=8, mlp=6, seed=403)
    with self.assertRaisesRegex(ValueError, "requires full-expert router_probs"):
      m3_moe.DENSE(
          x, jax.nn.softmax(jnp.ones((2, 3, 2)), axis=-1), indices, w2_0, w2_1, wo2, forced_routed_experts=indices
      )


class SentinelPaddingAndUnderflowTest(parameterized.TestCase):
  """Verifies `-1` router slot masking, all-`-1` zero output, and sigmoid underflow safety."""

  @parameterized.named_parameters(
      ("softmax_norm", "softmax", True, 1.5, 0.0),
      ("topk_softmax", "topk_softmax", False, 1.0, 0.0),
      ("sigmoid_norm_eps", "sigmoid", True, 2.5, 1e-20),
  )
  def test_route_top_k_minus_one_padding_and_sigmoid_underflow(self, scoring, norm_topk_prob, scale, eps):
    x = jax.random.normal(jax.random.key(431), (2, 3, 8), dtype=jnp.float32)
    logits = jax.random.normal(jax.random.key(432), (2, 3, 4), dtype=jnp.float32)
    wi_0, wi_1, wo = _make_expert_weights(num_experts=4, embed=8, mlp=6, seed=433)
    forced_idx = jnp.array([[[-1, -1], [2, -1], [1, 3]], [[3, 1], [2, 3], [-1, 3]]], dtype=jnp.int32)
    kw = {"scoring": scoring, "norm_topk_prob": norm_topk_prob, "routed_scaling_factor": scale, "eps": eps}
    w_routed, idx_routed, _ = m3_moe.route_top_k(logits, 2, forced_routed_experts=forced_idx, **kw)
    self.assertTrue(bool(jnp.all(jnp.isfinite(w_routed))))
    self.assertTrue(bool(jnp.array_equal(idx_routed, forced_idx)))
    self.assertEqual(float(jnp.max(jnp.abs(jnp.where(forced_idx < 0, w_routed, 0.0)))), 0.0)
    np.testing.assert_allclose(float(w_routed[0, 1, 0]), scale, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(float(w_routed[1, 2, 1]), scale, rtol=1e-6, atol=1e-6)

    if scoring == "softmax":
      all_unset = jnp.full((2, 3, 2), -1, dtype=jnp.int32)
      w_unset, idx_unset, probs_unset = m3_moe.route_top_k(logits, 2, forced_routed_experts=all_unset, **kw)
      np.testing.assert_array_equal(np.asarray(m3_moe.DENSE(x, w_unset, idx_unset, wi_0, wi_1, wo)), np.zeros_like(x))
      self.assertEqual(float(m3_moe.load_balance_loss(idx_unset, probs_unset)), 0.0)

    if scoring == "sigmoid":
      underflow_logits = jnp.full((2, 2, 4), -105.0, dtype=jnp.float32)
      for forced in (None, jnp.broadcast_to(jnp.array([0, -1], dtype=jnp.int32), (2, 2, 2))):
        w_uf, _, probs_uf = m3_moe.route_top_k(
            underflow_logits, 2, scoring="sigmoid", norm_topk_prob=True, eps=0.0, forced_routed_experts=forced
        )
        self.assertTrue(bool(jnp.all(jnp.isfinite(w_uf))) and bool(jnp.all(jnp.isfinite(probs_uf))))
        np.testing.assert_array_equal(np.asarray(w_uf), np.zeros((2, 2, 2), dtype=jnp.float32))
        grad_uf = jax.grad(
            lambda l, f=forced: jnp.sum(
                m3_moe.route_top_k(l, 2, scoring="sigmoid", norm_topk_prob=True, eps=0.0, forced_routed_experts=f)[0]
            )
        )(underflow_logits)
        np.testing.assert_array_equal(np.asarray(grad_uf), np.zeros_like(np.asarray(underflow_logits)))

  def test_extreme_negative_logits_minus_one_padding(self):
    el, ef = jnp.array([[[-2e38, 0.0], [-5.0, -5.0]]], jnp.float32), jnp.array([[[0, -1], [-1, -1]]], jnp.int32)
    w_ext, i_ext, _ = jax.jit(lambda l, f: m3_moe.route_top_k(l, 2, scoring="topk_softmax", forced_routed_experts=f))(
        el, ef
    )
    np.testing.assert_array_equal(np.asarray(i_ext), np.asarray(ef))
    np.testing.assert_allclose(np.asarray(w_ext), np.array([[[1.0, 0.0], [0.0, 0.0]]], jnp.float32))
    neg = jax.nn.softmax(jnp.where(ef[0, :1] >= 0, el[0, :1], jnp.finfo(jnp.float32).min / 2.0), axis=-1)
    self.assertEqual(float(neg[0, 0]), 0.0)
    g_ext = jax.jit(jax.grad(lambda s: jnp.sum(m3_moe.apply_forced_routed_experts(s, ef, scores_are_logits=True)[0])))(el)
    np.testing.assert_array_equal(np.asarray(g_ext), np.zeros_like(np.asarray(el)))


class EqualExpertsAndTopKReplayTest(parameterized.TestCase):
  """Verifies `num_experts == top_k` (`E=2, K=2`) gathers/softmaxes properly when `router_probs=None`."""

  @parameterized.named_parameters(("probs_indices_none", False, True), ("logits_indices_none", True, False))
  def test_equal_num_experts_and_top_k_unsharded_and_sharded(self, scores_are_logits: bool, norm_topk_prob: bool):
    x = jax.random.normal(jax.random.key(71), (2, 2, 8), dtype=jnp.float32)
    cot = jax.random.normal(jax.random.key(72), x.shape, dtype=jnp.float32)
    wi_0, wi_1, wo = _make_expert_weights(num_experts=2, embed=8, mlp=6, seed=73)
    w_gu_3d, w_gu_4d = jnp.concatenate([wi_0, wi_1], axis=-1), jnp.stack([wi_0, wi_1], axis=2)
    raw = jnp.array([[[-8.0, 8.0], [3.0, -2.0]], [[1.5, -1.5], [-6.0, 6.0]]], dtype=jnp.float32)
    scores = raw if scores_are_logits else jax.nn.softmax(raw, axis=-1)
    forced = jnp.array([[[1, 0], [0, -1]], [[-1, -1], [1, 0]]], dtype=jnp.int32)
    kw = {
        "forced_routed_experts": forced,
        "norm_topk_prob": norm_topk_prob,
        "routed_scaling_factor": 1.25,
        "scores_are_logits": scores_are_logits,
    }
    ref_w, ref_idx = m3_moe.apply_forced_routed_experts(
        scores, forced, norm_topk_prob=norm_topk_prob, routed_scaling_factor=1.25, scores_are_logits=scores_are_logits
    )
    ref_out, ref_g = _jit_val_grad(
        lambda x_i, s_i, w0, w1, w_o: m3_moe.DENSE(
            x_i,
            *m3_moe.apply_forced_routed_experts(
                s_i,
                forced,
                norm_topk_prob=norm_topk_prob,
                routed_scaling_factor=1.25,
                scores_are_logits=scores_are_logits,
            ),
            w0,
            w1,
            w_o,
        ),
        cot,
        x,
        scores,
        wi_0,
        wi_1,
        wo,
    )
    self.assertGreater(float(jnp.max(jnp.abs(ref_out - m3_moe.DENSE(x, scores, forced, wi_0, wi_1, wo)))), 1e-2)
    _, ref_gf3 = _jit_val_grad(
        lambda xi, si, gu, dn: m3_moe.DENSE.fused(
            xi,
            *m3_moe.apply_forced_routed_experts(
                si, forced, norm_topk_prob=norm_topk_prob, routed_scaling_factor=1.25, scores_are_logits=scores_are_logits
            ),
            gu,
            dn,
        ),
        cot,
        x,
        scores,
        w_gu_3d,
        wo,
        argnums=(0, 1, 2, 3),
    )
    _, ref_gf4 = _jit_val_grad(
        lambda xi, si, gu, dn: m3_moe.DENSE.fused(
            xi,
            *m3_moe.apply_forced_routed_experts(
                si, forced, norm_topk_prob=norm_topk_prob, routed_scaling_factor=1.25, scores_are_logits=scores_are_logits
            ),
            gu,
            dn,
        ),
        cot,
        x,
        scores,
        w_gu_4d,
        wo,
        argnums=(0, 1, 2, 3),
    )
    for ex in (m3_moe.DENSE, m3_moe.RAGGED_DOT):
      got_out, got_g = _jit_val_grad(
          lambda x_i, s_i, w0, w1, w_o, cur=ex: cur(x_i, s_i, None, w0, w1, w_o, **kw), cot, x, scores, wi_0, wi_1, wo
      )
      np.testing.assert_allclose(np.asarray(got_out), np.asarray(ref_out), rtol=1e-5, atol=1e-5)
      for gg, gr in zip(got_g, ref_g):
        np.testing.assert_allclose(np.asarray(gg), np.asarray(gr), rtol=1e-5, atol=1e-5)
      got_f, got_gf = _jit_val_grad(
          lambda xi, si, gu, dn, cur=ex: cur.fused(xi, si, None, gu, dn, **kw),
          cot,
          x,
          scores,
          w_gu_3d,
          wo,
          argnums=(0, 1, 2, 3),
      )
      np.testing.assert_allclose(np.asarray(got_f), np.asarray(ref_out), rtol=1e-5, atol=1e-5)
      for gg, gr in zip(got_gf, ref_gf3):
        np.testing.assert_allclose(np.asarray(gg), np.asarray(gr), rtol=1e-5, atol=1e-5)
    if not scores_are_logits:
      pre = m3_moe.DENSE(
          x,
          scores,
          ref_idx,
          wi_0,
          wi_1,
          wo,
          forced_routed_experts=forced,
          router_probs=scores,
          norm_topk_prob=norm_topk_prob,
          routed_scaling_factor=1.25,
      )
      np.testing.assert_allclose(np.asarray(pre), np.asarray(ref_out), rtol=1e-6, atol=1e-6)
      np.testing.assert_allclose(
          np.asarray(m3_moe.DENSE(x, ref_w, ref_idx, wi_0, wi_1, wo)), np.asarray(ref_out), rtol=1e-6, atol=1e-6
      )
    if jax.device_count() < 4:
      self.skipTest(f"Requires >= 4 CPU devices; got {jax.device_count()}.")
    sh_ex = m3_moe.MoEExecutor(kind="tokamax", batch=("data", "fsdp", "expert"), experts="expert", mlp="tensor")
    with jax.set_mesh(create_mesh(ici={"expert": 2, "tensor": 2}, devices=jax.devices()[:4])):
      got_s, got_sg = _jit_val_grad(
          lambda xi, si, w0, w1, w_o: sh_ex(xi, si, None, w0, w1, w_o, **kw), cot, x, scores, wi_0, wi_1, wo
      )
      got_sf, got_sfg = _jit_val_grad(
          lambda xi, si, gu, dn: sh_ex.fused(xi, si, None, gu, dn, **kw),
          cot,
          x,
          scores,
          w_gu_4d,
          wo,
          argnums=(0, 1, 2, 3),
      )
    np.testing.assert_allclose(np.asarray(got_s), np.asarray(ref_out), rtol=1e-5, atol=1e-5)
    for gg, gr in zip(got_sg, ref_g):
      np.testing.assert_allclose(np.asarray(gg), np.asarray(gr), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(np.asarray(got_sf), np.asarray(ref_out), rtol=1e-5, atol=1e-5)
    for gg, gr in zip(got_sfg, ref_gf4):
      np.testing.assert_allclose(np.asarray(gg), np.asarray(gr), rtol=1e-5, atol=1e-5)


class ReplayFusedEdgeCasesTest(parameterized.TestCase):
  """Covers `routed_experts_fused` parity, `EP=4` overflow, Explicit CP+EP overflow, and validation."""

  def test_fused_natural_top_k_exact_zero_diff_and_negative_control(self):
    k0, k1, k2 = jax.random.split(jax.random.key(431), 3)
    x = jax.random.normal(k0, (2, 3, 8), dtype=jnp.float32)
    logits = jax.random.normal(k1, (2, 3, 4), dtype=jnp.float32) + jnp.arange(4, dtype=jnp.float32) * 1e-2
    cot = jax.random.normal(k2, x.shape, dtype=jnp.float32)
    wi_0, wi_1, wo = _make_expert_weights(num_experts=4, embed=8, mlp=6, seed=432)
    w_gu, ex = jnp.concatenate([wi_0, wi_1], axis=-1), m3_moe.RAGGED_DOT
    _, nat_idx, _ = m3_moe.route_top_k(logits, 2, scoring="softmax", norm_topk_prob=True, routed_scaling_factor=1.5)

    def _nat(xi, li, gu, dn):
      w, idx, _ = m3_moe.route_top_k(li, 2, scoring="softmax", norm_topk_prob=True, routed_scaling_factor=1.5)
      return ex.fused(xi, w, idx, gu, dn)

    def _rep(xi, li, fi, gu, dn):
      probs = jax.nn.softmax(li, axis=-1)
      return ex.fused(xi, probs, None, gu, dn, forced_routed_experts=fi, norm_topk_prob=True, routed_scaling_factor=1.5)

    out_n, g_n = _jit_val_grad(_nat, cot, x, logits, w_gu, wo, argnums=(0, 1, 2, 3))
    out_r, g_r = _jit_val_grad(_rep, cot, x, logits, nat_idx, w_gu, wo, argnums=(0, 1, 3, 4))
    self.assertEqual(float(jnp.max(jnp.abs(out_r - out_n))), 0.0)
    for gr, gn in zip(g_r, g_n):
      self.assertEqual(float(jnp.max(jnp.abs(gr - gn))), 0.0)
    self.assertGreater(float(jnp.max(jnp.abs(jax.jit(_rep)(x, logits, (nat_idx + 1) % 4, w_gu, wo) - out_n))), 1e-2)

  def test_routed_experts_fused_backends_natural_and_checkpoint_name(self):
    x = jax.random.normal(jax.random.key(411), (2, 4, 8), dtype=jnp.float32)
    probs = jax.nn.softmax(jax.random.normal(jax.random.key(412), (2, 4, 4), dtype=jnp.float32), axis=-1)
    forced = jnp.array([[[3, 0], [1, -1], [-1, -1], [2, 1]], [[0, 2], [3, -1], [1, 0], [2, 3]]], dtype=jnp.int32)
    wi_0, wi_1, wo = _make_expert_weights(num_experts=4, embed=8, mlp=6, seed=413)
    w_gu_4d, w_gu_3d = jnp.stack([wi_0, wi_1], axis=2), jnp.concatenate([wi_0, wi_1], axis=-1)
    cot = jax.random.normal(jax.random.key(414), x.shape, dtype=jnp.float32)
    ref_out, ref_g = _jit_val_grad(
        lambda xi, pi, gu, dn: m3_moe.routed_experts_fused(
            xi, pi, None, gu, dn, forced_routed_experts=forced, norm_topk_prob=True, executor=m3_moe.DENSE
        ),
        cot,
        x,
        probs,
        w_gu_4d,
        wo,
        argnums=(0, 1, 2, 3),
    )
    with jax.set_mesh(create_mesh(devices=jax.devices()[:1])):
      for kind, gu in (("ragged_dot", w_gu_3d), ("gmm_v2", w_gu_4d), ("tokamax", w_gu_4d)):
        ex = m3_moe.MoEExecutor(kind=kind)
        got_out, got_g = _jit_val_grad(
            lambda xi, pi, g, d, cur=ex: m3_moe.routed_experts_fused(
                xi, pi, None, g, d, forced_routed_experts=forced, norm_topk_prob=True, executor=cur
            ),
            cot,
            x,
            probs,
            gu,
            wo,
            argnums=(0, 1, 2, 3),
        )
        np.testing.assert_allclose(np.asarray(got_out), np.asarray(ref_out), rtol=1e-5, atol=1e-5)
        for idx, (gg, gr) in enumerate(zip(got_g, ref_g)):
          cmp_ref = jnp.concatenate([gr[:, :, 0], gr[:, :, 1]], axis=-1) if (idx == 2 and gu.ndim == 3) else gr
          np.testing.assert_allclose(np.asarray(gg), np.asarray(cmp_ref), rtol=1e-5, atol=1e-5)
        self.assertIn(
            "moe_routed_output",
            str(
                jax.make_jaxpr(
                    lambda xi, cur=ex, g=gu: m3_moe.routed_experts_fused(
                        xi, probs, None, g, wo, forced_routed_experts=forced, executor=cur
                    )
                )(x)
            ),
        )

    if jax.device_count() < 4:
      self.skipTest(f"Requires >= 4 CPU devices; got {jax.device_count()}.")
    x_ov, p_ov = jnp.concatenate([x, x], axis=0), jnp.concatenate([probs, probs], axis=0)
    cot_ov = jnp.concatenate([cot, cot], axis=0)
    # Deterministic skew onto expert 0 guarantees dropless overflow on EP=4 at dropless_buffer_factor=0.5.
    forced_ov = jnp.zeros((4, 4, 2), dtype=jnp.int32)
    stats_ov = m3_moe.compute_ep_overflow_stats(forced_ov, num_experts=4, ep_size=4, dropless_buffer_factor=0.5)
    self.assertTrue(bool(stats_ov["overflow_triggered"]))
    self.assertGreaterEqual(int(stats_ov["overflow_rounds"]), 1)
    ex_ov = m3_moe.MoEExecutor(
        kind="tokamax", batch=("data", "fsdp", "expert"), experts="expert", mlp="tensor", dropless_buffer_factor=0.5
    )
    ref_ov, ref_ov_g = _jit_val_grad(
        lambda xi, pi, gu, dn: m3_moe.routed_experts_fused(
            xi, pi, None, gu, dn, forced_routed_experts=forced_ov, norm_topk_prob=True, executor=m3_moe.DENSE
        ),
        cot_ov,
        x_ov,
        p_ov,
        w_gu_4d,
        wo,
        argnums=(0, 1, 2, 3),
    )
    with jax.set_mesh(create_mesh(ici={"fsdp": 1, "expert": 4, "tensor": 1}, devices=jax.devices()[:4])):
      ov_out, ov_g = _jit_val_grad(
          lambda xi, pi, gu, dn: ex_ov.fused(xi, pi, None, gu, dn, forced_routed_experts=forced_ov, norm_topk_prob=True),
          cot_ov,
          x_ov,
          p_ov,
          w_gu_4d,
          wo,
          argnums=(0, 1, 2, 3),
      )
    np.testing.assert_allclose(np.asarray(ov_out), np.asarray(ref_ov), rtol=1e-5, atol=1e-5)
    for gg, gr in zip(ov_g, ref_ov_g):
      np.testing.assert_allclose(np.asarray(gg), np.asarray(gr), rtol=1e-5, atol=1e-5)

  def test_explicit_cp2_ep2_active_dropless_overflow_asymmetric_minus_one_parity(self):
    if jax.device_count() < 4:
      self.skipTest("Requires >= 4 CPU devices.")
    from jax.sharding import AxisType  # pylint: disable=import-outside-toplevel

    exp_mesh = jax.sharding.Mesh(
        np.asarray(jax.devices()[:4]).reshape(2, 2),
        ("expert", "context"),
        axis_types=(AxisType.Explicit, AxisType.Explicit),
    )
    x = jax.random.normal(jax.random.key(421), (2, 4, 8), dtype=jnp.float32)
    probs = jax.nn.softmax(jax.random.normal(jax.random.key(422), (2, 4, 4), dtype=jnp.float32), axis=-1)
    wi_0, wi_1, wo = _make_expert_weights(num_experts=4, embed=8, mlp=6, seed=423)
    w_gu = jnp.stack([wi_0, wi_1], axis=2)
    forced_idx = jnp.concatenate(
        [jnp.full((1, 4, 2), -1, dtype=jnp.int32), jnp.zeros((1, 4, 2), dtype=jnp.int32)], axis=0
    )
    cot = jax.random.normal(jax.random.key(424), x.shape, dtype=jnp.float32)
    ref_y, ref_g = _jit_val_grad(
        lambda xi, pi, gu, dn: m3_moe.routed_experts_fused(
            xi, pi, None, gu, dn, forced_routed_experts=forced_idx, norm_topk_prob=True
        ),
        cot,
        x,
        probs,
        w_gu,
        wo,
        argnums=(0, 1, 2, 3),
    )
    ex = m3_moe.MoEExecutor(
        kind="tokamax", batch="expert", experts="expert", length="context", dropless_buffer_factor=0.5
    )
    with jax.set_mesh(exp_mesh):
      t_s = NamedSharding(exp_mesh, jax.sharding.PartitionSpec("expert", "context", None))
      g_s = NamedSharding(exp_mesh, jax.sharding.PartitionSpec("expert", None, None, None))
      d_s = NamedSharding(exp_mesh, jax.sharding.PartitionSpec("expert", None, None))
      f_e = jax.device_put(forced_idx, t_s)
      got_y, got_g = _jit_val_grad(
          lambda xi, pi, gu, dn: ex.fused(xi, pi, None, gu, dn, forced_routed_experts=f_e, norm_topk_prob=True),
          jax.device_put(cot, t_s),
          jax.device_put(x, t_s),
          jax.device_put(probs, t_s),
          jax.device_put(w_gu, g_s),
          jax.device_put(wo, d_s),
          argnums=(0, 1, 2, 3),
      )
    np.testing.assert_allclose(np.asarray(got_y), np.asarray(ref_y), rtol=1e-5, atol=1e-5)
    for gg, gr in zip(got_g, ref_g):
      np.testing.assert_allclose(np.asarray(gg), np.asarray(gr), rtol=1e-5, atol=1e-5)

  def test_routed_experts_fused_validation_fail_closed(self):
    x, probs = jnp.ones((2, 3, 8), dtype=jnp.float32), jnp.full((2, 3, 4), 0.25, dtype=jnp.float32)
    weights, indices = jnp.full((2, 3, 2), 0.5, dtype=jnp.float32), jnp.zeros((2, 3, 2), dtype=jnp.int32)
    wi_0, wi_1, wo = _make_expert_weights(num_experts=4, embed=8, mlp=6)
    w_gu = jnp.concatenate([wi_0, wi_1], axis=-1)
    with self.assertRaisesRegex(ValueError, "forced_routed_experts shape"):
      m3_moe.routed_experts_fused(
          x, weights, indices, w_gu, wo, forced_routed_experts=jnp.zeros((2, 4, 2), dtype=jnp.int32)
      )
    with self.assertRaisesRegex(ValueError, r"must be in \[-1, 4\)"):
      m3_moe.routed_experts_fused(x, weights, indices, w_gu, wo, forced_routed_experts=indices.at[1, 0, 1].set(4))
    with self.assertRaisesRegex(ValueError, "indices must be provided when forced_routed_experts is None"):
      m3_moe.routed_experts_fused(x, weights, None, w_gu, wo)
    with self.assertRaisesRegex(ValueError, "requires full-expert router_probs"):
      m3_moe.routed_experts_fused(x, probs, indices, w_gu, wo, forced_routed_experts=indices, scores_are_logits=True)
    with self.assertRaisesRegex(ValueError, "requires full-expert router_probs"):
      m3_moe.routed_experts_fused(x, weights, indices, w_gu, wo, forced_routed_experts=indices)


class SentinelPaddingAndZeroGradLeakageTest(parameterized.TestCase):
  """Verifies `-1` partial/full padding produces 0.0 output/grads and zero expert-0 leakage."""

  def test_partial_and_all_minus_one_padding_zero_output_and_expert0_leakage(self):
    if jax.device_count() < 4:
      self.skipTest(f"Requires >= 4 CPU devices; got {jax.device_count()}.")
    k0, k1, k2 = jax.random.split(jax.random.key(505), 3)
    x = jax.random.normal(k0, (4, 3, 16), dtype=jnp.float32)
    logits = jax.random.normal(k1, (4, 3, 4), dtype=jnp.float32)
    cot = jax.random.normal(k2, x.shape, dtype=jnp.float32)
    wi_0, wi_1, wo = _make_expert_weights(num_experts=4, embed=16, mlp=12, seed=41)
    w_gu = jnp.stack([wi_0, wi_1], axis=2)
    # Active slots use only experts {1, 2, 3} -> Expert 0 must see 0 tokens and 0.0 gradients.
    forced_idx = jnp.array(
        [
            [[-1, -1], [2, -1], [1, 3]],
            [[3, 1], [2, 3], [-1, 3]],
            [[-1, -1], [-1, -1], [-1, -1]],
            [[1, 2], [-1, -1], [3, -1]],
        ],
        dtype=jnp.int32,
    )
    stats = m3_moe.compute_ep_overflow_stats(forced_idx, num_experts=4, ep_size=2, dropless_buffer_factor=1.25)
    np.testing.assert_array_equal(np.asarray(stats["dst_counts"]), np.array([3, 8], dtype=np.int32))
    self.assertEqual(int(m3_moe.compute_ep_overflow_stats(jnp.maximum(forced_idx, 0), 4, 2)["dst_counts"][0]), 16)

    _, _, probs_routed = m3_moe.route_top_k(
        logits, 2, scoring="softmax", norm_topk_prob=True, routed_scaling_factor=1.5, forced_routed_experts=forced_idx
    )
    self.assertGreater(float(jnp.min(probs_routed)), 0.0)
    calls = {"gmm_group0": [], "ep2_sep_exp0": [], "ep2_fused_exp0": []}

    def fake_gmm_v2(
        *, lhs, rhs, group_sizes, rhs_scale, tile_info, preferred_element_type, maybe_quantize_lhs, transpose_rhs=False
    ):
      del rhs_scale, tile_info, maybe_quantize_lhs
      jax.debug.callback(lambda g0: calls["gmm_group0"].append(int(np.asarray(g0))), group_sizes[0])
      return jax.lax.ragged_dot(
          lhs, rhs.swapaxes(1, 2) if transpose_rhs else rhs, group_sizes, preferred_element_type=jnp.float32
      ).astype(preferred_element_type)

    def fake_tgmm_v2(
        *, lhs, rhs, group_sizes, num_actual_groups, rhs_scale, precision, preferred_element_type, tile_info
    ):
      del rhs_scale, precision, tile_info
      jax.debug.callback(lambda g0: calls["gmm_group0"].append(int(np.asarray(g0))), group_sizes[0])
      _, vjp_fn = jax.vjp(
          lambda rw: jax.lax.ragged_dot(lhs, rw, group_sizes, preferred_element_type=jnp.float32),
          jnp.zeros((num_actual_groups, lhs.shape[1], rhs.shape[1]), dtype=lhs.dtype),
      )
      return vjp_fn(rhs.astype(jnp.float32))[0].astype(preferred_element_type)

    exec_ep1 = m3_moe.MoEExecutor(kind="gmm_v2")
    with (
        mock.patch.object(m3_kernels, "is_tpu_mesh", return_value=True),
        mock.patch.object(gmm_v2, "gmm_v2", side_effect=fake_gmm_v2),
        mock.patch.object(tgmm_v2, "tgmm_v2", side_effect=fake_tgmm_v2),
        jax.set_mesh(create_mesh(devices=jax.devices()[:1])),
    ):
      out_ep1, grads_ep1 = _jit_val_grad(
          lambda x_i, l_i, w0, w1, w_o: exec_ep1(
              x_i,
              *m3_moe.route_top_k(
                  l_i,
                  2,
                  scoring="softmax",
                  norm_topk_prob=True,
                  routed_scaling_factor=1.5,
                  forced_routed_experts=forced_idx,
              )[:2],
              w0,
              w1,
              w_o,
          ),
          cot,
          x,
          logits,
          wi_0,
          wi_1,
          wo,
      )
    jax.block_until_ready((out_ep1, grads_ep1))
    jax.effects_barrier()
    self.assertNotEmpty(calls["gmm_group0"])
    self.assertEqual(max(calls["gmm_group0"]), 0)

    orig_grouped_matmul = m3_moe.grouped_matmul

    def _spy_ep2_grouped_matmul(bucket):
      def _wrapped(lhs, rhs, group_sizes, *args, **kwargs):
        jax.debug.callback(
            lambda ep_id, g0: calls[bucket].append(int(np.asarray(g0))) if int(np.asarray(ep_id)) == 0 else None,
            jax.lax.axis_index("expert"),
            group_sizes[0],
        )
        return orig_grouped_matmul(lhs, rhs, group_sizes, *args, **kwargs)

      return _wrapped

    exec_ep2 = m3_moe.MoEExecutor(
        kind="gmm_v2", batch=("data", "fsdp", "expert"), experts="expert", mlp="tensor", dropless_buffer_factor=0.5
    )
    with jax.set_mesh(create_mesh(ici={"fsdp": 1, "expert": 2, "tensor": 2}, devices=jax.devices()[:4])):
      out_d, g_d = _jit_val_grad(
          lambda x_i, l_i, w0, w1, w_o: m3_moe.DENSE(
              x_i,
              *m3_moe.route_top_k(
                  l_i,
                  2,
                  scoring="softmax",
                  norm_topk_prob=True,
                  routed_scaling_factor=1.5,
                  forced_routed_experts=forced_idx,
              )[:2],
              w0,
              w1,
              w_o,
          ),
          cot,
          x,
          logits,
          wi_0,
          wi_1,
          wo,
      )
      out_dp, g_dp = _jit_val_grad(
          lambda x_i, p_i, w0, w1, w_o: m3_moe.DENSE(
              x_i,
              p_i,
              None,
              w0,
              w1,
              w_o,
              forced_routed_experts=forced_idx,
              norm_topk_prob=True,
              routed_scaling_factor=1.5,
          ),
          cot,
          x,
          probs_routed,
          wi_0,
          wi_1,
          wo,
      )
      with mock.patch.object(m3_moe, "grouped_matmul", side_effect=_spy_ep2_grouped_matmul("ep2_sep_exp0")):
        out_e2, g_e2 = _jit_val_grad(
            lambda x_i, p_i, w0, w1, w_o: exec_ep2(
                x_i,
                p_i,
                None,
                w0,
                w1,
                w_o,
                forced_routed_experts=forced_idx,
                norm_topk_prob=True,
                routed_scaling_factor=1.5,
            ),
            cot,
            x,
            probs_routed,
            wi_0,
            wi_1,
            wo,
        )
      with mock.patch.object(m3_moe, "grouped_matmul", side_effect=_spy_ep2_grouped_matmul("ep2_fused_exp0")):
        out_e2f, g_e2f = _jit_val_grad(
            lambda x_i, p_i, gu, dn: exec_ep2.fused(
                x_i, p_i, None, gu, dn, forced_routed_experts=forced_idx, norm_topk_prob=True, routed_scaling_factor=1.5
            ),
            cot,
            x,
            probs_routed,
            w_gu,
            wo,
            argnums=(0, 1, 2, 3),
        )
    jax.block_until_ready((out_e2, g_e2, out_e2f, g_e2f))
    jax.effects_barrier()
    for bucket in ("ep2_sep_exp0", "ep2_fused_exp0"):
      self.assertNotEmpty(calls[bucket])
      self.assertEqual(max(calls[bucket]), 0)

    for out_c in (out_ep1, out_d, out_dp, out_e2, out_e2f):
      self.assertEqual((float(jnp.max(jnp.abs(out_c[0, 0]))), float(jnp.max(jnp.abs(out_c[2])))), (0.0, 0.0))
      self.assertEqual(float(jnp.max(jnp.abs(out_c[3, 1]))), 0.0)
      np.testing.assert_allclose(np.asarray(out_c), np.asarray(out_d), rtol=1e-5, atol=1e-5)
    self.assertGreater(float(jnp.max(jnp.abs(out_d[1]))), 0.0)

    g_e2f_5 = (g_e2f[0], g_e2f[1], g_e2f[2][:, :, 0, :], g_e2f[2][:, :, 1, :], g_e2f[3])
    for g_c in (grads_ep1, g_d, g_dp, g_e2, g_e2f_5):
      for row_sl in ((2,), (0, 0), (3, 1)):
        self.assertEqual((float(jnp.max(jnp.abs(g_c[0][row_sl]))), float(jnp.max(jnp.abs(g_c[1][row_sl])))), (0.0, 0.0))
      self.assertEqual((float(jnp.max(jnp.abs(g_c[2][0]))), float(jnp.max(jnp.abs(g_c[3][0])))), (0.0, 0.0))
      self.assertEqual(float(jnp.max(jnp.abs(g_c[4][0]))), 0.0)
      for active_exp in (1, 2, 3):
        self.assertGreater(float(jnp.max(jnp.abs(g_c[2][active_exp]))), 0.0)
        self.assertGreater(float(jnp.max(jnp.abs(g_c[3][active_exp]))), 0.0)
        self.assertGreater(float(jnp.max(jnp.abs(g_c[4][active_exp]))), 0.0)
    for g_c in (grads_ep1, g_d, g_dp, g_e2, g_e2f_5):
      self.assertGreater(float(jnp.max(jnp.abs(g_c[0][1]))), 0.0)
    for g_p in (g_dp, g_e2, g_e2f_5):
      self.assertEqual(float(jnp.max(jnp.abs(g_p[1][:, :, 0]))), 0.0)
      for active_exp in (1, 2, 3):
        self.assertGreater(float(jnp.max(jnp.abs(g_p[1][:, :, active_exp]))), 0.0)
    for g_cur, g_ref in zip(grads_ep1, g_d):
      np.testing.assert_allclose(np.asarray(g_cur), np.asarray(g_ref), rtol=1e-5, atol=1e-5)
    for i in (0, 2, 3, 4):
      np.testing.assert_allclose(np.asarray(g_dp[i]), np.asarray(g_d[i]), rtol=1e-5, atol=1e-5)
    for g_cur in (g_e2, g_e2f_5):
      for g_a, g_b in zip(g_cur, g_dp):
        np.testing.assert_allclose(np.asarray(g_a), np.asarray(g_b), rtol=1e-5, atol=1e-5)
    for g_a, g_b in zip(g_e2f_5, g_e2):
      np.testing.assert_allclose(np.asarray(g_a), np.asarray(g_b), rtol=1e-5, atol=1e-5)


class ContextParallelAndTokenFlattenedReplayTest(parameterized.TestCase):
  """Verifies `context > 1` default-off HLO parity, `(N, 1, D)` inputs, and 3D sequence sharding."""

  def test_context_parallel_default_off_hlo_and_token_flattened_inputs(self):
    if jax.device_count() < 4:
      self.skipTest("Requires at least 4 CPU devices.")
    mesh_cp2 = create_mesh(ici={"context": 2, "expert": 2}, devices=jax.devices()[:4])
    ex_cfg = m3_moe.moe_from_config(
        SimpleNamespace(
            sparse_matmul=True,
            megablox=False,
            use_tokamax_gmm=True,
            use_gmm_v2=True,
            num_experts=4,
            ici_context_parallelism=2,
            ici_expert_parallelism=2,
        )
    )
    self.assertEqual(ex_cfg.length, "context")
    ex_no_len = dataclasses.replace(ex_cfg, length=None)
    x_3d = jax.random.normal(jax.random.key(81), (2, 4, 16), dtype=jnp.float32)
    w_3d, idx_3d, probs_3d = m3_moe.route_top_k(
        jax.random.normal(jax.random.key(82), (2, 4, 4), dtype=jnp.float32), 2, scoring="softmax", norm_topk_prob=True
    )
    wi_0, wi_1, wo = _make_expert_weights(num_experts=4, embed=16, mlp=12, seed=83)
    w_gu = jnp.stack([wi_0, wi_1], axis=2)
    with jax.set_mesh(mesh_cp2):
      tok_s = NamedSharding(mesh_cp2, jax.sharding.PartitionSpec("expert", "context", None))
      gu_s = NamedSharding(mesh_cp2, jax.sharding.PartitionSpec("expert", None, None, None))
      dn_s = NamedSharding(mesh_cp2, jax.sharding.PartitionSpec("expert", None, None))
      x_s, w_s, idx_s = jax.device_put(x_3d, tok_s), jax.device_put(w_3d, tok_s), jax.device_put(idx_3d, tok_s)
      gu_s_a, dn_s_a = jax.device_put(w_gu, gu_s), jax.device_put(wo, dn_s)
      h_cur = jax.jit(ex_cfg.fused).lower(x_s, w_s, idx_s, gu_s_a, dn_s_a).compile().as_text()
      h_none = (
          jax.jit(functools.partial(ex_cfg.fused, forced_routed_experts=None))
          .lower(x_s, w_s, idx_s, gu_s_a, dn_s_a)
          .compile()
          .as_text()
      )
      self.assertEqual(_normalize_hlo(h_cur), _normalize_hlo(h_none))
      h_nolen = jax.jit(ex_no_len.fused).lower(x_s, w_s, idx_s, gu_s_a, dn_s_a).compile().as_text()
      self.assertEmpty(
          [
              ln
              for ln in h_cur.splitlines()
              if "=" in ln and re.search(r"\ball-gather(?:-start)?\(", ln.split("=", 1)[1]) and "f32[1,4,16]" in ln
          ]
      )
      self.assertNotEmpty(
          [
              ln
              for ln in h_nolen.splitlines()
              if "=" in ln and re.search(r"\ball-gather(?:-start)?\(", ln.split("=", 1)[1]) and "f32[1,4,16]" in ln
          ]
      )

      g_def_c = (
          jax.jit(jax.grad(lambda xi, wi, gu, dn: jnp.sum(ex_cfg.fused(xi, wi, idx_s, gu, dn)), argnums=(0, 1, 2, 3)))
          .lower(x_s, w_s, gu_s_a, dn_s_a)
          .compile()
      )
      g_none_c = (
          jax.jit(
              jax.grad(
                  lambda xi, wi, gu, dn: jnp.sum(ex_cfg.fused(xi, wi, idx_s, gu, dn, forced_routed_experts=None)),
                  argnums=(0, 1, 2, 3),
              )
          )
          .lower(x_s, w_s, gu_s_a, dn_s_a)
          .compile()
      )
      self.assertEqual(_normalize_hlo(g_def_c.as_text()), _normalize_hlo(g_none_c.as_text()))
      for gd, gn in zip(g_def_c(x_s, w_s, gu_s_a, dn_s_a), g_none_c(x_s, w_s, gu_s_a, dn_s_a)):
        self.assertEqual(float(jnp.max(jnp.abs(gd - gn))), 0.0)

      x_f, w_f, idx_f, p_f = (
          x_3d.reshape(8, 1, 16),
          w_3d.reshape(8, 1, 2),
          idx_3d.reshape(8, 1, 2),
          probs_3d.reshape(8, 1, 4),
      )
      forced_f = jnp.array(
          [[[3, 0]], [[2, 1]], [[1, -1]], [[-1, -1]], [[0, 2]], [[3, 1]], [[2, -1]], [[1, 0]]], dtype=jnp.int32
      )
      cot_3d = jax.random.normal(jax.random.key(84), x_3d.shape, dtype=jnp.float32)
      np.testing.assert_allclose(
          np.asarray(jax.jit(ex_cfg.fused)(x_f, w_f, idx_f, w_gu, wo)),
          np.asarray(m3_moe.DENSE(x_f, w_f, idx_f, wi_0, wi_1, wo)),
          rtol=1e-5,
          atol=1e-5,
      )
      ref_3d, ref_3dg = _jit_val_grad(
          lambda xi, pi, gu, dn: m3_moe.DENSE.fused(
              xi, *m3_moe.apply_forced_routed_experts(pi, forced_f.reshape(2, 4, 2), norm_topk_prob=True), gu, dn
          ),
          cot_3d,
          x_3d,
          probs_3d,
          w_gu,
          wo,
          argnums=(0, 1, 2, 3),
      )
      got_f = jax.jit(
          lambda xi, pi, fi, gu, dn: ex_cfg.fused(xi, pi, None, gu, dn, forced_routed_experts=fi, norm_topk_prob=True)
      )(x_f, p_f, forced_f, w_gu, wo)
      np.testing.assert_allclose(np.asarray(got_f), np.asarray(ref_3d.reshape(8, 1, 16)), rtol=1e-5, atol=1e-5)

      p_s, f_s, cot_s = (
          jax.device_put(probs_3d, tok_s),
          jax.device_put(forced_f.reshape(2, 4, 2), tok_s),
          jax.device_put(cot_3d, tok_s),
      )

      def _cp_loss(xi, pi, fi, gu, dn, cur=ex_cfg):
        y = cur.fused(xi, pi, None, gu, dn, forced_routed_experts=fi, norm_topk_prob=True)
        return jnp.sum(y * cot_s), y

      cp_vg = (
          jax.jit(jax.value_and_grad(_cp_loss, argnums=(0, 1, 3, 4), has_aux=True))
          .lower(x_s, p_s, f_s, gu_s_a, dn_s_a)
          .compile()
      )
      nolen_hlo = (
          jax.jit(
              jax.value_and_grad(
                  lambda xi, pi, fi, gu, dn: _cp_loss(xi, pi, fi, gu, dn, cur=ex_no_len),
                  argnums=(0, 1, 3, 4),
                  has_aux=True,
              )
          )
          .lower(x_s, p_s, f_s, gu_s_a, dn_s_a)
          .compile()
          .as_text()
      )
      self.assertEmpty(
          [
              ln
              for ln in cp_vg.as_text().splitlines()
              if "=" in ln
              and re.search(r"\ball-gather(?:-start)?\(", ln.split("=", 1)[1])
              and re.search(r"s32\[[12],4,2\]", ln)
          ]
      )
      self.assertNotEmpty(
          [
              ln
              for ln in nolen_hlo.splitlines()
              if "=" in ln
              and re.search(r"\ball-gather(?:-start)?\(", ln.split("=", 1)[1])
              and re.search(r"s32\[[12],4,2\]", ln)
          ]
      )
      (_, got_cp_3d), got_cp_g = cp_vg(x_s, p_s, f_s, gu_s_a, dn_s_a)
      np.testing.assert_allclose(np.asarray(got_cp_3d), np.asarray(ref_3d), rtol=1e-5, atol=1e-5)
      for gg, gr in zip(got_cp_g, ref_3dg):
        np.testing.assert_allclose(np.asarray(gg), np.asarray(gr), rtol=1e-5, atol=1e-5)


if __name__ == "__main__":
  absltest.main()
