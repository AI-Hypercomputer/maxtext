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

"""Unit tests for `maxtext.utils.v_schedule` and `maxtext.utils.vjp_residuals`."""

import math
import types
import unittest

import jax
from jax import ad_checkpoint
import jax.numpy as jnp
import numpy as np

from maxtext.configs.types import PipelineSchedule
from maxtext.utils import v_schedule
from maxtext.utils import vjp_residuals


class VStorageIndexingTest(unittest.TestCase):
  """Tests parity-swizzled V storage <-> sequential and circular index bijections."""

  def test_s4_example_matches_spec(self):
    expected = np.array([[0, 6, 2, 4], [7, 1, 5, 3]], dtype=np.int32)
    np.testing.assert_array_equal(v_schedule.v_storage_layer_index(4), expected)

  def test_storage_and_circular_bijections_across_stage_counts(self):
    rng = np.random.default_rng(0)
    for num_stages in (2, 3, 4, 5, 8, 16):
      with self.subTest(num_stages=num_stages):
        seq = rng.normal(size=(2 * num_stages, 3, 5))
        to_v = v_schedule.v_storage_layer_index(num_stages)
        to_seq = v_schedule.v_layer_storage_index(num_stages)
        self.assertEqual(to_v.shape, (2, num_stages))
        self.assertEqual(set(to_v.ravel().tolist()), set(range(2 * num_stages)))

        v_weights = seq[to_v]
        self.assertEqual(v_weights.shape, (2, num_stages, 3, 5))
        # Verify stage s holds layers s and 2*S - 1 - s at slots k = (c + s) % 2
        for s in range(num_stages):
          k0 = s % 2
          k1 = (1 + s) % 2
          np.testing.assert_array_equal(v_weights[k0, s], seq[s])
          np.testing.assert_array_equal(v_weights[k1, s], seq[2 * num_stages - 1 - s])

        seq_roundtrip = v_weights[to_seq]
        np.testing.assert_array_equal(seq_roundtrip, seq)
        np.testing.assert_array_equal(seq_roundtrip[to_v], v_weights)

        # Circular R=2 storage [2, S, ...] where circ[r, s] == seq[r * S + s]
        circ = seq.reshape(2, num_stages, 3, 5)
        circ_to_v = v_schedule.circular_to_v_storage_index(num_stages)
        v_to_circ = v_schedule.v_to_circular_storage_index(num_stages)
        np.testing.assert_array_equal(circ[circ_to_v], v_weights)
        np.testing.assert_array_equal(v_weights[v_to_circ], circ)

  def test_uses_v_schedule_variants(self):
    self.assertFalse(v_schedule.uses_v_schedule(None))
    self.assertFalse(v_schedule.uses_v_schedule(types.SimpleNamespace(pipeline_schedule="gpipe")))
    self.assertTrue(v_schedule.uses_v_schedule(types.SimpleNamespace(pipeline_schedule="1f1b_v")))
    self.assertTrue(v_schedule.uses_v_schedule(types.SimpleNamespace(pipeline_schedule=PipelineSchedule.ZB_V)))
    self.assertTrue(v_schedule.uses_v_schedule({"pipeline_schedule": "dualpipe_v", "ici_pipeline_parallelism": 4}))
    self.assertFalse(v_schedule.uses_v_schedule({"pipeline_schedule": "dualpipe_v", "using_pipeline_parallelism": False}))
    self.assertFalse(v_schedule.uses_v_schedule({"pipeline_schedule": "zb_v", "ici_pipeline_parallelism": 1}))

  def test_rejects_invalid_stage_or_microbatch_counts(self):
    with self.assertRaises(ValueError):
      v_schedule.v_storage_layer_index(1)
    with self.assertRaises(ValueError):
      v_schedule.build_v_schedule(1, 2, "zb_v")
    with self.assertRaises(ValueError):
      v_schedule.build_v_schedule(4, 2, "zb_v")
    with self.assertRaises(ValueError):
      v_schedule.build_v_schedule(4, 8, "gpipe")


class VScheduleCompilerTest(unittest.TestCase):
  """Tests all invariants, phase structures, modeled costs, and numerical execution of `VSchedule`."""

  def test_all_invariants_across_stage_and_microbatch_grid(self):
    for num_stages in (2, 3, 4, 5, 8):
      for mult in (1, 2, 4):
        num_mb = mult * num_stages
        for sched_name in v_schedule.V_SCHEDULES:
          with self.subTest(S=num_stages, M=num_mb, schedule=sched_name):
            sched = v_schedule.build_v_schedule(num_stages, num_mb, sched_name)
            sched.check_invariants()
            self.assertEqual(sched.num_ticks, 2 * num_mb + 4 * num_stages - 2)
            self.assertEqual(sched.num_macros, num_mb + 2 * num_stages - 1)
            self.assertEqual(sched.ring_slots, 2 * num_stages + 2)
            self.assertEqual(sched.fifo_slots, math.ceil(num_stages / 2) + 1)

            # Caching, immutability, and hashability (needed for jax.custom_vjp / jax.jit static args)
            sched_again = v_schedule.build_v_schedule(num_stages, num_mb, sched_name)
            self.assertIs(sched, sched_again)
            self.assertEqual(hash(sched), hash(sched_again))
            self.assertEqual({sched: "ok"}[sched_again], "ok")
            with self.assertRaises(ValueError):
              sched.f_mb[0, 0] = 99

  def test_phase_decomposition_matches_spec_tables(self):
    # Consolidated S=4, M=16 phase layout (<= 4 phases, zero length-1 splinter phases)
    s4_1f1b = v_schedule.build_v_schedule(4, 16, "1f1b_v")
    self.assertEqual(
        [(p.start_macro, p.end_macro - 1, p.tick_a.short_label, p.tick_b.short_label) for p in s4_1f1b.phases],
        [
            (0, 3, "F", "F"),
            (4, 18, "FBW", "FBW+tail"),
            (19, 22, "BW", "BW"),
        ],
    )

    s4_zbv = v_schedule.build_v_schedule(4, 16, "zb_v")
    self.assertEqual(
        [(p.start_macro, p.end_macro - 1, p.tick_a.short_label, p.tick_b.short_label) for p in s4_zbv.phases],
        [
            (0, 3, "F", "F"),
            (4, 18, "FBW", "FBW+tail"),
            (19, 22, "BW", "BW"),
        ],
    )

    s4_dpv = v_schedule.build_v_schedule(4, 16, "dualpipe_v")
    self.assertEqual(
        [(p.start_macro, p.end_macro - 1, p.tick_a.short_label, p.tick_b.short_label) for p in s4_dpv.phases],
        [
            (0, 3, "F", "F"),
            (4, 6, "FBW", "FBW+tail"),
            (7, 18, "F(BW)", "F(BW)+tail"),
            (19, 22, "BW", "BW"),
        ],
    )

    # S=8, M=32 phase counts (3 for 1f1b_v/zb_v, 4 for dualpipe_v) and fused core range [15, 38]
    s8_1f1b = v_schedule.build_v_schedule(8, 32, "1f1b_v")
    s8_zbv = v_schedule.build_v_schedule(8, 32, "zb_v")
    s8_dpv = v_schedule.build_v_schedule(8, 32, "dualpipe_v")
    self.assertEqual(len(s8_1f1b.phases), 3)
    self.assertEqual(len(s8_zbv.phases), 3)
    self.assertEqual(len(s8_dpv.phases), 4)
    self.assertEqual(
        (s8_dpv.phases[2].start_macro, s8_dpv.phases[2].end_macro - 1, s8_dpv.phases[2].tick_a.short_label),
        (15, 38, "F(BW)"),
    )

  def test_modeled_cost_table_matches_closed_forms(self):
    # Exact numbers from Master Plan Sec. 4.4 Table
    expected_rows = (
        (4, 8, 66.0, 57.0, 66.0, 66.0, 60.0),
        (4, 16, 114.0, 105.0, 114.0, 114.0, 108.0),
        (4, 32, 210.0, 201.0, 210.0, 210.0, 204.0),
        (8, 16, 138.0, 117.0, 138.0, 138.0, 124.0),
        (8, 32, 234.0, 213.0, 234.0, 234.0, 220.0),
        (8, 64, 426.0, 405.0, 426.0, 426.0, 412.0),
    )
    for s_count, m_count, gpipe_d1, circ_d1, circ_d2, v_1f1b, v_zb in expected_rows:
      with self.subTest(S=s_count, M=m_count):
        self.assertEqual(v_schedule.modeled_cost(s_count, m_count, "gpipe", forwarding_delay=1), gpipe_d1)
        self.assertEqual(v_schedule.modeled_cost(s_count, m_count, "circular", forwarding_delay=1), circ_d1)
        self.assertEqual(v_schedule.modeled_cost(s_count, m_count, "circular", forwarding_delay=2), circ_d2)
        self.assertEqual(v_schedule.build_v_schedule(s_count, m_count, "1f1b_v").modeled_cost(), v_1f1b)
        self.assertEqual(v_schedule.build_v_schedule(s_count, m_count, "zb_v").modeled_cost(), v_zb)
        self.assertEqual(v_schedule.build_v_schedule(s_count, m_count, "dualpipe_v").modeled_cost(), v_zb)

    # Full-remat 1:2:1 at S=4, M=16: ideal=128, circ-d1=140, ZB-V=146, 1F1B-V=152
    self.assertEqual(v_schedule.modeled_cost(4, 16, "ideal", tF=1.0, tB=2.0, tW=1.0), 128.0)
    self.assertEqual(v_schedule.modeled_cost(4, 16, "circular", tF=1.0, tB=2.0, tW=1.0, forwarding_delay=1), 140.0)
    self.assertEqual(v_schedule.build_v_schedule(4, 16, "zb_v").modeled_cost(tF=1.0, tB=2.0, tW=1.0), 146.0)
    self.assertEqual(v_schedule.build_v_schedule(4, 16, "1f1b_v").modeled_cost(tF=1.0, tB=2.0, tW=1.0), 152.0)

  def test_numerical_interpreter_grad_parity_against_sequential_reference(self):
    """Executes all 3 V-schedules numerically on a 2S-layer nonlinear network and checks exact gradients."""
    rng = np.random.default_rng(42)
    dim = 4
    mb_tokens = 3

    def act(z):
      return np.tanh(z)

    def dact(z):
      t = np.tanh(z)
      return 1.0 - t * t

    for s_count in (2, 3, 4, 5, 8):
      for m_count in (s_count, 2 * s_count, 4 * s_count):
        seq_w = rng.normal(scale=0.3, size=(2 * s_count, dim, dim))
        w_head = rng.normal(scale=0.3, size=(dim, dim))
        xs = rng.normal(size=(m_count, mb_tokens, dim))
        targets = rng.normal(size=(m_count, mb_tokens, dim))

        # Reference sequential 2S-layer forward + backprop
        ref_loss = 0.0
        ref_dw_seq = np.zeros_like(seq_w)
        ref_dw_head = np.zeros_like(w_head)
        ref_dx = np.zeros_like(xs)
        for m in range(m_count):
          hs = [xs[m]]
          zs = []
          h = xs[m]
          for l_idx in range(2 * s_count):
            z = h @ seq_w[l_idx]
            zs.append(z)
            h = h + act(z)
            hs.append(h)
          diff = (h @ w_head) - targets[m]
          ref_loss += 0.5 * float(np.sum(diff * diff)) / m_count
          d_out = diff / m_count
          ref_dw_head += hs[-1].T @ d_out
          dh = d_out @ w_head.T
          for l_idx in range(2 * s_count - 1, -1, -1):
            dz = dh * dact(zs[l_idx])
            ref_dw_seq[l_idx] += hs[l_idx].T @ dz
            dh = dh + dz @ seq_w[l_idx].T
          ref_dx[m] = dh

        v_weights = seq_w[v_schedule.v_storage_layer_index(s_count)]
        # pylint: disable=too-many-nested-blocks
        ref_dw_v = ref_dw_seq[v_schedule.v_storage_layer_index(s_count)]

        for sched_name in v_schedule.V_SCHEDULES:
          with self.subTest(S=s_count, M=m_count, schedule=sched_name):
            sched = v_schedule.build_v_schedule(s_count, m_count, sched_name)
            ring = np.zeros((s_count, sched.ring_slots, mb_tokens, dim))
            fifo_x = np.zeros((s_count, sched.fifo_slots, mb_tokens, dim))
            fifo_dz = np.zeros((s_count, sched.fifo_slots, mb_tokens, dim))
            recv_f = np.zeros((s_count, mb_tokens, dim))
            recv_b = np.zeros((s_count, mb_tokens, dim))
            dy_tail = np.zeros((mb_tokens, dim))

            dw_acc = np.zeros_like(v_weights)
            dw_head_acc = np.zeros_like(w_head)
            dx_out = np.zeros_like(xs)
            total_loss = 0.0

            def apply_ppermute(arr, perm):
              out = np.zeros_like(arr)
              for src, dst in perm:
                out[dst] = arr[src]
              return out

            for phase in sched.phases:
              for offset in range(phase.length):
                j = phase.start_macro + offset
                in_mb = xs[sched.input_mb[j]] if sched.input_valid[j] else np.zeros((mb_tokens, dim))
                tail_in = None
                for p, tick in enumerate(phase.composition):
                  t = 2 * j + p
                  k_f = p
                  k_b = 1 - p
                  perm = sched.perms[p]

                  # Read ring BEFORE F writes ring (independent F and B!)
                  b_x = np.stack([ring[s, sched.b_ring[t, s]] for s in range(s_count)], axis=0)

                  send_f = recv_f
                  if tick.has_f:
                    x_stage = recv_f.copy()
                    if sched.f_chunk[t, 0] == 0:
                      x_stage[0] = in_mb
                    y_stage = np.zeros_like(x_stage)
                    for s in range(s_count):
                      z = x_stage[s] @ v_weights[k_f, s]
                      y_stage[s] = x_stage[s] + act(z)
                      ring[s, sched.f_ring[t, s]] = x_stage[s]
                    if p == 1 and tick.has_tail:
                      tail_in = y_stage[0].copy()
                    send_f = apply_ppermute(y_stage, perm)

                  send_b = recv_b
                  if tick.has_b:
                    dy_stage = recv_b.copy()
                    if sched.b_chunk[t, 0] == 1:
                      dy_stage[0] = dy_tail
                    dx_stage = np.zeros_like(dy_stage)
                    for s in range(s_count):
                      dy_s = dy_stage[s] * float(sched.b_valid[t, s])
                      z = b_x[s] @ v_weights[k_b, s]
                      dz = dy_s * dact(z)
                      dx_stage[s] = dy_s + dz @ v_weights[k_b, s].T
                      if tick.is_coupled or tick.is_fused:
                        dw_acc[k_b, s] += b_x[s].T @ dz
                      elif tick.is_split:
                        w_slot = sched.fifo_w[t, s]
                        fifo_x[s, w_slot] = b_x[s]
                        fifo_dz[s, w_slot] = dz
                    if p == 1 and sched.dinput_valid[j]:
                      dx_out[sched.dinput_mb[j]] = dx_stage[0]
                    send_b = apply_ppermute(dx_stage, perm)

                  if tick.w_pop:
                    for s in range(s_count):
                      if sched.w_valid[t, s]:
                        r_slot = sched.fifo_r[t, s]
                        k_w = sched.w_k[t, s]
                        dw_acc[k_w, s] += fifo_x[s, r_slot].T @ fifo_dz[s, r_slot]

                  recv_f, recv_b = send_f, send_b

                if phase.tick_b.has_tail and sched.tail_valid[j]:
                  m_tail = sched.tail_mb[j]
                  diff = (tail_in @ w_head) - targets[m_tail]
                  total_loss += 0.5 * float(np.sum(diff * diff)) / m_count
                  d_out = diff / m_count
                  dw_head_acc += tail_in.T @ d_out
                  dy_tail = d_out @ w_head.T
                elif phase.tick_b.has_tail:
                  dy_tail = np.zeros((mb_tokens, dim))

              # 1-shot post-Phase-0 tail for microbatch 0 (`(0, 0) in pi_1` => `recv_f[0] == y1[0]`).
              if (
                  phase.start_macro <= (s_count - 1) < phase.end_macro
                  and not phase.tick_b.has_tail
                  and sched.tail_valid[s_count - 1]
              ):
                m_tail = sched.tail_mb[s_count - 1]
                diff = (recv_f[0] @ w_head) - targets[m_tail]
                total_loss += 0.5 * float(np.sum(diff * diff)) / m_count
                d_out = diff / m_count
                dw_head_acc += recv_f[0].T @ d_out
                dy_tail = d_out @ w_head.T

            np.testing.assert_allclose(total_loss, ref_loss, rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(dw_head_acc, ref_dw_head, rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(dw_acc, ref_dw_v, rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(dx_out, ref_dx, rtol=1e-12, atol=1e-12)

  def test_vschedule_is_valid_jax_static_arg(self):
    sched = v_schedule.build_v_schedule(4, 8, "zb_v")

    @jax.jit(static_argnums=(0,))
    def f(s, x):
      return x * len(s.phases)

    out = f(sched, jnp.ones((2,), dtype=jnp.float32))
    np.testing.assert_allclose(out, np.full((2,), len(sched.phases), dtype=np.float32))


class VjpResidualsTest(unittest.TestCase):
  """Tests `vjp_residuals` stripping of weight/state/input passthroughs under checkpoint policies."""

  def test_full_remat_saves_zero_residuals_and_rebuilds_exact_grads(self):
    def layer_fn(y, w, state, consts):
      h = jnp.tanh(y @ w["w1"] + state["bias"])
      return (h @ w["w2"]) * consts["scale"]

    remat_fn = jax.checkpoint(layer_fn, policy=jax.checkpoint_policies.nothing_saveable, prevent_cse=False)
    key = jax.random.PRNGKey(0)
    k1, k2, k3 = jax.random.split(key, 3)
    y = jax.random.normal(k1, (4, 8))
    w = {"w1": jax.random.normal(k2, (8, 16)), "w2": jax.random.normal(k3, (16, 8))}
    state = {"bias": jnp.ones((16,)) * 0.1}
    consts = {"scale": jnp.array(0.5)}
    dy = jnp.ones_like(y)

    layout = vjp_residuals.vjp_residual_layout(remat_fn, y, w, state, consts)
    self.assertEqual(len(layout.saved_avals), 0)

    out, vjp_fn = jax.vjp(lambda y_, w_: remat_fn(y_, w_, state, consts), y, w)
    saved = vjp_residuals.split_residuals(vjp_fn, layout)
    self.assertEqual(saved, ())

    rebuilt_vjp = vjp_residuals.rebuild_vjp(layout, saved, y, w, state, consts)
    ref_dy, ref_dw = vjp_fn(dy)
    got_dy, got_dw = rebuilt_vjp(dy)
    np.testing.assert_allclose(out, layer_fn(y, w, state, consts), rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(got_dy, ref_dy, rtol=1e-6, atol=1e-6)
    for k in w:
      np.testing.assert_allclose(got_dw[k], ref_dw[k], rtol=1e-6, atol=1e-6)

  def test_custom_remat_saves_only_named_activations_not_weights(self):
    def layer_fn(y, w, state, consts):
      del state, consts
      y_tagged = ad_checkpoint.checkpoint_name(y, "decoder_layer_input")
      hidden = ad_checkpoint.checkpoint_name(jnp.tanh(y_tagged @ w["w1"]), "saved_hidden")
      return hidden @ w["w2"]

    policy = jax.checkpoint_policies.save_only_these_names("decoder_layer_input", "saved_hidden")
    remat_fn = jax.checkpoint(layer_fn, policy=policy, prevent_cse=False)
    y = jnp.ones((3, 6))
    w = {"w1": jnp.ones((6, 10)) * 0.2, "w2": jnp.ones((10, 6)) * 0.3}
    dy = jnp.arange(18, dtype=jnp.float32).reshape(3, 6) * 0.1

    layout = vjp_residuals.vjp_residual_layout(remat_fn, y, w)
    # `decoder_layer_input` is a passthrough of `y` (not saved again), and weights are not saved;
    # only `saved_hidden` (shape (3, 10)) is carried.
    self.assertEqual([tuple(a.shape) for a in layout.saved_avals], [(3, 10)])

    _, vjp_fn = jax.vjp(lambda y_, w_: remat_fn(y_, w_, (), ()), y, w)
    saved = vjp_residuals.split_residuals(vjp_fn, layout)
    self.assertEqual(len(saved), 1)
    self.assertEqual(saved[0].shape, (3, 10))

    rebuilt_vjp = vjp_residuals.rebuild_vjp(layout, saved, y, w)
    ref_dy, ref_dw = vjp_fn(dy)
    got_dy, got_dw = rebuilt_vjp(dy)
    np.testing.assert_allclose(got_dy, ref_dy, rtol=1e-6, atol=1e-6)
    for k in w:
      np.testing.assert_allclose(got_dw[k], ref_dw[k], rtol=1e-6, atol=1e-6)


if __name__ == "__main__":
  unittest.main()
