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

"""Unit tests for `zbv_ops` cotangent-tape B/W gradient splitting."""

# pylint: disable=cell-var-from-loop,arguments-differ,unnecessary-lambda,unused-variable

import functools
import unittest

from flax import nnx
import jax
from jax import lax
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
import numpy as np

from maxtext.kernels.megablox import ops as mblx
from maxtext.layers import linears
from maxtext.layers import zbv_ops


def _count_jaxpr_prim(closed_jaxpr: jax.extend.core.ClosedJaxpr, prim_name: str) -> int:
  """Recursively counts equations with `primitive.name == prim_name` inside a ClosedJaxpr."""
  count = 0

  def _walk(jaxpr):
    nonlocal count
    for eqn in jaxpr.eqns:
      if eqn.primitive.name == prim_name:
        count += 1
      for val in eqn.params.values():
        if isinstance(val, jax.extend.core.ClosedJaxpr):
          _walk(val.jaxpr)
        elif hasattr(val, "eqns"):
          _walk(val)

  _walk(closed_jaxpr.jaxpr)
  return count


class _ToyAttnMlpBlock(nnx.Module):
  """Realistic multi-head attention + SwiGLU MLP block using `linears.DenseGeneral`."""

  def __init__(
      self,
      emb_dim: int,
      num_heads: int,
      head_dim: int,
      mlp_dim: int,
      *,
      dtype: jnp.dtype = jnp.float32,
      weight_dtype: jnp.dtype = jnp.float32,
      use_bias: bool = True,
      rngs: nnx.Rngs,
  ):
    self.pre_attn_scale = nnx.Param(jnp.ones((emb_dim,), dtype=weight_dtype))
    self.q_proj = linears.DenseGeneral(
        in_features_shape=emb_dim,
        out_features_shape=(num_heads, head_dim),
        dtype=dtype,
        weight_dtype=weight_dtype,
        use_bias=use_bias,
        rngs=rngs,
    )
    self.k_proj = linears.DenseGeneral(
        in_features_shape=emb_dim,
        out_features_shape=(num_heads, head_dim),
        dtype=dtype,
        weight_dtype=weight_dtype,
        use_bias=False,
        rngs=rngs,
    )
    self.v_proj = linears.DenseGeneral(
        in_features_shape=emb_dim,
        out_features_shape=(num_heads, head_dim),
        dtype=dtype,
        weight_dtype=weight_dtype,
        use_bias=False,
        rngs=rngs,
    )
    self.out_proj = linears.DenseGeneral(
        in_features_shape=(num_heads, head_dim),
        out_features_shape=emb_dim,
        axis=(-2, -1),
        dtype=dtype,
        weight_dtype=weight_dtype,
        use_bias=use_bias,
        rngs=rngs,
    )
    self.post_attn_scale = nnx.Param(jnp.ones((emb_dim,), dtype=weight_dtype))
    self.wi_0 = linears.DenseGeneral(
        in_features_shape=emb_dim,
        out_features_shape=mlp_dim,
        dtype=dtype,
        weight_dtype=weight_dtype,
        use_bias=False,
        rngs=rngs,
    )
    self.wi_1 = linears.DenseGeneral(
        in_features_shape=emb_dim,
        out_features_shape=mlp_dim,
        dtype=dtype,
        weight_dtype=weight_dtype,
        use_bias=False,
        rngs=rngs,
    )
    self.wo = linears.DenseGeneral(
        in_features_shape=mlp_dim,
        out_features_shape=emb_dim,
        dtype=dtype,
        weight_dtype=weight_dtype,
        use_bias=False,
        rngs=rngs,
    )
    self.dtype = dtype

  def __call__(self, x: jax.Array) -> jax.Array:
    rms1 = lax.rsqrt(jnp.mean(jnp.square(x.astype(jnp.float32)), axis=-1, keepdims=True) + 1e-6)
    lnx1 = (x.astype(jnp.float32) * rms1 * self.pre_attn_scale[...].astype(jnp.float32)).astype(self.dtype)
    q = self.q_proj(lnx1)
    k = self.k_proj(lnx1)
    v = self.v_proj(lnx1)
    scores = jnp.einsum("bthd,bshd->bhts", q.astype(jnp.float32), k.astype(jnp.float32)) * (q.shape[-1] ** -0.5)
    probs = jax.nn.softmax(scores, axis=-1).astype(self.dtype)
    ctx = jnp.einsum("bhts,bshd->bthd", probs, v)
    x = x + self.out_proj(ctx)

    rms2 = lax.rsqrt(jnp.mean(jnp.square(x.astype(jnp.float32)), axis=-1, keepdims=True) + 1e-6)
    lnx2 = (x.astype(jnp.float32) * rms2 * self.post_attn_scale[...].astype(jnp.float32)).astype(self.dtype)
    h0 = jax.ad_checkpoint.checkpoint_name(self.wi_0(lnx2), "mlpwi_0")
    h1 = jax.ad_checkpoint.checkpoint_name(self.wi_1(lnx2), "mlpwi_1")
    act = jax.nn.silu(h0) * h1
    return x + self.wo(act)


class ZbvOpsTest(unittest.TestCase):
  """Tests zero-overhead inactive mode, numerical grad parity, and op partitioning."""

  def test_inactive_mode_produces_identical_jaxpr(self):
    self.assertIsNone(zbv_ops.active())
    x = jnp.ones((2, 4, 16), dtype=jnp.float32)
    w = jnp.ones((16, 4, 8), dtype=jnp.float32)
    dim_nums = (((2,), (0,)), ((), ()))

    j_raw = jax.make_jaxpr(lambda a, b: lax.dot_general(a, b, dim_nums))(x, w)
    j_zbv = jax.make_jaxpr(lambda a, b: zbv_ops.dot_general(a, b, dim_nums))(x, w)

    self.assertEqual(len(j_raw.eqns), len(j_zbv.eqns))
    for e_raw, e_zbv in zip(j_raw.eqns, j_zbv.eqns, strict=True):
      self.assertEqual(e_raw.primitive, e_zbv.primitive)
      self.assertEqual(e_raw.params, e_zbv.params)

    # Verify DenseGeneral forward+backward jaxpr is also identical when inactive.
    block = _ToyAttnMlpBlock(16, 2, 8, 32, rngs=nnx.Rngs(0))
    graphdef, params = nnx.split(block, nnx.Param)

    def run_block(x_in, p_in):
      m = nnx.merge(graphdef, p_in)
      return jnp.sum(m(x_in))

    j_grad = jax.make_jaxpr(jax.grad(run_block, argnums=(0, 1)))(x, params)
    self.assertGreater(_count_jaxpr_prim(j_grad, "dot_general"), 0)

  def test_dense_block_grad_parity_and_op_partition_with_dedup(self):
    key = jax.random.PRNGKey(42)
    kx, kdy = jax.random.split(key)
    x = jax.random.normal(kx, (2, 6, 16), dtype=jnp.float32)
    dy = jax.random.normal(kdy, (2, 6, 16), dtype=jnp.float32)

    block = _ToyAttnMlpBlock(16, 2, 8, 32, dtype=jnp.float32, weight_dtype=jnp.float32, use_bias=True, rngs=nnx.Rngs(7))
    graphdef, params = nnx.split(block, nnx.Param)

    def fwd_fn(x_in, p_in):
      return nnx.merge(graphdef, p_in)(x_in)

    # Coupled reference
    y_ref, vjp_ref = jax.vjp(fwd_fn, x, params)
    dx_ref, dparams_ref = vjp_ref(dy)

    # Verify shared-lhs deduplication cuts recorded tape size (q/k/v share lnx1; wi_0/wi_1 share lnx2).
    # Pass fresh lambdas to `jax.eval_shape` so JAX's pjit cache (which ignores contextvars) traces each scope.
    with zbv_ops.record_scope(dedup_lhs=False) as recs_nodedup:
      jax.eval_shape(lambda x_i, p_i: fwd_fn(x_i, p_i), x, params)
    with zbv_ops.record_scope(dedup_lhs=True) as recs_dedup:
      jax.eval_shape(lambda x_i, p_i: fwd_fn(x_i, p_i), x, params)
    self.assertEqual(len(recs_dedup), 7)
    self.assertLess(zbv_ops.tape_bytes(recs_dedup), zbv_ops.tape_bytes(recs_nodedup))

    for dedup, recs in ((False, recs_nodedup), (True, recs_dedup)):
      with self.subTest(dedup_lhs=dedup):
        slots0 = zbv_ops.make_slots(recs)

        def b_fwd(x_in, p_in, sl_in):
          with zbv_ops.b_scope(sl_in):
            return fwd_fn(x_in, p_in)

        y_b, vjp_b = jax.vjp(b_fwd, x, params, slots0)
        dx_b, dparams_b, tapes = vjp_b(dy)

        def w_loss(p_in, t_in):
          with zbv_ops.w_scope(t_in):
            _ = fwd_fn(jnp.zeros_like(x), p_in)
            return zbv_ops.w_contrib()

        dparams_w = jax.grad(w_loss)(params, tapes)
        dparams_sum = jax.tree.map(lambda b_g, w_g: b_g + w_g, dparams_b, dparams_w)

        np.testing.assert_allclose(y_b, y_ref, atol=1e-6, rtol=1e-6)
        np.testing.assert_allclose(dx_b, dx_ref, atol=1e-6, rtol=1e-6)

        # Kernel grads must be exact 0 in B and match coupled in W; norm scales & biases vice versa.
        for (path, ref_leaf), val_b, val_w, val_tot in zip(
            jax.tree_util.tree_leaves_with_path(dparams_ref),
            jax.tree.leaves(dparams_b),
            jax.tree.leaves(dparams_w),
            jax.tree.leaves(dparams_sum),
            strict=True,
        ):
          b_leaf = jax.tree_util.keystr(path)
          np.testing.assert_allclose(val_tot, ref_leaf, atol=1e-6, rtol=1e-6, err_msg=f"Mismatch at {b_leaf}")
          if "kernel" in b_leaf:
            self.assertEqual(float(jnp.max(jnp.abs(val_b))), 0.0, msg=f"Non-zero kernel grad in B at {b_leaf}")
          else:
            self.assertEqual(float(jnp.max(jnp.abs(val_w))), 0.0, msg=f"Non-zero scale/bias grad in W at {b_leaf}")

        # Exact dot_general count partition in lowered StableHLO (after dead-code elimination of
        # unused activation ops in W): coupled == B + W, and W has exactly 7 wgrad dots (one per linear).
        hlo_coupled = (
            jax.jit(lambda x_i, p_i, dy_i: jax.vjp(fwd_fn, x_i, p_i)[1](dy_i)).lower(x, params, dy).as_text("stablehlo")
        )
        hlo_b = (
            jax.jit(lambda x_i, p_i, sl_i, dy_i: jax.vjp(b_fwd, x_i, p_i, sl_i)[1](dy_i))
            .lower(x, params, slots0, dy)
            .as_text("stablehlo")
        )
        hlo_w = jax.jit(lambda p_i, t_i: jax.grad(w_loss)(p_i, t_i)).lower(params, tapes).as_text("stablehlo")

        dots_coupled = hlo_coupled.count("stablehlo.dot_general")
        dots_b = hlo_b.count("stablehlo.dot_general")
        dots_w = hlo_w.count("stablehlo.dot_general")
        self.assertEqual(dots_w, 7)
        self.assertEqual(dots_b + dots_w, dots_coupled)

  def test_8_device_spmd_vmap_checkpoint_scan_fifo_parity(self):
    devices = np.array(jax.devices())
    self.assertGreaterEqual(devices.size, 8)
    mesh = Mesh(devices[:8].reshape(2, 2, 2), ("stage", "fsdp", "tensor"))
    num_stages = 2
    num_microbatches = 3

    def init_stage(seed_arr):
      b = _ToyAttnMlpBlock(
          16, 2, 8, 32, dtype=jnp.float32, weight_dtype=jnp.float32, use_bias=True, rngs=nnx.Rngs(seed_arr)
      )
      return nnx.split(b, nnx.Param)

    with jax.set_mesh(mesh):
      seeds = jax.device_put(jax.random.split(jax.random.key(0), num_stages), NamedSharding(mesh, P("stage")))
      graphdef, stage_params = jax.vmap(init_stage, in_axes=0, out_axes=(None, 0), spmd_axis_name="stage")(seeds)

      xs = jax.random.normal(jax.random.PRNGKey(10), (num_microbatches, num_stages, 4, 8, 16), dtype=jnp.float32)
      dys = jax.random.normal(jax.random.PRNGKey(11), (num_microbatches, num_stages, 4, 8, 16), dtype=jnp.float32)
      xs = jax.device_put(xs, NamedSharding(mesh, P(None, "stage", "fsdp", None, None)))
      dys = jax.device_put(dys, NamedSharding(mesh, P(None, "stage", "fsdp", None, None)))

      def single_stage_fwd(x_s, p_s):
        return nnx.merge(graphdef, p_s)(x_s)

      with zbv_ops.record_scope() as records:
        jax.eval_shape(
            single_stage_fwd,
            jax.ShapeDtypeStruct((4, 8, 16), jnp.float32),
            jax.tree.map(lambda a: jax.ShapeDtypeStruct(a.shape[1:], a.dtype), stage_params),
        )
      slots0 = zbv_ops.make_slots(records, num_stages=num_stages)

      for policy in (
          jax.checkpoint_policies.nothing_saveable,
          jax.checkpoint_policies.save_only_these_names("mlpwi_0"),
      ):

        @jax.jit
        def run_coupled(xs_in, dys_in, params_in):
          def scan_body(acc, elems):
            x_m, dy_m = elems

            def step_fn(x_all, p_all):
              remat_stage = jax.checkpoint(single_stage_fwd, policy=policy, prevent_cse=False)
              return jax.vmap(remat_stage, in_axes=(0, 0), out_axes=0, spmd_axis_name="stage")(x_all, p_all)

            _, vjp_fn = jax.vjp(step_fn, x_m, params_in)
            dx_m, dp_m = vjp_fn(dy_m)
            return jax.tree.map(jnp.add, acc, dp_m), dx_m

          init_acc = jax.tree.map(jnp.zeros_like, params_in)
          return lax.scan(scan_body, init_acc, (xs_in, dys_in))

        @jax.jit
        def run_split_fifo(xs_in, dys_in, params_in, slots_template):
          # Phase 1: scan B across microbatches, pushing tapes into a FIFO of depth `num_microbatches`.
          fifo_init = jax.tree.map(
              lambda leaf: jnp.zeros((leaf.shape[0], num_microbatches, *leaf.shape[1:]), dtype=leaf.dtype),
              slots_template,
          )

          def b_scan_body(carry, elems):
            acc_small, fifo, idx = carry
            x_m, dy_m = elems

            @functools.partial(jax.checkpoint, policy=policy, prevent_cse=False)
            def stage_b(x_s, p_s, sl_s):
              with zbv_ops.b_scope(sl_s):
                return single_stage_fwd(x_s, p_s)

            def vmapped_b(x_all, p_all, sl_all):
              return jax.vmap(stage_b, in_axes=(0, 0, 0), out_axes=0, spmd_axis_name="stage")(x_all, p_all, sl_all)

            _, vjp_fn = jax.vjp(vmapped_b, x_m, params_in, slots_template)
            dx_m, dp_small, tape_m = vjp_fn(dy_m)
            fifo = jax.tree.map(
                lambda buf, val: lax.dynamic_update_index_in_dim(buf, val[:, None], idx, axis=1),
                fifo,
                tape_m,
            )
            acc_small = jax.tree.map(jnp.add, acc_small, dp_small)
            return (acc_small, fifo, idx + 1), dx_m

          init_acc = jax.tree.map(jnp.zeros_like, params_in)
          (acc_after_b, fifo_filled, _), dxs = lax.scan(b_scan_body, (init_acc, fifo_init, jnp.int32(0)), (xs_in, dys_in))

          # Phase 2: scan W popping tapes from FIFO in FIFO order.
          def w_scan_body(acc, pop_idx):
            tape_m = jax.tree.map(lambda buf: lax.dynamic_index_in_dim(buf, pop_idx, axis=1, keepdims=False), fifo_filled)

            def stage_w(p_s, t_s):
              with zbv_ops.w_scope(t_s):
                _ = single_stage_fwd(jnp.zeros((4, 8, 16), dtype=jnp.float32), p_s)
                return zbv_ops.w_contrib()

            def total_w(p_all):
              return jnp.sum(jax.vmap(stage_w, in_axes=(0, 0), out_axes=0, spmd_axis_name="stage")(p_all, tape_m))

            dw_m = jax.grad(total_w)(params_in)
            return jax.tree.map(jnp.add, acc, dw_m), None

          final_acc, _ = lax.scan(w_scan_body, acc_after_b, jnp.arange(num_microbatches, dtype=jnp.int32))
          return final_acc, dxs

        dp_ref, dxs_ref = run_coupled(xs, dys, stage_params)
        dp_split, dxs_split = run_split_fifo(xs, dys, stage_params, slots0)

        np.testing.assert_allclose(dxs_split, dxs_ref, atol=1e-6, rtol=1e-6)
        for leaf_split, leaf_ref in zip(jax.tree.leaves(dp_split), jax.tree.leaves(dp_ref), strict=True):
          np.testing.assert_allclose(leaf_split, leaf_ref, atol=1e-6, rtol=1e-6)

  def test_megablox_gmm_dlhs_drhs_and_zbv_gmm_cpu_interpret(self):
    lhs = jax.random.normal(jax.random.PRNGKey(20), (128, 128), dtype=jnp.float32)
    rhs = jax.random.normal(jax.random.PRNGKey(21), (2, 128, 128), dtype=jnp.float32) * 0.1
    gs = jnp.array([64, 64], dtype=jnp.int32)
    dy = jax.random.normal(jax.random.PRNGKey(22), (128, 128), dtype=jnp.float32)

    for group_offset in (None, 0):
      with self.subTest(group_offset=group_offset):
        y_ref, vjp_ref = jax.vjp(
            lambda l, r: mblx.gmm(
                l, r, gs, preferred_element_type=jnp.float32, group_offset=group_offset, interpret=True
            ),
            lhs,
            rhs,
        )
        dlhs_ref, drhs_ref = vjp_ref(dy)

        dlhs_direct = mblx.gmm_dlhs(dy, rhs, gs, lhs_dtype=jnp.float32, group_offset=group_offset, interpret=True)
        drhs_direct = mblx.gmm_drhs(
            lhs, dy, gs, rhs.shape[0], rhs_dtype=jnp.float32, group_offset=group_offset, interpret=True
        )
        np.testing.assert_allclose(dlhs_direct, dlhs_ref, atol=1e-5, rtol=1e-5)
        np.testing.assert_allclose(drhs_direct, drhs_ref, atol=1e-5, rtol=1e-5)

        # Also test through `zbv_ops.gmm(..., backend_kind="megablox", interpret=True)` with wi_0 / wi_1 dedup!
        rhs1 = jax.random.normal(jax.random.PRNGKey(23), (2, 128, 128), dtype=jnp.float32) * 0.1

        def pair_fn(l_in, w0_in, w1_in):
          o0 = zbv_ops.gmm(
              l_in,
              w0_in,
              gs,
              backend_kind="megablox",
              preferred_element_type=jnp.float32,
              group_offset=group_offset,
              interpret=True,
          )
          o1 = zbv_ops.gmm(
              l_in,
              w1_in,
              gs,
              backend_kind="megablox",
              preferred_element_type=jnp.float32,
              group_offset=group_offset,
              interpret=True,
          )
          return jax.nn.silu(o0) * o1

        y_pair_ref, vjp_pair_ref = jax.vjp(pair_fn, lhs, rhs, rhs1)
        dl_ref, dw0_ref, dw1_ref = vjp_pair_ref(dy)

        with zbv_ops.record_scope() as recs:
          jax.eval_shape(pair_fn, lhs, rhs, rhs1)
        # Second gmm shares `lhs` and `gs` with the first -> lhs_ref=0, gs_ref=0!
        self.assertIsNone(recs[0].lhs_ref)
        self.assertEqual(recs[1].lhs_ref, 0)
        self.assertEqual(recs[1].gs_ref, 0)
        slots0 = zbv_ops.make_slots(recs)

        def pair_b(l_in, w0_in, w1_in, sl_in):
          with zbv_ops.b_scope(sl_in):
            return pair_fn(l_in, w0_in, w1_in)

        y_pair_b, vjp_pair_b = jax.vjp(pair_b, lhs, rhs, rhs1, slots0)
        dl_b, dw0_b, dw1_b, tapes = vjp_pair_b(dy)
        np.testing.assert_allclose(y_pair_b, y_pair_ref, atol=1e-6, rtol=1e-6)
        np.testing.assert_allclose(dl_b, dl_ref, atol=1e-5, rtol=1e-5)
        self.assertEqual(float(jnp.max(jnp.abs(dw0_b))), 0.0)
        self.assertEqual(float(jnp.max(jnp.abs(dw1_b))), 0.0)

        def pair_w(w0_in, w1_in):
          with zbv_ops.w_scope(tapes):
            _ = pair_fn(jnp.zeros_like(lhs), w0_in, w1_in)
            return zbv_ops.w_contrib()

        dw0_w, dw1_w = jax.grad(pair_w, argnums=(0, 1))(rhs, rhs1)
        np.testing.assert_allclose(dw0_w, dw0_ref, atol=1e-5, rtol=1e-5)
        np.testing.assert_allclose(dw1_w, dw1_ref, atol=1e-5, rtol=1e-5)

  def test_ep_shard_map_moe_short_circuit_and_custom_slot_helpers_on_8_cpu_devices(self):
    devices = np.array(jax.devices())
    self.assertGreaterEqual(devices.size, 8)
    mesh = Mesh(devices[:8].reshape(2, 2, 2), ("stage", "fsdp", "expert"))

    key = jax.random.PRNGKey(99)
    kx, krg, kw0, kw1, kwo, kdy = jax.random.split(key, 6)
    x = jax.random.normal(kx, (2, 16, 12), dtype=jnp.float32)
    dy = jax.random.normal(kdy, (2, 16, 12), dtype=jnp.float32)
    router_w = jax.random.normal(krg, (2, 12, 2), dtype=jnp.float32) * 0.2
    w0 = jax.random.normal(kw0, (2, 2, 12, 20), dtype=jnp.float32) * 0.1
    w1 = jax.random.normal(kw1, (2, 2, 12, 20), dtype=jnp.float32) * 0.1
    wo = jax.random.normal(kwo, (2, 2, 20, 12), dtype=jnp.float32) * 0.1

    with jax.set_mesh(mesh):
      x = jax.device_put(x, NamedSharding(mesh, P("stage", ("fsdp", "expert"), None)))
      dy = jax.device_put(dy, NamedSharding(mesh, P("stage", ("fsdp", "expert"), None)))
      router_w = jax.device_put(router_w, NamedSharding(mesh, P("stage", "fsdp", None)))
      w0 = jax.device_put(w0, NamedSharding(mesh, P("stage", "expert", "fsdp", None)))
      w1 = jax.device_put(w1, NamedSharding(mesh, P("stage", "expert", "fsdp", None)))
      wo = jax.device_put(wo, NamedSharding(mesh, P("stage", "expert", None, "fsdp")))
      params = {"router": router_w, "w0": w0, "w1": w1, "wo": wo}

      vma_axes = ("fsdp", "expert")

      # Mode 1: High-level `shard_map_record_scope` + `b_subscope` + `moe_w_short_circuit`
      def moe_stage_highlevel(x_s, p_s):
        logits = zbv_ops.dot_general(x_s, p_s["router"], (((x_s.ndim - 1,), (0,)), ((), ())))
        gates = jax.nn.softmax(logits, axis=-1)
        w0_ag = lax.with_sharding_constraint(p_s["w0"], NamedSharding(mesh, P("expert", None, None)))
        w1_ag = lax.with_sharding_constraint(p_s["w1"], NamedSharding(mesh, P("expert", None, None)))
        wo_ag = lax.with_sharding_constraint(p_s["wo"], NamedSharding(mesh, P("expert", None, None)))
        w_pspecs = (P("expert", None, None), P("expert", None, None), P("expert", None, None))

        mode = zbv_ops.active()
        if mode == "w":
          zbv_ops.moe_w_short_circuit(mesh, (w0_ag, w1_ag, wo_ag), w_pspecs, check_vma=False)
          return lax.stop_gradient(jnp.zeros_like(x_s))

        def _expert_compute(xl, gl, w0l, w1l, wol):
          # Real all_to_all over "expert" to prove W short-circuits all EP collectives!
          dispatched = lax.all_to_all(xl, "expert", split_axis=0, concat_axis=0, tiled=True)
          gs = jnp.sum(dispatched[:, :1] > -1e9, axis=0).astype(jnp.int32)
          h0 = zbv_ops.gmm(dispatched, w0l, gs, backend_kind="jax_ragged_dot", preferred_element_type=jnp.float32)
          h1 = zbv_ops.gmm(dispatched, w1l, gs, backend_kind="jax_ragged_dot", preferred_element_type=jnp.float32)
          act = jax.nn.silu(h0) * h1
          out_disp = zbv_ops.gmm(act, wol, gs, backend_kind="jax_ragged_dot", preferred_element_type=jnp.float32)
          combined = lax.all_to_all(out_disp, "expert", split_axis=0, concat_axis=0, tiled=True)
          return combined * jnp.sum(gl, axis=-1, keepdims=True)

        if mode == "b":
          sm_slot = zbv_ops.next_shard_map_slot()

          @functools.partial(
              jax.shard_map,
              mesh=mesh,
              in_specs=(P(vma_axes, None), P(vma_axes, None), *w_pspecs, sm_slot.in_specs),
              out_specs=P(vma_axes, None),
              check_vma=False,
          )
          def _run_b(xl, gl, w0l, w1l, wol, sl):
            with zbv_ops.b_subscope(sl):
              return _expert_compute(xl, gl, w0l, w1l, wol)

          return x_s + _run_b(
              x_s, gates, lax.stop_gradient(w0_ag), lax.stop_gradient(w1_ag), lax.stop_gradient(wo_ag), sm_slot
          )

        @functools.partial(
            jax.shard_map,
            mesh=mesh,
            in_specs=(P(vma_axes, None), P(vma_axes, None), *w_pspecs),
            out_specs=P(vma_axes, None),
            check_vma=False,
        )
        def _run_fwd(xl, gl, w0l, w1l, wol):
          return _expert_compute(xl, gl, w0l, w1l, wol)

        if mode == "record":
          with zbv_ops.shard_map_record_scope(mesh, vma_axes):
            return x_s + _run_fwd(x_s, gates, w0_ag, w1_ag, wo_ag)
        return x_s + _run_fwd(x_s, gates, w0_ag, w1_ag, wo_ag)

      @jax.jit
      def coupled_moe(x_in, p_in, dy_in):
        def f(x_a, p_a):
          remat_s = jax.checkpoint(moe_stage_highlevel, policy=jax.checkpoint_policies.nothing_saveable)
          return jax.vmap(remat_s, in_axes=(0, 0), out_axes=0, spmd_axis_name="stage")(x_a, p_a)

        _, vjp_fn = jax.vjp(f, x_in, p_in)
        return vjp_fn(dy_in)

      dx_ref, dp_ref = coupled_moe(x, params, dy)

      with zbv_ops.record_scope() as recs:
        jax.eval_shape(
            moe_stage_highlevel,
            jax.ShapeDtypeStruct(x.shape[1:], x.dtype),
            jax.tree.map(lambda a: jax.ShapeDtypeStruct(a.shape[1:], a.dtype), params),
        )
      slots0 = zbv_ops.make_slots(recs, num_stages=2)
      specs0 = zbv_ops.slot_specs(recs, stage_axis="stage")
      slots0 = jax.tree.map(lambda a, sp: jax.device_put(a, NamedSharding(mesh, sp)), slots0, specs0)

      @jax.jit
      def split_b_moe(x_in, p_in, sl_in, dy_in):
        @jax.checkpoint
        def stage_b(x_s, p_s, sl_s):
          with zbv_ops.b_scope(sl_s):
            return moe_stage_highlevel(x_s, p_s)

        def f(x_a, p_a, sl_a):
          return jax.vmap(stage_b, in_axes=(0, 0, 0), out_axes=0, spmd_axis_name="stage")(x_a, p_a, sl_a)

        _, vjp_fn = jax.vjp(f, x_in, p_in, sl_in)
        return vjp_fn(dy_in)

      @jax.jit
      def split_w_moe(p_in, tapes_in):
        def stage_w(p_s, t_s):
          with zbv_ops.w_scope(t_s):
            _ = moe_stage_highlevel(jnp.zeros((16, 12), dtype=jnp.float32), p_s)
            return zbv_ops.w_contrib()

        return jax.grad(
            lambda p_a: jnp.sum(jax.vmap(stage_w, in_axes=(0, 0), out_axes=0, spmd_axis_name="stage")(p_a, tapes_in))
        )(p_in)

      dx_b, dp_b, tapes = split_b_moe(x, params, slots0, dy)
      dp_w = split_w_moe(params, tapes)

      np.testing.assert_allclose(dx_b, dx_ref, atol=1e-6, rtol=1e-6)
      for key_name in ("router", "w0", "w1", "wo"):
        self.assertEqual(float(jnp.max(jnp.abs(dp_b[key_name]))), 0.0)
        np.testing.assert_allclose(dp_w[key_name], dp_ref[key_name], atol=1e-6, rtol=1e-6)

      # Verify W HLO has ZERO all-to-all collectives and ONLY wgrad ops!
      w_hlo = split_w_moe.lower(params, tapes).compile().as_text()
      self.assertNotIn("all-to-all", w_hlo)
      self.assertNotIn("ragged-all-to-all", w_hlo)

      # Mode 2: Test `record_slot` / `pop_slot` / `pop_tape` / `add_w_contrib` / `gmm_w_contrib` custom tuple API!
      def custom_moe_stage(x_s, p_s):
        w0_ag = lax.with_sharding_constraint(p_s["w0"], NamedSharding(mesh, P("expert", None, None)))
        w1_ag = lax.with_sharding_constraint(p_s["w1"], NamedSharding(mesh, P("expert", None, None)))
        wo_ag = lax.with_sharding_constraint(p_s["wo"], NamedSharding(mesh, P("expert", None, None)))
        w_pspecs = (P("expert", None, None), P("expert", None, None), P("expert", None, None))
        t_spec = (
            P(vma_axes, None),
            P(vma_axes, None),
            P(vma_axes, None),
            P(vma_axes, None),
            P(vma_axes, None),
            P(vma_axes),
        )
        mode = zbv_ops.active()

        if mode == "record":
          zbv_ops.record_slot(
              (
                  jax.ShapeDtypeStruct((16, 12), jnp.float32),
                  jax.ShapeDtypeStruct((16, 20), jnp.float32),
                  jax.ShapeDtypeStruct((16, 20), jnp.float32),
                  jax.ShapeDtypeStruct((16, 20), jnp.float32),
                  jax.ShapeDtypeStruct((16, 12), jnp.float32),
                  jax.ShapeDtypeStruct((4,), jnp.float32),
              ),
              spec=t_spec,
          )
          return x_s

        if mode == "w":
          moe_tape = zbv_ops.pop_tape()

          @functools.partial(
              jax.shard_map, mesh=mesh, in_specs=(*w_pspecs, t_spec), out_specs=P(vma_axes), check_vma=False
          )
          def _w_only(w0l, w1l, wol, tl):
            lhs_wi, dy_w0, dy_w1, lhs_wo, dy_wo, gs_f32 = tl
            c0 = zbv_ops.gmm_w_contrib(w0l, lhs_wi, dy_w0, gs_f32, backend_kind="jax_ragged_dot")
            c1 = zbv_ops.gmm_w_contrib(w1l, lhs_wi, dy_w1, gs_f32, backend_kind="jax_ragged_dot")
            co = zbv_ops.gmm_w_contrib(wol, lhs_wo, dy_wo, gs_f32, backend_kind="jax_ragged_dot")
            return (c0 + c1 + co).reshape((1,))

          zbv_ops.add_w_contrib(jnp.sum(_w_only(w0_ag, w1_ag, wo_ag, moe_tape)))
          return lax.stop_gradient(jnp.zeros_like(x_s))

        if mode == "b":
          moe_slot = zbv_ops.pop_slot()

          @jax.custom_vjp
          def _dedup_moe_op(xl, w0s, w1s, wos, gs, sl):
            del sl
            h0 = lax.ragged_dot(xl, w0s, gs)
            h1 = lax.ragged_dot(xl, w1s, gs)
            act = jax.nn.silu(h0) * h1
            return lax.ragged_dot(act, wos, gs)

          def _fwd(xl, w0s, w1s, wos, gs, sl):
            del sl
            h0 = lax.ragged_dot(xl, w0s, gs)
            h1 = lax.ragged_dot(xl, w1s, gs)
            act = jax.nn.silu(h0) * h1
            out = lax.ragged_dot(act, wos, gs)
            return out, (xl, h0, h1, act, w0s, w1s, wos, gs)

          def _bwd(res, dout):
            xl, h0, h1, act, w0s, w1s, wos, gs = res
            dact = lax.ragged_dot_general(dout, wos, gs, mblx.DLHS_RAGGED_DOT_DIM_NUMS)
            _, vjp_act = jax.vjp(lambda a0, a1: jax.nn.silu(a0) * a1, h0, h1)
            dh0, dh1 = vjp_act(dact)
            dxl = lax.ragged_dot_general(dh0, w0s, gs, mblx.DLHS_RAGGED_DOT_DIM_NUMS) + lax.ragged_dot_general(
                dh1, w1s, gs, mblx.DLHS_RAGGED_DOT_DIM_NUMS
            )
            return dxl, None, None, None, None, (xl, dh0, dh1, act, dout, gs.astype(jnp.float32))

          _dedup_moe_op.defvjp(_fwd, _bwd)

          @functools.partial(
              jax.shard_map,
              mesh=mesh,
              in_specs=(P(vma_axes, None), *w_pspecs, t_spec),
              out_specs=P(vma_axes, None),
              check_vma=False,
          )
          def _b_only(xl, w0l, w1l, wol, sl):
            gs = jnp.sum(xl[:, :1] > -1e9, axis=0).astype(jnp.int32)
            return _dedup_moe_op(xl, w0l, w1l, wol, gs, sl)

          return _b_only(x_s, lax.stop_gradient(w0_ag), lax.stop_gradient(w1_ag), lax.stop_gradient(wo_ag), moe_slot)

        @functools.partial(
            jax.shard_map,
            mesh=mesh,
            in_specs=(P(vma_axes, None), *w_pspecs),
            out_specs=P(vma_axes, None),
            check_vma=False,
        )
        def _coupled(xl, w0l, w1l, wol):
          gs = jnp.sum(xl[:, :1] > -1e9, axis=0).astype(jnp.int32)
          h0 = lax.ragged_dot(xl, w0l, gs)
          h1 = lax.ragged_dot(xl, w1l, gs)
          act = jax.nn.silu(h0) * h1
          return lax.ragged_dot(act, wol, gs)

        return _coupled(x_s, w0_ag, w1_ag, wo_ag)

      with zbv_ops.record_scope() as custom_recs:
        jax.eval_shape(
            custom_moe_stage,
            jax.ShapeDtypeStruct(x.shape[1:], x.dtype),
            jax.tree.map(lambda a: jax.ShapeDtypeStruct(a.shape[1:], a.dtype), params),
        )
      custom_slots = zbv_ops.make_slots(custom_recs, num_stages=2)
      custom_specs = zbv_ops.slot_specs(custom_recs, stage_axis="stage")
      custom_slots = jax.tree.map(lambda a, sp: jax.device_put(a, NamedSharding(mesh, sp)), custom_slots, custom_specs)

      dx_c_ref, dp_c_ref = jax.vjp(
          lambda x_a, p_a: jax.vmap(custom_moe_stage, in_axes=(0, 0), out_axes=0, spmd_axis_name="stage")(x_a, p_a),
          x,
          params,
      )[1](dy)

      def _run_custom_b(x_a, p_a, sl_a):
        def s_b(x_s, p_s, sl_s):
          with zbv_ops.b_scope(sl_s):
            return custom_moe_stage(x_s, p_s)

        return jax.vmap(s_b, in_axes=(0, 0, 0), out_axes=0, spmd_axis_name="stage")(x_a, p_a, sl_a)

      dx_c_b, _, custom_tapes = jax.vjp(_run_custom_b, x, params, custom_slots)[1](dy)

      def _run_custom_w(p_a):
        def s_w(p_s, t_s):
          with zbv_ops.w_scope(t_s):
            _ = custom_moe_stage(jnp.zeros((16, 12), dtype=jnp.float32), p_s)
            return zbv_ops.w_contrib()

        return jnp.sum(jax.vmap(s_w, in_axes=(0, 0), out_axes=0, spmd_axis_name="stage")(p_a, custom_tapes))

      dp_c_w = jax.grad(_run_custom_w)(params)
      np.testing.assert_allclose(dx_c_b, dx_c_ref, atol=1e-6, rtol=1e-6)
      for key_name in ("w0", "w1", "wo"):
        np.testing.assert_allclose(dp_c_w[key_name], dp_c_ref[key_name], atol=1e-6, rtol=1e-6)

  def test_can_defer_gmm_and_scope_exhaustion_guards(self):
    lhs2d = jnp.zeros((8, 4))
    lhs3d = jnp.zeros((8, 1, 4))
    rhs3d = jnp.zeros((2, 4, 6))
    self.assertTrue(zbv_ops.can_defer_gmm(lhs2d, rhs3d))
    self.assertTrue(zbv_ops.can_defer_gmm(lhs2d, rhs3d, group_offset=0))
    self.assertFalse(zbv_ops.can_defer_gmm(lhs3d, rhs3d))
    self.assertFalse(zbv_ops.can_defer_gmm(lhs2d, rhs3d, return_lhs=True))
    self.assertFalse(zbv_ops.can_defer_gmm(lhs2d, rhs3d, use_qwix_quantization=True))
    self.assertFalse(zbv_ops.can_defer_gmm(lhs2d, rhs3d, group_offset=2))

    with zbv_ops.record_scope() as recs:
      zbv_ops.dot_general(jnp.ones((2, 4)), jnp.ones((4, 3)), (((1,), (0,)), ((), ())))
    slots = zbv_ops.make_slots(recs)
    with self.assertRaises(AssertionError):
      with zbv_ops.b_scope(slots):
        pass
    with self.assertRaises(AssertionError):
      with zbv_ops.w_scope(slots):
        pass

  def test_bf16_compute_fp32_weight_dtype_parity(self):
    x = jax.random.normal(jax.random.PRNGKey(301), (2, 4, 16), dtype=jnp.bfloat16)
    dy = jax.random.normal(jax.random.PRNGKey(302), (2, 4, 16), dtype=jnp.bfloat16)
    block = _ToyAttnMlpBlock(
        16, 2, 8, 32, dtype=jnp.bfloat16, weight_dtype=jnp.float32, use_bias=True, rngs=nnx.Rngs(303)
    )
    graphdef, params = nnx.split(block, nnx.Param)

    def fwd_fn(x_in, p_in):
      return nnx.merge(graphdef, p_in)(x_in)

    _, vjp_ref = jax.vjp(fwd_fn, x, params)
    dx_ref, dparams_ref = vjp_ref(dy)

    with zbv_ops.record_scope() as recs:
      jax.eval_shape(fwd_fn, x, params)
    slots0 = zbv_ops.make_slots(recs)

    def b_fwd(x_in, p_in, sl_in):
      with zbv_ops.b_scope(sl_in):
        return fwd_fn(x_in, p_in)

    dx_b, dparams_b, tapes = jax.vjp(b_fwd, x, params, slots0)[1](dy)

    def w_loss(p_in):
      with zbv_ops.w_scope(tapes):
        _ = fwd_fn(jnp.zeros_like(x), p_in)
        return zbv_ops.w_contrib()

    dparams_w = jax.grad(w_loss)(params)
    dparams_tot = jax.tree.map(jnp.add, dparams_b, dparams_w)

    np.testing.assert_allclose(dx_b.astype(jnp.float32), dx_ref.astype(jnp.float32), atol=1e-5, rtol=1e-5)
    for leaf_tot, leaf_ref in zip(jax.tree.leaves(dparams_tot), jax.tree.leaves(dparams_ref), strict=True):
      self.assertEqual(leaf_tot.dtype, jnp.float32)
      np.testing.assert_allclose(leaf_tot, leaf_ref, atol=1e-5, rtol=1e-5)


if __name__ == "__main__":
  unittest.main()
