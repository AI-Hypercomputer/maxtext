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

"""CPU and TPU tests for RoutedMoE online hot-expert replication wiring."""

import contextlib
import functools
import types
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
from flax import nnx
import jax
import jax.numpy as jnp
from jax.sharding import Mesh
from jax.sharding import PartitionSpec as P
import numpy as np
import pytest

from maxtext.configs import pyconfig
from maxtext.layers import initializers
from maxtext.layers import moe
from maxtext.layers import moe_replica_planner as mrp
from maxtext.layers import moe_replica_weights as mrw
from tests.utils import moe_replica_test_utils
from tests.utils.test_helpers import get_test_config_path


def _pure_jax_gmm(lhs, rhs, group_sizes, preferred_element_type=jnp.float32, existing_out=None, **_unused_kwargs):
  """Differentiable group-wise matmul matching megablox.gmm semantics on CPU."""
  starts = jnp.concatenate([jnp.zeros((1,), jnp.int32), jnp.cumsum(group_sizes.astype(jnp.int32))])
  rows = jnp.arange(lhs.shape[0], dtype=jnp.int32)
  out = jnp.zeros((lhs.shape[0], rhs.shape[2]), dtype=preferred_element_type) if existing_out is None else existing_out
  for g in range(rhs.shape[0]):
    in_group = (rows >= starts[g]) & (rows < starts[g + 1])
    proj = jnp.dot(lhs, rhs[g], precision=jax.lax.Precision.HIGHEST).astype(preferred_element_type)
    out = jnp.where(in_group[:, None], proj, out)
  return out


def _spec_shards_dim0_on_expert(spec):
  if spec is None:
    return False
  parts = spec.partitions if isinstance(spec, P) else tuple(spec)
  return bool(parts and parts[0] is not None and "expert" in (parts[0] if isinstance(parts[0], tuple) else (parts[0],)))


def _call_moe_body_return_weights(fn, s_args):
  """Calls inner _moe_body with return_weights=True to exercise the chunk-wgrad guardrail.

  _moe_body is nested inside sparse_matmul and only receives return_weights=True under
  use_ring_of_experts=True (which fails earlier in route()), so closure lookup reaches it directly.
  """
  moe_body = dict(zip(fn.__code__.co_freevars, (c.cell_contents for c in fn.__closure__)))["_moe_body"]
  return moe_body(*s_args[:12], return_weights=True, per_expert_scale=s_args[12], token_mask=s_args[13])[:6]


class RoutedMoEReplicationWiringTest(parameterized.TestCase):
  """CPU unit tests exercising RoutedMoE hot-expert replication paths directly."""

  def _make_layer(self, *, num_ep=2, num_experts=4, num_experts_per_tok=2, emb_dim=16, mlp_dim=8, **overrides):
    """Builds a float32 RoutedMoE layer configured for multi-shard EP emulation on CPU."""
    kwargs = {
        "run_name": "moe_replication_wiring_cpu",
        "base_output_directory": "/tmp/moe_expert_replication_test",
        "enable_checkpointing": False,
        "model_name": "mixtral-8x7b",
        "override_model_config": True,
        "attention": "dot_product",
        "dtype": "float32",
        "weight_dtype": "float32",
        "matmul_precision": "highest",
        "float32_gate_logits": True,
        "megablox": True,
        "sparse_matmul": True,
        "use_ring_of_experts": False,
        "base_emb_dim": emb_dim,
        "base_moe_mlp_dim": mlp_dim,
        "base_mlp_dim": mlp_dim,
        "num_experts": num_experts,
        "num_experts_per_tok": num_experts_per_tok,
        "per_device_batch_size": 2,
        "max_target_length": 4,
        "load_balance_loss_weight": 0.0,
        "routed_bias": False,
        "compile_topology": "v5e-8",
        "compile_topology_num_slices": 1,
        "ici_expert_parallelism": max(num_ep, 2),
        "ici_fsdp_parallelism": 8 // max(num_ep, 2),
    }
    kwargs.update(overrides)
    cfg = pyconfig.initialize([None, get_test_config_path()], **kwargs)
    fake_mesh = types.SimpleNamespace(
        axis_names=("expert",),
        shape={"expert": num_ep},
        devices=np.array([jax.devices()[0]]),
        local_devices=[jax.devices()[0]],
        empty=False,
    )
    layer = moe.RoutedMoE(
        config=cfg,
        num_experts=num_experts,
        num_experts_per_tok=num_experts_per_tok,
        mesh=fake_mesh,
        kernel_init=initializers.nd_dense_init(1.0, "fan_in", "truncated_normal"),
        kernel_axes=("embed", "mlp"),
        intermediate_dim=mlp_dim,
        dtype=jnp.float32,
        weight_dtype=jnp.float32,
        rngs=nnx.Rngs(0),
    )
    layer._maybe_shard_with_pspec = lambda value, _pspec, **_kw: value  # pylint: disable=protected-access
    layer._maybe_shard_with_logical = lambda value, _axes: value  # pylint: disable=protected-access
    layer._logical_to_mesh_axes = lambda logical_axes: P(  # pylint: disable=protected-access
        *("expert" if axis in ("activation_batch", "exp", "exp_with_fsdp") else None for axis in logical_axes)
    )
    return layer

  @contextlib.contextmanager
  def _cpu_ep_runtime(self, layer, *, num_ep=2, cotangent=None, captured=None, wrap_shard_fn=None):
    """Emulates multi-shard EP execution (and SPMD VJP when cotangent is given) on 1 CPU device."""
    orig_hardware = layer.config.hardware
    shard_gs_box = []

    def fake_shard_map(fn, *, mesh, in_specs, out_specs, check_vma):
      del mesh, check_vma
      in_axes = tuple(0 if _spec_shards_dim0_on_expert(s) else None for s in in_specs)

      def run_shard(s_args):
        shard_gs_box.clear()
        outs = wrap_shard_fn(fn, s_args) if wrap_shard_fn is not None else fn(*s_args)
        return outs, (shard_gs_box[0] if shard_gs_box else None)

      def wrapped(*args):
        split_args = [
            jnp.reshape(a, (num_ep, a.shape[0] // num_ep, *a.shape[1:])) if (ax == 0 and a is not None) else a
            for a, ax in zip(args, in_axes)
        ]
        if cotangent is not None:
          cot_shards = jnp.reshape(cotangent, (num_ep, cotangent.shape[0] // num_ep, *cotangent.shape[1:]))

          def per_shard_fwd_bwd(*all_s):
            *s_args, cot_s = all_s

            def diff_fn(x_, g_, w0_, w1_, wo_):
              outs, gs = run_shard((x_, g_, s_args[2], w0_, w1_, wo_, *s_args[6:]))
              return outs[0], (outs, gs)

            _, vjp_fn, (outs, gs) = jax.vjp(
                diff_fn,
                s_args[0],
                s_args[1],
                s_args[3],
                s_args[4],
                s_args[5],
                has_aux=True,
            )
            return outs, gs, vjp_fn(cot_s)

          raw_outs, local_gs, shard_grads = jax.vmap(per_shard_fwd_bwd, axis_name="expert", in_axes=(*in_axes, 0))(
              *split_args, cot_shards
          )
          if captured is not None:
            captured["grads"] = tuple(jnp.reshape(g, (num_ep * g.shape[1], *g.shape[2:])) for g in shard_grads)
        else:
          raw_outs, local_gs = jax.vmap(lambda *s_args: run_shard(s_args), axis_name="expert", in_axes=in_axes)(
              *split_args
          )
        if captured is not None:
          captured["local_group_sizes"] = local_gs
        return tuple(
            None
            if val is None
            else (jnp.reshape(val, (num_ep * val.shape[1], *val.shape[2:])) if _spec_shards_dim0_on_expert(s) else val[0])
            for val, s in zip(raw_outs, out_specs)
        )

      return wrapped

    def tracked_gmm(*args, **kwargs):
      if not shard_gs_box and wrap_shard_fn is None:
        gs = kwargs.get("group_sizes", args[2] if len(args) > 2 else None)
        if gs is not None:
          shard_gs_box.append(gs)
      return _pure_jax_gmm(*args, **kwargs)

    try:
      object.__setattr__(layer.config, "hardware", "tpu")
      with (
          mock.patch.object(jax, "shard_map", side_effect=fake_shard_map),
          mock.patch.object(jax.lax, "ragged_all_to_all", side_effect=moe_replica_test_utils.emulated_ragged_all_to_all),
          mock.patch.object(moe.mblx, "gmm", side_effect=tracked_gmm),
      ):
        yield
    finally:
      object.__setattr__(layer.config, "hardware", orig_hardware)

  def _sample_tensors(self, seed, num_experts=4):
    k_in, k_log, k_w0, k_w1, k_wo, k_cot = jax.random.split(jax.random.PRNGKey(seed), 6)
    return (
        jax.random.normal(k_in, (4, 4, 16), jnp.float32),
        jax.random.normal(k_log, (4, 4, num_experts), jnp.float32),
        jax.random.normal(k_w0, (num_experts, 16, 8), jnp.float32) * 0.25,
        jax.random.normal(k_w1, (num_experts, 16, 8), jnp.float32) * 0.25,
        jax.random.normal(k_wo, (num_experts, 8, 16), jnp.float32) * 0.25,
        jax.random.normal(k_cot, (4, 4, 16), jnp.float32),
    )

  def test_flag_off_skips_replication_modules(self):
    """With expert_replicas_per_device=0, neither planner nor weight replication runs."""
    inputs, logits, w0, w1, wo, cotangent = self._sample_tensors(seed=3)
    layer_a = self._make_layer(expert_replicas_per_device=0)
    layer_b = self._make_layer(expert_replicas_per_device=0)
    with self._cpu_ep_runtime(layer_a, cotangent=cotangent):
      out_a, _, _ = layer_a.sparse_matmul(inputs, logits, None, w0, w1, wo, None, None, None)
    with (
        mock.patch.object(mrp, "compute_plan_iter", side_effect=AssertionError("planner must not run at R=0")),
        mock.patch.object(mrw, "extend_with_replicas", side_effect=AssertionError("weights must not run at R=0")),
        self._cpu_ep_runtime(layer_b, cotangent=cotangent),
    ):
      out_b, _, _ = layer_b.sparse_matmul(inputs, logits, None, w0, w1, wo, None, None, None)
    np.testing.assert_array_equal(np.asarray(out_b), np.asarray(out_a))

  def test_permute_with_physical_route_fn(self):
    """Verifies permute() remaps logical experts into EP*(L+R) physical bins via physical_route_fn."""
    layer = self._make_layer(num_ep=2, num_experts=4, num_experts_per_tok=2)
    inputs = jnp.arange(2 * 3 * 16, dtype=jnp.float32).reshape(2, 3, 16)
    gate_logits = jax.random.normal(jax.random.PRNGKey(0), (2, 3, 4), dtype=jnp.float32)
    forced = jnp.array([[[0, 1], [0, 2], [0, 3]], [[0, 1], [0, 2], [0, 3]]], dtype=jnp.int32)
    base_map = jnp.array([0, 1, 3, 4], dtype=jnp.int32)
    sorted_inputs, _, _, group_sizes, *_ = layer.permute(
        inputs,
        gate_logits,
        None,
        use_custom_sort_vjp=False,
        rngs=jax.random.PRNGKey(1),
        forced_routed_experts=forced,
        compute_lb_loss=False,
        physical_route_fn=lambda flat, _mask=None: (
            jnp.where((flat == 0) & (jnp.arange(flat.shape[0]) >= 6), 5, base_map[flat]),
            6,
        ),
    )
    self.assertEqual(group_sizes.shape, (6,))
    self.assertEqual(int(jnp.sum(group_sizes)), forced.size)
    np.testing.assert_array_equal(np.asarray(group_sizes), np.array([3, 2, 0, 2, 2, 3], dtype=np.int32))
    np.testing.assert_allclose(np.asarray(sorted_inputs[-3:]), np.asarray(inputs[1]), atol=1e-6)

  @parameterized.named_parameters(
      ("within_2048_uses_packed_sort", 2048, 2047),
      ("above_2048_falls_back_without_uint32_wrap", 4097, 4096),
  )
  def test_permute_packed_routing_sort_num_sort_bins_guard(self, total_bins, target_bin):
    """Verifies moe_packed_routing_sort checks num_sort_bins <= 2^11 (avoiding uint32 overflow at bin 4096)."""
    inputs = jnp.arange(2 * 2 * 16, dtype=jnp.float32).reshape(2, 2, 16)
    logits = jnp.zeros((2, 2, 4), dtype=jnp.float32).at[:, :, 0].set(10.0).at[:, :, 1].set(5.0)

    def route_fn(flat, _mask=None):
      return jnp.where(flat == 0, target_bin, flat), total_bins

    layer_ref = self._make_layer(moe_packed_routing_sort=False)
    layer_packed = self._make_layer(moe_packed_routing_sort=True)
    s_ref, _, _, gs_ref, *_ = layer_ref.permute(
        inputs, logits, None, False, jax.random.PRNGKey(0), compute_lb_loss=False, physical_route_fn=route_fn
    )
    s_pk, _, _, gs_pk, *_ = layer_packed.permute(
        inputs, logits, None, False, jax.random.PRNGKey(0), compute_lb_loss=False, physical_route_fn=route_fn
    )
    self.assertEqual(gs_pk.shape, (total_bins,))
    self.assertEqual(int(gs_pk[target_bin]), 4)
    np.testing.assert_array_equal(np.asarray(gs_pk), np.asarray(gs_ref))
    np.testing.assert_allclose(np.asarray(s_pk[-4:]), np.asarray(s_ref[-4:]), atol=1e-6)

  def test_end_to_end_sparse_matmul_parity_and_required_rbf(self):
    """Verifies forward output, (dx, dlogits, dw0, dw1, dwo), and lowered required_rbf match R=0 on skewed traffic."""
    inputs, logits, w0, w1, wo, cotangent = self._sample_tensors(seed=42)
    forced = jnp.array(
        [
            [[0, 1], [0, 1], [0, 1], [0, 2]],
            [[0, 1], [0, 1], [0, 1], [0, 3]],
            [[0, 1], [0, 1], [0, 1], [0, 2]],
            [[0, 1], [0, 1], [0, 1], [2, 3]],
        ],
        dtype=jnp.int32,
    )

    def run_arm(replicas):
      layer = self._make_layer(
          expert_replicas_per_device=replicas,
          expert_replica_max_send=2,
          log_required_ragged_buffer_factor=True,
      )
      cap = {}
      with self._cpu_ep_runtime(layer, cotangent=cotangent, captured=cap):
        out, _, _ = layer.sparse_matmul(inputs, logits, None, w0, w1, wo, None, None, None, forced_routed_experts=forced)
      req = float(np.asarray(nnx.pop(layer, nnx.Intermediate)["moe_required_rbf"].get_value()[0]))
      return out, cap, req

    out_ref, cap_ref, req_base = run_arm(0)
    out_rep, cap_rep, req_rep = run_arm(1)
    self.assertGreater(int(np.asarray(cap_rep["local_group_sizes"])[1, -1]), 0)
    self.assertLess(req_rep, req_base)
    np.testing.assert_allclose(np.asarray(out_rep), np.asarray(out_ref), rtol=1e-5, atol=1e-5)
    for name, g_rep, g_ref in zip(("dx", "dlogits", "dw0", "dw1", "dwo"), cap_rep["grads"], cap_ref["grads"]):
      with self.subTest(grad=name):
        np.testing.assert_allclose(np.asarray(g_rep), np.asarray(g_ref), rtol=1e-5, atol=1e-5)

  @parameterized.named_parameters(
      ("use_ring_of_experts", 2, {"use_ring_of_experts": True}, False, None, NotImplementedError, "ragged all-to-all"),
      ("num_moe_emb_chunks", 2, {"num_moe_emb_chunks": 2}, False, None, NotImplementedError, "num_moe_emb_chunks"),
      ("not_divisible", 2, {"num_experts": 5}, False, None, ValueError, "divisible by num_ep"),
      ("moe_bias", 2, {}, True, None, NotImplementedError, "MoE biases"),
      ("return_weights", 2, {}, False, _call_moe_body_return_weights, NotImplementedError, "moe_accumulate_chunk_wgrad"),
      ("ep_1_runtime", 1, {}, False, None, ValueError, "requires num_ep > 1"),
  )
  def test_runtime_guardrails_raise(self, num_ep, cfg_mut, pass_bias, shard_fn, exc_type, msg):
    inputs = jnp.ones((4, 4, 16), jnp.float32)
    n_exp = cfg_mut.get("num_experts", 4)
    logits = jnp.ones((4, 4, n_exp), jnp.float32)
    w0, w1, wo = jnp.ones((4, 16, 8)), jnp.ones((4, 16, 8)), jnp.ones((4, 8, 16))
    w0_bias = jnp.zeros((4, 8), jnp.float32) if pass_bias else None
    layer = self._make_layer(num_ep=num_ep, expert_replicas_per_device=1)
    for k, v in cfg_mut.items():
      object.__setattr__(layer.config, k, v)
    with self._cpu_ep_runtime(layer, num_ep=num_ep, wrap_shard_fn=shard_fn):
      with self.assertRaisesRegex(exc_type, msg):
        layer.sparse_matmul(inputs, logits, None, w0, w1, wo, w0_bias, None, None)

  @parameterized.named_parameters(
      ("w0_flat_2d", (64, 8), (4, 16, 8), (4, 8, 16), "3D local w0 weights with leading dim 2"),
      ("w1_wrong_leading_dim", (4, 16, 8), (8, 16, 8), (4, 8, 16), "3D local w1 weights with leading dim 2"),
      ("wo_wrong_leading_dim", (4, 16, 8), (4, 16, 8), (8, 8, 16), "3D local wo weights with leading dim 2"),
  )
  def test_wrong_weight_layout_raises(self, w0_shape, w1_shape, wo_shape, expected_msg):
    """Verifies _moe_body rejects non-3D or non-(num_experts // num_ep) local expert weights."""
    inputs, logits = jnp.ones((4, 4, 16), jnp.float32), jnp.ones((4, 4, 4), jnp.float32)
    w0 = jnp.ones(w0_shape, jnp.float32)
    w1 = jnp.ones(w1_shape, jnp.float32)
    wo = jnp.ones(wo_shape, jnp.float32)
    layer = self._make_layer(num_ep=2, expert_replicas_per_device=1)
    with self._cpu_ep_runtime(layer, num_ep=2):
      with self.assertRaisesRegex(ValueError, expected_msg):
        layer.sparse_matmul(inputs, logits, None, w0, w1, wo, None, None, None)

  def test_unsharded_decode_batch_rejected(self):
    inputs, logits = jnp.ones((1, 4, 16), jnp.float32), jnp.ones((1, 4, 4), jnp.float32)
    w0, w1, wo = jnp.ones((2, 16, 8)), jnp.ones((2, 16, 8)), jnp.ones((2, 8, 16))
    layer = self._make_layer(num_ep=2, expert_replicas_per_device=1)
    with mock.patch.object(
        jax,
        "shard_map",
        side_effect=lambda fn, **_kw: lambda *a: jax.vmap(lambda _: fn(*a), axis_name="expert")(jnp.arange(2)),
    ):
      with self.assertRaisesRegex(ValueError, "is_batch_sharded_by_expert=True"):
        layer.sparse_matmul(inputs, logits, None, w0, w1, wo, None, None, None)

  def test_routed_bias_updates_match_r0(self):
    """Verifies routed_bias_update_rate > 0 emits logical expert bias updates identical to R=0."""
    inputs, logits, w0, w1, wo, cotangent = self._sample_tensors(seed=7)
    logits = logits.at[:, :, 0].add(8.0).at[:, :, 1].add(7.0)
    ds_kw = {
        "decoder_block": "deepseek",
        "routed_score_func": "sigmoid",
        "routed_scaling_factor": 1.0,
        "n_routing_groups": -1,
        "topk_routing_group": -1,
        "routed_bias": True,
        "routed_bias_update_rate": 1e-3,
    }

    def run_arm(replicas):
      layer = self._make_layer(expert_replicas_per_device=replicas, expert_replica_max_send=2, **ds_kw)
      cap = {}
      with self._cpu_ep_runtime(layer, cotangent=cotangent, captured=cap):
        out, _, bias = layer.sparse_matmul(inputs, logits, logits, w0, w1, wo, None, None, None)
      return out, bias, cap

    out_ref, bias_ref, cap_base = run_arm(0)
    out_rep, bias_rep, cap_rep = run_arm(1)
    self.assertIsNotNone(bias_ref)
    self.assertGreater(int(np.asarray(cap_rep["local_group_sizes"])[1, -1]), 0)
    np.testing.assert_allclose(np.asarray(bias_rep), np.asarray(bias_ref), rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(np.asarray(out_rep), np.asarray(out_ref), rtol=1e-5, atol=1e-5)
    for g_rep, g_ref in zip(cap_rep["grads"], cap_base["grads"]):
      np.testing.assert_allclose(np.asarray(g_rep), np.asarray(g_ref), rtol=1e-5, atol=1e-5)

  def test_remat_and_multi_branch_trace_parity_with_r0(self):
    """Verifies RouteMetadata.replica_plan PyTree flattening and remat + lax.cond parity vs R=0."""
    plan = mrp.compute_plan_iter(jnp.asarray([[20, 2, 1, 1], [10, 1, 1, 1]], jnp.int32), 2, 1, 1)
    rm = moe.RouteMetadata(
        0, jnp.arange(4, dtype=jnp.int32), jnp.asarray([12, 12], jnp.int32), jnp.ones((2, 2), jnp.int32), plan
    )
    leaves, treedef = jax.tree_util.tree_flatten(rm)
    self.assertLen(leaves, 9)
    rt = jax.jit(lambda f, m: jax.lax.cond(f, lambda z: z, lambda z: z, m))(
        jnp.asarray(True), jax.tree_util.tree_unflatten(treedef, leaves)
    )
    np.testing.assert_array_equal(np.asarray(rt.replica_plan.route_table), np.asarray(plan.route_table))

    inputs, logits, w0, w1, wo, cotangent = self._sample_tensors(seed=19)
    forced_a = jnp.array(
        [
            [[0, 1], [0, 1], [0, 1], [0, 2]],
            [[0, 1], [0, 1], [0, 1], [0, 3]],
            [[0, 1], [0, 1], [0, 1], [0, 2]],
            [[0, 1], [0, 1], [0, 1], [2, 3]],
        ],
        dtype=jnp.int32,
    )
    alt_forced = jnp.array([[[2, 3], [2, 3], [2, 3], [0, 2]], [[2, 3], [2, 3], [2, 3], [1, 3]]], dtype=jnp.int32)

    def wrap_remat_and_cond(fn, s_args):
      @jax.checkpoint
      def ckpt_shard(x_, g_, w0_, w1_, wo_, forced_main):
        return jax.lax.cond(
            jnp.bool_(True),
            lambda _: fn(x_, g_, s_args[2], w0_, w1_, wo_, *s_args[6:11], forced_main, *s_args[12:]),
            lambda _: fn(x_, g_, s_args[2], w0_, w1_, wo_, *s_args[6:11], alt_forced, *s_args[12:]),
            operand=None,
        )

      return ckpt_shard(s_args[0], s_args[1], s_args[3], s_args[4], s_args[5], s_args[11])

    def run_arm(replicas):
      layer = self._make_layer(expert_replicas_per_device=replicas, expert_replica_max_send=2)
      cap = {}
      with self._cpu_ep_runtime(layer, cotangent=cotangent, captured=cap, wrap_shard_fn=wrap_remat_and_cond):
        out, _, _ = layer.sparse_matmul(
            inputs, logits, None, w0, w1, wo, None, None, None, forced_routed_experts=forced_a
        )
      return out, cap["grads"]

    out_ref, grads_ref = run_arm(0)
    out_rep, grads_rep = run_arm(1)
    np.testing.assert_allclose(np.asarray(out_rep), np.asarray(out_ref), rtol=1e-5, atol=1e-5)
    for g_rep, g_ref in zip(grads_rep, grads_ref):
      np.testing.assert_allclose(np.asarray(g_rep), np.asarray(g_ref), rtol=1e-5, atol=1e-5)

  def test_token_mask_padded_rows_excluded_from_planner_and_replica_slots(self):
    """Verifies token_mask padded tokens add 0 to planner counts, avoid replica slots, and match R=0."""
    inputs, base_logits, w0, w1, wo, cotangent = self._sample_tensors(seed=101)
    # Shard 0 (rows 0..1) has 2 valid tokens routing to (2, 0) plus 6 padded tokens whose round-robin
    # dummy_indices include hot expert 2; shard 1 (rows 2..3) has 7 valid tokens routing to (2, 3) + 1 pad.
    token_mask_mixed = jnp.array(
        [
            [True, True, False, False],
            [False, False, False, False],
            [True, True, True, True],
            [True, True, True, False],
        ],
        dtype=jnp.bool_,
    )
    logits_mixed = (
        base_logits.at[:2, :, 2]
        .set(12.0)
        .at[:2, :, 0]
        .set(9.0)
        .at[:2, :, 1]
        .set(-8.0)
        .at[:2, :, 3]
        .set(-8.0)
        .at[2:, :, 2]
        .set(12.0)
        .at[2:, :, 3]
        .set(9.0)
        .at[2:, :, 0]
        .set(-8.0)
        .at[2:, :, 1]
        .set(-8.0)
    )
    # Also test a tail-padded batch where shard 1 holds 0 valid tokens while shard 0 routes to shard 1's (2, 3).
    token_mask_tail = jnp.array(
        [[True, True, True, True], [True, True, True, True], [False, False, False, False], [False, False, False, False]],
        dtype=jnp.bool_,
    )
    logits_tail = base_logits.at[:2, :, 2].set(12.0).at[:2, :, 3].set(9.0).at[:2, :, :2].set(-8.0)

    orig_compute_plan = mrp.compute_plan_iter

    def check_case(logits, token_mask, expected_counts, expected_rep_gs):
      # Poison padded inputs with large non-zero values to verify they never leak into outputs or grads.
      padded_inputs = jnp.where(token_mask[..., None], inputs, jnp.float32(500.0))
      seen_counts = []

      def spy_plan(counts_src, num_ep, num_replicas, max_send):
        jax.debug.callback(lambda c: seen_counts.append(np.asarray(c)), counts_src)
        return orig_compute_plan(counts_src, num_ep, num_replicas, max_send)

      def run_arm(replicas):
        layer = self._make_layer(
            decoder_block="deepseek",
            expert_replicas_per_device=replicas,
            expert_replica_max_send=2,
            load_balance_loss_weight=0.01,
            routed_bias=True,
            routed_bias_update_rate=1e-3,
        )
        cap = {}
        ctx = (
            mock.patch.object(mrp, "compute_plan_iter", side_effect=spy_plan)
            if replicas > 0
            else contextlib.nullcontext()
        )
        with ctx, self._cpu_ep_runtime(layer, cotangent=cotangent, captured=cap):
          out, lb_loss, bias = layer.sparse_matmul(
              padded_inputs, logits, None, w0, w1, wo, None, None, None, token_mask=token_mask
          )
        return out, lb_loss, bias, cap

      out_ref, lb_ref, bias_ref, cap_ref = run_arm(0)
      out_rep, lb_rep, bias_rep, cap_rep = run_arm(1)

      # 1. Planner [EP, E] counts exclude all token_mask=False padded tokens (exact 0s on tail-padded shard).
      self.assertNotEmpty(seen_counts)
      for shard_counts in seen_counts:
        np.testing.assert_array_equal(shard_counts, np.array(expected_counts, dtype=np.int32))

      # 2. Replica slots [L, L+R) hold ONLY the planned valid tokens (zero dummy padded tokens).
      local_gs = np.asarray(cap_rep["local_group_sizes"])
      np.testing.assert_array_equal(local_gs[:, 2], np.array(expected_rep_gs, dtype=np.int32))

      # 3. Forward output, masked aux loss, routed-bias update, and all 5 gradients match R=0; padded positions are 0.
      pad_mask_np = ~np.asarray(token_mask)
      np.testing.assert_array_equal(np.asarray(out_rep)[pad_mask_np], 0.0)
      np.testing.assert_allclose(np.asarray(out_rep), np.asarray(out_ref), rtol=1e-5, atol=1e-5)
      np.testing.assert_allclose(np.asarray(lb_rep), np.asarray(lb_ref), rtol=1e-6, atol=1e-6)
      np.testing.assert_allclose(np.asarray(bias_rep), np.asarray(bias_ref), rtol=1e-6, atol=1e-6)
      dx_rep, dlogits_rep = np.asarray(cap_rep["grads"][0]), np.asarray(cap_rep["grads"][1])
      np.testing.assert_array_equal(dx_rep[pad_mask_np], 0.0)
      np.testing.assert_array_equal(dlogits_rep[pad_mask_np], 0.0)
      for name, g_rep, g_ref in zip(("dx", "dlogits", "dw0", "dw1", "dwo"), cap_rep["grads"], cap_ref["grads"]):
        np.testing.assert_allclose(np.asarray(g_rep), np.asarray(g_ref), rtol=1e-5, atol=1e-5, err_msg=name)

    for case_name, logits_c, mask_c, exp_counts, exp_rep_gs in (
        ("mixed_pad_with_dummy_hitting_hot_expert", logits_mixed, token_mask_mixed, [[2, 0, 2, 0], [0, 0, 7, 7]], [2, 0]),
        ("tail_shard_all_padded", logits_tail, token_mask_tail, [[0, 0, 8, 8], [0, 0, 0, 0]], [8, 0]),
    ):
      with self.subTest(case=case_name):
        check_case(logits_c, mask_c, exp_counts, exp_rep_gs)


@pytest.mark.tpu_only
class PlannerDrivenReplicaWeightsTpuTest(parameterized.TestCase):
  """Runs `compute_plan_iter` + `extend_with_replicas` under `jax.shard_map` with real TPU `ragged_all_to_all`."""

  @parameterized.named_parameters(
      ("r1_maxsend1_f32", 1, 1, jnp.float32, False),
      ("r2_maxsend2_f32", 2, 2, jnp.float32, False),
      ("r3_maxsend4_f32", 3, 4, jnp.float32, False),
      ("r2_maxsend3_bf16", 2, 3, jnp.bfloat16, False),
      ("r2_maxsend2_tuple_axis_f32", 2, 2, jnp.float32, True),
      ("r2_maxsend3_tuple_axis_bf16", 2, 3, jnp.bfloat16, True),
  )
  def test_compute_plan_iter_and_real_ragged_all_to_all_match_reference(
      self, num_replicas, max_send, compute_dtype, use_tuple_axis
  ):
    """Checks forward and backward parity of planner-generated plans on 1D and tuple-axis TPU meshes."""
    devs = jax.devices()
    if len(devs) < 2:
      self.skipTest(f"compute_plan_iter requires >= 2 TPU devices, got {len(devs)}.")
    if use_tuple_axis and (len(devs) < 4 or len(devs) % 2 != 0):
      self.skipTest(f"tuple-axis mesh requires an even >= 4 TPU device count, got {len(devs)}.")
    self.assertIsNot(jax.lax.ragged_all_to_all, moe_replica_test_utils.emulated_ragged_all_to_all)
    num_ep = len(devs)
    local = 4
    num_experts = num_ep * local
    rng = np.random.default_rng(100 + num_replicas * 10 + max_send + int(use_tuple_axis))
    counts = rng.integers(1, 5, size=(num_ep, num_experts), dtype=np.int32)
    counts[:, :local] += 80
    if num_ep >= 4:
      counts[:, local : 2 * local] += 50

    plan = mrp.compute_plan_iter(jnp.asarray(counts), num_ep, num_replicas, max_send)
    self.assertGreater(int((np.asarray(plan.rep_home) >= 0).sum()), 0)

    w_np = rng.standard_normal((num_ep, local, 16, 128)).astype(np.float32)
    g_np = rng.standard_normal((num_ep, local + num_replicas, 16, 128)).astype(np.float32)
    if use_tuple_axis:
      mesh = Mesh(np.asarray(devs).reshape(2, num_ep // 2), ("context", "expert"))
      ep_axis = ("context", "expert")
    else:
      mesh = Mesh(np.asarray(devs), ("expert",))
      ep_axis = "expert"
    ep_spec = P(ep_axis)
    counts_sharded = jax.device_put(jnp.asarray(counts), jax.sharding.NamedSharding(mesh, ep_spec))
    w_sharded = jax.device_put(jnp.asarray(w_np), jax.sharding.NamedSharding(mesh, ep_spec))
    g_sharded = jax.device_put(jnp.asarray(g_np, dtype=compute_dtype), jax.sharding.NamedSharding(mesh, ep_spec))

    @jax.jit
    @functools.partial(
        jax.shard_map,
        mesh=mesh,
        in_specs=(ep_spec, ep_spec, ep_spec),
        out_specs=(ep_spec, ep_spec, ep_spec),
    )
    def step(counts_shard, w_shard, g_shard):
      counts_src = jax.lax.all_gather(counts_shard[0], axis_name=ep_axis)
      in_shard_plan = mrp.compute_plan_iter(counts_src, num_ep, num_replicas, max_send)
      me = jax.lax.axis_index(ep_axis)
      out_local, vjp_fn = jax.vjp(
          lambda w: mrw.extend_with_replicas(w, in_shard_plan, ep_axis, num_ep, compute_dtype),
          w_shard[0],
      )
      (dw_local,) = vjp_fn(g_shard[0])
      return out_local[None], dw_local[None], in_shard_plan.route_table[me][None]

    out, dw, shard_routes = step(counts_sharded, w_sharded, g_sharded)
    np.testing.assert_array_equal(np.asarray(shard_routes), np.asarray(plan.route_table))
    self.assertEqual(out.dtype, compute_dtype)
    self.assertEqual(dw.dtype, jnp.float32)

    w_ref = np.asarray(jnp.asarray(w_np, dtype=compute_dtype), dtype=np.float32)
    g_ref = np.asarray(jnp.asarray(g_np, dtype=compute_dtype), dtype=np.float32)
    reps_ref, dw_rep_ref = moe_replica_test_utils.replica_reference(w_ref, g_ref[:, local:], plan)
    np.testing.assert_array_equal(np.asarray(out, dtype=np.float32), np.concatenate([w_ref, reps_ref], axis=1))
    tol = 1e-2 if compute_dtype == jnp.bfloat16 else 1e-5
    np.testing.assert_allclose(np.asarray(dw), g_ref[:, :local] + dw_rep_ref, rtol=tol, atol=tol)

  @parameterized.named_parameters(
      ("e32_tk17_masked", 4, 32, 1, 1, 17, True),
      ("e128_tk1000_masked", 8, 128, 2, 2, 1000, True),
      ("e256_tk32768", 16, 256, 2, 4, 32768, False),
      ("e512_tk32768", 32, 512, 4, 4, 32768, False),
  )
  def test_map_logical_to_physical_compiles_without_token_gather_tpu(
      self, num_ep, num_experts, num_replicas, max_send, tk, use_mask
  ):
    """Verifies Pallas VMEM LUT matches `[EP, E]` LUT bitwise and eliminates HBM `gather_fusion` on TPU."""
    devs = jax.devices()
    if len(devs) < 4:
      self.skipTest(f"Requires 4 TPU devices, got {len(devs)}.")
    local = num_experts // num_ep
    rng = np.random.default_rng(7 + num_ep + num_experts + tk)
    counts = rng.integers(0, 10, size=(num_ep, num_experts), dtype=np.int32)
    counts[:, :local] += 400
    counts[:, local : 2 * local] += 250
    plan = mrp.compute_plan_iter(jnp.asarray(counts), num_ep, num_replicas, max_send)
    flat_logical = jnp.asarray(rng.integers(0, num_experts, size=(tk,), dtype=np.int32))
    valid_mask = None
    if use_mask:
      valid_mask = jnp.asarray(rng.random(tk) > 0.2)
      raw = np.asarray(flat_logical).copy()
      masked_idx = np.flatnonzero(~np.asarray(valid_mask))
      if masked_idx.size > 0:
        raw[masked_idx[::2]] = -1
        raw[masked_idx[1::2]] = num_experts + 5
      flat_logical = jnp.asarray(raw, dtype=jnp.int32)
    shard_id = jnp.int32(3)

    ref_fn = jax.jit(lambda p, sid, fl: p.route_table[sid][jnp.clip(fl, 0, num_experts - 1)])
    opt_fn = jax.jit(lambda p, sid, fl, vm: mrp.map_logical_to_physical(p, sid, fl, num_experts, valid_mask=vm))

    ref_compiled = ref_fn.lower(plan, shard_id, flat_logical).compile()
    opt_compiled = opt_fn.lower(plan, shard_id, flat_logical, valid_mask).compile()

    opt_hlo = opt_compiled.as_text()
    self.assertIn("tpu_custom_call", opt_hlo)
    opt_token_gathers = [l for l in opt_hlo.splitlines() if ("gather" in l and f"s32[{tk}]" in l)]
    self.assertEmpty(opt_token_gathers, f"Unexpected token gather in compiled TPU HLO: {opt_token_gathers}")

    for s in range(num_ep):
      sid = jnp.int32(s)
      got = np.asarray(opt_compiled(plan, sid, flat_logical, valid_mask))
      ref = np.asarray(ref_compiled(plan, sid, flat_logical))
      if valid_mask is not None:
        home = (np.asarray(flat_logical) // local) * plan.num_slots + (np.asarray(flat_logical) % local)
        ref = np.where(np.asarray(valid_mask), ref, home)
      np.testing.assert_array_equal(got, ref)


  def test_map_logical_to_physical_shard_map_check_vma(self):
    """Verifies `map_logical_to_physical` traces and matches reference inside `shard_map(check_vma=True)`."""
    devs = jax.devices()
    if len(devs) < 4:
      self.skipTest(f"Requires 4 devices, got {len(devs)}.")
    num_ep, num_experts, num_replicas, max_send, tk = 4, 32, 1, 1, 64
    rng = np.random.default_rng(42)
    counts = rng.integers(0, 10, size=(num_ep, num_experts), dtype=np.int32)
    counts[:, : num_experts // num_ep] += 200
    plan = mrp.compute_plan_iter(jnp.asarray(counts), num_ep, num_replicas, max_send)
    flat_logical = jnp.asarray(rng.integers(0, num_experts, size=(num_ep, tk), dtype=np.int32))
    mesh = jax.sharding.Mesh(np.array(devs[:num_ep]), ("ep",))

    @jax.jit
    def run(fl):
      def _body(fl_local):
        ep_id = jax.lax.axis_index("ep")
        return mrp.map_logical_to_physical(plan, ep_id, fl_local[0], num_experts)[None, :]

      return jax.shard_map(
          _body,
          mesh=mesh,
          in_specs=jax.sharding.PartitionSpec("ep", None),
          out_specs=jax.sharding.PartitionSpec("ep", None),
          check_vma=True,
      )(fl)

    got = np.asarray(run(flat_logical))
    expected = np.stack([np.asarray(plan.route_table[e])[np.asarray(flat_logical[e])] for e in range(num_ep)])
    np.testing.assert_array_equal(got, expected)

if __name__ == "__main__":
  absltest.main()
