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

"""Multi-device CPU parity and unit tests for ragged all-to-all batch-split MoE."""

from __future__ import annotations

import types
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
from flax import nnx
from flax.linen import partitioning as nn_partitioning
import jax
import jax.numpy as jnp
import numpy as np
import pytest
import qwix

from maxtext.common.common_types import MODEL_MODE_TRAIN
from maxtext.configs import pyconfig
from maxtext.kernels import sort_activations
from maxtext.layers import batch_split
from maxtext.layers import batch_split_ragged
from maxtext.layers import fsdp_prefetch
from maxtext.layers import moe as moe_lib
from maxtext.layers.initializers import nd_dense_init
from maxtext.utils import maxtext_utils
from maxtext.utils import sharding
from tests.utils import cpu_ragged_all_to_all
from tests.utils.test_helpers import get_test_config_path

cpu_ragged_all_to_all.register_cpu_ragged_all_to_all()


def _make_dsv3_moe_config(**overrides):
  """Builds a tiny DeepSeek-V3 config suitable for 4+ device CPU ragged MoE tests."""
  defaults = {
      "model_name": "deepseek3-671b",
      "decoder_block": "deepseek",
      "override_model_config": True,
      "run_name": "moe_batch_split_ragged_test",
      "base_emb_dim": 16,
      "base_mlp_dim": 16,
      "base_moe_mlp_dim": 16,
      "vocab_size": 32,
      "num_experts": 4,
      "num_experts_per_tok": 2,
      "n_routing_groups": 2,
      "topk_routing_group": 1,
      "max_target_length": 4,
      "per_device_batch_size": 1.0,
      "ici_data_parallelism": -1,
      "ici_fsdp_parallelism": 2,
      "ici_expert_parallelism": 2,
      "ici_tensor_parallelism": 1,
      "sparse_matmul": True,
      "use_ring_of_experts": False,
      "use_ragged_sort": False,
      "use_custom_sort_vjp": True,
      "ragged_buffer_factor": -1.0,
      "megablox": False,
      "use_tokamax_gmm": False,
      "use_gmm_v2": False,
      "dtype": "float32",
      "weight_dtype": "float32",
      "matmul_precision": "highest",
      "float32_gate_logits": True,
      "mlp_bias": False,
      "load_balance_loss_weight": 0.01,
      "moe_use_megatron_seq_aux_loss": False,
      "routed_bias": True,
      "routed_bias_update_rate": 1e-3,
      "routed_score_func": "sigmoid",
      "enable_batch_split": True,
      "shard_mode": "explicit",
      "skip_jax_distributed_system": True,
  }
  defaults.update(overrides)
  args = ["", get_test_config_path()]
  for k, v in defaults.items():
    args.append(f"{k}={v}")
  return pyconfig.initialize(args)


def _clone_cfg(cfg, **overrides):
  """Returns a mutable namespace copy of a MaxText `HyperParameters` object."""
  flat = dict(object.__getattribute__(cfg, "_flat_config"))
  flat.update(overrides)
  return types.SimpleNamespace(**flat)


def _create_sharded_moe_and_inputs(cfg, *, bias_skew: bool = False):
  """Creates a sharded `RoutedMoE` instance, input activations, and loss weights."""
  mesh = maxtext_utils.get_mesh_from_config(cfg)
  with nn_partitioning.axis_rules(cfg.logical_axis_rules), jax.set_mesh(mesh):
    moe_mod = moe_lib.RoutedMoE(
        config=cfg,
        num_experts=cfg.num_experts,
        num_experts_per_tok=cfg.num_experts_per_tok,
        mesh=mesh,
        kernel_init=nd_dense_init(1.0, "fan_in", "truncated_normal"),
        kernel_axes=("embed", "mlp"),
        intermediate_dim=cfg.moe_mlp_dim,
        rngs=nnx.Rngs(params=0, dropout=1),
        dtype=cfg.dtype,
        weight_dtype=cfg.weight_dtype,
    )
    if cfg.mlp_bias:
      rng_bias = np.random.default_rng(7)
      for attr in ("wi_0_bias", "wi_1_bias", "wo_bias"):
        param = getattr(moe_mod, attr, None)
        if param is not None:
          param.value = jnp.asarray(rng_bias.normal(0.0, 0.2, size=param[...].shape), dtype=cfg.dtype)
    if bias_skew and getattr(moe_mod, "gate", None) is not None and getattr(moe_mod.gate, "bias", None) is not None:
      # Strongly prefer expert 0 on every token so capped ragged_buffer_factor > 0 overflows shard 0.
      skew = np.full((cfg.num_experts,), -10.0, dtype=np.float32)
      skew[0] = 20.0
      moe_mod.gate.bias.value = jnp.asarray(skew, dtype=moe_mod.gate.bias[...].dtype)

    graphdef, params, rest = nnx.split(moe_mod, nnx.Param, ...)
    params = jax.tree.map(jax.device_put, params, sharding.nnx_construct_named_sharding(params, mesh))
    rest = jax.tree.map(jax.device_put, rest, sharding.nnx_construct_named_sharding(rest, mesh))
    moe_mod = nnx.merge(graphdef, params, rest)

    rng = np.random.default_rng(42)
    act_shape = (int(cfg.global_batch_size_to_train_on), cfg.max_target_length, cfg.emb_dim)
    x_np = rng.normal(0.0, 0.5, size=act_shape).astype(np.float32)
    w_loss_np = rng.normal(0.0, 0.5, size=act_shape).astype(np.float32)
    act_pspec = sharding.logical_to_mesh_axes(
        ("activation_batch", "activation_norm_length", None), mesh, cfg.logical_axis_rules
    )
    act_sharding = jax.sharding.NamedSharding(mesh, act_pspec)
    x = jax.device_put(jnp.asarray(x_np, dtype=cfg.dtype), act_sharding)
    loss_weights = jax.device_put(jnp.asarray(w_loss_np, dtype=cfg.dtype), act_sharding)
  return mesh, moe_mod, x, loss_weights


def _make_batch_split_runner(moe_mod):
  """Builds a differentiable forward runner chaining `route -> dispatch -> experts -> combine`."""
  graphdef, params, rest = nnx.split(moe_mod, nnx.Param, ...)
  # Dispatch and combine are weight-free; merge with concrete dummy params for explicit custom VJP calls.
  weightless_moe = nnx.merge(graphdef, params, rest)

  @jax.custom_vjp
  def _dispatch_vjp(moe_in, route_in):
    return weightless_moe.batch_split_dispatch(moe_in, route_in)

  def _dispatch_fwd(moe_in, route_in):
    x_val_ag, x_scale_ag, route_ag = weightless_moe.batch_split_dispatch(moe_in, route_in)
    return (x_val_ag, x_scale_ag, route_ag), (moe_in, route_in, route_ag)

  def _dispatch_bwd(res, g_out):
    moe_in, route_in, route_ag = res
    g_x_val_ag, _, g_route_ag = g_out
    has_dens = route_ag[1] is not None
    g_route_ag_diff = (g_route_ag[0], g_route_ag[1]) if has_dens else (g_route_ag[0],)
    g_moe_in, g_route_in_diff = weightless_moe.batch_split_dispatch_bwd(
        moe_in, route_in, g_x_val_ag, g_route_ag_diff, route_ag=route_ag
    )
    if has_dens:
      g_w, g_dens = g_route_in_diff
    else:
      (g_w,) = g_route_in_diff
      g_dens = None
    return g_moe_in, (g_w, None, g_dens, None)

  _dispatch_vjp.defvjp(_dispatch_fwd, _dispatch_bwd)

  @jax.custom_vjp
  def _combine_vjp(y_part, moe_in, route_ag):
    return weightless_moe.batch_split_combine(y_part, moe_in, route_ag=route_ag)

  def _combine_fwd(y_part, moe_in, route_ag):
    out = weightless_moe.batch_split_combine(y_part, moe_in, route_ag=route_ag)
    return out, (moe_in, route_ag)

  def _combine_bwd(res, g_out):
    moe_in, route_ag = res
    g_y_part = weightless_moe.batch_split_combine_bwd(g_out, moe_in, route_ag=route_ag)
    zeros_route_ag = jax.tree.map(
        lambda a: jnp.zeros_like(a) if hasattr(a, "dtype") and jnp.issubdtype(a.dtype, jnp.inexact) else None,
        route_ag,
    )
    return g_y_part, jnp.zeros_like(moe_in), zeros_route_ag

  _combine_vjp.defvjp(_combine_fwd, _combine_bwd)

  def _run(cur_params, inputs, token_mask=None):
    cur_moe = nnx.merge(graphdef, cur_params, rest)
    moe_in, route_in, seq_lb_loss = cur_moe.batch_split_route(inputs, token_mask=token_mask)
    x_val_ag, x_scale_ag, route_ag = _dispatch_vjp(moe_in, route_in)
    y_part, exp_lb_loss, aux = cur_moe.batch_split_experts(moe_in, x_val_ag, x_scale_ag, route_ag)
    out = _combine_vjp(y_part, moe_in, route_ag)
    lb_loss = seq_lb_loss if seq_lb_loss is not None else exp_lb_loss
    bias_updates = cur_moe.batch_split_finalize_bias_updates(aux.counts)
    selected_experts = route_in[1]
    return out, lb_loss, bias_updates, aux.counts, aux.has_overflow, selected_experts

  return _run


class MoeBatchSplitRaggedTest(parameterized.TestCase):
  """Parity and unit contract tests for ragged all-to-all in `RoutedMoE`."""

  def setUp(self):
    super().setUp()
    if jax.device_count() < 4:
      self.skipTest(f"Requires >= 4 CPU devices, found {jax.device_count()}.")

  @parameterized.named_parameters(
      {
          "testcase_name": "ep2_dropless_no_bias",
          "ep": 2,
          "num_experts": 4,
          "n_groups": 2,
          "topk_groups": 1,
          "mlp_bias": False,
      },
      {
          "testcase_name": "ep2_dropless_with_bias",
          "ep": 2,
          "num_experts": 4,
          "n_groups": 2,
          "topk_groups": 1,
          "mlp_bias": True,
      },
      {
          "testcase_name": "ep4_dropless_with_bias",
          "ep": 4,
          "num_experts": 8,
          "n_groups": 4,
          "topk_groups": 2,
          "mlp_bias": True,
      },
      {
          "testcase_name": "ep2_megatron_seq_aux_loss",
          "ep": 2,
          "num_experts": 4,
          "n_groups": 2,
          "topk_groups": 1,
          "mlp_bias": True,
          "use_megatron": True,
      },
      {
          "testcase_name": "ep2_capped_no_overflow",
          "ep": 2,
          "num_experts": 4,
          "n_groups": 2,
          "topk_groups": 1,
          "mlp_bias": False,
          "rbf": 1.5,
      },
      {
          "testcase_name": "ep2_capped_with_overflow",
          "ep": 2,
          "num_experts": 4,
          "n_groups": 2,
          "topk_groups": 1,
          "mlp_bias": True,
          "rbf": 1.5,
          "bias_skew": True,
          "expect_overflow": True,
      },
      {
          "testcase_name": "ep2_dropless_token_mask_switch",
          "ep": 2,
          "num_experts": 4,
          "n_groups": 2,
          "topk_groups": 1,
          "mlp_bias": True,
          "use_token_mask": True,
      },
      {
          "testcase_name": "ep2_dropless_token_mask_megatron",
          "ep": 2,
          "num_experts": 4,
          "n_groups": 2,
          "topk_groups": 1,
          "mlp_bias": False,
          "use_megatron": True,
          "use_token_mask": True,
      },
  )
  def test_batch_split_ragged_forward_and_grad_parity(
      self,
      ep: int,
      num_experts: int,
      n_groups: int,
      topk_groups: int,
      mlp_bias: bool,
      use_megatron: bool = False,
      rbf: float = -1.0,
      bias_skew: bool = False,
      expect_overflow: bool = False,
      use_token_mask: bool = False,
  ):
    fsdp = 4 // ep
    cfg = _make_dsv3_moe_config(
        ici_data_parallelism=-1,
        ici_fsdp_parallelism=fsdp,
        ici_expert_parallelism=ep,
        num_experts=num_experts,
        n_routing_groups=n_groups,
        topk_routing_group=topk_groups,
        mlp_bias=mlp_bias,
        moe_use_megatron_seq_aux_loss=use_megatron,
        ragged_buffer_factor=rbf,
    )
    mesh, moe_mod, x, loss_weights = _create_sharded_moe_and_inputs(cfg, bias_skew=bias_skew)

    token_mask = None
    if use_token_mask:
      mask_np = np.ones(x.shape[:2], dtype=bool)
      mask_np[0, -3:] = False
      mask_np[-1, :] = False  # Full-padded row to test masked Switch/Megatron reduction.
      mask_pspec = sharding.logical_to_mesh_axes(
          ("activation_batch", "activation_norm_length"), mesh, cfg.logical_axis_rules
      )
      token_mask = jax.device_put(jnp.asarray(mask_np), jax.sharding.NamedSharding(mesh, mask_pspec))

    graphdef, params, rest = nnx.split(moe_mod, nnx.Param, ...)
    bs_run = _make_batch_split_runner(moe_mod)

    with nn_partitioning.axis_rules(cfg.logical_axis_rules), jax.set_mesh(mesh):

      @jax.jit
      def eval_ref_fwd(cur_params, inputs, mask):
        m = nnx.merge(graphdef, cur_params, rest)
        out, lb_loss, bias_updates = m(inputs, token_mask=mask, model_mode=MODEL_MODE_TRAIN)
        _, state = nnx.split(m)
        intermediates = state.filter(nnx.Intermediate)
        overflow = jax.tree.leaves(intermediates.get("moe_has_overflow", jnp.zeros((1,), dtype=jnp.bool_)))
        return out, lb_loss, bias_updates, jnp.any(jnp.stack([jnp.any(o) for o in overflow]))

      @jax.jit
      def eval_bs_fwd(cur_params, inputs, mask):
        out, lb_loss, bias_updates, counts, has_overflow, sel = bs_run(cur_params, inputs, mask)
        expected_counts = moe_lib.calculate_expert_counts(sel, cfg.num_experts, token_mask=mask)
        return out, lb_loss, bias_updates, counts, expected_counts, jnp.any(has_overflow)

      def ref_loss_fn(inputs, cur_params, mask):
        m = nnx.merge(graphdef, cur_params, rest)
        out, lb_loss, _ = m(inputs, token_mask=mask, model_mode=MODEL_MODE_TRAIN)
        loss = jnp.sum(out * loss_weights)
        if lb_loss is not None:
          loss = loss + lb_loss
        return loss

      def bs_loss_fn(inputs, cur_params, mask):
        out, lb_loss, *_ = bs_run(cur_params, inputs, mask)
        loss = jnp.sum(out * loss_weights)
        if lb_loss is not None:
          loss = loss + lb_loss
        return loss

      ref_val_grad = jax.jit(jax.value_and_grad(ref_loss_fn, argnums=(0, 1)))
      bs_val_grad = jax.jit(jax.value_and_grad(bs_loss_fn, argnums=(0, 1)))

      ref_out, ref_lb, ref_bu, ref_ov = eval_ref_fwd(params, x, token_mask)
      bs_out, bs_lb, bs_bu, bs_counts, expected_counts, bs_ov = eval_bs_fwd(params, x, token_mask)

      np.testing.assert_allclose(np.asarray(bs_out), np.asarray(ref_out), rtol=1e-4, atol=1e-4)
      if ref_lb is not None or bs_lb is not None:
        self.assertIsNotNone(ref_lb)
        self.assertIsNotNone(bs_lb)
        np.testing.assert_allclose(np.asarray(bs_lb), np.asarray(ref_lb), rtol=1e-5, atol=1e-5)
      np.testing.assert_array_equal(np.asarray(bs_counts), np.asarray(expected_counts))
      np.testing.assert_allclose(np.asarray(bs_bu), np.asarray(ref_bu), rtol=1e-6, atol=1e-6)
      self.assertEqual(bool(bs_ov), expect_overflow)
      self.assertEqual(bool(bs_ov), bool(ref_ov))

      ref_loss, (ref_dx, ref_dp) = ref_val_grad(x, params, token_mask)
      bs_loss, (bs_dx, bs_dp) = bs_val_grad(x, params, token_mask)

      np.testing.assert_allclose(np.asarray(bs_loss), np.asarray(ref_loss), rtol=1e-4, atol=1e-4)
      np.testing.assert_allclose(np.asarray(bs_dx), np.asarray(ref_dx), rtol=1e-4, atol=1e-4)
      for (path, ref_g), (_, bs_g) in zip(
          jax.tree_util.tree_flatten_with_path(ref_dp)[0],
          jax.tree_util.tree_flatten_with_path(bs_dp)[0],
          strict=True,
      ):
        np.testing.assert_allclose(
            np.asarray(bs_g),
            np.asarray(ref_g),
            rtol=1e-4,
            atol=1e-4,
            err_msg=f"Gradient mismatch on param {path}",
        )

  def test_ragged_requires_route_ag_and_roe_ignores_route_ag(self):
    cfg = _make_dsv3_moe_config(use_ring_of_experts=False)
    mesh, moe_mod, x, _ = _create_sharded_moe_and_inputs(cfg)
    graphdef, params, rest = nnx.split(moe_mod, nnx.Param, ...)
    with nn_partitioning.axis_rules(cfg.logical_axis_rules), jax.set_mesh(mesh):

      @jax.jit
      def _ragged_fwd(p, x_in):
        m = nnx.merge(graphdef, p, rest)
        m_in, r_in, _ = m.batch_split_route(x_in)
        xv, xs, r_ag = m.batch_split_dispatch(m_in, r_in)
        yp, _, _ = m.batch_split_experts(m_in, xv, xs, r_ag)
        return m_in, r_in, xv, r_ag, yp

      moe_in, route_in, x_val_ag, route_ag, y_part = _ragged_fwd(params, x)

      with self.assertRaises(ValueError):
        moe_mod.batch_split_dispatch_bwd(moe_in, route_in, x_val_ag, (route_ag[0],))
      with self.assertRaises(ValueError):
        moe_mod.batch_split_combine(y_part, moe_in)
      with self.assertRaises(ValueError):
        moe_mod.batch_split_combine_bwd(x, moe_in)

    # In RoE mode, passing route_ag=None (or an ignored placeholder) succeeds cleanly.
    cfg_roe = _make_dsv3_moe_config(use_ring_of_experts=True, moe_topk_before_ep_all_gather=True)
    mesh_roe, moe_roe, x_roe, _ = _create_sharded_moe_and_inputs(cfg_roe)
    roe_gd, roe_params, roe_rest = nnx.split(moe_roe, nnx.Param, ...)
    with nn_partitioning.axis_rules(cfg_roe.logical_axis_rules), jax.set_mesh(mesh_roe):

      @jax.jit
      def _roe_roundtrip(p, x_in):
        m = nnx.merge(roe_gd, p, roe_rest)
        m_in, r_in, _ = m.batch_split_route(x_in)
        xv, _, r_ag = m.batch_split_dispatch(m_in, r_in)
        yp, _, _ = m.batch_split_experts(m_in, xv, None, r_ag)
        c_out = m.batch_split_combine(yp, m_in, route_ag=None)
        cb_out = m.batch_split_combine_bwd(x_in, m_in, route_ag="ignored")
        db_out = m.batch_split_dispatch_bwd(m_in, r_in, xv, (r_ag[0], r_ag[2]), route_ag=None)
        return c_out, cb_out, db_out

      _roe_roundtrip(roe_params, x_roe)

  def test_sharded_routed_seq_with_switch_lb_loss_raises_in_ragged_mode(self):
    cfg = _make_dsv3_moe_config(
        ici_data_parallelism=-1,
        ici_fsdp_parallelism=1,
        ici_context_parallelism=2,
        ici_expert_parallelism=2,
        num_experts=4,
        n_routing_groups=2,
        topk_routing_group=1,
        use_ring_of_experts=False,
        moe_use_megatron_seq_aux_loss=False,
        load_balance_loss_weight=0.01,
        use_custom_sort_vjp=False,
    )
    mesh = maxtext_utils.get_mesh_from_config(cfg)
    rules = [
        ("activation_norm_length_routed", "context") if rule and rule[0] == "activation_norm_length_routed" else rule
        for rule in cfg.logical_axis_rules
    ]
    if not any(rule and rule[0] == "activation_norm_length_routed" for rule in rules):
      rules.insert(0, ("activation_norm_length_routed", "context"))
    cfg_sharded_seq = _clone_cfg(cfg, logical_axis_rules=tuple(rules))
    with nn_partitioning.axis_rules(cfg_sharded_seq.logical_axis_rules), jax.set_mesh(mesh):
      moe_mod = moe_lib.RoutedMoE(
          config=cfg_sharded_seq,
          num_experts=cfg.num_experts,
          num_experts_per_tok=cfg.num_experts_per_tok,
          mesh=mesh,
          kernel_init=nd_dense_init(1.0, "fan_in", "truncated_normal"),
          kernel_axes=("embed", "mlp"),
          intermediate_dim=cfg.moe_mlp_dim,
          rngs=nnx.Rngs(params=0, dropout=1),
          dtype=cfg.dtype,
          weight_dtype=cfg.weight_dtype,
      )
      self.assertTrue(moe_mod._batch_split_use_ragged_a2a())  # pylint: disable=protected-access
      self.assertTrue(moe_mod._batch_split_topk_in_route())  # pylint: disable=protected-access
      self.assertTrue(moe_mod._batch_split_routed_seq_sharded())  # pylint: disable=protected-access
      x = jnp.ones((int(cfg.global_batch_size_to_train_on), cfg.max_target_length, cfg.emb_dim), dtype=cfg.dtype)
      with self.assertRaises(NotImplementedError):
        moe_mod.batch_split_route(x)

  def test_llama4_ragged_raises_and_can_accum_wgrad_requires_tpu(self):
    cfg = _make_dsv3_moe_config(
        use_ring_of_experts=False,
        use_tokamax_gmm=True,
        use_gmm_v2=True,
        hardware="cpu",
    )
    mesh, moe_mod, x, _ = _create_sharded_moe_and_inputs(cfg)
    self.assertFalse(moe_mod._batch_split_can_accum_wgrad())  # pylint: disable=protected-access
    moe_mod.config = _clone_cfg(cfg, hardware="gpu")
    self.assertFalse(moe_mod._batch_split_can_accum_wgrad())  # pylint: disable=protected-access
    moe_mod.config = _clone_cfg(cfg, hardware="tpu", decoder_block=moe_lib.ctypes.DecoderBlockType.LLAMA4)
    self.assertTrue(moe_mod._batch_split_can_accum_wgrad())  # pylint: disable=protected-access
    with nn_partitioning.axis_rules(cfg.logical_axis_rules), jax.set_mesh(mesh):
      with self.assertRaises(NotImplementedError):
        moe_mod.batch_split_route(x)

  def test_dropless_quantized_dispatch_stays_finite_under_nan_empty(self):
    """Dropless quantized dispatch stays finite under NaN `jax.lax.empty` for both `use_ragged_sort` settings."""

    def _nan_empty(shape, dtype=jnp.float32, out_sharding=None, **kwargs):
      del out_sharding, kwargs
      dt = jnp.dtype(dtype)
      if jnp.issubdtype(dt, jnp.integer):
        fill = -1 if jnp.issubdtype(dt, jnp.signedinteger) else jnp.iinfo(dt).max
        return jnp.full(shape, fill, dtype=dt)
      return jnp.full(shape, jnp.nan, dtype=dt)

    q_rule = qwix.QtRule(
        module_path=".*",
        weight_qtype=jnp.int8,
        weight_calibration_method="absmax",
        act_qtype=jnp.int8,
        act_calibration_method="absmax",
        bwd_qtype=jnp.int8,
        bwd_calibration_method="absmax",
        op_names=("gmm", "ragged_dot"),
    )
    losses = {}
    for use_ragged_sort in (True, False):
      cfg = _make_dsv3_moe_config(
          ici_fsdp_parallelism=2,
          ici_expert_parallelism=2,
          num_experts=4,
          num_experts_per_tok=2,
          n_routing_groups=2,
          topk_routing_group=1,
          use_ragged_sort=use_ragged_sort,
          ragged_buffer_factor=-1.0,
          use_qwix_quantization=True,
          quantization="fp8_full",
          quantize_router_proj=False,
          dtype="bfloat16",
          weight_dtype="bfloat16",
          shard_mode="explicit",
      )
      mesh, moe_mod, x, loss_weights = _create_sharded_moe_and_inputs(cfg)
      with nn_partitioning.axis_rules(cfg.logical_axis_rules), jax.set_mesh(mesh):
        q_mod = qwix.quantize_model(
            moe_mod,
            qwix.QtProvider([q_rule]),
            methods=("batch_split_experts",),
            skip_nnx_init=True,
        )
      runner = _make_batch_split_runner(q_mod)
      _, params, _ = nnx.split(q_mod, nnx.Param, ...)

      with (
          mock.patch("jax.lax.empty", side_effect=_nan_empty),
          nn_partitioning.axis_rules(cfg.logical_axis_rules),
          jax.set_mesh(mesh),
      ):

        def _loss_fn(p, x_in, _runner=runner, _lw=loss_weights):
          out, lb = _runner(p, x_in)[:2]
          return jnp.sum((out * _lw).astype(jnp.float32)) + (0.0 if lb is None else lb)

        val, (gp, gx) = jax.jit(jax.value_and_grad(_loss_fn, argnums=(0, 1)))(params, x)
        self.assertTrue(bool(jnp.isfinite(val)), f"use_ragged_sort={use_ragged_sort} non-finite loss: {val}")
        self.assertTrue(bool(jnp.all(jnp.isfinite(gx))), f"use_ragged_sort={use_ragged_sort} non-finite dx")
        for leaf in jax.tree_util.tree_leaves(gp):
          self.assertTrue(bool(jnp.all(jnp.isfinite(leaf))), f"use_ragged_sort={use_ragged_sort} non-finite param grad")
        losses[use_ragged_sort] = float(val)

    np.testing.assert_allclose(losses[True], losses[False], rtol=1e-5, atol=1e-5)

  # PR coverage: existing `test_batch_split_ragged_forward_and_grad_parity` + `batch_split_ragged_test.py`.
  @pytest.mark.scheduled_only
  @parameterized.named_parameters(("dense_sort", False), ("ragged_sort", True))
  def test_w_safe_masks_nan_tail_and_handles_zero_weights_with_mlp_bias(self, use_ragged_sort: bool):
    """NaN padding in `w_recv` and zero valid routing weights stay finite in fwd and bwd with `mlp_bias=True`."""
    cfg = _make_dsv3_moe_config(
        ici_fsdp_parallelism=2,
        ici_expert_parallelism=2,
        num_experts=4,
        num_experts_per_tok=2,
        n_routing_groups=2,
        topk_routing_group=1,
        use_ragged_sort=use_ragged_sort,
        ragged_buffer_factor=-1.0,
        mlp_bias=True,
        load_balance_loss_weight=0.0,
    )
    mesh, moe_mod, x, _ = _create_sharded_moe_and_inputs(cfg)
    graphdef, params, rest = nnx.split(moe_mod, nnx.Param, ...)
    with nn_partitioning.axis_rules(cfg.logical_axis_rules), jax.set_mesh(mesh):
      moe_in, route_in, _ = jax.jit(lambda p, xi: nnx.merge(graphdef, p, rest).batch_split_route(xi))(params, x)
      xv, xs, route_ag = jax.jit(lambda p, mi, ri: nnx.merge(graphdef, p, rest).batch_split_dispatch(mi, ri))(
          params, moe_in, route_in
      )
      w_recv, dens, sel, mask, meta = route_ag
      w_spec = jax.typeof(w_recv).sharding.spec
      ash_spec = jax.typeof(meta.all_shards_group_sizes).sharding.spec

      def _build_w(w_r, ash_r, *, tail_val: float, _w_spec=w_spec, _ash_spec=ash_spec, _mesh=mesh):
        def _fn(wl, al):
          kept = jnp.sum(al[0][:, jax.lax.axis_index("expert")])
          idx = jnp.arange(wl.shape[1], dtype=kept.dtype)
          valid = idx < kept
          w_zeroed = jnp.where(valid & (idx % 2 == 0), jnp.float32(0.0), wl[0])
          return jnp.where(valid, w_zeroed, jnp.float32(tail_val))[None]

        return jax.shard_map(_fn, mesh=_mesh, in_specs=(_w_spec, _ash_spec), out_specs=_w_spec)(w_r, ash_r)

      w_clean = jax.jit(lambda w_r, a_r: _build_w(w_r, a_r, tail_val=0.0))(w_recv, meta.all_shards_group_sizes)
      w_nan = jax.jit(lambda w_r, a_r: _build_w(w_r, a_r, tail_val=float("nan")))(w_recv, meta.all_shards_group_sizes)
      self.assertTrue(bool(jnp.any(jnp.isnan(w_nan))), "Expected at least one padded tail slot in w_recv.")

      yp_probe = jax.jit(lambda p: nnx.merge(graphdef, p, rest).batch_split_experts(moe_in, xv, xs, route_ag)[0])(params)
      yp_weight = jax.device_put(
          jnp.asarray(np.random.default_rng(13).normal(0.0, 0.5, size=yp_probe.shape), dtype=jnp.float32),
          yp_probe.sharding,
      )

      def _exp_loss(
          p,
          xv_in,
          w_in,
          _gd=graphdef,
          _rest=rest,
          _mi=moe_in,
          _xs=xs,
          _dens=dens,
          _sel=sel,
          _mask=mask,
          _meta=meta,
          _yw=yp_weight,
      ):
        m = nnx.merge(_gd, p, _rest)
        yp, _, _ = m.batch_split_experts(_mi, xv_in, _xs, (w_in, _dens, _sel, _mask, _meta))
        return jnp.sum(yp.astype(jnp.float32) * _yw)

      val_grad = jax.jit(jax.value_and_grad(_exp_loss, argnums=(0, 1, 2)))
      loss_clean, (gp_c, gxv_c, gw_c) = val_grad(params, xv, w_clean)
      loss_nan, (gp_n, gxv_n, gw_n) = val_grad(params, xv, w_nan)
      self.assertTrue(bool(np.isfinite(np.asarray(loss_nan))))
      np.testing.assert_allclose(np.asarray(loss_nan), np.asarray(loss_clean), rtol=1e-5, atol=1e-5, equal_nan=False)
      self.assertTrue(bool(np.all(np.isfinite(np.asarray(gxv_n)))))
      np.testing.assert_allclose(np.asarray(gxv_n), np.asarray(gxv_c), rtol=1e-5, atol=1e-5, equal_nan=False)
      self.assertTrue(bool(np.all(np.isfinite(np.asarray(gw_n)))))
      np.testing.assert_allclose(np.asarray(gw_n), np.asarray(gw_c), rtol=1e-5, atol=1e-5, equal_nan=False)
      for lc, ln in zip(jax.tree_util.tree_leaves(gp_c), jax.tree_util.tree_leaves(gp_n)):
        ln_np = np.asarray(ln)
        self.assertTrue(bool(np.all(np.isfinite(ln_np))))
        np.testing.assert_allclose(ln_np, np.asarray(lc), rtol=1e-5, atol=1e-5, equal_nan=False)

  # PR coverage: `batch_split_ragged_test.py::test_packed_dispatch_and_vjp_parity` and `test_combine_bwd_defer_dequant`.
  @pytest.mark.scheduled_only
  def test_batch_split_dispatch_and_combine_bwd_forward_kwargs(self):
    """Forwards `precomputed_meta`/`precomputed_w_recv` and `defer_dequant` in ragged mode; RoE ignores them."""
    cfg = _make_dsv3_moe_config(
        use_ring_of_experts=False,
        moe_quantize_combine_bwd_method="fixed,16.0",
        dtype="bfloat16",
        weight_dtype="bfloat16",
    )
    mesh, moe_mod, x, _ = _create_sharded_moe_and_inputs(cfg)
    graphdef, params, rest = nnx.split(moe_mod, nnx.Param, ...)
    with nn_partitioning.axis_rules(cfg.logical_axis_rules), jax.set_mesh(mesh):
      with mock.patch.object(batch_split_ragged, "dispatch", return_value="ok_disp") as disp_mock:
        res_d = moe_mod.batch_split_dispatch("m_in", ("r",), precomputed_meta="meta", precomputed_w_recv="w_r")
      self.assertEqual(res_d, "ok_disp")
      disp_mock.assert_called_once_with(
          moe_mod, "m_in", ("r",), precomputed_meta="meta", precomputed_w_recv="w_r", defer_dequant=False
      )

      with mock.patch.object(batch_split_ragged, "dispatch", return_value="ok_dd") as disp_dd_mock:
        res_dd = moe_mod.batch_split_dispatch("m_in", ("r",), defer_dequant=True)
      self.assertEqual(res_dd, "ok_dd")
      disp_dd_mock.assert_called_once_with(
          moe_mod, "m_in", ("r",), precomputed_meta=None, precomputed_w_recv=None, defer_dequant=True
      )

      with mock.patch.object(batch_split_ragged, "combine", return_value="ok_cp") as comb_mock:
        res_cp = moe_mod.batch_split_combine("yp", "m_in", route_ag=("rag",), prequantized=True)
      self.assertEqual(res_cp, "ok_cp")
      comb_mock.assert_called_once_with(moe_mod, "yp", "m_in", ("rag",), prequantized=True)

      with mock.patch.object(batch_split_ragged, "combine_bwd", return_value="ok_cb") as cb_mock:
        res_c = moe_mod.batch_split_combine_bwd("g", "m_in", route_ag=("rag",), defer_dequant=True)
      self.assertEqual(res_c, "ok_cb")
      cb_mock.assert_called_once_with(moe_mod, "g", "m_in", ("rag",), defer_dequant=True)

      # End-to-end parity with precomputed routing and deferred combine_bwd dequantization.
      moe_in, route_in, _ = jax.jit(lambda p, xi: nnx.merge(graphdef, p, rest).batch_split_route(xi))(params, x)
      xv_ref, xs_ref, route_ag = jax.jit(lambda p, mi, ri: nnx.merge(graphdef, p, rest).batch_split_dispatch(mi, ri))(
          params, moe_in, route_in
      )
      xv_pre, xs_pre, _ = jax.jit(
          lambda p, mi, ri, meta, wr: nnx.merge(graphdef, p, rest).batch_split_dispatch(
              mi, ri, precomputed_meta=meta, precomputed_w_recv=wr
          )
      )(params, moe_in, route_in, route_ag[4], route_ag[0])
      self.assertIsNone(xs_ref)
      self.assertIsNone(xs_pre)
      np.testing.assert_allclose(np.asarray(xv_pre, jnp.float32), np.asarray(xv_ref, jnp.float32), rtol=0, atol=0)

      g_plain = jax.jit(
          lambda p: nnx.merge(graphdef, p, rest).batch_split_combine_bwd(x, moe_in, route_ag, defer_dequant=False)
      )(params)
      g_def = jax.jit(
          lambda p: nnx.merge(graphdef, p, rest).batch_split_combine_bwd(x, moe_in, route_ag, defer_dequant=True)
      )(params)
      self.assertIsInstance(g_def, tuple)
      g_deq = np.asarray((g_def[0].astype(jnp.float32) * g_def[1]).astype(moe_in.dtype), np.float32)
      g_plain_np = np.asarray(g_plain, np.float32)
      ash_np = np.asarray(route_ag[4].all_shards_group_sizes)
      buf = g_plain_np.shape[1]
      for t_idx in range(g_plain_np.shape[0]):
        kept = min(int(ash_np[t_idx, :, t_idx % cfg.ici_expert_parallelism].sum()), buf)
        np.testing.assert_allclose(g_deq[t_idx, :kept], g_plain_np[t_idx, :kept], rtol=0, atol=0, equal_nan=False)
        np.testing.assert_array_equal(g_plain_np[t_idx, kept:], 0.0)

    # RoE mode ignores precomputed_meta / precomputed_w_recv cleanly.
    cfg_roe = _make_dsv3_moe_config(use_ring_of_experts=True, moe_topk_before_ep_all_gather=True)
    mesh_roe, moe_roe, x_roe, _ = _create_sharded_moe_and_inputs(cfg_roe)
    roe_gd, roe_params, roe_rest = nnx.split(moe_roe, nnx.Param, ...)
    with nn_partitioning.axis_rules(cfg_roe.logical_axis_rules), jax.set_mesh(mesh_roe):
      m_in, r_in, _ = jax.jit(lambda p, xi: nnx.merge(roe_gd, p, roe_rest).batch_split_route(xi))(roe_params, x_roe)
      xv0 = jax.jit(lambda p: nnx.merge(roe_gd, p, roe_rest).batch_split_dispatch(m_in, r_in)[0])(roe_params)
      xv1, xs1, rag_roe = jax.jit(
          lambda p: nnx.merge(roe_gd, p, roe_rest).batch_split_dispatch(
              m_in, r_in, precomputed_meta="ignored", precomputed_w_recv=None, defer_dequant=True
          )
      )(roe_params)
      np.testing.assert_array_equal(np.asarray(xv1), np.asarray(xv0))
      yp0 = jax.jit(lambda p: nnx.merge(roe_gd, p, roe_rest).batch_split_experts(m_in, xv1, xs1, rag_roe)[0])(roe_params)
      yp1 = jax.jit(
          lambda p: nnx.merge(roe_gd, p, roe_rest).batch_split_experts(m_in, xv1, xs1, rag_roe, prequantize_combine=True)[
              0
          ]
      )(roe_params)
      np.testing.assert_array_equal(np.asarray(yp1), np.asarray(yp0))
      c0 = jax.jit(lambda p: nnx.merge(roe_gd, p, roe_rest).batch_split_combine(yp0, m_in))(roe_params)
      c1 = jax.jit(lambda p: nnx.merge(roe_gd, p, roe_rest).batch_split_combine(yp0, m_in, prequantized=True))(roe_params)
      np.testing.assert_array_equal(np.asarray(c1), np.asarray(c0))

  # PR coverage: `batch_split_ragged_test.py::test_packed_dispatch_and_vjp_parity` + existing `MoeBatchSplitRaggedTest`.
  @pytest.mark.scheduled_only
  def test_sort_invert_permutation_dispatch(self):
    """Uses `invert_permutation` on non-TPU and preserves `jnp.argsort` on TPU."""
    perm = jnp.array([3, 0, 4, 1, 2], dtype=jnp.int32)
    x = jnp.arange(15, dtype=jnp.float32).reshape(5, 3)
    w = jnp.linspace(-1.0, 2.0, 15, dtype=jnp.float32).reshape(5, 3)
    ref_grad = jax.grad(lambda a: jnp.sum(a[perm] * w))(x)
    sort_fn = moe_lib._sort_activations  # pylint: disable=protected-access

    with (
        mock.patch.object(moe_lib.pltpu, "is_tpu_device", return_value=False),
        mock.patch.object(sort_activations, "invert_permutation", wraps=sort_activations.invert_permutation) as inv_spy,
    ):
      g_non_tpu = jax.jit(jax.grad(lambda a: jnp.sum(sort_fn(a, perm, True) * w)))(x)
    self.assertGreater(inv_spy.call_count, 0)
    np.testing.assert_allclose(np.asarray(g_non_tpu), np.asarray(ref_grad), rtol=0, atol=0)

    with (
        mock.patch.object(moe_lib.pltpu, "is_tpu_device", return_value=True),
        mock.patch.object(sort_activations, "invert_permutation", wraps=sort_activations.invert_permutation) as inv_tpu,
    ):
      g_tpu = jax.jit(jax.grad(lambda a: jnp.sum(sort_fn(a, perm, True) * w)))(x)
    self.assertEqual(inv_tpu.call_count, 0)
    np.testing.assert_allclose(np.asarray(g_tpu), np.asarray(ref_grad), rtol=0, atol=0)

    cfg = _make_dsv3_moe_config(use_ring_of_experts=False, use_ragged_sort=False)
    mesh, moe_mod, x_moe, _ = _create_sharded_moe_and_inputs(cfg)
    gd, params, rest = nnx.split(moe_mod, nnx.Param, ...)
    with nn_partitioning.axis_rules(cfg.logical_axis_rules), jax.set_mesh(mesh):
      m_in, r_in, _ = jax.jit(lambda p, xi: nnx.merge(gd, p, rest).batch_split_route(xi))(params, x_moe)
      xv, xs, r_ag = jax.jit(lambda p: nnx.merge(gd, p, rest).batch_split_dispatch(m_in, r_in))(params)
      with mock.patch.object(sort_activations, "invert_permutation", wraps=sort_activations.invert_permutation) as s_gpu:
        y_non_tpu = jax.jit(lambda p: nnx.merge(gd, p, rest).batch_split_experts(m_in, xv, xs, r_ag)[0])(params)
      self.assertGreater(s_gpu.call_count, 0)
      with (
          mock.patch.object(fsdp_prefetch, "is_tpu_mesh", return_value=True),
          mock.patch.object(sort_activations, "invert_permutation", wraps=sort_activations.invert_permutation) as s_tpu,
      ):
        y_tpu = jax.jit(lambda p: nnx.merge(gd, p, rest).batch_split_experts(m_in, xv, xs, r_ag)[0])(params)
      self.assertEqual(s_tpu.call_count, 0)
      np.testing.assert_allclose(np.asarray(y_non_tpu), np.asarray(y_tpu), rtol=1e-6, atol=1e-6)

  # PR coverage: existing `test_batch_split_ragged_forward_and_grad_parity` (`ep2_dropless_token_mask_switch`).
  @pytest.mark.scheduled_only
  def test_check_vma_reduces_unmasked_switch_lb_loss(self):
    """Reduces unmasked Switch `lb_loss` via `pmean` under `check_vma=True` while leaving `check_vma=False` untouched."""
    common = {
        "ici_data_parallelism": 1,
        "ici_fsdp_parallelism": 2,
        "ici_expert_parallelism": 2,
        "shard_mode": "auto",
        "use_ring_of_experts": False,
        "use_tokamax_gmm": False,
        "use_ragged_sort": False,
        "routed_score_func": "softmax",
        "load_balance_loss_weight": 0.05,
        "routed_bias": False,
        "routed_bias_update_rate": 0.0,
    }
    cfg_vma = _make_dsv3_moe_config(check_vma=True, **common)
    cfg_novma = _make_dsv3_moe_config(check_vma=False, **common)
    self.assertFalse(moe_lib.uses_megatron_seq_aux_loss(cfg_vma))

    mesh, moe_vma, x, _ = _create_sharded_moe_and_inputs(cfg_vma)
    gd, params, rest = nnx.split(moe_vma, nnx.Param, ...)
    _, moe_novma, _, _ = _create_sharded_moe_and_inputs(cfg_novma)
    gd_no, _, rest_no = nnx.split(moe_novma, nnx.Param, ...)
    pmean_orig = jax.lax.pmean

    with nn_partitioning.axis_rules(cfg_vma.logical_axis_rules), jax.set_mesh(mesh):

      def _ref(p, xi):
        y, lb, _ = nnx.merge(gd, p, rest)(xi, model_mode=MODEL_MODE_TRAIN)
        return jnp.sum(y**2) + lb, (y, lb)

      run_bs = _make_batch_split_runner(moe_vma)

      def _bs(p, xi):
        y, exp_lb, *_ = run_bs(p, xi)
        return jnp.sum(y**2) + exp_lb, (y, exp_lb)

      mask_all = jnp.ones(x.shape[:2], dtype=jnp.bool_)

      def _ref_global(p, xi):
        y, lb, _ = nnx.merge(gd_no, p, rest_no)(xi, model_mode=MODEL_MODE_TRAIN, token_mask=mask_all)
        return jnp.sum(y**2) + lb, lb

      (_, (y_ref, lb_ref)), grads_ref = jax.jit(jax.value_and_grad(_ref, has_aux=True))(params, x)
      (_, (y_bs, lb_bs)), grads_bs = jax.jit(jax.value_and_grad(_bs, has_aux=True))(params, x)
      (_, lb_global), grads_global = jax.jit(jax.value_and_grad(_ref_global, has_aux=True))(params, x)

      self.assertTrue(bool(np.isfinite(np.asarray(lb_bs))))
      np.testing.assert_allclose(np.asarray(y_bs), np.asarray(y_ref), rtol=1e-5, atol=1e-6, equal_nan=False)
      np.testing.assert_allclose(np.asarray(lb_ref), np.asarray(lb_global), rtol=1e-6, atol=1e-7, equal_nan=False)
      np.testing.assert_allclose(np.asarray(lb_bs), np.asarray(lb_global), rtol=1e-6, atol=1e-7, equal_nan=False)
      np.testing.assert_allclose(
          np.asarray(grads_ref["gate"]["kernel"][...]),
          np.asarray(grads_global["gate"]["kernel"][...]),
          rtol=1e-5,
          atol=1e-5,
          equal_nan=False,
      )
      for gr, gb in zip(jax.tree_util.tree_leaves(grads_global), jax.tree_util.tree_leaves(grads_bs)):
        np.testing.assert_allclose(np.asarray(gb), np.asarray(gr), rtol=1e-5, atol=1e-5, equal_nan=False)

      # check_vma=False emits no `pmean` and preserves local unreduced `lb_loss` parity.
      with mock.patch.object(jax.lax, "pmean", wraps=pmean_orig) as pmean_spy:
        _, lb_no_ref, _ = jax.jit(lambda p, xi: nnx.merge(gd_no, p, rest_no)(xi, model_mode=MODEL_MODE_TRAIN))(params, x)

        def _bs_no(p, xi):
          m = nnx.merge(gd_no, p, rest_no)
          mi, ri, _ = m.batch_split_route(xi)
          xv, xs, rag = m.batch_split_dispatch(mi, ri)
          _, exp_lb, _ = m.batch_split_experts(mi, xv, xs, rag)
          return exp_lb

        lb_no_bs = jax.jit(_bs_no)(params, x)
      self.assertEqual(pmean_spy.call_count, 0)
      np.testing.assert_allclose(np.asarray(lb_no_bs), np.asarray(lb_no_ref), rtol=1e-6, atol=1e-7, equal_nan=False)

      # Direct `_compute_lb_loss_and_bias_updates`: skips `pmean` for minimal configs lacking `check_vma` and for RoE.
      sel = jnp.zeros((1, 4, 2), dtype=jnp.int32)
      dens = jnp.full((1, 4), 0.25, dtype=jnp.float32)
      stub = types.SimpleNamespace(
          config=types.SimpleNamespace(load_balance_loss_weight=0.05),
          is_hash_routing=False,
          load_balance_loss=lambda *a, **kw: jnp.float32(0.5),
          should_update_load_balance=lambda: False,
      )
      with mock.patch.object(jax.lax, "pmean", wraps=pmean_orig) as stub_spy:
        lb_stub, _ = moe_lib.RoutedMoE._compute_lb_loss_and_bias_updates(  # pylint: disable=protected-access
            stub, sel, mesh_axis_names=("fsdp", "expert"), precomputed_density_prob=dens
        )
        stub.config.check_vma = True
        stub.config.use_ring_of_experts = True
        lb_roe, _ = moe_lib.RoutedMoE._compute_lb_loss_and_bias_updates(  # pylint: disable=protected-access
            stub, sel, mesh_axis_names=("fsdp",), precomputed_density_prob=dens
        )
        stub.config.use_ring_of_experts = False
        lb_masked_stub, _ = moe_lib.RoutedMoE._compute_lb_loss_and_bias_updates(  # pylint: disable=protected-access
            stub, sel, mesh_axis_names=("fsdp", "expert"), precomputed_density_prob=dens, token_mask=jnp.ones((1, 4))
        )
        lb_megatron, _ = moe_lib.RoutedMoE._compute_lb_loss_and_bias_updates(  # pylint: disable=protected-access
            stub, sel, mesh_axis_names=("fsdp", "expert"), compute_lb_loss=False, precomputed_density_prob=dens
        )
      self.assertEqual(stub_spy.call_count, 0)
      self.assertEqual(float(lb_stub), 0.5)
      self.assertEqual(float(lb_roe), 0.5)
      self.assertEqual(float(lb_masked_stub), 0.5)
      self.assertIsNone(lb_megatron)

  # PR coverage: `batch_split_ragged_test.py` fast-wire primitive tests + existing `MoeBatchSplitRaggedTest`.
  @pytest.mark.scheduled_only
  @parameterized.named_parameters(
      ("ep2_fixed_0xff_explicit", 2, 2, 1.5, False, False, "fixed,16.0", "fixed,1024.0", 0xFF, False, "explicit", True),
      ("ep4_fixed_0x7f_overflow", 4, 1, 0.75, True, False, "fixed,16.0", "fixed,1024.0", 0x7F, False, "explicit", True),
      ("ep2_fixed_0xfd_ragged_sort", 2, 2, 1.5, False, True, "fixed,16.0", "fixed,1024.0", 0xFD, False, "explicit", True),
      ("ep2_fixed_0x7c_vma", 2, 2, 1.5, False, False, "fixed,16.0", "fixed,1024.0", 0x7C, True, "auto", True),
      ("ep2_fixed_eager_cb", 2, 2, 1.5, False, False, "fixed,16.0", "fixed,1024.0", 0xFF, False, "explicit", False),
      ("ep2_rowwise_0xff", 2, 2, 1.5, False, False, "rowwise", "rowwise", 0xFF, False, "explicit", False),
  )
  def test_fast_wire_end_to_end_parity_and_nan_poison(  # pylint: disable=too-many-positional-arguments
      self, ep, fsdp, rbf, bias_skew, use_ragged_sort, fwd_m, bwd_m, poison_byte, check_vma, shard_mode, defer_cb
  ):
    """Deferred dispatch, prequantized combine, and poisoned `lax.empty` match baseline bit-for-bit with finite grads."""
    cfg = _make_dsv3_moe_config(
        ici_data_parallelism=1,
        ici_fsdp_parallelism=fsdp,
        ici_expert_parallelism=ep,
        num_experts=ep * 2,
        n_routing_groups=ep,
        topk_routing_group=1,
        ragged_buffer_factor=rbf,
        use_ragged_sort=use_ragged_sort,
        mlp_bias=True,
        dtype="bfloat16",
        weight_dtype="bfloat16",
        shard_mode=shard_mode,
        check_vma=check_vma,
        moe_quantize_dispatch_fwd_method=fwd_m,
        moe_quantize_dispatch_bwd_method=bwd_m,
        moe_quantize_combine_fwd_method=fwd_m,
        moe_quantize_combine_bwd_method=bwd_m,
    )
    mesh, moe_mod, x, loss_weights = _create_sharded_moe_and_inputs(cfg, bias_skew=bias_skew)
    graphdef, params, rest = nnx.split(moe_mod, nnx.Param, ...)

    def _poison_empty(shape, dtype=jnp.float32, out_sharding=None, **kwargs):
      del out_sharding, kwargs
      dt = jnp.dtype(dtype)
      if dt.itemsize == 1:
        return jax.lax.bitcast_convert_type(jnp.full(shape, poison_byte, dtype=jnp.uint8), dt)
      if dt.itemsize == 2:
        return jax.lax.bitcast_convert_type(jnp.full(shape, 0xFFFF, dtype=jnp.uint16), dt)
      return jnp.full(shape, jnp.nan, dtype=dt)

    def _run_step(cur_params, x_in, *, fast: bool):
      m = nnx.merge(graphdef, cur_params, rest)

      def _route(p, xi):
        mi_, ri_, slb_ = nnx.merge(graphdef, p, rest).batch_split_route(xi)
        return (mi_, (ri_[0], ri_[2]), slb_), (ri_[1], ri_[3])

      (moe_in, (w_in, dens_in), seq_lb), route_vjp, (sel_in, mask_in) = jax.vjp(_route, cur_params, x_in, has_aux=True)
      route_in = (w_in, sel_in, dens_in, mask_in)
      xv, xs, rag = m.batch_split_dispatch(moe_in, route_in, defer_dequant=fast)
      w_res, meta_res = batch_split_ragged.extract_route_residual(rag)
      rag_diff = (rag[0], rag[1]) if rag[1] is not None else (rag[0],)

      def _exp(xv_, xs_, rd_, p_):
        r_full = (
            (rd_[0], rd_[1], rag[2], rag[3], rag[4]) if rag[1] is not None else (rd_[0], None, rag[2], rag[3], rag[4])
        )
        yp_, elb_, aux_ = nnx.merge(graphdef, p_, rest).batch_split_experts(moe_in, xv_, xs_, r_full)
        return (yp_, elb_), aux_

      (yp, exp_lb), exp_vjp, aux = jax.vjp(_exp, xv, xs, rag_diff, cur_params, has_aux=True)
      if fast:
        yp_wire = batch_split_ragged.quantize_combine_input(m, yp, moe_in)
        yp_standalone, _, _ = m.batch_split_experts(moe_in, xv, xs, rag, prequantize_combine=True)
      else:
        yp_wire = yp
        yp_standalone = yp
      out = m.batch_split_combine(yp_wire, moe_in, route_ag=rag, prequantized=fast)
      lb = seq_lb if seq_lb is not None else exp_lb
      loss = jnp.sum((out * loss_weights).astype(jnp.float32)) + (0.0 if lb is None else lb)

      g_out = loss_weights.astype(out.dtype)
      g_yp_raw = m.batch_split_combine_bwd(g_out, moe_in, route_ag=rag, defer_dequant=fast and defer_cb)
      g_yp = (
          (g_yp_raw[0].astype(jnp.float32) * g_yp_raw[1]).astype(moe_in.dtype)
          if isinstance(g_yp_raw, tuple)
          else g_yp_raw
      )
      g_elb = jnp.ones_like(exp_lb) if exp_lb is not None else None
      g_xv, _, g_rd, gp_exp = exp_vjp((g_yp, g_elb))
      if fast:
        # Also exercise precomputed deferred dispatch (`disp_remat`) inside backward.
        xv_rem, xs_rem, _ = m.batch_split_dispatch(
            moe_in, route_in, precomputed_meta=meta_res, precomputed_w_recv=w_res, defer_dequant=True
        )
        yp_rem, _, _ = m.batch_split_experts(moe_in, xv_rem, xs_rem, rag)
      else:
        yp_rem = yp
      g_mi, g_ri_diff = m.batch_split_dispatch_bwd(moe_in, route_in, g_xv, g_rd, route_ag=rag)
      g_ri = (g_ri_diff[0], g_ri_diff[1] if len(g_ri_diff) > 1 else None)
      g_slb = jnp.ones_like(seq_lb) if seq_lb is not None else None
      gp_rt, gx = route_vjp((g_mi, g_ri, g_slb))
      gp = jax.tree.map(lambda a, b: a + b, gp_exp, gp_rt)
      return loss, out, yp_wire, yp_standalone, yp_rem, g_xv, gx, gp, rag[4].all_shards_group_sizes, aux.counts

    with nn_partitioning.axis_rules(cfg.logical_axis_rules), jax.set_mesh(mesh):
      ref = jax.jit(lambda p, xi: _run_step(p, xi, fast=False))(params, x)
      with mock.patch("jax.lax.empty", side_effect=_poison_empty):
        got = jax.jit(lambda p, xi: _run_step(p, xi, fast=True))(params, x)

    loss_r, out_r, _, _, _, gxv_r, gx_r, gp_r, _, cnt_r = ref
    loss_g, out_g, ypw_g, yps_g, ypr_g, gxv_g, gx_g, gp_g, ash_g, cnt_g = got
    self.assertEqual(gxv_g.dtype, x.dtype)
    if fwd_m.startswith("fixed"):
      self.assertEqual(ypw_g.dtype, jnp.float8_e4m3fn)
      self.assertEqual(yps_g.dtype, jnp.float8_e4m3fn)
      np.testing.assert_array_equal(
          np.asarray(jax.lax.bitcast_convert_type(yps_g, jnp.uint8)),
          np.asarray(jax.lax.bitcast_convert_type(ypw_g, jnp.uint8)),
      )
    np.testing.assert_allclose(
        np.asarray(loss_g, np.float32), np.asarray(loss_r, np.float32), rtol=0, atol=0, equal_nan=False
    )
    np.testing.assert_allclose(
        np.asarray(out_g, np.float32), np.asarray(out_r, np.float32), rtol=0, atol=0, equal_nan=False
    )
    np.testing.assert_allclose(
        np.asarray(ypr_g, np.float32), np.asarray(ref[2], np.float32), rtol=0, atol=0, equal_nan=False
    )
    np.testing.assert_allclose(
        np.asarray(gx_g, np.float32), np.asarray(gx_r, np.float32), rtol=0, atol=0, equal_nan=False
    )
    np.testing.assert_allclose(np.asarray(cnt_g), np.asarray(cnt_r), rtol=0, atol=0, equal_nan=False)
    for gl, rl in zip(jax.tree.leaves(gp_g), jax.tree.leaves(gp_r), strict=True):
      gn, rn = np.asarray(gl, np.float32), np.asarray(rl, np.float32)
      self.assertTrue(np.all(np.isfinite(gn)))
      np.testing.assert_allclose(gn, rn, rtol=0, atol=0, equal_nan=False)
    gxv_np = np.asarray(gxv_g, np.float32)
    self.assertTrue(np.all(np.isfinite(gxv_np)))
    np.testing.assert_allclose(gxv_np, np.asarray(gxv_r, np.float32), rtol=0, atol=0, equal_nan=False)
    ash_np = np.asarray(ash_g)
    for t_idx in range(gxv_np.shape[0]):
      kept = min(int(ash_np[t_idx, :, t_idx % ep].sum()), gxv_np.shape[1])
      np.testing.assert_array_equal(gxv_np[t_idx, kept:], 0.0)

  # PR coverage: `batch_split_ragged_test.py::test_combine_bwd_defer_dequant`.
  @pytest.mark.scheduled_only
  def test_deferred_dispatch_skip_remat_and_qwix_nan_safety(self):
    """Saving `moe_x_sorted` leaves `x_val_ag` and `x_scale_ag` unused in bwd; Qwix `fp8_full` stays finite."""
    cfg = _make_dsv3_moe_config(
        ici_fsdp_parallelism=2,
        ici_expert_parallelism=2,
        ragged_buffer_factor=1.5,
        use_ragged_sort=False,
        mlp_bias=True,
        dtype="bfloat16",
        weight_dtype="bfloat16",
        shard_mode="explicit",
        moe_quantize_dispatch_fwd_method="fixed,16.0",
        moe_quantize_dispatch_bwd_method="fixed,1024.0",
        moe_quantize_combine_fwd_method="fixed,16.0",
        moe_quantize_combine_bwd_method="fixed,1024.0",
        use_qwix_quantization=True,
        quantization="fp8_full",
        quantize_router_proj=False,
    )
    q_rule = qwix.QtRule(
        module_path=".*",
        weight_qtype=jnp.int8,
        weight_calibration_method="absmax",
        act_qtype=jnp.int8,
        act_calibration_method="absmax",
        bwd_qtype=jnp.int8,
        bwd_calibration_method="absmax",
        op_names=("gmm", "ragged_dot"),
    )
    mesh, moe_mod, x, loss_weights = _create_sharded_moe_and_inputs(cfg)
    with nn_partitioning.axis_rules(cfg.logical_axis_rules), jax.set_mesh(mesh):
      q_mod = qwix.quantize_model(
          moe_mod, qwix.QtProvider([q_rule]), methods=("batch_split_experts",), skip_nnx_init=True
      )
      gd, params, rest = nnx.split(q_mod, nnx.Param, ...)
      m_in, r_in, _ = jax.jit(lambda p, xi: nnx.merge(gd, p, rest).batch_split_route(xi))(params, x)
      xv, xs, rag = jax.jit(lambda p, mi, ri: nnx.merge(gd, p, rest).batch_split_dispatch(mi, ri, defer_dequant=True))(
          params, m_in, r_in
      )
      self.assertEqual(xv.dtype, jnp.float8_e4m3fn)
      self.assertIsNotNone(xs)

      # Trace `_trace_remat_subfn` saving `moe_x_sorted` -> neither `xv` (0) nor `xs` (1) is read in `bwd_jaxpr`.
      policy = jax.checkpoint_policies.save_only_these_names("moe_x_sorted")
      rd_s = (rag[0], rag[1])
      rnd_s = (rag[2], rag[3], rag[4])
      p_leaves, p_def = jax.tree.flatten(params)

      def _diff_aux(d_args, o_args):
        xv_, xs_, rd_, pl_ = d_args
        mi_, rnd_ = o_args
        p_ = jax.tree.unflatten(p_def, pl_)
        yp_, elb_, _ = nnx.merge(gd, p_, rest).batch_split_experts(mi_, xv_, xs_, (rd_[0], rd_[1], *rnd_))
        return (yp_, elb_), None

      yp_s, elb_s = jax.eval_shape(lambda: _diff_aux((xv, xs, rd_s, tuple(p_leaves)), (m_in, rnd_s))[0])
      subfn = batch_split._trace_remat_subfn(  # pylint: disable=protected-access
          _diff_aux,
          (xv, xs, rd_s, tuple(p_leaves)),
          (m_in, rnd_s),
          (yp_s, elb_s),
          remat_policy=policy,
      )
      self.assertTrue(subfn.has_saved)
      self.assertEmpty(batch_split._used_var_indices(subfn.bwd_jaxpr, slice(0, 2)))  # pylint: disable=protected-access

      # Verify Qwix `fp8_full` + zero routing weight + 0xFF-poisoned `lax.empty` stays finite in fwd and bwd.
      def _poison_ff(shape, dtype=jnp.float32, out_sharding=None, **kwargs):
        del out_sharding, kwargs
        dt = jnp.dtype(dtype)
        if dt.itemsize == 1:
          return jax.lax.bitcast_convert_type(jnp.full(shape, 0xFF, dtype=jnp.uint8), dt)
        return jnp.full(shape, jnp.nan, dtype=dt)

      def _qwix_run(p, xi, lw):
        m = nnx.merge(gd, p, rest)
        mi, ri, _ = m.batch_split_route(xi)
        # Zero one routing weight to verify `0.0 * NaN` cannot leak from `combine_bwd(defer_dequant=True)`.
        ri = (ri[0].at[0, 0, 0].set(0.0, out_sharding=jax.typeof(ri[0]).sharding), ri[1], ri[2], ri[3])
        xvl, xsl, r_ag = m.batch_split_dispatch(mi, ri, defer_dequant=True)
        rd = (r_ag[0], r_ag[1])

        def _exp(a, b, c, pl):
          yp_, elb_, _ = nnx.merge(gd, pl, rest).batch_split_experts(mi, a, b, (c[0], c[1], r_ag[2], r_ag[3], r_ag[4]))
          return yp_, elb_

        (yp, _), vjp = jax.vjp(_exp, xvl, xsl, rd, p)
        g_q, g_s = m.batch_split_combine_bwd(lw, mi, route_ag=r_ag, defer_dequant=True)
        g_yp = (g_q.astype(jnp.float32) * g_s).astype(mi.dtype)
        return yp, vjp((g_yp, jnp.float32(1.0)))

      with mock.patch("jax.lax.empty", side_effect=_poison_ff):
        yp_q, (g_xv_q, _, g_rd_q, gp_q) = jax.jit(_qwix_run)(params, x, loss_weights)
      self.assertTrue(np.all(np.isfinite(np.asarray(yp_q, np.float32))))
      self.assertTrue(np.all(np.isfinite(np.asarray(g_xv_q, np.float32))))
      for leaf in (*jax.tree.leaves(g_rd_q), *jax.tree.leaves(gp_q)):
        self.assertTrue(np.all(np.isfinite(np.asarray(leaf, np.float32))))


if __name__ == "__main__":
  absltest.main()
