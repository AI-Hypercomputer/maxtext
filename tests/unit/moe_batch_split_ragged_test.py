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
import qwix

from maxtext.common.common_types import MODEL_MODE_TRAIN
from maxtext.configs import pyconfig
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
      return jnp.full(shape, jnp.nan, dtype=dtype)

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


if __name__ == "__main__":
  absltest.main()
