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

"""Unit tests for routed MoE `shard_map` cotangent-tape B/W splitting and EP parity."""

import contextlib
import re
import sys
import tempfile
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
from flax import nnx
from flax.linen import partitioning as nn_partitioning
import jax
from jax.interpreters import mlir
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding
from jax.sharding import PartitionSpec as P
import numpy as np
import pytest

from maxtext.common.common_types import MODEL_MODE_TRAIN
from maxtext.configs import pyconfig
from maxtext.layers import moe
from maxtext.layers import zbv_ops
from maxtext.layers.initializers import nd_dense_init
from maxtext.models import deepseek
from maxtext.models import qwen3
from maxtext.utils import maxtext_utils
from tests.utils.test_helpers import get_test_config_path


def _cpu_ragged_all_to_all(  # pylint: disable=too-many-positional-arguments
    operand,
    output,
    input_offsets,
    send_sizes,
    output_offsets,
    recv_sizes,
    *,
    axis_name,
    axis_index_groups=None,
):
  """CPU collective lowering for `ragged_all_to_all_p` preserving `output` in unwritten rows."""
  del send_sizes
  all_operands = jax.lax.all_gather(operand, axis_name=axis_name, axis_index_groups=axis_index_groups)
  output_offsets_ = jax.lax.all_to_all(
      output_offsets,
      axis_name=axis_name,
      split_axis=0,
      concat_axis=0,
      tiled=True,
      axis_index_groups=axis_index_groups,
  )
  input_offsets_ = jax.lax.all_to_all(
      input_offsets,
      axis_name=axis_name,
      split_axis=0,
      concat_axis=0,
      tiled=True,
      axis_index_groups=axis_index_groups,
  )
  num_slices = int(recv_sizes.shape[0])
  num_devices = int(all_operands.shape[0])
  slices_per_device = num_slices // num_devices
  rows = jnp.arange(output.shape[0], dtype=output_offsets_.dtype)
  result = output
  for i in range(num_slices):
    src_idx = i // slices_per_device
    out_start = output_offsets_[i]
    size = recv_sizes[i]
    in_start = input_offsets_[i]
    in_slice = (rows >= out_start) & (rows < out_start + size)
    src_rows = jnp.clip(in_start + (rows - out_start), 0, operand.shape[0] - 1)
    gathered = all_operands[src_idx, src_rows]
    mask = jnp.expand_dims(in_slice, tuple(range(1, output.ndim)))
    result = jnp.where(mask, gathered, result)
  return result


mlir.register_lowering(
    jax.lax.ragged_all_to_all_p,
    mlir.lower_fun(_cpu_ragged_all_to_all, multiple_results=False),
    platform="cpu",
)


@contextlib.contextmanager
def _use_device_subset(num_devices: int):
  """Restricts visible JAX devices to `num_devices` when running on larger host device pools."""
  real_devices = list(jax.devices())
  if len(real_devices) < num_devices:
    pytest.skip(f"Requires >= {num_devices} devices, found {len(real_devices)}")
  if len(real_devices) == num_devices:
    yield real_devices
    return
  subset = real_devices[:num_devices]
  with (
      mock.patch.object(jax, "devices", side_effect=lambda *a, **kw: subset),
      mock.patch.object(jax, "local_devices", side_effect=lambda *a, **kw: subset),
      mock.patch.object(jax, "device_count", side_effect=lambda *a, **kw: num_devices),
      mock.patch.object(jax, "local_device_count", side_effect=lambda *a, **kw: num_devices),
  ):
    yield subset


def _extract_raw_arrays(state_tree):
  return jax.tree.map(
      lambda v: v.get_value() if isinstance(v, nnx.Variable) else v,
      state_tree,
      is_leaf=lambda x: isinstance(x, nnx.Variable),
  )


def _inject_raw_arrays(template_state, raw_tree):
  return jax.tree.map(
      lambda tmpl, arr: tmpl.replace(value=arr) if isinstance(tmpl, nnx.Variable) else arr,
      template_state,
      raw_tree,
      is_leaf=lambda x: isinstance(x, nnx.Variable),
  )


def _sum_sown_lb_loss(intermediates_state) -> jax.Array:
  """Sums sown `moe_lb_loss` scalars across both `sow` 1-tuple and bare `Intermediate` formats."""
  terms = []
  for path, val in jax.tree_util.tree_leaves_with_path(
      intermediates_state, is_leaf=lambda x: isinstance(x, nnx.Variable)
  ):
    keys = tuple(str(getattr(p, "key", getattr(p, "name", p))) for p in path)
    if "moe_lb_loss" in keys:
      raw = val.get_value() if isinstance(val, nnx.Variable) else val
      if isinstance(raw, (tuple, list)):
        for item in raw:
          if item is not None:
            terms.append(jnp.sum(jnp.asarray(item, dtype=jnp.float32)))
      elif raw is not None:
        terms.append(jnp.sum(jnp.asarray(raw, dtype=jnp.float32)))
  if not terms:
    return jnp.zeros((), dtype=jnp.float32)
  return sum(terms)


def _count_jaxpr_prim(closed_jaxpr, prim_name: str, predicate=None) -> int:
  """Recursively counts equations matching `prim_name` (and optional `predicate(eqn)`) in a ClosedJaxpr."""
  count = 0

  def _walk(jaxpr):
    nonlocal count
    for eqn in jaxpr.eqns:
      if eqn.primitive.name == prim_name and (predicate is None or predicate(eqn)):
        count += 1
      for val in eqn.params.values():
        if isinstance(val, jax.extend.core.ClosedJaxpr):
          _walk(val.jaxpr)
        elif hasattr(val, "eqns"):
          _walk(val)
        elif isinstance(val, (tuple, list)):
          for sub in val:
            if isinstance(sub, jax.extend.core.ClosedJaxpr):
              _walk(sub.jaxpr)
            elif hasattr(sub, "eqns"):
              _walk(sub)

  _walk(closed_jaxpr.jaxpr)
  return count


def _make_moe_config(
    run_name: str,
    *,
    pp: int = 2,
    ep: int = 4,
    fsdp: int = 1,
    dtype: str = "float32",
    decoder_block: str = "deepseek",
    megablox: bool = False,
    use_tokamax_gmm: bool = False,
    use_gmm_v2: bool = False,
    routed_bias: bool = True,
    load_balance_loss_weight: float = 0.01,
    use_qk_norm: bool = True,
    prefuse_moe_weights: bool = False,
    mlp_bias: bool = False,
    seq_len: int = 16,
    extra_overrides: dict | None = None,
):
  """Builds a compact MoE config for 8-CPU or 4-TPU SPMD testing."""
  _ = jax.devices()
  hardware = "tpu" if jax.default_backend() == "tpu" else "cpu"
  kwargs = {
      "run_name": run_name,
      "base_output_directory": tempfile.gettempdir(),
      "hardware": hardware,
      "skip_jax_distributed_system": True,
      "enable_checkpointing": False,
      "enable_goodput_recording": False,
      "decoder_block": decoder_block,
      "dtype": dtype,
      "weight_dtype": "float32",
      "matmul_precision": "highest" if dtype == "float32" else "default",
      "float32_gate_logits": True,
      "attention": "dot_product",
      "base_emb_dim": 128,
      "base_mlp_dim": 128,
      "base_moe_mlp_dim": 128,
      "base_num_query_heads": 4,
      "base_num_kv_heads": 2 if decoder_block == "qwen3_moe" else 4,
      "head_dim": 32,
      "vocab_size": 256,
      "normalization_layer_epsilon": 1e-6,
      "max_target_length": seq_len,
      "per_device_batch_size": 2.0,
      "eval_per_device_batch_size": 2.0,
      "base_num_decoder_layers": 2 * pp,
      "num_layers_per_pipeline_stage": 1,
      "num_pipeline_repeats": 2,
      "ici_pipeline_parallelism": pp,
      "ici_expert_parallelism": ep,
      "ici_fsdp_parallelism": fsdp,
      "allow_split_physical_axes": True,
      "num_pipeline_microbatches": 2 * pp,
      "scan_layers": False,
      "scan_layers_per_stage": False,
      "sparse_matmul": True,
      "megablox": megablox,
      "use_tokamax_gmm": use_tokamax_gmm,
      "use_gmm_v2": use_gmm_v2,
      "use_ring_of_experts": False,
      "use_ragged_sort": False,
      "ragged_buffer_factor": 2.0,
      "capacity_factor": -1.0,
      "num_experts": 8 if ep >= 4 else 4,
      "num_experts_per_tok": 2,
      "prefuse_moe_weights": prefuse_moe_weights,
      "mlp_bias": mlp_bias,
      "load_balance_loss_weight": load_balance_loss_weight,
      "enable_dropout": False,
      "mtp_num_layers": 0,
  }
  if decoder_block == "deepseek":
    kwargs.update(
        first_num_dense_layers=0,
        attention_type="mla",
        q_lora_rank=64,
        kv_lora_rank=32,
        qk_nope_head_dim=32,
        qk_rope_head_dim=16,
        v_head_dim=32,
        shared_experts=1,
        routed_scaling_factor=2.5,
        routed_score_func="sigmoid",
        routed_bias=routed_bias,
        routed_bias_update_rate=1e-3 if routed_bias else 0.0,
    )
  elif decoder_block == "qwen3_moe":
    kwargs.update(
        use_qk_norm=use_qk_norm,
        norm_topk_prob=True,
    )
  if extra_overrides:
    kwargs.update(extra_overrides)
  return pyconfig.initialize([sys.argv[0], get_test_config_path()], **kwargs)


def _is_non_bias_param(path, v) -> bool:
  del path
  return isinstance(v, nnx.Param) and not isinstance(v, moe.MoEBiasVar)


def _create_stage_stacked_module(factory_fn, num_stages: int, mesh: Mesh, logical_rules):
  """Initializes `num_stages` independent layer instances stacked along leading `'stage'` axis."""

  def _init_single(key):
    rngs = nnx.Rngs(params=key, dropout=jax.random.fold_in(key, 1))
    mod = factory_fn(rngs)
    gdef, params, rest = nnx.split(mod, _is_non_bias_param, ...)
    return gdef, _extract_raw_arrays(params), _extract_raw_arrays(rest)

  keys = jax.random.split(jax.random.PRNGKey(123), num_stages)
  with jax.set_mesh(mesh), nn_partitioning.axis_rules(logical_rules):
    # Initialize one template for graphdef + Variable metadata, and stack per-stage arrays.
    tmpl_mod = factory_fn(nnx.Rngs(params=keys[0], dropout=jax.random.fold_in(keys[0], 1)))
    gdef, tmpl_params, tmpl_rest = nnx.split(tmpl_mod, _is_non_bias_param, ...)

    raw_params_list = []
    raw_rest_list = []
    for s in range(num_stages):
      _, rp, rr = _init_single(keys[s])
      raw_params_list.append(rp)
      raw_rest_list.append(rr)

    def _stack_and_shard(tmpl_var_or_val, *per_stage_vals):
      if not isinstance(per_stage_vals[0], jax.Array):
        return per_stage_vals[0]
      stacked = jnp.stack(per_stage_vals, axis=0)
      base_spec = getattr(getattr(jax.typeof(per_stage_vals[0]), "sharding", None), "spec", None)
      stage_spec = P("stage", *(tuple(base_spec) if base_spec is not None else (None,) * per_stage_vals[0].ndim))
      return jax.device_put(stacked, NamedSharding(mesh, stage_spec))

    stacked_params = jax.tree.map(
        _stack_and_shard,
        tmpl_params,
        *raw_params_list,
        is_leaf=lambda x: isinstance(x, nnx.Variable),
    )
    stacked_rest = jax.tree.map(
        _stack_and_shard,
        tmpl_rest,
        *raw_rest_list,
        is_leaf=lambda x: isinstance(x, nnx.Variable),
    )
  return gdef, tmpl_params, tmpl_rest, stacked_params, stacked_rest


def _seed_moe_biases(tmpl_rest, stacked_rest, num_stages: int):
  """Populates `MoEBiasVar` arrays with distinct non-zero values across stages and experts."""
  rng = np.random.default_rng(99)

  def _maybe_fill(tmpl_node, arr):
    if isinstance(tmpl_node, moe.MoEBiasVar) and isinstance(arr, jax.Array):
      vals = jnp.asarray(rng.uniform(-0.05, 0.05, size=arr.shape), dtype=arr.dtype)
      sharding = getattr(jax.typeof(arr), "sharding", None)
      return jax.device_put(vals, sharding) if sharding is not None else vals
    return arr

  return jax.tree.map(_maybe_fill, tmpl_rest, stacked_rest, is_leaf=lambda x: isinstance(x, nnx.Variable))


def _assert_grads_parity(
    test_case: absltest.TestCase,
    actual_tree,
    expected_tree,
    *,
    dtype: str,
    label: str = "",
    bf16_tol: float = 1e-3,
):
  """Asserts elementwise and relative-L2 parity on every leaf in `actual_tree` vs `expected_tree`."""
  tol = 1e-5 if dtype == "float32" else bf16_tol
  actual_leaves = jax.tree_util.tree_leaves_with_path(actual_tree)
  expected_leaves = jax.tree_util.tree_leaves_with_path(expected_tree)
  test_case.assertEqual(len(actual_leaves), len(expected_leaves))
  for (path, act), (_, exp) in zip(actual_leaves, expected_leaves, strict=True):
    path_str = "/".join(str(getattr(p, "key", getattr(p, "name", p))) for p in path)
    act_f32 = np.asarray(act, dtype=np.float32)
    exp_f32 = np.asarray(exp, dtype=np.float32)
    test_case.assertEqual(act_f32.shape, exp_f32.shape, msg=f"{label} shape mismatch at {path_str}")
    test_case.assertTrue(np.all(np.isfinite(act_f32)), msg=f"{label} non-finite values at {path_str}")
    diff_norm = float(np.linalg.norm(act_f32 - exp_f32))
    ref_norm = float(np.linalg.norm(exp_f32))
    rel_l2 = diff_norm / max(ref_norm, 1e-8)
    max_abs = float(np.max(np.abs(act_f32 - exp_f32))) if act_f32.size else 0.0
    scale = max(float(np.max(np.abs(exp_f32))) if exp_f32.size else 0.0, 1.0)
    test_case.assertLessEqual(
        rel_l2,
        tol,
        msg=f"{label} rel_l2={rel_l2:.3e} > {tol} at {path_str} (max_abs={max_abs:.3e})",
    )
    test_case.assertLessEqual(
        max_abs,
        tol * scale,
        msg=f"{label} max_abs={max_abs:.3e} > {tol * scale:.3e} at {path_str} (rel_l2={rel_l2:.3e})",
    )


def _run_stage_scan_coupled_vs_split(
    cfg,
    mesh: Mesh,
    gdef,
    tmpl_params,
    tmpl_rest,
    stacked_params,
    stacked_rest,
    call_stage_fn,
    num_microbatches: int = 2,
    lb_scale: float = 0.05,
):
  """Runs coupled `jax.vjp` vs `split(B) + W` inside `checkpoint` + `vmap('stage')` + `lax.scan`."""
  num_stages = cfg.ici_pipeline_parallelism
  intra_devices = jax.device_count() // num_stages
  stage_batch = int(cfg.per_device_batch_size * intra_devices)
  seq_len = cfg.max_target_length
  emb_dim = cfg.base_emb_dim
  act_dtype = jnp.float32 if cfg.dtype == "float32" else jnp.bfloat16

  act_spec = P("stage", ("data", "fsdp", "expert"), None, None)
  act_sharding = NamedSharding(mesh, act_spec)

  xs = []
  dys = []
  for m in range(num_microbatches):
    xm = jax.random.normal(jax.random.PRNGKey(500 + m), (num_stages, stage_batch, seq_len, emb_dim), dtype=act_dtype)
    dym = jax.random.normal(jax.random.PRNGKey(600 + m), (num_stages, stage_batch, seq_len, emb_dim), dtype=act_dtype)
    xs.append(jax.device_put(xm, act_sharding))
    dys.append(jax.device_put(dym, act_sharding))
  xs_scan = jnp.stack(xs, axis=0)
  dys_scan = jnp.stack(dys, axis=0)

  def _single_stage_pure(p_raw, r_raw, x_s):
    p_vars = _inject_raw_arrays(tmpl_params, p_raw)
    r_vars = _inject_raw_arrays(tmpl_rest, r_raw)
    mod = nnx.merge(gdef, p_vars, r_vars)
    out_s = call_stage_fn(mod, x_s)
    inter_state = nnx.state(mod, nnx.Intermediate)
    lb_s = _sum_sown_lb_loss(inter_state)
    return out_s, lb_s

  with jax.set_mesh(mesh), nn_partitioning.axis_rules(cfg.logical_axis_rules):
    # 1. Record per-stage slot shapes and sharding specs via eval_shape.
    with zbv_ops.record_scope() as records:
      _ = jax.eval_shape(
          _single_stage_pure,
          jax.tree.map(lambda a: a[0], stacked_params),
          jax.tree.map(lambda a: a[0], stacked_rest),
          xs[0][0],
      )
    slots_zero = zbv_ops.make_slots(records, num_stages=num_stages)
    specs_tree = zbv_ops.slot_specs(records, stage_axis="stage")
    slots_zero = jax.tree.map(
        lambda arr, sp: jax.device_put(arr, NamedSharding(mesh, sp)) if sp is not None else arr,
        slots_zero,
        specs_tree,
    )

    # 2. Coupled reference under checkpoint + vmap("stage") + lax.scan.
    @jax.jit
    def run_coupled(params_in, rest_in, xs_in, dys_in):
      grad_acc0 = jax.tree.map(lambda p: jnp.zeros_like(p, dtype=jnp.float32), params_in)

      def scan_body(grad_acc, carry_in):
        x_m, dy_m = carry_in

        def stage_coupled(p_s, r_s, x_s, dy_s):
          fn = jax.checkpoint(lambda xx, pp: _single_stage_pure(pp, r_s, xx), prevent_cse=False)
          (y_s, lb_s), vjp_fn = jax.vjp(fn, x_s, p_s)
          dx_s, dp_s = vjp_fn((dy_s, jnp.asarray(lb_scale, dtype=lb_s.dtype)))
          return y_s, lb_s, dx_s, dp_s

        y_m, lb_m, dx_m, dp_m = jax.vmap(stage_coupled, spmd_axis_name="stage")(params_in, rest_in, x_m, dy_m)
        grad_acc = jax.tree.map(lambda a, d: a + d.astype(jnp.float32), grad_acc, dp_m)
        return grad_acc, (y_m, lb_m, dx_m)

      return jax.lax.scan(scan_body, grad_acc0, (xs_in, dys_in))

    # 3. Split B + W under checkpoint + vmap("stage") + lax.scan (with explicit FIFO buffer).
    @jax.jit
    def run_split(params_in, rest_in, xs_in, dys_in, slots_in):
      grad_acc0 = jax.tree.map(lambda p: jnp.zeros_like(p, dtype=jnp.float32), params_in)
      # Two-slot per-stage FIFO [2, S, ...] exercising scan-carried MoE cotangent tapes.
      fifo0 = jax.tree.map(lambda s: jnp.stack([s, s], axis=0), slots_in)

      def scan_body(carry, step_in):
        grad_acc, fifo, idx = carry
        x_m, dy_m = step_in

        def stage_b(p_s, r_s, x_s, dy_s, sl_s):
          def _b_fn(xx, pp, sl):
            with zbv_ops.b_scope(sl):
              return _single_stage_pure(pp, r_s, xx)

          (y_s, lb_s), vjp_fn = jax.vjp(jax.checkpoint(_b_fn, prevent_cse=False), x_s, p_s, sl_s)
          dx_s, dp_small_s, tape_s = vjp_fn((dy_s, jnp.asarray(lb_scale, dtype=lb_s.dtype)))
          return y_s, lb_s, dx_s, dp_small_s, tape_s

        y_m, lb_m, dx_m, dp_small_m, tape_m = jax.vmap(stage_b, spmd_axis_name="stage")(
            params_in, rest_in, x_m, dy_m, slots_in
        )
        slot_idx = idx % 2
        fifo = jax.tree.map(lambda f, t: f.at[slot_idx].set(t), fifo, tape_m)
        popped_tape = jax.tree.map(lambda f: f[slot_idx], fifo)

        # Note: pass dummy per-stage x_s matching x_m sharding so stage_w signature matches stage_b.
        def stage_w_sharded(p_s, r_s, x_dummy_s, t_s):
          def _w_loss(pp):
            with zbv_ops.w_scope(t_s):
              _ = _single_stage_pure(pp, r_s, x_dummy_s)
              return zbv_ops.w_contrib()

          return jax.grad(_w_loss)(p_s)

        dw_m = jax.vmap(stage_w_sharded, spmd_axis_name="stage")(params_in, rest_in, x_m, popped_tape)
        grad_acc = jax.tree.map(
            lambda a, ds, dw: a + ds.astype(jnp.float32) + dw.astype(jnp.float32),
            grad_acc,
            dp_small_m,
            dw_m,
        )
        return (grad_acc, fifo, idx + 1), (y_m, lb_m, dx_m, dp_small_m, dw_m)

      (grad_total, _, _), outs = jax.lax.scan(scan_body, (grad_acc0, fifo0, jnp.int32(0)), (xs_in, dys_in))
      return grad_total, outs

    grad_cpl, (y_cpl, lb_cpl, dx_cpl) = run_coupled(stacked_params, stacked_rest, xs_scan, dys_scan)
    grad_sp, (y_sp, lb_sp, dx_sp, dp_small_sp, dw_sp) = run_split(
        stacked_params, stacked_rest, xs_scan, dys_scan, slots_zero
    )
    return (grad_cpl, y_cpl, lb_cpl, dx_cpl), (grad_sp, y_sp, lb_sp, dx_sp, dp_small_sp, dw_sp), records


class ZbvMoeEpCpuTest(parameterized.TestCase):
  """8-CPU SPMD verification of routed MoE `shard_map` cotangent-tape B/W splitting."""

  def setUp(self):
    super().setUp()
    if len(jax.devices()) < 8:
      self.skipTest(f"Requires >= 8 devices for PP+EP SPMD tests, found {len(jax.devices())}")

  def test_inactive_jaxpr_identical(self):
    """When `zbv_ops.active() is None`, `RoutedMoE` traces to an identical jaxpr."""
    with _use_device_subset(8):
      cfg = _make_moe_config("inactive_jaxpr", pp=2, ep=4, fsdp=1, dtype="float32")
      mesh = Mesh(maxtext_utils.create_device_mesh(cfg), cfg.mesh_axes)
      with jax.set_mesh(mesh), nn_partitioning.axis_rules(cfg.logical_axis_rules):
        mod = moe.RoutedMoE(
            config=cfg,
            num_experts=cfg.num_experts,
            num_experts_per_tok=cfg.num_experts_per_tok,
            mesh=mesh,
            kernel_init=nd_dense_init(1.0, "fan_in", "truncated_normal"),
            kernel_axes=("embed_moe", None),
            intermediate_dim=cfg.moe_mlp_dim,
            dtype=cfg.dtype,
            weight_dtype=cfg.weight_dtype,
            rngs=nnx.Rngs(params=0),
        )
        gdef, params, rest = nnx.split(mod, nnx.Param, ...)
        p_raw = _extract_raw_arrays(params)
        r_raw = _extract_raw_arrays(rest)
        x = jax.random.normal(jax.random.PRNGKey(0), (8, cfg.max_target_length, cfg.base_emb_dim))

        def fwd(p, inp):
          m = nnx.merge(gdef, _inject_raw_arrays(params, p), _inject_raw_arrays(rest, r_raw))
          return m(inp)[0]

        self.assertIsNone(zbv_ops.active())
        jaxpr_default = jax.make_jaxpr(fwd)(p_raw, x)
        with mock.patch.object(moe, "zbv_ops", None):
          jaxpr_no_zbv = jax.make_jaxpr(fwd)(p_raw, x)
        self.assertEqual(len(jaxpr_default.jaxpr.eqns), len(jaxpr_no_zbv.jaxpr.eqns))
        self.assertEqual(
            [e.primitive.name for e in jaxpr_default.jaxpr.eqns],
            [e.primitive.name for e in jaxpr_no_zbv.jaxpr.eqns],
        )

  @parameterized.named_parameters(
      ("separate_wi", False, 6),
      ("prefused_wi", True, 5),
  )
  def test_tape_deduplicates_shared_wi_lhs_and_group_sizes(self, prefuse_wi: bool, expected_leaves: int):
    """MoE tape stores shared `dispatched_tokens` `lhs` and `group_sizes_f32` only once per `RoutedMoE`."""
    with _use_device_subset(8):
      cfg = _make_moe_config("dedup_tape", pp=2, ep=2, fsdp=2, dtype="bfloat16", prefuse_moe_weights=prefuse_wi)
      mesh = Mesh(maxtext_utils.create_device_mesh(cfg), cfg.mesh_axes)

      def _factory(rngs):
        return moe.RoutedMoE(
            config=cfg,
            num_experts=cfg.num_experts,
            num_experts_per_tok=cfg.num_experts_per_tok,
            mesh=mesh,
            kernel_init=nd_dense_init(1.0, "fan_in", "truncated_normal"),
            kernel_axes=("embed_moe", None),
            intermediate_dim=cfg.moe_mlp_dim,
            dtype=jnp.bfloat16,
            weight_dtype=jnp.float32,
            rngs=rngs,
        )

      gdef, tmpl_p, tmpl_r, stacked_p, stacked_r = _create_stage_stacked_module(_factory, 2, mesh, cfg.logical_axis_rules)
      x0 = jnp.ones((8, cfg.max_target_length, cfg.base_emb_dim), dtype=jnp.bfloat16)
      with jax.set_mesh(mesh), nn_partitioning.axis_rules(cfg.logical_axis_rules):
        with zbv_ops.record_scope() as records:
          _ = jax.eval_shape(
              lambda p, r, x: nnx.merge(gdef, _inject_raw_arrays(tmpl_p, p), _inject_raw_arrays(tmpl_r, r))(x)[0],
              jax.tree.map(lambda a: a[0], stacked_p),
              jax.tree.map(lambda a: a[0], stacked_r),
              x0,
          )
      # Record 0 is GateLogit (`dot_general`), Record 1 is RoutedMoE (`custom` deduplicated tuple).
      self.assertLen(records, 2)
      moe_rec = records[1]
      self.assertEqual(moe_rec.kind, "custom")
      self.assertLen(moe_rec.slot_avals, expected_leaves)
      # Leading shard dim of every MoE slot leaf must equal intra-stage shard count (EP=2 * FSDP=2 = 4).
      for aval in moe_rec.slot_avals:
        self.assertEqual(aval.shape[0], 4)
      # Last leaf is group_sizes_f32 in float32.
      self.assertEqual(moe_rec.slot_avals[-1].dtype, jnp.float32)
      stage_specs = zbv_ops.slot_specs(records, stage_axis="stage")[1]
      for sp in stage_specs:
        self.assertEqual(sp[0], "stage")
        self.assertEqual(sp[1], ("fsdp", "expert"))

  @parameterized.named_parameters(
      ("pp2_ep4_fp32", 2, 4, 1, "float32", False, False),
      ("pp2_ep4_bf16", 2, 4, 1, "bfloat16", False, False),
      ("pp2_ep2_fsdp2_fp32", 2, 2, 2, "float32", False, True),
      ("pp2_ep2_fsdp2_bf16", 2, 2, 2, "bfloat16", False, False),
      ("pp2_ep2_fsdp2_prefused_fp32", 2, 2, 2, "float32", True, False),
  )
  def test_routed_moe_ep_split_bw_parity(
      self,
      pp: int,
      ep: int,
      fsdp: int,
      dtype: str,
      prefuse_wi: bool,
      mlp_bias: bool,
  ):
    """Verifies `RoutedMoE` `split(B) + W` vs coupled `jax.vjp` parity under `checkpoint`+`vmap`+`scan`."""
    with _use_device_subset(8):
      cfg = _make_moe_config(
          f"rmoe_{pp}_{ep}_{fsdp}_{dtype}",
          pp=pp,
          ep=ep,
          fsdp=fsdp,
          dtype=dtype,
          prefuse_moe_weights=prefuse_wi,
          mlp_bias=mlp_bias,
      )
      mesh = Mesh(maxtext_utils.create_device_mesh(cfg), cfg.mesh_axes)
      act_dt = jnp.float32 if dtype == "float32" else jnp.bfloat16

      def _factory(rngs):
        return moe.RoutedMoE(
            config=cfg,
            num_experts=cfg.num_experts,
            num_experts_per_tok=cfg.num_experts_per_tok,
            mesh=mesh,
            kernel_init=nd_dense_init(1.0, "fan_in", "truncated_normal"),
            kernel_axes=("embed_moe", None),
            intermediate_dim=cfg.moe_mlp_dim,
            dtype=act_dt,
            weight_dtype=jnp.float32,
            rngs=rngs,
        )

      gdef, tmpl_p, tmpl_r, stacked_p, stacked_r = _create_stage_stacked_module(
          _factory, pp, mesh, cfg.logical_axis_rules
      )
      stacked_r = _seed_moe_biases(tmpl_r, stacked_r, pp)

      def _call_rmoe(mod, x_s):
        out, lb_loss, _ = mod(x_s)
        if lb_loss is not None:
          mod.sow(nnx.Intermediate, "moe_lb_loss", lb_loss)
        return out

      (grad_cpl, y_cpl, lb_cpl, dx_cpl), (grad_sp, y_sp, lb_sp, dx_sp, dp_small, dw_only), _ = (
          _run_stage_scan_coupled_vs_split(cfg, mesh, gdef, tmpl_p, tmpl_r, stacked_p, stacked_r, _call_rmoe)
      )
      _assert_grads_parity(self, y_sp, y_cpl, dtype=dtype, label="RoutedMoE y")
      _assert_grads_parity(self, lb_sp, lb_cpl, dtype=dtype, label="RoutedMoE lb_loss")
      _assert_grads_parity(self, dx_sp, dx_cpl, dtype=dtype, label="RoutedMoE dx")
      _assert_grads_parity(self, grad_sp, grad_cpl, dtype=dtype, label="RoutedMoE dParams")

      # Expert kernel gradients in B (`dp_small`) must be identically zero; W (`dw_only`) carries 100% of them.
      for path, val in jax.tree_util.tree_leaves_with_path(dp_small):
        keys = tuple(str(getattr(p, "key", getattr(p, "name", p))) for p in path)
        if any(k in keys for k in ("wi_0", "wi_1", "wi", "wo", "kernel")):
          self.assertEqual(float(jnp.max(jnp.abs(val))), 0.0, msg=f"Expected zero B grad for {keys}")
      for path, val in jax.tree_util.tree_leaves_with_path(dw_only):
        keys = tuple(str(getattr(p, "key", getattr(p, "name", p))) for p in path)
        if any(k in keys for k in ("wi_0", "wi_1", "wi", "wo")):
          self.assertGreater(float(jnp.max(jnp.abs(val))), 0.0, msg=f"Expected nonzero W grad for {keys}")

  @parameterized.named_parameters(
      ("deepseek_pp2_ep4_fp32", "deepseek", 2, 4, 1, "float32"),
      ("deepseek_pp2_ep4_bf16", "deepseek", 2, 4, 1, "bfloat16"),
      ("deepseek_pp2_ep2_fsdp2_fp32", "deepseek", 2, 2, 2, "float32"),
      ("deepseek_pp2_ep2_fsdp2_bf16", "deepseek", 2, 2, 2, "bfloat16"),
      ("qwen3_pp2_ep4_fp32", "qwen3_moe", 2, 4, 1, "float32"),
      ("qwen3_pp2_ep4_bf16", "qwen3_moe", 2, 4, 1, "bfloat16"),
      ("qwen3_pp2_ep2_fsdp2_fp32", "qwen3_moe", 2, 2, 2, "float32"),
      ("qwen3_pp2_ep2_fsdp2_bf16", "qwen3_moe", 2, 2, 2, "bfloat16"),
  )
  def test_decoder_moe_layers_ep_split_bw_parity(
      self,
      decoder_block: str,
      pp: int,
      ep: int,
      fsdp: int,
      dtype: str,
  ):
    """Verifies full `DeepSeekMoELayer` and `Qwen3MoeDecoderLayer` `split(B)+W` parity with `lb_loss` + `routed_bias`."""
    with _use_device_subset(8):
      cfg = _make_moe_config(
          f"{decoder_block}_{pp}_{ep}_{fsdp}_{dtype}",
          pp=pp,
          ep=ep,
          fsdp=fsdp,
          dtype=dtype,
          decoder_block=decoder_block,
          routed_bias=True,
          load_balance_loss_weight=0.01,
          use_qk_norm=True,
      )
      mesh = Mesh(maxtext_utils.create_device_mesh(cfg), cfg.mesh_axes)

      def _factory(rngs):
        if decoder_block == "deepseek":
          return deepseek.DeepSeekMoELayer(config=cfg, model_mode=MODEL_MODE_TRAIN, mesh=mesh, rngs=rngs, quant=None)
        return qwen3.Qwen3MoeDecoderLayer(config=cfg, mesh=mesh, model_mode=MODEL_MODE_TRAIN, quant=None, rngs=rngs)

      gdef, tmpl_p, tmpl_r, stacked_p, stacked_r = _create_stage_stacked_module(
          _factory, pp, mesh, cfg.logical_axis_rules
      )
      stacked_r = _seed_moe_biases(tmpl_r, stacked_r, pp)

      intra_devices = 8 // pp
      stage_batch = int(cfg.per_device_batch_size * intra_devices)
      positions = jnp.broadcast_to(
          jnp.arange(cfg.max_target_length, dtype=jnp.int32)[None, :], (stage_batch, cfg.max_target_length)
      )
      seg_ids = jnp.ones((stage_batch, cfg.max_target_length), dtype=jnp.int32)

      def _call_layer(mod, x_s):
        out = mod(x_s, seg_ids, positions, deterministic=True, model_mode=MODEL_MODE_TRAIN)
        return out[0] if isinstance(out, tuple) else out

      (grad_cpl, y_cpl, lb_cpl, dx_cpl), (grad_sp, y_sp, lb_sp, dx_sp, _, _), _ = _run_stage_scan_coupled_vs_split(
          cfg, mesh, gdef, tmpl_p, tmpl_r, stacked_p, stacked_r, _call_layer
      )
      _assert_grads_parity(self, y_sp, y_cpl, dtype=dtype, label=f"{decoder_block} y")
      _assert_grads_parity(self, lb_sp, lb_cpl, dtype=dtype, label=f"{decoder_block} lb_loss")
      _assert_grads_parity(self, dx_sp, dx_cpl, dtype=dtype, label=f"{decoder_block} dx")
      _assert_grads_parity(self, grad_sp, grad_cpl, dtype=dtype, label=f"{decoder_block} dParams")

  @parameterized.named_parameters(
      ("separate_wi", False),
      ("prefused_wi", True),
  )
  def test_routed_moe_ep4_fsdp2_check_vma_split_bw_parity(self, prefuse_wi: bool):
    """Verifies `RoutedMoE` `split(B)+W` parity under `check_vma=True` (`EP=4, FSDP=2`, `PP=1`)."""
    with _use_device_subset(8):
      cfg = _make_moe_config(
          f"rmoe_check_vma_{prefuse_wi}",
          pp=1,
          ep=4,
          fsdp=2,
          dtype="float32",
          prefuse_moe_weights=prefuse_wi,
          load_balance_loss_weight=0.0,
          extra_overrides={"check_vma": True, "base_num_decoder_layers": 1, "num_pipeline_repeats": 1},
      )
      mesh = Mesh(maxtext_utils.create_device_mesh(cfg), cfg.mesh_axes)
      with jax.set_mesh(mesh), nn_partitioning.axis_rules(cfg.logical_axis_rules):
        mod = moe.RoutedMoE(
            config=cfg,
            num_experts=cfg.num_experts,
            num_experts_per_tok=cfg.num_experts_per_tok,
            mesh=mesh,
            kernel_init=nd_dense_init(1.0, "fan_in", "truncated_normal"),
            kernel_axes=("embed_moe", None),
            intermediate_dim=cfg.moe_mlp_dim,
            dtype=jnp.float32,
            weight_dtype=jnp.float32,
            rngs=nnx.Rngs(params=42, dropout=43),
        )
        gdef, tmpl_p, tmpl_r = nnx.split(mod, _is_non_bias_param, ...)
        p_raw = _extract_raw_arrays(tmpl_p)
        r_raw = _extract_raw_arrays(tmpl_r)
        act_sharding = NamedSharding(mesh, P(("data", "fsdp", "expert"), None, None))
        x = jax.device_put(
            jax.random.normal(jax.random.PRNGKey(7), (16, cfg.max_target_length, cfg.base_emb_dim)), act_sharding
        )
        dy = jax.device_put(
            jax.random.normal(jax.random.PRNGKey(8), (16, cfg.max_target_length, cfg.base_emb_dim)), act_sharding
        )

        def _pure(pp, xx):
          m = nnx.merge(gdef, _inject_raw_arrays(tmpl_p, pp), _inject_raw_arrays(tmpl_r, r_raw))
          return m(xx)[0]

        with zbv_ops.record_scope() as records:
          _ = jax.eval_shape(_pure, p_raw, x)
        slots = zbv_ops.make_slots(records)
        specs = zbv_ops.slot_specs(records)
        slots = jax.tree.map(
            lambda arr, sp: jax.device_put(arr, NamedSharding(mesh, sp)) if sp is not None else arr, slots, specs
        )

        @jax.jit
        def run_cpl(pp, xx, dyy):
          y, vjp_fn = jax.vjp(_pure, pp, xx)
          dp, dx = vjp_fn(dyy)
          return y, dx, dp

        @jax.jit
        def run_sp(pp, xx, dyy, sl):
          def _bfn(p_in, x_in, s_in):
            with zbv_ops.b_scope(s_in):
              return _pure(p_in, x_in)

          y, vjp_fn = jax.vjp(_bfn, pp, xx, sl)
          dp_small, dx, tapes = vjp_fn(dyy)

          def _wloss(p_in):
            with zbv_ops.w_scope(tapes):
              _ = _pure(p_in, xx)
              return zbv_ops.w_contrib()

          dw = jax.grad(_wloss)(pp)
          dp_tot = jax.tree.map(jnp.add, dp_small, dw)
          return y, dx, dp_tot

        y_c, dx_c, dp_c = run_cpl(p_raw, x, dy)
        y_s, dx_s, dp_s = run_sp(p_raw, x, dy, slots)
        _assert_grads_parity(self, y_s, y_c, dtype="float32", label="check_vma y")
        _assert_grads_parity(self, dx_s, dx_c, dtype="float32", label="check_vma dx")
        _assert_grads_parity(self, dp_s, dp_c, dtype="float32", label="check_vma dParams")

  def test_unsupported_moe_branch_falls_back_cleanly_to_coupled_b(self):
    """Unsupported MoE modes (`use_ring_of_experts=True`) fall back to coupled dW in B and 0-op W."""
    with _use_device_subset(8):
      cfg = _make_moe_config(
          "roe_fallback",
          pp=2,
          ep=4,
          fsdp=1,
          dtype="float32",
          extra_overrides={"use_ring_of_experts": True, "ragged_buffer_factor": -1.0},
      )
      mesh = Mesh(maxtext_utils.create_device_mesh(cfg), cfg.mesh_axes)

      def _factory(rngs):
        return moe.RoutedMoE(
            config=cfg,
            num_experts=cfg.num_experts,
            num_experts_per_tok=cfg.num_experts_per_tok,
            mesh=mesh,
            kernel_init=nd_dense_init(1.0, "fan_in", "truncated_normal"),
            kernel_axes=("embed_moe", None),
            intermediate_dim=cfg.moe_mlp_dim,
            dtype=jnp.float32,
            weight_dtype=jnp.float32,
            rngs=rngs,
        )

      gdef, tmpl_p, tmpl_r, stacked_p, stacked_r = _create_stage_stacked_module(_factory, 2, mesh, cfg.logical_axis_rules)
      (grad_cpl, _, _, dx_cpl), (grad_sp, _, _, dx_sp, _, _), recs = _run_stage_scan_coupled_vs_split(
          cfg, mesh, gdef, tmpl_p, tmpl_r, stacked_p, stacked_r, lambda mod, x_s: mod(x_s)[0]
      )
      # Only GateLogit (`dot_general`) is recorded; RoutedMoE falls back to coupled dW in B.
      self.assertLen(recs, 1)
      self.assertEqual(recs[0].kind, "dot_general")
      _assert_grads_parity(self, dx_sp, dx_cpl, dtype="float32", label="RoE fallback dx")
      _assert_grads_parity(self, grad_sp, grad_cpl, dtype="float32", label="RoE fallback dParams")

  def test_cpu_lowered_hlo_and_jaxpr_op_partition(self):
    """Verifies `B` has zero wgrad (`DRHS`) ops and `W` has zero `ragged-all-to-all`/`all-to-all` ops."""
    with _use_device_subset(8):
      cfg = _make_moe_config("hlo_partition", pp=2, ep=4, fsdp=1, dtype="float32")
      mesh = Mesh(maxtext_utils.create_device_mesh(cfg), cfg.mesh_axes)

      def _factory(rngs):
        return moe.RoutedMoE(
            config=cfg,
            num_experts=cfg.num_experts,
            num_experts_per_tok=cfg.num_experts_per_tok,
            mesh=mesh,
            kernel_init=nd_dense_init(1.0, "fan_in", "truncated_normal"),
            kernel_axes=("embed_moe", None),
            intermediate_dim=cfg.moe_mlp_dim,
            dtype=jnp.float32,
            weight_dtype=jnp.float32,
            rngs=rngs,
        )

      gdef, tmpl_p, tmpl_r, stacked_p, stacked_r = _create_stage_stacked_module(_factory, 2, mesh, cfg.logical_axis_rules)
      act_sharding = NamedSharding(mesh, P("stage", ("data", "fsdp", "expert"), None, None))
      x = jax.device_put(
          jax.random.normal(jax.random.PRNGKey(1), (2, 8, cfg.max_target_length, cfg.base_emb_dim)), act_sharding
      )
      dy = jax.device_put(
          jax.random.normal(jax.random.PRNGKey(2), (2, 8, cfg.max_target_length, cfg.base_emb_dim)), act_sharding
      )

      def _pure(p_raw, r_raw, x_s):
        mod = nnx.merge(gdef, _inject_raw_arrays(tmpl_p, p_raw), _inject_raw_arrays(tmpl_r, r_raw))
        return mod(x_s)[0]

      with jax.set_mesh(mesh), nn_partitioning.axis_rules(cfg.logical_axis_rules):
        with zbv_ops.record_scope() as records:
          _ = jax.eval_shape(
              _pure, jax.tree.map(lambda a: a[0], stacked_p), jax.tree.map(lambda a: a[0], stacked_r), x[0]
          )
        slots = zbv_ops.make_slots(records, num_stages=2)
        specs = zbv_ops.slot_specs(records, stage_axis="stage")
        slots = jax.tree.map(
            lambda arr, sp: jax.device_put(arr, NamedSharding(mesh, sp)) if sp is not None else arr, slots, specs
        )

        def b_all(p_in, r_in, x_in, dy_in, sl_in):
          def b_one(p_s, r_s, x_s, dy_s, sl_s):
            def _fn(xx, pp, sl):
              with zbv_ops.b_scope(sl):
                return _pure(pp, r_s, xx)

            _, vjp_fn = jax.vjp(_fn, x_s, p_s, sl_s)
            return vjp_fn(dy_s)

          return jax.vmap(b_one, spmd_axis_name="stage")(p_in, r_in, x_in, dy_in, sl_in)

        def w_all(p_in, r_in, x_in, t_in):
          def w_one(p_s, r_s, x_s, t_s):
            def _fn(pp):
              with zbv_ops.w_scope(t_s):
                _ = _pure(pp, r_s, x_s)
                return zbv_ops.w_contrib()

            return jax.grad(_fn)(p_s)

          return jax.vmap(w_one, spmd_axis_name="stage")(p_in, r_in, x_in, t_in)

        def _is_drhs_ragged_dot(eqn):
          dims = eqn.params.get("ragged_dot_dimension_numbers")
          return dims is not None and not tuple(dims.rhs_group_dimensions)

        def _is_fwd_or_dlhs_ragged_dot(eqn):
          dims = eqn.params.get("ragged_dot_dimension_numbers")
          return dims is not None and tuple(dims.rhs_group_dimensions) == (0,)

        b_jaxpr = jax.make_jaxpr(b_all)(stacked_p, stacked_r, x, dy, slots)
        _, _, tapes = jax.jit(b_all)(stacked_p, stacked_r, x, dy, slots)
        w_jaxpr = jax.make_jaxpr(w_all)(stacked_p, stacked_r, x, tapes)

        # B must contain zero DRHS (wgrad) ragged_dot_general ops, and >0 ragged_all_to_all ops.
        self.assertEqual(_count_jaxpr_prim(b_jaxpr, "ragged_dot_general", _is_drhs_ragged_dot), 0)
        self.assertGreater(_count_jaxpr_prim(b_jaxpr, "ragged_all_to_all"), 0)

        # W must contain zero ragged_all_to_all, zero fwd/DLHS ragged_dot_general, and 3 DRHS ops (wi_0, wi_1, wo).
        self.assertEqual(_count_jaxpr_prim(w_jaxpr, "ragged_all_to_all"), 0)
        self.assertEqual(_count_jaxpr_prim(w_jaxpr, "ragged_dot_general", _is_fwd_or_dlhs_ragged_dot), 0)
        self.assertEqual(_count_jaxpr_prim(w_jaxpr, "ragged_dot_general", _is_drhs_ragged_dot), 3)

        # Also inspect compiled XLA HLO text of W: zero all-to-all / ragged-all-to-all / all-gather collectives!
        w_hlo = jax.jit(w_all).lower(stacked_p, stacked_r, x, tapes).compile().as_text()
        self.assertNotIn("ragged-all-to-all", w_hlo)
        self.assertNotIn("all-to-all", w_hlo)


@pytest.mark.tpu_only
class ZbvMoeEpTpuTest(parameterized.TestCase):
  """TPU hardware (`PP=2, EP=2`) verification of Megablox & Tokamax GMM split-B/W parity and HLO."""

  def setUp(self):
    super().setUp()
    if jax.default_backend() != "tpu" or len(jax.devices()) < 4:
      self.skipTest("Requires >= 4 TPU devices.")

  @parameterized.named_parameters(
      ("megablox_fp32", True, False, False, "float32"),
      ("megablox_bf16", True, False, False, "bfloat16"),
      ("tokamax_v1_ragged_dot_fp32", False, True, False, "float32"),
      ("tokamax_v1_ragged_dot_bf16", False, True, False, "bfloat16"),
      ("tokamax_gmm_v2_fp32", False, True, True, "float32"),
      ("tokamax_gmm_v2_bf16", False, True, True, "bfloat16"),
  )
  def test_tpu_routed_moe_all_unquantized_gmm_backends(
      self,
      megablox: bool,
      use_tokamax_gmm: bool,
      use_gmm_v2: bool,
      dtype: str,
  ):
    """Verifies `RoutedMoE` `split(B)+W` parity across Megablox, Tokamax v1 `ragged_dot`, and Tokamax `gmm_v2`."""
    with _use_device_subset(4):
      cfg = _make_moe_config(
          f"tpu_rmoe_{megablox}_{use_tokamax_gmm}_{use_gmm_v2}_{dtype}",
          pp=2,
          ep=2,
          fsdp=1,
          dtype=dtype,
          megablox=megablox,
          use_tokamax_gmm=use_tokamax_gmm,
          use_gmm_v2=use_gmm_v2,
          seq_len=64,
      )
      mesh = Mesh(maxtext_utils.create_device_mesh(cfg), cfg.mesh_axes)
      act_dt = jnp.float32 if dtype == "float32" else jnp.bfloat16

      def _factory(rngs):
        return moe.RoutedMoE(
            config=cfg,
            num_experts=cfg.num_experts,
            num_experts_per_tok=cfg.num_experts_per_tok,
            mesh=mesh,
            kernel_init=nd_dense_init(1.0, "fan_in", "truncated_normal"),
            kernel_axes=("embed_moe", None),
            intermediate_dim=cfg.moe_mlp_dim,
            dtype=act_dt,
            weight_dtype=jnp.float32,
            rngs=rngs,
        )

      gdef, tmpl_p, tmpl_r, stacked_p, stacked_r = _create_stage_stacked_module(_factory, 2, mesh, cfg.logical_axis_rules)
      stacked_r = _seed_moe_biases(tmpl_r, stacked_r, 2)

      def _call_rmoe(mod, x_s):
        out, lb_loss, _ = mod(x_s)
        if lb_loss is not None:
          mod.sow(nnx.Intermediate, "moe_lb_loss", lb_loss)
        return out

      (grad_cpl, y_cpl, lb_cpl, dx_cpl), (grad_sp, y_sp, lb_sp, dx_sp, _, _), _ = _run_stage_scan_coupled_vs_split(
          cfg, mesh, gdef, tmpl_p, tmpl_r, stacked_p, stacked_r, _call_rmoe
      )
      _assert_grads_parity(self, y_sp, y_cpl, dtype=dtype, label="TPU RoutedMoE y")
      _assert_grads_parity(self, lb_sp, lb_cpl, dtype=dtype, label="TPU RoutedMoE lb_loss")
      _assert_grads_parity(self, dx_sp, dx_cpl, dtype=dtype, label="TPU RoutedMoE dx")
      _assert_grads_parity(self, grad_sp, grad_cpl, dtype=dtype, label="TPU RoutedMoE dParams")

  @parameterized.named_parameters(
      ("deepseek_fp32", "deepseek", "float32"),
      ("deepseek_bf16", "deepseek", "bfloat16"),
      ("qwen3_moe_fp32", "qwen3_moe", "float32"),
      ("qwen3_moe_bf16", "qwen3_moe", "bfloat16"),
  )
  def test_tpu_decoder_moe_layers_ep_parity(self, decoder_block: str, dtype: str):
    """Verifies `DeepSeekMoELayer` and `Qwen3MoeDecoderLayer` `split(B)+W` parity on TPU with `megablox=True`."""
    with _use_device_subset(4):
      cfg = _make_moe_config(
          f"tpu_{decoder_block}_{dtype}",
          pp=2,
          ep=2,
          fsdp=1,
          dtype=dtype,
          decoder_block=decoder_block,
          megablox=True,
          routed_bias=True,
          load_balance_loss_weight=0.01,
          use_qk_norm=True,
          seq_len=64,
      )
      mesh = Mesh(maxtext_utils.create_device_mesh(cfg), cfg.mesh_axes)

      def _factory(rngs):
        if decoder_block == "deepseek":
          return deepseek.DeepSeekMoELayer(config=cfg, model_mode=MODEL_MODE_TRAIN, mesh=mesh, rngs=rngs, quant=None)
        return qwen3.Qwen3MoeDecoderLayer(config=cfg, mesh=mesh, model_mode=MODEL_MODE_TRAIN, quant=None, rngs=rngs)

      gdef, tmpl_p, tmpl_r, stacked_p, stacked_r = _create_stage_stacked_module(_factory, 2, mesh, cfg.logical_axis_rules)
      stacked_r = _seed_moe_biases(tmpl_r, stacked_r, 2)
      stage_batch = int(cfg.per_device_batch_size * 2)
      positions = jnp.broadcast_to(
          jnp.arange(cfg.max_target_length, dtype=jnp.int32)[None, :], (stage_batch, cfg.max_target_length)
      )
      seg_ids = jnp.ones((stage_batch, cfg.max_target_length), dtype=jnp.int32)

      def _call_layer(mod, x_s):
        out = mod(x_s, seg_ids, positions, deterministic=True, model_mode=MODEL_MODE_TRAIN)
        return out[0] if isinstance(out, tuple) else out

      (grad_cpl, y_cpl, lb_cpl, dx_cpl), (grad_sp, y_sp, lb_sp, dx_sp, _, _), _ = _run_stage_scan_coupled_vs_split(
          cfg, mesh, gdef, tmpl_p, tmpl_r, stacked_p, stacked_r, _call_layer
      )
      _assert_grads_parity(self, y_sp, y_cpl, dtype=dtype, label=f"TPU {decoder_block} y")
      _assert_grads_parity(self, lb_sp, lb_cpl, dtype=dtype, label=f"TPU {decoder_block} lb_loss")
      # Routed MoE (`MoeBlock_0`) parameter grads match within <= 1e-5 (fp32) and <= 1e-3 (bf16).
      for (path, act), (_, exp) in zip(
          jax.tree_util.tree_leaves_with_path(grad_sp), jax.tree_util.tree_leaves_with_path(grad_cpl), strict=True
      ):
        keys = tuple(str(getattr(p, "key", getattr(p, "name", p))) for p in path)
        if "MoeBlock_0" in keys:
          _assert_grads_parity(self, act, exp, dtype=dtype, bf16_tol=1e-3, label=f"TPU {decoder_block} MoE {keys}")
      # Full decoder block chains ~12 bf16 MXU matmuls across custom_vjp boundaries (< 1 bf16 ULP = 2^-7 = 7.81e-3).
      _assert_grads_parity(self, dx_sp, dx_cpl, dtype=dtype, bf16_tol=6e-3, label=f"TPU {decoder_block} dx")
      _assert_grads_parity(self, grad_sp, grad_cpl, dtype=dtype, bf16_tol=6e-3, label=f"TPU {decoder_block} dParams")

  def test_tpu_compiled_hlo_op_partition(self):
    """Compiled TPU HLO check: `B` has zero weight-grad kernels; `W` has zero `ragged-all-to-all` and only wgrad ops."""
    with _use_device_subset(4):
      cfg = _make_moe_config("tpu_hlo_gate", pp=2, ep=2, fsdp=1, dtype="bfloat16", megablox=True, seq_len=64)
      mesh = Mesh(maxtext_utils.create_device_mesh(cfg), cfg.mesh_axes)

      def _factory(rngs):
        return moe.RoutedMoE(
            config=cfg,
            num_experts=cfg.num_experts,
            num_experts_per_tok=cfg.num_experts_per_tok,
            mesh=mesh,
            kernel_init=nd_dense_init(1.0, "fan_in", "truncated_normal"),
            kernel_axes=("embed_moe", None),
            intermediate_dim=cfg.moe_mlp_dim,
            dtype=jnp.bfloat16,
            weight_dtype=jnp.float32,
            rngs=rngs,
        )

      gdef, tmpl_p, tmpl_r, stacked_p, stacked_r = _create_stage_stacked_module(_factory, 2, mesh, cfg.logical_axis_rules)
      act_sharding = NamedSharding(mesh, P("stage", ("data", "fsdp", "expert"), None, None))
      x = jax.device_put(
          jax.random.normal(jax.random.PRNGKey(1), (2, 4, cfg.max_target_length, cfg.base_emb_dim), dtype=jnp.bfloat16),
          act_sharding,
      )
      dy = jax.device_put(
          jax.random.normal(jax.random.PRNGKey(2), (2, 4, cfg.max_target_length, cfg.base_emb_dim), dtype=jnp.bfloat16),
          act_sharding,
      )

      def _pure(p_raw, r_raw, x_s):
        mod = nnx.merge(gdef, _inject_raw_arrays(tmpl_p, p_raw), _inject_raw_arrays(tmpl_r, r_raw))
        return mod(x_s)[0]

      with jax.set_mesh(mesh), nn_partitioning.axis_rules(cfg.logical_axis_rules):
        with zbv_ops.record_scope() as records:
          _ = jax.eval_shape(
              _pure, jax.tree.map(lambda a: a[0], stacked_p), jax.tree.map(lambda a: a[0], stacked_r), x[0]
          )
        slots = zbv_ops.make_slots(records, num_stages=2)
        specs = zbv_ops.slot_specs(records, stage_axis="stage")
        slots = jax.tree.map(
            lambda arr, sp: jax.device_put(arr, NamedSharding(mesh, sp)) if sp is not None else arr, slots, specs
        )

        @jax.jit
        def b_fn(p_in, r_in, x_in, dy_in, sl_in):
          def b_one(p_s, r_s, x_s, dy_s, sl_s):
            def _fn(xx, pp, sl):
              with zbv_ops.b_scope(sl):
                return _pure(pp, r_s, xx)

            _, vjp_fn = jax.vjp(_fn, x_s, p_s, sl_s)
            return vjp_fn(dy_s)

          return jax.vmap(b_one, spmd_axis_name="stage")(p_in, r_in, x_in, dy_in, sl_in)

        @jax.jit
        def w_fn(p_in, r_in, x_in, t_in):
          def w_one(p_s, r_s, x_s, t_s):
            def _fn(pp):
              with zbv_ops.w_scope(t_s):
                _ = _pure(pp, r_s, x_s)
                return zbv_ops.w_contrib()

            return jax.grad(_fn)(p_s)

          return jax.vmap(w_one, spmd_axis_name="stage")(p_in, r_in, x_in, t_in)

        b_hlo = b_fn.lower(stacked_p, stacked_r, x, dy, slots).compile().as_text()
        _, _, tapes = b_fn(stacked_p, stacked_r, x, dy, slots)
        w_hlo = w_fn.lower(stacked_p, stacked_r, x, tapes).compile().as_text()

        # B has dispatch/combine ragged-all-to-all and 6 gmm (3 fwd + 3 dlhs), but ZERO tgmm wgrad kernels.
        self.assertGreater(len(re.findall(r"ragged-all-to-all", b_hlo)), 0)
        self.assertEqual(len(re.findall(r"%gmm(?:\.\d+)?\s*=", b_hlo)), 6)
        self.assertEqual(len(re.findall(r"%tgmm(?:\.\d+)?\s*=", b_hlo)), 0)
        self.assertEqual(len(re.findall(r"jit\(tgmm\)", b_hlo)), 0)

        # W has ZERO ragged-all-to-all / all-to-all collectives, ZERO fwd/dlhs gmm, and 3 tgmm wgrad kernels.
        self.assertEqual(len(re.findall(r"ragged-all-to-all", w_hlo)), 0)
        self.assertEqual(len(re.findall(r"all-to-all", w_hlo)), 0)
        self.assertEqual(len(re.findall(r"%gmm(?:\.\d+)?\s*=", w_hlo)), 0)
        self.assertEqual(len(re.findall(r"%tgmm(?:\.\d+)?\s*=", w_hlo)), 3)


if __name__ == "__main__":
  absltest.main()
