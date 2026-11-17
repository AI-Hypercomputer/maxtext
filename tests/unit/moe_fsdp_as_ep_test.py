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

"""Unit tests for moe_fsdp_as_ep (folding FSDP into RoutedMoE expert parallelism)."""

import contextlib
import re
import tempfile
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
from aqt.jax.v2.flax import aqt_flax
from flax import nnx
from flax.linen import partitioning as nn_partitioning
import jax
from jax.extend.core import ClosedJaxpr, Jaxpr
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
from maxtext.configs import pyconfig
from maxtext.configs import types as config_types
from maxtext.layers import initializers
from maxtext.layers import moe
from maxtext.layers import quantizations
from maxtext.utils import maxtext_utils
from maxtext.utils import sharding
import numpy as np
import pytest
from tests.utils import moe_replica_test_utils  # pylint: disable=no-name-in-module
from tests.utils.test_helpers import get_test_config_path  # pylint: disable=no-name-in-module

_SMALL_128_TILES = {
    f"{w}_tile_{phase}_{dim}": 128
    for w in ("wi", "wo")
    for phase in ("fwd", "dlhs", "drhs")
    for dim in ("batch_seq", "embed_dim", "mlp_dim")
}
_HLO_ALL_GATHER_LINE_RE = re.compile(r"^.*\ball-gather(?:-start)?\(.*$", re.MULTILINE)


def _make_mesh(cfg) -> Mesh:
  return Mesh(maxtext_utils.create_device_mesh(cfg), cfg.mesh_axes)


def _make_moe_config(tmpdir: str, **overrides):
  """Creates a minimal MoE config for moe_fsdp_as_ep tests."""
  kwargs = {
      "run_name": "moe_fsdp_as_ep_unit",
      "base_output_directory": tmpdir,
      "enable_checkpointing": False,
      "skip_jax_distributed_system": True,
      "decoder_block": "glm5",
      "base_emb_dim": 16,
      "base_mlp_dim": 16,
      "base_moe_mlp_dim": 16,
      "num_experts": 8,
      "num_experts_per_tok": 2,
      "routed_score_func": "sigmoid",
      "routed_bias": True,
      "routed_bias_update_rate": 1e-3,
      "load_balance_loss_weight": 0.0,
      "dtype": "float32",
      "weight_dtype": "float32",
      "grad_dtype": "float32",
      "matmul_precision": "highest",
      "sparse_matmul": True,
      "megablox": False,
      "use_ring_of_experts": True,
      "moe_fsdp_as_ep": True,
      "per_device_batch_size": 1,
      "max_target_length": 8,
      "n_routing_groups": 1,
      "topk_routing_group": 1,
  }
  kwargs.update(overrides)
  return pyconfig.initialize([None, get_test_config_path()], **kwargs)


def _make_routed_moe(cfg, mesh, *, quant=None):
  return moe.RoutedMoE(
      config=cfg,
      num_experts=cfg.num_experts,
      num_experts_per_tok=cfg.num_experts_per_tok,
      mesh=mesh,
      kernel_init=initializers.nd_dense_init(1.0, "fan_in", "truncated_normal"),
      kernel_axes=("embed", None),
      rngs=nnx.Rngs(params=0),
      intermediate_dim=cfg.base_moe_mlp_dim,
      weight_dtype=cfg.weight_dtype,
      dtype=cfg.dtype,
      quant=quant,
  )


def _abstract_routed_moe_parts(cfg, mesh):
  """Builds a weight-free RoutedMoE via eval_shape and returns sharded abstract args."""
  with nn_partitioning.axis_rules(cfg.logical_axis_rules):
    abs_mod = nnx.eval_shape(lambda: _make_routed_moe(cfg, mesh))
  nnx.pop(abs_mod, nnx.Intermediate)
  gdef, abs_params, abs_rest = nnx.split(abs_mod, nnx.Param, ...)
  p_sh = sharding.logical_to_mesh_sharding(nnx.get_partition_spec(abs_params), mesh, cfg.logical_axis_rules)
  r_sh = sharding.logical_to_mesh_sharding(nnx.get_partition_spec(abs_rest), mesh, cfg.logical_axis_rules)
  sh_params = jax.tree_util.tree_map(lambda l, s: jax.ShapeDtypeStruct(l.shape, l.dtype, sharding=s), abs_params, p_sh)
  sh_rest = jax.tree_util.tree_map(lambda l, s: jax.ShapeDtypeStruct(l.shape, l.dtype, sharding=s), abs_rest, r_sh)
  inp_sh = NamedSharding(
      mesh, sharding.logical_to_mesh_axes(("activation_batch", None, None), mesh, cfg.logical_axis_rules)
  )
  x_abs = jax.ShapeDtypeStruct(
      (cfg.global_batch_size_to_train_on, cfg.max_target_length, cfg.emb_dim), cfg.dtype, sharding=inp_sh
  )
  return gdef, sh_params, sh_rest, p_sh, x_abs


def _sync_nnx_params(dst_module, src_module):
  src_flat = jax.tree_util.tree_leaves(nnx.state(src_module, nnx.Param))
  dst_leaves, dst_treedef = jax.tree_util.tree_flatten(nnx.state(dst_module, nnx.Param))
  new_leaves = [jnp.asarray(np.asarray(s), dtype=d.dtype) for d, s in zip(dst_leaves, src_flat, strict=True)]
  nnx.update(dst_module, jax.tree_util.tree_unflatten(dst_treedef, new_leaves))


def _run_sharded_fwd_bwd(mod, inp, mesh, rules):
  """Places params and input on their declared shardings and runs jitted value_and_grad."""
  nnx.pop(mod, nnx.Intermediate)
  gdef, params, rest = nnx.split(mod, nnx.Param, ...)
  param_shardings = sharding.logical_to_mesh_sharding(nnx.get_partition_spec(params), mesh, rules)
  params = jax.device_put(params, param_shardings)
  inp = jax.device_put(
      inp, NamedSharding(mesh, sharding.logical_to_mesh_axes(("activation_batch", None, None), mesh, rules))
  )

  def _loss(p, x_in):
    out, lb_loss, _ = nnx.merge(gdef, p, rest, copy=True)(x_in)
    loss = jnp.mean(out.astype(jnp.float32) ** 2)
    return (loss + lb_loss.astype(jnp.float32) if lb_loss is not None else loss), out

  def _step(p, x_in):
    (loss, out), (gp, gx) = jax.value_and_grad(_loss, argnums=(0, 1), has_aux=True)(p, x_in)
    return loss, out, jax.tree_util.tree_map(jax.lax.with_sharding_constraint, gp, param_shardings), gx

  return jax.jit(_step)(params, inp)


def _assert_fwd_bwd_close(res_opt, res_ref, *, atol: float, rtol: float, exact_output: bool = False):
  """Asserts loss, output, input grad, and every parameter grad match between opt and ref."""
  loss_opt, out_opt, gp_opt, gx_opt = res_opt
  loss_ref, out_ref, gp_ref, gx_ref = res_ref
  if exact_output:
    np.testing.assert_array_equal(np.asarray(out_opt), np.asarray(out_ref))
  else:
    np.testing.assert_allclose(np.asarray(out_opt, np.float32), np.asarray(out_ref, np.float32), atol=atol, rtol=rtol)
  np.testing.assert_allclose(np.asarray(loss_opt, np.float32), np.asarray(loss_ref, np.float32), atol=atol, rtol=rtol)
  np.testing.assert_allclose(np.asarray(gx_opt, np.float32), np.asarray(gx_ref, np.float32), atol=atol, rtol=rtol)
  for (k_opt, v_opt), (k_ref, v_ref) in zip(nnx.to_flat_state(gp_opt), nnx.to_flat_state(gp_ref), strict=True):
    assert k_opt == k_ref
    np.testing.assert_allclose(
        np.asarray(v_opt[...], np.float32),
        np.asarray(v_ref[...], np.float32),
        atol=atol,
        rtol=rtol,
        err_msg=f"grad {k_opt}",
    )


def _run_parity_pair(
    cfg_ref, cfg_opt, *, seed: int, atol: float, rtol: float, emulate_ra2a: bool = False, skew_bias=None
):
  """Runs sharded fwd+bwd parity between baseline and moe_fsdp_as_ep with synchronized weights."""
  mesh = _make_mesh(cfg_opt)
  x = jax.random.normal(
      jax.random.PRNGKey(seed),
      (cfg_opt.global_batch_size_to_train_on, cfg_opt.max_target_length, cfg_opt.emb_dim),
      dtype=cfg_opt.dtype,
  )
  ra2a_ctx = (
      mock.patch.object(jax.lax, "ragged_all_to_all", side_effect=moe_replica_test_utils.emulated_ragged_all_to_all)
      if emulate_ra2a
      else contextlib.nullcontext()
  )
  with ra2a_ctx, jax.set_mesh(mesh), nn_partitioning.axis_rules(cfg_opt.logical_axis_rules):
    mod_ref = _make_routed_moe(cfg_ref, mesh)
    mod_opt = _make_routed_moe(cfg_opt, mesh)
    if skew_bias is not None:
      bias_arr = jnp.asarray(skew_bias, dtype=mod_ref.gate.bias[...].dtype)
      mod_ref.gate.bias[...] = bias_arr
      mod_opt.gate.bias[...] = bias_arr
    _sync_nnx_params(mod_opt, mod_ref)
    res_ref = _run_sharded_fwd_bwd(mod_ref, x, mesh, cfg_ref.logical_axis_rules)
    res_opt = _run_sharded_fwd_bwd(mod_opt, x, mesh, cfg_opt.logical_axis_rules)
  _assert_fwd_bwd_close(res_opt, res_ref, atol=atol, rtol=rtol, exact_output=skew_bias is not None)


def _collect_ra2a_and_shard_map(jaxpr):
  """Recursively collects ragged_all_to_all axes and shard_map weight in_specs from a jaxpr."""
  ra2a_axes, shard_map_in_specs = [], []
  for eqn in jaxpr.eqns:
    if eqn.primitive.name == "ragged_all_to_all":
      ax = eqn.params["axis_name"]
      ra2a_axes.append((ax,) if isinstance(ax, str) else tuple(ax))
    elif eqn.primitive.name == "shard_map":
      shard_map_in_specs.append([(tuple(v.aval.shape), sp) for v, sp in zip(eqn.invars, eqn.params["in_specs"])])
    for sub in jax.tree_util.tree_leaves(eqn.params, is_leaf=lambda p: isinstance(p, (Jaxpr, ClosedJaxpr))):
      if isinstance(sub, (Jaxpr, ClosedJaxpr)):
        sub_ra2a, sub_specs = _collect_ra2a_and_shard_map(sub.jaxpr if isinstance(sub, ClosedJaxpr) else sub)
        ra2a_axes.extend(sub_ra2a)
        shard_map_in_specs.extend(sub_specs)
  return ra2a_axes, shard_map_in_specs


class MoeFsdpAsEpConfigAndInitTest(parameterized.TestCase):
  """Weight-free config validation, defaults, and RoutedMoE init/call-time checks."""

  # pylint: disable=protected-access

  def test_defaults_axis_rule_and_ep_enabled(self):
    """moe_fsdp_as_ep defaults False (including glm5.2-744b), exp_fsdp_ep is synced, and ep_enabled honors it."""
    self.assertIn(["exp_fsdp_ep", ["expert", "fsdp"]], config_types.DEFAULT_LOGICAL_AXIS_RULES)
    with tempfile.TemporaryDirectory() as tmpdir:
      base_kw = {
          "run_name": "d",
          "base_output_directory": tmpdir,
          "enable_checkpointing": False,
          "skip_jax_distributed_system": True,
      }
      cfg_base = pyconfig.initialize([None, get_test_config_path()], **base_kw)
      self.assertFalse(cfg_base.moe_fsdp_as_ep)
      self.assertIn(("exp_fsdp_ep", ("expert", "fsdp")), cfg_base.logical_axis_rules)

      cfg_glm = pyconfig.initialize(
          [None, get_test_config_path()], model_name="glm5.2-744b", override_model_config=True, **base_kw
      )
      self.assertFalse(cfg_glm.moe_fsdp_as_ep)

      # With expert=1 and fsdp=4, moe_fsdp_as_ep=True enables EP so EP flags like ragged_buffer_factor work.
      cfg_ep1 = _make_moe_config(
          tmpdir, ici_expert_parallelism=1, ici_fsdp_parallelism=4, ragged_buffer_factor=1.5, use_ring_of_experts=False
      )
      self.assertTrue(config_types.ep_enabled(cfg_ep1))
      self.assertEqual(cfg_ep1.ragged_buffer_factor, 1.5)

  @parameterized.named_parameters(
      ("num_experts_1", {"num_experts": 1, "use_ring_of_experts": False}, "num_experts > 1"),
      ("sparse_matmul_false", {"sparse_matmul": False, "use_ring_of_experts": False}, "sparse_matmul=True"),
      ("expert_on_fsdp_ep", {"custom_mesh_and_rule": "expert-on-fsdp-ep"}, "expert-on-fsdp-ep"),
      ("tp_as_ep", {"custom_mesh_and_rule": "tp-as-ep", "ici_tensor_parallelism": 2}, "custom_mesh_and_rule=''"),
      ("custom_eval_rule", {"custom_mesh_and_rule_for_eval": "cp-as-ep"}, "custom_mesh_and_rule_for_eval=''"),
      (
          "missing_exp_fsdp_ep",
          {"override_logical_axis_rules": True, "logical_axis_rules": [["exp", "expert"], ["embed_moe", "fsdp"]]},
          "exp_fsdp_ep",
      ),
      ("vllm_attention", {"attention": "vllm_rpa"}, "non-vLLM attention"),
      (
          "serve_fp8_quant",
          {"quantization": "serve_fp8_weight", "weight_dtype": "float8_e4m3fn", "use_qwix_quantization": False},
          "serve_fp8_weight",
      ),
      ("shard_exp_on_fsdp", {"shard_exp_on_fsdp": True}, "shard_exp_on_fsdp=False"),
      (
          "shard_embed_moe_on_fsdp",
          {
              "shard_embed_moe_on_fsdp": True,
              "quantization": "fp8_full",
              "weight_quantization_calibration_method": "absmax",
          },
          "shard_embed_moe_on_fsdp=False",
      ),
      ("use_2d_fsdp_sharding", {"use_2d_fsdp_sharding": True}, "use_2d_fsdp_sharding=False"),
      ("enable_batch_split", {"enable_batch_split": True, "scan_layers": True}, "enable_batch_split=False"),
      ("moe_flat_fsdp_weights", {"moe_flat_fsdp_weights": True}, "moe_flat_fsdp_weights=False"),
      ("moe_gmm_fusion_mode", {"moe_gmm_fusion_mode": "swiglu_fwd"}, "moe_gmm_fusion_mode='none'"),
      ("two_stage_all_gather", {"moe_fsdp_use_two_stage_all_gather": True}, "moe_fsdp_use_two_stage_all_gather=False"),
      (
          "prefetch_fsdp_weights",
          {"prefetch_fsdp_weights": True, "scan_layers": True, "remat_policy": "full"},
          "prefetch_fsdp_weights=False",
      ),
      (
          "save_fsdp_gathered_weights",
          {"save_fsdp_gathered_weights": True, "scan_layers": True, "remat_policy": "full"},
          "save_fsdp_gathered_weights=False",
      ),
      ("mlp_bias", {"mlp_bias": True}, "mlp_bias=False"),
      ("pin_sc_all_gathers", {"moe_pin_sparse_core_all_gathers": True}, "moe_pin_sparse_core_all_gathers=False"),
      ("pin_sc_fsdp_ag", {"moe_pin_sparse_core_fsdp_all_gathers": True}, "moe_pin_sparse_core_fsdp_all_gathers=False"),
      ("dcn_fsdp_gt_1", {"dcn_fsdp_parallelism": 2}, "dcn_fsdp_parallelism=1"),
      ("ici_fsdp_1", {"ici_fsdp_parallelism": 1, "ici_expert_parallelism": 2}, "ici_fsdp_parallelism != 1"),
      ("indivisible_experts", {"num_experts": 6}, "divisible by expert \\* fsdp"),
  )
  def test_config_validation_rejects_incompatible_settings(self, overrides, error_regex):
    """Static Pydantic validator rejects unsupported settings when moe_fsdp_as_ep=True."""
    with tempfile.TemporaryDirectory() as tmpdir:
      base_overrides = {"ici_expert_parallelism": 2, "ici_fsdp_parallelism": 2, **overrides}
      with self.assertRaisesRegex(ValueError, error_regex):
        _make_moe_config(tmpdir, **base_overrides)

  def test_init_and_call_time_validation_and_sharding_specs(self):
    """Verifies active sharding specs, axis filtering, and fail-fast mesh/runtime checks via eval_shape."""
    n_dev = jax.device_count()
    if n_dev < 4 or n_dev % 2 != 0:
      self.skipTest(f"Requires >= 4 even devices (got {n_dev})")

    with tempfile.TemporaryDirectory() as tmpdir:
      cfg = _make_moe_config(tmpdir, ici_expert_parallelism=2, ici_fsdp_parallelism=n_dev // 2)
      mesh = _make_mesh(cfg)
      with nn_partitioning.axis_rules(cfg.logical_axis_rules):
        abs_mod = nnx.eval_shape(lambda: _make_routed_moe(cfg, mesh))
      self.assertTrue(abs_mod._fsdp_as_ep)
      self.assertEqual(abs_mod._expert_parallelism_name, ("expert", "fsdp"))
      self.assertEqual(abs_mod.wi_kernel_axes, ("exp_fsdp_ep", None, "mlp_moe"))
      self.assertEqual(abs_mod.wo_kernel_axes, ("exp_fsdp_ep", "mlp_moe", None))
      self.assertEqual(abs_mod.get_ragged_buffer_factor(), -1.0)
      self.assertEqual(
          sharding.logical_to_mesh_axes(abs_mod.wi_kernel_axes, mesh, cfg.logical_axis_rules),
          P(("expert", "fsdp"), None, None),
      )

      # Size-1 axis filtering: (expert=1, fsdp=n_dev) -> scalar "fsdp".
      cfg_e1 = _make_moe_config(tmpdir, ici_expert_parallelism=1, ici_fsdp_parallelism=n_dev)
      mesh_e1 = _make_mesh(cfg_e1)
      with nn_partitioning.axis_rules(cfg_e1.logical_axis_rules):
        abs_e1 = nnx.eval_shape(lambda: _make_routed_moe(cfg_e1, mesh_e1))
      self.assertEqual(abs_e1._expert_parallelism_name, "fsdp")
      self.assertEqual(
          sharding.logical_to_mesh_axes(abs_e1.wi_kernel_axes, mesh_e1, cfg_e1.logical_axis_rules), P("fsdp", None, None)
      )

      # Mesh/runtime fail-fast checks in RoutedMoE.__init__.
      with nn_partitioning.axis_rules(cfg.logical_axis_rules):
        with self.assertRaisesRegex(ValueError, "non-None mesh"):
          nnx.eval_shape(lambda: _make_routed_moe(cfg, mesh=None))
        serve_quant = quantizations.AqtQuantization(quant_dg=None, quant_mode=aqt_flax.QuantMode.SERVE)
        with self.assertRaisesRegex(ValueError, "serve quantization mode"):
          nnx.eval_shape(lambda: _make_routed_moe(cfg, mesh=mesh, quant=serve_quant))

      cfg_fsdp1 = _make_moe_config(tmpdir, ici_data_parallelism=n_dev, ici_expert_parallelism=1, ici_fsdp_parallelism=-1)
      with nn_partitioning.axis_rules(cfg_fsdp1.logical_axis_rules):
        with self.assertRaisesRegex(ValueError, "mesh fsdp size > 1"):
          nnx.eval_shape(lambda: _make_routed_moe(cfg_fsdp1, _make_mesh(cfg_fsdp1)))

      cfg_indiv = _make_moe_config(tmpdir, ici_expert_parallelism=1, ici_fsdp_parallelism=-1, num_experts=n_dev + 2)
      with nn_partitioning.axis_rules(cfg_indiv.logical_axis_rules):
        with self.assertRaisesRegex(ValueError, "divisible by expert \\* fsdp"):
          nnx.eval_shape(lambda: _make_routed_moe(cfg_indiv, _make_mesh(cfg_indiv)))

      # Missing exp_fsdp_ep in active axis_rules fails at __init__ AND at sparse_matmul call time.
      rules_no_exp = [r for r in cfg.logical_axis_rules if r[0] != "exp_fsdp_ep"]
      with nn_partitioning.axis_rules(rules_no_exp):
        with self.assertRaisesRegex(ValueError, "exp_fsdp_ep"):
          nnx.eval_shape(lambda: _make_routed_moe(cfg, mesh))

      gdef, sh_params, sh_rest, _, x_abs = _abstract_routed_moe_parts(cfg, mesh)
      with jax.set_mesh(mesh), nn_partitioning.axis_rules(rules_no_exp):
        with self.assertRaisesRegex(ValueError, "exp_fsdp_ep"):
          jax.make_jaxpr(lambda p, r, x: nnx.merge(gdef, p, r, copy=True)(x))(sh_params, sh_rest, x_abs)


class MoeFsdpAsEpBehaviorTest(parameterized.TestCase):
  """Compiled-HLO, jaxpr, numerical parity, and no-drop tests on 4-device CPU meshes."""

  def _require_4_devices(self):
    if jax.device_count() != 4:
      self.skipTest(f"Requires 4 devices (got {jax.device_count()})")

  def test_compiled_hlo_eliminates_fsdp_weight_all_gathers(self):
    """Compiled value_and_grad HLO has 3 weight all-gathers for baseline and 0 for moe_fsdp_as_ep."""
    self._require_4_devices()
    with tempfile.TemporaryDirectory() as tmpdir:
      weight_ag_counts = {}
      for flag in (False, True):
        cfg = _make_moe_config(
            tmpdir,
            ici_expert_parallelism=2,
            ici_fsdp_parallelism=2,
            base_emb_dim=16,
            base_mlp_dim=32,
            base_moe_mlp_dim=32,
            per_device_batch_size=2,
            moe_fsdp_as_ep=flag,
        )
        mesh = _make_mesh(cfg)
        gdef, sh_params, sh_rest, p_sh, x_abs = _abstract_routed_moe_parts(cfg, mesh)

        def _step(p, rst, x_in, gd=gdef, sh=p_sh):
          loss, (gp, gx) = jax.value_and_grad(
              lambda pp, xx: jnp.mean(nnx.merge(gd, pp, rst, copy=True)(xx)[0].astype(jnp.float32) ** 2),
              argnums=(0, 1),
          )(p, x_in)
          return loss, jax.tree_util.tree_map(jax.lax.with_sharding_constraint, gp, sh), gx

        with jax.set_mesh(mesh), nn_partitioning.axis_rules(cfg.logical_axis_rules):
          hlo = jax.jit(_step).lower(sh_params, sh_rest, x_abs).compile().as_text()

        # Match expert weight all-gathers for any leading expert dim (e.g. [4,...] EP-sharded or [8,...] full).
        ag_lines = _HLO_ALL_GATHER_LINE_RE.findall(hlo)
        weight_ag_counts[flag] = sum(1 for ln in ag_lines if re.search(r"f32\[\d+,(?:16,32|32,16)\]", ln))

      self.assertGreaterEqual(weight_ag_counts[False], 3, f"Baseline weight all-gathers: {weight_ag_counts}")
      self.assertEqual(weight_ag_counts[True], 0, f"moe_fsdp_as_ep weight all-gathers: {weight_ag_counts}")

  @parameterized.named_parameters(("dropless", -1.0), ("capped_1_5", 1.5))
  def test_ragged_all_to_all_jaxpr_specs_and_check_vma(self, ragged_buffer_factor):
    """Traces ragged_all_to_all value_and_grad with check_vma=True via eval_shape without pcast."""
    self._require_4_devices()
    with tempfile.TemporaryDirectory() as tmpdir:
      cfg = _make_moe_config(
          tmpdir,
          ici_expert_parallelism=2,
          ici_fsdp_parallelism=2,
          use_ring_of_experts=False,
          check_vma=True,
          ragged_buffer_factor=ragged_buffer_factor,
      )
      mesh = _make_mesh(cfg)
      gdef, sh_params, sh_rest, _, x_abs = _abstract_routed_moe_parts(cfg, mesh)

      def _step(p, rst, x_in):
        return jax.value_and_grad(
            lambda pp, xx: jnp.mean(nnx.merge(gdef, pp, rst, copy=True)(xx)[0].astype(jnp.float32) ** 2),
            argnums=(0, 1),
        )(p, x_in)

      with jax.set_mesh(mesh), nn_partitioning.axis_rules(cfg.logical_axis_rules):
        jaxpr = jax.make_jaxpr(_step)(sh_params, sh_rest, x_abs).jaxpr

      ra2a_axes, shard_map_in_specs = _collect_ra2a_and_shard_map(jaxpr)
      self.assertNotEmpty(ra2a_axes)
      self.assertTrue(all(ax == ("expert", "fsdp") for ax in ra2a_axes), f"Unexpected ra2a axes: {ra2a_axes}")
      weight_specs = [
          sp
          for specs in shard_map_in_specs
          for shape, sp in specs
          if shape == (cfg.num_experts, cfg.emb_dim, cfg.base_moe_mlp_dim)
      ]
      self.assertGreaterEqual(len(weight_specs), 3)
      self.assertTrue(
          all(sp == P(("expert", "fsdp"), None, None) for sp in weight_specs), f"Unexpected specs: {weight_specs}"
      )

  @parameterized.named_parameters(
      ("roe_fp32", True, 2, 2, "float32", 1e-4),
      ("roe_bf16", True, 2, 2, "bfloat16", 2e-2),
      ("ra2a_ep2_fsdp2_fp32", False, 2, 2, "float32", 1e-4),
      ("ra2a_ep1_fsdp4_fp32", False, 1, 4, "float32", 1e-4),
  )
  def test_fwd_bwd_numerical_parity(self, use_roe, ep, fsdp, dtype, tol):
    """Sharded forward + backward outputs and gradients match baseline across RoE and emulated ra2a."""
    self._require_4_devices()
    with tempfile.TemporaryDirectory() as tmpdir:
      common = {
          "ici_expert_parallelism": ep,
          "ici_fsdp_parallelism": fsdp,
          "use_ring_of_experts": use_roe,
          "dtype": dtype,
          "weight_dtype": dtype,
          "grad_dtype": dtype,
          "matmul_precision": "default" if dtype == "bfloat16" else "highest",
      }
      cfg_ref = _make_moe_config(tmpdir, moe_fsdp_as_ep=False, **{**common, "use_ring_of_experts": use_roe and ep > 1})
      cfg_opt = _make_moe_config(tmpdir, moe_fsdp_as_ep=True, **common)
      _run_parity_pair(cfg_ref, cfg_opt, seed=7, atol=tol, rtol=tol, emulate_ra2a=not use_roe)

  def test_skewed_routing_dropless_no_token_drops(self):
    """ragged_buffer_factor=-1.0 stays truly dropless under moe_fsdp_as_ep even with heavily skewed routing."""
    self._require_4_devices()
    with tempfile.TemporaryDirectory() as tmpdir:
      common = {
          "ici_expert_parallelism": 2,
          "ici_fsdp_parallelism": 2,
          "base_emb_dim": 32,
          "base_mlp_dim": 32,
          "base_moe_mlp_dim": 32,
          "per_device_batch_size": 2,
          "max_target_length": 16,
          "dtype": "bfloat16",
          "weight_dtype": "bfloat16",
          "grad_dtype": "bfloat16",
          "matmul_precision": "default",
          "use_ring_of_experts": True,
          "use_ragged_sort": True,
          "ragged_gather_fallback": True,
          "ragged_gather_reduce_fallback": True,
          "ragged_buffer_factor": -1.0,
      }
      cfg_ref = _make_moe_config(tmpdir, moe_fsdp_as_ep=False, **common)
      cfg_opt = _make_moe_config(tmpdir, moe_fsdp_as_ep=True, **common)
      # Heavily skew routing onto experts 0..2 so a capped 1.25 buffer would drop tokens.
      _run_parity_pair(cfg_ref, cfg_opt, seed=42, atol=2e-2, rtol=2e-2, skew_bias=[2.0, 2.0, 2.0, 0, 0, 0, 0, 0])


@pytest.mark.tpu_only
class MoeFsdpAsEpTpuTest(parameterized.TestCase):
  """Real TPU ragged_all_to_all + megablox parity tests for moe_fsdp_as_ep."""

  @parameterized.named_parameters(("fp32", "float32", 1e-4, 1e-4), ("bf16", "bfloat16", 3e-2, 3e-2))
  def test_tpu_megablox_ra2a_fwd_bwd_parity(self, dtype, atol, rtol):
    """Real TPU megablox + ragged_all_to_all matches baseline on outputs and gradients."""
    n_dev = jax.device_count()
    if n_dev < 4 or n_dev % 2 != 0:
      self.skipTest(f"Requires >= 4 even TPU devices (got {n_dev})")
    with tempfile.TemporaryDirectory() as tmpdir:
      common = {
          "ici_expert_parallelism": 2,
          "ici_fsdp_parallelism": n_dev // 2,
          "num_experts": 2 * n_dev,
          "base_emb_dim": 128,
          "base_mlp_dim": 128,
          "base_moe_mlp_dim": 128,
          "max_target_length": 16,
          "dtype": dtype,
          "weight_dtype": dtype,
          "grad_dtype": dtype,
          "matmul_precision": "default" if dtype == "bfloat16" else "highest",
          "use_ring_of_experts": False,
          "megablox": True,
          "check_vma": True,
          **_SMALL_128_TILES,
      }
      cfg_ref = _make_moe_config(tmpdir, moe_fsdp_as_ep=False, **common)
      cfg_opt = _make_moe_config(tmpdir, moe_fsdp_as_ep=True, **common)
      _run_parity_pair(cfg_ref, cfg_opt, seed=13, atol=atol, rtol=rtol)


if __name__ == "__main__":
  absltest.main()
