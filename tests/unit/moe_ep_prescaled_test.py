# pylint: disable=missing-function-docstring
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

"""Unit tests for EP>1 pre-wo routing-weight scaling (`moe_ep_prescaled_weights`)."""

import contextlib
import re
from unittest import mock

from absl.testing import absltest, parameterized
from flax import nnx
from flax.linen import partitioning as nn_partitioning
import jax
import jax.numpy as jnp
from jax.sharding import Mesh
import numpy as np

from maxtext.configs import pyconfig, types
from maxtext.layers import batch_split_auto, moe
from maxtext.layers.initializers import nd_dense_init
from maxtext.utils import maxtext_utils, sharding
from tests.utils.cpu_ragged_all_to_all import register_cpu_ragged_all_to_all
from tests.utils.test_helpers import get_test_config_path

_BASE_ARGV = (
    "run_name=moe_ep_pre enable_checkpointing=false skip_jax_distributed_system=true decoder_block=mixtral num_experts=4 "
    "num_experts_per_tok=2 base_emb_dim=256 base_mlp_dim=32 base_moe_mlp_dim=32 base_num_query_heads=4 "
    "base_num_kv_heads=4 head_dim=64 vocab_size=128 max_target_length=8 per_device_batch_size=1 megablox=false "
    "ici_expert_parallelism=2 remat_policy=custom moe_mlpwi_0=device moe_mlpwi_1=device moe_routing_maps=device "
    "moe_routed_output=device weight_dtype=float32 capacity_factor=-1.0 log_config=false"
).split()


def _trace_count_ra2a_and_gmm(jp) -> tuple[int, int]:
  """Counts non-1D ragged_all_to_all and grouped-matmul primitives in a traced JAXPR."""
  inner = getattr(jp, "jaxpr", jp)
  ra2a = sum(1 for e in inner.eqns if e.primitive is jax.lax.ragged_all_to_all_p and len(e.invars[0].aval.shape) >= 2)
  gmm = sum(1 for e in inner.eqns if e.primitive.name in ("ragged_dot", "ragged_dot_general", "gmm"))
  subs = (v for e in inner.eqns for val in e.params.values() for v in (val if isinstance(val, (tuple, list)) else (val,)))
  for sr, sg in (_trace_count_ra2a_and_gmm(it) for it in subs if hasattr(it, "eqns") or hasattr(it, "jaxpr")):
    ra2a, gmm = ra2a + sr, gmm + sg
  return ra2a, gmm


def _collect_hlo_collectives(src_lines, op, cc_done=False):
  """Collects sync ops, async completions, and uncompleted starts once per HLO collective."""
  ty = r"(?:\(\s*(?:f32|bf16)\[[\d,]+\][^,\n]*(?:\{[^}\n]+\})?,\s*)?(f32|bf16)\[([\d,]+)\][^\n]*\b"
  upd_re = rf"^\s*(%\S+)\s*=[^\n]*\b(?:custom-call-update|{op}-update)\((%[^)\s,]+)"
  upd = {m[1]: m[2] for ln in src_lines if (m := re.match(upd_re, ln))}
  ops, starts, done_s = [], [], set()
  for ln in src_lines:
    if cc_done and (m := re.match(rf"^\s*(?:ROOT\s+)?(%\S+)\s*=\s*{ty}custom-call-done\((%[^)\s,]+)", ln)):
      if m[1].startswith(f"%{op}") or m[4].startswith(f"%{op}"):
        ops.append((m[2], m[3]))
        done_s.update((m[4], upd.get(m[4], "")))
    elif m := re.match(rf"^\s*(?:ROOT\s+)?%\S+\s*=\s*{ty}{op}-done\((%[^)\s,]+)", ln):
      ops.append((m[1], m[2]))
      done_s.add(m[3])
    elif m := re.match(rf"^\s*(?:ROOT\s+)?%\S+\s*=\s*{ty}{op}\(", ln):
      ops.append(m.groups())
    elif m := re.match(rf"^\s*(?:ROOT\s+)?(%\S+)\s*=[^\n]*\b(f32|bf16)\[([\d,]+)\][^\n]*\b{op}-start\(", ln):
      starts.append(m.groups())
  return ops + [(dt, d) for ssa, dt, d in starts if ssa not in done_s]


def _compiled_hlo_ep_counts(hlo: str, emb: int, c_rows: int, u_rows: int, dt_str: str) -> tuple[int, ...]:
  """Counts hidden-activation, combine-phase, 1D-weight, and GMM ops in compiled HLO (sync & async)."""
  entry, act_tot, comb_act, w_1d = hlo.split("\nENTRY ", 1)[-1], 0, 0, 0
  lines = entry.splitlines()
  if "ragged-all-to-all" in hlo:
    for dt, raw_dims in _collect_hlo_collectives(lines, "ragged-all-to-all", cc_done=True):
      dims = tuple(int(d) for d in raw_dims.split(","))
      if len(dims) == 1 or (dt == "f32" and dims[1:] == (1, 128) and (dt_str != "float32" or emb > 128)):
        w_1d += 1
      else:  # TPU ragged-all-to-all outputs receive buffer; combine / bwd-dispatch receive unsplit_rows.
        act_tot, comb_act = act_tot + 1, comb_act + int(dims[0] == u_rows)
  else:
    ag_lines = [ln for ln in lines if "shard_map/" in ln and "is_spmd_generated" not in ln and "expert" in ln]
    for dt, raw_dims in _collect_hlo_collectives(ag_lines, "all-gather"):
      dims = tuple(int(d) for d in raw_dims.split(","))
      if len(dims) == 3 and dims[-1] == emb:
        act_tot, comb_act = act_tot + 1, comb_act + int(dims[1] == c_rows)
      elif len(dims) == 2 and dt == "f32":
        w_1d += 1
  gmm_re = r"^\s*%\S+\s*=\s*(?:f32|bf16)\[\d+,\d+\][^\n]*\bfusion\([^\n]*mosaic_fusion_group"
  gmm = len(re.findall(gmm_re, entry, re.M)) + len(re.findall(r"=\s*(?:f32|bf16)\[[^\n]*\bragged-dot\(", entry))
  return act_tot, comb_act, w_1d, gmm


def _make_routed_moe(cfg, mesh):
  """Instantiates and shards a `RoutedMoE` module under `mesh`."""
  with jax.set_mesh(mesh), nn_partitioning.axis_rules(cfg.logical_axis_rules):
    ki = nd_dense_init(1.0, "fan_in", "truncated_normal")
    kw = {"config": cfg, "num_experts": cfg.num_experts, "num_experts_per_tok": cfg.num_experts_per_tok, "mesh": mesh}
    kw.update(kernel_init=ki, kernel_axes=("embed", "mlp"), intermediate_dim=cfg.moe_mlp_dim)
    m = moe.RoutedMoE(**kw, weight_dtype=cfg.weight_dtype, dtype=cfg.dtype, rngs=nnx.Rngs(params=0))
    p = nnx.state(m, nnx.Param)
    nnx.update(m, jax.tree.map(jax.device_put, p, sharding.nnx_construct_named_sharding(p, mesh)))
    return m


class TestMoEEpPrescaledWeights(parameterized.TestCase):
  """Config validation, NaN-tail guard, CPU/TPU parity, overflow, remat skip, and negative controls."""

  def _init_cfg(self, *extra_args, **ov):
    hw = "tpu" if jax.default_backend() == "tpu" else "cpu"
    argv = [None, get_test_config_path(), f"hardware={hw}", *_BASE_ARGV, *extra_args]
    return pyconfig.initialize(argv, override_model_config=True, **ov)

  def _assert_bypass_fails(self, extra_args: str, pattern: str):
    cfg_b = self._init_cfg(*extra_args.split())
    devs = jax.devices()[: cfg_b.ici_expert_parallelism * cfg_b.ici_fsdp_parallelism]
    b_mesh = Mesh(maxtext_utils.create_device_mesh(cfg_b, devices=devs), cfg_b.mesh_axes)
    layer = _make_routed_moe(cfg_b.replace(moe_ep_prescaled_weights=True), b_mesh)
    with jax.set_mesh(b_mesh), nn_partitioning.axis_rules(cfg_b.logical_axis_rules):
      with self.assertRaisesRegex(ValueError, pattern):
        layer(jnp.zeros((cfg_b.ici_expert_parallelism, 2, cfg_b.emb_dim), jnp.float32))

  def test_default_off_and_config_validator(self):
    self.assertFalse(self._init_cfg().moe_ep_prescaled_weights)
    cfg_on = self._init_cfg(moe_ep_prescaled_weights=True)
    self.assertTrue(cfg_on.moe_ep_prescaled_weights)
    tok = "use_tokamax_gmm=true use_gmm_v2=true"
    bad = (
        "num_experts=1 ici_expert_parallelism=1 sparse_matmul=false moe_routed_output=remat moe_routed_output=offload "
        "quantization=int8 moe_quant_dtype=fp4 moe_fake_quant_dtype=fp4 moe_quantize_dispatch_fwd_method=fp8 "
        "moe_quantize_combine_bwd_method=fp8 expert_replicas_per_device=1 ici_tensor_parallelism=2 decoder_block=muse_spark "
        "attention=vllm_rpa mlp_bias=true te_moe_block=true use_batch_split_schedule=true fp8_moe=true "
        "fp8_moe_fake_quant=true use_ring_of_experts=true moe_tc_combine=true moe_tc_permute=true"
    ).split() + (
        "remat_policy=minimal moe_routed_output=remat|enable_batch_split=true scan_layers=true shard_mode=explicit|"
        "weight_sparsity_n=2 weight_sparsity_m=4 use_qwix_quantization=true scan_layers=false|"
        f"moe_use_fused_gmm3d=true prefuse_moe_weights=false ici_expert_parallelism=1 moe_flat_fsdp_weights=true {tok}|"
        f"moe_gmm_fusion_mode=swiglu_fwd prefuse_moe_weights=true moe_unsliced_prefused_wi=true {tok}|"
        f"num_moe_emb_chunks=2 {tok}|decoder_block=llama4 num_experts_per_tok=1|moe_r2a_tc_sort=true use_ragged_sort=true|"
        "custom_mesh_and_rule=expert-on-fsdp-ep ici_expert_parallelism=1 ici_fsdp_parallelism=4"
    ).split(
        "|"
    )
    for extra in bad:
      with self.subTest(ov=extra), self.assertRaisesRegex(ValueError, "moe_ep_prescaled_weights=True"):
        self._init_cfg("moe_ep_prescaled_weights=true", *extra.split())
    self.assertIn("moe_ep_prescaled_weights=False", batch_split_auto.unsupported_config_reasons(cfg_on))
    rl_yml, rl_kw = get_test_config_path("post_train/rl.yml"), {"config_class": types.RLConfig, "run_name": "rl_ep"}
    rl_base = (
        "override_model_config=true base_num_decoder_layers=1 base_emb_dim=128 base_num_query_heads=2 base_num_kv_heads=2 "
        "base_mlp_dim=256 weight_dtype=bfloat16 tokenizer_path=meta-llama/Llama-3.1-8B remat_policy=custom "
        "moe_routed_output=device moe_ep_prescaled_weights=true"
    ).split()
    with self.assertRaisesRegex(ValueError, "moe_ep_prescaled_weights=True"):
      pyconfig.initialize_pydantic([None, rl_yml, "model_name=llama3.1-8b", *rl_base], **rl_kw)
    rl_ok = [None, rl_yml, "model_name=mixtral-8x7b", *rl_base, "ici_fsdp_parallelism=2", "ici_expert_parallelism=-1"]
    self.assertTrue(pyconfig.initialize_pydantic(rl_ok, **rl_kw).moe_ep_prescaled_weights)
    self._assert_bypass_fails("ici_expert_parallelism=1 ici_fsdp_parallelism=1", "expert parallelism > 1")

  def test_bypassed_ring_runtime_rejection(self):
    if jax.device_count() < 2:
      self.skipTest("EP=2 bypassed ring runtime check requires at least 2 devices")
    self._assert_bypass_fails("ici_fsdp_parallelism=1 use_ring_of_experts=true", "use_ring_of_experts")

  def test_compiled_hlo_ep_counts_mixed_sync_and_async(self):
    r, t, ag_m = "%ragged-all-to-all", "bf16[16,256]", 'metadata={op_name="shard_map/expert"}'
    done = f"{r}.12 = {t} custom-call-done({r}.12.update)"
    sync, wt = f"%sync = {t} ragged-all-to-all(%p)", f"{r}.9 = f32[16] custom-call-done({r}.9.update)"
    pair = f"{r}-start.1 = ({t}, {t}) ragged-all-to-all-start(%a)\n{r}-done.1 = {t} ragged-all-to-all-done({r}-start.1)"
    orphan = f"{r}-start.2 = ({t}, {t}) ragged-all-to-all-start(%b)"
    ag = f"  %ag = bf16[1,32,256] all-gather(%x), {ag_m}\n  %ag.d = bf16[1,32,256] all-gather-done(%ag.s), {ag_m}"
    cases = ((done, (1, 1, 0)), (sync, (1, 1, 0)), (f"{done}\n{sync}", (2, 2, 0)))
    for txt, exp in cases + ((f"{pair}\n{orphan}\n{wt}", (2, 2, 1)), (ag, (2, 2, 0))):
      self.assertEqual(_compiled_hlo_ep_counts(txt, 256, 32, 16, "bfloat16")[:3], exp)

  def test_permute_1d_prefix_nan_tail_guard(self):
    valid_end, perm = jnp.int32(10), jnp.array([3, 0, 9, 1, 8, 2, 7, 4, 6, 5, 12, 10, 15, 11, 14, 13], dtype=jnp.int32)
    x = jnp.concatenate([jnp.arange(1, 11, dtype=jnp.float32), jnp.full((6,), jnp.nan, dtype=jnp.float32)])
    g = jnp.concatenate([jnp.arange(11, 21, dtype=jnp.float32), jnp.full((6,), jnp.nan, dtype=jnp.float32)])
    y, vjp_fn = jax.vjp(lambda a: moe._permute_1d_prefix(a, perm, valid_end), x)  # pylint: disable=protected-access
    (dx,) = vjp_fn(g)
    self.assertTrue(bool(jnp.all(jnp.isfinite(y)) and jnp.all(jnp.isfinite(dx))))
    np.testing.assert_allclose(np.asarray(y), np.concatenate([np.asarray(x[perm[:10]]), np.zeros(6, np.float32)]), 0, 0)
    exp_dx = np.zeros(16, np.float32)
    exp_dx[np.asarray(perm[:10])] = np.asarray(g[:10])
    np.testing.assert_allclose(np.asarray(dx), exp_dx, 0, 0)

  @parameterized.named_parameters(
      ("f32_dropless_ragged", "float32", -1.0, True), ("bf16_capped_overflow", "bfloat16", 0.5, False)
  )
  def test_ep_prescaled_parity_remat_skip_and_negative_controls(self, dtype_str: str, rbf: float, use_ragged: bool):
    if jax.default_backend() == "cpu":
      register_cpu_ragged_all_to_all()
    if jax.device_count() < 2:
      self.skipTest("EP>1 prescaled test requires at least 2 devices")
    ep, seq_len, emb_dim = 2, 8, 256
    devices = jax.devices()[: ep * (jax.device_count() // ep)]
    batch_size, prec = len(devices), ("highest" if dtype_str == "float32" else "default")

    def _build(ro: str, pre: bool):
      args = (
          f"run_name=ep_pre_{dtype_str}_{ro}_{pre} dtype={dtype_str} matmul_precision={prec} ragged_buffer_factor={rbf} "
          f"use_ragged_sort={use_ragged} ici_fsdp_parallelism={batch_size // ep} "
          f"moe_routed_output={ro} moe_ep_prescaled_weights={pre}"
      ).split()
      cfg = self._init_cfg(*args)
      mesh = Mesh(maxtext_utils.create_device_mesh(cfg, devices=devices), cfg.mesh_axes)
      return cfg, mesh, _make_routed_moe(cfg, mesh)

    cfg_ref, mesh, layer_ref = _build("remat", False)
    cfg_dev_off, _, layer_dev_off = _build("device", False)
    cfg_pre, _, layer_pre = _build("device", True)
    prec_ctx = jax.default_matmul_precision("highest") if dtype_str == "float32" else contextlib.nullcontext()
    with jax.set_mesh(mesh), nn_partitioning.axis_rules(cfg_ref.logical_axis_rules), prec_ctx:
      bs, rk = sharding.create_sharding(mesh, ("activation_batch", None, None)), jax.random.key
      x = jax.device_put(jax.random.normal(rk(41), (batch_size, seq_len, emb_dim), getattr(jnp, dtype_str)), bs)
      ct = jax.device_put(0.5 + jax.random.uniform(rk(42), x.shape, jnp.float32), bs)

      def _run(cfg, layer, run_compiled=True):
        gd, params, rest = nnx.split(layer, nnx.Param, ...)
        sn, on = maxtext_utils.get_save_and_offload_names(cfg)
        pkw = {"names_which_can_be_saved": sn, "names_which_can_be_offloaded": on, "offload_src": "device"}
        pol = jax.checkpoint_policies.save_and_offload_only_these_names(**pkw, offload_dst="pinned_host")

        def fwd_loss(p_in, x_in):
          m = nnx.merge(gd, p_in, rest)
          out, _, _ = m(x_in)
          return jnp.sum(jnp.square(out.astype(jnp.float32)) * ct), (
              out,
              nnx.pop(m, nnx.Intermediate)["moe_has_overflow"].get_value(),
          )

        step = jax.jit(jax.value_and_grad(jax.checkpoint(fwd_loss, policy=pol), argnums=(0, 1), has_aux=True))
        # Trace-level JAXPR primitive counts (AD check); compiled HLO is asserted separately below.
        tr_r, tr_g = _trace_count_ra2a_and_gmm(jax.make_jaxpr(step)(params, x).jaxpr)
        comp = step.lower(params, x).compile()
        return tr_r, tr_g, comp.as_text() or "", (comp(params, x) if run_compiled else None)

      ref_r, ref_g, _, ((loss_ref, (out_ref, _)), (grads_ref, dx_ref)) = _run(cfg_ref, layer_ref)
      off_r, off_g, off_hlo, _ = _run(cfg_dev_off, layer_dev_off, run_compiled=False)
      pre_r, pre_g, pre_hlo, ((loss_pre, (out_pre, ovf_pre)), (grads_pre, dx_pre)) = _run(cfg_pre, layer_pre)
      tol = 1e-4 if dtype_str == "float32" else 2.5e-2

      def _close(ap, ar):
        b = np.asarray(ar, np.float32)
        np.testing.assert_allclose(np.asarray(ap, np.float32), b, rtol=tol, atol=tol * max(float(np.abs(b).max()), 1e-6))

      np.testing.assert_allclose(float(loss_pre), float(loss_ref), rtol=tol, atol=tol)
      _close(out_pre, out_ref)
      _close(dx_pre, dx_ref)
      gate_max, wo_max, gate_ref, leaves = 0.0, 0.0, None, jax.tree_util.tree_leaves_with_path
      for (pr, gr), (pp, gp) in zip(leaves(grads_ref), leaves(grads_pre)):
        self.assertEqual(pr, pp)
        if "gate" in str(pr):
          gate_max, gate_ref = max(gate_max, float(np.abs(gp).max())), np.asarray(gr, np.float32)
        if "wo" in str(pr):
          wo_max = max(wo_max, float(np.abs(gp).max()))
        _close(gp, gr)
      self.assertGreater(min(gate_max, wo_max), 1e-4)
      self.assertLess(pre_r, min(ref_r, off_r))
      self.assertLess(pre_g, min(ref_g, off_g))
      u_rows = seq_len * ep
      c_rows = moe.RoutedMoE.get_ragged_buffer_size(u_rows, ep, 4, 2, rbf)
      off_c = _compiled_hlo_ep_counts(off_hlo, emb_dim, c_rows, u_rows, dtype_str)
      pre_c = _compiled_hlo_ep_counts(pre_hlo, emb_dim, c_rows, u_rows, dtype_str)
      self.assertEqual((off_c[:3], pre_c[:3]), ((6, 3, 0), (5, 2, 2)))
      self.assertEqual(pre_c[0] - pre_c[1], off_c[0] - off_c[1])
      self.assertTrue(off_c[3] > 0 and pre_c[3] == off_c[3] - 1)
      fwd, bwd = moe._ep_ra2a_1d_weights_fwd, moe._ep_ra2a_1d_weights_bwd  # pylint: disable=protected-access

      def _run_vjp(alt_fwd, alt_bwd=bwd):
        moe._ep_ra2a_1d_weights.defvjp(alt_fwd, alt_bwd)  # pylint: disable=protected-access
        try:
          return _run(cfg_pre, layer_pre)
        finally:
          moe._ep_ra2a_1d_weights.defvjp(fwd, bwd)  # pylint: disable=protected-access

      grads_bad = _run_vjp(fwd, lambda i, o, a, r, g: bwd(i, o, a, r, jnp.roll(g, 1, axis=0)))[3][1][0]
      bad_gate = next(np.asarray(g, np.float32) for p, g in leaves(grads_bad) if "gate" in str(p))
      self.assertGreater(float(np.max(np.abs(bad_gate - gate_ref))), 1e-2)
      if rbf <= 0.0:

        def _nan_fwd(*a):
          with mock.patch.object(jnp, "zeros_like", lambda *_, **kw: jnp.full(kw["shape"], jnp.nan, kw["dtype"])):
            return fwd(*a)

        (loss_ok, (out_ok, _)), (grads_ok, dx_ok) = _run_vjp(_nan_fwd)[3]
        self.assertTrue(bool(jnp.isfinite(loss_ok)))
        self.assertTrue(all(bool(jnp.all(jnp.isfinite(a))) for a in jax.tree.leaves((grads_ok, dx_ok))))
        np.testing.assert_allclose(np.asarray(out_ok, np.float32), np.asarray(out_ref, np.float32), rtol=tol, atol=tol)
      else:
        self.assertTrue(bool(np.any(np.asarray(ovf_pre))))


if __name__ == "__main__":
  absltest.main()
