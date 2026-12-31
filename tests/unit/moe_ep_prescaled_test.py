# pylint: disable=missing-function-docstring,protected-access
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
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
import numpy as np

from maxtext.configs import pyconfig, types
from maxtext.layers import batch_split_auto, moe
from maxtext.layers.initializers import nd_dense_init
from maxtext.utils import maxtext_utils, sharding
from tests.utils.cpu_ragged_all_to_all import register_cpu_ragged_all_to_all
from tests.utils.test_helpers import get_test_config_path

_ACT = ("activation_batch", "activation_norm_length_routed", None)
_BASE = (
    "run_name=moe_ep_pre override_model_config=true enable_checkpointing=false skip_jax_distributed_system=true"
    " decoder_block=mixtral num_experts=4 num_experts_per_tok=2 base_emb_dim=256 base_mlp_dim=32 base_moe_mlp_dim=32"
    " base_num_query_heads=4 base_num_kv_heads=4 head_dim=64 vocab_size=128 max_target_length=8 megablox=false"
    " per_device_batch_size=1 ici_expert_parallelism=2 remat_policy=custom moe_mlpwi_0=device moe_mlpwi_1=device"
    " moe_routing_maps=device moe_routed_output=device weight_dtype=float32 capacity_factor=-1.0 log_config=false"
).split()


def _trace_count_ra2a_and_gmm(jp) -> tuple[int, int]:
  inner = getattr(jp, "jaxpr", jp)
  r = sum(1 for e in inner.eqns if e.primitive is jax.lax.ragged_all_to_all_p and len(e.invars[0].aval.shape) >= 2)
  g = sum(1 for e in inner.eqns if e.primitive.name in ("ragged_dot", "ragged_dot_general", "gmm"))
  subs = [x for e in inner.eqns for v in e.params.values() for x in (v if isinstance(v, (tuple, list)) else (v,))]
  for sr, sg in (_trace_count_ra2a_and_gmm(it) for it in subs if hasattr(it, "eqns") or hasattr(it, "jaxpr")):
    r, g = r + sr, g + sg
  return r, g


def _compiled_hlo_ep_counts(hlo: str, emb: int, c_rows: int, u_rows: int, dt_str: str) -> tuple[int, ...]:
  entry, is_r = hlo.split("\nENTRY ", 1)[-1], "ragged-all-to-all" in hlo
  lines, op = entry.splitlines(), ("ragged-all-to-all" if is_r else "all-gather")
  src = lines if is_r else [ln for ln in lines if "shard_map/" in ln and "is_spmd_generated" not in ln and "expert" in ln]
  ty = r"(?:\(\s*(?:f32|bf16)\[[\d,]+\][^,\n]*(?:\{[^}\n]+\})?,\s*)?(f32|bf16)\[([\d,]+)\][^\n]*\b"
  u_re = rf"^\s*(%\S+)\s*=[^\n]*\b(?:custom-call|{op})-update\((%[^)\s,]+)"
  upd = {m[1]: m[2] for ln in src if (m := re.match(u_re, ln))}
  ops, starts, done_s, pfx = [], [], set(), rf"^\s*(?:ROOT\s+)?(%\S+)\s*=\s*{ty}"
  done_re = rf"{pfx}(?:(custom-call)-done\((%[^)\s,]+)|{op}-done\((%[^)\s,]+)|{op}\()"
  for ln in src:
    if (m := re.match(done_re, ln)) and (not m[4] or (is_r and (m[1].startswith(f"%{op}") or m[5].startswith(f"%{op}")))):
      ops.append((m[2], m[3]))
      done_s.update((arg := m[5] or m[6] or "", upd.get(arg, "")))
    elif m := re.match(rf"^\s*(?:ROOT\s+)?(%\S+)\s*=[^\n]*\b(f32|bf16)\[([\d,]+)\][^\n]*\b{op}-start\(", ln):
      starts.append(m.groups())
  act_tot = comb_act = w_1d = 0
  for dt, raw in ops + [(dt, d) for ssa, dt, d in starts if ssa not in done_s]:
    dims = tuple(map(int, raw.split(",")))
    if is_r and (len(dims) == 1 or (dt == "f32" and dims[1:] == (1, 128) and (dt_str != "float32" or emb > 128))):
      w_1d += 1
    elif is_r or (len(dims) == 3 and dims[-1] == emb):
      act_tot, comb_act = act_tot + 1, comb_act + int(dims[0 if is_r else 1] == (u_rows if is_r else c_rows))
    elif len(dims) == 2 and dt == "f32":
      w_1d += 1
  gmm_re = r"^\s*%\S+\s*=\s*(?:f32|bf16)\[\d+,\d+\][^\n]*\bfusion\([^\n]*mosaic_fusion_group"
  return act_tot, comb_act, w_1d, len(re.findall(gmm_re, entry, re.M)) + len(re.findall(r"\bragged-dot\(", entry))


def _nan_ep_fwd(*a):
  with mock.patch.object(jnp, "zeros_like", lambda *_, **kw: jnp.full(kw["shape"], jnp.nan, kw["dtype"])):
    return moe._ep_ra2a_1d_weights_fwd(*a)


class TestMoEEpPrescaledWeights(parameterized.TestCase):
  """Config validation, NaN-tail guard, CPU/TPU parity, overflow, remat skip, and negative controls."""

  def _cfg(self, *args, **ov):
    hw = "tpu" if jax.default_backend() == "tpu" else "cpu"
    return pyconfig.initialize([None, get_test_config_path(), f"hardware={hw}", *_BASE, *args], **ov)

  def _moe(self, extra_str, n_devs=None, mesh=None, replace_kw=None, wd=None, **ov):
    if jax.default_backend() == "cpu":
      register_cpu_ragged_all_to_all()
    cfg = self._cfg(*extra_str.split(), **ov)
    cfg = cfg.replace(**replace_kw) if replace_kw else cfg
    n = n_devs or (cfg.ici_context_parallelism * cfg.ici_expert_parallelism * cfg.ici_fsdp_parallelism)
    mesh = mesh or Mesh(maxtext_utils.create_device_mesh(cfg, devices=jax.devices()[:n]), cfg.mesh_axes)
    with jax.set_mesh(mesh), nn_partitioning.axis_rules(cfg.logical_axis_rules):
      kw = {"config": cfg, "num_experts": cfg.num_experts, "num_experts_per_tok": cfg.num_experts_per_tok, "mesh": mesh}
      kw.update(kernel_axes=("embed", "mlp"), intermediate_dim=cfg.moe_mlp_dim, dtype=cfg.dtype, rngs=nnx.Rngs(params=0))
      ki = nd_dense_init(1.0, "fan_in", "truncated_normal")
      m = moe.RoutedMoE(**kw, weight_dtype=wd or cfg.weight_dtype, kernel_init=ki)
      p = nnx.state(m, nnx.Param)
      nnx.update(m, jax.tree.map(jax.device_put, p, sharding.nnx_construct_named_sharding(p, mesh)))
    return cfg, mesh, m

  def test_default_off_and_config_validator(self):
    self.assertFalse(self._cfg().moe_ep_prescaled_weights)
    self.assertTrue((cfg_on := self._cfg(moe_ep_prescaled_weights=True)).moe_ep_prescaled_weights)
    ex = self._cfg("moe_ep_prescaled_weights=true", "weight_dtype=float8_e4m3fn", unquantized_modules=["routed_experts"])
    self.assertTrue(ex.moe_ep_prescaled_weights)
    t, q, e = "use_tokamax_gmm=true use_gmm_v2=true", "moe_quantize_dispatch_fwd_method", "ici_expert_parallelism=1"
    bad = (
        f"num_experts=1@num_experts|{e}@expert parallelism|sparse_matmul=false@sparse_matmul|moe_routed_output=remat@"
        "moe_routed_output|quantization=int8@quantization='int8'|moe_quant_dtype=fp4@bf16|moe_fake_quant_dtype=fp4@"
        "bf16|weight_dtype=float8_e4m3fn@routed_experts weight_dtype='float8_e4m3fn'|expert_replicas_per_device=1@"
        "replicas|ici_tensor_parallelism=2@tensor|decoder_block=muse_spark@'muse_spark'|attention=vllm_rpa@"
        "attention='vllm_rpa'|remat_policy=minimal moe_routed_output=remat@remat_policy|moe_r2a_tc_sort=true "
        "use_ragged_sort=true@moe_r2a_tc_sort|decoder_block=llama4 num_experts_per_tok=1@llama4|enable_batch_split="
        "true scan_layers=true shard_mode=explicit@enable_batch_split=True|weight_sparsity_n=2 weight_sparsity_m=4 "
        "use_qwix_quantization=true scan_layers=false@weight_sparsity=2:4|moe_use_fused_gmm3d=true "
        f"prefuse_moe_weights=false {e} moe_flat_fsdp_weights=true {t}@moe_use_fused_gmm3d=True|moe_gmm_fusion_mode="
        f"swiglu_fwd prefuse_moe_weights=true moe_unsliced_prefused_wi=true {t}@'swiglu_fwd'|num_moe_emb_chunks=2 {t}@"
        f"chunks|{q}=fp8@{q}='fp8'|custom_mesh_and_rule=expert-on-fsdp-ep {e} ici_fsdp_parallelism=4@expert parallelism"
    ).split("|") + [f"{k}=true@{k}=True" for k in "te_moe_block fp8_moe use_ring_of_experts moe_tc_combine".split()]
    for spec in bad:
      extra, pat = spec.split("@", 1)
      with self.subTest(ov=extra), self.assertRaisesRegex(ValueError, rf"moe_ep_prescaled_weights=True.*{pat}") as ctx:
        self._cfg("moe_ep_prescaled_weights=true", *extra.split())
      if extra == "quantization=int8":
        self.assertNotIn("weight_sparsity", str(ctx.exception))
    self.assertIn("moe_ep_prescaled_weights=False", batch_split_auto.unsupported_config_reasons(cfg_on))
    rl_y, rl_k = get_test_config_path("post_train/rl.yml"), {"config_class": types.RLConfig, "run_name": "rl_ep"}
    rl_b = "remat_policy=custom moe_routed_output=device moe_ep_prescaled_weights=true".split()
    with self.assertRaisesRegex(ValueError, "moe_ep_prescaled_weights=True"):
      pyconfig.initialize_pydantic([None, rl_y, "model_name=llama3.1-8b", *rl_b], **rl_k)
    rl_ok = [None, rl_y, "model_name=mixtral-8x7b", *rl_b, "ici_fsdp_parallelism=2", "ici_expert_parallelism=-1"]
    self.assertTrue(pyconfig.initialize_pydantic(rl_ok, **rl_k).moe_ep_prescaled_weights)

  def _reject_no_sm(self, extra, n_devs, pat, sh_k=None, b=None, rules=None, **kw):
    cfg, m, layer = self._moe(extra, n_devs, **({**kw, "logical_axis_rules": rules} if rules is not None else kw))
    b = b or cfg.ici_expert_parallelism
    sh = NamedSharding(m, sh_k) if isinstance(sh_k, P) else (sharding.create_sharding(m, _ACT) if sh_k == "act" else None)
    x = jax.device_put(jnp.ones((b, 8, cfg.emb_dim), cfg.dtype), sh) if sh else jnp.zeros((b, 2, cfg.emb_dim), cfg.dtype)
    f = jax.device_put(jnp.broadcast_to(jnp.array([0, 2], jnp.int32), (b, 8, 2)), sh) if sh else None
    with jax.set_mesh(m), nn_partitioning.axis_rules(cfg.logical_axis_rules):
      with mock.patch.object(jax, "shard_map", wraps=jax.shard_map) as sm, self.assertRaisesRegex(ValueError, pat):
        layer(x, forced_routed_experts=f)
      sm.assert_not_called()

  def test_bypassed_ring_replicated_tokens_and_quantized_weight_rejected(self):
    if jax.device_count() < 2:
      self.skipTest("EP=2 runtime rejections require at least 2 devices")
    rk, r_rep = {"moe_ep_prescaled_weights": True}, [["activation_batch", ["data", "fsdp"]]]
    self._reject_no_sm("ici_expert_parallelism=1 ici_fsdp_parallelism=1", None, "expert parallelism > 1", replace_kw=rk)
    self._reject_no_sm("ici_fsdp_parallelism=1 use_ring_of_experts=true", None, "use_ring_of_experts", replace_kw=rk)
    q_s = "ici_expert_parallelism=2 ici_fsdp_parallelism=1 moe_ep_prescaled_weights=true"
    self._reject_no_sm(f"{q_s} ragged_buffer_factor=0.5", 2, "moe_ep_prescaled_weights=True", P(), 2, r_rep)
    self._reject_no_sm(q_s, 2, "unquantized expert weights", "act", 2, wd=jnp.float8_e4m3fn)
    ex_c, ex_msh, ex_m = self._moe(f"{q_s} weight_dtype=float8_e4m3fn", 2, unquantized_modules=["routed_experts"])
    self.assertTrue(ex_m.wi_0_scale is None and ex_m.wi_0.dtype == jnp.bfloat16)
    with jax.set_mesh(ex_msh), nn_partitioning.axis_rules(ex_c.logical_axis_rules):
      x = jax.device_put(jnp.ones((2, 8, 256), ex_c.dtype), sharding.create_sharding(ex_msh, _ACT))
      self.assertEqual(ex_m(x)[0].shape, (2, 8, 256))

  def test_wrong_expert_axis_and_split_mlp_rejected(self):
    if jax.device_count() < 4:
      self.skipTest("4-device mismatched axis and split MLP rejections require at least 4 devices")
    br = self._cfg().logical_axis_rules
    w_a = "ici_data_parallelism=2 ici_expert_parallelism=2 ici_fsdp_parallelism=1 moe_ep_prescaled_weights=true"
    for ax, pat in (("exp", r"dim 0 axes.*expert"), ("mlp_no_fsdp", r"non-expert.*data")):
      self._reject_no_sm(w_a, 4, pat, "act", 4, [[ax, ["data"]] if r[0] == ax else r for r in br])
    ts = "ici_expert_parallelism=2 ici_tensor_sequence_parallelism=2 ici_fsdp_parallelism=1 ici_tensor_parallelism=1"
    self._reject_no_sm(f"{ts} prefuse_moe_weights=false moe_ep_prescaled_weights=true", 4, r"tensor_sequence", "act", 4)
    ov = {"activation_norm_length_routed": ["expert"], "activation_embed_routed": ["data"]}
    r_out = [[r[0], ov[r[0]]] if r[0] in ov else r for r in br]
    self._reject_no_sm(f"{w_a} ici_tensor_parallelism=1", 4, r"mismatched|dim-2", P(None, "expert", None), 1, r_out)

  def test_compiled_hlo_ep_counts_mixed_sync_and_async(self):
    r, t = "%ragged-all-to-all", "bf16[16,256]"
    d, s = f"{r}.12 = {t} custom-call-done({r}.12.update)", f"%sync = {t} ragged-all-to-all(%p)"
    p = f"{r}-start.1 = ({t}, {t}) ragged-all-to-all-start(%a)\n{r}-done.1 = {t} ragged-all-to-all-done({r}-start.1)"
    b = f"{p}\n{r}-start.2 = ({t}, {t}) ragged-all-to-all-start(%b)\n{r}.9 = f32[16] custom-call-done({r}.9.update)"
    a = "%ag = bf16[1,32,256] all-gather(%x), shard_map/expert\n%d = bf16[1,32,256] all-gather-done(%s), shard_map/expert"
    for txt, exp in ((d, (1, 1, 0)), (s, (1, 1, 0)), (f"{d}\n{s}", (2, 2, 0)), (b, (2, 2, 1)), (a, (2, 2, 0))):
      self.assertEqual(_compiled_hlo_ep_counts(txt, 256, 32, 16, "bfloat16")[:3], exp)

  def test_permute_1d_prefix_nan_tail_guard(self):
    perm = jnp.array([3, 0, 9, 1, 8, 2, 7, 4, 6, 5, 12, 10, 15, 11, 14, 13], dtype=jnp.int32)
    x, g = [jnp.concatenate([jnp.arange(s, s + 10, dtype=jnp.float32), jnp.full((6,), jnp.nan)]) for s in (1, 11)]
    y, vjp_fn = jax.vjp(lambda a: moe._permute_1d_prefix(a, perm, jnp.int32(10)), x)
    (dx,) = vjp_fn(g)
    self.assertTrue(bool(jnp.all(jnp.isfinite(y)) and jnp.all(jnp.isfinite(dx))))
    np.testing.assert_allclose(np.asarray(y), np.concatenate([np.asarray(x[perm[:10]]), np.zeros(6, np.float32)]), 0, 0)
    np.testing.assert_allclose(np.asarray(dx[perm]), np.concatenate([np.asarray(g[:10]), np.zeros(6, np.float32)]), 0, 0)

  def _run_step(self, mesh, cfg, layer, x_raw, ct_raw, run_out=True, rep=False, chk_cp=False):
    pctx = jax.default_matmul_precision("highest") if cfg.matmul_precision == "highest" else contextlib.nullcontext()
    with jax.set_mesh(mesh), nn_partitioning.axis_rules(cfg.logical_axis_rules), pctx:
      sh = NamedSharding(mesh, P()) if rep else sharding.create_sharding(mesh, _ACT)
      if chk_cp:
        self.assertEqual(sh.spec[:2], (None, "context"))
      x_in, ct_in = jax.device_put(x_raw, sh), jax.device_put(ct_raw, sh)
      gd, params, rest = nnx.split(layer, nnx.Param, ...)
      sn, on = maxtext_utils.get_save_and_offload_names(cfg)
      pol = jax.checkpoint_policies.save_and_offload_only_these_names(
          names_which_can_be_saved=sn, names_which_can_be_offloaded=on, offload_src="device", offload_dst="pinned_host"
      )

      def fwd_loss(p_in, xa):
        m = nnx.merge(gd, p_in, rest)
        out, _, _ = m(xa)
        ovf = nnx.pop(m, nnx.Intermediate)["moe_has_overflow"].get_value()
        return jnp.sum(jnp.square(out.astype(jnp.float32)) * ct_in), (out, ovf)

      step = jax.jit(jax.value_and_grad(jax.checkpoint(fwd_loss, policy=pol), argnums=(0, 1), has_aux=True))
      tr_r, tr_g = _trace_count_ra2a_and_gmm(jax.make_jaxpr(step)(params, x_in).jaxpr)
      comp = step.lower(params, x_in).compile()
      return tr_r, tr_g, comp.as_text() or "", (comp(params, x_in) if run_out else None)

  @parameterized.named_parameters(
      ("f32_dropless_ragged", "float32", -1.0, True, False, None),
      ("bf16_capped_overflow", "bfloat16", 0.5, False, False, None),
      ("cp_as_ep_bf16", "bfloat16", 0.5, False, True, None),
      ("cp_as_ep_singleton_bf16", "bfloat16", -1.0, False, True, 1),
  )
  def test_ep_prescaled_parity_remat_skip_and_negative_controls(self, dtype_str, rbf, use_ragged, cp_ep, b_ov):
    if jax.device_count() < 2:
      self.skipTest("EP>1 prescaled test requires at least 2 devices")
    devs = jax.devices()[:2] if cp_ep else jax.devices()[: 2 * (jax.device_count() // 2)]
    bsz, fsdp = (b_ov or len(devs)), (1 if cp_ep else len(devs) // 2)
    mp = "highest" if dtype_str == "float32" else "default"
    base = f"dtype={dtype_str} matmul_precision={mp} ragged_buffer_factor={rbf} use_ragged_sort={use_ragged}"
    ep_s = " custom_mesh_and_rule=cp-as-ep ici_context_parallelism=2 ici_expert_parallelism=1" if cp_ep else ""
    cm = f"{base} ici_fsdp_parallelism={fsdp}{ep_s}"
    cfg_pre, mesh, l_pre = self._moe(f"{cm} moe_routed_output=device moe_ep_prescaled_weights=true", len(devs))
    nr = (f"{base} ici_expert_parallelism=1 ici_fsdp_parallelism=1", 1, None) if b_ov == 1 else (cm, None, mesh)
    cfg_ref, m_ref, l_ref = self._moe(f"{nr[0]} moe_routed_output=remat moe_ep_prescaled_weights=false", *nr[1:])
    l_off = cfg_off = None
    if b_ov == 1:
      p_pre, p_ref = jax.device_get(nnx.state(l_pre, nnx.Param)), nnx.state(l_ref, nnx.Param)
      nnx.update(l_ref, jax.tree.map(jax.device_put, p_pre, sharding.nnx_construct_named_sharding(p_ref, m_ref)))
    else:
      cfg_off, _, l_off = self._moe(f"{cm} moe_routed_output=device moe_ep_prescaled_weights=false", mesh=mesh)
    x_raw = jax.random.normal(jax.random.key(41), (bsz, 8, 256), getattr(jnp, dtype_str))
    ct_raw = 0.5 + jax.random.uniform(jax.random.key(42), x_raw.shape, jnp.float32)
    ref_r, ref_g, _, ref_out = self._run_step(m_ref, cfg_ref, l_ref, x_raw, ct_raw, rep=b_ov == 1)
    pre_r, pre_g, pre_hlo, pre_out = self._run_step(mesh, cfg_pre, l_pre, x_raw, ct_raw, chk_cp=cp_ep)
    (l_ref_v, (o_ref, _)), (g_ref, dx_ref), (l_pre_v, (o_pre, ovf)), (g_pre, dx_pre) = (*ref_out, *pre_out)
    self.assertTrue(rbf <= 0.0 or bool(np.any(np.asarray(ovf))))
    tol, leaves = (1e-4 if dtype_str == "float32" else 2.5e-2), jax.tree.leaves_with_path
    self.assertEqual(jax.tree.structure(g_pre), jax.tree.structure(g_ref))
    np.testing.assert_allclose(float(l_pre_v), float(l_ref_v), rtol=tol, atol=tol)
    for ap, ar in [(o_pre, o_ref), (dx_pre, dx_ref), *zip(jax.tree.leaves(g_pre), jax.tree.leaves(g_ref))]:
      b = np.asarray(ar, np.float32)
      np.testing.assert_allclose(np.asarray(ap, np.float32), b, tol, tol * max(float(np.abs(b).max()), 1e-6))
    gate_ref = next(np.asarray(g, np.float32) for p, g in leaves(g_ref) if "gate" in str(p))
    mags = [max(float(np.abs(g).max()) for p, g in leaves(g_pre) if k in str(p)) for k in ("gate", "wo")]
    self.assertGreater(min(mags), 1e-4)
    u_rows = (bsz * 8 * 2) // len(devs)
    c_rows = moe.RoutedMoE.get_ragged_buffer_size(u_rows, 2, 4, 2, rbf)
    pre_c = _compiled_hlo_ep_counts(pre_hlo, 256, c_rows, u_rows, dtype_str)
    self.assertEqual(pre_c[:3], (5, 2, 2))
    if l_off is not None:
      off_r, off_g, off_hlo, _ = self._run_step(mesh, cfg_off, l_off, x_raw, ct_raw, run_out=False)
      off_c = _compiled_hlo_ep_counts(off_hlo, 256, c_rows, u_rows, dtype_str)
      self.assertTrue(pre_r < min(ref_r, off_r) and pre_g < min(ref_g, off_g) and off_c == (6, 3, 0, pre_c[3] + 1))
    ep_op, fwd, bwd = moe._ep_ra2a_1d_weights, moe._ep_ra2a_1d_weights_fwd, moe._ep_ra2a_1d_weights_bwd
    try:
      ep_op.defvjp(fwd, lambda i, o, a, r, g: bwd(i, o, a, r, jnp.roll(g, 1, axis=0)))
      bad_gs = self._run_step(mesh, cfg_pre, l_pre, x_raw, ct_raw)[3][1][0]
      bad_g = next(np.asarray(g, np.float32) for p, g in leaves(bad_gs) if "gate" in str(p))
      self.assertGreater(float(np.max(np.abs(bad_g - gate_ref))), 1e-2)
      if rbf <= 0.0:
        ep_op.defvjp(_nan_ep_fwd, bwd)
        (l_ok, (o_ok, _)), (g_ok, dx_ok) = self._run_step(mesh, cfg_pre, l_pre, x_raw, ct_raw)[3]
        self.assertTrue(all(bool(jnp.all(jnp.isfinite(a))) for a in jax.tree.leaves((l_ok, g_ok, dx_ok))))
        np.testing.assert_allclose(np.asarray(o_ok, np.float32), np.asarray(o_ref, np.float32), rtol=tol, atol=tol)
    finally:
      ep_op.defvjp(fwd, bwd)


if __name__ == "__main__":
  absltest.main()
