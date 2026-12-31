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

"""Unit and compiled-HLO tests for the core `m3.infra.fsdp_prefetch` pipeline."""

import collections
import re
from unittest import mock

from absl.testing import absltest, parameterized
from flax import nnx
import jax
from jax import checkpoint_policies as cp
import jax.numpy as jnp
from jax.sharding import AbstractMesh, AxisType, NamedSharding, PartitionSpec as P
import numpy as np

from maxtext.layers import fsdp_prefetch_common as common, fsdp_prefetch_overlap_transform
from maxtext.m3 import models as m3_models
from maxtext.m3.core.sharding import create_mesh, sharding_from_config
from maxtext.m3.infra import fsdp_prefetch, remat, scan
from maxtext.utils import max_logging
from tests.utils import m3_test_utils

_AG_RE = re.compile(r"\ball-gather(?:-start)?\(")
_ASYNC_CALL_RE = re.compile(r"\basync-start\(.*\bcalls=\{?(%[\w.\-]+)")
_ASYNC_END_RE = re.compile(r"\basync-(?:update|done)\(")
_RS_RE = re.compile(r"\breduce-scatter(?:-start)?\(")
_AR_RE = re.compile(r"\ball-reduce(?:-start)?\(")
_AR_RS_RE = re.compile(r"\ball-reduce(?:-start)?\(([^)]*)\).*reduce_scatter")
_MATMUL_RE = re.compile(r"(?:^|\s|=)(?:dot|convolution)\(")
_ALIAS_RE = re.compile(
    r"=\s*(?:[^=]+\s+)?(?:bitcast|copy(?:-start|-done)?|reshape|get-tuple-element|"
    r"all-gather-done|(?:async|custom-call)-(?:update|done))\(([^)]*)\)"
)
_FakeDev = collections.namedtuple("_FakeDev", ["device_kind", "platform", "num_cores"], defaults=("TPU7x", "tpu", 2))
_FSDP_SPEC = (P("fsdp", None), P(None, "fsdp"))
_NON_FSDP, _FALLBACK = (P("fsdp", None), P(None, None)), (P("fsdp", None), P(("fsdp", "tensor"), None))


class _MiniBlock(nnx.Module):
  """Minimal 2-MLP FSDP-sharded block."""

  def __init__(self, dim, mesh, *, explicit, rngs, w_specs=_FSDP_SPEC, batch_axes="fsdp"):
    def mk(sh, sp):
      return nnx.Param(jax.device_put(jax.random.normal(rngs.params(), sh, jnp.float32) * 0.2, NamedSharding(mesh, sp)))

    self.w1, self.w2 = mk((dim, dim * 2), w_specs[0]), mk((dim * 2, dim), w_specs[1])
    self._out_shd = P(batch_axes, None, None) if explicit else None

  def __call__(self, x):
    h = jax.nn.silu(jnp.einsum("bsd,df->bsf", x, self.w1[...], out_sharding=self._out_shd))
    return x + jnp.einsum("bsf,fd->bsd", h, self.w2[...], out_sharding=self._out_shd)


def _rand_x(mesh, seed: int, sp):
  return jax.device_put(jax.random.normal(jax.random.key(seed), (mesh.size, 4, 8), jnp.float32), NamedSharding(mesh, sp))


def _stack_blocks(n: int, mesh, *, explicit: bool, scan_axis: int = 1, batch_axes="fsdp", tp=None, w_specs=None):
  sp = w_specs or (P(batch_axes, tp), P(tp, batch_axes))
  ls = [_MiniBlock(8, mesh, explicit=explicit, w_specs=sp, batch_axes=batch_axes, rngs=nnx.Rngs(i)) for i in range(n)]
  gd, st = nnx.graphdef(ls[0]), jax.tree.map(lambda *xs: jnp.stack(xs, axis=scan_axis), *[nnx.state(l) for l in ls])
  s3 = tuple(P(s[0], None, s[1]) if scan_axis == 1 else P(None, s[0], s[1]) for s in sp)
  pl, td = jax.tree_util.tree_flatten(st)
  return gd, pl, td, sp, s3, tuple(scan_axis if getattr(p, "ndim", 0) > scan_axis else 0 for p in pl)


def _val_grad_fn(blk, mesh, n: int, *, use_pf: bool, layer_specs=None, remat_p=None, grad=True):
  """Builds compiled loss/grad (or forward-only) callable for stacked blocks."""
  gd, _, td, sp, _, ax = blk
  ls, rp = sp if layer_specs is None else layer_specs, remat_p or cp.nothing_saveable
  pf_kw = {"mesh": mesh, "layer_specs": ls, "leaf_scan_axes": ax, "remat_policy": rp}

  def _loss(pl, x):
    if use_pf:
      y = fsdp_prefetch.run_prefetch_pipeline(gd, tuple(pl), td, x, n, **pf_kw)
    else:
      ws = jax.tree_util.tree_unflatten(td, [jnp.moveaxis(v, a, 0) for v, a in zip(pl, ax)])
      y = jax.lax.scan(lambda c, w: (nnx.merge(gd, w)(c), None), x, ws, length=n)[0]
    return jnp.mean(y**2)

  return jax.jit(jax.value_and_grad(_loss, argnums=(0, 1)) if grad else _loss)


def _called_comp_re(comps, pred):
  names = sorted(n for n, lns in comps.items() if any(pred(l) for l in lns))
  if not names:
    return None
  pats = "|".join(re.escape(n) for n in names)
  return re.compile(rf"(?:calls|called_computations)=\{{?(?:[^}}]*,\s*)?(?:{pats})(?![\w.\-])")


def _comm_res(cs):
  sc = {n: ls for n, ls in cs.items() if "compute_on" in n}
  return _called_comp_re(cs, _AG_RE.search), _called_comp_re(sc, lambda l: bool(_RS_RE.search(l) or _AR_RE.search(l)))


def _has_comp_call(comp_re, line: str) -> bool:
  return comp_re is not None and not _ASYNC_END_RE.search(line) and bool(comp_re.search(line))


def _grad_comm(lns, rs_comp_re=None):
  rs = [i for i, l in enumerate(lns) if _RS_RE.search(l) or _has_comp_call(rs_comp_re, l)]
  if rs:
    return rs, len(rs)
  hits = [(i, m) for i, l in enumerate(lns) if (m := _AR_RS_RE.search(l))]
  return [i for i, _ in hits], sum(len(m.group(1).split(",")) for _, m in hits)


def _ag_indices(lns, comps, *, ag_comp_re=None):
  ag_c = {n for n, cs in comps.items() if any(_AG_RE.search(s) for s in cs)}
  return [
      i
      for i, l in enumerate(lns)
      if _AG_RE.search(l) or ((m := _ASYNC_CALL_RE.search(l)) and m.group(1) in ag_c) or _has_comp_call(ag_comp_re, l)
  ]


def _loop_body(comps, *, has_rs: bool, scope_re=None, require_ag: bool = True, ag_comp_re=None, rs_comp_re=None):
  skip = ("%main", "%fused_", "%wrapped_", "%wide.windowed_")
  for n, l in comps.items():
    if not n.startswith(skip) and l[-1].startswith("ROOT %tuple") and any("while/body" in s for s in l):
      if (scope_re is None or any(scope_re.search(s) for s in l)) and (
          not require_ag or _ag_indices(l, comps, ag_comp_re=ag_comp_re)
      ):
        if (bool(_grad_comm(l, rs_comp_re)[0]) or (not require_ag and any(_AR_RE.search(s) for s in l))) == has_rs:
          return l
  raise IndexError("matching loop body not found")


def _root_uses_ag(lns, ag_idx):
  vs = {lns[i].split("=", 1)[0].strip() for i in ag_idx}
  if not vs or not lns[-1].startswith("ROOT "):
    return False
  for l in lns[:-1]:
    if (m := _ALIAS_RE.search(l)) and any(re.search(rf"(?<![%\w.\-]){re.escape(v)}(?![\w.\-])", m.group(1)) for v in vs):
      vs.add(l.split("=", 1)[0].strip())
  return any(re.search(rf"(?<![%\w.\-]){re.escape(v)}(?![\w.\-])", lns[-1]) for v in vs)


def _hlo_comps(hlo_text: str) -> dict[str, list[str]]:
  """Splits compiled HLO text into `{computation_name: [instruction_lines]}`."""
  comps, cur = {}, None
  for ln in hlo_text.splitlines():
    if (m := re.match(r"^(?:ENTRY\s+)?(%[\w.\-]+)\s*\(", ln)) and ln.rstrip().endswith("{"):
      cur, comps[m.group(1)] = m.group(1), []
    elif ln.strip() == "}" and cur is not None:
      cur = None
    elif cur is not None and "=" in ln:
      comps[cur].append(ln.strip())
  return comps


class CoreFsdpPrefetchPipelineTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    _enable_cache_metadata(self)
    if jax.device_count() < 4:
      self.skipTest("Requires at least 4 host devices.")
    self.m4 = create_mesh(devices=jax.devices()[:4], ici={"fsdp": 4}, explicit=True)

  @parameterized.named_parameters(
      ("explicit_2l_ax1", True, 2, {"fsdp": 4}, {}),
      ("explicit_6l_ax1", True, 6, {"fsdp": 4}, {}),
      ("auto_6l_ax1", False, 6, {"fsdp": 4}, {}),
      ("explicit_6l_ax0", True, 6, {"fsdp": 4}, {"scan_axis": 0}),
      ("fsdp2_tp2", True, 4, {"fsdp": 2, "tensor": 2}, {"tp": "tensor"}),
      ("fsdp2_fsdp_t2", True, 4, {"fsdp": 2, "fsdp_transpose": 2}, {"batch_axes": ("fsdp", "fsdp_transpose")}),
      ("data2_fsdp2", True, 4, {"data": 2, "fsdp": 2}, {"batch_axes": ("data", "fsdp"), "w_specs": _FSDP_SPEC}),
      ("nonfull_remat_4l", True, 4, {"fsdp": 4}, {"remat_p": cp.dots_with_no_batch_dims_saveable}),
      ("explicit_gather_fallback", True, 4, {"fsdp": 2, "tensor": 2}, {"w_specs": _FALLBACK}),
      ("auto_gather_fallback", False, 4, {"fsdp": 2, "tensor": 2}, {"w_specs": _FALLBACK}),
      ("auto_none_leaf", False, 4, {"fsdp": 4}, {"w_specs": _NON_FSDP, "layer_specs": (P("fsdp", None), None)}),
  )
  def test_pipeline_matches_lax_scan_loss_and_grads_with_negative_control(self, explicit, n, ici, kw):
    kw = dict(kw)
    remat_p, layer_specs, batch_axes = kw.pop("remat_p", None), kw.pop("layer_specs", None), kw.get("batch_axes", "fsdp")
    mesh = create_mesh(devices=jax.devices()[:4], ici=ici, explicit=explicit)
    self.enter_context(jax.set_mesh(mesh))
    blk = _stack_blocks(n, mesh, explicit=explicit, **kw)
    x0 = _rand_x(mesh, 7, P(batch_axes, None, None))
    l_ref, g_ref = _val_grad_fn(blk, mesh, n, use_pf=False)(blk[1], x0)
    pf_fn = _val_grad_fn(blk, mesh, n, use_pf=True, layer_specs=layer_specs, remat_p=remat_p)
    l_pf, g_pf = pf_fn(blk[1], x0)
    np.testing.assert_allclose(l_pf, l_ref, rtol=1e-6, atol=1e-6)
    jax.tree.map(lambda a, b: np.testing.assert_allclose(a, b, rtol=1e-5, atol=1e-5), g_pf, g_ref)
    if n == 2:
      np.testing.assert_allclose(_val_grad_fn(blk, mesh, n, use_pf=True, grad=False)(blk[1], x0), l_ref, 1e-6, 1e-6)
    pert = [p + 0.5 if i == 0 else p for i, p in enumerate(blk[1])]
    self.assertGreater(abs(float(pf_fn(pert, x0)[0]) - float(l_ref)), 1e-3)

  def test_run_prefetch_pipeline_validates_length(self):
    mesh, mixed = self.m4, AbstractMesh((2, 2), ("data", "fsdp"), axis_types=(AxisType.Explicit, AxisType.Auto))
    with jax.set_mesh(mesh):
      gd, pl, td, sp, _, ax = _stack_blocks(4, mesh, explicit=True)
      x0 = _rand_x(mesh, 1, P("fsdp", None, None))
      c1 = [(1, mesh, sp, "length >= 2"), (2, mesh, sp, "length=2"), (6, mesh, sp, "length=6")]
      c2 = [(4, mesh, sp[:1], "layer_specs"), (4, mesh, sp + (None,), "layer_specs"), (4, mixed, sp, "mixes explicit")]
      for bad_n, m_i, lsp, pat in c1 + c2:
        with self.assertRaisesRegex(ValueError, pat):
          fsdp_prefetch.run_prefetch_pipeline(gd, tuple(pl), td, x0, bad_n, mesh=m_i, layer_specs=lsp, leaf_scan_axes=ax)

  def test_rs_one_single_fallback_path_and_abstract_mesh_aot(self):
    sds = jax.ShapeDtypeStruct
    with jax.set_mesh(mesh := self.m4):
      gdef, pl0, p_td, specs, sp3, axes = blk = _stack_blocks(4, mesh, explicit=True)
      c_tl = (jax.tree_util.tree_structure({}), (), (), cp.nothing_saveable, lambda k, b: b())
      ctx = fsdp_prefetch._PrefetchCtx(mesh, True, (), axes, specs, p_td, *c_tl)  # pylint: disable=protected-access
      with mock.patch.object(common, "explicit_fsdp_reduce_scatter", return_value=None) as rs_m:
        rs_fn = fsdp_prefetch._prefetch_setup(gdef, tuple(pl0), (), ctx)[2]  # pylint: disable=protected-access
        ur_shd = NamedSharding(mesh, P(None, None, unreduced=frozenset({"fsdp"})))
        jax.jit(rs_fn).trace([sds(s, jnp.float32, sharding=ur_shd) for s in ((8, 16), (16, 8))])
        self.assertEqual(rs_m.call_count, 2)
      w_u = jax.device_put(jnp.ones((4, 4)), NamedSharding(mesh, P(None, "fsdp")))
      ur_arr = jax.jit(lambda a: jnp.einsum("ij,kj->ik", a, a, out_sharding=P(None, None, unreduced={"fsdp"})))(w_u)
      self.assertEqual(fsdp_prefetch._sharding_axes_of_pytree(ur_arr), frozenset())  # pylint: disable=protected-access
    for expl in (True, False):
      m2 = create_mesh(devices=jax.devices()[:4], ici={"fsdp": 2, "tensor": 2}, explicit=expl)
      with jax.set_mesh(m2):
        c2 = fsdp_prefetch._PrefetchCtx(m2, expl, (), (0, 0), _FALLBACK, p_td, *c_tl)  # pylint: disable=protected-access
        ins = [sds(sh, jnp.float32, sharding=NamedSharding(m2, sp)) for sh, sp in zip(((8, 16), (16, 8)), _FALLBACK)]
        t = jax.jit(fsdp_prefetch._prefetch_setup(gdef, tuple(ins), (), c2)[1]).trace(ins)  # pylint: disable=protected-access
        chk = t.out_avals[1].sharding.spec == P("tensor", None) if expl else '[{"tensor"}, {}]' in t.lower().as_text()
        self.assertTrue(chk)
    amesh = AbstractMesh((4,), ("fsdp",), axis_types=(AxisType.Explicit,), abstract_device=_FakeDev())
    with jax.sharding.use_abstract_mesh(amesh):
      with mock.patch.object(fsdp_prefetch_overlap_transform, "register_transform") as reg_m:
        x_a = jax.ShapeDtypeStruct((4, 4, 8), jnp.float32, sharding=NamedSharding(amesh, P("fsdp", None, None)))
        p_a = [jax.ShapeDtypeStruct(p.shape, jnp.float32, sharding=NamedSharding(amesh, s)) for p, s in zip(pl0, sp3)]
        hlo_a = _val_grad_fn(blk, amesh, 4, use_pf=True).trace(p_a, x_a).lower(lowering_platforms=("tpu",)).as_text()
        self.assertTrue("stablehlo.all_gather" in hlo_a and "stablehlo.reduce_scatter" in hlo_a)
        reg_m.assert_called_once_with(platforms="tpu")

  def test_compiled_hlo_prefetches_next_layer_before_compute_ends(self):
    self.enter_context(jax.set_mesh(mesh := self.m4))
    blk, x0 = _stack_blocks(6, mesh, explicit=True), _rand_x(mesh, 9, P("fsdp", None, None))
    hlo_off, hlo_on = (_val_grad_fn(blk, mesh, 6, use_pf=p).lower(blk[1], x0).compile().as_text() for p in (False, True))
    scope_re = re.compile(r'op_name="[^"]*fsdp_prefetch')
    self.assertTrue(scope_re.search(hlo_on) and not scope_re.search(hlo_off))
    comps = _hlo_comps(hlo_on)
    fwd, bwd = _loop_body(comps, has_rs=False, scope_re=scope_re), _loop_body(comps, has_rs=True, scope_re=scope_re)
    dot_c = {n for n, lns in comps.items() if any(_MATMUL_RE.search(l) for l in lns)}
    ag_idx = _ag_indices(fwd, comps)
    dot_idx = [i for i, l in enumerate(fwd) if _MATMUL_RE.search(l) or any(f"calls={c}" in l for c in dot_c)]
    self.assertTrue(len(ag_idx) >= 4 and min(ag_idx) < max(dot_idx) and _root_uses_ag(fwd, ag_idx))
    bwd_ag, (bwd_rs, bwd_rs_n) = _ag_indices(bwd, comps), _grad_comm(bwd)
    self.assertTrue(len(bwd_ag) >= 4 and bwd_rs_n >= 4 and max(bwd_ag) < max(bwd_rs) and _root_uses_ag(bwd, bwd_ag))
    off_fwd = _loop_body(off_comps := _hlo_comps(hlo_off), has_rs=False, require_ag=False)
    off_ag = _ag_indices(off_fwd, off_comps)
    self.assertTrue(len(off_ag) < len(ag_idx) and not _root_uses_ag(off_fwd, off_ag))

  def test_root_uses_ag_traces_async_collectives(self):
    hdr = "%ag_w () -> f32[8,4] {\n  ROOT %ag = f32[8,4] all-gather(%p)\n}\n%nop () -> f32[2,4] {\n  ROOT %x = copy(%p)\n}\n"
    tag = 'metadata={op_name="while/body/a"}'
    ag = f"  %ag.s = (f32[2,4], f32[8,4]) all-gather-start(%p), {tag}\n  %ag.d = all-gather-done(%ag.s)"
    as_ = f"  %as = async-start(%p), calls=CAL, {tag}\n  %au = async-update(%as)\n  %ad = async-done(%au), calls=CAL"

    def parse(ch, out, c="%ag_w"):
      return _hlo_comps(f"{hdr}%b () -> (f32[8,4]) {{\n{ch.replace('CAL', c)}\n  ROOT %tuple = tuple({out})\n}}")

    for ch, out in ((ag, "%ag.d"), (as_, "%ad")):
      body = _loop_body(cs := parse(ch, out), has_rs=False)
      self.assertTrue((idx := _ag_indices(body, cs)) == [0] and _root_uses_ag(body, idx))
      self.assertFalse(_root_uses_ag(_loop_body(parse(ch, "%other"), has_rs=False), idx))
    for s_ch, old, out in ((ag, "%ag.s", "%ag.d"), (as_, "%as", "%ad"), (as_, "%au", "%ad")):
      b_bad = _loop_body(cs_b := parse(s_ch.replace(f"({old})", "(%o)"), out), has_rs=False)
      self.assertFalse(_root_uses_ag(b_bad, _ag_indices(b_bad, cs_b)))
    cs_no = parse(as_, "%ad", "%nop")
    self.assertEqual(_ag_indices(cs_no["%b"], cs_no), [])
    with self.assertRaises(IndexError):
      _loop_body(cs_no, has_rs=False)
    ag_re = _comm_res(cs_a := parse(as_, "%ad"))[0]
    b_a = _loop_body(cs_a, has_rs=False, ag_comp_re=ag_re)
    self.assertEqual((idx_a := _ag_indices(b_a, cs_a, ag_comp_re=ag_re)), [0])
    self.assertTrue(_root_uses_ag(b_a, idx_a))
    b_ao = _loop_body(cs_ao := parse(as_.replace("(%au)", "(%o)"), "%ad"), has_rs=False, ag_comp_re=ag_re)
    self.assertEqual((idx_ao := _ag_indices(b_ao, cs_ao, ag_comp_re=ag_re)), [0])
    self.assertFalse(_root_uses_ag(b_ao, idx_ao))
    self.assertEqual(_ag_indices(["  %au = async-update(%as), calls=%ag_w"], cs_a, ag_comp_re=ag_re), [])
    rs_hdr = "%rs_compute_on () -> f32[2,4] {\n  ROOT %rs = f32[2,4] reduce-scatter(%p)\n}\n"
    rs_body = as_.replace("(%as)", "(%as), calls=CAL").replace("CAL", "%rs_compute_on")
    cs_r = _hlo_comps(f"{rs_hdr}%b () -> (f32[2,4]) {{\n{rs_body}\n  ROOT %tuple = tuple(%ad)\n}}")
    self.assertEqual(_grad_comm(cs_r["%b"], _comm_res(cs_r)[1]), ([0], 1))


def _enable_cache_metadata(testcase):
  """Preserves MLIR debug metadata (`op_name`) under cached xdist test runs."""
  prev = jax.config.jax_compilation_cache_include_metadata_in_key
  jax.config.update("jax_compilation_cache_include_metadata_in_key", True)
  testcase.addCleanup(jax.config.update, "jax_compilation_cache_include_metadata_in_key", prev)


def _tiny_qwen3(num_layers: int, remat_policy: str, scan_axis: int = 1, shard_mode: str = "explicit", ici=None):
  """Builds a tiny `qwen3-0.6b` config for fast CPU parity and HLO tests."""
  opts = {"base_emb_dim": 16, "base_mlp_dim": 32, "head_dim": 4, "vocab_size": 32, "max_target_length": 4}
  opts.update(attention="dot_product", dtype="float32", weight_dtype="float32", float32_logits="true")
  opts.update(logits_dot_in_fp32="true", scan_layers="true", base_num_decoder_layers=num_layers)
  opts.update(param_scan_axis=scan_axis, remat_policy=remat_policy, shard_mode=shard_mode)
  if ici:
    opts.update({f"ici_{k}_parallelism": v for k, v in ici.items()})
  return m3_test_utils.tiny_config("qwen3-0.6b", **opts)


def _build_qwen3(cfg, mesh, *, enable_prefetch: bool):
  """Builds scanned + remat Qwen3 model with optional FSDP weight prefetch."""
  m = remat.maybe_apply_remat(
      scan.maybe_apply_scan(m3_models.create_model(cfg, mesh, rngs=nnx.Rngs(0), sharding=sharding_from_config(cfg)), cfg),
      cfg,
  )
  return fsdp_prefetch.apply_fsdp_prefetch(m, mesh=mesh) if enable_prefetch else m


def _qwen3_batch(mesh, batch_axes="fsdp"):
  """Builds deterministic sharded tokens and positions for tiny Qwen3 tests."""
  shd, bsz = NamedSharding(mesh, P(batch_axes, None)), mesh.size
  tok = (jnp.arange(bsz * 4, dtype=jnp.int32).reshape((bsz, 4)) % 31) + 1
  return jax.device_put(tok, shd), jax.device_put(jnp.broadcast_to(jnp.arange(4, dtype=jnp.int32), (bsz, 4)), shd)


def _qwen3_step(m, tok, pos, *, explicit: bool, batch_axes="fsdp", logits_fn=None):
  """Evaluates Qwen3 loss and parameter gradients for explicit or auto meshes."""
  gdef, st = nnx.split(m)
  log_sm = jax.nn.log_softmax
  log_fn = jax.sharding.auto_axes(log_sm, out_sharding=P(batch_axes, None, None)) if explicit else log_sm

  def _loss(s):
    logits = nnx.merge(gdef, s)(tok, pos).logits
    return -jnp.mean(log_fn(logits if logits_fn is None else logits_fn(logits))[..., 0])

  return jax.value_and_grad(_loss)(st)


def _norm_hlo(hlo: str) -> str:
  """Canonicalizes XLA computation text by stripping debug tables and normalizing SSA/region IDs."""
  starts = [i for i in (hlo.find("\n%"), hlo.find("\nENTRY ")) if i >= 0]
  body = hlo[min(starts) + 1 :] if starts else hlo
  return re.sub(r"\s*\bstack_frame_id=\d+|,?\s*metadata=\{\s*\}|\.\d+", "", re.sub(r"\bregion_\d+", "region", body))


def _assert_qwen3_parity(testcase, cfg, mesh, *, explicit: bool, batch_axes="fsdp"):
  """Builds ref/prefetch Qwen3 models and asserts loss, parameter tree, and gradient parity."""
  tok, pos = _qwen3_batch(mesh, batch_axes=batch_axes)
  m_ref, m_pf = _build_qwen3(cfg, mesh, enable_prefetch=False), _build_qwen3(cfg, mesh, enable_prefetch=True)
  p_ref, p_pf = m3_test_utils.flat_params(m_ref), m3_test_utils.flat_params(m_pf)
  testcase.assertEqual(*({k: (v.shape, v.dtype) for k, v in p.items()} for p in (p_ref, p_pf)))
  step = jax.jit(lambda m, t, p: _qwen3_step(m, t, p, explicit=explicit, batch_axes=batch_axes))
  (l_ref, g_ref), (l_pf, g_pf) = step(m_ref, tok, pos), step(m_pf, tok, pos)
  np.testing.assert_allclose(l_pf, l_ref, rtol=1e-6, atol=1e-6)
  gr, gp = (m3_test_utils.flat_params(nnx.merge(nnx.graphdef(m), g)) for m, g in ((m_ref, g_ref), (m_pf, g_pf)))
  for k in gr:
    np.testing.assert_allclose(gp[k], gr[k], rtol=1e-5, atol=1e-5, err_msg=str(k))
  return step, m_pf, tok, pos, l_ref


class Qwen3ScannedPrefetchTest(parameterized.TestCase):
  """Qwen3 ScannedLayers parity, guards, AbstractMesh runner, and compiled HLO tests."""

  def setUp(self):
    super().setUp()
    _enable_cache_metadata(self)
    if jax.device_count() < 4:
      self.skipTest("Requires at least 4 host devices.")

  @parameterized.named_parameters(
      ("explicit_full_pf", True, "full", 1, 6),
      ("auto_full_pf", False, "full", 1, 6),
      ("explicit_axis0_pf", True, "full", 0, 6),
      ("explicit_3layers_pf", True, "full", 1, 3),
      ("explicit_1layer_fallback", True, "full", 1, 1),
  )
  def test_qwen3_scanned_layers_parity(self, explicit, remat_policy, scan_axis, num_layers):
    devs = jax.devices()
    mesh = create_mesh(devices=devs, ici={"fsdp": len(devs)}, explicit=explicit)
    self.enter_context(jax.set_mesh(mesh))
    cfg = _tiny_qwen3(num_layers, remat_policy, scan_axis, "explicit" if explicit else "auto", {"fsdp": len(devs)})
    step, m_pf, tok, pos, l_ref = _assert_qwen3_parity(self, cfg, mesh, explicit=explicit)
    if num_layers == 6 and explicit:
      m_pf.decoder.layers.mlp.wi_0.kernel[...] = m_pf.decoder.layers.mlp.wi_0.kernel[...] + 0.5
      self.assertGreater(abs(float(step(m_pf, tok, pos)[0]) - float(l_ref)), 1e-4)

  @parameterized.named_parameters(
      ("fsdp2_tp2", {"fsdp": 2, "tensor": 2}, "fsdp"),
      ("fsdp2_fsdp_t2", {"fsdp": 2, "fsdp_transpose": 2}, ("fsdp", "fsdp_transpose")),
      ("fsdp2_dp2", {"data": 2, "fsdp": 2}, ("data", "fsdp")),
  )
  def test_qwen3_multiaxis_sharding(self, ici, batch_axes):
    mesh = create_mesh(devices=jax.devices()[:4], ici=ici, explicit=True)
    self.enter_context(jax.set_mesh(mesh))
    _assert_qwen3_parity(self, _tiny_qwen3(4, "full", 1, "explicit", ici), mesh, explicit=True, batch_axes=batch_axes)

  def test_guards_order_invariance_non_fsdp_and_abstract_mesh(self):
    mesh = create_mesh(devices=jax.devices()[:4], ici={"fsdp": 4}, explicit=True)
    cfg = _tiny_qwen3(4, "full", 1, "explicit", {"fsdp": 4})
    with jax.set_mesh(mesh):
      tok, pos = _qwen3_batch(mesh)
      m_none = _build_qwen3(_tiny_qwen3(4, "none", 1, "explicit", {"fsdp": 4}), mesh, enable_prefetch=True)
      with self.assertRaisesRegex(ValueError, "remat_policy='none'"):
        m_none(tok, pos)
      m_none.decoder.layers.remat = "full"
      with self.assertRaisesRegex(TypeError, "Expected Remat"):
        m_none(tok, pos)

      def _mk4(m):
        blks = [_MiniBlock(8, m, explicit=True, rngs=nnx.Rngs(i)) for i in range(4)]
        return scan.scan_layers(nnx.Sequential(*blks), param_scan_axis=1)

      seq_pipe = _mk4(mesh)
      seq_pipe._is_pipelined = True  # pylint: disable=protected-access
      with self.assertRaisesRegex(ValueError, "pipeline"):
        fsdp_prefetch.apply_fsdp_prefetch(seq_pipe, mesh=mesh)
      for f1, f2 in ((scan.maybe_apply_scan, remat.maybe_apply_remat), (remat.maybe_apply_remat, scan.maybe_apply_scan)):
        m_ord = m3_models.create_model(cfg, mesh, rngs=nnx.Rngs(0), sharding=sharding_from_config(cfg))
        m_ord = f2(f1(fsdp_prefetch.apply_fsdp_prefetch(m_ord, mesh=mesh), cfg), cfg)
        self.assertIsInstance(m_ord.decoder.layers.fsdp_prefetch, fsdp_prefetch.FsdpPrefetchRunner)
    mesh_dp = create_mesh(devices=jax.devices()[:4], ici={"data": 4}, explicit=True)
    with jax.set_mesh(mesh_dp):
      c_dp = _tiny_qwen3(4, "full", 1, "explicit", {"data": 4})
      _assert_qwen3_parity(self, c_dp, mesh_dp, explicit=True, batch_axes="data")
      with mock.patch.object(max_logging, "warning") as warn_m:
        fsdp_prefetch.apply_fsdp_prefetch(_MiniBlock(8, mesh_dp, explicit=True, rngs=nnx.Rngs(0)))
        self.assertEqual(warn_m.call_count, 1)
    amesh = AbstractMesh((4,), ("fsdp",), axis_types=(AxisType.Explicit,), abstract_device=_FakeDev())
    with (
        jax.sharding.use_abstract_mesh(amesh),
        mock.patch.object(fsdp_prefetch_overlap_transform, "register_transform") as reg_m,
    ):
      seq_a = nnx.eval_shape(lambda: _mk4(amesh))
      remat.apply_remat(seq_a, jax.checkpoint_policies.nothing_saveable)
      fsdp_prefetch.apply_fsdp_prefetch(seq_a, mesh=amesh)
      x_a = jax.ShapeDtypeStruct((4, 4, 8), jnp.float32, sharding=NamedSharding(amesh, P("fsdp", None, None)))
      tr_fn = jax.jit(jax.value_and_grad(lambda m, z: jnp.mean(m(z) ** 2)))
      self.assertIn("stablehlo.all_gather", tr_fn.trace(seq_a, x_a).lower(lowering_platforms=("tpu",)).as_text())
      reg_m.assert_called_once_with(platforms="tpu")
    with jax.set_mesh(mesh_ur := create_mesh(devices=jax.devices()[:4], ici={"data": 2, "fsdp": 2}, explicit=True)):
      x_ur = jax.device_put(np.ones((2, 4), np.float32), NamedSharding(mesh_ur, P("data", "fsdp")))
      w_ur = jax.device_put(np.ones((2, 8), np.float32), NamedSharding(mesh_ur, P("data", None)))
      sp_u = P("fsdp", None, unreduced=frozenset({"data"}))
      arr_ur = jax.jit(lambda a, b: jnp.einsum("db,df->bf", a, b, out_sharding=sp_u))(x_ur, w_ur)
      self.assertEqual(fsdp_prefetch._sharding_axes_of_pytree(arr_ur), frozenset({"fsdp"}))  # pylint: disable=protected-access
      with self.assertRaisesRegex(NotImplementedError, "floating-point kwargs"):
        kw = {"mesh": mesh_ur, "layer_specs": (), "leaf_scan_axes": (), "dyn_kw_leaves": (x_ur,)}
        fsdp_prefetch.run_prefetch_pipeline(None, (), None, x_ur, 2, **kw)

  def test_qwen3_hlo_off_byte_identical_and_on_overlaps(self):
    mesh_dp = create_mesh(devices=jax.devices()[:4], ici={"data": 4}, explicit=True)
    with jax.set_mesh(mesh_dp):
      cfg_dp, (tok_dp, pos_dp) = _tiny_qwen3(6, "full", 1, "explicit", {"data": 4}), _qwen3_batch(mesh_dp, "data")

      def comp_dp(pf: bool, lfn=None):
        st_fn = jax.jit(lambda x, t, p: _qwen3_step(x, t, p, explicit=True, batch_axes="data", logits_fn=lfn))
        return st_fn.lower(_build_qwen3(cfg_dp, mesh_dp, enable_prefetch=pf), tok_dp, pos_dp).compile().as_text()

      h_plain = _norm_hlo(comp_dp(False))
      self.assertEqual(_norm_hlo(comp_dp(True)), h_plain)
      self.assertNotEqual(_norm_hlo(comp_dp(False, jax.lax.optimization_barrier)), h_plain)
    devs = jax.devices()
    mesh = create_mesh(devices=devs, ici={"fsdp": len(devs)}, explicit=True)
    with jax.set_mesh(mesh):
      cfg, (tok, pos) = _tiny_qwen3(6, "full", 1, "explicit", {"fsdp": len(devs)}), _qwen3_batch(mesh)

      def comp(pf: bool):
        st_fn = jax.jit(lambda m, t, p: _qwen3_step(m, t, p, explicit=True))
        return st_fn.lower(_build_qwen3(cfg, mesh, enable_prefetch=pf), tok, pos).compile().as_text()

      hlo_off, hlo_on = comp(False), comp(True)
      scope_re = re.compile(r'op_name="[^"]*fsdp_prefetch')
      self.assertIsNone(scope_re.search(hlo_off))
      self.assertIsNotNone(scope_re.search(hlo_on))
      comps = _hlo_comps(hlo_on)
      on_ag_re, on_rs_re = _comm_res(comps)
      fwd = _loop_body(comps, has_rs=False, scope_re=scope_re, ag_comp_re=on_ag_re, rs_comp_re=on_rs_re)
      dot_comps = {n for n, lns in comps.items() if any(_MATMUL_RE.search(l) for l in lns)}
      ag_idx = _ag_indices(fwd, comps, ag_comp_re=on_ag_re)
      dot_idx = [i for i, l in enumerate(fwd) if _MATMUL_RE.search(l) or any(f"calls={c}" in l for c in dot_comps)]
      self.assertTrue(len(ag_idx) >= 12 and min(ag_idx) < max(dot_idx) and _root_uses_ag(fwd, ag_idx))
      bwd = _loop_body(comps, has_rs=True, scope_re=scope_re, ag_comp_re=on_ag_re, rs_comp_re=on_rs_re)
      bwd_ag, (bwd_rs, bwd_rs_cnt) = _ag_indices(bwd, comps, ag_comp_re=on_ag_re), _grad_comm(bwd, on_rs_re)
      self.assertTrue(len(bwd_ag) >= 12 and bwd_rs_cnt >= 12 and max(bwd_ag) < max(bwd_rs))
      self.assertTrue(_root_uses_ag(bwd, bwd_ag))
      off_comps = _hlo_comps(hlo_off)
      off_ag_re, off_rs_re = _comm_res(off_comps)
      off_fwd = _loop_body(off_comps, has_rs=False, require_ag=False, ag_comp_re=off_ag_re, rs_comp_re=off_rs_re)
      off_ag = _ag_indices(off_fwd, off_comps, ag_comp_re=off_ag_re)
      self.assertTrue(len(off_ag) < len(ag_idx) and not _root_uses_ag(off_fwd, off_ag))


if __name__ == "__main__":
  absltest.main()
