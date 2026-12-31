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
import gc
import re
from typing import Any
from types import SimpleNamespace
from unittest import mock

from absl.testing import absltest, parameterized
from flax import nnx
import jax
from jax import ad_checkpoint, checkpoint_policies as cp
import jax.numpy as jnp
from jax.sharding import AbstractMesh, AxisType, NamedSharding, PartitionSpec as P
import numpy as np

from maxtext.configs.types import RematLocation
from maxtext.layers import fsdp_prefetch_common as common, fsdp_prefetch_overlap_transform
from maxtext.m3 import models as m3_models
from maxtext.m3.configs.pyconfig_bridge import ConfigMigrationError, from_pyconfig
from maxtext.m3.configs.training_config import TransformConfig
from maxtext.m3.core.sharding import create_mesh, sharding_from_config
from maxtext.m3.infra import fsdp_prefetch, remat, scan
from maxtext.m3.train import loop as m3_loop
from maxtext.utils import max_logging, model_creation_utils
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
      td0, td_k = jax.tree_util.tree_structure(()), jax.tree_util.tree_structure({})
      c_tl = (td0, False, td_k, (), (), (), cp.nothing_saveable, True, False, None, lambda k, b: b())
      ctx = fsdp_prefetch._PrefetchCtx(mesh, True, (), axes, specs, p_td, *c_tl)  # pylint: disable=protected-access
      with mock.patch.object(common, "explicit_fsdp_reduce_scatter", return_value=None) as rs_m:
        rs_fn = fsdp_prefetch._prefetch_setup(gdef, tuple(pl0), (), (), ctx)[3]  # pylint: disable=protected-access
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
        t = jax.jit(fsdp_prefetch._prefetch_setup(gdef, tuple(ins), (), (), c2)[2]).trace(ins)  # pylint: disable=protected-access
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

  def test_merge_offload_residual_layout_validates_count_shape_and_dtype(self):
    merge_fn = fsdp_prefetch._merge_offload_residual_layout  # pylint: disable=protected-access

    def mk(avs, mask=None):
      return common.ResidualLayout(None, (None,) * len(avs), avs, (False,) * len(avs) if mask is None else mask)

    a0, a1 = jax.core.ShapedArray((4, 8), jnp.float32), jax.core.ShapedArray((8,), jnp.bfloat16)
    raw = mk((a0, a1), (True, False))
    merged = merge_fn(raw, mk((a0, a1)))
    self.assertEqual((merged.saved_avals, merged.saved_offload_mask), ((a0, a1), (True, False)))
    dev_perm = mk((a1, a0))
    aligned = merge_fn(raw, dev_perm, raw_origins=(("op", 1), ("op", 2)), dev_origins=(("op", 2), ("op", 1)))
    self.assertEqual(aligned.saved_offload_mask, (False, True))
    o1, o2, sa = (("op", 1), ("op", 2)), (("op", 2), ("op", 1)), jax.core.ShapedArray
    for d, kw, pat in (
        (mk((a0,)), {}, "leaf count"),
        (mk((sa((4, 16), jnp.float32), a1)), {}, "leaf 0"),
        (mk((a0, sa((8,), jnp.float32))), {}, "leaf 1"),
        (dev_perm, {"raw_origins": (("op", 1), ("op", 1)), "dev_origins": o1}, "correspondence"),
        (dev_perm, {"raw_origins": (("op", 1),), "dev_origins": o2}, "origins must match"),
        (mk((a0, a0)), {"raw_origins": o1, "dev_origins": o2}, "leaf 0"),
    ):
      with self.assertRaisesRegex(ValueError, pat):
        merge_fn(raw, d, **kw)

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


def _tiny_qwen3(
    num_layers: int,
    remat_policy: str,
    scan_axis: int = 1,
    shard_mode: str = "explicit",
    ici=None,
    prefetch: bool = False,
    batch_size: int = 4,
    defer_rs: bool = False,
    **extra,
):
  """Builds a tiny `qwen3-0.6b` config for fast CPU parity and HLO tests."""
  opts = {"base_emb_dim": 16, "base_mlp_dim": 32, "head_dim": 4, "vocab_size": 32, "max_target_length": 4}
  opts.update(attention="dot_product", global_batch_size_to_train_on=batch_size, micro_batch_size_to_train_on=batch_size)
  opts.update(gradient_clipping_threshold=0.0, dtype="float32", weight_dtype="float32", float32_logits="true")
  opts.update(logits_dot_in_fp32="true", scan_layers="true", base_num_decoder_layers=num_layers)
  opts.update(param_scan_axis=scan_axis, remat_policy=remat_policy, shard_mode=shard_mode)
  opts.update(
      prefetch_fsdp_weights=str(prefetch).lower(), prefetch_fsdp_defer_grad_reduce_scatter=str(defer_rs).lower(), **extra
  )
  if ici:
    opts.update({f"ici_{k}_parallelism": v for k, v in ici.items()})
  return m3_test_utils.tiny_config("qwen3-0.6b", **opts)


def _build_qwen3(cfg, mesh, *, enable_prefetch: bool | None = None):
  """Builds scanned + remat Qwen3 model with optional or config-driven FSDP weight prefetch."""
  m = remat.maybe_apply_remat(
      scan.maybe_apply_scan(m3_models.create_model(cfg, mesh, rngs=nnx.Rngs(0), sharding=sharding_from_config(cfg)), cfg),
      cfg,
  )
  if enable_prefetch is None:
    return fsdp_prefetch.maybe_apply_fsdp_prefetch(m, cfg, mesh=mesh)
  return fsdp_prefetch.apply_fsdp_prefetch(m, mesh=mesh) if enable_prefetch else m


def _qwen3_batch(mesh, batch_axes="fsdp", seq_len: int = 4):
  """Builds deterministic sharded tokens and positions for tiny Qwen3 tests."""
  shd, bsz = NamedSharding(mesh, P(batch_axes, None)), mesh.size
  tok = (jnp.arange(bsz * seq_len, dtype=jnp.int32).reshape((bsz, seq_len)) % 31) + 1
  pos = jnp.broadcast_to(jnp.arange(seq_len, dtype=jnp.int32), (bsz, seq_len))
  return jax.device_put(tok, shd), jax.device_put(pos, shd)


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


class _StatefulLayer(nnx.Module):
  """Toy layer with tuple carry and mutable non-Param int/float state."""

  def __init__(self, dim: int, mesh, *, rngs: nnx.Rngs):
    self.w = nnx.Param(
        jax.device_put(
            jax.random.normal(rngs.params(), (dim, dim), jnp.float32) * 0.2, NamedSharding(mesh, P("fsdp", None))
        )
    )
    self.calls = nnx.Variable(jnp.array(0, jnp.int32), out_sharding=P())
    self.ema = nnx.Variable(jax.random.uniform(rngs.params(), (), jnp.float32), out_sharding=P())

  def __call__(self, carry, *, scale: float = 1.0):
    x, aux = carry
    self.calls[...] = self.calls[...] + 1
    h = jnp.tanh(jnp.einsum("bd,df->bf", x, self.w[...], precision=jax.lax.Precision.HIGHEST))
    y = h * scale * (1.0 + self.ema[...])
    self.ema[...] = self.ema[...] + jnp.mean(y)
    return (x + y, aux + jnp.mean(y**2))


class _DynamicKwargLayer(nnx.Module):
  """Toy layer consuming broadcast, sharded, and tuple floating-point `jax.Array` kwargs."""

  def __init__(self, dim: int, mesh, explicit: bool, *, out_axes: Any = "fsdp", rngs: nnx.Rngs):
    w = jax.device_put(
        jax.random.normal(rngs.params(), (dim, dim), jnp.float32) * 0.25, NamedSharding(mesh, P("fsdp", None))
    )
    self.w = nnx.Param(w, out_sharding=P("fsdp", None))
    self._explicit = explicit
    self._out_axes = out_axes

  def __call__(self, x, *, bias=None, cond=None, rope=None, pos=None, scale: float = 1.0):
    h = jnp.einsum(
        "bsd,df->bsf",
        x,
        self.w[...],
        precision=jax.lax.Precision.HIGHEST,
        out_sharding=P(self._out_axes, None, None) if self._explicit else None,
    )
    if bias is not None:
      h = h + bias
    if cond is not None:
      h = h + jnp.tanh(cond) * 0.5
    if rope is not None:
      h = h * rope[0] + jnp.roll(h, 1, axis=-1) * rope[1]
    h = ad_checkpoint.checkpoint_name(h, "query_proj")
    return x + jnp.tanh(h * (1.0 + 0.05 * pos[..., None].astype(x.dtype)) if pos is not None else h) * scale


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
    cfg = _tiny_qwen3(
        num_layers, remat_policy, scan_axis, "explicit" if explicit else "auto", {"fsdp": len(devs)}, batch_size=len(devs)
    )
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
    with jax.sharding.use_abstract_mesh(amesh):
      cfg_am = _tiny_qwen3(2, "full", 1, "explicit", prefetch=True)
      seq_am = nnx.eval_shape(
          lambda: scan.scan_layers(
              nnx.Sequential(*[_MiniBlock(8, amesh, explicit=True, rngs=nnx.Rngs(i)) for i in range(2)]),
              param_scan_axis=1,
          )
      )
      self.assertIs(fsdp_prefetch.maybe_apply_fsdp_prefetch(seq_am, cfg_am, mesh=amesh).fsdp_prefetch.mesh, amesh)
    with self.assertRaisesRegex(ValueError, "remat_policy='none'"):
      TransformConfig(prefetch_fsdp_weights=True, remat_policy="none")
    self.assertTrue(TransformConfig(prefetch_fsdp_weights=True).prefetch_fsdp_weights)
    _, tc_bridge = from_pyconfig(
        m3_test_utils.tiny_config(
            "qwen3-0.6b", scan_layers="true", prefetch_fsdp_weights="true", prefetch_fsdp_defer_grad_reduce_scatter="true"
        )
    )
    self.assertTrue(tc_bridge.transforms.prefetch_fsdp_defer_grad_reduce_scatter)
    self.assertTrue(tc_bridge.transforms.prefetch_fsdp_weights)
    tc_in_b = m3_test_utils.tiny_config("qwen3-0.6b", remat_policy="none")
    tc_in_b._pydantic_config.model_fields_set.add("prefetch_fsdp_weights")  # pylint: disable=protected-access
    tc_in_b._pydantic_config.prefetch_fsdp_weights = True  # pylint: disable=protected-access
    with self.assertRaisesRegex(ConfigMigrationError, "remat_policy='none'"):
      from_pyconfig(tc_in_b)
    with jax.set_mesh(mesh):
      cfg_on = _tiny_qwen3(4, "full", 1, "explicit", {"fsdp": 4}, prefetch=True)
      cfg_off = _tiny_qwen3(4, "full", 1, "explicit", {"fsdp": 4}, prefetch=False)
      m_mcu = model_creation_utils.from_config(cfg_on, mesh=mesh, rngs=nnx.Rngs(0))
      m_off_d = model_creation_utils.from_config(cfg_off, mesh=mesh, rngs=nnx.Rngs(0))
      self.assertIsInstance(m_mcu.decoder.layers.fsdp_prefetch, fsdp_prefetch.FsdpPrefetchRunner)
      self.assertIsNone(m_off_d.decoder.layers.fsdp_prefetch)
      m_lp, _ = m3_loop.setup_model(cfg_on, mesh)
      self.assertIsInstance(m_lp.decoder.layers.fsdp_prefetch, fsdp_prefetch.FsdpPrefetchRunner)
      tok, pos = _qwen3_batch(mesh)
      step_d = jax.jit(lambda m, t, p: _qwen3_step(m, t, p, explicit=True))
      l0, g0 = step_d(m_off_d, tok, pos)
      for dm in (m_mcu, m_lp):
        ld, gd = step_d(dm, tok, pos)
        np.testing.assert_allclose(ld, l0, rtol=1e-6, atol=1e-6)
        for k, rv in m3_test_utils.flat_params(nnx.merge(nnx.graphdef(m_off_d), g0)).items():
          np.testing.assert_allclose(
              m3_test_utils.flat_params(nnx.merge(nnx.graphdef(dm), gd))[k], rv, rtol=1e-5, atol=1e-5
          )
      ap = fsdp_prefetch.maybe_apply_fsdp_prefetch
      ns_p = SimpleNamespace(
          prefetch_fsdp_weights=True,
          scan_layers=True,
          parameter_memory_host_offload=False,
          ici_pipeline_parallelism=2,
          prefetch_fsdp_defer_grad_reduce_scatter=False,
      )
      with self.assertRaisesRegex(ValueError, "pipeline parallelism"):
        ap(m_off_d, ns_p, mesh=mesh)
      m_plain = _build_qwen3(cfg_off, mesh, enable_prefetch=False)
      self.assertIsNone(ap(m_plain, cfg_on, mesh=mesh, model_mode="decode").decoder.layers.fsdp_prefetch)
      cfg_h = SimpleNamespace(prefetch_fsdp_weights=True, scan_layers=True, parameter_memory_host_offload=True)
      for sc in (SimpleNamespace(), SimpleNamespace(prefetch_fsdp_weights=False), cfg_h):
        self.assertIsNone(ap(m_plain, sc, mesh=mesh).decoder.layers.fsdp_prefetch)
      self.assertIsNotNone(ap(m_plain, tc_bridge.transforms, mesh=mesh).decoder.layers.fsdp_prefetch)
      m_plain.decoder.layers.fsdp_prefetch = None
      with mock.patch.object(max_logging, "warning") as warn_w:
        self.assertIs(ap(m_plain, SimpleNamespace(prefetch_fsdp_weights=True, scan_layers=False)), m_plain)
        self.assertEqual(warn_w.call_count, 1)

      apply_cfg = fsdp_prefetch.maybe_apply_fsdp_prefetch

      def _dli_ns(val):
        return SimpleNamespace(
            prefetch_fsdp_weights=True,
            scan_layers=True,
            parameter_memory_host_offload=False,
            prefetch_fsdp_fp8_weights=False,
            prefetch_fsdp_defer_grad_reduce_scatter=False,
            decoder_layer_input=val,
        )

      fp8_on = _tiny_qwen3(4, "full", 1, "explicit", {"fsdp": 4}, prefetch=True, prefetch_fsdp_fp8_weights="true")
      tc_fp8 = TransformConfig(prefetch_fsdp_weights=True, prefetch_fsdp_fp8_weights=True)
      for bad_cfg in (fp8_on, tc_fp8):
        with self.assertRaisesRegex(ValueError, "prefetch_fsdp_fp8_weights"):
          apply_cfg(m_plain, bad_cfg, mesh=mesh)
      fp8_off = _tiny_qwen3(4, "full", 1, "explicit", {"fsdp": 4}, prefetch=False, prefetch_fsdp_fp8_weights="true")
      self.assertIsNone(apply_cfg(m_plain, fp8_off, mesh=mesh).decoder.layers.fsdp_prefetch)
      _, tc_dli = from_pyconfig(m3_test_utils.tiny_config("qwen3-0.6b", decoder_layer_input="offload"))
      self.assertEqual(tc_dli.transforms.decoder_layer_input, "offload")
      for raw_v, norm_v, exp_off in (
          (" OFFLOAD ", "offload", True),
          (" REMAT ", "remat", False),
          (" DEVICE ", "device", False),
          (RematLocation.REMAT, "remat", False),
      ):
        tc_v = TransformConfig(prefetch_fsdp_weights=True, decoder_layer_input=raw_v)
        self.assertEqual(tc_v.decoder_layer_input, norm_v)
        for ok_cfg in (tc_v, _dli_ns(raw_v)):
          self.assertIs(apply_cfg(m_plain, ok_cfg, mesh=mesh).decoder.layers.fsdp_prefetch.offload_layer_inputs, exp_off)
      with self.assertRaisesRegex(ValueError, "decoder_layer_input"):
        TransformConfig(decoder_layer_input="offlad")
      tc_bad = SimpleNamespace(**{**tc_v.model_dump(), "decoder_layer_input": "offlad"})
      for bad_dli in (tc_bad, _dli_ns("offlad")):
        with self.assertRaisesRegex(ValueError, "decoder_layer_input"):
          apply_cfg(m_plain, bad_dli, mesh=mesh)

  def test_qwen3_hlo_off_byte_identical_and_on_overlaps(self):
    mesh_dp = create_mesh(devices=jax.devices()[:4], ici={"data": 4}, explicit=True)
    with jax.set_mesh(mesh_dp):
      cfg_dp, (tok_dp, pos_dp) = _tiny_qwen3(6, "full", 1, "explicit", {"data": 4}), _qwen3_batch(mesh_dp, "data")

      def comp_dp(pf: bool, lfn=None):
        st_fn = jax.jit(lambda x, t, p: _qwen3_step(x, t, p, explicit=True, batch_axes="data", logits_fn=lfn))
        return st_fn.lower(_build_qwen3(cfg_dp, mesh_dp, enable_prefetch=pf), tok_dp, pos_dp).compile().as_text()

      h_plain = _norm_hlo(comp_dp(False))
      self.assertEqual(_norm_hlo(comp_dp(True)), h_plain)
      jax.clear_caches()
      gc.collect()
      self.assertEqual(_norm_hlo(comp_dp(True)), h_plain)
      self.assertNotEqual(_norm_hlo(comp_dp(False, jax.lax.optimization_barrier)), h_plain)
    devs = jax.devices()
    mesh = create_mesh(devices=devs, ici={"fsdp": len(devs)}, explicit=True)
    with jax.set_mesh(mesh):
      cfg = _tiny_qwen3(6, "full", 1, "explicit", {"fsdp": len(devs)}, prefetch=True, batch_size=len(devs))
      cfg_drs = _tiny_qwen3(
          6, "full", 1, "explicit", {"fsdp": len(devs)}, prefetch=True, defer_rs=True, batch_size=len(devs)
      )
      tok, pos = _qwen3_batch(mesh)

      def comp(pf: bool, drs: bool = False):
        m = _build_qwen3(cfg_drs if drs else cfg, mesh, enable_prefetch=None if drs else pf)
        return jax.jit(lambda x, t, p: _qwen3_step(x, t, p, explicit=True)).lower(m, tok, pos).compile().as_text()

      hlo_off, hlo_on, hlo_drs = comp(False), comp(True), comp(True, True)
      self.assertNotEqual(_norm_hlo(hlo_drs), _norm_hlo(hlo_on))
      scope_re = re.compile(r'op_name="[^"]*fsdp_prefetch')
      drs_comps = _hlo_comps(hlo_drs)
      drs_ag_re, drs_rs_re = _comm_res(drs_comps)
      drs_bwd = _loop_body(drs_comps, has_rs=True, scope_re=scope_re, ag_comp_re=drs_ag_re, rs_comp_re=drs_rs_re)
      drs_ag = _ag_indices(drs_bwd, drs_comps, ag_comp_re=drs_ag_re)
      drs_rs, drs_rs_cnt = _grad_comm(drs_bwd, drs_rs_re)
      self.assertGreaterEqual(drs_rs_cnt, 12)
      self.assertGreaterEqual(len(drs_ag), 12)
      drs_dot_c = {n for n, ls in drs_comps.items() if any(_MATMUL_RE.search(l) for l in ls)}
      drs_dots = [i for i, l in enumerate(drs_bwd) if _MATMUL_RE.search(l) or any(f"calls={c}" in l for c in drs_dot_c)]
      self.assertLess(
          sorted(drs_rs)[len(drs_rs) // 2 - 1] if drs_rs_re is not None else max(drs_rs),
          min(drs_dots) if drs_rs_re is not None else max(drs_ag),
      )
      self.assertTrue(_root_uses_ag(drs_bwd, drs_ag))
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

  def test_stateful_rest_and_sow_fail_closed(self):
    mesh = create_mesh(devices=jax.devices()[:4], ici={"fsdp": 4}, explicit=True)
    with jax.set_mesh(mesh):

      def mk(n_layers: int, pf: bool):
        sc = scan.scan_layers(
            nnx.Sequential(*[_StatefulLayer(8, mesh, rngs=nnx.Rngs(i)) for i in range(n_layers)]), param_scan_axis=1
        )
        sc.remat = remat.Remat(jax.checkpoint_policies.nothing_saveable)
        return fsdp_prefetch.apply_fsdp_prefetch(sc, sparse_core_id=-1, mesh=mesh) if pf else sc

      x = jax.device_put(jnp.ones((4, 8), jnp.float32) * 0.3, NamedSharding(mesh, P("fsdp", None)))
      a0 = jax.device_put(jnp.array(0.0, jnp.float32), NamedSharding(mesh, P()))

      def _loss_st(m):
        y, aux = m((x, a0), scale=0.5)
        return jnp.mean(y) + aux

      step = nnx.jit(nnx.value_and_grad(_loss_st))
      for n_layers in (2, 6):
        s_b, s_p = mk(n_layers, False), mk(n_layers, True)
        lb, gb = step(s_b)
        lp, gp = step(s_p)
        np.testing.assert_allclose(lp, lb, rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(gp.w[...], gb.w[...], rtol=1e-5, atol=1e-5)
        np.testing.assert_array_equal(s_p.calls[...], s_b.calls[...])
        np.testing.assert_allclose(s_p.ema[...], s_b.ema[...], rtol=1e-6, atol=1e-6)

      class _SowLayer(nnx.Module):
        """Toy layer allocating a new Intermediate variable inside `__call__`."""

        def __init__(self, rngs: nnx.Rngs):
          self.w = nnx.Param(jax.device_put(jnp.ones((8, 8), jnp.float32), NamedSharding(mesh, P("fsdp", None))))

        def __call__(self, x):
          self.leaked = nnx.Intermediate(x)
          return x @ self.w[...]

      ds = scan.scan_layers(nnx.Sequential(*[_SowLayer(nnx.Rngs(i)) for i in range(3)]), param_scan_axis=0)
      remat.apply_remat(ds, jax.checkpoint_policies.nothing_saveable)
      fsdp_prefetch.apply_fsdp_prefetch(ds, mesh=mesh)
      with self.assertRaisesRegex(ValueError, "cannot create new non-Param state"):
        nnx.jit(lambda m, z: m(z))(
            ds, jax.device_put(jnp.ones((4, 4, 8), jnp.float32), NamedSharding(mesh, P("fsdp", None, None)))
        )

  @parameterized.named_parameters(("explicit", True), ("auto", False))
  def test_floating_point_kwarg_gradients(self, explicit):
    devs = jax.devices()
    mesh = create_mesh(devices=devs, ici={"fsdp": len(devs)}, explicit=explicit)
    with jax.set_mesh(mesh):

      def mk(pf: bool):
        sc = scan.scan_layers(
            nnx.Sequential(*[_DynamicKwargLayer(128, mesh, explicit, rngs=nnx.Rngs(10 + i)) for i in range(6)]),
            param_scan_axis=1,
        )
        sc.remat = remat.Remat(jax.checkpoint_policies.nothing_saveable)
        return fsdp_prefetch.apply_fsdp_prefetch(sc, sparse_core_id=-1, mesh=mesh) if pf else sc

      mb, mp = mk(False), mk(True)
      sh_f, sh_r = NamedSharding(mesh, P("fsdp", None, None)), NamedSharding(mesh, P(None, None))
      x = jax.device_put(jax.random.normal(jax.random.key(1), (len(devs), 4, 128), jnp.float32), sh_f)
      b1 = jax.device_put(jnp.linspace(0.1, 0.8, 128, jnp.float32), NamedSharding(mesh, P(None)))
      c3 = jax.device_put(jax.random.normal(jax.random.key(2), (len(devs), 4, 128), jnp.float32), sh_f)
      rp = tuple(jax.device_put(jnp.ones((4, 128), jnp.float32) * v, sh_r) for v in (0.9, 0.1))
      pos = jax.device_put(
          jnp.broadcast_to(jnp.arange(4, dtype=jnp.int32), (len(devs), 4)), NamedSharding(mesh, P("fsdp", None))
      )

      def run_g(mod):
        gd, st = nnx.split(mod)
        fn = jax.jit(
            jax.value_and_grad(
                lambda s, b, c, r: jnp.sum(nnx.merge(gd, s)(x, bias=b, cond=c, rope=r, pos=pos, scale=0.7) ** 2),
                argnums=(0, 1, 2, 3),
            )
        )
        return fn, st, fn(st, b1, c3, rp)

      _, _, (lb, (gsb, gbb, gcb, (gcb0, gsb0))) = run_g(mb)
      with mock.patch.object(fsdp_prefetch, "run_prefetch_pipeline", wraps=fsdp_prefetch.run_prefetch_pipeline) as pf_m:
        fn_p, st_p, (lp, (gsp, gbp, gcp, (gcp0, gsp0))) = run_g(mp)
        self.assertEqual(pf_m.call_count, 1)
      self.assertIn("fsdp_prefetch", fn_p.trace(st_p, b1, c3, rp).jaxpr.pretty_print(name_stack=True))
      for ga in (gbp, gcp, gcp0, gsp0):
        self.assertGreater(float(jnp.linalg.norm(ga)), 1.0)
      for p, r in ((lp, lb), (gsp.w[...], gsb.w[...]), (gbp, gbb), (gcp, gcb), (gcp0, gcb0), (gsp0, gsb0)):
        np.testing.assert_allclose(p, r, rtol=1e-4, atol=1e-4)

  def test_deferred_reduce_scatter_multiaxis_and_expert_carry_parity(self):
    devs = jax.devices()
    mesh = create_mesh(devices=devs, ici={"fsdp": len(devs)}, explicit=True)
    with jax.set_mesh(mesh):
      cfg = _tiny_qwen3(6, "full", 1, "explicit", {"fsdp": len(devs)}, prefetch=True, defer_rs=True, batch_size=len(devs))
      tok, pos = _qwen3_batch(mesh)
      m_ref = _build_qwen3(cfg, mesh, enable_prefetch=False)
      m_drs = _build_qwen3(cfg, mesh)
      self.assertTrue(m_drs.decoder.layers.fsdp_prefetch.defer_grad_reduce_scatter)
      step = jax.jit(lambda m, t, p: _qwen3_step(m, t, p, explicit=True))
      lr, gr = step(m_ref, tok, pos)
      ld, gd = step(m_drs, tok, pos)
      np.testing.assert_allclose(ld, lr, rtol=1e-6, atol=1e-6)
      for k, rv in m3_test_utils.flat_params(nnx.merge(nnx.graphdef(m_ref), gr)).items():
        np.testing.assert_allclose(
            m3_test_utils.flat_params(nnx.merge(nnx.graphdef(m_drs), gd))[k], rv, rtol=1e-5, atol=1e-5
        )
    devs_ep = jax.devices()[:8] if len(jax.devices()) >= 8 else jax.devices()[:4]
    mesh_ep = create_mesh(devices=devs_ep, ici={"fsdp": len(devs_ep) // 2, "expert": 2}, explicit=True)
    with jax.set_mesh(mesh_ep):

      def mk_ep(pf: bool):
        sc = scan.scan_layers(
            nnx.Sequential(
                *[
                    _DynamicKwargLayer(8, mesh_ep, True, out_axes=("fsdp", "expert"), rngs=nnx.Rngs(20 + i))
                    for i in range(6)
                ]
            ),
            param_scan_axis=1,
        )
        sc.remat = remat.Remat(jax.checkpoint_policies.nothing_saveable)
        return fsdp_prefetch.apply_fsdp_prefetch(sc, defer_grad_reduce_scatter=True, mesh=mesh_ep) if pf else sc

      x_ep = jax.device_put(
          jax.random.normal(jax.random.key(3), (mesh_ep.size, 4, 8), jnp.float32),
          NamedSharding(mesh_ep, P(("fsdp", "expert"), None, None)),
      )
      lb, gb = nnx.jit(nnx.value_and_grad(lambda m: jnp.mean(m(x_ep) ** 2)))(mk_ep(False))
      lp, gp = nnx.jit(nnx.value_and_grad(lambda m: jnp.mean(m(x_ep) ** 2)))(mk_ep(True))
      np.testing.assert_allclose(lp, lb, rtol=1e-6, atol=1e-6)
      np.testing.assert_allclose(gp.w[...], gb.w[...], rtol=1e-5, atol=1e-5)

  def test_sparse_core_pinning_3d_layout_and_tensor_sequence_guard(self):
    for n in range(1, 6):
      self.assertFalse(fsdp_prefetch._has_multi_trip_loop(n))  # pylint: disable=protected-access
    self.assertTrue(fsdp_prefetch._has_multi_trip_loop(6))  # pylint: disable=protected-access

    class _Layer3D(nnx.Module):
      """Toy 3D FSDP-minor weight layer exercising SparseCore and fallback row-major layout pinning."""

      def __init__(self, target_mesh):
        self.w = nnx.Param(
            jax.device_put(jnp.ones((4, 8, 512), jnp.float32), NamedSharding(target_mesh, P(None, None, "fsdp")))
        )

      def __call__(self, x):
        return x + jnp.einsum("bsd,df->bsf", x, self.w[...].mean(axis=0)[:, :8], out_sharding=P("fsdp", None, None))

    def _lower_3d(device_kind: str, num_cores: int) -> str:
      target_mesh = AbstractMesh(
          (4,), ("fsdp",), axis_types=(AxisType.Explicit,), abstract_device=_FakeDev(device_kind, num_cores=num_cores)
      )
      with (
          jax.sharding.use_abstract_mesh(target_mesh),
          mock.patch.object(fsdp_prefetch_overlap_transform, "register_transform"),
      ):
        seq3 = nnx.eval_shape(
            lambda: scan.scan_layers(nnx.Sequential(*[_Layer3D(target_mesh) for _ in range(6)]), param_scan_axis=0)
        )
        remat.apply_remat(seq3, jax.checkpoint_policies.nothing_saveable)
        fsdp_prefetch.apply_fsdp_prefetch(seq3, defer_grad_reduce_scatter=True, mesh=target_mesh)
        x3 = jax.ShapeDtypeStruct((4, 4, 8), jnp.float32, sharding=NamedSharding(target_mesh, P("fsdp", None, None)))
        return (
            jax.jit(jax.value_and_grad(lambda m, z: jnp.mean(m(z) ** 2)))
            .trace(seq3, x3)
            .lower(lowering_platforms=("tpu",))
            .as_text()
        )

    hlo3 = _lower_3d("TPU7x", 2)
    self.assertIn('_xla_compute_type = "sparseoffload"', hlo3)
    self.assertRegex(hlo3, r"core_ids.{0,8}\[1\]")
    self.assertFalse(
        any("result_layouts = [dense<[2, 1, 0]>" in ln and "sparseoffload" not in ln for ln in hlo3.splitlines())
    )
    hlo_v6e = _lower_3d("TPU v6e", 1)
    self.assertNotIn('_xla_compute_type = "sparseoffload"', hlo_v6e)
    self.assertTrue(
        any("result_layouts = [dense<[2, 1, 0]>" in ln and "sparseoffload" not in ln for ln in hlo_v6e.splitlines())
    )
    amesh8 = AbstractMesh((8,), ("fsdp",), axis_types=(AxisType.Explicit,), abstract_device=_FakeDev("TPU7x", 2))
    sh8 = NamedSharding(amesh8, P("fsdp", None))
    self.assertFalse(
        fsdp_prefetch._uses_sparse_core_gather(  # pylint: disable=protected-access
            jax.ShapeDtypeStruct((6, 8, 8), jnp.float32), sh8, amesh8, 1, frozenset()
        )
    )
    with jax.sharding.use_abstract_mesh(amesh8):
      sc_hlo = (
          jax.jit(lambda a: common.explicit_fsdp_all_gather(a, amesh8, P("fsdp", None), P(None, None), sparse_core_id=1))
          .trace(jax.ShapeDtypeStruct((8, 8), jnp.float32, sharding=sh8))
          .lower(lowering_platforms=("tpu",))
          .as_text()
      )
      self.assertNotIn("sparseoffload", sc_hlo)
    devs_sp = jax.devices()
    sp_ici = {"fsdp": max(2, len(devs_sp) // 2), "tensor_sequence": 2}
    mesh_sp = create_mesh(devices=devs_sp, ici=sp_ici, explicit=True)
    with jax.set_mesh(mesh_sp):
      cfg_sp = _tiny_qwen3(6, "full", 1, "explicit", sp_ici, prefetch=True, batch_size=len(devs_sp))
      tok, pos = _qwen3_batch(mesh_sp)
      m_sp_r, m_sp_p = _build_qwen3(cfg_sp, mesh_sp, enable_prefetch=False), _build_qwen3(cfg_sp, mesh_sp)
      lr, gr = jax.jit(lambda m, t, p: _qwen3_step(m, t, p, explicit=True))(m_sp_r, tok, pos)
      lp, gp = jax.jit(lambda m, t, p: _qwen3_step(m, t, p, explicit=True))(m_sp_p, tok, pos)
      np.testing.assert_allclose(lp, lr, rtol=1e-6, atol=1e-6)
      for k, rv in m3_test_utils.flat_params(nnx.merge(nnx.graphdef(m_sp_r), gr)).items():
        np.testing.assert_allclose(
            m3_test_utils.flat_params(nnx.merge(nnx.graphdef(m_sp_p), gp))[k], rv, rtol=1e-5, atol=1e-5
        )
      cfg_sp_drs = _tiny_qwen3(6, "full", 1, "explicit", sp_ici, prefetch=True, defer_rs=True, batch_size=len(devs_sp))
      with self.assertRaisesRegex(ValueError, "tensor_sequence"):
        _build_qwen3(cfg_sp_drs, mesh_sp)
      gd2, pl2, td2, sp2, _, ax2 = _stack_blocks(2, mesh_sp, explicit=True)
      x2 = _rand_x(mesh_sp, 0, P("fsdp", None, None))
      with self.assertRaisesRegex(ValueError, "tensor_sequence"):
        fsdp_prefetch.run_prefetch_pipeline(
            gd2, tuple(pl2), td2, x2, 2, mesh=mesh_sp, layer_specs=sp2, leaf_scan_axes=ax2, defer_grad_reduce_scatter=True
        )

  def _assert_qwen3_step_parity(self, mr, mp, tok, pos, *, tol=1e-5, ltol=1e-6, tag=""):
    step = jax.jit(lambda m, t, p: _qwen3_step(m, t, p, explicit=True))
    lr, gr = step(mr, tok, pos)
    lp, gp = step(mp, tok, pos)
    np.testing.assert_allclose(lp, lr, rtol=ltol, atol=ltol, err_msg=tag)
    gf_r = m3_test_utils.flat_params(nnx.merge(nnx.graphdef(mr), gr))
    gf_p = m3_test_utils.flat_params(nnx.merge(nnx.graphdef(mp), gp))
    for k, rv in gf_r.items():
      np.testing.assert_allclose(gf_p[k], rv, rtol=tol, atol=tol, err_msg=f"{tag} {k}")
    return step, lr

  def test_offload_residuals_and_decoder_layer_input_host_stack_streaming(self):
    devs = jax.devices()
    mesh = create_mesh(devices=devs, ici={"fsdp": len(devs)}, explicit=True)
    with jax.set_mesh(mesh):
      tok, pos = _qwen3_batch(mesh)
      q_kw = {"prefetch": True, "batch_size": len(devs), "defer_rs": True}
      cases = (("minimal_offloaded", "device", 6), ("minimal_offloaded", "offload", 6))
      for pol, dli, n_layers in cases + (("full", "offload", 4), ("full", "offload", 6)):
        cfg = _tiny_qwen3(n_layers, pol, 1, "explicit", {"fsdp": len(devs)}, decoder_layer_input=dli, **q_kw)
        mr, mp = _build_qwen3(cfg, mesh, enable_prefetch=False), _build_qwen3(cfg, mesh, enable_prefetch=None)
        self.assertEqual(mp.decoder.layers.fsdp_prefetch.offload_layer_inputs, dli == "offload")
        if dli == "offload":
          self.assertEqual(str(cfg.decoder_layer_input), "RematLocation.OFFLOAD")
        step, lr = self._assert_qwen3_step_parity(mr, mp, tok, pos, tag=f"pol={pol} dli={dli} L={n_layers}")
        jx = str(jax.make_jaxpr(lambda m, t, p: _qwen3_step(m, t, p, explicit=True))(mp, tok, pos).jaxpr)
        if n_layers == 6:
          self.assertIn("pinned_host", jx)
          if pol == "full" and dli == "offload":
            self.assertEqual(len(re.findall(r"= device_put\b", jx)), 4)
          mp.decoder.layers.mlp.wi_0.kernel[...] = mp.decoder.layers.mlp.wi_0.kernel[...] + 0.5
          self.assertGreater(abs(float(step(mp, tok, pos)[0]) - float(lr)), 1e-4)
        else:
          self.assertNotIn("pinned_host", jx)
          self.assertEqual(len(re.findall(r"= device_put\b", jx)), 0)

      off_n = ["mlpwi_1", "key_proj", "decoder_layer_input"]
      mix_pol = remat.Remat(remat.remat_policy("custom", ["mlpwi_0", "query_proj"], off_n))
      for n_layers, dli in ((4, "device"), (6, "offload")):
        cfg_m = _tiny_qwen3(n_layers, "full", 1, "explicit", {"fsdp": len(devs)}, decoder_layer_input=dli, **q_kw)
        mr_m, mp_m = _build_qwen3(cfg_m, mesh, enable_prefetch=False), _build_qwen3(cfg_m, mesh, enable_prefetch=None)
        mr_m.decoder.layers.remat = mp_m.decoder.layers.remat = mix_pol
        self._assert_qwen3_step_parity(mr_m, mp_m, tok, pos, tag=f"mixed n={n_layers} dli={dli}")
        if dli == "device":
          mp_m.decoder.layers.remat = remat.Remat(remat.remat_policy("custom", None, ["decoder_layer_input"]))
          jx_dli = str(jax.make_jaxpr(lambda m, t, p: _qwen3_step(m, t, p, explicit=True))(mp_m, tok, pos).jaxpr)
          self.assertFalse(any(tok_s in jx_dli for tok_s in ("<host>", "pinned_host", "= device_put")))

  def _scan_pair(self, mk_layer, policy, mesh, *, dli_offload: bool = False, sc_id: int | None = None):
    sr, sp = (scan.scan_layers(nnx.Sequential(*[mk_layer(i) for i in range(6)]), param_scan_axis=1) for _ in (0, 1))
    sr.remat = sp.remat = remat.Remat(policy)
    kw = {"defer_grad_reduce_scatter": True, "offload_layer_inputs": dli_offload, "sparse_core_id": sc_id, "mesh": mesh}
    return sr, fsdp_prefetch.apply_fsdp_prefetch(sp, **kw)

  def test_offload_kwarg_and_stateful_layers(self):
    devs = jax.devices()
    mesh = create_mesh(devices=devs, ici={"fsdp": len(devs)}, explicit=True)
    with jax.set_mesh(mesh):
      sh_f = NamedSharding(mesh, P("fsdp", None, None))
      x_k = jax.device_put(jax.random.normal(jax.random.key(5), (len(devs), 4, 8), jnp.float32), sh_f)
      c_k = jax.device_put(jax.random.normal(jax.random.key(6), (len(devs), 4, 8), jnp.float32), sh_f)
      kw_vg = nnx.jit(nnx.value_and_grad(lambda m, c: jnp.mean(m(x_k, cond=c) ** 2), argnums=(0, 1)))
      p_mo, p_min = remat.remat_policy("minimal_offloaded"), remat.remat_policy("minimal")
      kr_m, kp_m = self._scan_pair(lambda i: _DynamicKwargLayer(8, mesh, True, rngs=nnx.Rngs(30 + i)), p_mo, mesh)
      (kr, gkr), (kp, gkp) = kw_vg(kr_m, c_k), kw_vg(kp_m, c_k)
      np.testing.assert_allclose(kp, kr, rtol=1e-6, atol=1e-6)
      np.testing.assert_allclose(gkp[0].w[...], gkr[0].w[...], rtol=1e-5, atol=1e-5)
      np.testing.assert_allclose(gkp[1], gkr[1], rtol=1e-5, atol=1e-5)
      x_s = jax.device_put(jnp.ones((len(devs), 8), jnp.float32) * 0.3, NamedSharding(mesh, P("fsdp", None)))
      a_s = jax.device_put(jnp.array(0.0, jnp.float32), NamedSharding(mesh, P()))
      sr, pr = self._scan_pair(lambda i: _StatefulLayer(8, mesh, rngs=nnx.Rngs(40 + i)), p_min, mesh, dli_offload=True)

      def _st_loss(m):
        y, aux = m((x_s, a_s))
        return jnp.mean(y) + aux

      st_vg = nnx.jit(nnx.value_and_grad(_st_loss))
      (lr_s, gr_s), (lp_s, gp_s) = st_vg(sr), st_vg(pr)
      np.testing.assert_allclose(lp_s, lr_s, rtol=1e-6, atol=1e-6)
      np.testing.assert_allclose(gp_s.w[...], gr_s.w[...], rtol=1e-5, atol=1e-5)
      np.testing.assert_array_equal(pr.calls[...], sr.calls[...])
      np.testing.assert_allclose(pr.ema[...], sr.ema[...], rtol=1e-6, atol=1e-6)

  def test_bfloat16_qwen3_host_stack_offload_parity(self):
    devs = jax.devices()
    mesh = create_mesh(devices=devs, ici={"fsdp": len(devs)}, explicit=True)
    with jax.set_mesh(mesh):
      tok, pos = _qwen3_batch(mesh, seq_len=32)
      base = {"base_emb_dim": 128, "base_mlp_dim": 256, "head_dim": 128, "max_target_length": 32, "dtype": "bfloat16"}
      big = {"batch_size": len(devs), **base}
      pf_kw = {**big, "prefetch": True, "defer_rs": True, "decoder_layer_input": "offload"}
      mr = _build_qwen3(_tiny_qwen3(6, "full", 1, "explicit", {"fsdp": len(devs)}, **big), mesh, enable_prefetch=False)
      mp = _build_qwen3(_tiny_qwen3(6, "minimal_offloaded", 1, "explicit", {"fsdp": len(devs)}, **pf_kw), mesh)
      jx_str = str(jax.make_jaxpr(lambda m, t, p: _qwen3_step(m, t, p, explicit=True))(mp, tok, pos).jaxpr)
      self.assertIn("pinned_host", jx_str)
      self._assert_qwen3_step_parity(mr, mp, tok, pos, tol=2e-2, ltol=2e-2, tag="bf16")

  def test_full_remat_fast_path_short_circuits_keep_layer_inputs(self):
    self.assertIs(common.keep_layer_inputs_on_device(cp.nothing_saveable), cp.nothing_saveable)
    self.assertIs(remat.scan_safe_policy(common.keep_layer_inputs_on_device(cp.nothing_saveable)), cp.nothing_saveable)
    mesh = create_mesh(devices=jax.devices()[:4], ici={"fsdp": 4}, explicit=True)
    with jax.set_mesh(mesh):
      blk, x0 = _stack_blocks(4, mesh, explicit=True), _rand_x(mesh, 11, P("fsdp", None, None))
      l_ref, g_ref = _val_grad_fn(blk, mesh, 4, use_pf=False)(blk[1], x0)
      with mock.patch.object(jax, "vjp", wraps=jax.vjp) as vjp_m:
        l_pf, g_pf = _val_grad_fn(blk, mesh, 4, use_pf=True)(blk[1], x0)
        self.assertEqual(vjp_m.call_count, 1)
      np.testing.assert_allclose(l_pf, l_ref, rtol=1e-6, atol=1e-6)
      jax.tree.map(lambda a, b: np.testing.assert_allclose(a, b, rtol=1e-5, atol=1e-5), g_pf, g_ref)

  def test_offload_origins_cast_constvar_literal_and_single_trace(self):
    mesh = create_mesh(devices=jax.devices()[:4], ici={"fsdp": 4}, explicit=True)
    with jax.set_mesh(mesh):
      x0 = _rand_x(mesh, 12, P("fsdp", None, None))
      cs = jax.device_put(jnp.linspace(0.5, 1.5, 8, dtype=jnp.float32), NamedSharding(mesh, P()))
      cn, sh_w = ad_checkpoint.checkpoint_name, NamedSharding(mesh, P("fsdp", None))

      class _CastConstOffloadLayer(nnx.Module):
        """Toy layer covering cast/constvar/literal offload origins."""

        def __init__(self, rngs):
          self.w = nnx.Param(jax.device_put(jax.random.normal(rngs.params(), (8, 8), jnp.float32) * 0.2, sh_w))

        def __call__(self, x):
          # Passthrough input + shared-producer branch (`off_tag` & `save_tag`) + cast + constvar after offload.
          xp, x_off = cn(x, "off_tag"), cn(jnp.tanh(x), "off_tag")
          hb = jnp.sin(jnp.einsum("bsd,df->bsf", xp, self.w[...], out_sharding=P("fsdp", None, None)))
          h = cn(hb, "off_tag")
          s = cn(h.astype(jnp.bfloat16), "save_tag").astype(jnp.float32)
          return x + x_off * s * h * cn(hb, "save_tag") * cn(cs, "off_tag") * 0.1

      pol = remat.remat_policy("custom", ["save_tag"], ["off_tag"])
      for tag in ("off_tag", "save_tag"):
        ck_l = jax.checkpoint(lambda y, w, s, c, t=tag: (y * cn(jnp.asarray(1.25), t), s), policy=pol)
        origins = common.vjp_residual_layout(ck_l, x0, (), (), (), has_aux=True).saved_origins
        self.assertTrue(origins and all(k is not None for k in origins))
      sr, sp = self._scan_pair(lambda i: _CastConstOffloadLayer(nnx.Rngs(70 + i)), pol, mesh, dli_offload=True, sc_id=-1)
      vg = nnx.jit(nnx.value_and_grad(lambda m, z: jnp.mean(m(z) ** 2)))
      lr, gr = vg(sr, x0)
      with mock.patch.object(jax, "make_jaxpr", wraps=jax.make_jaxpr) as mj_m:
        lp, gp = vg(sp, x0)
        self.assertEqual(mj_m.call_count, 2)
      np.testing.assert_allclose(lp, lr, rtol=1e-5, atol=1e-5)
      np.testing.assert_allclose(gp.w[...], gr.w[...], rtol=1e-4, atol=1e-4)


if __name__ == "__main__":
  absltest.main()
