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
from maxtext.m3.core.sharding import create_mesh
from maxtext.m3.infra import fsdp_prefetch

_AG_RE = re.compile(r"\ball-gather(?:-start)?\(")
_ASYNC_CALL_RE = re.compile(r"\basync-start\(.*\bcalls=\{?(%[\w.\-]+)")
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


def _grad_comm(lns):
  rs = [i for i, l in enumerate(lns) if _RS_RE.search(l)]
  if rs:
    return rs, len(rs)
  hits = [(i, m) for i, l in enumerate(lns) if (m := _AR_RS_RE.search(l))]
  return [i for i, _ in hits], sum(len(m.group(1).split(",")) for _, m in hits)


def _ag_indices(lns, comps):
  ag_c = {n for n, cs in comps.items() if any(_AG_RE.search(s) for s in cs)}
  return [i for i, l in enumerate(lns) if _AG_RE.search(l) or ((m := _ASYNC_CALL_RE.search(l)) and m.group(1) in ag_c)]


def _loop_body(comps, *, has_rs: bool, scope_re=None, require_ag: bool = True):
  skip = ("%main", "%fused_", "%wrapped_", "%wide.windowed_")
  for n, l in comps.items():
    if not n.startswith(skip) and l[-1].startswith("ROOT %tuple") and any("while/body" in s for s in l):
      if (scope_re is None or any(scope_re.search(s) for s in l)) and (not require_ag or _ag_indices(l, comps)):
        if (bool(_grad_comm(l)[0]) or (not require_ag and any(_AR_RE.search(s) for s in l))) == has_rs:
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
      ctx = fsdp_prefetch._PrefetchCtx(mesh, True, (), axes, specs, p_td, cp.nothing_saveable, lambda k, b: b())  # pylint: disable=protected-access
      with mock.patch.object(common, "explicit_fsdp_reduce_scatter", return_value=None) as rs_m:
        rs_fn = fsdp_prefetch._prefetch_setup(gdef, tuple(pl0), ctx)[2]  # pylint: disable=protected-access
        ur_shd = NamedSharding(mesh, P(None, None, unreduced=frozenset({"fsdp"})))
        jax.jit(rs_fn).trace([sds(s, jnp.float32, sharding=ur_shd) for s in ((8, 16), (16, 8))])
        self.assertEqual(rs_m.call_count, 2)
      w_u = jax.device_put(jnp.ones((4, 4)), NamedSharding(mesh, P(None, "fsdp")))
      ur_arr = jax.jit(lambda a: jnp.einsum("ij,kj->ik", a, a, out_sharding=P(None, None, unreduced={"fsdp"})))(w_u)
      self.assertEqual(fsdp_prefetch._sharding_axes_of_pytree(ur_arr), frozenset())  # pylint: disable=protected-access
    for expl in (True, False):
      m2 = create_mesh(devices=jax.devices()[:4], ici={"fsdp": 2, "tensor": 2}, explicit=expl)
      with jax.set_mesh(m2):
        c2 = fsdp_prefetch._PrefetchCtx(m2, expl, (), (0, 0), _FALLBACK, p_td, cp.nothing_saveable, lambda k, b: b())  # pylint: disable=protected-access
        ins = [sds(sh, jnp.float32, sharding=NamedSharding(m2, sp)) for sh, sp in zip(((8, 16), (16, 8)), _FALLBACK)]
        t = jax.jit(fsdp_prefetch._prefetch_setup(gdef, tuple(ins), c2)[1]).trace(ins)  # pylint: disable=protected-access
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


if __name__ == "__main__":
  absltest.main()
