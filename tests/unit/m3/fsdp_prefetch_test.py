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
import jax.numpy as jnp
from jax.sharding import AbstractMesh, AxisType, NamedSharding, PartitionSpec as P
import numpy as np

from maxtext.layers import fsdp_prefetch_common as common
from maxtext.layers import fsdp_prefetch_overlap_transform
from maxtext.m3.core.sharding import create_mesh
from maxtext.m3.infra import fsdp_prefetch

_AG_RE = re.compile(r"\ball-gather(?:-start)?\(")
_RS_RE = re.compile(r"\breduce-scatter(?:-start)?\(")
_AR_RE = re.compile(r"\ball-reduce(?:-start)?\(")
_AR_RS_RE = re.compile(r"\ball-reduce(?:-start)?\(([^)]*)\).*reduce_scatter")
_MATMUL_RE = re.compile(r"(?:^|\s|=)(?:dot|convolution)\(")
_ALIAS_RE = re.compile(
    r"=\s*(?:[^=]+\s+)?(?:bitcast|copy(?:-start|-done)?|reshape|get-tuple-element|custom-call-(?:update|done))\(([^)]*)\)"
)


_FakeDev = collections.namedtuple("_FakeDev", ["device_kind", "platform", "num_cores"], defaults=("TPU7x", "tpu", 2))


class _MiniBlock(nnx.Module):
  """Minimal 2-MLP FSDP-sharded block."""

  def __init__(self, dim, mesh, *, explicit, rngs, w_specs=(P("fsdp", None), P(None, "fsdp")), batch_axes="fsdp"):
    def mk(sh, sp):
      return nnx.Param(jax.device_put(jax.random.normal(rngs.params(), sh, jnp.float32) * 0.2, NamedSharding(mesh, sp)))

    self.w1, self.w2 = mk((dim, dim * 2), w_specs[0]), mk((dim * 2, dim), w_specs[1])
    self._out_shd = P(batch_axes, None, None) if explicit else None

  def __call__(self, x):
    h = jax.nn.silu(jnp.einsum("bsd,df->bsf", x, self.w1[...], out_sharding=self._out_shd))
    return x + jnp.einsum("bsf,fd->bsd", h, self.w2[...], out_sharding=self._out_shd)


def _rand_x(mesh, seed: int, sp):
  return jax.device_put(jax.random.normal(jax.random.key(seed), (mesh.size, 4, 8), jnp.float32), NamedSharding(mesh, sp))


def _stack_blocks(n: int, mesh, *, explicit: bool, scan_axis: int = 1, batch_axes="fsdp", tp=None):
  specs = (P(batch_axes, tp), P(tp, batch_axes))
  layers = [
      _MiniBlock(8, mesh, explicit=explicit, w_specs=specs, batch_axes=batch_axes, rngs=nnx.Rngs(i)) for i in range(n)
  ]
  gdef = nnx.graphdef(layers[0])
  stacked = jax.tree.map(lambda *xs: jnp.stack(xs, axis=scan_axis), *[nnx.state(l) for l in layers])
  s3 = tuple(P(s[0], None, s[1]) if scan_axis == 1 else P(None, s[0], s[1]) for s in specs)
  pl, p_td = jax.tree_util.tree_flatten(stacked)
  return gdef, pl, p_td, specs, s3, tuple(scan_axis if getattr(p, "ndim", 0) > scan_axis else 0 for p in pl)


def _val_grad_fn(blk, mesh, n: int, *, use_pf: bool):
  """Builds compiled loss-and-grad callable for stacked blocks."""
  gd, _, td, sp, _, ax = blk
  fn = fsdp_prefetch.run_prefetch_pipeline

  def _loss(pl, x):
    if use_pf:
      return jnp.mean(fn(gd, tuple(pl), td, x, n, mesh=mesh, layer_specs=sp, leaf_scan_axes=ax) ** 2)
    return jnp.mean(
        jax.lax.scan(
            lambda c, w: (nnx.merge(gd, w)(c), None),
            x,
            jax.tree_util.tree_unflatten(td, [jnp.moveaxis(v, a, 0) for v, a in zip(pl, ax)]),
            length=n,
        )[0]
        ** 2
    )

  return jax.jit(jax.value_and_grad(_loss, argnums=(0, 1)))


def _grad_comm(lns):
  rs = [i for i, l in enumerate(lns) if _RS_RE.search(l)]
  if rs:
    return rs, len(rs)
  hits = [(i, m) for i, l in enumerate(lns) if (m := _AR_RS_RE.search(l))]
  return [i for i, _ in hits], sum(len(m.group(1).split(",")) for _, m in hits)


def _loop_body(comps, *, has_rs: bool, scope_re=None, require_ag: bool = True):
  return [
      lns
      for n, lns in comps.items()
      if not n.startswith(("%main", "%fused_", "%wrapped_", "%wide.windowed_"))
      and lns[-1].startswith("ROOT %tuple")
      and any("while/body" in l for l in lns)
      and (scope_re is None or any(scope_re.search(l) for l in lns))
      and (not require_ag or any(_AG_RE.search(l) for l in lns))
      and ((bool(_grad_comm(lns)[0]) or (not require_ag and any(_AR_RE.search(l) for l in lns))) == has_rs)
  ][0]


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
      cur = m.group(1)
      comps[cur] = []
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

  @parameterized.named_parameters(
      ("explicit_2l_ax1", True, 2, 1, {"fsdp": 4}, "fsdp", None),
      ("explicit_6l_ax1", True, 6, 1, {"fsdp": 4}, "fsdp", None),
      ("auto_6l_ax1", False, 6, 1, {"fsdp": 4}, "fsdp", None),
      ("explicit_6l_ax0", True, 6, 0, {"fsdp": 4}, "fsdp", None),
      ("fsdp2_tp2", True, 4, 1, {"fsdp": 2, "tensor": 2}, "fsdp", "tensor"),
      ("fsdp2_fsdp_t2", True, 4, 1, {"fsdp": 2, "fsdp_transpose": 2}, ("fsdp", "fsdp_transpose"), None),
  )
  def test_pipeline_matches_lax_scan_loss_and_grads_with_negative_control(
      self, explicit, n, scan_axis, ici, batch_axes, tp
  ):
    mesh = create_mesh(devices=jax.devices()[:4], ici=ici, explicit=explicit)
    self.enter_context(jax.set_mesh(mesh))
    blk = _stack_blocks(n, mesh, explicit=explicit, scan_axis=scan_axis, batch_axes=batch_axes, tp=tp)
    x0 = _rand_x(mesh, 7, P(batch_axes, None, None))
    l_ref, g_ref = _val_grad_fn(blk, mesh, n, use_pf=False)(blk[1], x0)
    pf_fn = _val_grad_fn(blk, mesh, n, use_pf=True)
    l_pf, g_pf = pf_fn(blk[1], x0)
    np.testing.assert_allclose(l_pf, l_ref, rtol=1e-6, atol=1e-6)
    jax.tree.map(lambda a, b: np.testing.assert_allclose(a, b, rtol=1e-5, atol=1e-5), g_pf, g_ref)
    pert = [p + 0.5 if i == 0 else p for i, p in enumerate(blk[1])]
    self.assertGreater(abs(float(pf_fn(pert, x0)[0]) - float(l_ref)), 1e-3)

  def test_run_prefetch_pipeline_validates_length(self):
    mesh = create_mesh(devices=jax.devices()[:4], ici={"fsdp": 4}, explicit=True)
    with jax.set_mesh(mesh):
      gd, pl, td, sp, _, ax = _stack_blocks(4, mesh, explicit=True)
      x0, kw = _rand_x(mesh, 1, P("fsdp", None, None)), {"mesh": mesh, "layer_specs": sp, "leaf_scan_axes": ax}
      for bad_len, pat in ((1, "length >= 2"), (2, "length=2"), (6, "length=6")):
        with self.assertRaisesRegex(ValueError, pat):
          fsdp_prefetch.run_prefetch_pipeline(gd, tuple(pl), td, x0, bad_len, **kw)

  def test_rs_one_single_fallback_path_and_abstract_mesh_aot(self):
    mesh = create_mesh(devices=jax.devices()[:4], ici={"fsdp": 4}, explicit=True)
    with jax.set_mesh(mesh):
      blk = _stack_blocks(4, mesh, explicit=True)
      gdef, pl0, p_td, specs, specs_3d, axes = blk
      cp_n = jax.checkpoint_policies.nothing_saveable
      ctx = fsdp_prefetch._PrefetchCtx(mesh, True, (), axes, specs, p_td, cp_n, lambda k, b: b())  # pylint: disable=protected-access
      with mock.patch.object(common, "explicit_fsdp_reduce_scatter", return_value=None) as rs_m:
        rs_fn = fsdp_prefetch._prefetch_setup(gdef, tuple(pl0), ctx)[2]  # pylint: disable=protected-access
        ur_shd = NamedSharding(mesh, P(None, None, unreduced=frozenset({"fsdp"})))
        jax.jit(rs_fn).trace([jax.ShapeDtypeStruct(s, jnp.float32, sharding=ur_shd) for s in ((8, 16), (16, 8))])
        self.assertEqual(rs_m.call_count, 2)
      w_u = jax.device_put(jnp.ones((4, 4)), NamedSharding(mesh, P(None, "fsdp")))
      ur_arr = jax.jit(lambda a: jnp.einsum("ij,kj->ik", a, a, out_sharding=P(None, None, unreduced={"fsdp"})))(w_u)
      self.assertEqual(fsdp_prefetch._sharding_axes_of_pytree(ur_arr), frozenset())  # pylint: disable=protected-access
    amesh = AbstractMesh((4,), ("fsdp",), axis_types=(AxisType.Explicit,), abstract_device=_FakeDev())
    with (
        jax.sharding.use_abstract_mesh(amesh),
        mock.patch.object(fsdp_prefetch_overlap_transform, "register_transform") as reg_m,
    ):
      x_a = jax.ShapeDtypeStruct((4, 4, 8), jnp.float32, sharding=NamedSharding(amesh, P("fsdp", None, None)))
      p_a = [jax.ShapeDtypeStruct(p.shape, jnp.float32, sharding=NamedSharding(amesh, s)) for p, s in zip(pl0, specs_3d)]
      hlo_a = _val_grad_fn(blk, amesh, 4, use_pf=True).trace(p_a, x_a).lower(lowering_platforms=("tpu",)).as_text()
      self.assertIn("stablehlo.all_gather", hlo_a)
      self.assertIn("stablehlo.reduce_scatter", hlo_a)
      reg_m.assert_called_once_with(platforms="tpu")

  def test_compiled_hlo_prefetches_next_layer_before_compute_ends(self):
    mesh = create_mesh(devices=jax.devices()[:4], ici={"fsdp": 4}, explicit=True)
    self.enter_context(jax.set_mesh(mesh))
    blk, x0 = _stack_blocks(6, mesh, explicit=True), _rand_x(mesh, 9, P("fsdp", None, None))
    hlo_off = _val_grad_fn(blk, mesh, 6, use_pf=False).lower(blk[1], x0).compile().as_text()
    hlo_on = _val_grad_fn(blk, mesh, 6, use_pf=True).lower(blk[1], x0).compile().as_text()
    scope_re = re.compile(r'op_name="[^"]*fsdp_prefetch')
    self.assertIsNone(scope_re.search(hlo_off))
    self.assertIsNotNone(scope_re.search(hlo_on))
    comps = _hlo_comps(hlo_on)
    fwd = _loop_body(comps, has_rs=False, scope_re=scope_re)
    dot_c = {n for n, lns in comps.items() if any(_MATMUL_RE.search(l) for l in lns)}
    ag_idx = [i for i, l in enumerate(fwd) if _AG_RE.search(l)]
    dot_idx = [i for i, l in enumerate(fwd) if _MATMUL_RE.search(l) or any(f"calls={c}" in l for c in dot_c)]
    self.assertLess(min(ag_idx), max(dot_idx))
    self.assertGreaterEqual(len(ag_idx), 4)
    self.assertTrue(_root_uses_ag(fwd, ag_idx))
    bwd = _loop_body(comps, has_rs=True, scope_re=scope_re)
    bwd_ag = [i for i, l in enumerate(bwd) if _AG_RE.search(l)]
    bwd_rs, bwd_rs_cnt = _grad_comm(bwd)
    self.assertGreaterEqual(len(bwd_ag), 4)
    self.assertGreaterEqual(bwd_rs_cnt, 4)
    self.assertLess(max(bwd_ag), max(bwd_rs))
    self.assertTrue(_root_uses_ag(bwd, bwd_ag))
    off_fwd = _loop_body(_hlo_comps(hlo_off), has_rs=False, require_ag=False)
    off_ag = [i for i, l in enumerate(off_fwd) if _AG_RE.search(l)]
    self.assertLess(len(off_ag), len(ag_idx))
    self.assertFalse(_root_uses_ag(off_fwd, off_ag))


if __name__ == "__main__":
  absltest.main()
