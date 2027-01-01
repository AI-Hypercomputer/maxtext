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

"""CPU tests for automatic jaxpr-boundary batch-split partitioning.

The tests pin three layers of the contract:
  * the `jax.extend.core` surface `batch_split_auto` uses to slice a traced layer and run the slices again
    (`flatten_program` + `Region`), including gradients and `jax.named_scope` names;
  * the boundary and partition rules, on toy layers: a functional MoE boundary, reason-coded fallbacks, remat
    re-wrapping, post-MoE hoisting, the chain partition, call-argument classification and the load-balance
    combine rule;
  * that a new MoE decoder layer, defined only in this file and carrying no batch-split code, engages the
    batch-split engines under a real MaxText config and matches the regular layer scan.
"""

from __future__ import annotations

import functools
import types
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
from flax import nnx
from flax.linen import partitioning as nn_partitioning
import jax
from jax.experimental import xla_metadata
import jax.extend.core as jex
import jax.numpy as jnp
import numpy as np
import pytest

from maxtext.common.common_types import DECODING_ACTIVE_SEQUENCE_INDICATOR, DecoderBlockType, MODEL_MODE_TRAIN, ShardMode
from maxtext.configs import pyconfig
from maxtext.configs import types as config_types
from maxtext.layers import batch_split
from maxtext.layers import batch_split_auto as bsa
from maxtext.layers import batch_split_inhomogeneous
from maxtext.layers import initializers
from maxtext.layers import linears
from maxtext.layers import moe
from maxtext.layers import nnx_scan
from maxtext.layers import normalizations
from maxtext.utils import max_logging
from maxtext.utils import maxtext_utils
from maxtext.utils import sharding
from tests.utils.test_helpers import get_test_config_path

# Toy shapes: batch, sequence, embedding.
B, S, E = 4, 8, 16

_REMAT_PRIMS = ("remat2", "checkpoint", "remat")
_NO_METRIC_CONSUMERS = types.SimpleNamespace(
    moe_dropless_fallback=None, log_required_ragged_buffer_factor=False, moe_log_max_load_ratio=False
)


def _iter_eqns(jaxpr):
  """Yields every equation of `jaxpr`, recursing into the sub-jaxprs held in equation params."""
  for eqn in jaxpr.eqns:
    yield eqn
    for value in eqn.params.values():
      for sub in value if isinstance(value, (tuple, list)) else (value,):
        if isinstance(sub, jex.ClosedJaxpr):
          yield from _iter_eqns(sub.jaxpr)
        elif isinstance(sub, jex.Jaxpr):
          yield from _iter_eqns(sub)


def _is_marker(eqn) -> bool:
  return eqn.primitive.name in ("jit", "pjit") and str(eqn.params.get("name", "")).startswith(bsa.MARKER_PREFIX)


def _max_abs_diff(a, b) -> float:
  return max(float(jnp.max(jnp.abs(x - y))) for x, y in zip(jax.tree_util.tree_leaves(a), jax.tree_util.tree_leaves(b)))


# ---------------------------------------------------------------------------
# 1. Jaxpr slicing: flatten_program + Region
# ---------------------------------------------------------------------------


def _scoped_fn(x, w1, w2):
  with jax.named_scope("bs_auto_toy_pre"):
    h = jnp.tanh(x @ w1)
  with jax.named_scope("bs_auto_toy_post"):
    y = jnp.sin(h @ w2) * 2.0 + x
  return y, jnp.sum(h * h)


def _scoped_args(seed: int = 0):
  k = jax.random.split(jax.random.PRNGKey(seed), 3)
  return (
      jax.random.normal(k[0], (B, S, E)),
      jax.random.normal(k[1], (E, E)) * 0.3,
      jax.random.normal(k[2], (E, E)) * 0.3,
  )


def _boundary_body(a):
  return jnp.tanh(a) * 1.5


# A `jax.jit` of a function with this name is what `RoutedMoE.__call__` emits while a unit is traced.
_boundary_body.__name__ = f"{bsa.MARKER_PREFIX}0"


def _nested_boundary_fn(kind: str):
  """Returns a function whose boundary sits inside a `kind` equation that `flatten_program` must not inline."""
  boundary = jax.jit(_boundary_body)

  @jax.custom_vjp
  def _custom_vjp(z):
    return boundary(z)

  _custom_vjp.defvjp(lambda z: (boundary(z), None), lambda _, g: (g,))

  @jax.custom_jvp
  def _custom_jvp(z):
    return boundary(z)

  _custom_jvp.defjvp(lambda p, t: (boundary(p[0]), t[0]))

  fns = {
      "scan": lambda x: jax.lax.scan(lambda c, xs: (c, boundary(xs)), 0.0, x)[1],
      "cond": lambda x: jax.lax.cond(jnp.sum(x) > 0, boundary, lambda z: z, x),
      "while": lambda x: jax.lax.while_loop(lambda c: c[1] < 2, lambda c: (boundary(c[0]), c[1] + 1), (x, 0))[0],
      "custom_vjp": _custom_vjp,
      "custom_jvp": _custom_jvp,
  }
  return fns[kind]


class JaxprSlicingTest(parameterized.TestCase):
  """`flatten_program` + `Region` must rebuild a traced function from its slices: values, gradients, scopes."""

  def _split_at_tanh(self):
    """Splits `_scoped_fn` into `pre` (up to the tanh) and `post` (the rest), as A and P are split at a boundary."""
    args = _scoped_args()
    closed = jax.make_jaxpr(_scoped_fn)(*args)
    prog = bsa.flatten_program(closed)
    names = [e.primitive.name for e in prog.eqns]
    t = names.index("tanh")
    h = prog.eqns[t].outvars[0]
    x, _, w2 = prog.invars
    pre = bsa.Region(prog, range(t + 1), prog.invars, [h], "pre")
    post = bsa.Region(prog, range(t + 1, len(prog.eqns)), [h, x, w2], prog.outvars, "post")
    return args, prog, pre, post, (t, h)

  def test_make_jaxpr_produces_the_jax_extend_core_types_the_module_uses(self):
    args = _scoped_args()
    closed = jax.make_jaxpr(_scoped_fn)(*args)
    self.assertIsInstance(closed, jex.ClosedJaxpr)
    self.assertIsInstance(closed.jaxpr, jex.Jaxpr)
    self.assertTrue(all(isinstance(v, jex.Var) for v in closed.jaxpr.invars))
    self.assertTrue(all(isinstance(v, jex.Var) for e in closed.jaxpr.eqns for v in e.outvars))
    literals = [a for e in closed.jaxpr.eqns for a in e.invars if isinstance(a, jex.Literal)]
    self.assertLen(literals, 1)  # the `* 2.0`
    self.assertEqual(float(literals[0].val), 2.0)
    outs = jax.core.eval_jaxpr(closed.jaxpr, closed.consts, *args)
    self.assertEqual(_max_abs_diff(outs, _scoped_fn(*args)), 0.0)

  def test_flatten_program_without_a_boundary_keeps_every_equation(self):
    args = _scoped_args()
    closed = jax.make_jaxpr(_scoped_fn)(*args)
    prog = bsa.flatten_program(closed)
    self.assertEqual([e.primitive.name for e in prog.eqns], [e.primitive.name for e in closed.jaxpr.eqns])
    self.assertEqual(prog.tags, [None] * len(prog.eqns))
    whole = bsa.Region(prog, range(len(prog.eqns)), prog.invars, prog.outvars, "whole")
    self.assertEqual(whole.n_eqns, len(prog.eqns))
    self.assertEqual(_max_abs_diff(whole(*args), _scoped_fn(*args)), 0.0)

  def test_split_regions_reproduce_outputs_and_gradients(self):
    args, prog, pre, post, _ = self._split_at_tanh()
    self.assertEqual(pre.n_eqns + post.n_eqns, len(prog.eqns))

    def composed(x, w1, w2):
      return tuple(post(pre(x, w1, w2)[0], x, w2))

    self.assertLess(_max_abs_diff(composed(*args), _scoped_fn(*args)), 1e-6)

    def scalar_loss(fn):
      def _loss(x, w1, w2):
        y, sq = fn(x, w1, w2)
        return jnp.sum(y**2) + sq

      return _loss

    want = jax.grad(scalar_loss(_scoped_fn), argnums=(0, 1, 2))(*args)
    got = jax.jit(jax.grad(scalar_loss(composed), argnums=(0, 1, 2)))(*args)
    for g, w in zip(got, want):
      np.testing.assert_allclose(g, w, rtol=1e-5, atol=1e-5)

  def test_region_with_a_missing_input_is_rejected(self):
    _, prog, _, _, (t, h) = self._split_at_tanh()
    with self.assertRaises(bsa.AutoFallback) as cm:
      bsa.Region(prog, range(t + 1, len(prog.eqns)), [h], prog.outvars, "post")
    self.assertEqual(cm.exception.code, "region_not_closed")

  def test_named_scopes_survive_in_lowered_regions(self):
    args, _, pre, post, _ = self._split_at_tanh()
    h = jnp.tanh(args[0] @ args[1])
    pre_hlo = jax.jit(pre).lower(*args).as_text(dialect="hlo", debug_info=True)
    post_hlo = jax.jit(post).lower(h, args[0], args[2]).as_text(dialect="hlo", debug_info=True)
    self.assertIn("bs_auto_toy_pre", pre_hlo)
    self.assertNotIn("bs_auto_toy_post", pre_hlo)
    self.assertIn("bs_auto_toy_post", post_hlo)
    self.assertNotIn("bs_auto_toy_pre", post_hlo)

  @parameterized.named_parameters(("jit", "jit"), ("remat", "remat"))
  def test_flatten_program_inlines_the_wrapper_around_a_boundary(self, wrapper):
    x = jax.random.normal(jax.random.PRNGKey(1), (B, S))
    w = jax.random.normal(jax.random.PRNGKey(2), (S, S)) * 0.3

    def inner(z, w_):
      return jax.jit(_boundary_body)(z @ w_) + z

    if wrapper == "jit":
      wrapped = jax.jit(inner)
    else:
      wrapped = jax.checkpoint(inner, policy=jax.checkpoint_policies.dots_saveable)

    def fn(x_, w_):
      return wrapped(x_, w_) * 2.0

    prog = bsa.flatten_program(jax.make_jaxpr(fn)(x, w))
    self.assertEqual([e.primitive.name for e in prog.eqns if not _is_marker(e)], ["dot_general", "add", "mul"])
    self.assertLen([e for e in prog.eqns if _is_marker(e)], 1)
    if wrapper == "jit":
      self.assertEqual(prog.tags, [None] * 4)
    else:
      self.assertIsNone(prog.tags[-1])
      inner_tags = prog.tags[:-1]
      self.assertLen({t.uid for t in inner_tags}, 1)
      for tag in inner_tags:
        self.assertIs(tag.policy, jax.checkpoint_policies.dots_saveable)
    whole = bsa.Region(prog, range(len(prog.eqns)), prog.invars, prog.outvars, "whole")
    self.assertEqual(_max_abs_diff(whole(x, w), [fn(x, w)]), 0.0)

  @parameterized.named_parameters(
      ("jit_in_remat", "remat"),
      ("jit_in_jit", "jit"),
  )
  def test_flatten_program_inlines_nested_wrappers(self, outer_kind):
    """Nested inlineable wrappers around a boundary (e.g. jit inside remat) must close over renamed outvars."""
    x = jax.random.normal(jax.random.PRNGKey(3), (B, S))

    @jax.jit
    def inner_jit(z):
      return jax.jit(_boundary_body)(z * 2.0) + 1.0

    if outer_kind == "remat":
      outer = jax.checkpoint(lambda z: inner_jit(z) + z, policy=jax.checkpoint_policies.dots_saveable)
    else:
      outer = jax.jit(lambda z: inner_jit(z) + z)

    def fn(z):
      return outer(z) * 3.0

    prog = bsa.flatten_program(jax.make_jaxpr(fn)(x))
    whole = bsa.Region(prog, range(len(prog.eqns)), prog.invars, prog.outvars, "whole")
    self.assertLess(_max_abs_diff(whole(x), [fn(x)]), 1e-5)

  @parameterized.named_parameters(
      ("scan", "scan"),
      ("cond", "cond"),
      ("while", "while"),
      ("custom_vjp", "custom_vjp"),
      ("custom_jvp", "custom_jvp"),
  )
  def test_boundary_inside_a_control_flow_or_custom_rule_falls_back(self, kind):
    closed = jax.make_jaxpr(_nested_boundary_fn(kind))(jnp.ones((B, S)))
    with self.assertRaises(bsa.AutoFallback) as cm:
      bsa.flatten_program(closed)
    self.assertEqual(cm.exception.code, "nested_boundary")


# ---------------------------------------------------------------------------
# 2. Boundary and partition rules on toy layers
# ---------------------------------------------------------------------------


class _ToyMoE(nnx.Module):
  """Stands in for `moe.RoutedMoE`: the same boundary hook and the same `(output, lb_loss, bias_updates)` return."""

  def __init__(self, rngs: nnx.Rngs, sow_name: str | None = None, use_rng: bool = False):
    self.w = nnx.Param(jax.random.normal(rngs.params(), (E, E)) * 0.3)
    self.rngs = rngs
    self.sow_name = sow_name
    self.use_rng = use_rng

  def batch_split_route(self, *args, **kwargs):  # `has_routed_moe` looks for the batch-split primitives
    del args, kwargs
    raise NotImplementedError

  def batch_split_experts(self, *args, **kwargs):
    del args, kwargs
    raise NotImplementedError

  def regular(self, inputs):
    y = jnp.tanh(inputs @ self.w[...])
    if self.use_rng:
      y = y + 0.0 * jax.random.normal(self.rngs.params(), y.shape)
    if self.sow_name:
      self.sow(nnx.Intermediate, self.sow_name, jnp.any(y > 10.0))
    return y, jnp.mean(y**2), None

  def __call__(  # pylint: disable=arguments-differ
      self,
      inputs,
      *,
      input_ids=None,
      gate_inputs=None,
      out_sharding=None,
      forced_routed_experts=None,
      token_mask=None,
      moe_qwag_weight_amax=None,
      model_mode=None,
      **extra_static,
  ):
    trace = bsa.active_trace()
    if trace is not None:
      return trace.boundary(
          self,
          {
              "inputs": inputs,
              "input_ids": input_ids,
              "gate_inputs": gate_inputs,
              "out_sharding": out_sharding,
              "forced_routed_experts": forced_routed_experts,
              "token_mask": token_mask,
              "moe_qwag_weight_amax": moe_qwag_weight_amax,
              "model_mode": model_mode,
              **extra_static,
          },
      )
    return self.regular(inputs)


def _rms(x, scale):
  return x * jax.lax.rsqrt(jnp.mean(x * x, axis=-1, keepdims=True) + 1e-6) * scale


class _ToyLayer(nnx.Module):
  """Attention-like mixing, an RMS norm, the toy MoE and a shared branch; `mode` selects the variant under test."""

  def __init__(self, rngs: nnx.Rngs, mode: str = "additive", sow_name: str | None = None, use_rng: bool = False):
    k = jax.random.split(rngs.params(), 4)
    self.wa = nnx.Param(jax.random.normal(k[0], (E, E)) * 0.2)
    self.ws = nnx.Param(jax.random.normal(k[1], (E, E)) * 0.2)
    self.post_scale = nnx.Param(1.0 + 0.1 * jax.random.normal(k[2], (E,)))
    self.layer_scalar = nnx.Param(jnp.array([0.7]))
    self.rngs = rngs
    self.moe = _ToyMoE(rngs, sow_name=sow_name, use_rng=use_rng)
    self.mode = mode

  def body(self, x):
    """The layer math; `__call__` optionally wraps it in `jax.checkpoint`."""
    h = x + jnp.tanh(x @ self.wa[...])
    n = _rms(h, 1.0)
    if self.mode == "scan":

      def step(c, xs):
        r, _, _ = self.moe(xs[None])
        return c, r[0]

      _, r = jax.lax.scan(step, 0.0, n)
      lb = jnp.zeros(())
    else:
      r, lb, _ = self.moe(n)
    sh = 0.1 * (n @ self.ws[...])
    if self.mode == "nonadditive":  # post-norm with weights, then a layer scalar
      out = (_rms(r + sh, self.post_scale[...]) + h) * self.layer_scalar[...]
    else:
      out = (r + sh) + h
    if self.mode == "rng_outside":  # an RNG draw outside the MoE (e.g. dropout)
      out = out + 0.0 * jax.random.normal(self.rngs.params(), out.shape)
    return out, lb

  def __call__(self, x):  # pylint: disable=arguments-differ
    if self.mode == "remat":
      out, lb = jax.checkpoint(self.body, policy=jax.checkpoint_policies.dots_saveable)(x)
    else:
      out, lb = self.body(x)
    self.sow(nnx.Intermediate, "moe_lb_loss", lb)
    return out, None


class _TwoMoELayer(nnx.Module):
  """Two MoE calls in one unit with a skip value computed before the first and consumed after the second."""

  def __init__(self, rngs: nnx.Rngs):
    self.wa = nnx.Param(jax.random.normal(rngs.params(), (E, E)) * 0.2)
    self.m1 = _ToyMoE(rngs)
    self.m2 = _ToyMoE(rngs)

  def __call__(self, x):  # pylint: disable=arguments-differ
    skip = jnp.sin(x @ self.wa[...])
    r1, _, _ = self.m1(_rms(x, 1.0))
    h = x + r1
    r2, _, _ = self.m2(_rms(h, 1.0))
    return h + r2 + skip, None


def _trace(layer, x):
  g, w, s = nnx.split(layer, nnx.Param, ...)
  closed, info, counts = bsa.trace_unit(
      lambda w_, s_: nnx.merge(g, w_, s_), lambda lyr, x_, da, dk: lyr(x_), x, w, s, (), ()
  )
  return closed, info, counts, (g, w, s)


def _plan_for(layer, x, config=_NO_METRIC_CONSUMERS):
  closed, info, counts, gws = _trace(layer, x)
  return bsa.build_plan(closed, info, counts, jnp.float32, config), gws


def _recompose(plan, gws, x):
  """A -> the regular MoE body on the boundary inputs -> S -> P; must equal the layer's own output."""
  g, w, s = gws
  outs = plan.region_a(*jax.tree_util.tree_leaves((x, w, s, (), ())))
  arrays = jax.tree_util.tree_unflatten(plan.record.arrays_treedef, outs[: plan.n_marker_arrays])
  h_skip = outs[plan.n_marker_arrays :]
  routed, _, _ = nnx.merge(g, w, s, copy=True).moe.regular(arrays["inputs"])
  mlp_sum = routed
  if plan.s_mode == "engine":
    w_leaves, s_leaves = jax.tree_util.tree_leaves(w), jax.tree_util.tree_leaves(s)
    mlp_sum = routed + plan.region_s(arrays["inputs"], *w_leaves, *s_leaves)[0]
  return plan.region_p(mlp_sum, *h_skip)[0]


def _layer_out(gws, x):
  g, w, s = gws
  return nnx.merge(g, w, s, copy=True)(x)[0]


class AutoBoundaryToyTest(parameterized.TestCase):
  """Boundary, partition and fallback rules of `batch_split_auto` on toy layers."""

  def test_functional_boundary_with_sow(self):
    """A known sow inside the MoE stays functional; A -> MoE -> S -> P equals the layer."""
    layer = _ToyLayer(nnx.Rngs(params=0), sow_name="moe_has_overflow")
    x = jax.random.normal(jax.random.PRNGKey(1), (B, S, E))
    plan, gws = _plan_for(layer, x)

    rec = plan.record
    self.assertEqual(rec.path, ("moe",))
    self.assertEqual(rec.array_names, ("inputs",))
    self.assertLen([c for c in rec.changed_paths if "['moe_has_overflow']" in c], 1)
    self.assertEmpty(plan.rng_paths)
    self.assertLen(plan.aux_paths, 1)
    self.assertIn("['moe_lb_loss']", plan.aux_paths[0])
    self.assertLen(plan.summary["dropped_metrics"], 1)
    self.assertIn("['moe']['moe_has_overflow']", plan.summary["dropped_metrics"][0])
    # The shared branch reads only the MoE input and joins the routed output with one add: the engine's shared slot.
    self.assertEqual(plan.s_mode, "engine")
    self.assertTrue(plan.additive)
    self.assertEqual(plan.additive_index, 0)

    y = jax.jit(lambda x_: _recompose(plan, gws, x_))(x)
    self.assertLess(float(jnp.max(jnp.abs(y - _layer_out(gws, x)))), 1e-6)
    # Tracing left no boundary context behind and wrote no tracers into the caller's module.
    self.assertIsNone(bsa.active_trace())
    self.assertFalse(any(isinstance(l, jax.core.Tracer) for l in jax.tree_util.tree_leaves(nnx.state(layer))))

  @parameterized.named_parameters(
      ("unknown_sow", "my_custom_stat", None, False, False, "unknown_intermediate"),
      ("consumed_layer_fallback", "moe_dropless_fallback", "layer", False, False, "unproduced_metric"),
      ("consumed_required_rbf", "moe_required_rbf", None, True, False, "unproduced_metric"),
      ("consumed_max_load_ratio", "moe_max_load_ratio", None, False, True, "unproduced_metric"),
  )
  def test_sow_inside_the_moe_falls_back_loudly(self, sow_name, dropless_fallback, log_rbf, log_load, code):
    """An unknown sow inside the MoE, or a known one the config consumes without BS support, falls back loudly."""
    layer = _ToyLayer(nnx.Rngs(params=0), sow_name=sow_name)
    cfg = types.SimpleNamespace(
        moe_dropless_fallback=dropless_fallback,
        log_required_ragged_buffer_factor=log_rbf,
        moe_log_max_load_ratio=log_load,
    )
    with self.assertRaises(bsa.AutoFallback) as cm:
      _plan_for(layer, jnp.ones((B, S, E)), cfg)
    self.assertEqual(cm.exception.code, code)
    self.assertIn(sow_name, str(cm.exception))

  def test_overflow_metric_engages_under_step_fallback(self):
    """`moe_has_overflow` is produced by both batch-split engines, so `moe_dropless_fallback='step'` engages."""
    layer = _ToyLayer(nnx.Rngs(params=0), sow_name="moe_has_overflow")
    cfg = types.SimpleNamespace(
        moe_dropless_fallback="step", log_required_ragged_buffer_factor=False, moe_log_max_load_ratio=False
    )
    plan, _ = _plan_for(layer, jnp.ones((B, S, E)), cfg)
    self.assertLen(plan.summary["dropped_metrics"], 1)
    self.assertIn("moe_has_overflow", plan.summary["dropped_metrics"][0])

  def test_composition_guard_accepts_passthrough_scan1_and_rejects_block_glue(self):
    """`check_composition` ignores passthroughs and length-1 scans, and catches inter-layer glue."""
    x = jax.random.normal(jax.random.PRNGKey(9), (B, S))
    w0 = jax.random.normal(jax.random.PRNGKey(10), (S, S)) * 0.3
    w1 = jax.random.normal(jax.random.PRNGKey(11), (S, S)) * 0.3

    def sub0(z, w):
      return jnp.tanh(z @ w) + z

    def sub1(z, w):
      return jnp.sin(z @ w) + z

    def chain(z, a, b):
      return sub1(sub0(z, a), b)

    def with_passthrough_and_scan1(z, a, b):
      z = jax.ad_checkpoint.checkpoint_name(z, "decoder_layer_input")
      # Length-1 scan wrapper around each sub-layer, as used by per-layer remat helpers.
      z, _ = jax.lax.scan(jax.checkpoint(lambda c, xs: (sub0(c, xs), xs * 0.0)), z, a[None], length=1)
      z, _ = jax.lax.scan(jax.checkpoint(lambda c, xs: (sub1(c, xs), xs * 0.0)), z, b[None], length=1)
      return z

    bsa.check_composition(with_passthrough_and_scan1, chain, x, w0, w1)

    def with_glue(z, a, b):
      h = sub0(z, a)
      return sub1(h + 0.1 * z, b)

    with self.assertRaises(bsa.AutoFallback) as cm:
      bsa.check_composition(with_glue, chain, x, w0, w1)
    self.assertEqual(cm.exception.code, "block_glue")

  def test_composition_guard_canonicalizes_cached_jit_ctx_mesh_inside_shard_map(self):
    """`check_composition` ignores cached inner-`jit` `ctx_mesh` differences inside `shard_map`."""
    if jax.device_count() < 2:
      self.skipTest("Needs at least 2 CPU devices.")
    devices = np.array(jax.devices()[:2])
    explicit_mesh = jax.sharding.Mesh(devices, ("expert",), axis_types=(jax.sharding.AxisType.Explicit,))
    auto_mesh = jax.sharding.Mesh(devices, ("expert",), axis_types=(jax.sharding.AxisType.Auto,))
    spec = jax.sharding.PartitionSpec("expert")
    skip_meta = {"skip-simplify-while-loops_trip-count-one": "true"}

    def shmapped_mod(z, modulus=2):
      return jax.shard_map(
          lambda u: jnp.remainder(u, jnp.int32(modulus)),
          mesh=auto_mesh,
          in_specs=spec,
          out_specs=spec,
          check_vma=False,
      )(z)

    # Warm JAX's internal `@jit` trace cache (`jnp.remainder` -> `_where`) inside an Explicit-mesh `shard_map`
    # under `skip_meta` (matching an earlier Explicit batch-split trace in the same worker process).
    with jax.set_mesh(explicit_mesh), xla_metadata.set_xla_metadata(**skip_meta):
      _ = jax.make_jaxpr(
          jax.shard_map(
              lambda u: jnp.remainder(u, jnp.int32(2)),
              mesh=explicit_mesh,
              in_specs=spec,
              out_specs=spec,
              check_vma=False,
          )
      )(jax.ShapeDtypeStruct((64,), jnp.int32, sharding=jax.sharding.NamedSharding(explicit_mesh, spec)))

    def block_fn(z, dummy_w):
      with xla_metadata.set_xla_metadata(**skip_meta):
        z, _ = jax.lax.scan(jax.checkpoint(lambda c, xs: (shmapped_mod(c, 2), xs)), z, dummy_w[None], length=1)
        z, _ = jax.lax.scan(jax.checkpoint(lambda c, xs: (shmapped_mod(c, 2), xs)), z, dummy_w[None], length=1)
      return z

    def chain_fn(z, dummy_w):
      del dummy_w
      return shmapped_mod(shmapped_mod(z, 2), 2)

    def mismatched_block_fn(z, dummy_w):
      with xla_metadata.set_xla_metadata(**skip_meta):
        z, _ = jax.lax.scan(jax.checkpoint(lambda c, xs: (shmapped_mod(c, 2), xs)), z, dummy_w[None], length=1)
        z, _ = jax.lax.scan(jax.checkpoint(lambda c, xs: (shmapped_mod(c, 3), xs)), z, dummy_w[None], length=1)
      return z

    x = jnp.arange(64, dtype=jnp.int32)
    w = jnp.zeros((4,), dtype=jnp.float32)
    with jax.set_mesh(auto_mesh):
      bsa.check_composition(block_fn, chain_fn, x, w)
      with self.assertRaises(bsa.AutoFallback) as cm:
        bsa.check_composition(mismatched_block_fn, chain_fn, x, w)
      self.assertEqual(cm.exception.code, "block_glue")

      # Multi-output primitives with identical output avals (e.g. sort keys vs sorted values) must not alias slots.
      def sort_slot_fn(slot):
        return jax.shard_map(
            lambda u, v: jax.lax.sort_key_val(u, v)[slot],
            mesh=auto_mesh,
            in_specs=(spec, spec),
            out_specs=spec,
            check_vma=False,
        )

      with self.assertRaises(bsa.AutoFallback) as cm:
        bsa.check_composition(sort_slot_fn(0), sort_slot_fn(1), x, x[::-1])
      self.assertEqual(cm.exception.code, "block_glue")

      # Nested effect-only callbacks inside `shard_map` must not be dropped by DCE.
      def with_nested_effect(z, dummy_w):
        del dummy_w

        def body(u):
          jax.debug.callback(lambda _: None, u)
          return jnp.remainder(u, jnp.int32(2))

        first = jax.shard_map(body, mesh=auto_mesh, in_specs=spec, out_specs=spec, check_vma=False)(z)
        return shmapped_mod(first, 2)

      with self.assertRaises(bsa.AutoFallback) as cm:
        bsa.check_composition(with_nested_effect, chain_fn, x, w)
      self.assertEqual(cm.exception.code, "block_glue")

    # Large (>32-element) constants with identical shape, dtype, and sum must still be distinguished.
    const_a = jnp.arange(64, dtype=jnp.float32)
    const_b = const_a[::-1]
    with self.assertRaises(bsa.AutoFallback) as cm:
      bsa.check_composition(lambda z: z + const_a, lambda z: z + const_b, jnp.ones((64,), dtype=jnp.float32))
    self.assertEqual(cm.exception.code, "block_glue")

  def test_carry_split_reason_pytree_validation(self):
    """Pytree carries reject scalar leaves and mismatched batch dims with explicit `pytree_carry` reasons."""
    cfg = types.SimpleNamespace()
    ok_leaf = lambda t: None  # pylint: disable=unnecessary-lambda-assignment
    self.assertIsNone(bsa.carry_split_reason({"h": jnp.ones((B, S)), "m": jnp.ones((B, 2), jnp.bool_)}, ok_leaf, cfg))
    scalar_reason = bsa.carry_split_reason((jnp.ones((B, S)), jnp.int32(0)), ok_leaf, cfg)
    self.assertIsNotNone(scalar_reason)
    self.assertIn("pytree_carry", scalar_reason)
    mismatch_reason = bsa.carry_split_reason({"a": jnp.ones((B, S)), "b": jnp.ones((B + 2, S))}, ok_leaf, cfg)
    self.assertIsNotNone(mismatch_reason)
    self.assertIn("pytree_carry", mismatch_reason)

  def test_rng_draw_falls_back(self):
    """Any RNG mutation inside or outside the MoE (and use_random_routing=True) falls back cleanly."""
    for layer in (
        _ToyLayer(nnx.Rngs(params=0), mode="rng_outside"),
        _ToyLayer(nnx.Rngs(params=0), use_rng=True),
    ):
      with self.assertRaises(bsa.AutoFallback) as cm:
        _plan_for(layer, jnp.ones((B, S, E)))
      self.assertEqual(cm.exception.code, "rng_mutation")
    cfg = types.SimpleNamespace(sparse_matmul=True, use_ring_of_experts=True, use_random_routing=True)
    self.assertIn("use_random_routing=False", bsa.unsupported_config_reasons(cfg))

  def test_hash_routing_falls_back(self):
    """Per-module `is_hash_routing=True` is detected and falls back during boundary tracing."""
    layer = _ToyLayer(nnx.Rngs(params=0))
    self.assertFalse(bsa.has_hash_routing(layer))
    layer.moe.is_hash_routing = True
    self.assertTrue(bsa.has_hash_routing(layer))
    with self.assertRaises(bsa.AutoFallback) as cm:
      _plan_for(layer, jnp.ones((B, S, E)))
    self.assertEqual(cm.exception.code, "unsupported_config")
    self.assertIn("is_hash_routing=True", cm.exception.detail)

  def test_canonical_program_length1_scan_unsqueezed_ys_no_keyerror(self):
    """Inlining a length-1 scan whose `ys` output is not squeezed must not raise KeyError."""
    x = jnp.ones((B, S, E))

    def scan_returns_ys(z):
      _, ys = jax.lax.scan(lambda c, xi: (c + xi, c * 2.0), z, z[None])
      return ys

    def plain_fn(z):
      return (z * 2.0)[None] + 1.0

    prog = bsa.canonical_program(jax.make_jaxpr(scan_returns_ys)(x))
    self.assertNotEmpty(prog)
    with self.assertRaises(bsa.AutoFallback) as cm:
      bsa.check_composition(scan_returns_ys, plain_fn, x)
    self.assertEqual(cm.exception.code, "block_glue")

  def test_is_trace_probe_error_matches_sharding_type_error(self):
    """`is_trace_probe_error` matches `ShardingTypeError` by name without importing `jax._src`."""

    class ShardingTypeError(Exception):
      pass

    class _SubShardingTypeError(ShardingTypeError):
      pass

    self.assertTrue(bsa.is_trace_probe_error(TypeError("bad type")))
    self.assertTrue(bsa.is_trace_probe_error(ValueError("bad shape")))
    self.assertTrue(bsa.is_trace_probe_error(NotImplementedError("unsupported")))
    self.assertTrue(bsa.is_trace_probe_error(ShardingTypeError("explicit sharding")))
    self.assertTrue(bsa.is_trace_probe_error(_SubShardingTypeError("sub")))
    self.assertFalse(bsa.is_trace_probe_error(RuntimeError("real bug")))

    x = jnp.ones((B, S, E))

    def raises_sharding_error(z):
      del z
      raise ShardingTypeError("sharding mismatch")

    def raises_runtime_error(z):
      del z
      raise RuntimeError("unexpected")

    with self.assertRaises(bsa.AutoFallback) as cm:
      bsa.check_composition(raises_sharding_error, lambda z: z, x)
    self.assertEqual(cm.exception.code, "block_glue")
    with self.assertRaisesRegex(RuntimeError, "unexpected"):
      bsa.check_composition(raises_runtime_error, lambda z: z, x)

  def test_remat_around_the_boundary_is_rewrapped_with_the_same_policy(self):
    """A boundary inside `jax.checkpoint(policy)` is inlined; every region run is re-wrapped with that policy."""
    layer = _ToyLayer(nnx.Rngs(params=0), mode="remat")
    x = jax.random.normal(jax.random.PRNGKey(2), (B, S, E))
    plan, gws = _plan_for(layer, x)
    self.assertEqual(plan.summary["remat_tags"], 1)
    self.assertEqual(plan.s_mode, "engine")

    _, w, s = gws
    flat = jax.tree_util.tree_leaves((x, w, s, (), ()))
    moe_in = plan.region_a(*flat)[0]
    h_skip = plan.region_a(*flat)[plan.n_marker_arrays :]
    region_jaxprs = {
        "A": jax.make_jaxpr(plan.region_a)(*flat).jaxpr,
        "S": jax.make_jaxpr(plan.region_s)(moe_in, *jax.tree_util.tree_leaves((w, s))).jaxpr,
        "P": jax.make_jaxpr(plan.region_p)(moe_in, *h_skip).jaxpr,
    }
    for name, jaxpr in region_jaxprs.items():
      policies = [e.params.get("policy") for e in _iter_eqns(jaxpr) if e.primitive.name in _REMAT_PRIMS]
      self.assertNotEmpty(policies, msg=f"region {name} is not re-wrapped in jax.checkpoint")
      for policy in policies:
        self.assertIs(policy, jax.checkpoint_policies.dots_saveable, msg=f"region {name}")
    self.assertEqual(float(jnp.max(jnp.abs(_recompose(plan, gws, x) - _layer_out(gws, x)))), 0.0)

  def test_boundary_inside_scan_falls_back(self):
    """A MoE call inside `lax.scan` within the layer is a `nested_boundary` fallback."""
    with self.assertRaises(bsa.AutoFallback) as cm:
      _plan_for(_ToyLayer(nnx.Rngs(params=0), mode="scan"), jnp.ones((B, S, E)))
    self.assertEqual(cm.exception.code, "nested_boundary")
    self.assertIn("scan", cm.exception.detail)

  def test_non_additive_post_region_hoists_weights(self):
    """Post-MoE weights (norm scale, layer scalar) move into h_skip, so P is weight-free; fwd and grads match."""
    layer = _ToyLayer(nnx.Rngs(params=0), mode="nonadditive")
    x = jax.random.normal(jax.random.PRNGKey(3), (B, S, E))
    closed, info, counts, gws = _trace(layer, x)
    plan = bsa.build_plan(closed, info, counts, jnp.float32, _NO_METRIC_CONSUMERS)
    self.assertFalse(plan.additive)
    self.assertEqual(plan.s_mode, "engine")
    # h_skip = the residual h plus the two post-MoE weights (as broadcast by the layer): P reads no unit input.
    self.assertEqual(sorted(int(np.prod(a.shape)) for a in plan.hs_avals), [1, E, B * S * E])
    self.assertLen(plan.region_p.in_vars, 1 + len(plan.hs_avals))
    unit_inputs = {id(v) for v in closed.jaxpr.invars}
    self.assertFalse(any(id(v) in unit_inputs for v in plan.region_p.in_vars))
    self.assertLess(float(jnp.max(jnp.abs(_recompose(plan, gws, x) - _layer_out(gws, x)))), 1e-6)

    g, w, s = gws

    def loss_ref(w_):
      return jnp.sum(_layer_out((g, w_, s), x) ** 2)

    def loss_regions(w_):
      return jnp.sum(_recompose(plan, (g, w_, s), x) ** 2)

    g_reg = jax.grad(loss_regions)(w)
    g_ref = jax.grad(loss_ref)(w)
    for lr, lf in zip(jax.tree_util.tree_leaves(g_reg), jax.tree_util.tree_leaves(g_ref)):
      np.testing.assert_allclose(np.asarray(lr), np.asarray(lf), rtol=1e-4, atol=1e-4)

  def test_multiple_boundaries_and_unsupported_static_fallback(self):
    """Multiple boundaries or unsupported static MoE args raise explicit AutoFallback codes; `out_sharding` is allowed."""
    layer = _TwoMoELayer(nnx.Rngs(params=0))
    x = jax.random.normal(jax.random.PRNGKey(4), (B, S, E))
    closed, info, counts, _ = _trace(layer, x)
    with self.assertRaises(bsa.AutoFallback) as cm:
      bsa.build_plan(closed, info, counts, jnp.float32, _NO_METRIC_CONSUMERS)
    self.assertEqual(cm.exception.code, "multiple_boundaries")

    class _StaticLayer(nnx.Module):

      def __init__(self, rngs, *, static_kwargs):
        self.moe = _ToyMoE(rngs)
        self._static_kwargs = static_kwargs

      def __call__(self, x_in):  # pylint: disable=arguments-differ
        y, _, _ = self.moe(x_in, **self._static_kwargs)
        return x_in + y

    # `out_sharding` is forwarded on TE MoE and ignored on non-TE `sparse_matmul`, so callers like Mixtral pass.
    ok_layer = _StaticLayer(nnx.Rngs(params=5), static_kwargs={"out_sharding": "placeholder_sharding"})
    c_ok, i_ok, cnt_ok, _ = _trace(ok_layer, x)
    plan_ok = bsa.build_plan(c_ok, i_ok, cnt_ok, jnp.float32, _NO_METRIC_CONSUMERS)
    self.assertTrue(plan_ok.additive)

    for extra in ({"model_mode": "prefill"}, {"model_mode": "autoregressive"}, {"unexpected_static": True}):
      with self.subTest(extra=extra):
        bad_layer = _StaticLayer(nnx.Rngs(params=5), static_kwargs=extra)
        c2, i2, cnt2, _ = _trace(bad_layer, x)
        with self.assertRaises(bsa.AutoFallback) as cm2:
          bsa.build_plan(c2, i2, cnt2, jnp.float32, _NO_METRIC_CONSUMERS)
        self.assertEqual(cm2.exception.code, "unsupported_moe_static")

  def test_is_passthrough_requires_matching_sharding_and_memory_space(self):
    """Sharding- or memory-space-changing reshard/copy ops must not be treated as passthroughs."""
    prim = types.SimpleNamespace(name="reshard")
    v_a = jex.Var(jax.core.ShapedArray((2, 4), jnp.float32))
    v_b = jex.Var(jax.core.ShapedArray((2, 4), jnp.float32))
    v_a.aval = types.SimpleNamespace(shape=(2, 4), dtype=jnp.float32, sharding="s0", memory_space="device")
    v_b.aval = types.SimpleNamespace(shape=(2, 4), dtype=jnp.float32, sharding="s1", memory_space="device")
    eqn_diff_sharding = types.SimpleNamespace(primitive=prim, invars=[v_a], outvars=[v_b])
    self.assertFalse(bsa._is_passthrough(eqn_diff_sharding))  # pylint: disable=protected-access

    v_c = jex.Var(jax.core.ShapedArray((2, 4), jnp.float32))
    v_c.aval = types.SimpleNamespace(shape=(2, 4), dtype=jnp.float32, sharding="s0", memory_space="pinned_host")
    eqn_diff_mem = types.SimpleNamespace(primitive=types.SimpleNamespace(name="copy"), invars=[v_a], outvars=[v_c])
    self.assertFalse(bsa._is_passthrough(eqn_diff_mem))  # pylint: disable=protected-access

    v_same = jex.Var(jax.core.ShapedArray((2, 4), jnp.float32))
    v_same.aval = types.SimpleNamespace(shape=(2, 4), dtype=jnp.float32, sharding="s0", memory_space="device")
    eqn_same = types.SimpleNamespace(primitive=prim, invars=[v_a], outvars=[v_same])
    self.assertTrue(bsa._is_passthrough(eqn_same))  # pylint: disable=protected-access

  def test_auto_unit_shared_and_post_combine_match_active_plan(self):
    """AutoUnit.shared and post_combine should dispatch to the plan matching their input avals."""
    layer = _ToyLayer(nnx.Rngs(params=0), mode="nonadditive")
    g, w, s = nnx.split(layer, nnx.Param, ...)
    cfg = types.SimpleNamespace(
        dtype=jnp.float32,
        moe_dropless_fallback=None,
        log_required_ragged_buffer_factor=False,
        moe_log_max_load_ratio=False,
    )
    unit = bsa.AutoUnit("toy", cfg, engine="nested")
    x_a = jax.random.normal(jax.random.PRNGKey(1), (B, S, E))
    x_b = jax.random.normal(jax.random.PRNGKey(2), (B * 2, S, E))

    def _merge(wt, st):
      return nnx.merge(g, wt, st)

    def _call(lyr, x_in, da, dk):
      del da, dk
      return lyr(x_in)

    plan_a = unit.plan(_merge, _call, x_a, w, s, (), {})
    plan_b = unit.plan(_merge, _call, x_b, w, s, (), {})
    self.assertIs(unit.main, plan_a)
    self.assertIsNot(plan_a, plan_b)

    # Call shared() and post_combine() with plan_b's batch dimension (2*B != B in self.main).
    sh_b = unit.shared(x_b, w, s)
    self.assertEqual(sh_b.shape, x_b.shape)
    hs_b = tuple(jnp.ones(a.shape, a.dtype) for a in plan_b.hs_avals)
    out_b = unit.post_combine(x_b, hs_b)
    self.assertEqual(out_b.shape, x_b.shape)

  def test_call_argument_classification(self):
    """Each array leaf of the layer call is split, broadcast or refused by name, shape and sharding."""

    class _Layer:
      """Minimal signature stand-in for `classify_call_leaves`."""

      def __call__(
          self,
          inputs,
          decoder_segment_ids,
          decoder_positions,
          deterministic,
          model_mode,
          *,
          table=None,
          bias_in=None,
          int_table=None,
      ):
        del inputs, decoder_segment_ids, decoder_positions, deterministic, model_mode, table, bias_in, int_table

    x = jnp.ones((B, S, E))
    seg = jnp.ones((B, S), jnp.int32)
    base = (seg, seg, True, "train")

    def classify(args, kwargs, x_in=x):
      try:
        return bsa.classify_call_leaves(_Layer, args, kwargs, x_in, None)
      except bsa.AutoFallback as e:
        return ("FALLBACK", e.code)

    registry = (["batch", "batch", "static", "static"], [])
    self.assertEqual(classify(base, {}), registry)
    self.assertEqual(classify(base, {"table": jnp.ones((B, E))}), ("FALLBACK", "float_side_input"))
    self.assertEqual(classify(base, {"bias_in": jnp.ones((B, S, E))}), ("FALLBACK", "float_side_input"))
    self.assertEqual(classify(base, {"int_table": jnp.ones((B, E), jnp.int32)}), ("FALLBACK", "ambiguous_side_input"))
    self.assertEqual(classify(base, {"int_table": jnp.ones((3, E), jnp.int32)}), (registry[0], ["static", "broadcast"]))
    self.assertEqual(classify((seg, jnp.ones((3, S), jnp.int32), True, "train"), {}), ("FALLBACK", "side_input_shape"))

    # An unknown batch-major int leaf is split when its batch sharding matches the carry's.
    n = jax.device_count()
    mesh = jax.make_mesh((n,), ("data",))
    batch_sharded = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec("data"))
    x_sharded = jax.device_put(jnp.ones((2 * n, S, E)), batch_sharded)
    seg_sharded = jax.device_put(jnp.ones((2 * n, S), jnp.int32), batch_sharded)
    table = jax.device_put(jnp.ones((2 * n, E), jnp.int32), batch_sharded)
    self.assertEqual(
        classify((seg_sharded, seg_sharded, True, "train"), {"int_table": table}, x_sharded),
        (registry[0], ["static", "batch"]),
    )

  def test_load_balance_combine_is_valid_sequence_weighted(self):
    """With unequal token masks the exact microbatch LB combine weights by sequences with a valid token."""
    num_experts, top_k = 8, 2
    fake_moe = types.SimpleNamespace(
        num_experts=num_experts,
        num_experts_per_tok=top_k,
        config=types.SimpleNamespace(load_balance_loss_weight=1.0, moe_packed_routing_maps="remat"),
    )

    def lb(idx, probs, mask):
      return float(moe.RoutedMoE.load_balance_loss(fake_moe, idx, probs, token_mask=mask))

    logits = jax.random.normal(jax.random.PRNGKey(5), (B, S, num_experts))
    probs = jax.nn.softmax(logits, -1)
    idx = jax.lax.top_k(logits, top_k)[1]
    half = B // 2

    # No mask: equal halves, so 0.5/0.5 (what the engine does today) is exact.
    full = lb(idx, probs, None)
    l0, l1 = lb(idx[:half], probs[:half], None), lb(idx[half:], probs[half:], None)
    self.assertLess(abs(0.5 * (l0 + l1) - full) / abs(full), 1e-6)

    # Microbatch 0 (rows 0-1) almost full; microbatch 1: row 2 has two tokens, row 3 is all padding.
    mask = np.ones((B, S), bool)
    mask[0, 7:] = False
    mask[2, 2:] = False
    mask[3, :] = False
    mask = jnp.asarray(mask)
    idx_m = jnp.where(mask[..., None], idx, -1)
    full = lb(idx_m, probs, mask)
    l0, l1 = lb(idx_m[:half], probs[:half], mask[:half]), lb(idx_m[half:], probs[half:], mask[half:])
    t0, t1 = float(mask[:half].sum()), float(mask[half:].sum())
    v0, v1 = float(jnp.any(mask[:half], 1).sum()), float(jnp.any(mask[half:], 1).sum())
    self.assertEqual((t0, t1, v0, v1), (15.0, 2.0, 2.0, 1.0))

    def rel(value):
      return abs(value - full) / abs(full)

    self.assertLess(rel((v0 * l0 + v1 * l1) / (v0 + v1)), 1e-6)
    self.assertGreater(rel(0.5 * (l0 + l1)), 1e-3)
    self.assertGreater(rel((t0 * l0 + t1 * l1) / (t0 + t1)), 1e-3)


# ---------------------------------------------------------------------------
# 3. A new MoE decoder layer with no batch-split code
# ---------------------------------------------------------------------------

_NUM_LAYERS = 2
_ACT_AXES = ("activation_batch", "activation_norm_length", "activation_embed")
_HEAD_AXES = ("activation_batch", "activation_length", "activation_heads", "activation_kv")
# Module-level cache of (params, state, x, seg, pos, ref_loss, ref_grads, ref_inter) keyed by (post_norm, sow_aux)
# so tests sharing a reference config avoid re-initializing and re-compiling the regular scan.
_FUTURE_REF_CACHE: dict[tuple[bool, bool], tuple] = {}


class _FutureMoEDecoderLayer(nnx.Module):
  """A MoE decoder layer written the way a new model would be, with no batch-split code.

  Attention-like block -> RMSNorm -> `moe.RoutedAndSharedMoE`, plus a side branch read from the residual stream
  (not from the MoE input). With `post_norm`, the MoE output goes through an RMSNorm and a learned gain before the
  residual add, so the post-MoE region is not a plain residual add.
  """

  def __init__(
      self, config, mesh, model_mode, quant=None, *, rngs: nnx.Rngs, post_norm: bool = True, sow_aux: bool = True
  ):
    self.config = config
    self.mesh = mesh
    self.model_mode = model_mode
    self.post_norm = post_norm
    self.sow_aux = sow_aux
    self.num_heads = config.num_query_heads
    self.head_dim = config.head_dim
    emb = config.emb_dim
    rules = sharding.get_logical_axis_rules()
    self.out_sharding = sharding.create_sharding(mesh, _ACT_AXES, rules=rules)
    self.heads_sharding = sharding.create_sharding(mesh, _HEAD_AXES, rules=rules)
    dense = functools.partial(
        linears.DenseGeneral,
        dtype=config.dtype,
        weight_dtype=config.weight_dtype,
        kernel_init=initializers.nd_dense_init(1.0, "fan_in", "truncated_normal"),
        shard_mode=config.shard_mode,
        matmul_precision=config.matmul_precision,
        mesh=mesh,
        rngs=rngs,
    )
    norm = functools.partial(
        normalizations.RMSNorm,
        num_features=emb,
        dtype=config.dtype,
        weight_dtype=config.weight_dtype,
        shard_mode=config.shard_mode,
        kernel_axes=("norm",),
        epsilon=config.normalization_layer_epsilon,
        rngs=rngs,
    )
    self.attention_norm = norm()
    self.query = dense(emb, (self.num_heads, self.head_dim), kernel_axes=("embed", "q_heads", "kv"))
    self.key = dense(emb, (self.num_heads, self.head_dim), kernel_axes=("embed", "kv_heads", "kv"))
    self.value = dense(emb, (self.num_heads, self.head_dim), kernel_axes=("embed", "kv_heads", "kv"))
    self.attention_out = dense((self.num_heads, self.head_dim), emb, axis=(-2, -1), kernel_axes=("heads", "kv", "embed"))
    self.moe_norm = norm()
    self.moe_block = moe.RoutedAndSharedMoE(
        config=config,
        mesh=mesh,
        kernel_init=initializers.nd_dense_init(config.dense_init_scale, "fan_in", "truncated_normal"),
        kernel_axes=("embed", None),
        dtype=config.dtype,
        weight_dtype=config.weight_dtype,
        quant=quant,
        rngs=rngs,
    )
    self.side_proj = dense(emb, emb, kernel_axes=("embed", "mlp"))
    if post_norm:
      self.post_moe_norm = norm()
      self.post_moe_gain = nnx.Param(jnp.full((emb,), 0.5, config.weight_dtype), out_sharding=("norm",))

  def _shard(self, x):
    return sharding.maybe_shard_with_logical(
        x, _ACT_AXES, mesh=self.mesh, shard_mode=self.config.shard_mode, debug_sharding=self.config.debug_sharding
    )

  def _attention(self, x, decoder_segment_ids, decoder_positions):
    q = self.query(x, out_sharding=self.heads_sharding)
    k = self.key(x, out_sharding=self.heads_sharding)
    v = self.value(x, out_sharding=self.heads_sharding)
    logits = jnp.einsum("bqhd,bkhd->bhqk", q, k) * (self.head_dim**-0.5)
    causal = decoder_positions[:, :, None] >= decoder_positions[:, None, :]
    same_segment = decoder_segment_ids[:, :, None] == decoder_segment_ids[:, None, :]
    logits = jnp.where((causal & same_segment)[:, None], logits, -1e9)
    context = jnp.einsum("bhqk,bkhd->bqhd", jax.nn.softmax(logits, axis=-1), v)
    return self.attention_out(context, out_sharding=self.out_sharding)

  def __call__(  # pylint: disable=arguments-differ
      self,
      inputs,
      decoder_segment_ids,
      decoder_positions,
      deterministic,
      model_mode,
      *,
      previous_chunk=None,
      slot=None,
      page_state=None,
      kv_cache=None,
      attention_metadata=None,
  ):
    del deterministic, previous_chunk, slot, page_state, kv_cache, attention_metadata
    x = self._shard(inputs)
    attn = self._attention(self.attention_norm(x, out_sharding=self.out_sharding), decoder_segment_ids, decoder_positions)
    resid = self._shard(x + attn)
    moe_out, lb_loss, bias_updates = self.moe_block(
        self.moe_norm(resid, out_sharding=self.out_sharding),
        out_sharding=self.out_sharding,
        token_mask=moe.routing_token_mask(self.config, decoder_segment_ids, model_mode),
    )
    moe_out = self._shard(moe_out)
    side = jnp.tanh(self.side_proj(resid, out_sharding=self.out_sharding))
    if self.post_norm:
      moe_out = self.post_moe_norm(moe_out, out_sharding=self.out_sharding) * self.post_moe_gain[...]
      out = resid + moe_out + side
    else:
      out = resid + side + moe_out
    if self.sow_aux and self.config.load_balance_loss_weight > 0.0 and lb_loss is not None:
      self.sow(nnx.Intermediate, "moe_lb_loss", lb_loss)
    if (
        self.sow_aux
        and self.config.routed_bias
        and self.config.routed_bias_update_rate > 0.0
        and bias_updates is not None
    ):
      self.sow(nnx.Intermediate, "moe_bias_updates", bias_updates)
    return self._shard(out), None


def _future_config(enable_batch_split: bool, **overrides):
  """A tiny DeepSeek-V3-style MoE config (DP x FSDP2 x EP2 over the local CPU devices), strict f32."""
  defaults = {
      "model_name": "deepseek3-671b",
      "decoder_block": "deepseek",
      "override_model_config": True,
      "skip_jax_distributed_system": True,
      "run_name": "batch_split_auto_unit_test",
      "base_emb_dim": 16,
      "base_mlp_dim": 16,
      "base_moe_mlp_dim": 16,
      "base_num_query_heads": 4,
      "base_num_kv_heads": 4,
      "head_dim": 4,
      "q_lora_rank": 8,
      "kv_lora_rank": 8,
      "qk_nope_head_dim": 2,
      "qk_rope_head_dim": 2,
      "v_head_dim": 4,
      "vocab_size": 32,
      "num_experts": 4,
      "num_experts_per_tok": 2,
      "n_routing_groups": 2,
      "topk_routing_group": 1,
      "shared_experts": 1,
      "first_num_dense_layers": 0,
      "base_num_decoder_layers": _NUM_LAYERS,
      "num_decoder_layers": _NUM_LAYERS,
      "routed_bias": True,
      "routed_score_func": "sigmoid",
      "max_target_length": 4,
      "per_device_batch_size": 2.0,
      "ici_data_parallelism": jax.device_count() // 4,
      "ici_fsdp_parallelism": 2,
      "ici_expert_parallelism": 2,
      "ici_tensor_parallelism": 1,
      "scan_layers": True,
      "param_scan_axis": 1,
      "sparse_matmul": True,
      "use_ring_of_experts": True,
      "use_ragged_sort": False,
      "megablox": False,
      "use_tokamax_gmm": False,
      "attention": "dot_product",
      "dtype": "float32",
      "weight_dtype": "float32",
      "matmul_precision": "highest",
      "remat_policy": "full",
      "dropout_rate": 0.0,
      "load_balance_loss_weight": 0.05,
      "routed_bias_update_rate": 0.01,
      "prefetch_fsdp_weights": False,
      "prefetch_fsdp_defer_grad_reduce_scatter": False,
      "shard_mode": "explicit",
      "enable_batch_split": enable_batch_split,
  }
  defaults.update(overrides)
  return pyconfig.initialize(["", get_test_config_path()] + [f"{k}={v}" for k, v in defaults.items()])


def _shard_nnx_module(module, mesh):
  graphdef, state = nnx.split(module)
  state = jax.tree.map(jax.device_put, state, sharding.nnx_construct_named_sharding(state, mesh))
  return nnx.merge(graphdef, state)


def _find_by_suffix(tree: dict, suffix: str) -> list:
  found = []
  for k, v in tree.items():
    if k == suffix:
      found.append(v)
    elif isinstance(v, dict):
      found.extend(_find_by_suffix(v, suffix))
  return found


def _sown_paths(tree: dict, prefix: str = "") -> set[str]:
  """Module paths of the sown intermediates, e.g. `moe_block/MoeBlock_0/moe_has_overflow`."""
  paths = set()
  for k, v in tree.items():
    path = f"{prefix}/{k}" if prefix else str(k)
    paths |= _sown_paths(v, path) if isinstance(v, dict) else {path}
  return paths


def _future_inputs(cfg, mesh):
  """Hidden states plus packed segment ids / positions that differ by row, so a wrong microbatch split shows."""
  batch, seq = cfg.global_batch_size_to_train_on, cfg.max_target_length
  x = jax.random.normal(jax.random.PRNGKey(7), (batch, seq, cfg.emb_dim), jnp.float32)
  half = seq // 2
  packed = np.concatenate([np.full(half, DECODING_ACTIVE_SEQUENCE_INDICATOR), np.full(seq - half, 2)])
  segment_ids = np.where(np.arange(batch)[:, None] % 2 == 0, packed[None], DECODING_ACTIVE_SEQUENCE_INDICATOR)
  packed_pos = np.concatenate([np.arange(half), np.arange(seq - half)])
  positions = np.where(np.arange(batch)[:, None] % 2 == 0, packed_pos[None], np.arange(seq)[None])
  segment_ids, positions = jnp.asarray(segment_ids, jnp.int32), jnp.asarray(positions, jnp.int32)
  if cfg.shard_mode == ShardMode.EXPLICIT:
    rules = cfg.logical_axis_rules
    act = jax.sharding.NamedSharding(mesh, sharding.logical_to_mesh_axes(_ACT_AXES, mesh, rules=rules))
    tok = jax.sharding.NamedSharding(
        mesh, sharding.logical_to_mesh_axes(("activation_batch", "activation_length"), mesh, rules=rules)
    )
    x, segment_ids, positions = jax.device_put(x, act), jax.device_put(segment_ids, tok), jax.device_put(positions, tok)
  return x, segment_ids, positions


def _build_future_stack_graphdef(cfg, mesh, post_norm: bool, sow_aux: bool):
  """Builds only the NNX `GraphDef` for `_FutureMoEDecoderLayer` via `nnx.eval_shape` (no array init)."""

  def _init():
    stack = nnx_scan.create_scanned_layers(
        lambda layer_rngs: _FutureMoEDecoderLayer(
            cfg, mesh, MODEL_MODE_TRAIN, rngs=layer_rngs, post_norm=post_norm, sow_aux=sow_aux
        ),
        length=_NUM_LAYERS,
        param_scan_axis=cfg.param_scan_axis,
        metadata_axis_name="layers",
        rngs=nnx.Rngs(params=0),
    )
    nnx.pop(stack, nnx.RngState, nnx.RngCount)
    return stack

  graphdef, _, _ = nnx.split(nnx.eval_shape(_init), nnx.Param, ...)
  return graphdef


def _run_future_stack(
    cfg,
    post_norm: bool,
    use_batch_split: bool,
    *,
    sow_aux: bool = True,
    reused: tuple | None = None,
):
  """Jitted loss + grads (w.r.t. the stacked params and the input carry) of a scanned `_FutureMoEDecoderLayer` stack.

  The reference runs the regular layer scan (`nnx_scan.apply_scanned_layers`, full remat); the candidate calls
  `batch_split.apply_layers_with_batch_split` the way `NNXDecoder` does. Sown `moe_lb_loss` values join the loss.
  Also returns how `NNXDecoder` would dispatch this stack (`sublayer_stages`, `supports_batch_split`,
  `can_split_batch`).
  """
  mesh = maxtext_utils.get_mesh_from_config(cfg)
  with nn_partitioning.axis_rules(cfg.logical_axis_rules), jax.set_mesh(mesh):
    if reused is not None:
      params, state, x, segment_ids, positions = reused
      graphdef = _build_future_stack_graphdef(cfg, mesh, post_norm, sow_aux)
      stack = nnx.merge(graphdef, params, state, copy=True)
    else:
      stack = nnx_scan.create_scanned_layers(
          lambda layer_rngs: _FutureMoEDecoderLayer(
              cfg, mesh, MODEL_MODE_TRAIN, rngs=layer_rngs, post_norm=post_norm, sow_aux=sow_aux
          ),
          length=_NUM_LAYERS,
          param_scan_axis=cfg.param_scan_axis,
          metadata_axis_name="layers",
          rngs=nnx.Rngs(params=0),
      )
      nnx.pop(stack, nnx.RngState, nnx.RngCount)
      stack = _shard_nnx_module(stack, mesh)
      x, segment_ids, positions = _future_inputs(cfg, mesh)
      graphdef, params, state = nnx.split(stack, nnx.Param, ...)
    dispatch = {
        "sublayer_stages": batch_split_inhomogeneous.sublayer_stages(stack),
        "supports_batch_split": batch_split.supports_batch_split(stack, cfg),
        "can_split_batch": batch_split.can_split_batch(x, mesh, cfg),
    }
    layer_args = (segment_ids, positions, True, MODEL_MODE_TRAIN)

    def loss_fn(p, x_in):
      layers = nnx.merge(graphdef, p, state, copy=True)
      if use_batch_split:
        out = batch_split.apply_layers_with_batch_split(
            layers,
            x_in,
            *layer_args,
            length=_NUM_LAYERS,
            mesh=mesh,
            config=cfg,
            remat_policy=None,
            prevent_cse=maxtext_utils.should_prevent_cse_in_remat(cfg),
            slot=None,
            previous_chunk=None,
        )
        if out is None:
          raise AssertionError("enable_batch_split=True fell back to the regular scan")
        y = out[0]
      else:
        y = nnx_scan.apply_scanned_layers(
            layers,
            x_in,
            length=_NUM_LAYERS,
            param_scan_axis=cfg.param_scan_axis,
            apply_fn=lambda layer, carry: layer(carry, *layer_args)[0],
            remat=True,
        )
      inter = nnx.pop(layers, nnx.Intermediate)
      inter_dict = inter.to_pure_dict() if len(inter) > 0 else {}
      loss = jnp.mean(y.astype(jnp.float32) ** 2)
      for lb in _find_by_suffix(inter_dict, "moe_lb_loss"):
        loss = loss + sum(jnp.sum(v) for v in jax.tree_util.tree_leaves(lb))
      return loss, inter_dict

    (loss, inter), grads = jax.jit(jax.value_and_grad(loss_fn, argnums=(0, 1), has_aux=True))(params, x)
  return np.asarray(loss), grads, inter, dispatch, (params, state, x, segment_ids, positions)


def _cached_future_ref(post_norm: bool, *, sow_aux: bool = True):
  key = (post_norm, sow_aux)
  if key not in _FUTURE_REF_CACHE:
    ref_loss, ref_grads, ref_inter, _, reused = _run_future_stack(
        _future_config(False), post_norm, use_batch_split=False, sow_aux=sow_aux
    )
    _FUTURE_REF_CACHE[key] = (ref_loss, ref_grads, ref_inter, reused)
  return _FUTURE_REF_CACHE[key]


class FutureModelAutoTest(parameterized.TestCase):
  """A MoE decoder layer that exists only in this test, with zero per-model batch-split code."""

  def setUp(self):
    super().setUp()
    if jax.device_count() not in (4, 8):
      self.skipTest(f"Needs 4 or 8 (simulated) devices for DP x FSDP2 x EP2, got {jax.device_count()}")

  @pytest.mark.xdist_group("batch_split_auto_pr")
  @parameterized.named_parameters(
      ("post_norm_nested_engine", True, "nested"),
      ("residual_homogeneous_engine", False, "homogeneous"),
  )
  def test_engages_and_matches_the_regular_scan(self, post_norm, engine):
    ref_loss, ref_grads, ref_inter, reused = _cached_future_ref(post_norm, sow_aux=True)
    plans = []
    real_build_plan = bsa.build_plan

    def _record_plan(*args, **kwargs):
      plan = real_build_plan(*args, **kwargs)
      plans.append(plan)
      return plan

    with (
        mock.patch.object(
            batch_split,
            "_custom_vjp_batch_split_pipeline",
            wraps=batch_split._custom_vjp_batch_split_pipeline,  # pylint: disable=protected-access
        ) as homogeneous,
        mock.patch.object(
            batch_split_inhomogeneous,
            "_custom_vjp_nested_batch_split",
            wraps=batch_split_inhomogeneous._custom_vjp_nested_batch_split,  # pylint: disable=protected-access
        ) as nested,
        mock.patch.object(bsa, "build_plan", side_effect=_record_plan),
    ):
      bs_loss, bs_grads, bs_inter, dispatch, _ = _run_future_stack(
          _future_config(True), post_norm, use_batch_split=True, reused=reused
      )

    # `NNXDecoder` would send this stack to the homogeneous entry point (it is not a block of `layers_<i>`).
    self.assertIsNone(dispatch["sublayer_stages"])
    self.assertTrue(dispatch["supports_batch_split"])
    self.assertTrue(dispatch["can_split_batch"])
    # Engagement: the expected engine ran exactly once (a non-additive post region moves to the nested engine).
    self.assertEqual((homogeneous.call_count, nested.call_count), (1, 0) if engine == "homogeneous" else (0, 1))
    # The derived plan: one RoutedMoE boundary; the shared expert runs in the engine's shared slot, while the side
    # branch (which reads the residual, not the MoE input) is computed with A.
    self.assertNotEmpty(plans)
    for plan in plans:
      self.assertEqual(plan.summary["path"], "moe_block/MoeBlock_0")
      self.assertEqual(plan.summary["moe_inputs"], ["inputs"])
      self.assertEqual(plan.s_mode, "engine")
      self.assertGreater(plan.summary["eqns_s_in_f4"], 0)
      self.assertGreater(plan.summary["eqns_s"], plan.summary["eqns_s_in_f4"])
      self.assertEqual(plan.additive, not post_norm)
      self.assertLen(plan.aux_paths, 2)

    # Strict f32 parity with the regular scan.
    self.assertLessEqual(abs(float(bs_loss) - float(ref_loss)) / abs(float(ref_loss)), 1e-5)
    ref_items = jax.tree_util.tree_leaves_with_path(ref_grads)
    bs_items = jax.tree_util.tree_leaves_with_path(bs_grads)
    self.assertEqual([p for p, _ in ref_items], [p for p, _ in bs_items])
    num = den = 0.0
    for (path, r), (_, b) in zip(ref_items, bs_items):
      r, b = np.asarray(r, np.float64), np.asarray(b, np.float64)
      self.assertEqual(r.shape, b.shape)
      num += float(np.sum((b - r) ** 2))
      den += float(np.sum(r**2))
      np.testing.assert_allclose(b, r, rtol=2e-4, atol=2e-5, err_msg=f"grad mismatch at {jax.tree_util.keystr(path)}")
    self.assertLessEqual((num**0.5) / (den**0.5), 1e-4)

    # Batch split sows what the regular scan sows (RoutedMoE's unconsumed `moe_has_overflow` diagnostic aside), and
    # the values match.
    def _aux_paths(inter):
      return {p for p in _sown_paths(inter) if "moe_has_overflow" not in p}

    self.assertEqual(_aux_paths(bs_inter), _aux_paths(ref_inter))
    for key in ("moe_lb_loss", "moe_bias_updates"):
      ref_vals = jax.tree_util.tree_leaves(_find_by_suffix(ref_inter, key))
      bs_vals = jax.tree_util.tree_leaves(_find_by_suffix(bs_inter, key))
      self.assertNotEmpty(ref_vals)
      self.assertEqual([v.shape for v in ref_vals], [v.shape for v in bs_vals])
      for r, b in zip(ref_vals, bs_vals):
        np.testing.assert_allclose(np.asarray(b), np.asarray(r), rtol=1e-5, atol=1e-6, err_msg=key)

  # PR coverage: `test_engages_and_matches_the_regular_scan` asserts exact sown aux-path parity on both engines.
  @pytest.mark.scheduled_only
  @parameterized.named_parameters(
      ("homogeneous_no_aux", False),
      ("nested_no_aux", True),
  )
  def test_respects_aux_paths_no_spurious_sows(self, post_norm):
    """If a layer's regular path does not sow LB/bias aux, batch-split must not sow them either."""
    ref_loss, ref_grads, ref_inter, reused = _cached_future_ref(post_norm, sow_aux=False)
    bs_loss, bs_grads, bs_inter, _, _ = _run_future_stack(
        _future_config(True), post_norm, use_batch_split=True, sow_aux=False, reused=reused
    )
    self.assertEmpty(_find_by_suffix(ref_inter, "moe_lb_loss"))
    self.assertEmpty(_find_by_suffix(bs_inter, "moe_lb_loss"))
    self.assertEmpty(_find_by_suffix(bs_inter, "moe_bias_updates"))
    self.assertLessEqual(abs(float(bs_loss) - float(ref_loss)) / abs(float(ref_loss)), 1e-5)
    self.assertLessEqual(_max_abs_diff(bs_grads, ref_grads), 5e-5)

  # PR coverage: `AutoBoundaryToyTest.test_carry_split_reason_pytree_validation` + nested engine PR parity test.
  @pytest.mark.scheduled_only
  def test_growing_dict_carry_with_bool_leaves_nested_engine(self):
    """A multi-sublayer block whose dict carry grows intra-block with bool leaves and projects at block exit."""

    class _DictSubLayer(nnx.Module):
      """Toy MoE sub-layer that either produces or consumes shared dict carry keys (including a bool mask)."""

      def __init__(self, cfg, mesh, is_source: bool, *, rngs: nnx.Rngs):
        self.config = cfg
        self.mesh = mesh
        self.is_source = is_source
        self.inner = _FutureMoEDecoderLayer(cfg, mesh, MODEL_MODE_TRAIN, rngs=rngs, post_norm=False, sow_aux=False)

      def __call__(  # pylint: disable=arguments-differ
          self, carry, decoder_segment_ids, decoder_positions, deterministic, model_mode
      ):
        h = carry["h"]
        if not self.is_source:
          # Consume the shared float and bool state written by `layers_0`.
          h = h + jnp.where(carry["mask"][..., None], 0.1 * carry["kv"], 0.0)
        y, _ = self.inner(h, decoder_segment_ids, decoder_positions, deterministic, model_mode)
        out = {**carry, "h": y, "aux_h": carry["aux_h"] * 0.5 + y * 0.5}
        if self.is_source:
          out["kv"] = jnp.tanh(h)
          out["mask"] = decoder_segment_ids == DECODING_ACTIVE_SEQUENCE_INDICATOR
        return out

    class _DictBlock(nnx.Module):
      """Two-sublayer block that drops intra-block shared keys at block exit, mirroring DeepSeek-V4.1."""

      def __init__(self, cfg, mesh, *, rngs: nnx.Rngs):
        self.layers_0 = _DictSubLayer(cfg, mesh, True, rngs=rngs)
        self.layers_1 = _DictSubLayer(cfg, mesh, False, rngs=rngs)

      def __call__(  # pylint: disable=arguments-differ
          self, carry, decoder_segment_ids, decoder_positions, deterministic, model_mode
      ):
        out = self.layers_0(carry, decoder_segment_ids, decoder_positions, deterministic, model_mode)
        out = self.layers_1(out, decoder_segment_ids, decoder_positions, deterministic, model_mode)
        return {k: out[k] for k in carry}, None

    ref_cfg = _future_config(False, load_balance_loss_weight=0.0, routed_bias_update_rate=0.0, shard_mode="auto")
    bs_cfg = _future_config(True, load_balance_loss_weight=0.0, routed_bias_update_rate=0.0, shard_mode="auto")
    mesh = maxtext_utils.get_mesh_from_config(ref_cfg)
    with nn_partitioning.axis_rules(ref_cfg.logical_axis_rules), jax.set_mesh(mesh):
      stack = nnx_scan.create_scanned_layers(
          lambda layer_rngs: _DictBlock(ref_cfg, mesh, rngs=layer_rngs),
          length=2,
          param_scan_axis=ref_cfg.param_scan_axis,
          metadata_axis_name="layers",
          rngs=nnx.Rngs(params=0),
      )
      nnx.pop(stack, nnx.RngState, nnx.RngCount)
      ref_gd, params, state = nnx.split(stack, nnx.Param, ...)

      def _init_bs():
        s = nnx_scan.create_scanned_layers(
            lambda layer_rngs: _DictBlock(bs_cfg, mesh, rngs=layer_rngs),
            length=2,
            param_scan_axis=bs_cfg.param_scan_axis,
            metadata_axis_name="layers",
            rngs=nnx.Rngs(params=0),
        )
        nnx.pop(s, nnx.RngState, nnx.RngCount)
        return s

      bs_gd, _, _ = nnx.split(nnx.eval_shape(_init_bs), nnx.Param, ...)
      x, seg, pos = _future_inputs(ref_cfg, mesh)
      carry0 = {"h": x, "aux_h": x * 0.25, "ext_mask": seg == DECODING_ACTIVE_SEQUENCE_INDICATOR}
      l_args = (seg, pos, True, MODEL_MODE_TRAIN)

      def _run(cfg, graphdef, use_bs: bool):
        def loss_fn(p, h_in):
          c_in = {"h": h_in, "aux_h": carry0["aux_h"], "ext_mask": carry0["ext_mask"]}
          layers = nnx.merge(graphdef, p, state, copy=True)
          if use_bs:
            stages = batch_split_inhomogeneous.sublayer_stages(layers, config=cfg)
            self.assertIsNotNone(stages)
            res = batch_split_inhomogeneous.apply_layers_with_batch_split(
                layers, stages, c_in, *l_args, length=2, mesh=mesh, config=cfg, remat_policy=None
            )
            self.assertIsNotNone(res)
            c_out = res[0]
          else:
            c_out = nnx_scan.apply_scanned_layers(
                layers,
                c_in,
                length=2,
                param_scan_axis=cfg.param_scan_axis,
                apply_fn=lambda lyr, c: lyr(c, *l_args)[0],
                remat=True,
            )
          return jnp.mean(c_out["h"].astype(jnp.float32) ** 2 + c_out["aux_h"].astype(jnp.float32) ** 2)

        return jax.jit(jax.value_and_grad(loss_fn, argnums=(0, 1)))(params, x)

      ref_loss, ref_grads = _run(ref_cfg, ref_gd, False)
      bs_loss, bs_grads = _run(bs_cfg, bs_gd, True)
    self.assertLessEqual(abs(float(bs_loss) - float(ref_loss)) / abs(float(ref_loss)), 1e-5)
    self.assertLessEqual(_max_abs_diff(bs_grads, ref_grads), 5e-5)


class RaggedA2AConfigTest(parameterized.TestCase):
  """Tests generalized batch-split ragged all-to-all config detection, guards, and validation warnings."""

  def _cfg(self, **overrides):
    """Returns a minimal config namespace satisfying batch-split ragged prerequisites."""
    defaults = {
        "sparse_matmul": True,
        "use_ring_of_experts": False,
        "te_moe_block": False,
        "moe_use_fused_gmm3d": False,
        "prefuse_moe_weights": False,
        "moe_unsliced_prefused_wi": False,
        "expert_replicas_per_device": 0,
        "num_moe_emb_chunks": 0,
        "num_moe_token_chunks": 1,
        "moe_combine_bwd_direct_qarray": False,
        "prefetch_fsdp_weights": False,
        "prefetch_fsdp_fp8_weights": False,
        "record_internal_nn_metrics": False,
        "dropout_rate": 0.0,
        "use_random_routing": False,
        "moe_dropless_fallback": None,
        "log_required_ragged_buffer_factor": False,
        "moe_log_max_load_ratio": False,
        "log_moe_dropped_frac": False,
        "decoder_block": DecoderBlockType.DEEPSEEK,
        "moe_tc_ragged_3d_dispatch": False,
        "use_te_grouped_gemm": False,
    }
    defaults.update(overrides)
    return types.SimpleNamespace(**defaults)

  @parameterized.named_parameters(
      ("ragged_default", True, False, None, True),
      ("ragged_flag_off", True, False, False, True),
      ("ragged_flag_on", True, False, True, True),
      ("roe", True, True, True, False),
      ("dense_matmul", False, False, True, False),
      ("dense_roe", False, True, True, False),
  )
  def test_uses_ragged_a2a(self, sparse_matmul, use_ring_of_experts, enable_batch_split, expected):
    kwargs = {"sparse_matmul": sparse_matmul, "use_ring_of_experts": use_ring_of_experts}
    if enable_batch_split is not None:
      kwargs["enable_batch_split"] = enable_batch_split
    self.assertEqual(bsa.uses_ragged_a2a(types.SimpleNamespace(**kwargs)), expected)

  def test_uses_ragged_a2a_missing_or_none(self):
    self.assertFalse(bsa.uses_ragged_a2a(None))
    self.assertFalse(bsa.uses_ragged_a2a(types.SimpleNamespace()))

  def test_unsupported_config_reasons_ragged_mode(self):
    # Ragged all-to-all (use_ring_of_experts=False) and use_te_grouped_gemm=True are both allowed.
    cfg_ok = self._cfg(use_ring_of_experts=False, use_te_grouped_gemm=True)
    self.assertEqual(bsa.unsupported_config_reasons(cfg_ok), [])
    bsa.check_config(cfg_ok)

    # Llama4 and 3D TC dispatch are blocked only in ragged mode, not in RoE mode.
    for block in (DecoderBlockType.LLAMA4, "llama4", "LLAMA4"):
      cfg_llama4 = self._cfg(use_ring_of_experts=False, decoder_block=block)
      self.assertIn("decoder_block!='llama4'", bsa.unsupported_config_reasons(cfg_llama4))
      with self.assertRaises(bsa.AutoFallback):
        bsa.check_config(cfg_llama4)
      self.assertEqual(bsa.unsupported_config_reasons(self._cfg(use_ring_of_experts=True, decoder_block=block)), [])

    cfg_3d = self._cfg(use_ring_of_experts=False, moe_tc_ragged_3d_dispatch=True)
    self.assertIn("moe_tc_ragged_3d_dispatch=False", bsa.unsupported_config_reasons(cfg_3d))
    with self.assertRaises(bsa.AutoFallback):
      bsa.check_config(cfg_3d)
    self.assertEqual(
        bsa.unsupported_config_reasons(self._cfg(use_ring_of_experts=True, moe_tc_ragged_3d_dispatch=True)), []
    )

    # Ragged-only guards do not fire when sparse_matmul=False.
    reasons_dense = bsa.unsupported_config_reasons(
        self._cfg(sparse_matmul=False, use_ring_of_experts=False, decoder_block=DecoderBlockType.LLAMA4)
    )
    self.assertEqual(reasons_dense, ["sparse_matmul=True"])

    # In-layer dropless fallback remains blocked in ragged mode.
    self.assertIn(
        "moe_dropless_fallback!='layer'",
        bsa.unsupported_config_reasons(self._cfg(use_ring_of_experts=False, moe_dropless_fallback="layer")),
    )

  def _validate_warnings(self, **overrides) -> list[str]:
    """Runs `_validate_batch_split` on a mock config namespace and returns emitted warning strings."""
    defaults = {
        "enable_batch_split": True,
        "scan_layers": True,
        "use_batch_split_schedule": False,
        "use_lineage": False,
        "num_experts": 4,
        "num_experts_per_tok": 2,
        "use_ring_of_experts": False,
        "sparse_matmul": True,
        "ragged_buffer_factor": -1.0,
        "ici_expert_parallelism": 2,
        "dcn_expert_parallelism": 1,
        "ici_pipeline_parallelism": 1,
        "dcn_pipeline_parallelism": 1,
        "prefetch_fsdp_weights": False,
        "prefetch_fsdp_fp8_weights": False,
    }
    defaults.update(overrides)
    with mock.patch.object(max_logging, "warning") as warn:
      config_types._validate_batch_split(types.SimpleNamespace(**defaults))  # pylint: disable=protected-access
    return [str(c.args[0]) for c in warn.call_args_list]

  def test_validate_batch_split_ragged_dropless_warning(self):
    # Dropless ragged mode (rbf <= 0) with EP > 1 emits the min(EP, E/k)x warning, never the old RoE warning.
    warns = self._validate_warnings(ragged_buffer_factor=-1.0, ici_expert_parallelism=2)
    self.assertFalse(any("use_ring_of_experts=True" in w for w in warns))
    self.assertTrue(any("min(EP, E/k)x=2x" in w for w in warns), f"Unexpected warnings: {warns}")

    warns_0 = self._validate_warnings(
        ragged_buffer_factor=0.0, ici_expert_parallelism=64, num_experts=256, num_experts_per_tok=8
    )
    self.assertTrue(any("min(EP, E/k)x=32x" in w for w in warns_0), f"Unexpected warnings: {warns_0}")

    # Auto EP (-1) resolves against target device count when mesh metadata is present.
    warns_auto_ep = self._validate_warnings(
        ici_expert_parallelism=-1,
        ici_fsdp_parallelism=2,
        ici_data_parallelism=1,
        mesh_axes=["data", "fsdp", "expert"],
        num_target_devices=8,
        num_slices=1,
    )
    self.assertTrue(any("min(EP, E/k)x=2x" in w for w in warns_auto_ep), f"Unexpected warnings: {warns_auto_ep}")

    # Suppressed when buffer is bounded, EP == 1, RoE is on, sparse_matmul is off, or model is dense.
    self.assertEqual(self._validate_warnings(ragged_buffer_factor=1.5), [])
    self.assertEqual(self._validate_warnings(ici_expert_parallelism=1, dcn_expert_parallelism=1), [])
    self.assertEqual(self._validate_warnings(use_ring_of_experts=True), [])
    self.assertEqual(self._validate_warnings(sparse_matmul=False), [])
    dense_warns = self._validate_warnings(num_experts=1, ici_expert_parallelism=1)
    self.assertTrue(any("num_experts <= 1" in w for w in dense_warns))
    self.assertFalse(any("min(EP, E/k)" in w for w in dense_warns))

  def test_enable_batch_split_field_description_is_hardware_neutral(self):
    """Checks hardware-neutral enable_batch_split docs and combine wire quantization notes."""
    desc = config_types.MaxTextConfig.model_fields["enable_batch_split"].description
    self.assertIn("ragged all-to-all", desc)
    self.assertNotIn("use_ring_of_experts=True", desc)
    self.assertNotIn("SparseCore", desc)
    self.assertNotIn("TensorCore", desc)
    fwd_desc = config_types.MaxTextConfig.model_fields["moe_quantize_combine_fwd_method"].description
    bwd_desc = config_types.MaxTextConfig.model_fields["moe_quantize_combine_bwd_method"].description
    self.assertIn("enable_batch_split=True", fwd_desc)
    self.assertIn("w * h", fwd_desc)
    self.assertIn("enable_batch_split=True", bwd_desc)
    self.assertIn("g_out", bwd_desc)

  def test_validate_batch_split_te_moe_block_no_warning(self):
    self.assertEqual(self._validate_warnings(te_moe_block=True, ragged_buffer_factor=1.5), [])
    # Dropless ragged-A2A warning is suppressed when te_moe_block=True.
    self.assertEqual(self._validate_warnings(te_moe_block=True, ragged_buffer_factor=-1.0), [])
    self.assertEqual(self._validate_warnings(te_moe_block=False, ragged_buffer_factor=1.5), [])

  def test_te_moe_config_predicates_and_support_guard(self):
    te_cfg = types.SimpleNamespace(
        sparse_matmul=True,
        use_ring_of_experts=False,
        te_moe_block=True,
        prefuse_moe_weights=True,
        moe_unsliced_prefused_wi=False,
        moe_routed_output="remat",
    )
    self.assertTrue(bsa.uses_te_moe(te_cfg))
    self.assertFalse(bsa.uses_ragged_a2a(te_cfg))
    self.assertTrue(bsa.uses_route_residual(te_cfg))
    with mock.patch.object(bsa, "_te_moe_support_reason", return_value=None):
      self.assertEqual(bsa.unsupported_config_reasons(te_cfg), [])
    with mock.patch.object(bsa, "_te_moe_support_reason", return_value="TransformerEngine >= 3.1 EP primitives"):
      self.assertIn("TransformerEngine >= 3.1 EP primitives", bsa.unsupported_config_reasons(te_cfg))
    for bad_loc in ("device", "offload"):
      te_cfg.moe_routed_output = bad_loc
      with mock.patch.object(bsa, "_te_moe_support_reason", return_value=None):
        self.assertIn("moe_routed_output=='remat'", bsa.unsupported_config_reasons(te_cfg))

  def test_auto_plan_te_moe_three_tuple_and_capacity_intermediates(self):
    class _FakeTeRoutedMoE(nnx.Module):
      """Minimal TE RoutedMoE returning 3-tuple capacity+bias aux."""

      def __init__(self, rngs: nnx.Rngs):
        self.w = nnx.Param(jnp.ones((4, 4), jnp.bfloat16))

      def __call__(self, inputs, **_kwargs):  # pylint: disable=arguments-differ
        tr = bsa.active_trace()
        if tr is not None:
          return tr.boundary(self, {"inputs": inputs})
        out = jnp.einsum("bsh,hf->bsf", inputs, self.w[...])
        lb = jnp.asarray(0.0, dtype=inputs.dtype)
        total_recv = jnp.asarray([[inputs.shape[0] * inputs.shape[1]]], dtype=jnp.int32)
        recv_cap = jnp.asarray(64, dtype=jnp.int32)
        bias_upd = jnp.zeros((4,), dtype=jnp.float32)
        return out, lb, (total_recv, recv_cap, bias_upd)

    class _FakeDeepSeekTeLayer(nnx.Module):
      """Minimal decoder layer sowing TE MoE receive-capacity intermediates."""

      def __init__(self, *, illegal_overflow: bool = False, rngs: nnx.Rngs):
        self.illegal_overflow = illegal_overflow
        self.shared_w = nnx.Param(jnp.ones((4, 4), jnp.bfloat16) * 0.5)
        self.routed_experts = _FakeTeRoutedMoE(rngs=rngs)

      def __call__(self, inputs):  # pylint: disable=arguments-differ
        routed, lb, aux = self.routed_experts(inputs)
        shared = jnp.einsum("bsh,hf->bsf", inputs, self.shared_w[...])
        total_recv, recv_cap, bias_upd = aux
        self.sow(nnx.Intermediate, "moe_lb_loss", lb)
        self.sow(nnx.Intermediate, "te_moe_total_recv_tokens", total_recv)
        self.sow(nnx.Intermediate, "te_moe_recv_capacity_per_rank", recv_cap)
        if self.illegal_overflow:
          ov = jnp.any(routed > 0)
        else:
          ov = jnp.any(total_recv > recv_cap)
        self.sow(nnx.Intermediate, "te_moe_capacity_overflow", ov)
        self.sow(nnx.Intermediate, "moe_bias_updates", bias_upd)
        return inputs + (routed + shared)

    cfg = types.SimpleNamespace(dtype=jnp.bfloat16, te_moe_block=True, sparse_matmul=True, use_ring_of_experts=False)
    x = jnp.ones((2, 4, 4), jnp.bfloat16)
    with mock.patch.object(bsa, "_is_routed_moe", side_effect=lambda m: isinstance(m, _FakeTeRoutedMoE)):
      layer = _FakeDeepSeekTeLayer(rngs=nnx.Rngs(0))
      gd, w, s = nnx.split(layer, nnx.Param, ...)
      unit = bsa.AutoUnit("fake_te_dsv3", cfg, engine="homogeneous")
      plan = unit.plan(lambda w_, s_: nnx.merge(gd, w_, s_), lambda l, x_, _da, _dk: l(x_), x, w, s, (), ())
      self.assertTrue(plan.additive)
      self.assertEqual(plan.s_mode, "engine")
      self.assertTrue(plan.sows_lb)
      self.assertTrue(plan.sows_bias)
      self.assertTrue(plan.sows_te_moe_capacity)

      bad_layer = _FakeDeepSeekTeLayer(illegal_overflow=True, rngs=nnx.Rngs(1))
      gd_b, w_b, s_b = nnx.split(bad_layer, nnx.Param, ...)
      bad_unit = bsa.AutoUnit("fake_te_bad", cfg, engine="homogeneous")
      with self.assertRaises(bsa.AutoFallback) as cm:
        bad_unit.plan(lambda w_, s_: nnx.merge(gd_b, w_, s_), lambda l, x_, _da, _dk: l(x_), x, w_b, s_b, (), ())
      self.assertEqual(cm.exception.code, "aux_transformed")

  # PR coverage: `test_validate_batch_split_te_moe_block_no_warning` and existing `RaggedA2AConfigTest`.
  @pytest.mark.scheduled_only
  def test_gpu_rejects_tc_ragged_sort_and_sparse_core_pinning(self):
    for hw in ("gpu", "gpu_multiprocess"):
      with self.subTest(flag="moe_tc_ragged_sort", hardware=hw):
        with self.assertRaisesRegex(ValueError, "moe_tc_ragged_sort=True is not supported on GPU"):
          pyconfig.initialize(
              [None, get_test_config_path()],
              run_name="gpu_tc_sort_reject",
              enable_checkpointing=False,
              skip_jax_distributed_system=True,
              hardware=hw,
              ici_expert_parallelism=2,
              num_experts=4,
              base_mlp_dim=64,
              base_moe_mlp_dim=64,
              sparse_matmul=True,
              use_ring_of_experts=True,
              use_ragged_sort=True,
              ragged_buffer_factor=1.5,
              moe_tc_ragged_sort=True,
          )
      for flag in (
          "moe_pin_sparse_core_all_gathers",
          "moe_pin_sparse_core_ep_all_gathers",
          "moe_pin_sparse_core_fsdp_all_gathers",
          "moe_pin_sparse_core_fsdp_all_gathers_fwd_only",
      ):
        with self.subTest(flag=flag, hardware=hw):
          with self.assertRaisesRegex(ValueError, "not supported on GPU"):
            pyconfig.initialize(
                [None, get_test_config_path()],
                run_name="gpu_sc_pin_reject",
                enable_checkpointing=False,
                skip_jax_distributed_system=True,
                hardware=hw,
                **{flag: True},
            )
    # TPU config initialization still accepts both, and standalone MoEGeneral without `hardware` still constructs.
    cfg_tpu = pyconfig.initialize(
        [None, get_test_config_path()],
        run_name="tpu_tc_sort_and_sc_pin_ok",
        enable_checkpointing=False,
        skip_jax_distributed_system=True,
        hardware="tpu",
        ici_expert_parallelism=2,
        num_experts=4,
        base_mlp_dim=64,
        base_moe_mlp_dim=64,
        sparse_matmul=True,
        use_ring_of_experts=True,
        use_ragged_sort=True,
        ragged_buffer_factor=1.5,
        moe_tc_ragged_sort=True,
        moe_pin_sparse_core_ep_all_gathers=True,
    )
    self.assertTrue(cfg_tpu.moe_tc_ragged_sort)
    self.assertTrue(cfg_tpu.moe_pin_sparse_core_ep_all_gathers)
    self.assertFalse(config_types.MoEGeneral().moe_pin_sparse_core_all_gathers)


if __name__ == "__main__":
  absltest.main()
