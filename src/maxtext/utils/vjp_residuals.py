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

"""Helpers for stripping input/weight/state passthrough leaves from `jax.vjp` residuals.

When differentiating a checkpointed stage or layer `jax.vjp(jax.checkpoint(fn, policy=...), y, w)`,
JAX's returned `vjp_fn` closure captures every leaf needed by the backward pass—including unchanged
passthrough references to the layer input `y`, weights `w`, layer state, and auxiliary arguments.
Storing raw `vjp_fn` pytrees across pipeline ring buffers or layer stacks would therefore duplicate
full stage weights in memory.

`_vjp_residual_layout` traces `jax.vjp` abstractly once to classify each residual leaf by origin,
`_split_residuals` extracts only the true policy-saved activation residuals (`src is None`), and
`_rebuild_vjp` reconstructs `vjp_fn` in the backward pass from those saved activations plus the
inputs/weights/state already at hand.
"""

import collections

import jax
import jax.numpy as jnp

# Primitives that pass their (single) operand through unchanged. A remat residual produced only by a
# chain of these from a layer input (e.g. `checkpoint_name(inputs, "decoder_layer_input")`) is that
# input, so it is resupplied in the backward pass instead of being saved a second time.
_PASSTHROUGH_PRIMITIVES = frozenset(
    {"name", "copy", "copy_p", "convert_element_type", "sharding_constraint", "reshard", "mesh_cast"}
)


class _ResidualLayout(collections.namedtuple("_ResidualLayout", ["treedef", "src", "saved_avals"])):
  """Where each residual leaf of `jax.vjp(remat(layer), y, w)` comes from.

  `src[i]` is `("y",)`, `("w", j)`, `("s", j)` or `("c", j)` when residual leaf `i` is the layer
  input, the j-th gathered weight leaf, the j-th layer-state leaf or the j-th layer-argument leaf
  (all of which the backward pass has at hand), and None when it is an activation saved by the
  remat policy. Only the None leaves are carried from the forward to the backward pass.
  """


def _is_literal(v):
  """Whether a jaxpr atom is a Literal (constant) rather than a Var.

  Only Literals carry a `val`. The Literal type itself is only public under `jax.extend.core`, which
  is not a dependency available to every MaxText build.
  """
  return hasattr(v, "val")


def _is_passthrough(eqn):
  """Whether a jaxpr equation returns its single operand unchanged (see `_PASSTHROUGH_PRIMITIVES`).

  `reduce_precision` to the operand's own precision is an identity that remat inserts around
  saved values, so it counts as a passthrough too.
  """
  if len(eqn.invars) != 1 or len(eqn.outvars) != 1:
    return False
  name = eqn.primitive.name
  if name in _PASSTHROUGH_PRIMITIVES:
    return True
  if name == "reduce_precision":
    dtype = eqn.invars[0].aval.dtype
    if not jnp.issubdtype(dtype, jnp.floating):
      return False
    finfo = jnp.finfo(dtype)
    return eqn.params.get("exponent_bits") == finfo.nexp and eqn.params.get("mantissa_bits") == finfo.nmant
  return False


def _vjp_residual_layout(f, y, w, layer_state=(), consts=()):
  """Traces `jax.vjp(f, y, w)` abstractly and classifies its residual leaves (see `_ResidualLayout`)."""
  w_leaves = jax.tree_util.tree_leaves(w)
  s_leaves = jax.tree_util.tree_leaves(layer_state)
  c_leaves = jax.tree_util.tree_leaves(consts)
  treedef_box = []

  def residual_leaves(y, w_leaves, s_leaves, c_leaves):
    w_ = jax.tree_util.tree_unflatten(jax.tree_util.tree_structure(w), w_leaves)
    s_ = jax.tree_util.tree_unflatten(jax.tree_util.tree_structure(layer_state), s_leaves)
    c_ = jax.tree_util.tree_unflatten(jax.tree_util.tree_structure(consts), c_leaves)
    _, vjp_fn = jax.vjp(lambda y_, w2: f(y_, w2, s_, c_), y, w_)
    leaves, treedef = jax.tree_util.tree_flatten(vjp_fn)
    treedef_box.append(treedef)
    return leaves

  closed = jax.make_jaxpr(residual_leaves)(y, w_leaves, s_leaves, c_leaves)
  jaxpr = closed.jaxpr
  origin = {}
  for i, v in enumerate(jaxpr.invars):
    if i == 0:
      origin[v] = ("y",)
    elif i <= len(w_leaves):
      origin[v] = ("w", i - 1)
    elif i <= len(w_leaves) + len(s_leaves):
      origin[v] = ("s", i - 1 - len(w_leaves))
    else:
      origin[v] = ("c", i - 1 - len(w_leaves) - len(s_leaves))
  for eqn in jaxpr.eqns:
    if _is_passthrough(eqn):
      src_var, out_var = eqn.invars[0], eqn.outvars[0]
      if (
          not _is_literal(src_var)
          and src_var in origin
          and src_var.aval.shape == out_var.aval.shape
          and src_var.aval.dtype == out_var.aval.dtype
      ):
        origin[out_var] = origin[src_var]

  src, saved_avals = [], []
  for v in jaxpr.outvars:
    s = None if _is_literal(v) else origin.get(v)
    src.append(s)
    if s is None:
      saved_avals.append(v.aval)
  return _ResidualLayout(treedef_box[0], tuple(src), tuple(saved_avals))


def _split_residuals(vjp_fn, layout):
  """The residual leaves of `vjp_fn` that the remat policy saves (layout src None)."""
  leaves = jax.tree_util.tree_leaves(vjp_fn)
  assert len(leaves) == len(layout.src), (len(leaves), len(layout.src))
  return tuple(leaf for leaf, s in zip(leaves, layout.src) if s is None)


def _rebuild_vjp(layout, saved, y, w, layer_state=(), consts=()):
  """Reassembles the vjp function from the saved residuals and the inputs available in the backward."""
  groups = {
      "y": [y],
      "w": jax.tree_util.tree_leaves(w),
      "s": jax.tree_util.tree_leaves(layer_state),
      "c": jax.tree_util.tree_leaves(consts),
  }
  saved_iter = iter(saved)
  leaves = [next(saved_iter) if s is None else groups[s[0]][s[1] if len(s) > 1 else 0] for s in layout.src]
  return jax.tree_util.tree_unflatten(layout.treedef, leaves)


# Public aliases for external callers (e.g. V-schedule pipeline stages).
ResidualLayout = _ResidualLayout
vjp_residual_layout = _vjp_residual_layout
split_residuals = _split_residuals
rebuild_vjp = _rebuild_vjp

__all__ = [
    "ResidualLayout",
    "_PASSTHROUGH_PRIMITIVES",
    "_ResidualLayout",
    "_rebuild_vjp",
    "_split_residuals",
    "_vjp_residual_layout",
    "rebuild_vjp",
    "split_residuals",
    "vjp_residual_layout",
]
