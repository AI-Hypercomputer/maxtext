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

"""FSDP weight prefetching, one sub-layer at a time, for inhomogeneous scanned blocks (e.g. Qwen3.5).

`fsdp_prefetch` prefetches whole scan steps. When one scan step is a block of sub-layers with
different parameter structures (e.g. Qwen3.5's mix of Gated DeltaNet and global attention layers),
that gathers a whole block's weights at once. A block that defines `prefetch_sublayer_names()` is
instead prefetched one sub-layer at a time here: the all-gather of sub-layer j+1 overlaps sub-layer
j, across block boundaries, in both passes, and each sub-layer runs in a while-loop nested in the
block scan, as in the block's regular nested scan. The gathers, reduce-scatters and remat policy
handling are shared with `fsdp_prefetch`.

See `_custom_vjp_nested_prefetch_pipeline` for the design.
"""

# pylint: disable=protected-access

import functools

from flax import nnx
import jax
from jax.experimental import xla_metadata
import jax.numpy as jnp
from maxtext.layers import fsdp_prefetch
from maxtext.utils import max_logging


def _index_at(tree, idx):
  """Layer `idx` (a traced index) of a layer-stacked pytree."""
  return jax.tree.map(lambda x: jax.lax.dynamic_index_in_dim(x, idx, axis=0, keepdims=False), tree)


_SKIP_TRIP_COUNT_ONE = {"skip-simplify-while-loops_trip-count-one": "true"}


def _sublayer_scan(body, carry, xs, reverse=False, unroll=1):
  """`jax.lax.scan` over sub-layers that XLA keeps as a while-loop, even with a single trip.

  Each sub-layer run is its own while-loop nested in the block scan, as in the regular nested scan
  of the block (see `Qwen3NextScannableBlock`). The loop boundary keeps a prefetched all-gather
  inside the sub-layer that issues it: XLA cannot finish it early, ahead of that sub-layer's compute.

  With `unroll=2`, each loop trip runs two consecutive steps; an odd remaining step runs in its own
  single-trip loop after them. Unlike `jax.lax.scan(..., unroll=2)`, this keeps a while-loop when
  there is a single 2-step trip, which `jax.lax.scan` would unroll into the parent computation.
  """
  with xla_metadata.set_xla_metadata(**_SKIP_TRIP_COUNT_ONE):
    if unroll == 1:
      return jax.lax.scan(body, carry, xs, reverse=reverse)
    if unroll != 2:
      raise ValueError(f"unroll must be 1 or 2, got {unroll}.")
    length = jax.tree_util.tree_leaves(xs)[0].shape[0]
    trips, rem = divmod(length, 2)
    # Steps run in index order, or in reverse index order with `reverse`; the odd step runs last.
    split = rem if reverse else 2 * trips
    head = jax.tree.map(lambda x: x[:split], xs)
    rest = jax.tree.map(lambda x: x[split:], xs)
    xs_paired, xs_odd = (rest, head) if reverse else (head, rest)

    def two_steps(carry, xs2):
      first, second = (1, 0) if reverse else (0, 1)
      carry, y_a = body(carry, jax.tree.map(lambda x: x[first], xs2))
      carry, y_b = body(carry, jax.tree.map(lambda x: x[second], xs2))
      ys2 = (y_b, y_a) if reverse else (y_a, y_b)
      return carry, jax.tree.map(lambda a, b: jnp.stack((a, b)), *ys2)

    xs_paired = jax.tree.map(lambda x: x.reshape(trips, 2, *x.shape[1:]), xs_paired)
    carry, ys = jax.lax.scan(two_steps, carry, xs_paired, reverse=reverse)
    ys = jax.tree.map(lambda y: y.reshape(2 * trips, *y.shape[2:]), ys)
    if rem:
      carry, ys_odd = jax.lax.scan(body, carry, xs_odd, reverse=reverse)
      ys = _concat0(ys_odd, ys) if reverse else _concat0(ys, ys_odd)
    return carry, ys


def _concat0(*trees):
  """Concatenates layer-stacked pytrees along the leading axis."""
  return jax.tree.map(lambda *xs: jnp.concatenate(xs, axis=0), *trees)


def _setup_groups(graphdefs, params_leaves, state_leaves, diff_args_leaves, diff_kwargs_leaves, ctxs):
  """`_prefetch_setup` for each sub-layer group; returns per-group tuples (gather_fn, rs_fn, ...).

  Group params/state leaves are stacked `[length, n, ...]`; the setup sees sub-layer 0's
  `[length, ...]` slice, which has the per-sub-layer shardings.
  """
  setups = [
      fsdp_prefetch._prefetch_setup(
          g, tuple(x[:, 0] for x in p), tuple(x[:, 0] for x in s), diff_args_leaves, diff_kwargs_leaves, ctx
      )
      for g, p, s, ctx in zip(graphdefs, params_leaves, state_leaves, ctxs)
  ]
  _, _, gather, rs_fns, layout_fns, fwd_layers, layer_vjp_fns = zip(*setups)
  params = [jax.tree_util.tree_unflatten(ctx.params_treedef, p) for p, ctx in zip(params_leaves, ctxs)]
  state = [jax.tree_util.tree_unflatten(ctx.state_treedef, s) for s, ctx in zip(state_leaves, ctxs)]
  return params, state, gather, rs_fns, layout_fns, fwd_layers, layer_vjp_fns


@functools.partial(jax.custom_vjp, nondiff_argnums=(0, 6, 7, 8))
def _custom_vjp_nested_prefetch_pipeline(
    graphdefs, x_in, params_leaves, state_leaves, diff_args_leaves, diff_kwargs_leaves, length, ctxs, sizes
):
  """Runs `length` scanned blocks of sub-layer groups with per-sub-layer prefetching and nested scans.

  Used for inhomogeneous stacks (e.g. Qwen3.5), where one scan step is a block of sub-layers with
  different parameter structures. A block is a sequence of groups; group `i` has `sizes[i]`
  consecutive sub-layers of one structure (e.g. Qwen3.5: 3 Gated DeltaNet layers, then 1 global
  attention layer). The pipeline walks the flat sequence of sub-layers:

  Forward (sub-layer j):   AG(j+1) || compute(j), where AG(j+1) of the last sub-layer of a block is
                           sub-layer 0 of the next block.
  Backward (sub-layer j):  AG(j-1) || [recompute(j) + vjp(j)], then reduce-scatter dW(j).

  Each pass is a scan over the blocks whose body runs every sub-layer in a while-loop nested in it
  (see `_sublayer_scan`). Within a group of n sub-layers, the n-1 that prefetch a sub-layer of the
  same group (the first n-1 forward, the last n-1 backward) share one scan; the remaining one
  prefetches a sub-layer of another structure and runs in its own single-trip loop. Qwen3.5 forward:
  [GDN 0, GDN 1] -> [GDN 2] -> [attention]; backward: [attention] -> [GDN 2, GDN 1] -> [GDN 0].

  Group `i` has its own graphdef, `params_leaves[i]` and `state_leaves[i]`, each stacked
  `[length, sizes[i], ...]`. The forward pass holds at most two sub-layers of gathered weights and
  the backward pass at most three, as in `fsdp_prefetch._custom_vjp_prefetch_pipeline`. All
  sub-layer gathers but the first stay inside the block loop; the cost is one unused gather of a
  sub-layer at the end of each pass.
  """
  out, _ = _custom_vjp_nested_prefetch_pipeline_fwd(
      graphdefs, x_in, params_leaves, state_leaves, diff_args_leaves, diff_kwargs_leaves, length, ctxs, sizes
  )
  return out


def _custom_vjp_nested_prefetch_pipeline_fwd(
    graphdefs, x_in, params_leaves, state_leaves, diff_args_leaves, diff_kwargs_leaves, length, ctxs, sizes
):
  """Forward pass of `_custom_vjp_nested_prefetch_pipeline`: one scan step per block."""
  num_groups = len(graphdefs)
  offload_ys = bool(ctxs and ctxs[0].offload_layer_inputs)
  params, state, gather, _, layout_fns, fwd_layers, _ = _setup_groups(
      graphdefs, params_leaves, state_leaves, diff_args_leaves, diff_kwargs_leaves, ctxs
  )
  layouts = {}

  def fwd(i, y, w, layer_state):
    if i not in layouts:
      layouts[i] = layout_fns[i](y, w, layer_state)
    return fwd_layers[i](y, w, layer_state, layouts[i])

  def body(carry, xs):
    y, w, ys_buf = carry  # `w` is this block's gathered sub-layer 0.
    b, b_state, b_params = xs  # Group i's leaves are `[sizes[i], ...]`.
    ys, saved = [], []
    for i in range(num_groups):
      n = sizes[i]
      ys_buf_i = ys_buf[i] if offload_ys else None
      if i + 1 < num_groups:
        nxt_first, gather_nxt = fsdp_prefetch._slice_at(b_params[i + 1], 0), gather[i + 1]
      else:
        # The last block prefetches block 0's sub-layer 0, which is unused: every gather then stays
        # in the block loop instead of a peeled epilogue in the parent computation.
        nxt_first = fsdp_prefetch._slice_at(_index_at(params[0], (b + 1) % length), 0)
        gather_nxt = gather[0]
      parts_y, parts_saved = [], []
      if n >= 2:
        # With >= 2 same-group steps, unroll by 2 so the loop body alternates between two
        # gathered-weight buffers, as in `fsdp_prefetch._custom_vjp_prefetch_pipeline`: AG(j+2)
        # then reuses W(j)'s buffer, which is the loop-carry buffer, instead of a fresh buffer
        # that XLA copies into the carry at the end of every step.
        ordered = n - 1 >= 2

        def same_group(carry, k, i=i, n=n, p=b_params[i], s=b_state[i], ordered=ordered):
          y, w, ys_buf_i = carry
          p_next = _index_at(p, k + 1)
          if ordered:
            # In the 2nd unrolled step, waits for the 1st step's sub-layer so W(j-1) is dead
            # before AG(j+1) starts and AG(j+1) can reuse W(j-1)'s buffer.
            y, p_next = jax.lax.optimization_barrier((y, p_next))
          w_next = gather[i](p_next)  # AG(j+1) || sub-layer j.
          y_out, saved_k = fwd(i, y, w, _index_at(s, k))
          if offload_ys:
            ys_buf_i = fsdp_prefetch._host_stack_write(ys_buf_i, y, b * n + k)
            return (y_out, w_next, ys_buf_i), (None, saved_k)
          return (y_out, w_next, ys_buf_i), (y, saved_k)

        (y, w, ys_buf_i), (ys_k, saved_k) = _sublayer_scan(
            same_group, (y, w, ys_buf_i), jnp.arange(n - 1), unroll=2 if ordered else 1
        )
        if not offload_ys:
          parts_y.append(ys_k)
        parts_saved.append(saved_k)

      def last(carry, xs_last, i=i, n=n, gather_nxt=gather_nxt):
        y, w, ys_buf_i = carry
        layer_state, nxt = xs_last
        w_next = gather_nxt(nxt)  # AG(j+1) || sub-layer j, where sub-layer j+1 is of another group.
        y_out, saved_last = fwd(i, y, w, layer_state)
        if offload_ys:
          ys_buf_i = fsdp_prefetch._host_stack_write(ys_buf_i, y, b * n + (n - 1))
        return (y_out, w, ys_buf_i), (w_next, saved_last)

      # The last sub-layer's state and next params ride in xs, so XLA cannot hoist them as loop invariants.
      last_xs = fsdp_prefetch._expand0((fsdp_prefetch._slice_at(b_state[i], n - 1), nxt_first))
      y_last_in = y
      (y, _, ys_buf_i), (w_next, saved_last) = _sublayer_scan(last, (y, w, ys_buf_i), last_xs)
      w = fsdp_prefetch._slice_at(w_next, 0)
      if offload_ys:
        ys_buf = ys_buf[:i] + (ys_buf_i,) + ys_buf[i + 1 :]
      else:
        parts_y.append(fsdp_prefetch._expand0(y_last_in))
        ys.append(_concat0(*parts_y))
      parts_saved.append(saved_last)
      saved.append(_concat0(*parts_saved))
    return (y, w, ys_buf), (tuple(ys), tuple(saved))

  w = gather[0](fsdp_prefetch._slice_at(fsdp_prefetch._slice_at(params[0], 0), 0))
  ys_buf = tuple(fsdp_prefetch._host_stack_buffer(x_in, length * n) for n in sizes) if offload_ys else ()
  xs = (jnp.arange(length), tuple(state), tuple(params))
  (y, _, ys_buf), (ys, saved) = jax.lax.scan(body, (x_in, w, ys_buf), xs)
  if offload_ys:
    ys = ys_buf
  residuals = (ys, saved, params_leaves, state_leaves, diff_args_leaves, diff_kwargs_leaves)
  return (y, state_leaves), residuals


def _custom_vjp_nested_prefetch_pipeline_bwd(graphdefs, length, ctxs, sizes, res, g_out):
  """Backward pass of `_custom_vjp_nested_prefetch_pipeline`: one reverse scan step per block."""
  if ctxs[0].defer_grad_reduce_scatter:
    return _nested_prefetch_pipeline_bwd_deferred(graphdefs, length, ctxs, sizes, res, g_out)
  ys, saved, params_leaves, state_leaves, d_args, d_kwargs = res
  g, _ = g_out  # Non-parameter layer state is not differentiated.
  num_groups = len(graphdefs)
  offload_ys = bool(ctxs and ctxs[0].offload_layer_inputs)
  params, state, gather, rs_fns, layout_fns, _, layer_vjp_fns = _setup_groups(
      graphdefs, params_leaves, state_leaves, d_args, d_kwargs, ctxs
  )
  # Tie `params` (and the initial offloaded-input index) to `g` so XLA cannot CSE the backward
  # all-gathers with the forward ones or hoist backward weight slices / H2D reads before forward.
  if offload_ys:
    y_init_idx = jnp.asarray(length * sizes[-1] - 1, jnp.int32)
    g, params, y_init_idx = jax.lax.optimization_barrier((g, tuple(params), y_init_idx))
  else:
    y_init_idx = None
    g, params = jax.lax.optimization_barrier((g, tuple(params)))
  layouts = {}

  def bwd(i, y, w, layer_state, g, saved_k):
    if i not in layouts:
      layouts[i] = layout_fns[i](y, w, layer_state)
    g, dw = layer_vjp_fns[i](y, w, layer_state, g, saved_k, layouts[i])
    return g, jax.tree.map(lambda d, p: d.astype(p.dtype), rs_fns[i](dw), params[i])

  def body(carry, xs):
    g, w, y_cur = carry  # `w`: this block's gathered last sub-layer; `y_cur`: its prefetched offloaded input.
    b, b_ys, b_saved, b_state, b_params = xs  # Group i's leaves are `[sizes[i], ...]`.
    dws = [None] * num_groups
    for i in reversed(range(num_groups)):
      n = sizes[i]
      if i > 0:
        prv_last, gather_prv = fsdp_prefetch._slice_at(b_params[i - 1], sizes[i - 1] - 1), gather[i - 1]
        ys_prv = ys[i - 1] if offload_ys else None
        y_prv_idx = b * sizes[i - 1] + (sizes[i - 1] - 1) if offload_ys else None
      else:
        # Block 0 prefetches the last block's last sub-layer, which is unused (see the forward pass).
        prv_last = fsdp_prefetch._slice_at(_index_at(params[-1], (b - 1) % length), sizes[-1] - 1)
        gather_prv = gather[-1]
        ys_prv = ys[-1] if offload_ys else None
        y_prv_idx = ((b - 1) % length) * sizes[-1] + (sizes[-1] - 1) if offload_ys else None
      d_rest = None
      if n >= 2:
        # Unrolled by 2 with >= 2 same-group steps so AG(j-1) reuses the loop-carry buffer (see
        # the forward pass).
        ordered = n - 1 >= 2
        y_group = None if offload_ys else b_ys[i]

        def same_group(carry, k, i=i, n=n, p=b_params[i], s=b_state[i], y_=y_group, sv=b_saved[i], ordered=ordered):
          g, w, y_carry = carry
          p_prev, saved_k = _index_at(p, k - 1), _index_at(sv, k)
          y_k = y_carry if offload_ys else _index_at(y_, k)
          y_prev_idx = b * n + (k - 1) if offload_ys else None
          if ordered:
            # In the 2nd unrolled step, waits for the 1st step's g (barrier-tied to its dW) so
            # W(j+1) and dW(j+1) are dead before AG(j-1) and recompute(j) start.
            g, y_k, saved_k, p_prev, y_prev_idx = jax.lax.optimization_barrier((g, y_k, saved_k, p_prev, y_prev_idx))
          # Prefetch sub-layer (j-1)'s offloaded input concurrently with bwd(j) (H2D(j-1) || bwd(j)).
          y_prev = fsdp_prefetch._host_stack_read(ys[i], y_prev_idx) if offload_ys else None
          w_prev = gather[i](p_prev)  # AG(j-1) || bwd(j).
          g, dw = bwd(i, y_k, w, _index_at(s, k), g, saved_k)
          if ordered:
            g, dw = jax.lax.optimization_barrier((g, dw))
          return (g, w_prev, y_prev), dw

        # Iterates k = n-1 .. 1; outputs are stacked in k order.
        (g, w, y_cur), d_rest = _sublayer_scan(
            same_group, (g, w, y_cur), jnp.arange(1, n), reverse=True, unroll=2 if ordered else 1
        )

      def first(carry, xs_first, i=i, gather_prv=gather_prv, ys_prv_step=ys_prv):
        g, w, y_carry = carry
        y0, y_prv_k, saved0, layer_state, prv = xs_first
        if offload_ys:
          y0 = y_carry
          y_prev = fsdp_prefetch._host_stack_read(ys_prv_step, y_prv_k)  # H2D(j-1) || bwd(j).
        else:
          y_prev = None
        w_prev = gather_prv(prv)  # AG(j-1) || bwd(j), where sub-layer j-1 is of another group.
        g, dw = bwd(i, y0, w, layer_state, g, saved0)
        return (g, w, y_prev), (w_prev, dw)

      # The first sub-layer's inputs ride in xs, so XLA cannot hoist its recompute as a loop invariant.
      y0_arg = None if offload_ys else fsdp_prefetch._slice_at(b_ys[i], 0)
      first_xs = fsdp_prefetch._expand0(
          (y0_arg, y_prv_idx) + tuple(fsdp_prefetch._slice_at(t, 0) for t in (b_saved[i], b_state[i])) + (prv_last,)
      )
      (g, _, y_cur), (w_prev, dw0) = _sublayer_scan(first, (g, w, y_cur), first_xs)
      w = fsdp_prefetch._slice_at(w_prev, 0)
      dws[i] = dw0 if d_rest is None else _concat0(dw0, d_rest)
    return (g, w, y_cur), tuple(dws)

  w = gather[-1](fsdp_prefetch._slice_at(fsdp_prefetch._slice_at(params[-1], length - 1), sizes[-1] - 1))
  y_init = fsdp_prefetch._host_stack_read(ys[-1], y_init_idx) if offload_ys else None
  ys_xs = () if offload_ys else ys
  xs = (jnp.arange(length), ys_xs, saved, tuple(state), tuple(params))
  (g, _, _), d_params = jax.lax.scan(body, (g, w, y_init), xs, reverse=True)

  # `d_params[i]` holds group i's grads stacked `[length, sizes[i], ...]`.
  params_bar_leaves = tuple(tuple(jax.tree_util.tree_leaves(d)) for d in d_params)
  diff_args_bar_leaves = tuple(jnp.zeros_like(x) for x in d_args)
  diff_kwargs_bar_leaves = tuple(jnp.zeros_like(x) for x in d_kwargs)
  return g, params_bar_leaves, None, diff_args_bar_leaves, diff_kwargs_bar_leaves


def _update_at(a, d, b, k):
  """Writes one sub-layer's array `d` into row (block `b`, sub-layer `k`) of a `[length, n, ...]` array."""
  return jax.lax.dynamic_update_slice(a, d[None, None].astype(a.dtype), (b, k) + (0,) * d.ndim)


def _nested_prefetch_pipeline_bwd_deferred(graphdefs, length, ctxs, sizes, res, g_out):
  """Backward pass with each sub-layer's tagged dW reduce-scatters deferred to the next backward step.

  As in `fsdp_prefetch._custom_vjp_prefetch_pipeline_bwd` with `defer_grad_reduce_scatter`, the
  weight gradients of sub-layer j that get a deferred reduce-scatter are carried
  unreduced into the step of sub-layer j-1, which issues it before its own all-gather, so it completes
  with that all-gather and overlaps that sub-layer's recompute and vjp. A reduce-scatter must complete
  within the while-loop that issues it, so it is issued in the loop that runs sub-layer j-1:

    Group of n sub-layers (backward): [entry: n-1] -> [same group: n-2 .. 1] -> [exit: 0]

  The entry step defers the reduce-scatter of the previous group's (or the next block's) exit step,
  whose dW has another structure, so it runs in its own single-trip loop (unlike the plain backward
  pass, where it shares the same-group scan). The unreduced dW rides in the loop carries (or in the xs
  and ys of the single-trip loops, whose dW structures differ), and the reduced gradients accumulate
  in the carry. The first block step defers a placeholder reduce-scatter of zeros, and the last
  sub-layer's deferred reduce-scatter runs after the block loop.

  Multi-slice runs are assumed to keep FSDP within a slice and run data parallelism across slices
  (see `fsdp_prefetch._dcn_mesh_axes`). When a gradient is also summed over a mesh axis that spans
  slices (DCN), the reduction is split
  in two stages as in `fsdp_prefetch._custom_vjp_prefetch_pipeline_bwd`: the step of sub-layer j-1
  issues the ICI reduce-scatter of sub-layer j's dW (keeping the DCN axes unreduced) and the DCN
  all-reduce of sub-layer j+1's already reduce-scattered dW, so the DCN all-reduce no longer waits
  behind an ICI reduce-scatter in the same step. Both deferred gradients ride in the carries, so the
  first same-group step, whose DCN all-reduce belongs to another group, also runs in its own
  single-trip loop:

    Group of n sub-layers (backward): [entry: n-1] -> [n-2] -> [same group: n-3 .. 1] -> [exit: 0]
  """
  ys, saved, params_leaves, state_leaves, d_args, d_kwargs = res
  g, _ = g_out  # Non-parameter layer state is not differentiated.
  num_groups = len(graphdefs)
  offload_ys = bool(ctxs and ctxs[0].offload_layer_inputs)
  params, state, gather, rs_fns, layout_fns, _, layer_vjp_fns = _setup_groups(
      graphdefs, params_leaves, state_leaves, d_args, d_kwargs, ctxs
  )
  # Tie `params` (and the initial offloaded-input index) to `g` so XLA cannot CSE the backward
  # all-gathers with the forward ones or hoist backward weight slices / H2D reads before forward.
  if offload_ys:
    y_init_idx = jnp.asarray(length * sizes[-1] - 1, jnp.int32)
    g, params, y_init_idx = jax.lax.optimization_barrier((g, tuple(params), y_init_idx))
  else:
    y_init_idx = None
    g, params = jax.lax.optimization_barrier((g, tuple(params)))
  layouts = {}

  def bwd(i, y, w, layer_state, g, saved_k):
    """Recompute + vjp of a group-i sub-layer; the untagged reduce-scatters run within the step."""
    if i not in layouts:
      layouts[i] = layout_fns[i](y, w, layer_state)
    g, dw = layer_vjp_fns[i](y, w, layer_state, g, saved_k, layouts[i])
    return g, rs_fns[i](dw, "untagged")

  def deferred(i, dw):
    """The unreduced tagged leaves of a group-i dW (placeholders for the others)."""
    leaves, treedef = jax.tree_util.tree_flatten(dw)
    flags = rs_fns[i].tag_flags(leaves)
    return jax.tree_util.tree_unflatten(treedef, [x if f else jnp.zeros((0,), x.dtype) for x, f in zip(leaves, flags)])

  def write(d_acc, i, dw, b, k, which):
    """Writes the `which` ("tagged" / "untagged") leaves of a group-i reduced dW into row (b, k)."""
    acc_leaves, treedef = jax.tree_util.tree_flatten(d_acc[i])
    d_leaves = jax.tree_util.tree_leaves(dw)
    flags = rs_fns[i].tag_flags(d_leaves)
    out = [_update_at(a, d, b, k) if (which == "tagged") == f else a for a, d, f in zip(acc_leaves, d_leaves, flags)]
    return d_acc[:i] + (jax.tree_util.tree_unflatten(treedef, out),) + d_acc[i + 1 :]

  def flush(d_acc, owner, pend):
    """Reduce-scatters the deferred dW `pend` of sub-layer `owner` = (group, block, sub-layer) into `d_acc`."""
    i, b, k = owner
    return write(d_acc, i, rs_fns[i](pend, "tagged"), b, k, "tagged")

  pending_avals = {}

  def pending_zeros(i):
    """Zeros typed like a group-i deferred dW (traced once from block 0's first group-i sub-layer)."""
    if i not in pending_avals:

      def first_dw(g):
        y0 = fsdp_prefetch._host_stack_read(ys[i], 0) if offload_ys else jax.tree.map(lambda x: x[0, 0], ys[i])
        saved0, state0 = (jax.tree.map(lambda x: x[0, 0], t) for t in (saved[i], state[i]))
        w0 = gather[i](jax.tree.map(lambda x: x[0, 0], params[i]))
        _, dw = layer_vjp_fns[i](y0, w0, state0, g, saved0, layout_fns[i](y0, w0, state0))
        return deferred(i, rs_fns[i](dw, "untagged"))

      pending_avals[i] = jax.eval_shape(first_dw, g)
    return jax.tree.map(lambda s: jnp.zeros(s.shape, s.dtype, out_sharding=s.sharding), pending_avals[i])

  # Tracing `pending_zeros` fixes each group's deferred-leaf choice, which `has_dcn_stage` reads.
  two_stage = any(
      rs_fns[i].has_dcn_stage(jax.tree_util.tree_leaves(jax.eval_shape(lambda i=i: pending_zeros(i))))
      for i in range(num_groups)
  )

  def ici_zeros(i):
    """Zeros typed like a group-i dW after its ICI reduce-scatter (still unreduced over DCN axes)."""
    pending_zeros(i)
    return jax.tree.map(
        lambda s: jnp.zeros(s.shape, s.dtype, out_sharding=s.sharding), jax.eval_shape(rs_fns[i].ici, pending_avals[i])
    )

  def reduce_deferred(d_acc, owners, pend):
    """Issues the deferred reductions of `pend` = (dW, ICI-reduced dW) of `owners`; returns the new stage-2 dW.

    With one stage, `pend` is the dW of `owners[0]` alone and is fully reduce-scattered into `d_acc`.
    """
    if not two_stage:
      return flush(d_acc, owners[0], pend), None
    p1, p2 = pend
    (i1, _, _), (i2, b2, k2) = owners
    d_acc = write(d_acc, i2, rs_fns[i2].dcn(p2), b2, k2, "tagged")  # AR_DCN(j+2) || bwd(j).
    return d_acc, rs_fns[i1].ici(p1)  # RS_ICI(j+1) || bwd(j).

  def next_pend(i, dw, p2):
    return (deferred(i, dw), p2) if two_stage else deferred(i, dw)

  def pend_zeros(i, owners):
    """Typed placeholder for the deferred dW(s) a group-i step hands to the next step."""
    return (pending_zeros(i), ici_zeros(owners[0][0])) if two_stage else pending_zeros(i)

  def boundary_step(i, k, b, gather_fn, ys_prv, owners):
    """A single-trip loop for sub-layer k of group i that defers a dW of another structure (or shape).

    Unreduced arrays cannot be sliced, so both deferred dWs ride in the carry: the incoming one
    (flushed here, passed through) and the outgoing one (a typed placeholder on entry).
    """

    def step(carry, xs_step):
      g, w, y_carry, d_acc, pend, _ = carry
      y_k, y_prv_k, saved_k, layer_state, p_prev = xs_step
      if offload_ys:
        y_k = y_carry
        y_prev = fsdp_prefetch._host_stack_read(ys_prv, y_prv_k)  # H2D(j-1) || bwd(j).
      else:
        y_prev = None
      d_acc, p2 = reduce_deferred(d_acc, owners, pend)  # RS(j+1) || bwd(j).
      w_prev = gather_fn(p_prev)  # AG(j-1) || bwd(j).
      g, dw = bwd(i, y_k, w, layer_state, g, saved_k)
      d_acc = write(d_acc, i, dw, b, k, "untagged")
      return (g, w, y_prev, d_acc, pend, next_pend(i, dw, p2)), w_prev

    return step

  def successor(i, b, k):
    """The sub-layer after (group i, block b, sub-layer k) in forward order (processed before it backward)."""
    if k + 1 < sizes[i]:
      return (i, b, k + 1)
    if i + 1 < num_groups:
      return (i + 1, b, 0)
    return (0, (b + 1) % length, 0)

  def body(carry, xs):
    # `w`: this block's gathered last sub-layer; `y_cur`: its prefetched offloaded input; `pend`: next block's sub-layer 0.
    g, w, y_cur, d_acc, pend = carry
    b, b_ys, b_saved, b_state, b_params = xs  # Group i's leaves are `[sizes[i], ...]`.
    first = (0, (b + 1) % length, 0)
    owners = (first, successor(*first))  # Owners of the deferred dW(s) in `pend`.
    for i in reversed(range(num_groups)):
      n = sizes[i]
      if i > 0:
        prv_last, gather_prv = fsdp_prefetch._slice_at(b_params[i - 1], sizes[i - 1] - 1), gather[i - 1]
        ys_prv = ys[i - 1] if offload_ys else None
        y_prv_idx = b * sizes[i - 1] + (sizes[i - 1] - 1) if offload_ys else None
      else:
        # Block 0 prefetches the last block's last sub-layer, which is unused (see the forward pass).
        prv_last = fsdp_prefetch._slice_at(_index_at(params[-1], (b - 1) % length), sizes[-1] - 1)
        gather_prv = gather[-1]
        ys_prv = ys[-1] if offload_ys else None
        y_prv_idx = ((b - 1) % length) * sizes[-1] + (sizes[-1] - 1) if offload_ys else None

      def run_boundary(carry, k, p_prev, gather_fn, ys_prv_step, y_prv_k, owners, pend, i=i):
        # The sub-layer's inputs ride in xs, so XLA cannot hoist its recompute as a loop invariant.
        y_arg = None if offload_ys else fsdp_prefetch._slice_at(b_ys[i], k)
        xs_step = fsdp_prefetch._expand0(
            (y_arg, y_prv_k) + tuple(fsdp_prefetch._slice_at(t, k) for t in (b_saved[i], b_state[i])) + (p_prev,)
        )
        g, w, y_carry, d_acc = carry
        carry = (g, w, y_carry, d_acc, pend, pend_zeros(i, owners))
        (g, _, y_next, d_acc, _, new_pend), w_prev = _sublayer_scan(
            boundary_step(i, k, b, gather_fn, ys_prv_step, owners), carry, xs_step
        )
        return (g, fsdp_prefetch._slice_at(w_prev, 0), y_next, d_acc), new_pend, ((i, b, k), owners[0])

      # Entry step (sub-layer n-1): prefetches sub-layer n-2, or the previous group's last one if n == 1.
      if n >= 2:
        entry_prev, entry_gather = fsdp_prefetch._slice_at(b_params[i], n - 2), gather[i]
        entry_ys_prv, entry_y_prv_idx = (ys[i], b * n + (n - 2)) if offload_ys else (None, None)
      else:
        entry_prev, entry_gather = prv_last, gather_prv
        entry_ys_prv, entry_y_prv_idx = ys_prv, y_prv_idx
      (g, w, y_cur, d_acc), pend, owners = run_boundary(
          (g, w, y_cur, d_acc), n - 1, entry_prev, entry_gather, entry_ys_prv, entry_y_prv_idx, owners, pend
      )

      # With two stages, the DCN all-reduce of sub-layer n-2's step belongs to the previous group, so
      # that step runs in its own single-trip loop and the same-group scan starts at sub-layer n-3.
      top = n - 2
      if two_stage and n >= 3:
        k = n - 2
        y_prv_k = b * n + (k - 1) if offload_ys else None
        (g, w, y_cur, d_acc), pend, owners = run_boundary(
            (g, w, y_cur, d_acc),
            k,
            fsdp_prefetch._slice_at(b_params[i], k - 1),
            gather[i],
            ys[i] if offload_ys else None,
            y_prv_k,
            owners,
            pend,
        )
        top = n - 3

      if top >= 1:
        # Same-group steps k = top .. 1, unrolled by 2 with >= 2 of them (see the plain backward pass).
        ordered = top >= 2
        y_group = None if offload_ys else b_ys[i]

        def same_group(carry, k, i=i, n=n, p=b_params[i], s=b_state[i], y_=y_group, sv=b_saved[i], ordered=ordered):
          g, w, y_carry, d_acc, pend = carry
          p_prev, saved_k = _index_at(p, k - 1), _index_at(sv, k)
          y_k = y_carry if offload_ys else _index_at(y_, k)
          y_prev_idx = b * n + (k - 1) if offload_ys else None
          if ordered:
            # In the 2nd unrolled step, waits for the 1st step's g (barrier-tied to its dW) so
            # W(j+1) and dW(j+1) are dead before AG(j-1) and recompute(j) start.
            g, y_k, saved_k, p_prev, y_prev_idx = jax.lax.optimization_barrier((g, y_k, saved_k, p_prev, y_prev_idx))
          # Prefetch sub-layer (j-1)'s offloaded input concurrently with bwd(j) (H2D(j-1) || bwd(j)).
          y_prev = fsdp_prefetch._host_stack_read(ys[i], y_prev_idx) if offload_ys else None
          d_acc, p2 = reduce_deferred(d_acc, ((i, b, k + 1), (i, b, k + 2)), pend)  # RS(j+1) || bwd(j).
          w_prev = gather[i](p_prev)  # AG(j-1) || bwd(j).
          g, dw = bwd(i, y_k, w, _index_at(s, k), g, saved_k)
          if ordered:
            g, dw = jax.lax.optimization_barrier((g, dw))
          d_acc = write(d_acc, i, dw, b, k, "untagged")
          return (g, w_prev, y_prev, d_acc, next_pend(i, dw, p2)), None

        (g, w, y_cur, d_acc, pend), _ = _sublayer_scan(
            same_group, (g, w, y_cur, d_acc, pend), jnp.arange(1, top + 1), reverse=True, unroll=2 if ordered else 1
        )
        owners = ((i, b, 1), (i, b, 2))

      if n >= 2:
        # Exit step (sub-layer 0): prefetches the previous group's last sub-layer.
        (g, w, y_cur, d_acc), pend, owners = run_boundary(
            (g, w, y_cur, d_acc), 0, prv_last, gather_prv, ys_prv, y_prv_idx, owners, pend
        )
    return (g, w, y_cur, d_acc, pend), None

  w = gather[-1](fsdp_prefetch._slice_at(fsdp_prefetch._slice_at(params[-1], length - 1), sizes[-1] - 1))
  y_init = fsdp_prefetch._host_stack_read(ys[-1], y_init_idx) if offload_ys else None
  d_acc = tuple(jax.tree.map(jnp.zeros_like, p) for p in params)
  # The first block step flushes zeros into block 0's first sub-layer(s), which the flushes below
  # overwrite (every placeholder write happens before any real one).
  first = (0, 0, 0)
  last_owners = (first, successor(*first))
  pend = (pending_zeros(0), ici_zeros(last_owners[1][0])) if two_stage else pending_zeros(0)
  ys_xs = () if offload_ys else ys
  xs = (jnp.arange(length), ys_xs, saved, tuple(state), tuple(params))
  (g, _, _, d_acc, pend), _ = jax.lax.scan(body, (g, w, y_init, d_acc, pend), xs, reverse=True)
  if two_stage:
    # AR_DCN of block 0's second-to-last backward sub-layer, then the full reduction of its last one.
    p1, p2 = pend
    i2, b2, k2 = last_owners[1]
    d_acc = write(d_acc, i2, rs_fns[i2].dcn(p2), b2, k2, "tagged")
    d_acc = flush(d_acc, first, p1)
  else:
    d_acc = flush(d_acc, first, pend)  # Block 0's sub-layer 0, the last backward step.

  params_bar_leaves = tuple(tuple(jax.tree_util.tree_leaves(d)) for d in d_acc)
  diff_args_bar_leaves = tuple(jnp.zeros_like(x) for x in d_args)
  diff_kwargs_bar_leaves = tuple(jnp.zeros_like(x) for x in d_kwargs)
  return g, params_bar_leaves, None, diff_args_bar_leaves, diff_kwargs_bar_leaves


_custom_vjp_nested_prefetch_pipeline.defvjp(
    _custom_vjp_nested_prefetch_pipeline_fwd, _custom_vjp_nested_prefetch_pipeline_bwd
)


def _prefetch_sublayer_names(layers):
  """Names of the sub-layers to prefetch one at a time, or None to prefetch whole scan steps.

  A block with named sub-layer attributes opts in by defining `prefetch_sublayer_names()`, returning
  its sub-layer attribute names in call order. Each sub-layer must accept the block's call arguments
  and return `(x, ...)`.
  """
  names_fn = getattr(layers, "prefetch_sublayer_names", None)
  if names_fn is None:
    return None
  names = tuple(names_fn())
  return names if len(names) >= 2 else None


def _unstack_variable(var, num_local: int, var_scan_axis: int):
  """Splits one variable of an inner-scanned sub-layer module into its `num_local` per-sub-layer slices.

  The `local_layers` axis is located from the variable's scan metadata and is dropped from its sharding
  metadata. Leaves that are not `nnx.Variable`s, and variables without a `local_layers` axis of size
  `num_local` (e.g. a scalar shared by every sub-layer), are passed to every sub-layer unchanged.
  """
  if not isinstance(var, nnx.Variable):
    return (var,) * num_local
  val = var.get_value()
  meta = var.get_metadata()
  updates = {}
  for key in ("sharding", "out_sharding", "kernel_axes", "sharding_names"):
    axes = getattr(var, key, None)
    if axes is None:
      axes = meta.get(key)
    if isinstance(axes, (jax.sharding.PartitionSpec, tuple, list)) and "local_layers" in axes:
      filtered = [a for a in axes if a != "local_layers"]
      updates[key] = (
          jax.sharding.PartitionSpec(*filtered) if isinstance(axes, jax.sharding.PartitionSpec) else tuple(filtered)
      )
  ndim = getattr(val, "ndim", 0)
  if meta.get(nnx.PARTITION_NAME) == "local_layers":
    # Only stacked by the inner scan (the block scan re-labels the variables it stacks as "layers").
    local_axis = var_scan_axis if ndim > var_scan_axis else 0
  else:
    inner_axis = var_scan_axis if ndim - 1 > var_scan_axis else 0
    outer_axis = var_scan_axis if ndim > var_scan_axis else 0
    local_axis = inner_axis + 1 if inner_axis >= outer_axis else inner_axis
  if ndim <= local_axis or val.shape[local_axis] != num_local:
    stripped = var.replace(**updates) if updates else var
    return (stripped,) * num_local
  slices = jnp.unstack(val, axis=local_axis)
  return tuple(var.replace(value=s, **updates) for s in slices)


def _unstack_scanned_sublayers(sublayers, num_local: int, scan_axis: int):
  """Unstacks an inner-scanned sub-layer module (`local_layers`) into `num_local` `(graphdef, params, state)` stages."""
  graphdef, params, state = nnx.split(sublayers, nnx.Param, ...)

  def unstack_state(tree, var_scan_axis):
    leaves, treedef = jax.tree_util.tree_flatten(tree, is_leaf=lambda x: isinstance(x, nnx.Variable))
    if not leaves:
      return [tree] * num_local
    unstacked = [_unstack_variable(leaf, num_local, var_scan_axis) for leaf in leaves]
    return [jax.tree_util.tree_unflatten(treedef, [u[i] for u in unstacked]) for i in range(num_local)]

  params_per_stage = unstack_state(params, scan_axis)
  state_per_stage = unstack_state(state, 0)
  return [(graphdef, p, s) for p, s in zip(params_per_stage, state_per_stage)]


def sublayer_stages(layers):
  """`nnx.split(sublayer, nnx.Param, ...)` of each sub-layer to prefetch, or None.

  None means the block should prefetch whole scan steps (`fsdp_prefetch`): it does not opt in (via
  `local_layers` + `global_layer` or `_prefetch_sublayer_names`) or it has params outside those
  sub-layers.
  """
  num_local = getattr(layers, "num_local", 0)
  num_global = getattr(layers, "num_global", 0)
  local_layers = getattr(layers, "local_layers", None)
  global_layer = getattr(layers, "global_layer", None)
  if (local_layers is not None or global_layer is not None) and num_local + num_global >= 2:
    scan_axis = getattr(getattr(layers, "config", None), "param_scan_axis", 0)
    stages = []
    if local_layers is not None and num_local > 0:
      stages.extend(_unstack_scanned_sublayers(local_layers, num_local, scan_axis))
    if global_layer is not None and num_global == 1:
      stages.append(nnx.split(global_layer, nnx.Param, ...))
  else:
    names = _prefetch_sublayer_names(layers)
    if names is None:
      return None
    stages = [nnx.split(getattr(layers, name), nnx.Param, ...) for name in names]
  if len(stages) < 2:
    return None
  block_params = nnx.state(layers, nnx.Param)
  stage_param_size = sum(x.size for _, p, _ in stages for x in jax.tree_util.tree_leaves(p))
  block_param_size = sum(x.size for x in jax.tree_util.tree_leaves(block_params))
  if stage_param_size != block_param_size:
    max_logging.info("prefetch_fsdp_weights: the block has params outside its sub-layers; prefetching whole blocks.")
    return None
  return stages


def apply_layers_with_fsdp_prefetch(
    layers, stages, x_in, *args, length: int, mesh, config, remat_policy=None, prevent_cse: bool = False, **kwargs
):
  """Runs a scanned inhomogeneous block stack, prefetching FSDP weights one sub-layer at a time.

  Args:
    layers: The scanned (block-stacked) NNX module.
    stages: `sublayer_stages(layers)` (not None).
    x_in: The input activation of the first block.
    *args: Positional arguments passed to every sub-layer call (the block's arguments).
    length: Number of blocks in the stack.
    mesh: The device mesh.
    config: The MaxText config.
    remat_policy: The `jax.checkpoint` policy of each sub-layer (None for full remat).
    prevent_cse: `prevent_cse` of the per-sub-layer `jax.checkpoint` (only used with a remat policy).
    **kwargs: Keyword arguments passed to every sub-layer call (those not accepted by the block are dropped).

  Returns:
    (final activation, layers, None), as `fsdp_prefetch.apply_layers_with_fsdp_prefetch`.
  """
  if length == 0:
    return x_in, layers, None
  _, _, _, diff_args_leaves, diff_kwargs_leaves, ctx = fsdp_prefetch._prepare_prefetch_call(
      layers, args, kwargs, length=length, mesh=mesh, config=config, remat_policy=remat_policy, prevent_cse=prevent_cse
  )
  # Groups consecutive sub-layers of one structure (e.g. the unstacked `local_layers`), stacked
  # `[length, n, ...]`, so each group can be scanned by sub-layer.
  groups = []  # [graphdef, params_treedef, state_treedef, [params leaves per sub-layer], [state leaves ...]]
  for stage_graphdef, p, s in stages:
    p, s = fsdp_prefetch._layer_major(p, s, config.param_scan_axis, length)
    p_leaves, p_treedef = jax.tree_util.tree_flatten(p)
    s_leaves, s_treedef = jax.tree_util.tree_flatten(s)
    shapes = [x.shape for x in p_leaves + s_leaves]
    if groups:
      g = groups[-1]
      if (
          g[0] == stage_graphdef
          and g[1] == p_treedef
          and g[2] == s_treedef
          and [x.shape for x in g[3][0] + g[4][0]] == shapes
      ):
        g[3].append(p_leaves)
        g[4].append(s_leaves)
        continue
    groups.append([stage_graphdef, p_treedef, s_treedef, [p_leaves], [s_leaves]])

  def stack(per_sublayer):
    return tuple(jnp.stack(xs, axis=1) for xs in zip(*per_sublayer))

  final_y, _ = _custom_vjp_nested_prefetch_pipeline(
      tuple(g[0] for g in groups),
      x_in,
      tuple(stack(g[3]) for g in groups),
      tuple(stack(g[4]) for g in groups),
      diff_args_leaves,
      diff_kwargs_leaves,
      length,
      # The stage params are already layer-major (`_layer_major` above), so the setup must not move the scan axis again.
      tuple(ctx._replace(params_treedef=g[1], state_treedef=g[2], scan_axis=0) for g in groups),
      tuple(len(g[3]) for g in groups),
  )
  return final_y, layers, None
