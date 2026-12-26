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

"""Muon with sharded, per-block, and same-shape batched orthogonalization.

`optax.contrib.muon` orthogonalizes each parameter as one (batched) matrix. Here a parameter can also be split
along its last axis into blocks (`MuonSplit`) that are orthogonalized and shape-scaled independently, e.g. the
nope and rope halves of each head of an MLA up-projection. The Adam branch can drop Nesterov and add eps where
Megatron-LM's Muon does, and both branches can take a weight decay mask.

The batch of matrices of a stacked parameter (scanned layers, experts, heads) is sharded over the mesh during
Newton-Schulz. optax vmaps over that batch axis while the parameter sharding sits on the matrix axes, which
leaves the [batch, m, m] Gram matrices replicated on every device.

When `batch_orthogonalize=True`, identically shaped `(m, n)` Muon blocks across `MuonSplit` and across PyTree
leaves are concatenated into a single batched Newton-Schulz pass to improve hardware utilization.
"""

import math
from typing import Any, Callable, Literal, NamedTuple, Optional

import jax
from jax.sharding import PartitionSpec
import jax.numpy as jnp
import numpy as np
import optax
from optax.contrib._muon import (
    MuonDimensionNumbers,
    MuonState,
    _compute_muon_reshape,
    _scale_update_for_consistent_rms,
    _scale_update_for_width_transfer,
)


def _canonicalize_dtype(dtype):
  if dtype is None or dtype == "":
    return None
  return jax.dtypes.canonicalize_dtype(dtype)


class MuonSplit(NamedTuple):
  """Blocks of `sizes` along the last axis, block i orthogonalized with `dim_nums[i]`."""

  sizes: tuple[int, ...]
  dim_nums: tuple[MuonDimensionNumbers, ...]


class MuonFlatExperts(NamedTuple):
  """Flat MoE expert weight `[num_experts * rows, ...]` orthogonalized as `(num_experts, rows, ...)`."""

  num_experts: int
  dim_nums: MuonDimensionNumbers


def is_muon_spec(x) -> bool:
  """Leaf test for trees of Muon specs (None means the parameter goes to Adam)."""
  return x is None or isinstance(x, (MuonDimensionNumbers, MuonSplit, MuonFlatExperts))


def _is_explicit_mesh(mesh=None) -> bool:
  if mesh is None:
    mesh = jax.sharding.get_abstract_mesh()
  if mesh.empty:
    return False
  return any(t == jax.sharding.AxisType.Explicit for t in getattr(mesh, "axis_types", ()))


def _batch_mesh_axes(batch_size):
  """Mesh axes to shard a batch of `batch_size` matrices over: every non-trivial axis of the context mesh."""
  if batch_size <= 1:
    return ()
  mesh = jax.sharding.get_abstract_mesh()
  if mesh.empty:
    return ()
  return tuple(name for name, size in mesh.shape.items() if size > 1)


def _newton_schulz(x, ns_coeffs, ns_steps, eps, eps_in_float32=False):
  """optax's Frobenius-preconditioned Newton-Schulz on a [batch, m, n] stack, in the dtype of `x`.

  As in torch's zeropower_via_newtonschulz5, the coefficients and the matmul accumulation stay in
  float32 and each op result is rounded to the dtype of `x`. In float32 these are optax's ops. With
  `eps_in_float32` the norm (rounded to the dtype of `x`) and eps are added in float32 and the sum is rounded once,
  as torch adds a Python float to a bfloat16 tensor; otherwise eps is a constant of the dtype of `x`. The barriers
  keep both roundings: with excess precision allowed (the XLA default) the float32 values would be read instead.
  """
  dtype = x.dtype

  def mm(a, b):
    return jnp.matmul(a, b, preferred_element_type=jnp.float32).astype(dtype)

  def scale(c, a):
    return (c * a).astype(dtype)

  transposed = x.shape[1] > x.shape[2]
  if transposed:
    x = jnp.swapaxes(x, 1, 2)
  norm = jnp.linalg.norm(x.astype(jnp.float32), axis=(1, 2), keepdims=True).astype(dtype)
  if eps_in_float32:
    norm = jax.lax.optimization_barrier(norm)
    denominator = jax.lax.optimization_barrier((norm.astype(jnp.float32) + eps).astype(dtype))
  else:
    denominator = norm + eps
  # Keep the denominator's existing rounding, but avoid backend-dependent native bf16 division.
  x = (x.astype(jnp.float32) / denominator.astype(jnp.float32)).astype(dtype)
  ns_coeffs = ns_coeffs.astype(jnp.float32)
  for coeffs in [ns_coeffs] * ns_steps if ns_coeffs.ndim == 1 else list(ns_coeffs):
    a = mm(x, jnp.swapaxes(x, 1, 2))
    b = scale(coeffs[1], a) + mm(scale(coeffs[2], a), a)
    x = scale(coeffs[0], x) + mm(b, x)
  return jnp.swapaxes(x, 1, 2) if transposed else x


def _divisible_prefix(axes, dim, mesh):
  """Longest prefix of `axes` whose product divides `dim`."""
  chosen = []
  prod = 1
  for name in axes:
    size = mesh.shape[name]
    if dim % (prod * size) == 0:
      chosen.append(name)
      prod *= size
  return tuple(chosen)


def _matrix_staging_pspec(y_shape, axes, mesh):
  """Staging PartitionSpec on matrix axes (1 or 2) with axis 0 unsharded for indivisible batch pad/slice."""
  s1 = _divisible_prefix(axes, y_shape[1], mesh)
  s2 = _divisible_prefix(axes, y_shape[2], mesh)
  n1 = math.prod(mesh.shape[a] for a in s1)
  n2 = math.prod(mesh.shape[a] for a in s2)
  return PartitionSpec(None, s1 or None, None) if n1 >= n2 else PartitionSpec(None, None, s2 or None)


def _orthogonalize_3d_stack(
    y,
    ns_coeffs,
    ns_steps,
    eps,
    *,
    shard_batch=True,
    eps_in_float32=False,
):
  """Sharded Newton-Schulz on a 3D `[batch, m, n]` stack already cast to compute_dtype."""
  batch_size = y.shape[0]
  axes = _batch_mesh_axes(batch_size) if shard_batch else ()
  if axes:
    mesh = jax.sharding.get_abstract_mesh()
    if "context" in axes and len(axes) >= 2 and batch_size % mesh.shape["context"] == 0:
      ctx_size = mesh.shape["context"]
      other_axes = tuple(a for a in axes if a != "context")
      other_shards = math.prod(mesh.shape[a] for a in other_axes)
      inner_batch = batch_size // ctx_size
      pad_inner = -inner_batch % other_shards
      y4 = y.reshape((ctx_size, inner_batch, y.shape[1], y.shape[2]))
      staging_4d = None
      if pad_inner:
        s1 = _divisible_prefix(other_axes, y.shape[1], mesh)
        s2 = _divisible_prefix(other_axes, y.shape[2], mesh)
        n1 = math.prod(mesh.shape[a] for a in s1)
        n2 = math.prod(mesh.shape[a] for a in s2)
        staging_4d = (
            PartitionSpec("context", None, s1 or None, None)
            if n1 >= n2
            else PartitionSpec("context", None, None, s2 or None)
        )
        y4 = jax.lax.with_sharding_constraint(y4, staging_4d)
        y4 = jnp.pad(y4, ((0, 0), (0, pad_inner), (0, 0), (0, 0)))
      y4 = jax.lax.with_sharding_constraint(y4, PartitionSpec("context", other_axes, None, None))
      y = y4.reshape((ctx_size * (inner_batch + pad_inner), y.shape[1], y.shape[2]))
      y = _newton_schulz(y, jnp.asarray(ns_coeffs), ns_steps, eps, eps_in_float32)
      y4 = y.reshape((ctx_size, inner_batch + pad_inner, y.shape[1], y.shape[2]))
      y4 = jax.lax.with_sharding_constraint(y4, PartitionSpec("context", other_axes, None, None))
      if staging_4d is not None:
        y4 = jax.lax.with_sharding_constraint(y4, staging_4d)[:, :inner_batch, :, :]
      y = y4.reshape((batch_size, y.shape[1], y.shape[2]))
    else:
      num_shards = math.prod(mesh.shape[name] for name in axes)
      pad_batch = -batch_size % num_shards
      staging_pspec = _matrix_staging_pspec(y.shape, axes, mesh) if pad_batch else None
      if staging_pspec is not None:
        y = jax.lax.with_sharding_constraint(y, staging_pspec)
      if pad_batch:
        y = jnp.pad(y, ((0, pad_batch), (0, 0), (0, 0)))
      y = jax.lax.with_sharding_constraint(y, PartitionSpec(axes, None, None))
      y = _newton_schulz(y, jnp.asarray(ns_coeffs), ns_steps, eps, eps_in_float32)
      y = jax.lax.with_sharding_constraint(y, PartitionSpec(axes, None, None))
      if staging_pspec is not None:
        y = jax.lax.with_sharding_constraint(y, staging_pspec)[:batch_size]
  else:
    y = _newton_schulz(y, jnp.asarray(ns_coeffs), ns_steps, eps, eps_in_float32)
  return y


def _maybe_constrain(x, pspec):
  if pspec is not None and not jax.sharding.get_abstract_mesh().empty:
    return jax.lax.with_sharding_constraint(x, pspec)
  return x


def orthogonalize(
    x,
    dim_nums,
    ns_coeffs,
    ns_steps,
    eps,
    *,
    compute_dtype=None,
    shard_batch=True,
    eps_in_float32=False,
    out_pspec=None,
    cast_out=True,
):
  """Newton-Schulz orthogonalization of `x` per `dim_nums`, computed in `compute_dtype`."""
  reshape_fn, inverse_fn = _compute_muon_reshape(x, dim_nums)
  y = reshape_fn(x)
  out_dtype = y.dtype
  if compute_dtype is not None:
    y = y.astype(compute_dtype)
  y = _orthogonalize_3d_stack(
      y,
      ns_coeffs,
      ns_steps,
      eps,
      shard_batch=shard_batch,
      eps_in_float32=eps_in_float32,
  )
  out = inverse_fn(y)
  out = _maybe_constrain(out, out_pspec)
  return out.astype(out_dtype) if cast_out else out


def _norm_pspec_entry(entry, mesh):
  if entry is None or mesh.empty:
    return ()
  names = (entry,) if isinstance(entry, str) else tuple(entry)
  return tuple(a for a in names if a is not None and mesh.shape.get(a, 1) > 1)


def _chunk_group_items(items, max_batch_to_merge):
  """Splits merged-group items into chunks whose total batch size does not exceed `max_batch_to_merge`."""
  chunks = []
  current = []
  current_batch = 0
  for item in items:
    b_sz = item[3]
    if current and current_batch + b_sz > max_batch_to_merge:
      chunks.append(current)
      current = [item]
      current_batch = b_sz
    else:
      current.append(item)
      current_batch += b_sz
  if current:
    chunks.append(current)
  return chunks


def _batch_orthogonalize_tree(
    spec_tree,
    mu_hat,
    pspec_tree,
    *,
    ns_coeffs,
    ns_steps,
    ns_eps,
    ns_dtype,
    ns_shard_batch,
    ns_eps_in_float32,
    max_batch_to_merge,
):
  """Batches same-shape `(m, n)` Muon blocks across `MuonSplit` and across PyTree leaves."""

  def _is_leaf_fn(v):
    return _is_spec_leaf(v) or isinstance(v, optax.MaskedNode) or v is None

  spec_leaves, treedef = jax.tree.flatten(spec_tree, is_leaf=_is_leaf_fn)
  x_leaves = treedef.flatten_up_to(mu_hat)
  pspec_leaves = treedef.flatten_up_to(pspec_tree) if pspec_tree is not None else [None] * len(spec_leaves)

  mesh = jax.sharding.get_abstract_mesh()
  ctx_size = mesh.shape["context"] if (not mesh.empty and "context" in mesh.shape and mesh.shape["context"] > 1) else 1

  leaf_records = []
  groups: dict[Any, list[tuple[int, int, jax.Array, int]]] = {}
  next_singleton_id = 0

  for leaf_idx, (spec, x, pspec) in enumerate(zip(spec_leaves, x_leaves, pspec_leaves, strict=True)):
    if spec is None or x is None or isinstance(spec, optax.MaskedNode) or isinstance(x, optax.MaskedNode):
      leaf_records.append((spec, x, pspec, None, None))
      continue
    orig_x_shape = x.shape
    eff_pspec = pspec
    if isinstance(spec, MuonFlatExperts):
      e = spec.num_experts
      x_work = x.reshape((e, x.shape[0] // e, *x.shape[1:]))
      if pspec is not None and len(pspec) >= 1:
        eff_pspec = PartitionSpec(pspec[0], None, *pspec[1:])
      raw_blocks = [(x_work, spec.dim_nums)]
    elif isinstance(spec, MuonSplit):
      if sum(spec.sizes) != x.shape[-1]:
        raise ValueError(f"MuonSplit sizes {spec.sizes} do not add up to the last axis of {x.shape}.")
      raw_blocks = list(zip(jnp.split(x, np.cumsum(spec.sizes)[:-1].tolist(), axis=-1), spec.dim_nums, strict=True))
    else:
      raw_blocks = [(x, spec)]

    block_meta = []
    for blk_idx, (b, dim_nums) in enumerate(raw_blocks):
      reshape_fn, inverse_fn = _compute_muon_reshape(b, dim_nums)
      y = reshape_fn(b)
      if ns_dtype is not None:
        y = y.astype(ns_dtype)
      b_sz, m, n = y.shape

      red_axes = (
          (dim_nums.reduction_axis,) if isinstance(dim_nums.reduction_axis, int) else tuple(dim_nums.reduction_axis)
      )
      out_axes = (dim_nums.output_axis,) if isinstance(dim_nums.output_axis, int) else tuple(dim_nums.output_axis)
      red_axes = tuple(ax % b.ndim for ax in red_axes)
      out_axes = tuple(ax % b.ndim for ax in out_axes)
      batch_axes = tuple(ax for ax in range(b.ndim) if ax not in red_axes and ax not in out_axes)

      if eff_pspec is not None:
        padded_pspec = list(eff_pspec) + [None] * max(0, b.ndim - len(eff_pspec))
        if isinstance(spec, MuonSplit):
          padded_pspec[-1] = None
        batch_mesh = tuple(ax_m for ax in batch_axes for ax_m in _norm_pspec_entry(padded_pspec[ax], mesh))
        red_mesh = tuple(_norm_pspec_entry(padded_pspec[ax], mesh) for ax in red_axes)
        out_mesh = tuple(_norm_pspec_entry(padded_pspec[ax], mesh) for ax in out_axes)
      else:
        batch_mesh, red_mesh, out_mesh = (), (), ()

      can_merge = b_sz <= max_batch_to_merge and (
          not batch_mesh
          or (
              ctx_size > 1
              and batch_mesh == ("context",)
              and batch_axes
              and b.shape[batch_axes[0]] % ctx_size == 0
              and b_sz % ctx_size == 0
          )
          or (
              not mesh.empty
              and isinstance(spec, MuonFlatExperts)
              and red_mesh == ((),)
              and out_mesh == ((),)
              and batch_axes
              and b_sz % max(1, math.prod(mesh.shape.get(a, 1) for a in batch_mesh)) == 0
          )
      )
      if can_merge:
        key = ("merge", m, n, y.dtype, batch_mesh, red_mesh, out_mesh)
      else:
        key = ("single", next_singleton_id)
        next_singleton_id += 1

      groups.setdefault(key, []).append((leaf_idx, blk_idx, y, b_sz))
      block_meta.append([inverse_fn, None])
    leaf_records.append((spec, x, pspec, block_meta, orig_x_shape))

  all_mesh_axes = _batch_mesh_axes(2)

  for key, group_items in groups.items():
    chunks = [group_items] if key[0] == "single" else _chunk_group_items(group_items, max_batch_to_merge)
    for items in chunks:
      if len(items) == 1:
        leaf_idx, blk_idx, y, _ = items[0]
        y_out = _orthogonalize_3d_stack(
            y,
            ns_coeffs,
            ns_steps,
            ns_eps,
            shard_batch=ns_shard_batch,
            eps_in_float32=ns_eps_in_float32,
        )
        leaf_records[leaf_idx][3][blk_idx][1] = y_out
        continue

      batch_mesh = key[4]
      if ns_shard_batch and batch_mesh and set(batch_mesh) == set(all_mesh_axes) and key[5] == ((),) and key[6] == ((),):
        # Flat MoE experts already sharded across all mesh axes (e.g. wi_0 + wi_1 on ('context', 'fsdp')):
        # concatenate along local expert-layer batch axis (axis 1 of [num_shards, local_batch, m, n])
        # with zero communication.
        _, m, n, _, _, _, _ = key
        num_shards = math.prod(mesh.shape[a] for a in batch_mesh)
        inners = [it[3] // num_shards for it in items]
        y4_cat = jnp.concatenate(
            [it[2].reshape((num_shards, inn, m, n)) for it, inn in zip(items, inners, strict=True)], axis=1
        )
        y4_cat = jax.lax.with_sharding_constraint(y4_cat, PartitionSpec(batch_mesh, None, None, None))
        y_cat = y4_cat.reshape((num_shards * sum(inners), m, n))
        y_cat = jax.lax.with_sharding_constraint(y_cat, PartitionSpec(batch_mesh, None, None))
        y_cat_out = _newton_schulz(y_cat, jnp.asarray(ns_coeffs), ns_steps, ns_eps, ns_eps_in_float32)
        y4_out = y_cat_out.reshape((num_shards, sum(inners), m, n))
        y4_out = jax.lax.with_sharding_constraint(y4_out, PartitionSpec(batch_mesh, None, None, None))
        splits = jnp.split(y4_out, np.cumsum(inners)[:-1].tolist(), axis=1)
        for (leaf_idx, blk_idx, _, b_sz), sp in zip(items, splits, strict=True):
          leaf_records[leaf_idx][3][blk_idx][1] = sp.reshape((b_sz, m, n))
      elif batch_mesh == ("context",):
        _, m, n, _, _, _, _ = key
        inners = [it[3] // ctx_size for it in items]
        y4_cat = jnp.concatenate(
            [it[2].reshape((ctx_size, inn, m, n)) for it, inn in zip(items, inners, strict=True)], axis=1
        )
        y_cat = y4_cat.reshape((ctx_size * sum(inners), m, n))
        y_cat_out = _orthogonalize_3d_stack(
            y_cat,
            ns_coeffs,
            ns_steps,
            ns_eps,
            shard_batch=ns_shard_batch,
            eps_in_float32=ns_eps_in_float32,
        )
        y4_out = y_cat_out.reshape((ctx_size, sum(inners), m, n))
        splits = jnp.split(y4_out, np.cumsum(inners)[:-1].tolist(), axis=1)
        for (leaf_idx, blk_idx, _, b_sz), sp in zip(items, splits, strict=True):
          leaf_records[leaf_idx][3][blk_idx][1] = sp.reshape((b_sz, m, n))
      else:
        sizes = [it[3] for it in items]
        y_cat = jnp.concatenate([it[2] for it in items], axis=0)
        y_cat_out = _orthogonalize_3d_stack(
            y_cat,
            ns_coeffs,
            ns_steps,
            ns_eps,
            shard_batch=ns_shard_batch,
            eps_in_float32=ns_eps_in_float32,
        )
        splits = jnp.split(y_cat_out, np.cumsum(sizes)[:-1].tolist(), axis=0)
        for (leaf_idx, blk_idx, _, _), sp in zip(items, splits, strict=True):
          leaf_records[leaf_idx][3][blk_idx][1] = sp

  out_leaves = []
  for spec, x, pspec, block_meta, orig_x_shape in leaf_records:
    if block_meta is None:
      out_leaves.append(x)
      continue
    out_dtype = x.dtype
    rebuilt = [inv_fn(y_orth) for inv_fn, y_orth in block_meta]
    out = jnp.concatenate(rebuilt, axis=-1) if isinstance(spec, MuonSplit) else rebuilt[0]
    if isinstance(spec, MuonFlatExperts):
      out = out.reshape(orig_x_shape)
    out = _maybe_constrain(out, pspec)
    out_leaves.append(out.astype(out_dtype))

  return treedef.unflatten(out_leaves)


def _map_blocks(fn, x, spec, out_pspec=None):
  """fn(block, dim_nums, out_pspec=..., cast_out=...) on `x`, block by block along the last axis for a `MuonSplit`."""
  if isinstance(spec, MuonFlatExperts):
    out_dtype = x.dtype
    orig_shape = x.shape
    e = spec.num_experts
    x_unflat = x.reshape((e, x.shape[0] // e, *x.shape[1:]))
    out = fn(x_unflat, spec.dim_nums, out_pspec=None, cast_out=False).reshape(orig_shape)
    out = _maybe_constrain(out, out_pspec)
    return out.astype(out_dtype)
  if not isinstance(spec, MuonSplit):
    return fn(x, spec, out_pspec=out_pspec, cast_out=True)
  if sum(spec.sizes) != x.shape[-1]:
    raise ValueError(f"MuonSplit sizes {spec.sizes} do not add up to the last axis of {x.shape}.")
  out_dtype = x.dtype
  blocks = jnp.split(x, np.cumsum(spec.sizes)[:-1].tolist(), axis=-1)
  out = jnp.concatenate(
      [fn(b, d, out_pspec=None, cast_out=False) for b, d in zip(blocks, spec.dim_nums, strict=True)], axis=-1
  )
  out = _maybe_constrain(out, out_pspec)
  return out.astype(out_dtype)


def _scale_block(y, dim_nums, consistent_rms):
  if consistent_rms is None:
    return _scale_update_for_width_transfer(y, dim_nums)
  return _scale_update_for_consistent_rms(y, dim_nums, consistent_rms)


def _is_spec_leaf(s):
  return isinstance(s, (MuonDimensionNumbers, MuonSplit, MuonFlatExperts))


def scale_by_split_shape(
    specs: Callable[[optax.Params], Any], consistent_rms: Optional[float] = None
) -> optax.GradientTransformation:
  """optax.contrib.scale_by_shape, block by block for a `MuonSplit`."""

  def update_fn(updates, state, params=None):
    del params

    def _run_scale(upd):
      return jax.tree.map(
          lambda spec, y: _map_blocks(
              lambda b, d, out_pspec=None, cast_out=True: _scale_block(b, d, consistent_rms), y, spec
          ),
          specs(upd),
          upd,
          is_leaf=_is_spec_leaf,
      )

    if _is_explicit_mesh():
      out_shardings = jax.tree.map(
          lambda v: getattr(jax.typeof(v), "sharding", None) if isinstance(v, jax.Array) else None,
          updates,
          is_leaf=lambda v: v is None or isinstance(v, (optax.MaskedNode, jax.Array)),
      )
      updates = jax.sharding.auto_axes(_run_scale, out_sharding=out_shardings)(updates)
    else:
      updates = _run_scale(updates)
    return updates, state

  return optax.GradientTransformation(optax.init_empty_state, update_fn)


def scale_by_split_muon(
    specs: Callable[[optax.Params], Any],
    *,
    ns_coeffs,
    ns_steps: int = 5,
    beta: float = 0.95,
    eps: float = 1e-8,
    mu_dtype: Optional[Any] = None,
    nesterov: bool = True,
    momentum_style: Literal["optax", "megatron"] = "optax",
    ns_dtype: Optional[Any] = None,
    ns_eps: Optional[float] = None,
    ns_shard_batch: bool = True,
    ns_eps_in_float32: bool = False,
    param_pspecs: Optional[Any] = None,
    batch_orthogonalize: bool = False,
    batch_max_merged: int = 65536,
) -> optax.GradientTransformation:
  """Momentum, then Newton-Schulz orthogonalization per `specs` leaf; the state is optax's MuonState.

  momentum_style "optax" is optax's scale_by_muon (EMA with bias correction). "megatron" is Megatron-LM's Muon:
  buf = beta * buf + g, and the orthogonalized input is g + beta * buf (nesterov) or buf. Newton-Schulz runs in
  `ns_dtype` (default: the momentum dtype) with `ns_eps` (default: `eps`), added in float32 with
  `ns_eps_in_float32`.
  """
  if momentum_style not in ("optax", "megatron"):
    raise ValueError(f"momentum_style must be 'optax' or 'megatron', got {momentum_style!r}.")
  mu_dtype = _canonicalize_dtype(mu_dtype)
  ns_dtype = _canonicalize_dtype(ns_dtype)
  ns_eps = eps if ns_eps is None else ns_eps

  def init_fn(params):
    ns_coeffs_ = jnp.asarray(ns_coeffs)
    if ns_coeffs_.ndim > 2 or ns_coeffs_.shape[-1] != 3:
      raise ValueError(f"ns_coeffs must have shape (3,) or (n, 3), got {ns_coeffs_.shape}")
    if ns_coeffs_.ndim == 2:
      if ns_coeffs_.shape[0] < ns_steps:
        raise ValueError(f"Not enough coeffs to perform {ns_steps} steps")
      ns_coeffs_ = ns_coeffs_[-ns_steps:]
    return MuonState(
        count=jnp.zeros([], jnp.int32),
        mu=optax.tree.zeros_like(params, dtype=mu_dtype),
        ns_coeffs=ns_coeffs_,
    )

  def update_fn(updates, state, params=None):
    del params
    count_inc = optax.safe_increment(state.count)
    if momentum_style == "megatron":
      mu = jax.tree.map(lambda m, g: beta * m + g, state.mu, updates)
      mu_hat = jax.tree.map(lambda m, g: g + beta * m, mu, updates) if nesterov else mu
    else:
      mu = optax.tree.update_moment(updates, state.mu, beta, 1)
      if nesterov:
        mu_hat = jax.tree.map(
            lambda m, g: beta * m + (1 - beta) * g,
            optax.tree.bias_correction(mu, beta, optax.safe_increment(count_inc)),
            optax.tree.bias_correction(updates, beta, count_inc),
        )
      else:
        mu_hat = optax.tree.bias_correction(mu, beta, count_inc)

    def _run_orth(mu_hat_in, ns_coeffs_in):
      def ns(block, dim_nums, out_pspec=None, cast_out=True):
        return orthogonalize(
            block,
            dim_nums,
            ns_coeffs_in,
            ns_steps,
            ns_eps,
            compute_dtype=ns_dtype,
            shard_batch=ns_shard_batch,
            eps_in_float32=ns_eps_in_float32,
            out_pspec=out_pspec,
            cast_out=cast_out,
        )

      if batch_orthogonalize:
        return _batch_orthogonalize_tree(
            specs(mu_hat_in),
            mu_hat_in,
            param_pspecs(mu_hat_in) if param_pspecs is not None else None,
            ns_coeffs=ns_coeffs_in,
            ns_steps=ns_steps,
            ns_eps=ns_eps,
            ns_dtype=ns_dtype,
            ns_shard_batch=ns_shard_batch,
            ns_eps_in_float32=ns_eps_in_float32,
            max_batch_to_merge=batch_max_merged,
        )
      if param_pspecs is not None:
        return jax.tree.map(
            lambda spec, x, pspec: _map_blocks(ns, x, spec, out_pspec=pspec),
            specs(mu_hat_in),
            mu_hat_in,
            param_pspecs(mu_hat_in),
            is_leaf=lambda v: _is_spec_leaf(v) or isinstance(v, PartitionSpec) or v is None,
        )
      return jax.tree.map(lambda spec, x: _map_blocks(ns, x, spec), specs(mu_hat_in), mu_hat_in, is_leaf=_is_spec_leaf)

    if _is_explicit_mesh():
      out_shardings = jax.tree.map(
          lambda v: getattr(jax.typeof(v), "sharding", None) if isinstance(v, jax.Array) else None,
          mu_hat,
          is_leaf=lambda v: v is None or isinstance(v, (optax.MaskedNode, jax.Array)),
      )
      new_updates = jax.sharding.auto_axes(_run_orth, out_sharding=out_shardings)(mu_hat, state.ns_coeffs)
    else:
      new_updates = _run_orth(mu_hat, state.ns_coeffs)
    return new_updates, MuonState(count=count_inc, mu=optax.tree.cast(mu, mu_dtype), ns_coeffs=state.ns_coeffs)

  return optax.GradientTransformation(init_fn, update_fn)


def scale_by_adam_megatron_eps(
    b1: float = 0.9,
    b2: float = 0.999,
    eps: float = 1e-8,
    eps_root: float = 0.0,
    mu_dtype: Optional[Any] = None,
    *,
    nesterov: bool = False,
) -> optax.GradientTransformation:
  """optax.scale_by_adam with eps added where the AdamW branch of Megatron-LM's Muon adds it.

  Megatron-LM's Muon adds eps to sqrt(nu) before the bias corrections, m / (sqrt(nu) + eps) *
  sqrt(1 - b2^t) / (1 - b1^t), i.e. optax's mu_hat / (sqrt(nu_hat) + eps) with eps / sqrt(1 - b2^t) in place of
  eps. Nesterov and eps_root act as in optax; the state is optax's ScaleByAdamState.
  """
  mu_dtype = _canonicalize_dtype(mu_dtype)

  def init_fn(params):
    return optax.ScaleByAdamState(
        count=jnp.zeros([], jnp.int32),
        mu=optax.tree.zeros_like(params, dtype=mu_dtype),
        nu=optax.tree.zeros_like(params),
    )

  def update_fn(updates, state, params=None):
    del params
    mu = optax.tree.update_moment(updates, state.mu, b1, 1)
    nu = optax.tree.update_moment_per_elem_norm(updates, state.nu, b2, 2)
    count_inc = optax.safe_increment(state.count)
    if nesterov:
      mu_hat = jax.tree.map(
          lambda m, g: b1 * m + (1 - b1) * g,
          optax.tree.bias_correction(mu, b1, optax.safe_increment(count_inc)),
          optax.tree.bias_correction(updates, b1, count_inc),
      )
    else:
      mu_hat = optax.tree.bias_correction(mu, b1, count_inc)
    nu_hat = optax.tree.bias_correction(nu, b2, count_inc)
    eps_hat = eps / jnp.sqrt(1 - b2**count_inc)
    new_updates = jax.tree.map(
        lambda m, v: None if m is None else m / (jnp.sqrt(v + eps_root) + eps_hat.astype(v.dtype)),
        mu_hat,
        nu_hat,
        is_leaf=lambda x: x is None,
    )
    mu = optax.tree.cast(mu, mu_dtype)
    nu = optax.tree.cast_like(nu, state.nu)
    return new_updates, optax.ScaleByAdamState(count=count_inc, mu=mu, nu=nu)

  return optax.GradientTransformation(init_fn, update_fn)


def split_muon(
    learning_rate: optax.ScalarOrSchedule,
    specs: Any,
    *,
    ns_coeffs,
    ns_steps: int = 5,
    beta: float = 0.95,
    eps: float = 1e-8,
    weight_decay: float = 0.0,
    weight_decay_mask: Optional[Any] = None,
    mu_dtype: Optional[Any] = None,
    nesterov: bool = True,
    momentum_style: Literal["optax", "megatron"] = "optax",
    consistent_rms: Optional[float] = None,
    adam_b1: float = 0.9,
    adam_b2: float = 0.999,
    adam_eps_root: float = 0.0,
    adam_weight_decay: float = 0.0,
    adam_nesterov: bool = True,
    adam_weight_decay_mask: Optional[Any] = None,
    adam_eps_placement: Literal["optax", "megatron"] = "optax",
    ns_dtype: Optional[Any] = None,
    ns_eps: Optional[float] = None,
    ns_shard_batch: bool = True,
    ns_eps_in_float32: bool = False,
    param_pspecs: Optional[Any] = None,
    batch_orthogonalize: bool = False,
    batch_max_merged: int = 65536,
) -> optax.GradientTransformation:
  """Muon on the parameters with a spec in `specs` (a tree of MuonDimensionNumbers / MuonSplit / None), AdamW on
  the rest. With the defaults the state tree and the updates match optax.contrib.muon.

  adam_eps_placement "optax" is optax.adamw; "megatron" adds eps as the AdamW branch of Megatron-LM's Muon does
  (`scale_by_adam_megatron_eps`), with the same state tree.
  """
  if adam_eps_placement == "optax":
    adam = optax.adamw(
        learning_rate=learning_rate,
        b1=adam_b1,
        b2=adam_b2,
        eps=eps,
        eps_root=adam_eps_root,
        weight_decay=adam_weight_decay,
        mu_dtype=mu_dtype,
        nesterov=adam_nesterov,
        mask=adam_weight_decay_mask,
    )
  elif adam_eps_placement == "megatron":
    # The chain of optax.adamw, so that the optimizer state does not depend on the placement.
    adam = optax.chain(
        scale_by_adam_megatron_eps(adam_b1, adam_b2, eps, adam_eps_root, mu_dtype, nesterov=adam_nesterov),
        optax.add_decayed_weights(adam_weight_decay, adam_weight_decay_mask),
        optax.scale_by_learning_rate(learning_rate),
    )
  else:
    raise ValueError(f"adam_eps_placement must be 'optax' or 'megatron', got {adam_eps_placement!r}.")

  def param_labels(params):
    resolved_specs = specs(params) if callable(specs) else specs
    return jax.tree.map(
        lambda spec, x: jax.tree.map(lambda _: "adam" if spec is None else "muon", x),
        resolved_specs,
        params,
        is_leaf=is_muon_spec,
    )

  def muon_specs(params):
    # The Muon branch sees MaskedNode() at the Adam leaves (see `optax.partition`).
    resolved_specs = specs(params) if callable(specs) else specs
    mask = jax.tree.map(lambda label: label == "muon", param_labels(params))
    return jax.tree.map(
        lambda spec, submask: jax.tree.map(lambda m: spec if m else optax.MaskedNode(), submask),
        resolved_specs,
        mask,
        is_leaf=lambda x: is_muon_spec(x) or isinstance(x, optax.MaskedNode),
    )

  def muon_pspecs(params):
    if param_pspecs is None:
      return jax.tree.map(lambda _: None, params)
    resolved_pspecs = param_pspecs(params) if callable(param_pspecs) else param_pspecs
    mask = jax.tree.map(lambda label: label == "muon", param_labels(params))
    return jax.tree.map(
        lambda ps, submask: jax.tree.map(lambda m: ps if m else optax.MaskedNode(), submask),
        resolved_pspecs,
        mask,
        is_leaf=lambda x: isinstance(x, (PartitionSpec, optax.MaskedNode)) or x is None,
    )

  return optax.partition(
      transforms={
          "muon": optax.chain(
              scale_by_split_muon(
                  muon_specs,
                  ns_coeffs=ns_coeffs,
                  ns_steps=ns_steps,
                  beta=beta,
                  eps=eps,
                  mu_dtype=mu_dtype,
                  nesterov=nesterov,
                  momentum_style=momentum_style,
                  ns_dtype=ns_dtype,
                  ns_eps=ns_eps,
                  ns_shard_batch=ns_shard_batch,
                  ns_eps_in_float32=ns_eps_in_float32,
                  param_pspecs=muon_pspecs if param_pspecs is not None else None,
                  batch_orthogonalize=batch_orthogonalize,
                  batch_max_merged=batch_max_merged,
              ),
              scale_by_split_shape(muon_specs, consistent_rms),
              optax.add_decayed_weights(weight_decay, weight_decay_mask),
              optax.scale_by_learning_rate(learning_rate),
          ),
          "adam": adam,
      },
      param_labels=param_labels,
  )
