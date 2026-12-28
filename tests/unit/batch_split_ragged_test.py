# Copyright 2023-2026 Google LLC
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

"""Multi-device CPU unit tests for `maxtext.layers.batch_split_ragged` primitives."""

import contextlib
import functools
import math
import os
import re
import types
from unittest import mock

os.environ.setdefault("XLA_FLAGS", "--xla_force_host_platform_device_count=8")

from absl.testing import absltest
from absl.testing import parameterized
from flax import nnx
from flax.linen import partitioning as nn_partitioning
import jax
import jax.numpy as jnp
from jax.sharding import AbstractDevice, AbstractMesh, AxisType, NamedSharding
from jax.sharding import PartitionSpec as P
from maxtext.configs import pyconfig
from maxtext.kernels import sort_activations
from maxtext.layers import batch_split_ragged
from maxtext.layers import moe
from maxtext.layers.initializers import nd_dense_init
from maxtext.utils import maxtext_utils
import numpy as np
import pytest
from tests.utils.cpu_ragged_all_to_all import register_cpu_ragged_all_to_all
from tests.utils.test_helpers import get_test_config_path


def _nan_empty(shape, dtype=jnp.float32, **kwargs):
  """Stand-in for `jax.lax.empty` filling uninitialized buffers with NaN (all-1 bits for ints)."""
  del kwargs
  dt = jnp.dtype(dtype)
  if jnp.issubdtype(dt, jnp.integer):
    fill = -1 if jnp.issubdtype(dt, jnp.signedinteger) else jnp.iinfo(dt).max
    return jnp.full(shape, fill, dtype=dt)
  return jnp.full(shape, jnp.nan, dtype=dt)


def _make_poison_empty(byte_val: int):
  """Returns a `jax.lax.empty` stand-in injecting raw `byte_val` for 1B types, `0xFFFF` for 2B, NaN for f32."""

  def _poison(shape, dtype=jnp.float32, **kwargs):
    del kwargs
    dt = jnp.dtype(dtype)
    if dt.itemsize == 1:
      return jax.lax.bitcast_convert_type(jnp.full(shape, byte_val, dtype=jnp.uint8), dt)
    if dt.itemsize == 2:
      return jax.lax.bitcast_convert_type(jnp.full(shape, 0xFFFF, dtype=jnp.uint16), dt)
    return _nan_empty(shape, dt)

  return _poison


def _find_r2a_buf_producers(jaxpr, rows: int, min_cols: int) -> list[str]:
  """Returns defining primitive names of 2D `ragged_all_to_all` receive buffers `(rows, >= min_cols)`."""
  inner = jaxpr.jaxpr if hasattr(jaxpr, "jaxpr") else jaxpr
  defs = {v: eqn for eqn in inner.eqns for v in eqn.outvars}
  out = []
  for eqn in inner.eqns:
    if eqn.primitive is jax.lax.ragged_all_to_all_p:
      buf_var = eqn.invars[1]
      while buf_var in defs and defs[buf_var].primitive.name == "pvary":
        buf_var = defs[buf_var].invars[0]
      shape = buf_var.aval.shape
      if len(shape) == 2 and shape[0] == rows and shape[1] >= min_cols:
        out.append(defs[buf_var].primitive.name if buf_var in defs else "<arg>")
    for val in eqn.params.values():
      if hasattr(val, "jaxpr") or hasattr(val, "eqns"):
        out.extend(_find_r2a_buf_producers(val, rows, min_cols))
      elif isinstance(val, (tuple, list)):
        for item in val:
          if hasattr(item, "jaxpr") or hasattr(item, "eqns"):
            out.extend(_find_r2a_buf_producers(item, rows, min_cols))
  return out


_POST_R2A_PASSTHROUGH_OPS = frozenset(
    {"reshape", "pcast", "pvary", "convert_element_type", "mul", "div", "slice", "bitcast_convert_type"}
)


def _jaxpr_var_feeds_select(jp_inner, target_var) -> bool:
  """Returns True when `target_var` flows to a `select_n` op (directly or inside `jit`/`pjit`)."""
  consumers: dict = {}
  for e in jp_inner.eqns:
    for iv in e.invars:
      if isinstance(iv, jax.extend.core.Var):
        consumers.setdefault(iv, []).append(e)
  seen = set()
  stack = [target_var]
  while stack:
    cur = stack.pop()
    if cur in seen:
      continue
    seen.add(cur)
    for ceqn in consumers.get(cur, ()):
      pname = ceqn.primitive.name
      if pname == "select_n":
        return True
      if pname in ("jit", "pjit"):
        sub_jp = ceqn.params.get("jaxpr")
        sub_inner = sub_jp.jaxpr if hasattr(sub_jp, "jaxpr") else sub_jp
        if sub_inner is not None and any(
            ov is cur and _jaxpr_var_feeds_select(sub_inner, sv) for sv, ov in zip(sub_inner.invars, ceqn.invars)
        ):
          return True
      elif pname in _POST_R2A_PASSTHROUGH_OPS:
        stack.extend(ov for ov in ceqn.outvars if isinstance(ov, jax.extend.core.Var))
  return False


def _find_all_r2a_info(
    jaxpr,
    outer_prods: dict | None = None,
    outer_concats: dict | None = None,
) -> list[tuple[tuple[int, ...], jnp.dtype, str, bool, bool]]:
  """Returns `(operand_shape, operand_dtype, buf_producer, data_uses_concat, has_post_select)` per `ragged_all_to_all`."""
  inner = jaxpr.jaxpr if hasattr(jaxpr, "jaxpr") else jaxpr
  defs = {v: eqn for eqn in inner.eqns for v in eqn.outvars}
  outer_prods = outer_prods or {}
  outer_concats = outer_concats or {}

  def _resolve_prod(var) -> str:
    while (
        isinstance(var, jax.extend.core.Var) and var in defs and defs[var].primitive.name in {"pvary", "pcast", "reshape"}
    ):
      var = defs[var].invars[0]
    if isinstance(var, jax.extend.core.Var):
      if var in defs:
        return defs[var].primitive.name
      if var in outer_prods:
        return outer_prods[var]
    return "<arg>"

  def _data_uses_concat(var) -> bool:
    seen = set()
    stack = [var]
    while stack:
      cur = stack.pop()
      if isinstance(cur, jax.extend.core.Literal) or cur in seen:
        continue
      seen.add(cur)
      if cur in outer_concats and outer_concats[cur]:
        return True
      if cur not in defs:
        continue
      src_eqn = defs[cur]
      if src_eqn.primitive.name == "concatenate":
        return True
      for iv in src_eqn.invars:
        aval = getattr(iv, "aval", None)
        if aval is None:
          continue
        # Ignore boolean masks (`_apply_unwritten_mask`) and 1D integer offset/index tensors
        # (`get_all_to_all_params`), while still catching widened uint8/uint16/f32 packed payloads.
        if jnp.issubdtype(aval.dtype, jnp.bool_):
          continue
        if jnp.issubdtype(aval.dtype, jnp.signedinteger) and len(aval.shape) <= 1:
          continue
        stack.append(iv)
    return False

  out = []
  for eqn in inner.eqns:
    if eqn.primitive is jax.lax.ragged_all_to_all_p:
      op_var = eqn.invars[0]
      out.append(
          (
              tuple(op_var.aval.shape),
              op_var.aval.dtype,
              _resolve_prod(eqn.invars[1]),
              _data_uses_concat(eqn.invars[0]) or _data_uses_concat(eqn.invars[1]),
              _jaxpr_var_feeds_select(inner, eqn.outvars[0]),
          )
      )
    sub_jaxprs = []
    for val in eqn.params.values():
      if hasattr(val, "jaxpr") or hasattr(val, "eqns"):
        sub_jaxprs.append(val)
      elif isinstance(val, (tuple, list)):
        for item in val:
          if hasattr(item, "jaxpr") or hasattr(item, "eqns"):
            sub_jaxprs.append(item)
    for sub in sub_jaxprs:
      sub_inner = sub.jaxpr if hasattr(sub, "jaxpr") else sub
      if len(sub_inner.invars) == len(eqn.invars):
        sub_prods = {sv: _resolve_prod(ov) for sv, ov in zip(sub_inner.invars, eqn.invars)}
        sub_concats = {sv: _data_uses_concat(ov) for sv, ov in zip(sub_inner.invars, eqn.invars)}
      else:
        sub_prods, sub_concats = None, None
      out.extend(_find_all_r2a_info(sub, sub_prods, sub_concats))
  return out


def _collect_jaxpr_eqns(jaxpr):
  """Yields all equations recursively across nested `Jaxpr` / `ClosedJaxpr` parameters."""
  inner = jaxpr.jaxpr if hasattr(jaxpr, "jaxpr") else jaxpr
  for eqn in inner.eqns:
    yield eqn
    for val in eqn.params.values():
      if hasattr(val, "eqns") or hasattr(val, "jaxpr"):
        yield from _collect_jaxpr_eqns(val)
      elif isinstance(val, (tuple, list)):
        for item in val:
          if hasattr(item, "eqns") or hasattr(item, "jaxpr"):
            yield from _collect_jaxpr_eqns(item)


def _dim_axes(entry) -> tuple[str, ...]:
  if entry is None or entry == P.UNCONSTRAINED:
    return ()
  if isinstance(entry, str):
    return (entry,)
  return tuple(ax for ax in entry if ax is not None and ax != P.UNCONSTRAINED)


def _mesh_coords_for_axes(mesh, axes: tuple[str, ...]) -> list[tuple[int, ...]]:
  """Returns per-device coordinates on `axes` in device order."""
  del axes
  return list(np.ndindex(*mesh.devices.shape))


def _dense_identity_reference(
    x: np.ndarray,
    w: np.ndarray,
    sel: np.ndarray,
    mask: np.ndarray | None,
    *,
    num_experts: int,
    ep_size: int,
    tok_axes: tuple[str, ...],
    ep_axis: str | tuple[str, ...],
    mesh,
    input_pspec: P,
    rbf: float,
    buffer_size: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
  """Analytical reference for `dispatch -> (y = x * w) -> combine` with optional drops.

  Returns `(out_ref, all_shards_group_sizes_ref, global_group_sizes_ref)` where
  group sizes have shape `(T, EP, EP)` and `(T, EP, E)` matching `RaggedA2AMeta`.
  """
  b_global, s_global, emb = x.shape
  k = sel.shape[-1]
  local_experts = num_experts // ep_size

  # Determine per-device token slices from `input_pspec[:2]`.
  batch_axes = _dim_axes(input_pspec[0])
  seq_axes = _dim_axes(input_pspec[1])
  batch_shards = int(np.prod([mesh.shape[a] for a in batch_axes])) if batch_axes else 1
  seq_shards = int(np.prod([mesh.shape[a] for a in seq_axes])) if seq_axes else 1
  b_loc = b_global // batch_shards
  s_loc = s_global // seq_shards

  ep_axes = _dim_axes(ep_axis) if ep_size > 1 else ()
  non_ep_tok_axes = tuple(ax for ax in tok_axes if ax not in ep_axes)
  axis_to_idx = {name: i for i, name in enumerate(mesh.axis_names)}

  # Group mesh coordinates by their non-EP token axes (each group forms one EP slice).
  ep_group_sizes = int(np.prod([mesh.shape[a] for a in ep_axes])) if ep_axes else 1
  if ep_size > 1:
    assert ep_group_sizes == ep_size

  out_ref = np.zeros((b_global, s_global, emb), dtype=np.float32)

  # Map each tok_axis tuple -> list of flat indices in [T].
  tok_shape = tuple(mesh.shape[a] for a in tok_axes)
  num_t = int(np.prod(tok_shape)) if tok_shape else 1
  ash_ref = np.zeros((num_t, ep_size, ep_size), dtype=np.int32)
  ggs_ref = np.zeros((num_t, ep_size, num_experts), dtype=np.int32)

  def _coord_slices(coord):
    b_idx = 0
    for ax in batch_axes:
      b_idx = b_idx * mesh.shape[ax] + coord[axis_to_idx[ax]]
    s_idx = 0
    for ax in seq_axes:
      s_idx = s_idx * mesh.shape[ax] + coord[axis_to_idx[ax]]
    t_idx = 0
    for ax in tok_axes:
      t_idx = t_idx * mesh.shape[ax] + coord[axis_to_idx[ax]]
    return (
        slice(b_idx * b_loc, (b_idx + 1) * b_loc),
        slice(s_idx * s_loc, (s_idx + 1) * s_loc),
        t_idx,
    )

  non_ep_shape = tuple(mesh.shape[a] for a in non_ep_tok_axes)
  ep_shape = tuple(mesh.shape[a] for a in ep_axes)

  for non_ep_coord in np.ndindex(*non_ep_shape) if non_ep_shape else [()]:
    # Collect per-EP-shard local tokens, counts, and kept masks.
    shard_records = []
    gs_ep = np.zeros((ep_size, num_experts), dtype=np.int32)
    ash_ep = np.zeros((ep_size, ep_size), dtype=np.int32)
    for ep_flat_idx, ep_coord in enumerate(np.ndindex(*ep_shape) if ep_shape else [()]):
      full_coord = [0] * len(mesh.axis_names)
      for a, v in zip(non_ep_tok_axes, non_ep_coord):
        full_coord[axis_to_idx[a]] = v
      for a, v in zip(ep_axes, ep_coord):
        full_coord[axis_to_idx[a]] = v
      b_sl, s_sl, t_idx = _coord_slices(tuple(full_coord))

      x_loc = x[b_sl, s_sl].astype(np.float32).reshape(b_loc * s_loc, emb)
      w_loc = w[b_sl, s_sl].astype(np.float32).reshape(b_loc * s_loc, k)
      sel_loc = sel[b_sl, s_sl].reshape(b_loc * s_loc, k)
      valid_loc = (sel_loc >= 0) & (sel_loc < num_experts)
      if mask is not None:
        mask_loc = mask[b_sl, s_sl].astype(bool).reshape(b_loc * s_loc, 1)
        valid_loc = valid_loc & mask_loc

      flat_sel = sel_loc.reshape(-1)
      flat_valid = valid_loc.reshape(-1)
      key = np.where(flat_valid, flat_sel, num_experts)
      sort_idx = np.argsort(key, kind="stable")
      gs = np.bincount(key, minlength=num_experts + 1)[:num_experts].astype(np.int32)
      gs_ep[ep_flat_idx] = gs
      ash_ep[ep_flat_idx] = gs.reshape(ep_size, local_experts).sum(-1)
      shard_records.append((b_sl, s_sl, t_idx, x_loc, w_loc, flat_valid, sort_idx))

    if rbf > 0.0:
      cumsum = np.cumsum(ash_ep, axis=0)
      clamped = np.minimum(cumsum, buffer_size)
      padded = np.concatenate([np.zeros((1, ep_size), dtype=np.int32), clamped], axis=0)
      kept_ep = np.diff(padded, axis=0)
    else:
      kept_ep = ash_ep

    for ep_flat_idx, (b_sl, s_sl, t_idx, x_loc, w_loc, flat_valid, sort_idx) in enumerate(shard_records):
      ash_ref[t_idx] = ash_ep
      ggs_ref[t_idx] = gs_ep
      out_loc = np.zeros((b_loc * s_loc, emb), dtype=np.float32)
      # In sorted order, shard `ep_flat_idx` sends `ash_ep[ep_flat_idx, dst]` slots per destination shard `dst`,
      # starting at offset `in_off[dst]`, and only the first `kept_ep[ep_flat_idx, dst]` slots survive truncation.
      in_off = 0
      for dst in range(ep_size):
        total_dst = int(ash_ep[ep_flat_idx, dst])
        kept_dst = int(kept_ep[ep_flat_idx, dst])
        for pos in range(in_off, in_off + kept_dst):
          orig_flat_slot = int(sort_idx[pos])
          tok_idx = orig_flat_slot // k
          k_idx = orig_flat_slot % k
          if flat_valid[orig_flat_slot]:
            out_loc[tok_idx] += x_loc[tok_idx] * w_loc[tok_idx, k_idx]
        in_off += total_dst
      out_ref[b_sl, s_sl] = out_loc.reshape((b_loc, s_loc, emb))

  return out_ref, ash_ref, ggs_ref


class _BatchSplitRaggedHelpers:
  """Shared `RoutedMoE` and input builders for CPU and TPU `batch_split_ragged` tests."""

  _MOE_CACHE: dict[tuple, tuple] = {}

  @staticmethod
  def _ep_by_t(specs: batch_split_ragged.RaggedSpecs, mesh: jax.sharding.Mesh) -> list[int]:
    """Returns the EP shard index for each token shard `0..t_size - 1`."""
    ep_axes = batch_split_ragged._dim_axes(specs.ep_axis) if specs.num_ep > 1 else ()  # pylint: disable=protected-access
    tok_shape = tuple(mesh.shape[a] for a in specs.tok_axes)
    ep_by_t = []
    for t_coord in np.ndindex(*tok_shape):
      ep_idx = 0
      for ax in ep_axes:
        ep_idx = ep_idx * mesh.shape[ax] + t_coord[specs.tok_axes.index(ax)]
      ep_by_t.append(ep_idx)
    return ep_by_t

  def _build_moe(
      self,
      *,
      ep: int = 2,
      fsdp: int = 2,
      tp: int = 1,
      dp: int = 1,
      num_experts: int = 8,
      topk: int = 2,
      emb_dim: int = 16,
      per_device_batch_size: float = 2.0,
      seq_len: int = 4,
      dtype: str = "float32",
      float32_gate_logits: bool = True,
      shard_mode: str = "explicit",
      check_vma: bool = False,
      ragged_buffer_factor: float = -1.0,
      use_ragged_sort: bool = False,
      dispatch_fwd_method: str = "",
      dispatch_bwd_method: str = "",
      combine_fwd_method: str = "",
      combine_bwd_method: str = "",
  ):
    """Builds and caches a small `RoutedMoE` and matching mesh/config for CPU tests."""
    base_devices = ep * fsdp * tp * dp
    n_dev = jax.device_count()
    if n_dev < base_devices or n_dev % base_devices != 0:
      self.skipTest(f"Requires a multiple of {base_devices} CPU devices, got {n_dev}.")
    # Scale FSDP across extra devices (e.g. 8-device runners) while keeping `dp=1` so `check_vma=True` stays valid.
    fsdp = fsdp * (n_dev // base_devices)
    key = (
        ep,
        fsdp,
        tp,
        dp,
        num_experts,
        topk,
        emb_dim,
        per_device_batch_size,
        seq_len,
        dtype,
        float32_gate_logits,
        shard_mode,
        check_vma,
        ragged_buffer_factor,
        use_ragged_sort,
        dispatch_fwd_method,
        dispatch_bwd_method,
        combine_fwd_method,
        combine_bwd_method,
    )
    if key not in self._MOE_CACHE:
      cfg = pyconfig.initialize(
          [None, get_test_config_path()],
          run_name="batch_split_ragged_test",
          enable_checkpointing=False,
          model_name="deepseek3-tiny",
          override_model_config=True,
          base_emb_dim=emb_dim,
          base_mlp_dim=emb_dim * 2,
          base_moe_mlp_dim=emb_dim,
          num_experts=num_experts,
          num_experts_per_tok=topk,
          n_routing_groups=2,
          topk_routing_group=1,
          per_device_batch_size=per_device_batch_size,
          max_target_length=seq_len,
          ici_data_parallelism=dp,
          ici_fsdp_parallelism=fsdp,
          ici_expert_parallelism=ep,
          ici_tensor_parallelism=tp,
          sparse_matmul=True,
          use_ring_of_experts=False,
          use_ragged_sort=use_ragged_sort,
          ragged_buffer_factor=float(ragged_buffer_factor),
          dtype=dtype,
          weight_dtype="float32",
          matmul_precision="highest",
          float32_gate_logits=float32_gate_logits,
          shard_mode=shard_mode,
          check_vma=check_vma,
          moe_quantize_dispatch_fwd_method=dispatch_fwd_method,
          moe_quantize_dispatch_bwd_method=dispatch_bwd_method,
          moe_quantize_combine_fwd_method=combine_fwd_method,
          moe_quantize_combine_bwd_method=combine_bwd_method,
          skip_jax_distributed_system=True,
      )
      mesh = maxtext_utils.get_mesh_from_config(cfg)
      with jax.set_mesh(mesh), nn_partitioning.axis_rules(cfg.logical_axis_rules):
        m = nnx.eval_shape(
            lambda: moe.RoutedMoE(
                config=cfg,
                num_experts=cfg.num_experts,
                num_experts_per_tok=cfg.num_experts_per_tok,
                mesh=mesh,
                kernel_init=nd_dense_init(1.0, "fan_in", "truncated_normal"),
                kernel_axes=("embed_moe", None),
                intermediate_dim=cfg.moe_mlp_dim,
                dtype=cfg.dtype,
                weight_dtype=cfg.weight_dtype,
                rngs=nnx.Rngs(params=0),
            )
        )
      self._MOE_CACHE[key] = (cfg, mesh, m)
    return self._MOE_CACHE[key]

  def _make_inputs(
      self,
      cfg,
      mesh,
      m,
      *,
      seed: int = 0,
      has_dens: bool = False,
      has_mask: bool = False,
      forced_sel: np.ndarray | None = None,
      spread_rows: bool = False,
      w_dtype: jnp.dtype | None = None,
      mask_np: np.ndarray | None = None,
  ):
    """Generates deterministic sharded `(x, route_in, specs)` test inputs."""
    rng = np.random.default_rng(seed)
    b = cfg.global_batch_size_to_train_on
    s = cfg.max_target_length
    emb = cfg.base_emb_dim
    k = cfg.num_experts_per_tok
    e = cfg.num_experts
    x_dtype = jnp.dtype(cfg.dtype)
    if w_dtype is None:
      w_dtype = jnp.float32 if cfg.float32_gate_logits else x_dtype

    x_np = rng.normal(size=(b, s, emb)).astype(np.float32)
    if spread_rows:
      scales = np.exp(rng.normal(scale=1.5, size=(b, s, 1))).astype(np.float32)
      x_np = x_np * scales
    w_np = rng.uniform(0.1, 1.5, size=(b, s, k)).astype(np.float32)
    if forced_sel is not None:
      sel_np = forced_sel.astype(np.int32)
    else:
      # Unique experts per token without replacement.
      sel_np = (
          np.stack([rng.choice(e, size=k, replace=False) for _ in range(b * s)], axis=0).reshape(b, s, k).astype(np.int32)
      )
    dens_np = rng.uniform(0.0, 1.0, size=(b, e)).astype(np.float32) if has_dens else None
    if has_mask and mask_np is None:
      mask_np = rng.uniform(size=(b, s)) > 0.25
      # Guarantee at least one True and one False token.
      mask_np[0, 0] = True
      mask_np[-1, -1] = False

    x = jnp.asarray(x_np, dtype=x_dtype)
    w = jnp.asarray(w_np, dtype=w_dtype)
    sel = jnp.asarray(sel_np, dtype=jnp.int32)
    dens = None if dens_np is None else jnp.asarray(dens_np, dtype=x_dtype)
    mask = None if mask_np is None else jnp.asarray(mask_np, dtype=jnp.bool_)

    with jax.set_mesh(mesh), nn_partitioning.axis_rules(cfg.logical_axis_rules):
      specs = batch_split_ragged.ragged_specs(m, x, has_dens=has_dens, has_mask=has_mask)
      if cfg.shard_mode.value == "explicit":
        x = jax.device_put(x, NamedSharding(mesh, specs.input_pspec))
        w = jax.device_put(w, NamedSharding(mesh, specs.gate_pspec))
        sel = jax.device_put(sel, NamedSharding(mesh, specs.gate_pspec))
        if dens is not None:
          dens = jax.device_put(dens, NamedSharding(mesh, specs.dens_pspec))
        if mask is not None:
          mask = jax.device_put(mask, NamedSharding(mesh, specs.mask_pspec))
    return x, (w, sel, dens, mask), specs


class BatchSplitRaggedTest(_BatchSplitRaggedHelpers, parameterized.TestCase):
  """Tests `batch_split_ragged` primitives on simulated multi-device CPU meshes."""

  @classmethod
  def setUpClass(cls):
    super().setUpClass()
    register_cpu_ragged_all_to_all()

  def test_no_module_level_moe_import(self):
    """`batch_split_ragged` must not hold a module-level import of `moe`."""
    self.assertNotIn("moe", batch_split_ragged.__dict__)

  @parameterized.named_parameters(
      ("ep2_explicit", 2, 2, "explicit", False, False),
      ("ep4_explicit", 4, 1, "explicit", False, True),
      ("ep2_auto", 2, 2, "auto", False, True),
      ("ep4_check_vma", 4, 1, "auto", True, False),
  )
  def test_identity_experts_dropless_parity(self, ep, fsdp, shard_mode, check_vma, has_dens):
    """`dispatch -> (y = x * w) -> combine` matches dense `sum_k w_k * x` for `rbf=-1`."""
    cfg, mesh, m = self._build_moe(
        ep=ep,
        fsdp=fsdp,
        shard_mode=shard_mode,
        check_vma=check_vma,
        ragged_buffer_factor=-1.0,
    )
    x, route_in, specs = self._make_inputs(cfg, mesh, m, seed=11, has_dens=has_dens)
    w, sel, dens, _ = route_in

    with jax.set_mesh(mesh), nn_partitioning.axis_rules(cfg.logical_axis_rules):

      def roundtrip(x_in, r_in):
        x_recv, x_scale, route_ag = batch_split_ragged.dispatch(m, x_in, r_in)
        w_recv, dens_ag, sel_ag, mask_ag, meta = route_ag
        # Mask valid rows before weighting so NaN-filled empty tails never poison 0 * NaN.
        valid_counts = jnp.sum(meta.all_shards_group_sizes, axis=1)  # [T, EP]
        total_valid = jnp.sum(valid_counts, axis=-1, keepdims=True)  # [T, 1]
        valid_recv = jnp.arange(x_recv.shape[1])[None, :] < total_valid
        x_safe = jnp.where(valid_recv[..., None], x_recv, jnp.zeros((), x_recv.dtype))
        y_recv = (x_safe.astype(jnp.float32) * w_recv[..., None]).astype(x_recv.dtype)
        out = batch_split_ragged.combine(m, y_recv, x_in, route_ag)
        return out, x_scale, dens_ag, sel_ag, mask_ag, meta

      with mock.patch("jax.lax.empty", side_effect=_nan_empty):
        out, x_scale, dens_ag, sel_ag, mask_ag, meta = jax.jit(roundtrip)(x, route_in)

    self.assertIsNone(x_scale)
    self.assertIsNone(mask_ag)
    np.testing.assert_array_equal(np.asarray(sel_ag), np.asarray(sel))
    if has_dens:
      np.testing.assert_array_equal(np.asarray(dens_ag), np.asarray(dens))
    else:
      self.assertIsNone(dens_ag)

    out_ref, ash_ref, ggs_ref = _dense_identity_reference(
        np.asarray(x),
        np.asarray(w),
        np.asarray(sel),
        None,
        num_experts=cfg.num_experts,
        ep_size=ep,
        tok_axes=specs.tok_axes,
        ep_axis=specs.ep_axis,
        mesh=mesh,
        input_pspec=specs.input_pspec,
        rbf=-1.0,
        buffer_size=specs.buffer_size,
    )
    np.testing.assert_array_equal(np.asarray(meta.all_shards_group_sizes), ash_ref)
    np.testing.assert_array_equal(np.asarray(meta.global_group_sizes), ggs_ref)
    np.testing.assert_allclose(np.asarray(out), out_ref, rtol=1e-5, atol=1e-5)

  @parameterized.named_parameters(
      ("ep2_rbf_0_5", 2, 2, 0.5, "explicit", False),
      ("ep4_rbf_0_5_check_vma", 4, 1, 0.5, "auto", True),
      ("ep4_rbf_1_0", 4, 1, 1.0, "explicit", False),
  )
  def test_identity_experts_forced_drops_contribute_zero(self, ep, fsdp, rbf, shard_mode, check_vma):
    """With `rbf > 0` and overflowing skew to shard 0, dropped slots contribute 0 without NaNs."""
    cfg, mesh, m = self._build_moe(
        ep=ep,
        fsdp=fsdp,
        shard_mode=shard_mode,
        check_vma=check_vma,
        ragged_buffer_factor=rbf,
    )
    b = cfg.global_batch_size_to_train_on
    s = cfg.max_target_length
    k = cfg.num_experts_per_tok
    # Route all tokens to experts (0, 1) on shard 0 so shard 0 overflows `buffer_size`.
    forced_sel = np.broadcast_to(np.arange(k, dtype=np.int32)[None, None, :], (b, s, k)).copy()
    x, route_in, specs = self._make_inputs(cfg, mesh, m, seed=23, forced_sel=forced_sel)
    w, sel, _, _ = route_in

    with jax.set_mesh(mesh), nn_partitioning.axis_rules(cfg.logical_axis_rules):

      def roundtrip(x_in, r_in):
        x_recv, _, route_ag = batch_split_ragged.dispatch(m, x_in, r_in)
        w_recv, _, _, _, meta = route_ag
        # No explicit mask here: `rbf > 0` must zero-init `x_recv` and `w_recv` directly.
        y_recv = (x_recv.astype(jnp.float32) * w_recv[..., None]).astype(x_recv.dtype)
        out = batch_split_ragged.combine(m, y_recv, x_in, route_ag)
        return out, meta

      with mock.patch("jax.lax.empty", side_effect=_nan_empty):
        out, meta = jax.jit(roundtrip)(x, route_in)

    out_np = np.asarray(out)
    self.assertTrue(np.all(np.isfinite(out_np)))
    out_ref, ash_ref, ggs_ref = _dense_identity_reference(
        np.asarray(x),
        np.asarray(w),
        np.asarray(sel),
        None,
        num_experts=cfg.num_experts,
        ep_size=ep,
        tok_axes=specs.tok_axes,
        ep_axis=specs.ep_axis,
        mesh=mesh,
        input_pspec=specs.input_pspec,
        rbf=rbf,
        buffer_size=specs.buffer_size,
    )
    np.testing.assert_array_equal(np.asarray(meta.all_shards_group_sizes), ash_ref)
    np.testing.assert_array_equal(np.asarray(meta.global_group_sizes), ggs_ref)
    # Confirm overflow actually happened and dropped tokens became exact zeros.
    self.assertGreater(int(ash_ref[0, :, 0].sum()), specs.buffer_size)
    self.assertGreater(int(np.sum(np.all(out_np == 0.0, axis=-1))), 0)
    np.testing.assert_allclose(out_np, out_ref, rtol=1e-5, atol=1e-5)

  @parameterized.named_parameters(
      ("ep2_dropless", 2, 2, -1.0, False, False),
      ("ep4_forced_drops_masked_dens", 4, 1, 0.5, True, True),
  )
  def test_dot_product_transpose_dispatch_and_combine(self, ep, fsdp, rbf, has_dens, has_mask):
    """`<dispatch(x, r), g> == <(x, r), dispatch_bwd(g)>` and `<combine(y), g> == <y, combine_bwd(g)>`."""
    cfg, mesh, m = self._build_moe(
        ep=ep,
        fsdp=fsdp,
        shard_mode="explicit",
        ragged_buffer_factor=rbf,
    )
    b = cfg.global_batch_size_to_train_on
    s = cfg.max_target_length
    k = cfg.num_experts_per_tok
    forced_sel = None
    if rbf > 0:
      forced_sel = np.broadcast_to(np.arange(k, dtype=np.int32)[None, None, :], (b, s, k)).copy()
      forced_sel[0, 0, 0] = -1  # Include explicit -1 slot alongside token_mask.
    x, route_in, specs = self._make_inputs(
        cfg,
        mesh,
        m,
        seed=31,
        has_dens=has_dens,
        has_mask=has_mask,
        forced_sel=forced_sel,
    )
    w, _, dens, _ = route_in

    rng = np.random.default_rng(99)
    t_size = int(np.prod([mesh.shape[a] for a in specs.tok_axes]))
    g_x_recv = jnp.asarray(rng.normal(size=(t_size, specs.buffer_size, cfg.base_emb_dim)), dtype=jnp.float32)
    g_w_recv = jnp.asarray(rng.normal(size=(t_size, specs.buffer_size)), dtype=jnp.float32)
    y_recv = jnp.asarray(rng.normal(size=(t_size, specs.buffer_size, cfg.base_emb_dim)), dtype=jnp.float32)
    g_out = jnp.asarray(rng.normal(size=(b, s, cfg.base_emb_dim)), dtype=jnp.float32)
    g_dens = jnp.asarray(rng.normal(size=(b, cfg.num_experts)), dtype=jnp.float32) if has_dens else None

    with jax.set_mesh(mesh), nn_partitioning.axis_rules(cfg.logical_axis_rules):
      g_x_recv = jax.device_put(g_x_recv, NamedSharding(mesh, specs.x_recv_pspec))
      g_w_recv = jax.device_put(g_w_recv, NamedSharding(mesh, specs.w_recv_pspec))
      y_recv = jax.device_put(y_recv, NamedSharding(mesh, specs.y_recv_pspec))
      g_out = jax.device_put(g_out, NamedSharding(mesh, specs.output_pspec))
      if g_dens is not None:
        g_dens = jax.device_put(g_dens, NamedSharding(mesh, specs.dens_pspec))

      def run_checks(x_in, r_in, g_xr, g_wr, g_d, y_r, g_o):  # pylint: disable=too-many-positional-arguments
        x_recv, _, route_ag = batch_split_ragged.dispatch(m, x_in, r_in)
        w_recv, dens_ag, _, _, _ = route_ag
        g_r_ag_diff = (g_wr, g_d) if has_dens else (g_wr,)
        g_x, g_r_in_diff = batch_split_ragged.dispatch_bwd(m, x_in, r_in, g_xr, g_r_ag_diff, route_ag)

        c_out = batch_split_ragged.combine(m, y_r, x_in, route_ag)
        g_y_recv = batch_split_ragged.combine_bwd(m, g_o, x_in, route_ag)
        return x_recv, w_recv, dens_ag, g_x, g_r_in_diff, c_out, g_y_recv

      x_recv, w_recv, dens_ag, g_x, g_r_in_diff, c_out, g_y_recv = jax.jit(run_checks)(
          x, route_in, g_x_recv, g_w_recv, g_dens, y_recv, g_out
      )

    lhs_disp = float(jnp.sum(x_recv * g_x_recv) + jnp.sum(w_recv * g_w_recv))
    rhs_disp = float(jnp.sum(x * g_x) + jnp.sum(w * g_r_in_diff[0]))
    if has_dens:
      lhs_disp += float(jnp.sum(dens_ag * g_dens))
      rhs_disp += float(jnp.sum(dens * g_r_in_diff[1]))
    self.assertAlmostEqual(lhs_disp, rhs_disp, delta=max(abs(lhs_disp), 1.0) * 1e-4)

    lhs_comb = float(jnp.sum(c_out * g_out))
    rhs_comb = float(jnp.sum(y_recv * g_y_recv))
    self.assertAlmostEqual(lhs_comb, rhs_comb, delta=max(abs(lhs_comb), 1.0) * 1e-4)

  @parameterized.named_parameters(
      ("f32_unquantized", "float32", True, "", ""),
      ("bf16_weights_unquantized", "bfloat16", False, "", ""),
      ("bf16_fp8_rowwise_dispatch", "bfloat16", False, "rowwise", "rowwise"),
  )
  def test_dispatch_bwd_matches_jax_vjp(self, dtype, f32_gate, disp_fwd_m, disp_bwd_m):
    """Explicit `dispatch_bwd` matches `jax.vjp(dispatch)` (and `eval_shape` probe succeeds)."""
    cfg, mesh, m = self._build_moe(
        ep=4,
        fsdp=1,
        dtype=dtype,
        float32_gate_logits=f32_gate,
        shard_mode="explicit",
        ragged_buffer_factor=0.75,
        dispatch_fwd_method=disp_fwd_m,
        dispatch_bwd_method=disp_bwd_m,
    )
    x, route_in, specs = self._make_inputs(cfg, mesh, m, seed=41, has_dens=True, has_mask=True, spread_rows=True)
    w, sel, dens, mask = route_in
    rng = np.random.default_rng(42)
    t_size = int(np.prod([mesh.shape[a] for a in specs.tok_axes]))
    g_x_recv = jax.device_put(
        jnp.asarray(rng.normal(size=(t_size, specs.buffer_size, cfg.base_emb_dim)), dtype=x.dtype),
        NamedSharding(mesh, specs.x_recv_pspec),
    )
    g_w_recv = jax.device_put(
        jnp.asarray(rng.normal(size=(t_size, specs.buffer_size)), dtype=jnp.float32),
        NamedSharding(mesh, specs.w_recv_pspec),
    )
    g_dens = jax.device_put(
        jnp.asarray(rng.normal(size=dens.shape), dtype=dens.dtype),
        NamedSharding(mesh, specs.dens_pspec),
    )

    with jax.set_mesh(mesh), nn_partitioning.axis_rules(cfg.logical_axis_rules):

      def _run(x_in, w_in, d_in, g_xr, g_wr, g_d):  # pylint: disable=too-many-positional-arguments
        r_in = (w_in, sel, d_in, mask)

        def _disp_diff(x_, w_, d_):
          xv, _, rag = batch_split_ragged.dispatch(m, x_, (w_, sel, d_, mask))
          return xv, rag[0], rag[1]

        (_, _, _), vjp_fn = jax.vjp(_disp_diff, x_in, w_in, d_in)
        g_x_vjp, g_w_vjp, g_d_vjp = vjp_fn((g_xr, g_wr, g_d))

        _, _, rag_full = batch_split_ragged.dispatch(m, x_in, r_in)
        g_x_exp, (g_w_exp, g_d_exp) = batch_split_ragged.dispatch_bwd(m, x_in, r_in, g_xr, (g_wr, g_d), rag_full)
        return (g_x_exp, g_w_exp, g_d_exp), (g_x_vjp, g_w_vjp, g_d_vjp)

      # Probe under `eval_shape` (as `_probe_replicated_reduction_axes` does).
      abs_out = jax.eval_shape(_run, x, w, dens, g_x_recv, g_w_recv, g_dens)
      self.assertEqual(abs_out[0][0].dtype, abs_out[1][0].dtype)
      self.assertEqual(abs_out[0][1].dtype, abs_out[1][1].dtype)

      (g_x_exp, g_w_exp, g_d_exp), (g_x_vjp, g_w_vjp, g_d_vjp) = jax.jit(_run)(x, w, dens, g_x_recv, g_w_recv, g_dens)

    self.assertEqual(g_x_exp.dtype, x.dtype)
    self.assertEqual(g_w_exp.dtype, w.dtype)
    self.assertEqual(g_d_exp.dtype, dens.dtype)
    np.testing.assert_allclose(np.asarray(g_x_exp, np.float32), np.asarray(g_x_vjp, np.float32), rtol=0.0, atol=0.0)
    np.testing.assert_allclose(np.asarray(g_w_exp, np.float32), np.asarray(g_w_vjp, np.float32), rtol=0.0, atol=0.0)
    np.testing.assert_allclose(np.asarray(g_d_exp, np.float32), np.asarray(g_d_vjp, np.float32), rtol=0.0, atol=0.0)

  def test_dispatch_bwd_fixed_eval_shape_vjp_probe(self):
    """`jax.eval_shape` of `jax.vjp(dispatch)` with `fixed,16.0`/`fixed,1024.0` matches explicit `dispatch_bwd`."""
    cfg, mesh, m = self._build_moe(
        ep=4,
        fsdp=1,
        dtype="bfloat16",
        float32_gate_logits=False,
        shard_mode="explicit",
        ragged_buffer_factor=1.5,
        dispatch_fwd_method="fixed,16.0",
        dispatch_bwd_method="fixed,1024.0",
    )
    x, route_in, specs = self._make_inputs(cfg, mesh, m, seed=45, has_dens=True, has_mask=True)
    w, sel, dens, mask = route_in
    t_size = int(np.prod([mesh.shape[a] for a in specs.tok_axes]))
    g_x_recv = jax.ShapeDtypeStruct((t_size, specs.buffer_size, cfg.base_emb_dim), x.dtype)
    g_w_recv = jax.ShapeDtypeStruct((t_size, specs.buffer_size), jnp.float32)
    g_dens = jax.ShapeDtypeStruct(dens.shape, dens.dtype)

    with jax.set_mesh(mesh), nn_partitioning.axis_rules(cfg.logical_axis_rules):

      def _probe(x_in, w_in, d_in, g_xr, g_wr, g_d):  # pylint: disable=too-many-positional-arguments
        def _disp_diff(x_, w_, d_):
          xv, _, rag = batch_split_ragged.dispatch(m, x_, (w_, sel, d_, mask))
          return xv, rag[0], rag[1]

        _, vjp_fn = jax.vjp(_disp_diff, x_in, w_in, d_in)
        g_x_vjp, g_w_vjp, g_d_vjp = vjp_fn((g_xr, g_wr, g_d))

        _, _, rag_full = batch_split_ragged.dispatch(m, x_in, (w_in, sel, d_in, mask))
        g_x_exp, (g_w_exp, g_d_exp) = batch_split_ragged.dispatch_bwd(
            m, x_in, (w_in, sel, d_in, mask), g_xr, (g_wr, g_d), rag_full
        )
        return (g_x_exp, g_w_exp, g_d_exp), (g_x_vjp, g_w_vjp, g_d_vjp)

      exp_abs, vjp_abs = jax.eval_shape(_probe, x, w, dens, g_x_recv, g_w_recv, g_dens)

    for got, want in zip(exp_abs, vjp_abs, strict=True):
      self.assertEqual(got.shape, want.shape)
      self.assertEqual(got.dtype, want.dtype)
      self.assertEqual(got.sharding, want.sharding)

  @parameterized.named_parameters(
      ("minus_one_only", False, True),
      ("token_mask_only", True, False),
      ("both_mask_and_minus_one", True, True),
  )
  def test_token_mask_and_minus_one_excluded_from_group_sizes(self, use_token_mask, use_minus_one):
    """Masked tokens and `-1` slots are excluded from group sizes and contribute 0."""
    cfg, mesh, m = self._build_moe(ep=4, fsdp=1, shard_mode="explicit", ragged_buffer_factor=-1.0)
    b = cfg.global_batch_size_to_train_on
    s = cfg.max_target_length
    k = cfg.num_experts_per_tok
    e = cfg.num_experts
    rng = np.random.default_rng(55)
    sel_np = (
        np.stack([rng.choice(e, size=k, replace=False) for _ in range(b * s)], axis=0).reshape(b, s, k).astype(np.int32)
    )
    if use_minus_one:
      # Mix single-slot -1 and full-token -1.
      sel_np[0, 1, 0] = -1
      sel_np[-1, 0, :] = -1
    mask_np = None
    if use_token_mask:
      mask_np = np.ones((b, s), dtype=bool)
      mask_np[1, 2] = False
      mask_np[-2, -1] = False

    x, route_in, specs = self._make_inputs(
        cfg, mesh, m, seed=56, has_mask=use_token_mask, forced_sel=sel_np, mask_np=mask_np
    )
    w, sel, _, mask = route_in

    with jax.set_mesh(mesh), nn_partitioning.axis_rules(cfg.logical_axis_rules):

      def run(x_in, r_in):
        x_recv, _, route_ag = batch_split_ragged.dispatch(m, x_in, r_in)
        w_recv, _, _, _, meta = route_ag
        y_recv = x_recv * w_recv[..., None]
        out = batch_split_ragged.combine(m, y_recv, x_in, route_ag)
        g_x, (g_w,) = batch_split_ragged.dispatch_bwd(
            m, x_in, r_in, jnp.ones_like(x_recv), (jnp.ones_like(w_recv),), route_ag
        )
        return out, meta, g_x, g_w

      out, meta, g_x, g_w = jax.jit(run)(x, route_in)

    out_ref, ash_ref, ggs_ref = _dense_identity_reference(
        np.asarray(x),
        np.asarray(w),
        np.asarray(sel),
        None if mask is None else np.asarray(mask),
        num_experts=e,
        ep_size=4,
        tok_axes=specs.tok_axes,
        ep_axis=specs.ep_axis,
        mesh=mesh,
        input_pspec=specs.input_pspec,
        rbf=-1.0,
        buffer_size=specs.buffer_size,
    )
    valid_slots = (sel_np >= 0) & (sel_np < e)
    if mask_np is not None:
      valid_slots = valid_slots & mask_np[..., None]

    # Sum of group sizes per EP slice equals total valid slots in that EP slice.
    for t_idx in range(ggs_ref.shape[0]):
      self.assertEqual(int(ggs_ref[t_idx].sum()), int(ash_ref[t_idx].sum()))
    self.assertEqual(int(np.sum(ggs_ref)) // 4, int(np.sum(valid_slots)))
    np.testing.assert_array_equal(np.asarray(meta.all_shards_group_sizes), ash_ref)
    np.testing.assert_array_equal(np.asarray(meta.global_group_sizes), ggs_ref)
    np.testing.assert_allclose(np.asarray(out), out_ref, rtol=1e-5, atol=1e-5)

    # Invalid slots receive exact zero gradient in dispatch_bwd.
    g_w_np = np.asarray(g_w)
    np.testing.assert_array_equal(g_w_np[~valid_slots], 0.0)
    fully_invalid_tokens = ~np.any(valid_slots, axis=-1)
    np.testing.assert_array_equal(np.asarray(g_x)[fully_invalid_tokens], 0.0)

  def _assert_sharding_matches(self, arr: jax.Array, mesh, expected_pspec: P, shard_mode: str, label: str):
    """Verifies `arr.sharding` matches `expected_pspec` under explicit or auto shard mode."""
    expected = NamedSharding(mesh, expected_pspec)
    self.assertTrue(
        arr.sharding.is_equivalent_to(expected, arr.ndim),
        f"{label}: {arr.sharding} not equivalent to {expected} for ndim={arr.ndim}",
    )
    if shard_mode == "explicit":
      self.assertEqual(arr.sharding, expected, label)
    else:
      # Auto-mode GSPMD strips trailing replicated (`None`) axes from `PartitionSpec`.
      padded_spec = tuple(arr.sharding.spec) + (None,) * (arr.ndim - len(arr.sharding.spec))
      self.assertEqual(padded_spec, tuple(expected_pspec), label)

  @parameterized.named_parameters(
      ("ep2_rowwise", 2, "rowwise"),
      ("ep4_rowwise", 4, "rowwise"),
      ("ep2_fixed", 2, "fixed"),
      ("ep4_fixed", 4, "fixed"),
  )
  def test_fp8_wire_close_to_bf16(self, ep, mode):
    """FP8 `'rowwise'` and `'fixed'` wires across all 4 legs track unquantized BF16 in fwd and bwd."""
    fsdp = 4 // ep
    if mode == "rowwise":
      fwd_method = bwd_method = "rowwise"
      spread_rows = True
    else:
      fwd_method = "fixed,16.0"
      bwd_method = "fixed,1024.0"
      spread_rows = False
    cfg_ref, mesh, m_ref = self._build_moe(
        ep=ep,
        fsdp=fsdp,
        emb_dim=64,
        dtype="bfloat16",
        float32_gate_logits=False,
        shard_mode="explicit",
        ragged_buffer_factor=-1.0,
    )
    cfg_q, _, m_q = self._build_moe(
        ep=ep,
        fsdp=fsdp,
        emb_dim=64,
        dtype="bfloat16",
        float32_gate_logits=False,
        shard_mode="explicit",
        ragged_buffer_factor=-1.0,
        dispatch_fwd_method=fwd_method,
        dispatch_bwd_method=bwd_method,
        combine_fwd_method=fwd_method,
        combine_bwd_method=bwd_method,
    )
    x, route_in, specs = self._make_inputs(cfg_ref, mesh, m_ref, seed=71, spread_rows=spread_rows)
    rng = np.random.default_rng(72)
    g_out = jax.device_put(
        jnp.asarray(rng.normal(size=x.shape), dtype=jnp.bfloat16),
        NamedSharding(mesh, specs.output_pspec),
    )

    def _run(m_obj, cfg_obj):
      with jax.set_mesh(mesh), nn_partitioning.axis_rules(cfg_obj.logical_axis_rules):

        def fn(x_in, r_in, g_o):
          x_recv, _, route_ag = batch_split_ragged.dispatch(m_obj, x_in, r_in)
          w_recv = route_ag[0]
          y_recv = (x_recv.astype(jnp.float32) * w_recv[..., None]).astype(x_recv.dtype)
          out = batch_split_ragged.combine(m_obj, y_recv, x_in, route_ag)
          g_y_recv = batch_split_ragged.combine_bwd(m_obj, g_o, x_in, route_ag)
          # Differentiate y_recv = x_recv * w_recv w.r.t. x_recv and w_recv.
          g_x_recv = (g_y_recv.astype(jnp.float32) * w_recv[..., None]).astype(x_recv.dtype)
          g_w_recv = jnp.sum(g_y_recv.astype(jnp.float32) * x_recv.astype(jnp.float32), axis=-1)
          g_x, (g_w,) = batch_split_ragged.dispatch_bwd(m_obj, x_in, r_in, g_x_recv, (g_w_recv,), route_ag)
          return out, g_y_recv, g_x, g_w

        return jax.jit(fn)(x, route_in, g_out)

    out_ref, gy_ref, gx_ref, gw_ref = _run(m_ref, cfg_ref)
    out_q, gy_q, gx_q, gw_q = _run(m_q, cfg_q)

    def _rel_err(got, want):
      g32 = np.asarray(got, np.float32)
      w32 = np.asarray(want, np.float32)
      return float(np.linalg.norm(g32 - w32) / max(np.linalg.norm(w32), 1e-30))

    for name, got, want, tol in [
        ("out", out_q, out_ref, 0.06),
        ("combine_bwd", gy_q, gy_ref, 0.09),
        ("dispatch_bwd_x", gx_q, gx_ref, 0.09),
        ("dispatch_bwd_w", gw_q, gw_ref, 0.18),
    ]:
      err = _rel_err(got, want)
      self.assertGreater(err, 0.0, f"{mode} {name} unexpectedly identical to unquantized")
      self.assertLess(err, tol, f"{mode} {name} FP8 wire rel err too large: {err}")

  @parameterized.named_parameters(
      ("ep2_fsdp2_explicit", 2, 2, 1, "explicit", False),
      ("ep2_fsdp2_auto", 2, 2, 1, "auto", False),
      ("ep2_fsdp2_check_vma", 2, 2, 1, "auto", True),
      ("ep4_fsdp1_explicit", 4, 1, 1, "explicit", False),
      ("ep4_fsdp1_auto", 4, 1, 1, "auto", False),
      ("ep4_fsdp1_check_vma", 4, 1, 1, "auto", True),
      ("ep2_fsdp1_tp2_explicit", 2, 1, 2, "explicit", False),
  )
  def test_output_shardings_match_ragged_specs(self, ep, fsdp, tp, shard_mode, check_vma):
    """All primitive outputs match `ragged_specs` across EP=2/4, explicit/auto, check_vma, and TP."""
    cfg, mesh, m = self._build_moe(
        ep=ep,
        fsdp=fsdp,
        tp=tp,
        shard_mode=shard_mode,
        check_vma=check_vma,
        ragged_buffer_factor=1.5,
    )
    x, route_in, specs = self._make_inputs(cfg, mesh, m, seed=81, has_dens=True, has_mask=True)
    b = cfg.global_batch_size_to_train_on
    s = cfg.max_target_length
    emb = cfg.base_emb_dim
    t_size = int(np.prod([mesh.shape[a] for a in specs.tok_axes]))
    y_recv_in = jnp.zeros((t_size, specs.buffer_size, emb // tp), dtype=x.dtype)
    g_out_in = jnp.zeros((b, s, emb // tp), dtype=x.dtype)

    with jax.set_mesh(mesh), nn_partitioning.axis_rules(cfg.logical_axis_rules):
      if shard_mode == "explicit":
        y_recv_in = jax.device_put(y_recv_in, NamedSharding(mesh, specs.y_recv_pspec))
        g_out_in = jax.device_put(g_out_in, NamedSharding(mesh, specs.output_pspec))

      def run_all(x_in, r_in, y_in, g_o):
        x_recv, _, route_ag = batch_split_ragged.dispatch(m, x_in, r_in)
        w_recv, dens_ag, sel_ag, mask_ag, meta = route_ag
        c_out = batch_split_ragged.combine(m, y_in, x_in, route_ag)
        g_y_recv = batch_split_ragged.combine_bwd(m, g_o, x_in, route_ag)
        g_x, (g_w, g_d) = batch_split_ragged.dispatch_bwd(
            m, x_in, r_in, jnp.zeros_like(x_recv), (jnp.zeros_like(w_recv), jnp.zeros_like(dens_ag)), route_ag
        )
        return x_recv, w_recv, dens_ag, sel_ag, mask_ag, meta, c_out, g_y_recv, g_x, g_w, g_d

      x_recv, w_recv, dens_ag, sel_ag, mask_ag, meta, c_out, g_y_recv, g_x, g_w, g_d = jax.jit(run_all)(
          x, route_in, y_recv_in, g_out_in
      )

    if tp > 1:
      self.assertEqual(specs.output_pspec[2], "tensor")
      self.assertEqual(specs.y_recv_pspec[2], "tensor")
    self._assert_sharding_matches(x_recv, mesh, specs.x_recv_pspec, shard_mode, "x_recv")
    self._assert_sharding_matches(w_recv, mesh, specs.w_recv_pspec, shard_mode, "w_recv")
    self._assert_sharding_matches(dens_ag, mesh, specs.dens_pspec, shard_mode, "dens")
    self._assert_sharding_matches(sel_ag, mesh, specs.gate_pspec, shard_mode, "sel")
    self._assert_sharding_matches(mask_ag, mesh, specs.mask_pspec, shard_mode, "mask")
    self._assert_sharding_matches(
        meta.sort_indices, mesh, specs.meta_pspecs.sort_indices, shard_mode, "meta.sort_indices"
    )
    self._assert_sharding_matches(
        meta.all_shards_group_sizes,
        mesh,
        specs.meta_pspecs.all_shards_group_sizes,
        shard_mode,
        "meta.all_shards_group_sizes",
    )
    self._assert_sharding_matches(
        meta.global_group_sizes,
        mesh,
        specs.meta_pspecs.global_group_sizes,
        shard_mode,
        "meta.global_group_sizes",
    )
    self._assert_sharding_matches(c_out, mesh, specs.output_pspec, shard_mode, "combine_out")
    self._assert_sharding_matches(g_y_recv, mesh, specs.y_recv_pspec, shard_mode, "combine_bwd")
    self._assert_sharding_matches(g_x, mesh, specs.input_pspec, shard_mode, "dispatch_bwd_x")
    self._assert_sharding_matches(g_w, mesh, specs.gate_pspec, shard_mode, "dispatch_bwd_w")
    self._assert_sharding_matches(g_d, mesh, specs.dens_pspec, shard_mode, "dispatch_bwd_dens")

  def test_ragged_specs_rejects_batch_not_sharded_by_ep(self):
    """When batch=1 so EP is absent from `tok_axes`, `ragged_specs` raises `NotImplementedError`."""
    cfg, mesh, m = self._build_moe(ep=2, fsdp=2, shard_mode="explicit")
    x_decode = jax.ShapeDtypeStruct((1, cfg.max_target_length, cfg.base_emb_dim), jnp.float32)
    with jax.set_mesh(mesh), nn_partitioning.axis_rules(cfg.logical_axis_rules):
      with self.assertRaisesRegex(NotImplementedError, "EP axes"):
        batch_split_ragged.ragged_specs(m, x_decode, has_dens=False, has_mask=False)

  @parameterized.parameters(-1.0, 0.5, 2.0)
  def test_ep1_fallback_parity(self, rbf_override):
    """When `num_ep == 1`, primitives stay dropless (`buffer_size == N * K`) and match dense reference."""
    cfg, mesh, m = self._build_moe(ep=1, fsdp=4, shard_mode="explicit", ragged_buffer_factor=-1.0)
    patch_ctx = (
        mock.patch.object(m, "get_ragged_buffer_factor", return_value=rbf_override)
        if rbf_override > 0.0
        else mock.patch.object(m, "get_ragged_buffer_factor", return_value=-1.0)
    )
    with patch_ctx:
      x, route_in, specs = self._make_inputs(cfg, mesh, m, seed=91, has_dens=True, has_mask=True)
      w, sel, dens, mask = route_in
      self.assertEqual(specs.num_ep, 1)
      expected_n_slots = (
          (cfg.global_batch_size_to_train_on // jax.device_count()) * cfg.max_target_length * cfg.num_experts_per_tok
      )
      self.assertEqual(specs.buffer_size, expected_n_slots)

      with jax.set_mesh(mesh), nn_partitioning.axis_rules(cfg.logical_axis_rules):

        def roundtrip(x_in, r_in):
          x_recv, _, route_ag = batch_split_ragged.dispatch(m, x_in, r_in)
          w_recv, _, _, _, _ = route_ag
          y_recv = x_recv * w_recv[..., None]
          out = batch_split_ragged.combine(m, y_recv, x_in, route_ag)
          g_y_recv = batch_split_ragged.combine_bwd(m, jnp.ones_like(out), x_in, route_ag)
          g_x, (g_w, _) = batch_split_ragged.dispatch_bwd(
              m, x_in, r_in, jnp.ones_like(x_recv), (jnp.ones_like(w_recv), jnp.ones_like(dens)), route_ag
          )
          return out, g_y_recv, g_x, g_w

        out, g_y_recv, g_x, g_w = jax.jit(roundtrip)(x, route_in)

    out_ref, _, _ = _dense_identity_reference(
        np.asarray(x),
        np.asarray(w),
        np.asarray(sel),
        np.asarray(mask),
        num_experts=cfg.num_experts,
        ep_size=1,
        tok_axes=specs.tok_axes,
        ep_axis=specs.ep_axis,
        mesh=mesh,
        input_pspec=specs.input_pspec,
        rbf=-1.0,
        buffer_size=specs.buffer_size,
    )
    np.testing.assert_allclose(np.asarray(out), out_ref, rtol=1e-5, atol=1e-5)
    self.assertEqual(g_y_recv.sharding, NamedSharding(mesh, specs.y_recv_pspec))
    self.assertEqual(g_x.sharding, NamedSharding(mesh, specs.input_pspec))
    self.assertEqual(g_w.sharding, NamedSharding(mesh, specs.gate_pspec))

  def _expected_w_recv_ep_only(self, w_np, sel_np, mask_np, *, ep, num_experts, rbf, buffer_size):
    """Computes exact per-shard `w_recv` (`[T, buffer_size]`, f32) when `tok_axes == ('expert',)`."""
    b, _, k = w_np.shape
    b_loc = b // ep
    local_experts = num_experts // ep
    ash = np.zeros((ep, ep), dtype=np.int32)
    w_sorted_list = []
    for src in range(ep):
      sl = slice(src * b_loc, (src + 1) * b_loc)
      w_loc = w_np[sl].astype(np.float32).reshape(-1)
      sel_loc = sel_np[sl].reshape(-1)
      valid = (sel_loc >= 0) & (sel_loc < num_experts)
      if mask_np is not None:
        valid = valid & np.repeat(mask_np[sl].astype(bool).reshape(-1), k)
      key = np.where(valid, sel_loc, num_experts)
      order = np.argsort(key, kind="stable")
      gs = np.bincount(key, minlength=num_experts + 1)[:num_experts].astype(np.int32)
      ash[src] = gs.reshape(ep, local_experts).sum(-1)
      w_sorted_list.append(np.where(valid, w_loc, np.float32(0.0))[order])
    if rbf > 0.0:
      clamped = np.minimum(np.cumsum(ash, axis=0), buffer_size)
      kept = np.diff(np.concatenate([np.zeros((1, ep), dtype=np.int32), clamped], axis=0), axis=0)
    else:
      kept = ash
    out = np.zeros((ep, buffer_size), dtype=np.float32)
    for dst in range(ep):
      out_off = 0
      for src in range(ep):
        in_off = int(ash[src, :dst].sum())
        cnt = int(kept[src, dst])
        out[dst, out_off : out_off + cnt] = w_sorted_list[src][in_off : in_off + cnt]
        out_off += cnt
    return out, kept.sum(axis=0)

  @parameterized.named_parameters(
      ("with_dens_and_mask", True, True),
      ("without_dens_or_mask", False, False),
  )
  def test_extract_and_rebuild_route_ag(self, has_dens, has_mask):
    """`extract_route_residual` and `rebuild_route_ag` preserve `route_ag`'s exact 5-tuple order."""
    cfg, mesh, m = self._build_moe(ep=4, fsdp=1, shard_mode="explicit", ragged_buffer_factor=-1.0)
    x, route_in, _ = self._make_inputs(cfg, mesh, m, seed=101, has_dens=has_dens, has_mask=has_mask)
    with jax.set_mesh(mesh), nn_partitioning.axis_rules(cfg.logical_axis_rules):
      _, _, route_ag = jax.jit(lambda xi, ri: batch_split_ragged.dispatch(m, xi, ri))(x, route_in)

    route_res = batch_split_ragged.extract_route_residual(route_ag)
    self.assertLen(route_res, 2)
    self.assertIsInstance(route_res[1], batch_split_ragged.RaggedA2AMeta)
    rebuilt = batch_split_ragged.rebuild_route_ag(route_in, route_res)
    self.assertLen(rebuilt, 5)
    # Verify exact ordering `(w_recv, dens_in, sel_in, mask_in, meta)` without swapping `dens` and `sel`.
    np.testing.assert_array_equal(np.asarray(rebuilt[0]), np.asarray(route_ag[0]))
    if has_dens:
      np.testing.assert_array_equal(np.asarray(rebuilt[1]), np.asarray(route_ag[1]))
      self.assertEqual(rebuilt[1].shape, route_in[2].shape)
    else:
      self.assertIsNone(rebuilt[1])
    np.testing.assert_array_equal(np.asarray(rebuilt[2]), np.asarray(route_ag[2]))
    self.assertEqual(rebuilt[2].shape, route_in[1].shape)
    if has_mask:
      np.testing.assert_array_equal(np.asarray(rebuilt[3]), np.asarray(route_ag[3]))
    else:
      self.assertIsNone(rebuilt[3])
    for got, want in zip(jax.tree.leaves(rebuilt[4]), jax.tree.leaves(route_ag[4]), strict=True):
      np.testing.assert_array_equal(np.asarray(got), np.asarray(want))
    with self.assertRaises(ValueError):
      batch_split_ragged.extract_route_residual((route_ag[0], route_ag[1], route_ag[2]))

  # PR coverage: `test_packed_dispatch_and_vjp_parity`.
  @pytest.mark.scheduled_only
  def test_pack_unpack_row_aux_f32(self):
    """`_pack_row_aux_f32` / `_unpack_row_aux_f32` align to 16B and round-trip bits exactly."""
    rng = np.random.default_rng(103)
    aux_vals = jnp.asarray([0.0, -0.0, 1.2345679, -3.1415927, 1e6, 1e-30], dtype=jnp.float32)
    cases = [
        (jnp.float8_e4m3fn, jnp.uint8),
        (jnp.float8_e5m2, jnp.uint8),
        (jnp.bfloat16, jnp.uint16),
        (jnp.float16, jnp.uint16),
        (jnp.float32, jnp.float32),
    ]
    for x_dtype, carrier in cases:
      for emb in (12, 16, 20):
        x_wire = jnp.asarray(rng.normal(size=(6, emb)), dtype=x_dtype)
        packed = batch_split_ragged._pack_row_aux_f32(x_wire, aux_vals)  # pylint: disable=protected-access
        self.assertEqual(packed.dtype, carrier)
        self.assertEqual(packed.shape[0], 6)
        self.assertEqual((packed.shape[1] * packed.dtype.itemsize) % 16, 0)
        x_back, aux_back = batch_split_ragged._unpack_row_aux_f32(packed, emb, x_dtype)  # pylint: disable=protected-access
        self.assertEqual(x_back.dtype, x_dtype)
        self.assertEqual(x_back.shape, x_wire.shape)
        self.assertEqual(aux_back.dtype, jnp.float32)
        self.assertEqual(aux_back.shape, (6,))
        raw_x = jax.lax.bitcast_convert_type(x_wire, carrier) if x_dtype != carrier else x_wire
        raw_xb = jax.lax.bitcast_convert_type(x_back, carrier) if x_dtype != carrier else x_back
        np.testing.assert_array_equal(np.asarray(raw_xb), np.asarray(raw_x))
        np.testing.assert_array_equal(np.asarray(aux_back).view(np.uint32), np.asarray(aux_vals).view(np.uint32))
      # Empty row batch preserves shapes and dtypes.
      empty_x = jnp.zeros((0, 20), dtype=x_dtype)
      empty_a = jnp.zeros((0,), dtype=jnp.float32)
      packed_e = batch_split_ragged._pack_row_aux_f32(empty_x, empty_a)  # pylint: disable=protected-access
      xb_e, ab_e = batch_split_ragged._unpack_row_aux_f32(packed_e, 20, x_dtype)  # pylint: disable=protected-access
      self.assertEqual(xb_e.shape, (0, 20))
      self.assertEqual(ab_e.shape, (0,))

    # Non-f32 aux casts cleanly to float32 before packing.
    for aux_dt in (jnp.bfloat16, jnp.float16):
      aux_low = jnp.asarray([0.0, 0.5, -2.25, 16.0], dtype=aux_dt)
      packed = batch_split_ragged._pack_row_aux_f32(jnp.zeros((4, 20), dtype=jnp.bfloat16), aux_low)  # pylint: disable=protected-access
      _, aux_back = batch_split_ragged._unpack_row_aux_f32(packed, 20, jnp.bfloat16)  # pylint: disable=protected-access
      self.assertEqual(aux_back.dtype, jnp.float32)
      np.testing.assert_array_equal(np.asarray(aux_back), np.asarray(aux_low, np.float32))

    with self.assertRaises(ValueError):
      batch_split_ragged._pack_row_aux_f32(jnp.zeros((2, 8), dtype=jnp.float32), jnp.zeros((2,)), align_bytes=6)  # pylint: disable=protected-access
    with jax.enable_x64(), self.assertRaises(ValueError):
      batch_split_ragged._unpack_row_aux_f32(jnp.zeros((2, 8), dtype=jnp.float64), 4, jnp.float64)  # pylint: disable=protected-access

  # PR coverage: `test_packed_dispatch_and_vjp_parity`.
  @pytest.mark.scheduled_only
  def test_packed_aux_f64_fallback_and_non_f32_aux_vjp(self):
    """`itemsize > 4` falls back to a separate `aux` R2A; non-f32 `aux` differentiates cleanly."""
    n_dev = jax.device_count()
    mesh = jax.sharding.Mesh(np.array(jax.devices()), ("ep",))
    rng = np.random.default_rng(107)
    in_rows = n_dev
    out_rows = n_dev + 2
    emb = 6

    with jax.enable_x64(), jax.set_mesh(mesh):
      x64 = jnp.asarray(rng.normal(size=(n_dev, in_rows, emb)), dtype=jnp.float64)
      aux32 = jnp.asarray(rng.normal(size=(n_dev, in_rows)), dtype=jnp.float32)
      gx64 = jnp.asarray(rng.normal(size=(n_dev, out_rows, emb)), dtype=jnp.float64)
      ga32 = jnp.asarray(rng.normal(size=(n_dev, out_rows)), dtype=jnp.float32)

      @functools.partial(
          jax.shard_map,
          mesh=mesh,
          in_specs=(P("ep", None, None), P("ep", None)),
          out_specs=(P("ep", None, None), P("ep", None)),
          check_vma=True,
      )
      def _fwd_f64(xl, al):
        offs = jnp.arange(n_dev, dtype=jnp.int32)
        sizes = jnp.ones((n_dev,), dtype=jnp.int32)
        out_offs = jnp.full((n_dev,), jax.lax.axis_index("ep"), dtype=jnp.int32)
        params = (offs, sizes, out_offs, sizes)
        xr, ar = batch_split_ragged._ragged_wire_a2a_with_aux(  # pylint: disable=protected-access
            xl[0], al[0], out_rows, params, "ep", zero_init=True
        )
        return xr[None], ar[None]

      jaxpr = jax.make_jaxpr(_fwd_f64)(x64, aux32)
      r2a_eqns = [e for e in _collect_jaxpr_eqns(jaxpr) if e.primitive is jax.lax.ragged_all_to_all_p]
      self.assertLen(r2a_eqns, 2)

      def _run(x_, a_, gx_, ga_):
        (xr, ar), vjp_fn = jax.vjp(_fwd_f64, x_, a_)
        dx, da = vjp_fn((gx_, ga_))
        return xr, ar, dx, da

      xr, ar, dx, da = jax.jit(_run)(x64, aux32, gx64, ga32)
      self.assertEqual(xr.dtype, jnp.float64)
      self.assertEqual(ar.dtype, jnp.float32)
      self.assertEqual(dx.dtype, jnp.float64)
      self.assertEqual(da.dtype, jnp.float32)
      np.testing.assert_array_equal(np.asarray(xr[:, :n_dev]), np.transpose(np.asarray(x64), (1, 0, 2)))
      np.testing.assert_array_equal(np.asarray(xr[:, n_dev:]), 0.0)
      np.testing.assert_array_equal(np.asarray(ar[:, :n_dev]).view(np.uint32), np.asarray(aux32).T.view(np.uint32))
      np.testing.assert_array_equal(np.asarray(ar[:, n_dev:]), 0.0)
      np.testing.assert_array_equal(np.asarray(dx), np.transpose(np.asarray(gx64[:, :n_dev]), (1, 0, 2)))
      np.testing.assert_array_equal(np.asarray(da).view(np.uint32), np.asarray(ga32[:, :n_dev]).T.view(np.uint32))

      # Also verify non-f32 `aux` (bf16) casts to f32 inside `_ragged_wire_a2a_with_aux` and preserves VJP dtype.
      x_bf = jnp.asarray(rng.normal(size=(n_dev, in_rows, emb)), dtype=jnp.bfloat16)
      a_bf = jnp.asarray(rng.uniform(-2.0, 2.0, size=(n_dev, in_rows)), dtype=jnp.bfloat16)

      @functools.partial(
          jax.shard_map,
          mesh=mesh,
          in_specs=(P("ep", None, None), P("ep", None)),
          out_specs=(P("ep", None, None), P("ep", None)),
          check_vma=True,
      )
      def _fwd_bf(xl, al):
        offs = jnp.arange(n_dev, dtype=jnp.int32)
        sizes = jnp.ones((n_dev,), dtype=jnp.int32)
        out_offs = jnp.full((n_dev,), jax.lax.axis_index("ep"), dtype=jnp.int32)
        xr, ar = batch_split_ragged._ragged_wire_a2a_with_aux(  # pylint: disable=protected-access
            xl[0], al[0], out_rows, (offs, sizes, out_offs, sizes), "ep", zero_init=True
        )
        return xr[None], ar[None]

      (_, ar_bf), vjp_bf = jax.vjp(_fwd_bf, x_bf, a_bf)
      dx_bf, da_bf = vjp_bf((jnp.ones((n_dev, out_rows, emb), jnp.bfloat16), ga32))
      self.assertEqual(ar_bf.dtype, jnp.float32)
      self.assertEqual(dx_bf.dtype, jnp.bfloat16)
      self.assertEqual(da_bf.dtype, jnp.bfloat16)
      np.testing.assert_array_equal(np.asarray(ar_bf[:, :n_dev]), np.asarray(a_bf, np.float32).T)

  @parameterized.named_parameters(
      ("fixed_emb20_overflow", "bfloat16", False, 20, "fixed,16.0", "fixed,1024.0", 0.75, True, False, "explicit"),
  )
  def test_packed_dispatch_and_vjp_parity(  # pylint: disable=too-many-positional-arguments
      self, dtype, f32_gate, emb_dim, fwd_m, bwd_m, rbf, force_overflow, check_vma, shard_mode
  ):
    """Packed `dispatch` + `dispatch_bwd` match `jax.vjp`, keep `w` bit-exact, and drop the extra R2A."""
    self._run_packed_dispatch_and_vjp_parity(
        dtype, f32_gate, emb_dim, fwd_m, bwd_m, rbf, force_overflow, check_vma, shard_mode
    )

  # PR coverage: `test_packed_dispatch_and_vjp_parity` (`fixed_emb20_overflow`).
  @pytest.mark.scheduled_only
  @parameterized.named_parameters(
      ("bf16_emb20_f32w", "bfloat16", True, 20, "", "", -1.0, False, False, "explicit"),
      ("bf16_emb20_bf16w_overflow", "bfloat16", False, 20, "", "", 0.75, True, False, "explicit"),
      ("f16_emb20", "float16", False, 20, "", "", 1.5, False, False, "explicit"),
      ("f32_emb20", "float32", True, 20, "", "", 1.5, False, False, "explicit"),
      ("rowwise_emb20", "bfloat16", False, 20, "rowwise", "rowwise", 1.5, False, False, "explicit"),
      ("mixed_bf16_fixed_overflow", "bfloat16", True, 20, "", "fixed,1024.0", 0.75, True, False, "explicit"),
      ("fixed_check_vma_overflow", "bfloat16", False, 16, "fixed,16.0", "fixed,1024.0", 0.75, True, True, "auto"),
      ("rowwise_check_vma", "bfloat16", False, 16, "rowwise", "rowwise", -1.0, False, True, "auto"),
  )
  def test_packed_dispatch_and_vjp_parity_extended(  # pylint: disable=too-many-positional-arguments
      self, dtype, f32_gate, emb_dim, fwd_m, bwd_m, rbf, force_overflow, check_vma, shard_mode
  ):
    self._run_packed_dispatch_and_vjp_parity(
        dtype, f32_gate, emb_dim, fwd_m, bwd_m, rbf, force_overflow, check_vma, shard_mode
    )

  def _run_packed_dispatch_and_vjp_parity(  # pylint: disable=too-many-positional-arguments
      self, dtype, f32_gate, emb_dim, fwd_m, bwd_m, rbf, force_overflow, check_vma, shard_mode
  ):
    """Packed `dispatch` + `dispatch_bwd` match `jax.vjp`, keep `w` bit-exact, and drop the extra R2A."""
    cfg, mesh, m = self._build_moe(
        ep=4,
        fsdp=1,
        emb_dim=emb_dim,
        dtype=dtype,
        float32_gate_logits=f32_gate,
        shard_mode=shard_mode,
        check_vma=check_vma,
        ragged_buffer_factor=rbf,
        dispatch_fwd_method=fwd_m,
        dispatch_bwd_method=bwd_m,
    )
    b, s, k = cfg.global_batch_size_to_train_on, cfg.max_target_length, cfg.num_experts_per_tok
    forced_sel = None
    if force_overflow:
      forced_sel = np.broadcast_to(np.arange(k, dtype=np.int32)[None, None, :], (b, s, k)).copy()
      forced_sel[0, 0, 0] = -1
    x, route_in, specs = self._make_inputs(
        cfg, mesh, m, seed=111, has_dens=True, has_mask=True, forced_sel=forced_sel, spread_rows=(fwd_m == "rowwise")
    )
    w, sel, dens, mask = route_in
    # Inject exact 0.0 and a large weight (500.0 > fixed,16.0) to verify zero-weight & bit-exact f32 transport.
    w_np = np.asarray(w).copy()
    w_np[0, 0, -1] = 0.0
    w_np[0, 1, 0] = 500.0
    w = jnp.asarray(w_np, dtype=w.dtype)
    if shard_mode == "explicit":
      w = jax.device_put(w, NamedSharding(mesh, specs.gate_pspec))
    route_in = (w, sel, dens, mask)

    rng = np.random.default_rng(112)
    t_size = int(np.prod([mesh.shape[a] for a in specs.tok_axes]))
    g_x_recv = jnp.asarray(rng.normal(size=(t_size, specs.buffer_size, emb_dim)), dtype=x.dtype)
    gw_np = rng.normal(size=(t_size, specs.buffer_size)).astype(np.float32)
    gw_np[0, 0] = 50000.0  # Exceeds fixed,1024.0; must travel bit-exact in f32.
    g_w_recv = jnp.asarray(gw_np, dtype=jnp.float32)
    g_dens = jnp.asarray(rng.normal(size=dens.shape), dtype=dens.dtype)
    if shard_mode == "explicit":
      g_x_recv = jax.device_put(g_x_recv, NamedSharding(mesh, specs.x_recv_pspec))
      g_w_recv = jax.device_put(g_w_recv, NamedSharding(mesh, specs.w_recv_pspec))
      g_dens = jax.device_put(g_dens, NamedSharding(mesh, specs.dens_pspec))

    with jax.set_mesh(mesh), nn_partitioning.axis_rules(cfg.logical_axis_rules):

      def _run(x_in, w_in, d_in, g_xr, g_wr, g_d):  # pylint: disable=too-many-positional-arguments
        def _disp_diff(x_, w_, d_):
          xv, _, rag = batch_split_ragged.dispatch(m, x_, (w_, sel, d_, mask))
          return xv, rag[0], rag[1]

        (x_recv, w_recv, _), vjp_fn = jax.vjp(_disp_diff, x_in, w_in, d_in)
        g_x_vjp, g_w_vjp, g_d_vjp = vjp_fn((g_xr, g_wr, g_d))
        _, _, rag_full = batch_split_ragged.dispatch(m, x_in, (w_in, sel, d_in, mask))
        g_x_exp, (g_w_exp, g_d_exp) = batch_split_ragged.dispatch_bwd(
            m, x_in, (w_in, sel, d_in, mask), g_xr, (g_wr, g_d), rag_full
        )
        return x_recv, w_recv, rag_full[4], (g_x_exp, g_w_exp, g_d_exp), (g_x_vjp, g_w_vjp, g_d_vjp)

      x_recv, w_recv, meta, exp_g, vjp_g = jax.jit(_run)(x, w, dens, g_x_recv, g_w_recv, g_dens)

      # Verify R2A count (1 for plain/fixed, 2 for rowwise) and 16B-aligned packed row width.
      disp_jaxpr = jax.make_jaxpr(lambda xi, ri: batch_split_ragged.dispatch(m, xi, ri))(x, route_in)
      disp_r2as = [e for e in _collect_jaxpr_eqns(disp_jaxpr) if e.primitive is jax.lax.ragged_all_to_all_p]
      self.assertLen(disp_r2as, 2 if fwd_m == "rowwise" else 1)
      packed_aval = disp_r2as[0].invars[0].aval
      self.assertEqual((packed_aval.shape[1] * packed_aval.dtype.itemsize) % 16, 0)

      bwd_jaxpr = jax.make_jaxpr(
          lambda xi, ri, gxr, gwr, gd, rag: batch_split_ragged.dispatch_bwd(m, xi, ri, gxr, (gwr, gd), rag)
      )(x, route_in, g_x_recv, g_w_recv, g_dens, (w_recv, dens, sel, mask, meta))
      bwd_r2as = [e for e in _collect_jaxpr_eqns(bwd_jaxpr) if e.primitive is jax.lax.ragged_all_to_all_p]
      self.assertLen(bwd_r2as, 2 if bwd_m == "rowwise" else 1)

      if fwd_m == "rowwise":
        # Huge w=500.0 must not perturb rowwise FP8 quantization of x_recv.
        w_ones = jnp.ones_like(w)
        x_recv_ones, _, _ = jax.jit(lambda xi, ri: batch_split_ragged.dispatch(m, xi, ri))(x, (w_ones, sel, dens, mask))
        np.testing.assert_array_equal(np.asarray(x_recv, np.float32), np.asarray(x_recv_ones, np.float32))

      if fwd_m == "fixed,16.0" and not check_vma:
        # Differentiating w.r.t. x only (zero w cotangent) works cleanly through custom_vjp.
        gx_only = jax.jit(
            jax.grad(lambda x_: jnp.sum(batch_split_ragged.dispatch(m, x_, route_in)[0].astype(jnp.float32)))
        )(x)
        self.assertTrue(bool(jnp.all(jnp.isfinite(gx_only))))

    for got, want in zip(exp_g, vjp_g, strict=True):
      self.assertEqual(got.dtype, want.dtype)
      np.testing.assert_allclose(np.asarray(got, np.float32), np.asarray(want, np.float32), rtol=0.0, atol=0.0)

    if t_size == 4:
      w_ref, _ = self._expected_w_recv_ep_only(
          np.asarray(w),
          np.asarray(sel),
          np.asarray(mask),
          ep=4,
          num_experts=cfg.num_experts,
          rbf=rbf,
          buffer_size=specs.buffer_size,
      )
      np.testing.assert_array_equal(np.asarray(w_recv).view(np.uint32), w_ref.view(np.uint32))
    if force_overflow:
      self.assertGreater(int(np.asarray(meta.all_shards_group_sizes)[0, :, 0].sum()), specs.buffer_size)
      self.assertEqual(float(np.asarray(exp_g[1])[0, 0, 0]), 0.0)
    self.assertTrue(bool(jnp.all(jnp.isfinite(w_recv))))
    self.assertTrue(bool(jnp.all(jnp.isfinite(exp_g[0]))))
    self.assertTrue(bool(jnp.all(jnp.isfinite(exp_g[1]))))
    # Confirm 50000.0 cotangent reached its sender slot without FP8 clipping (when slot 0 is filled).
    self.assertIn(np.asarray(50000.0, dtype=w.dtype), np.asarray(exp_g[1]))

  # PR coverage: `test_packed_dispatch_and_vjp_parity`.
  @pytest.mark.scheduled_only
  @parameterized.named_parameters(
      ("bf16", "bfloat16", False, "", False, "explicit"),
      ("f16", "float16", True, "", False, "explicit"),
      ("f32", "float32", True, "", False, "explicit"),
      ("bf16_check_vma", "bfloat16", False, "", True, "auto"),
      ("bf16_fixed", "bfloat16", True, "fixed,16.0", False, "explicit"),
  )
  def test_packed_dispatch_dropless_nan_tail(self, dtype, f32_gate, fwd_m, check_vma, shard_mode):
    """Dropless `rbf <= 0` with NaN-poisoned `jax.lax.empty` zeroes `w_recv[kept:]` with finite grads."""
    cfg, mesh, m = self._build_moe(
        ep=4,
        fsdp=1,
        emb_dim=20,
        dtype=dtype,
        float32_gate_logits=f32_gate,
        shard_mode=shard_mode,
        check_vma=check_vma,
        ragged_buffer_factor=-1.0,
        use_ragged_sort=not check_vma,
        dispatch_fwd_method=fwd_m,
    )
    x, route_in, specs = self._make_inputs(cfg, mesh, m, seed=121, has_mask=True)
    w, sel, dens, mask = route_in
    w_np = np.asarray(w).copy()
    w_np[0, 0, 0] = 0.0
    w = jnp.asarray(w_np, dtype=w.dtype)
    if shard_mode == "explicit":
      w = jax.device_put(w, NamedSharding(mesh, specs.gate_pspec))
    route_in = (w, sel, dens, mask)
    bias = jnp.asarray(0.25, dtype=x.dtype)

    with jax.set_mesh(mesh), nn_partitioning.axis_rules(cfg.logical_axis_rules):

      def _run(x_in, w_in):
        x_recv, _, route_ag = batch_split_ragged.dispatch(m, x_in, (w_in, sel, dens, mask))
        w_recv, _, _, _, meta = route_ag

        # Mask exact per-shard valid rows `[0, kept)` inside shard_map; leave `w_recv` unmasked to test its guard.
        @functools.partial(
            jax.shard_map,
            mesh=mesh,
            in_specs=(specs.x_recv_pspec, specs.meta_pspecs),
            out_specs=specs.x_recv_pspec,
            check_vma=check_vma,
        )
        def _mask_x(xl, ml):
          kept = jnp.sum(ml.all_shards_group_sizes[0, :, jax.lax.axis_index(specs.ep_axis)])
          valid = (jnp.arange(specs.buffer_size) < kept)[:, None]
          return jnp.where(valid, xl[0] + bias, jnp.zeros((), xl.dtype))[None]

        h_safe = _mask_x(x_recv, meta)
        y_recv = (h_safe.astype(jnp.float32) * w_recv[..., None]).astype(x_recv.dtype)
        out = batch_split_ragged.combine(m, y_recv, x_in, route_ag)
        return out, w_recv, meta

      with mock.patch("jax.lax.empty", side_effect=_nan_empty) as mock_empty:
        out, w_recv, meta = jax.jit(_run)(x, w)
        self.assertTrue(mock_empty.called)
        gx_vjp, gw_vjp = jax.jit(jax.grad(lambda xi, wi: jnp.sum(_run(xi, wi)[0].astype(jnp.float32)), argnums=(0, 1)))(
            x, w
        )
        g_x_bwd, (g_w_bwd,) = jax.jit(
            lambda xi, wi, wr, mt: batch_split_ragged.dispatch_bwd(
                m,
                xi,
                (wi, sel, dens, mask),
                jnp.ones((wr.shape[0], wr.shape[1], 20), xi.dtype),
                (jnp.ones_like(wr),),
                (wr, dens, sel, mask, mt),
            )
        )(x, w, w_recv, meta)

    w_recv_np = np.asarray(w_recv)
    self.assertTrue(np.all(np.isfinite(w_recv_np)))
    self.assertTrue(np.all(np.isfinite(np.asarray(out))))
    self.assertTrue(np.all(np.isfinite(np.asarray(gx_vjp))))
    self.assertTrue(np.all(np.isfinite(np.asarray(gw_vjp))))
    self.assertTrue(np.all(np.isfinite(np.asarray(g_x_bwd))))
    self.assertTrue(np.all(np.isfinite(np.asarray(g_w_bwd))))
    if w_recv_np.shape[0] == 4:
      ash_np = np.asarray(meta.all_shards_group_sizes)
      saw_tail = False
      for s_idx in range(4):
        kept = int(ash_np[s_idx, :, s_idx].sum())
        if kept < specs.buffer_size:
          saw_tail = True
          np.testing.assert_array_equal(w_recv_np[s_idx, kept:], 0.0)
      self.assertTrue(saw_tail)
    # Non-zero bias with w == 0 still matches reference and gives exact weight grad `sum(x + bias)`.
    if fwd_m == "" and dtype == "float32":
      np.testing.assert_allclose(
          float(np.asarray(gw_vjp)[0, 0, 0]), float(np.sum(np.asarray(x)[0, 0] + 0.25)), rtol=1e-5, atol=1e-5
      )
      out_ref, _, _ = _dense_identity_reference(
          np.asarray(x) + 0.25,
          np.asarray(w),
          np.asarray(sel),
          np.asarray(mask),
          num_experts=cfg.num_experts,
          ep_size=4,
          tok_axes=specs.tok_axes,
          ep_axis=specs.ep_axis,
          mesh=mesh,
          input_pspec=specs.input_pspec,
          rbf=-1.0,
          buffer_size=specs.buffer_size,
      )
      np.testing.assert_allclose(np.asarray(out), out_ref, rtol=1e-5, atol=1e-5)

  # PR coverage: `test_packed_dispatch_and_vjp_parity` + `test_extract_and_rebuild_route_ag`.
  @pytest.mark.scheduled_only
  @parameterized.named_parameters(
      ("ep4_bf16_plain", 4, 1, "", "", -1.0, False, "explicit"),
      ("ep4_fixed_overflow", 4, 1, "fixed,16.0", "fixed,1024.0", 0.75, False, "explicit"),
      ("ep4_rowwise_vma", 4, 1, "rowwise", "rowwise", 1.5, True, "auto"),
      ("ep1_bf16_fixed", 1, 4, "fixed,16.0", "fixed,1024.0", -1.0, False, "explicit"),
  )
  def test_dispatch_precomputed_meta_and_w_recv(self, ep, fsdp, fwd_m, bwd_m, rbf, check_vma, shard_mode):
    """Precomputed `dispatch` matches full `dispatch`, emits 0 AG / 1 plain R2A, and validates kwargs."""
    cfg, mesh, m = self._build_moe(
        ep=ep,
        fsdp=fsdp,
        dtype="bfloat16",
        float32_gate_logits=False,
        shard_mode=shard_mode,
        check_vma=check_vma,
        ragged_buffer_factor=rbf,
        dispatch_fwd_method=fwd_m,
        dispatch_bwd_method=bwd_m,
    )
    b, s, k = cfg.global_batch_size_to_train_on, cfg.max_target_length, cfg.num_experts_per_tok
    forced_sel = None
    if ep > 1 and rbf == 0.75:
      forced_sel = np.broadcast_to(np.arange(k, dtype=np.int32)[None, None, :], (b, s, k)).copy()
    x, route_in, specs = self._make_inputs(cfg, mesh, m, seed=131, has_dens=True, has_mask=True, forced_sel=forced_sel)
    w, sel, dens, mask = route_in

    with jax.set_mesh(mesh), nn_partitioning.axis_rules(cfg.logical_axis_rules):
      x_full, _, rag_full = jax.jit(lambda xi, ri: batch_split_ragged.dispatch(m, xi, ri))(x, route_in)
      w_recv, meta = batch_split_ragged.extract_route_residual(rag_full)

      # Mismatched kwargs must raise ValueError.
      with self.assertRaises(ValueError):
        batch_split_ragged.dispatch(m, x, route_in, precomputed_meta=meta)
      with self.assertRaises(ValueError):
        batch_split_ragged.dispatch(m, x, route_in, precomputed_w_recv=w_recv)

      # Poison `w_in` to confirm precomputed path ignores it completely.
      w_bad = jnp.full_like(w, jnp.nan)
      route_bad = (w_bad, sel, dens, mask)

      def pre_fn(xi, ri, mt, wr):
        return batch_split_ragged.dispatch(m, xi, ri, precomputed_meta=mt, precomputed_w_recv=wr)

      x_pre, xs_pre, rag_pre = jax.jit(pre_fn)(x, route_bad, meta, w_recv)

      jaxpr = jax.make_jaxpr(pre_fn)(x, route_bad, meta, w_recv)
      eqns = list(_collect_jaxpr_eqns(jaxpr))
      self.assertEmpty([e for e in eqns if e.primitive is jax.lax.all_gather_p])
      self.assertEmpty([e for e in eqns if e.primitive is jax.lax.sort_p])
      r2as = [e for e in eqns if e.primitive is jax.lax.ragged_all_to_all_p]
      if ep == 1:
        self.assertEmpty(r2as)
        # Also verify `num_ep == 1` `jax.vjp(dispatch)` matches `dispatch_bwd` (with zero tail cotangents for
        # `zero_init_dispatch=False`, where `dispatch_bwd` explicitly drops `[kept:]` masked slots).
        t_size = w_recv.shape[0]
        gx_r = jax.device_put(
            jnp.ones((t_size, specs.buffer_size, cfg.base_emb_dim), x.dtype),
            NamedSharding(mesh, specs.x_recv_pspec),
        )
        gw_r = jax.device_put(jnp.ones_like(w_recv), NamedSharding(mesh, specs.w_recv_pspec))
        gd = jax.device_put(jnp.ones_like(dens), NamedSharding(mesh, specs.dens_pspec))

        def _ep1_bwd(x_, w_, d_, gxr_, gwr_, gd_, rag_):  # pylint: disable=too-many-positional-arguments
          def _ep1_disp(xa, wa, da):
            xv, _, rag = batch_split_ragged.dispatch(m, xa, (wa, sel, da, mask))
            return xv, rag[0], rag[1]

          _, vjp_fn = jax.vjp(_ep1_disp, x_, w_, d_)
          return vjp_fn((gxr_, gwr_, gd_)), batch_split_ragged.dispatch_bwd(
              m, x_, (w_, sel, d_, mask), gxr_, (gwr_, gd_), rag_
          )

        (gx_v, gw_v, gd_v), (gx_e, (gw_e, gd_e)) = jax.jit(_ep1_bwd)(x, w, dens, gx_r, gw_r, gd, rag_full)
        mask_np = np.asarray(mask)
        np.testing.assert_array_equal(np.asarray(gx_e, np.float32)[mask_np], np.asarray(gx_v, np.float32)[mask_np])
        np.testing.assert_array_equal(np.asarray(gx_e, np.float32)[~mask_np], 0.0)
        np.testing.assert_array_equal(np.asarray(gw_e, np.float32), np.asarray(gw_v, np.float32))
        np.testing.assert_array_equal(np.asarray(gd_e, np.float32), np.asarray(gd_v, np.float32))
      elif fwd_m != "rowwise":
        self.assertLen(r2as, 1)
        # Plain token wire without packed weight columns.
        self.assertEqual(r2as[0].invars[0].aval.shape[-1], cfg.base_emb_dim)
      else:
        self.assertLen(r2as, 2)
        self.assertEqual(r2as[0].invars[0].aval.shape[-1], cfg.base_emb_dim)

    self.assertIsNone(xs_pre)
    np.testing.assert_array_equal(np.asarray(x_pre, np.float32), np.asarray(x_full, np.float32))
    for got, want in zip(jax.tree.leaves(rag_pre), jax.tree.leaves(rag_full), strict=True):
      np.testing.assert_array_equal(np.asarray(got), np.asarray(want))

  @parameterized.named_parameters(
      ("ep2_fsdp2_fixed_e5m2", 2, 2, 1, "fixed,1024.0", jnp.float8_e5m2, False, "explicit", True),
  )
  def test_combine_bwd_defer_dequant(  # pylint: disable=too-many-positional-arguments
      self, ep, fsdp, tp, bwd_m, expected_qtype, check_vma, shard_mode, expect_tuple
  ):
    """`combine_bwd(defer_dequant=True)` returns `(q_arr, scale)` for `fixed` + `ep > 1`, else array."""
    self._run_combine_bwd_defer_dequant(ep, fsdp, tp, bwd_m, expected_qtype, check_vma, shard_mode, expect_tuple)

  # PR coverage: `test_combine_bwd_defer_dequant` (`ep2_fsdp2_fixed_e5m2`).
  @pytest.mark.scheduled_only
  @parameterized.named_parameters(
      ("ep4_fixed_e4m3_overflow", 4, 1, 1, "fixed,16.0@e4m3", jnp.float8_e4m3fn, False, "explicit", True),
      ("ep2_tp2_fixed", 2, 1, 2, "fixed,1024.0", jnp.float8_e5m2, False, "explicit", True),
      ("ep2_fsdp2_fixed_vma", 2, 2, 1, "fixed,1024.0", jnp.float8_e5m2, True, "auto", True),
      ("ep4_unquantized", 4, 1, 1, "", None, False, "explicit", False),
      ("ep4_rowwise", 4, 1, 1, "rowwise", None, False, "explicit", False),
      ("ep1_fixed", 1, 4, 1, "fixed,1024.0", None, False, "explicit", False),
  )
  def test_combine_bwd_defer_dequant_extended(  # pylint: disable=too-many-positional-arguments
      self, ep, fsdp, tp, bwd_m, expected_qtype, check_vma, shard_mode, expect_tuple
  ):
    self._run_combine_bwd_defer_dequant(ep, fsdp, tp, bwd_m, expected_qtype, check_vma, shard_mode, expect_tuple)

  def _run_combine_bwd_defer_dequant(  # pylint: disable=too-many-positional-arguments
      self, ep, fsdp, tp, bwd_m, expected_qtype, check_vma, shard_mode, expect_tuple
  ):
    """`combine_bwd(defer_dequant=True)` returns `(q_arr, scale)` for `fixed` + `ep > 1`, else array."""
    cfg, mesh, m = self._build_moe(
        ep=ep,
        fsdp=fsdp,
        tp=tp,
        dtype="bfloat16",
        float32_gate_logits=False,
        shard_mode=shard_mode,
        check_vma=check_vma,
        ragged_buffer_factor=-1.0 if ep == 1 else 0.75,
        combine_bwd_method=bwd_m,
    )
    x, route_in, specs = self._make_inputs(cfg, mesh, m, seed=141, has_mask=True)
    rng = np.random.default_rng(142)
    b, s, emb = cfg.global_batch_size_to_train_on, cfg.max_target_length, cfg.base_emb_dim
    g_out = jnp.asarray(rng.normal(size=(b, s, emb // tp)), dtype=x.dtype)
    if shard_mode == "explicit":
      g_out = jax.device_put(g_out, NamedSharding(mesh, specs.output_pspec))

    with jax.set_mesh(mesh), nn_partitioning.axis_rules(cfg.logical_axis_rules):

      def _run(xi, ri, go):
        _, _, rag = batch_split_ragged.dispatch(m, xi, ri)
        eager = batch_split_ragged.combine_bwd(m, go, xi, rag, defer_dequant=False)
        deferred = batch_split_ragged.combine_bwd(m, go, xi, rag, defer_dequant=True)
        dequant = None
        if isinstance(deferred, tuple):
          raw_deq = (deferred[0].astype(jnp.float32) * deferred[1]).astype(xi.dtype)

          @functools.partial(
              jax.shard_map,
              mesh=mesh,
              in_specs=(specs.y_recv_pspec, specs.meta_pspecs),
              out_specs=specs.y_recv_pspec,
              check_vma=check_vma,
          )
          def _mask_valid(arr_l, meta_l):
            kept = jnp.sum(meta_l.all_shards_group_sizes[0, :, jax.lax.axis_index(specs.ep_axis)])
            valid = (jnp.arange(specs.buffer_size, dtype=kept.dtype) < kept)[:, None]
            return jnp.where(valid, arr_l[0], jnp.zeros((), arr_l.dtype))[None]

          dequant = _mask_valid(raw_deq, rag[4])
        return eager, deferred, dequant

      eager, deferred, dequant = jax.jit(_run)(x, route_in, g_out)

    if expect_tuple:
      self.assertIsInstance(deferred, tuple)
      self.assertLen(deferred, 2)
      q_arr, scale = deferred
      self.assertEqual(q_arr.shape, eager.shape)
      self.assertEqual(q_arr.dtype, expected_qtype)
      self._assert_sharding_matches(q_arr, mesh, specs.y_recv_pspec, shard_mode, "q_arr")
      self.assertEqual(scale.shape, (eager.shape[0], 1, 1))
      self.assertEqual(scale.dtype, jnp.float32)
      self._assert_sharding_matches(scale, mesh, P(specs.y_recv_pspec[0], None, None), shard_mode, "scale")
      self._assert_sharding_matches(dequant, mesh, specs.y_recv_pspec, shard_mode, "dequant")
      np.testing.assert_allclose(
          np.asarray(dequant, np.float32), np.asarray(eager, np.float32), rtol=0.0, atol=0.0, equal_nan=False
      )
    else:
      self.assertNotIsInstance(deferred, tuple)
      np.testing.assert_allclose(
          np.asarray(deferred, np.float32), np.asarray(eager, np.float32), rtol=0.0, atol=0.0, equal_nan=False
      )

  # PR coverage: `test_packed_dispatch_and_vjp_parity` (exercises `unsort_and_sum` / `invert_permutation`).
  @pytest.mark.scheduled_only
  def test_invert_permutation_and_unsort_and_sum(self):
    """`invert_permutation` and `unsort_and_sum` match `argsort` with zero non-TPU warnings."""
    rng = np.random.default_rng(151)
    for perm_np, dt in [
        (rng.permutation(37), jnp.int32),
        (np.arange(16), jnp.int32),
        (np.arange(15, -1, -1), jnp.uint32),
        (np.array([0]), jnp.int32),
        (np.array([], dtype=np.int32), jnp.int32),
    ]:
      perm = jnp.asarray(perm_np, dtype=dt)
      inv = jax.jit(sort_activations.invert_permutation)(perm)
      self.assertEqual(inv.dtype, dt)
      np.testing.assert_array_equal(np.asarray(inv), np.argsort(perm_np))
      if perm_np.size:
        np.testing.assert_array_equal(np.asarray(inv)[perm_np], np.arange(perm_np.size))

    with self.assertRaises(ValueError):
      sort_activations.invert_permutation(jnp.zeros((2, 3), dtype=jnp.int32))

    # `unsort_and_sum` parity across dtypes, k, empty, and masked/repeated expert keys, with zero warnings.
    with mock.patch.object(sort_activations.max_logging, "warning") as mock_warn:
      for dt in (jnp.bfloat16, jnp.float32):
        for n_tok, k in ((0, 2), (5, 1), (8, 2), (6, 4)):
          # Repeated experts + masked tail sentinel `num_experts=4`.
          keys = rng.integers(0, 5, size=(n_tok * k,), dtype=np.int32)
          if n_tok > 0:
            keys[-1] = 4
          sort_idx = jnp.argsort(jnp.asarray(keys), stable=True).astype(jnp.int32)
          rows = jnp.asarray(rng.normal(size=(n_tok * k, 20)), dtype=dt)
          got = jax.jit(sort_activations.unsort_and_sum, static_argnums=(2,))(rows, sort_idx, k)
          ref = jnp.sum(rows[jnp.argsort(sort_idx)].reshape(-1, k, 20), axis=1, dtype=jnp.float32).astype(dt)
          self.assertEqual(got.dtype, dt)
          self.assertEqual(got.shape, (n_tok, 20))
          np.testing.assert_array_equal(np.asarray(got, np.float32), np.asarray(ref, np.float32))
          # Verify VJP matches `gather_topk_rows`.
          g_out = jnp.asarray(rng.normal(size=(n_tok, 20)), dtype=dt)
          _, vjp_fn = jax.vjp(lambda r, si=sort_idx, kk=k: sort_activations.unsort_and_sum(r, si, kk), rows)
          (g_rows,) = vjp_fn(g_out)
          g_ref = sort_activations.gather_topk_rows(g_out, sort_idx, k)
          np.testing.assert_array_equal(np.asarray(g_rows, np.float32), np.asarray(g_ref, np.float32))

      # Non-TPU `unsort_and_sum` uses scatter (0 `sort` ops), and `check_vma=True` passes.
      n_dev = jax.device_count()
      mesh = jax.sharding.Mesh(np.array(jax.devices()), ("ep",))
      perms = jnp.asarray(np.stack([rng.permutation(12) for _ in range(n_dev)], axis=0), dtype=jnp.int32)
      sharded_rows = jnp.asarray(rng.normal(size=(n_dev, 12, 16)), dtype=jnp.bfloat16)

      @functools.partial(
          jax.shard_map,
          mesh=mesh,
          in_specs=(P("ep", None, None), P("ep", None)),
          out_specs=P("ep", None, None),
          check_vma=True,
      )
      def _sharded_unsort(rl, pl):
        return sort_activations.unsort_and_sum(rl[0], pl[0], 3)[None]

      jaxpr_cpu = jax.make_jaxpr(_sharded_unsort)(sharded_rows, perms)
      self.assertEmpty([e for e in _collect_jaxpr_eqns(jaxpr_cpu) if e.primitive is jax.lax.sort_p])
      got_s = jax.jit(_sharded_unsort)(sharded_rows, perms)
      for d in range(n_dev):
        ref_d = jnp.sum(sharded_rows[d][jnp.argsort(perms[d])].reshape(4, 3, 16), axis=1, dtype=jnp.float32).astype(
            jnp.bfloat16
        )
        np.testing.assert_array_equal(np.asarray(got_s[d], np.float32), np.asarray(ref_d, np.float32))

      mock_warn.assert_not_called()

    # TPU branch retains `jnp.argsort` (preserving TPU RoE StableHLO).
    with (
        mock.patch.object(sort_activations.pltpu, "is_tpu_device", return_value=True),
        mock.patch.object(sort_activations.pltpu, "get_tpu_info", side_effect=ValueError("stub")),
        mock.patch.object(sort_activations.max_logging, "warning"),
    ):
      jaxpr_tpu = jax.make_jaxpr(lambda r, si: sort_activations.unsort_and_sum(r, si, 2))(
          jnp.zeros((8, 16), jnp.bfloat16), jnp.arange(8, dtype=jnp.int32)
      )
      self.assertNotEmpty([e for e in _collect_jaxpr_eqns(jaxpr_tpu) if e.primitive is jax.lax.sort_p])

  # PR coverage: `test_packed_dispatch_and_vjp_parity` and `test_combine_bwd_defer_dequant`.
  @pytest.mark.scheduled_only
  @parameterized.named_parameters(
      ("ep4_fixed_tail_0xff", 4, 1, "bfloat16", "fixed,16.0", "fixed,1024.0", 1.5, False, 0xFF, False, "explicit"),
      ("ep4_fixed_tail_0x7f", 4, 1, "bfloat16", "fixed,16.0", "fixed,1024.0", 1.5, False, 0x7F, False, "explicit"),
      ("ep4_fixed_overflow_0xfd", 4, 1, "bfloat16", "fixed,16.0", "fixed,1024.0", 0.75, True, 0xFD, False, "explicit"),
      ("ep2_fsdp2_rowwise_0xff", 2, 2, "bfloat16", "rowwise", "rowwise", 1.5, False, 0xFF, False, "explicit"),
      ("ep4_e5m2_vma_0x7c", 4, 1, "bfloat16", "fixed,16.0@e5m2", "fixed,16.0@e4m3", 1.5, False, 0x7C, True, "auto"),
      ("ep4_f32_fixed_0xff", 4, 1, "float32", "fixed,16.0", "fixed,1024.0", 1.5, False, 0xFF, False, "explicit"),
      ("ep4_unquant_dropless", 4, 1, "bfloat16", "", "", -1.0, False, 0xFF, False, "explicit"),
  )
  def test_quantized_dispatch_and_combine_bwd_empty_nan_poison(  # pylint: disable=too-many-positional-arguments
      self, ep, fsdp, dtype, disp_m, comb_bwd_m, rbf, force_overflow, poison_byte, check_vma, shard_mode
  ):
    """Groups 1-3 use `jax.lax.empty` (0 zero-broadcasts) safely under poisoned bits; Groups 4-5 stay zero-init."""
    cfg, mesh, m = self._build_moe(
        ep=ep,
        fsdp=fsdp,
        dtype=dtype,
        float32_gate_logits=True,
        shard_mode=shard_mode,
        check_vma=check_vma,
        ragged_buffer_factor=rbf,
        dispatch_fwd_method=disp_m,
        dispatch_bwd_method=comb_bwd_m,
        combine_fwd_method=disp_m,
        combine_bwd_method=comb_bwd_m,
    )
    b, s, k = cfg.global_batch_size_to_train_on, cfg.max_target_length, cfg.num_experts_per_tok
    emb = cfg.base_emb_dim
    forced_sel = (
        np.broadcast_to(np.arange(k, dtype=np.int32)[None, None, :], (b, s, k)).copy() if force_overflow else None
    )
    x, route_in, specs = self._make_inputs(cfg, mesh, m, seed=151, has_mask=True, forced_sel=forced_sel)
    w, sel, dens, mask = route_in
    rng = np.random.default_rng(152)
    g_out = jnp.asarray(rng.normal(size=x.shape), dtype=x.dtype)
    if shard_mode == "explicit":
      g_out = jax.device_put(g_out, NamedSharding(mesh, specs.output_pspec))
    poison_fn = _make_poison_empty(poison_byte)
    buf = specs.buffer_size

    with jax.set_mesh(mesh), nn_partitioning.axis_rules(cfg.logical_axis_rules):
      _, _, rag_ref = jax.jit(lambda xi, ri: batch_split_ragged.dispatch(m, xi, ri))(x, route_in)
      w_ref, meta_ref = batch_split_ragged.extract_route_residual(rag_ref)

      def _disp_fwd(xi, ri):
        return batch_split_ragged.dispatch(m, xi, ri)

      def _disp_remat(xi, ri, mt, wr):
        return batch_split_ragged.dispatch(m, xi, ri, precomputed_meta=mt, precomputed_w_recv=wr)

      def _comb_bwd_eager(go, xi, rag):
        return batch_split_ragged.combine_bwd(m, go, xi, rag, defer_dequant=False)

      def _comb_bwd_def(go, xi, rag):
        return batch_split_ragged.combine_bwd(m, go, xi, rag, defer_dequant=True)

      # Verify jaxpr allocates Groups 1-3 via `empty` with zero full-buffer `broadcast_in_dim` when quantized.
      if disp_m:
        for fn, args, name in (
            (_disp_fwd, (x, route_in), "disp_fwd"),
            (_disp_remat, (x, route_in, meta_ref, w_ref), "disp_remat"),
            (_comb_bwd_eager, (g_out, x, rag_ref), "comb_bwd_eager"),
            (_comb_bwd_def, (g_out, x, rag_ref), "comb_bwd_def"),
        ):
          prods = _find_r2a_buf_producers(jax.make_jaxpr(fn)(*args), buf, emb)
          self.assertEqual(prods, ["empty"], f"{name} expected lax.empty receive buffer, got {prods}")

        # Verify Groups 4-5 (`combine`, `dispatch_bwd`) still zero-initialize their receive buffers.
        y_dummy = jax.device_put(jnp.zeros((w_ref.shape[0], buf, emb), x.dtype), NamedSharding(mesh, specs.y_recv_pspec))
        local_slots = (b // w_ref.shape[0]) * s * k
        comb_jp = jax.make_jaxpr(lambda y, xi, r: batch_split_ragged.combine(m, y, xi, r))(y_dummy, x, rag_ref)
        self.assertEqual(_find_r2a_buf_producers(comb_jp, local_slots, emb), ["broadcast_in_dim"])
        dbwd_jp = jax.make_jaxpr(lambda xi, ri, gxr, gwr, r: batch_split_ragged.dispatch_bwd(m, xi, ri, gxr, (gwr,), r))(
            x, route_in, y_dummy, jnp.zeros_like(w_ref), rag_ref
        )
        self.assertEqual(_find_r2a_buf_producers(dbwd_jp, local_slots, emb), ["broadcast_in_dim"])

      with mock.patch("jax.lax.empty", side_effect=poison_fn) as mock_empty:
        x_fwd, xs_fwd, rag_fwd = jax.jit(lambda xi, ri: batch_split_ragged.dispatch(m, xi, ri))(x, route_in)
        self.assertTrue(mock_empty.called)
        mock_empty.reset_mock()
        x_rem, xs_rem, _ = jax.jit(
            lambda xi, ri, mt, wr: batch_split_ragged.dispatch(m, xi, ri, precomputed_meta=mt, precomputed_w_recv=wr)
        )(x, route_in, rag_fwd[4], rag_fwd[0])
        self.assertTrue(mock_empty.called)
        mock_empty.reset_mock()
        cb_eager = jax.jit(lambda go, xi, rag: batch_split_ragged.combine_bwd(m, go, xi, rag, defer_dequant=False))(
            g_out, x, rag_fwd
        )
        cb_def = jax.jit(lambda go, xi, rag: batch_split_ragged.combine_bwd(m, go, xi, rag, defer_dequant=True))(
            g_out, x, rag_fwd
        )
        if comb_bwd_m:
          self.assertTrue(mock_empty.called)

        # Verify `jax.vjp` of `disp_remat` stays finite under poisoned `lax.empty`.
        def _remat_loss(xi):
          xr, _, _ = _disp_remat(xi, route_in, rag_fwd[4], rag_fwd[0])

          @functools.partial(
              jax.shard_map,
              mesh=mesh,
              in_specs=(specs.x_recv_pspec, specs.meta_pspecs),
              out_specs=specs.x_recv_pspec,
              check_vma=check_vma,
          )
          def _zero_tail(al, ml):
            kept = jnp.sum(ml.all_shards_group_sizes[0, :, jax.lax.axis_index(specs.ep_axis)])
            return jnp.where((jnp.arange(buf, dtype=kept.dtype) < kept)[:, None], al[0], jnp.zeros((), al.dtype))[None]

          return jnp.sum(_zero_tail(xr, rag_fwd[4]).astype(jnp.float32) * rag_fwd[0][..., None])

        gx_rem = jax.jit(jax.grad(_remat_loss))(x)
        # Groups 4-5 stay finite under overflow/masking.
        if disp_m:
          out_c = jax.jit(lambda y, xi, r: batch_split_ragged.combine(m, y, xi, r))(x_fwd, x, rag_fwd)
          gx_db, (gw_db,) = jax.jit(
              lambda xi, ri, gxr, gwr, r: batch_split_ragged.dispatch_bwd(m, xi, ri, gxr, (gwr,), r)
          )(x, (w, sel, dens, mask), cb_eager, jnp.ones_like(rag_fwd[0]), rag_fwd)
          self.assertTrue(np.all(np.isfinite(np.asarray(out_c, np.float32))))
          self.assertTrue(np.all(np.isfinite(np.asarray(gx_db, np.float32))))
          self.assertTrue(np.all(np.isfinite(np.asarray(gw_db, np.float32))))

    self.assertIsNone(xs_fwd)
    self.assertIsNone(xs_rem)
    self.assertTrue(np.all(np.isfinite(np.asarray(rag_fwd[0], np.float32))))
    self.assertTrue(np.all(np.isfinite(np.asarray(gx_rem, np.float32))))
    if disp_m:
      xf_np = np.asarray(x_fwd, np.float32)
      xr_np = np.asarray(x_rem, np.float32)
      cb_np = np.asarray(cb_eager, np.float32)
      self.assertTrue(np.all(np.isfinite(xf_np)))
      self.assertTrue(np.all(np.isfinite(cb_np)))
      np.testing.assert_allclose(xr_np, xf_np, rtol=0.0, atol=0.0, equal_nan=False)
      ash_np = np.asarray(rag_fwd[4].all_shards_group_sizes)
      saw_tail = False
      cb_deq_np = (
          np.asarray((cb_def[0].astype(jnp.float32) * cb_def[1]).astype(x.dtype), np.float32)
          if isinstance(cb_def, tuple)
          else np.asarray(cb_def, np.float32)
      )
      for t_idx in range(xf_np.shape[0]):
        ep_idx = t_idx % ep
        kept = min(int(ash_np[t_idx, :, ep_idx].sum()), buf)
        np.testing.assert_allclose(cb_deq_np[t_idx, :kept], cb_np[t_idx, :kept], rtol=0.0, atol=0.0, equal_nan=False)
        if kept < buf:
          saw_tail = True
          np.testing.assert_array_equal(xf_np[t_idx, kept:], 0.0)
          np.testing.assert_array_equal(np.asarray(rag_fwd[0])[t_idx, kept:], 0.0)
          np.testing.assert_array_equal(cb_np[t_idx, kept:], 0.0)
      if not force_overflow:
        self.assertTrue(saw_tail)

  # PR coverage: `test_packed_dispatch_and_vjp_parity` and `test_combine_bwd_defer_dequant`.
  @pytest.mark.scheduled_only
  @parameterized.named_parameters(
      ("ep2_fsdp2_e4m3", 2, 2, 16, "fixed,16.0", 1.5, False, 0xFF, False, "explicit", True, jnp.float8_e4m3fn),
      ("ep4_e5m2_vma", 4, 1, 16, "fixed,16.0@e5m2", 1.5, False, 0x7F, True, "auto", True, jnp.float8_e5m2),
      ("ep4_overflow", 4, 1, 16, "fixed,16.0", 0.75, True, 0xFF, False, "explicit", True, jnp.float8_e4m3fn),
      ("ep4_emb20", 4, 1, 20, "fixed,16.0", 1.5, False, 0xFF, False, "explicit", True, jnp.float8_e4m3fn),
      ("ep4_unquant", 4, 1, 16, "", 1.5, False, 0xFF, False, "explicit", False, None),
      ("ep4_rowwise", 4, 1, 16, "rowwise", 1.5, False, 0xFF, False, "explicit", False, None),
      ("ep1_fixed", 1, 4, 16, "fixed,16.0", -1.0, False, 0xFF, False, "explicit", False, None),
  )
  def test_dispatch_defer_dequant(  # pylint: disable=too-many-positional-arguments
      self, ep, fsdp, emb, fwd_m, rbf, force_overflow, poison_byte, check_vma, shard_mode, expect_def, expected_qtype
  ):
    """`dispatch(defer_dequant=True)` returns `(q_arr, scale, route_ag)` for `fixed` + `ep > 1` on fwd and remat."""
    cfg, mesh, m = self._build_moe(
        ep=ep,
        fsdp=fsdp,
        emb_dim=emb,
        dtype="bfloat16",
        float32_gate_logits=False,
        shard_mode=shard_mode,
        check_vma=check_vma,
        ragged_buffer_factor=rbf,
        dispatch_fwd_method=fwd_m,
    )
    b, s, k = cfg.global_batch_size_to_train_on, cfg.max_target_length, cfg.num_experts_per_tok
    forced_sel = (
        np.broadcast_to(np.arange(k, dtype=np.int32)[None, None, :], (b, s, k)).copy() if force_overflow else None
    )
    x, route_in, specs = self._make_inputs(cfg, mesh, m, seed=161, has_mask=True, forced_sel=forced_sel)
    poison_fn = _make_poison_empty(poison_byte)
    buf = specs.buffer_size

    with jax.set_mesh(mesh), nn_partitioning.axis_rules(cfg.logical_axis_rules):
      with mock.patch("jax.lax.empty", side_effect=poison_fn):
        x_eager, xs_eager, rag_eager = jax.jit(lambda xi, ri: batch_split_ragged.dispatch(m, xi, ri))(x, route_in)
        w_recv, meta = batch_split_ragged.extract_route_residual(rag_eager)
        x_def, xs_def, rag_def = jax.jit(lambda xi, ri: batch_split_ragged.dispatch(m, xi, ri, defer_dequant=True))(
            x, route_in
        )
        x_rem, xs_rem, _ = jax.jit(
            lambda xi, ri, mt, wr: batch_split_ragged.dispatch(
                m, xi, ri, precomputed_meta=mt, precomputed_w_recv=wr, defer_dequant=True
            )
        )(x, route_in, meta, w_recv)

      if expect_def:
        rem_jaxpr = jax.make_jaxpr(
            lambda xi, ri, mt, wr: batch_split_ragged.dispatch(
                m, xi, ri, precomputed_meta=mt, precomputed_w_recv=wr, defer_dequant=True
            )
        )(x, route_in, meta, w_recv)
        rem_eqns = list(_collect_jaxpr_eqns(rem_jaxpr))
        self.assertEmpty([e for e in rem_eqns if e.primitive is jax.lax.all_gather_p])
        self.assertEmpty([e for e in rem_eqns if e.primitive is jax.lax.sort_p])
        r2as = [e for e in rem_eqns if e.primitive is jax.lax.ragged_all_to_all_p]
        self.assertLen(r2as, 1)
        self.assertEqual(r2as[0].invars[0].aval.shape[-1], emb)
        self.assertEqual(_find_r2a_buf_producers(rem_jaxpr, buf, emb), ["empty"])

    self.assertIsNone(xs_eager)
    np.testing.assert_allclose(
        np.asarray(rag_def[0], np.float32), np.asarray(w_recv, np.float32), rtol=0.0, atol=0.0, equal_nan=False
    )
    if expect_def:
      for q_arr, scale, label in ((x_def, xs_def, "fwd"), (x_rem, xs_rem, "remat")):
        self.assertEqual(q_arr.shape, x_eager.shape, label)
        self.assertEqual(q_arr.dtype, expected_qtype, label)
        self._assert_sharding_matches(q_arr, mesh, specs.x_recv_pspec, shard_mode, f"{label}_q")
        self.assertIsNotNone(scale, label)
        self.assertEqual(scale.shape, (x_eager.shape[0], 1, 1), label)
        self.assertEqual(scale.dtype, jnp.float32, label)
        self._assert_sharding_matches(scale, mesh, P(specs.x_recv_pspec[0], None, None), shard_mode, f"{label}_s")
        deq_np = np.asarray((q_arr.astype(jnp.float32) * scale).astype(x.dtype), np.float32)
        eager_np = np.asarray(x_eager, np.float32)
        ash_np = np.asarray(meta.all_shards_group_sizes)
        for t_idx in range(eager_np.shape[0]):
          kept = min(int(ash_np[t_idx, :, t_idx % ep].sum()), buf)
          np.testing.assert_allclose(deq_np[t_idx, :kept], eager_np[t_idx, :kept], rtol=0.0, atol=0.0, equal_nan=False)
    else:
      self.assertIsNone(xs_def)
      self.assertIsNone(xs_rem)
      np.testing.assert_allclose(
          np.asarray(x_def, np.float32), np.asarray(x_eager, np.float32), rtol=0.0, atol=0.0, equal_nan=False
      )
      np.testing.assert_allclose(
          np.asarray(x_rem, np.float32), np.asarray(x_eager, np.float32), rtol=0.0, atol=0.0, equal_nan=False
      )

  # PR coverage: `test_packed_dispatch_and_vjp_parity` and `test_combine_bwd_defer_dequant`.
  @pytest.mark.scheduled_only
  @parameterized.named_parameters(
      ("ep2_fsdp2_e4m3", 2, 2, 1, "fixed,16.0", "fixed,1024.0", 1.5, False, "explicit", True, jnp.float8_e4m3fn),
      ("ep4_e5m2_overflow", 4, 1, 1, "fixed,16.0@e5m2", "fixed,1024.0", 0.75, False, "explicit", True, jnp.float8_e5m2),
      ("ep2_tp2_fixed", 2, 1, 2, "fixed,16.0", "fixed,1024.0", 1.5, False, "explicit", True, jnp.float8_e4m3fn),
      ("ep2_fsdp2_vma", 2, 2, 1, "fixed,16.0", "fixed,1024.0", 1.5, True, "auto", True, jnp.float8_e4m3fn),
      ("ep4_unquant", 4, 1, 1, "", "", 1.5, False, "explicit", False, None),
      ("ep4_rowwise", 4, 1, 1, "rowwise", "rowwise", 1.5, False, "explicit", False, None),
      ("ep1_fixed", 1, 4, 1, "fixed,16.0", "fixed,1024.0", -1.0, False, "explicit", False, None),
  )
  def test_combine_prequantized_and_vjp(  # pylint: disable=too-many-positional-arguments
      self, ep, fsdp, tp, fwd_m, bwd_m, rbf, check_vma, shard_mode, expect_fp8, expected_qtype
  ):
    """`quantize_combine_input` + `combine(prequantized=True)` matches eager combine and `combine_bwd` via VJP."""
    cfg, mesh, m = self._build_moe(
        ep=ep,
        fsdp=fsdp,
        tp=tp,
        dtype="bfloat16",
        float32_gate_logits=False,
        shard_mode=shard_mode,
        check_vma=check_vma,
        ragged_buffer_factor=rbf,
        combine_fwd_method=fwd_m,
        combine_bwd_method=bwd_m,
    )
    x, route_in, specs = self._make_inputs(cfg, mesh, m, seed=171, has_mask=True)
    rng = np.random.default_rng(172)
    b, s, emb = cfg.global_batch_size_to_train_on, cfg.max_target_length, cfg.base_emb_dim
    g_out = jnp.asarray(rng.normal(size=(b, s, emb // tp)), dtype=x.dtype)
    if shard_mode == "explicit":
      g_out = jax.device_put(g_out, NamedSharding(mesh, specs.output_pspec))

    with jax.set_mesh(mesh), nn_partitioning.axis_rules(cfg.logical_axis_rules):
      _, _, rag = jax.jit(lambda xi, ri: batch_split_ragged.dispatch(m, xi, ri))(x, route_in)
      y_recv = jnp.asarray(rng.normal(size=(rag[0].shape[0], specs.buffer_size, emb // tp)), dtype=x.dtype)
      if shard_mode == "explicit":
        y_recv = jax.device_put(y_recv, NamedSharding(mesh, specs.y_recv_pspec))
      y_q = jax.jit(lambda yr, xi: batch_split_ragged.quantize_combine_input(m, yr, xi))(y_recv, x)
      self._assert_sharding_matches(y_q, mesh, specs.y_recv_pspec, shard_mode, "y_q")
      self.assertEqual(y_q.dtype, expected_qtype if expect_fp8 else y_recv.dtype)

      out_ref = jax.jit(lambda yr, xi, r: batch_split_ragged.combine(m, yr, xi, r))(y_recv, x, rag)
      out_pre = jax.jit(lambda yq, xi, r: batch_split_ragged.combine(m, yq, xi, r, prequantized=True))(y_q, x, rag)
      np.testing.assert_allclose(
          np.asarray(out_pre, np.float32), np.asarray(out_ref, np.float32), rtol=0.0, atol=0.0, equal_nan=False
      )

      if expect_fp8:
        # Dequantizes to `m.dtype` (bf16), not `moe_inputs_ref.dtype` (e.g. f32 in inhomogeneous engine).
        out_f32_ref = jax.jit(
            lambda yq, xi, r: batch_split_ragged.combine(m, yq, xi.astype(jnp.float32), r, prequantized=True)
        )(y_q, x, rag)
        self.assertEqual(out_f32_ref.dtype, jnp.dtype(m.dtype))
        np.testing.assert_allclose(
            np.asarray(out_f32_ref, np.float32), np.asarray(out_ref, np.float32), rtol=0.0, atol=0.0, equal_nan=False
        )
        with self.assertRaises(ValueError):
          batch_split_ragged.combine(m, y_recv, x, rag, prequantized=True)
        eqns = list(
            _collect_jaxpr_eqns(
                jax.make_jaxpr(lambda yq, xi, r: batch_split_ragged.combine(m, yq, xi, r, prequantized=True))(y_q, x, rag)
            )
        )
        r2as = [e for e in eqns if e.primitive is jax.lax.ragged_all_to_all_p]
        self.assertLen(r2as, 1)
        self.assertEqual(r2as[0].invars[0].aval.dtype, expected_qtype)
        self.assertEmpty([e for e in eqns if e.primitive is jax.lax.clamp_p])

      with mock.patch("jax.lax.empty", side_effect=_make_poison_empty(0xFF)):

        def _vjp_fn(yq, go, xi, r):
          _, vjp = jax.vjp(lambda z: batch_split_ragged.combine(m, z, xi, r, prequantized=True), yq)
          return vjp(go)[0], batch_split_ragged.combine_bwd(m, go, xi, r, defer_dequant=False)

        gy_vjp, gy_ref = jax.jit(_vjp_fn)(y_q, g_out, x, rag)
      self.assertEqual(gy_vjp.dtype, x.dtype)
      np.testing.assert_allclose(
          np.asarray(gy_vjp, np.float32), np.asarray(gy_ref, np.float32), rtol=0.0, atol=0.0, equal_nan=False
      )

  def test_use_tpu_wire_predicate(self):
    """`_use_tpu_wire` returns True only when the mesh first device reports platform `tpu`."""
    _, cpu_mesh, m = self._build_moe(ep=2, fsdp=2)
    self.assertEqual(
        batch_split_ragged._use_tpu_wire(m),  # pylint: disable=protected-access
        cpu_mesh.devices.flat[0].platform == "tpu",
    )
    tpu_dev = types.SimpleNamespace(platform="tpu", device_kind="TPU v6e")
    gpu_dev = types.SimpleNamespace(platform="gpu", device_kind="NVIDIA B200")
    self.assertTrue(
        batch_split_ragged._use_tpu_wire(  # pylint: disable=protected-access
            types.SimpleNamespace(mesh=types.SimpleNamespace(devices=np.array([tpu_dev], dtype=object)))
        )
    )
    self.assertFalse(
        batch_split_ragged._use_tpu_wire(  # pylint: disable=protected-access
            types.SimpleNamespace(mesh=types.SimpleNamespace(devices=np.array([gpu_dev], dtype=object)))
        )
    )
    tpu_abs = AbstractMesh(
        (4,), ("expert",), axis_types=(AxisType.Explicit,), abstract_device=AbstractDevice("TPU7x", 2, "tpu")
    )
    gpu_abs = AbstractMesh(
        (4,), ("expert",), axis_types=(AxisType.Explicit,), abstract_device=AbstractDevice("NVIDIA B200", 1, "gpu")
    )
    self.assertTrue(batch_split_ragged._use_tpu_wire(types.SimpleNamespace(mesh=tpu_abs)))  # pylint: disable=protected-access
    self.assertFalse(batch_split_ragged._use_tpu_wire(types.SimpleNamespace(mesh=gpu_abs)))  # pylint: disable=protected-access

  def _assert_tpu_wire_jaxpr_for(self, emb_dim: int, expect_3d: bool, method: str, has_scale: bool, rbf: float = 0.75):
    """Traces TPU-wire jaxprs for one `(emb_dim, method, rbf)` combination without XLA compilation."""
    cfg, mesh, m = self._build_moe(
        ep=4,
        fsdp=1,
        emb_dim=emb_dim,
        dtype="bfloat16",
        shard_mode="explicit",
        ragged_buffer_factor=rbf,
        dispatch_fwd_method=method,
        dispatch_bwd_method=method,
        combine_fwd_method=method,
        combine_bwd_method=method,
    )
    x, route_in, specs = self._make_inputs(cfg, mesh, m, seed=211, has_dens=True, has_mask=True)
    w, sel, dens, mask = route_in
    buf = specs.buffer_size
    t_size = int(np.prod([mesh.shape[a] for a in specs.tok_axes]))
    rng = np.random.default_rng(212)
    g_x_recv = jax.device_put(
        jnp.asarray(rng.normal(size=(t_size, buf, emb_dim)), dtype=x.dtype),
        NamedSharding(mesh, specs.x_recv_pspec),
    )
    g_w_recv = jax.device_put(
        jnp.asarray(rng.normal(size=(t_size, buf)), dtype=jnp.float32),
        NamedSharding(mesh, specs.w_recv_pspec),
    )
    g_dens = jax.device_put(jnp.zeros_like(dens), NamedSharding(mesh, specs.dens_pspec))
    g_out = jax.device_put(jnp.asarray(rng.normal(size=x.shape), dtype=x.dtype), NamedSharding(mesh, specs.output_pspec))

    with (
        jax.set_mesh(mesh),
        nn_partitioning.axis_rules(cfg.logical_axis_rules),
        mock.patch.object(batch_split_ragged, "_use_tpu_wire", return_value=True),
    ):

      def _disp_fresh(xi, wi, si, di, mi):
        return batch_split_ragged.dispatch(m, xi, (wi, si, di, mi))

      disp_jp = jax.make_jaxpr(_disp_fresh)(x, w, sel, dens, mask)
      _, _, (w_recv_abs, _, _, _, meta_abs) = jax.eval_shape(_disp_fresh, x, w, sel, dens, mask)

      w_recv_sh = jax.device_put(jnp.zeros(w_recv_abs.shape, w_recv_abs.dtype), NamedSharding(mesh, specs.w_recv_pspec))
      meta_sh = jax.tree.map(
          lambda a, ps: jax.device_put(jnp.zeros(a.shape, a.dtype), NamedSharding(mesh, ps)),
          meta_abs,
          specs.meta_pspecs,
      )
      rag_dummy = (w_recv_sh, dens, sel, mask, meta_sh)
      y_recv_sh = jax.device_put(jnp.zeros((t_size, buf, emb_dim), x.dtype), NamedSharding(mesh, specs.y_recv_pspec))

      cases = [
          ("disp_fresh", disp_jp, False),
          (
              "disp_remat",
              jax.make_jaxpr(
                  lambda xi, wi, si, di, mi, mt, wr: batch_split_ragged.dispatch(
                      m, xi, (wi, si, di, mi), precomputed_meta=mt, precomputed_w_recv=wr
                  )
              )(x, w, sel, dens, mask, meta_sh, w_recv_sh),
              False,
          ),
          (
              "dispatch_bwd",
              jax.make_jaxpr(
                  lambda xi, wi, si, di, mi, gxr, gwr, gd, r: batch_split_ragged.dispatch_bwd(
                      m, xi, (wi, si, di, mi), gxr, (gwr, gd), r
                  )
              )(x, w, sel, dens, mask, g_x_recv, g_w_recv, g_dens, rag_dummy),
              True,
          ),
          (
              "combine_eager",
              jax.make_jaxpr(lambda yr, xi, r: batch_split_ragged.combine(m, yr, xi, r))(y_recv_sh, x, rag_dummy),
              False,
          ),
          (
              "combine_bwd_eager",
              jax.make_jaxpr(lambda go, xi, r: batch_split_ragged.combine_bwd(m, go, xi, r, defer_dequant=False))(
                  g_out, x, rag_dummy
              ),
              True,
          ),
      ]
      if method == "fixed,16.0":
        y_q_sh = jax.device_put(
            jnp.zeros((t_size, buf, emb_dim), jnp.float8_e4m3fn), NamedSharding(mesh, specs.y_recv_pspec)
        )
        cases.extend(
            [
                (
                    "disp_deferred",
                    jax.make_jaxpr(
                        lambda xi, wi, si, di, mi: batch_split_ragged.dispatch(
                            m, xi, (wi, si, di, mi), defer_dequant=True
                        )
                    )(x, w, sel, dens, mask),
                    False,
                ),
                (
                    "combine_prequant",
                    jax.make_jaxpr(lambda yq, xi, r: batch_split_ragged.combine(m, yq, xi, r, prequantized=True))(
                        y_q_sh, x, rag_dummy
                    ),
                    False,
                ),
                (
                    "combine_bwd_deferred",
                    jax.make_jaxpr(lambda go, xi, r: batch_split_ragged.combine_bwd(m, go, xi, r, defer_dequant=True))(
                        g_out, x, rag_dummy
                    ),
                    True,
                ),
            ]
        )
      if not method and emb_dim == 1024 and rbf > 0.0:

        def _disp_vjp_single(xi, wi, si, di, mi, gxr, gwr, gd):
          def _fn(a, b_):
            xv, _, rag = batch_split_ragged.dispatch(m, a, (b_, si, di, mi))
            return xv, rag[0], rag[1]

          _, vjp_fn = jax.vjp(_fn, xi, wi)
          return vjp_fn((gxr, gwr, gd))

        def _comb_vjp(yr, go, xi, r):
          _, vjp_fn = jax.vjp(lambda z: batch_split_ragged.combine(m, z, xi, r), yr)
          return vjp_fn(go)[0]

        cases.extend(
            [
                (
                    "dispatch_vjp",
                    jax.make_jaxpr(_disp_vjp_single)(x, w, sel, dens, mask, g_x_recv, g_w_recv, g_dens),
                    True,
                ),
                ("combine_vjp", jax.make_jaxpr(_comb_vjp)(y_recv_sh, g_out, x, rag_dummy), True),
            ]
        )

    for cname, jp, expect_zero_a2a in cases:
      infos = _find_all_r2a_info(jp)
      self.assertNotEmpty(infos, cname)
      is_deferred = cname in ("disp_deferred", "combine_bwd_deferred", "combine_prequant")
      is_packed_rowwise_disp_bwd = cname == "dispatch_bwd" and method == "rowwise"
      # Expected per-leg receive-buffer producer and post-collective `select_n` on the TPU wire:
      tok_empty_map = {
          "disp_fresh": bool(method) or rbf <= 0.0,
          "disp_remat": bool(method) or rbf <= 0.0,
          "dispatch_bwd": (not is_packed_rowwise_disp_bwd) and (expect_3d or bool(method)),
          "combine_eager": method == "rowwise" or (not method and expect_3d),
          "combine_bwd_eager": bool(method),
          "disp_deferred": True,
          "combine_prequant": False,
          "combine_bwd_deferred": True,
      }
      tok_select_map = {
          "disp_fresh": bool(method),
          "disp_remat": bool(method),
          "dispatch_bwd": (not is_packed_rowwise_disp_bwd) and (expect_3d or bool(method)),
          "combine_eager": method == "rowwise" or (not method and expect_3d),
          "combine_bwd_eager": bool(method),
          "disp_deferred": False,
          "combine_prequant": False,
          "combine_bwd_deferred": False,
      }
      for op_shape, op_dt, prod, uses_concat, has_select in infos:
        if len(op_shape) > 1:
          if is_packed_rowwise_disp_bwd:
            self.assertTrue(
                len(op_shape) == 2 and op_shape[1] >= emb_dim + 4, f"{cname}: expected 2D packed width, got {op_shape}"
            )
            self.assertTrue(uses_concat, f"{cname}: expected packed concatenate for rowwise dispatch_bwd")
            self.assertEqual(prod, "broadcast_in_dim", f"{cname}: expected zeros buf, got {prod}")
            self.assertFalse(has_select, f"{cname}: unexpected post-collective select_n")
          else:
            self.assertFalse(uses_concat, f"{cname}: unexpected concatenate feeding R2A {op_shape} {op_dt}")
            if expect_3d and not is_deferred:
              self.assertEqual(
                  op_shape[1:], (emb_dim // 128, 128), f"{cname}: expected rank-3 token wire, got {op_shape}"
              )
            else:
              self.assertEqual(op_shape[1:], (emb_dim,), f"{cname}: expected rank-2 token wire, got {op_shape}")
            if cname in tok_empty_map:
              want_empty = tok_empty_map[cname]
              self.assertEqual(prod, "empty" if want_empty else "broadcast_in_dim", f"{cname}: token buf {op_shape}")
              self.assertEqual(has_select, tok_select_map[cname], f"{cname}: token post-select {op_shape}")
        else:
          self.assertEqual(op_dt, jnp.float32, f"{cname}: expected f32 1D weight/scale, got {op_dt}")
          self.assertFalse(uses_concat, f"{cname}: unexpected concatenate on 1D R2A")
          want_1d_empty = not is_packed_rowwise_disp_bwd
          self.assertEqual(prod, "empty" if want_1d_empty else "broadcast_in_dim", f"{cname}: 1D buf")
      if cname == "dispatch_vjp":
        tok_infos = [i for i in infos if len(i[0]) > 1]
        self.assertEqual([(i[2], i[4]) for i in tok_infos], [("broadcast_in_dim", False), ("empty", True)], cname)
      elif cname == "combine_vjp":
        tok_infos = [i for i in infos if len(i[0]) > 1]
        self.assertEqual([(i[2], i[4]) for i in tok_infos], [("empty", True), ("broadcast_in_dim", False)], cname)
      if has_scale and cname in ("disp_fresh", "dispatch_bwd", "combine_eager", "combine_bwd_eager", "disp_remat"):
        self.assertGreaterEqual(sum(1 for shp, *_ in infos if len(shp) == 1), 1, cname)
      if expect_zero_a2a:
        a2as = [e for e in _collect_jaxpr_eqns(jp) if e.primitive is jax.lax.all_to_all_p]
        self.assertEmpty(a2as, f"{cname}: unexpected all_to_all ops: {a2as}")

  def test_tpu_wire_jaxpr_contract(self):
    """On TPU wire, buffer producers, post-collective masks, 3D/2D shapes, and 0 `all_to_all` match expectations."""
    for emb_dim, expect_3d in ((1024, True), (16, False)):
      for method, has_scale in (("", False), ("fixed,16.0", False), ("rowwise", True)):
        self._assert_tpu_wire_jaxpr_for(emb_dim, expect_3d, method, has_scale)
    self._assert_tpu_wire_jaxpr_for(1024, True, "", False, rbf=-1.0)

  def _run_tpu_wire_parity_and_poison(  # pylint: disable=too-many-positional-arguments
      self,
      *,
      ep: int,
      fsdp: int,
      tp: int,
      emb_dim: int,
      dtype: str,
      fwd_m: str,
      bwd_m: str,
      rbf: float,
      force_overflow: bool,
      has_mask: bool,
      use_ragged_sort: bool,
      check_vma: bool,
      shard_mode: str,
      poison_byte: int,
      seed: int,
      include_deferred_prequant: bool = True,
  ):
    """Verifies exact `tpu_wire=True` vs `False` parity and NaN-poison safety across all 4 public primitives."""
    cfg, mesh, m = self._build_moe(
        ep=ep,
        fsdp=fsdp,
        tp=tp,
        emb_dim=emb_dim,
        dtype=dtype,
        float32_gate_logits=False,
        shard_mode=shard_mode,
        check_vma=check_vma,
        ragged_buffer_factor=rbf,
        use_ragged_sort=use_ragged_sort,
        dispatch_fwd_method=fwd_m,
        dispatch_bwd_method=bwd_m,
        combine_fwd_method=fwd_m,
        combine_bwd_method=bwd_m,
    )
    b, s, k = cfg.global_batch_size_to_train_on, cfg.max_target_length, cfg.num_experts_per_tok
    forced_sel = None
    if force_overflow or has_mask:
      rng_sel = np.random.default_rng(seed + 5)
      if force_overflow:
        forced_sel = np.broadcast_to(np.arange(k, dtype=np.int32)[None, None, :], (b, s, k)).copy()
      else:
        forced_sel = (
            np.stack([rng_sel.choice(cfg.num_experts, size=k, replace=False) for _ in range(b * s)], axis=0)
            .reshape(b, s, k)
            .astype(np.int32)
        )
      forced_sel[0, 0, -1] = -1

    x, route_in, specs = self._make_inputs(
        cfg,
        mesh,
        m,
        seed=seed,
        has_dens=True,
        has_mask=has_mask,
        forced_sel=forced_sel,
        spread_rows=("rowwise" in (fwd_m, bwd_m)),
    )
    w, sel, dens, mask = route_in
    rng = np.random.default_rng(seed + 1)
    t_size = int(np.prod([mesh.shape[a] for a in specs.tok_axes]))
    g_x_recv = jnp.asarray(rng.normal(size=(t_size, specs.buffer_size, emb_dim)), dtype=x.dtype)
    g_w_recv = jnp.asarray(rng.normal(size=(t_size, specs.buffer_size)), dtype=jnp.float32)
    g_dens = jnp.asarray(rng.normal(size=dens.shape), dtype=dens.dtype)
    y_recv = jnp.asarray(rng.normal(size=(t_size, specs.buffer_size, emb_dim // tp)), dtype=x.dtype)
    g_out = jnp.asarray(rng.normal(size=(b, s, emb_dim // tp)), dtype=x.dtype)
    if shard_mode == "explicit":
      g_x_recv = jax.device_put(g_x_recv, NamedSharding(mesh, specs.x_recv_pspec))
      g_w_recv = jax.device_put(g_w_recv, NamedSharding(mesh, specs.w_recv_pspec))
      g_dens = jax.device_put(g_dens, NamedSharding(mesh, specs.dens_pspec))
      y_recv = jax.device_put(y_recv, NamedSharding(mesh, specs.y_recv_pspec))
      g_out = jax.device_put(g_out, NamedSharding(mesh, specs.output_pspec))

    zero_init_disp = rbf > 0.0 or (not use_ragged_sort and batch_split_ragged._has_expert_quantization(m))  # pylint: disable=protected-access
    disp_tail_zero = zero_init_disp or bool(fwd_m)
    do_def_preq = include_deferred_prequant and ep > 1 and fwd_m.startswith("fixed,") and bwd_m.startswith("fixed,")

    def _run_bundle(tpu_wire: bool, poison_fn=None):
      def _bundle(xi, wi, si, di, mi, gxr, gwr, gd, yr, go):  # pylint: disable=too-many-positional-arguments
        x_fwd, xs_fwd, rag_fwd = batch_split_ragged.dispatch(m, xi, (wi, si, di, mi))
        w_fwd, _, _, _, meta = rag_fwd

        def _disp_differentiable(a, b_):
          xv, _, rag = batch_split_ragged.dispatch(m, a, (b_, si, di, mi))
          if not disp_tail_zero:

            @functools.partial(
                jax.shard_map,
                mesh=mesh,
                in_specs=(specs.x_recv_pspec, specs.meta_pspecs),
                out_specs=specs.x_recv_pspec,
                check_vma=check_vma,
            )
            def _zero_tail(al, ml):
              kept = jnp.sum(ml.all_shards_group_sizes[0, :, jax.lax.axis_index(specs.ep_axis)])
              valid = (jnp.arange(specs.buffer_size, dtype=kept.dtype) < kept)[:, None]
              return jnp.where(valid, al[0], jnp.zeros((), al.dtype))[None]

            xv = _zero_tail(xv, rag[4])
          return xv, rag[0], rag[1]

        (_, _, _), vjp_d = jax.vjp(_disp_differentiable, xi, wi)
        gx_vjp, gw_vjp = vjp_d((gxr, gwr, gd))

        rag_full = (w_fwd, di, si, mi, meta)
        x_rem, xs_rem, _ = batch_split_ragged.dispatch(
            m, xi, (wi, si, di, mi), precomputed_meta=meta, precomputed_w_recv=w_fwd
        )
        gx_exp, (gw_exp, gd_exp) = batch_split_ragged.dispatch_bwd(m, xi, (wi, si, di, mi), gxr, (gwr, gd), rag_full)

        # Combine (eager + autodiff VJP) and combine_bwd (eager).
        c_eager, vjp_c = jax.vjp(lambda y_: batch_split_ragged.combine(m, y_, xi, rag_full), yr)
        (gy_vjp,) = vjp_c(go)
        cb_eager = batch_split_ragged.combine_bwd(m, go, xi, rag_full, defer_dequant=False)

        extra = ()
        if do_def_preq:
          x_df, xs_df, rag_df = batch_split_ragged.dispatch(m, xi, (wi, si, di, mi), defer_dequant=True)
          x_dr, xs_dr, _ = batch_split_ragged.dispatch(
              m, xi, (wi, si, di, mi), precomputed_meta=meta, precomputed_w_recv=w_fwd, defer_dequant=True
          )
          yq = batch_split_ragged.quantize_combine_input(m, yr, xi)
          c_pre, vjp_cp = jax.vjp(lambda z: batch_split_ragged.combine(m, z, xi, rag_full, prequantized=True), yq)
          (gy_pre_vjp,) = vjp_cp(go)
          cb_df, cb_dfs = batch_split_ragged.combine_bwd(m, go, xi, rag_full, defer_dequant=True)
          extra = (x_df, xs_df, rag_df[0], x_dr, xs_dr, c_pre, gy_pre_vjp, cb_df, cb_dfs)

        return (
            x_fwd,
            xs_fwd,
            w_fwd,
            meta,
            x_rem,
            xs_rem,
            gx_vjp,
            gw_vjp,
            gx_exp,
            gw_exp,
            gd_exp,
            c_eager,
            gy_vjp,
            cb_eager,
            extra,
        )

      with mock.patch.object(batch_split_ragged, "_use_tpu_wire", return_value=tpu_wire):
        if poison_fn is None:
          return jax.jit(_bundle)(x, w, sel, dens, mask, g_x_recv, g_w_recv, g_dens, y_recv, g_out)

        def _poison_bundle(*args):
          return _bundle(*args)

        with mock.patch("jax.lax.empty", side_effect=poison_fn) as empty_spy:
          res = jax.jit(_poison_bundle)(x, w, sel, dens, mask, g_x_recv, g_w_recv, g_dens, y_recv, g_out)
        self.assertGreater(empty_spy.call_count, 0)
        return res

    with jax.set_mesh(mesh), nn_partitioning.axis_rules(cfg.logical_axis_rules):
      ref = _run_bundle(False)
      tpu = _run_bundle(True)
      tpu_poison = _run_bundle(True, poison_fn=_make_poison_empty(poison_byte))

    meta_ref = ref[3]
    ash_np = np.asarray(meta_ref.all_shards_group_sizes)
    ep_by_t = self._ep_by_t(specs, mesh)

    # Compare whole arrays wherever tail is zero today, and `[t, :kept]` where uninitialized by design.
    for cand_idx, (cand, label) in enumerate(((tpu, "tpu_vs_ref"), (tpu_poison, "poison_vs_ref"))):
      del cand_idx
      # Whole zero-tailed arrays: w_fwd, gx/gw VJP & explicit, gd_exp, c_eager, gy_vjp, cb_eager.
      for idx, name in (
          (2, "w_fwd"),
          (6, "gx_vjp"),
          (7, "gw_vjp"),
          (8, "gx_exp"),
          (9, "gw_exp"),
          (10, "gd_exp"),
          (11, "c_eager"),
          (12, "gy_vjp"),
          (13, "cb_eager"),
      ):
        a = np.asarray(cand[idx], np.float32)
        b_arr = np.asarray(ref[idx], np.float32)
        self.assertTrue(np.all(np.isfinite(a)), f"{label}:{name}")
        np.testing.assert_allclose(a, b_arr, rtol=0.0, atol=0.0, equal_nan=False, err_msg=f"{label}:{name}")

      for idx, name in ((0, "x_fwd"), (4, "x_rem")):
        a = np.asarray(cand[idx], np.float32)
        b_arr = np.asarray(ref[idx], np.float32)
        if disp_tail_zero:
          self.assertTrue(np.all(np.isfinite(a)), f"{label}:{name}")
          np.testing.assert_allclose(a, b_arr, rtol=0.0, atol=0.0, equal_nan=False, err_msg=f"{label}:{name}")
        else:
          for t_idx, ep_idx in enumerate(ep_by_t):
            kept = min(int(ash_np[t_idx, :, ep_idx].sum()), specs.buffer_size)
            self.assertTrue(np.all(np.isfinite(a[t_idx, :kept])), f"{label}:{name}")
            np.testing.assert_allclose(
                a[t_idx, :kept], b_arr[t_idx, :kept], rtol=0.0, atol=0.0, equal_nan=False, err_msg=f"{label}:{name}"
            )

      if do_def_preq:
        # extra = (x_df, xs_df, rag_df[0], x_dr, xs_dr, c_pre, gy_pre_vjp, cb_df, cb_dfs)
        c_ex, r_ex = cand[14], ref[14]
        for idx, name in ((1, "xs_df"), (2, "w_df"), (4, "xs_dr"), (5, "c_pre"), (6, "gy_pre_vjp"), (8, "cb_dfs")):
          a = np.asarray(c_ex[idx], np.float32)
          b_arr = np.asarray(r_ex[idx], np.float32)
          self.assertTrue(np.all(np.isfinite(a)), f"{label}:{name}")
          np.testing.assert_allclose(a, b_arr, rtol=0.0, atol=0.0, equal_nan=False, err_msg=f"{label}:{name}")
        for idx, name in ((0, "x_df"), (3, "x_dr"), (7, "cb_df")):
          a = np.asarray(c_ex[idx], np.float32)
          b_arr = np.asarray(r_ex[idx], np.float32)
          for t_idx, ep_idx in enumerate(ep_by_t):
            kept = min(int(ash_np[t_idx, :, ep_idx].sum()), specs.buffer_size)
            self.assertTrue(np.all(np.isfinite(a[t_idx, :kept])), f"{label}:{name}")
            np.testing.assert_allclose(
                a[t_idx, :kept], b_arr[t_idx, :kept], rtol=0.0, atol=0.0, equal_nan=False, err_msg=f"{label}:{name}"
            )

    if force_overflow:
      self.assertGreater(int(ash_np[0, :, 0].sum()), specs.buffer_size)

  def test_tpu_wire_parity_and_poison_pr(self):
    """Fast PR coverage: TPU wire matches packed wire and stays NaN-safe across overflow and dropless+masked."""
    self._run_tpu_wire_parity_and_poison(
        ep=4,
        fsdp=1,
        tp=1,
        emb_dim=16,
        dtype="bfloat16",
        fwd_m="fixed,16.0",
        bwd_m="fixed,1024.0",
        rbf=0.75,
        force_overflow=True,
        has_mask=True,
        use_ragged_sort=False,
        check_vma=False,
        shard_mode="explicit",
        poison_byte=0xFF,
        seed=301,
        include_deferred_prequant=True,
    )
    self._run_tpu_wire_parity_and_poison(
        ep=4,
        fsdp=1,
        tp=1,
        emb_dim=1024,
        dtype="bfloat16",
        fwd_m="",
        bwd_m="",
        rbf=-1.0,
        force_overflow=False,
        has_mask=True,
        use_ragged_sort=True,
        check_vma=False,
        shard_mode="explicit",
        poison_byte=0x7F,
        seed=305,
        include_deferred_prequant=False,
    )
    self._run_tpu_wire_parity_and_poison(
        ep=2,
        fsdp=2,
        tp=1,
        emb_dim=16,
        dtype="bfloat16",
        fwd_m="fixed,16.0@e5m2",
        bwd_m="fixed,1024.0@e4m3",
        rbf=1.5,
        force_overflow=False,
        has_mask=True,
        use_ragged_sort=False,
        check_vma=True,
        shard_mode="auto",
        poison_byte=0xFF,
        seed=315,
        include_deferred_prequant=False,
    )

  # PR coverage: `test_tpu_wire_parity_and_poison_pr` and `test_tpu_wire_jaxpr_contract`.
  @parameterized.named_parameters(
      (
          "ep4_plain_dropless_masked",
          4,
          1,
          1,
          16,
          "bfloat16",
          "",
          "",
          -1.0,
          False,
          True,
          False,
          False,
          "explicit",
          0xFF,
          311,
      ),
      ("ep4_plain_overflow", 4, 1, 1, 16, "bfloat16", "", "", 0.75, True, True, False, False, "explicit", 0xFF, 312),
      (
          "ep4_rowwise_dropless",
          4,
          1,
          1,
          16,
          "bfloat16",
          "rowwise",
          "rowwise",
          -1.0,
          False,
          True,
          False,
          False,
          "explicit",
          0x7F,
          313,
      ),
      (
          "ep4_rowwise_overflow",
          4,
          1,
          1,
          16,
          "bfloat16",
          "rowwise",
          "rowwise",
          0.75,
          True,
          True,
          False,
          False,
          "explicit",
          0xFF,
          314,
      ),
      (
          "ep2_tp2_fixed",
          2,
          1,
          2,
          16,
          "bfloat16",
          "fixed,16.0",
          "fixed,1024.0",
          0.75,
          True,
          True,
          False,
          False,
          "explicit",
          0x7F,
          316,
      ),
      (
          "ep4_d1024_plain_overflow",
          4,
          1,
          1,
          1024,
          "bfloat16",
          "",
          "",
          0.75,
          True,
          True,
          False,
          False,
          "explicit",
          0xFF,
          317,
      ),
      (
          "ep4_d640_plain_overflow",
          4,
          1,
          1,
          640,
          "bfloat16",
          "",
          "",
          0.75,
          True,
          True,
          False,
          False,
          "explicit",
          0xFF,
          318,
      ),
      (
          "ep4_d1024_rowwise_overflow",
          4,
          1,
          1,
          1024,
          "bfloat16",
          "rowwise",
          "rowwise",
          0.75,
          True,
          True,
          False,
          False,
          "explicit",
          0xFF,
          319,
      ),
  )
  @pytest.mark.scheduled_only
  def test_tpu_wire_parity_and_poison_matrix(  # pylint: disable=too-many-positional-arguments
      self,
      ep,
      fsdp,
      tp,
      emb_dim,
      dtype,
      fwd_m,
      bwd_m,
      rbf,
      force_overflow,
      has_mask,
      use_ragged_sort,
      check_vma,
      shard_mode,
      poison_byte,
      seed,
  ):
    """Scheduled sweep across plain/rowwise/fixed, dropless+masked, capped overflow, check_vma, TP, and D=1024."""
    self._run_tpu_wire_parity_and_poison(
        ep=ep,
        fsdp=fsdp,
        tp=tp,
        emb_dim=emb_dim,
        dtype=dtype,
        fwd_m=fwd_m,
        bwd_m=bwd_m,
        rbf=rbf,
        force_overflow=force_overflow,
        has_mask=has_mask,
        use_ragged_sort=use_ragged_sort,
        check_vma=check_vma,
        shard_mode=shard_mode,
        poison_byte=poison_byte,
        seed=seed,
    )


class BatchSplitRaggedTPUTest(_BatchSplitRaggedHelpers, parameterized.TestCase):
  """Real-TPU parity and HLO contract tests for `batch_split_ragged`."""

  @staticmethod
  def _assert_no_entry_buffer_broadcast(hlo_text: str, min_buf_elems: int, label: str):
    """Asserts the HLO ENTRY computation contains no standalone buffer-sized broadcast."""
    entry_lines = []
    in_entry = False
    for line in hlo_text.splitlines():
      if line.startswith("ENTRY "):
        in_entry = True
      if in_entry:
        entry_lines.append(line)
        if line.strip() == "}":
          break
    if not entry_lines:
      raise AssertionError(f"{label}: could not locate ENTRY computation in HLO.")
    bad = []
    for line in entry_lines:
      if "=" not in line:
        continue
      lhs, rhs = line.split("=", 1)
      if re.search(r"\bbroadcast\(", rhs):
        m = re.search(r"\[([\d,]+)\]", lhs)
        if m and math.prod(int(d) for d in m.group(1).split(",")) >= min_buf_elems:
          bad.append(line.strip())
    if bad:
      raise AssertionError(f"{label}: unexpected ENTRY buffer-sized broadcast(s): {bad}")

  @parameterized.named_parameters(
      ("d1024", 1024, 0.75, "", "", True, False),
      ("d640", 640, 0.75, "", "", True, False),
      ("d1024_rowwise", 1024, 0.75, "rowwise", "rowwise", True, True),
      ("d1024_dropless_masked", 1024, -1.0, "", "", False, False),
  )
  @pytest.mark.tpu_only
  def test_tpu_wire_parity_and_no_entry_broadcast(  # pylint: disable=too-many-positional-arguments
      self,
      emb_dim: int,
      rbf: float,
      fwd_m: str,
      bwd_m: str,
      force_overflow: bool,
      spread_rows: bool,
  ):
    """4-chip TPU wire matches packed wire across capped/dropless/rowwise FP8 and emits 0 ENTRY buffer broadcasts."""
    if jax.device_count() < 4:
      self.skipTest(f"Requires >= 4 TPU devices, got {jax.device_count()}.")
    cfg, mesh, m = self._build_moe(
        ep=4,
        fsdp=1,
        tp=1,
        emb_dim=emb_dim,
        dtype="bfloat16",
        float32_gate_logits=True,
        shard_mode="explicit",
        check_vma=False,
        ragged_buffer_factor=rbf,
        dispatch_fwd_method=fwd_m,
        dispatch_bwd_method=bwd_m,
        combine_fwd_method=fwd_m,
        combine_bwd_method=bwd_m,
    )
    self.assertTrue(batch_split_ragged._use_tpu_wire(m))  # pylint: disable=protected-access
    b, s, k = cfg.global_batch_size_to_train_on, cfg.max_target_length, cfg.num_experts_per_tok
    seed_base = 401 + emb_dim + (100 if fwd_m else 0) + (200 if rbf < 0 else 0)
    rng_sel = np.random.default_rng(seed_base + 5)
    if force_overflow:
      forced_sel = np.broadcast_to(np.arange(k, dtype=np.int32)[None, None, :], (b, s, k)).copy()
    else:
      forced_sel = (
          np.stack([rng_sel.choice(cfg.num_experts, size=k, replace=False) for _ in range(b * s)], axis=0)
          .reshape(b, s, k)
          .astype(np.int32)
      )
    forced_sel[0, 0, -1] = -1
    x, route_in, specs = self._make_inputs(
        cfg,
        mesh,
        m,
        seed=seed_base,
        has_dens=True,
        has_mask=True,
        forced_sel=forced_sel,
        spread_rows=spread_rows,
    )
    w, sel, dens, mask = route_in
    rng = np.random.default_rng(seed_base + 1)
    t_size = int(np.prod([mesh.shape[a] for a in specs.tok_axes]))
    n_slots = (b // t_size) * s * k
    g_x_recv = jax.device_put(
        jnp.asarray(rng.normal(size=(t_size, specs.buffer_size, emb_dim)), dtype=x.dtype),
        NamedSharding(mesh, specs.x_recv_pspec),
    )
    g_w_recv = jax.device_put(
        jnp.asarray(rng.normal(size=(t_size, specs.buffer_size)), dtype=jnp.float32),
        NamedSharding(mesh, specs.w_recv_pspec),
    )
    g_dens = jax.device_put(
        jnp.asarray(rng.normal(size=dens.shape), dtype=dens.dtype), NamedSharding(mesh, specs.dens_pspec)
    )
    y_recv = jax.device_put(
        jnp.asarray(rng.normal(size=(t_size, specs.buffer_size, emb_dim)), dtype=x.dtype),
        NamedSharding(mesh, specs.y_recv_pspec),
    )
    g_out = jax.device_put(
        jnp.asarray(rng.normal(size=(b, s, emb_dim)), dtype=x.dtype),
        NamedSharding(mesh, specs.output_pspec),
    )

    def _compile_and_run(tpu_wire: bool):
      @jax.jit
      def _disp_fn(xi, wi, si, di, mi):
        return batch_split_ragged.dispatch(m, xi, (wi, si, di, mi))

      @jax.jit
      def _disp_bwd_fn(xi, wi, si, di, mi, gxr, gwr, gd, r):
        return batch_split_ragged.dispatch_bwd(m, xi, (wi, si, di, mi), gxr, (gwr, gd), r)

      @jax.jit
      def _comb_fn(yr, xi, r):
        return batch_split_ragged.combine(m, yr, xi, r)

      @jax.jit
      def _comb_bwd_fn(go, xi, r):
        return batch_split_ragged.combine_bwd(m, go, xi, r, defer_dequant=False)

      ctx = (
          contextlib.nullcontext()
          if tpu_wire
          else mock.patch.object(batch_split_ragged, "_use_tpu_wire", return_value=False)
      )
      with ctx:
        c_disp = _disp_fn.lower(x, w, sel, dens, mask).compile()
        x_fwd, xs_fwd, rag = c_disp(x, w, sel, dens, mask)
        c_dbwd = _disp_bwd_fn.lower(x, w, sel, dens, mask, g_x_recv, g_w_recv, g_dens, rag).compile()
        gx_db, (gw_db, gd_db) = c_dbwd(x, w, sel, dens, mask, g_x_recv, g_w_recv, g_dens, rag)
        c_comb = _comb_fn.lower(y_recv, x, rag).compile()
        c_out = c_comb(y_recv, x, rag)
        c_cbwd = _comb_bwd_fn.lower(g_out, x, rag).compile()
        cb_out = c_cbwd(g_out, x, rag)

      hlos = {
          "dispatch": c_disp.as_text(),
          "dispatch_bwd": c_dbwd.as_text(),
          "combine": c_comb.as_text(),
          "combine_bwd": c_cbwd.as_text(),
      }
      vals = (x_fwd, xs_fwd, rag[0], rag[4].all_shards_group_sizes, gx_db, gw_db, gd_db, c_out, cb_out)
      return vals, hlos

    with jax.set_mesh(mesh), nn_partitioning.axis_rules(cfg.logical_axis_rules):
      tpu_vals, tpu_hlos = _compile_and_run(True)
      packed_vals, _ = _compile_and_run(False)

    tag = f"d{emb_dim}_{fwd_m or 'bf16'}_{'overflow' if force_overflow else 'dropless'}"
    min_buf_elems = min(n_slots, specs.buffer_size) * emb_dim
    a2a_re = re.compile(r"(?<!ragged-)all-to-all(?:-start)?\(")
    ra2a_re = re.compile(r"\bragged-all-to-all(?:-start)?\(")
    empty_ops = {
        "dispatch": rbf <= 0.0 or bool(fwd_m),
        "dispatch_bwd": emb_dim % 1024 == 0 and fwd_m != "rowwise",
        "combine": (not fwd_m.startswith("fixed")) and (bool(fwd_m) or emb_dim % 1024 == 0),
        "combine_bwd": bool(bwd_m),
    }
    for op_name, hlo in tpu_hlos.items():
      if empty_ops[op_name]:
        self._assert_no_entry_buffer_broadcast(hlo, min_buf_elems, f"{tag}:{op_name}")
      ra2a_lines = [ln.strip() for ln in hlo.splitlines() if "=" in ln and ra2a_re.search(ln.split("=", 1)[1])]
      self.assertNotEmpty(ra2a_lines, f"{tag}:{op_name}")
      if emb_dim % 1024 == 0:
        expected_lanes = f",{emb_dim // 128},128]"
        if fwd_m == "rowwise" and op_name == "dispatch_bwd":
          self.assertLen(ra2a_lines, 2, f"{tag}:{op_name} expected 2 packed+scale R2As, got {ra2a_lines}")
          self.assertFalse(
              any(expected_lanes in ln for ln in ra2a_lines),
              f"{tag}:{op_name} unexpected rank-3 {expected_lanes} on packed rowwise path: {ra2a_lines}",
          )
          self.assertTrue(
              any(("u8[" in ln or "f8e5m2[" in ln) for ln in ra2a_lines),
              f"{tag}:{op_name} expected packed byte/FP8 ragged-all-to-all in {ra2a_lines}",
          )
        else:
          self.assertTrue(
              any(expected_lanes in ln for ln in ra2a_lines),
              f"{tag}:{op_name} expected rank-3 token ragged-all-to-all in {ra2a_lines}",
          )
          if fwd_m == "rowwise":
            fp8_tok = "f8e5m2[" if op_name == "combine_bwd" else "f8e4m3fn["
            self.assertTrue(
                any(fp8_tok in ln and expected_lanes in ln for ln in ra2a_lines),
                f"{tag}:{op_name} expected rank-3 {fp8_tok} ragged-all-to-all in {ra2a_lines}",
            )
      if op_name in ("dispatch_bwd", "combine_bwd"):
        a2a_lines = [ln.strip() for ln in hlo.splitlines() if "=" in ln and a2a_re.search(ln.split("=", 1)[1])]
        self.assertEmpty(a2a_lines, f"{tag}:{op_name} unexpected all-to-all: {a2a_lines}")

    self.assertIsNone(tpu_vals[1])
    self.assertIsNone(packed_vals[1])
    ash_np = np.asarray(tpu_vals[3])
    ep_by_t = self._ep_by_t(specs, mesh)
    if rbf <= 0.0:
      # Masked tokens leave combine receive prefixes strictly shorter than `n_slots`.
      self.assertTrue(
          any(int(ash_np[t_idx, ep_idx, :].sum()) < n_slots for t_idx, ep_idx in enumerate(ep_by_t)),
          f"{tag}: expected combine prefix strictly shorter than n_slots={n_slots}",
      )

    disp_tail_zero = rbf > 0.0 or bool(fwd_m) or batch_split_ragged._has_expert_quantization(m)  # pylint: disable=protected-access
    x_got = np.asarray(tpu_vals[0], np.float32)
    x_want = np.asarray(packed_vals[0], np.float32)
    if disp_tail_zero:
      self.assertTrue(np.all(np.isfinite(x_got)), f"{tag}:x_fwd")
      np.testing.assert_allclose(x_got, x_want, rtol=0.0, atol=0.0, equal_nan=False, err_msg=f"{tag}:x_fwd")
    else:
      for t_idx, ep_idx in enumerate(ep_by_t):
        kept = min(int(ash_np[t_idx, :, ep_idx].sum()), specs.buffer_size)
        self.assertTrue(np.all(np.isfinite(x_got[t_idx, :kept])), f"{tag}:x_fwd[{t_idx}]")
        np.testing.assert_allclose(
            x_got[t_idx, :kept],
            x_want[t_idx, :kept],
            rtol=0.0,
            atol=0.0,
            equal_nan=False,
            err_msg=f"{tag}:x_fwd[{t_idx}]",
        )

    for name, got, want in zip(
        ("w_fwd", "gx_db", "gw_db", "gd_db", "c_out", "cb_out"),
        (tpu_vals[2], *tpu_vals[4:]),
        (packed_vals[2], *packed_vals[4:]),
        strict=True,
    ):
      got_np = np.asarray(got, np.float32)
      want_np = np.asarray(want, np.float32)
      self.assertTrue(np.all(np.isfinite(got_np)), f"{tag}:{name}")
      np.testing.assert_allclose(got_np, want_np, rtol=0.0, atol=0.0, equal_nan=False, err_msg=f"{tag}:{name}")


if __name__ == "__main__":
  absltest.main()
