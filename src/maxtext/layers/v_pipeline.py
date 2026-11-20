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

"""V-shaped SPMD pipeline schedules (`1f1b_v`, `zb_v`, `dualpipe_v`) for NNX."""

from collections.abc import Mapping
import contextlib
import dataclasses
import functools
import inspect
import math
from typing import Any

from flax import linen as nn
from flax import nnx
import jax
import jax.ad_checkpoint
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
import numpy as np

from maxtext.common.common_types import Config, MODEL_MODE_TRAIN, ShardMode
from maxtext.layers import zbv_ops
from maxtext.layers.nnx_wrappers import is_linen_initializing
from maxtext.layers.pipeline import PipelineBase
from maxtext.utils import pipeline_utils
from maxtext.utils.sharding import (
    create_sharding,
    get_logical_axis_rules,
    logical_to_mesh_axes,
    maybe_shard_with_name,
    mesh_axes_for_dim,
)

try:
  from maxtext.layers.pipeline_tail import PipelineTail, PipelineTailHead
except ImportError:
  PipelineTailHead = None  # type: ignore[assignment,misc]

  @dataclasses.dataclass(frozen=True)
  class PipelineTail:  # type: ignore[no-redef]
    """Per-microbatch token-sharded output head and loss specification."""

    module: nnx.Module
    batch: Mapping[str, jax.Array]
    loss_scale: jax.Array | float = 1.0
    lb_loss_scale: jax.Array | float = 0.0


# ---------------------------------------------------------------------------
# Schedule & VJP residual adapters (`maxtext.utils.v_schedule` / `vjp_residuals`)
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class _LocalTickOp:
  has_f: bool
  b_mode: str  # "none" | "coupled" | "split" | "fused"
  has_w_pop: bool
  has_tail: bool


@dataclasses.dataclass(frozen=True)
class _LocalPhase:
  composition: tuple[_LocalTickOp, _LocalTickOp]
  start_macro: int
  length: int


@dataclasses.dataclass(frozen=True)
class _LocalVSchedule:
  """Normalized trace-time V-schedule tables."""

  num_stages: int
  num_microbatches: int
  schedule: str
  num_ticks: int
  num_macros: int
  ring_slots: int
  fifo_slots: int
  pi_0: tuple[tuple[int, int], ...]
  pi_1: tuple[tuple[int, int], ...]
  phases: tuple[_LocalPhase, ...]
  f_mb: np.ndarray
  f_valid: np.ndarray
  f_ring: np.ndarray
  b_mb: np.ndarray
  b_valid: np.ndarray
  b_ring: np.ndarray
  fifo_w: np.ndarray
  fifo_r: np.ndarray
  w_k: np.ndarray
  w_valid: np.ndarray
  input_mb: np.ndarray
  input_valid: np.ndarray
  dinput_mb: np.ndarray
  dinput_valid: np.ndarray
  tail_mb: np.ndarray
  tail_valid: np.ndarray


def _build_pi(num_stages: int, parity: int) -> tuple[tuple[int, int], ...]:
  pairs = []
  for s in range(num_stages):
    if (parity + s) % 2 == 0:
      dst = s + 1 if s < num_stages - 1 else s
    else:
      dst = s - 1 if s > 0 else s
    pairs.append((s, dst))
  return tuple(pairs)


def _normalize_b_mode(raw_mode: Any) -> str:
  """Normalizes raw backward-mode tokens into `'none'`, `'coupled'`, `'split'`, or `'fused'`."""
  if raw_mode is None or raw_mode is False:
    return "none"
  s = str(getattr(raw_mode, "value", raw_mode)).lower()
  if s in ("none", "off", "false", ""):
    return "none"
  if s in ("coupled", "bw", "1f1b"):
    return "coupled"
  if s in ("split", "b"):
    return "split"
  if s in ("fused", "split+fresh-w", "split_fresh_w", "fresh_w", "fbw_fused", "(bw)"):
    return "fused"
  raise ValueError(f"Unrecognized V-schedule B-mode: {raw_mode!r}")


def _parse_tick_comp(tc: Any) -> _LocalTickOp:
  """Converts a raw sub-tick descriptor into a canonical `_LocalTickOp`."""
  if isinstance(tc, _LocalTickOp):
    return tc
  if hasattr(tc, "b_mode") or hasattr(tc, "has_f") or hasattr(tc, "f"):
    has_f = bool(getattr(tc, "has_f", getattr(tc, "f", getattr(tc, "F", False))))
    b_mode = _normalize_b_mode(getattr(tc, "b_mode", getattr(tc, "B_mode", "none")))
    has_w = bool(getattr(tc, "has_w_pop", getattr(tc, "w_pop", getattr(tc, "Wpop", getattr(tc, "w", False)))))
    has_tail = bool(getattr(tc, "has_tail", getattr(tc, "tail", False)))
    return _LocalTickOp(has_f=has_f, b_mode=b_mode, has_w_pop=has_w, has_tail=has_tail)
  if isinstance(tc, dict):
    has_f = bool(tc.get("has_f", tc.get("f", tc.get("F", False))))
    b_mode = _normalize_b_mode(tc.get("b_mode", tc.get("B_mode", "none")))
    has_w = bool(tc.get("has_w_pop", tc.get("w_pop", tc.get("Wpop", tc.get("w", False)))))
    has_tail = bool(tc.get("has_tail", tc.get("tail", False)))
    return _LocalTickOp(has_f=has_f, b_mode=b_mode, has_w_pop=has_w, has_tail=has_tail)
  if isinstance(tc, tuple) and len(tc) == 4:
    has_f, b_mode, has_w, has_tail = tc
    return _LocalTickOp(
        has_f=bool(has_f),
        b_mode=_normalize_b_mode(b_mode),
        has_w_pop=bool(has_w),
        has_tail=bool(has_tail),
    )
  raise TypeError(f"Unsupported tick composition representation: {tc!r}")


def _normalize_perm(perm: Any, num_stages: int) -> tuple[tuple[int, int], ...]:
  pairs = list(perm)
  if pairs and isinstance(pairs[0], (tuple, list)):
    return tuple((int(a), int(b)) for a, b in pairs)
  return tuple((s, int(pairs[s])) for s in range(num_stages))


def _get_normalized_v_schedule(num_stages: int, num_microbatches: int, schedule: str) -> _LocalVSchedule:
  """Builds via `maxtext.utils.v_schedule.build_v_schedule` and normalizes fields."""
  from maxtext.utils import v_schedule  # pylint: disable=import-outside-toplevel

  sched_str = str(getattr(schedule, "value", schedule))
  raw = v_schedule.build_v_schedule(num_stages, num_microbatches, sched_str)

  S, M = int(num_stages), int(num_microbatches)
  J = M + 2 * S - 1
  T = 2 * M + 4 * S - 2

  norm_phases = []
  for ph in raw.phases:
    if hasattr(ph, "composition") and isinstance(ph.composition, tuple) and len(ph.composition) == 2:
      op_a, op_b = _parse_tick_comp(ph.composition[0]), _parse_tick_comp(ph.composition[1])
    elif hasattr(ph, "tick_a") and hasattr(ph, "tick_b"):
      op_a, op_b = _parse_tick_comp(ph.tick_a), _parse_tick_comp(ph.tick_b)
    else:
      raise TypeError(f"Unsupported Phase structure: {ph!r}")
    start_macro = int(getattr(ph, "start_macro", getattr(ph, "start", 0)))
    length = int(getattr(ph, "length", getattr(ph, "num_macros", 0)))
    norm_phases.append(_LocalPhase((op_a, op_b), start_macro, length))

  macros = np.arange(J, dtype=np.int32)
  default_in_valid = macros < M
  default_in_mb = np.where(default_in_valid, macros, 0).astype(np.int32)
  d_idx = macros - (2 * S - 1)
  default_din_valid = (d_idx >= 0) & (d_idx < M)
  default_din_mb = np.where(default_din_valid, d_idx, 0).astype(np.int32)
  t_idx = macros - (S - 1)
  default_tail_valid = (t_idx >= 0) & (t_idx < M)
  default_tail_mb = np.where(default_tail_valid, t_idx, 0).astype(np.int32)

  return _LocalVSchedule(
      num_stages=S,
      num_microbatches=M,
      schedule=sched_str,
      num_ticks=int(getattr(raw, "num_ticks", getattr(raw, "total_ticks", T))),
      num_macros=int(getattr(raw, "num_macros", J)),
      ring_slots=int(getattr(raw, "ring_slots", 2 * S + 2)),
      fifo_slots=int(getattr(raw, "fifo_slots", math.ceil(S / 2) + 1)),
      pi_0=_normalize_perm(getattr(raw, "pi_0"), S),
      pi_1=_normalize_perm(getattr(raw, "pi_1"), S),
      phases=tuple(norm_phases),
      f_mb=np.asarray(raw.f_mb, dtype=np.int32),
      f_valid=np.asarray(raw.f_valid, dtype=bool),
      f_ring=np.asarray(raw.f_ring, dtype=np.int32),
      b_mb=np.asarray(raw.b_mb, dtype=np.int32),
      b_valid=np.asarray(raw.b_valid, dtype=bool),
      b_ring=np.asarray(raw.b_ring, dtype=np.int32),
      fifo_w=np.asarray(raw.fifo_w, dtype=np.int32),
      fifo_r=np.asarray(raw.fifo_r, dtype=np.int32),
      w_k=np.asarray(raw.w_k, dtype=np.int32),
      w_valid=np.asarray(getattr(raw, "w_valid", np.ones((T, S), dtype=bool)), dtype=bool),
      input_mb=np.asarray(getattr(raw, "input_mb", default_in_mb), dtype=np.int32),
      input_valid=np.asarray(getattr(raw, "input_valid", default_in_valid), dtype=bool),
      dinput_mb=np.asarray(getattr(raw, "dinput_mb", default_din_mb), dtype=np.int32),
      dinput_valid=np.asarray(getattr(raw, "dinput_valid", default_din_valid), dtype=bool),
      tail_mb=np.asarray(getattr(raw, "tail_mb", default_tail_mb), dtype=np.int32),
      tail_valid=np.asarray(getattr(raw, "tail_valid", default_tail_valid), dtype=bool),
  )


def _get_vjp_residual_fns():
  """Resolves VJP residual classification, splitting, and reconstruction helpers."""
  try:
    from maxtext.utils import vjp_residuals  # pylint: disable=import-outside-toplevel

    layout_fn = getattr(vjp_residuals, "vjp_residual_layout", getattr(vjp_residuals, "_vjp_residual_layout"))
    split_fn = getattr(vjp_residuals, "split_residuals", getattr(vjp_residuals, "_split_residuals"))
    rebuild_fn = getattr(vjp_residuals, "rebuild_vjp", getattr(vjp_residuals, "_rebuild_vjp"))
    return layout_fn, split_fn, rebuild_fn
  except ImportError:
    from maxtext.layers import fsdp_prefetch  # pylint: disable=import-outside-toplevel

    return (
        fsdp_prefetch._vjp_residual_layout,  # pylint: disable=protected-access
        fsdp_prefetch._split_residuals,  # pylint: disable=protected-access
        fsdp_prefetch._rebuild_vjp,  # pylint: disable=protected-access
    )


def _phase_scope_name(phase: _LocalPhase, schedule: str) -> str:
  """Returns the XProf `jax.named_scope` label for a 2-tick V-schedule phase."""
  op_a, op_b = phase.composition
  has_f = op_a.has_f or op_b.has_f
  has_b = op_a.b_mode != "none" or op_b.b_mode != "none"
  has_w = op_a.has_w_pop or op_b.has_w_pop or op_a.b_mode in ("coupled", "fused") or op_b.b_mode in ("coupled", "fused")
  if has_f and not has_b:
    return "zbv_f_warmup_tail" if (op_a.has_tail or op_b.has_tail) else "zbv_f_warmup"
  if has_f and has_b and not has_w:
    return "zbv_fb_ramp"
  if has_f and has_b and has_w:
    if schedule == "dualpipe_v" and (op_a.b_mode == "fused" or op_b.b_mode == "fused"):
      return "zbv_fbw_core"
    if schedule == "dualpipe_v":
      return "zbv_fbw_ramp"
    return "zbv_fbw_core"
  return "zbv_b_cooldown"


def _is_trainable_param(path, v) -> bool:
  del path
  return isinstance(v, nnx.Param)


def _extract_moe_lb_sum(sown_state) -> jax.Array:
  """Sums all sown `moe_lb_loss` scalars in `sown_state` (supports both 1-tuple and bare scalar)."""
  terms = []
  for path, var in nnx.to_flat_state(sown_state):
    keys = [str(getattr(p, "key", p)) for p in path]
    if keys and keys[-1] == "moe_lb_loss":
      val = var.value if isinstance(var, nnx.Variable) else var
      if isinstance(val, (tuple, list)):
        for item in val:
          terms.append(jnp.sum(jnp.asarray(item, dtype=jnp.float32)))
      else:
        terms.append(jnp.sum(jnp.asarray(val, dtype=jnp.float32)))
  if not terms:
    return jnp.zeros((), dtype=jnp.float32)
  return functools.reduce(jnp.add, terms)


def _detect_symbolic_zero_outputs(fn, *example_args) -> tuple[bool, ...]:
  """Returns a tuple of booleans marking which flattened output leaves of `fn` are identically zero."""
  closed = jax.make_jaxpr(fn)(*example_args)
  jaxpr = closed.jaxpr
  zero_vars = set()
  for eqn in jaxpr.eqns:
    if eqn.primitive.name == "broadcast_in_dim" and len(eqn.invars) == 1:
      src = eqn.invars[0]
      if hasattr(src, "val") and np.all(np.asarray(src.val) == 0):
        zero_vars.add(eqn.outvars[0])
    elif eqn.primitive.name == "convert_element_type" and len(eqn.invars) == 1:
      src = eqn.invars[0]
      if (hasattr(src, "val") and np.all(np.asarray(src.val) == 0)) or (src in zero_vars):
        zero_vars.add(eqn.outvars[0])
  flags = []
  for v in jaxpr.outvars:
    is_zero = (hasattr(v, "val") and bool(np.all(np.asarray(v.val) == 0))) or (v in zero_vars)
    flags.append(is_zero)
  return tuple(flags)


def _pad_spec(spec: P | None, ndim: int) -> tuple[Any, ...]:
  """Pads or truncates a `PartitionSpec` to `ndim` entries."""
  if spec is None:
    return (None,) * ndim
  parts = tuple(spec)
  if len(parts) < ndim:
    return parts + (None,) * (ndim - len(parts))
  return parts[:ndim]


def _can_finalize_leaf(mesh: Mesh, shape: tuple[int, ...], ag_spec: P | None, pre_spec: P | None) -> bool:
  """Returns True if `ag_spec -> pre_spec` can be reduced via outer-to-inner `psum_scatter` / slice + `psum`."""
  ag_pad = _pad_spec(ag_spec, len(shape))
  pre_pad = _pad_spec(pre_spec, len(shape))
  for dim_sz, ag_d, pre_d in zip(shape, ag_pad, pre_pad):
    ag_ax = [ax for ax in mesh_axes_for_dim(ag_d) if mesh.shape.get(ax, 1) > 1]
    pre_ax = [ax for ax in mesh_axes_for_dim(pre_d) if mesh.shape.get(ax, 1) > 1]
    if pre_ax[: len(ag_ax)] != ag_ax:
      return False
    total_pre = math.prod(int(mesh.shape[ax]) for ax in pre_ax) if pre_ax else 1
    if dim_sz % total_pre != 0:
      return False
  return True


def _reduce_unred_leaf_local(
    mesh: Mesh,
    acc_loc: jax.Array,
    ag_spec: P | None,
    pre_spec: P | None,
    unred_axes: set[str],
) -> jax.Array:
  """Reduces one shard-local unreduced accumulator from `ag_spec` to `pre_spec` inside `shard_map`."""
  rem_unred = {ax for ax in unred_axes if mesh.shape.get(ax, 1) > 1}
  ag_pad = _pad_spec(ag_spec, acc_loc.ndim)
  pre_pad = _pad_spec(pre_spec, acc_loc.ndim)
  out = acc_loc
  for d, (ag_d, pre_d) in enumerate(zip(ag_pad, pre_pad)):
    ag_ax = [ax for ax in mesh_axes_for_dim(ag_d) if mesh.shape.get(ax, 1) > 1]
    pre_ax = [ax for ax in mesh_axes_for_dim(pre_d) if mesh.shape.get(ax, 1) > 1]
    for ax in pre_ax[len(ag_ax) :]:
      if ax in rem_unred:
        out = jax.lax.psum_scatter(out, axis_name=ax, scatter_dimension=d, tiled=True)
        rem_unred.remove(ax)
      else:
        sz = int(mesh.shape[ax])
        chunk = out.shape[d] // sz
        idx = jax.lax.axis_index(ax)
        out = jax.lax.dynamic_slice_in_dim(out, idx * chunk, chunk, axis=d)
  if rem_unred:
    axes_tuple = tuple(sorted(rem_unred))
    out = jax.lax.psum(out, axis_name=axes_tuple if len(axes_tuple) > 1 else axes_tuple[0])
  return out


def _build_rhs_prep_from_jaxpr(closed_jaxpr):
  """Backwards-slices `closed_jaxpr` from `outvars` to `invars`, stripping sharding constraints.

  Returns `(active_invar_indices, eval_fn, outvar_param_deps)` or `None` if an unsupported
  primitive or non-parameter dependency is encountered.
  """
  jaxpr = closed_jaxpr.jaxpr
  const_map = dict(zip(jaxpr.constvars, closed_jaxpr.consts))

  # Reject any collective or control-flow primitive inside parameter preparation.
  _disallowed = frozenset(
      {
          "all_gather",
          "all_reduce",
          "psum",
          "psum_scatter",
          "reduce_scatter",
          "ppermute",
          "all_to_all",
          "ragged_all_to_all",
          "shard_map",
          "scan",
          "while",
          "cond",
      }
  )

  def _flatten_eqns(eqns, env_alias, const_lookup):
    flat = []
    for eqn in eqns:
      pname = eqn.primitive.name
      mapped_in = [env_alias.get(v, v) if not hasattr(v, "val") else v for v in eqn.invars]
      if pname in ("sharding_constraint", "reshard", "optimization_barrier", "copy"):
        for ov, iv in zip(eqn.outvars, mapped_in):
          env_alias[ov] = iv
      elif pname in ("pjit", "jit") and "jaxpr" in eqn.params:
        sub = eqn.params["jaxpr"]
        sub_alias: dict[Any, Any] = dict(zip(sub.jaxpr.invars, mapped_in))
        for cv, cval in zip(sub.jaxpr.constvars, sub.consts):
          fresh_cv = object()
          sub_alias[cv] = fresh_cv
          const_lookup[fresh_cv] = cval
        # Freshen internal sub-jaxpr vars so multiple calls to the same pjit never collide.
        sub_flat = _flatten_eqns(sub.jaxpr.eqns, sub_alias, const_lookup)
        fresh_var_map: dict[Any, Any] = {}
        for s_eqn, s_in, s_out in sub_flat:
          f_in = [fresh_var_map.get(v, v) if not hasattr(v, "val") else v for v in s_in]
          f_out = []
          for sov in s_out:
            tok = object()
            fresh_var_map[sov] = tok
            f_out.append(tok)
          flat.append((s_eqn, f_in, f_out))
        for ov, sub_ov in zip(eqn.outvars, sub.jaxpr.outvars):
          if hasattr(sub_ov, "val"):
            env_alias[ov] = sub_ov
          else:
            resolved = sub_alias.get(sub_ov, sub_ov)
            env_alias[ov] = fresh_var_map.get(resolved, resolved)
      else:
        flat.append((eqn, mapped_in, list(eqn.outvars)))
    return flat

  alias: dict[Any, Any] = {}
  flat_eqns = _flatten_eqns(jaxpr.eqns, alias, const_map)
  mapped_outvars = [alias.get(v, v) if not hasattr(v, "val") else v for v in jaxpr.outvars]

  needed = {v for v in mapped_outvars if not hasattr(v, "val")}
  kept_rev = []
  for eqn, mapped_in, out_tokens in reversed(flat_eqns):
    if any(ov in needed for ov in out_tokens):
      if eqn.primitive.name in _disallowed:
        return None
      kept_rev.append((eqn, mapped_in, out_tokens))
      for iv in mapped_in:
        if not hasattr(iv, "val"):
          needed.add(iv)
  kept = list(reversed(kept_rev))

  active_indices = tuple(i for i, v in enumerate(jaxpr.invars) if v in needed)
  var_deps: dict[Any, set[int]] = {jaxpr.invars[i]: {i} for i in active_indices}
  for eqn, mapped_in, out_tokens in kept:
    deps: set[int] = set()
    for iv in mapped_in:
      if hasattr(iv, "val") or iv in const_map:
        continue
      if iv not in var_deps:
        return None
      deps |= var_deps[iv]
    for ov in out_tokens:
      var_deps[ov] = set(deps)

  _pure_view_prims = frozenset({"convert_element_type", "reshape", "squeeze"})
  direct_param: dict[Any, int | None] = {jaxpr.invars[i]: i for i in active_indices}
  for eqn, mapped_in, out_tokens in kept:
    pname = eqn.primitive.name
    if (
        pname in _pure_view_prims
        and len(mapped_in) == 1
        and len(out_tokens) == 1
        and not hasattr(mapped_in[0], "val")
        and direct_param.get(mapped_in[0]) is not None
    ):
      src_p = direct_param[mapped_in[0]]
      if pname == "reshape" and eqn.params.get("dimensions") is not None:
        dims = tuple(eqn.params["dimensions"])
        if dims != tuple(range(len(dims))):
          src_p = None
      direct_param[out_tokens[0]] = src_p
    else:
      for ov in out_tokens:
        direct_param[ov] = None

  out_param_deps = []
  out_direct_param = []
  for ov in mapped_outvars:
    if hasattr(ov, "val") or ov in const_map:
      out_param_deps.append(set())
      out_direct_param.append(None)
    elif ov in var_deps:
      out_param_deps.append(set(var_deps[ov]))
      out_direct_param.append(direct_param.get(ov))
    else:
      return None

  cleaned_eqns = []
  for eqn, mapped_in, out_tokens in kept:
    params = dict(eqn.params)
    if "out_sharding" in params:
      params["out_sharding"] = None
    cleaned_eqns.append((eqn.primitive, params, mapped_in, out_tokens))

  def _eval_rhs_prep(p_active_vals, *, preserve_f32: bool = False):
    env: dict[Any, Any] = dict(const_map)
    for idx, val in zip(active_indices, p_active_vals):
      env[jaxpr.invars[idx]] = val
    for prim, params, mapped_in, out_tokens in cleaned_eqns:
      in_vals = [iv.val if hasattr(iv, "val") else env[iv] for iv in mapped_in]
      if (
          preserve_f32
          and prim.name == "convert_element_type"
          and jnp.issubdtype(jnp.dtype(params["new_dtype"]), jnp.floating)
          and len(in_vals) == 1
          and jnp.issubdtype(jnp.dtype(in_vals[0].dtype), jnp.floating)
      ):
        env[out_tokens[0]] = in_vals[0]
        continue
      out = prim.bind(*in_vals, **params)
      if prim.multiple_results:
        for ov, ov_val in zip(out_tokens, out):
          env[ov] = ov_val
      else:
        env[out_tokens[0]] = out
    return tuple(ov.val if hasattr(ov, "val") else env[ov] for ov in mapped_outvars)

  return active_indices, _eval_rhs_prep, tuple(out_param_deps), tuple(out_direct_param)


# ---------------------------------------------------------------------------
# Static context bundle for `v_pipeline_loss` (non-pytree, hashable)
# ---------------------------------------------------------------------------


class _VPipelineStaticContext:
  """Non-pytree static metadata passed as `nondiff_argnums=(0,)` to `v_pipeline_loss`."""

  def __init__(self, **kwargs):
    self.__dict__.update(kwargs)


@functools.partial(jax.custom_vjp, nondiff_argnums=(0,))
def v_pipeline_loss(static_ctx: _VPipelineStaticContext, stage_params, tail_params, inputs, aux_in):
  """Primal evaluation (no backward/tapes): forward-only V schedule + token-sharded tail per microbatch."""
  return static_ctx.run_primal(static_ctx, stage_params, tail_params, inputs, aux_in)


def _v_pipeline_loss_fwd(static_ctx: _VPipelineStaticContext, stage_params, tail_params, inputs, aux_in):
  return static_ctx.run_fwd(static_ctx, stage_params, tail_params, inputs, aux_in)


def _v_pipeline_loss_bwd(static_ctx: _VPipelineStaticContext, residuals, g_out):
  return static_ctx.run_bwd(static_ctx, residuals, g_out)


v_pipeline_loss.defvjp(_v_pipeline_loss_fwd, _v_pipeline_loss_bwd)


def resolve_zbv_shard_local_w(config: Any, *, has_moe_records: bool) -> bool:
  """Resolves `pipeline_zbv_shard_local_w` ('auto' | 'true' | 'false') for a pipeline stage."""
  mode = str(getattr(config, "pipeline_zbv_shard_local_w", "auto")).strip().lower()
  if mode == "true":
    return True
  if mode == "false":
    return False
  max_auto_layers = 4 if has_moe_records else 10
  return int(getattr(config, "num_layers_per_pipeline_stage", 1)) < max_auto_layers


# ---------------------------------------------------------------------------
# Main `NNXVPipeline` Module
# ---------------------------------------------------------------------------


class NNXVPipeline(PipelineBase):
  """V-shaped SPMD pipeline engine supporting `1f1b_v`, `zb_v`, and `dualpipe_v`."""

  def __init__(
      self,
      config: Config,
      stage_factory: Any,
      mesh: Mesh,
      remat_policy: Any = None,
      *,
      rngs: nnx.Rngs,
  ):
    num_repeats = config.num_pipeline_repeats
    if num_repeats != 2:
      raise ValueError(f"NNXVPipeline requires num_pipeline_repeats == 2; got {num_repeats}.")

    super().__init__(
        config=config,
        stage_factory=stage_factory,
        mesh=mesh,
        remat_policy=remat_policy,
        rngs=rngs,
    )

    # Permute initialized `(2, S, ...)` layers from Circular `R=2` storage `(r, s)` into V storage `(k, s)`
    # (`l(k, s) = s` when `(k + s)` is even, else `2 * S - 1 - s`). Permuting the generated tensors after
    # `super().__init__` guarantees bit-identical layer `0 .. 2S - 1` initial weights across Non-PP, GPipe,
    # Circular `R=2`, and V-schedules under BOTH `threefry2x32` and SPMD `unsafe_rbg`.
    num_stages = self.num_stages
    rev_perm = [(src, num_stages - 1 - src) for src in range(num_stages)]

    def _swizzle_var(var):
      if not isinstance(var, nnx.Variable):
        return var
      arr = var.get_value()
      if not hasattr(arr, "shape") or arr.ndim < 2 or arr.shape[:2] != (2, num_stages):
        return var
      if jax.dtypes.issubdtype(arr.dtype, jax.dtypes.prng_key):
        kd = jax.random.key_data(arr)
        kd_swiz = pipeline_utils.circular_to_v_storage(kd, num_stages)
        return var.replace(value=jax.random.wrap_key_data(kd_swiz, impl=jax.random.key_impl(arr)))

      phys_spec = None
      out_shd = getattr(var, "out_sharding", None)
      if isinstance(out_shd, (tuple, list, P)) and len(out_shd) == arr.ndim:
        phys_spec = logical_to_mesh_axes(out_shd, self.mesh, rules=self.config.logical_axis_rules)
      else:
        aval_shd = getattr(jax.typeof(arr), "sharding", None)
        cand_spec = getattr(aval_shd, "spec", None)
        if cand_spec is not None and len(cand_spec) == arr.ndim:
          phys_spec = cand_spec

      can_shard_swizzle = (
          phys_spec is not None and len(phys_spec) == arr.ndim and phys_spec[0] is None and phys_spec[1] == "stage"
      )
      if can_shard_swizzle:
        for dim_sz, dim_axes in zip(arr.shape, phys_spec):
          prod_sz = 1
          for ax in mesh_axes_for_dim(dim_axes):
            prod_sz *= int(self.mesh.shape.get(ax, 1))
          if dim_sz % prod_sz != 0:
            can_shard_swizzle = False
            break

      if can_shard_swizzle:

        @jax.shard_map(mesh=self.mesh, in_specs=phys_spec, out_specs=phys_spec, check_vma=False)
        def _swizzle_local(x_loc):
          is_bool = x_loc.dtype == jnp.bool_
          work = x_loc.astype(jnp.int32) if is_bool else x_loc
          s_idx = jax.lax.axis_index("stage")
          row_lo = work[0]
          row_hi = jax.lax.ppermute(work[1], axis_name="stage", perm=rev_perm)
          is_even = (s_idx % 2) == 0
          v0 = jnp.where(is_even, row_lo, row_hi)
          v1 = jnp.where(is_even, row_hi, row_lo)
          out = jnp.stack([v0, v1], axis=0)
          return out.astype(jnp.bool_) if is_bool else out

        return var.replace(value=_swizzle_local(arr))

      return var.replace(value=pipeline_utils.circular_to_v_storage(arr, num_stages))

    _, layers_state = nnx.split(self.layers)
    swizzled_state = jax.tree.map(
        _swizzle_var,
        layers_state,
        is_leaf=lambda x: isinstance(x, nnx.Variable),
    )
    nnx.update(self.layers, swizzled_state)

  # ---- Shape-generic activation logical specs & stream/ppermute primitives ----

  def _activation_logical_axes(self, feat_ndim: int, with_slot_dim: bool = False) -> tuple[str | None, ...]:
    """Logical axis tuple for `[S, (slots,) mb, L, *extra, D]` (supports 3D and 4D+ activations)."""
    mid_nones = (None,) * max(feat_ndim - 2, 0)
    prefix = ("activation_stage", None) if with_slot_dim else ("activation_stage",)
    return prefix + (self.batch_axis_name, self.seq_len_axis_name) + mid_nones + ("activation_embed",)

  def _make_ppermute_fn(self, stages_spec: P):
    """Returns a stage `ppermute` helper that skips identity permutations (`S=2` odd ticks)."""

    def _ppermute(arr: jax.Array, perm: tuple[tuple[int, int], ...]) -> jax.Array:
      if all(src == dst for src, dst in perm):
        return arr

      @jax.shard_map(mesh=self.mesh, in_specs=stages_spec, out_specs=stages_spec, check_vma=False)
      def _op(x):
        return jax.lax.ppermute(x, axis_name="stage", perm=perm)

      return _op(arr)

    return _ppermute

  def _make_ppermute_pair_fn(self, stages_spec: P):
    """Fuses two same-permutation stage `ppermute`s (`[y, dx]`) into one collective."""

    def _ppermute_pair(
        arr_a: jax.Array, arr_b: jax.Array, perm: tuple[tuple[int, int], ...]
    ) -> tuple[jax.Array, jax.Array]:
      if all(src == dst for src, dst in perm):
        return arr_a, arr_b

      @jax.shard_map(
          mesh=self.mesh,
          in_specs=(stages_spec, stages_spec),
          out_specs=(stages_spec, stages_spec),
          check_vma=False,
      )
      def _op(x, y):
        if x.dtype == y.dtype and x.shape == y.shape:
          paired = jnp.concatenate([x, y], axis=0)
          out = jax.lax.ppermute(paired, axis_name="stage", perm=perm)
          return out[0:1], out[1:2]
        return (
            jax.lax.ppermute(x, axis_name="stage", perm=perm),
            jax.lax.ppermute(y, axis_name="stage", perm=perm),
        )

      return _op(arr_a, arr_b)

    return _ppermute_pair

  def _make_stream_ops(self, stream_spec: P, stages_spec: P, num_stages: int):
    """Nearest-neighbor-only stream shift/reverse ops (zero wrap-around `(0, S-1)` or `(S-1, 0)` pairs)."""
    left_perm = tuple((s, s - 1) for s in range(1, num_stages))
    right_perm = tuple((s, s + 1) for s in range(num_stages - 1))
    pi_0 = _build_pi(num_stages, 0)
    pi_1 = _build_pi(num_stages, 1)

    @jax.shard_map(
        mesh=self.mesh,
        in_specs=(stream_spec, P()),
        out_specs=(stages_spec, stream_spec),
        check_vma=False,
    )
    def pop_input_stream(stream, buf_idx):
      slice_b = jax.lax.dynamic_index_in_dim(stream, buf_idx, axis=1, keepdims=False)
      shifted = jax.lax.ppermute(slice_b, axis_name="stage", perm=left_perm) if left_perm else jnp.zeros_like(slice_b)
      new_stream = jax.lax.dynamic_update_index_in_dim(stream, shifted, buf_idx, axis=1)
      return slice_b, new_stream

    @jax.shard_map(
        mesh=self.mesh,
        in_specs=(stream_spec, stages_spec, P(), P()),
        out_specs=stream_spec,
        check_vma=False,
    )
    def push_stage0_stream(stream, stage0_val, buf_idx, valid):
      stage_idx = jax.lax.axis_index("stage")
      slice_b = jax.lax.dynamic_index_in_dim(stream, buf_idx, axis=1, keepdims=False)
      shifted = jax.lax.ppermute(slice_b, axis_name="stage", perm=right_perm) if right_perm else jnp.zeros_like(slice_b)
      inserted = jnp.where(stage_idx == 0, stage0_val, shifted)
      updated_slice = jnp.where(valid, inserted, slice_b)
      return jax.lax.dynamic_update_index_in_dim(stream, updated_slice, buf_idx, axis=1)

    @jax.shard_map(mesh=self.mesh, in_specs=stream_spec, out_specs=stream_spec, check_vma=False)
    def reverse_stream_nearest_neighbor(stream):
      # Coxeter longest-element reversal on `A_{S-1}`: `S` alternating applications of
      # `pi_0` and `pi_1` reverse `[x_{S-1}, ..., x_0] -> [x_0, ..., x_{S-1}]` for any `S >= 2`
      # using strictly nearest-neighbor `(s, s+-1)` and self `(0,0)/(S-1,S-1)` pairs.
      cur = stream
      for step in range(num_stages):
        perm = pi_0 if (step % 2 == 0) else pi_1
        if not all(a == b for a, b in perm):
          cur = jax.lax.ppermute(cur, axis_name="stage", perm=perm)
      return cur

    return pop_input_stream, push_stage0_stream, reverse_stream_nearest_neighbor

  def _make_tail_redistribution_ops(self, stages_spec: P, feat_ndim: int):
    """Builds `custom_vjp` token-row scatter (`psum_scatter`) & gather (`all_gather`) across `'stage'`."""
    rules = get_logical_axis_rules()
    mid_nones = (None,) * max(feat_ndim - 2, 0)
    rows_logical = ("activation_embed_and_logits_batch", self.seq_len_axis_name) + mid_nones + ("activation_embed",)
    rows_spec = logical_to_mesh_axes(rows_logical, self.mesh, rules=rules)
    num_stages = self.num_stages

    @jax.custom_vjp
    def scatter_stage0_to_rows(y_stages: jax.Array) -> jax.Array:
      @jax.shard_map(mesh=self.mesh, in_specs=stages_spec, out_specs=rows_spec, check_vma=False)
      def _fwd_map(y_local):
        stage_idx = jax.lax.axis_index("stage")
        # `y_local` has shape `[1, mb_local, L_local, *feat_local]`.
        y_sq = jnp.squeeze(y_local, axis=0)
        mb_loc, l_loc = y_sq.shape[0], y_sq.shape[1]
        if l_loc % num_stages != 0:
          raise ValueError(
              f"Token-sharded PipelineTail requires sequence length per shard ({l_loc}) "
              f"to be divisible by num_stages ({num_stages})."
          )
        # Split sequence dim into `[S, mb_local, L_local // S, *feat_local]`.
        y_chunks = jnp.swapaxes(
            jnp.reshape(y_sq, (mb_loc, num_stages, l_loc // num_stages) + y_sq.shape[2:]),
            0,
            1,
        )
        masked = jnp.where(stage_idx == 0, y_chunks, jnp.zeros_like(y_chunks))
        return jax.lax.psum_scatter(masked, axis_name="stage", scatter_dimension=0, tiled=False)

      return _fwd_map(y_stages)

    def _scatter_fwd(y_stages: jax.Array):
      return scatter_stage0_to_rows(y_stages), ()

    def gather_rows_to_stage0(dy_rows: jax.Array) -> jax.Array:
      @jax.shard_map(mesh=self.mesh, in_specs=rows_spec, out_specs=stages_spec, check_vma=False)
      def _bwd_map(dy_row_local):
        stage_idx = jax.lax.axis_index("stage")
        # `dy_row_local` has shape `[mb_local, L_local // S, *feat_local]`.
        gathered = jax.lax.all_gather(
            dy_row_local,
            axis_name="stage",
            axis=0,
            tiled=False,
        )
        # `gathered`: `[S, mb_local, L_local // S, *feat_local]` -> `[1, mb_local, L_local, *feat_local]`.
        swapped = jnp.swapaxes(gathered, 0, 1)
        merged = jnp.reshape(
            swapped,
            (1, dy_row_local.shape[0], dy_row_local.shape[1] * num_stages) + dy_row_local.shape[2:],
        )
        return jnp.where(stage_idx == 0, merged, jnp.zeros_like(merged))

      return _bwd_map(dy_rows)

    def _scatter_bwd(_, dy_rows: jax.Array):
      return (gather_rows_to_stage0(dy_rows),)

    scatter_stage0_to_rows.defvjp(_scatter_fwd, _scatter_bwd)

    def batch_rows_specs(batch_mb):
      """Returns the `PartitionSpec` PyTree matching `permute_batch_to_rows(batch_mb)`."""

      def _spec_leaf(arr):
        if arr is None or arr.ndim < 2:
          return P()
        extra_nones = (None,) * (arr.ndim - 2)
        return P(rows_spec[0], stages_spec[2], *extra_nones)

      return jax.tree.map(_spec_leaf, batch_mb)

    def permute_batch_to_rows(batch_mb):
      """Slices a `[mb, L, ...]` microbatch target/mask tree per device to match `scatter_stage0_to_rows`."""

      def _perm_leaf(arr):
        if arr is None or arr.ndim < 2:
          return arr
        extra_nones = (None,) * (arr.ndim - 2)
        in_b_spec = P(stages_spec[1], stages_spec[2], *extra_nones)
        out_b_spec = P(rows_spec[0], stages_spec[2], *extra_nones)

        @jax.shard_map(mesh=self.mesh, in_specs=in_b_spec, out_specs=out_b_spec, check_vma=False)
        def _slice_map(b_local):
          stage_idx = jax.lax.axis_index("stage")
          mb_loc, l_loc = b_local.shape[0], b_local.shape[1]
          b_chunks = jnp.swapaxes(
              jnp.reshape(b_local, (mb_loc, num_stages, l_loc // num_stages) + b_local.shape[2:]),
              0,
              1,
          )
          return jax.lax.dynamic_index_in_dim(b_chunks, stage_idx, axis=0, keepdims=False)

        out = _slice_map(arr)
        return maybe_shard_with_name(out, NamedSharding(self.mesh, out_b_spec), shard_mode=self.config.shard_mode)

      return jax.tree.map(_perm_leaf, batch_mb)

    return scatter_stage0_to_rows, gather_rows_to_stage0, permute_batch_to_rows, rows_spec, batch_rows_specs

  # ---- Forward-only V schedule (`tail is None` or eval/inference) ----

  def _run_forward_only(
      self,
      inputs: jax.Array,
      positions: jax.Array | None,
      segment_ids: jax.Array | None,
      deterministic: bool,
      model_mode: str,
      layers_graph,
      p0_arrays,
      p1_arrays,
      param_treedef,
      param_is_var,
      param_var_types,
      param_meta,
      st0_state,
      st1_state,
      k0_state,
      k1_state,
      vsched: _LocalVSchedule,
  ):
    """Runs the autodiff-able forward-only V schedule (`M + S - 1` macro-steps)."""
    S = self.num_stages
    M = self.config.num_pipeline_microbatches
    K_mb = self.microbatches_per_stage
    J_fwd = M + S - 1
    feat_shape = inputs.shape[2:]
    feat_ndim = len(feat_shape)

    rules = get_logical_axis_rules()
    stages_logical = self._activation_logical_axes(feat_ndim, with_slot_dim=False)
    stream_logical = self._activation_logical_axes(feat_ndim, with_slot_dim=True)
    stages_spec = logical_to_mesh_axes(stages_logical, self.mesh, rules=rules)
    stream_spec = logical_to_mesh_axes(stream_logical, self.mesh, rules=rules)
    stage_idx_sharding = NamedSharding(self.mesh, P("stage"))

    ppermute_stage = self._make_ppermute_fn(stages_spec)
    pop_in_stream, push_out_stream, reverse_stream = self._make_stream_ops(stream_spec, stages_spec, S)

    in_stream = jnp.reshape(
        inputs,
        (S, K_mb) + inputs.shape[1:],
        out_sharding=NamedSharding(self.mesh, stream_spec) if self.config.shard_mode == ShardMode.EXPLICIT else None,
    )
    in_stream = self._maybe_shard_with_logical(in_stream, stream_logical)
    out_stream = jnp.zeros_like(in_stream)
    out_stream = self._maybe_shard_with_logical(out_stream, stream_logical)
    recv_f_init = self._maybe_shard_with_logical(jax.lax.stop_gradient(in_stream[:, 0]), stages_logical)

    st0_arrs, st_treedef, st_is_var, st_var_types, st_meta = pipeline_utils.flatten_nnx_state(st0_state)
    st1_arrs, _, _, _, _ = pipeline_utils.flatten_nnx_state(st1_state)
    k0_arrs, k_treedef, k_is_var, k_var_types, k_meta = pipeline_utils.flatten_nnx_state(k0_state)
    k1_arrs, _, _, _, _ = pipeline_utils.flatten_nnx_state(k1_state)

    sown_box: dict[str, Any] = {}
    remat_policy = self.get_pipeline_remat_policy()

    def _stage_fwd_single(p_arrs, st_arrs, k_arrs, mb_id, x_s, seg_s, pos_s):
      def _body(x_in, p_in):
        s_st = pipeline_utils.unflatten_nnx_state(st_arrs, st_treedef, st_is_var, st_var_types, st_meta)
        k_st = pipeline_utils.unflatten_nnx_state(k_arrs, k_treedef, k_is_var, k_var_types, k_meta)
        k_folded = pipeline_utils.advance_rng_state(k_st, mb_id)
        p_state = pipeline_utils.unflatten_nnx_state(p_in, param_treedef, param_is_var, param_var_types, param_meta)
        mod = nnx.merge(layers_graph, nnx.State.merge(p_state, s_st, k_folded))
        out = mod(x_in, seg_s, pos_s, deterministic, model_mode)
        if isinstance(out, tuple):
          out = out[0]
        _, _, raw_sown, _ = nnx.split(mod, pipeline_utils.is_static_param, nnx.Intermediate, ...)
        filtered_sown = pipeline_utils.filter_v_sown_state(raw_sown)
        s_arrs, s_td, s_iv, s_vt, s_m = pipeline_utils.flatten_nnx_state(filtered_sown)
        sown_box.update(treedef=s_td, is_var=s_iv, var_types=s_vt, meta=s_m)
        return out, s_arrs

      fn = (
          jax.checkpoint(_body, policy=remat_policy, prevent_cse=not self.config.scan_pipeline_iterations)
          if self.config.set_remat_policy_on_pipeline_iterations
          else _body
      )
      return fn(x_s, p_arrs)

    def _vmap_fwd(p_arrs, st_arrs, k_arrs, mb_ids, x_stages, seg_stages, pos_stages):
      in_axes = (
          0,
          0,
          0,
          0,
          0,
          0 if seg_stages is not None else None,
          0 if pos_stages is not None else None,
      )
      vmapped = jax.vmap(_stage_fwd_single, in_axes=in_axes, out_axes=(0, 0), spmd_axis_name="stage")
      args = (p_arrs, st_arrs, k_arrs, mb_ids, x_stages, seg_stages, pos_stages)
      if self.config.shard_mode == ShardMode.EXPLICIT:
        return pipeline_utils.call_with_stage_axis_auto(vmapped, self.stage_mesh, *args)
      return vmapped(*args)

    dummy_mb = self._maybe_shard_with_name(jnp.zeros((S,), dtype=jnp.int32), stage_idx_sharding)
    dummy_seg = self.vmap_gather(segment_ids, dummy_mb, 0) if segment_ids is not None else None
    dummy_pos = self.vmap_gather(positions, dummy_mb, 0) if positions is not None else None
    _, sample_sown_avals = jax.eval_shape(
        _vmap_fwd, p0_arrays, st0_arrs, k0_arrs, dummy_mb, recv_f_init, dummy_seg, dummy_pos
    )
    sample_sown_zeros = jax.tree.map(lambda a: jnp.zeros(a.shape, dtype=a.dtype), sample_sown_avals)
    sown_td = sown_box["treedef"]
    acc_m0, acc_m1 = (
        pipeline_utils.init_v_sown_accumulators(sample_sown_zeros, sown_td) if sample_sown_zeros else ([], [])
    )

    f_mb_even = self._maybe_shard_with_name(
        jnp.asarray(vsched.f_mb[0 : 2 * J_fwd : 2]), NamedSharding(self.mesh, P(None, "stage"))
    )
    f_mb_odd = self._maybe_shard_with_name(
        jnp.asarray(vsched.f_mb[1 : 2 * J_fwd : 2]), NamedSharding(self.mesh, P(None, "stage"))
    )
    f_val_even = self._maybe_shard_with_name(
        jnp.asarray(vsched.f_valid[0 : 2 * J_fwd : 2]), NamedSharding(self.mesh, P(None, "stage"))
    )
    f_val_odd = self._maybe_shard_with_name(
        jnp.asarray(vsched.f_valid[1 : 2 * J_fwd : 2]), NamedSharding(self.mesh, P(None, "stage"))
    )
    macro_ids = jnp.arange(J_fwd, dtype=jnp.int32)
    stage_iota = jax.lax.broadcasted_iota("int32", recv_f_init.shape, 0)

    def _fwd_macro_body(carry, xs):
      in_str, out_str, recv_f, m0, m1 = carry
      j_idx, f_mb_0, f_val_0, f_mb_1, f_val_1 = xs

      in_slice, in_str = pop_in_stream(in_str, j_idx % K_mb)
      x_0 = jnp.where((stage_iota == 0) & (j_idx < M), in_slice, recv_f)
      x_0 = self._maybe_shard_with_logical(x_0, stages_logical)
      seg_0 = self.vmap_gather(segment_ids, f_mb_0, 0) if segment_ids is not None else None
      pos_0 = self.vmap_gather(positions, f_mb_0, 0) if positions is not None else None
      y_0, sown_0 = _vmap_fwd(p0_arrays, st0_arrs, k0_arrs, f_mb_0, x_0, seg_0, pos_0)
      if m0:
        m0 = pipeline_utils.update_v_sown_accumulator(m0, sown_0, sown_td, f_val_0)
      recv_f_1 = ppermute_stage(y_0, vsched.pi_0)

      x_1 = self._maybe_shard_with_logical(recv_f_1, stages_logical)
      seg_1 = self.vmap_gather(segment_ids, f_mb_1, 0) if segment_ids is not None else None
      pos_1 = self.vmap_gather(positions, f_mb_1, 0) if positions is not None else None
      y_1, sown_1 = _vmap_fwd(p1_arrays, st1_arrs, k1_arrs, f_mb_1, x_1, seg_1, pos_1)
      if m1:
        m1 = pipeline_utils.update_v_sown_accumulator(m1, sown_1, sown_td, f_val_1)

      out_valid = j_idx >= (S - 1)
      m_out = jnp.maximum(j_idx - (S - 1), 0)
      out_str = push_out_stream(out_str, y_1, m_out % K_mb, out_valid)
      recv_f_next = ppermute_stage(y_1, vsched.pi_1)
      return (in_str, out_str, recv_f_next, m0, m1), None

    xs_all = (macro_ids, f_mb_even, f_val_even, f_mb_odd, f_val_odd)
    init_carry = (in_stream, out_stream, recv_f_init, acc_m0, acc_m1)
    if self.config.scan_pipeline_iterations:
      final_carry, _ = jax.lax.scan(_fwd_macro_body, init_carry, xs_all, length=J_fwd)
    else:
      final_carry = init_carry
      for j in range(J_fwd):
        step_xs = jax.tree.map(lambda a, idx=j: a[idx], xs_all)
        final_carry, _ = _fwd_macro_body(final_carry, step_xs)

    _, final_out_stream, _, final_m0, final_m1 = final_carry
    aligned_out = reverse_stream(final_out_stream)
    final_output = jnp.reshape(
        aligned_out,
        (self.config.micro_batch_size_to_train_on,) + feat_shape,
        out_sharding=self.output_sharding,
    )

    if sample_sown_zeros:
      per_layer_sown = pipeline_utils.finalize_v_sown_accumulators(
          final_m0, final_m1, sample_sown_zeros, sown_td, M, stop_grad=False
      )
      sown_state = pipeline_utils.unflatten_nnx_state(
          per_layer_sown, sown_td, sown_box["is_var"], sown_box["var_types"], sown_box["meta"]
      )
    else:
      sown_state = nnx.State({})

    return final_output, sown_state

  # ---- Main `__call__` Entry Point ----

  def __call__(  # pylint: disable=arguments-differ
      self,
      inputs: jnp.ndarray,
      segment_ids: jnp.ndarray | None,
      positions: jnp.ndarray | None,
      deterministic: bool,
      model_mode=MODEL_MODE_TRAIN,
      logical_partition_spec=None,
      tail: PipelineTail | None = None,
  ):
    """Runs the V-shaped pipeline (`forward-only` when `tail is None`, else `1F1B-V` / `ZB-V` / `DualPipeV`)."""
    S = self.num_stages
    M = self.config.num_pipeline_microbatches
    mb = self.pipeline_microbatch_size
    feat_shape = inputs.shape[1:]
    feat_ndim = len(feat_shape)

    if is_linen_initializing():
      placeholder = jnp.zeros((self.config.micro_batch_size_to_train_on,) + feat_shape, dtype=inputs.dtype)
      return (jnp.zeros((), dtype=jnp.float32), {}) if tail is not None else placeholder

    rules = get_logical_axis_rules()
    in_mb_logical = (
        ("activation_stage", self.batch_axis_name, self.seq_len_axis_name)
        + (None,) * max(feat_ndim - 2, 0)
        + ("activation_embed",)
    )
    in_mb_sharding = (
        create_sharding(self.mesh, in_mb_logical, rules=rules) if self.config.shard_mode == ShardMode.EXPLICIT else None
    )
    inputs_mb = jnp.reshape(inputs, (M, mb) + feat_shape, out_sharding=in_mb_sharding)

    ag_sharding = NamedSharding(self.mesh, P(None, None))
    if positions is not None:
      positions = self._maybe_shard_with_name(positions, ag_sharding).reshape((M, mb, feat_shape[0]))
    if segment_ids is not None:
      segment_ids = self._maybe_shard_with_name(segment_ids, ag_sharding).reshape((M, mb, feat_shape[0]))

    sched_raw = getattr(self.config, "pipeline_schedule", "1f1b_v")
    sched_name = str(getattr(sched_raw, "value", sched_raw))
    if sched_name not in ("1f1b_v", "zb_v", "dualpipe_v"):
      sched_name = "1f1b_v"
    vsched = _get_normalized_v_schedule(S, M, sched_name)

    layers_graph, layers_state = nnx.split(self.layers)

    def _is_lp(x):
      return isinstance(x, nn.spmd.LogicallyPartitioned)

    layers_state = jax.tree.map(lambda x: x.value if _is_lp(x) else x, layers_state, is_leaf=_is_lp)
    _, static_all, _, layers_mutables = nnx.split(layers_state, pipeline_utils.is_static_param, nnx.Intermediate, ...)

    assert all(
        isinstance(v, nnx.RngState)
        for v in jax.tree.leaves(layers_mutables, is_leaf=lambda x: isinstance(x, nnx.Variable))
        if isinstance(v, nnx.Variable)
    ), (
        "Non-RngState variable found in layers_mutables catch-all partition. "
        "Only RngState variables (RngKey/RngCount) should be present."
    )

    ungathered_static_all = static_all

    def _slice_slot(state_tree, k: int):
      return jax.tree.map(
          lambda v: v.replace(value=v.value[k]) if isinstance(v, nnx.Variable) else v[k],
          state_tree,
          is_leaf=lambda x: isinstance(x, nnx.Variable),
      )

    input_mutables = layers_mutables
    sharded_mutables = self.shard_mutables_by_stage(layers_mutables)
    k0_state, k1_state = _slice_slot(sharded_mutables, 0), _slice_slot(sharded_mutables, 1)

    if tail is None or model_mode != MODEL_MODE_TRAIN:
      gathered_all = (
          self.all_gather_over_fsdp(static_all, logical_partition_spec)
          if (self.config.pipeline_fsdp_ag_once and logical_partition_spec is not None)
          else static_all
      )
      _, fwd_trainable, fwd_non_params = nnx.split(gathered_all, _is_trainable_param, ...)
      p0_fwd_state, p1_fwd_state = _slice_slot(fwd_trainable, 0), _slice_slot(fwd_trainable, 1)
      st0_fwd_state, st1_fwd_state = _slice_slot(fwd_non_params, 0), _slice_slot(fwd_non_params, 1)
      p0_fwd_arrs, param_treedef, param_is_var, param_var_types, param_meta = pipeline_utils.flatten_nnx_state(
          p0_fwd_state
      )
      p1_fwd_arrs, _, _, _, _ = pipeline_utils.flatten_nnx_state(p1_fwd_state)
      final_output, sown_state = self._run_forward_only(
          inputs_mb,
          positions,
          segment_ids,
          deterministic,
          model_mode,
          layers_graph,
          p0_fwd_arrs,
          p1_fwd_arrs,
          param_treedef,
          param_is_var,
          param_var_types,
          param_meta,
          st0_fwd_state,
          st1_fwd_state,
          k0_state,
          k1_state,
          vsched,
      )
      advanced_mutables = pipeline_utils.advance_rng_state(sharded_mutables, vsched.num_macros)
      advanced_mutables = self.restore_mutables_sharding(advanced_mutables, input_mutables)
      nnx.update(self.layers, nnx.State.merge(ungathered_static_all, sown_state, advanced_mutables))
      return final_output

    # Training path (`tail is not None and model_mode == MODEL_MODE_TRAIN`):
    # Keep trainable `nnx.Param`s in pre-AG FSDP-sharded `weight_dtype` across the `custom_vjp`
    # boundary, cast eligible 2D+ matmul/MoE kernels to `config.dtype` before FSDP all-gather
    # inside `v_pipeline_loss`, accumulate weight gradients in `float32`, and reduce-scatter
    # once in `float32` after the schedule completes.
    _, trainable_params, static_non_params = nnx.split(static_all, _is_trainable_param, ...)
    if self.config.pipeline_fsdp_ag_once and logical_partition_spec is not None:
      _, _, static_non_params = nnx.split(
          self.all_gather_over_fsdp(static_all, logical_partition_spec), _is_trainable_param, ...
      )

    p0_state, p1_state = _slice_slot(trainable_params, 0), _slice_slot(trainable_params, 1)
    st0_state, st1_state = _slice_slot(static_non_params, 0), _slice_slot(static_non_params, 1)
    p0_arrays, param_treedef, param_is_var, param_var_types, param_meta = pipeline_utils.flatten_nnx_state(p0_state)
    p1_arrays, _, _, _, _ = pipeline_utils.flatten_nnx_state(p1_state)

    do_ag_once = bool(self.config.pipeline_fsdp_ag_once and logical_partition_spec is not None)
    diff_dtypes = jnp.dtype(self.config.dtype) != jnp.dtype(self.config.weight_dtype)

    spec_by_path: dict[tuple[str, ...], tuple[NamedSharding | None, NamedSharding | None]] = {}
    if logical_partition_spec is not None:

      def _record_spec(path, var_or_val, spec):
        if isinstance(var_or_val, nnx.Variable) and not _is_trainable_param(path, var_or_val):
          return
        key_tup = tuple(str(getattr(k, "key", k)) for k in path)
        if isinstance(spec, P) and len(spec) >= 1:
          pre_phys_2d = logical_to_mesh_axes(spec, self.mesh, rules=self.config.logical_axis_rules)
          pre_shd = NamedSharding(self.mesh, P(*pre_phys_2d[1:]))
          if do_ag_once:
            keys_lower_s = tuple(k.lower() for k in key_tup)
            is_routed_expert_weight = pipeline_utils.is_routed_moe_path(path) and not any(
                k in ("gate", "router") for k in keys_lower_s
            )
            no_fsdp_2d = pipeline_utils.remove_gathered_mesh_axes(
                pre_phys_2d,
                is_routed_expert_weight,
                axes_to_remove=["fsdp", "fsdp_transpose", "context"],
            )
            ag_shd = NamedSharding(self.mesh, P(*no_fsdp_2d[1:]))
          else:
            ag_shd = None
          spec_by_path[key_tup] = (pre_shd, ag_shd)
        else:
          spec_by_path[key_tup] = (None, None)

      def _is_spec_or_var(x):
        return isinstance(x, (nnx.Variable, P)) or x is None

      jax.tree_util.tree_map_with_path(_record_spec, static_all, logical_partition_spec, is_leaf=_is_spec_or_var)

    pre_ag_shardings_0: list[NamedSharding | None] = []
    post_ag_shardings_0: list[NamedSharding | None] = []
    ag_cast_flags_0: list[bool] = []
    flat_trainable, _ = jax.tree_util.tree_flatten_with_path(
        trainable_params, is_leaf=lambda x: isinstance(x, nnx.Variable)
    )
    for path, var in flat_trainable:
      key_tup = tuple(str(getattr(k, "key", k)) for k in path)
      arr_2d = var.get_value() if isinstance(var, nnx.Variable) else var
      if key_tup in spec_by_path:
        pre_s, ag_s = spec_by_path[key_tup]
      else:
        aval_shd = getattr(jax.typeof(arr_2d), "sharding", None)
        sp_2d = getattr(aval_shd, "spec", None)
        pre_s = NamedSharding(self.mesh, P(*sp_2d[1:])) if (sp_2d is not None and len(sp_2d) >= 1) else None
        ag_s = None
      pre_ag_shardings_0.append(pre_s)
      post_ag_shardings_0.append(ag_s)

      keys_lower = tuple(k.lower() for k in key_tup)
      can_cast = (
          do_ag_once
          and diff_dtypes
          and jnp.issubdtype(arr_2d.dtype, jnp.floating)
          and arr_2d.ndim >= 4
          and not any((k in ("gate", "router") or "norm" in k or "conv1d" in k) for k in keys_lower)
      )
      ag_cast_flags_0.append(bool(can_cast))

    assert len(pre_ag_shardings_0) == len(p0_arrays)
    stage_has_routed_moe = any(pipeline_utils.is_routed_moe_path(path) for path, _ in flat_trainable)

    tail_graph, tail_params_state, tail_rest_state = nnx.split(tail.module, nnx.Param, ...)
    tail_param_arrays, tail_p_td, tail_p_iv, tail_p_vt, tail_p_meta = pipeline_utils.flatten_nnx_state(tail_params_state)
    tail_rest_arrays, tail_r_td, tail_r_iv, tail_r_vt, tail_r_meta = pipeline_utils.flatten_nnx_state(tail_rest_state)

    # Gather `tail_params` once before the schedule and accumulate `dTail` shard-locally inside
    # `shard_map` when using `PipelineTailHead` with replicated post-AG head weights (`TP == 1`),
    # avoiding per-microbatch head all-gathers and full-mesh head gradient all-reduces.
    tail_is_standard_head = PipelineTailHead is not None and isinstance(tail.module, PipelineTailHead)
    do_tail_ag_once = bool(
        do_ag_once and tail_is_standard_head and not getattr(self.config, "lm_head_fsdp_as_vocab_tp", False)
    )
    logits_dense_mod = getattr(tail.module, "logits_dense", None)
    logits_dense_dt = (
        jnp.dtype(getattr(logits_dense_mod, "dtype", self.config.dtype)) if logits_dense_mod is not None else None
    )
    logits_in_fp32 = bool(getattr(self.config, "logits_dot_in_fp32", False))

    tail_pre_ag_shardings: list[NamedSharding | None] = []
    tail_post_ag_shardings: list[NamedSharding | None] = []
    tail_ag_cast_flags: list[bool] = []
    flat_tail_params, _ = jax.tree_util.tree_flatten_with_path(
        tail_params_state, is_leaf=lambda x: isinstance(x, nnx.Variable)
    )
    tail_post_ag_specs_replicated = True
    for path, var in flat_tail_params:
      arr_t = var.get_value() if isinstance(var, nnx.Variable) else var
      out_shd = getattr(var, "out_sharding", None)
      if isinstance(out_shd, (tuple, list, P)) and len(out_shd) == arr_t.ndim:
        pre_phys_t = logical_to_mesh_axes(out_shd, self.mesh, rules=self.config.logical_axis_rules)
      else:
        aval_shd_t = getattr(jax.typeof(arr_t), "sharding", None)
        pre_phys_t = getattr(aval_shd_t, "spec", None)
      pre_t_shd = NamedSharding(self.mesh, pre_phys_t) if pre_phys_t is not None else None
      if do_tail_ag_once and pre_phys_t is not None:
        no_fsdp_t = pipeline_utils.remove_gathered_mesh_axes(
            pre_phys_t,
            False,
            axes_to_remove=["fsdp", "fsdp_transpose", "context"],
        )
        ag_t_shd = NamedSharding(self.mesh, no_fsdp_t)
        if any(self.mesh.shape.get(ax, 1) > 1 for dim_axes in no_fsdp_t for ax in mesh_axes_for_dim(dim_axes)):
          tail_post_ag_specs_replicated = False
      else:
        ag_t_shd = None
      tail_pre_ag_shardings.append(pre_t_shd)
      tail_post_ag_shardings.append(ag_t_shd)

      t_keys = tuple(str(getattr(k, "key", k)).lower() for k in path)
      is_lm_head_bf16 = (
          "logits_dense" in t_keys and logits_dense_dt == jnp.dtype(self.config.dtype) and not logits_in_fp32
      ) or ("shared_embedding" in t_keys and not logits_in_fp32)
      can_cast_t = (
          do_tail_ag_once
          and diff_dtypes
          and is_lm_head_bf16
          and jnp.issubdtype(arr_t.dtype, jnp.floating)
          and arr_t.ndim >= 2
      )
      tail_ag_cast_flags.append(bool(can_cast_t))

    if do_tail_ag_once and not tail_post_ag_specs_replicated:
      do_tail_ag_once = False
      tail_post_ag_shardings = [None for _ in tail_post_ag_shardings]
      tail_ag_cast_flags = [False for _ in tail_ag_cast_flags]

    assert len(tail_pre_ag_shardings) == len(tail_param_arrays)

    st0_arrs, st_td, st_iv, st_vt, st_meta = pipeline_utils.flatten_nnx_state(st0_state)
    st1_arrs, _, _, _, _ = pipeline_utils.flatten_nnx_state(st1_state)
    k0_arrs, k_td, k_iv, k_vt, k_meta = pipeline_utils.flatten_nnx_state(k0_state)
    k1_arrs, _, _, _, _ = pipeline_utils.flatten_nnx_state(k1_state)

    def _prep_tail_batch(arr):
      arr = self._maybe_shard_with_name(jnp.asarray(arr), ag_sharding)
      return jnp.reshape(arr, (M, mb) + arr.shape[1:])

    tail_batch_mb = jax.tree.map(_prep_tail_batch, dict(tail.batch))
    loss_scale_arr = jnp.asarray(tail.loss_scale, dtype=jnp.float32)
    lb_loss_scale_arr = jnp.asarray(tail.lb_loss_scale, dtype=jnp.float32)

    sown_meta_box: dict[str, Any] = {}
    static_ctx = self._build_driver_context(
        vsched=vsched,
        feat_shape=feat_shape,
        deterministic=deterministic,
        model_mode=model_mode,
        layers_graph=layers_graph,
        param_treedef=param_treedef,
        param_is_var=param_is_var,
        param_var_types=param_var_types,
        param_meta=param_meta,
        pre_ag_shardings_0=pre_ag_shardings_0,
        post_ag_shardings_0=post_ag_shardings_0,
        ag_cast_flags_0=ag_cast_flags_0,
        stage_has_routed_moe=stage_has_routed_moe,
        do_ag_once=do_ag_once,
        do_tail_ag_once=do_tail_ag_once,
        tail_pre_ag_shardings=tail_pre_ag_shardings,
        tail_post_ag_shardings=tail_post_ag_shardings,
        tail_ag_cast_flags=tail_ag_cast_flags,
        st_td=st_td,
        st_iv=st_iv,
        st_vt=st_vt,
        st_meta=st_meta,
        k_td=k_td,
        k_iv=k_iv,
        k_vt=k_vt,
        k_meta=k_meta,
        tail_graph=tail_graph,
        tail_p_td=tail_p_td,
        tail_p_iv=tail_p_iv,
        tail_p_vt=tail_p_vt,
        tail_p_meta=tail_p_meta,
        tail_r_td=tail_r_td,
        tail_r_iv=tail_r_iv,
        tail_r_vt=tail_r_vt,
        tail_r_meta=tail_r_meta,
        sown_meta_box=sown_meta_box,
    )

    aux_in = {
        "st0": st0_arrs,
        "st1": st1_arrs,
        "k0": k0_arrs,
        "k1": k1_arrs,
        "positions": positions,
        "segment_ids": segment_ids,
        "tail_batch_mb": tail_batch_mb,
        "tail_rest": tail_rest_arrays,
        "loss_scale": loss_scale_arr,
        "lb_loss_scale": lb_loss_scale_arr,
    }

    loss, tail_metrics, per_layer_sown_arrays = v_pipeline_loss(
        static_ctx,
        (p0_arrays, p1_arrays),
        tail_param_arrays,
        inputs_mb,
        aux_in,
    )

    if per_layer_sown_arrays:
      sown_state = pipeline_utils.unflatten_nnx_state(
          jax.lax.stop_gradient(per_layer_sown_arrays),
          sown_meta_box["treedef"],
          sown_meta_box["is_var"],
          sown_meta_box["var_types"],
          sown_meta_box["meta"],
      )
    else:
      sown_state = nnx.State({})

    advanced_mutables = pipeline_utils.advance_rng_state(sharded_mutables, vsched.num_macros)
    advanced_mutables = self.restore_mutables_sharding(advanced_mutables, input_mutables)
    if tail_rest_arrays:
      advanced_tail_rest = pipeline_utils.advance_rng_state(tail_rest_state, M)
      nnx.update(tail.module, advanced_tail_rest)

    nnx.update(self.layers, nnx.State.merge(ungathered_static_all, sown_state, advanced_mutables))
    return loss, tail_metrics

  # ---- Driver Context Builder (`primal`, `fwd`, `bwd`) ----

  def _build_driver_context(self, **kw) -> _VPipelineStaticContext:
    """Constructs the static functions and sharding/schedule closures for `v_pipeline_loss`."""
    vsched: _LocalVSchedule = kw["vsched"]
    S = self.num_stages
    M = self.config.num_pipeline_microbatches
    K_mb = self.microbatches_per_stage
    feat_shape = kw["feat_shape"]
    feat_ndim = len(feat_shape)
    deterministic = kw["deterministic"]
    model_mode = kw["model_mode"]
    layers_graph = kw["layers_graph"]
    param_treedef = kw["param_treedef"]
    param_is_var = kw["param_is_var"]
    param_var_types = kw["param_var_types"]
    param_meta = kw["param_meta"]
    pre_ag_shardings_0 = kw["pre_ag_shardings_0"]
    post_ag_shardings_0 = kw["post_ag_shardings_0"]
    ag_cast_flags_0 = kw["ag_cast_flags_0"]
    do_ag_once = bool(kw.get("do_ag_once", False))
    stage_has_routed_moe = bool(kw.get("stage_has_routed_moe", False))
    do_tail_ag_once = bool(kw.get("do_tail_ag_once", False))
    tail_pre_ag_shardings = kw["tail_pre_ag_shardings"]
    tail_post_ag_shardings = kw["tail_post_ag_shardings"]
    tail_ag_cast_flags = kw["tail_ag_cast_flags"]
    st_td, st_iv, st_vt, st_meta = kw["st_td"], kw["st_iv"], kw["st_vt"], kw["st_meta"]
    k_td, k_iv, k_vt, k_meta = kw["k_td"], kw["k_iv"], kw["k_vt"], kw["k_meta"]
    tail_graph = kw["tail_graph"]
    tail_p_td, tail_p_iv, tail_p_vt, tail_p_meta = (
        kw["tail_p_td"],
        kw["tail_p_iv"],
        kw["tail_p_vt"],
        kw["tail_p_meta"],
    )
    tail_r_td, tail_r_iv, tail_r_vt, tail_r_meta = (
        kw["tail_r_td"],
        kw["tail_r_iv"],
        kw["tail_r_vt"],
        kw["tail_r_meta"],
    )
    sown_meta_box = kw["sown_meta_box"]

    rules = get_logical_axis_rules()
    stages_logical = self._activation_logical_axes(feat_ndim, with_slot_dim=False)
    stream_logical = self._activation_logical_axes(feat_ndim, with_slot_dim=True)
    stages_spec = logical_to_mesh_axes(stages_logical, self.mesh, rules=rules)
    stream_spec = logical_to_mesh_axes(stream_logical, self.mesh, rules=rules)
    stage_idx_sharding = NamedSharding(self.mesh, P("stage"))

    ppermute_stage = self._make_ppermute_fn(stages_spec)
    ppermute_pair = self._make_ppermute_pair_fn(stages_spec)
    pop_in_stream, push_stage0_stream, reverse_stream = self._make_stream_ops(stream_spec, stages_spec, S)
    (
        scatter_stage0_to_rows,
        gather_rows_to_stage0,
        permute_batch_to_rows,
        rows_spec,
        batch_rows_specs_fn,
    ) = self._make_tail_redistribution_ops(stages_spec, feat_ndim)
    remat_policy = self.get_pipeline_remat_policy()
    use_remat = self.config.set_remat_policy_on_pipeline_iterations
    prevent_cse = False
    compute_dtype = jnp.dtype(self.config.dtype)

    def _gather_slot_params(p_arrs):
      out = []
      for arr, ag_shd, do_cast in zip(p_arrs, post_ag_shardings_0, ag_cast_flags_0):
        x = arr.astype(compute_dtype) if do_cast else arr
        if ag_shd is not None:
          x = self._maybe_shard_with_name(x, ag_shd)
        out.append(x)
      return out

    def _gather_tail_params(tp_arrs):
      out = []
      for arr, ag_shd, do_cast in zip(tp_arrs, tail_post_ag_shardings, tail_ag_cast_flags):
        x = arr.astype(compute_dtype) if do_cast else arr
        if ag_shd is not None:
          x = self._maybe_shard_with_name(x, ag_shd)
        out.append(x)
      return out

    def _run_tail_fn(y_stages, t_param_arrs, t_rest_arrs, batch_mb, m_idx):
      y_rows = scatter_stage0_to_rows(y_stages)
      batch_rows = permute_batch_to_rows(batch_mb)
      t_p_state = pipeline_utils.unflatten_nnx_state(t_param_arrs, tail_p_td, tail_p_iv, tail_p_vt, tail_p_meta)
      t_r_state = pipeline_utils.unflatten_nnx_state(t_rest_arrs, tail_r_td, tail_r_iv, tail_r_vt, tail_r_meta)
      t_r_folded = pipeline_utils.advance_rng_state(t_r_state, m_idx)
      tail_mod = nnx.merge(tail_graph, t_p_state, t_r_folded)
      out = tail_mod(y_rows, batch_rows)
      if isinstance(out, tuple) and len(out) == 2:
        loss_mb, metrics_mb = out
      else:
        loss_mb, metrics_mb = out, {}
      loss_mb = jnp.asarray(loss_mb, dtype=jnp.float32)
      metrics_mb = jax.tree.map(lambda v: jax.lax.stop_gradient(jnp.asarray(v, dtype=jnp.float32)), dict(metrics_mb))
      return loss_mb, metrics_mb

    def _eval_stage_body(x_in, p_in, s_st, k_folded, seg_s, pos_s):
      p_state = pipeline_utils.unflatten_nnx_state(p_in, param_treedef, param_is_var, param_var_types, param_meta)
      mod = nnx.merge(layers_graph, nnx.State.merge(p_state, s_st, k_folded))
      out = mod(x_in, seg_s, pos_s, deterministic, model_mode)
      if isinstance(out, tuple):
        out = out[0]
      _, _, raw_sown, _ = nnx.split(mod, pipeline_utils.is_static_param, nnx.Intermediate, ...)
      lb_sum = _extract_moe_lb_sum(raw_sown)
      filtered_sown = pipeline_utils.filter_v_sown_state(raw_sown)
      s_arrs, s_td, s_iv, s_vt, s_m = pipeline_utils.flatten_nnx_state(filtered_sown)
      sown_meta_box.update(treedef=s_td, is_var=s_iv, var_types=s_vt, meta=s_m)
      return out, lb_sum, jax.lax.stop_gradient(s_arrs)

    # ---- Primal (eval / non-differentiated call) ----
    def run_primal(_, stage_params, raw_tail_params, inputs_mb, aux):
      raw_p0, raw_p1 = stage_params
      p0_arrs = _gather_slot_params(raw_p0)
      p1_arrs = _gather_slot_params(raw_p1)
      tail_params = _gather_tail_params(raw_tail_params)
      st0_arrs, st1_arrs = aux["st0"], aux["st1"]
      k0_arrs, k1_arrs = aux["k0"], aux["k1"]
      positions, segment_ids = aux["positions"], aux["segment_ids"]
      tail_batch_mb, tail_rest = aux["tail_batch_mb"], aux["tail_rest"]
      loss_scale = aux["loss_scale"]
      J_fwd = M + S - 1

      def _vmap_primal(p_arrs, st_arrs, k_arrs, mb_ids, x_stages, seg_stages, pos_stages):
        def _one(p_a, st_a, k_a, mb_id, x_s, seg_s, pos_s):
          def _primal_body(x_, p_):
            s_st = pipeline_utils.unflatten_nnx_state(st_a, st_td, st_iv, st_vt, st_meta)
            k_st = pipeline_utils.advance_rng_state(
                pipeline_utils.unflatten_nnx_state(k_a, k_td, k_iv, k_vt, k_meta), mb_id
            )
            return _eval_stage_body(x_, p_, s_st, k_st, seg_s, pos_s)

          fn = (
              jax.checkpoint(
                  _primal_body,
                  policy=remat_policy,
                  prevent_cse=False,
              )
              if use_remat
              else _primal_body
          )
          y_o, _, s_o = fn(x_s, p_a)
          return y_o, s_o

        in_ax = (0, 0, 0, 0, 0, 0 if seg_stages is not None else None, 0 if pos_stages is not None else None)
        vm = jax.vmap(_one, in_axes=in_ax, out_axes=(0, 0), spmd_axis_name="stage")
        args = (p_arrs, st_arrs, k_arrs, mb_ids, x_stages, seg_stages, pos_stages)
        if self.config.shard_mode == ShardMode.EXPLICIT:
          return pipeline_utils.call_with_stage_axis_auto(vm, self.stage_mesh, *args)
        return vm(*args)

      in_stream = self._maybe_shard_with_logical(jnp.reshape(inputs_mb, (S, K_mb) + inputs_mb.shape[1:]), stream_logical)
      recv_f = self._maybe_shard_with_logical(jax.lax.stop_gradient(in_stream[:, 0]), stages_logical)
      dummy_mb = self._maybe_shard_with_name(jnp.zeros((S,), dtype=jnp.int32), stage_idx_sharding)
      d_seg = self.vmap_gather(segment_ids, dummy_mb, 0) if segment_ids is not None else None
      d_pos = self.vmap_gather(positions, dummy_mb, 0) if positions is not None else None
      _, sown_avals = jax.eval_shape(_vmap_primal, p0_arrs, st0_arrs, k0_arrs, dummy_mb, recv_f, d_seg, d_pos)
      sown_zeros = jax.tree.map(lambda a: jnp.zeros(a.shape, dtype=a.dtype), sown_avals)
      sown_td = sown_meta_box["treedef"]
      acc_m0, acc_m1 = pipeline_utils.init_v_sown_accumulators(sown_zeros, sown_td) if sown_zeros else ([], [])

      _, tail_met_avals = jax.eval_shape(
          _run_tail_fn,
          recv_f,
          tail_params,
          tail_rest,
          jax.tree.map(lambda b: b[0], tail_batch_mb),
          jnp.int32(0),
      )
      tail_met_init = jax.tree.map(lambda a: jnp.zeros(a.shape, dtype=jnp.float32), tail_met_avals)

      f_mb_even = self._maybe_shard_with_name(
          jnp.asarray(vsched.f_mb[0 : 2 * J_fwd : 2]), NamedSharding(self.mesh, P(None, "stage"))
      )
      f_mb_odd = self._maybe_shard_with_name(
          jnp.asarray(vsched.f_mb[1 : 2 * J_fwd : 2]), NamedSharding(self.mesh, P(None, "stage"))
      )
      f_val_even = self._maybe_shard_with_name(
          jnp.asarray(vsched.f_valid[0 : 2 * J_fwd : 2]), NamedSharding(self.mesh, P(None, "stage"))
      )
      f_val_odd = self._maybe_shard_with_name(
          jnp.asarray(vsched.f_valid[1 : 2 * J_fwd : 2]), NamedSharding(self.mesh, P(None, "stage"))
      )
      stage_iota = jax.lax.broadcasted_iota("int32", recv_f.shape, 0)

      def _body(carry, xs):
        in_str, rf, loss_acc, t_met, m0, m1 = carry
        j_idx, fm0, fv0, fm1, fv1 = xs
        in_slice, in_str = pop_in_stream(in_str, j_idx % K_mb)
        x0 = self._maybe_shard_with_logical(jnp.where((stage_iota == 0) & (j_idx < M), in_slice, rf), stages_logical)
        y0, s0 = _vmap_primal(
            p0_arrs,
            st0_arrs,
            k0_arrs,
            fm0,
            x0,
            self.vmap_gather(segment_ids, fm0, 0) if segment_ids is not None else None,
            self.vmap_gather(positions, fm0, 0) if positions is not None else None,
        )
        if m0:
          m0 = pipeline_utils.update_v_sown_accumulator(m0, s0, sown_td, fv0)
        rf1 = ppermute_stage(y0, vsched.pi_0)
        x1 = self._maybe_shard_with_logical(rf1, stages_logical)
        y1, s1 = _vmap_primal(
            p1_arrs,
            st1_arrs,
            k1_arrs,
            fm1,
            x1,
            self.vmap_gather(segment_ids, fm1, 0) if segment_ids is not None else None,
            self.vmap_gather(positions, fm1, 0) if positions is not None else None,
        )
        if m1:
          m1 = pipeline_utils.update_v_sown_accumulator(m1, s1, sown_td, fv1)
        rf_next = ppermute_stage(y1, vsched.pi_1)

        t_valid = j_idx >= (S - 1)
        m_tail = jnp.maximum(j_idx - (S - 1), 0)
        b_m = jax.tree.map(lambda b: b[m_tail], tail_batch_mb)
        l_mb, tm_mb = _run_tail_fn(y1, tail_params, tail_rest, b_m, m_tail)
        t_val_f = t_valid.astype(jnp.float32)
        loss_acc = loss_acc + loss_scale * l_mb * t_val_f
        t_met = jax.tree.map(lambda a, v: a + v * t_val_f, t_met, tm_mb)
        return (in_str, rf_next, loss_acc, t_met, m0, m1), None

      xs_all = (jnp.arange(J_fwd, dtype=jnp.int32), f_mb_even, f_val_even, f_mb_odd, f_val_odd)
      init_c = (in_stream, recv_f, jnp.zeros((), dtype=jnp.float32), tail_met_init, acc_m0, acc_m1)
      if self.config.scan_pipeline_iterations:
        fin_c, _ = jax.lax.scan(_body, init_c, xs_all, length=J_fwd)
      else:
        fin_c = init_c
        for j in range(J_fwd):
          fin_c, _ = _body(fin_c, jax.tree.map(lambda a, idx=j: a[idx], xs_all))
      _, _, fin_loss, fin_t_met, fm0, fm1 = fin_c
      fin_sown = (
          pipeline_utils.finalize_v_sown_accumulators(fm0, fm1, sown_zeros, sown_td, M, stop_grad=True)
          if sown_zeros
          else []
      )
      return fin_loss, fin_t_met, fin_sown

    # ---- Full V-Schedule `custom_vjp` Forward (`1f1b_v` / `zb_v` / `dualpipe_v`) ----
    def run_fwd(_, stage_params, raw_tail_params, inputs_mb, aux):
      raw_p0_arrs, raw_p1_arrs = stage_params
      p0_orig_dtypes = tuple(p.dtype for p in raw_p0_arrs)
      p1_orig_dtypes = tuple(p.dtype for p in raw_p1_arrs)
      tail_orig_dtypes = tuple(tp.dtype for tp in raw_tail_params)
      with jax.named_scope("zbv_fsdp_all_gather"):
        p0_arrs = _gather_slot_params(raw_p0_arrs)
        p1_arrs = _gather_slot_params(raw_p1_arrs)
        tail_params = _gather_tail_params(raw_tail_params)
      st0_arrs, st1_arrs = aux["st0"], aux["st1"]
      k0_arrs, k1_arrs = aux["k0"], aux["k1"]
      positions, segment_ids = aux["positions"], aux["segment_ids"]
      tail_batch_mb, tail_rest = aux["tail_batch_mb"], aux["tail_rest"]
      loss_scale = aux["loss_scale"]
      lb_loss_scale = aux["lb_loss_scale"]

      use_split_bw = vsched.schedule in ("zb_v", "dualpipe_v")
      layout_fn, split_res_fn, rebuild_vjp_fn = _get_vjp_residual_fns()
      zbv_ops_mod = zbv_ops

      in_stream = self._maybe_shard_with_logical(jnp.reshape(inputs_mb, (S, K_mb) + inputs_mb.shape[1:]), stream_logical)
      din_stream = self._maybe_shard_with_logical(jnp.zeros_like(in_stream), stream_logical)
      # Seed inactive bubble stages with real, well-conditioned tokens already resident on each
      # stage (`stop_gradient` prevents gradient flow) so MoE routers distribute bubble tokens
      # uniformly across EP ranks instead of collapsing all-zero tokens onto EP rank 0.
      balanced_dummy = self._maybe_shard_with_logical(jax.lax.stop_gradient(in_stream[:, 0]), stages_logical)
      recv_f_init = balanced_dummy
      rb_even_init = self._maybe_shard_with_logical(jnp.zeros_like(recv_f_init), stages_logical)
      dy_tail_init = self._maybe_shard_with_logical(jnp.zeros_like(recv_f_init), stages_logical)

      dummy_mb = self._maybe_shard_with_name(jnp.zeros((S,), dtype=jnp.int32), stage_idx_sharding)
      d_seg = self.vmap_gather(segment_ids, dummy_mb, 0) if segment_ids is not None else None
      d_pos = self.vmap_gather(positions, dummy_mb, 0) if positions is not None else None

      # 1. Discover `zbv_ops` tape slots & per-leaf shardings when `use_split_bw` (`zb_v` / `dualpipe_v`).
      records = []
      slots_zero: Any = ()
      explicit_slot_specs_flat: list[P | None] = []
      if use_split_bw:
        assert zbv_ops_mod is not None

        def _probe_record_vmap(x_stages, p_arrs, st_arrs, k_arrs, mb_ids, seg_st, pos_st):
          def _one_record(x_s, p_a, st_a, k_a, mb_id, seg_s, pos_s):
            s_st = pipeline_utils.unflatten_nnx_state(st_a, st_td, st_iv, st_vt, st_meta)
            k_st = pipeline_utils.advance_rng_state(
                pipeline_utils.unflatten_nnx_state(k_a, k_td, k_iv, k_vt, k_meta), mb_id
            )
            return _eval_stage_body(x_s, p_a, s_st, k_st, seg_s, pos_s)

          in_ax = (0, 0, 0, 0, 0, 0 if seg_st is not None else None, 0 if pos_st is not None else None)
          vm = jax.vmap(_one_record, in_axes=in_ax, out_axes=(0, 0, 0), spmd_axis_name="stage")
          if self.config.shard_mode == ShardMode.EXPLICIT:
            return pipeline_utils.call_with_stage_axis_auto(
                vm, self.stage_mesh, x_stages, p_arrs, st_arrs, k_arrs, mb_ids, seg_st, pos_st
            )
          return vm(x_stages, p_arrs, st_arrs, k_arrs, mb_ids, seg_st, pos_st)

        with zbv_ops_mod.record_scope(mesh=self.mesh) as records:
          jax.eval_shape(_probe_record_vmap, recv_f_init, p0_arrs, st0_arrs, k0_arrs, dummy_mb, d_seg, d_pos)

        if records:
          sig = inspect.signature(zbv_ops_mod.make_slots)
          ms_kwargs = {}
          if "mesh" in sig.parameters:
            ms_kwargs["mesh"] = self.mesh
          if "shard_mode" in sig.parameters:
            ms_kwargs["shard_mode"] = self.config.shard_mode
          slots_zero = zbv_ops_mod.make_slots(records, S, **ms_kwargs)

          if hasattr(zbv_ops_mod, "slot_specs"):
            specs_tree = zbv_ops_mod.slot_specs(records, stage_axis="stage")
            # Treat `PartitionSpec` as a leaf and `None` (deduplicated `lhs`) as an empty node
            # so `explicit_slot_specs_flat` aligns 1-to-1 with `tree_flatten(slots_zero)`.
            explicit_slot_specs_flat = jax.tree_util.tree_leaves(specs_tree, is_leaf=lambda x: isinstance(x, P))
            slot_leaves, slot_td = jax.tree_util.tree_flatten(slots_zero)
            if len(explicit_slot_specs_flat) == len(slot_leaves):

              def _has_intra(sp: P | None) -> bool:
                return sp is not None and len(sp) > 1 and any(d is not None for d in sp[1:])

              slots_zero = slot_td.unflatten(
                  [
                      self._maybe_shard_with_name(leaf, NamedSharding(self.mesh, sp))
                      if sp is not None and (self.config.shard_mode == ShardMode.EXPLICIT or _has_intra(sp))
                      else (
                          self._maybe_shard_with_name(leaf, NamedSharding(self.mesh, P("stage")))
                          if self.config.shard_mode == ShardMode.EXPLICIT
                          else leaf
                      )
                      for leaf, sp in zip(slot_leaves, explicit_slot_specs_flat)
                  ]
              )

      # 2. Define the vmapped stage chunk function `(y, w_and_slots, state, consts) -> (y_out, lb_sum, sown_stopped)`.
      def _vmap_chunk(x_stages, w_pair, state_pair, consts_pair):
        p_arrs, slots_in = w_pair
        st_arrs, k_arrs, mb_ids = state_pair
        seg_st, pos_st = consts_pair

        def _one_stage(x_s, p_a, slot_s, st_a, k_a, mb_id, seg_s, pos_s):
          def _inner(x_inner, p_inner, slot_inner):
            s_st = pipeline_utils.unflatten_nnx_state(st_a, st_td, st_iv, st_vt, st_meta)
            k_st = pipeline_utils.advance_rng_state(
                pipeline_utils.unflatten_nnx_state(k_a, k_td, k_iv, k_vt, k_meta), mb_id
            )
            if use_split_bw and zbv_ops_mod is not None:
              with zbv_ops_mod.b_scope(slot_inner):
                return _eval_stage_body(x_inner, p_inner, s_st, k_st, seg_s, pos_s)
            return _eval_stage_body(x_inner, p_inner, s_st, k_st, seg_s, pos_s)

          if use_remat:
            _inner = jax.checkpoint(_inner, policy=remat_policy, prevent_cse=prevent_cse)
          return _inner(x_s, p_a, slot_s)

        slot_ax = 0 if (use_split_bw and records) else None
        in_ax = (
            0,
            0,
            slot_ax,
            0,
            0,
            0,
            0 if seg_st is not None else None,
            0 if pos_st is not None else None,
        )
        vm = jax.vmap(_one_stage, in_axes=in_ax, out_axes=(0, 0, 0), spmd_axis_name="stage")
        args = (x_stages, p_arrs, slots_in, st_arrs, k_arrs, mb_ids, seg_st, pos_st)
        if self.config.shard_mode == ShardMode.EXPLICIT:
          return pipeline_utils.call_with_stage_axis_auto(vm, self.stage_mesh, *args)
        return vm(*args)

      # 3. Classify VJP residuals once so `ring` stores ONLY `x` + policy-saved activations (zero weights/slots/consts).
      w_init_pair = (p0_arrs, slots_zero)
      state_init_pair = (st0_arrs, k0_arrs, dummy_mb)
      consts_init_pair = (d_seg, d_pos)
      res_layout = layout_fn(_vmap_chunk, recv_f_init, w_init_pair, state_init_pair, consts_init_pair)

      _, _, sample_sown_avals = jax.eval_shape(_vmap_chunk, recv_f_init, w_init_pair, state_init_pair, consts_init_pair)
      sown_zeros = jax.tree.map(lambda a: jnp.zeros(a.shape, dtype=a.dtype), sample_sown_avals)
      sown_td = sown_meta_box["treedef"]
      acc_m0, acc_m1 = pipeline_utils.init_v_sown_accumulators(sown_zeros, sown_td) if sown_zeros else ([], [])
      zero_sown_cts = jax.tree.map(
          lambda a: jnp.zeros(a.shape, dtype=a.dtype)
          if jnp.issubdtype(a.dtype, jnp.inexact)
          else np.zeros(a.shape, dtype=jax.dtypes.float0),
          sample_sown_avals,
      )

      def _sample_f_saved(x_s, w_p, st_p, c_p):
        _, vjp_fn = jax.vjp(lambda y_, w_: _vmap_chunk(y_, w_, st_p, c_p), x_s, w_p)
        return split_res_fn(vjp_fn, res_layout)

      saved_avals = jax.eval_shape(_sample_f_saved, recv_f_init, w_init_pair, state_init_pair, consts_init_pair)
      saved_is_batched = tuple(a.ndim >= 1 and a.shape[0] == S for a in saved_avals)

      def _has_intra_axes(spec: P | None) -> bool:
        return spec is not None and len(spec) > 1 and any(d is not None for d in spec[1:])

      def _maybe_shd(arr, shd: NamedSharding | None):
        if shd is None:
          return arr
        return self._maybe_shard_with_name(arr, shd)

      def _slot_buffer_sharding_from_spec(spec: P | None) -> NamedSharding | None:
        if self.config.shard_mode != ShardMode.EXPLICIT and not _has_intra_axes(spec):
          return None
        if spec is None or len(spec) == 0:
          return NamedSharding(self.mesh, P("stage", None))
        return NamedSharding(self.mesh, P(spec[0] or "stage", None, *spec[1:]))

      def _elem_sharding_from_spec(spec: P | None) -> NamedSharding | None:
        if self.config.shard_mode != ShardMode.EXPLICIT and not _has_intra_axes(spec):
          return None
        if spec is None or len(spec) == 0:
          return NamedSharding(self.mesh, P("stage"))
        return NamedSharding(self.mesh, P(spec[0] or "stage", *spec[1:]))

      def _spec_of_aval(aval) -> P | None:
        shd = getattr(aval, "sharding", None)
        return getattr(shd, "spec", None)

      ring_x_sharding = NamedSharding(self.mesh, stream_spec)
      ring_saved_shardings = tuple(
          _slot_buffer_sharding_from_spec(_spec_of_aval(a)) if is_b else None
          for a, is_b in zip(saved_avals, saved_is_batched)
      )
      elem_saved_shardings = tuple(
          _elem_sharding_from_spec(_spec_of_aval(a)) if is_b else None for a, is_b in zip(saved_avals, saved_is_batched)
      )

      ring_x_init = self._maybe_shard_with_name(
          jnp.repeat(jnp.expand_dims(balanced_dummy, axis=1), vsched.ring_slots, axis=1), ring_x_sharding
      )
      ring_saved_init = tuple(
          _maybe_shd(jnp.zeros((S, vsched.ring_slots) + (a.shape[1:] if is_b else a.shape), dtype=a.dtype), shd)
          for a, is_b, shd in zip(saved_avals, saved_is_batched, ring_saved_shardings)
      )
      ring_init = (ring_x_init, ring_saved_init)

      # Probe real `b_tape` output shardings from `_probe_b_tapes` so dense & MoE FIFO buffers
      # inherit exact stage + intra-stage (`fsdp`/`expert`/`tensor`) shardings without replication!
      def _probe_b_grads_and_tapes(x_b, s_b, p_b, st_b, k_b, mb_b, seg_b, pos_b, dy_b, lb_b):
        vjp_fn = rebuild_vjp_fn(res_layout, s_b, x_b, (p_b, slots_zero), (st_b, k_b, mb_b), (seg_b, pos_b))
        _, (dp_b, bt) = vjp_fn((dy_b, lb_b, zero_sown_cts))
        return dp_b, bt

      sample_saved_zeros = tuple(
          _maybe_shd(jnp.zeros(a.shape, dtype=a.dtype), shd) for a, shd in zip(saved_avals, elem_saved_shardings)
      )
      _, sample_btape_avals = jax.eval_shape(
          _probe_b_grads_and_tapes,
          recv_f_init,
          sample_saved_zeros,
          p0_arrs,
          st0_arrs,
          k0_arrs,
          dummy_mb,
          d_seg,
          d_pos,
          dy_tail_init,
          jnp.zeros((S,), dtype=jnp.float32),
      )

      slot_avals_flat, slot_treedef = jax.tree_util.tree_flatten(slots_zero)
      btape_avals_flat = jax.tree_util.tree_leaves(sample_btape_avals)
      batch_dim_sz = inputs_mb.shape[1]
      seq_dim_sz = inputs_mb.shape[2]
      batch_dim_ax = stages_spec[1]
      seq_dim_ax = stages_spec[2] if len(stages_spec) > 2 else None
      batch_ax_prod = (
          math.prod(int(self.mesh.shape[ax]) for ax in mesh_axes_for_dim(batch_dim_ax) if self.mesh.shape.get(ax, 1) > 1)
          if batch_dim_ax is not None
          else 1
      )
      seq_ax_prod = (
          math.prod(int(self.mesh.shape[ax]) for ax in mesh_axes_for_dim(seq_dim_ax) if self.mesh.shape.get(ax, 1) > 1)
          if seq_dim_ax is not None
          else 1
      )
      resolved_tape_specs: list[P | None] = []
      for idx_l, (slot_leaf, bt_aval) in enumerate(zip(slot_avals_flat, btape_avals_flat)):
        sp = explicit_slot_specs_flat[idx_l] if idx_l < len(explicit_slot_specs_flat) else None
        if sp is None or not _has_intra_axes(sp):
          bt_sp = _spec_of_aval(bt_aval)
          if bt_sp is not None and _has_intra_axes(bt_sp):
            sp = bt_sp
          elif slot_leaf.ndim >= 3 and slot_leaf.shape[1] == batch_dim_sz and batch_dim_sz % batch_ax_prod == 0:
            # In `ShardMode.AUTO`, `eval_shape` does not populate intra-stage sharding on
            # `dot_general` activation/cotangent avals; preserve `(batch, seq)` sharding from
            # `stages_spec` so FIFO slots and shard-local `W` never replicate across batch axes.
            s_dim = (
                seq_dim_ax
                if (seq_dim_ax is not None and slot_leaf.shape[2] == seq_dim_sz and seq_dim_sz % seq_ax_prod == 0)
                else None
            )
            sp = P("stage", batch_dim_ax, s_dim, *([None] * (slot_leaf.ndim - 3)))
        resolved_tape_specs.append(sp)

      fifo_leaf_shardings = tuple(_slot_buffer_sharding_from_spec(sp) for sp in resolved_tape_specs)
      tape_leaf_shardings = tuple(_elem_sharding_from_spec(sp) for sp in resolved_tape_specs)

      # `vsched.fifo_slots == ceil(S/2) + 1` includes 1 spare trash slot for unmasked writes;
      # masking writes by `b_valid` requires only `fifo_cap = max(1, vsched.fifo_slots - 1) == ceil(S/2)` live slots.
      fifo_cap = max(1, vsched.fifo_slots - 1)
      fw_compact = np.zeros((vsched.num_ticks, S), dtype=np.int32)
      fr_compact = np.zeros((vsched.num_ticks, S), dtype=np.int32)
      active_phases = [ph for ph in vsched.phases if ph.length > 0]
      fifo_live_after_phase: list[list[int]] = []
      if use_split_bw:  # pylint: disable=too-many-nested-blocks
        tp_c = [0] * S
        hp_c = [0] * S
        for ph_c in active_phases:
          for step_c in range(ph_c.length):
            j_c = ph_c.start_macro + step_c
            for p_c, op_c in enumerate(ph_c.composition):
              t_c = 2 * j_c + p_c
              if op_c.b_mode == "split":
                for s_c in range(S):
                  fw_compact[t_c, s_c] = tp_c[s_c] % fifo_cap
                  if vsched.b_valid[t_c, s_c]:
                    tp_c[s_c] += 1
              if op_c.has_w_pop:
                for s_c in range(S):
                  fr_compact[t_c, s_c] = hp_c[s_c] % fifo_cap
                  if vsched.w_valid[t_c, s_c]:
                    hp_c[s_c] += 1
          fifo_live_after_phase.append([tp_c[s_c] - hp_c[s_c] for s_c in range(S)])
      else:
        fifo_live_after_phase = [[0] * S for _ in active_phases]

      if use_split_bw and slot_avals_flat:
        fifo_leaves_init = [
            _maybe_shd(jnp.zeros((S, fifo_cap) + leaf.shape[1:], dtype=leaf.dtype), shd)
            for leaf, shd in zip(slot_avals_flat, fifo_leaf_shardings)
        ]
        fifo_init = slot_treedef.unflatten(fifo_leaves_init)
      else:
        fifo_init = slots_zero

      def _slot_get(buf, slot_ids):
        return jax.vmap(
            lambda b, idx: jnp.squeeze(
                jax.lax.dynamic_slice(b, (idx,) + (0,) * (b.ndim - 1), (1,) + b.shape[1:]),
                axis=0,
            ),
            in_axes=(0, 0),
            out_axes=0,
        )(buf, slot_ids)

      def _slot_set(buf, slot_ids, val):
        return jax.vmap(
            lambda b, idx, v: jax.lax.dynamic_update_slice(b, jnp.expand_dims(v, axis=0), (idx,) + (0,) * (b.ndim - 1)),
            in_axes=(0, 0, 0),
            out_axes=0,
        )(buf, slot_ids, val)

      def _ring_read(ring_buf, slot_ids):
        rx, rsaved = ring_buf
        x_val = self._maybe_shard_with_logical(_slot_get(rx, slot_ids), stages_logical)
        s_vals = tuple(
            _maybe_shd(_slot_get(buf, slot_ids), shd) if is_b else _slot_get(buf, slot_ids)[0]
            for buf, is_b, shd in zip(rsaved, saved_is_batched, elem_saved_shardings)
        )
        return x_val, s_vals

      def _ring_write(ring_buf, slot_ids, entry):
        rx, rsaved = ring_buf
        x_val, s_vals = entry
        rx_new = self._maybe_shard_with_name(_slot_set(rx, slot_ids, x_val), ring_x_sharding)
        rs_new = tuple(
            _maybe_shd(
                _slot_set(buf, slot_ids, v if is_b else jnp.broadcast_to(v, (S,) + a.shape)),
                shd,
            )
            for buf, v, a, is_b, shd in zip(rsaved, s_vals, saved_avals, saved_is_batched, ring_saved_shardings)
        )
        return rx_new, rs_new

      def _fifo_read(fifo_buf, slot_ids):
        if not (use_split_bw and slot_avals_flat):
          return slots_zero
        leaves = [
            _maybe_shd(_slot_get(buf, slot_ids), shd)
            for buf, shd in zip(jax.tree_util.tree_leaves(fifo_buf), tape_leaf_shardings)
        ]
        return slot_treedef.unflatten(leaves)

      def _fifo_write(fifo_buf, slot_ids, tape_tree, b_valid_t):
        if not (use_split_bw and slot_avals_flat):
          return fifo_buf
        leaves = []
        for buf, v, shd in zip(
            jax.tree_util.tree_leaves(fifo_buf), jax.tree_util.tree_leaves(tape_tree), fifo_leaf_shardings
        ):
          b_mask = jnp.reshape(b_valid_t, (S,) + (1,) * (v.ndim - 1))
          if fifo_cap == 1:
            upd_buf = jnp.where(jnp.expand_dims(b_mask, axis=1), jnp.expand_dims(v, axis=1), buf)
          else:
            cur_v = _slot_get(buf, slot_ids)
            upd_buf = _slot_set(buf, slot_ids, jnp.where(b_mask, v, cur_v))
          leaves.append(_maybe_shd(upd_buf, shd))
        return slot_treedef.unflatten(leaves)

      def _probe_b_param_grads(x_b, s_b, p_b, st_b, k_b, mb_b, seg_b, pos_b, dy_b, lb_b):
        return _probe_b_grads_and_tapes(x_b, s_b, p_b, st_b, k_b, mb_b, seg_b, pos_b, dy_b, lb_b)[0]

      b_param_zero_flags = (
          _detect_symbolic_zero_outputs(
              _probe_b_param_grads,
              recv_f_init,
              sample_saved_zeros,
              p0_arrs,
              st0_arrs,
              k0_arrs,
              dummy_mb,
              d_seg,
              d_pos,
              dy_tail_init,
              jnp.zeros((S,), dtype=jnp.float32),
          )
          if use_split_bw
          else tuple(False for _ in p0_arrs)
      )

      # 4. Stage `F`, `B`, and `W` execution blocks.
      def _run_f(p_arrs, st_arrs, k_arrs, mb_ids, x_in, seg_f, pos_f):
        state_p = (st_arrs, k_arrs, mb_ids)
        consts_p = (seg_f, pos_f)
        (y_out, _, sown_out), vjp_fn = jax.vjp(
            lambda y_, w_: _vmap_chunk(y_, w_, state_p, consts_p),
            x_in,
            (p_arrs, slots_zero),
        )
        saved = split_res_fn(vjp_fn, res_layout)
        return y_out, (x_in, saved), sown_out

      def _run_b(p_arrs, st_arrs, k_arrs, mb_ids, ring_entry, seg_b, pos_b, dy_in, lb_ct):
        x_b, saved_b = ring_entry
        vjp_fn = rebuild_vjp_fn(
            res_layout,
            saved_b,
            x_b,
            (p_arrs, slots_zero),
            (st_arrs, k_arrs, mb_ids),
            (seg_b, pos_b),
        )
        dx_out, (dp_b, b_tape) = vjp_fn((dy_in, lb_ct, zero_sown_cts))
        dx_out = self._maybe_shard_with_logical(dx_out, stages_logical)
        return dx_out, dp_b, b_tape

      p0_zero_ph = [
          self._maybe_shard_with_name(jnp.zeros_like(p), ag_shd) if ag_shd is not None else jnp.zeros_like(p)
          for p, ag_shd in zip(p0_arrs, post_ag_shardings_0)
      ]
      st0_stopped = jax.lax.stop_gradient(st0_arrs)
      k0_stopped = jax.lax.stop_gradient(k0_arrs)

      def _run_w(tapes):
        if not (use_split_bw and slot_avals_flat):
          return [jnp.zeros_like(p, dtype=jnp.float32) for p in p0_zero_ph]
        assert zbv_ops_mod is not None

        def _vmap_w_sum(p_ph, tape_all, st_all, k_all, x_dum, seg_dum, pos_dum):
          def _one_w(p_s, tape_s, st_s, k_s, x_s, seg_s, pos_s):
            with zbv_ops_mod.w_scope(tape_s):
              p_state = pipeline_utils.unflatten_nnx_state(p_s, param_treedef, param_is_var, param_var_types, param_meta)
              s_st = pipeline_utils.unflatten_nnx_state(st_s, st_td, st_iv, st_vt, st_meta)
              k_st = pipeline_utils.unflatten_nnx_state(k_s, k_td, k_iv, k_vt, k_meta)
              mod = nnx.merge(layers_graph, nnx.State.merge(p_state, s_st, k_st))
              _ = mod(x_s, seg_s, pos_s, deterministic, model_mode)
              return zbv_ops_mod.w_contrib()

          in_ax = (
              0,
              0,
              0,
              0,
              0,
              0 if seg_dum is not None else None,
              0 if pos_dum is not None else None,
          )
          vm = jax.vmap(_one_w, in_axes=in_ax, out_axes=0, spmd_axis_name="stage")
          args = (p_ph, tape_all, st_all, k_all, x_dum, seg_dum, pos_dum)
          if self.config.shard_mode == ShardMode.EXPLICIT:
            contribs = pipeline_utils.call_with_stage_axis_auto(vm, self.stage_mesh, *args)
          else:
            contribs = vm(*args)
          return jnp.sum(contribs)

        return jax.grad(_vmap_w_sum, argnums=0)(p0_zero_ph, tapes, st0_stopped, k0_stopped, recv_f_init, d_seg, d_pos)

      # 4b. Shard-local unreduced W-step (`zb_v` / `dualpipe_v` with `pipeline_fsdp_ag_once=True`):
      #     Accumulate all deferred `W` stage gradients 100% shard-locally inside ONE `jax.shard_map`
      #     (zero per-iteration `reduce-scatter` or SPMD ring `collective-permute` inside any `while`
      #     loop) and execute a single post-schedule outer-to-inner `psum_scatter` / `psum` pass.
      token_axes = {
          ax
          for ax in (list(mesh_axes_for_dim(stages_spec[1])) + list(mesh_axes_for_dim(stages_spec[2])))
          if self.mesh.shape.get(ax, 1) > 1
      }
      use_shard_local_w = False
      w_active_indices: tuple[int, ...] = ()
      w_active_ag_shardings: list[NamedSharding] = []
      w_active_acc_dtypes: list[jnp.dtype] = []
      _shard_local_w_routed = None
      _shard_local_w_select = None
      _shard_local_w_select_valid = None
      _shard_local_w_slot = None
      _shard_local_w_uncond = None
      _shard_local_w_swizzle = None
      _shard_local_w_unswizzle_fin = None
      _finalize_w_grads_local = None

      has_moe_records = stage_has_routed_moe or any(
          isinstance(r, zbv_ops_mod.ShardMapRecord) or getattr(r, "kind", None) == "gmm" for r in records
      )
      allow_shard_local_w = resolve_zbv_shard_local_w(self.config, has_moe_records=has_moe_records)

      if (
          use_split_bw
          and allow_shard_local_w
          and bool(slot_avals_flat)
          and do_ag_once
          and all(shd is not None for shd in post_ag_shardings_0)
          and all(shd is not None for shd in pre_ag_shardings_0)
      ):
        is_explicit = self.config.shard_mode == ShardMode.EXPLICIT

        def _stage0_aval(arr, shd: NamedSharding | None = None):
          if is_explicit:
            sp = shd.spec if shd is not None else getattr(getattr(jax.typeof(arr), "sharding", None), "spec", None)
            sp_s0 = P(*sp[1:]) if (sp is not None and len(sp) >= 1) else P()
            return jax.ShapeDtypeStruct(arr.shape[1:], arr.dtype, sharding=NamedSharding(self.stage_mesh, sp_s0))
          return jax.ShapeDtypeStruct(arr.shape[1:], arr.dtype)

        p0_s_avals = [_stage0_aval(p, shd) for p, shd in zip(p0_arrs, post_ag_shardings_0)]
        x0_s_aval = _stage0_aval(recv_f_init, NamedSharding(self.mesh, stages_spec))
        st0_s_avals = [_stage0_aval(a) for a in st0_stopped]
        k0_s_avals = [_stage0_aval(a) for a in k0_stopped]
        seg0_s_aval = _stage0_aval(d_seg) if d_seg is not None else None
        pos0_s_aval = _stage0_aval(d_pos) if d_pos is not None else None

        def _capture_stage_w_ops(p_s_arg, x_s_arg, st_s_arg, k_s_arg, seg_s_arg, pos_s_arg):
          p_state = pipeline_utils.unflatten_nnx_state(p_s_arg, param_treedef, param_is_var, param_var_types, param_meta)
          s_st = pipeline_utils.unflatten_nnx_state(st_s_arg, st_td, st_iv, st_vt, st_meta)
          k_st = pipeline_utils.unflatten_nnx_state(k_s_arg, k_td, k_iv, k_vt, k_meta)
          mod = nnx.merge(layers_graph, nnx.State.merge(p_state, s_st, k_st))
          _ = mod(x_s_arg, seg_s_arg, pos_s_arg, deterministic, model_mode)
          return tuple(cap_state.captured_rhs)

        cap_cm = (
            jax.sharding.use_abstract_mesh(self.stage_mesh.abstract_mesh) if is_explicit else contextlib.nullcontext()
        )
        try:
          with cap_cm, zbv_ops_mod.w_capture_scope() as cap_state:
            closed_cap = jax.make_jaxpr(_capture_stage_w_ops)(
                p0_s_avals, x0_s_aval, st0_s_avals, k0_s_avals, seg0_s_aval, pos0_s_aval
            )
          rhs_slice = _build_rhs_prep_from_jaxpr(closed_cap)
        except Exception:  # pylint: disable=broad-exception-caught
          rhs_slice = None
          cap_state = None

        if (  # pylint: disable=too-many-nested-blocks
            rhs_slice is not None
            and cap_state is not None
            and len(cap_state.ops) == len(slots_zero)
            and all(idx < len(p0_arrs) for idx in rhs_slice[0])
            and len(rhs_slice[0]) > 0
        ):
          cand_active_indices, rhs_prep_fn, out_param_deps, out_direct_param = rhs_slice
          tape_shmap_specs_flat = [
              P(*_pad_spec(P("stage", *sp[1:]) if (sp is not None and len(sp) >= 1) else P("stage"), leaf.ndim))
              for leaf, sp in zip(slot_avals_flat, resolved_tape_specs)
          ]
          tape_shmap_specs = slot_treedef.unflatten(tape_shmap_specs_flat)

          # Determine exact per-parameter unreduced axes from each captured op's contracted dims.
          param_unred_map: dict[int, set[str]] = {}
          specs_consistent = True
          resolved_lhs_specs: dict[int, tuple[Any, ...]] = {}
          for op_idx, (op_desc, t_spec_item) in enumerate(zip(cap_state.ops, tape_shmap_specs)):
            if op_desc["kind"] == "dot_general":
              if t_spec_item.lhs_ref is None:
                lhs_s = _pad_spec(t_spec_item.lhs, len(t_spec_item.lhs))[1:]
                resolved_lhs_specs[op_idx] = lhs_s
              else:
                lhs_s = resolved_lhs_specs[t_spec_item.lhs_ref]
              dy_s = _pad_spec(t_spec_item.dy, len(t_spec_item.dy))[1:]
              (lhs_c, _), (lhs_b, _) = op_desc["cfg"].dimension_numbers
              lhs_nc = [d for d in range(len(lhs_s)) if d not in lhs_c and d not in lhs_b]
              dy_c_dims = list(range(len(lhs_b), len(lhs_b) + len(lhs_nc)))
              if len(dy_c_dims) != len(lhs_nc):
                specs_consistent = False
                break
              for d_l, d_y in zip(lhs_nc, dy_c_dims):
                ax_l = tuple(ax for ax in mesh_axes_for_dim(lhs_s[d_l]) if self.mesh.shape.get(ax, 1) > 1)
                ax_y = tuple(ax for ax in mesh_axes_for_dim(dy_s[d_y]) if self.mesh.shape.get(ax, 1) > 1)
                if ax_l != ax_y:
                  specs_consistent = False
                  break
              if not specs_consistent:
                break
              op_unred = {ax for d in lhs_nc for ax in mesh_axes_for_dim(lhs_s[d]) if self.mesh.shape.get(ax, 1) > 1}
              rhs_i = op_desc["rhs_indices"][0]
              for p_i in out_param_deps[rhs_i]:
                if p_i in param_unred_map and param_unred_map[p_i] != op_unred:
                  specs_consistent = False
                  break
                param_unred_map[p_i] = set(op_unred)
            elif op_desc["kind"] == "moe":
              for rhs_i in op_desc["rhs_indices"]:
                for p_i in out_param_deps[rhs_i]:
                  ag_sp_i = post_ag_shardings_0[p_i].spec
                  ag_axes_i = {
                      ax for dim_a in ag_sp_i for ax in mesh_axes_for_dim(dim_a) if self.mesh.shape.get(ax, 1) > 1
                  }
                  op_unred = set(token_axes) - ag_axes_i
                  if p_i in param_unred_map and param_unred_map[p_i] != op_unred:
                    specs_consistent = False
                    break
                  param_unred_map[p_i] = op_unred
            if not specs_consistent:
              break

          if specs_consistent and all(p_i in param_unred_map for p_i in cand_active_indices):
            cand_ag_specs = [
                P(*_pad_spec(post_ag_shardings_0[p_i].spec, p0_arrs[p_i].ndim)) for p_i in cand_active_indices
            ]
            cand_pre_specs = [
                P(*_pad_spec(pre_ag_shardings_0[p_i].spec, p0_arrs[p_i].ndim)) for p_i in cand_active_indices
            ]
            can_fin_all = all(
                _can_finalize_leaf(self.mesh, p0_arrs[p_i].shape, ag_sp, pre_sp)
                for p_i, ag_sp, pre_sp in zip(cand_active_indices, cand_ag_specs, cand_pre_specs)
            )
            if can_fin_all:
              cand_param_dtypes = tuple(p0_arrs[p_i].dtype for p_i in cand_active_indices)
              cand_ops = tuple(cap_state.ops)

              dense_rhs_indices = tuple(op_d["rhs_indices"][0] for op_d in cand_ops if op_d["kind"] == "dot_general")

              def _accum_one_impl(w_in, tape_loc, w_valid_opt=None):
                """Accumulates shard-local W gradients into a single accumulator list `w_in` in place.

                When `w_valid_opt` is `None` (statically valid single-slot path, e.g., `dualpipe_v` `F(BW)`
                core and peeled final cooldown `W_1`), emits zero `HLO conditional`s and zero `jnp.where`s.
                When `w_valid_opt` is a scalar bool (dynamic single-slot path), masks only the small
                activation cotangent / MoE `group_sizes` so invalid stages contribute exact zero in place
                with zero `HLO conditional`s and zero full-accumulator `select_n`s.
                """
                p_loc_avals = tuple(jax.ShapeDtypeStruct(w_l.shape[1:], dt) for w_l, dt in zip(w_in, cand_param_dtypes))
                rhs_loc_avals = jax.eval_shape(rhs_prep_fn, p_loc_avals)
                p_loc_avals_f32 = tuple(
                    jax.ShapeDtypeStruct(
                        w_l.shape[1:],
                        jnp.float32 if jnp.issubdtype(jnp.dtype(dt), jnp.floating) else dt,
                    )
                    for w_l, dt in zip(w_in, cand_param_dtypes)
                )
                w_out = list(w_in)
                if dense_rhs_indices:
                  dense_drhs = []
                  resolved_lhs_loc: dict[int, jax.Array] = {}
                  for op_i, (op_d, t_item) in enumerate(zip(cand_ops, tape_loc)):
                    if op_d["kind"] != "dot_general":
                      continue
                    if t_item.lhs_ref is None:
                      lhs_sq = jnp.squeeze(t_item.lhs, axis=0)
                      resolved_lhs_loc[op_i] = lhs_sq
                    else:
                      lhs_sq = resolved_lhs_loc[t_item.lhs_ref]
                    dy_sq = jnp.squeeze(t_item.dy, axis=0)
                    if w_valid_opt is not None:
                      dy_sq = jnp.where(w_valid_opt, dy_sq, jnp.zeros_like(dy_sq))
                    r_i = op_d["rhs_indices"][0]
                    r_av = rhs_loc_avals[r_i]
                    dense_drhs.append(
                        zbv_ops_mod.local_dot_wgrad(op_d["cfg"], lhs_sq, dy_sq, r_av.shape, r_av.dtype, accum_f32=True)
                    )

                  def _dense_rhs_prep(p_in):
                    outs = rhs_prep_fn(p_in, preserve_f32=True)
                    return tuple(outs[i] for i in dense_rhs_indices)

                  (dp_dense,) = jax.linear_transpose(_dense_rhs_prep, p_loc_avals_f32)(tuple(dense_drhs))
                  for j, dp_l in enumerate(dp_dense):
                    if not isinstance(dp_l, jax.Array):
                      continue
                    dp_exp = jnp.expand_dims(dp_l, axis=0)
                    w_out[j] = w_out[j] + dp_exp.astype(w_out[j].dtype)

                moe_valid_s = jnp.bool_(True) if w_valid_opt is None else w_valid_opt
                for op_d, t_item in zip(cand_ops, tape_loc):
                  if op_d["kind"] != "moe":
                    continue
                  t_sq = tuple(jnp.squeeze(t, axis=0) for t in t_item)
                  r_idxs = op_d["rhs_indices"]
                  r_avs = tuple(rhs_loc_avals[r_i] for r_i in r_idxs)
                  direct_pos: list[int] | None = []
                  for r_i, r_av in zip(r_idxs, r_avs):
                    p_i = out_direct_param[r_i]
                    if p_i is None:
                      direct_pos = None
                      break
                    p_pos = cand_active_indices.index(p_i)
                    if math.prod(w_out[p_pos].shape) != math.prod(r_av.shape):
                      direct_pos = None
                      break
                    direct_pos.append(p_pos)
                  if direct_pos is not None and len(set(direct_pos)) == len(direct_pos):
                    existing_outs = tuple(jnp.reshape(w_out[p_pos], r_av.shape) for p_pos, r_av in zip(direct_pos, r_avs))
                    updated_outs = op_d["local_wgrad_fn"](t_sq, r_avs, moe_valid_s, existing_outs=existing_outs)
                    for p_pos, u_out in zip(direct_pos, updated_outs):
                      w_out[p_pos] = jnp.reshape(u_out, w_out[p_pos].shape)
                  else:
                    moe_drhs = op_d["local_wgrad_fn"](t_sq, r_avs, moe_valid_s)

                    def _moe_rhs_prep(p_in, idxs=r_idxs):
                      outs = rhs_prep_fn(p_in)
                      return tuple(outs[i] for i in idxs)

                    (dp_moe,) = jax.linear_transpose(_moe_rhs_prep, p_loc_avals)(tuple(moe_drhs))
                    for j, dp_l in enumerate(dp_moe):
                      if not isinstance(dp_l, jax.Array):
                        continue
                      dp_exp = jnp.expand_dims(dp_l, axis=0)
                      w_out[j] = w_out[j] + dp_exp.astype(w_out[j].dtype)
                return w_out

              def _accumulate_local_dp(out0, out1, tape_loc, w_valid_s, add_0, add_1, *, valid_known_true: bool = False):
                del w_valid_s
                if out1 is None:
                  out0[:] = _accum_one_impl(out0, tape_loc, w_valid_opt=None if valid_known_true else add_0)
                  return

                def _do_routed(ws):
                  return jax.lax.cond(
                      add_1,
                      lambda pair: (pair[0], _accum_one_impl(pair[1], tape_loc, w_valid_opt=None)),
                      lambda pair: (_accum_one_impl(pair[0], tape_loc, w_valid_opt=None), pair[1]),
                      ws,
                  )

                if valid_known_true:
                  res0, res1 = _do_routed((list(out0), list(out1)))
                else:
                  res0, res1 = jax.lax.cond(add_0 | add_1, _do_routed, lambda ws: ws, (list(out0), list(out1)))
                out0[:] = res0
                out1[:] = res1

              @jax.shard_map(
                  mesh=self.mesh,
                  in_specs=(cand_ag_specs, cand_ag_specs, tape_shmap_specs, P("stage"), P("stage")),
                  out_specs=(cand_ag_specs, cand_ag_specs),
                  check_vma=False,
              )
              def _cand_w_routed(w_ap0_l, w_ap1_l, tape_l, wk_l, wval_l):
                w_valid_s = jnp.squeeze(wval_l, axis=0)
                is_k1 = jnp.squeeze(wk_l, axis=0) == 1
                add_0 = w_valid_s & (~is_k1)
                add_1 = w_valid_s & is_k1
                out0 = list(w_ap0_l)
                out1 = list(w_ap1_l)
                _accumulate_local_dp(out0, out1, tape_l, w_valid_s, add_0, add_1)
                return out0, out1

              @jax.shard_map(
                  mesh=self.mesh,
                  in_specs=(cand_ag_specs, cand_ag_specs, tape_shmap_specs, P("stage"), P("stage")),
                  out_specs=(cand_ag_specs, cand_ag_specs),
                  check_vma=False,
              )
              def _cand_w_select(w_a_l, w_b_l, tape_l, to_a_l, wval_l):
                w_valid_s = jnp.squeeze(wval_l, axis=0)
                to_a = jnp.squeeze(to_a_l, axis=0)
                out_a = list(w_a_l)
                out_b = list(w_b_l)
                _accumulate_local_dp(out_a, out_b, tape_l, w_valid_s, w_valid_s & to_a, w_valid_s & (~to_a))
                return out_a, out_b

              @jax.shard_map(
                  mesh=self.mesh,
                  in_specs=(cand_ag_specs, cand_ag_specs, tape_shmap_specs, P("stage")),
                  out_specs=(cand_ag_specs, cand_ag_specs),
                  check_vma=False,
              )
              def _cand_w_select_valid(w_a_l, w_b_l, tape_l, to_a_l):
                to_a = jnp.squeeze(to_a_l, axis=0)
                out_a = list(w_a_l)
                out_b = list(w_b_l)
                _accumulate_local_dp(out_a, out_b, tape_l, jnp.bool_(True), to_a, ~to_a, valid_known_true=True)
                return out_a, out_b

              @jax.shard_map(
                  mesh=self.mesh,
                  in_specs=(cand_ag_specs, tape_shmap_specs, P("stage")),
                  out_specs=cand_ag_specs,
                  check_vma=False,
              )
              def _cand_w_slot(w_ap_l, tape_l, wval_l):
                w_valid_s = jnp.squeeze(wval_l, axis=0)
                out0 = list(w_ap_l)
                _accumulate_local_dp(out0, None, tape_l, w_valid_s, w_valid_s, None)
                return out0

              @jax.shard_map(
                  mesh=self.mesh,
                  in_specs=(cand_ag_specs, tape_shmap_specs),
                  out_specs=cand_ag_specs,
                  check_vma=False,
              )
              def _cand_w_uncond(w_ap_l, tape_l):
                out0 = list(w_ap_l)
                _accumulate_local_dp(out0, None, tape_l, jnp.bool_(True), jnp.bool_(True), None, valid_known_true=True)
                return out0

              @jax.shard_map(
                  mesh=self.mesh,
                  in_specs=(cand_ag_specs, cand_ag_specs, P("stage")),
                  out_specs=(cand_ag_specs, cand_ag_specs),
                  check_vma=False,
              )
              def _cand_swizzle_pair(w_a_l, w_b_l, pick_a_l):
                pa = jnp.squeeze(pick_a_l, axis=0)
                return (
                    [jnp.where(pa, a, b) for a, b in zip(w_a_l, w_b_l)],
                    [jnp.where(pa, b, a) for a, b in zip(w_a_l, w_b_l)],
                )

              @jax.shard_map(
                  mesh=self.mesh,
                  in_specs=(cand_pre_specs, cand_pre_specs, P("stage")),
                  out_specs=(cand_pre_specs, cand_pre_specs),
                  check_vma=False,
              )
              def _cand_unswizzle_fin(g_e_l, g_l_l, pick_e0_l):
                pe0 = jnp.squeeze(pick_e0_l, axis=0)
                return (
                    [jnp.where(pe0, ge, gl) for ge, gl in zip(g_e_l, g_l_l)],
                    [jnp.where(pe0, gl, ge) for ge, gl in zip(g_e_l, g_l_l)],
                )

              cand_unred_list = [param_unred_map[p_i] for p_i in cand_active_indices]

              @jax.shard_map(
                  mesh=self.mesh,
                  in_specs=(cand_ag_specs,),
                  out_specs=cand_pre_specs,
                  check_vma=False,
              )
              def _cand_finalize_w(w_ap_l):
                return [
                    _reduce_unred_leaf_local(self.mesh, a_l, ag_sp, pre_sp, unred_set).astype(jnp.float32)
                    for a_l, ag_sp, pre_sp, unred_set in zip(w_ap_l, cand_ag_specs, cand_pre_specs, cand_unred_list)
                ]

              cand_acc_dtypes = [jnp.float32 for _ in cand_active_indices]
              cand_w_avals = [
                  jax.ShapeDtypeStruct(
                      p0_arrs[p_i].shape,
                      dt,
                      sharding=NamedSharding(self.mesh, ag_sp) if is_explicit else None,
                  )
                  for p_i, dt, ag_sp in zip(cand_active_indices, cand_acc_dtypes, cand_ag_specs)
              ]
              cand_fin_avals = [
                  jax.ShapeDtypeStruct(
                      p0_arrs[p_i].shape,
                      jnp.float32,
                      sharding=NamedSharding(self.mesh, pre_sp) if is_explicit else None,
                  )
                  for p_i, pre_sp in zip(cand_active_indices, cand_pre_specs)
              ]
              cand_stage_i32 = jax.ShapeDtypeStruct((S,), jnp.int32, sharding=stage_idx_sharding if is_explicit else None)
              cand_stage_bool = jax.ShapeDtypeStruct(
                  (S,), jnp.bool_, sharding=stage_idx_sharding if is_explicit else None
              )
              try:
                jax.eval_shape(_cand_w_routed, cand_w_avals, cand_w_avals, slots_zero, cand_stage_i32, cand_stage_bool)
                jax.eval_shape(_cand_w_slot, cand_w_avals, slots_zero, cand_stage_bool)
                jax.eval_shape(_cand_w_uncond, cand_w_avals, slots_zero)
                jax.eval_shape(_cand_finalize_w, cand_w_avals)
                use_shard_local_w = True
                w_active_indices = cand_active_indices
                w_active_ag_shardings = [NamedSharding(self.mesh, sp) for sp in cand_ag_specs]
                w_active_acc_dtypes = cand_acc_dtypes
                _shard_local_w_routed = _cand_w_routed
                _shard_local_w_slot = _cand_w_slot
                _shard_local_w_uncond = _cand_w_uncond
                _finalize_w_grads_local = _cand_finalize_w
              except Exception:  # pylint: disable=broad-exception-caught
                use_shard_local_w = False
              if use_shard_local_w:
                try:
                  jax.eval_shape(_cand_w_select, cand_w_avals, cand_w_avals, slots_zero, cand_stage_bool, cand_stage_bool)
                  jax.eval_shape(_cand_w_select_valid, cand_w_avals, cand_w_avals, slots_zero, cand_stage_bool)
                  jax.eval_shape(_cand_swizzle_pair, cand_w_avals, cand_w_avals, cand_stage_bool)
                  jax.eval_shape(_cand_unswizzle_fin, cand_fin_avals, cand_fin_avals, cand_stage_bool)
                  _shard_local_w_select = _cand_w_select
                  _shard_local_w_select_valid = _cand_w_select_valid
                  _shard_local_w_swizzle = _cand_swizzle_pair
                  _shard_local_w_unswizzle_fin = _cand_unswizzle_fin
                except Exception:  # pylint: disable=broad-exception-caught
                  _shard_local_w_select = None
                  _shard_local_w_select_valid = None
                  _shard_local_w_swizzle = None
                  _shard_local_w_unswizzle_fin = None

      b_active_indices = (
          tuple(i for i, is_z in enumerate(b_param_zero_flags) if not is_z)
          if use_shard_local_w
          else tuple(range(len(p0_arrs)))
      )

      # 5. Initialize tail accumulators & optional shard-local tail VJP (`do_tail_ag_once=True`).
      _, tail_met_avals = jax.eval_shape(
          _run_tail_fn,
          recv_f_init,
          tail_params,
          tail_rest,
          jax.tree.map(lambda b: b[0], tail_batch_mb),
          jnp.int32(0),
      )
      tail_met_init = jax.tree.map(lambda a: jnp.zeros(a.shape, dtype=jnp.float32), tail_met_avals)
      stage_iota = jax.lax.broadcasted_iota("int32", recv_f_init.shape, 0)

      rows_axes = tuple(
          ax
          for ax in (list(mesh_axes_for_dim(rows_spec[0])) + list(mesh_axes_for_dim(rows_spec[1])))
          if self.mesh.shape.get(ax, 1) > 1
      )
      rows_embed_sharded = any(self.mesh.shape.get(ax, 1) > 1 for ax in mesh_axes_for_dim(rows_spec[-1]))
      use_shard_local_tail = False
      _tail_vjp_local_fn = None
      _finalize_tail_local_fn = None
      tail_ag_specs_padded = [
          P(*_pad_spec(shd.spec if shd is not None else None, tp.ndim))
          for tp, shd in zip(tail_params, tail_post_ag_shardings)
      ]
      tail_pre_specs_padded = [
          P(*_pad_spec(shd.spec if shd is not None else None, tp.ndim))
          for tp, shd in zip(tail_params, tail_pre_ag_shardings)
      ]
      tail_acc_dtypes = [jnp.float32 for _ in tail_params]

      if (
          do_tail_ag_once
          and not rows_embed_sharded
          and (deterministic or not tail_rest)
          and all(
              _can_finalize_leaf(self.mesh, tp.shape, ag_sp, pre_sp)
              for tp, ag_sp, pre_sp in zip(tail_params, tail_ag_specs_padded, tail_pre_specs_padded)
          )
      ):
        sample_batch_m = jax.tree.map(lambda b: b[0], tail_batch_mb)
        b_rows_specs = batch_rows_specs_fn(sample_batch_m)
        t_met_p_specs = jax.tree.map(lambda _: P(), tail_met_init)
        t_rest_p_specs = [P() for _ in tail_rest]

        @jax.shard_map(
            mesh=self.mesh,
            in_specs=(
                rows_spec,
                b_rows_specs,
                tail_ag_specs_padded,
                t_rest_p_specs,
                P(),
                P(),
                P(),
                tail_ag_specs_padded,
                P(),
                t_met_p_specs,
            ),
            out_specs=(rows_spec, tail_ag_specs_padded, P(), t_met_p_specs),
            check_vma=False,
        )
        def _cand_tail_vjp_local(
            y_rows_l, batch_r_l, tp_l, t_rest_l, m_idx_l, scale_ct_l, t_val_f_l, atail_l, loss_l, t_met_l
        ):
          def _local_tail_fwd(y_r, tp_in):
            with zbv_ops_mod.shard_local_scope():
              t_p_state = pipeline_utils.unflatten_nnx_state(tp_in, tail_p_td, tail_p_iv, tail_p_vt, tail_p_meta)
              t_r_state = pipeline_utils.unflatten_nnx_state(t_rest_l, tail_r_td, tail_r_iv, tail_r_vt, tail_r_meta)
              t_r_folded = pipeline_utils.advance_rng_state(t_r_state, m_idx_l)
              tail_mod = nnx.merge(tail_graph, t_p_state, t_r_folded)
              out = tail_mod(y_r, batch_r_l)
              if isinstance(out, tuple) and len(out) == 2:
                loss_mb_l, met_mb_l = out
              else:
                loss_mb_l, met_mb_l = out, {}
              loss_mb_l = jnp.asarray(loss_mb_l, dtype=jnp.float32)
              met_mb_l = jax.tree.map(lambda v: jax.lax.stop_gradient(jnp.asarray(v, dtype=jnp.float32)), dict(met_mb_l))
              return loss_mb_l, met_mb_l

          l_mb_l, t_vjp_l, tm_mb_l = jax.vjp(_local_tail_fwd, y_rows_l, tp_l, has_aux=True)
          dy_rows_l, d_tp_l = t_vjp_l(scale_ct_l)
          atail_new = [a + d.astype(a.dtype) for a, d in zip(atail_l, d_tp_l)]
          loss_new = loss_l + scale_ct_l * l_mb_l
          t_met_new = jax.tree.map(lambda a, v: a + v * t_val_f_l, t_met_l, tm_mb_l)
          return dy_rows_l, atail_new, loss_new, t_met_new

        @jax.shard_map(
            mesh=self.mesh,
            in_specs=(tail_ag_specs_padded, P(), t_met_p_specs),
            out_specs=(tail_pre_specs_padded, P(), t_met_p_specs),
            check_vma=False,
        )
        def _cand_finalize_tail_local(atail_l, loss_l, t_met_l):
          fin_tp = [
              _reduce_unred_leaf_local(self.mesh, a_l, ag_sp, pre_sp, set(rows_axes)).astype(jnp.float32)
              for a_l, ag_sp, pre_sp in zip(atail_l, tail_ag_specs_padded, tail_pre_specs_padded)
          ]
          if rows_axes:
            ax_arg = rows_axes if len(rows_axes) > 1 else rows_axes[0]
            fin_l = jax.lax.psum(loss_l, axis_name=ax_arg)
            fin_tm = jax.tree.map(lambda v: jax.lax.psum(v, axis_name=ax_arg), t_met_l)
          else:
            fin_l, fin_tm = loss_l, t_met_l
          return fin_tp, fin_l, fin_tm

        try:
          is_exp_t = self.config.shard_mode == ShardMode.EXPLICIT
          sample_y_rows = jax.eval_shape(scatter_stage0_to_rows, recv_f_init)
          sample_b_rows = jax.eval_shape(permute_batch_to_rows, sample_batch_m)
          sample_atail_avals = [
              jax.ShapeDtypeStruct(tp.shape, dt, sharding=NamedSharding(self.mesh, ag_sp) if is_exp_t else None)
              for tp, dt, ag_sp in zip(tail_params, tail_acc_dtypes, tail_ag_specs_padded)
          ]
          sc_f32 = jax.ShapeDtypeStruct((), jnp.float32, sharding=NamedSharding(self.mesh, P()) if is_exp_t else None)
          sc_i32 = jax.ShapeDtypeStruct((), jnp.int32, sharding=NamedSharding(self.mesh, P()) if is_exp_t else None)
          jax.eval_shape(
              _cand_tail_vjp_local,
              sample_y_rows,
              sample_b_rows,
              tail_params,
              tail_rest,
              sc_i32,
              sc_f32,
              sc_f32,
              sample_atail_avals,
              sc_f32,
              tail_met_init,
          )
          jax.eval_shape(_cand_finalize_tail_local, sample_atail_avals, sc_f32, tail_met_init)
          use_shard_local_tail = True
          _tail_vjp_local_fn = _cand_tail_vjp_local
          _finalize_tail_local_fn = _cand_finalize_tail_local
        except Exception:  # pylint: disable=broad-exception-caught
          use_shard_local_tail = False

      if use_shard_local_tail:
        acc_tail_init = [
            self._maybe_shard_with_name(jnp.zeros_like(tp, dtype=dt), NamedSharding(self.mesh, ag_sp))
            for tp, dt, ag_sp in zip(tail_params, tail_acc_dtypes, tail_ag_specs_padded)
        ]
      else:
        acc_tail_init = [
            self._maybe_shard_with_name(jnp.zeros_like(tp, dtype=jnp.float32), t_shd)
            if t_shd is not None
            else jnp.zeros_like(tp, dtype=jnp.float32)
            for tp, t_shd in zip(tail_params, tail_pre_ag_shardings)
        ]

      def _run_tail_step(y_src, m_tail, tail_valid_bool, atail_in, loss_in, t_met_in):
        with jax.named_scope("zbv_tail"):
          t_val_f = tail_valid_bool.astype(jnp.float32)
          scale_ct = (loss_scale * t_val_f).astype(jnp.float32)
          batch_m = jax.tree.map(lambda b: b[m_tail], tail_batch_mb)
          if use_shard_local_tail:
            assert _tail_vjp_local_fn is not None
            y_rows = scatter_stage0_to_rows(y_src)
            batch_rows = permute_batch_to_rows(batch_m)
            dy_rows, atail_out, loss_out, t_met_out = _tail_vjp_local_fn(
                y_rows, batch_rows, tail_params, tail_rest, m_tail, scale_ct, t_val_f, atail_in, loss_in, t_met_in
            )
            dy_tail_out = self._maybe_shard_with_logical(gather_rows_to_stage0(dy_rows), stages_logical)
            return dy_tail_out, atail_out, loss_out, t_met_out

          l_mb, tail_vjp, tm_mb = jax.vjp(
              lambda y_t, tp_t: _run_tail_fn(y_t, tp_t, tail_rest, batch_m, m_tail),
              y_src,
              tail_params,
              has_aux=True,
          )
          dy_tail_new, d_tp_mb = tail_vjp(scale_ct)
          dy_tail_out = self._maybe_shard_with_logical(dy_tail_new, stages_logical)
          loss_out = loss_in + scale_ct * l_mb
          t_met_out = jax.tree.map(lambda a, v: a + v * t_val_f, t_met_in, tm_mb)
          atail_out = [
              self._maybe_shard_with_name(a + d.astype(jnp.float32), t_shd)
              if t_shd is not None
              else (a + d.astype(jnp.float32))
              for a, d, t_shd in zip(atail_in, d_tp_mb, tail_pre_ag_shardings)
          ]
          return dy_tail_out, atail_out, loss_out, t_met_out

      def _add_masked_b_grads_active(b_acc_list, dp_list, b_valid_t):
        out = []
        for acc_leaf, p_i in zip(b_acc_list, b_active_indices):
          if (not use_shard_local_w) and use_split_bw and b_param_zero_flags[p_i]:
            out.append(acc_leaf)
          else:
            dp_leaf = dp_list[p_i]
            mask = jnp.reshape(b_valid_t, (S,) + (1,) * (acc_leaf.ndim - 1))
            z = jnp.zeros_like(dp_leaf)
            out.append(acc_leaf + jnp.where(mask, dp_leaf, z).astype(jnp.float32))
        return out

      def _add_routed_w_grads(acc0_list, acc1_list, dw_list, w_k_t, w_val_t):
        out0, out1 = [], []
        for a0, a1, dw in zip(acc0_list, acc1_list, dw_list):
          is_k1 = jnp.reshape(w_k_t == 1, (S,) + (1,) * (a0.ndim - 1))
          w_ok = jnp.reshape(w_val_t, (S,) + (1,) * (a0.ndim - 1))
          z = jnp.zeros_like(dw)
          out0.append(a0 + jnp.where(w_ok & (~is_k1), dw, z).astype(jnp.float32))
          out1.append(a1 + jnp.where(w_ok & is_k1, dw, z).astype(jnp.float32))
        return out0, out1

      def _shard_local_w_pop(
          acc0,
          acc1,
          fifo_in,
          fr_t,
          wk_t,
          wval_t,
          to0_t=None,
          late_only: bool = False,
          any_valid: bool = True,
          all_valid: bool = False,
      ):
        """Pops one FIFO tape and accumulates shard-local W grads into `(acc0, acc1)`."""
        if not any_valid:
          return acc0, acc1
        tape = _fifo_read(fifo_in, fr_t)
        if late_only:
          if all_valid and _shard_local_w_uncond is not None:
            return acc0, _shard_local_w_uncond(acc1, tape)
          assert _shard_local_w_slot is not None
          return acc0, _shard_local_w_slot(acc1, tape, wval_t)
        if to0_t is not None:
          if all_valid and _shard_local_w_select_valid is not None:
            return _shard_local_w_select_valid(acc0, acc1, tape, to0_t)
          assert _shard_local_w_select is not None
          return _shard_local_w_select(acc0, acc1, tape, to0_t, wval_t)
        assert _shard_local_w_routed is not None
        return _shard_local_w_routed(acc0, acc1, tape, wk_t, wval_t)

      # 5b. Early/late shard-local W accumulators for cooldown `psum_scatter` overlap.
      #     For `dualpipe_v` (which has a fused `F(BW)` core), keep `(P0, P1)` accumulators through
      #     `zbv_fbw_core` so fused `(BW)` writes directly into `acc_P[1 - p]` with ZERO `HLO conditional`
      #     barriers, then swizzle `(P0, P1) -> (early, late)` once right before the final cooldown phase.
      #     For `zb_v` (pure FIFO `W` pops), accumulate directly in `(early, late)` from the start.
      use_el_acc = False
      early_slot = np.zeros((S,), dtype=np.int32)
      has_any_fused_phase = any(
          ph.composition[0].b_mode == "fused" or ph.composition[1].b_mode == "fused" for ph in active_phases
      )
      can_peel_last_phase = bool(
          active_phases
          and active_phases[-1].length >= 2
          and active_phases[-1].composition[0].b_mode != "fused"
          and active_phases[-1].composition[1].b_mode != "fused"
      )
      if (
          use_shard_local_w
          and use_split_bw
          and can_peel_last_phase
          and _shard_local_w_select is not None
          and _shard_local_w_unswizzle_fin is not None
          and (not has_any_fused_phase or _shard_local_w_swizzle is not None)
      ):
        last_phase = active_phases[-1]
        last_write = np.full((S, 2), -1, dtype=np.int64)
        s_arange = np.arange(S)
        for ph_e in active_phases:
          for j_e in range(ph_e.start_macro, ph_e.start_macro + ph_e.length):
            for p_e, op_e in enumerate(ph_e.composition):
              t_e = 2 * j_e + p_e
              if op_e.has_w_pop:
                wv_t = np.asarray(vsched.w_valid[t_e], dtype=bool)
                wk_t = np.asarray(vsched.w_k[t_e], dtype=np.int64)
                last_write[s_arange[wv_t], wk_t[wv_t]] = t_e
              if op_e.b_mode == "fused":
                bv_t = np.asarray(vsched.b_valid[t_e], dtype=bool)
                last_write[s_arange[bv_t], 1 - p_e] = t_e
        early_slot = np.argmin(last_write, axis=1).astype(np.int32)
        last_macro_t0 = 2 * (last_phase.start_macro + last_phase.length - 1)
        early_done = max(int(last_write[s_e, early_slot[s_e]]) for s_e in range(S))
        use_el_acc = bool(early_done < last_macro_t0)
      early_is_0_sharded = (
          self._maybe_shard_with_name(jnp.asarray(early_slot == 0, dtype=jnp.bool_), stage_idx_sharding)
          if use_el_acc
          else None
      )
      el_swizzled = bool(use_el_acc and not has_any_fused_phase)
      w_early_fin_list = None

      # 6. Execute each consolidated schedule phase as one 2-tick `(even_tick, odd_tick)` `lax.scan`.
      #    `(rf_even, rb_even)` are carried pre-permuted so `F_0 || B_0` and `F_1 || B_1` start
      #    simultaneously with ONE fused `ppermute_pair([y, dx], pi_p)` per sub-tick.
      base_carry = (
          in_stream,
          din_stream,
          recv_f_init,
          rb_even_init,
          dy_tail_init,
          ring_init,
          None,
          acc_tail_init,
          jnp.zeros((), dtype=jnp.float32),
          tail_met_init,
          acc_m0,
          acc_m1,
      )
      b_ap0_carry: list[jax.Array] = []
      b_ap1_carry: list[jax.Array] = []
      w_ap0_carry: list[jax.Array] = []
      w_ap1_carry: list[jax.Array] = []
      ap_active = False

      tbl_sharding = NamedSharding(self.mesh, P(None, "stage"))
      vec_sharding = NamedSharding(self.mesh, P(None))

      for ph_idx, phase in enumerate(active_phases):
        m_start = phase.start_macro
        m_end = m_start + phase.length
        t_even = slice(2 * m_start, 2 * m_end, 2)
        t_odd = slice(2 * m_start + 1, 2 * m_end, 2)
        m_slice = slice(m_start, m_end)

        op_0, op_1 = phase.composition
        phase_uses_fifo = (op_0.b_mode == "split") or (op_1.b_mode == "split") or op_0.has_w_pop or op_1.has_w_pop
        phase_has_in = bool(np.any(vsched.input_valid[m_slice]))
        phase_has_din = bool(np.any(vsched.dinput_valid[m_slice]))
        future_has_fb = any(
            (
                rem.composition[0].has_f
                or rem.composition[1].has_f
                or rem.composition[0].b_mode != "none"
                or rem.composition[1].b_mode != "none"
            )
            for rem in active_phases[ph_idx + 1 :]
        )
        future_has_in = any(
            bool(np.any(vsched.input_valid[rem.start_macro : rem.start_macro + rem.length]))
            for rem in active_phases[ph_idx + 1 :]
        )
        next_uses_fifo = (ph_idx + 1 < len(active_phases)) and (
            active_phases[ph_idx + 1].composition[0].b_mode == "split"
            or active_phases[ph_idx + 1].composition[1].b_mode == "split"
            or active_phases[ph_idx + 1].composition[0].has_w_pop
            or active_phases[ph_idx + 1].composition[1].has_w_pop
        )

        if phase_uses_fifo and base_carry[6] is None:
          bc_list = list(base_carry)
          bc_list[6] = fifo_init
          base_carry = tuple(bc_list)

        phase_has_bw = (op_0.b_mode != "none") or (op_1.b_mode != "none") or op_0.has_w_pop or op_1.has_w_pop
        if phase_has_bw and not ap_active:
          b_ap0_carry = [
              self._maybe_shard_with_name(jnp.zeros_like(p0_arrs[p_i], dtype=jnp.float32), pre_ag_shardings_0[p_i])
              if pre_ag_shardings_0[p_i] is not None
              else jnp.zeros_like(p0_arrs[p_i], dtype=jnp.float32)
              for p_i in b_active_indices
          ]
          b_ap1_carry = [
              self._maybe_shard_with_name(jnp.zeros_like(p1_arrs[p_i], dtype=jnp.float32), pre_ag_shardings_0[p_i])
              if pre_ag_shardings_0[p_i] is not None
              else jnp.zeros_like(p1_arrs[p_i], dtype=jnp.float32)
              for p_i in b_active_indices
          ]
          if use_shard_local_w:
            w_ap0_carry = [
                self._maybe_shard_with_name(jnp.zeros_like(p0_arrs[p_i], dtype=dt), ag_shd)
                for p_i, dt, ag_shd in zip(w_active_indices, w_active_acc_dtypes, w_active_ag_shardings)
            ]
            w_ap1_carry = [
                self._maybe_shard_with_name(jnp.zeros_like(p1_arrs[p_i], dtype=dt), ag_shd)
                for p_i, dt, ag_shd in zip(w_active_indices, w_active_acc_dtypes, w_active_ag_shardings)
            ]
          ap_active = True
        if use_el_acc and not el_swizzled and ap_active and ph_idx == len(active_phases) - 1:
          assert _shard_local_w_swizzle is not None and early_is_0_sharded is not None
          w_sw0, w_sw1 = _shard_local_w_swizzle(w_ap0_carry, w_ap1_carry, early_is_0_sharded)
          w_ap0_carry = list(w_sw0)
          w_ap1_carry = list(w_sw1)
          el_swizzled = True
        scope_name = _phase_scope_name(phase, vsched.schedule)

        phase_xs = {
            "j": self._maybe_shard_with_name(jnp.arange(m_start, m_end, dtype=jnp.int32), vec_sharding),
            "in_valid": self._maybe_shard_with_name(jnp.asarray(vsched.input_valid[m_slice]), vec_sharding),
            "din_mb": self._maybe_shard_with_name(jnp.asarray(vsched.dinput_mb[m_slice]), vec_sharding),
            "din_valid": self._maybe_shard_with_name(jnp.asarray(vsched.dinput_valid[m_slice]), vec_sharding),
            "tail_mb": self._maybe_shard_with_name(jnp.asarray(vsched.tail_mb[m_slice]), vec_sharding),
            "tail_valid": self._maybe_shard_with_name(jnp.asarray(vsched.tail_valid[m_slice]), vec_sharding),
            "f_mb_0": self._maybe_shard_with_name(jnp.asarray(vsched.f_mb[t_even]), tbl_sharding),
            "f_val_0": self._maybe_shard_with_name(jnp.asarray(vsched.f_valid[t_even]), tbl_sharding),
            "f_ring_0": self._maybe_shard_with_name(jnp.asarray(vsched.f_ring[t_even]), tbl_sharding),
            "b_mb_0": self._maybe_shard_with_name(jnp.asarray(vsched.b_mb[t_even]), tbl_sharding),
            "b_val_0": self._maybe_shard_with_name(jnp.asarray(vsched.b_valid[t_even]), tbl_sharding),
            "b_ring_0": self._maybe_shard_with_name(jnp.asarray(vsched.b_ring[t_even]), tbl_sharding),
            "fw_0": self._maybe_shard_with_name(jnp.asarray(fw_compact[t_even]), tbl_sharding),
            "fr_0": self._maybe_shard_with_name(jnp.asarray(fr_compact[t_even]), tbl_sharding),
            "wk_0": self._maybe_shard_with_name(jnp.asarray(vsched.w_k[t_even]), tbl_sharding),
            "w_val_0": self._maybe_shard_with_name(jnp.asarray(vsched.w_valid[t_even]), tbl_sharding),
            "f_mb_1": self._maybe_shard_with_name(jnp.asarray(vsched.f_mb[t_odd]), tbl_sharding),
            "f_val_1": self._maybe_shard_with_name(jnp.asarray(vsched.f_valid[t_odd]), tbl_sharding),
            "f_ring_1": self._maybe_shard_with_name(jnp.asarray(vsched.f_ring[t_odd]), tbl_sharding),
            "b_mb_1": self._maybe_shard_with_name(jnp.asarray(vsched.b_mb[t_odd]), tbl_sharding),
            "b_val_1": self._maybe_shard_with_name(jnp.asarray(vsched.b_valid[t_odd]), tbl_sharding),
            "b_ring_1": self._maybe_shard_with_name(jnp.asarray(vsched.b_ring[t_odd]), tbl_sharding),
            "fw_1": self._maybe_shard_with_name(jnp.asarray(fw_compact[t_odd]), tbl_sharding),
            "fr_1": self._maybe_shard_with_name(jnp.asarray(fr_compact[t_odd]), tbl_sharding),
            "wk_1": self._maybe_shard_with_name(jnp.asarray(vsched.w_k[t_odd]), tbl_sharding),
            "w_val_1": self._maybe_shard_with_name(jnp.asarray(vsched.w_valid[t_odd]), tbl_sharding),
        }
        if el_swizzled:
          phase_xs["w_toE_0"] = self._maybe_shard_with_name(
              jnp.asarray(vsched.w_k[t_even] == early_slot[None, :]), tbl_sharding
          )
          phase_xs["w_toE_1"] = self._maybe_shard_with_name(
              jnp.asarray(vsched.w_k[t_odd] == early_slot[None, :]), tbl_sharding
          )

        def _make_phase_body(
            op0: _LocalTickOp,
            op1: _LocalTickOp,
            has_in: bool,
            has_din: bool,
            *,
            b0_all_valid: bool = False,
            b1_all_valid: bool = False,
            w0_any_valid: bool = True,
            w0_all_valid: bool = False,
            w1_any_valid: bool = True,
            w1_all_valid: bool = False,
            use_el_pop: bool = False,
            el_late_only: bool = False,
            early_rs_buckets: tuple[list[jax.Array], list[jax.Array]] | None = None,
        ):
          def _phase_body(c, xs):
            (
                in_str,
                din_str,
                rf_even,
                rb_even,
                dy_tail_c,
                ring_b,
                fifo_b,
                atail,
                loss_c,
                t_met_c,
                m0_c,
                m1_c,
                b_ap0,
                b_ap1,
                w_ap0,
                w_ap1,
            ) = c

            # ================================================================
            # Sub-tick 0 (even): F uses slot 0, B uses slot 1, perm = pi_0
            # ================================================================
            has_b0 = op0.b_mode != "none"
            # Read `ring` for `B_0` BEFORE `F_0` writes `ring` (`f_ring != b_ring` always),
            # keeping `F_0` and `B_0` 100% independent in HLO so both start immediately!
            b0_ring_entry = _ring_read(ring_b, xs["b_ring_0"]) if has_b0 else None

            if op0.has_f:
              with jax.named_scope("zbv_subtick_0_f"):
                if has_in:
                  in_slice, in_str = pop_in_stream(in_str, xs["j"] % K_mb)
                  x0 = jnp.where((stage_iota == 0) & xs["in_valid"], in_slice, rf_even)
                else:
                  x0 = rf_even
                x0 = self._maybe_shard_with_logical(x0, stages_logical)
                seg_f0 = self.vmap_gather(segment_ids, xs["f_mb_0"], 0) if segment_ids is not None else None
                pos_f0 = self.vmap_gather(positions, xs["f_mb_0"], 0) if positions is not None else None
                y0, f0_ring_entry, sown0 = _run_f(p0_arrs, st0_arrs, k0_arrs, xs["f_mb_0"], x0, seg_f0, pos_f0)
                if m0_c:
                  m0_c = pipeline_utils.update_v_sown_accumulator(m0_c, sown0, sown_td, xs["f_val_0"])
            else:
              y0 = None
              f0_ring_entry = None

            if has_b0:
              with jax.named_scope("zbv_subtick_0_b"):
                dy0_raw = jnp.where(stage_iota == 0, dy_tail_c, rb_even)
                b0_mask = jnp.reshape(xs["b_val_0"], (S,) + (1,) * (dy0_raw.ndim - 1))
                dy0 = jnp.where(b0_mask, dy0_raw, jnp.zeros_like(dy0_raw))
                lb0 = lb_loss_scale * xs["b_val_0"].astype(jnp.float32)
                seg_b0 = self.vmap_gather(segment_ids, xs["b_mb_0"], 0) if segment_ids is not None else None
                pos_b0 = self.vmap_gather(positions, xs["b_mb_0"], 0) if positions is not None else None
                dx0, dp0_b, b0_tape = _run_b(
                    p1_arrs, st1_arrs, k1_arrs, xs["b_mb_0"], b0_ring_entry, seg_b0, pos_b0, dy0, lb0
                )
                b_ap1 = _add_masked_b_grads_active(b_ap1, dp0_b, xs["b_val_0"])
                if early_rs_buckets is not None and early_rs_buckets[0]:
                  dx0, early_rs_buckets[0][:] = jax.lax.optimization_barrier((dx0, list(early_rs_buckets[0])))
            else:
              dx0 = None
              b0_tape = None

            # Fuse `ppermute(y0, pi_0)` and `ppermute(dx0, pi_0)` into ONE collective-permute!
            if op0.has_f and has_b0:
              rf_odd, rb_odd = ppermute_pair(y0, dx0, vsched.pi_0)
            elif op0.has_f:
              rf_odd = ppermute_stage(y0, vsched.pi_0)
              rb_odd = rb_even
            elif has_b0:
              rf_odd = rf_even
              rb_odd = ppermute_stage(dx0, vsched.pi_0)
            else:
              rf_odd, rb_odd = rf_even, rb_even

            if has_b0:
              if op0.b_mode == "split":
                fifo_b = _fifo_write(fifo_b, xs["fw_0"], b0_tape, xs["b_val_0"])
              elif op0.b_mode == "fused":
                with jax.named_scope("zbv_subtick_0_w"):
                  if use_shard_local_w:
                    if b0_all_valid and _shard_local_w_uncond is not None:
                      w_ap1 = _shard_local_w_uncond(w_ap1, b0_tape)
                    else:
                      assert _shard_local_w_slot is not None
                      w_ap1 = _shard_local_w_slot(w_ap1, b0_tape, xs["b_val_0"])
                  else:
                    dw0_fresh = _run_w(b0_tape)
                    b_ap1 = [
                        a
                        + jnp.where(jnp.reshape(xs["b_val_0"], (S,) + (1,) * (a.ndim - 1)), d, jnp.zeros_like(d)).astype(
                            jnp.float32
                        )
                        for a, d in zip(b_ap1, dw0_fresh)
                    ]

            if op0.has_w_pop:
              with jax.named_scope("zbv_subtick_0_w"):
                if use_shard_local_w:
                  w_ap0, w_ap1 = _shard_local_w_pop(
                      w_ap0,
                      w_ap1,
                      fifo_b,
                      xs["fr_0"],
                      xs["wk_0"],
                      xs["w_val_0"],
                      to0_t=xs["w_toE_0"] if use_el_pop else None,
                      late_only=el_late_only,
                      any_valid=w0_any_valid,
                      all_valid=w0_all_valid,
                  )
                else:
                  w0_pop_tape = _fifo_read(fifo_b, xs["fr_0"])
                  dw0_pop = _run_w(w0_pop_tape)
                  b_ap0, b_ap1 = _add_routed_w_grads(b_ap0, b_ap1, dw0_pop, xs["wk_0"], xs["w_val_0"])

            if op0.has_f:
              ring_b = _ring_write(ring_b, xs["f_ring_0"], f0_ring_entry)

            # ================================================================
            # Sub-tick 1 (odd): F uses slot 1, B uses slot 0, perm = pi_1
            # ================================================================
            has_b1 = op1.b_mode != "none"
            b1_ring_entry = _ring_read(ring_b, xs["b_ring_1"]) if has_b1 else None

            if op1.has_f:
              with jax.named_scope("zbv_subtick_1_f"):
                x1 = self._maybe_shard_with_logical(rf_odd, stages_logical)
                seg_f1 = self.vmap_gather(segment_ids, xs["f_mb_1"], 0) if segment_ids is not None else None
                pos_f1 = self.vmap_gather(positions, xs["f_mb_1"], 0) if positions is not None else None
                y1, f1_ring_entry, sown1 = _run_f(p1_arrs, st1_arrs, k1_arrs, xs["f_mb_1"], x1, seg_f1, pos_f1)
                if m1_c:
                  m1_c = pipeline_utils.update_v_sown_accumulator(m1_c, sown1, sown_td, xs["f_val_1"])
            else:
              y1 = rf_odd
              f1_ring_entry = None

            if has_b1:
              with jax.named_scope("zbv_subtick_1_b"):
                b1_mask = jnp.reshape(xs["b_val_1"], (S,) + (1,) * (rb_odd.ndim - 1))
                dy1 = jnp.where(b1_mask, rb_odd, jnp.zeros_like(rb_odd))
                lb1 = lb_loss_scale * xs["b_val_1"].astype(jnp.float32)
                seg_b1 = self.vmap_gather(segment_ids, xs["b_mb_1"], 0) if segment_ids is not None else None
                pos_b1 = self.vmap_gather(positions, xs["b_mb_1"], 0) if positions is not None else None
                dx1, dp1_b, b1_tape = _run_b(
                    p0_arrs, st0_arrs, k0_arrs, xs["b_mb_1"], b1_ring_entry, seg_b1, pos_b1, dy1, lb1
                )
                b_ap0 = _add_masked_b_grads_active(b_ap0, dp1_b, xs["b_val_1"])
                if early_rs_buckets is not None and early_rs_buckets[1]:
                  dx1, early_rs_buckets[1][:] = jax.lax.optimization_barrier((dx1, list(early_rs_buckets[1])))
                if has_din:
                  din_str = push_stage0_stream(din_str, dx1, xs["din_mb"] % K_mb, xs["din_valid"])
            else:
              dx1 = None
              b1_tape = None

            # Fuse `ppermute(y1, pi_1)` and `ppermute(dx1, pi_1)` into ONE collective-permute
            # right after `F_1 || B_1` so it hides completely behind `W_1` + `tail`!
            if op1.has_f and has_b1:
              rf_next_even, rb_next_even = ppermute_pair(y1, dx1, vsched.pi_1)
            elif op1.has_f:
              rf_next_even = ppermute_stage(y1, vsched.pi_1)
              rb_next_even = rb_odd
            elif has_b1:
              rf_next_even = rf_odd
              rb_next_even = ppermute_stage(dx1, vsched.pi_1)
            else:
              rf_next_even, rb_next_even = rf_odd, rb_odd

            if has_b1:
              if op1.b_mode == "split":
                fifo_b = _fifo_write(fifo_b, xs["fw_1"], b1_tape, xs["b_val_1"])
              elif op1.b_mode == "fused":
                with jax.named_scope("zbv_subtick_1_w"):
                  if use_shard_local_w:
                    if b1_all_valid and _shard_local_w_uncond is not None:
                      w_ap0 = _shard_local_w_uncond(w_ap0, b1_tape)
                    else:
                      assert _shard_local_w_slot is not None
                      w_ap0 = _shard_local_w_slot(w_ap0, b1_tape, xs["b_val_1"])
                  else:
                    dw1_fresh = _run_w(b1_tape)
                    b_ap0 = [
                        a
                        + jnp.where(jnp.reshape(xs["b_val_1"], (S,) + (1,) * (a.ndim - 1)), d, jnp.zeros_like(d)).astype(
                            jnp.float32
                        )
                        for a, d in zip(b_ap0, dw1_fresh)
                    ]

            if op1.has_w_pop:
              with jax.named_scope("zbv_subtick_1_w"):
                if use_shard_local_w:
                  w_ap0, w_ap1 = _shard_local_w_pop(
                      w_ap0,
                      w_ap1,
                      fifo_b,
                      xs["fr_1"],
                      xs["wk_1"],
                      xs["w_val_1"],
                      to0_t=xs["w_toE_1"] if use_el_pop else None,
                      late_only=el_late_only,
                      any_valid=w1_any_valid,
                      all_valid=w1_all_valid,
                  )
                else:
                  w1_pop_tape = _fifo_read(fifo_b, xs["fr_1"])
                  dw1_pop = _run_w(w1_pop_tape)
                  b_ap0, b_ap1 = _add_routed_w_grads(b_ap0, b_ap1, dw1_pop, xs["wk_1"], xs["w_val_1"])

            if op1.has_f:
              ring_b = _ring_write(ring_b, xs["f_ring_1"], f1_ring_entry)

            # Token-sharded output head + cross-entropy loss (`tail`) on stage 0's `F_1` output `y1`.
            if op0.has_tail or op1.has_tail:
              dy_tail_c, atail, loss_c, t_met_c = _run_tail_step(
                  y1, xs["tail_mb"], xs["tail_valid"], atail, loss_c, t_met_c
              )

            if b_ap0 and not use_shard_local_w:
              b_ap0 = [
                  self._maybe_shard_with_name(g, pre_ag_shardings_0[p_i]) if pre_ag_shardings_0[p_i] is not None else g
                  for g, p_i in zip(b_ap0, b_active_indices)
              ]
              b_ap1 = [
                  self._maybe_shard_with_name(g, pre_ag_shardings_0[p_i]) if pre_ag_shardings_0[p_i] is not None else g
                  for g, p_i in zip(b_ap1, b_active_indices)
              ]

            return (
                in_str,
                din_str,
                rf_next_even,
                rb_next_even,
                dy_tail_c,
                ring_b,
                fifo_b,
                atail,
                loss_c,
                t_met_c,
                m0_c,
                m1_c,
                b_ap0,
                b_ap1,
                w_ap0,
                w_ap1,
            ), None

          return _phase_body

        peel_last = bool(use_el_acc and el_swizzled and ph_idx == len(active_phases) - 1)
        peel_first = bool(do_ag_once and ph_idx == 0 and phase.length - int(peel_last) >= 2)
        n_first = 1 if peel_first else 0
        n_scan = phase.length - n_first - (1 if peel_last else 0)

        t_ev_all = vsched.b_valid[t_even]
        t_od_all = vsched.b_valid[t_odd]
        w_ev_all = vsched.w_valid[t_even]
        w_od_all = vsched.w_valid[t_odd]

        phase_carry = (*base_carry, b_ap0_carry, b_ap1_carry, w_ap0_carry, w_ap1_carry)
        with jax.named_scope(scope_name):
          if peel_first:
            first_xs = jax.tree.map(lambda a: a[0], phase_xs)
            body_fn_first = _make_phase_body(
                op_0,
                op_1,
                phase_has_in,
                phase_has_din,
                b0_all_valid=bool(np.all(t_ev_all[0])),
                b1_all_valid=bool(np.all(t_od_all[0])),
                w0_any_valid=bool(np.any(w_ev_all[0])),
                w0_all_valid=bool(np.all(w_ev_all[0])),
                w1_any_valid=bool(np.any(w_od_all[0])),
                w1_all_valid=bool(np.all(w_od_all[0])),
                use_el_pop=el_swizzled,
            )
            phase_carry, _ = body_fn_first(phase_carry, first_xs)
          if n_scan > 0:
            s_lo, s_hi = n_first, n_first + n_scan
            body_fn = _make_phase_body(
                op_0,
                op_1,
                phase_has_in,
                phase_has_din,
                b0_all_valid=bool(np.all(t_ev_all[s_lo:s_hi])),
                b1_all_valid=bool(np.all(t_od_all[s_lo:s_hi])),
                w0_any_valid=bool(np.any(w_ev_all[s_lo:s_hi])),
                w0_all_valid=bool(np.all(w_ev_all[s_lo:s_hi])),
                w1_any_valid=bool(np.any(w_od_all[s_lo:s_hi])),
                w1_all_valid=bool(np.all(w_od_all[s_lo:s_hi])),
                use_el_pop=el_swizzled,
            )
            if self.config.scan_pipeline_iterations:
              scan_xs = (
                  jax.tree.map(lambda a, lo=s_lo, hi=s_hi: a[lo:hi], phase_xs) if (peel_first or peel_last) else phase_xs
              )
              phase_carry, _ = jax.lax.scan(body_fn, phase_carry, scan_xs, length=n_scan)
            else:
              for step_i in range(s_lo, s_hi):
                step_xs = jax.tree.map(lambda a, idx=step_i: a[idx], phase_xs)
                phase_carry, _ = body_fn(phase_carry, step_xs)
          if peel_last:
            assert _finalize_w_grads_local is not None
            w_early_raw = list(phase_carry[14])
            with jax.named_scope("zbv_grad_reduce_scatter_early"):
              w_early_fin_list = list(_finalize_w_grads_local(w_early_raw))
            bins_idx: list[list[int]] = [[], [], []]
            bin_bytes = [0, 0, 0]
            sized_pairs = sorted(
                ((w_early_raw[k].size * w_early_raw[k].dtype.itemsize, k) for k in range(len(w_early_fin_list))),
                reverse=True,
            )
            for nbytes, k in sized_pairs:
              b_min = bin_bytes.index(min(bin_bytes))
              bins_idx[b_min].append(k)
              bin_bytes[b_min] += nbytes
            b0_list = [w_early_fin_list[k] for k in bins_idx[0]]
            b1_list = [w_early_fin_list[k] for k in bins_idx[1]]
            pc_last = list(phase_carry)
            pc_last[14] = []
            last_idx = phase.length - 1
            last_xs = jax.tree.map(lambda a, idx=last_idx: a[idx], phase_xs)
            body_fn_last = _make_phase_body(
                op_0,
                op_1,
                phase_has_in,
                phase_has_din,
                b0_all_valid=bool(np.all(t_ev_all[last_idx])),
                b1_all_valid=bool(np.all(t_od_all[last_idx])),
                w0_any_valid=bool(np.any(w_ev_all[last_idx])),
                w0_all_valid=bool(np.all(w_ev_all[last_idx])),
                w1_any_valid=bool(np.any(w_od_all[last_idx])),
                w1_all_valid=bool(np.all(w_od_all[last_idx])),
                use_el_pop=True,
                el_late_only=True,
                early_rs_buckets=(b0_list, b1_list),
            )
            phase_carry, _ = body_fn_last(tuple(pc_last), last_xs)
            for k, val in zip(bins_idx[0], b0_list):
              w_early_fin_list[k] = val
            for k, val in zip(bins_idx[1], b1_list):
              w_early_fin_list[k] = val
        next_bc = list(phase_carry[:12])
        if not future_has_in:
          next_bc[0] = None
        if not future_has_fb:
          next_bc[5] = None
        if next_bc[6] is not None and not next_uses_fifo and all(cnt == 0 for cnt in fifo_live_after_phase[ph_idx]):
          # Free FIFO memory when provably empty before a non-FIFO core phase (e.g. `dualpipe_v` `F(BW)`).
          next_bc[6] = None
        base_carry = tuple(next_bc)
        b_ap0_carry = [
            self._maybe_shard_with_name(g, pre_ag_shardings_0[p_i]) if pre_ag_shardings_0[p_i] is not None else g
            for g, p_i in zip(phase_carry[12], b_active_indices)
        ]
        b_ap1_carry = [
            self._maybe_shard_with_name(g, pre_ag_shardings_0[p_i]) if pre_ag_shardings_0[p_i] is not None else g
            for g, p_i in zip(phase_carry[13], b_active_indices)
        ]
        w_ap0_carry = list(phase_carry[14])
        w_ap1_carry = list(phase_carry[15])

        # 1-shot `tail` for microbatch 0 right after the `F|F` warmup phase ends (`j = S - 1`).
        # Since `(0, 0) in pi_1`, `rf_even[stage=0]` after Phase 0 equals `y1(m=0, s=0)`.
        if m_start <= (S - 1) < m_end and not (op_0.has_tail or op_1.has_tail) and bool(vsched.tail_valid[S - 1]):
          m0_tail = jnp.asarray(vsched.tail_mb[S - 1], dtype=jnp.int32)
          t0_val = jnp.asarray(True, dtype=jnp.bool_)
          dy_tail_0, atail_0, loss_0, t_met_0 = _run_tail_step(
              base_carry[2], m0_tail, t0_val, base_carry[7], base_carry[8], base_carry[9]
          )
          bc_list = list(base_carry)
          bc_list[4] = dy_tail_0
          bc_list[7] = atail_0
          bc_list[8] = loss_0
          bc_list[9] = t_met_0
          base_carry = tuple(bc_list)

      (
          _,
          fin_din_stream,
          _,
          _,
          _,
          _,
          _,
          raw_fin_atail,
          fin_loss,
          fin_t_met,
          fin_m0,
          fin_m1,
      ) = base_carry
      if fin_din_stream is None:
        fin_din_stream = din_stream

      with jax.named_scope("zbv_grad_reduce_scatter"):
        if use_shard_local_w and ap_active:
          assert _finalize_w_grads_local is not None
          if use_el_acc and el_swizzled and w_early_fin_list is not None:
            assert _shard_local_w_unswizzle_fin is not None and early_is_0_sharded is not None
            w_late_fin_list = _finalize_w_grads_local(w_ap1_carry)
            w_fin0_list, w_fin1_list = _shard_local_w_unswizzle_fin(w_early_fin_list, w_late_fin_list, early_is_0_sharded)
          else:
            w_fin0_list = _finalize_w_grads_local(w_ap0_carry)
            w_fin1_list = _finalize_w_grads_local(w_ap1_carry)
          w_fin0_map = dict(zip(w_active_indices, w_fin0_list))
          w_fin1_map = dict(zip(w_active_indices, w_fin1_list))
          b_fin0_map = dict(zip(b_active_indices, b_ap0_carry))
          b_fin1_map = dict(zip(b_active_indices, b_ap1_carry))
          fin_ap0 = []
          fin_ap1 = []
          for p_i, (p0_leaf, p1_leaf, pre_shd) in enumerate(zip(p0_arrs, p1_arrs, pre_ag_shardings_0)):
            g0 = None
            g1 = None
            if p_i in w_fin0_map:
              g0 = w_fin0_map[p_i]
              g1 = w_fin1_map[p_i]
            if p_i in b_fin0_map:
              g0 = b_fin0_map[p_i] if g0 is None else (g0 + b_fin0_map[p_i])
              g1 = b_fin1_map[p_i] if g1 is None else (g1 + b_fin1_map[p_i])
            if g0 is None:
              g0 = jnp.zeros_like(p0_leaf, dtype=jnp.float32)
              g1 = jnp.zeros_like(p1_leaf, dtype=jnp.float32)
            fin_ap0.append(self._maybe_shard_with_name(g0, pre_shd) if pre_shd is not None else g0)
            fin_ap1.append(self._maybe_shard_with_name(g1, pre_shd) if pre_shd is not None else g1)
        elif ap_active:
          fin_ap0 = [
              self._maybe_shard_with_name(g, shd) if shd is not None else g
              for g, shd in zip(b_ap0_carry, pre_ag_shardings_0)
          ]
          fin_ap1 = [
              self._maybe_shard_with_name(g, shd) if shd is not None else g
              for g, shd in zip(b_ap1_carry, pre_ag_shardings_0)
          ]
        else:
          fin_ap0 = [
              self._maybe_shard_with_name(jnp.zeros_like(p, dtype=jnp.float32), shd)
              if shd is not None
              else jnp.zeros_like(p, dtype=jnp.float32)
              for p, shd in zip(p0_arrs, pre_ag_shardings_0)
          ]
          fin_ap1 = [
              self._maybe_shard_with_name(jnp.zeros_like(p, dtype=jnp.float32), shd)
              if shd is not None
              else jnp.zeros_like(p, dtype=jnp.float32)
              for p, shd in zip(p1_arrs, pre_ag_shardings_0)
          ]

        if use_shard_local_tail:
          assert _finalize_tail_local_fn is not None
          fin_atail_raw, fin_loss, fin_t_met = _finalize_tail_local_fn(raw_fin_atail, fin_loss, fin_t_met)
          fin_atail = [
              self._maybe_shard_with_name(g, shd) if shd is not None else g
              for g, shd in zip(fin_atail_raw, tail_pre_ag_shardings)
          ]
        else:
          fin_atail = [
              self._maybe_shard_with_name(g, shd) if shd is not None else g
              for g, shd in zip(raw_fin_atail, tail_pre_ag_shardings)
          ]

      aligned_din = reverse_stream(fin_din_stream)
      d_inputs = jnp.reshape(
          aligned_din,
          inputs_mb.shape,
          out_sharding=jax.typeof(inputs_mb).sharding if self.config.shard_mode == ShardMode.EXPLICIT else None,
      )
      d_inputs = self._maybe_shard_with_name(d_inputs, NamedSharding(self.mesh, stages_spec))

      fin_sown = (
          pipeline_utils.finalize_v_sown_accumulators(fin_m0, fin_m1, sown_zeros, sown_td, M, stop_grad=True)
          if sown_zeros
          else []
      )

      in_dtype = inputs_mb.dtype
      sown_meta_box["dtypes"] = (p0_orig_dtypes, p1_orig_dtypes, tail_orig_dtypes, in_dtype)

      residuals = (fin_ap0, fin_ap1, fin_atail, d_inputs)
      return (fin_loss, fin_t_met, fin_sown), residuals

    # ---- `custom_vjp` Backward ----
    def run_bwd(_, residuals, g_out):
      fin_ap0, fin_ap1, fin_atail, d_inputs = residuals
      p0_dtypes, p1_dtypes, tail_dtypes, in_dtype = sown_meta_box["dtypes"]
      g_loss = jnp.asarray(g_out[0], dtype=jnp.float32)

      with jax.named_scope("zbv_grad_reduce_scatter"):
        dp0 = []
        for g_leaf, dt, shd in zip(fin_ap0, p0_dtypes, pre_ag_shardings_0):
          scaled = (g_loss * g_leaf).astype(dt)
          if shd is not None:
            scaled = self._maybe_shard_with_name(scaled, shd)
          dp0.append(scaled)

        dp1 = []
        for g_leaf, dt, shd in zip(fin_ap1, p1_dtypes, pre_ag_shardings_0):
          scaled = (g_loss * g_leaf).astype(dt)
          if shd is not None:
            scaled = self._maybe_shard_with_name(scaled, shd)
          dp1.append(scaled)

        dtail = []
        for g_leaf, dt, shd in zip(fin_atail, tail_dtypes, tail_pre_ag_shardings):
          scaled = (g_loss * g_leaf).astype(dt)
          if shd is not None:
            scaled = self._maybe_shard_with_name(scaled, shd)
          dtail.append(scaled)
        din = (g_loss.astype(in_dtype) * d_inputs.astype(in_dtype)).astype(in_dtype)

      return (dp0, dp1), dtail, din, None

    return _VPipelineStaticContext(
        run_primal=run_primal,
        run_fwd=run_fwd,
        run_bwd=run_bwd,
    )
