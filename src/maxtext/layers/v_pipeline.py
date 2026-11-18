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
  from maxtext.layers.pipeline_tail import PipelineTail
except ImportError:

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
  if isinstance(tc, _LocalTickOp):
    return tc
  if hasattr(tc, "b_mode") or hasattr(tc, "has_f") or hasattr(tc, "f"):
    has_f = bool(getattr(tc, "has_f", getattr(tc, "f", getattr(tc, "F", False))))
    b_mode = _normalize_b_mode(getattr(tc, "b_mode", getattr(tc, "B_mode", "none")))
    has_w = bool(
        getattr(
            tc,
            "has_w_pop",
            getattr(tc, "w_pop", getattr(tc, "Wpop", getattr(tc, "w", False))),
        )
    )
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
      input_mb=np.asarray(getattr(raw, "input_mb", default_in_mb), dtype=np.int32),
      input_valid=np.asarray(getattr(raw, "input_valid", default_in_valid), dtype=bool),
      dinput_mb=np.asarray(getattr(raw, "dinput_mb", default_din_mb), dtype=np.int32),
      dinput_valid=np.asarray(getattr(raw, "dinput_valid", default_din_valid), dtype=bool),
      tail_mb=np.asarray(getattr(raw, "tail_mb", default_tail_mb), dtype=np.int32),
      tail_valid=np.asarray(getattr(raw, "tail_valid", default_tail_valid), dtype=bool),
  )


def _get_vjp_residual_fns():
  try:
    from maxtext.utils import vjp_residuals  # pylint: disable=import-outside-toplevel

    layout_fn = getattr(
        vjp_residuals,
        "vjp_residual_layout",
        getattr(vjp_residuals, "_vjp_residual_layout"),
    )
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
      return "zbv_fb_drain"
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
    self.config = config
    self.mesh = mesh
    self.remat_policy = remat_policy
    self._setup_pipeline_attributes()

    num_repeats = self.config.num_pipeline_repeats
    if num_repeats != 2:
      raise ValueError(f"NNXVPipeline requires num_pipeline_repeats == 2; got {num_repeats}.")

    # Align per-(k, s) initialization PRNG keys to sequential layer index `l(k, s)`
    # (`s` when `(k + s)` is even, else `2 * S - 1 - s`) so identical `init_weights_seed`
    # produces bit-identical layer `0 .. 2S - 1` initial weights across Circular R=2 and V-schedules.
    swizzle_idx = pipeline_utils.v_storage_layer_indices(self.num_stages)

    def build_swizzled_rngs():
      kwargs = {}
      rng_state = nnx.state(rngs, nnx.RngState)
      leaves, _ = jax.tree_util.tree_flatten_with_path(rng_state)
      for path, key in leaves:
        stream_name = getattr(path[0], "key", str(path[0]))
        if not jax.dtypes.issubdtype(key.dtype, jax.dtypes.prng_key):
          key = jax.random.key(key)
        flat_keys = jax.random.split(key, 2 * self.num_stages)
        kwargs[stream_name] = flat_keys[swizzle_idx]
      return nnx.Rngs(**kwargs)

    def create_stage_fn(r):
      stage = stage_factory(r)
      return nnx.split(stage, nnx.Param, ...)

    vmap_stages = nnx.vmap(
        create_stage_fn,
        in_axes=0,
        out_axes=(None, 0, 0),
        spmd_axis_name=self.spmd_axis_name,
        transform_metadata={nnx.PARTITION_NAME: "layers"},
    )
    vmap_repeats = nnx.vmap(
        vmap_stages,
        in_axes=0,
        out_axes=(None, 0, 0),
        transform_metadata={nnx.PARTITION_NAME: "circular_repeats"},
    )
    batched_rngs = build_swizzled_rngs()
    graphdef, params, rest = vmap_repeats(batched_rngs)
    self.layers = nnx.merge(graphdef, params, rest)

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

      @jax.shard_map(
          mesh=self.mesh,
          in_specs=stages_spec,
          out_specs=stages_spec,
          check_vma=False,
      )
      def _op(x):
        return jax.lax.ppermute(x, axis_name="stage", perm=perm)

      return _op(arr)

    return _ppermute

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

    # Compute `d_outer`: product of mesh axis sizes appearing BEFORE `'stage'` in `rows_spec[0]`
    # (1 when `data == 1`, or `DP` when `data > 1`), so `batch_rows` and `y_rows` pair identical sequences.
    row_dim0_axes = tuple(a for a in mesh_axes_for_dim(rows_spec[0]) if self.mesh.shape.get(a, 1) > 1)
    d_outer = 1
    for ax in row_dim0_axes:
      if ax == "stage":
        break
      d_outer *= int(self.mesh.shape[ax])

    num_stages = self.num_stages

    @jax.custom_vjp
    def scatter_stage0_to_rows(y_stages: jax.Array) -> jax.Array:
      @jax.shard_map(
          mesh=self.mesh,
          in_specs=stages_spec,
          out_specs=rows_spec,
          check_vma=False,
      )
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

    def _scatter_bwd(_, dy_rows: jax.Array):
      @jax.shard_map(
          mesh=self.mesh,
          in_specs=rows_spec,
          out_specs=stages_spec,
          check_vma=False,
      )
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

      return (_bwd_map(dy_rows),)

    scatter_stage0_to_rows.defvjp(_scatter_fwd, _scatter_bwd)

    def permute_batch_to_rows(batch_mb):
      """Permutes a `[mb, L, ...]` microbatch target/mask tree to match `scatter_stage0_to_rows`."""

      def _perm_leaf(arr):
        if arr is None or arr.ndim < 2:
          return arr
        mb_sz, seq_len = arr.shape[0], arr.shape[1]
        reshaped = jnp.reshape(
            arr,
            (d_outer, mb_sz // d_outer, num_stages, seq_len // num_stages) + arr.shape[2:],
        )
        transposed = jnp.swapaxes(reshaped, 1, 2)
        out = jnp.reshape(
            transposed,
            (num_stages * mb_sz, seq_len // num_stages) + arr.shape[2:],
        )
        row_b_spec = logical_to_mesh_axes(
            ("activation_embed_and_logits_batch", self.seq_len_axis_name) + (None,) * (out.ndim - 2),
            self.mesh,
            rules=rules,
        )
        return maybe_shard_with_name(
            out,
            NamedSharding(self.mesh, row_b_spec),
            shard_mode=self.config.shard_mode,
        )

      return jax.tree.map(_perm_leaf, batch_mb)

    return scatter_stage0_to_rows, permute_batch_to_rows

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
    recv_f_init = jnp.zeros((S,) + inputs.shape[1:], dtype=inputs.dtype)
    recv_f_init = self._maybe_shard_with_logical(recv_f_init, stages_logical)

    st0_arrs, st_treedef, st_is_var, st_var_types, st_meta = pipeline_utils.flatten_nnx_state(st0_state)
    st1_arrs, _, _, _, _ = pipeline_utils.flatten_nnx_state(st1_state)
    k0_arrs, k_treedef, k_is_var, k_var_types, k_meta = pipeline_utils.flatten_nnx_state(k0_state)
    k1_arrs, _, _, _, _ = pipeline_utils.flatten_nnx_state(k1_state)

    sown_box: dict[str, Any] = {}
    remat_policy = self.get_pipeline_remat_policy()

    def _stage_fwd_single(p_arrs, st_arrs, k_arrs, mb_id, x_s, seg_s, pos_s):
      s_st = pipeline_utils.unflatten_nnx_state(st_arrs, st_treedef, st_is_var, st_var_types, st_meta)
      k_st = pipeline_utils.unflatten_nnx_state(k_arrs, k_treedef, k_is_var, k_var_types, k_meta)
      k_folded = pipeline_utils.advance_rng_state(k_st, mb_id)

      def _body(x_in, p_in):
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
          jax.checkpoint(
              _body,
              policy=remat_policy,
              prevent_cse=not self.config.scan_pipeline_iterations,
          )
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
      vmapped = jax.vmap(
          _stage_fwd_single,
          in_axes=in_axes,
          out_axes=(0, 0),
          spmd_axis_name="stage",
      )
      args = (p_arrs, st_arrs, k_arrs, mb_ids, x_stages, seg_stages, pos_stages)
      if self.config.shard_mode == ShardMode.EXPLICIT:
        return pipeline_utils.call_with_stage_axis_auto(vmapped, self.stage_mesh, *args)
      return vmapped(*args)

    dummy_mb = self._maybe_shard_with_name(jnp.zeros((S,), dtype=jnp.int32), stage_idx_sharding)
    dummy_seg = self.vmap_gather(segment_ids, dummy_mb, 0) if segment_ids is not None else None
    dummy_pos = self.vmap_gather(positions, dummy_mb, 0) if positions is not None else None
    _, sample_sown_avals = jax.eval_shape(
        _vmap_fwd,
        p0_arrays,
        st0_arrs,
        k0_arrs,
        dummy_mb,
        recv_f_init,
        dummy_seg,
        dummy_pos,
    )
    sample_sown_zeros = jax.tree.map(lambda a: jnp.zeros(a.shape, dtype=a.dtype), sample_sown_avals)
    sown_td = sown_box["treedef"]
    acc_m0, acc_m1 = (
        pipeline_utils.init_v_sown_accumulators(sample_sown_zeros, sown_td) if sample_sown_zeros else ([], [])
    )

    f_mb_even = self._maybe_shard_with_name(
        jnp.asarray(vsched.f_mb[0 : 2 * J_fwd : 2]),
        NamedSharding(self.mesh, P(None, "stage")),
    )
    f_mb_odd = self._maybe_shard_with_name(
        jnp.asarray(vsched.f_mb[1 : 2 * J_fwd : 2]),
        NamedSharding(self.mesh, P(None, "stage")),
    )
    f_val_even = self._maybe_shard_with_name(
        jnp.asarray(vsched.f_valid[0 : 2 * J_fwd : 2]),
        NamedSharding(self.mesh, P(None, "stage")),
    )
    f_val_odd = self._maybe_shard_with_name(
        jnp.asarray(vsched.f_valid[1 : 2 * J_fwd : 2]),
        NamedSharding(self.mesh, P(None, "stage")),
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
          per_layer_sown,
          sown_td,
          sown_box["is_var"],
          sown_box["var_types"],
          sown_box["meta"],
      )
    else:
      sown_state = nnx.State({})

    return final_output, sown_state

  def _ag_once_with_sharded_bwd(self, variables, logical_partition_spec):
    """FSDP AG-once whose custom VJP keeps backward cotangents in pre-AG sharding without re-gathering."""
    if logical_partition_spec is None:
      return variables

    def _gather_leaf(path, var, spec):
      if spec is None:
        return var
      pre_phys = logical_to_mesh_axes(spec, self.mesh, rules=self.config.logical_axis_rules)
      no_fsdp = pipeline_utils.remove_gathered_mesh_axes(
          pre_phys,
          pipeline_utils.is_routed_moe_path(path),
          axes_to_remove=["fsdp", "fsdp_transpose", "context"],
      )
      ag_shd = NamedSharding(self.mesh, no_fsdp)
      pre_shd = NamedSharding(self.mesh, pre_phys)

      if isinstance(var, nnx.Variable) and _is_trainable_param(path, var):

        @jax.custom_vjp
        def _ag_param(arr):
          return self._maybe_shard_with_name(arr, ag_shd)

        def _ag_fwd(arr):
          return _ag_param(arr), ()

        def _ag_bwd(_, g):
          return (self._maybe_shard_with_name(g, pre_shd),)

        _ag_param.defvjp(_ag_fwd, _ag_bwd)
        return var.replace(value=_ag_param(var.get_value()))

      raw_arr = var.get_value() if isinstance(var, nnx.Variable) else var
      gathered = self._maybe_shard_with_name(raw_arr, ag_shd)
      return var.replace(value=gathered) if isinstance(var, nnx.Variable) else gathered

    def _is_leaf(x):
      return isinstance(x, (nnx.Variable, P)) or x is None

    return jax.tree_util.tree_map_with_path(_gather_leaf, variables, logical_partition_spec, is_leaf=_is_leaf)

  # ---- Main `__call__` Entry Point ----

  def __call__(
      self,
      inputs: jnp.ndarray,
      segment_ids: jnp.ndarray | None,
      positions: jnp.ndarray | None,
      deterministic: bool,
      model_mode=MODEL_MODE_TRAIN,
      logical_partition_spec=None,
      tail: PipelineTail | None = None,
  ):
    """Runs the V-shaped pipeline schedule (`forward-only` when `tail is None`, else full `1F1B-V` / `ZB-V` / `DualPipeV`)."""
    S = self.num_stages
    M = self.config.num_pipeline_microbatches
    mb = self.pipeline_microbatch_size
    feat_shape = inputs.shape[1:]
    feat_ndim = len(feat_shape)

    if is_linen_initializing():
      placeholder = jnp.zeros(
          (self.config.micro_batch_size_to_train_on,) + feat_shape,
          dtype=inputs.dtype,
      )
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

    _, raw_trainable_pre_ag, _ = nnx.split(static_all, _is_trainable_param, ...)
    pre_ag_param_arrays, _, _, _, _ = pipeline_utils.flatten_nnx_state(raw_trainable_pre_ag)
    if logical_partition_spec is not None:

      def _extract_pre_ag_shds():
        shds: list[NamedSharding | None] = []

        def _visit(var_or_val, spec):
          if isinstance(var_or_val, nnx.Variable):
            if not _is_trainable_param(None, var_or_val):
              return
          if isinstance(spec, P) and len(spec) >= 1:
            phys = logical_to_mesh_axes(
                P(*spec[1:]),
                self.mesh,
                rules=self.config.logical_axis_rules,
            )
            shds.append(NamedSharding(self.mesh, phys))
          else:
            shds.append(None)

        def _leaf(x):
          return isinstance(x, (nnx.Variable, P)) or x is None

        jax.tree.map(_visit, static_all, logical_partition_spec, is_leaf=_leaf)
        return shds

      cand_shds = _extract_pre_ag_shds()
      pre_ag_shardings_0 = cand_shds if len(cand_shds) == len(pre_ag_param_arrays) else [None] * len(pre_ag_param_arrays)
    else:
      pre_ag_shardings_0 = [
          NamedSharding(self.mesh, P(*jax.typeof(a).sharding.spec[1:]))
          if getattr(jax.typeof(a), "sharding", None) is not None and jax.typeof(a).sharding.spec is not None
          else None
          for a in pre_ag_param_arrays
      ]

    ungathered_static_all = static_all
    if self.config.pipeline_fsdp_ag_once and logical_partition_spec is not None:
      if tail is not None and model_mode == MODEL_MODE_TRAIN:
        static_all = self._ag_once_with_sharded_bwd(static_all, logical_partition_spec)
      else:
        static_all = self.all_gather_over_fsdp(static_all, logical_partition_spec)

    _, trainable_params, static_non_params = nnx.split(static_all, _is_trainable_param, ...)

    input_mutables = layers_mutables
    sharded_mutables = self.shard_mutables_by_stage(layers_mutables)

    def _slice_slot(state_tree, k: int):
      return jax.tree.map(
          lambda v: v.replace(value=v.value[k]) if isinstance(v, nnx.Variable) else v[k],
          state_tree,
          is_leaf=lambda x: isinstance(x, nnx.Variable),
      )

    p0_state, p1_state = _slice_slot(trainable_params, 0), _slice_slot(trainable_params, 1)
    st0_state, st1_state = _slice_slot(static_non_params, 0), _slice_slot(static_non_params, 1)
    k0_state, k1_state = _slice_slot(sharded_mutables, 0), _slice_slot(sharded_mutables, 1)

    p0_arrays, param_treedef, param_is_var, param_var_types, param_meta = pipeline_utils.flatten_nnx_state(p0_state)
    p1_arrays, _, _, _, _ = pipeline_utils.flatten_nnx_state(p1_state)

    if tail is None or model_mode != MODEL_MODE_TRAIN:
      final_output, sown_state = self._run_forward_only(
          inputs_mb,
          positions,
          segment_ids,
          deterministic,
          model_mode,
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
          vsched,
      )
      advanced_mutables = pipeline_utils.advance_rng_state(sharded_mutables, vsched.num_macros)
      advanced_mutables = self.restore_mutables_sharding(advanced_mutables, input_mutables)
      nnx.update(
          self.layers,
          nnx.State.merge(ungathered_static_all, sown_state, advanced_mutables),
      )
      return final_output

    tail_graph, tail_params_state, tail_rest_state = nnx.split(tail.module, nnx.Param, ...)
    tail_param_arrays, tail_p_td, tail_p_iv, tail_p_vt, tail_p_meta = pipeline_utils.flatten_nnx_state(tail_params_state)
    tail_rest_arrays, tail_r_td, tail_r_iv, tail_r_vt, tail_r_meta = pipeline_utils.flatten_nnx_state(tail_rest_state)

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

    nnx.update(
        self.layers,
        nnx.State.merge(ungathered_static_all, sown_state, advanced_mutables),
    )
    return loss, tail_metrics

  # ---- Driver Context Builder (`primal`, `fwd`, `bwd`) ----

  def _build_driver_context(self, **kw) -> _VPipelineStaticContext:
    """Constructs the static functions and sharding/schedule closures for `v_pipeline_loss`."""
    pipeline_self = self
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
    st_td, st_iv, st_vt, st_meta = (
        kw["st_td"],
        kw["st_iv"],
        kw["st_vt"],
        kw["st_meta"],
    )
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
    pop_in_stream, push_stage0_stream, reverse_stream = self._make_stream_ops(stream_spec, stages_spec, S)
    scatter_stage0_to_rows, permute_batch_to_rows = self._make_tail_redistribution_ops(stages_spec, feat_ndim)
    remat_policy = self.get_pipeline_remat_policy()
    use_remat = self.config.set_remat_policy_on_pipeline_iterations
    prevent_cse = False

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
      metrics_mb = jax.tree.map(
          lambda v: jax.lax.stop_gradient(jnp.asarray(v, dtype=jnp.float32)),
          dict(metrics_mb),
      )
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
    def run_primal(_, stage_params, tail_params, inputs_mb, aux):
      p0_arrs, p1_arrs = stage_params
      st0_arrs, st1_arrs = aux["st0"], aux["st1"]
      k0_arrs, k1_arrs = aux["k0"], aux["k1"]
      positions, segment_ids = aux["positions"], aux["segment_ids"]
      tail_batch_mb, tail_rest = aux["tail_batch_mb"], aux["tail_rest"]
      loss_scale = aux["loss_scale"]
      J_fwd = M + S - 1

      def _vmap_primal(p_arrs, st_arrs, k_arrs, mb_ids, x_stages, seg_stages, pos_stages):
        def _one(p_a, st_a, k_a, mb_id, x_s, seg_s, pos_s):
          s_st = pipeline_utils.unflatten_nnx_state(st_a, st_td, st_iv, st_vt, st_meta)
          k_st = pipeline_utils.advance_rng_state(
              pipeline_utils.unflatten_nnx_state(k_a, k_td, k_iv, k_vt, k_meta),
              mb_id,
          )
          fn = (
              jax.checkpoint(
                  lambda x_, p_: _eval_stage_body(x_, p_, s_st, k_st, seg_s, pos_s),
                  policy=remat_policy,
                  prevent_cse=False,
              )
              if use_remat
              else (lambda x_, p_: _eval_stage_body(x_, p_, s_st, k_st, seg_s, pos_s))
          )
          y_o, _, s_o = fn(x_s, p_a)
          return y_o, s_o

        in_ax = (
            0,
            0,
            0,
            0,
            0,
            0 if seg_stages is not None else None,
            0 if pos_stages is not None else None,
        )
        vm = jax.vmap(_one, in_axes=in_ax, out_axes=(0, 0), spmd_axis_name="stage")
        args = (
            p_arrs,
            st_arrs,
            k_arrs,
            mb_ids,
            x_stages,
            seg_stages,
            pos_stages,
        )
        if pipeline_self.config.shard_mode == ShardMode.EXPLICIT:
          return pipeline_utils.call_with_stage_axis_auto(vm, pipeline_self.stage_mesh, *args)
        return vm(*args)

      in_stream = pipeline_self._maybe_shard_with_logical(
          jnp.reshape(inputs_mb, (S, K_mb) + inputs_mb.shape[1:]), stream_logical
      )
      recv_f = pipeline_self._maybe_shard_with_logical(
          jnp.zeros((S,) + inputs_mb.shape[1:], dtype=inputs_mb.dtype),
          stages_logical,
      )
      dummy_mb = pipeline_self._maybe_shard_with_name(jnp.zeros((S,), dtype=jnp.int32), stage_idx_sharding)
      d_seg = pipeline_self.vmap_gather(segment_ids, dummy_mb, 0) if segment_ids is not None else None
      d_pos = pipeline_self.vmap_gather(positions, dummy_mb, 0) if positions is not None else None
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

      f_mb_even = pipeline_self._maybe_shard_with_name(
          jnp.asarray(vsched.f_mb[0 : 2 * J_fwd : 2]),
          NamedSharding(pipeline_self.mesh, P(None, "stage")),
      )
      f_mb_odd = pipeline_self._maybe_shard_with_name(
          jnp.asarray(vsched.f_mb[1 : 2 * J_fwd : 2]),
          NamedSharding(pipeline_self.mesh, P(None, "stage")),
      )
      f_val_even = pipeline_self._maybe_shard_with_name(
          jnp.asarray(vsched.f_valid[0 : 2 * J_fwd : 2]),
          NamedSharding(pipeline_self.mesh, P(None, "stage")),
      )
      f_val_odd = pipeline_self._maybe_shard_with_name(
          jnp.asarray(vsched.f_valid[1 : 2 * J_fwd : 2]),
          NamedSharding(pipeline_self.mesh, P(None, "stage")),
      )
      stage_iota = jax.lax.broadcasted_iota("int32", recv_f.shape, 0)

      def _body(carry, xs):
        in_str, rf, loss_acc, t_met, m0, m1 = carry
        j_idx, fm0, fv0, fm1, fv1 = xs
        in_slice, in_str = pop_in_stream(in_str, j_idx % K_mb)
        x0 = pipeline_self._maybe_shard_with_logical(
            jnp.where((stage_iota == 0) & (j_idx < M), in_slice, rf),
            stages_logical,
        )
        y0, s0 = _vmap_primal(
            p0_arrs,
            st0_arrs,
            k0_arrs,
            fm0,
            x0,
            pipeline_self.vmap_gather(segment_ids, fm0, 0) if segment_ids is not None else None,
            pipeline_self.vmap_gather(positions, fm0, 0) if positions is not None else None,
        )
        if m0:
          m0 = pipeline_utils.update_v_sown_accumulator(m0, s0, sown_td, fv0)
        rf1 = ppermute_stage(y0, vsched.pi_0)
        x1 = pipeline_self._maybe_shard_with_logical(rf1, stages_logical)
        y1, s1 = _vmap_primal(
            p1_arrs,
            st1_arrs,
            k1_arrs,
            fm1,
            x1,
            pipeline_self.vmap_gather(segment_ids, fm1, 0) if segment_ids is not None else None,
            pipeline_self.vmap_gather(positions, fm1, 0) if positions is not None else None,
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

      xs_all = (
          jnp.arange(J_fwd, dtype=jnp.int32),
          f_mb_even,
          f_val_even,
          f_mb_odd,
          f_val_odd,
      )
      init_c = (
          in_stream,
          recv_f,
          jnp.zeros((), dtype=jnp.float32),
          tail_met_init,
          acc_m0,
          acc_m1,
      )
      if pipeline_self.config.scan_pipeline_iterations:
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
    def run_fwd(_, stage_params, tail_params, inputs_mb, aux):
      p0_arrs, p1_arrs = stage_params
      st0_arrs, st1_arrs = aux["st0"], aux["st1"]
      k0_arrs, k1_arrs = aux["k0"], aux["k1"]
      positions, segment_ids = aux["positions"], aux["segment_ids"]
      tail_batch_mb, tail_rest = aux["tail_batch_mb"], aux["tail_rest"]
      loss_scale = aux["loss_scale"]
      lb_loss_scale = aux["lb_loss_scale"]

      use_split_bw = vsched.schedule in ("zb_v", "dualpipe_v")
      layout_fn, split_res_fn, rebuild_vjp_fn = _get_vjp_residual_fns()
      zbv_ops_mod = None
      if use_split_bw:
        from maxtext.layers import zbv_ops as zbv_ops_mod  # pylint: disable=import-outside-toplevel

      in_stream = pipeline_self._maybe_shard_with_logical(
          jnp.reshape(inputs_mb, (S, K_mb) + inputs_mb.shape[1:]), stream_logical
      )
      din_stream = pipeline_self._maybe_shard_with_logical(jnp.zeros_like(in_stream), stream_logical)
      recv_f_init = pipeline_self._maybe_shard_with_logical(
          jnp.zeros((S,) + inputs_mb.shape[1:], dtype=inputs_mb.dtype),
          stages_logical,
      )
      dx_prev_odd_init = pipeline_self._maybe_shard_with_logical(jnp.zeros_like(recv_f_init), stages_logical)
      dy_tail_init = pipeline_self._maybe_shard_with_logical(jnp.zeros_like(recv_f_init), stages_logical)

      dummy_mb = pipeline_self._maybe_shard_with_name(jnp.zeros((S,), dtype=jnp.int32), stage_idx_sharding)
      d_seg = pipeline_self.vmap_gather(segment_ids, dummy_mb, 0) if segment_ids is not None else None
      d_pos = pipeline_self.vmap_gather(positions, dummy_mb, 0) if positions is not None else None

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
                pipeline_utils.unflatten_nnx_state(k_a, k_td, k_iv, k_vt, k_meta),
                mb_id,
            )
            return _eval_stage_body(x_s, p_a, s_st, k_st, seg_s, pos_s)

          in_ax = (
              0,
              0,
              0,
              0,
              0,
              0 if seg_st is not None else None,
              0 if pos_st is not None else None,
          )
          vm = jax.vmap(
              _one_record,
              in_axes=in_ax,
              out_axes=(0, 0, 0),
              spmd_axis_name="stage",
          )
          if pipeline_self.config.shard_mode == ShardMode.EXPLICIT:
            return pipeline_utils.call_with_stage_axis_auto(
                vm,
                pipeline_self.stage_mesh,
                x_stages,
                p_arrs,
                st_arrs,
                k_arrs,
                mb_ids,
                seg_st,
                pos_st,
            )
          return vm(x_stages, p_arrs, st_arrs, k_arrs, mb_ids, seg_st, pos_st)

        with zbv_ops_mod.record_scope() as records:
          jax.eval_shape(
              lambda *a: _probe_record_vmap(*a),
              recv_f_init,
              p0_arrs,
              st0_arrs,
              k0_arrs,
              dummy_mb,
              d_seg,
              d_pos,
          )

        if records:
          sig = inspect.signature(zbv_ops_mod.make_slots)
          ms_kwargs = {}
          if "mesh" in sig.parameters:
            ms_kwargs["mesh"] = pipeline_self.mesh
          if "shard_mode" in sig.parameters:
            ms_kwargs["shard_mode"] = pipeline_self.config.shard_mode
          slots_zero = zbv_ops_mod.make_slots(records, S, **ms_kwargs)

          if hasattr(zbv_ops_mod, "slot_specs"):
            specs_tree = zbv_ops_mod.slot_specs(records, stage_axis="stage")
            explicit_slot_specs_flat = jax.tree_util.tree_leaves(specs_tree, is_leaf=pipeline_utils.is_spec_leaf)
            slot_leaves, slot_td = jax.tree_util.tree_flatten(slots_zero)
            if len(explicit_slot_specs_flat) == len(slot_leaves):

              def _has_intra(sp: P | None) -> bool:
                return sp is not None and len(sp) > 1 and any(d is not None for d in sp[1:])

              slots_zero = slot_td.unflatten(
                  [
                      pipeline_self._maybe_shard_with_name(leaf, NamedSharding(pipeline_self.mesh, sp))
                      if sp is not None and (pipeline_self.config.shard_mode == ShardMode.EXPLICIT or _has_intra(sp))
                      else (
                          pipeline_self._maybe_shard_with_name(
                              leaf,
                              NamedSharding(pipeline_self.mesh, P("stage")),
                          )
                          if pipeline_self.config.shard_mode == ShardMode.EXPLICIT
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
          s_st = pipeline_utils.unflatten_nnx_state(st_a, st_td, st_iv, st_vt, st_meta)
          k_st = pipeline_utils.advance_rng_state(
              pipeline_utils.unflatten_nnx_state(k_a, k_td, k_iv, k_vt, k_meta),
              mb_id,
          )

          def _inner(x_inner, p_inner, slot_inner):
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
        vm = jax.vmap(
            _one_stage,
            in_axes=in_ax,
            out_axes=(0, 0, 0),
            spmd_axis_name="stage",
        )
        args = (
            x_stages,
            p_arrs,
            slots_in,
            st_arrs,
            k_arrs,
            mb_ids,
            seg_st,
            pos_st,
        )
        if pipeline_self.config.shard_mode == ShardMode.EXPLICIT:
          return pipeline_utils.call_with_stage_axis_auto(vm, pipeline_self.stage_mesh, *args)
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

      saved_avals = jax.eval_shape(
          _sample_f_saved,
          recv_f_init,
          w_init_pair,
          state_init_pair,
          consts_init_pair,
      )
      saved_is_batched = tuple(a.ndim >= 1 and a.shape[0] == S for a in saved_avals)

      def _has_intra_axes(spec: P | None) -> bool:
        return spec is not None and len(spec) > 1 and any(d is not None for d in spec[1:])

      def _maybe_shd(arr, shd: NamedSharding | None):
        if shd is None:
          return arr
        return pipeline_self._maybe_shard_with_name(arr, shd)

      def _slot_buffer_sharding_from_spec(spec: P | None) -> NamedSharding | None:
        if pipeline_self.config.shard_mode != ShardMode.EXPLICIT and not _has_intra_axes(spec):
          return None
        if spec is None or len(spec) == 0:
          return NamedSharding(pipeline_self.mesh, P("stage", None))
        return NamedSharding(pipeline_self.mesh, P(spec[0] or "stage", None, *spec[1:]))

      def _elem_sharding_from_spec(spec: P | None) -> NamedSharding | None:
        if pipeline_self.config.shard_mode != ShardMode.EXPLICIT and not _has_intra_axes(spec):
          return None
        if spec is None or len(spec) == 0:
          return NamedSharding(pipeline_self.mesh, P("stage"))
        return NamedSharding(pipeline_self.mesh, P(spec[0] or "stage", *spec[1:]))

      def _spec_of_aval(aval) -> P | None:
        shd = getattr(aval, "sharding", None)
        return getattr(shd, "spec", None)

      ring_x_sharding = NamedSharding(pipeline_self.mesh, stream_spec)
      ring_saved_shardings = tuple(
          _slot_buffer_sharding_from_spec(_spec_of_aval(a)) if is_b else None
          for a, is_b in zip(saved_avals, saved_is_batched)
      )
      elem_saved_shardings = tuple(
          _elem_sharding_from_spec(_spec_of_aval(a)) if is_b else None for a, is_b in zip(saved_avals, saved_is_batched)
      )

      ring_x_init = pipeline_self._maybe_shard_with_name(
          jnp.zeros((S, vsched.ring_slots) + inputs_mb.shape[1:], dtype=inputs_mb.dtype),
          ring_x_sharding,
      )
      ring_saved_init = tuple(
          _maybe_shd(
              jnp.zeros(
                  (S, vsched.ring_slots) + (a.shape[1:] if is_b else a.shape),
                  dtype=a.dtype,
              ),
              shd,
          )
          for a, is_b, shd in zip(saved_avals, saved_is_batched, ring_saved_shardings)
      )
      ring_init = (ring_x_init, ring_saved_init)

      # Probe real `b_tape` output shardings from `_probe_b_tapes` so dense & MoE FIFO buffers
      # inherit exact stage + intra-stage (`fsdp`/`expert`/`tensor`) shardings without replication!
      def _probe_b_grads_and_tapes(x_b, s_b, p_b, st_b, k_b, mb_b, seg_b, pos_b, dy_b, lb_b):
        vjp_fn = rebuild_vjp_fn(
            res_layout,
            s_b,
            x_b,
            (p_b, slots_zero),
            (st_b, k_b, mb_b),
            (seg_b, pos_b),
        )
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
      resolved_tape_specs: list[P | None] = []
      for idx_l, bt_aval in enumerate(btape_avals_flat):
        sp = explicit_slot_specs_flat[idx_l] if idx_l < len(explicit_slot_specs_flat) else None
        if sp is None:
          sp = _spec_of_aval(bt_aval)
        resolved_tape_specs.append(sp)

      fifo_leaf_shardings = tuple(_slot_buffer_sharding_from_spec(sp) for sp in resolved_tape_specs)
      tape_leaf_shardings = tuple(_elem_sharding_from_spec(sp) for sp in resolved_tape_specs)

      if use_split_bw and slot_avals_flat:
        fifo_leaves_init = [
            _maybe_shd(
                jnp.zeros((S, vsched.fifo_slots) + leaf.shape[1:], dtype=leaf.dtype),
                shd,
            )
            for leaf, shd in zip(slot_avals_flat, fifo_leaf_shardings)
        ]
        fifo_init = slot_treedef.unflatten(fifo_leaves_init)
      else:
        fifo_init = slots_zero

      def _ring_read(ring_buf, slot_ids):
        rx, rsaved = ring_buf
        vget = jax.vmap(
            lambda b, idx: jax.lax.dynamic_index_in_dim(b, idx, axis=0, keepdims=False),
            in_axes=(0, 0),
            out_axes=0,
        )
        x_val = pipeline_self._maybe_shard_with_logical(vget(rx, slot_ids), stages_logical)
        s_vals = tuple(
            _maybe_shd(vget(buf, slot_ids), shd) if is_b else vget(buf, slot_ids)[0]
            for buf, is_b, shd in zip(rsaved, saved_is_batched, elem_saved_shardings)
        )
        return x_val, s_vals

      def _ring_write(ring_buf, slot_ids, entry):
        rx, rsaved = ring_buf
        x_val, s_vals = entry
        vset = jax.vmap(
            lambda b, idx, v: jax.lax.dynamic_update_index_in_dim(b, v, idx, axis=0),
            in_axes=(0, 0, 0),
            out_axes=0,
        )
        rx_new = pipeline_self._maybe_shard_with_name(vset(rx, slot_ids, x_val), ring_x_sharding)
        rs_new = tuple(
            _maybe_shd(
                vset(
                    buf,
                    slot_ids,
                    v if is_b else jnp.broadcast_to(v, (S,) + a.shape),
                ),
                shd,
            )
            for buf, v, a, is_b, shd in zip(
                rsaved,
                s_vals,
                saved_avals,
                saved_is_batched,
                ring_saved_shardings,
            )
        )
        return rx_new, rs_new

      def _fifo_read(fifo_buf, slot_ids):
        if not (use_split_bw and slot_avals_flat):
          return slots_zero
        vget = jax.vmap(
            lambda b, idx: jax.lax.dynamic_index_in_dim(b, idx, axis=0, keepdims=False),
            in_axes=(0, 0),
            out_axes=0,
        )
        leaves = [
            _maybe_shd(vget(buf, slot_ids), shd)
            for buf, shd in zip(jax.tree_util.tree_leaves(fifo_buf), tape_leaf_shardings)
        ]
        return slot_treedef.unflatten(leaves)

      def _fifo_write(fifo_buf, slot_ids, tape_tree):
        if not (use_split_bw and slot_avals_flat):
          return fifo_buf
        vset = jax.vmap(
            lambda b, idx, v: jax.lax.dynamic_update_index_in_dim(b, v, idx, axis=0),
            in_axes=(0, 0, 0),
            out_axes=0,
        )
        leaves = [
            _maybe_shd(vset(buf, slot_ids, v), shd)
            for buf, v, shd in zip(
                jax.tree_util.tree_leaves(fifo_buf),
                jax.tree_util.tree_leaves(tape_tree),
                fifo_leaf_shardings,
            )
        ]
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
        dx_out = pipeline_self._maybe_shard_with_logical(dx_out, stages_logical)
        return dx_out, dp_b, b_tape

      p0_stopped = jax.lax.stop_gradient(p0_arrs)
      st0_stopped = jax.lax.stop_gradient(st0_arrs)
      k0_stopped = jax.lax.stop_gradient(k0_arrs)

      def _run_w(tapes):
        if not (use_split_bw and slot_avals_flat):
          return [jnp.zeros_like(p, dtype=jnp.float32) for p in p0_stopped]
        assert zbv_ops_mod is not None

        def _vmap_w_sum(p_ph, tape_all, st_all, k_all, x_dum, seg_dum, pos_dum):
          def _one_w(p_s, tape_s, st_s, k_s, x_s, seg_s, pos_s):
            with zbv_ops_mod.w_scope(tape_s):
              p_state = pipeline_utils.unflatten_nnx_state(
                  p_s,
                  param_treedef,
                  param_is_var,
                  param_var_types,
                  param_meta,
              )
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
          if pipeline_self.config.shard_mode == ShardMode.EXPLICIT:
            contribs = pipeline_utils.call_with_stage_axis_auto(vm, pipeline_self.stage_mesh, *args)
          else:
            contribs = vm(*args)
          return jnp.sum(contribs)

        dw_raw = jax.grad(_vmap_w_sum, argnums=0)(
            p0_stopped,
            tapes,
            st0_stopped,
            k0_stopped,
            recv_f_init,
            d_seg,
            d_pos,
        )
        return [d.astype(jnp.float32) for d in dw_raw]

      # 5. Initialize pre-AG sharded fp32 weight-grad totals and tail metric accumulators.
      total_ap0 = [
          pipeline_self._maybe_shard_with_name(jnp.zeros_like(p, dtype=jnp.float32), shd)
          if shd is not None
          else jnp.zeros_like(p, dtype=jnp.float32)
          for p, shd in zip(p0_arrs, pre_ag_shardings_0)
      ]
      total_ap1 = [
          pipeline_self._maybe_shard_with_name(jnp.zeros_like(p, dtype=jnp.float32), shd)
          if shd is not None
          else jnp.zeros_like(p, dtype=jnp.float32)
          for p, shd in zip(p1_arrs, pre_ag_shardings_0)
      ]
      acc_tail_init = [jnp.zeros_like(tp, dtype=jnp.float32) for tp in tail_params]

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

      def _add_masked_b_grads(acc_list, dp_list, b_valid_t, skip_zeros: bool):
        out = []
        for acc_leaf, dp_leaf, is_sym_zero in zip(acc_list, dp_list, b_param_zero_flags):
          if skip_zeros and is_sym_zero:
            out.append(acc_leaf)
          else:
            mask = jnp.reshape(b_valid_t, (S,) + (1,) * (acc_leaf.ndim - 1))
            dp_f32 = dp_leaf.astype(jnp.float32)
            out.append(acc_leaf + jnp.where(mask, dp_f32, jnp.zeros_like(dp_f32)))
        return out

      def _add_routed_w_grads(acc0_list, acc1_list, dw_list, w_k_t):
        out0, out1 = [], []
        for a0, a1, dw in zip(acc0_list, acc1_list, dw_list):
          is_k1 = jnp.reshape(w_k_t == 1, (S,) + (1,) * (a0.ndim - 1))
          dw_f32 = dw.astype(jnp.float32)
          z = jnp.zeros_like(dw_f32)
          out0.append(a0 + jnp.where(is_k1, z, dw_f32))
          out1.append(a1 + jnp.where(is_k1, dw_f32, z))
        return out0, out1

      # 6. Execute each schedule phase as one 2-tick `(even_tick, odd_tick)` `lax.scan`.
      # Each phase with B/W starts with zero-initialized unreduced accumulators (so XLA hoists
      # 100% of intra-loop reductions out of the `while` loop) and immediately reduce-scatters
      # into `total_ap0` / `total_ap1` on phase exit so unreduced weight-grad buffers never
      # stay simultaneously live across consecutive phases.
      base_carry = (
          in_stream,
          din_stream,
          recv_f_init,
          dx_prev_odd_init,
          dy_tail_init,
          ring_init,
          fifo_init,
          acc_tail_init,
          jnp.zeros((), dtype=jnp.float32),
          tail_met_init,
          acc_m0,
          acc_m1,
      )

      tbl_sharding = NamedSharding(pipeline_self.mesh, P(None, "stage"))
      vec_sharding = NamedSharding(pipeline_self.mesh, P(None))

      for phase in vsched.phases:
        if phase.length <= 0:
          continue
        m_start = phase.start_macro
        m_end = m_start + phase.length
        t_even = slice(2 * m_start, 2 * m_end, 2)
        t_odd = slice(2 * m_start + 1, 2 * m_end, 2)
        m_slice = slice(m_start, m_end)

        op_0, op_1 = phase.composition
        phase_has_bw = (op_0.b_mode != "none") or (op_1.b_mode != "none") or op_0.has_w_pop or op_1.has_w_pop
        scope_name = _phase_scope_name(phase, vsched.schedule)

        phase_xs = {
            "j": pipeline_self._maybe_shard_with_name(jnp.arange(m_start, m_end, dtype=jnp.int32), vec_sharding),
            "in_valid": pipeline_self._maybe_shard_with_name(jnp.asarray(vsched.input_valid[m_slice]), vec_sharding),
            "din_mb": pipeline_self._maybe_shard_with_name(jnp.asarray(vsched.dinput_mb[m_slice]), vec_sharding),
            "din_valid": pipeline_self._maybe_shard_with_name(jnp.asarray(vsched.dinput_valid[m_slice]), vec_sharding),
            "tail_mb": pipeline_self._maybe_shard_with_name(jnp.asarray(vsched.tail_mb[m_slice]), vec_sharding),
            "tail_valid": pipeline_self._maybe_shard_with_name(jnp.asarray(vsched.tail_valid[m_slice]), vec_sharding),
            "f_mb_0": pipeline_self._maybe_shard_with_name(jnp.asarray(vsched.f_mb[t_even]), tbl_sharding),
            "f_val_0": pipeline_self._maybe_shard_with_name(jnp.asarray(vsched.f_valid[t_even]), tbl_sharding),
            "f_ring_0": pipeline_self._maybe_shard_with_name(jnp.asarray(vsched.f_ring[t_even]), tbl_sharding),
            "b_mb_0": pipeline_self._maybe_shard_with_name(jnp.asarray(vsched.b_mb[t_even]), tbl_sharding),
            "b_val_0": pipeline_self._maybe_shard_with_name(jnp.asarray(vsched.b_valid[t_even]), tbl_sharding),
            "b_ring_0": pipeline_self._maybe_shard_with_name(jnp.asarray(vsched.b_ring[t_even]), tbl_sharding),
            "fw_0": pipeline_self._maybe_shard_with_name(jnp.asarray(vsched.fifo_w[t_even]), tbl_sharding),
            "fr_0": pipeline_self._maybe_shard_with_name(jnp.asarray(vsched.fifo_r[t_even]), tbl_sharding),
            "wk_0": pipeline_self._maybe_shard_with_name(jnp.asarray(vsched.w_k[t_even]), tbl_sharding),
            "f_mb_1": pipeline_self._maybe_shard_with_name(jnp.asarray(vsched.f_mb[t_odd]), tbl_sharding),
            "f_val_1": pipeline_self._maybe_shard_with_name(jnp.asarray(vsched.f_valid[t_odd]), tbl_sharding),
            "f_ring_1": pipeline_self._maybe_shard_with_name(jnp.asarray(vsched.f_ring[t_odd]), tbl_sharding),
            "b_mb_1": pipeline_self._maybe_shard_with_name(jnp.asarray(vsched.b_mb[t_odd]), tbl_sharding),
            "b_val_1": pipeline_self._maybe_shard_with_name(jnp.asarray(vsched.b_valid[t_odd]), tbl_sharding),
            "b_ring_1": pipeline_self._maybe_shard_with_name(jnp.asarray(vsched.b_ring[t_odd]), tbl_sharding),
            "fw_1": pipeline_self._maybe_shard_with_name(jnp.asarray(vsched.fifo_w[t_odd]), tbl_sharding),
            "fr_1": pipeline_self._maybe_shard_with_name(jnp.asarray(vsched.fifo_r[t_odd]), tbl_sharding),
            "wk_1": pipeline_self._maybe_shard_with_name(jnp.asarray(vsched.w_k[t_odd]), tbl_sharding),
        }

        def _make_phase_body(op0: _LocalTickOp, op1: _LocalTickOp):
          def _phase_body(c, xs):
            (
                in_str,
                din_str,
                rf_even,
                dx_prev_odd,
                dy_tail_c,
                ring_b,
                fifo_b,
                atail,
                loss_c,
                t_met_c,
                m0_c,
                m1_c,
                ap0,
                ap1,
            ) = c

            # ================================================================
            # Sub-tick 0 (even): F uses slot 0, B uses slot 1, perm = pi_0
            # ================================================================
            has_b0 = op0.b_mode != "none"
            # Rotated half-tick carry: issue `ppermute(dx_prev_odd, pi_1)` BEFORE `F_0`
            # so backward cotangent transfer overlaps `F_0` strictly inside the `while` body.
            recv_b0 = ppermute_stage(dx_prev_odd, vsched.pi_1) if has_b0 else dy_tail_init

            # Read `ring` for `B_0` BEFORE `F_0` writes `ring` (`f_ring != b_ring` always),
            # keeping `F_0` and `B_0` 100% independent in HLO for MoE EP overlap.
            b0_ring_entry = _ring_read(ring_b, xs["b_ring_0"]) if has_b0 else None

            if op0.has_f:
              with jax.named_scope("zbv_subtick_0_f"):
                in_slice, in_str = pop_in_stream(in_str, xs["j"] % K_mb)
                x0 = jnp.where(
                    (stage_iota == 0) & xs["in_valid"],
                    in_slice,
                    rf_even,
                )
                x0 = pipeline_self._maybe_shard_with_logical(x0, stages_logical)
                seg_f0 = pipeline_self.vmap_gather(segment_ids, xs["f_mb_0"], 0) if segment_ids is not None else None
                pos_f0 = pipeline_self.vmap_gather(positions, xs["f_mb_0"], 0) if positions is not None else None
                y0, f0_ring_entry, sown0 = _run_f(
                    p0_arrs,
                    st0_arrs,
                    k0_arrs,
                    xs["f_mb_0"],
                    x0,
                    seg_f0,
                    pos_f0,
                )
                if m0_c:
                  m0_c = pipeline_utils.update_v_sown_accumulator(m0_c, sown0, sown_td, xs["f_val_0"])
              # Issue `ppermute(y0, pi_0)` right after `F_0` to overlap `B_0` + `W_0`.
              rf_odd = ppermute_stage(y0, vsched.pi_0)
            else:
              f0_ring_entry = None
              rf_odd = rf_even

            if has_b0:
              with jax.named_scope("zbv_subtick_0_b"):
                dy0_raw = jnp.where(stage_iota == 0, dy_tail_c, recv_b0)
                b0_mask = jnp.reshape(xs["b_val_0"], (S,) + (1,) * (dy0_raw.ndim - 1))
                dy0 = jnp.where(b0_mask, dy0_raw, jnp.zeros_like(dy0_raw))
                lb0 = lb_loss_scale * xs["b_val_0"].astype(jnp.float32)
                seg_b0 = pipeline_self.vmap_gather(segment_ids, xs["b_mb_0"], 0) if segment_ids is not None else None
                pos_b0 = pipeline_self.vmap_gather(positions, xs["b_mb_0"], 0) if positions is not None else None
                dx0, dp0_b, b0_tape = _run_b(
                    p1_arrs,
                    st1_arrs,
                    k1_arrs,
                    xs["b_mb_0"],
                    b0_ring_entry,
                    seg_b0,
                    pos_b0,
                    dy0,
                    lb0,
                )
                ap1 = _add_masked_b_grads(ap1, dp0_b, xs["b_val_0"], skip_zeros=use_split_bw)
              # Issue `ppermute(dx0, pi_0)` right after `B_0` to overlap `W_0` + `F_1`.
              recv_b1 = ppermute_stage(dx0, vsched.pi_0)
              if op0.b_mode == "split":
                fifo_b = _fifo_write(fifo_b, xs["fw_0"], b0_tape)
              elif op0.b_mode == "fused":
                with jax.named_scope("zbv_subtick_0_w"):
                  dw0_fresh = _run_w(b0_tape)
                  ap1 = [a + d for a, d in zip(ap1, dw0_fresh)]
            else:
              recv_b1 = dy_tail_init

            if op0.has_w_pop:
              with jax.named_scope("zbv_subtick_0_w"):
                w0_pop_tape = _fifo_read(fifo_b, xs["fr_0"])
                dw0_pop = _run_w(w0_pop_tape)
                ap0, ap1 = _add_routed_w_grads(ap0, ap1, dw0_pop, xs["wk_0"])

            if op0.has_f:
              ring_b = _ring_write(ring_b, xs["f_ring_0"], f0_ring_entry)

            # ================================================================
            # Sub-tick 1 (odd): F uses slot 1, B uses slot 0, perm = pi_1
            # ================================================================
            has_b1 = op1.b_mode != "none"
            b1_ring_entry = _ring_read(ring_b, xs["b_ring_1"]) if has_b1 else None

            if op1.has_f:
              with jax.named_scope("zbv_subtick_1_f"):
                x1 = pipeline_self._maybe_shard_with_logical(rf_odd, stages_logical)
                seg_f1 = pipeline_self.vmap_gather(segment_ids, xs["f_mb_1"], 0) if segment_ids is not None else None
                pos_f1 = pipeline_self.vmap_gather(positions, xs["f_mb_1"], 0) if positions is not None else None
                y1, f1_ring_entry, sown1 = _run_f(
                    p1_arrs,
                    st1_arrs,
                    k1_arrs,
                    xs["f_mb_1"],
                    x1,
                    seg_f1,
                    pos_f1,
                )
                if m1_c:
                  m1_c = pipeline_utils.update_v_sown_accumulator(m1_c, sown1, sown_td, xs["f_val_1"])
              # Issue `ppermute(y1, pi_1)` right after `F_1` to overlap `B_1` + `W_1` + `tail`.
              rf_next_even = ppermute_stage(y1, vsched.pi_1)
            else:
              y1 = rf_odd
              f1_ring_entry = None
              rf_next_even = rf_odd

            if has_b1:
              with jax.named_scope("zbv_subtick_1_b"):
                b1_mask = jnp.reshape(xs["b_val_1"], (S,) + (1,) * (recv_b1.ndim - 1))
                dy1 = jnp.where(b1_mask, recv_b1, jnp.zeros_like(recv_b1))
                lb1 = lb_loss_scale * xs["b_val_1"].astype(jnp.float32)
                seg_b1 = pipeline_self.vmap_gather(segment_ids, xs["b_mb_1"], 0) if segment_ids is not None else None
                pos_b1 = pipeline_self.vmap_gather(positions, xs["b_mb_1"], 0) if positions is not None else None
                dx1, dp1_b, b1_tape = _run_b(
                    p0_arrs,
                    st0_arrs,
                    k0_arrs,
                    xs["b_mb_1"],
                    b1_ring_entry,
                    seg_b1,
                    pos_b1,
                    dy1,
                    lb1,
                )
                ap0 = _add_masked_b_grads(ap0, dp1_b, xs["b_val_1"], skip_zeros=use_split_bw)
                din_str = push_stage0_stream(din_str, dx1, xs["din_mb"] % K_mb, xs["din_valid"])
              if op1.b_mode == "split":
                fifo_b = _fifo_write(fifo_b, xs["fw_1"], b1_tape)
              elif op1.b_mode == "fused":
                with jax.named_scope("zbv_subtick_1_w"):
                  dw1_fresh = _run_w(b1_tape)
                  ap0 = [a + d for a, d in zip(ap0, dw1_fresh)]
              dx_next_odd = dx1
            else:
              dx_next_odd = dx_prev_odd

            if op1.has_w_pop:
              with jax.named_scope("zbv_subtick_1_w"):
                w1_pop_tape = _fifo_read(fifo_b, xs["fr_1"])
                dw1_pop = _run_w(w1_pop_tape)
                ap0, ap1 = _add_routed_w_grads(ap0, ap1, dw1_pop, xs["wk_1"])

            if op1.has_f:
              ring_b = _ring_write(ring_b, xs["f_ring_1"], f1_ring_entry)

            # Token-sharded output head + cross-entropy loss (`tail`) on stage 0's `F_1` output `y1`.
            if op0.has_tail or op1.has_tail:
              with jax.named_scope("zbv_tail"):
                m_tail = xs["tail_mb"]
                t_val_f = xs["tail_valid"].astype(jnp.float32)
                batch_m = jax.tree.map(lambda b: b[m_tail], tail_batch_mb)
                l_mb, tail_vjp, tm_mb = jax.vjp(
                    lambda y_t, tp_t: _run_tail_fn(y_t, tp_t, tail_rest, batch_m, m_tail),
                    y1,
                    tail_params,
                    has_aux=True,
                )
                scale_ct = (loss_scale * t_val_f).astype(jnp.float32)
                dy_tail_new, d_tp_mb = tail_vjp(scale_ct)
                dy_tail_c = pipeline_self._maybe_shard_with_logical(dy_tail_new, stages_logical)
                loss_c = loss_c + scale_ct * l_mb
                t_met_c = jax.tree.map(lambda a, v: a + v * t_val_f, t_met_c, tm_mb)
                atail = [a + d.astype(jnp.float32) for a, d in zip(atail, d_tp_mb)]

            return (
                in_str,
                din_str,
                rf_next_even,
                dx_next_odd,
                dy_tail_c,
                ring_b,
                fifo_b,
                atail,
                loss_c,
                t_met_c,
                m0_c,
                m1_c,
                ap0,
                ap1,
            ), None

          return _phase_body

        body_fn = _make_phase_body(op_0, op_1)
        ph_ap0_init = [jnp.zeros_like(p, dtype=jnp.float32) for p in p0_arrs] if phase_has_bw else []
        ph_ap1_init = [jnp.zeros_like(p, dtype=jnp.float32) for p in p1_arrs] if phase_has_bw else []
        phase_carry = (*base_carry, ph_ap0_init, ph_ap1_init)
        with jax.named_scope(scope_name):
          if pipeline_self.config.scan_pipeline_iterations:
            phase_carry, _ = jax.lax.scan(body_fn, phase_carry, phase_xs, length=phase.length)
          else:
            for step_i in range(phase.length):
              step_xs = jax.tree.map(lambda a, idx=step_i: a[idx], phase_xs)
              phase_carry, _ = body_fn(phase_carry, step_xs)
        base_carry = phase_carry[:12]
        ph_ap0_out, ph_ap1_out = phase_carry[12], phase_carry[13]
        if phase_has_bw:
          with jax.named_scope("zbv_grad_reduce_scatter"):
            total_ap0 = [
                tot + (pipeline_self._maybe_shard_with_name(ph, shd) if shd is not None else ph)
                for tot, ph, shd in zip(total_ap0, ph_ap0_out, pre_ag_shardings_0)
            ]
            total_ap1 = [
                tot + (pipeline_self._maybe_shard_with_name(ph, shd) if shd is not None else ph)
                for tot, ph, shd in zip(total_ap1, ph_ap1_out, pre_ag_shardings_0)
            ]

      (
          _,
          fin_din_stream,
          _,
          _,
          _,
          _,
          _,
          fin_atail,
          fin_loss,
          fin_t_met,
          fin_m0,
          fin_m1,
      ) = base_carry
      fin_ap0, fin_ap1 = total_ap0, total_ap1

      aligned_din = reverse_stream(fin_din_stream)
      d_inputs = jnp.reshape(
          aligned_din,
          inputs_mb.shape,
          out_sharding=jax.typeof(inputs_mb).sharding if pipeline_self.config.shard_mode == ShardMode.EXPLICIT else None,
      )
      d_inputs = pipeline_self._maybe_shard_with_name(d_inputs, NamedSharding(pipeline_self.mesh, stages_spec))

      fin_sown = (
          pipeline_utils.finalize_v_sown_accumulators(fin_m0, fin_m1, sown_zeros, sown_td, M, stop_grad=True)
          if sown_zeros
          else []
      )

      p0_dtypes = tuple(p.dtype for p in p0_arrs)
      p1_dtypes = tuple(p.dtype for p in p1_arrs)
      tail_dtypes = tuple(tp.dtype for tp in tail_params)
      in_dtype = inputs_mb.dtype
      sown_meta_box["dtypes"] = (p0_dtypes, p1_dtypes, tail_dtypes, in_dtype)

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
            scaled = pipeline_self._maybe_shard_with_name(scaled, shd)
          dp0.append(scaled)

        dp1 = []
        for g_leaf, dt, shd in zip(fin_ap1, p1_dtypes, pre_ag_shardings_0):
          scaled = (g_loss * g_leaf).astype(dt)
          if shd is not None:
            scaled = pipeline_self._maybe_shard_with_name(scaled, shd)
          dp1.append(scaled)

        dtail = [(g_loss * g_leaf).astype(dt) for g_leaf, dt in zip(fin_atail, tail_dtypes)]
        din = (g_loss.astype(in_dtype) * d_inputs.astype(in_dtype)).astype(in_dtype)

      return (dp0, dp1), dtail, din, None

    return _VPipelineStaticContext(
        run_primal=run_primal,
        run_fwd=run_fwd,
        run_bwd=run_bwd,
    )
