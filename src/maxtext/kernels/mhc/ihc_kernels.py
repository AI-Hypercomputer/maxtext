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
"""Fused 4-kernel Pallas TPU implementation for 4-stream Identity Hyper-Connections (iHC).

Implements four token-tiled Pallas kernels (`ihc_pre_fwd`, `ihc_post_fwd`,
`ihc_post_bwd`, `ihc_pre_bwd`) operating on flattened `[tokens, k * dim]`
blocks (`dim % 128 == 0`) so stream slices align on 128-lane boundaries with
zero sub-tile reshapes or sublane padding.

`ihc_pre_fwd` and `ihc_pre_bwd` transpose `hc_fn` to `[2 * streams, flat_dim]`
(`(8, 128)`-aligned for 4 streams) and evaluate the skinny gate projections on
the VPU in native FP32 using 128-lane VMEM sub-tiling, avoiding 6-pass FP32 MXU
emulation and VMEM register spills.

By default `report_cost_estimate=False` sets `cost_estimate=None` on all four
`pallas_call` sites so XLA's Latency-Hiding Scheduler does not pair short iHC
kernels with long SparseCore FSDP all-gathers.
"""

from __future__ import annotations

import functools
import jax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
from maxtext.kernels.mhc import common

IHC_FWD_BLOCK_TOKENS = 32
IHC_BWD_BLOCK_TOKENS = 32
IHC_DIM_CHUNK = 128
IHC_VMEM_LIMIT_BYTES = 60 * 1024 * 1024


def _vmem_limit_bytes() -> int:
  """Returns a VMEM budget capped at 90% of the active TPU generation's capacity."""
  try:
    return min(IHC_VMEM_LIMIT_BYTES, int(0.9 * pltpu.get_tpu_info().vmem_capacity_bytes))
  except (RuntimeError, ValueError, AttributeError):
    return IHC_VMEM_LIMIT_BYTES


def _ihc_pre_fwd_pallas(
    x_flat: jax.Array,
    hc_fn: jax.Array,
    hc_scale: jax.Array,
    hc_base: jax.Array,
    *,
    streams: int,
    dim: int,
    norm_eps: float,
    eps: float,
    post_magnitude: float,
    block_tokens: int,
    report_cost_estimate: bool,
    interpret: bool = False,
) -> tuple[jax.Array, jax.Array]:
  """Kernel 1/4: fused RMS-projected pre/post gates + stream weighted sum.

  Transposes `hc_fn` to `[2 * streams, flat_dim]` so it aligns on native
  `(8, 128)` TPU tiles and evaluates the skinny gate projection on VPU in
  native FP32 without 6-pass MXU emulation.
  """
  tokens, flat_dim = x_flat.shape
  bt = min(block_tokens, tokens)
  d_chunk = min(IHC_DIM_CHUNK, dim)
  num_gates = 2 * streams
  hc_scale_2d = hc_scale.astype(jnp.float32).reshape(1, 2)
  hc_base_2d = hc_base.astype(jnp.float32).reshape(1, num_gates)
  hc_fn_t_f32 = hc_fn.astype(jnp.float32).T  # [2 * streams, flat_dim]

  def pipeline_body(step: pltpu.PipelineStep, x_ref, hc_fn_t_ref, hc_scale_ref, hc_base_ref, y_ref, post_ref):
    del step  # Unused.
    hc_scale_f32 = hc_scale_ref[0]
    hc_base_f32 = hc_base_ref[0]

    sum_sq_vec = jnp.zeros((bt, d_chunk), dtype=jnp.float32)
    raw_vecs = [jnp.zeros((bt, d_chunk), dtype=jnp.float32) for _ in range(num_gates)]
    for i in range(streams):
      base = i * dim
      for d0 in range(0, dim, d_chunk):
        sl = slice(base + d0, base + d0 + d_chunk)
        xi = x_ref[:, sl].astype(jnp.float32)
        w_chunk = hc_fn_t_ref[:, sl]
        sum_sq_vec = sum_sq_vec + xi * xi
        for j in range(num_gates):
          raw_vecs[j] = raw_vecs[j] + xi * w_chunk[j : j + 1, :]

    sum_sq = jnp.sum(sum_sq_vec, axis=-1, keepdims=True)
    raw_cols = [jnp.sum(rv, axis=-1, keepdims=True) for rv in raw_vecs]

    rsqrt = jax.lax.rsqrt(sum_sq * (1.0 / flat_dim) + norm_eps)
    raw = jnp.concatenate(raw_cols, axis=-1)
    mixes = raw * rsqrt
    pre = jax.nn.sigmoid(mixes[:, :streams] * hc_scale_f32[0:1] + hc_base_f32[None, :streams]) + eps
    post = post_magnitude * jax.nn.sigmoid(mixes[:, streams:] * hc_scale_f32[1:2] + hc_base_f32[None, streams:]) + eps
    for d0 in range(0, dim, d_chunk):
      acc = pre[:, 0:1] * x_ref[:, d0 : d0 + d_chunk].astype(jnp.float32)
      for i in range(1, streams):
        acc = acc + pre[:, i : i + 1] * x_ref[:, i * dim + d0 : i * dim + d0 + d_chunk].astype(jnp.float32)
      y_ref[:, d0 : d0 + d_chunk] = acc.astype(y_ref.dtype)
    post_ref[...] = post

  kernel_main = pltpu.emit_pipeline(
      pipeline_body,
      grid=(tokens // bt,),
      in_specs=(
          common.token_block_spec((tokens, flat_dim), bt),
          common.whole(hc_fn_t_f32.shape),
          common.whole(hc_scale_2d.shape),
          common.whole(hc_base_2d.shape),
      ),
      out_specs=(
          common.token_block_spec((tokens, dim), bt),
          common.token_block_spec((tokens, streams), bt),
      ),
      dimension_semantics=common.PARALLEL_DIMENSION_SEMANTICS,
      _explicit_indices=True,
  )
  cost = (
      pl.CostEstimate(
          flops=int(2 * tokens * flat_dim * num_gates + 4 * tokens * flat_dim),
          transcendentals=int(tokens * (num_gates + 1)),
          bytes_accessed=int(tokens * flat_dim * 2 + tokens * dim * 2 + flat_dim * num_gates * 4),
      )
      if report_cost_estimate
      else None
  )
  with common.tpu_mesh_context():
    y, post = pl.pallas_call(
        kernel_main,
        out_shape=(
            jax.ShapeDtypeStruct((tokens, dim), x_flat.dtype),
            jax.ShapeDtypeStruct((tokens, streams), jnp.float32),
        ),
        in_specs=common.hbm_specs(4),
        out_specs=common.hbm_specs(2),
        cost_estimate=cost,
        compiler_params=pltpu.CompilerParams(vmem_limit_bytes=_vmem_limit_bytes()),
        interpret=interpret,
        name="ihc_pre_fwd",
    )(x_flat, hc_fn_t_f32, hc_scale_2d, hc_base_2d)
  return y, post


def _ihc_post_fwd_pallas(
    x_flat: jax.Array,
    layer_out: jax.Array,
    post: jax.Array,
    *,
    streams: int,
    dim: int,
    block_tokens: int,
    report_cost_estimate: bool,
    interpret: bool = False,
) -> jax.Array:
  """Kernel 2/4: fused stream identity residual + post-gated branch add."""
  tokens, flat_dim = x_flat.shape
  bt = min(block_tokens, tokens)

  def pipeline_body(step: pltpu.PipelineStep, x_ref, layer_out_ref, post_ref, out_ref):
    del step  # Unused.
    x_blk = x_ref[...]
    lo_f32 = layer_out_ref[...].astype(jnp.float32)
    p_f32 = post_ref[...].astype(jnp.float32)
    parts = [
        (x_blk[:, i * dim : (i + 1) * dim].astype(jnp.float32) + p_f32[:, i : i + 1] * lo_f32).astype(x_blk.dtype)
        for i in range(streams)
    ]
    out_ref[...] = jnp.concatenate(parts, axis=-1)

  kernel_main = pltpu.emit_pipeline(
      pipeline_body,
      grid=(tokens // bt,),
      in_specs=(
          common.token_block_spec((tokens, flat_dim), bt),
          common.token_block_spec((tokens, dim), bt),
          common.token_block_spec((tokens, streams), bt),
      ),
      out_specs=common.token_block_spec((tokens, flat_dim), bt),
      dimension_semantics=common.PARALLEL_DIMENSION_SEMANTICS,
      _explicit_indices=True,
  )
  cost = (
      pl.CostEstimate(
          flops=int(2 * tokens * flat_dim),
          transcendentals=0,
          bytes_accessed=int(2 * tokens * flat_dim * 2 + tokens * dim * 2),
      )
      if report_cost_estimate
      else None
  )
  with common.tpu_mesh_context():
    return pl.pallas_call(
        kernel_main,
        out_shape=jax.ShapeDtypeStruct((tokens, flat_dim), x_flat.dtype),
        in_specs=common.hbm_specs(3),
        out_specs=common.HBM_SPEC,
        cost_estimate=cost,
        compiler_params=pltpu.CompilerParams(vmem_limit_bytes=_vmem_limit_bytes()),
        interpret=interpret,
        name="ihc_post_fwd",
    )(x_flat, layer_out, post)


def _ihc_post_bwd_pallas(
    d_out_flat: jax.Array,
    layer_out: jax.Array,
    post: jax.Array,
    *,
    streams: int,
    dim: int,
    block_tokens: int,
    report_cost_estimate: bool,
    interpret: bool = False,
) -> tuple[jax.Array, jax.Array]:
  """Kernel 3/4: fused post-branch backward (`d_layer_out` and `d_post`).

  `d_x` from the identity residual equals `d_out_flat` directly, avoiding any
  `[tokens, k * dim]` read of `x` or write of `d_x_post` in this kernel.
  """
  tokens, flat_dim = d_out_flat.shape
  bt = min(block_tokens, tokens)

  def pipeline_body(step: pltpu.PipelineStep, d_out_ref, layer_out_ref, post_ref, d_lo_ref, d_post_ref):
    del step  # Unused.
    do_blk = d_out_ref[...]
    lo_f32 = layer_out_ref[...].astype(jnp.float32)
    p_f32 = post_ref[...].astype(jnp.float32)
    d_lo = jnp.zeros_like(lo_f32)
    d_post_cols = []
    for i in range(streams):
      do_i = do_blk[:, i * dim : (i + 1) * dim].astype(jnp.float32)
      d_lo = d_lo + p_f32[:, i : i + 1] * do_i
      d_post_cols.append(jnp.sum(do_i * lo_f32, axis=-1, keepdims=True))
    d_lo_ref[...] = d_lo.astype(d_lo_ref.dtype)
    d_post_ref[...] = jnp.concatenate(d_post_cols, axis=-1)

  kernel_main = pltpu.emit_pipeline(
      pipeline_body,
      grid=(tokens // bt,),
      in_specs=(
          common.token_block_spec((tokens, flat_dim), bt),
          common.token_block_spec((tokens, dim), bt),
          common.token_block_spec((tokens, streams), bt),
      ),
      out_specs=(
          common.token_block_spec((tokens, dim), bt),
          common.token_block_spec((tokens, streams), bt),
      ),
      dimension_semantics=common.PARALLEL_DIMENSION_SEMANTICS,
      _explicit_indices=True,
  )
  cost = (
      pl.CostEstimate(
          flops=int(4 * tokens * flat_dim),
          transcendentals=0,
          bytes_accessed=int(tokens * flat_dim * 2 + 2 * tokens * dim * 2),
      )
      if report_cost_estimate
      else None
  )
  with common.tpu_mesh_context():
    return pl.pallas_call(
        kernel_main,
        out_shape=(
            jax.ShapeDtypeStruct((tokens, dim), layer_out.dtype),
            jax.ShapeDtypeStruct((tokens, streams), jnp.float32),
        ),
        in_specs=common.hbm_specs(3),
        out_specs=common.hbm_specs(2),
        cost_estimate=cost,
        compiler_params=pltpu.CompilerParams(vmem_limit_bytes=_vmem_limit_bytes()),
        interpret=interpret,
        name="ihc_post_bwd",
    )(d_out_flat, layer_out, post)


def _ihc_pre_bwd_pallas(
    x_flat: jax.Array,
    hc_fn: jax.Array,
    hc_scale: jax.Array,
    hc_base: jax.Array,
    d_layer_in: jax.Array,
    d_post: jax.Array,
    d_out_flat: jax.Array,
    *,
    streams: int,
    dim: int,
    norm_eps: float,
    eps: float,
    post_magnitude: float,
    block_tokens: int,
    report_cost_estimate: bool,
    interpret: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
  """Kernel 4/4: fused pre-branch + gate VJP + identity-residual `d_x` sum.

  Hand-derived stream-by-stream FP32 VPU backward with `[2 * streams, flat_dim]`
  `(8, 128)`-aligned gate weights, eliminating in-kernel `jax.vjp` and all three
  skinny `precision=HIGHEST` 6-pass FP32 MXU matmuls.
  """
  tokens, flat_dim = x_flat.shape
  bt = min(block_tokens, tokens)
  d_chunk = min(IHC_DIM_CHUNK, dim)
  num_blocks = tokens // bt
  num_gates = 2 * streams
  inv_flat_dim = 1.0 / flat_dim
  hc_scale_2d = hc_scale.astype(jnp.float32).reshape(1, 2)
  hc_base_2d = hc_base.astype(jnp.float32).reshape(1, num_gates)
  hc_fn_t_f32 = hc_fn.astype(jnp.float32).T  # [2 * streams, flat_dim]

  def pipeline_body(
      step: pltpu.PipelineStep,
      x_ref,
      hc_fn_t_ref,
      hc_scale_ref,
      hc_base_ref,
      d_li_ref,
      d_post_ref,
      d_out_ref,
      d_x_ref,
      d_hc_fn_t_ref,
      d_hc_scale_ref,
      d_hc_base_ref,
  ):
    pid = step.index[0]
    hc_scale_f32 = hc_scale_ref[0]
    hc_base_f32 = hc_base_ref[0]
    d_post_f32 = d_post_ref[...].astype(jnp.float32)

    # Pass 1: accumulate RMS, gate projection, and d_pre vectorially across 128-lane chunks.
    sum_sq_vec = jnp.zeros((bt, d_chunk), dtype=jnp.float32)
    raw_vecs = [jnp.zeros((bt, d_chunk), dtype=jnp.float32) for _ in range(num_gates)]
    d_pre_vecs = [jnp.zeros((bt, d_chunk), dtype=jnp.float32) for _ in range(streams)]
    for d0 in range(0, dim, d_chunk):
      d_li_c = d_li_ref[:, d0 : d0 + d_chunk].astype(jnp.float32)
      for i in range(streams):
        sl = slice(i * dim + d0, i * dim + d0 + d_chunk)
        xi = x_ref[:, sl].astype(jnp.float32)
        w_chunk = hc_fn_t_ref[:, sl]
        sum_sq_vec = sum_sq_vec + xi * xi
        d_pre_vecs[i] = d_pre_vecs[i] + d_li_c * xi
        for j in range(num_gates):
          raw_vecs[j] = raw_vecs[j] + xi * w_chunk[j : j + 1, :]

    sum_sq = jnp.sum(sum_sq_vec, axis=-1, keepdims=True)
    raw_cols = [jnp.sum(rv, axis=-1, keepdims=True) for rv in raw_vecs]
    d_pre_cols = [jnp.sum(dv, axis=-1, keepdims=True) for dv in d_pre_vecs]

    rsqrt = jax.lax.rsqrt(sum_sq * inv_flat_dim + norm_eps)
    raw = jnp.concatenate(raw_cols, axis=-1)
    mixes = raw * rsqrt
    s_pre = jax.nn.sigmoid(mixes[:, :streams] * hc_scale_f32[0:1] + hc_base_f32[None, :streams])
    pre = s_pre + eps
    s_post = jax.nn.sigmoid(mixes[:, streams:] * hc_scale_f32[1:2] + hc_base_f32[None, streams:])

    d_pre = jnp.concatenate(d_pre_cols, axis=-1)
    d_pre_logits = d_pre * s_pre * (1.0 - s_pre)
    d_post_logits = (d_post_f32 * post_magnitude) * s_post * (1.0 - s_post)

    d_sc_0 = jnp.sum(d_pre_logits * mixes[:, :streams]).reshape(1, 1)
    d_sc_1 = jnp.sum(d_post_logits * mixes[:, streams:]).reshape(1, 1)
    d_sc = jnp.concatenate([d_sc_0, d_sc_1], axis=-1)
    d_bs = jnp.concatenate(
        [jnp.sum(d_pre_logits, axis=0, keepdims=True), jnp.sum(d_post_logits, axis=0, keepdims=True)],
        axis=-1,
    )

    d_mixes = jnp.concatenate(
        [d_pre_logits * hc_scale_f32[0:1], d_post_logits * hc_scale_f32[1:2]],
        axis=-1,
    )
    d_raw = d_mixes * rsqrt
    d_rsqrt = jnp.sum(d_mixes * raw, axis=-1, keepdims=True)
    d_x_rms_coeff = (-inv_flat_dim) * d_rsqrt * (rsqrt * rsqrt * rsqrt)

    @pl.when(pid == 0)
    def _init():
      d_hc_scale_ref[...] = jnp.zeros_like(d_hc_scale_ref)
      d_hc_base_ref[...] = jnp.zeros_like(d_hc_base_ref)
      for d0 in range(0, flat_dim, d_chunk):
        d_hc_fn_t_ref[:, d0 : d0 + d_chunk] = jnp.zeros((num_gates, d_chunk), dtype=jnp.float32)

    d_hc_scale_ref[...] += d_sc
    d_hc_base_ref[...] += d_bs

    # Pass 2: compute d_x and accumulate d_hc_fn_t in 128-lane VMEM chunks.
    for d0 in range(0, dim, d_chunk):
      d_li_c = d_li_ref[:, d0 : d0 + d_chunk].astype(jnp.float32)
      for i in range(streams):
        sl = slice(i * dim + d0, i * dim + d0 + d_chunk)
        xi = x_ref[:, sl].astype(jnp.float32)
        doi = d_out_ref[:, sl].astype(jnp.float32)
        w_chunk = hc_fn_t_ref[:, sl]
        d_xi = doi + pre[:, i : i + 1] * d_li_c + d_x_rms_coeff * xi
        d_fn_rows = []
        for j in range(num_gates):
          d_raw_j = d_raw[:, j : j + 1]
          d_xi = d_xi + d_raw_j * w_chunk[j : j + 1, :]
          d_fn_rows.append(jnp.sum(d_raw_j * xi, axis=0, keepdims=True))
        d_x_ref[:, sl] = d_xi.astype(d_x_ref.dtype)
        d_hc_fn_t_ref[:, sl] = d_hc_fn_t_ref[:, sl] + jnp.concatenate(d_fn_rows, axis=0)

  kernel_main = pltpu.emit_pipeline(
      pipeline_body,
      grid=(num_blocks,),
      in_specs=(
          common.token_block_spec((tokens, flat_dim), bt),
          common.whole(hc_fn_t_f32.shape),
          common.whole(hc_scale_2d.shape),
          common.whole(hc_base_2d.shape),
          common.token_block_spec((tokens, dim), bt),
          common.token_block_spec((tokens, streams), bt),
          common.token_block_spec((tokens, flat_dim), bt),
      ),
      out_specs=(
          common.token_block_spec((tokens, flat_dim), bt),
          common.whole(hc_fn_t_f32.shape),
          common.whole(hc_scale_2d.shape),
          common.whole(hc_base_2d.shape),
      ),
      dimension_semantics=common.SEQUENTIAL_DIMENSION_SEMANTICS,
      _explicit_indices=True,
  )
  cost = (
      pl.CostEstimate(
          flops=int(6 * tokens * flat_dim * num_gates + 8 * tokens * flat_dim),
          transcendentals=int(tokens * (num_gates + 1)),
          bytes_accessed=int(3 * tokens * flat_dim * 2 + tokens * dim * 2 + 2 * flat_dim * num_gates * 4),
      )
      if report_cost_estimate
      else None
  )
  with common.tpu_mesh_context():
    d_x, d_fn_t_out, d_sc_out, d_bs_out = pl.pallas_call(
        kernel_main,
        out_shape=(
            jax.ShapeDtypeStruct((tokens, flat_dim), x_flat.dtype),
            jax.ShapeDtypeStruct(hc_fn_t_f32.shape, jnp.float32),
            jax.ShapeDtypeStruct(hc_scale_2d.shape, jnp.float32),
            jax.ShapeDtypeStruct(hc_base_2d.shape, jnp.float32),
        ),
        in_specs=common.hbm_specs(7),
        out_specs=common.hbm_specs(4),
        cost_estimate=cost,
        compiler_params=pltpu.CompilerParams(vmem_limit_bytes=_vmem_limit_bytes()),
        interpret=interpret,
        name="ihc_pre_bwd",
    )(x_flat, hc_fn_t_f32, hc_scale_2d, hc_base_2d, d_layer_in, d_post, d_out_flat)
  return (
      d_x,
      d_fn_t_out.T.astype(hc_fn.dtype),
      d_sc_out.reshape(hc_scale.shape).astype(hc_scale.dtype),
      d_bs_out.reshape(hc_base.shape).astype(hc_base.dtype),
  )


def ihc_pre_and_post_sharded(
    x: jax.Array,
    hc_fn: jax.Array,
    hc_scale: jax.Array,
    hc_base: jax.Array,
    *,
    mesh: jax.sharding.Mesh,
    token_pspec: jax.sharding.PartitionSpec,
    streams: int,
    dim: int,
    norm_eps: float,
    eps: float,
    post_magnitude: float,
    report_cost_estimate: bool = False,
    interpret: bool = False,
):
  """Returns `(layer_input, apply_post_fn)` using shard_map-wrapped fused iHC Pallas kernels.

  `_pre_op` outputs `(layer_input, post, x_passthrough)` where `x_passthrough`
  aliases `x` at zero memory cost, and `_post_op` consumes `(x_passthrough,
  layer_out, post)`. In backward, `_post_op_bwd` returns `(d_out, d_layer_out,
  d_post)` directly to `_pre_op_bwd` without materializing any intermediate
  `d_x_post` buffer or separate HBM addition pass.
  """
  b_spec, s_spec = token_pspec[0], token_pspec[1]
  x_spec = jax.sharding.PartitionSpec(b_spec, s_spec, None, None)
  y_spec = jax.sharding.PartitionSpec(b_spec, s_spec, None)
  p_spec = jax.sharding.PartitionSpec(None)
  p2_spec = jax.sharding.PartitionSpec(None, None)

  if x.ndim != 4:
    raise ValueError(f"`ihc_pre_and_post_sharded` expects 4D `x` [B, S, K, D], got shape {x.shape}.")
  if x.dtype != jnp.bfloat16:
    raise ValueError(f"`ihc_pre_and_post_sharded` requires `bfloat16` inputs, got {x.dtype}.")
  if streams <= 0 or (2 * streams) % 8 != 0:
    raise ValueError(f"`streams` ({streams}) must be positive with `2 * streams` divisible by 8.")
  if x.shape[2] != streams or x.shape[3] != dim:
    raise ValueError(f"`x` trailing dims {x.shape[2:]} do not match (streams={streams}, dim={dim}).")
  if dim <= 0 or dim % IHC_DIM_CHUNK != 0:
    raise ValueError(f"`dim` ({dim}) must be a positive multiple of {IHC_DIM_CHUNK}.")
  if hc_fn.shape != (streams * dim, 2 * streams):
    raise ValueError(f"`hc_fn` shape {hc_fn.shape} must be {(streams * dim, 2 * streams)}.")
  if hc_scale.shape != (2,) or hc_base.shape != (2 * streams,):
    raise ValueError(f"`hc_scale` {hc_scale.shape} and `hc_base` {hc_base.shape} must be (2,) and {(2 * streams,)}.")

  def _axis_size(ax_entry) -> int:
    if ax_entry is None:
      return 1
    if isinstance(ax_entry, str):
      return int(mesh.shape.get(ax_entry, 1))
    prod = 1
    for sub_ax in ax_entry:
      if sub_ax is not None:
        prod *= int(mesh.shape.get(sub_ax, 1))
    return prod

  b_shards = _axis_size(b_spec)
  s_shards = _axis_size(s_spec)
  if x.shape[0] % b_shards != 0 or x.shape[1] % s_shards != 0:
    raise ValueError(f"`x` batch/seq {x.shape[:2]} must be divisible by shard counts ({b_shards}, {s_shards}).")
  local_tokens = (x.shape[0] // b_shards) * (x.shape[1] // s_shards)
  block_lcm = max(IHC_FWD_BLOCK_TOKENS, IHC_BWD_BLOCK_TOKENS)
  if local_tokens < block_lcm or local_tokens % IHC_FWD_BLOCK_TOKENS != 0 or local_tokens % IHC_BWD_BLOCK_TOKENS != 0:
    raise ValueError(
        f"Local token count ({local_tokens}) must be divisible by "
        f"IHC_FWD_BLOCK_TOKENS ({IHC_FWD_BLOCK_TOKENS}) and IHC_BWD_BLOCK_TOKENS ({IHC_BWD_BLOCK_TOKENS})."
    )

  reduce_axes = []
  for ax_entry in (b_spec, s_spec):
    if isinstance(ax_entry, str):
      if mesh.shape.get(ax_entry, 1) > 1:
        reduce_axes.append(ax_entry)
    elif isinstance(ax_entry, tuple):
      for sub_ax in ax_entry:
        if sub_ax is not None and mesh.shape.get(sub_ax, 1) > 1:
          reduce_axes.append(sub_ax)
  reduce_axes_tuple = tuple(reduce_axes)

  @jax.custom_vjp
  def _pre_op(x_in, fn_in, sc_in, bs_in):
    @functools.partial(
        jax.shard_map,
        mesh=mesh,
        in_specs=(x_spec, p2_spec, p_spec, p_spec),
        out_specs=(y_spec, y_spec),
        check_vma=False,
    )
    def _local_pre(xl, fnl, scl, bsl):
      lb, ls, lk, ld = xl.shape
      yl, postl = _ihc_pre_fwd_pallas(
          xl.reshape(lb * ls, lk * ld),
          fnl,
          scl,
          bsl,
          streams=streams,
          dim=dim,
          norm_eps=norm_eps,
          eps=eps,
          post_magnitude=post_magnitude,
          block_tokens=IHC_FWD_BLOCK_TOKENS,
          report_cost_estimate=report_cost_estimate,
          interpret=interpret,
      )
      return yl.reshape(lb, ls, ld), postl.reshape(lb, ls, lk)

    y_out, post_out = _local_pre(x_in, fn_in, sc_in, bs_in)
    return y_out, post_out, x_in

  def _pre_op_fwd(x_in, fn_in, sc_in, bs_in):
    y_out, post_out, x_pass = _pre_op(x_in, fn_in, sc_in, bs_in)
    return (y_out, post_out, x_pass), (x_in, fn_in, sc_in, bs_in)

  def _pre_op_bwd(res, cts):
    x_in, fn_in, sc_in, bs_in = res
    d_y, d_post, d_out_passthrough = cts

    @functools.partial(
        jax.shard_map,
        mesh=mesh,
        in_specs=(x_spec, p2_spec, p_spec, p_spec, y_spec, y_spec, x_spec),
        out_specs=(x_spec, p2_spec, p_spec, p_spec),
        check_vma=False,
    )
    def _local_pre_bwd(xl, fnl, scl, bsl, d_yl, d_postl, d_outl):
      lb, ls, lk, ld = xl.shape
      d_xl, d_fnl, d_scl, d_bsl = _ihc_pre_bwd_pallas(
          xl.reshape(lb * ls, lk * ld),
          fnl,
          scl,
          bsl,
          d_yl.reshape(lb * ls, ld),
          d_postl.reshape(lb * ls, lk),
          d_outl.reshape(lb * ls, lk * ld),
          streams=streams,
          dim=dim,
          norm_eps=norm_eps,
          eps=eps,
          post_magnitude=post_magnitude,
          block_tokens=IHC_BWD_BLOCK_TOKENS,
          report_cost_estimate=report_cost_estimate,
          interpret=interpret,
      )
      if reduce_axes_tuple:
        d_fnl = jax.lax.psum(d_fnl.astype(jnp.float32), reduce_axes_tuple).astype(fnl.dtype)
        d_scl = jax.lax.psum(d_scl.astype(jnp.float32), reduce_axes_tuple).astype(scl.dtype)
        d_bsl = jax.lax.psum(d_bsl.astype(jnp.float32), reduce_axes_tuple).astype(bsl.dtype)
      return d_xl.reshape(lb, ls, lk, ld), d_fnl, d_scl, d_bsl

    return _local_pre_bwd(x_in, fn_in, sc_in, bs_in, d_y, d_post, d_out_passthrough)

  _pre_op.defvjp(_pre_op_fwd, _pre_op_bwd)

  @jax.custom_vjp
  def _post_op(x_pass, layer_out_in, post_in):
    @functools.partial(
        jax.shard_map,
        mesh=mesh,
        in_specs=(x_spec, y_spec, y_spec),
        out_specs=x_spec,
        check_vma=False,
    )
    def _local_post(xl, lol, postl):
      lb, ls, lk, ld = xl.shape
      outl = _ihc_post_fwd_pallas(
          xl.reshape(lb * ls, lk * ld),
          lol.reshape(lb * ls, ld),
          postl.reshape(lb * ls, lk),
          streams=streams,
          dim=dim,
          block_tokens=IHC_FWD_BLOCK_TOKENS,
          report_cost_estimate=report_cost_estimate,
          interpret=interpret,
      )
      return outl.reshape(lb, ls, lk, ld)

    return _local_post(x_pass, layer_out_in, post_in)

  def _post_op_fwd(x_pass, layer_out_in, post_in):
    return _post_op(x_pass, layer_out_in, post_in), (layer_out_in, post_in)

  def _post_op_bwd(res, d_out):
    layer_out_in, post_in = res

    @functools.partial(
        jax.shard_map,
        mesh=mesh,
        in_specs=(x_spec, y_spec, y_spec),
        out_specs=(y_spec, y_spec),
        check_vma=False,
    )
    def _local_post_bwd(d_outl, lol, postl):
      lb, ls, lk, ld = d_outl.shape
      d_lol, d_postl = _ihc_post_bwd_pallas(
          d_outl.reshape(lb * ls, lk * ld),
          lol.reshape(lb * ls, ld),
          postl.reshape(lb * ls, lk),
          streams=streams,
          dim=dim,
          block_tokens=IHC_BWD_BLOCK_TOKENS,
          report_cost_estimate=report_cost_estimate,
          interpret=interpret,
      )
      return d_lol.reshape(lb, ls, ld), d_postl.reshape(lb, ls, lk)

    d_lo, d_post = _local_post_bwd(d_out, layer_out_in, post_in)
    return d_out, d_lo, d_post

  _post_op.defvjp(_post_op_fwd, _post_op_bwd)

  layer_input, post, x_passthrough = _pre_op(x, hc_fn, hc_scale, hc_base)

  def apply_post(layer_out: jax.Array) -> jax.Array:
    return _post_op(x_passthrough, layer_out, post)

  return layer_input, apply_post
