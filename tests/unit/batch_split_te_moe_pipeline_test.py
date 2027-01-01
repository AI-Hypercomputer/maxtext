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

"""CPU pipeline tests for `enable_batch_split=True` + `te_moe_block=True` (homogeneous & inhomogeneous)."""

# pylint: disable=protected-access,arguments-differ

from __future__ import annotations

import contextlib
from dataclasses import dataclass
import functools
import os
import sys
import types
from typing import Any, NamedTuple
from unittest import mock

# Ensure 4 host CPU devices before JAX initializes its backend.
_XLA_FLAGS = os.environ.get("XLA_FLAGS", "")
if "--xla_force_host_platform_device_count" not in _XLA_FLAGS:
  os.environ["XLA_FLAGS"] = f"{_XLA_FLAGS} --xla_force_host_platform_device_count=4".strip()

from absl.testing import absltest
from absl.testing import parameterized
from flax import nnx
from flax.linen import partitioning as nn_partitioning
import pytest
import jax
from jax import ad_checkpoint
import jax.numpy as jnp
from jax.sharding import AxisType, Mesh, NamedSharding, PartitionSpec as P
import numpy as np

from maxtext.common.common_types import MODEL_MODE_TRAIN, ShardMode
from maxtext.layers import batch_split
from maxtext.layers import batch_split_auto
from maxtext.layers import batch_split_inhomogeneous
from maxtext.layers import moe
from maxtext.layers import nnx_scan
from maxtext.layers import quantizations
from maxtext.layers import te_fp8_dense
from maxtext.utils import maxtext_utils

# ---------------------------------------------------------------------------
# Lightweight fake TE 3.1 batch-split backend matching design.md §3.1 exactly
# ---------------------------------------------------------------------------


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class _FakeTeRouteIn:
  topk_weights: jax.Array
  topk_idx: jax.Array
  expert_counts: jax.Array | None = None


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class _FakeTeRouteRes:
  recv_topk_weights: jax.Array
  token_counts: jax.Array
  handle_mem: jax.Array


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class _FakeTeRouteAg:
  recv_topk_weights: jax.Array
  token_counts: jax.Array
  handle_mem: jax.Array
  total_recv_tokens: jax.Array
  recv_capacity: jax.Array
  expert_counts: jax.Array | None = None


class _FakeTeExpertsAux(NamedTuple):
  counts: jax.Array | None
  has_overflow: jax.Array | None = None
  te_total_recv_tokens: jax.Array | None = None
  te_recv_capacity: jax.Array | None = None


def _fake_extract_route_residual(route_ag: _FakeTeRouteAg) -> _FakeTeRouteRes:
  return _FakeTeRouteRes(
      recv_topk_weights=route_ag.recv_topk_weights,
      token_counts=route_ag.token_counts,
      handle_mem=route_ag.handle_mem,
  )


def _fake_rebuild_route_ag(route_in: _FakeTeRouteIn, route_res: _FakeTeRouteRes) -> _FakeTeRouteAg:
  num_procs = route_res.recv_topk_weights.shape[0]
  sh_2d = getattr(jax.typeof(route_res.token_counts), "sharding", None)
  return _FakeTeRouteAg(
      recv_topk_weights=route_res.recv_topk_weights,
      token_counts=route_res.token_counts,
      handle_mem=route_res.handle_mem,
      total_recv_tokens=jnp.zeros((num_procs, 1), dtype=jnp.int32, out_sharding=sh_2d),
      recv_capacity=jnp.asarray(0, dtype=jnp.int32),
      expert_counts=route_in.expert_counts,
  )


def _fake_te_moe_module() -> types.ModuleType:
  mod = types.ModuleType(f"{batch_split.__package__}.batch_split_te_moe")
  mod.TeRouteIn = _FakeTeRouteIn
  mod.TeRouteRes = _FakeTeRouteRes
  mod.TeRouteAg = _FakeTeRouteAg
  mod.check_te_moe_batch_split_supported = lambda: None
  mod.extract_route_residual = _fake_extract_route_residual
  mod.rebuild_route_ag = _fake_rebuild_route_ag
  return mod


def _batch_axes_for_mesh(mesh: Mesh) -> tuple[str, ...]:
  return tuple(a for a in ("data", "fsdp", "expert") if mesh.shape.get(a, 1) > 1)


def _ep3_pspec(mesh: Mesh) -> P:
  axes = _batch_axes_for_mesh(mesh)
  return P(axes if len(axes) > 1 else (axes[0] if axes else None), None, None)


def _fake_fp8_dense_ops() -> te_fp8_dense.Fp8DenseOps:
  """Per-device FP8 dense ops with unquantized activations/gradients and the dequantized prefetched kernel."""

  def ident(t, _):
    return t, t

  def kernel_tensor(data, scale_inv, dq_dtype, _):
    k = (data.astype(jnp.float32) * scale_inv[0]).astype(dq_dtype)
    return k, k

  def gemm(lhs, rhs, contracting_dims):
    out = jax.lax.dot_general(lhs, rhs, (contracting_dims, ((), ())), preferred_element_type=jnp.float32)
    return out.astype(lhs.dtype)

  return te_fp8_dense.Fp8DenseOps(quantize_x=ident, quantize_grad=ident, kernel_tensor=kernel_tensor, gemm=gemm)


def _fake_prefetched_fp8_dense(x: jax.Array, kernel: jax.Array) -> jax.Array:
  """`x @ kernel` through `te_fp8_dense` (kernel FSDP/EP-sharded on dim 0), like the TE current-scaling hook."""
  mesh = jax.sharding.get_abstract_mesh()
  x_spec = _ep3_pspec(mesh)
  axes = te_fp8_dense.token_partial_axes(mesh, x_spec, 1)
  pk = te_fp8_dense.prefetch_fp8_kernel(kernel, mesh, P(x_spec[0], None), axes)
  return te_fp8_dense.prefetched_fp8_dense(
      x, pk, mesh, x_spec, num_contracting=1, ops=_fake_fp8_dense_ops(), partial_axes=axes
  )


def _ep2_pspec(mesh: Mesh) -> P:
  axes = _batch_axes_for_mesh(mesh)
  return P(axes if len(axes) > 1 else (axes[0] if axes else None), None)


def _make_fake_te_ffn(use_mxfp8: bool, dtype: jnp.dtype, *, explicit: bool = False):
  """Returns a `@custom_vjp` SwiGLU FFN matching TE's checkpoint names and FP8->BF16 cotangent rule."""

  @functools.partial(jax.custom_vjp, nondiff_argnums=())
  def _ffn(x_val, x_scale, recv_w, wi, wo):
    x_bf16 = x_val.astype(dtype)
    if use_mxfp8 and x_scale is not None:
      # Deterministic scale decode keeping exact numerical match between fwd and bwd.
      x_bf16 = x_bf16 * jnp.repeat(x_scale.astype(jnp.float32), x_bf16.shape[-1] // x_scale.shape[-1], axis=-1).astype(
          dtype
      )
    h = jnp.einsum("prh,hdm->prdm", x_bf16, wi.astype(dtype))
    gate, up = h[..., 0, :], h[..., 1, :]
    inter = jax.nn.silu(gate) * up * recv_w[..., None].astype(dtype)
    return jnp.einsum("prm,mh->prh", inter, wo.astype(dtype))

  def _ffn_fwd(x_val, x_scale, recv_w, wi, wo):
    x_val_c = ad_checkpoint.checkpoint_name(x_val, "te_moe_dispatch_remat_location")
    x_scale_c = ad_checkpoint.checkpoint_name(x_scale, "te_moe_dispatch_remat_location") if x_scale is not None else None
    x_bf16 = x_val_c.astype(dtype)
    if use_mxfp8 and x_scale_c is not None:
      scale_exp = jnp.repeat(x_scale_c.astype(jnp.float32), x_bf16.shape[-1] // x_scale_c.shape[-1], axis=-1).astype(
          dtype
      )
      x_bf16 = x_bf16 * scale_exp
    h = jnp.einsum("prh,hdm->prdm", x_bf16, wi.astype(dtype))
    gate = ad_checkpoint.checkpoint_name(h[..., 0, :], "moe_mlpwi_0")
    up = ad_checkpoint.checkpoint_name(h[..., 1, :], "moe_mlpwi_1")
    inter_unweighted = jax.nn.silu(gate) * up
    inter = inter_unweighted * recv_w[..., None].astype(dtype)
    out = ad_checkpoint.checkpoint_name(jnp.einsum("prm,mh->prh", inter, wo.astype(dtype)), "moe_mlpwo")
    return out, (x_val_c, x_scale_c, gate, up, recv_w, wi, wo)

  def _ffn_bwd(res, g_out):
    x_val_c, x_scale_c, gate, up, recv_w, wi, wo = res
    x_bf16 = x_val_c.astype(dtype)
    if use_mxfp8 and x_scale_c is not None:
      scale_exp = jnp.repeat(x_scale_c.astype(jnp.float32), x_bf16.shape[-1] // x_scale_c.shape[-1], axis=-1).astype(
          dtype
      )
      x_bf16 = x_bf16 * scale_exp
    sig = jax.nn.sigmoid(gate.astype(jnp.float32)).astype(dtype)
    silu_g = gate * sig
    inter_unweighted = silu_g * up
    inter = inter_unweighted * recv_w[..., None].astype(dtype)

    def _cot_sh(arr):
      if not explicit:
        return None
      sh = jax.typeof(arr).sharding
      if isinstance(sh, NamedSharding) and sh.spec.reduced:
        return NamedSharding(sh.mesh, P(*sh.spec.partitions, unreduced=sh.spec.reduced))
      return sh

    def _for_dx(arr):
      if not explicit:
        return arr
      sh = jax.typeof(arr).sharding
      if isinstance(sh, NamedSharding) and any(a is not None for a in sh.spec.partitions):
        return jax.sharding.reshard(arr, P(*(None,) * arr.ndim))
      return arr

    wo_sh = _cot_sh(wo)
    wi_sh = _cot_sh(wi)
    inter_sh = jax.typeof(inter).sharding if explicit else None
    x_sh = jax.typeof(x_bf16).sharding if explicit else None
    d_wo = jnp.einsum("prm,prh->mh", inter, g_out, out_sharding=wo_sh).astype(wo.dtype)
    d_inter = jnp.einsum("prh,mh->prm", g_out, _for_dx(wo.astype(dtype)), out_sharding=inter_sh)
    d_recv_w = jnp.sum(d_inter.astype(jnp.float32) * inter_unweighted.astype(jnp.float32), axis=-1)
    d_inter_uw = d_inter * recv_w[..., None].astype(dtype)

    d_up = d_inter_uw * silu_g
    dsilu = (sig.astype(jnp.float32) * (1.0 + gate.astype(jnp.float32) * (1.0 - sig.astype(jnp.float32)))).astype(dtype)
    d_gate = d_inter_uw * up * dsilu
    d_h = jnp.stack([d_gate, d_up], axis=-2)
    d_wi = jnp.einsum("prh,prdm->hdm", x_bf16, d_h, out_sharding=wi_sh).astype(wi.dtype)
    # Emit exact bfloat16 d_sorted_x even when primal x_val is float8_e4m3fn!
    d_x = jnp.einsum("prdm,hdm->prh", d_h, _for_dx(wi.astype(dtype)), out_sharding=x_sh).astype(dtype)
    return d_x, None, d_recv_w, d_wi, d_wo

  _ffn.defvjp(_ffn_fwd, _ffn_bwd)
  return _ffn


class _FakeTeRoutedMoE(nnx.Module):
  """Minimal RoutedMoE stub exposing both `_te_moe_block` semantics and TE batch-split primitives."""

  def __init__(
      self,
      cfg,
      mesh: Mesh,
      *,
      rngs: nnx.Rngs,
      recorded_calls: dict[str, Any] | None = None,
      forbid_monolithic: bool = False,
      non_diff_dispatch: bool = False,
  ):
    self.config = cfg
    self._forbid_monolithic = forbid_monolithic
    self._non_diff_dispatch = non_diff_dispatch
    self.mesh = mesh
    self.num_experts = cfg.num_experts
    self.num_experts_per_tok = cfg.num_experts_per_tok
    self.dtype = cfg.dtype
    self.recorded_calls = recorded_calls
    H = cfg.emb_dim
    M = cfg.moe_mlp_dim
    E = cfg.num_experts
    k1, k2, k3 = jax.random.split(rngs.params(), 3)
    self.gate_kernel = nnx.Param(jax.random.normal(k1, (H, E), cfg.weight_dtype) * 0.2)
    self.wi = nnx.Param(jax.random.normal(k2, (H, 2, M), cfg.weight_dtype) * 0.2)
    self.wo = nnx.Param(jax.random.normal(k3, (M, H), cfg.weight_dtype) * 0.2)

  def should_update_load_balance(self) -> bool:
    return bool(self.config.routed_bias and self.config.routed_bias_update_rate > 0.0)

  def _use_mxfp8(self) -> bool:
    return getattr(self.config, "te_gmm_quantization", "") == "te_mxfp8"

  def _recv_cap(self) -> int:
    return int(getattr(self.config, "fake_recv_capacity", 1024))

  def _route_impl(self, inputs: jax.Array):
    """Computes deterministic top-k routing weights, indices, and counts."""
    E = self.num_experts
    K = self.num_experts_per_tok
    logits = jnp.einsum("bsh,he->bse", inputs, self.gate_kernel[...].astype(inputs.dtype)).astype(jnp.float32)
    probs = jax.nn.softmax(logits, axis=-1)
    # Deterministic top-k indices (sorted descending).
    topk_w, topk_idx = jax.lax.top_k(probs, K)
    topk_idx = topk_idx.astype(jnp.int32)
    topk_w = topk_w.astype(jnp.float32)
    counts = (
        jnp.sum(jax.nn.one_hot(topk_idx, E, dtype=jnp.int32), axis=(0, 1, 2))
        if (self.config.routed_bias and self.config.routed_bias_update_rate > 0.0)
        else None
    )
    seq_lb = None
    if self.config.load_balance_loss_weight > 0.0:
      p_mean = jnp.mean(probs, axis=(0, 1))
      seq_lb = (self.config.load_balance_loss_weight * jnp.sum(p_mean * p_mean)).astype(self.dtype)
    return inputs, _FakeTeRouteIn(topk_weights=topk_w, topk_idx=topk_idx, expert_counts=counts), seq_lb

  def _dispatch_impl(self, moe_inputs: jax.Array, route_in: _FakeTeRouteIn, precomputed_meta=None):
    """Packs and optionally FP8-quantizes tokens with fake TE route metadata."""
    # Global view: [num_procs, local_rows, H], sharded on batch_axes along dim 0.
    B, S, H = moe_inputs.shape
    K = self.num_experts_per_tok
    ep3 = NamedSharding(self.mesh, _ep3_pspec(self.mesh))
    ep2 = NamedSharding(self.mesh, _ep2_pspec(self.mesh))
    # Pack [B, S, H] -> [B, S*K, H] (each token replicated K times with its topk weight).
    x_rep = jnp.repeat(moe_inputs, K, axis=1)
    w_flat = route_in.topk_weights.reshape(B, S * K)
    # Per-rank total_recv_tokens: encode larger demand on second half of batch when testing overflow!
    base_tok = jnp.asarray(S * K, dtype=jnp.int32)
    bump = jnp.asarray(getattr(self.config, "fake_overflow_mb1_bump", 0), dtype=jnp.int32)
    # Detect whether this slice contains larger values (testing asymmetric MB0 vs MB1 recv counts).
    has_big = jnp.any(moe_inputs > 2.5).astype(jnp.int32)
    sh3 = ep3 if self.config.shard_mode == ShardMode.EXPLICIT else None
    sh2 = ep2 if self.config.shard_mode == ShardMode.EXPLICIT else None
    total_recv = jnp.full((B, 1), base_tok + has_big * bump, dtype=jnp.int32, out_sharding=sh2)
    token_counts = jnp.full((B, 2), (S * K) // 2, dtype=jnp.int32, out_sharding=sh2)
    handle_mem = jnp.full((B, 4), 7, dtype=jnp.uint8, out_sharding=sh2)
    recv_cap = jnp.asarray(self._recv_cap(), dtype=jnp.int32)
    if self._use_mxfp8():
      x_val = x_rep.astype(jnp.float8_e4m3fn)
      x_scale = jnp.ones((B, S * K, max(1, H // 4)), dtype=jnp.float8_e8m0fnu, out_sharding=sh3)
      x_val = jax.lax.with_sharding_constraint(x_val, ep3)
      x_scale = jax.lax.with_sharding_constraint(x_scale, ep3)
    else:
      x_val = jax.lax.with_sharding_constraint(x_rep, ep3)
      x_scale = None
    w_flat = jax.lax.with_sharding_constraint(w_flat, ep2)
    token_counts = jax.lax.with_sharding_constraint(token_counts, ep2)
    handle_mem = jax.lax.with_sharding_constraint(handle_mem, ep2)
    total_recv = jax.lax.with_sharding_constraint(total_recv, ep2)
    if precomputed_meta is not None:
      route_ag = _fake_rebuild_route_ag(route_in, precomputed_meta)
    else:
      route_ag = _FakeTeRouteAg(
          recv_topk_weights=w_flat,
          token_counts=token_counts,
          handle_mem=handle_mem,
          total_recv_tokens=total_recv,
          recv_capacity=recv_cap,
          expert_counts=route_in.expert_counts,
      )
    return x_val, x_scale, route_ag

  def _combine_impl(self, y_partial: jax.Array, moe_inputs_ref: jax.Array) -> jax.Array:
    B, S, H = moe_inputs_ref.shape
    K = self.num_experts_per_tok
    return jnp.sum(y_partial.reshape(B, S, K, H), axis=2).astype(self.dtype)

  def __call__(self, inputs: jax.Array, *, model_mode=MODEL_MODE_TRAIN, out_sharding=None, **_kwargs):
    tr = batch_split_auto.active_trace()
    if tr is not None:
      return tr.boundary(self, {"inputs": inputs, "model_mode": model_mode, "out_sharding": out_sharding})
    moe_in, route_in, seq_lb = self._route_impl(inputs)
    x_val, x_scale, route_ag = self._dispatch_impl(moe_in, route_in)
    ffn = _make_fake_te_ffn(self._use_mxfp8(), self.dtype, explicit=self.config.shard_mode == ShardMode.EXPLICIT)
    y_part = ffn(x_val, x_scale, route_ag.recv_topk_weights, self.wi[...], self.wo[...])
    out = self._combine_impl(y_part, moe_in)
    bias_upd = (
        self.batch_split_finalize_bias_updates(route_in.expert_counts) if route_in.expert_counts is not None else None
    )
    return out, seq_lb, (route_ag.total_recv_tokens, route_ag.recv_capacity, bias_upd)

  def batch_split_route(self, inputs, gate_inputs=None, input_ids=None, token_mask=None):
    del gate_inputs, input_ids, token_mask
    return self._route_impl(inputs)

  def batch_split_dispatch(
      self, moe_inputs, route_in, *, precomputed_meta=None, precomputed_w_recv=None, defer_dequant=False
  ):
    """Dispatches tokens (optionally wrapped in a non-differentiable JVP guard)."""
    del precomputed_w_recv, defer_dequant
    if self.recorded_calls is not None:
      self.recorded_calls["dispatch_remat_traced" if precomputed_meta is not None else "dispatch_fwd_traced"] = True
    if self._non_diff_dispatch:

      @jax.custom_jvp
      def _ffi_guard(x_in):
        return x_in

      @_ffi_guard.defjvp
      def _ffi_guard_jvp(primals, tangents):
        del primals, tangents
        raise NotImplementedError("TE ep_prepare_and_dispatch_fwd has no JVP rule")

      moe_inputs = _ffi_guard(moe_inputs)
    return self._dispatch_impl(moe_inputs, route_in, precomputed_meta=precomputed_meta)

  def batch_split_experts(
      self,
      moe_inputs_ref,
      x_val_ag,
      x_scale_ag,
      route_ag,
      input_ids=None,
      return_wgrad_hooks=False,
      *,
      fsdp_weights_prefetched: bool = False,
      wgrad_partial_sinks=None,
  ):
    """Runs the fake TE expert FFN and returns capacity-tagged aux.

    Mirrors the TE single-reduction wgrad contract: with `wgrad_partial_sinks` the weights get no gradient and
    each sink's cotangent is this microbatch's share of the weight grad; with `return_wgrad_hooks` the zero
    carriers' cotangents (the other microbatch's partials, summed over the leading axis) add into the weight grad.
    """
    del moe_inputs_ref, input_ids
    if self.recorded_calls is not None:
      self.recorded_calls["fsdp_weights_prefetched"] = fsdp_weights_prefetched
    wi, wo = self.wi[...], self.wo[...]
    wi_eff, wo_eff = wi, wo
    if wgrad_partial_sinks is not None:
      if self.recorded_calls is not None:
        self.recorded_calls["wgrad_partial_sinks"] = True
      sink_wi, sink_wo = wgrad_partial_sinks
      wi_eff = jax.lax.stop_gradient(wi) + self._like(jnp.mean(sink_wi.astype(wi.dtype), axis=0), wi)
      wo_eff = jax.lax.stop_gradient(wo) + self._like(jnp.mean(sink_wo.astype(wo.dtype), axis=0), wo)
    ffn = _make_fake_te_ffn(self._use_mxfp8(), self.dtype, explicit=self.config.shard_mode == ShardMode.EXPLICIT)
    y_part = ffn(x_val_ag, x_scale_ag, route_ag.recv_topk_weights, wi_eff, wo_eff)
    aux = _FakeTeExpertsAux(
        counts=route_ag.expert_counts,
        has_overflow=None,
        te_total_recv_tokens=route_ag.total_recv_tokens,
        te_recv_capacity=route_ag.recv_capacity,
    )
    if return_wgrad_hooks:
      parts = self.batch_split_wgrad_partial_sds(fsdp_weights_prefetched=fsdp_weights_prefetched)
      if parts is None:
        return y_part, None, aux, ()
      if self.recorded_calls is not None:
        self.recorded_calls["wgrad_hooks"] = True
      carriers = tuple(
          self._pin(jnp.broadcast_to((w - jax.lax.stop_gradient(w))[None].astype(p.dtype), p.shape), p.sharding)
          for w, p in zip((wi, wo), parts)
      )
      return y_part, None, aux, ((wi, carriers[0]), (wo, carriers[1]))
    return y_part, None, aux

  def _pin(self, x: jax.Array, sharding: NamedSharding) -> jax.Array:
    """Pins `x` to `sharding` (explicit reshard, or a sharding constraint in auto mode)."""
    if self.config.shard_mode == ShardMode.EXPLICIT:
      return jax.sharding.reshard(x, sharding)
    return jax.lax.with_sharding_constraint(x, sharding)

  def _like(self, x: jax.Array, ref: jax.Array) -> jax.Array:
    """Reshards `x` to `ref`'s explicit sharding (no-op in auto mode)."""
    if self.config.shard_mode == ShardMode.EXPLICIT:
      return jax.sharding.reshard(x, jax.typeof(ref).sharding)
    return x

  def batch_split_wgrad_partial_sds(self, *, fsdp_weights_prefetched: bool = False):
    """Unreduced `(wi, wo)` partial specs `[fsdp, *w.shape]` when the expert weight grads reduce over FSDP."""
    fsdp = self.mesh.shape.get("fsdp", 1)
    if fsdp_weights_prefetched or fsdp <= 1:
      return None
    return tuple(
        jax.ShapeDtypeStruct(
            (fsdp, *w.shape), self.dtype, sharding=NamedSharding(self.mesh, P("fsdp", *([None] * w.ndim)))
        )
        for w in (self.wi[...], self.wo[...])
    )

  def batch_split_combine(self, y_partial, moe_inputs_ref, route_ag=None, *, prequantized=False):
    del route_ag, prequantized
    return self._combine_impl(y_partial, moe_inputs_ref)

  def batch_split_combine_bwd(self, g_out, moe_inputs_ref, route_ag=None, *, defer_dequant=False):
    del route_ag, defer_dequant
    del moe_inputs_ref
    return jnp.repeat(g_out.astype(self.dtype), self.num_experts_per_tok, axis=1)

  def batch_split_dispatch_bwd(self, moe_inputs, route_in, g_x_val_ag, g_route_ag_diff, route_ag=None):
    del route_in, route_ag
    B, S, H = moe_inputs.shape
    K = self.num_experts_per_tok
    d_x = jnp.sum(g_x_val_ag.reshape(B, S, K, H), axis=2).astype(self.dtype)
    (d_recv_w,) = g_route_ag_diff
    d_topk_w = d_recv_w.reshape(B, S, K).astype(jnp.float32)
    return d_x, (d_topk_w,)

  def batch_split_finalize_bias_updates(self, summed_expert_counts):
    if summed_expert_counts is None:
      return None
    mean_c = jnp.mean(summed_expert_counts.astype(jnp.float32))
    return jnp.sign(mean_c - summed_expert_counts.astype(jnp.float32)) * self.config.routed_bias_update_rate


class _FakeTeDecoderLayer(nnx.Module):
  """DeepSeek-style decoder layer (pre-proj + shared MLP + TE RoutedMoE + capacity sowing)."""

  def __init__(
      self,
      cfg,
      mesh: Mesh,
      *,
      rngs: nnx.Rngs,
      non_additive_post: bool = False,
      recorded_calls: dict[str, Any] | None = None,
  ):
    self.config = cfg
    self.mesh = mesh
    self.non_additive_post = non_additive_post
    H = cfg.emb_dim
    k1, k2 = jax.random.split(rngs.params(), 2)
    self.pre_proj = nnx.Param(jax.random.normal(k1, (H, H), cfg.weight_dtype) * 0.2)
    self.shared_proj = nnx.Param(jax.random.normal(k2, (H, H), cfg.weight_dtype) * 0.15)
    self.routed_experts = _FakeTeRoutedMoE(cfg, mesh, rngs=rngs, recorded_calls=recorded_calls)

  def __call__(self, inputs, model_mode=MODEL_MODE_TRAIN):
    inputs = ad_checkpoint.checkpoint_name(inputs, "decoder_layer_input")
    if getattr(self.config, "fake_fp8_dense", False):
      dense = _fake_prefetched_fp8_dense
    else:
      dense = functools.partial(jnp.einsum, "bsh,hf->bsf")
    h = inputs + ad_checkpoint.checkpoint_name(dense(inputs, self.pre_proj[...].astype(inputs.dtype)), "out_proj")
    shared = dense(h, self.shared_proj[...].astype(inputs.dtype))
    routed, lb_loss, aux = self.routed_experts(h, model_mode=model_mode)
    total_recv, recv_cap, bias_updates = aux
    if lb_loss is not None:
      self.sow(nnx.Intermediate, "moe_lb_loss", lb_loss)
    self.sow(nnx.Intermediate, "te_moe_total_recv_tokens", total_recv)
    self.sow(nnx.Intermediate, "te_moe_recv_capacity_per_rank", recv_cap)
    self.sow(nnx.Intermediate, "te_moe_capacity_overflow", jnp.any(total_recv > recv_cap))
    if bias_updates is not None:
      self.sow(nnx.Intermediate, "moe_bias_updates", bias_updates)
    mlp_sum = routed + shared
    if self.non_additive_post:
      return h + mlp_sum * jnp.asarray(0.75, dtype=inputs.dtype)
    return h + mlp_sum


class _FakeHybridTeBlock(nnx.Module):
  """Two-stage named inhomogeneous block (stage_a + stage_b) using TE RoutedMoE."""

  def __init__(self, cfg, mesh: Mesh, *, rngs: nnx.Rngs, recorded_calls: dict[str, Any] | None = None):
    self.config = cfg
    self.stage_a = _FakeTeDecoderLayer(cfg, mesh, rngs=rngs, non_additive_post=True, recorded_calls=recorded_calls)
    self.stage_b = _FakeTeDecoderLayer(cfg, mesh, rngs=rngs, non_additive_post=False, recorded_calls=recorded_calls)

  def prefetch_sublayer_names(self):
    return ("stage_a", "stage_b")

  def __call__(self, inputs, model_mode=MODEL_MODE_TRAIN):
    h = self.stage_a(inputs, model_mode=model_mode)
    return self.stage_b(h, model_mode=model_mode)


def _make_cfg(
    *,
    ep: int = 4,
    fsdp: int = 1,
    shard_mode: ShardMode = ShardMode.AUTO,
    prefetch_fsdp_weights: bool = False,
    te_gmm_quantization: str = "te_mxfp8",
    te_moe_dispatch_remat_location: str = "remat",
    decoder_layer_input: str = "device",
    load_balance_loss_weight: float = 0.0,
    routed_bias_update_rate: float = 0.001,
    fake_recv_capacity: int = 1024,
    fake_overflow_mb1_bump: int = 0,
    te_fp8_prefetch_dense: bool = False,
    fake_fp8_dense: bool = False,
    batch_split_recompute_moe_input: bool = False,
):
  """Constructs a minimal config namespace for TE MoE pipeline unit tests."""
  rules = (
      ("activation_batch", ("data", "fsdp", "expert")),
      ("activation_norm_length", None),
      ("activation_embed", None),
      ("embed", ("fsdp", "expert")),
      ("mlp", None),
      ("exp", "expert"),
  )
  return types.SimpleNamespace(
      hardware="gpu",
      dtype=jnp.bfloat16,
      weight_dtype=jnp.float32,
      emb_dim=8,
      moe_mlp_dim=8,
      num_experts=4,
      num_experts_per_tok=2,
      sparse_matmul=True,
      use_ring_of_experts=False,
      te_moe_block=True,
      te_gmm_quantization=te_gmm_quantization,
      prefuse_moe_weights=True,
      moe_unsliced_prefused_wi=False,
      moe_routed_output="remat",
      enable_batch_split=True,
      prefetch_fsdp_weights=prefetch_fsdp_weights,
      prefetch_fsdp_defer_grad_reduce_scatter=prefetch_fsdp_weights,
      prefetch_fsdp_fp8_weights=False,
      shard_mode=shard_mode,
      debug_sharding=False,
      scan_layers=True,
      param_scan_axis=0,
      remat_policy="custom",
      decoder_layer_input=decoder_layer_input,
      te_moe_dispatch_remat_location=te_moe_dispatch_remat_location,
      moe_mlpwi_0="remat",
      moe_mlpwi_1="remat",
      moe_mlpwo="remat",
      load_balance_loss_weight=load_balance_loss_weight,
      routed_bias=routed_bias_update_rate > 0.0,
      routed_bias_update_rate=routed_bias_update_rate,
      check_vma=False,
      logical_axis_rules=rules,
      ici_expert_parallelism=ep,
      ici_fsdp_parallelism=fsdp,
      ici_data_parallelism=1,
      dcn_data_parallelism=1,
      dcn_fsdp_parallelism=1,
      dcn_expert_parallelism=1,
      gradient_accumulation_steps=1,
      moe_exclude_padding_from_routing=False,
      fake_recv_capacity=fake_recv_capacity,
      fake_overflow_mb1_bump=fake_overflow_mb1_bump,
      te_fp8_prefetch_dense=te_fp8_prefetch_dense,
      fake_fp8_dense=fake_fp8_dense,
      batch_split_recompute_moe_input=batch_split_recompute_moe_input,
  )


def _make_mesh(ep: int, fsdp: int, shard_mode: ShardMode) -> Mesh:
  devs = np.array(jax.devices()[: ep * fsdp]).reshape((1, fsdp, ep))
  if shard_mode == ShardMode.EXPLICIT:
    return Mesh(devs, ("data", "fsdp", "expert"), axis_types=(AxisType.Explicit, AxisType.Explicit, AxisType.Explicit))
  return Mesh(devs, ("data", "fsdp", "expert"))


def _remat_policy(cfg):
  save_names = []
  offload_names = []
  for attr in ("decoder_layer_input", "te_moe_dispatch_remat_location", "moe_mlpwi_0", "moe_mlpwi_1", "moe_mlpwo"):
    loc = getattr(cfg, attr, "remat")
    if loc == "device":
      save_names.append(attr)
    elif loc == "offload":
      offload_names.append(attr)
  return jax.checkpoint_policies.save_and_offload_only_these_names(
      names_which_can_be_saved=save_names,
      names_which_can_be_offloaded=offload_names,
      offload_src="device",
      offload_dst="pinned_host",
  )


def _build_scanned_stack(layer_ctor, length: int):
  @nnx.vmap(in_axes=(0,), out_axes=0)
  def _make(keys):
    return layer_ctor(nnx.Rngs(params=keys))

  keys = jax.random.split(jax.random.PRNGKey(42), length)
  return _make(keys)


def _shard_tree(tree, mesh: Mesh, shard_mode: ShardMode, *, fsdp_on_dim1: bool = False):
  if shard_mode != ShardMode.EXPLICIT:
    return tree

  def _put(x):
    if fsdp_on_dim1 and x.ndim == 3 and mesh.shape.get("fsdp", 1) > 1 and x.shape[1] % mesh.shape["fsdp"] == 0:
      return jax.device_put(x, NamedSharding(mesh, P(None, "fsdp", None)))
    return jax.device_put(x, NamedSharding(mesh, P()))

  return jax.tree.map(_put, tree)


def _iter_eqns(jaxpr):
  """Yields every equation of a (closed) jaxpr, recursing into sub-jaxprs (scan, pjit, remat, custom VJP)."""
  jaxpr = getattr(jaxpr, "jaxpr", jaxpr)
  for eqn in jaxpr.eqns:
    yield eqn
    for val in eqn.params.values():
      for item in val if isinstance(val, (tuple, list)) else (val,):
        if hasattr(item, "eqns") or hasattr(getattr(item, "jaxpr", None), "eqns"):
          yield from _iter_eqns(item)


def _phase_segments(events: list[str]) -> list[list[str]]:
  """Splits backward trace events (from the first combine_bwd on) into per-phase segments at each barrier."""
  segments, cur = [], []
  for ev in events[events.index("comb") :]:
    if ev == "barrier":
      segments.append(cur)
      cur = []
    else:
      cur.append(ev)
  segments.append(cur)
  return segments


def _make_trace_spies(events: list[str], bundles: list[Any], barrier_avals: list[tuple] | None = None):
  """Wraps `_eval_jaxpr_flat` / `_phase_barrier` to log combine_bwd, dispatch remat and barrier trace order.

  `barrier_avals` (when given) collects the `(shape, dtype)` of every leaf passed through a phase barrier.
  """
  orig_eval = batch_split._eval_jaxpr_flat
  orig_barrier = batch_split._phase_barrier

  def spy_eval(closed_jaxpr, *args):
    if bundles and closed_jaxpr is bundles[0].combine_bwd:
      events.append("comb")
    elif bundles and closed_jaxpr is bundles[0].dispatch_fwd:
      events.append("disp")
    return orig_eval(closed_jaxpr, *args)

  def spy_barrier(tree):
    events.append("barrier")
    if barrier_avals is not None:
      barrier_avals.extend((tuple(x.shape), np.dtype(x.dtype)) for x in jax.tree_util.tree_leaves(tree))
    return orig_barrier(tree)

  return spy_eval, spy_barrier


class BatchSplitTeMoePipelineTest(parameterized.TestCase):
  """Tests batch_split & batch_split_inhomogeneous TE MoE hooks end-to-end on 4 CPU devices."""

  def _patch_fake_te(self):
    fake_mod = _fake_te_moe_module()
    return (
        mock.patch.dict(sys.modules, {f"{batch_split.__package__}.batch_split_te_moe": fake_mod}),
        mock.patch.object(batch_split_auto, "_is_routed_moe", side_effect=lambda m: isinstance(m, _FakeTeRoutedMoE)),
        mock.patch.object(moe, "BatchSplitExpertsAux", _FakeTeExpertsAux),
    )

  def _run_and_compare(
      self,
      cfg,
      mesh: Mesh,
      *,
      length: int = 3,
      non_additive_post: bool = False,
      hybrid: bool = False,
      x_override: jax.Array | None = None,
      capture_bundle: list | None = None,
      jaxpr_out: list | None = None,
      trace_only: bool = False,
  ):
    """Runs both reference scanned layers and batch-split, returning losses, grads, and intermediates.

    With `trace_only`, only appends the batch-split jaxpr to `jaxpr_out` (no reference, compile or execution).
    """
    recorded: dict[str, Any] = {}

    def _ctor(r):
      if hybrid:
        return _FakeHybridTeBlock(cfg, mesh, rngs=r, recorded_calls=recorded)
      return _FakeTeDecoderLayer(cfg, mesh, rngs=r, non_additive_post=non_additive_post, recorded_calls=recorded)

    ctor = _ctor
    stack = _build_scanned_stack(ctor, length)
    gd, params, state = nnx.split(stack, nnx.Param, ...)
    params = _shard_tree(params, mesh, cfg.shard_mode, fsdp_on_dim1=True)
    state = _shard_tree(state, mesh, cfg.shard_mode)

    global_batch = 8  # 2 per device across 4 devices -> 1 per microbatch
    seq_len = 4
    if x_override is not None:
      x = x_override
    else:
      x = jax.random.normal(jax.random.PRNGKey(7), (global_batch, seq_len, cfg.emb_dim), cfg.dtype) * 0.5
    x = jax.device_put(x, NamedSharding(mesh, _ep3_pspec(mesh)))
    policy = _remat_policy(cfg)

    def _run(use_bs: bool):
      def loss_fn(p, x_in):
        layers = nnx.merge(gd, p, state, copy=True)
        if use_bs:
          inhom_stages = batch_split_inhomogeneous.sublayer_stages(layers, config=cfg)
          if inhom_stages is not None:
            res = batch_split_inhomogeneous.apply_layers_with_batch_split(
                layers, inhom_stages, x_in, length=length, mesh=mesh, config=cfg, remat_policy=policy, prevent_cse=False
            )
          else:
            res = batch_split.apply_layers_with_batch_split(
                layers, x_in, length=length, mesh=mesh, config=cfg, remat_policy=policy, prevent_cse=False
            )
          if res is None:
            raise AssertionError("TE MoE batch_split unexpectedly fell back to regular scan!")
          y = res[0]
        else:
          y = nnx_scan.apply_scanned_layers(
              layers, x_in, length=length, param_scan_axis=0, apply_fn=lambda lyr, carry: lyr(carry), remat=True
          )
        inter = nnx.pop(layers, nnx.Intermediate)
        inter_dict = inter.to_pure_dict() if len(inter) > 0 else {}
        loss = jnp.mean(y.astype(jnp.float32) ** 2)
        lb_vals = maxtext_utils.collect_intermediates_by_suffix(inter_dict, "moe_lb_loss")
        if lb_vals:
          loss = loss + jnp.sum(jnp.concatenate(lb_vals))
        return loss, inter_dict

      vg = jax.value_and_grad(loss_fn, argnums=(0, 1), has_aux=True)
      if trace_only:
        jaxpr_out.append(jax.make_jaxpr(vg)(params, x))
        return None, None, None
      (loss, inter_dict), grads = jax.jit(vg)(params, x)
      if use_bs and jaxpr_out is not None:
        jaxpr_out.append(jax.make_jaxpr(vg)(params, x))
      return np.asarray(loss), jax.tree.map(np.asarray, grads), inter_dict

    orig_build = batch_split._build_captured_bwd_bundle
    orig_build_g = batch_split_inhomogeneous._build_group_bwd_bundle

    def _spy_build(*a, **kw):
      b = orig_build(*a, **kw)
      if capture_bundle is not None:
        capture_bundle.append(b)
      return b

    def _spy_build_g(*a, **kw):
      b, sds, xo = orig_build_g(*a, **kw)
      if capture_bundle is not None:
        capture_bundle.append(b)
      return b, sds, xo

    p1, p2, p3 = self._patch_fake_te()
    with p1, p2, p3, nn_partitioning.axis_rules(cfg.logical_axis_rules), jax.set_mesh(mesh):
      with (
          mock.patch.object(batch_split, "_build_captured_bwd_bundle", side_effect=_spy_build),
          mock.patch.object(batch_split_inhomogeneous, "_build_group_bwd_bundle", side_effect=_spy_build_g),
      ):
        ref_loss, ref_grads, ref_inter = (None, None, None) if trace_only else _run(use_bs=False)
        recorded.clear()
        bs_loss, bs_grads, bs_inter = _run(use_bs=True)
    return ref_loss, ref_grads, ref_inter, bs_loss, bs_grads, bs_inter, recorded

  def _assert_parity(self, bs_loss, ref_loss, bs_grads, ref_grads, *, rtol=2e-2, atol=2e-2):
    self.assertTrue(np.isfinite(bs_loss), f"Non-finite bs_loss: {bs_loss}")
    self.assertTrue(np.isfinite(ref_loss), f"Non-finite ref_loss: {ref_loss}")
    np.testing.assert_allclose(bs_loss, ref_loss, rtol=rtol, atol=atol, equal_nan=False)
    for g_bs, g_ref in zip(jax.tree.leaves(bs_grads), jax.tree.leaves(ref_grads)):
      self.assertTrue(np.all(np.isfinite(g_bs)), "Non-finite gradient in batch_split")
      self.assertTrue(np.all(np.isfinite(g_ref)), "Non-finite gradient in reference")
      np.testing.assert_allclose(g_bs, g_ref, rtol=rtol, atol=atol, equal_nan=False)

  @pytest.mark.scheduled_only
  @parameterized.named_parameters(
      ("bf16_remat", "te_no_quant", "remat", False),
      ("bf16_device", "te_no_quant", "device", True),
      ("mxfp8_remat", "te_mxfp8", "remat", False),
      ("mxfp8_device", "te_mxfp8", "device", True),
      ("mxfp8_offload", "te_mxfp8", "offload", True),
  )
  def test_homogeneous_parity_remat_vs_device_and_skip_dispatch_remat(
      self, te_gmm_quant: str, disp_loc: str, expect_skip: bool
  ):
    cfg = _make_cfg(
        ep=4,
        fsdp=1,
        te_gmm_quantization=te_gmm_quant,
        te_moe_dispatch_remat_location=disp_loc,
        load_balance_loss_weight=0.0,
        routed_bias_update_rate=0.001,
    )
    mesh = _make_mesh(ep=4, fsdp=1, shard_mode=ShardMode.AUTO)
    bundles = []
    ref_loss, ref_grads, ref_inter, bs_loss, bs_grads, bs_inter, _ = self._run_and_compare(
        cfg, mesh, length=3, capture_bundle=bundles
    )
    self._assert_parity(bs_loss, ref_loss, bs_grads, ref_grads)
    self.assertLen(bundles, 1)
    self.assertEqual(bundles[0].skip_dispatch_remat, expect_skip)
    if disp_loc == "offload":
      self.assertTrue(
          any(
              getattr(getattr(s, "sharding", None), "memory_kind", None) == "pinned_host"
              or getattr(s, "sharding", None) == jax.memory.Space.Host
              for s in bundles[0].experts_subfn.saved_sds
          ),
          f"Expected pinned_host saved residual for offload, got {bundles[0].experts_subfn.saved_sds}",
      )
    # Verify exact train.py capacity intermediate collection contract + bias updates.
    for key in (
        "te_moe_capacity_overflow",
        "te_moe_total_recv_tokens",
        "te_moe_recv_capacity_per_rank",
        "moe_bias_updates",
    ):
      got = maxtext_utils.collect_intermediates_by_suffix(bs_inter, key)
      self.assertTrue(got, f"Missing sown intermediate {key!r} in {bs_inter}")
    ov = jnp.any(jnp.concatenate(maxtext_utils.collect_intermediates_by_suffix(bs_inter, "te_moe_capacity_overflow")))
    self.assertFalse(bool(ov))
    # Bias updates must match unsplit reference exactly (counts summed across MB0+MB1).
    got_bias = np.asarray(maxtext_utils.collect_intermediates_by_suffix(bs_inter, "moe_bias_updates")[0])
    ref_bias = np.asarray(maxtext_utils.collect_intermediates_by_suffix(ref_inter, "moe_bias_updates")[0])
    np.testing.assert_allclose(got_bias, ref_bias, rtol=1e-5, atol=1e-5, equal_nan=False)

  @pytest.mark.scheduled_only
  @parameterized.named_parameters(
      ("remat_ep4_fsdp1_auto", "remat", 4, 1, ShardMode.AUTO, False),
      ("remat_ep2_fsdp2_auto", "remat", 2, 2, ShardMode.AUTO, False),
      ("device_ep4_fsdp1_auto", "device", 4, 1, ShardMode.AUTO, False),
      ("remat_ep4_fsdp1_auto_pf", "remat", 4, 1, ShardMode.AUTO, True),
      ("remat_ep2_fsdp2_auto_pf", "remat", 2, 2, ShardMode.AUTO, True),
      ("remat_ep2_fsdp2_explicit", "remat", 2, 2, ShardMode.EXPLICIT, False),
      ("device_ep2_fsdp2_explicit", "device", 2, 2, ShardMode.EXPLICIT, False),
      ("remat_ep2_fsdp2_explicit_pf", "remat", 2, 2, ShardMode.EXPLICIT, True),
  )
  def test_gpu_backward_schedule_refinements(
      self, disp_loc: str, ep: int, fsdp: int, shard_mode: ShardMode, prefetch: bool
  ):
    """Off TPU, TE stacks keep dW out of backward barriers, peel k=1 and issue dispatch remats a layer early."""
    cfg = _make_cfg(
        ep=ep,
        fsdp=fsdp,
        shard_mode=shard_mode,
        prefetch_fsdp_weights=prefetch,
        te_gmm_quantization="te_mxfp8",
        te_moe_dispatch_remat_location=disp_loc,
    )
    mesh = _make_mesh(ep=ep, fsdp=fsdp, shard_mode=shard_mode)
    length = 5  # Peeled k=1 plus a two-iteration backward scan.
    runs = {}
    for opts_on in (True, False):
      events: list[str] = []
      bundles: list[Any] = []
      jaxprs: list[Any] = []
      barrier_avals: list[tuple] = []
      spy_eval, spy_barrier = _make_trace_spies(events, bundles, barrier_avals)

      with (
          mock.patch.object(batch_split, "_gpu_te_schedule_opts", return_value=opts_on),
          mock.patch.object(batch_split, "_eval_jaxpr_flat", side_effect=spy_eval),
          mock.patch.object(batch_split, "_phase_barrier", side_effect=spy_barrier),
      ):
        ref_loss, ref_grads, _, bs_loss, bs_grads, _, _ = self._run_and_compare(
            cfg, mesh, length=length, capture_bundle=bundles, jaxpr_out=jaxprs
        )
      self._assert_parity(bs_loss, ref_loss, bs_grads, ref_grads)
      runs[opts_on] = (bs_loss, bs_grads, events, jaxprs[0], bundles[0], barrier_avals)

    # The refinements only reschedule work: losses and grads match the original schedule.
    np.testing.assert_allclose(runs[True][0], runs[False][0], rtol=1e-6, atol=1e-6)
    for g_on, g_off in zip(jax.tree.leaves(runs[True][1]), jax.tree.leaves(runs[False][1])):
      np.testing.assert_allclose(g_on, g_off, rtol=1e-6, atol=1e-6)

    # (1) No phase barrier carries a per-layer weight gradient (the forward phase barriers never carry weights).
    dw_avals = {(tuple(g.shape[1:]), np.dtype(g.dtype)) for g in jax.tree.leaves(runs[True][1][0]) if np.ndim(g) >= 3}
    self.assertEqual(sum(a in dw_avals for a in runs[True][5]), 0)
    self.assertGreater(sum(a in dw_avals for a in runs[False][5]), 0)

    # (2) Peeling k=1 removes the per-iteration select between layer 0's and the stacked mb1 residuals.
    global_batch, seq_len = 8, 4
    mb_moe_in_shape = (global_batch // 2, seq_len, cfg.emb_dim)

    def _mb_selects(jaxpr) -> int:
      return sum(
          eqn.primitive.name == "select_n" and tuple(eqn.outvars[0].aval.shape) == mb_moe_in_shape
          for eqn in _iter_eqns(jaxpr)
      )

    self.assertEqual(_mb_selects(runs[True][3]), 0)
    self.assertGreater(_mb_selects(runs[False][3]), 0)

    # (3) Dispatch remats never share a backward phase with a combine_bwd once hoisted (no-op when skipped).
    self.assertEqual(runs[True][4].skip_dispatch_remat, disp_loc == "device")
    if disp_loc == "remat":

      def _mixed(events) -> int:
        return sum("comb" in seg and "disp" in seg for seg in _phase_segments(events)[1:])

      self.assertEqual(_mixed(runs[True][2]), 0)
      self.assertGreater(_mixed(runs[False][2]), 0)

  @pytest.mark.scheduled_only
  @parameterized.named_parameters(
      ("ep2_fsdp2_remat", 2, 2, "remat", ShardMode.AUTO, True),
      ("ep2_fsdp2_device", 2, 2, "device", ShardMode.AUTO, True),
      ("ep2_fsdp2_explicit_remat", 2, 2, "remat", ShardMode.EXPLICIT, True),
      ("ep2_fsdp2_explicit_device", 2, 2, "device", ShardMode.EXPLICIT, True),
      ("ep4_fsdp1_no_reduction", 4, 1, "remat", ShardMode.AUTO, False),
  )
  def test_te_expert_wgrad_single_reduction_partials(
      self, ep: int, fsdp: int, disp_loc: str, shard_mode: ShardMode, expect_partials: bool
  ):
    """With FSDP > 1, mb1's experts backward emits unreduced partials that mb0's hooks reduce once per layer."""
    cfg = _make_cfg(
        ep=ep, fsdp=fsdp, shard_mode=shard_mode, te_gmm_quantization="te_mxfp8", te_moe_dispatch_remat_location=disp_loc
    )
    mesh = _make_mesh(ep=ep, fsdp=fsdp, shard_mode=shard_mode)
    runs = {}
    for opts_on in (True, False):
      bundles: list[Any] = []
      with mock.patch.object(batch_split, "_gpu_te_schedule_opts", return_value=opts_on):
        ref_loss, ref_grads, _, bs_loss, bs_grads, _, recorded = self._run_and_compare(
            cfg, mesh, length=4, capture_bundle=bundles
        )
      self._assert_parity(bs_loss, ref_loss, bs_grads, ref_grads)
      runs[opts_on] = (bs_loss, bs_grads, bundles[0], recorded)

    on_bundle, on_recorded = runs[True][2], runs[True][3]
    self.assertEqual(on_bundle.experts_sink_subfn is not None, expect_partials)
    self.assertEqual(on_bundle.experts_acc_subfn is not None, expect_partials)
    self.assertEqual(len(on_bundle.exp_accum_sub_indices), 2 if expect_partials else 0)
    self.assertEqual(bool(on_recorded.get("wgrad_partial_sinks")), expect_partials)
    self.assertEqual(bool(on_recorded.get("wgrad_hooks")), expect_partials)
    self.assertEqual(on_bundle.skip_dispatch_remat, disp_loc == "device")
    # The original schedule never uses the partial protocol, and both schedules produce the same gradients.
    self.assertIsNone(runs[False][2].experts_sink_subfn)
    np.testing.assert_allclose(runs[True][0], runs[False][0], rtol=1e-5, atol=1e-5)
    for g_on, g_off in zip(jax.tree.leaves(runs[True][1]), jax.tree.leaves(runs[False][1])):
      np.testing.assert_allclose(g_on, g_off, rtol=1e-4, atol=1e-4)

  @pytest.mark.scheduled_only
  def test_train_compile_te_mesh_context_and_capacity_record(self):
    """AoT compiles set TE's mesh resource on GPU and record TE MoE capacities only for `te_moe_block=True`."""
    from maxtext.trainers.pre_train import train_compile  # pylint: disable=import-outside-toplevel

    guard_active = [False]
    entered = []
    fake_sharding = types.ModuleType("transformer_engine.jax.sharding")

    class _MeshResource:

      def __init__(self, **kw):
        self.kw = kw

    @contextlib.contextmanager
    def _guard(mesh_resource):
      entered.append(mesh_resource.kw["ep_resource"])
      guard_active[0] = True
      try:
        yield
      finally:
        guard_active[0] = False

    fake_sharding.MeshResource = _MeshResource
    fake_sharding.global_shard_guard = _guard

    def _fake_bootstrap(cfg, mesh, shaped_batch, *, compile_only):
      del cfg, mesh, shaped_batch
      self.assertTrue(guard_active[0], "TE MoE capacity recorded outside the TE mesh-resource guard.")
      self.assertTrue(compile_only)

    mesh, batch = object(), {"inputs": object()}
    gpu_te = types.SimpleNamespace(hardware="gpu", te_moe_block=True)
    with (
        mock.patch.dict(sys.modules, {"transformer_engine.jax.sharding": fake_sharding}),
        mock.patch.object(
            train_compile.max_utils, "maybe_bootstrap_te_moe", side_effect=_fake_bootstrap, create=True
        ) as boot,
    ):
      with train_compile.transformer_engine_mesh_context(gpu_te):
        self.assertTrue(guard_active[0])
        train_compile.maybe_record_te_moe_capacity(gpu_te, mesh, batch)
      boot.assert_called_once_with(gpu_te, mesh, batch, compile_only=True)
      self.assertEqual(entered, ["expert"])
      # Non-TE configs never bootstrap; TPU compiles never enter the TE guard.
      train_compile.maybe_record_te_moe_capacity(types.SimpleNamespace(te_moe_block=False), mesh, batch)
      boot.assert_called_once()
      with train_compile.transformer_engine_mesh_context(types.SimpleNamespace(hardware="tpu")):
        self.assertFalse(guard_active[0])
      # Compile errors propagate unchanged (no exception swallowing in the context manager).
      with self.assertRaisesRegex(ValueError, "compile failed"):
        with train_compile.transformer_engine_mesh_context(gpu_te):
          raise ValueError("compile failed")
      self.assertFalse(guard_active[0])

  @pytest.mark.scheduled_only
  def test_te_moe_capacity_overflow_detects_mb1_only_overflow(self):
    cfg = _make_cfg(
        ep=4,
        fsdp=1,
        te_gmm_quantization="te_mxfp8",
        te_moe_dispatch_remat_location="device",
        fake_recv_capacity=16,
        fake_overflow_mb1_bump=32,
    )
    mesh = _make_mesh(ep=4, fsdp=1, shard_mode=ShardMode.AUTO)
    # Put values > 2.5 ONLY in the second per-device microbatch slot (indices 1,3,5,7).
    x = jnp.zeros((8, 4, cfg.emb_dim), cfg.dtype).at[1::2].set(jnp.asarray(3.0, cfg.dtype))
    _, _, _, _, _, bs_inter, _ = self._run_and_compare(cfg, mesh, length=2, x_override=x)
    ov = jnp.any(jnp.concatenate(maxtext_utils.collect_intermediates_by_suffix(bs_inter, "te_moe_capacity_overflow")))
    max_recv = jnp.max(
        jnp.concatenate(maxtext_utils.collect_intermediates_by_suffix(bs_inter, "te_moe_total_recv_tokens"))
    )
    min_cap = jnp.min(
        jnp.concatenate(maxtext_utils.collect_intermediates_by_suffix(bs_inter, "te_moe_recv_capacity_per_rank"))
    )
    self.assertTrue(bool(ov))
    self.assertEqual(int(max_recv), 40)  # 4*2 + 32
    self.assertEqual(int(min_cap), 16)

  @pytest.mark.scheduled_only
  @parameterized.named_parameters(
      ("fsdp1_ep4_auto_nopf", 4, 1, ShardMode.AUTO, False),
      ("fsdp1_ep4_auto_pf", 4, 1, ShardMode.AUTO, True),
      ("fsdp2_ep2_auto_nopf", 2, 2, ShardMode.AUTO, False),
      ("fsdp2_ep2_auto_pf", 2, 2, ShardMode.AUTO, True),
      ("fsdp2_ep2_explicit_nopf", 2, 2, ShardMode.EXPLICIT, False),
      ("fsdp2_ep2_explicit_pf", 2, 2, ShardMode.EXPLICIT, True),
  )
  def test_fsdp_ep_auto_and_explicit_parity(self, ep: int, fsdp: int, shard_mode: ShardMode, prefetch: bool):
    cfg = _make_cfg(
        ep=ep,
        fsdp=fsdp,
        shard_mode=shard_mode,
        prefetch_fsdp_weights=prefetch,
        te_gmm_quantization="te_mxfp8",
        te_moe_dispatch_remat_location="device",
    )
    mesh = _make_mesh(ep=ep, fsdp=fsdp, shard_mode=shard_mode)
    ref_loss, ref_grads, _, bs_loss, bs_grads, bs_inter, recorded = self._run_and_compare(cfg, mesh, length=2)
    self._assert_parity(bs_loss, ref_loss, bs_grads, ref_grads)
    self.assertEqual(recorded.get("fsdp_weights_prefetched"), prefetch and fsdp > 1)
    # Verify train.py's default ravel=True intermediate collection succeeds under both AUTO and EXPLICIT.
    with jax.set_mesh(mesh):
      for key in ("te_moe_total_recv_tokens", "te_moe_recv_capacity_per_rank", "te_moe_capacity_overflow"):
        vals = maxtext_utils.collect_intermediates_by_suffix(bs_inter, key)
        self.assertTrue(vals, f"Missing {key} in {bs_inter}")

  @pytest.mark.scheduled_only
  @parameterized.named_parameters(
      ("single_non_additive_remat", False, "remat", False),
      ("single_non_additive_device", False, "device", True),
      ("hybrid_named_device", True, "device", True),
  )
  def test_inhomogeneous_te_moe_parity_and_capacity_sowing(self, hybrid: bool, disp_loc: str, expect_skip: bool):
    """Inhomogeneous TE MoE batch-split matches the regular scan and sows the same capacity intermediates."""
    self._check_inhomogeneous_parity(hybrid, disp_loc, expect_skip)

  def test_ci_inhomogeneous_te_moe_parity_and_capacity_sowing(self):
    """The single-sublayer remat case of the inhomogeneous parity test (which runs every case nightly)."""
    self._check_inhomogeneous_parity(hybrid=False, disp_loc="remat", expect_skip=False)

  def _check_inhomogeneous_parity(self, hybrid: bool, disp_loc: str, expect_skip: bool):
    """Checks inhomogeneous batch-split parity, dispatch-remat skipping, and sown TE MoE intermediates."""
    cfg = _make_cfg(
        ep=4,
        fsdp=1,
        te_gmm_quantization="te_mxfp8",
        te_moe_dispatch_remat_location=disp_loc,
        routed_bias_update_rate=0.001,
    )
    mesh = _make_mesh(ep=4, fsdp=1, shard_mode=ShardMode.AUTO)
    bundles = []
    ref_loss, ref_grads, ref_inter, bs_loss, bs_grads, bs_inter, _ = self._run_and_compare(
        cfg, mesh, length=2, non_additive_post=not hybrid, hybrid=hybrid, capture_bundle=bundles
    )
    self._assert_parity(bs_loss, ref_loss, bs_grads, ref_grads)
    self.assertTrue(all(b.skip_dispatch_remat == expect_skip for b in bundles))
    for key in (
        "te_moe_capacity_overflow",
        "te_moe_total_recv_tokens",
        "te_moe_recv_capacity_per_rank",
        "moe_bias_updates",
    ):
      got = maxtext_utils.collect_intermediates_by_suffix(bs_inter, key)
      ref = maxtext_utils.collect_intermediates_by_suffix(ref_inter, key)
      self.assertEqual(len(got), len(ref), f"Mismatched sown count for {key}")

  def test_te_fp8_currentscaling_stateless_allowed_and_delayedscaling_blocked(self):
    cfg = _make_cfg(ep=4, fsdp=1)
    mesh = _make_mesh(ep=4, fsdp=1, shard_mode=ShardMode.AUTO)

    class _StatelessLayer(nnx.Module):

      def __init__(self):
        self.w = nnx.Param(jnp.ones((4, 4), jnp.bfloat16))
        self.routed_experts = _FakeTeRoutedMoE(cfg, mesh, rngs=nnx.Rngs(0))

    class _OverwriteVar(nnx.Variable):  # pylint: disable=abstract-method
      pass

    class _DelayedVarLayer(nnx.Module):

      def __init__(self):
        self.w = nnx.Param(jnp.ones((4, 4), jnp.bfloat16))
        self.routed_experts = _FakeTeRoutedMoE(cfg, mesh, rngs=nnx.Rngs(1))
        self.scale = _OverwriteVar(jnp.ones((1,), jnp.float32))

    p1, p2, p3 = self._patch_fake_te()
    with p1, p2, p3:
      self.assertEqual(batch_split.unsupported_reasons(_StatelessLayer(), cfg), [])
      with mock.patch.object(quantizations, "_OVERWRITE_WITH_GRADIENT", _OverwriteVar):
        reasons = batch_split.unsupported_reasons(_DelayedVarLayer(), cfg)
        self.assertTrue(any("delayed-scaling quantization state" in r for r in reasons), reasons)

  def test_combine_te_moe_capacity_aux_unit(self):
    self.assertIsNone(batch_split.combine_te_moe_capacity_aux(jnp.zeros((4,)), jnp.zeros((4,))))
    a0 = _FakeTeExpertsAux(counts=None, te_total_recv_tokens=jnp.array([[10], [20]]), te_recv_capacity=jnp.array(25))
    a1 = _FakeTeExpertsAux(counts=None, te_total_recv_tokens=jnp.array([[30], [15]]), te_recv_capacity=jnp.array(24))
    tot, cap, ov = batch_split.combine_te_moe_capacity_aux(a0, a1)
    self.assertEqual(tot.shape, ())
    self.assertEqual(int(tot), 30)
    self.assertEqual(int(cap), 24)
    self.assertTrue(bool(ov))

    a2 = _FakeTeExpertsAux(counts=None, te_total_recv_tokens=jnp.array([[10], [20]]), te_recv_capacity=jnp.array(25))
    tot2, cap2, ov2 = batch_split.combine_te_moe_capacity_aux(a0, a2)
    self.assertEqual(tot2.shape, ())
    self.assertEqual(int(tot2), 20)
    self.assertEqual(int(cap2), 25)
    self.assertFalse(bool(ov2))

  def test_te_moe_capacity_local_and_stacked_reduce_unit(self):
    self.assertIsNone(batch_split.te_moe_capacity_local(jnp.zeros((4,)), jnp.zeros((4,))))
    self.assertIsNone(batch_split.reduce_stacked_te_moe_capacity(None))
    a0 = _FakeTeExpertsAux(counts=None, te_total_recv_tokens=jnp.array([[10], [20]]), te_recv_capacity=jnp.array(25))
    a1 = _FakeTeExpertsAux(counts=None, te_total_recv_tokens=jnp.array([[30], [15]]), te_recv_capacity=jnp.array(24))
    a2 = _FakeTeExpertsAux(counts=None, te_total_recv_tokens=jnp.array([[10], [20]]), te_recv_capacity=jnp.array(25))
    # Per rank: no cross-rank reduction inside the layer.
    loc, cap = batch_split.te_moe_capacity_local(a0, a1)
    np.testing.assert_array_equal(loc, np.array([[30], [20]]))
    self.assertEqual(int(cap), 24)
    # Stacked over layers and reduced once: matches stacking the per-layer combined values.
    pairs = ((a0, a1), (a0, a2), (a1, a2))
    locals_ = [batch_split.te_moe_capacity_local(p, q) for p, q in pairs]
    stacked = tuple(jnp.stack([lc[j] for lc in locals_]) for j in range(2))
    tot, caps, ov = batch_split.reduce_stacked_te_moe_capacity(stacked)
    want = [batch_split.combine_te_moe_capacity_aux(p, q) for p, q in pairs]
    for got, j in ((tot, 0), (caps, 1), (ov, 2)):
      self.assertEqual(got.shape, (len(pairs),))
      np.testing.assert_array_equal(got, np.stack([np.asarray(w[j]) for w in want]))
    np.testing.assert_array_equal(ov, np.array([True, False, True]))

    # 2D stacked `[length, n_i, ...]` (inhomogeneous engine): preserve both leading layer dims.
    grid = (
        ((a0, a1), (a0, a2)),
        ((a1, a2), (a2, a2)),
    )
    stacked_2d = tuple(
        jnp.stack([jnp.stack([batch_split.te_moe_capacity_local(p, q)[j] for p, q in row]) for row in grid])
        for j in range(2)
    )
    tot_2d, caps_2d, ov_2d = batch_split.reduce_stacked_te_moe_capacity(stacked_2d, leading_dims=2)
    want_2d = [[batch_split.combine_te_moe_capacity_aux(p, q) for p, q in row] for row in grid]
    for got, j in ((tot_2d, 0), (caps_2d, 1), (ov_2d, 2)):
      self.assertEqual(got.shape, (2, 2))
      np.testing.assert_array_equal(got, np.array([[np.asarray(w[j]) for w in row] for row in want_2d]))

  @pytest.mark.scheduled_only
  def test_te_capacity_reduced_once_after_the_layer_loop(self):
    """The cross-rank capacity max runs once on the stacked `[L, ...]` counts, never inside a layer loop body."""
    cfg = _make_cfg(ep=4, fsdp=1, te_gmm_quantization="te_mxfp8", te_moe_dispatch_remat_location="remat")
    mesh = _make_mesh(ep=4, fsdp=1, shard_mode=ShardMode.AUTO)
    length = 6
    jaxprs: list[Any] = []
    ref_loss, ref_grads, _, bs_loss, bs_grads, bs_inter, _ = self._run_and_compare(
        cfg, mesh, length=length, jaxpr_out=jaxprs
    )
    self._assert_parity(bs_loss, ref_loss, bs_grads, ref_grads)
    for key in ("te_moe_total_recv_tokens", "te_moe_recv_capacity_per_rank", "te_moe_capacity_overflow"):
      vals = maxtext_utils.collect_intermediates_by_suffix(bs_inter, key)
      self.assertEqual(sum(int(np.size(v)) for v in vals), length, key)

    in_loop, after_loop = [], []

    def _visit(jaxpr, in_scan):
      for eqn in getattr(jaxpr, "jaxpr", jaxpr).eqns:
        name = eqn.primitive.name
        if name == "reduce_max" and np.issubdtype(eqn.invars[0].aval.dtype, np.integer):
          (in_loop if in_scan else after_loop).append(tuple(eqn.invars[0].aval.shape))
        for val in eqn.params.values():
          for item in val if isinstance(val, (tuple, list)) else (val,):
            if hasattr(item, "eqns") or hasattr(getattr(item, "jaxpr", None), "eqns"):
              _visit(item, in_scan or name in ("scan", "while"))

    _visit(jaxprs[0], False)
    self.assertEqual(in_loop, [])
    self.assertTrue(any(s and s[0] == length for s in after_loop), after_loop)

  @pytest.mark.scheduled_only
  def test_te_ordered_backward_barrier_leaves_written_dw_unpinned(self):
    """In the ordered TE backward loop, the per-layer dW sum written this iteration bypasses the barrier."""
    cfg = _make_cfg(ep=4, fsdp=1, te_gmm_quantization="te_mxfp8", te_moe_dispatch_remat_location="remat")
    mesh = _make_mesh(ep=4, fsdp=1, shard_mode=ShardMode.AUTO)
    length = 6  # (length - 2) // 2 >= 2 turns on the ordered loop barriers.
    runs = {}
    for opts_on in (True, False):
      jaxprs: list[Any] = []
      with mock.patch.object(batch_split, "_gpu_te_schedule_opts", return_value=opts_on):
        ref_loss, ref_grads, _, bs_loss, bs_grads, _, _ = self._run_and_compare(
            cfg, mesh, length=length, jaxpr_out=jaxprs
        )
      self._assert_parity(bs_loss, ref_loss, bs_grads, ref_grads)
      runs[opts_on] = (bs_loss, bs_grads, jaxprs[0])
    np.testing.assert_allclose(runs[True][0], runs[False][0], rtol=1e-6, atol=1e-6)
    for g_on, g_off in zip(jax.tree.leaves(runs[True][1]), jax.tree.leaves(runs[False][1])):
      np.testing.assert_allclose(g_on, g_off, rtol=1e-6, atol=1e-6)

    dw_avals = {(tuple(g.shape[1:]), np.dtype(g.dtype)) for g in jax.tree.leaves(runs[True][1][0]) if np.ndim(g) >= 2}

    def _summed_dw_into_barriers(jaxpr) -> int:
      """Counts barrier operands that are an `add` producing a per-layer weight-gradient-shaped value."""
      count = 0

      def _visit(jx):
        nonlocal count
        producers = {}
        for eqn in getattr(jx, "jaxpr", jx).eqns:
          for v in eqn.outvars:
            producers[id(v)] = eqn
          if eqn.primitive.name == "optimization_barrier":
            for v in eqn.invars:
              p = producers.get(id(v))
              aval = (tuple(v.aval.shape), np.dtype(v.aval.dtype))
              count += p is not None and p.primitive.name in ("add", "add_any") and aval in dw_avals
          for val in eqn.params.values():
            for item in val if isinstance(val, (tuple, list)) else (val,):
              if hasattr(item, "eqns") or hasattr(getattr(item, "jaxpr", None), "eqns"):
                _visit(item)

      _visit(jaxpr)
      return count

    self.assertEqual(_summed_dw_into_barriers(runs[True][2]), 0)
    self.assertGreater(_summed_dw_into_barriers(runs[False][2]), 0)

  @pytest.mark.scheduled_only
  @parameterized.named_parameters(("disp_remat", "remat"), ("disp_device", "device"))
  def test_te_fp8_prefetch_dense_single_reduce_per_layer(self, disp_loc: str):
    """mb0 and mb1 attention/shared FP8 denses reduce each kernel's summed weight gradient once per layer."""
    mesh = _make_mesh(ep=4, fsdp=1, shard_mode=ShardMode.AUTO)
    length = 6  # Peeled k=1 plus an ordered, unrolled backward loop.
    runs = {}
    for single in (True, False):
      cfg = _make_cfg(
          ep=4,
          fsdp=1,
          te_moe_dispatch_remat_location=disp_loc,
          te_fp8_prefetch_dense=single,
          fake_fp8_dense=True,
      )
      bundles: list[Any] = []
      jaxprs: list[Any] = []
      ref_loss, ref_grads, _, bs_loss, bs_grads, _, _ = self._run_and_compare(
          cfg, mesh, length=length, capture_bundle=bundles, jaxpr_out=jaxprs
      )
      self._assert_parity(bs_loss, ref_loss, bs_grads, ref_grads)
      runs[single] = (bs_loss, bs_grads, jaxprs[0], bundles[0])

    on, off = runs[True], runs[False]
    self.assertEqual(len(on[3].attn_dense_carriers), 1)
    self.assertEqual(len(on[3].shared_dense_carriers), 1)
    self.assertIsNotNone(on[3].attn_dense_acc_subfn)
    self.assertIsNone(off[3].attn_dense_sink_subfn)
    self.assertIsNone(off[3].shared_dense_sink_subfn)
    np.testing.assert_allclose(on[0], off[0], rtol=1e-6, atol=1e-6)
    for g_on, g_off in zip(jax.tree.leaves(on[1]), jax.tree.leaves(off[1])):
      np.testing.assert_allclose(g_on, g_off, rtol=2e-2, atol=2e-2)

    def _count(jaxpr, prim: str) -> int:
      return sum(eqn.primitive.name == prim for eqn in _iter_eqns(jaxpr))

    # Every traced backward layer step reduces each of its 2 dense kernels once instead of once per microbatch.
    rs_on, rs_off = _count(on[2], "reduce_scatter"), _count(off[2], "reduce_scatter")
    self.assertGreater(rs_on, 0)
    self.assertEqual(rs_off, 2 * rs_on)

    def _scans_carrying_prefetch(jaxpr) -> int:
      """Layer loops whose body prefetches FP8 kernels into the loop carry (for the next layer)."""
      n = 0
      for eqn in _iter_eqns(jaxpr):
        if eqn.primitive.name != "scan":
          continue
        body = eqn.params["jaxpr"].jaxpr
        carried = {id(v) for v in body.outvars}
        n += any(
            e.primitive.name in ("jit", "pjit")
            and e.params.get("name") == te_fp8_dense.PREFETCH_CALL_NAME
            and id(e.outvars[0]) in carried
            for e in body.eqns
        )
      return n

    # The forward and backward layer loops each prefetch the next layer's FP8 kernels one iteration ahead.
    self.assertGreaterEqual(_scans_carrying_prefetch(on[2]), 2)
    self.assertEqual(_scans_carrying_prefetch(off[2]), 0)

  @pytest.mark.scheduled_only
  @parameterized.named_parameters(
      ("disp_remat", "remat", False, 6),
      ("disp_device", "device", False, 6),
      ("disp_remat_fp8_dense", "remat", True, 6),
      ("disp_remat_len2", "remat", False, 2),
      ("disp_remat_fp8_dense_len3", "remat", True, 3),
  )
  def test_recompute_moe_input_drops_moe_input_residuals(self, disp_loc: str, fp8_dense: bool, length: int):
    """The backward recomputes each layer's MoE inputs (early attention linearization) with unchanged grads."""
    mesh = _make_mesh(ep=4, fsdp=1, shard_mode=ShardMode.AUTO)
    runs = {}
    for recompute in (True, False):
      cfg = _make_cfg(
          ep=4,
          fsdp=1,
          te_moe_dispatch_remat_location=disp_loc,
          te_fp8_prefetch_dense=fp8_dense,
          fake_fp8_dense=fp8_dense,
          batch_split_recompute_moe_input=recompute,
      )
      bundles: list[Any] = []
      jaxprs: list[Any] = []
      ref_loss, ref_grads, _, bs_loss, bs_grads, _, _ = self._run_and_compare(
          cfg, mesh, length=length, capture_bundle=bundles, jaxpr_out=jaxprs
      )
      self._assert_parity(bs_loss, ref_loss, bs_grads, ref_grads)
      runs[recompute] = (bs_loss, bs_grads, jaxprs[0], bundles[0])

    on, off = runs[True], runs[False]
    np.testing.assert_allclose(on[0], off[0], rtol=1e-6, atol=1e-6)
    for g_on, g_off in zip(jax.tree.leaves(on[1]), jax.tree.leaves(off[1])):
      np.testing.assert_allclose(g_on, g_off, rtol=2e-2, atol=2e-2)
    # The early linearization keeps the named attention residual ("out_proj").
    self.assertTrue(on[3].attn_route_subfn.has_saved)
    if length > 2:
      # The forward layer loop stacks the two microbatch inputs but no longer the two MoE inputs.
      mb_shape = (length - 2, 4, 4, 8)

      def _stacked_mb_activations(jaxpr) -> int:
        n = 0
        for eqn in _iter_eqns(jaxpr):
          if eqn.primitive.name == "scan" and not eqn.params.get("reverse", False):
            n = max(n, sum(tuple(v.aval.shape) == mb_shape for v in eqn.outvars))
        return n

      self.assertEqual(_stacked_mb_activations(off[2]), 4)
      self.assertEqual(_stacked_mb_activations(on[2]), 2)

  def test_ci_smoke_gpu_schedule_fp8_dense_prefetch_and_recompute(self):
    """CI smoke for the GPU TE schedule with every option on, vs the regular scan (FSDP=2, EP=2).

    Covers the single-reduction expert wgrad, the shared FP8 dense prefetch, and the MoE-input recompute in one
    compiled run; the per-feature parameterized tests above run nightly. The "off" comparison is trace-only.
    """
    mesh = _make_mesh(ep=2, fsdp=2, shard_mode=ShardMode.AUTO)
    length = 4  # Peeled k=1 plus the backward loop.

    def cfg(on: bool):
      return _make_cfg(
          ep=2,
          fsdp=2,
          te_gmm_quantization="te_mxfp8",
          te_moe_dispatch_remat_location="remat",
          te_fp8_prefetch_dense=on,
          fake_fp8_dense=True,
          batch_split_recompute_moe_input=on,
      )

    bundles: list[Any] = []
    jaxprs: list[Any] = []
    ref_loss, ref_grads, ref_inter, bs_loss, bs_grads, bs_inter, recorded = self._run_and_compare(
        cfg(True), mesh, length=length, capture_bundle=bundles, jaxpr_out=jaxprs
    )
    self._assert_parity(bs_loss, ref_loss, bs_grads, ref_grads)
    for key in ("te_moe_capacity_overflow", "te_moe_recv_capacity_per_rank"):
      self.assertEqual(
          bool(maxtext_utils.collect_intermediates_by_suffix(bs_inter, key)),
          bool(maxtext_utils.collect_intermediates_by_suffix(ref_inter, key)),
      )
    on = bundles[0]
    # Single-reduction expert wgrad (FSDP > 1): mb1 emits partials into sinks, mb0 reduces them through its hooks.
    self.assertIsNotNone(on.experts_sink_subfn)
    self.assertTrue(recorded.get("wgrad_partial_sinks"))
    # Shared FP8 dense prefetch: both microbatches' attention and shared denses use one prefetch per kernel.
    self.assertEqual(len(on.attn_dense_carriers), 1)
    self.assertEqual(len(on.shared_dense_carriers), 1)
    # MoE-input recompute keeps the named attention residuals.
    self.assertTrue(on.attn_route_subfn.has_saved)

    off_jaxprs: list[Any] = []
    self._run_and_compare(cfg(False), mesh, length=length, jaxpr_out=off_jaxprs, trace_only=True)

    def _count(jaxpr, prim: str) -> int:
      return sum(eqn.primitive.name == prim for eqn in _iter_eqns(jaxpr))

    # The dense kernels' weight gradients are reduced once per layer instead of once per microbatch.
    self.assertLess(_count(jaxprs[0], "reduce_scatter"), _count(off_jaxprs[0], "reduce_scatter"))
    mb_shape = (length - 2, 4, 4, 8)

    def _stacked_mb_activations(jaxpr) -> int:
      n = 0
      for eqn in _iter_eqns(jaxpr):
        if eqn.primitive.name == "scan" and not eqn.params.get("reverse", False):
          n = max(n, sum(tuple(v.aval.shape) == mb_shape for v in eqn.outvars))
      return n

    # The forward layer loop stacks the two microbatch inputs but not the two MoE inputs.
    self.assertEqual(_stacked_mb_activations(off_jaxprs[0]), 4)
    self.assertEqual(_stacked_mb_activations(jaxprs[0]), 2)

    def _scans_carrying_prefetch(jaxpr) -> int:
      n = 0
      for eqn in _iter_eqns(jaxpr):
        if eqn.primitive.name != "scan":
          continue
        body = eqn.params["jaxpr"].jaxpr
        carried = {id(v) for v in body.outvars}
        n += any(
            e.primitive.name in ("jit", "pjit")
            and e.params.get("name") == te_fp8_dense.PREFETCH_CALL_NAME
            and id(e.outvars[0]) in carried
            for e in body.eqns
        )
      return n

    # The forward and backward layer loops prefetch FP8 kernels ahead into the loop carry.
    self.assertGreaterEqual(_scans_carrying_prefetch(jaxprs[0]), 2)

  @pytest.mark.scheduled_only
  def test_te_moe_boundary_skips_monolithic_te_moe_block_under_explicit_prefetch(self):
    """Real `RoutedMoE` (`hasattr(m, '_te_moe_block')`) must never trace `_te_moe_block` under EXPLICIT + prefetch."""
    cfg = _make_cfg(
        ep=2,
        fsdp=2,
        shard_mode=ShardMode.EXPLICIT,
        prefetch_fsdp_weights=True,
        te_gmm_quantization="te_mxfp8",
        te_moe_dispatch_remat_location="device",
        load_balance_loss_weight=0.05,
        routed_bias_update_rate=0.01,
    )
    mesh = _make_mesh(ep=2, fsdp=2, shard_mode=ShardMode.EXPLICIT)
    recorded: dict[str, Any] = {}

    class _MonolithicGuardedTeMoE(_FakeTeRoutedMoE):
      """Exposes `_te_moe_block` that asserts if invoked during batch-split tracing."""

      def _te_moe_block(self, *_args, **_kwargs):
        raise AssertionError("_te_moe_block must never be called during batch_split tracing!")

      def __call__(self, inputs: jax.Array, *, model_mode=MODEL_MODE_TRAIN, out_sharding=None, **_kwargs):
        tr = batch_split_auto.active_trace()
        if tr is not None:
          return tr.boundary(self, {"inputs": inputs, "model_mode": model_mode, "out_sharding": out_sharding})
        return self._te_moe_block(inputs)

    class _GuardedLayer(_FakeTeDecoderLayer):
      """Decoder layer using `_MonolithicGuardedTeMoE`."""

      def __init__(self, c, m, *, rngs: nnx.Rngs):
        super().__init__(c, m, rngs=rngs, recorded_calls=recorded)
        self.routed_experts = _MonolithicGuardedTeMoE(c, m, rngs=rngs, recorded_calls=recorded)

    stack = _build_scanned_stack(lambda r: _GuardedLayer(cfg, mesh, rngs=r), 2)
    gd, params, state = nnx.split(stack, nnx.Param, ...)
    params = _shard_tree(params, mesh, cfg.shard_mode, fsdp_on_dim1=True)
    state = _shard_tree(state, mesh, cfg.shard_mode)
    x = jax.device_put(
        jax.random.normal(jax.random.PRNGKey(11), (8, 4, cfg.emb_dim), cfg.dtype) * 0.5,
        NamedSharding(mesh, _ep3_pspec(mesh)),
    )
    policy = _remat_policy(cfg)

    def _loss(p, x_in):
      layers = nnx.merge(gd, p, state, copy=True)
      res = batch_split.apply_layers_with_batch_split(
          layers, x_in, length=2, mesh=mesh, config=cfg, remat_policy=policy, prevent_cse=False
      )
      self.assertIsNotNone(res)
      return jnp.mean(res[0].astype(jnp.float32) ** 2)

    p1, p2, p3 = self._patch_fake_te()
    with p1, p2, p3, nn_partitioning.axis_rules(cfg.logical_axis_rules), jax.set_mesh(mesh):
      loss, grads = jax.jit(jax.value_and_grad(_loss, argnums=(0, 1)))(params, x)
    self.assertTrue(np.isfinite(np.asarray(loss)))
    for leaf in jax.tree.leaves(grads):
      self.assertTrue(np.all(np.isfinite(np.asarray(leaf))))
    self.assertTrue(recorded.get("fsdp_weights_prefetched"))

  @pytest.mark.scheduled_only
  def test_probe_replicated_reduction_axes_te_moe_non_diff_dispatch_and_prefetched_experts(self):
    """`_probe_replicated_reduction_axes(..., te_moe=True)` must recover replicated axes despite non-diff dispatch."""
    cfg = _make_cfg(
        ep=2,
        fsdp=2,
        shard_mode=ShardMode.EXPLICIT,
        prefetch_fsdp_weights=True,
        te_gmm_quantization="te_mxfp8",
        te_moe_dispatch_remat_location="device",
    )
    mesh = _make_mesh(ep=2, fsdp=2, shard_mode=ShardMode.EXPLICIT)
    recorded: dict[str, Any] = {}

    class _NonDiffDispatchLayer(_FakeTeDecoderLayer):
      """Decoder layer whose `batch_split_dispatch` raises `NotImplementedError` on JVP."""

      def __init__(self, c, m, *, rngs: nnx.Rngs):
        super().__init__(c, m, rngs=rngs, recorded_calls=recorded)
        self.routed_experts = _FakeTeRoutedMoE(c, m, rngs=rngs, recorded_calls=recorded, non_diff_dispatch=True)

    stack = _build_scanned_stack(lambda r: _NonDiffDispatchLayer(cfg, mesh, rngs=r), 2)
    gd, params, state = nnx.split(stack, nnx.Param, ...)

    # Leave `wi` (ndim 4) replicated (`P()`) and shard `pre_proj`, `shared_proj`, `gate_kernel`, `wo` on FSDP
    # — also keep `pre_proj` replicated so we directly observe replicated 2D reduction axes recovered.
    def _put_mix(path, arr):
      key = jax.tree_util.keystr(path)
      if "pre_proj" in key or "gate_kernel" in key or arr.ndim != 3:
        return jax.device_put(arr, NamedSharding(mesh, P()))
      return jax.device_put(arr, NamedSharding(mesh, P(None, "fsdp", None)))

    params = jax.tree_util.tree_map_with_path(_put_mix, params)
    state = _shard_tree(state, mesh, cfg.shard_mode)
    x = jax.device_put(
        jax.random.normal(jax.random.PRNGKey(13), (8, 4, cfg.emb_dim), cfg.dtype) * 0.5,
        NamedSharding(mesh, _ep3_pspec(mesh)),
    )
    policy = _remat_policy(cfg)

    probed_results: list[tuple] = []
    orig_probe = batch_split._probe_replicated_reduction_axes

    def _spy_probe(*a, **kw):
      res = orig_probe(*a, **kw)
      probed_results.append((kw.get("te_moe"), res))
      return res

    def _loss(p, x_in):
      layers = nnx.merge(gd, p, state, copy=True)
      res = batch_split.apply_layers_with_batch_split(
          layers, x_in, length=2, mesh=mesh, config=cfg, remat_policy=policy, prevent_cse=False
      )
      self.assertIsNotNone(res)
      return jnp.mean(res[0].astype(jnp.float32) ** 2)

    p1, p2, p3 = self._patch_fake_te()
    with (
        p1,
        p2,
        p3,
        nn_partitioning.axis_rules(cfg.logical_axis_rules),
        jax.set_mesh(mesh),
        mock.patch.object(batch_split, "_probe_replicated_reduction_axes", side_effect=_spy_probe),
    ):
      loss, grads = jax.jit(jax.value_and_grad(_loss, argnums=(0, 1)))(params, x)
    self.assertTrue(np.isfinite(np.asarray(loss)))
    for leaf in jax.tree.leaves(grads):
      self.assertTrue(np.all(np.isfinite(np.asarray(leaf))))
    self.assertEqual(len(probed_results), 1)
    te_moe_flag, rep_axes = probed_results[0]
    self.assertTrue(te_moe_flag)
    nonempty = [ax for ax in rep_axes if ax]
    self.assertTrue(nonempty, f"Expected non-empty replicated_red_axes under te_moe=True, got {rep_axes}")
    self.assertIn(("fsdp", "expert"), nonempty)
    self.assertTrue(recorded.get("fsdp_weights_prefetched"))


if __name__ == "__main__":
  absltest.main()
