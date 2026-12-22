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

"""Fast CPU unit tests for batch-split TE 3.1 NCCL-EP MoE and companion fixes."""

from __future__ import annotations

from contextlib import contextmanager
import dataclasses
import os
import re
import sys
import types
from typing import Any, NamedTuple
import unittest
from unittest import mock

import flax.linen as nn
import pytest
import jax
import jax.extend.core
from jax import ad_checkpoint as adc
from jax.interpreters import mlir
import jax.numpy as jnp
from jax.sharding import AxisType, Mesh, NamedSharding, PartitionSpec as P
import numpy as np

from maxtext.common.common_types import CustomRule, ShardMode
from maxtext.layers import batch_split_te_moe
from maxtext.layers import linears
from maxtext.layers import moe
from maxtext.layers import nnx_wrappers
from maxtext.layers import quantizations
from maxtext.utils import max_utils

# =============================================================================
# Lightweight public-API TransformerEngine 3.1 stub for fast CPU testing
# =============================================================================


class _FakeScalingMode:
  """Minimal ScalingMode enum/helper supporting NO_SCALING and MXFP8_1D_SCALING."""

  def __init__(self, name: str):
    self.name = name

  def __eq__(self, other):
    return isinstance(other, _FakeScalingMode) and self.name == other.name

  def __hash__(self):
    return hash(self.name)

  @staticmethod
  def get_scale_shape(matrix_shape, *, data_layout="N", is_colwise=False, is_padded=True, flatten_axis=1):
    """Returns 2D MXFP8 block scale shape."""
    del data_layout
    rows, cols = matrix_shape
    if is_colwise:
      sr, sc = (rows // 32), cols
    else:
      sr, sc = rows, (cols // 32)
    if is_padded:
      if is_colwise:
        # Padded in transposed domain: (sc -> multiple of 128, sr -> multiple of 4).
        sr = ((sr + 3) // 4) * 4
        sc = ((sc + 127) // 128) * 128
      else:
        sr = ((sr + 127) // 128) * 128
        sc = ((sc + 3) // 4) * 4
    del flatten_axis
    return (sr, sc)

  @classmethod
  def get_grouped_scale_shape(cls, shape, n_groups, is_colwise, is_padded=True, flatten_axis=1):
    if len(shape) == 3:
      per = cls.get_scale_shape(shape[1:], is_colwise=is_colwise, is_padded=is_padded, flatten_axis=flatten_axis - 1)
      return (n_groups * per[0] * per[1],)
    per = cls.get_scale_shape(shape, is_colwise=is_colwise, is_padded=is_padded, flatten_axis=flatten_axis)
    return (per[0] * per[1],)


_FakeScalingMode.NO_SCALING = _FakeScalingMode("NO_SCALING")
_FakeScalingMode.MXFP8_1D_SCALING = _FakeScalingMode("MXFP8_1D_SCALING")


class _FakeQuantizeLayout:

  def __init__(self, name: str, is_rowwise_colwise: bool = False):
    self.name = name
    self.is_rowwise_colwise = is_rowwise_colwise


_FakeQuantizeLayout.ROWWISE = _FakeQuantizeLayout("ROWWISE", False)
_FakeQuantizeLayout.ROWWISE_COLWISE = _FakeQuantizeLayout("ROWWISE_COLWISE", True)


class _FakeTensorUsage:
  LHS = "LHS"
  RHS = "RHS"
  LHS_TRANS = "LHS_TRANS"
  RHS_TRANS = "RHS_TRANS"


@dataclasses.dataclass(frozen=True)
class _FakeQuantizer:
  scaling_mode: Any
  q_dtype: Any
  q_layout: Any
  data_layout: str = "N"


@dataclasses.dataclass(frozen=True)
class _FakeGroupedQuantizer(_FakeQuantizer):
  n_groups: int = 1
  quantizers: tuple = ()


@dataclasses.dataclass(frozen=True)
class _FakeQuantizerSet:
  x: Any = None
  kernel: Any = None
  dgrad: Any = None


@jax.tree_util.register_dataclass
@dataclasses.dataclass
class _FakeScaledTensor1x:
  data: Any
  scale_inv: Any
  dq_dtype: Any = dataclasses.field(metadata={"static": True}, default=jnp.bfloat16)


@jax.tree_util.register_dataclass
@dataclasses.dataclass
class _FakeGroupedNoScaleTensor:
  """Minimal GroupedNoScaleTensor stub."""

  data: Any
  first_dims: Any
  original_shape: tuple = dataclasses.field(metadata={"static": True}, default=())

  def get_tensor(self, usage=None):
    del usage
    return self

  def checkpoint(self, quantizer):
    del quantizer
    return self


@jax.tree_util.register_dataclass
@dataclasses.dataclass
class _FakeGroupedScaledTensor1x:
  """Minimal GroupedScaledTensor1x stub."""

  data: Any
  scale_inv: Any
  amax: Any
  first_dims: Any
  last_dims: Any
  scaling_mode: Any = dataclasses.field(metadata={"static": True}, default=None)
  dq_dtype: Any = dataclasses.field(metadata={"static": True}, default=jnp.bfloat16)
  _dq_func: Any = dataclasses.field(metadata={"static": True}, default=None)
  is_colwise: bool = dataclasses.field(metadata={"static": True}, default=False)
  data_layout: str = dataclasses.field(metadata={"static": True}, default="N")
  flatten_axis: int = dataclasses.field(metadata={"static": True}, default=1)
  original_shape: tuple = dataclasses.field(metadata={"static": True}, default=())
  pre_swizzled: bool = dataclasses.field(metadata={"static": True}, default=True)

  def get_tensor(self, usage=None):
    del usage
    return self

  def checkpoint(self, quantizer):
    del quantizer
    return self


@jax.tree_util.register_dataclass
@dataclasses.dataclass
class _FakeScaledTensor2x:
  rowwise_tensor: Any
  colwise_tensor: Any

  def get_tensor(self, usage=None):
    if usage in (_FakeTensorUsage.LHS_TRANS, _FakeTensorUsage.RHS_TRANS):
      return self.colwise_tensor
    return self.rowwise_tensor


class _FakeScaledTensorFactory:
  """Minimal ScaledTensorFactory stub."""

  @staticmethod
  def create(
      *,
      data,
      scale_inv,
      colwise_data,
      colwise_scale_inv,
      scaling_mode,
      dq_dtype,
      data_layout="N",
      q_layout=None,
      flatten_axis=1,
      first_dims=None,
      original_shape=(),
      pre_swizzled=True,
  ):
    """Creates a 2x grouped scaled tensor from rowwise and colwise buffers."""
    del q_layout
    row = _FakeGroupedScaledTensor1x(
        data=data,
        scale_inv=scale_inv,
        amax=None,
        first_dims=first_dims,
        last_dims=None,
        scaling_mode=scaling_mode,
        dq_dtype=dq_dtype,
        is_colwise=False,
        data_layout=data_layout,
        flatten_axis=flatten_axis,
        original_shape=original_shape,
        pre_swizzled=pre_swizzled,
    )
    col = _FakeGroupedScaledTensor1x(
        data=colwise_data,
        scale_inv=colwise_scale_inv,
        amax=None,
        first_dims=first_dims,
        last_dims=None,
        scaling_mode=scaling_mode,
        dq_dtype=dq_dtype,
        is_colwise=True,
        data_layout=data_layout,
        flatten_axis=flatten_axis,
        original_shape=original_shape,
        pre_swizzled=pre_swizzled,
    )
    return _FakeScaledTensor2x(rowwise_tensor=row, colwise_tensor=col)


class _FakeQuantizerFactory:
  """Minimal QuantizerFactory stub."""

  @staticmethod
  def create(*, scaling_mode, q_dtype, q_layout):
    return _FakeQuantizer(scaling_mode=scaling_mode, q_dtype=q_dtype, q_layout=q_layout)

  @staticmethod
  def create_set(*, scaling_mode, fwd_dtype=None, bwd_dtype=None, is_2x2x=True, n_groups=None):
    if scaling_mode == _FakeScalingMode.NO_SCALING:
      return _FakeQuantizerSet(x=None, kernel=None, dgrad=None)
    layout = _FakeQuantizeLayout.ROWWISE_COLWISE if is_2x2x else _FakeQuantizeLayout.ROWWISE
    cls = _FakeGroupedQuantizer if n_groups is not None else _FakeQuantizer
    extra = {"n_groups": n_groups, "quantizers": tuple(range(n_groups))} if n_groups is not None else {}
    return _FakeQuantizerSet(
        x=cls(scaling_mode=scaling_mode, q_dtype=fwd_dtype, q_layout=layout, **extra),
        kernel=cls(scaling_mode=scaling_mode, q_dtype=fwd_dtype, q_layout=layout, **extra),
        dgrad=cls(scaling_mode=scaling_mode, q_dtype=bwd_dtype, q_layout=layout, **extra),
    )


@dataclasses.dataclass
class _FakeMeshResource:
  dp_resource: Any = None
  tp_resource: Any = None
  tpsp_resource: Any = None
  fsdp_resource: Any = None
  pp_resource: Any = None
  cp_resource: Any = None
  ep_resource: Any = None


@dataclasses.dataclass(frozen=True)
class _FakeEpLayerConfig:
  top_k: int
  dispatch_output_per_expert_alignment: int = 0
  topk_idx_dtype: int = 0


class _FakeEp1Handle(NamedTuple):
  """3-array NamedTuple handle mirroring TE's `_EpLocalPermuteHandle`."""

  sorted_indices: Any
  selected_experts: Any
  padded_positions: Any


# Plain-ShapedArray identity primitive that drops explicit sharding unless wrapped in auto_axes.
_DROP_SHARDING_PRIM = jax.extend.core.Primitive("test_drop_sharding_identity")
_DROP_SHARDING_PRIM.def_abstract_eval(lambda x: jax.core.ShapedArray(x.shape, x.dtype))
_DROP_SHARDING_PRIM.def_impl(lambda x: x)
mlir.register_lowering(_DROP_SHARDING_PRIM, mlir.lower_fun(lambda x: x, multiple_results=False))


@jax.custom_vjp
def _drop_explicit_sharding(x: jax.Array) -> jax.Array:
  return _DROP_SHARDING_PRIM.bind(x)


def _drop_explicit_sharding_fwd(x: jax.Array):
  return _DROP_SHARDING_PRIM.bind(x), None


def _drop_explicit_sharding_bwd(_, g: jax.Array):
  return (_DROP_SHARDING_PRIM.bind(g),)


_drop_explicit_sharding.defvjp(_drop_explicit_sharding_fwd, _drop_explicit_sharding_bwd)


def _install_fake_te(
    *,
    ep_size: int,
    num_experts: int,
    num_procs: int,
    recv_cap: int,
    cudnn_available: bool = True,
    has_grouped_requantize: bool = True,
    simulate_plain_shaped_array: bool = True,
):
  """Builds a mathematically faithful fake `transformer_engine` module tree."""
  calls: dict[str, int] = {
      "ep_prepare_and_dispatch_fwd": 0,
      "ep_combine_fwd": 0,
      "ep_combine_bwd": 0,
      "ep_dispatch_bwd": 0,
      "grouped_requantize": 0,
      "grouped_gemm_glu": 0,
      "grouped_gemm_dglu": 0,
      "grouped_gemm": 0,
      "quantize": 0,
  }
  active_mr = [None]
  e_loc = num_experts // ep_size

  def _maybe_drop(arr):
    return _drop_explicit_sharding(arr) if simulate_plain_shaped_array else arr

  @contextmanager
  def global_shard_guard(mr):
    prev = active_mr[0]
    active_mr[0] = mr
    try:
      yield
    finally:
      active_mr[0] = prev

  def global_mesh_resource():
    if active_mr[0] is None:
      raise AssertionError("No active global_shard_guard")
    return active_mr[0]

  def is_mesh_available():
    return True

  # ---- Fused router ----
  def fused_topk_with_score_function(
      logits,
      topk,
      use_pre_softmax=False,
      num_groups=-1,
      group_topk=-1,
      scaling_factor=1.0,
      score_function="softmax",
      expert_bias=None,
      compute_aux_scores=False,
  ):
    del use_pre_softmax, num_groups, group_topk
    sf = str(score_function).lower()
    scores = jax.nn.sigmoid(logits) if sf == "sigmoid" else jax.nn.softmax(logits, axis=-1)
    if compute_aux_scores:
      idx = jax.lax.stop_gradient(jnp.argsort(scores, axis=-1)[..., -topk:])
      rm = jnp.any(jax.nn.one_hot(idx, logits.shape[-1], dtype=jnp.bool_), axis=-2)
      return scores, rm
    sel_scores = scores + expert_bias if expert_bias is not None else scores
    idx = jax.lax.stop_gradient(jnp.argsort(sel_scores, axis=-1)[..., -topk:])
    rm = jnp.any(jax.nn.one_hot(idx, logits.shape[-1], dtype=jnp.bool_), axis=-2)
    masked = jnp.where(rm, scores, 0.0)
    if sf == "sigmoid":
      masked = masked / jnp.maximum(jnp.sum(masked, axis=-1, keepdims=True), 1e-6)
    return masked * scaling_factor, rm

  # ---- Faithful pure-JAX EP dispatch/combine over [num_procs, recv_cap, H] ----
  # Groups tokens per local expert e in [0..e_loc) into fixed slices of width (recv_cap // e_loc).
  # Note: tokens_per_rank * K <= recv_cap // e_loc in our small unit tests, so all routed tokens fit cleanly!
  slot_stride = recv_cap // e_loc

  def _route_positions(topk_idx_flat):
    # topk_idx_flat: [num_procs, T_loc, K] -> dispatch across ep groups of size ep_size.
    num_dp = num_procs // ep_size
    t_loc = topk_idx_flat.shape[1]
    k = topk_idx_flat.shape[2]
    # Reshape to [num_dp, ep_size, T_loc, K] -> all tokens in each dp replica [num_dp, ep_size * T_loc * K].
    idx_dp = topk_idx_flat.reshape(num_dp, ep_size * t_loc * k)
    return num_dp, t_loc, k, idx_dp

  def ep_prepare_and_dispatch_fwd(cfg, topk_idx, tokens, topk_weights, recv_capacity_per_rank):
    del cfg, recv_capacity_per_rank
    calls["ep_prepare_and_dispatch_fwd"] += 1
    is_scaled = isinstance(tokens, _FakeScaledTensor1x)
    tok_data = tokens.data if is_scaled else tokens
    tok_scale = tokens.scale_inv if is_scaled else None
    b_g, s_g, h = tok_data.shape
    t_loc = (b_g * s_g) // num_procs
    k = topk_idx.shape[-1]
    tok_p = tok_data.reshape(num_procs, t_loc, h)
    idx_p = topk_idx.reshape(num_procs, t_loc, k)
    w_p = topk_weights.reshape(num_procs, t_loc, k)
    num_dp, _, _, idx_dp = _route_positions(idx_p)
    # Broadcast tokens across k slots within each dp replica: [num_dp, ep_size*t_loc*k, h].
    tok_dp = jnp.repeat(tok_p.reshape(num_dp, ep_size * t_loc, h), k, axis=1)
    w_dp = w_p.reshape(num_dp, ep_size * t_loc * k)
    if is_scaled:
      sc_p = tok_scale.reshape(num_procs, t_loc, -1)
      sc_dp = jnp.repeat(sc_p.reshape(num_dp, ep_size * t_loc, -1), k, axis=1)

    def _per_dp(t_all, w_all, i_all, sc_all):
      # Build recv buffers for all ep_size ranks in this dp replica.
      n_tot = i_all.shape[0]
      recv_x_list, recv_sc_list, recv_w_list, cnt_list = [], [], [], []
      for ep_r in range(ep_size):
        exp_x, exp_sc, exp_w, exp_c = [], [], [], []
        for le in range(e_loc):
          ge = ep_r * e_loc + le
          mask = i_all == ge
          # Pack active slots first via stable sort on ~mask.
          order = jnp.argsort(~mask, stable=True)
          cnt = jnp.sum(mask, dtype=jnp.int32)
          pos = jnp.arange(slot_stride)
          valid = pos < cnt
          take_idx = jnp.where(pos < n_tot, order[jnp.minimum(pos, n_tot - 1)], 0)
          gathered_x = jnp.where(valid[:, None], t_all[take_idx], jnp.zeros((1, h), t_all.dtype))
          gathered_w = jnp.where(valid, w_all[take_idx], jnp.zeros((1,), jnp.float32))
          exp_x.append(gathered_x)
          exp_w.append(gathered_w)
          exp_c.append(jnp.asarray(slot_stride, dtype=jnp.int32))
          if is_scaled:
            gathered_sc = jnp.where(valid[:, None], sc_all[take_idx], jnp.ones((1, sc_all.shape[-1]), sc_all.dtype))
            exp_sc.append(gathered_sc)
        recv_x_list.append(jnp.concatenate(exp_x, axis=0))
        recv_w_list.append(jnp.concatenate(exp_w, axis=0))
        cnt_list.append(jnp.stack(exp_c, axis=0))
        if is_scaled:
          recv_sc_list.append(jnp.concatenate(exp_sc, axis=0))
      out_x = jnp.stack(recv_x_list, axis=0)
      out_w = jnp.stack(recv_w_list, axis=0)
      out_c = jnp.stack(cnt_list, axis=0)
      out_sc = jnp.stack(recv_sc_list, axis=0) if is_scaled else jnp.zeros((ep_size, 1), jnp.int32)
      return out_x, out_sc, out_w, out_c

    if is_scaled:
      rx, rsc, rw, tc = jax.vmap(_per_dp)(tok_dp, w_dp, idx_dp, sc_dp)
      rsc = rsc.reshape(num_procs, recv_cap, tok_scale.shape[-1])
    else:
      rx, _, rw, tc = jax.vmap(_per_dp)(tok_dp, w_dp, idx_dp, jnp.zeros((num_dp, 1, 1), jnp.int32))
      rsc = None
    rx = rx.reshape(num_procs, recv_cap, h)
    rw = rw.reshape(num_procs, recv_cap)
    tc = tc.reshape(num_procs, e_loc)
    tot_recv = jnp.sum(tc, axis=-1, keepdims=True).astype(jnp.int32)
    # Encode idx_p inside handle_mem so combine/bwd know exact routing!
    if ep_size == 1:
      flat_idx = idx_p.reshape(num_procs, t_loc * k)
      h_mem = _FakeEp1Handle(
          _maybe_drop(flat_idx),
          _maybe_drop(idx_p),
          _maybe_drop(jnp.zeros_like(flat_idx)),
      )
    else:
      # Pack topk_idx into uint8 handle_mem [num_procs, t_loc * k * 4].
      raw = jax.lax.bitcast_convert_type(idx_p.astype(jnp.int32), jnp.uint8).reshape(num_procs, -1)
      h_mem = _maybe_drop(raw)

    rx = _maybe_drop(rx)
    rw = _maybe_drop(rw)
    tc = _maybe_drop(tc)
    tot_recv = _maybe_drop(tot_recv)
    if is_scaled:
      rsc = _maybe_drop(rsc)
      recv_out = _FakeScaledTensor1x(data=rx, scale_inv=rsc, dq_dtype=tokens.dq_dtype)
    else:
      recv_out = rx
    return recv_out, rw, tc, tot_recv, h_mem

  def _decode_idx(handle_mem, num_local_tokens, top_k):
    b_g, s_g = num_local_tokens
    t_loc = (b_g * s_g) // num_procs
    if ep_size == 1:
      return handle_mem.selected_experts.reshape(num_procs, t_loc, top_k)
    return jax.lax.bitcast_convert_type(handle_mem.reshape(num_procs, t_loc, top_k, 4), jnp.int32)

  def ep_combine_fwd(cfg, handle_mem, expert_out, num_local_tokens, out_partition_spec=None):
    del out_partition_spec
    calls["ep_combine_fwd"] += 1
    b_g, s_g = num_local_tokens
    h = expert_out.shape[-1]
    t_loc = (b_g * s_g) // num_procs
    idx_p = _decode_idx(handle_mem, num_local_tokens, cfg.top_k)
    num_dp = num_procs // ep_size
    idx_dp = idx_p.reshape(num_dp, ep_size * t_loc * cfg.top_k)
    eo_dp = expert_out.reshape(num_dp, ep_size, e_loc, slot_stride, h)

    def _per_dp(eo_r, i_all):
      n_tot = i_all.shape[0]
      out = jnp.zeros((n_tot, h), dtype=eo_r.dtype)
      for ep_r in range(ep_size):
        for le in range(e_loc):
          ge = ep_r * e_loc + le
          mask = i_all == ge
          order = jnp.argsort(~mask, stable=True)
          cnt = jnp.sum(mask, dtype=jnp.int32)
          pos = jnp.arange(slot_stride)
          valid = pos < cnt
          take_idx = jnp.where(pos < n_tot, order[jnp.minimum(pos, n_tot - 1)], 0)
          vals = jnp.where(valid[:, None], eo_r[ep_r, le], jnp.zeros((1, h), eo_r.dtype))
          out = out.at[take_idx].add(vals)
      return out.reshape(ep_size, t_loc, cfg.top_k, h).sum(axis=2)

    combined = jax.vmap(_per_dp)(eo_dp, idx_dp).reshape(b_g, s_g, h)
    return _maybe_drop(combined)

  def ep_combine_bwd(cfg, handle_mem, grad, recv_capacity_per_rank):
    del recv_capacity_per_rank
    calls["ep_combine_bwd"] += 1
    b_g, s_g, h = grad.shape
    t_loc = (b_g * s_g) // num_procs
    idx_p = _decode_idx(handle_mem, (b_g, s_g), cfg.top_k)
    num_dp = num_procs // ep_size
    idx_dp = idx_p.reshape(num_dp, ep_size * t_loc * cfg.top_k)
    g_dp = jnp.repeat(grad.reshape(num_dp, ep_size * t_loc, h), cfg.top_k, axis=1)

    def _per_dp(g_all, i_all):
      ranks = []
      for ep_r in range(ep_size):
        exps = []
        for le in range(e_loc):
          ge = ep_r * e_loc + le
          mask = i_all == ge
          order = jnp.argsort(~mask, stable=True)
          cnt = jnp.sum(mask, dtype=jnp.int32)
          n_tot = i_all.shape[0]
          pos = jnp.arange(slot_stride)
          valid = pos < cnt
          take_idx = jnp.where(pos < n_tot, order[jnp.minimum(pos, n_tot - 1)], 0)
          exps.append(jnp.where(valid[:, None], g_all[take_idx], jnp.zeros((1, h), g_all.dtype)))
        ranks.append(jnp.concatenate(exps, axis=0))
      return jnp.stack(ranks, axis=0)

    out = jax.vmap(_per_dp)(g_dp, idx_dp).reshape(num_procs, recv_cap, h)
    return _maybe_drop(out)

  def ep_dispatch_bwd(cfg, handle_mem, grad, g_recv_topk_weights, num_local_tokens, out_partition_spec=None):
    del out_partition_spec
    calls["ep_dispatch_bwd"] += 1
    b_g, s_g = num_local_tokens
    h = grad.shape[-1]
    t_loc = (b_g * s_g) // num_procs
    idx_p = _decode_idx(handle_mem, num_local_tokens, cfg.top_k)
    num_dp = num_procs // ep_size
    idx_dp = idx_p.reshape(num_dp, ep_size * t_loc * cfg.top_k)
    gx_dp = grad.reshape(num_dp, ep_size, e_loc, slot_stride, h)
    gw_dp = g_recv_topk_weights.reshape(num_dp, ep_size, e_loc, slot_stride)

    def _per_dp(gx_r, gw_r, i_all):
      n_tot = i_all.shape[0]
      dx = jnp.zeros((n_tot, h), dtype=gx_r.dtype)
      dw = jnp.zeros((n_tot,), dtype=jnp.float32)
      for ep_r in range(ep_size):
        for le in range(e_loc):
          ge = ep_r * e_loc + le
          mask = i_all == ge
          order = jnp.argsort(~mask, stable=True)
          cnt = jnp.sum(mask, dtype=jnp.int32)
          pos = jnp.arange(slot_stride)
          valid = pos < cnt
          take_idx = jnp.where(pos < n_tot, order[jnp.minimum(pos, n_tot - 1)], 0)
          dx = dx.at[take_idx].add(jnp.where(valid[:, None], gx_r[ep_r, le], 0.0))
          dw = dw.at[take_idx].add(jnp.where(valid, gw_r[ep_r, le].astype(jnp.float32), 0.0))
      return dx.reshape(ep_size, t_loc, cfg.top_k, h).sum(axis=2), dw.reshape(ep_size, t_loc, cfg.top_k)

    dx_out, dw_out = jax.vmap(_per_dp)(gx_dp, gw_dp, idx_dp)
    # Real TE 3.1 tex.ep_dispatch_bwd (multiple_results=True) returns a Python list.
    return [_maybe_drop(dx_out.reshape(b_g, s_g, h)), _maybe_drop(dw_out.reshape(b_g, s_g, cfg.top_k))]

  # ---- Quantization & Grouped GEMM / cuDNN GLU ----
  def quantize(x, quantizer):
    calls["quantize"] += 1
    # Store float8_e4m3fn payload + unit E8M0 scale_inv [..., H//32] for faithful dtype testing.
    q_data = x.astype(quantizer.q_dtype)
    scale_shape = (*x.shape[:-1], x.shape[-1] // 32)
    scale_inv = jnp.ones(scale_shape, dtype=jnp.float8_e8m0fnu)
    return _FakeScaledTensor1x(data=_maybe_drop(q_data), scale_inv=_maybe_drop(scale_inv), dq_dtype=x.dtype)

  def _make_grouped_scaled(x, quantizer, group_sizes, dq_dtype):
    if quantizer is None:
      return _FakeGroupedNoScaleTensor(data=x, first_dims=group_sizes, original_shape=x.shape)
    q_data = x.astype(quantizer.q_dtype)
    if x.ndim == 3:
      n_g = x.shape[0]
      r_sz = quantizer.scaling_mode.get_grouped_scale_shape(x.shape, n_g, False, is_padded=True, flatten_axis=2)[0]
      c_sz = quantizer.scaling_mode.get_grouped_scale_shape(x.shape, n_g, True, is_padded=True, flatten_axis=2)[0]
      flat_ax = 2
    else:
      n_g = int(group_sizes.size) if group_sizes is not None else 1
      r_sz = quantizer.scaling_mode.get_grouped_scale_shape(x.shape, n_g, False, is_padded=True, flatten_axis=1)[0]
      c_sz = quantizer.scaling_mode.get_grouped_scale_shape(x.shape, n_g, True, is_padded=True, flatten_axis=1)[0]
      flat_ax = 1
    r_sc = jnp.ones((r_sz,), dtype=jnp.float8_e8m0fnu)
    c_sc = jnp.ones((c_sz,), dtype=jnp.float8_e8m0fnu)
    return _FakeScaledTensorFactory.create(
        data=q_data.reshape(-1),
        scale_inv=r_sc,
        colwise_data=q_data.reshape(-1),
        colwise_scale_inv=c_sc,
        scaling_mode=quantizer.scaling_mode,
        dq_dtype=dq_dtype,
        data_layout="N",
        q_layout=quantizer.q_layout,
        flatten_axis=flat_ax,
        first_dims=group_sizes,
        original_shape=x.shape,
        pre_swizzled=True,
    )

  def grouped_quantize(x, quantizer, group_sizes=None, flatten_axis=-1):
    del flatten_axis
    return _make_grouped_scaled(x, quantizer, group_sizes, x.dtype)

  def grouped_requantize(x, scale_inv, group_sizes, quantizer, compute_dtype):
    del scale_inv
    calls["grouped_requantize"] += 1
    return _make_grouped_scaled(x.astype(compute_dtype), quantizer, group_sizes, compute_dtype)

  def _unpack_g(t):
    if isinstance(t, _FakeGroupedNoScaleTensor):
      return t.data, t.first_dims, t.data.dtype
    return t.data.reshape(t.original_shape).astype(t.dq_dtype), t.first_dims, t.dq_dtype

  def grouped_gemm(lhs, rhs, contracting_dims, bias=None):
    calls["grouped_gemm"] += 1
    a, gs_a, out_dtype = _unpack_g(lhs)
    b, gs_b, _ = _unpack_g(rhs)
    gs = gs_a if gs_a is not None else gs_b
    n_g = int(gs.size)
    if contracting_dims == ((1,), (1,)):
      # [M, K] x [E, K, N] -> [M, N]
      a_g = a.reshape(n_g, -1, a.shape[-1])
      out = jnp.einsum("emk,ekn->emn", a_g, b).reshape(-1, b.shape[-1])
      if bias is not None:
        out = (out.reshape(n_g, -1, b.shape[-1]) + bias[:, None, :]).reshape(-1, b.shape[-1])
      return out.astype(out_dtype)
    if contracting_dims == ((1,), (2,)):
      # [M, N] x [E, K, N] -> [M, K]
      a_g = a.reshape(n_g, -1, a.shape[-1])
      return jnp.einsum("emn,ekn->emk", a_g, b).reshape(-1, b.shape[1]).astype(out_dtype)
    if contracting_dims == ((0,), (0,)):
      # [M, K]^T x [M, N] -> [E, K, N]
      a_g = a.reshape(n_g, -1, a.shape[-1])
      b_g = b.reshape(n_g, -1, b.shape[-1])
      return jnp.einsum("emk,emn->ekn", a_g, b_g).astype(out_dtype)
    raise ValueError(f"Unsupported contracting_dims={contracting_dims}")

  def grouped_dbias(grad, group_sizes):
    n_g = int(group_sizes.size)
    return jnp.sum(grad.reshape(n_g, -1, grad.shape[-1]), axis=1)

  def pack_gated_activation_pair(gate, up):
    blocks = gate.shape[-1] // 32
    return jnp.stack(
        (gate.reshape(*gate.shape[:-1], blocks, 32), up.reshape(*up.shape[:-1], blocks, 32)),
        axis=-2,
    ).reshape(*gate.shape[:-1], 2 * gate.shape[-1])

  def unpack_gated_activation_pair(interleaved):
    n = interleaved.shape[-1] // 2
    blocks = n // 32
    paired = interleaved.reshape(*interleaved.shape[:-1], blocks, 2, 32)
    return (
        paired[..., 0, :].reshape(*interleaved.shape[:-1], n),
        paired[..., 1, :].reshape(*interleaved.shape[:-1], n),
    )

  def grouped_gemm_glu(a, b, sfa, sfb, padded_offsets, prob, *, compute_dtype, output_dtype, act_func="swiglu"):
    del sfa, sfb, act_func
    calls["grouped_gemm_glu"] += 1
    rows, hidden, _ = a.shape
    n_g, combined, _ = b.shape
    del padded_offsets
    a_g = a.reshape(n_g, -1, hidden).astype(compute_dtype)
    # b is [E, 2N, K] with interleaved 32-col gate/up blocks.
    c_2d = jnp.einsum("emk,enk->emn", a_g, b.astype(compute_dtype)).reshape(rows, combined).astype(compute_dtype)
    gate, up = unpack_gated_activation_pair(c_2d)
    inter = (jax.nn.silu(gate) * up * prob.reshape(rows, 1).astype(compute_dtype)).astype(output_dtype)
    r_sz = _FakeScalingMode.get_grouped_scale_shape((rows, combined // 2), n_g, False)[0]
    c_sz = _FakeScalingMode.get_grouped_scale_shape((rows, combined // 2), n_g, True)[0]
    return (
        c_2d,
        inter,
        inter,
        jnp.ones((r_sz,), dtype=jnp.float8_e8m0fnu),
        jnp.ones((c_sz,), dtype=jnp.float8_e8m0fnu),
    )

  def grouped_gemm_dglu(a, b, c, sfa, sfb, padded_offsets, prob, *, output_dtype, act_func="dswiglu"):
    del sfa, sfb, padded_offsets, act_func
    calls["grouped_gemm_dglu"] += 1
    rows, hidden = a.shape
    n_g, inter_dim, _ = b.shape
    a_g = a.reshape(n_g, -1, hidden).astype(c.dtype)
    d_inter = jnp.einsum("emh,enh->emn", a_g, b.astype(c.dtype)).reshape(rows, inter_dim)
    gate, up = unpack_gated_activation_pair(c)
    unweighted = jax.nn.silu(gate) * up
    dprob = jnp.sum(d_inter * unweighted, axis=-1).astype(jnp.float32)
    d_inter_w = d_inter * prob.reshape(rows, 1).astype(c.dtype)
    silu_g, silu_vjp = jax.vjp(jax.nn.silu, gate)
    d_up = d_inter_w * silu_g
    (d_gate,) = silu_vjp(d_inter_w * up)
    d_comb = pack_gated_activation_pair(d_gate, d_up).astype(output_dtype)
    r_sz = _FakeScalingMode.get_grouped_scale_shape((rows, 2 * inter_dim), n_g, False)[0]
    c_sz = _FakeScalingMode.get_grouped_scale_shape((rows, 2 * inter_dim), n_g, True)[0]
    return (
        d_comb,
        d_comb,
        dprob,
        jnp.ones((r_sz,), dtype=jnp.float8_e8m0fnu),
        jnp.ones((c_sz,), dtype=jnp.float8_e8m0fnu),
    )

  def grouped_gemm_glu_dependencies_available(*, act_func="swiglu"):
    del act_func
    return (cudnn_available, "" if cudnn_available else "disabled in test")

  def get_moe_recv_capacity_per_rank(
      *, num_experts, num_experts_per_tok, max_tokens_per_rank, ep_size, recv_capacity_factor=None, use_cudnn_fusion=True
  ):
    del num_experts, num_experts_per_tok, max_tokens_per_rank, ep_size, recv_capacity_factor, use_cudnn_fusion
    return recv_cap

  # Build fake module hierarchy.
  te_root = types.ModuleType("transformer_engine")
  te_jax = types.ModuleType("transformer_engine.jax")
  te_tex = types.ModuleType("transformer_engine.jax.cpp_extensions")
  te_tex_ep = types.ModuleType("transformer_engine.jax.cpp_extensions.ep")
  te_router = types.ModuleType("transformer_engine.jax.router")
  te_moe = types.ModuleType("transformer_engine.jax.moe")
  te_quantize = types.ModuleType("transformer_engine.jax.quantize")
  te_sharding = types.ModuleType("transformer_engine.jax.sharding")
  te_dense = types.ModuleType("transformer_engine.jax.dense")
  te_ep = types.ModuleType("transformer_engine.jax.ep")
  te_ext = types.ModuleType("transformer_engine_jax")
  te_ext.get_device_compute_capability = lambda _dev=0: 100

  te_tex.EpLayerConfig = _FakeEpLayerConfig
  te_tex.ep_prepare_and_dispatch_fwd = ep_prepare_and_dispatch_fwd
  te_tex.ep_combine_fwd = ep_combine_fwd
  te_tex.ep_combine_bwd = ep_combine_bwd
  te_tex.ep_dispatch_bwd = ep_dispatch_bwd
  te_tex.quantize = quantize
  te_tex.grouped_quantize = grouped_quantize
  if has_grouped_requantize:
    te_tex.grouped_requantize = grouped_requantize
  te_tex.grouped_gemm = grouped_gemm
  te_tex.grouped_dbias = grouped_dbias
  te_tex.pack_gated_activation_pair = pack_gated_activation_pair
  te_tex.unpack_gated_activation_pair = unpack_gated_activation_pair
  te_tex.grouped_gemm_glu = grouped_gemm_glu
  te_tex.grouped_gemm_dglu = grouped_gemm_dglu
  te_tex.grouped_gemm_glu_dependencies_available = grouped_gemm_glu_dependencies_available
  te_tex.noop_collective_op_set = object()
  te_tex.ep = te_tex_ep

  te_router.fused_topk_with_score_function = fused_topk_with_score_function
  te_moe.get_moe_recv_capacity_per_rank = get_moe_recv_capacity_per_rank
  te_sharding.MeshResource = _FakeMeshResource
  te_sharding.global_shard_guard = global_shard_guard
  te_sharding.global_mesh_resource = global_mesh_resource
  te_sharding.is_mesh_available = is_mesh_available

  te_quantize.ScalingMode = _FakeScalingMode
  te_quantize.QuantizeLayout = _FakeQuantizeLayout
  te_quantize.TensorUsage = _FakeTensorUsage
  te_quantize.QuantizerFactory = _FakeQuantizerFactory
  te_quantize.QuantizerSet = _FakeQuantizerSet
  te_quantize.GroupedQuantizer = _FakeGroupedQuantizer
  te_quantize.GroupedScaledTensor1x = _FakeGroupedScaledTensor1x
  te_quantize.GroupedNoScaleTensor = _FakeGroupedNoScaleTensor
  te_quantize.ScaledTensor2x = _FakeScaledTensor2x
  te_quantize.ScaledTensorFactory = _FakeScaledTensorFactory

  te_jax.cpp_extensions = te_tex
  te_jax.router = te_router
  te_jax.moe = te_moe
  te_jax.quantize = te_quantize
  te_jax.sharding = te_sharding
  te_jax.dense = te_dense
  te_jax.ep = te_ep
  te_root.jax = te_jax

  modules = {
      "transformer_engine": te_root,
      "transformer_engine.jax": te_jax,
      "transformer_engine.jax.cpp_extensions": te_tex,
      "transformer_engine.jax.cpp_extensions.ep": te_tex_ep,
      "transformer_engine.jax.router": te_router,
      "transformer_engine.jax.moe": te_moe,
      "transformer_engine.jax.quantize": te_quantize,
      "transformer_engine.jax.sharding": te_sharding,
      "transformer_engine.jax.dense": te_dense,
      "transformer_engine.jax.ep": te_ep,
      "transformer_engine_jax": te_ext,
  }
  return modules, calls


class _FakeParam:

  def __init__(self, val):
    self._val = val

  def __getitem__(self, _idx):
    return self._val


class _FakeGate:

  def __init__(self, kernel, bias=None):
    self.kernel = _FakeParam(kernel)
    self.bias = _FakeParam(bias) if bias is not None else None


class _FakeRoutedMoE:
  """Minimal stand-in for `RoutedMoE` exercising `batch_split_te_moe` & `moe.py` hooks."""

  def __init__(
      self,
      *,
      mesh: Mesh,
      shard_mode: ShardMode,
      num_experts: int,
      num_experts_per_tok: int,
      gate_kernel: jax.Array,
      wi: jax.Array,
      wo: jax.Array,
      te_gmm_quantization: str = "te_mxfp8",
      disable_cudnn: bool = False,
      quant_before_fsdp_ag: bool = False,
      routed_score_func: str = "softmax",
      load_balance_loss_weight: float = 0.0,
      routed_bias_update_rate: float = 0.0,
      gate_bias: jax.Array | None = None,
      custom_rule: Any = None,
      wi_kernel_axes: tuple[str | None, ...] = ("exp", "embed", "mlp"),
      wo_kernel_axes: tuple[str | None, ...] = ("exp", "mlp", "embed"),
      per_expert_scale: jax.Array | None = None,
      wi_0_bias: jax.Array | None = None,
      wi_1_bias: jax.Array | None = None,
      wo_bias: jax.Array | None = None,
      native_layout: bool = False,
  ):
    self.mesh = mesh
    self.num_experts = num_experts
    self.num_experts_per_tok = num_experts_per_tok
    self.dtype = jnp.bfloat16
    self._expert_parallelism_name = "expert"
    self.gate = _FakeGate(gate_kernel, gate_bias)
    self.use_gate_bias = gate_bias is not None
    self.wi = _FakeParam(wi)
    self.wo = _FakeParam(wo)
    self.wi_scale = None
    self.wo_scale = None
    self.per_expert_scale = _FakeParam(per_expert_scale) if per_expert_scale is not None else None
    has_bias = wi_0_bias is not None
    self.wi_0_bias = _FakeParam(wi_0_bias) if has_bias else None
    self.wi_1_bias = _FakeParam(wi_1_bias) if has_bias else None
    self.wo_bias = _FakeParam(wo_bias) if has_bias else None
    self.wi_kernel_axes = wi_kernel_axes
    self.wo_kernel_axes = wo_kernel_axes
    self.config = types.SimpleNamespace(
        te_moe_block=True,
        te_gmm_quantization=te_gmm_quantization,
        te_moe_disable_cudnn_gmm_fusion=disable_cudnn,
        te_moe_cudnn_native_weight_layout=native_layout,
        te_moe_quantize_before_fsdp_all_gather=quant_before_fsdp_ag,
        shard_mode=shard_mode,
        mlp_activations=["silu"],
        mlp_bias=has_bias,
        routed_score_func=routed_score_func,
        n_routing_groups=-1,
        topk_routing_group=-1,
        routed_scaling_factor=1.0,
        load_balance_loss_weight=load_balance_loss_weight,
        routed_bias_update_rate=routed_bias_update_rate,
        use_random_routing=False,
        custom_mesh_and_rule=custom_rule,
        num_experts=num_experts,
        gradient_accumulation_steps=1,
        use_ring_of_experts=False,
        defer_small_all_reduces=False,
        dtype=jnp.bfloat16,
    )

  def should_update_load_balance(self) -> bool:
    return self.config.routed_bias_update_rate > 0.0

  @property
  def wi_cudnn_native(self):
    # With native_layout=True the tests store the [E, 2N, K] weight in `wi`; RoutedMoE names it `wi_cudnn_native`.
    return self.wi

  # Bind real RoutedMoE hook methods so tests exercise moe.py delegation directly.
  _batch_split_use_te_moe = moe.RoutedMoE._batch_split_use_te_moe  # pylint: disable=protected-access
  batch_split_route = moe.RoutedMoE.batch_split_route
  batch_split_dispatch = moe.RoutedMoE.batch_split_dispatch
  batch_split_experts = moe.RoutedMoE.batch_split_experts
  batch_split_combine = moe.RoutedMoE.batch_split_combine
  batch_split_combine_bwd = moe.RoutedMoE.batch_split_combine_bwd
  batch_split_dispatch_bwd = moe.RoutedMoE.batch_split_dispatch_bwd
  batch_split_finalize_bias_updates = moe.RoutedMoE.batch_split_finalize_bias_updates
  batch_split_wgrad_partial_sds = moe.RoutedMoE.batch_split_wgrad_partial_sds
  batch_split_zero_wgrad_partials = moe.RoutedMoE.batch_split_zero_wgrad_partials


def _reference_moe(
    x,
    gate_k,
    wi,
    wo,
    top_k,
    score_func="softmax",
    gate_bias=None,
    lb_weight=0.0,
    wi_0_bias=None,
    wi_1_bias=None,
    wo_bias=None,
    per_expert_scale=None,
):
  """Pure-JAX dense MoE reference for forward & gradient parity."""
  e = gate_k.shape[-1]
  x_bf = x.astype(jnp.bfloat16)
  logits = jnp.einsum("bsh,he->bse", x_bf, gate_k.astype(jnp.bfloat16)).reshape(-1, e).astype(jnp.float32)
  scores = jax.nn.sigmoid(logits) if score_func == "sigmoid" else jax.nn.softmax(logits, axis=-1)
  sel_scores = scores + gate_bias if gate_bias is not None else scores
  idx = jax.lax.stop_gradient(jnp.argsort(sel_scores, axis=-1)[..., -top_k:])
  rm = jnp.any(jax.nn.one_hot(idx, e, dtype=jnp.bool_), axis=-2)
  masked = jnp.where(rm, scores, 0.0)
  if score_func == "sigmoid":
    masked = masked / jnp.maximum(jnp.sum(masked, axis=-1, keepdims=True), 1e-6)
  w = jnp.take_along_axis(masked.astype(jnp.bfloat16), idx, axis=-1).astype(jnp.float32)
  x_flat = x_bf.reshape(-1, x.shape[-1])
  wi_bf = wi.astype(jnp.bfloat16)
  wo_bf = wo.astype(jnp.bfloat16)
  if per_expert_scale is not None:
    wo_bf = wo_bf * per_expert_scale.astype(jnp.bfloat16)[:, None, None]
  n = wi.shape[-1] // 2
  # Compute expert outputs per token.
  wi_sel = wi_bf[idx]  # [T, K, H, 2N]
  wo_sel = wo_bf[idx]  # [T, K, N, H]
  h_comb = jnp.einsum("th,tkhn->tkn", x_flat, wi_sel)
  gate, up = h_comb[..., :n], h_comb[..., n:]
  if wi_0_bias is not None:
    gate = gate + wi_0_bias.astype(jnp.bfloat16)[idx]
  if wi_1_bias is not None:
    up = up + wi_1_bias.astype(jnp.bfloat16)[idx]
  inter = jax.nn.silu(gate) * up * w[..., None].astype(jnp.bfloat16)
  out_tok = jnp.einsum("tkn,tknh->tkh", inter, wo_sel)
  if wo_bias is not None:
    out_tok = out_tok + wo_bias.astype(jnp.bfloat16)[idx]
  out = jnp.sum(out_tok, axis=1).reshape(x.shape).astype(jnp.bfloat16)
  if lb_weight > 0.0:
    t_tot = logits.shape[0]
    p_e = jnp.sum(scores, axis=0)
    n_e = jnp.sum(rm.astype(jnp.float32), axis=0)
    lb = ((e * lb_weight) / (top_k * t_tot * t_tot) * jnp.sum(p_e * n_e)).astype(jnp.bfloat16)
  else:
    lb = jnp.zeros((), dtype=jnp.bfloat16)
  return out, lb


def _make_mesh(shape_dict: dict[str, int], explicit: bool = False) -> Mesh:
  devs = np.array(jax.devices()[: int(np.prod(list(shape_dict.values())))])
  devs = devs.reshape(tuple(shape_dict.values()))
  axes = tuple(shape_dict.keys())
  if explicit:
    return Mesh(devs, axes, axis_types=(AxisType.Explicit,) * len(axes))
  return Mesh(devs, axes)


# =============================================================================
# Test Cases
# =============================================================================


class BatchSplitTeMoeTest(unittest.TestCase):

  def _run_staged_fwd_bwd(
      self,
      m: _FakeRoutedMoE,
      x: jax.Array,
      *,
      fsdp_weights_prefetched: bool = False,
      use_remat_replay: bool = False,
      dispatch_ckpt_mode: str = "remat",
  ):
    """Runs the 6 batch-split stages manually with exact VJP plumbing."""
    policy = (
        adc.checkpoint_policies.save_only_these_names("te_moe_dispatch_remat_location")
        if dispatch_ckpt_mode == "device"
        else adc.checkpoint_policies.nothing_saveable
    )

    def _loss_and_aux(x_in, gate_k, wi_w, wo_w):
      orig_gk, orig_wi, orig_wo = m.gate.kernel, m.wi, m.wo
      try:
        m.gate.kernel = _FakeParam(gate_k)
        m.wi = _FakeParam(wi_w)
        m.wo = _FakeParam(wo_w)

        # Stage 1: Route
        moe_in, route_in, seq_lb = m.batch_split_route(x_in)
        # Stage 2: Dispatch
        xv, xs, route_ag = m.batch_split_dispatch(moe_in, route_in)
        route_res = batch_split_te_moe.extract_route_residual(route_ag)

        # Stage 3: Experts (under checkpoint)
        def _exp_fn(xv_in, xs_in, rw_in, wi_in, wo_in):
          m.wi = _FakeParam(wi_in)
          m.wo = _FakeParam(wo_in)
          r_ag_cur = dataclasses.replace(route_ag, recv_topk_weights=rw_in)
          yp, _, aux = m.batch_split_experts(
              moe_in,
              xv_in,
              xs_in,
              r_ag_cur,
              fsdp_weights_prefetched=fsdp_weights_prefetched,
          )
          return yp, aux

        exp_ckpt = jax.checkpoint(_exp_fn, policy=policy)
        y_part, exp_vjp, aux = jax.vjp(exp_ckpt, xv, xs, route_ag.recv_topk_weights, wi_w, wo_w, has_aux=True)
        # Stage 4: Combine
        out = m.batch_split_combine(y_part, moe_in, route_ag=route_ag)
        loss = jnp.sum(out.astype(jnp.float32)) + (
            jnp.asarray(0.0, jnp.float32) if seq_lb is None else seq_lb.astype(jnp.float32)
        )

        # Backward stages matching B4->B1:
        g_out = jnp.ones_like(out)
        rebuilt_ag = batch_split_te_moe.rebuild_route_ag(route_in, route_res)
        if use_remat_replay:
          _, _, rebuilt_ag = m.batch_split_dispatch(moe_in, route_in, precomputed_meta=route_res)
        # Stage 5: Combine BWD
        g_yp = m.batch_split_combine_bwd(g_out, moe_in, route_ag=rebuilt_ag)
        # Experts BWD
        g_xv, g_xs, g_rw, g_wi, g_wo = exp_vjp(g_yp)
        if xs is None:
          assert g_xs is None, f"Expected None cotangent when x_scale_ag is None, got {g_xs}"
        else:
          # Symbolic zero cotangent for float8_e8m0fnu is dropped by batch_split.py.
          del g_xs
        # Stage 6: Dispatch BWD
        d_x_disp, (d_topk_w,) = m.batch_split_dispatch_bwd(moe_in, route_in, g_xv, (g_rw,), route_ag=rebuilt_ag)

        # Route BWD (combining d_x_disp, d_topk_w, and seq_lb).
        def _route_for_vjp(xi, gk):
          m.gate.kernel = _FakeParam(gk)
          mi, ri, slb = m.batch_split_route(xi)
          return mi, ri.topk_weights, (jnp.zeros((), dtype=m.dtype) if slb is None else slb)

        _, r_vjp = jax.vjp(_route_for_vjp, x_in, gate_k)
        g_slb = jnp.ones((), dtype=m.dtype) if seq_lb is not None else jnp.zeros((), dtype=m.dtype)
        d_x_tot, d_gk = r_vjp((d_x_disp, d_topk_w, g_slb))
        return loss, out, aux, (d_x_tot, d_gk, g_wi, g_wo)
      finally:
        m.gate.kernel, m.wi, m.wo = orig_gk, orig_wi, orig_wo

    return _loss_and_aux

  def test_version_guards_and_older_te(self):
    # Missing TE entirely -> returns reason string, does not raise.
    with mock.patch.dict(sys.modules, {"transformer_engine": None, "transformer_engine.jax": None}):
      reason = batch_split_te_moe.check_te_moe_batch_split_supported()
      self.assertIsNotNone(reason)
      self.assertIn("not installed", reason)

    # Partial TE missing newer 3.1 symbols -> lists missing symbols cleanly.
    mods, _ = _install_fake_te(ep_size=2, num_experts=4, num_procs=4, recv_cap=32)
    delattr(mods["transformer_engine.jax.cpp_extensions"], "ep_prepare_and_dispatch_fwd")
    delattr(mods["transformer_engine.jax.cpp_extensions"], "ep_combine_bwd")
    with mock.patch.dict(sys.modules, mods):
      reason = batch_split_te_moe.check_te_moe_batch_split_supported()
      self.assertIsNotNone(reason)
      self.assertIn("ep_prepare_and_dispatch_fwd", reason)
      self.assertIn("ep_combine_bwd", reason)

    # Full TE 3.1 stub -> returns None.
    mods_ok, _ = _install_fake_te(ep_size=2, num_experts=4, num_procs=4, recv_cap=32)
    with mock.patch.dict(sys.modules, mods_ok):
      self.assertIsNone(batch_split_te_moe.check_te_moe_batch_split_supported())

  def test_route_pytrees_and_explicit_rebuild_sharding(self):
    mesh = _make_mesh({"fsdp": 2, "expert": 2}, explicit=True)
    with jax.set_mesh(mesh):
      sh3 = NamedSharding(mesh, P(("fsdp", "expert"), None, None))
      sh2 = NamedSharding(mesh, P(("fsdp", "expert"), None))
      r_in = batch_split_te_moe.TeRouteIn(
          topk_weights=jax.device_put(jnp.ones((4, 2, 2), jnp.float32), sh3),
          topk_idx=jax.device_put(jnp.zeros((4, 2, 2), jnp.int32), sh3),
          expert_counts=jax.device_put(jnp.ones((4,), jnp.int32), NamedSharding(mesh, P())),
      )
      r_ag = batch_split_te_moe.TeRouteAg(
          recv_topk_weights=jax.device_put(jnp.ones((4, 16), jnp.float32), sh2),
          token_counts=jax.device_put(jnp.full((4, 2), 8, jnp.int32), sh2),
          handle_mem=jax.device_put(jnp.zeros((4, 32), jnp.uint8), sh2),
          total_recv_tokens=jax.device_put(jnp.full((4, 1), 16, jnp.int32), sh2),
          recv_capacity=jax.device_put(jnp.asarray(16, jnp.int32), NamedSharding(mesh, P())),
          expert_counts=r_in.expert_counts,
      )
      # Verify ONLY topk_weights / recv_topk_weights are inexact leaves.
      in_inexact = [a for a in jax.tree_util.tree_leaves(r_in) if jnp.issubdtype(a.dtype, jnp.inexact)]
      ag_inexact = [a for a in jax.tree_util.tree_leaves(r_ag) if jnp.issubdtype(a.dtype, jnp.inexact)]
      self.assertEqual(len(in_inexact), 1)
      self.assertEqual(len(ag_inexact), 1)

      res = batch_split_te_moe.extract_route_residual(r_ag)
      self.assertIsInstance(res, batch_split_te_moe.TeRouteRes)
      rebuilt = batch_split_te_moe.rebuild_route_ag(r_in, res)
      self.assertEqual(jax.tree_util.tree_structure(rebuilt), jax.tree_util.tree_structure(r_ag))
      self.assertEqual(jax.typeof(rebuilt.total_recv_tokens).sharding, jax.typeof(r_ag.total_recv_tokens).sharding)
      self.assertEqual(rebuilt.total_recv_tokens.shape, r_ag.total_recv_tokens.shape)
      self.assertEqual(rebuilt.recv_capacity.shape, ())

  @pytest.mark.scheduled_only
  def test_mxfp8_cudnn_glu_and_unfused_and_bf16_parity(self):
    """Verifies forward+backward parity for MXFP8 cuDNN GLU, MXFP8 unfused, and BF16."""
    mesh = _make_mesh({"expert": 4}, explicit=False)
    e, k, h, n_ffn, recv_cap = 4, 2, 512, 32, 16
    key = jax.random.PRNGKey(0)
    k1, k2, k3, k4 = jax.random.split(key, 4)
    x = jax.random.normal(k1, (4, 2, h), jnp.bfloat16) * 0.25
    gate_k = jax.random.normal(k2, (h, e), jnp.bfloat16) * 0.1
    wi = jax.random.normal(k3, (e, h, 2 * n_ffn), jnp.bfloat16) * 0.1
    wo = jax.random.normal(k4, (e, n_ffn, h), jnp.bfloat16) * 0.1

    def _ref_loss(xi, gk, w_i, w_o):
      out, lb = _reference_moe(xi, gk, w_i, w_o, k, lb_weight=0.05)
      return jnp.sum(out.astype(jnp.float32)) + lb.astype(jnp.float32)

    ref_out, _ = _reference_moe(x, gate_k, wi, wo, k, lb_weight=0.05)
    ref_loss, ref_grads = jax.value_and_grad(_ref_loss, argnums=(0, 1, 2, 3))(x, gate_k, wi, wo)

    cases = [
        ("te_mxfp8_cudnn", "te_mxfp8", False, True),
        ("te_mxfp8_unfused", "te_mxfp8", True, False),
        ("te_no_quant_bf16", "te_no_quant", True, False),
    ]
    for name, gmm_q, disable_cudnn, expect_glu in cases:
      with self.subTest(name=name):
        mods, calls = _install_fake_te(ep_size=4, num_experts=e, num_procs=4, recv_cap=recv_cap, cudnn_available=True)
        with (
            mock.patch.dict(sys.modules, mods),
            mock.patch.object(max_utils, "_te_moe_bootstrap_signature", (4, 0, 4, e, 2, recv_cap, h, False)),
            jax.set_mesh(mesh),
        ):
          m = _FakeRoutedMoE(
              mesh=mesh,
              shard_mode=ShardMode.AUTO,
              num_experts=e,
              num_experts_per_tok=k,
              gate_kernel=gate_k,
              wi=wi,
              wo=wo,
              te_gmm_quantization=gmm_q,
              disable_cudnn=disable_cudnn,
              load_balance_loss_weight=0.05,
              routed_bias_update_rate=0.001,
          )
          run_fn = jax.jit(self._run_staged_fwd_bwd(m, x, use_remat_replay=name == "te_mxfp8_cudnn"))
          loss, out, aux, grads = run_fn(x, gate_k, wi, wo)
          self.assertTrue(np.all(np.isfinite(np.asarray(out))))
          self.assertTrue(all(np.all(np.isfinite(np.asarray(g))) for g in grads))
          # Check MXFP8 dispatch wire + grouped_requantize and cuDNN GLU/dGLU invocation.
          if gmm_q == "te_mxfp8":
            self.assertGreater(calls["quantize"], 0)
            self.assertGreater(calls["grouped_requantize"], 0)
            atol, rtol = 0.25, 0.25  # E4M3 quantization noise
          else:
            self.assertEqual(calls["quantize"], 0)
            self.assertEqual(calls["grouped_requantize"], 0)
            atol, rtol = 2e-2, 2e-2
          if expect_glu:
            self.assertGreater(calls["grouped_gemm_glu"], 0)
            self.assertGreater(calls["grouped_gemm_dglu"], 0)
          else:
            self.assertEqual(calls["grouped_gemm_glu"], 0)
          np.testing.assert_allclose(np.asarray(out, np.float32), np.asarray(ref_out, np.float32), rtol=rtol, atol=atol)
          np.testing.assert_allclose(float(loss), float(ref_loss), rtol=rtol, atol=max(atol, 0.5))
          # d_gate_kernel must be non-zero (proves dprob -> d_recv_w -> ep_dispatch_bwd -> router VJP!).
          self.assertGreater(float(jnp.linalg.norm(grads[1])), 1e-4)
          for g, rg in zip(grads, ref_grads):
            np.testing.assert_allclose(
                np.asarray(g, np.float32), np.asarray(rg, np.float32), rtol=rtol, atol=max(atol, 0.5)
            )
          # Verify BatchSplitExpertsAux carries counts + TE capacity intermediates.
          self.assertIsInstance(aux, moe.BatchSplitExpertsAux)
          self.assertEqual(int(jnp.sum(aux.counts)), 4 * 2 * k)
          self.assertEqual(aux.te_total_recv_tokens.shape, (4, 1))
          self.assertEqual(int(aux.te_recv_capacity), recv_cap)
          bias_upd = m.batch_split_finalize_bias_updates(aux.counts + aux.counts)
          self.assertEqual(bias_upd.shape, (e,))

  @pytest.mark.scheduled_only
  def test_native_fc1_layout_matches_standard(self):
    """The cuDNN-native [E, 2N, K] FC1 storage gives the standard layout's outputs and (re-laid-out) gradients."""
    mesh = _make_mesh({"expert": 4}, explicit=False)
    e, k, h, n_ffn, recv_cap = 4, 2, 512, 64, 16
    k1, k2, k3, k4 = jax.random.split(jax.random.PRNGKey(0), 4)
    x = jax.random.normal(k1, (4, 2, h), jnp.bfloat16) * 0.25
    gate_k = jax.random.normal(k2, (h, e), jnp.bfloat16) * 0.1
    wi = jax.random.normal(k3, (e, h, 2 * n_ffn), jnp.bfloat16) * 0.1
    wo = jax.random.normal(k4, (e, n_ffn, h), jnp.bfloat16) * 0.1

    def _to_native(w):  # [E, K, 2N] gate|up -> [E, 2N, K] with gate/up in 32-row blocks
      gate, up = jnp.split(w, 2, axis=-1)
      blocks = gate.shape[-1] // 32
      packed = jnp.stack((gate.reshape(*gate.shape[:-1], blocks, 32), up.reshape(*up.shape[:-1], blocks, 32)), axis=-2)
      return packed.reshape(w.shape).transpose(0, 2, 1)

    def _run(native, gmm_q, disable_cudnn):
      mods, calls = _install_fake_te(ep_size=4, num_experts=e, num_procs=4, recv_cap=recv_cap, cudnn_available=True)
      with (
          mock.patch.dict(sys.modules, mods),
          mock.patch.object(max_utils, "_te_moe_bootstrap_signature", (4, 0, 4, e, 2, recv_cap, h, False)),
          jax.set_mesh(mesh),
      ):
        w = _to_native(wi) if native else wi
        m = _FakeRoutedMoE(
            mesh=mesh,
            shard_mode=ShardMode.AUTO,
            num_experts=e,
            num_experts_per_tok=k,
            gate_kernel=gate_k,
            wi=w,
            wo=wo,
            te_gmm_quantization=gmm_q,
            disable_cudnn=disable_cudnn,
            load_balance_loss_weight=0.05,
            routed_bias_update_rate=0.001,
            wi_kernel_axes=("exp", "mlp", "embed") if native else ("exp", "embed", "mlp"),
            native_layout=native,
        )
        _, out, _, grads = jax.jit(self._run_staged_fwd_bwd(m, x))(x, gate_k, w, wo)
        return np.asarray(out, np.float32), [np.asarray(g, np.float32) for g in grads], calls["grouped_gemm_glu"]

    out, grads, glu_calls = _run(False, "te_mxfp8", False)
    n_out, n_grads, n_glu_calls = _run(True, "te_mxfp8", False)
    self.assertGreater(glu_calls, 0)
    self.assertGreater(n_glu_calls, 0)
    self.assertEqual(n_grads[2].shape, (e, 2 * n_ffn, h))
    self.assertGreater(float(np.abs(grads[2]).max()), 1e-2)
    np.testing.assert_allclose(n_out, out, rtol=1e-2, atol=1e-3)
    np.testing.assert_allclose(
        n_grads[2], np.asarray(_to_native(jnp.asarray(grads[2])), np.float32), rtol=1e-2, atol=1e-3
    )
    for n_g, g in zip((n_grads[0], n_grads[1], n_grads[3]), (grads[0], grads[1], grads[3])):
      np.testing.assert_allclose(n_g, g, rtol=1e-2, atol=1e-3)
    # The native layout is only used with the fused GLU: without it the experts stage refuses to run.
    with self.assertRaisesRegex(ValueError, "requires the fused cuDNN GLU"):
      _run(True, "te_mxfp8", True)

  def test_native_fc1_layout_matches_standard_with_quantized_fsdp_gather(self):
    """Native vs standard FC1 storage under FSDP=2 quantize-before-all-gather, sharding embed or the gated mlp axis."""
    mesh = _make_mesh({"fsdp": 2, "expert": 2}, explicit=False)
    # 2N = 256 (8 blocks of 32): the standard run's gated-axis gather is followed by a non-trivial gate/up interleave.
    e, k, h, n_ffn, recv_cap = 4, 2, 128, 128, 32
    k1, k2, k3, k4 = jax.random.split(jax.random.PRNGKey(2), 4)
    x = jax.random.normal(k1, (4, 2, h), jnp.bfloat16) * 0.2
    gate_k = jax.random.normal(k2, (h, e), jnp.bfloat16) * 0.1
    wi = jax.random.normal(k3, (e, h, 2 * n_ffn), jnp.bfloat16) * 0.1
    wo = jax.random.normal(k4, (e, n_ffn, h), jnp.bfloat16) * 0.1

    def _to_native(w):
      gate, up = jnp.split(w, 2, axis=-1)
      blocks = gate.shape[-1] // 32
      packed = jnp.stack((gate.reshape(*gate.shape[:-1], blocks, 32), up.reshape(*up.shape[:-1], blocks, 32)), axis=-2)
      return packed.reshape(w.shape).transpose(0, 2, 1)

    def _run(native, rules):
      mods, _ = _install_fake_te(ep_size=2, num_experts=e, num_procs=4, recv_cap=recv_cap, cudnn_available=True)
      with (
          mock.patch.dict(sys.modules, mods),
          mock.patch.object(max_utils, "_te_moe_bootstrap_signature", (4, 0, 2, e, 2, recv_cap, h, False)),
          nn.logical_axis_rules(rules),
          jax.set_mesh(mesh),
      ):
        w = _to_native(wi) if native else wi
        m = _FakeRoutedMoE(
            mesh=mesh,
            shard_mode=ShardMode.AUTO,
            num_experts=e,
            num_experts_per_tok=k,
            gate_kernel=gate_k,
            wi=w,
            wo=wo,
            te_gmm_quantization="te_mxfp8",
            quant_before_fsdp_ag=True,
            wi_kernel_axes=("exp", "mlp", "embed") if native else ("exp", "embed", "mlp"),
            native_layout=native,
        )
        _, out, _, grads = jax.jit(self._run_staged_fwd_bwd(m, x))(x, gate_k, w, wo)
        return np.asarray(out, np.float32), [np.asarray(g, np.float32) for g in grads]

    for shard_name, rules in (
        ("embed_on_fsdp", (("exp", "expert"), ("embed", "fsdp"), ("mlp", None))),
        ("mlp_on_fsdp", (("exp", "expert"), ("embed", None), ("mlp", "fsdp"))),
    ):
      with self.subTest(shard=shard_name):
        out, grads = _run(False, rules)
        n_out, n_grads = _run(True, rules)
        self.assertGreater(float(np.abs(grads[2]).max()), 1e-2)
        np.testing.assert_allclose(n_out, out, rtol=1e-2, atol=1e-3)
        np.testing.assert_allclose(
            n_grads[2], np.asarray(_to_native(jnp.asarray(grads[2])), np.float32), rtol=1e-2, atol=1e-3
        )
        for n_g, g in zip((n_grads[0], n_grads[1], n_grads[3]), (grads[0], grads[1], grads[3])):
          np.testing.assert_allclose(n_g, g, rtol=1e-2, atol=1e-3)

  def test_ep1_and_ep4_explicit_sharding_and_auto_axes(self):
    """Tests both ep_size==1 (_EpLocalPermuteHandle) and ep_size>1 under ShardMode.EXPLICIT."""
    e, k, h, n_ffn, recv_cap = 4, 2, 64, 64, 32
    key = jax.random.PRNGKey(1)
    k1, k2, k3, k4 = jax.random.split(key, 4)
    x_raw = jax.random.normal(k1, (4, 2, h), jnp.bfloat16) * 0.2
    gk_raw = jax.random.normal(k2, (h, e), jnp.bfloat16) * 0.1
    wi_raw = jax.random.normal(k3, (e, h, 2 * n_ffn), jnp.bfloat16) * 0.1
    wo_raw = jax.random.normal(k4, (e, n_ffn, h), jnp.bfloat16) * 0.1

    for ep_size, shape_dict in ((1, {"fsdp": 4, "expert": 1}), (2, {"fsdp": 2, "expert": 2})):
      with self.subTest(ep_size=ep_size):
        mesh = _make_mesh(shape_dict, explicit=True)
        mods, _ = _install_fake_te(
            ep_size=ep_size, num_experts=e, num_procs=4, recv_cap=recv_cap, simulate_plain_shaped_array=True
        )
        rules = (("exp", "expert"), ("embed", None), ("mlp", None))
        with (
            mock.patch.dict(sys.modules, mods),
            mock.patch.object(max_utils, "_te_moe_bootstrap_signature", (4, 0, ep_size, e, 2, recv_cap, h, False)),
            nn.logical_axis_rules(rules),
            jax.set_mesh(mesh),
        ):
          sh_x = NamedSharding(mesh, P(("fsdp", "expert"), None, None))
          sh_gk = NamedSharding(mesh, P(None, None))
          sh_w = NamedSharding(mesh, P("expert", None, None))
          x = jax.device_put(x_raw, sh_x)
          gk = jax.device_put(gk_raw, sh_gk)
          wi = jax.device_put(wi_raw, sh_w)
          wo = jax.device_put(wo_raw, sh_w)

          m = _FakeRoutedMoE(
              mesh=mesh,
              shard_mode=ShardMode.EXPLICIT,
              num_experts=e,
              num_experts_per_tok=k,
              gate_kernel=gk,
              wi=wi,
              wo=wo,
              te_gmm_quantization="te_no_quant",
              disable_cudnn=True,
          )
          run_fn = jax.jit(self._run_staged_fwd_bwd(m, x, dispatch_ckpt_mode="device"))
          _, out, _, grads = run_fn(x, gk, wi, wo)
          self.assertEqual(jax.typeof(out).sharding.spec, sh_x.spec)
          self.assertEqual(jax.typeof(grads[0]).sharding.spec, sh_x.spec)
          self.assertEqual(jax.typeof(grads[2]).sharding.spec, sh_w.spec)
          self.assertEqual(jax.typeof(grads[3]).sharding.spec, sh_w.spec)
          self.assertTrue(np.all(np.isfinite(np.asarray(out))))
          # Check return_wgrad_hooks=True returns 4-tuple cleanly.
          mi, r_in, _ = m.batch_split_route(x)
          xv, xs, r_ag = m.batch_split_dispatch(mi, r_in)
          yp, lb, aux, hooks = m.batch_split_experts(mi, xv, xs, r_ag, return_wgrad_hooks=True)
          # Hooks exist exactly when the expert wgrads reduce across ranks (here: psum over FSDP).
          partial_sds = m.batch_split_wgrad_partial_sds()
          if partial_sds is None:
            self.assertEqual(hooks, ())
          else:
            self.assertEqual(len(hooks), 2)
            self.assertIs(hooks[0][0], m.wi[...])
            self.assertIs(hooks[1][0], m.wo[...])
            for (_, carrier), sds in zip(hooks, partial_sds):
              self.assertEqual(carrier.shape, sds.shape)
              self.assertEqual(float(jnp.max(jnp.abs(carrier.astype(jnp.float32)))), 0.0)
          self.assertIsNone(lb)
          self.assertIsNotNone(aux.te_total_recv_tokens)
          self.assertEqual(yp.shape, (4, recv_cap, h))
          # Verify _call_in_auto_axes normalizes list-returning TE FFIs to tuple out_sharding.
          a_out, b_out = batch_split_te_moe._call_in_auto_axes(  # pylint: disable=protected-access
              lambda t: [_drop_explicit_sharding(t), _drop_explicit_sharding(t)],
              (x,),
              mesh=mesh,
              out_sharding=(sh_x, sh_x),
          )
          self.assertEqual(jax.typeof(a_out).sharding.spec, sh_x.spec)
          self.assertEqual(jax.typeof(b_out).sharding.spec, sh_x.spec)

  @pytest.mark.scheduled_only
  def test_fsdp2_quant_before_ag_vs_prefetched_explicit_and_auto(self):
    """Verifies FSDP=2 quant_before_fsdp_ag (axis 0 & 1/2) vs prefetched reduced/unreduced."""
    mesh_auto = _make_mesh({"fsdp": 2, "expert": 2}, explicit=False)
    mesh_exp = _make_mesh({"fsdp": 2, "expert": 2}, explicit=True)
    e, k, h, n_ffn, recv_cap = 4, 2, 128, 64, 32
    key = jax.random.PRNGKey(2)
    k1, k2, k3, k4 = jax.random.split(key, 4)
    x_raw = jax.random.normal(k1, (4, 2, h), jnp.bfloat16) * 0.2
    gk_raw = jax.random.normal(k2, (h, e), jnp.bfloat16) * 0.1
    wi_raw = jax.random.normal(k3, (e, h, 2 * n_ffn), jnp.bfloat16) * 0.1
    wo_raw = jax.random.normal(k4, (e, n_ffn, h), jnp.bfloat16) * 0.1

    # 1. Verify pure-JAX MXFP8 swizzle/unswizzle exact roundtrip (rowwise & colwise).
    for is_colwise, shape in ((False, (128, 4)), (True, (4, 128))):
      plain = jnp.arange(shape[0] * shape[1], dtype=jnp.uint8).reshape(shape)
      swizzled = batch_split_te_moe._swizzle_mxfp8_scale(plain, shape, is_colwise)  # pylint: disable=protected-access
      recovered = batch_split_te_moe._unswizzle_mxfp8_scale(swizzled, shape, is_colwise)  # pylint: disable=protected-access
      np.testing.assert_array_equal(np.asarray(recovered), np.asarray(plain))

    # 2. AUTO + quant_before_fsdp_ag=True (sharded on axis 1/2 AND axis 0) vs prefetched=True.
    for case_name, rules, prefetched, custom_rule in (
        ("auto_qwag_axis12", (("exp", "expert"), ("embed", "fsdp"), ("mlp", None)), False, None),
        (
            "auto_qwag_axis0",
            (("exp", ("expert", "fsdp")), ("embed", None), ("mlp", None)),
            False,
            CustomRule.EXPERT_ON_FSDP_EP,
        ),
        ("auto_prefetched", (("exp", "expert"), ("embed", "fsdp"), ("mlp", None)), True, None),
    ):
      with self.subTest(case=case_name):
        mods, _ = _install_fake_te(ep_size=2, num_experts=e, num_procs=4, recv_cap=recv_cap)
        with (
            mock.patch.dict(sys.modules, mods),
            mock.patch.object(max_utils, "_te_moe_bootstrap_signature", (4, 0, 2, e, 2, recv_cap, h, False)),
            nn.logical_axis_rules(rules),
            jax.set_mesh(mesh_auto),
        ):
          m = _FakeRoutedMoE(
              mesh=mesh_auto,
              shard_mode=ShardMode.AUTO,
              num_experts=e,
              num_experts_per_tok=k,
              gate_kernel=gk_raw,
              wi=wi_raw,
              wo=wo_raw,
              te_gmm_quantization="te_mxfp8",
              disable_cudnn=True,
              quant_before_fsdp_ag=True,
              custom_rule=custom_rule,
          )
          run_fn = jax.jit(self._run_staged_fwd_bwd(m, x_raw, fsdp_weights_prefetched=prefetched))
          _, out, _, grads = run_fn(x_raw, gk_raw, wi_raw, wo_raw)
          self.assertEqual(grads[2].shape, wi_raw.shape)
          self.assertEqual(grads[3].shape, wo_raw.shape)
          self.assertTrue(np.all(np.isfinite(np.asarray(out))))
          (_, ref_out), ref_grads = jax.value_and_grad(
              lambda a, b, c, d: (
                  jnp.sum(_reference_moe(a, b, c, d, k)[0].astype(jnp.float32)),
                  _reference_moe(a, b, c, d, k)[0],
              ),
              argnums=(0, 1, 2, 3),
              has_aux=True,
          )(x_raw, gk_raw, wi_raw, wo_raw)
          np.testing.assert_allclose(np.asarray(out, np.float32), np.asarray(ref_out, np.float32), atol=6e-2, rtol=6e-2)
          for g_s, g_r in zip(grads, ref_grads):
            np.testing.assert_allclose(np.asarray(g_s, np.float32), np.asarray(g_r, np.float32), atol=1e-1, rtol=1e-1)

    # 3. EXPLICIT + prefetched weights carrying reduced={'fsdp'} -> emits unreduced={'fsdp'} grads!
    mods, _ = _install_fake_te(ep_size=2, num_experts=e, num_procs=4, recv_cap=recv_cap)
    rules = (("exp", "expert"), ("embed", "fsdp"), ("mlp", None))
    with (
        mock.patch.dict(sys.modules, mods),
        mock.patch.object(max_utils, "_te_moe_bootstrap_signature", (4, 0, 2, e, 2, recv_cap, h, False)),
        nn.logical_axis_rules(rules),
        jax.set_mesh(mesh_exp),
    ):
      sh_x = NamedSharding(mesh_exp, P(("fsdp", "expert"), None, None))
      sh_w_red = NamedSharding(mesh_exp, P("expert", None, None, reduced={"fsdp"}))
      x = jax.device_put(x_raw, sh_x)
      gk = jax.device_put(gk_raw, NamedSharding(mesh_exp, P(None, None)))
      wi_red = jax.device_put(wi_raw, sh_w_red)
      wo_red = jax.device_put(wo_raw, sh_w_red)
      m = _FakeRoutedMoE(
          mesh=mesh_exp,
          shard_mode=ShardMode.EXPLICIT,
          num_experts=e,
          num_experts_per_tok=k,
          gate_kernel=gk,
          wi=wi_red,
          wo=wo_red,
          te_gmm_quantization="te_mxfp8",
          disable_cudnn=True,
          quant_before_fsdp_ag=True,  # Must NOT double-gather since wi/wo are reduced!
      )
      run_fn = jax.jit(self._run_staged_fwd_bwd(m, x, fsdp_weights_prefetched=True))
      _, out, _, grads = run_fn(x, gk, wi_red, wo_red)
      self.assertEqual(jax.typeof(grads[2]).sharding.spec, P("expert", None, None, unreduced={"fsdp"}))
      self.assertEqual(jax.typeof(grads[3]).sharding.spec, P("expert", None, None, unreduced={"fsdp"}))
      self.assertTrue(np.all(np.isfinite(np.asarray(out))))
      (_, ref_out_e), ref_grads_e = jax.value_and_grad(
          lambda a, b, c, d: (
              jnp.sum(_reference_moe(a, b, c, d, k)[0].astype(jnp.float32)),
              _reference_moe(a, b, c, d, k)[0],
          ),
          argnums=(0, 1, 2, 3),
          has_aux=True,
      )(x_raw, gk_raw, wi_raw, wo_raw)
      g2_full = jax.sharding.reshard(grads[2], NamedSharding(mesh_exp, P("expert", None, None)))
      g3_full = jax.sharding.reshard(grads[3], NamedSharding(mesh_exp, P("expert", None, None)))
      np.testing.assert_allclose(np.asarray(out, np.float32), np.asarray(ref_out_e, np.float32), atol=6e-2, rtol=6e-2)
      np.testing.assert_allclose(
          np.asarray(g2_full, np.float32), np.asarray(ref_grads_e[2], np.float32), atol=1e-1, rtol=1e-1
      )
      np.testing.assert_allclose(
          np.asarray(g3_full, np.float32), np.asarray(ref_grads_e[3], np.float32), atol=1e-1, rtol=1e-1
      )

      # 4. EXPLICIT + unprefetched FSDP-sharded gate_kernel & wi/wo -> clean quant_before_fsdp_ag & gate unsharding!
      gk_fsdp = jax.device_put(gk_raw, NamedSharding(mesh_exp, P("fsdp", None)))
      wi_fsdp = jax.device_put(wi_raw, NamedSharding(mesh_exp, P("expert", "fsdp", None)))
      wo_fsdp = jax.device_put(wo_raw, NamedSharding(mesh_exp, P("expert", None, "fsdp")))
      m_unpf = _FakeRoutedMoE(
          mesh=mesh_exp,
          shard_mode=ShardMode.EXPLICIT,
          num_experts=e,
          num_experts_per_tok=k,
          gate_kernel=gk_fsdp,
          wi=wi_fsdp,
          wo=wo_fsdp,
          te_gmm_quantization="te_mxfp8",
          disable_cudnn=True,
          quant_before_fsdp_ag=True,
      )
      run_unpf = jax.jit(self._run_staged_fwd_bwd(m_unpf, x, fsdp_weights_prefetched=False))
      _, out_u, _, grads_u = run_unpf(x, gk_fsdp, wi_fsdp, wo_fsdp)
      self.assertEqual(jax.typeof(grads_u[1]).sharding.spec, P("fsdp", None))
      self.assertEqual(jax.typeof(grads_u[2]).sharding.spec, P("expert", "fsdp", None))
      self.assertEqual(jax.typeof(grads_u[3]).sharding.spec, P("expert", None, "fsdp"))
      np.testing.assert_allclose(np.asarray(out_u, np.float32), np.asarray(ref_out_e, np.float32), atol=6e-2, rtol=6e-2)
      for g_s, g_r in zip(grads_u, ref_grads_e):
        np.testing.assert_allclose(np.asarray(g_s, np.float32), np.asarray(g_r, np.float32), atol=1e-1, rtol=1e-1)

    # 5. Regression: size-1 "data" axis in EXPLICIT mesh {"data": 1, "fsdp": 2, "expert": 2}
    # must drop size-1 "data" from ep3_spec so both unprefetched moe_in and prefetched
    # gate_kernel (reduced={"fsdp", "expert"}) match MaxText logical_to_mesh_axes!
    mesh_data1 = _make_mesh({"data": 1, "fsdp": 2, "expert": 2}, explicit=True)
    mods_d1, _ = _install_fake_te(ep_size=2, num_experts=e, num_procs=4, recv_cap=recv_cap)
    with (
        mock.patch.dict(sys.modules, mods_d1),
        mock.patch.object(max_utils, "_te_moe_bootstrap_signature", (4, 0, 2, e, 2, recv_cap, h, False)),
        nn.logical_axis_rules(rules),
        jax.set_mesh(mesh_data1),
    ):
      sh_x_d1 = NamedSharding(mesh_data1, P(("fsdp", "expert"), None, None))
      sh_gk_red = NamedSharding(mesh_data1, P(None, None, reduced={"fsdp", "expert"}))
      sh_w_red_d1 = NamedSharding(mesh_data1, P("expert", None, None, reduced={"fsdp"}))
      x_d1 = jax.device_put(x_raw, sh_x_d1)
      gk_d1 = jax.device_put(gk_raw, sh_gk_red)
      wi_d1 = jax.device_put(wi_raw, sh_w_red_d1)
      wo_d1 = jax.device_put(wo_raw, sh_w_red_d1)
      m_d1 = _FakeRoutedMoE(
          mesh=mesh_data1,
          shard_mode=ShardMode.EXPLICIT,
          num_experts=e,
          num_experts_per_tok=k,
          gate_kernel=gk_d1,
          wi=wi_d1,
          wo=wo_d1,
          te_gmm_quantization="te_mxfp8",
          disable_cudnn=True,
          quant_before_fsdp_ag=True,
      )
      mi_d1, _, _ = m_d1.batch_split_route(x_d1)
      self.assertEqual(jax.typeof(mi_d1).sharding.spec, P(("fsdp", "expert"), None, None))
      run_d1 = jax.jit(self._run_staged_fwd_bwd(m_d1, x_d1, fsdp_weights_prefetched=True))
      _, out_d1, _, grads_d1 = run_d1(x_d1, gk_d1, wi_d1, wo_d1)
      self.assertEqual(jax.typeof(out_d1).sharding.spec, P(("fsdp", "expert"), None, None))
      self.assertEqual(jax.typeof(grads_d1[0]).sharding.spec, P(("fsdp", "expert"), None, None))
      self.assertEqual(jax.typeof(grads_d1[1]).sharding.spec, P(None, None, unreduced={"fsdp", "expert"}))
      self.assertEqual(jax.typeof(grads_d1[2]).sharding.spec, P("expert", None, None, unreduced={"fsdp"}))
      self.assertEqual(jax.typeof(grads_d1[3]).sharding.spec, P("expert", None, None, unreduced={"fsdp"}))
      self.assertTrue(np.all(np.isfinite(np.asarray(out_d1))))

  @pytest.mark.scheduled_only
  def test_nondeterministic_remat_warns(self):
    mesh = _make_mesh({"expert": 4}, explicit=False)
    e, k, h, n_ffn, recv_cap = 4, 2, 64, 64, 32
    mods, _ = _install_fake_te(ep_size=4, num_experts=e, num_procs=4, recv_cap=recv_cap)
    with (
        mock.patch.dict(sys.modules, mods),
        mock.patch.dict(os.environ, {"NCCL_EP_DETERMINISTIC": "0"}),
        mock.patch.object(batch_split_te_moe, "_NONDETERMINISTIC_REMAT_WARNED", False),
        mock.patch.object(max_utils, "_te_moe_bootstrap_signature", (4, 0, 4, e, 2, recv_cap, h, False)),
        jax.set_mesh(mesh),
    ):
      x = jnp.ones((4, 2, h), jnp.bfloat16)
      m = _FakeRoutedMoE(
          mesh=mesh,
          shard_mode=ShardMode.AUTO,
          num_experts=e,
          num_experts_per_tok=k,
          gate_kernel=jnp.ones((h, e), jnp.bfloat16),
          wi=jnp.ones((e, h, 2 * n_ffn), jnp.bfloat16),
          wo=jnp.ones((e, n_ffn, h), jnp.bfloat16),
          te_gmm_quantization="te_no_quant",
          disable_cudnn=True,
      )
      mi, r_in, _ = m.batch_split_route(x)
      _, _, r_ag = m.batch_split_dispatch(mi, r_in)
      r_res = batch_split_te_moe.extract_route_residual(r_ag)
      with self.assertWarnsRegex(UserWarning, "NCCL_EP_DETERMINISTIC=0"):
        m.batch_split_dispatch(mi, r_in, precomputed_meta=r_res)

  def test_max_utils_bootstrap_enhancements(self):
    """Tests B//2 halving, eval clamp, data axis, num_topk, use_cudnn_fusion, Explicit mirror, borrowed comm."""
    mods, _ = _install_fake_te(ep_size=2, num_experts=16, num_procs=4, recv_cap=128)
    ep_mod = types.ModuleType("transformer_engine.jax.ep")
    mods["transformer_engine.jax.ep"] = ep_mod
    mods["transformer_engine.jax"].ep = ep_mod
    moe_mod = mods["transformer_engine.jax.moe"]
    tex_ep_mod = mods["transformer_engine.jax.cpp_extensions.ep"]

    recorded = {}

    def fake_ep_bootstrap(
        world_size,
        rank,
        num_experts,
        max_tokens_per_rank,
        recv_capacity_per_rank,
        hidden_dim,
        max_token_dtype=jnp.bfloat16,
        drop_on_overflow=False,
        num_topk=0,
    ):
      # Verify mesh entered during ep_bootstrap has NO Explicit axes!
      cur_mesh = jax.sharding.get_abstract_mesh()
      recorded["axis_types"] = getattr(cur_mesh, "axis_types", ())
      recorded["physical_mesh_empty"] = jax.interpreters.pxla.thread_resources.env.physical_mesh.empty
      recorded["ep_bootstrap"] = {
          "world_size": world_size,
          "rank": rank,
          "max_tokens_per_rank": max_tokens_per_rank,
          "recv_capacity_per_rank": recv_capacity_per_rank,
          "num_topk": num_topk,
          "drop_on_overflow": drop_on_overflow,
      }

    def fake_recv_cap(
        *,
        num_experts,
        num_experts_per_tok,
        max_tokens_per_rank,
        ep_size,
        recv_capacity_factor=None,
        use_cudnn_fusion=True,
    ):
      del num_experts, num_experts_per_tok, ep_size, recv_capacity_factor
      recorded["use_cudnn_fusion"] = use_cudnn_fusion
      return max_tokens_per_rank * 4

    ep_mod.ep_bootstrap = fake_ep_bootstrap
    moe_mod.get_moe_recv_capacity_per_rank = fake_recv_cap
    moe_mod.record_ep_bootstrap_signature_for_moe = mock.Mock()
    tex_ep_mod.use_nccl_comm_from_xla = lambda: True

    mesh_exp = _make_mesh({"data": 1, "fsdp": 2, "expert": 2}, explicit=True)

    def base_cfg(**kw):
      defaults = {
          "te_moe_block": True,
          "enable_batch_split": True,
          "sparse_matmul": True,
          "te_moe_disable_cudnn_gmm_fusion": False,
          "gradient_accumulation_steps": 1,
          "micro_batch_size_to_train_on": 16,
          "micro_batch_size_to_eval_on": 16,
          "eval_interval": -1,
          "num_experts": 16,
          "num_experts_per_tok": 4,
          "ragged_buffer_factor": 1.5,
          "moe_expert_input_dim": 0,
          "emb_dim": 512,
          "dtype": jnp.bfloat16,
      }
      defaults.update(kw)
      return types.SimpleNamespace(**defaults)

    # 1. Batch-split halves 16 -> 8 (max_tokens_per_rank = (8 // 4) * 16 = 32), Explicit mirrored to Auto, num_topk=4!
    with (
        mock.patch.dict(sys.modules, mods),
        mock.patch.object(max_utils, "_te_moe_bootstrap_signature", None),
        mock.patch.object(jax, "local_device_count", return_value=1),
        mock.patch.object(jax, "process_count", return_value=4),
        mock.patch.object(jax, "process_index", return_value=0),
    ):
      max_utils.maybe_bootstrap_te_moe(base_cfg(), mesh_exp, {"inputs": jax.ShapeDtypeStruct((16, 16), jnp.int32)})
      self.assertEqual(recorded["ep_bootstrap"]["max_tokens_per_rank"], 32)
      self.assertEqual(recorded["ep_bootstrap"]["num_topk"], 4)
      self.assertTrue(recorded["use_cudnn_fusion"])
      self.assertTrue(all(t != AxisType.Explicit for t in recorded["axis_types"]))
      self.assertFalse(recorded["physical_mesh_empty"])
      # Verify "data" > 1 is also counted in dp_ep_size: mesh (data=2, fsdp=1, expert=2) -> dp_ep_size=4.
    mesh_data2 = _make_mesh({"data": 2, "fsdp": 1, "expert": 2}, explicit=False)
    with (
        mock.patch.dict(sys.modules, mods),
        mock.patch.object(max_utils, "_te_moe_bootstrap_signature", None),
        mock.patch.object(jax, "local_device_count", return_value=1),
        mock.patch.object(jax, "process_count", return_value=4),
        mock.patch.object(jax, "process_index", return_value=0),
    ):
      max_utils.maybe_bootstrap_te_moe(base_cfg(), mesh_data2, {"inputs": jax.ShapeDtypeStruct((16, 16), jnp.int32)})
      self.assertEqual(recorded["ep_bootstrap"]["max_tokens_per_rank"], 32)

    # 2. eval_interval > 0 clamps back up to eval_B = 16 -> max_tokens_per_rank = 64, disable_cudnn -> False.
    with (
        mock.patch.dict(sys.modules, mods),
        mock.patch.object(max_utils, "_te_moe_bootstrap_signature", None),
        mock.patch.object(jax, "local_device_count", return_value=1),
        mock.patch.object(jax, "process_count", return_value=4),
        mock.patch.object(jax, "process_index", return_value=0),
    ):
      cfg_eval = base_cfg(eval_interval=10, te_moe_disable_cudnn_gmm_fusion=True)
      max_utils.maybe_bootstrap_te_moe(cfg_eval, mesh_exp, {"inputs": jax.ShapeDtypeStruct((16, 16), jnp.int32)})
      self.assertEqual(recorded["ep_bootstrap"]["max_tokens_per_rank"], 64)
      self.assertFalse(recorded["use_cudnn_fusion"])

    # 3. Multi-GPU/proc allowed when use_nccl_comm_from_xla() is True, uses jax.device_count().
    with (
        mock.patch.dict(sys.modules, mods),
        mock.patch.object(max_utils, "_te_moe_bootstrap_signature", None),
        mock.patch.object(jax, "local_device_count", return_value=4),
        mock.patch.object(jax, "device_count", return_value=4),
        mock.patch.object(jax, "process_index", return_value=0),
    ):
      max_utils.maybe_bootstrap_te_moe(base_cfg(), mesh_exp, {"inputs": jax.ShapeDtypeStruct((16, 16), jnp.int32)})
      self.assertEqual(recorded["ep_bootstrap"]["world_size"], 4)

    # 4. Multi-GPU/proc rejected when use_nccl_comm_from_xla() is False.
    tex_ep_mod.use_nccl_comm_from_xla = lambda: False
    with (
        mock.patch.dict(sys.modules, mods),
        mock.patch.object(max_utils, "_te_moe_bootstrap_signature", None),
        mock.patch.object(jax, "local_device_count", return_value=4),
    ):
      with self.assertRaisesRegex(ValueError, "one local device per process"):
        max_utils.maybe_bootstrap_te_moe(base_cfg(), mesh_exp, {"inputs": jax.ShapeDtypeStruct((16, 16), jnp.int32)})

    # 5. Odd local batch (batch_size=4 on 4 devices -> pdbs=1) does NOT halve; delayed scaling does NOT halve.
    with (
        mock.patch.dict(sys.modules, mods),
        mock.patch.object(max_utils, "_te_moe_bootstrap_signature", None),
        mock.patch.object(jax, "local_device_count", return_value=1),
        mock.patch.object(jax, "process_count", return_value=4),
        mock.patch.object(jax, "process_index", return_value=0),
    ):
      max_utils.maybe_bootstrap_te_moe(
          base_cfg(micro_batch_size_to_train_on=4), mesh_exp, {"inputs": jax.ShapeDtypeStruct((4, 16), jnp.int32)}
      )
      self.assertEqual(recorded["ep_bootstrap"]["max_tokens_per_rank"], 16)

    with (
        mock.patch.dict(sys.modules, mods),
        mock.patch.object(max_utils, "_te_moe_bootstrap_signature", None),
        mock.patch.object(jax, "local_device_count", return_value=1),
        mock.patch.object(jax, "process_count", return_value=4),
        mock.patch.object(jax, "process_index", return_value=0),
    ):
      max_utils.maybe_bootstrap_te_moe(
          base_cfg(quantization="te_fp8_delayedscaling"), mesh_exp, {"inputs": jax.ShapeDtypeStruct((16, 16), jnp.int32)}
      )
      self.assertEqual(recorded["ep_bootstrap"]["max_tokens_per_rank"], 64)

    # 6. P1 #6: unsupported batch-split configs & missing TE 3.1 symbols must NOT halve!
    for label, override in (
        ("moe_routed_output_device", {"moe_routed_output": "device"}),
        ("moe_use_fused_gmm3d", {"moe_use_fused_gmm3d": True}),
        ("log_moe_dropped_frac", {"log_moe_dropped_frac": True}),
    ):
      with self.subTest(no_halve=label):
        with (
            mock.patch.dict(sys.modules, mods),
            mock.patch.object(max_utils, "_te_moe_bootstrap_signature", None),
            mock.patch.object(jax, "local_device_count", return_value=1),
            mock.patch.object(jax, "process_count", return_value=4),
            mock.patch.object(jax, "process_index", return_value=0),
        ):
          max_utils.maybe_bootstrap_te_moe(
              base_cfg(**override), mesh_exp, {"inputs": jax.ShapeDtypeStruct((16, 16), jnp.int32)}
          )
          self.assertEqual(recorded["ep_bootstrap"]["max_tokens_per_rank"], 64)

    with (
        mock.patch.dict(sys.modules, mods),
        mock.patch.object(max_utils, "_te_moe_bootstrap_signature", None),
        mock.patch.object(jax, "local_device_count", return_value=1),
        mock.patch.object(jax, "process_count", return_value=4),
        mock.patch.object(jax, "process_index", return_value=0),
        mock.patch.object(batch_split_te_moe, "check_te_moe_batch_split_supported", return_value="missing"),
    ):
      max_utils.maybe_bootstrap_te_moe(base_cfg(), mesh_exp, {"inputs": jax.ShapeDtypeStruct((16, 16), jnp.int32)})
      self.assertEqual(recorded["ep_bootstrap"]["max_tokens_per_rank"], 64)

  def test_quantizations_dense_mesh_resource_override(self):
    """Tests #6521 mesh_resource override in TransformerEngineQuantization.dot_general_cls."""
    mods, _ = _install_fake_te(ep_size=2, num_experts=4, num_procs=4, recv_cap=16)
    captured = {}

    def fake_dense(
        x, kernel, contracting_dims=((1,), (0,)), quantizer_set=None, collective_op_set=None, mesh_resource=None
    ):
      del quantizer_set, collective_op_set
      captured["mesh_resource"] = mesh_resource
      return jax.lax.dot_general(x, kernel, (contracting_dims, ((), ())))

    mods["transformer_engine.jax.dense"].dense = fake_dense
    with mock.patch.dict(sys.modules, mods):
      te_sh = mods["transformer_engine.jax.sharding"]
      q = object.__new__(quantizations.TransformerEngineQuantization)
      q._te_comm_gemm_overlap_policy = quantizations.TeCommGemmOverlapPolicy.DISABLED  # pylint: disable=protected-access
      q._wrap = lambda fn, name="": fn  # pylint: disable=protected-access
      dot_fn = q.dot_general_cls()
      x = jnp.ones((4, 8), jnp.bfloat16)
      k = jnp.ones((8, 6), jnp.bfloat16)
      with te_sh.global_shard_guard(_FakeMeshResource(dp_resource="data", fsdp_resource="fsdp", ep_resource="expert")):
        y = dot_fn(lambda: None, lambda _ax: None, x, k, (((1,), (0,)), ((), ())))
      self.assertEqual(y.shape, (4, 6))
      self.assertIsNone(captured["mesh_resource"].ep_resource)
      self.assertEqual(captured["mesh_resource"].fsdp_resource, ("expert", "fsdp"))
      self.assertTrue(getattr(dot_fn, "_requires_explicit_auto_axes", False))

  def test_linears_explicit_auto_axes_for_quant_dot_general(self):
    """Verifies linears._compute_dot_general_nnx wraps TE quant_dot_general (incl. reduced kernels) and skips non-TE."""
    mesh = _make_mesh({"fsdp": 2, "expert": 2}, explicit=True)

    class _FakeTeDotModule(nn.Module):

      @nn.compact
      def __call__(self, x, k, dims, precision=None):  # pylint: disable=arguments-differ
        del precision
        return _drop_explicit_sharding(jax.lax.dot_general(x, k, dims))

    _FakeTeDotModule._requires_explicit_auto_axes = True  # pylint: disable=protected-access
    te_to_nnx = nnx_wrappers.ToNNX(_FakeTeDotModule(), rngs=None)

    def non_te_dot(x, k, dims, precision=None):
      del precision
      return _drop_explicit_sharding(jax.lax.dot_general(x, k, dims))

    key = jax.random.PRNGKey(9)
    k1, k2 = jax.random.split(key)
    x_raw = jax.random.normal(k1, (4, 2, 8), jnp.float32) * 0.5
    k_raw = jax.random.normal(k2, (8, 6), jnp.float32) * 0.5

    with jax.set_mesh(mesh):
      sh_in = NamedSharding(mesh, P(("fsdp", "expert"), None, None))
      sh_k = NamedSharding(mesh, P(None, None))
      sh_k_red = NamedSharding(mesh, P(None, None, reduced={"fsdp", "expert"}))
      x = jax.device_put(x_raw, sh_in)
      k = jax.device_put(k_raw, sh_k)
      k_red = jax.device_put(k_raw, sh_k_red)

      # 1. Stateless TE ToNNX wrapper preserves EXPLICIT sharding on regular & reduced kernels!
      y = jax.jit(
          lambda a, b: linears._compute_dot_general_nnx(  # pylint: disable=protected-access
              a, b, (2,), (0,), "default", te_to_nnx, False, sh_in
          )
      )(x, k)
      self.assertEqual(jax.typeof(y).sharding.spec, sh_in.spec)
      self.assertEqual(y.shape, (4, 2, 6))

      def _te_red_loss(a, b):
        out = linears._compute_dot_general_nnx(  # pylint: disable=protected-access
            a, b, (2,), (0,), "default", te_to_nnx, False, sh_in
        )
        return jnp.sum(out), out

      (_, y_red), (dx_red, dk_red) = jax.jit(jax.value_and_grad(_te_red_loss, argnums=(0, 1), has_aux=True))(x, k_red)
      self.assertEqual(jax.typeof(y_red).sharding.spec, sh_in.spec)
      self.assertEqual(jax.typeof(dk_red).sharding.spec, P(None, None, unreduced={"fsdp", "expert"}))
      (_, ref_y), (ref_dx, ref_dk) = jax.value_and_grad(
          lambda a, b: (jnp.sum(jnp.einsum("bsh,hd->bsd", a, b)), jnp.einsum("bsh,hd->bsd", a, b)),
          argnums=(0, 1),
          has_aux=True,
      )(x_raw, k_raw)
      dk_full = jax.sharding.reshard(dk_red, sh_k)
      np.testing.assert_allclose(np.asarray(y_red), np.asarray(ref_y), atol=1e-5, rtol=1e-5)
      np.testing.assert_allclose(np.asarray(dx_red), np.asarray(ref_dx), atol=1e-5, rtol=1e-5)
      np.testing.assert_allclose(np.asarray(dk_full), np.asarray(ref_dk), atol=1e-5, rtol=1e-5)

      # 2. Non-TE quant_dot_general (no _requires_explicit_auto_axes) is NOT wrapped in auto_axes.
      y_non_te = jax.eval_shape(
          lambda a, b: linears._compute_dot_general_nnx(  # pylint: disable=protected-access
              a, b, (2,), (0,), "default", non_te_dot, False, sh_in
          ),
          x,
          k,
      )
      self.assertTrue(y_non_te.sharding is None or y_non_te.sharding.spec == P(None, None, None))

  def test_te_moe_block_wires_dispatch_quantizer_when_supported(self):
    """Verifies RoutedMoE._te_moe_block wires dispatch_quantizer for te_mxfp8 + H%512==0."""
    mesh = _make_mesh({"expert": 4}, explicit=False)
    mods, _ = _install_fake_te(ep_size=4, num_experts=8, num_procs=4, recv_cap=32)
    seen_kwargs = {}

    def fake_te_moe_fn(x, *, dispatch_quantizer=None, **kwargs):
      seen_kwargs["dispatch_quantizer"] = dispatch_quantizer
      seen_kwargs["kwargs"] = kwargs
      return jnp.zeros_like(x), jnp.zeros((), dtype=x.dtype), jnp.zeros((4, 1), dtype=jnp.int32), None

    class _FakeRouterComputationInfo:

      def __init__(self, **kw):
        self.kw = kw

    mods["transformer_engine.jax.moe"].moe = fake_te_moe_fn
    mods["transformer_engine.jax.moe"].RouterComputationInfo = _FakeRouterComputationInfo
    mods["transformer_engine.jax.moe"].RoutingMapInfo = _FakeRouterComputationInfo

    with (
        mock.patch.dict(sys.modules, mods),
        mock.patch.object(max_utils, "_te_moe_bootstrap_signature", (4, 0, 4, 8, 2, 32, 512, False)),
        jax.set_mesh(mesh),
    ):
      x = jnp.ones((4, 2, 512), jnp.bfloat16)
      m = _FakeRoutedMoE(
          mesh=mesh,
          shard_mode=ShardMode.AUTO,
          num_experts=8,
          num_experts_per_tok=2,
          gate_kernel=jnp.ones((512, 8), jnp.bfloat16),
          wi=jnp.ones((8, 512, 128), jnp.bfloat16),
          wo=jnp.ones((8, 64, 512), jnp.bfloat16),
          te_gmm_quantization="te_mxfp8",
      )
      m.is_hash_routing = False
      m.kernel_axes = ("embed", "exp")
      moe.RoutedMoE._te_moe_block(  # pylint: disable=protected-access
          m, x, m.gate.kernel[...], m.wi[...], m.wo[...], None, None, None
      )
      self.assertIsNotNone(seen_kwargs["dispatch_quantizer"])
      self.assertEqual(seen_kwargs["dispatch_quantizer"].q_dtype, jnp.float8_e4m3fn)

      # Non-512 hidden dim skips dispatch_quantizer cleanly.
      seen_kwargs.clear()
      x_small = jnp.ones((4, 2, 64), jnp.bfloat16)
      moe.RoutedMoE._te_moe_block(  # pylint: disable=protected-access
          m,
          x_small,
          jnp.ones((64, 8), jnp.bfloat16),
          jnp.ones((8, 64, 128), jnp.bfloat16),
          jnp.ones((8, 64, 64), jnp.bfloat16),
          None,
          None,
          None,
      )
      self.assertIsNone(seen_kwargs["dispatch_quantizer"])

      # te_no_quant skips dispatch_quantizer cleanly.
      seen_kwargs.clear()
      m.config.te_gmm_quantization = "te_no_quant"
      moe.RoutedMoE._te_moe_block(  # pylint: disable=protected-access
          m, x, m.gate.kernel[...], m.wi[...], m.wo[...], None, None, None
      )
      self.assertIsNone(seen_kwargs["dispatch_quantizer"])

  @pytest.mark.scheduled_only
  def test_data2_explicit_reduced_no_double_reduction(self):
    """P0 #1 regression: data>1 with reduced={fsdp,data} and reduced={data} emits exact 1x grads."""
    e, k, h, n_ffn, recv_cap = 4, 2, 64, 64, 32
    key = jax.random.PRNGKey(21)
    k1, k2, k3, k4 = jax.random.split(key, 4)
    x_raw = jax.random.normal(k1, (4, 2, h), jnp.bfloat16) * 0.2
    gk_raw = jax.random.normal(k2, (h, e), jnp.bfloat16) * 0.1
    wi_raw = jax.random.normal(k3, (e, h, 2 * n_ffn), jnp.bfloat16) * 0.1
    wo_raw = jax.random.normal(k4, (e, n_ffn, h), jnp.bfloat16) * 0.1
    (_, ref_out), ref_grads = jax.value_and_grad(
        lambda a, b, c, d: (
            jnp.sum(_reference_moe(a, b, c, d, k)[0].astype(jnp.float32)),
            _reference_moe(a, b, c, d, k)[0],
        ),
        argnums=(0, 1, 2, 3),
        has_aux=True,
    )(x_raw, gk_raw, wi_raw, wo_raw)

    cases = (
        (
            "data2_fsdp2_ep1",
            {"data": 2, "fsdp": 2, "expert": 1},
            1,
            P(("data", "fsdp"), None, None),
            P(None, None, None, reduced={"fsdp", "data"}),
            P(None, None, None, unreduced={"fsdp", "data"}),
            P(None, None, None),
        ),
        (
            "data2_fsdp1_ep2",
            {"data": 2, "fsdp": 1, "expert": 2},
            2,
            P(("data", "expert"), None, None),
            P("expert", None, None, reduced={"data"}),
            P("expert", None, None, unreduced={"data"}),
            P("expert", None, None),
        ),
    )
    for name, mshape, ep_size, x_spec, w_spec, w_unred_spec, w_full_spec in cases:
      with self.subTest(case=name):
        mesh = _make_mesh(mshape, explicit=True)
        mods, _ = _install_fake_te(ep_size=ep_size, num_experts=e, num_procs=4, recv_cap=recv_cap)
        rules = (("exp", "expert"), ("embed", "fsdp"), ("mlp", None))
        with (
            mock.patch.dict(sys.modules, mods),
            mock.patch.object(max_utils, "_te_moe_bootstrap_signature", (4, 0, ep_size, e, 2, recv_cap, h, False)),
            nn.logical_axis_rules(rules),
            jax.set_mesh(mesh),
        ):
          x = jax.device_put(x_raw, NamedSharding(mesh, x_spec))
          gk = jax.device_put(gk_raw, NamedSharding(mesh, P(None, None)))
          wi = jax.device_put(wi_raw, NamedSharding(mesh, w_spec))
          wo = jax.device_put(wo_raw, NamedSharding(mesh, w_spec))
          m = _FakeRoutedMoE(
              mesh=mesh,
              shard_mode=ShardMode.EXPLICIT,
              num_experts=e,
              num_experts_per_tok=k,
              gate_kernel=gk,
              wi=wi,
              wo=wo,
              te_gmm_quantization="te_no_quant",
              disable_cudnn=True,
          )
          run_fn = jax.jit(self._run_staged_fwd_bwd(m, x, fsdp_weights_prefetched=True))
          _, out, _, grads = run_fn(x, gk, wi, wo)
          self.assertEqual(jax.typeof(grads[2]).sharding.spec, w_unred_spec)
          self.assertEqual(jax.typeof(grads[3]).sharding.spec, w_unred_spec)
          d_wi_full = jax.sharding.reshard(grads[2], NamedSharding(mesh, w_full_spec))
          d_wo_full = jax.sharding.reshard(grads[3], NamedSharding(mesh, w_full_spec))
          np.testing.assert_allclose(np.asarray(out, np.float32), np.asarray(ref_out, np.float32), atol=6e-2, rtol=6e-2)
          np.testing.assert_allclose(
              np.asarray(d_wi_full, np.float32), np.asarray(ref_grads[2], np.float32), atol=1e-1, rtol=1e-1
          )
          np.testing.assert_allclose(
              np.asarray(d_wo_full, np.float32), np.asarray(ref_grads[3], np.float32), atol=1e-1, rtol=1e-1
          )

  @pytest.mark.scheduled_only
  def test_ep1_12axis_style_explicit_no_expert_on_weights(self):
    """P0 #2 regression: size-1 data & expert dropped on EXPLICIT mesh (P(None,None,None) weights)."""
    e, k, h, n_ffn, recv_cap = 4, 2, 64, 64, 32
    key = jax.random.PRNGKey(22)
    k1, k2, k3, k4 = jax.random.split(key, 4)
    x_raw = jax.random.normal(k1, (4, 2, h), jnp.bfloat16) * 0.2
    gk_raw = jax.random.normal(k2, (h, e), jnp.bfloat16) * 0.1
    wi_raw = jax.random.normal(k3, (e, h, 2 * n_ffn), jnp.bfloat16) * 0.1
    wo_raw = jax.random.normal(k4, (e, n_ffn, h), jnp.bfloat16) * 0.1
    mesh = _make_mesh({"data": 1, "fsdp": 4, "expert": 1}, explicit=True)
    mods, _ = _install_fake_te(ep_size=1, num_experts=e, num_procs=4, recv_cap=recv_cap, simulate_plain_shaped_array=True)
    rules = (("exp", "expert"), ("embed", None), ("mlp", None))
    with (
        mock.patch.dict(sys.modules, mods),
        mock.patch.object(max_utils, "_te_moe_bootstrap_signature", (4, 0, 1, e, 2, recv_cap, h, False)),
        nn.logical_axis_rules(rules),
        jax.set_mesh(mesh),
    ):
      sh_x = NamedSharding(mesh, P("fsdp", None, None))
      sh_w = NamedSharding(mesh, P(None, None, None))
      x = jax.device_put(x_raw, sh_x)
      gk = jax.device_put(gk_raw, NamedSharding(mesh, P(None, None)))
      wi = jax.device_put(wi_raw, sh_w)
      wo = jax.device_put(wo_raw, sh_w)
      m = _FakeRoutedMoE(
          mesh=mesh,
          shard_mode=ShardMode.EXPLICIT,
          num_experts=e,
          num_experts_per_tok=k,
          gate_kernel=gk,
          wi=wi,
          wo=wo,
          te_gmm_quantization="te_no_quant",
          disable_cudnn=True,
      )
      run_fn = jax.jit(self._run_staged_fwd_bwd(m, x, dispatch_ckpt_mode="device"))
      _, out, _, grads = run_fn(x, gk, wi, wo)
      self.assertEqual(jax.typeof(out).sharding.spec, P("fsdp", None, None))
      self.assertEqual(jax.typeof(grads[2]).sharding.spec, P(None, None, None))
      self.assertEqual(jax.typeof(grads[3]).sharding.spec, P(None, None, None))
      (_, ref_out), ref_grads = jax.value_and_grad(
          lambda a, b, c, d: (
              jnp.sum(_reference_moe(a, b, c, d, k)[0].astype(jnp.float32)),
              _reference_moe(a, b, c, d, k)[0],
          ),
          argnums=(0, 1, 2, 3),
          has_aux=True,
      )(x_raw, gk_raw, wi_raw, wo_raw)
      np.testing.assert_allclose(np.asarray(out, np.float32), np.asarray(ref_out, np.float32), atol=6e-2, rtol=6e-2)
      np.testing.assert_allclose(
          np.asarray(grads[2], np.float32), np.asarray(ref_grads[2], np.float32), atol=1e-1, rtol=1e-1
      )
      np.testing.assert_allclose(
          np.asarray(grads[3], np.float32), np.asarray(ref_grads[3], np.float32), atol=1e-1, rtol=1e-1
      )

  @pytest.mark.scheduled_only
  def test_explicit_fsdp2_mlp_bias_mixed_reduced_and_sharded(self):
    """P1 #4 regression: mlp_bias=True under EXPLICIT+FSDP=2 with mixed reduced and sharded biases."""
    e, k, h, n_ffn, recv_cap = 4, 2, 64, 64, 32
    key = jax.random.PRNGKey(23)
    k1, k2, k3, k4, k5, k6, k7 = jax.random.split(key, 7)
    x_raw = jax.random.normal(k1, (4, 2, h), jnp.bfloat16) * 0.2
    gk_raw = jax.random.normal(k2, (h, e), jnp.bfloat16) * 0.1
    wi_raw = jax.random.normal(k3, (e, h, 2 * n_ffn), jnp.bfloat16) * 0.1
    wo_raw = jax.random.normal(k4, (e, n_ffn, h), jnp.bfloat16) * 0.1
    w0b_raw = jax.random.normal(k5, (e, n_ffn), jnp.bfloat16) * 0.1
    w1b_raw = jax.random.normal(k6, (e, n_ffn), jnp.bfloat16) * 0.1
    wob_raw = jax.random.normal(k7, (e, h), jnp.bfloat16) * 0.1
    (_, ref_out), ref_grads = jax.value_and_grad(
        lambda a, b, c, d, b0, b1, bo: (
            jnp.sum(_reference_moe(a, b, c, d, k, wi_0_bias=b0, wi_1_bias=b1, wo_bias=bo)[0].astype(jnp.float32)),
            _reference_moe(a, b, c, d, k, wi_0_bias=b0, wi_1_bias=b1, wo_bias=bo)[0],
        ),
        argnums=(0, 1, 2, 3, 4, 5, 6),
        has_aux=True,
    )(x_raw, gk_raw, wi_raw, wo_raw, w0b_raw, w1b_raw, wob_raw)

    mesh = _make_mesh({"fsdp": 2, "expert": 2}, explicit=True)
    mods, _ = _install_fake_te(ep_size=2, num_experts=e, num_procs=4, recv_cap=recv_cap)
    rules = (("exp", "expert"), ("embed", "fsdp"), ("mlp", None))
    for case_name, wob_spec, expected_wob_grad_spec in (
        ("mixed_reduced", P("expert", None, reduced={"fsdp"}), P("expert", None, unreduced={"fsdp"})),
        ("sharded_wo_bias", P("expert", "fsdp"), P("expert", "fsdp")),
    ):
      with self.subTest(case=case_name):
        with (
            mock.patch.dict(sys.modules, mods),
            mock.patch.object(max_utils, "_te_moe_bootstrap_signature", (4, 0, 2, e, 2, recv_cap, h, False)),
            nn.logical_axis_rules(rules),
            jax.set_mesh(mesh),
        ):
          x = jax.device_put(x_raw, NamedSharding(mesh, P(("fsdp", "expert"), None, None)))
          gk = jax.device_put(gk_raw, NamedSharding(mesh, P(None, None)))
          wi = jax.device_put(wi_raw, NamedSharding(mesh, P("expert", None, None, reduced={"fsdp"})))
          wo = jax.device_put(wo_raw, NamedSharding(mesh, P("expert", None, None, reduced={"fsdp"})))
          w0b = jax.device_put(w0b_raw, NamedSharding(mesh, P("expert", None)))
          w1b = jax.device_put(w1b_raw, NamedSharding(mesh, P("expert", None)))
          wob = jax.device_put(wob_raw, NamedSharding(mesh, wob_spec))
          m = _FakeRoutedMoE(
              mesh=mesh,
              shard_mode=ShardMode.EXPLICIT,
              num_experts=e,
              num_experts_per_tok=k,
              gate_kernel=gk,
              wi=wi,
              wo=wo,
              wi_0_bias=w0b,
              wi_1_bias=w1b,
              wo_bias=wob,
              te_gmm_quantization="te_no_quant",
              disable_cudnn=True,
          )

          def _run_bias(xi, gki, wii, woi, b0i, b1i, boi, mod=m):
            orig = (mod.gate.kernel, mod.wi, mod.wo, mod.wi_0_bias, mod.wi_1_bias, mod.wo_bias)
            try:
              mod.gate.kernel, mod.wi, mod.wo = _FakeParam(gki), _FakeParam(wii), _FakeParam(woi)
              mod.wi_0_bias, mod.wi_1_bias, mod.wo_bias = _FakeParam(b0i), _FakeParam(b1i), _FakeParam(boi)
              mi, ri, _ = mod.batch_split_route(xi)
              xv, xs, rag = mod.batch_split_dispatch(mi, ri)

              def _exp(xv_in, rw_in, wi_in, wo_in, b0_in, b1_in, bo_in):
                mod.wi, mod.wo = _FakeParam(wi_in), _FakeParam(wo_in)
                mod.wi_0_bias, mod.wi_1_bias, mod.wo_bias = _FakeParam(b0_in), _FakeParam(b1_in), _FakeParam(bo_in)
                yp, _, _ = mod.batch_split_experts(
                    mi, xv_in, xs, dataclasses.replace(rag, recv_topk_weights=rw_in), fsdp_weights_prefetched=True
                )
                return yp

              yp, evjp = jax.vjp(_exp, xv, rag.recv_topk_weights, wii, woi, b0i, b1i, boi)
              out = mod.batch_split_combine(yp, mi, route_ag=rag)
              gyp = mod.batch_split_combine_bwd(jnp.ones_like(out), mi, route_ag=rag)
              _, _, d_wi, d_wo, d_b0, d_b1, d_bo = evjp(gyp)
              return out, (d_wi, d_wo, d_b0, d_b1, d_bo)
            finally:
              mod.gate.kernel, mod.wi, mod.wo, mod.wi_0_bias, mod.wi_1_bias, mod.wo_bias = orig

          out, (d_wi, d_wo, d_b0, d_b1, d_bo) = jax.jit(_run_bias)(x, gk, wi, wo, w0b, w1b, wob)
          del d_wi, d_wo
          self.assertEqual(jax.typeof(d_b0).sharding.spec, P("expert", None))
          self.assertEqual(jax.typeof(d_b1).sharding.spec, P("expert", None))
          self.assertEqual(jax.typeof(d_bo).sharding.spec, expected_wob_grad_spec)
          d_bo_full = (
              jax.sharding.reshard(d_bo, NamedSharding(mesh, P("expert", None))) if case_name == "mixed_reduced" else d_bo
          )
          np.testing.assert_allclose(np.asarray(out, np.float32), np.asarray(ref_out, np.float32), atol=6e-2, rtol=6e-2)
          np.testing.assert_allclose(
              np.asarray(d_b0, np.float32), np.asarray(ref_grads[4], np.float32), atol=1e-1, rtol=1e-1
          )
          np.testing.assert_allclose(
              np.asarray(d_b1, np.float32), np.asarray(ref_grads[5], np.float32), atol=1e-1, rtol=1e-1
          )
          np.testing.assert_allclose(
              np.asarray(d_bo_full, np.float32), np.asarray(ref_grads[6], np.float32), atol=1e-1, rtol=1e-1
          )

  @pytest.mark.scheduled_only
  def test_explicit_fsdp2_per_expert_scale_with_reduced_wo(self):
    """P1 #5 regression: per_expert_scale multiplies reduced={fsdp} wo cleanly under EXPLICIT."""
    e, k, h, n_ffn, recv_cap = 4, 2, 64, 64, 32
    key = jax.random.PRNGKey(24)
    k1, k2, k3, k4 = jax.random.split(key, 4)
    x_raw = jax.random.normal(k1, (4, 2, h), jnp.bfloat16) * 0.2
    gk_raw = jax.random.normal(k2, (h, e), jnp.bfloat16) * 0.1
    wi_raw = jax.random.normal(k3, (e, h, 2 * n_ffn), jnp.bfloat16) * 0.1
    wo_raw = jax.random.normal(k4, (e, n_ffn, h), jnp.bfloat16) * 0.1
    scale_raw = jnp.array([0.8, 1.2, 0.5, 1.5], dtype=jnp.bfloat16)
    (_, ref_out), ref_grads = jax.value_and_grad(
        lambda a, b, c, d, s: (
            jnp.sum(_reference_moe(a, b, c, d, k, per_expert_scale=s)[0].astype(jnp.float32)),
            _reference_moe(a, b, c, d, k, per_expert_scale=s)[0],
        ),
        argnums=(0, 1, 2, 3, 4),
        has_aux=True,
    )(x_raw, gk_raw, wi_raw, wo_raw, scale_raw)

    mesh = _make_mesh({"fsdp": 2, "expert": 2}, explicit=True)
    mods, _ = _install_fake_te(ep_size=2, num_experts=e, num_procs=4, recv_cap=recv_cap)
    rules = (("exp", "expert"), ("embed", "fsdp"), ("mlp", None))
    with (
        mock.patch.dict(sys.modules, mods),
        mock.patch.object(max_utils, "_te_moe_bootstrap_signature", (4, 0, 2, e, 2, recv_cap, h, False)),
        nn.logical_axis_rules(rules),
        jax.set_mesh(mesh),
    ):
      x = jax.device_put(x_raw, NamedSharding(mesh, P(("fsdp", "expert"), None, None)))
      gk = jax.device_put(gk_raw, NamedSharding(mesh, P(None, None)))
      wi = jax.device_put(wi_raw, NamedSharding(mesh, P("expert", None, None, reduced={"fsdp"})))
      wo = jax.device_put(wo_raw, NamedSharding(mesh, P("expert", None, None, reduced={"fsdp"})))
      sc = jax.device_put(scale_raw, NamedSharding(mesh, P("expert")))
      m = _FakeRoutedMoE(
          mesh=mesh,
          shard_mode=ShardMode.EXPLICIT,
          num_experts=e,
          num_experts_per_tok=k,
          gate_kernel=gk,
          wi=wi,
          wo=wo,
          per_expert_scale=sc,
          te_gmm_quantization="te_no_quant",
          disable_cudnn=True,
      )

      def _run_scale(xi, gki, wii, woi, sci):
        orig = (m.gate.kernel, m.wi, m.wo, m.per_expert_scale)
        try:
          m.gate.kernel, m.wi, m.wo, m.per_expert_scale = (
              _FakeParam(gki),
              _FakeParam(wii),
              _FakeParam(woi),
              _FakeParam(sci),
          )
          mi, ri, _ = m.batch_split_route(xi)
          xv, xs, rag = m.batch_split_dispatch(mi, ri)

          def _exp(xv_in, rw_in, wi_in, wo_in, sc_in):
            m.wi, m.wo, m.per_expert_scale = _FakeParam(wi_in), _FakeParam(wo_in), _FakeParam(sc_in)
            # pylint: disable-next=unbalanced-tuple-unpacking
            yp, _, _ = m.batch_split_experts(
                mi, xv_in, xs, dataclasses.replace(rag, recv_topk_weights=rw_in), fsdp_weights_prefetched=True
            )
            return yp

          yp, evjp = jax.vjp(_exp, xv, rag.recv_topk_weights, wii, woi, sci)
          out = m.batch_split_combine(yp, mi, route_ag=rag)
          gyp = m.batch_split_combine_bwd(jnp.ones_like(out), mi, route_ag=rag)
          _, _, _, d_wo, d_sc = evjp(gyp)
          return out, d_wo, d_sc
        finally:
          m.gate.kernel, m.wi, m.wo, m.per_expert_scale = orig

      out, d_wo, d_sc = jax.jit(_run_scale)(x, gk, wi, wo, sc)
      self.assertEqual(jax.typeof(d_wo).sharding.spec, P("expert", None, None, unreduced={"fsdp"}))
      self.assertEqual(jax.typeof(d_sc).sharding.spec, P("expert"))
      d_wo_full = jax.sharding.reshard(d_wo, NamedSharding(mesh, P("expert", None, None)))
      np.testing.assert_allclose(np.asarray(out, np.float32), np.asarray(ref_out, np.float32), atol=6e-2, rtol=6e-2)
      np.testing.assert_allclose(
          np.asarray(d_wo_full, np.float32), np.asarray(ref_grads[3], np.float32), atol=1e-1, rtol=1e-1
      )
      np.testing.assert_allclose(np.asarray(d_sc, np.float32), np.asarray(ref_grads[4], np.float32), atol=1e-1, rtol=1e-1)

  @pytest.mark.scheduled_only
  def test_mxfp8_dispatch_wire_explicit_and_nondegenerate_swizzle(self):
    """P2 regression: MXFP8 dispatch wire (h=512) under EXPLICIT and non-degenerate (256,8)/(8,256) swizzle."""
    # 1. Non-degenerate MXFP8 128x4 swizzle/unswizzle roundtrip for both rowwise and colwise.
    for shape, is_colwise in (((256, 8), False), ((8, 256), True)):
      plain = jnp.arange(shape[0] * shape[1], dtype=jnp.uint8).reshape(shape)
      swizzled = batch_split_te_moe._swizzle_mxfp8_scale(plain, shape, is_colwise)  # pylint: disable=protected-access
      recovered = batch_split_te_moe._unswizzle_mxfp8_scale(swizzled, shape, is_colwise)  # pylint: disable=protected-access
      np.testing.assert_array_equal(np.asarray(recovered), np.asarray(plain))
      self.assertFalse(np.array_equal(np.asarray(swizzled), np.asarray(plain).reshape(-1)))

    # 2. MXFP8 dispatch wire (H=512) under ShardMode.EXPLICIT exercises tex.quantize + tex.grouped_requantize.
    e, k, h, n_ffn, recv_cap = 4, 2, 512, 64, 32
    key = jax.random.PRNGKey(25)
    k1, k2, k3, k4 = jax.random.split(key, 4)
    x_raw = jax.random.normal(k1, (4, 2, h), jnp.bfloat16) * 0.1
    gk_raw = jax.random.normal(k2, (h, e), jnp.bfloat16) * 0.05
    wi_raw = jax.random.normal(k3, (e, h, 2 * n_ffn), jnp.bfloat16) * 0.05
    wo_raw = jax.random.normal(k4, (e, n_ffn, h), jnp.bfloat16) * 0.05
    mesh = _make_mesh({"fsdp": 2, "expert": 2}, explicit=True)
    mods, calls = _install_fake_te(
        ep_size=2, num_experts=e, num_procs=4, recv_cap=recv_cap, simulate_plain_shaped_array=True
    )
    rules = (("exp", "expert"), ("embed", "fsdp"), ("mlp", None))
    with (
        mock.patch.dict(sys.modules, mods),
        mock.patch.object(max_utils, "_te_moe_bootstrap_signature", (4, 0, 2, e, 2, recv_cap, h, False)),
        nn.logical_axis_rules(rules),
        jax.set_mesh(mesh),
    ):
      sh_x = NamedSharding(mesh, P(("fsdp", "expert"), None, None))
      x = jax.device_put(x_raw, sh_x)
      gk = jax.device_put(gk_raw, NamedSharding(mesh, P(None, None)))
      wi = jax.device_put(wi_raw, NamedSharding(mesh, P("expert", None, None, reduced={"fsdp"})))
      wo = jax.device_put(wo_raw, NamedSharding(mesh, P("expert", None, None, reduced={"fsdp"})))
      m = _FakeRoutedMoE(
          mesh=mesh,
          shard_mode=ShardMode.EXPLICIT,
          num_experts=e,
          num_experts_per_tok=k,
          gate_kernel=gk,
          wi=wi,
          wo=wo,
          te_gmm_quantization="te_mxfp8",
          disable_cudnn=True,
      )
      run_fn = jax.jit(self._run_staged_fwd_bwd(m, x, fsdp_weights_prefetched=True, dispatch_ckpt_mode="device"))
      _, out, _, grads = run_fn(x, gk, wi, wo)
      self.assertGreater(calls["quantize"], 0)
      self.assertGreater(calls["grouped_requantize"], 0)
      self.assertEqual(jax.typeof(out).sharding.spec, P(("fsdp", "expert"), None, None))
      self.assertEqual(jax.typeof(grads[2]).sharding.spec, P("expert", None, None, unreduced={"fsdp"}))
      self.assertTrue(np.all(np.isfinite(np.asarray(out))))

  def test_te_moe_block_explicit_auto_axes_wrapper(self):
    """Cross-author #611: RoutedMoE._te_moe_block wraps te_moe.moe in auto_axes under EXPLICIT."""
    mesh = _make_mesh({"data": 1, "fsdp": 2, "expert": 2}, explicit=True)
    mods, _ = _install_fake_te(ep_size=2, num_experts=8, num_procs=4, recv_cap=32)

    def fake_te_moe_fn(x, **kwargs):
      del kwargs
      return (
          _drop_explicit_sharding(jnp.zeros_like(x)),
          _drop_explicit_sharding(jnp.zeros((), dtype=x.dtype)),
          _drop_explicit_sharding(jnp.zeros((4, 1), dtype=jnp.int32)),
          _drop_explicit_sharding(jnp.zeros((8,), dtype=jnp.int32)),
      )

    class _FakeRouterInfo:

      def __init__(self, **kw):
        self.kw = kw

    mods["transformer_engine.jax.moe"].moe = fake_te_moe_fn
    mods["transformer_engine.jax.moe"].RouterComputationInfo = _FakeRouterInfo
    mods["transformer_engine.jax.moe"].RoutingMapInfo = _FakeRouterInfo
    with (
        mock.patch.dict(sys.modules, mods),
        mock.patch.object(max_utils, "_te_moe_bootstrap_signature", (4, 0, 2, 8, 2, 32, 64, False)),
        jax.set_mesh(mesh),
    ):
      sh_x = NamedSharding(mesh, P(("fsdp", "expert"), None, None))
      x = jax.device_put(jnp.ones((4, 2, 64), jnp.bfloat16), sh_x)
      gk = jax.device_put(jnp.ones((64, 8), jnp.bfloat16), NamedSharding(mesh, P(None, None)))
      wi = jax.device_put(jnp.ones((8, 64, 128), jnp.bfloat16), NamedSharding(mesh, P("expert", None, None)))
      wo = jax.device_put(jnp.ones((8, 64, 64), jnp.bfloat16), NamedSharding(mesh, P("expert", None, None)))
      m = _FakeRoutedMoE(
          mesh=mesh,
          shard_mode=ShardMode.EXPLICIT,
          num_experts=8,
          num_experts_per_tok=2,
          gate_kernel=gk,
          wi=wi,
          wo=wo,
          te_gmm_quantization="te_no_quant",
          disable_cudnn=True,
      )
      m.kernel_axes = ("embed", "mlp")
      m.is_hash_routing = False
      out, lb, (tot, _, _) = jax.jit(
          lambda a, b, c, d: moe.RoutedMoE._te_moe_block(m, a, b, c, d, None, None, None, out_sharding=sh_x)  # pylint: disable=protected-access
      )(x, gk, wi, wo)
      self.assertEqual(jax.typeof(out).sharding.spec, P(("fsdp", "expert"), None, None))
      self.assertEqual(jax.typeof(lb).sharding.spec, P())
      self.assertEqual(jax.typeof(tot).sharding.spec, P(("fsdp", "expert"), None))

  @pytest.mark.scheduled_only
  def test_single_reduction_expert_wgrad_partials_fsdp2(self):
    """MB1 emits unreduced partials, MB0 folds them in: grads match per-MB reductions with half the RS."""
    # The per-case closures run within their own loop iteration.
    # pylint: disable=cell-var-from-loop
    e, k, h, n_ffn, recv_cap = 4, 2, 128, 64, 32
    keys = jax.random.split(jax.random.PRNGKey(31), 6)
    x0_raw = jax.random.normal(keys[0], (4, 2, h), jnp.bfloat16) * 0.2
    x1_raw = jax.random.normal(keys[1], (4, 2, h), jnp.bfloat16) * 0.2
    gk_raw = jax.random.normal(keys[2], (h, e), jnp.bfloat16) * 0.1
    wi_raw = jax.random.normal(keys[3], (e, h, 2 * n_ffn), jnp.bfloat16) * 0.1
    wo_raw = jax.random.normal(keys[4], (e, n_ffn, h), jnp.bfloat16) * 0.1
    rules = (("exp", "expert"), ("embed", "fsdp"), ("mlp", None))
    rs_pat = r"\breduce-scatter(?:-start)?\("
    ar_pat = r"\ball-reduce(?:-start)?\("

    for case_name, explicit, quant, qbag in (
        ("auto_bf16", False, "te_no_quant", False),
        ("auto_mxfp8_qwag", False, "te_mxfp8", True),
        ("explicit_mxfp8_qwag", True, "te_mxfp8", True),
    ):
      with self.subTest(case=case_name):
        mesh = _make_mesh({"fsdp": 2, "expert": 2}, explicit=explicit)
        mods, _ = _install_fake_te(ep_size=2, num_experts=e, num_procs=4, recv_cap=recv_cap)
        with (
            mock.patch.dict(sys.modules, mods),
            mock.patch.object(max_utils, "_te_moe_bootstrap_signature", (4, 0, 2, e, 2, recv_cap, h, False)),
            nn.logical_axis_rules(rules),
            jax.set_mesh(mesh),
        ):
          if explicit:
            x0 = jax.device_put(x0_raw, NamedSharding(mesh, P(("fsdp", "expert"), None, None)))
            x1 = jax.device_put(x1_raw, NamedSharding(mesh, P(("fsdp", "expert"), None, None)))
            gk = jax.device_put(gk_raw, NamedSharding(mesh, P(None, None)))
            wi = jax.device_put(wi_raw, NamedSharding(mesh, P("expert", "fsdp", None)))
            wo = jax.device_put(wo_raw, NamedSharding(mesh, P("expert", None, "fsdp")))
          else:
            x0, x1, gk, wi, wo = x0_raw, x1_raw, gk_raw, wi_raw, wo_raw
          m = _FakeRoutedMoE(
              mesh=mesh,
              shard_mode=ShardMode.EXPLICIT if explicit else ShardMode.AUTO,
              num_experts=e,
              num_experts_per_tok=k,
              gate_kernel=gk,
              wi=wi,
              wo=wo,
              te_gmm_quantization=quant,
              disable_cudnn=True,
              quant_before_fsdp_ag=qbag,
          )

          def _with_weights(wi_, wo_, fn):
            orig = (m.wi, m.wo)
            try:
              m.wi, m.wo = _FakeParam(wi_), _FakeParam(wo_)
              return fn()
            finally:
              m.wi, m.wo = orig

          def _prep(x):
            mi, ri, _ = m.batch_split_route(x)
            xv, xs, rag = m.batch_split_dispatch(mi, ri)
            return mi, xv, xs, rag

          mb0, mb1 = _prep(x0), _prep(x1)
          y_shape = jax.eval_shape(lambda: m.batch_split_experts(*mb0)[0]).shape
          c0 = jax.random.normal(keys[5], y_shape, jnp.float32).astype(jnp.bfloat16)
          c1 = (jax.random.normal(keys[5], y_shape, jnp.float32) * 0.5 + 0.1).astype(jnp.bfloat16)

          sds = m.batch_split_wgrad_partial_sds()
          self.assertIsNotNone(sds)
          self.assertEqual(sds[0].shape, (2, e, h, 2 * n_ffn))
          self.assertEqual(sds[1].shape, (2, e, n_ffn, h))
          self.assertEqual(sds[0].sharding.spec, P("fsdp", "expert", None, None))

          def baseline(wi_, wo_):
            def _loss():
              total = jnp.zeros((), jnp.float32)
              for mb, c in ((mb0, c0), (mb1, c1)):
                y = m.batch_split_experts(*mb)[0]
                total = total + jnp.sum(y.astype(jnp.float32) * c.astype(jnp.float32))
              return total

            return _with_weights(wi_, wo_, _loss)

          def _as_cotangent(c, y):
            c = c.astype(y.dtype)
            return jax.sharding.reshard(c, jax.typeof(y).sharding) if explicit else c

          def single_reduction(wi_, wo_):
            sinks = _with_weights(wi_, wo_, m.batch_split_zero_wgrad_partials)

            def f1(wi1, wo1, s):
              return _with_weights(wi1, wo1, lambda: m.batch_split_experts(*mb1, wgrad_partial_sinks=s)[0])

            y1, vjp1 = jax.vjp(f1, wi_, wo_, sinks)
            d_wi1, d_wo1, parts = vjp1(_as_cotangent(c1, y1))

            def f0(wi0, wo0):
              def _call():
                y, _, _, hooks = m.batch_split_experts(*mb0, return_wgrad_hooks=True)
                assert hooks[0][0] is m.wi[...] and hooks[1][0] is m.wo[...]
                return y, tuple(hv for _, hv in hooks)

              return _with_weights(wi0, wo0, _call)

            (y0, _), vjp0 = jax.vjp(f0, wi_, wo_)
            d_wi0, d_wo0 = vjp0((_as_cotangent(c0, y0), parts))
            return d_wi0 + d_wi1, d_wo0 + d_wo1, d_wi1, d_wo1

          ref_wi, ref_wo = jax.jit(jax.grad(baseline, argnums=(0, 1)))(wi, wo)
          d_wi, d_wo, d_wi1, d_wo1 = jax.jit(single_reduction)(wi, wo)
          # MB1 contributes only through its partial; its direct weight cotangent is zero.
          self.assertEqual(float(jnp.max(jnp.abs(d_wi1.astype(jnp.float32)))), 0.0)
          self.assertEqual(float(jnp.max(jnp.abs(d_wo1.astype(jnp.float32)))), 0.0)
          for got, ref in ((d_wi, ref_wi), (d_wo, ref_wo)):
            self.assertEqual(got.shape, ref.shape)
            if explicit:
              self.assertEqual(jax.typeof(got).sharding.spec, jax.typeof(ref).sharding.spec)
            got_f = np.asarray(got, np.float32)
            ref_f = np.asarray(ref, np.float32)
            np.testing.assert_allclose(got_f, ref_f, atol=2e-2 * float(np.max(np.abs(ref_f))), rtol=2e-2)

          base_hlo = jax.jit(jax.grad(baseline, argnums=(0, 1))).lower(wi, wo).compile().as_text()
          single_hlo = jax.jit(single_reduction).lower(wi, wo).compile().as_text()
          base_rs = len(re.findall(rs_pat, base_hlo))
          single_rs = len(re.findall(rs_pat, single_hlo))
          # One reduce-scatter per expert weight leaf (wi, wo) instead of one per leaf per microbatch.
          self.assertEqual(single_rs, 2, msg=f"single-reduction RS count {single_rs} (baseline {base_rs})")
          self.assertEqual(base_rs, 4)
          self.assertEqual(len(re.findall(ar_pat, single_hlo)), 0)

    # Layouts without a cross-rank expert wgrad reduction report no partials (FSDP=1, data=1).
    mesh_ep4 = _make_mesh({"fsdp": 1, "expert": 4}, explicit=False)
    mods, _ = _install_fake_te(ep_size=4, num_experts=e, num_procs=4, recv_cap=recv_cap)
    with (
        mock.patch.dict(sys.modules, mods),
        mock.patch.object(max_utils, "_te_moe_bootstrap_signature", (4, 0, 4, e, 2, recv_cap, h, False)),
        nn.logical_axis_rules(rules),
        jax.set_mesh(mesh_ep4),
    ):
      m_ep4 = _FakeRoutedMoE(
          mesh=mesh_ep4,
          shard_mode=ShardMode.AUTO,
          num_experts=e,
          num_experts_per_tok=k,
          gate_kernel=gk_raw,
          wi=wi_raw,
          wo=wo_raw,
          te_gmm_quantization="te_no_quant",
          disable_cudnn=True,
      )
      self.assertIsNone(m_ep4.batch_split_wgrad_partial_sds())
      mi, ri, _ = m_ep4.batch_split_route(x0_raw)
      xv, xs, rag = m_ep4.batch_split_dispatch(mi, ri)
      _, _, _, hooks = m_ep4.batch_split_experts(mi, xv, xs, rag, return_wgrad_hooks=True)
      self.assertEqual(hooks, ())

  def test_vectorized_expert_scale_helpers_match_per_expert_loop(self):
    """Batched per-expert MXFP8 scale unswizzle/swizzle equals the per-expert reference bit-for-bit."""
    rng = np.random.default_rng(0)
    num_experts = 3
    for is_colwise, padded, plain_shape in (
        (False, (128, 4), (100, 3)),
        (True, (4, 128), (3, 100)),
        (False, (256, 8), (256, 8)),
    ):
      with self.subTest(is_colwise=is_colwise, padded=padded):
        plains = [jnp.asarray(rng.integers(0, 255, size=plain_shape, dtype=np.uint8)) for _ in range(num_experts)]
        swizzled = [
            batch_split_te_moe._swizzle_mxfp8_scale(p, padded, is_colwise)  # pylint: disable=protected-access
            for p in plains
        ]
        flat = jnp.concatenate([*swizzled, jnp.zeros((7,), jnp.uint8)])
        tensor = types.SimpleNamespace(scale_inv=flat, is_colwise=is_colwise)
        got_plain = batch_split_te_moe._read_all_expert_scales(  # pylint: disable=protected-access
            tensor, num_experts, padded, plain_shape
        )
        np.testing.assert_array_equal(np.asarray(got_plain), np.stack([np.asarray(p) for p in plains]))
        got_flat = batch_split_te_moe._swizzle_all_expert_scales(  # pylint: disable=protected-access
            jnp.stack(plains), padded, is_colwise
        )
        np.testing.assert_array_equal(np.asarray(got_flat), np.asarray(jnp.concatenate(swizzled)))

  @pytest.mark.scheduled_only
  def test_compile_only_ep_placeholders_and_handle_mem_bound(self):
    """Compile-only AoT traces the EP stages without live NCCL EP, with run-time buffer shapes."""
    bound = batch_split_te_moe._analytical_handle_mem_bytes  # pylint: disable=protected-access
    # Upper-bounds the handle sizes measured on GB300 (EP=4) and the validated EP=64 table.
    ep4 = bound(ep_size=4, num_local_experts=64, top_k=8, max_tokens_per_rank=8192, recv_capacity_per_rank=81920)
    self.assertGreaterEqual(ep4, 4_471_552)
    self.assertLess(ep4, 4_471_552 + 128 * 1024)
    ep64 = bound(ep_size=64, num_local_experts=4, top_k=8, max_tokens_per_rank=16384, recv_capacity_per_rank=163840)
    self.assertGreaterEqual(ep64, int(11.59 * 2**20))
    self.assertLess(ep64, int(11.59 * 2**20) + 256 * 1024)

    e, k, h, n_ffn, recv_cap = 4, 2, 512, 64, 32
    keys = jax.random.split(jax.random.PRNGKey(41), 4)
    x = jax.random.normal(keys[0], (4, 2, h), jnp.bfloat16) * 0.1
    gk = jax.random.normal(keys[1], (h, e), jnp.bfloat16) * 0.05
    wi = jax.random.normal(keys[2], (e, h, 2 * n_ffn), jnp.bfloat16) * 0.05
    wo = jax.random.normal(keys[3], (e, n_ffn, h), jnp.bfloat16) * 0.05
    mesh = _make_mesh({"fsdp": 2, "expert": 2}, explicit=False)
    mods, _ = _install_fake_te(ep_size=2, num_experts=e, num_procs=4, recv_cap=recv_cap)

    def _no_live_ep(*args, **kwargs):
      del args, kwargs
      raise AssertionError("live NCCL EP was called in compile-only mode")

    for name in ("ep_prepare_and_dispatch_fwd", "ep_combine_fwd", "ep_combine_bwd", "ep_dispatch_bwd"):
      setattr(mods["transformer_engine.jax.cpp_extensions"], name, _no_live_ep)
    rules = (("exp", "expert"), ("embed", None), ("mlp", None))
    with (
        mock.patch.dict(sys.modules, mods),
        mock.patch.object(max_utils, "_te_moe_bootstrap_signature", (4, 0, 2, e, 8, recv_cap, h, False)),
        mock.patch.object(max_utils, "_te_moe_compile_only", True),
        nn.logical_axis_rules(rules),
        jax.set_mesh(mesh),
    ):
      m = _FakeRoutedMoE(
          mesh=mesh,
          shard_mode=ShardMode.AUTO,
          num_experts=e,
          num_experts_per_tok=k,
          gate_kernel=gk,
          wi=wi,
          wo=wo,
          te_gmm_quantization="te_mxfp8",
          disable_cudnn=True,
      )
      mi, ri, _ = m.batch_split_route(x)
      xv, xs, rag = m.batch_split_dispatch(mi, ri)
      # MXFP8 wire: E4M3 tokens + E8M0 [.., H/32] scales, [num_procs, recv_cap] weights, uint8 handle.
      self.assertEqual(xv.shape, (4, recv_cap, h))
      self.assertEqual(xv.dtype, jnp.float8_e4m3fn)
      self.assertEqual(xs.shape, (4, recv_cap, h // 32))
      self.assertEqual(rag.recv_topk_weights.shape, (4, recv_cap))
      self.assertEqual(rag.token_counts.shape, (4, e // 2))
      self.assertEqual(rag.total_recv_tokens.shape, (4, 1))
      self.assertEqual(rag.handle_mem.dtype, jnp.uint8)
      self.assertEqual(
          rag.handle_mem.shape,
          (4, bound(ep_size=2, num_local_experts=2, top_k=k, max_tokens_per_rank=8, recv_capacity_per_rank=recv_cap)),
      )
      run_fn = jax.jit(self._run_staged_fwd_bwd(m, x, dispatch_ckpt_mode="device"))
      run_fn.lower(x, gk, wi, wo).compile()
      _, out, _, grads = run_fn(x, gk, wi, wo)
      self.assertEqual(out.shape, x.shape)
      self.assertEqual(grads[2].shape, wi.shape)
      self.assertEqual(grads[3].shape, wo.shape)

      # The monolithic (batch-split off) TE MoE block cannot be traced without a live EP group.
      m.kernel_axes = ("embed", "mlp")
      m.is_hash_routing = False
      with self.assertRaisesRegex(NotImplementedError, "enable_batch_split=True"):
        moe.RoutedMoE._te_moe_block(m, x, gk, wi, wo, None, None, None)  # pylint: disable=protected-access

  def test_route_fwd_preserves_float32_topk_weights(self):
    """route_fwd gathers sparse_probs in float32 without a bf16 round-trip."""
    b, s, h, e, k = 4, 2, 32, 4, 2
    mesh = _make_mesh({"fsdp": 2, "expert": 2}, explicit=False)
    mods, _ = _install_fake_te(ep_size=2, num_experts=e, num_procs=4, recv_cap=16)

    # Return float32 weights that lose precision if rounded through bfloat16.
    exact_w0 = jnp.float32(1.00390625 + 1e-4)  # distinct from nearest bf16
    exact_w1 = jnp.float32(0.50195312 + 7e-5)
    self.assertNotEqual(float(exact_w0.astype(jnp.bfloat16)), float(exact_w0))

    def _f32_topk(logits, *, topk, **kwargs):
      del topk, kwargs
      n = logits.shape[0]
      routing_map = jnp.zeros((n, e), dtype=jnp.bool_).at[:, 0].set(True).at[:, 2].set(True)
      sparse_probs = jnp.zeros((n, e), dtype=jnp.float32).at[:, 0].set(exact_w0).at[:, 2].set(exact_w1)
      return sparse_probs, routing_map

    mods["transformer_engine.jax.router"].fused_topk_with_score_function = _f32_topk
    x = jnp.ones((b, s, h), dtype=jnp.bfloat16)
    gk = jnp.ones((h, e), dtype=jnp.bfloat16)
    wi = jnp.ones((e, h, 32), dtype=jnp.bfloat16)
    wo = jnp.ones((e, 16, h), dtype=jnp.bfloat16)
    rules = (("exp", "expert"), ("embed", None), ("mlp", None))
    with mock.patch.dict(sys.modules, mods), nn.logical_axis_rules(rules), jax.set_mesh(mesh):
      m = _FakeRoutedMoE(
          mesh=mesh,
          shard_mode=ShardMode.AUTO,
          num_experts=e,
          num_experts_per_tok=k,
          gate_kernel=gk,
          wi=wi,
          wo=wo,
          te_gmm_quantization="te_mxfp8",
          disable_cudnn=True,
      )
      _, route_in, _ = m.batch_split_route(x)
      self.assertEqual(route_in.topk_weights.dtype, jnp.float32)
      np.testing.assert_array_equal(np.asarray(route_in.topk_weights[..., 0]), np.full((b, s), float(exact_w0)))
      np.testing.assert_array_equal(np.asarray(route_in.topk_weights[..., 1]), np.full((b, s), float(exact_w1)))

  def test_monolithic_te_moe_rejects_halved_batch_split_fallback(self):
    """Monolithic te_moe.moe fails loudly if EP was bootstrapped for halved batch-split microbatches."""
    b, s, h, e, k = 8, 4, 32, 4, 2  # full batch -> 8 tokens/rank across 4 devices
    mesh = _make_mesh({"fsdp": 2, "expert": 2}, explicit=False)
    mods, _ = _install_fake_te(ep_size=2, num_experts=e, num_procs=4, recv_cap=16)
    x = jnp.ones((b, s, h), dtype=jnp.bfloat16)
    gk = jnp.ones((h, e), dtype=jnp.bfloat16)
    wi = jnp.ones((e, h, 32), dtype=jnp.bfloat16)
    wo = jnp.ones((e, 16, h), dtype=jnp.bfloat16)
    rules = (("exp", "expert"), ("embed", None), ("mlp", None))
    # Bootstrapped for halved batch-split microbatch (max_tokens_per_rank=4 < 8).
    with (
        mock.patch.dict(sys.modules, mods),
        mock.patch.object(max_utils, "_te_moe_bootstrap_signature", (4, 0, 2, e, 4, 16, h, False)),
        mock.patch.object(max_utils, "_te_moe_compile_only", False),
        mock.patch.object(max_utils, "_te_moe_halved_for_batch_split", True),
        nn.logical_axis_rules(rules),
        jax.set_mesh(mesh),
    ):
      m = _FakeRoutedMoE(
          mesh=mesh,
          shard_mode=ShardMode.AUTO,
          num_experts=e,
          num_experts_per_tok=k,
          gate_kernel=gk,
          wi=wi,
          wo=wo,
          te_gmm_quantization="te_mxfp8",
          disable_cudnn=True,
      )
      m.kernel_axes = ("embed", "mlp")
      m.is_hash_routing = False
      with self.assertRaisesRegex(
          ValueError, r"max_tokens_per_rank=8.*bootstrapped TE EP bound \(4\).*enable_batch_split=False"
      ):
        moe.RoutedMoE._te_moe_block(m, x, gk, wi, wo, None, None, None)  # pylint: disable=protected-access


if __name__ == "__main__":
  unittest.main()
