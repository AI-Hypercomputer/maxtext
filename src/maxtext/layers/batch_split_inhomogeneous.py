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

"""Generalized Option B Batch-Split scheduling for inhomogeneous scanned MoE blocks.

Handles repeating heterogeneous MoE block stacks (e.g., Qwen3-Next / Qwen3.5 `[3 GDN + 1 FullAttn]`
and DeepSeek-V4 `[1 HCA + 1 CSA]` with 4D mHC streams) one sub-layer at a time inside nested
while-loops, wrapping weight-free SparseCore EP collectives (`SC0`) and FSDP prefetch / deferred
gradient reduce-scatters (`SC1`) seamlessly across heterogeneous sub-layer and block boundaries.

Strictly isolated behind `config.enable_batch_split=True`; leaves all existing scan and
`fsdp_prefetch*` codepaths untouched when disabled.
"""

# pylint: disable=protected-access

from __future__ import annotations

from dataclasses import dataclass
import functools
import inspect
from typing import Any, Callable

from flax import nnx
import jax
import jax.numpy as jnp
from maxtext.common.common_types import ShardMode
from maxtext.layers import batch_split
from maxtext.layers import batch_split_auto
from maxtext.layers import batch_split_ragged
from maxtext.layers import fsdp_prefetch
from maxtext.layers import fsdp_prefetch_inhomogeneous
from maxtext.layers import quantizations
from maxtext.utils import max_logging
from maxtext.utils import maxtext_utils_nnx
from maxtext.utils import sharding

_index_at = fsdp_prefetch_inhomogeneous._index_at
_sublayer_scan = fsdp_prefetch_inhomogeneous._sublayer_scan
_concat0 = fsdp_prefetch_inhomogeneous._concat0
_update_at = fsdp_prefetch_inhomogeneous._update_at


@dataclass(frozen=True)
class _GroupCtx:
  """Static per-group metadata for `_custom_vjp_nested_batch_split`."""

  mesh: Any
  shard_mode: ShardMode
  debug_sharding: bool
  metadata_axis_name: str
  static_args_leaves: tuple
  static_kwargs_leaves: tuple
  params_treedef: Any
  state_treedef: Any
  args_treedef: Any
  kwargs_treedef: Any
  use_fsdp_prefetch: bool
  defer_grad_reduce_scatter: bool
  offload_layer_inputs: bool
  sparse_core_id: int | None
  dcn_axes: frozenset[str] = frozenset()
  remat_policy: Any = None
  prevent_cse: bool = True
  replicated_red_axes: tuple[tuple[str, ...], ...] = ()
  lb_weights_fn: Callable | None = None
  auto: Any = None  # batch_split_auto.AutoUnit derived from the unit's __call__
  ragged_a2a: bool = False
  te_moe: bool = False


@dataclass(frozen=True)
class _InhomogeneousBwdBundle:
  """Captured backward jaxprs and variable masks for one sub-layer group."""

  attn_w_indices: tuple[int, ...]
  exp_w_indices: tuple[int, ...]
  exp_accum_sub_indices: tuple[int, ...]
  shared_w_indices: tuple[int, ...]
  post_ctx_indices: tuple[int, ...]
  x_in_mask: tuple[bool, ...]
  x_in_treedef: Any
  x_out_mask: tuple[bool, ...]
  x_out_treedef: Any
  x_out_diff_sds: tuple
  hs_mask: tuple[bool, ...]
  hs_treedef: Any
  route_in_mask: tuple[bool, ...]
  route_in_treedef: Any
  route_ag_mask: tuple[bool, ...]
  route_ag_treedef: Any
  has_seq_lb: bool
  has_exp_lb: bool
  has_x_scale: bool
  has_bias: bool
  has_deferred_combine_bwd: bool
  attn_route_subfn: batch_split._RematSubfn
  experts_subfn: batch_split._RematSubfn
  experts_acc_subfn: batch_split._RematSubfn | None
  shared_subfn: batch_split._RematSubfn
  dispatch_fwd: Any
  dispatch_bwd: Any
  combine_bwd: Any
  post_combine_bwd: Any
  route_res_treedef: Any = None
  route_ag_sds: Any = None
  skip_dispatch_remat: bool = False
  x_val_ag_sds: Any = None
  x_scale_ag_sds: Any = None


def _named_sublayer_names(layers) -> tuple[str, ...] | None:
  """Returns named sub-layer attributes in execution order (generic `layers_<i>` or `prefetch_sublayer_names`)."""
  names = batch_split_auto.discover_sublayer_names(layers)
  if names is not None:
    return names
  names_fn = getattr(layers, "prefetch_sublayer_names", None)
  if names_fn is None:
    return None
  names = tuple(names_fn())
  return names if len(names) >= 2 else None


def _ragged_moe_mismatch_reason(modules, cfg) -> str | None:
  """Returns an unsupported reason if MoE groups differ in `(num_experts, num_experts_per_tok, emb, rbf)`."""
  sigs: list[tuple[Any, Any, Any, Any]] = []
  for mod in modules:
    for _, node in nnx.iter_graph(mod):
      if not batch_split_auto._is_routed_moe(node):  # pylint: disable=protected-access
        continue
      rbf_raw = (
          node.get_ragged_buffer_factor()
          if hasattr(node, "get_ragged_buffer_factor")
          else getattr(cfg, "ragged_buffer_factor", -1.0)
      )
      rbf = -1.0 if (rbf_raw is not None and rbf_raw <= 0) else (None if rbf_raw is None else float(rbf_raw))
      sig = (
          getattr(node, "num_experts", None),
          getattr(node, "num_experts_per_tok", None),
          getattr(node, "moe_expert_input_dim", getattr(cfg, "emb_dim", None)),
          rbf,
      )
      if sig not in sigs:
        sigs.append(sig)
  if len(sigs) > 1:
    return (
        "ragged all-to-all requires matching (num_experts, num_experts_per_tok, emb, rbf) across all MoE groups,"
        f" got {sigs}"
    )
  return None


def _te_moe_mismatch_reason(modules, cfg) -> str | None:
  """Returns an unsupported reason if MoE groups differ in `(num_experts, num_experts_per_tok, emb)`."""
  sigs: list[tuple[Any, Any, Any]] = []
  for mod in modules:
    for _, node in nnx.iter_graph(mod):
      if not batch_split_auto._is_routed_moe(node):  # pylint: disable=protected-access
        continue
      sig = (
          getattr(node, "num_experts", None),
          getattr(node, "num_experts_per_tok", None),
          getattr(node, "moe_expert_input_dim", getattr(cfg, "emb_dim", None)),
      )
      if sig not in sigs:
        sigs.append(sig)
  if len(sigs) > 1:
    return (
        "TE MoE batch-split requires matching (num_experts, num_experts_per_tok, emb) across all MoE groups,"
        f" got {sigs}"
    )
  return None


def sublayer_stages(layers, reasons: list[str] | None = None, config=None):
  """Returns `(stages, stage_info)` if `layers` is an inhomogeneous block whose sub-layers all support batch-split.

  `stage_info` describes how to sow `moe_lb_loss` and `moe_bias_updates` back onto `layers` matching
  the structure expected by `train.py`:
    - `("hybrid", num_local, num_global)` for `local_layers` + `global_layer` blocks (Qwen3-Next / Qwen3.5).
    - `("named", names)` for named sub-layer blocks (`DeepSeek4ScannableBlock`).

  If `layers` is an inhomogeneous block that cannot be batch-split, returns None and appends why to `reasons`.
  Returns None with `reasons` untouched when `layers` is not an inhomogeneous block at all.
  """
  reasons = [] if reasons is None else reasons
  cfg = config if config is not None else getattr(layers, "config", None)
  num_local = getattr(layers, "num_local", 0)
  num_global = getattr(layers, "num_global", 0)
  local_layers = getattr(layers, "local_layers", None)
  global_layer = getattr(layers, "global_layer", None)
  if (local_layers is not None or global_layer is not None) and num_local + num_global >= 2:
    if local_layers is not None and num_local > 0:
      local_reasons = batch_split.unsupported_reasons(local_layers, cfg)
      if local_reasons:
        reasons.extend(f"local_layers: {r}" for r in local_reasons)
        return None
    if global_layer is not None and num_global == 1:
      global_reasons = batch_split.unsupported_reasons(global_layer, cfg)
      if global_reasons:
        reasons.extend(f"global_layer: {r}" for r in global_reasons)
        return None
    if cfg is not None and batch_split_auto.uses_ragged_a2a(cfg):
      mismatch = _ragged_moe_mismatch_reason(
          [m for m, n in ((local_layers, num_local), (global_layer, num_global)) if m is not None and n > 0],
          cfg,
      )
      if mismatch is not None:
        reasons.append(f"{type(layers).__name__}: {mismatch}")
        return None
    elif cfg is not None and batch_split_auto.uses_te_moe(cfg):
      mismatch = _te_moe_mismatch_reason(
          [m for m, n in ((local_layers, num_local), (global_layer, num_global)) if m is not None and n > 0],
          cfg,
      )
      if mismatch is not None:
        reasons.append(f"{type(layers).__name__}: {mismatch}")
        return None
    scan_axis = getattr(getattr(layers, "config", None), "param_scan_axis", 0)
    stages = []
    if local_layers is not None and num_local > 0:
      stages.extend(fsdp_prefetch_inhomogeneous._unstack_scanned_sublayers(local_layers, num_local, scan_axis))
    if global_layer is not None and num_global == 1:
      stages.append(nnx.split(global_layer, nnx.Param, ...))
    stage_info = ("hybrid", num_local, num_global)
  else:
    names = _named_sublayer_names(layers)
    if names is None:
      return None
    if jax.tree_util.tree_leaves(nnx.state(layers, quantizations._OVERWRITE_WITH_GRADIENT)):  # pylint: disable=protected-access
      reasons.append(f"{type(layers).__name__} has delayed-scaling quantization state (use Qwix quantization)")
      return None
    # Dense sub-layers ride with the next MoE sub-layer (one RoutedMoE call per traced unit).
    grouped = batch_split_auto.group_sublayers(layers, names)
    if grouped is None:
      reasons.append(f"{type(layers).__name__} has no RoutedMoE sub-layer")
      return None
    stages, moe_names = grouped
    cfg_reasons = batch_split.common_unsupported_reasons(cfg) if cfg is not None else []
    if batch_split_auto.has_moe_token_chunks(layers):
      cfg_reasons.append(f"{type(layers).__name__} has per-module num_moe_token_chunks > 1")
    if batch_split_auto.has_hash_routing(layers):
      cfg_reasons.append(f"{type(layers).__name__} uses hash routing (is_hash_routing=True)")
    if cfg is not None and batch_split_auto.uses_ragged_a2a(cfg):
      mismatch = _ragged_moe_mismatch_reason([getattr(layers, n) for n in names], cfg)
      if mismatch is not None:
        cfg_reasons.append(f"{type(layers).__name__}: {mismatch}")
    elif cfg is not None and batch_split_auto.uses_te_moe(cfg):
      mismatch = _te_moe_mismatch_reason([getattr(layers, n) for n in names], cfg)
      if mismatch is not None:
        cfg_reasons.append(f"{type(layers).__name__}: {mismatch}")
    if cfg_reasons:
      reasons.extend(cfg_reasons)
      return None
    stage_info = ("named", moe_names)
  block_params = nnx.state(layers, nnx.Param)
  stage_param_size = sum(x.size for _, p, _ in stages for x in jax.tree_util.tree_leaves(p))
  block_param_size = sum(x.size for x in jax.tree_util.tree_leaves(block_params))
  if stage_param_size != block_param_size:
    reasons.append(f"{type(layers).__name__} has parameters outside its sub-layers")
    return None
  return stages, stage_info


def _setup_one_group(
    graphdef,
    params_leaves_stacked,
    state_leaves_stacked,
    mb0_args_leaves,
    mb0_kwargs_leaves,
    mb1_args_leaves,
    mb1_kwargs_leaves,
    ctx: _GroupCtx,
):
  """Builds gather/RS closures and pure batch-split sub-functions for one `[length, n, ...]` group."""
  p_slice0 = [x[:, 0] for x in params_leaves_stacked]
  params = jax.tree_util.tree_unflatten(ctx.params_treedef, params_leaves_stacked)
  state = jax.tree_util.tree_unflatten(ctx.state_treedef, state_leaves_stacked)

  if ctx.use_fsdp_prefetch:
    is_tpu = fsdp_prefetch.is_tpu_mesh(ctx.mesh)
    layer_shardings = [fsdp_prefetch._per_layer_sharding(p, ctx.mesh) for p in p_slice0]
    pin_layout_flags = [
        is_tpu and fsdp_prefetch._needs_minor_dim_layout_pin(p, s, ctx.mesh) for p, s in zip(p_slice0, layer_shardings)
    ]
    rep_red_axes = ctx.replicated_red_axes if len(ctx.replicated_red_axes) == len(p_slice0) else ((),) * len(p_slice0)
    weight_prefetch = batch_split._make_weight_prefetch_ops(
        ctx.params_treedef,
        len(p_slice0),
        use_fsdp_prefetch=True,
        layer_shardings=layer_shardings,
        pin_layout_flags=pin_layout_flags,
        rep_red_axes=rep_red_axes,
        mesh=ctx.mesh,
        shard_mode=ctx.shard_mode,
        debug_sharding=ctx.debug_sharding,
        sparse_core_id=ctx.sparse_core_id,
        dcn_axes=ctx.dcn_axes,
    )
    gather_fn = weight_prefetch.gather_all
    gather_fn.wp = weight_prefetch

    def rs_one(g, s, tag, red_ax):
      if s is None:
        return g
      if red_ax:
        out = batch_split._batch_split_replicated_all_reduce(
            g, ctx.mesh, red_ax, sparse_core_id=ctx.sparse_core_id, dcn_axes=ctx.dcn_axes
        )
        if out is not None:
          return out
      if tag:
        out = batch_split._batch_split_fsdp_reduce_scatter(
            g,
            ctx.mesh,
            s.spec,
            sharding.remove_fsdp_from_sharding(s).spec,
            sparse_core_id=ctx.sparse_core_id,
            dcn_axes=ctx.dcn_axes,
        )
        if out is not None:
          return out
      scatter = fsdp_prefetch._fsdp_scatter_dim(g.ndim, ctx.mesh, s.spec)
      if (
          is_tpu
          and scatter is not None
          and fsdp_prefetch._is_unreduced_over(g, fsdp_prefetch._expected_unreduced_axes(ctx.mesh, s.spec, scatter[1]))
      ):
        g = fsdp_prefetch._pin_scatter_dim_major(g, scatter[0])
      return sharding.maybe_shard_with_name(g, s, ctx.shard_mode, debug_sharding=ctx.debug_sharding)

    tag_cache = {}

    def tag_flags(leaves):
      if "flags" not in tag_cache:
        flags = []
        for g, s, red_ax in zip(leaves, layer_shardings, rep_red_axes):
          if red_ax:
            eligible = fsdp_prefetch._is_unreduced_over(g, red_ax)
          else:
            scatter = None if s is None else fsdp_prefetch._fsdp_scatter_dim(g.ndim, ctx.mesh, s.spec)
            eligible = scatter is not None and fsdp_prefetch._is_unreduced_over(
                g, fsdp_prefetch._expected_unreduced_axes(ctx.mesh, s.spec, scatter[1])
            )
          flags.append(bool(ctx.defer_grad_reduce_scatter and eligible))
        tag_cache["flags"] = flags
      return tag_cache["flags"]

    def rs_fn(layer_grads, which="all"):
      leaves, treedef = jax.tree_util.tree_flatten(layer_grads)
      flags = tag_flags(leaves)
      out = [
          rs_one(g, s, tag, red_ax) if which == "all" or (which == "tagged") == tag else g
          for g, s, tag, red_ax in zip(leaves, layer_shardings, flags, rep_red_axes)
      ]
      return jax.tree_util.tree_unflatten(treedef, out)

    rs_fn.tag_flags = tag_flags
  else:
    weight_prefetch = batch_split._make_weight_prefetch_ops(
        ctx.params_treedef,
        len(p_slice0),
        use_fsdp_prefetch=False,
        layer_shardings=(None,) * len(p_slice0),
        pin_layout_flags=(False,) * len(p_slice0),
        rep_red_axes=((),) * len(p_slice0),
        mesh=ctx.mesh,
        shard_mode=ctx.shard_mode,
        debug_sharding=ctx.debug_sharding,
        sparse_core_id=ctx.sparse_core_id,
        dcn_axes=ctx.dcn_axes,
    )
    gather_fn = weight_prefetch.gather_all
    gather_fn.wp = weight_prefetch

    def rs_fn(layer_grads, which="all"):
      del which
      return layer_grads

    rs_fn.tag_flags = lambda leaves: [False] * len(leaves)

  def _reconstruct_call_args(d_args, d_kwargs):
    args_leaves = [s if s is not None else d for d, s in zip(d_args, ctx.static_args_leaves)]
    args_tuple = jax.tree_util.tree_unflatten(ctx.args_treedef, args_leaves)
    kwargs_leaves = [s if s is not None else d for d, s in zip(d_kwargs, ctx.static_kwargs_leaves)]
    kwargs_dict = dict(jax.tree_util.tree_unflatten(ctx.kwargs_treedef, kwargs_leaves))
    return args_tuple, kwargs_dict

  mb0_consts = (tuple(mb0_args_leaves), tuple(mb0_kwargs_leaves))
  mb1_consts = (tuple(mb1_args_leaves), tuple(mb1_kwargs_leaves))

  def _merge_layer(layer_weights, layer_state):
    w_clean, s_clean = maxtext_utils_nnx.nnx_remove_scan_axis((layer_weights, layer_state), ctx.metadata_axis_name)
    if ctx.metadata_axis_name != "layers":
      w_clean, s_clean = maxtext_utils_nnx.nnx_remove_scan_axis((w_clean, s_clean), "layers")
    if "local_layers" not in (ctx.metadata_axis_name, "layers"):
      w_clean, s_clean = maxtext_utils_nnx.nnx_remove_scan_axis((w_clean, s_clean), "local_layers")
    return nnx.merge(graphdef, w_clean, s_clean)

  auto = ctx.auto

  def _call_layer(layer, x, d_args, d_kwargs):
    args_tuple, kwargs_dict = _reconstruct_call_args(d_args, d_kwargs)
    return layer(x, *args_tuple, **kwargs_dict)

  def attn_route_pure(x, layer_weights, layer_state, d_args, d_kwargs):
    return auto.attn_route(_merge_layer, _call_layer, x, layer_weights, layer_state, d_args, d_kwargs)

  def dispatch_pure(moe_in, route_in, layer_state, template_w, route_res=None):
    layer = _merge_layer(template_w, layer_state)
    moe_m = auto.moe(layer)
    if ctx.te_moe:
      if route_res is not None:
        return moe_m.batch_split_dispatch(moe_in, route_in, precomputed_meta=route_res)
      return moe_m.batch_split_dispatch(moe_in, route_in)
    if route_res is not None:
      return moe_m.batch_split_dispatch(
          moe_in, route_in, precomputed_meta=route_res[1], precomputed_w_recv=route_res[0], defer_dequant=True
      )
    if ctx.ragged_a2a:
      return moe_m.batch_split_dispatch(moe_in, route_in, defer_dequant=True)
    return moe_m.batch_split_dispatch(moe_in, route_in)

  def dispatch_bwd_pure(moe_in, route_in, g_x_val_ag, g_route_ag_diff, route_ag, layer_state, template_w):
    layer = _merge_layer(template_w, layer_state)
    moe_m = auto.moe(layer)
    if route_ag is not None:
      return moe_m.batch_split_dispatch_bwd(moe_in, route_in, g_x_val_ag, g_route_ag_diff, route_ag=route_ag)
    return moe_m.batch_split_dispatch_bwd(moe_in, route_in, g_x_val_ag, g_route_ag_diff)

  def experts_pure(
      moe_in_ref, x_val_ag, x_scale_ag, route_ag, layer_weights, layer_state, d_args, d_kwargs, return_wgrad_hooks=False
  ):
    _, kwargs_dict = _reconstruct_call_args(d_args, d_kwargs)
    layer = _merge_layer(layer_weights, layer_state)
    dec_tok = kwargs_dict.get("decoder_input_tokens")
    if ctx.te_moe:
      return auto.moe(layer).batch_split_experts(
          moe_in_ref,
          x_val_ag,
          x_scale_ag,
          route_ag,
          input_ids=dec_tok,
          return_wgrad_hooks=return_wgrad_hooks,
          fsdp_weights_prefetched=ctx.use_fsdp_prefetch,
      )
    return auto.moe(layer).batch_split_experts(
        moe_in_ref, x_val_ag, x_scale_ag, route_ag, input_ids=dec_tok, return_wgrad_hooks=return_wgrad_hooks
    )

  def shared_pure(moe_in, layer_weights, layer_state):
    return auto.shared(moe_in, layer_weights, layer_state)

  def combine_pure(y_partial, moe_in_ref, route_ag, layer_state, template_w):
    layer = _merge_layer(template_w, layer_state)
    moe_m = auto.moe(layer)
    if route_ag is not None:
      if ctx.te_moe:
        out_sh = auto.moe_out_sharding()
        if out_sh is not None:
          return moe_m.batch_split_combine(y_partial, moe_in_ref, route_ag=route_ag, out_sharding=out_sh)
        return moe_m.batch_split_combine(y_partial, moe_in_ref, route_ag=route_ag)
      return moe_m.batch_split_combine(y_partial, moe_in_ref, route_ag=route_ag, prequantized=True)
    return moe_m.batch_split_combine(y_partial, moe_in_ref)

  def quantize_combine_pure(y_partial, moe_in_ref, layer_state, template_w):
    if not ctx.ragged_a2a:
      return y_partial
    layer = _merge_layer(template_w, layer_state)
    return batch_split_ragged.quantize_combine_input(auto.moe(layer), y_partial, moe_in_ref)

  def post_combine_pure(mlp_sum, h_skip, layer_state, template_w):
    del layer_state, template_w
    return auto.post_combine(mlp_sum, h_skip)

  def combine_bwd_pure(g_routed, moe_in_ref, route_ag, layer_state, template_w):
    layer = _merge_layer(template_w, layer_state)
    moe_m = auto.moe(layer)
    if route_ag is not None:
      if ctx.te_moe:
        return moe_m.batch_split_combine_bwd(g_routed, moe_in_ref, route_ag=route_ag)
      return moe_m.batch_split_combine_bwd(g_routed, moe_in_ref, route_ag=route_ag, defer_dequant=True)
    return moe_m.batch_split_combine_bwd(g_routed, moe_in_ref, defer_dequant=True)

  def finalize_bias_pure(summed_counts, layer_state, template_w):
    if summed_counts is None:
      return None
    layer = _merge_layer(template_w, layer_state)
    return auto.moe(layer).batch_split_finalize_bias_updates(summed_counts)

  return (
      params,
      state,
      gather_fn,
      rs_fn,
      mb0_consts,
      mb1_consts,
      attn_route_pure,
      dispatch_pure,
      dispatch_bwd_pure,
      experts_pure,
      shared_pure,
      combine_pure,
      post_combine_pure,
      combine_bwd_pure,
      finalize_bias_pure,
      quantize_combine_pure,
  )


def _build_group_bwd_bundle(
    *,
    x_sample,
    w_sample,
    s_sample,
    d_args_sample,
    d_kwargs_sample,
    attn_route_pure,
    dispatch_pure,
    dispatch_bwd_pure,
    experts_pure,
    shared_pure,
    post_combine_pure,
    combine_bwd_pure,
    finalize_bias_pure,
    remat_policy: Any = None,
    prevent_cse: bool = True,
    ragged_a2a: bool = False,
    quantize_combine_pure: Callable | None = None,
    te_moe: bool = False,
) -> tuple[_InhomogeneousBwdBundle, tuple, Any]:
  """Probes shapes via `jax.eval_shape` and captures all backward jaxprs for one group."""
  use_route_res = ragged_a2a or te_moe
  exp_preserve_names = batch_split._TE_MOE_PRESERVE_CHECKPOINT_NAMES if te_moe else frozenset()

  def _probe_fwd(x_, w_, s_, da_, dk_):
    hs, m_in, r_in, s_lb = attn_route_pure(x_, w_, s_, da_, dk_)
    xv, xs, r_ag = dispatch_pure(m_in, r_in, s_, w_)
    y_p, e_lb, cnt = experts_pure(m_in, xv, xs, r_ag, w_, s_, da_, dk_)
    sh = shared_pure(m_in, w_, s_)
    bias = finalize_bias_pure(batch_split._split_experts_aux(cnt)[0], s_, w_)
    return hs, m_in, r_in, s_lb, xv, xs, r_ag, y_p, e_lb, sh, bias

  (
      h_skip_sample,
      moe_in_sample,
      route_in_sample,
      seq_lb_sample,
      x_val_ag_sample,
      x_scale_ag_sample,
      route_ag_sample,
      y_part_sample,
      exp_lb_sample,
      shared_sample,
      bias_sample,
  ) = jax.eval_shape(_probe_fwd, x_sample, w_sample, s_sample, d_args_sample, d_kwargs_sample)

  w_leaves_all, w_treedef = jax.tree_util.tree_flatten(w_sample)
  s_leaves_all, s_treedef = jax.tree_util.tree_flatten(s_sample)
  n_w = len(w_leaves_all)

  route_in_diff, route_in_nondiff, route_in_mask, route_in_treedef = batch_split._split_inexact(route_in_sample)
  route_ag_diff, route_ag_nondiff, route_ag_mask, route_ag_treedef = batch_split._split_inexact(route_ag_sample)
  has_seq_lb = seq_lb_sample is not None
  has_exp_lb = exp_lb_sample is not None
  has_x_scale = x_scale_ag_sample is not None
  has_bias = bias_sample is not None

  # 1. Discover weight subsets read by each sub-function.
  def _attn_probe(x, w_l, s_l, da, dk):
    w_t = jax.tree_util.tree_unflatten(w_treedef, w_l)
    s_t = jax.tree_util.tree_unflatten(s_treedef, s_l)
    return attn_route_pure(x, w_t, s_t, da, dk)

  attn_probe_jaxpr = jax.make_jaxpr(_attn_probe)(x_sample, w_leaves_all, s_leaves_all, d_args_sample, d_kwargs_sample)
  n_x = len(jax.tree_util.tree_leaves(x_sample))  # the carry can be a pytree (e.g. a dict decoder state)
  attn_w_indices = batch_split._used_var_indices(attn_probe_jaxpr, slice(n_x, n_x + n_w))

  def _exp_probe(m_ref, xv, xs, r_diff, r_nd, w_l, s_l, da, dk):
    w_t = jax.tree_util.tree_unflatten(w_treedef, w_l)
    s_t = jax.tree_util.tree_unflatten(s_treedef, s_l)
    r_ag = batch_split._merge_inexact(r_diff, r_nd, route_ag_mask, route_ag_treedef)
    y_p, e_lb, _ = experts_pure(m_ref, xv, xs, r_ag, w_t, s_t, da, dk)
    return (y_p, e_lb) if has_exp_lb else (y_p,)

  exp_probe_prefix = 1 + 1 + (1 if has_x_scale else 0) + len(route_ag_diff) + len(route_ag_nondiff)
  exp_probe_jaxpr = jax.make_jaxpr(_exp_probe)(
      moe_in_sample,
      x_val_ag_sample,
      x_scale_ag_sample,
      route_ag_diff,
      route_ag_nondiff,
      w_leaves_all,
      s_leaves_all,
      d_args_sample,
      d_kwargs_sample,
  )
  exp_w_indices = batch_split._used_var_indices(exp_probe_jaxpr, slice(exp_probe_prefix, exp_probe_prefix + n_w))

  def _shared_probe(m_in, w_l, s_l):
    w_t = jax.tree_util.tree_unflatten(w_treedef, w_l)
    s_t = jax.tree_util.tree_unflatten(s_treedef, s_l)
    return shared_pure(m_in, w_t, s_t)

  shared_probe_jaxpr = jax.make_jaxpr(_shared_probe)(moe_in_sample, w_leaves_all, s_leaves_all)
  shared_w_indices = batch_split._used_var_indices(shared_probe_jaxpr, slice(1, 1 + n_w))

  def _substitute_weights(w_sub, indices):
    merged = list(w_leaves_all)
    for idx, val in zip(indices, w_sub):
      merged[idx] = val
    return jax.tree_util.tree_unflatten(w_treedef, merged)

  # 2. Trace weight-free post_combine_bwd and discover minimal saved context (`post_ctx_indices`).
  # `mlp_sum = routed + shared` promotes like jnp: e.g. Qwen3-Next with `float32_weight_sum` keeps the gated shared
  # expert in float32 so the sum is rounded to `dtype` once (in its post-combine region), as in `__call__`.
  mlp_sum_dtype = jnp.result_type(moe_in_sample.dtype, shared_probe_jaxpr.out_avals[0].dtype)
  mlp_sum_sample = jax.ShapeDtypeStruct(
      moe_in_sample.shape, mlp_sum_dtype, sharding=getattr(jax.typeof(moe_in_sample), "sharding", None)
  )
  x_in_diff, x_in_nondiff, x_in_mask, x_in_treedef = batch_split._split_inexact(x_sample)
  hs_diff, hs_nondiff, hs_mask, hs_treedef = batch_split._split_inexact(h_skip_sample)
  x_out_sample = jax.eval_shape(post_combine_pure, mlp_sum_sample, h_skip_sample, s_sample, w_sample)
  x_out_diff, _, x_out_mask, x_out_treedef = batch_split._split_inexact(x_out_sample)
  x_out_diff_sds = tuple(
      jax.ShapeDtypeStruct(t.shape, t.dtype, sharding=getattr(jax.typeof(t), "sharding", None)) for t in x_out_diff
  )

  def _post_bwd_probe(mlp_sum, hs_d, hs_nd, s_l, g_x_d):
    s_t = jax.tree_util.tree_unflatten(s_treedef, s_l)
    w_t = jax.tree_util.tree_unflatten(w_treedef, w_leaves_all)

    def _inner(ms_, hsd_):
      hs_t = batch_split._merge_inexact(hsd_, hs_nd, hs_mask, hs_treedef)
      y_out = post_combine_pure(ms_, hs_t, s_t, w_t)
      y_d, _, _, _ = batch_split._split_inexact(y_out)
      return y_d

    _, vjp_fn = jax.vjp(_inner, mlp_sum, hs_d)
    g_ms, g_hsd = batch_split._without_qwix_interception(vjp_fn)(g_x_d)
    return (g_ms, *g_hsd)

  n_hs_d = len(hs_diff)
  all_post_samples = (mlp_sum_sample, *hs_diff, *hs_nondiff)
  post_probe_jaxpr = jax.make_jaxpr(_post_bwd_probe)(mlp_sum_sample, hs_diff, hs_nondiff, s_leaves_all, x_out_diff_sds)
  post_ctx_indices = batch_split._used_var_indices(post_probe_jaxpr, slice(0, len(all_post_samples)))
  post_ctx_sample = tuple(all_post_samples[idx] for idx in post_ctx_indices)

  def _post_bwd_fn(post_ctx_sub, s_l, g_x_d):
    cands = [jnp.zeros(c.shape, c.dtype, out_sharding=getattr(c, "sharding", None)) for c in all_post_samples]
    for idx, val in zip(post_ctx_indices, post_ctx_sub):
      cands[idx] = val
    return _post_bwd_probe(cands[0], tuple(cands[1 : 1 + n_hs_d]), tuple(cands[1 + n_hs_d :]), s_l, g_x_d)

  post_combine_bwd_jaxpr = jax.make_jaxpr(_post_bwd_fn)(post_ctx_sample, s_leaves_all, x_out_diff_sds)
  g_mlp_sum_sds = batch_split._aval_to_sds(post_combine_bwd_jaxpr.out_avals[0])
  g_hs_diff_sds = tuple(batch_split._aval_to_sds(a) for a in post_combine_bwd_jaxpr.out_avals[1:])

  # 3. Trace combine_bwd_jaxpr: (g_routed, moe_in_ref[, route_ag_leaves], s_leaves) -> g_y_partial or (qval, scale)
  route_ag_leaves_sample = tuple(jax.tree_util.tree_leaves(route_ag_sample)) if use_route_res else ()

  def _combine_bwd_fn(g_routed, m_ref, r_ag_leaves, s_l):
    s_t = jax.tree_util.tree_unflatten(s_treedef, s_l)
    w_t = jax.tree_util.tree_unflatten(w_treedef, w_leaves_all)
    r_ag = jax.tree_util.tree_unflatten(route_ag_treedef, r_ag_leaves) if use_route_res else None
    return combine_bwd_pure(g_routed, m_ref, r_ag, s_t, w_t)

  # The routed output (and its cotangent) has `moe_in`'s dtype; the mlp_sum cotangent is cast back to it.
  g_routed_sds = jax.ShapeDtypeStruct(
      g_mlp_sum_sds.shape, moe_in_sample.dtype, sharding=getattr(g_mlp_sum_sds, "sharding", None)
  )
  if use_route_res:
    combine_bwd_jaxpr = jax.make_jaxpr(_combine_bwd_fn)(g_routed_sds, moe_in_sample, route_ag_leaves_sample, s_leaves_all)
  else:
    combine_bwd_jaxpr = jax.make_jaxpr(lambda g_routed, m_ref, s_l: _combine_bwd_fn(g_routed, m_ref, (), s_l))(
        g_routed_sds, moe_in_sample, s_leaves_all
    )
  has_deferred_combine_bwd = len(combine_bwd_jaxpr.out_avals) == 2
  if has_deferred_combine_bwd:
    qval_sds = batch_split._aval_to_sds(combine_bwd_jaxpr.out_avals[0])
    g_y_part_sds = jax.ShapeDtypeStruct(qval_sds.shape, y_part_sample.dtype, sharding=getattr(qval_sds, "sharding", None))
  else:
    g_y_part_sds = batch_split._aval_to_sds(combine_bwd_jaxpr.out_avals[0])

  # 4. Trace experts_subfn under `remat_policy`.
  w_exp_sample = tuple(w_leaves_all[i] for i in exp_w_indices)
  g_exp_lb_sds = batch_split._to_sds(exp_lb_sample) if has_exp_lb else None

  def _exp_diff_and_aux(d_args, o_args):
    if has_x_scale:
      xv_, xs_, rd_, ws_ = d_args
    else:
      xv_, rd_, ws_ = d_args
      xs_ = None
    m_ref_, r_nd_, s_l_, da_, dk_ = o_args
    w_t = _substitute_weights(ws_, exp_w_indices)
    s_t = jax.tree_util.tree_unflatten(s_treedef, s_l_)
    r_ag = batch_split._merge_inexact(rd_, r_nd_, route_ag_mask, route_ag_treedef)
    y_p, e_lb, cnt = experts_pure(m_ref_, xv_, xs_, r_ag, w_t, s_t, da_, dk_)
    d_outs = (y_p, e_lb) if has_exp_lb else (y_p,)
    return d_outs, cnt

  exp_diff_samples = (
      (x_val_ag_sample, x_scale_ag_sample, route_ag_diff, w_exp_sample)
      if has_x_scale
      else (x_val_ag_sample, route_ag_diff, w_exp_sample)
  )
  exp_other_samples = (moe_in_sample, route_ag_nondiff, s_leaves_all, d_args_sample, d_kwargs_sample)
  exp_cot_samples = (g_y_part_sds, g_exp_lb_sds) if has_exp_lb else (g_y_part_sds,)
  experts_subfn = batch_split._trace_remat_subfn(
      _exp_diff_and_aux,
      exp_diff_samples,
      exp_other_samples,
      exp_cot_samples,
      remat_policy=remat_policy,
      prevent_cse=prevent_cse,
      preserve_named_inputs=exp_preserve_names,
  )

  exp_bwd_out_sds = jax.tree_util.tree_unflatten(
      experts_subfn.bwd_out_treedef, [batch_split._aval_to_sds(a) for a in experts_subfn.bwd_jaxpr.out_avals]
  )
  if has_x_scale:
    g_x_val_ag_sds, _, g_route_ag_diff_sds, exp_bwd_dw_sds = exp_bwd_out_sds
  else:
    g_x_val_ag_sds, g_route_ag_diff_sds, exp_bwd_dw_sds = exp_bwd_out_sds

  # 4b. Optional in-place expert wgrad accumulation (`tgmm_v2` `partial_sum` via `return_wgrad_hooks`).
  probe_box: dict[str, tuple[int, ...]] = {"sub_indices": ()}

  def _probe_acc_hooks(m_ref, xv, xs, r_diff, r_nd, w_sub, s_l, da, dk):
    s_t = jax.tree_util.tree_unflatten(s_treedef, s_l)
    w_t = _substitute_weights(w_sub, exp_w_indices)
    r_ag = batch_split._merge_inexact(r_diff, r_nd, route_ag_mask, route_ag_treedef)
    _, _, _, hooks = experts_pure(m_ref, xv, xs, r_ag, w_t, s_t, da, dk, return_wgrad_hooks=True)
    if not hooks:
      return ()
    id_to_sub_idx = {id(t): idx for idx, t in enumerate(w_sub)}
    sub_indices = []
    seen = set()
    for param_tracer, hook in hooks:
      sub_idx = id_to_sub_idx.get(id(param_tracer))
      if sub_idx is None or sub_idx in seen:
        return ()
      target_sds = exp_bwd_dw_sds[sub_idx]
      if not batch_split._hook_matches_cotangent(hook, target_sds):
        return ()
      seen.add(sub_idx)
      sub_indices.append(sub_idx)
    probe_box["sub_indices"] = tuple(sub_indices)
    return ()

  if not te_moe:
    jax.eval_shape(
        _probe_acc_hooks,
        moe_in_sample,
        x_val_ag_sample,
        x_scale_ag_sample,
        route_ag_diff,
        route_ag_nondiff,
        w_exp_sample,
        s_leaves_all,
        d_args_sample,
        d_kwargs_sample,
    )
  exp_accum_sub_indices = probe_box["sub_indices"]
  experts_acc_subfn = None
  if exp_accum_sub_indices:
    dw_accum_sds = tuple(exp_bwd_dw_sds[j] for j in exp_accum_sub_indices)

    def _exp_acc_diff_and_aux(d_args, o_args):
      if has_x_scale:
        xv_, xs_, rd_, ws_ = d_args
      else:
        xv_, rd_, ws_ = d_args
        xs_ = None
      m_ref_, r_nd_, s_l_, da_, dk_ = o_args
      w_t = _substitute_weights(ws_, exp_w_indices)
      s_t = jax.tree_util.tree_unflatten(s_treedef, s_l_)
      r_ag = batch_split._merge_inexact(rd_, r_nd_, route_ag_mask, route_ag_treedef)
      y_p, e_lb, cnt, hooks = experts_pure(m_ref_, xv_, xs_, r_ag, w_t, s_t, da_, dk_, return_wgrad_hooks=True)
      hook_vals = tuple(h for _, h in hooks)
      d_outs = (y_p, e_lb, hook_vals) if has_exp_lb else (y_p, hook_vals)
      return d_outs, cnt

    exp_acc_cot_samples = (g_y_part_sds, g_exp_lb_sds, dw_accum_sds) if has_exp_lb else (g_y_part_sds, dw_accum_sds)
    experts_acc_subfn = batch_split._trace_remat_subfn(
        _exp_acc_diff_and_aux,
        exp_diff_samples,
        exp_other_samples,
        exp_acc_cot_samples,
        remat_policy=remat_policy,
        prevent_cse=prevent_cse,
        fwd_keep_diff_count=2 if has_exp_lb else 1,
    )

  # 5. Trace dispatch_fwd_jaxpr & dispatch_bwd_jaxpr
  if use_route_res:
    route_res_sample = batch_split._extract_route_residual(route_ag_sample, te_moe=te_moe)
    route_res_leaves_sample, route_res_treedef = jax.tree_util.tree_flatten(route_res_sample)
    route_ag_sds = jax.tree.map(batch_split._to_sds, route_ag_sample)

    def _dispatch_fwd_ragged_fn(m_in, r_diff, r_nd, r_res_leaves, s_l):
      s_t = jax.tree_util.tree_unflatten(s_treedef, s_l)
      w_t = jax.tree_util.tree_unflatten(w_treedef, w_leaves_all)
      r_in = batch_split._merge_inexact(r_diff, r_nd, route_in_mask, route_in_treedef)
      r_res = jax.tree_util.tree_unflatten(route_res_treedef, r_res_leaves)
      xv, xs, r_ag = dispatch_pure(m_in, r_in, s_t, w_t, route_res=r_res)
      r_ag_d, r_ag_nd, _, _ = batch_split._split_inexact(r_ag)
      return (xv, xs, r_ag_d), r_ag_nd

    dispatch_fwd_jaxpr = jax.make_jaxpr(_dispatch_fwd_ragged_fn)(
        moe_in_sample, route_in_diff, route_in_nondiff, route_res_leaves_sample, s_leaves_all
    )
  else:
    route_res_treedef = None
    route_ag_sds = None

    def _dispatch_fwd_fn(m_in, r_diff, r_nd, s_l):
      s_t = jax.tree_util.tree_unflatten(s_treedef, s_l)
      w_t = jax.tree_util.tree_unflatten(w_treedef, w_leaves_all)
      r_in = batch_split._merge_inexact(r_diff, r_nd, route_in_mask, route_in_treedef)
      xv, xs, r_ag = dispatch_pure(m_in, r_in, s_t, w_t)
      r_ag_d, r_ag_nd, _, _ = batch_split._split_inexact(r_ag)
      return (xv, xs, r_ag_d), r_ag_nd

    dispatch_fwd_jaxpr = jax.make_jaxpr(_dispatch_fwd_fn)(moe_in_sample, route_in_diff, route_in_nondiff, s_leaves_all)
  skip_dispatch_remat = batch_split._should_skip_dispatch_remat(
      ragged_a2a=ragged_a2a,
      has_x_scale=has_x_scale,
      x_val_ag_sample=x_val_ag_sample,
      x_scale_ag_sample=x_scale_ag_sample,
      experts_subfn=experts_subfn,
      experts_acc_subfn=experts_acc_subfn,
      te_moe=te_moe,
  )
  x_val_ag_sds = batch_split._to_sds(x_val_ag_sample) if skip_dispatch_remat else None
  x_scale_ag_sds = batch_split._to_sds(x_scale_ag_sample) if (skip_dispatch_remat and has_x_scale) else None

  def _dispatch_bwd_fn(m_in, r_diff, r_nd, g_xv, g_rag_d, r_ag_leaves, s_l):
    s_t = jax.tree_util.tree_unflatten(s_treedef, s_l)
    w_t = jax.tree_util.tree_unflatten(w_treedef, w_leaves_all)
    r_in = batch_split._merge_inexact(r_diff, r_nd, route_in_mask, route_in_treedef)
    r_ag = jax.tree_util.tree_unflatten(route_ag_treedef, r_ag_leaves) if use_route_res else None
    return dispatch_bwd_pure(m_in, r_in, g_xv, g_rag_d, r_ag, s_t, w_t)

  if use_route_res:
    dispatch_bwd_jaxpr = jax.make_jaxpr(_dispatch_bwd_fn)(
        moe_in_sample,
        route_in_diff,
        route_in_nondiff,
        g_x_val_ag_sds,
        g_route_ag_diff_sds,
        route_ag_leaves_sample,
        s_leaves_all,
    )
  else:
    dispatch_bwd_jaxpr = jax.make_jaxpr(
        lambda m_in, r_diff, r_nd, g_xv, g_rag_d, s_l: _dispatch_bwd_fn(m_in, r_diff, r_nd, g_xv, g_rag_d, (), s_l)
    )(moe_in_sample, route_in_diff, route_in_nondiff, g_x_val_ag_sds, g_route_ag_diff_sds, s_leaves_all)
  g_moe_in_sds = batch_split._to_sds(moe_in_sample)  # In `moe_in`'s own sharding (see `batch_split._like_sharding`).
  g_route_in_diff_sds = tuple(batch_split._aval_to_sds(a) for a in dispatch_bwd_jaxpr.out_avals[1:])

  # 6. Trace shared_subfn under `remat_policy`.
  w_shared_sample = tuple(w_leaves_all[i] for i in shared_w_indices)

  def _shared_diff_and_aux(d_args, o_args):
    m_, ws_ = d_args
    (s_l_,) = o_args
    w_t = _substitute_weights(ws_, shared_w_indices)
    s_t = jax.tree_util.tree_unflatten(s_treedef, s_l_)
    return shared_pure(m_, w_t, s_t), ()

  shared_subfn = batch_split._trace_remat_subfn(
      _shared_diff_and_aux,
      (moe_in_sample, w_shared_sample),
      (s_leaves_all,),
      g_mlp_sum_sds,
      remat_policy=remat_policy,
      prevent_cse=prevent_cse,
  )

  # 7. Trace attn_route_subfn under `remat_policy`.
  w_attn_sample = tuple(w_leaves_all[i] for i in attn_w_indices)
  g_seq_lb_sds = batch_split._to_sds(seq_lb_sample) if has_seq_lb else None

  def _attn_diff_and_aux(d_args, o_args):
    x_d_, ws_ = d_args
    x_nd_, s_l_, da_, dk_ = o_args
    x_ = batch_split._merge_inexact(x_d_, x_nd_, x_in_mask, x_in_treedef)
    w_t = _substitute_weights(ws_, attn_w_indices)
    s_t = jax.tree_util.tree_unflatten(s_treedef, s_l_)
    hs, m_in, r_in, s_lb = attn_route_pure(x_, w_t, s_t, da_, dk_)
    hs_d, hs_nd, _, _ = batch_split._split_inexact(hs)
    r_d, r_nd, _, _ = batch_split._split_inexact(r_in)
    d_outs = (hs_d, m_in, r_d, s_lb) if has_seq_lb else (hs_d, m_in, r_d)
    return d_outs, (hs_nd, r_nd)

  attn_cot_samples = (
      (g_hs_diff_sds, g_moe_in_sds, g_route_in_diff_sds, g_seq_lb_sds)
      if has_seq_lb
      else (g_hs_diff_sds, g_moe_in_sds, g_route_in_diff_sds)
  )
  attn_route_subfn = batch_split._trace_remat_subfn(
      _attn_diff_and_aux,
      (x_in_diff, w_attn_sample),
      (x_in_nondiff, s_leaves_all, d_args_sample, d_kwargs_sample),
      attn_cot_samples,
      remat_policy=remat_policy,
      prevent_cse=prevent_cse,
  )

  bundle = _InhomogeneousBwdBundle(
      attn_w_indices=attn_w_indices,
      exp_w_indices=exp_w_indices,
      exp_accum_sub_indices=exp_accum_sub_indices,
      shared_w_indices=shared_w_indices,
      post_ctx_indices=post_ctx_indices,
      x_in_mask=x_in_mask,
      x_in_treedef=x_in_treedef,
      x_out_mask=x_out_mask,
      x_out_treedef=x_out_treedef,
      x_out_diff_sds=x_out_diff_sds,
      hs_mask=hs_mask,
      hs_treedef=hs_treedef,
      route_in_mask=route_in_mask,
      route_in_treedef=route_in_treedef,
      route_ag_mask=route_ag_mask,
      route_ag_treedef=route_ag_treedef,
      has_seq_lb=has_seq_lb,
      has_exp_lb=has_exp_lb,
      has_x_scale=has_x_scale,
      has_bias=has_bias,
      has_deferred_combine_bwd=has_deferred_combine_bwd,
      attn_route_subfn=attn_route_subfn,
      experts_subfn=experts_subfn,
      experts_acc_subfn=experts_acc_subfn,
      shared_subfn=shared_subfn,
      dispatch_fwd=dispatch_fwd_jaxpr,
      dispatch_bwd=dispatch_bwd_jaxpr,
      combine_bwd=combine_bwd_jaxpr,
      post_combine_bwd=post_combine_bwd_jaxpr,
      route_res_treedef=route_res_treedef,
      route_ag_sds=route_ag_sds,
      skip_dispatch_remat=skip_dispatch_remat,
      x_val_ag_sds=x_val_ag_sds,
      x_scale_ag_sds=x_scale_ag_sds,
  )
  y_part_carry_sample = (
      jax.eval_shape(quantize_combine_pure, y_part_sample, moe_in_sample, s_sample, w_sample)
      if ragged_a2a and quantize_combine_pure is not None
      else y_part_sample
  )
  sample_sds = (y_part_carry_sample, shared_sample, h_skip_sample, route_ag_sample if use_route_res else None)
  return bundle, sample_sds, x_out_sample


def _select_post_ctx(indices: tuple[int, ...], mlp_sum, h_skip) -> tuple:
  if not indices:
    return ()
  hs_d, hs_nd, _, _ = batch_split._split_inexact(h_skip)
  cands = (mlp_sum, *hs_d, *hs_nd)
  return tuple(cands[idx] for idx in indices)


def _project_block_carry(y, project_keys: tuple[str, ...] | None):
  if project_keys is None:
    return y
  return {k: y[k] for k in project_keys}


def _build_unproject_cotangent(last_bundle: _InhomogeneousBwdBundle, project_keys: tuple[str, ...] | None):
  """Builds the transpose of `_project_block_carry` over inexact (diff) leaves of `last_bundle`'s output."""
  if project_keys is None:
    return lambda g: g
  n_all = len(last_bundle.x_out_mask)
  diff_pos = [None] * n_all
  d_i = 0
  for idx, is_d in enumerate(last_bundle.x_out_mask):
    if is_d:
      diff_pos[idx] = d_i
      d_i += 1
  full_struct = jax.tree_util.tree_unflatten(last_bundle.x_out_treedef, diff_pos)
  proj_struct = {k: full_struct[k] for k in project_keys}
  proj_diff_positions = [p for p in jax.tree_util.tree_leaves(proj_struct) if p is not None]
  pos_to_proj = {full_p: proj_i for proj_i, full_p in enumerate(proj_diff_positions)}
  out_sds = last_bundle.x_out_diff_sds

  def _unproject(g_proj_diff):
    return tuple(
        g_proj_diff[pos_to_proj[k]]
        if k in pos_to_proj
        else jnp.zeros(sds.shape, sds.dtype, out_sharding=getattr(sds, "sharding", None))
        for k, sds in enumerate(out_sds)
    )

  return _unproject


@functools.partial(jax.custom_vjp, nondiff_argnums=(0, 9, 10, 11, 12, 13))
def _custom_vjp_nested_batch_split(
    graphdefs,
    x0_in,
    x1_in,
    params_leaves,
    state_leaves,
    mb0_args_leaves,
    mb0_kwargs_leaves,
    mb1_args_leaves,
    mb1_kwargs_leaves,
    length,
    ctxs,
    sizes,
    bwd_cache,
    block_project_keys=None,
):
  """Runs `length` scanned inhomogeneous blocks with Option B batch-split + FSDP prefetch."""
  out, _ = _custom_vjp_nested_batch_split_fwd(
      graphdefs,
      x0_in,
      x1_in,
      params_leaves,
      state_leaves,
      mb0_args_leaves,
      mb0_kwargs_leaves,
      mb1_args_leaves,
      mb1_kwargs_leaves,
      length,
      ctxs,
      sizes,
      bwd_cache,
      block_project_keys,
  )
  return out


def _custom_vjp_nested_batch_split_fwd(
    graphdefs,
    x0_in,
    x1_in,
    params_leaves,
    state_leaves,
    mb0_args_leaves,
    mb0_kwargs_leaves,
    mb1_args_leaves,
    mb1_kwargs_leaves,
    length,
    ctxs,
    sizes,
    bwd_cache: Callable,
    block_project_keys=None,
):
  """Forward pass: nested `[entry: 0] -> [mid: 1..n-2] -> [exit: n-1]` per-sublayer Option B schedule."""
  num_groups = len(graphdefs)
  offload_res = bool(ctxs and ctxs[0].offload_layer_inputs)
  setups = [
      _setup_one_group(g, p, s, mb0_args_leaves, mb0_kwargs_leaves, mb1_args_leaves, mb1_kwargs_leaves, ctx)
      for g, p, s, ctx in zip(graphdefs, params_leaves, state_leaves, ctxs)
  ]
  (
      params,
      state,
      gather,
      _,
      mb0_consts_list,
      mb1_consts_list,
      attn_route_pures,
      dispatch_pures,
      dispatch_bwd_pures,
      experts_pures,
      shared_pures,
      combine_pures,
      post_combine_pures,
      combine_bwd_pures,
      finalize_bias_pures,
      quantize_combine_pures,
  ) = zip(*setups)

  mb0_da, mb0_dk = mb0_consts_list[0]
  mb1_da, mb1_dk = mb1_consts_list[0]
  lb_weights_fn = ctxs[0].lb_weights_fn
  lb_weights = None if lb_weights_fn is None else lb_weights_fn(mb0_da, mb0_dk, mb1_da, mb1_dk)
  w_templates = [fsdp_prefetch._slice_at(fsdp_prefetch._slice_at(p, 0), 0) for p in params]
  s_templates = [fsdp_prefetch._slice_at(fsdp_prefetch._slice_at(s, 0), 0) for s in state]

  # Capture per-group backward jaxprs up front (while Qwix/qpl interceptors are active) and get initial carry shapes.
  bundles = []
  sample_sds_per_group = []
  x_in_samples = []
  cur_x_sample = x0_in
  for i in range(num_groups):
    x_in_samples.append(cur_x_sample)
    w_sample_i = gather[i](w_templates[i])
    b_i, sds_i, cur_x_sample = _build_group_bwd_bundle(
        x_sample=cur_x_sample,
        w_sample=w_sample_i,
        s_sample=s_templates[i],
        d_args_sample=mb0_da,
        d_kwargs_sample=mb0_dk,
        attn_route_pure=attn_route_pures[i],
        dispatch_pure=dispatch_pures[i],
        dispatch_bwd_pure=dispatch_bwd_pures[i],
        experts_pure=experts_pures[i],
        shared_pure=shared_pures[i],
        post_combine_pure=post_combine_pures[i],
        combine_bwd_pure=combine_bwd_pures[i],
        finalize_bias_pure=finalize_bias_pures[i],
        remat_policy=ctxs[i].remat_policy,
        prevent_cse=ctxs[i].prevent_cse,
        ragged_a2a=ctxs[i].ragged_a2a,
        quantize_combine_pure=quantize_combine_pures[i],
        te_moe=ctxs[i].te_moe,
    )
    bundles.append(b_i)
    sample_sds_per_group.append(sds_i)
  bwd_cache(lambda: tuple(bundles))

  def _zeros_from_sds(tree):
    return jax.tree.map(lambda s: jnp.zeros(s.shape, s.dtype, out_sharding=getattr(s, "sharding", None)), tree)

  yp1_init, sh1_init, hs1_init, rag1_init = _zeros_from_sds(sample_sds_per_group[-1])

  def _fwd_attn_route(i: int, x_k, w_k, w_leaves, s_k, da, dk):
    b_i = bundles[i]
    if b_i.attn_route_subfn.has_saved:
      w_sub = tuple(w_leaves[idx] for idx in b_i.attn_w_indices)
      s_l = jax.tree_util.tree_leaves(s_k)
      x_d, x_nd, _, _ = batch_split._split_inexact(x_k)
      d_outs, (hs_nd, r_nd), saved = batch_split._eval_remat_fwd(b_i.attn_route_subfn, (x_d, w_sub), (x_nd, s_l, da, dk))
      hs_d, m_in, r_d = d_outs[:3]
      s_lb = d_outs[3] if b_i.has_seq_lb else None
      hs = batch_split._merge_inexact(hs_d, hs_nd, b_i.hs_mask, b_i.hs_treedef)
      r_in = batch_split._merge_inexact(r_d, r_nd, b_i.route_in_mask, b_i.route_in_treedef)
      return hs, m_in, r_in, s_lb, saved
    hs, m_in, r_in, s_lb = attn_route_pures[i](x_k, w_k, s_k, da, dk)
    return hs, m_in, r_in, s_lb, ()

  def _fwd_experts(i: int, subfn: batch_split._RematSubfn, m_in, xv, xs, r_ag, w_k, w_leaves, s_k, da, dk):
    b_i = bundles[i]
    if subfn.has_saved:
      w_sub = tuple(w_leaves[idx] for idx in b_i.exp_w_indices)
      s_l = jax.tree_util.tree_leaves(s_k)
      r_d, r_nd, _, _ = batch_split._split_inexact(r_ag)
      d_args = (xv, xs, r_d, w_sub) if b_i.has_x_scale else (xv, r_d, w_sub)
      o_args = (m_in, r_nd, s_l, da, dk)
      d_outs, cnt, saved = batch_split._eval_remat_fwd(subfn, d_args, o_args)
      # Pre-quantize before `_phase_barrier` so fixed-scale combine fuses into unpermute while VJP stays unquantized.
      y_part = quantize_combine_pures[i](d_outs[0], m_in, s_k, w_templates[i])
      e_lb = d_outs[1] if b_i.has_exp_lb else None
      return y_part, e_lb, cnt, saved
    y_part, e_lb, cnt = experts_pures[i](m_in, xv, xs, r_ag, w_k, s_k, da, dk)
    return quantize_combine_pures[i](y_part, m_in, s_k, w_templates[i]), e_lb, cnt, ()

  def _fwd_shared(i: int, m_in, w_k, w_leaves, s_k):
    b_i = bundles[i]
    if b_i.shared_subfn.has_saved:
      w_sub = tuple(w_leaves[idx] for idx in b_i.shared_w_indices)
      s_l = jax.tree_util.tree_leaves(s_k)
      sh_out, _, saved = batch_split._eval_remat_fwd(b_i.shared_subfn, (m_in, w_sub), (s_l,))
      return sh_out, saved
    return shared_pures[i](m_in, w_k, s_k), ()

  def _run_fwd_sublayer(
      i: int,
      i_prev: int,
      x0_k,
      yp1_prev,
      sh1_prev,
      hs1_prev,
      rag1_prev,
      w_k,
      s_k,
      is_first=None,
      project_x0: bool = False,
      project_x1: bool = False,
  ):
    with jax.named_scope(batch_split.BATCH_SPLIT_HLO_MARKER), jax.named_scope(f"batch_split_inhom_fwd_g{i}"):
      b_i = bundles[i]
      use_route_res = batch_split._uses_route_res(ctxs[i])
      exp_mb0_subfn = b_i.experts_acc_subfn if b_i.experts_acc_subfn is not None else b_i.experts_subfn
      w_leaves = jax.tree_util.tree_leaves(w_k)
      # F1: mb1 combine(prev) [SC0 RS, weight-free] || mb0 attn+route(curr) [TC].
      routed_1_prev = combine_pures[i_prev](yp1_prev, sh1_prev, rag1_prev, s_templates[i_prev], w_templates[i_prev])
      hs0, moe_in_0, route_in_0, seq_lb_0, attn_sv_0 = _fwd_attn_route(i, x0_k, w_k, w_leaves, s_k, mb0_da, mb0_dk)
      routed_1_prev, hs0, moe_in_0_f2, route_in_0_f2 = batch_split._phase_barrier(
          (routed_1_prev, hs0, moe_in_0, route_in_0)
      )
      mlp_sum_1_prev = routed_1_prev + sh1_prev
      x1_combined = post_combine_pures[i_prev](mlp_sum_1_prev, hs1_prev, s_templates[i_prev], w_templates[i_prev])
      if project_x1:
        x1_combined = _project_block_carry(x1_combined, block_project_keys)
      x1_k = (
          jax.tree.map(lambda a, b: jnp.where(is_first, a, b), x1_in, x1_combined)
          if is_first is not None
          else x1_combined
      )
      post_ctx_1_prev = _select_post_ctx(bundles[i_prev].post_ctx_indices, mlp_sum_1_prev, hs1_prev)

      # F2: mb0 dispatch(curr) [SC0 AG] || mb1 attn+route(curr) [TC].
      x_val_0, x_scale_0, route_ag_0 = dispatch_pures[i](moe_in_0_f2, route_in_0_f2, s_k, w_templates[i])
      hs1, moe_in_1, route_in_1, seq_lb_1, attn_sv_1 = _fwd_attn_route(i, x1_k, w_k, w_leaves, s_k, mb1_da, mb1_dk)
      x_val_0, x_scale_0, route_ag_0, hs1, moe_in_1_f3, route_in_1_f3 = batch_split._phase_barrier(
          (x_val_0, x_scale_0, route_ag_0, hs1, moe_in_1, route_in_1)
      )
      # F3: mb1 dispatch(curr) [SC0 AG] || mb0 experts(curr) [TC].
      x_val_1, x_scale_1, route_ag_1 = dispatch_pures[i](moe_in_1_f3, route_in_1_f3, s_k, w_templates[i])
      y_part_0, exp_lb_0, cnt_0, exp_sv_0 = _fwd_experts(
          i, exp_mb0_subfn, moe_in_0_f2, x_val_0, x_scale_0, route_ag_0, w_k, w_leaves, s_k, mb0_da, mb0_dk
      )
      y_part_0, moe_in_0_f4, x_val_1, x_scale_1, route_ag_1, moe_in_1_f4, route_ag_0_f4 = batch_split._phase_barrier(
          (y_part_0, moe_in_0_f2, x_val_1, x_scale_1, route_ag_1, moe_in_1_f3, route_ag_0 if use_route_res else None)
      )
      # F4: mb0 combine(curr) [SC0 RS] + mb0 shared(curr) [TC] || mb1 experts(curr) [TC] + mb1 shared(curr) [TC].
      routed_0 = combine_pures[i](y_part_0, moe_in_0_f4, route_ag_0_f4, s_k, w_templates[i])
      shared_0, sh_sv_0 = _fwd_shared(i, moe_in_0_f4, w_k, w_leaves, s_k)
      y_part_1, exp_lb_1, cnt_1, exp_sv_1 = _fwd_experts(
          i, b_i.experts_subfn, moe_in_1_f4, x_val_1, x_scale_1, route_ag_1, w_k, w_leaves, s_k, mb1_da, mb1_dk
      )
      shared_1, sh_sv_1 = _fwd_shared(i, moe_in_1_f4, w_k, w_leaves, s_k)
      routed_0, shared_0, y_part_1, shared_1, route_ag_1_out = batch_split._phase_barrier(
          (routed_0, shared_0, y_part_1, shared_1, route_ag_1 if use_route_res else None)
      )
      mlp_sum_0 = routed_0 + shared_0
      x0_next = post_combine_pures[i](mlp_sum_0, hs0, s_k, w_templates[i])
      if project_x0:
        x0_next = _project_block_carry(x0_next, block_project_keys)
      post_ctx_0 = _select_post_ctx(b_i.post_ctx_indices, mlp_sum_0, hs0)

      lb_k = batch_split._combine_layer_lb(seq_lb_0, seq_lb_1, exp_lb_0, exp_lb_1, lb_weights)
      summed_cnt_k, ov_k = batch_split.combine_microbatch_aux(cnt_0, cnt_1)
      te_cap_k = batch_split.te_moe_capacity_local(cnt_0, cnt_1) if ctxs[i].te_moe else None
      # The per-sub-layer "bias" slot carries `(routed-bias update, overflow flags, optional TE capacity aux)`.
      bias_k = (finalize_bias_pures[i](summed_cnt_k, s_k, w_templates[i]), ov_k, te_cap_k)
      if use_route_res:
        rag_res_0 = batch_split._extract_route_residual(route_ag_0_f4, te_moe=ctxs[i].te_moe)
        rag_res_1 = batch_split._extract_route_residual(route_ag_1_out, te_moe=ctxs[i].te_moe)
        res_k = (x0_k, x1_k, moe_in_0, route_in_0, moe_in_1, route_in_1, post_ctx_0, rag_res_0, rag_res_1)
      else:
        res_k = (x0_k, x1_k, moe_in_0, route_in_0, moe_in_1, route_in_1, post_ctx_0)
      saved_k = (attn_sv_0, attn_sv_1, exp_sv_0, exp_sv_1, sh_sv_0, sh_sv_1)
      return (x0_next, y_part_1, shared_1, hs1, route_ag_1_out), res_k, post_ctx_1_prev, saved_k, lb_k, bias_k

  def _sample_res_and_pctx_sds(i: int, i_prev: int):
    w_s = gather[i](w_templates[i])
    yp1_p, sh1_p, hs1_p, rag1_p = sample_sds_per_group[i_prev]
    return jax.eval_shape(
        lambda x0_, yp1_, sh1_, hs1_, rag1_: _run_fwd_sublayer(
            i,
            i_prev,
            x0_,
            yp1_,
            sh1_,
            hs1_,
            rag1_,
            w_s,
            s_templates[i],
            None,
            project_x0=(i == num_groups - 1 and sizes[i] == 1),
            project_x1=(i == 0),
        )[1:3],
        x_in_samples[i],
        yp1_p,
        sh1_p,
        hs1_p,
        rag1_p,
    )

  if offload_res:
    res_buf_init = []
    entry_pctx_buf_init = []
    inner_pctx_buf_init = []
    for i in range(num_groups):
      i_prev_boundary = (i - 1) % num_groups
      r_sds, entry_pctx_sds = _sample_res_and_pctx_sds(i, i_prev_boundary)
      res_buf_init.append(batch_split._tree_host_buffer(_zeros_from_sds(r_sds), length * sizes[i]))
      entry_pctx_buf_init.append(batch_split._tree_host_buffer(_zeros_from_sds(entry_pctx_sds), length))
      if sizes[i] >= 2:
        _, inner_pctx_sds = _sample_res_and_pctx_sds(i, i)
        inner_pctx_buf_init.append(
            batch_split._tree_host_buffer(_zeros_from_sds(inner_pctx_sds), length * (sizes[i] - 1))
        )
      else:
        inner_pctx_buf_init.append(None)
    res_buf_init = tuple(res_buf_init)
    entry_pctx_buf_init = tuple(entry_pctx_buf_init)
    inner_pctx_buf_init = tuple(inner_pctx_buf_init)
  else:
    res_buf_init = ()
    entry_pctx_buf_init = ()
    inner_pctx_buf_init = ()

  wps = [g.wp for g in gather]
  params_carried = [wps[i].extract_carried(params[i]) for i in range(num_groups)]

  def body(carry, xs):
    act_carry, w, res_buf, entry_pctx_buf, inner_pctx_buf = carry
    b, b_state, b_params = xs
    b_carried = [wps[i].extract_carried(b_params[i]) for i in range(num_groups)]
    b_local = [wps[i].extract_local(b_params[i]) for i in range(num_groups)]
    res_groups, entry_pctx_groups, inner_pctx_groups, saved_groups, lb_groups, bias_groups = [], [], [], [], [], []
    for i in range(num_groups):
      n = sizes[i]
      i_prev_boundary = (i - 1) % num_groups
      res_buf_i = res_buf[i] if offload_res else None
      entry_pctx_buf_i = entry_pctx_buf[i] if offload_res else None
      inner_pctx_buf_i = inner_pctx_buf[i] if offload_res else None
      if i + 1 < num_groups:
        nxt_first, wp_nxt = fsdp_prefetch._slice_at(b_carried[i + 1], 0), wps[i + 1]
      else:
        nxt_first = fsdp_prefetch._slice_at(_index_at(params_carried[0], (b + 1) % length), 0)
        wp_nxt = wps[0]

      parts_res, parts_inner_pctx, parts_saved, parts_lb, parts_bias = [], [], [], [], []

      def _run_single_trip(
          act_c,
          w_c,
          rbuf_i,
          pbuf_i,
          k_idx: int,
          i_prev_step: int,
          p_next_carried,
          wp_next,
          check_first: bool,
          is_entry: bool,
          i: int = i,
          n: int = n,
      ):
        is_first_flag = (b == 0) if check_first else None
        project_x0 = i == num_groups - 1 and k_idx == n - 1
        project_x1 = check_first

        def single_step(c_in, xs_in):
          wc, rb, pb = c_in
          ac, s_step, p_loc_step, p_nxt = xs_in
          w_nxt = wp_next.gather_carried(p_nxt)
          w_full = wps[i].merge_layer(wc, p_loc_step)
          x0_c, yp1_c, sh1_c, hs1_c, rag1_c = ac
          ac_out, r_step, pctx_step, sv_step, lb_step, bias_step = _run_fwd_sublayer(
              i,
              i_prev_step,
              x0_c,
              yp1_c,
              sh1_c,
              hs1_c,
              rag1_c,
              w_full,
              s_step,
              is_first_flag,
              project_x0=project_x0,
              project_x1=project_x1,
          )
          if offload_res:
            rb = batch_split._tree_host_write(rb, r_step, b * n + k_idx)
            pb_slot = b if is_entry else b * (n - 1) + (k_idx - 1)
            pb = batch_split._tree_host_write(pb, pctx_step, pb_slot)
            return (wc, rb, pb), (ac_out, w_nxt, None, None, sv_step, lb_step, bias_step)
          return (wc, rb, pb), (ac_out, w_nxt, r_step, pctx_step, sv_step, lb_step, bias_step)

        step_xs = fsdp_prefetch._expand0(
            (
                act_c,
                fsdp_prefetch._slice_at(b_state[i], k_idx),
                fsdp_prefetch._slice_at(b_local[i], k_idx),
                p_next_carried,
            )
        )
        (_, rbuf_out, pbuf_out), (act_st, w_nxt_stacked, r_st, pctx_st, sv_st, lb_st, bias_st) = _sublayer_scan(
            single_step, (w_c, rbuf_i, pbuf_i), step_xs
        )
        return (
            fsdp_prefetch._slice_at(act_st, 0),
            fsdp_prefetch._slice_at(w_nxt_stacked, 0),
            rbuf_out,
            pbuf_out,
            r_st,
            pctx_st,
            sv_st,
            lb_st,
            bias_st,
        )

      if n == 1:
        act_carry, w, res_buf_i, entry_pctx_buf_i, r_0, pctx_0, sv_0, lb_0, bias_0 = _run_single_trip(
            act_carry,
            w,
            res_buf_i,
            entry_pctx_buf_i,
            0,
            i_prev_boundary,
            nxt_first,
            wp_nxt,
            check_first=(i == 0),
            is_entry=True,
        )
        if not offload_res:
          parts_res.append(r_0)
          entry_pctx_groups.append(fsdp_prefetch._slice_at(pctx_0, 0))
          inner_pctx_groups.append(None)
        parts_saved.append(sv_0)
        parts_lb.append(lb_0)
        parts_bias.append(bias_0)
      else:
        # Entry (k = 0): predecessor is previous group `i_prev_boundary`, prefetches k = 1 of group `i`.
        act_carry, w, res_buf_i, entry_pctx_buf_i, r_0, pctx_0, sv_0, lb_0, bias_0 = _run_single_trip(
            act_carry,
            w,
            res_buf_i,
            entry_pctx_buf_i,
            0,
            i_prev_boundary,
            fsdp_prefetch._slice_at(b_carried[i], 1),
            wps[i],
            check_first=(i == 0),
            is_entry=True,
        )
        if not offload_res:
          parts_res.append(r_0)
          entry_pctx_groups.append(fsdp_prefetch._slice_at(pctx_0, 0))
        parts_saved.append(sv_0)
        parts_lb.append(lb_0)
        parts_bias.append(bias_0)

        if n >= 3:
          ordered = n - 2 >= 2

          def mid_step(c_mid, k_mid, i=i, n=n, pc=b_carried[i], pl=b_local[i], s=b_state[i], ordered=ordered):
            ac, wc, rb, pb = c_mid
            p_next = _index_at(pc, k_mid + 1)
            p_loc = _index_at(pl, k_mid)
            if ordered:
              ac, p_next, p_loc = jax.lax.optimization_barrier((ac, p_next, p_loc))
            w_next = wps[i].gather_carried(p_next)
            w_full = wps[i].merge_layer(wc, p_loc)
            x0_c, yp1_c, sh1_c, hs1_c, rag1_c = ac
            ac_out, r_k, pctx_k, sv_k, lb_k, bias_k = _run_fwd_sublayer(
                i, i, x0_c, yp1_c, sh1_c, hs1_c, rag1_c, w_full, _index_at(s, k_mid), None
            )
            if offload_res:
              rb = batch_split._tree_host_write(rb, r_k, b * n + k_mid)
              pb = batch_split._tree_host_write(pb, pctx_k, b * (n - 1) + (k_mid - 1))
              return (ac_out, w_next, rb, pb), (None, None, sv_k, lb_k, bias_k)
            return (ac_out, w_next, rb, pb), (r_k, pctx_k, sv_k, lb_k, bias_k)

          (act_carry, w, res_buf_i, inner_pctx_buf_i), (r_mid, pctx_mid, sv_mid, lb_mid, bias_mid) = _sublayer_scan(
              mid_step, (act_carry, w, res_buf_i, inner_pctx_buf_i), jnp.arange(1, n - 1), unroll=2 if ordered else 1
          )
          if not offload_res:
            parts_res.append(r_mid)
            parts_inner_pctx.append(pctx_mid)
          parts_saved.append(sv_mid)
          parts_lb.append(lb_mid)
          parts_bias.append(bias_mid)

        # Exit (k = n - 1): predecessor is same group `i`, prefetches first sub-layer of next group.
        act_carry, w, res_buf_i, inner_pctx_buf_i, r_last, pctx_last, sv_last, lb_last, bias_last = _run_single_trip(
            act_carry,
            w,
            res_buf_i,
            inner_pctx_buf_i,
            n - 1,
            i,
            nxt_first,
            wp_nxt,
            check_first=False,
            is_entry=False,
        )
        if not offload_res:
          parts_res.append(r_last)
          parts_inner_pctx.append(pctx_last)
          inner_pctx_groups.append(_concat0(*parts_inner_pctx))
        parts_saved.append(sv_last)
        parts_lb.append(lb_last)
        parts_bias.append(bias_last)

      if offload_res:
        res_buf = res_buf[:i] + (res_buf_i,) + res_buf[i + 1 :]
        entry_pctx_buf = entry_pctx_buf[:i] + (entry_pctx_buf_i,) + entry_pctx_buf[i + 1 :]
        inner_pctx_buf = inner_pctx_buf[:i] + (inner_pctx_buf_i,) + inner_pctx_buf[i + 1 :]
      else:
        res_groups.append(_concat0(*parts_res))
      saved_groups.append(_concat0(*parts_saved))
      lb_groups.append(None if parts_lb[0] is None else _concat0(*parts_lb))
      bias_groups.append(None if parts_bias[0] is None else _concat0(*parts_bias))

    return (act_carry, w, res_buf, entry_pctx_buf, inner_pctx_buf), (
        tuple(res_groups),
        tuple(entry_pctx_groups),
        tuple(inner_pctx_groups),
        tuple(saved_groups),
        tuple(lb_groups),
        tuple(bias_groups),
    )

  w_first = wps[0].gather_carried(wps[0].extract_carried(w_templates[0]))
  xs = (jnp.arange(length, dtype=jnp.int32), tuple(state), tuple(params))
  ((x0_final, yp1_last, sh1_last, hs1_last, rag1_last), _, res_buf, entry_pctx_buf, inner_pctx_buf), (
      res_all,
      entry_pctx_all,
      inner_pctx_all,
      saved_all,
      lb_all,
      bias_all,
  ) = jax.lax.scan(
      body,
      ((x0_in, yp1_init, sh1_init, hs1_init, rag1_init), w_first, res_buf_init, entry_pctx_buf_init, inner_pctx_buf_init),
      xs,
  )

  # Epilogue: complete mb1 combine + post_combine for the final sub-layer (group `num_groups - 1`, weight-free).
  last_g = num_groups - 1
  routed_1_last = combine_pures[last_g](yp1_last, sh1_last, rag1_last, s_templates[last_g], w_templates[last_g])
  mlp_sum_1_last = routed_1_last + sh1_last
  x1_final = _project_block_carry(
      post_combine_pures[last_g](mlp_sum_1_last, hs1_last, s_templates[last_g], w_templates[last_g]),
      block_project_keys,
  )
  post_ctx_1_last = _select_post_ctx(bundles[last_g].post_ctx_indices, mlp_sum_1_last, hs1_last)

  # Reduce stacked `[length, n_i, ...]` per-rank TE capacity counts once per group outside the scan.
  bias_all = tuple(
      None if b is None else (b[0], b[1], batch_split.reduce_stacked_te_moe_capacity(b[2], leading_dims=2))
      for b in bias_all
  )

  if offload_res:
    res_all = res_buf
    entry_pctx_all = entry_pctx_buf
    inner_pctx_all = inner_pctx_buf
  residuals = (
      res_all,
      entry_pctx_all,
      inner_pctx_all,
      saved_all,
      post_ctx_1_last,
      params_leaves,
      state_leaves,
      mb0_args_leaves,
      mb0_kwargs_leaves,
      mb1_args_leaves,
      mb1_kwargs_leaves,
  )
  return (x0_final, x1_final, lb_all, bias_all), residuals


def _custom_vjp_nested_batch_split_bwd(
    graphdefs, length, ctxs, sizes, bwd_cache: Callable, block_project_keys, res, g_out
):
  """Backward pass: nested `[entry: n-1] -> [mid: n-2..1] -> [exit: 0]` reverse Option B schedule."""
  (
      res_all,
      entry_pctx_all,
      inner_pctx_all,
      saved_all,
      post_ctx_1_last,
      params_leaves,
      state_leaves,
      mb0_args_leaves,
      mb0_kwargs_leaves,
      mb1_args_leaves,
      mb1_kwargs_leaves,
  ) = res
  g_x0_final, g_x1_final, g_lb_all = g_out[:3]

  num_groups = len(graphdefs)
  offload_res = bool(ctxs and ctxs[0].offload_layer_inputs)
  bundles: tuple[_InhomogeneousBwdBundle, ...] = bwd_cache(None)

  setups = [
      _setup_one_group(g, p, s, mb0_args_leaves, mb0_kwargs_leaves, mb1_args_leaves, mb1_kwargs_leaves, ctx)
      for g, p, s, ctx in zip(graphdefs, params_leaves, state_leaves, ctxs)
  ]
  params, state, gather, rs_fns, mb0_consts_list, mb1_consts_list, *_ = zip(*setups)
  mb0_da, mb0_dk = mb0_consts_list[0]
  mb1_da, mb1_dk = mb1_consts_list[0]
  lb_weights_fn = ctxs[0].lb_weights_fn
  lb_weights = None if lb_weights_fn is None else lb_weights_fn(mb0_da, mb0_dk, mb1_da, mb1_dk)

  g_x0_final_diff, g_x0_nd, x0_mask, x0_treedef = batch_split._split_inexact(g_x0_final)
  g_x1_final_diff, g_x1_nd, _, _ = batch_split._split_inexact(g_x1_final)
  g_x0_final_diff, g_x1_final_diff, params = jax.lax.optimization_barrier(
      (g_x0_final_diff, g_x1_final_diff, tuple(params))
  )
  unproject_cotangent = _build_unproject_cotangent(bundles[-1], block_project_keys)

  def _run_post_combine_bwd(i: int, post_ctx, s_k, g_x_diff):
    b_i = bundles[i]
    s_l = jax.tree_util.tree_leaves(s_k)
    flat_out = batch_split._eval_jaxpr_flat(b_i.post_combine_bwd, post_ctx, s_l, g_x_diff)
    g_mlp_sum = flat_out[0]
    g_hs_diff = tuple(flat_out[1:])
    return g_mlp_sum, g_mlp_sum, g_hs_diff

  def _rag_from_res(i: int, r_in, route_res):
    if not batch_split._uses_route_res(ctxs[i]):
      return None
    r_ag = batch_split._rebuild_route_ag(r_in, route_res, te_moe=ctxs[i].te_moe)
    return jax.tree.map(batch_split._like_sharding, r_ag, bundles[i].route_ag_sds)

  def _route_ag_from_disp(i: int, disp):
    if not batch_split._uses_route_res(ctxs[i]):
      return None
    _, _, rag_diff, rag_nd = disp
    b_i = bundles[i]
    return batch_split._merge_inexact(rag_diff, rag_nd, b_i.route_ag_mask, b_i.route_ag_treedef)

  def _run_combine_bwd(i: int, g_routed, m_ref, route_ag, s_k):
    s_l = jax.tree_util.tree_leaves(s_k)
    # Transpose of the dtype promotion in `mlp_sum = routed + shared` (a no-op when both share `m_ref`'s dtype).
    g_routed = g_routed.astype(m_ref.dtype)
    if batch_split._uses_route_res(ctxs[i]):
      out = batch_split._eval_jaxpr_flat(
          bundles[i].combine_bwd, g_routed, m_ref, jax.tree_util.tree_leaves(route_ag), s_l
      )
    else:
      out = batch_split._eval_jaxpr_flat(bundles[i].combine_bwd, g_routed, m_ref, s_l)
    if bundles[i].has_deferred_combine_bwd:
      return (out[0], out[1])
    return out[0]

  def _run_dispatch_fwd(i: int, m_in, r_in, s_k, route_res=None):
    b_i = bundles[i]
    use_rr = batch_split._uses_route_res(ctxs[i])
    if use_rr and b_i.skip_dispatch_remat:
      r_ag = _rag_from_res(i, r_in, route_res)
      rag_diff, rag_nd, _, _ = batch_split._split_inexact(r_ag)
      return (None, None, rag_diff, rag_nd)
    r_diff, r_nd, _, _ = batch_split._split_inexact(r_in)
    s_l = jax.tree_util.tree_leaves(s_k)
    if use_rr:
      flat_out = batch_split._eval_jaxpr_flat(
          b_i.dispatch_fwd, m_in, r_diff, r_nd, jax.tree_util.tree_leaves(route_res), s_l
      )
    else:
      flat_out = batch_split._eval_jaxpr_flat(b_i.dispatch_fwd, m_in, r_diff, r_nd, s_l)
    pos = 0
    xv = flat_out[pos]
    pos += 1
    xs = flat_out[pos] if b_i.has_x_scale else None
    if b_i.has_x_scale:
      pos += 1
    n_rd = sum(b_i.route_ag_mask)
    n_rnd = len(b_i.route_ag_mask) - n_rd
    rag_diff = tuple(flat_out[pos : pos + n_rd])
    pos += n_rd
    rag_nd = tuple(flat_out[pos : pos + n_rnd])
    return (xv, xs, rag_diff, rag_nd)

  def _run_dispatch_bwd(i: int, m_in, r_in, g_xv, g_xs, g_rag_diff, route_ag, s_k):
    del g_xs
    r_diff, r_nd, _, _ = batch_split._split_inexact(r_in)
    s_l = jax.tree_util.tree_leaves(s_k)
    if batch_split._uses_route_res(ctxs[i]):
      flat_out = batch_split._eval_jaxpr_flat(
          bundles[i].dispatch_bwd, m_in, r_diff, r_nd, g_xv, g_rag_diff, jax.tree_util.tree_leaves(route_ag), s_l
      )
    else:
      flat_out = batch_split._eval_jaxpr_flat(bundles[i].dispatch_bwd, m_in, r_diff, r_nd, g_xv, g_rag_diff, s_l)
    return flat_out[0], tuple(flat_out[1:])

  def _run_experts_bwd(i: int, m_ref, disp, w_leaves, s_k, da, dk, exp_saved, g_yp, g_elb, dw_partial_from_mb1=None):
    if isinstance(g_yp, tuple):
      g_yp = (g_yp[0].astype(jnp.float32) * g_yp[1]).astype(m_ref.dtype)
    b_i = bundles[i]
    xv, xs, rag_diff, rag_nd = disp
    if xv is None:
      # Synthesize here (outside `_phase_barrier` / scan carry) so unused dispatch inputs are dropped without materializing.
      xv = batch_split._zeros_from_sds(b_i.x_val_ag_sds)
    if b_i.has_x_scale and xs is None:
      xs = batch_split._zeros_from_sds(b_i.x_scale_ag_sds)
    w_sub = tuple(w_leaves[idx] for idx in b_i.exp_w_indices)
    s_l = jax.tree_util.tree_leaves(s_k)
    d_args = (xv, xs, rag_diff, w_sub) if b_i.has_x_scale else (xv, rag_diff, w_sub)
    o_args = (m_ref, rag_nd, s_l, da, dk)
    if dw_partial_from_mb1 is not None and b_i.experts_acc_subfn is not None:
      dw_part = tuple(dw_partial_from_mb1[j] for j in b_i.exp_accum_sub_indices)
      cot = (g_yp, g_elb, dw_part) if b_i.has_exp_lb else (g_yp, dw_part)
      grads = batch_split._eval_remat_bwd(b_i.experts_acc_subfn, d_args, o_args, exp_saved, cot)
    else:
      cot = (g_yp, g_elb) if b_i.has_exp_lb else (g_yp,)
      grads = batch_split._eval_remat_bwd(b_i.experts_subfn, d_args, o_args, exp_saved, cot)
    if b_i.has_x_scale:
      g_xv, g_xs, g_rag_diff, dw_sub = grads
    else:
      g_xv, g_rag_diff, dw_sub = grads
      g_xs = None
    return (g_xv, g_xs, g_rag_diff), dw_sub

  def _run_shared_bwd(i: int, m_in, w_leaves, s_k, sh_saved, g_sh):
    b_i = bundles[i]
    w_sub = tuple(w_leaves[idx] for idx in b_i.shared_w_indices)
    s_l = jax.tree_util.tree_leaves(s_k)
    g_m, dw_sub = batch_split._eval_remat_bwd(b_i.shared_subfn, (m_in, w_sub), (s_l,), sh_saved, g_sh)
    return g_m, dw_sub

  def _run_attn_route_bwd(i: int, x_in_k, w_leaves, s_k, da, dk, attn_saved, g_hs_diff, g_m_in, g_r_diff, g_slb):
    b_i = bundles[i]
    w_sub = tuple(w_leaves[idx] for idx in b_i.attn_w_indices)
    s_l = jax.tree_util.tree_leaves(s_k)
    x_d, x_nd, _, _ = batch_split._split_inexact(x_in_k)
    cot = (g_hs_diff, g_m_in, g_r_diff, g_slb) if b_i.has_seq_lb else (g_hs_diff, g_m_in, g_r_diff)
    g_x_diff, dw_sub = batch_split._eval_remat_bwd(
        b_i.attn_route_subfn, (x_d, w_sub), (x_nd, s_l, da, dk), attn_saved, cot
    )
    return g_x_diff, dw_sub

  def _assemble_dw(i: int, w_leaves, dw_exp_0, dw_exp_1, dw_sh_0, dw_sh_1, dw_attn_0, dw_attn_1):
    b_i = bundles[i]
    n_w_total = len(w_leaves)
    accum: list[Any] = [None] * n_w_total
    exp_acc_set = frozenset(b_i.exp_accum_sub_indices)

    def _add_into(indices, g0_tuple, g1_tuple, acc_skip=frozenset()):
      for sub_i, (idx, g0, g1) in enumerate(zip(indices, g0_tuple, g1_tuple)):
        g_sum = g0 if sub_i in acc_skip else (g0 + g1)
        accum[idx] = g_sum if accum[idx] is None else (accum[idx] + g_sum)

    _add_into(b_i.exp_w_indices, dw_exp_0, dw_exp_1, exp_acc_set)
    _add_into(b_i.shared_w_indices, dw_sh_0, dw_sh_1)
    _add_into(b_i.attn_w_indices, dw_attn_0, dw_attn_1)
    for idx in range(n_w_total):
      if accum[idx] is None:
        accum[idx] = jnp.zeros_like(w_leaves[idx])
    return jax.tree_util.tree_unflatten(ctxs[i].params_treedef, accum)

  def _bwd_sublayer(
      i: int,
      i_prev: int,
      bwd_act_carry,
      g_lb_k,
      w_k,
      s_k,
      res_k,
      post_ctx_1_prev,
      saved_k,
      prev_moe_in_1,
      prev_route_in_1,
      s_prev,
      prev_rag_res_1=None,
      unproject_x0: bool = False,
      unproject_x1: bool = False,
  ):
    """Runs Option B phases B4 -> B3 -> B2 -> B1 for one sub-layer of group `i`."""
    with jax.named_scope(batch_split.BATCH_SPLIT_HLO_MARKER), jax.named_scope(f"batch_split_inhom_bwd_g{i}"):
      g_x0_out, g_sh1_curr, g_hs1_curr, g_yp1_curr, disp_1_curr = bwd_act_carry
      x0_k, x1_k, moe_in_0, route_in_0, moe_in_1, route_in_1, post_ctx_0, *rag_rest = res_k
      rag_res_0 = rag_rest[0] if batch_split._uses_route_res(ctxs[i]) else None
      attn_sv_0, attn_sv_1, exp_sv_0, exp_sv_1, sh_sv_0, sh_sv_1 = saved_k
      w_leaves = jax.tree_util.tree_leaves(w_k)
      b_i = bundles[i]
      g_lb_mb0, g_lb_mb1 = batch_split._microbatch_lb_cotangents(g_lb_k, lb_weights)
      g_exp_lb_0 = g_lb_mb0 if b_i.has_exp_lb else None
      g_exp_lb_1 = g_lb_mb1 if b_i.has_exp_lb else None
      g_seq_lb_0 = g_lb_mb0 if b_i.has_seq_lb else None
      g_seq_lb_1 = g_lb_mb1 if b_i.has_seq_lb else None

      # B4: mb0 post_combine_bwd + SC0 AG (combine_bwd + dispatch_remat) || TC (mb1 experts_bwd + mb1/mb0 shared_bwd).
      g_x0_for_post = unproject_cotangent(g_x0_out) if unproject_x0 else g_x0_out
      g_routed_0, g_sh0, g_hs0 = _run_post_combine_bwd(i, post_ctx_0, s_k, g_x0_for_post)
      rag_0 = _rag_from_res(i, route_in_0, rag_res_0)
      g_yp0 = _run_combine_bwd(i, g_routed_0, moe_in_0, rag_0, s_k)
      disp_0 = _run_dispatch_fwd(i, moe_in_0, route_in_0, s_k, rag_res_0)
      g_disp_1, dw_exp_1 = _run_experts_bwd(
          i, moe_in_1, disp_1_curr, w_leaves, s_k, mb1_da, mb1_dk, exp_sv_1, g_yp1_curr, g_exp_lb_1
      )
      g_moe_1_sh, dw_sh_1 = _run_shared_bwd(i, moe_in_1, w_leaves, s_k, sh_sv_1, g_sh1_curr)
      g_moe_0_sh, dw_sh_0 = _run_shared_bwd(i, moe_in_0, w_leaves, s_k, sh_sv_0, g_sh0)
      g_yp0, disp_0, g_disp_1, dw_exp_1, g_moe_1_sh, g_moe_0_sh = batch_split._phase_barrier(
          (g_yp0, disp_0, g_disp_1, dw_exp_1, g_moe_1_sh, g_moe_0_sh)
      )

      # B3: SC0 RS (mb1 dispatch_bwd) || TC (mb0 experts_bwd accumulating onto dw_exp_1 in place).
      g_moe_1_rt, g_route_1_diff = _run_dispatch_bwd(
          i, moe_in_1, route_in_1, *g_disp_1, _route_ag_from_disp(i, disp_1_curr), s_k
      )
      g_disp_0, dw_exp_0 = _run_experts_bwd(
          i, moe_in_0, disp_0, w_leaves, s_k, mb0_da, mb0_dk, exp_sv_0, g_yp0, g_exp_lb_0, dw_partial_from_mb1=dw_exp_1
      )
      g_moe_1_rt, g_route_1_diff, g_disp_0, dw_exp_0 = batch_split._phase_barrier(
          (g_moe_1_rt, g_route_1_diff, g_disp_0, dw_exp_0)
      )

      # B2: SC0 RS (mb0 dispatch_bwd) || TC (mb1 attn_route_bwd).
      g_moe_0_rt, g_route_0_diff = _run_dispatch_bwd(
          i, moe_in_0, route_in_0, *g_disp_0, _route_ag_from_disp(i, disp_0), s_k
      )
      g_moe_1 = batch_split._like_sharding(g_moe_1_rt, moe_in_1) + g_moe_1_sh
      g_x1_in, dw_attn_1 = _run_attn_route_bwd(
          i, x1_k, w_leaves, s_k, mb1_da, mb1_dk, attn_sv_1, g_hs1_curr, g_moe_1, g_route_1_diff, g_seq_lb_1
      )
      g_moe_0_rt, g_route_0_diff, g_x1_in, dw_attn_1 = batch_split._phase_barrier(
          (g_moe_0_rt, g_route_0_diff, g_x1_in, dw_attn_1)
      )

      # B1: mb1 post_combine_bwd(prev) + SC0 AG (combine_bwd(prev) + dispatch_remat(prev)) || TC (mb0 attn_route_bwd).
      g_x1_for_prev = unproject_cotangent(g_x1_in) if unproject_x1 else g_x1_in
      g_routed_1_prev, g_sh1_prev, g_hs1_prev = _run_post_combine_bwd(i_prev, post_ctx_1_prev, s_prev, g_x1_for_prev)
      prev_rag_1 = _rag_from_res(i_prev, prev_route_in_1, prev_rag_res_1)
      g_yp1_prev = _run_combine_bwd(i_prev, g_routed_1_prev, prev_moe_in_1, prev_rag_1, s_prev)
      disp_1_prev = _run_dispatch_fwd(i_prev, prev_moe_in_1, prev_route_in_1, s_prev, prev_rag_res_1)

      g_moe_0 = batch_split._like_sharding(g_moe_0_rt, moe_in_0) + g_moe_0_sh
      g_x0_in, dw_attn_0 = _run_attn_route_bwd(
          i, x0_k, w_leaves, s_k, mb0_da, mb0_dk, attn_sv_0, g_hs0, g_moe_0, g_route_0_diff, g_seq_lb_0
      )
      g_yp1_prev, disp_1_prev, g_x0_in, dw_attn_0 = batch_split._phase_barrier(
          (g_yp1_prev, disp_1_prev, g_x0_in, dw_attn_0)
      )

      dw_k = _assemble_dw(i, w_leaves, dw_exp_0, dw_exp_1, dw_sh_0, dw_sh_1, dw_attn_0, dw_attn_1)
      next_act_carry = (g_x0_in, g_sh1_prev, g_hs1_prev, g_yp1_prev, disp_1_prev)
      return next_act_carry, g_x1_in, dw_k

  def deferred(i: int, dw):
    leaves, treedef = jax.tree_util.tree_flatten(dw)
    flags = rs_fns[i].tag_flags(leaves)
    return jax.tree_util.tree_unflatten(treedef, [x if f else jnp.zeros((0,), x.dtype) for x, f in zip(leaves, flags)])

  def write(d_acc, i: int, dw, b, k, which: str):
    acc_leaves, treedef = jax.tree_util.tree_flatten(d_acc[i])
    d_leaves = jax.tree_util.tree_leaves(dw)
    flags = rs_fns[i].tag_flags(d_leaves)
    out = [_update_at(a, d, b, k) if (which == "tagged") == f else a for a, d, f in zip(acc_leaves, d_leaves, flags)]
    return d_acc[:i] + (jax.tree_util.tree_unflatten(treedef, out),) + d_acc[i + 1 :]

  def flush(d_acc, owner, pend):
    i, b, k = owner
    return write(d_acc, i, rs_fns[i](pend, "tagged"), b, k, "tagged")

  pending_avals = {}

  def pending_zeros(i: int):
    if i not in pending_avals:
      b_i = bundles[i]
      w0 = gather[i](jax.tree.map(lambda x: x[0, 0], params[i]))
      w_leaves = jax.tree_util.tree_leaves(w0)
      exp_avals = b_i.experts_subfn.bwd_jaxpr.out_avals
      dw_exp_sds = tuple(batch_split._aval_to_sds(a) for a in exp_avals[len(exp_avals) - len(b_i.exp_w_indices) :])
      dw_sh_sds = tuple(batch_split._aval_to_sds(a) for a in b_i.shared_subfn.bwd_jaxpr.out_avals[1:])
      attn_avals = b_i.attn_route_subfn.bwd_jaxpr.out_avals
      dw_attn_sds = tuple(batch_split._aval_to_sds(a) for a in attn_avals[len(attn_avals) - len(b_i.attn_w_indices) :])
      pending_avals[i] = jax.eval_shape(
          lambda wl, de, ds, da: deferred(i, rs_fns[i](_assemble_dw(i, wl, de, de, ds, ds, da, da), "untagged")),
          w_leaves,
          dw_exp_sds,
          dw_sh_sds,
          dw_attn_sds,
      )
    return jax.tree.map(lambda s: jnp.zeros(s.shape, s.dtype, out_sharding=s.sharding), pending_avals[i])

  def _read_res(i: int, b, k, b_res_i=None):
    if offload_res:
      return batch_split._tree_host_read(res_all[i], b * sizes[i] + k)
    if b_res_i is not None:
      return _index_at(b_res_i, k) if isinstance(k, jax.Array) else fsdp_prefetch._slice_at(b_res_i, k)
    return fsdp_prefetch._slice_at(_index_at(res_all[i], b), k)

  def _read_inner_pctx(i: int, b, k, b_inner_i=None):
    if offload_res:
      return batch_split._tree_host_read(inner_pctx_all[i], b * (sizes[i] - 1) + (k - 1))
    if b_inner_i is not None:
      return _index_at(b_inner_i, k - 1) if isinstance(k, jax.Array) else fsdp_prefetch._slice_at(b_inner_i, k - 1)
    return fsdp_prefetch._slice_at(_index_at(inner_pctx_all[i], b), k - 1)

  # Prologue: mb1 post_combine_bwd + combine_bwd + dispatch_remat for the final sub-layer `(length - 1, last_g, last_k)`.
  last_g = num_groups - 1
  last_k = sizes[last_g] - 1
  s_last = fsdp_prefetch._slice_at(fsdp_prefetch._slice_at(state[last_g], length - 1), last_k)
  res_last = _read_res(last_g, length - 1, last_k)
  g_routed_1_init, g_sh1_init, g_hs1_init = _run_post_combine_bwd(
      last_g, post_ctx_1_last, s_last, unproject_cotangent(g_x1_final_diff)
  )
  last_rag_res_1 = res_last[8] if batch_split._uses_route_res(ctxs[last_g]) else None
  g_yp1_init = _run_combine_bwd(
      last_g, g_routed_1_init, res_last[4], _rag_from_res(last_g, res_last[5], last_rag_res_1), s_last
  )
  disp_1_init = _run_dispatch_fwd(last_g, res_last[4], res_last[5], s_last, last_rag_res_1)
  act_carry_init = (g_x0_final_diff, g_sh1_init, g_hs1_init, g_yp1_init, disp_1_init)

  wps = [g.wp for g in gather]
  params_carried = [wps[i].extract_carried(params[i]) for i in range(num_groups)]

  def body(carry, xs):
    act_carry, g_x1_latest, w, d_acc, pend = carry
    b, b_res, b_entry_pctx, b_inner_pctx, b_saved, b_g_lb, b_state, b_params = xs
    b_carried = [wps[i].extract_carried(b_params[i]) for i in range(num_groups)]
    b_local = [wps[i].extract_local(b_params[i]) for i in range(num_groups)]
    owner = (0, (b + 1) % length, 0)

    for i in reversed(range(num_groups)):
      n = sizes[i]
      i_prev_boundary = (i - 1) % num_groups
      if i > 0:
        prv_last_carried = fsdp_prefetch._slice_at(b_carried[i - 1], sizes[i - 1] - 1)
        prv_last_state = fsdp_prefetch._slice_at(b_state[i - 1], sizes[i - 1] - 1)
        prv_last_res = _read_res(i - 1, b, sizes[i - 1] - 1, None if offload_res else b_res[i - 1])
        wp_prv = wps[i - 1]
      else:
        b_clamped = jnp.maximum(b - 1, 0)
        prv_last_carried = fsdp_prefetch._slice_at(_index_at(params_carried[-1], (b - 1) % length), sizes[-1] - 1)
        prv_last_state = fsdp_prefetch._slice_at(_index_at(state[-1], b_clamped), sizes[-1] - 1)
        prv_last_res = _read_res(num_groups - 1, b_clamped, sizes[-1] - 1)
        wp_prv = wps[-1]

      def run_boundary(
          c_in,
          k_idx: int,
          i_prev_step: int,
          p_prev_carried,
          s_prev_step,
          prev_m1,
          prev_r1,
          wp_prev,
          cur_owner,
          cur_pend,
          is_entry: bool,
          prev_rag1=None,
          i: int = i,
          n: int = n,
      ):
        ac_in, gx1_in, w_in, d_acc_in = c_in
        del gx1_in
        unproject_x0 = i == last_g and k_idx == n - 1
        unproject_x1 = i == 0 and k_idx == 0
        res_arg = b * n + k_idx if offload_res else fsdp_prefetch._slice_at(b_res[i], k_idx)
        if offload_res:
          pctx_arg = b if is_entry else b * (n - 1) + (k_idx - 1)
        else:
          pctx_arg = b_entry_pctx[i] if is_entry else fsdp_prefetch._slice_at(b_inner_pctx[i], k_idx - 1)
        sv_arg = fsdp_prefetch._slice_at(b_saved[i], k_idx)
        g_lb_step = None if b_g_lb[i] is None else fsdp_prefetch._slice_at(b_g_lb[i], k_idx)
        s_step = fsdp_prefetch._slice_at(b_state[i], k_idx)
        p_loc_step = fsdp_prefetch._slice_at(b_local[i], k_idx)
        xs_step = fsdp_prefetch._expand0(
            (
                ac_in,
                res_arg,
                pctx_arg,
                sv_arg,
                g_lb_step,
                s_step,
                p_loc_step,
                p_prev_carried,
                s_prev_step,
                prev_m1,
                prev_r1,
                prev_rag1,
            )
        )

        def step(sc, s_xs):
          w_s, da_s, p_in, _ = sc
          ac_s, r_k, pctx_k, sv_k, glb_k, st_k, pl_k, pp_k, sp_k, pm1_k, pr1_k, prag1_k = s_xs
          if offload_res:
            r_k = batch_split._tree_host_read(res_all[i], r_k)
            pctx_k = batch_split._tree_host_read(entry_pctx_all[i] if is_entry else inner_pctx_all[i], pctx_k)
          da_s = flush(da_s, cur_owner, p_in)
          w_prv = wp_prev.gather_carried(pp_k)
          w_full = wps[i].merge_layer(w_s, pl_k)
          ac_next, gx1_next, dw_k = _bwd_sublayer(
              i,
              i_prev_step,
              ac_s,
              glb_k,
              w_full,
              st_k,
              r_k,
              pctx_k,
              sv_k,
              pm1_k,
              pr1_k,
              sp_k,
              prev_rag_res_1=prag1_k,
              unproject_x0=unproject_x0,
              unproject_x1=unproject_x1,
          )
          dw_k = rs_fns[i](dw_k, "untagged")
          da_s = write(da_s, i, dw_k, b, k_idx, "untagged")
          return (w_s, da_s, p_in, deferred(i, dw_k)), (ac_next, gx1_next, w_prv)

        sc_init = (w_in, d_acc_in, cur_pend, pending_zeros(i))
        (_, d_acc_out, _, new_pend), (ac_st, gx1_st, w_prv_st) = _sublayer_scan(step, sc_init, xs_step)
        return (
            fsdp_prefetch._slice_at(ac_st, 0),
            fsdp_prefetch._slice_at(gx1_st, 0),
            fsdp_prefetch._slice_at(w_prv_st, 0),
            d_acc_out,
        ), new_pend

      if n == 1:
        (act_carry, g_x1_latest, w, d_acc), pend = run_boundary(
            (act_carry, g_x1_latest, w, d_acc),
            0,
            i_prev_boundary,
            prv_last_carried,
            prv_last_state,
            prv_last_res[4],
            prv_last_res[5],
            wp_prv,
            owner,
            pend,
            is_entry=True,
            prev_rag1=prv_last_res[8] if batch_split._uses_route_res(ctxs[i_prev_boundary]) else None,
        )
        owner = (i, b, 0)
      else:
        # Entry (k = n - 1): predecessor is k = n - 2 of group `i`.
        res_nm2 = _read_res(i, b, n - 2, None if offload_res else b_res[i])
        (act_carry, g_x1_latest, w, d_acc), pend = run_boundary(
            (act_carry, g_x1_latest, w, d_acc),
            n - 1,
            i,
            fsdp_prefetch._slice_at(b_carried[i], n - 2),
            fsdp_prefetch._slice_at(b_state[i], n - 2),
            res_nm2[4],
            res_nm2[5],
            wps[i],
            owner,
            pend,
            is_entry=False,
            prev_rag1=res_nm2[8] if batch_split._uses_route_res(ctxs[i]) else None,
        )
        owner = (i, b, n - 1)

        if n >= 3:
          ordered = n - 2 >= 2
          res_group = None if offload_res else b_res[i]
          inner_pctx_group = None if offload_res else b_inner_pctx[i]
          sv_group = b_saved[i]
          glb_group = b_g_lb[i]

          def mid_bwd(
              c_mid,
              k_mid,
              i=i,
              pc=b_carried[i],
              pl=b_local[i],
              s=b_state[i],
              rg=res_group,
              ipg=inner_pctx_group,
              svg=sv_group,
              glbg=glb_group,
              ordered=ordered,
          ):
            ac_m, gx1_m, w_m, da_m, pend_m = c_mid
            del gx1_m
            p_prev = _index_at(pc, k_mid - 1)
            p_loc = _index_at(pl, k_mid)
            s_prev_m = _index_at(s, k_mid - 1)
            r_k = _read_res(i, b, k_mid, rg)
            pctx_k = _read_inner_pctx(i, b, k_mid, ipg)
            sv_k = _index_at(svg, k_mid)
            r_km1 = _read_res(i, b, k_mid - 1, rg)
            glb_k = None if glbg is None else _index_at(glbg, k_mid)
            if ordered:
              ac_m, r_k, pctx_k, sv_k, p_prev, p_loc = jax.lax.optimization_barrier(
                  (ac_m, r_k, pctx_k, sv_k, p_prev, p_loc)
              )
            da_m = flush(da_m, (i, b, k_mid + 1), pend_m)
            w_prev = wps[i].gather_carried(p_prev)
            w_full = wps[i].merge_layer(w_m, p_loc)
            ac_next, gx1_next, dw_k = _bwd_sublayer(
                i,
                i,
                ac_m,
                glb_k,
                w_full,
                _index_at(s, k_mid),
                r_k,
                pctx_k,
                sv_k,
                r_km1[4],
                r_km1[5],
                s_prev_m,
                prev_rag_res_1=r_km1[8] if batch_split._uses_route_res(ctxs[i]) else None,
            )
            dw_k = rs_fns[i](dw_k, "untagged")
            if ordered:
              ac_next, gx1_next, dw_k = jax.lax.optimization_barrier((ac_next, gx1_next, dw_k))
            da_m = write(da_m, i, dw_k, b, k_mid, "untagged")
            return (ac_next, gx1_next, w_prev, da_m, deferred(i, dw_k)), None

          (act_carry, g_x1_latest, w, d_acc, pend), _ = _sublayer_scan(
              mid_bwd,
              (act_carry, g_x1_latest, w, d_acc, pend),
              jnp.arange(1, n - 1),
              reverse=True,
              unroll=2 if ordered else 1,
          )
          owner = (i, b, 1)

        # Exit (k = 0): predecessor is `prv_last` of group `i_prev_boundary`.
        (act_carry, g_x1_latest, w, d_acc), pend = run_boundary(
            (act_carry, g_x1_latest, w, d_acc),
            0,
            i_prev_boundary,
            prv_last_carried,
            prv_last_state,
            prv_last_res[4],
            prv_last_res[5],
            wp_prv,
            owner,
            pend,
            is_entry=True,
            prev_rag1=prv_last_res[8] if batch_split._uses_route_res(ctxs[i_prev_boundary]) else None,
        )
        owner = (i, b, 0)

    return (act_carry, g_x1_latest, w, d_acc, pend), None

  w_init_bwd = wps[last_g].gather_carried(
      fsdp_prefetch._slice_at(fsdp_prefetch._slice_at(params_carried[last_g], length - 1), last_k)
  )
  d_acc_init = tuple(jax.tree.map(jnp.zeros_like, p) for p in params)
  pend_init = pending_zeros(0)
  res_xs = () if offload_res else res_all
  entry_pctx_xs = () if offload_res else entry_pctx_all
  inner_pctx_xs = () if offload_res else inner_pctx_all
  xs = (
      jnp.arange(length, dtype=jnp.int32),
      res_xs,
      entry_pctx_xs,
      inner_pctx_xs,
      saved_all,
      g_lb_all,
      tuple(state),
      tuple(params),
  )
  ((g_x0_out_diff, *_), g_x1_out_diff, _, d_acc, pend), _ = jax.lax.scan(
      body,
      (act_carry_init, jax.tree.map(jnp.zeros_like, g_x1_final_diff), w_init_bwd, d_acc_init, pend_init),
      xs,
      reverse=True,
  )
  d_acc = flush(d_acc, (0, 0, 0), pend)
  g_x0_out = batch_split._merge_inexact(g_x0_out_diff, g_x0_nd, x0_mask, x0_treedef)
  g_x1_out = batch_split._merge_inexact(g_x1_out_diff, g_x1_nd, x0_mask, x0_treedef)

  params_bar_leaves = tuple(tuple(jax.tree_util.tree_leaves(d)) for d in d_acc)
  mb0_args_bar = tuple(jnp.zeros_like(x) for x in mb0_args_leaves)
  mb0_kwargs_bar = tuple(jnp.zeros_like(x) for x in mb0_kwargs_leaves)
  mb1_args_bar = tuple(jnp.zeros_like(x) for x in mb1_args_leaves)
  mb1_kwargs_bar = tuple(jnp.zeros_like(x) for x in mb1_kwargs_leaves)
  return (g_x0_out, g_x1_out, params_bar_leaves, None, mb0_args_bar, mb0_kwargs_bar, mb1_args_bar, mb1_kwargs_bar)


_custom_vjp_nested_batch_split.defvjp(_custom_vjp_nested_batch_split_fwd, _custom_vjp_nested_batch_split_bwd)


def _sow_inhomogeneous_aux(
    layers, config, stage_info, groups_stage_indices, lb_all, bias_all, ctxs=None, te_cap_all=None
) -> None:
  """Sows `moe_lb_loss`, `moe_bias_updates`, and TE MoE capacity intermediates matching regular scan."""
  sow_lb = config.load_balance_loss_weight > 0.0 and any(x is not None for x in lb_all)
  sow_bias = config.routed_bias and config.routed_bias_update_rate > 0.0 and any(x is not None for x in bias_all)
  sow_te_cap = te_cap_all is not None and any(x is not None for x in te_cap_all)
  if not sow_lb and not sow_bias and not sow_te_cap:
    return

  def _g_sows_te_cap(g_idx):
    if ctxs is None or ctxs[g_idx].auto is None or ctxs[g_idx].auto.main is None:
      return True
    return ctxs[g_idx].auto.main.sows_te_moe_capacity

  def _sow_te_cap_on(mod, cap_tuple, slice_sub_k: int | None = None):
    for cap_name, cap_val in zip(
        ("te_moe_total_recv_tokens", "te_moe_recv_capacity_per_rank", "te_moe_capacity_overflow"),
        cap_tuple,
    ):
      val = cap_val if slice_sub_k is None else cap_val[:, slice_sub_k]
      if hasattr(mod, cap_name):
        delattr(mod, cap_name)
      mod.sow(nnx.Intermediate, cap_name, val)

  def _g_sows_lb(g_idx):
    if ctxs is None or ctxs[g_idx].auto is None or ctxs[g_idx].auto.main is None:
      return True
    return ctxs[g_idx].auto.main.sows_lb

  def _g_sows_bias(g_idx, mod):
    if ctxs is not None and ctxs[g_idx].auto is not None and ctxs[g_idx].auto.main is not None:
      return ctxs[g_idx].auto.main.sows_bias
    return batch_split.sows_bias_updates(mod)

  kind = stage_info[0]
  if kind == "hybrid":
    _, num_local, num_global = stage_info
    pos = 0
    if num_local > 0:
      # Group 0 holds all `num_local` local layers stacked `[length, num_local, ...]`.
      if sow_lb and lb_all[0] is not None and _g_sows_lb(0):
        layers.local_layers.moe_lb_loss = nnx.Intermediate(lb_all[0])
      if sow_bias and bias_all[0] is not None and _g_sows_bias(0, layers.local_layers):
        if hasattr(layers.local_layers, "moe_bias_updates"):
          delattr(layers.local_layers, "moe_bias_updates")
        layers.local_layers.sow(nnx.Intermediate, "moe_bias_updates", bias_all[0])
      if sow_te_cap and te_cap_all[0] is not None and _g_sows_te_cap(0):
        _sow_te_cap_on(layers.local_layers, te_cap_all[0])
      pos = 1
    if num_global == 1 and pos < len(lb_all):
      if sow_lb and lb_all[pos] is not None and _g_sows_lb(pos):
        layers.global_layer.moe_lb_loss = nnx.Intermediate(lb_all[pos][:, 0])
      if sow_bias and bias_all[pos] is not None and _g_sows_bias(pos, layers.global_layer):
        if hasattr(layers.global_layer, "moe_bias_updates"):
          delattr(layers.global_layer, "moe_bias_updates")
        layers.global_layer.sow(nnx.Intermediate, "moe_bias_updates", bias_all[pos][:, 0])
      if sow_te_cap and te_cap_all[pos] is not None and _g_sows_te_cap(pos):
        _sow_te_cap_on(layers.global_layer, te_cap_all[pos], slice_sub_k=0)
  elif kind == "single":
    if sow_lb and lb_all[0] is not None and _g_sows_lb(0):
      if hasattr(layers, "moe_lb_loss"):
        delattr(layers, "moe_lb_loss")
      layers.sow(nnx.Intermediate, "moe_lb_loss", lb_all[0][:, 0])
    if sow_bias and bias_all[0] is not None and _g_sows_bias(0, layers):
      if hasattr(layers, "moe_bias_updates"):
        delattr(layers, "moe_bias_updates")
      layers.sow(nnx.Intermediate, "moe_bias_updates", bias_all[0][:, 0])
    if sow_te_cap and te_cap_all[0] is not None and _g_sows_te_cap(0):
      _sow_te_cap_on(layers, te_cap_all[0], slice_sub_k=0)
  elif kind == "named":
    _, names = stage_info
    for g_idx, stage_idxs in enumerate(groups_stage_indices):
      for sub_k, stage_idx in enumerate(stage_idxs):
        sub_mod = getattr(layers, names[stage_idx])
        if sow_lb and lb_all[g_idx] is not None and _g_sows_lb(g_idx):
          if hasattr(sub_mod, "moe_lb_loss"):
            delattr(sub_mod, "moe_lb_loss")
          sub_mod.sow(nnx.Intermediate, "moe_lb_loss", lb_all[g_idx][:, sub_k])
        if sow_bias and bias_all[g_idx] is not None and _g_sows_bias(g_idx, sub_mod):
          if hasattr(sub_mod, "moe_bias_updates"):
            delattr(sub_mod, "moe_bias_updates")
          sub_mod.sow(nnx.Intermediate, "moe_bias_updates", bias_all[g_idx][:, sub_k])
        if sow_te_cap and te_cap_all[g_idx] is not None and _g_sows_te_cap(g_idx):
          _sow_te_cap_on(sub_mod, te_cap_all[g_idx], slice_sub_k=sub_k)


def _auto_check_composition(layers, names, length, scan_axis, metadata_axis_name, x0_in, call_args):
  """Verifies that the block's `__call__` equals its `names` chain (plus optional dict-carry exit projection)."""
  graphdef, p, s = nnx.split(layers, nnx.Param, ...)
  p, s = fsdp_prefetch._layer_major(p, s, scan_axis, length)
  p_leaves, p_def = jax.tree_util.tree_flatten(p)
  s_leaves, s_def = jax.tree_util.tree_flatten(s)
  meta_axes = tuple(dict.fromkeys((metadata_axis_name, "layers", "local_layers")))
  (mb0_args, static_args, args_treedef), (mb0_kwargs, static_kwargs, kwargs_treedef) = call_args

  def _merge(p_l, s_l):
    w0 = fsdp_prefetch._slice_at(jax.tree_util.tree_unflatten(p_def, p_l), 0)
    s0 = fsdp_prefetch._slice_at(jax.tree_util.tree_unflatten(s_def, s_l), 0)
    for ax in meta_axes:
      w0, s0 = maxtext_utils_nnx.nnx_remove_scan_axis((w0, s0), ax)
    return nnx.merge(graphdef, w0, s0)

  def _call_args(da, dk):
    a = jax.tree_util.tree_unflatten(args_treedef, [st if st is not None else d for d, st in zip(da, static_args)])
    k = dict(
        jax.tree_util.tree_unflatten(kwargs_treedef, [st if st is not None else d for d, st in zip(dk, static_kwargs)])
    )
    return a, k

  def _block_fn(x, p_l, s_l, da, dk):
    a, k = _call_args(da, dk)
    out = _merge(p_l, s_l)(x, *a, **k)
    return out[0] if (isinstance(out, tuple) and out and all(o is None for o in out[1:])) else out

  def _chain_fn(x, p_l, s_l, da, dk):
    a, k = _call_args(da, dk)
    blk = _merge(p_l, s_l)
    y = x
    for name in names:
      out = getattr(blk, name)(y, *a, **k)
      y = out[0] if isinstance(out, tuple) else out
    return y

  to_sds = lambda t: jax.tree.map(batch_split_auto._sds, t)  # pylint: disable=unnecessary-lambda-assignment
  samples = (
      to_sds(x0_in),
      to_sds(p_leaves),
      to_sds(s_leaves),
      to_sds(tuple(mb0_args)),
      to_sds(tuple(mb0_kwargs)),
  )
  try:
    y_blk = jax.eval_shape(_block_fn, *samples)
    y_chn = jax.eval_shape(_chain_fn, *samples)
  except Exception as e:  # pylint: disable=broad-except
    if not batch_split_auto.is_trace_probe_error(e):
      raise
    raise batch_split_auto.AutoFallback(
        "block_glue", f"tracing the layers_<i> chain failed ({type(e).__name__}: {str(e)[:200]})"
    ) from e
  project_keys = None
  if jax.tree_util.tree_structure(y_blk) != jax.tree_util.tree_structure(y_chn):
    if (
        isinstance(x0_in, dict)
        and isinstance(y_blk, dict)
        and isinstance(y_chn, dict)
        and set(x0_in).issubset(y_chn)
        and set(y_blk) == set(x0_in)
    ):
      project_keys = tuple(x0_in.keys())
  if project_keys is not None:
    chain_cmp = lambda *a: _project_block_carry(_chain_fn(*a), project_keys)  # pylint: disable=unnecessary-lambda-assignment
  else:
    chain_cmp = _chain_fn
  batch_split_auto.check_composition(_block_fn, chain_cmp, *samples)
  return project_keys


def _auto_eager_plan_group(g, stack_sublayers, x0_in, mb0_args_leaves, mb0_kwargs_leaves, gctx):
  """Builds one group's auto plan and returns its output carry sample (raises AutoFallback)."""

  def _probe(p_stacked, s_stacked, x0, da, dk):
    setup = _setup_one_group(g[0], p_stacked, s_stacked, da, dk, da, dk, gctx)
    params, state, gather = setup[0], setup[1], setup[2]
    attn_route_pure, dispatch_pure, shared_pure, post_combine_pure = setup[6], setup[7], setup[10], setup[12]
    w_t = gather(fsdp_prefetch._slice_at(fsdp_prefetch._slice_at(params, 0), 0))
    s_t = fsdp_prefetch._slice_at(fsdp_prefetch._slice_at(state, 0), 0)
    hs, m_in, r_in, _ = attn_route_pure(x0, w_t, s_t, da, dk)
    if batch_split._uses_route_res(gctx):
      dispatch_pure(m_in, r_in, s_t, w_t)
    sh = shared_pure(m_in, w_t, s_t)
    mlp_sum = jax.ShapeDtypeStruct(
        m_in.shape, jnp.result_type(m_in.dtype, sh.dtype), sharding=getattr(jax.typeof(m_in), "sharding", None)
    )
    return post_combine_pure(mlp_sum, hs, s_t, w_t)

  try:
    return jax.eval_shape(
        _probe, stack_sublayers(g[3]), stack_sublayers(g[4]), x0_in, tuple(mb0_args_leaves), tuple(mb0_kwargs_leaves)
    )
  except NotImplementedError as e:
    if gctx.te_moe:
      raise batch_split_auto.AutoFallback("unsupported_te_moe", str(e)) from e
    if gctx.ragged_a2a:
      raise batch_split_auto.AutoFallback("unsupported_ragged", str(e)) from e
    raise


def apply_layers_with_batch_split(
    layers,
    stages_and_info,
    x_in,
    *args,
    length: int,
    mesh,
    config,
    metadata_axis_name: str = "layers",
    remat_policy: Any = None,
    prevent_cse: bool = True,
    **kwargs,
):
  """Runs a scanned inhomogeneous block stack with per-sublayer Option B batch-split + FSDP prefetch."""
  if length == 0:
    return x_in, layers, None

  stages, stage_info = stages_and_info
  uses_qwix = hasattr(layers, "qwix_path") or (
      bool(getattr(config, "quantization", "")) and bool(getattr(config, "use_qwix_quantization", False))
  )
  use_fsdp_prefetch = bool(getattr(config, "prefetch_fsdp_weights", False)) and fsdp_prefetch.mesh_uses_fsdp(mesh)
  if use_fsdp_prefetch and config.shard_mode == ShardMode.EXPLICIT and uses_qwix:
    if not fsdp_prefetch.qwix_supports_explicit_sharding():
      raise ValueError(
          "enable_batch_split=True with prefetch_fsdp_weights=True, shard_mode='explicit', and Qwix quantization"
          " requires a qwix version that includes google/qwix#455 (explicit sharding support)."
      )

  fsdp_prefetch._register_overlap_transform(mesh)

  sig = inspect.signature(layers.__class__.__call__)
  valid_kwargs = {k: v for k, v in kwargs.items() if k in sig.parameters or "kwargs" in sig.parameters}

  check_vma = bool(config.check_vma) if config.shard_mode == ShardMode.EXPLICIT else False
  if isinstance(x_in, jax.Array):
    x_in = batch_split._maybe_reshard_explicit_3d_input(x_in, mesh, config)  # pylint: disable=protected-access
    split_reason = batch_split.local_batch_split_reason(x_in, mesh, config)
    if split_reason is not None:
      batch_split.warn_fallback(f"{type(layers).__name__} ({length} blocks)", split_reason)
      return None
  x_leaves, x_treedef = jax.tree_util.tree_flatten(x_in)
  x_pspecs = [batch_split._infer_activation_pspec(t, mesh, config) for t in x_leaves]
  try:
    x_halves = [batch_split._split_array_microbatches(t, p, mesh, check_vma) for t, p in zip(x_leaves, x_pspecs)]
  except ValueError as e:
    batch_split.warn_fallback(f"{type(layers).__name__}", str(e))
    return None
  x0_in = jax.tree_util.tree_unflatten(x_treedef, [h[0] for h in x_halves])
  x1_in = jax.tree_util.tree_unflatten(x_treedef, [h[1] for h in x_halves])
  x_pspec = x_pspecs[0]
  x_ref = x_leaves[0]

  (
      args_leaves,
      args_treedef,
      kwargs_leaves,
      kwargs_treedef,
      (mb0_args_leaves, mb1_args_leaves, static_args_leaves),
      (mb0_kwargs_leaves, mb1_kwargs_leaves, static_kwargs_leaves),
  ) = batch_split._split_args_or_fallback(layers, x_ref, args, valid_kwargs, mesh, config, check_vma)
  if args_leaves is None:
    return None
  lb_weights_fn = None
  if config.load_balance_loss_weight > 0.0:
    lb_weights_fn = batch_split.make_lb_microbatch_weights_fn(
        layers.__class__, config, x_ref, args, valid_kwargs, args_leaves, kwargs_leaves
    )

  # Group consecutive sub-layers with identical structure (`[length, sizes[i], ...]`), preserving param_scan_axis on return.
  groups = []  # [graphdef, p_treedef, s_treedef, [p_leaves...], [s_leaves...], [stage_idx...], orig_scan_ranks]
  scan_axis = config.param_scan_axis
  for stage_idx, (stage_graphdef, p, s) in enumerate(stages):
    orig_p_leaves, _ = jax.tree_util.tree_flatten(p)
    p, s = fsdp_prefetch._layer_major(p, s, scan_axis, length)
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
        g[5].append(stage_idx)
        continue
    groups.append(
        [stage_graphdef, p_treedef, s_treedef, [p_leaves], [s_leaves], [stage_idx], [x.ndim for x in orig_p_leaves]]
    )

  def stack_sublayers(per_sublayer):
    return tuple(jnp.stack(xs, axis=1) for xs in zip(*per_sublayer))

  bwd_box = {}

  def bwd_cache(build=None):
    if build is not None:
      bwd_box["bundles"] = build()
    if "bundles" not in bwd_box:
      raise RuntimeError("batch_split_inhomogeneous backward bundles were not populated during forward trace.")
    return bwd_box["bundles"]

  sparse_core_id = fsdp_prefetch._default_sparse_core_id(mesh)
  dcn_axes = fsdp_prefetch._dcn_mesh_axes(mesh, config)
  meta_axes = tuple(dict.fromkeys((metadata_axis_name, "layers", "local_layers")))
  ragged_a2a = batch_split_auto.uses_ragged_a2a(config)
  te_moe = batch_split_auto.uses_te_moe(config)
  offload_layer_inputs = batch_split._should_offload_layer_inputs(config)
  engine_remat_policy = fsdp_prefetch._keep_layer_inputs_on_device(remat_policy) if offload_layer_inputs else remat_policy
  block_project_keys = None
  try:
    if stage_info[0] == "named":
      names = _named_sublayer_names(layers)
      block_project_keys = _auto_check_composition(
          layers,
          names,
          length,
          scan_axis,
          metadata_axis_name,
          x0_in,
          (
              (mb0_args_leaves, tuple(static_args_leaves), args_treedef),
              (mb0_kwargs_leaves, tuple(static_kwargs_leaves), kwargs_treedef),
          ),
      )
    auto_units = [
        batch_split_auto.AutoUnit(
            f"{type(layers).__name__}[g{gi}]",
            config,
            "nested",
            allow_carry_growth=(len(g[3]) == 1 and block_project_keys is not None),
        )
        for gi, g in enumerate(groups)
    ]
    cur_x = x0_in
    group_x_samples = []
    for gi, (g, unit) in enumerate(zip(groups, auto_units)):
      group_x_samples.append(cur_x)
      plan_gctx = _GroupCtx(
          mesh=mesh,
          shard_mode=config.shard_mode,
          debug_sharding=config.debug_sharding,
          metadata_axis_name=metadata_axis_name,
          static_args_leaves=tuple(static_args_leaves),
          static_kwargs_leaves=tuple(static_kwargs_leaves),
          params_treedef=g[1],
          state_treedef=g[2],
          args_treedef=args_treedef,
          kwargs_treedef=kwargs_treedef,
          use_fsdp_prefetch=use_fsdp_prefetch,
          defer_grad_reduce_scatter=bool(getattr(config, "prefetch_fsdp_defer_grad_reduce_scatter", False))
          and use_fsdp_prefetch,
          offload_layer_inputs=offload_layer_inputs,
          sparse_core_id=sparse_core_id,
          dcn_axes=dcn_axes,
          remat_policy=engine_remat_policy,
          prevent_cse=prevent_cse,
          replicated_red_axes=(),
          lb_weights_fn=lb_weights_fn,
          auto=unit,
          ragged_a2a=ragged_a2a,
          te_moe=te_moe,
      )
      cur_x = _auto_eager_plan_group(g, stack_sublayers, cur_x, mb0_args_leaves, mb0_kwargs_leaves, plan_gctx)
  except batch_split_auto.AutoFallback as e:
    batch_split.warn_fallback(f"{type(layers).__name__} ({length} blocks)", str(e))
    return None
  for unit in auto_units:
    max_logging.info(f"enable_batch_split: {unit.name} plan {unit.main.summary}")

  group_rep_red_axes = []
  for g, x_samp, unit in zip(groups, group_x_samples, auto_units):
    if use_fsdp_prefetch and config.shard_mode == ShardMode.EXPLICIT:
      p0_leaves = g[3][0]
      layer_shardings_probe = [fsdp_prefetch._per_layer_sharding(p, mesh) for p in p0_leaves]
      p0_sds_leaves = [
          jax.ShapeDtypeStruct(p.shape[1:] if getattr(p, "ndim", 0) > 0 else p.shape, p.dtype, sharding=s)
          for p, s in zip(p0_leaves, layer_shardings_probe)
      ]
      s0_sds_tree = jax.eval_shape(
          lambda sl, td=g[2]: fsdp_prefetch._slice_at(jax.tree_util.tree_unflatten(td, sl), 0), g[4][0]
      )
      rep_ax = batch_split._probe_replicated_reduction_axes(
          per_layer_params_leaves=p0_sds_leaves,
          params_treedef=g[1],
          layer_shardings=layer_shardings_probe,
          s0_tree=s0_sds_tree,
          x0_sample=x_samp,
          mb0_args_leaves=mb0_args_leaves,
          mb0_kwargs_leaves=mb0_kwargs_leaves,
          static_args_leaves=tuple(static_args_leaves),
          static_kwargs_leaves=tuple(static_kwargs_leaves),
          args_treedef=args_treedef,
          kwargs_treedef=kwargs_treedef,
          graphdef=g[0],
          mesh=mesh,
          shard_mode=config.shard_mode,
          debug_sharding=config.debug_sharding,
          sparse_core_id=sparse_core_id,
          x_pspec=x_pspec,
          dcn_axes=dcn_axes,
          metadata_axis_names=meta_axes,
          auto=unit,
          te_moe=te_moe,
      )
    else:
      rep_ax = ()
    group_rep_red_axes.append(rep_ax)

  ctxs = tuple(
      _GroupCtx(
          mesh=mesh,
          shard_mode=config.shard_mode,
          debug_sharding=config.debug_sharding,
          metadata_axis_name=metadata_axis_name,
          static_args_leaves=tuple(static_args_leaves),
          static_kwargs_leaves=tuple(static_kwargs_leaves),
          params_treedef=g[1],
          state_treedef=g[2],
          args_treedef=args_treedef,
          kwargs_treedef=kwargs_treedef,
          use_fsdp_prefetch=use_fsdp_prefetch,
          defer_grad_reduce_scatter=bool(getattr(config, "prefetch_fsdp_defer_grad_reduce_scatter", False))
          and use_fsdp_prefetch,
          offload_layer_inputs=offload_layer_inputs,
          sparse_core_id=sparse_core_id,
          dcn_axes=dcn_axes,
          remat_policy=engine_remat_policy,
          prevent_cse=prevent_cse,
          replicated_red_axes=rep_ax,
          lb_weights_fn=lb_weights_fn,
          auto=unit,
          ragged_a2a=ragged_a2a,
          te_moe=te_moe,
      )
      for g, rep_ax, unit in zip(groups, group_rep_red_axes, auto_units)
  )

  x0_final, x1_final, lb_all, bias_all = _custom_vjp_nested_batch_split(
      tuple(g[0] for g in groups),
      x0_in,
      x1_in,
      tuple(stack_sublayers(g[3]) for g in groups),
      tuple(stack_sublayers(g[4]) for g in groups),
      tuple(mb0_args_leaves),
      tuple(mb0_kwargs_leaves),
      tuple(mb1_args_leaves),
      tuple(mb1_kwargs_leaves),
      length,
      ctxs,
      tuple(len(g[3]) for g in groups),
      bwd_cache,
      block_project_keys,
  )

  final_y = jax.tree.map(
      lambda a, b: batch_split._merge_array_microbatches(
          a, b, batch_split._infer_activation_pspec(a, mesh, config), mesh, check_vma
      ),
      x0_final,
      x1_final,
  )
  overflow_all = tuple(None if b is None else b[1] for b in bias_all)
  te_cap_all = tuple(None if b is None else b[2] for b in bias_all)
  bias_all = tuple(None if b is None else b[0] for b in bias_all)
  _sow_inhomogeneous_aux(
      layers, config, stage_info, [g[5] for g in groups], lb_all, bias_all, ctxs=ctxs, te_cap_all=te_cap_all
  )
  # Same per-device flags as the regular path's `moe_has_overflow` (moe_dropless_fallback='step' replays on them).
  if any(ov is not None for ov in overflow_all):
    if hasattr(layers, "moe_has_overflow"):
      delattr(layers, "moe_has_overflow")
    for ov in overflow_all:
      if ov is not None:
        layers.sow(nnx.Intermediate, "moe_has_overflow", ov)
  return final_y, layers, None
