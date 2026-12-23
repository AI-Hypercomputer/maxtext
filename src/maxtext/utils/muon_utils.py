# Copyright 2023–2025 Google LLC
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


"""Utilities for Muon optimizer integration and dimension number generation.

This module provides functions to automatically generate MuonDimensionNumbers
for various MaxText models. These dimension numbers are crucial for the Muon
optimizer to correctly apply its update rules.

This module can also be run as a script to inspect the generated dimension
numbers for a specific model. Example:
  python3 -m maxtext.utils.muon_utils qwen3-4b True
"""

import collections.abc
import os
import sys
from typing import Any, Optional, Tuple

from flax import nnx
import jax
from maxtext.common.common_types import DecoderBlockType
from maxtext.configs import pyconfig
from maxtext.utils.globals import MAXTEXT_PKG_DIR
from maxtext.utils import maxtext_utils, model_creation_utils
from optax.contrib._muon import MuonDimensionNumbers as mdn


def _is_path_contain_any(tuples, path):
  """Checks if any element in 'tuples' is present in 'path'."""
  return any(x in path for x in tuples)


# Parameters excluded from Muon updates (e.g. 1D norms, embeddings, scalars)
EXCLUDED_SUBSTRINGS = (
    "scale",
    "embedding",
    "logits_dense",
    "lm_head",
    "post_beta",
    "pre_beta",
    "res_beta",
    "hc_base",
    "hc_attn_base",  # DeepSeek-V4.1 hyper-connection biases (2D when scanned)
    "hc_ffn_base",
    "confidence_head",
    "sinks",
    "tid2eid",
    "A_log",
    "dt_bias",
    "conv1d",
    "shared_expert_gate",
    "residual_gate",
    "res_proj",
    "pos_embed",
    "_ape",
    "patch_embed",
)

EXCLUDED_EXACT_SEGMENTS = {
    "bias",
    "a_log",
    "w_conv",
    "c_b",
    "c_g",
    "c_w",
    "c_q",
    "c_f",
    "gamma_stat",
    "w_rms",
}

# Exact-segment pairs whose joint presence excludes a parameter (e.g. the DeepSeek-V4.1 engram lookup tables
# `.../engram/embed`), without excluding unrelated parameters that merely share one of the names.
# The engram `q_weight` / `k_weight` are elementwise gating scales ([hc, dim]), not projections.
EXCLUDED_EXACT_SEGMENT_PAIRS = (
    ("engram", "embed"),
    ("engram", "q_weight"),
    ("engram", "k_weight"),
    ("markov_head", "embed"),
    ("markov_head", "head"),
)

# Attention module identifiers and tensor projection names that require
# head-aware (3D/4D) dimension specifications.
ATTENTION_BLOCK_NAMES = (
    "self_attention",
    "full_attention",
    "attention",
    "self_attn",
    "attn",
    "attention_mla",
    "GptOssAttention",
)

ATTENTION_QKV_NAMES = (
    "query",
    "key",
    "value",
    "wq_b",
    "wkv_b",
    "wkv",
    "in_proj_qkv",
)

# Flat 2D linear-attention Q/K/V projections (e.g. Kimi-K3 KDA `[emb_dim, num_heads * head_dim]`).
# Under Per-Head Muon (`muon_per_head_qkv=True`), their output axis is split into `num_heads` blocks.
KDA_QKV_NAMES = (
    "q_proj",
    "k_proj",
    "v_proj",
)

ATTENTION_OUT_NAMES = ("out", "out_proj")

# Output-gate projections. Head-expanded (3D unscanned / 4D scanned) in MLA, Muse-Spark GQA, and Muir, e.g. Kimi-K3
# `g_proj` / HY4 `gate_proj` `[emb_dim, num_heads, v_head_dim]`, Muse-Spark `gate_proj`
# `[emb_dim, num_heads, head_dim]`, and Muir `gate_up_*` `[rank, num_heads, head_dim]`; flat 2D in linear-attention
# blocks (KDA), which keep the standard mapping.
ATTENTION_GATE_NAMES = ("g_proj", "gate_proj", "gate_up_f", "gate_up_b", "gate_up_g", "gate_up_w", "gate_up_q")

# Path entries of scanned decoder stacks (the scanned layer axis sits at `param_scan_axis`).
SCANNED_LAYER_NAMES = ("layers", "scanned_blocks", "dense_layers", "moe_layers")

MOE_BLOCK_NAMES = (
    "MoeBlock_0",
    "moe_block",
    "routed_experts",
    "GptOssMlp",
    "routed_moe",
    "experts",
    "block_sparse_moe",
)

# Logical axis name of the inner scan of a nested block scan (gemma4, qwen3-next). Its layers are stacked on the axis
# right after the outer block scan's `param_scan_axis`.
NESTED_SCAN_AXIS_NAME = "local_layers"


def _is_excluded_path(path: Tuple[str, ...]) -> bool:
  """Returns True if `path` matches Muon's parameter exclusion rules."""
  return any(
      segment in EXCLUDED_EXACT_SEGMENTS
      or (segment.endswith("bias") and segment != "position_bias")
      or "norm" in segment.lower()
      or any(x in segment for x in EXCLUDED_SUBSTRINGS)
      for segment in path
  ) or any(a in path and b in path for a, b in EXCLUDED_EXACT_SEGMENT_PAIRS)


def is_prefused_moe_wi_path(path: Tuple[str, ...], shape: Optional[Tuple[int, ...]] = None) -> bool:
  """Returns True if `path` identifies a routed MoE pre-fused `wi = [wi_0 | wi_1]` tensor."""
  if shape is not None and len(shape) < 2:
    return False
  if not path or path[-1] != "wi" or _is_excluded_path(path):
    return False
  return _is_path_contain_any(MOE_BLOCK_NAMES, path) and not _is_path_contain_any(
      ("shared_experts", "shared_expert"), path
  )


def layers_all_stacked(config) -> Optional[bool]:
  """Whether every attention parameter of `config`'s model carries a layer axis (True), none does (False), or
  unknown (None: `transform_logic` then guesses from the shape alone).

  Only reported where it is certain: DeepSeek-V4.1 stacks every decoder layer under `scan_layers` (single-layer
  segments too) and has no unscanned extras such as MTP layers.
  """
  if config is None or getattr(config, "decoder_block", None) != DecoderBlockType.DEEPSEEK41:
    return None
  return bool(config.scan_layers)


def is_per_head_qkv_enabled(config) -> bool:
  """Returns True iff `config.muon_per_head_qkv` is an explicit boolean `True`."""
  val = getattr(config, "muon_per_head_qkv", False)
  return isinstance(val, bool) and val


def _is_kimi_linear_config(config) -> bool:
  """Returns True iff `config.decoder_block` selects Kimi-K3 (`DecoderBlockType.KIMI_LINEAR`)."""
  decoder_block = getattr(config, "decoder_block", None)
  return decoder_block in (DecoderBlockType.KIMI_LINEAR, DecoderBlockType.KIMI_LINEAR.value)


def _get_positive_int_attr(config, *names: str) -> Optional[int]:
  for name in names:
    val = getattr(config, name, None)
    if isinstance(val, int) and not isinstance(val, bool) and val > 0:
      return val
  return None


def get_split_output_chunks(
    path: Tuple[str, ...],
    shape: Optional[Tuple[int, ...]] = None,
    config=None,
) -> int:
  """Returns the number of independent output blocks concatenated along `output_axis`."""
  if shape is not None and len(shape) < 2:
    return 1
  if _is_excluded_path(path):
    return 1
  if is_prefuse_moe_weights_enabled(config) and is_prefused_moe_wi_path(path, shape=shape):
    return 2
  if is_per_head_qkv_enabled(config) and _is_path_contain_any(ATTENTION_BLOCK_NAMES, path):
    # MLA wkv_b packs [K_nope | V] along the last dim per head: split into 2 independent blocks.
    if "wkv_b" in path and (shape is None or len(shape) > 2):
      qk_nope = _get_positive_int_attr(config, "qk_nope_head_dim")
      v_dim = _get_positive_int_attr(config, "v_head_dim")
      if qk_nope is not None and v_dim is not None and qk_nope != v_dim:
        raise ValueError(
            "Per-Head Muon splitting of MLA wkv_b requires qk_nope_head_dim == v_head_dim," f" got {qk_nope} and {v_dim}."
        )
      return 2
    # KDA q_proj/k_proj/v_proj are flat [emb_dim, (num_layers,) num_heads * head_dim]: split into `num_heads`.
    # Scoped to KIMI_LINEAR (excluding indexer/csa_compressor blocks such as DeepSeek-V4's indexer q_proj).
    if (
        _is_kimi_linear_config(config)
        and _is_path_contain_any(KDA_QKV_NAMES, path)
        and not _is_path_contain_any(("indexer", "csa_compressor"), path)
    ):
      num_heads = _get_positive_int_attr(config, "num_query_heads", "base_num_query_heads")
      if num_heads is not None and num_heads > 1:
        return num_heads
  return 1


def transform_logic(
    path: Tuple[str, ...],
    shape: Optional[Tuple[int, ...]] = None,
    include_routers: bool = True,
    scan_layers: Optional[bool] = None,
    per_head_qkv: bool = False,
    *,
    num_scan_axes: Optional[int] = None,
) -> Optional[mdn]:
  """Determines Muon dimension numbers based on parameter path and shape.

  This function maps a parameter's hierarchical path within the model
  to its corresponding MuonDimensionNumbers (mdn) specifying the reduction
  and output axes for 2D matrix orthogonalization.

  The returned axes index the parameter's feature axes only: axis 0 is the
  first feature axis and negative axes count back from the last, as if the
  layer-scan axes were absent. Shapes are written below with the scanned layer
  axis in parentheses, e.g. [in_features, (num_layers), out_features]; where
  that axis really sits depends on `param_scan_axis`, and
  `get_muon_weight_dimension_numbers` maps the axes onto it with
  `to_stacked_layout`. Callers passing a bare shape must lay it out with the
  layer axis right after the first feature axis (`param_scan_axis = 1`), where
  the two views coincide:
    - Standard weights / MLPs: [in_features, (num_layers), out_features]
    - Attention QKV: [in_features, (num_layers), num_heads, head_dim]
    - Attention Out: [num_heads, (num_layers), head_dim, out_features]
    - MoE routed experts: [num_experts, (num_layers), in_features, out_features]
    - Grouped linear (o_a_proj): [o_groups, (num_layers), in_features_per_group,
      out_features_per_group]

  Strategy:
    1. Exclusions: Non-matrix, 1D, scalar, embedding, or state-space parameters
       are excluded (returns None) and optimized via AdamW.
    2. MoE Routed Experts: [num_experts, ..., in_features, out_features]
       map to reduction axis (-2,) and output axis (-1,).
       Note: gate.kernel is [in_features, (num_layers), num_experts] and uses
       standard (0,) and (-1,).
    3. Grouped Linear: [n_groups, ..., in_features_per_group,
       out_features_per_group] maps to reduction axis (-2,) and output axis
       (-1,).
    4. Head-expanded Attention: QKV and Output projections with 3D+ shapes
       map to head-aware reduction and output axes:
       - QKV: reduction (0,), output (-1,) if per_head_qkv else (-2, -1)
       - MLA output gate (g_proj): reduction (0,), output (-2, -1)
       - Out (unflattened): reduction (0, -2), output (-1,)
    5. Standard Weights: Default 2D matrix mapping (0,) and (-1,) for MLPs,
       GDN, shared experts, MHC alpha projections, and dense projections.

  Args:
    path: Tuple of strings representing the parameter's hierarchical path.
    shape: Optional shape tuple of the parameter tensor.
    include_routers: Whether to apply Muon updates to MoE router matrices. If
      False, router weights return None and are optimized with AdamW.
    scan_layers: Whether `shape` includes a layer-scan axis, if known (see
      `layers_all_stacked`); None keeps the shape-only heuristics.
    per_head_qkv: Whether to orthogonalize head-expanded (3D+) attention QKV
      projections independently per attention head (leaving `out` flattened
      across heads). Fused-last-axis projections (e.g. MLA `wkv_b`/`wq_b` or
      gated Qwen3-hybrid `query`) are orthogonalized per head over their fused
      last axis.

  Returns:
    An instance of `optax.contrib.MuonDimensionNumbers` if a valid mapping is
    found, or `None` if the parameter is excluded from Muon updates.
  """
  # Exclude 1D / scalar parameters
  if shape is not None and len(shape) < 2:
    return None

  # Exclude non-matrix parameters, embeddings, biases, and normalization
  if _is_excluded_path(path):
    return None

  per_layer_ndim = (
      None if shape is None else len(shape) - (num_scan_axes if num_scan_axes is not None else (1 if scan_layers else 0))
  )

  # MoE routed expert weights: 3D [E, in, out] / 4D fused [E, D, 2, M] (plus optional scan axis).
  if _is_path_contain_any(MOE_BLOCK_NAMES, path) and not _is_path_contain_any(("shared_experts", "shared_expert"), path):
    if "gate_up_proj" in path:
      if shape is not None and (per_layer_ndim is None or per_layer_ndim >= 4) and len(shape) >= 4 and shape[-2] == 2:
        return mdn((-3,), (-1,))
      return mdn((-2,), (-1,))
    if _is_path_contain_any(("wi", "wi_0", "wi_1", "wo", "down_proj"), path):
      return mdn((-2,), (-1,))
    # MoE router weights (e.g. gate.kernel): [in_features, (num_layers), num_experts]
    if _is_path_contain_any(("gate", "router"), path):
      return mdn((0,), (-1,)) if include_routers else None
  if any(path[i] == "mlp" and path[i + 1] == "gate" for i in range(len(path) - 2)) and not _is_path_contain_any(
      ("shared_experts", "shared_expert"), path
  ):
    return mdn((0,), (-1,)) if include_routers else None

  # Block-diagonal grouped linear layer (e.g. DeepSeek-V4 attention output projection):
  # [n_groups, (num_layers), in_features_per_group, out_features_per_group] -> reduce (-2,), output (-1,)
  if "o_a_proj" in path:
    return mdn((-2,), (-1,))

  # Head-expanded attention projections (3D unscanned, 4D scanned, or 5D nested-scanned). With `scan_layers` or
  # `num_scan_axes` known, the layer axes are not counted, so 2D projections (e.g. `wkv` or `indexer.wq_b` in
  # scanned stacks) stay 2D matrices instead of folding a layer/feature axis into the output.
  if _is_path_contain_any(ATTENTION_BLOCK_NAMES, path) and (per_layer_ndim is None or per_layer_ndim > 2):
    if _is_path_contain_any(ATTENTION_QKV_NAMES, path):
      # [in_features, (num_layers), num_heads, head_dim] (or [in_features, (num_layers), num_heads, 3, head_dim]
      # for fused Muir `in_proj_qkv`):
      # - Per-Head Muon: leave head (and Q/K/V) axes as batch axes -> reduce (0,), output (-1,)
      # - Standard Muon: flatten head axes into output -> reduce (0,), output (-3, -2, -1) or (-2, -1)
      if per_head_qkv:
        return mdn((0,), (-1,))
      has_scan_info = scan_layers is not None or num_scan_axes is not None
      if "in_proj_qkv" in path and (
          shape is None
          or (has_scan_info and per_layer_ndim == 4)
          or (
              not has_scan_info
              and (len(shape) >= 5 or (len(shape) == 4 and not _is_path_contain_any(SCANNED_LAYER_NAMES, path)))
          )
      ):
        return mdn((0,), (-3, -2, -1))
      return mdn((0,), (-2, -1))
    if (
        shape is not None
        and _is_path_contain_any(ATTENTION_GATE_NAMES, path)
        and (len(shape) == 4 or (len(shape) == 3 and not _is_path_contain_any(SCANNED_LAYER_NAMES, path)))
    ):
      # Head-expanded MLA output gate: [in_features, (num_layers), num_heads, head_dim] -> reduce (0,), output
      # (-2, -1). A 3D gate under a scanned stack is a flat 2D projection with a layer axis (e.g. KDA `g_proj`,
      # Ming), which falls through to the standard mapping so layers are orthogonalized independently.
      return mdn((0,), (-2, -1))
    if _is_path_contain_any(ATTENTION_OUT_NAMES, path):
      # Standard attention out projection: [num_heads, (num_layers), head_dim, out_features] -> reduce (0, -2), output (-1,)
      # Note: Qwen3-Next flattens heads into a 2D projection (in_features = num_heads * head_dim),
      # so its out projection is a standard 2D matrix [in_features, (num_layers), out_features] -> reduce (0,), output (-1,)
      # Kimi-K3's scanned KDA `out` is a flat [in_features, num_layers, out_features] projection: standard mapping.
      is_scanned_flat_3d = shape is not None and len(shape) == 3 and "scanned_blocks" in path
      if "out_proj" in path:
        is_head_expanded_out = _is_path_contain_any(("self_attention",), path)
      else:
        is_head_expanded_out = _is_path_contain_any(("self_attention", "self_attn", "attn", "GptOssAttention"), path) or (
            shape is not None and len(shape) == 4
        )
      if not is_scanned_flat_3d and is_head_expanded_out:
        return mdn((0, -2), (-1,))

  # Standard 2D matrix weights (dense MLPs, shared experts, GDN, MHC alpha, dense projections, router weights)
  # [in_features, (num_layers), out_features] -> reduce (0,), output (-1,)
  return mdn((0,), (-1,))


def get_scan_axes(variable) -> Tuple[int, ...]:
  """Returns the axes of a scanned NNX variable that stack layers rather than hold features.

  A scanned stack records its layer axis in the variable metadata (`param_scan_axis`,
  see `nnx_scan.create_scanned_layers`); a nested block scan stacks its local layers on
  the axis right after it. Unscanned variables have no scan axes.
  """
  metadata = variable.get_metadata() if hasattr(variable, "get_metadata") else {}
  if nnx.PARTITION_NAME not in metadata or "param_scan_axis" not in metadata:
    return ()
  ndim = getattr(variable.get_value(), "ndim", 0)
  # Stacks too low-rank to hold param_scan_axis keep their layer axis in front.
  scan_axis = metadata["param_scan_axis"] if ndim > metadata["param_scan_axis"] else 0
  logical_axes = next(
      (
          axes
          for key in ("sharding_names", "out_sharding", "sharding")
          if isinstance(axes := metadata.get(key), (tuple, list))
      ),
      (),
  )
  # Each scan overwrites the partition name but adds its axis to the logical axes, so a `local_layers` axis
  # under another partition name was stacked again by an outer scan. A leaf still named `local_layers` (e.g. in
  # the unscanned remainder block) carries only the inner axis.
  nested = metadata[nnx.PARTITION_NAME] != NESTED_SCAN_AXIS_NAME and NESTED_SCAN_AXIS_NAME in logical_axes
  return (scan_axis, scan_axis + 1) if nested and ndim > scan_axis + 1 else (scan_axis,)


def to_stacked_layout(dim_num: Optional[mdn], ndim: int, scan_axes: Tuple[int, ...]) -> Optional[mdn]:
  """Maps dimension numbers over a parameter's feature axes onto its stacked layout.

  `transform_logic` indexes the feature axes alone. With the layer-scan axes
  `scan_axes` interleaved among them, feature axis `i` lives at the `i`-th
  position that is not a scan axis; negative axes stay negative. A stack of
  vectors has no matrix to map onto and is left as the stacked matrix it is.
  """
  feature_axes = [axis for axis in range(ndim) if axis not in scan_axes]
  if dim_num is None or not scan_axes or len(feature_axes) < 2:
    return dim_num

  def remap(axes):
    return tuple(feature_axes[axis] - (ndim if axis < 0 else 0) for axis in axes)

  return mdn(remap(dim_num.reduction_axis), remap(dim_num.output_axis))


def get_transform_kwargs(config=None) -> dict[str, Any]:
  """Extracts `transform_logic` keyword arguments from a MaxText config."""
  if config is None:
    return {"include_routers": True, "scan_layers": None, "per_head_qkv": False}
  include_routers = getattr(config, "muon_include_routers", True)
  return {
      "include_routers": (include_routers if isinstance(include_routers, bool) else True),
      "scan_layers": layers_all_stacked(config),
      "per_head_qkv": is_per_head_qkv_enabled(config),
  }


def get_stacked_dimension_numbers(
    path: Tuple[str, ...],
    shape: Optional[Tuple[int, ...]],
    scan_axes: Tuple[int, ...],
    **transform_kwargs,
) -> Optional[mdn]:
  """Returns Muon dimension numbers in the stacked layout; shared by Optax and MaxText Muon.

  Split mHC alphas `[k, d, n]` (`mhc_split_axis_contraction`) are detected by rank, not
  config, and contracted as one `(k*d) x n` matrix like the flat `[k*d, n]` layout.
  """
  n_features = len(shape or ()) - len(scan_axes)
  if shape is not None and n_features < 2:
    return None
  if (
      n_features > 2
      and _is_path_contain_any(("mhc_attention", "mhc_mlp"), path)
      and _is_path_contain_any(("pre_alpha", "post_alpha", "res_alpha"), path)
  ):
    dim_num = mdn(tuple(range(n_features - 1)), (-1,))
  else:
    # Unscanned blocks inside a scanned model (e.g. DSpark `dspark_block`) have empty scan_axes.
    leaf_scan_layers = bool(scan_axes) if transform_kwargs.get("scan_layers") else transform_kwargs.get("scan_layers")
    leaf_transform_kwargs = (
        {**transform_kwargs, "scan_layers": leaf_scan_layers} if "scan_layers" in transform_kwargs else transform_kwargs
    )
    dim_num = transform_logic(path, shape=shape, num_scan_axes=len(scan_axes), **leaf_transform_kwargs)
  return to_stacked_layout(dim_num, len(shape or ()), scan_axes)


def get_transform_tree(tree, path=(), include_routers: bool = True, per_head_qkv: bool = False):
  """Recursively extracts `MuonDimensionNumbers` for Linen abstract parameters."""
  if isinstance(tree, (dict, collections.abc.Mapping)) or hasattr(tree, "items"):
    return {
        k: get_transform_tree(v, path=path + (k,), include_routers=include_routers, per_head_qkv=per_head_qkv)
        for k, v in tree.items()
    }
  else:
    val = getattr(tree, "value", tree)
    val_shape = getattr(val, "shape", None)
    return transform_logic(path, shape=val_shape, include_routers=include_routers, per_head_qkv=per_head_qkv)


def get_muon_weight_dimension_numbers(model, config=None, verbose=False):
  """Extracts a matching pytree of `MuonDimensionNumbers` from a model."""
  transform_kwargs = get_transform_kwargs(config)
  _, abstract_param, _ = nnx.split(model, nnx.Param, ...)

  def apply_transform_nnx(path: Tuple[jax.tree_util.KeyEntry, ...], variable):
    # Convert jax.tree_util.KeyEntry path to Tuple[str, ...]
    path_strings = tuple(str(p.key) for p in path if isinstance(p, jax.tree_util.DictKey))
    val_shape = getattr(variable.get_value(), "shape", None)
    return get_stacked_dimension_numbers(path_strings, val_shape, get_scan_axes(variable), **transform_kwargs)

  # Map over whole variables so each one's scan metadata is at hand; the result is an nnx.State
  # with the same structure, holding the mdn result in place of each Param.
  muon_weight_dimension_numbers = jax.tree.map_with_path(
      apply_transform_nnx, abstract_param, is_leaf=lambda x: isinstance(x, nnx.Variable)
  )

  if verbose:
    _print_structure_debug(
        abstract_param,
        muon_weight_dimension_numbers,
        split_output_chunks=get_split_output_chunks_tree(model, config),
    )
  return muon_weight_dimension_numbers


def is_prefuse_moe_weights_enabled(config) -> bool:
  """Returns True iff `config.prefuse_moe_weights` is an explicit boolean `True`."""
  val = getattr(config, "prefuse_moe_weights", False)
  return isinstance(val, bool) and val


def get_split_output_chunks_tree(model, config=None):
  """Returns an `nnx.State` of `split_output_chunks` ints (> 1 where split), or `None` if all leaves are 1."""
  if not isinstance(model, nnx.Module):
    return None
  if not (is_prefuse_moe_weights_enabled(config) or is_per_head_qkv_enabled(config)):
    return None
  _, abstract_param, _ = nnx.split(model, nnx.Param, ...)

  def split_leaf(path: Tuple[jax.tree_util.KeyEntry, ...], variable):
    path_strings = tuple(str(p.key) for p in path if isinstance(p, jax.tree_util.DictKey))
    val_shape = getattr(variable.get_value(), "shape", None)
    return get_split_output_chunks(path_strings, shape=val_shape, config=config)

  chunks = jax.tree.map_with_path(split_leaf, abstract_param, is_leaf=lambda x: isinstance(x, nnx.Variable))
  if not any(c > 1 for c in jax.tree.leaves(chunks)):
    return None
  return chunks


def _print_structure_debug(abstract_param, muon_weight_dimension_numbers, split_output_chunks=None):
  """Prints the model structure and the resulting Muon config."""

  def get_leaf_info(leaf):
    if isinstance(leaf, jax.ShapeDtypeStruct):
      return {"shape": leaf.shape}
    return {"shape": "N/A"}

  info_tree = jax.tree_util.tree_map(get_leaf_info, abstract_param, is_leaf=lambda x: isinstance(x, jax.ShapeDtypeStruct))
  print(f"\n=== Model Structure ===\n{info_tree}")
  print(f"\n=== Muon Dimension Numbers ===\n{muon_weight_dimension_numbers}")
  if split_output_chunks is not None:
    print(f"\n=== Muon Split Output Chunks ===\n{split_output_chunks}")
  print("\nIs this reasonable?")


def get_model_mdn(
    model_name,
    scan_layers=True,
    verbose=False,
    include_routers=True,
    param_scan_axis=None,
    per_head_qkv=False,
):
  """Initializes a model and retrieves its Muon dimension numbers.

  This function sets up the configuration for a given model, initializes the
  transformer model, and then extracts the Muon dimension numbers for the
  model's
  weights. It can optionally print verbose debug information.

  Args:
    model_name: The name of the model to be initialized.
    scan_layers: Whether to use layer scanning in the model configuration.
    verbose: If True, prints detailed debugging information about the model
      structure and Muon dimension numbers.
    include_routers: Whether to apply Muon updates to MoE router matrices.
    param_scan_axis: The layer axis of scanned parameters; the config default if
      None.
    per_head_qkv: Whether to orthogonalize head-expanded (3D+) attention QKV
      projections independently per attention head.

  Returns:
    A tree structure containing the Muon dimension numbers for the model's
    parameters.
  """
  # Setup config
  argv = [
      None,
      os.path.join(MAXTEXT_PKG_DIR, "configs", "base.yml"),
      f"model_name={model_name}",
      f"scan_layers={scan_layers}",
      "attention=dot_product",
      f"muon_include_routers={include_routers}",
      f"muon_per_head_qkv={per_head_qkv}",
      "skip_jax_distributed_system=True",
  ]
  if param_scan_axis is not None:
    argv.append(f"param_scan_axis={param_scan_axis}")
  config = pyconfig.initialize(argv)
  # Setup model
  devices_array = maxtext_utils.create_device_mesh(config)
  mesh = jax.sharding.Mesh(devices_array, config.mesh_axes)
  _, model = model_creation_utils.create_nnx_abstract_model(config, mesh)
  # Get dimension number
  muon_weight_dimension_numbers = get_muon_weight_dimension_numbers(model, config, verbose=verbose)
  return {"params": nnx.to_pure_dict(muon_weight_dimension_numbers)}


if __name__ == "__main__":
  if len(sys.argv) not in (3, 4, 5):
    print(
        "Usage: python3 -m maxtext.utils.muon_utils <model_name> <scan_layers:True/False>"
        " [include_routers:True/False] [per_head_qkv:True/False]"
    )
    sys.exit(1)
  model_name_arg = sys.argv[1]
  scan_layers_arg = sys.argv[2].lower() == "true"
  include_routers_arg = sys.argv[3].lower() == "true" if len(sys.argv) >= 4 else True
  per_head_qkv_arg = sys.argv[4].lower() == "true" if len(sys.argv) == 5 else False
  get_model_mdn(
      model_name_arg,
      scan_layers_arg,
      verbose=True,
      include_routers=include_routers_arg,
      per_head_qkv=per_head_qkv_arg,
  )
