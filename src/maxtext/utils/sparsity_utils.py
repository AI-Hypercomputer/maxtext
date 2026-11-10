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

"""Helpers for selective-layer N:M weight sparsity.

These helpers are shared by config validation, Qwix rule construction,
checkpoint export and initial weight sparsification so that every code path
selects the same layers and parameters.
"""

import dataclasses
import functools
import inspect
import re
from typing import Protocol

import jax
import jax.numpy as jnp
from qwix._src.core import sparsity

_QWIX_MASK_SUPPORTS_AXIS = "axis" in inspect.signature(sparsity.get_sparsity_mask).parameters

# Decoder layer weights in Hugging Face checkpoints, e.g.
# "model.layers.3.mlp.down_proj.weight",
# "model.language_model.layers.3.self_attn.q_proj.weight" (Gemma 4),
# "thinker.model.layers.3.mlp.down_proj.weight" (Qwen3-Omni),
# "language_model.model.layers.3.self_attn.q_proj.weight" (Kimi-K3 / Llama 4), or
# "layers.3.ffn.experts.0.w1.weight" (DeepSeek-V4).
_HF_DECODER_LAYER_RE = re.compile(
    r"^(?:(?:thinker\.)?model\.(?:language_model\.)?|language_model\.model\.)?layers\.(\d+)\."
)
# MoE router, shared-expert gate, and Per-Layer Embedding (PLE) projections, which are never sparsified.
_HF_NON_SPARSIFIABLE_RE = re.compile(
    r"(\.router\.|\.(?:shared_expert_)?gate\.weight$|\.per_layer_input_gate\.|\.per_layer_projection\.)"
)
# Non-matmul / non-Qwix-intercepted 2D/3D decoder tensors (KDA/SSM depthwise conv1d kernels,
# quantization scales, DeepSeek-V4/V4.1 routing/compressor/engram/mHC/grouped-einsum weights,
# Hy4 mHC weights, and Qwen3.8-Flash-Next PLE n-gram embeddings).
_HF_NON_LINEAR_RE = re.compile(
    r"((?:^|[._])conv1d\.|\.(?:weight_)?scale(?:_inv)?$"
    r"|\.tid2eid$|\.compressor\.ape$|\.engram\.(?:embed\.weight|[qk]_weight)$"
    r"|\.hc_(?:attn|ffn)_fn$|\.hc_pre\.hc_fn$|\.attn\.wo_a\.weight$|\.ple_embedding\.)"
)


@dataclasses.dataclass(frozen=True)
class NMSparsityRule:
  """Configuration for N:M structured magnitude weight sparsity (`0 < n < m`)."""

  n: int
  m: int

  def __post_init__(self) -> None:
    if not 0 < self.n < self.m:
      raise ValueError(f"Expected 0 < n < m for N:M sparsity, got {self.n}:{self.m}.")


class _SparsityConfig(Protocol):
  """Minimal config protocol read by sparsity layer helpers (avoids circular config import)."""

  weight_sparsity_layers: str
  weight_sparsity_mlp_layers: str
  weight_sparsity_attn_layers: str
  weight_sparsity_experts_only: bool
  weight_sparsity_experts_only_layers: str
  scan_layers: bool
  num_decoder_layers: int


def parse_layer_spec(spec: str, num_layers: int | None = None) -> list[int]:
  """Parses a comma-separated layer specification such as "0-13,24-31".

  Each element is either a single index ("5") or an inclusive range ("0-13").
  Elements must be given in ascending order and must not overlap.

  Args:
    spec: The layer specification string.
    num_layers: If given, every index must be smaller than this value.

  Returns:
    The sorted list of selected layer indices.

  Raises:
    ValueError: If the specification is malformed, unordered, overlapping or
      out of bounds.
  """
  layers = []
  for part in spec.split(","):
    part = part.strip()
    match = re.fullmatch(r"(\d+)(?:\s*-\s*(\d+))?", part)
    if match is None:
      raise ValueError(
          f"Invalid layer specification {spec!r}: expected indices or ranges like '0-13,24-31', got {part!r}."
      )
    start = int(match.group(1))
    end = start if match.group(2) is None else int(match.group(2))
    if end < start:
      raise ValueError(f"Invalid layer specification {spec!r}: range {part!r} is descending.")
    if layers and start <= layers[-1]:
      raise ValueError(f"Invalid layer specification {spec!r}: elements must be ascending and non-overlapping.")
    if num_layers is not None and end >= num_layers:
      raise ValueError(f"Invalid layer specification {spec!r}: layer {end} is out of range for {num_layers} layers.")
    layers.extend(range(start, end + 1))
  return layers


def get_sparse_layer_indices(config: _SparsityConfig) -> list[int] | None:
  """Returns the decoder layer indices selected by `config.weight_sparsity_layers`.

  Args:
    config: A MaxText config.

  Returns:
    The sorted layer indices, or None if `weight_sparsity_layers` is unset,
    meaning all decoder layers.

  Raises:
    ValueError: If `weight_sparsity_layers` is set together with
      `scan_layers=True`, since scanned layers share a single module path and
      cannot be selected individually.
  """
  spec = (config.weight_sparsity_layers or "").strip()
  if not spec:
    return None
  if config.scan_layers:
    raise ValueError("weight_sparsity_layers requires scan_layers=False.")
  return parse_layer_spec(spec, config.num_decoder_layers)


def get_sparse_experts_only_layer_indices(config: _SparsityConfig) -> list[int]:
  """Returns the decoder layer indices selected by `config.weight_sparsity_experts_only_layers`.

  Args:
    config: A MaxText config.

  Returns:
    The sorted layer indices, or an empty list if
    `weight_sparsity_experts_only_layers` is unset.

  Raises:
    ValueError: If `weight_sparsity_experts_only_layers` is set together with
      `scan_layers=True`.
  """
  spec = (config.weight_sparsity_experts_only_layers or "").strip()
  if not spec:
    return []
  if config.scan_layers:
    raise ValueError("weight_sparsity_experts_only_layers requires scan_layers=False.")
  return parse_layer_spec(spec, config.num_decoder_layers)


def has_submodule_sparse_layers(config: _SparsityConfig) -> bool:
  """Returns whether per-submodule layer specs (`weight_sparsity_mlp_layers` / `weight_sparsity_attn_layers`) are set."""
  mlp_spec = (config.weight_sparsity_mlp_layers or "").strip()
  attn_spec = (config.weight_sparsity_attn_layers or "").strip()
  return bool(mlp_spec or attn_spec)


def get_sparse_submodule_layer_indices(config: _SparsityConfig) -> tuple[list[int] | None, list[int] | None]:
  """Returns `(mlp_layer_indices, attn_layer_indices)` for N:M weight sparsity.

  When either `weight_sparsity_mlp_layers` or `weight_sparsity_attn_layers` is
  set, returns explicit layer index lists (an empty spec means `[]`, i.e. 0
  layers for that submodule). Otherwise falls back to
  `get_sparse_layer_indices(config)` (`None` means all layers).
  """
  if not has_submodule_sparse_layers(config):
    whole = get_sparse_layer_indices(config)
    return whole, ([] if config.weight_sparsity_experts_only else whole)
  if config.scan_layers:
    raise ValueError("weight_sparsity_mlp_layers and weight_sparsity_attn_layers require scan_layers=False.")
  mlp_spec = (config.weight_sparsity_mlp_layers or "").strip()
  attn_spec = (config.weight_sparsity_attn_layers or "").strip()
  mlp_indices = parse_layer_spec(mlp_spec, config.num_decoder_layers) if mlp_spec else []
  attn_indices = parse_layer_spec(attn_spec, config.num_decoder_layers) if attn_spec else []
  return mlp_indices, attn_indices


_HF_MLP_SUBMODULE_MARKERS = (".mlp.", ".experts.", ".ffn.", ".block_sparse_moe.")
_HF_ATTN_SUBMODULE_MARKERS = (".self_attn.", ".attention.", ".attn.", ".linear_attn.")


def _is_sparsifiable_hf_submodule(
    hf_path: str,
    layer_idx: int,
    experts_only: bool,
    mlp_layers: set[int] | None,
    attn_layers: set[int] | None,
) -> bool:
  """Returns whether `hf_path` matches explicit MLP/attention hybrid layer sets."""
  if any(marker in hf_path for marker in _HF_MLP_SUBMODULE_MARKERS):
    if mlp_layers is None or layer_idx not in mlp_layers:
      return False
    return ".experts." in hf_path if experts_only else True
  if any(marker in hf_path for marker in _HF_ATTN_SUBMODULE_MARKERS):
    return (not experts_only) and attn_layers is not None and layer_idx in attn_layers
  return False


def is_sparsifiable_hf_param(
    hf_path: str,
    target_layers: set[int] | None,
    experts_only: bool,
    *,
    mlp_layers: set[int] | None = None,
    attn_layers: set[int] | None = None,
    experts_only_layers: set[int] | None = None,
    scan_layers: bool = False,
) -> bool:
  """Returns whether a Hugging Face decoder weight should get N:M sparsity.

  Mirrors the Qwix rules used in training: only decoder layer matmul weights
  are selected (never embeddings, the LM head, Per-Layer Embedding adapters,
  multimodal tower weights, conv1d kernels, scales, biases, non-matmul
  lookup/APE tables, or MoE router/shared-expert gate projections), and with
  `experts_only` (or for layers in `experts_only_layers`) only routed MoE
  expert weights (`.experts.`) are selected. Callers must additionally restrict
  this to weights with `ndim >= 2`.

  Args:
    hf_path: The Hugging Face parameter name.
    target_layers: The selected whole decoder layer indices, or None for all
      layers (when `experts_only_layers` is unset) or no whole layers (when
      `experts_only_layers` is non-empty).
    experts_only: Whether only MoE expert weights are sparsified across all
      selected layers.
    mlp_layers: Optional explicit layer set for MLP/expert weights in hybrid masks.
    attn_layers: Optional explicit layer set for self-attention weights in hybrid masks.
    experts_only_layers: Optional explicit layer set where only MoE expert
      weights are sparsified (leaving shared experts and self-attention dense).
    scan_layers: Whether layers are scanned (excludes top-level `.ple.` weights
      that sit outside `decoder/.*layers.*` during scanned training).
  """
  match = _HF_DECODER_LAYER_RE.match(hf_path)
  if match is None:
    return False
  layer_idx = int(match.group(1))
  if (
      _HF_NON_SPARSIFIABLE_RE.search(hf_path)
      or _HF_NON_LINEAR_RE.search(hf_path)
      or hf_path.endswith((".bias", "_bias"))
      or (scan_layers and ".ple." in hf_path)
  ):
    return False
  if mlp_layers is not None or attn_layers is not None:
    return _is_sparsifiable_hf_submodule(hf_path, layer_idx, experts_only, mlp_layers, attn_layers)
  if experts_only_layers:
    if target_layers is not None and layer_idx in target_layers:
      return ".experts." in hf_path if experts_only else True
    if layer_idx in experts_only_layers:
      return ".experts." in hf_path
    return False
  if target_layers is not None and layer_idx not in target_layers:
    return False
  if experts_only:
    return ".experts." in hf_path
  return True


def hf_param_sparsity_axis(hf_path: str, decoder_block: object = "") -> int:
  """Returns the contracting axis for a sparsifiable Hugging Face parameter.

  Most Hugging Face matmul weights are laid out as `[..., out, in]` (axis -1).
  GPT-OSS stores fused MoE expert weights as `[num_experts, in, out]` (axis 1).
  """
  block_val = getattr(decoder_block, "value", str(decoder_block))
  if block_val == "gpt_oss" and ".experts." in hf_path:
    return 1
  return -1


def _resolve_sparsity_axis(
    ndim: int,
    dimension_numbers: jax.lax.DotDimensionNumbers | None,
    axis: int | None,
) -> int:
  """Returns the non-negative axis along which N:M groups are formed."""
  if axis is not None:
    if not -ndim <= axis < ndim:
      raise ValueError(f"Sparsity axis {axis} is out of range for rank {ndim}.")
    return axis % ndim
  if dimension_numbers is None:
    raise ValueError("sparsify requires either dimension_numbers or an explicit axis.")
  rhs_contracting_dims = tuple(dimension_numbers[0][1])
  if not rhs_contracting_dims:
    raise ValueError(
        "Cannot apply N:M sparsity along the contracting axis: "
        f"the rhs has no contracting dimension in {dimension_numbers=}."
    )
  for dim in rhs_contracting_dims:
    if not -ndim <= dim < ndim:
      raise ValueError(f"Sparsity axis {dim} is out of range for rank {ndim}.")
  return max(dim % ndim for dim in rhs_contracting_dims)


def _get_nm_sparsity_mask(array: jax.Array, how: NMSparsityRule, axis: int) -> jax.Array:
  """Computes the N:M boolean keep-mask for `array` along `axis`."""
  n, m = how.n, how.m
  if _QWIX_MASK_SUPPORTS_AXIS:
    return sparsity.get_sparsity_mask(array, n_sparsity=n, m_sparsity=m, axis=axis)
  shape = array.shape
  if shape[axis] % m != 0:
    raise ValueError(
        f"Cannot apply {n}:{m} sparsity along axis {axis} of an array with shape {shape}: "
        f"dimension {shape[axis]} is not divisible by M={m}."
    )
  grouped_shape = shape[:axis] + (shape[axis] // m, m) + shape[axis + 1 :]
  magnitudes = jnp.moveaxis(jnp.abs(array).reshape(grouped_shape), axis + 1, -1)
  _, top_k_idx = jax.lax.top_k(magnitudes, k=n)
  keep = jnp.any(jax.nn.one_hot(top_k_idx, m, dtype=jnp.bool_), axis=-2)
  return jnp.moveaxis(keep, -1, axis + 1).reshape(shape)


def sparsify(
    array: jax.Array,
    how: NMSparsityRule,
    dimension_numbers: jax.lax.DotDimensionNumbers | None = None,
    *,
    axis: int | None = None,
) -> jax.Array:
  """Applies N:M magnitude sparsity along `axis` or the innermost rhs contracting axis.

  Uses a `jax.custom_vjp` that saves `array` as the VJP residual and recomputes
  the top-k mask in the backward pass (with an `optimization_barrier` to prevent
  XLA CSE from retaining the forward boolean mask in HBM).

  Args:
    array: The array to sparsify.
    how: The N:M sparsity rule.
    dimension_numbers: Optional `dot_general` dimension numbers of the matmul
      `array` is the rhs of. Ignored if `axis` is given.
    axis: Optional explicit axis along which to form the N:M groups.

  Returns:
    The sparsified array with the same shape and dtype as `array`.
  """
  return _sparsify(array, how, _resolve_sparsity_axis(array.ndim, dimension_numbers, axis))


@functools.partial(jax.custom_vjp, nondiff_argnums=(1, 2))
def _sparsify(array: jax.Array, how: NMSparsityRule, axis: int) -> jax.Array:
  mask = _get_nm_sparsity_mask(array, how, axis)
  return jnp.where(mask, array, jnp.asarray(0, dtype=array.dtype))


def _sparsify_fwd(array: jax.Array, how: NMSparsityRule, axis: int):
  mask = _get_nm_sparsity_mask(array, how, axis)
  return jnp.where(mask, array, jnp.asarray(0, dtype=array.dtype)), array


def _sparsify_bwd(how: NMSparsityRule, axis: int, res: jax.Array, g: jax.Array):
  res, g = jax.lax.optimization_barrier((res, g))
  mask = _get_nm_sparsity_mask(res, how, axis)
  return (jnp.where(mask, g, jnp.asarray(0, dtype=g.dtype)),)


_sparsify.defvjp(_sparsify_fwd, _sparsify_bwd)
