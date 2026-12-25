#  Copyright 2023 Google LLC
#
#  Licensed under the Apache License, Version 2.0 (the "License");
#  you may not use this file except in compliance with the License.
#  You may obtain a copy of the License at
#
#       https://www.apache.org/licenses/LICENSE-2.0
#
#  Unless required by applicable law or agreed to in writing, software
#  distributed under the License is distributed on an "AS IS" BASIS,
#  WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#  See the License for the specific language governing permissions and
#  limitations under the License.
#  pytype: disable=module-attr
"""Attentions Ops Layers."""

import dataclasses
import functools
from functools import partial
import importlib
import math
from typing import Any, NamedTuple, Optional, Tuple
import warnings

from flax import nnx
import jax
from jax import lax
from jax.ad_checkpoint import checkpoint_name
from jax.experimental import pallas as pl
from jax.experimental.pallas.ops.tpu.splash_attention import splash_attention_kernel
from jax.experimental.pallas.ops.tpu.splash_attention import splash_attention_mask
import jax.numpy as jnp
from jax.sharding import Mesh
from maxtext.common.common_types import (
    Array,
    ATTN_EMBED,
    AttentionType,
    AxisIdxes,
    AxisNames,
    BATCH_ATTN,
    CACHE_BATCH,
    CACHE_BATCH_PREFILL,
    CACHE_HEADS,
    CACHE_KV,
    CACHE_SCALE_BATCH,
    CACHE_SCALE_HEADS,
    CACHE_SCALE_KV,
    CACHE_SCALE_SEQUENCE,
    CACHE_SEQUENCE,
    Config,
    SEGMENT_ID_BATCH,
    DECODE_BATCH,
    DECODE_LENGTH,
    DECODING_ACTIVE_SEQUENCE_INDICATOR,
    DEFAULT_MASK_VALUE,
    DType,
    D_KV,
    HEAD,
    KV_LENGTH,
    LENGTH,
    MODEL_MODE_AUTOREGRESSIVE,
    MODEL_MODE_PREFILL,
    MODEL_MODE_TRAIN,
    PREFILL_LENGTH,
    Q_LENGTH,
    ShardMode,
)
from maxtext.inference.kvcache import KVQuant
from maxtext.kernels.attention import jax_flash_attention
from maxtext.kernels.attention import tokamax_ring_attention
from maxtext.kernels.attention import ulysses_attention
from maxtext.kernels.attention import usp_attention
from maxtext.kernels.attention.ragged_attention import ragged_gqa
from maxtext.kernels.attention.ragged_attention import ragged_mha
from maxtext.layers import nnx_wrappers
from maxtext.layers.quantizations import AqtQuantization as Quant
from maxtext.layers.quantizations import without_qwix_interception
from maxtext.utils import max_utils
from maxtext.utils.sharding import (
    get_logical_axis_rules,
    logical_to_mesh_axes,
    logical_to_spec,
    maybe_shard_with_pspec,
    mesh_axes_for_dim,
    with_logical_constraint,
)
import numpy as np
import qwix
from tokamax._src.ops.attention import base as tokamax_attention_base

try:  # pragma: no cover
  from tokamax._src.ops.splash_attention import splash_attention_kernel as tokamax_splash_kernel
  from tokamax._src.ops.splash_attention import splash_attention_mask as tokamax_splash_mask
except ImportError:  # pragma: no cover
  from tokamax._src.ops.experimental.tpu.splash_attention import splash_attention_kernel as tokamax_splash_kernel
  from tokamax._src.ops.experimental.tpu.splash_attention import splash_attention_mask as tokamax_splash_mask

# pylint: disable=line-too-long, g-doc-args, g-doc-return-or-yield, bad-continuation, g-inconsistent-quotes
# pytype: disable=attribute-error


dynamic_vector_slice_in_dim = jax.vmap(lax.dynamic_slice_in_dim, in_axes=(None, 0, None, None))

# Default in-kernel dQ reduction steps for AttentionType.COMPRESSED and AttentionType.MLA.
#
# Selecting 3 enables an aliased circular ring buffer in HBM sized to `ceil(3 / stride)` slots
# (`(3, *q.shape)` for MHA/MLA, and down to `q.shape` for grouped GQA/MQA with `G >= 3`)
# instead of an unreduced `(kv_steps, *q.shape)` buffer, cutting unreduced dQ HBM footprint and
# post-kernel `dq_unreduced.sum(axis=0)` reads (`q.dtype` instead of `float32` when
# `kv_steps > 4` for bf16/fp16 `q`). `make_splash_mha`/`make_splash_mqa` pass
# `return_dynamic_grid=config.dq_reduction_steps in (1, 3)`, so static masks with 3 use the
# dynamic-grid (`g % dq_slots`) path; static-grid callers fall back to None when `kv_steps <= 3`.
_DEFAULT_DQ_REDUCTION_STEPS = 3


def _cudnn_supports_packed_layout() -> bool:
  """Returns True when JAX's cuDNN backend reports Hopper+ (sm90+) support for packed SDPA."""
  fused_attention_stablehlo = importlib.import_module("jax._src.cudnn.fused_attention_stablehlo")
  check_fn = getattr(fused_attention_stablehlo, "check_compute_capability", None)
  if check_fn is None:
    return True
  return bool(check_fn("9.0"))


def _cudnn_supports_mla_head_dims(q_head_dim: int, v_head_dim: int) -> bool:
  """Returns True when JAX's cuDNN SDPA backend supports the given Q/V head dims.

  Mirrors `jax._src.cudnn.fused_attention_stablehlo.check_is_flash_attention`:
  - `q_head_dim != v_head_dim` requires Hopper+ (sm90+) and cuDNN >= 9.10 (91000).
  - `q_head_dim > 128` requires Hopper+ (sm90+), with `q_head_dim <= 256` and `q_head_dim % 8 == 0`.
  """
  if q_head_dim == v_head_dim and q_head_dim <= 128:
    return True
  fused_attention_stablehlo = importlib.import_module("jax._src.cudnn.fused_attention_stablehlo")
  cc_fn = getattr(fused_attention_stablehlo, "check_compute_capability", None)
  is_hopper = True if cc_fn is None else bool(cc_fn("9.0"))
  if not is_hopper or q_head_dim > 256 or q_head_dim % 8 != 0:
    return False
  if q_head_dim != v_head_dim:
    ver_fn = getattr(fused_attention_stablehlo, "check_cudnn_version", None)
    if ver_fn is not None:
      try:
        if int(ver_fn()) < 91000:
          return False
      except RuntimeError:
        return False
  return True


def _extract_cudnn_packed_seqlens_and_offsets(
    segment_ids: Array,
    max_segments_per_seq: int,
) -> tuple[Array, Array]:
  """Extracts cuDNN packed seqlens (B, M) and offsets (B, M + 1) from segment_ids (B, T).

  Positive values (> 0) identify tokens belonging to a segment; values <= 0
  denote padding and are skipped. Unused segment slots are padded with -1.
  """
  is_valid = segment_ids > 0
  prev_seg = jnp.pad(segment_ids[:, :-1], ((0, 0), (1, 0)), constant_values=0)
  next_seg = jnp.pad(segment_ids[:, 1:], ((0, 0), (0, 1)), constant_values=0)
  prev_norm = jnp.where(prev_seg > 0, prev_seg, 0)
  next_norm = jnp.where(next_seg > 0, next_seg, 0)
  is_start = is_valid & (prev_norm != segment_ids)
  is_end = is_valid & (next_norm != segment_ids)

  def _row_seqlens_offsets(row_start: Array, row_end: Array) -> tuple[Array, Array]:
    starts = jnp.nonzero(row_start, size=max_segments_per_seq, fill_value=-1)[0].astype(jnp.int32)
    ends = jnp.nonzero(row_end, size=max_segments_per_seq, fill_value=-1)[0].astype(jnp.int32)
    seqlens = jnp.where(starts >= 0, ends - starts + 1, -1).astype(jnp.int32)
    offsets = jnp.pad(starts, (0, 1), constant_values=-1)
    return seqlens, offsets

  return jax.vmap(_row_seqlens_offsets)(is_start, is_end)


class _SplashBlocks(NamedTuple):
  """Splash attention block sizes and Q/K/V layouts for one pass."""

  block_q: int
  block_kv: int
  block_kv_compute: int
  block_q_dkv: int
  block_kv_dkv: int
  block_kv_dkv_compute: int
  block_q_dq: int
  block_kv_dq: int
  q_layout: str
  k_layout: str
  v_layout: str


_SA_QUANT_OVERRIDE_ATTRS = (
    "sa_fwd_qk_quant_mode",
    "sa_fwd_pv_quant_mode",
    "sa_bwd_dp_quant_mode",
    "sa_bwd_dv_quant_mode",
    "sa_bwd_dq_quant_mode",
    "sa_bwd_dk_quant_mode",
)


def _resolve_sa_quant_mode_names(config: Config) -> tuple[str, ...]:
  """Resolves the 6 per-matmul Splash quantization strategy names as lowercase strings."""
  base_mode = (getattr(config, "sa_quant_mode", "unquantized") or "unquantized").strip().lower()
  return tuple((getattr(config, attr, "") or base_mode).strip().lower() for attr in _SA_QUANT_OVERRIDE_ATTRS)


def _has_sa_quant_modes(config: Config) -> bool:
  """Returns whether any Splash Attention per-matmul quantization strategy is enabled."""
  return any(mode != "unquantized" for mode in _resolve_sa_quant_mode_names(config))


def _parse_sa_quant_strategy(mode_str: str):
  """Parses a Splash Attention quantization strategy name into Tokamax's enum."""
  if (
      not hasattr(tokamax_splash_kernel, "QuantizationStrategy")
      or not hasattr(tokamax_splash_kernel, "SplashQuantConfig")
      or not hasattr(tokamax_splash_kernel.base, "apply_quantization")
  ):
    raise RuntimeError(
        "Splash Attention sa_*_quant_mode requires a newer Tokamax release with"
        " SplashQuantConfig/QuantizationStrategy."
    )
  name = mode_str.strip().upper()
  try:
    return tokamax_splash_kernel.QuantizationStrategy[name]
  except KeyError as e:
    supported = [s.name.lower() for s in tokamax_splash_kernel.QuantizationStrategy]
    raise ValueError(f"Unsupported Splash quantization strategy {mode_str!r}; expected one of {supported}.") from e


def _resolve_sa_quant_modes(config: Config):
  """Resolves the 6 per-matmul Splash quantization strategies from config."""
  return tuple(_parse_sa_quant_strategy(mode) for mode in _resolve_sa_quant_mode_names(config))


def _reduced_pspec(arr: Array | None, base_pspec: jax.sharding.PartitionSpec | None):
  """Derives a PartitionSpec from `base_pspec`, replacing size-1 dims with None."""
  if arr is None or base_pspec is None:
    return None
  return jax.sharding.PartitionSpec(*(p if d > 1 else None for p, d in zip(base_pspec, arr.shape)))


def _resolve_attention_type(config: Config, attention_type: AttentionType | str | None) -> AttentionType:
  """Resolves effective layer `AttentionType` from `config.attention_type`."""
  configured_attention_type = AttentionType(getattr(config, "attention_type", AttentionType.GLOBAL.value))
  if attention_type is None:
    return configured_attention_type
  resolved_attention_type = AttentionType(attention_type)
  if (
      configured_attention_type in (AttentionType.BLOCK_DIFFUSION, AttentionType.FULL)
      and resolved_attention_type == AttentionType.GLOBAL
  ):
    return configured_attention_type
  return resolved_attention_type


def resolve_context_parallel_strategy(config: Config, attention_type: AttentionType) -> str:
  """Returns the effective context-parallel strategy for a layer.

  `LOCAL_SLIDING` layers use `config.local_context_parallel_strategy` when it is
  non-empty, and otherwise fall back to `config.context_parallel_strategy`. All
  other attention types always use `config.context_parallel_strategy`.

  Args:
    config: Model configuration containing context-parallel strategy settings.
    attention_type: The layer's attention type.

  Returns:
    Lowercase context-parallel strategy name (e.g., `"halo"`, `"ring"`).
  """
  if attention_type == AttentionType.LOCAL_SLIDING and config.local_context_parallel_strategy:
    return config.local_context_parallel_strategy.lower()
  return config.context_parallel_strategy.lower()


def _halo_tails(k: Array, v: Array, seg: Array, halo: int) -> tuple[Array, Array, Array]:
  """Slices the trailing `halo` KV tokens and segment IDs from a sequence chunk."""
  return k[:, :, -halo:, :], v[:, :, -halo:, :], seg[:, -halo:]


def _recv_halo(
    k: Array,
    v: Array,
    seg: Array,
    *,
    halo: int,
    context_axis: str,
    perm: list[tuple[int, int]],
    is_edge_rank: Array,
    edge: tuple[Array, Array, Array] | None = None,
) -> tuple[Array, Array, Array]:
  """Receives the trailing `halo` KV tokens from the neighbour selected by `perm`.

  On `is_edge_rank`, the neighbour does not precede this chunk in the global
  sequence, so `edge` is used instead; `None` means nothing precedes it and
  masks the halo out with segment ID `-2`.
  """
  k_halo, v_halo, seg_halo = (
      jax.lax.ppermute(x, axis_name=context_axis, perm=perm) for x in _halo_tails(k, v, seg, halo)
  )
  if edge is None:
    edge = (jnp.zeros_like(k_halo), jnp.zeros_like(v_halo), jnp.full_like(seg_halo, -2))
  return tuple(jnp.where(is_edge_rank, e, h) for e, h in zip(edge, (k_halo, v_halo, seg_halo), strict=True))


def validate_compute_axis_order(s: AxisIdxes) -> None:
  valid_compute_axis_order = ((0, 1, 2, 3), (0, 2, 1, 3))
  if s not in valid_compute_axis_order:  # currently supported compute_axis_order
    raise ValueError(
        "Invalid compute_axis_order was passed. Valid options ",
        valid_compute_axis_order,
    )


def apply_mask_to_logits(logits: Array, mask: Array):
  """Applies a floating-point mask to a set of logits.

  The mask is represented as a tensor with some dtype where 0 represents true
  and values
  below a large negative number (here set to
  get_large_negative_number(logits.dtype) / 2) represent false. Applying the
  mask
  leaves the logits alone in the true case and replaces them by
  get_large_negative_number(logits.dtype) in the false case. Previously, this
  was
  done by adding the logits to the mask; however, this leads to a bad fusion
  decision in the compiler that saves the values in memory rather than
  just the predicate. This implementation avoids that problem.

  from
  https://github.com/google/praxis/blob/4712a6b9ee13e224b86e235ff55f7c6bab9fbab3/praxis/py_utils.py#L706

  Args:
    logits: A JTensor of logit values.
    mask: A JTensor of mask values with the encoding described in the function
      documentation.

  Returns:
    Masked logits.
  """
  return jnp.where((mask >= DEFAULT_MASK_VALUE * 0.5), logits, DEFAULT_MASK_VALUE)


# Disable model-wide Qwix interception so `use_qwix_quantization=True` does not also
# quantize Q or the attention weights inside KV-cache einsums.
_qwix_einsum = without_qwix_interception(qwix.einsum)


def kv_einsum(subscripts: str, lhs: Array, rhs: Array | qwix.QArray, precision) -> Array:
  """Runs `einsum` for QK^T or PV, using `qwix.einsum` when K or V is a quantized `QArray`.

  `qwix.einsum` keeps cached K and V in their quantized dtype during the matmul instead of
  dequantizing the full cache in HBM: QK^T applies K's scale to the output logits, and PV
  multiplies V's per-token scale into the attention weights before the matmul.
  """
  if isinstance(rhs, qwix.QArray):
    return _qwix_einsum(subscripts, lhs, rhs, precision=precision)
  return jnp.einsum(subscripts, lhs, rhs, precision=precision)


def _dequantize_if_quantized(x: Array | qwix.QArray) -> Array:
  return qwix.dequantize(x) if isinstance(x, qwix.QArray) else x


def _constrain_kv(x: Array | qwix.QArray, logical_axis_names) -> Array | qwix.QArray:
  """Applies logical sharding constraints to K/V (`qvalue` only when quantized)."""
  if isinstance(x, qwix.QArray):
    # `scale` has size 1 along quantized axes (`d_kv`, and `heads` for `heads_and_dkv`),
    # so applying K/V's sharding spec to `scale` would fail on sharded axes.
    return dataclasses.replace(x, qvalue=with_logical_constraint(x.qvalue, logical_axis_names))
  return with_logical_constraint(x, logical_axis_names)


def _raise_if_quantized_kv_for_ragged(key: Array | qwix.QArray, value: Array | qwix.QArray) -> None:
  if isinstance(key, qwix.QArray) or isinstance(value, qwix.QArray):
    raise NotImplementedError(
        "Ragged attention kernels do not support a quantized KV cache; disable use_ragged_attention or"
        " quantize_kvcache."
    )


def validate_gpu_flash_attention(
    sinks: Array | None,
    record_max_logits: bool,
    attention_kernel: str | None = None,
) -> None:
  """Helper function to check for unsupported features with flash attention on GPU."""
  if sinks is not None and attention_kernel not in ("cudnn_flash_te",):
    raise ValueError(
        "Attention sinks on GPU are only supported with attention=cudnn_flash_te. "
        f"Got attention_kernel={attention_kernel!r}."
    )
  if record_max_logits:
    raise NotImplementedError("record_max_logits (QK-Clip) is not supported for GPU flash attention kernels yet.")


def _tokamax_gpu_flash_attention():
  """Returns the Tokamax FlashAttention op for GPU."""
  # Imported lazily, since the jax-triton kernel needs Triton, which only ships
  # with tokamax[cuda].
  # pylint: disable=g-import-not-at-top,import-outside-toplevel
  try:
    from tokamax._src.ops.attention import triton as tokamax_triton
  except ImportError:  # pragma: no cover
    # TODO(b/532554266): Remove the fallback once the MaxText GPU environment uses tokamax>=0.0.18.
    from tokamax._src.ops.attention import pallas_triton as tokamax_pallas_triton

    return tokamax_pallas_triton.PallasTritonFlashAttention()
  return tokamax_triton.TritonFlashAttention()


def _sinks_to_te_softmax_offset(sinks: Array, num_query_heads: int) -> Array:
  """Convert MaxText per-head sinks (H,) to TE softmax_offset (1, H, 1, 1) float32."""
  sinks = jnp.asarray(sinks, dtype=jnp.float32)
  if sinks.ndim == 1:
    if sinks.shape[0] != num_query_heads:
      raise ValueError(f"Expected sinks shape ({num_query_heads},), got {sinks.shape}.")
    return sinks.reshape(1, num_query_heads, 1, 1)
  if sinks.shape == (1, num_query_heads, 1, 1):
    return sinks
  raise ValueError(
      f"Unsupported sinks shape {sinks.shape}; expected ({num_query_heads},) or (1, {num_query_heads}, 1, 1)."
  )


def _inject_te_softmax_offset(dpa_layer, softmax_offset: Array) -> None:
  """Overwrites the learnable softmax offset of a ToNNX-wrapped TE DotProductAttention.

  Transformer Engine owns `softmax_offset` as a parameter of its own module (matching the
  PyTorch API), so MaxText grafts its `sinks` parameter into that slot right before the call.
  The grafted array is an ordinary input of the computation, so gradients flow back to `sinks`
  and TE's internal zero-initialized parameter never reaches the optimizer or the checkpoint.

  The parameter lives under a TE-internal submodule whose name depends on whether the fused or
  the unfused backend was selected, hence the lookup by leaf name.
  """
  flat_state = nnx.to_flat_state(nnx.state(dpa_layer))
  offset_path = next((path for path, _ in flat_state if path[-1] == "softmax_offset"), None)
  if offset_path is None:
    raise RuntimeError(
        "Attention sinks require a `softmax_offset` parameter in Transformer Engine's "
        "DotProductAttention, but no such parameter was found after initialization. The "
        "installed Transformer Engine likely renamed it. Available parameters: "
        f"{sorted('/'.join(map(str, path)) for path, _ in flat_state)}."
    )
  nnx.update(dpa_layer, nnx.from_flat_state([(offset_path, nnx.Param(softmax_offset))]))


def _replicate_indivisible_mqa_kv_head_axis(
    axis_names_kv: jax.sharding.PartitionSpec | None, num_kv_heads: int, mesh: Mesh
) -> jax.sharding.PartitionSpec | None:
  """Replicates K/V head axis for MQA to prevent correctness issues.

  For MQA (num_kv_heads=1): replicates the head axis to avoid sharding K/V heads.
  For GQA/MHA (num_kv_heads>1): raises if the kv head axis is sharded indivisibly,
  because each shard would pair its local query heads with the wrong K/V heads,
  silently computing incorrect attention.
  """
  if axis_names_kv is None:
    return axis_names_kv

  partitions = axis_names_kv.partitions
  if len(partitions) <= 1:
    return axis_names_kv

  # partitions[1] is the kv_head axis in flash_axis_names_kv: (embed, kv_heads, kv_head_dim, ...)
  kv_head_spec = partitions[1]
  if isinstance(kv_head_spec, str):
    kv_head_axes = (kv_head_spec,)
  elif isinstance(kv_head_spec, tuple):
    kv_head_axes = kv_head_spec
  else:
    return axis_names_kv

  kv_head_shards = math.prod(mesh.shape.get(axis, 1) for axis in kv_head_axes)

  if kv_head_shards <= 1:
    return axis_names_kv

  if num_kv_heads == 1:
    # MQA (1 kv_head): safe to replicate the sharded kv head axis
    return jax.sharding.PartitionSpec(
        partitions[0],
        None,
        *partitions[2:],
        unreduced=axis_names_kv.unreduced,
        reduced=axis_names_kv.reduced,
    )

  # GQA/MHA (num_kv_heads > 1): kv heads must divide the shards to maintain correctness
  # If not divisible, each shard pairs local query heads with wrong K/V heads, causing silent bugs
  if num_kv_heads % kv_head_shards != 0:
    raise ValueError(
        f"Cannot shard K/V head axis over {kv_head_shards} mesh shards "
        f"with {num_kv_heads} K/V heads. Each shard would pair its local "
        f"query heads with the wrong K/V heads, silently computing incorrect attention. "
        f"K/V heads ({num_kv_heads}) must be divisible by the shard count ({kv_head_shards})."
    )

  return axis_names_kv


# TODO: change splash_attention_mask._ComputableMask to be non protected
class ChunkedCausalMask(splash_attention_mask._ComputableMask):  # pylint: disable=protected-access
  """Lazy chunked causal mask.

  Attention is causal within each chunk (0, K), (K, 2K), (2K, 3K), ... tokens
  attend to each other but not across chunks.
  Llama4 models use interleaved chunk attention along with global attention.

  This mask class inherits from splash_attention_mask._ComputableMask and is
  designed to be used with Splash Attention.
  It allows the mask logic to be computed on-the-fly or fused into the attention
  kernel, avoiding the memory cost of
  materializing the full (sequence_length, sequence_length) boolean mask array,
  which can be prohibitive for long sequences.
  """

  #: The size of each attention chunk.
  chunk_size: int

  def __init__(
      self,
      shape: tuple[int, int],
      chunk_size: int,
      shard_count: int = 1,
  ):
    if chunk_size <= 0:
      raise ValueError("chunk_size must be positive")
    self.chunk_size = chunk_size

    # Define the mask function for chunk attention
    def chunked_causal_mask_function(q_ids, kv_ids):
      """Computes the mask logic for the given slice indices."""
      if q_ids.size == 0 or kv_ids.size == 0:
        return np.empty((q_ids.shape[0], kv_ids.shape[1]), dtype=np.bool_)

      # Condition 1: Same chunk
      q_chunk = q_ids // self.chunk_size
      kv_chunk = kv_ids // self.chunk_size
      same_chunk = q_chunk == kv_chunk

      # Condition 2: Causal
      causal = q_ids >= kv_ids

      return same_chunk & causal

    # Initialize the parent ComputableMask with this function
    super().__init__(
        shape=shape,
        mask_function=chunked_causal_mask_function,
        shard_count=shard_count,
    )

  # Implement equality and hashing based on relevant attributes
  def __eq__(self, other: object):
    if not isinstance(other, type(self)):
      return NotImplemented
    # Compare shape, chunk_size, and the underlying q_sequence array
    return (
        self.shape == other.shape
        and self.chunk_size == other.chunk_size
        and np.array_equal(self.q_sequence, other.q_sequence)
    )

  def __hash__(self):
    return hash(
        (
            type(self),
            self.shape,
            self.chunk_size,
            self.q_sequence.tobytes() if self.q_sequence is not None else None,
        )
    )


class BlockCausalMask(splash_attention_mask._ComputableMask):  # pylint: disable=protected-access,abstract-method
  """Lazy mask with bidirectional attention within causal blocks."""

  causal_block_size: int

  def __init__(
      self,
      shape: tuple[int, int],
      causal_block_size: int,
      shard_count: int = 1,
  ):
    if causal_block_size <= 0:
      raise ValueError("causal_block_size must be positive")
    self.causal_block_size = causal_block_size

    def block_causal_mask_function(q_ids, kv_ids):
      return (q_ids // self.causal_block_size) >= (kv_ids // self.causal_block_size)

    super().__init__(
        shape=shape,
        mask_function=block_causal_mask_function,
        shard_count=shard_count,
    )

  def __eq__(self, other: object):
    if not isinstance(other, type(self)):
      return NotImplemented
    return (
        self.shape == other.shape
        and self.causal_block_size == other.causal_block_size
        and np.array_equal(self.q_sequence, other.q_sequence)
    )

  def __hash__(self):
    return hash(
        (
            type(self),
            self.shape,
            self.causal_block_size,
            self.q_sequence.tobytes() if self.q_sequence is not None else None,
        )
    )


class HCAStaticMask(splash_attention_mask.Mask):
  """Static compile-time mask for DeepSeek-V4 Heavily Compressed Attention (HCA).

  Defines coarse-block coordinates and deduplicated partial block patterns for
  Splash Attention with pre-packed bitmasks loaded into VMEM/SMEM. Evaluates
  analytical boolean slices on host CPU during compilation, eliminating runtime VPU
  arithmetic overhead without materializing dense boolean mask arrays in HBM.

  Attributes:
    shape: (seq_len, aligned_kv_len) tuple.
    local_kv_len: Unpadded local sequence length.
    compressed_kv_len: Number of active compressed tokens.
    pad_kv_total: Prepend tile padding tokens between local and compressed KV.
    compress_ratio: Compression ratio for HCA (e.g. 128). Must be positive.
    local_window: Local sliding-window size (e.g. 128).
  """

  def __init__(
      self,
      shape: tuple[int, int],
      local_kv_len: Optional[int] = None,
      compressed_kv_len: Optional[int] = None,
      pad_kv_total: int = 0,
      compress_ratio: int = 128,
      local_window: Optional[int] = 128,
      shard_count: int = 1,
  ):
    # shard_count is retained for Splash Attention Mask API compatibility;
    # HCA static coordinates do not shard local window math across sequence axes.
    del shard_count
    if compress_ratio <= 0:
      raise ValueError(f"compress_ratio must be positive, got {compress_ratio}")
    self._shape = shape
    self.local_kv_len = local_kv_len if local_kv_len is not None else shape[0]
    if self._shape[0] > self.local_kv_len and pad_kv_total <= 0:
      raise ValueError(
          f"pad_kv_total must be > 0 when query sequence is padded (shape[0]={self._shape[0]} > local_kv_len={self.local_kv_len})."
      )
    self.compressed_kv_len = (
        compressed_kv_len if compressed_kv_len is not None else max(0, self.local_kv_len // compress_ratio)
    )
    self.pad_kv_total = pad_kv_total
    self.compress_ratio = compress_ratio
    self.local_window = local_window

  @property
  def shape(self) -> tuple[int, int]:
    return self._shape

  def __getitem__(self, idx: tuple[slice, slice]) -> np.ndarray:
    if len(idx) != 2:
      raise NotImplementedError(f"Unsupported slice: {idx}")
    q_slice, kv_slice = idx
    if not isinstance(q_slice, slice) or not isinstance(kv_slice, slice):
      raise NotImplementedError(f"Unsupported slice: {idx}")

    q_slice = splash_attention_mask._fill_slice(q_slice, self.shape[0])
    kv_slice = splash_attention_mask._fill_slice(kv_slice, self.shape[1])

    rows = np.arange(q_slice.start, q_slice.stop, dtype=np.int32)[:, None]
    cols = np.arange(kv_slice.start, kv_slice.stop, dtype=np.int32)[None, :]

    if rows.size == 0 or cols.size == 0:
      return np.empty((rows.shape[0], cols.shape[1]), dtype=np.bool_)

    valid_row = rows < self.local_kv_len

    diff = rows - cols
    if self.local_window is None:
      local_m = valid_row & (diff >= 0) & (cols < self.local_kv_len)
    elif self.local_window > 0:
      local_m = valid_row & (diff >= 0) & (diff < self.local_window) & (cols < self.local_kv_len)
    else:
      local_m = np.zeros((rows.shape[0], cols.shape[1]), dtype=np.bool_)

    c_idx = cols - self.local_kv_len - self.pad_kv_total
    c_thresh = (rows + 1) // self.compress_ratio
    comp_m = valid_row & (c_idx >= 0) & (c_idx < c_thresh) & (c_idx < self.compressed_kv_len)

    # Map each padded query row 1-to-1 to a distinct padding KV column (softmax denominator = 1.0, logsumexp = 0.0).
    # This eliminates 0 * inf = NaN in backward dkv without cross-talk or gradient bleed into real tokens.
    if self.pad_kv_total > 0:
      pad_cols = self.local_kv_len + ((rows - self.local_kv_len) % self.pad_kv_total)
      pad_m = (~valid_row) & (cols == pad_cols)
    else:
      pad_m = np.zeros((rows.shape[0], cols.shape[1]), dtype=np.bool_)

    return local_m | comp_m | pad_m

  def __eq__(self, other: object):
    if not isinstance(other, type(self)):
      return NotImplemented
    return (
        self.shape == other.shape
        and self.local_kv_len == other.local_kv_len
        and self.compressed_kv_len == other.compressed_kv_len
        and self.pad_kv_total == other.pad_kv_total
        and self.compress_ratio == other.compress_ratio
        and self.local_window == other.local_window
    )

  def __hash__(self):
    return hash(
        (
            type(self),
            self.shape,
            self.local_kv_len,
            self.compressed_kv_len,
            self.pad_kv_total,
            self.compress_ratio,
            self.local_window,
        )
    )

  def __bool__(self) -> bool:
    raise NotImplementedError(
        "Conversion to bool is unsupported. Could be caused by using logical" " instead of bitwise operations on masks."
    )


def _generate_chunk_attention_mask(mask_shape: tuple[int, int], chunk_size: int, q_offset: int = 0) -> jax.Array:
  """Generates an explicit boolean mask for chunked causal attention.

  This function computes the full boolean mask array where True indicates
  attention is allowed based on chunked causal rules (tokens attend only
  within the same chunk, and causally within that chunk).

  Args:
    mask_shape: The desired shape of the mask (q_seq_len, kv_seq_len).
    chunk_size: The size of the attention chunks.

  Returns:
    A boolean mask of shape `mask_shape` where True indicates attention is
    allowed according to chunked causal rules, and False otherwise.

  Raises:
    ValueError: If chunk_window_size is None or not positive.
  """

  row_ids = jax.lax.broadcasted_iota(jnp.int32, mask_shape, 0) + q_offset
  col_ids = jax.lax.broadcasted_iota(jnp.int32, mask_shape, 1)
  if chunk_size <= 0:
    raise ValueError("chunk_size must be positive")

  # chunk mask calculation
  same_chunk = (row_ids // chunk_size) == (col_ids // chunk_size)
  chunk_mask = same_chunk & (row_ids >= col_ids)
  return chunk_mask


def _generate_block_causal_attention_mask(
    mask_shape: tuple[int, int], causal_block_size: int, q_offset: int = 0
) -> jax.Array:
  """Generates a block-causal mask for Block Diffusion Language Models (BD3LMs).

  Implements the block-causal attention pattern (M_BC) described in Arriola et
  al., "Block Diffusion: Interpolating Between Autoregressive and Diffusion
  Language Models" (https://arxiv.org/abs/2503.09573).

  For block size B = causal_block_size, query index q, and key index k:

  * Within block i (floor(q/B) == floor(k/B)), tokens attend bidirectionally.
  * Across blocks (floor(q/B) > floor(k/B)), block i attends causally to every
    preceding block, but not to future blocks.

  B = 1 reduces to standard causal attention, while B equal to the sequence
  length reduces to full bidirectional attention.
  """
  if causal_block_size <= 0:
    raise ValueError("causal_block_size must be positive")

  row_ids = jax.lax.broadcasted_iota(jnp.int32, mask_shape, 0) + q_offset
  col_ids = jax.lax.broadcasted_iota(jnp.int32, mask_shape, 1)
  return (row_ids // causal_block_size) >= (col_ids // causal_block_size)


def _make_block_mask_indices(bidirectional_mask):
  """Creates block mask identifying segments based on a bidirectional mask.

  Args:
    bidirectional_mask: boolean mask, e.g. [011110011010].

  Returns:
    block mask for segments, e.g. [011110022030].
  """
  # Left pad 0.
  padded_mask = jnp.pad(bidirectional_mask, [(0, 0), (1, 0)], constant_values=0)
  boundary = padded_mask[..., 1:] > padded_mask[..., :-1]
  numbered_boundary = jnp.cumsum(boundary, axis=-1)
  return bidirectional_mask * numbered_boundary


def _make_bidirectional_block_mask(bidirectional_mask):
  """Creates bidirectional block mask from bidirectional_mask, where True corresponds to image tokens.

  bidirectional_mask shape: [B, L] bidirectional_block_mask shape: [B, L, L]
  Examples: bidirectional_mask = [[0, 1, 1, 1, 0, 0]] bidirectional_block_mask =
  [[

      [False, False, False, False, False, False],
      [False,  True,  True,  True, False, False],
      [False,  True,  True,  True, False, False],
      [False,  True,  True,  True, False, False],
      [False, False, False, False, False, False],
      [False, False, False, False, False, False],
  ]]
  """
  q_block_indices = _make_block_mask_indices(bidirectional_mask)
  kv_block_indices = q_block_indices
  bidirectional_block_mask = (kv_block_indices[:, None, :] == q_block_indices[..., None]) & (
      q_block_indices[..., None] > 0
  )
  return bidirectional_block_mask


class AttentionOp(nnx.Module):
  """Attention operation"""

  def __init__(
      self,
      config: Config,
      mesh: Mesh,
      attention_kernel: str,
      max_target_length: int,
      num_query_heads: int,
      num_kv_heads: int,
      float32_qk_product: bool = False,
      max_prefill_predict_length: int = -1,
      float32_logits: bool = False,
      flash_axis_names_q: AxisNames = (BATCH_ATTN, HEAD, LENGTH, D_KV),
      flash_axis_names_kv: AxisNames = (BATCH_ATTN, HEAD, KV_LENGTH, D_KV),
      flash_axis_names_splash_kernel: AxisNames = (HEAD, LENGTH),
      prefill_cache_logical_axis_names: AxisNames = (
          CACHE_BATCH_PREFILL,
          CACHE_SEQUENCE,
          CACHE_HEADS,
          CACHE_KV,
      ),
      cache_logical_axis_names: AxisNames = (
          CACHE_BATCH,
          CACHE_SEQUENCE,
          CACHE_HEADS,
          CACHE_KV,
      ),
      cache_scale_logical_axis_names: AxisNames = (
          CACHE_SCALE_BATCH,
          CACHE_SCALE_SEQUENCE,
          CACHE_SCALE_HEADS,
          CACHE_SCALE_KV,
      ),
      ragged_qkv_axis_names: AxisNames = (
          CACHE_BATCH,
          CACHE_HEADS,
          CACHE_SEQUENCE,
          CACHE_KV,
      ),
      ragged_lengths_names: AxisNames = (CACHE_BATCH,),
      compute_axis_order: AxisIdxes = (0, 1, 2, 3),
      key_axis_order: AxisIdxes = (2, 0, 1, 3),
      reshape_q: bool = False,
      dropout_rate: float = 0.0,
      dtype: DType = jnp.float32,
      quant: Optional[Quant] = None,
      kv_quant: Optional[KVQuant] = None,
      attention_type: AttentionType = AttentionType.GLOBAL,  # Default to global attention
      attn_logits_soft_cap: float | None = None,
      sliding_window_size: int | None = None,
      chunk_attn_window_size: int | None = None,
      use_ragged_attention: bool = False,
      ragged_block_size: int = 256,
      rngs: nnx.Rngs | None = None,
  ):
    """Initializes the AttentionOp module.

    Args:
      config: The configuration for the model.
      mesh: The device mesh.
      attention_kernel: The attention kernel to use.
      max_target_length: The maximum target length.
      num_query_heads: The number of query heads.
      num_kv_heads: The number of key/value heads.
      float32_qk_product: Whether to compute qk_product in float32.
      max_prefill_predict_length: The maximum prefill predict length.
      float32_logits: Whether to compute logits in float32.
      flash_axis_names_kv: The logical axis names for the KV cache in flash
        attention.
      flash_axis_names_q: The logical axis names for the query in flash
        attention.
      flash_axis_names_splash_kernel: The logical axis names for the splash
        attention kernel.
      prefill_cache_logical_axis_names: The logical axis names for the prefill
        cache.
      cache_logical_axis_names: The logical axis names for the cache.
      cache_scale_logical_axis_names: The logical axis names for the cache
        scale.
      ragged_qkv_axis_names: The logical axis names for ragged QKV tensors.
      ragged_lengths_names: The logical axis names for ragged lengths.
      compute_axis_order: The order of axes for computation.
      key_axis_order: The order of axes for the key. ... and other configuration
        parameters.
      rngs: The random number generators for initialization, passed by the
        nnx.to_linen wrapper.
    """
    self.config = config
    self.mesh = mesh
    self.attention_kernel = attention_kernel
    self.max_target_length = max_target_length
    self.num_query_heads = num_query_heads
    self.num_kv_heads = num_kv_heads
    self.attention_type = _resolve_attention_type(self.config, attention_type)
    self.is_absorbed_mqa = getattr(config, "use_mla_absorbed_mqa", False) and self.attention_type == AttentionType.MLA
    self.float32_qk_product = float32_qk_product
    self.max_prefill_predict_length = max_prefill_predict_length
    self.float32_logits = float32_logits
    self.flash_axis_names_q = flash_axis_names_q
    self.flash_axis_names_kv = flash_axis_names_kv
    self.flash_axis_names_splash_kernel = flash_axis_names_splash_kernel
    self.prefill_cache_logical_axis_names = prefill_cache_logical_axis_names
    self.cache_logical_axis_names = cache_logical_axis_names
    self.cache_scale_logical_axis_names = cache_scale_logical_axis_names
    self.ragged_qkv_axis_names = ragged_qkv_axis_names
    self.ragged_lengths_names = ragged_lengths_names
    self.compute_axis_order = compute_axis_order
    self.key_axis_order = key_axis_order
    self.reshape_q = reshape_q
    self.dropout_rate = dropout_rate
    self.dtype = dtype
    self.quant = quant
    self.kv_quant = kv_quant
    self.causal_block_size = getattr(self.config, "causal_block_size", None)
    if self.attention_type == AttentionType.BLOCK_DIFFUSION:
      if self.causal_block_size is None or self.causal_block_size <= 0:
        raise ValueError("causal_block_size must be positive for block-diffusion attention")
      if self.attention_kernel not in ("autoselected", "dot_product", "flash"):
        raise ValueError("Block-diffusion attention is supported only by dot_product attention and TPU Splash attention.")
    # Block sizes are only used by TPU splash attention kernels. Exclude non-splash kernels
    if self.attention_kernel not in (
        "dot_product",
        "paged",
        "vllm_rpa",
        "vllm_batched_rpa",
        "cudnn_flash_te",
        "cudnn_flash_jax",
    ):
      if self.attention_type == AttentionType.LOCAL_SLIDING:
        self.block_q = self.config.local_sa_block_q
        self.block_kv = self.config.local_sa_block_kv
        self.block_kv_compute = self.config.local_sa_block_kv_compute
        self.eval_block_q = self.config.eval_local_sa_block_q
        self.eval_block_kv = self.config.eval_local_sa_block_kv
        self.eval_block_kv_compute = self.config.eval_local_sa_block_kv_compute
        self.block_q_dkv = self.config.local_sa_block_q_dkv
        self.block_kv_dkv = self.config.local_sa_block_kv_dkv
        self.block_kv_dkv_compute = self.config.local_sa_block_kv_dkv_compute
        self.block_q_dq = self.config.local_sa_block_q_dq
        self.block_kv_dq = self.config.local_sa_block_kv_dq
        self.use_fused_bwd_kernel = self.config.local_sa_use_fused_bwd_kernel
        self.q_layout = self.config.local_sa_q_layout
        self.k_layout = self.config.local_sa_k_layout
        self.v_layout = self.config.local_sa_v_layout
        self.eval_q_layout = self.config.eval_local_sa_q_layout
        self.eval_k_layout = self.config.eval_local_sa_k_layout
        self.eval_v_layout = self.config.eval_local_sa_v_layout
        self.use_splash_scheduler = self.config.local_use_splash_scheduler
        self.fuse_reciprocal = self.config.local_sa_fuse_reciprocal
        self.use_base2_exp = self.config.local_sa_use_base2_exp
        # Diagonal sub-tile skipping requires a pure causal mask.
        self.qk_diag_skip = False
        self.sv_diag_skip = False
      else:
        self.block_q = self.config.sa_block_q
        self.block_kv = self.config.sa_block_kv
        self.block_kv_compute = self.config.sa_block_kv_compute
        self.eval_block_q = self.config.eval_sa_block_q
        self.eval_block_kv = self.config.eval_sa_block_kv
        self.eval_block_kv_compute = self.config.eval_sa_block_kv_compute
        self.block_q_dkv = self.config.sa_block_q_dkv
        self.block_kv_dkv = self.config.sa_block_kv_dkv
        self.block_kv_dkv_compute = self.config.sa_block_kv_dkv_compute
        self.block_q_dq = self.config.sa_block_q_dq
        self.block_kv_dq = self.config.sa_block_kv_dq
        self.use_fused_bwd_kernel = self.config.sa_use_fused_bwd_kernel
        self.q_layout = self.config.sa_q_layout
        self.k_layout = self.config.sa_k_layout
        self.v_layout = self.config.sa_v_layout
        self.eval_q_layout = self.config.eval_sa_q_layout
        self.eval_k_layout = self.config.eval_sa_k_layout
        self.eval_v_layout = self.config.eval_sa_v_layout
        self.use_splash_scheduler = self.config.use_splash_scheduler
        self.fuse_reciprocal = self.config.sa_fuse_reciprocal
        self.use_base2_exp = self.config.sa_use_base2_exp
        self.qk_diag_skip = self.config.sa_qk_diag_skip
        self.sv_diag_skip = self.config.sa_sv_diag_skip
    self.attn_logits_soft_cap = attn_logits_soft_cap
    self.sliding_window_size = sliding_window_size
    self.chunk_attn_window_size = chunk_attn_window_size
    self.use_ragged_attention = use_ragged_attention
    self.ragged_block_size = ragged_block_size
    # Only the cudnn_flash_te bridge draws from these, and only with attention dropout
    # on; holding them otherwise leaves dead RNG state in the model.
    self.rngs = rngs if dropout_rate > 0.0 else None
    if self.attention_kernel == "flash" and self.context_parallel_strategy == "ring":
      target_hardware = self.mesh.devices[(0,) * self.mesh.devices.ndim].platform
      if target_hardware == "tpu":
        if not self.config.use_tokamax_splash:
          raise ValueError("TPU Tokamax ring attention requires use_tokamax_splash=True.")
        if self.config.use_jax_splash:
          raise ValueError("TPU Tokamax ring attention requires use_jax_splash=False.")
        if self.attention_type not in (AttentionType.GLOBAL, AttentionType.MLA):
          raise ValueError("TPU Tokamax ring attention supports only attention_type='global' or 'mla'.")
        if self.attention_type == AttentionType.MLA:
          if self.config.packing:
            raise ValueError("TPU Tokamax ring attention with MLA does not support packing yet.")
          if self.config.use_batch_split_schedule:
            raise ValueError("TPU Tokamax ring attention with MLA does not support the DeepSeek batch-split schedule.")

        context_axis = self.config.context_sharding
        axis_names_q = self._logical_to_mesh_axes(self.flash_axis_names_q)
        axis_names_kv = self._logical_to_mesh_axes(self.flash_axis_names_kv)
        axis_names_kv = tokamax_ring_attention.with_sequence_axis(
            axis_names_kv,
            context_axis,
            sequence_dim=2,
        )
        tokamax_ring_attention.validate_ring_mesh_axis(
            axis_names_q=axis_names_q,
            axis_names_kv=axis_names_kv,
            sequence_dim_q=2,
            sequence_dim_kv=2,
            mesh=self.mesh,
            ring_axis=context_axis,
        )
        tokamax_ring_attention.validate_head_sharding(
            axis_names_q=axis_names_q,
            axis_names_kv=axis_names_kv,
            mesh=self.mesh,
            num_query_heads=self.num_query_heads,
            num_kv_heads=self.num_kv_heads,
            head_dim_q=1,
            head_dim_kv=1,
        )
        tokamax_ring_attention.validate_dkv_sharding(
            axis_names_q=axis_names_q,
            axis_names_kv=axis_names_kv,
            dkv_dim_q=3,
            dkv_dim_kv=3,
        )
    if self.attention_kernel == "flash" and self.context_parallel_strategy == "ulysses":
      target_hardware = self.mesh.devices[(0,) * self.mesh.devices.ndim].platform
      if target_hardware != "tpu":
        raise ValueError("Ulysses context parallelism (context_parallel_strategy='ulysses') is only supported on TPU.")
      if not self.config.use_tokamax_splash:
        raise ValueError("TPU Ulysses attention requires use_tokamax_splash=True.")
      if self.config.use_jax_splash:
        raise ValueError("TPU Ulysses attention requires use_jax_splash=False.")
      if self.attention_type not in (AttentionType.GLOBAL, AttentionType.FULL):
        raise ValueError("TPU Ulysses attention supports only global causal or full attention.")
      if self.config.enable_dropout and self.dropout_rate > 0.0:
        raise ValueError("TPU Ulysses attention does not support dropout yet.")
      if self.use_ragged_attention:
        raise ValueError("TPU Ulysses attention does not support ragged attention.")

      context_axis = self.config.context_sharding
      axis_names_q = self._logical_to_mesh_axes(self.flash_axis_names_q)
      axis_names_kv = self._logical_to_mesh_axes(self.flash_axis_names_kv)
      axis_names_kv = ulysses_attention.with_sequence_axis(
          axis_names_kv,
          context_axis,
          sequence_dim=2,
      )
      ulysses_attention.validate_ulysses_mesh_axis(
          axis_names_q=axis_names_q,
          axis_names_kv=axis_names_kv,
          sequence_dim_q=2,
          sequence_dim_kv=2,
          mesh=self.mesh,
          ulysses_axis=context_axis,
      )
      if self.mesh.shape[context_axis] <= 1:
        raise ValueError("TPU Ulysses attention requires a context parallel mesh axis larger than one.")
      ulysses_attention.validate_head_sharding(
          axis_names_q=axis_names_q,
          axis_names_kv=axis_names_kv,
          mesh=self.mesh,
          num_query_heads=self.num_query_heads,
          num_kv_heads=self.num_kv_heads,
          head_dim_q=1,
          head_dim_kv=1,
          ulysses_size=self.mesh.shape[context_axis],
          attention_label="TPU Ulysses attention",
          allow_kv_head_replication=True,
      )
      ulysses_attention.validate_dkv_sharding(
          axis_names_q=axis_names_q,
          axis_names_kv=axis_names_kv,
          dkv_dim_q=3,
          dkv_dim_kv=3,
          attention_label="TPU Ulysses attention",
      )
    if self.attention_kernel == "flash" and self.context_parallel_strategy == "usp":
      target_hardware = self.mesh.devices[(0,) * self.mesh.devices.ndim].platform
      if target_hardware != "tpu":
        raise ValueError("USP context parallelism (context_parallel_strategy='usp') is only supported on TPU.")
      if not self.config.use_tokamax_splash:
        raise ValueError("TPU USP attention requires use_tokamax_splash=True.")
      if self.config.use_jax_splash:
        raise ValueError("TPU USP attention requires use_jax_splash=False.")
      if self.attention_type != AttentionType.GLOBAL:
        raise ValueError("TPU USP attention is initially supported only for global causal attention.")
      if self.config.enable_dropout and self.dropout_rate > 0.0:
        raise ValueError("TPU USP attention does not support dropout yet.")
      if self.use_ragged_attention:
        raise ValueError("TPU USP attention does not support ragged attention.")

      ring_axis = self.config.context_sharding
      ulysses_axis = self.config.ulysses_context_sharding
      axis_names_q = self._logical_to_mesh_axes(self.flash_axis_names_q)
      axis_names_kv = self._logical_to_mesh_axes(self.flash_axis_names_kv)
      axis_names_kv = usp_attention.with_usp_sequence_axes(
          axis_names_kv,
          ring_axis,
          ulysses_axis,
          sequence_dim=2,
      )
      usp_attention.validate_usp_mesh_axes(
          axis_names_q=axis_names_q,
          axis_names_kv=axis_names_kv,
          sequence_dim_q=2,
          sequence_dim_kv=2,
          mesh=self.mesh,
          ring_axis=ring_axis,
          ulysses_axis=ulysses_axis,
      )
      if self.mesh.shape[ring_axis] <= 1:
        raise ValueError("TPU USP attention requires a context parallel mesh axis larger than one.")
      if self.mesh.shape[ulysses_axis] <= 1:
        raise ValueError("TPU USP attention requires a context ulysses parallel mesh axis larger than one.")
      ulysses_attention.validate_head_sharding(
          axis_names_q=axis_names_q,
          axis_names_kv=axis_names_kv,
          mesh=self.mesh,
          num_query_heads=self.num_query_heads,
          num_kv_heads=self.num_kv_heads,
          head_dim_q=1,
          head_dim_kv=1,
          ulysses_size=self.mesh.shape[ulysses_axis],
          attention_label="TPU USP attention",
      )
      ulysses_attention.validate_dkv_sharding(
          axis_names_q=axis_names_q,
          axis_names_kv=axis_names_kv,
          dkv_dim_q=3,
          dkv_dim_kv=3,
          attention_label="TPU USP attention",
      )

  def _logical_to_mesh_axes(self, logical_name):
    logical_rules = get_logical_axis_rules()
    return logical_to_mesh_axes(logical_name, mesh=self.mesh, rules=logical_rules)

  @property
  def context_parallel_strategy(self) -> str:
    return resolve_context_parallel_strategy(self.config, self.attention_type)

  def _context_parallel_size(self) -> int:
    """Number of ways the query sequence is actually sharded, per the active rules.

    `config.context_sharding` is derived once from `logical_axis_rules`, but the
    ambient rules can differ from those - the eval loop runs under
    `logical_axis_rules_for_eval` when `custom_mesh_and_rule_for_eval` is set.
    Resolving `activation_q_length` against the ambient rules keeps this count
    consistent with the PartitionSpec the kernel is sharded with; reading the
    static field instead lets the two disagree (e.g. a Splash kernel built for
    one shard handed to a 4-way `shard_map`).

    The Ulysses axis is excluded: under USP the query sequence is split over both
    the ring and Ulysses axes, but `cp_size` refers to the ring extent alone.
    """
    if self.mesh is None:
      return 1
    q_seq_axes = self._logical_to_mesh_axes((Q_LENGTH,))[0]
    if q_seq_axes is None:
      return 1
    if isinstance(q_seq_axes, str):
      q_seq_axes = (q_seq_axes,)
    return math.prod(
        self.mesh.shape[axis]
        for axis in q_seq_axes
        if axis is not None and axis != self.config.ulysses_context_sharding and axis in self.mesh.shape
    )

  def _load_balanced_context_parallel(self, sequence_load_balanced: bool = False) -> bool:
    """Whether the load-balanced CP path is valid for this call.

    `sequence_load_balanced=True` means the caller (`Attention.__call__` under
    `context_parallel_attention_load_balance`) has itself permuted Q/K/V, positions and
    segment ids into DUAL_CHUNK_SWAP order for exactly `_context_parallel_size()` shards
    (see `attention_load_balance_context_size`), so the load-balanced path applies.

    Otherwise `context_parallel_load_balance` on its own is not enough. The load-balanced
    path assumes the batch arrives in DUAL_CHUNK_SWAP order: the mask bakes that
    permutation into a static `q_sequence`, and `wrap_flash_attention` restores
    K/V to contiguous order. The input pipeline applies that order once, for one
    specific cp_size, so the kernel may only take this path when it shards the
    query exactly that many ways.

    Equality, not `> 1`: a cp=2 train mesh with a cp=4 eval mesh is as wrong as
    1 vs 4. A mismatch does not raise - it reorders K/V that were never permuted
    and hands rows a `q_sequence` that lets them attend to the future - so fall
    back to the plain causal path, which is correct at any shard count.
    """
    cp_size = self._context_parallel_size()
    if sequence_load_balanced:
      return cp_size > 1
    return cp_size > 1 and max_utils.reordered_cp_size(self.config, self.mesh) == cp_size

  def attention_load_balance_context_size(self, model_mode: str) -> int:
    """How many context shards `Attention.__call__` should load-balance over; 1 means off.

    Under `context_parallel_attention_load_balance` the attention layer permutes its own
    input into DUAL_CHUNK_SWAP order and undoes it on the output, so the batch and every
    other layer stay in natural order. That needs the query sequence to be sharded over
    exactly the `context_sharding` axis under the ambient rules. When it is not (e.g. an
    eval rule without context parallelism) or outside training, this returns 1 and the
    layer runs the plain causal path, which is correct at any shard count.

    Only plain causal layers (`AttentionType.GLOBAL`) are balanced. Other layers keep
    natural order: a FULL (bidirectional) layer such as a vision encoder has no causal
    imbalance to fix, and may take its rotary angles from the natural token order rather
    than from the positions that travel with the permuted tokens.
    """
    if not self.config.context_parallel_attention_load_balance or model_mode != MODEL_MODE_TRAIN or self.mesh is None:
      return 1
    if self.attention_type != AttentionType.GLOBAL:
      return 1
    context_axis = self.config.context_sharding
    q_seq_axes = mesh_axes_for_dim(self._logical_to_mesh_axes((Q_LENGTH,))[0])
    if q_seq_axes != (context_axis,):
      return 1
    cp_size = self.mesh.shape[context_axis]
    return cp_size if cp_size % 2 == 0 else 1

  def reorder_for_attention_load_balance(self, x: Array | None, *, to_natural: bool = False) -> Array | None:
    """Moves a `[batch, seq, ...]` activation between natural and DUAL_CHUNK_SWAP order.

    The sequence dim is sharded over `context_sharding`, the batch dim as the attention
    batch (`BATCH_ATTN`) and the embed dim of a `[batch, seq, embed]` activation as `ATTN_EMBED`
    under the ambient rules. See `tokamax_ring_attention.reorder_for_load_balance`.
    """
    return tokamax_ring_attention.reorder_for_load_balance(
        x,
        mesh=self.mesh,
        axis_name=self.config.context_sharding,
        batch_axes=self._logical_to_mesh_axes((BATCH_ATTN,))[0],
        to_natural=to_natural,
        order=self.config.context_parallel_attention_load_balance_order,
        embed_axes=self._logical_to_mesh_axes((ATTN_EMBED,))[0],
    )

  def check_attention_inputs(self, query: Array, key: Array | qwix.QArray, value: Array | qwix.QArray) -> None:
    """Check attention inputs."""

    assert key.ndim == value.ndim, f"k (dim {key.ndim}), v (dim {value.ndim}) must have same rank."
    assert query.shape[:-3] == key.shape[:-3] == value.shape[:-3], (
        f"{query.shape[:-3]=}, {key.shape[:-3]=}, {value.shape[:-3]=} batch" " dims must match."
    )
    assert key.shape[-2] == value.shape[-2], "k, v num_kv_heads must match."
    assert key.shape[-3] == value.shape[-3], "k, v lengths must match."
    assert query.shape[-1] == key.shape[-1], "q, k depths must match."

  def _maybe_shard_with_pspec(self, inputs, pspec: jax.sharding.PartitionSpec | None):
    if inputs is None or self.mesh is None or pspec is None:
      return inputs
    return maybe_shard_with_pspec(
        inputs,
        pspec,
        mesh=self.mesh,
        shard_mode=self.config.shard_mode,
        debug_sharding=self.config.debug_sharding,
        extra_stack_level=1,
    )

  def _decode_cache_positions(self, segment_positions, decoder_segment_ids, s_len, kv_cache_part):
    """Absolute query and key positions for a single-token decode step over one KV cache.

    Prefill cache slot i holds position i. The AR cache is written in order from
    the first decode step, so its newest valid slot holds the query token.

    Returns:
      (abs_q [batch, 1, 1], abs_k [batch, 1, s_len]), or None when the cache part,
      the query position or the AR cache segment ids are unknown.
    """
    if kv_cache_part is None or segment_positions is None:
      return None
    abs_q = segment_positions[:, :, None]
    slots = jnp.arange(s_len)[None, None, :]
    if kv_cache_part == "prefill":
      return abs_q, jnp.broadcast_to(slots, abs_q.shape[:2] + (s_len,))
    if decoder_segment_ids is None:
      return None
    valid = decoder_segment_ids[:, :s_len] == DECODING_ACTIVE_SEQUENCE_INDICATOR
    newest = jnp.max(jnp.where(valid, jnp.arange(s_len)[None, :], -1), axis=-1)[:, None, None]
    return abs_q, abs_q - newest + slots

  def generate_attention_mask(
      self,
      query,
      key,
      decoder_segment_ids: Array | None,
      model_mode: str,
      previous_chunk: Any = None,
      bidirectional_mask: Any = None,
      compressed_mask: Optional[Array] = None,
      segment_positions: Array | None = None,
      pad_kv_total: int = 0,
      decoder_segment_ids_kv: Optional[Array] = None,
      attention_type: AttentionType | None = None,
      kv_cache_part: str | None = None,
      sequence_load_balanced: bool = False,
  ) -> Array | None:
    """Generates a combined attention mask for Transformer models.

    This function constructs an attention mask by potentially combining
    several types of masks based on the input parameters and model
    configuration. The generated mask dictates which query-key pairs are
    allowed to attend to each other.

    The masking logic can enforce:
    1.  **Sequence Separation:** Using `decoder_segment_ids`, attention is
      confined within distinct sequences in a batch. This is crucial when
      multiple unrelated sequences are packed together.
    2.  **Causality:** Preventing attention to future positions. This is
      standard for autoregressive decoding. For chunked prefill, as
      described in the SARATHI paper [2], causality is adjusted based
      on `previous_chunk` information.
    3.  **Specialized Attention Patterns:** Depending on `attention_type`,
      it can apply:
      * Local Sliding Window Attention: Restricts attention to a
          fixed-size window around each query position.
      * Compressed Attention (DeepSeek-V4): Combines an uncompressed sliding
          window attention mask over the recent prefix of length
          s_len = kv_seq_len - c_len with a pre-computed compressed mask over
          the compressed KV memory blocks of length c_len.
      * Chunk Attention: Divides sequences into chunks and applies
          masking at the chunk level.
    4.  **Bidirectional Attention for Sub-sequences:** If `bidirectional_mask`
      is provided (e.g., for image tokens in a multimodal model) and an
      `output_mask` exists, those blocks attend bidirectionally within the same
      `decoder_segment_ids` (clamped by the `LOCAL_SLIDING` window lower bound
      when present) and are OR-ed into `output_mask`. Passing
      `bidirectional_mask` with load-balanced context parallelism raises
      `ValueError`.

    The overall approach and specific masking techniques are influenced by
    efficient attention mechanisms like those found in the Pallas MHA
    Flash Attention reference [1].

    Args:
      query: The query tensor, typically of shape `[batch_size,
        q_sequence_length, num_heads, head_dim]`. Used primarily for deriving
        sequence length.
      key: The key tensor, typically of shape `[batch_size, kv_sequence_length,
        num_heads, head_dim]`. Used primarily for deriving sequence length.
      decoder_segment_ids: Optional `Array` of shape `[batch_size,
        q_sequence_length]`. Identifies distinct sequences within the batch.
        Attention is restricted to elements within the same segment ID. In
        autoregressive mode, specific values (e.g.,
        `common_types.DECODING_ACTIVE_SEQUENCE_INDICATOR`) can mark the
        currently active sequence for decoding.
      model_mode: A string (e.g., `common_types.MODEL_MODE_AUTOREGRESSIVE`,
        `MODEL_MODE_PREFILL`) indicating the operational mode. This
        significantly influences mask generation, particularly how causality and
        segment separation are handled.
      previous_chunk: Optional. Information about previously processed key/value
        chunks, often a tensor representing the previous keys/values. Used to
        correctly offset causal masks in chunked attention or streaming
        scenarios. Its shape might be `[batch_size, prev_kv_sequence_length,
        ...]`.
      bidirectional_mask: Optional `Array` of shape `[batch_size,
        kv_sequence_length]`. If provided, this boolean mask indicates tokens
        (e.g., image tokens) that are allowed to attend bidirectionally. The
        resulting block-wise bidirectional mask is combined with other masks
        using a logical OR.
      compressed_mask: Optional `Array`. A pre-computed attention mask for
        compressed kv blocks (e.g., DeepSeek-V4 compressed attention). If provided, it is
        concatenated with the dynamically generated uncompressed mask.
      segment_positions: Optional `Array` of shape `[batch_size,
        q_sequence_length]`. Identifies original positions for load-balanced
        context-parallel inputs.
      pad_kv_total: Number of padding tokens prepended to compressed KV blocks to satisfy exact
        block-size alignment required by Splash kernels.
      decoder_segment_ids_kv: Optional `Array` of shape `[batch_size,
        kv_sequence_length]`. Identifies distinct sequences for keys/values.
      attention_type: Optional `AttentionType` overriding the layer's own for
        this call. Lets a caller ask for a subset of the usual mask, e.g. a
        kernel that applies causality and the sliding window itself and only
        needs sequence separation. Defaults to `self.attention_type`.
      kv_cache_part: In single-token decode, which KV cache `key` comes from:
        "prefill" or "ar". With `segment_positions`, the sliding window is then
        measured between true query and key positions. None keeps the
        slot-index approximation.
      sequence_load_balanced: Whether the caller permuted the query/key tokens
        into DUAL_CHUNK_SWAP order itself (`context_parallel_attention_load_balance`).
        Causality is then taken from `segment_positions`, which must be set.

    Returns:
      An `Array` representing the attention mask, with shape
       `[batch_size, 1, 1, q_sequence_length, kv_sequence_length]`.
      It is broadcastable to the shape
       `[batch_size, num_kv_heads, group_size=n_q // n_kv, q_sequence_length,
       kv_sequence_length]`.
      Positions with `0.0` allow attention, while positions with
       `DEFAULT_MASK_VALUE` (a large negative number) prevent it.
      Returns `None` if no masking is determined to be necessary based on
       the inputs and configuration.

    References:
      [1] JAX Pallas MHA Flash Attention:
          https://github.com/jax-ml/jax/blob/main/jax/experimental/pallas/ops/tpu/flash_attention.py
      [2] SARATHI: Efficient LLM Inference by Piggybacking Decodes with
          Chunked Prefills - ArXiv:2308.16369 (https://arxiv.org/abs/2308.16369)
    """
    attention_type = self.attention_type if attention_type is None else attention_type
    if sequence_load_balanced and segment_positions is None:
      raise ValueError("A load-balanced (DUAL_CHUNK_SWAP) token order needs segment_positions to build the causal mask.")
    mask = None
    if model_mode == MODEL_MODE_AUTOREGRESSIVE and decoder_segment_ids is not None:
      mask = decoder_segment_ids[:, None, None, None, :] == DECODING_ACTIVE_SEQUENCE_INDICATOR
    elif decoder_segment_ids is not None:
      seg_kv = decoder_segment_ids_kv if decoder_segment_ids_kv is not None else decoder_segment_ids

      # With TSP/CP, all-gather seq dim prior to broadcast to avoid large all-to-all on broadcasted ids.
      key_sharding = self._logical_to_mesh_axes((SEGMENT_ID_BATCH, None))
      decoder_segment_ids = self._maybe_shard_with_pspec(decoder_segment_ids, key_sharding)
      seg_kv = self._maybe_shard_with_pspec(seg_kv, key_sharding)

      mask = (decoder_segment_ids[:, :, None] == seg_kv[:, None, :]) & (seg_kv[:, None, :] >= 0)
      mask = mask[:, None, None, :, :]

    _, q_seq_len, _, _ = query.shape
    _, kv_seq_len, _, _ = key.shape
    next_pos = 0
    if previous_chunk is not None:
      next_pos = previous_chunk.shape[1]
      if mask is not None:
        mask = mask[:, :, :, next_pos : next_pos + q_seq_len, :]
    elif model_mode == MODEL_MODE_AUTOREGRESSIVE and q_seq_len == 1:
      # In autoregression, the query position is the last position in the KV sequence.
      next_pos = kv_seq_len - 1
    use_segment_positions = (
        segment_positions is not None
        and self._load_balanced_context_parallel(sequence_load_balanced)
        and previous_chunk is None
        and model_mode != MODEL_MODE_AUTOREGRESSIVE
    )
    if use_segment_positions:
      position_row_ids = segment_positions[:, :, None]
      position_col_ids = segment_positions[:, None, :]

    causal_mask = None
    if model_mode != MODEL_MODE_AUTOREGRESSIVE and attention_type not in (
        AttentionType.FULL,
        AttentionType.COMPRESSED,
        AttentionType.BLOCK_DIFFUSION,
    ):
      if use_segment_positions:
        causal_mask = (position_col_ids <= position_row_ids)[:, None, None, :, :]
      else:
        mask_shape = (q_seq_len, kv_seq_len)
        # row_ids indicates the position of query
        # col_ids indicates the position of kv
        row_ids = jax.lax.broadcasted_iota(jnp.int32, mask_shape, 0)
        col_ids = jax.lax.broadcasted_iota(jnp.int32, mask_shape, 1)
        # Attention mask for chunked prefill is generated in the same way
        # as mentioned in SARATHI - https://arxiv.org/abs/2308.16369
        causal_mask = (col_ids <= row_ids + next_pos)[None, None, None, :, :]

    output_mask = None
    if (mask is not None) and (causal_mask is not None):
      output_mask = jnp.logical_and(mask, causal_mask)
    elif mask is not None:
      output_mask = mask
    elif causal_mask is not None:
      output_mask = causal_mask

    window_lower_bound = None
    if attention_type == AttentionType.LOCAL_SLIDING and output_mask is not None:
      if self.sliding_window_size is None:
        raise ValueError("Sliding_window_size must be set if Local Sliding attention type")

      if use_segment_positions:
        row_ids_sliding = position_row_ids
        col_ids_sliding = position_col_ids
      else:
        row_ids_sliding = jax.lax.broadcasted_iota(jnp.int32, (q_seq_len, 1), 0) + next_pos
        col_ids_sliding = jax.lax.broadcasted_iota(jnp.int32, (1, kv_seq_len), 1)
      window_lower_bound = col_ids_sliding > (row_ids_sliding - self.sliding_window_size)
      sliding_mask = window_lower_bound & (col_ids_sliding <= row_ids_sliding)
      if use_segment_positions:
        sliding_mask = sliding_mask[:, None, None, :, :]
      if model_mode == MODEL_MODE_AUTOREGRESSIVE and q_seq_len == 1:
        decode_positions = self._decode_cache_positions(segment_positions, decoder_segment_ids, kv_seq_len, kv_cache_part)
        if decode_positions is not None:
          distance = decode_positions[0] - decode_positions[1]
          sliding_mask = ((distance >= 0) & (distance < self.sliding_window_size))[:, None, None, :, :]
      output_mask = sliding_mask * output_mask
    elif attention_type == AttentionType.COMPRESSED:
      # DeepSeek-V4 Compressed Attention decomposes the full KV sequence of length
      # `kv_seq_len` into two distinct contiguous partitions:
      #   1. Uncompressed Recent Prefix (length `s_len = kv_seq_len - c_len`):
      #      Standard full-resolution tokens subject to causal and local sliding
      #      window constraints (`self.sliding_window_size`).
      #   2. Compressed Memory Blocks (length `c_len`):
      #      Pre-compressed / indexed KV representations (e.g. CSA / HCA) governed
      #      by `compressed_mask`.
      #
      # The resulting attention mask is the concatenation of the uncompressed
      # sliding mask and the compressed mask along the KV sequence dimension:
      #   mask = [expanded_uncompressed_mask, compressed_mask]  (shape: [B, 1, 1, Q, S + C])
      c_len = compressed_mask.shape[-1] if compressed_mask is not None else 0
      s_len = kv_seq_len - c_len

      def get_sliding_mask(s_len):
        """Constructs the causal and sliding window boolean mask for uncompressed tokens.

        Handles three distinct operational modes:
          Case 1 (Autoregressive single-token decoding):
            Queries arrive one token at a time (q_seq_len == 1). In the KV cache,
            active cached tokens are located at indices 0..max_valid. We map cached
            indices to logical positions relative to abs_q, and enforce the causal
            sliding window: 0 <= (abs_q - abs_k) < sliding_window_size.
          Case 2 (Load-balanced Context Parallelism):
            Tokens are distributed non-contiguously across TPU devices.
            `segment_positions` contains the original global token indices for each
            local slice, so row/col coordinates are derived from `position_row_ids`
            and `position_col_ids`.
          Case 3 (Training & standard prefill on packed sequences):
            In packed datasets (e.g. C4), multiple documents are concatenated into
            a single contiguous sequence buffer [0..L-1].
            - We compute causal distance using contiguous global buffer coordinates:
                row_ids = [0..Q-1] + next_pos,  col_ids = [0..S-1]
                distance = row_ids - col_ids
                in_window = (0 <= distance < sliding_window_size)
            - IMPORTANT: We do NOT use per-document `segment_positions` (which reset
              to 0 at each document boundary) for row_ids or col_ids here. If per-doc
              positions were used with buffer indices, subtraction across packed
              document boundaries would produce negative values (e.g. pos_q - col_k < 0),
              erroneously masking out valid intra-document tokens and causing training
              loss explosions. Document boundary isolation is handled strictly and
              independently by `decoder_segment_ids`.
        """
        if model_mode == MODEL_MODE_AUTOREGRESSIVE and q_seq_len == 1:
          # --- CASE 1: Single-token Autoregressive Decoding ---
          decode_positions = self._decode_cache_positions(segment_positions, decoder_segment_ids, s_len, kv_cache_part)
          if decode_positions is not None:
            distance = decode_positions[0] - decode_positions[1]
            in_window = (distance < self.sliding_window_size) if self.sliding_window_size is not None else True
            return in_window & (distance >= 0)
          # Safely use segment_positions if provided, or fall back to next_pos
          if segment_positions is not None:
            abs_q = segment_positions[:, :, None]
          else:
            local_next = next_pos[:, None] if isinstance(next_pos, jax.Array) else next_pos
            abs_q = jnp.arange(q_seq_len)[None, :, None] + local_next

          if decoder_segment_ids is not None:
            # Find the highest valid slot index in the KV cache for each sequence in the batch
            is_valid = decoder_segment_ids[:, :s_len] == DECODING_ACTIVE_SEQUENCE_INDICATOR
            valid_indices = jnp.where(is_valid, jnp.arange(s_len)[None, :], -1)
            max_valid = jnp.max(valid_indices, axis=-1, keepdims=True)  # [batch, 1]

            # Determine whether each sequence in the batch is actively decoding (has valid cache slots)
            is_ar_cache = max_valid[:, :, None] >= 0  # [batch, 1, 1]

            # Active decode: align cache slot indices `i` so slot `max_valid` corresponds to `abs_q`
            i = jnp.arange(s_len)[None, None, :]
            abs_k_ar = abs_q - max_valid[:, :, None] + i
            abs_k_prefill = jnp.broadcast_to(i, abs_k_ar.shape)

            abs_k = jnp.where(is_ar_cache, abs_k_ar, abs_k_prefill)
          else:
            abs_k = jnp.arange(s_len)[None, None, :]

          distance = abs_q - abs_k
          in_window = (distance < self.sliding_window_size) if self.sliding_window_size is not None else True
          return in_window & (distance >= 0)

        # --- CASE 2 & 3: Prefill and Training Phases (q_seq_len > 1) ---
        if use_segment_positions:
          # Case 2: Context Parallelism — use global token positions from CP sharding
          row_ids = position_row_ids
          col_ids = position_col_ids[:, :, :s_len]
        else:
          # Case 3: Standard Training / Prefill on Packed Sequences.
          # Use contiguous global buffer coordinates so causal/sliding distance is valid
          # across all packed documents. Cross-document masking is handled by decoder_segment_ids.
          local_next = next_pos[:, None] if isinstance(next_pos, jax.Array) else next_pos
          row_ids = jnp.arange(q_seq_len)[None, :, None] + local_next
          col_ids = jnp.arange(s_len)[None, None, :]

        distance = row_ids - col_ids
        in_window = (distance < self.sliding_window_size) if self.sliding_window_size is not None else True
        return in_window & (distance >= 0)

      uncompressed_mask = get_sliding_mask(s_len)

      max_ndim = max(
          uncompressed_mask.ndim,
          compressed_mask.ndim if compressed_mask is not None else 0,
          output_mask.ndim if output_mask is not None else 0,
          4,
      )

      def _align_mask(m, target_ndim):
        """Expands singleton batch/head leading dimensions to match target_ndim (e.g. 5D)."""
        if m is None or m.ndim >= target_ndim:
          return m
        return m.reshape(m.shape[:1] + (1,) * (target_ndim - m.ndim) + m.shape[1:])

      expanded_uncompressed_mask = _align_mask(uncompressed_mask, max_ndim)

      if compressed_mask is None:
        # No compressed KV blocks present (e.g. pure sliding window without compression)
        if output_mask is not None:
          output_mask = _align_mask(output_mask, max_ndim)
          output_mask = expanded_uncompressed_mask * output_mask
        else:
          output_mask = expanded_uncompressed_mask
        return jnp.where(output_mask, 0.0, DEFAULT_MASK_VALUE)

      # --- Combine Uncompressed Mask with Compressed KV Memory Mask ---
      compressed_mask = _align_mask(compressed_mask, max_ndim)
      target_shape = compressed_mask.shape[:-1] + (s_len,)
      expanded_uncompressed_mask = jnp.broadcast_to(expanded_uncompressed_mask, target_shape)

      # Prepend padding to compressed blocks if required for Splash Attention tile alignment
      if pad_kv_total > 0 and compressed_mask is not None:
        pad_width = [(0, 0)] * (compressed_mask.ndim - 1) + [(pad_kv_total, 0)]
        compressed_mask = jnp.pad(
            compressed_mask,
            pad_width,
            constant_values=DEFAULT_MASK_VALUE,
        )

      # Apply document segment separation (decoder_segment_ids) to both uncompressed & compressed tokens
      if output_mask is not None:
        output_mask_aligned = _align_mask(output_mask, max_ndim)
        expanded_uncompressed_mask = expanded_uncompressed_mask & output_mask_aligned[..., :s_len]
        if output_mask_aligned.shape[-1] > s_len:
          comp_seg_mask = output_mask_aligned[..., s_len : s_len + compressed_mask.shape[-1]]
          compressed_mask = jnp.where(comp_seg_mask, compressed_mask, DEFAULT_MASK_VALUE)

      # Convert boolean uncompressed mask to additive float mask (0.0=attend, DEFAULT_MASK_VALUE=masked)
      expanded_uncompressed_mask = jnp.where(expanded_uncompressed_mask, 0.0, DEFAULT_MASK_VALUE).astype(
          compressed_mask.dtype
      )
      # Concatenate uncompressed prefix mask and compressed memory block mask along KV sequence axis
      return jnp.concatenate([expanded_uncompressed_mask, compressed_mask], axis=-1)

    elif attention_type == AttentionType.CHUNK and output_mask is not None:
      if use_segment_positions:
        same_chunk = (position_row_ids // self.chunk_attn_window_size) == (
            position_col_ids // self.chunk_attn_window_size
        )
        chunk_mask = (same_chunk & (position_row_ids >= position_col_ids))[:, None, None, :, :]
      else:
        chunk_mask = _generate_chunk_attention_mask(
            mask_shape=(q_seq_len, kv_seq_len),
            chunk_size=self.chunk_attn_window_size,
            q_offset=next_pos,
        )
      output_mask = chunk_mask * output_mask

    # For standard token-by-token autoregressive decoding, keep the existing
    # causal mask path unchanged. BD3LM generation instead uses block-level
    # parallel sampling.
    elif attention_type == AttentionType.BLOCK_DIFFUSION and model_mode != MODEL_MODE_AUTOREGRESSIVE:
      if use_segment_positions:
        block_mask = ((position_row_ids // self.causal_block_size) >= (position_col_ids // self.causal_block_size))[
            :, None, None, :, :
        ]
      else:
        block_mask = _generate_block_causal_attention_mask(
            mask_shape=(q_seq_len, kv_seq_len),
            causal_block_size=self.causal_block_size,
            q_offset=next_pos,
        )[None, None, None, :, :]
      output_mask = block_mask if output_mask is None else jnp.logical_and(output_mask, block_mask)

    if bidirectional_mask is not None and output_mask is not None:
      if use_segment_positions:
        raise ValueError("`bidirectional_mask` is not supported with load-balanced context parallelism.")
      image_mask = _make_bidirectional_block_mask(bidirectional_mask)[:, None, None, ...]
      if window_lower_bound is not None:
        # Local sliding-window layers compute AND(sliding_window, OR(causal,
        # image_block)), so the lower bound applies to image tokens too instead
        # of letting an image block bypass the sliding window.
        image_mask = image_mask & window_lower_bound
      if mask is not None:
        image_mask = image_mask & mask
      output_mask = output_mask | image_mask

    return jnp.where(output_mask, 0.0, DEFAULT_MASK_VALUE) if output_mask is not None else None

  def calculate_moba_gate_logic(self, q_item, k_item, q_pos_item):
    """Computes the block-level MoBA gating intermediates for one batch item.

    Args:
      q_item: Query tensor shaped `[q_len, n_q_heads, head_dim]`.
      k_item: Key tensor shaped `[kv_len, n_kv_heads, head_dim]`.
      q_pos_item: Absolute query positions shaped `[q_len]`, used to derive the
        chunk index for each query. For example, during prefill after 128 tokens
        have been processed `q_pos_item` is `jnp.arange(128, 128 + q_len)`,
        while in autoregressive decode with a single query token it is
        `jnp.array([kv_len - 1])`.

    Returns:
      `need_attend`, a boolean mask of shape `[n_kv_heads, g, q_len, num_block]`
      indicating which key blocks each query should attend to. The additional
      values in the returned tuple are debug intermediates used for logging and
      diagnostics when inspecting the gating behaviour.
    """
    q_len, n_q_heads, head_dim = q_item.shape
    kv_len, n_kv_heads, _ = k_item.shape
    g = n_q_heads // n_kv_heads

    q_item_f32 = q_item.astype(jnp.float32).reshape(q_len, n_kv_heads, g, head_dim)  # grouped-query attention (GQA)

    moba_chunk_size = self.config.moba_chunk_size
    moba_topk = self.config.moba_topk

    num_block = math.ceil(kv_len / moba_chunk_size)

    block_ids = jnp.arange(kv_len, dtype=jnp.int32) // moba_chunk_size  # chunk index for each key position
    # Sum key vectors per chunk so we can later average within each block.
    key_gate_weight_sum = jax.ops.segment_sum(
        k_item.astype(jnp.float32), block_ids, num_segments=num_block
    )  # [num_block, n_kv_heads, head_dim]
    # Count how many tokens end up in each chunk so we can take the mean.
    block_counts = jax.ops.segment_sum(
        jnp.ones((kv_len,), dtype=jnp.float32),
        block_ids,
        num_segments=num_block,
    )  # [num_block]
    # Mean Pooling, Avoid division by zero for empty blocks.
    key_gate_weight = key_gate_weight_sum / jnp.maximum(
        block_counts[:, None, None], 1
    )  # [num_block, n_kv_heads, head_dim]

    # Take the dot product between each query and every key chunk to get a score.
    gate = jnp.einsum("skgd,Nkd->kgsN", q_item_f32, key_gate_weight)  # [n_kv_heads, g, q_len, num_block]
    gate_before_masking = gate

    q_block_idx = q_pos_item // moba_chunk_size  # chunk id for each query
    block_indices = jnp.arange(num_block)  # list every key chunk index

    q_block_idx_b = jnp.expand_dims(q_block_idx, axis=-1)  # [q_len, 1]
    block_indices_b = jnp.expand_dims(block_indices, axis=0)  # [1, num_block]

    # Block-causal masking: a query can't attend to future key blocks,
    # and must attend to its own key block.
    mask_future = q_block_idx_b > block_indices_b
    gate = jnp.where(mask_future, gate, -float("inf"))
    mask_diag = q_block_idx_b == block_indices_b
    gate = jnp.where(mask_diag, float("inf"), gate)
    gate_after_masking = gate

    k_for_topk = min(moba_topk, num_block)
    gate_top_k_val, gate_top_k_idx = jax.lax.top_k(gate, k=k_for_topk)  # [n_kv_heads, g, q_len, k_for_topk]
    gate_top_k_val_min = jnp.min(gate_top_k_val, axis=-1, keepdims=True)  # [n_kv_heads, g, q_len, 1]
    need_attend_threshold_mask = gate >= gate_top_k_val_min  # [n_kv_heads, g, q_len, num_block]

    # Tie-breaking: if multiple blocks have the same gate value as the k-th
    # block, we only select the ones that appear in the top-k indices.
    gate_idx_mask = jnp.sum(
        jax.nn.one_hot(gate_top_k_idx, num_block, dtype=jnp.bool_), axis=-2
    )  # [n_kv_heads, g, q_len, num_block]
    need_attend = jnp.logical_and(need_attend_threshold_mask, gate_idx_mask)  # [n_kv_heads, g, q_len, num_block]

    return (
        key_gate_weight,
        gate_before_masking,
        gate_after_masking,
        gate_top_k_val,
        gate_top_k_idx,
        gate_top_k_val_min,
        need_attend_threshold_mask,
        gate_idx_mask,
        need_attend,  # [n_kv_heads, g, q_len, num_block]
    )

  def generate_moba_mask_single_item(self, q_item, k_item, q_positions):
    """Generates the token-level MoBA additive mask for a single batch item."""
    q_len, _, _ = q_item.shape
    kv_len, _, _ = k_item.shape
    moba_chunk_size = self.config.moba_chunk_size

    # Run the gating logic to find which key blocks this query cares about.
    *_, need_attend = self.calculate_moba_gate_logic(q_item, k_item, q_positions)

    # Expand the block-level `need_attend` mask to a token-level mask.
    k_block_indices = jnp.arange(kv_len, dtype=jnp.int32) // moba_chunk_size
    token_level_need_attend = need_attend[..., k_block_indices]

    # Convert the boolean mask to float mask values.
    gate = jnp.where(token_level_need_attend, 0.0, -float("inf"))

    # Apply a final per-token causal mask to ensure causality within chunks.
    k_indices = jax.lax.broadcasted_iota(jnp.int32, (q_len, kv_len), 1)
    q_indices = q_positions[:, None]
    causal_mask = q_indices >= k_indices
    gate = jnp.where(causal_mask, gate, -float("inf"))

    # Return the additive mask for this batch item.
    return gate

  def _generate_moba_mask(self, query: Array, key: Array, q_positions: Array) -> Array:
    """Builds the token-level MoBA additive mask for the whole batch.

    Args:
      query: Query tensor shaped `[batch, q_len, n_q_heads, head_dim]`.
      key: Key tensor shaped `[batch, kv_len, n_kv_heads, head_dim]`.
      q_positions: Absolute query positions shaped `[q_len]`, shared across the
        batch, identifying the starting offset of each query token. For example,
        in prefill after 128 tokens we pass `jnp.arange(128, 128 + q_len)`,
        while in autoregressive decode with a single new token the vector is
        `[kv_len - 1]` for each batch element.

    Returns:
      Additive attention mask with shape
      `[batch, n_kv_heads, n_q_heads // n_kv_heads, q_len, kv_len]` containing
      `0.` for permitted positions and `-inf` for masked ones.
    """
    # vmap over the batch dimension of query and key. q_positions is constant across the batch.
    moba_mask = jax.vmap(self.generate_moba_mask_single_item, in_axes=(0, 0, None))(query, key, q_positions)
    return moba_mask

  def _validate_tpu_tokamax_ring_runtime(
      self,
      *,
      model_mode: str,
      previous_chunk: Any = None,
      bidirectional_mask: Any = None,
      sinks: Array | None = None,
      indexer_mask: Array | None = None,
      use_ragged_attention: bool = False,
      record_max_logits: bool = False,
  ) -> None:
    """Validates runtime constraints for the TPU Tokamax ring path."""
    if self.attention_type == AttentionType.COMPRESSED:
      raise ValueError("TPU Tokamax ring attention does not support AttentionType.COMPRESSED (DeepSeek-V4 HCA/CSA).")
    if getattr(self.config, "use_indexer", False) and indexer_mask is None:
      raise ValueError(
          "`indexer_mask` cannot be None when `use_indexer` is True. "
          "Ring Attention drops its static causal mask when use_indexer is True, "
          "so passing None would result in no causal masking."
      )
    tokamax_ring_attention.validate_tokamax_ring_runtime(
        model_mode=model_mode,
        previous_chunk=previous_chunk,
        sinks=sinks,
        indexer_mask=indexer_mask,
        use_ragged_attention=use_ragged_attention,
        bidirectional_mask=bidirectional_mask,
        record_max_logits=record_max_logits,
    )

  def _validate_tpu_ulysses_runtime(
      self,
      *,
      model_mode: str,
      previous_chunk: Any = None,
      bidirectional_mask: Any = None,
      sinks: Array | None = None,
      indexer_mask: Array | None = None,
      use_ragged_attention: bool = False,
      record_max_logits: bool = False,
  ) -> None:
    """Validates runtime constraints for the TPU Ulysses path."""
    if self.attention_type == AttentionType.COMPRESSED:
      raise ValueError(
          "TPU Ulysses attention does not support AttentionType.COMPRESSED (DeepSeek-V4 HCA/CSA) "
          "due to MQA (num_kv_heads=1), asymmetric Q/KV sequence lengths, and dynamic/ragged masking."
      )
    ulysses_attention.validate_ulysses_runtime(
        model_mode=model_mode,
        previous_chunk=previous_chunk,
        sinks=sinks,
        indexer_mask=indexer_mask,
        use_ragged_attention=use_ragged_attention,
        bidirectional_mask=bidirectional_mask,
        record_max_logits=record_max_logits,
    )

  def _validate_tpu_usp_runtime(
      self,
      *,
      model_mode: str,
      previous_chunk: Any = None,
      bidirectional_mask: Any = None,
      sinks: Array | None = None,
      indexer_mask: Array | None = None,
      use_ragged_attention: bool = False,
      record_max_logits: bool = False,
  ) -> None:
    """Validates runtime constraints for the TPU USP path."""
    if self.attention_type == AttentionType.COMPRESSED:
      raise ValueError("TPU USP attention does not support AttentionType.COMPRESSED (DeepSeek-V4 HCA/CSA).")
    usp_attention.validate_usp_runtime(
        model_mode=model_mode,
        previous_chunk=previous_chunk,
        sinks=sinks,
        indexer_mask=indexer_mask,
        use_ragged_attention=use_ragged_attention,
        bidirectional_mask=bidirectional_mask,
        record_max_logits=record_max_logits,
    )

  def _validate_tpu_halo_runtime(
      self,
      *,
      model_mode: str,
      previous_chunk: Any = None,
      bidirectional_mask: Any = None,
      indexer_mask: Array | None = None,
      use_ragged_attention: bool = False,
  ) -> None:
    """Validates runtime constraints for the halo sliding-window CP path."""
    if self.attention_type != AttentionType.LOCAL_SLIDING:
      raise ValueError("Halo context parallelism is only supported for AttentionType.LOCAL_SLIDING.")
    if not self.config.use_tokamax_splash:
      raise ValueError("Halo context parallelism requires use_tokamax_splash=True.")
    if self.sliding_window_size is None or self.sliding_window_size <= 0:
      raise ValueError("Halo context parallelism requires sliding_window_size > 0.")
    if model_mode != MODEL_MODE_TRAIN:
      raise ValueError("Halo context parallelism is supported only for train mode.")
    if use_ragged_attention:
      raise ValueError("Halo context parallelism does not support ragged attention.")
    if previous_chunk is not None:
      raise ValueError("Halo context parallelism does not support chunked prefill.")
    if indexer_mask is not None:
      raise ValueError("Halo context parallelism does not support indexer masks.")
    if bidirectional_mask is not None:
      raise ValueError("Halo context parallelism does not support bidirectional masks.")
    if _has_sa_quant_modes(self.config):
      raise ValueError("Halo context parallelism does not support Splash Attention sa_*_quant_mode quantization.")

  def _splash_blocks(self) -> _SplashBlocks:
    """Returns the forward and backward Splash block sizes and layouts."""
    if max_utils.is_eval(self.config):
      return _SplashBlocks(
          block_q=self.eval_block_q,
          block_kv=self.eval_block_kv,
          block_kv_compute=self.eval_block_kv_compute,
          block_q_dkv=self.eval_block_q,
          block_kv_dkv=self.eval_block_kv,
          block_kv_dkv_compute=self.eval_block_kv_compute,
          block_q_dq=self.eval_block_q,
          block_kv_dq=self.eval_block_kv,
          q_layout=self.eval_q_layout,
          k_layout=self.eval_k_layout,
          v_layout=self.eval_v_layout,
      )
    return _SplashBlocks(
        block_q=self.block_q,
        block_kv=self.block_kv,
        block_kv_compute=self.block_kv_compute,
        block_q_dkv=self.block_q_dkv,
        block_kv_dkv=self.block_kv_dkv,
        block_kv_dkv_compute=self.block_kv_dkv_compute,
        block_q_dq=self.block_q_dq,
        block_kv_dq=self.block_kv_dq,
        q_layout=self.q_layout,
        k_layout=self.k_layout,
        v_layout=self.v_layout,
    )

  def _create_sa_config(
      self,
      blocks: _SplashBlocks,
      q_len: int,
      kv_len: int,
      attn_logits_soft_cap: float | None,
      *,
      sequence_load_balanced: bool = False,
  ) -> tokamax_splash_kernel.SplashConfig | splash_attention_kernel.BlockSizes:
    """Builds the Splash kernel config, clamped to `q_len` and `kv_len`."""
    config = self.config
    if config.use_tokamax_splash:
      # Tokamax only allows diagonal sub-tile skipping with a pure `CausalMask`, which
      # GLOBAL/MLA get unless load-balanced context parallelism permutes the sequence.
      use_diag_skip = (
          self.attention_type in (AttentionType.GLOBAL, AttentionType.MLA)
          and q_len == kv_len
          and not (self._context_parallel_size() > 1 and self._load_balanced_context_parallel(sequence_load_balanced))
      )
      diag_skip_kwargs = {}
      if use_diag_skip and (self.qk_diag_skip or self.sv_diag_skip):
        # Only passed when enabled so older Tokamax releases (< 0.0.15) keep working by default.
        diag_skip_kwargs = {
            "qk_diag_skip": self.qk_diag_skip,
            "sv_diag_skip": self.sv_diag_skip,
            "qk_diag_grid": config.sa_qk_diag_grid,
        }
      quant_kwargs = {}
      prescale_log2e = self.use_base2_exp and bool(getattr(config, "sa_q_prescaled_log2e", False))
      if _has_sa_quant_modes(config):
        # Only passed when enabled so older Tokamax releases (<= 0.0.18) keep working by default.
        fwd_qk_mode, fwd_pv_mode, bwd_dp_mode, bwd_dv_mode, bwd_dq_mode, bwd_dk_mode = _resolve_sa_quant_modes(config)
        if self.use_base2_exp and fwd_qk_mode != tokamax_splash_kernel.QuantizationStrategy.UNQUANTIZED:
          prescale_log2e = True
        quant_kwargs["quant_config"] = tokamax_splash_kernel.SplashQuantConfig(
            p_fwd=fwd_pv_mode,
            p_bwd=bwd_dv_mode,
            do_dp=bwd_dp_mode,
            do_dv=bwd_dv_mode,
            ds_dq=bwd_dq_mode,
            ds_dk=bwd_dk_mode,
        )
      # `dq_reduction_steps` of 0 means "unset" (see configs/base.yml): COMPRESSED and MLA opt
      # into the default dQ ring buffer, positive values (e.g. `1` for `sa_diag_band_skip` or
      # `3`) pass through unchanged, and negative values force `None` (an opt-out for MLA;
      # COMPRESSED/ring/USP/Ulysses configs still restrict valid values in configs/types.py).
      if config.dq_reduction_steps > 0:
        dq_reduction_steps = config.dq_reduction_steps
      elif config.dq_reduction_steps == 0 and self.attention_type in (AttentionType.COMPRESSED, AttentionType.MLA):
        dq_reduction_steps = _DEFAULT_DQ_REDUCTION_STEPS
      else:
        dq_reduction_steps = None
      dq_accum_kwargs = {}
      if config.sa_dq_accum_float32:
        # Only passed when enabled so older Tokamax releases (<= 0.0.19) keep working by default.
        dq_accum_kwargs["dq_accum_float32"] = True
      return tokamax_splash_kernel.SplashConfig(
          block_q=min(blocks.block_q, q_len),
          block_kv=min(blocks.block_kv, kv_len),
          block_kv_compute=min(blocks.block_kv_compute, kv_len),
          block_q_dkv=min(blocks.block_q_dkv, q_len),
          block_kv_dkv=min(blocks.block_kv_dkv, kv_len),
          block_kv_dkv_compute=min(blocks.block_kv_dkv_compute, kv_len),
          use_fused_bwd_kernel=True,  # tokamax only supports fused bwd kernel
          q_layout=tokamax_splash_kernel.QKVLayout[blocks.q_layout],
          k_layout=tokamax_splash_kernel.QKVLayout[blocks.k_layout],
          v_layout=tokamax_splash_kernel.QKVLayout[blocks.v_layout],
          attn_logits_soft_cap=attn_logits_soft_cap,
          fuse_reciprocal=self.fuse_reciprocal,
          use_base2_exp=self.use_base2_exp,
          dkv_reuse_scaled_q=getattr(config, "sa_dkv_reuse_scaled_q", False),
          q_prescaled_log2e=prescale_log2e,
          residual_checkpoint_name="context",
          fwd_cost_estimate=pl.CostEstimate(
              flops=config.cost_estimate_flops_fwd,
              transcendentals=0,
              bytes_accessed=0,
          )
          if config.cost_estimate_flops_fwd >= 0
          else None,
          bwd_cost_estimate=pl.CostEstimate(
              flops=config.cost_estimate_flops_bwd,
              transcendentals=0,
              bytes_accessed=0,
          )
          if config.cost_estimate_flops_bwd >= 0
          else None,
          dq_reduction_steps=dq_reduction_steps,
          use_experimental_scheduler=self.use_splash_scheduler,
          **diag_skip_kwargs,
          **quant_kwargs,
          **dq_accum_kwargs,
      )
    return splash_attention_kernel.BlockSizes(
        block_q=min(blocks.block_q, q_len),
        block_kv=min(blocks.block_kv, kv_len),
        block_kv_compute=min(blocks.block_kv_compute, kv_len),
        block_q_dkv=min(blocks.block_q_dkv, q_len),
        block_kv_dkv=min(blocks.block_kv_dkv, kv_len),
        block_kv_dkv_compute=min(blocks.block_kv_dkv_compute, kv_len),
        block_q_dq=None if self.use_fused_bwd_kernel else min(blocks.block_q_dq, q_len),
        block_kv_dq=None if self.use_fused_bwd_kernel else min(blocks.block_kv_dq, kv_len),
        use_fused_bwd_kernel=self.use_fused_bwd_kernel,
        q_layout=splash_attention_kernel.QKVLayout[blocks.q_layout],
        k_layout=splash_attention_kernel.QKVLayout[blocks.k_layout],
        v_layout=splash_attention_kernel.QKVLayout[blocks.v_layout],
    )

  def apply_attention(
      self,
      query: Array,
      key: Array | qwix.QArray,
      value: Array | qwix.QArray,
      decoder_segment_ids: Array | None,
      segment_positions: Array | None,
      lengths: Array | None,
      model_mode: str,
      use_ragged_attention: bool = False,
      previous_chunk: Any = None,
      bidirectional_mask: Any = None,
      sinks: Array | None = None,
      indexer_mask: Array | None = None,
      compressed_mask: Optional[Array] = None,
      record_max_logits: bool = False,
      decoder_segment_ids_kv: Optional[Array] = None,
      pad_kv_total: int = 0,
      compress_ratio: int = 0,
      kv_cache_part: str | None = None,
      sequence_load_balanced: bool = False,
  ):
    """Apply attention"""
    if self.attention_kernel == "cudnn_flash_jax":
      validate_gpu_flash_attention(sinks, record_max_logits)
      key = _dequantize_if_quantized(key)
      value = _dequantize_if_quantized(value)
      query, key, value = self._align_qkv_for_cudnn_flash(query, key, value)

    self.check_attention_inputs(query, key, value)
    length = query.shape[-3]
    target_hardware = self.mesh.devices[(0,) * self.mesh.devices.ndim].platform
    cp_size = self._context_parallel_size()
    if sequence_load_balanced and not (
        self.attention_kernel == "dot_product" or (self.attention_kernel == "flash" and target_hardware == "tpu")
    ):
      # Only these kernels take causality from the DUAL_CHUNK_SWAP permutation (TPU Splash / ring masks)
      # or from positions (dot product); the others would apply a plain causal mask to permuted tokens.
      raise ValueError(
          "A load-balanced (DUAL_CHUNK_SWAP) token order is supported only by attention='dot_product' and by "
          f"attention='flash' on TPU, got attention={self.attention_kernel!r} on {target_hardware!r}."
      )
    if self.attention_type == AttentionType.COMPRESSED and cp_size > 1:
      raise ValueError(f"Context parallelism (cp_size={cp_size}) is not supported with AttentionType.COMPRESSED.")
    if target_hardware == "tpu" and self.context_parallel_strategy == "ring" and self.attention_kernel != "flash":
      raise ValueError("TPU Tokamax ring attention requires attention_kernel='flash'.")
    if self.context_parallel_strategy == "ulysses":
      if target_hardware != "tpu":
        raise ValueError("Ulysses context parallelism (context_parallel_strategy='ulysses') is only supported on TPU.")
      if self.attention_kernel != "flash":
        raise ValueError("TPU Ulysses attention requires attention_kernel='flash'.")
    if self.context_parallel_strategy == "usp":
      if target_hardware != "tpu":
        raise ValueError("USP context parallelism (context_parallel_strategy='usp') is only supported on TPU.")
      if self.attention_kernel != "flash":
        raise ValueError("TPU USP attention requires attention_kernel='flash'.")
    if self.context_parallel_strategy == "halo" and cp_size > 1:
      if self.attention_kernel not in ("flash", "autoselected"):
        raise ValueError("Halo context parallelism (local_context_parallel_strategy='halo') requires flash attention.")

    tpu_bidirectional_fallback = (
        self.attention_kernel == "autoselected"
        and target_hardware == "tpu"
        and bidirectional_mask is not None
        and self.attention_type != AttentionType.FULL
        and model_mode != MODEL_MODE_AUTOREGRESSIVE
        and length >= 128
        and not (self.context_parallel_strategy == "halo" and cp_size > 1)
    )
    if use_ragged_attention and model_mode == MODEL_MODE_AUTOREGRESSIVE:
      if lengths is None:
        lengths = jnp.sum(decoder_segment_ids, axis=-1)

      if target_hardware == "tpu":
        impl = self.tpu_ragged_attention
      elif target_hardware == "gpu":
        impl = self.gpu_ragged_attention
      else:
        raise NotImplementedError(target_hardware)

      local_out, local_max, local_sum = impl(query, key, value, lengths, self.ragged_block_size)
      if record_max_logits:
        self.max_logits = nnx.Intermediate(local_max)
      return local_out, local_max, local_sum

    # 'vllm_rpa' uses the same dot-attention wrapper but routes to the vLLM
    # ragged paged attention kernel in `Attention.__call__`.
    elif (
        self.attention_kernel == "dot_product"
        or (self.attention_kernel == "autoselected" and model_mode == MODEL_MODE_AUTOREGRESSIVE)
        or (self.attention_kernel == "autoselected" and length < 128)
        or (self.attention_kernel == "autoselected" and target_hardware == "cpu")
        or tpu_bidirectional_fallback
        or (self.attention_kernel == "paged")
        or (self.attention_kernel in ("vllm_rpa", "vllm_batched_rpa"))
    ):
      if tpu_bidirectional_fallback:
        warnings.warn(
            "TPU autoselected attention does not support bidirectional_mask in splash/flash attention; "
            "falling back to dense dot_product attention.",
            RuntimeWarning,
            stacklevel=2,
        )
      return self.apply_attention_dot(
          query,
          key,
          value,
          decoder_segment_ids,
          model_mode,
          previous_chunk,
          segment_positions=segment_positions,
          bidirectional_mask=bidirectional_mask,
          sinks=sinks,
          indexer_mask=indexer_mask,
          compressed_mask=compressed_mask,
          record_max_logits=record_max_logits,
          decoder_segment_ids_kv=decoder_segment_ids_kv,
          kv_cache_part=kv_cache_part,
          sequence_load_balanced=sequence_load_balanced,
      )
    elif self.attention_kernel in ("flash", "autoselected"):
      if target_hardware == "tpu":
        key = _dequantize_if_quantized(key)
        value = _dequantize_if_quantized(value)

        if model_mode == MODEL_MODE_AUTOREGRESSIVE:
          raise ValueError(
              """Decode not supported with flash attention.
                              Use `dot_product` instead."""
          )

        out, max_logits = self.tpu_flash_attention(
            query,
            key,
            value,
            decoder_segment_ids,
            self.attn_logits_soft_cap,
            sinks,
            indexer_mask=indexer_mask,
            model_mode=model_mode,
            previous_chunk=previous_chunk,
            bidirectional_mask=bidirectional_mask,
            use_ragged_attention=use_ragged_attention,
            record_max_logits=record_max_logits,
            decoder_segment_ids_kv=decoder_segment_ids_kv,
            pad_kv_total=pad_kv_total,
            compress_ratio=compress_ratio,
            sequence_load_balanced=sequence_load_balanced,
        )
        if max_logits is not None:
          self.max_logits = nnx.Intermediate(max_logits)
        return out, None, None

      else:
        if self.attention_type == AttentionType.BLOCK_DIFFUSION:
          raise ValueError(
              "Block-diffusion flash attention is supported only by TPU Splash; "
              "use attention='dot_product' on other hardware."
          )
        if model_mode == MODEL_MODE_AUTOREGRESSIVE:
          # fallback to dot_product as pallas gpu flash attention doesn't support decode stage
          return self.apply_attention_dot(
              query,
              key,
              value,
              decoder_segment_ids,
              model_mode,
              bidirectional_mask=bidirectional_mask,
              record_max_logits=record_max_logits,
          )
        else:
          validate_gpu_flash_attention(sinks, record_max_logits, attention_kernel=self.attention_kernel)
          is_causal = self.attention_type != AttentionType.FULL
          k_start = None
          if self.attention_type == AttentionType.LOCAL_SLIDING:
            if self.sliding_window_size is None or self.sliding_window_size <= 0:
              raise ValueError(f"LOCAL_SLIDING requires sliding_window_size > 0, got {self.sliding_window_size}.")
            k_start = jnp.maximum(
                0,
                jnp.arange(query.shape[1], dtype=jnp.int32) - (self.sliding_window_size - 1),
            )
          mask = tokamax_attention_base.Mask(is_causal=is_causal, k_start=k_start)
          if decoder_segment_ids is not None:
            decoder_segment_ids_kv_in = (
                decoder_segment_ids_kv if decoder_segment_ids_kv is not None else decoder_segment_ids
            )
            seg_mask = decoder_segment_ids[:, :, None] == decoder_segment_ids_kv_in[:, None, :]
            mask = mask & tokamax_attention_base.Mask(seg_mask[:, None, :, :])
          gpu_flash_attn = _tokamax_gpu_flash_attention()
          out = gpu_flash_attn(
              query,
              key,
              value,
              logits_scale=1.0,
              # NOTE: Tokamax's Triton VJP does not support logits_soft_cap yet, so
              # gradients raise NotImplementedError when soft-cap is set. Use
              # attention='dot_product' to train with soft-capping.
              logits_soft_cap=self.attn_logits_soft_cap,
              mask=mask,
          )
          return out, None, None
    elif self.attention_kernel == "cudnn_flash_te":
      if self.attention_type == AttentionType.FULL:
        raise ValueError(
            "AttentionType.FULL (bidirectional non-causal attention) is not supported with "
            "attention_kernel='cudnn_flash_te', which applies a causal mask. "
            "Use attention='dot_product' or attention='flash' (or attention_type='global' for causal attention)."
        )
      validate_gpu_flash_attention(sinks, record_max_logits, attention_kernel=self.attention_kernel)
      key = _dequantize_if_quantized(key)
      value = _dequantize_if_quantized(value)
      if model_mode == MODEL_MODE_AUTOREGRESSIVE:
        raise ValueError(
            """Decode not supported with flash attention.
                           Use `dot_product` instead."""
        )
      return (
          self.cudnn_flash_attention(
              query,
              key,
              value,
              decoder_segment_ids,
              segment_positions,
              model_mode,
              sinks=sinks,
          ),
          None,
          None,
      )
    elif self.attention_kernel == "cudnn_flash_jax":
      if self.attention_type == AttentionType.BLOCK_DIFFUSION:
        raise ValueError(
            "Block-diffusion flash attention is supported only by TPU Splash; "
            "use attention='dot_product' on other hardware."
        )
      fallback_reason = None
      if self.attention_type not in (AttentionType.GLOBAL, AttentionType.FULL, AttentionType.MLA):
        fallback_reason = f"attention_type={self.attention_type.value} is not supported"
      elif cp_size > 1:
        fallback_reason = f"context parallelism (cp_size={cp_size}) is not supported"
      elif previous_chunk is not None:
        fallback_reason = "chunked KV cache (previous_chunk) is not supported"
      elif bidirectional_mask is not None:
        fallback_reason = "bidirectional_mask is not supported"
      elif decoder_segment_ids_kv is not None:
        fallback_reason = "decoder_segment_ids_kv is not supported"
      elif indexer_mask is not None or compressed_mask is not None:
        fallback_reason = "indexer_mask/compressed_mask is not supported"
      elif model_mode != MODEL_MODE_AUTOREGRESSIVE and query.shape[1] != key.shape[1]:
        fallback_reason = f"mismatched query/key sequence lengths ({query.shape[1]} != {key.shape[1]}) are not supported"
      if fallback_reason is None:
        uses_packed_offsets = (
            model_mode != MODEL_MODE_AUTOREGRESSIVE
            and decoder_segment_ids is not None
            and self._resolve_cudnn_jax_max_segments(decoder_segment_ids.shape[1], strict=False) is not None
        )
        if uses_packed_offsets and not _cudnn_supports_packed_layout():
          fallback_reason = "packed sequence attention requires Hopper+ (sm90+) GPU architecture"
        elif uses_packed_offsets and query.shape[-1] != value.shape[-1]:
          fallback_reason = (
              f"packed sequence attention with mismatched Q/K and V head dims "
              f"({query.shape[-1]} != {value.shape[-1]}) is not supported"
          )
        elif not _cudnn_supports_mla_head_dims(query.shape[-1], value.shape[-1]):
          fallback_reason = (
              f"head dims (qk={query.shape[-1]}, v={value.shape[-1]}) require Hopper+ (sm90+) and cuDNN >= 9.10"
          )

      if fallback_reason is not None:
        warnings.warn(
            f"cudnn_flash_jax {fallback_reason}; falling back to dot_product attention.",
            RuntimeWarning,
            stacklevel=2,
        )
        return self.apply_attention_dot(
            query,
            key,
            value,
            decoder_segment_ids,
            model_mode,
            previous_chunk,
            segment_positions=segment_positions,
            bidirectional_mask=bidirectional_mask,
            sinks=sinks,
            indexer_mask=indexer_mask,
            compressed_mask=compressed_mask,
            record_max_logits=record_max_logits,
            decoder_segment_ids_kv=decoder_segment_ids_kv,
            kv_cache_part=kv_cache_part,
            sequence_load_balanced=sequence_load_balanced,
        )
      return (
          *self.cudnn_jax_flash_attention(query, key, value, decoder_segment_ids, model_mode),
          None,
      )
    else:
      raise ValueError(f"Unexpected attention kernel {self.attention_kernel=}.")

  def gpu_ragged_attention(
      self,
      q: Array,
      k: Array | qwix.QArray,
      v: Array | qwix.QArray,
      lengths: Array,
      block_size: int,
  ):
    """gpu ragged attention"""
    _raise_if_quantized_kv_for_ragged(k, v)
    batch_size, q_length, q_heads, head_dim = q.shape

    # Define logical axis names - clearer and avoids repeated calls.
    b = self._logical_to_mesh_axes(self.ragged_lengths_names)
    bsnd = self._logical_to_mesh_axes(self.cache_logical_axis_names)
    bht = self._logical_to_mesh_axes((CACHE_BATCH, CACHE_HEADS, CACHE_SEQUENCE))

    @functools.partial(
        jax.shard_map,
        mesh=self.mesh,
        in_specs=(bsnd, bsnd, bsnd, b, None),
        out_specs=(bsnd, bht, bht),
        check_vma=False,
    )
    def wrap_ragged_attention(
        q: Array, k: Array, v: Array, lengths: Array, block_size: int
    ) -> Tuple[Array, Array, Array]:
      """Wraps the tokamax attention with appropriate sharding.

      Args:
          q: Query tensor [batch, 1, num_heads, head_dim].
          k: Key tensor [batch, kv_seq_len, num_kv_heads, head_dim].
          v: Value tensor [batch, kv_seq_len, num_kv_heads, head_dim].
          lengths: Sequence lengths.
          block_size: Block size for attention.

      Returns:
          A tuple containing the output, max, and sum tensors.
      """
      mask = tokamax_attention_base.Mask(
          k_end=lengths[..., None],
      )
      gpu_flash_attn = _tokamax_gpu_flash_attention()
      local_out, (local_max, local_sum) = gpu_flash_attn(
          q,
          k,
          v,
          logits_scale=1.0,
          logits_soft_cap=self.attn_logits_soft_cap,
          mask=mask,
          return_residuals=True,
          normalize_output=False,
      )
      return local_out, local_max, local_sum

    local_out, local_max, local_sum = wrap_ragged_attention(q, k, v, lengths, block_size)

    # Reshape local_out, local_max and local_sum to match Maxtext requirements
    local_out = local_out.reshape(batch_size, q_length, q_heads, head_dim)
    local_max = local_max.reshape(batch_size, q_length, q_heads, 1)
    local_sum = local_sum.reshape(batch_size, q_length, q_heads, 1)
    return local_out, local_max, local_sum

  def tpu_ragged_attention(
      self,
      query: Array,
      key: Array | qwix.QArray,
      value: Array | qwix.QArray,
      lengths: Array,
      block_size: int,
  ) -> tuple[Array, Array, Array]:
    """Ragged Attention."""
    _raise_if_quantized_kv_for_ragged(key, value)
    b = self._logical_to_mesh_axes(self.ragged_lengths_names)
    bsnd = self._logical_to_mesh_axes(self.cache_logical_axis_names)

    @functools.partial(
        jax.shard_map,
        mesh=self.mesh,
        in_specs=(
            bsnd,
            bsnd,
            bsnd,
            b,
            None,
        ),
        out_specs=bsnd,
        check_vma=False,
    )
    def wrap_ragged_attention(query, key, value, lengths, block_size):
      if query.shape[-2] == key.shape[-2]:
        return ragged_mha(query, key, value, lengths, block_size=block_size)
      else:
        return ragged_gqa(query, key, value, lengths, block_size=block_size)

    return wrap_ragged_attention(query, key, value, lengths, block_size)

  def tpu_flash_attention(
      self,
      query: Array,
      key: Array,
      value: Array,
      decoder_segment_ids: Array | None,
      attn_logits_soft_cap: float | None = None,
      sinks: Array | None = None,
      indexer_mask: Array | None = None,
      model_mode: str = MODEL_MODE_TRAIN,
      previous_chunk: Any = None,
      bidirectional_mask: Any = None,
      use_ragged_attention: bool = False,
      record_max_logits: bool = False,
      decoder_segment_ids_kv: Array | None = None,
      pad_kv_total: int = 0,
      compress_ratio: int = 0,
      sequence_load_balanced: bool = False,
  ) -> tuple[Array, Array | None]:
    """TPU Flash Attention."""

    use_tokamax_ring = self.context_parallel_strategy == "ring"
    use_ulysses = self.context_parallel_strategy == "ulysses"
    use_usp = self.context_parallel_strategy == "usp"
    cp_size = self._context_parallel_size()
    use_mla_hybrid_ulysses = (
        bool(getattr(self.config, "mla_hybrid_ulysses", False)) and cp_size > 1 and model_mode == MODEL_MODE_TRAIN
    )
    if self.context_parallel_strategy == "halo" and cp_size > 1:
      return self.tpu_halo_flash_attention(
          query,
          key,
          value,
          decoder_segment_ids,
          attn_logits_soft_cap=attn_logits_soft_cap,
          sinks=sinks,
          indexer_mask=indexer_mask,
          model_mode=model_mode,
          previous_chunk=previous_chunk,
          bidirectional_mask=bidirectional_mask,
          use_ragged_attention=use_ragged_attention,
          record_max_logits=record_max_logits,
          decoder_segment_ids_kv=decoder_segment_ids_kv,
      )
    load_balanced_context_parallel = self._load_balanced_context_parallel(sequence_load_balanced)
    if use_mla_hybrid_ulysses and load_balanced_context_parallel:
      raise ValueError(
          "`mla_hybrid_ulysses=True` is incompatible with load-balanced context parallelism "
          "(`context_parallel_load_balance=True`): each device attends over the full sequence for its local "
          "heads in natural order, so token reordering would corrupt sequence ordering."
      )
    if use_tokamax_ring:
      self._validate_tpu_tokamax_ring_runtime(
          model_mode=model_mode,
          previous_chunk=previous_chunk,
          bidirectional_mask=bidirectional_mask,
          sinks=sinks,
          indexer_mask=indexer_mask,
          use_ragged_attention=use_ragged_attention,
          record_max_logits=record_max_logits,
      )
    elif use_ulysses:
      self._validate_tpu_ulysses_runtime(
          model_mode=model_mode,
          previous_chunk=previous_chunk,
          bidirectional_mask=bidirectional_mask,
          sinks=sinks,
          indexer_mask=indexer_mask,
          use_ragged_attention=use_ragged_attention,
          record_max_logits=record_max_logits,
      )
    elif use_usp:
      self._validate_tpu_usp_runtime(
          model_mode=model_mode,
          previous_chunk=previous_chunk,
          bidirectional_mask=bidirectional_mask,
          sinks=sinks,
          indexer_mask=indexer_mask,
          use_ragged_attention=use_ragged_attention,
          record_max_logits=record_max_logits,
      )

    if bidirectional_mask is not None and self.attention_type != AttentionType.FULL:
      raise ValueError(
          "TPU splash/flash attention does not support `bidirectional_mask` (bidirectional image-token blocks) and "
          "would silently ignore it. Use attention=dot_product or attention=autoselected."
      )

    # Transpose to ('batch', 'heads', 'length', 'kv')
    query = jnp.transpose(query, axes=(0, 2, 1, 3))
    key = jnp.transpose(key, axes=(0, 2, 1, 3))
    value = jnp.transpose(value, axes=(0, 2, 1, 3))

    orig_q_len = query.shape[2]
    orig_kv_len = key.shape[2]
    pad_q = 0
    pad_kv = 0
    decoder_segment_ids_kv_in = decoder_segment_ids_kv if decoder_segment_ids_kv is not None else decoder_segment_ids
    if getattr(self.config, "sa_ignore_segment_ids", False):
      # Every row is one segment (stream chunking), so the segment mask is a no-op; causal masking still applies.
      decoder_segment_ids = None
      decoder_segment_ids_kv_in = None

    blocks = self._splash_blocks()
    block_q, block_kv = blocks.block_q, blocks.block_kv

    # Pad sequences to block-sized boundaries upfront for AttentionType.COMPRESSED
    if self.attention_type == AttentionType.COMPRESSED:
      if query.shape[2] % block_q != 0:
        pad_q = (block_q - (query.shape[2] % block_q)) % block_q
        query = jnp.pad(query, ((0, 0), (0, 0), (0, pad_q), (0, 0)))
        if decoder_segment_ids is not None:
          decoder_segment_ids = jnp.pad(decoder_segment_ids, ((0, 0), (0, pad_q)), constant_values=-1)

      if key.shape[2] % block_kv != 0:
        pad_kv = (block_kv - (key.shape[2] % block_kv)) % block_kv
        key = jnp.pad(key, ((0, 0), (0, 0), (0, pad_kv), (0, 0)))
        value = jnp.pad(value, ((0, 0), (0, 0), (0, pad_kv), (0, 0)))
        if decoder_segment_ids_kv_in is not None:
          decoder_segment_ids_kv_in = jnp.pad(decoder_segment_ids_kv_in, ((0, 0), (0, pad_kv)), constant_values=-1)

    segment_axis_names_q = None
    segment_axis_names_kv = None
    sink_axis_names = self._logical_to_mesh_axes((HEAD,))
    if decoder_segment_ids is not None:
      segment_axis_names_q = self._logical_to_mesh_axes((BATCH_ATTN, Q_LENGTH))
      segment_axis_names_kv = self._logical_to_mesh_axes((BATCH_ATTN, KV_LENGTH))

    axis_names_splash_kernel = self._logical_to_mesh_axes(self.flash_axis_names_splash_kernel)
    axis_names_q = self._logical_to_mesh_axes(self.flash_axis_names_q)
    axis_names_kv = self._logical_to_mesh_axes(self.flash_axis_names_kv)
    axis_names_kv = _replicate_indivisible_mqa_kv_head_axis(axis_names_kv, key.shape[1], self.mesh)
    indexer_mask_axis_names = self._logical_to_mesh_axes((BATCH_ATTN, Q_LENGTH, KV_LENGTH))
    if use_tokamax_ring:
      context_axis = self.config.context_sharding
      segment_axis_names_q = tokamax_ring_attention.with_sequence_axis(
          segment_axis_names_q,
          context_axis,
          sequence_dim=1,
      )
      axis_names_kv = tokamax_ring_attention.with_sequence_axis(
          axis_names_kv,
          context_axis,
          sequence_dim=2,
      )
      segment_axis_names_kv = tokamax_ring_attention.with_sequence_axis(
          segment_axis_names_kv,
          context_axis,
          sequence_dim=1,
      )
    elif use_ulysses:
      context_axis = self.config.context_sharding
      segment_axis_names_q = ulysses_attention.with_sequence_axis(
          segment_axis_names_q,
          context_axis,
          sequence_dim=1,
      )
      axis_names_kv = ulysses_attention.with_sequence_axis(
          axis_names_kv,
          context_axis,
          sequence_dim=2,
      )
      segment_axis_names_kv = ulysses_attention.with_sequence_axis(
          segment_axis_names_kv,
          context_axis,
          sequence_dim=1,
      )
    elif use_usp:
      ring_axis = self.config.context_sharding
      ulysses_axis = self.config.ulysses_context_sharding
      axis_names_kv = usp_attention.with_usp_sequence_axes(
          axis_names_kv,
          ring_axis,
          ulysses_axis,
          sequence_dim=2,
      )
    elif use_mla_hybrid_ulysses:
      if not self.config.use_tokamax_splash or self.config.use_jax_splash:
        raise ValueError(
            "`mla_hybrid_ulysses=True` with TPU flash attention requires `use_tokamax_splash=True` and "
            "`use_jax_splash=False`."
        )
      context_axis = self.config.context_sharding
      batch_axes = axis_names_q[0]
      head_axes = axis_names_q[1]
      if head_axes is None:
        combined_head_axes = context_axis
      elif isinstance(head_axes, tuple):
        combined_head_axes = head_axes if context_axis in head_axes else (*head_axes, context_axis)
      else:
        combined_head_axes = head_axes if head_axes == context_axis else (head_axes, context_axis)
      axis_names_q = jax.sharding.PartitionSpec(batch_axes, combined_head_axes, None, None)
      axis_names_kv = jax.sharding.PartitionSpec(batch_axes, combined_head_axes, None, None)
      sink_axis_names = jax.sharding.PartitionSpec(combined_head_axes) if sinks is not None else None
      if decoder_segment_ids is not None:
        segment_axis_names_q = jax.sharding.PartitionSpec(batch_axes, None)
        segment_axis_names_kv = jax.sharding.PartitionSpec(batch_axes, None)
        decoder_segment_ids = self._maybe_shard_with_pspec(decoder_segment_ids, segment_axis_names_q)
        decoder_segment_ids_kv_in = self._maybe_shard_with_pspec(decoder_segment_ids_kv_in, segment_axis_names_kv)

    devices_in_data_fsdp = self.mesh.shape.get("data", 1) * self.mesh.shape.get("fsdp", 1)
    assert (query.shape[0] / devices_in_data_fsdp).is_integer(), (
        "Batch dimension should be shardable among the devices in data and fsdp"
        " axis"
        f" got {query.shape[0]=}/{devices_in_data_fsdp=}"
    )

    if use_tokamax_ring or use_usp:
      (
          sa_config,
          splash_kernel,
          segment_axis_names_splash_kernel,
      ) = tokamax_ring_attention.make_sharded_ring_attention_kernel(
          self.config,
          query=query,
          key=key,
          context_parallel_size=cp_size,
          ring_axis=self.config.context_sharding,
          attn_logits_soft_cap=attn_logits_soft_cap,
          maybe_shard_with_pspec=self._maybe_shard_with_pspec,
          load_balanced=load_balanced_context_parallel,
          mask=None,
      )
    elif use_ulysses or use_mla_hybrid_ulysses:
      sa_config = self._create_sa_config(blocks, query.shape[2], key.shape[2], attn_logits_soft_cap)
      if self.config.use_max_logit_estimate > 0:
        sa_config = dataclasses.replace(sa_config, max_logit_const=self.config.use_max_logit_estimate)
      mask_shape = (query.shape[2], key.shape[2])  # (q_seq_len, kv_seq_len)
      if self.attention_type == AttentionType.FULL:
        mask = tokamax_splash_mask.FullMask(mask_shape)
      else:
        mask = tokamax_splash_mask.CausalMask(shape=mask_shape)

      @partial(
          jax.jit,
          static_argnames=[
              "single_head_mask",
          ],
      )
      def wrap_ulysses_splash_kernel(single_head_mask):
        splash_kernel = tokamax_splash_kernel.make_splash_mha(
            mask=single_head_mask,
            config=sa_config,
            q_seq_shards=1,
        )
        return splash_kernel

      splash_kernel = wrap_ulysses_splash_kernel(mask)
      # After the all-to-all every device runs the kernel over the full
      # sequence, so its mask metadata is replicated (q_seq_shards=1) instead
      # of sequence-sharded as in the all-gather path.
      segment_axis_names_splash_kernel = jax.sharding.PartitionSpec(None)
      splash_kernel = self._maybe_shard_with_pspec(splash_kernel, segment_axis_names_splash_kernel)
    else:
      sa_config = self._create_sa_config(
          blocks,
          query.shape[2],
          key.shape[2],
          attn_logits_soft_cap,
          sequence_load_balanced=sequence_load_balanced,
      )
      mask_shape = (query.shape[2], key.shape[2])  # (q_seq_len, kv_seq_len)

      splash_q_seq_shards = cp_size

      mask_module = tokamax_splash_mask if self.config.use_tokamax_splash else splash_attention_mask
      use_load_balanced_cp = cp_size > 1 and load_balanced_context_parallel
      if self.attention_type == AttentionType.FULL:
        mask = mask_module.FullMask(mask_shape)
      elif self.attention_type == AttentionType.COMPRESSED:
        if not self.config.use_tokamax_splash:
          raise ValueError("AttentionType.COMPRESSED flash attention requires use_tokamax_splash=True.")
        if compress_ratio is None or compress_ratio <= 0:
          raise ValueError("compress_ratio must be provided for AttentionType.COMPRESSED flash attention.")
        if compress_ratio > 4:
          local_kv_len = orig_q_len
          compressed_kv_len = max(0, orig_kv_len - orig_q_len - pad_kv_total)
          mask = HCAStaticMask(
              shape=mask_shape,
              local_kv_len=local_kv_len,
              compressed_kv_len=compressed_kv_len,
              pad_kv_total=pad_kv_total,
              compress_ratio=compress_ratio,
              local_window=self.sliding_window_size,
              shard_count=splash_q_seq_shards,
          )
        elif compress_ratio == 4:
          if indexer_mask is None:
            raise ValueError("indexer_mask must be provided for CSA (compress_ratio == 4) dynamic splash attention.")
          mask = None
        else:
          raise ValueError(
              f"Unsupported compress_ratio={compress_ratio} for AttentionType.COMPRESSED. "
              "Expected 4 for CSA (requires indexer_mask) or >4 for HCA (requires HCAStaticMask)."
          )
      elif self.attention_type == AttentionType.BLOCK_DIFFUSION:
        mask_type = LoadBalancedBlockCausalMask if use_load_balanced_cp else BlockCausalMask
        mask_kwargs = {"cp_size": cp_size} if use_load_balanced_cp else {}
        mask = mask_type(
            shape=mask_shape,
            causal_block_size=self.causal_block_size,
            **mask_kwargs,
        )
      else:
        mask = mask_module.CausalMask(shape=mask_shape)

      if use_load_balanced_cp and self.attention_type not in (
          AttentionType.FULL,
          AttentionType.BLOCK_DIFFUSION,
          AttentionType.COMPRESSED,
      ):
        if self.config.use_tokamax_splash and self.attention_type not in (
            AttentionType.LOCAL_SLIDING,
            AttentionType.CHUNK,
        ):
          # Use Tokamax's CausalMask with load-balanced q_sequence so process_mask
          # takes the O(blocks) vectorized classifier instead of evaluating every
          # block pair in Python (critical at 256K+ sequence lengths).
          mask = tokamax_splash_mask.CausalMask(shape=mask_shape)
          mask.q_sequence = _load_balanced_q_sequence(mask_shape, cp_size)
        else:
          mask = LoadBalancedCausalMask(shape=mask_shape, cp_size=cp_size)

      # Apply local masking if local sliding attention is enabled.
      if self.attention_type == AttentionType.LOCAL_SLIDING:
        if self.sliding_window_size is None:
          raise ValueError("Sliding_window_size must be set if Local Sliding attention type")
        local_window_size = (self.sliding_window_size - 1, self.sliding_window_size)
        if use_load_balanced_cp:
          mask &= LoadBalancedLocalMask(
              shape=mask_shape,
              window_size=local_window_size,
              offset=0,
              cp_size=cp_size,
          )
        else:
          mask &= mask_module.LocalMask(
              shape=mask_shape,
              window_size=local_window_size,
              offset=0,
          )
      elif self.attention_type == AttentionType.CHUNK:
        if self.chunk_attn_window_size is None:
          raise ValueError("chunk_attn_window_size must be set for chunk attention type")

        if use_load_balanced_cp:
          mask &= LoadBalancedChunkedCausalMask(
              shape=mask_shape,
              chunk_size=self.chunk_attn_window_size,
              cp_size=cp_size,
          )
        else:
          mask &= ChunkedCausalMask(
              shape=mask_shape,
              chunk_size=self.chunk_attn_window_size,
          )
    max_logit_value = None
    if (
        not use_tokamax_ring
        and not use_ulysses
        and not use_mla_hybrid_ulysses
        and not use_usp
        and self.config.use_tokamax_splash
    ):
      # Create mask
      single_head_mask = mask  # tokamax now just uses a single mask and assumes broadcast to all heads
      if self.config.use_max_logit_estimate > 0:
        sa_config = dataclasses.replace(sa_config, max_logit_const=self.config.use_max_logit_estimate)

      # Create the splash attention kernel object separately, jit it for performance
      @partial(
          jax.jit,
          static_argnames=[
              "single_head_mask",
          ],
      )
      def wrap_tokamax_splash_kernel(single_head_mask):
        if self.attention_type == AttentionType.COMPRESSED and self.num_kv_heads == 1:
          splash_kernel = tokamax_splash_kernel.make_splash_mqa(
              mask=single_head_mask,
              config=sa_config,
              q_seq_shards=splash_q_seq_shards,
          )
        else:
          splash_kernel = tokamax_splash_kernel.make_splash_mha(
              mask=single_head_mask,
              config=sa_config,
              q_seq_shards=splash_q_seq_shards,
          )
        return splash_kernel

      segment_axis_names_splash_kernel = self._logical_to_mesh_axes((Q_LENGTH,))
      if indexer_mask is None and mask is not None:
        splash_kernel = wrap_tokamax_splash_kernel(single_head_mask)
        # `manual_sharding_spec` splits the mask metadata over the query sequence shards but keeps
        # `partial_mask_blocks` replicated: masks without a `mask_function` (e.g. `CausalMask & LocalMask`)
        # deduplicate the partial blocks of the whole mask into that one array, and `mask_next` indexes it globally.
        segment_axis_names_splash_kernel = splash_kernel.manual_sharding_spec(
            jax.sharding.NamedSharding(self.mesh, segment_axis_names_splash_kernel)
        )
        splash_kernel = jax.tree.map(
            lambda arr, spec: None if arr is None else self._maybe_shard_with_pspec(arr, spec),
            splash_kernel,
            segment_axis_names_splash_kernel,
            is_leaf=lambda x: x is None,
        )
      else:
        splash_kernel = None
    elif (
        not use_tokamax_ring
        and not use_ulysses
        and not use_mla_hybrid_ulysses
        and not use_usp
        and self.config.use_jax_splash
    ):
      if self.config.use_max_logit_estimate > 0:
        sa_config = dataclasses.replace(sa_config, max_logit_const=self.config.use_max_logit_estimate)
      segment_axis_names_splash_kernel = logical_to_spec((Q_LENGTH,))
    elif not use_tokamax_ring and not use_ulysses and not use_mla_hybrid_ulysses and not use_usp:
      # Create multi-head mask
      multi_head_mask = splash_attention_mask.MultiHeadMask(masks=(mask,) * query.shape[1])

      # Create the splash attention kernel object separately, jit it for performance
      @partial(
          jax.jit,
          static_argnames=[
              "multi_head_mask",
              "shard_head_size",
          ],
      )
      def wrap_jax_splash_kernel(multi_head_mask, shard_head_size=1):
        splash_kernel = splash_attention_kernel.make_splash_mha(
            mask=multi_head_mask,
            head_shards=shard_head_size,  # the size of the axis if sharding over heads
            q_seq_shards=cp_size,  # axis for sequence sharding
            block_sizes=sa_config,
            attn_logits_soft_cap=attn_logits_soft_cap,
            residual_checkpoint_name="context",
        )
        return splash_kernel

      head_physical_axes = self._logical_to_mesh_axes((HEAD,))[0]
      head_physical_axes = (head_physical_axes,) if isinstance(head_physical_axes, str) else (head_physical_axes or ())
      shard_head_size = math.prod(self.mesh.shape.get(ax, 1) for ax in head_physical_axes)
      splash_kernel = wrap_jax_splash_kernel(multi_head_mask, shard_head_size)
      named_sharding = jax.sharding.NamedSharding(self.mesh, axis_names_splash_kernel)
      segment_axis_names_splash_kernel = splash_kernel.manual_sharding_spec(named_sharding)
      splash_kernel = jax.tree.map(
          lambda arr, spec: None if arr is None else self._maybe_shard_with_pspec(arr, spec),
          splash_kernel,
          segment_axis_names_splash_kernel,
          is_leaf=lambda x: x is None,
      )

    # wrap_flash_attention receives Q/K/V and mask metadata with the shardings
    # specified in the shard_map in_specs below. For the all-gather path Q is
    # sequence-sharded and K/V are replicated. For the Tokamax ring path Q, K,
    # V, and segment IDs are all sequence-sharded over the context axis.
    # For Ulysses Q/K/V are sequence-sharded at the boundary and head-sharded
    # inside the local Splash call. USP performs the same Ulysses exchange over
    # its ulysses axis and runs the ring kernel over the ring axis within each
    # head subset.

    if record_max_logits:
      # max_logits will share similar sharding as query but last dim is unrelated to model
      # Using None for the last dimension of max_logits sharding
      if isinstance(axis_names_q, jax.sharding.PartitionSpec):
        # max_logits is Rank 3 (batch, heads, seq), so drop the last dimension (d_kv)
        max_logits_spec = jax.sharding.PartitionSpec(*axis_names_q[:-1])
      else:
        # Fallback if axis_names_q is not a PartitionSpec (unlikely in this context)
        max_logits_spec = axis_names_q[:-1]
      out_specs = (axis_names_q, max_logits_spec)
    else:
      # Safely pad the specs with None to match the (attention_output, None) return type
      out_specs = (axis_names_q, None)

    q_scales = k_scales = v_scales = None
    q_dk = q_dk_scales = k_dq = k_dq_scales = v_dp = v_dp_scales = None
    if self.config.use_tokamax_splash:
      sa_q_prescaled_log2e = bool(getattr(self.config, "sa_q_prescaled_log2e", False))
      q_in, key_in, value_in = query, key, value
      fwd_qk_name = _resolve_sa_quant_mode_names(self.config)[0]
      if _has_sa_quant_modes(self.config):
        fwd_qk_mode, fwd_pv_mode, bwd_dp_mode, _, bwd_dq_mode, bwd_dk_mode = _resolve_sa_quant_modes(self.config)
        quant_strategy_cls = tokamax_splash_kernel.QuantizationStrategy
        if use_tokamax_ring or use_ulysses or use_usp or indexer_mask is not None:
          raise NotImplementedError(
              "Splash Attention sa_*_quant_mode is not supported with ring/ulysses/usp or indexer masks."
          )
        if self.attention_type == AttentionType.COMPRESSED and self.num_kv_heads == 1:
          raise NotImplementedError("Splash Attention sa_*_quant_mode does not support MQA compressed attention.")
        if sa_q_prescaled_log2e and fwd_qk_mode != quant_strategy_cls.UNQUANTIZED:
          raise ValueError(
              "sa_q_prescaled_log2e cannot be combined with sa_fwd_qk_quant_mode / sa_quant_mode; "
              "apply_quantization handles LOG2E scaling via apply_log2e_scaling."
          )
        fp8 = jnp.float8_e4m3fn
        if fwd_qk_mode != quant_strategy_cls.UNQUANTIZED:
          query, q_scales = tokamax_splash_kernel.base.apply_quantization(
              q_in, fp8, fwd_qk_mode, contract_axis=-1, apply_log2e_scaling=self.use_base2_exp
          )
          key, k_scales = tokamax_splash_kernel.base.apply_quantization(key_in, fp8, fwd_qk_mode, contract_axis=-1)
        if fwd_pv_mode != quant_strategy_cls.UNQUANTIZED:
          value, v_scales = tokamax_splash_kernel.base.apply_quantization(value_in, fp8, fwd_pv_mode, contract_axis=-2)
        if model_mode == MODEL_MODE_TRAIN:

          def _resolve_bwd_tensor(tensor, fwd_mode, bwd_mode, contract_axis):
            if bwd_mode != quant_strategy_cls.UNQUANTIZED:
              return tokamax_splash_kernel.base.apply_quantization(tensor, fp8, bwd_mode, contract_axis=contract_axis)
            if fwd_mode != quant_strategy_cls.UNQUANTIZED:
              return tensor, None
            return None, None

          q_dk, q_dk_scales = _resolve_bwd_tensor(q_in, fwd_qk_mode, bwd_dk_mode, -2)
          k_dq, k_dq_scales = _resolve_bwd_tensor(key_in, fwd_qk_mode, bwd_dq_mode, -2)
          v_dp, v_dp_scales = _resolve_bwd_tensor(value_in, fwd_pv_mode, bwd_dp_mode, -1)
      if (
          sa_q_prescaled_log2e
          and self.use_base2_exp
          and model_mode != MODEL_MODE_AUTOREGRESSIVE
          and fwd_qk_name == "unquantized"
          and not (use_tokamax_ring or use_usp)
          and not (indexer_mask is not None and cp_size > 1)
      ):
        query = (q_in.astype(jnp.float32) * math.log2(math.e)).astype(q_in.dtype)

    quant_base_pspecs = (
        axis_names_q,
        axis_names_kv,
        axis_names_kv,
        axis_names_q,
        axis_names_q,
        axis_names_kv,
        axis_names_kv,
        axis_names_kv,
        axis_names_kv,
    )
    quant_args = (q_scales, k_scales, v_scales, q_dk, q_dk_scales, k_dq, k_dq_scales, v_dp, v_dp_scales)
    quant_pspecs = tuple(_reduced_pspec(arr, spec) for arr, spec in zip(quant_args, quant_base_pspecs))

    @functools.partial(
        jax.shard_map,
        mesh=self.mesh,
        in_specs=(
            axis_names_q,
            axis_names_kv,
            axis_names_kv,
            segment_axis_names_q,
            segment_axis_names_kv,
            None,  # no sharding for config
            segment_axis_names_splash_kernel,
            None,  # no sharding for cp_size
            None,  # no sharding for load_balanced_context_parallel
            sink_axis_names,  # sharding align with query heads
            indexer_mask_axis_names,
            *quant_pspecs,
        ),
        out_specs=out_specs,
        check_vma=False,
    )
    def wrap_flash_attention(
        query,
        key,
        value,
        decoder_segment_ids_q,
        decoder_segment_ids_kv,
        sa_config,
        splash_kernel,
        cp_size,
        load_balanced_context_parallel,
        sinks,
        indexer_mask,
        *quant_args,
    ):
      if use_tokamax_ring:
        attention_output = tokamax_ring_attention.call_ring_attention(
            query,
            key,
            value,
            decoder_segment_ids_q,
            decoder_segment_ids_kv,
            splash_kernel,
            indexer_mask=indexer_mask,
        )
        return attention_output, None

      if use_ulysses:
        # With fewer local KV heads than context ranks (e.g. 2 KV heads at context 4), repeat each KV head so
        # that every rank receives the one its block of query heads uses.
        kv_replication = ulysses_attention.kv_head_replication(key.shape[1], self.mesh.shape[context_axis])
        key = ulysses_attention.repeat_kv_heads_for_ulysses(key, kv_replication)
        value = ulysses_attention.repeat_kv_heads_for_ulysses(value, kv_replication)
        query, key, value = ulysses_attention.ulysses_all_to_all_qkv(
            query, key, value, context_axis, self.mesh.shape[context_axis]
        )
        # Saving the exchanged Q/K/V (`ulysses_qkv=device|offload` under remat_policy=custom) keeps the backward
        # from replaying the all-to-all to rebuild them for the Splash backward.
        query = checkpoint_name(query, "ulysses_qkv")
        key = checkpoint_name(key, "ulysses_qkv")
        value = checkpoint_name(value, "ulysses_qkv")
        if decoder_segment_ids_q is not None:
          # Q and KV segment IDs are the same tensor in this train-only
          # self-attention path, so one gather serves both kernel operands.
          full_segment_ids = jax.lax.all_gather(
              decoder_segment_ids_q,
              context_axis,
              axis=1,
              tiled=True,
          )
          decoder_segment_ids_tuple = tokamax_splash_kernel.SegmentIds(
              full_segment_ids,
              full_segment_ids,
          )
        else:
          decoder_segment_ids_tuple = None
        kernel = partial(splash_kernel, max_logit_value=max_logit_value)
        attention_output = jax.vmap(lambda q, k, v, d, s: kernel(q, k, v, d, sinks=s), in_axes=(0, 0, 0, 0, None))(
            query, key, value, decoder_segment_ids_tuple, sinks
        )
        attention_output = ulysses_attention.inverse_ulysses_all_to_all(attention_output, context_axis)
        return attention_output, None

      if use_usp:
        attention_output = usp_attention.call_usp_attention(
            query,
            key,
            value,
            decoder_segment_ids_q,
            splash_kernel,
            ulysses_axis,
        )
        return attention_output, None

      # The load-balanced all-gather path restores K/V (and any KV-side
      # sequence-aligned quantization operands/scales) to contiguous order
      # before calling Splash attention.
      if cp_size > 1 and load_balanced_context_parallel:
        key = max_utils.reorder_sequence(tensor=key, cp_size=cp_size, seq_dim=2, to_contiguous=True)
        value = max_utils.reorder_sequence(tensor=value, cp_size=cp_size, seq_dim=2, to_contiguous=True)

        if any(x is not None for x in quant_args):
          (
              q_scales_in,
              k_scales_in,
              v_scales_in,
              q_dk_in,
              q_dk_scales_in,
              k_dq_in,
              k_dq_scales_in,
              v_dp_in,
              v_dp_scales_in,
          ) = quant_args

          def _maybe_reorder_kv(arr):
            if arr is None or arr.shape[2] != key.shape[2]:
              return arr
            return max_utils.reorder_sequence(tensor=arr, cp_size=cp_size, seq_dim=2, to_contiguous=True)

          quant_args = (
              q_scales_in,
              _maybe_reorder_kv(k_scales_in),
              _maybe_reorder_kv(v_scales_in),
              q_dk_in,
              q_dk_scales_in,
              _maybe_reorder_kv(k_dq_in),
              _maybe_reorder_kv(k_dq_scales_in),
              _maybe_reorder_kv(v_dp_in),
              _maybe_reorder_kv(v_dp_scales_in),
          )

        decoder_segment_ids_unpermuted = max_utils.reorder_sequence(
            tensor=decoder_segment_ids_kv,
            cp_size=cp_size,
            seq_dim=1,
            to_contiguous=True,
        )

        if indexer_mask is not None:
          indexer_mask = max_utils.reorder_sequence(
              tensor=indexer_mask,
              cp_size=cp_size,
              seq_dim=2,
              to_contiguous=True,
          )

      if decoder_segment_ids_q is not None:
        if cp_size > 1 and load_balanced_context_parallel:
          decoder_segment_ids_tuple = splash_attention_kernel.SegmentIds(
              decoder_segment_ids_q, decoder_segment_ids_unpermuted
          )
        else:
          # if cp=1, decoder_segment_ids_q is the same as decoder_segment_ids_kv
          decoder_segment_ids_tuple = splash_attention_kernel.SegmentIds(decoder_segment_ids_q, decoder_segment_ids_kv)
      else:
        decoder_segment_ids_tuple = None

      if self.config.use_tokamax_splash:
        if indexer_mask is not None and cp_size > 1:
          # Dynamic Tokamax Splash derives its Pallas grid from each shard-local
          # mask, which is unsupported under sharding; the native block-sparse
          # implementation consumes the runtime mask without a data-dependent
          # device-local grid.
          indexer_mask = indexer_mask == 0.0
          # sa_config blocks are clamped to the global sequence lengths; inside
          # the shard map the query is a sequence shard, and the blocks must
          # divide the sequence lengths the kernel sees exactly.
          block_q = math.gcd(sa_config.block_q, query.shape[2])
          block_kv = math.gcd(sa_config.block_kv, key.shape[2])
          # The custom VJP recomputes attention tiles in the backward pass so
          # autodiff does not save every block-loop intermediate.
          attention_output, stats = jax_flash_attention.flash_attention_block_masked_custom_vjp(
              query,
              key,
              value,
              decoder_segment_ids_tuple,
              indexer_mask,
              block_q,
              block_kv,
              DEFAULT_MASK_VALUE,
              attn_logits_soft_cap,
              sinks,
          )
          return attention_output, (stats["max_logits"] if record_max_logits else None)

        if indexer_mask is not None:
          # Convert additive float mask (0.0=attend, negative=masked) to boolean mask for Tokamax splash kernel
          indexer_mask = indexer_mask == 0.0
          padded_q_len = ((indexer_mask.shape[-2] + sa_config.block_q - 1) // sa_config.block_q) * sa_config.block_q
          padded_kv_len = ((indexer_mask.shape[-1] + sa_config.block_kv - 1) // sa_config.block_kv) * sa_config.block_kv
          pad_q = padded_q_len - indexer_mask.shape[-2]
          pad_kv = padded_kv_len - indexer_mask.shape[-1]
          if pad_q > 0 or pad_kv > 0:
            pad_width = [(0, 0)] * (indexer_mask.ndim - 2) + [(0, pad_q), (0, pad_kv)]
            indexer_mask = jnp.pad(
                indexer_mask,
                pad_width,
                constant_values=False,
            )

          # Construct the splash kernel call with dynamic mask
          def dynamic_mask_splash_kernel(q, k, v, segment, sinks, indexer_mask):
            if self.attention_type == AttentionType.COMPRESSED and self.num_kv_heads == 1:
              splash_kernel = tokamax_splash_kernel.make_dynamic_splash_mqa(
                  mask=indexer_mask,
                  config=sa_config,
              )
              k_in = k[0]
              v_in = v[0]
            else:
              splash_kernel = tokamax_splash_kernel.make_dynamic_splash_mha(
                  mask=indexer_mask,
                  config=sa_config,
              )
              k_in = k
              v_in = v
            kernel = partial(splash_kernel, max_logit_value=max_logit_value)

            if record_max_logits:
              out, stats = kernel(q, k_in, v_in, segment, sinks=sinks, save_residuals=True)
              return out, stats["max_logits"]
            else:
              return kernel(q, k_in, v_in, segment, sinks=sinks), None

          # Iterate over batch dimension for (query, key, value, segment, sinks, mask)
          attn_fn = jax.vmap(dynamic_mask_splash_kernel, (0, 0, 0, 0, None, 0))

          if record_max_logits:
            attention_output, max_logits = attn_fn(query, key, value, decoder_segment_ids_tuple, sinks, indexer_mask)
            return attention_output, max_logits
          else:
            attention_output, _ = attn_fn(query, key, value, decoder_segment_ids_tuple, sinks, indexer_mask)
            return attention_output, None
        else:
          kernel = partial(splash_kernel, max_logit_value=max_logit_value)
          is_mqa_compressed = self.attention_type == AttentionType.COMPRESSED and self.num_kv_heads == 1
          vmap_quant_axes = tuple(None if x is None else 0 for x in quant_args)
          has_quant_args = any(x is not None for x in quant_args)

          def _call_splash(q, k_in, v_in, d, s, qs, ks, vs, qdk, qdks, kdq, kdqs, vdp, vdps, save_residuals=False):
            extra_kwargs = {}
            if has_quant_args:
              extra_kwargs = {
                  "q_scales": qs,
                  "k_scales": ks,
                  "v_scales": vs,
                  "q_dk": qdk,
                  "q_dk_scales": qdks,
                  "k_dq": kdq,
                  "k_dq_scales": kdqs,
                  "v_dp": vdp,
                  "v_dp_scales": vdps,
              }
            if save_residuals:
              return kernel(q, k_in, v_in, d, sinks=s, save_residuals=True, **extra_kwargs)
            return kernel(q, k_in, v_in, d, sinks=s, **extra_kwargs)

          if record_max_logits:

            def kernel_fn(q, k, v, d, s, *qargs):
              # Pass save_residuals=True to force stats generation
              k_in = k[0] if is_mqa_compressed else k
              v_in = v[0] if is_mqa_compressed else v
              out, stats = _call_splash(q, k_in, v_in, d, s, *qargs, save_residuals=True)
              return out, stats["max_logits"]

            attention_output, max_logits = jax.vmap(kernel_fn, in_axes=(0, 0, 0, 0, None, *vmap_quant_axes))(
                query, key, value, decoder_segment_ids_tuple, sinks, *quant_args
            )
            return attention_output, max_logits
          else:

            def call_kernel_fn(q, k, v, d, s, *qargs):
              k_in = k[0] if is_mqa_compressed else k
              v_in = v[0] if is_mqa_compressed else v
              return _call_splash(q, k_in, v_in, d, s, *qargs)

            attention_output = jax.vmap(call_kernel_fn, in_axes=(0, 0, 0, 0, None, *vmap_quant_axes))(
                query, key, value, decoder_segment_ids_tuple, sinks, *quant_args
            )
            return attention_output, None

      elif self.config.use_jax_splash:
        materialized_mask = jnp.asarray(mask[:, :])
        attention_output = jax_flash_attention.flash_attention_block_masked(
            query,
            key,
            value,
            decoder_segment_ids_tuple,
            block_kv=self.block_kv,
            block_q=self.block_q,
            mask=materialized_mask,
            mask_value=DEFAULT_MASK_VALUE,
            cap=attn_logits_soft_cap,
            sinks=sinks,
        )
        if record_max_logits:
          # The native JAX splash attention implementation does not currently expose the softmax statistics
          # (e.g., max_logits) required for QK-Clip. Use tokamax splash attention if max logit recording is needed.
          raise NotImplementedError("record_max_logits not supported for jax_splash")
      else:
        attention_output = jax.vmap(splash_kernel, in_axes=(0, 0, 0, 0, None))(
            query, key, value, decoder_segment_ids_tuple, sinks
        )
        if record_max_logits:
          raise NotImplementedError("record_max_logits not supported for legacy splash")

      return attention_output, None

    query = self._maybe_shard_with_pspec(query, axis_names_q)
    key = self._maybe_shard_with_pspec(key, axis_names_kv)
    value = self._maybe_shard_with_pspec(value, axis_names_kv)
    decoder_segment_ids_q = self._maybe_shard_with_pspec(decoder_segment_ids, segment_axis_names_q)
    decoder_segment_ids_kv = self._maybe_shard_with_pspec(decoder_segment_ids_kv_in, segment_axis_names_kv)
    sinks = self._maybe_shard_with_pspec(sinks, sink_axis_names)
    indexer_mask = self._maybe_shard_with_pspec(indexer_mask, indexer_mask_axis_names)
    quant_args = tuple(
        None if arr is None else self._maybe_shard_with_pspec(arr, spec) for arr, spec in zip(quant_args, quant_pspecs)
    )

    ret = wrap_flash_attention(
        query,
        key,
        value,
        decoder_segment_ids_q,
        decoder_segment_ids_kv,
        sa_config,
        None if self.config.use_jax_splash else splash_kernel,
        cp_size,
        load_balanced_context_parallel,
        sinks,
        indexer_mask,
        *quant_args,
    )

    x, max_logits = ret
    x = jnp.transpose(x, axes=(0, 2, 1, 3))
    # Slice outputs back to unpadded sequence length for compressed attention
    if self.attention_type == AttentionType.COMPRESSED and pad_q > 0:
      x = x[:, :orig_q_len, :, :]
      if record_max_logits:
        max_logits = max_logits[:, :, :orig_q_len]

    if record_max_logits:
      # Max over sequence length (dim 2 of max_logits)
      # max_logits from kernel is (batch, heads, q_len)
      # output needs to be (batch, heads)
      # Note: q_len is sharded. We first reduce locally.
      max_logits_local = jnp.max(max_logits, axis=2)

      return x, max_logits_local

    return x, None

  def tpu_halo_flash_attention(
      self,
      query: Array,
      key: Array,
      value: Array,
      decoder_segment_ids: Array | None,
      attn_logits_soft_cap: float | None = None,
      sinks: Array | None = None,
      indexer_mask: Array | None = None,
      model_mode: str = MODEL_MODE_TRAIN,
      previous_chunk: Any = None,
      bidirectional_mask: Any = None,
      use_ragged_attention: bool = False,
      record_max_logits: bool = False,
      decoder_segment_ids_kv: Array | None = None,
  ) -> tuple[Array, Array | None]:
    """Runs TPU Flash Attention with halo KV exchange for sliding-window CP.

    Every context-parallel rank keeps its own sequence shard of Q/K/V. A
    sliding window of `sliding_window_size` can only see that many tokens
    before the shard boundary, so instead of all-gathering K/V each rank
    receives just the trailing `halo` KV tokens of the preceding chunk via
    `ppermute` and runs the Tokamax Splash kernel on `[halo | local chunk]`.
    With load-balanced CP each rank owns two chunks and the same exchange
    happens per chunk.

    Args:
      query: Query tensor of shape `(batch, q_len, num_heads, head_dim)`.
      key: Key tensor of shape `(batch, kv_len, num_kv_heads, head_dim)`.
      value: Value tensor of shape `(batch, kv_len, num_kv_heads, head_dim)`.
      decoder_segment_ids: Optional query segment IDs of shape `(batch, q_len)`.
      attn_logits_soft_cap: Optional soft cap for attention logits.
      sinks: Optional attention sink logits of shape `(num_heads,)`.
      indexer_mask: Unsupported on the halo CP path; must be `None`.
      model_mode: Execution mode; only `MODEL_MODE_TRAIN` is supported.
      previous_chunk: Unsupported on the halo CP path; must be `None`.
      bidirectional_mask: Unsupported on the halo CP path; must be `None`.
      use_ragged_attention: Unsupported on the halo CP path; must be `False`.
      record_max_logits: Whether to return per-head maximum attention logits.
      decoder_segment_ids_kv: Optional KV segment IDs of shape `(batch, kv_len)`.

    Returns:
      A tuple `(output, max_logits)` where `output` has shape
      `(batch, q_len, num_heads, head_dim)` and `max_logits` is the per-head
      maximum logits tensor when `record_max_logits=True`, or `None` otherwise.

    Raises:
      ValueError: If runtime configuration or input sequence shapes violate
        halo context parallelism constraints.
    """
    self._validate_tpu_halo_runtime(
        model_mode=model_mode,
        previous_chunk=previous_chunk,
        bidirectional_mask=bidirectional_mask,
        indexer_mask=indexer_mask,
        use_ragged_attention=use_ragged_attention,
    )
    cp_size = self._context_parallel_size()
    load_balanced = self._load_balanced_context_parallel()
    chunks_per_rank = 2 if load_balanced else 1
    context_axis = self.config.context_sharding

    # Transpose to ('batch', 'heads', 'length', 'kv')
    query = jnp.transpose(query, axes=(0, 2, 1, 3))
    key = jnp.transpose(key, axes=(0, 2, 1, 3))
    value = jnp.transpose(value, axes=(0, 2, 1, 3))
    decoder_segment_ids_kv_in = decoder_segment_ids_kv if decoder_segment_ids_kv is not None else decoder_segment_ids

    # Per-chunk geometry. The halo is rounded up to the KV block size so the kernel's block
    # grid lines up with the [halo | chunk] layout.
    seq_len = query.shape[2]
    total_chunks = chunks_per_rank * cp_size
    if key.shape[2] != seq_len or seq_len % total_chunks != 0:
      raise ValueError(
          f"Halo context parallelism requires equal query/key sequence lengths divisible by {total_chunks} "
          f"(cp_size={cp_size}, load_balanced={load_balanced}), got {query.shape[2]=} and {key.shape[2]=}."
      )
    blocks = self._splash_blocks()
    chunk_q_len = seq_len // total_chunks
    kv_block_align = math.lcm(min(blocks.block_kv, chunk_q_len), min(blocks.block_kv_dkv, chunk_q_len))
    halo = ((self.sliding_window_size + kv_block_align - 1) // kv_block_align) * kv_block_align
    if chunk_q_len < halo or chunk_q_len % kv_block_align != 0:
      raise ValueError(
          f"Halo context parallelism requires per-chunk sequence length {chunk_q_len} to be a multiple of "
          f"{kv_block_align} and at least the block-aligned sliding window {halo} "
          f"(sliding_window_size={self.sliding_window_size}, cp_size={cp_size}, load_balanced={load_balanced})."
      )
    chunk_kv_len = halo + chunk_q_len
    local_q_len = chunks_per_rank * chunk_q_len
    local_kv_len = chunks_per_rank * chunk_kv_len

    sa_config = self._create_sa_config(blocks, chunk_q_len, chunk_kv_len, attn_logits_soft_cap)
    if self.config.use_max_logit_estimate > 0:
      sa_config = dataclasses.replace(sa_config, max_logit_const=self.config.use_max_logit_estimate)
    if bool(getattr(self.config, "sa_q_prescaled_log2e", False)) and self.use_base2_exp:
      query = (query.astype(jnp.float32) * math.log2(math.e)).astype(query.dtype)

    # Mask over the local [halo | chunk] layout: queries start `halo` columns into the KV
    # axis. With load balancing the second chunk's queries are shifted by one more halo.
    mask_shape = (local_q_len, local_kv_len)
    window = (self.sliding_window_size - 1, self.sliding_window_size)
    causal_mask = tokamax_splash_mask.CausalMask(shape=mask_shape, offset=halo)
    local_mask = tokamax_splash_mask.LocalMask(shape=mask_shape, window_size=window, offset=halo)
    if load_balanced:
      q_seq = np.arange(local_q_len, dtype=np.int32)
      q_seq[chunk_q_len:] += halo
      causal_mask.q_sequence = q_seq
      local_mask.q_sequence = q_seq

    @functools.partial(jax.jit, static_argnames=["single_head_mask"])
    def wrap_splash_kernel(single_head_mask):
      return tokamax_splash_kernel.make_splash_mha(mask=single_head_mask, config=sa_config, q_seq_shards=1)

    # Every rank runs the kernel over its own full local sequence, so the kernel's mask
    # metadata is replicated rather than sequence-sharded.
    segment_axis_names_splash_kernel = jax.sharding.PartitionSpec(None)
    splash_kernel = self._maybe_shard_with_pspec(
        wrap_splash_kernel(causal_mask & local_mask), segment_axis_names_splash_kernel
    )

    # Q, K, V and segment IDs are all sequence-sharded over the context axis.
    axis_names_q = tokamax_ring_attention.with_sequence_axis(
        self._logical_to_mesh_axes(self.flash_axis_names_q), context_axis, sequence_dim=2
    )
    axis_names_kv = tokamax_ring_attention.with_sequence_axis(
        self._logical_to_mesh_axes(self.flash_axis_names_kv), context_axis, sequence_dim=2
    )
    segment_axis_names_q = segment_axis_names_kv = None
    if decoder_segment_ids is not None:
      segment_axis_names_q = tokamax_ring_attention.with_sequence_axis(
          self._logical_to_mesh_axes((BATCH_ATTN, Q_LENGTH)), context_axis, sequence_dim=1
      )
      segment_axis_names_kv = tokamax_ring_attention.with_sequence_axis(
          self._logical_to_mesh_axes((BATCH_ATTN, KV_LENGTH)), context_axis, sequence_dim=1
      )
    sink_axis_names = self._logical_to_mesh_axes((HEAD,))
    # max_logits share the query sharding minus the head_dim axis.
    max_logits_spec = jax.sharding.PartitionSpec(*axis_names_q[:-1]) if record_max_logits else None

    perm_fwd = [(i, (i + 1) % cp_size) for i in range(cp_size)]
    perm_bwd = [(i, (i - 1) % cp_size) for i in range(cp_size)]

    @functools.partial(
        jax.shard_map,
        mesh=self.mesh,
        in_specs=(
            axis_names_q,
            axis_names_kv,
            axis_names_kv,
            segment_axis_names_q,
            segment_axis_names_kv,
            segment_axis_names_splash_kernel,
            sink_axis_names,
        ),
        out_specs=(axis_names_q, max_logits_spec),
        check_vma=False,
    )
    def wrap_halo_flash_attention(query, key, value, seg_q, seg_kv, splash_kernel, sinks):
      b_loc, _, s_local, _ = query.shape
      rank = jax.lax.axis_index(context_axis)
      if seg_q is None:
        seg_q = jnp.zeros((b_loc, s_local), dtype=jnp.int32)
      if seg_kv is None:
        seg_kv = jnp.zeros((b_loc, s_local), dtype=jnp.int32)

      if load_balanced:
        # Rank r owns global chunks r and 2*cp_size-1-r. Chunk 0 follows chunk 0 of rank r-1;
        # chunk 1 follows chunk 1 of rank r+1, except on the last rank where it directly
        # follows that rank's own chunk 0.
        k0, k1 = jnp.split(key, 2, axis=2)
        v0, v1 = jnp.split(value, 2, axis=2)
        seg0, seg1 = jnp.split(seg_kv, 2, axis=1)
        k0_halo, v0_halo, seg0_halo = _recv_halo(
            k0, v0, seg0, halo=halo, context_axis=context_axis, perm=perm_fwd, is_edge_rank=rank == 0
        )
        k1_halo, v1_halo, seg1_halo = _recv_halo(
            k1,
            v1,
            seg1,
            halo=halo,
            context_axis=context_axis,
            perm=perm_bwd,
            is_edge_rank=rank == cp_size - 1,
            edge=_halo_tails(k0, v0, seg0, halo),
        )
        key = jnp.concatenate([k0_halo, k0, k1_halo, k1], axis=2)
        value = jnp.concatenate([v0_halo, v0, v1_halo, v1], axis=2)
        seg_kv = jnp.concatenate([seg0_halo, seg0, seg1_halo, seg1], axis=1)
      else:
        k_halo, v_halo, seg_halo = _recv_halo(
            key, value, seg_kv, halo=halo, context_axis=context_axis, perm=perm_fwd, is_edge_rank=rank == 0
        )
        key = jnp.concatenate([k_halo, key], axis=2)
        value = jnp.concatenate([v_halo, value], axis=2)
        seg_kv = jnp.concatenate([seg_halo, seg_kv], axis=1)

      segment_ids = tokamax_splash_kernel.SegmentIds(seg_q, seg_kv)
      if record_max_logits:

        def kernel_with_stats(q, k, v, seg_ids, sink_logits):
          out, stats = splash_kernel(q, k, v, seg_ids, sinks=sink_logits, save_residuals=True)
          return out, stats["max_logits"]

        return jax.vmap(kernel_with_stats, in_axes=(0, 0, 0, 0, None))(query, key, value, segment_ids, sinks)

      def kernel_fn(q, k, v, seg_ids, sink_logits):
        return splash_kernel(q, k, v, seg_ids, sinks=sink_logits)

      out = jax.vmap(kernel_fn, in_axes=(0, 0, 0, 0, None))(query, key, value, segment_ids, sinks)
      return out, None

    x, max_logits = wrap_halo_flash_attention(
        self._maybe_shard_with_pspec(query, axis_names_q),
        self._maybe_shard_with_pspec(key, axis_names_kv),
        self._maybe_shard_with_pspec(value, axis_names_kv),
        self._maybe_shard_with_pspec(decoder_segment_ids, segment_axis_names_q),
        self._maybe_shard_with_pspec(decoder_segment_ids_kv_in, segment_axis_names_kv),
        splash_kernel,
        self._maybe_shard_with_pspec(sinks, sink_axis_names),
    )
    x = jnp.transpose(x, axes=(0, 2, 1, 3))
    if record_max_logits:
      # q_len is sharded; reduce locally first, output is (batch, heads).
      return x, jnp.max(max_logits, axis=2)
    return x, None

  def cudnn_flash_attention(
      self,
      query: Array,
      key: Array,
      value: Array,
      decoder_segment_ids: Array | None,
      segment_positions: Array | None,
      model_mode: str = MODEL_MODE_TRAIN,
      sinks: Array | None = None,
  ) -> Array:
    """CUDNN Flash Attention with Transformer Engine.
    1. Stable API, supports MHA, GQA, SWA, Packing and Context Parallelism
    2. Context Parallelism currently only supports causal masking
    3. Only Ring attention has packing support with striped load balancing
      (context_parallel_strategy="ring" and context_parallel_load_balance=true)
    4. Breaks with TE 2.12 and 2.13 (known bug); works with TE stable release <=2.11 or >=2.14.
    """
    # These imports are only meant to work in a GPU build.
    # pylint: disable=import-outside-toplevel
    from transformer_engine.jax.flax.transformer import DotProductAttention  # pytype: disable=import-error
    from transformer_engine.jax.attention import SequenceDescriptor  # pytype: disable=import-error

    _, _, _, head_dim = query.shape  # pylint: disable=unused-variable

    using_context_parallelism = self.mesh.shape[self.config.context_sharding] > 1
    using_load_balanced_ring_cp = (
        using_context_parallelism
        and self.config.context_parallel_strategy == "ring"
        and self.config.context_parallel_load_balance
    )
    if using_context_parallelism and self.attention_type == AttentionType.CHUNK:
      raise ValueError("Chunk attention is not supported with CUDNN context parallelism.")

    # Initialize default attention configuration
    # NOTE: This path currently always applies a causal mask ('padding_causal'/'causal').
    # Bidirectional AttentionType.FULL is rejected at config validation and in __call__ dispatch.
    sliding_window_size = None
    mask_type = "padding_causal"
    qkv_layout = "BSHD_BSHD_BSHD"  # Non-packed format: 'BS3HD', 'BSHD_BS2HD' or 'BSHD_BSHD_BSHD'
    max_segments_per_seq = 1  # max number of segments per sequence; for non-packed its 1

    # Handle local sliding window attention if configured.
    # TE attends to keys in [i - left, i + right] inclusive (`make_swa_mask`). MaxText
    # LOCAL_SLIDING is (col > row - w) & (col <= row) == [i - (w - 1), i], matching Splash's
    # LocalMask window of (w - 1, w). Passing [w, 0] is an off-by-one against dot_product.
    if self.attention_type == AttentionType.LOCAL_SLIDING:
      sliding_window_size = [self.sliding_window_size - 1, 0]

    if sinks is not None:
      # TE rejects a non-vanilla softmax inside its context parallel partitioner, which surfaces
      # as an opaque custom_partitioner error, so reject the combination here instead.
      if using_context_parallelism:
        raise ValueError(
            "Attention sinks are not supported with context parallelism by Transformer Engine "
            "fused attention, which requires a vanilla softmax when context parallelism is "
            f"active (mesh axis {self.config.context_sharding!r} has size "
            f"{self.mesh.shape[self.config.context_sharding]}). Disable context parallelism or "
            "use attention=dot_product."
        )
    # Handle packing configurations
    # Only the attention-sinks path lazy_inits, and only it reads this.
    dummy_attn_mask = None
    # SyntheticDataIterator emits multi-segment packed segment IDs when packing=True and
    # max_segments_per_seq >= 2, and all-ones (single segment) otherwise. Routing packed
    # synthetic batches through dense BSHD `padding_causal` silently truncates attention to
    # segment 1 only.
    use_packed_thd = self.config.packing and (
        self.config.dataset_type != "synthetic" or self.config.max_segments_per_seq >= 2
    )
    if use_packed_thd:
      if using_context_parallelism and not using_load_balanced_ring_cp:
        raise ValueError("Packing is only supported for load balanced ring attention with context parallelism.")
      qkv_layout = "THD_THD_THD"  # Packed format: 'T3HD', 'THD_T2HD' or 'THD_THD_THD'
      if decoder_segment_ids is None:
        decoder_segment_ids = jnp.ones(shape=query.shape[:2], dtype=jnp.int32)
      if segment_positions is None:
        if using_load_balanced_ring_cp:
          raise ValueError(
              "segment_positions is required for packed cuDNN Flash Attention with load-balanced ring "
              "context parallelism."
          )
        segment_positions = jnp.broadcast_to(jnp.arange(query.shape[1], dtype=jnp.int32)[None, :], query.shape[:2])

      # TE 2.12+ requires THD metadata; older TE versions infer it.
      def _sequence_descriptor(segment_ids, positions):
        try:
          return SequenceDescriptor.from_segment_ids_and_pos(
              segment_ids=segment_ids,
              segment_pos=positions,
              is_thd=True,
              is_segment_ids_reordered=False,
          )
        except TypeError:
          return SequenceDescriptor.from_segment_ids_and_pos(segment_ids=segment_ids, segment_pos=positions)

      attn_mask = _sequence_descriptor(decoder_segment_ids, segment_positions)
      if sinks is not None:
        # dummy_query_prefill has shape (1, max_target_length, ...); match its batch and length.
        dummy_seg_ids = jnp.ones((1, self.max_target_length), dtype=jnp.int32)
        dummy_seg_pos = jnp.arange(self.max_target_length, dtype=jnp.int32)[None, :]
        dummy_attn_mask = _sequence_descriptor(dummy_seg_ids, dummy_seg_pos)
      max_segments_per_seq = self.config.max_segments_per_seq
    elif using_context_parallelism:
      if self.attention_type == AttentionType.LOCAL_SLIDING:
        raise AssertionError(
            "Sliding window attention requires context parallelism with load-balanced ring strategy "
            "and packing enabled."
        )
      # Context parallelism without packing: only supports causal masking, but not sliding window attention
      attn_mask = None
      mask_type = "causal"
    elif model_mode == MODEL_MODE_PREFILL and self.config.attention_kernel == "cudnn":
      # Prefill with CUDNN attention does not support packing or context parallelism.
      attn_mask = None
      mask_type = "causal"
    else:
      # Dense BSHD layout: no context parallelism, and either packing is off or
      # synthetic data is single-segment (max_segments_per_seq < 2), which keeps
      # the non-THD layout.
      # TE `padding_causal` does not apply a dense ndarray as an attention pattern: it
      # `logical_not`s it and sums to seqlens. A causal/SWA bitmap therefore collapses
      # seqlens to the window (local) instead of the sequence length. Build the mask as
      # FULL so it carries padding/segment occupancy only; causal and the sliding window
      # come from mask_type and window_size.
      if decoder_segment_ids is None:
        # Without segment ids every token is valid, and FULL would yield no mask at all.
        decoder_segment_ids = jnp.ones(shape=query.shape[:2], dtype=jnp.int32)
      if sinks is not None:
        dummy_attn_mask = jnp.zeros(
            (1, 1, 1, self.max_target_length, self.max_target_length),
            dtype=jnp.uint8,
        )
      mask_attention_type = self.attention_type
      if mask_attention_type == AttentionType.LOCAL_SLIDING:
        mask_attention_type = AttentionType.FULL
      attn_mask = self.generate_attention_mask(
          query,
          key,
          decoder_segment_ids,
          model_mode,
          attention_type=mask_attention_type,
      )
      attn_mask = jnp.where((attn_mask >= DEFAULT_MASK_VALUE * 0.5), 0, 1).astype(jnp.uint8)

    dpa_layer = DotProductAttention(
        head_dim=head_dim,
        num_attention_heads=self.num_query_heads,
        num_gqa_groups=self.num_kv_heads,
        attn_mask_type=mask_type,  # 'no_mask', 'padding', 'causal', or 'padding_causal'
        attn_bias_type="no_bias",  # 'no_bias', 'pre_scale_bias' or 'post_scale_bias'
        attention_dropout=self.dropout_rate,
        dropout_rng_name="aqt",
        dtype=self.dtype,
        float32_logits=self.float32_logits,
        qkv_layout=qkv_layout,
        scale_factor=1.0,
        transpose_batch_sequence=False,
        window_size=sliding_window_size,
        context_parallel_causal_load_balanced=self.config.context_parallel_load_balance,
        context_parallel_axis=self.config.context_sharding,
        context_parallel_strategy=self.config.context_parallel_strategy,
        max_segments_per_seq=max_segments_per_seq,
        softmax_type="learnable" if sinks is not None else "vanilla",
    )

    # lazy_init only for attention sinks: that is the one case where TE declares a variable
    # (softmax_offset, which the graft below needs). Otherwise it declares none, and priming
    # the bridge only bought an extra full-length forward trace per layer.
    bridge_rngs = self.rngs
    if sinks is not None and bridge_rngs is None:
      # self.rngs is None without attention dropout, but lazy_init still needs a params key.
      # The value it draws is overwritten by the graft below, and this Rngs is local to the
      # call, so it never reaches the model state.
      bridge_rngs = nnx.Rngs(params=0)

    def _run_dpa(q, k, v, seq_desc, sinks_arg, dummy_mask_arg, rng_keys):
      local_rngs = (nnx.Rngs(**rng_keys) if rng_keys else None) if rng_keys is not None else bridge_rngs
      wrapped = nnx_wrappers.ToNNX(dpa_layer, rngs=local_rngs)
      if sinks_arg is not None:
        dummy_query_prefill = jnp.zeros(
            (1, self.max_target_length, self.num_query_heads, self.config.head_dim),
            dtype=self.dtype,
        )
        dummy_key_prefill = jnp.zeros(
            (1, self.max_target_length, self.num_kv_heads, self.config.head_dim),
            dtype=self.dtype,
        )
        dummy_value_prefill = jnp.zeros(
            (1, self.max_target_length, self.num_kv_heads, self.config.head_dim),
            dtype=self.dtype,
        )
        wrapped.lazy_init(
            dummy_query_prefill,
            dummy_key_prefill,
            dummy_value_prefill,
            sequence_descriptor=dummy_mask_arg,
        )
        _inject_te_softmax_offset(wrapped, _sinks_to_te_softmax_offset(sinks_arg, self.num_query_heads))
      return wrapped(q, k, v, sequence_descriptor=seq_desc)

    if getattr(self.config, "shard_mode", ShardMode.AUTO) == ShardMode.EXPLICIT:
      q_sharding = getattr(jax.typeof(query), "sharding", None)
      explicit_axes = (
          tuple(
              name
              for name, axis_type in zip(q_sharding.mesh.axis_names, q_sharding.mesh.axis_types)
              if axis_type == jax.sharding.AxisType.Explicit
          )
          if isinstance(q_sharding, jax.sharding.NamedSharding)
          else ()
      )
      if explicit_axes:
        # TE's fused-attention abstract evals (both fwd and bwd, including lazy_init) call
        # `q_aval.update(shape=..., dtype=...)` on rank-changing auxiliary/workspace tensors
        # without updating `sharding`, which fails under explicit mesh axes. Trace the TE call
        # inside `auto_axes` (matching `linears._dot_general_in_auto_axes`) so Shardy handles
        # partitioning identically to `shard_mode='auto'` while preserving explicit output typing.
        v_sharding = getattr(jax.typeof(value), "sharding", None)
        q_spec = tuple(q_sharding.spec) + (None,) * (query.ndim - len(q_sharding.spec))
        if isinstance(v_sharding, jax.sharding.NamedSharding):
          v_spec = tuple(v_sharding.spec) + (None,) * (value.ndim - len(v_sharding.spec))
          out_head_dim_spec = v_spec[-1]
        else:
          out_head_dim_spec = None
        out_sharding = jax.sharding.NamedSharding(
            q_sharding.mesh, jax.sharding.PartitionSpec(*q_spec[:-1], out_head_dim_spec)
        )
        # Draw only the PRNG streams TE attention consumes outside `auto_axes` so NNX RngCount is
        # not mutated across trace levels and unrelated streams (e.g. `dropout`) stay untouched.
        rng_keys = None
        if isinstance(bridge_rngs, nnx.Rngs):
          needed = []
          if sinks is not None:
            needed.append("params")
          if self.dropout_rate > 0.0:
            needed.append("aqt")
          rng_keys = {name: bridge_rngs[name]() for name in needed if name in bridge_rngs or "default" in bridge_rngs}
        # pylint: disable-next=too-many-function-args
        return jax.sharding.auto_axes(_run_dpa, out_sharding=out_sharding, axes=explicit_axes)(
            query, key, value, attn_mask, sinks, dummy_attn_mask, rng_keys
        )

    return _run_dpa(query, key, value, attn_mask, sinks, dummy_attn_mask, None)

  def _align_qkv_for_cudnn_flash(
      self,
      query: Array,
      key: Array,
      value: Array,
  ) -> tuple[Array, Array, Array]:
    """Broadcasts key/value batch dim to match query batch dim for cuDNN flash attention."""
    if query.shape[0] != key.shape[0]:
      if key.shape[0] == 1 and query.shape[0] > 1:
        key = jnp.broadcast_to(key, (query.shape[0], *key.shape[1:]))
        value = jnp.broadcast_to(value, (query.shape[0], *value.shape[1:]))
      else:
        raise ValueError(
            "Query and key/value batch sizes must match for cuDNN flash attention: "
            f"{query.shape=}, {key.shape=}, {value.shape=}"
        )

    return query, key, value

  def _resolve_cudnn_jax_max_segments(self, seq_len: int, strict: bool = True) -> int | None:
    """Returns M >= 2 for cuDNN packed layout, or None for non-packed rank-1 seqlen."""
    max_segments = self.config.max_segments_per_seq
    if max_segments > 1:
      return int(max_segments)
    if max_segments == 1:
      return None

    if not self.config.packing:
      return None
    if self.config.dataset_type == "synthetic":
      return None
    if seq_len <= 256:
      return max(2, seq_len)
    if not strict:
      return max(2, seq_len)

    raise ValueError(
        "max_segments_per_seq must be set (> 0) when using attention='cudnn_flash_jax' "
        "with packed decoder_segment_ids; set max_segments_per_seq (e.g. 32) or packing=False."
    )

  def cudnn_jax_flash_attention(
      self,
      query: Array,
      key: Array,
      value: Array,
      decoder_segment_ids: Array | None,
      model_mode: str = MODEL_MODE_TRAIN,
  ) -> tuple[Array, Array]:
    """CUDNN Flash Attention with JAX SDPA API."""
    # These imports are only meant to work in a GPU build.
    # pylint: disable=import-outside-toplevel
    from jax._src.cudnn.fused_attention_stablehlo import (
        dot_product_attention,
        MaskType,
    )

    _, _, _, head_dim = query.shape  # pylint: disable=unused-variable

    if model_mode == MODEL_MODE_AUTOREGRESSIVE:
      if decoder_segment_ids is None:
        lengths = jnp.full((query.shape[0],), key.shape[1], dtype=jnp.int32)
      else:
        lengths = jnp.sum(decoder_segment_ids > 0, axis=-1, dtype=jnp.int32)
        if lengths.shape[0] == 1 and query.shape[0] > 1:
          lengths = jnp.broadcast_to(lengths, (query.shape[0],))
      if isinstance(self.mesh, Mesh):
        lengths = self._maybe_shard_with_pspec(lengths, self._logical_to_mesh_axes((DECODE_BATCH,)))

      output, lse = dot_product_attention(
          query,
          key,
          value,
          q_seqlen=lengths,
          kv_seqlen=lengths,
          mask_type=MaskType.PADDING,
          scale=1.0,
          dropout_rate=self.dropout_rate,
          qkv_layout="BTNH",
          return_residual=True,
      )
    else:
      is_full = self.attention_type == AttentionType.FULL
      if decoder_segment_ids is None:
        mask_type = MaskType.NO_MASK if is_full else MaskType.CAUSAL
        attn_kwargs: dict[str, Any] = {}
      else:
        if decoder_segment_ids.shape[0] == 1 and query.shape[0] > 1:
          decoder_segment_ids = jnp.broadcast_to(decoder_segment_ids, (query.shape[0], decoder_segment_ids.shape[1]))
        mask_type = MaskType.PADDING if is_full else MaskType.PADDING_CAUSAL
        max_segments = self._resolve_cudnn_jax_max_segments(decoder_segment_ids.shape[1])
        if max_segments is None:
          seqlens = jnp.sum(decoder_segment_ids > 0, axis=-1, dtype=jnp.int32)
          if isinstance(self.mesh, Mesh):
            seg_pspec = self._logical_to_mesh_axes((SEGMENT_ID_BATCH,))
            seqlens = self._maybe_shard_with_pspec(seqlens, seg_pspec)
          attn_kwargs = {
              "q_seqlen": seqlens,
              "kv_seqlen": seqlens,
          }
        else:
          seqlens, offsets = _extract_cudnn_packed_seqlens_and_offsets(decoder_segment_ids, max_segments)
          if isinstance(self.mesh, Mesh):
            seg_pspec = self._logical_to_mesh_axes((SEGMENT_ID_BATCH, None))
            seqlens = self._maybe_shard_with_pspec(seqlens, seg_pspec)
            offsets = self._maybe_shard_with_pspec(offsets, seg_pspec)
          attn_kwargs = {
              "q_seqlen": seqlens,
              "kv_seqlen": seqlens,
              "q_offsets": offsets,
              "kv_offsets": offsets,
          }

      output, lse = dot_product_attention(
          query,
          key,
          value,
          **attn_kwargs,
          mask_type=mask_type,
          scale=1.0,
          dropout_rate=self.dropout_rate,
          qkv_layout="BTNH",
          return_residual=True,
      )
    output = checkpoint_name(output, "context")
    lse = checkpoint_name(lse, "context")
    return output, lse

  def compute_local_attention(
      self,
      attn_weights: Array,
      value: Array | qwix.QArray,
      q_seq_len: int,
      model_mode: str,
      sinks: Array | None = None,
  ) -> tuple[Array, Array, Array]:
    """Computes the attention of a local subset of the kv cache.

    Local attention results will need to be combined with any other local
    attentions and normalized Based on
    https://github.com/google-research/google-research/blob/master/scaling_transformer_inference_efficiency/attention.py

    Args:
        attn_weights (Array): Product of query and key
        value (Array | qwix.QArray): Current value, possibly a quantized KV cache

    Returns:
        (local_out, local_max,): where
          local_out is local unnormalized output
          local_max is the local max of exponentials
          local_sum is the sum of exponentials for this chunk, divided by
          exp(local_max).
    """
    b, n_kv, g, t, s = attn_weights.shape
    n_q = n_kv * g
    logits = jnp.reshape(attn_weights, (b, n_q, t, s))
    if sinks is not None:
      # broadcast sinks to match the attn weights dimension and combine
      sinks_param = sinks.astype(attn_weights.dtype)  # (n_q,)
      sinks_logits = sinks_param[jnp.newaxis, :, jnp.newaxis, jnp.newaxis]  # (1, n_q, 1, 1)
      sinks_logits = jnp.broadcast_to(sinks_logits, (b, n_q, t, 1))
      if self.config.shard_mode == ShardMode.EXPLICIT:
        logits_sharding = getattr(jax.typeof(logits), "sharding", None)
        if isinstance(logits_sharding, jax.sharding.NamedSharding) and logits_sharding.spec is not None:
          sinks_spec = jax.sharding.PartitionSpec(*logits_sharding.spec.partitions[:3], None)
          sinks_logits = self._maybe_shard_with_pspec(sinks_logits, sinks_spec)
      logits = jnp.concatenate([logits, sinks_logits], axis=-1)

    # softmax (stop_gradient on local_max matches jax.nn.softmax and prevents
    # rematerialization rounding drift from producing 0/0 NaNs in max's tie-count VJP)
    local_max = jnp.max(jax.lax.stop_gradient(logits), axis=-1, keepdims=True)
    local_exps_combined = jnp.exp(logits - local_max)
    local_sum = jnp.sum(local_exps_combined, axis=-1, keepdims=True)

    # reshape and transpose
    local_exps = local_exps_combined[..., :s]
    local_exps = jnp.reshape(local_exps, (b, n_kv, g, t, s))
    local_max = jnp.transpose(local_max, (0, 2, 1, 3))  # (b, t, n_q, 1)
    local_sum = jnp.transpose(local_sum, (0, 2, 1, 3))  # (b, t, n_q, 1)

    local_out = self.wv_product(local_exps, value, model_mode)
    if model_mode == MODEL_MODE_AUTOREGRESSIVE and self.is_partition_in_decode(q_seq_len):
      local_out = with_logical_constraint(local_out, (DECODE_BATCH, DECODE_LENGTH, HEAD, D_KV))
    elif model_mode == MODEL_MODE_PREFILL:
      local_out = with_logical_constraint(local_out, (BATCH_ATTN, KV_LENGTH, HEAD, D_KV))

    if self.reshape_q and q_seq_len == 1:
      local_max = local_max[:, 0:1, :, :]
      local_sum = local_sum[:, 0:1, :, :]
      local_out = local_out[:, 0:1, :, :]

    if model_mode == MODEL_MODE_AUTOREGRESSIVE and self.is_partition_in_decode(q_seq_len):
      local_max = with_logical_constraint(local_max, (DECODE_BATCH, DECODE_LENGTH, HEAD, D_KV))
      local_sum = with_logical_constraint(local_sum, (DECODE_BATCH, DECODE_LENGTH, HEAD, D_KV))
      local_out = with_logical_constraint(local_out, (DECODE_BATCH, DECODE_LENGTH, HEAD, D_KV))

    return local_out, local_max, local_sum

  def is_partition_in_decode(self, seq_len):
    return self.config.ici_context_autoregressive_parallelism > 0 and seq_len == 1

  def apply_attention_dot(
      self,
      query: Array,
      key: Array | qwix.QArray,
      value: Array | qwix.QArray,
      decoder_segment_ids: Array | None,
      model_mode: str = MODEL_MODE_TRAIN,
      previous_chunk: Any = None,
      segment_positions: Array | None = None,
      bidirectional_mask: Any = None,
      sinks: Array | None = None,
      indexer_mask: Array | None = None,
      compressed_mask: Optional[Array] = None,
      record_max_logits: bool = False,
      decoder_segment_ids_kv: Optional[Array] = None,
      kv_cache_part: str | None = None,
      sequence_load_balanced: bool = False,
  ):
    """Apply Attention."""
    validate_compute_axis_order(self.compute_axis_order)
    # Casting qk_product and softmaxt computation for float32 for model stability.
    if self.float32_qk_product:
      query = query.astype(jnp.float32)
      # On a QArray, `.astype()` casts only `scale`, keeping `qvalue` quantized.
      key = key.astype(jnp.float32)

    # special sharding for decode
    q_seq_len = query.shape[1]
    if self.is_absorbed_mqa:
      prefill_q_sharding = (BATCH_ATTN, PREFILL_LENGTH, HEAD, None)
      decode_q_sharding = (DECODE_BATCH, DECODE_LENGTH, HEAD, None)
      prefill_kv_sharding = (BATCH_ATTN, PREFILL_LENGTH, None, None)
      decode_kv_sharding = (DECODE_BATCH, DECODE_LENGTH, None, None)
      weights_decode_shd = (KV_LENGTH, None, HEAD, None, None)
      weights_prefill_shd = (BATCH_ATTN, None, HEAD, PREFILL_LENGTH, KV_LENGTH)
    else:
      prefill_q_sharding = (BATCH_ATTN, PREFILL_LENGTH, HEAD, D_KV)
      decode_q_sharding = (DECODE_BATCH, DECODE_LENGTH, HEAD, D_KV)
      prefill_kv_sharding = prefill_q_sharding
      decode_kv_sharding = decode_q_sharding
      weights_decode_shd = (KV_LENGTH, HEAD, None, None, None)
      weights_prefill_shd = (BATCH_ATTN, HEAD, None, PREFILL_LENGTH, KV_LENGTH)
      if self.num_kv_heads == 1:
        # MQA: the single K/V head cannot be split across shards, so K/V stay replicated over the head
        # axis and the query heads are sharded through the group axis of the [b, n_kv, g, t, s] weights.
        prefill_kv_sharding = (BATCH_ATTN, PREFILL_LENGTH, None, D_KV)
        decode_kv_sharding = (DECODE_BATCH, DECODE_LENGTH, None, D_KV)
        weights_decode_shd = (KV_LENGTH, None, HEAD, None, None)
        weights_prefill_shd = (BATCH_ATTN, None, HEAD, PREFILL_LENGTH, KV_LENGTH)

    if self.is_partition_in_decode(q_seq_len):
      query = with_logical_constraint(query, decode_q_sharding)
      key = _constrain_kv(key, decode_kv_sharding)
      value = _constrain_kv(value, decode_kv_sharding)
    elif model_mode == MODEL_MODE_PREFILL:
      query = with_logical_constraint(query, prefill_q_sharding)
      key = _constrain_kv(key, prefill_kv_sharding)
      value = _constrain_kv(value, prefill_kv_sharding)

    attn_weights = self.qk_product(query, key, q_seq_len, model_mode)
    if self.is_partition_in_decode(q_seq_len):
      attn_weights = with_logical_constraint(attn_weights, weights_decode_shd)
    elif model_mode == MODEL_MODE_PREFILL:
      attn_weights = with_logical_constraint(attn_weights, weights_prefill_shd)

    if self.attn_logits_soft_cap:
      attn_weights = jnp.tanh(attn_weights / self.attn_logits_soft_cap)
      attn_weights = attn_weights * self.attn_logits_soft_cap

    # Casting softmaxt computation for float32 for model stability.
    if self.float32_logits:
      attn_weights = attn_weights.astype(jnp.float32)

    attn_mask = self.generate_attention_mask(
        query,
        key,
        decoder_segment_ids,
        model_mode,
        previous_chunk,
        bidirectional_mask,
        compressed_mask=compressed_mask,
        segment_positions=segment_positions,
        decoder_segment_ids_kv=decoder_segment_ids_kv,
        kv_cache_part=kv_cache_part,
        sequence_load_balanced=sequence_load_balanced,
    )

    if self.config.moba:
      if isinstance(key, qwix.QArray):
        raise NotImplementedError("MoBA is not supported with quantize_kvcache=True.")
      kv_seq_len = key.shape[1]
      # This logic for `next_pos` is duplicated from `generate_attention_mask`.
      # It determines the starting position of the query sequence.
      next_pos = 0
      if previous_chunk is not None:
        next_pos = previous_chunk.shape[1]
      elif model_mode == MODEL_MODE_AUTOREGRESSIVE and q_seq_len == 1:
        next_pos = kv_seq_len - 1
      q_positions = jnp.arange(next_pos, next_pos + q_seq_len)

      # The gate calculation in MoBA uses the unscaled query.
      # With scaled query, the gate values are scaled, but since the top-k selection
      # is scale-invariant, we can use the scaled query directly.
      moba_mask = self._generate_moba_mask(query, key, q_positions)
      attn_weights += moba_mask

    # Apply index mask, deepseek sparse attention
    # index mask contains 0.0 for kept tokens and large negative for masked tokens.
    if indexer_mask is not None:
      # indexer_mask: from [b, q_len, kv_len] to [b, 1, 1, q_len, kv_len]
      indexer_mask = indexer_mask[:, None, None, :, :]
      # attn_weights: [b, n_kv, n_q // n_kv, q_len, kv_len]
      attn_weights = apply_mask_to_logits(attn_weights, indexer_mask)

    # The mask is shared by every head ([b, 1, 1, t, s]), so its head axes are never sharded.
    if self.is_partition_in_decode(q_seq_len):
      attn_mask = with_logical_constraint(attn_mask, (KV_LENGTH, None, None, None, None))
    elif model_mode == MODEL_MODE_PREFILL:
      attn_mask = with_logical_constraint(attn_mask, (BATCH_ATTN, None, None, PREFILL_LENGTH, KV_LENGTH))
    if attn_mask is not None:
      attn_weights = apply_mask_to_logits(attn_weights, attn_mask)

    # We record max logits AFTER soft-capping and masking to match Flash/Splash attention behavior.
    if record_max_logits:
      # attn_weights shape: [b, n_kv, g, t, s]
      # Max over t (query len) and s (key len)
      # Result shape: [b, n_kv, g] -> reshape to [b, n_heads]
      # Note: Masked values are large negatives (DEFAULT_MASK_VALUE), so max() correctly ignores them.
      max_logits_per_group = jnp.max(attn_weights, axis=(-2, -1))
      b, n_kv, g = max_logits_per_group.shape
      max_logits = max_logits_per_group.reshape(b, n_kv * g)
      self.max_logits = nnx.Intermediate(max_logits)

    return self.compute_local_attention(attn_weights, value, q_seq_len, model_mode, sinks)

  def qk_product(
      self,
      query: Array,
      key: Array | qwix.QArray,
      q_seq_len: int,
      model_mode: str,
  ) -> Array:
    """Query-Key product.

    Args:
      query: Query projection, in shape of [b, t, n, d]
      key: Key projection in shape of [b, s, n_kv, d], possibly a quantized KV cache (qwix.QArray)

    Returns:
      results in shape [b, n_kv, n // n_kv, t, s].

    Annotations:
      b: batch size
      t: query length
      s: key / value length
      d: head / kv dimension
      n: number of query heads
      n_kv: number of kv heads, sometimes annotated as k
      n // n_kv: number of group for query, sometimes annotated with g
    """
    b, t, n, d = query.shape
    n_kv = key.shape[-2]
    assert n_kv == self.num_kv_heads and n % n_kv == 0
    if model_mode == MODEL_MODE_TRAIN or self.compute_axis_order == (
        0,
        1,
        2,
        3,
    ):
      query = jnp.reshape(query, (b, t, n_kv, n // n_kv, d))
      if self.reshape_q and q_seq_len == 1:
        query = jnp.broadcast_to(query, (b, 2, n_kv, n // n_kv, d))
      result = kv_einsum("btkgd,bskd->bkgts", query, key, self.config.matmul_precision)
    elif self.compute_axis_order == (0, 2, 1, 3):
      query = jnp.transpose(query, axes=self.compute_axis_order)
      key = jax.tree.map(lambda x: jnp.transpose(x, axes=self.compute_axis_order), key)
      query = jnp.reshape(query, (b, n_kv, n // n_kv, t, d))
      if self.reshape_q and q_seq_len == 1:
        query = jnp.broadcast_to(query, (b, n_kv, n // n_kv, 2, d))
      result = kv_einsum("bkgtd,bksd->bkgts", query, key, self.config.matmul_precision)
    else:
      raise NotImplementedError(self.compute_axis_order)
    return result

  def wv_product(
      self,
      attn_weights: Array,
      value: Array | qwix.QArray,
      model_mode: str,
  ) -> Array:
    """weighted value product.

    Args:
      attn_weights: Computed results of qk_einsum, in shape [b, n_kv, n // n_kv,
        t, s]
      value: Value projection, in shape of [b, s, n_kv, d], possibly a quantized KV cache (qwix.QArray)

    Returns:
      result in shape [b, t, n, d]

    Annotations:
      b: batch size
      t: query length
      s: key / value length
      d: head / kv dimension
      n: number of query heads
      n_kv: number of kv heads, sometimes annotated as k
      n // n_kv: number of group for query, sometimes annotated with g
    """

    if model_mode == MODEL_MODE_TRAIN or self.compute_axis_order == (
        0,
        1,
        2,
        3,
    ):
      out = kv_einsum("bkgts,bskd->btkgd", attn_weights, value, self.config.matmul_precision)
      b, t, n_kv, g, d = out.shape
      result = jnp.reshape(out, (b, t, n_kv * g, d))
    elif self.compute_axis_order == (0, 2, 1, 3):
      value = jax.tree.map(lambda x: jnp.transpose(x, axes=self.compute_axis_order), value)
      out = kv_einsum("bkgts,bksd->bkgtd", attn_weights, value, self.config.matmul_precision)
      b, n_kv, g, t, d = out.shape
      result = jnp.reshape(out, (b, n_kv * g, t, d))
      result = self.reverse_transepose(result, self.compute_axis_order)
    return result

  def reverse_transepose(self, transposed_array, transpose_axis_order):
    return jax.numpy.moveaxis(transposed_array, (0, 1, 2, 3), transpose_axis_order)

  def normalize_cudnn_attention(self, local_outs, local_stats):
    """Normalize across two cuDNN attentions

    Args:
        local_outs (list): List of outputs entries for each cudnn attention in
          shape [b, t, n, d].
        local_stats (list): List of logsumexp entries for each cudnn attention
          in shape [b, n, t].

    Returns:
        Array: Combined attention that has been normalized in shape [b, t, n,
        d].
    """
    # reshape stat to have shape [b, n, t, 1]
    stat0 = local_stats[0].reshape((*local_stats[0].shape, 1))
    stat1 = local_stats[1].reshape((*local_stats[1].shape, 1))
    global_stat = jnp.log(jnp.exp(stat0) + jnp.exp(stat1))
    # # transpose stat to have shape [b, t, n, 1] for elemenwise multiplication
    attn_out = local_outs[0].astype(jnp.float32) * jnp.exp(stat0 - global_stat).transpose((0, 2, 1, 3)) + local_outs[
        1
    ].astype(jnp.float32) * jnp.exp(stat1 - global_stat).transpose((0, 2, 1, 3))
    return attn_out.astype(local_stats[0].dtype)

  def normalize_attention(self, local_outs, local_maxes, local_sums):
    """Normalize across multiple localized attentions

    Args:
        local_outs (list): List of unnormalized outputs entries for each local
          attention
        local_maxes (list): List of max exponentials entries for each local
          attention
        local_sums (list): List of exponential sum entries for each local
          attention

    Returns:
        Array: Combined attention that has been normalized
    """
    # Based on https://github.com/google-research/google-research/blob/master/scaling_transformer_inference_efficiency/attention.py
    global_max = functools.reduce(jnp.maximum, local_maxes)
    global_sum = sum(
        (jnp.exp(local_max - global_max) * local_sum for (local_sum, local_max) in zip(local_sums, local_maxes))
    )

    attn_out = 0
    for local_max, local_out in zip(local_maxes, local_outs):
      local_normalizer = jnp.exp(local_max - global_max) / global_sum
      attn_out += local_normalizer * local_out
    return attn_out

  def __call__(
      self,
      query,
      key,
      value,
      decoder_segment_ids,
      inputs_positions,
      model_mode,
      cached_values=None,
      previous_chunk=None,
      bidirectional_mask=None,
      sinks=None,
      indexer_mask: Optional[Array] = None,
      compressed_mask: Optional[Array] = None,
      compressed_kv: Optional[Array] = None,
      slot: Optional[int] = None,
      record_max_logits: bool = False,
      decoder_segment_ids_kv: Optional[Array] = None,
      pad_kv_total: int = 0,
      compress_ratio: int = 0,
      sequence_load_balanced: bool = False,
  ):
    """Applies attention.

    `sequence_load_balanced=True` declares that the caller permuted query, key, value,
    `inputs_positions` and `decoder_segment_ids` into DUAL_CHUNK_SWAP order over the
    context axis (`attention_load_balance_context_size`) and will undo it on the output.
    It is valid only in training.
    """
    if sequence_load_balanced and model_mode != MODEL_MODE_TRAIN:
      raise ValueError("A load-balanced (DUAL_CHUNK_SWAP) token order is supported only in training.")
    if cached_values is None:
      prefill_kv_cache, ar_kv_cache = None, None
    else:
      prefill_kv_cache, ar_kv_cache = cached_values[0], cached_values[1]
    if model_mode != MODEL_MODE_TRAIN:
      assert prefill_kv_cache
      key, value, decoder_segment_ids = prefill_kv_cache
    pass_comp_to_prefill = (compressed_kv is not None) and (ar_kv_cache is None)
    k_prefill = key
    v_prefill = value
    if pass_comp_to_prefill:
      k_prefill = jnp.concatenate([k_prefill, compressed_kv], axis=1)
      v_prefill = jnp.concatenate([v_prefill, compressed_kv], axis=1)

    indexer_mask_prefill = None
    indexer_mask_ar = None
    if indexer_mask is not None:
      if pass_comp_to_prefill:
        # Pass the compressed KV blocks into the prefill/training attention
        # Forward full (L + C) mask for Compressed Attention
        indexer_mask_prefill = indexer_mask
      else:
        # Use prefill and autoregressive split
        prefill_len = key.shape[1]  # Use original key shape before concat
        indexer_mask_prefill = indexer_mask[:, :, :prefill_len]
        if ar_kv_cache is not None:
          indexer_mask_ar = indexer_mask[:, :, prefill_len:]

    (
        prefill_unnormalized_output,
        prefill_exponentials_max,
        prefill_exponentials_sum,
    ) = self.apply_attention(
        query=query,
        key=k_prefill,
        value=v_prefill,
        decoder_segment_ids=decoder_segment_ids,
        segment_positions=inputs_positions,
        lengths=None,
        model_mode=model_mode,
        use_ragged_attention=self.use_ragged_attention,
        previous_chunk=previous_chunk,
        bidirectional_mask=bidirectional_mask,
        sinks=sinks,
        indexer_mask=indexer_mask_prefill,
        compressed_mask=compressed_mask if pass_comp_to_prefill else None,
        record_max_logits=record_max_logits,
        decoder_segment_ids_kv=decoder_segment_ids_kv,
        pad_kv_total=pad_kv_total,
        compress_ratio=compress_ratio,
        kv_cache_part="prefill" if model_mode == MODEL_MODE_AUTOREGRESSIVE else None,
        sequence_load_balanced=sequence_load_balanced,
    )

    if ar_kv_cache is None:
      if prefill_exponentials_sum is not None:
        return prefill_unnormalized_output / prefill_exponentials_sum
      return prefill_unnormalized_output

    key_ar, value_ar, decoder_segment_ids_ar, lengths = ar_kv_cache

    if compressed_kv is not None:
      if isinstance(key_ar, qwix.QArray) or isinstance(value_ar, qwix.QArray):
        raise NotImplementedError("Compressed attention is not supported with quantize_kvcache=True.")
      key_ar = jnp.concatenate([key_ar, compressed_kv], axis=1)
      value_ar = jnp.concatenate([value_ar, compressed_kv], axis=1)

    ar_unnormalized_output, ar_exponentials_max, ar_exponentials_sum = self.apply_attention(
        query=query,
        key=key_ar,
        value=value_ar,
        decoder_segment_ids=decoder_segment_ids_ar,
        segment_positions=inputs_positions,
        lengths=lengths,
        model_mode=model_mode,
        use_ragged_attention=self.use_ragged_attention,
        bidirectional_mask=bidirectional_mask,
        indexer_mask=indexer_mask_ar,
        compressed_mask=compressed_mask,
        kv_cache_part="ar",
    )

    if ar_unnormalized_output is not None:
      unnormalized_outputs = [
          prefill_unnormalized_output,
          ar_unnormalized_output,
      ]
      exponentials_maxes = [prefill_exponentials_max, ar_exponentials_max]
      exponentials_sums = [prefill_exponentials_sum, ar_exponentials_sum]
      if prefill_exponentials_max is not None and prefill_exponentials_sum is None:
        prefill_stat = prefill_exponentials_max
        ar_stat = ar_exponentials_max
        stats = [prefill_stat, ar_stat]
        return self.normalize_cudnn_attention(unnormalized_outputs, stats)
      else:
        return self.normalize_attention(unnormalized_outputs, exponentials_maxes, exponentials_sums)
    else:
      return prefill_unnormalized_output / prefill_exponentials_sum


def _load_balanced_q_sequence(shape: tuple[int, int], cp_size: int):
  """Reorders query positions the same way as load-balanced input tokens."""
  arr = np.arange(shape[0], dtype=np.int32)
  return max_utils.reorder_mask_load_balancing(arr, cp_size, 0)


# pylint: disable=protected-access
class LoadBalancedCausalMask(splash_attention_mask._ComputableMask):
  """Lazy causal mask, prevents the model from attending to future tokens.

  Attributes:
    offset: Offset of q start wrt kv. A positive offset shifts the bottom
      triangle upward, a negative one shifts it downward. A negative offset
      makes the first 'offset' rows of the attention matrix all 0s which leads
      to undefined softmax.
  """

  offset: int
  shape: tuple[int, int]
  cp_size: int

  def __init__(
      self,
      shape: tuple[int, int],
      offset: int = 0,
      shard_count: int = 1,
      cp_size: int = 4,
  ):
    self.offset = offset

    def causal_mask_function(q_ids, kv_ids):
      if self.offset == 0:
        return q_ids >= kv_ids
      else:
        return q_ids + self.offset >= kv_ids

    mask_function = causal_mask_function

    super().__init__(
        shape=shape,
        mask_function=mask_function,
        shard_count=shard_count,
    )
    self.q_sequence = _load_balanced_q_sequence(shape, cp_size)

  def __eq__(self, other: object):
    if not isinstance(other, type(self)):
      return NotImplemented

    return self.shape == other.shape and self.offset == other.offset and np.array_equal(self.q_sequence, other.q_sequence)

  def __hash__(self):
    return hash(
        (
            type(self),
            self.shape,
            self.offset,
            self.q_sequence.tobytes() if self.q_sequence is not None else None,
        )
    )


class LoadBalancedLocalMask(splash_attention_mask.LocalMask):
  """Lazy local mask with load-balanced query positions."""

  def __init__(
      self,
      shape: tuple[int, int],
      window_size: tuple[int | None, int | None],
      offset: int,
      shard_count: int = 1,
      cp_size: int = -1,
  ):
    super().__init__(
        shape=shape,
        window_size=window_size,
        offset=offset,
        shard_count=shard_count,
    )
    # LocalMask uses shard_count for mask-shard validation. cp_size is the
    # context-parallel size used for the load-balanced query order.
    self.q_sequence = _load_balanced_q_sequence(shape, cp_size)


class LoadBalancedChunkedCausalMask(ChunkedCausalMask):
  """Lazy chunked mask with load-balanced query positions."""

  def __init__(
      self,
      shape: tuple[int, int],
      chunk_size: int,
      cp_size: int,
      shard_count: int = 1,
  ):
    super().__init__(
        shape=shape,
        chunk_size=chunk_size,
        shard_count=shard_count,
    )
    self.q_sequence = _load_balanced_q_sequence(shape, cp_size)


class LoadBalancedBlockCausalMask(BlockCausalMask):  # pylint: disable=abstract-method
  """Lazy block-causal mask with load-balanced query positions."""

  def __init__(
      self,
      shape: tuple[int, int],
      causal_block_size: int,
      cp_size: int,
      shard_count: int = 1,
  ):
    super().__init__(
        shape=shape,
        causal_block_size=causal_block_size,
        shard_count=shard_count,
    )
    self.q_sequence = _load_balanced_q_sequence(shape, cp_size)
