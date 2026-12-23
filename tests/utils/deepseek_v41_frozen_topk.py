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

"""FrozenTopK teacher-forced MoE and Indexer routing replay for DeepSeek-V4.1."""

from collections import OrderedDict
from collections.abc import Iterator, Mapping, Sequence
import contextlib
import json
import os
from pathlib import Path
from typing import Any
import weakref

from flax import nnx
from flax.linen import partitioning as nn_partitioning
import jax
import jax.numpy as jnp
import numpy as np

from maxtext.layers import attention_deepseek41
from maxtext.layers import moe
from maxtext.models import deepseek41

_FROZEN_TOPK_ATTR = "_frozen_topk_indices"
_FROZEN_INDEXER_TOPK_ATTR = "_frozen_indexer_topk"
_UINT16_MAX = int(np.iinfo(np.uint16).max)

FROZEN_TOPK_REQUIRED_ROUTING_KEYS: tuple[str, ...] = (
    "ref_topk_experts",
    "ref_indexer_layer_ids",
    "ref_indexer_topk",
)


def _resolve_mesh(model: Any, explicit_mesh: jax.sharding.Mesh | None = None) -> jax.sharding.Mesh | None:
  """Resolves a non-empty `jax.sharding.Mesh` from `explicit_mesh`, `model.mesh`, or `model.decoder.mesh`."""
  for candidate in (
      explicit_mesh,
      getattr(model, "mesh", None),
      getattr(getattr(model, "decoder", None), "mesh", None),
  ):
    if isinstance(candidate, jax.sharding.Mesh) and not getattr(candidate, "empty", False):
      return candidate
  return None


def _maybe_put_replicated(arr: jax.Array, model: Any, *, mesh: jax.sharding.Mesh | None = None) -> jax.Array:
  """Places `arr` on a fully replicated `NamedSharding(mesh, PartitionSpec())` when a non-empty mesh is present."""
  resolved_mesh = _resolve_mesh(model, mesh)
  if resolved_mesh is not None:
    sharding = getattr(arr, "sharding", None)
    if isinstance(sharding, jax.sharding.NamedSharding) and sharding.mesh == resolved_mesh:
      return arr
    return jax.device_put(arr, jax.sharding.NamedSharding(resolved_mesh, jax.sharding.PartitionSpec()))
  return arr


def validate_raw_ref_topk_experts(
    raw_experts: Any,
    *,
    sample_name: str,
    expected_seq_len: int | None = None,
) -> np.ndarray:
  """Validates a raw `[num_layers, seq_len, top_k]` integer `ref_topk_experts` array."""
  arr = np.asarray(raw_experts)
  if np.issubdtype(arr.dtype, np.bool_) or not np.issubdtype(arr.dtype, np.integer):
    raise ValueError(f"Sample {sample_name!r}: ref_topk_experts must have integer dtype, got dtype={arr.dtype}")
  if arr.ndim != 3:
    raise ValueError(
        f"Sample {sample_name!r}: ref_topk_experts must be 3D [num_layers, seq_len, top_k], got shape={arr.shape}"
    )
  if arr.shape[0] < 1 or arr.shape[1] < 1 or arr.shape[2] < 1:
    raise ValueError(
        f"Sample {sample_name!r}: ref_topk_experts must have strictly positive dimensions, got shape={arr.shape}"
    )
  if expected_seq_len is not None and int(arr.shape[1]) != int(expected_seq_len):
    raise ValueError(
        f"Sample {sample_name!r}: ref_topk_experts seq_len {arr.shape[1]} != tokens seq_len {int(expected_seq_len)}"
    )
  if bool(np.any(arr < 0)) or int(np.max(arr)) > _UINT16_MAX:
    raise ValueError(
        f"Sample {sample_name!r}: ref_topk_experts contains out-of-bounds uint16 values "
        f"[min={int(np.min(arr))}, max={int(np.max(arr))}]"
    )
  return arr.astype(np.uint16, copy=False)


def validate_raw_ref_indexer_routing(
    raw_layer_ids: Any,
    raw_indexer_topk: Any,
    *,
    sample_name: str,
    expected_seq_len: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
  """Validates `ref_indexer_layer_ids` and `ref_indexer_topk` routing arrays."""
  if raw_layer_ids is None or raw_indexer_topk is None:
    raise ValueError(f"Sample {sample_name!r}: both ref_indexer_layer_ids and ref_indexer_topk must be provided.")
  layer_ids_arr = np.asarray(raw_layer_ids)
  topk_arr = np.asarray(raw_indexer_topk)
  if np.issubdtype(layer_ids_arr.dtype, np.bool_) or not np.issubdtype(layer_ids_arr.dtype, np.integer):
    raise ValueError(f"Sample {sample_name!r}: ref_indexer_layer_ids must have integer dtype, got {layer_ids_arr.dtype}")
  if layer_ids_arr.ndim != 1 or layer_ids_arr.shape[0] < 1:
    raise ValueError(
        f"Sample {sample_name!r}: ref_indexer_layer_ids must be non-empty 1D [n_idx_layers], got {layer_ids_arr.shape}"
    )
  if bool(np.any(layer_ids_arr < 0)) or (layer_ids_arr.shape[0] > 1 and not bool(np.all(np.diff(layer_ids_arr) > 0))):
    raise ValueError(
        f"Sample {sample_name!r}: ref_indexer_layer_ids must be strictly increasing and >= 0, got {layer_ids_arr.tolist()}"
    )
  if np.issubdtype(topk_arr.dtype, np.bool_) or not np.issubdtype(topk_arr.dtype, np.integer):
    raise ValueError(f"Sample {sample_name!r}: ref_indexer_topk must have integer dtype, got {topk_arr.dtype}")
  if topk_arr.ndim != 3 or topk_arr.shape[0] != layer_ids_arr.shape[0] or topk_arr.shape[1] < 1 or topk_arr.shape[2] < 1:
    raise ValueError(
        f"Sample {sample_name!r}: ref_indexer_topk must be 3D [n_idx_layers={layer_ids_arr.shape[0]}, seq_len, index_topk], "
        f"got shape={topk_arr.shape}"
    )
  if expected_seq_len is not None and int(topk_arr.shape[1]) != int(expected_seq_len):
    raise ValueError(
        f"Sample {sample_name!r}: ref_indexer_topk seq_len {topk_arr.shape[1]} != tokens seq_len {int(expected_seq_len)}"
    )
  if bool(np.any(topk_arr < -1)):
    raise ValueError(
        f"Sample {sample_name!r}: ref_indexer_topk contains invalid index < -1 (min={int(np.min(topk_arr))})"
    )
  return layer_ids_arr.astype(np.int32, copy=False), topk_arr.astype(np.int32, copy=False)


def prepare_padded_ref_topk_experts(
    raw_experts: Any,
    *,
    sample_name: str,
    num_layers: int,
    seq_len: int,
    padded_seq_len: int,
    batch_size: int,
    top_k: int,
    num_experts: int,
    moe_layer_ids: Sequence[int],
) -> np.ndarray:
  """Validates `ref_topk_experts` against model config and pads to `[num_layers, B, S_pad, top_k]`."""
  arr = validate_raw_ref_topk_experts(raw_experts, sample_name=sample_name, expected_seq_len=seq_len)
  expected_shape = (int(num_layers), int(seq_len), int(top_k))
  if arr.shape != expected_shape:
    raise ValueError(f"Sample {sample_name!r}: ref_topk_experts shape {arr.shape} != expected {expected_shape}")
  if int(top_k) > int(num_experts):
    raise ValueError(f"Sample {sample_name!r}: top_k={top_k} exceeds num_experts={num_experts}")
  if int(padded_seq_len) < int(seq_len):
    raise ValueError(f"Sample {sample_name!r}: padded_seq_len={padded_seq_len} < seq_len={seq_len}")
  if int(batch_size) < 1:
    raise ValueError(f"Sample {sample_name!r}: batch_size must be >= 1, got {batch_size}")
  if bool(np.any(arr >= int(num_experts))):
    raise ValueError(
        f"Sample {sample_name!r}: ref_topk_experts max index {int(np.max(arr))} >= num_experts={num_experts}"
    )
  if int(top_k) > 1:
    for layer_id in moe_layer_ids:
      sorted_layer = np.sort(arr[int(layer_id)], axis=-1)
      if not bool(np.all(np.diff(sorted_layer, axis=-1) > 0)):
        raise ValueError(
            f"Sample {sample_name!r}: ref_topk_experts has duplicate expert indices within top_k at MoE layer {layer_id}"
        )

  padded_1b = np.empty((int(num_layers), int(padded_seq_len), int(top_k)), dtype=np.int32)
  padded_1b[:, : int(seq_len), :] = arr.astype(np.int32)
  if int(padded_seq_len) > int(seq_len):
    padded_1b[:, int(seq_len) :, :] = np.arange(int(top_k), dtype=np.int32)[None, None, :]
  return np.broadcast_to(
      padded_1b[:, None, :, :],
      (int(num_layers), int(batch_size), int(padded_seq_len), int(top_k)),
  ).copy()


def _normalize_ref_indexer_topk_slice(
    layer_slice: np.ndarray,
    seq_len: int,
    *,
    layer_id: int | None = None,
) -> np.ndarray:
  """Subtracts `seq_len` offset from compressed KV indices, rejecting `[0, seq_len)` or empty layers."""
  arr = np.asarray(layer_slice, dtype=np.int32).copy()
  s_len = int(seq_len)
  if s_len <= 0:
    return arr
  if arr.ndim == 3:
    for l_idx in range(int(arr.shape[0])):
      sub = arr[l_idx]
      valid = sub >= 0
      bad_count = int(np.sum(valid & (sub < s_len)))
      if bad_count > 0:
        raise ValueError(
            f"Expected reference offset form (>= seq_len={s_len}) in ref_indexer_topk at layer {l_idx}, "
            f"but found count={bad_count} valid entries < {s_len}"
        )
      if not bool(np.any(valid)):
        raise ValueError(
            f"Expected valid entries (>= 0) in ref_indexer_topk at layer {l_idx}, but found count=0 valid entries"
        )
    arr[arr >= 0] -= s_len
    return arr

  layer_label = 0 if layer_id is None else int(layer_id)
  valid = arr >= 0
  bad_count = int(np.sum(valid & (arr < s_len)))
  if bad_count > 0:
    raise ValueError(
        f"Expected reference offset form (>= seq_len={s_len}) in ref_indexer_topk at layer {layer_label}, "
        f"but found count={bad_count} valid entries < {s_len}"
    )
  if not bool(np.any(valid)):
    raise ValueError(
        f"Expected valid entries (>= 0) in ref_indexer_topk at layer {layer_label}, but found count=0 valid entries"
    )
  arr[valid] -= s_len
  return arr


def prepare_padded_ref_indexer_topk(
    raw_indexer_topk: Any,
    raw_indexer_layer_ids: Any,
    *,
    sample_name: str,
    seq_len: int,
    padded_seq_len: int,
    batch_size: int,
    expected_layer_ids: Sequence[int] | None = None,
    index_topk: int | None = None,
) -> dict[int, np.ndarray]:
  """Validates `ref_indexer_topk` and pads along sequence/batch axes to `dict[layer_id, int32 [B, S_pad, index_topk]]`."""
  layer_ids, topk_arr = validate_raw_ref_indexer_routing(
      raw_indexer_layer_ids,
      raw_indexer_topk,
      sample_name=sample_name,
      expected_seq_len=seq_len,
  )
  if int(padded_seq_len) < int(seq_len):
    raise ValueError(f"Sample {sample_name!r}: padded_seq_len={padded_seq_len} < seq_len={seq_len}")
  if int(batch_size) < 1:
    raise ValueError(f"Sample {sample_name!r}: batch_size must be >= 1, got {batch_size}")
  if expected_layer_ids is not None:
    got_ids = [int(x) for x in layer_ids.tolist()]
    want_ids = [int(x) for x in expected_layer_ids]
    if got_ids != want_ids:
      raise ValueError(
          f"Sample {sample_name!r}: ref_indexer_layer_ids {got_ids} != model ds41_index_source_layers {want_ids}"
      )
  if index_topk is not None and int(topk_arr.shape[2]) != int(index_topk):
    raise ValueError(
        f"Sample {sample_name!r}: ref_indexer_topk trailing axis {topk_arr.shape[2]} "
        f"!= expected index_topk={int(index_topk)}"
    )

  k_dim = int(topk_arr.shape[2])
  out: dict[int, np.ndarray] = {}
  for idx_i, layer_id_raw in enumerate(layer_ids.tolist()):
    layer_id = int(layer_id_raw)
    layer_slice = _normalize_ref_indexer_topk_slice(topk_arr[idx_i], int(seq_len), layer_id=layer_id)
    for pos in range(int(seq_len)):
      row = layer_slice[pos]
      valid_vals = row[row >= 0]
      if valid_vals.size > 1 and np.unique(valid_vals).size != valid_vals.size:
        raise ValueError(
            f"Sample {sample_name!r}: ref_indexer_topk has duplicate compressed indices at layer={layer_id}, pos={pos}"
        )
    padded_1b = np.full((int(padded_seq_len), k_dim), -1, dtype=np.int32)
    padded_1b[: int(seq_len), :] = layer_slice.astype(np.int32, copy=False)
    out[layer_id] = np.broadcast_to(
        padded_1b[None, :, :],
        (int(batch_size), int(padded_seq_len), k_dim),
    ).copy()
  return out


def _collect_decoder_moe_and_indexer_targets(
    decoder: Any,
    config: Any,
) -> tuple[
    list[tuple[int, moe.RoutedMoE]],
    list[tuple[Any, int, moe.RoutedMoE]],
    list[int],
    list[tuple[int, attention_deepseek41.DeepSeek41Indexer]],
    list[tuple[Any, int, attention_deepseek41.DeepSeek41Indexer]],
    list[int],
]:
  """Collects unscanned or scanned `RoutedMoE` and `DeepSeek41Indexer` module targets on `model.decoder`."""
  num_layers = int(config.num_decoder_layers)
  unscanned_moe: list[tuple[int, moe.RoutedMoE]] = []
  scanned_moe: list[tuple[Any, int, moe.RoutedMoE]] = []
  moe_layer_ids: list[int] = []

  unscanned_idx: list[tuple[int, attention_deepseek41.DeepSeek41Indexer]] = []
  scanned_idx: list[tuple[Any, int, attention_deepseek41.DeepSeek41Indexer]] = []
  indexer_layer_ids: list[int] = []

  if bool(config.scan_layers):
    segments = deepseek41.build_segments(config)
    for seg_idx, segment in enumerate(segments):
      stack = getattr(decoder, f"segments_{seg_idx}")
      for sub_idx in range(segment.block_size):
        sub_layer = getattr(stack, f"layers_{sub_idx}")
        if hasattr(sub_layer, "mlp") and hasattr(sub_layer.mlp, "MoeBlock_0"):
          moe_block = sub_layer.mlp.MoeBlock_0
          scanned_moe.append((segment, sub_idx, moe_block))
          for rep_idx in range(segment.repeats):
            moe_layer_ids.append(int(segment.groups[rep_idx][sub_idx]))
        if hasattr(sub_layer, "self_attention") and getattr(sub_layer.self_attention, "indexer", None) is not None:
          idx_mod = sub_layer.self_attention.indexer
          scanned_idx.append((segment, sub_idx, idx_mod))
          for rep_idx in range(segment.repeats):
            indexer_layer_ids.append(int(segment.groups[rep_idx][sub_idx]))
  else:
    for layer_idx in range(num_layers):
      layer = getattr(decoder, f"layers_{layer_idx}")
      if hasattr(layer, "mlp") and hasattr(layer.mlp, "MoeBlock_0"):
        moe_block = layer.mlp.MoeBlock_0
        unscanned_moe.append((layer_idx, moe_block))
        moe_layer_ids.append(layer_idx)
      if hasattr(layer, "self_attention") and getattr(layer.self_attention, "indexer", None) is not None:
        idx_mod = layer.self_attention.indexer
        unscanned_idx.append((layer_idx, idx_mod))
        indexer_layer_ids.append(layer_idx)

  return unscanned_moe, scanned_moe, moe_layer_ids, unscanned_idx, scanned_idx, indexer_layer_ids


def _compute_indexer_scores_and_reachability(
    self_idx: attention_deepseek41.DeepSeek41Indexer,
    x: jax.Array,
    qr: jax.Array,
    positions: jax.Array,
    shared: dict[str, Any],
    *,
    decoder_segment_ids: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array, int, dict[str, Any]]:
  """Runs the score, causal reachability, and candidate-block prefix of `DeepSeek41Indexer.__call__`."""
  updates: dict[str, Any] = {}
  index_k = shared["index_k"]
  num_compressed = int(index_k.shape[1])
  q = self_idx.wq_b(attention_deepseek41.deepseek41_quant.fp8_qdq(qr) if self_idx.act_quant else qr)
  q = self_idx.rotary_emb(q, positions, unsqueeze_dim=-2)
  if self_idx.act_quant:
    q = attention_deepseek41.deepseek41_quant.fp4_qdq(q)
  weights = self_idx.weights_proj(x).astype(jnp.float32) * (self_idx.head_dim**-0.5 * self_idx.n_heads**-0.5)
  scores = jnp.einsum(
      "bshd,btd->bsht",
      q.astype(jnp.float32),
      index_k.astype(jnp.float32),
      precision=jax.lax.Precision.HIGHEST,
  )
  scores = jnp.sum(jax.nn.relu(scores) * weights[..., None], axis=2)

  ratio = self_idx.compress_ratio
  if decoder_segment_ids is None:
    compress_lens = attention_deepseek41.compressed_visible_len(positions, ratio)
    reachable = jnp.arange(num_compressed)[None, None, :] < compress_lens[..., None]
  else:
    block_start_seg = decoder_segment_ids[:, : num_compressed * ratio : ratio]
    block_end_seg = decoder_segment_ids[:, ratio - 1 : num_compressed * ratio : ratio]
    block_end_pos = positions[:, ratio - 1 : num_compressed * ratio : ratio]
    reachable = (
        (block_start_seg[:, None, :] == decoder_segment_ids[:, :, None])
        & (block_end_seg[:, None, :] == decoder_segment_ids[:, :, None])
        & (decoder_segment_ids[:, :, None] != 0)
        & (block_end_pos[:, None, :] <= positions[:, :, None])
    )
    compress_lens = jnp.max(
        jnp.where(reachable, jnp.arange(num_compressed)[None, None, :] + 1, 0),
        axis=-1,
        initial=0,
    )
  scores = jnp.where(reachable, scores, -jnp.inf)

  if self_idx.is_candidate_source:
    updates["candidates"] = attention_deepseek41.select_candidate_blocks(
        scores, compress_lens, self_idx.config.ds41_candidate_topk_blocks, self_idx.config.ds41_candidate_block_size
    )
  elif self_idx.uses_candidates:
    scores = jnp.where(shared["candidates"], scores, -jnp.inf)

  return scores, reachable, compress_lens, num_compressed, updates


def _make_frozen_routing_hooks(
    orig_deepseek_routing: Any,
    orig_indexer_call: Any,
) -> tuple[Any, Any]:
  """Builds MoE and Indexer monkey-patch wrappers for frozen top-k override."""

  def _frozen_deepseek_routing(
      self_moe: moe.RoutedMoE,
      gate_logits: jax.Array,
      pre_bias_logits: jax.Array,
  ) -> tuple[jax.Array, jax.Array]:
    has_frozen = hasattr(self_moe, _FROZEN_TOPK_ATTR) and getattr(self_moe, _FROZEN_TOPK_ATTR) is not None
    if not has_frozen:
      return orig_deepseek_routing(self_moe, gate_logits, pre_bias_logits)
    frozen_var = getattr(self_moe, _FROZEN_TOPK_ATTR)
    top_k_indices = jnp.asarray(frozen_var[...], dtype=jnp.int32)
    expected_idx_shape = pre_bias_logits.shape[:-1] + (self_moe.num_experts_per_tok,)
    if top_k_indices.shape != expected_idx_shape:
      raise ValueError(f"FrozenTopK indices shape {top_k_indices.shape} != expected {expected_idx_shape}")
    if top_k_indices.ndim == 3:
      top_k_indices = self_moe._maybe_shard_with_logical(  # pylint: disable=protected-access
          top_k_indices,
          ("activation_batch_moe", "activation_length_moe", None),
      )
    tag_routing_fn = moe.routing_tag_fn(self_moe.config)
    if tag_routing_fn is not None:
      top_k_indices = tag_routing_fn(top_k_indices)
    use_dense_vjp = bool(self_moe.config.router_topk_matmul_vjp)
    if use_dense_vjp:
      top_k_weights = moe.take_along_last_axis_dense_vjp(pre_bias_logits, top_k_indices, pre_bias_logits.shape[-1])
    else:
      top_k_weights = jnp.take_along_axis(pre_bias_logits, top_k_indices, axis=-1)
    return top_k_weights, top_k_indices

  def _frozen_indexer_call(  # pylint: disable=too-many-positional-arguments
      self_idx: attention_deepseek41.DeepSeek41Indexer,
      x: jax.Array,
      qr: jax.Array,
      positions: jax.Array,
      shared: dict[str, Any],
      decoder_segment_ids: jax.Array | None = None,
  ) -> tuple[jax.Array, dict[str, Any]]:
    has_frozen = hasattr(self_idx, _FROZEN_INDEXER_TOPK_ATTR) and getattr(self_idx, _FROZEN_INDEXER_TOPK_ATTR) is not None
    if not has_frozen:
      return orig_indexer_call(self_idx, x, qr, positions, shared, decoder_segment_ids=decoder_segment_ids)
    _, reachable, compress_lens, num_compressed, updates = _compute_indexer_scores_and_reachability(
        self_idx, x, qr, positions, shared, decoder_segment_ids=decoder_segment_ids
    )
    k = min(int(self_idx.index_topk), num_compressed)
    frozen_var = getattr(self_idx, _FROZEN_INDEXER_TOPK_ATTR)
    ref_idx = jnp.asarray(frozen_var[...], dtype=jnp.int32)[..., :k]
    expected_idx_shape = (x.shape[0], x.shape[1], k)
    if ref_idx.shape != expected_idx_shape:
      raise ValueError(f"FrozenTopK indexer shape {ref_idx.shape} != expected {expected_idx_shape}")
    valid_ref = (ref_idx >= 0) & (ref_idx < num_compressed)
    safe_idx = jnp.where(valid_ref, ref_idx, 0)
    keep = valid_ref & (
        safe_idx < compress_lens[..., None]
        if decoder_segment_ids is None
        else jnp.take_along_axis(reachable, safe_idx, axis=-1)
    )
    return attention_deepseek41._scatter_bool(safe_idx, keep, num_compressed), updates  # pylint: disable=protected-access

  return _frozen_deepseek_routing, _frozen_indexer_call


@contextlib.contextmanager
def frozen_topk_routing_context(
    model: Any,
    config: Any,
    raw_experts: Any,
    *,
    sample_name: str,
    seq_len: int,
    batch_size: int,
    padded_seq_len: int,
    raw_indexer_topk: Any | None = None,
    raw_indexer_layer_ids: Any | None = None,
    mesh: jax.sharding.Mesh | None = None,
) -> Iterator[int]:
  """Temporarily attaches teacher-forced `ref_topk_experts` and optional `ref_indexer_topk` onto `model.decoder`."""
  if (raw_indexer_topk is None) != (raw_indexer_layer_ids is None):
    raise ValueError(
        f"Sample {sample_name!r}: raw_indexer_topk and raw_indexer_layer_ids must both be provided or both be None."
    )

  decoder = model.decoder
  num_layers = int(config.num_decoder_layers)
  top_k = int(config.num_experts_per_tok)
  num_experts = int(config.num_experts)

  (
      unscanned_targets,
      scanned_targets,
      moe_layer_ids,
      unscanned_idx_targets,
      scanned_idx_targets,
      indexer_layer_ids,
  ) = _collect_decoder_moe_and_indexer_targets(decoder, config)

  if not moe_layer_ids:
    raise RuntimeError(f"Sample {sample_name!r}: FrozenTopK found zero RoutedMoE (MoeBlock_0) modules on model.decoder")

  padded_indices = prepare_padded_ref_topk_experts(
      raw_experts,
      sample_name=sample_name,
      num_layers=num_layers,
      seq_len=seq_len,
      padded_seq_len=padded_seq_len,
      batch_size=batch_size,
      top_k=top_k,
      num_experts=num_experts,
      moe_layer_ids=sorted(moe_layer_ids),
  )

  padded_indexer_map: dict[int, np.ndarray] | None = None
  if raw_indexer_topk is not None and raw_indexer_layer_ids is not None:
    if not indexer_layer_ids:
      raise RuntimeError(
          f"Sample {sample_name!r}: FrozenTopK received raw_indexer_topk but found zero DeepSeek41Indexer modules."
      )
    padded_indexer_map = prepare_padded_ref_indexer_topk(
        raw_indexer_topk,
        raw_indexer_layer_ids,
        sample_name=sample_name,
        seq_len=seq_len,
        padded_seq_len=padded_seq_len,
        batch_size=batch_size,
        expected_layer_ids=sorted(indexer_layer_ids),
        index_topk=int(config.indexer_topk),
    )

  patched_blocks: list[moe.RoutedMoE] = []
  patched_indexers: list[attention_deepseek41.DeepSeek41Indexer] = []
  orig_deepseek_routing = moe.RoutedMoE.deepseek_routing
  orig_indexer_call = attention_deepseek41.DeepSeek41Indexer.__call__
  _frozen_deepseek_routing, _frozen_indexer_call = _make_frozen_routing_hooks(orig_deepseek_routing, orig_indexer_call)

  try:
    if bool(config.scan_layers):
      for segment, sub_idx, moe_block in scanned_targets:
        stacked = np.stack(
            [padded_indices[int(segment.groups[r][sub_idx])] for r in range(segment.repeats)],
            axis=0,
        )
        init_moe = _maybe_put_replicated(jnp.asarray(stacked, dtype=jnp.int32), model, mesh=mesh)
        setattr(moe_block, _FROZEN_TOPK_ATTR, nnx.Variable(init_moe))
        patched_blocks.append(moe_block)
      if padded_indexer_map is not None:
        for segment, sub_idx, idx_mod in scanned_idx_targets:
          stacked_idx = np.stack(
              [padded_indexer_map[int(segment.groups[r][sub_idx])] for r in range(segment.repeats)],
              axis=0,
          )
          init_idx = _maybe_put_replicated(jnp.asarray(stacked_idx, dtype=jnp.int32), model, mesh=mesh)
          setattr(idx_mod, _FROZEN_INDEXER_TOPK_ATTR, nnx.Variable(init_idx))
          patched_indexers.append(idx_mod)
    else:
      for layer_idx, moe_block in unscanned_targets:
        init_moe = _maybe_put_replicated(jnp.asarray(padded_indices[layer_idx], dtype=jnp.int32), model, mesh=mesh)
        setattr(moe_block, _FROZEN_TOPK_ATTR, nnx.Variable(init_moe))
        patched_blocks.append(moe_block)
      if padded_indexer_map is not None:
        for layer_idx, idx_mod in unscanned_idx_targets:
          init_idx = _maybe_put_replicated(jnp.asarray(padded_indexer_map[layer_idx], dtype=jnp.int32), model, mesh=mesh)
          setattr(idx_mod, _FROZEN_INDEXER_TOPK_ATTR, nnx.Variable(init_idx))
          patched_indexers.append(idx_mod)

    moe.RoutedMoE.deepseek_routing = _frozen_deepseek_routing  # type: ignore[method-assign]
    if padded_indexer_map is not None:
      attention_deepseek41.DeepSeek41Indexer.__call__ = _frozen_indexer_call  # type: ignore[method-assign]
    yield len(moe_layer_ids)
  finally:
    moe.RoutedMoE.deepseek_routing = orig_deepseek_routing  # type: ignore[method-assign]
    attention_deepseek41.DeepSeek41Indexer.__call__ = orig_indexer_call  # type: ignore[method-assign]
    for moe_block in patched_blocks:
      if hasattr(moe_block, _FROZEN_TOPK_ATTR):
        delattr(moe_block, _FROZEN_TOPK_ATTR)
    for idx_mod in patched_indexers:
      if hasattr(idx_mod, _FROZEN_INDEXER_TOPK_ATTR):
        delattr(idx_mod, _FROZEN_INDEXER_TOPK_ATTR)


_MAX_STEP_CACHE_ENTRIES_PER_MESH = 32
_FROZEN_TOPK_STEP_CACHE: weakref.WeakKeyDictionary[Any, weakref.WeakKeyDictionary[Any, OrderedDict[Any, Any]]] = (
    weakref.WeakKeyDictionary()
)


def clear_frozen_topk_step_caches() -> None:
  """Clears memoized JIT step caches for testing and benchmarking."""
  _FROZEN_TOPK_STEP_CACHE.clear()


def _safe_graphdef_key(gdef: Any) -> Any:
  """Returns a hashable cache key representation for a Flax NNX GraphDef."""
  try:
    hash(gdef)
    return gdef
  except TypeError:
    pass

  def _make_hashable(val: Any) -> Any:
    if isinstance(val, (list, tuple)):
      return tuple(_make_hashable(x) for x in val)
    if hasattr(val, "value"):
      return ("Static", _make_hashable(val.value))
    try:
      hash(val)
      return val
    except TypeError:
      return str(val)

  node_types = tuple(type(n).__name__ for n in gdef.nodes)
  attr_keys = tuple(
      (k, type(v).__name__, _make_hashable(v.value) if hasattr(v, "value") else str(v)) for k, v in gdef.attributes
  )
  return (gdef.num_leaves, len(gdef.nodes), node_types, hash(attr_keys))


def _freeze_hashable(obj: Any) -> Any:
  """Recursively converts unhashable containers (lists, dicts, sets) into hashable equivalents."""
  if isinstance(obj, (list, tuple)):
    return tuple(_freeze_hashable(x) for x in obj)
  if isinstance(obj, dict):
    return tuple(sorted((k, _freeze_hashable(v)) for k, v in obj.items()))
  if isinstance(obj, (set, frozenset)):
    return frozenset(_freeze_hashable(x) for x in obj)
  return obj


# Exclude MoEBiasVar alongside Param/RngState/Intermediate so unconstrained @jax.jit outputs never
# overwrite gate/bias or gate/bias_vl shardings (e.g. PartitionSpec(None, None) -> PartitionSpec()).
_TRACE_EXCLUDED_STATE_FILTERS = (nnx.Param, moe.MoEBiasVar, nnx.RngState, nnx.Intermediate)


def _filter_captured_non_params(updated_non_params: nnx.State) -> nnx.State:
  """Retains only mutable non-param/non-bias buffers when writing JIT state back to `model`."""
  return nnx.filter_state(
      updated_non_params,
      nnx.All(*(nnx.Not(state_filter) for state_filter in _TRACE_EXCLUDED_STATE_FILTERS)),
  )


def _get_or_create_routing_step_fn(
    cache: weakref.WeakKeyDictionary[Any, weakref.WeakKeyDictionary[Any, OrderedDict[Any, Any]]],
    model: Any,
    mesh: jax.sharding.Mesh,
    logical_axis_rules: Sequence[tuple[str, Any]] | None,
    graphdef: Any,
) -> Any:
  """Gets or creates a weakref-keyed, bounded @jax.jit step function for frozen top-k replay."""
  rules_key = _freeze_hashable(logical_axis_rules) if logical_axis_rules is not None else ()
  sub_key = (rules_key, _safe_graphdef_key(graphdef))
  rules_for_axis = logical_axis_rules if logical_axis_rules is not None else ()
  per_mesh = cache.get(model)
  if per_mesh is None:
    per_mesh = weakref.WeakKeyDictionary()
    cache[model] = per_mesh
  entry_cache = per_mesh.get(mesh)
  if entry_cache is None:
    entry_cache = OrderedDict()
    per_mesh[mesh] = entry_cache
  if sub_key in entry_cache:
    entry_cache.move_to_end(sub_key)
    return entry_cache[sub_key]

  mesh_ref = weakref.ref(mesh)

  @jax.jit
  def _step_fn(step_state: Any, step_inputs: tuple[Any, Any, Any, Any, Any]) -> tuple[jax.Array, nnx.State]:
    step_ids, step_pos, step_seg, step_imgs, step_masks = step_inputs
    live_mesh = mesh_ref()
    if live_mesh is None:
      raise RuntimeError("Cached routing step invoked after its jax.sharding.Mesh was garbage collected.")
    with live_mesh, nn_partitioning.axis_rules(rules_for_axis):
      merged_model = nnx.merge(graphdef, step_state)
      logits = merged_model(
          decoder_input_tokens=step_ids,
          decoder_positions=step_pos,
          decoder_segment_ids=step_seg,
          encoder_images=step_imgs,
          encoder_image_masks=step_masks,
          enable_dropout=False,
      )
      _, _, captured_non_params = nnx.split(merged_model, _TRACE_EXCLUDED_STATE_FILTERS, ...)
      return logits, captured_non_params

  entry_cache[sub_key] = _step_fn
  while len(entry_cache) > _MAX_STEP_CACHE_ENTRIES_PER_MESH:
    entry_cache.popitem(last=False)
  return _step_fn


def get_frozen_topk_step_fn(
    model: Any,
    mesh: jax.sharding.Mesh,
    logical_axis_rules: Sequence[tuple[str, Any]] | None,
    graphdef: Any,
) -> Any:
  """Gets or creates the memoized @jax.jit step function for frozen top-k forward."""
  return _get_or_create_routing_step_fn(_FROZEN_TOPK_STEP_CACHE, model, mesh, logical_axis_rules, graphdef)


def run_frozen_topk_forward_nnx(
    model: Any,
    config: Any,
    mesh: jax.sharding.Mesh,
    raw_experts: Any,
    *,
    sample_name: str,
    ids: Any,
    decoder_positions: Any,
    decoder_segment_ids: Any,
    images: Any,
    image_masks: Any,
    seq_len: int,
    raw_indexer_topk: Any | None = None,
    raw_indexer_layer_ids: Any | None = None,
) -> jax.Array:
  """Runs a `jax.jit`-compiled teacher-forced `FrozenTopK` forward pass on an NNX model."""
  ids_arr = jnp.asarray(ids, dtype=jnp.int32)
  pos_arr = jnp.asarray(decoder_positions, dtype=jnp.int32)
  seg_arr = jnp.asarray(decoder_segment_ids, dtype=jnp.int32)
  imgs_arr = jnp.asarray(images, dtype=jnp.float32) if images is not None else None
  masks_arr = jnp.asarray(image_masks, dtype=jnp.int32) if image_masks is not None else None
  batch_size = int(ids_arr.shape[0])
  padded_seq_len = int(ids_arr.shape[1])

  with frozen_topk_routing_context(
      model,
      config,
      raw_experts,
      sample_name=sample_name,
      seq_len=int(seq_len),
      batch_size=batch_size,
      padded_seq_len=padded_seq_len,
      raw_indexer_topk=raw_indexer_topk,
      raw_indexer_layer_ids=raw_indexer_layer_ids,
      mesh=mesh,
  ):
    diag_graphdef, diag_state = nnx.split(model)
    diag_eval_step = get_frozen_topk_step_fn(model, mesh, config.logical_axis_rules, diag_graphdef)
    step_args = (ids_arr, pos_arr, seg_arr, imgs_arr, masks_arr)
    run_logits, updated_non_params = diag_eval_step(diag_state, step_args)
    clean_non_params = _filter_captured_non_params(updated_non_params)
    nnx.update(model, clean_non_params)
    return run_logits


def is_mm_v3_golden_path(path_str: str | os.PathLike[str] | None) -> bool:
  """Returns True when `path_str` points to an `mm_v3` golden file or directory."""
  if not path_str:
    return False
  p = Path(str(path_str))
  if "mm_v3" in p.parts:
    return True
  cand_manifests: list[Path] = []
  if p.is_dir():
    cand_manifests.append(p / "manifest.json")
    npz_files = sorted(p.glob("*.npz"))
    if npz_files:
      cand_manifests.append(npz_files[0].resolve().parent / "manifest.json")
  else:
    cand_manifests.append(p.parent / "manifest.json")
    if p.exists():
      cand_manifests.append(p.resolve().parent / "manifest.json")
  for mpath in cand_manifests:
    if mpath.is_file():
      with contextlib.suppress(OSError, ValueError, TypeError):
        with open(mpath, "r", encoding="utf-8") as f:
          mdata = json.load(f)
        if isinstance(mdata, Mapping) and (
            mdata.get("golden_version") == "mm_v3" or mdata.get("schema_version") == "ds41_mm_golden_v3"
        ):
          return True
  return False


def has_frozen_topk_routing_fields(golden_data_point: Mapping[str, Any]) -> bool:
  """Returns True when `golden_data_point` carries all FrozenTopK MoE & Indexer routing arrays."""
  return all(k in golden_data_point and golden_data_point[k] is not None for k in FROZEN_TOPK_REQUIRED_ROUTING_KEYS)


def any_frozen_topk_extra(golden_data_point: Mapping[str, Any]) -> bool:
  """Returns True when `golden_data_point` carries any FrozenTopK indexer routing field."""
  return any(k in golden_data_point and golden_data_point[k] is not None for k in FROZEN_TOPK_REQUIRED_ROUTING_KEYS[1:])


def extract_and_validate_frozen_topk_fields(
    raw_source: Mapping[str, Any],
    *,
    sample_name: str,
    expected_seq_len: int,
    is_multimodal: bool,
    require_frozen_topk: bool = False,
) -> dict[str, Any]:
  """Extracts and validates `ref_topk_experts` and FrozenTopK indexer routing fields from an `.npz` or dict record."""
  out: dict[str, Any] = {}
  has_moe_topk = "ref_topk_experts" in raw_source and raw_source["ref_topk_experts"] is not None
  has_idx_ids = "ref_indexer_layer_ids" in raw_source and raw_source["ref_indexer_layer_ids"] is not None
  has_idx_topk = "ref_indexer_topk" in raw_source and raw_source["ref_indexer_topk"] is not None
  any_extra = has_idx_ids or has_idx_topk

  if has_moe_topk:
    out["ref_topk_experts"] = validate_raw_ref_topk_experts(
        raw_source["ref_topk_experts"],
        sample_name=sample_name,
        expected_seq_len=int(expected_seq_len),
    )

  if is_multimodal and (require_frozen_topk or any_extra):
    if not has_moe_topk:
      raise ValueError(
          f"Sample {sample_name!r}: FrozenTopK multimodal golden requires ref_topk_experts; missing ['ref_topk_experts']"
      )
    missing_idx = [
        k
        for k, present in (
            ("ref_indexer_layer_ids", has_idx_ids),
            ("ref_indexer_topk", has_idx_topk),
        )
        if not present
    ]
    if missing_idx:
      raise ValueError(
          f"Sample {sample_name!r}: FrozenTopK multimodal golden requires complete indexer routing arrays "
          f"(ref_indexer_layer_ids, ref_indexer_topk); missing {missing_idx}"
      )
    idx_ids, idx_topk = validate_raw_ref_indexer_routing(
        raw_source["ref_indexer_layer_ids"],
        raw_source["ref_indexer_topk"],
        sample_name=sample_name,
        expected_seq_len=int(expected_seq_len),
    )
    out["ref_indexer_layer_ids"] = idx_ids
    out["ref_indexer_topk"] = idx_topk

  return out
