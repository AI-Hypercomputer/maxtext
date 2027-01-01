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

"""TransformerEngine DeepSeek-V4 kernels (`transformer_engine.jax.deepseek`) for `CompressedAttention` on GPU.

Only the inner math of the DeepSeek-V4 attention block runs in TE / cuDNN (SM100):
  * compressor windowed softmax pooling (`compressor`, CSA ratio 4 / HCA ratio 128),
  * indexer scores (`dsa_indexer`, THD per document when packed, forward only; top-k is `jax.lax.top_k` on detached
    scores),
  * the attention core softmax(q k^T + sink) v of the CSA, HCA and sliding-window layers (`dsa_sparse_attention`),
  * with `te_dsa_sparse_kl`, the student side of the sparse indexer KL (`dsa_indexer_sparse_kl_loss`, native cuDNN
    backward); otherwise the indexer KL is XLA (`sparse_indexer_kl_loss`). The teacher is XLA either way.
Projections, norms, RoPE, the sink parameter and the output projection stay in MaxText.

Two layouts, chosen statically by `max_docs_row` (`max_docs_per_row`):
  * Unpacked (`max_docs_row == 2`): TE's global dense entry points on `[B, S, ...]` inputs. TE shards the batch
    itself over the DP / FSDP / EP roles of its global `MeshResource` (set by `max_utils.transformer_engine_context`);
    the index lists and masks are row-local XLA; only the top-k selection runs under our `shard_map`, to keep its
    document metadata shard-local. Each row is one dense sequence, so the compressor pools the row's
    padding tail with the document's last tokens; only padding queries can select those blocks.
  * Packed (`max_docs_row > 2`): our `shard_map` around TE's flat THD entry points. These are single-shard (one
    contiguous pack, `[1, M]` descriptor) and do not accept batch sharding axes, so each GPU calls them on its own
    rows, with `mesh_resource=None`.
Either way there is one `shard_map` around each kernel, so no communication is added.

Terminology:
  * Shard: (packed) the batch rows on one GPU after `shard_map`, flattened into one token array (T = rows * S) and
    one KV table.
  * Document: a maximal run of equal `decoder_segment_ids` inside a row. Padding (segment id 0) is a document of
    its own, so a shard is one contiguous pack without holes (as the TE THD kernels require). Without packing a row
    is one document.
  * Window: for one query, the previous `window` (128) tokens of its own document, itself included.
  * Document-relative: numbering that restarts at each document's first token or first compressed block.

Semantics are document-local (those of the cuDNN kernels): compressed blocks start at each document's first token,
each document contributes `len // ratio` blocks, so a packed shard equals running each document alone. Upstream's XLA
packing uses row-aligned blocks and drops blocks that straddle a document boundary instead.
"""

from __future__ import annotations

import inspect
from typing import Callable, NamedTuple, Sequence

import jax
import jax.numpy as jnp
from jax.sharding import Mesh, PartitionSpec as P

from maxtext.common.common_types import Array
from maxtext.utils.globals import EPS

# cuDNN sparse attention: H=64 query heads, D=512, index-list width a multiple of 64.
NUM_HEADS = 64
INDEX_WIDTH_MULTIPLE = 64


def _round_up(x: int, m: int) -> int:
  return -(-x // m) * m


# ---------------------------------------------------------------------------------------------------------------------
# Pack metadata (pure JAX, shard-local).
# ---------------------------------------------------------------------------------------------------------------------
class PackInfo(NamedTuple):
  """Document layout of one shard (T = rows * S tokens, capacity `M` documents).

  Attributes:
    cu_seqlens: [M+1] int32 token prefix; unused trailing slots repeat T (zero-length documents).
    num_docs: [] int32 number of used document slots (<= M).
    doc_id: [T] int32 document of each token.
    doc_pos: [T] int32 document-relative position of each token.
  """

  cu_seqlens: Array
  num_docs: Array
  doc_id: Array
  doc_pos: Array

  @property
  def num_tokens(self) -> int:
    return self.doc_id.shape[0]

  def doc_lengths(self) -> Array:
    """[M] tokens per document slot (0 for unused slots)."""
    return self.cu_seqlens[1:] - self.cu_seqlens[:-1]

  def cu_seqlens_comp(self, ratio: int) -> Array:
    """[M+1] int32 compressed-block prefix: each document contributes `len // ratio` blocks."""
    blocks = self.doc_lengths() // ratio
    return jnp.concatenate([jnp.zeros((1,), jnp.int32), jnp.cumsum(blocks).astype(jnp.int32)])


def max_docs_per_row(packing: bool, max_segments_per_seq: int, seq_len: int) -> int:
  """Static document capacity of one row: packed segments plus one trailing padding segment."""
  if not packing:
    return 2
  if max_segments_per_seq > 0:
    return min(max_segments_per_seq + 1, seq_len)
  return seq_len


def build_pack_info(segment_ids: Array, max_docs: int) -> PackInfo:
  """Builds the shard's document layout from its `[rows, S]` segment ids.

  A document starts at every row start and at every change of segment id, so documents never cross rows and padding
  (segment id 0) forms its own trailing document of the row. If a shard holds more than `max_docs` documents, the
  surplus is merged into the last slot (wrong attention for those tokens but no out-of-bounds access).
  """
  rows, seq_len = segment_ids.shape
  t = rows * seq_len
  new_doc = jnp.concatenate([jnp.ones((rows, 1), jnp.bool_), segment_ids[:, 1:] != segment_ids[:, :-1]], axis=1)
  new_doc = new_doc.reshape(t)
  starts = jnp.nonzero(new_doc, size=max_docs, fill_value=t)[0].astype(jnp.int32)
  cu_seqlens = jnp.concatenate([starts, jnp.full((1,), t, jnp.int32)])
  doc_id = jnp.minimum(jnp.cumsum(new_doc.astype(jnp.int32)) - 1, max_docs - 1).astype(jnp.int32)
  doc_pos = jnp.arange(t, dtype=jnp.int32) - cu_seqlens[doc_id]
  num_docs = jnp.minimum(jnp.sum(new_doc.astype(jnp.int32)), max_docs)
  return PackInfo(cu_seqlens, num_docs, doc_id, doc_pos)


def comp_block_positions(info: PackInfo, ratio: int, total_comp: int) -> tuple[Array, Array]:
  """Document-relative RoPE position (`j * ratio`) and validity of each of the shard's `total_comp` block rows."""
  cuc = info.cu_seqlens_comp(ratio)
  rows = jnp.arange(total_comp, dtype=jnp.int32)
  # side="right" skips empty documents that share their start with the next one.
  doc = jnp.clip(jnp.searchsorted(cuc, rows, side="right") - 1, 0, cuc.shape[0] - 2)
  valid = rows < cuc[-1]
  return jnp.where(valid, (rows - cuc[doc]) * ratio, 0), valid


def window_indices(info: PackInfo, window: int) -> Array:
  """[T, window] shard rows of each query's window, oldest first; slots before the document start are -1."""
  back = jnp.arange(window - 1, -1, -1, dtype=jnp.int32)[None, :]
  rows = jnp.arange(info.num_tokens, dtype=jnp.int32)[:, None] - back
  return jnp.where(info.doc_pos[:, None] >= back, rows, -1)


def csa_indices(info: PackInfo, topk_blocks: Array, *, ratio: int, window: int, indexer_topk: int) -> tuple[Array, Array]:
  """CSA index list over the KV table `concat(raw_kv [T], comp_kv [Tc])`.

  Args:
    info: shard pack info.
    topk_blocks: [T, K] document-relative selected blocks (-1 = none), K <= indexer_topk.
    ratio: compress ratio (4).
    window: sliding window (128).
    indexer_topk: width of the top-k prefix (512).

  Returns:
    ([T, indexer_topk + window] int32 indices, [T] int32 lengths). Selected block j of document d maps to
    row `T + cu_seqlens_comp[d] + j`; the window follows the prefix.
  """
  cuc = info.cu_seqlens_comp(ratio)
  base = info.num_tokens + cuc[info.doc_id]
  comp = jnp.where(topk_blocks >= 0, base[:, None] + topk_blocks, -1)
  comp = jnp.pad(comp, ((0, 0), (0, indexer_topk - comp.shape[1])), constant_values=-1)
  indices = jnp.concatenate([comp, window_indices(info, window)], axis=1).astype(jnp.int32)
  lengths = jnp.full((info.num_tokens,), indices.shape[1], jnp.int32)
  return indices, lengths


def hca_indices(info: PackInfo, *, ratio: int, window: int, max_blocks: int) -> tuple[Array, Array]:
  """HCA index list: the window, then every completed block of the query's document.

  Returns ([T, N] int32 indices with N = round_up(window + max_blocks, 64), [T] int32 lengths = window + completed
  blocks). Block c of document d maps to row `T + cu_seqlens_comp[d] + c`.
  """
  cuc = info.cu_seqlens_comp(ratio)
  visible = (info.doc_pos + 1) // ratio
  c = jnp.arange(max_blocks, dtype=jnp.int32)[None, :]
  comp = jnp.where(c < visible[:, None], info.num_tokens + cuc[info.doc_id][:, None] + c, -1)
  indices = jnp.concatenate([window_indices(info, window), comp], axis=1)
  width = _round_up(indices.shape[1], INDEX_WIDTH_MULTIPLE)
  indices = jnp.pad(indices, ((0, 0), (0, width - indices.shape[1])), constant_values=-1).astype(jnp.int32)
  return indices, (window + visible).astype(jnp.int32)


def swa_indices(info: PackInfo, *, window: int) -> tuple[Array, Array]:
  """Sliding-window index list: the window only."""
  indices = window_indices(info, window)
  width = _round_up(window, INDEX_WIDTH_MULTIPLE)
  indices = jnp.pad(indices, ((0, 0), (0, width - window)), constant_values=-1)
  return indices, jnp.full((info.num_tokens,), width, jnp.int32)


def select_topk(scores: Array, info: PackInfo, *, ratio: int, topk: int) -> Array:
  """[T, min(topk, C)] document-relative top-k blocks of the indexer scores; non-causal / -inf slots are -1."""
  k = min(topk, scores.shape[-1])
  values, idx = jax.lax.top_k(jax.lax.stop_gradient(scores), k)
  visible = (info.doc_pos + 1) // ratio
  valid = jnp.isfinite(values) & (idx < visible[:, None])
  return jnp.where(valid, idx, -1).astype(jnp.int32)


def row_window_view(info: PackInfo, rows: int, ratio: int, total_comp: int) -> tuple[Array, Array, Array]:
  """Maps the shard's compressed rows to per-row windows `[rows, S // ratio]` (documents never cross rows).

  Returns (gather rows [rows, W] into the comp table, their validity [rows, W], each token's row-local column offset
  of its document's first block [T]).
  """
  seq_len = info.num_tokens // rows
  width = seq_len // ratio
  cuc = info.cu_seqlens_comp(ratio)
  first_doc = info.doc_id[::seq_len]
  last_doc = info.doc_id[seq_len - 1 :: seq_len]
  start, end = cuc[first_doc], cuc[last_doc + 1]
  gather = start[:, None] + jnp.arange(width, dtype=jnp.int32)[None, :]
  valid = gather < end[:, None]
  gather = jnp.clip(gather, 0, max(total_comp - 1, 0))
  token_row = jnp.arange(info.num_tokens, dtype=jnp.int32) // seq_len
  col_offset = cuc[info.doc_id] - start[token_row]
  return gather, valid, col_offset


# ---------------------------------------------------------------------------------------------------------------------
# Shard-local TE calls.
# ---------------------------------------------------------------------------------------------------------------------
def _te():
  # Optional GPU dependency: transformer_engine is only imported when `use_te_dsa=True`.
  from transformer_engine.jax import deepseek  # pylint: disable=import-outside-toplevel

  return deepseek


def te_sparse_kl_available() -> bool:
  """Whether cuDNN-frontend can run TE's `dsa_indexer_sparse_kl_loss` (`indexer_backward_jax(clip_log=...)`)."""
  try:
    from cudnn.ops import dsa  # pylint: disable=import-outside-toplevel
  except ImportError:
    return False
  fn = getattr(dsa, "indexer_backward_jax", None)
  return fn is not None and "clip_log" in inspect.signature(fn).parameters


def _local(fn: Callable, mesh: Mesh | None, batch_axes, batched: Sequence[Array], replicated: Sequence[Array], out_ndims):
  """Runs `fn(*batched, *replicated)` on each shard: leading dims of `batched` and of every output are batch-sharded
  over `batch_axes` (the mesh axes of `activation_batch`), so the specs equal the activation sharding."""
  if mesh is None or batch_axes is None:
    return fn(*batched, *replicated)

  def spec(ndim):
    return P(batch_axes, *([None] * (ndim - 1)))

  in_specs = tuple(spec(x.ndim) for x in batched) + tuple(P(*([None] * x.ndim)) for x in replicated)
  out_specs = jax.tree.map(spec, out_ndims)
  # check_vma=False: the TE / cuDNN custom calls carry no varying-manual-axes annotation.
  return jax.shard_map(fn, mesh=mesh, in_specs=in_specs, out_specs=out_specs, check_vma=False)(*batched, *replicated)


def _rowwise(fn: Callable, *batched: Array):
  """Unpacked: runs the shard-local metadata `fn` on each row as a one-row shard (vmapped, so it keeps the batch
  sharding). Outputs are `[B, ...]`."""
  out = jax.vmap(lambda *xs: fn(*(x[None] for x in xs)))(*batched)
  return jax.tree.map(lambda y: y.reshape(y.shape[0], *y.shape[2:]), out)


def compress(
    kv: Array,
    score: Array,
    ape: Array,
    segment_ids: Array,
    *,
    ratio: int,
    coff: int,
    max_docs_row: int,
    mesh: Mesh | None,
    batch_axes,
) -> tuple[Array, Array, Array]:
  """TE compressor pooling (before the compressor's RMSNorm and RoPE).

  Args:
    kv, score: [B, S, coff * D] projections (score without the position bias).
    ape: [ratio, coff * D] position bias.
    segment_ids: [B, S].

  Returns:
    pooled [B, S // ratio, D] in shard THD order (shard row r of block-row c is comp-table row r * S // ratio + c),
    their document-relative positions [B, S // ratio] and validity [B, S // ratio]. Invalid rows are zero.
    Unpacked, block c of a row is its row's block c: position c * ratio, always valid.
  """
  dtype = kv.dtype
  if max_docs_row == 2:
    out = _te().compressor(
        kv.astype(jnp.bfloat16), score.astype(jnp.bfloat16), ape.astype(jnp.float32), ratio=ratio, coff=coff
    )
    rows, width = out.shape[:2]
    pos = jnp.broadcast_to(jnp.arange(width, dtype=jnp.int32) * ratio, (rows, width))
    return out.astype(dtype), pos, jnp.ones((rows, width), jnp.bool_)

  def body(kv, score, seg, ape):
    rows, seq_len, width = kv.shape
    info = build_pack_info(seg, rows * max_docs_row)
    total = rows * (seq_len // ratio)
    out = _te().compressor(
        kv.reshape(rows * seq_len, width).astype(jnp.bfloat16),
        score.reshape(rows * seq_len, width).astype(jnp.bfloat16),
        ape.astype(jnp.float32),
        info.cu_seqlens,
        info.cu_seqlens_comp(ratio),
        total_comp=total,
        ratio=ratio,
        coff=coff,
    )
    pos, valid = comp_block_positions(info, ratio, total)
    # Rows past cu_seqlens_comp[-1] are not written by the kernel.
    out = jnp.where(valid[:, None], out, 0).astype(dtype)
    shape = (rows, seq_len // ratio)
    return out.reshape(*shape, -1), pos.reshape(shape), valid.reshape(shape)

  return _local(body, mesh, batch_axes, (kv, score, segment_ids), (ape,), (3, 2, 2))


def indexer_select(
    q: Array,
    k: Array,
    weights: Array,
    segment_ids: Array,
    *,
    ratio: int,
    sm_scale: float,
    topk: int,
    max_docs_row: int,
    mesh: Mesh | None,
    batch_axes,
) -> Array:
  """TE indexer scores + `lax.top_k` -> [B, S, min(topk, ceil4(S // ratio))] document-relative blocks (-1 = none).

  Args:
    q: [B, S, 64, 128] indexer queries (RoPE applied). k: [B, S // ratio, 128] indexer compressed keys (shard THD
    order, from `compress`). weights: [B, S, 64] head weights (already scaled).
  """
  q, k, weights = (jax.lax.stop_gradient(x) for x in (q, k, weights))
  if max_docs_row == 2:
    # Unpacked (a document and its padding tail per row): one dense causal sequence per row over the row's compressed
    # keys, the padding document masked in XLA. Same selection as THD on the document's tokens.
    scores = _te().dsa_indexer(
        q.astype(jnp.bfloat16),
        k[:, :, None, :].astype(jnp.bfloat16),
        weights.astype(jnp.bfloat16),
        ratio=ratio,
        sm_scale=sm_scale,
    )

    def select(scores, seg):
      rows, seq_len = seg.shape
      info = build_pack_info(seg, rows * max_docs_row)
      _, _, col_offset = row_window_view(info, rows, ratio, rows * (seq_len // ratio))
      scores = scores.reshape(rows * seq_len, -1)
      col = jnp.arange(scores.shape[-1], dtype=jnp.int32)[None, :] - col_offset[:, None]
      own = (col >= 0) & (col < ((info.doc_pos + 1) // ratio)[:, None])
      scores = jnp.where(own, scores, -jnp.inf)
      values, idx = jax.lax.top_k(scores, min(topk, scores.shape[-1]))
      sel = jnp.where(jnp.isfinite(values), idx - col_offset[:, None], -1).astype(jnp.int32)
      return sel.reshape(rows, seq_len, -1)

    # Selection runs per shard: its document metadata (`build_pack_info`) is shard-local; on the global batch its
    # prefix sums become a long sequential loop.
    return _local(select, mesh, batch_axes, (scores, segment_ids), (), 3)

  def body(q, k, weights, seg):
    # Packed: one THD indexer sequence per document. Queries are the shard's tokens, keys its compressed table in
    # THD order (as `compress` writes it), so score columns are already document-relative blocks and the kernel's
    # causal mask is the document mask. Large capacities (`rows * S` slots) need cuDNN-frontend SM100 score kernels
    # that schedule tiles over packed tokens: 1.33.0 launches slots x max_seqlen tiles, mostly empty.
    rows, seq_len, heads, dim = q.shape
    info = build_pack_info(seg, rows * max_docs_row)
    scores = _te().dsa_indexer(
        q.reshape(rows * seq_len, heads, dim).astype(jnp.bfloat16),
        k.reshape(-1, 1, dim).astype(jnp.bfloat16),
        weights.reshape(rows * seq_len, heads).astype(jnp.bfloat16),
        ratio=ratio,
        sm_scale=sm_scale,
        sequence_descriptor=_thd_descriptor(info, ratio),
        max_seqlen_q=seq_len,
        max_seqlen_k=seq_len // ratio,
    )
    return select_topk(scores, info, ratio=ratio, topk=topk).reshape(rows, seq_len, -1)

  return _local(body, mesh, batch_axes, (q, k, weights, segment_ids), (), 3)


def _thd_descriptor(info: PackInfo, ratio: int):
  """TE `SequenceDescriptor` of the shard's documents: tokens for queries, `len // ratio` blocks for keys; unused
  slots are trailing -1 entries (one contiguous pack, as TE's THD indexer requires)."""
  from transformer_engine.jax.attention import SequenceDescriptor  # pylint: disable=import-outside-toplevel

  slots = info.cu_seqlens.shape[0] - 1
  used = jnp.arange(slots + 1, dtype=jnp.int32) <= info.num_docs
  lengths = info.doc_lengths()
  q_len = jnp.where(used[1:], lengths, -1)[None].astype(jnp.int32)
  k_len = jnp.where(used[1:], lengths // ratio, -1)[None].astype(jnp.int32)
  q_off = jnp.where(used, info.cu_seqlens, -1)[None].astype(jnp.int32)
  k_off = jnp.where(used, info.cu_seqlens_comp(ratio), -1)[None].astype(jnp.int32)
  return SequenceDescriptor.from_seqlens_and_offsets((q_len, k_len), (q_off, k_off))


def sparse_attention(
    q: Array,
    kv: Array,
    comp_kv: Array | None,
    sink: Array,
    segment_ids: Array,
    topk_blocks: Array | None,
    *,
    ratio: int,
    window: int,
    indexer_topk: int,
    max_docs_row: int,
    mesh: Mesh | None,
    batch_axes,
) -> Array:
  """TE sparse attention core for CSA (ratio 4), HCA (ratio > 4) and sliding-window (ratio 0) layers.

  Args:
    q: [B, S, 64, 512] queries, already scaled by 1/sqrt(head_dim) (the kernel's softmax scale is 1).
    kv: [B, S, 512] raw (window) KV, K = V.
    comp_kv: [B, S // ratio, 512] compressed KV in shard THD order (None for ratio 0).
    sink: [64] attention-sink logits.
    segment_ids: [B, S].
    topk_blocks: [B, S, K] document-relative selected blocks for CSA (None otherwise).

  Returns:
    [B, S, 64, 512] attention output in q's dtype.
  """
  dtype = q.dtype
  prefix = indexer_topk if ratio == 4 else 0

  def index_lists(seg, *sel):
    """Index lists `[rows * S, N]` over the table `concat(raw kv [rows * S], comp [rows * S // ratio])`."""
    rows, seq_len = seg.shape
    info = build_pack_info(seg, rows * max_docs_row)
    if ratio == 4:
      return csa_indices(info, sel[0].reshape(rows * seq_len, -1), ratio=ratio, window=window, indexer_topk=indexer_topk)
    if ratio > 4:
      return hca_indices(info, ratio=ratio, window=window, max_blocks=seq_len // ratio)
    return swa_indices(info, window=window)

  sel = (topk_blocks,) if ratio == 4 else ()
  if max_docs_row == 2:
    # Unpacked: each row's index lists address its own table rows (TE adds the batch offsets).
    indices, lengths = _rowwise(lambda seg, *s: tuple(x[None] for x in index_lists(seg, *s)), segment_ids, *sel)
    table = kv if comp_kv is None else jnp.concatenate([kv, comp_kv], axis=1)
    out = _te().dsa_sparse_attention(
        q.astype(jnp.bfloat16),
        table.astype(jnp.bfloat16),
        indices,
        lengths,
        sink.astype(jnp.float32),
        indexer_topk=prefix,
        softmax_scale=1.0,
    )
    return out.astype(dtype)

  def body(q, kv, seg, *rest):
    # rest = (comp_kv if ratio > 0, topk_blocks if ratio == 4, sink).
    rows, seq_len, heads, dim = q.shape
    t = rows * seq_len
    indices, lengths = index_lists(seg, *rest[1 : 1 + len(sel)])
    table = kv.reshape(t, dim)
    if ratio > 0:
      table = jnp.concatenate([table, rest[0].reshape(-1, dim)], axis=0)
    out = _te().dsa_sparse_attention(
        q.reshape(t, heads, dim).astype(jnp.bfloat16),
        table.astype(jnp.bfloat16),
        indices,
        lengths,
        rest[-1].astype(jnp.float32),
        indexer_topk=prefix,
        softmax_scale=1.0,
    )
    return out.reshape(rows, seq_len, heads, dim).astype(dtype)

  batched = [q, kv, segment_ids]
  if ratio > 0:
    batched.append(comp_kv)
  return _local(body, mesh, batch_axes, (*batched, *sel), (sink,), 4)


def to_row_windows(
    tables: Sequence[Array],
    topk_blocks: Array,
    segment_ids: Array,
    *,
    ratio: int,
    max_docs_row: int,
    mesh: Mesh | None,
    batch_axes,
) -> tuple[list[Array], Array, Array]:
  """Re-lays compressed tables [B, W, D] (shard THD order) into per-row windows [B, W, D] for the indexer loss.

  Returns (row-window tables, validity [B, W], selected blocks as row-window columns [B, S, K] with -1 = none).
  """
  n = len(tables)
  if max_docs_row == 2:
    # Unpacked tables are already per row and a row's document starts at its first block, so the document's selected
    # blocks are its columns (padding tokens, which the loss masks, keep theirs).
    return list(tables), jnp.ones(tables[0].shape[:2], jnp.bool_), topk_blocks

  def body(*args):
    tabs, sel, seg = args[:n], args[n], args[n + 1]
    rows, seq_len = seg.shape
    info = build_pack_info(seg, rows * max_docs_row)
    total = rows * (seq_len // ratio)
    gather, valid, col_offset = row_window_view(info, rows, ratio, total)
    out = [jnp.where(valid[..., None], tab.reshape(total, -1)[gather], 0) for tab in tabs]
    sel = sel.reshape(rows * seq_len, -1)
    cols = jnp.where(sel >= 0, col_offset[:, None] + sel, -1).reshape(rows, seq_len, -1)
    return (*out, valid, cols)

  res = _local(body, mesh, batch_axes, (*tables, topk_blocks, segment_ids), (), (3,) * n + (2, 3))
  return list(res[:n]), res[n], res[n + 1]


# ---------------------------------------------------------------------------------------------------------------------
# Sparse indexer KL loss (selected slots only): XLA, or the TE student with `te_dsa_sparse_kl`.
# ---------------------------------------------------------------------------------------------------------------------
# TE `dsa_indexer_sparse_kl_loss` takes exactly this many selected slots per query.
TE_KL_SLOTS = 512


def indexer_kl_teacher(
    query: Array, comp_kv_rows: Array, cols: Array, token_mask: Array, precision=None
) -> tuple[Array, Array]:
  """Detached teacher of the sparse indexer KL: the head-summed softmax of the main attention (q pre-scaled) over the
  selected compressed blocks, L1-normalized. Returns (target [B, S, K] in slot order, has a selected block [B, S]).

  Args:
    query: [B, S, H, D] main queries (pre-scaled). comp_kv_rows: [B, W, D] main compressed KV per row window.
    cols: [B, S, K] selected row-window columns (-1 none). token_mask: [B, S] tokens that contribute.
  """
  valid = (cols >= 0) & token_mask[..., None]
  spread = jnp.arange(cols.shape[-1], dtype=cols.dtype) % comp_kv_rows.shape[1]
  safe = jnp.where(valid, cols, spread)
  # Two passes over bf16 [B, S, H, W] scores (as upstream `csa_teacher_two_pass`), masked to the selection.
  query = jax.lax.stop_gradient(query)
  comp_kv_rows = jax.lax.stop_gradient(comp_kv_rows)
  width = comp_kv_rows.shape[1]
  selected = jnp.zeros(cols.shape[:2] + (width,), jnp.bool_)
  selected = jax.vmap(jax.vmap(lambda m, c, v: m.at[jnp.where(v, c, width)].set(True, mode="drop")))(
      selected, cols, valid
  )
  scores = jnp.einsum("bthd,bwd->bthw", query, comp_kv_rows, precision=precision)
  bias = jnp.where(selected, 0.0, -jnp.inf)[:, :, None, :]
  lse = jax.nn.logsumexp(scores.astype(jnp.float32) + bias, axis=-1, keepdims=True)
  scores, lse = jax.lax.optimization_barrier((scores, lse))
  probs = jnp.sum(jnp.exp(scores.astype(jnp.float32) + bias - jnp.where(jnp.isfinite(lse), lse, 0.0)), axis=2)
  target = jnp.where(valid, jnp.take_along_axis(probs, safe, axis=-1), 0.0)
  target = target / (jnp.sum(target, axis=-1, keepdims=True) + EPS)
  return jax.lax.stop_gradient(target), jnp.any(valid, axis=-1)


def sparse_indexer_kl_loss(
    index_q: Array,
    index_k_rows: Array,
    weights: Array,
    query: Array,
    comp_kv_rows: Array,
    cols: Array,
    token_mask: Array,
    *,
    index_sm_scale: float,
    scaling_factor: float,
    precision=None,
) -> Array:
  """Sparse-training indexer KL on the selected slots only (upstream `calculate_csa_indexer_loss`, sparse_loss=True).

  The teacher is `indexer_kl_teacher`; the student is the indexer log-softmax over the same blocks. Loss = sum over
  tokens of KL(teacher || student) / non-padding tokens with a selected block, times `scaling_factor`.

  Args:
    index_q: [B, S, Hi, Di] indexer queries. index_k_rows: [B, W, Di] indexer keys per row window.
    weights: [B, S, Hi] indexer head weights. query: [B, S, H, D] main queries (pre-scaled).
    comp_kv_rows: [B, W, D] main compressed KV per row window. cols: [B, S, K] selected row-window columns (-1 none).
    token_mask: [B, S] tokens that contribute (padding, segment id 0, does not).
  """
  target, has_valid = indexer_kl_teacher(query, comp_kv_rows, cols, token_mask, precision=precision)
  valid = (cols >= 0) & token_mask[..., None]
  # Unused slots gather distinct rows (their gradients are zero): clamping them all to row 0 serializes the backward
  # scatter-add of the student keys on one address.
  spread = jnp.arange(cols.shape[-1], dtype=cols.dtype) % index_k_rows.shape[1]
  safe = jnp.where(valid, cols, spread)

  # Student: indexer logits at the selected slots only (gathered keys), with gradients to q / k / weights.
  # Gather from an f32 table so the backward scatter-add over all queries of a block accumulates in f32.
  k_sel = jnp.take_along_axis(index_k_rows.astype(jnp.float32)[:, None], safe[..., None], axis=2)  # [B, S, K, Di]
  k_sel = k_sel.astype(index_q.dtype)
  logits = jnp.einsum("bthd,btkd->bthk", index_q, k_sel, precision=precision, preferred_element_type=jnp.float32)
  student = jnp.einsum("bthk,bth->btk", jax.nn.relu(logits) * index_sm_scale, weights.astype(jnp.float32))
  student = jnp.where(valid, student, -jnp.inf)
  student = jnp.where(has_valid[..., None], student, 0.0)
  log_student = jnp.where(valid, jax.nn.log_softmax(student, axis=-1), 0.0)

  kl = jnp.where(target > 0.0, target * (jnp.log(target + EPS) - log_student), 0.0)
  num_valid = jnp.maximum(jnp.sum(has_valid.astype(jnp.float32)), 1.0)
  return jnp.sum(jnp.where(has_valid[..., None], kl, 0.0)) / num_valid * scaling_factor


def te_sparse_indexer_kl_loss(
    index_q: Array,
    index_k: Array,
    weights: Array,
    topk_blocks: Array,
    target: Array,
    has_valid: Array,
    segment_ids: Array,
    *,
    ratio: int,
    index_sm_scale: float,
    scaling_factor: float,
    max_docs_row: int,
    mesh: Mesh | None,
    batch_axes,
) -> Array:
  """`sparse_indexer_kl_loss` with the student in TE `dsa_indexer_sparse_kl_loss` (native cuDNN backward to q, k and
  weights, bf16): dense per row when unpacked, THD per document on each shard when packed.

  Args:
    index_q: [B, S, 64, 128] indexer queries. index_k: [B, S // ratio, 128] indexer compressed keys (from `compress`).
    weights: [B, S, 64] head weights. topk_blocks: [B, S, K <= 512] document-relative blocks (from `indexer_select`).
    target, has_valid: `indexer_kl_teacher` over the same slots.
  """
  if not te_sparse_kl_available():
    raise RuntimeError(
        "`te_dsa_sparse_kl=True` needs cuDNN-frontend `cudnn.ops.dsa.indexer_backward_jax(..., clip_log=...)` "
        "(cudnn-frontend #2893), which the installed cuDNN-frontend does not have; set `te_dsa_sparse_kl=False`."
    )
  pad = ((0, 0), (0, 0), (0, TE_KL_SLOTS - topk_blocks.shape[-1]))
  # Unpacked, a document's blocks are its row's first blocks, so document-relative blocks are also row columns.
  idx = jnp.pad(jnp.where(has_valid[..., None], topk_blocks, -1), pad, constant_values=-1).astype(jnp.int32)
  target = jnp.pad(jnp.where(topk_blocks >= 0, target, 0.0), pad).astype(jnp.float32)
  q, w = index_q.astype(jnp.bfloat16), weights.astype(jnp.bfloat16)
  if max_docs_row == 2:
    k = index_k[:, :, None, :].astype(jnp.bfloat16)
    scores = _te().dsa_indexer(*(jax.lax.stop_gradient(x) for x in (q, k, w)), ratio=ratio, sm_scale=index_sm_scale)
    total = _te().dsa_indexer_sparse_kl_loss(q, k, w, scores, idx, target, sm_scale=index_sm_scale, eps=EPS)
  else:

    def body(q, k, w, idx, target, seg):
      rows, seq_len, heads, dim = q.shape
      info = build_pack_info(seg, rows * max_docs_row)
      thd = {
          "sequence_descriptor": _thd_descriptor(info, ratio),
          "max_seqlen_q": seq_len,
          "max_seqlen_k": seq_len // ratio,
      }
      q, k, w = q.reshape(rows * seq_len, heads, dim), k.reshape(-1, 1, dim), w.reshape(rows * seq_len, heads)
      scores = _te().dsa_indexer(
          *(jax.lax.stop_gradient(x) for x in (q, k, w)), ratio=ratio, sm_scale=index_sm_scale, **thd
      )
      loss = _te().dsa_indexer_sparse_kl_loss(
          q,
          k,
          w,
          scores,
          idx.reshape(rows * seq_len, -1),
          target.reshape(rows * seq_len, -1),
          sm_scale=index_sm_scale,
          eps=EPS,
          **thd,
      )
      return jnp.zeros((rows,), jnp.float32).at[0].set(loss)  # the shard's sum, batch-sharded

    k = index_k.astype(jnp.bfloat16)
    total = jnp.sum(_local(body, mesh, batch_axes, (q, k, w, idx, target, segment_ids), (), 1))
  num_valid = jnp.maximum(jnp.sum(has_valid.astype(jnp.float32)), 1.0)
  return total / num_valid * scaling_factor


__all__ = [
    "PackInfo",
    "build_pack_info",
    "compress",
    "csa_indices",
    "hca_indices",
    "indexer_kl_teacher",
    "indexer_select",
    "max_docs_per_row",
    "row_window_view",
    "select_topk",
    "sparse_attention",
    "sparse_indexer_kl_loss",
    "swa_indices",
    "te_sparse_indexer_kl_loss",
    "te_sparse_kl_available",
    "to_row_windows",
    "window_indices",
]
