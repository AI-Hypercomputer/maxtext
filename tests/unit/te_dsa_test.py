# Copyright 2023–2027 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""CPU tests of the `use_te_dsa` pack metadata and index lists (`maxtext.kernels.gpu.te_dsa`); no TE needed."""

import importlib.util
import unittest
from unittest import mock

import pytest
import jax
import jax.numpy as jnp
import numpy as np

from maxtext.configs.pyconfig import initialize
from maxtext.kernels.gpu import te_dsa
from maxtext.layers.attention_compressed import csa_overlap_pooling
from tests.utils.test_helpers import get_test_config_path

WINDOW = 128
TOPK = 512


def _segments(doc_lengths_per_row, seq_len):
  """[rows, S] segment ids: documents 1, 2, ... then a padding tail (segment 0)."""
  seg = np.zeros((len(doc_lengths_per_row), seq_len), np.int32)
  for r, lengths in enumerate(doc_lengths_per_row):
    t = 0
    for i, n in enumerate(lengths):
      seg[r, t : t + n] = i + 1
      t += n
    assert t <= seq_len
  return seg


def _docs(seg):
  """Numpy reference: (flat start, length) of every maximal run of equal segment id within a row."""
  rows, seq_len = seg.shape
  docs = []
  for r in range(rows):
    t = 0
    while t < seq_len:
      n = 1
      while t + n < seq_len and seg[r, t + n] == seg[r, t]:
        n += 1
      docs.append((r * seq_len + t, n))
      t += n
  return docs


def _random_rows(rng, rows, seq_len, tiny=False):
  """Random document lengths per row (tiny: 1-3 tokens), leaving a random padding tail."""
  out = []
  for _ in range(rows):
    lengths, t = [], 0
    while True:
      n = int(rng.integers(1, 4)) if tiny else int(rng.choice([1, 2, 3, 5, 7, 63, 129, 131, 255, 300]))
      if t + n > seq_len - int(rng.integers(0, 9)):
        break
      lengths.append(n)
      t += n
    out.append(lengths)
  return out


class PackInfoTest(unittest.TestCase):
  """`build_pack_info` against a numpy reference."""

  def _check(self, seg, max_docs):
    """Checks every PackInfo field and the derived compressed metadata against the numpy reference."""
    info = jax.jit(te_dsa.build_pack_info, static_argnums=1)(jnp.asarray(seg), max_docs)
    docs = _docs(seg)
    t = seg.size
    self.assertLessEqual(len(docs), max_docs)
    cu = np.asarray(info.cu_seqlens)
    self.assertEqual(cu.shape, (max_docs + 1,))
    np.testing.assert_array_equal(cu[: len(docs)], [s for s, _ in docs])
    np.testing.assert_array_equal(cu[len(docs) :], t)  # unused trailing slots: zero-length documents
    self.assertEqual(int(info.num_docs), len(docs))
    doc_id = np.concatenate([np.full(n, d) for d, (_, n) in enumerate(docs)])
    doc_pos = np.concatenate([np.arange(n) for _, n in docs])
    np.testing.assert_array_equal(info.doc_id, doc_id)
    np.testing.assert_array_equal(info.doc_pos, doc_pos)
    for ratio in (4, 128):
      cuc = np.concatenate([[0], np.cumsum([n // ratio for _, n in docs] + [0] * (max_docs - len(docs)))])
      np.testing.assert_array_equal(info.cu_seqlens_comp(ratio), cuc)
      pos, valid = te_dsa.comp_block_positions(info, ratio, t // ratio)
      ref_pos = np.concatenate([np.arange(n // ratio) * ratio for _, n in docs] + [np.zeros(t // ratio)])[: t // ratio]
      np.testing.assert_array_equal(np.asarray(valid), np.arange(t // ratio) < cuc[-1])
      np.testing.assert_array_equal(np.where(valid, pos, 0), ref_pos)
    return info

  def test_unpacked_rows_are_documents(self):
    seg = np.ones((3, 256), np.int32)
    info = self._check(seg, 6)
    np.testing.assert_array_equal(np.asarray(info.cu_seqlens)[:4], [0, 256, 512, 768])

  def test_random_documents_with_padding_tail(self):
    rng = np.random.default_rng(0)
    seq_len = 1024
    seg = _segments(_random_rows(rng, 3, seq_len), seq_len)
    self._check(seg, 3 * te_dsa.max_docs_per_row(True, -1, seq_len))

  def test_many_tiny_documents(self):
    rng = np.random.default_rng(1)
    seg = _segments(_random_rows(rng, 2, 512, tiny=True), 512)
    self._check(seg, 2 * 512)

  def test_padding_only_row(self):
    seg = np.zeros((2, 256), np.int32)
    seg[0, :100] = 1
    info = self._check(seg, 4)
    np.testing.assert_array_equal(np.asarray(info.cu_seqlens), [0, 100, 256, 512, 512])

  def test_unaligned_documents_like_reference_branch(self):
    """Mirrors dinodeep/dsv4-hca `test_training_block_metadata_handles_unaligned_documents` (lengths 3, 129, 256 + a
    9-token padding tail): each document's blocks start at its first token, `len // ratio` per document, at
    document-relative positions. Here padding is its own trailing document, so its blocks exist but are only visible
    to padding queries."""
    lengths = (3, 129, 256)
    seg = _segments([list(lengths)], sum(lengths) + 9)
    info = te_dsa.build_pack_info(jnp.asarray(seg), 8)
    for ratio in (4, 128):
      total = seg.size // ratio
      pos, valid = te_dsa.comp_block_positions(info, ratio, total)
      expected = np.concatenate([np.arange(n // ratio) * ratio for n in lengths])
      count = len(expected)
      np.testing.assert_array_equal(np.asarray(pos)[:count], expected)
      self.assertEqual(int(np.sum(valid)), count + 9 // ratio)
      cuc = np.asarray(info.cu_seqlens_comp(ratio))
      np.testing.assert_array_equal(cuc[:5], np.cumsum([0] + [n // ratio for n in lengths] + [9 // ratio]))

  def test_capacity_from_config(self):
    self.assertEqual(te_dsa.max_docs_per_row(False, -1, 4096), 2)
    self.assertEqual(te_dsa.max_docs_per_row(True, 31, 4096), 32)
    self.assertEqual(te_dsa.max_docs_per_row(True, -1, 4096), 4096)


class IndexListTest(unittest.TestCase):
  """Window / CSA / HCA / SWA index lists: semantics and packed-vs-alone equality."""

  def setUp(self):
    rng = np.random.default_rng(2)
    self.seq_len = 1024
    rows = _random_rows(rng, 2, self.seq_len)
    rows[0] = [5, 130, 3, 600]  # boundary inside the window, lengths < ratio and not multiples
    self.seg = _segments(rows, self.seq_len)
    self.info = te_dsa.build_pack_info(jnp.asarray(self.seg), self.seg.size)
    self.docs = _docs(self.seg)
    self.t = self.seg.size

  def _alone(self, n):
    """PackInfo of one document of length n alone in a row of length n."""
    return te_dsa.build_pack_info(jnp.ones((1, n), jnp.int32), 1)

  def _translate(self, idx, start, n, ratio, d):
    """Maps packed-shard rows of document d (token start, comp start) to rows of the document run alone."""
    cuc = np.asarray(self.info.cu_seqlens_comp(ratio)) if ratio else None
    out = np.full(idx.shape, -1, np.int64)
    tok = (idx >= 0) & (idx < self.t)
    out[tok] = idx[tok] - start
    if ratio:
      comp = idx >= self.t
      out[comp] = idx[comp] - self.t - cuc[d] + n
    return out

  def test_window_indices(self):
    win = np.asarray(te_dsa.window_indices(self.info, WINDOW))
    pos = np.asarray(self.info.doc_pos)
    for t in (0, 4, 5, 6, 134, 135, 136, 140, 300, self.t - 1):
      expected = [t - k if pos[t] - k >= 0 else -1 for k in range(WINDOW - 1, -1, -1)]
      np.testing.assert_array_equal(win[t], expected)

  def test_swa_hca_csa_packed_equals_alone(self):
    rng = np.random.default_rng(3)
    for ratio in (0, 4, 128):
      if ratio == 0:
        idx, ln = te_dsa.swa_indices(self.info, window=WINDOW)
        self.assertEqual(idx.shape, (self.t, 128))
      elif ratio == 128:
        idx, ln = te_dsa.hca_indices(self.info, ratio=128, window=WINDOW, max_blocks=self.seq_len // 128)
        self.assertEqual(idx.shape[1] % 64, 0)
      else:
        vis = (np.asarray(self.info.doc_pos) + 1) // 4
        sel = np.full((self.t, TOPK), -1, np.int32)
        for t in range(self.t):
          k = min(vis[t], TOPK)
          sel[t, :k] = rng.permutation(vis[t])[:k]
        idx, ln = te_dsa.csa_indices(self.info, jnp.asarray(sel), ratio=4, window=WINDOW, indexer_topk=TOPK)
        self.assertEqual(idx.shape, (self.t, TOPK + WINDOW))
      idx, ln = np.asarray(idx), np.asarray(ln)
      self.assertTrue(np.all((idx >= -1) & (idx < self.t + self.t // max(ratio, 1))))
      for d, (start, n) in enumerate(self.docs):
        info_d = self._alone(n)
        if ratio == 0:
          idx_d, ln_d = te_dsa.swa_indices(info_d, window=WINDOW)
        elif ratio == 128:
          idx_d, ln_d = te_dsa.hca_indices(info_d, ratio=128, window=WINDOW, max_blocks=self.seq_len // 128)
        else:
          idx_d, ln_d = te_dsa.csa_indices(
              info_d, jnp.asarray(sel[start : start + n]), ratio=4, window=WINDOW, indexer_topk=TOPK
          )
        got = self._translate(idx[start : start + n], start, n, ratio, d)
        np.testing.assert_array_equal(got, np.asarray(idx_d), err_msg=f"ratio={ratio} doc={d} len={n}")
        np.testing.assert_array_equal(ln[start : start + n], np.asarray(ln_d))

  def test_hca_visible_blocks(self):
    idx, ln = te_dsa.hca_indices(self.info, ratio=128, window=WINDOW, max_blocks=self.seq_len // 128)
    idx, ln = np.asarray(idx), np.asarray(ln)
    cuc = np.asarray(self.info.cu_seqlens_comp(128))
    pos, doc = np.asarray(self.info.doc_pos), np.asarray(self.info.doc_id)
    for t in range(0, self.t, 37):
      blocks = idx[t, WINDOW:][idx[t, WINDOW:] >= 0]
      expected = self.t + cuc[doc[t]] + np.arange((pos[t] + 1) // 128)
      np.testing.assert_array_equal(blocks, expected)
      self.assertEqual(ln[t], WINDOW + (pos[t] + 1) // 128)

  def test_select_topk_masks_invalid(self):
    info = te_dsa.build_pack_info(jnp.ones((1, 64), jnp.int32), 1)
    scores = jax.random.normal(jax.random.PRNGKey(0), (64, 16))
    vis = (jnp.arange(64) + 1) // 4
    scores = jnp.where(jnp.arange(16)[None] < vis[:, None], scores, -jnp.inf)
    sel = np.asarray(te_dsa.select_topk(scores, info, ratio=4, topk=TOPK))
    self.assertEqual(sel.shape, (64, 16))
    for t in range(64):
      self.assertEqual(set(sel[t][sel[t] >= 0]), set(range(int(vis[t]))))

  def test_row_window_view_matches_index_list(self):
    ratio = 4
    rows, seq_len = self.seg.shape
    total = self.t // ratio
    gather, valid, col_offset = te_dsa.row_window_view(self.info, rows, ratio, total)
    gather, valid, col_offset = np.asarray(gather), np.asarray(valid), np.asarray(col_offset)
    cuc = np.asarray(self.info.cu_seqlens_comp(ratio))
    doc = np.asarray(self.info.doc_id)
    for t in range(0, self.t, 11):
      r = t // seq_len
      for j in range((np.asarray(self.info.doc_pos)[t] + 1) // ratio):
        col = col_offset[t] + j
        self.assertTrue(0 <= col < seq_len // ratio and valid[r, col])
        self.assertEqual(gather[r, col], cuc[doc[t]] + j)


class TeDsaConfigTest(unittest.TestCase):
  """`use_te_dsa` validators."""

  def _init(self, *overrides):
    return initialize(
        [
            None,
            get_test_config_path(),
            "model_name=deepseek4-284b",
            "override_model_config=True",
            "use_te_dsa=True",
            "indexer_sparse_training=True",
            *overrides,
        ]
    )

  def test_valid_gpu_config(self):
    self.assertTrue(self._init("hardware=gpu").use_te_dsa)

  def test_rejections(self):
    cases = {
        "hardware=cpu": "GPU",
        "base_num_query_heads=128": "64 query heads",
        "ici_tensor_parallelism=2": "tensor, context and sequence",
        "attention=flash": "dot_product",
    }
    for override, msg in cases.items():
      with self.subTest(override=override):
        overrides = (override,) if override.startswith("hardware") else ("hardware=gpu", override)
        with self.assertRaisesRegex(ValueError, msg):
          self._init(*overrides)

  def test_requires_sparse_indexer_training_with_loss(self):
    with self.assertRaisesRegex(ValueError, "indexer_sparse_training"):
      self._init("hardware=gpu", "indexer_sparse_training=False", "indexer_loss_scaling_factor=1.0")
    # Without the indexer loss the selection is sparse anyway (as in dinodeep/dsv4-hca's configs_value_test).
    cfg = self._init("hardware=gpu", "indexer_sparse_training=False", "indexer_loss_scaling_factor=0.0")
    self.assertTrue(cfg.use_te_dsa)

  def test_packing_allowed(self):
    self.assertTrue(self._init("hardware=gpu", "packing=True", "max_segments_per_seq=32").use_te_dsa)

  def test_te_dsa_sparse_kl(self):
    self.assertFalse(self._init("hardware=gpu").te_dsa_sparse_kl)
    self.assertTrue(self._init("hardware=gpu", "te_dsa_sparse_kl=True").te_dsa_sparse_kl)
    with self.assertRaisesRegex(ValueError, "requires `use_te_dsa=True`"):
      self._init("hardware=gpu", "use_te_dsa=False", "te_dsa_sparse_kl=True")
    with self.assertRaisesRegex(ValueError, "indexer_topk=512"):
      self._init("hardware=gpu", "te_dsa_sparse_kl=True", "indexer_topk=1024")

  def test_te_sparse_kl_needs_cudnn_frontend(self):
    with mock.patch.object(te_dsa, "te_sparse_kl_available", return_value=False):
      with self.assertRaisesRegex(RuntimeError, r"indexer_backward_jax\(\.\.\., clip_log=\.\.\.\).*#2893"):
        te_dsa.te_sparse_indexer_kl_loss(
            *([None] * 7),
            ratio=4,
            index_sm_scale=1.0,
            scaling_factor=1.0,
            max_docs_row=2,
            mesh=None,
            batch_axes=None,
        )


def _te_available():
  try:
    return importlib.util.find_spec("transformer_engine.jax.deepseek") is not None and jax.default_backend() == "gpu"
  except ImportError:
    return False


def _rel(a, b):
  a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
  return np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-30)


@unittest.skipUnless(_te_available(), "needs SM100 and transformer_engine.jax.deepseek (TE PR #3712)")
class TeDsaGpuTest(unittest.TestCase):
  """TE kernels through the adapter vs XLA references (bf16 tolerances), and packed == each document alone."""

  KW = {"mesh": None, "batch_axes": None}

  @pytest.mark.gpu_only
  def test_compressor_matches_overlap_pooling(self):
    rows, seq_len, dim = 2, 512, 128
    k = jax.random.split(jax.random.PRNGKey(0), 3)
    kv = jax.random.normal(k[0], (rows, seq_len, 2 * dim)).astype(jnp.bfloat16)
    gate = jax.random.normal(k[1], (rows, seq_len, 2 * dim)).astype(jnp.bfloat16)
    ape = jax.random.normal(k[2], (4, 2 * dim)) * 0.5
    seg = jnp.ones((rows, seq_len), jnp.int32)
    out = te_dsa.compress(kv, gate, ape, seg, ratio=4, coff=2, max_docs_row=2, **self.KW)[0]
    ref = csa_overlap_pooling(kv.reshape(rows, -1, 4, 2 * dim), gate.reshape(rows, -1, 4, 2 * dim) + ape, None, dim)[0]
    self.assertLess(_rel(out, ref), 1e-2)

  @pytest.mark.gpu_only
  def test_sparse_attention_packed_equals_alone(self):
    seq_len = 1024
    lengths = [5, 130, 3, 600, 200]
    seg = jnp.asarray(_segments([lengths], seq_len))
    k = jax.random.split(jax.random.PRNGKey(1), 4)
    q = (jax.random.normal(k[0], (1, seq_len, 64, 512)) * 0.05).astype(jnp.bfloat16)
    kv = jax.random.normal(k[1], (1, seq_len, 512)).astype(jnp.bfloat16)
    sink = jax.random.normal(k[2], (64,))
    kvc = jax.random.normal(k[3], (1, seq_len, 512)).astype(jnp.bfloat16)
    gc = jnp.zeros((1, seq_len, 512), jnp.bfloat16)
    ape = jnp.zeros((128, 512))
    for ratio in (0, 128):
      comp = None
      if ratio:
        comp = te_dsa.compress(kvc, gc, ape, seg, ratio=ratio, coff=1, max_docs_row=8, **self.KW)[0]
      out = te_dsa.sparse_attention(
          q, kv, comp, sink, seg, None, ratio=ratio, window=WINDOW, indexer_topk=0, max_docs_row=8, **self.KW
      )
      start = 0
      for n in lengths:
        sl = slice(start, start + n)
        seg_d = jnp.zeros((1, seq_len), jnp.int32).at[:, :n].set(1)

        def pad(x, sl=sl, n=n):
          return jnp.zeros_like(x).at[:, :n].set(x[:, sl])

        comp_d = None
        if ratio:
          comp_d = te_dsa.compress(pad(kvc), gc, ape, seg_d, ratio=ratio, coff=1, max_docs_row=8, **self.KW)[0]
        out_d = te_dsa.sparse_attention(
            pad(q),
            pad(kv),
            comp_d,
            sink,
            seg_d,
            None,
            ratio=ratio,
            window=WINDOW,
            indexer_topk=0,
            max_docs_row=8,
            **self.KW,
        )
        np.testing.assert_array_equal(np.asarray(out[:, sl], np.float32), np.asarray(out_d[:, :n], np.float32))
        start += n

  @pytest.mark.gpu_only
  def test_indexer_select_packed_equals_alone(self):
    seq_len, dim = 1024, 128
    lengths = [5, 3, 130, 600, 200]  # 3 < ratio: no block; then a padding tail
    seg = jnp.asarray(_segments([lengths], seq_len))
    k = jax.random.split(jax.random.PRNGKey(2), 4)
    q = jax.random.normal(k[0], (1, seq_len, 64, dim)).astype(jnp.bfloat16)
    w = (jax.random.normal(k[1], (1, seq_len, 64)) * 0.1).astype(jnp.float32)
    kvc = jax.random.normal(k[2], (1, seq_len, 2 * dim)).astype(jnp.bfloat16)
    gc = jax.random.normal(k[3], (1, seq_len, 2 * dim)).astype(jnp.bfloat16)
    ape = jnp.zeros((4, 2 * dim))
    kw = {"ratio": 4, "sm_scale": dim**-0.5, "topk": TOPK, "max_docs_row": seq_len, **self.KW}

    def select(q, kvc, gc, w, seg):
      index_k = te_dsa.compress(kvc, gc, ape, seg, ratio=4, coff=2, max_docs_row=seq_len, **self.KW)[0]
      return te_dsa.indexer_select(q, index_k, w, seg, **kw)

    sel = np.asarray(select(q, kvc, gc, w, seg))
    start = 0
    for n in lengths:
      sl = slice(start, start + n)

      def pad(x, sl=sl, n=n):
        return jnp.zeros_like(x).at[:, :n].set(x[:, sl])

      seg_d = jnp.zeros((1, seq_len), jnp.int32).at[:, :n].set(1)
      sel_d = np.asarray(select(pad(q), pad(kvc), pad(gc), pad(w), seg_d))
      np.testing.assert_array_equal(sel[:, sl], sel_d[:, :n])
      visible = (np.arange(n) + 1) // 4
      np.testing.assert_array_equal((sel[0, sl] >= 0).sum(-1), np.minimum(visible, TOPK))
      start += n

  @pytest.mark.gpu_only
  def test_unpacked_global_equals_per_shard(self):
    """Unpacked (TE's dense global API) == the per-shard THD path on the documents' tokens (bit-exact)."""
    rows, seq_len, dim = 3, 1024, 512
    doc_lengths = [seq_len, seq_len, 777]  # the last row has a padding tail
    seg = jnp.asarray(_segments([[n] for n in doc_lengths], seq_len))
    k = jax.random.split(jax.random.PRNGKey(3), 10)
    q = (jax.random.normal(k[0], (rows, seq_len, 64, dim)) * 0.05).astype(jnp.bfloat16)
    kv = jax.random.normal(k[1], (rows, seq_len, dim)).astype(jnp.bfloat16)
    sink = jax.random.normal(k[2], (64,))
    index_q = jax.random.normal(k[3], (rows, seq_len, 64, 128)).astype(jnp.bfloat16)
    w = (jax.random.normal(k[4], (rows, seq_len, 64)) * 0.1).astype(jnp.float32)
    proj = {
        4: [jax.random.normal(k[5 + i], (rows, seq_len, 2 * d)).astype(jnp.bfloat16) for i, d in ((0, 128), (1, dim))]
    }
    proj[128] = [jax.random.normal(k[7 + i], (rows, seq_len, dim)).astype(jnp.bfloat16) for i in range(2)]
    apes = {4: (jnp.ones((4, 256)) * 0.1, jnp.ones((4, 2 * dim)) * 0.1), 128: jnp.ones((128, dim)) * 0.1}

    def run(max_docs_row):
      kw = {"max_docs_row": max_docs_row, **self.KW}
      index_k = te_dsa.compress(proj[4][0], proj[4][0], apes[4][0], seg, ratio=4, coff=2, **kw)[0]
      sel = te_dsa.indexer_select(index_q, index_k, w, seg, ratio=4, sm_scale=128**-0.5, topk=TOPK, **kw)
      res = {"index_k": index_k, "sel": sel}
      for ratio in (0, 4, 128):
        comp = None
        if ratio == 4:
          comp = te_dsa.compress(proj[4][1], proj[4][1], apes[4][1], seg, ratio=4, coff=2, **kw)[0]
        elif ratio:
          comp = te_dsa.compress(*proj[128], apes[128], seg, ratio=128, coff=1, **kw)[0]
        res[f"comp{ratio}"] = comp
        res[f"out{ratio}"] = te_dsa.sparse_attention(
            q, kv, comp, sink, seg, sel if ratio == 4 else None, ratio=ratio, window=WINDOW, indexer_topk=TOPK, **kw
        )
      return jax.tree.map(np.asarray, res)

    dense, shard = run(2), run(3)  # 3 > 2: the per-shard THD path, one document (+ padding) per row
    for name in ("index_k", "comp4", "comp128"):  # rows without padding: identical compressed tables
      np.testing.assert_array_equal(dense[name][:2].astype(np.float32), shard[name][:2].astype(np.float32), name)
    for r, n in enumerate(doc_lengths):  # every row: the document's selections and attention outputs
      for name in ("sel", "out0", "out4", "out128"):
        np.testing.assert_array_equal(
            dense[name][r, :n].astype(np.float32), shard[name][r, :n].astype(np.float32), f"{name} row {r}"
        )
    self.assertTrue(np.isfinite(dense["out4"].astype(np.float32)).all())

  @pytest.mark.gpu_only
  def test_te_sparse_kl_matches_xla(self):
    """`te_dsa_sparse_kl`: TE student loss and gradients (bf16 kernel) vs the XLA indexer KL, unpacked and packed."""
    if not te_dsa.te_sparse_kl_available():
      self.skipTest("cuDNN-frontend lacks indexer_backward_jax(clip_log=...)")
    rows, seq_len = 2, 1024
    k = jax.random.split(jax.random.PRNGKey(4), 6)
    index_q = jax.random.normal(k[0], (rows, seq_len, 64, 128)).astype(jnp.bfloat16)
    index_k = jax.random.normal(k[1], (rows, seq_len // 4, 128)).astype(jnp.bfloat16)
    w = (jax.random.normal(k[2], (rows, seq_len, 64)) * 0.1).astype(jnp.float32)
    q = (jax.random.normal(k[3], (rows, seq_len, 64, 512)) * 0.05).astype(jnp.bfloat16)
    comp = jax.random.normal(k[4], (rows, seq_len // 4, 512)).astype(jnp.bfloat16)
    sm_scale = 128**-0.5
    cases = {2: _segments([[seq_len], [700]], seq_len), 8: _segments([[5, 300, 401, 200], [130, 3, 600]], seq_len)}
    for max_docs_row, seg in cases.items():
      seg = jnp.asarray(seg)
      kw = {"ratio": 4, "max_docs_row": max_docs_row, **self.KW}
      sel = te_dsa.indexer_select(index_q, index_k, w, seg, sm_scale=sm_scale, topk=TOPK, **kw)

      def xla_loss(index_q, index_k, w, seg=seg, sel=sel, kw=kw):
        (k_rows, comp_rows), _, cols = te_dsa.to_row_windows([index_k, comp], sel, seg, **kw)
        return te_dsa.sparse_indexer_kl_loss(
            index_q, k_rows, w, q, comp_rows, cols, seg != 0, index_sm_scale=sm_scale, scaling_factor=1.0
        )

      def te_loss(index_q, index_k, w, seg=seg, sel=sel, kw=kw):
        (_, comp_rows), _, cols = te_dsa.to_row_windows([index_k, comp], sel, seg, **kw)
        target, has_valid = te_dsa.indexer_kl_teacher(q, comp_rows, cols, seg != 0)
        return te_dsa.te_sparse_indexer_kl_loss(
            index_q, index_k, w, sel, target, has_valid, seg, index_sm_scale=sm_scale, scaling_factor=1.0, **kw
        )

      ref, ref_grads = jax.jit(jax.value_and_grad(xla_loss, argnums=(0, 1, 2)))(index_q, index_k, w)
      out, grads = jax.jit(jax.value_and_grad(te_loss, argnums=(0, 1, 2)))(index_q, index_k, w)
      with self.subTest(max_docs_row=max_docs_row):
        self.assertGreater(float(ref), 0.0)
        self.assertLess(abs(float(out) - float(ref)) / float(ref), 1e-4)
        for name, g, g_ref in zip(("d_q", "d_k", "d_w"), grads, ref_grads):
          self.assertLess(_rel(g, g_ref), 1e-2, name)


if __name__ == "__main__":
  unittest.main()
