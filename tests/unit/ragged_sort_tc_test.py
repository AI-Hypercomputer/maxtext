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

"""Correctness tests for the TensorCore ragged sort / unsort (ring_ragged_sort_tc, ring_ragged_unsort_tc).

Each expert-parallel shard's TC sort + unsort is compared, in value and in gradients w.r.t. the tokens and the
routing weights, against a pure-JAX reference of the same truncated-buffer semantics:

  buf[i] = x[order[start + i] // topk]                for i < count, else 0
  y[t]   = sum_{i < count, order[start+i]//topk == t} w[order[start + i]] * f(buf)[i]

where `order` is the stable argsort of the flat expert ids, `[start, end)` is the shard's slot window and
`count = min(end - start, buffer_size)`.
"""

import functools

from absl.testing import absltest
from absl.testing import parameterized
import jax
import jax.numpy as jnp
from jax.sharding import Mesh, PartitionSpec as P
import numpy as np
import pytest

from maxtext.kernels.ragged import ragged_sort_tc


def _reference_sort_unsort(x, topk_indices, w, f, *, num_experts, topk, shard_idx, ep_size, buffer_size):
  """Pure-JAX reference of one shard's truncated ragged sort -> f -> weighted unsort."""
  n_tok = x.shape[0]
  flat = topk_indices.reshape(-1).astype(jnp.int32)
  n = flat.shape[0]
  order = jnp.argsort(flat, stable=True).astype(jnp.int32)
  group_sizes = jnp.bincount(flat, length=num_experts)
  offsets = jnp.concatenate([jnp.zeros((1,), jnp.int32), jnp.cumsum(group_sizes).astype(jnp.int32)])
  local = num_experts // ep_size
  start = offsets[shard_idx * local]
  end = offsets[(shard_idx + 1) * local]
  cap = min(buffer_size, n)
  count = jnp.minimum(end - start, cap)
  rows = jax.lax.dynamic_slice_in_dim(jnp.pad(order, (0, cap)), start, cap)
  valid = jnp.arange(cap) < count
  tok = jnp.where(valid, rows // topk, 0)
  buf = jnp.where(valid[:, None], x[tok], jnp.zeros((), x.dtype))
  h = f(buf)
  w_rows = jnp.where(valid, w.reshape(-1)[jnp.where(valid, rows, 0)], 0.0)
  scaled = (h.astype(jnp.float32) * w_rows[:, None]).astype(h.dtype)
  y = jnp.zeros((n_tok, x.shape[1]), jnp.float32).at[tok].add(jnp.where(valid[:, None], scaled, 0).astype(jnp.float32))
  return buf, group_sizes, y.astype(x.dtype)


class RaggedSortTcTest(parameterized.TestCase):
  """TC ragged sort vs a pure-JAX reference, per expert-parallel shard."""

  @classmethod
  def tearDownClass(cls):
    for attr in ("_ref_cache", "_run_cache"):
      if hasattr(cls, attr):
        delattr(cls, attr)
    super().tearDownClass()

  def setUp(self):
    super().setUp()
    if not any(d.platform == "tpu" for d in jax.devices()):
      self.skipTest("The TC ragged sort kernels require TPU.")

  def _run(
      self,
      *,
      num_tokens=256,
      hidden=256,
      num_experts=16,
      topk=4,
      buffer_factor=1.5,
      gather_block_size=64,
      reduce_block_size=64,
      flatten_block_size=0,
      mask_padding=True,
      dtype=jnp.bfloat16,
      skewed=False,
      prescaled=False,
      keep_3d=False,
      tokens_3d=False,
      window_routing=False,
  ):
    """Runs the TC sort -> f -> unsort per shard and checks it against the reference.

    Returns:
      (counts, cap, TC outputs dict of buf, group_sizes, y, count, dh, dx and dw).
    """
    run_key = (
        num_tokens,
        hidden,
        num_experts,
        topk,
        buffer_factor,
        jnp.dtype(dtype),
        gather_block_size,
        reduce_block_size,
        mask_padding,
        flatten_block_size,
        skewed,
        prescaled,
        keep_3d,
        tokens_3d,
        window_routing,
    )
    run_cache = getattr(self.__class__, "_run_cache", {})
    if run_key in run_cache:
      return run_cache[run_key]

    devices = jax.devices()
    ep_size = max(d for d in (8, 4, 2, 1) if len(devices) % d == 0 and num_experts % d == 0)
    mesh = Mesh(np.asarray(devices[:ep_size]), ("expert",))
    n = num_tokens * topk
    buffer_size = int(buffer_factor * n / ep_size)

    k_x, k_e, k_w, k_m, k_ct = jax.random.split(jax.random.PRNGKey(0), 5)
    x = jax.random.normal(k_x, (num_tokens, hidden), jnp.float32).astype(dtype)
    if skewed:
      # Concentrate traffic on the first experts so some shards overflow the buffer and others get few rows.
      logits = jax.random.normal(k_e, (num_tokens, num_experts)) - 0.5 * jnp.arange(num_experts)
    else:
      logits = jax.random.normal(k_e, (num_tokens, num_experts))
    _, topk_indices = jax.lax.top_k(logits, topk)
    topk_indices = topk_indices.astype(jnp.int32)
    w = jax.random.uniform(k_w, (num_tokens, topk), jnp.float32)
    m = jax.random.normal(k_m, (hidden,), jnp.float32)
    ct = jax.random.normal(k_ct, (ep_size, num_tokens, hidden), jnp.float32)

    def f(buf):
      # Row-wise nonlinearity standing in for the expert MLP (works for 2D and 3D-layout buffers).
      return jnp.tanh(buf.astype(jnp.float32) * m.reshape(buf.shape[1:])).astype(buf.dtype)

    def tc_shard(x, topk_indices, w, dh_zero):
      if tokens_3d:
        # moe_tc_ragged_3d_dispatch: tokens arrive (and the combine leaves) in the (N, hidden // 128, 128) layout.
        x = x.reshape(x.shape[0], -1, 128)
      buf, group_sizes, _, routing = ragged_sort_tc.ring_ragged_sort_tc(
          x,
          topk_indices,
          num_experts,
          topk,
          "expert",
          ep_size,
          buffer_size,
          gather_block_size=gather_block_size,
          reduce_block_size=reduce_block_size,
          mask_padding=mask_padding,
          flatten_block_size=flatten_block_size,
          keep_3d=keep_3d,
          window_routing=window_routing,
      )
      h = f(buf)
      if prescaled:
        # Routing weights applied to the buffer rows (as on the expert activation), then an unweighted combine.
        w_rows = ragged_sort_tc.tc_buffer_row_weights(routing, w.reshape(-1), buf.shape[0])
        h = (h.astype(jnp.float32) * w_rows.reshape(-1, *([1] * (h.ndim - 1)))).astype(h.dtype)

      h = h + dh_zero[0].reshape(h.shape)
      y = ragged_sort_tc.ring_ragged_unsort_tc(
          h,
          routing,
          topk,
          w.reshape(-1),
          gather_block_size=gather_block_size,
          mask_padding=mask_padding,
          flatten_block_size=flatten_block_size,
          prescaled=prescaled,
          out_3d=tokens_3d,
      )
      if tokens_3d:
        assert y.ndim == 3, y.shape
      y = y.reshape(y.shape[0], -1)
      count = routing.count
      return (
          y[None],
          buf.reshape(buf.shape[0], -1)[None],
          group_sizes[None],
          count[None],
      )

    def ref_shard(x, topk_indices, w):
      shard_idx = jax.lax.axis_index("expert")
      buf, group_sizes, y = _reference_sort_unsort(
          x,
          topk_indices,
          w,
          f,
          num_experts=num_experts,
          topk=topk,
          shard_idx=shard_idx,
          ep_size=ep_size,
          buffer_size=buffer_size,
      )
      return buf[None], group_sizes[None], y[None]

    rep = P()
    shard = P("expert")
    tc_fn = jax.shard_map(tc_shard, mesh=mesh, in_specs=(rep, rep, rep, shard), out_specs=(shard,) * 4, check_vma=False)
    ref_fn = jax.shard_map(
        ref_shard, mesh=mesh, in_specs=(rep, rep, rep), out_specs=(shard, shard, shard), check_vma=False
    )

    def tc_loss(x, w, dh_zero):
      y, buf, group_sizes, count = tc_fn(x, topk_indices, w, dh_zero)
      return jnp.sum(y.astype(jnp.float32) * ct), (buf, group_sizes, y, count)

    def ref_loss(x, w):
      buf, group_sizes, y = ref_fn(x, topk_indices, w)
      return jnp.sum(y.astype(jnp.float32) * ct), (buf, group_sizes, y)

    ref_key = (ep_size, num_tokens, hidden, num_experts, topk, buffer_factor, jnp.dtype(dtype), skewed)
    ref_cache = getattr(self.__class__, "_ref_cache", {})

    with jax.set_mesh(mesh):
      dh_zero = jnp.zeros((ep_size, buffer_size, hidden), dtype=dtype)
      (loss_tc, (buf_tc, gs_tc, y_tc, count_tc)), (dx_tc, dw_tc, dh_tc) = jax.jit(
          jax.value_and_grad(tc_loss, argnums=(0, 1, 2), has_aux=True)
      )(x, w, dh_zero)
      if ref_key not in ref_cache:
        (loss_ref, (buf_ref, gs_ref, y_ref)), (dx_ref, dw_ref) = jax.jit(
            jax.value_and_grad(ref_loss, argnums=(0, 1), has_aux=True)
        )(x, w)
        ref_cache[ref_key] = jax.device_get((buf_ref, gs_ref, y_ref, loss_ref, dx_ref, dw_ref))
        setattr(self.__class__, "_ref_cache", ref_cache)
      buf_ref, gs_ref, y_ref, loss_ref, dx_ref, dw_ref = ref_cache[ref_key]

    np.testing.assert_array_equal(np.asarray(gs_tc), np.asarray(gs_ref))
    # The gather is an exact copy; rows past count are zero with mask_padding (also with keep_3d), otherwise
    # unspecified. The same holds for the unsort-input cotangent (also a TC gather).
    for s in range(ep_size):
      c = int(count_tc[s])
      rows = slice(None) if mask_padding else slice(0, c)
      np.testing.assert_array_equal(
          np.asarray(buf_tc[s][rows].astype(jnp.float32)), np.asarray(buf_ref[s][rows].astype(jnp.float32))
      )
      if mask_padding:
        np.testing.assert_array_equal(np.asarray(dh_tc[s][c:].astype(jnp.float32)), 0.0)
    tol = {"rtol": 2e-2, "atol": 2e-2} if dtype == jnp.bfloat16 else {"rtol": 1e-5, "atol": 1e-5}
    np.testing.assert_allclose(np.asarray(y_tc, np.float32), np.asarray(y_ref, np.float32), **tol)
    np.testing.assert_allclose(float(loss_tc), float(loss_ref), rtol=tol["rtol"])
    for g_tc, g_ref in ((dx_tc, dx_ref), (dw_tc, dw_ref)):
      g_ref = np.asarray(g_ref, np.float32)
      atol = tol["atol"] * max(1.0, float(np.max(np.abs(g_ref))))
      np.testing.assert_allclose(np.asarray(g_tc, np.float32), g_ref, rtol=tol["rtol"], atol=atol)
    outputs = {"buf": buf_tc, "group_sizes": gs_tc, "y": y_tc, "count": count_tc, "dh": dh_tc, "dx": dx_tc, "dw": dw_tc}
    result = (np.asarray(count_tc), buffer_size, jax.tree.map(np.asarray, outputs))
    run_cache[run_key] = result
    setattr(self.__class__, "_run_cache", run_cache)
    return result

  @pytest.mark.tpu_only
  @parameterized.named_parameters(
      ("bf16", jnp.bfloat16),
  )
  def test_sort_unsort(self, dtype):
    self._run(dtype=dtype)

  @pytest.mark.tpu_only
  def test_sort_unsort_truncated_buffer(self):
    """Skewed routing with a small buffer: some shards drop slots past the buffer."""
    counts, buffer_size, _ = self._run(buffer_factor=0.75, skewed=True)
    self.assertTrue(np.any(counts == buffer_size), msg=f"expected an overflowing shard, got counts {counts}")

  @pytest.mark.tpu_only
  def test_sort_unsort_no_mask_padding(self):
    self._run(mask_padding=False, skewed=True)

  @pytest.mark.tpu_only
  @parameterized.named_parameters(
      ("flatten_64", 64),
  )
  def test_sort_unsort_flatten(self, flatten_block_size):
    self._run(flatten_block_size=flatten_block_size, skewed=True)

  @pytest.mark.tpu_only
  @parameterized.named_parameters(
      ("large_blocks", 128, 128),
  )
  def test_sort_unsort_block_sizes(self, gather_block_size, reduce_block_size):
    self._run(gather_block_size=gather_block_size, reduce_block_size=reduce_block_size, skewed=True)

  @pytest.mark.tpu_only
  def test_sort_unsort_dsv3_hidden(self):
    """DeepSeek-V3 hidden size (7168 = 56 x 128) with top-8 routing."""
    self._run(num_tokens=256, hidden=7168, num_experts=32, topk=8, buffer_factor=1.25, skewed=True)

  @pytest.mark.tpu_only
  @parameterized.named_parameters(
      ("truncated_flatten", {"buffer_factor": 0.75, "flatten_block_size": 64}),
  )
  def test_sort_unsort_prescaled(self, kwargs):
    """Routing weights applied to the buffer rows (moe_tc_ragged_weights_on_activation) + unweighted unsort."""
    self._run(prescaled=True, skewed=True, **kwargs)

  @pytest.mark.tpu_only
  @parameterized.named_parameters(
      ("default", {}),
      (
          "f32_truncated_prescaled",
          {"dtype": jnp.float32, "buffer_factor": 0.75, "prescaled": True},
      ),
  )
  def test_sort_unsort_keep_3d(self, kwargs):
    """moe_tc_ragged_3d_gmm: the sorted buffer stays in the (cap, hidden // 128, 128) layout."""
    self._run(keep_3d=True, skewed=True, **kwargs)

  @pytest.mark.tpu_only
  @parameterized.named_parameters(
      ("keep_3d_prescaled_truncated", {"keep_3d": True, "prescaled": True, "buffer_factor": 0.75}),
      ("2d_buffer_flatten", {"flatten_block_size": 64}),
      (
          "dsv3_hidden",
          {"keep_3d": True, "num_tokens": 256, "hidden": 7168, "num_experts": 32, "topk": 8, "buffer_factor": 1.25},
      ),
  )
  def test_sort_unsort_tokens_3d(self, kwargs):
    """moe_tc_ragged_3d_dispatch: 3D-layout token input / combine output (and their cotangents)."""
    self._run(tokens_3d=True, skewed=True, **kwargs)

  @pytest.mark.tpu_only
  @parameterized.named_parameters(
      ("2d_truncated", {"buffer_factor": 0.75}),
      ("tokens_3d_prescaled", {"keep_3d": True, "tokens_3d": True, "prescaled": True, "buffer_factor": 0.75}),
  )
  def test_sort_unsort_window_routing(self, kwargs):
    """moe_tc_window_routing matches the reference and is bit-identical to window_routing=False."""
    _, _, off = self._run(skewed=True, **kwargs)
    _, _, on = self._run(window_routing=True, skewed=True, **kwargs)
    for name in ("group_sizes", "count", "y", "dx", "dw"):
      np.testing.assert_array_equal(on[name], off[name], err_msg=name)
    # Buffer rows (and their cotangent) past count are unspecified without mask_padding.
    for s, c in enumerate(off["count"]):
      rows = slice(None) if kwargs.get("mask_padding", True) else slice(0, int(c))
      for name in ("buf", "dh"):
        np.testing.assert_array_equal(on[name][s][rows], off[name][s][rows], err_msg=f"{name}[{s}]")


class RaggedGatherReduceTcTest(parameterized.TestCase):
  """TC ragged gather-reduce vs a float32 scatter-add of the valid rows in buffer order."""

  def setUp(self):
    super().setUp()
    if not any(d.platform == "tpu" for d in jax.devices()):
      self.skipTest("The TC ragged gather-reduce kernel requires TPU.")

  @pytest.mark.tpu_only
  @parameterized.named_parameters(
      ("block_896", 896, (0, 1, 37, 300, 1500, 6000, 16381)),
      ("block_128", 128, (0, 5, 600, 16381)),
  )
  def test_gather_reduce_block_token_counts(self, block_size, counts):
    """Bitwise result over blocks of many token counts, with VMEM buffers reused from earlier blocks."""
    num_out_tokens, top_k, start = 4096, 4, 3
    n = num_out_tokens * top_k
    perm = jax.random.permutation(jax.random.PRNGKey(0), n).astype(jnp.int32)
    indices = perm // top_k
    x_valid = jax.random.normal(jax.random.PRNGKey(1), (n, 16, 128), jnp.float32).astype(jnp.bfloat16)
    gather_reduce = jax.jit(
        functools.partial(ragged_sort_tc.tc.ragged_gather_reduce_tc, num_out_tokens=num_out_tokens, top_k=top_k)
    )
    covered = 0
    for count in counts:
      # Rows past count are NaN: the kernel must never read them.
      x = jnp.where((jnp.arange(n) < count)[:, None, None], x_valid, jnp.nan)
      meta = ragged_sort_tc.tc.ragged_gather_reduce_tc_metadata(indices, start, count, top_k=top_k, block_size=block_size)
      out = gather_reduce(x, meta)
      expected = np.zeros((num_out_tokens, 16, 128), np.float32)
      np.add.at(expected, np.asarray(indices)[start : start + count], np.asarray(x[:count], np.float32))
      np.testing.assert_array_equal(
          np.asarray(out).view(np.uint16), expected.astype(jnp.bfloat16).view(np.uint16), err_msg=f"count={count}"
      )
      blocks = np.asarray(meta.blocks)
      for num_tokens in blocks[4::4][: blocks[0]]:
        covered |= int(num_tokens)
    # A block holds at most block_size - top_k tokens. Some block's token count sets each bit of that, so every
    # static zeroing chunk size runs.
    self.assertEqual(covered, (1 << (block_size - top_k).bit_length()) - 1)


class RaggedSortTcWindowCpuTest(parameterized.TestCase):
  """CPU tests for moe_tc_window_routing: packed sort, windowed combine metadata and row weights."""

  @parameterized.parameters((8, 4), (1 << 20, 1 << 12), (1 << 20, 1 << 13))
  def test_packed_stable_sort(self, n, max_key):
    """The packed uint32 sort (and its tuple-sort fallback when it does not fit 32 bits) is a stable sort."""
    key = jax.random.randint(jax.random.PRNGKey(0), (n,), 0, max_key + 1, dtype=jnp.int32)
    sorted_key, positions = ragged_sort_tc.tc.packed_stable_sort(key, max_key)
    expected = np.argsort(np.asarray(key), kind="stable")
    np.testing.assert_array_equal(np.asarray(positions), expected)
    np.testing.assert_array_equal(np.asarray(sorted_key), np.asarray(key)[expected])

  def test_packed_stable_sort_logs_fallback(self):
    """The tuple-sort fallback (20 position bits + 14 key bits > 32) is logged once per shape."""
    ragged_sort_tc.tc._warn_packed_sort_fallback.cache_clear()  # pylint: disable=protected-access
    key = jnp.zeros((1 << 20,), jnp.int32)
    with self.assertLogs(level="WARNING") as logs:
      ragged_sort_tc.tc.packed_stable_sort(key, 1 << 13)
      ragged_sort_tc.tc.packed_stable_sort(key, 1 << 13)
    self.assertLen(logs.output, 1)
    self.assertIn("falling back to the (key, position) tuple sort", logs.output[0])

  @parameterized.parameters(48, 45)
  def test_windowed_metadata_and_unique_row_weights(self, cap):
    num_tokens, topk, num_experts, block_size = 32, 4, 8, 64
    topk_indices = jax.random.randint(jax.random.PRNGKey(0), (num_tokens, topk), 0, num_experts, dtype=jnp.int32)
    weights = jax.random.uniform(jax.random.PRNGKey(1), (num_tokens, topk), dtype=jnp.float32)
    order = jnp.argsort(topk_indices.reshape(-1), stable=True).astype(jnp.int32)
    start = jnp.int32(16)
    count = jnp.int32(min(36, cap))

    full_tokens = order // topk
    meta_full = ragged_sort_tc.tc.ragged_gather_reduce_tc_metadata(
        full_tokens, start, count, top_k=topk, block_size=block_size
    )
    window_order = jax.lax.dynamic_slice_in_dim(jnp.pad(order, (0, cap)), start, cap, axis=0)
    window_tokens = window_order // topk
    meta_win = ragged_sort_tc.tc.ragged_gather_reduce_tc_metadata(
        window_tokens, 0, count, top_k=topk, block_size=block_size, num_out_tokens=num_tokens, packed_sort=True
    )
    n_valid = int(count)
    np.testing.assert_array_equal(np.asarray(meta_win.src_rows)[:n_valid], np.asarray(meta_full.src_rows)[:n_valid])
    np.testing.assert_array_equal(np.asarray(meta_win.tokens)[:n_valid], np.asarray(meta_full.tokens)[:n_valid])
    # The windowed metadata passes the combine kernel's layout check (traced only, not run).
    jax.eval_shape(
        functools.partial(ragged_sort_tc.tc.ragged_gather_reduce_tc, num_out_tokens=num_tokens, top_k=topk),
        jax.ShapeDtypeStruct((cap, 1, 128), jnp.float32),
        meta_win,
    )

    def routing(slot_order, tokens, routing_start, meta, windowed):
      return ragged_sort_tc.TcRouting(
          token_ids_sorted=tokens,
          slot_order=slot_order,
          start=routing_start,
          count=count,
          reduce_meta=meta,
          num_out_tokens=num_tokens,
          windowed=windowed,
      )

    routing_full = routing(order, full_tokens, start, meta_full, False)
    routing_win = routing(window_order, window_tokens, jnp.int32(0), meta_win, True)

    def row_weights_loss(r, w):
      return jnp.sum(ragged_sort_tc.tc_buffer_row_weights(r, w.reshape(-1), cap) * jnp.arange(cap))

    w_full, g_full = jax.value_and_grad(functools.partial(row_weights_loss, routing_full))(weights)
    w_win, g_win = jax.value_and_grad(functools.partial(row_weights_loss, routing_win))(weights)
    np.testing.assert_allclose(np.asarray(w_win), np.asarray(w_full), rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(np.asarray(g_win), np.asarray(g_full), rtol=1e-6, atol=1e-6)


if __name__ == "__main__":
  absltest.main()
