# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Unit tests for QSA block-sparse FlashAttention Pallas forward and backward kernels."""

import ast
import inspect
from types import SimpleNamespace
import unittest
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
from flax import nnx
import jax
import jax.numpy as jnp
from maxtext.kernels.attention import qsa_bitmap_utils as qbu
from maxtext.kernels.attention import qsa_block_sparse_pallas as qsa_pallas
from maxtext.kernels.attention import qsa_indexer_pallas
from maxtext.m3.models.qwen3_8_flash_next import block_sparse_attention as bsa
from maxtext.m3.models.qwen3_8_flash_next import modeling_qwen3_8_flash_next as m
import numpy as np
import pytest


def _rel_l2(a, b):
  a_f = np.asarray(a, dtype=np.float64)
  b_f = np.asarray(b, dtype=np.float64)
  return float(np.linalg.norm(a_f - b_f) / max(np.linalg.norm(b_f), 1e-30))


class QsaPallasTest(parameterized.TestCase):

  def test_transpose_32x32_bits_exact(self):
    rng = np.random.default_rng(7)
    x = jnp.asarray(rng.integers(0, 2**32, size=(2, 3, 32, 4), dtype=np.uint32))
    xt = qbu.transpose_32x32_bits(x)
    x_np = np.asarray(x)
    xt_np = np.asarray(xt)
    for p in range(32):
      for k in range(32):
        src = (x_np[..., p, :] >> np.uint32(k)) & np.uint32(1)
        dst = (xt_np[..., k, :] >> np.uint32(p)) & np.uint32(1)
        np.testing.assert_array_equal(dst, src)

  @parameterized.product(unpacked=(True, False), b_q=(16, 32), compress_ratio=(4,))
  def test_bitmap_unpack_matches_reference_mask(self, unpacked, b_q, compress_ratio):
    b, s, b_kv = 2, 128, 32
    rng = np.random.default_rng(11 + int(unpacked) + b_q)
    num_blocks = s // compress_ratio
    topk = 8
    sel = jnp.asarray(rng.integers(-1, num_blocks, size=(b, s, topk), dtype=np.int32))
    # Inject duplicate block indices on row 0 to verify carry-free packing.
    sel = sel.at[0, 5, 1].set(sel[0, 5, 0])

    if unpacked:
      seg = jnp.ones((b, s), dtype=jnp.int32)
      doc_start = jnp.zeros((b, s), dtype=jnp.int32)
    else:
      # Include non-4-aligned document starts, inner padding, and tail padding.
      r0 = np.concatenate([np.full(18, 1), np.full(37, 2), np.zeros(7), np.full(s - 62, 3)])
      r1 = np.concatenate([np.full(25, 4), np.zeros(5), np.full(s - 45, 5), np.zeros(15)])
      seg = jnp.asarray(np.stack([r0, r1]), dtype=jnp.int32)
      doc_start = bsa.compute_qsa_doc_start(seg)
    local_pos = jnp.arange(s, dtype=jnp.int32)[None, :] - doc_start

    num_words = (num_blocks + 31) // 32
    packed_blk = bsa.pack_qsa_block_mask_32bit(sel, num_words)
    q_bm, tile_ne = qbu.build_qsa_token_bitmap(
        packed_blk,
        None if unpacked else doc_start,
        compress_ratio=compress_ratio,
        s_kv_pad=s,
        b_q=b_q,
        b_kv=b_kv,
        unpacked=unpacked,
    )

    # Reference full (B, S, S) valid mask matching block_sparse_attention._tile_valid_mask.
    lblk_k = jnp.clip(local_pos // compress_ratio, 0, num_blocks - 1)
    w_idx = lblk_k >> 5
    bit_sh = (lblk_k & 31).astype(jnp.uint32)
    gathered = jnp.take_along_axis(packed_blk, w_idx[:, None, :], axis=-1)
    is_sel_ref = ((gathered >> bit_sh[:, None, :]) & jnp.uint32(1)) != 0
    in_tail_ref = local_pos[:, None, :] >= (((local_pos + 1) // compress_ratio) * compress_ratio)[:, :, None]
    q_ar = jnp.arange(s, dtype=jnp.int32)[None, :, None]
    k_ar = jnp.arange(s, dtype=jnp.int32)[None, None, :]
    causal_ref = k_ar <= q_ar
    same_doc_ref = (seg[:, :, None] == seg[:, None, :]) & (seg[:, :, None] != 0)
    ref_valid = np.asarray(same_doc_ref & causal_ref & (is_sel_ref | in_tail_ref))

    if unpacked:
      seg_q_b = tail_q_b = seg_k_b = lpos_k_b = None
    else:
      tail_start = ((local_pos + 1) // compress_ratio) * compress_ratio
      seg_q_b = qbu.broadcast_q_meta(seg, b_kv)
      tail_q_b = qbu.broadcast_q_meta(tail_start, b_kv)
      seg_k_b = qbu.broadcast_k_meta(seg)
      lpos_k_b = qbu.broadcast_k_meta(local_pos)

    num_qt = s // b_q
    num_kvt = s // b_kv
    for bi in range(b):
      for qi in range(num_qt):
        for kvi in range(num_kvt):
          qs, qe = qi * b_q, (qi + 1) * b_q
          ks, ke = kvi * b_kv, (kvi + 1) * b_kv
          ref_tile = ref_valid[bi, qs:qe, ks:ke]
          if int(tile_ne[bi, qi, kvi]) == 0:
            self.assertFalse(bool(np.any(ref_tile)), msg=f"Skipped non-empty tile ({bi}, {qi}, {kvi})")
          else:
            bm_tile = q_bm[bi, qi, :, ks:ke]
            got_tile = np.asarray(
                qbu.compute_tile_mask(
                    bm_tile,
                    None if unpacked else seg_q_b[bi, qs:qe, :],
                    None if unpacked else tail_q_b[bi, qs:qe, :],
                    None if unpacked else seg_k_b[bi, :, ks:ke],
                    None if unpacked else lpos_k_b[bi, :, ks:ke],
                    jnp.int32(qi),
                    jnp.int32(kvi),
                    b_q=b_q,
                    b_kv=b_kv,
                    compress_ratio=compress_ratio,
                    unpacked=unpacked,
                )
            )
            np.testing.assert_array_equal(got_tile, ref_tile)

  def test_tpu_tile_geometry_128x256_d256_gqa12(self):
    """Exercises production Qwen3.8 QSA tile geometry (b_q=128, b_kv=256, d=256, GQA=12)."""
    b, s, h_q, h_kv, d = 1, 256, 12, 1, 256
    c, topk = 4, 16
    keys = jax.random.split(jax.random.PRNGKey(707), 4)
    q = jax.random.normal(keys[0], (b, s, h_q, d), jnp.float32)
    k = jax.random.normal(keys[1], (b, s, h_kv, d), jnp.float32)
    v = jax.random.normal(keys[2], (b, s, h_kv, d), jnp.float32)
    w = jax.random.normal(keys[3], (b, s, h_q * d), jnp.float32)
    rng = np.random.default_rng(808)
    sel = jnp.asarray(rng.integers(0, s // c, size=(b, s, topk), dtype=np.int32))
    seg = jnp.ones((b, s), dtype=jnp.int32).at[0, 117:].set(2)

    def run(kn):
      def fn(qq, kk, vv):
        return bsa.flash_block_sparse_attention(
            qq, kk, vv, sel, compress_ratio=c, segment_ids=seg, block_q=128, block_kv=256, kernel=kn
        )
      out, vjp = jax.vjp(fn, q, k, v)
      return (out,) + vjp(w)

    ref = jax.jit(lambda: run("jax"))()
    got = jax.jit(lambda: run("pallas"))()
    for name, g_arr, r_arr in zip(("out", "dq", "dk", "dv"), got, ref):
      self.assertLess(_rel_l2(g_arr, r_arr), 1e-4, msg=f"{name} mismatch")

  @parameterized.product(resident_kv=(True, False), fuse_gate=(False, True))
  def test_resident_vs_streaming_and_fused_gate_parity(self, resident_kv, fuse_gate):
    """Verifies single-pass VMEM-resident bwd, streaming split bwd, and fused output_gate."""
    b, s, h_q, h_kv, d = 2, 96, 12, 2, 32
    c, topk = 4, 8
    keys = jax.random.split(jax.random.PRNGKey(909 + int(resident_kv) + 2 * int(fuse_gate)), 5)
    q = jax.random.normal(keys[0], (b, s, h_q, d), jnp.float32)
    k = jax.random.normal(keys[1], (b, s, h_kv, d), jnp.float32)
    v = jax.random.normal(keys[2], (b, s, h_kv, d), jnp.float32)
    gate = jax.random.normal(keys[3], (b, s, h_q * d), jnp.float32)
    w = jax.random.normal(keys[4], (b, s, h_q * d), jnp.float32)
    rng = np.random.default_rng(1010)
    sel = jnp.asarray(rng.integers(0, s // c, size=(b, s, topk), dtype=np.int32))
    seg = jnp.ones((b, s), dtype=jnp.int32).at[0, 35:70].set(2).at[0, 70:].set(0).at[1, 41:].set(2)

    def ref_fn(qq, kk, vv, gg):
      out = bsa.flash_block_sparse_attention(
          qq, kk, vv, sel, compress_ratio=c, segment_ids=seg, block_q=32, block_kv=32, kernel="jax"
      )
      return out * jax.nn.sigmoid(gg) if fuse_gate else out

    def pal_fn(qq, kk, vv, gg):
      return qsa_pallas.flash_block_sparse_attention_pallas(
          qq,
          kk,
          vv,
          sel,
          compress_ratio=c,
          segment_ids=seg,
          output_gate=gg if fuse_gate else None,
          block_q=32,
          block_kv=32,
          resident_kv=resident_kv,
      )

    def eval_fn(fn):
      out, vjp = jax.vjp(fn, q, k, v, gate)
      return (out,) + vjp(w)

    ref_res = jax.jit(lambda: eval_fn(ref_fn))()
    pal_res = jax.jit(lambda: eval_fn(pal_fn))()
    for name, g_arr, r_arr in zip(("out", "dq", "dk", "dv", "dgate"), pal_res, ref_res):
      self.assertLess(_rel_l2(g_arr, r_arr), 1e-4, msg=f"resident={resident_kv} gate={fuse_gate} {name}")

  @parameterized.product(
      dtype=(jnp.float32, jnp.bfloat16),
      mode=("unpacked", "mask_2d", "packed_seg", "both"),
  )
  def test_pallas_fwd_bwd_matches_jax_reference(self, dtype, mode):
    b, s, h_q, h_kv, d = 2, 96, 12, 2, 32
    c, topk = 4, 8
    keys = jax.random.split(jax.random.PRNGKey(101 + int(dtype == jnp.bfloat16)), 5)
    q = jax.random.normal(keys[0], (b, s, h_q, d), jnp.float32).astype(dtype)
    k = jax.random.normal(keys[1], (b, s, h_kv, d), jnp.float32).astype(dtype)
    v = jax.random.normal(keys[2], (b, s, h_kv, d), jnp.float32).astype(dtype)
    w = jax.random.normal(keys[3], (b, s, h_q * d), jnp.float32)

    rng = np.random.default_rng(202)
    num_blocks = s // c
    sel = jnp.asarray(rng.integers(0, num_blocks, size=(b, s, topk), dtype=np.int32))
    # Force sparse empty blocks by keeping only small block indices for early queries and some -1s.
    sel = jnp.where(sel <= (jnp.arange(s)[None, :, None] // c), sel, -1)

    mask_in = (
        jnp.ones((b, s), dtype=jnp.int32).at[0, 82:].set(0).at[1, 88:].set(0)
        if mode in ("mask_2d", "both")
        else None
    )
    seg_in = (
        jnp.ones((b, s), dtype=jnp.int32).at[0, 29:63].set(2).at[0, 63:71].set(0).at[0, 71:].set(3).at[1, 45:].set(2)
        if mode in ("packed_seg", "both")
        else None
    )

    def run(kernel_name):
      def fn(qq, kk, vv):
        return bsa.flash_block_sparse_attention(
            qq,
            kk,
            vv,
            sel,
            compress_ratio=c,
            attention_mask=mask_in,
            segment_ids=seg_in,
            block_q=32,
            block_kv=32,
            kernel=kernel_name,
        )

      out, vjp = jax.vjp(fn, q, k, v)
      dq, dk, dv = vjp(w.astype(out.dtype))
      return out, dq, dk, dv

    ref_out, ref_dq, ref_dk, ref_dv = jax.jit(lambda: run("jax"))()
    got_out, got_dq, got_dk, got_dv = jax.jit(lambda: run("pallas"))()

    for name, g_arr, r_arr in (
        ("out", got_out, ref_out),
        ("dq", got_dq, ref_dq),
        ("dk", got_dk, ref_dk),
        ("dv", got_dv, ref_dv),
    ):
      self.assertTrue(np.all(np.isfinite(np.asarray(g_arr, dtype=np.float32))), msg=f"{name} non-finite")
      tol = 1e-4 if dtype == jnp.float32 else 2.5e-2
      err = _rel_l2(g_arr, r_arr)
      self.assertLess(err, tol, msg=f"{mode} {dtype} {name} rel_l2={err}")

  def test_nondivisible_seq_and_corrupt_index_control(self):
    b, s, h_q, h_kv, d = 2, 70, 6, 1, 32
    c, topk = 4, 5
    keys = jax.random.split(jax.random.PRNGKey(303), 4)
    q = jax.random.normal(keys[0], (b, s, h_q, d), jnp.float32)
    k = jax.random.normal(keys[1], (b, s, h_kv, d), jnp.float32)
    v = jax.random.normal(keys[2], (b, s, h_kv, d), jnp.float32)
    rng = np.random.default_rng(404)
    sel = jnp.asarray(rng.integers(0, s // c, size=(b, s, topk), dtype=np.int32))
    sel_corrupt = jnp.full_like(sel, -1)

    out_ref = bsa.flash_block_sparse_attention(q, k, v, sel, compress_ratio=c, block_q=32, block_kv=32, kernel="jax")
    out_pal = bsa.flash_block_sparse_attention(q, k, v, sel, compress_ratio=c, block_q=32, block_kv=32, kernel="pallas")
    out_bad = bsa.flash_block_sparse_attention(
        q, k, v, sel_corrupt, compress_ratio=c, block_q=32, block_kv=32, kernel="pallas"
    )
    self.assertLess(_rel_l2(out_pal, out_ref), 1e-4)
    self.assertGreater(_rel_l2(out_bad, out_ref), 1e-2)

  def test_end_to_end_qsa_module_parity_fp32(self):
    b, s, emb_dim, budget = 2, 64, 64, 16
    pos = jnp.tile(jnp.arange(s, dtype=jnp.int32), (b, 1))
    args = (emb_dim, 4, 2, 32, 0.25, 10000.0, (2, 1, 1), 2, 1, 32, budget, 4, 1e-6, jnp.float32, jnp.float32)
    mesh = jax.sharding.Mesh(
        np.array(jax.devices()).reshape(len(jax.devices()), 1, 1, 1, 1, 1),
        ("fsdp", "fsdp_transpose", "context", "expert", "tensor", "tensor_sequence"),
    )
    with jax.set_mesh(mesh):
      mod_dense = m.Qwen3_8SparseAttention(*args, attention_kernel="dense", rngs=nnx.Rngs(17))
      mod_pallas = m.Qwen3_8SparseAttention(
          *args, indexer_mask_mode="reshape", attention_kernel="pallas", rngs=nnx.Rngs(17)
      )
      nnx.update(mod_pallas, nnx.state(mod_dense))

      x = jax.random.normal(jax.random.PRNGKey(19), (b, s, emb_dim), jnp.float32)
      seg = jnp.ones((b, s), dtype=jnp.int32).at[0, 22:48].set(2).at[0, 48:].set(0).at[1, 31:].set(2)
      valid = seg != 0

      out_d, blk_d = mod_dense(x, position_ids=pos, segment_ids=seg, return_selected_blocks=True)
      out_p, blk_p = mod_pallas(x, position_ids=pos, segment_ids=seg, return_selected_blocks=True)
      np.testing.assert_array_equal(np.asarray(blk_p), np.asarray(blk_d))
      self.assertLess(_rel_l2(jnp.where(valid[:, :, None], out_p, 0.0), jnp.where(valid[:, :, None], out_d, 0.0)), 1e-4)

      def loss_fn(mod, inp):
        out = mod(inp, position_ids=pos, segment_ids=seg)
        return jnp.sum(jnp.where(valid[:, :, None], out, 0.0) * jnp.linspace(0.1, 1.0, emb_dim))

      _, (gd, dxd) = nnx.value_and_grad(loss_fn, argnums=(0, 1))(mod_dense, x)
      _, (gp, dxp) = nnx.value_and_grad(loss_fn, argnums=(0, 1))(mod_pallas, x)
      self.assertLess(_rel_l2(dxp, dxd), 1e-4)
      self.assertLess(_rel_l2(gp.q_proj.kernel[...], gd.q_proj.kernel[...]), 1e-4)
      self.assertLess(_rel_l2(gp.k_proj.kernel[...], gd.k_proj.kernel[...]), 1e-4)
      self.assertLess(_rel_l2(gp.v_proj.kernel[...], gd.v_proj.kernel[...]), 1e-4)

  def test_outer_scan_remat_compatible(self):
    b, s, h_q, h_kv, d = 1, 64, 4, 2, 32
    keys = jax.random.split(jax.random.PRNGKey(505), 4)
    q = jax.random.normal(keys[0], (2, b, s, h_q, d), jnp.float32)
    k = jax.random.normal(keys[1], (2, b, s, h_kv, d), jnp.float32)
    v = jax.random.normal(keys[2], (2, b, s, h_kv, d), jnp.float32)
    sel = jnp.broadcast_to(jnp.arange(4, dtype=jnp.int32)[None, None, None, :], (2, b, s, 4))

    @jax.checkpoint
    def body(carry, xs):
      qi, ki, vi, si = xs
      out = bsa.flash_block_sparse_attention(
          qi + carry, ki, vi, si, compress_ratio=4, block_q=32, block_kv=32, kernel="pallas"
      ).reshape(b, s, h_q, d)
      return out, out

    def loss(qq, kk, vv):
      _, ys = jax.lax.scan(body, jnp.zeros((b, s, h_q, d), jnp.float32), (qq, kk, vv, sel))
      return jnp.sum(ys**2)

    val, grads = jax.jit(jax.value_and_grad(loss, argnums=(0, 1, 2)))(q, k, v)
    self.assertTrue(np.isfinite(float(val)))
    for g in grads:
      self.assertTrue(np.all(np.isfinite(np.asarray(g))))

  def test_vmem_budget_scales_with_tpu_info(self):
    for cap_mib in (16, 64, 128):
      cap_bytes = cap_mib * 1024 * 1024
      fake_info = SimpleNamespace(vmem_capacity_bytes=cap_bytes, mxu_column_size=256)
      with (
          mock.patch.object(jax, "default_backend", return_value="tpu"),
          mock.patch.object(qbu.pltpu, "get_tpu_info", return_value=fake_info),
      ):
        vmem_limit, max_res = qbu.get_vmem_budget_bytes()
      self.assertEqual(vmem_limit, int(cap_bytes * 0.875))
      self.assertEqual(max_res, vmem_limit // 2)

  def test_vmem_budget_fails_closed_on_live_tpu(self):
    with (
        mock.patch.object(jax, "default_backend", return_value="tpu"),
        mock.patch.object(qbu.pltpu, "get_tpu_info", side_effect=RuntimeError("tpu info unavailable")),
    ):
      with self.assertRaisesRegex(RuntimeError, "tpu info unavailable"):
        qbu.get_vmem_budget_bytes()

  def test_resident_kv_budget_respects_16mib_tpu_v4_non_kv_overhead(self):
    v4_vmem = 16 * 1024 * 1024
    v7x_vmem = 64 * 1024 * 1024
    with mock.patch.object(qbu, "get_vmem_budget_bytes", return_value=(int(v4_vmem * 0.875), int(v4_vmem * 0.875) // 2)):
      self.assertFalse(
          qsa_pallas._use_resident_kv_path(
              4096, 256, jnp.bfloat16, b_q=128, b_kv=256, g_chunk=2, has_gate=True, unpacked=True, resident_kv=None
          )
      )
    with mock.patch.object(
        qbu, "get_vmem_budget_bytes", return_value=(int(v7x_vmem * 0.875), int(v7x_vmem * 0.875) // 2)
    ):
      self.assertTrue(
          qsa_pallas._use_resident_kv_path(
              8192, 256, jnp.bfloat16, b_q=64, b_kv=256, g_chunk=12, has_gate=True, unpacked=True, resident_kv=None
          )
      )

  def test_kernel_modules_do_not_import_m3(self):
    for mod in (qbu, qsa_pallas, qsa_indexer_pallas):
      tree = ast.parse(inspect.getsource(mod))
      for node in ast.walk(tree):
        if isinstance(node, ast.Import):
          for alias in node.names:
            self.assertFalse(alias.name.startswith("maxtext.m3"), msg=f"{mod.__name__} imports {alias.name}")
        elif isinstance(node, ast.ImportFrom) and node.module:
          self.assertFalse(node.module.startswith("maxtext.m3"), msg=f"{mod.__name__} imports from {node.module}")

  def test_gpu_backend_rejects_implicit_interpret_fallback(self):
    with mock.patch.object(jax, "default_backend", return_value="gpu"):
      with self.assertRaisesRegex(ValueError, "requires a TPU backend"):
        qbu.resolve_pallas_interpret(None)

  @pytest.mark.tpu_only
  @unittest.skipUnless(jax.default_backend() == "tpu", "Requires TPU backend")
  def test_tpu_smoke_fwd_bwd_parity(self):
    b, s, h_q, h_kv, d = 1, 256, 4, 2, 128
    keys = jax.random.split(jax.random.PRNGKey(909), 4)
    q = jax.random.normal(keys[0], (b, s, h_q, d), jnp.bfloat16)
    k = jax.random.normal(keys[1], (b, s, h_kv, d), jnp.bfloat16)
    v = jax.random.normal(keys[2], (b, s, h_kv, d), jnp.bfloat16)
    w = jax.random.normal(keys[3], (b, s, h_q * d), jnp.float32)
    sel = jnp.broadcast_to(jnp.arange(16, dtype=jnp.int32)[None, None, :], (b, s, 16))

    def _run(use_pallas):
      def _loss(qq, kk, vv):
        if use_pallas:
          out = qsa_pallas.flash_block_sparse_attention_pallas(
              qq, kk, vv, sel, compress_ratio=4, block_q=64, block_kv=128, interpret=False
          )
        else:
          out = bsa.flash_block_sparse_attention(
              qq, kk, vv, sel, compress_ratio=4, block_q=64, block_kv=128, kernel="jax"
          )
        return jnp.sum(out.astype(jnp.float32) * w), out

      (_, out), grads = jax.value_and_grad(_loss, argnums=(0, 1, 2), has_aux=True)(q, k, v)
      return out, grads

    out_p, grads_p = jax.jit(lambda: _run(True))()
    out_r, grads_r = jax.jit(lambda: _run(False))()
    self.assertLess(_rel_l2(out_p, out_r), 2e-2)
    for gp, gr in zip(grads_p, grads_r):
      self.assertLess(_rel_l2(gp, gr), 3e-2)

  def test_pallas_indexer_compact_bitmap_size_and_multichunk_ties(self):
    # S=256, c=4 -> m_blocks=64, tri_chunk=32 in interpret -> 2 chunks with cross-chunk ties.
    b, s, h_idx, d_idx, c, k_top = 1, 256, 2, 32, 4, 16
    m_blocks = s // c
    keys = jax.random.split(jax.random.PRNGKey(7051), 2)
    q_rot = jax.random.normal(keys[0], (b, s, h_idx, d_idx), jnp.float32)
    bk = jax.random.normal(keys[1], (b, m_blocks, d_idx), jnp.float32)
    # Inject exact ties across chunk boundary (blocks 20..40 share identical keys).
    bk = bk.at[:, 20:41, :].set(bk[:, 20:21, :])
    gs = jnp.broadcast_to(jnp.arange(0, s, c, dtype=jnp.int32)[None, :], (b, m_blocks))
    bv = jnp.ones((b, m_blocks), dtype=jnp.bool_)
    bs = jnp.ones((b, m_blocks), dtype=jnp.int32)
    seg = jnp.ones((b, s), dtype=jnp.int32)
    ds = jnp.zeros((b, s), dtype=jnp.int32)

    bm_u8, meta_u8 = qsa_indexer_pallas.qsa_indexer_bitmap_pallas(
        q_rot, bk, gs, bv, bs, seg, ds, None,
        k_top=k_top, compress_ratio=c, b_q=64, b_kv=64, unpacked=True, interpret=True,
    )
    self.assertIsNone(meta_u8)
    self.assertEqual(bm_u8.dtype, jnp.uint8)
    self.assertEqual(bm_u8.shape, (b, s // 64, 8, m_blocks))
    self.assertEqual(bm_u8.nbytes, b * s * s // 32)

    bm_u16, _ = qsa_indexer_pallas.qsa_indexer_bitmap_pallas(
        q_rot, bk, gs, bv, bs, seg, ds, None,
        k_top=k_top, compress_ratio=c, b_q=128, b_kv=64, unpacked=True, interpret=True,
    )
    self.assertEqual(bm_u16.dtype, jnp.uint16)
    self.assertEqual(bm_u16.nbytes, b * s * s // 32)

    # Bit-exact comparison against reference lax.top_k with lowest-index tie-breaking.
    raw = jnp.einsum("bthd,bmd->bthm", q_rot, bk)
    scores = jnp.sum(jax.nn.relu(raw), axis=2)
    valid = (gs + c - 1)[:, None, :] <= jnp.arange(s)[None, :, None]
    top_vals, top_idx = jax.lax.top_k(jnp.where(valid, scores, -1e9), k_top)
    sel = jnp.where(top_vals > -1e8, top_idx, -1)
    pbm_ref = qbu.pack_qsa_block_mask_32bit(sel, max(1, (m_blocks + 31) // 32))
    q_bm_ref, ne_ref = qbu.build_qsa_token_bitmap(
        pbm_ref, None, compress_ratio=c, s_kv_pad=s, b_q=64, b_kv=64, q_tile_offset=jnp.int32(0), unpacked=True
    )
    q_bm_ref_t = q_bm_ref.reshape(b, s // 64, 8, s // 64, 64).transpose(0, 1, 3, 2, 4)
    q_bm_got_t, ne_got = qbu.expand_compact_block_bitmap_to_token_tiles(
        bm_u8, None, s=s, compress_ratio=c, b_q=64, b_kv=64, q_tile_offset=jnp.int32(0), unpacked=True
    )
    np.testing.assert_array_equal(np.asarray(q_bm_got_t), np.asarray(q_bm_ref_t))
    np.testing.assert_array_equal(np.asarray(ne_got), np.asarray(ne_ref))

  def test_pallas_indexer_vmem_limit_accepts_16k_rejects_64k(self):
    v7x_vmem = 64 * 1024 * 1024
    v7x_budget = (int(v7x_vmem * 0.875), int(v7x_vmem * 0.875) // 2)
    with mock.patch.object(qbu, "get_vmem_budget_bytes", return_value=v7x_budget):
      self.assertTrue(
          qsa_indexer_pallas.can_use_pallas_indexer(16384, 4, 128, 512, 64, 256, h_idx=4, act_bytes=2, interpret=False)
      )
      self.assertFalse(
          qsa_indexer_pallas.can_use_pallas_indexer(65536, 4, 128, 512, 64, 256, h_idx=4, act_bytes=2, interpret=False)
      )

  def test_pallas_indexer_negative_zero_and_strict_precomputed_validation(self):
    b, s, h_idx, d_idx, c, k_top = 1, 64, 2, 32, 4, 4
    m_blocks = s // c
    q_rot = jnp.full((b, s, h_idx, d_idx), -0.0, dtype=jnp.float32)
    bk = jnp.zeros((b, m_blocks, d_idx), dtype=jnp.float32)
    gs = jnp.broadcast_to(jnp.arange(0, s, c, dtype=jnp.int32)[None, :], (b, m_blocks))
    bv = jnp.ones((b, m_blocks), dtype=jnp.bool_)
    bs = jnp.ones((b, m_blocks), dtype=jnp.int32)
    seg = jnp.ones((b, s), dtype=jnp.int32)
    ds = jnp.zeros((b, s), dtype=jnp.int32)
    bm_u8, _ = qsa_indexer_pallas.qsa_indexer_bitmap_pallas(
        q_rot, bk, gs, bv, bs, seg, ds, None,
        k_top=k_top, compress_ratio=c, b_q=32, b_kv=32, unpacked=True, interpret=True,
    )
    self.assertGreater(int(jnp.sum(bm_u8 != 0)), 0)

    # Strict validation rejects unaligned s (pad_len != 0) and wrong shape/dtype.
    q = jnp.zeros((1, 70, 4, 32), jnp.float32)
    k = jnp.zeros((1, 70, 2, 32), jnp.float32)
    v = jnp.zeros((1, 70, 2, 32), jnp.float32)
    sel = jnp.zeros((1, 70, 1), jnp.int32)
    with self.assertRaisesRegex(ValueError, "pad_len"):
      qsa_pallas.flash_block_sparse_attention_pallas(
          q, k, v, sel, compress_ratio=4, precomputed_bitmap=(bm_u8, None), block_q=32, block_kv=32, interpret=True
      )
    q64 = jnp.zeros((1, 64, 4, 32), jnp.float32)
    k64 = jnp.zeros((1, 64, 2, 32), jnp.float32)
    v64 = jnp.zeros((1, 64, 2, 32), jnp.float32)
    sel64 = jnp.zeros((1, 64, 1), jnp.int32)
    with self.assertRaisesRegex(ValueError, "precomputed_bitmap mismatch"):
      qsa_pallas.flash_block_sparse_attention_pallas(
          q64, k64, v64, sel64, compress_ratio=4,
          precomputed_bitmap=(bm_u8.astype(jnp.uint32), None), block_q=32, block_kv=32, interpret=True
      )

  def test_end_to_end_qsa_module_with_fused_indexer_dim128(self):
    b, s, emb_dim, budget = 2, 64, 128, 16
    pos = jnp.tile(jnp.arange(s, dtype=jnp.int32), (b, 1))
    args = (emb_dim, 4, 2, 32, 0.25, 10000.0, (2, 1, 1), 2, 1, 128, budget, 4, 1e-6, jnp.float32, jnp.float32)
    mesh = jax.sharding.Mesh(
        np.array(jax.devices()).reshape(len(jax.devices()), 1, 1, 1, 1, 1),
        ("fsdp", "fsdp_transpose", "context", "expert", "tensor", "tensor_sequence"),
    )
    with jax.set_mesh(mesh):
      mod_dense = m.Qwen3_8SparseAttention(*args, attention_kernel="dense", rngs=nnx.Rngs(29))
      mod_pallas = m.Qwen3_8SparseAttention(*args, attention_kernel="pallas", rngs=nnx.Rngs(29))
      nnx.update(mod_pallas, nnx.state(mod_dense))

      x = jax.random.normal(jax.random.PRNGKey(31), (b, s, emb_dim), jnp.float32)
      seg = jnp.ones((b, s), dtype=jnp.int32).at[0, 22:48].set(2).at[0, 48:].set(0).at[1, 31:].set(2)
      valid = seg != 0

      def loss_fn(mod, inp):
        out = mod(inp, position_ids=pos, segment_ids=seg)
        return jnp.sum(jnp.where(valid[:, :, None], out, 0.0) * jnp.linspace(0.1, 1.0, emb_dim)), out

      (_, out_d), (gd, dxd) = nnx.value_and_grad(loss_fn, argnums=(0, 1), has_aux=True)(mod_dense, x)
      (_, out_p), (gp, dxp) = nnx.value_and_grad(loss_fn, argnums=(0, 1), has_aux=True)(mod_pallas, x)
      self.assertLess(_rel_l2(jnp.where(valid[:, :, None], out_p, 0.0), jnp.where(valid[:, :, None], out_d, 0.0)), 1e-4)
      self.assertLess(_rel_l2(dxp, dxd), 1e-4)
      self.assertLess(_rel_l2(gp.q_proj.kernel[...], gd.q_proj.kernel[...]), 1e-4)
      self.assertLess(_rel_l2(gp.k_proj.kernel[...], gd.k_proj.kernel[...]), 1e-4)
      self.assertLess(_rel_l2(gp.v_proj.kernel[...], gd.v_proj.kernel[...]), 1e-4)


if __name__ == "__main__":
  absltest.main()
