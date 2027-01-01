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

"""Unit tests for `mla_qkv_up_bwd_kernels` including remainder-row chunking."""

from absl.testing import absltest
from absl.testing import parameterized
import jax
import jax.numpy as jnp
import numpy as np

from maxtext.experimental.lineage import mla_qkv_up_bwd_kernels as kernels

_DIMS = kernels.QkvUpBwdDims(
    qk_head_dim=128,
    rope_head_dim=64,
    v_head_dim=128,
    softmax_scale=0.125,
    eps=1e-6,
    act_scale=0.5,
    act_qtype=jnp.float8_e4m3fn,
    weight_scale=0.5,
)


def _rms_norm_ref(x: jax.Array, scale: jax.Array, eps: float) -> jax.Array:
  x_f32 = x.astype(jnp.float32)
  mean2 = jnp.mean(x_f32 * x_f32, axis=-1, keepdims=True)
  y = (x_f32 * jax.lax.rsqrt(mean2 + eps)).astype(jnp.bfloat16)
  return (y.astype(jnp.float32) * scale.astype(jnp.float32)).astype(jnp.bfloat16)


def _static_quantize_ref(x: jax.Array, dims: kernels.QkvUpBwdDims) -> jax.Array:
  fmax = float(jnp.finfo(dims.act_qtype).max)
  return jnp.clip(x.astype(jnp.float32) / dims.act_scale, -fmax, fmax).astype(dims.act_qtype)


def _dgrad_ref(
    dq: jax.Array,
    dk: jax.Array,
    dv: jax.Array,
    kv_down: jax.Array,
    kv_norm_scale: jax.Array,
    cos_sin: jax.Array,
    wq_up: jax.Array,
    wk_up: jax.Array,
    wv_up: jax.Array,
    *,
    dims: kernels.QkvUpBwdDims,
    block_t: int,
    block_n: int,
) -> tuple[jax.Array, ...]:
  """Pure-JAX reference matching `qkv_up_dgrad`'s per-tile quantization and STE."""
  batch, num_heads, num_tokens, d = dq.shape
  qk, r, v = dims.qk_head_dim, dims.rope_head_dim, dims.v_head_dim
  half = r // 2
  cq_dim, ckv_dim = wq_up.shape[1], wk_up.shape[1]
  num_t, num_n = num_tokens // block_t, num_heads // block_n
  nn_dims = (((1,), (0,)), ((), ()))
  e5m2 = jnp.float8_e5m2
  fmax = float(jnp.finfo(e5m2).max)

  grad_cq = jnp.zeros((batch, cq_dim, num_tokens), jnp.bfloat16)
  grad_kv = jnp.zeros((batch, ckv_dim + r, num_tokens), jnp.bfloat16)
  gq = jnp.zeros((batch, num_tokens, num_heads * d), e5m2)
  dk_q = jnp.zeros((batch, num_tokens, num_heads * qk), e5m2)
  dv_q = jnp.zeros((batch, num_tokens, num_heads * v), e5m2)
  scales = jnp.zeros((batch, num_t, num_n, 8, 128), jnp.float32)
  row_iota = jax.lax.broadcasted_iota(jnp.int32, (8, 128), 0)

  for bi in range(batch):
    for ti in range(num_t):
      ts = slice(ti * block_t, (ti + 1) * block_t)
      cs = cos_sin[bi, ts].astype(jnp.float32)
      cos1, cos2, sin1, sin2 = (cs[:, i * half : (i + 1) * half] for i in range(4))
      acc_q = jnp.zeros((block_t, cq_dim), jnp.float32)
      acc_k = jnp.zeros((block_t, ckv_dim), jnp.float32)
      acc_v = jnp.zeros((block_t, ckv_dim), jnp.float32)
      acc_pe = jnp.zeros((block_t, r), jnp.float32)
      for ni in range(num_n):
        ns = slice(ni * block_n, (ni + 1) * block_n)
        dq_tile, dk_tile, dv_tile = dq[bi, ns, ts], dk[bi, ns, ts], dv[bi, ns, ts]
        ropes = []
        amax_q = jnp.zeros((), jnp.float32)
        for hi in range(block_n):
          amax_q = jnp.maximum(amax_q, jnp.max(jnp.abs(dq_tile[hi, :, :qk])).astype(jnp.float32))
          x = dq_tile[hi, :, qk:].astype(jnp.float32)
          x1, x2 = x[:, :half], x[:, half:]
          rope = jnp.concatenate([x1 * cos1 + x2 * sin2, x2 * cos2 - x1 * sin1], axis=1).astype(jnp.bfloat16)
          amax_q = jnp.maximum(amax_q, jnp.max(jnp.abs(rope)).astype(jnp.float32))
          ropes.append(rope)
        amax_k = jnp.max(jnp.abs(dk_tile[:, :, :qk])).astype(jnp.float32)
        amax_v = jnp.max(jnp.abs(dv_tile)).astype(jnp.float32)
        s_q = jnp.where(amax_q > 0, amax_q / fmax, 1.0)
        s_k = jnp.where(amax_k > 0, amax_k / fmax, 1.0)
        s_v = jnp.where(amax_v > 0, amax_v / fmax, 1.0)

        q_heads = []
        for hi in range(block_n):
          q_heads.append(dq_tile[hi, :, :qk].astype(jnp.float32))
          q_heads.append(ropes[hi].astype(jnp.float32))
        gq_tile = (jnp.concatenate(q_heads, axis=1) * (1.0 / s_q)).astype(e5m2)
        dk_tile_q = (
            jnp.concatenate([dk_tile[hi, :, :qk] for hi in range(block_n)], axis=1).astype(jnp.float32) * (1.0 / s_k)
        ).astype(e5m2)
        dv_tile_q = (
            jnp.concatenate([dv_tile[hi] for hi in range(block_n)], axis=1).astype(jnp.float32) * (1.0 / s_v)
        ).astype(e5m2)
        gq = gq.at[bi, ts, ni * block_n * d : (ni + 1) * block_n * d].set(gq_tile)
        dk_q = dk_q.at[bi, ts, ni * block_n * qk : (ni + 1) * block_n * qk].set(dk_tile_q)
        dv_q = dv_q.at[bi, ts, ni * block_n * v : (ni + 1) * block_n * v].set(dv_tile_q)
        scales = scales.at[bi, ti, ni].set(jnp.where(row_iota == 0, s_q, jnp.where(row_iota == 1, s_v, s_k)))

        wq_tile = wq_up[ni * block_n * d : (ni + 1) * block_n * d]
        wk_tile = wk_up[ni * block_n * qk : (ni + 1) * block_n * qk]
        wv_tile = wv_up[ni * block_n * v : (ni + 1) * block_n * v]
        acc_q += jax.lax.dot_general(gq_tile, wq_tile, nn_dims, preferred_element_type=jnp.float32) * (
            s_q * dims.softmax_scale * dims.weight_scale
        )
        acc_k += jax.lax.dot_general(dk_tile_q, wk_tile, nn_dims, preferred_element_type=jnp.float32) * (
            s_k * dims.weight_scale
        )
        acc_v += jax.lax.dot_general(dv_tile_q, wv_tile, nn_dims, preferred_element_type=jnp.float32) * (
            s_v * dims.weight_scale
        )
        acc_pe += jnp.sum(dk_tile[:, :, qk:].astype(jnp.float32), axis=0)

      ckv = _rms_norm_ref(kv_down[bi, ts, :ckv_dim], kv_norm_scale, dims.eps)
      keep = jnp.abs(ckv.astype(jnp.float32)) <= dims.act_max
      grad_ckv = jnp.where(keep, acc_k + acc_v, 0.0)
      grad_cq = grad_cq.at[bi, :, ts].set(acc_q.T.astype(jnp.bfloat16))
      grad_kv = grad_kv.at[bi, :ckv_dim, ts].set(grad_ckv.T.astype(jnp.bfloat16))
      grad_kv = grad_kv.at[bi, ckv_dim:, ts].set(acc_pe.T.astype(jnp.bfloat16))
  return grad_cq, grad_kv, gq, dk_q, dv_q, scales


def _wgrad_ref(
    q_down: jax.Array,
    ckv: jax.Array,
    q_norm_scale: jax.Array,
    gq: jax.Array,
    dk_q: jax.Array,
    dv_q: jax.Array,
    scales: jax.Array,
    *,
    dims: kernels.QkvUpBwdDims,
    block_t: int,
    block_n: int,
    grad_dtype: jax.typing.DTypeLike = jnp.bfloat16,
) -> tuple[jax.Array, jax.Array, jax.Array]:
  """Pure-JAX reference matching `qkv_up_wgrad`."""
  batch, num_tokens = dk_q.shape[:2]
  qk, v, d = dims.qk_head_dim, dims.v_head_dim, dims.q_head_dim
  num_heads = dk_q.shape[2] // qk
  cq_dim, ckv_dim = q_down.shape[2], ckv.shape[2]
  num_t, num_n = num_tokens // block_t, num_heads // block_n
  cq_q = _static_quantize_ref(_rms_norm_ref(q_down, q_norm_scale[:, None, :], dims.eps), dims)
  ckv_q = _static_quantize_ref(ckv, dims)
  acc_wq = jnp.zeros((num_heads * d, cq_dim), jnp.float32)
  acc_wk = jnp.zeros((num_heads * qk, ckv_dim), jnp.float32)
  acc_wv = jnp.zeros((num_heads * v, ckv_dim), jnp.float32)
  tn_dims = (((0,), (0,)), ((), ()))
  for ni in range(num_n):
    ns_q = slice(ni * block_n * d, (ni + 1) * block_n * d)
    ns_k = slice(ni * block_n * qk, (ni + 1) * block_n * qk)
    ns_v = slice(ni * block_n * v, (ni + 1) * block_n * v)
    for bi in range(batch):
      for ti in range(num_t):
        ts = slice(ti * block_t, (ti + 1) * block_t)
        s_q = scales[bi, ti, ni, 0:1, 0:1]
        s_v = scales[bi, ti, ni, 1:2, 0:1]
        s_k = scales[bi, ti, ni, 2:3, 0:1]
        acc_wq = acc_wq.at[ns_q].add(
            jax.lax.dot_general(gq[bi, ts, ns_q], cq_q[bi, ts], tn_dims, preferred_element_type=jnp.float32)
            * (s_q * dims.softmax_scale * dims.act_scale)
        )
        acc_wk = acc_wk.at[ns_k].add(
            jax.lax.dot_general(dk_q[bi, ts, ns_k], ckv_q[bi, ts], tn_dims, preferred_element_type=jnp.float32)
            * (s_k * dims.act_scale)
        )
        acc_wv = acc_wv.at[ns_v].add(
            jax.lax.dot_general(dv_q[bi, ts, ns_v], ckv_q[bi, ts], tn_dims, preferred_element_type=jnp.float32)
            * (s_v * dims.act_scale)
        )
  return acc_wq.astype(grad_dtype), acc_wk.astype(grad_dtype), acc_wv.astype(grad_dtype)


def _make_dgrad_inputs(seed: int, batch: int, num_heads: int, num_tokens: int, cq_dim: int = 128, ckv_dim: int = 128):
  keys = jax.random.split(jax.random.key(seed), 9)
  qk, r, v = _DIMS.qk_head_dim, _DIMS.rope_head_dim, _DIMS.v_head_dim
  return (
      jax.random.normal(keys[0], (batch, num_heads, num_tokens, qk + r), jnp.bfloat16),
      jax.random.normal(keys[1], (batch, num_heads, num_tokens, qk + r), jnp.bfloat16),
      jax.random.normal(keys[2], (batch, num_heads, num_tokens, v), jnp.bfloat16),
      jax.random.normal(keys[3], (batch, num_tokens, ckv_dim + r), jnp.bfloat16),
      jax.random.normal(keys[4], (1, ckv_dim), jnp.bfloat16),
      jax.random.normal(keys[5], (batch, num_tokens, 2 * r), jnp.bfloat16),
      jax.random.normal(keys[6], (num_heads * (qk + r), cq_dim), jnp.float32).astype(jnp.float8_e4m3fn),
      jax.random.normal(keys[7], (num_heads * qk, ckv_dim), jnp.float32).astype(jnp.float8_e4m3fn),
      jax.random.normal(keys[8], (num_heads * v, ckv_dim), jnp.float32).astype(jnp.float8_e4m3fn),
  )


def _make_wgrad_inputs(
    seed: int,
    batch: int,
    num_heads: int,
    num_tokens: int,
    cq_dim: int,
    ckv_dim: int,
    block_t: int,
    block_n: int,
):
  """Generates synthetic inputs matching `qkv_up_wgrad`'s argument contract."""
  keys = jax.random.split(jax.random.key(seed), 7)
  qk, r, v = _DIMS.qk_head_dim, _DIMS.rope_head_dim, _DIMS.v_head_dim
  return (
      jax.random.normal(keys[0], (batch, num_tokens, cq_dim), jnp.bfloat16),
      jax.random.normal(keys[1], (batch, num_tokens, ckv_dim), jnp.bfloat16),
      jax.random.normal(keys[2], (1, cq_dim), jnp.bfloat16),
      jax.random.normal(keys[3], (batch, num_tokens, num_heads * (qk + r)), jnp.float32).astype(jnp.float8_e5m2),
      jax.random.normal(keys[4], (batch, num_tokens, num_heads * qk), jnp.float32).astype(jnp.float8_e5m2),
      jax.random.normal(keys[5], (batch, num_tokens, num_heads * v), jnp.float32).astype(jnp.float8_e5m2),
      jnp.abs(jax.random.normal(keys[6], (batch, num_tokens // block_t, num_heads // block_n, 8, 128), jnp.float32))
      + 0.1,
  )


class MlaQkvUpBwdKernelsTest(parameterized.TestCase):
  """Tests remainder-row chunking and alignment validation for MLA backward kernels."""

  @parameterized.named_parameters(
      {
          "testcase_name": "bt384_c256_rem128",
          "batch": 1,
          "num_heads": 4,
          "num_tokens": 384,
          "block_t": 384,
          "block_n": 2,
          "chunk": 256,
      },
      {
          "testcase_name": "multi_block_t768_bt384_c256",
          "batch": 1,
          "num_heads": 4,
          "num_tokens": 768,
          "block_t": 384,
          "block_n": 2,
          "chunk": 256,
      },
      {
          "testcase_name": "single_chunk_bt64_c256",
          "batch": 1,
          "num_heads": 4,
          "num_tokens": 64,
          "block_t": 64,
          "block_n": 2,
          "chunk": 256,
      },
      {
          "testcase_name": "divisible_bt256_c128",
          "batch": 1,
          "num_heads": 4,
          "num_tokens": 256,
          "block_t": 256,
          "block_n": 2,
          "chunk": 128,
      },
  )
  def test_dgrad_matches_reference(self, batch, num_heads, num_tokens, block_t, block_n, chunk):
    inputs = _make_dgrad_inputs(seed=11, batch=batch, num_heads=num_heads, num_tokens=num_tokens)
    got = kernels.qkv_up_dgrad(*inputs, dims=_DIMS, block_t=block_t, block_n=block_n, chunk=chunk, interpret=True)
    ref = jax.jit(_dgrad_ref, static_argnames=("dims", "block_t", "block_n"))(
        *inputs, dims=_DIMS, block_t=block_t, block_n=block_n
    )
    for idx in (2, 3, 4):  # gq, dk_q, dv_q
      np.testing.assert_array_equal(np.asarray(got[idx], np.float32), np.asarray(ref[idx], np.float32))
    np.testing.assert_allclose(np.asarray(got[5], np.float32), np.asarray(ref[5], np.float32), rtol=1e-5, atol=1e-5)
    for idx in (0, 1):  # grad_cq, grad_kv
      got_arr = np.asarray(got[idx], np.float32)
      ref_arr = np.asarray(ref[idx], np.float32)
      self.assertFalse(np.isnan(got_arr).any())
      np.testing.assert_allclose(got_arr, ref_arr, rtol=1e-2, atol=5e-2)
      if block_t % chunk:
        tail = slice(block_t - (block_t % chunk), block_t)
        self.assertGreater(np.max(np.abs(got_arr[:, :, tail])), 0.0)

  @parameterized.named_parameters(
      {
          "testcase_name": "cache_cq_bt384_c256_rem128",
          "batch": 2,
          "num_heads": 4,
          "num_tokens": 384,
          "cq_dim": 128,
          "block_t": 384,
          "block_n": 2,
          "chunk": 256,
          "grad_dtype": jnp.bfloat16,
      },
      {
          "testcase_name": "cache_cq_multi_block_t768_bt384_c256",
          "batch": 1,
          "num_heads": 4,
          "num_tokens": 768,
          "cq_dim": 128,
          "block_t": 384,
          "block_n": 2,
          "chunk": 256,
          "grad_dtype": jnp.bfloat16,
      },
      {
          "testcase_name": "cache_cq_rem32_multi_block",
          "batch": 1,
          "num_heads": 4,
          "num_tokens": 192,
          "cq_dim": 128,
          "block_t": 96,
          "block_n": 2,
          "chunk": 64,
          "grad_dtype": jnp.bfloat16,
      },
      {
          "testcase_name": "cache_cq_rem16",
          "batch": 1,
          "num_heads": 4,
          "num_tokens": 48,
          "cq_dim": 128,
          "block_t": 48,
          "block_n": 2,
          "chunk": 32,
          "grad_dtype": jnp.bfloat16,
      },
      {
          "testcase_name": "nocache_cq_bt384_c256_rem128",
          "batch": 1,
          "num_heads": 4,
          "num_tokens": 384,
          "cq_dim": 32896,
          "block_t": 384,
          "block_n": 2,
          "chunk": 256,
          "grad_dtype": jnp.float32,
      },
  )
  def test_wgrad_matches_reference(self, batch, num_heads, num_tokens, cq_dim, block_t, block_n, chunk, grad_dtype):
    inputs = _make_wgrad_inputs(
        seed=23,
        batch=batch,
        num_heads=num_heads,
        num_tokens=num_tokens,
        cq_dim=cq_dim,
        ckv_dim=128,
        block_t=block_t,
        block_n=block_n,
    )
    got = kernels.qkv_up_wgrad(
        *inputs, dims=_DIMS, block_t=block_t, block_n=block_n, grad_dtype=grad_dtype, chunk=chunk, interpret=True
    )
    ref = jax.jit(_wgrad_ref, static_argnames=("dims", "block_t", "block_n", "grad_dtype"))(
        *inputs, dims=_DIMS, block_t=block_t, block_n=block_n, grad_dtype=grad_dtype
    )
    atol = 5e-4 if grad_dtype == jnp.float32 else 1e-1
    rtol = 1e-4 if grad_dtype == jnp.float32 else 1e-2
    for got_g, ref_g in zip(got, ref, strict=True):
      np.testing.assert_allclose(np.asarray(got_g, np.float32), np.asarray(ref_g, np.float32), rtol=rtol, atol=atol)

  @parameterized.named_parameters(
      {"testcase_name": "cache_cq_true", "cq_dim": 128},
      {"testcase_name": "cache_cq_false", "cq_dim": 32896},
  )
  def test_wgrad_trailing_remainder_rows_only(self, cq_dim):
    """Leading [0, 256) rows are zeroed so `grad_wq_up` isolates remainder rows [256, 384)."""
    q_down, ckv, q_norm_scale, gq, dk_q, dv_q, scales = _make_wgrad_inputs(
        seed=31, batch=1, num_heads=4, num_tokens=384, cq_dim=cq_dim, ckv_dim=128, block_t=384, block_n=2
    )
    mask = (jnp.arange(384) >= 256)[None, :, None]
    q_down = jnp.where(mask, q_down, 0)
    gq = jnp.where(mask, gq, 0)
    got = kernels.qkv_up_wgrad(
        q_down, ckv, q_norm_scale, gq, dk_q, dv_q, scales, dims=_DIMS, block_t=384, block_n=2, chunk=256, interpret=True
    )
    ref = jax.jit(_wgrad_ref, static_argnames=("dims", "block_t", "block_n", "grad_dtype"))(
        q_down, ckv, q_norm_scale, gq, dk_q, dv_q, scales, dims=_DIMS, block_t=384, block_n=2, grad_dtype=jnp.bfloat16
    )
    got_wq = np.asarray(got[0], np.float32)
    ref_wq = np.asarray(ref[0], np.float32)
    self.assertGreater(np.max(np.abs(got_wq)), 0.0)
    np.testing.assert_allclose(got_wq, ref_wq, rtol=1e-2, atol=2.5e-1)

  def test_end_to_end_dgrad_wgrad_block_t_384(self):
    """Verifies chained `qkv_up_dgrad` + `qkv_up_wgrad` at `block_t=384, chunk=256`."""
    dq, dk, dv, kv_down, kv_norm_scale, cos_sin, wq, wk, wv = _make_dgrad_inputs(
        seed=47, batch=1, num_heads=4, num_tokens=384
    )
    keys = jax.random.split(jax.random.key(48), 2)
    q_down = jax.random.normal(keys[0], (1, 384, 128), jnp.bfloat16)
    q_norm_scale = jax.random.normal(keys[1], (1, 128), jnp.bfloat16)
    ckv = _rms_norm_ref(kv_down[..., :128], kv_norm_scale, _DIMS.eps)

    grad_cq, grad_kv, gq, dk_q, dv_q, scales = kernels.qkv_up_dgrad(
        dq, dk, dv, kv_down, kv_norm_scale, cos_sin, wq, wk, wv, dims=_DIMS, block_t=384, block_n=2, interpret=True
    )
    grad_wq, grad_wk, grad_wv = kernels.qkv_up_wgrad(
        q_down, ckv, q_norm_scale, gq, dk_q, dv_q, scales, dims=_DIMS, block_t=384, block_n=2, interpret=True
    )

    ref_d = jax.jit(_dgrad_ref, static_argnames=("dims", "block_t", "block_n"))(
        dq, dk, dv, kv_down, kv_norm_scale, cos_sin, wq, wk, wv, dims=_DIMS, block_t=384, block_n=2
    )
    ref_w = jax.jit(_wgrad_ref, static_argnames=("dims", "block_t", "block_n", "grad_dtype"))(
        q_down, ckv, q_norm_scale, *ref_d[2:], dims=_DIMS, block_t=384, block_n=2, grad_dtype=jnp.bfloat16
    )
    for got_a, ref_a in zip((grad_cq, grad_kv), ref_d[:2], strict=True):
      np.testing.assert_allclose(np.asarray(got_a, np.float32), np.asarray(ref_a, np.float32), rtol=1e-2, atol=5e-2)
    for got_w, ref_w_arr in zip((grad_wq, grad_wk, grad_wv), ref_w, strict=True):
      np.testing.assert_allclose(np.asarray(got_w, np.float32), np.asarray(ref_w_arr, np.float32), rtol=1e-2, atol=1e-1)

  def test_invalid_shapes_and_unaligned_chunks_raise(self):
    dgrad_in = _make_dgrad_inputs(seed=51, batch=1, num_heads=4, num_tokens=288)
    with self.assertRaisesRegex(ValueError, "multiples of 128"):
      kernels.qkv_up_dgrad(*dgrad_in, dims=_DIMS, block_t=288, block_n=2, chunk=256, interpret=True)

    dgrad_128 = _make_dgrad_inputs(seed=52, batch=1, num_heads=4, num_tokens=128)
    with self.assertRaisesRegex(ValueError, "multiples of 128"):
      kernels.qkv_up_dgrad(*dgrad_128, dims=_DIMS, block_t=128, block_n=2, chunk=64, interpret=True)

    dgrad_384 = _make_dgrad_inputs(seed=53, batch=1, num_heads=4, num_tokens=384)
    with self.assertRaisesRegex(ValueError, "Bad block_t="):
      kernels.qkv_up_dgrad(*dgrad_384, dims=_DIMS, block_t=256, block_n=2, interpret=True)
    with self.assertRaisesRegex(ValueError, "Bad block_t="):
      kernels.qkv_up_dgrad(*dgrad_384, dims=_DIMS, block_t=384, block_n=2, chunk=0, interpret=True)

    wgrad_36 = _make_wgrad_inputs(
        seed=54, batch=1, num_heads=4, num_tokens=36, cq_dim=128, ckv_dim=128, block_t=36, block_n=2
    )
    with self.assertRaisesRegex(ValueError, "multiple of 8"):
      kernels.qkv_up_wgrad(*wgrad_36, dims=_DIMS, block_t=36, block_n=2, chunk=32, interpret=True)

    wgrad_64 = _make_wgrad_inputs(
        seed=55, batch=1, num_heads=4, num_tokens=64, cq_dim=128, ckv_dim=128, block_t=64, block_n=2
    )
    with self.assertRaisesRegex(ValueError, "multiple of 32"):
      kernels.qkv_up_wgrad(*wgrad_64, dims=_DIMS, block_t=64, block_n=2, chunk=48, interpret=True)

    wgrad_96 = _make_wgrad_inputs(
        seed=56, batch=1, num_heads=4, num_tokens=96, cq_dim=128, ckv_dim=128, block_t=48, block_n=2
    )
    with self.assertRaisesRegex(ValueError, "caching cq across multiple token blocks"):
      kernels.qkv_up_wgrad(*wgrad_96, dims=_DIMS, block_t=48, block_n=2, chunk=32, interpret=True)

    wgrad_384 = _make_wgrad_inputs(
        seed=57, batch=1, num_heads=4, num_tokens=384, cq_dim=128, ckv_dim=128, block_t=384, block_n=2
    )
    with self.assertRaisesRegex(ValueError, "Bad block_t="):
      kernels.qkv_up_wgrad(*wgrad_384, dims=_DIMS, block_t=256, block_n=2, interpret=True)

  def test_tpu_lowering_remainder_shapes(self):
    tpu_dev = jax.sharding.AbstractDevice(device_kind="TPU7x", num_cores=1, platform="tpu")
    mesh = jax.sharding.AbstractMesh((), (), abstract_device=tpu_dev)
    with jax.sharding.use_abstract_mesh(mesh):
      for num_tokens, block_t, chunk in ((384, 384, 256), (768, 384, 256), (64, 64, 256)):
        shapes = (
            jax.ShapeDtypeStruct((1, 4, num_tokens, 192), jnp.bfloat16),
            jax.ShapeDtypeStruct((1, 4, num_tokens, 192), jnp.bfloat16),
            jax.ShapeDtypeStruct((1, 4, num_tokens, 128), jnp.bfloat16),
            jax.ShapeDtypeStruct((1, num_tokens, 192), jnp.bfloat16),
            jax.ShapeDtypeStruct((1, 128), jnp.bfloat16),
            jax.ShapeDtypeStruct((1, num_tokens, 128), jnp.bfloat16),
            jax.ShapeDtypeStruct((4 * 192, 128), jnp.float8_e4m3fn),
            jax.ShapeDtypeStruct((4 * 128, 128), jnp.float8_e4m3fn),
            jax.ShapeDtypeStruct((4 * 128, 128), jnp.float8_e4m3fn),
        )
        lowered = (
            jax.jit(lambda *a, bt=block_t, c=chunk: kernels.qkv_up_dgrad(*a, dims=_DIMS, block_t=bt, block_n=2, chunk=c))
            .trace(*shapes)
            .lower(lowering_platforms=("tpu",))
            .as_text()
        )
        self.assertIn("tpu_custom_call", lowered)

      for num_tokens, cq_dim, block_t, chunk in (
          (384, 128, 384, 256),
          (768, 128, 384, 256),
          (192, 128, 96, 64),
          (48, 128, 48, 32),
          (384, 32896, 384, 256),
      ):
        shapes = (
            jax.ShapeDtypeStruct((1, num_tokens, cq_dim), jnp.bfloat16),
            jax.ShapeDtypeStruct((1, num_tokens, 128), jnp.bfloat16),
            jax.ShapeDtypeStruct((1, cq_dim), jnp.bfloat16),
            jax.ShapeDtypeStruct((1, num_tokens, 4 * 192), jnp.float8_e5m2),
            jax.ShapeDtypeStruct((1, num_tokens, 4 * 128), jnp.float8_e5m2),
            jax.ShapeDtypeStruct((1, num_tokens, 4 * 128), jnp.float8_e5m2),
            jax.ShapeDtypeStruct((1, num_tokens // block_t, 2, 8, 128), jnp.float32),
        )
        lowered = (
            jax.jit(lambda *a, bt=block_t, c=chunk: kernels.qkv_up_wgrad(*a, dims=_DIMS, block_t=bt, block_n=2, chunk=c))
            .trace(*shapes)
            .lower(lowering_platforms=("tpu",))
            .as_text()
        )
        self.assertIn("tpu_custom_call", lowered)


if __name__ == "__main__":
  absltest.main()
