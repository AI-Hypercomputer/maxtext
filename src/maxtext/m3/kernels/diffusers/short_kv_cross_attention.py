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

"""Cross attention for short key sequences (Wan video -> text tokens): Pallas TPU kernels, fwd + custom_vjp bwd.

Used by Wan's `transformer_wan` for unmasked cross attention under `attention="wan_flash"`.

Why a diffusion-specific module rather than `m3/core/kernels.py`:
  * The m3 attention layouts have diverged: `transformer_wan.py` dispatches attention in its own `_apply_attention`;
    only Qwen3 goes through the shared `kernels.attention_from_config` dispatcher.
  * `kernels.py` routes to XLA, `tokamax.dot_product_attention`, Splash or cuDNN in the [B, H, S, D] layout. Wan's
    `attention="flash"` path already runs cross attention on Splash (plus head transposes, key padding and segment
    ids); this kernel works in the projection layout and cuts the Wan 2.2 training step time by 6.6 % against it.
    Sharing `kernels.py` would only reuse a few mesh helpers; a `KernelBackend` entry makes sense once Wan moves onto
    the shared dispatcher, which is a separate refactor.
TODO(m3): upstream to tokamax (`_src/ops/experimental/`) and import it from there.

Public API
----------
  o = short_kv_cross_attention(q, k, v, *, scale=None, heads=None, residual_checkpoint_name=None)

  q: [B, S, H*D] (sequence-major, head h in columns h*D:(h+1)*D), k / v: [B, T, H*D] (same layout, T <= MAX_T = 2048:
  all T keys of a head live in VMEM at once), D % 128 == 0 (heads defaults to H*D // 128). Returns o: [B, S, H*D] in
  q's layout
  and dtype. scale multiplies the scores (default 1/sqrt(D)). No mask. bf16 matmul operands, f32 softmax (exact max
  subtraction: all T keys are in one block, so no online softmax), bf16 output. Differentiable w.r.t. q, k, v
  (jax.custom_vjp); optional `residual_checkpoint_name` tags the residuals o and lse (remat save / offload).

Layout / algorithm
  * q, o, dO, dq are read / written directly in [B, S, H*D] through BlockSpecs (blocks (bq, G*D) for a group of G
    heads), k / v / dk / dv as (T, G*D) blocks: no XLA transposes. Any S works (cdiv grid; the out-of-bounds rows of
    the last q block are zeroed in the backward so they add nothing to dk / dv). T is zero-padded to a multiple of 128
    and the padded keys get a -inf score bias.
  * Scores are computed transposed, s^T = k q^T (T, bq) ("A @ B^T" form, native on the MXU), so the softmax
    reductions run over sublanes (plain VPU max / add) and the per-row statistics are lane-dense (1, bq) rows.
    Base-2 softmax: t = c * s with c = scale * log2(e) folded into a bf16 copy of k (built once per head group),
    p = exp2(t - max t); the residual is lse2 = max t + log2(l) (f32, [B, H/G, G, S]).
  * Defaults (tuned on v6e at Wan 2.2 TI2V-5B 720p, T = 512): forward q block cap 8192 (6272 at S = 18,560), backward
    4096 (3712), 3 heads per grid step, whole block per step (CHUNK_* = 0; static q-column chunk loops did not help).
  * Forward (grid (B, H/G, S/bq), q blocks innermost): v^T of the head group is built once per (b, g) in VMEM, then
    O^T = v^T P^T (D, chunk) per head, o = (O^T / l)^T.
  * Backward (same grid, q blocks innermost and "arbitrary"): per head P^T = exp2(c k q^T - lse2), dP^T = v dO^T,
    di = rowsum(dO o) (f32), dS^T = P^T (dP^T - di); dv += P^T dO and dk += dS^T q accumulate in f32 VMEM over all q
    blocks (written at the last one), dq^T = k^T dS^T (k^T built once per (b, g)), dq = scale * (dq^T)^T.
"""

import functools
import math

import jax
import jax.numpy as jnp
from jax import lax
from jax.ad_checkpoint import checkpoint_name
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from maxtext.m3.kernels.diffusers import fixed_max_flash_attention

LOG2E = math.log2(math.e)
NT_DIMS = (((1,), (1,)), ((), ()))  # a @ b.T
NN_DIMS = (((1,), (0,)), ((), ()))  # a @ b

# Tunables (module globals, read at trace time, so benchmarks can override them).
BQ_FWD = 8192  # forward q block cap at T = 512 (rows; see _pick_bq: 6272 at S = 18,560)
BQ_BWD = 4096  # backward q block cap
G_FWD = 3  # heads per forward grid step
G_BWD = 3  # heads per backward grid step
CHUNK_FWD = 0  # q-column chunk inside a forward step (0: whole block)
CHUNK_BWD = 0  # q-column chunk inside a backward step (0: whole block)
# Fold c = scale * log2(e) into a bf16 copy of k instead of scaling every f32 score (one VPU multiply less per score);
# adds one bf16 rounding of k * c (the current model path already feeds splash a bf16 `key * scale`).
KSCALE = True
# Scoped VMEM limit of the pallas_calls: VMEM_LIMIT, capped at the chip's VMEM per core minus VMEM_HEADROOM (v7x has
# 64 MiB per TensorCore; see _vmem_limit).
VMEM_LIMIT = 64 * 1024 * 1024
VMEM_HEADROOM = 2 * 1024 * 1024
# Longest supported (unpadded) key sequence: all T keys of a head group live in VMEM, and the (T, bq) f32 score /
# (T, G*D) backward scratch grow with T (the q block shrinks with T only down to 256 rows).
MAX_T = 2048
# (n, D) outputs (o, dq) are transposed from the (D, n) matmul results in bf16 (half the vregs of an f32 transpose).
TRANSPOSE_BF16 = True


def _cost(flops, transcendentals, bytes_accessed):
  """`pl.CostEstimate` for the pallas_calls, so XLA's latency-hiding scheduler can overlap collectives with them."""
  return pl.CostEstimate(flops=int(flops), transcendentals=int(transcendentals), bytes_accessed=int(bytes_accessed))


def _vmem_limit():
  """VMEM_LIMIT, capped at the target TPU's VMEM per core minus VMEM_HEADROOM when the capacity is known."""
  capacity = fixed_max_flash_attention.vmem_capacity_bytes()
  return VMEM_LIMIT if capacity is None else min(VMEM_LIMIT, capacity - VMEM_HEADROOM)


def _round_up(x, m):
  return (x + m - 1) // m * m


def _pick_bq(s, cap, t_pad=512):
  """q block: the multiple of 128 in [cap/2, cap] with the least padded work cdiv(s, b) * b (ties: larger b).

  The cap is given for T = 512 and scaled by 512 / T (the (T, bq) f32 temporaries must fit VMEM)."""
  cap = max(256, min(cap, cap * 512 // t_pad) // 128 * 128)
  if s <= cap:
    # One block; a multiple of 128 so the lane-dense (1, bq) lse block is legal (the tail rows are out of bounds).
    return _round_up(s, 128)
  cands = range(cap // 128 * 128, max(cap // 2, 128) - 1, -128)
  return min(cands, key=lambda b: (pl.cdiv(s, b) * b, -b))


def _pick_group(h, g):
  """Largest divisor of h that is <= g."""
  g = max(1, min(g, h))
  while h % g:
    g -= 1
  return g


def _chunks(bq, chunk):
  chunk = bq if chunk <= 0 else min(chunk, bq)
  return [(c0, min(chunk, bq - c0)) for c0 in range(0, bq, chunk)]


def _key_bias(t_pad, t_real):
  """(T_pad, 1) f32: 0 for real keys, -inf for padded keys (None if no padding)."""
  if t_pad == t_real:
    return None
  return jnp.where(jnp.arange(t_pad) < t_real, 0.0, -jnp.inf).astype(jnp.float32)[:, None]


def _scaled_k(k_ref, kc_scr, c, kscale):
  if kscale:
    kc_scr[...] = (k_ref[...].astype(jnp.float32) * c).astype(kc_scr.dtype)


def _transpose_out(x, dtype):
  """(D, n) f32 -> (n, D) dtype."""
  if TRANSPOSE_BF16:
    return x.astype(dtype).T
  return x.T.astype(dtype)


# ----------------------------------------------------------------------------
# Forward
# ----------------------------------------------------------------------------
def _fwd_kernel(*refs, g, d, c, has_bias, kscale, bq, chunk):
  """Forward grid step: o and lse2 of one q block for a group of g heads."""
  refs = list(refs)
  bias_ref = refs.pop(0) if has_bias else None
  q_ref, k_ref, v_ref, o_ref, lse_ref, vt_scr, kc_scr = refs  # pylint: disable=unbalanced-tuple-unpacking
  i = pl.program_id(2)

  @pl.when(i == 0)
  def _build():
    vt_scr[...] = v_ref[...].T  # (G*D, T)
    _scaled_k(k_ref, kc_scr, c, kscale)

  ks_ref = kc_scr if kscale else k_ref
  for h in range(g):
    cols = slice(h * d, (h + 1) * d)
    for c0, size in _chunks(bq, chunk):
      rows = slice(c0, c0 + size)
      t = lax.dot_general(ks_ref[:, cols], q_ref[rows, cols], NT_DIMS, preferred_element_type=jnp.float32)  # (T, n)
      if not kscale:
        t = t * c
      if bias_ref is not None:
        t = t + bias_ref[...]
      m = jnp.max(t, axis=0, keepdims=True)  # (1, n)
      p = jnp.exp2(t - m)
      l = jnp.sum(p, axis=0, keepdims=True)  # (1, n)
      o_t = lax.dot_general(vt_scr[cols, :], p.astype(jnp.bfloat16), NN_DIMS, preferred_element_type=jnp.float32)
      o_ref[rows, cols] = _transpose_out(o_t * pltpu.reciprocal(l, approx=False), o_ref.dtype)  # (n, D)
      lse_ref[h : h + 1, rows] = m + jnp.log2(l)


def _forward(q, k, v, bias, *, heads, scale, bq, g, chunk):
  """q (B,S,H*D), k/v (B,T_pad,H*D) bf16 -> o (B,S,H*D), lse2 (B,H/G,G,S) f32."""
  b, s, hd = q.shape
  t_pad = k.shape[1]
  d = hd // heads
  ng = heads // g
  bq = _pick_bq(s, bq, t_pad)
  nq = pl.cdiv(s, bq)
  has_bias = bias is not None
  qspec = pl.BlockSpec((None, bq, g * d), lambda bi, gi, qi: (bi, qi, gi))
  kspec = pl.BlockSpec((None, t_pad, g * d), lambda bi, gi, qi: (bi, 0, gi))
  in_specs = [qspec, kspec, kspec]
  args = [q, k, v]
  if has_bias:
    in_specs = [pl.BlockSpec((t_pad, 1), lambda bi, gi, qi: (0, 0))] + in_specs
    args = [bias] + args
  return pl.pallas_call(
      functools.partial(_fwd_kernel, g=g, d=d, c=scale * LOG2E, has_bias=has_bias, kscale=KSCALE, bq=bq, chunk=chunk),
      grid=(b, ng, nq),
      in_specs=in_specs,
      out_specs=[qspec, pl.BlockSpec((None, None, g, bq), lambda bi, gi, qi: (bi, gi, 0, qi))],
      out_shape=[
          jax.ShapeDtypeStruct((b, s, hd), q.dtype),
          jax.ShapeDtypeStruct((b, ng, g, s), jnp.float32),
      ],
      scratch_shapes=[pltpu.VMEM((g * d, t_pad), k.dtype), pltpu.VMEM((t_pad, g * d), k.dtype)],
      compiler_params=pltpu.CompilerParams(
          dimension_semantics=("parallel", "parallel", "arbitrary"),
          vmem_limit_bytes=_vmem_limit(),
      ),
      # q k^T and P v; k / v read once per head group.
      cost_estimate=_cost(
          4 * b * s * t_pad * hd, b * heads * s * t_pad, 4 * b * s * hd + 4 * b * t_pad * hd + 4 * b * heads * s
      ),
  )(*args)


# ----------------------------------------------------------------------------
# Backward
# ----------------------------------------------------------------------------
def _bwd_kernel(*refs, g, d, c, scale, has_bias, bq, s_len, kscale, chunk):
  """Backward grid step: dq of one q block; dk / dv accumulated over the q blocks of a group of g heads."""
  refs = list(refs)
  bias_ref = refs.pop(0) if has_bias else None
  # pylint: disable-next=unbalanced-tuple-unpacking
  q_ref, k_ref, v_ref, o_ref, do_ref, lse_ref, dq_ref, dk_ref, dv_ref, kt_scr, dk_scr, dv_scr, kc_scr = refs
  i = pl.program_id(2)
  nq = pl.num_programs(2)

  @pl.when(i == 0)
  def _init():
    kt_scr[...] = k_ref[...].T  # (G*D, T)
    _scaled_k(k_ref, kc_scr, c, kscale)
    dk_scr[...] = jnp.zeros_like(dk_scr)
    dv_scr[...] = jnp.zeros_like(dv_scr)

  ks_ref = kc_scr if kscale else k_ref

  def body(masked):
    for h in range(g):
      cols = slice(h * d, (h + 1) * d)
      for c0, size in _chunks(bq, chunk):
        rows = slice(c0, c0 + size)
        q = q_ref[rows, cols]
        do = do_ref[rows, cols]
        o = o_ref[rows, cols]
        lse = lse_ref[h : h + 1, rows]  # (1, n)
        if masked:  # rows >= s_len of the last q block are out of bounds (garbage): zero q, o, dO, lse there
          base = i * bq + c0
          row_ok = (base + lax.broadcasted_iota(jnp.int32, (size, 1), 0)) < s_len
          lane_ok = (base + lax.broadcasted_iota(jnp.int32, (1, size), 1)) < s_len
          q = jnp.where(row_ok, q, jnp.zeros_like(q))
          do = jnp.where(row_ok, do, jnp.zeros_like(do))
          o = jnp.where(row_ok, o, jnp.zeros_like(o))
          lse = jnp.where(lane_ok, lse, 0.0)
        t = lax.dot_general(ks_ref[:, cols], q, NT_DIMS, preferred_element_type=jnp.float32)  # (T, n)
        if not kscale:
          t = t * c
        if bias_ref is not None:
          t = t + bias_ref[...]
        p = jnp.exp2(t - lse)  # P^T (T, n)
        dpt = lax.dot_general(v_ref[:, cols], do, NT_DIMS, preferred_element_type=jnp.float32)  # dP^T (T, n)
        di = jnp.sum((do.astype(jnp.float32) * o.astype(jnp.float32)).T, axis=0, keepdims=True)  # (1, n)
        ds = (p * (dpt - di)).astype(jnp.bfloat16)  # dS^T (T, n)
        dv_scr[:, cols] += lax.dot_general(p.astype(jnp.bfloat16), do, NN_DIMS, preferred_element_type=jnp.float32)
        dk_scr[:, cols] += lax.dot_general(ds, q, NN_DIMS, preferred_element_type=jnp.float32)
        dqt = lax.dot_general(kt_scr[cols, :], ds, NN_DIMS, preferred_element_type=jnp.float32)  # (D, n)
        dq_ref[rows, cols] = _transpose_out(dqt * scale, dq_ref.dtype)

  if s_len % bq:

    @pl.when(i < nq - 1)
    def _full():
      body(False)

    @pl.when(i == nq - 1)
    def _last():
      body(True)

  else:
    body(False)

  @pl.when(i == nq - 1)
  def _write():
    dk_ref[...] = (dk_scr[...] * scale).astype(dk_ref.dtype)
    dv_ref[...] = dv_scr[...].astype(dv_ref.dtype)


def _backward(q, k, v, o, do, lse, bias, *, heads, scale, bq, g, chunk):
  """Backward pallas_call -> (dq, dk, dv)."""
  b, s, hd = q.shape
  t_pad = k.shape[1]
  d = hd // heads
  if lse.shape[2] != g:  # lse layout follows the forward head grouping
    lse = lse.reshape(b, heads // g, g, s)
  ng = heads // g
  bq = _pick_bq(s, bq, t_pad)
  nq = pl.cdiv(s, bq)
  has_bias = bias is not None
  qspec = pl.BlockSpec((None, bq, g * d), lambda bi, gi, qi: (bi, qi, gi))
  kspec = pl.BlockSpec((None, t_pad, g * d), lambda bi, gi, qi: (bi, 0, gi))
  lspec = pl.BlockSpec((None, None, g, bq), lambda bi, gi, qi: (bi, gi, 0, qi))
  in_specs = [qspec, kspec, kspec, qspec, qspec, lspec]
  args = [q, k, v, o, do, lse]
  if has_bias:
    in_specs = [pl.BlockSpec((t_pad, 1), lambda bi, gi, qi: (0, 0))] + in_specs
    args = [bias] + args
  return pl.pallas_call(
      functools.partial(
          _bwd_kernel,
          g=g,
          d=d,
          c=scale * LOG2E,
          scale=scale,
          has_bias=has_bias,
          bq=bq,
          s_len=s,
          kscale=KSCALE,
          chunk=chunk,
      ),
      grid=(b, ng, nq),
      in_specs=in_specs,
      out_specs=[qspec, kspec, kspec],
      out_shape=[
          jax.ShapeDtypeStruct((b, s, hd), q.dtype),
          jax.ShapeDtypeStruct((b, t_pad, hd), k.dtype),
          jax.ShapeDtypeStruct((b, t_pad, hd), v.dtype),
      ],
      scratch_shapes=[
          pltpu.VMEM((g * d, t_pad), k.dtype),
          pltpu.VMEM((t_pad, g * d), jnp.float32),
          pltpu.VMEM((t_pad, g * d), jnp.float32),
          pltpu.VMEM((t_pad, g * d), k.dtype),
      ],
      compiler_params=pltpu.CompilerParams(
          dimension_semantics=("parallel", "parallel", "arbitrary"),
          vmem_limit_bytes=_vmem_limit(),
      ),
      # S^T, dP^T, dV, dK, dQ^T matmuls; q / o / dO read and dq written once, k / v / dk / dv once per head group.
      cost_estimate=_cost(
          10 * b * s * t_pad * hd, b * heads * s * t_pad, 8 * b * s * hd + 8 * b * t_pad * hd + 4 * b * heads * s
      ),
  )(*args)


# ----------------------------------------------------------------------------
# custom_vjp wiring (q / k / v already bf16, k / v padded to T_pad)
# ----------------------------------------------------------------------------
def _fwd_call(q, k, v, heads, t_real, scale):
  g = _pick_group(heads, G_FWD)
  return _forward(q, k, v, _key_bias(k.shape[1], t_real), heads=heads, scale=scale, bq=BQ_FWD, g=g, chunk=CHUNK_FWD)


def _bwd_call(q, k, v, o, do, lse, heads, t_real, scale):
  g = _pick_group(heads, G_BWD)
  return _backward(
      q, k, v, o, do, lse, _key_bias(k.shape[1], t_real), heads=heads, scale=scale, bq=BQ_BWD, g=g, chunk=CHUNK_BWD
  )


@functools.partial(jax.custom_vjp, nondiff_argnums=(3, 4, 5, 6))
def _xattn(q, k, v, heads, t_real, scale, residual_checkpoint_name):
  del residual_checkpoint_name
  o, _ = _fwd_call(q, k, v, heads, t_real, scale)
  return o


def _xattn_fwd(q, k, v, heads, t_real, scale, residual_checkpoint_name):
  o, lse = _fwd_call(q, k, v, heads, t_real, scale)
  if residual_checkpoint_name is not None:
    o = checkpoint_name(o, residual_checkpoint_name)
    lse = checkpoint_name(lse, residual_checkpoint_name)
  return o, (q, k, v, o, lse)


def _xattn_bwd(heads, t_real, scale, residual_checkpoint_name, res, do):
  del residual_checkpoint_name
  q, k, v, o, lse = res
  return _bwd_call(q, k, v, o, do.astype(q.dtype), lse, heads, t_real, scale)


_xattn.defvjp(_xattn_fwd, _xattn_bwd)


def short_kv_cross_attention(q, k, v, *, scale=None, heads=None, residual_checkpoint_name=None):
  """Softmax(scale * q k^T) v per head for q [B, S, H*D] and short k / v [B, T, H*D] -> [B, S, H*D] (see module doc).

  Args:
    q: [B, S, H*D]; k, v: [B, T, H*D] (bf16 recommended; other dtypes are cast to bf16, o is cast back).
      1 <= S and 1 <= T <= MAX_T (2048).
    scale: score scale (default 1/sqrt(D)).
    heads: number of heads H (static; default H*D // 128, i.e. head_dim 128).
    residual_checkpoint_name: optional `checkpoint_name` for the residuals o and lse (remat save / offload).
  Returns:
    o: [B, S, H*D]. Differentiable w.r.t. q, k, v.
  Raises:
    ValueError: on empty q or k, T > MAX_T, mismatched shapes, or a head count / head_dim the kernels do not support.
  """
  b, s, hd = q.shape
  if s == 0:
    raise ValueError("short_kv_cross_attention needs at least one query token")
  if heads is None:
    heads = hd // 128
  if heads <= 0:
    raise ValueError(f"H*D={hd} gives heads={heads}; need heads >= 1 and head_dim >= 128")
  if k.shape != v.shape or k.shape[0] != b or k.shape[2] != hd:
    raise ValueError(f"bad shapes q {q.shape} k {k.shape} v {v.shape}")
  if hd % heads:
    raise ValueError(f"H*D={hd} not divisible by heads={heads}")
  d = hd // heads
  if d % 128:
    raise ValueError(f"head_dim must be a multiple of 128, got {d}")
  scale = float(1.0 / math.sqrt(d) if scale is None else scale)
  dtype = q.dtype
  t = k.shape[1]
  if t == 0:
    raise ValueError("short_kv_cross_attention needs at least one key")
  if t > MAX_T:
    raise ValueError(f"short_kv_cross_attention supports at most MAX_T={MAX_T} keys, got T={t}")
  t_pad = _round_up(t, 128)
  q, k, v = (x.astype(jnp.bfloat16) for x in (q, k, v))
  if t_pad > t:
    k, v = (jnp.pad(x, ((0, 0), (0, t_pad - t), (0, 0))) for x in (k, v))
  o = _xattn(q, k, v, heads, t, scale, residual_checkpoint_name)
  return o.astype(dtype)
