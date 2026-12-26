# Copyright 2023–2026 Google LLC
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

"""Fixed-row-max flash attention: Pallas TPU self-attention kernel with a fused backward, for Wan training.

Used by Wan's `transformer_wan` for self attention under `attention="wan_flash"`. Residuals are (q, k, v, o, lse hi/lo) with
o and lse tagged by `residual_checkpoint_name` (remat save / offload, like splash's); the backward rebuilds its
augmented q / do operands from them (v^T is built inside the backward). The backward is tiled: S / dP / dS per
(512 x 256) tile straight to VMEM (no f32 spills), dQ^T = K^T dS^T from an XLU-transposed dS tile (M = 128 matmul,
full MXU weight tiles instead of dQ = dS K with N = 128) and dV^T per chunk. Block sizes are shape dependent (see
TILED_BLOCKS): q 2048 x kv 4736 at Wan 2.1 14B 720p (S = 75,600), 3712 x 3712 at Wan 2.2 TI2V-5B 720p (S = 18,480),
where the sequence is padded inside the kernels (no XLA pad / slice copies).

Why a diffusion-specific module rather than `m3/core/kernels.py`:
  * The m3 attention layouts have diverged: `transformer_wan.py` dispatches attention in its own `_apply_attention`;
    only Qwen3 goes through the shared `kernels.attention_from_config` dispatcher.
  * `kernels.py` routes to XLA, `tokamax.dot_product_attention`, Splash or cuDNN, i.e. standard online-softmax flash
    attention. That is what Wan's `attention="flash"` path already uses, and this kernel cuts the Wan 2.2 training
    step time by 36 % against it. Sharing `kernels.py` would only reuse a few mesh helpers; a `KernelBackend` entry
    makes sense once Wan moves onto the shared dispatcher, which is a separate refactor.
TODO(m3): upstream to tokamax (`_src/ops/experimental/`) and import it from there.

Public API
----------
  o = fixed_max_flash_attention(q, k, v, *, seq_real=None, scale=None, residual_checkpoint_name=None)

  q, k, v: [B, H, S, D] (D = 128; any B, H, S; bf16 recommended, other dtypes are cast to bf16 and o is cast back).
  seq_real: static Python int, 1 <= seq_real <= S. Tokens with index >= seq_real are padding. Default: the value of
    the innermost active `seq_real_scope`, else S.
  scale: optional softmax scale applied to q before the kernel (default None: q is already scaled by the caller,
    as in the Wan model / the splash baseline).
  Differentiable w.r.t. q, k, v (jax.custom_vjp, fused Pallas backward).

Padding semantics (segment-id free, identical to splash with segment ids seg = (arange(S) < seq_real)):
  * real rows (i < seq_real) attend only to real keys; padding keys get exactly zero weight, so real-row outputs and
    every gradient flowing into real tokens are exact;
  * padding rows attend only to padding keys (their outputs are well defined but meaningless; mask them in the loss).
  The kernel needs a length S_pad that is a multiple of 128 with a good block divisor. If S_pad > S, zero tokens are
  appended (they join the padding segment, so they can change the *padding* rows' outputs but never the real ones).
  In-kernel padding (INPAD, the default when S % 16 == 0 and S_pad - S is smaller than
  every block): the kernels read and write the length-S arrays directly; the out-of-bounds rows of each kernel's last
  block are masked to zero on load and dropped on store, so there is no XLA pad / slice copy of q, k, v, o, do, dq,
  dk, dv (Wan 2.2 TI2V-5B, 24 heads x 18,480: -0.5 ms forward, -0.6 ms backward per layer). Otherwise the inputs are
  jnp.pad-ded and o sliced as before. S_pad = argmin over 128-multiples in [round_up(S, 128), round_up(S, 2048)] of
  S_pad^2 * q(block), where block = the largest multiple of 128 <= 4736 dividing S_pad (q = 1.0 for block >= 3072,
  1.04 >= 2048, 1.12 >= 1024, 1.3 >= 512, 1.6 otherwise). Examples: S = 75,600 or 75,776 -> 75,776 (block
  4736 = 37 * 128, the benchmark config); 18,480 -> 18,560 (= 145 * 128, block 3712 = 29 * 128; backward blocks
  3712 x 3712, see TILED_BLOCKS); 32,760 -> 32,768 (4096); 4,096 -> 4,096; 1,024 -> 1,024.
  Limits: the backward keeps a f32 dq^T (S_pad * 512 B per head) resident in VMEM; when it does not fit next to the
  backward blocks, the q blocks are split into up to BWD_Q_GROUPS_MAX groups (one pallas_call each, see make_config).

Algorithm
  * Forward with a fixed per-row max m_i = min(Cauchy-Schwarz bound_i, est_i + EST_MARGIN), est_i = exact max over
    NS = 512 sampled real keys: no running max / accumulator rescale. The row sum l_i >= exp(-EST_MARGIN) by
    construction; an exact detector (log2 l outside [-100, 100], non-finite accumulator, NaN) switches to an exact
    online-softmax fallback (lax.cond) otherwise. o is normalised by the sum of the same bf16 p that multiplied V; lse
    keeps the f32 row sum.
  * Masking, -m / -lse and segment bookkeeping are folded into an augmented K = 256 contraction (head_dim 128
    half-fills the 256-wide v6e MXU anyway): s = [q, -m, 0, a, 1-a] . [k, 1, 1, -BIG(1-b), -BIG b].
  * Forward: per grid step the chunk loop writes bf16 P^T into VMEM, then O^T += [V^T; 1] P^T is one long-K matmul.
    Backward (tiled): fused dK/dV/dQ, f32 dq^T resident in VMEM (whole head, or one q group); per 768-row chunk,
    S / dP / P / dS per 512 x 256 tile stored as bf16 P, dS, dS^T, then dV^T += dO^T P, dK^T += Q^T dS,
    dQ^T += K^T dS^T (three M = 128 matmuls).
  Both kernels are MXU bound.

Supported TPUs (by VMEM per TensorCore, see vmem_capacity_bytes): >= 128 MiB (v5e, v6e; tested on v6e) use the
module tunables with a 100 MiB scoped VMEM limit; 64 MiB (v7x; tested) uses SMALL_VMEM_TUNABLES with 62 MiB; chips
with less (e.g. v4) raise ValueError.

Benchmark shape: (1, 10, 75776, 128) bf16 with seq_real = 75,600 (Wan 2.1 14B 720p, Ulysses 4 -> 10 heads/chip).
"""

import contextlib
import contextvars
import functools
import re
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import lax
from jax.ad_checkpoint import checkpoint_name
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

HEAD_DIM = 128

# Trace-time number of real tokens when the model padded its token sequence for this kernel (see seq_real_scope).
_SEQ_REAL = contextvars.ContextVar("wan_flash_seq_real", default=None)


@contextlib.contextmanager
def seq_real_scope(seq_real):
  """While tracing inside this scope, attention calls treat tokens >= seq_real as padding (None: no override).

  Applies to `fixed_max_flash_attention` / `fallback_flag` calls that pass `seq_real=None`; an explicit `seq_real`
  argument takes precedence.
  """
  token = _SEQ_REAL.set(seq_real)
  try:
    yield
  finally:
    _SEQ_REAL.reset(token)


def current_seq_real():
  """The seq_real set by the innermost seq_real_scope, or None."""
  return _SEQ_REAL.get()


MASK_VALUE = -0.7 * float(jnp.finfo(jnp.float32).max)
NUM_LANES = 128
AUG = 2 * HEAD_DIM  # augmented contraction width
VROWS = HEAD_DIM + 8  # rows of the augmented V^T: [v^T; 1; 1; 0 x 6]
BIG = 16384.0  # 2^14, exact in bf16; exp(-BIG) == 0
# Fall back to the online-softmax forward if any row's log2(sum p) under the fixed max is below this (or above its
# negation, or the O accumulator is not finite).
UNDERFLOW_LOG2 = -100.0
# m_i = min(Cauchy-Schwarz bound_i, est_i + EST_MARGIN): l_i >= exp(true_max_i - m_i) >= exp(-EST_MARGIN), so
# log2 l >= -57.7 (underflow impossible); log2 l <= 100 needs true_max_i - est_i < 58 + EST_MARGIN = 98 nats.
EST_MARGIN = 40.0
NS = 512  # sampled real keys per head: per strided group, the largest-norm key and the one most aligned with mu
USE_EST = True  # False: Cauchy-Schwarz bound only (looser max, more fallbacks)
FORCE_FALLBACK = False  # testing only: always run the online-softmax forward
O_BF16_NORM = True  # o = (sum bf16(p) v) / (sum bf16(p)) (consistent rounding; see the forward _finalize)

# Block-size caps: each block is the largest multiple of 128 that divides S_pad and is <= the cap. At S_pad = 75,776
# (= 2^11 * 37) this gives 4736 = 37 * 128 for the forward blocks and the tiled backward kv block, 2048 for the tiled
# backward q block.
BQ = 4736  # forward q block
BKV = 4736  # forward kv block
BKV_COMPUTE = 512  # forward chunk (static loop, last chunk may be shorter)
BQ_COMPUTE_B = 768  # backward chunk (multiple of 128)
TILE_R, TILE_C = 512, 256  # tiled backward: (q rows, kv columns) of one S / dP / dS tile (multiples of 128)
# Tiled backward block caps (bkv cap, bq cap, min bq), tried in order; the first whose q block is >= min bq and whose
# VMEM estimate fits TILED_VMEM_MAX is used. S_pad = 75,776 (Wan 2.1): 4736 x 2048 (a 4736 q block is much slower
# there). S_pad = 18,560 = 145 * 128 (Wan 2.2 TI2V-5B, S = 18,480): the 2048 cap gives a 640 q block (q 640 x kv 3712:
# 20.3 ms for 24 heads), so the second entry picks 3712 x 3712 (17.4 ms).
TILED_BLOCKS = ((4736, 2048, 1024), (4736, 4736, 0), (2048, 4736, 0))
PREP_BLOCK = 4736  # prep kernels (v^T, q / do augmentation)
FB_BQ, FB_BKV, FB_BKVC = 1024, 2048, 1024  # online-softmax fallback
# Pad to S_pad inside the kernels (masked last blocks, no XLA pad / slice copies); see make_config for when it applies.
INPAD = True

VMEM_MIB = 100  # scoped VMEM limit (MiB) of the attention pallas_calls
_MIB = 1024 * 1024


def _cost(flops, transcendentals, bytes_accessed):
  """`pl.CostEstimate` for the attention pallas_calls, so XLA's latency-hiding scheduler can overlap collectives."""
  return pl.CostEstimate(flops=int(flops), transcendentals=int(transcendentals), bytes_accessed=int(bytes_accessed))


# Tiled backward: estimated explicit VMEM (dq + scratch + double-buffered blocks, see _tiled_vmem) must stay below
# this (the rest of the 100 MiB is Mosaic's internal scratch; the benchmark config estimates 82.8 MiB).
TILED_VMEM_MAX = 84 * 1024 * 1024
# Tiled backward q groups: when the whole-head f32 dq^T does not fit next to the backward blocks, the q blocks are split
# into up to this many consecutive ranges, one pallas_call each, so only a group's part of dq^T is resident (dK / dV
# are summed over the groups in f32). make_config uses the fewest groups that fit (1 for the Wan shapes on v6e).
BWD_Q_GROUPS_MAX = 8
# Forward: if set, the kv block is shrunk (to the next smaller block divisor) until the (bkv, bq) bf16 P^T scratch
# fits this many bytes. 0 (v6e): no limit.
FWD_P_VMEM_MAX = 0

# Chips with 64 MiB VMEM per TensorCore (TPU v7x / Ironwood; v6e has 128 MiB), on which the blocks above do not fit.
# These override the module tunables of the same name when the target chip has at most SMALL_VMEM_BYTES of VMEM per
# core (see _tun); other chips use the module values unchanged. Tuned at Wan 2.2 TI2V-5B (S = 18,480) and Wan 2.1 14B
# (S = 75,600) 720p on v7x.
SMALL_VMEM_TUNABLES = {
    "VMEM_MIB": 62,
    "BQ": 4736,
    "BKV": 4736,
    "FWD_P_VMEM_MAX": 20 * 1024 * 1024,
    "BKV_COMPUTE": 512,
    "BQ_COMPUTE_B": 512,
    "TILE_R": 512,
    "TILE_C": 256,
    "TILED_BLOCKS": ((2048, 2048, 1024), (4736, 4736, 0), (2048, 4736, 0)),
    "TILED_VMEM_MAX": 50 * 1024 * 1024,
    "BWD_Q_GROUPS_MAX": 8,
    "PREP_BLOCK": 4736,
}
SMALL_VMEM_BYTES = 64 * _MIB  # chips with at most this much VMEM per core use SMALL_VMEM_TUNABLES
MIN_VMEM_BYTES = 64 * _MIB  # chips with less VMEM per core are not supported
# VMEM per TensorCore by TPU generation, for AOT compilation on a non-TPU host (a live TPU reports its own capacity).
_AOT_VMEM_BYTES = {6: 128 * _MIB, 7: 64 * _MIB}


def _parse_tpu_generation(device_kind):
  """TPU generation from a JAX `device_kind` (e.g. 'TPU v6 lite' -> 6, 'TPU7x' -> 7), or None."""
  match = re.search(r"tpu[\s_-]*v?(\d+)", device_kind.lower())
  return int(match.group(1)) if match else None


def _mesh_device_kind():
  """`device_kind` of the active abstract or concrete mesh ('' if none), e.g. a virtual TPU mesh under CPU AOT."""
  mesh = jax.sharding.get_abstract_mesh()
  if mesh.empty:
    try:
      mesh = jax.sharding.get_mesh()
    except ValueError:
      return ""
    if mesh is None or getattr(mesh, "empty", True):
      return ""
  devices = getattr(mesh, "devices", None)
  sample = devices.flat[0] if getattr(devices, "size", 0) else getattr(mesh, "abstract_device", None)
  kind = getattr(sample, "device_kind", None)
  return kind if isinstance(kind, str) else ""


@functools.lru_cache(maxsize=None)
def _live_vmem_bytes():
  return int(pltpu.get_tpu_info().vmem_capacity_bytes)


def vmem_capacity_bytes():
  """VMEM bytes per TensorCore of the target TPU, or None if unknown.

  On a live TPU backend: `pltpu.get_tpu_info()`. Otherwise (CPU AOT compilation for a virtual TPU mesh, unit tests):
  looked up from the generation in the active mesh's `device_kind`; None without a TPU mesh.
  """
  if jax.default_backend() == "tpu":
    try:
      return _live_vmem_bytes()
    except Exception:  # pylint: disable=broad-except
      return None
  generation = _parse_tpu_generation(_mesh_device_kind())
  return _AOT_VMEM_BYTES.get(generation)


def small_vmem():
  """Whether the target TPU needs SMALL_VMEM_TUNABLES (64 MiB VMEM per core); raises on unsupported smaller chips.

  Unknown capacity (no TPU backend or mesh) uses the module tunables.
  """
  capacity = vmem_capacity_bytes()
  if capacity is None:
    return False
  if capacity < MIN_VMEM_BYTES:
    raise ValueError(
        f"fixed_max_flash_attention needs >= {MIN_VMEM_BYTES // _MIB} MiB VMEM per TensorCore (TPU v5e, v6e, v7x); "
        f"this TPU has {capacity // _MIB} MiB"
    )
  return capacity <= SMALL_VMEM_BYTES


def _tun(name):
  """Module tunable `name` for the target chip: the SMALL_VMEM_TUNABLES override on 64 MiB chips, else the global."""
  if name in SMALL_VMEM_TUNABLES and small_vmem():
    return SMALL_VMEM_TUNABLES[name]
  return globals()[name]


NT_DIMS = (((1,), (1,)), ((), ()))  # a @ b.T
NN_DIMS = (((1,), (0,)), ((), ()))  # a @ b


# ----------------------------------------------------------------------------
# Static per-shape configuration
# ----------------------------------------------------------------------------
class Config(NamedTuple):
  """Static per-shape kernel configuration (padded length, block sizes, backward variant); see make_config."""

  seq_real: int
  s: int  # padded sequence length (multiple of 128)
  bq: int
  bkv: int
  bkv_compute: int
  bq_b: int
  bkv_b: int
  bq_compute_b: int
  prep: int
  fb_bq: int
  fb_bkv: int
  fb_bkvc: int
  tile_r: int
  tile_c: int
  s_in: int = 0  # caller length (<= s); with inpad the kernels read / write length-s_in arrays directly
  inpad: bool = False  # pad in-kernel (rows >= s_in of the last block are masked to zero) instead of jnp.pad
  vmem_limit: int = VMEM_MIB * _MIB  # scoped VMEM limit (bytes) of the attention pallas_calls
  bwd_groups: int = 1  # backward q groups (see BWD_Q_GROUPS_MAX)


def _round_up(x, m):
  return (x + m - 1) // m * m


def _block(s, cap):
  """Largest multiple of 128 that divides s (a multiple of 128) and is <= cap (at least 128)."""
  for b in range(max(min(cap, s) // 128, 1) * 128, 0, -128):
    if s % b == 0:
      return b
  raise ValueError(f"no 128-multiple block divides {s}")


def _block_quality(b):
  if b >= 3072:
    return 1.0
  if b >= 2048:
    return 1.04
  if b >= 1024:
    return 1.12
  if b >= 512:
    return 1.3
  return 1.6


def padded_len(s):
  """Padded kernel length for a caller length s (see the module docstring)."""
  s0 = _round_up(s, 128)
  hi = _round_up(s0, 2048)
  return min(range(s0, hi + 1, 128), key=lambda p: (p * p * _block_quality(_block(p, BQ)), p))


def _tiled_vmem(sp, bq, bkv, bqc, f32_dkv=False):
  """Explicit VMEM bytes of the tiled backward (dq^T for sp rows, P / dS / dS^T, kat / vat, dK^T / dV^T, staging and
  the double-buffered input / output blocks; f32_dkv: f32 dK / dV output blocks, as with q groups)."""
  return (
      sp * HEAD_DIM * 4
      + 3 * bqc * bkv * 2
      + 2 * AUG * bkv * 2
      + 2 * HEAD_DIM * bkv * 4
      + bq * HEAD_DIM * 2
      + 2 * 2 * (bq * AUG * 2 + HEAD_DIM * bq * 2)
      + 4 * 2 * bkv * HEAD_DIM * 2
      + (2 * 2 * bkv * HEAD_DIM * 2 if f32_dkv else 0)
  )


def _group_sizes(nq, groups):
  """Splits nq q blocks into `groups` consecutive ranges (sizes differ by at most one, larger first)."""
  return [nq // groups + (1 if g < nq % groups else 0) for g in range(groups)]


def make_config(s, seq_real):
  """Static config for caller length s and seq_real real tokens (reads the module tunables at call time).

  Backward blocks: the first TILED_BLOCKS entry whose q block is >= its min q block and whose tiled backward fits
  TILED_VMEM_MAX with the fewest q groups (<= BWD_Q_GROUPS_MAX) of the resident f32 dq^T.
  """
  if not 1 <= seq_real <= s:
    raise ValueError(f"seq_real={seq_real} must be in [1, {s}]")
  sp = padded_len(s)
  max_groups = max(_tun("BWD_Q_GROUPS_MAX"), 1)
  bqc = _tun("BQ_COMPUTE_B")
  tile_r, tile_c = _tun("TILE_R"), _tun("TILE_C")
  if bqc % 128 or tile_r % 128 or tile_c % 128:
    raise ValueError(f"BQ_COMPUTE_B={bqc}, TILE_R={tile_r} and TILE_C={tile_c} must be multiples of 128")
  fit = None
  for kv_cap, q_cap, *min_q in _tun("TILED_BLOCKS"):
    bq_b, bkv_b = _block(sp, q_cap), _block(sp, kv_cap)
    if bq_b < (min_q[0] if min_q else 0):
      continue
    nq_b = sp // bq_b
    for groups in range(1, min(max_groups, nq_b) + 1):
      rows = _group_sizes(nq_b, groups)[0] * bq_b  # resident dq^T rows (largest group)
      if _tiled_vmem(rows, bq_b, bkv_b, min(bqc, bq_b), groups > 1) <= _tun("TILED_VMEM_MAX"):
        fit = (bq_b, bkv_b, groups)
        break
    if fit:
      break
  if fit is None:
    raise ValueError(
        f"padded sequence {sp} too long: no backward block / q-group split (<= {max_groups} groups) fits "
        f"TILED_VMEM_MAX={_tun('TILED_VMEM_MAX')} bytes"
    )
  bq_b, bkv_b, groups = fit
  fb_bkv = _block(sp, FB_BKV)
  bq, bkv, prep = _block(sp, _tun("BQ")), _block(sp, _tun("BKV")), _block(sp, _tun("PREP_BLOCK"))
  p_max = _tun("FWD_P_VMEM_MAX")
  while p_max and bkv > 128 and bq * bkv * 2 > p_max:
    bkv = _block(sp, bkv - 128)
  # In-kernel padding: only the last block of every kernel may reach past s (so it needs fewer than min(block) pad
  # rows) and the tail rows must be DMA-aligned.
  inpad = INPAD and sp > s and s % 16 == 0 and sp - s < min(bq, bkv, bq_b, bkv_b, prep)
  return Config(
      seq_real=seq_real,
      s=sp,
      bq=bq,
      bkv=bkv,
      bkv_compute=_tun("BKV_COMPUTE"),
      bq_b=bq_b,
      bkv_b=bkv_b,
      bq_compute_b=min(bqc, bq_b),
      prep=prep,
      fb_bq=_block(sp, FB_BQ),
      fb_bkv=fb_bkv,
      fb_bkvc=_block(fb_bkv, FB_BKVC),
      tile_r=tile_r,
      tile_c=tile_c,
      s_in=s if inpad else sp,
      inpad=inpad,
      vmem_limit=_tun("VMEM_MIB") * _MIB,
      bwd_groups=groups,
  )


def _kv_tail(kv_start, rows, cols, kv_axis, seq_real):
  """Augmented-k tail: [1, 1, -BIG*(1-b_j), -BIG*b_j, 0...] along the non-kv axis (b_j = kv j is padding)."""
  shape = (rows, cols)
  c = lax.broadcasted_iota(jnp.int32, shape, 1 - kv_axis)
  j = kv_start + lax.broadcasted_iota(jnp.int32, shape, kv_axis)
  b = (j >= seq_real).astype(jnp.float32)
  t = jnp.where(c < 2, 1.0, 0.0)
  t = jnp.where(c == 2, -BIG * (1.0 - b), t)
  t = jnp.where(c == 3, -BIG * b, t)
  return t.astype(jnp.bfloat16)


# ----------------------------------------------------------------------------
# Forward kernel
# ----------------------------------------------------------------------------
def kernel(
    kst_ref,
    mu_ref,
    ks_ref,
    mpad_ref,
    q_ref,
    k_ref,
    vt_ref,
    o_ref,
    nl_ref,
    flag_ref,
    qat_scr,
    ka_scr,
    pt_scr,
    acc_scr,
    l_scr,
    *,
    seq_real,
    bq,
    bkv,
    bkv_compute,
    s_in=None,
):
  """Forward for one (head, q block, kv block) grid step.

  kst_ref: (H, 4) f32 SMEM: [max ||k_j||, max ||k_j - mu||] over the real keys, then the same over the pad keys.
  mu_ref: (8, D) bf16, row 0 = mean real key mu, row 1 = mean pad key mu' (rows 2..7 zero).
  ks_ref: (NS, D) bf16 sampled real keys: est_i = max_j q_i.ks_j is a lower bound of the real rows' true max.
  mpad_ref: (1, bq) f32: exact row max (+1) for the pad rows (pad rows only see the pad keys, so it is computed
    exactly outside); unused for real rows.
  q_ref: (bq, D) bf16; k_ref: (bkv, D) bf16; vt_ref: (136, bkv) bf16 = [v^T; 1; 1; 0...]
    (Transfer: HBM -> VMEM via BlockSpec).
  Outputs: o_ref (bq, D) bf16; nl_ref (2, bq) bf16 = [-lse_hi; -lse_lo] (the backward rebuilds its q operand from q
    and these rows, see _q_aug); flag_ref (8, 128) f32 = min / max_i log2(l_i) (fallback detector).
  qat_scr: (256, bq) bf16 = [q^T; -m; 0; a; 1-a; 0...] built at kv block 0.
  ka_scr: (bkv, 256) bf16 = [k, 1, 1, -BIG(1-b), -BIG b, 0...]. pt_scr: (bkv, bq) bf16 = P^T of this step.
  acc_scr: (136, bq) f32 = [O^T; l; l; ...]. l_scr: (8, bq) f32 partial f32 row sums.
  """
  h = pl.program_id(0)
  qi = pl.program_id(1)
  ki = pl.program_id(2)
  nk = pl.num_programs(2)

  @pl.when(ki == 0)
  def _init():
    qf = q_ref[...].astype(jnp.float32)
    if s_in is not None:  # in-kernel padding: rows >= s_in of the last q block are out of bounds (garbage) -> 0
      rq = qi * bq + lax.broadcasted_iota(jnp.int32, qf.shape, 0)
      qf = jnp.where(rq < s_in, qf, 0.0)
    qst = qf.T.astype(jnp.bfloat16)  # (D, bq)
    qsf = qst.astype(jnp.float32)
    norm = jnp.sqrt(jnp.sum(qsf * qsf, axis=0, keepdims=True))  # (1, bq)
    qmus = lax.dot_general(mu_ref[...], qst, NN_DIMS, preferred_element_type=jnp.float32)  # (8, bq)
    i1 = qi * bq + lax.broadcasted_iota(jnp.int32, (1, bq), 1)
    pad_row = i1 >= seq_real  # pad rows only see pad keys, real rows only real keys
    qmu = jnp.where(pad_row, qmus[1:2, :], qmus[0:1, :])
    b1 = norm * jnp.where(pad_row, kst_ref[h, 2], kst_ref[h, 0])  # ||q|| max ||k||
    rn = norm * jnp.where(pad_row, kst_ref[h, 3], kst_ref[h, 1])
    b2 = qmu + rn  # q.mu + ||q|| max ||k - mu||
    # Both are upper bounds of every logit of the row; pad each by 2^-6 of its magnitude (rounding) and +1.
    bound = jnp.minimum(b1 * (1.0 + 2.0**-6), b2 + (jnp.abs(qmu) + rn) * 2.0**-6) + 1.0
    if USE_EST:
      # est = max over the sampled real keys of the exact logits (lower bound of the row max); m only has to be
      # within the exp range of the true max, so m = min(bound, est + EST_MARGIN) (see EST_MARGIN).
      est = None
      for c in range(0, NS, 128):
        sc = lax.dot_general(ks_ref[c : c + 128, :], qst, NN_DIMS, preferred_element_type=jnp.float32)  # (128, bq)
        mc = jnp.max(sc, axis=0, keepdims=True)
        est = mc if est is None else jnp.maximum(est, mc)
      bound = jnp.minimum(bound, est + EST_MARGIN)
    neg_m = jnp.where(pad_row, -mpad_ref[...], -bound)  # (1, bq)
    r = lax.broadcasted_iota(jnp.int32, (HEAD_DIM, bq), 0)
    i = qi * bq + lax.broadcasted_iota(jnp.int32, (HEAD_DIM, bq), 1)
    a = (i >= seq_real).astype(jnp.float32)
    tail = jnp.where(r == 0, neg_m, 0.0)
    tail = jnp.where(r == 2, a, tail)
    tail = jnp.where(r == 3, 1.0 - a, tail)
    qat_scr[:HEAD_DIM, :] = qst
    qat_scr[HEAD_DIM:, :] = tail.astype(jnp.bfloat16)
    acc_scr[...] = jnp.zeros_like(acc_scr)
    l_scr[...] = jnp.zeros_like(l_scr)

  # The kv tail depends on the kv block only through its padding: write it at block 0 (fresh q block) and for every
  # block that contains padding (padding is a suffix, so all blocks after the first padded one are rewritten).
  @pl.when(jnp.logical_or(ki == 0, (ki + 1) * bkv > seq_real))
  def _write_tail():
    ka_scr[:, HEAD_DIM:] = _kv_tail(ki * bkv, bkv, HEAD_DIM, 0, seq_real)

  if s_in is None:
    ka_scr[:, :HEAD_DIM] = k_ref[...]
  else:
    # Only the last kv block reaches past s_in (make_config): mask its out-of-bounds rows there.
    @pl.when(ki < nk - 1)
    def _k_full():
      ka_scr[:, :HEAD_DIM] = k_ref[...]

    @pl.when(ki == nk - 1)
    def _k_last():
      rk = ki * bkv + lax.broadcasted_iota(jnp.int32, (bkv, HEAD_DIM), 0)
      ka_scr[:, :HEAD_DIM] = jnp.where(rk < s_in, k_ref[...].astype(jnp.float32), 0.0).astype(ka_scr.dtype)

  # Static (unrolled) chunk loop; the last chunk may be shorter when bkv_compute does not divide bkv
  # (e.g. bkv = 4736 = 37 * 128).
  for start in range(0, bkv, bkv_compute):
    size = min(bkv_compute, bkv - start)
    ka = ka_scr[start : start + size, :]  # (size, 256)
    s_t = lax.dot_general(ka, qat_scr[...], NN_DIMS, preferred_element_type=jnp.float32)  # (size, bq)
    p_f = jnp.exp(s_t)
    # Row sum of the f32 p (sum over kv = sublane axis here: plain vreg adds, the VPU has slack).
    l_scr[...] += jnp.sum(p_f.reshape(size // 8, 8, p_f.shape[1]), axis=0)
    pt_scr[start : start + size, :] = p_f.astype(jnp.bfloat16)

  acc_scr[...] += lax.dot_general(
      vt_ref[...], pt_scr[...], NN_DIMS, preferred_element_type=jnp.float32
  )  # (136, bq), K = bkv

  @pl.when(ki == nk - 1)
  def _finalize():
    l = jnp.sum(l_scr[...], axis=0, keepdims=True)  # (1, bq), sum of f32 p (as the baseline's l)
    # Normalise O by the sum of the SAME bf16-rounded p that multiplied V (MXU ones row of [V^T; 1]): with m != row
    # max, bf16(p_max) is not exactly 1, and dividing by the f32 sum would leave a 2^-9 per-row scale error that the
    # backward's di = rowsum(o * do) amplifies into dq / dk. lse keeps the f32 l (exact p in the bwd).
    l_o = acc_scr[HEAD_DIM : HEAD_DIM + 1, :] if O_BF16_NORM else l
    o_ref[...] = (acc_scr[:HEAD_DIM, :] * (1.0 / l_o)).T.astype(o_ref.dtype)
    log2l = jnp.log2(l)
    neg_m = qat_scr[HEAD_DIM : HEAD_DIM + 1, :].astype(jnp.float32)  # exactly the -m used
    lse = jnp.log(l) - neg_m  # (1, bq)
    hi = lse.astype(jnp.bfloat16).astype(jnp.float32)
    lo = (lse - hi).astype(jnp.bfloat16).astype(jnp.float32)
    nl_ref[0:1, :] = (-hi).astype(nl_ref.dtype)
    nl_ref[1:2, :] = (-lo).astype(nl_ref.dtype)
    rows = lax.broadcasted_iota(jnp.int32, flag_ref.shape, 0)
    i1 = qi * bq + lax.broadcasted_iota(jnp.int32, log2l.shape, 1)
    min_real = jnp.min(jnp.where(i1 < seq_real, log2l, jnp.inf))
    # Sublane 0: min_i log2(l_i); 1: max_i; 2..7: min over the real rows only (diagnostics).
    # The accumulator must be finite too (huge |v| with a large l could overflow O; NaN compares False -> inf).
    acc_ok = jnp.max(jnp.abs(acc_scr[...])) < jnp.inf
    max_l = jnp.where(acc_ok, jnp.max(log2l), jnp.inf)
    flag_ref[...] = jnp.where(rows == 0, jnp.min(log2l), jnp.where(rows == 1, max_l, min_real))


def _flash_fwd_fixed(kst, mu, ks, mpad, q, k, vt, cfg):
  h, s_q, d = q.shape  # s_q = cfg.s_in (in-kernel padding) or cfg.s
  s = cfg.s
  bq, bkv = cfg.bq, cfg.bkv
  nq = s // bq
  s_in = s_q if s_q < s else None
  return pl.pallas_call(
      functools.partial(kernel, seq_real=cfg.seq_real, bq=bq, bkv=bkv, bkv_compute=cfg.bkv_compute, s_in=s_in),
      grid=(h, nq, s // bkv),
      in_specs=[
          pl.BlockSpec(memory_space=pltpu.SMEM),
          pl.BlockSpec((None, 8, d), lambda hi, qi, ki: (hi, 0, 0)),
          pl.BlockSpec((None, NS, d), lambda hi, qi, ki: (hi, 0, 0)),
          pl.BlockSpec((None, 1, bq), lambda hi, qi, ki: (hi, 0, qi)),
          pl.BlockSpec((None, bq, d), lambda hi, qi, ki: (hi, qi, 0)),
          pl.BlockSpec((None, bkv, d), lambda hi, qi, ki: (hi, ki, 0)),
          pl.BlockSpec((None, VROWS, bkv), lambda hi, qi, ki: (hi, 0, ki)),
      ],
      out_specs=[
          pl.BlockSpec((None, bq, d), lambda hi, qi, ki: (hi, qi, 0)),
          pl.BlockSpec((None, 2, bq), lambda hi, qi, ki: (hi, 0, qi)),
          pl.BlockSpec((None, 8, NUM_LANES), lambda hi, qi, ki: (hi, qi, 0)),
      ],
      out_shape=[
          jax.ShapeDtypeStruct((h, s_q, d), q.dtype),
          jax.ShapeDtypeStruct((h, 2, s), q.dtype),
          jax.ShapeDtypeStruct((h, nq * 8, NUM_LANES), jnp.float32),
      ],
      scratch_shapes=[
          pltpu.VMEM((AUG, bq), jnp.bfloat16),
          pltpu.VMEM((bkv, AUG), jnp.bfloat16),
          pltpu.VMEM((bkv, bq), jnp.bfloat16),
          pltpu.VMEM((VROWS, bq), jnp.float32),
          pltpu.VMEM((8, bq), jnp.float32),
      ],
      compiler_params=pltpu.CompilerParams(
          dimension_semantics=("parallel", "arbitrary", "arbitrary"),
          vmem_limit_bytes=cfg.vmem_limit,
      ),
      # q @ [k; tail]^T (K = AUG) and P @ [v^T; 1; 1; 0] (VROWS); k / v^T re-read once per q block.
      cost_estimate=_cost(2 * h * s * s * (AUG + VROWS), h * s * s, 2 * h * s * (2 * d + nq * (d + VROWS))),
  )(kst, mu, ks, mpad, q, k, vt)


# ----------------------------------------------------------------------------
# Fallback forward (online softmax), used only if the fixed max would under/overflow.
# ----------------------------------------------------------------------------
def _segment_mask(q_start, kv_start, shape, q_axis, seq_real):
  q_ids = q_start + lax.broadcasted_iota(jnp.int32, shape, q_axis)
  kv_ids = kv_start + lax.broadcasted_iota(jnp.int32, shape, 1 - q_axis)
  return (q_ids < seq_real) == (kv_ids < seq_real)


def _online_kernel(q_ref, k_ref, v_ref, o_ref, lse_ref, m_scr, l_scr, acc_scr, *, seq_real, bq, bkv, bkv_compute):
  """Online-softmax forward; same logits bf16(q) @ k^T as the fixed-max kernel."""
  qi = pl.program_id(1)
  ki = pl.program_id(2)
  nk = pl.num_programs(2)

  @pl.when(ki == 0)
  def _init():
    m_scr[...] = jnp.full_like(m_scr, MASK_VALUE)
    l_scr[...] = jnp.zeros_like(l_scr)
    acc_scr[...] = jnp.zeros_like(acc_scr)

  repeats = bkv_compute // NUM_LANES

  def body(c, carry):
    start = pl.multiple_of(c * bkv_compute, bkv_compute)
    k = k_ref[pl.ds(start, bkv_compute), :]
    v = v_ref[pl.ds(start, bkv_compute), :]
    s = lax.dot_general(q_ref[...], k, NT_DIMS, preferred_element_type=jnp.float32)
    mask = _segment_mask(qi * bq, ki * bkv + start, s.shape, 0, seq_real)
    s = jnp.where(mask, s, MASK_VALUE)
    m_prev = m_scr[...]
    l_prev = l_scr[...]
    m_next = jnp.maximum(m_prev, s.max(axis=-1)[:, None])
    p = jnp.exp(s - jnp.tile(m_next, (1, repeats)))
    alpha = jnp.exp(m_prev - m_next)
    l_scr[...] = lax.broadcast_in_dim(p.sum(axis=-1), l_prev.shape, (0,)) + alpha * l_prev
    m_scr[...] = m_next
    pv = lax.dot_general(p.astype(v.dtype), v, NN_DIMS, preferred_element_type=jnp.float32)
    acc_scr[...] = alpha * acc_scr[...] + pv
    return carry

  lax.fori_loop(0, bkv // bkv_compute, body, None, unroll=True)

  @pl.when(ki == nk - 1)
  def _finalize():
    l = l_scr[...]
    o_ref[...] = (acc_scr[...] * (1.0 / l)).astype(o_ref.dtype)
    lse_ref[...] = m_scr[...] + jnp.log(l)


def _flash_fwd_online(q, k, v, cfg):
  """Exact online-softmax forward (the fallback when the fixed row max under- or overflows) -> (o, lse)."""
  h, s, d = q.shape
  bq, bkv, bkvc = cfg.fb_bq, cfg.fb_bkv, cfg.fb_bkvc
  o, lse = pl.pallas_call(
      functools.partial(_online_kernel, seq_real=cfg.seq_real, bq=bq, bkv=bkv, bkv_compute=bkvc),
      grid=(h, s // bq, s // bkv),
      in_specs=[
          pl.BlockSpec((None, bq, d), lambda hi, qi, ki: (hi, qi, 0)),
          pl.BlockSpec((None, bkv, d), lambda hi, qi, ki: (hi, ki, 0)),
          pl.BlockSpec((None, bkv, d), lambda hi, qi, ki: (hi, ki, 0)),
      ],
      out_specs=[
          pl.BlockSpec((None, bq, d), lambda hi, qi, ki: (hi, qi, 0)),
          pl.BlockSpec((None, bq, NUM_LANES), lambda hi, qi, ki: (hi, qi, 0)),
      ],
      out_shape=[
          jax.ShapeDtypeStruct((h, s, d), q.dtype),
          jax.ShapeDtypeStruct((h, s, NUM_LANES), jnp.float32),
      ],
      scratch_shapes=[
          pltpu.VMEM((bq, NUM_LANES), jnp.float32),
          pltpu.VMEM((bq, NUM_LANES), jnp.float32),
          pltpu.VMEM((bq, d), jnp.float32),
      ],
      compiler_params=pltpu.CompilerParams(
          dimension_semantics=("parallel", "arbitrary", "arbitrary"),
          vmem_limit_bytes=cfg.vmem_limit,
      ),
      cost_estimate=_cost(4 * h * s * s * d, h * s * s, 2 * h * s * d * (2 + 2 * (s // bq))),
  )(q, k, v)
  return o, lse[:, :, :1]  # (H, S, 1) natural-log logsumexp


# ----------------------------------------------------------------------------
# Fused backward kernel
# ----------------------------------------------------------------------------
def bwd_kernel(
    qb_ref,
    qt_ref,
    doa_ref,
    dot_ref,
    k_ref,
    v_ref,
    dq_hbm,
    dk_ref,
    dv_ref,
    kat_scr,
    vat_scr,
    dq_scr,
    dkt_scr,
    dvt_scr,
    p_scr,
    dq_stage,
    sem,
    ds_scr,
    dst_scr,
    *,
    seq_real,
    bq,
    bkv,
    bq_compute,
    tile,
    s_in=None,
    q_off=0,
    last_group=True,
):
  """Fused (tiled) backward for one (head, kv block, q block) grid step.

  Scores are (q, kv): S = qb @ kat (= s - lse - mask), P = exp(S), dP - di = doa @ vat, dS = P (dP - di).
  Per bq_compute-row chunk, S / dP / P / dS are computed per tile = (rt, wt) and stored straight to VMEM as bf16 P,
  dS and dS^T (the transpose is an XLU op on the tile), so the f32 score tiles are never spilled; then three M = 128
  matmuls per chunk: dV^T += dO^T P, dK^T += Q^T dS and dQ^T += K^T dS^T (all with the 256x256 MXU weight tiles fully
  used; dQ = dS K would half-fill them, N = 128).
  qb_ref: (bq, 256) bf16 [q, -lse_hi, -lse_lo, a, 1-a, 0...]; qt_ref: (D, bq) bf16 q^T;
  doa_ref: (bq, 256) bf16 [do, -di_hi, -di_lo, 0...]; dot_ref: (D, bq) bf16 do^T;
  k_ref, v_ref: (bkv, D) bf16  (Transfer: HBM -> VMEM via BlockSpec).
  dq_hbm: (H, S, D) bf16 in HBM (memory_space=ANY), written by manual DMA on the last kv block.
  dk_ref, dv_ref: (bkv, D) bf16 outputs written at the last q block.
  kat_scr: (256, bkv) bf16 = [k^T; 1; 1; -BIG(1-b); -BIG b; 0...]; vat_scr: (256, bkv) bf16 = [v^T; 1; 1; 0...]
    (both built at q block 0). dq_scr: (D, rows) f32 dq^T accumulator of this call's q blocks, resident in VMEM.
    dkt_scr, dvt_scr: (D, bkv) f32. p_scr: (bq_compute, bkv) bf16 P of the chunk. dq_stage: (bq, D) bf16 DMA staging
    buffer. ds_scr (bq_compute, bkv) bf16 dS, dst_scr (bkv, bq_compute) bf16 dS^T.
  q_off / last_group (q groups): this call covers q blocks q_off .. q_off + nq - 1 (dq_scr holds only their rows;
    dk / dv are this group's partial sums); last_group: it contains the last q block.
  All state is per head (reset at kv block 0 / q block 0), so the head grid axis is parallel.
  """
  h = pl.program_id(0)
  ki = pl.program_id(1)
  qi = pl.program_id(2)
  nk = pl.num_programs(1)
  nq = pl.num_programs(2)

  @pl.when(qi == 0)
  def _init():
    dkt_scr[...] = jnp.zeros_like(dkt_scr)
    dvt_scr[...] = jnp.zeros_like(dvt_scr)
    kf = k_ref[...].astype(jnp.float32)
    vf = v_ref[...].astype(jnp.float32)
    if s_in is not None:  # in-kernel padding: out-of-bounds rows of the last kv block -> 0
      rk = ki * bkv + lax.broadcasted_iota(jnp.int32, kf.shape, 0)
      kf = jnp.where(rk < s_in, kf, 0.0)
      vf = jnp.where(rk < s_in, vf, 0.0)
    kat_scr[:HEAD_DIM, :] = kf.T.astype(kat_scr.dtype)
    kat_scr[HEAD_DIM:, :] = _kv_tail(ki * bkv, HEAD_DIM, bkv, 1, seq_real)
    vat_scr[:HEAD_DIM, :] = vf.T.astype(vat_scr.dtype)
    r = lax.broadcasted_iota(jnp.int32, (AUG - HEAD_DIM, bkv), 0)
    vat_scr[HEAD_DIM:, :] = jnp.where(r < 2, 1.0, 0.0).astype(vat_scr.dtype)

  first_kv = ki == 0
  rt, wt = tile
  # Static (unrolled) loops; the last chunk / tile may be shorter (all sizes are multiples of 128).
  for start in range(0, bq, bq_compute):
    size = min(bq_compute, bq - start)
    for r0 in range(0, size, rt):
      rs = min(rt, size - r0)
      qa = qb_ref[start + r0 : start + r0 + rs, :]  # (rs, 256)
      da = doa_ref[start + r0 : start + r0 + rs, :]  # (rs, 256)
      for c0 in range(0, bkv, wt):
        w = min(wt, bkv - c0)
        s = lax.dot_general(qa, kat_scr[:, c0 : c0 + w], NN_DIMS, preferred_element_type=jnp.float32)
        dp = lax.dot_general(da, vat_scr[:, c0 : c0 + w], NN_DIMS, preferred_element_type=jnp.float32)  # dP - di
        p = jnp.exp(s)
        p_scr[r0 : r0 + rs, c0 : c0 + w] = p.astype(jnp.bfloat16)
        ds_b = (p * dp).astype(jnp.bfloat16)
        ds_scr[r0 : r0 + rs, c0 : c0 + w] = ds_b
        dst_scr[c0 : c0 + w, r0 : r0 + rs] = ds_b.T
    dvt_scr[...] += lax.dot_general(
        dot_ref[:, start : start + size], p_scr[:size, :], NN_DIMS, preferred_element_type=jnp.float32
    )  # (D, bkv), K = chunk
    dkt_scr[...] += lax.dot_general(
        qt_ref[:, start : start + size], ds_scr[:size, :], NN_DIMS, preferred_element_type=jnp.float32
    )  # (D, bkv), K = chunk
    dqt_c = lax.dot_general(
        kat_scr[:HEAD_DIM, :], dst_scr[:, :size], NN_DIMS, preferred_element_type=jnp.float32
    )  # (D, size), K = bkv
    col = pl.multiple_of(qi * bq + start, 128)
    prev = dq_scr[:, pl.ds(col, size)]
    dq_scr[:, pl.ds(col, size)] = jnp.where(first_kv, 0.0, prev) + dqt_c

  @pl.when(qi == nq - 1)
  def _write_dkv():
    dk_ref[...] = dkt_scr[...].T.astype(dk_ref.dtype)
    dv_ref[...] = dvt_scr[...].T.astype(dv_ref.dtype)

  @pl.when(ki == nk - 1)
  def _write_dq():
    row = pl.multiple_of(qi * bq, bq)
    dq_stage[...] = dq_scr[:, pl.ds(row, bq)].T.astype(dq_stage.dtype)  # (bq, D)
    if q_off:
      row = pl.multiple_of((qi + q_off) * bq, bq)  # global row of this block in dq_hbm
    if s_in is None or not last_group:
      copy = pltpu.make_async_copy(dq_stage, dq_hbm.at[h, pl.ds(row, bq), :], sem)
      copy.start()
      copy.wait()
    else:
      # dq_hbm has s_in rows: the last q block writes only its in-bounds rows (static count).
      tail = s_in - (s_in // bq) * bq if s_in % bq else bq

      @pl.when(qi < nq - 1)
      def _full():
        copy = pltpu.make_async_copy(dq_stage, dq_hbm.at[h, pl.ds(row, bq), :], sem)
        copy.start()
        copy.wait()

      @pl.when(qi == nq - 1)
      def _tail():
        copy = pltpu.make_async_copy(dq_stage.at[pl.ds(0, tail), :], dq_hbm.at[h, pl.ds(row, tail), :], sem)
        copy.start()
        copy.wait()


def _flash_bwd(qb, qt, doa, dot, k, v, cfg):
  """Fused tiled backward pallas_call(s) -> (dq, dk, dv).

  With cfg.bwd_groups > 1, one pallas_call per consecutive range of q blocks: each keeps only its dq^T
  rows in VMEM and DMAs them into the shared dq (threaded through the calls by input / output aliasing); the f32
  partial dK / dV of the groups are summed in XLA."""
  if cfg.bwd_groups <= 1:
    return _flash_bwd_call(qb, qt, doa, dot, k, v, cfg)
  sizes = _group_sizes(cfg.s // cfg.bq_b, cfg.bwd_groups)
  dq, dks, dvs = None, [], []
  q_off = 0
  for g, nq in enumerate(sizes):
    dq, dk_g, dv_g = _flash_bwd_call(
        qb, qt, doa, dot, k, v, cfg, q_off=q_off, nq=nq, last_group=g == len(sizes) - 1, dkv_dtype=jnp.float32, dq_in=dq
    )
    dks.append(dk_g)
    dvs.append(dv_g)
    q_off += nq
  return dq, sum(dks).astype(k.dtype), sum(dvs).astype(v.dtype)


def _flash_bwd_call(qb, qt, doa, dot, k, v, cfg, *, q_off=0, nq=None, last_group=True, dkv_dtype=None, dq_in=None):
  """One fused backward pallas_call over q blocks q_off .. q_off + nq - 1 (default: all) -> (dq, dk, dv).

  dq_in: dq of the previous q groups (aliased to the dq output, whose other rows this call leaves untouched)."""
  h, s_k, d = k.shape  # s_k = cfg.s_in (in-kernel padding) or cfg.s
  s = cfg.s
  s_in = s_k if s_k < s else None
  bq, bkv, bqc = cfg.bq_b, cfg.bkv_b, cfg.bq_compute_b
  nq = s // bq if nq is None else nq
  s_dq = nq * bq  # rows of the resident dq accumulator
  dkv_dtype = k.dtype if dkv_dtype is None else dkv_dtype
  kern = functools.partial(
      bwd_kernel,
      seq_real=cfg.seq_real,
      bq=bq,
      bkv=bkv,
      bq_compute=bqc,
      tile=(cfg.tile_r, cfg.tile_c),
      s_in=s_in,
      q_off=q_off,
      last_group=last_group,
  )

  def q_map(hi, ki, qi):
    del ki
    return (hi, qi + q_off, 0)

  def qt_map(hi, ki, qi):
    del ki
    return (hi, 0, qi + q_off)

  in_specs = [
      pl.BlockSpec((None, bq, AUG), q_map),
      pl.BlockSpec((None, d, bq), qt_map),
      pl.BlockSpec((None, bq, AUG), q_map),
      pl.BlockSpec((None, d, bq), qt_map),
      pl.BlockSpec((None, bkv, d), lambda hi, ki, qi: (hi, ki, 0)),
      pl.BlockSpec((None, bkv, d), lambda hi, ki, qi: (hi, ki, 0)),
  ]
  args = (qb, qt, doa, dot, k, v)
  aliases = {}
  if dq_in is not None:
    in_specs.append(pl.BlockSpec(memory_space=pl.ANY))
    args += (dq_in,)
    aliases = {6: 0}
    full_kern = kern

    def _drop_aliased_dq(*refs):  # the kernel writes the dq output, which is the same buffer as the dq input
      return full_kern(*refs[:6], *refs[7:])

    kern = _drop_aliased_dq

  frac = nq * bq / s
  return pl.pallas_call(
      kern,
      grid=(h, s // bkv, nq),
      in_specs=in_specs,
      out_specs=[
          pl.BlockSpec(memory_space=pl.ANY),
          pl.BlockSpec((None, bkv, d), lambda hi, ki, qi: (hi, ki, 0)),
          pl.BlockSpec((None, bkv, d), lambda hi, ki, qi: (hi, ki, 0)),
      ],
      out_shape=[
          jax.ShapeDtypeStruct((h, s_k, d), k.dtype),
          jax.ShapeDtypeStruct((h, s_k, d), dkv_dtype),
          jax.ShapeDtypeStruct((h, s_k, d), dkv_dtype),
      ],
      scratch_shapes=[
          pltpu.VMEM((AUG, bkv), jnp.bfloat16),
          pltpu.VMEM((AUG, bkv), jnp.bfloat16),
          pltpu.VMEM((d, s_dq), jnp.float32),
          pltpu.VMEM((d, bkv), jnp.float32),
          pltpu.VMEM((d, bkv), jnp.float32),
          pltpu.VMEM((bqc, bkv), jnp.bfloat16),
          pltpu.VMEM((bq, d), k.dtype),
          pltpu.SemaphoreType.DMA(()),
          pltpu.VMEM((bqc, bkv), jnp.bfloat16),
          pltpu.VMEM((bkv, bqc), jnp.bfloat16),
      ],
      input_output_aliases=aliases,
      compiler_params=pltpu.CompilerParams(
          # Heads are independent (all state resets per head), so megacore chips may split them across cores.
          dimension_semantics=("parallel", "arbitrary", "arbitrary"),
          vmem_limit_bytes=cfg.vmem_limit,
      ),
      # S = [q; tail] @ [k; tail]^T (K = AUG), dP = [do; -di] @ [v; 1]^T (K = AUG), dV, dK, dQ (K = bkv each);
      # the q-side operands (qb, qt, doa, dot) are re-read once per kv block.
      cost_estimate=_cost(
          frac * 2 * h * s * s * (2 * AUG + 3 * d),
          frac * h * s * s,
          2 * h * s * (frac * 5 * d + (s // bkv) * 2 * frac * (AUG + d)),
      ),
  )(*args)


# ----------------------------------------------------------------------------
# Prep kernels and statistics
# ----------------------------------------------------------------------------
def _hi_lo(x):
  """Splits f32 x into bf16 hi + lo. hi truncates via bit masking: XLA's excess-precision simplification would
  otherwise fold f32 -> bf16 -> f32 into a no-op and make lo == 0."""
  hi_f = lax.bitcast_convert_type(lax.bitcast_convert_type(x, jnp.uint32) & jnp.uint32(0xFFFF0000), jnp.float32)
  hi = hi_f.astype(jnp.bfloat16)  # exact
  lo = (x - hi_f).astype(jnp.bfloat16)
  return hi, lo


def _row_mask(x, blk, s_in):
  """Zeroes the rows >= s_in of the (blk, D) block of grid step program_id(1) (in-kernel padding; None: no-op)."""
  if s_in is None:
    return x
  row = pl.program_id(1) * blk + lax.broadcasted_iota(jnp.int32, x.shape, 0)
  return jnp.where(row < s_in, x, 0.0)


def _prep_in(x, cfg):
  """Static s_in for the prep kernels: the caller length if x is unpadded (in-kernel padding), else None."""
  return x.shape[1] if x.shape[1] < cfg.s else None


def _vt_kernel(v_ref, vt_ref, *, blk, s_in):
  """v (blk, D) -> vt (136, blk) = [v^T; 1; 1; 0 x 6]."""
  vt_ref[:HEAD_DIM, :] = _row_mask(v_ref[...].astype(jnp.float32), blk, s_in).T.astype(vt_ref.dtype)
  r = lax.broadcasted_iota(jnp.int32, (VROWS - HEAD_DIM, vt_ref.shape[1]), 0)
  vt_ref[HEAD_DIM:, :] = jnp.where(r < 2, 1.0, 0.0).astype(vt_ref.dtype)


def _vt_aug(v, cfg):
  """(H, S_in, D) -> (H, 136, S) = [v^T; 1; 1; 0 x 6] (Pallas, avoids XLA relayout copies)."""
  h, _, d = v.shape
  s = cfg.s
  blk = cfg.prep
  return pl.pallas_call(
      functools.partial(_vt_kernel, blk=blk, s_in=_prep_in(v, cfg)),
      grid=(h, s // blk),
      in_specs=[pl.BlockSpec((None, blk, d), lambda hi, i: (hi, i, 0))],
      out_specs=pl.BlockSpec((None, VROWS, blk), lambda hi, i: (hi, 0, i)),
      out_shape=jax.ShapeDtypeStruct((h, VROWS, s), v.dtype),
      compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel", "parallel")),
  )(v)


def _do_kernel(o_ref, do_ref, doa_ref, dot_ref, *, blk, s_in):
  """o, do (blk, D) -> doa (blk, 256) = [do, -di_hi, -di_lo, 0...], dot (D, blk) = do^T; di = rowsum(o*do)."""
  dof = _row_mask(do_ref[...].astype(jnp.float32), blk, s_in)
  do = dof.astype(doa_ref.dtype)
  di = jnp.sum(_row_mask(o_ref[...].astype(jnp.float32), blk, s_in) * dof, axis=1, keepdims=True)  # (blk, 1)
  hi = di.astype(jnp.bfloat16).astype(jnp.float32)
  lo = (di - hi).astype(jnp.bfloat16).astype(jnp.float32)
  lane = lax.broadcasted_iota(jnp.int32, dof.shape, 1)
  tail = jnp.where(lane == 0, -hi, jnp.where(lane == 1, -lo, 0.0))
  doa_ref[:, :HEAD_DIM] = do
  doa_ref[:, HEAD_DIM:] = tail.astype(doa_ref.dtype)
  dot_ref[...] = dof.T.astype(dot_ref.dtype)


def _do_aug(o, do, cfg):
  h, _, d = do.shape
  s = cfg.s
  blk = cfg.prep
  return pl.pallas_call(
      functools.partial(_do_kernel, blk=blk, s_in=_prep_in(do, cfg)),
      grid=(h, s // blk),
      in_specs=[pl.BlockSpec((None, blk, d), lambda hi, i: (hi, i, 0))] * 2,
      out_specs=[
          pl.BlockSpec((None, blk, AUG), lambda hi, i: (hi, i, 0)),
          pl.BlockSpec((None, d, blk), lambda hi, i: (hi, 0, i)),
      ],
      out_shape=[
          jax.ShapeDtypeStruct((h, s, AUG), do.dtype),
          jax.ShapeDtypeStruct((h, d, s), do.dtype),
      ],
      compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel", "parallel")),
  )(o, do)


def _q_kernel(q_ref, nl_ref, qb_ref, qt_ref, *, seq_real, blk, s_in):
  """q (blk, D), -lse hi/lo (2, blk) -> qb (blk, 256) = [q, -lse_hi, -lse_lo, a, 1-a, 0...], qt (D, blk) = q^T."""
  qf = _row_mask(q_ref[...].astype(jnp.float32), blk, s_in)
  q = qf.astype(qb_ref.dtype)
  nl = nl_ref[...].astype(jnp.float32).T  # (blk, 2)
  lane = lax.broadcasted_iota(jnp.int32, (blk, HEAD_DIM), 1)
  row = pl.program_id(1) * blk + lax.broadcasted_iota(jnp.int32, (blk, HEAD_DIM), 0)
  a = (row >= seq_real).astype(jnp.float32)
  tail = jnp.where(lane == 0, nl[:, 0:1], jnp.where(lane == 1, nl[:, 1:2], 0.0))
  tail = jnp.where(lane == 2, a, jnp.where(lane == 3, 1.0 - a, tail))
  qb_ref[:, :HEAD_DIM] = q
  qb_ref[:, HEAD_DIM:] = tail.astype(qb_ref.dtype)
  qt_ref[...] = qf.T.astype(qt_ref.dtype)


def _q_aug(q, neg_lse, cfg):
  """Rebuilds the backward's q operands from q and -lse hi/lo (H, 2, S) (Pallas, no XLA concat / transpose)."""
  h, _, d = q.shape
  s = cfg.s
  blk = cfg.prep
  return pl.pallas_call(
      functools.partial(_q_kernel, seq_real=cfg.seq_real, blk=blk, s_in=_prep_in(q, cfg)),
      grid=(h, s // blk),
      in_specs=[
          pl.BlockSpec((None, blk, d), lambda hi, i: (hi, i, 0)),
          pl.BlockSpec((None, 2, blk), lambda hi, i: (hi, 0, i)),
      ],
      out_specs=[
          pl.BlockSpec((None, blk, AUG), lambda hi, i: (hi, i, 0)),
          pl.BlockSpec((None, d, blk), lambda hi, i: (hi, 0, i)),
      ],
      out_shape=[
          jax.ShapeDtypeStruct((h, s, AUG), q.dtype),
          jax.ShapeDtypeStruct((h, d, s), q.dtype),
      ],
      compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel", "parallel")),
  )(q, neg_lse)


def _pad_row_max(qp, kp):
  """(H, n, D) x (H, n, D) bf16 -> (H, n) f32 exact row max of qp @ kp^T, in row chunks if the scores are large."""
  h, n, d = qp.shape
  if h * n * n * 4 <= (1 << 28):
    return jnp.max(jnp.einsum("hqd,hkd->hqk", qp, kp, preferred_element_type=jnp.float32), axis=-1)
  c = 1024
  npad = _round_up(n, c)
  qc = jnp.pad(qp, ((0, 0), (0, npad - n), (0, 0))).reshape(h, npad // c, c, d).transpose(1, 0, 2, 3)
  mc = lax.map(
      lambda x: jnp.max(jnp.einsum("hqd,hkd->hqk", x, kp, preferred_element_type=jnp.float32), axis=-1), qc
  )  # (npad / c, H, c)
  return mc.transpose(1, 0, 2).reshape(h, npad)[:, :n]


def _key_stats(q, k, cfg):
  """Per-head statistics for the fixed row max.

  Real rows only see the real keys: kst (H, 4) f32 = [max ||k_j||, max ||k_j - mu||] over the real keys (+ the same
  over the pad keys), inflated by 2^-7 relative to absorb rounding; mu8 (H, 8, D) bf16 with row 0 = mu (real mean
  key), row 1 = mu' (pad mean). ks (H, NS, D): sampled real keys. Pad rows only see the pad keys, so their row max is
  computed exactly here: mpad (H, 1, S) f32 = max_j s_ij + 1 at the pad rows (0 at the real rows).
  With in-kernel padding q / k have only s_in = cfg.s_in <= S rows; the missing rows are logically zero tokens.
  """
  h, s_k, d = k.shape
  s = cfg.s
  n_ext = s - s_k  # implicit zero tokens (in-kernel padding)
  sr = cfg.seq_real
  n_pad = s - sr
  # Reads bf16 k directly (no f32 copy of k): ||k_j - mu||^2 = ||k_j||^2 - 2 k_j.mu + ||mu||^2 in f32, with a
  # 2^-12 ||k||^2 absolute pad for the cancellation (all products of bf16 values are exact in f32).
  mu = jnp.mean(k[:, :sr, :], axis=1, dtype=jnp.float32).astype(jnp.bfloat16)  # (H, D)
  if n_pad:
    # Mean over the pad keys (the implicit zero tokens add nothing to the sum).
    mup = (jnp.sum(k[:, sr:, :], axis=1, dtype=jnp.float32) / n_pad).astype(jnp.bfloat16)
  else:
    mup = jnp.zeros((h, d), jnp.bfloat16)
  mu8 = jnp.concatenate([mu[:, None, :], mup[:, None, :], jnp.zeros((h, 6, d), jnp.bfloat16)], axis=1)
  ext = ((0, 0), (0, n_ext))
  k2 = jnp.pad(jnp.einsum("hsd,hsd->hs", k, k, preferred_element_type=jnp.float32), ext)  # (H, S)
  kmu = jnp.pad(jnp.einsum("hsd,hd->hs", k, mu, preferred_element_type=jnp.float32), ext)  # (H, S)

  def stats(k2s, kmus, mu_b):
    mu2 = jnp.sum(jnp.square(mu_b.astype(jnp.float32)), axis=-1, keepdims=True)
    k2max = jnp.max(k2s, axis=-1)
    kmax = jnp.sqrt(k2max)  # (H,)
    r2 = jnp.max(k2s - 2.0 * kmus + mu2, axis=-1)
    rmax = jnp.sqrt(jnp.maximum(r2, 0.0) + k2max * 2.0**-12)
    return kmax, rmax

  km, rm = stats(k2[:, :sr], kmu[:, :sr], mu)
  if n_pad:
    kmup = jnp.pad(jnp.einsum("hsd,hd->hs", k[:, sr:, :], mup, preferred_element_type=jnp.float32), ext)
    kmp, rmp = stats(k2[:, sr:], kmup, mup)
  else:
    kmp = rmp = jnp.zeros((h,), jnp.float32)
  kst = jnp.stack([km, rm, kmp, rmp], axis=-1) * (1.0 + 2.0**-7)  # (H, 4)
  # Sampled real keys for the row-max estimate: split the keys into NS/2 strided groups (key j in group j % ng, which
  # keeps the reduction lane-dense) and take, per group, the largest-norm key and the key with the largest k.mu (pad
  # keys excluded). Any real keys give a valid lower bound; these pick the likely maximisers (large-norm outlier /
  # sink keys, keys along the shared mean direction). Indices of groups without real keys are clamped to a real key.
  ng = NS // 2
  sg = _round_up(s, ng)
  real = (jnp.arange(s) < sr)[None, :]
  idx = []
  for score in (k2, kmu):
    sc = jnp.where(real, score, -jnp.inf)
    if sg > s:
      sc = jnp.pad(sc, ((0, 0), (0, sg - s)), constant_values=-jnp.inf)
    idx.append(jnp.argmax(sc.reshape(h, sg // ng, ng), axis=1) * ng + jnp.arange(ng)[None, :])  # (H, ng)
  idx = jnp.minimum(jnp.concatenate(idx, axis=1), sr - 1)  # (H, NS)
  ks = jnp.take_along_axis(k, idx[:, :, None], axis=1)  # (H, NS, D) bf16
  if n_pad:
    if sr < s_k:
      mp = _pad_row_max(q[:, sr:, :], k[:, sr:, :])  # (H, s_k - sr)
      if n_ext:  # the implicit zero keys score 0; the implicit zero rows score 0 against every key
        mp = jnp.concatenate([jnp.maximum(mp, 0.0), jnp.zeros((h, n_ext), jnp.float32)], axis=1)
    else:
      mp = jnp.zeros((h, n_pad), jnp.float32)
    mpad = jnp.concatenate([jnp.zeros((h, sr), jnp.float32), mp + 1.0], axis=1)[:, None, :]
  else:
    mpad = jnp.zeros((h, 1, s), jnp.float32)
  return kst, mu8, ks, mpad


def _flag_stats(flag):
  """flag (H, nq*8, 128): per q block sublane 0 = min_i log2(l_i), 1 = max_i, 2 = min over real rows.
  Returns (min, max, min over real rows)."""
  f = flag.reshape(flag.shape[0], -1, 8, NUM_LANES)
  return jnp.min(f[:, :, 0, :]), jnp.max(f[:, :, 1, :]), jnp.min(f[:, :, 2, :])


# ----------------------------------------------------------------------------
# Forward driver and custom_vjp wiring (inputs (B*H, S_pad, D) bf16)
# ----------------------------------------------------------------------------
def _forward(q, k, v, cfg):
  """Returns o (H,S,D) bf16 and nl (H,2,S) bf16 = [-lse_hi; -lse_lo]."""
  vt = _vt_aug(v, cfg)
  stats = _key_stats(q, k, cfg)
  o, nl, flag = _flash_fwd_fixed(*stats, q, k, vt, cfg)
  fmin, fmax, _ = _flag_stats(flag)
  # Underflow (row sum too small for the fixed max), overflow (m too far below the true max, or a non-finite O
  # accumulator) or NaN -> exact online-softmax fallback.
  bad = jnp.logical_not(jnp.logical_and(fmin >= UNDERFLOW_LOG2, fmax <= -UNDERFLOW_LOG2))
  if FORCE_FALLBACK:
    bad = jnp.array(True)

  def fallback(args):
    q, k, v, _, _ = args
    s_k = q.shape[1]
    if s_k < cfg.s:  # in-kernel padding: the (rare) fallback pads explicitly
      q, k, v = (jnp.pad(x, ((0, 0), (0, cfg.s - s_k), (0, 0))) for x in (q, k, v))
    o2, lse = _flash_fwd_online(q, k, v, cfg)
    hi, lo = _hi_lo(lse)
    nl2 = jnp.swapaxes(jnp.concatenate([-hi, -lo], axis=-1), 1, 2)  # (H, 2, S)
    return o2[:, :s_k, :], nl2

  o, nl = lax.cond(bad, fallback, lambda args: (args[3], args[4]), (q, k, v, o, nl))
  return o, nl


@functools.partial(jax.custom_vjp, nondiff_argnums=(3, 4))
def _attention(q, k, v, cfg, residual_checkpoint_name):
  del residual_checkpoint_name
  o, _ = _forward(q, k, v, cfg)
  return o


def _attention_fwd(q, k, v, cfg, residual_checkpoint_name):
  o, neg_lse = _forward(q, k, v, cfg)
  # Keep only (q, k, v, o, -lse hi/lo): the augmented backward operands are rebuilt in the backward (cheap), so a
  # remat policy that saves / offloads the named residuals moves about one activation's worth instead of six.
  if residual_checkpoint_name is not None:
    o = checkpoint_name(o, residual_checkpoint_name)
    neg_lse = checkpoint_name(neg_lse, residual_checkpoint_name)
  return o, (q, k, v, o, neg_lse)


def _attention_bwd(cfg, residual_checkpoint_name, res, do):
  del residual_checkpoint_name
  q, k, v, o, neg_lse = res
  qb, qt = _q_aug(q, neg_lse, cfg)
  doa, dot = _do_aug(o, do, cfg)
  return _flash_bwd(qb, qt, doa, dot, k, v, cfg)  # [v^T; 1; 1; 0...] is built in-kernel


_attention.defvjp(_attention_fwd, _attention_bwd)


def _prepare(q, k, v, seq_real):
  """[B, H, S, D] -> (B*H, S_pad, D) bf16 (zero-padded), config. seq_real None: the active seq_real_scope, else S."""
  b, h, s, d = q.shape
  if d != HEAD_DIM:
    raise ValueError(f"head_dim must be {HEAD_DIM}, got {d}")
  if k.shape != q.shape or v.shape != q.shape:
    raise ValueError(f"q, k, v shapes must match: {q.shape} {k.shape} {v.shape}")
  if seq_real is None:
    seq_real = current_seq_real()
  cfg = make_config(s, s if seq_real is None else int(seq_real))
  xs = []
  for x in (q, k, v):
    x = x.astype(jnp.bfloat16).reshape(b * h, s, d)
    if cfg.s > s and not cfg.inpad:
      x = jnp.pad(x, ((0, 0), (0, cfg.s - s), (0, 0)))
    xs.append(x)
  return xs, cfg


def fixed_max_flash_attention(q, k, v, *, seq_real=None, scale=None, residual_checkpoint_name=None):
  """Non-causal flash attention over [B, H, S, 128] with a padding suffix (tokens >= seq_real); see module doc.

  Args:
    q, k, v: [B, H, S, 128] arrays (bf16; other dtypes are cast to bf16, o is returned in q's dtype).
    seq_real: static int, number of real (non-padding) tokens; default: the innermost active `seq_real_scope`, else S.
    scale: optional softmax scale multiplied into q (default None: q already scaled).
    residual_checkpoint_name: optional `checkpoint_name` for the residuals o and lse (remat save / offload).
  Returns:
    o: [B, H, S, 128]. Differentiable w.r.t. q, k, v (fused Pallas backward).
  """
  b, h, s, d = q.shape
  dtype = q.dtype
  if scale is not None:
    q = (q.astype(jnp.float32) * scale).astype(jnp.bfloat16)
  (qf, kf, vf), cfg = _prepare(q, k, v, seq_real)
  o = _attention(qf, kf, vf, cfg, residual_checkpoint_name)
  if o.shape[1] > s:
    o = o[:, :s, :]
  return o.reshape(b, h, s, d).astype(dtype)


def fallback_flag(q, k, v, seq_real=None):
  """Diagnostics: (min_i log2(l_i), max_i log2(l_i), min over real rows) under the fixed max; the fallback runs
  iff min < UNDERFLOW_LOG2 or max > -UNDERFLOW_LOG2 (or either is NaN)."""
  (q, k, v), cfg = _prepare(q, k, v, seq_real)
  stats = _key_stats(q, k, cfg)
  _, _, flag = _flash_fwd_fixed(*stats, q, k, _vt_aug(v, cfg), cfg)
  return _flag_stats(flag)
