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

"""Relative-position attention with per-token sinks, L2 clipping, and log-scaling for Inkling-2."""

import math
from typing import Any, NamedTuple

from flax import nnx
import jax
from jax.ad_checkpoint import checkpoint_name
import jax.numpy as jnp
from maxtext.configs.components import DType
from maxtext.m3.core.sharding import DefaultSharding, Sharding, TensorType, param_metadata
from maxtext.m3.models.inkling2 import inkling2_layers as il
from maxtext.m3.models.inkling2.inkling2_config import Inkling2Config

_DT, _OptArr = jax.typing.DTypeLike, jax.Array | None
_KV_AX, _Q_AX = ("batch", None, "kv_heads", "head_dim"), ("batch", None, "heads", "head_dim")


def _dt(dt: _DT | DType) -> jnp.dtype:
  return jnp.dtype(dt.value if isinstance(dt, DType) else dt)


def _mm_prec(dt: _DT) -> jax.lax.Precision | None:
  return jax.lax.Precision.HIGHEST if jnp.dtype(dt) != jnp.bfloat16 else None


def _proj(in_f: int, out_f: int, s: Sharding, name: str, p_dt, c_dt, ax, *, rngs: nnx.Rngs) -> nnx.Linear:
  kw = {"dtype": c_dt, "param_dtype": p_dt, "precision": _mm_prec(c_dt), "kernel_metadata": param_metadata(s, name, ax)}
  return nnx.Linear(in_f, out_f, use_bias=False, rngs=rngs, **kw)


def _constrain(s: Sharding, x: jax.Array, name: str, axes: tuple[str | None, ...]) -> jax.Array:
  """Constrains activations along axes divisible by their resolved mesh size."""
  if (mesh := jax.sharding.get_abstract_mesh()).empty or mesh.size <= 1:
    return x
  ms = mesh.shape
  kept = [
      ax if (e is None or d % math.prod(ms.get(m, 1) for m in ((e,) if isinstance(e, str) else e)) == 0) else None
      for d, ax, e in zip(x.shape, axes, s(name, axes, TensorType.ACTIVATION), strict=True)
  ]
  return s.constrain(x, name, tuple(kept)) if any(kept) else x


def l2_clip(x: jax.Array, threshold: float) -> jax.Array:
  """Clips trailing-axis vector norms to `threshold` with finite zero-input gradients."""
  x_hi = x.astype(jnp.result_type(x.dtype, jnp.float32))
  sq_norm = jnp.sum(jnp.square(x_hi), axis=-1, keepdims=True)
  norm = jnp.where((pos := sq_norm > 0.0), jnp.sqrt(jnp.where(pos, sq_norm, 1.0)), 0.0)
  return (x_hi * jnp.minimum(threshold / (norm + 1e-6), 1.0)).astype(x.dtype)


def log_scale_tau(position_ids: jax.Array, n_floor: int, alpha: float, dtype: _DT = jnp.float32) -> jax.Array:
  """Computes `1 + alpha * log(max((position_ids + 1) / n_floor, 1))` in `dtype`."""
  if alpha <= 0.0 or n_floor <= 0:
    return jnp.ones_like(position_ids, dtype=dtype)
  # Match PyTorch `(position_ids + 1).float()` ratio precision before upcasting with hidden states.
  pos_f32 = position_ids.astype(jnp.float32) + 1.0
  return (1.0 + alpha * jnp.log(jnp.maximum(pos_f32 / float(n_floor), 1.0))).astype(dtype)


class Inkling2ScaledL2Clip(nnx.Module):
  """Learned `(num_heads, head_dim)` scaling followed by L2 norm clipping."""

  def __init__(self, num_h: int, d: int, threshold: float, scale_axes=("heads", "head_dim"), **kw):
    self.threshold = threshold
    p_dt, sharding = _dt(kw.get("param_dtype", jnp.float32)), kw.get("sharding") or DefaultSharding()
    self.scale = nnx.Param(jnp.ones((num_h, d), dtype=p_dt), **param_metadata(sharding, "scale", scale_axes))

  def __call__(self, x: jax.Array, position_ids: _OptArr = None) -> jax.Array:
    del position_ids
    prec = jnp.result_type(x.dtype, jnp.float32)
    return l2_clip(x.astype(prec) * self.scale[...].astype(prec), self.threshold).astype(x.dtype)


class Inkling2LogScaledL2Clip(Inkling2ScaledL2Clip):
  """`Inkling2ScaledL2Clip` (cast back to `x.dtype`) followed by position log-scaling."""

  def __init__(self, cfg: Inkling2Config, num_h: int, d: int, threshold: float, **kw):
    super().__init__(num_h, d, threshold, **kw)
    self.n_floor, self.alpha = cfg.log_scaling_n_floor, cfg.log_scaling_alpha

  def __call__(self, x: jax.Array, position_ids: _OptArr = None) -> jax.Array:
    if position_ids is None:
      raise ValueError("position_ids is required when log-scaling is enabled.")
    # Cast clipped states back to `x.dtype` before log-scaling to match the reference precision boundary.
    prec = jnp.result_type(x.dtype, jnp.float32)
    tau = log_scale_tau(position_ids, self.n_floor, self.alpha, prec)[..., None, None]
    return (super().__call__(x).astype(prec) * tau).astype(x.dtype)


class Inkling2RelativePositionBias(nnx.Module):
  """Hidden-state-conditioned relative position bias logits over `[0, rel_extent)`."""

  def __init__(self, cfg: Inkling2Config, num_h: int, extent: int, log_scale: bool, p_dt, c_dt, *, s: Sharding, rngs):
    self.num_heads, self.d_rel, self.rel_extent = num_h, (dr := cfg.d_rel), extent
    self.linear = _proj(cfg.hidden_size, num_h * dr, s, "rel_linear", p_dt, c_dt, ("embed", "heads"), rngs=rngs)
    n_kw = {"scale_axes": ("heads", None), "param_dtype": p_dt, "sharding": s}
    n_cls, na = (Inkling2LogScaledL2Clip, (cfg, num_h, dr)) if log_scale else (Inkling2ScaledL2Clip, (num_h, dr))
    self.norm: Inkling2ScaledL2Clip = n_cls(*na, cfg.rel_l2_clip_threshold, **n_kw)
    proj_init = nnx.initializers.normal(0.02)(rngs.params(), (cfg.d_rel, extent), p_dt)
    self.proj = nnx.Param(proj_init, **param_metadata(s, "rel_proj", (None, None)))

  def compute_rel_logits(self, hidden_states: jax.Array, position_ids: jax.Array) -> jax.Array:
    """Computes `[B, H, T_q, rel_extent]` relative bias logits prior to distance gather."""
    b, t_q, _ = hidden_states.shape
    rel_s = self.norm(self.linear(hidden_states).reshape(b, t_q, self.num_heads, self.d_rel), position_ids)
    return jnp.einsum("bthd,de->bhte", rel_s, self.proj[...].astype(rel_s.dtype), precision=_mm_prec(rel_s.dtype))


def blocked_attention_with_bias_and_sinks(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    q_pos: jax.Array,
    kv_pos: jax.Array,
    *,
    q_segment_ids: jax.Array,
    kv_segment_ids: jax.Array,
    rel_logits: jax.Array,
    sinks: jax.Array,
    scaling: float,
    block_size: int,
    window_size: int = 0,
    attention_mask: _OptArr = None,
) -> jax.Array:
  """Memory-bounded online-softmax GQA attention with relative bias and per-token sinks."""
  (b, t_q, n_h, dh), (_, t_kv, n_kv_heads, _), rel_extent = q.shape, k.shape, rel_logits.shape[-1]
  if block_size <= 0 or t_kv <= 0 or n_h % n_kv_heads != 0:
    raise ValueError(f"Invalid block_size={block_size}, t_kv={t_kv}, or heads=({n_h}, {n_kv_heads}).")
  n_rep, eff_block, num_blocks = n_h // n_kv_heads, (eb := min(t_kv, block_size)), (t_kv + eb - 1) // eb
  pad_len, kv_pack = num_blocks * eff_block - t_kv, (k, v, kv_pos, kv_segment_ids)
  kv_pack = tuple(jnp.pad(a, ((0, 0), (0, pad_len)) + ((0, 0),) * (a.ndim - 2)) for a in kv_pack) if pad_len else kv_pack
  if (am := attention_mask) is not None:
    if am.ndim not in (3, 4) or am.shape[-1] != t_kv:
      raise ValueError(f"Unsupported attention_mask shape={am.shape}; expected ndim in (3, 4) with kv_len={t_kv}.")
    am = jnp.pad(am, ((0, 0),) * (am.ndim - 1) + ((0, pad_len),)) if pad_len > 0 else am
    am = am[:, None] if am.ndim == 3 else am
    attention_mask = am[:, :, None] if am.shape[1] == 1 else am.reshape(am.shape[0], n_kv_heads, n_rep, *am.shape[2:])

  qk_dt, qk_prec = (dt := jnp.result_type(q.dtype, k.dtype)), _mm_prec(dt)
  prec, pv_prec = jnp.result_type(qk_dt, jnp.float32), _mm_prec(v.dtype)
  qg, scale_val = q.reshape(b, t_q, n_kv_heads, n_rep, dh), jnp.asarray(scaling, qk_dt)
  # Finite sink logits seed `(m, l, acc)` so all-masked rows stay finite in forward and backward.
  init_m = sinks.reshape(b, n_kv_heads, n_rep, t_q).astype(prec)
  init_state = (init_m, jnp.ones_like(init_m, prec), jnp.zeros((b, n_kv_heads, n_rep, t_q, dh), prec))

  def _add_rel_bias(ops: tuple[jax.Array, jax.Array, jax.Array]) -> jax.Array:
    scores_b, rl, rd = ops
    idx = jnp.broadcast_to(jnp.clip(rd, 0, rel_extent - 1)[:, None], (*rl.shape[:2], *rd.shape[1:]))
    bias = jnp.where(((rd >= 0) & (rd < rel_extent))[:, None], jnp.take_along_axis(rl, idx, axis=-1), 0.0)
    return scores_b + bias.reshape(scores_b.shape).astype(scores_b.dtype)

  def _block_step(blk_idx, carry):
    m, l, acc = carry
    kv_start = blk_idx * eff_block
    k_b, v_b, kv_pos_b, kv_seg_b = (jax.lax.dynamic_slice_in_dim(a, kv_start, eff_block, 1) for a in kv_pack)
    rd = q_pos[:, :, None] - kv_pos_b[:, None, :]
    valid_kv = (kv_seg_b[:, None, :] != 0) & (q_segment_ids[:, :, None] == kv_seg_b[:, None, :])
    m_blk = valid_kv & ((rd >= 0) & (rd < window_size) if window_size > 0 else (rd >= 0))
    scores = jnp.einsum("btkgd,bskd->bkgts", qg, k_b, precision=qk_prec) * scale_val
    scores = jax.lax.cond(jnp.any(m_blk & (rd < rel_extent)), _add_rel_bias, lambda o: o[0], (scores, rel_logits, rd))
    mask_g, scores_hi = m_blk[:, None, None], scores.astype(prec)
    if attention_mask is not None:
      ms = jax.lax.dynamic_slice_in_dim(attention_mask, kv_start, eff_block, axis=-1)
      if ms.dtype == jnp.bool_:
        mask_g = mask_g & ms
      else:
        neg_inf = jnp.isneginf(ms_hi := ms.astype(prec))
        mask_g, scores_hi = mask_g & ~neg_inf, scores_hi + jnp.where(neg_inf, 0.0, ms_hi)
    scores_hi = jnp.where(mask_g, scores_hi, -jnp.inf)
    m_new = jnp.maximum(m, jnp.max(scores_hi, axis=-1))
    alpha = jnp.exp(jnp.minimum(m - m_new, 0.0))
    p_b = jnp.where(mask_g, jnp.exp(jnp.where(mask_g, scores_hi - m_new[..., None], 0.0)), 0.0)
    pv = jnp.einsum("bkgts,bskd->bkgtd", p_b.astype(v_b.dtype), v_b, precision=pv_prec, preferred_element_type=prec)
    return m_new, l * alpha + jnp.sum(p_b, axis=-1), acc * alpha[..., None] + pv

  _, final_l, final_acc = jax.lax.fori_loop(0, num_blocks, _block_step, init_state)
  return jnp.einsum("bkgtd->btkgd", (final_acc / final_l[..., None]).astype(q.dtype)).reshape(b, t_q, n_h, dh)


class Inkling2AttentionCache(NamedTuple):
  """Autoregressive KV and short-convolution decode cache for `Inkling2Attention`."""

  k_cache: jax.Array
  v_cache: jax.Array
  k_conv_state: jax.Array
  v_conv_state: jax.Array
  cache_positions: jax.Array
  write_index: jax.Array
  cache_segment_ids: jax.Array | None = None


class Inkling2Attention(nnx.Module):
  """Unified Inkling-2 sliding-window and global relative-position attention with sinks."""

  def __init__(
      self,
      cfg: Inkling2Config,
      is_sliding: bool,
      sharding=None,
      *,
      param_dtype=None,
      conv_param_dtype=jnp.float32,
      attention_block_size: int = 1024,
      rngs,
  ):
    if attention_block_size <= 0:
      raise ValueError(f"attention_block_size must be > 0; got {attention_block_size}.")
    self.is_sliding, self.sharding = is_sliding, (s := sharding or DefaultSharding())
    p_dt, conv_dt = _dt(cfg.param_dtype if param_dtype is None else param_dtype), _dt(conv_param_dtype)
    self.compute_dtype = c_dt = jnp.dtype(jnp.float64) if p_dt == jnp.float64 else _dt(cfg.compute_dtype)
    h = cfg.resolved_swa_num_attention_heads if is_sliding else cfg.num_attention_heads
    h_kv = cfg.resolved_swa_num_key_value_heads if is_sliding else cfg.num_key_value_heads
    dh = cfg.resolved_swa_head_dim if is_sliding else cfg.head_dim
    d, q_dim, kv_dim = cfg.hidden_size, h * dh, h_kv * dh
    self.num_heads, self.num_kv_heads, self.head_dim, self.sliding_window_size = h, h_kv, dh, cfg.sliding_window_size
    self.eff_rel_extent = ext = cfg.sliding_window_size if is_sliding else cfg.rel_extent
    self.scaling, self.qk_l2_clip_threshold, self.rms_norm_eps = dh**-0.5, cfg.qk_l2_clip_threshold, cfg.rms_norm_eps
    self.conv_kernel_size, self.attention_block_size = cfg.conv_kernel_size, attention_block_size
    self.q_proj = _proj(d, q_dim, s, "q_proj", p_dt, c_dt, ("embed", "heads"), rngs=rngs)
    qn_c, qn_a = (Inkling2ScaledL2Clip, (h, dh)) if is_sliding else (Inkling2LogScaledL2Clip, (cfg, h, dh))
    self.q_norm: Inkling2ScaledL2Clip = qn_c(*qn_a, cfg.qk_l2_clip_threshold, param_dtype=p_dt, sharding=s)
    self.k_proj = _proj(d, kv_dim, s, "k_proj", p_dt, c_dt, ("embed", "kv_heads"), rngs=rngs)
    self.v_proj = _proj(d, kv_dim, s, "v_proj", p_dt, c_dt, ("embed", "kv_heads"), rngs=rngs)
    c: Any = il.Inkling2StaticShortConvolution if is_sliding else il.Inkling2DynamicShortConvolution
    a = (kv_dim, cfg.conv_kernel_size, "kv_heads") if is_sliding else (kv_dim, d, h_kv, cfg.conv_kernel_size)
    dt_sc = conv_dt if is_sliding else p_dt
    self.k_sconv, self.v_sconv = (c(*a, param_dtype=dt_sc, sharding=s, rngs=rngs) for _ in (0, 1))
    self.sink_proj = _proj(d, h, s, "sink_proj", p_dt, c_dt, ("embed", "heads"), rngs=rngs)
    self.relative_position_bias = Inkling2RelativePositionBias(cfg, h, ext, not is_sliding, p_dt, c_dt, s=s, rngs=rngs)
    self.gate_proj = _proj(d, q_dim, s, "gate_proj", p_dt, c_dt, ("embed", "heads"), rngs=rngs)
    self.o_proj = _proj(q_dim, d, s, "o_proj", p_dt, c_dt, ("heads", "embed"), rngs=rngs)

  def init_cache(self, batch_size: int, max_seq_len: int, dtype: _DT | DType | None = None) -> Inkling2AttentionCache:
    """Allocates an empty KV and short-convolution decode cache."""
    c_len = min(max_seq_len, self.sliding_window_size) if self.is_sliding else max_seq_len
    c_dt = self.compute_dtype if dtype is None else _dt(dtype)
    kv_shp = (batch_size, c_len, self.num_kv_heads, self.head_dim)
    c_shp = (batch_size, self.conv_kernel_size - 1, self.num_kv_heads * self.head_dim)
    conv_z = jnp.zeros(c_shp, jnp.result_type(c_dt, jnp.float32))
    kc, vc = (_constrain(self.sharding, jnp.zeros(kv_shp, c_dt), n, _KV_AX) for n in ("k_cache", "v_cache"))
    c_pos, c_seg = jnp.full((batch_size, c_len), -1, jnp.int32), jnp.zeros((batch_size, c_len), jnp.int32)
    return Inkling2AttentionCache(kc, vc, conv_z, conv_z, c_pos, jnp.zeros((batch_size,), jnp.int32), c_seg)

  def _update_cache(self, cache, k, v, position_ids, *, seg, nk_c, nv_c):
    """Writes valid KV tokens per batch row without advancing state on padding tokens."""
    b, c_len = cache.k_cache.shape[:2]
    old_seg = jnp.where(cache.cache_positions >= 0, 1, 0) if cache.cache_segment_ids is None else cache.cache_segment_ids
    old_t, valid = (cache.k_cache, cache.v_cache, cache.cache_positions, old_seg), seg != 0
    pos_in = jnp.where(valid, position_ids.astype(jnp.int32), -1)
    new_t, v_i = (k.astype(cache.k_cache.dtype), v.astype(cache.v_cache.dtype), pos_in, seg), valid.astype(jnp.int32)
    pref, n_val = jnp.cumsum(v_i, axis=1) - 1, jnp.sum(v_i, axis=1)
    w_pos = cache.write_index[:, None] + pref
    keep = valid & ((pref >= n_val[:, None] - c_len) if self.is_sliding else (w_pos < c_len))
    slots = jnp.where(keep, (w_pos % c_len) if self.is_sliding else w_pos, c_len)
    nk, nv, npos, nseg = (c.at[jnp.arange(b)[:, None], slots].set(x, mode="drop") for c, x in zip(old_t, new_t))
    if not self.is_sliding or k.shape[1] == 1:
      k_a, v_a, kv_p, kv_s = nk.astype(k.dtype), nv.astype(v.dtype), npos, nseg
    else:
      k_a, v_a, kv_p, kv_s = (jnp.concatenate([c.astype(x.dtype), x], 1) for c, x in zip(old_t, (k, v, pos_in, seg)))
    nk, nv = _constrain(self.sharding, nk, "k_cache", _KV_AX), _constrain(self.sharding, nv, "v_cache", _KV_AX)
    return k_a, v_a, kv_p, kv_s, Inkling2AttentionCache(nk, nv, nk_c, nv_c, npos, cache.write_index + n_val, nseg)

  def _sconv(self, pr, sc, inp, tag: str, st, segment_ids, need_st):
    kw, proj = {"segment_ids": segment_ids, "conv_state": st, "return_state": need_st}, checkpoint_name(pr(inp), tag)
    res = sc(proj, **kw) if self.is_sliding else sc(proj, inp, **kw)
    return res if need_st else (res, None)

  def __call__(
      self,
      q_input: jax.Array,
      *,
      k_input: _OptArr = None,
      v_input: _OptArr = None,
      position_ids: _OptArr = None,
      segment_ids: _OptArr = None,
      attention_mask: _OptArr = None,
      cache: Inkling2AttentionCache | None = None,
  ) -> jax.Array | tuple[jax.Array, Inkling2AttentionCache]:
    b, t_q, _ = q_input.shape
    k_in, v_in = (q_input if k_input is None else k_input), (q_input if v_input is None else v_input)
    if position_ids is None:
      bp = 0 if cache is None else cache.write_index[:, None]
      position_ids = jnp.broadcast_to(bp + jnp.arange(t_q, dtype=jnp.int32)[None], (b, t_q))
    q_seg = jnp.ones((b, t_q), jnp.int32) if segment_ids is None else segment_ids.astype(jnp.int32)
    q = checkpoint_name(self.q_proj(q_input), "query_proj").reshape(b, t_q, self.num_heads, self.head_dim)
    q = _constrain(self.sharding, self.q_norm(q, position_ids), "query", _Q_AX)
    c0, c1 = (cache.k_conv_state, cache.v_conv_state) if (need_st := cache is not None) else (None, None)
    k_conv, nk_conv = self._sconv(self.k_proj, self.k_sconv, k_in, "key_proj", c0, segment_ids, need_st)
    v_conv, nv_conv = self._sconv(self.v_proj, self.v_sconv, v_in, "value_proj", c1, segment_ids, need_st)
    k = l2_clip(k_conv.reshape(b, -1, self.num_kv_heads, self.head_dim), self.qk_l2_clip_threshold)
    v = il.unweighted_rms_norm(v_conv.reshape(b, -1, self.num_kv_heads, self.head_dim), self.rms_norm_eps)
    k, v = _constrain(self.sharding, k, "key", _KV_AX), _constrain(self.sharding, v, "value", _KV_AX)
    sinks = self.sink_proj(q_input).transpose(0, 2, 1)[..., None]
    rel_logits = self.relative_position_bias.compute_rel_logits(q_input, position_ids)
    upd, k_a, v_a, kv_p, kv_s = None, k, v, position_ids, q_seg
    if cache is not None:
      k_a, v_a, kv_p, kv_s, upd = self._update_cache(cache, k, v, position_ids, seg=q_seg, nk_c=nk_conv, nv_c=nv_conv)
    kw = {"q_segment_ids": q_seg, "kv_segment_ids": kv_s, "rel_logits": rel_logits, "sinks": sinks}
    kw |= {"scaling": self.scaling, "block_size": self.attention_block_size, "attention_mask": attention_mask}
    kw |= {"window_size": self.sliding_window_size if self.is_sliding else 0}
    attn_out = checkpoint_name(blocked_attention_with_bias_and_sinks(q, k_a, v_a, position_ids, kv_p, **kw), "context")
    attn_flat = _constrain(self.sharding, attn_out, "attention_out", _Q_AX).reshape(b, t_q, -1)
    prec = jnp.result_type(q_input.dtype, attn_flat.dtype, jnp.float32)
    gated = (attn_flat.astype(prec) * jax.nn.sigmoid(self.gate_proj(q_input).astype(prec))).astype(attn_flat.dtype)
    out = checkpoint_name(self.o_proj(gated), "out_proj")
    return (out, upd) if upd is not None else out
