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

"""Multi-episode variable-length sequence packing for LingBot-VA (B200 FlexAttention parity on TPU).

Implements opt-in `pack_mode="pack"` matching `wan_va/train.py:_pack_episodes` & `FlexAttnFunc.init_mask`:
- Loads full, uncropped LeRobot v2.1 episodes (no fixed-length `num_frames` truncation).
- Greedily packs distinct episodes up to a per-device `pack_seq_len` token budget without repeating.
- Resets 3D RoPE `grid_id` (`f_shift=0`) independently per packed episode.
- Builds compact block-sparse SplashAttention `MaskInfo` arrays directly on CPU in the background prefetch
  thread (no dense `O(S^2)` materialization, zero JAX recompilation across steps even when clip counts,
  clip lengths, `chunk_size`, and `window_size` vary every step).

Token layout inside each packed sequence of padded length `s_pad` (100% permutation-equivariant to PyTorch's
`[V_noisy, V_cond, A_noisy, A_cond]` layout, verified numerically against `WanTransformer3DModel.forward_train`):
  - `[0 .. half_len - 1]`:           CLEAN half, per frame `f` concatenated `[V_cond(f), A_cond(f)]`
  - `[half_len .. 2*half_len - 1]`:  NOISY half, per frame `f` concatenated `[V_noisy(f), A_noisy(f)]`
  - `[2*half_len .. s_pad - 1]`:     tail padding (`seq_id = -1`)
This `CLEAN | NOISY` ordering makes the `CLEAN -> NOISY` quadrant identically zero (skipped completely) and
packs `CLEAN -> CLEAN` and `NOISY -> CLEAN` into dense lower-triangular diagonal blocks (`block_mask == 2`).
"""

from collections import OrderedDict
from collections.abc import Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
import queue
import threading
from typing import Any

from maxtext.m3.models.lingbot_va.transformer_lingbot_va import get_mesh_id
from maxtext.m3.train.lerobot_dataset import (
    _discover_episode_entries,
    _load_empty_emb,
    _load_raw_episode,
)
import numpy as np


def _pack_sparse_mask_info(
    entries: list[tuple[int, int, int, int]],
    partials: list[np.ndarray] | None,
    *,
    max_active: int,
    max_partial: int,
    blk_h: int,
    blk_w: int,
    num_rows: int,
    bitpack: bool = False,
) -> dict[str, np.ndarray]:
  """Packs `(row, col, block_mask_val, partial_idx)` entries into fixed-shape SplashAttention `MaskInfo` arrays."""
  has_row = {e[0] for e in entries}
  for r in range(num_rows):
    if r not in has_row:
      # Empty output rows (e.g. pure tail-padding blocks) need one block_mask=0 entry so SplashAttention
      # zero-initializes that output tile cleanly in both forward and dKV backward passes.
      entries.append((r, 0, 0, 0))
  entries.sort(key=lambda e: (e[0], e[1]))

  n_act = len(entries)
  n_part = len(partials) if partials is not None else 0
  if n_act > max_active:
    raise ValueError(f"Packed MaskInfo active blocks ({n_act}) exceeded max_active ({max_active}).")
  if n_part > max_partial:
    raise ValueError(f"Packed MaskInfo partial blocks ({n_part}) exceeded max_partial ({max_partial}).")

  active_rows = np.full((max_active,), -1, dtype=np.int32)
  active_cols = np.full((max_active,), -1, dtype=np.int32)
  block_mask = np.zeros((max_active,), dtype=np.int8)
  mask_next = np.zeros((max_active,), dtype=np.int16)
  active_rows[:n_act] = [e[0] for e in entries]
  active_cols[:n_act] = [e[1] for e in entries]
  block_mask[:n_act] = [e[2] for e in entries]
  mask_next[:n_act] = [e[3] for e in entries]

  out: dict[str, np.ndarray] = {
      "mask_next": mask_next,
      "active_rows": active_rows,
      "active_cols": active_cols,
      "block_mask": block_mask,
      "num_active_blocks": np.array([n_act], dtype=np.int32),
  }
  if partials is None:
    # dkv shares transposed partial blocks unpacked from fwd on TPU (eliminates duplicate H2D transfer).
    return out
  if bitpack:
    if blk_w % 8 != 0:
      raise ValueError(f"bitpack=True requires blk_w ({blk_w}) divisible by 8.")
    partial_packed = np.zeros((max_partial, blk_h, blk_w // 8), dtype=np.uint8)
    if n_part > 0:
      partial_packed[:n_part] = np.stack(partials, axis=0)
    out["partial_mask_blocks_packed"] = partial_packed
  else:
    partial_blocks = np.zeros((max_partial, blk_h, blk_w), dtype=np.int8)
    if n_part > 0:
      partial_blocks[:n_part] = np.stack(partials, axis=0)
    out["partial_mask_blocks"] = partial_blocks
  return out


def build_packed_clean_noisy_masks(
    clip_frame_counts: Sequence[int],
    *,
    v_spatial: int,
    a_spatial: int,
    max_frames: int,
    s_pad: int,
    max_clips: int,
    text_len: int,
    chunk_size: int,
    window_size: int,
    block_size: int = 512,
    max_sa_active: int = 2048,
    max_sa_partial: int = 2048,
    max_ca_active: int = 512,
    max_ca_partial: int = 256,
    bitpack_partial_masks: bool = False,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, np.ndarray], dict[str, np.ndarray], float]:
  """Builds compact self-attn & cross-attn `(fwd, dkv)` MaskInfo dicts + exact self-attention density.

  Returns `(sa_fwd, sa_dkv, ca_fwd, ca_dkv, attn_density)`.
  """
  hpf = v_spatial + a_spatial
  half_len = max_frames * hpf
  if 2 * half_len > s_pad:
    raise ValueError(f"2 * max_frames * (v_spatial + a_spatial) = {2 * half_len} exceeds s_pad={s_pad}")
  if s_pad % block_size != 0:
    raise ValueError(f"s_pad={s_pad} must be divisible by block_size={block_size}")
  if text_len % block_size != 0:
    raise ValueError(f"text_len={text_len} must be divisible by block_size={block_size}")
  if len(clip_frame_counts) > max_clips:
    raise ValueError(f"Number of clips ({len(clip_frame_counts)}) exceeds max_clips={max_clips}")

  bq = bkv = block_size
  q_blocks = s_pad // bq
  kv_blocks = s_pad // bkv

  seq_id = np.full(s_pad, -1, dtype=np.int32)
  frame_id = np.full(s_pad, -1, dtype=np.int32)
  noise_id = np.full(s_pad, -1, dtype=np.int8)
  intra_is_act = np.concatenate([np.zeros(v_spatial, dtype=np.int32), np.ones(a_spatial, dtype=np.int32)])

  f_off = 0
  clip_half_spans: list[tuple[int, int, int, int, int]] = []
  for c_idx, n_f in enumerate(clip_frame_counts):
    n_f = int(n_f)
    if n_f <= 0:
      continue
    cs = f_off * hpf
    ce = (f_off + n_f) * hpf
    ns = half_len + cs
    ne = half_len + ce
    clip_half_spans.append((c_idx, cs, ce, ns, ne))
    seq_id[cs:ce] = c_idx
    seq_id[ns:ne] = c_idx
    f_arr = np.repeat(np.arange(n_f, dtype=np.int32), hpf)
    c_arr = (f_arr // chunk_size) * 2 + np.tile(intra_is_act, n_f)
    frame_id[cs:ce] = c_arr
    frame_id[ns:ne] = c_arr
    noise_id[cs:ce] = 1  # CLEAN
    noise_id[ns:ne] = 0  # NOISY
    f_off += n_f

  # 1. Self-attention candidate tiles: CLEAN->CLEAN (causal), NOISY->CLEAN (strictly causal), NOISY->NOISY (same chunk).
  # CLEAN->NOISY is identically zero and never enumerated.
  cand_sa: set[tuple[int, int]] = set()
  band = (chunk_size * hpf) // bkv + 2
  for _, cs, ce, ns, ne in clip_half_spans:
    c_q0, c_q1 = cs // bq, (ce - 1) // bq
    c_k0, c_k1 = cs // bkv, (ce - 1) // bkv
    n_q0, n_q1 = ns // bq, (ne - 1) // bq
    n_k0, n_k1 = ns // bkv, (ne - 1) // bkv
    # Same-chunk clean keys can fall more than one block ahead (e.g.
    # 4 RoboTwin frames span 544 tokens at arbitrary block alignment).
    for qb in range(c_q0, c_q1 + 1):
      for kvb in range(c_k0, min(c_k1, qb + band) + 1):
        cand_sa.add((qb, kvb))
    for qb in range(n_q0, n_q1 + 1):
      for kvb in range(c_k0, c_k1 + 1):
        cand_sa.add((qb, kvb))
    for qb in range(n_q0, n_q1 + 1):
      for kvb in range(max(n_k0, qb - band), min(n_k1, qb + band) + 1):
        cand_sa.add((qb, kvb))

  sq_b = seq_id.reshape(q_blocks, bq)
  sk_b = seq_id.reshape(kv_blocks, bkv)
  fq_b = frame_id.reshape(q_blocks, bq)
  fk_b = frame_id.reshape(kv_blocks, bkv)
  nq_b = noise_id.reshape(q_blocks, bq)
  nk_b = noise_id.reshape(kv_blocks, bkv)

  sa_fwd_e: list[tuple[int, int, int, int]] = []
  sa_dkv_e: list[tuple[int, int, int, int]] = []
  sa_fwd_p: list[np.ndarray] = []
  sa_dkv_p: list[np.ndarray] = []
  sa_true_cnt = 0

  for qb, kvb in sorted(cand_sa):
    qs, ks = sq_b[qb], sk_b[kvb]
    # Fast O(1) short-circuit for homogeneous single-clip tiles.
    if qs[0] >= 0 and qs[0] == qs[-1] and ks[0] == qs[0] and ks[-1] == qs[0]:
      nq0, nq1 = nq_b[qb, 0], nq_b[qb, -1]
      nk0, nk1 = nk_b[kvb, 0], nk_b[kvb, -1]
      if nq0 == nq1 and nk0 == nk1 and nk0 == 1:
        qf_min, qf_max = int(fq_b[qb].min()), int(fq_b[qb].max())
        kf_min, kf_max = int(fk_b[kvb].min()), int(fk_b[kvb].max())
        if (nq0 == 1 and kf_max <= qf_min and qf_max - kf_min <= window_size) or (
            nq0 == 0 and kf_max < qf_min and qf_max - kf_min <= window_size
        ):
          sa_true_cnt += bq * bkv
          sa_fwd_e.append((qb, kvb, 2, 0))
          sa_dkv_e.append((kvb, qb, 2, 0))
          continue
        if kf_min > qf_max or (nq0 == 0 and kf_min >= qf_max) or (qf_min - kf_max > window_size):
          continue

    same = (qs[:, None] == ks[None, :]) & (qs[:, None] >= 0)
    if not np.any(same):
      continue
    qf_t = fq_b[qb, :, None]
    kf_t = fk_b[kvb, None, :]
    qn_t = nq_b[qb, :, None]
    kn_t = nk_b[kvb, None, :]
    tile = (
        same
        & (
            ((qn_t == 1) & (kn_t == 1) & (kf_t <= qf_t))
            | ((qn_t == 0) & (kn_t == 1) & (kf_t < qf_t))
            | ((qn_t == 0) & (kn_t == 0) & (kf_t == qf_t))
        )
        & (np.abs(qf_t - kf_t) <= window_size)
    )
    cnt = int(tile.sum())
    if cnt == 0:
      continue
    sa_true_cnt += cnt
    if cnt == bq * bkv:
      sa_fwd_e.append((qb, kvb, 2, 0))
      sa_dkv_e.append((kvb, qb, 2, 0))
    else:
      fp_i = len(sa_fwd_p)
      if bitpack_partial_masks:
        sa_fwd_p.append(np.packbits(tile, axis=-1))
        dp_i = fp_i
      else:
        sa_fwd_p.append(tile.astype(np.int8))
        dp_i = len(sa_dkv_p)
        sa_dkv_p.append(tile.T.astype(np.int8))
      sa_fwd_e.append((qb, kvb, 1, fp_i))
      sa_dkv_e.append((kvb, qb, 1, dp_i))

  sa_fwd = _pack_sparse_mask_info(
      sa_fwd_e,
      sa_fwd_p,
      max_active=max_sa_active,
      max_partial=max_sa_partial,
      blk_h=bq,
      blk_w=bkv,
      num_rows=q_blocks,
      bitpack=bitpack_partial_masks,
  )
  sa_dkv = _pack_sparse_mask_info(
      sa_dkv_e,
      None if bitpack_partial_masks else sa_dkv_p,
      max_active=max_sa_active,
      max_partial=max_sa_partial,
      blk_h=bkv,
      blk_w=bq,
      num_rows=kv_blocks,
      bitpack=bitpack_partial_masks,
  )

  # 2. Cross-attention MaskInfo: Q = s_pad, KV = max_clips * text_len (1 KV block per clip when text_len == block_size).
  t_bpc = text_len // bkv
  ca_kv_blocks = max_clips * t_bpc
  ca_fwd_e: list[tuple[int, int, int, int]] = []
  ca_dkv_e: list[tuple[int, int, int, int]] = []
  ca_fwd_p: list[np.ndarray] = []
  ca_dkv_p: list[np.ndarray] = []

  for c_idx, cs, ce, ns, ne in clip_half_spans:
    qbs = set(range(cs // bq, (ce - 1) // bq + 1)) | set(range(ns // bq, (ne - 1) // bq + 1))
    for qb in sorted(qbs):
      q_match = sq_b[qb] == c_idx
      cnt_q = int(q_match.sum())
      if cnt_q == 0:
        continue
      for tb in range(c_idx * t_bpc, (c_idx + 1) * t_bpc):
        if cnt_q == bq:
          ca_fwd_e.append((qb, tb, 2, 0))
          ca_dkv_e.append((tb, qb, 2, 0))
        else:
          tile = np.broadcast_to(q_match[:, None], (bq, bkv))
          fp_i = len(ca_fwd_p)
          if bitpack_partial_masks:
            ca_fwd_p.append(np.packbits(tile, axis=-1))
            dp_i = fp_i
          else:
            ca_fwd_p.append(tile.astype(np.int8).copy())
            dp_i = len(ca_dkv_p)
            ca_dkv_p.append(tile.T.astype(np.int8).copy())
          ca_fwd_e.append((qb, tb, 1, fp_i))
          ca_dkv_e.append((tb, qb, 1, dp_i))

  ca_fwd = _pack_sparse_mask_info(
      ca_fwd_e,
      ca_fwd_p,
      max_active=max_ca_active,
      max_partial=max_ca_partial,
      blk_h=bq,
      blk_w=bkv,
      num_rows=q_blocks,
      bitpack=bitpack_partial_masks,
  )
  ca_dkv = _pack_sparse_mask_info(
      ca_dkv_e,
      None if bitpack_partial_masks else ca_dkv_p,
      max_active=max_ca_active,
      max_partial=max_ca_partial,
      blk_h=bkv,
      blk_w=bq,
      num_rows=ca_kv_blocks,
      bitpack=bitpack_partial_masks,
  )

  density = float(sa_true_cnt) / float(s_pad * s_pad)
  return sa_fwd, sa_dkv, ca_fwd, ca_dkv, density


def pack_episode_list(
    episodes: Sequence[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    *,
    max_frames: int,
    max_clips: int,
    text_len: int,
    patch_size: Sequence[int],
    s_pad: int,
    chunk_size: int,
    window_size: int,
    block_size: int = 512,
    max_sa_active: int = 2048,
    max_sa_partial: int = 2048,
    max_ca_active: int = 512,
    max_ca_partial: int = 256,
    cfg_prob: float = 0.0,
    empty_emb: np.ndarray | None = None,
    rng: np.random.Generator | None = None,
    text_dtype: Any | None = None,
    bitpack_partial_masks: bool = False,
) -> dict[str, Any]:
  """Packs a list of raw episodes into one fixed-shape packed sample dict (ready to stack along batch axis)."""
  if not episodes:
    raise ValueError("pack_episode_list requires at least one episode.")
  if len(episodes) > max_clips:
    raise ValueError(f"Got {len(episodes)} episodes > max_clips={max_clips}")

  c_v, _, l_h, l_w = episodes[0][0].shape
  c_a, _, a_h, a_w = episodes[0][1].shape
  text_dim = episodes[0][3].shape[1]
  resolved_text_dtype = episodes[0][3].dtype if text_dtype is None else text_dtype
  p_t, p_h, p_w = patch_size
  if p_t != 1:
    raise ValueError(f"Expected patch_size[0] == 1 for temporal packing, got {p_t}")
  v_spatial = (l_h // p_h) * (l_w // p_w)
  a_spatial = a_h * a_w

  latents = np.zeros((c_v, max_frames, l_h, l_w), dtype=np.float32)
  actions = np.zeros((c_a, max_frames, a_h, a_w), dtype=np.float32)
  actions_mask = np.zeros((c_a, max_frames, a_h, a_w), dtype=np.bool_)
  latent_mask = np.zeros((max_frames,), dtype=np.bool_)
  clip_id_per_frame = np.full((max_frames,), -1, dtype=np.int32)
  text_emb = np.zeros((max_clips * text_len, text_dim), dtype=resolved_text_dtype)
  video_grid_id = np.zeros((4, max_frames * v_spatial), dtype=np.float32)
  action_grid_id = np.zeros((4, max_frames * a_spatial), dtype=np.float32)

  clip_frame_counts: list[int] = []
  f_off = 0
  for c_idx, (ep_lat, ep_act, ep_mask, ep_txt) in enumerate(episodes):
    n_f = int(ep_lat.shape[1])
    if f_off + n_f > max_frames:
      raise ValueError(f"Total packed frames ({f_off + n_f}) exceeds max_frames={max_frames}")
    latents[:, f_off : f_off + n_f] = ep_lat
    actions[:, f_off : f_off + n_f] = ep_act
    actions_mask[:, f_off : f_off + n_f] = ep_mask
    latent_mask[f_off : f_off + n_f] = True
    clip_id_per_frame[f_off : f_off + n_f] = c_idx

    txt = ep_txt
    if cfg_prob > 0.0 and empty_emb is not None and rng is not None and float(rng.random()) < cfg_prob:
      txt = empty_emb
    text_emb[c_idx * text_len : (c_idx + 1) * text_len] = txt

    # Independent per-episode RoPE grid_id starting at f_shift=0 (matching `wan_va/train.py:_add_noise`).
    vg = get_mesh_id(n_f, l_h // p_h, l_w // p_w, t=0, f_w=1, f_shift=0, action=False)
    ag = get_mesh_id(n_f, a_h, a_w, t=1, f_w=1, f_shift=0, action=True)
    video_grid_id[:, f_off * v_spatial : (f_off + n_f) * v_spatial] = vg
    action_grid_id[:, f_off * a_spatial : (f_off + n_f) * a_spatial] = ag

    clip_frame_counts.append(n_f)
    f_off += n_f

  sa_fwd, sa_dkv, ca_fwd, ca_dkv, density = build_packed_clean_noisy_masks(
      clip_frame_counts,
      v_spatial=v_spatial,
      a_spatial=a_spatial,
      max_frames=max_frames,
      s_pad=s_pad,
      max_clips=max_clips,
      text_len=text_len,
      chunk_size=chunk_size,
      window_size=window_size,
      block_size=block_size,
      max_sa_active=max_sa_active,
      max_sa_partial=max_sa_partial,
      max_ca_active=max_ca_active,
      max_ca_partial=max_ca_partial,
      bitpack_partial_masks=bitpack_partial_masks,
  )

  return {
      "latents": latents,
      "actions": actions,
      "actions_mask": actions_mask,
      "latent_mask": latent_mask,
      "clip_id_per_frame": clip_id_per_frame,
      "encoder_hidden_states": text_emb,
      "video_grid_id": video_grid_id,
      "action_grid_id": action_grid_id,
      "sa_fwd": sa_fwd,
      "sa_dkv": sa_dkv,
      "ca_fwd": ca_fwd,
      "ca_dkv": ca_dkv,
      "active_frames": np.array(f_off, dtype=np.int32),
      "num_clips": np.array(len(clip_frame_counts), dtype=np.int32),
      "attn_density": np.array(density, dtype=np.float32),
      "chunk_size": np.array(chunk_size, dtype=np.int32),
      "window_size": np.array(window_size, dtype=np.int32),
  }


def _stack_nested(samples: Sequence[dict[str, Any]]) -> dict[str, Any]:
  """Recursively stacks a list of identically structured sample dicts along axis 0."""
  out: dict[str, Any] = {}
  for k, v0 in samples[0].items():
    if isinstance(v0, dict):
      out[k] = _stack_nested([s[k] for s in samples])
    else:
      out[k] = np.stack([s[k] for s in samples], axis=0)
  return out


def lerobot_packed_batches(
    data_dir: str,
    batch_size: int,
    seed: int,
    *,
    obs_cam_keys: Sequence[str],
    max_frames: int,
    max_clips: int,
    text_len: int,
    action_dim: int,
    action_per_frame: int,
    patch_size: Sequence[int],
    s_pad: int,
    used_action_ids: Sequence[int] = (),
    norm_stat: Mapping[str, Sequence[float]] | None = None,
    env_type: str = "",
    cfg_prob: float = 0.0,
    empty_emb_path: str = "",
    chunk_size: int = 2,
    window_size: int = 72,
    randomize_chunk_window: bool = True,
    block_size: int = 512,
    max_sa_active: int = 2048,
    max_sa_partial: int = 2048,
    max_ca_active: int = 512,
    max_ca_partial: int = 256,
    cache_episodes: int = 3000,
    prefetch: int = 4,
    num_pack_workers: int = 8,
    text_dtype: Any = np.float32,
    bitpack_partial_masks: bool = False,
) -> Iterator[dict[str, Any]]:
  """Infinite seeded iterator of multi-episode packed NumPy batches with parallel mask building & prefetch."""
  entries = _discover_episode_entries(data_dir, obs_cam_keys)
  empty_emb = _load_empty_emb(data_dir, text_len, empty_emb_path, text_dtype=text_dtype) if cfg_prob > 0.0 else None
  rng = np.random.default_rng(seed)
  order = np.arange(len(entries))
  cache: OrderedDict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = OrderedDict()

  def _get_episode(idx: int):
    if idx in cache:
      cache.move_to_end(idx)
      return cache[idx]
    raw = _load_raw_episode(
        entries[idx],
        target_text_len=text_len,
        action_dim=action_dim,
        action_per_frame=action_per_frame,
        used_action_ids=used_action_ids,
        norm_stat=norm_stat,
        env_type=env_type,
        text_dtype=text_dtype,
    )
    if cache_episodes > 0:
      cache[idx] = raw
      if len(cache) > cache_episodes:
        cache.popitem(last=False)
    return raw

  cursor_ref = [len(order)]
  pending_ep: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None] = [None]

  def _next_episode():
    if cursor_ref[0] >= len(order):
      rng.shuffle(order)
      cursor_ref[0] = 0
    idx = int(order[cursor_ref[0]])
    cursor_ref[0] += 1
    return _get_episode(idx)

  def _collect_one_pack_episodes() -> list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    clips: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    acc_frames = 0
    max_scans = max(len(order) + 1, 64)
    for _ in range(max_scans):
      if pending_ep[0] is not None:
        ep = pending_ep[0]
        pending_ep[0] = None
      else:
        ep = _next_episode()
      ep_f = int(ep[0].shape[1])
      if ep_f > max_frames:
        continue
      if clips and (acc_frames + ep_f > max_frames or len(clips) >= max_clips):
        pending_ep[0] = ep
        break
      clips.append(ep)
      acc_frames += ep_f
      if acc_frames == max_frames or len(clips) >= max_clips:
        break
    if not clips:
      raise ValueError(f"No episodes fit within max_frames={max_frames}.")
    return clips

  def _build_pack_task(args):
    ep_list, cs, ws, pack_seed = args
    return pack_episode_list(
        ep_list,
        max_frames=max_frames,
        max_clips=max_clips,
        text_len=text_len,
        patch_size=patch_size,
        s_pad=s_pad,
        chunk_size=cs,
        window_size=ws,
        block_size=block_size,
        max_sa_active=max_sa_active,
        max_sa_partial=max_sa_partial,
        max_ca_active=max_ca_active,
        max_ca_partial=max_ca_partial,
        cfg_prob=cfg_prob,
        empty_emb=empty_emb,
        rng=np.random.default_rng(pack_seed),
        text_dtype=text_dtype,
        bitpack_partial_masks=bitpack_partial_masks,
    )

  workers = max(1, min(num_pack_workers, batch_size))

  def _make_batch(pool: ThreadPoolExecutor | None) -> dict[str, Any]:
    tasks = []
    # Match PyTorch `wan_va/train.py` where chunk_size in [1, 4], window_size in [4, 64] per step.
    step_cs = int(rng.integers(1, 5)) if randomize_chunk_window else int(chunk_size)
    step_ws = int(rng.integers(4, 65)) if randomize_chunk_window else int(window_size)
    for _ in range(batch_size):
      ep_list = _collect_one_pack_episodes()
      pack_seed = int(rng.integers(0, 2**31 - 1))
      tasks.append((ep_list, step_cs, step_ws, pack_seed))
    if pool is not None and len(tasks) > 1:
      samples = list(pool.map(_build_pack_task, tasks))
    else:
      samples = [_build_pack_task(t) for t in tasks]
    return _stack_nested(samples)

  if prefetch <= 0:
    pool = ThreadPoolExecutor(max_workers=workers) if workers > 1 else None
    try:
      while True:
        yield _make_batch(pool)
    finally:
      if pool is not None:
        pool.shutdown(wait=False)

  q: queue.Queue[dict[str, Any] | BaseException] = queue.Queue(maxsize=prefetch)
  stop = threading.Event()

  def _producer():
    pool = ThreadPoolExecutor(max_workers=workers) if workers > 1 else None
    try:
      while not stop.is_set():
        q.put(_make_batch(pool))
    except BaseException as exc:  # pylint: disable=broad-exception-caught
      q.put(exc)
    finally:
      if pool is not None:
        pool.shutdown(wait=False)

  thread = threading.Thread(target=_producer, daemon=True)
  thread.start()
  try:
    while True:
      item = q.get()
      if isinstance(item, BaseException):
        raise item
      yield item
  finally:
    stop.set()
