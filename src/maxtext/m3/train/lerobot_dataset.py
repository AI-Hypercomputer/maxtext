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

"""LeRobot v2.1 precomputed-latent dataset loader for M3 diffusion video-action training.

Reads standard LeRobot v2.1 parquet episodes (`meta/info.json`, `meta/episodes.jsonl`,
`data/chunk-*/episode_*.parquet`) paired with precomputed Wan 2.2 VAE latents and UMT5 text
embeddings (`latents/chunk-*/<cam_key>/episode_*_<start>_<end>.pth`), as shipped by
`robbyant/libero-long-lerobot` and `robbyant/robotwin-clean-and-aug-lerobot`.
"""

from collections import OrderedDict
from collections.abc import Iterator, Mapping, Sequence
import json
import os
import queue
import threading
from typing import Any

import numpy as np


def _discover_episode_entries(
    data_dir: str,
    obs_cam_keys: Sequence[str],
) -> list[dict[str, Any]]:
  """Discovers all episodes in `data_dir` whose parquet and camera latent `.pth` files exist on disk."""
  repo_dirs: list[str] = []
  for root, _, files in os.walk(data_dir):
    if os.path.basename(root) == "meta" and "info.json" in files:
      repo_dirs.append(os.path.dirname(root))
  repo_dirs.sort()
  if not repo_dirs:
    raise FileNotFoundError(f"No LeRobot dataset (meta/info.json) found under {data_dir}")

  entries: list[dict[str, Any]] = []
  for repo_dir in repo_dirs:
    with open(os.path.join(repo_dir, "meta", "info.json"), "r", encoding="utf-8") as f:
      info = json.load(f)
    chunks_size = int(info.get("chunks_size", 1000))
    episodes_path = os.path.join(repo_dir, "meta", "episodes.jsonl")
    with open(episodes_path, "r", encoding="utf-8") as f:
      for line in f:
        line = line.strip()
        if not line:
          continue
        ep = json.loads(line)
        ep_idx = int(ep["episode_index"])
        chunk_idx = ep_idx // chunks_size
        parquet_path = os.path.join(repo_dir, "data", f"chunk-{chunk_idx:03d}", f"episode_{ep_idx:06d}.parquet")
        if not os.path.isfile(parquet_path):
          continue
        action_cfgs = ep.get("action_config") or [{"start_frame": 0, "end_frame": int(ep["length"])}]
        for acfg in action_cfgs:
          start_f = int(acfg["start_frame"])
          end_f = int(acfg["end_frame"])
          cam_paths = [
              os.path.join(
                  repo_dir,
                  "latents",
                  f"chunk-{chunk_idx:03d}",
                  cam_key,
                  f"episode_{ep_idx:06d}_{start_f}_{end_f}.pth",
              )
              for cam_key in obs_cam_keys
          ]
          if all(os.path.isfile(p) for p in cam_paths):
            entries.append(
                {
                    "parquet_path": parquet_path,
                    "cam_paths": cam_paths,
                    "start_frame": start_f,
                    "end_frame": end_f,
                }
            )
  if not entries:
    raise FileNotFoundError(
        f"Found LeRobot metadata under {data_dir}, but no episodes had matching parquet and latent .pth files "
        f"for obs_cam_keys={list(obs_cam_keys)}."
    )
  return entries


def _get_relative_pose(pose: np.ndarray) -> np.ndarray:
  """Computes relative translation and quaternion `(x, y, z, w)` w.r.t. frame 0 (matching `Robbyant/lingbot-va`)."""
  pose = np.asarray(pose, dtype=np.float64)
  if pose.shape[0] == 0:
    return pose.astype(np.float32)
  rel_trans = pose[:, :3] - pose[0:1, :3]
  q = pose[:, 3:7]
  q_norm = np.linalg.norm(q, axis=1, keepdims=True)
  q = np.where(q_norm > 1e-12, q / np.maximum(q_norm, 1e-12), np.array([[0.0, 0.0, 0.0, 1.0]]))
  # Quaternion inverse of frame 0: q0_inv = (-x, -y, -z, w)
  q0_inv = np.array([-q[0, 0], -q[0, 1], -q[0, 2], q[0, 3]], dtype=np.float64)
  # Hamilton product q0_inv * q in scalar-last (x, y, z, w) convention
  x1, y1, z1, w1 = q0_inv
  x2, y2, z2, w2 = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
  rx = w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2
  ry = w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2
  rz = w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2
  rw = w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2
  rel_quat = np.stack([rx, ry, rz, rw], axis=1)
  return np.concatenate([rel_trans, rel_quat], axis=1).astype(np.float32)


def _align_and_normalize_actions(
    raw_actions: np.ndarray,
    start_frame: int,
    frame_ids: np.ndarray,
    latent_num_frames: int,
    action_dim: int,
    action_per_frame: int,
    used_action_ids: Sequence[int],
    norm_stat: Mapping[str, Sequence[float]] | None,
    env_type: str = "",
) -> tuple[np.ndarray, np.ndarray]:
  """Aligns raw parquet actions to latent frames, maps into `action_dim`, and applies quantile normalization."""
  act_shift = max(0, int(frame_ids[0]) - start_frame) if len(frame_ids) > 0 else 0
  frame_stride = int(frame_ids[1] - frame_ids[0]) if len(frame_ids) > 1 else 1
  actions = np.asarray(raw_actions[act_shift:], dtype=np.float32)
  if env_type == "robotwin_tshape" and actions.shape[1] >= 16:
    left_act = _get_relative_pose(actions[:, :7])
    right_act = _get_relative_pose(actions[:, 8:15])
    actions = np.concatenate([left_act, actions[:, 7:8], right_act, actions[:, 15:16]], axis=1)

  # Pad leading frame-0 conditioning steps (matching `LatentLeRobotDataset._action_post_process`).
  # Wan 2.2 VAE temporal downsample factor is 4, so frame 0 corresponds to `frame_stride * 4` raw action steps.
  pad_lead = frame_stride * 4
  actions = np.pad(actions, ((pad_lead, 0), (0, 0)), mode="constant", constant_values=0.0)
  required = latent_num_frames * action_per_frame
  if actions.shape[0] < required:
    actions = np.pad(actions, ((0, required - actions.shape[0]), (0, 0)), mode="constant", constant_values=0.0)
  else:
    actions = actions[:required]

  aligned = np.zeros((required, action_dim), dtype=np.float32)
  mask = np.zeros((required, action_dim), dtype=np.bool_)
  channel_ids = list(used_action_ids) if used_action_ids else list(range(min(actions.shape[1], action_dim)))
  for src_idx, dst_idx in enumerate(channel_ids):
    if src_idx < actions.shape[1] and dst_idx < action_dim:
      aligned[:, dst_idx] = actions[:, src_idx]
      mask[:, dst_idx] = True

  if norm_stat and "q01" in norm_stat and "q99" in norm_stat:
    q01 = np.asarray(norm_stat["q01"], dtype=np.float32).reshape(1, -1)
    q99 = np.asarray(norm_stat["q99"], dtype=np.float32).reshape(1, -1)
    aligned = (aligned - q01) / (q99 - q01 + 1e-6) * 2.0 - 1.0
    aligned = np.clip(aligned, -1.5, 1.5)

  aligned = np.where(mask, aligned, 0.0)
  aligned = np.reshape(aligned, (latent_num_frames, action_per_frame, action_dim)).transpose(2, 0, 1)[..., None]
  mask = np.reshape(mask, (latent_num_frames, action_per_frame, action_dim)).transpose(2, 0, 1)[..., None]
  return aligned, mask


def _load_raw_episode(
    entry: Mapping[str, Any],
    *,
    target_text_len: int,
    action_dim: int,
    action_per_frame: int,
    used_action_ids: Sequence[int],
    norm_stat: Mapping[str, Sequence[float]] | None,
    env_type: str = "",
    text_dtype: Any = np.float32,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
  """Reads and aligns one full episode from disk (cacheable across steps)."""
  import pyarrow.parquet as pq  # pylint: disable=import-outside-toplevel
  import torch  # pylint: disable=import-outside-toplevel

  cam_latents = []
  text_emb = None
  frame_ids = None
  latent_num_frames = 0
  for cam_path in entry["cam_paths"]:
    data = torch.load(cam_path, map_location="cpu", weights_only=False)
    f_lat = int(data["latent_num_frames"])
    h_lat = int(data["latent_height"])
    w_lat = int(data["latent_width"])
    lat = data["latent"].float().numpy().reshape(f_lat, h_lat, w_lat, -1)
    cam_latents.append(lat)
    if text_emb is None:
      text_emb = data["text_emb"].float().numpy()
      frame_ids = np.asarray(data["frame_ids"], dtype=np.int64)
      latent_num_frames = f_lat

  # Tile cameras and transpose to channel-first `(C, F, H, W)`.
  if env_type == "robotwin_tshape" and len(cam_latents) >= 3:
    wrist_latents = np.concatenate(cam_latents[1:], axis=2)
    cat_latents = np.concatenate([wrist_latents, cam_latents[0]], axis=1).transpose(3, 0, 1, 2).astype(np.float32)
  else:
    cat_latents = np.concatenate(cam_latents, axis=2).transpose(3, 0, 1, 2).astype(np.float32)

  table = pq.read_table(entry["parquet_path"], columns=["action"])
  raw_actions = np.asarray(table["action"].to_pylist(), dtype=np.float32)
  start_f, end_f = int(entry["start_frame"]), int(entry["end_frame"])
  raw_actions = raw_actions[start_f:end_f]

  actions, actions_mask = _align_and_normalize_actions(
      raw_actions,
      start_frame=start_f,
      frame_ids=frame_ids,
      latent_num_frames=latent_num_frames,
      action_dim=action_dim,
      action_per_frame=action_per_frame,
      used_action_ids=used_action_ids,
      norm_stat=norm_stat,
      env_type=env_type,
  )

  # Crop or pad text embeddings to `target_text_len`.
  if text_emb.shape[0] >= target_text_len:
    text_emb = text_emb[:target_text_len]
  else:
    text_emb = np.pad(text_emb, ((0, target_text_len - text_emb.shape[0]), (0, 0)), mode="constant")
  return cat_latents, actions, actions_mask, text_emb.astype(text_dtype)


def _load_empty_emb(
    data_dir: str,
    target_text_len: int,
    empty_emb_path: str = "",
    text_dtype: Any = np.float32,
) -> np.ndarray | None:
  """Loads `<data_dir>/empty_emb.pt` (or explicit `empty_emb_path`) for CFG text dropout, if present."""
  path = empty_emb_path or os.path.join(data_dir, "empty_emb.pt")
  if not path or not os.path.isfile(path):
    return None
  import torch  # pylint: disable=import-outside-toplevel

  emb = torch.load(path, map_location="cpu", weights_only=False)
  if hasattr(emb, "float"):
    emb = emb.float().numpy()
  else:
    emb = np.asarray(emb, dtype=np.float32)
  while emb.ndim > 2 and emb.shape[0] == 1:
    emb = emb[0]
  if emb.shape[0] >= target_text_len:
    emb = emb[:target_text_len]
  else:
    emb = np.pad(emb, ((0, target_text_len - emb.shape[0]), (0, 0)), mode="constant")
  return emb.astype(text_dtype)


def _crop_or_pad_episode(
    cat_latents: np.ndarray,
    actions: np.ndarray,
    actions_mask: np.ndarray,
    text_emb: np.ndarray,
    *,
    target_latent_frames: int,
    rng: np.random.Generator,
    cfg_prob: float = 0.0,
    empty_emb: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
  """Randomly crops or pads a cached episode to `target_latent_frames`, emitting a boolean `latent_mask`."""
  latent_num_frames = cat_latents.shape[1]
  if latent_num_frames >= target_latent_frames:
    max_offset = latent_num_frames - target_latent_frames
    offset = int(rng.integers(0, max_offset + 1)) if max_offset > 0 else 0
    cat_latents = cat_latents[:, offset : offset + target_latent_frames]
    actions = actions[:, offset : offset + target_latent_frames]
    actions_mask = actions_mask[:, offset : offset + target_latent_frames]
    latent_mask = np.ones((target_latent_frames,), dtype=np.bool_)
  else:
    pad_f = target_latent_frames - latent_num_frames
    cat_latents = np.pad(cat_latents, ((0, 0), (0, pad_f), (0, 0), (0, 0)), mode="constant")
    actions = np.pad(actions, ((0, 0), (0, pad_f), (0, 0), (0, 0)), mode="constant")
    actions_mask = np.pad(actions_mask, ((0, 0), (0, pad_f), (0, 0), (0, 0)), mode="constant")
    latent_mask = np.concatenate(
        [np.ones((latent_num_frames,), dtype=np.bool_), np.zeros((pad_f,), dtype=np.bool_)], axis=0
    )

  if cfg_prob > 0.0 and empty_emb is not None and float(rng.random()) < cfg_prob:
    text_emb = empty_emb

  return {
      "latents": cat_latents,
      "actions": actions,
      "actions_mask": actions_mask,
      "latent_mask": latent_mask,
      "encoder_hidden_states": text_emb,
  }


def _load_episode_sample(
    entry: Mapping[str, Any],
    *,
    target_latent_frames: int,
    target_text_len: int,
    action_dim: int,
    action_per_frame: int,
    used_action_ids: Sequence[int],
    norm_stat: Mapping[str, Sequence[float]] | None,
    rng: np.random.Generator,
    env_type: str = "",
) -> dict[str, np.ndarray]:
  """Loads one LeRobot episode and crops/pads it to `(target_latent_frames, target_text_len)`."""
  cat_latents, actions, actions_mask, text_emb = _load_raw_episode(
      entry,
      target_text_len=target_text_len,
      action_dim=action_dim,
      action_per_frame=action_per_frame,
      used_action_ids=used_action_ids,
      norm_stat=norm_stat,
      env_type=env_type,
  )
  return _crop_or_pad_episode(
      cat_latents, actions, actions_mask, text_emb, target_latent_frames=target_latent_frames, rng=rng
  )


def lerobot_batches(
    data_dir: str,
    batch_size: int,
    seed: int,
    *,
    obs_cam_keys: Sequence[str],
    latent_frames: int,
    text_len: int,
    action_dim: int,
    action_per_frame: int,
    used_action_ids: Sequence[int] = (),
    norm_stat: Mapping[str, Sequence[float]] | None = None,
    env_type: str = "",
    cfg_prob: float = 0.0,
    empty_emb_path: str = "",
    cache_episodes: int = 256,
    prefetch: int = 4,
    text_dtype: Any = np.float32,
) -> Iterator[dict[str, np.ndarray]]:
  """Infinite seeded iterator of stacked NumPy batches with LRU episode caching and background prefetch."""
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

  def _make_batch(cursor_ref: list[int]) -> dict[str, np.ndarray]:
    samples = []
    for _ in range(batch_size):
      if cursor_ref[0] >= len(order):
        rng.shuffle(order)
        cursor_ref[0] = 0
      idx = int(order[cursor_ref[0]])
      cursor_ref[0] += 1
      raw = _get_episode(idx)
      samples.append(
          _crop_or_pad_episode(
              *raw,
              target_latent_frames=latent_frames,
              rng=rng,
              cfg_prob=cfg_prob,
              empty_emb=empty_emb,
          )
      )
    return {k: np.stack([s[k] for s in samples], axis=0) for k in samples[0]}

  if prefetch <= 0:
    cursor_ref = [len(order)]
    while True:
      yield _make_batch(cursor_ref)

  q: queue.Queue[dict[str, np.ndarray] | BaseException] = queue.Queue(maxsize=prefetch)
  stop = threading.Event()

  def _producer():
    cursor_ref = [len(order)]
    try:
      while not stop.is_set():
        batch = _make_batch(cursor_ref)
        q.put(batch)
    except BaseException as exc:  # pylint: disable=broad-exception-caught
      q.put(exc)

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
