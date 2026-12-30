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

from collections.abc import Iterator, Mapping, Sequence
import json
import os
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


def _align_and_normalize_actions(
    raw_actions: np.ndarray,
    start_frame: int,
    frame_ids: np.ndarray,
    latent_num_frames: int,
    action_dim: int,
    action_per_frame: int,
    used_action_ids: Sequence[int],
    norm_stat: Mapping[str, Sequence[float]] | None,
) -> tuple[np.ndarray, np.ndarray]:
  """Aligns raw parquet actions to latent frames, maps into `action_dim`, and applies quantile normalization."""
  act_shift = max(0, int(frame_ids[0]) - start_frame) if len(frame_ids) > 0 else 0
  frame_stride = int(frame_ids[1] - frame_ids[0]) if len(frame_ids) > 1 else 1
  actions = np.asarray(raw_actions[act_shift:], dtype=np.float32)

  # Pad leading frame-0 conditioning steps (matching `LatentLeRobotDataset._action_post_process`).
  pad_lead = frame_stride * action_per_frame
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
) -> dict[str, np.ndarray]:
  """Loads one LeRobot episode and crops/pads it to `(target_latent_frames, target_text_len)`."""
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

  # Concatenate cameras along width and transpose to channel-first `(C, F, H, W)`.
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
  )

  # Crop or pad temporally to `target_latent_frames` for static JAX shapes.
  if latent_num_frames >= target_latent_frames:
    max_offset = latent_num_frames - target_latent_frames
    offset = int(rng.integers(0, max_offset + 1)) if max_offset > 0 else 0
    cat_latents = cat_latents[:, offset : offset + target_latent_frames]
    actions = actions[:, offset : offset + target_latent_frames]
    actions_mask = actions_mask[:, offset : offset + target_latent_frames]
  else:
    pad_f = target_latent_frames - latent_num_frames
    cat_latents = np.pad(cat_latents, ((0, 0), (0, pad_f), (0, 0), (0, 0)), mode="constant")
    actions = np.pad(actions, ((0, 0), (0, pad_f), (0, 0), (0, 0)), mode="constant")
    actions_mask = np.pad(actions_mask, ((0, 0), (0, pad_f), (0, 0), (0, 0)), mode="constant")

  # Crop or pad text embeddings to `target_text_len`.
  if text_emb.shape[0] >= target_text_len:
    text_emb = text_emb[:target_text_len]
  else:
    text_emb = np.pad(text_emb, ((0, target_text_len - text_emb.shape[0]), (0, 0)), mode="constant")

  return {
      "latents": cat_latents,
      "actions": actions,
      "actions_mask": actions_mask,
      "encoder_hidden_states": text_emb.astype(np.float32),
  }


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
) -> Iterator[dict[str, np.ndarray]]:
  """Infinite seeded iterator of stacked NumPy batches from a LeRobot v2.1 precomputed-latent dataset."""
  entries = _discover_episode_entries(data_dir, obs_cam_keys)
  rng = np.random.default_rng(seed)
  order = np.arange(len(entries))
  cursor = len(order)
  while True:
    samples = []
    for _ in range(batch_size):
      if cursor >= len(order):
        rng.shuffle(order)
        cursor = 0
      samples.append(
          _load_episode_sample(
              entries[int(order[cursor])],
              target_latent_frames=latent_frames,
              target_text_len=text_len,
              action_dim=action_dim,
              action_per_frame=action_per_frame,
              used_action_ids=used_action_ids,
              norm_stat=norm_stat,
              rng=rng,
          )
      )
      cursor += 1
    yield {k: np.stack([s[k] for s in samples], axis=0) for k in samples[0]}
