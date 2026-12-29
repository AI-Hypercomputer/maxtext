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

"""Unit tests for the LeRobot v2.1 precomputed-latent dataset loader and `loop_diffusers.py` integration."""

import json
import math
import os

import pytest

pytest.importorskip("diffusers")
pytest.importorskip("pyarrow")
pytest.importorskip("torch")

# pylint: disable=wrong-import-position
import jax
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from maxtext.m3.configs import config as config_lib
from maxtext.m3.train import loop_diffusers
from maxtext.m3.train.lerobot_dataset import lerobot_batches

# pylint: enable=wrong-import-position

_TINY_CONFIG = {
    "patch_size": [1, 2, 2],
    "num_attention_heads": 4,
    "attention_head_dim": 24,
    "in_channels": 8,
    "out_channels": 8,
    "action_dim": 6,
    "text_dim": 32,
    "freq_dim": 16,
    "ffn_dim": 64,
    "num_layers": 2,
    "cross_attn_norm": True,
    "eps": 1e-6,
    "rope_max_seq_len": 128,
    "pos_embed_seq_len": None,
}
_LIBERO_YML = "src/maxtext/m3/models/lingbot_va/configs/lingbot-va-libero.yml"


def _write_mock_lerobot_dataset(
    root_dir,
    *,
    num_episodes: int = 2,
    latent_frames: int = 4,
    latent_h: int = 4,
    latent_w: int = 4,
    latent_c: int = 8,
    raw_action_dim: int = 4,
    action_per_frame: int = 3,
    text_len: int = 8,
    text_dim: int = 32,
    cam_keys=("observation.images.agentview_rgb", "observation.images.eye_in_hand_rgb"),
):
  """Creates a self-contained LeRobot v2.1 directory with parquet + precomputed latent `.pth` files."""
  (root_dir / "meta").mkdir(parents=True, exist_ok=True)
  (root_dir / "data" / "chunk-000").mkdir(parents=True, exist_ok=True)
  for cam in cam_keys:
    (root_dir / "latents" / "chunk-000" / cam).mkdir(parents=True, exist_ok=True)

  with open(root_dir / "meta" / "info.json", "w", encoding="utf-8") as f:
    json.dump({"chunks_size": 1000}, f)

  rng = np.random.default_rng(42)
  ep_len = latent_frames * action_per_frame
  with open(root_dir / "meta" / "episodes.jsonl", "w", encoding="utf-8") as ep_f:
    for ep_idx in range(num_episodes):
      ep_meta = {
          "episode_index": ep_idx,
          "tasks": ["pick up cup"],
          "length": ep_len,
          "action_config": [{"start_frame": 0, "end_frame": ep_len}],
      }
      ep_f.write(json.dumps(ep_meta) + "\n")

      raw_act = rng.uniform(-1.0, 1.0, size=(ep_len, raw_action_dim)).astype(np.float32)
      table = pa.table({"action": [row.tolist() for row in raw_act]})
      pq.write_table(table, root_dir / "data" / "chunk-000" / f"episode_{ep_idx:06d}.parquet")

      text_emb = torch.from_numpy(rng.standard_normal((text_len, text_dim)).astype(np.float32)).to(torch.bfloat16)
      frame_ids = torch.arange(ep_len, dtype=torch.int64)
      for cam in cam_keys:
        lat = torch.from_numpy(
            rng.standard_normal((latent_frames * latent_h * latent_w, latent_c)).astype(np.float32)
        ).to(torch.bfloat16)
        torch.save(
            {
                "latent": lat,
                "latent_num_frames": latent_frames,
                "latent_height": latent_h,
                "latent_width": latent_w,
                "text_emb": text_emb,
                "frame_ids": frame_ids,
            },
            root_dir / "latents" / "chunk-000" / cam / f"episode_{ep_idx:06d}_0_{ep_len}.pth",
        )


def test_lerobot_batches_shapes_mask_and_norm(tmp_path):
  """Verifies `lerobot_batches` produces expected shapes, normalized actions, and channel masks."""
  _write_mock_lerobot_dataset(tmp_path)
  norm_stat = {"q01": [-1.0] * 6, "q99": [1.0] * 6}
  gen = lerobot_batches(
      str(tmp_path),
      batch_size=2,
      seed=0,
      obs_cam_keys=("observation.images.agentview_rgb", "observation.images.eye_in_hand_rgb"),
      latent_frames=3,
      text_len=8,
      action_dim=6,
      action_per_frame=3,
      used_action_ids=(0, 1, 2, 3),
      norm_stat=norm_stat,
  )
  batch = next(gen)
  assert batch["latents"].shape == (2, 8, 3, 4, 8)  # 2 cams concatenated along width (4 + 4)
  assert batch["actions"].shape == (2, 6, 3, 3, 1)
  assert batch["actions_mask"].shape == (2, 6, 3, 3, 1)
  assert batch["latent_mask"].shape == (2, 3)
  assert np.all(batch["latent_mask"])
  assert batch["encoder_hidden_states"].shape == (2, 8, 32)
  assert np.all(batch["actions_mask"][:, :4])
  assert not np.any(batch["actions_mask"][:, 4:])
  assert np.all(batch["actions"][:, 4:] == 0.0)
  assert np.all(np.isfinite(batch["actions"]))


def test_robotwin_action_pad_lead_and_short_episode_mask_and_cfg(tmp_path):
  """Verifies RoboTwin pad_lead=frame_stride*4 alignment, short-episode latent_mask, and CFG empty_emb dropout."""
  from maxtext.m3.train.lerobot_dataset import _align_and_normalize_actions  # pylint: disable=import-outside-toplevel

  # RoboTwin has frame_stride=4, action_per_frame=16 -> pad_lead must be frame_stride*4 = 16 (1 latent frame),
  # NOT frame_stride*action_per_frame = 64 (4 latent frames).
  raw_actions = np.arange(1, 1 + 48 * 4, dtype=np.float32).reshape(48, 4)
  frame_ids = np.arange(0, 48, 4, dtype=np.int64)  # stride=4
  aligned, mask = _align_and_normalize_actions(
      raw_actions,
      start_frame=0,
      frame_ids=frame_ids,
      latent_num_frames=4,
      action_dim=6,
      action_per_frame=16,
      used_action_ids=(0, 1, 2, 3),
      norm_stat=None,
      env_type="",
  )
  assert np.all(aligned[:4, 0, :, 0] == 0.0), "Frame 0 must be zero-padded conditioning lead"
  np.testing.assert_allclose(aligned[:4, 1, 0, 0], raw_actions[0])
  np.testing.assert_allclose(aligned[:4, 1, 15, 0], raw_actions[15])
  assert np.all(mask[:4])

  # Short episode (4 latent frames < target 6) emits latent_mask=[T,T,T,T,F,F] and honors cfg_prob=1.0.
  _write_mock_lerobot_dataset(tmp_path, num_episodes=1, latent_frames=4)
  empty_emb = torch.full((8, 32), 7.5, dtype=torch.bfloat16)
  torch.save(empty_emb, tmp_path / "empty_emb.pt")
  gen = lerobot_batches(
      str(tmp_path),
      batch_size=1,
      seed=0,
      obs_cam_keys=("observation.images.agentview_rgb", "observation.images.eye_in_hand_rgb"),
      latent_frames=6,
      text_len=8,
      action_dim=6,
      action_per_frame=3,
      used_action_ids=(0, 1, 2, 3),
      cfg_prob=1.0,
      prefetch=0,
  )
  batch = next(gen)
  np.testing.assert_array_equal(batch["latent_mask"][0], [True, True, True, True, False, False])
  np.testing.assert_allclose(batch["encoder_hidden_states"][0], np.full((8, 32), 7.5, dtype=np.float32))

  import ml_dtypes  # pylint: disable=import-outside-toplevel

  gen_bf16 = lerobot_batches(
      str(tmp_path),
      batch_size=1,
      seed=0,
      obs_cam_keys=("observation.images.agentview_rgb", "observation.images.eye_in_hand_rgb"),
      latent_frames=6,
      text_len=8,
      action_dim=6,
      action_per_frame=3,
      used_action_ids=(0, 1, 2, 3),
      cfg_prob=1.0,
      prefetch=0,
      text_dtype=ml_dtypes.bfloat16,
  )
  batch_bf16 = next(gen_bf16)
  assert batch_bf16["encoder_hidden_states"].dtype == np.dtype(ml_dtypes.bfloat16)
  np.testing.assert_allclose(
      batch_bf16["encoder_hidden_states"][0].astype(np.float32), np.full((8, 32), 7.5, dtype=np.float32)
  )


def test_train_loop_lingbot_va_lerobot_end_to_end(tmp_path):
  """End-to-end `loop_diffusers.train_loop` reading a LeRobot v2.1 dataset on CPU + export."""
  data_dir = tmp_path / "lerobot_data"
  out_dir = tmp_path / "train_out"
  _write_mock_lerobot_dataset(data_dir, latent_frames=4, latent_h=4, latent_w=4, latent_c=8)

  cfg = config_lib.initialize(
      [
          "",
          _LIBERO_YML,
          "transformer.attention=dot_product",
          "transformer.weights_dtype=float32",
          "transformer.activations_dtype=float32",
          "transformer.scan_layers=false",
          "device.skip_jax_distributed_system=true",
          "device.ici_data_parallelism=1",
          f"device.ici_fsdp_parallelism={len(jax.devices())}",
          "device.ici_context_parallelism=1",
          "device.ici_tensor_parallelism=1",
          "trainer.per_device_batch_size=1",
          "pipeline.height=64",
          "pipeline.width=64",
          "pipeline.num_frames=9",
          "pipeline.frame_chunk_size=2",
          "pipeline.attn_window=4",
          "pipeline.action_per_frame=3",
          "pipeline.used_action_channel_ids=[0,1,2,3]",
          "text_encoder.max_sequence_length=8",
          "trainer.max_train_steps=3",
          "trainer.log_period=1",
          "trainer.learning_rate=1e-3",
          "data.dataset_type=lerobot",
          f"data.train_data_dir={data_dir}",
          f"checkpoint.output_dir={out_dir}",
      ],
      transformer=dict(_TINY_CONFIG),
      autoencoder={"z_dim": _TINY_CONFIG["in_channels"]},
      pipeline={"norm_stat": {"q01": [-1.0] * 6, "q99": [1.0] * 6}},
  )
  loss = loop_diffusers.train_loop(cfg)
  assert math.isfinite(loss), f"non-finite loss: {loss}"
  exported_cfg = loop_diffusers.restore_config(os.path.join(str(out_dir), "export"), "transformer")
  assert exported_cfg["num_layers"] == _TINY_CONFIG["num_layers"]
  assert exported_cfg["action_dim"] == _TINY_CONFIG["action_dim"]
