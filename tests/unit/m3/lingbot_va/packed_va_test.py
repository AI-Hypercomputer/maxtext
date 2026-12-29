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

"""Unit and parity tests for multi-episode sequence packing (`pack_mode='pack'`) in LingBot-VA."""

import json
import math
import os

import pytest

pytest.importorskip("diffusers")
pytest.importorskip("pyarrow")
pytest.importorskip("torch")

# pylint: disable=wrong-import-position
from flax import nnx
import jax
import jax.numpy as jnp
from jax.sharding import Mesh
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from maxtext.m3.configs import config as config_lib
from maxtext.m3.models.lingbot_va import LingBotVATransformer
from maxtext.m3.models.wan.utils_wan import WAN_MESH_AXES, WanSharding
from maxtext.m3.train import loop_diffusers
from maxtext.m3.train.packed_va_dataset import build_packed_clean_noisy_masks, pack_episode_list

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


def _make_mesh():
  return Mesh(np.array(jax.devices()[:1]).reshape((1, 1, 1, 1)), WAN_MESH_AXES)


def _make_model(seed=0):
  sharding = WanSharding.from_rules(config_lib.initialize(["", _LIBERO_YML], unittest=True).device.logical_axis_rules)
  return LingBotVATransformer(
      rngs=nnx.Rngs(seed),
      **_TINY_CONFIG,
      attention="dot_product",
      dtype=jnp.float32,
      weights_dtype=jnp.float32,
      sharding=sharding,
      scan_layers=False,
  )


@pytest.mark.parametrize("chunk_size", [1, 2, 3, 4])
def test_robotwin_clean_chunk_spanning_three_blocks(chunk_size):
  """A 4-frame chunk at frame 15 starts 8 tokens before the 2048 boundary."""
  # Video (120) and action (16) tokens are interleaved per frame. The last
  # video token of the chunk can be 527 tokens after the first one.
  blk = 512
  sa, dkv, _, _, _ = build_packed_clean_noisy_masks(
      [15, 4],
      v_spatial=120,
      a_spatial=16,
      max_frames=19,
      s_pad=11 * blk,
      max_clips=2,
      text_len=blk,
      chunk_size=chunk_size,
      window_size=16,
      block_size=blk,
      max_sa_active=121,
      max_sa_partial=121,
      max_ca_active=24,
      max_ca_partial=24,
  )

  def tile(mask, row, col):
    idx = np.flatnonzero((mask["active_rows"] == row) & (mask["active_cols"] == col) & (mask["block_mask"] > 0))
    if idx.size == 0:
      return np.zeros((blk, blk), dtype=np.bool_)
    assert idx.size == 1
    i = idx[0]
    if mask["block_mask"][i] == 2:
      return np.ones((blk, blk), dtype=np.bool_)
    return mask["partial_mask_blocks"][mask["mask_next"][i]].astype(np.bool_)

  # Only the last 8 rows of clean block 3 and the first 8 columns of
  # block 5 can be video tokens of the same chunk. The other positions
  # are another episode, a future action, or the start of the noisy half.
  expected = np.zeros((blk, blk), dtype=np.bool_)
  if chunk_size == 4:
    expected[-8:, :8] = True
  np.testing.assert_array_equal(tile(sa, 3, 5), expected)
  np.testing.assert_array_equal(tile(dkv, 5, 3), expected.T)


def test_packed_forward_matches_individual_unpacked_episodes():
  """Packing 2 variable-length episodes produces identical vid/act outputs to running each episode individually.

  This proves zero cross-episode leakage in both self-attention and cross-attention, exact per-episode
  RoPE grid_id resets, exact CLEAN|NOISY permutation equivariance, and zero tail-padding contamination.
  """
  mesh = _make_mesh()
  rng = np.random.default_rng(7)
  c_v, l_h, l_w = 8, 4, 4  # v_spatial = 2*2 = 4
  c_a, a_h = 6, 4  # a_spatial = 4 -> hpf = 8, tpf = 16
  text_len, text_dim = 8, 32
  block_size = 8  # tiny block_size for fast CPU test

  ep0 = (
      rng.standard_normal((c_v, 3, l_h, l_w)).astype(np.float32),
      rng.standard_normal((c_a, 3, a_h, 1)).astype(np.float32),
      np.ones((c_a, 3, a_h, 1), dtype=np.bool_),
      rng.standard_normal((text_len, text_dim)).astype(np.float32),
  )
  ep1 = (
      rng.standard_normal((c_v, 2, l_h, l_w)).astype(np.float32),
      rng.standard_normal((c_a, 2, a_h, 1)).astype(np.float32),
      np.ones((c_a, 2, a_h, 1), dtype=np.bool_),
      rng.standard_normal((text_len, text_dim)).astype(np.float32),
  )
  # max_frames=6 (1 padded frame), 2*6*8 = 96 -> s_pad = 104 (13 blocks of 8, extra 8-tok tail pad!)
  packed = pack_episode_list(
      [ep0, ep1],
      max_frames=6,
      max_clips=3,
      text_len=text_len,
      patch_size=(1, 2, 2),
      s_pad=104,
      chunk_size=2,
      window_size=4,
      block_size=block_size,
      max_sa_active=256,
      max_sa_partial=256,
      max_ca_active=64,
      max_ca_partial=64,
  )
  # Create matching noisy/cond inputs & timesteps for ep0 (3f) and ep1 (2f)
  n_lat0 = rng.standard_normal((1, c_v, 3, l_h, l_w)).astype(np.float32)
  n_lat1 = rng.standard_normal((1, c_v, 2, l_h, l_w)).astype(np.float32)
  c_lat0 = rng.standard_normal((1, c_v, 3, l_h, l_w)).astype(np.float32)
  c_lat1 = rng.standard_normal((1, c_v, 2, l_h, l_w)).astype(np.float32)
  n_act0 = rng.standard_normal((1, c_a, 3, a_h, 1)).astype(np.float32)
  n_act1 = rng.standard_normal((1, c_a, 2, a_h, 1)).astype(np.float32)
  c_act0 = ep0[1][None]
  c_act1 = ep1[1][None]
  vt0 = np.array([[100.0, 400.0, 700.0]], dtype=np.float32)
  vt1 = np.array([[200.0, 800.0]], dtype=np.float32)
  vct0 = np.array([[0.0, 0.0, 0.0]], dtype=np.float32)
  vct1 = np.array([[50.0, 120.0]], dtype=np.float32)
  at0 = np.array([[300.0, 500.0, 900.0]], dtype=np.float32)
  at1 = np.array([[150.0, 650.0]], dtype=np.float32)
  act0 = np.zeros((1, 3), dtype=np.float32)
  act1 = np.zeros((1, 2), dtype=np.float32)

  # Pad frame 5 (tail pad) with garbage 99.0 to also verify tail-padding isolation!
  n_lat_p = np.full((1, c_v, 6, l_h, l_w), 99.0, dtype=np.float32)
  c_lat_p = np.full((1, c_v, 6, l_h, l_w), -77.0, dtype=np.float32)
  n_act_p = np.full((1, c_a, 6, a_h, 1), 88.0, dtype=np.float32)
  c_act_p = np.full((1, c_a, 6, a_h, 1), -66.0, dtype=np.float32)
  n_lat_p[:, :, :3] = n_lat0
  n_lat_p[:, :, 3:5] = n_lat1
  c_lat_p[:, :, :3] = c_lat0
  c_lat_p[:, :, 3:5] = c_lat1
  n_act_p[:, :, :3] = n_act0
  n_act_p[:, :, 3:5] = n_act1
  c_act_p[:, :, :3] = c_act0
  c_act_p[:, :, 3:5] = c_act1
  vt_p = np.concatenate([vt0, vt1, np.zeros((1, 1), dtype=np.float32)], axis=1)
  vct_p = np.concatenate([vct0, vct1, np.zeros((1, 1), dtype=np.float32)], axis=1)
  at_p = np.concatenate([at0, at1, np.zeros((1, 1), dtype=np.float32)], axis=1)
  act_p = np.concatenate([act0, act1, np.zeros((1, 1), dtype=np.float32)], axis=1)

  with jax.set_mesh(mesh), jax.default_matmul_precision("float32"):
    model = _make_model()
    vp0, ap0 = model.forward_train(
        jnp.asarray(n_lat0),
        jnp.asarray(c_lat0),
        jnp.asarray(vt0),
        jnp.asarray(vct0),
        jnp.asarray(n_act0),
        jnp.asarray(c_act0),
        jnp.asarray(at0),
        jnp.asarray(act0),
        jnp.asarray(ep0[3][None]),
        chunk_size=2,
        window_size=4,
    )
    vp1, ap1 = model.forward_train(
        jnp.asarray(n_lat1),
        jnp.asarray(c_lat1),
        jnp.asarray(vt1),
        jnp.asarray(vct1),
        jnp.asarray(n_act1),
        jnp.asarray(c_act1),
        jnp.asarray(at1),
        jnp.asarray(act1),
        jnp.asarray(ep1[3][None]),
        chunk_size=2,
        window_size=4,
    )

    def _add_b(d):
      return {k: jnp.asarray(v[None]) for k, v in d.items()}

    vp_pack, ap_pack = model.forward_train_packed(
        jnp.asarray(n_lat_p),
        jnp.asarray(c_lat_p),
        jnp.asarray(vt_p),
        jnp.asarray(vct_p),
        jnp.asarray(n_act_p),
        jnp.asarray(c_act_p),
        jnp.asarray(at_p),
        jnp.asarray(act_p),
        jnp.asarray(packed["encoder_hidden_states"][None]),
        jnp.asarray(packed["video_grid_id"][None]),
        jnp.asarray(packed["action_grid_id"][None]),
        _add_b(packed["sa_fwd"]),
        _add_b(packed["sa_dkv"]),
        _add_b(packed["ca_fwd"]),
        _add_b(packed["ca_dkv"]),
        s_pad=104,
        block_size=block_size,
    )

  np.testing.assert_allclose(np.asarray(vp_pack[:, :, :3]), np.asarray(vp0), atol=1e-4, rtol=1e-4)
  np.testing.assert_allclose(np.asarray(ap_pack[:, :, :3]), np.asarray(ap0), atol=1e-4, rtol=1e-4)
  np.testing.assert_allclose(np.asarray(vp_pack[:, :, 3:5]), np.asarray(vp1), atol=1e-4, rtol=1e-4)
  np.testing.assert_allclose(np.asarray(ap_pack[:, :, 3:5]), np.asarray(ap1), atol=1e-4, rtol=1e-4)


def test_train_loop_lingbot_va_packed_end_to_end(tmp_path):
  """End-to-end `loop_diffusers.train_loop` in `pack_mode='pack'` with variable-length LeRobot episodes."""
  data_dir = tmp_path / "packed_lerobot"
  out_dir = tmp_path / "packed_out"
  cam_keys = ("observation.images.agentview_rgb", "observation.images.eye_in_hand_rgb")
  (data_dir / "meta").mkdir(parents=True, exist_ok=True)
  (data_dir / "data" / "chunk-000").mkdir(parents=True, exist_ok=True)
  for cam in cam_keys:
    (data_dir / "latents" / "chunk-000" / cam).mkdir(parents=True, exist_ok=True)
  with open(data_dir / "meta" / "info.json", "w", encoding="utf-8") as f:
    json.dump({"chunks_size": 1000}, f)

  rng = np.random.default_rng(11)
  ep_frame_lens = [2, 3, 2, 4]
  with open(data_dir / "meta" / "episodes.jsonl", "w", encoding="utf-8") as ep_f:
    for ep_idx, lnf in enumerate(ep_frame_lens):
      ep_len = lnf * 4
      ep_f.write(
          json.dumps(
              {
                  "episode_index": ep_idx,
                  "tasks": ["pick cup"],
                  "length": ep_len,
                  "action_config": [{"start_frame": 0, "end_frame": ep_len}],
              }
          )
          + "\n"
      )
      raw_act = rng.uniform(-1.0, 1.0, size=(ep_len, 4)).astype(np.float32)
      pq.write_table(
          pa.table({"action": [row.tolist() for row in raw_act]}),
          data_dir / "data" / "chunk-000" / f"episode_{ep_idx:06d}.parquet",
      )
      text_emb = torch.from_numpy(rng.standard_normal((8, 32)).astype(np.float32)).to(torch.bfloat16)
      frame_ids = torch.arange(ep_len, dtype=torch.int64)
      for cam in cam_keys:
        lat = torch.from_numpy(rng.standard_normal((lnf * 4 * 4, 8)).astype(np.float32)).to(torch.bfloat16)
        torch.save(
            {
                "latent": lat,
                "latent_num_frames": lnf,
                "latent_height": 4,
                "latent_width": 4,
                "text_emb": text_emb,
                "frame_ids": frame_ids,
            },
            data_dir / "latents" / "chunk-000" / cam / f"episode_{ep_idx:06d}_0_{ep_len}.pth",
        )

  # 2 cams x 4x4 -> latent H=4, W=8 -> v_sp = 2*4 = 8, a_sp = 4 -> tpf = 24 -> pack_seq_len=144 -> max_frames=6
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
          "pipeline.action_per_frame=4",
          "pipeline.used_action_channel_ids=[0,1,2,3]",
          "pipeline.randomize_chunk_window=true",
          "text_encoder.max_sequence_length=8",
          "trainer.max_train_steps=3",
          "trainer.log_period=1",
          "trainer.learning_rate=1e-3",
          "data.dataset_type=lerobot",
          "data.pack_mode=pack",
          "data.pack_seq_len=144",
          "data.max_clips_per_pack=4",
          "data.pack_block_size=8",
          "data.pack_max_sa_active=512",
          "data.pack_max_sa_partial=512",
          "data.pack_max_ca_active=128",
          "data.pack_max_ca_partial=128",
          f"data.train_data_dir={data_dir}",
          f"checkpoint.output_dir={out_dir}",
      ],
      transformer=dict(_TINY_CONFIG),
      autoencoder={"z_dim": _TINY_CONFIG["in_channels"]},
      pipeline={"norm_stat": {"q01": [-1.0] * 6, "q99": [1.0] * 6}},
  )
  loss = loop_diffusers.train_loop(cfg)
  assert math.isfinite(loss), f"non-finite packed loss: {loss}"

  # Verify bfloat16 text_dtype matches fp32->bf16 cast bit-for-bit in packed batches.
  import ml_dtypes  # pylint: disable=import-outside-toplevel
  from maxtext.m3.train.packed_va_dataset import lerobot_packed_batches  # pylint: disable=import-outside-toplevel

  kw = {
      "obs_cam_keys": cam_keys,
      "max_frames": 6,
      "max_clips": 4,
      "text_len": 8,
      "action_dim": 6,
      "action_per_frame": 4,
      "patch_size": (1, 2, 2),
      "s_pad": 144,
      "used_action_ids": (0, 1, 2, 3),
      "chunk_size": 2,
      "window_size": 4,
      "randomize_chunk_window": False,
      "block_size": 8,
      "max_sa_active": 512,
      "max_sa_partial": 512,
      "max_ca_active": 128,
      "max_ca_partial": 128,
      "prefetch": 0,
  }
  b_f32 = next(lerobot_packed_batches(str(data_dir), 2, 0, text_dtype=np.float32, **kw))
  b_bf16 = next(lerobot_packed_batches(str(data_dir), 2, 0, text_dtype=ml_dtypes.bfloat16, **kw))
  assert b_bf16["encoder_hidden_states"].dtype == np.dtype(ml_dtypes.bfloat16)
  np.testing.assert_array_equal(
      b_bf16["encoder_hidden_states"], b_f32["encoder_hidden_states"].astype(ml_dtypes.bfloat16)
  )
  assert loop_diffusers._lerobot_text_dtype(jnp.bfloat16) is ml_dtypes.bfloat16  # pylint: disable=protected-access
  assert loop_diffusers._lerobot_text_dtype(jnp.float32) is np.float32  # pylint: disable=protected-access
  exported_cfg = loop_diffusers.restore_config(os.path.join(str(out_dir), "export"), "transformer")
  assert exported_cfg["num_layers"] == _TINY_CONFIG["num_layers"]
