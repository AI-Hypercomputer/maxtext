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

"""Hermetic, PyTorch-free smoke tests for the LingBot-World M3 package (`src/maxtext/m3/models/lingbot`).

Torch-reference parity tests live in `lingbot_test.py`; this file covers fast unit and mini end-to-end checks.
"""

import os
import tempfile
import types
from unittest import mock

import pytest

pytest.importorskip("diffusers")  # The Wan VAE and the pipelines need diffusers.

# pylint: disable=wrong-import-position
from absl.testing import absltest
from flax import nnx
from flax.traverse_util import flatten_dict
import jax
import jax.numpy as jnp
import numpy as np

from maxtext.checkpoint_conversion.utils import param_mapping
from maxtext.m3.configs import config as config_lib
from maxtext.m3.configs import diffusers_config
from maxtext.m3.diffuser_pipelines import lingbot_pipeline
from maxtext.m3.diffuser_pipelines import wan_pipeline
from maxtext.m3.models.diffuser_schedulers.scheduling_flow_match_lingbot import FlowMatchLingBotScheduler
from maxtext.m3.models.lingbot import camera_lingbot
from maxtext.m3.models.lingbot import transformer_lingbot
from maxtext.m3.models.wan import autoencoder_kl_wan
from maxtext.m3.models.wan import text_encoder_wan
from maxtext.m3.models.wan import transformer_wan
from maxtext.m3.models.wan import utils_wan

# pylint: enable=wrong-import-position


class CameraLingBotSmokeTest(absltest.TestCase):
  """Smoke tests for `camera_lingbot` geometry, Plucker rays, latent packing, and bicubic resize."""

  def test_rotation_quaternion_roundtrip_covers_all_shepperd_branches(self):
    # Identity selects the `w` branch; 180-degree rotations about X, Y, and Z select the `x`, `y`, and `z` branches.
    rots = np.stack(
        [
            np.eye(3),
            np.diag([1.0, -1.0, -1.0]),
            np.diag([-1.0, 1.0, -1.0]),
            np.diag([-1.0, -1.0, 1.0]),
        ]
    ).astype(np.float32)
    quats = camera_lingbot.rotation_matrix_to_quaternion(rots)
    np.testing.assert_allclose(np.abs(quats), np.eye(4, dtype=np.float32)[[3, 0, 1, 2]], atol=1e-6)
    np.testing.assert_allclose(np.linalg.norm(quats, axis=-1), np.ones(4, np.float32), atol=1e-6)
    np.testing.assert_allclose(camera_lingbot.quaternion_to_rotation_matrix(quats), rots, atol=1e-6)

  def test_plucker_packing_bicubic_and_cam_act_conditioning(self):
    rng = np.random.default_rng(0)
    poses = np.tile(np.eye(4, dtype=np.float32), (9, 1, 1))
    poses[:, :3, 3] = np.linspace(0.0, 1.5, 9, dtype=np.float32)[:, None] * np.array([1.0, 0.2, -0.5], np.float32)
    intrinsics = np.array([[500.0, 500.0, 416.0, 240.0]], dtype=np.float32)

    plucker_6 = camera_lingbot.get_plucker_embeddings(poses[:3], np.repeat(intrinsics, 3, axis=0), 32, 48)
    plucker_3 = camera_lingbot.get_plucker_embeddings(
        poses[:3], np.repeat(intrinsics, 3, axis=0), 32, 48, only_rays_d=True
    )
    self.assertEqual(plucker_6.shape, (3, 32, 48, 6))
    self.assertEqual(plucker_3.shape, (3, 32, 48, 3))
    packed = camera_lingbot.pack_plucker_to_latent(plucker_6, lat_h=4, lat_w=6, batch_size=2)
    self.assertEqual(packed.shape, (2, 384, 3, 4, 6))

    traj_cam = camera_lingbot.prepare_camera_conditioning(
        poses=poses,
        intrinsics=intrinsics,
        frame_num=9,
        lat_f=3,
        lat_h=4,
        lat_w=6,
        height_org=480,
        width_org=832,
        vae_stride_hw=(8, 8),
        batch_size=1,
    )
    self.assertEqual(traj_cam.c2ws_infer.shape, (3, 4, 4))
    self.assertEqual(traj_cam.ks_transformed.shape, (3, 4))
    self.assertEqual(traj_cam.plucker_packed.shape, (1, 384, 3, 4, 6))
    self.assertTrue(np.all(np.isfinite(np.asarray(traj_cam.plucker_packed))))

    wasd = np.zeros((9, 4), dtype=np.float32)
    wasd[:, 0] = 1.0
    traj_act = camera_lingbot.prepare_camera_conditioning(
        poses=poses,
        intrinsics=intrinsics,
        frame_num=9,
        lat_f=3,
        lat_h=4,
        lat_w=6,
        wasd_action=wasd,
    )
    self.assertEqual(traj_act.plucker_packed.shape, (1, 448, 3, 4, 6))

    img = rng.uniform(-1.0, 1.0, size=(3, 20, 30)).astype(np.float32)
    resized = camera_lingbot.resize_bicubic_torch_compat(img, (32, 48))
    self.assertEqual(resized.shape, (3, 32, 48))
    self.assertTrue(np.all(np.isfinite(resized)))
    const_resized = camera_lingbot.resize_bicubic_torch_compat(np.full((3, 20, 30), 2.5, np.float32), (32, 48))
    np.testing.assert_allclose(const_resized, np.full((3, 32, 48), 2.5, np.float32), atol=1e-5)


class TransformerPrimitivesSmokeTest(absltest.TestCase):
  """Smoke tests for RoPE, norms, caches, attention layers, padded tiling, and FFN in `transformer_lingbot`."""

  def test_rope_norms_caches_attentions_and_ffn(self):
    rope = transformer_wan.WanRotaryPosEmbed(
        attention_head_dim=8, patch_size=(1, 2, 2), max_seq_len=32, host_float64=True
    )
    grid_2f = jnp.zeros((1, 2, 4, 4, 1), dtype=jnp.float32)
    freqs_0 = rope(grid_2f, start_frame=jnp.int32(0))
    freqs_2 = rope(grid_2f, start_frame=jnp.int32(2))
    self.assertEqual(freqs_0.shape, (1, 1, 8, 4))
    # A chunk at `start_frame=2` gets exactly the frames 2..3 of a 4-frame grid.
    freqs_4f = rope(jnp.zeros((1, 4, 4, 4, 1), dtype=jnp.float32))
    np.testing.assert_array_equal(np.asarray(freqs_2), np.asarray(freqs_4f[:, :, 8:]))
    np.testing.assert_array_equal(np.asarray(freqs_0), np.asarray(rope(grid_2f)))
    q_in = jax.random.normal(jax.random.key(0), (1, 8, 2, 8), dtype=jnp.float32)
    q_r0, _ = jax.jit(transformer_lingbot.apply_complex_rope)(q_in, q_in, freqs_0.reshape((1, 8, 1, 4)))
    q_r2, _ = jax.jit(transformer_lingbot.apply_complex_rope)(q_in, q_in, freqs_2.reshape((1, 8, 1, 4)))
    np.testing.assert_allclose(
        np.linalg.norm(np.asarray(q_r0), axis=-1), np.linalg.norm(np.asarray(q_in), axis=-1), atol=1e-5
    )
    self.assertGreater(float(jnp.max(jnp.abs(q_r0 - q_r2))), 1e-3)

    @nnx.jit
    def _run_primitives(x_bf16, freqs_in, ctx_in):
      rms = transformer_lingbot.LingBotRMSNorm(dim=16)
      ln_aff = transformer_wan.FP32LayerNorm(
          nnx.Rngs(0), dim=16, eps=1e-6, elementwise_affine=True, use_fast_variance=False
      )
      rms_out = rms(x_bf16)
      ln_out = ln_aff(x_bf16)

      kv_cache = transformer_lingbot.LingBotKVCache.init(
          num_layers=1, batch_size=1, kv_cache_size=16, num_heads=2, head_dim=8, dtype=jnp.float32
      )
      cx_cache = transformer_lingbot.LingBotCrossAttnCache.init(
          num_layers=1, batch_size=1, text_len=6, num_heads=2, head_dim=8, dtype=jnp.float32
      )
      self_attn = transformer_lingbot.CausalWanSelfAttention(
          dim=16,
          num_heads=2,
          local_attn_size=4,
          sink_size=1,
          dtype=jnp.float32,
          weights_dtype=jnp.float32,
          precision=jax.lax.Precision.HIGHEST,
          rngs=nnx.Rngs(2),
      )
      x_f32 = x_bf16.astype(jnp.float32)
      sa_out, _ = self_attn(x_f32, (2, 2, 2), freqs_in)
      sa_cached, kv_tuple = self_attn(
          x_f32,
          (2, 2, 2),
          freqs_in,
          layer_kv=(kv_cache.k[0], kv_cache.v[0], kv_cache.global_end_index, kv_cache.local_end_index),
          current_start=0,
          max_attention_size=16,
      )
      cross_attn = transformer_lingbot.WanCrossAttention(
          dim=16,
          num_heads=2,
          dtype=jnp.float32,
          weights_dtype=jnp.float32,
          precision=jax.lax.Precision.HIGHEST,
          rngs=nnx.Rngs(3),
      )
      ca_out, cx_kv = cross_attn(x_f32, ctx_in, layer_cross=(cx_cache.k[0], cx_cache.v[0], cx_cache.is_init))
      ffn = transformer_wan.WanFeedForward(
          nnx.Rngs(5),
          dim=16,
          inner_dim=32,
          activation_fn="gelu-approximate",
          dtype=jnp.float32,
          weights_dtype=jnp.float32,
      )
      return rms_out, ln_out, sa_out, sa_cached, kv_tuple, ca_out, cx_kv, ffn(x_f32)

    x_tok = jax.random.normal(jax.random.key(1), (1, 8, 16), dtype=jnp.bfloat16)
    ctx = jax.random.normal(jax.random.key(4), (1, 6, 16), dtype=jnp.float32)
    rms_out, ln_out, sa_out, sa_cached, kv_tuple, ca_out, cx_kv, ffn_out = _run_primitives(x_tok, freqs_0, ctx)
    self.assertEqual(rms_out.dtype, jnp.float32)
    self.assertEqual(ln_out.dtype, jnp.bfloat16)
    self.assertEqual(sa_out.shape, (1, 8, 16))
    self.assertEqual(sa_cached.shape, (1, 8, 16))
    self.assertEqual(int(kv_tuple[3]), 8)
    self.assertEqual(ca_out.shape, (1, 8, 16))
    self.assertEqual(cx_kv[0].shape, (1, 6, 2, 8))
    self.assertEqual(ffn_out.shape, (1, 8, 16))

  def test_sdpa_fp32_pads_coprime_query_lengths_to_fixed_tile_size(self):
    # Prime q_len=521 (> _Q_TILE_SIZE=512) with k_len=512 gives q_len * k_len = 266,752 > 262,144 so `_sdpa_fp32`
    # enters the `jax.lax.scan` padded query-tiling loop for both unmasked and q-axis masked inputs.
    rng = np.random.default_rng(17)
    q = jnp.asarray(rng.standard_normal((1, 521, 1, 8), dtype=np.float32))
    k = jnp.asarray(rng.standard_normal((1, 512, 1, 8), dtype=np.float32))
    v = jnp.asarray(rng.standard_normal((1, 512, 1, 8), dtype=np.float32))
    self.assertGreater(q.shape[1] * k.shape[1], 262144)
    mask_2d = jnp.asarray(rng.uniform(size=(521, 512)) > 0.25)

    @jax.jit
    def _ref_sdpa(q_in, k_in, v_in, mask_in):
      scale = 1.0 / np.sqrt(q_in.shape[-1])
      logits = jnp.einsum("bqhd,bkhd->bhqk", q_in, k_in, precision=jax.lax.Precision.HIGHEST) * scale
      if mask_in is not None:
        logits = jnp.where(mask_in[None, None, :, :], logits, jnp.finfo(jnp.float32).min)
      probs = jax.nn.softmax(logits, axis=-1)
      return jnp.einsum("bhqk,bkhd->bqhd", probs, v_in, precision=jax.lax.Precision.HIGHEST)

    @jax.jit
    def _run_sdpa(q_in, k_in, v_in, mask_in):
      return transformer_lingbot._sdpa_fp32(  # pylint: disable=protected-access
          q_in, k_in, v_in, mask=mask_in, precision=jax.lax.Precision.HIGHEST, out_dtype=jnp.float32
      )

    for mask in (None, mask_2d):
      actual = _run_sdpa(q, k, v, mask)
      expected = _ref_sdpa(q, k, v, mask)
      self.assertEqual(actual.shape, (1, 521, 1, 8))
      np.testing.assert_allclose(np.asarray(actual), np.asarray(expected), atol=1e-5, rtol=1e-5)


class TransformerModelSmokeTest(absltest.TestCase):
  """Smoke tests for `LingBotModel` construction-time validation and bfloat16 execution."""

  def test_unsupported_attention_raises_value_error(self):
    with self.assertRaisesRegex(ValueError, "Unsupported attention"):
      transformer_lingbot.LingBotModel(
          dim=32,
          ffn_dim=64,
          num_heads=4,
          num_layers=1,
          attention="flash",
          rngs=nnx.Rngs(0),
      )

  def test_bfloat16_and_act_control_type_forward_pass(self):
    @nnx.jit
    def _build_and_fwd(x_i, t_i, txt_i, c_i, cam_i):
      model = transformer_lingbot.LingBotModel(
          model_type="i2v",
          control_type="act",
          patch_size=(1, 2, 2),
          text_len=4,
          in_dim=36,
          dim=16,
          ffn_dim=32,
          freq_dim=8,
          text_dim=16,
          out_dim=16,
          num_heads=2,
          num_layers=1,
          rope_max_seq_len=16,
          dtype=jnp.bfloat16,
          weights_dtype=jnp.bfloat16,
          precision=jax.lax.Precision.DEFAULT,
          rngs=nnx.Rngs(0),
      )
      return model, model(x_i, t_i, txt_i, condition=c_i, c2ws_plucker_emb=cam_i)

    x = jax.random.normal(jax.random.key(1), (1, 16, 1, 2, 2), dtype=jnp.bfloat16)
    cond = jax.random.normal(jax.random.key(2), (1, 20, 1, 2, 2), dtype=jnp.bfloat16)
    # control_type="act" uses 7 control channels * 64 spatial pack = 448 channels.
    act_cam = jax.random.normal(jax.random.key(3), (1, 448, 1, 2, 2), dtype=jnp.bfloat16)
    txt = jax.random.normal(jax.random.key(4), (1, 4, 16), dtype=jnp.bfloat16)
    t = jnp.array([947.0], dtype=jnp.float32)
    model, out = _build_and_fwd(x, t, txt, cond, act_cam)
    self.assertEqual(model.condition_embedder.text_embedder.linear_1.kernel.value.dtype, jnp.bfloat16)
    self.assertEqual(model.condition_embedder.time_embedder.linear_1.kernel.value.dtype, jnp.float32)
    self.assertEqual(model.head.head.kernel.value.dtype, jnp.float32)
    self.assertEqual(out.shape, (1, 16, 1, 2, 2))
    self.assertEqual(out.dtype, jnp.float32)
    self.assertTrue(bool(jnp.all(jnp.isfinite(out))))

  def test_scan_layers_false_and_rolling_sink_kv_eviction(self):
    # Exercises `scan_layers=False` multi-layer execution plus `_evict_and_roll` with sink preservation.
    @nnx.jit
    def _build_model():
      return transformer_lingbot.LingBotModel(
          model_type="i2v",
          control_type="cam",
          patch_size=(1, 2, 2),
          text_len=4,
          in_dim=36,
          dim=16,
          ffn_dim=32,
          freq_dim=8,
          text_dim=16,
          out_dim=16,
          num_heads=2,
          num_layers=2,
          local_attn_size=3,
          sink_size=1,
          rope_max_seq_len=16,
          scan_layers=False,
          dtype=jnp.float32,
          weights_dtype=jnp.float32,
          precision=jax.lax.Precision.HIGHEST,
          rngs=nnx.Rngs(10),
      )

    model = _build_model()
    x = jax.random.normal(jax.random.key(11), (1, 16, 2, 2, 2), dtype=jnp.float32)
    cond = jax.random.normal(jax.random.key(12), (1, 20, 2, 2, 2), dtype=jnp.float32)
    cam = jax.random.normal(jax.random.key(13), (1, 384, 2, 2, 2), dtype=jnp.float32)
    txt = jax.random.normal(jax.random.key(14), (1, 4, 16), dtype=jnp.float32)
    t = jnp.array([500.0], dtype=jnp.float32)

    # 3 frames * 1 token/frame = 3-token cache; 2 chunks of 2 frames (2 tokens each) trigger `_evict_and_roll`.
    kv = transformer_lingbot.LingBotKVCache.init(2, 1, 3, 2, 8, dtype=jnp.float32)
    cx = transformer_lingbot.LingBotCrossAttnCache.init(2, 1, 4, 2, 8, dtype=jnp.float32)

    @nnx.jit
    def _step(m, x_i, t_i, txt_i, c_i, cam_i, kv_i, cx_i, start_i):
      return m(
          x_i,
          t_i,
          txt_i,
          condition=c_i,
          c2ws_plucker_emb=cam_i,
          kv_cache=kv_i,
          crossattn_cache=cx_i,
          current_start=start_i,
      )

    out0, kv1, cx1 = _step(model, x, t, txt, cond, cam, kv, cx, jnp.int32(0))
    self.assertEqual(int(kv1.global_end_index), 2)
    self.assertEqual(int(kv1.local_end_index), 2)
    sink_k0 = np.asarray(kv1.k[:, :, :1])
    sink_v0 = np.asarray(kv1.v[:, :, :1])

    out1, kv2, _ = _step(model, x * 0.5, t, txt, cond, cam, kv1, cx1, jnp.int32(2))
    self.assertEqual(out0.shape, (1, 16, 2, 2, 2))
    self.assertEqual(out1.shape, (1, 16, 2, 2, 2))
    self.assertTrue(bool(jnp.all(jnp.isfinite(out1))))
    self.assertEqual(int(kv2.global_end_index), 4)
    self.assertEqual(int(kv2.local_end_index), 3)
    # Sink frame 0 (first token) must survive eviction verbatim.
    np.testing.assert_array_equal(np.asarray(kv2.k[:, :, :1]), sink_k0)
    np.testing.assert_array_equal(np.asarray(kv2.v[:, :, :1]), sink_v0)

  def test_four_device_cpu_sharding_parity(self):
    devices = jax.devices()
    if len(devices) < 4:
      self.skipTest("Requires >= 4 JAX devices (XLA_FLAGS=--xla_force_host_platform_device_count=4).")
    axes = utils_wan.WAN_MESH_AXES
    # pylint: disable-next=protected-access
    rules = lingbot_pipeline._DEFAULT_LINGBOT_LOGICAL_AXIS_RULES
    mesh_1 = jax.sharding.Mesh(np.array(devices[:1]).reshape((1, 1, 1, 1)), axes)
    mesh_4 = jax.sharding.Mesh(np.array(devices[:4]).reshape((1, 2, 1, 2)), axes)
    shard_1 = utils_wan.WanSharding(rules=rules, mesh_axes=axes)
    shard_4 = utils_wan.WanSharding(rules=rules, mesh_axes=axes)
    kwargs = {
        "model_type": "i2v",
        "control_type": "cam",
        "patch_size": (1, 2, 2),
        "text_len": 4,
        "in_dim": 36,
        "dim": 32,
        "ffn_dim": 64,
        "freq_dim": 16,
        "text_dim": 16,
        "out_dim": 16,
        "num_heads": 4,
        "num_layers": 1,
        "rope_max_seq_len": 16,
        "scan_layers": True,
        "dtype": jnp.float32,
        "weights_dtype": jnp.float32,
        "precision": jax.lax.Precision.HIGHEST,
    }

    def _build_sharded(mesh, sharding, src_state):
      with jax.set_mesh(mesh):
        abstract = nnx.eval_shape(
            lambda: transformer_lingbot.LingBotModel(**kwargs, sharding=sharding, mesh=mesh, rngs=nnx.Rngs(0))
        )
        graphdef, param_state, rest_state = nnx.split(abstract, nnx.Param, ...)
        logical_shardings = dict(nnx.to_flat_state(wan_pipeline.state_shardings(param_state, mesh)))
        flat_state = wan_pipeline.put_params_into_state(
            dict(nnx.to_flat_state(param_state)),
            src_state,
            logical_shardings,
            mesh,
            restored_checkpoint=True,
            subfolder="transformer",
        )
        return nnx.merge(graphdef, nnx.from_flat_state(flat_state), rest_state)

    base_model = nnx.jit(lambda: transformer_lingbot.LingBotModel(**kwargs, rngs=nnx.Rngs(30)))()
    base_state = jax.tree.map(np.asarray, nnx.state(base_model, nnx.Param).to_pure_dict())
    m1 = _build_sharded(mesh_1, shard_1, base_state)
    m4 = _build_sharded(mesh_4, shard_4, base_state)

    sharded_2d = sum(
        1
        for arr in flatten_dict(nnx.state(m4, nnx.Param).to_pure_dict()).values()
        if arr.ndim >= 2 and arr.addressable_shards[0].data.size < arr.size
    )
    self.assertGreaterEqual(sharded_2d, 4)

    rng = np.random.default_rng(31)
    x_np = rng.standard_normal((1, 16, 1, 2, 2), dtype=np.float32)
    cond_np = rng.standard_normal((1, 20, 1, 2, 2), dtype=np.float32)
    cam_np = rng.standard_normal((1, 384, 1, 2, 2), dtype=np.float32)
    txt_np = rng.standard_normal((1, 4, 16), dtype=np.float32)
    t_np = np.array([999.0], dtype=np.float32)

    @nnx.jit
    def _fwd(m, x_i, t_i, txt_i, c_i, cam_i):
      return m(x_i, t_i, txt_i, condition=c_i, c2ws_plucker_emb=cam_i)

    rep_1 = jax.sharding.NamedSharding(mesh_1, jax.sharding.PartitionSpec())
    rep_4 = jax.sharding.NamedSharding(mesh_4, jax.sharding.PartitionSpec())
    with jax.set_mesh(mesh_1):
      out1 = _fwd(m1, *(jax.device_put(jnp.asarray(a), rep_1) for a in (x_np, t_np, txt_np, cond_np, cam_np)))
    with jax.set_mesh(mesh_4):
      out4 = _fwd(m4, *(jax.device_put(jnp.asarray(a), rep_4) for a in (x_np, t_np, txt_np, cond_np, cam_np)))
    np.testing.assert_allclose(np.asarray(out4), np.asarray(out1), atol=1e-5, rtol=1e-5)


class ParamMappingLingBotSmokeTest(absltest.TestCase):
  """Smoke tests for `LINGBOT_HF_TO_MAXTEXT` in `checkpoint_conversion/utils/param_mapping.py`."""

  def test_mapping_counts_and_wan_delegation(self):
    map_2 = param_mapping.LINGBOT_HF_TO_MAXTEXT.param_mapping("transformer", {"num_layers": 2}, scan_layers=False)
    self.assertLen(map_2, 21 + 35 * 2)
    map_40 = param_mapping.LINGBOT_HF_TO_MAXTEXT.param_mapping("transformer", {"num_layers": 40}, scan_layers=True)
    names = [name for value in map_40.values() for name in (value if isinstance(value, list) else [value])]
    self.assertLen(names, 1421)
    self.assertLen(set(names), 1421)
    full_model = nnx.eval_shape(lambda: transformer_lingbot.LingBotModel(rngs=nnx.Rngs(0), scan_layers=True))
    full_params = flatten_dict(nnx.state(full_model, nnx.Param).to_pure_dict())
    self.assertEqual(set(map_40), {"-".join(map(str, path)) for path in full_params})

    # `vae` and `text_encoder` delegate directly to `WAN2_1_HF_TO_MAXTEXT`.
    vae_cfg = {"dim_mult": [1, 2, 4, 4], "num_res_blocks": 2}
    self.assertEqual(
        param_mapping.LINGBOT_HF_TO_MAXTEXT.param_mapping("vae", vae_cfg),
        param_mapping.WAN2_1_HF_TO_MAXTEXT.param_mapping("vae", vae_cfg),
    )
    te_cfg = {"num_layers": 2}
    self.assertEqual(
        param_mapping.LINGBOT_HF_TO_MAXTEXT.param_mapping("text_encoder", te_cfg),
        param_mapping.WAN2_1_HF_TO_MAXTEXT.param_mapping("text_encoder", te_cfg),
    )
    self.assertIsNone(param_mapping.LINGBOT_HF_TO_MAXTEXT.param_dtype("vae", "encoder-conv_in-conv-kernel", "bfloat16"))

  def test_mixed_precision_parameter_storage(self):
    dtype_fn = param_mapping.LINGBOT_HF_TO_MAXTEXT.param_dtype
    for bf16_key in (
        "patch_embedding-kernel",
        "patch_embedding_wancamctrl-kernel",
        "c2ws_hidden_states_layer1-kernel",
        "blocks-self_attn-q-kernel",
        "blocks-cross_attn-k-kernel",
        "blocks-ffn-act_fn-proj-kernel",
        "blocks-ffn-proj_out-kernel",
        "condition_embedder-text_embedder-linear_1-kernel",
        "blocks-cam_scale_layer-kernel",
    ):
      self.assertEqual(dtype_fn("transformer", bf16_key, "bfloat16"), np.dtype(jnp.bfloat16), bf16_key)

    for fp32_key in (
        "condition_embedder-time_embedder-linear_1-kernel",
        "condition_embedder-time_embedder-linear_2-bias",
        "condition_embedder-time_proj-kernel",
        "blocks-self_attn-norm_q-scale",
        "blocks-norm3-layer_norm-scale",
        "blocks-norm3-layer_norm-bias",
        "blocks-modulation",
        "head-modulation",
        "head-head-kernel",
        "head-head-bias",
    ):
      self.assertEqual(dtype_fn("transformer", fp32_key, "bfloat16"), np.dtype(np.float32), fp32_key)

  def test_invalid_patch_kernel_rank(self):
    hooks = param_mapping.LINGBOT_HF_TO_MAXTEXT.hook_fns("transformer", {"num_layers": 2})
    for shape in ((4,), (4, 4)):
      with self.subTest(shape=shape), self.assertRaisesRegex(ValueError, "at least 3D"):
        hooks["patch_embedding-kernel"](np.zeros(shape, np.float32), (4, 4))

  def test_mapping_matches_model(self):
    for scan_layers, control in ((False, "cam"), (True, "cam"), (True, "act")):
      with self.subTest(scan_layers=scan_layers, control=control):
        abstract_model = nnx.eval_shape(
            lambda sl=scan_layers, mode=control: transformer_lingbot.LingBotModel(
                model_type="i2v",
                control_type=mode,
                patch_size=(1, 2, 2),
                text_len=8,
                in_dim=36,
                dim=32,
                ffn_dim=64,
                freq_dim=16,
                text_dim=24,
                out_dim=16,
                num_heads=4,
                num_layers=2,
                rope_max_seq_len=32,
                scan_layers=sl,
                rngs=nnx.Rngs(0),
            )
        )
        params = flatten_dict(nnx.state(abstract_model, nnx.Param).to_pure_dict())
        shapes = {"-".join(map(str, path)): value.shape for path, value in params.items()}
        mapping_cls = param_mapping.LINGBOT_HF_TO_MAXTEXT
        config = {"num_layers": 2}
        mapping = mapping_cls.param_mapping("transformer", config, scan_layers)
        self.assertEqual(set(mapping), set(shapes))
        self.assertEqual(mapping, mapping_cls.param_mapping("transformer_2", config, scan_layers))
        hooks = mapping_cls.hook_fns("transformer", config, scan_layers)
        for key, hook in hooks.items():
          shape = shapes[key]
          if isinstance(mapping[key], list):
            self.assertLen(mapping[key], shape[0])
            shape = shape[1:]
          # Linear and convolution weights use (out, in, *spatial) in the source.
          source = np.zeros((shape[-1], shape[-2], *shape[:-2]), dtype=np.float32)
          self.assertEqual(hook(source, shape).shape, shape, key)


class _StubTokenizer:
  """Minimal deterministic tokenizer stub returning `(B, max_length)` NumPy arrays."""

  def __call__(self, prompts, max_length=16, **kwargs):
    del kwargs
    bsz = len(prompts)
    ids = np.ones((bsz, max_length), dtype=np.int32)
    mask = np.ones((bsz, max_length), dtype=np.int32)
    return types.SimpleNamespace(input_ids=ids, attention_mask=mask)


class PipelineLingBotSmokeTest(absltest.TestCase):
  """Smoke tests for `FlowMatchLingBotScheduler`, `LingBotPipeline`, and DiffusionPipeline lifecycle hooks."""

  _mini_pipeline: lingbot_pipeline.LingBotPipeline
  _low_noise_expert: transformer_lingbot.LingBotModel

  @classmethod
  def setUpClass(cls):
    """Builds one shared minimal single-device `LingBotPipeline` via JIT init for all pipeline smoke tests."""
    super().setUpClass()
    cfg = diffusers_config.DiffusionConfig(
        pipeline=diffusers_config.DiffusionPipelineConfig(model_name="lingbot-world-fast"),
        transformer=diffusers_config.DiffusionTransformerConfig(
            weights_dtype="float32",
            activations_dtype="float32",
            precision="HIGHEST",
            scan_layers=True,
        ),
        autoencoder=diffusers_config.AutoencoderConfig(vae_dtype="float32"),
        text_encoder=diffusers_config.TextEncoderConfig(text_encoder_dtype="float32"),
    )
    dev = np.array(jax.devices()[:1])
    mesh = jax.sharding.Mesh(dev.reshape((1, 1, 1, 1)), utils_wan.WAN_MESH_AXES)
    vae_mesh = jax.sharding.Mesh(dev.reshape((1, 1)), utils_wan.VAE_MESH_AXES)

    with jax.set_mesh(mesh):
      init_dit = nnx.jit(
          lambda key: transformer_lingbot.LingBotModel(
              model_type="i2v",
              control_type="cam",
              patch_size=(1, 2, 2),
              text_len=16,
              in_dim=36,
              dim=32,
              ffn_dim=64,
              freq_dim=16,
              text_dim=24,
              out_dim=16,
              num_heads=4,
              num_layers=1,
              rope_max_seq_len=32,
              scan_layers=True,
              dtype=jnp.float32,
              weights_dtype=jnp.float32,
              precision=jax.lax.Precision.HIGHEST,
              rngs=nnx.Rngs(key),
          )
      )
      dit = init_dit(jax.random.key(0))
      cls._low_noise_expert = init_dit(jax.random.key(3))
      t5 = nnx.jit(
          lambda: text_encoder_wan.UMT5EncoderModel(
              vocab_size=32,
              d_model=24,
              d_kv=6,
              d_ff=36,
              num_layers=1,
              num_heads=4,
              relative_attention_num_buckets=8,
              relative_attention_max_distance=16,
              layer_norm_epsilon=1e-6,
              dense_act_fn="gelu_new",
              is_gated_act=True,
              dtype=jnp.float32,
              weights_dtype=jnp.float32,
              rngs=nnx.Rngs(1),
          )
      )()
    with jax.set_mesh(vae_mesh):
      vae = nnx.jit(
          lambda: autoencoder_kl_wan.AutoencoderKLWan(
              base_dim=8,
              z_dim=16,
              dim_mult=[1, 2, 4, 4],
              num_res_blocks=1,
              attn_scales=[],
              temperal_downsample=[False, True, True],
              dtype=jnp.float32,
              weights_dtype=jnp.float32,
              rngs=nnx.Rngs(2),
          )
      )()

    cls._mini_pipeline = lingbot_pipeline.LingBotPipeline(
        config=cfg,
        mesh=mesh,
        vae_mesh=vae_mesh,
        transformer=dit,
        transformer_2=None,
        vae=vae,
        text_encoder=t5,
        tokenizer=_StubTokenizer(),
        scheduler=FlowMatchLingBotScheduler(),
    )

  def test_scheduler_and_mini_lingbot_pipeline_rollout(self):
    sched = FlowMatchLingBotScheduler()
    sched.set_timesteps(num_train_timesteps=1000, shift=10.0, timesteps_index=(0, 179, 358, 679))
    np.testing.assert_array_equal(np.asarray(sched.timesteps), np.array([999, 978, 947, 825], dtype=np.int64))
    self.assertEqual([sched.index_for_timestep(t) for t in [999, 978, 947, 825]], [1, 177, 355, 679])
    # With duplicate integer timesteps, sigma lookup uses the first match but noise injection uses the second.
    np.testing.assert_allclose(
        [sched.sigma_for_timestep(t) for t in sched.timesteps],
        [0.99989992, 0.97897100, 0.94790888, 0.82585257],
        atol=1e-7,
    )
    self.assertAlmostEqual(float(sched.all_sigmas[sched.index_for_timestep(825)]), 0.82519257, places=6)

    pipe = self._mini_pipeline
    img = np.full((16, 16, 3), 127, dtype=np.uint8)
    poses = np.repeat(np.eye(4, dtype=np.float32)[None], 5, axis=0)
    poses[:, 2, 3] = np.linspace(0.0, 0.5, 5, dtype=np.float32)
    intrinsics = np.array([[20.0, 20.0, 8.0, 8.0]], dtype=np.float32)

    kwargs = {
        "prompt": "camera moves forward",
        "image": img,
        "poses": poses,
        "intrinsics": intrinsics,
        "num_frames": 5,
        "height": 16,
        "width": 16,
        "chunk_size": 1,
        "timesteps_index": (0, 679),
        "max_sequence_length": 8,
        "seed": 3,
        "output_type": "np",
    }
    video = pipe(**kwargs)
    self.assertEqual(video.shape, (1, 5, 16, 16, 3))
    self.assertTrue(np.all(np.isfinite(video)))
    self.assertGreaterEqual(float(video.min()), -1.0)
    self.assertLessEqual(float(video.max()), 1.0)
    self.assertGreater(float(np.std(video)), 0.0)
    np.testing.assert_array_equal(video, pipe(**kwargs))

  def test_dual_expert_boundary_routing(self):
    pipe = self._mini_pipeline
    # One chunk at t=947 and 825: equality belongs to the high-noise expert.
    kwargs = {
        "prompt": "camera moves forward",
        "image": np.full((16, 16, 3), 127, dtype=np.uint8),
        "poses": np.repeat(np.eye(4, dtype=np.float32)[None], 5, axis=0),
        "intrinsics": np.array([[20.0, 20.0, 8.0, 8.0]], dtype=np.float32),
        "num_frames": 5,
        "height": 16,
        "width": 16,
        "chunk_size": 2,
        "shift": 10.0,
        "timesteps_index": (358, 679),
        "max_sequence_length": 8,
        "seed": 17,
        "output_type": "latent",
    }
    high_only = pipe(**kwargs)
    with mock.patch.object(pipe, "transformer", self._low_noise_expert):
      low_only = pipe(**kwargs)
    with mock.patch.object(pipe, "transformer_2", self._low_noise_expert):
      mixed = pipe(**kwargs, boundary_timestep=947.0)
      np.testing.assert_array_equal(mixed, pipe(**kwargs, boundary_timestep=0.947))
      np.testing.assert_array_equal(high_only, pipe(**kwargs, boundary_timestep=800.0))
      np.testing.assert_array_equal(high_only, pipe(**kwargs, boundary_timestep=0.8))
      np.testing.assert_array_equal(low_only, pipe(**kwargs, boundary_timestep=1000.0))
    self.assertGreater(float(np.max(np.abs(mixed - low_only))), 1e-3)
    self.assertGreater(float(np.max(np.abs(mixed - high_only))), 1e-3)

  def test_from_checkpoint_vae_only_and_window_override_sentinels(self):
    pipe_src = self._mini_pipeline
    vae_state = nnx.state(pipe_src.vae, nnx.Param).to_pure_dict()
    vae_cfg = {
        "base_dim": 8,
        "z_dim": 16,
        "dim_mult": [1, 2, 4, 4],
        "num_res_blocks": 1,
        "attn_scales": [],
        "temperal_downsample": [False, True, True],
    }
    dit_state = nnx.state(pipe_src.transformer, nnx.Param).to_pure_dict()
    dit_cfg = {
        "model_type": "i2v",
        "control_type": "cam",
        "patch_size": [1, 2, 2],
        "text_len": 16,
        "in_dim": 36,
        "dim": 32,
        "ffn_dim": 64,
        "freq_dim": 16,
        "text_dim": 24,
        "out_dim": 16,
        "num_heads": 4,
        "num_layers": 1,
        "local_attn_size": 21,
        "sink_size": 1,
        "rope_max_seq_len": 32,
        "scan_layers": True,
    }
    restored = {
        "vae_state": vae_state,
        "vae_config": vae_cfg,
        "transformer_state": dit_state,
        "transformer_config": dit_cfg,
    }

    base_cfg = diffusers_config.DiffusionConfig(
        pipeline=diffusers_config.DiffusionPipelineConfig(model_name="lingbot-world-fast"),
        transformer=diffusers_config.DiffusionTransformerConfig(
            weights_dtype="bfloat16",
            activations_dtype="bfloat16",
            attention="dot_product",
        ),
        autoencoder=diffusers_config.AutoencoderConfig(
            vae_dtype="float32",
            vae_weights_dtype="float32",
        ),
        device=config_lib.DeviceConfig(
            mesh_axes=["data", "fsdp", "context", "tensor"],
            ici_data_parallelism=1,
            ici_fsdp_parallelism=1,
            ici_context_parallelism=1,
            ici_tensor_parallelism=1,
        ),
    )
    vae_only_pipe = lingbot_pipeline.LingBotPipeline.from_checkpoint(
        base_cfg, restored_checkpoint=restored, vae_only=True
    )
    self.assertIsNotNone(vae_only_pipe.vae)
    self.assertIsNone(vae_only_pipe.transformer)
    self.assertIsNone(vae_only_pipe.transformer_2)
    self.assertIsNone(vae_only_pipe.text_encoder)
    self.assertIsNone(vae_only_pipe.scheduler)
    # VAE stays in vae_weights_dtype (float32) even when DiT weights_dtype is bfloat16.
    first_vae_leaf = next(iter(flatten_dict(nnx.state(vae_only_pipe.vae, nnx.Param).to_pure_dict()).values()))
    self.assertEqual(first_vae_leaf.dtype, jnp.float32)

    # Unset local_attn_size/sink_size inherits checkpoint's (21, 1); explicit (-1, 0) overrides it.
    inherited = lingbot_pipeline.LingBotPipeline.from_checkpoint(
        base_cfg, restored_checkpoint=restored, load_vae=False, load_text_encoder=False, load_scheduler=False
    )
    self.assertEqual((inherited.transformer.local_attn_size, inherited.transformer.sink_size), (21, 1))

    override_cfg = diffusers_config.DiffusionConfig.model_validate(
        {
            "pipeline": {"model_name": "lingbot-world-fast"},
            "transformer": {
                "weights_dtype": "bfloat16",
                "activations_dtype": "bfloat16",
                "attention": "dot_product",
                "local_attn_size": -1,
                "sink_size": 0,
            },
            "device": {
                "mesh_axes": ["data", "fsdp", "context", "tensor"],
                "ici_data_parallelism": 1,
                "ici_fsdp_parallelism": 1,
                "ici_context_parallelism": 1,
                "ici_tensor_parallelism": 1,
            },
        }
    )
    overridden = lingbot_pipeline.LingBotPipeline.from_checkpoint(
        override_cfg, restored_checkpoint=restored, load_vae=False, load_text_encoder=False, load_scheduler=False
    )
    self.assertEqual((overridden.transformer.local_attn_size, overridden.transformer.sink_size), (-1, 0))

    # Missing DiT parameter in checkpoint raises ValueError instead of leaving an abstract ShapeDtypeStruct.
    partial_dit = dict(dit_state)
    partial_dit.pop("head", None)
    partial_restored = {**restored, "transformer_state": partial_dit}
    with self.assertRaisesRegex(ValueError, "misses"):
      lingbot_pipeline.LingBotPipeline.from_checkpoint(
          base_cfg, restored_checkpoint=partial_restored, load_vae=False, load_text_encoder=False, load_scheduler=False
      )

    # `checkpoint_dir` passed to `from_checkpoint` propagates through YAML-loaded configs for tokenizer lookup.
    yml_path = os.path.join(os.path.dirname(transformer_lingbot.__file__), "configs", "lingbot-world-fast.yml")
    yaml_cfg = config_lib.initialize(
        [
            "prog",
            yml_path,
            "run_name=t",
            "device.ici_data_parallelism=1",
            "device.ici_fsdp_parallelism=1",
            "device.ici_context_parallelism=1",
            "device.ici_tensor_parallelism=1",
        ],
        unittest=True,
    )
    te_state = nnx.state(pipe_src.text_encoder, nnx.Param).to_pure_dict()
    te_cfg = {
        "vocab_size": 32,
        "d_model": 24,
        "d_kv": 6,
        "d_ff": 36,
        "num_layers": 1,
        "num_heads": 4,
        "relative_attention_num_buckets": 8,
        "relative_attention_max_distance": 16,
        "dense_act_fn": "gelu_new",
        "is_gated_act": True,
    }
    te_restored = {"text_encoder_state": te_state, "text_encoder_config": te_cfg}
    with tempfile.TemporaryDirectory() as ckpt_dir:
      tok_sub = os.path.join(ckpt_dir, "tokenizer")
      os.makedirs(tok_sub)
      with mock.patch.object(
          lingbot_pipeline.AutoTokenizer, "from_pretrained", return_value=_StubTokenizer()
      ) as from_pretrained:
        te_pipe = lingbot_pipeline.LingBotPipeline.from_checkpoint(
            yaml_cfg,
            checkpoint_dir=ckpt_dir,
            restored_checkpoint=te_restored,
            load_vae=False,
            load_transformer=False,
            load_scheduler=False,
        )
      self.assertIsNotNone(te_pipe.text_encoder)
      from_pretrained.assert_called_once_with(tok_sub, local_files_only=True, trust_remote_code=False)

  def test_non_chunk_aligned_camera_uses_real_f_and_skips_final_t0_commit(self):
    pipe = self._mini_pipeline
    img = np.full((16, 16, 3), 127, dtype=np.uint8)
    # num_frames=17, chunk_size=2 -> aligned_raw_f=17, raw_lat_f=5 -> lat_f=4, real_f=13, num_chunks=2.
    poses_base = np.repeat(np.eye(4, dtype=np.float32)[None], 17, axis=0)
    poses_base[:, 2, 3] = np.linspace(0.0, 1.6, 17, dtype=np.float32)
    poses_tail_mut = poses_base.copy()
    poses_tail_mut[13:, 0, 3] = 99.0
    poses_head_mut = poses_base.copy()
    poses_head_mut[4:13, 0, 3] = 5.0
    intrinsics = np.array([[20.0, 20.0, 8.0, 8.0]], dtype=np.float32)

    recorded_frame_nums: list[int] = []
    orig_prepare = camera_lingbot.prepare_camera_conditioning

    def _spy_prepare(*args, **kwargs):
      recorded_frame_nums.append(int(kwargs["frame_num"]))
      return orig_prepare(*args, **kwargs)

    common_kw = {
        "prompt": "camera moves forward",
        "image": img,
        "intrinsics": intrinsics,
        "num_frames": 17,
        "height": 16,
        "width": 16,
        "chunk_size": 2,
        "timesteps_index": (0, 679),
        "max_sequence_length": 8,
        "seed": 7,
        "output_type": "latent",
    }
    seen_ts: list[float] = []
    orig_dit_step = lingbot_pipeline._dit_step_jit  # pylint: disable=protected-access

    def _spy_dit_step(*args, **kwargs):
      seen_ts.append(float(np.asarray(args[4])[0]))
      return orig_dit_step(*args, **kwargs)

    with (
        mock.patch.object(camera_lingbot, "prepare_camera_conditioning", side_effect=_spy_prepare),
        mock.patch.object(lingbot_pipeline, "_dit_step_jit", side_effect=_spy_dit_step),
    ):
      lat_base = np.asarray(pipe(poses=poses_base, **common_kw))
      # 2 chunks * 2 denoise steps = 4 denoise calls + 1 t=0 commit on chunk 0 only (skipped on final chunk 1).
      self.assertEqual(seen_ts.count(0.0), 1)
      self.assertLen(seen_ts, 5)

      lat_tail_mut = np.asarray(pipe(poses=poses_tail_mut, **common_kw))
      lat_head_mut = np.asarray(pipe(poses=poses_head_mut, **common_kw))

      # Dual-expert mode reuses the same compiled shapes and skips both experts' t=0 commits on the final chunk.
      seen_ts.clear()
      pipe.transformer_2 = pipe.transformer
      try:
        _ = pipe(poses=poses_base, **common_kw)
      finally:
        pipe.transformer_2 = None
      self.assertEqual(seen_ts.count(0.0), 2)
      self.assertLen(seen_ts, 6)

    self.assertEqual(recorded_frame_nums, [13, 13, 13, 13])
    self.assertEqual(lat_base.shape, (1, 16, 4, 2, 2))
    np.testing.assert_array_equal(lat_base, lat_tail_mut)
    self.assertGreater(float(np.max(np.abs(lat_base - lat_head_mut))), 1e-5)

  def test_call_rejects_invalid_frames_chunks_windows_and_spatial_sizes(self):
    pipe = lingbot_pipeline.LingBotPipeline(
        config=diffusers_config.DiffusionConfig(),
        mesh=types.SimpleNamespace(shape={"data": 1, "fsdp": 1, "context": 1, "tensor": 1}),
        vae_mesh=types.SimpleNamespace(shape={"redundant": 1, "vae_spatial": 1}),
        transformer=types.SimpleNamespace(
            patch_size=(1, 2, 2),
            local_attn_size=-1,
            sink_size=0,
            rope_max_seq_len=32,
            control_type="cam",
        ),
        vae=types.SimpleNamespace(scale_factor_temporal=4, scale_factor_spatial=8),
        scheduler=FlowMatchLingBotScheduler(),
    )
    img = np.full((16, 16, 3), 127, dtype=np.uint8)
    base_kw = {
        "prompt": "p",
        "image": img,
        "num_frames": 5,
        "height": 16,
        "width": 16,
        "chunk_size": 1,
        "output_type": "latent",
    }

    # All checks fire before the text encoder, VAE, or DiT run.
    with mock.patch.object(pipe, "encode_prompt", side_effect=AssertionError("should fail before encoding")):
      for bad_kw, pattern in (
          ({"chunk_size": 0}, "chunk_size must be > 0"),
          ({"chunk_size": -2}, "chunk_size must be > 0"),
          ({"num_frames": 0}, "num_frames must be >= 1"),
          ({"local_attn_size": 2, "sink_size": 1, "chunk_size": 2}, "local_attn_size"),
          ({"height": 24}, r"multiples of \(16, 16\)"),
          ({"width": 0}, r"multiples of \(16, 16\)"),
          ({"num_frames": 137}, "rope_max_seq_len"),  # 35 latent frames > rope_max_seq_len=32.
          ({"width": None}, "both height and width"),
          ({"height": None}, "both height and width"),
      ):
        with self.subTest(bad_kw=bad_kw):
          with self.assertRaisesRegex(ValueError, pattern):
            pipe(**{**base_kw, **bad_kw})

      orig_vae_mesh = pipe.vae_mesh
      pipe.vae_mesh = types.SimpleNamespace(shape={"redundant": 1, "vae_spatial": 3})
      try:
        with self.assertRaisesRegex(ValueError, "VAE spatial mesh axis"):
          pipe(**base_kw)
      finally:
        pipe.vae_mesh = orig_vae_mesh

  def test_conditioning_resolution_from_action_dir_and_validation(self):
    # pylint: disable=protected-access
    fake_pipe = types.SimpleNamespace(
        config=types.SimpleNamespace(pipeline=types.SimpleNamespace()),
        transformer=types.SimpleNamespace(control_type="act"),
    )
    resolve = lingbot_pipeline.LingBotPipeline._resolve_conditioning_inputs
    poses = np.repeat(np.eye(4, dtype=np.float32)[None], 5, axis=0)
    intr = np.array([[20.0, 20.0, 8.0, 8.0]], dtype=np.float32)
    actions = np.tile(np.array([[1.0, 0.0, 0.0, 0.0]], np.float32), (5, 1))

    with self.assertRaisesRegex(ValueError, "require a numeric"):
      resolve(fake_pipe, poses=poses, intrinsics=intr, wasd_action=None, action_path=None)

    with self.assertRaisesRegex(ValueError, "wasd_action requires poses and intrinsics"):
      resolve(fake_pipe, poses=None, intrinsics=None, wasd_action=actions, action_path=None)

    with tempfile.TemporaryDirectory() as tmp:
      np.save(os.path.join(tmp, "poses.npy"), poses)
      np.save(os.path.join(tmp, "intrinsics.npy"), intr)
      np.save(os.path.join(tmp, "action.npy"), actions)
      p_out, i_out, a_out, from_dir = resolve(fake_pipe, poses=None, intrinsics=None, wasd_action=None, action_path=tmp)
      self.assertTrue(from_dir)
      np.testing.assert_array_equal(p_out, poses)
      np.testing.assert_array_equal(i_out, intr)
      np.testing.assert_array_equal(a_out, actions)

      fake_pipe.config.pipeline = types.SimpleNamespace(
          poses_path=os.path.join(tmp, "poses.npy"),
          intrinsics_path=os.path.join(tmp, "intrinsics.npy"),
          wasd_action_path=os.path.join(tmp, "action.npy"),
      )
      direct = resolve(fake_pipe, poses=None, intrinsics=None, wasd_action=None, action_path=None)
      self.assertFalse(direct[3])
      for actual, expected in zip(direct[:3], (poses, intr, actions)):
        np.testing.assert_array_equal(actual, expected)
      for field in ("poses_path", "intrinsics_path", "wasd_action_path", "action_path"):
        with self.subTest(field=field), self.assertRaises(FileNotFoundError):
          fake_pipe.config.pipeline = types.SimpleNamespace(**{field: os.path.join(tmp, "missing")})
          resolve(fake_pipe, poses=None, intrinsics=None, wasd_action=None, action_path=None)
    # pylint: enable=protected-access

  def test_load_tokenizer_explicit_path_fails_fast_and_fallbacks_skip_uris(self):
    # pylint: disable=protected-access
    cfg = types.SimpleNamespace(
        text_encoder=types.SimpleNamespace(tokenizer_path=""),
        pipeline=types.SimpleNamespace(pretrained_model_name_or_path="org/repo"),
    )
    with mock.patch.object(lingbot_pipeline.AutoTokenizer, "from_pretrained", return_value="tok") as from_pretrained:
      tok = lingbot_pipeline.LingBotPipeline._load_tokenizer(cfg, "gs://bucket/ckpt")
    self.assertEqual(tok, "tok")
    from_pretrained.assert_called_once_with("org/repo", local_files_only=False, trust_remote_code=False)

    # Explicit tokenizer_path fails fast on URI or load error without falling back to pretrained_model_name_or_path.
    cfg_uri = types.SimpleNamespace(
        text_encoder=types.SimpleNamespace(tokenizer_path="gs://bucket/tok"),
        pipeline=types.SimpleNamespace(pretrained_model_name_or_path="org/repo"),
    )
    with mock.patch.object(lingbot_pipeline.AutoTokenizer, "from_pretrained") as from_pretrained:
      with self.assertRaisesRegex(ValueError, "is a URI"):
        lingbot_pipeline.LingBotPipeline._load_tokenizer(cfg_uri, "")
      from_pretrained.assert_not_called()

    cfg_bad = types.SimpleNamespace(
        text_encoder=types.SimpleNamespace(tokenizer_path="/nonexistent/tok"),
        pipeline=types.SimpleNamespace(pretrained_model_name_or_path="org/repo"),
    )
    with mock.patch.object(
        lingbot_pipeline.AutoTokenizer, "from_pretrained", side_effect=OSError("missing")
    ) as from_pretrained:
      with self.assertRaisesRegex(OSError, "missing"):
        lingbot_pipeline.LingBotPipeline._load_tokenizer(cfg_bad, "")
      from_pretrained.assert_called_once_with("/nonexistent/tok", local_files_only=False, trust_remote_code=False)

    # A relative checkpoint dir must not turn `checkpoints/tokenizer` into a Hugging Face Hub repo lookup.
    with mock.patch.object(lingbot_pipeline.AutoTokenizer, "from_pretrained", return_value="tok") as from_pretrained:
      lingbot_pipeline.LingBotPipeline._load_tokenizer(cfg, "checkpoints_that_do_not_exist")
    from_pretrained.assert_called_once_with("org/repo", local_files_only=False, trust_remote_code=False)

    with tempfile.TemporaryDirectory() as ckpt_dir:
      os.makedirs(os.path.join(ckpt_dir, "tokenizer"))
      with mock.patch.object(lingbot_pipeline.AutoTokenizer, "from_pretrained", return_value="tok") as from_pretrained:
        lingbot_pipeline.LingBotPipeline._load_tokenizer(cfg, ckpt_dir)
      from_pretrained.assert_called_once_with(
          os.path.join(ckpt_dir, "tokenizer"), local_files_only=True, trust_remote_code=False
      )
    # pylint: enable=protected-access

  def test_default_sharding_rules_match_lingbot_yml(self):
    yml_path = os.path.join(os.path.dirname(transformer_lingbot.__file__), "configs", "lingbot-world-fast.yml")
    cfg = config_lib.initialize(["prog", yml_path, "run_name=t"], unittest=True)

    def _norm(rules):
      return tuple((name, tuple(m) if isinstance(m, (list, tuple)) else m) for name, m in rules)

    # pylint: disable-next=protected-access
    self.assertEqual(_norm(cfg.device.logical_axis_rules), _norm(lingbot_pipeline._DEFAULT_LINGBOT_LOGICAL_AXIS_RULES))

  def test_build_mesh_uses_host_local_submesh_only_single_process(self):
    # pylint: disable=protected-access
    dev_cfg = types.SimpleNamespace(
        mesh_axes=list(utils_wan.WAN_MESH_AXES),
        ici_data_parallelism=1,
        ici_fsdp_parallelism=1,
        ici_context_parallelism=1,
        ici_tensor_parallelism=1,
        dcn_data_parallelism=1,
        dcn_fsdp_parallelism=1,
        dcn_context_parallelism=1,
        dcn_tensor_parallelism=1,
        num_slices=1,
    )
    cfg = types.SimpleNamespace(device=dev_cfg)
    fake_devices = [jax.devices()[0]] * 4
    sentinel = object()
    with (
        mock.patch.object(lingbot_pipeline.jax, "devices", return_value=fake_devices),
        mock.patch.object(lingbot_pipeline, "create_wan_mesh", return_value=sentinel) as create_mesh,
    ):
      with mock.patch.object(lingbot_pipeline.jax, "process_count", return_value=1):
        local_mesh = lingbot_pipeline.LingBotPipeline._build_mesh(cfg)
      self.assertEqual(local_mesh.devices.size, 1)
      create_mesh.assert_not_called()
      with mock.patch.object(lingbot_pipeline.jax, "process_count", return_value=2):
        self.assertIs(lingbot_pipeline.LingBotPipeline._build_mesh(cfg), sentinel)
      create_mesh.assert_called_once_with(dev_cfg)
    # pylint: enable=protected-access


class LingBotInputValidationSmokeTest(absltest.TestCase):
  """Fail-fast validation for camera action arrays."""

  def test_prepare_camera_conditioning_rejects_malformed_actions(self):
    poses = np.repeat(np.eye(4, dtype=np.float32)[None], 5, axis=0)
    intr = np.array([[20.0, 20.0, 8.0, 8.0]], dtype=np.float32)
    for bad in (np.ones((4,), np.float32), np.zeros((0, 4), np.float32)):
      with self.subTest(shape=bad.shape):
        with self.assertRaisesRegex(ValueError, "non-empty 2D"):
          camera_lingbot.prepare_camera_conditioning(
              poses=poses, intrinsics=intr, frame_num=5, lat_f=2, lat_h=2, lat_w=2, wasd_action=bad
          )


if __name__ == "__main__":
  absltest.main()
