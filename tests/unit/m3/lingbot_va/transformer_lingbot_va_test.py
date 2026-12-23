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

"""Unit and PyTorch-parity tests for LingBot-VA in MaxText-M3."""

import importlib.util
import os
import sys
import types

import pytest

pytest.importorskip("diffusers")

# pylint: disable=wrong-import-position
from flax import nnx
from flax.traverse_util import flatten_dict
import jax
import jax.numpy as jnp
from maxtext.checkpoint_conversion.to_maxtext_diffusers import model_index_components
from maxtext.checkpoint_conversion.utils.param_mapping import DIFFUSER_TO_MAXTEXT
from maxtext.checkpoint_conversion.utils.utils import apply_hook_fns, validate_and_filter_param_map_keys
from maxtext.inference import sample
from maxtext.m3.configs import config as config_lib
from maxtext.m3.diffuser_pipelines.lingbot_va_pipeline import LingBotVAPipeline
from maxtext.m3.diffuser_pipelines.pipeline_utils import KVCacheUpdateMode, create_empty_kv_cache, denoise_flow_chunk
from maxtext.m3.models import lingbot_va as lingbot_va_pkg
from maxtext.m3.models.diffuser_schedulers.scheduling_flow_match import FlaxFlowMatchScheduler
from maxtext.m3.models.lingbot_va import (
    LingBotVATransformer,
    data_seq_to_patch,
    get_mesh_id,
)
import numpy as np
from PIL import Image

# pylint: enable=wrong-import-position

_LINGBOT_VA_CONFIG_YML = os.path.join(os.path.dirname(lingbot_va_pkg.__file__), "configs", "lingbot-va-base.yml")

_TINY_CONFIG = {
    "patch_size": [1, 2, 2],
    "num_attention_heads": 4,
    "attention_head_dim": 24,  # 24 % 3 == 0 and even -> f=8, h=8, w=8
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

_LINGBOT_REF_DIR = os.path.expanduser(os.environ.get("LINGBOT_VA_REF_DIR", ""))


def _load_ref_module(rel_path: str, mod_name: str):
  """Loads a reference Python module from `LINGBOT_VA_REF_DIR`, skipping if unavailable."""
  if not _LINGBOT_REF_DIR:
    pytest.skip("Set LINGBOT_VA_REF_DIR to run upstream PyTorch parity tests.")
  full_path = os.path.join(_LINGBOT_REF_DIR, rel_path)
  if not os.path.isfile(full_path):
    pytest.skip(f"Reference file not found: {full_path}")
  stubbed = "flash_attn" not in sys.modules
  if stubbed:
    sys.modules["flash_attn"] = types.SimpleNamespace(flash_attn_func=None)
  try:
    spec = importlib.util.spec_from_file_location(mod_name, full_path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
  finally:
    if stubbed:
      sys.modules.pop("flash_attn", None)
  return mod


def _convert_torch_state_dict(torch_sd: dict, model_config: dict) -> dict:
  """Converts a PyTorch LingBot-VA state dict into a nested NNX param tree."""
  model_abs = nnx.eval_shape(
      lambda: LingBotVATransformer(rngs=nnx.Rngs(0), dtype=jnp.float32, weights_dtype=jnp.float32, **model_config)
  )
  params_abs = nnx.state(model_abs, nnx.Param).to_pure_dict()
  target_shapes = {"-".join(map(str, path)): tuple(leaf.shape) for path, leaf in flatten_dict(params_abs).items()}

  yml = "src/maxtext/m3/models/lingbot_va/configs/lingbot-va-base.yml"
  mapper = DIFFUSER_TO_MAXTEXT.from_config(config_lib.initialize(["x", yml], unittest=True))
  param_map = mapper.param_mapping("transformer", model_config, scan_layers=False)
  hook_fns = mapper.hook_fns("transformer", model_config, scan_layers=False)
  mt_keys = validate_and_filter_param_map_keys(param_map.keys(), set(target_shapes))

  nested = {}
  for mt_key in mt_keys:
    hf_key = param_map[mt_key]
    arr = torch_sd[hf_key].detach().cpu().float().numpy()
    hook = hook_fns.get(mt_key)
    arr = apply_hook_fns(arr, target_shapes[mt_key], hook)
    assert arr.shape == target_shapes[mt_key], f"{mt_key}: {arr.shape} vs {target_shapes[mt_key]}"
    *parents, leaf = mt_key.split("-")
    node = nested
    for p in parents:
      part = int(p) if p.isdigit() else p
      node = node.setdefault(part, {})
    node[leaf] = jnp.asarray(arr, dtype=jnp.float32)
  return nested


def test_config_and_pipeline_registry():
  """Verifies LingBot-VA YAML config loading and pipeline class resolution."""
  yml = _LINGBOT_VA_CONFIG_YML
  cfg = config_lib.initialize(["x", yml], unittest=True)
  assert cfg.pipeline.model_name == "lingbot-va"
  assert list(cfg.pipeline.supported_types) == ["I2VA"]
  assert sample.get_pipeline_class(cfg.pipeline) is LingBotVAPipeline

  cfg_bad = config_lib.initialize(["x", yml, "pipeline.model_type=T2V"], unittest=True)
  with pytest.raises(NotImplementedError):
    sample.get_pipeline_class(cfg_bad.pipeline)


def test_param_mapping_registry_and_coverage():
  """Verifies every NNX transformer parameter is covered by DIFFUSER_TO_MAXTEXT via lingbot-va-base.yml."""
  yml = "src/maxtext/m3/models/lingbot_va/configs/lingbot-va-base.yml"
  mapper = DIFFUSER_TO_MAXTEXT.from_config(config_lib.initialize(["x", yml], unittest=True))
  model_abs = nnx.eval_shape(
      lambda: LingBotVATransformer(rngs=nnx.Rngs(0), dtype=jnp.float32, weights_dtype=jnp.float32, **_TINY_CONFIG)
  )
  params_abs = nnx.state(model_abs, nnx.Param).to_pure_dict()
  target_keys = {"-".join(map(str, path)) for path in flatten_dict(params_abs)}
  param_map = mapper.param_mapping("transformer", _TINY_CONFIG, scan_layers=False)
  matched = validate_and_filter_param_map_keys(param_map.keys(), target_keys)
  assert set(matched) == target_keys
  with pytest.raises(ValueError, match="scan_layers"):
    mapper.param_mapping("transformer", _TINY_CONFIG, scan_layers=True)


def test_model_index_components_fallback_filters_non_checkpoints(tmp_path):
  """Verifies fallback component discovery requires checkpoint weight files and honors `known_components`."""
  (tmp_path / ".git").mkdir()
  (tmp_path / "assets").mkdir()
  (tmp_path / "assets" / "demo.png").write_bytes(b"png")
  (tmp_path / "transformer").mkdir()
  (tmp_path / "transformer" / "model.safetensors").write_bytes(b"w")
  (tmp_path / "vae").mkdir()
  (tmp_path / "vae" / "diffusion_pytorch_model.safetensors").write_bytes(b"w")
  (tmp_path / "extra_ckpt").mkdir()
  (tmp_path / "extra_ckpt" / "weights.pth").write_bytes(b"w")

  yml = "src/maxtext/m3/models/lingbot_va/configs/lingbot-va-base.yml"
  mapper = DIFFUSER_TO_MAXTEXT.from_config(config_lib.initialize(["x", yml], unittest=True))
  assert model_index_components(str(tmp_path)) == {"transformer", "vae", "extra_ckpt"}
  assert model_index_components(str(tmp_path), known_components=mapper.COMPONENTS) == {
      "transformer",
      "vae",
  }


def test_mesh_id_and_unpatch_shapes():
  """Verifies 3D RoPE grid coordinates and video sequence unpatching shapes."""
  vid_grid = get_mesh_id(f=2, h=4, w=4, t=0, f_w=1, f_shift=4, action=False)
  assert vid_grid.shape == (4, 32)
  assert vid_grid[0].min() == 4.0 and vid_grid[0].max() == 5.0
  assert np.all(vid_grid[3] == 0.0)

  act_grid = get_mesh_id(f=2, h=4, w=1, t=1, f_w=1, f_shift=4, action=True)
  assert act_grid.shape == (4, 8)
  assert np.all(act_grid[1] == -1.0) and np.all(act_grid[2] == -1.0)
  assert np.allclose(act_grid[0, :4], 4.0 + np.arange(1, 5) / 5.0)

  seq = jnp.arange(1 * 2 * 2 * 2 * 4 * 8, dtype=jnp.float32).reshape(1, 2 * 2 * 2 * 4, 8)
  patched = data_seq_to_patch((1, 2, 2), seq, latent_num_frames=2, latent_height=4, latent_width=4, batch_size=1)
  assert patched.shape == (1, 8, 2, 4, 4)


def test_transformer_forward_and_kv_cache_standalone():
  """Exercises LingBotVATransformer video, action, and multi-chunk KV-cache paths in CI."""
  with pytest.raises(NotImplementedError, match="scan_layers"):
    LingBotVATransformer(rngs=nnx.Rngs(0), scan_layers=True, **_TINY_CONFIG)

  model = LingBotVATransformer(rngs=nnx.Rngs(0), dtype=jnp.float32, weights_dtype=jnp.float32, **_TINY_CONFIG)
  b, c, f, h, w = 2, 8, 2, 4, 4
  act_c, act_h = 6, 3
  rng = np.random.default_rng(7)
  vid0 = jnp.asarray(rng.standard_normal((b, c, f, h, w)), dtype=jnp.float32)
  vid1 = jnp.asarray(rng.standard_normal((b, c, f, h, w)), dtype=jnp.float32)
  act0 = jnp.asarray(rng.standard_normal((b, act_c, f, act_h, 1)), dtype=jnp.float32)
  text = jnp.asarray(rng.standard_normal((b, 5, 32)), dtype=jnp.float32)
  t_vid = jnp.full((b, f), 500.0, dtype=jnp.float32)
  t_act = jnp.full((b, f), 250.0, dtype=jnp.float32)
  grid_v0 = jnp.asarray(np.repeat(get_mesh_id(f, h // 2, w // 2, 0, 1, 0)[None], b, axis=0))
  grid_a0 = jnp.asarray(np.repeat(get_mesh_id(f, act_h, 1, 1, 1, 0, action=True)[None], b, axis=0))
  grid_v1 = jnp.asarray(np.repeat(get_mesh_id(f, h // 2, w // 2, 0, 1, f)[None], b, axis=0))

  # Stateless forward (no KV cache)
  out_stateless, cache_none = model(vid0, t_vid, text, grid_v0, action_mode=False, kv_cache=None)
  assert cache_none is None
  assert out_stateless.shape == (b, f * h * w, c)
  assert np.all(np.isfinite(np.asarray(out_stateless)))

  # Multi-chunk KV cache: read-only, commit video, commit action, attend from chunk 1, trigger sliding window
  kv_cache = create_empty_kv_cache(
      num_layers=_TINY_CONFIG["num_layers"],
      batch_size=b,
      attn_window=2,
      latent_token_per_chunk=(f * h * w) // 4,
      action_token_per_chunk=f * act_h,
      num_heads=_TINY_CONFIG["num_attention_heads"],
      head_dim=_TINY_CONFIG["attention_head_dim"],
      dtype=jnp.float32,
  )
  out_v0_ro, kv_cache = model(
      vid0, t_vid, text, grid_v0, action_mode=False, kv_cache=kv_cache, update_cache=KVCacheUpdateMode.READ_ONLY
  )
  np.testing.assert_allclose(np.asarray(out_v0_ro), np.asarray(out_stateless), atol=1e-5, rtol=1e-5)

  _, kv_cache = model(
      vid0, t_vid, text, grid_v0, action_mode=False, kv_cache=kv_cache, update_cache=KVCacheUpdateMode.COMMIT_OBS
  )
  out_a0, kv_cache = model(
      act0, t_act, text, grid_a0, action_mode=True, kv_cache=kv_cache, update_cache=KVCacheUpdateMode.COMMIT_PRED
  )
  assert out_a0.shape == (b, f * act_h, act_c)
  assert np.all(np.isfinite(np.asarray(out_a0)))
  cleared = kv_cache.clear_pred()
  assert int(jnp.sum(cleared.mask)) < int(jnp.sum(kv_cache.mask))

  out_v1_cached, kv_cache = model(
      vid1, t_vid, text, grid_v1, action_mode=False, kv_cache=kv_cache, update_cache=KVCacheUpdateMode.COMMIT_PRED
  )
  out_v1_nocache, _ = model(vid1, t_vid, text, grid_v1, action_mode=False, kv_cache=None)
  assert out_v1_cached.shape == (b, f * h * w, c)
  assert not np.allclose(np.asarray(out_v1_cached), np.asarray(out_v1_nocache), atol=1e-4)


def test_pipeline_rollout_and_helpers_standalone(tmp_path):
  """Exercises LingBotVAPipeline helpers and chunked I2VA rollout on CPU without external weights."""
  # pylint: disable=protected-access
  yml = _LINGBOT_VA_CONFIG_YML
  actions_out = str(tmp_path / "actions.npy")
  cfg = config_lib.initialize(
      [
          "x",
          yml,
          "transformer.activations_dtype=float32",
          "transformer.weights_dtype=float32",
          "pipeline.frame_chunk_size=2",
          "pipeline.num_chunks_to_infer=2",
          "pipeline.attn_window=4",
          "pipeline.action_per_frame=3",
          "pipeline.used_action_channel_ids=[0,1,2,3]",
          "scheduler.num_inference_steps=2",
          "scheduler.action_num_inference_steps=2",
          "scheduler.action_guidance_scale=1.5",
          f"pipeline.save_actions_path={actions_out}",
      ],
      unittest=True,
  )
  model = LingBotVATransformer(rngs=nnx.Rngs(0), dtype=jnp.float32, weights_dtype=jnp.float32, **_TINY_CONFIG)
  devices = jax.devices()[:1]
  mesh = jax.sharding.Mesh(np.reshape(devices, (1, 1, 1, 1)), ("data", "fsdp", "context", "tensor"))
  pipeline = LingBotVAPipeline(
      config=cfg,
      transformer=model,
      tokenizer=None,
      text_encoder=None,
      vae=None,
      vae_cache=None,
      scheduler=None,
      scheduler_state=None,
      devices_array=np.array(devices),
      mesh=mesh,
      vae_mesh=mesh,
  )
  assert pipeline._get_num_channel_latents() == _TINY_CONFIG["out_channels"]

  # Image loading: synthetic fallback, single image file, and multi-cam directory
  synth_frames = pipeline._load_init_camera_frames(height=16, width=16, obs_cam_keys=("cam0", "cam1"))
  assert len(synth_frames) == 2 and synth_frames[0].shape == (16, 16, 3)

  single_img = tmp_path / "init.png"
  Image.fromarray(np.full((8, 8, 3), 127, dtype=np.uint8)).save(single_img)
  file_frames = pipeline._load_init_camera_frames(height=16, width=16, obs_cam_keys=("cam0",), image_path=str(single_img))
  assert len(file_frames) == 1 and file_frames[0].shape == (16, 16, 3)

  cam_dir = tmp_path / "cams"
  cam_dir.mkdir()
  Image.fromarray(np.full((8, 8, 3), 200, dtype=np.uint8)).save(cam_dir / "cam0.png")
  dir_frames = pipeline._load_init_camera_frames(height=16, width=16, obs_cam_keys=("cam0",), input_img_path=str(cam_dir))
  assert len(dir_frames) == 1 and float(dir_frames[0].mean()) > 0.5

  # Action postprocessing
  raw_act = np.zeros((1, 6, 2, 3, 1), dtype=np.float32)
  assert pipeline._postprocess_actions(raw_act).shape == (4, 2, 3)

  # Unsupported cache flags and multi-prompt / multi-video batching fail fast
  with pytest.raises(NotImplementedError):
    pipeline(prompt="test", use_kv_cache=True)
  with pytest.raises(ValueError, match="num_videos_per_prompt"):
    pipeline(prompt="test", num_videos_per_prompt=2)
  with pytest.raises(ValueError, match="single prompt"):
    pipeline(prompt=["a", "b"])
  with pytest.raises(ValueError, match="single prompt"):
    pipeline(prompt=[])
  with pytest.raises(ValueError, match="single negative_prompt"):
    pipeline(prompt="test", negative_prompt=["a", "b"])

  # Verify denoise_flow_chunk handles bsz > 1 CFG without batch interleaving
  sched = FlaxFlowMatchScheduler(shift=1.0, sigma_min=0.0, extra_one_step=True, dtype=jnp.float32)
  sched_state = sched.set_timesteps(sched.create_state(), num_inference_steps=2)
  ts = np.append(np.asarray(sched_state.timesteps), np.float32(0.0))
  lat_b2 = jnp.stack([jnp.ones((2, 2, 2, 2)), jnp.full((2, 2, 2, 2), 3.0)], axis=0)
  out_b2, _ = denoise_flow_chunk(
      latents=lat_b2,
      timesteps=ts,
      step_fn=lambda x, _t, cache, _last: (x, cache),
      scheduler=sched,
      scheduler_state=sched_state,
      kv_cache=None,
      guidance_scale=2.0,
      use_cfg=True,
      pred_to_latent_fn=lambda p: p,
  )
  assert out_b2.shape == (2, 2, 2, 2, 2)
  assert not np.allclose(np.asarray(out_b2[0]), np.asarray(out_b2[1]))

  # Stub prompt/image/denorm hooks and run full 2-chunk I2VA rollout with CFG
  pipeline.encode_prompt = lambda **kwargs: (
      jnp.ones((1, 5, _TINY_CONFIG["text_dim"]), dtype=jnp.float32),
      jnp.zeros((1, 5, _TINY_CONFIG["text_dim"]), dtype=jnp.float32),
  )
  pipeline._encode_init_obs = lambda **kwargs: jnp.zeros((1, _TINY_CONFIG["in_channels"], 1, 4, 4), dtype=jnp.float32)
  pipeline._denormalize_latents = lambda x: x

  latents, trace = pipeline(
      prompt="pick up the cup",
      negative_prompt="",
      height=16,
      width=16,
      num_inference_steps=2,
      guidance_scale=2.0,
      output_type="latent",
  )
  assert latents.shape == (1, _TINY_CONFIG["in_channels"], 4, 4, 4)
  assert np.all(np.isfinite(np.asarray(latents)))
  assert "conditioning" in trace and "denoise_total" in trace
  assert pipeline.last_predicted_actions.shape == (4, 4, 3)
  assert os.path.isfile(actions_out)
  np.testing.assert_allclose(np.load(actions_out), pipeline.last_predicted_actions)


def test_scheduler_matches_reference():
  """Verifies FlaxFlowMatchScheduler sigmas, timesteps, and step match upstream."""
  ref_sched_mod = _load_ref_module("wan_va/utils/scheduler.py", "lingbot_ref_scheduler")
  torch = pytest.importorskip("torch")
  for shift, steps in [(5.0, 5), (1.0, 10)]:
    ref = ref_sched_mod.FlowMatchScheduler(shift=shift, sigma_min=0.0, extra_one_step=True)
    ref.set_timesteps(steps)
    ours = FlaxFlowMatchScheduler(shift=shift, sigma_min=0.0, extra_one_step=True, dtype=jnp.float32)
    state = ours.set_timesteps(ours.create_state(), num_inference_steps=steps)
    np.testing.assert_allclose(np.asarray(state.sigmas), ref.sigmas.numpy(), atol=1e-6, rtol=1e-6)
    np.testing.assert_allclose(np.asarray(state.timesteps), ref.timesteps.numpy(), atol=1e-5, rtol=1e-6)

    rng = np.random.default_rng(0)
    sample_np = rng.standard_normal((1, 8, 2, 4, 4)).astype(np.float32)
    out_np = rng.standard_normal((1, 8, 2, 4, 4)).astype(np.float32)
    t_val = float(state.timesteps[0])
    ref_next = ref.step(torch.from_numpy(out_np), t_val, torch.from_numpy(sample_np)).numpy()
    our_next = np.asarray(
        ours.step(
            state,
            jnp.asarray(out_np),
            jnp.asarray(t_val, dtype=jnp.float32),
            jnp.asarray(sample_np),
            return_dict=False,
        )[0]
    )
    np.testing.assert_allclose(our_next, ref_next, atol=1e-6, rtol=1e-6)


def test_converted_vs_pytorch_parity_with_kv_cache():
  """Converted tiny LingBot-VA matches upstream PyTorch across video, action, and multi-chunk KV cache."""
  torch = pytest.importorskip("torch")
  ref_model_mod = _load_ref_module("wan_va/modules/model.py", "lingbot_ref_model")
  ref_utils_mod = _load_ref_module("wan_va/utils/utils.py", "lingbot_ref_utils")

  torch.manual_seed(42)
  ref_model = ref_model_mod.WanTransformer3DModel(**_TINY_CONFIG, attn_mode="torch").float().eval()

  nnx_model = LingBotVATransformer(
      rngs=nnx.Rngs(0),
      dtype=jnp.float32,
      weights_dtype=jnp.float32,
      **_TINY_CONFIG,
  )
  converted_params = _convert_torch_state_dict(ref_model.state_dict(), _TINY_CONFIG)
  nnx.update(nnx_model, converted_params)

  b, c, f, h, w = 2, 8, 2, 4, 4
  act_c, act_h = 6, 3
  text_len, text_dim = 5, 32
  rng = np.random.default_rng(123)
  text_np = rng.standard_normal((b, text_len, text_dim)).astype(np.float32)

  # Set up KV caches on both sides (attn_window=6 -> 3 chunks capacity)
  latent_tok = (f * h * w) // 4
  action_tok = f * act_h
  ref_model.create_empty_cache("pos", 6, latent_tok, action_tok, device="cpu", dtype=torch.float32, batch_size=b)
  kv_cache = create_empty_kv_cache(
      num_layers=_TINY_CONFIG["num_layers"],
      batch_size=b,
      attn_window=6,
      latent_token_per_chunk=latent_tok,
      action_token_per_chunk=action_tok,
      num_heads=_TINY_CONFIG["num_attention_heads"],
      head_dim=_TINY_CONFIG["attention_head_dim"],
      dtype=jnp.float32,
  )

  with jax.default_matmul_precision("float32"), torch.no_grad():
    # Step 1: Video chunk 0 (read-only update_cache=0, then commit update_cache=1)
    vid0_np = rng.standard_normal((b, c, f, h, w)).astype(np.float32)
    t0_np = np.array([[0.0, 500.0], [0.0, 500.0]], dtype=np.float32)
    grid_v0_ref = ref_utils_mod.get_mesh_id(f, h // 2, w // 2, 0, 1, 0)[None].repeat(b, 1, 1)
    grid_v0_np = np.repeat(get_mesh_id(f, h // 2, w // 2, 0, 1, 0)[None], b, axis=0)
    np.testing.assert_allclose(grid_v0_np, grid_v0_ref.numpy(), atol=1e-6)

    for upd in (0, 1):
      ref_out = ref_model(
          {
              "noisy_latents": torch.from_numpy(vid0_np),
              "timesteps": torch.from_numpy(t0_np),
              "text_emb": torch.from_numpy(text_np),
              "grid_id": grid_v0_ref,
          },
          update_cache=upd,
          cache_name="pos",
          action_mode=False,
      ).numpy()
      jax_out, kv_cache = nnx_model(
          jnp.asarray(vid0_np),
          jnp.asarray(t0_np),
          jnp.asarray(text_np),
          jnp.asarray(grid_v0_np),
          action_mode=False,
          kv_cache=kv_cache,
          update_cache=upd,
      )
      np.testing.assert_allclose(np.asarray(jax_out), ref_out, atol=1e-4, rtol=1e-4)

    # Step 2: Action chunk 0 attending to cached video chunk 0 (commit update_cache=1)
    act0_np = rng.standard_normal((b, act_c, f, act_h, 1)).astype(np.float32)
    ta0_np = np.array([[0.0, 250.0], [0.0, 250.0]], dtype=np.float32)
    grid_a0_ref = ref_utils_mod.get_mesh_id(f, act_h, 1, 1, 1, 0, action=True)[None].repeat(b, 1, 1)
    grid_a0_np = np.repeat(get_mesh_id(f, act_h, 1, 1, 1, 0, action=True)[None], b, axis=0)

    ref_act_out = ref_model(
        {
            "noisy_latents": torch.from_numpy(act0_np),
            "timesteps": torch.from_numpy(ta0_np),
            "text_emb": torch.from_numpy(text_np),
            "grid_id": grid_a0_ref,
        },
        update_cache=1,
        cache_name="pos",
        action_mode=True,
    ).numpy()
    jax_act_out, kv_cache = nnx_model(
        jnp.asarray(act0_np),
        jnp.asarray(ta0_np),
        jnp.asarray(text_np),
        jnp.asarray(grid_a0_np),
        action_mode=True,
        kv_cache=kv_cache,
        update_cache=1,
    )
    np.testing.assert_allclose(np.asarray(jax_act_out), ref_act_out, atol=1e-4, rtol=1e-4)

    # Step 3: Video chunk 1 attending to cached video chunk 0 + action chunk 0
    vid1_np = rng.standard_normal((b, c, f, h, w)).astype(np.float32)
    t1_np = np.array([[750.0, 750.0], [750.0, 750.0]], dtype=np.float32)
    grid_v1_ref = ref_utils_mod.get_mesh_id(f, h // 2, w // 2, 0, 1, f)[None].repeat(b, 1, 1)
    grid_v1_np = np.repeat(get_mesh_id(f, h // 2, w // 2, 0, 1, f)[None], b, axis=0)

    ref_v1_out = ref_model(
        {
            "noisy_latents": torch.from_numpy(vid1_np),
            "timesteps": torch.from_numpy(t1_np),
            "text_emb": torch.from_numpy(text_np),
            "grid_id": grid_v1_ref,
        },
        update_cache=0,
        cache_name="pos",
        action_mode=False,
    ).numpy()
    jax_v1_out, _ = nnx_model(
        jnp.asarray(vid1_np),
        jnp.asarray(t1_np),
        jnp.asarray(text_np),
        jnp.asarray(grid_v1_np),
        action_mode=False,
        kv_cache=kv_cache,
        update_cache=0,
    )
    np.testing.assert_allclose(np.asarray(jax_v1_out), ref_v1_out, atol=1e-4, rtol=1e-4)
