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

"""LingBot-VA image-to-video-and-action (`i2va`) inference pipeline in MaxText-M3."""

import concurrent.futures
from functools import partial
import os
import time
from typing import List, Optional, Sequence, Union

from flax import nnx
import jax
import jax.numpy as jnp
from maxtext.checkpoint_conversion.utils.param_mapping import DIFFUSER_TO_MAXTEXT
from maxtext.inference import aot_cache
from maxtext.m3.configs.diffusers_config import DiffusionConfig
from maxtext.m3.diffuser_pipelines.pipeline_utils import (
    KVCacheUpdateMode,
    _restored_component,
    create_empty_kv_cache,
    denoise_flow_chunk,
    merge_component_config,
)
from maxtext.m3.diffuser_pipelines.wan_pipeline import (
    WanPipeline,
    cast_with_exclusion,
    put_params_into_state,
    state_shardings,
    vae_encode_pass,
)
from maxtext.m3.models.diffuser_schedulers.scheduling_flow_match import FlaxFlowMatchScheduler
from maxtext.m3.models.lingbot_va import (
    LingBotVATransformer,
    data_seq_to_patch,
    get_mesh_id,
)
from maxtext.m3.models.wan import WanSharding
from maxtext.m3.models.wan.utils_wan import WAN_MESH_AXES, create_wan_mesh
from maxtext.utils import max_logging
import numpy as np
from PIL import Image


@partial(aot_cache.cached_jit, static_argnames=("action_mode", "update_cache"))
def _transformer_step(
    graphdef,
    state,
    rest_of_state,
    noisy_latents: jax.Array,
    timesteps: jax.Array,
    text_emb: jax.Array,
    grid_id: jax.Array,
    kv_cache,
    *,
    action_mode: bool,
    update_cache: int,
):
  """Runs one JIT-compiled video or action transformer step with functional KV cache."""
  model = nnx.merge(graphdef, state, rest_of_state)
  return model(
      noisy_latents,
      timesteps,
      text_emb,
      grid_id,
      action_mode=action_mode,
      kv_cache=kv_cache,
      update_cache=update_cache,
  )


class LingBotVAPipeline(WanPipeline):
  """Autoregressive chunked image-to-video-and-action (`I2VA`) pipeline for LingBot-VA."""

  def __init__(
      self,
      config: DiffusionConfig,
      transformer: Optional[LingBotVATransformer],
      **kwargs,
  ):
    super().__init__(config=config, **kwargs)
    self.transformer = transformer
    self.video_scheduler = FlaxFlowMatchScheduler(
        shift=float(config.scheduler.flow_shift),
        sigma_min=0.0,
        extra_one_step=True,
        dtype=jnp.float32,
    )
    self.action_scheduler = FlaxFlowMatchScheduler(
        shift=float(config.scheduler.action_flow_shift),
        sigma_min=0.0,
        extra_one_step=True,
        dtype=jnp.float32,
    )
    self.last_predicted_actions: Optional[np.ndarray] = None

  def _get_num_channel_latents(self) -> int:
    if self.vae is not None and hasattr(self.vae, "z_dim"):
      return self.vae.z_dim
    return self.transformer.out_channels if self.transformer is not None else 48

  @classmethod
  def load_lingbot_transformer(
      cls,
      mesh: jax.sharding.Mesh,
      config: DiffusionConfig,
      restored_checkpoint=None,
      subfolder: str = "transformer",
  ) -> LingBotVATransformer:
    """Builds `LingBotVATransformer` abstractly and loads sharded weights from an Orbax checkpoint."""
    t_start = time.perf_counter()
    params, model_config = _restored_component(restored_checkpoint, subfolder, LingBotVATransformer)
    init_kwargs = merge_component_config(LingBotVATransformer, dict(config.transformer), model_config)
    init_kwargs["dtype"] = jnp.dtype(config.transformer.activations_dtype)
    init_kwargs["weights_dtype"] = jnp.dtype(config.transformer.weights_dtype)
    init_kwargs["sharding"] = WanSharding.from_rules(config.device.logical_axis_rules, WAN_MESH_AXES)
    with jax.set_mesh(mesh):
      model = nnx.eval_shape(lambda: LingBotVATransformer(rngs=nnx.Rngs(0), **init_kwargs))
      graphdef, state, rest_of_state = nnx.split(model, nnx.Param, ...)
      logical_sharding = dict(nnx.to_flat_state(state_shardings(state, mesh)))
      flat_state = dict(nnx.to_flat_state(state))
    fp32_keywords = DIFFUSER_TO_MAXTEXT.from_config(config).FP32_PARAM_KEYWORDS
    params = jax.tree_util.tree_map_with_path(
        lambda path, x: cast_with_exclusion(
            path,
            x,
            jnp.dtype(config.transformer.weights_dtype),
            extra_exclusions=fp32_keywords,
        ),
        params,
    )
    flat_state = put_params_into_state(
        flat_state,
        params,
        logical_sharding,
        mesh,
        restored_checkpoint=restored_checkpoint,
        subfolder=subfolder,
    )
    model = nnx.merge(graphdef, nnx.from_flat_state(flat_state), rest_of_state)
    max_logging.log(f"Loaded LingBotVATransformer in {time.perf_counter() - t_start:.1f}s")
    return model

  @classmethod
  def _load_and_init(
      cls,
      config: DiffusionConfig,
      restored_checkpoint=None,
      load_vae: bool = True,
      load_text_encoder: bool = True,
      load_transformer: bool = True,
      load_scheduler: bool = False,
  ):
    del load_scheduler
    common_executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    common_future = common_executor.submit(
        cls._create_common_components,
        config,
        restored_checkpoint=restored_checkpoint,
        load_vae=load_vae,
        load_text_encoder=load_text_encoder,
        load_scheduler=False,
    )
    transformer = None
    try:
      if load_transformer:
        mesh = create_wan_mesh(config.device)
        transformer = cls.load_lingbot_transformer(
            mesh=mesh,
            config=config,
            restored_checkpoint=restored_checkpoint,
            subfolder="transformer",
        )
      common_components = common_future.result()
    finally:
      common_executor.shutdown(wait=True)

    pipeline = cls(
        tokenizer=common_components["tokenizer"],
        text_encoder=common_components["text_encoder"],
        transformer=transformer,
        vae=common_components["vae"],
        vae_cache=common_components["vae_cache"],
        scheduler=None,
        scheduler_state=None,
        devices_array=common_components["devices_array"],
        mesh=common_components["mesh"],
        vae_mesh=common_components["vae_mesh"],
        image_processor=common_components["image_processor"],
        image_encoder=common_components["image_encoder"],
        config=config,
    )
    return pipeline, transformer

  def _load_init_camera_frames(
      self,
      height: int,
      width: int,
      obs_cam_keys: Sequence[str],
      input_img_path: str = "",
      image_path: str = "",
  ) -> List[np.ndarray]:
    """Loads initial RGB camera frames resized to `(height, width)` in `[-1, 1]`."""
    frames = []
    for cam_key in obs_cam_keys:
      img = None
      if input_img_path and os.path.isdir(input_img_path):
        candidate = os.path.join(input_img_path, f"{cam_key}.png")
        if os.path.isfile(candidate):
          img = Image.open(candidate).convert("RGB")
      elif image_path and os.path.isfile(image_path):
        img = Image.open(image_path).convert("RGB")
      if img is None:
        yy, xx = np.meshgrid(
            np.linspace(0, 255, height, dtype=np.uint8),
            np.linspace(0, 255, width, dtype=np.uint8),
            indexing="ij",
        )
        arr = np.stack([xx, yy, np.full_like(xx, 128)], axis=-1)
        img = Image.fromarray(arr, mode="RGB")
      img = img.resize((width, height), resample=Image.BILINEAR)
      arr = np.asarray(img, dtype=np.float32) / 255.0 * 2.0 - 1.0  # (H, W, 3)
      frames.append(arr)
    return frames

  def _encode_init_obs(
      self,
      height: int,
      width: int,
      obs_cam_keys: Sequence[str],
      input_img_path: str = "",
      image_path: str = "",
  ) -> jax.Array:
    """Encodes initial camera frames via `AutoencoderKLWan` and concatenates along width."""
    frames = self._load_init_camera_frames(height, width, obs_cam_keys, input_img_path, image_path)
    vae_dtype = getattr(self.vae, "dtype", jnp.float32)
    act_dtype = jnp.dtype(self.config.transformer.activations_dtype)
    latents_mean = jnp.asarray(self.vae.latents_mean, dtype=jnp.float32).reshape(1, 1, 1, 1, self.vae.z_dim)
    latents_std = jnp.asarray(self.vae.latents_std, dtype=jnp.float32).reshape(1, 1, 1, 1, self.vae.z_dim)

    cam_latents = []
    with jax.set_mesh(self.vae_mesh):
      graphdef, state, rest_of_state = nnx.split(self.vae, nnx.Param, ...)
      for frame in frames:
        video_in = jnp.asarray(np.transpose(frame, (2, 0, 1))[None, :, None, :, :], dtype=vae_dtype)
        enc = vae_encode_pass(graphdef, state, rest_of_state, video_in)
        enc_norm = ((enc.astype(jnp.float32) - latents_mean) / latents_std).astype(act_dtype)
        cam_latents.append(jnp.transpose(enc_norm, (0, 4, 1, 2, 3)))  # (1, z_dim, 1, H_lat, W_lat)
    return jnp.concatenate(cam_latents, axis=-1)

  def _postprocess_actions(self, actions: np.ndarray) -> np.ndarray:
    """Denormalizes predicted actions `(1, action_dim, F, action_per_frame, 1)` using `norm_stat` if configured."""
    act = actions[0, :, :, :, 0]  # (C, F, H)
    norm_stat = self.config.pipeline.norm_stat
    if norm_stat and "q01" in norm_stat and "q99" in norm_stat:
      q01 = np.asarray(norm_stat["q01"], dtype=np.float32).reshape(-1, 1, 1)
      q99 = np.asarray(norm_stat["q99"], dtype=np.float32).reshape(-1, 1, 1)
      act = (act + 1.0) / 2.0 * (q99 - q01 + 1e-6) + q01
    used_ids = self.config.pipeline.used_action_channel_ids
    if used_ids:
      act = act[list(used_ids)]
    return act

  def step_chunk(
      self,
      *,
      chunk_id: int,
      rng: jax.Array,
      graphdef,
      state,
      rest_of_state,
      text_emb_cfg: jax.Array,
      kv_cache,
      video_sched_state,
      action_sched_state,
      video_timesteps: np.ndarray,
      action_timesteps: np.ndarray,
      action_mask: jax.Array,
      latent_height: int,
      latent_width: int,
      guidance_scale: float,
      action_guidance_scale: float,
      use_cfg: bool,
      init_latent: Optional[jax.Array] = None,
      commit_mode: int = KVCacheUpdateMode.COMMIT_PRED,
  ):
    """Denoises one `(video_chunk, action_chunk)` pair and commits both into `kv_cache`."""
    pipe_cfg = self.config.pipeline
    frame_chunk_size = int(pipe_cfg.frame_chunk_size)
    action_per_frame = int(pipe_cfg.action_per_frame)
    action_dim = int(self.transformer.action_dim)
    patch_size = self.transformer.patch_size
    act_dtype = jnp.dtype(self.config.transformer.activations_dtype)
    batch_cfg = 2 if use_cfg else 1
    frame_st_id = chunk_id * frame_chunk_size

    next_rng, k_vid, k_act = jax.random.split(rng, 3)
    latents = jax.random.normal(
        k_vid, (1, self.transformer.in_channels, frame_chunk_size, latent_height, latent_width), dtype=act_dtype
    )
    actions = jax.random.normal(k_act, (1, action_dim, frame_chunk_size, action_per_frame, 1), dtype=act_dtype)

    vid_grid = jnp.asarray(
        get_mesh_id(
            frame_chunk_size // patch_size[0],
            latent_height // patch_size[1],
            latent_width // patch_size[2],
            t=0,
            f_w=1,
            f_shift=frame_st_id,
            action=False,
        )
    )[None]
    act_grid = jnp.asarray(
        get_mesh_id(
            frame_chunk_size,
            action_per_frame,
            1,
            t=1,
            f_w=1,
            f_shift=frame_st_id,
            action=True,
        )
    )[None]
    vid_grid_cfg = jnp.repeat(vid_grid, 2, axis=0) if use_cfg else vid_grid
    act_grid_cfg = jnp.repeat(act_grid, 2, axis=0) if use_cfg else act_grid

    def _video_step(lat_cfg, t_cfg, cache, last_step):
      return _transformer_step(
          graphdef,
          state,
          rest_of_state,
          lat_cfg,
          t_cfg,
          text_emb_cfg,
          vid_grid_cfg,
          cache,
          action_mode=False,
          update_cache=commit_mode if last_step else KVCacheUpdateMode.READ_ONLY,
      )

    latents, kv_cache = denoise_flow_chunk(
        latents=latents,
        timesteps=video_timesteps,
        step_fn=_video_step,
        scheduler=self.video_scheduler,
        scheduler_state=video_sched_state,
        kv_cache=kv_cache,
        guidance_scale=guidance_scale,
        use_cfg=use_cfg,
        pred_to_latent_fn=lambda p: data_seq_to_patch(
            patch_size, p, frame_chunk_size, latent_height, latent_width, batch_size=batch_cfg
        ),
        cond_frame=init_latent[:, :, 0:1] if (frame_st_id == 0 and init_latent is not None) else None,
    )

    def _action_step(act_cfg, t_cfg, cache, last_step):
      return _transformer_step(
          graphdef,
          state,
          rest_of_state,
          act_cfg,
          t_cfg,
          text_emb_cfg,
          act_grid_cfg,
          cache,
          action_mode=True,
          update_cache=commit_mode if last_step else KVCacheUpdateMode.READ_ONLY,
      )

    action_cond = jnp.zeros((1, action_dim, 1, action_per_frame, 1), dtype=act_dtype) if frame_st_id == 0 else None
    actions, kv_cache = denoise_flow_chunk(
        latents=actions,
        timesteps=action_timesteps,
        step_fn=_action_step,
        scheduler=self.action_scheduler,
        scheduler_state=action_sched_state,
        kv_cache=kv_cache,
        guidance_scale=action_guidance_scale,
        use_cfg=use_cfg,
        pred_to_latent_fn=lambda p: jnp.transpose(
            p.reshape(batch_cfg, frame_chunk_size, action_per_frame, action_dim), (0, 3, 1, 2)
        )[..., None],
        cond_frame=action_cond,
        input_mask=action_mask,
    )
    return latents, actions, kv_cache, next_rng

  def __call__(
      self,
      prompt: Union[str, List[str]] = None,
      negative_prompt: Optional[Union[str, List[str]]] = None,
      height: int = 256,
      width: int = 256,
      num_frames: int = 40,
      num_inference_steps: int = 5,
      guidance_scale: float = 5.0,
      num_videos_per_prompt: int = 1,
      max_sequence_length: Optional[int] = None,
      output_type: str = "np",
      use_cfg_cache: bool = False,
      use_magcache: bool = False,
      use_kv_cache: bool = False,
      **unused_kwargs,
  ):
    del num_frames, unused_kwargs
    if use_cfg_cache or use_magcache or use_kv_cache:
      raise NotImplementedError("LingBotVAPipeline does not support use_cfg_cache, use_magcache, or use_kv_cache.")
    if num_videos_per_prompt != 1:
      raise ValueError(f"LingBotVAPipeline only supports num_videos_per_prompt=1, got {num_videos_per_prompt}.")
    if isinstance(prompt, list) and len(prompt) != 1:
      raise ValueError(f"LingBotVAPipeline expects a single prompt, got {len(prompt)} prompts.")
    if isinstance(negative_prompt, list) and len(negative_prompt) != 1:
      raise ValueError(f"LingBotVAPipeline expects a single negative_prompt, got {len(negative_prompt)}.")

    trace = {}
    config = self.config
    pipe_cfg = config.pipeline
    sched_cfg = config.scheduler
    act_dtype = jnp.dtype(config.transformer.activations_dtype)

    obs_cam_keys = tuple(pipe_cfg.obs_cam_keys)
    frame_chunk_size = int(pipe_cfg.frame_chunk_size)
    num_chunks = int(pipe_cfg.num_chunks_to_infer)
    attn_window = int(pipe_cfg.attn_window)
    action_per_frame = int(pipe_cfg.action_per_frame)
    action_dim = int(self.transformer.action_dim)
    action_steps = int(sched_cfg.action_num_inference_steps)
    action_guidance_scale = float(sched_cfg.action_guidance_scale)
    input_img_path = str(pipe_cfg.input_img_path or "")
    image_path = str(pipe_cfg.image_path or "")

    # During sample.py's zero-execution warmup, trace 1 chunk with 2 steps to compile all shapes quickly.
    if aot_cache.in_warmup():
      num_chunks = 1
      action_steps = min(2, action_steps)

    use_cfg = (guidance_scale > 1.0) or (action_guidance_scale > 1.0)
    batch_cfg = 2 if use_cfg else 1

    # 1. Encode prompts
    t_cond = time.perf_counter()
    prompt_one = [prompt[0]] if isinstance(prompt, list) else [prompt or pipe_cfg.prompt]
    neg_one = [negative_prompt[0]] if isinstance(negative_prompt, list) else [negative_prompt or ""]
    prompt_embeds, negative_prompt_embeds = self.encode_prompt(
        prompt=prompt_one,
        negative_prompt=neg_one if use_cfg else None,
        num_videos_per_prompt=num_videos_per_prompt,
        max_sequence_length=max_sequence_length or config.text_encoder.max_sequence_length,
    )
    prompt_embeds = prompt_embeds.astype(act_dtype)
    if use_cfg:
      negative_prompt_embeds = negative_prompt_embeds.astype(act_dtype)
      text_emb_cfg = jnp.concatenate([prompt_embeds, negative_prompt_embeds], axis=0)
    else:
      text_emb_cfg = prompt_embeds

    # 2. Encode initial observation image(s)
    init_latent = self._encode_init_obs(
        height=height,
        width=width,
        obs_cam_keys=obs_cam_keys,
        input_img_path=input_img_path,
        image_path=image_path,
    )
    latent_height = init_latent.shape[-2]
    latent_width = init_latent.shape[-1]
    trace["conditioning"] = time.perf_counter() - t_cond

    # 3. Allocate functional KV cache
    patch_size = self.transformer.patch_size
    latent_tokens_per_chunk = (frame_chunk_size * latent_height * latent_width) // (
        patch_size[0] * patch_size[1] * patch_size[2]
    )
    action_tokens_per_chunk = frame_chunk_size * action_per_frame
    kv_cache = create_empty_kv_cache(
        num_layers=self.transformer.num_layers,
        batch_size=batch_cfg,
        attn_window=attn_window,
        latent_token_per_chunk=latent_tokens_per_chunk,
        action_token_per_chunk=action_tokens_per_chunk,
        num_heads=self.transformer.num_attention_heads,
        head_dim=self.transformer.attention_head_dim,
        dtype=act_dtype,
    )

    used_action_ids = pipe_cfg.used_action_channel_ids
    if used_action_ids:
      action_mask_np = np.zeros((action_dim,), dtype=np.bool_)
      action_mask_np[list(used_action_ids)] = True
      action_mask = jnp.asarray(action_mask_np).reshape(1, action_dim, 1, 1, 1)
    else:
      action_mask = jnp.ones((1, action_dim, 1, 1, 1), dtype=jnp.bool_)

    video_sched_state = self.video_scheduler.set_timesteps(
        self.video_scheduler.create_state(), num_inference_steps=num_inference_steps
    )
    action_sched_state = self.action_scheduler.set_timesteps(
        self.action_scheduler.create_state(), num_inference_steps=action_steps
    )
    video_timesteps = np.append(np.asarray(video_sched_state.timesteps), np.float32(0.0))
    action_timesteps = np.append(np.asarray(action_sched_state.timesteps), np.float32(0.0))

    graphdef, state, rest_of_state = nnx.split(self.transformer, nnx.Param, ...)
    rng = jax.random.key(config.trainer.seed)
    pred_latents_list = []
    pred_actions_list = []

    t_denoise = time.perf_counter()
    with jax.set_mesh(self.mesh):
      for chunk_id in range(num_chunks):
        latents, actions, kv_cache, rng = self.step_chunk(
            chunk_id=chunk_id,
            rng=rng,
            graphdef=graphdef,
            state=state,
            rest_of_state=rest_of_state,
            text_emb_cfg=text_emb_cfg,
            kv_cache=kv_cache,
            video_sched_state=video_sched_state,
            action_sched_state=action_sched_state,
            video_timesteps=video_timesteps,
            action_timesteps=action_timesteps,
            action_mask=action_mask,
            latent_height=latent_height,
            latent_width=latent_width,
            guidance_scale=guidance_scale,
            action_guidance_scale=action_guidance_scale,
            use_cfg=use_cfg,
            init_latent=init_latent,
        )
        pred_latents_list.append(latents)
        pred_actions_list.append(actions)

      pred_latents = jnp.concatenate(pred_latents_list, axis=2)
      pred_latents = self._denormalize_latents(pred_latents)
      pred_actions = jnp.concatenate(pred_actions_list, axis=2)
      pred_latents.block_until_ready()
    trace["denoise_total"] = time.perf_counter() - t_denoise

    self.last_predicted_actions = self._postprocess_actions(np.asarray(pred_actions, dtype=np.float32))
    save_actions_path = pipe_cfg.save_actions_path
    if save_actions_path and not aot_cache.in_warmup() and jax.process_index() == 0:
      np.save(save_actions_path, self.last_predicted_actions)
      max_logging.log(f"Saved predicted actions {self.last_predicted_actions.shape} to {save_actions_path}")

    if output_type == "latent":
      return pred_latents, trace

    t_decode = time.perf_counter()
    video = self._decode_latents_to_video(pred_latents, trace=trace)
    trace["vae_decode"] = time.perf_counter() - t_decode
    return video, trace
