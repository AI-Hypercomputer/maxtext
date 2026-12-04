# Copyright 2023–2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Motus trimodal UniDiffuser inference pipeline (Video + Action + Understanding).

Port of the flow-matching inference loop in `motus-robotics/Motus` (`models/motus.py`).
Supports three UniDiffuser dual-timestep `(tau_v, tau_a)` inference modes:
- `JOINT`: joint video + action denoising (`tau_v` and `tau_a` both step `1 -> 0`).
- `WORLD_MODEL`: future video prediction conditioned on clean actions (`tau_v: 1 -> 0`, `tau_a = 0`).
- `VLA`: action chunk generation conditioned on visual observations (`tau_v = 0`, `tau_a: 1 -> 0`).

Reuses the Wan 2.2 residual `AutoencoderKLWan`, device mesh, and VAE decode pass from `wan_pipeline`.
"""

import concurrent.futures
from functools import partial
import time
from typing import Optional, Tuple, Union

from flax import nnx
import jax
import jax.numpy as jnp
from jax.sharding import Mesh
import numpy as np

from maxtext.inference import aot_cache
from maxtext.m3.configs.diffusers_config import DiffusionConfig
from maxtext.m3.diffuser_pipelines.pipeline_utils import (
    DiffusionPipeline,
    Profiler,
    _restored_component,
    profiler_enabled,
)
from maxtext.m3.diffuser_pipelines.wan_pipeline import (
    WanPipeline,
    put_params_into_state,
    state_shardings,
    vae_decode_pass,
)
from maxtext.m3.models.motus import MotusMoTTransformer
from maxtext.m3.models.wan import (
    AutoencoderKLWan,
    AutoencoderKLWanCache,
    WAN_MESH_AXES,
    WanSharding,
)
from maxtext.m3.models.wan.utils_wan import create_wan_mesh, get_flash_block_sizes, get_precision
from maxtext.utils import max_logging

# Params kept in float32 regardless of `weights_dtype` (matches MOTUS_HF_TO_MAXTEXT.FP32_PARAM_KEYWORDS).
_FP32_PARAM_KEYWORDS = ("norm", "time_embedding", "time_projection", "modulation")

# Valid UniDiffuser inference modes.
SUPPORTED_MODES = ("JOINT", "WORLD_MODEL", "VLA")


def build_dual_timestep_schedule(
    num_inference_steps: int,
    mode: str = "JOINT",
    timestep_scale: float = 1000.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
  """Builds UniDiffuser dual-timestep schedules `(tau_v, dt_v, tau_a, dt_a)` for `mode`.

  Each returned array has length `num_inference_steps`. `tau_*` are scaled in `[0, timestep_scale]`
  for the transformer's sinusoidal time embedders; `dt_*` are Euler step sizes (`t_next - t <= 0`)
  in `[0, 1]` flow time.
  """
  if num_inference_steps < 1:
    raise ValueError(f"num_inference_steps must be >= 1, got {num_inference_steps}.")
  mode_upper = mode.upper()
  if mode_upper not in SUPPORTED_MODES:
    raise ValueError(f"Unsupported Motus mode {mode!r}; expected one of {SUPPORTED_MODES}.")

  grid = np.linspace(1.0, 0.0, num_inference_steps + 1, dtype=np.float32)
  t_curr = grid[:-1]
  dt = grid[1:] - grid[:-1]  # negative: stepping from noise (1.0) to clean (0.0)
  zeros = np.zeros_like(t_curr)

  if mode_upper == "JOINT":
    return t_curr * timestep_scale, dt, t_curr * timestep_scale, dt
  if mode_upper == "WORLD_MODEL":
    return t_curr * timestep_scale, dt, zeros, zeros
  # VLA mode: video fixed at tau_v = 0, action denoises 1 -> 0.
  return zeros, zeros, t_curr * timestep_scale, dt


@aot_cache.cached_jit
def motus_forward_pass(
    graphdef,
    sharded_state,
    rest_of_state,
    video_latent,
    video_timestep,
    action_latent,
    action_timestep,
    state_tokens,
    t5_context,
    und_features,
):
  """Single jitted MotusMoTTransformer forward pass returning float32 `(video_vel, action_vel)`."""
  model = nnx.merge(graphdef, sharded_state, rest_of_state)
  v_vel, a_vel = model(
      video_latent=video_latent,
      video_timestep=video_timestep,
      action_latent=action_latent,
      action_timestep=action_timestep,
      state_tokens=state_tokens,
      t5_context=t5_context,
      und_features=und_features,
  )
  return v_vel.astype(jnp.float32), None if a_vel is None else a_vel.astype(jnp.float32)


def _cast_param(path, x, weights_dtype):
  path_str = "/".join(str(getattr(k, "key", k)) for k in path).lower()
  dtype = jnp.float32 if any(k in path_str for k in _FP32_PARAM_KEYWORDS) else weights_dtype
  return x if x.dtype == np.dtype(dtype) else x.astype(dtype)


def _motus_model_kwargs(config: DiffusionConfig) -> dict:
  """Runtime (sharding / dtype / attention) constructor arguments from the run config."""
  return {
      "sharding": WanSharding.from_rules(config.logical_axis_rules, WAN_MESH_AXES),
      "dtype": config.activations_dtype,
      "weights_dtype": config.weights_dtype,
      "precision": get_precision(config),
      "attention": config.attention,
      "flash_block_sizes": get_flash_block_sizes(config),
      "flash_min_seq_length": config.flash_min_seq_length,
      "mask_padding_tokens": config.mask_padding_tokens,
  }


class MotusPipeline(DiffusionPipeline):
  """Trimodal UniDiffuser pipeline for Motus (`model_name: motus`).

  Components:
  - `transformer`: `MotusMoTTransformer` (Wan2.2 Video Expert + Action Expert + Understanding Expert)
  - `vae`: Wan 2.2 residual `AutoencoderKLWan` (shared with `WanPipeline`)
  """

  def __init__(
      self,
      transformer: Optional[MotusMoTTransformer],
      vae: Optional[AutoencoderKLWan],
      vae_cache: Optional[AutoencoderKLWanCache],
      devices_array: np.ndarray,
      mesh: Mesh,
      config: DiffusionConfig,
      vae_mesh: Optional[Mesh] = None,
  ):
    self.transformer = transformer
    self.vae = vae
    self.vae_cache = vae_cache
    self.devices_array = devices_array
    self.mesh = mesh
    self.vae_mesh = vae_mesh or mesh
    self.config = config
    self.model_name = config.model_name
    self.vae_scale_factor_temporal = getattr(vae, "scale_factor_temporal", None) or 4
    self.vae_scale_factor_spatial = getattr(vae, "scale_factor_spatial", None) or 16

  # ----------------------------------------------------------------------------
  # Loading
  # ----------------------------------------------------------------------------

  @classmethod
  def load_transformer(cls, mesh: Mesh, config: DiffusionConfig, restored_checkpoint) -> MotusMoTTransformer:
    """Builds `MotusMoTTransformer` abstractly and places checkpoint params onto `mesh` shardings."""
    checkpoint_state, model_config = _restored_component(restored_checkpoint, "transformer", MotusMoTTransformer)
    model_config = {**model_config, **_motus_model_kwargs(config)}
    with jax.set_mesh(mesh):
      model = nnx.eval_shape(lambda: MotusMoTTransformer(**model_config, rngs=nnx.Rngs(0)))
      graphdef, state, rest_of_state = nnx.split(model, nnx.Param, ...)
      shardings = dict(nnx.to_flat_state(state_shardings(state, mesh)))
      state = dict(nnx.to_flat_state(state))
      weights_dtype = jnp.dtype(config.weights_dtype)
      params = jax.tree_util.tree_map_with_path(partial(_cast_param, weights_dtype=weights_dtype), checkpoint_state)
      state = put_params_into_state(state, params, shardings, mesh, restored_checkpoint=True, subfolder="transformer")
      return nnx.merge(graphdef, nnx.from_flat_state(state), rest_of_state)

  @classmethod
  def _load_and_init(
      cls,
      config: DiffusionConfig,
      restored_checkpoint=None,
      load_vae=True,
      load_text_encoder=False,
      load_transformer=True,
      load_scheduler=False,
  ):
    del load_text_encoder, load_scheduler
    executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    common_future = executor.submit(
        WanPipeline._create_common_components,  # pylint: disable=protected-access
        config,
        restored_checkpoint=restored_checkpoint,
        load_vae=load_vae,
        load_text_encoder=False,
        load_scheduler=False,
    )
    transformer = None
    try:
      if load_transformer:
        transformer = cls.load_transformer(create_wan_mesh(config), config, restored_checkpoint)
      common = common_future.result()
    finally:
      executor.shutdown(wait=True)

    pipeline = cls(
        transformer=transformer,
        vae=common["vae"],
        vae_cache=common["vae_cache"],
        devices_array=common["devices_array"],
        mesh=common["mesh"],
        vae_mesh=common["vae_mesh"],
        config=config,
    )
    return pipeline, transformer

  # ----------------------------------------------------------------------------
  # Helpers & Generation
  # ----------------------------------------------------------------------------

  def _align_video_size(self, height: int, width: int) -> Tuple[int, int]:
    """Rounds `(height, width)` down to multiples of `vae_scale_factor_spatial * patch_size`."""
    patch_h = self.transformer.patch_size[1] if self.transformer is not None else 2
    patch_w = self.transformer.patch_size[2] if self.transformer is not None else 2
    step_h = self.vae_scale_factor_spatial * patch_h
    step_w = self.vae_scale_factor_spatial * patch_w
    aligned_h = max(step_h, (height // step_h) * step_h)
    aligned_w = max(step_w, (width // step_w) * step_w)
    if (aligned_h, aligned_w) != (height, width):
      max_logging.log(
          f"MotusPipeline: aligning video size ({height}, {width}) -> ({aligned_h}, {aligned_w}) "
          f"(step=({step_h}, {step_w}))."
      )
    return aligned_h, aligned_w

  def prepare_latents(
      self,
      batch_size: int,
      num_frames: int,
      height: int,
      width: int,
      seed: Optional[int] = None,
  ) -> Tuple[jax.Array, jax.Array]:
    """Initializes float32 Gaussian `(video_latent, action_latent)` from `seed`."""
    rng_seed = self.config.seed if seed is None else seed
    k_vid, k_act = jax.random.split(jax.random.key(rng_seed))
    t_lat = (num_frames - 1) // self.vae_scale_factor_temporal + 1
    h_lat = height // self.vae_scale_factor_spatial
    w_lat = width // self.vae_scale_factor_spatial
    video_shape = (batch_size, self.transformer.in_channels, t_lat, h_lat, w_lat)
    action_shape = (batch_size, self.transformer.action_chunk_size, self.transformer.action_dim)
    video_latent = jax.random.normal(k_vid, video_shape, dtype=jnp.float32)
    action_latent = jax.random.normal(k_act, action_shape, dtype=jnp.float32)
    return video_latent, action_latent

  def _denormalize_latents(self, latents: jax.Array) -> jax.Array:
    mean = jnp.asarray(self.vae.latents_mean, jnp.float32).reshape(1, -1, 1, 1, 1)
    std = jnp.asarray(self.vae.latents_std, jnp.float32).reshape(1, -1, 1, 1, 1)
    return latents.astype(jnp.float32) * std + mean

  def _decode_latents_to_video(self, latents: jax.Array, trace: dict) -> np.ndarray:
    """Decodes normalized `(B, C, T', H', W')` latents -> uint8 `(B, T, H, W, 3)` video."""
    t_start = time.perf_counter()
    with jax.set_mesh(self.vae_mesh):
      graphdef, state, rest_of_state = nnx.split(self.vae, nnx.Param, ...)
      video = vae_decode_pass(graphdef, state, rest_of_state, self._denormalize_latents(latents))
      video.block_until_ready()
    trace["vae_decode_tpu"] = time.perf_counter() - t_start
    return np.asarray(video)

  def denoise(
      self,
      video_latent: jax.Array,
      action_latent: Optional[jax.Array] = None,
      state_tokens: Optional[jax.Array] = None,
      condition_frame_latent: Optional[jax.Array] = None,
      t5_context: Optional[jax.Array] = None,
      und_features: Optional[jax.Array] = None,
      num_inference_steps: int = 10,
      mode: Optional[str] = None,
      video_timesteps: Optional[np.ndarray] = None,
      action_timesteps: Optional[np.ndarray] = None,
  ) -> Tuple[jax.Array, Optional[jax.Array]]:
    """UniDiffuser dual-timestep Euler flow-matching denoising loop."""
    active_mode = (mode or getattr(self.config, "model_type", "JOINT")).upper()
    if video_timesteps is None or action_timesteps is None:
      tau_v, dt_v, tau_a, dt_a = build_dual_timestep_schedule(num_inference_steps, mode=active_mode)
    else:
      tau_v = np.asarray(video_timesteps, dtype=np.float32)
      tau_a = np.asarray(action_timesteps, dtype=np.float32)
      num_inference_steps = len(tau_v)
      dt_v = np.full(num_inference_steps, -1.0 / max(num_inference_steps, 1), dtype=np.float32)
      dt_a = np.full(num_inference_steps, -1.0 / max(num_inference_steps, 1), dtype=np.float32)

    if condition_frame_latent is not None:
      video_latent = video_latent.at[:, :, 0:1].set(condition_frame_latent.astype(video_latent.dtype))

    batch_size = video_latent.shape[0]
    graphdef, state, rest_of_state = nnx.split(self.transformer, nnx.Param, ...)
    forward = partial(motus_forward_pass, graphdef, state, rest_of_state)

    skip_steps = getattr(self.config, "skip_first_n_steps_for_profiler", 1)
    prof_steps = getattr(self.config, "profiler_steps", 1)
    first_prof = min(skip_steps, max(num_inference_steps - 1, 0))
    last_prof = min(first_prof + prof_steps - 1, max(num_inference_steps - 1, 0))
    profiler = None

    for step in range(num_inference_steps):
      if profiler_enabled(self.config) and step == first_prof:
        profiler = Profiler(self.config)
        profiler.start()

      t_v_arr = jnp.full((batch_size,), float(tau_v[step]), dtype=jnp.float32)
      t_a_arr = jnp.full((batch_size,), float(tau_a[step]), dtype=jnp.float32)
      v_vel, a_vel = forward(
          video_latent,
          t_v_arr,
          action_latent,
          t_a_arr,
          state_tokens,
          t5_context,
          und_features,
      )

      if dt_v[step] != 0.0:
        video_latent = video_latent + v_vel * float(dt_v[step])
        if condition_frame_latent is not None:
          video_latent = video_latent.at[:, :, 0:1].set(condition_frame_latent.astype(video_latent.dtype))

      if action_latent is not None and a_vel is not None and dt_a[step] != 0.0:
        action_latent = action_latent + a_vel * float(dt_a[step])

      if profiler is not None and step == last_prof:
        video_latent.block_until_ready()
        profiler.stop()
        profiler = None

    return video_latent, action_latent

  def __call__(
      self,
      prompt: Optional[Union[str, list]] = None,
      negative_prompt: Optional[Union[str, list]] = None,
      height: Optional[int] = None,
      width: Optional[int] = None,
      num_frames: Optional[int] = None,
      num_inference_steps: Optional[int] = None,
      state_tokens: Optional[jax.Array] = None,
      condition_frame_latent: Optional[jax.Array] = None,
      t5_context: Optional[jax.Array] = None,
      und_features: Optional[jax.Array] = None,
      action_latent: Optional[jax.Array] = None,
      mode: Optional[str] = None,
      return_actions: bool = False,
      **unused_kwargs,
  ):
    """Runs Motus inference and decodes video frames (and optionally returns predicted actions)."""
    del negative_prompt, unused_kwargs
    height = self.config.height if height is None else height
    width = self.config.width if width is None else width
    num_frames = self.config.num_frames if num_frames is None else num_frames
    num_inference_steps = self.config.num_inference_steps if num_inference_steps is None else num_inference_steps
    height, width = self._align_video_size(height, width)

    if isinstance(prompt, list):
      batch_size = len(prompt)
    elif state_tokens is not None:
      batch_size = state_tokens.shape[0]
    else:
      batch_size = 1

    video_latent, init_action_latent = self.prepare_latents(batch_size, num_frames, height, width)
    if action_latent is None:
      action_latent = init_action_latent
    if state_tokens is None and self.transformer.training_mode != "pretrain":
      state_tokens = jnp.zeros((batch_size, 1, self.transformer.state_dim), dtype=jnp.float32)

    with jax.set_mesh(self.mesh):
      video_latent, pred_actions = self.denoise(
          video_latent=video_latent,
          action_latent=action_latent,
          state_tokens=state_tokens,
          condition_frame_latent=condition_frame_latent,
          t5_context=t5_context,
          und_features=und_features,
          num_inference_steps=num_inference_steps,
          mode=mode,
      )

    videos = None
    if self.vae is not None:
      trace = {}
      videos = self._decode_latents_to_video(video_latent, trace)

    if return_actions:
      return videos, None if pred_actions is None else np.asarray(pred_actions)
    return videos
