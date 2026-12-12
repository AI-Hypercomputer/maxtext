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

"""Wan 2.2 Speech-to-Video (S2V) inference pipeline (Flax NNX)."""

from functools import partial
import time
from typing import List, Optional, Tuple, Union

from flax import nnx
import jax
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
from maxtext.checkpoint_conversion.utils.param_mapping import WAN2_2_S2V_HF_TO_MAXTEXT
from maxtext.inference import aot_cache
from maxtext.m3.configs.diffusers_config import DiffusionConfig
from maxtext.m3.diffuser_pipelines.pipeline_utils import (
    _restored_component,
    load_conditioning_audio,
    merge_transformer_config,
)
from maxtext.m3.diffuser_pipelines.wan_pipeline import (
    WanPipeline,
    cast_with_exclusion,
    put_params_into_state,
    state_shardings,
    vae_encode_pass,
)
from maxtext.m3.models.diffuser_schedulers.scheduling_unipc_multistep import (
    FlaxUniPCMultistepScheduler,
    UniPCMultistepSchedulerState,
)
from maxtext.m3.models.wan import (
    AutoencoderKLWan,
    AutoencoderKLWanCache,
    UMT5EncoderModel,
    WAN_MESH_AXES,
    WanS2VModel,
    WanSharding,
    Wav2Vec2Model,
)
from maxtext.m3.models.wan.audio_encoder_wan import get_audio_embed_bucket_fps, linear_interpolation
from maxtext.utils import max_logging
import numpy as np
from PIL import Image
from transformers import AutoTokenizer, Wav2Vec2FeatureExtractor

_DEFAULT_S2V_SCHEDULER_CONFIG = {
    "beta_end": 0.02,
    "beta_schedule": "linear",
    "beta_start": 0.0001,
    "disable_corrector": [],
    "dynamic_thresholding_ratio": 0.995,
    "final_sigmas_type": "zero",
    "flow_shift": 3.0,
    "lower_order_final": True,
    "num_train_timesteps": 1000,
    "predict_x0": True,
    "prediction_type": "flow_prediction",
    "rescale_betas_zero_snr": False,
    "sample_max_value": 1.0,
    "solver_order": 2,
    "solver_p": None,
    "solver_type": "bh2",
    "steps_offset": 0,
    "thresholding": False,
    "time_shift_type": "exponential",
    "timestep_spacing": "linspace",
    "trained_betas": None,
    "use_beta_sigmas": False,
    "use_dynamic_shifting": False,
    "use_exponential_sigmas": False,
    "use_flow_sigmas": True,
    "use_karras_sigmas": False,
}

# FramePackMotioner's 4x conv has spatial stride 8 on VAE latents (stride 8 on pixels) -> pixel multiple of 64.
_S2V_SPATIAL_DIVISOR = 64


def _s2v_clip_frame_counts(
    infer_frames: int,
    motion_frames: int,
    max_clips: int,
    num_repeat: Optional[int],
    drop_first_motion: bool,
    init_first_frame: bool,
) -> Tuple[int, int, int, int, bool]:
  """Computes S2V clip frame counts: `(infer_frames, lat_motion_frames, lat_target_frames, target_repeat, drop_first)`."""
  if infer_frames % 4 != 0:
    rounded = max(4, (infer_frames // 4) * 4)
    max_logging.log(f"`infer_frames` ({infer_frames}) must be divisible by 4; rounding to {rounded}.")
    infer_frames = rounded
  lat_motion_frames = (motion_frames + 3) // 4
  lat_target_frames = (infer_frames + 3 + motion_frames) // 4 - lat_motion_frames
  target_repeat = max_clips if (not num_repeat or num_repeat > max_clips) else num_repeat
  effective_drop_first = False if init_first_frame else bool(drop_first_motion)
  return infer_frames, lat_motion_frames, lat_target_frames, target_repeat, effective_drop_first


@aot_cache.cached_jit
def audio_encoder_forward_pass(graphdef, state, input_values: jax.Array) -> tuple[jax.Array, ...]:
  """Runs the NNX Wav2Vec2 audio encoder and returns all hidden states."""
  model = nnx.merge(graphdef, state)
  return model(input_values, output_hidden_states=True).hidden_states


@aot_cache.cached_jit
def _s2v_vae_decode_pass(graphdef, state, rest_of_state, latents: jax.Array) -> jax.Array:
  """Decodes denormalized latents to channel-first float32 `[B, 3, F, H, W]` in `[-1, 1]`."""
  wan_vae = nnx.merge(graphdef, state, rest_of_state)
  # AutoencoderKLWan.decode returns [B, F, H, W, 3] in [-1, 1].
  video = wan_vae.decode(latents, AutoencoderKLWanCache(wan_vae), return_dict=False)[0]
  video = jnp.clip(video.astype(jnp.float32), -1.0, 1.0)
  video = jnp.transpose(video, (0, 4, 1, 2, 3))
  if not jax.sharding.get_abstract_mesh().empty:
    video = jax.lax.with_sharding_constraint(video, P())
  return video


@partial(aot_cache.cached_jit, static_argnames=("motion_frames", "drop_motion_frames", "do_cfg"))
def _s2v_denoise_step(
    graphdef,
    sharded_state,
    rest_of_state,
    latents: jax.Array,
    timestep: jax.Array,
    prompt_embeds: jax.Array,
    negative_prompt_embeds: jax.Array,
    ref_latents: jax.Array,
    motion_latents: jax.Array,
    cond_latents: jax.Array,
    audio_input: jax.Array,
    motion_frames: Tuple[int, int],
    drop_motion_frames: bool,
    do_cfg: bool,
    guidance_scale: float,
) -> jax.Array:
  """One S2V denoising step (conditional + optional CFG unconditional)."""
  model = nnx.merge(graphdef, sharded_state, rest_of_state)
  dtype = prompt_embeds.dtype
  latents_in = latents.astype(dtype)
  bsz = latents_in.shape[0]
  if do_cfg:
    # Batch [cond, uncond] along axis 0 so `ici_data_parallelism=2` runs both CFG branches in parallel.
    t_batch = jnp.broadcast_to(timestep, (bsz * 2,))
    noise_both = model(
        hidden_states=jnp.concatenate([latents_in, latents_in], axis=0),
        timestep=t_batch,
        encoder_hidden_states=jnp.concatenate([prompt_embeds, negative_prompt_embeds], axis=0),
        ref_latents=jnp.concatenate([ref_latents, ref_latents], axis=0),
        motion_latents=jnp.concatenate([motion_latents, motion_latents], axis=0),
        cond_states=jnp.concatenate([cond_latents, cond_latents], axis=0),
        audio_input=jnp.concatenate([audio_input, jnp.zeros_like(audio_input)], axis=0),
        motion_frames=motion_frames,
        drop_motion_frames=drop_motion_frames,
    )
    noise_cond, noise_uncond = noise_both[:bsz], noise_both[bsz:]
    noise_pred = noise_uncond + guidance_scale * (noise_cond - noise_uncond)
  else:
    t_batch = jnp.broadcast_to(timestep, (bsz,))
    noise_pred = model(
        hidden_states=latents_in,
        timestep=t_batch,
        encoder_hidden_states=prompt_embeds,
        ref_latents=ref_latents,
        motion_latents=motion_latents,
        cond_states=cond_latents,
        audio_input=audio_input,
        motion_frames=motion_frames,
        drop_motion_frames=drop_motion_frames,
    )
  return noise_pred.astype(jnp.float32)


def _resize_and_center_crop(image: Image.Image, height: int, width: int) -> np.ndarray:
  """Aspect-preserving resize + center crop to `(height, width)`, returning float32 `[3, H, W]` in `[-1, 1]`."""
  img = image.convert("RGB")
  orig_w, orig_h = img.size
  scale = max(height / orig_h, width / orig_w)
  new_w = max(width, int(round(orig_w * scale)))
  new_h = max(height, int(round(orig_h * scale)))
  img = img.resize((new_w, new_h), resample=Image.BICUBIC)
  left = (new_w - width) // 2
  top = (new_h - height) // 2
  img = img.crop((left, top, left + width, top + height))
  arr = np.asarray(img, dtype=np.float32) / 127.5 - 1.0  # [H, W, 3] in [-1, 1]
  return np.transpose(arr, (2, 0, 1))


def _create_sharded_s2v_transformer(
    mesh: Mesh,
    rngs: nnx.Rngs,
    config: DiffusionConfig,
    restored_checkpoint,
) -> WanS2VModel:
  """Instantiates `WanS2VModel` on `mesh` and loads sharded params from `restored_checkpoint`."""
  if config.transformer.scan_layers:
    raise ValueError(
        "WanS2VModel does not support transformer.scan_layers=True "
        "(audio injection runs on a subset of unscanned blocks)."
    )
  params, model_config = _restored_component(restored_checkpoint, "transformer", WanS2VModel)
  s2v_config = merge_transformer_config(WanS2VModel, dict(config.transformer), model_config)
  s2v_config["dtype"] = config.transformer.activations_dtype
  s2v_config["sharding"] = WanSharding.from_rules(config.device.logical_axis_rules, WAN_MESH_AXES)

  def create_model(rngs: nnx.Rngs):
    return WanS2VModel(**s2v_config, rngs=rngs)

  model = nnx.eval_shape(create_model, rngs=rngs)
  graphdef, state, rest_of_state = nnx.split(model, nnx.Param, ...)
  logical_sharding = dict(nnx.to_flat_state(state_shardings(state, mesh)))
  state = dict(nnx.to_flat_state(state))

  def _cast_s2v(path, x):
    return cast_with_exclusion(
        path,
        np.asarray(x),
        config.transformer.weights_dtype,
        extra_exclusions=WAN2_2_S2V_HF_TO_MAXTEXT.FP32_PARAM_KEYWORDS,
    )

  params = jax.tree_util.tree_map_with_path(_cast_s2v, params)
  state = put_params_into_state(
      state,
      params,
      logical_sharding,
      mesh,
      restored_checkpoint=restored_checkpoint,
      subfolder="transformer",
  )
  return nnx.merge(graphdef, nnx.from_flat_state(state), rest_of_state)


class WanS2VPipeline(WanPipeline):
  """Wan 2.2 Speech-to-Video (S2V) pipeline with Wav2Vec2 audio encoding and multi-clip FramePack generation."""

  def __init__(
      self,
      tokenizer: AutoTokenizer,
      text_encoder: UMT5EncoderModel,
      audio_processor: Wav2Vec2FeatureExtractor,
      audio_encoder: Wav2Vec2Model,
      vae: AutoencoderKLWan,
      vae_cache: AutoencoderKLWanCache,
      scheduler: FlaxUniPCMultistepScheduler,
      scheduler_state: UniPCMultistepSchedulerState,
      devices_array: np.ndarray,
      mesh: Mesh,
      vae_mesh: Mesh,
      config: DiffusionConfig,
      transformer: Optional[WanS2VModel] = None,
  ):
    super().__init__(
        tokenizer=tokenizer,
        text_encoder=text_encoder,
        vae=vae,
        vae_cache=vae_cache,
        scheduler=scheduler,
        scheduler_state=scheduler_state,
        devices_array=devices_array,
        mesh=mesh,
        vae_mesh=vae_mesh,
        config=config,
    )
    self.transformer = transformer
    self.audio_processor = audio_processor
    self.audio_encoder = audio_encoder
    # `config.audio_path` -> loaded 16 kHz mono waveform, mirroring `_conditioning_image_cache`.
    self._conditioning_audio_cache = {}

  def _conditioning_audio(self) -> Optional[np.ndarray]:
    """The S2V conditioning audio from `config.pipeline.audio_path` (None when empty), loaded once per pipeline."""
    audio_path = self.config.pipeline.audio_path
    if audio_path and audio_path not in self._conditioning_audio_cache:
      self._conditioning_audio_cache[audio_path] = load_conditioning_audio(self.config.pipeline)
    return self._conditioning_audio_cache.get(audio_path)

  @classmethod
  def load_audio_encoder(
      cls,
      mesh: Mesh,
      rngs: nnx.Rngs,
      config: DiffusionConfig,
      restored_checkpoint=None,
  ) -> Tuple[Wav2Vec2FeatureExtractor, Wav2Vec2Model]:
    """Loads the Wav2Vec2 feature extractor and NNX audio encoder onto `mesh`."""
    repo = config.pipeline.pretrained_model_name_or_path
    subfolder = config.audio_encoder.audio_processor_subfolder or "audio_processor"
    audio_processor = Wav2Vec2FeatureExtractor.from_pretrained(repo, subfolder=subfolder)
    ae_params, ae_config = _restored_component(restored_checkpoint, "audio_encoder", Wav2Vec2Model)
    dtype = jnp.dtype(config.audio_encoder.audio_encoder_dtype)

    def create_model(rngs: nnx.Rngs):
      return Wav2Vec2Model(
          **ae_config,
          dtype=dtype,
          weights_dtype=dtype,
          precision=jax.lax.Precision.HIGHEST,
          rngs=rngs,
      )

    audio_encoder, num_bytes, seconds = cls._load_nnx_component(
        "audio_encoder", create_model, ae_params, dtype, mesh, rngs
    )
    max_logging.log(f"Audio encoder ({num_bytes / 2**30:.2f} GiB {dtype.name}) on device in {seconds:.1f}s")
    return audio_processor, audio_encoder

  @classmethod
  def load_scheduler(cls, config, restored_checkpoint):
    sched_cfg = (
        dict(restored_checkpoint["scheduler_config"])
        if restored_checkpoint is not None and "scheduler_config" in set(restored_checkpoint.keys())
        else dict(_DEFAULT_S2V_SCHEDULER_CONFIG)
    )
    return FlaxUniPCMultistepScheduler.from_config(
        sched_cfg,
        flow_shift=config.flow_shift,
        dtype=config.scheduler_dtype,
    )

  @classmethod
  def _load_and_init(
      cls,
      config: DiffusionConfig,
      restored_checkpoint=None,
      load_vae: bool = True,
      load_text_encoder: bool = True,
      load_transformer: bool = True,
      load_scheduler: bool = True,
  ):
    components = cls._create_common_components(
        config,
        restored_checkpoint=restored_checkpoint,
        load_vae=load_vae,
        load_text_encoder=load_text_encoder,
        load_scheduler=load_scheduler,
    )
    mesh = components["mesh"]
    rngs = components["rngs"]
    audio_processor, audio_encoder = (
        cls.load_audio_encoder(mesh, rngs, config, restored_checkpoint)
        if config.audio_encoder.audio_encoder_class and restored_checkpoint is not None
        else (None, None)
    )
    with jax.set_mesh(mesh):
      transformer = _create_sharded_s2v_transformer(mesh, rngs, config, restored_checkpoint) if load_transformer else None

    pipeline = cls(
        tokenizer=components["tokenizer"],
        text_encoder=components["text_encoder"],
        audio_processor=audio_processor,
        audio_encoder=audio_encoder,
        vae=components["vae"],
        vae_cache=components["vae_cache"],
        scheduler=components["scheduler"],
        scheduler_state=components["scheduler_state"],
        devices_array=components["devices_array"],
        mesh=mesh,
        vae_mesh=components["vae_mesh"],
        config=config,
        transformer=transformer,
    )
    return pipeline, transformer

  def _get_num_channel_latents(self) -> int:
    return self.transformer.in_channels if self.transformer is not None else 16

  def _align_video_size(self, height: int, width: int) -> Tuple[int, int]:
    aligned_h = max(_S2V_SPATIAL_DIVISOR, (int(height) // _S2V_SPATIAL_DIVISOR) * _S2V_SPATIAL_DIVISOR)
    aligned_w = max(_S2V_SPATIAL_DIVISOR, (int(width) // _S2V_SPATIAL_DIVISOR) * _S2V_SPATIAL_DIVISOR)
    if (aligned_h, aligned_w) != (height, width):
      max_logging.log(
          f"Requested {height}x{width} (HxW) is not divisible by {_S2V_SPATIAL_DIVISOR} (FramePackMotioner); "
          f"generating {aligned_h}x{aligned_w} instead, so the output video size differs from the request."
      )
    return aligned_h, aligned_w

  def check_inputs(self, prompt, height, width, image, audio):  # pylint: disable=arguments-differ
    """Validates S2V pipeline inputs (prompt, 64-px aligned resolution, image, and audio)."""
    if height % _S2V_SPATIAL_DIVISOR != 0 or width % _S2V_SPATIAL_DIVISOR != 0:
      raise ValueError(f"`height` and `width` must be divisible by {_S2V_SPATIAL_DIVISOR}, got {height}x{width}.")
    if prompt is None:
      raise ValueError("`prompt` must be provided for S2V.")
    if image is None:
      raise ValueError("`image` (or `config.image_path`) is required for S2V.")
    if audio is None:
      raise ValueError("`audio` (or `config.audio_path`) is required for S2V.")

  def _vae_encode_normalized(self, video_bcfhw: jax.Array) -> jax.Array:
    """VAE-encodes `[B, 3, F, H, W]` in `[-1, 1]` and returns normalized `[B, 16, F', H/8, W/8]`."""
    vae_dtype = getattr(self.vae, "dtype", jnp.float32)
    with jax.set_mesh(self.vae_mesh):
      graphdef, state, rest_of_state = nnx.split(self.vae, nnx.Param, ...)
      encoded = vae_encode_pass(graphdef, state, rest_of_state, video_bcfhw.astype(vae_dtype))
    latents_mean = jnp.array(self.vae.latents_mean, dtype=jnp.float32).reshape(1, 1, 1, 1, self.vae.z_dim)
    latents_std = jnp.array(self.vae.latents_std, dtype=jnp.float32).reshape(1, 1, 1, 1, self.vae.z_dim)
    normed = (encoded.astype(jnp.float32) - latents_mean) / latents_std
    return jnp.transpose(normed, (0, 4, 1, 2, 3))

  def _vae_decode_clip(self, latents_bcfhw: jax.Array) -> jax.Array:
    """Denormalizes `[B, 16, F', H/8, W/8]` and decodes via VAE to `[B, 3, F, H, W]` in `[-1, 1]`."""
    denorm = self._denormalize_latents(latents_bcfhw)
    with jax.set_mesh(self.vae_mesh):
      graphdef, state, rest_of_state = nnx.split(self.vae, nnx.Param, ...)
      decoded = _s2v_vae_decode_pass(graphdef, state, rest_of_state, denorm)
    return decoded

  def encode_audio(self, waveform: np.ndarray, infer_frames: int) -> Tuple[np.ndarray, int]:
    """Extracts Wav2Vec2 multi-layer features and buckets them to `[1, num_layers, 1024, nr * infer_frames]`."""
    inputs = self.audio_processor(waveform, sampling_rate=16000, return_tensors="np")
    input_values = jnp.asarray(inputs.input_values, dtype=jnp.float32)
    graphdef, state = nnx.split(self.audio_encoder)
    with jax.set_mesh(self.mesh):
      hidden_states = audio_encoder_forward_pass(graphdef, state, input_values)
    # Concatenate all 25 layers: [25, T_50, 1024]
    feat = np.concatenate([np.asarray(h, dtype=np.float32) for h in hidden_states], axis=0)
    feat = linear_interpolation(feat, input_fps=50.0, output_fps=30.0)
    bucket, num_repeat = get_audio_embed_bucket_fps(
        feat, fps=float(self.config.pipeline.fps), batch_frames=infer_frames, m=0
    )
    # [T_total, 25, 1024] -> [1, 25, 1024, T_total]
    audio_emb = np.transpose(bucket[None, ...], (0, 2, 3, 1))
    return audio_emb, num_repeat

  def __call__(
      self,
      prompt: Union[str, List[str]] = None,
      negative_prompt: Optional[Union[str, List[str]]] = None,
      height: int = 512,
      width: int = 832,
      num_frames: int = 80,
      num_inference_steps: int = 40,
      guidance_scale: float = 4.5,
      image: Optional[Image.Image] = None,
      audio: Optional[np.ndarray] = None,
      num_repeat: Optional[int] = None,
      infer_frames: Optional[int] = None,
      return_trace: bool = False,
      **unused_kwargs,
  ):
    for flag in ("use_cfg_cache", "use_magcache", "use_kv_cache"):
      if unused_kwargs.get(flag):
        raise NotImplementedError(f"WanS2VPipeline does not support {flag}=True.")
    trace = {}
    t_total = time.perf_counter()

    if image is None:
      image = self._conditioning_image()
    if audio is None:
      audio = self._conditioning_audio()

    height, width = self._align_video_size(height, width)
    self.check_inputs(prompt=prompt, height=height, width=width, image=image, audio=audio)

    if isinstance(prompt, str):
      prompt = [prompt]
    batch_size = len(prompt)
    if negative_prompt is None:
      negative_prompt = [self.config.pipeline.negative_prompt] * batch_size
    elif isinstance(negative_prompt, str):
      negative_prompt = [negative_prompt] * batch_size

    raw_infer_frames = infer_frames or getattr(self.config.pipeline, "infer_frames", 80) or num_frames
    motion_frames = int(getattr(self.config.pipeline, "motion_frames", 73))
    lat_h, lat_w = height // self.vae_scale_factor_spatial, width // self.vae_scale_factor_spatial

    # 1. Encode text and audio
    dtype = self.config.transformer.activations_dtype
    prompt_embeds, negative_prompt_embeds = self.encode_prompt(prompt=prompt, negative_prompt=negative_prompt)
    prompt_embeds = prompt_embeds.astype(dtype)
    negative_prompt_embeds = negative_prompt_embeds.astype(dtype)

    if raw_infer_frames % 4 != 0:
      raw_infer_frames = max(4, (raw_infer_frames // 4) * 4)
    audio_emb_np, max_clips = self.encode_audio(audio, infer_frames=raw_infer_frames)
    requested_repeat = getattr(self.config.pipeline, "num_repeat", 0) if num_repeat is None else num_repeat
    init_first_frame = bool(getattr(self.config.pipeline, "init_first_frame", False))
    infer_frames, lat_motion_frames, lat_target_frames, target_repeat, drop_first_motion = _s2v_clip_frame_counts(
        infer_frames=raw_infer_frames,
        motion_frames=motion_frames,
        max_clips=max_clips,
        num_repeat=requested_repeat,
        drop_first_motion=bool(getattr(self.config.pipeline, "drop_first_motion", True)),
        init_first_frame=init_first_frame,
    )
    audio_emb = jnp.asarray(np.repeat(audio_emb_np, batch_size, axis=0), dtype=dtype)

    # 2. Encode reference image and initial motion latents
    ref_chw = _resize_and_center_crop(image, height, width)  # [3, H, W] in [-1, 1]
    ref_pixels = jnp.asarray(np.repeat(ref_chw[None, :, None, :, :], batch_size, axis=0), dtype=jnp.float32)
    ref_latents = self._vae_encode_normalized(ref_pixels).astype(dtype)

    videos_last_frames = jnp.zeros((batch_size, 3, motion_frames, height, width), dtype=jnp.float32)
    if init_first_frame:
      videos_last_frames = videos_last_frames.at[:, :, -6:, :, :].set(ref_pixels)
    motion_latents = self._vae_encode_normalized(videos_last_frames).astype(dtype)
    cond_latents = jnp.zeros((batch_size, self.transformer.cond_dim, lat_target_frames, lat_h, lat_w), dtype=dtype)

    replicated = NamedSharding(self.mesh, P())
    prompt_embeds, negative_prompt_embeds, ref_latents, motion_latents, cond_latents = jax.device_put(
        (prompt_embeds, negative_prompt_embeds, ref_latents, motion_latents, cond_latents),
        replicated,
    )

    graphdef, sharded_state, rest_of_state = nnx.split(self.transformer, nnx.Param, ...)
    out_clips = []

    # 3. Autoregressive clip generation loop
    for r in range(target_repeat):
      latents = jax.random.normal(
          jax.random.key(self.config.trainer.seed + r),
          (batch_size, self.transformer.in_channels, lat_target_frames, lat_h, lat_w),
          dtype=jnp.float32,
      )
      latents = jax.device_put(latents, replicated)
      sched_state = self.scheduler.set_timesteps(
          self.scheduler_state, num_inference_steps=num_inference_steps, shape=latents.shape
      )
      audio_clip = jax.device_put(audio_emb[..., r * infer_frames : (r + 1) * infer_frames], replicated)
      drop_motion = bool(drop_first_motion and r == 0)

      with jax.set_mesh(self.mesh):
        for step in range(num_inference_steps):
          t = sched_state.timesteps[step]
          noise_pred = _s2v_denoise_step(
              graphdef=graphdef,
              sharded_state=sharded_state,
              rest_of_state=rest_of_state,
              latents=latents,
              timestep=t,
              prompt_embeds=prompt_embeds,
              negative_prompt_embeds=negative_prompt_embeds,
              ref_latents=ref_latents,
              motion_latents=motion_latents,
              cond_latents=cond_latents,
              audio_input=audio_clip,
              motion_frames=(motion_frames, lat_motion_frames),
              drop_motion_frames=drop_motion,
              do_cfg=bool(guidance_scale > 1.0),
              guidance_scale=float(guidance_scale),
          )
          latents, sched_state = self.scheduler.step(sched_state, noise_pred, t, latents).to_tuple()
        latents.block_until_ready()

      prefix_lat = ref_latents.astype(jnp.float32) if drop_motion else motion_latents.astype(jnp.float32)
      decode_latents = jnp.concatenate([prefix_lat, latents], axis=2)
      video_clip = self._vae_decode_clip(decode_latents)  # [B, 3, T_dec, H, W] in [-1, 1]
      video_clip = video_clip[:, :, -infer_frames:, :, :]
      if drop_motion:
        video_clip = video_clip[:, :, 3:, :, :]

      if r + 1 < target_repeat:
        overlap = min(motion_frames, video_clip.shape[2])
        videos_last_frames = jnp.concatenate(
            [videos_last_frames[:, :, overlap:, :, :], video_clip[:, :, -overlap:, :, :]], axis=2
        )
        motion_latents = jax.device_put(self._vae_encode_normalized(videos_last_frames).astype(dtype), replicated)

      out_clips.append(np.asarray(video_clip, dtype=np.float32))

    # Concatenate clips: [B, 3, F_total, H, W] in [-1, 1] -> [B, F_total, H, W, 3] in [0, 1]
    video = np.concatenate(out_clips, axis=2)
    video = np.clip((video + 1.0) * 0.5, 0.0, 1.0)
    video = np.transpose(video, (0, 2, 3, 4, 1))
    trace["total"] = time.perf_counter() - t_total
    return (video, trace) if return_trace else video
