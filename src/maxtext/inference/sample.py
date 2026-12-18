# Copyright 2023–2025 Google LLC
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

"""Canonical diffusion sampling and generation CLI entrypoint."""

import importlib
import os
import time
from typing import Sequence
import jax

from maxtext.inference import aot_cache
from maxtext.m3.configs import config as config_lib
from maxtext.utils import gcs_utils, max_logging, max_utils
from maxtext.m3.models.wan import utils_wan
from maxtext.multimodal.processor_vae import export_to_video
import flax

jax.config.update("jax_use_shardy_partitioner", True)


def _upload_video(gcs_output_path: str, video_path: str):
  """Best-effort upload of a generated video to `<gcs_output_path>/videos/` (a failed upload never fails the run)."""
  destination = os.path.join(gcs_output_path, "videos", os.path.basename(video_path))
  try:
    max_logging.log(f"Uploading {video_path} to {destination}...")
    gcs_utils.upload_blob(destination, video_path)
  except Exception as e:  # pylint: disable=broad-exception-caught
    max_logging.log(f"Failed to upload {video_path} to {destination}: {e}")


def call_pipeline(config, scheduler_config, pipeline, prompt, negative_prompt, num_inference_steps=None):
  if num_inference_steps is None:
    num_inference_steps = scheduler_config.num_inference_steps
  return pipeline(
      prompt=prompt,
      negative_prompt=negative_prompt,
      height=config.height,
      width=config.width,
      num_frames=config.num_frames,
      num_inference_steps=num_inference_steps,
      guidance_scale=scheduler_config.guidance_scale,
      use_cfg_cache=config.use_cfg_cache,
      use_magcache=config.use_magcache,
      magcache_thresh=config.magcache_thresh,
      magcache_K=config.magcache_K,
      retention_ratio=config.retention_ratio,
      use_kv_cache=config.use_kv_cache,
  )


def _get_output_filename(config, seed: int, filename_prefix: str, idx: int) -> str:
  """Output video filename, e.g. `wan2.1_output_<seed>_<idx>.mp4`."""
  return f"{filename_prefix}{config.model_name}_output_{seed}_{idx}.mp4"


def get_pipeline_class(config):
  """Imports and returns the diffusion pipeline class configured by `config.pipeline_class`."""
  pipeline_class = config.pipeline_class or ""
  module_name, _, class_name = pipeline_class.rpartition(".")
  if not module_name or not class_name:
    raise ValueError(
        f"No valid `pipeline_class` configured for model_name '{config.model_name}'."
        " Set `pipeline.pipeline_class` in the model YAML"
        " (e.g. 'maxtext.m3.diffuser_pipelines.wan_pipeline.WanPipeline2_1')."
    )
  # `supported_types` comes from the model YAML; unsupported `model_type`s fail fast here.
  supported_types = config.supported_types
  model_type = config.model_type
  if supported_types and model_type not in supported_types:
    raise NotImplementedError(
        f"model_name '{config.model_name}' supports model_type {list(supported_types)} only, got '{model_type}'."
    )
  pkg_root = aot_cache.__name__.removesuffix(".inference.aot_cache")
  if pkg_root and module_name.startswith("maxtext.") and not module_name.startswith(f"{pkg_root}."):
    module_name = f"{pkg_root}.{module_name.removeprefix('maxtext.')}"
  module = importlib.import_module(module_name)
  return getattr(module, class_name)


def inference_generate_video(config, pipeline, filename_prefix=""):
  """Generate videos for the configured prompt(s) with an already-warm pipeline."""
  s0 = time.perf_counter()
  prompt_file = config.pipeline.prompt_file
  prompts = utils_wan.load_prompts(prompt_file, default_prompt=config.pipeline.prompt)
  batch_size = config.trainer.global_batch_size_to_train_on
  is_multi_prompt = len(prompts) > 1 or bool(prompt_file)

  max_logging.log(
      f"Num steps: {config.scheduler.num_inference_steps}, height: {config.pipeline.height},"
      f" width: {config.pipeline.width}, frames: {config.pipeline.num_frames}, total prompts:"
      f" {len(prompts)}, video prefix: {filename_prefix}"
  )

  gcs_output_path = utils_wan.get_gcs_output_path(config.checkpoint.output_dir, config.run_name)
  saved_video_paths = []

  if not is_multi_prompt:
    prompt = [prompts[0]] * batch_size
    negative_prompt = [config.pipeline.negative_prompt] * batch_size
    videos = call_pipeline(config.pipeline, config.scheduler, pipeline, prompt, negative_prompt)
    max_logging.log(f"video {filename_prefix}, generation time:" f" {(time.perf_counter() - s0):.2f}s")
    for i, video in enumerate(videos):
      video_path = _get_output_filename(config.pipeline, config.trainer.seed, filename_prefix, i)
      export_to_video(video, video_path, fps=config.pipeline.fps)
      saved_video_paths.append(video_path)
      if gcs_output_path:
        _upload_video(gcs_output_path, video_path)
        utils_wan.delete_file(f"./{video_path}")
  else:
    for i, padded_chunk, actual_chunk_len in utils_wan.chunk_and_pad(prompts, batch_size):
      negative_prompt = [config.pipeline.negative_prompt] * batch_size

      videos = call_pipeline(config.pipeline, config.scheduler, pipeline, padded_chunk, negative_prompt)
      for j in range(actual_chunk_len):
        prompt_idx = i + j
        video_path = _get_output_filename(config.pipeline, config.trainer.seed, filename_prefix, prompt_idx)
        export_to_video(videos[j], video_path, fps=config.pipeline.fps)
        saved_video_paths.append(video_path)
        if gcs_output_path:
          _upload_video(gcs_output_path, video_path)
          utils_wan.delete_file(f"./{video_path}")
    max_logging.log(f"all videos {filename_prefix}, total generation time:" f" {(time.perf_counter() - s0):.2f}s")

  return saved_video_paths


def run(config, pipeline=None, filename_prefix=""):
  """Load the pipeline (if needed), warm up/compile, then generate and save videos."""
  writer = max_utils.initialize_summary_writer(config.checkpoint.tensorboard_dir, config.run_name, True)
  if jax.process_index() == 0 and writer:
    max_logging.log(f"TensorBoard logs will be written to: {config.checkpoint.tensorboard_dir}")

  if pipeline is None:
    load_start = time.perf_counter()
    checkpoint_dir = config.checkpoint.checkpoint_directory
    if not checkpoint_dir:
      raise ValueError(
          "checkpoint.checkpoint_directory is required: convert the Hugging Face"
          " checkpoint first with checkpoint_conversion/to_maxtext_diffusers.py."
      )
    pipeline = get_pipeline_class(config.pipeline).from_checkpoint(config, checkpoint_dir=checkpoint_dir)
    load_time = time.perf_counter() - load_start
    max_logging.log(f"load_time: {load_time:.1f}s")
  else:
    load_time = 0.0

  # Per-shape AOT executable cache: deserialization starts on background
  # threads now and overlaps the remaining setup; unknown shapes silently
  # fall back to jit and are serialized by save_pending() after warmup.
  aot_cache.install(
      config.checkpoint.aot_cache_dir,
      meta={
          "model": config.pipeline.pretrained_model_name_or_path,
          "attention": config.transformer.attention,
          # Kernel block sizes change the lowered graph, not the input
          # shapes — they must key the executable or a re-tuned config
          # would silently hit stale binaries.
          "flash_block_sizes": str(config.transformer.flash_block_sizes),
          "mesh_shape": str(pipeline.mesh.shape),
          "vae_spatial": str(config.autoencoder.vae_spatial),
          "vae_decode_chunk": str(config.autoencoder.vae_decode_chunk),
          "weights_dtype": str(config.transformer.weights_dtype),
          "activations_dtype": str(config.transformer.activations_dtype),
          "scan_layers": str(config.transformer.scan_layers),
          "jax": jax.__version__,
      },
      mesh=pipeline.mesh,
  )
  # Deserialization is seconds and warmup must see the loaded executables
  # to hit them; without this the first call races the loader threads.
  aot_cache.wait_for_loads()

  s0 = time.perf_counter()

  original_enable_profiler = config.trainer.enable_profiler
  config.trainer.enable_profiler = False

  prompt_file = config.pipeline.prompt_file
  prompts = utils_wan.load_prompts(prompt_file, default_prompt=config.pipeline.prompt)
  batch_size = config.trainer.global_batch_size_to_train_on
  is_multi_prompt = len(prompts) > 1 or bool(prompt_file)

  # Using global_batch_size_to_train_on so not to create more config variables
  warmup_prompt = [prompts[0]] * batch_size
  warmup_negative_prompt = [config.pipeline.negative_prompt] * batch_size

  max_logging.log(
      f"Num steps: {config.scheduler.num_inference_steps}, height: {config.pipeline.height},"
      f" width: {config.pipeline.width}, frames: {config.pipeline.num_frames}, total prompts:"
      f" {len(prompts)}"
  )
  # Warmup with 2 denoising steps instead of a full run, so every executable
  # of the full run (transformer, text encoder, VAE decode) gets compiled at
  # a fraction of the cost. The step count only changes the Python loop trip
  # count, not traced shapes.
  warmup_steps = min(2, config.scheduler.num_inference_steps)
  max_logging.log(f"Compile warmup: {warmup_steps} denoising steps")
  # Zero-execution warmup: wrapped transformer passes lower+compile (or
  # reuse the deserialized AOT executable) and return sharded zeros, so
  # the warmup pays compile time only, never real denoise compute. The
  # returned videos are garbage by design and are discarded below.
  with aot_cache.warmup_mode():
    videos = call_pipeline(
        config.pipeline,
        config.scheduler,
        pipeline,
        warmup_prompt,
        warmup_negative_prompt,
        num_inference_steps=warmup_steps,
    )
  if isinstance(videos, tuple):
    videos, warmup_trace = videos
    warmup_str = ", ".join(f"{stage}={seconds:.1f}s" for stage, seconds in warmup_trace.items())
    max_logging.log(f"Warmup breakdown: {warmup_str}")

  # Serialize any newly-compiled shapes synchronously while still inside
  # warmup-accounted time; a background save would compete with the first
  # real generation (DiffusionServing PR#39 first-generation-stall lesson).
  aot_cache.save_pending()

  max_logging.log("===================== Model details =======================")
  max_logging.log(f"model name: {config.pipeline.model_name}")
  max_logging.log(f"model path: {config.pipeline.pretrained_model_name_or_path}")
  max_logging.log(f"model type: {config.pipeline.model_type}")
  max_logging.log(f"hardware: {jax.devices()[0].platform}")
  max_logging.log(f"number of devices: {jax.device_count()}")
  max_logging.log(f"per_device_batch_size: {config.trainer.per_device_batch_size}")
  max_logging.log(f"total prompts to generate: {len(prompts)}")
  max_logging.log("============================================================")

  compile_time = time.perf_counter() - s0
  max_logging.log(f"compile_time: {compile_time}")
  if writer and jax.process_index() == 0:
    writer.add_scalar("inference/compile_time", compile_time, global_step=0)

  s0 = time.perf_counter()
  saved_video_path = []
  gcs_output_path = utils_wan.get_gcs_output_path(config.checkpoint.output_dir, config.run_name)

  if not is_multi_prompt:
    prompt = [prompts[0]] * batch_size
    negative_prompt = [config.pipeline.negative_prompt] * batch_size
    outputs = call_pipeline(config.pipeline, config.scheduler, pipeline, prompt, negative_prompt)
    if isinstance(outputs, tuple):
      videos, trace = outputs
    else:
      videos = outputs
      trace = {}
    for i, video in enumerate(videos):
      video_path = _get_output_filename(config.pipeline, config.trainer.seed, filename_prefix, i)
      export_to_video(video, video_path, fps=config.pipeline.fps)
      saved_video_path.append(video_path)
      if gcs_output_path:
        _upload_video(gcs_output_path, video_path)
  else:
    trace = {}
    for i, padded_chunk, actual_chunk_len in utils_wan.chunk_and_pad(prompts, batch_size):
      negative_prompt = [config.pipeline.negative_prompt] * batch_size

      outputs = call_pipeline(config.pipeline, config.scheduler, pipeline, padded_chunk, negative_prompt)
      if isinstance(outputs, tuple):
        videos, trace = outputs
      else:
        videos = outputs
      for j in range(actual_chunk_len):
        prompt_idx = i + j
        video_path = _get_output_filename(config.pipeline, config.trainer.seed, filename_prefix, prompt_idx)
        export_to_video(videos[j], video_path, fps=config.pipeline.fps)
        saved_video_path.append(video_path)
        if gcs_output_path:
          _upload_video(gcs_output_path, video_path)

  generation_time = time.perf_counter() - s0
  max_logging.log(f"generation_time: {generation_time}")
  if writer and jax.process_index() == 0:
    writer.add_scalar("inference/generation_time", generation_time, global_step=0)
    num_videos = len(saved_video_path)
    if num_videos > 0:
      generation_time_per_video = generation_time / num_videos
      writer.add_scalar(
          "inference/generation_time_per_video",
          generation_time_per_video,
          global_step=0,
      )
      max_logging.log(f"generation time per video: {generation_time_per_video}")
    else:
      max_logging.log("Warning: Number of videos is zero, cannot calculate" " generation_time_per_video.")
  summary = [
      f"\n{'=' * 50}",
      "  TIMING SUMMARY",
      f"{'=' * 50}",
      f"  Load (checkpoint):   {load_time:>7.1f}s",
      f"  Compile:             {compile_time:>7.1f}s",
      f"  Inference:           {generation_time:>7.1f}s",
  ]
  if trace:
    vae_decode_total = trace.get("vae_decode", 0.0)
    vae_decode_tpu = trace.get("vae_decode_tpu", 0.0)
    vae_decode_post = vae_decode_total - vae_decode_tpu
    summary.extend(
        [
            f"  {'─' * 40}",
            f"  Conditioning:        {trace.get('conditioning', 0.0):>7.1f}s",
            f"    - VAE Encode:      {trace.get('vae_encode', 0.0):>7.1f}s",
            f"  Denoise Total:       {trace.get('denoise_total', 0.0):>7.1f}s",
            f"  VAE Decode:          {vae_decode_total:>7.1f}s",
            f"    - TPU Compute:     {vae_decode_tpu:>7.1f}s",
            f"    - Host Formatting: {vae_decode_post:>7.1f}s",
        ]
    )
  summary.append(f"{'=' * 50}")
  max_logging.log("\n".join(summary))

  s0 = time.perf_counter()
  # Restore original profiler setting for the profiling run
  config.trainer.enable_profiler = original_enable_profiler
  if original_enable_profiler:
    # Injecting user requested XLA tracing flags
    xla_flags = os.environ.get("XLA_FLAGS", "")
    new_flags = "--xla_enable_mxu_trace=true --xla_jf_dump_llo_html=true" " --xla_tpu_enable_llo_profiling=true"
    os.environ["XLA_FLAGS"] = f"{xla_flags} {new_flags}"
    max_logging.log(f"Injected XLA_FLAGS for profiling: {new_flags}")

    profiler_prompt = [prompts[0]] * batch_size
    profiler_negative_prompt = [config.pipeline.negative_prompt] * batch_size
    videos = call_pipeline(config.pipeline, config.scheduler, pipeline, profiler_prompt, profiler_negative_prompt)
    if isinstance(videos, tuple):
      videos = videos[0]
    generation_time_with_profiler = time.perf_counter() - s0
    max_logging.log(f"generation_time_with_profiler: {generation_time_with_profiler}")
    if writer and jax.process_index() == 0:
      writer.add_scalar(
          "inference/generation_time_with_profiler",
          generation_time_with_profiler,
          global_step=0,
      )

  return saved_video_path


def main(argv: Sequence[str] | None = None) -> None:
  config = config_lib.initialize(argv)
  try:
    flax.config.update("flax_always_shard_variable", False)
  except LookupError:
    pass
  run(config)


if __name__ == "__main__":
  main()
