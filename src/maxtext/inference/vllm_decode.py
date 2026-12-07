#  Copyright 2025 Google LLC
#
#  Licensed under the Apache License, Version 2.0 (the "License");
#  you may not use this file except in compliance with the License.
#  You may obtain a copy of the License at
#
#       https://www.apache.org/licenses/LICENSE-2.0
#
#  Unless required by applicable law or agreed to in writing, software
#  distributed under the License is distributed on an "AS IS" BASIS,
#  WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#  See the License for the specific language governing permissions and
#  limitations under the License.
"""
An example script to perform decoding using vLLM via Tunix or via MaxText on vLLM.

Example usage:
  python3 -m maxtext.inference.vllm_decode src/maxtext/configs/base.yml \
      model_name=qwen3-30b-a3b \
      tokenizer_path=Qwen/Qwen3-30B-A3B \
      load_parameters_path=<your_checkpoint_path> \
      vllm_hf_overrides='{architectures: ["MaxTextForCausalLM"]}' \
      ici_tensor_parallelism=4 \
      hbm_utilization_vllm=0.5 \
      prompt="Suggest some famous landmarks in London." \
      decode_sampling_temperature=0.0 \
      decode_sampling_nucleus_p=1.0 \
      decode_sampling_top_k=0.0 \
      use_chat_template=True
"""

import os
from typing import Any, Sequence

from absl import app
from absl import flags
from flax.core.spmd import logical_axis_rules
import jax
from maxtext.common import profiler
from maxtext.common.common_types import Config
from maxtext.configs import pyconfig
from maxtext.integration.tunix.tunix_adapter import TunixMaxTextAdapter
import maxtext.integration.vllm.maxtext_vllm_adapter as adapter
from maxtext.integration.vllm.convert_utils import uses_maxtext_vllm_adapter
from maxtext.multimodal import utils as mm_utils
from maxtext.utils import lora_utils
from maxtext.utils import max_logging
from maxtext.utils import model_creation_utils
from maxtext.utils.globals import MAXTEXT_CONFIGS_DIR
import numpy as np
import transformers
from tunix.rl.rollout import base_rollout
from tunix.rl.rollout.vllm_rollout import VllmRollout
from vllm import LLM
# Force uses_mrope to False to disable 3D multimodal position IDs in text-only runs.
# TODO(b/520142315): Class-level monkey patching is required here because ModelConfig.uses_mrope
# is evaluated during the internal initialization of the LLM engine, making instance-level
# configuration impossible. Check if a cleaner configuration option can be added in upstream vLLM.
from vllm.config import ModelConfig
from vllm.sampling_params import SamplingParams

_USE_MROPE = False
_ORIGINAL_USES_MROPE = ModelConfig.uses_mrope.fget


def _uses_mrope(self):
  return _ORIGINAL_USES_MROPE(self) if _USE_MROPE else False


ModelConfig.uses_mrope = property(_uses_mrope)

# --- DEFINE FLAGS GLOBALLY ---
FLAGS = flags.FLAGS

flags.DEFINE_bool("use_tunix", False, "Whether to use Tunix for vLLM decoding.")
flags.DEFINE_integer("seed", 42, "Random seed for sampling.")


def build_chat_messages(config: Config) -> list[dict[str, Any]]:
  """Builds the chat message list, prepending a system prompt when set."""
  messages = []
  if config.system_prompt:
    messages.append({"role": "system", "content": config.system_prompt})

  if config.use_multimodal and (config.image_path or config.video_path):
    content = [{"type": "image"} for _ in config.image_path.split(",")] if config.image_path else []
    if config.video_path:
      content.extend({"type": "video"} for _ in config.video_path.split(","))
    content.append({"type": "text", "text": config.prompt})
    messages.append({"role": "user", "content": content})
  else:
    messages.append({"role": "user", "content": config.prompt})
  return messages


def load_video_for_vllm(video_path: str) -> tuple[np.ndarray, dict[str, Any]]:
  """Decodes a video into the (frames, metadata) pair that vLLM's video processors take.

  Every frame is returned and frame sampling is left to the model's HF video processor (do_sample_frames), so the
  prompt layout (number of temporal steps, timestamps) is the one the reference implementation builds for the file.

  Args:
    video_path: Local path of the video.

  Returns:
    RGB uint8 frames of shape (num_frames, height, width, 3) and the video metadata.
  """
  import cv2  # pylint: disable=import-outside-toplevel

  capture = cv2.VideoCapture(video_path)
  try:
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    frames = []
    while True:
      has_frame, frame = capture.read()
      if not has_frame:
        break
      frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
  finally:
    capture.release()
  if not frames or fps <= 0:
    raise ValueError(f"Could not decode any frame from video_path={video_path}.")
  metadata = {
      "total_num_frames": len(frames),
      "fps": fps,
      "duration": len(frames) / fps,
      "video_backend": "opencv",
      "frames_indices": list(range(len(frames))),
      "do_sample_frames": True,
  }
  return np.stack(frames), metadata


def create_vllm_llm(config: Config, **overrides: Any) -> LLM:
  """Create a vLLM engine with optional keyword overrides.

  Args:
    config: MaxText config; the adapter must already be registered.
    **overrides: Additional or overriding keyword arguments for ``vllm.LLM``.
  """
  # Prepare vLLM Arguments
  vllm_args = {
      "model": config.tokenizer_path,
      "max_model_len": config.max_target_length,
      "tensor_parallel_size": config.ici_tensor_parallelism,
      "data_parallel_size": config.ici_data_parallelism,
      "hf_config_path": config.vllm_hf_config_path,
      "hf_overrides": config.vllm_hf_overrides,
      "gpu_memory_utilization": config.hbm_utilization_vllm,
      "async_scheduling": config.async_scheduling,
      "additional_config": {
          "maxtext_config": {
              "model_name": config.model_name,
              "use_multimodal": config.use_multimodal,
              "weight_dtype": config.weight_dtype.name,
              "allow_split_physical_axes": True,
              "debug_sharding": config.debug_sharding,
              "prefuse_moe_weights": config.prefuse_moe_weights,
              "scan_layers": config.scan_layers,
          },
          "sharding": {
              "sharding_strategy": {
                  "enable_dp_attention": config.enable_dp_attention,
              },
          },
      },
  }

  if config.load_parameters_path:
    if not uses_maxtext_vllm_adapter(config):
      # Only MaxTextForCausalLM reads load_parameters_path. vLLM's own model implementation loads the full
      # Hugging Face checkpoint of `model` through host memory instead (e.g. ~40 GB for gpt-oss-20b in BF16).
      max_logging.warning(
          f"load_parameters_path={config.load_parameters_path} is ignored and vLLM will load the Hugging Face "
          f"checkpoint of {config.tokenizer_path} instead, which can run out of host memory. Set "
          "vllm_hf_overrides='{architectures: [\"MaxTextForCausalLM\"]}' to decode the MaxText checkpoint."
      )
    vllm_args["additional_config"]["maxtext_config"]["load_parameters_path"] = config.load_parameters_path
  else:
    vllm_args["load_format"] = "dummy"

  enable_expert_parallel = config.ici_expert_parallelism > 1
  if enable_expert_parallel:
    vllm_args["additional_config"]["sharding"]["sharding_strategy"]["expert_parallelism"] = config.ici_expert_parallelism
    vllm_args["enable_expert_parallel"] = enable_expert_parallel

  if config.max_num_batched_tokens is not None:
    vllm_args["max_num_batched_tokens"] = config.max_num_batched_tokens
  if config.max_num_seqs is not None:
    vllm_args["max_num_seqs"] = config.max_num_seqs

  vllm_args.update(overrides)

  global _USE_MROPE
  _USE_MROPE = config.use_multimodal and config.use_mrope

  max_logging.log(
      f"Initializing LLM with DP={config.ici_data_parallelism}, TP={config.ici_tensor_parallelism} "
      f"and EP={config.ici_expert_parallelism if enable_expert_parallel else 1}..."
  )

  vllm_config_path = os.path.join(MAXTEXT_CONFIGS_DIR, "inference", "vllm.yml")
  argv_list = ["", str(vllm_config_path), "log_config=False"]
  vllm_config = pyconfig.initialize(argv_list)

  with logical_axis_rules(vllm_config.logical_axis_rules):
    return LLM(**vllm_args)


def decode_with_vllm(config: Config) -> None:
  """Decode using vLLM with a MaxText model implementation.

  Args:
    config: MaxText config.
  """
  llm = create_vllm_llm(config)

  max_logging.log("Generating output...")
  tokenizer = transformers.AutoTokenizer.from_pretrained(
      config.tokenizer_path,
      token=config.hf_access_token,
  )

  prompts = [config.prompt]
  if config.use_chat_template:
    # Format the prompt using chat template if specified
    input_with_chat_template = tokenizer.apply_chat_template(
        build_chat_messages(config),
        tokenize=False,  # Set to False to get the string
        add_generation_prompt=True,
        add_special_tokens=False,  # Prevent adding special tokens
    )
    prompts = [input_with_chat_template]

  max_prompt_length = max(len(tokenizer.encode(p)) for p in prompts)

  multi_modal_data = {}
  if config.use_multimodal and config.image_path:
    images = [mm_utils.load_image_from_path(path.strip()) for path in config.image_path.split(",")]
    multi_modal_data["image"] = images[0] if len(images) == 1 else images
  if config.use_multimodal and config.video_path:
    videos = [load_video_for_vllm(path.strip()) for path in config.video_path.split(",")]
    multi_modal_data["video"] = videos[0] if len(videos) == 1 else videos
  if multi_modal_data:
    prompts = [{"prompt": prompts[0], "multi_modal_data": multi_modal_data}]
  max_tokens_to_generate = config.max_target_length - max_prompt_length
  if max_tokens_to_generate <= 0:
    raise ValueError(
        f"max_target_length ({config.max_target_length}) must be greater than max_prompt_length ({max_prompt_length})"
    )

  # MaxText uses -1 to mean "disabled"; vLLM requires top_p in (0, 1].
  top_p = config.decode_sampling_nucleus_p if config.decode_sampling_nucleus_p > 0 else 1.0
  top_k = config.decode_sampling_top_k if config.decode_sampling_top_k > 0 else -1

  sampling_params = SamplingParams(
      temperature=config.decode_sampling_temperature,
      max_tokens=max_tokens_to_generate,
      top_k=top_k,
      top_p=top_p,
  )

  prof = profiler.Profiler(config)
  prof.activate()
  outputs = llm.generate(prompts, sampling_params)
  prof.deactivate()

  # max_logging.log Outputs
  for output in outputs:
    prompt = output.prompt
    generated_text = output.outputs[0].text
    max_logging.log(f"Prompt: {prompt}, Generated text: {generated_text}")


def decode_with_tunix(
    config: Config,
    model: Any,
    mesh: jax.sharding.Mesh,
) -> None:
  """Decode using vLLM with a MaxText model via Tunix adapter.

  Args:
    config: MaxText config.
    model: The MaxText model instance.
    mesh: The JAX mesh for parallelism.
  """
  # Wrap the model for Tunix
  tunix_model = TunixMaxTextAdapter(
      base_model=model,
      use_no_op_mappings=uses_maxtext_vllm_adapter(config),
  )

  # Load the tokenizer
  tokenizer = transformers.AutoTokenizer.from_pretrained(
      config.tokenizer_path,
      token=config.hf_access_token,
      model_max_length=config.max_target_length,
  )
  tokenizer.bos_token = None

  prompts = [config.prompt]
  if config.use_chat_template:
    # Format the prompt using chat template if specified
    input_with_chat_template = tokenizer.apply_chat_template(
        build_chat_messages(config),
        tokenize=False,  # Set to False to get the string
        add_generation_prompt=True,
        add_special_tokens=False,  # Prevent adding special tokens
    )
    prompts = [input_with_chat_template]

  max_prompt_length = max(len(tokenizer.encode(p)) for p in prompts)
  max_tokens_to_generate = config.max_target_length - max_prompt_length
  if max_tokens_to_generate <= 0:
    raise ValueError(
        f"max_target_length ({config.max_target_length}) must be greater than max_prompt_length ({max_prompt_length})"
    )

  # MaxText uses -1 to mean "disabled"; vLLM requires top_p in (0, 1].
  top_p = config.decode_sampling_nucleus_p if config.decode_sampling_nucleus_p > 0 else 1.0
  top_k = config.decode_sampling_top_k if config.decode_sampling_top_k > 0 else -1

  rollout_vllm_additional_config = {
      "maxtext_config": {
          "model_name": config.model_name,
          "weight_dtype": config.weight_dtype.name,
          "allow_split_physical_axes": True,
          "debug_sharding": config.debug_sharding,
          "prefuse_moe_weights": config.prefuse_moe_weights,
          "scan_layers": config.scan_layers,
      }
  }

  if config.lora.enable_lora:
    rollout_vllm_additional_config["maxtext_config"]["lora"] = {
        "enable_lora": config.lora.enable_lora,
        "lora_restore_path": config.lora.lora_restore_path,
        "lora_rank": config.lora.lora_rank,
        "lora_alpha": config.lora.lora_alpha,
        "lora_module_path": config.lora.lora_module_path,
    }

  # Create vLLM rollout for inference
  rollout_config = base_rollout.RolloutConfig(
      max_tokens_to_generate=max_tokens_to_generate,
      max_prompt_length=max_prompt_length,
      temperature=config.decode_sampling_temperature,
      top_p=top_p,
      top_k=top_k,
      rollout_vllm_model_version=config.tokenizer_path,
      rollout_vllm_hbm_utilization=config.hbm_utilization_vllm,
      rollout_vllm_init_with_random_weights=True,
      rollout_vllm_tpu_backend_type="jax",
      tensor_parallel_size=(config.ici_tensor_parallelism if config.ici_tensor_parallelism > 0 else 1),
      data_parallel_size=jax.device_count()
      // (config.ici_tensor_parallelism if config.ici_tensor_parallelism > 0 else 1),
      rollout_vllm_additional_config=rollout_vllm_additional_config,
      rollout_vllm_kwargs={"hf_overrides": config.vllm_hf_overrides},
  )
  vllm_rollout = VllmRollout(
      model=tunix_model,
      tokenizer=tokenizer,
      # The cache_config_or_size sets the absolute maximum sequence length.
      # We add 256 as a safety buffer to account for tokens added by
      # other special formatting, which is not part of max_prompt_length.
      cache_config_or_size=max_prompt_length + max_tokens_to_generate + 256,
      mesh=mesh,
      rollout_config=rollout_config,
  )

  # Generate text
  output = vllm_rollout.generate(prompts, rollout_config)
  max_logging.log(f"Prompt: {config.prompt}")
  max_logging.log(f"Output: {output.text[0]}")


def main(argv: Sequence[str]) -> None:
  # Keep these in main(): registering the adapter and setting engine env flags
  # at import time would leak into any process that merely imports this module.
  os.environ["SKIP_JAX_PRECOMPILE"] = "1"
  os.environ["NEW_MODEL_DESIGN"] = "1"

  jax.config.update("jax_default_prng_impl", "unsafe_rbg")
  os.environ["TF_CPP_MIN_LOG_LEVEL"] = "0"
  if "xla_tpu_spmd_rng_bit_generator_unsafe" not in os.environ.get("LIBTPU_INIT_ARGS", ""):
    os.environ["LIBTPU_INIT_ARGS"] = (
        os.environ.get("LIBTPU_INIT_ARGS", "") + " --xla_tpu_spmd_rng_bit_generator_unsafe=true"
    )

  config = pyconfig.initialize(argv)
  adapter.register(config)

  if FLAGS.use_tunix:
    maxtext_model, mesh = model_creation_utils.from_pretrained(config)
    if config.lora.enable_lora:
      maxtext_model = lora_utils.apply_lora_to_model(maxtext_model, mesh, config)
      if config.lora.lora_restore_path:
        lora_utils.restore_lora_from_path(maxtext_model, config)
    decode_with_tunix(config, model=maxtext_model, mesh=mesh)
  else:
    decode_with_vllm(config)


if __name__ == "__main__":
  app.run(main)
