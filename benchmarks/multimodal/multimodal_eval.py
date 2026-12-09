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

"""This script runs a multimodal quality benchmark for a trained checkpoint.

Answers are generated with vLLM by default, which needs the post-training install. The JetStream
backend (--backend=jetstream) is deprecated and is kept only for models without a multimodal handler
in the MaxText vLLM adapter (currently only Qwen3-VL has one), such as Gemma 3, Llama 4 and Omni.

Both backends build the same prompt and score the output the same way. The generation budget is
max_target_length - max_prefill_predict_length tokens. JetStream truncates prompts (text plus image
tokens) longer than max_prefill_predict_length. vLLM keeps them and generates fewer new tokens for them,
and a prompt that reaches max_target_length stops the run with an error.

The vLLM backend forwards only the decode_sampling_* values that MaxText's sampler reads for the chosen
strategy. It rejects quantization, dtype, dtype_mm and matmul_precision settings that the MaxText vLLM
adapter would not apply, and a load_parameters_path without the MaxTextForCausalLM override. add_bos has
no effect for Qwen3-VL, whose tokenizer has no BOS token. vLLM reads the Hugging Face token from the
HF_TOKEN environment variable, not from hf_access_token.

With --ckpt_type=base, Qwen and Gemma 4 prompts are in the model's chat format with thinking turned off, as
the Hugging Face chat template writes them for enable_thinking=False, so that Qwen3.5 and Gemma 4 answer
within the generation budget. Gemma 4's chat format starts with <bos>, and the JetStream backend adds no
second BOS token to prompts that already start with one.

--image_resize sets how this script resizes the images. A positive N makes it resize them to N x N on
both backends; on --backend=jetstream, the Qwen3-VL processor then resizes them again, to
config.image_size_for_vit when it is set. 0 turns off this script's resize on both backends, so the vLLM
backend runs at the native resolution, where large images can push prompts past max_target_length,
which vLLM rejects; the JetStream Qwen3-VL processor still resizes images to config.image_size_for_vit.
With the default -1, the vLLM backend resizes them to config.image_size_for_vit (when set) to match the
JetStream processor, and the JetStream backend leaves resizing to the JetStream processor. With
image_size_for_vit unset, the two backends' processors round image sizes differently.

Usage:
# Qwen3-VL-2B on vLLM
python3 -m benchmarks.multimodal.multimodal_eval src/maxtext/configs/base.yml \
  model_name=qwen3-vl-2b tokenizer_path=Qwen/Qwen3-VL-2B-Instruct \
  load_parameters_path=$YOUR_CHECKPOINT_PATH \
  vllm_hf_overrides='{architectures: ["MaxTextForCausalLM"]}' \
  base_output_directory=$YOUR_GCS_PATH \
  use_multimodal=true scan_layers=false max_prefill_predict_length=4096 max_target_length=4160 \
  ici_tensor_parallelism=4 hbm_utilization_vllm=0.5 \
  hf_path=HuggingFaceM4/ChartQA hf_eval_split=test

# Gemma3-4b on a single TPU v4-8 VM
python3 -m benchmarks.multimodal.multimodal_eval src/maxtext/configs/base.yml \
  model_name=gemma3-4b tokenizer_path=assets/tokenizer.gemma3 \
  load_parameters_path=gs://maxtext-model-checkpoints/gemma3-4b/multimodal/2025-05-21-23-23-59/checkpoints/0/items \
  base_output_directory=$YOUR_GCS_PATH \
  per_device_batch_size=1 run_name=mmeval_test steps=1 async_checkpointing=false \
  scan_layers=false use_multimodal=true attention=\'dot_product\' \
  max_prefill_predict_length=550 max_target_length=570 per_device_batch_size=1 \
  hf_path=HuggingFaceM4/ChartQA hf_eval_split=test --backend=jetstream

# Llama4-17b-16e on a TPU v5p-128 cluster (images resized to 336x336 for simplicity)
python -m benchmarks.multimodal.multimodal_eval \
  src/maxtext/configs/base.yml model_name=llama4-17b-16e \
  tokenizer_path=meta-llama/Llama-4-Scout-17B-16E \
  load_parameters_path=gs://maxtext-model-checkpoints/llama4-17b-16e/hybrid/2025-07-22-11-03-20/0/items \
  base_output_directory=$YOUR_GCS_PATH \
  per_device_batch_size=1 run_name=mmeval_test steps=1 async_checkpointing=false \
  scan_layers=true use_multimodal=true attention=\'dot_product\' \
  max_prefill_predict_length=350 max_target_length=370 per_device_batch_size=1 \
  hf_path=HuggingFaceM4/ChartQA hf_eval_split=test hf_access_token=\'$YOUR_HF_ACCESS_TOKEN\' \
  ici_fsdp_parallelism=1 ici_expert_parallelism=16 ici_tensor_parallelism=4 \
  --image_resize=336 --backend=jetstream
"""


import argparse
import os
import sys
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, List, Optional, Protocol, Sequence, TYPE_CHECKING

import absl
from maxtext.inference.inference_utils import str2bool

import datasets
import jax
import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

from maxtext.common.common_types import Config
from maxtext.configs import pyconfig
from maxtext.integration.vllm.convert_utils import uses_maxtext_vllm_adapter
from maxtext.multimodal import processor as mm_processor
from maxtext.utils import gcs_utils
from maxtext.utils import max_logging
from maxtext.utils import max_utils
from maxtext.utils.globals import MAXTEXT_CONFIGS_DIR
from maxtext.trainers.post_train.rl import utils_rl

if TYPE_CHECKING:
  from vllm.sampling_params import SamplingParams


@dataclass
class DebugConfig:
  rl: bool = False


@dataclass
class TmvpConfig:
  solution_start_token: str = "<answer>"
  solution_end_token: str = "</answer>"
  debug: DebugConfig = field(default_factory=DebugConfig)


absl.logging.set_verbosity(absl.logging.INFO)  # for max_logging.log


ASCII_UPPERCASE_A = ord("A")  # ASCII value for uppercase 'A'
SUPPORTED_DATASETS = ["HuggingFaceM4/ChartQA"]
BACKENDS = ("vllm", "jetstream")
# Number of examples sent to the backend at once. Results are saved after each chunk.
_EXAMPLES_PER_CHUNK = 100

# To guide any ckpts converted from HF to answer in the desired format, use a default prompt template
DEFAULT_PROMPT_TEMPLATE = """You are an expert at answering questions based
on provided charts. Your task is to extract the exact answer from the
given context or determine that it's not present.
For numerical answers, provide only the number.
For text answers, provide only the exact text.
For judgement questions, respond with "Yes" or "No".
If not found, output "N/A".
Your output must be only the exact answer within <answer></answer>, with no extra contents.

Example:
Question: What is the capital of France?
Your answer: <answer>Paris</answer>

Chart: {image_placeholder} Question: {question}
"""

# For MaxText SFT ckpts, use a simpler prompt (aligned with input_pipeline_utils.reformat_prompt)
SFT_PROMPT_TEMPLATE = "{image_placeholder}{question}"


@dataclass
class ParsedDatasetExample:
  """Parsed example from the HuggingFace dataset."""

  question: Optional[str] = None
  image_np: Optional[np.ndarray] = None
  choices: Optional[List[str]] = None
  answer: Optional[str] = None


def _is_positive_int(value: Any) -> bool:
  """Returns whether ``value`` is a positive int (excluding bool)."""
  return isinstance(value, int) and not isinstance(value, bool) and value > 0


def resolve_image_resize_size(
    backend: str,
    image_resize: int,
    image_size_for_vit: int | Sequence[int] | None,
    *,
    use_multimodal: bool = True,
) -> tuple[int, int] | None:
  """Returns the PIL (width, height) size that this script resizes images to, or None to leave them unchanged.

  A positive image_resize gives that square size on both backends; on JetStream, the Qwen3-VL processor then resizes
  the images again, to config.image_size_for_vit when it is set. 0 turns off this script's resize on both backends, so
  the vLLM backend runs at the native resolution; the JetStream Qwen3-VL processor still resizes images to
  config.image_size_for_vit. With -1, the vLLM backend resizes to image_size_for_vit (when set) and the JetStream
  backend leaves resizing to its processor. When use_multimodal is False, no resizing is performed.
  """
  if image_resize < -1:
    raise ValueError(f"image_resize must be -1, 0 or a positive integer, got {image_resize}.")
  if not use_multimodal or image_resize == 0:
    return None
  if image_resize > 0:
    return (image_resize, image_resize)
  if backend != "vllm" or image_size_for_vit is None:
    return None
  if _is_positive_int(image_size_for_vit):
    return (image_size_for_vit, image_size_for_vit)
  if (
      isinstance(image_size_for_vit, Sequence)
      and not isinstance(image_size_for_vit, (str, bytes))
      and len(image_size_for_vit) == 2
  ):
    height, width = image_size_for_vit
    if _is_positive_int(height) and _is_positive_int(width):
      # config.image_size_for_vit is [height, width], while PIL.Image.resize expects (width, height).
      return (width, height)
  raise ValueError(
      "image_size_for_vit must be a positive int or [height, width] pair of positive ints, got"
      f" {image_size_for_vit!r}."
  )


def parse_dataset_example(
    example,
    hf_dataset_name: str,
    image_resize_size: tuple[int, int] | None = None,
) -> ParsedDatasetExample:
  """Parse a single example from the HuggingFace dataset."""
  parsed_example = ParsedDatasetExample()
  if hf_dataset_name == "HuggingFaceM4/ChartQA":
    parsed_example.question = example["query"]
    parsed_example.image_np = np.asarray(example["image"].convert("RGB"))  # Convert PIL object to np array
    parsed_example.answer = example["label"][0]
  else:
    raise ValueError(f"Unsupported dataset: {hf_dataset_name}")

  # Resize the image if requested. PIL expects (width, height).
  if image_resize_size is not None:
    pil_img = Image.fromarray(parsed_example.image_np)
    pil_img = pil_img.resize(image_resize_size, resample=Image.Resampling.BICUBIC)
    parsed_example.image_np = np.asarray(pil_img.convert("RGB"))

  return parsed_example


def construct_prompt(
    parsed_dataset_example: ParsedDatasetExample, config, local_args, system_message: Optional[str] = None
):
  """Construct prompt from a parsed dataset example."""
  image_placeholder = config.image_placeholder
  choices_text = (
      "\n".join(f"{chr(ASCII_UPPERCASE_A + idx)}. {choice}" for idx, choice in enumerate(parsed_dataset_example.choices))
      if parsed_dataset_example.choices
      else ""
  )
  if local_args.ckpt_type == "base":
    prompt = DEFAULT_PROMPT_TEMPLATE.format(
        image_placeholder=image_placeholder,
        question=parsed_dataset_example.question,
        choices=choices_text if choices_text else "N/A",
    )
    decoder_block = str(config.decoder_block).lower()
    if config.use_multimodal and ("qwen" in decoder_block or "gemma4" in decoder_block):
      # Instruction-tuned Qwen and Gemma 4 checkpoints continue bare text instead of answering, and models that think
      # by default would spend the whole answer budget thinking, so put the prompt in the chat format with thinking off.
      prompt = mm_processor.reformat_prompt(
          prompt,
          image_placeholder,
          config.model_name,
          num_images=1,
      ) + mm_processor.thinking_off_suffix(config.model_name)
  elif local_args.ckpt_type == "sft":
    prompt = mm_processor.reformat_prompt(
        parsed_dataset_example.question,
        image_placeholder,
        config.model_name,
        num_images=1 if config.use_multimodal else 0,
    )
  else:
    raise ValueError(f"Unsupported ckpt_type: {local_args.ckpt_type}")

  prompt = system_message + "\n\n" + prompt if system_message else prompt
  return prompt


class AnswerGenerator(Protocol):
  """Generates the answer text for a chunk of examples."""

  def generate(self, prompts: Sequence[str], images: Sequence[np.ndarray]) -> list[str]:
    """Returns the generated text for each prompt and its image."""


class VllmGenerator:
  """Generates answers with a MaxText model served by an in-process vLLM engine."""

  def __init__(self, config: Config, tmvp_config: TmvpConfig):
    _validate_vllm_config(config)
    if jax.process_count() > 1:
      raise ValueError(
          "--backend=vllm runs vLLM in-process (VLLM_ENABLE_V1_MULTIPROCESSING=0) and supports single-host setups"
          " only."
      )
    # vLLM is only part of the post-training install, so it is imported only when this backend is selected.
    # pylint: disable=import-outside-toplevel
    from maxtext.inference import vllm_decode
    import maxtext.integration.vllm.maxtext_vllm_adapter as adapter

    # pylint: enable=import-outside-toplevel

    if (
        config.use_multimodal
        and uses_maxtext_vllm_adapter(config)
        and adapter.get_multimodal_handler(config.model_name) is None
    ):
      raise ValueError(
          f"Model {config.model_name!r} has no multimodal handler in the MaxText vLLM adapter. "
          "Use --backend=jetstream instead."
      )

    self.use_multimodal = config.use_multimodal
    self.sampling_params = create_vllm_sampling_params(config, tmvp_config)
    adapter.register(config)
    # Every prompt starts with the same instructions. On TPU, same-step prefix-cache hits read KV pages that the
    # RPA v3 kernel has not written yet and change the outputs, so prefix caching stays off to keep the scores
    # correct: https://github.com/vllm-project/tpu-inference/issues/4038. Re-enable it once that issue is fixed.
    llm_overrides: dict[str, Any] = {"enable_prefix_caching": False}
    if not config.load_parameters_path:
      # Without load_parameters_path, create_vllm_llm defaults to load_format="dummy" (random weights).
      # Here uses_maxtext_vllm_adapter(config) is False, so load the Hugging Face checkpoint of tokenizer_path.
      llm_overrides["load_format"] = "auto"
    self.llm = vllm_decode.create_vllm_llm(config, **llm_overrides)

  def generate(self, prompts: Sequence[str], images: Sequence[np.ndarray]) -> list[str]:
    """Returns the generated text for each prompt and its image."""
    if self.use_multimodal:
      # vLLM's processor expands the single image placeholder in the prompt to the image token count.
      requests = [
          {"prompt": prompt, "multi_modal_data": {"image": image}} for prompt, image in zip(prompts, images, strict=True)
      ]
    else:
      requests = list(prompts)
    outputs = self.llm.generate(requests, self.sampling_params, use_tqdm=False)
    return [output.outputs[0].text for output in outputs]


def _validate_vllm_config(config: Config) -> None:
  """Rejects settings that the vLLM backend would not apply, so that it never scores a different model."""
  if not config.load_parameters_path and uses_maxtext_vllm_adapter(config):
    raise ValueError(
        "load_parameters_path must be set for --backend=vllm with MaxTextForCausalLM; leaving it empty evaluates"
        " random dummy weights."
    )
  if config.load_parameters_path and not uses_maxtext_vllm_adapter(config):
    raise ValueError(
        "load_parameters_path is set, but vLLM reads it only with"
        " vllm_hf_overrides='{architectures: [\"MaxTextForCausalLM\"]}'. Without that override, vLLM would score the"
        " Hugging Face checkpoint of tokenizer_path instead."
    )
  if config.lora.enable_lora:
    raise ValueError(
        "lora.enable_lora is not applied by --backend=vllm: vllm_decode.create_vllm_llm does not forward LoRA"
        " settings. Use --backend=jetstream or merge the LoRA weights first."
    )
  for key in ("quantization", "quantize_kvcache", "checkpoint_is_quantized"):
    if getattr(config, key):
      raise ValueError(
          f"{key} is not applied by --backend=vllm: the MaxText vLLM adapter does not receive it. Use"
          " --backend=jetstream to evaluate a quantized model."
      )
  # create_vllm_llm forwards weight_dtype but not these settings, so the adapter takes them from its own config:
  # configs/inference/vllm.yml with the model config. Remove a key from this check once create_vllm_llm forwards it.
  adapter_config = pyconfig.initialize(
      ["", os.path.join(MAXTEXT_CONFIGS_DIR, "inference", "vllm.yml"), "log_config=False"], model_name=config.model_name
  )
  for key in ("dtype", "dtype_mm", "matmul_precision"):
    value, adapter_value = getattr(config, key), getattr(adapter_config, key)
    if value != adapter_value:
      raise ValueError(
          f"{key}={value} is not applied by --backend=vllm: the MaxText vLLM adapter uses {key}={adapter_value}."
      )

  if config.enable_prefix_caching:
    max_logging.warning(
        "enable_prefix_caching=True is overridden to False on --backend=vllm due to"
        " https://github.com/vllm-project/tpu-inference/issues/4038."
    )
  if config.ici_fsdp_parallelism not in (-1, 1):
    max_logging.warning(
        f"--backend=vllm ignores ici_fsdp_parallelism={config.ici_fsdp_parallelism} and uses"
        " ici_tensor_parallelism, ici_data_parallelism, and ici_expert_parallelism."
    )
  if config.hf_access_token and not os.environ.get("HF_TOKEN"):
    max_logging.warning(
        "--backend=vllm reads HF_TOKEN from the environment rather than hf_access_token;"
        " set HF_TOKEN if Hugging Face authentication is required."
    )


def create_vllm_sampling_params(config: Config, tmvp_config: TmvpConfig) -> "SamplingParams":
  """Returns vLLM sampling parameters for the decode_sampling_* settings, as the JetStream backend applies them.

  Each strategy forwards only the filters that MaxText's sampler (inference_utils.sampling) applies for it. Values that
  the sampler or vLLM would reject or silently ignore raise a ValueError that names the setting.
  """
  from vllm.sampling_params import SamplingParams  # pylint: disable=import-outside-toplevel

  strategy = config.decode_sampling_strategy
  temperature = config.decode_sampling_temperature
  top_p = config.decode_sampling_nucleus_p
  top_k = config.decode_sampling_top_k
  if strategy == "greedy":
    sampling = {"temperature": 0.0}
  elif strategy == "weighted":
    sampling = {"temperature": temperature}
  elif strategy == "nucleus":
    sampling = {"temperature": temperature, "top_p": top_p}
  elif strategy == "topk":
    sampling = {"temperature": temperature, "top_k": top_k}
  elif strategy == "composite":
    sampling = {"temperature": temperature, "top_k": top_k, "top_p": top_p}
  else:
    raise ValueError(f"Unsupported decode_sampling_strategy: {strategy}.")

  if strategy != "greedy" and temperature <= 0:
    raise ValueError(f"decode_sampling_temperature must be positive for every strategy but greedy, got {temperature}.")
  # vLLM turns top-k off for 0 and -1 instead of failing like MaxText.
  if "top_k" in sampling and top_k <= 0:
    raise ValueError(f"decode_sampling_top_k must be positive for the topk and composite strategies, got {top_k}.")
  if "top_p" in sampling:
    if not 0 < top_p <= 1:
      raise ValueError(
          "decode_sampling_nucleus_p must be in (0, 1], the range that vLLM accepts for top_p, for the nucleus and"
          f" composite strategies, got {top_p}."
      )
    if temperature != 1.0:
      max_logging.warning(
          "vLLM applies decode_sampling_temperature before top-p and MaxText applies it after, so the nucleus and"
          " composite strategies sample differently from --backend=jetstream unless the temperature is 1."
      )
  return SamplingParams(
      max_tokens=config.max_target_length - config.max_prefill_predict_length,
      # The JetStream backend stops once utils_rl.extract_answer finds an answer: an answer block or a \boxed
      # expression. Stopping at the first closing tag matches that for answer blocks.
      stop=[tmvp_config.solution_end_token],
      include_stop_str_in_output=True,
      **sampling,
  )


class JetStreamGenerator:
  """Generates answers one example at a time with the deprecated JetStream MaxEngine."""

  def __init__(self, config: Config, tmvp_config: TmvpConfig):
    # JetStream is an optional install, so it is imported only when this backend is selected.
    from maxtext.inference.maxengine import maxengine  # pylint: disable=import-outside-toplevel

    assert config.quantization != "fp8", "fp8 on NVIDIA GPUs is not supported in decode.py yet"
    assert config.quantization != "nanoo_fp8", "NANOO fp8 on AMD MI300/MI325 GPUs is not supported in decode.py yet"

    self.config = config
    self.tmvp_config = tmvp_config
    self.engine = maxengine.MaxEngine(config)
    self.params = self.engine.load_params()
    self.tokenizer = self.engine.build_tokenizer(self.engine.get_tokenizer())

    # Collect possible EOS/stop token IDs across models (Gemma, Qwen, etc.)
    tokenizer = self.tokenizer
    self.eos_token_ids = {tokenizer.eos_id} if getattr(tokenizer, "eos_id", None) is not None else set()
    if hasattr(tokenizer, "stop_tokens"):
      self.eos_token_ids.update(tokenizer.stop_tokens)
    if hasattr(tokenizer, "tokenizer"):
      vocab = tokenizer.tokenizer.get_vocab()
      for token in ("<end_of_turn>", "<eos>", "<|im_end|>", "<|endoftext|>"):
        if token in vocab:
          self.eos_token_ids.add(vocab[token])

  def generate(self, prompts: Sequence[str], images: Sequence[np.ndarray]) -> list[str]:
    """Returns the generated text for each prompt and its image."""
    return [self._generate_one(prompt, image) for prompt, image in zip(prompts, images, strict=True)]

  def _generate_one(self, prompt: str, image_np: np.ndarray) -> str:
    """Runs prefill and decode for one example with the decode_sampling_* settings of the config."""
    config = self.config
    engine = self.engine
    tokenizer = self.tokenizer
    max_prefill_predict_length = config.max_prefill_predict_length

    prefill_length = max_prefill_predict_length
    processor_output = mm_processor.preprocess_image_for_training(image_np, config)
    prefill_length -= mm_processor.get_image_offsets(config=config, processor_output=processor_output)

    tokens, true_length = encode_prompt(tokenizer, prompt, add_bos=config.add_bos, prefill_length=prefill_length)
    position_ids = None
    mrope_position_deltas = None

    if config.use_multimodal:
      tokens = mm_processor.prepare_text_for_image_fusion(tokens=tokens, config=config, processor_output=processor_output)
      image_offsets = mm_processor.get_image_offsets(config=config, processor_output=processor_output)
      true_length += image_offsets

      if config.use_mrope:
        from maxtext.multimodal import processor_qwen3_omni  # pylint: disable=import-outside-toplevel

        position_ids, mrope_position_deltas = processor_qwen3_omni.get_rope_index(
            input_ids=tokens[np.newaxis, :],  # Add batch dimension for processing
            image_grid_thw=processor_output.pixel_grid_thw,  # pytype: disable=attribute-error
            video_grid_thw=processor_output.video_grid_thw,  # pytype: disable=attribute-error
            attention_mask=np.ones_like(tokens)[np.newaxis, :],
            use_audio_in_video=config.use_audio and getattr(processor_output, "num_videos", 0) > 0,
            audio_lengths=processor_output.audio_lengths,  # pytype: disable=attribute-error
            second_per_grids=processor_output.video_second_per_grid,  # pytype: disable=attribute-error
            spatial_merge_size=config.spatial_merge_size_for_vit,  # pytype: disable=attribute-error
            position_id_per_seconds=config.position_id_per_seconds,
            config=config,
        )

    if true_length > max_prefill_predict_length:
      max_logging.log(
          f"Warning: Prompt length {true_length} exceeds max prefill length" f" {max_prefill_predict_length}. Truncating."
      )
      tokens = tokens[:max_prefill_predict_length]
      true_length = max_prefill_predict_length

    # Perform prefill
    slot = 0
    prefill_result, first_token = engine.prefill(
        params=self.params,
        padded_tokens=tokens,
        positions=position_ids,
        mrope_deltas=mrope_position_deltas,
        images=processor_output.pixel_values if config.use_multimodal else None,
        image_masks=getattr(processor_output, "pixel_mask", None)
        if config.use_multimodal and "llama4" in config.model_name
        else None,
        audio_values=getattr(processor_output, "audio_values", None) if config.use_audio else None,
        audio_masks=getattr(processor_output, "audio_mask", None) if config.use_audio else None,
        true_length=true_length,
        slot=slot,
    )

    # Initialize decode state
    decode_state = engine.init_decode_state()
    decode_state = engine.insert(prefill_result, decode_state, slot=slot)

    sampled_tokens = [first_token.get_result_at_slot(slot).tokens.item()]
    output = ""
    for _ in range(max_prefill_predict_length, config.max_target_length):
      # Decode generated tokens so far and stop once they hold a complete answer
      output = tokenizer.decode(sampled_tokens)
      if utils_rl.extract_answer(output, self.tmvp_config) != utils_rl.FALLBACK_ANSWER:
        break

      # Generate next token
      decode_state, sampled_token = engine.generate(self.params, decode_state)
      sampled_tokens.append(sampled_token.get_result_at_slot(slot).tokens.item())
      if sampled_tokens[-1] in self.eos_token_ids:
        break
    return output


def encode_prompt(tokenizer, prompt: str, *, add_bos: bool, prefill_length: int) -> tuple[np.ndarray, int]:
  """Tokenizes a prompt for the JetStream backend so that it starts with exactly one BOS token when add_bos is set.

  Some chat formats write the BOS token into the prompt text (Gemma 4's starts with <bos>); those prompts get no second
  one from the tokenizer, which is also what vLLM sends for them.
  """
  tokens, true_length = tokenizer.encode(prompt, is_bos=False, prefill_lengths=[prefill_length])
  bos_id = getattr(tokenizer, "bos_id", None)
  if add_bos and bos_id is not None and (true_length == 0 or tokens[0] != bos_id):
    tokens, true_length = tokenizer.encode(prompt, is_bos=True, prefill_lengths=[prefill_length])
  return tokens, true_length


def create_generator(backend: str, config: Config, tmvp_config: TmvpConfig) -> AnswerGenerator:
  """Creates the answer generator for the selected backend."""
  if backend == "vllm":
    return VllmGenerator(config, tmvp_config)
  if backend == "jetstream":
    max_logging.warning(
        "The JetStream backend of multimodal_eval is deprecated. Use --backend=vllm for models with a multimodal"
        " handler in the MaxText vLLM adapter."
    )
    return JetStreamGenerator(config, tmvp_config)
  raise ValueError(f"Unsupported backend: {backend}. Supported backends are: {BACKENDS}.")


def setup_backend_environment(backend: str) -> None:
  """Sets the JAX and engine flags of the backend. Call this before pyconfig.initialize."""
  jax.config.update("jax_default_prng_impl", "unsafe_rbg")
  if backend == "vllm":
    # vLLM is only part of the post-training install, so it is imported only when this backend is selected.
    from maxtext.inference import vllm_score  # pylint: disable=import-outside-toplevel

    # The engine must run in this process because pyconfig.initialize already starts the JAX TPU backend here.
    vllm_score.setup_scoring_environment()


def _save_results(results_data: list[dict], results_file_name: str, output_dir: str, timestamp: str) -> None:
  """Saves the results to a CSV file and persists them to GCS or a local output directory."""
  df = pd.DataFrame(results_data)
  df.to_csv(results_file_name, index=False)
  if output_dir.startswith("gs://"):
    result_gcs_path = f"{output_dir}/{timestamp}.csv"
    gcs_utils.upload_blob(result_gcs_path, results_file_name)
    max_logging.log(f"Uploaded the results file to GCS bucket: {result_gcs_path}")
  elif output_dir:
    os.makedirs(output_dir, exist_ok=True)
    local_output_path = os.path.join(output_dir, f"{timestamp}.csv")
    df.to_csv(local_output_path, index=False)
    max_logging.log(f"Saved the results file locally: {local_output_path}")


def evaluate(
    config: Config,
    local_args: argparse.Namespace,
    generator: AnswerGenerator,
    dataset: Sequence[dict],
    tmvp_config: TmvpConfig,
    *,
    image_resize_size: tuple[int, int] | None,
) -> list[dict]:
  """Scores the generator on the dataset and returns one result row per example.

  image_resize_size is the PIL (width, height) size from resolve_image_resize_size, or None to leave images unchanged.
  """
  hf_path = config.hf_path

  # Config for saving csv results
  timestamp = datetime.now().strftime("%Y-%m-%d-%H-%M-%S")
  results_file_name = local_args.tmp_results_file
  output_dir = config.base_output_directory.rstrip("/")
  is_primary = jax.process_index() == 0
  if output_dir.startswith("gs://"):
    max_logging.log(f"Results will be saved to {results_file_name} and uploaded to GCS: {output_dir}/{timestamp}.csv")
  elif output_dir:
    max_logging.log(
        f"Results will be saved to {results_file_name} and saved locally to {os.path.join(output_dir, f'{timestamp}.csv')}"
    )
  else:
    max_logging.log(f"Results will be saved to {results_file_name}")

  num_examples = len(dataset)
  if local_args.num_examples != -1:
    num_examples = min(num_examples, local_args.num_examples)

  results_data = []
  correct_count = 0
  with tqdm(total=num_examples, desc=f"Evaluating {hf_path} dataset") as progress:
    for chunk_start in range(0, num_examples, _EXAMPLES_PER_CHUNK):
      chunk_end = min(chunk_start + _EXAMPLES_PER_CHUNK, num_examples)
      examples = [
          parse_dataset_example(dataset[idx], hf_path, image_resize_size) for idx in range(chunk_start, chunk_end)
      ]
      prompts = [construct_prompt(example, config, local_args) for example in examples]
      outputs = generator.generate(prompts, [example.image_np for example in examples])

      for example, output in zip(examples, outputs, strict=True):
        # If fails to parse answer, use the raw output as the predicted answer for correctness checking
        predicted_answer = utils_rl.extract_answer(output, tmvp_config)
        if predicted_answer == utils_rl.FALLBACK_ANSWER:
          predicted_answer = output
        is_correct, _ = utils_rl.check_correctness(predicted_answer, [example.answer], tmvp_config)

        question_id = len(results_data) + 1
        max_logging.log(
            f"{question_id} | {example.question}\n"
            f"[Model output] {output}\n"
            f"[Label answer] {example.answer}\n"
            f"Matching: {is_correct}"
        )
        results_data.append(
            {
                "question ID": question_id,
                "question": example.question,
                "label": example.answer,
                "output": output,
                "is_correct": is_correct,
            }
        )
        if is_correct:
          correct_count += 1
        max_logging.log(f"Running accuracy: {correct_count / question_id:.4f} | Processed: {question_id}/{len(dataset)}")

      progress.update(len(examples))
      if is_primary:
        _save_results(results_data, results_file_name, output_dir, timestamp)

  if results_data:
    max_logging.log(f"\nFinal accuracy on {hf_path} dataset: {correct_count / len(results_data):.4f}")
  else:
    max_logging.log("No valid predictions were made.")

  if is_primary and output_dir and local_args.remove_tmp_results and os.path.exists(results_file_name):
    os.remove(results_file_name)
    max_logging.log(f"Removed temporary results file: {results_file_name}")
  return results_data


def main(config, local_args):
  # Resolve the resize once, before the model and the dataset load, so that an invalid value fails fast.
  image_resize_size = resolve_image_resize_size(
      local_args.backend,
      local_args.image_resize,
      config.image_size_for_vit,
      use_multimodal=config.use_multimodal,
  )
  if local_args.backend == "vllm" and local_args.image_resize == 0 and config.use_multimodal:
    max_logging.warning(
        "--image_resize=0 on --backend=vllm runs images at native resolution, which can exceed max_target_length"
        " and triggers a separate XLA vision-encoder compilation for each unique image grid size."
    )
  tmvp_config = TmvpConfig()
  generator = create_generator(local_args.backend, config, tmvp_config)
  test_ds = datasets.load_dataset(config.hf_path, "default", split=config.hf_eval_split)
  evaluate(config, local_args, generator, test_ds, tmvp_config, image_resize_size=image_resize_size)


def validate_config(config):
  """Fails fast on configs that this script cannot evaluate, on either backend."""
  assert not config.load_full_state_path, (
      "Decode doesn't operate on full states! Convert to parameter checkpoint"
      " first. Using generate_param_only_checkpoint."
  )
  assert (
      config.hf_path
  ), "For benchmark evaluation, please specify the HuggingFace dataset name using the hf_path config field."
  assert config.hf_path in SUPPORTED_DATASETS, (
      f"Unsupported dataset {config.hf_path}. Supported datasets are: {SUPPORTED_DATASETS}."
      " Please add support for your desired dataset in the code of multimodal_eval.py."
  )
  if config.max_target_length <= config.max_prefill_predict_length:
    raise ValueError(
        f"max_target_length={config.max_target_length} must be greater than max_prefill_predict_length="
        f"{config.max_prefill_predict_length}: the difference is the number of tokens generated for each answer."
    )


if __name__ == "__main__":
  parser = argparse.ArgumentParser()
  parser.add_argument(
      "--backend",
      type=str,
      required=False,
      default="vllm",
      choices=BACKENDS,
      help=(
          "Inference backend that generates the answers. 'jetstream' is deprecated and is kept only for models"
          " without a multimodal handler in the MaxText vLLM adapter (currently only Qwen3-VL has one)."
      ),
  )
  parser.add_argument(
      "--num_examples", type=int, required=False, default=-1, help="Number of examples to evaluate. Default to -1 (all)."
  )
  parser.add_argument(
      "--tmp_results_file",
      type=str,
      required=False,
      default="mm_eval_results.csv",
      help="Temporary results CSV file path.",
  )
  parser.add_argument(
      "--remove_tmp_results",
      type=str2bool,
      required=False,
      default=True,
      help="Whether to remove the temporary results CSV file after uploading to GCS.",
  )
  parser.add_argument(
      "--ckpt_type",
      type=str,
      required=False,
      default="base",
      choices=["base", "sft"],
      help=(
          "Checkpoint type: 'base' (uses DEFAULT_PROMPT_TEMPLATE) or 'sft' (uses"
          " SFT_PROMPT_TEMPLATE with model-specific reformat_prompt)."
      ),
  )
  parser.add_argument(
      "--image_resize",
      type=int,
      required=False,
      default=-1,
      help=(
          "Resize images to this square size before processing; on --backend=jetstream, the Qwen3-VL processor then"
          " resizes them again, to config.image_size_for_vit when it is set. 0 turns off this script's resize on both"
          " backends, so --backend=vllm runs at native resolution (large images can exceed max_target_length and each"
          " unique image grid triggers a separate XLA vision-encoder compilation); the JetStream Qwen3-VL processor"
          " still resizes to config.image_size_for_vit. With -1 (default), --backend=vllm resizes to"
          " config.image_size_for_vit (when set) and --backend=jetstream leaves resizing to its processor."
      ),
  )

  _local_args, remaining_args = parser.parse_known_args()
  model_args = [sys.argv[0]] + remaining_args

  setup_backend_environment(_local_args.backend)
  cfg = pyconfig.initialize(model_args)
  validate_config(cfg)
  max_utils.print_system_information()
  main(cfg, _local_args)
