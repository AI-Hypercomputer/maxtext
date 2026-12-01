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
backend (--backend=jetstream) is deprecated and is kept only for models without vLLM multimodal
support, such as Gemma 3 and Llama 4.

Both backends build the same prompt and score the output the same way. The generation budget is
max_target_length - max_prefill_predict_length tokens, and max_target_length must cover the text
tokens plus the image tokens of every example.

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
python3 -m benchmarks.multimodal.multimodal_eval MaxText/configs/base.yml \
  model_name=gemma3-4b tokenizer_path=assets/tokenizer.gemma3 \
  load_parameters_path=gs://maxtext-model-checkpoints/gemma3-4b/multimodal/2025-05-21-23-23-59/checkpoints/0/items \
  base_output_directory=$YOUR_GCS_PATH \
  per_device_batch_size=1 run_name=mmeval_test steps=1 async_checkpointing=false \
  scan_layers=false use_multimodal=true attention=\'dot_product\' \
  max_prefill_predict_length=550 max_target_length=570 per_device_batch_size=1 \
  hf_path=HuggingFaceM4/ChartQA hf_eval_split=test --backend=jetstream

# Llama4-17b-16e on a TPU v5p-128 cluster (images resized to 336x336 for simplicity)
python -m benchmarks.multimodal.multimodal_eval \
  MaxText/configs/base.yml model_name=llama4-17b-16e \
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
from typing import List, Optional, Protocol, Sequence, TYPE_CHECKING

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
from maxtext.multimodal import processor as mm_processor
from maxtext.utils import gcs_utils
from maxtext.utils import max_logging
from maxtext.utils import max_utils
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


def parse_dataset_example(example, hf_dataset_name, local_args):
  """Parse a single example from the HuggingFace dataset."""
  parsed_example = ParsedDatasetExample()
  if hf_dataset_name == "HuggingFaceM4/ChartQA":
    parsed_example.question = example["query"]
    parsed_example.image_np = np.asarray(example["image"].convert("RGB"))  # Convert PIL object to np array
    parsed_example.answer = example["label"][0]
  else:
    raise ValueError(f"Unsupported dataset: {hf_dataset_name}")

  # Resize the image if specified. This helps simplify the llama4's tiling, so we have a fixed input size
  if local_args.image_resize != -1:
    pil_img = Image.fromarray(parsed_example.image_np)
    pil_img = pil_img.resize((local_args.image_resize, local_args.image_resize))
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
    if config.use_multimodal and "qwen" in str(config.decoder_block).lower():
      prompt = mm_processor.reformat_prompt(
          prompt,
          image_placeholder,
          config.model_name,
          num_images=1,
      )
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
    # vLLM is only part of the post-training install, so it is imported only when this backend is selected.
    # pylint: disable=import-outside-toplevel
    from maxtext.inference import vllm_decode
    import maxtext.integration.vllm.maxtext_vllm_adapter as adapter

    # pylint: enable=import-outside-toplevel

    self.use_multimodal = config.use_multimodal
    self.sampling_params = create_vllm_sampling_params(config, tmvp_config)
    adapter.register(config)
    self.llm = vllm_decode.create_vllm_llm(config)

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


def create_vllm_sampling_params(config: Config, tmvp_config: TmvpConfig) -> "SamplingParams":
  """Returns vLLM sampling parameters that match the JetStream backend."""
  from vllm.sampling_params import SamplingParams  # pylint: disable=import-outside-toplevel

  if config.decode_sampling_strategy == "greedy":
    sampling = {"temperature": 0.0}
  else:
    sampling = {
        "temperature": config.decode_sampling_temperature,
        # MaxText disables top-p with -1 and top-k with 0. vLLM disables them with 1.0 and -1.
        "top_p": config.decode_sampling_nucleus_p if config.decode_sampling_nucleus_p > 0 else 1.0,
        "top_k": config.decode_sampling_top_k if config.decode_sampling_top_k > 0 else -1,
    }
  return SamplingParams(
      max_tokens=config.max_target_length - config.max_prefill_predict_length,
      # The JetStream backend stops at the first complete answer block, so stop at its closing tag.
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
    """Runs prefill and greedy decode for one example."""
    config = self.config
    engine = self.engine
    tokenizer = self.tokenizer
    max_prefill_predict_length = config.max_prefill_predict_length

    prefill_length = max_prefill_predict_length
    processor_output = mm_processor.preprocess_image_for_training(image_np, config)
    prefill_length -= mm_processor.get_image_offsets(config=config, processor_output=processor_output)

    # Tokenize the input
    is_bos = config.add_bos and getattr(tokenizer, "bos_id", None) is not None
    tokens, true_length = tokenizer.encode(prompt, is_bos=is_bos, prefill_lengths=[prefill_length])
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


def create_generator(backend: str, config: Config, tmvp_config: TmvpConfig) -> AnswerGenerator:
  """Creates the answer generator for the selected backend."""
  if backend == "vllm":
    return VllmGenerator(config, tmvp_config)
  if backend == "jetstream":
    max_logging.warning(
        "The JetStream backend of multimodal_eval is deprecated. Use --backend=vllm for models with vLLM multimodal"
        " support."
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


def _upload_results(results_data: list[dict], results_file_name: str, result_gcs_path: str) -> None:
  """Saves the results to a CSV file and uploads it to GCS."""
  pd.DataFrame(results_data).to_csv(results_file_name, index=False)
  gcs_utils.upload_blob(result_gcs_path, results_file_name)
  max_logging.log(f"Uploaded the results file to GCS bucket: {result_gcs_path}")


def evaluate(
    config: Config,
    local_args: argparse.Namespace,
    generator: AnswerGenerator,
    dataset: Sequence[dict],
    tmvp_config: TmvpConfig,
) -> list[dict]:
  """Scores the generator on the dataset and returns one result row per example."""
  hf_path = config.hf_path

  # Config for saving csv results
  timestamp = datetime.now().strftime("%Y-%m-%d-%H-%M-%S")
  results_file_name = local_args.tmp_results_file
  result_gcs_path = f"{config.base_output_directory}/{timestamp}.csv" if config.base_output_directory else None
  max_logging.log(f"Results will be saved to {results_file_name} and uploaded to GCS: {result_gcs_path}")
  should_upload = result_gcs_path is not None and jax.process_index() == 0

  num_examples = len(dataset)
  if local_args.num_examples != -1:
    num_examples = min(num_examples, local_args.num_examples)

  results_data = []
  correct_count = 0
  with tqdm(total=num_examples, desc=f"Evaluating {hf_path} dataset") as progress:
    for chunk_start in range(0, num_examples, _EXAMPLES_PER_CHUNK):
      chunk_end = min(chunk_start + _EXAMPLES_PER_CHUNK, num_examples)
      examples = [parse_dataset_example(dataset[idx], hf_path, local_args) for idx in range(chunk_start, chunk_end)]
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
      if should_upload:
        _upload_results(results_data, results_file_name, result_gcs_path)

  if results_data:
    max_logging.log(f"\nFinal accuracy on {hf_path} dataset: {correct_count / len(results_data):.4f}")
  else:
    max_logging.log("No valid predictions were made.")

  if should_upload and local_args.remove_tmp_results and os.path.exists(results_file_name):
    os.remove(results_file_name)
    max_logging.log(f"Removed temporary results file: {results_file_name}")
  return results_data


def main(config, local_args):
  tmvp_config = TmvpConfig()
  generator = create_generator(local_args.backend, config, tmvp_config)
  test_ds = datasets.load_dataset(config.hf_path, "default", split=config.hf_eval_split)
  evaluate(config, local_args, generator, test_ds, tmvp_config)


def validate_config(config):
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
          " without vLLM multimodal support."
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
      help="Resize images to this square size before processing. -1 disables resizing.",
  )

  _local_args, remaining_args = parser.parse_known_args()
  model_args = [sys.argv[0]] + remaining_args

  setup_backend_environment(_local_args.backend)
  cfg = pyconfig.initialize(model_args)
  validate_config(cfg)
  max_utils.print_system_information()
  main(cfg, _local_args)
