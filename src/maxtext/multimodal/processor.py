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

"""Multimodal data preprocessor router."""

from maxtext.common.common_types import AudioDecoderBlockType
from maxtext.multimodal import utils as mm_utils

# model_name -> (vision_encoder_block, decoder_block) mapping
_MODEL_TO_BLOCKS = {
    # Gemma 3
    "gemma3-4b": ("gemma3", "gemma3"),
    "gemma3-12b": ("gemma3", "gemma3"),
    "gemma3-27b": ("gemma3", "gemma3"),
    # Gemma 4
    "gemma4-26b": ("gemma4", "gemma4"),
    "gemma4-31b": ("gemma4", "gemma4"),
    "gemma4-e2b": ("gemma4", "gemma4_small"),
    "gemma4-e4b": ("gemma4", "gemma4_small"),
    # Llama 4
    "llama4-17b-16e": ("llama4", "llama4"),
    "llama4-17b-128e": ("llama4", "llama4"),
    # Qwen 3 & 3.5
    "qwen3-omni-30b-a3b": ("qwen3_omni", "qwen3_moe"),
    "qwen3-vl-2b": ("qwen3_vl", "qwen3"),
    "qwen3-vl-4b": ("qwen3_vl", "qwen3"),
    "qwen3-vl-30b-a3b": ("qwen3_vl", "qwen3_moe"),
    "qwen3.5-9b": ("qwen3_5", "qwen3_5"),
    "qwen3.5-35b-a3b": ("qwen3_5", "qwen3_5"),
    "qwen3.5-35b-a3b-fp8": ("qwen3_5", "qwen3_5"),
    "qwen3.5-35b-fp8": ("qwen3_5", "qwen3_5"),
    "qwen3.5-397b-a17b": ("qwen3_5", "qwen3_5"),
    "qwen3.5-397b-a17b-fp8": ("qwen3_5", "qwen3_5"),
    # Stitched model
    "maxtext-omni-gemma3-qwen3": ("gemma3", "qwen3"),
    # Weaver
    "weaver-mini": ("qwen3_vl", "qwen3"),
    "weaver-max": ("qwen3_vl", "qwen3"),
    # Ming (audio-only, no vision tower)
    "ming-3.0-audio-tiny": (None, "ming"),
    # DeepSeek V4.1
    "deepseek4.1-flash": ("deepseek41", "deepseek41"),
    "deepseek4.1-flash-mini": ("deepseek41", "deepseek41"),
}


def _get_vision_block(config_or_name):
  """Extract vision encoder architecture from config."""
  # If input is config, extract vision_encoder name
  if hasattr(config_or_name, "vision_encoder_block"):
    block = config_or_name.vision_encoder_block
    block_val = getattr(block, "value", str(block)).lower()
    if block_val != "none":
      return block_val
  # If input is model_name (backward compatibility), find its corresponding encoder
  elif isinstance(config_or_name, str):
    if config_or_name.lower() in _MODEL_TO_BLOCKS:
      return _MODEL_TO_BLOCKS[config_or_name.lower()][0]
  # If non-vision model, return None
  return None


def _get_decoder_block(config_or_name):
  """Extract decoder architecture from config."""
  # If input is config, extract decoder name
  if hasattr(config_or_name, "decoder_block"):
    block = config_or_name.decoder_block
    block_val = getattr(block, "value", str(block)).lower()
    if block_val != "default":
      return block_val
  # If input is model_name (backward compatibility), find its corresponding decoder
  elif isinstance(config_or_name, str):
    if config_or_name.lower() in _MODEL_TO_BLOCKS:
      return _MODEL_TO_BLOCKS[config_or_name.lower()][1]
  # If decoder_block not found or is default, return model_name/default
  return str(getattr(config_or_name, "model_name", config_or_name)).lower()


def preprocess_mm_data(config):
  """Preprocesses multimodal data based on the provided configuration.
  Routes to the appropriate preprocessing function based on the vision architecture.

  Args:
    config: A `pyconfig.Config` object containing configuration parameters.

  Returns:
    A `PreprocessorOutput` object containing the processed multimodal data.
  """
  processor_outputs = mm_utils.PreprocessorOutput()
  vision_block = _get_vision_block(config)

  if vision_block in ["gemma3"]:
    from maxtext.multimodal.processor_gemma3 import preprocess_mm_data_gemma3  # pylint: disable=import-outside-toplevel

    images = [mm_utils.load_image_from_path(p) for p in config.image_path.split(",")]
    processor_outputs = preprocess_mm_data_gemma3(images)
  elif vision_block in ["gemma4"]:
    from maxtext.multimodal.processor_gemma4 import preprocess_mm_data_gemma4  # pylint: disable=import-outside-toplevel

    images = [mm_utils.load_image_from_path(p) for p in config.image_path.split(",")]
    processor_outputs = preprocess_mm_data_gemma4(images)
  elif vision_block in ["llama4"]:
    from maxtext.multimodal.processor_llama4 import preprocess_mm_data_llama4  # pylint: disable=import-outside-toplevel

    images = [mm_utils.load_image_from_path(p) for p in config.image_path.split(",")]
    processor_outputs = preprocess_mm_data_llama4(images)
  elif vision_block in ["qwen3_omni", "qwen3_vl", "qwen3_5"]:
    from maxtext.multimodal.processor_qwen3_omni import preprocess_mm_data_qwen3_omni  # pylint: disable=import-outside-toplevel

    processor_outputs = preprocess_mm_data_qwen3_omni(config)
  elif vision_block in ["deepseek41"]:
    from maxtext.multimodal.processor_deepseek41 import preprocess_mm_data_deepseek41  # pylint: disable=import-outside-toplevel

    images = [mm_utils.load_image_from_path(p) for p in config.image_path.split(",") if p]
    processor_outputs = preprocess_mm_data_deepseek41(images, config)
  elif _get_decoder_block(config) in ["ming"]:
    from maxtext.multimodal.processor_ming import preprocess_mm_data_ming  # pylint: disable=import-outside-toplevel

    processor_outputs = preprocess_mm_data_ming(config)
  else:
    raise ValueError(
        f"Model {config.model_name} (vision block {vision_block}) not supported for multimodal preprocessing."
    )

  return processor_outputs


def preprocess_image_for_training(image, config):
  """Preprocesses a single image for training based on the vision architecture."""
  vision_block = _get_vision_block(config)
  if vision_block in ["gemma3"]:
    from maxtext.multimodal.processor_gemma3 import preprocess_mm_data_gemma3  # pylint: disable=import-outside-toplevel

    return preprocess_mm_data_gemma3(image)
  elif vision_block in ["gemma4"]:
    from maxtext.multimodal.processor_gemma4 import preprocess_mm_data_gemma4  # pylint: disable=import-outside-toplevel

    return preprocess_mm_data_gemma4(image)
  elif vision_block in ["llama4"]:
    from maxtext.multimodal.processor_llama4 import preprocess_mm_data_llama4  # pylint: disable=import-outside-toplevel

    return preprocess_mm_data_llama4(image)
  elif vision_block in ["qwen3_omni", "qwen3_vl", "qwen3_5"]:
    from maxtext.multimodal.processor_qwen3_omni import preprocess_mm_data_qwen3_omni_for_training  # pylint: disable=import-outside-toplevel

    return preprocess_mm_data_qwen3_omni_for_training(image, config)
  elif vision_block in ["deepseek41"]:
    from maxtext.multimodal.processor_deepseek41 import preprocess_mm_data_deepseek41  # pylint: disable=import-outside-toplevel

    return preprocess_mm_data_deepseek41(image, config)
  else:
    raise ValueError(f"Model {config.model_name} (vision block {vision_block}) not supported for image preprocessing.")


def preprocess_audio_for_training(audio, config, max_mel_frames=None):
  """Preprocesses one dataset audio value (HF `Audio` dict, bytes or path) into static-shape features.

  Clips are padded / truncated to `max_mel_frames` (default `config.audio_max_mel_frames`).
  """
  decoder_block = _get_decoder_block(config)
  if decoder_block in ["ming"]:
    from maxtext.multimodal.processor_ming import preprocess_audio_for_training_ming  # pylint: disable=import-outside-toplevel

    frames = config.audio_max_mel_frames if max_mel_frames is None else max_mel_frames
    return preprocess_audio_for_training_ming(audio, frames)
  raise ValueError(
      f"Model {config.model_name} (decoder block {decoder_block}) not supported for audio SFT preprocessing."
  )


def get_image_offsets(config, processor_output: mm_utils.PreprocessorOutput | None):
  """Get the increase in total token count after inserting image token placeholders"""
  vision_block = _get_vision_block(config)
  decoder_block = _get_decoder_block(config)

  if "maxtext-omni" in getattr(config, "model_name", ""):
    from maxtext.experimental.omni_pipeline.utils import processor_maxtext_omni  # pylint: disable=import-outside-toplevel

    return processor_maxtext_omni.get_image_offsets_omni(vision_block, decoder_block, processor_output)
  elif vision_block in ["gemma3"]:
    from maxtext.multimodal.processor_gemma3 import get_image_offsets_gemma3  # pylint: disable=import-outside-toplevel

    return get_image_offsets_gemma3(processor_output)
  elif vision_block in ["gemma4"]:
    from maxtext.multimodal.processor_gemma4 import get_image_offsets_gemma4  # pylint: disable=import-outside-toplevel

    return get_image_offsets_gemma4(processor_output)
  elif vision_block in ["llama4"]:
    from maxtext.multimodal.processor_llama4 import get_image_offsets_llama4  # pylint: disable=import-outside-toplevel

    return get_image_offsets_llama4(processor_output)
  elif vision_block in ["qwen3_omni", "qwen3_vl", "qwen3_5"]:
    from maxtext.multimodal.processor_qwen3_omni import get_mm_offsets_qwen3_omni  # pylint: disable=import-outside-toplevel

    return get_mm_offsets_qwen3_omni(config, processor_output)
  elif vision_block in ["deepseek41"]:
    from maxtext.multimodal.processor_deepseek41 import get_image_offsets_deepseek41  # pylint: disable=import-outside-toplevel

    return get_image_offsets_deepseek41(config, processor_output)
  elif decoder_block in ["ming"]:
    from maxtext.multimodal.processor_ming import get_audio_offsets_ming  # pylint: disable=import-outside-toplevel

    return get_audio_offsets_ming(processor_output)
  else:
    return 0


def reformat_prompt(
    prompt,
    image_placeholder,
    model_name,
    num_images,
    video_placeholder="<|video|>",
    num_videos=0,
    audio_placeholder="<|audio|>",
    num_audios=0,
):
  """Reformat prompt for different models."""
  vision_block = _get_vision_block(model_name)
  decoder_block = _get_decoder_block(model_name)
  if vision_block is None and decoder_block != "ming":
    return prompt

  if decoder_block in ["gemma3"]:
    from maxtext.multimodal.processor_gemma3 import reformat_prompt_gemma3  # pylint: disable=import-outside-toplevel

    return reformat_prompt_gemma3(prompt, image_placeholder, num_images)
  elif decoder_block in ["gemma4", "gemma4_small"]:
    from maxtext.multimodal.processor_gemma4 import reformat_prompt_gemma4  # pylint: disable=import-outside-toplevel

    return reformat_prompt_gemma4(prompt, image_placeholder, num_images)
  elif decoder_block in ["llama4"]:
    from maxtext.multimodal.processor_llama4 import reformat_prompt_llama4  # pylint: disable=import-outside-toplevel

    return reformat_prompt_llama4(prompt, image_placeholder, num_images)
  elif decoder_block in ["qwen3", "qwen3_moe", "qwen3_5"]:
    from maxtext.multimodal.processor_qwen3_omni import reformat_prompt_qwen3_omni  # pylint: disable=import-outside-toplevel

    return reformat_prompt_qwen3_omni(
        prompt=prompt,
        image_placeholder=image_placeholder,
        num_images=num_images,
        video_placeholder=video_placeholder,
        num_videos=num_videos,
    )
  elif decoder_block in ["deepseek41"]:
    from maxtext.multimodal.processor_deepseek41 import reformat_prompt_deepseek41  # pylint: disable=import-outside-toplevel

    return reformat_prompt_deepseek41(prompt, image_placeholder, num_images)
  elif decoder_block in ["ming"]:
    from maxtext.multimodal.processor_ming import reformat_prompt_ming  # pylint: disable=import-outside-toplevel

    return reformat_prompt_ming(prompt, audio_placeholder=audio_placeholder, num_audios=num_audios)
  else:
    return prompt


def thinking_off_suffix(model_name):
  """Returns the text that turns thinking off when appended to a `reformat_prompt` output.

  `reformat_prompt` ends where the model turn starts. Qwen3.5 and Gemma 4 26B/31B open a thinking block there unless
  the prompt has already closed one, which is what their Hugging Face chat templates write for `enable_thinking=False`.
  Gemma 4 E2B/E4B get no such block from their template (with one, they write their reasoning into the answer), and
  the other models do not think, so their suffix is empty.
  """
  if _get_vision_block(model_name) is None:
    return ""
  decoder_block = _get_decoder_block(model_name)
  if decoder_block == "qwen3_5":
    return "<think>\n\n</think>\n\n"
  if decoder_block == "gemma4":
    return "<|channel>thought\n<channel|>"
  return ""


def reformatted_prompt_needs_bos(model_name):
  """Whether the BOS token id has to be prepended to the tokens of a `reformat_prompt` output.

  The chat formats written by `reformat_prompt` either spell out their BOS token (Gemma 4's `<bos>`, Llama 4's
  `<|begin_of_text|>`) or have none (Qwen3). Gemma 3's format starts with `<bos>` as well, but it is left to the token
  ids because the Gemma 3 SentencePiece tokenizer does not parse `<bos>` written in text. Callers that skip the
  tokenizer's own BOS (decoding with a chat-template tokenizer, multimodal SFT) must add it back: without BOS, Gemma 3
  output is unreliable, e.g. an immediate `<end_of_turn>` (an empty answer).
  """
  return _get_vision_block(model_name) is not None and _get_decoder_block(model_name) == "gemma3"


def reformat_response(response, model_name):
  """Reformat response for different models."""
  vision_block = _get_vision_block(model_name)
  decoder_block = _get_decoder_block(model_name)
  if vision_block is None and decoder_block != "ming":
    return response

  if decoder_block in ["llama4"]:
    formatted_response = f"{response}<|eot|>"
    return formatted_response
  elif decoder_block in ["gemma3"]:
    formatted_response = f"{response}<end_of_turn>"
    return formatted_response
  elif decoder_block in ["gemma4", "gemma4_small"]:
    formatted_response = f"{response}<turn|>"
    return formatted_response
  elif decoder_block in ["qwen3", "qwen3_moe", "qwen3_5"]:
    formatted_response = f"{response}<|im_end|>"
    return formatted_response
  elif decoder_block in ["deepseek41"]:
    from maxtext.multimodal.processor_deepseek41 import reformat_response_deepseek41  # pylint: disable=import-outside-toplevel

    return reformat_response_deepseek41(response)
  elif decoder_block in ["ming"]:
    formatted_response = f"{response}<|role_end|>"
    return formatted_response
  else:
    return response


def prepare_text_for_image_fusion(tokens, config, processor_output=None):
  """Prepare text by adding extra tokens for image fusion based on the model."""
  vision_block = _get_vision_block(config)
  decoder_block = _get_decoder_block(config)

  if "maxtext-omni" in getattr(config, "model_name", ""):
    from maxtext.experimental.omni_pipeline.utils import processor_maxtext_omni  # pylint: disable=import-outside-toplevel

    return processor_maxtext_omni.add_extra_tokens_for_omni(
        tokens, vision_block, decoder_block, processor_output=processor_output
    )
  elif vision_block in ["gemma3"]:
    from maxtext.multimodal.processor_gemma3 import add_extra_tokens_for_images_gemma3  # pylint: disable=import-outside-toplevel

    return add_extra_tokens_for_images_gemma3(
        tokens, max_num_images=processor_output.num_images  # pyrefly: ignore[missing-attribute]
    )  # pyrefly: ignore[missing-attribute]
  elif vision_block in ["gemma4"]:
    from maxtext.multimodal.processor_gemma4 import add_extra_tokens_for_images_gemma4  # pylint: disable=import-outside-toplevel

    return add_extra_tokens_for_images_gemma4(
        tokens, max_num_images=processor_output.num_images  # pyrefly: ignore[missing-attribute]
    )  # pyrefly: ignore[missing-attribute]
  elif vision_block in ["llama4"]:
    from maxtext.multimodal.processor_llama4 import add_extra_tokens_for_images_llama4  # pylint: disable=import-outside-toplevel

    return add_extra_tokens_for_images_llama4(tokens, processor_output)  # pyrefly: ignore[bad-argument-type]
  elif vision_block in ["qwen3_omni", "qwen3_vl", "qwen3_5"]:
    from maxtext.multimodal.processor_qwen3_omni import add_extra_tokens_for_qwen3_omni  # pylint: disable=import-outside-toplevel

    return add_extra_tokens_for_qwen3_omni(tokens, config, processor_output)
  elif vision_block in ["deepseek41"]:
    from maxtext.multimodal.processor_deepseek41 import add_extra_tokens_for_images_deepseek41  # pylint: disable=import-outside-toplevel

    return add_extra_tokens_for_images_deepseek41(tokens, config, processor_output)
  elif decoder_block in ["ming"]:
    from maxtext.multimodal.processor_ming import add_extra_tokens_for_ming  # pylint: disable=import-outside-toplevel

    return add_extra_tokens_for_ming(tokens, processor_output)
  else:
    raise ValueError(f"Model {config.model_name} (vision block {vision_block}) does not support multimodal inference.")


def get_dummy_image_shape_for_init(model_name, batch_size=1, num_image_per_sequence=1, config=None):
  """Return the shape of the dummy image for specific model's initialization."""
  image_shape = ()
  vision_block = _get_vision_block(model_name)
  if vision_block is None and config is not None:
    cand_block = _get_vision_block(config)
    if cand_block in {b for b, _ in _MODEL_TO_BLOCKS.values() if b is not None}:
      vision_block = cand_block
  if vision_block in ["gemma3"]:
    from maxtext.multimodal.processor_gemma3 import get_dummy_image_shape_for_init_gemma3  # pylint: disable=import-outside-toplevel

    image_shape = get_dummy_image_shape_for_init_gemma3(batch_size, num_image_per_sequence)
  elif vision_block in ["gemma4"]:
    from maxtext.multimodal.processor_gemma4 import get_dummy_image_shape_for_init_gemma4  # pylint: disable=import-outside-toplevel

    image_shape = get_dummy_image_shape_for_init_gemma4(batch_size, num_image_per_sequence)
  elif vision_block in ["llama4"]:
    from maxtext.multimodal.processor_llama4 import get_dummy_image_shape_for_init_llama4  # pylint: disable=import-outside-toplevel

    image_shape = get_dummy_image_shape_for_init_llama4(batch_size, num_image_per_sequence)
  elif vision_block in ["qwen3_omni", "qwen3_vl", "qwen3_5"]:
    from maxtext.multimodal.processor_qwen3_omni import get_dummy_image_shape_for_init_qwen3_omni  # pylint: disable=import-outside-toplevel

    image_shape = get_dummy_image_shape_for_init_qwen3_omni(batch_size)
  elif vision_block in ["deepseek41"]:
    from maxtext.multimodal.processor_deepseek41 import get_dummy_image_shape_for_init_deepseek41  # pylint: disable=import-outside-toplevel

    image_shape = get_dummy_image_shape_for_init_deepseek41(
        batch_size=batch_size, num_image_per_sequence=num_image_per_sequence, config=config
    )
  return image_shape


def get_dummy_audio_shape_for_init(config, batch_size: int | None = None):
  """Return the shape of the dummy audio for specific model's initialization.

  Args:
    config: Model configuration containing audio parameters
    batch_size: Optional leading batch dimension; defaults to `config.micro_batch_size_to_train_on`.

  Returns:
    Tuple representing audio shape: (batch, num_mel_bins, audio_length) or (batch, T_mel, num_mel_bins)
    Returns empty tuple if audio is not configured for the model
  """
  audio_shape = ()
  if config.model_name.startswith("qwen3-omni"):
    from maxtext.multimodal.processor_qwen3_omni import get_dummy_audio_shape_for_init_qwen3_omni  # pylint: disable=import-outside-toplevel

    audio_shape = get_dummy_audio_shape_for_init_qwen3_omni(config, batch_size=batch_size)
  elif config.model_name.startswith("ming"):
    from maxtext.multimodal.processor_ming import get_dummy_audio_shape_for_init_ming  # pylint: disable=import-outside-toplevel

    audio_shape = get_dummy_audio_shape_for_init_ming(config, batch_size=batch_size)

  return audio_shape


def get_bidirectional_mask_vision(config, decoder_input_tokens, is_video: bool = False):
  """Get the bidirectional mask for specific models."""
  bidirectional_mask_vision = None

  vision_block = _get_vision_block(config)
  if vision_block is None:
    return bidirectional_mask_vision

  decoder_block = _get_decoder_block(config)

  if "maxtext-omni" in getattr(config, "model_name", ""):
    from maxtext.experimental.omni_pipeline.utils import processor_maxtext_omni  # pylint: disable=import-outside-toplevel

    bidirectional_mask_vision = processor_maxtext_omni.get_bidirectional_mask_vision_omni(
        vision_block, decoder_block, decoder_input_tokens
    )
  elif decoder_block in ["gemma3"]:
    from maxtext.multimodal.processor_gemma3 import GEMMA_TOKEN_PLACEHOLDER  # pylint: disable=import-outside-toplevel

    bidirectional_mask_vision = decoder_input_tokens == GEMMA_TOKEN_PLACEHOLDER
  elif decoder_block in ["gemma4", "gemma4_small"]:
    from maxtext.multimodal.processor_gemma4 import GEMMA4_TOKEN_PLACEHOLDER  # pylint: disable=import-outside-toplevel

    bidirectional_mask_vision = decoder_input_tokens == GEMMA4_TOKEN_PLACEHOLDER
  elif decoder_block in ["llama4"]:
    from maxtext.multimodal.processor_llama4 import LLAMA4_PATCH_TOKEN  # pylint: disable=import-outside-toplevel

    bidirectional_mask_vision = decoder_input_tokens == LLAMA4_PATCH_TOKEN
  elif decoder_block in ["qwen3", "qwen3_moe", "qwen3_5"]:
    from maxtext.multimodal.processor_qwen3_omni import QwenTokens  # pylint: disable=import-outside-toplevel

    tokens = QwenTokens(config)

    if is_video:
      bidirectional_mask_vision = decoder_input_tokens == tokens.video_pad
    else:
      bidirectional_mask_vision = decoder_input_tokens == tokens.image_pad
  elif vision_block in ["deepseek41"]:
    if is_video:
      raise ValueError("DeepSeek-V4.1 does not support video inputs.")
    token_id = config.ds41_image_token_id
    if token_id <= 0 or token_id >= config.vocab_size:
      raise ValueError(
          "get_bidirectional_mask_vision for DeepSeek-V4.1 requires 0 < ds41_image_token_id < vocab_size "
          f"({config.vocab_size}), got {token_id!r}."
      )
    bidirectional_mask_vision = decoder_input_tokens == token_id
  return bidirectional_mask_vision


def get_bidirectional_mask_audio(config, decoder_input_tokens):
  """Get the bidirectional mask for specific models."""
  bidirectional_mask_audio = None
  if config.model_name in ["qwen3-omni-30b-a3b"]:
    from maxtext.multimodal.processor_qwen3_omni import QwenTokens  # pylint: disable=import-outside-toplevel

    tokens = QwenTokens(config)

    # Create bidirectional_mask for audio token merging
    bidirectional_mask_audio = decoder_input_tokens == tokens.audio_pad
  elif config.model_name in ["ming-3.0-audio-tiny"]:
    from maxtext.multimodal.processor_ming import AUDIO_PAD_ID  # pylint: disable=import-outside-toplevel

    bidirectional_mask_audio = decoder_input_tokens == AUDIO_PAD_ID
  return bidirectional_mask_audio


def downsample_video_mask_to_tokens(video_mask, config):
  """Routes video-mask reduction to the model-specific multimodal processor."""
  if video_mask is None:
    return None
  if config.model_name.startswith(("qwen3", "weaver")):
    from maxtext.multimodal.processor_qwen3_omni import (  # pylint: disable=import-outside-toplevel
        downsample_video_mask_to_tokens as downsample_qwen3_video_mask,
    )

    return downsample_qwen3_video_mask(video_mask, config)
  raise ValueError(f"Model {config.model_name} does not support padded video-mask reduction.")


# --------------------------------------------------------------------------
# Speech generation (text -> speech) frontends, routed by `config.audio_decoder_block`.
# --------------------------------------------------------------------------


def split_tts_text(config) -> list[str]:
  """Splits `config.prompt` into the text fragments the audio decoder synthesizes one at a time."""
  if config.audio_decoder_block == AudioDecoderBlockType.MING_TALKER:
    from maxtext.multimodal.processor_ming import split_text  # pylint: disable=import-outside-toplevel

    return split_text(config.prompt, config.ming_talker_max_fragment_length)
  raise ValueError(f"audio_decoder_block={config.audio_decoder_block} does not support speech generation.")


def get_tts_input_ids(config, tokenizer, text: str):
  """Decoder prompt token ids `[L]` that make the audio decoder speak `text`."""
  if config.audio_decoder_block == AudioDecoderBlockType.MING_TALKER:
    from maxtext.multimodal import processor_ming  # pylint: disable=import-outside-toplevel

    prompt = processor_ming.build_tts_prompt(config.ming_talker_language)
    instruction = processor_ming.build_ip_instruction(config.ming_talker_ip_name)
    return processor_ming.talker_input_ids(tokenizer, text, prompt, instruction)
  raise ValueError(f"audio_decoder_block={config.audio_decoder_block} does not support speech generation.")


def postprocess_tts_waveform(config, waveform, sample_rate: int):
  """Model-specific cleanup of one fragment's waveform `[T]` (e.g. trailing-silence trimming)."""
  if config.audio_decoder_block == AudioDecoderBlockType.MING_TALKER:
    from maxtext.multimodal.processor_ming import trim_trailing_silence  # pylint: disable=import-outside-toplevel

    return trim_trailing_silence(waveform, sample_rate)
  return waveform
