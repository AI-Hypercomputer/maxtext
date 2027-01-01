# Copyright 2023–2027 Google LLC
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

"""Operations used by Grain"""

import bisect
from collections.abc import Mapping
import dataclasses
import inspect
import re
import threading
from typing import Any, Iterable, TYPE_CHECKING
import warnings

if TYPE_CHECKING:
  import datasets
  import tensorflow as tf

import grain.python as grain
import jax
import numpy as np
from grain._src.python.dataset.sources.tfrecord_dataset import _TFRecordReader, _TFRecordDatasetIterator  # pylint: disable=protected-access
from grain.experimental import TFRecordIterDataset
from maxtext.diffusion.block_diffusion import corruption as block_diffusion_corruption
from maxtext.input_pipeline.protos import example_pb2
from maxtext.input_pipeline import encoding_dsv4
from maxtext.input_pipeline import tokenizer
from maxtext.multimodal import processor as mm_processor
from maxtext.multimodal import utils as mm_utils
from maxtext.utils import gcs_utils
from maxtext.utils import max_logging

Features = dict[str, Any]
INPUT_TOKENS_KEY = "input_ids"
SFT_TOKEN_IDS_COLUMN = "_sft_token_ids"

########## Functions used by TFDS pipeline


def normalize_features(x, column_name):
  return {"inputs": x[column_name], "targets": x[column_name]}


def get_tokenizer(tokenizer_path, tokenizer_type, add_bos, add_eos, hf_access_token=None, trust_remote_code=False):
  # Load tokenizer
  tokenizer_model = tokenizer.build_tokenizer(
      tokenizer_path, tokenizer_type, add_bos, add_eos, hf_access_token, trust_remote_code=trust_remote_code
  )
  return tokenizer_model


def truncate_to_max_allowable_length(x, max_length):
  return {k: v[:max_length] for k, v in x.items()}


def shift_data_by_truncation(x):
  x["inputs"] = x["inputs"][:-1]
  x["targets"] = x["targets"][1:]
  return x


def add_segmentation_and_position(x, data_columns, padding_token=0):
  import tensorflow as tf  # pylint: disable=import-outside-toplevel

  for data_column in data_columns:
    x[f"{data_column}_segmentation"] = tf.cast(x[data_column] != padding_token, tf.int32)
    x[f"{data_column}_position"] = tf.broadcast_to(
        tf.range(x[data_column].shape[-1], dtype=np.int32)[None, :],
        x[data_column].shape,
    )
  return x


def TokenizeOp(
    tokenizer_model,
    features: Features,
    data_keys: Iterable[str] = ("inputs", "targets"),
) -> Features:
  """Op for tokenization"""
  import tensorflow as tf  # pylint: disable=import-outside-toplevel

  def _process_string(string_tensor):
    # Extract string value and decode it if necessary
    string_value = string_tensor.numpy().decode("utf-8")
    # encode and extract the tokenized integers
    modified_string = tokenizer_model.encode(string_value)
    return [modified_string]

  for k in data_keys:
    features[k] = tf.py_function(_process_string, [features[k]], Tout=[tf.int32])[0]
  return features


########## Functions used by HF pipeline


def is_video_file(path):
  if not isinstance(path, str):
    return False
  video_extensions = (".mp4", ".avi", ".mkv", ".webm", ".mov")
  return path.lower().endswith(video_extensions)


def reformat_prompt(
    example,
    column,
    image_placeholder,
    model_name,
    video_placeholder="<|video|>",
    audio_placeholder="<|audio|>",
):
  """reformat prompt for multimodal SFT"""
  media = example.get("images")
  if media is None:
    media = []
  elif not isinstance(media, list):
    media = [media]
  contains_video = bool(media) and is_video_file(media[0])

  example[column] = mm_processor.reformat_prompt(
      prompt=example[column],
      image_placeholder=image_placeholder,
      model_name=model_name,
      num_images=0 if contains_video else len(media),
      video_placeholder=video_placeholder,
      num_videos=len(media) if contains_video else 0,
      audio_placeholder=audio_placeholder,
      num_audios=int(example.get("audios") is not None),
  )
  return example


def reformat_response(example, column, model_name):
  """reformat response for multimodal SFT"""
  val = example[column]
  if not val:
    raise ValueError(f"Response column '{column}' cannot be empty or None: {val}")
  response = val[0] if isinstance(val, (list, tuple)) else val

  example[column] = mm_processor.reformat_response(response, model_name)
  return example


def merge_image_columns(example, image_columns, max_num_images_per_example):
  """Merge multiple image columns into a single list of images."""
  images = []
  for col in image_columns:
    if isinstance(example[col], list):
      images.extend(example[col])
    else:
      images.append(example[col])

  example["images"] = images[:max_num_images_per_example] if max_num_images_per_example > 0 else images
  return example


def pre_process_image_sft(example, image_column, config):
  """pre-process image for multimodal SFT"""

  def _process_image_fn(image):
    is_video = is_video_file(image) or (isinstance(image, list) and image and is_video_file(image[0]))
    if is_video:
      return mm_processor.preprocess_image_for_training(image, config)

    if isinstance(image, list):
      image = [np.array(mm_utils.convert_to_RGB(img)) for img in image]
    else:
      image = np.array(mm_utils.convert_to_RGB(image))

    image = mm_processor.preprocess_image_for_training(image, config)
    return image

  example[image_column] = _process_image_fn(example[image_column])
  return example


def prepend_bos(example, column_name, bos_id):
  """Prepends `bos_id` to the token ids in `example[column_name]` unless they already start with it.

  Multimodal SFT tokenizes without BOS because `reformat_prompt` writes the chat format, so prompts whose format
  leaves BOS to the token ids (see `mm_processor.reformatted_prompt_needs_bos`) get it here.
  """
  tokens = example[column_name]
  if len(tokens) == 0 or tokens[0] != bos_id:
    if isinstance(tokens, np.ndarray):
      tokens = np.concatenate([np.asarray([bos_id], dtype=tokens.dtype), tokens])
    else:
      tokens = [bos_id, *tokens]
  example[column_name] = tokens
  return example


def prepare_text_for_image_fusion(example, column_name, config, media_column="images"):
  """prepare text for image (or audio, `media_column="audios"`) fusion for multimodal SFT"""
  example[column_name] = mm_processor.prepare_text_for_image_fusion(
      tokens=example[column_name], config=config, processor_output=example[media_column]
  )
  return example


def pre_process_audio_sft(example, config):
  """Featurizes the "audios" clip into a static-shape `PreprocessorOutput` for audio SFT."""
  example["audios"] = mm_processor.preprocess_audio_for_training(example["audios"], config)
  return example


def combine_columns(example, columns, data_column):
  """Combine columns such as 'prompt' and 'completion' for sft training"""
  assert len(columns) > 1
  combined = []
  for i in range(len(example[columns[0]])):
    for c in columns:
      combined.append(example[c][i])
  example[data_column] = combined
  return example


def is_conversational(features, data_columns):
  """Check if data is in a conversational format.
  Examples:

  features = {'prompt': [{'content': Value(dtype='string', id=None), 'role': Value(dtype='string', id=None)}],
              'completion': [{'content': Value(dtype='string', id=None), 'role': Value(dtype='string', id=None)}]}
  data_columns = ["prompt", "completion"]
  is_conversational(features, data_columns) return True.

  features = {'prompt': [Value(dtype='string', id=None)], 'completion': [Value(dtype='string', id=None)]}
  data_columns = ["prompt", "completion"]
  is_conversational(features, data_columns) returns False.
  """
  import datasets  # pylint: disable=import-outside-toplevel

  for column in data_columns:
    messages = features[column]
    if isinstance(messages, datasets.Sequence):
      if (
          # pyrefly: ignore[missing-attribute]
          isinstance(messages.feature, dict)
          and "role" in messages.feature
          and "content" in messages.feature  # pyrefly: ignore[missing-attribute]
      ):
        return True

  return False


def extract_token_ids(tokens):
  """Extracts token IDs from various tokenizer output formats.

  This helper function standardizes the extraction of tokenized integer IDs
  from common return types of Hugging Face tokenizers, including
  `BatchEncoding` objects, dictionaries, or simple lists.

  Args:
    tokens: The object containing token IDs. Supported types include:
      - A list of integers.
      - A dictionary containing the `INPUT_TOKENS_KEY`.
      - An object (e.g., `BatchEncoding`) with an attribute named `INPUT_TOKENS_KEY`.

  Returns:
    A list of integer token IDs.

  Raises:
    ValueError: If the input type is not supported or does not contain the expected key.
  """
  # attention masks in BatchEncoding are effectively ignored
  if hasattr(tokens, INPUT_TOKENS_KEY):
    return getattr(tokens, INPUT_TOKENS_KEY)
  elif isinstance(tokens, dict) and INPUT_TOKENS_KEY in tokens:
    return tokens[INPUT_TOKENS_KEY]
  elif isinstance(tokens, list):
    return tokens
  else:
    raise ValueError(f"Can't extract token_ids from type {type(tokens)}")


_DEEPSEEK_PAD_TOKEN = "<｜▁pad▁｜>"


def fix_pad_token_if_needed(tokenizer_model) -> bool:
  """Remaps pad_token to `<｜▁pad▁｜>` when the tokenizer shares one id for pad and EOS.

  DeepSeek-V3, V3.2 and V4 tokenizers set pad_token == eos_token (id 1) while reserving
  `<｜▁pad▁｜>` (id 2). SFT masks prompt targets with pad_id and drops targets equal to pad_id
  from the loss, so a shared id also drops every completion EOS.

  Args:
    tokenizer_model: A Hugging Face tokenizer; modified in place.

  Returns:
    True if pad_token was remapped.
  """
  pad_id = getattr(tokenizer_model, "pad_token_id", None)
  eos_id = getattr(tokenizer_model, "eos_token_id", None)
  if pad_id is None or pad_id != eos_id:
    return False
  try:
    if hasattr(tokenizer_model, "get_vocab"):
      has_token = _DEEPSEEK_PAD_TOKEN in tokenizer_model.get_vocab()
    elif hasattr(tokenizer_model, "convert_tokens_to_ids"):
      token_id = tokenizer_model.convert_tokens_to_ids(_DEEPSEEK_PAD_TOKEN)
      has_token = token_id is not None and token_id != getattr(tokenizer_model, "unk_token_id", None)
    else:
      has_token = False
  except Exception:  # pylint: disable=broad-exception-caught
    has_token = False
  if not has_token:
    return False
  tokenizer_model.pad_token = _DEEPSEEK_PAD_TOKEN
  max_logging.log(
      f"Tokenizer pad_token_id == eos_token_id ({eos_id}); remapped pad_token to {_DEEPSEEK_PAD_TOKEN} "
      f"(pad_id {tokenizer_model.pad_token_id}) so completion EOS tokens keep their loss weight."
  )
  return True


_EMPTY_THINK_PREFIX = re.compile(r"^(?:<think>\s*</think>|<\|channel>thought\s*<channel\|>)\s*$")
_TURN_CLOSERS = ("<|im_end|>", "<end_of_turn>", "<turn|>", "<|eot_id|>", "<|endoftext|>", "</s>")
_TURN_CLOSER_PREFIX = re.compile(rf"^(?:{'|'.join(re.escape(t) for t in _TURN_CLOSERS)})+")
_VALID_SFT_LABEL_MODES = ("generation_blocks", "prefix")
_SFT_FALLBACK_LOCK = threading.Lock()
_SFT_FALLBACK_COUNTS: dict[str, int] = {}


def _record_sft_fallback(reason: str, message: str) -> None:
  """Increments SFT masking fallback counter and logs rate-limited warnings."""
  with _SFT_FALLBACK_LOCK:
    count = _SFT_FALLBACK_COUNTS.get(reason, 0) + 1
    _SFT_FALLBACK_COUNTS[reason] = count
  if count <= 3 or (count < 100 and count % 10 == 0) or count % 100 == 0:
    max_logging.warning(f"[SFT masking fallback:{reason} count={count}] {message}")


def get_sft_masking_fallback_counts_for_test() -> Mapping[str, int]:
  """Returns a snapshot of SFT chat-template masking fallback counts keyed by reason."""
  with _SFT_FALLBACK_LOCK:
    return dict(_SFT_FALLBACK_COUNTS)


def _lcp_len(a, b):
  """Length of the longest common prefix of two sequences."""
  if isinstance(a, str) and isinstance(b, str):
    if a == b:
      return len(a)
    lo, hi = 0, min(len(a), len(b))
    while lo < hi:
      mid = (lo + hi + 1) // 2
      if a[:mid] == b[:mid]:
        lo = mid
      else:
        hi = mid - 1
    return lo
  n = 0
  for x, y in zip(a, b):
    if x == y:
      n += 1
    else:
      break
  return n


def _assistant_span_is_clean(
    messages,
    message_idx,
    rendered,
    span_text,
    *,
    span_char_end=None,
    next_char_start=None,
    safe_end=None,
    closer=None,
):
  """Checks whether a derived assistant span lines up cleanly with its message.

  Verifies that the span covers the message content without pulling in the
  assistant role header, earlier messages, or later messages. Reasoning traces
  (such as Gemma 4 `reasoning`, Qwen 3 `reasoning_content`, or empty `<think>`
  tags) preceding `content` are allowed. Turns whose content the template
  rewrites are skipped.

  Args:
    messages: Full list of conversation message dicts.
    message_idx: Index of the assistant message in `messages`.
    rendered: Full chat-template rendering of `messages`.
    span_text: Decoded text of the candidate assistant token span.
    span_char_end: Optional end character offset of the candidate token span.
    next_char_start: Optional start character offset of the next message content.
    safe_end: Optional verified prefix end offset that precedes later messages.
    closer: Optional closer string emitted right after this assistant turn.

  Returns:
    True if the span cleanly matches the assistant message, False otherwise.
  """
  msg = messages[message_idx]
  content = msg.get("content")
  content_found = isinstance(content, str) and bool(content) and content in rendered
  if content_found:
    if content not in span_text:
      return False
    content_pos = span_text.rindex(content)
    lead = span_text[:content_pos].lstrip()
    if lead:
      reasoning = msg.get("reasoning") or msg.get("reasoning_content")
      if isinstance(reasoning, str) and reasoning and reasoning in lead:
        if not (lead.startswith(reasoning) or lead.startswith("<think>")):
          return False
      elif not _EMPTY_THINK_PREFIX.match(lead):
        return False
    tail = span_text[content_pos + len(content) :]
  else:
    tail = span_text

  if span_char_end is not None and next_char_start is not None:
    return span_char_end <= next_char_start
  if span_char_end is not None and safe_end is not None and span_char_end <= safe_end:
    return True

  if closer:
    if content_found and tail.startswith(closer):
      tail = tail[len(closer) :]
    elif not content_found and tail.endswith(closer):
      tail = tail[: -len(closer)]
  elif content_found:
    match = _TURN_CLOSER_PREFIX.match(tail)
    tail = tail[match.end() :].lstrip() if match else tail.lstrip()

  return not any(
      isinstance(m.get("content"), str) and m["content"].strip() and m["content"] in tail
      for m in messages[message_idx + 1 :]
  )


_UNSET_OFFSETS = object()


def _monotonic_token_ends(offsets):
  """Returns sorted token end-offsets when `offsets` is non-decreasing, else None."""
  if offsets is None:
    return None
  prev_start = -1
  prev_end = -1
  ends = []
  for tok_start, tok_end in offsets:
    if tok_start < prev_start or tok_end < prev_end:
      return None
    prev_start = tok_start
    prev_end = tok_end
    ends.append(tok_end)
  return ends


def _token_offsets(tokenizer_model, rendered, full_tokens):
  """Returns token character offsets of `rendered` if they reproduce `full_tokens`, else None."""
  try:
    enc = tokenizer_model(rendered, add_special_tokens=False, return_offsets_mapping=True)
    if list(enc["input_ids"]) == list(full_tokens) and "offset_mapping" in enc:
      return enc["offset_mapping"]
  except (TypeError, NotImplementedError, ValueError):
    # Offset mappings are unsupported on slow/custom tokenizers; callers fall back to prefix probing.
    return None
  return None


def _char_offset_to_token_end(
    tokenizer_model, rendered, full_tokens, char_pos, offsets=_UNSET_OFFSETS, *, token_ends=None
):
  """Maps a character end-offset in `rendered` to the corresponding token end-index in `full_tokens`.

  Args:
    tokenizer_model: Hugging Face tokenizer instance.
    rendered: Full chat-template rendering.
    full_tokens: Token IDs of `rendered`.
    char_pos: Character end-offset in `rendered`.
    offsets: Precomputed `_token_offsets(...)` result (None when offsets are unavailable). Computed on demand when
      omitted; pass it when mapping several positions of the same rendering to avoid re-tokenizing it each time.
    token_ends: Optional precomputed monotonic end-offset list for binary search.

  Returns:
    Token end-index in `full_tokens`.
  """
  if char_pos <= 0:
    return 0
  if char_pos >= len(rendered):
    return len(full_tokens)
  if offsets is _UNSET_OFFSETS:
    offsets = _token_offsets(tokenizer_model, rendered, full_tokens)
  if offsets is not None:
    if token_ends is not None:
      idx = bisect.bisect_right(token_ends, char_pos)
      if idx < len(offsets):
        tok_start, _ = offsets[idx]
        if tok_start < char_pos and rendered[tok_start:char_pos].strip():
          idx += 1
      return idx
    end_idx = 0
    for i, (tok_start, tok_end) in enumerate(offsets):
      if tok_end <= char_pos:
        end_idx = i + 1
      elif tok_start < char_pos:
        if rendered[tok_start:char_pos].strip():
          end_idx = i + 1
        break
      else:
        break
    return end_idx
  prefix_tokens = extract_token_ids(tokenizer_model(rendered[:char_pos], add_special_tokens=False))
  return _lcp_len(full_tokens, prefix_tokens)


def _find_turn_boundary(
    tokenizer_model,
    conversation,
    idx,
    rendered,
    *,
    r_thru=None,
    r_prev=None,
    probed_starts=None,
):
  """Finds the end offset, next message start offset, and closer string of assistant message `idx`."""
  if idx == len(conversation) - 1:
    return len(rendered), None, None

  def render(msgs):
    return tokenizer_model.apply_chat_template(msgs, add_generation_prompt=False, tokenize=False)

  if r_thru is None:
    r_thru = render(conversation[: idx + 1])
  if rendered.startswith(r_thru):
    return len(r_thru), None, None

  asst_content = conversation[idx].get("content")
  next_content = conversation[idx + 1].get("content")
  if (asst_content is not None and not isinstance(asst_content, str)) or (
      next_content is not None and not isinstance(next_content, str)
  ):
    lcp_thru = _lcp_len(rendered, r_thru)
    return (lcp_thru if lcp_thru > 0 else len(r_thru)), None, None

  marker = " __MAXTEXT_SPAN_PROBE_9f3a__ "
  while marker in rendered:
    marker += "x"

  asst_probed = {**conversation[idx], "content": (asst_content or "") + marker}
  c_asst = list(conversation)
  c_asst[idx] = asst_probed
  rendered_asst = render(c_asst)
  after_asst = _lcp_len(rendered, rendered_asst)

  next_char_start = None
  before_next = len(rendered)
  for next_idx in range(idx + 1, len(conversation)):
    cand_content = conversation[next_idx].get("content")
    if cand_content is not None and not isinstance(cand_content, str):
      break
    if probed_starts is not None and next_idx in probed_starts:
      pos = probed_starts[next_idx]
    else:
      c_next = list(conversation)
      c_next[next_idx] = {**conversation[next_idx], "content": marker + (cand_content or "")}
      rendered_next = render(c_next)
      pos = len(rendered) if rendered_next == rendered else _lcp_len(rendered, rendered_next)
      if probed_starts is not None and not (not cand_content and conversation[next_idx].get("tool_calls")):
        probed_starts[next_idx] = pos
    if next_idx == idx + 1:
      before_next = pos
    if pos < len(rendered):
      if pos >= after_asst:
        next_char_start = pos
      break

  if rendered_asst == rendered:
    # The template ignored `content` for this assistant turn (e.g. a `tool_calls`-only turn).
    lcp_thru = _lcp_len(rendered, r_thru)
    if r_prev is None and idx > 0:
      r_prev = render(conversation[:idx])
    lcp_prev = _lcp_len(rendered, r_prev) if idx > 0 else 0
    upper = before_next if before_next < len(rendered) else len(rendered)
    if lcp_prev < lcp_thru <= upper and lcp_thru < len(rendered):
      valid_next = next_char_start if next_char_start is not None and lcp_thru <= next_char_start else None
      return lcp_thru, valid_next, None
    return None, None, None

  if before_next < after_asst:
    return after_asst, None, None
  gap = rendered[after_asst:before_next]
  if not gap:
    return after_asst, next_char_start, ""

  # Candidate 1: turn closer from conversation[:idx + 1] (handles Qwen 3, Gemma 4, Llama 2, tool_calls).
  c_short = list(conversation[:idx]) + [asst_probed]
  short_closer = r_thru[_lcp_len(r_thru, render(c_short)) :]
  if short_closer and gap.startswith(short_closer):
    return after_asst + len(short_closer), next_char_start, short_closer

  # Candidate 2: non-last closer from message idx - 1 (handles templates like OLMo-3 whose last message
  # closes with `<|endoftext|>` instead of `<|im_end|>\n`).
  if idx > 0:
    prev_content = conversation[idx - 1].get("content")
    if prev_content is None or isinstance(prev_content, str):
      if r_prev is None:
        r_prev = render(conversation[:idx])
      prev_end = _lcp_len(rendered, r_prev)
      c_prev = list(conversation)
      c_prev[idx - 1] = {**conversation[idx - 1], "content": (prev_content or "") + marker}
      after_prev = _lcp_len(rendered, render(c_prev))
      non_last_closer = rendered[after_prev:prev_end]
      if non_last_closer and gap.startswith(non_last_closer):
        return after_asst + len(non_last_closer), next_char_start, non_last_closer

  lcp_thru = _lcp_len(rendered, r_thru)
  if after_asst <= lcp_thru <= before_next:
    return lcp_thru, next_char_start, rendered[after_asst:lcp_thru] or None
  return after_asst, next_char_start, None


def _find_turn_start_char(tokenizer_model, conversation, idx, rendered, *, probed_starts=None):
  """Fallback character start-offset of assistant message `idx` when an earlier turn diverged."""
  asst_content = conversation[idx].get("content")
  if asst_content is not None and not isinstance(asst_content, str):
    return None
  marker = " __MAXTEXT_SPAN_PROBE_9f3a__ "
  while marker in rendered:
    marker += "x"
  candidates = []
  if asst_content or not conversation[idx].get("tool_calls"):
    if probed_starts is not None and idx in probed_starts:
      pos = probed_starts[idx]
    else:
      c_content = list(conversation)
      c_content[idx] = {**conversation[idx], "content": marker + (asst_content or "")}
      pos = _lcp_len(
          rendered, tokenizer_model.apply_chat_template(c_content, add_generation_prompt=False, tokenize=False)
      )
      if probed_starts is not None:
        probed_starts[idx] = pos
    if pos < len(rendered):
      candidates.append(pos)
  for key in ("reasoning", "reasoning_content"):
    val = conversation[idx].get(key)
    if isinstance(val, str) and val:
      c_reason = list(conversation)
      c_reason[idx] = {**conversation[idx], key: marker + val}
      pos = _lcp_len(rendered, tokenizer_model.apply_chat_template(c_reason, add_generation_prompt=False, tokenize=False))
      if pos < len(rendered):
        candidates.append(pos)
  return min(candidates) if candidates else None


def _segments_from_spans(full_tokens, spans):
  """(token ids, is_prompt) runs covering `full_tokens`, with the token ranges in `spans` trained."""
  segments = []
  pos = 0
  for start, end in spans:
    start = max(start, pos)
    if start > pos:
      segments.append((list(full_tokens[pos:start]), True))
    if end > start:
      segments.append((list(full_tokens[start:end]), False))
    pos = max(pos, end)
  if pos < len(full_tokens):
    segments.append((list(full_tokens[pos:]), True))
  return segments


_GENERATION_BLOCK = re.compile(r"\{%[-+]?\s*generation\s*[-+]?%\}")


def _generation_block_segments(tokenizer_model, conversation, template):
  """Computes (token_ids, is_prompt) segments using `{% generation %}` blocks.

  Renders once with generation character ranges, tokenizes the rendering with
  offsets, and trains every token overlapping a range (boundary merges included,
  zero-width offsets excluded). If a turn terminator (EOS or a known turn closer)
  immediately follows a generation block outside its span, falls back to
  prefix-based boundary splitting so stop tokens remain in the completion.

  Args:
    tokenizer_model: Hugging Face tokenizer instance.
    conversation: List of conversation message dicts.
    template: Jinja chat template string containing `{% generation %}` blocks.

  Returns:
    List of `(token_ids, is_prompt)` segment tuples covering the conversation.
  """
  from transformers.utils import chat_template_utils  # pylint: disable=g-import-not-at-top,import-outside-toplevel

  normalized_conversation = [
      {k: v for k, v in msg.items() if v is not None} if isinstance(msg, dict) else msg for msg in conversation
  ]
  rendered_chats, generation_indices = chat_template_utils.render_jinja_template(
      conversations=[normalized_conversation],
      chat_template=template,
      return_assistant_tokens_mask=True,
      add_generation_prompt=False,
      **tokenizer_model.special_tokens_map,
  )
  rendered, ranges = rendered_chats[0], [tuple(r) for r in generation_indices[0]]
  offsets = None
  try:
    enc = tokenizer_model(rendered, add_special_tokens=False, return_offsets_mapping=True)
    full_tokens = extract_token_ids(enc)
    if "offset_mapping" in enc:
      offsets = np.asarray(enc["offset_mapping"]).reshape(-1, 2)
  except (TypeError, NotImplementedError, ValueError):
    full_tokens = extract_token_ids(tokenizer_model(rendered, add_special_tokens=False))
  if not any(start < end for start, end in ranges):
    if any(m["role"] == "assistant" for m in conversation):
      _record_sft_fallback(
          "empty_generation_blocks",
          "Chat template has {% generation %} blocks, but none matched any assistant tokens; masking conversation.",
      )
      return [(list(full_tokens), True)]
    return []
  terminators = {t for t in (getattr(tokenizer_model, "eos_token", None), *_TURN_CLOSERS) if t}
  for start, end in ranges:
    if start == end:
      continue
    t0 = end
    while t0 < len(rendered) and rendered[t0].isspace():
      t0 += 1
    for terminator in terminators:
      if rendered.startswith(terminator, t0):
        covered = t0
        for b0, b1 in sorted(ranges):
          if b0 <= covered < b1:
            covered = b1
        if covered < t0 + len(terminator):
          _record_sft_fallback(
              "terminator_outside_generation_block",
              f"Chat template {terminator!r} sits outside its {{% generation %}} block; falling back to prefix masking.",
          )
          return _prefix_conversation_segments(tokenizer_model, conversation)
  trained = np.zeros(len(full_tokens), dtype=bool)
  if offsets is not None:
    for start, end in ranges:
      if start < end:
        trained |= (offsets[:, 1] > start) & (offsets[:, 0] < end)
    trained &= offsets[:, 0] < offsets[:, 1]
  else:
    for start, end in ranges:
      if start < end:
        tok_start = _char_offset_to_token_end(tokenizer_model, rendered, full_tokens, start, offsets=None)
        tok_end = _char_offset_to_token_end(tokenizer_model, rendered, full_tokens, end, offsets=None)
        if 0 < end < len(rendered) and tok_end < len(full_tokens):
          end_prefix = extract_token_ids(tokenizer_model(rendered[:end], add_special_tokens=False))
          if tok_end < len(end_prefix):
            tok_end += 1
        trained[tok_start:tok_end] = True
  spans, i = [], 0
  while i < len(trained):
    if trained[i]:
      j = i
      while j < len(trained) and trained[j]:
        j += 1
      spans.append((i, j))
      i = j
    else:
      i += 1
  return _segments_from_spans(full_tokens, spans)


def _locate_turns_single_render(tokenizer_model, conversation, rendered):
  """Locates content/reasoning character offsets in one template render, or returns None if unsafe."""
  nonce = "9f3a"
  while f"__MT_M_{nonce}_" in rendered:
    nonce += "x"

  c_marked = []
  markers = {}
  for i, msg in enumerate(conversation):
    updated = dict(msg)
    content = msg.get("content")
    if content is None or isinstance(content, str):
      s_mark = f"__MT_M_{nonce}_S{i}__"
      e_mark = f"__MT_M_{nonce}_E{i}__"
      markers[s_mark] = (i, "S")
      markers[e_mark] = (i, "E")
      updated["content"] = f"{s_mark}{content or ''}{e_mark}"
    for key in ("reasoning", "reasoning_content"):
      val = msg.get(key)
      if isinstance(val, str) and val:
        r_mark = f"__MT_M_{nonce}_R{i}__"
        markers[r_mark] = (i, "R")
        updated[key] = f"{r_mark}{val}"
        break
    c_marked.append(updated)

  if not markers:
    return None

  rendered_marked = tokenizer_model.apply_chat_template(c_marked, add_generation_prompt=False, tokenize=False)
  marker_re = re.compile(rf"__MT_M_{re.escape(nonce)}_[RSE]\d+__")
  parsed = _extract_marked_positions(rendered_marked, rendered, marker_re, markers)
  if parsed is None:
    return None
  positions, counts = parsed
  if not _verify_marked_monotonicity(conversation, nonce, positions, counts):
    return None
  return positions


def _extract_marked_positions(rendered_marked, rendered, marker_re, markers):
  """Extracts marker positions in `rendered` and verifies marker removal matches `rendered`."""
  positions = {}
  counts = {}
  stripped_parts = []
  last = 0
  removed_len = 0
  for match in marker_re.finditer(rendered_marked):
    tok = match.group(0)
    info = markers.get(tok)
    if info is None:
      return None
    stripped_parts.append(rendered_marked[last : match.start()])
    orig_pos = match.start() - removed_len
    counts[tok] = counts.get(tok, 0) + 1
    positions[info] = orig_pos
    removed_len += match.end() - match.start()
    last = match.end()
  stripped_parts.append(rendered_marked[last:])
  if "".join(stripped_parts) != rendered:
    return None
  return positions, counts


def _verify_marked_monotonicity(conversation, nonce, positions, counts):
  """Checks that every assistant turn appears once and all tracked turns stay ordered."""
  prev_pos = 0
  for i, msg in enumerate(conversation):
    s_mark = f"__MT_M_{nonce}_S{i}__"
    e_mark = f"__MT_M_{nonce}_E{i}__"
    if msg["role"] == "assistant":
      if counts.get(s_mark) != 1 or counts.get(e_mark) != 1:
        return False
      s_pos = positions[(i, "S")]
      e_pos = positions[(i, "E")]
      r_pos = positions.get((i, "R"))
      if r_pos is not None and counts.get(f"__MT_M_{nonce}_R{i}__") != 1:
        return False
      anchor = r_pos if r_pos is not None and r_pos < s_pos else s_pos
      if anchor < prev_pos or s_pos > e_pos:
        return False
      prev_pos = e_pos
    elif (i, "S") in positions and counts.get(s_mark) == 1:
      s_pos = positions[(i, "S")]
      e_pos = positions.get((i, "E"))
      if s_pos < prev_pos or (e_pos is not None and e_pos < s_pos):
        return False
      if e_pos is not None and counts.get(e_mark) == 1:
        prev_pos = e_pos
  return True


@dataclasses.dataclass
class _PrefixMaskingContext:
  """Per-conversation state shared across prefix-based turn-boundary helpers."""

  tokenizer_model: Any
  conversation: list[dict[str, Any]]
  rendered: str
  full_tokens: list[int]
  offsets: Any
  token_ends: list[int] | None
  rendered_thru: dict[int, str]
  rendered_prompt: dict[int, str]
  prefix_stable: bool
  marked_positions: dict[tuple[int, str], int] | None
  rendered_prev: dict[int, str] = dataclasses.field(default_factory=dict)
  probed_starts: dict[int, int] = dataclasses.field(default_factory=dict)
  start_gap_cache: dict[tuple[str, bool], int] = dataclasses.field(default_factory=dict)
  end_gap_cache: dict[str, tuple[int, str | None]] = dataclasses.field(default_factory=dict)

  def to_token(self, char_pos: int) -> int:
    """Maps a character offset in `self.rendered` to a token index in `self.full_tokens`."""
    return _char_offset_to_token_end(
        self.tokenizer_model,
        self.rendered,
        self.full_tokens,
        char_pos,
        self.offsets,
        token_ends=self.token_ends,
    )


def _apply_chat_template_tokens(tokenizer_model, conversation, *, add_generation_prompt: bool):
  """Tokenizes `conversation` with the chat template using the same rules as `tokenize=False`."""
  # Match transformers' return_assistant_tokens_mask=True contract: text rendering and offset
  # mapping cannot apply sanitize_control_tokens, so disable it here to keep token IDs aligned.
  disable_sanitize = getattr(tokenizer_model, "sanitize_control_tokens", False) is True
  kwargs = {"sanitize_control_tokens": False} if disable_sanitize else {}
  return extract_token_ids(
      tokenizer_model.apply_chat_template(
          conversation, add_generation_prompt=add_generation_prompt, tokenize=True, **kwargs
      )
  )


def _locate_turn_start(ctx: _PrefixMaskingContext, idx: int, prev_end: int) -> tuple[int | None, int | None]:
  """Locates `(start_token, start_char)` for assistant message `idx`, or `(None, None)` if unlocated."""
  if idx == 0:
    from transformers.utils import chat_template_utils  # pylint: disable=g-import-not-at-top,import-outside-toplevel

    template_err = getattr(getattr(chat_template_utils, "jinja2", None), "TemplateError", ValueError)
    try:
      empty_prompt = ctx.tokenizer_model.apply_chat_template([], add_generation_prompt=True, tokenize=False)
      if empty_prompt and ctx.rendered.startswith(empty_prompt):
        start_char = len(empty_prompt)
        if ctx.offsets is not None:
          return ctx.to_token(start_char), start_char
        prompt_tokens = _apply_chat_template_tokens(ctx.tokenizer_model, [], add_generation_prompt=True)
        return _lcp_len(ctx.full_tokens, prompt_tokens), start_char
    except (ValueError, TypeError, LookupError, AttributeError, template_err):
      # Templates indexing `messages[0]` reject `[]`; fall back to probing assistant turn 0 below.
      pass
    start_char = _find_turn_start_char(
        ctx.tokenizer_model, ctx.conversation, 0, ctx.rendered, probed_starts=ctx.probed_starts
    )
    return (None, None) if start_char is None else (ctx.to_token(start_char), start_char)

  r_prompt = ctx.rendered_prompt.get(idx)
  if r_prompt is None:
    r_prompt = ctx.tokenizer_model.apply_chat_template(ctx.conversation[:idx], add_generation_prompt=True, tokenize=False)
    ctx.rendered_prompt[idx] = r_prompt

  start_char = None
  if ctx.rendered.startswith(r_prompt):
    start_char = len(r_prompt)
    if ctx.offsets is not None:
      start = ctx.to_token(start_char)
    else:
      prompt_tokens = _apply_chat_template_tokens(ctx.tokenizer_model, ctx.conversation[:idx], add_generation_prompt=True)
      start = _lcp_len(ctx.full_tokens, prompt_tokens)
  else:
    r_prev = ctx.tokenizer_model.apply_chat_template(ctx.conversation[:idx], add_generation_prompt=False, tokenize=False)
    ctx.rendered_prev[idx] = r_prev
    if ctx.rendered.startswith(r_prev):
      prompt_tokens = _apply_chat_template_tokens(ctx.tokenizer_model, ctx.conversation[:idx], add_generation_prompt=True)
      start = _lcp_len(ctx.full_tokens, prompt_tokens)
    else:
      start_char = _find_turn_start_char(
          ctx.tokenizer_model, ctx.conversation, idx, ctx.rendered, probed_starts=ctx.probed_starts
      )
      return (None, None) if start_char is None else (max(prev_end, ctx.to_token(start_char)), start_char)

  if start < prev_end:
    probed = _find_turn_start_char(
        ctx.tokenizer_model, ctx.conversation, idx, ctx.rendered, probed_starts=ctx.probed_starts
    )
    if probed is not None:
      start_char = probed
      start = max(prev_end, ctx.to_token(start_char))
  return start, start_char


def _resolve_turn_start(ctx: _PrefixMaskingContext, idx: int, prev_end: int) -> int | None:
  """Resolves assistant turn start index using interstitial gap cache when available."""
  cache_meta = None
  if ctx.marked_positions is not None and idx > 0:
    pos_s = ctx.marked_positions[(idx, "S")]
    pos_r = ctx.marked_positions.get((idx, "R"))
    has_reason = pos_r is not None and pos_r < pos_s
    anchor = pos_r if has_reason else pos_s
    prev_content_end = ctx.marked_positions.get((idx - 1, "E"))
    if prev_content_end is not None and prev_content_end <= anchor:
      cache_key = (ctx.rendered[prev_content_end:anchor], has_reason)
      if cache_key in ctx.start_gap_cache:
        return max(prev_end, ctx.to_token(anchor - ctx.start_gap_cache[cache_key]))
      cache_meta = (cache_key, prev_content_end, anchor)

  start, start_char = _locate_turn_start(ctx, idx, prev_end)
  if cache_meta is not None and start is not None and start_char is not None:
    cache_key, prev_content_end, anchor = cache_meta
    if prev_content_end <= start_char <= anchor:
      ctx.start_gap_cache[cache_key] = anchor - start_char
  return start


def _resolve_turn_end(ctx: _PrefixMaskingContext, idx: int) -> tuple[int | None, int | None, int | None, str | None]:
  """Resolves `(end_token, next_char_start, safe_end, closer)` for assistant turn `idx`."""
  if idx == len(ctx.conversation) - 1:
    return len(ctx.full_tokens), None, None, None
  if ctx.prefix_stable:
    return ctx.to_token(len(ctx.rendered_thru[idx])), None, None, None

  suffix_gap = None
  pos_e = None
  next_anchor = None
  if ctx.marked_positions is not None and (idx + 1, "S") in ctx.marked_positions:
    pos_e = ctx.marked_positions[(idx, "E")]
    next_s = ctx.marked_positions[(idx + 1, "S")]
    next_r = ctx.marked_positions.get((idx + 1, "R"))
    next_anchor = next_r if next_r is not None and next_r < next_s else next_s
    if pos_e <= next_anchor:
      suffix_gap = ctx.rendered[pos_e:next_anchor]
      if suffix_gap in ctx.end_gap_cache:
        closer_len, closer = ctx.end_gap_cache[suffix_gap]
        return ctx.to_token(pos_e + closer_len), next_anchor, None, closer

  r_thru = ctx.rendered_thru.get(idx)
  if suffix_gap is None and r_thru is None:
    r_thru = ctx.tokenizer_model.apply_chat_template(
        ctx.conversation[: idx + 1], add_generation_prompt=False, tokenize=False
    )
  if suffix_gap is None and ctx.rendered.startswith(r_thru):
    return ctx.to_token(len(r_thru)), None, len(r_thru), None

  end_char, next_char_start, closer = _find_turn_boundary(
      ctx.tokenizer_model,
      ctx.conversation,
      idx,
      ctx.rendered,
      r_thru=r_thru,
      r_prev=ctx.rendered_prev.get(idx),
      probed_starts=ctx.probed_starts,
  )
  if end_char is None:
    return None, None, None, None
  if suffix_gap is not None and pos_e is not None and next_anchor is not None and pos_e <= end_char <= next_anchor:
    if next_char_start is None:
      next_char_start = next_anchor
    if closer is None:
      closer = ctx.rendered[pos_e:end_char] or None
    ctx.end_gap_cache[suffix_gap] = (end_char - pos_e, closer)
  return ctx.to_token(end_char), next_char_start, None, closer


def _prefix_conversation_segments(tokenizer_model, conversation):
  """Computes `(token_ids, is_prompt)` segments via prefix comparisons and boundary probes."""
  full_tokens = _apply_chat_template_tokens(tokenizer_model, conversation, add_generation_prompt=False)
  rendered = tokenizer_model.apply_chat_template(conversation, add_generation_prompt=False, tokenize=False)
  assistant_indices = [idx for idx, message in enumerate(conversation) if message["role"] == "assistant"]
  if not assistant_indices:
    return []

  marked_positions = (
      _locate_turns_single_render(tokenizer_model, conversation, rendered) if len(assistant_indices) >= 3 else None
  )
  if marked_positions is None:
    rendered_thru = {
        idx: tokenizer_model.apply_chat_template(conversation[: idx + 1], add_generation_prompt=False, tokenize=False)
        for idx in assistant_indices
    }
    rendered_prompt = {
        idx: tokenizer_model.apply_chat_template(conversation[:idx], add_generation_prompt=True, tokenize=False)
        for idx in assistant_indices
        if idx > 0
    }
    prefix_stable = all(
        rendered.startswith(rendered_thru[idx]) and (idx == 0 or rendered.startswith(rendered_prompt[idx]))
        for idx in assistant_indices
    )
  else:
    rendered_thru, rendered_prompt, prefix_stable = {}, {}, False

  # Tokenize the whole rendering with offsets once and reuse it for every span boundary.
  offsets = _token_offsets(tokenizer_model, rendered, full_tokens)
  ctx = _PrefixMaskingContext(
      tokenizer_model=tokenizer_model,
      conversation=conversation,
      rendered=rendered,
      full_tokens=full_tokens,
      offsets=offsets,
      token_ends=_monotonic_token_ends(offsets),
      rendered_thru=rendered_thru,
      rendered_prompt=rendered_prompt,
      prefix_stable=prefix_stable,
      marked_positions=marked_positions,
  )

  spans = []
  prev_end = 0
  for idx in assistant_indices:
    start = _resolve_turn_start(ctx, idx, prev_end)
    if start is None:
      _record_sft_fallback(
          "unlocated_turn_boundary",
          f"Not training on a conversation whose assistant span {idx} start boundary could not be located.",
      )
      return [(list(full_tokens), True)]

    end, next_char_start, safe_end, closer = _resolve_turn_end(ctx, idx)
    if end is None:
      _record_sft_fallback(
          "unlocated_turn_boundary",
          f"Not training on a conversation whose assistant span {idx} boundary could not be located.",
      )
      return [(list(full_tokens), True)]
    if not ctx.prefix_stable and start < end:
      span_char_end = int(offsets[end - 1][1]) if offsets is not None else None
      span_ok = _assistant_span_is_clean(
          conversation,
          idx,
          rendered,
          tokenizer_model.decode(full_tokens[start:end], skip_special_tokens=False),
          span_char_end=span_char_end,
          next_char_start=next_char_start,
          safe_end=safe_end,
          closer=closer,
      )
      if not span_ok:
        _record_sft_fallback(
            "unclean_assistant_span",
            f"Not training on a conversation whose assistant span {idx} does not match its content.",
        )
        return [(list(full_tokens), True)]
    spans.append((start, end))
    prev_end = max(prev_end, end)
  return _segments_from_spans(full_tokens, spans)


def _split_conversation_into_segments(tokenizer_model, conversation, label_mode="generation_blocks"):
  """Splits a conversation into `(token_ids, is_prompt)` segments.

  The conversation is templated once as a whole and every segment is cut from
  that rendering, preserving exact whole-conversation semantics (single `<bos>`
  or default system prompt, no extra EOS tokens between turns, template-driven
  historical reasoning stripping, and preservation of `tool` or trailing `user`
  turns as masked context). Note that on reasoning templates that omit prior-turn
  thoughts in multi-turn history (e.g., Qwen 3, Gemma 4), non-final turns match the
  template's inference context without `<think>` blocks, while the final turn keeps
  full reasoning supervision. If a checked span cannot be cleanly isolated, the
  conversation is fully masked and a rate-limited warning is logged.

  Args:
    tokenizer_model: Hugging Face tokenizer instance.
    conversation: List of conversation message dicts.
    label_mode: Masking strategy (`"generation_blocks"` or `"prefix"`).

  Returns:
    List of `(token_ids, is_prompt)` pairs covering the whole conversation.
  """
  if label_mode not in _VALID_SFT_LABEL_MODES:
    raise ValueError(f"Unsupported sft_label_mode {label_mode!r}; expected one of {_VALID_SFT_LABEL_MODES}.")

  # A single-message conversation with role="document" is pretraining-style raw text (e.g.
  # long-context replay): tokenize without the chat template, append one EOS token, and train
  # on every token.
  if len(conversation) == 1 and conversation[0]["role"] == "document":
    eos_id = getattr(tokenizer_model, "eos_token_id", None)
    if eos_id is None:
      raise ValueError("Cannot format 'document' SFT example because tokenizer.eos_token_id is None.")
    ids = extract_token_ids(tokenizer_model(conversation[0]["content"], add_special_tokens=False))
    return [(list(ids) + [eos_id], False)]

  if label_mode == "generation_blocks":
    if hasattr(tokenizer_model, "get_chat_template"):
      try:
        template = tokenizer_model.get_chat_template()
      except NotImplementedError:
        template = getattr(tokenizer_model, "chat_template", None)
    else:
      template = getattr(tokenizer_model, "chat_template", None)
    if isinstance(template, str) and _GENERATION_BLOCK.search(template):
      return _generation_block_segments(tokenizer_model, conversation, template)
  return _prefix_conversation_segments(tokenizer_model, conversation)


_DS4_TURN_RE = re.compile(
    re.escape(encoding_dsv4.ASSISTANT_SP_TOKEN)
    + f"({re.escape(encoding_dsv4.thinking_start_token)}|"
    + f"{re.escape(encoding_dsv4.thinking_end_token)})"
    + f"(?:{re.escape(encoding_dsv4.DS_TASK_SP_TOKENS['action'])})?"
    + f"(.*?{re.escape(encoding_dsv4.eos_token)})",
    re.DOTALL,
)


def _is_deepseek_v4(tokenizer_model, model_name=None) -> bool:
  """Detects DeepSeek-V4 by model or tokenizer name.

  Vocabulary checks are not used: the DeepSeek-V3.2 tokenizer has the same special tokens and
  also ships without a chat template, but uses a different encoding.
  """
  for name in (model_name, getattr(tokenizer_model, "model_name", None), getattr(tokenizer_model, "name_or_path", None)):
    if name and any(x in str(name).lower() for x in ("deepseek4", "deepseek-v4", "deepseek_v4")):
      return True
  return False


def _format_conversations_dsv4(example, data_column_name):
  """Formats DeepSeek-V4 conversational data using encoding_dsv4.encode_messages."""
  raw_messages = example[data_column_name]
  for idx, message in enumerate(raw_messages):
    if message.get("role") == "system" and idx != 0:
      raise ValueError(f"System message found at index {idx}. System messages must be at index 0.")

  assistants = [m for m in raw_messages if m.get("role") == "assistant"]
  if not assistants:
    example["is_prompt"] = []
    example[data_column_name] = []
    return example

  last_assistant_idx = max(i for i, m in enumerate(raw_messages) if m.get("role") == "assistant")
  messages_to_encode = list(raw_messages[: last_assistant_idx + 1])
  if example.get("tools") and not any(m.get("tools") for m in messages_to_encode):
    target_idx = next(
        (i for i, m in enumerate(messages_to_encode) if m.get("role") in ("system", "developer")),
        None,
    )
    if target_idx is not None:
      messages_to_encode[target_idx] = {**messages_to_encode[target_idx], "tools": example["tools"]}
    else:
      messages_to_encode.insert(0, {"role": "system", "content": "", "tools": example["tools"]})
  thinking_mode = "thinking" if any(m.get("reasoning_content") for m in messages_to_encode) else "chat"
  has_tools = bool(example.get("tools")) or any(
      m.get("tools") or m.get("tool_calls") or m.get("role") == "tool" for m in messages_to_encode
  )
  text = encoding_dsv4.encode_messages(messages_to_encode, thinking_mode=thinking_mode, drop_thinking=not has_tools)
  matches = list(_DS4_TURN_RE.finditer(text))
  if len(matches) != len(assistants):
    raise ValueError(
        f"Mismatch between number of assistant messages ({len(assistants)}) "
        f"and encoded turns ({len(matches)}). Encoded text: {text!r}"
    )

  messages = []
  is_prompt = []
  cursor = 0
  for match in matches:
    # In thinking mode, encode_messages drops the reasoning of assistant turns before the last user
    # message and renders them after `</think>`. Keep those turns in the prompt so that only turns
    # with their reasoning are trained.
    if thinking_mode == "thinking" and match.group(1) == encoding_dsv4.thinking_end_token:
      continue
    messages.extend([text[cursor : match.start(2)], match.group(2)])
    is_prompt.extend([True, False])
    cursor = match.end(2)

  if cursor != len(text):
    raise ValueError(
        f"Encoded text length ({len(text)}) does not match final completion boundary ({cursor}); "
        f"the final assistant turn was not matched as a trainable completion: {text[cursor:]!r}"
    )

  example["is_prompt"] = is_prompt
  example[data_column_name] = messages
  return example


def apply_chat_template(example, tokenizer_model, data_column_name, model_name=None, label_mode="generation_blocks"):
  """Formats conversational data by applying the tokenizer's chat template
  and identifying prompt/completion segments for SFT masking.

  Args:
    example: A dictionary containing conversational data. It is expected to have a key
      specified by `data_column_name` that holds a list of messages.
    tokenizer_model: The tokenizer instance associated with the language model,
      which contains the specific chat template.
    data_column_name: The name of the column in the `example` dictionary
      that contains the list of messages.
    model_name: Optional model name used as a fallback to identify models
      that use a custom chat encoder when `tokenizer_model.chat_template` is None.
    label_mode: Strategy for determining trainable completion spans
      (`"generation_blocks"` or `"prefix"`).

  Returns:
    The modified `example` dictionary.
      - The `data_column_name` column will be updated to a list of decoded
        segment strings formatted according to the tokenizer's chat template.
      - A new column `SFT_TOKEN_IDS_COLUMN` carries the exact pre-tokenized
        integer token-ID list per segment so downstream tokenization preserves
        whole-conversation boundaries (including `document` rows and
        boundary-merged segments) with a uniform Arrow column schema.
      - A new column "is_prompt" is added, where `True` indicates the
        tokens contain the system message, user message, and generation
        prompt (if applicable). `False` indicates the expected LLM
        completion, excluding the assistant's start tokens.
  """
  if label_mode not in _VALID_SFT_LABEL_MODES:
    raise ValueError(f"Unsupported sft_label_mode {label_mode!r}; expected one of {_VALID_SFT_LABEL_MODES}.")
  conversation = list(example[data_column_name])
  try:
    if getattr(tokenizer_model, "chat_template", None) is None and _is_deepseek_v4(tokenizer_model, model_name):
      return _format_conversations_dsv4(example, data_column_name)
    for idx, message in enumerate(conversation):
      if message["role"] == "system" and idx != 0:
        raise ValueError(f"System message found at index {idx}. System messages must be at index 0.")
    segments = _split_conversation_into_segments(tokenizer_model, conversation, label_mode=label_mode)
  except ValueError as e:
    max_logging.log(f"Unable to apply chat template: {e}")
    raise e
  example["is_prompt"] = [is_prompt for _, is_prompt in segments]
  example[data_column_name] = [tokenizer_model.decode(ids, skip_special_tokens=False) for ids, _ in segments]
  example[SFT_TOKEN_IDS_COLUMN] = [list(ids) for ids, _ in segments]
  return example


def _tokenize_entry(entry, hf_tokenizer, truncation, max_length):
  """Tokenizes a string or (possibly nested) list of strings, passing pre-tokenized ID lists through."""
  if isinstance(entry, str):
    return hf_tokenizer(entry, truncation=truncation, max_length=max_length)["input_ids"]
  if isinstance(entry, list):
    if not entry:
      return entry
    if all(isinstance(x, str) for x in entry):
      return hf_tokenizer(entry, truncation=truncation, max_length=max_length)["input_ids"]
    if all(isinstance(x, int) for x in entry):
      return entry
    return [_tokenize_entry(sub, hf_tokenizer, truncation, max_length) for sub in entry]
  return entry


def tokenization(example, hf_tokenizer, truncation, max_length, column_names):
  """Tokenize a HuggingFace dataset"""
  if not truncation and len(column_names) == 1 and SFT_TOKEN_IDS_COLUMN in example:
    example[column_names[0]] = example[SFT_TOKEN_IDS_COLUMN]
    return example
  for column_name in column_names:
    example[column_name] = _tokenize_entry(example[column_name], hf_tokenizer, truncation, max_length)
  return example


@dataclasses.dataclass
class SFTPromptMasking(grain.MapTransform):
  """Construct inputs and targets for SFT training. Concat prompt and completion to generate inputs.
  Causal SFT can mask prompt targets with ``unk_id``. Block diffusion keeps
  clean same-position targets and emits role-derived completion metadata.
  """

  def __init__(
      self,
      text_column_name,
      completion_only,
      max_target_length,
      unk_id=0,
      training_objective="causal_lm",
  ):
    if training_objective not in ("causal_lm", "block_diffusion"):
      raise ValueError(f"Unsupported training objective: {training_objective}")
    self.text_column_name = text_column_name
    self.completion_only = completion_only
    self.max_target_length = max_target_length
    self.unk_id = unk_id
    self.training_objective = training_objective

  def map(self, element):
    """
    Maps a single dataset element to an SFT training instance.
    It concatenates the prompt and completion to form the `inputs` sequence.
    For the `targets` sequence:
    - If `self.completion_only` is `True`, causal SFT masks the prompt portion
      with `self.unk_id`; block-diffusion SFT keeps clean targets and records
      completion eligibility separately.
    - If `self.completion_only` is `False`, the target sequence is
      identical to the input sequence.
    """
    is_block_diffusion = self.training_objective == "block_diffusion"
    inputs, targets, completion_mask = [], [], []
    for i, text in enumerate(element[self.text_column_name]):
      inputs += text
      is_prompt = element["is_prompt"][i]
      targets += [self.unk_id] * len(text) if self.completion_only and is_prompt and not is_block_diffusion else text
      completion_mask += [not is_prompt] * len(text)
    output = {
        "inputs": np.asarray(inputs[: self.max_target_length], dtype=np.int32),
        "targets": np.asarray(targets[: self.max_target_length], dtype=np.int32),
    }
    if is_block_diffusion:
      output["completion_mask"] = np.asarray(completion_mask[: self.max_target_length], dtype=np.int32)
    return output


@dataclasses.dataclass
class SFTPromptMaskingVision(grain.MapTransform):
  """SFT prompt masking for multimodal. Preserves any media columns (e.g. 'images', 'audios')."""

  def __init__(self, query_column, response_column, max_target_length, pad_id, media_columns=("images",)):
    self.query_column = query_column
    self.response_column = response_column
    self.max_target_length = max_target_length
    self.pad_id = pad_id
    self.media_columns = (media_columns,) if isinstance(media_columns, str) else tuple(media_columns)

  def map(self, element):
    """Concatenates query and response tokens, masking query tokens from targets."""
    inputs = np.concatenate((element[self.query_column], element[self.response_column]))
    targets = np.concatenate(
        (
            np.asarray([self.pad_id] * len(element[self.query_column])),
            element[self.response_column],
        )
    )
    out = {
        "inputs": np.asarray(inputs[: self.max_target_length], dtype=np.int32),
        "targets": np.asarray(targets[: self.max_target_length], dtype=np.int32),
    }
    for col in self.media_columns:
      if col in element:
        out[col] = element[col]
    return out


@dataclasses.dataclass
class HFNormalizeFeatures(grain.MapTransform):
  """Normalize feature keys for HuggingFace input"""

  def __init__(self, column_name):
    self.column_name = column_name

  def map(self, element):
    return {
        "inputs": np.asarray(element[self.column_name], dtype=np.int32),
        "targets": np.asarray(element[self.column_name], dtype=np.int32),
    }


class HFDataSource(grain.RandomAccessDataSource):
  """A class that makes HuggingFace IterableDataset a grain datasource without random access support"""

  def __init__(
      self,
      dataset: "datasets.IterableDataset",
      dataloading_host_index: int,
      dataloading_host_count: int,
      num_threads: int,
      max_target_length: int,
      data_column_names: list[str],
  ):
    from datasets.distributed import split_dataset_by_node  # pylint: disable=import-outside-toplevel

    self._split_dataset_by_node = split_dataset_by_node
    self.dataset = dataset
    self.num_threads = num_threads
    self.dataloading_host_count = dataloading_host_count
    self.dataloading_host_index = dataloading_host_index
    self.max_target_lenth = max_target_length
    self.data_column_names = data_column_names
    if hasattr(dataset, "n_shards"):
      self.n_shards = dataset.n_shards
    else:
      self.n_shards = 1
    self._check_shard_count()
    self.dataset_shards = [dataloading_host_index * self.num_threads + i for i in range(self.num_threads)]
    self.datasets = [self._split_dataset_by_node(dataset, world_size=self.n_shards, rank=x) for x in self.dataset_shards]
    self.data_iters = []

  def _check_shard_count(self):
    if self.n_shards < (self.dataloading_host_count * self.num_threads):
      warnings.warn(
          f"WARNING: Inefficient dataloading. Your train or eval dataset contains {self.n_shards} shards, "
          "smaller than number of host loading data. This is known to lead to inefficient dataloading. See"
          "github.com/google/maxtext/blob/main/getting_started/Data_Input_Pipeline.md#multihost-dataloading-best-practice"
      )
      self.n_shards = self.dataloading_host_count * self.num_threads

  def _update_shard(self, idx):
    """update shard"""
    new_shard = self.dataset_shards[idx] + self.dataloading_host_count * self.num_threads
    if new_shard < self.n_shards:
      max_logging.log(
          f"Updating host {self.dataloading_host_index} dataset {idx}, was on shard {self.dataset_shards[idx]}"
      )
      max_logging.log(f"New shard is {new_shard}")
      self.dataset_shards[idx] = new_shard
      self.datasets[idx] = self._split_dataset_by_node(
          self.dataset, world_size=self.n_shards, rank=self.dataset_shards[idx]
      )
      self.data_iters[idx] = iter(self.datasets[idx])
    else:
      raise StopIteration(f"Run out of shards on host {self.dataloading_host_index}, shard {new_shard} is not available")

  def __len__(self):
    """Return length of the HF dataset. Since HuggingFace IterableDataset does not have length,
    a fake length bigger than the dataset is returned"""
    return 10_000_000_000

  def __getitem__(self, index):
    """Since HuggingFace IterableDataset does not support random access by index.
    The next item in the iterator is returned."""
    if not self.data_iters:
      self.data_iters = [iter(x) for x in self.datasets]
    idx = int(threading.current_thread().name.split("_")[1])

    while True:
      try:
        data = next(self.data_iters[idx])
        return data
      except StopIteration:
        self._update_shard(idx)


########## Functions used by Grain pipeline


class _GCSTFRecordReader(_TFRecordReader):
  """Extends Grain's _TFRecordReader to open TFRecord files from GCS via streaming BlobReader."""

  def __init__(self, path: str):
    # Skip parent __init__ (which calls open(path, "rb")) and open via GCS BlobReader instead.
    bucket_name, blob_name = gcs_utils.parse_gcs_bucket_and_prefix(path)
    self._reader = gcs_utils.storage.Client().bucket(bucket_name).blob(blob_name).open("rb")


class _GCSTFRecordDatasetIterator(_TFRecordDatasetIterator):
  """Extends Grain's _TFRecordDatasetIterator to use _GCSTFRecordReader for GCS paths."""

  def __init__(self, path: str):
    # Skip parent __init__ (which creates _TFRecordReader); use GCS-aware reader instead.
    grain.DatasetIterator.__init__(self)
    self._reader = _GCSTFRecordReader(path)


class GCSTFRecordIterDataset(TFRecordIterDataset):
  """Extends Grain's TFRecordIterDataset to support GCS paths."""

  def __iter__(self) -> grain.DatasetIterator:  # pylint: disable=non-iterator-returned
    return _GCSTFRecordDatasetIterator(self._path)


def format_sharegpt(example):
  """Convert a ShareGPT conversation into query and response fields."""
  query = ""
  response = ""
  conversations = example.get("conversations", [])
  if not isinstance(conversations, list):
    raise TypeError(f"Expected 'conversations' to be a list, got {type(conversations).__name__}.")
  for turn in conversations:
    if not isinstance(turn, dict):
      continue
    if turn.get("from") == "human":
      query = turn.get("value", "")
    elif turn.get("from") == "gpt":
      response = turn.get("value", "")
      break
  example["query"] = query
  example["response"] = [response]
  return example


def maybe_format_sharegpt(element, text_columns):
  """Element-wise ShareGPT conversion used by `dataset_type=hf` vision SFT when the query column is absent."""
  if "conversations" in element and text_columns[0] not in element:
    return format_sharegpt(element)
  return element


def make_tfrecord_iter_dataset(path: str):
  """Returns the appropriate TFRecordIterDataset for local or GCS paths."""
  if path.startswith("gs://"):
    return GCSTFRecordIterDataset(path)
  return TFRecordIterDataset(path)


def make_parquet_iter_dataset(path: str, hf_access_token: str | None = None):
  """Returns the appropriate ParquetIterDataset for local or HF paths."""
  if path.startswith("hf://"):
    from huggingface_hub import HfFileSystem  # pylint: disable=import-outside-toplevel

    return grain.experimental.ParquetIterDataset(path, filesystem=HfFileSystem(token=hf_access_token))
  return grain.experimental.ParquetIterDataset(path)


# TODO: Delete this workaround once Grain fixes HFIterDataset double-sharding (drop the `_hf_iter`
# sharding block and rely on `set_slice`, like `ParquetIterDataset`) and MaxText requires that release.
class ShardOnceHFIterDataset(grain.experimental.HFIterDataset):
  """`HFIterDataset` that is sharded across Grain workers exactly once.

  In grain 0.2.19, `mp_prefetch` shards each worker's copy via `set_slice`, and the iterator then
  shards it again by its multiprocessing context. With 2 workers each worker reads 1/4 of the data
  (half is silently dropped); with more workers than half the shards it fails. Marking the
  iterator as already sharded after `set_slice` keeps only the first sharding.
  """

  _sliced = False

  def set_slice(self, sl: slice, sequential_slice: bool = False) -> None:
    super().set_slice(sl, sequential_slice)
    self._sliced = True

  def __iter__(self):
    iterator = super().__iter__()
    if self._sliced:
      iterator._sharded = True  # pylint: disable=protected-access
    return iterator


def make_hf_streaming_iter_dataset(
    path: str,
    *,
    name: str | None = None,
    data_dir: str | None = None,
    data_files: str | list[str] | None = None,
    split: str = "train",
    hf_access_token: str | None = None,
    dataloading_host_index: int = 0,
    dataloading_host_count: int = 1,
    grain_worker_count: int = 0,
    num_epoch: int = 1,
    shuffle: bool = False,
    shuffle_seed: int = 0,
):
  """Returns a Grain `IterDataset` streaming a Hugging Face dataset via `datasets.load_dataset`.

  Accepts the same inputs as `dataset_type=hf`: a Hub repo id or a builder name (`json`, `csv`,
  `text`, `parquet`, `arrow`, ...) with `data_files` pointing at local, `gs://` or `hf://` paths.
  When `shuffle` is True, shard (file) order is shuffled once with `shuffle_seed`. The dataset is
  then split across data-loading hosts with `split_dataset_by_node` (by file when the shard count
  is divisible by the host count, by example otherwise) and wrapped in
  `grain.experimental.HFIterDataset`, which shards it further across Grain worker processes and
  checkpoints the stream position.
  """
  import datasets  # pylint: disable=import-outside-toplevel
  from datasets.distributed import split_dataset_by_node  # pylint: disable=import-outside-toplevel

  ds = datasets.load_dataset(
      path,
      name=name or None,
      data_dir=data_dir or None,
      data_files=data_files or None,
      split=split,
      streaming=True,
      token=hf_access_token or None,
  )
  if shuffle:
    # Shuffles shard (file) order without wrapping in HF's BufferShuffledExamplesIterable
    # (`ds.shuffle(..., buffer_size=1)` still prefetches 1 example into an uncheckpointed buffer
    # and drops it on `load_state_dict`). Example-level shuffling is done by Grain's checkpointed
    # `WindowShuffleIterDataset` in `get_datasets`.
    ds._ex_iterable = ds._ex_iterable.shuffle_data_sources(  # pylint: disable=protected-access
        np.random.default_rng(shuffle_seed)
    )
    ds._prepare_ex_iterable_for_iteration()  # pylint: disable=protected-access
  if dataloading_host_count > 1:
    if ds.num_shards % dataloading_host_count == 0:
      ds = ds.shard(num_shards=dataloading_host_count, index=dataloading_host_index, contiguous=False)
    else:
      max_logging.warning(
          f"Hugging Face dataset {path} has {ds.num_shards} shards, which is not divisible by "
          f"{dataloading_host_count} data-loading hosts. "
          "Every host reads every shard and keeps 1/host_count of the examples, which is slow."
      )
      split_kwargs = {"strategy": "examples"} if "strategy" in inspect.signature(split_dataset_by_node).parameters else {}
      ds = split_dataset_by_node(ds, rank=dataloading_host_index, world_size=dataloading_host_count, **split_kwargs)
  if grain_worker_count > 1 and ds.num_shards < grain_worker_count:
    raise ValueError(
        f"grain_worker_count ({grain_worker_count}) exceeds the number of Hugging Face dataset shards per host "
        f"({ds.num_shards}). Lower grain_worker_count to at most {ds.num_shards}."
    )
  if num_epoch > 1:
    ds = ds.repeat(num_epoch)
  return ShardOnceHFIterDataset(ds)


def compute_file_sharding(file_count, host_index, host_count):
  """Compute per-host file slicing and optional row-shard parameters.

  When file_count >= host_count, each host reads a disjoint subset of files via the
  standard `[host_index::host_count]` slice. When file_count < host_count, every file
  is replicated across `ceil(host_count/file_count)` hosts (or `floor` for files past
  the remainder), and those hosts shard records by index within the file. This bounds
  concurrent readers per file at `ceil(host_count/file_count)`

  Returns:
    file_slice (slice): file slice this host should keep — also the (start, step)
      pair `(host_index, host_count)` to feed `tf.distribute.InputContext` when applicable.
    files_per_host (int): files this host's slice contains per epoch.
    row_shard (tuple|None): `(row_shard_index, row_shard_count)` when host_count > file_count
      and the file's group has >1 reader; otherwise None.
  """
  if file_count >= host_count:
    return (
        slice(host_index, None, host_count),
        max(file_count // host_count, 1),
        None,
    )
  file_idx = host_index % file_count
  row_shard_idx = host_index // file_count
  row_shard_count = (host_count // file_count) + (1 if file_idx < (host_count % file_count) else 0)
  row_shard = (row_shard_idx, row_shard_count) if row_shard_count > 1 else None
  return slice(file_idx, None, file_count), 1, row_shard


class _IndexShardDatasetIterator(grain.DatasetIterator):
  """Iterator that yields every nth element of its parent (round-robin by index)."""

  def __init__(self, parent: grain.DatasetIterator, host_index: int, host_count: int):
    super().__init__(parent)
    self._host_index = host_index
    self._host_count = host_count
    self._next_index = 0

  def __next__(self):
    while True:
      value = next(self._parent)
      current = self._next_index
      self._next_index += 1
      if current % self._host_count == self._host_index:
        return value

  def get_state(self):
    return {
        "next_index": self._next_index,
        "parent": self._parent.get_state(),
    }

  def set_state(self, state):
    self._next_index = state["next_index"]
    self._parent.set_state(state["parent"])


class IndexShardIterDataset(grain.IterDataset):
  """Shards an IterDataset across hosts by element index (host i keeps records where idx % N == i).

  Use when the upstream `IterDataset` order is deterministic and identical on every host;
  this guarantees disjoint, balanced slices without per-file sharding.
  """

  def __init__(self, parent: grain.IterDataset, host_index: int, host_count: int):
    super().__init__(parent)
    self._host_index = host_index
    self._host_count = host_count

  def __iter__(self) -> _IndexShardDatasetIterator:
    return _IndexShardDatasetIterator(
        self._parent.__iter__(),
        host_index=self._host_index,
        host_count=self._host_count,
    )


@dataclasses.dataclass
class ParseFeatures(grain.MapTransform):
  """Parse serialized tf.train.Example protos for arrayrecord/tfrecord datasets.

  Also validates that the stored field type matches `tokenize`: raises
  ValueError if `tokenize=True` but the column contains integers (pre-tokenized)
  or if `tokenize=False` but the column contains bytes (raw text).
  """

  def __init__(self, data_columns, tokenize):
    self.data_columns = list(data_columns)
    self.tokenize = tokenize

  def map(self, element):
    """Parse a serialized tf.train.Example proto and extract features."""
    example = example_pb2.Example()
    example.ParseFromString(element)
    features = example.features.feature

    parsed = {}
    for col in self.data_columns:
      target_col = col
      if col not in features:
        # Fallback alias: support bidirectional mapping between 'text' and 'messages'
        if col == "text" and "messages" in features:
          target_col = "messages"
        elif col == "messages" and "text" in features:
          target_col = "text"
        else:
          raise ValueError(
              f"Column '{col}' not found in dataset. Available columns: {sorted(features.keys())}. "
              "Please set train_data_columns or eval_data_columns accordingly."
          )

      f = features[target_col]

      # Dynamically check proto field type instead of relying on the tokenize flag
      if len(f.float_list.value) > 0:
        parsed[col] = np.array(f.float_list.value, dtype=np.float32)
      elif len(f.int64_list.value) > 0:
        parsed[col] = np.array(f.int64_list.value, dtype=np.int32)
      elif len(f.bytes_list.value) > 0:
        parsed[col] = np.array(f.bytes_list.value, dtype=object)
      else:
        parsed[col] = np.array([])

    # Reshape the flattened arrays back to 2D [seq_len, top_k]
    seq_len = len(parsed.get("inputs", []))
    if seq_len > 0:
      if "top_k_logits" in parsed and len(parsed["top_k_logits"]) > 0:
        parsed["top_k_logits"] = parsed["top_k_logits"].reshape(seq_len, -1)
      if "top_k_indices" in parsed and len(parsed["top_k_indices"]) > 0:
        parsed["top_k_indices"] = parsed["top_k_indices"].reshape(seq_len, -1)

    return parsed


@dataclasses.dataclass
class NormalizeFeatures(grain.MapTransform):
  """Normalize text feature keys."""

  def __init__(self, column_names, tokenize):
    self.column_names = column_names
    self.tokenize = tokenize

  def map(self, element):
    if self.tokenize:
      return {col: element[col][0].decode() for col in self.column_names}
    else:
      return {col: element[col] for col in self.column_names}


@dataclasses.dataclass
class AddDefaultPromptIfMissing(grain.MapTransform):
  """Populates `prompt_column` with `default_prompt` when absent from a dict element."""

  prompt_column: str
  default_prompt: str

  def map(self, element: dict[str, Any]) -> dict[str, Any]:
    if isinstance(element, dict) and self.prompt_column not in element:
      return {**element, self.prompt_column: self.default_prompt}
    return element


@dataclasses.dataclass
class KeepFeatures(grain.MapTransform):
  """Filter dataset elements to specified features for parquet and other non-proto formats.

  Retains only the keys present in `feature_names`. Validates the stored value
  type against `tokenize`: raises ValueError if `tokenize=True` but a column
  contains integer data (pre-tokenized), or if `tokenize=False` but a column
  contains string/bytes data (raw text).
  """

  def __init__(self, feature_names: list[str], tokenize: bool = True):
    self.feature_names = feature_names
    self.tokenize = tokenize

  def map(self, element: dict[str, Any]) -> dict[str, Any]:
    """Applies the feature filtering to the input element."""
    missing = [n for n in self.feature_names if n not in element]
    if missing:
      raise ValueError(
          f"Column {missing} not found in dataset. Available columns: {sorted(element.keys())}. "
          "Please set train_data_columns or eval_data_columns accordingly."
      )
    filtered = {k: v for k, v in element.items() if k in self.feature_names}
    for col, val in filtered.items():
      if self.tokenize:
        if isinstance(val, np.ndarray) and np.issubdtype(val.dtype, np.integer):
          raise ValueError(
              f"tokenize_data=True but column '{col}' contains integer (pre-tokenized) data. "
              "Set tokenize_train_data or tokenize_eval_data to False if your dataset is already tokenized."
          )
        if isinstance(val, (list, tuple)) and val and isinstance(val[0], (int, np.integer)):
          raise ValueError(
              f"tokenize_data=True but column '{col}' contains integer (pre-tokenized) data. "
              "Set tokenize_train_data or tokenize_eval_data to False if your dataset is already tokenized."
          )
      else:
        if isinstance(val, (str, bytes)):
          raise ValueError(
              f"tokenize_data=False but column '{col}' contains text data. "
              "Set tokenize_train_data or tokenize_eval_data to True if your dataset needs tokenization."
          )
    return filtered


@dataclasses.dataclass
class Rekey(grain.MapTransform):
  """Rename keys according to a mapping dict"""

  def __init__(self, mapping_dict, keep_old_keys=False):
    self.mapping_dict = mapping_dict
    self.keep_old_keys = keep_old_keys

  def map(self, element):
    old_keys = set()
    for new_key, old_key in self.mapping_dict.items():
      element[new_key] = element[old_key]
      old_keys.add(old_key)
    if not self.keep_old_keys:
      for key in old_keys:
        del element[key]
    return element


@dataclasses.dataclass
class ReformatPacking(grain.MapTransform):
  """Reformat packing outputs."""

  def __init__(self, column_names):
    self.column_names = column_names

  def map(self, element):
    ret = {}
    for col in self.column_names:
      ret[f"{col}"] = element[0][col]
      ret[f"{col}_segmentation"] = element[1][col]
      ret[f"{col}_position"] = element[2][col]
    return ret


@dataclasses.dataclass
class PadOrTrimToMaxLength(grain.MapTransform):
  """Pads or trims each input to the specified length.
  And optionally add true length for the input."""

  def __init__(
      self,
      max_length: int,
      pad_id: int = 0,
      config=None,
      add_true_length: bool = False,
      max_num_images_per_example: int = -1,
  ):
    self.max_length = max_length
    self.pad_id = pad_id
    self.config = config
    self.add_true_length = add_true_length
    self.max_num_images_per_example = max_num_images_per_example

  def _pad_text(self, x: np.ndarray, max_length: int, pad_id: int) -> np.ndarray:
    pad_amount = max(max_length - x.shape[0], 0)
    pad_amount = [(0, pad_amount)] + [(0, 0)] * (len(x.shape) - 1)
    return np.pad(x, pad_amount, constant_values=pad_id)[: self.max_length]

  def _pad_image_and_mask(self, preprocessed_image: mm_utils.PreprocessorOutput) -> mm_utils.PreprocessorOutput:
    """Pads the input tensors (image and mask) of a PreprocessorOutput to a maximum number of items.

    This function unifies padding logic for image tensors (standard or tiled) and
    mask tensors. It determines the tensor type based on its dimensions and applies
    the appropriate padding along the first axis.

    The maximum number of items is calculated based on model constraints or a
    user-defined limit, ensuring that sequence length limits are respected while
    reserving space for at least one text token. If the input tensor has fewer
    items than this maximum, it is padded with zeros.

    Args:
        preprocessed_image (multimodal_utils.PreprocessorOutput): The input numpy arrays to pad.
            - For masks, the expected shape is (num_masks, num_tiles).
            - For standard images, the shape is (num_images, H, W, C).
            - For tiled images, the shape is (num_images, num_tiles, H, W, C).

    Returns:
        np.ndarray: The tensor, padded with zeros up to the maximum number of
        items along the first axis.

    Raises:
        ValueError: If the input tensor's dimension is not 2, 4, or 5.
        ValueError: If the number of items in the input tensor exceeds the
        allowed maximum.

    Notes:
      - The computation of maximum images ensures that space is reserved in the sequence
        for at least one text token.
      - The dummy images used for padding are based on the image shape for initialization
        of this model (ignoring batch size).
    """
    if not isinstance(preprocessed_image, mm_utils.PreprocessorOutput):
      raise TypeError(f"Input must be multimodal_utils.PreprocessorOutput, but got {type(preprocessed_image)}")

    if getattr(preprocessed_image, "video_values", None) is not None:
      return preprocessed_image

    if preprocessed_image.pixel_values is None:
      raise ValueError("Input preprocessed_image must have pixel_values to pad images.")

    vision_block = mm_processor._get_vision_block(self.config)  # pylint: disable=protected-access
    model_name = getattr(self.config, "model_name", None)
    if (
        vision_block is None
        or not getattr(self.config, "use_multimodal", False)
        or vision_block in ["qwen3_omni", "qwen3_vl", "qwen3_5"]
    ):
      return preprocessed_image
    elif model_name and model_name.startswith("qwen"):
      raise ValueError(
          f"Qwen multimodal model '{model_name}' with vision_block '{vision_block}' was not "
          f"registered in `PadOrTrimToMaxLength`. Qwen models use native dynamic grids and must be "
          f"registered to bypass image padding."
      )
    elif vision_block == "deepseek41":
      max_num_items = self.max_num_images_per_example if self.max_num_images_per_example > 0 else 1

      def _pad_ds41(tensor: np.ndarray, label: str) -> np.ndarray:
        if tensor.shape[0] > max_num_items:
          raise ValueError(f"Number of {label} ({tensor.shape[0]}) exceeds the maximum allowed ({max_num_items}).")
        if tensor.shape[0] < max_num_items:
          pad_shape = (max_num_items - tensor.shape[0],) + tensor.shape[1:]
          pad_arr = np.zeros(pad_shape, dtype=tensor.dtype)
          tensor = np.concatenate([tensor, pad_arr], axis=0) if tensor.size > 0 else pad_arr
        return tensor

      preprocessed_image.pixel_values = _pad_ds41(preprocessed_image.pixel_values, "images")
      if preprocessed_image.pixel_mask is not None:
        preprocessed_image.pixel_mask = _pad_ds41(preprocessed_image.pixel_mask, "masks")
      image_grids = getattr(preprocessed_image, "image_grids", None)
      if image_grids is not None:
        preprocessed_image.image_grids = _pad_ds41(image_grids, "image_grids")  # type: ignore[attr-defined]
      return preprocessed_image

    # Determine the maximum number of images/masks allowed.
    image_offsets = mm_processor.get_image_offsets(self.config, preprocessed_image)
    single_image_offset = image_offsets // preprocessed_image.pixel_values.shape[0]

    # Reserve space for at least one text token.
    max_num_items = (self.max_length - 1) // single_image_offset
    if self.max_num_images_per_example > 0:
      max_num_items = min(self.max_num_images_per_example, max_num_items)

    image_tensor = preprocessed_image.pixel_values
    mask_tensor = preprocessed_image.pixel_mask

    def _pad(tensor: np.ndarray) -> np.ndarray:
      # Validate tensor dimensions.
      if tensor.ndim in (4, 5):  # Standard or Tiled Image
        tensor_type = "images"
      elif tensor.ndim == 2:  # Mask
        tensor_type = "masks"
      else:
        raise ValueError(
            "Input tensor must be 2D (mask), 4D (image), or 5D (tiled image), " f"but got {tensor.ndim} dimensions."
        )

      # Assert that the input tensor does not exceed the maximum size.
      if tensor.shape[0] > max_num_items:
        raise ValueError(f"Number of {tensor_type} ({tensor.shape[0]}) exceeds the maximum allowed ({max_num_items}).")

      # Apply padding if the tensor is smaller than the maximum size.
      if tensor.shape[0] < max_num_items:
        pad_size = max_num_items - tensor.shape[0]
        pad_shape_suffix = tensor.shape[1:]
        pad_shape = (pad_size,) + pad_shape_suffix
        pad_tensor = np.zeros(pad_shape, dtype=tensor.dtype)

        if tensor.size > 0:
          tensor = np.concatenate([tensor, pad_tensor], axis=0)
        else:
          # If the input tensor is empty, the result is just the padding.
          tensor = pad_tensor

      return tensor

    preprocessed_image.pixel_values = _pad(image_tensor)

    if mask_tensor is not None:
      preprocessed_image.pixel_mask = _pad(mask_tensor)

    return preprocessed_image

  def map(
      self, element: dict[str, np.ndarray | mm_utils.PreprocessorOutput]
  ) -> dict[str, np.ndarray | mm_utils.PreprocessorOutput]:
    """map to each element"""
    data_columns = list(element.keys())
    preserve_pad_valued_tokens = (
        self.config is not None and getattr(self.config, "training_objective", "causal_lm") == "block_diffusion"
    )
    for data_column in data_columns:
      if data_column not in ("images", "audios", "completion_mask"):
        if isinstance(element[data_column], mm_utils.PreprocessorOutput):
          raise TypeError("Only 'images' and 'audios' columns can be of type PreprocessorOutput.")

        if preserve_pad_valued_tokens:
          element[f"{data_column}_segmentation"] = np.ones(
              element[data_column].shape[0], dtype=np.int32  # pyrefly: ignore[missing-attribute]
          )
        else:
          element[f"{data_column}_segmentation"] = (
              element[data_column] != self.pad_id  # pyrefly: ignore[unsupported-operation]
          )  # pyrefly: ignore[unsupported-operation]
        # pyrefly: ignore[missing-attribute]
        element[f"{data_column}_segmentation"] = element[
            f"{data_column}_segmentation"
        ].astype(  # pyrefly: ignore[missing-attribute]
            np.int32
        )
        element[f"{data_column}_position"] = np.arange(
            element[data_column].shape[0],
            dtype=np.int32,  # pyrefly: ignore[missing-attribute]
        )  # pyrefly: ignore[missing-attribute]
        if self.add_true_length:
          element[f"{data_column}_true_length"] = np.array(
              [element[data_column].shape[0]],
              dtype=np.int32,  # pyrefly: ignore[missing-attribute]
          )  # pyrefly: ignore[missing-attribute]

    for key, _ in element.items():
      if key == "images":
        if self.config.model_name is None:  # pyrefly: ignore[missing-attribute]
          raise ValueError("model_name must be provided when padding images")

        element["images"] = self._pad_image_and_mask(element["images"])  # pyrefly: ignore[bad-argument-type]

      elif key == "audios":
        pass  # already a static-shape PreprocessorOutput (see `ExtractAudios`)
      elif key == "completion_mask" or (preserve_pad_valued_tokens and key.endswith(("_segmentation", "_position"))):
        element[key] = self._pad_text(element[key], self.max_length, 0)  # pyrefly: ignore[bad-argument-type]
      elif "true_length" not in key:
        element[key] = self._pad_text(element[key], self.max_length, self.pad_id)  # pyrefly: ignore[bad-argument-type]
    return element


@dataclasses.dataclass
class ExtractImagesAndMasks(grain.MapTransform):
  """Extracts images and masks from a PreprocessorOutput object.

  This transform is used in multi-modal data pipelines to extract the image
  tensors and their corresponding masks from a PreprocessorOutput object.
  The extracted images and masks are then added to the data element under
  the keys 'images' and 'image_masks', respectively.

  If the 'images' key is not present in the input element, the transform
  returns the element unchanged.
  """

  def map(self, element: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Applies the extraction transformation to the 'images' field if present."""
    preprocessed_image = element.get("images")
    if preprocessed_image is None:
      return element

    if not isinstance(preprocessed_image, mm_utils.PreprocessorOutput):
      raise TypeError(f"'images' must be of type PreprocessorOutput, but got {type(preprocessed_image)}")

    output = element.copy()
    if getattr(preprocessed_image, "video_values", None) is not None:
      output["images"] = preprocessed_image.video_values
      if getattr(preprocessed_image, "video_mask", None) is not None:
        output["image_masks"] = preprocessed_image.video_mask
      if getattr(preprocessed_image, "video_grid_thw", None) is not None:
        output["video_grid_thw"] = preprocessed_image.video_grid_thw
      if getattr(preprocessed_image, "video_second_per_grid", None) is not None:
        output["second_per_grids"] = preprocessed_image.video_second_per_grid
      return output

    output["images"] = preprocessed_image.pixel_values  # pyrefly: ignore[unsupported-operation]
    if preprocessed_image.pixel_mask is not None:
      output["image_masks"] = preprocessed_image.pixel_mask
    # Qwen MRoPE needs per-image (t, h, w) grids to build 3D positions.
    pixel_grid_thw = getattr(preprocessed_image, "pixel_grid_thw", None)
    if pixel_grid_thw is not None:
      output["image_grid_thw"] = pixel_grid_thw
    image_grids = getattr(preprocessed_image, "image_grids", None)
    if image_grids is not None:
      output["image_grids"] = image_grids

    return output


@dataclasses.dataclass
class ExtractAudios(grain.MapTransform):
  """Replaces the "audios" `PreprocessorOutput` with its `[T_mel, n_mels]` features (one clip per example).

  The clip length is already encoded as the number of audio placeholder tokens in "inputs".
  """

  def map(self, element: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    audios = element.get("audios")
    if audios is None:
      return element
    if not isinstance(audios, mm_utils.PreprocessorOutput):
      raise TypeError(f"'audios' must be of type PreprocessorOutput, but got {type(audios)}")
    return {**element, "audios": np.asarray(audios.audio_values[0], dtype=np.float32)}


@dataclasses.dataclass
class FoldImagesIntoBatch(grain.MapTransform):
  """Folds the 'image' dimension into the batch dimension.

  This transform is used in multi-modal data pipelines where each data example
  might have multiple associated images. For model processing, it's often
  efficient to treat each image as a separate item in a larger batch.

  This operation reshapes the 'images' tensor from a shape like
  (B, N, T, H, W, C) to (B * N, T, H, W, C), where B is the batch size, N is
  the number of images per example, and T is the number of image tiles.

  The transformation is triggered only if the input 'images' tensor has more
  dimensions than the expected batched image tensor.
  """

  model_name: str | None = None
  config: Any = None

  def __post_init__(self):
    """Initializes the target shape after the dataclass is created."""
    self.target_shape = mm_processor.get_dummy_image_shape_for_init(self.model_name, config=self.config)

  def map(self, element: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Applies the folding transformation to the 'images' field if present."""
    images = element.get("images")
    if images is None:
      return element

    video_grid_thw = element.get("video_grid_thw")
    if video_grid_thw is not None and images.ndim > len(self.target_shape):
      element["images"] = images.reshape(-1, *images.shape[2:])
      image_masks = element.get("image_masks")
      if image_masks is not None:
        element["image_masks"] = image_masks.reshape(-1, *image_masks.shape[2:])
      element["video_grid_thw"] = video_grid_thw.reshape(-1, video_grid_thw.shape[-1])
      second_per_grids = element.get("second_per_grids")
      if second_per_grids is not None:
        element["second_per_grids"] = second_per_grids.reshape(-1)
      return element

    image_grids = element.get("image_grids")
    if image_grids is not None:
      if images.ndim > 4:
        element["images"] = images.reshape(-1, *images.shape[-3:])
        image_masks = element.get("image_masks")
        if image_masks is not None and image_masks.ndim > 2:
          element["image_masks"] = image_masks.reshape(-1, image_masks.shape[-1])
        element["image_grids"] = image_grids.reshape(-1, *image_grids.shape[-2:])
      return element

    # If ndim is greater than the expected ndim for a batched image tensor,
    # it implies an extra dimension (e.g., number of images per example)
    # that needs to be folded into the batch dimension.
    if images.ndim > len(self.target_shape):
      # Compute the new shape by merging the batch and image count dimensions.
      trailing_dims = self.target_shape[1:]

      # Reshape merges the leading dimensions (B, N) into one (-1) and
      # appends the correct trailing dimensions.
      element["images"] = images.reshape(-1, *trailing_dims)

    return element


def shift_left(x, pad_id, axis=1):
  """Shift to the left and pad, returning a C-contiguous array.

  Grain's shared-memory transfer skips non-C-contiguous arrays and falls back
  to pickling them through the ``multiprocessing.Queue`` OS pipe (64 KiB on
  Linux). Allocating a C-contiguous output directly avoids extra copies and
  ensures shifted ``targets`` batches use shared memory.
  """
  result = np.empty(x.shape, dtype=x.dtype, order="C")
  if x.shape[axis] == 0:
    return result
  src_slices = [slice(None)] * x.ndim
  dst_slices = [slice(None)] * x.ndim
  pad_slices = [slice(None)] * x.ndim
  src_slices[axis] = slice(1, None)
  dst_slices[axis] = slice(None, -1)
  pad_slices[axis] = -1
  result[tuple(dst_slices)] = x[tuple(src_slices)]
  result[tuple(pad_slices)] = x.dtype.type(pad_id)
  return result


def shift_and_refine(x, ignored_ids, axis=1):
  """Left-shift targets and mask labels equal to one of ``ignored_ids``."""
  x["targets"] = shift_left(x["targets"], ignored_ids[0], axis=axis)
  x["targets_segmentation"] = shift_left(x["targets_segmentation"], 0, axis=axis)
  for ignore_id in ignored_ids:
    x["targets_segmentation"] = np.where(x["targets"] != ignore_id, x["targets_segmentation"], 0)

  return x


@dataclasses.dataclass
class ShiftData(grain.MapTransform):
  """Convert copied token sequences into next-token targets after batching.

  ``targets`` and ``targets_segmentation`` are shifted one position to the
  left along ``axis``. The final target is padded with ``ignored_ids[0]`` and
  receives segmentation value zero. Any shifted target equal to an ignored ID
  also receives segmentation value zero, excluding it from loss computation.

  This transform intentionally leaves positions unchanged: input and target
  positions refer to the same prediction positions after the left shift.
  """

  def __init__(self, ignored_ids, axis=1):
    self.ignored_ids = ignored_ids
    self.axis = axis

  def map(self, element):
    return shift_and_refine(element, ignored_ids=self.ignored_ids, axis=self.axis)


def megatron_min_segment_length(config) -> int:
  """Return the Megatron-compatible short-segment merge threshold.

  The threshold is ``max_target_length // packing_max_segments_per_sample``.
  It is meaningful only when attention resets at document boundaries; a
  non-positive divisor disables merging.
  """
  if not config.reset_attention_mask:
    return 0
  divisor = config.packing_max_segments_per_sample
  if divisor <= 0:
    return 0
  return config.max_target_length // divisor


def _merge_short_segments_np(
    segmentation: np.ndarray,
    position: np.ndarray,
    min_seg_len: int,
) -> None:
  """Greedily merge short EOD-derived segments in place.

  This follows Megatron's packed-sequence boundary rule. A candidate boundary
  is retained only when it is strictly more than ``min_seg_len`` tokens after
  the previous retained boundary. Dropped boundaries merge their tokens into
  the preceding retained segment, with segment IDs and position IDs rebuilt
  as a single contiguous sequence.

  Args:
    segmentation: One-dimensional, one-indexed segment IDs.
    position: One-dimensional position IDs corresponding to ``segmentation``.
    min_seg_len: Boundary-merging threshold. Values of zero or one are no-ops.
  """
  seq_len = len(segmentation)
  if min_seg_len <= 1 or seq_len == 0:
    return

  boundaries = np.flatnonzero(np.diff(segmentation)) + 1
  seg_starts = [0, *boundaries.tolist()]

  if len(seg_starts) <= 1:
    return

  kept = [0]
  for start in seg_starts[1:]:
    if start - kept[-1] > min_seg_len:
      kept.append(start)

  if len(kept) == len(seg_starts):
    return

  kept.append(seq_len)
  for seg_idx in range(len(kept) - 1):
    s, e = kept[seg_idx], kept[seg_idx + 1]
    segmentation[s:e] = seg_idx + 1
    position[s:e] = np.arange(e - s, dtype=position.dtype)


@dataclasses.dataclass
class GenerateDocSegmentIds(grain.MapTransform):
  """Generate EOD-aware segmentation and position arrays for ``mmap`` samples.

  The input data must already contain document-ending EOD tokens, normally
  from Megatron preprocessing with ``--append-eod``. ``MMapSampleIndexDataSource``
  concatenates and windows those tokens; it does not insert EOD tokens itself.
  For every input token field, this transform adds ``<field>_segmentation``
  and ``<field>_position``.

  Args:
    eod_id: Token ID that marks the end of a document.
    reset_attention_mask: Controls document-boundary attention and positions.

      * ``True`` (default) -- attention resets at every document boundary.
        EOD belongs to the preceding document (same segment ID), and a new
        segment starts after EOD.  Positions continue through EOD and reset
        after EOD.

        ::

            tokens:        [tok tok tok EOD tok tok EOD tok tok tok tok tok]
            segmentation:  [ 1   1   1   1   2   2   2   3   3   3   3   3]
            positions:     [ 0   1   2   3   0   1   2   0   1   2   3   4]

      * ``False`` -- cross-document attention is allowed. Positions are a
        continuous ``arange`` over the full sample, and all tokens use
        segment ID ``1`` except masked EOD positions.

    eod_mask_loss: When ``reset_attention_mask`` is False, controls whether
      EOD tokens receive segmentation value zero and are excluded from loss.
      In the ``mmap`` pipeline, ``ShiftData`` subsequently masks shifted EOD
      labels because EOD is also the batch padding sentinel.
    min_segment_length: Optional threshold used to merge adjacent short
      EOD-derived segments when attention resets are enabled.
  """

  def __init__(
      self, eod_id: int, reset_attention_mask: bool = True, eod_mask_loss: bool = False, min_segment_length: int = 0
  ):
    self.eod_id = eod_id
    self.reset_attention_mask = reset_attention_mask
    self.eod_mask_loss = eod_mask_loss
    self.min_segment_length = min_segment_length

  def map(self, element: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Apply EOD-based segmentation and loss masking to each column."""
    for col, tokens in list(element.items()):
      seq_len = tokens.shape[0]
      is_eod = tokens == self.eod_id

      if self.reset_attention_mask:
        # EOD belongs to the preceding document: keep current seg_id and
        # continue position counter.  New segment starts AFTER EOD.
        segmentation = np.zeros(seq_len, dtype=np.int32)
        position = np.zeros(seq_len, dtype=np.int32)
        seg_id = 1
        pos_in_doc = 0
        for i in range(seq_len):
          if is_eod[i]:
            # EOD keeps the preceding document's seg_id and position
            segmentation[i] = seg_id
            position[i] = pos_in_doc
            pos_in_doc += 1
            # New segment starts after EOD
            seg_id += 1
            pos_in_doc = 0
          else:
            segmentation[i] = seg_id
            position[i] = pos_in_doc
            pos_in_doc += 1
        if self.min_segment_length > 0:
          _merge_short_segments_np(segmentation, position, self.min_segment_length)
      else:
        if self.eod_mask_loss:
          segmentation = np.where(is_eod, np.int32(0), np.int32(1))
        else:
          segmentation = np.ones(seq_len, dtype=np.int32)
        position = np.arange(seq_len, dtype=np.int32)

      element[f"{col}_segmentation"] = segmentation
      element[f"{col}_position"] = position
    return element


@dataclasses.dataclass
class MegatronSplitInputsTargets(grain.MapTransform):
  """Build Megatron-compatible pretraining fields from an ``L + 1`` sample.

  Input is ``{"text": tokens}``, where ``len(tokens) == L + 1``. The output
  contains length-``L`` fields with ``inputs = tokens[:-1]`` and
  ``targets = tokens[1:]``. Unlike a padded left-shift, this preserves the
  final real target and its loss contribution.

  This gives valid prediction targets at every position without padding,
  unlike the ShiftData approach which wastes the last position.

  Attention, loss, and position annotations are constructed independently to
  match Megatron's separate attention-mask, loss-mask, and position-ID rules:

  - ``inputs_segmentation`` (attention): controlled by ``reset_attention_mask``.
    When True, EOD belongs to its preceding document (same segment ID) and
    a new segment starts after EOD; when False, all tokens share segment 1.
  - ``targets_segmentation`` (loss): controlled by ``eod_mask_loss`` only.
    When True, positions where ``inputs == eod_id`` get segmentation=0
    (excluded from loss); when False, all positions get segmentation=1.
  - ``inputs_position`` (RoPE): controlled by ``reset_attention_mask``.
    When True, EOD continues the preceding document's position counter and
    resets to 0 after EOD; when False, positions are sequential.

  Args:
    eod_id: Token ID marking the end of a document.
    reset_attention_mask: When True, EOD ends the current attention segment
      and positions restart at zero for the following token.
    eod_mask_loss: When True, positions whose input token is EOD have loss
      mask zero.
    no_attnmask_dataset_ids: Optional dataset IDs for samples that disable
      attention-mask reset regardless of the global setting.
    min_segment_length: Optional threshold for merging short EOD-derived
      attention segments.
    emit_dataset_id: Whether to emit a per-token ``dataset_id`` field when
      the source sample provides one.
  """

  def __init__(
      self,
      eod_id: int,
      reset_attention_mask: bool = True,
      eod_mask_loss: bool = False,
      no_attnmask_dataset_ids: set[int] | None = None,
      min_segment_length: int = 0,
      emit_dataset_id: bool = False,
  ):
    self.eod_id = eod_id
    self.reset_attention_mask = reset_attention_mask
    self.eod_mask_loss = eod_mask_loss
    self.no_attnmask_dataset_ids = no_attnmask_dataset_ids or set()
    self._has_no_attnmask = bool(self.no_attnmask_dataset_ids)
    self.min_segment_length = min_segment_length
    self.emit_dataset_id = emit_dataset_id

  def map(self, element: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Split tokens into input/target pairs with EOD-based segmentation."""
    tokens = element["text"]
    inputs = tokens[:-1]
    targets = tokens[1:]

    seq_len = inputs.shape[0]
    is_eod = inputs == self.eod_id

    # Per-sample override: datasets in no_attnmask_dataset_ids bypass
    # attention mask reset (antllm no_attnmask_data behavior).
    effective_reset = self.reset_attention_mask
    if self._has_no_attnmask:
      dataset_id = element.get("dataset_id", None)
      if dataset_id is not None and int(dataset_id) in self.no_attnmask_dataset_ids:
        effective_reset = False

    # --- inputs_segmentation (attention mask) ---
    if effective_reset:
      input_segmentation = np.zeros(seq_len, dtype=np.int32)
      position = np.zeros(seq_len, dtype=np.int32)
      seg_id = 1
      pos_in_doc = 0
      for i in range(seq_len):
        if is_eod[i]:
          # EOD belongs to the preceding document: keep current seg_id,
          # continue position counter.  New segment starts AFTER EOD.
          input_segmentation[i] = seg_id
          position[i] = pos_in_doc
          pos_in_doc = 0
          seg_id += 1
        else:
          input_segmentation[i] = seg_id
          position[i] = pos_in_doc
          pos_in_doc += 1
      if self.min_segment_length > 0:
        _merge_short_segments_np(input_segmentation, position, self.min_segment_length)
    else:
      input_segmentation = np.ones(seq_len, dtype=np.int32)
      position = np.arange(seq_len, dtype=np.int32)

    # --- targets_segmentation (loss mask) ---
    # Independent of reset_attention_mask, matching Megatron's separate
    # loss_mask which only depends on eod_mask_loss.
    if self.eod_mask_loss:
      target_segmentation = np.where(is_eod, np.int32(0), np.int32(1))
    else:
      target_segmentation = np.ones(seq_len, dtype=np.int32)

    result = {
        "inputs": inputs,
        "targets": targets,
        "inputs_segmentation": input_segmentation,
        "targets_segmentation": target_segmentation,
        "inputs_position": position,
        "targets_position": position,
    }
    if self.emit_dataset_id and "dataset_id" in element:
      result["dataset_id"] = np.full(seq_len, int(element["dataset_id"]), dtype=np.int32)
    return result


@dataclasses.dataclass
class BlockDiffusionCorruption(grain.RandomMapTransform):
  """Adapts block-diffusion corruption to the Grain batch contract."""

  block_size: int
  mask_id: int
  min_noise: float = 1.0e-3
  logit_alignment: str = "same_position"
  canvas_policy: str = "all_masked"
  axis: int = 1
  completion_only: bool = False

  def random_map(self, element, rng: np.random.Generator):
    """Corrupts inputs while preserving clean targets and input metadata."""
    inputs = np.asarray(element["inputs"])
    targets = np.asarray(element["targets"])
    targets_segmentation = np.asarray(element["targets_segmentation"])
    if inputs.shape != targets.shape or inputs.shape != targets_segmentation.shape:
      raise ValueError(
          "inputs, targets, and targets_segmentation must have identical shapes, got "
          f"{inputs.shape}, {targets.shape}, and {targets_segmentation.shape}"
      )
    validity_mask = targets_segmentation != 0
    raw_completion_mask = element.get("completion_mask")
    if raw_completion_mask is None:
      if self.completion_only:
        if "completion_mask" not in element:
          raise ValueError("completion-only block diffusion requires an explicit completion_mask")
        raise ValueError("completion-only block diffusion requires a non-None completion_mask")
      completion_mask = validity_mask
    else:
      completion_mask = np.asarray(raw_completion_mask) != 0
    if completion_mask.shape != inputs.shape:
      raise ValueError(f"completion_mask must match inputs shape; received {completion_mask.shape} and {inputs.shape}")
    if np.any(completion_mask & ~validity_mask):
      raise ValueError("completion_mask must be a subset of valid target positions")
    can_validate_block_order = (
        self.completion_only
        and self.block_size > 0
        and inputs.ndim > 0
        and -inputs.ndim <= self.axis < inputs.ndim
        and inputs.shape[self.axis % inputs.ndim] > 0
    )
    if can_validate_block_order:
      axis = self.axis % inputs.ndim
      sequence_length = inputs.shape[axis]
      block_count = (sequence_length + self.block_size - 1) // self.block_size
      padded_length = block_count * self.block_size

      def _as_blocks(mask):
        rows = np.moveaxis(mask, axis, -1).reshape(-1, sequence_length)
        padded = np.pad(rows, ((0, 0), (0, padded_length - sequence_length)))
        return padded.reshape(rows.shape[0], block_count, self.block_size)

      validity_blocks = _as_blocks(validity_mask)
      completion_blocks = _as_blocks(completion_mask)
      seen_completion = np.maximum.accumulate(completion_blocks, axis=-1)
      if np.any(seen_completion & validity_blocks & ~completion_blocks):
        raise ValueError(
            "completion-only block diffusion cannot place a prompt token after "
            "a completion token in the same diffusion block; split the example "
            "or align the next prompt to a block boundary"
        )
    supervision_mask = completion_mask if self.completion_only else validity_mask
    result = block_diffusion_corruption.corrupt_tokens(
        inputs,
        supervision_mask,
        rng,
        block_size=self.block_size,
        mask_id=self.mask_id,
        min_noise=self.min_noise,
        logit_alignment=self.logit_alignment,
        canvas_policy=self.canvas_policy,
        axis=self.axis,
    )
    output = dict(element)
    output["inputs"] = result.inputs
    output["targets"] = targets
    output["corruption_mask"] = result.corruption_mask.astype(targets_segmentation.dtype)
    output["targets_loss_mask"] = result.targets_loss_mask.astype(targets_segmentation.dtype)
    return output


@dataclasses.dataclass
class ComputeQwen3OmniPositions(grain.MapTransform):
  """Computes 3D position IDs for Qwen3-Omni multimodal sequences.

  This transform replaces the standard 1D sequential positions with 3D
  positions (temporal, height, width) for multimodal models like Qwen3-Omni.

  For text-only sequences, all 3 dimensions receive the same sequential values.
  For multimodal sequences with vision/audio, vision tokens get true 3D positions
  and text tokens continue sequentially from max(vision_pos) + 1.

  The actual position computation is delegated to multimodal_utils.get_rope_index(),
  which can be tested and modified independently.
  """

  def __init__(
      self,
      data_column: str = "inputs",
      spatial_merge_size: int = 2,
      position_id_per_seconds: int = 25,
      use_audio_in_video: bool = False,
      config=None,
      keep_aux_fields: bool = False,
  ):
    """Initialize the Qwen3-Omni position computation transform.

    Args:
      data_column: Name of the data column to compute positions for (default: "inputs").
      spatial_merge_size: Number of patches merged spatially (e.g., 2 for 2x2→1).
      position_id_per_seconds: Temporal granularity (tokens per second, typically 25).
      use_audio_in_video: If True, audio tokens are interleaved with video tokens.
      config: Optional model config for model-specific special token IDs.
      keep_aux_fields: If True, keep auxiliary (aux) fields — mrope deltas / grid
        metadata — on the element for inference. Training should leave this False
        so the batch matches get_shaped_batch.
    """
    self.data_column = data_column
    self.spatial_merge_size = spatial_merge_size
    self.position_id_per_seconds = position_id_per_seconds
    self.use_audio_in_video = use_audio_in_video
    self.config = config
    self.keep_aux_fields = keep_aux_fields

  def map(self, element: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Compute 3D position IDs for the batch element.

    Args:
      element: Dictionary containing:
        - {data_column}: Token IDs with shape (batch, seq_len)
        - {data_column}_segmentation: Attention mask (1=real, 0=padding)
        - image_grid_thw: Optional (num_images, 3) or (batch, num_images, 3) array
        - video_grid_thw: Optional (num_videos, 3) array
        - audio_lengths: Optional (num_audios,) array
        - second_per_grids: Optional (num_videos,) array

    Returns:
      element with {data_column}_position updated to shape (batch, seq_len, 3)
      for 3D positions (always 3D, even for text-only sequences).
    """

    # Extract inputs and metadata
    input_ids = element[self.data_column]
    attention_mask = element.get(f"{self.data_column}_segmentation")

    # Extract multimodal metadata (if present)
    image_grid_thw = element.get("image_grid_thw")
    video_grid_thw = element.get("video_grid_thw")
    audio_lengths = element.get("audio_lengths")
    second_per_grids = element.get("second_per_grids")

    # grain.Batch stacks per-example (N, 3) grids to (B, N, 3). get_rope_index
    # resets image_idx per sequence against a shared (N, 3) table, which is
    # correct when training force-resizes all images to the same grid.
    if image_grid_thw is not None and image_grid_thw.ndim == 3:
      image_grid_thw = image_grid_thw[0]

    # Call the standalone get_rope_index function from multimodal_utils
    from maxtext.multimodal import processor_qwen3_omni  # pylint: disable=import-outside-toplevel

    # TODO: Now get_rope_index is Qwen3-Omni specific. We should generalize it for other models
    position_ids, mrope_position_deltas = processor_qwen3_omni.get_rope_index(
        input_ids=input_ids,
        image_grid_thw=image_grid_thw,
        video_grid_thw=video_grid_thw,
        attention_mask=attention_mask,
        use_audio_in_video=self.use_audio_in_video,
        audio_lengths=audio_lengths,
        second_per_grids=second_per_grids,
        spatial_merge_size=self.spatial_merge_size,
        position_id_per_seconds=self.position_id_per_seconds,
        config=self.config,
    )

    # Update element with 3D positions
    # Shape: (batch, seq_len, 3) for multimodal, or (batch, seq_len) for text-only
    element[f"{self.data_column}_position"] = position_ids.astype(np.int32)
    if self.keep_aux_fields:
      element[f"{self.data_column}_mrope_deltas"] = mrope_position_deltas
    else:
      # Drop metadata that is not part of the training shaped batch.
      element.pop(f"{self.data_column}_mrope_deltas", None)
      element.pop("image_grid_thw", None)
      if getattr(self.config, "video_max_grid_t", None) is None:
        element.pop("video_grid_thw", None)
      element.pop("audio_lengths", None)
      element.pop("second_per_grids", None)

    return element


def get_data_replica(config) -> tuple[int, int]:
  """Returns `(data_replica_index, num_data_replicas_per_process)` of the data replica `config` loads for.

  Configs without these fields (e.g. duck-typed test configs) load for a single replica.

  Raises:
    ValueError: If the index is not in `[0, num_data_replicas_per_process)`.
  """
  num_replicas = getattr(config, "num_data_replicas_per_process", 1)
  replica_index = getattr(config, "data_replica_index", 0)
  if num_replicas < 1 or not 0 <= replica_index < num_replicas:
    raise ValueError(
        f"data_replica_index ({replica_index}) must be in [0, num_data_replicas_per_process ({num_replicas}))."
    )
  return replica_index, num_replicas


def get_all_replicas_batch_size(config, batch_size: int) -> int:
  """Returns the per-step batch of all `num_data_replicas_per_process` replicas, given one replica's `batch_size`.

  A config's global batch sizes (e.g. `global_batch_size_to_load`) are those of its own replica, but the shards of
  `get_dataloading_shard` cover all replicas. Anything sized for the whole shard set, such as ElasticIterator's
  global batch or the mmap_npy sample budget, must use this total.
  """
  return batch_size * get_data_replica(config)[1]


def get_loading_host_shard(process_indices: list[int], shard_offset: int = 0, shards_per_host: int = 1):
  """Returns `(host_shard_index, host_shard_count)` of this process among the processes that load real data.

  Loading host `h` (its position in `process_indices`) owns host shards `shard_offset * num_hosts + h` for
  `shard_offset < shards_per_host`. Unlike `get_dataloading_shard`, the result does not split a host shard among
  data replicas. When every process loads data and `shards_per_host == 1`, it is
  `(jax.process_index(), jax.process_count())`.
  """
  num_hosts = len(process_indices)
  return shard_offset * num_hosts + process_indices.index(jax.process_index()), num_hosts * shards_per_host


def get_dataloading_shard(config, process_indices: list[int], shard_offset: int = 0, shards_per_host: int = 1):
  """Returns `(shard_index, shard_count)` of the data this process and data replica should load.

  Loading host `h` (its position in `process_indices`) owns shards `shard_offset * num_hosts + h` for
  `shard_offset < shards_per_host`; each of those is further split among the process's
  `num_data_replicas_per_process` replicas. Consumers that size batches or sample budgets for all
  `shard_count` shards must scale the replica's batch with `get_all_replicas_batch_size`.
  """
  replica_index, num_replicas = get_data_replica(config)
  host_shard, host_shard_count = get_loading_host_shard(process_indices, shard_offset, shards_per_host)
  return host_shard * num_replicas + replica_index, host_shard_count * num_replicas
