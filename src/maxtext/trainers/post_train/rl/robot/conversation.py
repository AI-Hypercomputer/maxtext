# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Token-level conversation building for Qwen3-VL-style chat models (trainer side).

The chat template is rendered once for the system prompt and the first observation; afterwards the context grows by
the generated tokens (verbatim, thinking included) and the tokenized next observation. The HF processor expands each
image placeholder to its grid of image tokens, so the ids sent to the rollout server and the ids the trainer scores are
the same sequence; pixel values are recomputed from the same PNG bytes on both sides.
"""

from __future__ import annotations

import base64
import io
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from PIL import Image

IMAGE_PLACEHOLDER = "<|vision_start|><|image_pad|><|vision_end|>"


def resize_png(png: bytes, size: int) -> bytes:
  """Re-encodes a PNG frame at ``size``×``size`` (the frames are square); the same bytes go to both sides."""
  img = Image.open(io.BytesIO(png)).convert("RGB")
  if img.size != (size, size):
    img = img.resize((size, size), Image.BICUBIC)
  buf = io.BytesIO()
  img.save(buf, format="PNG", compress_level=1)
  return buf.getvalue()


def png_to_b64(png: bytes) -> str:
  return base64.b64encode(png).decode()


@dataclass
class Segment:
  """A tokenized piece of the context, in **compact** form: one ``<|image_pad|>`` per image (what vLLM's token-id
  prompts take; it expands each to the image's grid itself). ``image_tokens`` says how many tokens each image takes
  once expanded, which the trainer applies (``expand_image_tokens``)."""

  token_ids: list[int]
  images: list[bytes] = field(default_factory=list)  # PNG bytes, in placeholder order
  image_grid_thw: list[list[int]] = field(default_factory=list)
  image_tokens: list[int] = field(default_factory=list)


def expand_image_tokens(token_ids: list[int], image_pad: int, image_tokens: list[int]) -> list[int]:
  """Expands each single ``image_pad`` in ``token_ids`` to ``image_tokens[i]`` copies (the model's input sequence)."""
  out: list[int] = []
  i = 0
  for t in token_ids:
    if t == image_pad:
      out.extend([image_pad] * image_tokens[i])
      i += 1
    else:
      out.append(t)
  if i != len(image_tokens):
    raise ValueError(f"{len(image_tokens)} images but {i} image placeholders in the ids")
  return out


def expanded_length(token_ids: list[int], image_pad: int, image_tokens: list[int]) -> int:
  return len(token_ids) + sum(image_tokens) - len(image_tokens) if image_tokens else len(token_ids)


class Conversation:
  """Tokenizes the protocol's messages with the model's HF processor (Qwen3-VL family)."""

  BLOCK_TOKENS = 16  # vLLM's prefix-cache block size (observed: cached token counts are multiples of 16)

  def __init__(self, hf_id: str, image_px: int, thinking: bool = True) -> None:
    from transformers import AutoProcessor  # pylint: disable=import-outside-toplevel

    self.processor = AutoProcessor.from_pretrained(hf_id)
    self.tokenizer = self.processor.tokenizer
    self.image_px = image_px
    self.thinking = thinking
    self.im_start = self.tokenizer.convert_tokens_to_ids("<|im_start|>")
    self.im_end = self.tokenizer.convert_tokens_to_ids("<|im_end|>")
    self.think_end = self.tokenizer.convert_tokens_to_ids("</think>")
    self.think_start = self.tokenizer.convert_tokens_to_ids("<think>")
    self.image_pad = self.tokenizer.convert_tokens_to_ids("<|image_pad|>")
    self.merge_size = int(getattr(self.processor.image_processor, "merge_size", 2))
    # the assistant turn opener the template emits with add_generation_prompt (Thinking models open the think block)
    probe = self.tokenizer.apply_chat_template(
        [{"role": "user", "content": "x"}], tokenize=False, add_generation_prompt=True
    )
    self.generation_prompt = probe[probe.rindex("<|im_start|>assistant") :]
    # budget forcing: what closes an over-long thinking and opens the answer's json fence
    self.forced_answer_ids = [
        int(t) for t in self.tokenizer("\n</think>\n\n```json\n", add_special_tokens=False)["input_ids"]
    ]

  # ---- content blocks -> text + images ---------------------------------------------------------------------------

  def _blocks_to_text(self, blocks: list[dict[str, Any]]) -> tuple[str, list[bytes]]:
    """Converts structured text/image blocks into prompt text and resized PNGs."""
    parts: list[str] = []
    images: list[bytes] = []
    for block in blocks:
      if block["type"] == "text":
        parts.append(block["text"])
      elif block["type"] == "image":
        png = resize_png(block["png"], self.image_px)
        images.append(png)
        parts.append(IMAGE_PLACEHOLDER)
      else:
        raise ValueError(f"unknown block type {block['type']!r}")
    return "".join(parts), images

  def _tokenize(self, text: str, images: list[bytes]) -> Segment:
    ids = [int(t) for t in self.tokenizer(text, add_special_tokens=False)["input_ids"]]
    if not images:
      return Segment(ids)
    _, grid = self.pixel_values(images)
    grid_list = [[int(x) for x in g] for g in grid]
    tokens = [g[0] * g[1] * g[2] // (self.merge_size**2) for g in grid_list]
    return Segment(ids, images, grid_list, tokens)

  # ---- the context's pieces ---------------------------------------------------------------------------------------

  def initial(self, system_prompt: str, user_blocks: list[dict[str, Any]], prefix_length: int = 0) -> Segment:
    """The rendered template for the system prompt and the first observation, plus the generation prompt."""
    user_text, images = self._blocks_to_text(user_blocks)

    def render(pad: str) -> Segment:
      messages = [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_text + pad}]
      text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
      return self._tokenize(text, images)

    return self._avoid_bad_length(render, prefix_length)

  def user_turn(self, user_blocks: list[dict[str, Any]], prefix_length: int = 0) -> Segment:
    """The next observation as a user message after a finished assistant turn (which ended with <|im_end|>), plus the
    generation prompt. ``prefix_length``: the expanded length of the context so far (see ``_avoid_bad_length``)."""
    user_text, images = self._blocks_to_text(user_blocks)

    def render(pad: str) -> Segment:
      text = f"\n<|im_start|>user\n{user_text}{pad}<|im_end|>\n{self.generation_prompt}"
      return self._tokenize(text, images)

    return self._avoid_bad_length(render, prefix_length)

  def _avoid_bad_length(self, render, prefix_length: int) -> Segment:
    """vLLM-TPU bug workaround: when a prompt is fully prefix-cached except its last token (identical prompts within
    a group; the cache works in blocks of BLOCK_TOKENS), i.e. its expanded length is 1 mod BLOCK_TOKENS, the first
    sampled token is garbage (<|im_end|> at once, ~50% of first turns in demo5). Pad the user text with newlines
    until the total prompt length is not 1 mod BLOCK_TOKENS."""
    pad = ""
    for _ in range(4):
      seg = render(pad)
      total = prefix_length + expanded_length(seg.token_ids, self.image_pad, seg.image_tokens)
      if total % self.BLOCK_TOKENS != 1:
        return seg
      pad += "\n"
    return seg

  def pixel_values(self, images: list[bytes]) -> tuple[np.ndarray, np.ndarray]:
    """``(pixel_values, image_grid_thw)`` of PNG frames, as the trainer's vision encoder takes them."""
    pil = [Image.open(io.BytesIO(p)).convert("RGB") for p in images]
    enc = self.processor.image_processor(images=pil, return_tensors="np")
    return enc["pixel_values"], enc["image_grid_thw"]

  def decode(self, token_ids: list[int]) -> str:
    return self.tokenizer.decode(token_ids, skip_special_tokens=False)
