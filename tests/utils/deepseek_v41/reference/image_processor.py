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

"""Clean-room plain-PyTorch image preprocessing and grid-planning test helper for DeepSeek-V4.1."""

from __future__ import annotations

import base64
import dataclasses
import io
import math
from typing import Any

import numpy as np
from PIL import Image
from PIL import ImageOps
import torch

TEXT = -1
IMAGE_START = 0
IMAGE = 1
IMAGE_NEW_LINE = 2
IMAGE_END = 3

IMAGE_PLACEHOLDER = "<｜deepseek_image｜>"


@dataclasses.dataclass
class ImageInput:
  """Container holding one pre-processed image span and its ViT patches."""

  start: int
  patches: torch.Tensor
  n_vit_h: int
  n_vit_w: int
  types: torch.Tensor


def num_image_tokens(n_llm_h: int, n_llm_w: int) -> int:
  """Returns total token span length `1 + n_llm_h * (n_llm_w + 1) + 1`."""
  return n_llm_h * (n_llm_w + 1) + 2


def llm_grid(best_height: int, best_width: int, patch_size: int, downsample_ratio: int) -> tuple[int, int]:
  """Computes `(n_llm_h, n_llm_w)` aligned grid dimensions from pixel size."""
  return (
      math.ceil((best_height // patch_size) / downsample_ratio),
      math.ceil((best_width // patch_size) / downsample_ratio),
  )


def solve_resize_ratio(
    height: float,
    width: float,
    patch_size: int,
    downsample_ratio: int,
    max_n_token: int,
) -> tuple[int, int]:
  """Computes the largest aspect-preserving pixel dimensions fitting inside `max_n_token`."""
  aspect = height / width
  max_w_float = math.sqrt((max_n_token - 2) / aspect + 0.25) - 0.5
  max_h_float = max_w_float * aspect
  cell = patch_size * downsample_ratio
  if max_w_float < 1.0:
    return ((max_n_token - 2) // 2) * cell, cell
  if max_h_float < 1.0:
    return cell, (max_n_token - 3) * cell
  beta = min(math.floor(max_w_float) * cell / width, math.floor(max_h_float) * cell / height)
  return math.floor(height * beta / patch_size) * patch_size, math.floor(width * beta / patch_size) * patch_size


def safe_resize(
    height: float,
    width: float,
    best_height: int,
    best_width: int,
    patch_size: int,
    downsample_ratio: int,
    max_n_token: int,
) -> tuple[int, int, int, int]:
  """Shrinks `(best_height, best_width)` when the initial grid exceeds `max_n_token`."""
  n_llm_h, n_llm_w = llm_grid(best_height, best_width, patch_size, downsample_ratio)
  if num_image_tokens(n_llm_h, n_llm_w) > max_n_token:
    best_height, best_width = solve_resize_ratio(height, width, patch_size, downsample_ratio, max_n_token)
    n_llm_h, n_llm_w = llm_grid(best_height, best_width, patch_size, downsample_ratio)
    if num_image_tokens(n_llm_h, n_llm_w) > max_n_token:
      raise ValueError(f"Planned grid {(n_llm_h, n_llm_w)} exceeds max_n_token={max_n_token}.")
  return n_llm_h, n_llm_w, best_height, best_width


def load_image_bytes(record: Any) -> bytes:
  """Extracts raw image bytes from bytes, a file path, or a dict record."""
  if isinstance(record, (bytes, bytearray)):
    return bytes(record)
  if isinstance(record, str):
    with open(record, "rb") as f:
      return f.read()
  if isinstance(record, dict):
    if "data" in record:
      data = record["data"]
      if isinstance(data, (bytes, bytearray)):
        return bytes(data)
      if isinstance(data, str):
        return base64.b64decode(data)
    if "path" in record:
      with open(record["path"], "rb") as f:
        return f.read()
    if "base64" in record:
      return base64.b64decode(record["base64"])
  raise ValueError(f"Unsupported image record type: {type(record).__name__}")


def plan_image_grid(width: int, height: int, args: Any) -> tuple[int, int, int, int]:
  """Plans `(n_llm_h, n_llm_w, best_height, best_width)` for an RGB image."""
  adj_w: float = float(width)
  adj_h: float = float(height)
  max_wh_ratio = getattr(args, "vision_max_wh_ratio", None)
  if max_wh_ratio is not None and adj_w > adj_h * max_wh_ratio:
    adj_w = adj_h * max_wh_ratio
  min_pixels = int(getattr(args, "vision_min_pixels", 0))
  if 0 < adj_w * adj_h < min_pixels:
    scale = (min_pixels / (adj_w * adj_h)) ** 0.5
    adj_w = int(adj_w * scale)
    adj_h = int(adj_h * scale)
  patch_size = int(args.vision_patch_size)
  best_width = math.ceil(adj_w / patch_size) * patch_size
  best_height = math.ceil(adj_h / patch_size) * patch_size
  return safe_resize(
      adj_h,
      adj_w,
      best_height,
      best_width,
      patch_size,
      int(args.vision_downsample_ratio),
      int(args.vision_max_n_token),
  )


def load_image(record: Any, args: Any) -> tuple[torch.Tensor, int, int, int, int]:
  """Decodes, resizes/pads, normalizes to `[-1, 1]` bf16, and patchifies an image."""
  if isinstance(record, Image.Image):
    image = record.convert("RGB")
  else:
    image = Image.open(io.BytesIO(load_image_bytes(record))).convert("RGB")
  n_llm_h, n_llm_w, best_height, best_width = plan_image_grid(image.width, image.height, args)
  max_wh_ratio = getattr(args, "vision_max_wh_ratio", None)
  if max_wh_ratio is not None and image.width >= max_wh_ratio * image.height:
    image = image.resize((best_width, best_height))
  else:
    image = ImageOps.pad(image, (best_width, best_height), color=(127, 127, 127))
  p = int(args.vision_patch_size)
  n_vit_h = best_height // p
  n_vit_w = best_width // p
  arr = torch.from_numpy(np.asarray(image, dtype=np.float32)).permute(2, 0, 1) / 255.0
  arr = ((arr - 0.5) / 0.5).to(torch.bfloat16)
  patches = arr.reshape(3, n_vit_h, p, n_vit_w, p).permute(1, 3, 0, 2, 4).reshape(n_vit_h * n_vit_w, 3, p, p)
  return patches, n_vit_h, n_vit_w, n_llm_h, n_llm_w


def image_token_types(n_llm_h: int, n_llm_w: int) -> torch.Tensor:
  """Returns 1D int64 token-type sequence: START, `n_llm_h` rows of (`n_llm_w` IMAGE + NEW_LINE), END."""
  rows = [IMAGE_START]
  for _ in range(n_llm_h):
    rows.extend([IMAGE] * n_llm_w)
    rows.append(IMAGE_NEW_LINE)
  rows.append(IMAGE_END)
  return torch.tensor(rows, dtype=torch.int64)


def prepare_vl_inputs(
    prompt: str,
    images: list[Any],
    tokenizer: Any,
    args: Any,
) -> tuple[list[int], list[int], list[ImageInput]]:
  """Tokenizes `prompt`, expanding each image placeholder into its planned token span."""
  chunks = prompt.split(IMAGE_PLACEHOLDER)
  if len(chunks) - 1 != len(images):
    raise ValueError(f"Prompt has {len(chunks) - 1} image placeholders, got {len(images)} images.")
  input_ids: list[int] = []
  token_types: list[int] = []
  image_inputs: list[ImageInput] = []
  for idx, chunk in enumerate(chunks):
    if chunk:
      ids = tokenizer.encode(chunk, add_special_tokens=idx == 0)
      input_ids.extend(ids)
      token_types.extend([TEXT] * len(ids))
    if idx < len(images):
      patches, n_vit_h, n_vit_w, n_llm_h, n_llm_w = load_image(images[idx], args)
      types = image_token_types(n_llm_h, n_llm_w)
      start = len(input_ids)
      span_len = int(types.numel())
      input_ids.extend([int(args.image_token_id)] * span_len)
      token_types.extend(types.tolist())
      image_inputs.append(ImageInput(start=start, patches=patches, n_vit_h=n_vit_h, n_vit_w=n_vit_w, types=types))
  return input_ids, token_types, image_inputs
