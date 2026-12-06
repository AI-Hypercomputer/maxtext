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


"""Gemma4-specific utilities for multimodal features."""

from dataclasses import dataclass
import math
from typing import Sequence

import numpy as np
from PIL import Image

from maxtext.multimodal import utils as mm_utils

# Constants for Gemma4-specific processing
GEMMA4_PATCH_SIZE = 16
GEMMA4_POOLING_KERNEL = 3
# Soft token budgets per image that Gemma 4 supports, and the one MaxText uses. An image is resized, keeping its aspect
# ratio, to the largest size whose patches fit the budget, so it yields at most this many soft tokens.
GEMMA4_SUPPORTED_SOFT_TOKENS = (70, 140, 280, 560, 1120)
GEMMA4_MAX_SOFT_TOKENS = 280
# The patch sequence of every image is padded to this length (2520), so all images share one static shape.
GEMMA4_MAX_PATCHES = GEMMA4_MAX_SOFT_TOKENS * GEMMA4_POOLING_KERNEL**2
# (x, y) position of the padding patches.
GEMMA4_POSITION_PAD_VALUE = -1
# A 672x960 image fills the patch budget exactly (42x60 patches, 280 soft tokens) and is not resized. This is the
# patch grid assumed for patches that come without positions (model initialization).
GEMMA4_IMAGE_HEIGHT = 672
GEMMA4_IMAGE_WIDTH = 960

GEMMA4_IMAGE_PLACEHOLDER_IN_PROMPT = "<|image|>"
GEMMA4_BEGIN_IMAGE_TOKEN = 255999
GEMMA4_END_IMAGE_TOKEN = 258882
GEMMA4_NEW_LINE_TOKEN = 108
GEMMA4_TOKEN_PLACEHOLDER = 258880
# 2 extra tokens to pad around image: <begin_image>, <end_of_image>
GEMMA4_NUM_EXTRA_TOKENS_PER_MEDIA = 2


@dataclass
class Gemma4PreprocessorOutput(mm_utils.PreprocessorOutput):
  """The output of Gemma4 image preprocessor.

  Attributes:
    num_images: Number of images.
    pixel_values: Patches of shape [num_images, max_patches, patch_size * patch_size * 3], pixels in [0, 1]. The
      patches of an image come in row-major order and are zero-padded to `max_patches`.
    positions_xy: (x, y) patch coordinates of shape [num_images, max_patches, 2]; -1 for the padding patches.
    num_soft_tokens_per_image: Number of soft tokens each image takes in the text sequence.
  """

  num_images: int = 0
  pixel_values: None | np.ndarray = None
  pixel_mask: None | np.ndarray = None
  positions_xy: None | np.ndarray = None
  num_soft_tokens_per_image: None | list[int] = None


def get_aspect_ratio_preserving_size(
    height: int,
    width: int,
    patch_size: int = GEMMA4_PATCH_SIZE,
    max_patches: int = GEMMA4_MAX_PATCHES,
    pooling_kernel_size: int = GEMMA4_POOLING_KERNEL,
) -> tuple[int, int]:
  """Returns the (height, width) an image is resized to: the largest size of the same aspect ratio within the budget.

  The target has at most `max_patches` patches of `patch_size`, and sides divisible by
  `pooling_kernel_size * patch_size`. Same as `get_aspect_ratio_preserving_size` of the HuggingFace Gemma 4 image
  processor.
  """
  target_px = max_patches * (patch_size**2)
  factor = math.sqrt(target_px / (height * width))
  side_mult = pooling_kernel_size * patch_size

  # Round down to the nearest multiple of side_mult
  target_height = int(math.floor(factor * height / side_mult)) * side_mult
  target_width = int(math.floor(factor * width / side_mult)) * side_mult

  if target_height == 0 and target_width == 0:
    raise ValueError(
        f"Cannot resize a {height}x{width} image: both sides round to 0. The resized sides must be divisible by "
        f"`pooling_kernel_size * patch_size`={side_mult}."
    )

  # Very elongated images: one side rounds to 0, so it takes one pooling window and the other side is capped.
  max_side_length = (max_patches // pooling_kernel_size**2) * side_mult
  if target_height == 0:
    target_height = side_mult
    target_width = min(int(math.floor(width / height)) * side_mult, max_side_length)
  elif target_width == 0:
    target_width = side_mult
    target_height = min(int(math.floor(height / width)) * side_mult, max_side_length)

  if target_height * target_width > target_px:
    raise ValueError(
        f"Resizing [{height}x{width}] to [{target_height}x{target_width}] exceeds {max_patches} patches of size"
        f" {patch_size}."
    )
  return target_height, target_width


def _image_to_patches(image: np.ndarray, patch_size: int) -> np.ndarray:
  """Converts an image [H, W, C] into row-major patches [(H / patch_size) * (W / patch_size), patch_size**2 * C]."""
  height, width, channels = image.shape
  patches_h, patches_w = height // patch_size, width // patch_size
  patches = image.reshape(patches_h, patch_size, patches_w, patch_size, channels)
  return patches.transpose(0, 2, 1, 3, 4).reshape(patches_h * patches_w, patch_size * patch_size * channels)


def preprocess_mm_data_gemma4(images, max_soft_tokens: int = GEMMA4_MAX_SOFT_TOKENS):
  """Preprocesses images for Gemma4 models, like the HuggingFace Gemma 4 image processor.

  Each image is resized to fit the soft token budget while keeping its aspect ratio, rescaled to [0, 1], cut into
  patches, and its patch sequence is padded to `max_soft_tokens * pooling_kernel**2` patches. Images of any size and
  aspect ratio therefore share one static shape, and an image takes `num_soft_tokens_per_image` (at most
  `max_soft_tokens`) soft tokens in the text sequence.

  Args:
    images: One uint8 RGB image [H, W, 3], or a list of them (sizes may differ).
    max_soft_tokens: Soft token budget per image, one of `GEMMA4_SUPPORTED_SOFT_TOKENS`.
  """
  if max_soft_tokens not in GEMMA4_SUPPORTED_SOFT_TOKENS:
    raise ValueError(f"`max_soft_tokens` must be one of {GEMMA4_SUPPORTED_SOFT_TOKENS}, got {max_soft_tokens}.")
  max_patches = max_soft_tokens * GEMMA4_POOLING_KERNEL**2

  images_in = [images] if isinstance(images, np.ndarray) else list(images)

  all_patches, all_positions, num_soft_tokens_per_image = [], [], []
  for img in images_in:
    img = np.asarray(img)
    if img.ndim != 3 or img.shape[-1] != mm_utils.NUM_IMAGE_CHANNELS:
      raise ValueError(f"Expected an RGB image of shape [H, W, 3], got {img.shape}.")
    height, width = img.shape[:2]
    target_height, target_width = get_aspect_ratio_preserving_size(height, width, max_patches=max_patches)
    if (target_height, target_width) != (height, width):
      # PIL resize expects (width, height)
      img = np.asarray(Image.fromarray(img).resize((target_width, target_height), resample=Image.Resampling.BICUBIC))

    # Gemma 4 expects inputs strictly in the [0, 1] range.
    patches = _image_to_patches(img.astype(np.float32) / 255.0, GEMMA4_PATCH_SIZE)
    num_patches = patches.shape[0]
    num_soft_tokens_per_image.append(num_patches // GEMMA4_POOLING_KERNEL**2)

    # (x, y) coordinates of the patches, in the row-major order of the patches.
    grid_x, grid_y = np.meshgrid(
        np.arange(target_width // GEMMA4_PATCH_SIZE), np.arange(target_height // GEMMA4_PATCH_SIZE), indexing="xy"
    )
    positions = np.stack([grid_x, grid_y], axis=-1).reshape(num_patches, 2)

    pad = max_patches - num_patches
    all_patches.append(np.pad(patches, [(0, pad), (0, 0)]))
    all_positions.append(np.pad(positions, [(0, pad), (0, 0)], constant_values=GEMMA4_POSITION_PAD_VALUE))

  return Gemma4PreprocessorOutput(
      num_images=len(images_in),
      pixel_values=np.stack(all_patches, axis=0).astype(np.float32),
      positions_xy=np.stack(all_positions, axis=0).astype(np.int32),
      num_soft_tokens_per_image=num_soft_tokens_per_image,
  )


def get_image_offsets_gemma4(processor_output: mm_utils.PreprocessorOutput | None):
  """Gets the increase in total token count after inserting image token placeholders.

  Without a `processor_output`, the increase for one image that uses the whole soft token budget.
  """
  num_soft_tokens_per_image = getattr(processor_output, "num_soft_tokens_per_image", None)
  if num_soft_tokens_per_image is None:
    has_images = processor_output is not None and processor_output.pixel_values is not None
    num_images = processor_output.pixel_values.shape[0] if has_images else 1  # pyrefly: ignore[missing-attribute]
    num_soft_tokens_per_image = [GEMMA4_MAX_SOFT_TOKENS] * num_images

  # Each image placeholder token becomes <begin_image>, the soft tokens, <end_of_image>.
  return sum(num_soft_tokens + GEMMA4_NUM_EXTRA_TOKENS_PER_MEDIA - 1 for num_soft_tokens in num_soft_tokens_per_image)


def reformat_prompt_gemma4(prompt, image_placeholder, num_images):
  """Reformats prompt for Gemma4 models by inserting image placeholders."""
  if image_placeholder in prompt:
    prompt = prompt.replace(image_placeholder, GEMMA4_IMAGE_PLACEHOLDER_IN_PROMPT)
  image_placeholder_count = prompt.count(GEMMA4_IMAGE_PLACEHOLDER_IN_PROMPT)
  if image_placeholder_count < num_images:
    prompt = GEMMA4_IMAGE_PLACEHOLDER_IN_PROMPT * (num_images - image_placeholder_count) + prompt
  formatted_prompt = f"<bos><|turn>user\n{prompt}<turn|>\n<|turn>model\n"
  return formatted_prompt


def _get_new_text_positions(
    *,
    offset_on: np.ndarray,
    offset_by: int,
) -> np.ndarray:
  offset = np.cumsum(offset_on, axis=-1) * offset_by
  new_positions = np.arange(offset_on.shape[-1]) + offset
  new_positions -= offset_by * offset_on
  return new_positions


def insert_sequence(
    tokens: np.ndarray,
    *,
    at: int,
    sequence: list[int],
    max_num_images: int,
) -> np.ndarray:
  """Inserts a sequence of tokens into the given tokens array at the specified token position."""
  original_dim = tokens.ndim
  if original_dim == 1:
    tokens = tokens[None, :]

  batch_size, length = tokens.shape
  mm_tokens_to_insert = np.array(sequence)

  offset_by = len(mm_tokens_to_insert) - 1
  length_with_mm = length + max_num_images * offset_by

  # Create a boolean mask where the image trigger token `at` is present.
  mm_start = tokens == at

  new_tokens = np.zeros((batch_size, length_with_mm), dtype=np.int64)
  new_text_pos = _get_new_text_positions(offset_on=mm_start, offset_by=offset_by)

  np.put_along_axis(new_tokens, new_text_pos, tokens, axis=1)

  batch_indices_to_zero, _ = np.where(mm_start)
  new_pos_to_zero = new_text_pos[mm_start]
  if batch_indices_to_zero.size > 0:
    new_tokens[batch_indices_to_zero, new_pos_to_zero] = 0

  batch_indices, seq_indices = np.nonzero(mm_start)

  if batch_indices.size > 0:
    intra_batch_img_idx = np.cumsum(mm_start, axis=1)[mm_start] - 1
    final_img_start_pos = seq_indices + intra_batch_img_idx * offset_by

    indices_to_insert = final_img_start_pos[:, None] + np.arange(len(mm_tokens_to_insert))
    new_tokens[batch_indices[:, None], indices_to_insert] = mm_tokens_to_insert

  if original_dim == 1:
    new_tokens = np.squeeze(new_tokens)
  return new_tokens


def add_extra_tokens_for_images_gemma4(
    tokens: np.ndarray | list,
    *,
    max_num_images: int = 1,
    num_soft_tokens_per_image: Sequence[int] | None = None,
):
  """Replaces image placeholder tokens with the full sequence of Gemma 4 image tokens.

  Args:
    tokens: Token ids. With `num_soft_tokens_per_image`, a single sequence [length].
    max_num_images: Without `num_soft_tokens_per_image`, the number of images the output has room for.
    num_soft_tokens_per_image: Number of soft tokens of each image, in the order of the placeholders. A placeholder
      beyond these images gets the whole budget (`GEMMA4_MAX_SOFT_TOKENS`). When None, every placeholder gets the
      whole budget and the output is zero-padded to `max_num_images` images.
  """
  if not isinstance(tokens, np.ndarray):
    tokens = np.asarray(tokens)

  if num_soft_tokens_per_image is None:
    mm_tokens = [
        GEMMA4_BEGIN_IMAGE_TOKEN,
        *[GEMMA4_TOKEN_PLACEHOLDER] * GEMMA4_MAX_SOFT_TOKENS,
        GEMMA4_END_IMAGE_TOKEN,
    ]
    return insert_sequence(
        at=GEMMA4_TOKEN_PLACEHOLDER,
        sequence=mm_tokens,
        tokens=tokens,
        max_num_images=max_num_images,
    )

  if tokens.ndim != 1:
    raise ValueError(f"Expected one token sequence with `num_soft_tokens_per_image`, got shape {tokens.shape}.")
  pieces = []
  start = 0
  for image_idx, placeholder_pos in enumerate(np.flatnonzero(tokens == GEMMA4_TOKEN_PLACEHOLDER)):
    if image_idx < len(num_soft_tokens_per_image):
      num_soft_tokens = int(num_soft_tokens_per_image[image_idx])
    else:
      num_soft_tokens = GEMMA4_MAX_SOFT_TOKENS
    pieces.append(tokens[start:placeholder_pos])
    pieces.append([GEMMA4_BEGIN_IMAGE_TOKEN, *[GEMMA4_TOKEN_PLACEHOLDER] * num_soft_tokens, GEMMA4_END_IMAGE_TOKEN])
    start = placeholder_pos + 1
  pieces.append(tokens[start:])
  return np.concatenate(pieces).astype(np.int64)


def get_dummy_image_shape_for_init_gemma4(batch_size=1, num_image_per_sequence=1):
  """Returns the shape of the dummy image patches for Gemma4 model's initialization."""
  image_shape = (
      batch_size,
      num_image_per_sequence,
      GEMMA4_MAX_PATCHES,
      GEMMA4_PATCH_SIZE * GEMMA4_PATCH_SIZE * mm_utils.NUM_IMAGE_CHANNELS,
  )
  return image_shape
