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

"""Model-specific multimodal processing for the MaxText vLLM adapter."""

from typing import Any, Protocol

from flax.core.spmd import logical_axis_rules
import jax
import jax.numpy as jnp
from maxtext.multimodal import processor_qwen3_omni
import numpy as np
from tpu_inference.models.jax.utils.multi_modal_utils import convert_torch_tensor_to_jax, normalize_mm_grid_thw


class MultimodalHandler(Protocol):
  """Connects one MaxText model family to vLLM's multimodal APIs.

  vLLM processes raw media and passes the resulting tensors to this handler.
  The handler converts those tensors and runs the MaxText modality encoder.
  The registered processor may come from vLLM or MaxText.
  """

  def register_processor(self, model_class: type) -> None:
    """Registers a vLLM-compatible processor for the MaxText model class."""

  def embed_multimodal(
      self,
      model: Any,
      maxtext_config: Any,
      mesh: jax.sharding.Mesh,
      **processor_outputs: Any,
  ) -> list[jax.Array]:
    """Runs the MaxText modality encoder on processor output tensors.

    Each item has shape (num_tokens, emb_dim * (1 + num_deepstack_layers)). The first emb_dim columns are
    the token embeddings. Each following block of emb_dim columns holds the deepstack features of one layer.
    """

  def num_deepstack_layers(self, maxtext_config: Any) -> int:
    """Returns how many decoder layers receive deepstack visual features."""

  def mrope_input_positions(
      self,
      maxtext_config: Any,
      input_tokens: list[int],
      mm_features: list[Any],
  ) -> tuple[np.ndarray, int]:
    """Returns the MRoPE positions of a prompt, shape (3, seq_len), and its position delta."""


class Qwen3VLMultimodalHandler:
  """Connects vLLM's Qwen3-VL processor to MaxText's vision encoder."""

  def register_processor(self, model_class: type) -> None:
    """Registers vLLM's Qwen3-VL processor for the MaxText wrapper with image-only limits."""
    # These imports are intentionally local. Text-only MaxText users should not
    # need vLLM's multimodal model modules during adapter import.
    from vllm.exceptions import VLLMValidationError  # pylint: disable=import-outside-toplevel
    from vllm.model_executor.models.qwen3_vl import (  # pylint: disable=import-outside-toplevel
        Qwen3VLDummyInputsBuilder,
        Qwen3VLMultiModalProcessor,
        Qwen3VLProcessingInfo,
    )
    from vllm.multimodal import MULTIMODAL_REGISTRY  # pylint: disable=import-outside-toplevel
    from vllm.multimodal.parse import DictEmbeddingItems, EmbeddingItems  # pylint: disable=import-outside-toplevel
    from vllm.multimodal.processing import BaseProcessingInfo  # pylint: disable=import-outside-toplevel

    class _ImageOnlyQwen3VLProcessingInfo(Qwen3VLProcessingInfo):
      """Declares image-only multimodal limits for the MaxText Qwen3-VL adapter."""

      def get_supported_mm_limits(self) -> dict[str, int | None]:
        """Returns unlimited image support and omits unsupported video inputs."""
        return {"image": None}

      def get_mm_max_tokens_per_item(self, seq_len: int, mm_counts: Any) -> dict[str, int]:
        """Returns the max token count for images without querying video limits."""
        del seq_len, mm_counts
        return {"image": self.get_max_image_tokens()}

      def get_supported_mm_processor_kwargs(self) -> dict[str, set[str]]:
        """Skips Qwen3VLProcessingInfo's override, which expects a videos_kwargs entry."""
        return BaseProcessingInfo.get_supported_mm_processor_kwargs(self)

      def parse_mm_data(self, mm_data: Any, *, validate: bool = True) -> Any:
        """Rejects non-image modalities and precomputed embeddings when validating."""
        if validate:
          for modality, items in mm_data.items():
            if modality == "image" or items is None or (isinstance(items, (list, tuple, dict)) and not items):
              continue
            raise VLLMValidationError(
                f"The Qwen3-VL vLLM handler does not support {modality} inputs.", parameter=modality
            )
        mm_items = super().parse_mm_data(mm_data, validate=False)
        if validate:
          for modality, items in mm_items.items():
            if isinstance(items, (EmbeddingItems, DictEmbeddingItems)):
              raise VLLMValidationError(
                  f"The Qwen3-VL vLLM handler does not support precomputed {modality} embeddings.",
                  parameter=modality,
              )
            self.validate_num_items(modality, len(items))
        return mm_items

    MULTIMODAL_REGISTRY.register_processor(
        Qwen3VLMultiModalProcessor,
        info=_ImageOnlyQwen3VLProcessingInfo,
        dummy_inputs=Qwen3VLDummyInputsBuilder,
    )(model_class)

  def embed_multimodal(
      self,
      model: Any,
      maxtext_config: Any,
      mesh: jax.sharding.Mesh,
      **processor_outputs: Any,
  ) -> list[jax.Array]:
    """Runs the MaxText vision encoder on vLLM Qwen3-VL processor outputs."""
    if any(processor_outputs.get(k) is not None for k in ("pixel_values_videos", "video_grid_thw", "video_embeds")):
      raise ValueError("The Qwen3-VL vLLM handler does not support video inputs.")
    if processor_outputs.get("image_embeds") is not None:
      raise ValueError("The Qwen3-VL vLLM handler does not support precomputed image embeddings.")
    if processor_outputs.get("pixel_values") is None or processor_outputs.get("image_grid_thw") is None:
      raise ValueError("Expected 'pixel_values' and 'image_grid_thw' in Qwen3-VL processor outputs.")
    pixel_values = convert_torch_tensor_to_jax(processor_outputs["pixel_values"], dtype=maxtext_config.dtype)
    image_grid_thw = _validate_pixel_values_and_grid(pixel_values, processor_outputs["image_grid_thw"], maxtext_config)

    embeddings = []
    current_idx = 0
    patch_size = maxtext_config.patch_size_for_vit
    temporal_patch_size = maxtext_config.temporal_patch_size_for_vit
    channels = maxtext_config.num_channels_for_vit

    for grid_t, grid_h, grid_w in image_grid_thw:
      image_size = grid_t * grid_h * grid_w
      image_pixels = pixel_values[current_idx : current_idx + image_size, :]
      input_images = image_pixels.reshape(
          1,
          channels,
          grid_t * temporal_patch_size,
          grid_h * patch_size,
          grid_w * patch_size,
      )

      with mesh, logical_axis_rules(maxtext_config.logical_axis_rules):
        image_embeddings, deepstack_features = model.vision_encoder(input_images=input_images, deterministic=True)
      # vLLM carries one array per image from here to the decoder, so the deepstack features of each layer ride
      # in extra columns next to the token embeddings.
      embeddings.append(jnp.concatenate([image_embeddings, *(deepstack_features or ())], axis=-1).squeeze(0))
      current_idx += image_size

    return embeddings

  def num_deepstack_layers(self, maxtext_config: Any) -> int:
    """Returns the number of Qwen3-VL deepstack layers."""
    return len(maxtext_config.deepstack_visual_indexes_for_vit)

  def mrope_input_positions(
      self,
      maxtext_config: Any,
      input_tokens: list[int],
      mm_features: list[Any],
  ) -> tuple[np.ndarray, int]:
    """Returns Qwen3-VL MRoPE positions, shape (3, seq_len), and the position delta of the prompt."""
    seq_len = len(input_tokens)
    spatial_merge_size = maxtext_config.spatial_merge_size_for_vit
    position_id_per_seconds = maxtext_config.position_id_per_seconds
    llm_pos_ids_list: list[np.ndarray] = []
    cursor = 0

    for mm_feature in sorted(mm_features, key=lambda f: f.mm_position.offset):
      offset, length, grid_arr = _parse_image_feature(mm_feature, cursor, seq_len, spatial_merge_size)
      text_len = offset - cursor
      st_idx = int(llm_pos_ids_list[-1].max()) + 1 if llm_pos_ids_list else 0
      if text_len > 0:
        llm_pos_ids_list.append(np.broadcast_to(np.arange(text_len, dtype=np.int64), (3, text_len)) + st_idx)
        st_idx += text_len

      grid_hs = grid_arr[:, 1]
      grid_ws = grid_arr[:, 2]
      for vision_idx, grid_t in enumerate(grid_arr[:, 0]):
        t_index = np.arange(int(grid_t), dtype=np.float32) * position_id_per_seconds
        image_pos = processor_qwen3_omni.get_llm_pos_ids_for_vision(
            st_idx, vision_idx, spatial_merge_size, t_index, grid_hs, grid_ws
        )
        llm_pos_ids_list.append(np.asarray(image_pos, dtype=np.int64))
        st_idx = int(llm_pos_ids_list[-1].max()) + 1

      cursor = offset + length

    if cursor < seq_len:
      st_idx = int(llm_pos_ids_list[-1].max()) + 1 if llm_pos_ids_list else 0
      text_len = seq_len - cursor
      llm_pos_ids_list.append(np.broadcast_to(np.arange(text_len, dtype=np.int64), (3, text_len)) + st_idx)

    if not llm_pos_ids_list:
      return np.empty((3, 0), dtype=np.int32), 0

    positions = np.concatenate(llm_pos_ids_list, axis=1)
    return positions.astype(np.int32), int(positions.max()) + 1 - seq_len


_INT64_MAX = int(np.iinfo(np.int64).max)


def _parse_positive_grid_thw(
    raw_grid: Any,
    *,
    spatial_merge_size: int | None = None,
    expected_length: int | None = None,
) -> list[tuple[int, int, int]]:
  """Normalizes and validates ``image_grid_thw`` using arbitrary-precision Python ints."""
  if spatial_merge_size is not None and (isinstance(spatial_merge_size, bool) or spatial_merge_size <= 0):
    raise ValueError(f"spatial_merge_size must be positive, got {spatial_merge_size}.")
  grid = normalize_mm_grid_thw(raw_grid)
  if not grid:
    raise ValueError("Multimodal feature is missing data (image_grid_thw) required for Qwen3-VL.")

  rows: list[tuple[int, int, int]] = []
  total_tokens = 0
  for row in grid:
    if len(row) != 3:
      raise ValueError(f"Each image_grid_thw entry must have 3 dimensions, got {row}.")
    t, h, w = int(row[0]), int(row[1]), int(row[2])
    if min(t, h, w) <= 0:
      raise ValueError(f"image_grid_thw dimensions must be positive, got {row}.")
    if max(t, h, w) > _INT64_MAX:
      raise ValueError(f"image_grid_thw dimensions exceed int64 range: {row}.")
    if spatial_merge_size is not None and (h % spatial_merge_size != 0 or w % spatial_merge_size != 0):
      raise ValueError(
          f"image_grid_thw spatial dimensions {row} must be divisible by spatial_merge_size={spatial_merge_size}."
      )
    if spatial_merge_size is not None and expected_length is not None:
      total_tokens += t * (h // spatial_merge_size) * (w // spatial_merge_size)
      if total_tokens > expected_length:
        raise ValueError(
            f"Multimodal feature length {expected_length} does not match image_grid_thw token count "
            f"(exceeds {expected_length})."
        )
    rows.append((t, h, w))

  if spatial_merge_size is not None and expected_length is not None and total_tokens != expected_length:
    raise ValueError(
        f"Multimodal feature length {expected_length} does not match image_grid_thw token count {total_tokens}."
    )
  return rows


def _validate_pixel_values_and_grid(
    pixel_values: jax.Array, raw_grid: Any, maxtext_config: Any
) -> list[tuple[int, int, int]]:
  """Validates ``pixel_values`` shape and ``image_grid_thw`` patch count."""
  if pixel_values.ndim != 2:
    raise ValueError(f"Expected 2D pixel_values, got shape {pixel_values.shape}.")
  image_grid_thw = _parse_positive_grid_thw(raw_grid, spatial_merge_size=maxtext_config.spatial_merge_size_for_vit)
  patch_size = maxtext_config.patch_size_for_vit
  expected_width = maxtext_config.num_channels_for_vit * maxtext_config.temporal_patch_size_for_vit * patch_size**2
  if pixel_values.shape[1] != expected_width:
    raise ValueError(f"Expected pixel_values width {expected_width}, got {pixel_values.shape[1]}.")
  total_patches = 0
  for grid_t, grid_h, grid_w in image_grid_thw:
    total_patches += grid_t * grid_h * grid_w
    if total_patches > pixel_values.shape[0]:
      raise ValueError(f"image_grid_thw requires at least {total_patches} patches, got {pixel_values.shape[0]} rows.")
  if total_patches != pixel_values.shape[0]:
    raise ValueError(f"image_grid_thw requires {total_patches} patches, got {pixel_values.shape[0]} rows.")
  return image_grid_thw


def _parse_image_feature(
    mm_feature: Any,
    cursor: int,
    seq_len: int,
    spatial_merge_size: int,
) -> tuple[int, int, np.ndarray]:
  """Validates one Qwen3-VL multimodal feature and returns ``(offset, length, grid_arr)``."""
  if mm_feature.modality != "image":
    raise ValueError(f"The Qwen3-VL vLLM handler does not support {mm_feature.modality} inputs.")
  if mm_feature.data is None:
    raise ValueError("Multimodal feature is missing data (image_grid_thw) required for Qwen3-VL MRoPE positions.")
  mm_input = mm_feature.data.get_data()
  if mm_input.get("video_grid_thw") is not None:
    raise ValueError("The Qwen3-VL vLLM handler does not support video inputs.")
  raw_grid = mm_input.get("image_grid_thw")
  if raw_grid is None:
    raise ValueError("Multimodal feature is missing data (image_grid_thw) required for Qwen3-VL MRoPE positions.")

  offset = int(mm_feature.mm_position.offset)
  length = int(mm_feature.mm_position.length)
  if offset < cursor or length < 0 or offset + length > seq_len:
    raise ValueError(
        f"Multimodal feature span [{offset}, {offset + length}) is out of bounds or overlaps prior cursor "
        f"{cursor} for sequence length {seq_len}."
    )

  rows = _parse_positive_grid_thw(raw_grid, spatial_merge_size=spatial_merge_size, expected_length=length)
  return offset, length, np.asarray(rows, dtype=np.int64)


def merge_masked_multimodal_embeddings(
    inputs_embeds: jax.Array,
    multimodal_embeddings: jax.Array,
    is_multimodal: jax.Array,
) -> jax.Array:
  """Merges ``multimodal_embeddings`` into ``inputs_embeds`` at positions marked by ``is_multimodal``.

  Rows in ``multimodal_embeddings`` are cast to ``inputs_embeds.dtype`` and assigned in row-major order to
  ``True`` entries of ``is_multimodal``. Positions past ``multimodal_embeddings.shape[0]`` retain their
  entries from ``inputs_embeds`` rather than repeating the trailing embedding row.

  Args:
    inputs_embeds: Base token embeddings of shape ``(..., emb_dim)``.
    multimodal_embeddings: 2D modality embeddings of shape ``(num_mm_tokens, emb_dim)``.
    is_multimodal: Boolean array whose shape matches ``inputs_embeds.shape[:-1]``.

  Returns:
    Merged embeddings with the same shape and dtype as ``inputs_embeds``.
  """
  mask_arr = jnp.asarray(is_multimodal)
  if not jnp.issubdtype(mask_arr.dtype, jnp.bool_):
    raise ValueError(f"is_multimodal must have boolean dtype, got {mask_arr.dtype}.")
  if mask_arr.shape != inputs_embeds.shape[:-1]:
    raise ValueError(
        f"is_multimodal shape {mask_arr.shape} does not match inputs_embeds leading shape {inputs_embeds.shape[:-1]}."
    )
  if multimodal_embeddings.ndim != 2 or multimodal_embeddings.shape[-1] != inputs_embeds.shape[-1]:
    raise ValueError(
        f"multimodal_embeddings shape {multimodal_embeddings.shape} must be "
        f"(num_mm_tokens, {inputs_embeds.shape[-1]})."
    )
  num_mm_tokens = multimodal_embeddings.shape[0]
  if num_mm_tokens == 0:
    return inputs_embeds

  flat_mask = mask_arr.reshape(-1)
  gather_indices = jnp.cumsum(flat_mask)
  in_bounds = flat_mask & (gather_indices <= num_mm_tokens)
  mm_embeds = jnp.asarray(multimodal_embeddings, dtype=inputs_embeds.dtype)
  dummy_row = jnp.zeros((1, mm_embeds.shape[-1]), dtype=inputs_embeds.dtype)
  padded = jnp.concatenate([dummy_row, mm_embeds], axis=0)
  gathered = padded[jnp.where(in_bounds, gather_indices, 0)].reshape(inputs_embeds.shape)
  return jnp.where(in_bounds.reshape(mask_arr.shape)[..., None], gathered, inputs_embeds)


def pad_embeddings_for_deepstack(inputs_embeds: jax.Array, num_deepstack_layers: int) -> jax.Array:
  """Appends zero deepstack columns to token embeddings so they match the modality embedding width."""
  pad_width = ((0, 0),) * (inputs_embeds.ndim - 1) + ((0, num_deepstack_layers * inputs_embeds.shape[-1]),)
  return jnp.pad(inputs_embeds, pad_width)


def split_deepstack_embeddings(
    inputs_embeds: jax.Array, num_deepstack_layers: int
) -> tuple[jax.Array, list[jax.Array], jax.Array]:
  """Splits merged embeddings into token embeddings, per-layer deepstack features and their token mask.

  Note: The non-zero row mask assumes an aligned per-token layout (``[N, 1, E]``), not packed
  ``num_visual_tokens < seq_len`` layouts.

  Args:
    inputs_embeds: Merged embeddings, shape (num_tokens, emb_dim * (1 + num_deepstack_layers)).
    num_deepstack_layers: Number of deepstack feature blocks after the token embeddings.

  Returns:
    The token embeddings, shape (num_tokens, emb_dim), one (num_tokens, emb_dim) array of deepstack features
    per layer, and a boolean (num_tokens,) mask of the tokens that have deepstack features.
  """
  token_embeds, *deepstack_features = jnp.split(inputs_embeds, 1 + num_deepstack_layers, axis=-1)
  # Text tokens were padded with zeros, so a token has deepstack features exactly when some column is non-zero.
  has_deepstack = jnp.any(jnp.concatenate(deepstack_features, axis=-1) != 0, axis=-1)
  return token_embeds, deepstack_features, has_deepstack


_MULTIMODAL_HANDLERS: tuple[tuple[str, MultimodalHandler], ...] = (("qwen3-vl", Qwen3VLMultimodalHandler()),)


def get_multimodal_handler(model_name: str | None) -> MultimodalHandler | None:
  """Returns the handler for a MaxText model name, or ``None``."""
  if not model_name:
    return None
  for model_prefix, handler in _MULTIMODAL_HANDLERS:
    if model_name.startswith(model_prefix):
      return handler
  return None
