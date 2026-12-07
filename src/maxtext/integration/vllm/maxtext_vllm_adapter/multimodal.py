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

  def placeholder_token_ids(self, hf_config: Any) -> list[int]:
    """Returns token IDs whose embeddings are replaced by modality values."""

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
    """Registers vLLM's Qwen3-VL processor for the MaxText wrapper."""
    # These imports are intentionally local. Text-only MaxText users should not
    # need vLLM's multimodal model modules during adapter import.
    from vllm.model_executor.models.qwen3_vl import (  # pylint: disable=import-outside-toplevel
        Qwen3VLDummyInputsBuilder,
        Qwen3VLMultiModalProcessor,
        Qwen3VLProcessingInfo,
    )
    from vllm.multimodal import MULTIMODAL_REGISTRY  # pylint: disable=import-outside-toplevel

    MULTIMODAL_REGISTRY.register_processor(
        Qwen3VLMultiModalProcessor,
        info=Qwen3VLProcessingInfo,
        dummy_inputs=Qwen3VLDummyInputsBuilder,
    )(model_class)

  def embed_multimodal(
      self,
      model: Any,
      maxtext_config: Any,
      mesh: jax.sharding.Mesh,
      **processor_outputs: Any,
  ) -> list[jax.Array]:
    """Runs the MaxText vision encoder on vLLM Qwen3-VL processor outputs.

    vLLM calls this once per modality, with either the image outputs (pixel_values, image_grid_thw) or the video
    outputs (pixel_values_videos, video_grid_thw). A video is encoded as one clip; the vision encoder attends
    within each temporal grid step.
    """
    if processor_outputs.get("pixel_values_videos") is not None:
      pixel_values, grid_thw = processor_outputs["pixel_values_videos"], processor_outputs["video_grid_thw"]
    else:
      pixel_values, grid_thw = processor_outputs["pixel_values"], processor_outputs["image_grid_thw"]
    pixel_values = convert_torch_tensor_to_jax(pixel_values, dtype=maxtext_config.dtype)
    grid_thw = normalize_mm_grid_thw(grid_thw)

    embeddings = []
    current_idx = 0
    patch_size = maxtext_config.patch_size_for_vit
    temporal_patch_size = maxtext_config.temporal_patch_size_for_vit
    channels = maxtext_config.num_channels_for_vit

    for grid_t, grid_h, grid_w in grid_thw:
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
      embeddings.append(jnp.concatenate([image_embeddings, *deepstack_features], axis=-1).squeeze(0))
      current_idx += image_size

    return embeddings

  def num_deepstack_layers(self, maxtext_config: Any) -> int:
    """Returns the number of Qwen3-VL deepstack layers."""
    return len(maxtext_config.deepstack_visual_indexes_for_vit)

  def placeholder_token_ids(self, hf_config: Any) -> list[int]:
    """Returns Qwen3-VL image and video placeholder token IDs."""
    return [
        token_id
        for name in ("image_token_id", "video_token_id")
        if (token_id := getattr(hf_config, name, None)) is not None
    ]

  def mrope_input_positions(
      self,
      maxtext_config: Any,
      input_tokens: list[int],
      mm_features: list[Any],
  ) -> tuple[np.ndarray, int]:
    """Returns Qwen3-VL MRoPE positions, shape (3, seq_len), and the position delta of the prompt."""
    image_grid_thw = []
    video_step_grid_thw = []
    for mm_feature in sorted(mm_features, key=lambda f: f.mm_position.offset):
      if mm_feature.data is None:
        raise ValueError("Multimodal feature is missing data (grid_thw) required for Qwen3-VL MRoPE positions.")
      mm_input = mm_feature.data.get_data()
      if mm_input.get("video_grid_thw") is not None:
        # The Qwen3-VL prompt has one timestamped <|vision_start|>...<|vision_end|> block per temporal grid step
        # and positions restart at each block, i.e. one (1, h, w) grid per step.
        grid_t, grid_h, grid_w = (int(dim) for dim in np.asarray(mm_input["video_grid_thw"]).reshape(-1))
        video_step_grid_thw.extend([[1, grid_h, grid_w]] * grid_t)
      if mm_input.get("image_grid_thw") is not None:
        image_grid_thw.append(mm_input["image_grid_thw"].tolist())

    # The same function builds the positions for MaxText training and decode, so vLLM sees identical positions.
    # The video grids carry a leading batch axis so that the step axis is never read as the batch.
    position_ids, position_deltas = processor_qwen3_omni.get_rope_index(
        input_ids=np.asarray(input_tokens, dtype=np.int64)[np.newaxis, :],
        image_grid_thw=np.asarray(image_grid_thw, dtype=np.int64).reshape(-1, 3) if image_grid_thw else None,
        video_grid_thw=np.asarray(video_step_grid_thw, dtype=np.int64)[np.newaxis] if video_step_grid_thw else None,
        second_per_grids=np.ones((1, len(video_step_grid_thw)), dtype=np.float32) if video_step_grid_thw else None,
        spatial_merge_size=maxtext_config.spatial_merge_size_for_vit,
        position_id_per_seconds=maxtext_config.position_id_per_seconds,
        config=maxtext_config,
    )
    # get_rope_index returns (batch, seq_len, 3) and vLLM expects (3, seq_len).
    return position_ids[0].T.astype(np.int32), int(position_deltas[0, 0])


def pad_embeddings_for_deepstack(inputs_embeds: jax.Array, num_deepstack_layers: int) -> jax.Array:
  """Appends zero deepstack columns to token embeddings so they match the modality embedding width."""
  return jnp.pad(inputs_embeds, ((0, 0), (0, num_deepstack_layers * inputs_embeds.shape[-1])))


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
