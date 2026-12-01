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

import functools
import os
from typing import Any, Protocol

from flax import nnx
from flax.core.spmd import logical_axis_rules
import jax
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
    """Runs the MaxText modality encoder on processor output tensors."""

  def placeholder_token_ids(self, hf_config: Any) -> list[int]:
    """Returns token IDs whose embeddings are replaced by modality values."""

  def placeholder_str(self, modality: str, index: int) -> str | None:
    """Returns the text vLLM's chat renderer inserts for the ``index``-th item of ``modality``."""


class Qwen3VLMultimodalHandler:
  """Connects vLLM's Qwen3-VL processor to MaxText's vision encoder."""

  def placeholder_str(self, modality: str, index: int) -> str | None:
    """Qwen3-VL's chat placeholders, as vLLM's ``Qwen3VLForConditionalGeneration.get_placeholder_str`` gives them."""
    del index
    if modality.startswith("image"):
      return "<|vision_start|><|image_pad|><|vision_end|>"
    if modality.startswith("video"):
      return "<|vision_start|><|video_pad|><|vision_end|>"
    raise ValueError("Only image or video modality is supported")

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
    """Runs the MaxText vision encoder on vLLM Qwen3-VL processor outputs."""
    pixel_values = convert_torch_tensor_to_jax(processor_outputs["pixel_values"], dtype=maxtext_config.dtype)
    image_grid_thw = normalize_mm_grid_thw(processor_outputs["image_grid_thw"])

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
        if _JIT_VISION:
          image_embeddings = _encode_jitted(model.vision_encoder, input_images)
        else:
          image_embeddings, _ = model.vision_encoder(input_images=input_images, deterministic=True)
      embeddings.append(image_embeddings.squeeze(0))
      current_idx += image_size

    return embeddings

  def placeholder_token_ids(self, hf_config: Any) -> list[int]:
    """Returns Qwen3-VL image and video placeholder token IDs."""
    return [
        token_id
        for name in ("image_token_id", "video_token_id")
        if (token_id := getattr(hf_config, name, None)) is not None
    ]


# The eager per-image encoder call dispatches the whole ViT op by op (~1-2 s per 256x256 image on v5p), and vLLM only
# reuses encoder outputs through its per-image-hash encoder cache: in an RL loop every rendered frame is new, so this
# dominated rollout time (and looked like "slow prefill"). Jitting the encoder compiles once per image shape (our frames
# all share one shape) and stays valid across in-place weight updates (the jit cache is keyed on the module's graph
# definition and the array shapes, not the array values). MAXTEXT_VLLM_JIT_VISION=0 restores the eager path.
_JIT_VISION = os.environ.get("MAXTEXT_VLLM_JIT_VISION", "1") != "0"


@functools.partial(jax.jit, static_argnums=0)
def _vision_encoder_fn(graphdef, state, input_images):
  encoder = nnx.merge(graphdef, state)
  image_embeddings, _ = encoder(input_images=input_images, deterministic=True)
  return image_embeddings


def _encode_jitted(vision_encoder: nnx.Module, input_images: jax.Array) -> jax.Array:
  graphdef, state = nnx.split(vision_encoder)
  return _vision_encoder_fn(graphdef, state, input_images)


_MULTIMODAL_HANDLERS: tuple[tuple[str, MultimodalHandler], ...] = (("qwen3-vl", Qwen3VLMultimodalHandler()),)


def get_multimodal_handler(model_name: str | None) -> MultimodalHandler | None:
  """Returns the handler for a MaxText model name, or ``None``."""
  if not model_name:
    return None
  for model_prefix, handler in _MULTIMODAL_HANDLERS:
    if model_name.startswith(model_prefix):
      return handler
  return None
