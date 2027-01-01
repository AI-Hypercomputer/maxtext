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
from typing import Any, Protocol

from flax import nnx
from flax.core.spmd import logical_axis_rules
import jax
import jax.numpy as jnp
from jax.sharding import NamedSharding, PartitionSpec
from maxtext.multimodal import processor_qwen3_omni
import numpy as np
from tpu_inference.models.jax.utils.multi_modal_utils import normalize_mm_grid_thw


def _freeze_axis_rules(rules: Any) -> tuple[Any, ...]:
  """Converts nested logical axis rules into a hashable tuple for JAX static_argnums."""
  if isinstance(rules, (list, tuple)):
    return tuple(_freeze_axis_rules(item) for item in rules)
  return rules


def _pixel_values_to_numpy(pixel_values: Any, dtype: Any) -> np.ndarray:
  """Converts CPU torch, NumPy, or JAX pixel patches to a host NumPy array of ``dtype``."""
  target_dtype = np.dtype(jnp.dtype(dtype))
  if hasattr(pixel_values, "detach"):
    tensor = pixel_values.detach().cpu()
    if str(tensor.dtype) == "torch.bfloat16":
      # PyTorch bfloat16 tensors cannot convert directly to NumPy; widening to float32 is exact.
      tensor = tensor.float()
    return np.asarray(tensor.numpy(), dtype=target_dtype)
  return np.asarray(pixel_values, dtype=target_dtype)


# Each distinct (grid_t, grid_h, grid_w) triggers a separate XLA compile (~8 s on TPU v6e), so this JIT is scoped to
# fixed-grid workloads such as default resized multimodal_eval runs. Variable-resolution online serving or
# `--image_resize=0` needs bucketing or tpu-inference's MMEncoderJITManager in a follow-up.
@functools.partial(jax.jit, static_argnums=(0, 3, 4))
def _encode_qwen3_vl_images(
    vision_graphdef: nnx.GraphDef,
    vision_state: nnx.State,
    input_images: jax.Array,
    mesh: jax.sharding.Mesh,
    axis_rules: tuple[Any, ...],
) -> jax.Array:
  """Runs the Qwen3-VL vision encoder on one image and packs deepstack features under a single JIT.

  tpu-inference calls ``nnx.merge`` on every ``run_embed_multimodal`` invocation without JIT,
  so splitting ``model.vision_encoder`` and passing ``vision_graphdef`` into a module-level
  ``jax.jit`` reuses the compiled XLA executable across calls while preserving TP-sharded weights.
  """
  vision_encoder = nnx.merge(vision_graphdef, vision_state)
  with logical_axis_rules(axis_rules):
    image_embeddings, deepstack_features = vision_encoder(input_images=input_images, deterministic=True)
    # vLLM carries one array per image from here to the decoder, so the deepstack features of each layer ride
    # in extra columns next to the token embeddings.
    if deepstack_features:
      combined = jnp.concatenate([image_embeddings, *deepstack_features], axis=-1)
    else:
      combined = image_embeddings
    # Match tpu-inference's replicated embed_sharding so flatten_pad_mm_embeds needs no reshard.
    combined = jax.lax.with_sharding_constraint(combined, NamedSharding(mesh, PartitionSpec()))
    # Squeeze the singleton batch axis inside JIT to return a 2D (num_tokens, cols) array.
    return combined[0]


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
    """Runs the MaxText vision encoder on vLLM Qwen3-VL processor outputs."""
    image_grid_thw = normalize_mm_grid_thw(processor_outputs["image_grid_thw"])
    if not image_grid_thw:
      return []

    pixel_values = _pixel_values_to_numpy(processor_outputs["pixel_values"], dtype=maxtext_config.dtype)
    expected_patches = sum(grid_t * grid_h * grid_w for grid_t, grid_h, grid_w in image_grid_thw)
    if pixel_values.shape[0] != expected_patches:
      raise ValueError(
          f"Expected {expected_patches} image patches for image_grid_thw={image_grid_thw}, "
          f"got pixel_values with {pixel_values.shape[0]} rows."
      )

    vision_graphdef, vision_state = nnx.split(model.vision_encoder)
    axis_rules = _freeze_axis_rules(maxtext_config.logical_axis_rules)
    replicated = NamedSharding(mesh, PartitionSpec())

    embeddings: list[jax.Array] = []
    current_idx = 0
    patch_size = maxtext_config.patch_size_for_vit
    temporal_patch_size = maxtext_config.temporal_patch_size_for_vit
    channels = maxtext_config.num_channels_for_vit

    with jax.set_mesh(mesh):
      for grid_t, grid_h, grid_w in image_grid_thw:
        image_size = grid_t * grid_h * grid_w
        image_np = np.ascontiguousarray(
            pixel_values[current_idx : current_idx + image_size, :].reshape(
                1,
                channels,
                grid_t * temporal_patch_size,
                grid_h * patch_size,
                grid_w * patch_size,
            )
        )
        input_images = jax.make_array_from_process_local_data(replicated, image_np)
        embeddings.append(_encode_qwen3_vl_images(vision_graphdef, vision_state, input_images, mesh, axis_rules))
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
    image_grid_thw: list[tuple[int, int, int]] = []
    for mm_feature in sorted(mm_features, key=lambda f: f.mm_position.offset):
      if mm_feature.data is None:
        raise ValueError("Multimodal feature is missing data (image_grid_thw) required for Qwen3-VL MRoPE positions.")
      mm_input = mm_feature.data.get_data()
      if mm_input.get("video_grid_thw") is not None:
        raise ValueError(f"The vLLM multimodal handler of {maxtext_config.model_name} does not support video inputs.")
      grid = normalize_mm_grid_thw(mm_input.get("image_grid_thw"))
      if not grid:
        raise ValueError("Multimodal feature is missing data (image_grid_thw) required for Qwen3-VL MRoPE positions.")
      image_grid_thw.extend(grid)

    # The same function builds the positions for MaxText training and decode, so vLLM sees identical positions.
    position_ids, position_deltas = processor_qwen3_omni.get_rope_index(
        input_ids=np.asarray(input_tokens, dtype=np.int64)[np.newaxis, :],
        image_grid_thw=np.asarray(image_grid_thw, dtype=np.int64).reshape(-1, 3) if image_grid_thw else None,
        spatial_merge_size=maxtext_config.spatial_merge_size_for_vit,
        position_id_per_seconds=maxtext_config.position_id_per_seconds,
        config=maxtext_config,
    )
    # get_rope_index returns (batch, seq_len, 3) and vLLM expects (3, seq_len).
    return position_ids[0].T.astype(np.int32), int(position_deltas[0, 0])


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


class Qwen3_5MultimodalHandler(Qwen3VLMultimodalHandler):
  """Connects vLLM's Qwen3.5 processor to MaxText's vision encoder.

  Qwen3.5 uses the Qwen3-VL image processor, vision tower layout and MRoPE positions, and has no deepstack
  features. Only the processing info differs, because vLLM checks the type of the Hugging Face config in it.
  """

  def __init__(self, processing_info_name: str):
    """Sets the vLLM processing info class to register.

    Args:
      processing_info_name: Name of a class in ``vllm.model_executor.models.qwen3_5``. The dense and the MoE
        models have different Hugging Face config classes, so each has its own processing info.
    """
    self._processing_info_name = processing_info_name

  def register_processor(self, model_class: type) -> None:
    """Registers vLLM's Qwen3.5 processor for the MaxText wrapper."""
    # These imports are intentionally local. Text-only MaxText users should not
    # need vLLM's multimodal model modules during adapter import.
    from vllm.model_executor.models import qwen3_5  # pylint: disable=import-outside-toplevel
    from vllm.model_executor.models.qwen3_vl import (  # pylint: disable=import-outside-toplevel
        Qwen3VLDummyInputsBuilder,
        Qwen3VLMultiModalProcessor,
    )
    from vllm.multimodal import MULTIMODAL_REGISTRY  # pylint: disable=import-outside-toplevel

    MULTIMODAL_REGISTRY.register_processor(
        Qwen3VLMultiModalProcessor,
        info=getattr(qwen3_5, self._processing_info_name),
        dummy_inputs=Qwen3VLDummyInputsBuilder,
    )(model_class)


# The first matching prefix wins, so the dense qwen3.5-9b is listed before the prefix of the MoE models.
_MULTIMODAL_HANDLERS: tuple[tuple[str, MultimodalHandler], ...] = (
    ("qwen3-vl", Qwen3VLMultimodalHandler()),
    ("qwen3.5-9b", Qwen3_5MultimodalHandler("Qwen3_5ProcessingInfo")),
    ("qwen3.5-", Qwen3_5MultimodalHandler("Qwen3_5MoeProcessingInfo")),
)


def get_multimodal_handler(model_name: str | None) -> MultimodalHandler | None:
  """Returns the handler for a MaxText model name, or ``None``."""
  if not model_name:
    return None
  for model_prefix, handler in _MULTIMODAL_HANDLERS:
    if model_name.startswith(model_prefix):
      return handler
  return None
