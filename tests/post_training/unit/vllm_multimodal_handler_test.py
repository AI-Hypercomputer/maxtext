# Copyright 2026 Google LLC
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

"""Unit tests for the Qwen3-VL, Qwen3.5 and Gemma 4 handlers of the MaxText vLLM adapter."""

import os
import types
import unittest
from unittest import mock

import pytest

pytest.importorskip("vllm")
pytest.importorskip("tpu_inference")

pytestmark = pytest.mark.post_training

from flax import nnx
from flax.core.spmd import logical_axis_rules
import jax
from jax import numpy as jnp
from jax.sharding import Mesh, NamedSharding
import numpy as np
import torch
from maxtext.configs import pyconfig
from maxtext.integration.vllm import maxtext_vllm_adapter
from maxtext.integration.vllm.maxtext_vllm_adapter import adapter
from maxtext.integration.vllm.maxtext_vllm_adapter import multimodal
from maxtext.layers import encoders
from maxtext.layers import nnx_decoders
from maxtext.multimodal import processor as mm_processor
from maxtext.multimodal import processor_gemma4
from maxtext.multimodal import processor_qwen3_omni
from maxtext.utils.globals import MAXTEXT_CONFIGS_DIR
from transformers import Gemma4Config
from vllm.multimodal.processing import InputProcessingContext
from vllm.model_executor.models.qwen3_5 import Qwen3_5Config, Qwen3_5MoeConfig

_TEXT_TOKEN = 100  # Any id that is not a Qwen special token.


def _config():
  return types.SimpleNamespace(
      model_name="qwen3-vl-2b",
      spatial_merge_size_for_vit=2,
      position_id_per_seconds=25,
      deepstack_visual_indexes_for_vit=[5, 11, 17],
  )


class _FakeMultiModalFeature:
  """Stands in for a vLLM multimodal feature: `data.get_data()` returns the processor outputs of one item."""

  def __init__(self, processor_outputs, offset: int = 0):
    self.data = None if processor_outputs is None else types.SimpleNamespace(get_data=lambda: processor_outputs)
    self.mm_position = types.SimpleNamespace(offset=offset)


def _prompt_with_one_image(config):
  """Two text tokens, one image of 2x2 merged patches between its start and end tokens, one text token."""
  tokens = processor_qwen3_omni.QwenTokens(config)
  return [_TEXT_TOKEN, _TEXT_TOKEN, tokens.vision_start] + [tokens.image_pad] * 4 + [tokens.vision_end, _TEXT_TOKEN]


# The image is 4x4 patches before the 2x2 merge. Text and the start token count up to 2. The four image tokens
# share temporal position 3 and span rows 3..4 and columns 3..4. The end token follows the largest position.
_EXPECTED_IMAGE_POSITIONS = np.array(
    [
        [0, 1, 2, 3, 3, 3, 3, 5, 6],  # temporal
        [0, 1, 2, 3, 3, 4, 4, 5, 6],  # height
        [0, 1, 2, 3, 4, 3, 4, 5, 6],  # width
    ],
    dtype=np.int32,
)
_IMAGE_FEATURE = {"image_grid_thw": np.array([1, 4, 4])}


class MropeInputPositionsTest(unittest.TestCase):
  """MRoPE positions that the adapter hands to vLLM."""

  def test_image_tokens_get_grid_positions(self):
    config = _config()
    positions, delta = multimodal.Qwen3VLMultimodalHandler().mrope_input_positions(
        config, _prompt_with_one_image(config), [_FakeMultiModalFeature(_IMAGE_FEATURE)]
    )
    np.testing.assert_array_equal(positions, _EXPECTED_IMAGE_POSITIONS)
    self.assertEqual(positions.dtype, np.int32)
    # The largest position is 6 and the prompt has 9 tokens.
    self.assertEqual(delta, -2)

  def test_adapter_uses_the_handler_for_a_prompt_with_an_image(self):
    config = _config()
    model = types.SimpleNamespace(multimodal_handler=multimodal.Qwen3VLMultimodalHandler(), maxtext_config=config)
    positions, delta = adapter.MaxTextForCausalLM.get_mrope_input_positions(
        model, _prompt_with_one_image(config), [_FakeMultiModalFeature(_IMAGE_FEATURE)]
    )
    np.testing.assert_array_equal(positions, _EXPECTED_IMAGE_POSITIONS)
    self.assertEqual(delta, -2)

  def test_text_only_prompt_keeps_sequential_positions(self):
    model = types.SimpleNamespace(multimodal_handler=multimodal.Qwen3VLMultimodalHandler(), maxtext_config=_config())
    for mm_features in (None, []):
      positions, delta = adapter.MaxTextForCausalLM.get_mrope_input_positions(model, [_TEXT_TOKEN] * 5, mm_features)
      np.testing.assert_array_equal(positions, np.tile(np.arange(5, dtype=np.int32), (3, 1)))
      self.assertEqual(delta, 0)

  def test_video_input_is_rejected(self):
    config = _config()
    video = _FakeMultiModalFeature({"video_grid_thw": np.array([2, 4, 4])})
    with self.assertRaisesRegex(ValueError, "does not support video inputs"):
      multimodal.Qwen3VLMultimodalHandler().mrope_input_positions(config, _prompt_with_one_image(config), [video])

  def test_unsorted_multi_image_features_are_ordered_by_offset(self):
    config = _config()
    tokens = processor_qwen3_omni.QwenTokens(config)
    # Image 1 (4x4 patches -> 4 image_pad tokens) starts at offset 2;
    # Image 2 (4x6 patches -> 6 image_pad tokens) starts at offset 9.
    prompt = (
        [_TEXT_TOKEN, tokens.vision_start]
        + [tokens.image_pad] * 4
        + [tokens.vision_end, _TEXT_TOKEN, tokens.vision_start]
        + [tokens.image_pad] * 6
        + [tokens.vision_end, _TEXT_TOKEN]
    )
    feature_first = _FakeMultiModalFeature({"image_grid_thw": np.array([1, 4, 4])}, offset=2)
    feature_second = _FakeMultiModalFeature({"image_grid_thw": np.array([1, 4, 6])}, offset=9)

    expected_pos, expected_delta_arr = processor_qwen3_omni.get_rope_index(
        input_ids=np.asarray(prompt, dtype=np.int64)[np.newaxis, :],
        image_grid_thw=np.array([[1, 4, 4], [1, 4, 6]], dtype=np.int64),
        spatial_merge_size=config.spatial_merge_size_for_vit,
        position_id_per_seconds=config.position_id_per_seconds,
        config=config,
    )
    expected_positions = expected_pos[0].T.astype(np.int32)
    expected_delta = int(expected_delta_arr[0, 0])

    handler = multimodal.Qwen3VLMultimodalHandler()
    canonical_positions, canonical_delta = handler.mrope_input_positions(config, prompt, [feature_first, feature_second])
    reversed_positions, reversed_delta = handler.mrope_input_positions(config, prompt, [feature_second, feature_first])
    np.testing.assert_array_equal(canonical_positions, expected_positions)
    self.assertEqual(canonical_delta, expected_delta)
    np.testing.assert_array_equal(reversed_positions, expected_positions)
    self.assertEqual(reversed_delta, expected_delta)

  def test_missing_feature_data_raises_value_error(self):
    config = _config()
    with self.assertRaisesRegex(ValueError, "missing.*data|image_grid_thw"):
      multimodal.Qwen3VLMultimodalHandler().mrope_input_positions(
          config, _prompt_with_one_image(config), [_FakeMultiModalFeature(None)]
      )

  def test_missing_image_grid_thw_raises_value_error(self):
    config = _config()
    handler = multimodal.Qwen3VLMultimodalHandler()
    for processor_outputs in ({}, {"image_grid_thw": None}):
      with self.subTest(processor_outputs=processor_outputs):
        with self.assertRaisesRegex(ValueError, "image_grid_thw"):
          handler.mrope_input_positions(
              config, _prompt_with_one_image(config), [_FakeMultiModalFeature(processor_outputs)]
          )

  def test_list_and_multi_tile_image_grid_thw_are_normalized(self):
    config = _config()
    handler = multimodal.Qwen3VLMultimodalHandler()

    # Case 1: plain Python list instead of numpy array.
    positions, delta = handler.mrope_input_positions(
        config, _prompt_with_one_image(config), [_FakeMultiModalFeature({"image_grid_thw": [1, 4, 4]})]
    )
    np.testing.assert_array_equal(positions, _EXPECTED_IMAGE_POSITIONS)
    self.assertEqual(positions.dtype, np.int32)
    self.assertEqual(delta, -2)

    # Case 2: inhomogeneous multi-tile 2D array + 1D list across 3 images.
    tokens = processor_qwen3_omni.QwenTokens(config)
    prompt = (
        [_TEXT_TOKEN, tokens.vision_start]
        + [tokens.image_pad] * 4
        + [tokens.vision_end, _TEXT_TOKEN, tokens.vision_start]
        + [tokens.image_pad] * 6
        + [tokens.vision_end, _TEXT_TOKEN, tokens.vision_start]
        + [tokens.image_pad] * 4
        + [tokens.vision_end, _TEXT_TOKEN]
    )
    expected_pos, expected_delta_arr = processor_qwen3_omni.get_rope_index(
        input_ids=np.asarray(prompt, dtype=np.int64)[np.newaxis, :],
        image_grid_thw=np.array([[1, 4, 4], [1, 4, 6], [1, 4, 4]], dtype=np.int64),
        spatial_merge_size=config.spatial_merge_size_for_vit,
        position_id_per_seconds=config.position_id_per_seconds,
        config=config,
    )
    features = [
        _FakeMultiModalFeature({"image_grid_thw": np.array([[1, 4, 4], [1, 4, 6]])}, offset=2),
        _FakeMultiModalFeature({"image_grid_thw": [1, 4, 4]}, offset=18),
    ]
    positions, delta = handler.mrope_input_positions(config, prompt, features)
    np.testing.assert_array_equal(positions, expected_pos[0].T.astype(np.int32))
    self.assertEqual(delta, int(expected_delta_arr[0, 0]))


class DeepstackEmbeddingsTest(unittest.TestCase):
  """Deepstack features travel through vLLM as extra columns next to the token embeddings."""

  def test_number_of_deepstack_layers_comes_from_the_config(self):
    self.assertEqual(multimodal.Qwen3VLMultimodalHandler().num_deepstack_layers(_config()), 3)

  def test_split_recovers_token_embeddings_features_and_mask(self):
    emb_dim, num_layers = 4, 3
    text_embeds = jnp.arange(1, 1 + 2 * emb_dim, dtype=jnp.float32).reshape(2, emb_dim)
    image_embeds = jnp.arange(101, 101 + 3 * emb_dim, dtype=jnp.float32).reshape(3, emb_dim)
    deepstack = [
        jnp.arange(1000 * (layer + 1), 1000 * (layer + 1) + 3 * emb_dim, dtype=jnp.float32).reshape(3, emb_dim)
        for layer in range(num_layers)
    ]

    padded_text = multimodal.pad_embeddings_for_deepstack(text_embeds, num_layers)
    self.assertEqual(padded_text.shape, (2, emb_dim * (1 + num_layers)))
    merged = jnp.concatenate([padded_text, jnp.concatenate([image_embeds, *deepstack], axis=-1)], axis=0)

    token_embeds, features, has_deepstack = multimodal.split_deepstack_embeddings(merged, num_layers)

    np.testing.assert_array_equal(token_embeds, jnp.concatenate([text_embeds, image_embeds], axis=0))
    self.assertEqual(len(features), num_layers)
    for layer in range(num_layers):
      # The two text tokens carry zeros and the three image tokens carry the features of this layer.
      np.testing.assert_array_equal(features[layer][:2], np.zeros((2, emb_dim), dtype=np.float32))
      np.testing.assert_array_equal(features[layer][2:], deepstack[layer])
    np.testing.assert_array_equal(has_deepstack, np.array([False, False, True, True, True]))

  def test_embed_multimodal_packs_deepstack_columns_after_image_embeddings(self):
    class _StubVisionEncoder(nnx.Module):

      def __call__(self, input_images, deterministic=True):
        del deterministic
        # input_images shape: (1, 3, 1, 4, 4) -> 48 values -> (1, 4, 4) embeddings
        base = input_images.reshape(1, 4, 12)[:, :, :4]
        return base, [base + 10.0, base + 20.0]

    handler = multimodal.Qwen3VLMultimodalHandler()
    model = types.SimpleNamespace(vision_encoder=_StubVisionEncoder())
    mesh = Mesh(np.array(jax.devices()), ("data",))
    maxtext_config = types.SimpleNamespace(
        patch_size_for_vit=2,
        temporal_patch_size_for_vit=1,
        num_channels_for_vit=3,
        logical_axis_rules=(),
        dtype="float32",
        deepstack_visual_indexes_for_vit=(0, 1),
    )
    pixel_values = torch.arange(4 * 12, dtype=torch.float32).reshape(4, 12)
    image_grid_thw = np.array([[1, 2, 2]], dtype=np.int32)

    embeddings = handler.embed_multimodal(
        model, maxtext_config, mesh, pixel_values=pixel_values, image_grid_thw=image_grid_thw
    )

    base = jnp.asarray(pixel_values.numpy()).reshape(1, 3, 1, 4, 4).reshape(4, 12)[:, :4]
    expected_ds0 = base + 10.0
    expected_ds1 = base + 20.0
    self.assertEqual(len(embeddings), 1)
    self.assertEqual(embeddings[0].shape, (4, 12))
    np.testing.assert_allclose(embeddings[0][:, :4], base)
    np.testing.assert_allclose(embeddings[0][:, 4:8], expected_ds0)
    np.testing.assert_allclose(embeddings[0][:, 8:12], expected_ds1)

    token_embeddings, deepstack_features, mask = multimodal.split_deepstack_embeddings(
        embeddings[0], num_deepstack_layers=2
    )
    np.testing.assert_allclose(token_embeddings, base)
    self.assertEqual(len(deepstack_features), 2)
    np.testing.assert_allclose(deepstack_features[0], expected_ds0)
    np.testing.assert_allclose(deepstack_features[1], expected_ds1)
    self.assertTrue(np.all(mask))

  def test_embed_multimodal_handles_none_deepstack_features(self):
    class _StubVisionEncoder(nnx.Module):

      def __call__(self, input_images, deterministic=True):
        del deterministic
        return input_images.reshape(1, 4, 12)[:, :, :4], None

    handler = multimodal.Qwen3VLMultimodalHandler()
    model = types.SimpleNamespace(vision_encoder=_StubVisionEncoder())
    mesh = Mesh(np.array(jax.devices()), ("data",))
    maxtext_config = types.SimpleNamespace(
        patch_size_for_vit=2,
        temporal_patch_size_for_vit=1,
        num_channels_for_vit=3,
        logical_axis_rules=(),
        dtype="float32",
        deepstack_visual_indexes_for_vit=(),
    )
    pixel_values = torch.arange(4 * 12, dtype=torch.float32).reshape(4, 12)
    image_grid_thw = np.array([[1, 2, 2]], dtype=np.int32)

    embeddings = handler.embed_multimodal(
        model, maxtext_config, mesh, pixel_values=pixel_values, image_grid_thw=image_grid_thw
    )

    expected = jnp.asarray(pixel_values.numpy()).reshape(1, 3, 1, 4, 4).reshape(4, 12)[:, :4]
    self.assertEqual(len(embeddings), 1)
    self.assertEqual(embeddings[0].shape, (4, 4))
    np.testing.assert_allclose(embeddings[0], expected)

  def test_pad_embeddings_for_deepstack_supports_batched_inputs(self):
    inputs_embeds = jnp.ones((2, 3, 4), dtype=jnp.float32)

    padded = multimodal.pad_embeddings_for_deepstack(inputs_embeds, num_deepstack_layers=2)

    self.assertEqual(padded.shape, (2, 3, 12))
    np.testing.assert_array_equal(padded[..., :4], np.ones((2, 3, 4), dtype=np.float32))
    np.testing.assert_array_equal(padded[..., 4:], np.zeros((2, 3, 8), dtype=np.float32))


def _adapter_around(
    model: nnx.Module,
    num_deepstack_layers: int,
    emb_dim: int = 4,
    *,
    image_block_attention: bool = False,
    placeholder_token_ids: list[int] | None = None,
) -> adapter.MaxTextForCausalLM:
  """Builds a MaxTextForCausalLM around a stub model without loading a checkpoint, as vllm_decode_test does."""
  wrapper = object.__new__(adapter.MaxTextForCausalLM)
  object.__setattr__(wrapper, "model", model)
  object.__setattr__(wrapper, "mesh", Mesh(np.array(jax.devices()), ("data",)))
  object.__setattr__(
      wrapper,
      "maxtext_config",
      types.SimpleNamespace(dtype=jnp.float32, logical_axis_rules=(), emb_dim=emb_dim),
  )
  object.__setattr__(wrapper, "model_mode", "autoregressive")
  object.__setattr__(wrapper, "num_deepstack_layers", num_deepstack_layers)
  object.__setattr__(wrapper, "image_block_attention", image_block_attention)
  if placeholder_token_ids is not None:
    handler = types.SimpleNamespace(placeholder_token_ids=lambda _hf_config: placeholder_token_ids)
    object.__setattr__(wrapper, "multimodal_handler", handler)
    object.__setattr__(wrapper, "cfg", types.SimpleNamespace(hf_config=types.SimpleNamespace()))
  return wrapper


def _stub_decoder(embedding_table: jax.Array, recorded: dict) -> nnx.Module:
  """Returns a decoder stub that embeds tokens with `embedding_table` and records the keyword arguments it gets."""

  class _StubDecoder(nnx.Module):

    def token_embedder(self, input_ids):
      return embedding_table[input_ids]

    def __call__(self, decoder_input_tokens, **kwargs):
      recorded.update(kwargs)
      hidden = jnp.zeros((decoder_input_tokens.shape[0], 1, embedding_table.shape[-1]), dtype=jnp.float32)
      return hidden, kwargs["kv_caches"]

  return _StubDecoder()


class AdapterDeepstackTest(unittest.TestCase):
  """MaxTextForCausalLM moves deepstack features between vLLM's packed rows and the decoder's [N, 1, E] layout."""

  EMB_DIM = 4
  NUM_LAYERS = 2

  def test_embed_input_ids_pads_text_rows_with_zero_deepstack_columns(self):
    table = jnp.arange(1, 1 + 10 * self.EMB_DIM, dtype=jnp.float32).reshape(10, self.EMB_DIM)
    wrapper = _adapter_around(_stub_decoder(table, {}), self.NUM_LAYERS, emb_dim=self.EMB_DIM)
    input_ids = jnp.array([3, 5, 2], dtype=jnp.int32)

    embeds = wrapper.embed_input_ids(input_ids)

    # Text rows must be as wide as the packed image rows of embed_multimodal, so that vLLM can merge the two.
    self.assertEqual(embeds.shape, (3, self.EMB_DIM * (1 + self.NUM_LAYERS)))
    np.testing.assert_array_equal(embeds[:, : self.EMB_DIM], table[input_ids])
    np.testing.assert_array_equal(embeds[:, self.EMB_DIM :], np.zeros((3, self.EMB_DIM * self.NUM_LAYERS)))

  def test_call_hands_token_embeddings_deepstack_features_and_mask_to_the_decoder(self):
    num_tokens, emb_dim = 5, self.EMB_DIM
    is_image_row = np.array([False, False, True, True, False])
    # Packed rows as vLLM passes them: token embeddings, then one block of deepstack features per layer. Text rows
    # carry zeros in the deepstack blocks.
    packed = np.arange(1, 1 + num_tokens * emb_dim * (1 + self.NUM_LAYERS), dtype=np.float32).reshape(num_tokens, -1)
    packed[~is_image_row, emb_dim:] = 0
    recorded = {}
    wrapper = _adapter_around(_stub_decoder(jnp.zeros((10, emb_dim)), recorded), self.NUM_LAYERS, emb_dim=emb_dim)

    wrapper(
        [jnp.zeros((2, 4), dtype=jnp.float32)],
        None,
        types.SimpleNamespace(input_positions=jnp.arange(num_tokens, dtype=jnp.int32)),
        inputs_embeds=jnp.asarray(packed),
    )

    np.testing.assert_array_equal(recorded["decoder_input_embeddings"], packed[:, None, :emb_dim])
    self.assertIn("deepstack_visual_embeds", recorded)
    self.assertEqual(len(recorded["deepstack_visual_embeds"]), self.NUM_LAYERS)
    for layer, features in enumerate(recorded["deepstack_visual_embeds"]):
      start = emb_dim * (1 + layer)
      np.testing.assert_array_equal(features, packed[:, None, start : start + emb_dim])
    np.testing.assert_array_equal(recorded["deepstack_visual_mask"], is_image_row[:, None])

  def test_call_passes_unpacked_inputs_embeds_through_when_deepstack_enabled(self):
    num_tokens, emb_dim = 4, self.EMB_DIM
    unpacked = np.arange(1, 1 + num_tokens * emb_dim, dtype=np.float32).reshape(num_tokens, emb_dim)
    recorded = {}
    wrapper = _adapter_around(_stub_decoder(jnp.zeros((10, emb_dim)), recorded), self.NUM_LAYERS, emb_dim=emb_dim)

    wrapper(
        [jnp.zeros((2, 4), dtype=jnp.float32)],
        None,
        types.SimpleNamespace(input_positions=jnp.arange(num_tokens, dtype=jnp.int32)),
        inputs_embeds=jnp.asarray(unpacked),
    )

    np.testing.assert_array_equal(recorded["decoder_input_embeddings"], unpacked[:, None, :])
    self.assertNotIn("deepstack_visual_embeds", recorded)
    self.assertNotIn("deepstack_visual_mask", recorded)

  def test_call_rejects_unexpected_inputs_embeds_width(self):
    num_tokens, emb_dim = 4, self.EMB_DIM
    recorded = {}
    wrapper = _adapter_around(_stub_decoder(jnp.zeros((10, emb_dim)), recorded), self.NUM_LAYERS, emb_dim=emb_dim)

    with self.assertRaisesRegex(ValueError, "inputs_embeds"):
      wrapper(
          [jnp.zeros((2, 4), dtype=jnp.float32)],
          None,
          types.SimpleNamespace(input_positions=jnp.arange(num_tokens, dtype=jnp.int32)),
          inputs_embeds=jnp.zeros((num_tokens, emb_dim * 2), dtype=jnp.float32),
      )


class AdapterImageBlockAttentionTest(unittest.TestCase):
  """MaxTextForCausalLM carries the Gemma 4 image token mask alongside inputs_embeds."""

  EMB_DIM = 4
  IMAGE_TOKEN_ID = 7

  def test_embed_input_ids_appends_image_token_mask_column(self):
    table = jnp.arange(1, 1 + 10 * self.EMB_DIM, dtype=jnp.float32).reshape(10, self.EMB_DIM)
    wrapper = _adapter_around(
        _stub_decoder(table, {}),
        num_deepstack_layers=0,
        emb_dim=self.EMB_DIM,
        image_block_attention=True,
        placeholder_token_ids=[self.IMAGE_TOKEN_ID],
    )
    input_ids = jnp.array([3, self.IMAGE_TOKEN_ID, self.IMAGE_TOKEN_ID, 5], dtype=jnp.int32)

    embeds = wrapper.embed_input_ids(input_ids)

    self.assertEqual(embeds.shape, (4, self.EMB_DIM + 1))
    np.testing.assert_array_equal(embeds[:, : self.EMB_DIM], table[input_ids])
    np.testing.assert_array_equal(embeds[:, -1], np.array([0.0, 1.0, 1.0, 0.0], dtype=np.float32))

  def test_call_strips_image_mask_column_and_forwards_bidirectional_mask(self):
    num_tokens, emb_dim = 5, self.EMB_DIM
    is_image_row = np.array([False, True, True, False, True])
    token_embeds = np.arange(1, 1 + num_tokens * emb_dim, dtype=np.float32).reshape(num_tokens, emb_dim)
    packed = np.concatenate([token_embeds, is_image_row[:, None].astype(np.float32)], axis=-1)
    recorded = {}
    wrapper = _adapter_around(
        _stub_decoder(jnp.zeros((10, emb_dim)), recorded),
        num_deepstack_layers=0,
        emb_dim=emb_dim,
        image_block_attention=True,
    )

    wrapper(
        [jnp.zeros((2, 4), dtype=jnp.float32)],
        None,
        types.SimpleNamespace(input_positions=jnp.arange(num_tokens, dtype=jnp.int32)),
        inputs_embeds=jnp.asarray(packed),
    )

    np.testing.assert_array_equal(recorded["decoder_input_embeddings"], token_embeds[:, None, :])
    np.testing.assert_array_equal(recorded["deepstack_visual_mask"], is_image_row[:, None])

  def test_call_passes_unpacked_inputs_embeds_through_when_image_block_attention_enabled(self):
    num_tokens, emb_dim = 4, self.EMB_DIM
    unpacked = np.arange(1, 1 + num_tokens * emb_dim, dtype=np.float32).reshape(num_tokens, emb_dim)
    recorded = {}
    wrapper = _adapter_around(
        _stub_decoder(jnp.zeros((10, emb_dim)), recorded),
        num_deepstack_layers=0,
        emb_dim=emb_dim,
        image_block_attention=True,
    )

    wrapper(
        [jnp.zeros((2, 4), dtype=jnp.float32)],
        None,
        types.SimpleNamespace(input_positions=jnp.arange(num_tokens, dtype=jnp.int32)),
        inputs_embeds=jnp.asarray(unpacked),
    )

    np.testing.assert_array_equal(recorded["decoder_input_embeddings"], unpacked[:, None, :])
    self.assertNotIn("deepstack_visual_mask", recorded)

  def test_call_rejects_unexpected_inputs_embeds_width_with_image_block_attention(self):
    num_tokens, emb_dim = 4, self.EMB_DIM
    wrapper = _adapter_around(
        _stub_decoder(jnp.zeros((10, emb_dim)), {}),
        num_deepstack_layers=0,
        emb_dim=emb_dim,
        image_block_attention=True,
    )

    with self.assertRaisesRegex(ValueError, "inputs_embeds"):
      wrapper(
          [jnp.zeros((2, 4), dtype=jnp.float32)],
          None,
          types.SimpleNamespace(input_positions=jnp.arange(num_tokens, dtype=jnp.int32)),
          inputs_embeds=jnp.zeros((num_tokens, emb_dim + 2), dtype=jnp.float32),
      )

  def test_deepstack_process_adds_features_only_on_image_rows_in_the_vllm_layout(self):
    num_tokens, emb_dim = 5, self.EMB_DIM
    is_image_row = jnp.array([False, False, True, True, False])
    hidden = jnp.ones((num_tokens, 1, emb_dim), dtype=jnp.float32)
    features = jnp.arange(1, 1 + num_tokens * emb_dim, dtype=jnp.float32).reshape(num_tokens, 1, emb_dim)

    # The decoder sees vLLM's flattened tokens as a batch of num_tokens sequences of length 1.
    updated = nnx_decoders.deepstack_process(hidden, is_image_row[:, None], features)

    np.testing.assert_array_equal(updated, jnp.where(is_image_row[:, None, None], hidden + features, hidden))


class _TraceCounter:
  """Identity-hashed counter so NNX GraphDef stays hashable across nnx.merge calls."""

  def __init__(self):
    self.count = 0


class _VisionModelContainer(nnx.Module):
  """Minimal wrapper mirroring MaxTextForCausalLM.model holding a vision_encoder."""

  def __init__(self, vision_encoder: nnx.Module):
    self.vision_encoder = vision_encoder


class _TracingVisionEncoder(nnx.Module):
  """Deterministic vision encoder that counts JAX traces (not cached executions)."""

  def __init__(
      self,
      counter: _TraceCounter,
      emb_dim: int = 8,
      num_deepstack_layers: int = 2,
      return_none_deepstack: bool = False,
  ):
    self.counter = counter
    self.emb_dim = emb_dim
    self.num_deepstack_layers = num_deepstack_layers
    self.return_none_deepstack = return_none_deepstack
    self.scale = nnx.Param(jnp.arange(1, emb_dim + 1, dtype=jnp.float32) * 0.25)

  def __call__(self, input_images: jax.Array, deterministic: bool = True):
    del deterministic
    self.counter.count += 1
    batch_size, _, temporal, height, width = input_images.shape
    num_tokens = (temporal // 2) * (height // 32) * (width // 32)
    token_means = input_images.reshape(batch_size, num_tokens, -1).astype(jnp.float32).mean(axis=-1, keepdims=True)
    image_embeddings = token_means * self.scale[...]
    if self.return_none_deepstack:
      return image_embeddings, None
    deepstack_features = [image_embeddings * float(layer + 2) for layer in range(self.num_deepstack_layers)]
    return image_embeddings, deepstack_features


def _tiny_vit_config(dtype=jnp.float32):
  return types.SimpleNamespace(
      dtype=dtype,
      patch_size_for_vit=16,
      temporal_patch_size_for_vit=2,
      num_channels_for_vit=3,
      logical_axis_rules=[["embed", []]],
  )


def _vllm_mesh() -> Mesh:
  return Mesh(
      np.array(jax.devices()).reshape((1, 1, -1, 1, 1, 1, 1)),
      ("data", "attn_dp", "model", "expert", "attn_dp_expert", "dcp", "pcp"),
  )


def _build_reduced_qwen3_vl_vision_encoder(
    mesh: Mesh, model_name: str = "qwen3-vl-2b", deepstack_visual_indexes: str = "[1]"
):
  """Initializes a small real Qwen3-VL or Qwen3.5 VisionEncoder sharded on the vLLM mesh."""
  vllm_config_path = os.path.join(MAXTEXT_CONFIGS_DIR, "inference", "vllm.yml")
  config = pyconfig.initialize(
      [
          "",
          vllm_config_path,
          f"model_name={model_name}",
          "override_model_config=true",
          "skip_jax_distributed_system=true",
          "use_multimodal=true",
          "attention_for_vit=dot_product",
          "num_hidden_layers_for_vit=2",
          "hidden_size_for_vit=32",
          "intermediate_size_for_vit=64",
          "num_attention_heads_for_vit=4",
          "out_hidden_size_for_vit=32",
          "num_position_embeddings_for_vit=16",
          f"deepstack_visual_indexes_for_vit={deepstack_visual_indexes}",
          "dtype=float32",
          "weight_dtype=float32",
          "log_config=false",
      ]
  )
  return config, _init_vision_encoder(config, mesh)


def _build_reduced_gemma4_vision_encoder(mesh: Mesh):
  """Initializes a small real Gemma 4 VisionEncoder sharded on the vLLM mesh.

  An image of image_size_for_vit has 6x9 patches, which the 3x3 pooling turns into 6 tokens.
  """
  vllm_config_path = os.path.join(MAXTEXT_CONFIGS_DIR, "inference", "vllm.yml")
  config = pyconfig.initialize(
      [
          "",
          vllm_config_path,
          "model_name=gemma4-26b",
          "override_model_config=true",
          "skip_jax_distributed_system=true",
          "use_multimodal=true",
          "attention=dot_product",
          "image_size_for_vit=[96,144]",
          "vision_output_length=6",
          "num_hidden_layers_for_vit=2",
          "hidden_size_for_vit=32",
          "intermediate_size_for_vit=64",
          "num_attention_heads_for_vit=4",
          "num_position_embeddings_for_vit=16",
          "base_emb_dim=32",
          "dtype=float32",
          "weight_dtype=float32",
          "log_config=false",
      ]
  )
  return config, _init_vision_encoder(config, mesh)


def _init_vision_encoder(config, mesh: Mesh):
  """Initializes the VisionEncoder of a config with its weights sharded on the mesh."""

  def _create():
    return encoders.VisionEncoder(config, mesh=mesh, rngs=nnx.Rngs(0))

  with jax.set_mesh(mesh), logical_axis_rules(config.logical_axis_rules):
    abstract = nnx.eval_shape(_create)
    graphdef, abstract_state = nnx.split(abstract)
    partition_specs = nnx.get_partition_spec(abstract_state)
    state_shardings = jax.tree.map(lambda spec: NamedSharding(mesh, spec), partition_specs)

    @jax.jit(out_shardings=state_shardings)
    def _init_state():
      _, state = nnx.split(_create())
      return state

    return nnx.merge(graphdef, _init_state())


class EmbedMultimodalJitTest(unittest.TestCase):
  """JIT caching, numerical parity, sharding, and input handling for Qwen3VLMultimodalHandler."""

  def setUp(self):
    super().setUp()
    multimodal._encode_qwen3_vl_images.clear_cache()  # pylint: disable=protected-access
    self.addCleanup(multimodal._encode_qwen3_vl_images.clear_cache)  # pylint: disable=protected-access

  def test_embed_multimodal_matches_eager_and_reuses_jit_across_nnx_merge(self):
    mesh = _vllm_mesh()
    config, vision_encoder = _build_reduced_qwen3_vl_vision_encoder(mesh)
    container = _VisionModelContainer(vision_encoder)
    outer_graphdef, outer_state = nnx.split(container)

    if len(jax.devices()) > 1:

      def _has_model_axis(spec) -> bool:
        return any(axis == "model" or (isinstance(axis, tuple) and "model" in axis) for axis in spec)

      has_model_sharded_leaf = any(
          _has_model_axis(getattr(leaf.sharding, "spec", ()))
          for leaf in jax.tree_util.tree_leaves(outer_state)
          if isinstance(leaf, jax.Array)
      )
      self.assertTrue(has_model_sharded_leaf, "Expected TP-sharded ViT attention weights across 'model' mesh axis.")

    patch_dim = config.num_channels_for_vit * config.temporal_patch_size_for_vit * config.patch_size_for_vit**2
    rng = np.random.default_rng(0)
    grid = np.array([[1, 4, 4], [1, 4, 4]], dtype=np.int64)
    batch1 = rng.standard_normal((32, patch_dim)).astype(np.float32)
    batch2 = rng.standard_normal((32, patch_dim)).astype(np.float32)

    def _eager_ref(pixel_batch: np.ndarray) -> list[jax.Array]:
      refs = []
      for i in range(2):
        img = jnp.asarray(pixel_batch[i * 16 : (i + 1) * 16].reshape((1, 3, 2, 64, 64)), dtype=config.dtype)
        with jax.set_mesh(mesh), logical_axis_rules(config.logical_axis_rules):
          emb, deep = vision_encoder(input_images=img, deterministic=True)
        refs.append(jnp.concatenate([emb, *deep], axis=-1).squeeze(0))
      return refs

    ref1 = _eager_ref(batch1)
    ref2 = _eager_ref(batch2)

    handler = multimodal.Qwen3VLMultimodalHandler()
    cache_before = multimodal._encode_qwen3_vl_images._cache_size()  # pylint: disable=protected-access

    out1 = handler.embed_multimodal(
        nnx.merge(outer_graphdef, outer_state),
        config,
        mesh,
        pixel_values=torch.from_numpy(batch1),
        image_grid_thw=torch.from_numpy(grid),
    )
    cache_after_first = multimodal._encode_qwen3_vl_images._cache_size()  # pylint: disable=protected-access

    out2 = handler.embed_multimodal(
        nnx.merge(outer_graphdef, outer_state),
        config,
        mesh,
        pixel_values=torch.from_numpy(batch2),
        image_grid_thw=torch.from_numpy(grid),
    )
    cache_after_second = multimodal._encode_qwen3_vl_images._cache_size()  # pylint: disable=protected-access

    self.assertEqual(cache_after_first - cache_before, 1)
    self.assertEqual(cache_after_second - cache_after_first, 0)

    for outputs, refs in ((out1, ref1), (out2, ref2)):
      self.assertEqual(len(outputs), 2)
      for actual, expected in zip(outputs, refs, strict=True):
        self.assertEqual(actual.shape, (4, 64))
        self.assertTrue(actual.sharding.is_fully_replicated)
        np.testing.assert_allclose(np.asarray(actual), np.asarray(expected), rtol=1e-5, atol=1e-5)

  def test_embed_multimodal_without_deepstack_layers(self):
    mesh = _vllm_mesh()
    config = _tiny_vit_config()
    handler = multimodal.Qwen3VLMultimodalHandler()
    patch_dim = 3 * 2 * 16 * 16
    pixels = np.linspace(-1.0, 1.0, 16 * patch_dim, dtype=np.float32).reshape((16, patch_dim))
    grid = np.array([[1, 4, 4]], dtype=np.int64)

    for return_none in (False, True):
      encoder = _TracingVisionEncoder(
          _TraceCounter(), emb_dim=8, num_deepstack_layers=0, return_none_deepstack=return_none
      )
      model = _VisionModelContainer(encoder)
      expected, _ = encoder(jnp.asarray(pixels.reshape((1, 3, 2, 64, 64))), deterministic=True)
      outputs = handler.embed_multimodal(model, config, mesh, pixel_values=pixels, image_grid_thw=grid)
      self.assertEqual(len(outputs), 1)
      self.assertEqual(outputs[0].shape, (4, 8))
      np.testing.assert_allclose(np.asarray(outputs[0]), np.asarray(expected.squeeze(0)), rtol=1e-5, atol=1e-5)

  def test_embed_multimodal_mixed_shapes_preserves_order_and_caches_per_shape(self):
    mesh = _vllm_mesh()
    config = _tiny_vit_config()
    counter = _TraceCounter()
    encoder = _TracingVisionEncoder(counter, emb_dim=8, num_deepstack_layers=2)
    outer_graphdef, outer_state = nnx.split(_VisionModelContainer(encoder))
    handler = multimodal.Qwen3VLMultimodalHandler()

    patch_dim = 3 * 2 * 16 * 16
    grids = [(1, 4, 4), (1, 2, 4), (1, 4, 4), (1, 2, 2)]
    expected_token_counts = [4, 2, 4, 1]
    patch_counts = [t * h * w for t, h, w in grids]
    rng = np.random.default_rng(7)
    pixels1 = rng.standard_normal((sum(patch_counts), patch_dim)).astype(np.float32)
    pixels2 = rng.standard_normal((sum(patch_counts), patch_dim)).astype(np.float32)

    def _eager_refs(pixels_arr: np.ndarray) -> list[np.ndarray]:
      refs = []
      idx = 0
      for (gt, gh, gw), count in zip(grids, patch_counts, strict=True):
        img = jnp.asarray(pixels_arr[idx : idx + count].reshape((1, 3, gt * 2, gh * 16, gw * 16)))
        emb, deep = encoder(img, deterministic=True)
        refs.append(np.asarray(jnp.concatenate([emb, *deep], axis=-1).squeeze(0)))
        idx += count
      return refs

    refs1 = _eager_refs(pixels1)
    refs2 = _eager_refs(pixels2)
    counter.count = 0  # Reset after eager reference calls.

    out1 = handler.embed_multimodal(
        nnx.merge(outer_graphdef, outer_state),
        config,
        mesh,
        pixel_values=torch.from_numpy(pixels1),
        image_grid_thw=torch.tensor(grids, dtype=torch.int64),
    )
    traces_after_first = counter.count

    out2 = handler.embed_multimodal(
        nnx.merge(outer_graphdef, outer_state),
        config,
        mesh,
        pixel_values=torch.from_numpy(pixels2),
        image_grid_thw=torch.tensor(grids, dtype=torch.int64),
    )
    traces_after_second = counter.count

    self.assertEqual(traces_after_first, 3)  # Three distinct grid shapes.
    self.assertEqual(traces_after_second, 3)  # Zero extra traces on fresh nnx.merge replay.

    for outputs, refs in ((out1, refs1), (out2, refs2)):
      self.assertEqual(len(outputs), 4)
      for actual, expected, num_toks in zip(outputs, refs, expected_token_counts, strict=True):
        self.assertEqual(actual.shape, (num_toks, 24))
        np.testing.assert_allclose(np.asarray(actual), expected, rtol=1e-5, atol=1e-5)

  def test_embed_multimodal_torch_bfloat16_and_1d_grid(self):
    mesh = _vllm_mesh()
    config = _tiny_vit_config(dtype=jnp.bfloat16)
    encoder = _TracingVisionEncoder(_TraceCounter(), emb_dim=8, num_deepstack_layers=1)
    model = _VisionModelContainer(encoder)
    handler = multimodal.Qwen3VLMultimodalHandler()

    patch_dim = 3 * 2 * 16 * 16
    pixels_f32 = np.linspace(-2.0, 2.0, 16 * patch_dim, dtype=np.float32).reshape((16, patch_dim))
    pixels_bf16_torch = torch.from_numpy(pixels_f32).to(torch.bfloat16)
    expected_np = pixels_bf16_torch.float().numpy().astype(np.dtype(jnp.bfloat16))
    emb, deep = encoder(jnp.asarray(expected_np.reshape((1, 3, 2, 64, 64))), deterministic=True)
    expected = np.asarray(jnp.concatenate([emb, *deep], axis=-1).squeeze(0))

    outputs = handler.embed_multimodal(
        model,
        config,
        mesh,
        pixel_values=pixels_bf16_torch,
        image_grid_thw=torch.tensor([1, 4, 4], dtype=torch.int64),
    )
    self.assertEqual(len(outputs), 1)
    self.assertEqual(outputs[0].shape, (4, 16))
    np.testing.assert_allclose(np.asarray(outputs[0]), expected, rtol=1e-5, atol=1e-5)

  def test_embed_multimodal_empty_grid_and_patch_mismatch(self):
    mesh = _vllm_mesh()
    config = _tiny_vit_config()
    counter = _TraceCounter()
    model = _VisionModelContainer(_TracingVisionEncoder(counter, emb_dim=8, num_deepstack_layers=1))
    handler = multimodal.Qwen3VLMultimodalHandler()
    patch_dim = 3 * 2 * 16 * 16

    self.assertEqual(
        handler.embed_multimodal(model, config, mesh, pixel_values=np.zeros((0, patch_dim)), image_grid_thw=[]),
        [],
    )
    self.assertEqual(counter.count, 0)

    with self.assertRaisesRegex(ValueError, "Expected 16 image patches"):
      handler.embed_multimodal(
          model,
          config,
          mesh,
          pixel_values=np.zeros((10, patch_dim), dtype=np.float32),
          image_grid_thw=np.array([[1, 4, 4]], dtype=np.int64),
      )


def _qwen3_5_config():
  return types.SimpleNamespace(
      model_name="qwen3.5-9b",
      spatial_merge_size_for_vit=2,
      position_id_per_seconds=25,
      deepstack_visual_indexes_for_vit=[],
  )


# Every MaxText model with the Qwen3.5 vision tower, and the Hugging Face config class vLLM loads for it.
_QWEN3_5_HF_CONFIG_CLASSES = {
    model_name: Qwen3_5Config if model_name == "qwen3.5-9b" else Qwen3_5MoeConfig
    for model_name, (vision_block, _) in mm_processor._MODEL_TO_BLOCKS.items()  # pylint: disable=protected-access
    if vision_block == "qwen3_5"
}


class Qwen35HandlerTest(unittest.TestCase):
  """Qwen3.5 shares the Qwen3-VL processor and MRoPE code, with its own token ids and vLLM config check."""

  def test_image_tokens_get_grid_positions_with_qwen3_5_token_ids(self):
    config = _qwen3_5_config()
    handler = multimodal.get_multimodal_handler(config.model_name)
    prompt = _prompt_with_one_image(config)
    self.assertNotEqual(prompt, _prompt_with_one_image(_config()))

    positions, delta = handler.mrope_input_positions(config, prompt, [_FakeMultiModalFeature(_IMAGE_FEATURE)])

    np.testing.assert_array_equal(positions, _EXPECTED_IMAGE_POSITIONS)
    self.assertEqual(positions.dtype, np.int32)
    self.assertEqual(delta, -2)

  def test_video_input_is_rejected_with_the_model_name(self):
    config = _qwen3_5_config()
    video = _FakeMultiModalFeature({"video_grid_thw": np.array([2, 4, 4])})
    with self.assertRaisesRegex(ValueError, r"qwen3\.5-9b does not support video inputs"):
      multimodal.get_multimodal_handler(config.model_name).mrope_input_positions(
          config, _prompt_with_one_image(config), [video]
      )

  def test_no_deepstack_layers(self):
    config = _qwen3_5_config()
    self.assertEqual(multimodal.get_multimodal_handler(config.model_name).num_deepstack_layers(config), 0)

  def test_every_qwen3_5_model_registers_a_processing_info_that_accepts_its_hf_config(self):
    self.assertIn("qwen3.5-9b", _QWEN3_5_HF_CONFIG_CLASSES)
    self.assertIn(Qwen3_5MoeConfig, _QWEN3_5_HF_CONFIG_CLASSES.values())
    for model_name, hf_config_class in _QWEN3_5_HF_CONFIG_CLASSES.items():
      with self.subTest(model_name=model_name):

        class _Model:
          pass

        multimodal.get_multimodal_handler(model_name).register_processor(_Model)
        # vLLM keeps the registered processor factories on the model class.
        info_class = _Model._processor_factory.info  # pylint: disable=protected-access,no-member

        hf_config = hf_config_class()
        ctx = InputProcessingContext(model_config=types.SimpleNamespace(hf_config=hf_config), tokenizer=None)
        self.assertIs(info_class(ctx).get_hf_config(), hf_config)

        # vLLM rejects the config of the other Qwen3.5 variant, so the dense and MoE models need different infos.
        other_class = Qwen3_5MoeConfig if hf_config_class is Qwen3_5Config else Qwen3_5Config
        other_ctx = InputProcessingContext(model_config=types.SimpleNamespace(hf_config=other_class()), tokenizer=None)
        with self.assertRaisesRegex(TypeError, "Invalid type of HuggingFace config"):
          info_class(other_ctx).get_hf_config()

  def test_embed_multimodal_runs_the_qwen3_5_vision_encoder_without_deepstack_columns(self):
    multimodal._encode_qwen3_vl_images.clear_cache()  # pylint: disable=protected-access
    self.addCleanup(multimodal._encode_qwen3_vl_images.clear_cache)  # pylint: disable=protected-access
    mesh = _vllm_mesh()
    config, vision_encoder = _build_reduced_qwen3_vl_vision_encoder(
        mesh, model_name="qwen3.5-9b", deepstack_visual_indexes="[]"
    )
    patch_dim = config.num_channels_for_vit * config.temporal_patch_size_for_vit * config.patch_size_for_vit**2
    pixels = np.random.default_rng(0).standard_normal((16, patch_dim)).astype(np.float32)
    image = jnp.asarray(pixels.reshape((1, 3, 2, 64, 64)), dtype=config.dtype)
    with jax.set_mesh(mesh), logical_axis_rules(config.logical_axis_rules):
      expected, deepstack_features = vision_encoder(input_images=image, deterministic=True)
    self.assertFalse(deepstack_features)

    outputs = multimodal.get_multimodal_handler(config.model_name).embed_multimodal(
        _VisionModelContainer(vision_encoder),
        config,
        mesh,
        pixel_values=torch.from_numpy(pixels),
        image_grid_thw=torch.tensor([[1, 4, 4]]),
    )

    self.assertEqual(len(outputs), 1)
    # 4x4 patches merge 2x2 into 4 tokens of out_hidden_size_for_vit columns, with no deepstack columns after them.
    self.assertEqual(outputs[0].shape, (4, 32))
    np.testing.assert_allclose(np.asarray(outputs[0]), np.asarray(expected.squeeze(0)), rtol=1e-5, atol=1e-5)


def _gemma4_processor_outputs(images: list[np.ndarray], patch_size: int, max_patches: int):
  """Cuts images into padded patches and (x, y) positions the way the Hugging Face Gemma 4 image processor does."""
  pixel_values, position_ids = [], []
  for image in images:
    height, width, channels = image.shape
    grid_h, grid_w = height // patch_size, width // patch_size
    patches = image.reshape(grid_h, patch_size, grid_w, patch_size, channels).transpose(0, 2, 1, 3, 4)
    patches = patches.reshape(grid_h * grid_w, -1)
    positions = np.stack(np.meshgrid(np.arange(grid_w), np.arange(grid_h), indexing="xy"), axis=-1).reshape(-1, 2)
    num_padded = max_patches - len(patches)
    pixel_values.append(np.pad(patches, ((0, num_padded), (0, 0))))
    position_ids.append(np.pad(positions, ((0, num_padded), (0, 0)), constant_values=-1))
  return torch.from_numpy(np.stack(pixel_values)), torch.from_numpy(np.stack(position_ids))


class Gemma4HandlerTest(unittest.TestCase):
  """The Gemma 4 handler runs the MaxText vision encoder on the padded patches of vLLM's Gemma 4 processor."""

  def setUp(self):
    super().setUp()
    multimodal._encode_gemma4_image.clear_cache()  # pylint: disable=protected-access
    self.addCleanup(multimodal._encode_gemma4_image.clear_cache)  # pylint: disable=protected-access
    self.handler = multimodal.get_multimodal_handler("gemma4-26b")

  def test_embed_multimodal_matches_the_vision_encoder_for_images_of_two_sizes(self):
    mesh = _vllm_mesh()
    config, vision_encoder = _build_reduced_gemma4_vision_encoder(mesh)
    rng = np.random.default_rng(0)
    # The first image has image_size_for_vit. The second has 3x9 patches, so vLLM pads it to the 54 patches of the
    # first and it gets 3 tokens instead of 6.
    images = [rng.random((96, 144, 3), dtype=np.float32), rng.random((48, 144, 3), dtype=np.float32)]
    pixel_values, pixel_position_ids = _gemma4_processor_outputs(images, config.patch_size_for_vit, max_patches=54)

    outputs = self.handler.embed_multimodal(
        _VisionModelContainer(vision_encoder),
        config,
        mesh,
        pixel_values=pixel_values,
        pixel_position_ids=pixel_position_ids,
    )

    self.assertEqual([output.shape for output in outputs], [(6, 32), (3, 32)])
    for image, output in zip(images, outputs):
      with jax.set_mesh(mesh), logical_axis_rules(config.logical_axis_rules):
        expected, _ = vision_encoder(input_images=jnp.asarray(image)[None, None], deterministic=True)
      np.testing.assert_allclose(np.asarray(output), np.asarray(expected[0, 0]), rtol=1e-5, atol=1e-5)

  def test_single_image_without_the_image_axis(self):
    mesh = _vllm_mesh()
    config, vision_encoder = _build_reduced_gemma4_vision_encoder(mesh)
    image = np.random.default_rng(1).random((96, 144, 3), dtype=np.float32)
    pixel_values, pixel_position_ids = _gemma4_processor_outputs([image], config.patch_size_for_vit, max_patches=54)

    outputs = self.handler.embed_multimodal(
        _VisionModelContainer(vision_encoder),
        config,
        mesh,
        pixel_values=pixel_values[0],
        pixel_position_ids=pixel_position_ids[0],
    )

    with jax.set_mesh(mesh), logical_axis_rules(config.logical_axis_rules):
      expected, _ = vision_encoder(input_images=jnp.asarray(image)[None, None], deterministic=True)
    self.assertEqual(len(outputs), 1)
    np.testing.assert_allclose(np.asarray(outputs[0]), np.asarray(expected[0, 0]), rtol=1e-5, atol=1e-5)

  def test_patches_out_of_row_major_order_are_rejected(self):
    image = np.random.default_rng(2).random((48, 96, 3), dtype=np.float32)
    pixel_values, pixel_position_ids = _gemma4_processor_outputs([image], 16, max_patches=18)
    # Swap the first two patches, so the positions no longer follow the rows of the grid.
    swapped = torch.tensor([1, 0] + list(range(2, 18)))

    with self.assertRaisesRegex(ValueError, "row-major order of a 3x6 grid"):
      multimodal._gemma4_patches_to_image(  # pylint: disable=protected-access
          pixel_values[0, swapped].numpy(), pixel_position_ids[0, swapped].numpy(), 16, 3
      )
    restored = multimodal._gemma4_patches_to_image(  # pylint: disable=protected-access
        pixel_values[0].numpy(), pixel_position_ids[0].numpy(), 16, 3
    )
    np.testing.assert_array_equal(restored, image[None, None])

  def test_video_and_audio_inputs_are_rejected(self):
    config = types.SimpleNamespace(model_name="gemma4-26b")
    for unsupported in ("pixel_values_videos", "input_features_padded"):
      with self.subTest(unsupported=unsupported):
        with self.assertRaisesRegex(ValueError, f"gemma4-26b supports image inputs only, got {unsupported}"):
          self.handler.embed_multimodal(None, config, None, **{unsupported: torch.zeros((1, 2))})

  def test_no_image_gives_no_embeddings(self):
    self.assertEqual(self.handler.embed_multimodal(None, types.SimpleNamespace(model_name="gemma4-26b"), None), [])

  def test_registers_vllm_gemma4_processing_info_and_uses_the_maxtext_image_token(self):
    class _Model:
      pass

    self.handler.register_processor(_Model)
    # vLLM keeps the registered processor factories on the model class.
    info_class = _Model._processor_factory.info  # pylint: disable=protected-access,no-member

    hf_config = Gemma4Config()
    ctx = InputProcessingContext(model_config=types.SimpleNamespace(hf_config=hf_config), tokenizer=None)
    self.assertIs(info_class(ctx).get_hf_config(), hf_config)
    # The adapter replaces the embeddings of this token, and MaxText's own Gemma 4 preprocessing uses the same one.
    self.assertEqual(self.handler.placeholder_token_ids(hf_config), [processor_gemma4.GEMMA4_TOKEN_PLACEHOLDER])

  def test_no_deepstack_layers_and_no_mrope(self):
    config = types.SimpleNamespace(model_name="gemma4-26b")
    self.assertEqual(self.handler.num_deepstack_layers(config), 0)
    with self.assertRaisesRegex(ValueError, "gemma4-26b does not use MRoPE"):
      self.handler.mrope_input_positions(config, [1, 2], [])

  def test_every_gemma4_model_name_gets_the_handler(self):
    gemma4_models = [name for name, blocks in mm_processor._MODEL_TO_BLOCKS.items() if blocks[0] == "gemma4"]  # pylint: disable=protected-access
    self.assertIn("gemma4-31b", gemma4_models)
    for model_name in gemma4_models:
      self.assertIsInstance(multimodal.get_multimodal_handler(model_name), multimodal.Gemma4MultimodalHandler)


class RegisterMultimodalTest(unittest.TestCase):
  """`register` makes the model multimodal in vLLM only for a multimodal run."""

  def setUp(self):
    super().setUp()
    for patcher in (
        mock.patch.dict(os.environ),
        mock.patch.object(maxtext_vllm_adapter, "register_model"),
        mock.patch.object(maxtext_vllm_adapter.MaxTextForCausalLM, "supports_multimodal", False),
        mock.patch.object(adapter, "patch_kv_cache_manager"),
        mock.patch.object(adapter, "patch_vllm_hybrid_model_config"),
    ):
      patcher.start()
      self.addCleanup(patcher.stop)
    os.environ.pop("MAXTEXT_MODEL_NAME", None)
    os.environ.pop("MAXTEXT_USE_MULTIMODAL", None)

  def _registered_model_classes(self, config):
    """Runs register(config) and then the config-less call vLLM makes when it loads its plugins."""
    registered = []
    with mock.patch.object(
        multimodal.Qwen3_5MultimodalHandler, "register_processor", lambda _, model_class: registered.append(model_class)
    ):
      maxtext_vllm_adapter.register(config)
      maxtext_vllm_adapter.register()
    return registered

  def test_multimodal_run_registers_the_processor(self):
    config = types.SimpleNamespace(model_name="qwen3.5-9b", use_multimodal=True)
    registered = self._registered_model_classes(config)
    self.assertEqual(registered, [maxtext_vllm_adapter.MaxTextForCausalLM] * 2)
    self.assertTrue(maxtext_vllm_adapter.MaxTextForCausalLM.supports_multimodal)

  def test_text_only_run_stays_a_text_model(self):
    # tpu-inference rejects prompt_logprobs, which vllm_score uses, for a model with a multimodal processor.
    config = types.SimpleNamespace(model_name="qwen3.5-9b", use_multimodal=False)
    registered = self._registered_model_classes(config)
    self.assertEqual(registered, [])
    self.assertFalse(maxtext_vllm_adapter.MaxTextForCausalLM.supports_multimodal)

  def test_model_name_from_the_environment_alone_registers_the_processor(self):
    os.environ["MAXTEXT_MODEL_NAME"] = "qwen3.5-35b-a3b"
    registered = self._registered_model_classes(None)
    self.assertEqual(registered, [maxtext_vllm_adapter.MaxTextForCausalLM] * 2)


if __name__ == "__main__":
  unittest.main()
