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

"""Unit tests for the Qwen3-VL handler of the MaxText vLLM adapter: MRoPE positions and deepstack features."""

import types
import unittest

import pytest

pytest.importorskip("vllm")
pytest.importorskip("tpu_inference")

pytestmark = pytest.mark.post_training

from flax import nnx
import jax
from jax import numpy as jnp
from jax.sharding import Mesh
import numpy as np
import torch
from maxtext.integration.vllm.maxtext_vllm_adapter import adapter
from maxtext.integration.vllm.maxtext_vllm_adapter import multimodal
from maxtext.layers import nnx_decoders
from maxtext.multimodal import processor_qwen3_omni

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
        return base, [base + 10.0, base + 20.0], None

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
        return input_images.reshape(1, 4, 12)[:, :, :4], None, None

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


def _adapter_around(model: nnx.Module, num_deepstack_layers: int, emb_dim: int = 4) -> adapter.MaxTextForCausalLM:
  """Builds a MaxTextForCausalLM around a stub model without loading a checkpoint, as vllm_decode_test does."""
  wrapper = object.__new__(adapter.MaxTextForCausalLM)
  object.__setattr__(wrapper, "model", model)
  object.__setattr__(wrapper, "mesh", Mesh(np.array(jax.devices()), ("data",)))
  object.__setattr__(
      wrapper,
      "maxtext_config",
      types.SimpleNamespace(dtype=jnp.float32, logical_axis_rules=(), emb_dim=emb_dim, use_m3_model=False),
  )
  object.__setattr__(wrapper, "model_mode", "autoregressive")
  object.__setattr__(wrapper, "num_deepstack_layers", num_deepstack_layers)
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

  def test_deepstack_process_adds_features_only_on_image_rows_in_the_vllm_layout(self):
    num_tokens, emb_dim = 5, self.EMB_DIM
    is_image_row = jnp.array([False, False, True, True, False])
    hidden = jnp.ones((num_tokens, 1, emb_dim), dtype=jnp.float32)
    features = jnp.arange(1, 1 + num_tokens * emb_dim, dtype=jnp.float32).reshape(num_tokens, 1, emb_dim)

    # The decoder sees vLLM's flattened tokens as a batch of num_tokens sequences of length 1.
    updated = nnx_decoders.deepstack_process(hidden, is_image_row[:, None], features)

    np.testing.assert_array_equal(updated, jnp.where(is_image_row[:, None, None], hidden + features, hidden))


if __name__ == "__main__":
  unittest.main()
