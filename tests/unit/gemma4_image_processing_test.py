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

"""Tests that the Gemma4 image preprocessing matches the HuggingFace Gemma 4 processor.

The HuggingFace image processor and processor are imported and run on the same inputs (they are not skipped when
missing), so a divergence on either side fails here.
"""

import os
import re
import sys
import types

from absl.testing import absltest
from absl.testing import parameterized
from flax import nnx
import jax
import jax.numpy as jnp
from jax.sharding import Mesh
import numpy as np
from transformers.models.gemma4 import image_processing_pil_gemma4 as hf_image_processing
from transformers.models.gemma4.processing_gemma4 import Gemma4Processor as HFGemma4Processor

from maxtext.configs import pyconfig
from maxtext.input_pipeline import input_pipeline_utils
from maxtext.models import gemma4_vision
from maxtext.multimodal import processor as mm_processor
from maxtext.multimodal import processor_gemma4
from maxtext.multimodal import utils as mm_utils
from maxtext.utils.globals import MAXTEXT_REPO_ROOT

# Image sizes (height, width): the default size, both orientations, square, tiny, large and very elongated.
_IMAGE_SIZES = (
    (672, 960),
    (960, 672),
    (1000, 1000),
    (224, 224),
    (48, 48),
    (37, 53),
    (2160, 3840),
    (500, 2000),
    (224, 3840),
    (3000, 64),
)


def _random_image(rng, height, width):
  return rng.integers(0, 256, size=(height, width, 3), dtype=np.uint8)


def _hf_preprocess(images, **kwargs):
  """Runs the HuggingFace Gemma 4 image processor (PIL backend, like MaxText) on uint8 RGB images."""
  processor = hf_image_processing.Gemma4ImageProcessorPil(**kwargs)
  return processor.preprocess(images=images, return_tensors="np", input_data_format="channels_last")


class Gemma4ResizeTest(absltest.TestCase):
  """`get_aspect_ratio_preserving_size` against HuggingFace's."""

  def _sizes(self):
    rng = np.random.default_rng(0)
    random_sizes = rng.integers(1, 5000, size=(500, 2)).tolist()
    edge_sizes = [(1, 1), (1, 5000), (5000, 1), (16, 16), (47, 47), (48, 48), (8, 20000), (20000, 8), (10, 300)]
    return [tuple(size) for size in random_sizes] + edge_sizes + list(_IMAGE_SIZES)

  def test_matches_hf_for_every_budget(self):
    for max_soft_tokens in processor_gemma4.GEMMA4_SUPPORTED_SOFT_TOKENS:
      max_patches = max_soft_tokens * processor_gemma4.GEMMA4_POOLING_KERNEL**2
      kwargs = {
          "patch_size": processor_gemma4.GEMMA4_PATCH_SIZE,
          "max_patches": max_patches,
          "pooling_kernel_size": processor_gemma4.GEMMA4_POOLING_KERNEL,
      }
      num_errors = 0
      for height, width in self._sizes():
        try:
          expected = hf_image_processing.get_aspect_ratio_preserving_size(height=height, width=width, **kwargs)
        except ValueError:
          num_errors += 1
          with self.assertRaises(ValueError, msg=f"{height}x{width} at {max_soft_tokens} soft tokens"):
            processor_gemma4.get_aspect_ratio_preserving_size(height, width, **kwargs)
          continue
        actual = processor_gemma4.get_aspect_ratio_preserving_size(height, width, **kwargs)
        self.assertEqual(actual, expected, msg=f"{height}x{width} at {max_soft_tokens} soft tokens")
      # Most sizes resize; the comparison is not only of errors.
      self.assertLess(num_errors, len(self._sizes()) // 2)

  def test_supported_budgets_match_hf(self):
    # pylint: disable=protected-access
    self.assertEqual(processor_gemma4.GEMMA4_SUPPORTED_SOFT_TOKENS, hf_image_processing._SUPPORTED_SOFT_TOKENS)
    hf_processor = hf_image_processing.Gemma4ImageProcessorPil()
    self.assertEqual(processor_gemma4.GEMMA4_MAX_SOFT_TOKENS, hf_processor.max_soft_tokens)
    self.assertEqual(processor_gemma4.GEMMA4_PATCH_SIZE, hf_processor.patch_size)
    self.assertEqual(processor_gemma4.GEMMA4_POOLING_KERNEL, hf_processor.pooling_kernel_size)


class Gemma4PreprocessTest(parameterized.TestCase):
  """`preprocess_mm_data_gemma4` against the HuggingFace image processor."""

  def _assert_matches_hf(self, images, **kwargs):
    expected = _hf_preprocess(images, **kwargs)
    actual = processor_gemma4.preprocess_mm_data_gemma4(images, **kwargs)
    self.assertEqual(actual.num_images, len(images))
    self.assertEqual(actual.pixel_values.dtype, np.float32)
    self.assertEqual(actual.pixel_values.shape, expected["pixel_values"].shape)
    np.testing.assert_allclose(actual.pixel_values, expected["pixel_values"], atol=1e-6, rtol=0)
    np.testing.assert_array_equal(actual.positions_xy, expected["image_position_ids"])
    self.assertEqual(list(actual.num_soft_tokens_per_image), [int(n) for n in expected["num_soft_tokens_per_image"]])
    return actual

  @parameterized.parameters(*_IMAGE_SIZES)
  def test_one_image_matches_hf(self, height, width):
    image = _random_image(np.random.default_rng(height * 10007 + width), height, width)
    actual = self._assert_matches_hf([image])
    # A single array is one image.
    single = processor_gemma4.preprocess_mm_data_gemma4(image)
    np.testing.assert_array_equal(single.pixel_values, actual.pixel_values)
    np.testing.assert_array_equal(single.positions_xy, actual.positions_xy)

  def test_images_of_different_sizes_share_one_shape(self):
    rng = np.random.default_rng(1)
    images = [_random_image(rng, height, width) for height, width in _IMAGE_SIZES]
    actual = self._assert_matches_hf(images)
    max_patches = processor_gemma4.GEMMA4_MAX_PATCHES
    self.assertEqual(actual.pixel_values.shape, (len(images), max_patches, 16 * 16 * 3))
    self.assertEqual(actual.positions_xy.shape, (len(images), max_patches, 2))
    # The aspect ratio decides the number of soft tokens, within the budget.
    self.assertGreater(len(set(actual.num_soft_tokens_per_image)), 1)
    self.assertLessEqual(max(actual.num_soft_tokens_per_image), processor_gemma4.GEMMA4_MAX_SOFT_TOKENS)

  @parameterized.parameters(*processor_gemma4.GEMMA4_SUPPORTED_SOFT_TOKENS)
  def test_every_budget_matches_hf(self, max_soft_tokens):
    rng = np.random.default_rng(max_soft_tokens)
    images = [_random_image(rng, 300, 500), _random_image(rng, 640, 200)]
    actual = self._assert_matches_hf(images, max_soft_tokens=max_soft_tokens)
    self.assertEqual(actual.pixel_values.shape[1], max_soft_tokens * 9)

  def test_default_size_image_is_not_resized(self):
    height, width = processor_gemma4.GEMMA4_IMAGE_HEIGHT, processor_gemma4.GEMMA4_IMAGE_WIDTH
    image = _random_image(np.random.default_rng(2), height, width)
    actual = self._assert_matches_hf([image])
    self.assertEqual(actual.num_soft_tokens_per_image, [processor_gemma4.GEMMA4_MAX_SOFT_TOKENS])
    self.assertTrue((actual.positions_xy != processor_gemma4.GEMMA4_POSITION_PAD_VALUE).all())
    # The patches are the pixels of the image, rescaled to [0, 1].
    patches = actual.pixel_values[0].reshape(height // 16, width // 16, 16, 16, 3)
    np.testing.assert_allclose(patches.transpose(0, 2, 1, 3, 4).reshape(height, width, 3), image / 255.0, atol=1e-6)

  def test_invalid_inputs_are_rejected(self):
    image = _random_image(np.random.default_rng(3), 64, 64)
    with self.assertRaisesRegex(ValueError, "max_soft_tokens"):
      processor_gemma4.preprocess_mm_data_gemma4(image, max_soft_tokens=100)
    with self.assertRaisesRegex(ValueError, "RGB"):
      processor_gemma4.preprocess_mm_data_gemma4(image[..., 0])


class Gemma4ImageTokensTest(absltest.TestCase):
  """The image tokens inserted into the text against the HuggingFace processor's."""

  _TOKEN_STRINGS = {
      processor_gemma4.GEMMA4_BEGIN_IMAGE_TOKEN: "<boi>",
      processor_gemma4.GEMMA4_TOKEN_PLACEHOLDER: "<img>",
      processor_gemma4.GEMMA4_END_IMAGE_TOKEN: "<eoi>",
  }

  def _hf_image_tokens(self, image_inputs, image_idx):
    """The tokens HuggingFace's `Gemma4Processor.replace_image_token` puts in place of an image placeholder."""
    hf_processor = types.SimpleNamespace(boi_token="<boi>", image_token="<img>", eoi_token="<eoi>")
    text = HFGemma4Processor.replace_image_token(hf_processor, image_inputs, image_idx)
    return re.findall(r"<boi>|<img>|<eoi>", text)

  def test_image_tokens_match_hf(self):
    rng = np.random.default_rng(4)
    images = [_random_image(rng, height, width) for height, width in ((300, 500), (640, 200), (672, 960))]
    hf_inputs = _hf_preprocess(images)
    processor_output = processor_gemma4.preprocess_mm_data_gemma4(images)

    placeholder = processor_gemma4.GEMMA4_TOKEN_PLACEHOLDER
    tokens = np.asarray([2, placeholder, 11, 12, placeholder, placeholder, 13])
    new_tokens = processor_gemma4.add_extra_tokens_for_images_gemma4(
        tokens, max_num_images=3, num_soft_tokens_per_image=processor_output.num_soft_tokens_per_image
    )

    expected = ["2"]
    expected += self._hf_image_tokens(hf_inputs, 0) + ["11", "12"]
    expected += self._hf_image_tokens(hf_inputs, 1) + self._hf_image_tokens(hf_inputs, 2) + ["13"]
    actual = [self._TOKEN_STRINGS.get(int(token), str(int(token))) for token in new_tokens]
    self.assertEqual(actual, expected)

    # The offsets are the growth of the sequence, and every soft token has an image token.
    self.assertEqual(len(new_tokens) - len(tokens), processor_gemma4.get_image_offsets_gemma4(processor_output))
    self.assertEqual(int((new_tokens == placeholder).sum()), sum(processor_output.num_soft_tokens_per_image))

  def test_offsets_without_images_are_those_of_a_full_budget_image(self):
    self.assertEqual(processor_gemma4.get_image_offsets_gemma4(None), processor_gemma4.GEMMA4_MAX_SOFT_TOKENS + 1)

  def test_placeholders_beyond_the_images_get_the_full_budget(self):
    placeholder = processor_gemma4.GEMMA4_TOKEN_PLACEHOLDER
    new_tokens = processor_gemma4.add_extra_tokens_for_images_gemma4(
        np.asarray([placeholder, 7, placeholder]), num_soft_tokens_per_image=[5]
    )
    self.assertEqual(int((new_tokens == placeholder).sum()), 5 + processor_gemma4.GEMMA4_MAX_SOFT_TOKENS)
    self.assertEqual(int(new_tokens[6]), processor_gemma4.GEMMA4_END_IMAGE_TOKEN)
    self.assertEqual(int(new_tokens[7]), 7)


def _vision_config(**overrides):
  """A Gemma4 config with a small vision encoder (two layers, narrow), so the tests are fast on CPU."""
  kwargs = {
      "model_name": "gemma4-26b",
      "override_model_config": True,
      "use_multimodal": True,
      "attention": "dot_product",
      "matmul_precision": "highest",
      "dropout_rate": 0.0,
      "dtype": "float32",
      "dtype_mm": "float32",
      "weight_dtype": "float32",
      "float32_logits": True,
      "float32_qk_product": True,
      "num_hidden_layers_for_vit": 2,
      "hidden_size_for_vit": 64,
      "intermediate_size_for_vit": 128,
      "num_attention_heads_for_vit": 4,
  }
  kwargs.update(overrides)
  return pyconfig.initialize(
      [sys.argv[0], os.path.join(MAXTEXT_REPO_ROOT, "src", "maxtext", "configs", "base.yml")], **kwargs
  )


class Gemma4VisionEncoderPatchesTest(absltest.TestCase):
  """`Gemma4VisionEncoderLayer` on padded patch sequences."""

  @classmethod
  def setUpClass(cls):
    super().setUpClass()
    cls.config = _vision_config()
    mesh = Mesh(np.array(jax.devices()[:1]), axis_names=("data",))
    cls.encoder = gemma4_vision.Gemma4VisionEncoderLayer(cls.config, mesh, rngs=nnx.Rngs(0))
    # The position embeddings are initialized to zeros; make them matter.
    pos_emb = cls.encoder.vision_entry.pos_emb_param
    pos_emb.value = 0.02 * jax.random.normal(jax.random.PRNGKey(1), pos_emb.value.shape, pos_emb.value.dtype)

  def test_patches_of_a_default_size_image_match_the_image(self):
    height, width = processor_gemma4.GEMMA4_IMAGE_HEIGHT, processor_gemma4.GEMMA4_IMAGE_WIDTH
    image = _random_image(np.random.default_rng(5), height, width)
    processor_output = processor_gemma4.preprocess_mm_data_gemma4(image)

    from_image = self.encoder(jnp.asarray(image[None] / 255.0, dtype=jnp.float32), deterministic=True)
    from_patches = self.encoder(
        jnp.asarray(processor_output.pixel_values),
        positions_xy=jnp.asarray(processor_output.positions_xy),
        deterministic=True,
    )
    without_positions = self.encoder(jnp.asarray(processor_output.pixel_values), deterministic=True)

    self.assertEqual(from_image.shape, (1, 1, self.config.vision_output_length, self.config.hidden_size_for_vit))
    np.testing.assert_allclose(from_patches, from_image, atol=1e-4, rtol=1e-4)
    np.testing.assert_allclose(without_positions, from_image, atol=1e-4, rtol=1e-4)

  def test_padding_patches_do_not_change_the_soft_tokens(self):
    rng = np.random.default_rng(6)
    images = [_random_image(rng, 300, 500), _random_image(rng, 640, 200)]
    processor_output = processor_gemma4.preprocess_mm_data_gemma4(images)
    patches, positions = processor_output.pixel_values, processor_output.positions_xy
    is_padding = (positions == processor_gemma4.GEMMA4_POSITION_PAD_VALUE).all(axis=-1)
    self.assertTrue(is_padding.any())

    # Same images, with noise instead of zeros in the padding patches.
    noisy_patches = np.where(is_padding[..., None], rng.random(patches.shape, dtype=np.float32), patches)

    output = self.encoder(jnp.asarray(patches), positions_xy=jnp.asarray(positions), deterministic=True)
    noisy_output = self.encoder(jnp.asarray(noisy_patches), positions_xy=jnp.asarray(positions), deterministic=True)
    # One row per image here: [batch, images of the row, soft tokens, features].
    self.assertEqual(output.shape, (2, 1, self.config.vision_output_length, self.config.hidden_size_for_vit))
    self.assertTrue(np.isfinite(np.asarray(output)).all())
    np.testing.assert_allclose(noisy_output, output, atol=1e-5, rtol=1e-5)

    # The soft tokens of an image come first, and the rest are zeros.
    mask = np.asarray(gemma4_vision.soft_token_mask(jnp.asarray(positions), self.config.vision_output_length))
    self.assertEqual(mask.shape, (2, self.config.vision_output_length))
    self.assertEqual(mask.sum(axis=-1).tolist(), processor_output.num_soft_tokens_per_image)
    np.testing.assert_array_equal(np.asarray(output)[:, 0][mask == 0], 0)
    self.assertTrue((np.abs(np.asarray(output)[:, 0][mask == 1]).sum(axis=-1) > 0).all())

    # The images of one example ([batch, num_images, ...]) are encoded the same, in order.
    as_one_example = self.encoder(
        jnp.asarray(patches[None]), positions_xy=jnp.asarray(positions[None]), deterministic=True
    )
    self.assertEqual(as_one_example.shape, (1, 2, self.config.vision_output_length, self.config.hidden_size_for_vit))
    np.testing.assert_allclose(as_one_example[0], output[:, 0], atol=1e-5, rtol=1e-5)

    # Each image is encoded on its own: alone, it gives the same soft tokens.
    alone = self.encoder(jnp.asarray(patches[1:]), positions_xy=jnp.asarray(positions[1:]), deterministic=True)
    np.testing.assert_allclose(alone[0], output[1], atol=1e-5, rtol=1e-5)

  def test_padding_image_gives_no_soft_tokens(self):
    max_patches = processor_gemma4.GEMMA4_MAX_PATCHES
    patches = np.zeros((1, max_patches, 16 * 16 * 3), dtype=np.float32)
    positions = np.full((1, max_patches, 2), processor_gemma4.GEMMA4_POSITION_PAD_VALUE, dtype=np.int32)
    output = self.encoder(jnp.asarray(patches), positions_xy=jnp.asarray(positions), deterministic=True)
    np.testing.assert_array_equal(np.asarray(output), 0)
    mask = gemma4_vision.soft_token_mask(jnp.asarray(positions), self.config.vision_output_length)
    self.assertEqual(int(mask.sum()), 0)

  def test_patches_without_positions_must_be_of_the_default_size(self):
    with self.assertRaisesRegex(ValueError, "without positions"):
      self.encoder(jnp.zeros((1, 100, 16 * 16 * 3), dtype=jnp.float32), deterministic=True)


class Gemma4SoftTokenMergeTest(absltest.TestCase):
  """Merging the soft tokens of images of different sizes into the text sequence."""

  def test_soft_tokens_of_each_image_replace_its_image_tokens(self):
    # Two examples of two images; an image has up to 4 soft tokens, one per 9 patches.
    num_patches_per_image = np.array([[18, 36], [9, 0]])  # 2 and 4 soft tokens; 1 soft token and a padding image
    positions = np.full((2, 2, 36, 2), processor_gemma4.GEMMA4_POSITION_PAD_VALUE, dtype=np.int32)
    for example, image in np.ndindex(2, 2):
      positions[example, image, : num_patches_per_image[example, image]] = 0
    mask = gemma4_vision.soft_token_mask(jnp.asarray(positions), 4)
    np.testing.assert_array_equal(mask, [[[1, 1, 0, 0], [1, 1, 1, 1]], [[1, 0, 0, 0], [0, 0, 0, 0]]])

    # The soft token `token` of image `image` of example `example` is 100 * example + 10 * image + token.
    example_ids, image_ids, token_ids = np.meshgrid(np.arange(2), np.arange(2), np.arange(4), indexing="ij")
    image_embeddings = np.repeat((100 * example_ids + 10 * image_ids + token_ids)[..., None], 3, axis=-1)
    image_embeddings = image_embeddings.astype(np.float32)

    image_token = processor_gemma4.GEMMA4_TOKEN_PLACEHOLDER
    tokens = np.array(
        [
            [5, image_token, image_token, 6, image_token, image_token, image_token, image_token],
            [image_token, 5, 6, 7, 8, 9, 10, 11],
        ]
    )
    text_embeddings = np.full((2, 8, 3), -1.0, dtype=np.float32)
    merged = mm_utils.merge_mm_embeddings(
        text_embeddings=jnp.asarray(text_embeddings),
        multimodal_embeddings=jnp.asarray(image_embeddings),
        mask=jnp.asarray(tokens == image_token),
        token_masks=mask,
    )
    expected = np.array([[-1, 0, 1, -1, 10, 11, 12, 13], [100, -1, -1, -1, -1, -1, -1, -1]], dtype=np.float32)
    np.testing.assert_array_equal(np.asarray(merged), np.repeat(expected[..., None], 3, axis=-1))


class Gemma4ImagePaddingTest(absltest.TestCase):
  """Padding the images of an example to a static number of images (`PadOrTrimToMaxLength`)."""

  def test_examples_are_padded_to_the_same_number_of_images(self):
    config = _vision_config()
    rng = np.random.default_rng(7)
    transform = input_pipeline_utils.PadOrTrimToMaxLength(2048, config=config, max_num_images_per_example=3)
    extract = input_pipeline_utils.ExtractImagesAndMasks()
    max_patches = processor_gemma4.GEMMA4_MAX_PATCHES

    for sizes in (((300, 500),), ((640, 200), (672, 960), (48, 48))):
      images = [_random_image(rng, height, width) for height, width in sizes]
      processor_output = mm_processor.preprocess_image_for_training(images, config)
      num_soft_tokens = list(processor_output.num_soft_tokens_per_image)
      element = extract.map(transform.map({"images": processor_output}))

      self.assertEqual(element["images"].shape, (3, max_patches, 16 * 16 * 3))
      self.assertEqual(element["image_position_ids"].shape, (3, max_patches, 2))
      # The padding images have no patches, hence no soft tokens.
      mask = np.asarray(gemma4_vision.soft_token_mask(jnp.asarray(element["image_position_ids"]), 280))
      self.assertEqual(mask.sum(axis=-1).tolist(), num_soft_tokens + [0] * (3 - len(sizes)))
      np.testing.assert_array_equal(element["images"][len(sizes) :], 0)

  def test_number_of_images_without_a_limit_does_not_depend_on_the_images(self):
    config = _vision_config()
    rng = np.random.default_rng(8)
    transform = input_pipeline_utils.PadOrTrimToMaxLength(1024, config=config)
    shapes = set()
    for height, width in ((300, 500), (640, 200), (672, 960)):
      processor_output = mm_processor.preprocess_image_for_training(_random_image(rng, height, width), config)
      shapes.add(transform.map({"images": processor_output})["images"].pixel_values.shape)
    # (1024 - 1) // (280 + 1) full-budget images fit in the sequence.
    self.assertEqual(shapes, {(3, processor_gemma4.GEMMA4_MAX_PATCHES, 16 * 16 * 3)})


if __name__ == "__main__":
  absltest.main()
