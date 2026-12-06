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

"""Tests for the synthetic multimodal dataset (`SyntheticMultimodalDataSource`) and its training iterator."""

import os
import sys

from absl.testing import absltest
import jax
from jax.sharding import Mesh
import numpy as np

from maxtext.configs import pyconfig
from maxtext.input_pipeline import input_pipeline_interface
from maxtext.input_pipeline import synthetic_data_processing
from maxtext.multimodal import processor_gemma4
from maxtext.multimodal import utils as mm_utils
from maxtext.utils.globals import MAXTEXT_ASSETS_ROOT
from tests.utils.test_helpers import get_test_config_path

# What multimodal SFT requires of a config.
_MULTIMODAL_SFT = {"use_sft": True, "sft_train_on_completion_only": True, "packing": False}


def _make_config(**overrides):
  """A multimodal config with small synthetic images, overridable per test."""
  kwargs = {
      "run_name": "test_synthetic_multimodal",
      "enable_checkpointing": False,
      "model_name": "gemma3-4b",
      "dataset_type": "synthetic",
      "use_multimodal": True,
      "max_target_length": 64,
      "max_prefill_predict_length": 32,
      "synthetic_image_height_range": [240, 480],
      "synthetic_image_width_range": [320, 640],
      "scan_layers": False,
  }
  kwargs.update(overrides)
  return pyconfig.initialize([sys.argv[0], get_test_config_path()], **kwargs)


class SyntheticImageGenerationTest(absltest.TestCase):

  def test_images_follow_the_configured_ranges(self):
    config = _make_config(synthetic_num_images_per_example_range=[0, 3])
    rng = np.random.default_rng(0)
    counts = set()
    for _ in range(50):
      images = synthetic_data_processing.generate_synthetic_images(rng, config)
      counts.add(len(images))
      for image in images:
        height, width, channels = image.shape
        self.assertEqual(image.dtype, np.uint8)
        self.assertEqual(channels, 3)
        self.assertBetween(height, 240, 480)
        self.assertBetween(width, 320, 640)
    self.assertEqual(counts, {0, 1, 2, 3})

  def test_largest_takes_the_maximum_of_every_range(self):
    config = _make_config(synthetic_num_images_per_example_range=[0, 3])
    images = synthetic_data_processing.generate_synthetic_images(np.random.default_rng(0), config, largest=True)
    self.assertLen(images, 3)
    for image in images:
      self.assertEqual(image.shape, (480, 640, 3))

  def test_images_are_not_constant_and_load_like_dataset_images(self):
    config = _make_config()
    images = synthetic_data_processing.generate_synthetic_images(np.random.default_rng(0), config)
    self.assertLen(images, 1)
    self.assertGreater(float(images[0].std()), 50.0)
    # The image pipelines take dataset images through `convert_to_RGB` + `np.array`; a raw array passes unchanged.
    np.testing.assert_array_equal(np.array(mm_utils.convert_to_RGB(images[0])), images[0])


class SyntheticMultimodalDataSourceTest(absltest.TestCase):

  def test_rows_hold_text_and_media_by_modality(self):
    config = _make_config(synthetic_num_images_per_example_range=[2, 2])
    source = synthetic_data_processing.SyntheticMultimodalDataSource(config, seed=0)
    self.assertEqual(source.modalities, ["image"])
    row = source[7]
    self.assertEqual(set(row), {"prompt", "completion", "image"})
    self.assertLen(row["prompt"].split(), 24)
    # Enough words to fill any sequence once tokenized and truncated; letters only, so no special tokens.
    self.assertLen(row["completion"].split(), config.max_target_length)
    self.assertTrue(row["prompt"].replace(" ", "").isalpha())
    self.assertTrue(row["completion"].replace(" ", "").isalpha())
    self.assertLen(row["image"], 2)
    self.assertEqual(row["image"][0].dtype, np.uint8)

  def test_rows_are_deterministic_in_seed_and_index(self):
    config = _make_config(synthetic_num_images_per_example_range=[0, 2])
    source_a = synthetic_data_processing.SyntheticMultimodalDataSource(config, seed=3)
    source_b = synthetic_data_processing.SyntheticMultimodalDataSource(config, seed=3)
    source_c = synthetic_data_processing.SyntheticMultimodalDataSource(config, seed=4)
    for index in range(4):
      a, b, c = source_a[index], source_b[index], source_c[index]
      self.assertEqual(a["prompt"], b["prompt"])
      self.assertEqual(a["completion"], b["completion"])
      self.assertLen(a["image"], len(b["image"]))
      for image_a, image_b in zip(a["image"], b["image"]):
        np.testing.assert_array_equal(image_a, image_b)
      self.assertNotEqual(a["completion"], c["completion"])
    self.assertNotEqual(source_a[0]["completion"], source_a[1]["completion"])

  def test_largest_row(self):
    config = _make_config(synthetic_num_images_per_example_range=[0, 2])
    source = synthetic_data_processing.SyntheticMultimodalDataSource(config, seed=0)
    row = source.generate(np.random.default_rng(0), largest=True)
    self.assertLen(row["image"], 2)
    self.assertEqual(row["image"][0].shape, (480, 640, 3))

  def test_no_modality_without_images(self):
    config = _make_config(synthetic_num_images_per_example_range=[0, 0])
    self.assertEqual(synthetic_data_processing.synthetic_modalities(config), [])
    with self.assertRaisesRegex(ValueError, "modality"):
      synthetic_data_processing.SyntheticMultimodalDataSource(config, seed=0)
    self.assertEqual(synthetic_data_processing.synthetic_modalities(_make_config(use_multimodal=False)), [])

  def test_invalid_ranges_are_rejected(self):
    with self.assertRaisesRegex(ValueError, "synthetic_image_height_range"):
      _make_config(synthetic_image_height_range=[0, 480])
    with self.assertRaisesRegex(ValueError, "synthetic_num_images_per_example_range"):
      _make_config(synthetic_num_images_per_example_range=[2, 1])


class SyntheticMultimodalIteratorTest(absltest.TestCase):
  """`dataset_type=synthetic` with `use_sft` and `use_multimodal` trains on synthetic multimodal SFT batches."""

  MAX_TARGET_LENGTH = 512

  def _make_sft_config(self, **overrides):
    """Builds a synthetic multimodal SFT configuration with optional overrides."""
    kwargs = {
        "model_name": "gemma4-31b",
        **_MULTIMODAL_SFT,
        "tokenizer_path": os.path.join(MAXTEXT_ASSETS_ROOT, "tokenizers", "tokenizer_gemma4.model"),
        "per_device_batch_size": 2,
        "max_target_length": self.MAX_TARGET_LENGTH,
        "max_num_images_per_example": 1,
        "grain_worker_count": 0,
        "grain_worker_count_eval": 0,
    }
    kwargs.update(overrides)
    return _make_config(**kwargs)

  def _mesh(self):
    """Builds a mesh spanning all available devices."""
    # The global batch size follows the number of devices, so the mesh spans all of them.
    return Mesh(np.array(jax.devices()).reshape(1, -1), ("data", "fsdp"))

  def _assert_multimodal_batch(self, batch, batch_size):
    """Checks a Gemma4 multimodal SFT batch: one preprocessed image per row and a full sequence of tokens."""
    max_patches = processor_gemma4.GEMMA4_MAX_PATCHES
    # The images have different sizes: each is a patch sequence padded to the same length, with patch positions.
    self.assertEqual(batch["images"].shape, (batch_size, 1, max_patches, 16 * 16 * 3))
    self.assertEqual(batch["image_position_ids"].shape, (batch_size, 1, max_patches, 2))
    self.assertEqual(batch["inputs"].shape, (batch_size, self.MAX_TARGET_LENGTH))
    self.assertEqual(batch["targets"].shape, (batch_size, self.MAX_TARGET_LENGTH))
    # Each image has as many image tokens in the text as soft tokens: one per 3x3 window of its patches.
    soft_tokens = (np.asarray(batch["inputs"]) == processor_gemma4.GEMMA4_TOKEN_PLACEHOLDER).sum(axis=1)
    is_patch = (np.asarray(batch["image_position_ids"]) != processor_gemma4.GEMMA4_POSITION_PAD_VALUE).all(axis=-1)
    np.testing.assert_array_equal(soft_tokens, is_patch.sum(axis=(1, 2)) // 9)
    self.assertTrue((soft_tokens > 0).all())
    self.assertTrue((soft_tokens <= 280).all())
    # The completion fills the sequence, and only the completion is trained on.
    np.testing.assert_array_equal(np.asarray(batch["inputs_segmentation"]).sum(axis=1), self.MAX_TARGET_LENGTH)
    trained_tokens = np.asarray(batch["targets_segmentation"]).sum(axis=1)
    self.assertTrue((trained_tokens > 0).all())
    self.assertTrue((trained_tokens < self.MAX_TARGET_LENGTH - 280).all())

  def test_train_iterator_yields_multimodal_sft_batches(self):
    config = self._make_sft_config()
    self.assertTrue(synthetic_data_processing.uses_synthetic_multimodal_data(config))
    train_iterator, eval_iterator = input_pipeline_interface.create_data_iterator(config, self._mesh())
    self.assertIsNone(eval_iterator)
    first, second = next(train_iterator), next(train_iterator)
    self._assert_multimodal_batch(first, config.global_batch_size_to_load)
    self._assert_multimodal_batch(second, config.global_batch_size_to_load)
    self.assertFalse(np.array_equal(np.asarray(first["targets"]), np.asarray(second["targets"])))

  def test_examples_with_several_images_of_different_sizes(self):
    max_target_length = 1024  # room for three images
    config = self._make_sft_config(
        synthetic_num_images_per_example_range=[1, 3], max_num_images_per_example=3, max_target_length=max_target_length
    )
    train_iterator, _ = input_pipeline_interface.create_data_iterator(config, self._mesh())
    batch_size = config.global_batch_size_to_load
    max_patches = processor_gemma4.GEMMA4_MAX_PATCHES
    num_images = []
    for _ in range(4):
      batch = next(train_iterator)
      # Every row holds its own (up to three) images: the image inputs keep the batch dimension of the text.
      self.assertEqual(batch["images"].shape, (batch_size, 3, max_patches, 16 * 16 * 3))
      self.assertEqual(batch["image_position_ids"].shape, (batch_size, 3, max_patches, 2))
      self.assertEqual(batch["inputs"].shape, (batch_size, max_target_length))
      is_patch = (np.asarray(batch["image_position_ids"]) != processor_gemma4.GEMMA4_POSITION_PAD_VALUE).all(axis=-1)
      soft_tokens = (np.asarray(batch["inputs"]) == processor_gemma4.GEMMA4_TOKEN_PLACEHOLDER).sum(axis=1)
      np.testing.assert_array_equal(soft_tokens, is_patch.sum(axis=(1, 2)) // 9)
      # The images of a row come first, then the padding images, which have no patches.
      has_image = is_patch.any(axis=-1)
      np.testing.assert_array_equal(has_image, np.sort(has_image, axis=1)[:, ::-1])
      num_images.extend(has_image.sum(axis=1).tolist())
    self.assertGreaterEqual(min(num_images), 1)
    self.assertGreater(len(set(num_images)), 1)

  def test_eval_iterator_reads_different_rows(self):
    config = self._make_sft_config(eval_interval=1, eval_per_device_batch_size=2)
    self.assertEqual(config.global_batch_size_to_load, config.global_batch_size_to_load_eval)
    train_iterator, eval_iterator = input_pipeline_interface.create_data_iterator(config, self._mesh())
    train_batch, eval_batch = next(train_iterator), next(eval_iterator)
    self._assert_multimodal_batch(eval_batch, config.global_batch_size_to_load_eval)
    self.assertFalse(np.array_equal(np.asarray(train_batch["targets"]), np.asarray(eval_batch["targets"])))

  def test_text_batch_without_sft_or_images(self):
    for overrides in ({}, {**_MULTIMODAL_SFT, "synthetic_num_images_per_example_range": [0, 0]}):
      config = _make_config(**overrides)
      self.assertFalse(synthetic_data_processing.uses_synthetic_multimodal_data(config))
      train_iterator, _ = input_pipeline_interface.create_data_iterator(config, self._mesh())
      self.assertIsInstance(train_iterator, synthetic_data_processing.SyntheticDataIterator)
      self.assertNotIn("images", next(train_iterator))


if __name__ == "__main__":
  absltest.main()
