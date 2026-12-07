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

import hashlib
import os
import pickle
import sys
from unittest import mock

from absl.testing import absltest
import grain.python as grain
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
_GEMMA4_TOKENIZER = os.path.join(MAXTEXT_ASSETS_ROOT, "tokenizers", "tokenizer_gemma4.model")
# A config whose rows have a text length: multimodal SFT, and a tokenizer to measure the text with.
_TEXT_LENGTH_SFT = {**_MULTIMODAL_SFT, "model_name": "gemma4-31b", "tokenizer_path": _GEMMA4_TOKENIZER}

# Digests (`_row_digest`) of rows of the first version of the dataset (commit fee0e36e7), by config, seed and index.
# Rows of configs that leave the later knobs (synthetic_text_length_range, synthetic_independent_streams) at their
# defaults must never change.
_FIRST_VERSION_CONFIGS = {
    "fixed": {},
    "counts": {"synthetic_num_images_per_example_range": [0, 3]},
    "long": {"max_target_length": 256, "synthetic_num_images_per_example_range": [1, 2]},
}
_FIRST_VERSION_ROW_DIGESTS = {
    ("fixed", 0, 0): "d56a67fb36b9bf72",
    ("fixed", 0, 1): "3ca3607110090e5c",
    ("fixed", 0, 7): "d3e7aeb4be937ee5",
    ("fixed", 0, 12345): "e1368168ee817337",
    ("fixed", 0, 2**32 + 5): "b6d099b412019992",
    ("fixed", 3, 0): "6acb97115d1951ec",
    ("fixed", 3, 1): "37f2d5463249a2c5",
    ("fixed", 3, 7): "d0ff94b4ed8d7e79",
    ("fixed", 3, 12345): "ee261880651e1bf2",
    ("fixed", 3, 2**32 + 5): "38599b51eb1b9fa1",
    ("counts", 0, 0): "3cb339053d9550b4",
    ("counts", 0, 1): "f347be21a6c2bacc",
    ("counts", 0, 7): "c62e216912adeda8",
    ("counts", 0, 12345): "47f6d042bc3a9896",
    ("counts", 0, 2**32 + 5): "d7b346f0ecd1f582",
    ("counts", 3, 0): "041530be393c8f12",
    ("counts", 3, 1): "66e338f067811b5e",
    ("counts", 3, 7): "4cb7223289056f5e",
    ("counts", 3, 12345): "6639fa3e384c7fac",
    ("counts", 3, 2**32 + 5): "21239f6baa602762",
    ("long", 0, 0): "ff6eb20e19184ab4",
    ("long", 0, 1): "6e1d09150f527445",
    ("long", 0, 7): "0b85d7e4cfe5e4cf",
    ("long", 0, 12345): "55be6566b293a5be",
    ("long", 0, 2**32 + 5): "1b3c7145dcc4accb",
    ("long", 3, 0): "503ba5151376812d",
    ("long", 3, 1): "55d717cc7a9c6646",
    ("long", 3, 7): "211b4a4050425d9d",
    ("long", 3, 12345): "2c38ad6a1e745670",
    ("long", 3, 2**32 + 5): "24e485b295cf9345",
}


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


def _row_digest(row):
  """A digest of the text and of the images (shapes and pixels) of a row."""
  digest = hashlib.sha256()
  digest.update(row["prompt"].encode())
  digest.update(b"|")
  digest.update(row["completion"].encode())
  for image in row["image"]:
    digest.update(repr(image.shape).encode())
    digest.update(image.tobytes())
  return digest.hexdigest()[:16]


def _streams(seed=0, index=0, independent=False):
  return synthetic_data_processing.RowStreams(seed, index, independent)


def _assert_images_equal(test, images_a, images_b):
  test.assertLen(images_a, len(images_b))
  for image_a, image_b in zip(images_a, images_b):
    np.testing.assert_array_equal(image_a, image_b)


class RowStreamsTest(absltest.TestCase):

  def _draw(self, rng):
    return rng.integers(0, 2**62, size=4).tolist()

  def test_base_attributes_share_the_first_version_stream(self):
    streams = _streams(seed=7, index=5)
    rng = streams.rng(synthetic_data_processing.STREAM_PROMPT_LETTERS)
    self.assertIs(rng, streams.rng(synthetic_data_processing.STREAM_IMAGE_PIXELS, 3))
    self.assertEqual(self._draw(rng), self._draw(np.random.default_rng([7, 5])))

  def test_streams_are_reproducible_and_distinct(self):
    ids = range(1, synthetic_data_processing.NEXT_FREE_STREAM + 2)
    draws = {
        (stream_id, item): self._draw(_streams(7, 5, True).rng(stream_id, *item))
        for stream_id in ids
        for item in ((), (0,), (1,))
    }
    for (stream_id, item), draw in draws.items():
      self.assertEqual(draw, self._draw(_streams(7, 5, True).rng(stream_id, *item)))
    # Distinct from one another, from the base stream of the row and from the streams of other rows and seeds.
    others = [
        self._draw(np.random.default_rng([7, 5])),
        self._draw(_streams(7, 6, True).rng(1)),
        self._draw(_streams(8, 5, True).rng(1)),
    ]
    self.assertLen({tuple(draw) for draw in [*draws.values(), *others]}, len(draws) + len(others))

  def test_text_length_has_its_own_stream_in_both_layouts(self):
    text_length = synthetic_data_processing.STREAM_TEXT_LENGTH
    self.assertEqual(
        self._draw(_streams(7, 5, False).rng(text_length)), self._draw(_streams(7, 5, True).rng(text_length))
    )
    self.assertNotEqual(self._draw(_streams(7, 5, False).rng(text_length)), self._draw(np.random.default_rng([7, 5])))

  def test_streams_do_not_alias_base_streams(self):
    # `default_rng([7, 5, 0])` and `default_rng([7, 2**32 + 5])` (= `[7, 5, 1]`) are the base streams of other rows or
    # equal to `default_rng([7, 5])`, which is why streams are spawned rather than seeded by `[seed, index, id]`.
    self.assertEqual(self._draw(np.random.default_rng([7, 5, 0])), self._draw(np.random.default_rng([7, 5])))
    self.assertEqual(self._draw(np.random.default_rng([7, 5, 1])), self._draw(np.random.default_rng([7, 2**32 + 5])))
    base_streams = [
        self._draw(np.random.default_rng(entropy)) for entropy in ([7, 5], [7, 5, 0], [7, 5, 1], [7, 5, 0, 1])
    ]
    for stream_id in range(1, synthetic_data_processing.NEXT_FREE_STREAM):
      for item in ((), (0,), (1,)):
        self.assertNotIn(self._draw(_streams(7, 5, True).rng(stream_id, *item)), base_streams)
    with self.assertRaisesRegex(ValueError, "Stream ids start at 1"):
      _streams().rng(0)


class SyntheticImageGenerationTest(absltest.TestCase):

  def test_images_follow_the_configured_ranges(self):
    config = _make_config(synthetic_num_images_per_example_range=[0, 3])
    counts = set()
    for index in range(50):
      images = synthetic_data_processing.generate_synthetic_images(_streams(index=index, independent=index % 2), config)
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
    images = synthetic_data_processing.generate_synthetic_images(_streams(), config, largest=True)
    self.assertLen(images, 3)
    for image in images:
      self.assertEqual(image.shape, (480, 640, 3))

  def test_images_are_not_constant_and_load_like_dataset_images(self):
    config = _make_config()
    images = synthetic_data_processing.generate_synthetic_images(_streams(), config)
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
    row = source.generate(0, largest=True)
    self.assertLen(row["image"], 2)
    self.assertEqual(row["image"][0].shape, (480, 640, 3))

  def test_rows_of_the_first_version_are_unchanged(self):
    digests = {}
    for name, overrides in _FIRST_VERSION_CONFIGS.items():
      config = _make_config(**overrides)
      for seed in (0, 3):
        source = synthetic_data_processing.SyntheticMultimodalDataSource(config, seed=seed)
        for index in (0, 1, 7, 12345, 2**32 + 5):
          digests[(name, seed, index)] = _row_digest(source[index])
    self.assertEqual(digests, _FIRST_VERSION_ROW_DIGESTS)

  def test_a_new_modality_does_not_change_text_or_images(self):
    stream_id = synthetic_data_processing.NEXT_FREE_STREAM

    def generate_clip(streams, config, largest):
      del config
      return streams.rng(stream_id).random(16 if largest else int(streams.rng(stream_id + 1).integers(1, 16)))

    clip = synthetic_data_processing.SyntheticModality(
        enabled=lambda config: True, generate=generate_clip, pipeline_column_arg="audio_column"
    )
    for independent in (False, True):
      config = _make_config(synthetic_num_images_per_example_range=[0, 2], synthetic_independent_streams=independent)
      rows = [synthetic_data_processing.SyntheticMultimodalDataSource(config, seed=0)[index] for index in range(4)]
      # The new modality comes before the images, to show that the order of generation does not matter either.
      modalities = synthetic_data_processing._MODALITIES  # pylint: disable=protected-access
      with mock.patch.dict(modalities, {"clip": clip, "image": modalities["image"]}, clear=True):
        source = synthetic_data_processing.SyntheticMultimodalDataSource(config, seed=0)
        self.assertEqual(source.modalities, ["clip", "image"])
        rows_with_clip = [source[index] for index in range(4)]
      for row, row_with_clip in zip(rows, rows_with_clip):
        self.assertEqual(set(row_with_clip), {"prompt", "completion", "image", "clip"})
        self.assertEqual(_row_digest(row), _row_digest(row_with_clip))
      self.assertFalse(np.array_equal(rows_with_clip[0]["clip"][:1], rows_with_clip[1]["clip"][:1]))

  def test_independent_streams_decouple_the_attributes(self):
    def rows(**overrides):
      config = _make_config(synthetic_independent_streams=True, **overrides)
      source = synthetic_data_processing.SyntheticMultimodalDataSource(config, seed=0)
      return [source[index] for index in range(8)]

    base = rows(synthetic_num_images_per_example_range=[1, 2])
    again = rows(synthetic_num_images_per_example_range=[1, 2])
    self.assertEqual([_row_digest(row) for row in base], [_row_digest(row) for row in again])
    self.assertEqual({len(row["image"]) for row in base}, {1, 2})

    # Another count range: the text and the images both rows have are the same.
    more_images = rows(synthetic_num_images_per_example_range=[2, 5])
    self.assertEqual({len(row["image"]) for row in more_images}, {2, 3, 4, 5})
    for row, other in zip(base, more_images):
      self.assertEqual((row["prompt"], row["completion"]), (other["prompt"], other["completion"]))
      _assert_images_equal(self, row["image"], other["image"][: len(row["image"])])

    # Another height range: the text, the counts and the widths are the same, whatever the earlier images.
    taller = rows(synthetic_num_images_per_example_range=[1, 2], synthetic_image_height_range=[500, 900])
    for row, other in zip(base, taller):
      self.assertEqual((row["prompt"], row["completion"]), (other["prompt"], other["completion"]))
      self.assertEqual([image.shape[1] for image in row["image"]], [image.shape[1] for image in other["image"]])
      self.assertTrue(all(500 <= image.shape[0] <= 900 for image in other["image"]))

    # Another max_target_length: the prompt and the images are the same, and the completion starts with the same words.
    longer = rows(synthetic_num_images_per_example_range=[1, 2], max_target_length=128)
    for row, other in zip(base, longer):
      self.assertEqual(row["prompt"], other["prompt"])
      self.assertEqual(row["completion"].split(), other["completion"].split()[:64])
      self.assertLen(other["completion"].split(), 128)
      _assert_images_equal(self, row["image"], other["image"])

    # The first version draws the same attributes from one stream: other rows.
    first_version = synthetic_data_processing.SyntheticMultimodalDataSource(
        _make_config(synthetic_num_images_per_example_range=[1, 2]), seed=0
    )
    self.assertNotEqual(_row_digest(base[0]), _row_digest(first_version[0]))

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
    for text_length_range in ([5, 2], [0, 4], [1, 2, 3], [4]):
      with self.assertRaisesRegex(ValueError, "synthetic_text_length_range must be None or"):
        _make_config(**_TEXT_LENGTH_SFT, synthetic_text_length_range=text_length_range)
    with self.assertRaisesRegex(ValueError, r"synthetic_text_length_range \[8, 65\] exceeds max_target_length=64"):
      _make_config(**_TEXT_LENGTH_SFT, synthetic_text_length_range=[8, 65])
    with self.assertRaisesRegex(ValueError, "synthetic_text_length_distribution"):
      _make_config(**_TEXT_LENGTH_SFT, synthetic_text_length_range=[8, 32], synthetic_text_length_distribution="normal")

  def test_text_length_is_rejected_on_the_static_batch(self):
    # Without multimodal SFT rows, `dataset_type=synthetic` is a static batch of token ids, which has no text length.
    for overrides in (
        {"use_multimodal": False},
        {"use_sft": False},
        {"synthetic_num_images_per_example_range": [0, 0]},
    ):
      with self.assertRaisesRegex(ValueError, "synthetic_text_length_range only applies to synthetic multimodal SFT"):
        _make_config(**{**_TEXT_LENGTH_SFT, "synthetic_text_length_range": [8, 32], **overrides})


class SyntheticTextLengthTest(absltest.TestCase):
  """`synthetic_text_length_range`: completions of a random length in tokens."""

  def _rows(self, num_rows=12, seed=0, **overrides):
    config = _make_config(**{**_TEXT_LENGTH_SFT, "synthetic_num_images_per_example_range": [0, 2], **overrides})
    source = synthetic_data_processing.SyntheticMultimodalDataSource(config, seed=seed)
    return config, source, [source[index] for index in range(num_rows)]

  def _drawn_length(self, config, seed, index):
    rng = _streams(seed, index).rng(synthetic_data_processing.STREAM_TEXT_LENGTH)
    return synthetic_data_processing.draw_synthetic_text_length(rng, config)

  def test_completion_is_the_longest_prefix_within_the_drawn_length(self):
    for independent in (False, True):
      _, _, full_rows = self._rows(synthetic_independent_streams=independent)
      config, source, rows = self._rows(synthetic_independent_streams=independent, synthetic_text_length_range=[4, 48])
      num_tokens = source.num_tokens
      lengths = set()
      for index, (row, full_row) in enumerate(zip(rows, full_rows)):
        # The length only selects words: the prompt, the words and the images of the row are unchanged.
        self.assertEqual(row["prompt"], full_row["prompt"])
        _assert_images_equal(self, row["image"], full_row["image"])
        words, full_words = row["completion"].split(" "), full_row["completion"].split(" ")
        self.assertEqual(words, full_words[: len(words)])
        length = self._drawn_length(config, 0, index)
        self.assertBetween(length, 4, 48)
        self.assertLessEqual(num_tokens(row["completion"]), length)
        self.assertGreater(num_tokens(" ".join(full_words[: len(words) + 1])), length)
        lengths.add(num_tokens(row["completion"]))
      self.assertGreater(len(lengths), 6)

  def test_rows_are_deterministic_and_pickle_without_the_tokenizer(self):
    _, source, rows = self._rows(synthetic_text_length_range=[4, 48])
    _, _, rows_again = self._rows(synthetic_text_length_range=[4, 48])
    _, _, other_seed = self._rows(synthetic_text_length_range=[4, 48], seed=1)
    self.assertEqual([_row_digest(row) for row in rows], [_row_digest(row) for row in rows_again])
    self.assertNotEqual([len(row["completion"]) for row in rows], [len(row["completion"]) for row in other_seed])
    # What a grain worker receives: the source without its tokenizer, which it builds again.
    self.assertIsNotNone(source._tokenizer)  # pylint: disable=protected-access
    worker_source = pickle.loads(pickle.dumps(source))
    self.assertIsNone(worker_source._tokenizer)  # pylint: disable=protected-access
    self.assertEqual([_row_digest(worker_source[index]) for index in range(4)], [_row_digest(row) for row in rows[:4]])

  def test_no_tokenizer_without_a_text_length(self):
    _, source, _ = self._rows()
    self.assertIsNone(source._tokenizer)  # pylint: disable=protected-access

  def test_text_length_does_not_depend_on_the_media(self):
    _, _, rows = self._rows(synthetic_text_length_range=[4, 48])
    _, _, other_media = self._rows(
        synthetic_text_length_range=[4, 48],
        synthetic_num_images_per_example_range=[3, 3],
        synthetic_image_height_range=[100, 120],
    )
    self.assertEqual([row["completion"] for row in rows], [row["completion"] for row in other_media])

  def test_a_completion_has_at_least_one_word(self):
    _, _, rows = self._rows(synthetic_text_length_range=[1, 1])
    self.assertEqual([len(row["completion"].split(" ")) for row in rows], [1] * len(rows))

  def test_largest_row_has_the_longest_text(self):
    _, source, _ = self._rows(num_rows=0, synthetic_text_length_range=[4, 48])
    num_tokens = source.num_tokens(source.generate(0, largest=True)["completion"])
    self.assertBetween(num_tokens, 44, 48)

  def test_length_distributions(self):
    def draws(**overrides):
      config = _make_config(**_TEXT_LENGTH_SFT, max_target_length=1024, **overrides)
      return np.array([self._drawn_length(config, 0, index) for index in range(2000)])

    log_uniform = {"synthetic_text_length_distribution": "log_uniform"}
    self.assertEqual(set(draws(synthetic_text_length_range=[3, 6]).tolist()), {3, 4, 5, 6})
    self.assertEqual(set(draws(synthetic_text_length_range=[3, 6], **log_uniform).tolist()), {3, 4, 5, 6})
    self.assertEqual(set(draws(synthetic_text_length_range=[7, 7], **log_uniform).tolist()), {7})
    # Uniform: half of the lengths below the middle of the range. Log-uniform: half below its geometric mean.
    lengths = draws(synthetic_text_length_range=[10, 1000])
    log_lengths = draws(synthetic_text_length_range=[10, 1000], **log_uniform)
    for sample in (lengths, log_lengths):
      self.assertBetween(sample.min(), 10, 12)
      self.assertBetween(sample.max(), 900, 1000)
    self.assertBetween(np.median(lengths), 450, 560)
    self.assertBetween(np.median(log_lengths), 80, 125)


class SyntheticMultimodalIteratorTest(absltest.TestCase):
  """`dataset_type=synthetic` with `use_sft` and `use_multimodal` trains on synthetic multimodal SFT batches."""

  MAX_TARGET_LENGTH = 512

  def _make_sft_config(self, **overrides):
    """A Gemma4 multimodal SFT config: one image per example, batches made in this process."""
    kwargs = {
        **_TEXT_LENGTH_SFT,
        "per_device_batch_size": 2,
        "max_target_length": self.MAX_TARGET_LENGTH,
        "max_num_images_per_example": 1,
        "grain_worker_count": 0,
        "grain_worker_count_eval": 0,
        **overrides,
    }
    return _make_config(**kwargs)

  def _mesh(self):
    # The global batch size follows the number of devices, so the mesh spans all of them.
    return Mesh(np.array(jax.devices()).reshape(1, -1), ("data", "fsdp"))

  def _assert_multimodal_batch(self, batch, batch_size):
    """Checks a Gemma4 multimodal SFT batch: one preprocessed image per row and a full sequence of tokens."""
    height, width = processor_gemma4.GEMMA4_IMAGE_HEIGHT, processor_gemma4.GEMMA4_IMAGE_WIDTH
    self.assertEqual(batch["images"].shape, (batch_size, 1, height, width, 3))
    self.assertEqual(batch["inputs"].shape, (batch_size, self.MAX_TARGET_LENGTH))
    self.assertEqual(batch["targets"].shape, (batch_size, self.MAX_TARGET_LENGTH))
    soft_tokens = (np.asarray(batch["inputs"]) == processor_gemma4.GEMMA4_TOKEN_PLACEHOLDER).sum(axis=1)
    np.testing.assert_array_equal(soft_tokens, [280] * batch_size)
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

  def test_eval_iterator_reads_different_rows(self):
    config = self._make_sft_config(eval_interval=1, eval_per_device_batch_size=2)
    self.assertEqual(config.global_batch_size_to_load, config.global_batch_size_to_load_eval)
    train_iterator, eval_iterator = input_pipeline_interface.create_data_iterator(config, self._mesh())
    train_batch, eval_batch = next(train_iterator), next(eval_iterator)
    self._assert_multimodal_batch(eval_batch, config.global_batch_size_to_load_eval)
    self.assertFalse(np.array_equal(np.asarray(train_batch["targets"]), np.asarray(eval_batch["targets"])))

  def test_text_length_pads_the_sequences(self):
    config = self._make_sft_config(synthetic_text_length_range=[8, 64])
    batch = next(input_pipeline_interface.create_data_iterator(config, self._mesh())[0])
    full_batch = next(input_pipeline_interface.create_data_iterator(self._make_sft_config(), self._mesh())[0])
    # The same images as without a text length.
    np.testing.assert_array_equal(np.asarray(batch["images"]), np.asarray(full_batch["images"]))
    inputs, targets = np.asarray(batch["inputs"]), np.asarray(batch["targets"])
    non_pad = np.asarray(batch["inputs_segmentation"]) != 0
    trained = np.asarray(batch["targets_segmentation"]) != 0
    lengths = non_pad.sum(axis=1)
    for row in range(inputs.shape[0]):
      length, num_trained = lengths[row], trained[row].sum()
      # The row, then padding to the end of the sequence: pad tokens, which the loss ignores.
      self.assertBetween(length, 280 + 8, self.MAX_TARGET_LENGTH - 1)
      self.assertTrue(non_pad[row, :length].all())
      self.assertEqual(inputs[row, length:].tolist(), [0] * (self.MAX_TARGET_LENGTH - length))
      self.assertEqual(targets[row, length - 1 :].tolist(), [0] * (self.MAX_TARGET_LENGTH - length + 1))
      self.assertFalse(trained[row, length - 1 :].any())
      # The trained tokens are the end of the row: the completion and the tokens the chat format adds to it.
      self.assertBetween(num_trained, 1, 64 + 8)
      self.assertTrue(trained[row, length - 1 - num_trained : length - 1].all())
      # Up to the completion, the row is the one without a text length.
      prefix = length - num_trained
      np.testing.assert_array_equal(inputs[row, :prefix], np.asarray(full_batch["inputs"])[row, :prefix])
    self.assertGreater(len(set(lengths.tolist())), 1)

  def test_largest_row_must_fit_in_the_sequence(self):
    # 280 image tokens and a completion of up to 400 tokens do not fit in 512.
    config = self._make_sft_config(synthetic_text_length_range=[8, 400])
    with self.assertRaisesRegex(ValueError, "largest synthetic row does not fit in max_target_length=512"):
      input_pipeline_interface.create_data_iterator(config, self._mesh())

  def test_no_row_of_an_accepted_text_length_range_is_truncated(self):
    def rejected(max_text_length):
      config = self._make_sft_config(synthetic_text_length_range=[max_text_length, max_text_length])
      try:
        input_pipeline_interface.create_data_iterator(config, self._mesh())
      except ValueError:
        return True
      return False

    # The longest completions accepted: the check runs the longest prompt a row can have, not the prompt of a row.
    self.assertTrue(rejected(150))  # Row 0 fits, rows with a longer prompt do not.
    max_text_length = next(length for length in range(140, 0, -10) if not rejected(length))
    self.assertGreaterEqual(max_text_length, 50)
    config = self._make_sft_config(synthetic_text_length_range=[max_text_length, max_text_length])
    iterator = input_pipeline_interface.create_data_iterator(config, self._mesh())[0]
    lengths = np.concatenate([(np.asarray(next(iterator)["inputs_segmentation"]) != 0).sum(axis=1) for _ in range(40)])
    self.assertLess(lengths.max(), self.MAX_TARGET_LENGTH)

  def test_longest_prompt_exceeds_the_prompts_of_rows(self):
    config = self._make_sft_config(synthetic_text_length_range=[8, 64])
    source = synthetic_data_processing.SyntheticMultimodalDataSource(config, seed=0)
    num_tokens = source.num_tokens
    longest = num_tokens(source.longest_prompt())
    prompts = [num_tokens(source[index]["prompt"]) for index in range(300)]
    self.assertGreater(longest, max(prompts))
    self.assertLess(longest, 2 * max(prompts))

  def test_rows_without_images_are_rejected_when_the_model_cannot_process_them(self):
    # Gemma4's image preprocessing needs at least one image per example.
    config = self._make_sft_config(synthetic_num_images_per_example_range=[0, 1])
    with self.assertRaisesRegex(ValueError, "model_name=gemma4-31b cannot process an example without image"):
      input_pipeline_interface.create_data_iterator(config, self._mesh())

  def test_read_options_reach_the_pipeline_and_do_not_change_the_batches(self):
    def batches(**overrides):
      config = self._make_sft_config(**overrides)
      to_iter_dataset = grain.MapDataset.to_iter_dataset
      with mock.patch.object(grain.MapDataset, "to_iter_dataset", autospec=True, side_effect=to_iter_dataset) as spy:
        iterator = input_pipeline_interface.create_data_iterator(config, self._mesh())[0]
      (read_options,) = [call.kwargs["read_options"] for call in spy.call_args_list]
      return read_options, [{key: np.asarray(value) for key, value in next(iterator).items()} for _ in range(3)]

    # The defaults of the config are those of grain, which the pipeline used before it passed the options.
    default_options, default_batches = batches()
    self.assertEqual(default_options, grain.ReadOptions())
    self.assertEqual((default_options.num_threads, default_options.prefetch_buffer_size), (16, 500))
    options, small_buffer_batches = batches(grain_num_threads=2, grain_prefetch_buffer_size=3)
    self.assertEqual((options.num_threads, options.prefetch_buffer_size), (2, 3))
    for batch, small_buffer_batch in zip(default_batches, small_buffer_batches):
      for key, value in batch.items():
        np.testing.assert_array_equal(value, small_buffer_batch[key], err_msg=key)

  def test_eval_read_options_reach_the_pipeline(self):
    config = self._make_sft_config(
        eval_interval=1, eval_per_device_batch_size=2, grain_num_threads_eval=4, grain_prefetch_buffer_size_eval=5
    )
    to_iter_dataset = grain.MapDataset.to_iter_dataset
    with mock.patch.object(grain.MapDataset, "to_iter_dataset", autospec=True, side_effect=to_iter_dataset) as spy:
      input_pipeline_interface.create_data_iterator(config, self._mesh())
    read_options = [call.kwargs["read_options"] for call in spy.call_args_list]
    self.assertEqual([(o.num_threads, o.prefetch_buffer_size) for o in read_options], [(4, 5), (16, 500)])

  def test_rows_do_not_depend_on_the_number_of_workers(self):
    def batches(grain_worker_count):
      config = self._make_sft_config(synthetic_text_length_range=[8, 64], grain_worker_count=grain_worker_count)
      iterator = input_pipeline_interface.create_data_iterator(config, self._mesh())[0]
      return [{key: np.asarray(value) for key, value in next(iterator).items()} for _ in range(3)]

    for batch, worker_batch in zip(batches(0), batches(2)):
      self.assertEqual(set(batch), set(worker_batch))
      for key, value in batch.items():
        np.testing.assert_array_equal(value, worker_batch[key], err_msg=key)

  def test_text_batch_without_sft_or_images(self):
    for overrides in ({}, {**_MULTIMODAL_SFT, "synthetic_num_images_per_example_range": [0, 0]}):
      config = _make_config(**overrides)
      self.assertFalse(synthetic_data_processing.uses_synthetic_multimodal_data(config))
      train_iterator, _ = input_pipeline_interface.create_data_iterator(config, self._mesh())
      self.assertIsInstance(train_iterator, synthetic_data_processing.SyntheticDataIterator)
      self.assertNotIn("images", next(train_iterator))


if __name__ == "__main__":
  absltest.main()
