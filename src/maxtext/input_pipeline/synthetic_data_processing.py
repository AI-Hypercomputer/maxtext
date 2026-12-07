# Copyright 2023–2025 Google LLC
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

"""Input pipeline for synthetic dataset.

`SyntheticDataIterator` is the static batch of random token ids text training runs on. `SyntheticMultimodalDataSource`
is its multimodal counterpart at the dataset level: rows of random text (of random length) and random media (images of
random size and count) in the raw form a real multimodal SFT dataset provides, so the same model-specific processing
turns them into training batches.

`make_synthetic_data_iterator` picks between the two: multimodal SFT (`use_sft` and `use_multimodal`) trains on
`SyntheticMultimodalDataSource` rows, everything else on `SyntheticDataIterator`.
"""

from collections.abc import Callable, Sequence
import dataclasses
import math
from typing import Any

from absl import logging
import grain.python as grain
import numpy as np

import jax
import jax.numpy as jnp


from maxtext.input_pipeline import data_processing_utils
from maxtext.input_pipeline import grain_data_processing
from maxtext.input_pipeline import input_pipeline_utils
from maxtext.input_pipeline import multihost_dataloading
from maxtext.configs import pyconfig
from maxtext.utils.diloco_sharding import reshape_first_axis_with_diloco
from maxtext.utils import sharding


def _make_packed_segment_ids(batch_size: int, seq_len: int, max_segments_per_seq: int) -> jnp.ndarray:
  """Creates synthetic segment IDs simulating packed sequences.

  Splits each sequence into a random number (2..max_segments_per_seq) of
  varying-length segments, assigning each a sequential integer segment ID
  starting from 1 via a fully vectorized JAX implementation.

  Args:
    batch_size: Number of sequences.
    seq_len: Total sequence length.
    max_segments_per_seq: Maximum number of segments per sequence (>= 2).

  Returns:
    Integer array [batch_size, seq_len] with sequential segment IDs starting at 1.
  """
  if max_segments_per_seq < 2 or seq_len < 2:
    return jnp.ones((batch_size, seq_len), dtype=jnp.int32)

  max_segs = min(max_segments_per_seq, seq_len)
  # Pin threefry2x32: base.yml defaults prng_impl="unsafe_rbg", whose HLO rng-bit-generator
  # partitions per shard on Pathways TPU and diverges between shard_mode="auto" and "explicit".
  key = jax.random.key(42, impl="threefry2x32")
  k1, k2 = jax.random.split(key, 2)

  # Sample random number of segments per row in [2, max_segs].
  n_segs = jax.random.randint(k1, shape=(batch_size, 1), minval=2, maxval=max_segs + 1)
  num_splits = n_segs - 1

  # Assign random uniform scores to positions 1..seq_len-1 and rank them.
  scores = jax.random.uniform(k2, shape=(batch_size, seq_len - 1))
  ranks = jnp.argsort(jnp.argsort(scores, axis=-1), axis=-1)

  # A position is a split boundary if its rank < num_splits for that row.
  split_mask = ranks < num_splits

  # Position 0 is always the start of segment 1.
  first_pos = jnp.ones((batch_size, 1), dtype=jnp.bool_)
  is_boundary = jnp.concatenate([first_pos, split_mask], axis=-1)

  # Cumulative sum across sequence length gives sequential segment IDs: 1, 2, ...
  return jnp.cumsum(is_boundary, axis=-1, dtype=jnp.int32)


def _pad_replica_blocks(rows: jnp.ndarray, num_replicas: int, batch_size: int) -> jnp.ndarray:
  """Zero-pads each replica's block of `rows` to `batch_size` rows.

  Args:
    rows: Array [num_replicas * logical_batch_size, ...] holding the rows of each replica consecutively.
    num_replicas: Number of data replicas.
    batch_size: Rows per replica after padding (>= logical_batch_size).

  Returns:
    Array [num_replicas * batch_size, ...]; replica i's rows start at row i * batch_size, followed by zero rows.
  """
  logical_batch_size = rows.shape[0] // num_replicas
  if logical_batch_size == batch_size:
    return rows
  blocks = rows.reshape(num_replicas, logical_batch_size, *rows.shape[1:])
  blocks = jnp.pad(blocks, [(0, 0), (0, batch_size - logical_batch_size)] + [(0, 0)] * (rows.ndim - 1))
  return blocks.reshape(num_replicas * batch_size, *rows.shape[1:])


class SyntheticDataIterator:
  """Creates a synthetic data iterator for performance testing work"""

  data_generator: Callable[..., dict[str, Any]]
  batch: dict[str, Any]

  def __init__(self, config, mesh, is_training: bool = True):
    self.mesh = mesh
    self.config = config
    self.is_training = is_training
    rules = None if is_training else config.logical_axis_rules_for_eval
    data_pspec_shardings = sharding.get_input_data_sharding(config, mesh, rules=rules)
    # Generate the (static) synthetic batch once, directly in its sharded layout. Building it unsharded on
    # local_devices()[0] each step cost 1.5-12 GiB of HBM on that device and stalled step 0 on 512+ chips.
    mesh_ctx = jax.set_mesh(self.mesh) if isinstance(self.mesh, jax.sharding.Mesh) else self.mesh
    with mesh_ctx:
      self.data_generator = jax.jit(
          SyntheticDataIterator.raw_generate_synthetic_data,
          in_shardings=(),
          out_shardings=data_pspec_shardings,
          static_argnums=(0, 1),
      )
      self.batch = self.data_generator(self.config, is_training)  # pylint: disable=not-callable
      jax.block_until_ready(self.batch)

  def reset(self):
    pass  # Synthetic data is stateless; nothing to reset.

  def __iter__(self):
    return self

  def __next__(self):
    return self.batch

  @staticmethod
  def raw_generate_synthetic_data(config: pyconfig.HyperParameters, is_training: bool = True):
    """Generates a single batch of synthetic data"""
    batch_size = config.global_batch_size_to_load if is_training else config.global_batch_size_to_load_eval
    # When several data replicas share this process (threaded DiLoCo), `global_batch_size_to_load` is one replica's
    # batch. Build the batch of all replicas and keep this replica's rows, so replica i gets the same rows as replica i
    # of SPMD DiLoCo, which splits one global batch along its first axis. With one replica this is the full batch.
    replica_index, num_replicas = input_pipeline_utils.get_data_replica(config)
    all_replicas_batch_size = batch_size * num_replicas
    # With a constant-global-batch `elastic_global_batch_size_mode`, only the logical rows carry data: they are generated
    # exactly as they would be for the unpadded batch of the full job, so a padded run trains on the same rows, and
    # the rows beyond them are zero with zero segmentation, which the loss masks out.
    logical_batch_size = batch_size
    if is_training and config.logical_global_batch_size_to_load is not None:
      logical_batch_size = min(config.logical_global_batch_size_to_load, batch_size)
    # Generate the logical rows of every replica with the shapes the unpadded full job uses, so they are bit-identical
    # to its rows, then zero-pad each replica's block to `batch_size` rows (segmentation 0 masks the padding rows).
    logical_rows = logical_batch_size * num_replicas
    # Pin threefry2x32: base.yml defaults prng_impl="unsafe_rbg", whose HLO rng-bit-generator
    # partitions per shard on Pathways TPU and diverges between shard_mode="auto" and "explicit".
    tokens = jax.random.randint(
        jax.random.key(0, impl="threefry2x32"),
        (logical_rows, config.max_target_length + 1),
        0,
        config.vocab_size,
        dtype=jnp.int32,
    )
    tokens = _pad_replica_blocks(tokens, num_replicas, batch_size)

    sequence_positions = jnp.arange(0, config.max_target_length + 1, dtype=jnp.int32).reshape(1, -1)
    batch_positions = jnp.broadcast_to(sequence_positions, (all_replicas_batch_size, config.max_target_length + 1))
    if config.packing:
      segmentation = _make_packed_segment_ids(
          logical_rows,
          config.max_target_length,
          config.max_segments_per_seq,
      )
      segmentation = _pad_replica_blocks(segmentation, num_replicas, batch_size)
    else:
      segmentation = jnp.ones((all_replicas_batch_size, config.max_target_length), dtype=jnp.int32)
    rows = slice(replica_index * batch_size, (replica_index + 1) * batch_size)
    tokens, batch_positions, segmentation = tokens[rows], batch_positions[rows], segmentation[rows]
    if logical_batch_size < batch_size:
      segmentation = segmentation.at[logical_batch_size:].set(0)

    output = {}
    output["inputs"] = tokens[:, :-1]
    output["inputs_position"] = batch_positions[:, :-1]
    output["inputs_segmentation"] = segmentation
    output["targets"] = tokens[:, 1:]
    output["targets_position"] = batch_positions[:, 1:]
    output["targets_segmentation"] = segmentation
    if config.enable_diloco:
      output = reshape_first_axis_with_diloco(config.num_diloco_replicas, output)
    return output


class PlaceHolderDataIterator:
  """Creates a place holder synthetic data iterator for loading on subset of hosts"""

  def __init__(self, config: pyconfig.HyperParameters, mesh, is_training: bool = True):
    self.mesh = mesh
    dataset = PlaceHolderDataIterator.get_place_holder_synthetic_data(config, is_training=is_training)
    self.data_generator = multihost_dataloading.MultiHostDataLoadIterator(dataset, self.mesh)

  def __iter__(self):
    return self.data_generator

  def __next__(self):
    return next(self.data_generator)

  def reset(self):
    pass

  @staticmethod
  def get_place_holder_synthetic_data(config: pyconfig.HyperParameters, is_training: bool = True):
    """fill negative value in synthetic data

    Args:
      config: hyperparameters, used for the loaded batch size and the sequence length.
      is_training: whether this placeholder stands in for the train iterator. The eval
        iterator loads `global_batch_size_to_load_eval` rows instead, and every host has
        to contribute the same number of rows to the global batch.
    """
    global_batch_size_to_load = config.global_batch_size_to_load if is_training else config.global_batch_size_to_load_eval
    batch_size = global_batch_size_to_load // jax.process_count()
    neg_ones = np.full((batch_size, config.max_target_length), -1, dtype=np.int32)
    batch = {
        "inputs": neg_ones,
        "inputs_position": neg_ones,
        "inputs_segmentation": neg_ones,
        "targets": neg_ones,
        "targets_position": neg_ones,
        "targets_segmentation": neg_ones,
    }

    def infinite_iterator():
      while True:
        yield batch

    return infinite_iterator()


########## Multimodal synthetic dataset

# The dataset is infinite in practice; grain's index sampler only needs an upper bound.
_NUM_SYNTHETIC_RECORDS = 10_000_000_000
# Words of random letters stand in for text: tokenized by any tokenizer, they contain no special tokens.
_PROMPT_WORDS = 24
_MIN_WORD_LENGTH, _MAX_WORD_LENGTH = 2, 8
# Initial guess of the tokens per random word, for the search of `_longest_prefix_within`. Only the number of search
# steps depends on it, never the result.
_TOKENS_PER_WORD_GUESS = 3.0
# Number of random words among which `longest_prompt` looks for the word with the most tokens.
_LONGEST_PROMPT_SAMPLE_WORDS = 2048

# Ids of the RNG streams of a row, one per attribute (see `RowStreams`). Never reuse or renumber an id: rows would
# change. A new attribute (a new modality, ...) takes the next free id.
STREAM_TEXT_LENGTH = 1
STREAM_PROMPT_WORD_LENGTHS = 2
STREAM_PROMPT_LETTERS = 3
STREAM_COMPLETION_WORD_LENGTHS = 4
STREAM_COMPLETION_LETTERS = 5
STREAM_IMAGE_COUNT = 6
STREAM_IMAGE_HEIGHT = 7
STREAM_IMAGE_WIDTH = 8
STREAM_IMAGE_PIXELS = 9
NEXT_FREE_STREAM = 10
# The attributes that existed before the streams: without `synthetic_independent_streams` they share the base stream.
_BASE_STREAM_ATTRIBUTES = frozenset(range(STREAM_PROMPT_WORD_LENGTHS, STREAM_IMAGE_PIXELS + 1))


class RowStreams:
  """The RNG streams of row `index`: every attribute of a row is a pure function of `(seed, index)`.

  `rng(stream_id, *item)` is the generator of one attribute (`stream_id`, one of the `STREAM_*` ids), and within it of
  one item (e.g. the index of an image), seeded by `SeedSequence([seed, index], spawn_key=(stream_id, *item))`. The
  draws of an attribute therefore depend on nothing but its own settings: changing the range of another attribute,
  enabling a new one or changing the number of items leaves them untouched.

  The exception keeps the rows of existing configs unchanged. Unless `independent` (`synthetic_independent_streams`),
  the attributes of `_BASE_STREAM_ATTRIBUTES` all share the base stream `default_rng([seed, index])`, consumed in the
  order of the calls (prompt words, completion words, then the images: count, and height, width and pixels of each). In
  that layout a draw depends on the earlier ones: the image sizes change with the range of the image count or with
  `max_target_length` (the number of completion words). Attributes outside that set always have their own stream.
  """

  def __init__(self, seed: int, index: int, independent: bool):
    self._entropy = [seed, int(index)]
    # `default_rng([seed, index])` is `SeedSequence([seed, index])` with an empty spawn key, a stream no spawn key
    # gives.
    self._base = None if independent else np.random.default_rng(self._entropy)

  def rng(self, stream_id: int, *item: int) -> np.random.Generator:
    if stream_id < 1:
      raise ValueError(f"Stream ids start at 1, got {stream_id}.")
    if self._base is not None and stream_id in _BASE_STREAM_ATTRIBUTES:
      return self._base
    return np.random.default_rng(np.random.SeedSequence(self._entropy, spawn_key=(stream_id, *item)))


def draw_synthetic_text_length(rng: np.random.Generator, config, largest: bool = False) -> int:
  """Draws the completion length of one example in tokens, from `synthetic_text_length_range`.

  An integer of the inclusive range `[min, max]`: uniform
  (`synthetic_text_length_distribution=uniform`), or `floor(exp(u))` with `u` uniform over `[log(min), log(max + 1))`
  (`log_uniform`: the probability of `n` is proportional to `log((n + 1) / n)`, so there are as many examples between 10
  and 100 tokens as between 100 and 1000). With `largest`, the maximum of the range.
  """
  min_length, max_length = config.synthetic_text_length_range
  if largest:
    return max_length
  if config.synthetic_text_length_distribution == "log_uniform":
    length = int(math.exp(rng.uniform(math.log(min_length), math.log(max_length + 1))))
    return min(max(length, min_length), max_length)  # exp(log(x)) may round across an integer.
  return int(rng.integers(min_length, max_length + 1))


def generate_synthetic_images(streams: RowStreams, config, largest: bool = False) -> list[np.ndarray]:
  """Draws the images of one example: random uint8 RGB arrays of shape (H, W, 3) of random size and count.

  The count, height and width (independent, so any aspect ratio) are uniform over the inclusive
  `synthetic_num_images_per_example_range` and `synthetic_image_{height,width}_range`. With `largest`, every range
  yields its maximum (the largest example the config can produce).
  """
  min_images, max_images = config.synthetic_num_images_per_example_range
  min_height, max_height = config.synthetic_image_height_range
  min_width, max_width = config.synthetic_image_width_range
  if largest:
    min_images, min_height, min_width = max_images, max_height, max_width
  images = []
  for item in range(int(streams.rng(STREAM_IMAGE_COUNT).integers(min_images, max_images + 1))):
    height = int(streams.rng(STREAM_IMAGE_HEIGHT, item).integers(min_height, max_height + 1))
    width = int(streams.rng(STREAM_IMAGE_WIDTH, item).integers(min_width, max_width + 1))
    # `rng.bytes` is the fastest way to fill the pixels.
    pixels = streams.rng(STREAM_IMAGE_PIXELS, item).bytes(height * width * 3)
    images.append(np.frombuffer(pixels, dtype=np.uint8).reshape(height, width, 3))
  return images


@dataclasses.dataclass(frozen=True)
class SyntheticModality:
  """A media modality of the synthetic rows.

  Attributes:
    enabled: `config -> bool`, whether rows of this config hold media of the modality.
    generate: `(streams, config, largest) -> the media of one example`, in the raw form a real dataset provides them
      (uint8 RGB arrays for images). It draws each attribute from its own stream, `streams.rng(stream_id, *item)`, with
      stream ids of its own (see `NEXT_FREE_STREAM`). With `largest`, every range yields its maximum.
    pipeline_column_arg: the argument of `vision_sft_preprocessing_pipeline` that takes the column of the modality.
    can_be_empty: `config -> bool`, whether some rows of this config hold no media of the modality (an empty list).
  """

  enabled: Callable[[Any], bool]
  generate: Callable[[RowStreams, Any, bool], Any]
  pipeline_column_arg: str
  can_be_empty: Callable[[Any], bool] = lambda config: False


# The media modalities by name; the row of an example holds each modality's media under the modality name. A new
# modality (video, audio, ...) is one more entry here, with knobs and stream ids of its own.
_MODALITIES: dict[str, SyntheticModality] = {
    "image": SyntheticModality(
        enabled=lambda config: config.synthetic_num_images_per_example_range[1] > 0,
        generate=generate_synthetic_images,
        pipeline_column_arg="image_column",
        can_be_empty=lambda config: config.synthetic_num_images_per_example_range[0] == 0,
    ),
}


def synthetic_modalities(config) -> list[str]:
  """The media modalities `SyntheticMultimodalDataSource` generates for `config`: the enabled ones of `_MODALITIES`.

  None without `use_multimodal`. Images are enabled when `synthetic_num_images_per_example_range` allows at least one.
  """
  if not config.use_multimodal:
    return []
  return [name for name, modality in _MODALITIES.items() if modality.enabled(config)]


class SyntheticMultimodalDataSource(grain.RandomAccessDataSource):
  """A synthetic multimodal SFT dataset: rows of random text and random media, like the rows of a real dataset.

  Each row holds a `prompt` and a `completion` of random words and, per modality of `synthetic_modalities(config)`,
  the media of the example under the modality name (e.g. `image`: a list of uint8 RGB arrays). The model-specific
  processing (chat format, tokenization, media preprocessing) is left to the consuming pipeline, exactly as for a real
  dataset. Row `index` is a pure function of `(seed, index)`, so every host and worker produces the same row for the
  same index; see `RowStreams` for how its attributes are drawn.

  By default the completion has enough words to fill any `max_target_length` once tokenized and truncated. With
  `synthetic_text_length_range` it is cut to the length drawn for the row (`draw_synthetic_text_length`), in tokens of
  the run's tokenizer: the longest prefix of the completion words with at most that many tokens, and at least one
  word. The pipeline then pads the rest of the sequence, as it does for a short row of a real dataset. The length only
  selects among the words of the row, so the prompt, the words and the media are the same with and without it.
  """

  TEXT_COLUMNS = ("prompt", "completion")

  def __init__(self, config, seed: int):
    self.config = config
    self.seed = seed
    self.modalities = synthetic_modalities(config)
    if not self.modalities:
      raise ValueError(
          "SyntheticMultimodalDataSource needs a media modality: use_multimodal with a"
          " synthetic_num_images_per_example_range that allows images."
      )
    # The tokenizer measuring completions (the pipeline's own, without BOS/EOS), built on first use in each process.
    self._tokenizer = None

  def __getstate__(self):
    # Grain workers build their own tokenizer.
    return {**self.__dict__, "_tokenizer": None}

  def __len__(self):
    return _NUM_SYNTHETIC_RECORDS

  @staticmethod
  def _words(lengths_rng: np.random.Generator, letters_rng: np.random.Generator, num_words: int) -> str:
    # With a stream each, the first words do not depend on `num_words`.
    lengths = lengths_rng.integers(_MIN_WORD_LENGTH, _MAX_WORD_LENGTH + 1, size=num_words)
    letters = letters_rng.integers(ord("a"), ord("z") + 1, size=int(lengths.sum()), dtype=np.uint8).tobytes().decode()
    starts = np.concatenate([[0], np.cumsum(lengths)[:-1]])
    return " ".join(letters[start : start + length] for start, length in zip(starts, lengths))

  def num_tokens(self, text: str) -> int:
    if self._tokenizer is None:
      self._tokenizer, _ = data_processing_utils.get_tokenizer_and_pad_id(self.config, add_bos=False, add_eos=False)
    return len(self._tokenizer.encode(text))

  def _longest_prefix_within(self, words: Sequence[str], max_tokens: int) -> int:
    """The largest `k` such that the first `k` of `words`, joined by spaces, have at most `max_tokens` tokens.

    The token count of a prefix grows with `k`, by a near constant number of tokens per word, so the search
    interpolates instead of bisecting: a few tokenizations of about `max_tokens` tokens each.
    """
    # Invariant: tokens(low) <= max_tokens < tokens(high). A word has at least one token, which bounds `high`.
    low, high = 0, min(len(words), max_tokens) + 1
    guess = round(max_tokens / _TOKENS_PER_WORD_GUESS)
    while high - low > 1:
      guess = min(max(guess, low + 1), high - 1)
      num_tokens = self.num_tokens(" ".join(words[:guess]))
      if num_tokens <= max_tokens:
        low = guess
      else:
        high = guess
      guess += math.floor((max_tokens - num_tokens) * guess / num_tokens)
    return low

  def longest_prompt(self) -> str:
    """A prompt with at least as many tokens as the prompt of any row.

    The word with the most tokens of a sample of random words, `_PROMPT_WORDS` times: a prompt of a row has more
    tokens only if its words average more tokens than the heaviest word of the sample.
    """
    streams = RowStreams(self.seed, 0, independent=True)
    sample = self._words(
        streams.rng(STREAM_PROMPT_WORD_LENGTHS), streams.rng(STREAM_PROMPT_LETTERS), _LONGEST_PROMPT_SAMPLE_WORDS
    ).split(" ")
    # `max` keeps the first of the heaviest words.
    return " ".join([max(sample, key=self.num_tokens)] * _PROMPT_WORDS)

  def generate(self, index: int, largest: bool = False) -> dict[str, Any]:
    """Row `index`; with `largest`, with every range at its maximum (the largest row the config can produce)."""
    config = self.config
    streams = RowStreams(self.seed, index, independent=config.synthetic_independent_streams)
    row = {
        "prompt": self._words(streams.rng(STREAM_PROMPT_WORD_LENGTHS), streams.rng(STREAM_PROMPT_LETTERS), _PROMPT_WORDS),
        "completion": self._words(
            streams.rng(STREAM_COMPLETION_WORD_LENGTHS), streams.rng(STREAM_COMPLETION_LETTERS), config.max_target_length
        ),
    }
    for name in self.modalities:
      row[name] = _MODALITIES[name].generate(streams, config, largest)
    if config.synthetic_text_length_range is not None:
      text_length = draw_synthetic_text_length(streams.rng(STREAM_TEXT_LENGTH), config, largest)
      words = row["completion"].split(" ")
      row["completion"] = " ".join(words[: max(self._longest_prefix_within(words, text_length), 1)])
    return row

  def __getitem__(self, index):
    return self.generate(index)


def uses_synthetic_multimodal_data(config) -> bool:
  """Whether `dataset_type=synthetic` means synthetic multimodal SFT rows rather than the static batch of token ids."""
  return bool(config.use_sft and synthetic_modalities(config))


def _synthetic_multimodal_dataloader(source, dataset, config, is_training, grain_worker_count):
  """`dataset`, rows of `source`, through the pipeline of real multimodal SFT datasets."""
  return grain_data_processing.vision_sft_preprocessing_pipeline(
      dataset,
      config,
      data_columns=source.TEXT_COLUMNS,
      grain_worker_count=grain_worker_count,
      grain_per_worker_buffer_size=(
          config.grain_per_worker_buffer_size if is_training else config.grain_per_worker_buffer_size_eval
      ),
      is_eval=not is_training,
      **{_MODALITIES[name].pipeline_column_arg: name for name in source.modalities},
  )


def _first_batch_of(row, source, config, is_training):
  """The first batch of a dataset of copies of `row`, processed in this process."""
  rows = [row] * data_processing_utils.get_local_batch_size(config, is_eval=not is_training)
  dataloader = _synthetic_multimodal_dataloader(
      source, grain.MapDataset.source(rows), config, is_training, grain_worker_count=0
  )
  return next(iter(dataloader))


def check_synthetic_rows_without_media(source: SyntheticMultimodalDataSource, config, is_training: bool = True):
  """Raises if the config draws rows without media of a modality and the model's pipeline cannot process them.

  Whether an example without, say, an image is supported depends on the model's processor, so the check runs such a
  row through the pipeline itself, once and in this process.
  """
  for name in source.modalities:
    if not _MODALITIES[name].can_be_empty(config):
      continue
    row = {**source.generate(0), name: []}
    try:
      _first_batch_of(row, source, config, is_training)
    except Exception as error:
      raise ValueError(
          f"The multimodal SFT pipeline of model_name={config.model_name} cannot process an example without {name}"
          f" ({type(error).__name__}: {error}), and this config draws such examples: every synthetic example needs at"
          f" least one {name} (for images, synthetic_num_images_per_example_range=[1, ...])."
      ) from error


def check_largest_synthetic_row_fits(source: SyntheticMultimodalDataSource, config, is_training: bool = True):
  """Raises if the largest row of `synthetic_text_length_range` does not fit in `max_target_length`.

  A row is the chat format, the prompt, the placeholder tokens of its media and the completion; what exceeds
  `max_target_length` is cut off the completion, which would silently change the configured text lengths. How many
  tokens the media and the chat format take depends on the model, so the check runs the largest row (the longest
  completion, the most media, of the largest size, with `source.longest_prompt()`, which no prompt exceeds) through
  the pipeline itself, once and in this process, and requires that padding is left. Prompts are shorter than the
  longest one (about 65 tokens instead of 143 with Gemma 4's tokenizer), so the check also rejects ranges that come
  that close to `max_target_length`. It can miss an overflow: a model may give more tokens to a smaller image (another
  aspect ratio).
  """
  row = {**source.generate(0, largest=True), "prompt": source.longest_prompt()}
  batch = _first_batch_of(row, source, config, is_training)
  # `inputs_segmentation` is 0 exactly on padding.
  num_tokens = int(np.asarray(batch["inputs_segmentation"])[0].astype(bool).sum())
  if num_tokens >= config.max_target_length:
    raise ValueError(
        f"The largest synthetic row does not fit in max_target_length={config.max_target_length}: the longest prompt"
        f" ({source.num_tokens(row['prompt'])} tokens), the media"
        f" (up to synthetic_num_images_per_example_range[1]={config.synthetic_num_images_per_example_range[1]} images)"
        f" and a completion of synthetic_text_length_range[1]={config.synthetic_text_length_range[1]} tokens fill the"
        " whole sequence, so completions would be truncated. Lower synthetic_text_length_range or the media ranges,"
        " or raise max_target_length."
    )
  logging.info("The largest synthetic row has %d tokens (max_target_length=%d).", num_tokens, config.max_target_length)


def make_synthetic_multimodal_iterator(config, mesh, is_training: bool = True):
  """Iterates over multimodal SFT batches of `SyntheticMultimodalDataSource` rows.

  The rows go through `vision_sft_preprocessing_pipeline`, the pipeline of real multimodal SFT datasets, so batches
  have the model's own chat format, tokenization and media preprocessing. The dataset is infinite: each host reads its
  own share of the rows, and train and eval read different rows.
  """
  source = SyntheticMultimodalDataSource(config, seed=config.data_shuffle_seed + (0 if is_training else 1))
  check_synthetic_rows_without_media(source, config, is_training=is_training)
  if config.synthetic_text_length_range is not None:
    check_largest_synthetic_row_fits(source, config, is_training=is_training)
  dataset = grain.MapDataset.source(source)[jax.process_index() :: jax.process_count()]
  dataloader = _synthetic_multimodal_dataloader(
      source,
      dataset,
      config,
      is_training,
      grain_worker_count=config.grain_worker_count if is_training else config.grain_worker_count_eval,
  )
  return multihost_dataloading.MultiHostDataLoadIterator(dataloader, mesh)


def make_synthetic_data_iterator(config, mesh, is_training: bool = True):
  """The iterator of `dataset_type=synthetic`: multimodal SFT rows when the config trains on them, else token ids."""
  if uses_synthetic_multimodal_data(config):
    return make_synthetic_multimodal_iterator(config, mesh, is_training=is_training)
  return SyntheticDataIterator(config, mesh, is_training=is_training)
