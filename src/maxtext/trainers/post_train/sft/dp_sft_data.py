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

"""Poisson-sampled training batches for record-level Differentially Private SFT.

The privacy guarantee verified by ``dp_sft.build_dp_sft_execution_plan`` only holds if every training batch is drawn
by the plan's ``batch_selection_strategy`` (cyclic Poisson sampling over a random-access training set). The standard
input pipeline yields shuffled fixed-size batches, which is a different mechanism, so under ``use_dp_sft`` training
batches come from this module instead:

* ``make_dp_sft_dataset`` builds the random-access training set: one training example (one privacy unit) per index.
* ``DPPoissonBatchIterator`` draws each step's example indices from the plan's strategy, loads only those examples,
  pads them with ``dp_sft.pad_dp_batch_to_multiple`` and places the batch on the mesh.

Poisson batches vary in size. To keep the training step compiled once, every batch is padded to the largest draw of
the run, found by generating the run's index draws up front (the default of ``jax_privacy``'s own training loop).
No draw is ever truncated, rejected or redrawn, so the sampling distribution stays the one the accountant assumes.
"""

from collections.abc import Iterator
import concurrent.futures
import functools
import hashlib
import itertools
import math
from typing import Protocol

import grain.python as grain
import jax
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec
from maxtext.configs import pyconfig
from maxtext.input_pipeline import grain_data_processing
from maxtext.trainers.post_train.sft import dp_sft
from maxtext.utils import max_logging
import numpy as np

_EXAMPLE_INDEX_KEY = "example_index"
_PADDING_KEY = "is_padding_example"
_MIN_SECRET_KEY_WORDS = 4  # 128 bits.
# How far the average Poisson batch may be from `dp_expected_batch_size`, which is an integer: rounding, or 5%.
_EXPECTED_BATCH_SIZE_TOLERANCE = 0.05


class BatchSelectionStrategy(Protocol):
  """Structural type of ``jax_privacy.batch_selection.BatchSelectionStrategy``, an optional dependency."""

  def batch_iterator(self, num_examples: int, rng: np.random.Generator) -> Iterator[np.ndarray]:
    ...


class DPPoissonBatchIterator:
  """Yields one fixed-shape Poisson-sampled training batch per DP-SFT step.

  Each batch is a dict of global ``jax.Array``s with the features of the dataset's examples plus
  ``is_padding_example``, a boolean ``[batch]`` mask of the padding rows, which are all-zero. Every array has
  ``padded_batch_size`` rows split over ``batch_axis_name``. Batch ``t`` holds the examples that the batch selection
  strategy draws at step ``t``, in the order drawn.

  Every process runs the same index draws from the same secret key and loads only the rows held by its own devices, so
  the processes of a multi-host run assemble one global batch without communicating.

  Attributes:
    padded_batch_size: Number of rows of every batch: the largest draw of the run, rounded up to a multiple of the
      batch mesh axis (and of the microbatch size). ``None`` until ``set_secret_key``. It depends on the secret draws,
      as do compiled shapes, step time and memory use: none of them are part of the DP release.
    last_step: Step of the batch most recently returned (``None`` before the first one).
  """

  def __init__(
      self,
      dataset: grain.MapDataset,
      batch_selection_strategy: BatchSelectionStrategy,
      mesh: jax.sharding.Mesh,
      *,
      batch_axis_name: str = "data",
      microbatch_size: int | None = None,
      num_threads: int = 16,
  ):
    """Initializes the iterator; it yields nothing until ``set_secret_key`` is called.

    Args:
      dataset: Random-access training set whose element ``i`` is training example ``i`` as a dict of fixed-shape
        arrays. One element is one privacy unit and fills one batch row.
      batch_selection_strategy: ``dp_plan.batch_selection_strategy`` of the plan the run is accounted with.
      mesh: Device mesh of the training step.
      batch_axis_name: Mesh axis the examples of a batch are split over; the ``batch_axis_name`` of the plan.
      microbatch_size: ``dp_microbatch_size`` of the plan; the batch size is kept a multiple of it.
      num_threads: Number of threads reading the examples of a batch.
    """
    if len(dataset) == 0:
      raise ValueError("The DP training set is empty.")
    self._dataset = dataset
    self._batch_selection_strategy = batch_selection_strategy
    self._sharding = NamedSharding(mesh, PartitionSpec(batch_axis_name))
    self._batch_size_multiple = math.lcm(mesh.shape[batch_axis_name], microbatch_size or 1)
    self._num_threads = num_threads
    # Shapes and dtypes are the same for every example and are not private.
    self._example_spec = {
        name: (np.shape(value), np.asarray(value).dtype) for name, value in self._read_example(0).items()
    }
    if _PADDING_KEY in self._example_spec:
      raise ValueError(f"Training examples must not have a {_PADDING_KEY!r} feature; the batch padding mask uses it.")
    self._secret_key: np.ndarray | None = None
    self._schedule_check: str | None = None
    self._num_steps = 0
    self._step = 0
    self._remaining_draws: Iterator[np.ndarray] | None = None
    self.padded_batch_size: int | None = None
    self.last_step: int | None = None

  def _read_example(self, index: int) -> dict[str, np.ndarray]:
    """Reads training example ``index``."""
    example = self._dataset[index]
    if example is None:
      # Grain returns None for filtered-out elements; the Poisson draws assume every index is an example.
      raise ValueError(f"The DP training set has no example at index {index}; it must not filter examples.")
    return example

  def _index_draws(self, key: np.ndarray) -> Iterator[np.ndarray]:
    """Example indices of every step of the run: the same sequence for the same key, in every process."""
    return self._batch_selection_strategy.batch_iterator(len(self._dataset), rng=np.random.default_rng(key))

  def set_secret_key(self, key: np.ndarray) -> None:
    """Seeds the batch selection; required before the first batch.

    Privacy amplification by sampling only holds while the draws stay hidden. The key must therefore come from
    secret entropy (never from a config seed), be identical in every process, and never be logged or exported.

    Args:
      key: 1-D ``np.uint32`` array of at least 4 words (128 bits).
    """
    key = np.asarray(key)
    if key.dtype != np.uint32 or key.ndim != 1 or key.size < _MIN_SECRET_KEY_WORDS:
      raise ValueError(
          f"The DP sampler key must be a 1-D np.uint32 array of at least {_MIN_SECRET_KEY_WORDS} words, got "
          f"dtype={key.dtype}, shape={key.shape}."
      )
    if self._secret_key is not None:
      raise ValueError("The DP sampler key is already set; it cannot change during a run.")
    key = key.copy()  # The caller's buffer may change later; the draws must not.
    # Generating the index draws of the whole run is cheap (no example is read) and gives the one batch size that
    # fits every draw, plus a commitment to the schedule that `set_state` checks before resuming.
    digest = hashlib.sha256()
    num_steps, largest_draw = 0, 0
    for indices in self._index_draws(key):
      num_steps += 1
      largest_draw = max(largest_draw, len(indices))
      digest.update(len(indices).to_bytes(8, "little"))
      digest.update(np.asarray(indices, dtype=np.int64).tobytes())
    multiple = self._batch_size_multiple
    self._secret_key = key
    self._num_steps = num_steps
    self._schedule_check = digest.hexdigest()
    self.padded_batch_size = max(math.ceil(largest_draw / multiple), 1) * multiple
    max_logging.log(f"DP-SFT: every Poisson training batch is padded to {self.padded_batch_size} examples.")

  def get_state(self) -> dict[str, int | str | None]:
    """JSON-serializable progress for checkpoints.

    Returns:
      ``step``: the number of batches handed out, i.e. the step of the next batch. ``schedule_check``: a one-way
      commitment to the index draws of the whole run (``None`` before ``set_secret_key``). It holds no key material,
      but like the key it belongs in internal checkpoints only.
    """
    return {"step": self._step, "schedule_check": self._schedule_check}

  def set_state(self, state: dict[str, int | str | None]) -> None:
    """Resumes from ``get_state`` of an earlier run, so that the next batch is the one of step ``state["step"]``.

    The draws of the skipped steps are regenerated from the key without reading any example.

    Args:
      state: The saved state. ``set_secret_key`` must have been called with the key of the run that saved it.

    Raises:
      ValueError: If the key is not set, or if the index draws are not those of the run that saved ``state`` (another
        key, training set size or batch selection strategy): resuming would break the privacy accounting.
    """
    if self._secret_key is None:
      raise ValueError("Call set_secret_key() before set_state().")
    if state["schedule_check"] != self._schedule_check:
      raise ValueError(
          "The DP sampler state was saved for different batch draws (another sampler key, training set size or batch"
          " selection strategy). Resuming would break the privacy accounting."
      )
    step = state["step"]
    if isinstance(step, bool) or not isinstance(step, int) or not 0 <= step <= self._num_steps:
      raise ValueError(f"Invalid DP sampler step {step!r}; expected an int in [0, {self._num_steps}].")
    self._step = step
    self._remaining_draws = None
    self.last_step = step - 1 if step > 0 else None

  def __iter__(self) -> "DPPoissonBatchIterator":
    # Does not rewind: the position is training progress and may have been restored from a checkpoint.
    return self

  def __next__(self) -> dict[str, jax.Array]:
    key, batch_size = self._secret_key, self.padded_batch_size
    if key is None or batch_size is None:
      raise ValueError("The DP sampler has no secret key; call set_secret_key() before drawing batches.")
    if self._remaining_draws is None:
      self._remaining_draws = itertools.islice(self._index_draws(key), self._step, None)
    indices = next(self._remaining_draws, None)
    if indices is None:
      raise StopIteration
    batch = self._load_batch(indices, batch_size)
    self.last_step = self._step
    self._step += 1
    return batch

  def _load_batch(self, indices: np.ndarray, batch_size: int) -> dict[str, jax.Array]:
    """Loads the examples at ``indices`` into a batch of ``batch_size`` rows on the mesh."""
    # Pad the drawn indices rather than the loaded examples, so that a process only reads the rows its devices hold.
    padded = dp_sft.pad_dp_batch_to_multiple({_EXAMPLE_INDEX_KEY: indices}, batch_size)
    example_indices, is_padding = padded[_EXAMPLE_INDEX_KEY], padded[_PADDING_KEY]
    if len(is_padding) != batch_size:
      raise RuntimeError(
          f"A Poisson draw of {len(indices)} examples exceeds the padded batch size {batch_size}: the batch selection"
          " strategy did not reproduce the draws it was sized with."
      )

    @functools.cache
    def load_rows(start: int, stop: int) -> dict[str, np.ndarray]:
      """Rows ``[start, stop)`` of the batch; cached because several devices can hold the same rows."""
      real_rows = np.flatnonzero(~is_padding[start:stop])
      indices_to_read = example_indices[start:stop][real_rows].tolist()
      if self._num_threads > 1 and len(indices_to_read) > 1:
        with concurrent.futures.ThreadPoolExecutor(self._num_threads) as executor:
          examples = list(executor.map(self._read_example, indices_to_read))
      else:
        examples = [self._read_example(index) for index in indices_to_read]
      rows = {name: np.zeros((stop - start, *shape), dtype) for name, (shape, dtype) in self._example_spec.items()}
      for row, example in zip(real_rows, examples, strict=True):
        for name, (shape, _) in self._example_spec.items():
          value = np.asarray(example[name])
          if value.shape != shape:
            raise ValueError(f"Training examples must have one fixed shape: {name!r} is {value.shape}, not {shape}.")
          rows[name][row] = value
      rows[_PADDING_KEY] = is_padding[start:stop]
      return rows

    def make_global_array(name: str, shape: tuple[int, ...]) -> jax.Array:
      def load_shard(index: tuple[slice, ...] | None) -> np.ndarray:
        start, stop, _ = (index[0] if index else slice(None)).indices(batch_size)
        return load_rows(start, stop)[name]

      return jax.make_array_from_callback((batch_size, *shape), self._sharding, load_shard)

    batch = {name: make_global_array(name, shape) for name, (shape, _) in self._example_spec.items()}
    batch[_PADDING_KEY] = make_global_array(_PADDING_KEY, ())
    return batch


def _synthetic_sft_example(index: int, *, max_target_length: int, vocab_size: int) -> dict[str, np.ndarray]:
  """A random-token training example in the format of the SFT input pipeline; a function of ``index`` only."""
  tokens = np.random.default_rng(index).integers(1, vocab_size, size=max_target_length + 1, dtype=np.int32)
  position = np.arange(max_target_length, dtype=np.int32)
  segmentation = np.ones(max_target_length, dtype=np.int32)
  return {
      "inputs": tokens[:-1],
      "inputs_position": position,
      "inputs_segmentation": segmentation,
      "targets": tokens[1:],
      "targets_position": position,
      "targets_segmentation": segmentation,
  }


def make_dp_sft_dataset(
    config: pyconfig.HyperParameters, dp_calibration: dp_sft.MaxTextDPCalibration
) -> grain.MapDataset:
  """Builds the random-access training set of a DP-SFT run: element ``i`` is training example ``i``, ready to batch.

  ``dataset_type=grain`` with one ArrayRecord source goes through the Grain SFT pipeline (chat template,
  tokenization, prompt masking, padding to ``max_target_length``, target shift) up to, but excluding, shuffling and
  batching. ``dataset_type=synthetic`` gives random-token examples for tests and benchmarks, as many as make the
  average Poisson batch equal to ``dp_expected_batch_size``.

  Args:
    config: MaxText configuration with ``use_dp_sft=True``.
    dp_calibration: Calibration summary from ``dp_sft.build_dp_sft_execution_plan``.

  Returns:
    A ``grain.MapDataset`` of per-example feature dicts.

  Raises:
    ValueError: If the configured training data is not random-access.
  """
  if config.dataset_type == "synthetic":
    num_examples = round(
        dp_calibration.expected_batch_size * dp_calibration.iterations / dp_calibration.expected_participations
    )
    example_fn = functools.partial(
        _synthetic_sft_example, max_target_length=config.max_target_length, vocab_size=config.vocab_size
    )
    return grain.MapDataset.range(num_examples).map(example_fn)

  is_mixture = bool(config.grain_train_mixture_config_path) or ";" in config.grain_train_files
  if config.dataset_type != "grain" or config.grain_file_type != "arrayrecord" or is_mixture:
    raise ValueError(
        "use_dp_sft=True draws Poisson batches from a random-access training set: use dataset_type='grain' with"
        " grain_file_type='arrayrecord' and a single file pattern in grain_train_files (no mixture), or"
        f" dataset_type='synthetic'. Got dataset_type={config.dataset_type!r},"
        f" grain_file_type={config.grain_file_type!r}, grain_train_files={config.grain_train_files!r}."
    )
  # `elastic=True` is the pre-batch form of the Grain pipeline: a MapDataset with one global index, not sharded by
  # host, since every process draws the same global batch and reads its own rows of it.
  dataset = grain_data_processing.get_datasets(
      config.grain_train_files,
      config.grain_file_type,
      shuffle=False,
      shuffle_seed=config.data_shuffle_seed,
      shuffle_buffer_size=config.grain_shuffle_buffer_size,
      num_epoch=1,
      dataloading_host_index=0,
      dataloading_host_count=1,
      grain_worker_count=0,
      grain_num_threads=config.grain_num_threads,
      grain_prefetch_buffer_size=config.grain_prefetch_buffer_size,
      grain_data_source_max_workers=config.grain_data_source_max_workers,
      mixture_config_path=config.grain_train_mixture_config_path,
      elastic=True,
      hf_access_token=config.hf_access_token,
  )
  return grain_data_processing.sft_preprocessing_pipeline(
      dataset,
      config,
      config.train_data_columns,
      config.tokenize_train_data,
      grain_worker_count=0,
      grain_per_worker_buffer_size=config.grain_per_worker_buffer_size,
      elastic=True,
  )


def make_dp_sft_train_iterator(
    config: pyconfig.HyperParameters,
    mesh: jax.sharding.Mesh,
    batch_selection_strategy: BatchSelectionStrategy,
    dp_calibration: dp_sft.MaxTextDPCalibration,
) -> DPPoissonBatchIterator:
  """Builds the training batch iterator of a DP-SFT run from its execution plan.

  Args:
    config: MaxText configuration with ``use_dp_sft=True``.
    mesh: Device mesh of the training step.
    batch_selection_strategy: ``dp_plan.batch_selection_strategy`` from ``dp_sft.build_dp_sft_execution_plan``.
    dp_calibration: Calibration summary returned with that plan.

  Returns:
    The iterator; call ``set_secret_key`` on it before the first batch.

  Raises:
    ValueError: If the training data is not random-access, or if the average Poisson batch over this training set
      does not match the ``dp_expected_batch_size`` that clipped gradient sums are divided by.
  """
  dataset = make_dp_sft_dataset(config, dp_calibration)
  iterator = DPPoissonBatchIterator(
      dataset,
      batch_selection_strategy,
      mesh,
      microbatch_size=config.dp_microbatch_size,
      num_threads=config.grain_num_threads,
  )
  # The plan samples with a probability set by the config alone, so the batch size follows from the training set
  # size. The normalizer is a public config constant (the training set size is private under add-or-remove-one
  # adjacency), so the two can only be checked against each other; a mismatch scales every update by their ratio.
  expected_batch_size = dp_calibration.expected_batch_size
  average_batch_size = dp_calibration.expected_participations * len(dataset) / dp_calibration.iterations
  tolerance = max(0.5, _EXPECTED_BATCH_SIZE_TOLERANCE * expected_batch_size)
  if abs(average_batch_size - expected_batch_size) > tolerance:
    raise ValueError(
        f"Poisson batches over this training set average dp_expected_participations * num_examples / steps ="
        f" {average_batch_size:.1f} examples, but gradients are normalized by dp_expected_batch_size ="
        f" {expected_batch_size}. Set dp_expected_batch_size={max(round(average_batch_size), 1)}, or"
        f" dp_expected_participations={expected_batch_size * dp_calibration.iterations / len(dataset):.6g} to keep"
        " the batch size."
    )
  return iterator
