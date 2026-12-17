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

"""Unit tests for the Poisson-sampled training data path of DP-SFT (dp_sft_data.py and the SFT data hooks)."""

import functools
import importlib.util
import json
import os
import sys
from unittest import mock

if "xla_force_host_platform_device_count" not in os.environ.get("XLA_FLAGS", ""):
  os.environ["XLA_FLAGS"] = (os.environ.get("XLA_FLAGS", "") + " --xla_force_host_platform_device_count=4").strip()

from absl.testing import absltest
from absl.testing import parameterized
import grain.python as grain
import jax
from jax.sharding import Mesh
from jax.sharding import PartitionSpec as P
from maxtext.configs import pyconfig
from maxtext.input_pipeline import grain_data_processing
from maxtext.input_pipeline import input_pipeline_interface
from maxtext.input_pipeline.protos import example_pb2
from maxtext.trainers.post_train import hooks as post_train_hooks
from maxtext.trainers.post_train.sft import dp_sft
from maxtext.trainers.post_train.sft import dp_sft_data
from maxtext.trainers.post_train.sft import hooks as sft_hooks
from maxtext.utils import maxtext_utils
from tests.utils.test_helpers import get_test_config_path
import numpy as np
import pytest

pytestmark = [pytest.mark.post_training]

_HAS_DP_DEPS = (
    importlib.util.find_spec("jax_privacy") is not None and importlib.util.find_spec("dp_accounting") is not None
)

_KEY = np.arange(1, 9, dtype=np.uint32)
_OTHER_KEY = np.arange(11, 19, dtype=np.uint32)

_TINY_MODEL_OVERRIDES = {
    "run_name": "dp_sft_data_unit_test",
    "enable_checkpointing": False,
    "base_num_decoder_layers": 1,
    "base_emb_dim": 32,
    "base_mlp_dim": 64,
    "base_num_query_heads": 2,
    "base_num_kv_heads": 2,
    "head_dim": 16,
    "vocab_size": 64,
    "max_target_length": 8,
    "max_prefill_predict_length": 4,
    "attention": "dot_product",
    "dtype": "float32",
    "weight_dtype": "float32",
    "scan_layers": False,
    "per_device_batch_size": 1.0,
    "skip_jax_distributed_system": True,
}


@functools.cache
def _init_dp_config_cached(overrides: tuple[tuple[str, object], ...]) -> pyconfig.HyperParameters:
  """Initializes the tiny DP-SFT config once per distinct set of overrides."""
  merged = {
      **_TINY_MODEL_OVERRIDES,
      "hardware": "cpu" if jax.default_backend() == "cpu" else jax.default_backend(),
      "dataset_type": "synthetic",
      "steps": 8,
      "dp_expected_participations": 1.0,
      "dp_expected_batch_size": 6,
      **dict(overrides),
  }
  return pyconfig.initialize([sys.argv[0], get_test_config_path("post_train/sft_dp.yml")], **merged)


def _init_dp_config(**overrides) -> pyconfig.HyperParameters:
  """A tiny DP-SFT config: 8 steps, Poisson batches of 6 examples on average. Configs are read-only and cached."""
  return _init_dp_config_cached(tuple(sorted(overrides.items())))


def _mesh(*axis_names: str) -> Mesh:
  """A mesh of 4 devices: 2 along each of the two given axes."""
  return Mesh(np.array(jax.devices()[:4]).reshape(2, 2), axis_names)


def _poisson_strategy(sampling_prob: float, iterations: int, cycle_length: int = 1):
  """The batch selection strategy of a BandMF plan: (cyclic) Poisson sampling without truncation."""
  from jax_privacy import batch_selection  # pylint: disable=import-outside-toplevel

  return batch_selection.CyclicPoissonSampling(
      sampling_prob,
      iterations,
      cycle_length=cycle_length,
      partition_type=batch_selection.PartitionType.INDEPENDENT,
  )


def _reference_draws(strategy, num_examples: int, key: np.ndarray = _KEY) -> list[np.ndarray]:
  """The index draws the iterator must reproduce: the strategy's own, seeded with the sampler key."""
  return list(strategy.batch_iterator(num_examples, rng=np.random.default_rng(key)))


class _CountingExamples(grain.RandomAccessDataSource):
  """Example `i` is `{"tokens": [i + 1] * 3, "label": i + 1}` (never zero, unlike padding); records every read."""

  def __init__(self, num_examples: int):
    self._num_examples = num_examples
    self.reads = []

  def __len__(self) -> int:
    return self._num_examples

  def __getitem__(self, index):
    self.reads.append(index)
    return {"tokens": np.full((3,), index + 1, dtype=np.int32), "label": np.asarray(index + 1, dtype=np.int32)}


def _make_iterator(strategy, num_examples: int, key: np.ndarray | None = _KEY, **kwargs):
  source = _CountingExamples(num_examples)
  iterator = dp_sft_data.DPPoissonBatchIterator(
      grain.MapDataset.source(source), strategy, _mesh("data", "fsdp"), **kwargs
  )
  if key is not None:
    iterator.set_secret_key(key)
  source.reads.clear()  # The constructor reads example 0 for the (public) shapes.
  return iterator, source


def _labels(iterator, num_batches: int) -> list[list[int]]:
  return [np.asarray(next(iterator)["label"]).tolist() for _ in range(num_batches)]


@absltest.skipUnless(_HAS_DP_DEPS, "jax_privacy and dp_accounting are required for the DP-SFT data path")
class DPPoissonBatchIteratorTest(parameterized.TestCase):
  """Batches are exactly the plan's Poisson draws, padded to one shape, and resumable."""

  @parameterized.named_parameters(
      # About 10 examples per batch out of 500.
      ("poisson", 0.02, 1, 500),
      # About 0.5 examples per batch: most draws are empty.
      ("mostly_empty_draws", 0.005, 1, 100),
      # BandMF: 4 groups of about 125 examples, sampled in turn.
      ("cyclic_poisson", 0.08, 4, 500),
  )
  def test_batches_are_the_strategy_draws_padded_to_one_shape(self, sampling_prob, cycle_length, num_examples):
    strategy = _poisson_strategy(sampling_prob, iterations=40, cycle_length=cycle_length)
    draws = _reference_draws(strategy, num_examples)
    iterator, _ = _make_iterator(strategy, num_examples)

    # One batch size for the whole run: the largest draw, rounded up to the 2 shards of the `data` axis.
    largest_draw = max(len(draw) for draw in draws)
    self.assertGreater(largest_draw, min(len(draw) for draw in draws))
    batch_size = iterator.padded_batch_size
    self.assertEqual(batch_size % 2, 0)
    self.assertBetween(batch_size, max(largest_draw, 2), max(largest_draw, 2) + 1)

    traces = []

    @jax.jit
    def num_real_examples(batch):
      traces.append(None)  # Runs at trace time only.
      return (~batch["is_padding_example"]).sum()

    for step, draw in enumerate(draws):
      batch = next(iterator)
      self.assertEqual(iterator.last_step, step)
      self.assertEqual(set(batch), {"tokens", "label", "is_padding_example"})
      self.assertEqual(batch["tokens"].shape, (batch_size, 3))
      self.assertEqual(batch["label"].shape, (batch_size,))
      self.assertEqual(batch["is_padding_example"].dtype, np.bool_)
      for value in batch.values():
        # Every leaf carries the 1-D spec, which is what Tunix's shard_input compares against.
        self.assertEqual(value.sharding.spec, P("data"))
      # The rows are the drawn examples, in the order drawn, then all-zero padding rows.
      is_padding = np.asarray(batch["is_padding_example"])
      np.testing.assert_array_equal(is_padding, np.arange(batch_size) >= len(draw))
      np.testing.assert_array_equal(np.asarray(batch["label"])[: len(draw)], draw + 1)
      np.testing.assert_array_equal(np.asarray(batch["tokens"])[: len(draw)], np.repeat(draw[:, None] + 1, 3, axis=1))
      self.assertFalse(np.asarray(batch["label"])[len(draw) :].any())
      self.assertFalse(np.asarray(batch["tokens"])[len(draw) :].any())
      self.assertEqual(int(num_real_examples(batch)), draw.size)

    self.assertLen(traces, 1)  # Variable draws, one compiled program.
    # The iterator stops after the steps the privacy accounting covers and does not rewind.
    with self.assertRaises(StopIteration):
      next(iterator)
    self.assertIs(iter(iterator), iterator)
    with self.assertRaises(StopIteration):
      next(iterator)
    self.assertEqual(iterator.get_state()["step"], 40)

  def test_each_drawn_example_is_read_once(self):
    strategy = _poisson_strategy(0.02, iterations=10)
    draws = _reference_draws(strategy, 500)
    iterator, source = _make_iterator(strategy, 500)
    for draw in draws:
      source.reads.clear()
      batch = next(iterator)
      # Each `data` shard lives on 2 devices (the `fsdp` axis), but its rows are read once; nothing else is read.
      self.assertCountEqual(source.reads, draw.tolist())
      for shard in batch["label"].addressable_shards:
        np.testing.assert_array_equal(np.asarray(shard.data), np.asarray(batch["label"])[shard.index])

  def test_batch_size_is_a_multiple_of_the_microbatch_size(self):
    strategy = _poisson_strategy(0.02, iterations=20)
    largest_draw = max(len(draw) for draw in _reference_draws(strategy, 500))
    iterator, _ = _make_iterator(strategy, 500, microbatch_size=6)
    self.assertEqual(iterator.padded_batch_size % 6, 0)
    self.assertBetween(iterator.padded_batch_size, largest_draw, largest_draw + 5)

  def test_resume_continues_the_same_draws(self):
    strategy = _poisson_strategy(0.04, iterations=30, cycle_length=2)
    uninterrupted, _ = _make_iterator(strategy, 500)
    expected = _labels(uninterrupted, 30)

    first, _ = _make_iterator(strategy, 500)
    before = _labels(first, 13)
    state = json.loads(json.dumps(first.get_state()))  # Survives a JSON checkpoint.
    self.assertEqual(state["step"], 13)

    resumed, source = _make_iterator(strategy, 500)
    resumed.set_state(state)
    self.assertEqual(resumed.last_step, 12)
    self.assertEmpty(source.reads)  # Skipped steps are not loaded.
    after = _labels(resumed, 17)
    self.assertEqual(resumed.last_step, 29)
    # No draw is replayed and none is skipped.
    self.assertEqual(before + after, expected)
    with self.assertRaises(StopIteration):
      next(resumed)

  @parameterized.named_parameters(
      ("another_key", {"key": _OTHER_KEY}),
      ("another_training_set_size", {"num_examples": 501}),
      ("another_sampling_probability", {"sampling_prob": 0.05}),
      ("another_number_of_steps", {"iterations": 31}),
  )
  def test_resume_with_different_draws_fails_closed(self, changes):
    setup = {"sampling_prob": 0.04, "iterations": 30, "num_examples": 500, "key": _KEY}
    first, _ = _make_iterator(_poisson_strategy(setup["sampling_prob"], setup["iterations"]), setup["num_examples"])
    _labels(first, 5)
    state = first.get_state()

    setup.update(changes)
    resumed, _ = _make_iterator(
        _poisson_strategy(setup["sampling_prob"], setup["iterations"]), setup["num_examples"], key=setup["key"]
    )
    with self.assertRaisesRegex(ValueError, "saved for different batch draws"):
      resumed.set_state(state)
    self.assertEqual(resumed.get_state()["step"], 0)

  @parameterized.parameters(31, -1, 1.5, True, None)
  def test_resume_with_invalid_step_fails_closed(self, step):
    iterator, _ = _make_iterator(_poisson_strategy(0.04, iterations=30), 500)
    with self.assertRaisesRegex(ValueError, "Invalid DP sampler step"):
      iterator.set_state({**iterator.get_state(), "step": step})

  def test_secret_key_is_required(self):
    iterator, source = _make_iterator(_poisson_strategy(0.04, iterations=30), 500, key=None)
    self.assertIsNone(iterator.padded_batch_size)
    with self.assertRaisesRegex(ValueError, "no secret key"):
      next(iterator)
    with self.assertRaisesRegex(ValueError, "set_secret_key"):
      iterator.set_state({"step": 0, "schedule_check": None})
    self.assertEmpty(source.reads)
    iterator.set_secret_key(_KEY)
    with self.assertRaisesRegex(ValueError, "already set"):
      iterator.set_secret_key(_OTHER_KEY)
    self.assertEqual(_labels(iterator, 1), _labels(_make_iterator(_poisson_strategy(0.04, iterations=30), 500)[0], 1))

  @parameterized.named_parameters(
      ("too_short", np.arange(2, dtype=np.uint32)),
      ("not_uint32", np.arange(8, dtype=np.int64)),
      ("not_1d", np.zeros((2, 4), dtype=np.uint32)),
  )
  def test_weak_or_malformed_keys_are_rejected(self, key):
    iterator, _ = _make_iterator(_poisson_strategy(0.04, iterations=30), 500, key=None)
    with self.assertRaisesRegex(ValueError, "1-D np.uint32 array of at least 4 words"):
      iterator.set_secret_key(key)

  def test_key_is_copied(self):
    strategy = _poisson_strategy(0.04, iterations=30)
    key = _KEY.copy()
    iterator, _ = _make_iterator(strategy, 500, key=key)
    key[:] = 0  # The caller reuses its buffer.
    self.assertEqual(_labels(iterator, 30), _labels(_make_iterator(strategy, 500)[0], 30))

  def test_draws_depend_on_the_key(self):
    strategy = _poisson_strategy(0.04, iterations=30)
    one, _ = _make_iterator(strategy, 500)
    other, _ = _make_iterator(strategy, 500, key=_OTHER_KEY)
    self.assertNotEqual(one.get_state()["schedule_check"], other.get_state()["schedule_check"])
    self.assertNotEqual(_labels(one, 30), _labels(other, 30))

  @parameterized.parameters(0, 1)
  def test_examples_are_read_without_a_thread_pool(self, num_threads):
    strategy = _poisson_strategy(0.04, iterations=5)
    iterator, _ = _make_iterator(strategy, 500, num_threads=num_threads)
    self.assertEqual(_labels(iterator, 5), _labels(_make_iterator(strategy, 500)[0], 5))

  def test_empty_training_set_is_rejected(self):
    with self.assertRaisesRegex(ValueError, "training set is empty"):
      dp_sft_data.DPPoissonBatchIterator(
          grain.MapDataset.range(0), _poisson_strategy(0.04, iterations=5), _mesh("data", "fsdp")
      )

  def test_examples_must_not_define_the_padding_mask(self):
    examples = grain.MapDataset.range(10).map(lambda i: {"is_padding_example": np.zeros((), dtype=np.bool_)})
    with self.assertRaisesRegex(ValueError, "must not have a 'is_padding_example' feature"):
      dp_sft_data.DPPoissonBatchIterator(examples, _poisson_strategy(0.04, iterations=5), _mesh("data", "fsdp"))

  def test_examples_must_have_one_fixed_shape(self):
    examples = grain.MapDataset.range(100).map(lambda i: {"tokens": np.zeros((3 + i % 2,), dtype=np.int32)})
    iterator = dp_sft_data.DPPoissonBatchIterator(examples, _poisson_strategy(1.0, iterations=2), _mesh("data", "fsdp"))
    iterator.set_secret_key(_KEY)
    with self.assertRaisesRegex(ValueError, "one fixed shape"):
      next(iterator)


@absltest.skipUnless(_HAS_DP_DEPS, "jax_privacy and dp_accounting are required for the DP-SFT data path")
class DpSftDatasetTest(parameterized.TestCase):
  """The DP training set is random-access and consistent with the plan's normalizer."""

  def _plan(self, config):
    # An explicit noise multiplier skips calibration, which these tests do not need.
    return dp_sft.build_dp_sft_execution_plan(config, mesh=_mesh("data", "fsdp"), noise_multiplier=1.0)

  def test_synthetic_dataset_matches_the_expected_batch_size(self):
    config = _init_dp_config()
    _, calibration = self._plan(config)
    dataset = dp_sft_data.make_dp_sft_dataset(config, calibration)
    # 8 steps, 1 expected participation, 6 expected examples per batch.
    self.assertLen(dataset, 48)
    example = dataset[5]
    self.assertEqual(
        set(example),
        {"inputs", "inputs_position", "inputs_segmentation", "targets", "targets_position", "targets_segmentation"},
    )
    for name, value in example.items():
      self.assertEqual(value.shape, (config.max_target_length,), name)
      self.assertEqual(value.dtype, np.int32, name)
      np.testing.assert_array_equal(value, dataset[5][name])
    np.testing.assert_array_equal(example["targets"][:-1], example["inputs"][1:])  # Next-token targets.
    self.assertBetween(example["inputs"].min(), 1, config.vocab_size - 1)
    self.assertLess(example["inputs"].max(), config.vocab_size)
    self.assertFalse(np.array_equal(example["inputs"], dataset[6]["inputs"]))

  def test_arrayrecord_examples_are_the_rows_of_the_standard_sft_pipeline(self):
    """Poisson batches draw from exactly the preprocessed examples that non-DP SFT trains on."""
    records = []
    for i in range(12):
      example = example_pb2.Example()
      prompt = f"What is {i} plus {i}? Answer with {'many ' * (i % 4)}words."
      example.features.feature["prompt"].bytes_list.value.append(prompt.encode())
      example.features.feature["completion"].bytes_list.value.append(f"It is {2 * i}.".encode())
      records.append(example.SerializeToString())
    config = _init_dp_config(
        dataset_type="grain",
        grain_file_type="arrayrecord",
        grain_train_files=self.create_tempfile("sft.arrayrecord").full_path,
        train_data_columns=("prompt", "completion"),
        tokenizer_type="huggingface",
        tokenizer_path="src/maxtext/assets/tokenizers/qwen3-tokenizer",
        max_target_length=32,
        enable_data_shuffling=False,
        grain_worker_count=0,
    )
    # Both pipelines below read the same serialized records in place of the ArrayRecord file.
    self.enter_context(mock.patch.object(grain, "ArrayRecordDataSource", return_value=records))
    _, calibration = self._plan(config)

    dataset = dp_sft_data.make_dp_sft_dataset(config, calibration)
    self.assertIsInstance(dataset, grain.MapDataset)
    self.assertLen(dataset, 12)

    # The standard pipeline, unshuffled: batch `b` holds examples 4 * b .. 4 * b + 3 (4 devices, 1 example each).
    mesh = Mesh(maxtext_utils.create_device_mesh(config), config.mesh_axes)
    process_indices = input_pipeline_interface.get_process_loading_real_data(
        config.data_sharding,
        config.global_batch_size_to_load,
        config.global_batch_size_to_train_on,
        config.max_target_length,
        mesh,
    )
    standard_batches = grain_data_processing.make_grain_train_iterator(config, mesh, process_indices)
    num_loss_tokens = []
    for batch_index in range(3):
      batch = {name: np.asarray(value) for name, value in next(standard_batches).items()}
      examples = [dataset[4 * batch_index + row] for row in range(4)]
      self.assertEqual(set(examples[0]), set(batch))
      for name, value in batch.items():
        self.assertEqual(value.shape, (4, 32), name)
        self.assertEqual(examples[0][name].dtype, value.dtype, name)
        np.testing.assert_array_equal(np.stack([example[name] for example in examples]), value, err_msg=name)
      num_loss_tokens.extend(batch["targets_segmentation"].sum(axis=1).tolist())
    # The comparison is not vacuous: every example has completion tokens to learn, and prompts are masked out.
    self.assertGreater(min(num_loss_tokens), 0)
    self.assertLess(max(num_loss_tokens), 32)

  @parameterized.named_parameters(
      ("streaming_hf", {"dataset_type": "hf"}),
      ("parquet", {"dataset_type": "grain", "grain_file_type": "parquet", "grain_train_files": "/data/*.parquet"}),
      (
          "mixture",
          {
              "dataset_type": "grain",
              "grain_file_type": "arrayrecord",
              "grain_train_files": "/data/a*.arrayrecord,0.5;/data/b*.arrayrecord,0.5",
          },
      ),
  )
  def test_training_data_without_random_access_fails_closed(self, overrides):
    config = _init_dp_config(**overrides)
    dp_plan, calibration = self._plan(config)
    with self.assertRaisesRegex(ValueError, "random-access training set"):
      dp_sft_data.make_dp_sft_train_iterator(config, _mesh("data", "fsdp"), dp_plan.batch_selection_strategy, calibration)

  def test_iterator_follows_the_plan(self):
    config = _init_dp_config(dp_microbatch_size=4)
    dp_plan, calibration = self._plan(config)
    iterator = dp_sft_data.make_dp_sft_train_iterator(
        config, _mesh("data", "fsdp"), dp_plan.batch_selection_strategy, calibration
    )
    iterator.set_secret_key(_KEY)
    self.assertEqual(iterator.padded_batch_size % 4, 0)
    draws = _reference_draws(dp_plan.batch_selection_strategy, 48)
    self.assertLen(draws, config.steps)
    dataset = dp_sft_data.make_dp_sft_dataset(config, calibration)
    for draw in draws:
      batch = next(iterator)
      is_padding = np.asarray(batch["is_padding_example"])
      self.assertEqual((~is_padding).sum(), draw.size)
      expected_inputs = np.stack([dataset[int(i)]["inputs"] for i in draw]).reshape(len(draw), config.max_target_length)
      np.testing.assert_array_equal(np.asarray(batch["inputs"])[~is_padding], expected_inputs)
      self.assertFalse(np.asarray(batch["targets_segmentation"])[is_padding].any())  # No loss weight on padding.

  @parameterized.named_parameters(
      # The synthetic set has 6 * 8 / 1 = 48 examples; with a batch-size override it no longer matches.
      ("average_batch_twice_the_normalizer", 96, "average.* 12.0 examples.*dp_expected_batch_size=12"),
      ("average_batch_half_the_normalizer", 24, "average.* 3.0 examples.*dp_expected_participations=2"),
  )
  def test_normalizer_must_match_the_average_poisson_batch(self, num_examples, message):
    config = _init_dp_config()
    dp_plan, calibration = self._plan(config)
    examples = grain.MapDataset.range(num_examples).map(lambda i: {"inputs": np.full((2,), i, dtype=np.int32)})
    with mock.patch.object(dp_sft_data, "make_dp_sft_dataset", return_value=examples):
      with self.assertRaisesRegex(ValueError, message):
        dp_sft_data.make_dp_sft_train_iterator(
            config, _mesh("data", "fsdp"), dp_plan.batch_selection_strategy, calibration
        )

  def test_normalizer_may_differ_from_the_average_batch_by_rounding(self):
    config = _init_dp_config()
    dp_plan, calibration = self._plan(config)
    # 51 examples average 6.375 per batch, which rounds to the configured 6.
    examples = grain.MapDataset.range(51).map(lambda i: {"inputs": np.full((2,), i, dtype=np.int32)})
    with mock.patch.object(dp_sft_data, "make_dp_sft_dataset", return_value=examples):
      iterator = dp_sft_data.make_dp_sft_train_iterator(
          config, _mesh("data", "fsdp"), dp_plan.batch_selection_strategy, calibration
      )
    self.assertIsInstance(iterator, dp_sft_data.DPPoissonBatchIterator)


@absltest.skipUnless(_HAS_DP_DEPS, "jax_privacy and dp_accounting are required for the DP-SFT data path")
class DpSftDataHooksTest(parameterized.TestCase):
  """Under use_dp_sft the SFT hooks feed training from the Poisson sampler and log no batch statistics."""

  def _plan(self, config, mesh):
    return dp_sft.build_dp_sft_execution_plan(config, mesh=mesh, noise_multiplier=1.0)

  def test_training_batches_are_the_plans_poisson_draws(self):
    config = _init_dp_config()
    mesh = _mesh("data", "fsdp")
    dp_plan, calibration = self._plan(config, mesh)
    # The standard (shuffled, fixed-size) training pipeline must not even be built under DP.
    with mock.patch.object(post_train_hooks, "create_data_iterator", side_effect=AssertionError("non-DP pipeline")):
      data_hooks = sft_hooks.SFTDataHooks(config, mesh, None, dp_plan=dp_plan, dp_calibration=calibration)
    self.assertIsInstance(data_hooks.dp_sampler, dp_sft_data.DPPoissonBatchIterator)
    self.assertIs(data_hooks.train_data_iterator, data_hooks.dp_sampler)
    self.assertIsNone(data_hooks.eval_data_iterator)

    with self.assertRaisesRegex(ValueError, "no secret key"):
      data_hooks.load_next_train_batch(None)
    data_hooks.dp_sampler.set_secret_key(_KEY)

    dataset = dp_sft_data.make_dp_sft_dataset(config, calibration)
    draws = _reference_draws(dp_plan.batch_selection_strategy, len(dataset))
    self.assertLen(draws, config.steps)
    for step, draw in enumerate(draws):
      batch = data_hooks.load_next_train_batch(None)
      self.assertIs(batch, data_hooks.train_batch)
      self.assertEqual(data_hooks.dp_sampler.last_step, step)
      is_padding = np.asarray(batch["is_padding_example"])
      self.assertEqual(is_padding.shape, (data_hooks.dp_sampler.padded_batch_size,))
      np.testing.assert_array_equal(is_padding, np.arange(len(is_padding)) >= len(draw))
      for name in ("inputs", "targets", "targets_segmentation"):
        expected = np.zeros((len(is_padding), config.max_target_length), dtype=np.int32)
        expected[: len(draw)] = [dataset[int(i)][name] for i in draw]
        np.testing.assert_array_equal(np.asarray(batch[name]), expected, err_msg=name)

    # After the steps covered by the privacy accounting there is no more data, which ends training.
    self.assertIsNone(data_hooks.load_next_train_batch(None))
    self.assertIsNone(data_hooks.train_batch)

  def test_plan_is_required(self):
    config = _init_dp_config()
    with self.assertRaisesRegex(ValueError, "requires the dp_plan and dp_calibration"):
      sft_hooks.SFTDataHooks(config, _mesh("data", "fsdp"), None)

  def test_evaluation_fails_closed(self):
    config = _init_dp_config(eval_interval=2)
    mesh = _mesh("data", "fsdp")
    dp_plan, calibration = self._plan(config, mesh)
    with self.assertRaisesRegex(ValueError, "Evaluation is not supported yet"):
      sft_hooks.SFTDataHooks(config, mesh, None, dp_plan=dp_plan, dp_calibration=calibration)

  def test_load_balanced_context_parallelism_fails_closed(self):
    config = _init_dp_config()
    self.assertTrue(config.context_parallel_load_balance)
    mesh = _mesh("data", "context")
    dp_plan, calibration = self._plan(config, mesh)
    with self.assertRaisesRegex(ValueError, "Load-balanced context parallelism is not supported yet"):
      sft_hooks.SFTDataHooks(config, mesh, None, dp_plan=dp_plan, dp_calibration=calibration)

  def test_token_count_of_a_private_batch_is_not_reported(self):
    batch = {"targets_segmentation": np.array([[1, 1, 0], [1, 0, 0]])}
    training_hooks = object.__new__(sft_hooks.SFTTrainingHooks)
    training_hooks.config = _init_dp_config()
    self.assertEqual(training_hooks.get_total_weights(batch), 0)
    # Without DP the hook still counts the active tokens.
    training_hooks.config = _init_dp_config(use_dp_sft=False)
    self.assertEqual(training_hooks.get_total_weights(batch), 3)


if __name__ == "__main__":
  absltest.main()
