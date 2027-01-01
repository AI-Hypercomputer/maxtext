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

"""Tests for grain data processing."""

import functools
import os
from pathlib import Path
import pickle
import shutil
import subprocess
import sys
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest import mock
import json
import numpy as np

from absl.testing import absltest
from absl.testing import parameterized
import jax
import jax.numpy as jnp
import grain.python as grain
import pytest
from unittest.mock import patch
from jax.sharding import Mesh
from jax.experimental import mesh_utils

from maxtext.configs import pyconfig
from maxtext.common import grain_utility
from maxtext.input_pipeline import arrayrecord_utils
from maxtext.input_pipeline import data_processing_utils
from maxtext.input_pipeline import grain_data_processing
from maxtext.input_pipeline import input_pipeline_utils
from maxtext.input_pipeline import input_pipeline_interface
from maxtext.input_pipeline import multihost_dataloading
from maxtext.utils import elastic_utils
from maxtext.utils.globals import MAXTEXT_ASSETS_ROOT
from maxtext.common.gcloud_stub import is_decoupled
from orbax.checkpoint import v1 as ocp
from tests.utils.test_helpers import get_test_base_output_directory, get_test_config_path, get_test_dataset_path
from tests.utils.test_helpers import get_test_local_output_directory


# Every grain worker is a subprocess that re-imports the whole stack, so the setup mixins load in-process by
# default; GrainArrayRecordMultiprocessingTest keeps explicit worker-subprocess coverage.
_TEST_GRAIN_WORKER_COUNT = 0
# Tests only check batch shapes/determinism; shorter sequences pack (and tokenize) fewer documents per batch.
_TEST_MAX_TARGET_LENGTH = 64


class TestTfdsTfrecordPathFallback:
  """Tests TFrecord path construction without reading a dataset."""

  def test_construct_tfds_tfrecord_path(self):
    with patch.object(grain_data_processing.max_logging, "log") as log:
      assert (
          grain_data_processing.construct_tfds_tfrecord_path("  gs://maxtext-dataset/  ", "c4/en:3.0.1", "train")
          == "gs://maxtext-dataset/c4/en/3.0.1/*-train.tfrecord-*"
      )
      log.assert_called_once_with(
          "Automatically constructed Grain TFRecord path from TFDS configuration: "
          "gs://maxtext-dataset/c4/en/3.0.1/*-train.tfrecord-*"
      )

  def test_missing_derived_path_reports_pattern(self, tmp_path):
    pattern = str(tmp_path / "c4/en/3.0.1/*-train.tfrecord-*")

    with pytest.raises(FileNotFoundError, match=r"No files found matching pattern: .*\*-train\.tfrecord-\*"):
      grain_data_processing.find_data_files(pattern)


class MakeElasticIteratorLogicalBatchSizeTest(unittest.TestCase):
  """Tests logical-to-physical batch padding and state checkpointing in `_make_elastic_iterator`."""

  def _dataset(self):
    return (
        grain.MapDataset.range(1000)
        .map(lambda i: {"inputs": np.full((4,), i + 1, np.int32), "inputs_segmentation": np.ones((4,), np.int32)})
        .repeat(None)
    )

  @staticmethod
  def _cfg(physical, logical):
    return SimpleNamespace(
        global_batch_size_to_load=physical,
        logical_global_batch_size_to_load=logical,
        grain_num_threads=1,
        grain_prefetch_buffer_size=1,
        packing=False,
        use_tunix_gradient_accumulation=False,
        gradient_accumulation_steps=1,
    )

  @staticmethod
  def _read_step(shards):
    """Reads one batch from each shard and separates real from zero-segmentation rows."""
    batches = [next(it) for it in shards]
    rows = [(int(r[0]), bool(np.any(s != 0))) for b in batches for r, s in zip(b["inputs"], b["inputs_segmentation"])]
    return batches, sorted(val for val, is_real in rows if is_real), sum(not is_real for _, is_real in rows)

  def test_non_divisible_colocated_shards_and_resize_state_round_trip(self):
    # Simulates 4 x v5e-32 (32 hosts, L=P=128) <-> 3 x v5e-32 (24 hosts, L=128, P=192; 128 % 24 == 8 != 0).
    def make_shards(physical, count):
      make_it = functools.partial(
          grain_data_processing._make_elastic_iterator,  # pylint: disable=protected-access
          self._dataset(),
          self._cfg(physical, 128),
          lambda dataset: dataset,
          shard_count=count,
      )
      return [iter(make_it(shard_index=h)) for h in range(count)]

    shards_24, shards_32 = make_shards(192, 24), make_shards(128, 32)
    self.addCleanup(lambda: [it.close() for it in shards_24 + shards_32])

    for step in range(2):
      batches, real_ids, zero_rows = self._read_step(shards_24)
      self.assertTrue(all(b["inputs"].shape == (8, 4) for b in batches))
      self.assertEqual((real_ids, zero_rows), (list(range(step * 128 + 1, (step + 1) * 128 + 1)), 64))
      self.assertTrue(all(it.get_state() == {"global_next_index": (step + 1) * 128} for it in shards_24))

    # Scale up to 32 hosts (plain `ElasticIterator` fast path), then scale down to 24 hosts + non-multiple offset.
    for it in shards_32:
      it.set_state(shards_24[0].get_state())
    _, real_ids_32, zero_rows_32 = self._read_step(shards_32)
    self.assertEqual((real_ids_32, zero_rows_32), (list(range(257, 385)), 0))
    self.assertEqual(shards_32[0].get_state(), {"global_next_index": 384})

    for start_index in (384, 10):
      for it in shards_24:
        it.set_state({"global_next_index": start_index})
      _, real_ids, zero_rows = self._read_step(shards_24)
      self.assertEqual((real_ids, zero_rows), (list(range(start_index + 1, start_index + 129)), 64))
      self.assertEqual(shards_24[0].get_state(), {"global_next_index": start_index + 128})

  def test_remote_iterator_with_non_divisible_colocated_shards(self):
    preprocessing_fn = functools.partial(
        grain_data_processing._make_elastic_iterator,  # pylint: disable=protected-access
        config=self._cfg(18, 16),
        preprocessing_fn=lambda dataset: dataset,
    )
    remote_iterators = _make_colocated_remote_iterators(
        self, lambda dataloading_host_index, dataloading_host_count: self._dataset(), preprocessing_fn, (18, 4)
    )

    batches, real_ids, zero_rows = self._read_step([it.iterator for it in remote_iterators])
    self.assertTrue(all(b["inputs"].shape == (6, 4) for b in batches))
    self.assertEqual((real_ids, zero_rows), (list(range(1, 17)), 2))
    self.assertTrue(all(it.iterator.get_state() == {"global_next_index": 16} for it in remote_iterators))

  def test_make_grain_train_iterator_end_to_end_constant_padded_mode(self):
    live_devices = list(jax.devices())
    num_live = len(live_devices)
    if num_live < 2:
      if not sys.executable:
        self.skipTest("Needs >= 2 devices.")
      self.assertNotEqual(os.environ.get("_MAXTEXT_CONSTANT_PADDED_SUBPROC"), "1")
      env = {
          **os.environ,
          "_MAXTEXT_CONSTANT_PADDED_SUBPROC": "1",
          "JAX_PLATFORMS": "cpu",
          "XLA_FLAGS": f"{os.environ.get('XLA_FLAGS', '')} --xla_force_host_platform_device_count=2".strip(),
          "PYTHONPATH": os.pathsep.join(filter(None, [*sys.path, os.environ.get("PYTHONPATH", "")])),
      }
      cmd = [sys.executable, os.path.abspath(__file__), f"{type(self).__name__}.{self._testMethodName}"]
      res = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)
      self.assertEqual(res.returncode, 0, f"stdout:\n{res.stdout}\nstderr:\n{res.stderr}")
      return

    ar_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "assets/local_datasets/c4_en_dataset_minimal/c4/en/3.0.1/c4-train.array_record-00000-of-00008",
    )
    all_devices = live_devices + [mock.MagicMock(slice_index=99)]
    with (
        mock.patch("jax.devices", return_value=all_devices),
        mock.patch.object(elastic_utils, "ensure_elastic_manager_initialized"),
        mock.patch.object(elastic_utils, "live_devices", return_value=live_devices),
    ):
      config = pyconfig.initialize(
          [sys.argv[0], get_test_config_path()],
          run_name="test_constant_padded_grain",
          base_output_directory=get_test_local_output_directory(),
          enable_checkpointing=False,
          enable_single_controller=True,
          elastic_enabled=True,
          elastic_global_batch_size_mode="constant_padded",
          per_device_batch_size=1.0,
          dataset_type="grain",
          grain_file_type="arrayrecord",
          grain_train_files=ar_path,
          grain_use_elastic_iterator=True,
          grain_worker_count=0,
          enable_data_shuffling=False,
          packing=False,
          tokenizer_path=os.path.join(MAXTEXT_ASSETS_ROOT, "tokenizers", "tokenizer.default"),
          max_target_length=16,
          mesh_axes=["data"],
          logical_axis_rules=[["batch", "data"]],
          data_sharding=["data"],
      )

    self.assertGreater(config.global_batch_size_to_load, config.logical_global_batch_size_to_load)
    mesh = Mesh(mesh_utils.create_device_mesh((num_live,), live_devices), config.mesh_axes)
    process_indices = input_pipeline_interface.get_process_loading_real_data(
        config.data_sharding,
        config.global_batch_size_to_load,
        config.global_batch_size_to_train_on,
        config.max_target_length,
        mesh,
    )
    with mock.patch.object(elastic_utils, "live_devices", return_value=live_devices):
      train_iter = grain_data_processing.make_grain_train_iterator(config, mesh, process_indices)
    self.addCleanup(train_iter.close)

    batch = next(train_iter)
    self.assertEqual(batch["inputs"].shape, (config.global_batch_size_to_load, config.max_target_length))
    in_zero = jnp.all(batch["inputs_segmentation"] == 0, axis=-1)
    tgt_zero = jnp.all(batch["targets_segmentation"] == 0, axis=-1)
    self.assertEqual(int(jnp.sum(~in_zero)), config.logical_global_batch_size_to_load)
    self.assertEqual(int(jnp.sum(in_zero)), config.global_batch_size_to_load - config.logical_global_batch_size_to_load)
    self.assertTrue(bool(jnp.array_equal(in_zero, tgt_zero)))
    self.assertEqual(
        train_iter.local_iterator.get_state(), {"global_next_index": config.logical_global_batch_size_to_load}
    )


class GrainBaseProcessingTest:
  """Base mixin with test_train_ds for all grain data processing tests.

  Does not inherit from unittest.TestCase to prevent the test runner from
  discovering and executing it directly. Concrete subclasses must also inherit
  from unittest.TestCase (or a subclass thereof).
  """

  @property
  def train_iter(self):
    cache_key = f"_cached_train_iter_{self.__class__.__name__}"
    if not hasattr(self.__class__, cache_key):
      setattr(
          self.__class__,
          cache_key,
          grain_data_processing.make_grain_train_iterator(self.config, self.mesh, self.process_indices),
      )
    return getattr(self.__class__, cache_key)

  def test_train_ds(self):
    expected_shape = [jax.device_count(), self.config.max_target_length]
    # For training we pack multiple short examples in one example.
    # *_position and *_segmentation indicate the boundaries.
    batch = next(self.train_iter)
    self.assertEqual(
        {k: list(v.shape) for k, v in batch.items()},
        {
            "inputs": expected_shape,
            "inputs_position": expected_shape,
            "inputs_segmentation": expected_shape,
            "targets": expected_shape,
            "targets_position": expected_shape,
            "targets_segmentation": expected_shape,
        },
    )


class GrainDeterminismMixin:
  """Mixin with determinism tests. Mix into format base classes, not variant subclasses.

  Variant subclasses should inherit only from the setup mixin and GrainBaseProcessingTest
  so that they pick up test_train_ds but not these determinism tests.
  """

  def test_batch_determinism(self):
    batch1 = next(self.train_iter)
    train_iter = grain_data_processing.make_grain_train_iterator(self.config, self.mesh, self.process_indices)
    batch2 = next(train_iter)
    self.assertTrue((batch1["inputs"] == batch2["inputs"]).all())
    self.assertTrue((batch1["targets"] == batch2["targets"]).all())
    self.assertTrue((batch1["inputs_segmentation"] == batch2["inputs_segmentation"]).all())
    self.assertTrue((batch1["targets_segmentation"] == batch2["targets_segmentation"]).all())
    self.assertTrue((batch1["inputs_position"] == batch2["inputs_position"]).all())
    self.assertTrue((batch1["targets_position"] == batch2["targets_position"]).all())

  def test_for_loop_repeatable(self):
    def get_first_batch(iterator):
      batch = None
      for batch in iterator:
        break
      return batch

    train_batch1 = get_first_batch(self.train_iter)
    train_batch2 = get_first_batch(self.train_iter)
    self.assertTrue((train_batch1["inputs"] == train_batch2["inputs"]).all())  # pytype: disable=unsupported-operands
    self.assertTrue((train_batch1["targets"] == train_batch2["targets"]).all())  # pytype: disable=unsupported-operands


class _GrainArrayRecordSetup:
  """Private setup mixin for ArrayRecord tests: provides setUp and _make_config.

  No test methods here — inherit this alongside GrainBaseProcessingTest (and
  optionally GrainDeterminismMixin) to compose the desired test surface.
  """

  @classmethod
  def setUpClass(cls):
    """Common setup for ArrayRecord format

    Runs once per class: the cached train iterator in GrainBaseProcessingTest is class-level, so per-test config/mesh
    rebuilds were pure overhead.
    """
    super().setUpClass()
    temp_dir = tempfile.gettempdir()
    decoupled = is_decoupled()

    if decoupled:
      dataset_root = get_test_dataset_path()
      grain_train_files = os.path.join(
          dataset_root,
          "c4",
          "en",
          "3.0.1",
          "c4-train.array_record-00000-of-00008",
      )
      base_output_directory = get_test_base_output_directory()
    else:
      grain_train_files = os.path.join(
          temp_dir,
          "gcsfuse",
          "array-record",
          "c4",
          "en",
          "3.0.1",
          "c4-train.array_record-00000-of-01024",
      )
      base_output_directory = "gs://max-experiments/"

    config_file = get_test_config_path()
    cls.config = pyconfig.initialize(
        [sys.argv[0], config_file],
        per_device_batch_size=1,
        run_name="test",
        mesh_axes=["data"],
        logical_axis_rules=[["batch", "data"]],
        data_sharding=["data"],
        base_output_directory=base_output_directory,
        dataset_type="grain",
        grain_train_files=grain_train_files,
        grain_worker_count=_TEST_GRAIN_WORKER_COUNT,
        tokenizer_path=os.path.join(MAXTEXT_ASSETS_ROOT, "tokenizers", "tokenizer.default"),
        enable_checkpointing=False,
        max_target_length=_TEST_MAX_TARGET_LENGTH,
    )
    cls.mesh_shape_1d = (len(jax.devices()),)
    cls.mesh = Mesh(mesh_utils.create_device_mesh(cls.mesh_shape_1d), cls.config.mesh_axes)
    cls.process_indices = input_pipeline_interface.get_process_loading_real_data(
        cls.config.data_sharding,
        cls.config.global_batch_size_to_load,
        cls.config.global_batch_size_to_train_on,
        cls.config.max_target_length,
        cls.mesh,
    )

  @classmethod
  def _make_config(cls, **overrides):
    """Re-initialize config with base params, applying any overrides."""
    kwargs = {
        "per_device_batch_size": 1,
        "run_name": "test",
        "mesh_axes": ["data"],
        "logical_axis_rules": [["batch", "data"]],
        "data_sharding": ["data"],
        "base_output_directory": cls.config.base_output_directory,
        "dataset_type": "grain",
        "grain_train_files": cls.config.grain_train_files,
        "grain_worker_count": _TEST_GRAIN_WORKER_COUNT,
        "tokenizer_path": os.path.join(MAXTEXT_ASSETS_ROOT, "tokenizers", "tokenizer.default"),
        "enable_checkpointing": False,
        "max_target_length": _TEST_MAX_TARGET_LENGTH,
        **overrides,
    }
    return pyconfig.initialize([sys.argv[0], get_test_config_path()], **kwargs)


class TestGrainArrayRecordDataSource:
  """Tests ArrayRecord data source construction and `grain_reader_options` handling."""

  @pytest.mark.parametrize(
      ("grain_reader_options", "expected_reader_options"),
      [
          ("", None),
          (
              "footer_prefetch_bytes:4M, index_storage_option:in_memory",
              {"footer_prefetch_bytes": "4M", "index_storage_option": "in_memory"},
          ),
          ("index_storage_option:offloaded", {"index_storage_option": "offloaded"}),
      ],
  )
  def test_reader_options_passed_to_arrayrecord_reader(self, grain_reader_options, expected_reader_options):
    arrayrecord_utils.clear_arrayrecord_metadata_cache()
    map_dataset = mock.MagicMock()
    fake_source = mock.MagicMock()
    fake_source.__len__.return_value = 3
    with (
        mock.patch.object(grain_data_processing, "find_data_files", return_value=["data.arrayrecord"]),
        mock.patch.object(grain_data_processing.grain, "ArrayRecordDataSource", return_value=fake_source) as data_source,
        mock.patch.object(grain_data_processing.grain.MapDataset, "source", return_value=map_dataset),
    ):
      grain_data_processing.get_datasets(
          "data.arrayrecord",
          "arrayrecord",
          shuffle=False,
          shuffle_seed=0,
          shuffle_buffer_size=1,
          num_epoch=1,
          dataloading_host_index=0,
          dataloading_host_count=1,
          grain_worker_count=0,
          grain_num_threads=1,
          grain_prefetch_buffer_size=1,
          grain_data_source_max_workers=1,
          grain_reader_options=grain_reader_options,
          elastic=True,
      )
      loader = arrayrecord_utils.ColocatedArrayRecordDatasetLoader(
          data_file_pattern="data.arrayrecord", reader_options=expected_reader_options
      )
      loader.count_local_shards(0, 1)

    assert data_source.call_args_list == [
        mock.call(["data.arrayrecord"], reader_options=expected_reader_options),
        mock.call("data.arrayrecord", reader_options=expected_reader_options),
    ]

  def test_grain_reader_options_default_and_validation(self):
    parse = pyconfig.types.parse_grain_reader_options
    assert parse() is None
    assert parse("footer_prefetch_bytes:4M, max_parallelism:0") == {
        "footer_prefetch_bytes": "4M",
        "max_parallelism": "0",
    }
    for bad in ("missing_colon", "empty_val:", ":empty_key", "a:1,a:2", "index_storage_option:bad"):
      with pytest.raises(ValueError):
        parse(bad)
    with pytest.raises(ValueError, match="readahead_buffer_size"):
      parse("readahead_buffer_size:0")

    cfg = pyconfig.types.GrainDataset()
    assert cfg.grain_reader_options == "footer_prefetch_bytes:4M"
    assert pyconfig.types.GrainDataset(grain_reader_options=None).grain_reader_options is None
    assert pyconfig.types.GrainDataset(grain_file_type="parquet").grain_reader_options == "footer_prefetch_bytes:4M"
    with pytest.raises(ValueError, match="readahead_buffer_size"):
      pyconfig.types.GrainDataset(grain_reader_options="readahead_buffer_size:16M")


def _extract_file_instructions(**kwargs):
  return kwargs["file_instructions"]


class ArrayRecordFileInstructionsTest(parameterized.TestCase):
  """Tests colocated-host-sharded ArrayRecord metadata resolution and caching."""

  # pylint: disable=protected-access

  def setUp(self):
    super().setUp()
    arrayrecord_utils.clear_arrayrecord_metadata_cache()
    self.addCleanup(arrayrecord_utils.clear_arrayrecord_metadata_cache)

  @staticmethod
  def _resolve_on_hosts(
      data_file_pattern,
      shard_count=1,
      mixture_config_path=None,
      hf_access_token=None,
      max_workers=2,
      manifest_path=None,
      write_manifest=False,
  ):
    """Simulates colocated hosts counting and exchanging shard counts."""
    controller_loader = arrayrecord_utils.ColocatedArrayRecordDatasetLoader(
        _extract_file_instructions,
        data_file_pattern,
        mixture_config_path=mixture_config_path,
        hf_access_token=hf_access_token,
        max_workers=max_workers,
        manifest_path=manifest_path,
        write_manifest=write_manifest,
    )
    host_loaders = [pickle.loads(pickle.dumps(controller_loader)) for _ in range(shard_count)]
    per_host = [loader.count_local_shards(i, shard_count) for i, loader in enumerate(host_loaders)]
    num_files, _, digest, _ = per_host[0]
    if any((nf, dg) != (num_files, digest) for nf, _, dg, _ in per_host):
      raise ValueError(f"Mismatched shard metadata across hosts: {per_host}")
    combined = [0] * num_files
    for host, (_, _, _, local_counts) in enumerate(per_host):
      combined[host::shard_count] = local_counts
    for loader in host_loaders:
      loader.set_shard_counts(combined)
    return [loader(dataloading_host_index=i, dataloading_host_count=shard_count) for i, loader in enumerate(host_loaders)]

  def test_datasource_uses_file_instructions_without_opening_files(self):
    instructions = [
        arrayrecord_utils.FileInstruction("/no/such/file-0", 0, 3, 3),
        arrayrecord_utils.FileInstruction("/no/such/file-1", 0, 5, 5),
    ]
    self.assertLen(grain.ArrayRecordDataSource(instructions), 8)

  def test_caches_counts_and_matches_direct_read_across_shards(self):
    pattern = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "assets/local_datasets/c4_en_dataset_minimal/c4/en/3.0.1/c4-train.array_record-0000[01]-of-00008",
    )
    shard_paths = sorted(grain_data_processing.find_data_files(pattern))
    self.assertLen(shard_paths, 2)
    shard0_len = len(grain.ArrayRecordDataSource(shard_paths[0]))
    shard1_len = len(grain.ArrayRecordDataSource(shard_paths[1]))
    self.assertGreater(shard0_len, 0)
    self.assertGreater(shard1_len, 0)

    with (
        mock.patch.object(
            grain_data_processing, "find_data_files", wraps=grain_data_processing.find_data_files
        ) as find_files,
        mock.patch.object(
            grain_data_processing.grain, "ArrayRecordDataSource", wraps=grain.ArrayRecordDataSource
        ) as data_source,
    ):
      (first,) = self._resolve_on_hosts(pattern, shard_count=1)
      (second,) = self._resolve_on_hosts(pattern, shard_count=1)

    self.assertEqual(second, first)
    find_files.assert_called_once_with(pattern, hf_access_token=None)
    # Each of the two shards is opened once across both resolutions; removing `_ARRAYRECORD_RECORD_COUNTS` fails here.
    self.assertCountEqual([call.args[0] for call in data_source.call_args_list], shard_paths)

    ds_kwargs = {
        "shuffle": False,
        "shuffle_seed": 0,
        "shuffle_buffer_size": 1,
        "num_epoch": 1,
        "dataloading_host_index": 0,
        "dataloading_host_count": 1,
        "grain_worker_count": 0,
        "grain_num_threads": 1,
        "grain_prefetch_buffer_size": 1,
        "grain_data_source_max_workers": 1,
        "elastic": True,
    }
    direct_ds = grain_data_processing.get_datasets(pattern, "arrayrecord", **ds_kwargs)
    instructed_ds = grain_data_processing.get_datasets(pattern, "arrayrecord", file_instructions=first, **ds_kwargs)
    self.assertLen(instructed_ds, shard0_len + shard1_len)
    self.assertLen(direct_ds, shard0_len + shard1_len)
    # Compare every record across both shards, explicitly crossing `shard0_len - 1 -> shard0_len`.
    self.assertEqual([instructed_ds[i] for i in range(len(direct_ds))], [direct_ds[i] for i in range(len(direct_ds))])

  def test_sharded_counting_across_hosts_and_resize_cache_reuse(self):
    counts_by_file = {"s0": 2, "s1": 3, "s2": 5, "s3": 7, "s4": 11}
    opened = []

    def fake_datasource(arg, **_kwargs):
      opened.append(arg)
      return [None] * counts_by_file[arg]

    with (
        mock.patch.object(
            grain_data_processing, "find_data_files", return_value=["s4", "s1", "s3", "s0", "s2"]
        ) as find_files,
        mock.patch.object(grain_data_processing.grain, "ArrayRecordDataSource", side_effect=fake_datasource),
    ):
      per_host = self._resolve_on_hosts("pat", shard_count=3)
      # Each of the 5 shards was opened once in total across the 3 hosts (2 + 2 + 1).
      self.assertCountEqual(opened, list(counts_by_file))
      expected = {
          "pat": tuple(
              arrayrecord_utils.FileInstruction(f, 0, counts_by_file[f], counts_by_file[f])
              for f in sorted(counts_by_file)
          )
      }
      self.assertEqual(per_host, [expected, expected, expected])

      # Simulate an elastic resize to 2 surviving hosts in the same sidecar process: 0 additional opens or globs!
      opened.clear()
      find_files.reset_mock()
      resized = self._resolve_on_hosts("pat", shard_count=2)
      self.assertEqual(opened, [])
      find_files.assert_not_called()
      self.assertEqual(resized, [expected, expected])

    with self.assertRaisesRegex(ValueError, "Expected pattern and weight pairs"):
      arrayrecord_utils.parse_arrayrecord_patterns("a,0.3;malformed")

  def test_reuses_grain_data_source_max_workers(self):
    with (
        mock.patch.object(
            grain_data_processing, "find_data_files", side_effect=lambda p, hf_access_token=None: [f"{p}0", f"{p}1"]
        ),
        mock.patch.object(arrayrecord_utils.grain, "ArrayRecordDataSource", return_value=[None] * 4),
        mock.patch.object(
            arrayrecord_utils.futures,
            "ThreadPoolExecutor",
            wraps=arrayrecord_utils.futures.ThreadPoolExecutor,
        ) as executor_cls,
    ):
      (resolved,) = self._resolve_on_hosts("a,0.3;b,0.7", shard_count=1, max_workers=7)

    executor_cls.assert_called_once_with(max_workers=7)
    self.assertEqual(
        resolved,
        {
            "a": (
                arrayrecord_utils.FileInstruction("a0", 0, 4, 4),
                arrayrecord_utils.FileInstruction("a1", 0, 4, 4),
            ),
            "b": (
                arrayrecord_utils.FileInstruction("b0", 0, 4, 4),
                arrayrecord_utils.FileInstruction("b1", 0, 4, 4),
            ),
        },
    )

  def test_controller_does_not_access_files_or_mixture_json(self):
    base_cfg = {
        "global_batch_size_to_load": 4,
        "global_batch_size_to_load_eval": 4,
        "max_target_length": 16,
        "grain_file_type": "arrayrecord",
        "grain_train_files": "",
        "grain_eval_files": "/worker/only/eval.array_record*",
        "grain_train_mixture_config_path": "/worker/only/mixture.json",
        "grain_train_file_manifest_path": "/worker/only/train_manifest.json",
        "grain_eval_file_manifest_path": "/worker/only/eval_manifest.json",
        "grain_write_file_manifest": True,
        "enable_data_shuffling": False,
        "data_shuffle_seed": 0,
        "grain_shuffle_buffer_size": 1,
        "num_epoch": 1,
        "grain_worker_count": 0,
        "grain_worker_count_eval": 0,
        "grain_num_threads": 1,
        "grain_num_threads_eval": 1,
        "grain_prefetch_buffer_size": 1,
        "grain_prefetch_buffer_size_eval": 1,
        "grain_per_worker_buffer_size": 1,
        "grain_per_worker_buffer_size_eval": 1,
        "grain_data_source_max_workers": 6,
        "grain_reader_options": "footer_prefetch_bytes:4M",
        "grain_use_elastic_iterator": False,
        "hf_access_token": "hf_tok",
        "mmap_npy_split": "",
        "train_data_columns": ("text",),
        "eval_data_columns": ("text",),
        "tokenize_train_data": False,
        "tokenize_eval_data": False,
        "use_sft": False,
        "use_multimodal": False,
        "colocated_python_data_input": True,
        "checkpoint_dir": "",
        "use_tunix_gradient_accumulation": False,
        "gradient_accumulation_steps": 1,
    }
    mesh = SimpleNamespace(size=4)
    with (
        mock.patch.object(grain_data_processing, "_get_pipeline_fn", return_value=lambda **_kw: object()),
        mock.patch.object(grain_data_processing, "find_data_files", side_effect=AssertionError("Controller globbed")),
        mock.patch.object(
            grain_data_processing.grain, "ArrayRecordDataSource", side_effect=AssertionError("Controller opened shard")
        ),
        mock.patch("builtins.open", side_effect=AssertionError("Controller read worker mixture JSON")),
        mock.patch.object(
            arrayrecord_utils.epath.Path,
            "read_text",
            side_effect=AssertionError("Controller read worker JSON"),
        ),
        mock.patch.object(grain_data_processing.multihost_dataloading, "RemoteIteratorWrapper") as wrapper_cls,
    ):
      grain_data_processing.make_grain_train_iterator(SimpleNamespace(**base_cfg), mesh, [0])
      grain_data_processing.make_grain_eval_iterator(SimpleNamespace(**base_cfg), mesh, [0])
      parquet_cfg = {**base_cfg, "grain_file_type": "parquet", "hf_path": ""}
      grain_data_processing.make_grain_train_iterator(SimpleNamespace(**parquet_cfg), mesh, [0])

    self.assertEqual(wrapper_cls.call_count, 3)
    train_call, eval_call, parquet_call = wrapper_cls.call_args_list
    train_loader = pickle.loads(pickle.dumps(train_call.args[0]))
    self.assertIsInstance(train_loader, arrayrecord_utils.ColocatedArrayRecordDatasetLoader)
    self.assertEqual(train_loader._manifest_path, "/worker/only/train_manifest.json")
    self.assertTrue(train_loader._write_manifest)
    self.assertEqual(train_loader._reader_options, {"footer_prefetch_bytes": "4M"})
    self.assertEqual(train_loader._get_ds_fn.keywords["grain_reader_options"], "footer_prefetch_bytes:4M")
    self.assertTrue(train_call.kwargs["count_shards"])
    eval_loader = pickle.loads(pickle.dumps(eval_call.args[0]))
    self.assertIsInstance(eval_loader, arrayrecord_utils.ColocatedArrayRecordDatasetLoader)
    self.assertEqual(eval_loader._manifest_path, "/worker/only/eval_manifest.json")
    self.assertTrue(eval_loader._write_manifest)
    self.assertEqual(eval_loader._reader_options, {"footer_prefetch_bytes": "4M"})
    self.assertEqual(eval_loader._get_ds_fn.keywords["grain_reader_options"], "footer_prefetch_bytes:4M")
    self.assertTrue(eval_call.kwargs["count_shards"])
    self.assertNotIsInstance(parquet_call.args[0], arrayrecord_utils.ColocatedArrayRecordDatasetLoader)
    self.assertFalse(parquet_call.kwargs["count_shards"])

  def test_get_datasets_uses_file_instructions_without_listing_files(self):
    with (
        mock.patch.object(
            grain_data_processing, "find_data_files", side_effect=lambda p, hf_access_token=None: [f"{p}0"]
        ),
        mock.patch.object(grain_data_processing.grain, "ArrayRecordDataSource", return_value=[None] * 4),
    ):
      (file_instructions,) = self._resolve_on_hosts("a,0.3;b,0.7", shard_count=1)

    with (
        mock.patch.object(grain_data_processing, "find_data_files", side_effect=AssertionError("Unexpected glob")),
        mock.patch.object(grain_data_processing.grain, "ArrayRecordDataSource") as data_source,
        mock.patch.object(grain_data_processing.grain.MapDataset, "source"),
        mock.patch.object(grain_data_processing.grain.IterDataset, "mix"),
    ):
      grain_data_processing.get_datasets(
          "a,0.3;b,0.7",
          "arrayrecord",
          shuffle=False,
          shuffle_seed=0,
          shuffle_buffer_size=1,
          num_epoch=1,
          dataloading_host_index=0,
          dataloading_host_count=1,
          grain_worker_count=0,
          grain_num_threads=1,
          grain_prefetch_buffer_size=1,
          grain_data_source_max_workers=1,
          file_instructions=file_instructions,
      )

    data_source.assert_has_calls(
        [
            mock.call(file_instructions["a"], reader_options=None),
            mock.call(file_instructions["b"], reader_options=None),
        ],
        any_order=True,
    )

  def test_get_datasets_raises_key_error_on_missing_file_instruction_pattern(self):
    with (
        mock.patch.object(grain_data_processing, "find_data_files", side_effect=AssertionError("Unexpected glob")),
        self.assertRaises(KeyError),
    ):
      grain_data_processing.get_datasets(
          "missing_pattern",
          "arrayrecord",
          shuffle=False,
          shuffle_seed=0,
          shuffle_buffer_size=1,
          num_epoch=1,
          dataloading_host_index=0,
          dataloading_host_count=1,
          grain_worker_count=0,
          grain_num_threads=1,
          grain_prefetch_buffer_size=1,
          grain_data_source_max_workers=1,
          file_instructions={"other_pattern": ()},
      )

  @parameterized.named_parameters(
      ("fewer_files_than_hosts", "a", 4, {"a": (arrayrecord_utils.FileInstruction("a0", 0, 3, 3),)}),
      ("empty_pattern", "", 2, None),
      ("none_pattern", None, 2, None),
  )
  def test_fewer_files_than_hosts_and_empty_pattern(self, pattern, shard_count, expected):
    with (
        mock.patch.object(
            grain_data_processing, "find_data_files", side_effect=lambda p, hf_access_token=None: [f"{p}0"]
        ),
        mock.patch.object(grain_data_processing.grain, "ArrayRecordDataSource", return_value=[None] * 3),
    ):
      resolved = self._resolve_on_hosts(pattern, shard_count=shard_count)
    self.assertEqual(resolved, [expected] * shard_count)

  @parameterized.named_parameters(
      ("single_pattern", "a", None, ["a"]),
      ("semicolon_mixture_with_token", "a,0.3;b,0.7", "hf_test_token", ["a", "b"]),
  )
  def test_resolves_patterns_with_token(self, pattern, hf_token, expected_keys):
    with (
        mock.patch.object(
            grain_data_processing, "find_data_files", side_effect=lambda p, hf_access_token=None: [f"{p}0"]
        ) as find_files,
        mock.patch.object(grain_data_processing.grain, "ArrayRecordDataSource", return_value=[None] * 3),
    ):
      (resolved,) = self._resolve_on_hosts(pattern, shard_count=1, hf_access_token=hf_token)

    self.assertEqual(
        resolved,
        {key: (arrayrecord_utils.FileInstruction(f"{key}0", 0, 3, 3),) for key in expected_keys},
    )
    find_files.assert_has_calls([mock.call(key, hf_access_token=hf_token) for key in expected_keys], any_order=True)

  def test_resolves_mixture_json_on_hosts(self):
    with tempfile.TemporaryDirectory() as directory:
      mixture_config_path = os.path.join(directory, "mixture.json")
      with open(mixture_config_path, "w", encoding="utf-8") as f:
        json.dump({"x": {"path": "c", "weight": 1}, "y": {"path": "d", "weight": 2}}, f)
      with (
          mock.patch.object(
              grain_data_processing, "find_data_files", side_effect=lambda p, hf_access_token=None: [f"{p}0"]
          ),
          mock.patch.object(grain_data_processing.grain, "ArrayRecordDataSource", return_value=[None] * 2),
      ):
        resolved_per_host = self._resolve_on_hosts("", shard_count=2, mixture_config_path=mixture_config_path)

      resolved = resolved_per_host[0]
      self.assertEqual(
          resolved,
          {
              "c": (arrayrecord_utils.FileInstruction("c0", 0, 2, 2),),
              "d": (arrayrecord_utils.FileInstruction("d0", 0, 2, 2),),
          },
      )
      with (
          mock.patch.object(grain_data_processing, "find_data_files", side_effect=AssertionError("Unexpected glob")),
          mock.patch.object(grain_data_processing.grain, "ArrayRecordDataSource") as data_source,
          mock.patch.object(grain_data_processing.grain.MapDataset, "source"),
          mock.patch.object(grain_data_processing.grain.IterDataset, "mix"),
      ):
        grain_data_processing.get_datasets(
            "",
            "arrayrecord",
            shuffle=False,
            shuffle_seed=0,
            shuffle_buffer_size=1,
            num_epoch=1,
            dataloading_host_index=0,
            dataloading_host_count=1,
            grain_worker_count=0,
            grain_num_threads=1,
            grain_prefetch_buffer_size=1,
            grain_data_source_max_workers=1,
            mixture_config_path=mixture_config_path,
            file_instructions=resolved,
        )
      data_source.assert_has_calls(
          [mock.call(resolved["c"], reader_options=None), mock.call(resolved["d"], reader_options=None)],
          any_order=True,
      )

  def test_manifest_and_slice_colocated_skip_io_and_match_direct_read(self):
    pattern = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "assets/local_datasets/c4_en_dataset_minimal/c4/en/3.0.1/c4-train.array_record-0000[01]-of-00008",
    )
    shard_paths = sorted(grain_data_processing.find_data_files(pattern))
    counts = {path: len(grain.ArrayRecordDataSource(path)) for path in shard_paths}
    slice_pattern = f"{shard_paths[0]}[1:4]"

    with tempfile.TemporaryDirectory() as td:
      manifest_path = os.path.join(td, "manifest.json")
      with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(counts, f)
      with (
          mock.patch.object(grain_data_processing, "find_data_files", side_effect=AssertionError("Unexpected glob")),
          mock.patch.object(
              grain_data_processing.grain, "ArrayRecordDataSource", side_effect=AssertionError("Unexpected open")
          ),
      ):
        colocated = self._resolve_on_hosts(pattern, shard_count=2, manifest_path=manifest_path)
        slice_resolved = self._resolve_on_hosts(slice_pattern, shard_count=2)

      expected = {
          pattern: tuple(arrayrecord_utils.FileInstruction(p, 0, c, c) for p, c in counts.items()),
      }
      self.assertEqual(colocated, [expected, expected])
      self.assertEqual(
          slice_resolved,
          [{slice_pattern: (arrayrecord_utils.FileInstruction(shard_paths[0], 1, 3, 4),)}] * 2,
      )

      ds_kwargs = {
          "shuffle": False,
          "shuffle_seed": 0,
          "shuffle_buffer_size": 1,
          "num_epoch": 1,
          "dataloading_host_index": 0,
          "dataloading_host_count": 1,
          "grain_worker_count": 0,
          "grain_num_threads": 1,
          "grain_prefetch_buffer_size": 1,
          "grain_data_source_max_workers": 1,
          "elastic": True,
      }
      direct_ds = grain_data_processing.get_datasets(pattern, "arrayrecord", **ds_kwargs)
      manifest_ds = grain_data_processing.get_datasets(
          pattern, "arrayrecord", file_instructions=colocated[0], **ds_kwargs
      )
      slice_ds = grain_data_processing.get_datasets(
          slice_pattern, "arrayrecord", file_instructions=slice_resolved[0], **ds_kwargs
      )
      direct_slice_ds = grain_data_processing.get_datasets(slice_pattern, "arrayrecord", **ds_kwargs)
      self.assertEqual([manifest_ds[i] for i in range(len(direct_ds))], [direct_ds[i] for i in range(len(direct_ds))])
      self.assertEqual([slice_ds[i] for i in range(3)], [direct_ds[i] for i in range(1, 4)])
      self.assertEqual([direct_slice_ds[i] for i in range(3)], [direct_ds[i] for i in range(1, 4)])

      bad_path = os.path.join(td, "bad.json")
      with open(bad_path, "w", encoding="utf-8") as f:
        json.dump({shard_paths[0]: -1}, f)
      with self.assertRaisesRegex(ValueError, "must be a JSON object mapping shard paths to record counts"):
        arrayrecord_utils.load_arrayrecord_manifest(bad_path)

      missing_gfile_path = os.path.join(td, "missing_gfile.json")
      with (
          mock.patch.object(arrayrecord_utils.epath.Path, "read_text", side_effect=OSError("gfile not found")),
          self.assertRaisesRegex(FileNotFoundError, "missing_gfile.json"),
      ):
        arrayrecord_utils.load_arrayrecord_manifest(missing_gfile_path)
      with (
          mock.patch.object(arrayrecord_utils.epath.Path, "read_text", side_effect=OSError("permission denied")),
          self.assertRaisesRegex(OSError, "permission denied"),
      ):
        arrayrecord_utils.load_arrayrecord_manifest(bad_path)

      with self.assertRaisesRegex(ValueError, "end < start"):
        arrayrecord_utils.parse_arrayrecord_slice("shard[5:2]")

      arrayrecord_utils.clear_arrayrecord_metadata_cache()
      self.assertEqual(
          [arrayrecord_utils.normalize_shard_path(p) for p in shard_paths],
          [str(Path(p).expanduser().resolve()) for p in shard_paths],
      )
      self.assertEqual(arrayrecord_utils._resolve_dir.cache_info().misses, 1)  # pylint: disable=protected-access
      self.assertEqual(
          arrayrecord_utils._resolve_dir.cache_info().hits, len(shard_paths) - 1  # pylint: disable=protected-access
      )

      with mock.patch.object(arrayrecord_utils.epath.Path, "write_text", autospec=True) as write_text:
        arrayrecord_utils.write_arrayrecord_manifest(
            "gs://bucket/manifest.json", [shard_paths[0], slice_pattern], [10, 3]
        )
      write_text.assert_called_once()
      self.assertEqual(write_text.call_args.args[0], arrayrecord_utils.epath.Path("gs://bucket/manifest.json"))
      self.assertEqual(json.loads(write_text.call_args.args[1]), {shard_paths[0]: 10})

      auto_path = os.path.join(td, "nested", "auto_manifest.json")
      with self.assertRaises(FileNotFoundError):
        self._resolve_on_hosts(pattern, shard_count=2, manifest_path=auto_path, write_manifest=False)
      with mock.patch.object(
          arrayrecord_utils,
          "write_arrayrecord_manifest",
          wraps=arrayrecord_utils.write_arrayrecord_manifest,
      ) as write_spy:
        written_resolved = self._resolve_on_hosts(
            f"{pattern},0.5;{slice_pattern},0.5", shard_count=2, manifest_path=auto_path, write_manifest=True
        )
      write_spy.assert_called_once()
      self.assertEqual(json.loads(arrayrecord_utils.epath.Path(auto_path).read_text(encoding="utf-8")), counts)
      self.assertEqual(written_resolved[0][pattern], expected[pattern])
      with (
          mock.patch.object(grain_data_processing, "find_data_files", side_effect=AssertionError("unexpected list")),
          mock.patch.object(
              arrayrecord_utils.grain, "ArrayRecordDataSource", side_effect=AssertionError("unexpected open")
          ),
          mock.patch.object(
              arrayrecord_utils, "write_arrayrecord_manifest", side_effect=AssertionError("unexpected rewrite")
          ),
      ):
        reused = self._resolve_on_hosts(pattern, shard_count=2, manifest_path=auto_path, write_manifest=True)
      self.assertEqual(reused, [expected, expected])


class _SimulatedProcesses:
  """Runs a function as `num_processes` JAX processes, one thread each, joined by a barrier-backed allgather.

  A thread that never reaches the barrier makes the others time out instead of hanging the test.
  """

  def __init__(self, num_processes: int):
    self.num_processes = num_processes
    self._local = threading.local()
    self._barrier = threading.Barrier(num_processes, timeout=30)
    self._lock = threading.Lock()
    self._slots: dict[int, dict[int, np.ndarray]] = {}

  def process_index(self) -> int:
    return self._local.process

  def process_allgather(self, value, tiled=False):
    del tiled
    call = self._local.calls
    self._local.calls += 1
    with self._lock:
      self._slots.setdefault(call, {})[self._local.process] = np.array(value, copy=True)
    self._barrier.wait()
    return np.stack([self._slots[call][p] for p in range(self.num_processes)])

  def run(self, fn):
    """Returns `fn(process)` per process; an exception a process raised is returned in its place."""
    outcomes: list = [None] * self.num_processes

    def target(process):
      self._local.process = process
      self._local.calls = 0
      try:
        outcomes[process] = fn(process)
      except Exception as e:  # pylint: disable=broad-exception-caught
        outcomes[process] = e

    threads = [threading.Thread(target=target, args=(p,)) for p in range(self.num_processes)]
    for thread in threads:
      thread.start()
    for thread in threads:
      thread.join(timeout=60)
    assert not any(thread.is_alive() for thread in threads), "A simulated process hung."
    assert not any(isinstance(o, threading.BrokenBarrierError) for o in outcomes), f"A process hung: {outcomes}"
    return outcomes


class _LargeSource:
  """Stands in for an ArrayRecord source whose record count does not fit in int32."""

  def __init__(self, length):
    self._length = length

  def __len__(self):
    return self._length


class _InlineExecutor:
  """Runs `ThreadPoolExecutor.map` in the calling thread, so fakes can tell which simulated process calls them."""

  def __init__(self, *args, **kwargs):
    del args, kwargs

  def __enter__(self):
    return self

  def __exit__(self, *exc_info):
    return False

  def map(self, fn, *iterables):
    return map(fn, *iterables)


class ShardedArrayRecordCountingTest(unittest.TestCase):
  """Tests `resolve_arrayrecord_file_instructions` across simulated multi-controller JAX processes."""

  # pylint: disable=protected-access

  def setUp(self):
    super().setUp()
    arrayrecord_utils.clear_arrayrecord_metadata_cache()
    self.addCleanup(arrayrecord_utils.clear_arrayrecord_metadata_cache)
    self.opened: list[tuple[int, str]] = []
    self.listed: list[tuple[int, str]] = []

  def _run(
      self,
      num_processes,
      process_indices,
      *,
      listings,
      counts,
      pattern="data",
      mixture_config_path=None,
      manifest_path=None,
      write_manifest=False,
  ):
    """Runs the resolver on every simulated process; `listings[process][pattern]` is that process's glob result.

    `process_indices` is the loading processes, or a function from a process to the loading processes it sees.
    """
    sim = _SimulatedProcesses(num_processes)
    indices_for = process_indices if callable(process_indices) else lambda _: process_indices

    def fake_find(pattern_arg, hf_access_token=None):
      del hf_access_token
      process = sim.process_index()
      self.listed.append((process, pattern_arg))
      result = listings[process][pattern_arg] if process in listings else listings["default"][pattern_arg]
      if isinstance(result, Exception):
        raise result
      return list(result)

    def fake_source(filename, **_kwargs):
      self.opened.append((sim.process_index(), filename))
      return _LargeSource(counts[filename])

    with (
        mock.patch.object(arrayrecord_utils.jax, "process_index", side_effect=sim.process_index),
        mock.patch.object(arrayrecord_utils.multihost_utils, "process_allgather", side_effect=sim.process_allgather),
        # Every simulated process has its own file listing, as separate processes would.
        mock.patch.object(
            arrayrecord_utils,
            "_find_arrayrecord_files",
            lambda p, hf_access_token=None: tuple(sorted(fake_find(p, hf_access_token))),
        ),
        mock.patch.object(arrayrecord_utils.grain, "ArrayRecordDataSource", side_effect=fake_source),
        mock.patch.object(arrayrecord_utils.futures, "ThreadPoolExecutor", _InlineExecutor),
    ):
      return sim.run(
          lambda process: arrayrecord_utils.resolve_arrayrecord_file_instructions(
              pattern,
              indices_for(process),
              mixture_config_path=mixture_config_path,
              max_workers=2,
              manifest_path=manifest_path,
              write_manifest=write_manifest,
          )
      )

  def _opened_by(self, process):
    return {filename for p, filename in self.opened if p == process}

  def test_loading_hosts_count_disjoint_slices_and_agree(self):
    files = ["s0", "s1", "s2", "s3", "s4"]
    counts = dict(zip(files, [2, 3, 5, 7, 11]))
    outcomes = self._run(4, [1, 3], listings={"default": {"data": files}}, counts=counts)

    self.assertEqual(self._opened_by(1), {"s0", "s2", "s4"})
    self.assertEqual(self._opened_by(3), {"s1", "s3"})
    self.assertEqual(self._opened_by(0) | self._opened_by(2), set())
    self.assertEqual({p for p, _ in self.listed}, {1, 3})
    self.assertIsNone(outcomes[0])
    self.assertIsNone(outcomes[2])
    self.assertEqual(outcomes[1], outcomes[3])
    self.assertEqual([i.filename for i in outcomes[1]["data"]], files)
    self.assertEqual([i.examples_in_shard for i in outcomes[1]["data"]], [2, 3, 5, 7, 11])
    self.assertEqual([(i.skip, i.take) for i in outcomes[1]["data"]], [(0, 2), (0, 3), (0, 5), (0, 7), (0, 11)])

  def test_failure_on_one_loading_host_raises_everywhere(self):
    files = ["s0", "s1"]
    listings = {"default": {"data": files}, 3: {"data": OSError("denied")}}
    outcomes = self._run(4, [1, 3], listings=listings, counts=dict.fromkeys(files, 1))
    for process, outcome in enumerate(outcomes):
      self.assertIsInstance(outcome, ValueError, f"process {process}: {outcome!r}")
      self.assertRegex(str(outcome), r"process\(es\) \[3\]")

  def test_mismatched_file_lists_raise_everywhere(self):
    listings = {"default": {"data": ["s0", "s1"]}, 3: {"data": ["s0", "s1", "s2"]}}
    outcomes = self._run(4, [1, 3], listings=listings, counts=dict.fromkeys(["s0", "s1", "s2"], 1))
    for process, outcome in enumerate(outcomes):
      self.assertIsInstance(outcome, ValueError, f"process {process}: {outcome!r}")
      self.assertIn("inconsistent shard file lists", str(outcome))

  def test_process_indices_order_does_not_matter(self):
    files = ["s0", "s1", "s2", "s3"]
    counts = dict(zip(files, [1, 2, 3, 4]))
    orders = {1: [3, 1], 3: [1, 3]}
    outcomes = self._run(4, lambda p: orders.get(p, [1, 3]), listings={"default": {"data": files}}, counts=counts)
    self.assertEqual(outcomes[1], outcomes[3])
    self.assertEqual([i.take for i in outcomes[1]["data"]], [1, 2, 3, 4])

  def test_different_loading_host_counts_raise_everywhere(self):
    # 5 files: 3 counts per host with 2 loading hosts, 2 with 3, so the second exchange would not line up.
    files = ["s0", "s1", "s2", "s3", "s4"]
    # Process 3 thinks process 0 loads too; process 0 does not.
    outcomes = self._run(
        4,
        lambda p: [0, 1, 3] if p == 3 else [1, 3],
        listings={"default": {"data": files}},
        counts=dict.fromkeys(files, 1),
    )
    for process, outcome in enumerate(outcomes):
      self.assertIsInstance(outcome, ValueError, f"process {process}: {outcome!r}")
      self.assertIn("different host counts", str(outcome))

  def test_no_loading_processes_returns_none_without_listing(self):
    outcomes = self._run(2, [], listings={"default": {"data": ["s0"]}}, counts={"s0": 1})
    self.assertEqual(outcomes, [None, None])
    self.assertEqual(self.listed, [])

  def test_large_counts(self):
    large = (3 << 32) + 7
    outcomes = self._run(2, [0, 1], listings={"default": {"data": ["big", "small"]}}, counts={"big": large, "small": 4})
    for outcome in outcomes:
      self.assertEqual([i.examples_in_shard for i in outcome["data"]], [large, 4])

  def test_mixture_patterns_share_counts(self):
    listings = {"default": {"a": ["s0", "s1", "s2"], "b": ["s1", "s2", "s3"]}}
    counts = {"s0": 1, "s1": 2, "s2": 3, "s3": 4}
    outcomes = self._run(2, [0, 1], listings=listings, counts=counts, pattern="a,0.3;b,0.7")

    self.assertCountEqual([filename for _, filename in self.opened], ["s0", "s1", "s2", "s3"])
    self.assertEqual(outcomes[0], outcomes[1])
    self.assertEqual([(i.filename, i.take) for i in outcomes[0]["a"]], [("s0", 1), ("s1", 2), ("s2", 3)])
    self.assertEqual([(i.filename, i.take) for i in outcomes[0]["b"]], [("s1", 2), ("s2", 3), ("s3", 4)])

  def test_matches_direct_dataset_on_local_assets(self):
    pattern = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "assets/local_datasets/c4_en_dataset_minimal/c4/en/3.0.1/c4-train.array_record-0000[01]-of-00008",
    )
    sim = _SimulatedProcesses(2)
    with (
        mock.patch.object(arrayrecord_utils.jax, "process_index", side_effect=sim.process_index),
        mock.patch.object(arrayrecord_utils.multihost_utils, "process_allgather", side_effect=sim.process_allgather),
    ):
      outcomes = sim.run(lambda _: arrayrecord_utils.resolve_arrayrecord_file_instructions(pattern, [0, 1]))
    self.assertEqual(outcomes[0], outcomes[1])

    ds_kwargs = {
        "shuffle": False,
        "shuffle_seed": 0,
        "shuffle_buffer_size": 1,
        "num_epoch": 1,
        "dataloading_host_index": 0,
        "dataloading_host_count": 1,
        "grain_worker_count": 0,
        "grain_num_threads": 1,
        "grain_prefetch_buffer_size": 1,
        "grain_data_source_max_workers": 1,
        "elastic": True,
    }
    direct_ds = grain_data_processing.get_datasets(pattern, "arrayrecord", **ds_kwargs)
    instructed_ds = grain_data_processing.get_datasets(pattern, "arrayrecord", file_instructions=outcomes[0], **ds_kwargs)
    self.assertGreater(len(direct_ds), 0)
    self.assertEqual([instructed_ds[i] for i in range(len(direct_ds))], [direct_ds[i] for i in range(len(direct_ds))])

  def test_manifest_skips_listing_and_fails_fast_on_miss(self):
    with tempfile.TemporaryDirectory() as td:
      manifest_path = os.path.join(td, "manifest.json")
      with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump({"gs://bucket/a-0": 10, "gs://bucket/a-1": 25}, f)

      with self.subTest("full_manifest_hit"):
        outcomes = self._run(4, [1, 3], listings={}, counts={}, pattern="gs://bucket/a-*", manifest_path=manifest_path)
        self.assertEqual(self.listed, [])
        self.assertEqual(self.opened, [])
        self.assertIsNone(outcomes[0])
        self.assertIsNone(outcomes[2])
        self.assertEqual(outcomes[1], outcomes[3])
        self.assertEqual(
            [(i.filename, i.take) for i in outcomes[1]["gs://bucket/a-*"]],
            [("gs://bucket/a-0", 10), ("gs://bucket/a-1", 25)],
        )

      for label, bad_pattern, expected_msg in (
          ("manifest_miss_fails_fast", "gs://bucket/a-*,0.5;other,0.5", "No entries in ArrayRecord manifest"),
          ("unsupported_glob_fails_fast", "gs://bucket/**/a-*", "does not support"),
      ):
        with self.subTest(label):
          self.listed.clear()
          self.opened.clear()
          outcomes = self._run(
              4,
              [1, 3],
              listings={},
              counts={},
              pattern=bad_pattern,
              manifest_path=manifest_path,
          )
          self.assertEqual(self.listed, [])
          self.assertEqual(self.opened, [])
          for outcome in outcomes:
            self.assertIsInstance(outcome, ValueError)
          self.assertRegex(str(outcomes[1].__cause__), expected_msg)

      with self.subTest("write_new_and_keep_existing_manifest"):
        new_path = os.path.join(td, "written.json")
        self.listed.clear()
        self.opened.clear()
        with mock.patch.object(
            arrayrecord_utils,
            "write_arrayrecord_manifest",
            wraps=arrayrecord_utils.write_arrayrecord_manifest,
        ) as write_spy:
          outcomes = self._run(
              4,
              [1, 3],
              listings={"default": {"gs://bucket/a-*": ["gs://bucket/a-0", "gs://bucket/a-1"]}},
              counts={"gs://bucket/a-0": 10, "gs://bucket/a-1": 25},
              pattern="gs://bucket/a-*",
              manifest_path=new_path,
              write_manifest=True,
          )
        write_spy.assert_called_once()
        self.assertEqual(outcomes[1], outcomes[3])
        self.assertEqual(
            json.loads(arrayrecord_utils.epath.Path(new_path).read_text(encoding="utf-8")),
            {"gs://bucket/a-0": 10, "gs://bucket/a-1": 25},
        )
        # Re-running with the same config (e.g., elastic restart) reuses the existing manifest with zero GCS I/O.
        self.listed.clear()
        self.opened.clear()
        with mock.patch.object(
            arrayrecord_utils, "write_arrayrecord_manifest", side_effect=AssertionError("unexpected overwrite")
        ):
          reused = self._run(
              4,
              [1, 3],
              listings={},
              counts={},
              pattern="gs://bucket/a-*",
              manifest_path=new_path,
              write_manifest=True,
          )
        self.assertEqual(self.listed, [])
        self.assertEqual(self.opened, [])
        self.assertEqual(reused[1], outcomes[1])
        self.assertEqual(reused[3], outcomes[3])
        # Even with write_manifest=True, a mismatched pattern against an existing manifest fails fast without overwriting.
        with mock.patch.object(
            arrayrecord_utils, "write_arrayrecord_manifest", side_effect=AssertionError("unexpected overwrite")
        ):
          miss_outcomes = self._run(
              4,
              [1, 3],
              listings={},
              counts={},
              pattern="gs://bucket/b-*",
              manifest_path=new_path,
              write_manifest=True,
          )
        for outcome in miss_outcomes:
          self.assertIsInstance(outcome, ValueError)
        self.assertEqual(self.listed, [])
        self.assertEqual(self.opened, [])
        self.assertEqual(
            json.loads(arrayrecord_utils.epath.Path(new_path).read_text(encoding="utf-8")),
            {"gs://bucket/a-0": 10, "gs://bucket/a-1": 25},
        )


class _StopAtGetDatasets(Exception):
  """Raised by the patched `get_datasets` to stop iterator construction once its arguments are known."""


class MakeGrainIteratorFileInstructionsTest(unittest.TestCase):
  """Tests that `make_grain_*_iterator` hand pre-resolved ArrayRecord counts to `get_datasets`."""

  _PATTERN = os.path.join(
      os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
      "assets/local_datasets/c4_en_dataset_minimal/c4/en/3.0.1/c4-train.array_record-00000-of-00008",
  )
  _INSTRUCTIONS = {_PATTERN: (arrayrecord_utils.FileInstruction(_PATTERN, 0, 5, 5),)}

  def _config(self, **overrides):
    """Initializes a minimal Grain ArrayRecord config with optional overrides."""
    kwargs = {
        "per_device_batch_size": 1,
        "run_name": "test",
        "mesh_axes": ["data"],
        "logical_axis_rules": [["batch", "data"]],
        "data_sharding": ["data"],
        "base_output_directory": get_test_base_output_directory(),
        "dataset_type": "grain",
        "grain_train_files": self._PATTERN,
        "grain_eval_files": self._PATTERN,
        "tokenizer_path": os.path.join(MAXTEXT_ASSETS_ROOT, "tokenizers", "tokenizer.default"),
        "enable_checkpointing": False,
        "max_target_length": _TEST_MAX_TARGET_LENGTH,
    }
    kwargs.update(overrides)
    return pyconfig.initialize([sys.argv[0], get_test_config_path()], **kwargs)

  def _kwargs_passed_to_get_datasets(self, make_iterator, config):
    mesh = Mesh(mesh_utils.create_device_mesh((len(jax.devices()),)), config.mesh_axes)
    with mock.patch.object(grain_data_processing, "get_datasets", side_effect=_StopAtGetDatasets) as get_datasets:
      with self.assertRaises(_StopAtGetDatasets):
        make_iterator(config, mesh, [0], file_instructions=self._INSTRUCTIONS)
    return get_datasets.call_args.kwargs

  def test_make_grain_train_iterator_forwards_file_instructions(self):
    kwargs = self._kwargs_passed_to_get_datasets(grain_data_processing.make_grain_train_iterator, self._config())
    self.assertEqual(kwargs["file_instructions"], self._INSTRUCTIONS)

  def test_make_grain_eval_iterator_forwards_file_instructions(self):
    kwargs = self._kwargs_passed_to_get_datasets(
        grain_data_processing.make_grain_eval_iterator, self._config(eval_interval=1)
    )
    self.assertEqual(kwargs["file_instructions"], self._INSTRUCTIONS)

  def test_file_instructions_rejected_with_colocated_input(self):
    config = self._config(colocated_python_data_input=True, enable_single_controller=True)
    mesh = Mesh(mesh_utils.create_device_mesh((len(jax.devices()),)), config.mesh_axes)
    for make_iterator in (
        grain_data_processing.make_grain_train_iterator,
        grain_data_processing.make_grain_eval_iterator,
    ):
      with self.subTest(make_iterator=make_iterator.__name__), self.assertRaisesRegex(ValueError, "colocated"):
        make_iterator(config, mesh, [0], file_instructions=self._INSTRUCTIONS)

  def test_single_host_train_and_eval_use_manifest(self):
    arrayrecord_utils.clear_arrayrecord_metadata_cache()
    self.addCleanup(arrayrecord_utils.clear_arrayrecord_metadata_cache)
    with tempfile.TemporaryDirectory() as td:
      manifest_path = os.path.join(td, "manifest.json")
      s0 = os.path.join(td, "data-00000-of-00001")
      with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump({s0: 12}, f)
      pattern = os.path.join(td, "data-*")
      cfg = self._config(
          grain_train_files=pattern,
          grain_eval_files=pattern,
          grain_train_file_manifest_path=manifest_path,
          grain_eval_file_manifest_path=manifest_path,
          eval_interval=1,
      )
      mesh = Mesh(mesh_utils.create_device_mesh((len(jax.devices()),)), cfg.mesh_axes)
      expected = {pattern: (arrayrecord_utils.FileInstruction(s0, 0, 12, 12),)}
      for make_iterator in (
          grain_data_processing.make_grain_train_iterator,
          grain_data_processing.make_grain_eval_iterator,
      ):
        with (
            self.subTest(make_iterator=make_iterator.__name__),
            mock.patch.object(grain_data_processing, "find_data_files", side_effect=AssertionError("unexpected list")),
            mock.patch.object(grain, "ArrayRecordDataSource", side_effect=AssertionError("unexpected open")),
            mock.patch.object(grain_data_processing, "get_datasets", side_effect=_StopAtGetDatasets) as get_ds,
        ):
          with self.assertRaises(_StopAtGetDatasets):
            make_iterator(cfg, mesh, [0])
          self.assertEqual(get_ds.call_args.kwargs["file_instructions"], expected)

      written_path = os.path.join(td, "single_host_written.json")
      write_cfg = self._config(
          grain_train_files=self._PATTERN,
          grain_train_file_manifest_path=written_path,
          grain_write_file_manifest=True,
      )
      with mock.patch.object(grain_data_processing, "get_datasets", side_effect=_StopAtGetDatasets):
        with self.assertRaises(_StopAtGetDatasets):
          grain_data_processing.make_grain_train_iterator(write_cfg, mesh, [0])
      self.assertIn(
          os.path.realpath(self._PATTERN),
          json.loads(arrayrecord_utils.epath.Path(written_path).read_text(encoding="utf-8")),
      )

      with self.assertRaisesRegex(ValueError, "requires grain_train_file_manifest_path or grain_eval_file_manifest_path"):
        self._config(grain_write_file_manifest=True)
      with self.assertRaisesRegex(
          ValueError, "distinct grain_train_file_manifest_path and grain_eval_file_manifest_path"
      ):
        self._config(
            grain_train_file_manifest_path=written_path,
            grain_eval_file_manifest_path=written_path,
            grain_write_file_manifest=True,
        )
      with self.assertRaisesRegex(ValueError, "only support grain_file_type='arrayrecord'"):
        self._config(grain_file_type="parquet", grain_train_file_manifest_path=manifest_path)


class GrainArrayRecordProcessingTest(
    _GrainArrayRecordSetup, GrainDeterminismMixin, GrainBaseProcessingTest, unittest.TestCase
):
  """Test grain data processing with ArrayRecord format.

  In decoupled mode, reads directly from GCS. Otherwise, reads from GCSFUSE mounted path.
  Inherits test_train_ds, test_batch_determinism, and test_for_loop_repeatable.
  Variant subclasses should inherit _GrainArrayRecordSetup + GrainBaseProcessingTest
  directly to get only test_train_ds.
  """

  @pytest.mark.external_serving  # Skipped in decoupled mode due to rocBLAS scratch buffer TF issues on GPU
  def test_batch_determinism(self):
    super().test_batch_determinism()


class GrainArrayRecordMultiprocessingTest(_GrainArrayRecordSetup, GrainBaseProcessingTest, unittest.TestCase):
  """Keeps grain worker-subprocess coverage now that the setup mixins load in-process (grain_worker_count=0)."""

  @classmethod
  def setUpClass(cls):
    super().setUpClass()
    cls.config = cls._make_config(grain_worker_count=1, grain_per_worker_buffer_size=1)

  @pytest.mark.external_serving  # Same decoupled-GPU caveat as GrainArrayRecordProcessingTest.test_batch_determinism.
  def test_batch_determinism(self):
    GrainDeterminismMixin.test_batch_determinism(self)


class GrainArrayRecordProcessingWithMultiSourceBlendingTest(
    _GrainArrayRecordSetup, GrainBaseProcessingTest, unittest.TestCase
):

  @classmethod
  def setUpClass(cls):
    super().setUpClass()
    train_files_weighted = ";".join([f"{cls.config.grain_train_files},0.3", f"{cls.config.grain_train_files},0.7"])
    cls.config = cls._make_config(grain_train_files=train_files_weighted)


class GrainArrayRecordProcessingWithMixtureConfigTest(_GrainArrayRecordSetup, GrainBaseProcessingTest, unittest.TestCase):

  @classmethod
  def setUpClass(cls):
    """Builds a temporary mixture config JSON and initializes the test config."""
    super().setUpClass()
    temp_dir = tempfile.gettempdir()
    decoupled = is_decoupled()

    if decoupled:
      dataset_root = get_test_dataset_path()
      mixture_config = {
          "ds1": {
              "path": os.path.join(
                  dataset_root,
                  "c4",
                  "en",
                  "3.0.1",
                  "c4-train.array_record-*",
              ),
              "weight": 0.3,
          },
          "ds2": {
              "path": os.path.join(
                  dataset_root,
                  "c4",
                  "en",
                  "3.0.1",
                  "c4-train.array_record-*",
              ),
              "weight": 0.7,
          },
      }
    else:
      mixture_config = {
          "ds1": {
              "path": f"{temp_dir}/gcsfuse/array-record/c4/en/3.0.1/c4-train.array_record-0000*",
              "weight": 0.3,
          },
          "ds2": {
              "path": f"{temp_dir}/gcsfuse/array-record/c4/en/3.0.1/c4-train.array_record-0001*",
              "weight": 0.7,
          },
      }
    cls._mixture_temp_dir = tempfile.mkdtemp(prefix="grain_mixture_")
    cls.addClassCleanup(shutil.rmtree, cls._mixture_temp_dir, ignore_errors=True)
    cls.mixture_config_path = os.path.join(cls._mixture_temp_dir, "mixture_config.json")
    with open(cls.mixture_config_path, "w", encoding="utf-8") as f:
      json.dump(mixture_config, f)

    cls.config = cls._make_config(grain_train_mixture_config_path=cls.mixture_config_path)


class GrainElasticEvalBatchingTest(_GrainArrayRecordSetup, unittest.TestCase):
  """The elastic train iterator end to end, and the eval iterator, which is not elastic, next to it."""

  def test_mixture_train_iterator_checkpoints_each_data_shard(self):
    """A mixture with auto `grain_elastic_num_shards` (one per data-loading shard), saved and restored per data shard."""
    path = self.config.grain_train_files
    for packing in (False, True):
      with self.subTest(packing=packing):
        config = self._make_config(
            grain_use_elastic_iterator=True,
            packing=packing,
            grain_train_files=f"{path},0.3;{path},0.7",
            grain_worker_count=0,
        )
        expected_shape = (config.global_batch_size_to_load, config.max_target_length)
        train_iters = [grain_data_processing.make_grain_train_iterator(config, self.mesh, self.process_indices)]
        self.addCleanup(train_iters[0].close)
        batch = next(train_iters[0])
        self.assertEqual({k: v.shape for k, v in batch.items()}, {k: expected_shape for k in batch})
        if packing:
          self.assertTrue(bool(jnp.all(jnp.any(batch["targets_segmentation"] > 0, axis=1))))  # Every row holds data.

        with tempfile.TemporaryDirectory() as tmpdir:
          ckpt = os.path.join(tmpdir, "ckpt")
          checkpointable = grain_utility.for_save(train_iters[0], config.expansion_factor_real_data)
          ocp.save_checkpointables(ckpt, {"iter": checkpointable})
          state_files = [f for f in os.listdir(os.path.join(ckpt, "iter")) if f.endswith(".json")]
          self.assertEqual(state_files, ["shard_state_0.json"])
          train_iters.append(grain_data_processing.make_grain_train_iterator(config, self.mesh, self.process_indices))
          self.addCleanup(train_iters[1].close)
          restored = grain_utility.for_restore(None, 0, train_iters[1], config.expansion_factor_real_data)
          ocp.load_checkpointables(ckpt, {"iter": restored})

        # Without packing, the restored iterator continues exactly where the saved one stopped. With packing it skips
        # ahead: before the packer emits a row it reads the record that no longer fits, the shard states count that
        # record as read, and a restore starts with an empty packer. The packer then groups the following records
        # into rows differently, so the restored batch is only checked to differ from the one read before the save.
        # TODO: Also save each data-loading host's full iterator state (`get_state`), which restores the
        # packer, and restore from it when the number of hosts is unchanged, so that packing continues exactly too.
        restored_batch = next(train_iters[1])["targets"]
        if packing:
          self.assertFalse(np.array_equal(restored_batch, batch["targets"]))
        else:
          np.testing.assert_array_equal(restored_batch, next(train_iters[0])["targets"])

  def test_eval_iterator_is_batched_with_elastic_train_iterator(self):
    config = self._make_config(
        grain_use_elastic_iterator=True,
        packing=False,
        eval_interval=1,
        eval_steps=1,
        grain_eval_files=self.config.grain_train_files,
        grain_worker_count_eval=0,
    )
    eval_iter = grain_data_processing.make_grain_eval_iterator(config, self.mesh, self.process_indices)
    self.addCleanup(eval_iter.close)
    batch = next(eval_iter)
    expected_shape = (config.global_batch_size_to_load_eval, config.max_target_length)
    self.assertEqual({k: v.shape for k, v in batch.items()}, {k: expected_shape for k in batch})

  def test_eval_iterator_uses_int_eval_batch_size_after_constant_batch_resize(self):
    """After a constant-batch resize raises per_device_batch_size (as float), eval still batches with eval size."""
    live_devices = list(self.mesh.devices.flat)
    config = self._make_config(
        enable_single_controller=True,
        elastic_enabled=True,
        elastic_global_batch_size_mode="constant_padded",
        per_device_batch_size=2.0,
        eval_per_device_batch_size=1.0,
        grain_use_elastic_iterator=True,
        packing=False,
        eval_interval=1,
        eval_steps=1,
        grain_eval_files=self.config.grain_train_files,
        grain_worker_count_eval=0,
    )
    self.assertIsInstance(config.per_device_batch_size, float)
    self.assertEqual(config.global_batch_size_to_load_eval, len(live_devices))
    with mock.patch.object(elastic_utils, "live_devices", return_value=live_devices):
      eval_iter = grain_data_processing.make_grain_eval_iterator(config, self.mesh, self.process_indices)
    self.addCleanup(eval_iter.close)
    batch = next(eval_iter)
    expected_shape = (config.global_batch_size_to_load_eval, config.max_target_length)
    self.assertEqual({k: v.shape for k, v in batch.items()}, {k: expected_shape for k in batch})


# TODO: Migrate this test to XLML
@pytest.mark.skip(reason="Flaky test")
class GrainArrayRecordAutoTuneTest(_GrainArrayRecordSetup, GrainBaseProcessingTest, unittest.TestCase):
  """Test grain data processing with auto-tuning enabled (grain_worker_count=-1)."""

  @classmethod
  def setUpClass(cls):
    super().setUpClass()
    cls.config = cls._make_config(grain_ram_budget_mb=512, grain_worker_count=-1)  # Enable auto-tuning


class GrainArrayRecordTiktokenTest(_GrainArrayRecordSetup, GrainBaseProcessingTest, unittest.TestCase):
  """Test grain data processing with tiktoken tokenizer."""

  @classmethod
  def setUpClass(cls):
    super().setUpClass()
    cls.config = cls._make_config(
        tokenizer_type="tiktoken",
        tokenizer_path=os.path.join(MAXTEXT_ASSETS_ROOT, "tokenizers", "tokenizer_llama3.tiktoken"),
    )


class GrainArrayRecordHFTokenizerTest(_GrainArrayRecordSetup, GrainBaseProcessingTest, unittest.TestCase):
  """Test grain data processing with HuggingFace tokenizer."""

  @classmethod
  def setUpClass(cls):
    super().setUpClass()
    cls.config = cls._make_config(
        tokenizer_type="huggingface",
        tokenizer_path=os.path.join(MAXTEXT_ASSETS_ROOT, "tokenizers", "qwen3-tokenizer"),
    )


class GrainArrayRecordBestFitPackingTest(_GrainArrayRecordSetup, GrainBaseProcessingTest, unittest.TestCase):
  """Test grain data processing with best_fit packing strategy."""

  @classmethod
  def setUpClass(cls):
    super().setUpClass()
    cls.config = cls._make_config(grain_packing_type="best_fit")


class _GrainParquetSetup:
  """Private setup mixin for Parquet tests.

  No test methods here — inherit this alongside GrainBaseProcessingTest (and
  optionally GrainDeterminismMixin) to compose the desired test surface.
  """

  @classmethod
  def setUpClass(cls):
    """Common setup for Parquet format.

    Runs once per class: the cached train iterator in GrainBaseProcessingTest is class-level, so per-test config/mesh
    rebuilds were pure overhead.
    """
    super().setUpClass()
    temp_dir = tempfile.gettempdir()
    decoupled = is_decoupled()

    if decoupled:
      dataset_root = get_test_dataset_path()
      grain_train_file = os.path.join(
          dataset_root,
          "hf",
          "c4",
          "c4-train-00000-of-01637.parquet",
      )
      base_output_directory = get_test_base_output_directory()
    else:
      grain_train_file = os.path.join(
          temp_dir,
          "gcsfuse",
          "hf",
          "c4",
          "c4-train-00000-of-01637.parquet",
      )
      base_output_directory = "gs://max-experiments/"

    cls.config = pyconfig.initialize(
        [sys.argv[0], get_test_config_path()],
        per_device_batch_size=1,
        run_name="test",
        mesh_axes=["data"],
        logical_axis_rules=[["batch", "data"]],
        data_sharding=["data"],
        base_output_directory=base_output_directory,
        dataset_type="grain",
        grain_file_type="parquet",
        grain_train_files=grain_train_file,
        grain_worker_count=_TEST_GRAIN_WORKER_COUNT,
        grain_per_worker_buffer_size=1,
        tokenizer_path=os.path.join(MAXTEXT_ASSETS_ROOT, "tokenizers", "tokenizer.default"),
        enable_checkpointing=False,
        max_target_length=_TEST_MAX_TARGET_LENGTH,
    )
    cls.mesh_shape_1d = (len(jax.devices()),)
    cls.mesh = Mesh(mesh_utils.create_device_mesh(cls.mesh_shape_1d), cls.config.mesh_axes)
    cls.process_indices = input_pipeline_interface.get_process_loading_real_data(
        cls.config.data_sharding,
        cls.config.global_batch_size_to_load,
        cls.config.global_batch_size_to_train_on,
        cls.config.max_target_length,
        cls.mesh,
    )

  @classmethod
  def _make_config(cls, **overrides):
    """Re-initialize config with base params, applying any overrides."""
    kwargs = {
        "per_device_batch_size": 1,
        "run_name": "test",
        "mesh_axes": ["data"],
        "logical_axis_rules": [["batch", "data"]],
        "data_sharding": ["data"],
        "base_output_directory": cls.config.base_output_directory,
        "dataset_type": "grain",
        "grain_file_type": "parquet",
        "grain_train_files": cls.config.grain_train_files,
        "grain_worker_count": _TEST_GRAIN_WORKER_COUNT,
        "grain_per_worker_buffer_size": 1,
        "tokenizer_path": os.path.join(MAXTEXT_ASSETS_ROOT, "tokenizers", "tokenizer.default"),
        "enable_checkpointing": False,
        "max_target_length": _TEST_MAX_TARGET_LENGTH,
        **overrides,
    }
    return pyconfig.initialize([sys.argv[0], get_test_config_path()], **kwargs)


class GrainParquetProcessingTest(_GrainParquetSetup, GrainBaseProcessingTest, unittest.TestCase):
  """Test grain data processing with Parquet format.

  In decoupled mode, reads directly from GCS. Otherwise, reads from GCSFUSE mounted path.
  Inherits test_train_ds only: parquet and tfrecord share the same file-sharding/interleave/shuffle branch in
  get_datasets, so determinism is covered by GrainTFRecordProcessingTest (which mixes in GrainDeterminismMixin).
  Variant subclasses should inherit _GrainParquetSetup + GrainBaseProcessingTest
  directly to get only test_train_ds.
  """


@pytest.mark.external_training
class GrainSFTParquetProcessingTest(_GrainParquetSetup, unittest.TestCase):
  """Tests the SFT pipeline end-to-end using the real ultrachat_200k parquet dataset."""

  @classmethod
  def setUpClass(cls):
    """Initializes the SFT Parquet config and class-level train iterator."""
    super().setUpClass()
    cls.config = cls._make_config(
        grain_train_files="gs://maxtext-dataset/hf/ultrachat_200k/train_sft-*.parquet",
        base_output_directory="gs://max-experiments/",
        use_sft=True,
        sft_train_on_completion_only=True,
        train_data_columns=["messages"],
        tokenizer_type="huggingface",
        tokenizer_path=os.path.join(MAXTEXT_ASSETS_ROOT, "tokenizers", "qwen3-tokenizer"),
        packing=True,
        # Keep the pre-existing length: chat prompts are trimmed to this length before prompt masking is checked.
        max_target_length=128,
    )
    cls.train_iter = grain_data_processing.make_grain_train_iterator(cls.config, cls.mesh, cls.process_indices)

  def test_train_ds(self):
    expected_shape = [jax.device_count(), self.config.max_target_length]
    batch = next(self.train_iter)

    # Assert all the required packing and target tensors were generated
    self.assertEqual(
        {k: list(v.shape) for k, v in batch.items()},
        {
            "inputs": expected_shape,
            "inputs_position": expected_shape,
            "inputs_segmentation": expected_shape,
            "targets": expected_shape,
            "targets_position": expected_shape,
            "targets_segmentation": expected_shape,
        },
    )

    # check to see that if prompts are masked, targets will differ from inputs
    has_masked_tokens = np.any(batch["inputs"] != batch["targets"])
    self.assertTrue(bool(has_masked_tokens), "Targets array should differ from inputs array due to prompt masking.")


class _GrainTFRecordSetup:
  """Private setup mixin for TFRecord tests.

  No test methods here — inherit this alongside GrainBaseProcessingTest (and
  optionally GrainDeterminismMixin) to compose the desired test surface.
  """

  @classmethod
  def setUpClass(cls):
    """Common setup for TFRecord format

    Runs once per class: the cached train iterator in GrainBaseProcessingTest is class-level, so per-test config/mesh
    rebuilds were pure overhead.
    """
    super().setUpClass()
    temp_dir = tempfile.gettempdir()
    decoupled = is_decoupled()

    if decoupled:
      dataset_root = get_test_dataset_path()
      grain_train_file = os.path.join(
          dataset_root,
          "c4",
          "en",
          "3.0.1",
          "__local_c4_builder-train.tfrecord-00000-of-00008",
      )
      base_output_directory = get_test_base_output_directory()
    else:
      grain_train_file = os.path.join(
          temp_dir,
          "gcsfuse",
          "c4",
          "en",
          "3.0.1",
          "c4-train.tfrecord-00000-of-01024",
      )
      base_output_directory = "gs://max-experiments/"

    config_file = get_test_config_path()
    cls.config = pyconfig.initialize(
        [sys.argv[0], config_file],
        per_device_batch_size=1,
        run_name="test",
        mesh_axes=["data"],
        logical_axis_rules=[["batch", "data"]],
        data_sharding=["data"],
        base_output_directory=base_output_directory,
        dataset_type="grain",
        grain_file_type="tfrecord",
        grain_train_files=grain_train_file,
        grain_worker_count=_TEST_GRAIN_WORKER_COUNT,
        grain_per_worker_buffer_size=1,
        tokenizer_path=os.path.join(MAXTEXT_ASSETS_ROOT, "tokenizers", "tokenizer.default"),
        enable_checkpointing=False,
        max_target_length=_TEST_MAX_TARGET_LENGTH,
    )
    cls.mesh_shape_1d = (len(jax.devices()),)
    cls.mesh = Mesh(mesh_utils.create_device_mesh(cls.mesh_shape_1d), cls.config.mesh_axes)
    cls.process_indices = input_pipeline_interface.get_process_loading_real_data(
        cls.config.data_sharding,
        cls.config.global_batch_size_to_load,
        cls.config.global_batch_size_to_train_on,
        cls.config.max_target_length,
        cls.mesh,
    )

  @classmethod
  def _make_config(cls, **overrides):
    """Re-initialize config with base params, applying any overrides."""
    kwargs = {
        "per_device_batch_size": 1,
        "run_name": "test",
        "mesh_axes": ["data"],
        "logical_axis_rules": [["batch", "data"]],
        "data_sharding": ["data"],
        "base_output_directory": cls.config.base_output_directory,
        "dataset_type": "grain",
        "grain_file_type": "tfrecord",
        "grain_train_files": cls.config.grain_train_files,
        "grain_worker_count": _TEST_GRAIN_WORKER_COUNT,
        "grain_per_worker_buffer_size": 1,
        "tokenizer_path": os.path.join(MAXTEXT_ASSETS_ROOT, "tokenizers", "tokenizer.default"),
        "enable_checkpointing": False,
        "max_target_length": _TEST_MAX_TARGET_LENGTH,
        **overrides,
    }
    return pyconfig.initialize([sys.argv[0], get_test_config_path()], **kwargs)


class GrainTFRecordProcessingTest(_GrainTFRecordSetup, GrainDeterminismMixin, GrainBaseProcessingTest, unittest.TestCase):
  """Test grain data processing with TFRecord format.

  In decoupled mode, reads directly from GCS. Otherwise, reads from GCSFUSE mounted path.
  Inherits test_train_ds, test_batch_determinism, and test_for_loop_repeatable.
  Variant subclasses should inherit _GrainTFRecordSetup + GrainBaseProcessingTest
  directly to get only test_train_ds.
  """

  def test_config_accepts_tfds_tfrecord_fallback(self):
    config = self._make_config(
        grain_train_files="",
        dataset_path="gs://maxtext-dataset",
        dataset_name="c4/en:3.0.1",
        train_split="train",
        eval_interval=0,
    )
    self.assertEqual(config.grain_train_files, "")


class GrainTFRecordPreTokenizedProcessingTest(_GrainTFRecordSetup, GrainBaseProcessingTest, unittest.TestCase):
  """Test grain data processing with a pre-tokenized TFRecord dataset (tokenize_train_data=False).

  Uses c4/en/3.0.5 validation_tokenized_5662seqs split, which stores token IDs
  in an 'ids' int64 column rather than raw text.
  """

  @classmethod
  def setUpClass(cls):
    """Initializes the pre-tokenized TFRecord config."""
    super().setUpClass()
    base = get_test_dataset_path() if is_decoupled() else os.path.join(tempfile.gettempdir(), "gcsfuse")
    grain_train_file = os.path.join(base, "c4", "en", "3.0.5", "c4-validation_tokenized_5662seqs.tfrecord-00000-of-00001")
    cls.config = cls._make_config(
        grain_train_files=grain_train_file,
        tokenize_train_data=False,
        train_data_columns=["ids"],
        packing=False,
    )


class GrainFewerFilesThanHostsTest(_GrainTFRecordSetup, GrainBaseProcessingTest, unittest.TestCase):
  """Tests data loading when file count < dataloading_host_count.

  _GrainTFRecordSetup provides a single TFRecord file. Overriding process_indices
  to [0, 1] makes make_grain_train_iterator use dataloading_host_count=2, simulating
  the undersized scenario without a real multi-host runner. The inherited test_train_ds
  then validates the full batch shape through this code path.
  """

  @classmethod
  def setUpClass(cls):
    super().setUpClass()
    # Simulate 2 dataloading hosts with only 1 file to trigger the
    # fewer-files-than-hosts path in get_datasets via make_grain_train_iterator.
    cls.process_indices = [0, 1]

  def test_raises_when_grain_worker_count_exceeds_files_per_host(self):
    # 1 file, 2 hosts (via process_indices=[0,1]) → files_per_host=1;
    # grain_worker_count=2 must raise.
    config = self._make_config(grain_worker_count=2)
    with self.assertRaises(ValueError):
      grain_data_processing.make_grain_train_iterator(config, self.mesh, self.process_indices)

  def test_allows_grain_worker_count_equal_to_files_per_host(self):
    # Positive control for the raise above (the class setup loads with 0 workers, so it cannot serve as one): 1 worker
    # for 1 file per host is the largest allowed count. get_datasets only builds the lazy dataset, so no worker
    # subprocess is started.
    grain_data_processing.get_datasets(
        self.config.grain_train_files,
        "tfrecord",
        shuffle=False,
        shuffle_seed=0,
        shuffle_buffer_size=1,
        num_epoch=1,
        dataloading_host_index=0,
        dataloading_host_count=len(self.process_indices),
        grain_worker_count=1,
        grain_num_threads=1,
        grain_prefetch_buffer_size=1,
        grain_data_source_max_workers=1,
    )


class _PadEqualsEosTokenizer:
  """Hugging Face tokenizer stand-in with DeepSeek's pad == eos == 1 and `<｜▁pad▁｜>` at id 2."""

  _VOCAB = {"<｜begin▁of▁sentence｜>": 0, "<｜end▁of▁sentence｜>": 1, "<｜▁pad▁｜>": 2}

  def __init__(self):
    self.chat_template = None
    self.bos_token_id = 0
    self.eos_token_id = 1
    self.unk_token_id = None
    self.pad_token = "<｜end▁of▁sentence｜>"

  @property
  def pad_token_id(self):
    return self._VOCAB[self.pad_token]

  def get_vocab(self):
    return dict(self._VOCAB)


class GrainSftPadIdTest(unittest.TestCase):
  """The grain SFT pipeline uses the remapped pad id for prompt masking, padding and the tokenizer."""

  def test_sft_pipeline_uses_remapped_pad_id(self):
    dataset = mock.MagicMock()
    dataset.map.return_value = dataset
    base_tokenizer = SimpleNamespace(tokenizer=_PadEqualsEosTokenizer(), pad_id=1)
    config = SimpleNamespace(sft_train_on_completion_only=True, max_target_length=8, chat_template=None)

    with (
        mock.patch.object(grain_data_processing.data_processing_utils, "parse_and_keep_features", return_value=dataset),
        mock.patch.object(
            grain_data_processing.data_processing_utils, "get_tokenizer_and_pad_id", return_value=(base_tokenizer, 1)
        ),
        mock.patch.object(grain_data_processing.data_processing_utils, "validate_and_configure_sft_columns"),
        mock.patch.object(grain_data_processing.data_processing_utils, "get_local_batch_size", return_value=1),
        mock.patch.object(grain_data_processing.data_processing_utils, "format_and_batch", return_value=dataset) as fmt,
        mock.patch.object(
            grain_data_processing.data_processing_utils, "apply_multiprocessing_and_prefetch", return_value=dataset
        ),
    ):
      grain_data_processing.sft_preprocessing_pipeline(
          dataset, config, ["messages"], tokenize=True, grain_worker_count=0, grain_per_worker_buffer_size=1
      )

    masking = [
        c.args[0] for c in dataset.map.call_args_list if isinstance(c.args[0], input_pipeline_utils.SFTPromptMasking)
    ]
    self.assertEqual(len(masking), 1)
    self.assertEqual(masking[0].unk_id, 2)
    self.assertEqual(fmt.call_args.args[3], 2)
    self.assertEqual(base_tokenizer.pad_id, 2)


class GrainElasticDataReplicaTest(unittest.TestCase):
  """ElasticIterator with several data replicas per process (num_data_replicas_per_process > 1)."""

  def test_each_replica_gets_its_own_batch(self):
    num_replicas, replica_batch, steps = 2, 4, 3
    batches = {}
    for replica in range(num_replicas):
      config = SimpleNamespace(
          global_batch_size_to_load=replica_batch,
          logical_global_batch_size_to_load=None,
          num_data_replicas_per_process=num_replicas,
          data_replica_index=replica,
          grain_num_threads=1,
          grain_prefetch_buffer_size=1,
          packing=False,
          use_tunix_gradient_accumulation=False,
          gradient_accumulation_steps=1,
      )
      # The shard arguments make_grain_train_iterator passes on one loading process.
      with mock.patch.object(input_pipeline_utils.jax, "process_index", return_value=0):
        shard_index, shard_count = input_pipeline_utils.get_dataloading_shard(config, [0])
      iterator = iter(
          grain_data_processing._make_elastic_iterator(  # pylint: disable=protected-access
              grain.MapDataset.range(64),
              config,
              lambda dataset: dataset,
              shard_index=shard_index,
              shard_count=shard_count,
          )
      )
      batches[replica] = [next(iterator).tolist() for _ in range(steps)]
    for replica in range(num_replicas):
      self.assertEqual([len(b) for b in batches[replica]], [replica_batch] * steps)
    # Together the replicas read each step's global batch of all replicas, without overlap.
    for step in range(steps):
      rows = batches[0][step] + batches[1][step]
      self.assertEqual(sorted(rows), list(range(step * 8, (step + 1) * 8)))


class GrainTrainIteratorCheckpointShardTest(unittest.TestCase):
  """make_grain_train_iterator gives each iterator the shard of its Grain state file among the loading processes."""

  def _config(self, **overrides):
    ar_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "assets/local_datasets/c4_en_dataset_minimal/c4/en/3.0.1/c4-train.array_record-*",
    )
    return pyconfig.initialize(
        [sys.argv[0], get_test_config_path()],
        run_name="test_checkpoint_shard",
        base_output_directory=get_test_local_output_directory(),
        enable_checkpointing=False,
        dataset_type="grain",
        grain_file_type="arrayrecord",
        grain_train_files=ar_path,
        grain_worker_count=0,
        enable_data_shuffling=False,
        packing=False,
        tokenizer_path=os.path.join(MAXTEXT_ASSETS_ROOT, "tokenizers", "tokenizer.default"),
        max_target_length=16,
        mesh_axes=["data"],
        logical_axis_rules=[["batch", "data"]],
        data_sharding=["data"],
        **overrides,
    )

  def _train_iterator(self, config, process_index, process_indices):
    mesh = Mesh(mesh_utils.create_device_mesh((jax.device_count(),)), config.mesh_axes)
    with mock.patch.object(input_pipeline_utils.jax, "process_index", return_value=process_index):
      iterator = grain_data_processing.make_grain_train_iterator(config, mesh, process_indices)
    for it in iterator if isinstance(iterator, list) else [iterator]:
      self.addCleanup(it.close)
    return iterator

  def test_checkpoint_shard_is_the_position_among_loading_processes(self):
    iterator = self._train_iterator(self._config(per_device_batch_size=1), 3, [1, 3])
    self.assertEqual(iterator.checkpoint_shard, (1, 2))

  def test_scale_down_list_gets_one_checkpoint_shard_per_iterator(self):
    config = self._config(per_device_batch_size=2, expansion_factor_real_data=0.5)
    iterators = self._train_iterator(config, 3, [1, 3])
    self.assertEqual([it.checkpoint_shard for it in iterators], [(1, 4), (3, 4)])


def _write_arrayrecord(path: str, prefix: str, count: int = 50) -> None:
  """Writes a temporary ArrayRecord shard with sequential UTF-8 records."""
  from array_record.python import array_record_module  # pylint: disable=import-outside-toplevel

  writer = array_record_module.ArrayRecordWriter(path, "group_size:1")
  for i in range(count):
    writer.write(f"{prefix}_{i}".encode("utf-8"))
  writer.close()


class GrainMixtureCheckpointUpdateTest(unittest.TestCase):
  """Tests mid-training mixture weight and component updates when restoring from a checkpoint."""

  def test_checkpoint_restore_with_updated_mixture_config(self):
    """Restoring a mixture checkpoint preserves existing component offsets and starts new components at 0."""
    with tempfile.TemporaryDirectory() as tmpdir:
      ds1_path = os.path.join(tmpdir, "ds1.array_record")
      ds2_path = os.path.join(tmpdir, "ds2.array_record")
      ds3_path = os.path.join(tmpdir, "ds3.array_record")
      _write_arrayrecord(ds1_path, "ds1")
      _write_arrayrecord(ds2_path, "ds2")
      _write_arrayrecord(ds3_path, "ds3")

      mix_v1_path = os.path.join(tmpdir, "mixture_v1.json")
      with open(mix_v1_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "ds1": {"path": ds1_path, "weight": 0.4},
                "ds2": {"path": ds2_path, "weight": 0.6},
            },
            f,
        )

      ds_v1 = grain_data_processing.get_datasets(
          "",
          "arrayrecord",
          shuffle=False,
          shuffle_seed=0,
          shuffle_buffer_size=1,
          num_epoch=1,
          dataloading_host_index=0,
          dataloading_host_count=1,
          grain_worker_count=0,
          grain_num_threads=4,
          grain_prefetch_buffer_size=16,
          grain_data_source_max_workers=2,
          mixture_config_path=mix_v1_path,
      )
      it_v1 = iter(ds_v1)
      before_ckpt = [next(it_v1).decode("utf-8") for _ in range(10)]
      ds2_seen_before = [x for x in before_ckpt if x.startswith("ds2_")]
      self.assertTrue(ds2_seen_before)
      self.assertEqual(ds2_seen_before, [f"ds2_{i}" for i in range(len(ds2_seen_before))])
      ckpt_state = it_v1.get_state()
      if hasattr(it_v1, "close"):
        it_v1.close()

      # Update mixture mid-training: drop ds1, change ds2 weight, and add new ds3.
      mix_v2_path = os.path.join(tmpdir, "mixture_v2.json")
      with open(mix_v2_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "ds2": {"path": ds2_path, "weight": 0.5},
                "ds3": {"path": ds3_path, "weight": 0.5},
            },
            f,
        )

      ds_v2 = grain_data_processing.get_datasets(
          "",
          "arrayrecord",
          shuffle=False,
          shuffle_seed=0,
          shuffle_buffer_size=1,
          num_epoch=1,
          dataloading_host_index=0,
          dataloading_host_count=1,
          grain_worker_count=0,
          grain_num_threads=4,
          grain_prefetch_buffer_size=16,
          grain_data_source_max_workers=2,
          mixture_config_path=mix_v2_path,
      )
      it_v2 = iter(ds_v2)
      it_v2.set_state(ckpt_state)
      after_ckpt = [next(it_v2).decode("utf-8") for _ in range(10)]
      if hasattr(it_v2, "close"):
        it_v2.close()

      self.assertFalse(any(x.startswith("ds1_") for x in after_ckpt))
      ds2_seen_after = [x for x in after_ckpt if x.startswith("ds2_")]
      ds3_seen_after = [x for x in after_ckpt if x.startswith("ds3_")]
      self.assertTrue(ds2_seen_after)
      self.assertTrue(ds3_seen_after)
      # Existing ds2 resumes from its exact next index without repeating or skipping records.
      start_idx = len(ds2_seen_before)
      self.assertEqual(ds2_seen_after, [f"ds2_{start_idx + i}" for i in range(len(ds2_seen_after))])
      # Newly added ds3 starts cleanly from index 0.
      self.assertEqual(ds3_seen_after, [f"ds3_{i}" for i in range(len(ds3_seen_after))])


class GrainMixtureReadOptionsBudgetTest(parameterized.TestCase):
  """Tests per-component ReadOptions budgeting and weight validation for ArrayRecord mixtures."""

  @parameterized.named_parameters(
      ("ceil_budget", "a,0.05;b,0.25;c,0.70", 16, 500, [(1, 25), (4, 125), (12, 350)]),
      ("avoids_float_overshoot", "a,0.07;b,0.93", 16, 100, [(2, 7), (15, 93)]),
      ("caps_threads_at_buffer", "a,0.25;b,0.75", 16, 4, [(1, 1), (3, 3)]),
      ("zero_disables_prefetch", "a,3;b,7", 0, 0, [(0, 0), (0, 0)]),
  )
  def test_mixture_budgets_read_options(self, pattern, num_threads, buffer_size, expected):
    recorded = []

    def make_mock_ds(_source):
      ds = mock.MagicMock()
      ds.repeat.return_value = ds
      ds.__getitem__.return_value = ds
      ds.to_iter_dataset.side_effect = (
          lambda read_options: recorded.append((read_options.num_threads, read_options.prefetch_buffer_size)) or ds
      )
      return ds

    with (
        mock.patch.object(grain_data_processing, "find_data_files", side_effect=lambda p, **_: [f"{p}_0"]),
        mock.patch.object(grain_data_processing.grain, "ArrayRecordDataSource"),
        mock.patch.object(grain_data_processing.grain.MapDataset, "source", side_effect=make_mock_ds),
        mock.patch.object(grain_data_processing.grain.IterDataset, "mix", return_value=mock.MagicMock()),
    ):
      grain_data_processing.get_datasets(pattern, "arrayrecord", False, 0, 1, 1, 0, 1, 0, num_threads, buffer_size, 3)
    self.assertEqual(recorded, expected)

  def test_rejects_non_positive_mixture_weights(self):
    for bad in ("a,0;b,1", "a,-0.1;b,1.1"):
      with self.assertRaisesRegex(ValueError, "must be > 0"):
        arrayrecord_utils.parse_arrayrecord_patterns(bad)

  def test_reads_gs_mixture_config_from_cloud_storage(self):
    raw = json.dumps({"a": {"path": "gs://b/a*", "weight": 0.25}, "b": {"path": "gs://b/b*", "weight": 0.75}})
    with mock.patch.object(arrayrecord_utils.epath.Path, "read_text", autospec=True, return_value=raw) as read_text:
      parsed = arrayrecord_utils.parse_arrayrecord_patterns("", "gs://b/mix.json")
      read_text.assert_called_once_with(arrayrecord_utils.epath.Path("gs://b/mix.json"), encoding="utf-8")
      self.assertEqual(parsed, (["a", "b"], ["gs://b/a*", "gs://b/b*"], [0.25, 0.75]))


def _elastic_cfg(global_batch, **overrides):
  """Minimal duck-typed config for `_make_elastic_iterator` and `format_and_batch`."""
  fields = {
      "global_batch_size_to_load": global_batch,
      "logical_global_batch_size_to_load": None,
      "grain_num_threads": 2,
      "grain_prefetch_buffer_size": 4,
      "packing": False,
      "add_bos": False,
      "use_tunix_gradient_accumulation": False,
      "gradient_accumulation_steps": 1,
  }
  fields.update(overrides)
  return SimpleNamespace(**fields)


def _identity_preprocessing(dataset):
  return dataset


def _token_pipeline(cfg, tokens=lambda i: np.full((3,), i + 1, dtype=np.int32)):
  """A pretraining-style `preprocessing_fn`: element `i` becomes `tokens(i)` (inputs and targets), packed per `cfg`."""

  def pipeline(dataset, local_batch_size=None):
    dataset = dataset.map(lambda i: {"inputs": tokens(i), "targets": tokens(i)})
    return data_processing_utils.format_and_batch(
        dataset, cfg, local_batch_size, 0, ("inputs", "targets"), None, elastic=True
    )

  return pipeline


def _make_colocated_remote_iterators(testcase, get_ds_fn, preprocessing_fn, global_shape):
  """Builds one `RemoteIterator` per colocated process over a simulated 3-host mesh."""
  devices = [mock.Mock(process_index=p) for p in (1, 2, 3, 1, 2, 3)]
  remote_iterators = []
  for local_process in (1, 2, 3):
    remote_it = multihost_dataloading.RemoteIterator(
        get_ds_fn=get_ds_fn,
        preprocessing_fn=preprocessing_fn,
        global_shape=global_shape,
        checkpoint_path="",
        elastic=True,
    )
    sharding = SimpleNamespace(
        device_set=set(devices), addressable_devices={d for d in devices if d.process_index == local_process}
    )
    remote_it.build(SimpleNamespace(sharding=sharding))
    remote_iterators.append(remote_it)
  testcase.addCleanup(lambda: [it.close() for it in remote_iterators])
  return remote_iterators


class GrainElasticVirtualShardTest(parameterized.TestCase):
  """ElasticIterator over IterDatasets built from virtual shards (dataset mixtures and packing)."""

  def _write_mixture(self, tmpdir, weights, count=60):
    """Writes temporary ArrayRecord files and a mixture JSON config."""
    mixture = {}
    for name, weight in weights.items():
      path = os.path.join(tmpdir, f"{name}_{count}.array_record")
      if not os.path.exists(path):
        _write_arrayrecord(path, name, count)
      mixture[name] = {"path": path, "weight": weight}
    mixture_path = os.path.join(tmpdir, f"mixture_{len(weights)}_{count}_{sum(weights.values())}.json")
    with open(mixture_path, "w", encoding="utf-8") as f:
      json.dump(mixture, f)
    return mixture_path

  def _get_mixture(self, mixture_path, num_shards, shard_count, num_epoch=1, **kwargs):
    return grain_data_processing.get_datasets(
        "",
        "arrayrecord",
        shuffle=True,
        shuffle_seed=3,
        shuffle_buffer_size=1,
        num_epoch=num_epoch,
        dataloading_host_index=0,
        dataloading_host_count=shard_count,
        grain_worker_count=0,
        grain_num_threads=kwargs.pop("grain_num_threads", 4),
        grain_prefetch_buffer_size=kwargs.pop("grain_prefetch_buffer_size", 16),
        grain_data_source_max_workers=2,
        mixture_config_path=mixture_path,
        elastic=True,
        elastic_num_shards=num_shards,
        **kwargs,
    )

  def _make_hosts(self, ds, shard_count, global_batch, preprocessing_fn=_identity_preprocessing, cfg=None):
    cfg = cfg or _elastic_cfg(global_batch)
    hosts = [
        grain_data_processing._make_elastic_iterator(  # pylint: disable=protected-access
            ds, cfg, preprocessing_fn, shard_index=h, shard_count=shard_count
        )
        for h in range(shard_count)
    ]
    self.addCleanup(lambda: [it.close() for it in hosts])
    return hosts

  @staticmethod
  def _read(hosts, steps):
    return [x.decode("utf-8") for _ in range(steps) for it in hosts for x in next(it).tolist()]

  def test_mixture_reads_without_duplicates_and_assigns_virtual_shards(self):
    with tempfile.TemporaryDirectory() as tmpdir:
      mixture_path = self._write_mixture(tmpdir, {"a": 0.5, "b": 0.5}, count=40)
      ds = self._get_mixture(mixture_path, num_shards=4, shard_count=2)
      hosts = self._make_hosts(ds, shard_count=2, global_batch=8)
      seen = self._read(hosts, steps=8)
      # A colocated host of 4, on 2 live slices of 3, sizes the shards for all slices: 3 x 4 / 2 = 6.
      auto_ds = self._get_mixture(mixture_path, num_shards=0, shard_count=4, elastic_auto_slice_counts=(2, 3))
      auto_hosts = self._make_hosts(auto_ds, shard_count=4, global_batch=8)
    self.assertLen(set(seen), 64)
    self.assertEqual({x.split("_")[0] for x in seen}, {"a", "b"})
    self.assertEqual((sorted(hosts[0].get_shard_states()), sorted(hosts[1].get_shard_states())), ([0, 2], [1, 3]))
    self.assertEqual(sorted(auto_hosts[0].get_shard_states()), [0, 4])

  @parameterized.named_parameters(("scale_up", 2, 4), ("scale_down", 4, 2))
  def test_mixture_shard_states_restore_with_another_host_count(self, before, after):
    with tempfile.TemporaryDirectory() as tmpdir:
      old_mix = self._write_mixture(tmpdir, {"a": 0.5, "b": 0.5}, count=200)
      old_hosts = self._make_hosts(self._get_mixture(old_mix, 8, before), before, global_batch=8)
      seen_before = self._read(old_hosts, steps=3)
      shard_states = {}
      for it in old_hosts:
        shard_states.update(it.get_shard_states())
      self.assertEqual(sorted(shard_states), list(range(8)))
      new_mix = self._write_mixture(tmpdir, {"a": 0.25, "b": 0.75}, count=200)
      new_hosts = self._make_hosts(self._get_mixture(new_mix, 8, after), after, global_batch=8)
      for h, it in enumerate(new_hosts):
        it.set_shard_states({k: v for k, v in shard_states.items() if k % after == h})
      seen_after = self._read(new_hosts, steps=6)
    self.assertLen(set(seen_before + seen_after), len(seen_before) + len(seen_after))
    self.assertBetween(sum(x.startswith("a_") for x in seen_after) / len(seen_after), 0.15, 0.35)

  def test_multi_component_mixture_and_thread_warning(self):
    hosts = 2
    ds = grain_data_processing._mix_iter_datasets(  # pylint: disable=protected-access
        [grain.MapDataset.range(i * 100, (i + 1) * 100) for i in range(3)],
        [1.0] * 3,
        [f"c{i}" for i in range(3)],
        False,
        0,
        2,
        0,
        hosts,
        8,
        32,
        4,
    )
    it = grain_data_processing._make_elastic_iterator(  # pylint: disable=protected-access
        ds, _elastic_cfg(hosts), _identity_preprocessing, shard_index=0, shard_count=hosts
    )
    self.addCleanup(it.close)
    seen = [int(next(it)[0]) for _ in range(12)]
    self.assertLen(set(seen), len(seen))
    with mock.patch.object(grain_data_processing.max_logging, "warning") as warning:
      grain_data_processing._warn_if_many_interleave_threads(30, 32, 8)  # pylint: disable=protected-access
      warning.assert_not_called()
      grain_data_processing._warn_if_many_interleave_threads(30, 32, 2)  # pylint: disable=protected-access
      self.assertIn("480 interleave threads", warning.call_args.args[0])

  def test_virtual_shard_validation_and_mapdataset_fallback(self):
    with self.assertRaisesRegex(ValueError, "grain_elastic_num_shards"):
      grain_data_processing._make_elastic_virtual_shards(  # pylint: disable=protected-access
          grain.MapDataset.range(10), 2, 4, 1, 1
      )
    with tempfile.TemporaryDirectory() as tmpdir:
      mix_path = self._write_mixture(tmpdir, {"a": 0.5, "b": 0.5}, count=4)
      with self.assertRaisesRegex(ValueError, "grain_elastic_num_shards > 0"):
        self._get_mixture(mix_path, num_shards=0, shard_count=1)
      single_path = os.path.join(tmpdir, "a_4.array_record")
      map_ds = grain_data_processing.get_datasets(
          single_path, "arrayrecord", False, 0, 1, 1, 0, 2, 0, 1, 1, 1, elastic=True
      )
      self.assertIsInstance(map_ds, grain.MapDataset)

    ds = grain_data_processing._make_elastic_virtual_shards(  # pylint: disable=protected-access
        grain.MapDataset.range(16), 2, 1, 1, 1
    )
    with self.assertRaisesRegex(ValueError, "grain_worker_count=0"):
      grain_data_processing._make_elastic_iterator(  # pylint: disable=protected-access
          ds, _elastic_cfg(4), _identity_preprocessing, 0, 1, mp_opts=grain.MultiprocessingOptions(num_workers=1)
      )
    # A padded logical batch over 4 shards: P divisible by 4 and 4 <= L <= P, so every shard has a real row per step.
    ds = grain_data_processing._make_elastic_virtual_shards(  # pylint: disable=protected-access
        grain.MapDataset.range(16), 4, 4, 1, 1
    )
    for physical, logical in ((8, 2), (6, 4), (8, 12)):
      with self.assertRaisesRegex(ValueError, r"number of data-loading shards \(4\)"):
        grain_data_processing._make_elastic_iterator(  # pylint: disable=protected-access
            ds, _elastic_cfg(physical, logical_global_batch_size_to_load=logical), _identity_preprocessing, 0, 4
        )

  def test_finite_restore_and_short_last_batch(self):
    def make(shard_count):
      ds = grain_data_processing._make_elastic_virtual_shards(  # pylint: disable=protected-access
          grain.MapDataset.range(40), 4, shard_count, 1, 1
      )
      return self._make_hosts(ds, shard_count, global_batch=shard_count)

    old_hosts = make(2)
    seen = [int(next(old_hosts[0])[0]) for _ in range(5)] + [int(next(old_hosts[1])[0]) for _ in range(15)]
    shard_states = {}
    for it in old_hosts:
      shard_states.update(it.get_shard_states())
    (new_host,) = make(1)
    new_host.set_shard_states(shard_states)
    self.assertCountEqual(seen + [int(b[0]) for b in new_host], range(40))

    short_ds = grain_data_processing._make_elastic_virtual_shards(  # pylint: disable=protected-access
        grain.MapDataset.range(10), 2, 1, 1, 1
    )
    (it,) = self._make_hosts(short_ds, shard_count=1, global_batch=4)
    self.assertEqual([len(b) for b in it], [4, 4])
    # Padded: 3 real rows and 1 zero row per step; the last step, with 1 of its 3 rows left, is dropped.
    (it,) = self._make_hosts(short_ds, 1, 4, cfg=_elastic_cfg(4, logical_global_batch_size_to_load=3))
    batches = list(it)
    self.assertEqual([b.tolist()[3:] for b in batches], [[0], [0], [0]])
    self.assertLen({x for b in batches for x in b[:3].tolist()}, 9)

  def test_padded_logical_batch_rotates_real_rows_and_pads_zero_rows(self):
    """Each host reads its share of the logical batch (packed into ceil(L / S) bins) and pads with zero rows."""
    logical, physical, shard_count = 10, 16, 4  # The 4 hosts read 3, 3, 2, 2 rows, rotating each step.
    cfg = _elastic_cfg(
        physical,
        logical_global_batch_size_to_load=logical,
        packing=True,
        grain_packing_type="first_fit",
        max_target_length=8,
        max_segments_per_seq=None,
    )
    ds = grain_data_processing._make_elastic_virtual_shards(  # pylint: disable=protected-access
        grain.MapDataset.range(1000), shard_count, shard_count, 1, 2
    )
    pack = grain.experimental.FirstFitPackIterDataset
    with mock.patch.object(data_processing_utils.grain.experimental, "FirstFitPackIterDataset", wraps=pack) as packer:
      hosts = self._make_hosts(ds, shard_count, physical, preprocessing_fn=_token_pipeline(cfg), cfg=cfg)
    self.assertEqual({c.kwargs["num_packing_bins"] for c in packer.call_args_list}, {3})
    host_rows, row_ids = [0] * shard_count, []
    for _ in range(shard_count):
      step_rows = 0
      for h, it in enumerate(hosts):
        batch = next(it)
        real = np.any(batch["inputs_segmentation"] > 0, axis=1)
        n = int(real.sum())
        self.assertEqual(batch["inputs"].shape, (physical // shard_count, 8))
        np.testing.assert_array_equal(real, np.arange(len(real)) < n)  # Real rows first, then zero rows.
        self.assertFalse(any(np.any(v[n:]) for v in batch.values()))
        host_rows[h] += n
        step_rows += n
        row_ids += [set(row[row > 0].tolist()) for row in batch["inputs"][:n]]
      self.assertEqual(step_rows, logical)
    self.assertEqual(host_rows, [logical] * shard_count)  # Over shard_count steps, every host reads as many rows.
    all_ids = [i for ids in row_ids for i in ids]
    self.assertLen(set(all_ids), len(all_ids))  # No example is read twice.

  def test_padded_shard_states_restore_with_another_host_count(self):
    """3 -> 2 -> 3 hosts, each count with its own physical batch for a logical batch of 10, without duplicates."""
    logical = 10

    def make(shard_count, physical):
      ds = grain_data_processing._make_elastic_virtual_shards(  # pylint: disable=protected-access
          grain.MapDataset.range(1, 10_000), 6, shard_count, 1, 2
      )
      cfg = _elastic_cfg(physical, logical_global_batch_size_to_load=logical)
      return self._make_hosts(ds, shard_count, physical, cfg=cfg)

    def read(hosts, steps):
      seen = []
      for _ in range(steps):
        batches = [next(it) for it in hosts]
        # The hosts rotate in lockstep, so each step holds exactly the logical batch (9 if a host were a step off).
        self.assertEqual(sum(int(np.count_nonzero(b)) for b in batches), logical)
        seen += [int(x) for b in batches for x in b if x]
      return seen

    def move_shard_states(old_hosts, new_hosts):
      shard_states = {k: v for it in old_hosts for k, v in it.get_shard_states().items()}
      for h, it in enumerate(new_hosts):
        it.set_shard_states({k: v for k, v in shard_states.items() if k % len(new_hosts) == h})

    three = make(3, 12)
    seen = read(three, 2)
    two = make(2, 14)
    move_shard_states(three, two)
    seen += read(two, 3)
    three_again = make(3, 15)
    next(three_again[0])  # Past the checkpoint, as before a rollback: the restore puts host 0 back at step 0.
    move_shard_states(two, three_again)
    seen += read(three_again, 2)
    self.assertLen(seen, 7 * logical)
    self.assertLen(set(seen), len(seen))

  def test_packed_colocated_hosts_use_their_mesh_host_count(self):
    cfg = _elastic_cfg(12, packing=True, grain_packing_type="first_fit", max_target_length=8, max_segments_per_seq=None)
    preprocessing_fn = functools.partial(
        grain_data_processing._make_elastic_iterator,  # pylint: disable=protected-access
        config=cfg,
        preprocessing_fn=_token_pipeline(cfg, lambda i: np.arange(1, 2 + i % 5, dtype=np.int32)),
    )

    def get_ds_fn(dataloading_host_index, dataloading_host_count):
      del dataloading_host_index
      return grain_data_processing._make_elastic_virtual_shards(  # pylint: disable=protected-access
          grain.MapDataset.range(1000).repeat(None), 6, dataloading_host_count, 2, 4
      )

    pack = grain.experimental.FirstFitPackIterDataset
    with mock.patch.object(data_processing_utils.grain.experimental, "FirstFitPackIterDataset", wraps=pack) as packer:
      remote_iterators = _make_colocated_remote_iterators(self, get_ds_fn, preprocessing_fn, (12, 8))
    self.assertEqual({c.kwargs["num_packing_bins"] for c in packer.call_args_list}, {4})
    for remote_it in remote_iterators:
      batch = next(remote_it.iterator)
      self.assertEqual(batch["inputs"].shape, (4, 8))
      self.assertIn("inputs_segmentation", batch)

  @parameterized.named_parameters(
      ("first_fit_scale_up", "first_fit", 2, 4),
      ("first_fit_scale_down", "first_fit", 4, 2),
      ("concat_then_split_scale_up", "concat_then_split", 2, 4),
  )
  def test_packed_shard_states_restore_with_another_host_count(self, packing_type, before, after):
    cfg = _elastic_cfg(8, packing=True, grain_packing_type=packing_type, max_target_length=8, max_segments_per_seq=None)
    packing_pipeline = _token_pipeline(cfg)

    def read_tokens(hosts, steps):
      tokens = []
      for _ in range(steps):
        for it in hosts:
          batch = next(it)
          tokens.extend(int(t) for row in batch["inputs"] for t in row if t > 0)
      return tokens

    base_ds = grain.MapDataset.range(200)
    old_hosts = self._make_hosts(
        grain_data_processing._make_elastic_virtual_shards(base_ds, 8, before, 2, 4),  # pylint: disable=protected-access
        before,
        global_batch=8,
        preprocessing_fn=packing_pipeline,
        cfg=cfg,
    )
    tokens_before = read_tokens(old_hosts, steps=2)
    shard_states = {}
    for it in old_hosts:
      shard_states.update(it.get_shard_states())
    self.assertEqual(sorted(shard_states), list(range(8)))

    new_hosts = self._make_hosts(
        grain_data_processing._make_elastic_virtual_shards(base_ds, 8, after, 2, 4),  # pylint: disable=protected-access
        after,
        global_batch=8,
        preprocessing_fn=packing_pipeline,
        cfg=cfg,
    )
    for h, it in enumerate(new_hosts):
      it.set_shard_states({k: v for k, v in shard_states.items() if k % after == h})
    tokens_after = read_tokens(new_hosts, steps=2)
    # Every source example has 3 identical tokens; no example may appear more than once across steps.
    all_tokens = tokens_before + tokens_after
    counts = {tok: all_tokens.count(tok) for tok in set(all_tokens)}
    self.assertTrue(counts and all(c <= 3 for c in counts.values()), counts)
    if packing_type == "first_fit":
      self.assertTrue(set(tokens_before).isdisjoint(tokens_after))


class GrainElasticNumShardsAutoTest(parameterized.TestCase):
  """Tests auto-computation, override, and `make_grain_train_iterator` wiring for `grain_elastic_num_shards`."""

  @staticmethod
  def _pathways_devices(slice_indices, hosts_per_slice, chips_per_host=4):
    """Builds Pathways devices as the controller sees them: every device of every host is process 0, task 0.

    With `slice_indices=None`, the devices of a single-slice job, which have no `slice_index`.
    """
    if slice_indices is None:
      return [SimpleNamespace(process_index=0, task_id=0)] * (hosts_per_slice * chips_per_host)
    return [
        SimpleNamespace(slice_index=s, process_index=0, task_id=0)
        for s in slice_indices
        for _ in range(hosts_per_slice * chips_per_host)
    ]

  @parameterized.named_parameters(
      ("non_colocated_replicas", False, False, 0, [0, 1], 2, [0], 1, (4, None)),
      ("head_node_elastic", False, True, 0, [0], 1, [0, 1, 2], 3, (1, None)),
      # Colocated: each colocated host sizes the shards from its host count and these slice counts.
      ("colocated_non_elastic", True, False, 0, [0], 1, [0], 1, (0, (1, 1))),
      ("colocated_elastic_degraded", True, True, 0, [0], 1, [0, 2], 3, (0, (2, 3))),
      ("colocated_elastic_single_slice", True, True, 0, [0], 1, None, 1, (0, (1, 1))),
      ("explicit_override", True, True, 12, [0], 1, [0, 2], 3, (12, None)),
  )
  def test_resolve_elastic_num_shards(
      self,
      colocated,
      elastic_on,
      explicit_k,
      process_indices,
      replicas,
      active_slices,
      total_slices,
      expected,
  ):
    if colocated:
      devices = self._pathways_devices(active_slices, hosts_per_slice=2)
    else:
      devices = [SimpleNamespace(process_index=p, task_id=p) for p in range(4)]
    mesh = SimpleNamespace(devices=np.array(devices, dtype=object), size=len(devices))
    manager = SimpleNamespace(total_slice_count=total_slices)
    cfg = SimpleNamespace(
        grain_elastic_num_shards=explicit_k,
        colocated_python_data_input=colocated,
        elastic_enabled=elastic_on,
        num_data_replicas_per_process=replicas,
        data_replica_index=0,
    )
    with (
        mock.patch.object(jax, "process_index", return_value=0),
        mock.patch.object(elastic_utils, "elastic_enabled", return_value=elastic_on),
        mock.patch.object(elastic_utils, "elastic_manager", manager if elastic_on else None),
    ):
      # pylint: disable-next=protected-access
      got = grain_data_processing._resolve_elastic_num_shards(cfg, mesh, process_indices)
    self.assertEqual(got, expected)

  def test_make_grain_train_iterator_unpacked_single_source_keeps_zero_shards(self):
    devices = [SimpleNamespace(process_index=p, task_id=p) for p in range(2)]
    mesh = SimpleNamespace(devices=np.array(devices, dtype=object), size=len(devices))
    cfg = SimpleNamespace(
        global_batch_size_to_load=16,
        logical_global_batch_size_to_load=None,
        max_target_length=16,
        grain_file_type="arrayrecord",
        grain_train_files="/unused/data.array_record",
        grain_train_mixture_config_path="",
        grain_train_file_manifest_path="",
        grain_write_file_manifest=False,
        hf_path="",
        dataset_path="",
        dataset_name="",
        train_split="",
        enable_data_shuffling=False,
        data_shuffle_seed=0,
        grain_shuffle_buffer_size=1,
        num_epoch=1,
        grain_worker_count=0,
        grain_per_worker_buffer_size=1,
        grain_num_threads=2,
        grain_prefetch_buffer_size=4,
        grain_data_source_max_workers=2,
        grain_reader_options="",
        grain_use_elastic_iterator=True,
        grain_elastic_num_shards=0,
        packing=False,
        hf_access_token=None,
        train_data_columns=["text"],
        tokenize_train_data=False,
        use_sft=False,
        use_dpo=False,
        use_multimodal=False,
        colocated_python_data_input=False,
        elastic_enabled=False,
        checkpoint_dir="",
        expansion_factor_real_data=-1,
        generate_padding_batch_train=False,
        num_data_replicas_per_process=1,
        data_replica_index=0,
        steps=0,
        mmap_npy_split="",
        use_tunix_gradient_accumulation=False,
        gradient_accumulation_steps=1,
    )
    with (
        mock.patch.object(jax, "process_index", return_value=0),
        mock.patch.object(elastic_utils, "elastic_enabled", return_value=False),
        mock.patch.object(grain_data_processing, "get_datasets", return_value="ds") as get_ds,
        mock.patch.object(grain_data_processing, "_make_elastic_iterator", return_value="it"),
        mock.patch.object(multihost_dataloading, "MultiHostDataLoadIterator"),
    ):
      grain_data_processing.make_grain_train_iterator(cfg, mesh, [0])
    self.assertEqual(get_ds.call_args.kwargs["elastic_num_shards"], 0)


class TunixGradientAccumulationBatchSizeTest(unittest.TestCase):
  """Tests centralized Tunix GA batch-size division in `data_processing_utils` and Grain entrypoints."""

  def test_get_loaded_global_batch_size_and_local_batch_size(self):
    cfg = SimpleNamespace(
        global_batch_size_to_load=16,
        global_batch_size_to_load_eval=8,
        gradient_accumulation_steps=4,
        use_tunix_gradient_accumulation=True,
        elastic_enabled=False,
        expansion_factor_real_data=-1,
    )
    with mock.patch.object(data_processing_utils.jax, "process_count", return_value=2):
      self.assertEqual(data_processing_utils.get_loaded_global_batch_size(cfg, is_eval=False), 4)
      self.assertEqual(data_processing_utils.get_loaded_global_batch_size(cfg, is_eval=True), 8)
      self.assertEqual(data_processing_utils.get_local_batch_size(cfg, is_eval=False), 2)
      self.assertEqual(data_processing_utils.get_local_batch_size(cfg, is_eval=True), 4)

      cfg.use_tunix_gradient_accumulation = False
      self.assertEqual(data_processing_utils.get_loaded_global_batch_size(cfg, is_eval=False), 16)
      self.assertEqual(data_processing_utils.get_local_batch_size(cfg, is_eval=False), 8)

    bad_cfg = SimpleNamespace(
        global_batch_size_to_load=10,
        global_batch_size_to_load_eval=8,
        gradient_accumulation_steps=4,
        use_tunix_gradient_accumulation=True,
    )
    with self.assertRaisesRegex(ValueError, "must be divisible by gradient_accumulation_steps"):
      data_processing_utils.get_loaded_global_batch_size(bad_cfg, is_eval=False)

  def test_make_elastic_iterator_divides_for_tunix_ga(self):
    ds = (
        grain.MapDataset.range(100)
        .map(lambda i: {"inputs": np.full((4,), i + 1, np.int32), "inputs_segmentation": np.ones((4,), np.int32)})
        .repeat(None)
    )
    cfg = _elastic_cfg(
        8,
        logical_global_batch_size_to_load=6,
        use_tunix_gradient_accumulation=True,
        gradient_accumulation_steps=2,
    )
    it = iter(
        grain_data_processing._make_elastic_iterator(  # pylint: disable=protected-access
            ds, cfg, _identity_preprocessing, shard_index=0, shard_count=1
        )
    )
    self.addCleanup(it.close)
    batch = next(it)
    self.assertEqual(batch["inputs"].shape, (4, 4))
    real = np.any(batch["inputs_segmentation"] != 0, axis=1)
    self.assertEqual(int(real.sum()), 3)
    self.assertEqual(it.get_state(), {"global_next_index": 3})

  def test_make_grain_train_iterator_colocated_uses_microbatch_global_shape(self):
    cfg = SimpleNamespace(
        global_batch_size_to_load=16,
        global_batch_size_to_load_eval=8,
        logical_global_batch_size_to_load=None,
        max_target_length=32,
        grain_file_type="parquet",
        grain_train_files="/worker/train.parquet",
        grain_train_mixture_config_path="",
        grain_train_file_manifest_path="",
        grain_write_file_manifest=False,
        hf_path="",
        dataset_path="",
        dataset_name="",
        train_split="",
        enable_data_shuffling=False,
        data_shuffle_seed=0,
        grain_shuffle_buffer_size=1,
        num_epoch=1,
        grain_worker_count=0,
        grain_per_worker_buffer_size=1,
        grain_num_threads=1,
        grain_prefetch_buffer_size=1,
        grain_data_source_max_workers=1,
        grain_index_storage_option=None,
        grain_use_elastic_iterator=False,
        grain_elastic_num_shards=0,
        packing=False,
        hf_access_token=None,
        train_data_columns=("text",),
        tokenize_train_data=False,
        use_sft=False,
        use_dpo=False,
        use_multimodal=False,
        colocated_python_data_input=True,
        elastic_enabled=False,
        checkpoint_dir="",
        expansion_factor_real_data=-1,
        generate_padding_batch_train=False,
        num_data_replicas_per_process=1,
        data_replica_index=0,
        steps=0,
        mmap_npy_split="",
        use_tunix_gradient_accumulation=True,
        gradient_accumulation_steps=4,
    )
    mesh = SimpleNamespace(size=4)
    with (
        mock.patch.object(grain_data_processing, "_get_pipeline_fn", return_value=lambda **_kw: object()),
        mock.patch.object(grain_data_processing.multihost_dataloading, "RemoteIteratorWrapper") as wrapper_cls,
    ):
      grain_data_processing.make_grain_train_iterator(cfg, mesh, [0])
    self.assertEqual(wrapper_cls.call_args.args[3], (4, 32))


if __name__ == "__main__":
  absltest.main()
