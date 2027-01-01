# Copyright 2023–2027 Google LLC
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

# pylint: disable=missing-module-docstring, missing-function-docstring
import os
import sys
import unittest
from unittest import mock

import numpy as np
import pytest

import jax
from jax.sharding import Mesh
from jax.experimental import mesh_utils

tf = pytest.importorskip("tensorflow")
tfds = pytest.importorskip("tensorflow_datasets")

from maxtext.configs import pyconfig
from maxtext.utils.globals import MAXTEXT_ASSETS_ROOT
from maxtext.input_pipeline import tfds_data_processing
from maxtext.input_pipeline import input_pipeline_interface
from tests.utils.test_helpers import get_test_config_path, get_test_base_output_directory


class TfdsDataProcessingTest(unittest.TestCase):

  def setUp(self):
    super().setUp()

    _dataset_path = os.path.join("tests", "assets", "local_datasets", "c4_en_dataset_minimal")
    _base_output_directory = get_test_base_output_directory(cloud_path="gs://max-experiments/")
    config_kwargs = {
        "per_device_batch_size": 1,
        "run_name": "test",
        "mesh_axes": ["data"],
        "logical_axis_rules": [["batch", "data"]],
        "data_sharding": ["data"],
        "base_output_directory": _base_output_directory,
        "dataset_path": _dataset_path,
        "tokenizer_path": os.path.join(MAXTEXT_ASSETS_ROOT, "tokenizers", "tokenizer.default"),
        "enable_checkpointing": False,
        "eval_interval": 10,
        "max_target_length": 128,
    }

    config = pyconfig.initialize([sys.argv[0], get_test_config_path()], **config_kwargs)
    os.environ["TFDS_DATA_DIR"] = config.dataset_path
    self.config = config
    self.mesh_shape_1d = (len(jax.devices()),)
    self.mesh = Mesh(mesh_utils.create_device_mesh(self.mesh_shape_1d), self.config.mesh_axes)
    self.process_indices = input_pipeline_interface.get_process_loading_real_data(
        self.config.data_sharding,
        self.config.global_batch_size_to_load,
        self.config.global_batch_size_to_train_on,
        self.config.max_target_length,
        self.mesh,
    )
    self.read_config = tfds.ReadConfig(
        shuffle_seed=self.config.data_shuffle_seed,
    )
    self.read_config.add_tfds_id = True

  @property
  def train_ds(self):
    # pylint: disable=protected-access
    if not hasattr(self.__class__, "_cached_train_ds"):
      self.__class__._cached_train_ds = self._get_datasets()
    return self.__class__._cached_train_ds

  @property
  def train_iter(self):
    # pylint: disable=protected-access
    if not hasattr(self.__class__, "_cached_train_iter"):
      self.__class__._cached_train_iter = tfds_data_processing.make_tfds_train_iterator(
          self.config, self.mesh, self.process_indices
      )
    return self.__class__._cached_train_iter

  @property
  def eval_iter(self):
    # pylint: disable=protected-access
    if not hasattr(self.__class__, "_cached_eval_iter"):
      self.__class__._cached_eval_iter = tfds_data_processing.make_tfds_eval_iterator(
          self.config, self.mesh, self.process_indices
      )
    return self.__class__._cached_eval_iter

  def _get_datasets(self):
    ds_builder = tfds.builder(self.config.dataset_name, data_dir=self.config.dataset_path)
    self.read_config.input_context = tf.distribute.InputContext(
        input_pipeline_id=jax.process_index(),
        num_input_pipelines=jax.process_count(),
    )
    ds = ds_builder.as_dataset(
        split="train", read_config=self.read_config, shuffle_files=self.config.enable_data_shuffling
    )

    return ds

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

  def test_ds_determinism(self):
    train_ds1 = self.train_ds.batch(64)
    train_ds1 = next(train_ds1.as_numpy_iterator())
    # reset the dataset loading
    train_ds = self._get_datasets()
    train_ds = train_ds.batch(64)
    train_ds2 = next(train_ds.as_numpy_iterator())

    self.assertCountEqual(train_ds1["tfds_id"], train_ds2["tfds_id"])

  def test_batch_determinism(self):
    batch1 = next(self.train_iter)
    train_iter = tfds_data_processing.make_tfds_train_iterator(self.config, self.mesh, self.process_indices)
    batch2 = next(train_iter)
    self.assertTrue(tf.reduce_all(tf.equal(batch1["inputs"], batch2["inputs"])))
    self.assertTrue(tf.reduce_all(tf.equal(batch1["targets"], batch2["targets"])))
    self.assertTrue(tf.reduce_all(tf.equal(batch1["inputs_segmentation"], batch2["inputs_segmentation"])))
    self.assertTrue(tf.reduce_all(tf.equal(batch1["targets_segmentation"], batch2["targets_segmentation"])))
    self.assertTrue(tf.reduce_all(tf.equal(batch1["inputs_position"], batch2["inputs_position"])))
    self.assertTrue(tf.reduce_all(tf.equal(batch1["targets_position"], batch2["targets_position"])))

  def test_for_loop_repeatable(self):
    def get_first_batch(iterator):
      batch = None
      for batch in iterator:
        break
      return batch

    eval_batch1 = get_first_batch(self.eval_iter)
    eval_batch2 = get_first_batch(self.eval_iter)
    self.assertTrue((eval_batch1["inputs"] == eval_batch2["inputs"]).all())
    self.assertTrue((eval_batch1["targets"] == eval_batch2["targets"]).all())


class TfdsTunixGradientAccumulationTest(unittest.TestCase):
  """Regression tests for TFDS train/eval batch sizing with Tunix gradient accumulation."""

  @staticmethod
  def _make_config(**overrides):
    """Builds a minimal offline MaxText config and 1D CPU device mesh."""
    cfg_kwargs = {
        "per_device_batch_size": 1,
        "eval_per_device_batch_size": 1,
        "gradient_accumulation_steps": 2,
        "use_tunix_gradient_accumulation": True,
        "run_name": "test_tfds_ga",
        "mesh_axes": ["data"],
        "logical_axis_rules": [["batch", "data"]],
        "data_sharding": ["data"],
        "base_output_directory": get_test_base_output_directory(cloud_path="gs://max-experiments/"),
        "dataset_path": "unused",
        "tokenizer_path": os.path.join(MAXTEXT_ASSETS_ROOT, "tokenizers", "tokenizer.default"),
        "tokenize_train_data": False,
        "tokenize_eval_data": False,
        "packing": False,
        "enable_data_shuffling": False,
        "enable_checkpointing": False,
        "max_target_length": 8,
        "skip_jax_distributed_system": True,
    }
    cfg_kwargs.update(overrides)
    config = pyconfig.initialize([sys.argv[0], get_test_config_path()], **cfg_kwargs)
    mesh = Mesh(mesh_utils.create_device_mesh((len(jax.devices()),)), config.mesh_axes)
    process_indices = input_pipeline_interface.get_process_loading_real_data(
        config.data_sharding,
        config.global_batch_size_to_load,
        config.global_batch_size_to_train_on,
        config.max_target_length,
        mesh,
    )
    return config, mesh, process_indices

  def test_non_colocated_train_divides_batch_and_eval_keeps_eval_batch(self):
    """TFDS train yields micro-batches under Tunix GA while eval keeps global_batch_size_to_load_eval."""
    cfg, mesh, process_indices = self._make_config()
    num_devices = jax.device_count()
    self.assertEqual(cfg.global_batch_size_to_load, 2 * num_devices)
    self.assertEqual(cfg.global_batch_size_to_load_eval, num_devices)

    raw_ds = tf.data.Dataset.from_tensor_slices({"text": np.ones((64, 16), dtype=np.int32)})
    with mock.patch.object(tfds_data_processing, "get_datasets", return_value=raw_ds):
      train_iter = tfds_data_processing.make_tfds_train_iterator(cfg, mesh, process_indices)
      eval_iter = tfds_data_processing.make_tfds_eval_iterator(cfg, mesh, process_indices)
      train_batch = next(train_iter)
      eval_batch = next(eval_iter)

    self.assertEqual(train_batch["inputs"].shape, (num_devices, 8))
    self.assertEqual(eval_batch["inputs"].shape, (num_devices, 8))

  def test_colocated_train_uses_loaded_global_batch_size(self):
    """Colocated TFDS passes per-yield micro-batch sizes to preprocessing_fn and global_shape."""
    cfg, mesh, process_indices = self._make_config()
    cfg = cfg.replace(colocated_python_data_input=True)
    num_devices = jax.device_count()

    with mock.patch.object(
        tfds_data_processing.multihost_dataloading,
        "RemoteIteratorWrapper",
        return_value=object(),
    ) as wrapper:
      tfds_data_processing.make_tfds_train_iterator(cfg, mesh, process_indices)

    _, preprocessing_fn, _, global_shape = wrapper.call_args.args
    self.assertEqual(global_shape, (num_devices, 8))
    self.assertEqual(preprocessing_fn.keywords["global_batch_size"], num_devices)

  def test_train_rejects_microbatch_not_divisible_by_mesh_size(self):
    """TFDS train rejects step batch divisible by mesh.size when per-yield micro-batch is not."""
    cfg, mesh, process_indices = self._make_config()
    bad_cfg = cfg.replace(
        global_batch_size_to_load=mesh.size * 3,
        gradient_accumulation_steps=2,
        use_tunix_gradient_accumulation=True,
    )
    if (mesh.size * 3) // 2 % mesh.size == 0:
      bad_cfg = cfg.replace(
          global_batch_size_to_load=12,
          gradient_accumulation_steps=2,
          use_tunix_gradient_accumulation=True,
      )
      mesh = mock.Mock(size=4)
    with self.assertRaisesRegex(AssertionError, "divisible by number of global devices"):
      tfds_data_processing.make_tfds_train_iterator(bad_cfg, mesh, process_indices)


if __name__ == "__main__":
  unittest.main()
