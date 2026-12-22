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

"""Tests for data_loader.py"""

import unittest

from absl.testing import absltest
import numpy as np
import pytest

import jax

from unittest.mock import MagicMock, PropertyMock, patch
from jax.sharding import Mesh, NamedSharding, PartitionSpec

from maxtext.configs import pyconfig
from maxtext.common import metric_logger as metric_logger_module
from maxtext.common.data_loader import DataLoader, RampUpDataLoader
from maxtext.common.data_loader import create_dataloader
from maxtext.input_pipeline.multihost_dataloading import MultiHostDataLoadIterator
from maxtext.utils import exceptions
from maxtext.utils import maxtext_utils
from maxtext.utils import sharding
from maxtext.utils import train_utils
from maxtext.utils.maxtext_utils import create_device_mesh, get_shaped_batch
from maxtext.common.gcloud_stub import is_decoupled
from maxtext.utils.rampup_batch import RampupBatchManager
from maxtext.utils.rampup_batch import create_rampup_manager
from tests.utils.test_helpers import get_test_config_path


class DataLoaderTest(unittest.TestCase):

  def setUp(self):
    super().setUp()
    self.config = self.get_test_config(reuse_example_batch=False, per_device_batch_size=1)
    self.config_reuse_example = self.get_test_config(reuse_example_batch=True, per_device_batch_size=1)
    self.config_rampup = self.get_test_config(
        reuse_example_batch=False,
        per_device_batch_size=4.0,  # This is the 'end' batch size
        enable_rampup_batch_size=True,
        per_device_batch_size_start=1.0,
        per_device_batch_size_increment=1.0,
        # global_rampup_samples: (rampup increment number) * (Samples for initial 5 steps)
        global_rampup_samples=3 * (1 * jax.device_count() * 5),
    )
    self.mesh = Mesh(create_device_mesh(self.config), self.config.mesh_axes)
    self.mock_data_iterator = MagicMock()

  def get_test_config(self, reuse_example_batch, **kwargs):
    """Generate config for tests"""
    args = {
        "run_name": "test",
        "enable_checkpointing": False,
        "reuse_example_batch": reuse_example_batch,
    }
    args.update(kwargs)

    return pyconfig.initialize(
        [None, get_test_config_path()],
        **args,
    )

  def test_load_next_batch_success(self):
    expected_shape = [jax.device_count(), self.config.max_target_length]
    expected_batch = {"inputs": np.zeros(expected_shape, dtype=int)}
    self.mock_data_iterator.__next__.return_value = expected_batch

    data_loader = DataLoader(self.config, self.mesh, self.mock_data_iterator, None)
    batch = data_loader.load_next_batch()

    self.assertEqual(batch["inputs"].shape, expected_batch["inputs"].shape)
    self.assertTrue((batch["inputs"] == expected_batch["inputs"]).all())
    self.assertEqual(data_loader.last_batch["inputs"].shape, expected_batch["inputs"].shape)
    self.assertTrue((data_loader.last_batch["inputs"] == expected_batch["inputs"]).all())
    self.mock_data_iterator.__next__.assert_called_once()

  def test_load_next_batch_reuse_true(self):
    expected_shape = [jax.device_count(), self.config.max_target_length]
    expected_batch = {"inputs": np.zeros(expected_shape, dtype=int)}
    self.mock_data_iterator.__next__.return_value = expected_batch

    data_loader = DataLoader(self.config_reuse_example, self.mesh, self.mock_data_iterator, None)

    batch_1 = data_loader.load_next_batch()
    self.assertEqual(batch_1["inputs"].shape, expected_batch["inputs"].shape)
    self.assertTrue((batch_1["inputs"] == expected_batch["inputs"]).all())
    self.assertEqual(data_loader.last_batch["inputs"].shape, expected_batch["inputs"].shape)
    self.assertTrue((data_loader.last_batch["inputs"] == expected_batch["inputs"]).all())
    self.mock_data_iterator.__next__.assert_called_once()  # Called first time

    batch_2 = data_loader.load_next_batch()  # Should reuse batch
    self.assertEqual(batch_2["inputs"].shape, expected_batch["inputs"].shape)
    self.assertTrue((batch_2["inputs"] == expected_batch["inputs"]).all())
    self.assertEqual(data_loader.last_batch["inputs"].shape, expected_batch["inputs"].shape)
    self.assertTrue((data_loader.last_batch["inputs"] == expected_batch["inputs"]).all())
    self.mock_data_iterator.__next__.assert_called_once()  # Still called only once

  def test_load_next_batch_reuse_false(self):
    expected_shape = [jax.device_count(), self.config.max_target_length]
    expected_batch_1 = {"inputs": np.zeros(expected_shape, dtype=int)}
    expected_batch_2 = {"inputs": np.ones(expected_shape, dtype=int)}
    self.mock_data_iterator.__next__.side_effect = [expected_batch_1, expected_batch_2]

    data_loader = DataLoader(self.config, self.mesh, self.mock_data_iterator, None)

    batch_1 = data_loader.load_next_batch()
    self.assertEqual(batch_1["inputs"].shape, expected_batch_1["inputs"].shape)
    self.assertTrue((batch_1["inputs"] == expected_batch_1["inputs"]).all())
    self.assertEqual(data_loader.last_batch["inputs"].shape, expected_batch_1["inputs"].shape)
    self.assertTrue((data_loader.last_batch["inputs"] == expected_batch_1["inputs"]).all())

    batch_2 = data_loader.load_next_batch()  # Should not reuse batch
    self.assertEqual(batch_2["inputs"].shape, expected_batch_2["inputs"].shape)
    self.assertTrue((batch_2["inputs"] == expected_batch_2["inputs"]).all())
    self.assertEqual(data_loader.last_batch["inputs"].shape, expected_batch_2["inputs"].shape)
    self.assertTrue((data_loader.last_batch["inputs"] == expected_batch_2["inputs"]).all())

    self.assertEqual(self.mock_data_iterator.__next__.call_count, 2)

  def test_load_next_batch_throws_exception(self):
    self.mock_data_iterator.__next__.side_effect = StopIteration("generator raised StopIteration")

    data_loader = DataLoader(self.config, self.mesh, self.mock_data_iterator, None)
    with self.assertRaises(exceptions.StopTraining) as e:
      _ = data_loader.load_next_batch()
    self.assertTrue(str(e.exception).startswith("You may have run out of training data."))

  def test_load_next_batch_fails_on_unexpected_exception(self):
    """An unexpected data loading error fails the job instead of ending training gracefully."""
    error = OSError("Transient GCS read error")
    self.mock_data_iterator.__next__.side_effect = error

    data_loader = DataLoader(self.config, self.mesh, self.mock_data_iterator, None)
    with self.assertRaises(RuntimeError) as e:
      _ = data_loader.load_next_batch()
    self.assertNotIsInstance(e.exception, exceptions.StopTraining)
    self.assertIs(e.exception.__cause__, error)
    self.assertIn("Transient GCS read error", str(e.exception))

  @pytest.mark.external_serving
  def test_rampup_data_loader(self):
    """Tests that RampUpLoader correctly slices and increment."""
    # Mock iterator returns a FULL batch (size 4)
    full_batch_size = int(self.config_rampup.per_device_batch_size * self.config_rampup.num_target_devices)
    full_shape = [full_batch_size, self.config_rampup.max_target_length]
    full_batch = {"inputs": np.ones(full_shape, dtype=int)}
    self.mock_data_iterator.__next__.return_value = full_batch

    # Create the RampUpDataLoader
    rampup_manager = RampupBatchManager(self.config_rampup, -1)
    data_loader = RampUpDataLoader(self.config_rampup, self.mesh, self.mock_data_iterator, None)

    # Expected batch sizes based on test config.
    # The end global batch size is self.num_devices * per_device_batch_size
    # The rampup of per_device_batch_size should be:
    #   5 steps of size 1, 3 steps of size 2, 2 steps of size 3, then size 4.
    multipliers = [1] * 5 + [2] * 3 + [3] * 2 + [4] * 2
    expected_batch_sizes = [m * self.config_rampup.num_target_devices for m in multipliers]
    for i, expected_size in enumerate(expected_batch_sizes):
      batch = data_loader.load_next_batch(rampup_manager=rampup_manager)
      expected_shape = (expected_size, self.config_rampup.max_target_length)
      self.assertEqual(
          batch["inputs"].shape,
          expected_shape,
          f"Mismatch at step {i+1}: expected {expected_shape}, got {batch['inputs'].shape}",
      )
      self.assertTrue((batch["inputs"] == 1).all())

  def test_rampup_data_loader_from_checkpointing(self):
    """Tests that RampUpLoader correctly slices and increment resumed from checkpointing."""
    # Mock iterator returns a FULL batch (size 4)
    full_batch_size = int(self.config_rampup.per_device_batch_size * self.config_rampup.num_target_devices)
    full_shape = [full_batch_size, self.config_rampup.max_target_length]
    full_batch = {"inputs": np.ones(full_shape, dtype=int)}
    self.mock_data_iterator.__next__.return_value = full_batch
    # We assume rampup batch size resuming from step 5
    checkpoint_step = 5
    rampup_manager = RampupBatchManager(self.config_rampup, checkpoint_step)

    # Create the RampUpDataLoader
    data_loader = RampUpDataLoader(self.config_rampup, self.mesh, self.mock_data_iterator, None)

    # Expected batch sizes based on test config.
    # The end global batch size is self.num_devices * per_device_batch_size.
    # In decoupled mode, derive the schedule from a fresh RampupBatchManager
    # so it matches the actual global batch sizes on the host.
    if is_decoupled():
      tmp_manager = RampupBatchManager(self.config_rampup, checkpoint_step)
      expected_batch_sizes = []
      # Collect sizes for the ramp-up phase.
      while True:
        expected_batch_sizes.append(tmp_manager.global_batch_size_current)
        rampup_active = tmp_manager.update()
        if not rampup_active:
          break
      # Add a couple of post-ramp-up steps at the final size, mirroring
      # the original test's intent.
      for _ in range(2):
        expected_batch_sizes.append(tmp_manager.global_batch_size_current)
        tmp_manager.update()
    else:
      # The end global batch size is self.num_devices * per_device_batch_size
      # The rampup of per_device_batch_size should be:
      #   3 steps of size 2, 2 steps of size 3, then size 4.
      multipliers = [2] * 3 + [3] * 2 + [4] * 2
      expected_batch_sizes = [m * self.config_rampup.num_target_devices for m in multipliers]
    for i, expected_size in enumerate(expected_batch_sizes):
      batch = data_loader.load_next_batch(rampup_manager=rampup_manager)
      expected_shape = (expected_size, self.config_rampup.max_target_length)
      self.assertEqual(
          batch["inputs"].shape,
          expected_shape,
          f"Mismatch at step {i+1}: expected {expected_shape}, got {batch['inputs'].shape}",
      )
      self.assertTrue((batch["inputs"] == 1).all())

  def test_load_next_batch_non_dict_ds41_multimodal(self):
    """Non-dict batches under DS4.1 multimodal fall back to base input_data_shardings."""
    mm_cfg = self.get_test_config(
        reuse_example_batch=False,
        per_device_batch_size=1,
        model_name="deepseek4.1-flash",
        override_model_config=True,
        use_multimodal=True,
        vision_encoder_block="deepseek41",
    )
    mm_mesh = Mesh(create_device_mesh(mm_cfg), mm_cfg.mesh_axes)
    expected_batch = np.ones((jax.device_count(), mm_cfg.max_target_length), dtype=np.int32)
    self.mock_data_iterator.__next__.return_value = expected_batch
    data_loader = DataLoader(mm_cfg, mm_mesh, self.mock_data_iterator, None)
    batch = data_loader.load_next_batch()
    self.assertEqual(batch.shape, expected_batch.shape)
    self.assertTrue((np.asarray(batch) == 1).all())

  def test_rampup_load_next_batch_non_dict_ds41_multimodal(self):
    """RampUpDataLoader handles non-dict batches under DS4.1 multimodal without pytree mismatch."""
    mm_rampup_cfg = self.get_test_config(
        reuse_example_batch=False,
        per_device_batch_size=4.0,
        enable_rampup_batch_size=True,
        per_device_batch_size_start=1.0,
        per_device_batch_size_increment=1.0,
        global_rampup_samples=3 * (1 * jax.device_count() * 5),
        model_name="deepseek4.1-flash",
        override_model_config=True,
        use_multimodal=True,
        vision_encoder_block="deepseek41",
    )
    mm_mesh = Mesh(create_device_mesh(mm_rampup_cfg), mm_rampup_cfg.mesh_axes)
    full_batch_size = int(mm_rampup_cfg.per_device_batch_size * mm_rampup_cfg.num_target_devices)
    full_batch = np.ones((full_batch_size, mm_rampup_cfg.max_target_length), dtype=np.int32)
    self.mock_data_iterator.__next__.return_value = full_batch
    rampup_manager = RampupBatchManager(mm_rampup_cfg, -1)
    data_loader = RampUpDataLoader(mm_rampup_cfg, mm_mesh, self.mock_data_iterator, None)
    batch = data_loader.load_next_batch(rampup_manager=rampup_manager)
    self.assertEqual(batch.shape, (mm_rampup_cfg.num_target_devices, mm_rampup_cfg.max_target_length))
    self.assertTrue((np.asarray(batch) == 1).all())

  def test_rampup_dataloader_and_metric_logger_step_alignment(self):
    """Verifies RampUpDataLoader output batch shapes match MetricLogger recorded tokens/TFLOPs at every step."""
    num_devices = self.config_rampup.num_target_devices
    full_batch_size = int(self.config_rampup.per_device_batch_size * num_devices)
    full_shape = [full_batch_size, self.config_rampup.max_target_length]
    self.mock_data_iterator.__next__.return_value = {"inputs": np.ones(full_shape, dtype=np.int32)}
    full_tflops, _, _ = maxtext_utils.calculate_tflops_training_per_device(self.config_rampup, log=False)

    for start_step in (0, 1, 5, 10):
      with self.subTest(start_step=start_step):
        rampup_manager = create_rampup_manager(self.config_rampup, start_step)
        data_loader = create_dataloader(self.config_rampup, self.mesh, self.mock_data_iterator, None, rampup_manager)
        with (
            patch.object(metric_logger_module.max_utils, "initialize_summary_writer", return_value=None),
            patch.object(metric_logger_module.max_utils, "add_text_to_summary_writer"),
            patch.object(metric_logger_module.maxtext_utils, "add_config_to_summary_writer"),
            patch.object(metric_logger_module.max_logging, "log"),
        ):
          logger = metric_logger_module.MetricLogger(self.config_rampup, lambda step: 1e-4, start_step=start_step)
          logger.write_setup_info_to_tensorboard({"w": np.zeros((1,), dtype=np.float32)})

        for step in range(start_step, 12):
          # Match train.py execution order: load_next_batch (which calls rampup_manager.update())
          # runs BEFORE train_step and MetricLogger.record_train_metrics.
          batch = data_loader.load_next_batch(rampup_manager=rampup_manager)
          metrics = {"scalar": {}}
          logger.record_train_metrics(metrics, step=step, step_time=0.5)

          expected_total_tokens = batch["inputs"].shape[0] * self.config_rampup.max_target_length
          recorded_total_tokens = metrics["scalar"]["perf/per_device_tokens"] * num_devices
          self.assertAlmostEqual(recorded_total_tokens, expected_total_tokens, places=8)
          self.assertAlmostEqual(
              metrics["scalar"]["perf/per_device_tflops"] / full_tflops,
              batch["inputs"].shape[0] / full_batch_size,
              places=10,
          )


class DataLoaderOnDeviceReshardTest(unittest.TestCase):
  """The loaders reshard a device-resident batch on device, not through host memory, when its shards change."""

  def setUp(self):
    super().setUp()
    if jax.device_count() < 4:
      self.skipTest("Needs 4 devices (e.g. XLA_FLAGS=--xla_force_host_platform_device_count=4).")

  def get_config(self, **kwargs):
    return pyconfig.initialize(
        [None, get_test_config_path()],
        run_name="test",
        enable_checkpointing=False,
        max_target_length=128,
        **kwargs,
    )

  def load_like_multihost_iterator(self, mesh, host_batch):
    """The device batch MultiHostDataLoadIterator yields: batch dim split over every mesh axis."""
    loaded_batch = next(MultiHostDataLoadIterator([host_batch], mesh))
    self.assertTrue(
        loaded_batch["inputs"].sharding.is_equivalent_to(NamedSharding(mesh, PartitionSpec(mesh.axis_names)), 2)
    )
    return loaded_batch

  @staticmethod
  def no_host_copy(array):
    """Fails on any jax.Array host copy (jax.Array._value), which jax.device_put's host path makes.

    sharding_device_put_batch_test checks that this patch does fire on that path.
    """
    return patch.object(type(array), "_value", new_callable=PropertyMock, side_effect=AssertionError("copied to host"))

  def check_load_next_batch_reshards_on_device(self, **parallelism):
    """DataLoader places a batch from MultiHostDataLoadIterator without jax.device_put and without a host copy."""
    config = self.get_config(per_device_batch_size=1, **parallelism)
    mesh = Mesh(create_device_mesh(config), config.mesh_axes)
    shape = (config.global_batch_size_to_load, config.max_target_length)
    host_batch = {
        "inputs": np.arange(np.prod(shape), dtype=np.int32).reshape(shape),
        "inputs_segmentation": np.ones(shape, dtype=np.int32),
    }
    loaded_batch = self.load_like_multihost_iterator(mesh, host_batch)
    data_iterator = MagicMock()
    data_iterator.__next__.return_value = loaded_batch

    data_loader = DataLoader(config, mesh, data_iterator, None)
    target = data_loader.input_data_shardings
    self.assertFalse(loaded_batch["inputs"].sharding.is_equivalent_to(target, 2))
    with (
        patch.object(jax, "device_put", autospec=True, side_effect=AssertionError("device_put must not be called")),
        self.no_host_copy(loaded_batch["inputs"]),
    ):
      batch = data_loader.load_next_batch()
      jax.block_until_ready(batch)

    for key, value in host_batch.items():
      self.assertTrue(batch[key].sharding.is_equivalent_to(target, 2))
      np.testing.assert_array_equal(np.asarray(batch[key]), value)

  def test_load_next_batch_reshards_device_batch_on_device_with_context_parallelism(self):
    # The input sharding moves the sequence dim to the context axis.
    self.check_load_next_batch_reshards_on_device(ici_context_parallelism=2)

  def test_load_next_batch_reshards_device_batch_on_device_with_tensor_parallelism(self):
    # The input sharding replicates the batch over the tensor axis.
    self.check_load_next_batch_reshards_on_device(ici_tensor_parallelism=2)

  def test_load_next_batch_reshards_per_key_multimodal_batch_on_device(self):
    # DeepSeek-V4.1 multimodal batches get one sharding per key: text keys use the input sharding, images are split
    # over the batch dim only. Both differ from the loaded shards, so both keys need a reshard.
    config = self.get_config(
        per_device_batch_size=1,
        ici_context_parallelism=2,
        model_name="deepseek4.1-flash",
        override_model_config=True,
        use_multimodal=True,
        vision_encoder_block="deepseek41",
    )
    mesh = Mesh(create_device_mesh(config), config.mesh_axes)
    rows = config.global_batch_size_to_load
    host_batch = {
        "inputs": np.arange(rows * config.max_target_length, dtype=np.int32).reshape(rows, config.max_target_length),
        "images": np.arange(rows * 2 * 4 * 8, dtype=np.float32).reshape(rows, 2, 4, 8),
    }
    loaded_batch = self.load_like_multihost_iterator(mesh, host_batch)
    data_iterator = MagicMock()
    data_iterator.__next__.return_value = loaded_batch

    data_loader = DataLoader(config, mesh, data_iterator, None)
    targets = sharding.get_batch_sharding_for_batch(config, data_loader.input_data_shardings, host_batch)
    self.assertIsInstance(targets, dict)
    self.assertFalse(targets["images"].is_equivalent_to(targets["inputs"], 2))
    for key, value in host_batch.items():
      self.assertFalse(loaded_batch[key].sharding.is_equivalent_to(targets[key], value.ndim))
    with (
        patch.object(jax, "device_put", autospec=True, side_effect=AssertionError("device_put must not be called")),
        self.no_host_copy(loaded_batch["inputs"]),
    ):
      batch = data_loader.load_next_batch()
      jax.block_until_ready(batch)

    for key, value in host_batch.items():
      self.assertTrue(batch[key].sharding.is_equivalent_to(targets[key], value.ndim))
      np.testing.assert_array_equal(np.asarray(batch[key]), value)

  def test_rampup_data_loader_reshards_device_batch_on_device(self):
    config = self.get_config(
        ici_context_parallelism=2,
        per_device_batch_size=4.0,
        enable_rampup_batch_size=True,
        per_device_batch_size_start=1.0,
        per_device_batch_size_increment=1.0,
        global_rampup_samples=3 * (1 * jax.device_count() * 5),
    )
    mesh = Mesh(create_device_mesh(config), config.mesh_axes)
    full_rows = int(config.per_device_batch_size * config.num_target_devices)
    row = np.arange(config.max_target_length, dtype=np.int32)
    loaded_batch = self.load_like_multihost_iterator(mesh, {"inputs": np.tile(row, (full_rows, 1))})
    data_iterator = MagicMock()
    data_iterator.__next__.return_value = loaded_batch

    rampup_manager = RampupBatchManager(config, -1)
    data_loader = RampUpDataLoader(config, mesh, data_iterator, None)
    target = data_loader.input_data_shardings
    sizes = []
    for _ in range(12):
      expected_rows = rampup_manager.global_batch_size_current
      with self.no_host_copy(loaded_batch["inputs"]):
        batch = data_loader.load_next_batch(rampup_manager=rampup_manager)
        jax.block_until_ready(batch)
      sizes.append(batch["inputs"].shape[0])
      self.assertEqual(batch["inputs"].shape, (expected_rows, config.max_target_length))
      self.assertTrue(batch["inputs"].sharding.is_equivalent_to(target, 2))
      np.testing.assert_array_equal(np.asarray(batch["inputs"]), np.tile(row, (expected_rows, 1)))
    self.assertGreater(len(set(sizes)), 1)  # The ramp-up changed the batch size.


class InputReshardWarmUpTest(unittest.TestCase):
  """The warm-up flags compile the on-device reshard program that the first train and eval batches then reuse."""

  def setUp(self):
    super().setUp()
    if jax.device_count() < 4:
      self.skipTest("Needs 4 devices (e.g. XLA_FLAGS=--xla_force_host_platform_device_count=4).")

  def get_config(self, **kwargs):
    # Each test uses its own max_target_length, so its reshard program is not already compiled by another test.
    return pyconfig.initialize(
        [None, get_test_config_path()],
        run_name="test",
        enable_checkpointing=False,
        per_device_batch_size=1,
        ici_context_parallelism=2,
        **kwargs,
    )

  def load_like_multihost_iterator(self, mesh, shaped_batch):
    host_batch = {key: np.ones(leaf.shape, leaf.dtype) for key, leaf in shaped_batch.items()}
    return next(MultiHostDataLoadIterator([host_batch], mesh))

  def test_warm_input_reshard_compiles_the_program_the_first_batch_reuses(self):
    config = self.get_config(warm_input_reshard_before_run_start=True, max_target_length=96)
    mesh = Mesh(create_device_mesh(config), config.mesh_axes)
    shaped_batch = get_shaped_batch(config)
    data_iterator = MagicMock()
    data_iterator.__next__.return_value = self.load_like_multihost_iterator(mesh, shaped_batch)
    data_loader = DataLoader(config, mesh, data_iterator, None)

    # jax.log_compiles logs every trace and compile at WARNING. The warm-up must compile; the first batch must not.
    with jax.log_compiles(), self.assertLogs("jax", level="WARNING"):
      train_utils.prepare_before_run_start(config, None, None, 0, mesh, data_loader, shaped_batch)
    with jax.log_compiles(), self.assertNoLogs("jax", level="WARNING"):
      batch = data_loader.load_next_batch()
      jax.block_until_ready(batch)

    for key in shaped_batch:
      self.assertTrue(batch[key].sharding.is_equivalent_to(data_loader.input_data_shardings, 2))

  def test_warm_eval_input_reshard_compiles_the_program_eval_batches_reuse(self):
    config = self.get_config(warm_eval_input_reshard_before_run_start=True, max_target_length=64)
    mesh = Mesh(create_device_mesh(config), config.mesh_axes)
    shaped_eval_batch = get_shaped_batch(config, is_eval=True)
    eval_batches = [self.load_like_multihost_iterator(mesh, shaped_eval_batch) for _ in range(2)]

    with jax.log_compiles(), self.assertLogs("jax", level="WARNING"):
      train_utils.prepare_before_run_start(
          config, None, None, 0, mesh, None, get_shaped_batch(config), shaped_eval_batch=shaped_eval_batch
      )
    with jax.log_compiles(), self.assertNoLogs("jax", level="WARNING"):
      for eval_batch in eval_batches:
        # The placement call of the eval loop in train.py, which builds the eval input sharding again for each batch.
        eval_input_sharding = sharding.get_input_data_sharding(config, mesh, rules=config.logical_axis_rules_for_eval)
        placed = sharding.device_put_batch(eval_batch, eval_input_sharding)
        jax.block_until_ready(placed)
        for key in shaped_eval_batch:
          self.assertTrue(placed[key].sharding.is_equivalent_to(eval_input_sharding, 2))


if __name__ == "__main__":
  absltest.main()
