# Copyright 2023–2026 Google LLC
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

"""Unit tests for Elastic Training utility functions."""

from types import SimpleNamespace
import unittest
from unittest.mock import Mock, call, create_autospec
from absl.testing import parameterized
from maxtext.common import checkpointing
from maxtext.common import data_loader
from maxtext.utils import elastic_utils
from maxtext.utils import exceptions
from maxtext.utils import gcs_utils
import pathwaysutils
from pathwaysutils.elastic.manager import ScaleUpSignalError


class MockJaxRuntimeError(Exception):
  """Fake JAX Runtime Error class for unit tests."""


class WrappedLoadError(Exception):
  """Stands in for a library exception that wraps the original error, e.g. Orbax's `NoEntryError`."""


def _chained(error, cause, explicit=True):
  """Returns `error` chained to `cause`: explicitly (`raise error from cause`) or implicitly (raised while handling it)."""
  if explicit:
    error.__cause__ = cause  # Also sets `__suppress_context__`, like `raise ... from`.
  else:
    error.__context__ = cause
  return error


class FakeDevice:
  """Fake Device object."""

  def __init__(self, slice_index=0, process_index=0, task_id=0, client=None):
    self.slice_index = slice_index
    self.process_index = process_index
    self.task_id = task_id
    # A client without attributes, unless given.
    self.client = client if client is not None else SimpleNamespace()


class FakeConfig:
  """Fake configuration object."""

  def __init__(self):
    self.elastic_enabled = True
    self.checkpoint_dir = "gs://test_bucket/checkpoints"
    self.enable_checkpointing = True
    self.enable_emergency_checkpoint = False
    self.elastic_max_retries = 3
    self.elastic_timeout_seconds = 100
    self.global_batch_size_to_load = 64
    self.per_device_batch_size = 4
    self.elastic_min_slice_count = 1
    self.elastic_backup_kind = "checkpoint"
    self.dataset_type = "grain"
    self.grain_use_elastic_iterator = True
    self.elastic_global_batch_size_mode = "scaled"
    self.elastic_nominal_per_device_batch_size = None
    self.elastic_hbm_budget_fraction = 0.9
    self.use_tunix_gradient_accumulation = False
    self.quantization = ""
    self.use_qwix_quantization = False


class ElasticUtilsTest(parameterized.TestCase):
  """Unit tests for Elastic Training utility functions."""

  def setUp(self):
    """Set up the test environment."""
    super().setUp()
    # Save original dependencies
    self.original_pathwaysutils = elastic_utils.pathwaysutils
    self.original_jax = elastic_utils.jax
    self.original_gcs_utils = elastic_utils.gcs_utils
    self.original_max_logging = elastic_utils.max_logging
    self.original_elastic = elastic_utils.elastic
    self.original_manager_class = pathwaysutils.elastic.manager.Manager
    self.original_scale_up_signal_error = pathwaysutils.elastic.manager.ScaleUpSignalError

    # Initialize fakes as mocks
    self.fake_gcs_utils = create_autospec(gcs_utils)
    self.fake_gcs_utils.add_trailing_slash.side_effect = gcs_utils.add_trailing_slash
    self.fake_pathwaysutils = create_autospec(pathwaysutils)
    self.fake_logging = create_autospec(self.original_max_logging)
    self.fake_jax = create_autospec(self.original_jax)
    self.fake_manager = create_autospec(self.original_manager_class, instance=True)
    self.fake_manager.available_inactive_slices = set()
    self.fake_manager.total_slice_count = 2
    self.fake_elastic = create_autospec(self.original_elastic)

    # Configure default behaviors if needed
    self.fake_pathwaysutils.is_pathways_backend_used.return_value = True
    self.fake_elastic.get_active_slice_indices.return_value = [0, 1]
    self.fake_elastic.get_slice_to_devices.return_value = {
        0: [FakeDevice()],
        1: [FakeDevice()],
    }
    self.fake_jax.devices.return_value = [FakeDevice()]
    self.fake_jax.process_index.return_value = 0

    # Inject fakes into elastic_utils namespace
    elastic_utils.pathwaysutils = self.fake_pathwaysutils
    elastic_utils.jax = self.fake_jax
    self.fake_jax.errors.JaxRuntimeError = MockJaxRuntimeError
    elastic_utils.gcs_utils = self.fake_gcs_utils
    elastic_utils.max_logging = self.fake_logging
    elastic_utils.elastic = self.fake_elastic

    # Hook up pathwaysutils.elastic.manager.Manager to return our fake_manager
    pathwaysutils.elastic.manager.Manager = lambda *args, **kwargs: self.fake_manager  # pyrefly: ignore[bad-assignment]
    pathwaysutils.elastic.manager.ScaleUpSignalError = ScaleUpSignalError

    # Reset global state for testing is no longer needed

  def tearDown(self):
    """Restore original dependencies"""
    elastic_utils.pathwaysutils = self.original_pathwaysutils
    elastic_utils.jax = self.original_jax
    elastic_utils.gcs_utils = self.original_gcs_utils
    elastic_utils.max_logging = self.original_max_logging
    elastic_utils.elastic = self.original_elastic
    pathwaysutils.elastic.manager.Manager = self.original_manager_class
    pathwaysutils.elastic.manager.ScaleUpSignalError = self.original_scale_up_signal_error
    elastic_utils.elastic_manager = None
    elastic_utils.pending_reinit_recorder = None
    elastic_utils.pending_elastic_event_type = None
    super().tearDown()

  def test_record_slice_state(self):
    elastic_utils.elastic_manager = self.fake_manager
    self.fake_manager.active_slice_indices = {0}
    self.fake_manager.slice_to_devices = {0: [FakeDevice()], 1: [FakeDevice()]}
    self.fake_elastic.get_active_slice_indices.return_value = {0, 1}

    fake_recorder = Mock()
    fake_recorder.record_elastic_slice_counts = Mock()

    elastic_utils.record_slice_state(fake_recorder)

    fake_recorder.record_elastic_slice_counts.assert_called_once_with(available_slices=2, active_slices=1, total_slices=2)

    fake_recorder.record_elastic_slice_counts.reset_mock()
    elastic_utils.record_slice_state(fake_recorder, active_slices_override=0)
    fake_recorder.record_elastic_slice_counts.assert_called_once_with(available_slices=2, active_slices=0, total_slices=2)

  def test_elastic_enabled(self):
    config = FakeConfig()
    self.fake_pathwaysutils.is_pathways_backend_used.return_value = True
    config.elastic_enabled = True
    self.assertTrue(elastic_utils.elastic_enabled(config))

    config.elastic_enabled = False
    self.assertFalse(elastic_utils.elastic_enabled(config))

    config.elastic_enabled = True
    self.fake_pathwaysutils.is_pathways_backend_used.return_value = False
    self.assertFalse(elastic_utils.elastic_enabled(config))

  def test_elastic_enabled_with_client_supports_elastic(self):
    """The client's `supports_elastic` attribute enables elastic training without the Pathways check."""
    config = FakeConfig()
    self.fake_pathwaysutils.is_pathways_backend_used.return_value = False
    self.fake_jax.devices.return_value = [FakeDevice(client=SimpleNamespace(supports_elastic=True))]
    self.assertTrue(elastic_utils.elastic_enabled(config))

    config.elastic_enabled = False
    self.assertFalse(elastic_utils.elastic_enabled(config))

    config.elastic_enabled = True
    self.fake_jax.devices.return_value = [FakeDevice(client=SimpleNamespace(supports_elastic=False))]
    self.assertFalse(elastic_utils.elastic_enabled(config))

  def test_elastic_enabled_without_devices_or_client(self):
    config = FakeConfig()
    self.fake_pathwaysutils.is_pathways_backend_used.return_value = False

    self.fake_jax.devices.return_value = []
    self.assertFalse(elastic_utils.elastic_enabled(config))

    self.fake_jax.devices.return_value = [SimpleNamespace()]
    self.assertFalse(elastic_utils.elastic_enabled(config))

  def test_record_slice_state_with_client_supports_elastic(self):
    elastic_utils.elastic_manager = self.fake_manager
    self.fake_manager.active_slice_indices = {0, 1}
    self.fake_elastic.get_active_slice_indices.return_value = {0, 1}
    self.fake_pathwaysutils.is_pathways_backend_used.return_value = False
    fake_recorder = Mock()

    # Neither Pathways nor a client with `supports_elastic`: nothing is recorded.
    elastic_utils.record_slice_state(fake_recorder)
    fake_recorder.record_elastic_slice_counts.assert_not_called()

    self.fake_jax.devices.return_value = [FakeDevice(client=SimpleNamespace(supports_elastic=True))]
    elastic_utils.record_slice_state(fake_recorder)
    fake_recorder.record_elastic_slice_counts.assert_called_once_with(available_slices=2, active_slices=2, total_slices=2)

  def test_clean_up_checkpoints_no_checkpoints(self):
    self.fake_gcs_utils.gcs_list_directories.return_value = []
    elastic_utils.clean_up_incomplete_checkpoints("gs://test_bucket/checkpoints")
    self.fake_gcs_utils.gcs_delete_directory.assert_not_called()

  def test_clean_up_checkpoints_incomplete(self):
    """Tests clean_up_incomplete_checkpoints when the latest checkpoint is incomplete."""
    checkpoint_dir = "gs://test_bucket/checkpoints"
    self.fake_gcs_utils.gcs_list_directories.return_value = ["1", "2", "10"]
    self.fake_gcs_utils.gcs_glob_pattern.return_value = []
    # No commit_success for "10"
    elastic_utils.clean_up_incomplete_checkpoints(checkpoint_dir)
    self.fake_gcs_utils.gcs_delete_directory.assert_called_once_with(f"{checkpoint_dir}/10/")

  def test_clean_up_checkpoints_complete(self):
    """Tests clean_up_incomplete_checkpoints when the latest checkpoint is complete."""
    checkpoint_dir = "gs://test_bucket/checkpoints"
    self.fake_gcs_utils.gcs_list_directories.return_value = ["1", "2", "10"]
    self.fake_gcs_utils.gcs_glob_pattern.return_value = [f"{checkpoint_dir}/10/commit_success_0"]
    elastic_utils.clean_up_incomplete_checkpoints(checkpoint_dir)
    self.fake_gcs_utils.gcs_delete_directory.assert_not_called()

  @parameterized.named_parameters(("absolute", "/tmp/run/checkpoints/"), ("relative", "maxtext_output/checkpoints/"))
  def test_clean_up_checkpoints_skips_non_gcs_path(self, checkpoint_dir):
    """Outside GCS a step directory only appears once its save is complete, so nothing is checked or deleted."""
    elastic_utils.clean_up_incomplete_checkpoints(checkpoint_dir)
    self.fake_gcs_utils.gcs_list_directories.assert_not_called()
    self.fake_gcs_utils.gcs_glob_pattern.assert_not_called()
    self.fake_gcs_utils.gcs_delete_directory.assert_not_called()

  def test_live_devices_no_pathways(self):
    self.fake_pathwaysutils.is_pathways_backend_used.return_value = False
    device0 = FakeDevice(slice_index=0)
    self.fake_jax.devices.return_value = [device0]

    config = FakeConfig()
    devices = elastic_utils.live_devices(config)
    self.assertEqual(devices, [device0])

  def test_live_devices_pathways(self):
    """Tests live_devices when pathways is used."""
    self.fake_pathwaysutils.is_pathways_backend_used.return_value = True
    device0 = FakeDevice(slice_index=0)
    device1 = FakeDevice(slice_index=1)
    self.fake_jax.devices.return_value = [device0, device1]
    self.fake_manager.active_slice_indices = {0}

    config = FakeConfig()
    devices = elastic_utils.live_devices(config)
    self.assertEqual(devices, [device0])

  def test_live_devices_disabled(self):
    """Tests live_devices when pathways is used but elastic is disabled."""
    self.fake_pathwaysutils.is_pathways_backend_used.return_value = True
    device0 = FakeDevice(slice_index=0)
    self.fake_jax.devices.return_value = [device0]

    config = FakeConfig()
    config.elastic_enabled = False
    devices = elastic_utils.live_devices(config)
    self.assertEqual(devices, [device0])
    self.assertIsNone(elastic_utils.elastic_manager)

  def test_elastic_retry_disabled(self):
    """Tests elastic_retry when disabled but pathways is used."""
    self.fake_pathwaysutils.is_pathways_backend_used.return_value = True
    config = FakeConfig()
    config.elastic_enabled = False
    msg = (
        "Elastic training requires a backend that supports it, and"
        " elastic_enabled must be set to True: current config.elastic_enabled:"
        " False, backend supports_elastic: True"
    )
    with self.assertRaisesRegex(ValueError, msg):
      elastic_utils.elastic_retry(config)

  def test_elastic_retry_no_pathways(self):
    self.fake_pathwaysutils.is_pathways_backend_used.return_value = False
    config = FakeConfig()
    config.elastic_enabled = True
    msg = (
        "Elastic training requires a backend that supports it, and"
        " elastic_enabled must be set to True: current config.elastic_enabled:"
        " True, backend supports_elastic: False"
    )
    with self.assertRaisesRegex(ValueError, msg):
      elastic_utils.elastic_retry(config)

  def test_chain_callbacks(self):
    # Test with no functions
    chained_fn_empty = elastic_utils.chain_callbacks()
    chained_fn_empty()  # Should not fail

    # Test with multiple functions
    call_order = []

    def fn1():
      call_order.append(1)

    def fn2():
      call_order.append(2)

    chained_fn = elastic_utils.chain_callbacks(fn1, fn2)
    chained_fn()
    self.assertEqual(call_order, [1, 2])

  def test_get_local_batch_size_elastic(self):
    config = FakeConfig()
    config.elastic_enabled = True
    config.per_device_batch_size = 4.0
    config.eval_per_device_batch_size = 2.0

    device0 = FakeDevice(slice_index=0, process_index=0)
    self.fake_jax.devices.return_value = [device0]
    self.fake_manager.all_slice_indices = {0}
    self.fake_manager.active_slice_indices = {0}

    batch_size = elastic_utils.get_local_batch_size(config)
    self.assertIsInstance(batch_size, int)
    self.assertEqual(batch_size, 4)

    eval_batch_size = elastic_utils.get_local_batch_size(config, is_eval=True)
    self.assertIsInstance(eval_batch_size, int)
    self.assertEqual(eval_batch_size, 2)

  def test_get_local_batch_size_non_elastic(self):
    config = FakeConfig()
    config.elastic_enabled = False
    config.global_batch_size_to_load = 64
    self.fake_jax.process_count.return_value = 2
    # Provide 8 devices to yield devices_per_host = 8, so 4 * 8 = 32
    self.fake_jax.devices.return_value = [FakeDevice(slice_index=0, process_index=0, task_id=0) for _ in range(8)]
    self.fake_pathwaysutils.is_pathways_backend_used.return_value = False

    batch_size = elastic_utils.get_local_batch_size(config)
    self.assertEqual(batch_size, 32)

  def test_live_slice_indices(self):
    self.fake_pathwaysutils.is_pathways_backend_used.return_value = False
    device0 = FakeDevice(slice_index=0)
    device1 = FakeDevice(slice_index=1)
    self.fake_jax.devices.return_value = [device0, device1]

    config = FakeConfig()
    elastic_utils.elastic_manager = self.fake_manager
    self.fake_manager.active_slice_indices = {0, 1}
    indices = elastic_utils.live_slice_indices(config)
    self.assertEqual(indices, {0, 1})

  def _base_mtc_keys(self, **overrides):
    keys = {
        "elastic_enabled": True,
        "mtc_data_parallelism": 1,
        "num_slices": 2,
    }
    keys.update(overrides)
    return keys

  def test_single_controller_mtc_init_kwargs_uses_active_elastic_devices(self):
    self.fake_pathwaysutils.is_pathways_backend_used.return_value = True
    device0 = FakeDevice(slice_index=0)
    device1 = FakeDevice(slice_index=1)
    self.fake_jax.devices.return_value = [device0, device1]
    self.fake_manager.active_slice_indices = {0}

    kwargs = elastic_utils.single_controller_mtc_init_kwargs(self._base_mtc_keys(mtc_data_parallelism=0))

    self.assertEqual(kwargs["devices"], (device0,))
    self.assertEqual(kwargs["num_slices"], 1)
    self.assertEqual(kwargs["data_parallelism"], 1)

  def test_single_controller_mtc_init_kwargs_raises_if_empty(self):
    self.fake_pathwaysutils.is_pathways_backend_used.return_value = True
    device0 = FakeDevice(slice_index=0)
    self.fake_jax.devices.return_value = [device0]
    self.fake_manager.active_slice_indices = {1}

    with self.assertRaisesRegex(ValueError, "Elastic single-controller MTC initialization found no active devices."):
      elastic_utils.single_controller_mtc_init_kwargs(self._base_mtc_keys())

  def test_single_controller_mtc_init_kwargs_non_elastic(self):
    kwargs = elastic_utils.single_controller_mtc_init_kwargs(
        self._base_mtc_keys(elastic_enabled=False, mtc_data_parallelism=3, num_slices=4)
    )

    self.assertEqual(kwargs, {"data_parallelism": 3, "num_slices": 4})
    self.assertIsNone(elastic_utils.elastic_manager)

  def test_get_devices_per_host(self):
    device0 = FakeDevice(slice_index=0, process_index=0, task_id=0)
    device1 = FakeDevice(slice_index=0, process_index=0, task_id=0)
    device2 = FakeDevice(slice_index=0, process_index=1, task_id=1)
    device3 = FakeDevice(slice_index=0, process_index=1, task_id=1)
    self.fake_jax.devices.return_value = [device0, device1, device2, device3]
    self.fake_manager.all_slice_indices = {0}
    self.fake_manager.active_slice_indices = {0}

    config = FakeConfig()
    count = elastic_utils.get_devices_per_host(config)
    self.assertEqual(count, 2)

  def test_maybe_elastic_scale_up(self):
    config = FakeConfig()
    config.elastic_enabled = True

    class FakeCheckpointManager:

      def __init__(self):
        self.wait_called = False

      def wait(self):
        self.wait_called = True

    cm = FakeCheckpointManager()

    elastic_utils.elastic_manager = self.fake_manager
    self.fake_manager.available_inactive_slices = {1}

    with self.assertRaises(ScaleUpSignalError):
      elastic_utils.maybe_elastic_scale_up(config, cm)

    self.assertTrue(cm.wait_called)

  def test_elastic_retry_rejects_min_slices_above_total(self):
    config = FakeConfig()
    config.elastic_min_slice_count = 3
    elastic_utils.elastic_manager = self.fake_manager

    with self.assertRaisesRegex(ValueError, "larger than the number of slices"):
      elastic_utils.elastic_retry(config)

  def test_elastic_retry_default_min_slices(self):
    """Tests that elastic_retry passes None when elastic_min_slice_count is -1."""
    config = FakeConfig()
    config.elastic_enabled = True
    config.elastic_min_slice_count = -1

    elastic_utils.elastic_manager = self.fake_manager

    elastic_utils.elastic_retry(config)

    self.fake_manager.elastic_retry.assert_called_once()
    kwargs = self.fake_manager.elastic_retry.call_args.kwargs
    self.assertIsNone(kwargs["minimum_slice_count"])

  def test_elastic_retry_passes_retry_policy(self):
    """Tests that elastic_retry limits attempts with a retry_policy instead of max_retries."""
    config = FakeConfig()
    elastic_utils.elastic_manager = self.fake_manager

    elastic_utils.elastic_retry(config)

    kwargs = self.fake_manager.elastic_retry.call_args.kwargs
    self.assertNotIn("max_retries", kwargs)
    retry_policy = kwargs["retry_policy"]
    self.assertIsInstance(retry_policy, pathwaysutils.elastic.manager.ElasticRetryLimit)
    self.assertEqual(retry_policy.max_attempts, config.elastic_max_retries)

  def test_elastic_retry_pre_callback_without_pre_callback_fn(self):
    """pre_callback still works when pre_callback_fn is not supplied."""
    config = FakeConfig()
    elastic_utils.elastic_manager = self.fake_manager
    self.fake_manager.active_slice_indices = {0, 1}

    elastic_utils.elastic_retry(config)

    kwargs = self.fake_manager.elastic_retry.call_args.kwargs
    kwargs["pre_callback"]()  # Must not raise.

  def test_elastic_retry_pre_callback_forwarded(self):
    """The manager's pre_callback must call pre_callback_fn."""
    config = FakeConfig()
    elastic_utils.elastic_manager = self.fake_manager
    self.fake_manager.active_slice_indices = {0, 1}

    fake_pre_callback = Mock()
    elastic_utils.elastic_retry(config, pre_callback_fn=fake_pre_callback)

    kwargs = self.fake_manager.elastic_retry.call_args.kwargs
    kwargs["pre_callback"]()
    fake_pre_callback.assert_called_once()

  @parameterized.named_parameters(("all_slices", -1, True), ("min_equals_total", 2, True), ("min_below_total", 1, False))
  def test_is_pause_resume(self, min_slice_count, expected):
    config = FakeConfig()
    config.elastic_min_slice_count = min_slice_count
    elastic_utils.elastic_manager = self.fake_manager

    self.assertEqual(elastic_utils.is_pause_resume(config), expected)

  @parameterized.named_parameters(
      ("resize_regular_grain_iterator", 1, "grain", False, True),
      ("resize_elastic_iterator", 1, "grain", True, False),
      ("resize_non_grain", 1, "tfds", False, False),
      ("pause_resume_regular_grain_iterator", -1, "grain", False, False),
  )
  def test_elastic_retry_resize_requires_elastic_iterator(
      self, min_slice_count, dataset_type, use_elastic_iterator, expect_error
  ):
    """A replica resize with the regular grain iterator is rejected: its state can't move to another host count."""
    config = FakeConfig()
    config.elastic_min_slice_count = min_slice_count
    config.dataset_type = dataset_type
    config.grain_use_elastic_iterator = use_elastic_iterator
    elastic_utils.elastic_manager = self.fake_manager

    if expect_error:
      with self.assertRaisesRegex(ValueError, "grain_use_elastic_iterator=True"):
        elastic_utils.elastic_retry(config)
    else:
      elastic_utils.elastic_retry(config)
      self.fake_manager.elastic_retry.assert_called_once()

  def _fake_pathways_retry_with_one_retry(self):
    """Makes the fake manager retry once after an elastic error, running the event callback in between.

    Like pathwaysutils, it lets an error from the last attempt propagate.
    """

    def fake_pathways_retry(**kwargs):
      on_elastic_event_callback = kwargs["on_elastic_event_callback"]

      def decorator(func):
        def run_with_one_retry():
          try:
            return func()
          except ScaleUpSignalError:
            on_elastic_event_callback()
          except MockJaxRuntimeError as e:
            # Like pathwaysutils, only retry an error that is due to a slice going down.
            if not self.fake_elastic.is_error_due_to_slice_down(e):
              raise
            on_elastic_event_callback()
          return func()

        return run_with_one_retry

      return decorator

    self.fake_manager.elastic_retry.side_effect = fake_pathways_retry
    self.fake_gcs_utils.gcs_list_directories.return_value = []

  @parameterized.named_parameters(("scale_up", ScaleUpSignalError, True), ("slice_down", MockJaxRuntimeError, False))
  def test_elastic_retry_tells_callback_the_event_kind(self, error_cls, expected_scale_up):
    """The event callback learns from the failed attempt itself whether it was a scale-up or a slice-down."""
    config = FakeConfig()
    elastic_utils.elastic_manager = self.fake_manager
    callback_fn = Mock()
    attempts = []

    def train():
      attempts.append(len(attempts))
      if len(attempts) == 1:
        raise error_cls()

    self._fake_pathways_retry_with_one_retry()

    elastic_utils.elastic_retry(config, callback_fn=callback_fn)(train)()

    callback_fn.assert_called_once_with(scale_up=expected_scale_up)
    self.assertLen(attempts, 2)

  @parameterized.named_parameters(
      ("checkpointing", True, False, True),
      ("emergency_checkpointing", False, True, True),
      ("no_checkpointing", False, False, False),
  )
  def test_elastic_retry_cleans_up_checkpoints_only_when_saving_them(
      self, enable_checkpointing, enable_emergency_checkpoint, expect_cleanup
  ):
    """The elastic event callback only looks for incomplete checkpoints if the run saves them to checkpoint_dir."""
    config = FakeConfig()
    config.enable_checkpointing = enable_checkpointing
    config.enable_emergency_checkpoint = enable_emergency_checkpoint
    elastic_utils.elastic_manager = self.fake_manager
    callback_fn = Mock()
    errors = [MockJaxRuntimeError(), None]

    def train():
      error = errors.pop(0)
      if error is not None:
        raise error

    self._fake_pathways_retry_with_one_retry()

    elastic_utils.elastic_retry(config, callback_fn=callback_fn)(train)()

    self.assertEqual(self.fake_gcs_utils.gcs_list_directories.called, expect_cleanup)
    callback_fn.assert_called_once_with(scale_up=False)

  def test_elastic_retry_scale_up_does_not_leak_into_next_run(self):
    """A scale-up that ended one run (retries exhausted) doesn't label the first event of the next run."""
    config = FakeConfig()
    elastic_utils.elastic_manager = self.fake_manager
    callback_fn = Mock()
    errors = [ScaleUpSignalError(), ScaleUpSignalError(), MockJaxRuntimeError(), None]

    def train():
      error = errors.pop(0)
      if error is not None:
        raise error

    self._fake_pathways_retry_with_one_retry()
    train_func = elastic_utils.elastic_retry(config, callback_fn=callback_fn)(train)

    with self.assertRaises(ScaleUpSignalError):
      train_func()  # Both attempts are scale-ups; the second one propagates.
    callback_fn.reset_mock()

    train_func()  # Slice-down, then success.

    callback_fn.assert_called_once_with(scale_up=False)

  def test_elastic_retry_makes_live_device_the_default_of_every_thread(self):
    """Each attempt sets the default device of the process, not just of the thread that runs the attempt."""
    config = FakeConfig()
    elastic_utils.elastic_manager = self.fake_manager
    self.fake_manager.active_slice_indices = {1}
    self.fake_manager.default_device = FakeDevice(slice_index=1)

    elastic_utils.elastic_retry(config)
    self.fake_manager.elastic_retry.call_args.kwargs["pre_callback"]()

    self.fake_jax.config.update.assert_called_once_with("jax_default_device", self.fake_manager.default_device)

  @parameterized.named_parameters(("success", None), ("failure", WrappedLoadError))
  def test_elastic_retry_restores_default_device_after_run(self, error_cls):
    """The default device of the process is put back when the elastic run ends, whether or not it failed."""
    config = FakeConfig()
    elastic_utils.elastic_manager = self.fake_manager
    self.fake_manager.active_slice_indices = {1}
    self.fake_manager.default_device = FakeDevice(slice_index=1)
    self.fake_jax.config.jax_default_device = None

    def fake_pathways_retry(**kwargs):
      def decorator(func):
        def run():
          kwargs["pre_callback"]()
          return func()

        return run

      return decorator

    self.fake_manager.elastic_retry.side_effect = fake_pathways_retry

    def train():
      if error_cls is not None:
        raise error_cls()

    train_func = elastic_utils.elastic_retry(config)(train)
    if error_cls is None:
      train_func()
    else:
      with self.assertRaises(error_cls):
        train_func()

    self.assertEqual(
        self.fake_jax.config.update.call_args_list,
        [call("jax_default_device", self.fake_manager.default_device), call("jax_default_device", None)],
    )

  @parameterized.named_parameters(
      ("wrapped_slice_down", True, True, MockJaxRuntimeError),
      ("wrapped_other_jax_error", True, False, WrappedLoadError),
      ("wrapped_non_jax_error", False, False, WrappedLoadError),
  )
  def test_elastic_retry_unwraps_slice_down_error(self, jax_cause, slice_down, expected_error):
    """A slice-down error that a library re-raised as its own exception type reaches pathwaysutils as itself."""
    config = FakeConfig()
    elastic_utils.elastic_manager = self.fake_manager
    self.fake_manager.elastic_retry.side_effect = lambda **kwargs: lambda func: func
    self.fake_elastic.is_error_due_to_slice_down.return_value = slice_down
    cause = MockJaxRuntimeError("DATA_LOSS: Full data loss while copying to devices") if jax_cause else KeyError("x")

    def train():
      try:
        raise cause
      except (MockJaxRuntimeError, KeyError) as e:
        raise WrappedLoadError("Failed to load checkpointable") from e

    with self.assertRaises(expected_error) as raised:
      elastic_utils.elastic_retry(config)(train)()

    if expected_error is MockJaxRuntimeError:
      self.assertEqual(str(raised.exception), str(cause))
      self.assertIsInstance(raised.exception.__cause__, WrappedLoadError)
    else:
      self.assertIs(raised.exception.__cause__, cause)

  def test_elastic_retry_unwraps_slice_down_error_from_other_jax_error(self):
    """A JaxRuntimeError raised while handling a slice-down error reaches pathwaysutils as the slice-down error."""
    config = FakeConfig()
    elastic_utils.elastic_manager = self.fake_manager
    self.fake_manager.elastic_retry.side_effect = lambda **kwargs: lambda func: func
    self.fake_elastic.is_error_due_to_slice_down.side_effect = lambda e: str(e).startswith("DATA_LOSS")
    cause = MockJaxRuntimeError("DATA_LOSS: Full data loss while copying to devices")
    error = _chained(MockJaxRuntimeError("INVALID_ARGUMENT: Buffer has been deleted or donated"), cause)

    def train():
      raise error

    with self.assertRaises(MockJaxRuntimeError) as raised:
      elastic_utils.elastic_retry(config)(train)()

    self.assertEqual(str(raised.exception), str(cause))
    self.assertIs(raised.exception.__cause__, error)

  @parameterized.named_parameters(
      ("slice_down_jax_error", "DATA_LOSS: slice 1 is down"),
      ("other_jax_error", "PERMISSION_DENIED: While opening TensorStore"),
  )
  def test_elastic_retry_passes_jax_errors_without_slice_down_cause_through(self, message):
    """A JaxRuntimeError without a slice-down error in its chain of causes reaches pathwaysutils as is."""
    config = FakeConfig()
    elastic_utils.elastic_manager = self.fake_manager
    self.fake_manager.elastic_retry.side_effect = lambda **kwargs: lambda func: func
    self.fake_elastic.is_error_due_to_slice_down.side_effect = lambda e: str(e).startswith("DATA_LOSS")
    error = MockJaxRuntimeError(message)

    def train():
      raise error

    with self.assertRaises(MockJaxRuntimeError) as raised:
      elastic_utils.elastic_retry(config)(train)()

    self.assertIs(raised.exception, error)

  def test_elastic_retry_raises_slice_down_error_as_is(self):
    """A slice-down JaxRuntimeError reaches pathwaysutils as is, even if its chain of causes holds another one."""
    config = FakeConfig()
    elastic_utils.elastic_manager = self.fake_manager
    self.fake_manager.elastic_retry.side_effect = lambda **kwargs: lambda func: func
    self.fake_elastic.is_error_due_to_slice_down.side_effect = lambda e: str(e).startswith("DATA_LOSS")
    error = _chained(MockJaxRuntimeError("DATA_LOSS: slice 1 is down"), MockJaxRuntimeError("DATA_LOSS: slice 0 is down"))

    def train():
      raise error

    with self.assertRaises(MockJaxRuntimeError) as raised:
      elastic_utils.elastic_retry(config)(train)()

    self.assertIs(raised.exception, error)

  def test_elastic_retry_retries_wrapped_slice_down_error(self):
    """The attempt after a wrapped slice-down error runs, and the event is reported as a slice-down."""
    config = FakeConfig()
    elastic_utils.elastic_manager = self.fake_manager
    self.fake_elastic.is_error_due_to_slice_down.return_value = True
    callback_fn = Mock()
    attempts = []

    def train():
      attempts.append(len(attempts))
      if len(attempts) == 1:
        raise WrappedLoadError("Failed to load checkpointable") from MockJaxRuntimeError("DATA_LOSS")

    self._fake_pathways_retry_with_one_retry()

    elastic_utils.elastic_retry(config, callback_fn=callback_fn)(train)()

    self.assertLen(attempts, 2)
    callback_fn.assert_called_once_with(scale_up=False)

  def test_retry_cache_class(self):
    """A fresh cache is off; entries survive attempts on the same slices and are dropped on a slice change."""
    cache = elastic_utils.RetryCache()
    self.assertFalse(cache.enabled)
    cache.put("mesh", "ignored")
    self.assertIsNone(cache.get("mesh"))

    cache.reset(enabled=True)
    cache.clear_if_slices_changed(frozenset({0, 1}))
    cache.put("mesh", "mesh_a")
    cache.clear_if_slices_changed(frozenset({0, 1}))
    self.assertEqual(cache.get("mesh"), "mesh_a")

    cache.clear_if_slices_changed(frozenset({0}))
    self.assertIsNone(cache.get("mesh"))
    cache.put("mesh", "mesh_b")
    self.assertEqual(cache.get("mesh"), "mesh_b")

    cache.reset(enabled=False)
    self.assertFalse(cache.enabled)
    self.assertIsNone(cache.get("mesh"))

  def test_retry_cache_snapshotter_survives_reset_and_slice_change(self):
    """The snapshotter slot is not a cache entry: neither a slice change nor a reset clears it."""
    cache = elastic_utils.RetryCache()
    self.assertIsNone(cache.snapshotter)

    snapshotter = Mock()
    cache.snapshotter = snapshotter
    cache.reset(enabled=True)
    cache.clear_if_slices_changed(frozenset({0, 1}))
    cache.clear_if_slices_changed(frozenset({0}))
    cache.reset(enabled=False)

    self.assertIs(cache.snapshotter, snapshotter)
    self.assertIsNone(cache.get("snapshotter"))

  def test_get_or_build(self):
    """Builds every time without a cache; with one, builds on a miss and reuses on a hit."""
    builds = []

    def build_mesh():
      builds.append(len(builds))
      return f"mesh_{builds[-1]}"

    self.assertEqual(elastic_utils.get_or_build(None, "mesh", build_mesh), "mesh_0")
    self.assertEqual(elastic_utils.get_or_build(None, "mesh", build_mesh), "mesh_1")

    cache = elastic_utils.RetryCache()
    cache.reset(enabled=True)
    self.assertEqual(elastic_utils.get_or_build(cache, "mesh", build_mesh), "mesh_2")
    self.assertEqual(elastic_utils.get_or_build(cache, "mesh", build_mesh), "mesh_2")
    self.assertEqual(builds, [0, 1, 2])

  def test_get_or_build_caches_none(self):
    """A build that returns None is cached too, so it is not repeated on the next attempt."""
    builds = []

    def build_none():
      # Returns None implicitly: the point of the test is that None is a cacheable value.
      builds.append(len(builds))

    cache = elastic_utils.RetryCache()
    cache.reset(enabled=True)
    self.assertFalse(cache.contains("optional"))
    self.assertIsNone(elastic_utils.get_or_build(cache, "optional", build_none))
    self.assertTrue(cache.contains("optional"))
    self.assertIsNone(elastic_utils.get_or_build(cache, "optional", build_none))
    self.assertEqual(builds, [0])

    cache.reset(enabled=False)
    self.assertFalse(cache.contains("optional"))

  def _run_three_attempts_through_fake_pathways_retry(self):
    """Makes the fake manager run the decorated function on slices {0, 1}, {0, 1} and then {0}."""

    def fake_pathways_retry(**kwargs):
      pre_callback = kwargs["pre_callback"]

      def decorator(func):
        def run_three_attempts():
          for active_slices in ({0, 1}, {0, 1}, {0}):
            self.fake_manager.active_slice_indices = active_slices
            pre_callback()
            func()

        return run_three_attempts

      return decorator

    self.fake_manager.elastic_retry.side_effect = fake_pathways_retry

  def test_retry_cache_reused_on_same_slices_and_rebuilt_after_resize(self):
    """Attempts on the same slices reuse cached objects, and an attempt on other slices rebuilds them."""
    config = FakeConfig()
    elastic_utils.elastic_manager = self.fake_manager
    retry_cache = elastic_utils.RetryCache()
    built_meshes = []

    def setup_mesh():
      self.assertTrue(retry_cache.enabled)
      mesh = retry_cache.get("mesh")
      if mesh is None:
        mesh = f"mesh_{len(built_meshes)}"
        built_meshes.append(mesh)
        retry_cache.put("mesh", mesh)

    self._run_three_attempts_through_fake_pathways_retry()

    elastic_utils.elastic_retry(config, retry_cache=retry_cache)(setup_mesh)()

    self.assertEqual(built_meshes, ["mesh_0", "mesh_1"])
    # The cache is turned off again once the elastic run is over.
    self.assertFalse(retry_cache.enabled)
    self.assertIsNone(retry_cache.get("mesh"))

  def test_elastic_retry_without_retry_cache(self):
    """Without a cache every attempt runs the decorated function in full."""
    config = FakeConfig()
    elastic_utils.elastic_manager = self.fake_manager
    attempts = []

    def setup_mesh():
      attempts.append(set(self.fake_manager.active_slice_indices))

    self._run_three_attempts_through_fake_pathways_retry()

    elastic_utils.elastic_retry(config)(setup_mesh)()

    self.assertEqual(attempts, [{0, 1}, {0, 1}, {0}])

  def test_record_elastic_event_start(self):
    """Tests recording an elastic slice down start."""
    elastic_utils.elastic_manager = self.fake_manager
    self.fake_manager.slice_to_devices = {0: [FakeDevice()], 1: [FakeDevice()]}
    fake_recorder = Mock()

    elastic_utils.record_elastic_event_start(fake_recorder, scale_up=False)

    fake_recorder.record_elastic_wait_start_time.assert_called_once_with(event_type="elastic_slice_down")
    fake_recorder.record_elastic_slice_counts.assert_called_once()
    self.assertEqual(elastic_utils.pending_elastic_event_type, "elastic_slice_down")

  def test_record_elastic_event_start_scale_up(self):
    """Tests recording an elastic slice scale up start."""
    elastic_utils.elastic_manager = self.fake_manager
    self.fake_manager.slice_to_devices = {0: [FakeDevice()], 1: [FakeDevice()]}
    fake_recorder = Mock()

    elastic_utils.record_elastic_event_start(fake_recorder, scale_up=True)

    fake_recorder.record_elastic_wait_start_time.assert_called_once_with(event_type="elastic_scale_up")
    fake_recorder.record_elastic_slice_counts.assert_called_once()

  def test_record_elastic_wait_end_and_reinit_start_noop_on_first_attempt(self):
    """Tests recording elastic event end and elastic reinit start."""
    elastic_utils.pending_elastic_event_type = None
    fake_recorder = Mock()

    elastic_utils.record_elastic_wait_end_and_reinit_start(fake_recorder)

    fake_recorder.record_elastic_wait_end_time.assert_not_called()
    fake_recorder.record_elastic_reinit_start_time.assert_not_called()
    self.assertIsNone(elastic_utils.pending_reinit_recorder)

  def test_record_elastic_wait_end_and_reinit_start(self):
    """Test recording end of slice down and start of reinit."""
    elastic_utils.pending_elastic_event_type = "elastic_slice_down"  # pyrefly: ignore[bad-assignment]
    elastic_utils.elastic_manager = self.fake_manager
    self.fake_manager.active_slice_indices = {0}
    self.fake_manager.slice_to_devices = {0: [FakeDevice()], 1: [FakeDevice()]}
    fake_recorder = Mock()

    elastic_utils.record_elastic_wait_end_and_reinit_start(fake_recorder)

    fake_recorder.record_elastic_wait_end_time.assert_called_once_with(event_type="elastic_slice_down")
    fake_recorder.record_elastic_reinit_start_time.assert_called_once()
    fake_recorder.record_elastic_slice_counts.assert_called_once()
    self.assertIs(elastic_utils.pending_reinit_recorder, fake_recorder)
    self.assertIsNone(elastic_utils.pending_elastic_event_type)

  def test_record_elastic_reinit_end(self):
    """Tests recording end of elastic reinit."""
    fake_recorder = Mock()
    elastic_utils.pending_reinit_recorder = fake_recorder
    elastic_utils.elastic_manager = self.fake_manager
    self.fake_manager.active_slice_indices = {0}
    self.fake_manager.slice_to_devices = {0: [FakeDevice()], 1: [FakeDevice()]}

    elastic_utils.record_elastic_reinit_end()

    fake_recorder.record_elastic_reinit_end_time.assert_called_once()
    fake_recorder.record_elastic_slice_counts.assert_called_once()
    self.assertIsNone(elastic_utils.pending_reinit_recorder)

  def test_record_elastic_reinit_end_on_cold_start(self):
    """Tests recording end of elastic reinit on cold start."""
    elastic_utils.pending_reinit_recorder = None

    elastic_utils.record_elastic_reinit_end()

  def test_record_elastic_event_start_non_elastic_recorder_noop(self):
    """A recorder lacking the elastic API (e.g. the ImportError fallback) must not raise."""
    elastic_utils.elastic_manager = self.fake_manager
    non_elastic_recorder = Mock(spec=[])  # No record_elastic_* attributes.

    elastic_utils.record_elastic_event_start(non_elastic_recorder, scale_up=False)  # Must not raise.

    self.assertEqual(elastic_utils.pending_elastic_event_type, "elastic_slice_down")

  def test_record_elastic_wait_end_and_reinit_start_non_elastic_recorder_noop(self):
    """A recorder lacking the elastic API must not raise, but is still tracked as pending."""
    elastic_utils.pending_elastic_event_type = "elastic_slice_down"  # pyrefly: ignore[bad-assignment]
    non_elastic_recorder = Mock(spec=[])

    elastic_utils.record_elastic_wait_end_and_reinit_start(non_elastic_recorder)  # Must not raise.

    self.assertIs(elastic_utils.pending_reinit_recorder, non_elastic_recorder)
    self.assertIsNone(elastic_utils.pending_elastic_event_type)

  def test_record_elastic_reinit_end_non_elastic_recorder_noop(self):
    """A recorder lacking the elastic API must not raise, and pending state is still cleared."""
    non_elastic_recorder = Mock(spec=[])
    elastic_utils.pending_reinit_recorder = non_elastic_recorder

    elastic_utils.record_elastic_reinit_end()  # Must not raise.

    self.assertIsNone(elastic_utils.pending_reinit_recorder)

  def test_ensure_elastic_manager_initialized_readonly_config(self):
    """Tests that ensure_elastic_manager_initialized works with read-only config."""

    class ReadOnlyConfig:
      elastic_manager = None

      def __init__(self):
        object.__setattr__(self, "elastic_enabled", True)

      def __setattr__(self, name, value):
        raise ValueError("Configuration is read-only")

    config = ReadOnlyConfig()
    self.fake_pathwaysutils.is_pathways_backend_used.return_value = True

    # Should not raise ValueError
    elastic_utils.ensure_elastic_manager_initialized(config)
    self.assertEqual(elastic_utils.elastic_manager, self.fake_manager)

  @parameterized.parameters(
      # Positive cases
      ({1}, True),
      ({0}, True),
      ({1, 2}, True),
      ({0, 3, 6}, True),
      ({10, 25}, True),
      # Negative cases
      (set(), False),
  )
  def test_is_scale_up_event_with_set(self, available_inactive_slices, expected):
    config = FakeConfig()
    config.elastic_enabled = True
    elastic_utils.elastic_manager = self.fake_manager

    self.fake_manager.available_inactive_slices = available_inactive_slices
    self.assertEqual(elastic_utils.is_scale_up_event(config), expected)

  @parameterized.named_parameters(
      ("slice_down_jax_error", lambda: MockJaxRuntimeError("DATA_LOSS: slice 1 is down"), True, True),
      ("other_jax_error", lambda: MockJaxRuntimeError("PERMISSION_DENIED: While opening TensorStore"), False, False),
      ("scale_up_signal", ScaleUpSignalError, False, True),
      ("non_jax_error", lambda: ValueError("Disk full"), True, False),
      (
          "raised_from_slice_down_jax_error",
          lambda: _chained(WrappedLoadError("Failed to save"), MockJaxRuntimeError("DATA_LOSS")),
          True,
          True,
      ),
      (
          "raised_while_handling_slice_down_jax_error",
          lambda: _chained(WrappedLoadError("Failed to save"), MockJaxRuntimeError("DATA_LOSS"), explicit=False),
          True,
          True,
      ),
      (
          "raised_from_slice_down_jax_error_two_levels_deep",
          lambda: _chained(
              RuntimeError("Checkpointing failed"),
              _chained(WrappedLoadError("Failed to save"), MockJaxRuntimeError("DATA_LOSS")),
          ),
          True,
          True,
      ),
      (
          "raised_from_other_jax_error",
          lambda: _chained(WrappedLoadError("Failed to save"), MockJaxRuntimeError("PERMISSION_DENIED")),
          False,
          False,
      ),
      ("raised_from_non_jax_error", lambda: _chained(WrappedLoadError("Failed to save"), KeyError("x")), True, False),
  )
  def test_maybe_bubble_elastic_exception(self, make_error, slice_down, expect_bubble):
    """Only scale-up signals and errors raised because a slice went down are bubbled up as elastic events."""
    config = FakeConfig()
    self.fake_elastic.is_error_due_to_slice_down.return_value = slice_down
    error = make_error()

    if expect_bubble:
      with self.assertRaises(type(error)) as raised:
        elastic_utils.maybe_bubble_elastic_exception(config, error)
      # The error itself is re-raised, with its traceback and chain of causes.
      self.assertIs(raised.exception, error)
    else:
      # Returns normally, so that the caller handles the error.
      elastic_utils.maybe_bubble_elastic_exception(config, error)

  def test_maybe_bubble_elastic_exception_other_jax_error_raised_from_slice_down_jax_error(self):
    """A JaxRuntimeError that isn't a slice-down itself, but was raised from one, is an elastic event."""
    self.fake_elastic.is_error_due_to_slice_down.side_effect = lambda e: str(e).startswith("DATA_LOSS")
    error = _chained(MockJaxRuntimeError("INVALID_ARGUMENT: Buffer was deleted"), MockJaxRuntimeError("DATA_LOSS"))

    with self.assertRaises(MockJaxRuntimeError) as raised:
      elastic_utils.maybe_bubble_elastic_exception(FakeConfig(), error)

    self.assertIs(raised.exception, error)

  def test_maybe_bubble_elastic_exception_slice_down_cause_hidden_with_from_none(self):
    """`raise ... from None` hides the slice-down error from tracebacks, but the error is still an elastic event."""
    self.fake_elastic.is_error_due_to_slice_down.return_value = True

    def save():
      try:
        raise MockJaxRuntimeError("DATA_LOSS")
      except MockJaxRuntimeError:
        raise WrappedLoadError("Failed to save") from None

    with self.assertRaises(WrappedLoadError) as saved:
      save()
    error = saved.exception
    self.assertIsInstance(error.__context__, MockJaxRuntimeError)
    self.assertIsNone(error.__cause__)
    self.assertTrue(error.__suppress_context__)

    with self.assertRaises(WrappedLoadError):
      elastic_utils.maybe_bubble_elastic_exception(FakeConfig(), error)

  def test_maybe_bubble_elastic_exception_terminates_on_cyclic_cause_chain(self):
    """A chain of causes that loops back on itself is searched once, without hanging."""
    self.fake_elastic.is_error_due_to_slice_down.return_value = False
    outer = WrappedLoadError("Failed to save")
    inner = MockJaxRuntimeError("PERMISSION_DENIED")
    outer.__cause__ = inner
    inner.__cause__ = outer

    elastic_utils.maybe_bubble_elastic_exception(FakeConfig(), outer)

    self.fake_elastic.is_error_due_to_slice_down.assert_called_once_with(inner)

  def test_maybe_bubble_elastic_exception_does_not_unwrap_scale_up_signal(self):
    """Only a `ScaleUpSignalError` raised as is signals a scale-up, as in `elastic_retry`; a wrapped one doesn't."""
    self.fake_elastic.is_error_due_to_slice_down.return_value = False
    error = _chained(WrappedLoadError("Failed to save"), ScaleUpSignalError())

    elastic_utils.maybe_bubble_elastic_exception(FakeConfig(), error)

  @parameterized.named_parameters(
      ("elastic_disabled", False, True),
      ("backend_without_elastic_support", True, False),
  )
  def test_maybe_bubble_elastic_exception_without_elastic_does_not_bubble(self, elastic_enabled, pathways_backend):
    """Without elastic training, nothing is an elastic event, not even a slice-down error or a scale-up signal."""
    config = FakeConfig()
    config.elastic_enabled = elastic_enabled
    self.fake_pathwaysutils.is_pathways_backend_used.return_value = pathways_backend
    self.fake_elastic.is_error_due_to_slice_down.return_value = True

    for error in (
        MockJaxRuntimeError("DATA_LOSS: slice 1 is down"),
        ScaleUpSignalError(),
        _chained(WrappedLoadError("Failed to save"), MockJaxRuntimeError("DATA_LOSS")),
    ):
      with self.subTest(error=repr(error)):
        elastic_utils.maybe_bubble_elastic_exception(config, error)

    self.fake_elastic.is_error_due_to_slice_down.assert_not_called()

  def test_checkpoint_exception_guard_checks_scale_up_on_success(self):
    """Signals ScaleUpSignalError if scale-up is active when save completes."""
    config = FakeConfig()
    config.elastic_enabled = True
    elastic_utils.elastic_manager = self.fake_manager
    self.fake_pathwaysutils.is_pathways_backend_used.return_value = True
    self.fake_manager.available_inactive_slices = {1}  # Trigger scale-up

    mock_checkpoint_manager = Mock(spec=checkpointing.ocp.training.Checkpointer)

    # Successful checkpoint save block raises ScaleUpSignalError to trigger restart
    with self.assertRaises(ScaleUpSignalError):
      with checkpointing.checkpoint_exception_guard(config, mock_checkpoint_manager):
        pass

    mock_checkpoint_manager.wait.assert_called_once()

  def test_checkpoint_exception_guard_none_manager(self):
    """Checks that checkpoint_manager=None doesn't raise AttributeError on scale-up."""
    config = FakeConfig()
    config.elastic_enabled = True
    elastic_utils.elastic_manager = self.fake_manager
    self.fake_pathwaysutils.is_pathways_backend_used.return_value = True
    self.fake_manager.available_inactive_slices = {1}  # Trigger scale-up

    with self.assertRaises(ScaleUpSignalError):
      with checkpointing.checkpoint_exception_guard(config, checkpoint_manager=None):
        pass

  def test_checkpoint_exception_guard_skips_scale_up_on_failure(self):
    """If checkpoint save fails, scale-up check should be skipped, and exception handled."""
    config = FakeConfig()
    config.elastic_enabled = True
    elastic_utils.elastic_manager = self.fake_manager
    self.fake_pathwaysutils.is_pathways_backend_used.return_value = True
    self.fake_manager.available_inactive_slices = {1}

    handler_called = False

    def handler(_err):
      nonlocal handler_called
      handler_called = True

    with checkpointing.checkpoint_exception_guard(config, self.fake_manager, handler):
      raise ValueError("Save failed")

    self.assertTrue(handler_called)

  def _hbm_config(self, nominal=1, fraction=0.9, per_device_batch_size=2):
    config = FakeConfig()
    config.elastic_nominal_per_device_batch_size = nominal
    config.elastic_hbm_budget_fraction = fraction
    config.per_device_batch_size = per_device_batch_size
    return config

  def _fake_device_limit(self, limit_bytes):
    device = Mock()
    device.memory_stats.return_value = {"bytes_limit": limit_bytes, "bytes_in_use": 0}
    self.fake_jax.local_devices.return_value = [device]

  def _hbm_stats(self, argument=40, output=0, temp=55, code=0, alias=0):
    return Mock(
        argument_size_in_bytes=argument,
        output_size_in_bytes=output,
        temp_size_in_bytes=temp,
        generated_code_size_in_bytes=code,
        alias_size_in_bytes=alias,
    )

  def test_compiled_hbm_bytes_counts_arguments_outputs_temporaries_and_code(self):
    """Donated arguments show up as arguments and outputs; the aliased bytes are subtracted."""
    stats = self._hbm_stats(argument=10, output=20, temp=30, code=5, alias=8)
    self.assertEqual(elastic_utils.compiled_hbm_bytes(stats), 10 + 20 + 30 + 5 - 8)

  def test_check_constant_padded_hbm_budget_raises_when_over_budget(self):
    """A resize that raised the per-device batch beyond 90% of HBM asks for the nominal per-device batch."""
    self._fake_device_limit(100)
    with self.assertRaises(elastic_utils.HbmBudgetExceededError) as ctx:
      elastic_utils.check_constant_padded_hbm_budget(self._hbm_config(nominal=1), self._hbm_stats(temp=55))
    self.assertEqual(
        (ctx.exception.nominal_per_device_batch_size, ctx.exception.required_bytes, ctx.exception.budget_bytes),
        (1, 95, 90),
    )
    self.assertEqual(elastic_utils.hbm_budget_override(1), "elastic_max_per_device_batch_size=1")

  def _no_fallback_config(self, setting):
    """An HBM pre-flight config whose accumulation steps may not change, so there is no fallback to restart with."""
    config = self._hbm_config(nominal=1)
    if setting == "tunix":
      config.use_tunix_gradient_accumulation = True
    else:
      config.quantization = setting
    return config

  @parameterized.named_parameters(
      ("tunix", "tunix", "use_tunix_gradient_accumulation=True"),
      ("fp8", "fp8", "FP8 quantization \\(quantization='fp8'\\)"),
      (
          "nanoo_fp8",
          "nanoo_fp8",
          "FP8 quantization \\(quantization='nanoo_fp8'\\)",
      ),
      ("fp8_gpu", "fp8_gpu", "FP8 quantization \\(quantization='fp8_gpu'\\)"),
      (
          "fp8_nanoo",
          "fp8_nanoo",
          "FP8 quantization \\(quantization='fp8_nanoo'\\)",
      ),
      (
          "te_fp8_delayedscaling",
          "te_fp8_delayedscaling",
          "FP8 quantization \\(quantization='te_fp8_delayedscaling'\\)",
      ),
  )
  def test_check_constant_padded_hbm_budget_warns_without_fallback(self, setting, reason):
    """Without a fallback the soft budget only warns: `.compile()` already fit the step, so the attempt proceeds."""
    self._fake_device_limit(100)
    config = self._no_fallback_config(setting)
    elastic_utils.check_constant_padded_hbm_budget(config, self._hbm_stats(temp=55))  # 95 > 90: no raise.
    self.fake_logging.warning.assert_called_once()
    self.assertRegex(
        self.fake_logging.warning.call_args.args[0], f"{reason} leaves no gradient-accumulation fallback; proceeding"
    )
    # A step within budget does not warn.
    self.fake_logging.warning.reset_mock()
    elastic_utils.check_constant_padded_hbm_budget(config, self._hbm_stats(temp=50))
    self.fake_logging.warning.assert_not_called()

  @parameterized.named_parameters(
      ("int8", "int8", False),
      ("fp8_qwix", "fp8", True),
      ("fp8_e4m3_qwix", "fp8_e4m3", True),
  )
  def test_check_constant_padded_hbm_budget_falls_back_with_supported_quantization(
      self, quantization, use_qwix_quantization
  ):
    """Quantization modes that support gradient accumulation keep the fallback."""
    self._fake_device_limit(100)
    config = self._hbm_config(nominal=1)
    config.quantization = quantization
    config.use_qwix_quantization = use_qwix_quantization
    with self.assertRaises(elastic_utils.HbmBudgetExceededError):
      elastic_utils.check_constant_padded_hbm_budget(config, self._hbm_stats(temp=55))

  def test_check_constant_padded_hbm_budget_passes_within_budget(self):
    self._fake_device_limit(100)
    elastic_utils.check_constant_padded_hbm_budget(self._hbm_config(nominal=1), self._hbm_stats(temp=50))  # 90 <= 90

  def test_check_constant_padded_hbm_budget_skips_when_not_applicable(self):
    """No nominal batch (per-device batch unchanged), a zero fraction, no stats or no device limit: nothing to do."""
    self._fake_device_limit(100)
    huge = self._hbm_stats(argument=10**12, temp=0)
    elastic_utils.check_constant_padded_hbm_budget(self._hbm_config(nominal=None), huge)
    elastic_utils.check_constant_padded_hbm_budget(self._hbm_config(fraction=0), huge)
    elastic_utils.check_constant_padded_hbm_budget(self._hbm_config(), None)
    disabled = self._hbm_config()
    disabled.elastic_enabled = False
    elastic_utils.check_constant_padded_hbm_budget(disabled, huge)
    # Backends without memory stats (some Pathways proxies) skip the check rather than fail the attempt.
    device = Mock()
    device.memory_stats.side_effect = RuntimeError("unavailable")
    self.fake_jax.local_devices.return_value = [device]
    elastic_utils.check_constant_padded_hbm_budget(self._hbm_config(), huge)
    device.memory_stats.side_effect = None
    device.memory_stats.return_value = None
    elastic_utils.check_constant_padded_hbm_budget(self._hbm_config(), huge)

  def test_hbm_preflight_is_a_noop_in_constant_grad_accum_mode(self):
    """`constant_grad_accum` never raises the per-device batch, so the pre-flight and the OOM fallback do not apply."""
    self._fake_device_limit(100)
    config = self._hbm_config(nominal=None)
    config.elastic_global_batch_size_mode = "constant_grad_accum"
    self.assertIsNone(elastic_utils.hbm_preflight_nominal_batch(config))
    elastic_utils.check_constant_padded_hbm_budget(config, self._hbm_stats(argument=10**12, temp=0))
    # Even if a nominal value were recorded, the mode wins: an OOM is not mapped to a restart with a bound.
    config.elastic_nominal_per_device_batch_size = 1
    self.assertIsNone(elastic_utils.hbm_preflight_nominal_batch(config))
    elastic_utils.check_constant_padded_hbm_budget(config, self._hbm_stats(argument=10**12, temp=0))

    def oom():
      raise MockJaxRuntimeError("RESOURCE_EXHAUSTED: Ran out of memory in memory space hbm")

    with self.assertRaisesRegex(MockJaxRuntimeError, "RESOURCE_EXHAUSTED"):
      elastic_utils.compile_within_hbm_budget(config, oom)
    # The advanced `constant_padded` bound still is checked.
    config.elastic_global_batch_size_mode = "constant_padded"
    self.assertEqual(elastic_utils.hbm_preflight_nominal_batch(config), 1)
    with self.assertRaisesRegex(elastic_utils.HbmBudgetExceededError, "elastic_max_per_device_batch_size=1"):
      elastic_utils.compile_within_hbm_budget(config, oom)

  def test_retry_cache_config_overrides(self):
    """Overrides drop the cached setup, survive slice changes, are not recorded twice and are emptied by reset."""
    cache = elastic_utils.RetryCache()
    cache.reset(enabled=True)
    cache.clear_if_slices_changed(frozenset({0, 1}))
    cache.put("initialize", "config_without_override")
    self.assertTrue(cache.add_config_override("elastic_max_per_device_batch_size=1"))
    self.assertFalse(cache.contains("initialize"))
    self.assertEqual(cache.config_overrides, ["elastic_max_per_device_batch_size=1"])
    self.assertFalse(cache.add_config_override("elastic_max_per_device_batch_size=1"))
    cache.clear_if_slices_changed(frozenset({0}))
    self.assertEqual(cache.config_overrides, ["elastic_max_per_device_batch_size=1"])
    cache.reset(enabled=False)
    self.assertEqual(cache.config_overrides, [])

  def test_compile_within_hbm_budget_returns_compiled_step(self):
    compiled = object()
    self.assertIs(elastic_utils.compile_within_hbm_budget(self._hbm_config(nominal=1), lambda: compiled), compiled)

  def test_compile_within_hbm_budget_maps_compile_oom_to_budget_error(self):
    """An out-of-memory compile of a raised per-device batch asks for the nominal per-device batch."""
    self._fake_device_limit(100)

    def compile_fn():
      raise MockJaxRuntimeError("RESOURCE_EXHAUSTED: Compilation failure: Ran out of memory in memory space hbm")

    with self.assertRaises(elastic_utils.HbmBudgetExceededError) as ctx:
      elastic_utils.compile_within_hbm_budget(self._hbm_config(nominal=1), compile_fn)
    self.assertEqual(
        (ctx.exception.nominal_per_device_batch_size, ctx.exception.required_bytes, ctx.exception.budget_bytes),
        (1, 0, 90),
    )
    self.assertIsInstance(ctx.exception.__cause__, MockJaxRuntimeError)
    # Without a device limit the budget is reported as 0; the fallback still applies.
    device = Mock()
    device.memory_stats.return_value = None
    self.fake_jax.local_devices.return_value = [device]
    with self.assertRaises(elastic_utils.HbmBudgetExceededError) as ctx:
      elastic_utils.compile_within_hbm_budget(self._hbm_config(nominal=1), compile_fn)
    self.assertEqual(ctx.exception.budget_bytes, 0)

  def test_compile_within_hbm_budget_reraises_other_errors(self):
    """Only an OOM of a raised per-device batch is mapped; other errors and an OOM at the nominal batch propagate."""
    self._fake_device_limit(100)

    def oom():
      raise MockJaxRuntimeError("RESOURCE_EXHAUSTED: Ran out of memory in memory space hbm")

    def other():
      raise MockJaxRuntimeError("INVALID_ARGUMENT: bad sharding")

    def value_error():
      raise ValueError("not a runtime error")

    with self.assertRaisesRegex(MockJaxRuntimeError, "RESOURCE_EXHAUSTED"):
      elastic_utils.compile_within_hbm_budget(self._hbm_config(nominal=None), oom)
    with self.assertRaisesRegex(MockJaxRuntimeError, "INVALID_ARGUMENT"):
      elastic_utils.compile_within_hbm_budget(self._hbm_config(nominal=1), other)
    with self.assertRaisesRegex(ValueError, "not a runtime error"):
      elastic_utils.compile_within_hbm_budget(self._hbm_config(nominal=1), value_error)

  def test_device_hbm_limit_bytes_queries_a_live_device_when_slice_0_is_down(self):
    """On Pathways the first local device is on slice 0; when slice 0 is down a live slice's device is queried."""
    dead = FakeDevice(slice_index=0)
    dead.memory_stats = Mock(side_effect=RuntimeError("slice 0 is not placed"))
    live = FakeDevice(slice_index=1)
    live.memory_stats = Mock(return_value={"bytes_limit": 100})
    self.fake_jax.local_devices.return_value = [dead, live]
    self.fake_jax.devices.return_value = [dead, live]
    self.fake_manager.active_slice_indices = {1}
    config = self._hbm_config(nominal=1)
    self.assertEqual(elastic_utils.device_hbm_limit_bytes(config), 100)
    dead.memory_stats.assert_not_called()
    # So the budget check still runs instead of being skipped.
    with self.assertRaisesRegex(elastic_utils.HbmBudgetExceededError, "elastic_max_per_device_batch_size=1"):
      elastic_utils.check_constant_padded_hbm_budget(config, self._hbm_stats(temp=55))
    # A live device of another process is not addressable here; the first local device is the fallback.
    live.process_index = 1
    self.assertIsNone(elastic_utils.device_hbm_limit_bytes(config))
    live.process_index = 0
    # Without a config only the first local device is queried.
    self.assertIsNone(elastic_utils.device_hbm_limit_bytes())

  def test_device_hbm_limit_bytes_falls_back_to_the_first_local_device(self):
    """When the live devices cannot be listed or do not report a limit, the first local device is used."""
    self._fake_device_limit(100)
    live = FakeDevice(slice_index=1)
    live.memory_stats = Mock(return_value={})
    self.fake_jax.devices.return_value = [live]
    self.fake_manager.active_slice_indices = {1}
    config = self._hbm_config(nominal=1)
    self.assertEqual(elastic_utils.device_hbm_limit_bytes(config), 100)
    live.memory_stats.assert_called_once()
    self.fake_jax.devices.side_effect = RuntimeError("no devices")
    self.assertEqual(elastic_utils.device_hbm_limit_bytes(config), 100)
    # A live device that is also the first local device is queried once.
    self.fake_jax.devices.side_effect = None
    self.fake_jax.local_devices.return_value = [live]
    live.memory_stats.reset_mock()
    self.assertIsNone(elastic_utils.device_hbm_limit_bytes(config))
    live.memory_stats.assert_called_once()

  def test_compile_and_check_hbm_budget(self):
    """Each compiled program is checked: an OOM compile and an over-budget compiled step both ask for the bound."""
    self._fake_device_limit(100)
    config = self._hbm_config(nominal=1)
    fits = Mock()
    fits.memory_analysis.return_value = self._hbm_stats(temp=50)
    self.assertIs(elastic_utils.compile_and_check_hbm_budget(config, lambda: fits), fits)
    over_budget = Mock()
    over_budget.memory_analysis.return_value = self._hbm_stats(temp=55)
    with self.assertRaisesRegex(elastic_utils.HbmBudgetExceededError, "elastic_max_per_device_batch_size=1"):
      elastic_utils.compile_and_check_hbm_budget(config, lambda: over_budget)

    def oom():
      raise MockJaxRuntimeError("RESOURCE_EXHAUSTED: Ran out of memory in memory space hbm")

    with self.assertRaisesRegex(elastic_utils.HbmBudgetExceededError, "elastic_max_per_device_batch_size=1"):
      elastic_utils.compile_and_check_hbm_budget(config, oom)

  @parameterized.named_parameters(
      ("tunix", "tunix", "use_tunix_gradient_accumulation=True"),
      ("fp8", "fp8", "FP8 quantization \\(quantization='fp8'\\)"),
      ("te_fp8_delayedscaling", "te_fp8_delayedscaling", "FP8 quantization \\(quantization='te_fp8_delayedscaling'\\)"),
  )
  def test_compile_within_hbm_budget_raises_value_error_without_fallback(self, setting, reason):
    """Without a fallback an OOM compile cannot be restarted with a bound, so it fails fast with the remedy."""
    self._fake_device_limit(100)
    config = self._no_fallback_config(setting)

    def oom():
      raise MockJaxRuntimeError("RESOURCE_EXHAUSTED: Ran out of memory in memory space hbm")

    with self.assertRaisesRegex(ValueError, f"ran out of HBM, and {reason} leaves no gradient-accumulation") as ctx:
      elastic_utils.compile_within_hbm_budget(config, oom)
    self.assertNotIsInstance(ctx.exception, elastic_utils.HbmBudgetExceededError)
    self.assertIn("elastic_global_batch_size_mode='scaled'", str(ctx.exception))
    self.assertIsInstance(ctx.exception.__cause__, MockJaxRuntimeError)
    # The pre-flight after a successful compile only warns (see the soft-budget test), so the full pre-flight
    # raises only for the OOM compile.
    over_budget = Mock()
    over_budget.memory_analysis.return_value = self._hbm_stats(temp=55)
    self.assertIs(elastic_utils.compile_and_check_hbm_budget(config, lambda: over_budget), over_budget)
    with self.assertRaises(ValueError):
      elastic_utils.compile_and_check_hbm_budget(config, oom)

  def test_checkpoint_exception_guard_hands_non_elastic_jax_error_to_handler(self):
    """A JaxRuntimeError that isn't a slice-down, e.g. PERMISSION_DENIED, is handled as a checkpoint failure."""
    config = FakeConfig()
    elastic_utils.elastic_manager = self.fake_manager
    self.fake_manager.available_inactive_slices = {1}
    self.fake_elastic.is_error_due_to_slice_down.return_value = False
    mock_checkpoint_manager = Mock(spec=checkpointing.ocp.training.Checkpointer)
    error = MockJaxRuntimeError("PERMISSION_DENIED: While opening TensorStore")
    handled = []

    def handler(err):
      handled.append(err)
      raise RuntimeError(f"Checkpointing failed. {err}") from err

    with self.assertRaises(RuntimeError) as raised:
      with checkpointing.checkpoint_exception_guard(config, mock_checkpoint_manager, handler):
        raise error

    self.assertEqual(handled, [error])
    self.assertIs(raised.exception.__cause__, error)
    self.assertEqual(str(raised.exception), "Checkpointing failed. PERMISSION_DENIED: While opening TensorStore")
    # A failed save doesn't check for a scale-up.
    mock_checkpoint_manager.wait.assert_not_called()

  @parameterized.named_parameters(
      ("slice_down_jax_error", lambda: MockJaxRuntimeError("DATA_LOSS: slice 1 is down"), True),
      ("scale_up_signal", ScaleUpSignalError, False),
  )
  def test_checkpoint_exception_guard_bubbles_elastic_events(self, make_error, slice_down):
    """Elastic events bypass the handler, so that `elastic_retry` can retry the attempt."""
    config = FakeConfig()
    elastic_utils.elastic_manager = self.fake_manager
    self.fake_elastic.is_error_due_to_slice_down.return_value = slice_down
    handler = Mock()
    error = make_error()

    with self.assertRaises(type(error)) as raised:
      with checkpointing.checkpoint_exception_guard(config, self.fake_manager, handler):
        raise error

    self.assertIs(raised.exception, error)
    handler.assert_not_called()

  def test_checkpoint_exception_guard_without_handler_reraises_non_elastic_error(self):
    """Without a handler, an error that isn't an elastic event is re-raised as is."""
    config = FakeConfig()
    elastic_utils.elastic_manager = self.fake_manager
    self.fake_elastic.is_error_due_to_slice_down.return_value = False
    error = MockJaxRuntimeError("PERMISSION_DENIED: While opening TensorStore")

    with self.assertRaises(MockJaxRuntimeError) as raised:
      with checkpointing.checkpoint_exception_guard(config, self.fake_manager):
        raise error

    self.assertIs(raised.exception, error)

  def test_checkpoint_exception_guard_elastic_disabled_hands_jax_error_to_handler(self):
    """Without elastic training, even a slice-down error is handled as a checkpoint failure."""
    config = FakeConfig()
    config.elastic_enabled = False
    self.fake_elastic.is_error_due_to_slice_down.return_value = True
    handler = Mock(side_effect=RuntimeError("Checkpointing failed."))
    error = MockJaxRuntimeError("DATA_LOSS: slice 1 is down")

    with self.assertRaisesRegex(RuntimeError, "Checkpointing failed."):
      with checkpointing.checkpoint_exception_guard(config, checkpoint_manager=None, handler_fn=handler):
        raise error

    handler.assert_called_once_with(error)

  def test_loader_exception_guard_passes_through_on_success(self):
    """A data loading block that doesn't raise is left alone."""
    with data_loader.loader_exception_guard(FakeConfig()):
      batch = {"inputs": [1, 2, 3]}

    self.assertEqual(batch, {"inputs": [1, 2, 3]})

  @parameterized.named_parameters(
      ("elastic_enabled", True),
      ("elastic_disabled", False),
  )
  def test_loader_exception_guard_out_of_data_stops_training(self, elastic_enabled):
    """Running out of training data ends training gracefully."""
    config = FakeConfig()
    config.elastic_enabled = elastic_enabled
    error = StopIteration("generator raised StopIteration")

    with self.assertRaises(exceptions.StopTraining) as raised:
      with data_loader.loader_exception_guard(config):
        raise error

    self.assertIs(raised.exception.__cause__, error)
    self.assertIn("You may have run out of training data", str(raised.exception))

  @parameterized.named_parameters(
      (
          "permission_denied",
          lambda: MockJaxRuntimeError("PERMISSION_DENIED: While opening TensorStore"),
          RuntimeError,
          1,
          False,
      ),
      ("slice_down", lambda: MockJaxRuntimeError("DATA_LOSS: slice 1 is down"), None, 2, True),
      (
          "other_jax_error_raised_from_slice_down",
          lambda: _chained(MockJaxRuntimeError("INVALID_ARGUMENT: Buffer was deleted"), MockJaxRuntimeError("DATA_LOSS")),
          None,
          2,
          True,
      ),
  )
  def test_elastic_retry_with_checkpoint_errors(self, make_error, expected_error, expected_attempts, expect_event):
    """End to end: only a slice-down during a checkpoint save is retried; other errors fail the run via the handler."""
    config = FakeConfig()
    elastic_utils.elastic_manager = self.fake_manager
    self.fake_elastic.is_error_due_to_slice_down.side_effect = lambda e: str(e).startswith("DATA_LOSS")
    self._fake_pathways_retry_with_one_retry()
    callback_fn = Mock()
    handled = []
    attempts = []

    def handler(err):
      handled.append(err)
      raise RuntimeError(f"Checkpointing failed. {err}") from err

    def train():
      attempts.append(len(attempts))
      if len(attempts) == 1:
        with checkpointing.checkpoint_exception_guard(config, None, handler):
          raise make_error()

    retried_train = elastic_utils.elastic_retry(config, callback_fn=callback_fn)(train)
    if expected_error is None:
      retried_train()
    else:
      with self.assertRaisesRegex(expected_error, "Checkpointing failed. PERMISSION_DENIED"):
        retried_train()

    self.assertLen(attempts, expected_attempts)
    # The checkpoint error handler only sees errors that aren't elastic events.
    self.assertLen(handled, 0 if expect_event else 1)
    self.assertEqual(callback_fn.called, expect_event)

  @parameterized.named_parameters(
      ("os_error", True, lambda: OSError("503 Service Unavailable"), False),
      ("value_error", True, lambda: ValueError("Bad record"), False),
      ("other_jax_error", True, lambda: MockJaxRuntimeError("PERMISSION_DENIED: GCS read"), False),
      (
          "raised_from_other_jax_error",
          True,
          lambda: _chained(OSError("Read failed"), MockJaxRuntimeError("UNAUTHENTICATED")),
          False,
      ),
      ("os_error_elastic_disabled", False, lambda: OSError("503 Service Unavailable"), False),
      ("slice_down_jax_error_elastic_disabled", False, lambda: MockJaxRuntimeError("DATA_LOSS: slice 1 is down"), True),
  )
  def test_loader_exception_guard_fails_job_on_unexpected_error(self, elastic_enabled, make_error, slice_down):
    """Unexpected data loading errors fail the job (exit non-zero) instead of ending training gracefully (exit 0)."""
    config = FakeConfig()
    config.elastic_enabled = elastic_enabled
    self.fake_elastic.is_error_due_to_slice_down.return_value = slice_down
    error = make_error()

    with self.assertRaises(RuntimeError) as raised:
      with data_loader.loader_exception_guard(config):
        raise error

    self.assertIs(type(raised.exception), RuntimeError)
    self.assertNotIsInstance(raised.exception, exceptions.StopTraining)
    self.assertIs(raised.exception.__cause__, error)
    self.assertIn(f"failed with {type(error)} exception: ({error})", str(raised.exception))

  @parameterized.named_parameters(
      ("slice_down_jax_error", lambda: MockJaxRuntimeError("DATA_LOSS: slice 1 is down"), True),
      (
          "raised_from_slice_down_jax_error",
          lambda: _chained(OSError("Read failed"), MockJaxRuntimeError("DATA_LOSS")),
          True,
      ),
      ("scale_up_signal", ScaleUpSignalError, False),
  )
  def test_loader_exception_guard_bubbles_elastic_events(self, make_error, slice_down):
    """With elastic training, elastic events are re-raised as is, so that `elastic_retry` can retry the attempt."""
    config = FakeConfig()
    self.fake_elastic.is_error_due_to_slice_down.return_value = slice_down
    error = make_error()

    with self.assertRaises(type(error)) as raised:
      with data_loader.loader_exception_guard(config):
        raise error

    self.assertIs(raised.exception, error)

  def test_loader_exception_guard_reraises_stop_training(self):
    """A request to end training gracefully is kept as is, not turned into a failure."""
    error = exceptions.StopTraining("Target loss is achieved.")

    with self.assertRaises(exceptions.StopTraining) as raised:
      with data_loader.loader_exception_guard(FakeConfig()):
        raise error

    self.assertIs(raised.exception, error)

  def test_loader_exception_guard_slice_down_wins_over_out_of_data(self):
    """With elastic training, a `StopIteration` raised because a slice went down is retried, not a graceful end."""
    self.fake_elastic.is_error_due_to_slice_down.return_value = True
    error = _chained(StopIteration(), MockJaxRuntimeError("DATA_LOSS: slice 1 is down"))

    with self.assertRaises(StopIteration) as raised:
      with data_loader.loader_exception_guard(FakeConfig()):
        raise error

    self.assertIs(raised.exception, error)

  @parameterized.named_parameters(
      ("keyboard_interrupt", KeyboardInterrupt),
      ("system_exit", lambda: SystemExit(3)),
  )
  def test_loader_exception_guard_leaves_base_exceptions_alone(self, make_error):
    """Exceptions that aren't errors, e.g. an interrupt or an exit, propagate unchanged."""
    error = make_error()

    with self.assertRaises(type(error)) as raised:
      with data_loader.loader_exception_guard(FakeConfig()):
        raise error

    self.assertIs(raised.exception, error)
    self.fake_elastic.is_error_due_to_slice_down.assert_not_called()

  def test_loader_exception_guard_empty_error_message(self):
    """An error without a message still fails the job with its type in the message."""
    with self.assertRaisesRegex(RuntimeError, r"failed with <class 'OSError'> exception: \(\)\."):
      with data_loader.loader_exception_guard(FakeConfig()):
        raise OSError()

  @parameterized.named_parameters(
      ("os_error", lambda: OSError("503 Service Unavailable"), RuntimeError, 1, False),
      ("out_of_data", StopIteration, exceptions.StopTraining, 1, False),
      ("slice_down", lambda: MockJaxRuntimeError("DATA_LOSS: slice 1 is down"), None, 2, True),
  )
  def test_elastic_retry_with_data_loading_errors(self, make_error, expected_error, expected_attempts, expect_event):
    """End to end: only a slice-down while loading data is retried; other errors end the run on the first attempt."""
    config = FakeConfig()
    elastic_utils.elastic_manager = self.fake_manager
    self.fake_elastic.is_error_due_to_slice_down.side_effect = lambda e: str(e).startswith("DATA_LOSS")
    self._fake_pathways_retry_with_one_retry()
    callback_fn = Mock()
    attempts = []

    def train():
      attempts.append(len(attempts))
      if len(attempts) == 1:
        with data_loader.loader_exception_guard(config):
          raise make_error()

    retried_train = elastic_utils.elastic_retry(config, callback_fn=callback_fn)(train)
    if expected_error is None:
      retried_train()
    else:
      with self.assertRaises(expected_error):
        retried_train()

    self.assertLen(attempts, expected_attempts)
    self.assertEqual(callback_fn.called, expect_event)


if __name__ == "__main__":
  unittest.main()
