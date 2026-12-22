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

# pylint: disable=missing-module-docstring, missing-function-docstring, line-too-long, g-generic-assert, protected-access, import-outside-toplevel, super-init-not-called, missing-class-docstring
import itertools
import json

import pathlib
import signal
import sys
import tempfile


from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
from etils import epath
import jax
from jax.experimental import mesh_utils
import jax.experimental.colocated_python
from jax.sharding import Mesh
from maxtext.configs import pyconfig
from maxtext.input_pipeline import multihost_dataloading
from tests.utils.test_helpers import get_test_base_output_directory
from tests.utils.test_helpers import get_test_config_path
from tests.utils.test_helpers import get_test_dataset_path
import numpy as np
import pytest

# Mock jax.experimental.colocated_python before it is imported by
# multihost_dataloading
mock.patch.object(
    jax.experimental.colocated_python,
    "colocated_python_class",
    lambda cls: cls,
).start()
mock.patch.object(
    jax.experimental.colocated_python,
    "colocated_cpu_devices",
    lambda x: x,
).start()


class MockIterator:
  """Mock iterator for testing dataloading state saving/restoring."""

  def __init__(self, mesh_size):
    self.state = 0
    self.mesh_size = mesh_size

  def __next__(self):
    self.state += 1
    return np.full((self.mesh_size, 1), self.state, dtype=np.int32)

  def get_state(self) -> dict[str, int]:
    return {"state": self.state}

  def set_state(self, state: dict[str, int]):
    self.state = state["state"]


class MockDataloader:
  """Mock dataloader for testing."""

  def __init__(self, mesh_size):
    self.mesh_size = mesh_size

  def __iter__(self) -> MockIterator:
    return MockIterator(self.mesh_size)


class MockElasticIterator:
  """Mock of grain's ElasticIterator: batch `i` is filled with `i`, and the state is the index of the next example."""

  def __init__(self, global_batch_size):
    self.global_batch_size = global_batch_size
    self.global_next_index = 0

  def __next__(self):
    batch = np.full((self.global_batch_size, 1), self.global_next_index // self.global_batch_size, dtype=np.int32)
    self.global_next_index += self.global_batch_size
    return batch

  def get_state(self) -> dict[str, int]:
    return {"global_next_index": self.global_next_index}

  def set_state(self, state: dict[str, int]):
    self.global_next_index = state["global_next_index"]


class MockElasticDataloader:
  """Mock dataloader that yields a MockElasticIterator."""

  def __init__(self, global_batch_size):
    self.global_batch_size = global_batch_size

  def __iter__(self) -> MockElasticIterator:
    return MockElasticIterator(self.global_batch_size)


class _FakeDevice:
  """A device of a colocated host, for the data shard logic."""

  def __init__(self, process_index):
    self.process_index = process_index


def _fake_mesh_array(mesh_processes, local_process, value=0):
  """Returns a stand-in for an array on a CPU mesh of 4 devices per process, as one colocated process sees it."""
  devices = []
  for process in mesh_processes:
    devices.extend(_FakeDevice(process) for _ in range(4))
  sharding = mock.Mock(
      device_set=set(devices),
      addressable_devices={d for d in devices if d.process_index == local_process},
  )
  return mock.Mock(sharding=sharding, shape=(len(devices),), addressable_data=lambda unused_index: np.array(value))


def _get_test_mesh_shapes_named():
  return [
      ("1_device", (1, 1)),
      ("2_devices", (2, 1)),
      ("4_devices", (2, 2)),
  ]


class MultihostDataloadingTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    # Note: this test uses gs://max-experiments/ (not runner logs) in cloud mode
    base_output_directory = get_test_base_output_directory(cloud_path="gs://max-experiments/")
    dataset_path = get_test_dataset_path(cloud_path="gs://maxtext-dataset/")
    batch_size = len(jax.devices())
    config = pyconfig.initialize(
        [sys.argv[0], get_test_config_path()],
        base_output_directory=base_output_directory,
        dataset_path=dataset_path,
        per_device_batch_size=1,
        run_name="test",
        mesh_axes=["data"],
        logical_axis_rules=[["batch", "data"]],
        data_sharding=["data"],
        enable_checkpointing=False,
    )
    mesh_shape_1d = (len(jax.devices()),)
    self.mesh = Mesh(mesh_utils.create_device_mesh(mesh_shape_1d), config.mesh_axes)
    # Create 2 distinct batches and cycle through them infinitely.
    global_data = np.arange(batch_size * 2 * config.max_target_length, dtype=np.int32).reshape(
        (batch_size * 2, config.max_target_length)
    )
    data_batches = [global_data[:batch_size], global_data[batch_size:]]
    self.multihost_gen = multihost_dataloading.MultiHostDataLoadIterator(itertools.cycle(data_batches), self.mesh)

  @pytest.mark.tpu_only
  def test_batch_sharded_data_pipeline(self):
    first_batch = next(self.multihost_gen)
    sec_batch = next(self.multihost_gen)
    self.assertFalse(np.array_equal(first_batch, sec_batch, equal_nan=True))

  def test_checkpoint_shard(self):
    self.assertIsNone(self.multihost_gen.checkpoint_shard)
    it = multihost_dataloading.MultiHostDataLoadIterator(iter([]), self.mesh, checkpoint_shard=(1, 2))
    self.assertEqual(it.checkpoint_shard, (1, 2))
    for bad in ((2, 2), (-1, 2)):
      with self.subTest(checkpoint_shard=bad), self.assertRaisesRegex(ValueError, "0 <= index < count"):
        multihost_dataloading.MultiHostDataLoadIterator(iter([]), self.mesh, checkpoint_shard=bad)

  @parameterized.named_parameters(*_get_test_mesh_shapes_named())
  def test_remote_iterator_wrapper_save_state(self, mesh_shape):
    if jax.default_backend() == "gpu":
      self.skipTest("Skipping colocated python tests on GPU")
    mesh_size = mesh_shape[0] * mesh_shape[1]
    if mesh_size > len(jax.devices()):
      self.skipTest(
          f"Skipping test because available devices ({len(jax.devices())}) is"
          f" less than required mesh size ({mesh_size}) for shape {mesh_shape}."
      )

    devs = jax.devices()[:mesh_size]
    devices = mesh_utils.create_device_mesh(mesh_shape, devs)
    mesh = Mesh(devices, ("x", "y"))

    def get_ds_fn(dataloading_host_index, dataloading_host_count):
      del dataloading_host_index, dataloading_host_count
      return MockDataloader(mesh_size)

    def preprocessing_fn(dataset):
      return dataset

    global_shape = (mesh_size, 1)

    with tempfile.TemporaryDirectory() as tmpdir:
      wrapper = multihost_dataloading.RemoteIteratorWrapper(
          get_ds_fn=get_ds_fn,
          preprocessing_fn=preprocessing_fn,
          global_mesh=mesh,
          global_shape=global_shape,
          checkpoint_path=tmpdir,
          elastic=False,
      )
      # Advance state once so the value is 1
      next(wrapper)

      directory = pathlib.Path(tmpdir) / "5" / "iter"
      directory.mkdir(parents=True)  # Orbax creates the directory before the hosts write into it.
      wrapper.save_state(directory)

      # Verify that the only file written is in that directory and contains {"state": 1}
      json_files = list(pathlib.Path(tmpdir).glob("**/*.json"))
      self.assertEqual(json_files, [directory / "process_0-of-1.json"])
      self.assertEqual(json.loads(json_files[0].read_text()), {"state": 1})

  @parameterized.named_parameters(*_get_test_mesh_shapes_named())
  def test_remote_iterator_wrapper_restore_state(self, mesh_shape):
    if jax.default_backend() == "gpu":
      self.skipTest("Skipping colocated python tests on GPU")
    mesh_size = mesh_shape[0] * mesh_shape[1]
    if mesh_size > len(jax.devices()):
      self.skipTest(
          f"Skipping test because available devices ({len(jax.devices())}) is"
          f" less than required mesh size ({mesh_size}) for shape {mesh_shape}."
      )

    devs = jax.devices()[:mesh_size]
    devices = mesh_utils.create_device_mesh(mesh_shape, devs)
    mesh = Mesh(devices, ("x", "y"))

    def get_ds_fn(dataloading_host_index, dataloading_host_count):
      del dataloading_host_index, dataloading_host_count
      return MockDataloader(mesh_size)

    def preprocessing_fn(dataset):
      return dataset

    global_shape = (mesh_size, 1)

    with tempfile.TemporaryDirectory() as tmpdir:
      step = 5
      state_dir = pathlib.Path(tmpdir) / str(step) / "iter"
      state_dir.mkdir(parents=True, exist_ok=True)
      state_file = state_dir / "process_0-of-1.json"
      state_file.write_text('{"state": 10}')

      wrapper = multihost_dataloading.RemoteIteratorWrapper(
          get_ds_fn=get_ds_fn,
          preprocessing_fn=preprocessing_fn,
          global_mesh=mesh,
          global_shape=global_shape,
          checkpoint_path=tmpdir,
          elastic=False,
      )

      wrapper.restore_state(state_dir)
      val = next(wrapper)

      # Next value should be 11 (state 10 + 1)
      self.assertEqual(val.addressable_data(0)[0], 11)

  @parameterized.named_parameters(*_get_test_mesh_shapes_named())
  def test_remote_iterator_wrapper_get_and_set_state(self, mesh_shape):
    if jax.default_backend() == "gpu":
      self.skipTest("Skipping colocated python tests on GPU")
    mesh_size = mesh_shape[0] * mesh_shape[1]
    if mesh_size > len(jax.devices()):
      self.skipTest(f"Needs {mesh_size} devices for mesh shape {mesh_shape}, got {len(jax.devices())}.")
    mesh = Mesh(mesh_utils.create_device_mesh(mesh_shape, jax.devices()[:mesh_size]), ("x", "y"))
    wrapper = multihost_dataloading.RemoteIteratorWrapper(
        get_ds_fn=lambda dataloading_host_index, dataloading_host_count: MockElasticDataloader(mesh_size),
        preprocessing_fn=lambda dataset, shard_index, shard_count: dataset,
        global_mesh=mesh,
        global_shape=(mesh_size, 1),
        elastic=True,
    )

    self.assertEqual(wrapper.get_state(), {"global_next_index": 0})
    next(wrapper)
    self.assertEqual(wrapper.get_state(), {"global_next_index": mesh_size})

    wrapper.set_state({"global_next_index": 3 * mesh_size})
    self.assertEqual(wrapper.get_state(), {"global_next_index": 3 * mesh_size})
    np.testing.assert_array_equal(np.asarray(next(wrapper)), np.full((mesh_size, 1), 3, dtype=np.int32))

    # Position above 2^31 - 1 survives round-trip even with jax_enable_x64=False.
    large_index = (3 << 32) + 5 * mesh_size
    wrapper.set_state({"global_next_index": large_index})
    self.assertEqual(wrapper.get_state(), {"global_next_index": large_index})

    wrapper.elastic = False
    with self.assertRaisesRegex(ValueError, "elastic=True"):
      wrapper.get_state()
    with self.assertRaisesRegex(ValueError, "elastic=True"):
      wrapper.set_state({"global_next_index": 0})

  @parameterized.named_parameters(("elastic", True), ("not_elastic", False))
  def test_remote_iterator_reads_its_shard_of_the_mesh(self, elastic):
    """After a slice-down, the remaining hosts shard the data among themselves, not among all processes."""
    get_ds_fn = mock.Mock(return_value="dataset")
    preprocessing_fn = mock.Mock(return_value=MockElasticDataloader(4))
    remote_iterator = multihost_dataloading.RemoteIterator(
        get_ds_fn=get_ds_fn,
        preprocessing_fn=preprocessing_fn,
        global_shape=(32, 1),
        checkpoint_path="",
        elastic=elastic,
    )

    # Only the second slice (processes 8-15) is left; this is process 12.
    remote_iterator.build(_fake_mesh_array(range(8, 16), local_process=12))

    get_ds_fn.assert_called_once_with(dataloading_host_index=4, dataloading_host_count=8)
    if elastic:
      preprocessing_fn.assert_called_once_with(dataset="dataset", shard_index=4, shard_count=8)
    else:
      preprocessing_fn.assert_called_once_with(dataset="dataset")

  def test_remote_iterator_build_rejects_an_array_this_host_does_not_address(self):
    """The shard comes from the one host of the mesh whose devices this process addresses."""
    get_ds_fn = mock.Mock()
    remote_iterator = multihost_dataloading.RemoteIterator(
        get_ds_fn=get_ds_fn,
        preprocessing_fn=mock.Mock(),
        global_shape=(32, 1),
        checkpoint_path="",
        elastic=True,
    )

    # An array on the mesh of the second slice (processes 8-15), as process 3 of the first slice would see it.
    with self.assertRaisesRegex(ValueError, r"exactly one host of the mesh.*processes \[\]"):
      remote_iterator.build(_fake_mesh_array(range(8, 16), local_process=3))
    get_ds_fn.assert_not_called()

  def test_remote_iterator_wrapper_passes_the_directory_and_waits_for_the_colocated_calls(self):
    """Colocated calls run asynchronously: the state must be written before Orbax commits the checkpoint, and a
    failed restore must raise."""
    wrapper = multihost_dataloading.RemoteIteratorWrapper.__new__(multihost_dataloading.RemoteIteratorWrapper)
    wrapper.cpu_mesh = Mesh(np.array(jax.devices()[:1]), ("x",))
    wrapper.elastic = True
    wrapper.local_iterator = mock.Mock()
    directory = "gs://bucket/checkpoints/5/iter"

    wrapper.save_state(directory)
    wrapper.restore_state(directory)
    wrapper.set_state({"global_next_index": 7})

    for colocated_call in (wrapper.local_iterator.save_state, wrapper.local_iterator.restore_state):
      (directory_array,) = colocated_call.call_args.args
      self.assertEqual(multihost_dataloading._state_file(directory_array), epath.Path(directory) / "process_0-of-1.json")
      colocated_call.return_value.block_until_ready.assert_called_once()
    wrapper.local_iterator.set_state.return_value.block_until_ready.assert_called_once()

  def test_remote_iterator_wrapper_exchanges_shard_counts_including_int64(self):
    if jax.default_backend() == "gpu":
      self.skipTest("Skipping colocated python tests on GPU")
    mesh = Mesh(np.array(jax.devices()[:1]), ("x",))
    large_count = (3 << 32) + 7
    received = []

    class _CountingLoader:

      def count_local_shards(self, shard_index, shard_count):
        if (shard_index, shard_count) != (0, 1):
          raise ValueError(f"Unexpected shard: {(shard_index, shard_count)}")
        return 2, 1, 99, [large_count, 13]

      def set_shard_counts(self, counts):
        received.append(counts)

      def __call__(self, dataloading_host_index, dataloading_host_count):
        del dataloading_host_index, dataloading_host_count
        return MockElasticDataloader(1)

    wrapper = multihost_dataloading.RemoteIteratorWrapper(
        get_ds_fn=_CountingLoader(),
        preprocessing_fn=lambda dataset, shard_index, shard_count: dataset,
        global_mesh=mesh,
        global_shape=(1, 1),
        elastic=True,
        count_shards=True,
    )
    self.addCleanup(wrapper.close)
    self.assertEqual(received, [[large_count, 13]])

  def test_int64_round_trip(self):
    rows = np.array([[0, -1, (3 << 32) + 7]], dtype=np.int64)
    packed = multihost_dataloading.pack_int64_rows(rows)
    self.assertEqual(packed.dtype, np.int32)
    self.assertEqual(packed.shape, (1, 3, 2))
    np.testing.assert_array_equal(multihost_dataloading.unpack_int64_rows(packed), rows)

  def test_combine_shard_count_rows_uses_host_label(self):
    # 2 loading hosts counting 5 shards: host 0 has shards 0, 2, 4; host 1 has shards 1, 3.
    rows = np.array([[5, 2, 12345, 0, 2, 10, 30, 50], [5, 2, 12345, 1, 2, 20, 40, -1]], dtype=np.int64)
    counts, num_patterns = multihost_dataloading.combine_shard_count_rows(rows, host_label="loading hosts")
    self.assertEqual(counts.tolist(), [10, 20, 30, 40, 50])
    self.assertEqual(num_patterns, 2)

    rows[1, 2] = 99999
    with self.assertRaisesRegex(ValueError, "Loading hosts resolved inconsistent shard file lists"):
      multihost_dataloading.combine_shard_count_rows(rows, host_label="loading hosts")

  def test_exchange_shard_counts_combines_multi_host_slices_and_detects_mismatch(self):
    wrapper = multihost_dataloading.RemoteIteratorWrapper.__new__(multihost_dataloading.RemoteIteratorWrapper)
    wrapper.cpu_mesh = Mesh(np.array(jax.devices()[:1]), ("x",))
    # A Pathways controller sees every device of the mesh as process 0.
    wrapper.dummy_array = _fake_mesh_array([0, 0, 0], local_process=0)
    wrapper.local_iterator = mock.Mock()

    # 3 colocated hosts (4 CPU devices per host = 12 rows) counting 5 shards: [10, 20, 30, 40, 50].
    host_rows = [
        [5, 2, 12345, 0, 3, 10, 40],
        [5, 2, 12345, 1, 3, 20, 50],
        [5, 2, 12345, 2, 3, 30, -1],
    ]
    raw = np.repeat(np.array(host_rows, dtype=np.int64), 4, axis=0).view(np.int32).reshape((12, 7, 2))
    wrapper.local_iterator.count_shards.return_value = raw
    counts_array = wrapper._exchange_shard_counts()

    received = []

    class _HostLoader:

      def set_shard_counts(self, counts):
        received.append(counts)

      def __call__(self, **_kwargs):
        return MockElasticDataloader(4)

    remote_it = multihost_dataloading.RemoteIterator(
        get_ds_fn=_HostLoader(),
        preprocessing_fn=lambda dataset, shard_index, shard_count: dataset,
        global_shape=(12, 1),
        checkpoint_path="",
        elastic=True,
    )
    remote_it.build(_fake_mesh_array([8, 9, 10], local_process=9), counts_array)
    self.assertEqual(received, [[10, 20, 30, 40, 50]])

    missing_host = np.array(host_rows[:2], dtype=np.int64).view(np.int32).reshape((2, 7, 2))
    wrapper.local_iterator.count_shards.return_value = missing_host
    with self.assertRaisesRegex(ValueError, "Expected shard counts from 3 colocated hosts"):
      wrapper._exchange_shard_counts()

    mixed_counts = np.array([[5, 1, 12345, 0, 2, 10, 30], [5, 1, 12345, 1, 3, 20, 40]], dtype=np.int64)
    wrapper.local_iterator.count_shards.return_value = mixed_counts.view(np.int32).reshape((2, 7, 2))
    with self.assertRaisesRegex(ValueError, "different host counts"):
      wrapper._exchange_shard_counts()

    bad_rows = np.array([[5, 1, 12345, 0, 2, 10], [5, 1, 99999, 1, 2, 20]], dtype=np.int64)
    wrapper.local_iterator.count_shards.return_value = bad_rows.view(np.int32).reshape((2, 6, 2))
    with self.assertRaisesRegex(ValueError, "inconsistent shard file lists"):
      wrapper._exchange_shard_counts()

  def test_shard_counts_round_trip_with_pathways_controller(self):
    """Hosts count their shards in `count_shards` and the controller combines them, though it sees one process."""
    file_counts = [10, 20, 30, 40, 50]

    class _HostLoader:

      def __init__(self):
        self.received = []

      def count_local_shards(self, shard_index, shard_count):
        return len(file_counts), 1, 12345, file_counts[shard_index::shard_count]

      def set_shard_counts(self, counts):
        self.received.append(counts)

      def __call__(self, **_kwargs):
        return MockElasticDataloader(4)

    mesh_processes = [8, 9, 10]
    loaders = [_HostLoader() for _ in mesh_processes]
    remote_iterators = [
        multihost_dataloading.RemoteIterator(
            get_ds_fn=loader,
            preprocessing_fn=lambda dataset, shard_index, shard_count: dataset,
            global_shape=(12, 1),
            checkpoint_path="",
            elastic=True,
        )
        for loader in loaders
    ]
    # Each host puts its row on its 4 CPU devices; the controller reads the rows of all hosts as one array.
    with (
        mock.patch.object(jax, "device_put", lambda arrays, devices: arrays),
        mock.patch.object(
            jax, "make_array_from_single_device_arrays", lambda shape, sharding, arrays: np.concatenate(arrays)
        ),
    ):
      raw = np.concatenate(
          [
              remote_it.count_shards(_fake_mesh_array(mesh_processes, local_process=process))
              for remote_it, process in zip(remote_iterators, mesh_processes)
          ]
      )

    wrapper = multihost_dataloading.RemoteIteratorWrapper.__new__(multihost_dataloading.RemoteIteratorWrapper)
    wrapper.cpu_mesh = Mesh(np.array(jax.devices()[:1]), ("x",))
    # A Pathways controller sees every device of the mesh as process 0.
    wrapper.dummy_array = _fake_mesh_array([0, 0, 0], local_process=0)
    wrapper.local_iterator = mock.Mock()
    wrapper.local_iterator.count_shards.return_value = raw
    counts_array = wrapper._exchange_shard_counts()

    for remote_it, process in zip(remote_iterators, mesh_processes):
      remote_it.build(_fake_mesh_array(mesh_processes, local_process=process), counts_array)
    self.assertEqual([loader.received for loader in loaders], [[file_counts]] * len(mesh_processes))
    self.assertEqual([(it.shard_index, it.shard_count) for it in remote_iterators], [(0, 3), (1, 3), (2, 3)])

  def test_singleton_object_store_cleanup_preserves_mtc_objects(self):
    """Verifies that RemoteIterator initialization preserves MTC objects in SINGLETON_OBJECT_STORE."""
    from jax.experimental.colocated_python.obj_backend import SINGLETON_OBJECT_STORE, _ObjectState

    class MockMtcCheckpointer:

      def __init__(self):
        self.closed = False

      def close(self):
        self.closed = True

    class MockRemoteIterator(multihost_dataloading.RemoteIterator):

      def __init__(self):
        self.closed = False

      def close(self, dummy_array=None):
        self.closed = True

    mtc_obj = MockMtcCheckpointer()
    old_iter = MockRemoteIterator()

    with SINGLETON_OBJECT_STORE._lock:
      SINGLETON_OBJECT_STORE._storage.clear()
      SINGLETON_OBJECT_STORE._storage["mtc_checkpointer_uid"] = _ObjectState(  # pyrefly: ignore[unsupported-operation]
          is_being_initialized=False, obj=mtc_obj
      )
      SINGLETON_OBJECT_STORE._storage["old_iterator_uid"] = _ObjectState(  # pyrefly: ignore[unsupported-operation]
          is_being_initialized=False, obj=old_iter
      )

    def dummy_get_ds(dataloading_host_index, dataloading_host_count):
      del dataloading_host_index, dataloading_host_count
      return MockDataloader(1)

    _ = multihost_dataloading.RemoteIterator(
        get_ds_fn=dummy_get_ds,
        preprocessing_fn=lambda dataset: dataset,
        global_shape=(1, 1),
        checkpoint_path="/tmp",
        elastic=False,
    )

    with SINGLETON_OBJECT_STORE._lock:
      # MTC object must still be in SINGLETON_OBJECT_STORE and not closed
      self.assertIn("mtc_checkpointer_uid", SINGLETON_OBJECT_STORE._storage)
      self.assertIs(SINGLETON_OBJECT_STORE._storage["mtc_checkpointer_uid"].obj, mtc_obj)
      self.assertFalse(mtc_obj.closed)

      # Old RemoteIterator must be evicted and closed
      self.assertNotIn("old_iterator_uid", SINGLETON_OBJECT_STORE._storage)
      self.assertTrue(old_iter.closed)
      SINGLETON_OBJECT_STORE._storage.clear()

  @mock.patch("os.path.exists", return_value=True)
  @mock.patch("os.listdir")
  @mock.patch("builtins.open")
  @mock.patch("os.kill")
  def test_orphan_cleanup_preserves_healthy_multiprocessing_processes(
      self, mock_kill, mock_open_fn, mock_listdir, mock_exists
  ):
    """Verifies that orphan cleanup terminates only PPid==1 processes and preserves healthy ones."""
    del mock_exists
    mock_listdir.return_value = ["101", "102", "103"]

    def fake_open(filepath, *args, **kwargs):
      del args, kwargs
      if filepath == "/proc/101/cmdline":
        return mock.mock_open(read_data=b"python -m multiprocessing.spawn").return_value
      elif filepath == "/proc/101/status":
        return mock.mock_open(read_data="Name:\tpython\nPPid:\t1\n").return_value
      elif filepath == "/proc/102/cmdline":
        return mock.mock_open(read_data=b"python -m multiprocessing.spawn").return_value
      elif filepath == "/proc/102/status":
        return mock.mock_open(read_data="Name:\tpython\nPPid:\t50\n").return_value
      elif filepath == "/proc/103/cmdline":
        return mock.mock_open(read_data=b"/bin/bash").return_value
      elif filepath == "/proc/103/status":
        return mock.mock_open(read_data="Name:\tbash\nPPid:\t1\n").return_value
      raise FileNotFoundError(filepath)

    mock_open_fn.side_effect = fake_open

    multihost_dataloading._cleanup_orphaned_multiprocessing_processes()

    # Verify that only PID 101 (orphan) was sent kill signals (SIGTERM, then SIGKILL)
    self.assertEqual(mock_kill.call_count, 2)
    self.assertEqual(mock_kill.call_args_list[0], mock.call(101, signal.SIGTERM))
    self.assertEqual(mock_kill.call_args_list[1], mock.call(101, signal.SIGKILL))

  @mock.patch("os.path.exists", return_value=True)
  @mock.patch("os.listdir")
  @mock.patch("builtins.open")
  @mock.patch("os.kill")
  def test_orphan_cleanup_skips_already_dead_process_on_sigterm(self, mock_kill, mock_open_fn, mock_listdir, mock_exists):
    """Verifies that if SIGTERM raises ProcessLookupError, SIGKILL is not attempted."""
    del mock_exists
    mock_listdir.return_value = ["101"]

    def fake_open(filepath, *args, **kwargs):
      del args, kwargs
      if filepath == "/proc/101/cmdline":
        return mock.mock_open(read_data=b"python -m multiprocessing.spawn").return_value
      elif filepath == "/proc/101/status":
        return mock.mock_open(read_data="Name:\tpython\nPPid:\t1\n").return_value
      raise FileNotFoundError(filepath)

    mock_open_fn.side_effect = fake_open
    mock_kill.side_effect = [ProcessLookupError()]

    multihost_dataloading._cleanup_orphaned_multiprocessing_processes()

    # Only SIGTERM was attempted; because it raised ProcessLookupError, SIGKILL was skipped
    self.assertEqual(mock_kill.call_count, 1)
    self.assertEqual(mock_kill.call_args_list[0], mock.call(101, signal.SIGTERM))

  @mock.patch("os.getpid", return_value=1)
  @mock.patch("os.path.exists")
  @mock.patch("os.kill")
  def test_orphan_cleanup_skips_when_running_as_pid_1(self, mock_kill, mock_exists, mock_getpid):
    """Verifies that orphan cleanup does not kill direct child workers when running as container PID 1."""
    del mock_exists, mock_getpid
    multihost_dataloading._cleanup_orphaned_multiprocessing_processes()
    mock_kill.assert_not_called()

  def test_terminate_iterator_workers_and_close(self):
    """Verifies targeted worker termination on iterator/dataloader objects."""

    class MockWorker:

      def __init__(self):
        self.terminated = False
        self.joined = False

      def terminate(self):
        self.terminated = True

      def join(self, timeout=None):
        del timeout
        self.joined = True

    class MockPool:

      def __init__(self):
        self.terminated = False

      def terminate(self):
        self.terminated = True

    class MockParent:

      def __init__(self):
        self._workers = [MockWorker(), MockWorker()]
        self._pool = MockPool()

    class MockIterWithParent:

      def __init__(self):
        self._parent = MockParent()
        self.closed = False

      def close(self):
        self.closed = True

    it = MockIterWithParent()
    multihost_dataloading._close_iterator(it)
    multihost_dataloading._terminate_iterator_workers(it)

    self.assertTrue(it.closed)
    for w in it._parent._workers:
      self.assertTrue(w.terminated)
      self.assertTrue(w.joined)
    self.assertTrue(it._parent._pool.terminated)

    class MockGrainRootIterator:

      def __init__(self):
        self._parents = ()
        self._workers = [MockWorker()]

      @property
      def _parent(self):
        assert len(self._parents) == 1, self._parents
        return self._parents[0]

    grain_it = MockGrainRootIterator()
    multihost_dataloading._terminate_iterator_workers(grain_it)
    self.assertTrue(grain_it._workers[0].terminated)

  def test_reset_closes_previous_local_iterator(self):
    """reset() must close the previous local_iterator before constructing a new one."""
    created = []

    class _ClosableIterator:

      def __init__(self, batch):
        self.batch = batch
        self.close_calls = 0

      def __iter__(self):
        return self

      def __next__(self):
        return self.batch

      def close(self):
        self.close_calls += 1

    class _ReusableLoader:

      def __init__(self, batch):
        self.batch = batch

      def __iter__(self):
        it = _ClosableIterator(self.batch)
        created.append(it)
        return it

    batch_size = len(jax.devices())
    batch = {"inputs": np.ones((batch_size, 4), dtype=np.int32)}
    mh_iter = multihost_dataloading.MultiHostDataLoadIterator(_ReusableLoader(batch), self.mesh)
    try:
      self.assertLen(created, 1)
      self.assertEqual(created[0].close_calls, 0)

      mh_iter.reset()
      self.assertLen(created, 2)
      self.assertEqual(created[0].close_calls, 1)
      self.assertEqual(created[1].close_calls, 0)
    finally:
      mh_iter.close()
    self.assertEqual(created[1].close_calls, 1)

  def test_close_is_idempotent_and_clears_references(self):
    """close() must be idempotent and clear local_iterator and last_local_data."""
    close_calls = 0

    class _ClosableIterator:

      def __init__(self, batch):
        self.batch = batch

      def __iter__(self):
        return self

      def __next__(self):
        return self.batch

      def close(self):
        nonlocal close_calls
        close_calls += 1

    class _Loader:

      def __init__(self, batch):
        self.batch = batch

      def __iter__(self):
        return _ClosableIterator(self.batch)

    batch_size = len(jax.devices())
    batch = {"inputs": np.arange(batch_size * 4, dtype=np.int32).reshape(batch_size, 4)}
    mh_iter = multihost_dataloading.MultiHostDataLoadIterator(_Loader(batch), self.mesh)
    next(mh_iter)
    self.assertIsNotNone(mh_iter.local_iterator)
    self.assertIsNotNone(mh_iter.last_local_data)

    mh_iter.close()
    self.assertEqual(close_calls, 1)
    self.assertIsNone(mh_iter.local_iterator)
    self.assertIsNone(mh_iter.last_local_data)

    # Second close must be a no-op.
    mh_iter.close()
    self.assertEqual(close_calls, 1)

  def test_last_local_data_stores_shape_dtype_struct_and_pads(self):
    """last_local_data stores only ShapeDtypeStruct so raw batch arrays are not pinned."""
    batch_size = len(jax.devices())
    raw_batch = {"inputs": np.full((batch_size, 4), 7, dtype=np.int32)}
    mh_iter = multihost_dataloading.MultiHostDataLoadIterator([raw_batch], self.mesh, generate_padding_batch=True)
    try:
      first = next(mh_iter)
      np.testing.assert_array_equal(np.asarray(first["inputs"]), raw_batch["inputs"])
      self.assertIsNotNone(mh_iter.last_local_data)
      assert mh_iter.last_local_data is not None
      self.assertIsInstance(mh_iter.last_local_data["inputs"], jax.ShapeDtypeStruct)
      self.assertEqual(mh_iter.last_local_data["inputs"].shape, (batch_size, 4))
      self.assertEqual(mh_iter.last_local_data["inputs"].dtype, np.int32)

      # After exhaustion, generate_padding_batch=True yields a zero batch of matching shape/dtype.
      pad_batch = next(mh_iter)
      self.assertTrue(mh_iter.out_of_data)
      np.testing.assert_array_equal(np.asarray(pad_batch["inputs"]), np.zeros((batch_size, 4), dtype=np.int32))
      self.assertEqual(pad_batch["inputs"].dtype, np.int32)
    finally:
      mh_iter.close()

  def test_cleanup_all_iterators_drains_grain_async_del_pool_non_destructively(self):
    """cleanup_all_iterators() drains in-flight Grain async del tasks without closing the pool."""
    from multiprocessing import pool as mp_pool
    import threading
    import types
    import grain.python  # pylint: disable=import-outside-toplevel

    # Guard against Grain relocating or renaming the private async-del pool attribute.
    self.assertTrue(hasattr(grain.python.SharedMemoryArray, "_del_thread_pool"))

    del_pool = mp_pool.ThreadPool(1)
    task_started = threading.Event()
    release_task = threading.Event()
    drain_finished = threading.Event()
    completed = []

    def _gated_unlink():
      task_started.set()
      release_task.wait(timeout=5.0)
      completed.append("first")

    try:
      fake_shm_cls = types.SimpleNamespace(_del_thread_pool=del_pool)
      fake_mod = types.SimpleNamespace(SharedMemoryArray=fake_shm_cls)
      del_pool.apply_async(_gated_unlink)
      self.assertTrue(task_started.wait(timeout=5.0))

      def _run_cleanup():
        with mock.patch.dict(sys.modules, {"grain._src.python.ipc.shared_memory_array": fake_mod}):
          with mock.patch.object(multihost_dataloading, "_cleanup_orphaned_multiprocessing_processes"):
            multihost_dataloading.cleanup_all_iterators()
        drain_finished.set()

      cleanup_thread = threading.Thread(target=_run_cleanup)
      cleanup_thread.start()
      try:
        # Drain must stay blocked while the queued unlink task is still running.
        self.assertFalse(drain_finished.wait(timeout=0.05))
        self.assertEqual(completed, [])
      finally:
        release_task.set()
        cleanup_thread.join(timeout=5.0)

      self.assertTrue(drain_finished.is_set())
      self.assertEqual(completed, ["first"])
      # Pool must remain usable for elastic re-entry.
      self.assertEqual(del_pool.apply(lambda: "reentry_ok"), "reentry_ok")
    finally:
      del_pool.close()
      del_pool.join()

  def test_close_then_reset_reentry_and_closed_next_raises(self):
    """next() after close() raises RuntimeError, and reset() / iter() restore iteration."""
    batch_size = len(jax.devices())
    raw_batch = {"inputs": np.full((batch_size, 4), 3, dtype=np.int32)}
    mh_iter = multihost_dataloading.MultiHostDataLoadIterator([raw_batch], self.mesh)
    try:
      mh_iter.close()
      with self.assertRaisesRegex(RuntimeError, "closed MultiHostDataLoadIterator"):
        next(mh_iter)

      mh_iter.reset()
      out = next(mh_iter)
      np.testing.assert_array_equal(np.asarray(out["inputs"]), raw_batch["inputs"])

      # reset() followed immediately by close() must clear _reset_and_unread so iter() rebuilds cleanly.
      mh_iter.reset()
      mh_iter.close()
      out_after_iter = next(iter(mh_iter))
      np.testing.assert_array_equal(np.asarray(out_after_iter["inputs"]), raw_batch["inputs"])
    finally:
      mh_iter.close()

  def test_close_after_exhausted_padding_batch_raises_runtime_error(self):
    """Closing an exhausted generate_padding_batch=True iterator must fail with RuntimeError on next()."""
    batch_size = len(jax.devices())
    raw_batch = {"inputs": np.full((batch_size, 4), 5, dtype=np.int32)}
    mh_iter = multihost_dataloading.MultiHostDataLoadIterator([raw_batch], self.mesh, generate_padding_batch=True)
    try:
      next(mh_iter)
      next(mh_iter)  # exhausts data -> sets out_of_data=True and yields padding batch
      self.assertTrue(mh_iter.out_of_data)

      mh_iter.close()
      self.assertFalse(mh_iter.out_of_data)
      with self.assertRaisesRegex(RuntimeError, "closed MultiHostDataLoadIterator"):
        next(mh_iter)
    finally:
      mh_iter.close()

  def test_reset_does_not_close_self_iterator_dataloader(self):
    """reset() must not close the dataloader when iter(dataloader) returns dataloader itself."""
    batch_size = len(jax.devices())
    batch = {"inputs": np.ones((batch_size, 4), dtype=np.int32)}

    class _SelfIteratorLoader:

      def __init__(self):
        self.close_calls = 0

      def __iter__(self):
        return self

      def __next__(self):
        return batch

      def close(self):
        self.close_calls += 1

    loader = _SelfIteratorLoader()
    mh_iter = multihost_dataloading.MultiHostDataLoadIterator(loader, self.mesh)
    try:
      mh_iter.reset()
      self.assertEqual(loader.close_calls, 0)
    finally:
      mh_iter.close()
    self.assertEqual(loader.close_calls, 1)

  def test_to_shape_dtype_struct_handles_non_numpy_dtype(self):
    """_to_shape_dtype_struct falls back to np.asarray when .dtype is not directly NumPy-compatible."""

    class _CustomTensorLike:

      shape = (2, 4)
      dtype = object()  # Not convertible via np.dtype(...)

      def __array__(self, dtype=None):
        return np.zeros((2, 4), dtype=dtype or np.int32)

    struct = multihost_dataloading._to_shape_dtype_struct(_CustomTensorLike())
    self.assertIsInstance(struct, jax.ShapeDtypeStruct)
    self.assertEqual(struct.shape, (2, 4))
    self.assertEqual(struct.dtype, np.int32)

  def test_close_iterators_only_closes_specified_iterators(self):
    """close_iterators() closes wrapped, listed, and single targets without closing unrelated iterators."""
    from maxtext.utils import train_utils

    batch_size = len(jax.devices())
    batch = {"inputs": np.ones((batch_size, 4), dtype=np.int32)}
    owned = multihost_dataloading.MultiHostDataLoadIterator([batch], self.mesh)
    owned_diloco = multihost_dataloading.MultiHostDataLoadIterator([batch], self.mesh)
    owned_single = multihost_dataloading.MultiHostDataLoadIterator([batch], self.mesh)
    unrelated = multihost_dataloading.MultiHostDataLoadIterator([batch], self.mesh)
    wrapped_owned = train_utils._ReorderedDataIterator(lambda x: x, owned)  # pylint: disable=protected-access
    try:
      multihost_dataloading.close_iterators(([wrapped_owned, owned_diloco], None))
      self.assertIsNone(owned.local_iterator)
      self.assertIsNone(owned_diloco.local_iterator)
      # Passing a single iterator directly must close it without iterating/consuming batches.
      multihost_dataloading.close_iterators(owned_single)
      self.assertIsNone(owned_single.local_iterator)

      self.assertIsNotNone(unrelated.local_iterator)
      out = next(unrelated)
      np.testing.assert_array_equal(np.asarray(out["inputs"]), batch["inputs"])
    finally:
      unrelated.close()

  def test_remote_iterator_close_is_idempotent_and_reset_reopens(self):
    """RemoteIterator.close() is idempotent and reset() clears _closed so later close() runs."""
    created_iters = []
    created_loaders = []

    class _ClosableIter:

      def __init__(self):
        self.close_calls = 0

      def __iter__(self):
        return self

      def __next__(self):
        return {"inputs": np.ones((1, 2), dtype=np.int32)}

      def close(self):
        self.close_calls += 1

    class _ClosableLoader:

      def __init__(self):
        self.close_calls = 0

      def __iter__(self):
        it = _ClosableIter()
        created_iters.append(it)
        return it

      def close(self):
        self.close_calls += 1

    def _get_ds(dataloading_host_index, dataloading_host_count):
      del dataloading_host_index, dataloading_host_count
      loader = _ClosableLoader()
      created_loaders.append(loader)
      return loader

    remote_it = multihost_dataloading.RemoteIterator(
        get_ds_fn=_get_ds,
        preprocessing_fn=lambda dataset: dataset,
        global_shape=(1, 2),
        checkpoint_path="/tmp",
        elastic=False,
    )
    remote_it.shard_index = 0
    remote_it.shard_count = 1
    remote_it.reset()

    with mock.patch.object(multihost_dataloading, "_cleanup_orphaned_multiprocessing_processes"):
      remote_it.close()
      self.assertTrue(remote_it._closed)
      self.assertEqual(created_iters[0].close_calls, 1)
      self.assertEqual(created_loaders[0].close_calls, 1)

      # Second close() without reset() must be a no-op.
      remote_it.close()
      self.assertEqual(created_iters[0].close_calls, 1)
      self.assertEqual(created_loaders[0].close_calls, 1)

      # reset() after close() must not double-close dataloader[0], and a second reset() without
      # an intervening close() must close iterator[1] and dataloader[1] before rebuilding.
      remote_it.reset()
      self.assertFalse(remote_it._closed)
      self.assertEqual(created_loaders[0].close_calls, 1)

      remote_it.reset()
      self.assertEqual(created_iters[1].close_calls, 1)
      self.assertEqual(created_loaders[1].close_calls, 1)
      self.assertEqual(created_iters[2].close_calls, 0)
      self.assertEqual(created_loaders[2].close_calls, 0)

      remote_it.close()
      self.assertEqual(created_iters[2].close_calls, 1)
      self.assertEqual(created_loaders[2].close_calls, 1)

      # If reset() fails after closing the active iterator, a subsequent close() must not double-close.
      remote_it.reset()
      remote_it.get_ds_fn = mock.Mock(side_effect=RuntimeError("boom"))
      with self.assertRaisesRegex(RuntimeError, "boom"):
        remote_it.reset()
      self.assertTrue(remote_it._closed)
      self.assertEqual(created_iters[3].close_calls, 1)
      self.assertEqual(created_loaders[3].close_calls, 1)
      remote_it.close()
      self.assertEqual(created_iters[3].close_calls, 1)
      self.assertEqual(created_loaders[3].close_calls, 1)

  def test_remote_iterator_wrapper_close_idempotent_and_reset_reopens(self):
    """RemoteIteratorWrapper.reset() clears _closed so a later close() delegates again."""
    wrapper = multihost_dataloading.RemoteIteratorWrapper.__new__(multihost_dataloading.RemoteIteratorWrapper)
    wrapper._closed = False
    wrapper.dummy_array = object()
    wrapper.local_iterator = mock.Mock()

    wrapper.close()
    wrapper.close()
    wrapper.local_iterator.close.assert_called_once_with(wrapper.dummy_array)

    wrapper.reset()
    wrapper.local_iterator.reset.assert_called_once()
    self.assertFalse(wrapper._closed)

    wrapper.close()
    self.assertEqual(wrapper.local_iterator.close.call_count, 2)


if __name__ == "__main__":
  absltest.main()
