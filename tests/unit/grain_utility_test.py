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

"""Unit tests for the consolidated grain v1 ``GrainCheckpointable``."""

import asyncio
import functools
import json
import os
import pathlib
import tempfile
from types import SimpleNamespace
from typing import Any
import unittest
from unittest import mock

from absl.testing import parameterized
import grain
from grain import experimental as grain_experimental
import grain.sharding
import jax
from jax.experimental import colocated_python
from jax.sharding import Mesh
import numpy as np
from maxtext.common import grain_utility
from maxtext.input_pipeline import grain_data_processing
from maxtext.input_pipeline import multihost_dataloading
from orbax.checkpoint import v1 as ocp


ElasticIterator = grain_experimental.ElasticIterator
GrainCheckpointable = grain_utility.GrainCheckpointable


def _std_iter() -> Any:
  return iter(grain.MapDataset.range(10).to_iter_dataset())


def _elastic_iter():
  return ElasticIterator(
      grain.MapDataset.range(40),
      global_batch_size=2,
      shard_options=grain.sharding.ShardOptions(shard_index=0, shard_count=1),
  )


class _FakeRemote(grain_utility.RemoteIteratorWrapper):
  """Stands in for RemoteIteratorWrapper.

  With `elastic=True` the controller gets and sets the global position; otherwise the colocated hosts save and restore
  their own state files in the directory they are given.
  """

  def __init__(self, events=None, elastic=False, state=None):
    # pylint: disable=super-init-not-called
    self.elastic = elastic
    self.per_shard_state = False
    self.state = state
    self.saved_directory = None
    self.restored_directory = None
    self.events = [] if events is None else events

  def save_state(self, directory):
    self.saved_directory = directory
    self.events.append("saved")

  def restore_state(self, directory):
    self.restored_directory = directory

  def get_state(self):
    return self.state

  def set_state(self, state):
    self.state = state


class _FakeDirectory:
  """Stands in for the directory Orbax hands to `save`, which Orbax may not have created yet."""

  def __init__(self, path, events):
    self.path = path
    self.events = events

  async def await_creation(self):
    self.events.append("created")
    return self.path


async def _drive(stateful_coro):
  background = await stateful_coro
  await background


class TestGrainCheckpointable(unittest.TestCase):
  """Tests for the GrainCheckpointable class."""

  def test_standard_delegates_to_grain_native(self):
    with tempfile.TemporaryDirectory() as d:
      path = pathlib.Path(d) / "ckpt"
      it = _std_iter()
      for _ in range(4):
        next(it)
      expected = it.get_state()
      ocp.save_checkpointables(str(path), {"iter": GrainCheckpointable(it)})
      # grain-native writes its own per-process file name.
      self.assertTrue((path / "iter" / "process_0-of-1.json").exists())
      restored = _std_iter()
      ocp.load_checkpointables(str(path), {"iter": GrainCheckpointable(restored)})
      self.assertEqual(restored.get_state(), expected)

  def test_elastic_writes_single_shared_file(self):
    with tempfile.TemporaryDirectory() as d:
      path = pathlib.Path(d) / "ckpt"
      it = _elastic_iter()
      for _ in range(3):
        next(it)
      expected = it.get_state()
      ocp.save_checkpointables(str(path), {"iter": GrainCheckpointable(it)})
      self.assertTrue((path / "iter" / "process_0.json").exists())  # reshard-safe
      restored = _elastic_iter()
      ocp.load_checkpointables(str(path), {"iter": GrainCheckpointable(restored)})
      self.assertEqual(restored.get_state(), expected)

  def test_scaled_list_explicit_index_count(self):
    with tempfile.TemporaryDirectory() as d:
      path = pathlib.Path(d) / "ckpt"
      a, b = _std_iter(), _std_iter()
      for _ in range(2):
        next(a)
      for _ in range(6):
        next(b)
      state_a, state_b = a.get_state(), b.get_state()
      ocp.save_checkpointables(str(path), {"iter": GrainCheckpointable([(a, 0, 2), (b, 1, 2)])})
      self.assertTrue((path / "iter" / "process_0-of-2.json").exists())
      self.assertTrue((path / "iter" / "process_1-of-2.json").exists())
      ra, rb = _std_iter(), _std_iter()
      ocp.load_checkpointables(
          str(path),
          {"iter": GrainCheckpointable([ra, rb], restore_process_index=[0, 1], restore_process_count=2)},
      )
      self.assertEqual(ra.get_state(), state_a)
      self.assertEqual(rb.get_state(), state_b)

  def test_scale_up_single_with_explicit_count(self):
    with tempfile.TemporaryDirectory() as d:
      path = pathlib.Path(d) / "ckpt"
      it = _std_iter()
      for _ in range(7):
        next(it)
      expected = it.get_state()
      ocp.save_checkpointables(str(path), {"iter": GrainCheckpointable([(it, 0, 1)])})
      restored = _std_iter()
      ocp.load_checkpointables(
          str(path), {"iter": GrainCheckpointable(restored, restore_process_index=0, restore_process_count=1)}
      )
      self.assertEqual(restored.get_state(), expected)

  def test_remote_saves_into_the_created_directory_in_the_blocking_phase(self):
    """The colocated hosts write into the directory Orbax creates (e.g. its temporary one), before `save` returns,
    so that the saved position matches the step. A restore reads from the directory it is given."""
    events = []
    wrapper = _FakeRemote(events)
    created = pathlib.Path("/ckpt/7.orbax-checkpoint-tmp/iter")

    async def save():
      background = await GrainCheckpointable(wrapper).save(_FakeDirectory(created, events))
      events.append("returned")
      await background

    asyncio.run(save())
    asyncio.run(_drive(GrainCheckpointable(wrapper).load(pathlib.Path("/other_ckpt/9/iter"))))

    self.assertEqual(events, ["created", "saved", "returned"])
    self.assertEqual(wrapper.saved_directory, created)
    self.assertEqual(wrapper.restored_directory, pathlib.Path("/other_ckpt/9/iter"))

  def test_elastic_remote_position_is_written_by_the_controller_in_the_background(self):
    """Like ElasticIterator: the position is taken in the blocking phase and written once the directory exists."""
    with tempfile.TemporaryDirectory() as d:
      created = pathlib.Path(d)
      wrapper = _FakeRemote(elastic=True, state={"global_next_index": 42})

      async def save():
        background = await GrainCheckpointable(wrapper).save(_FakeDirectory(created, wrapper.events))
        self.assertEqual(wrapper.events, [])  # Neither created nor written before `save` returns.
        wrapper.state = {"global_next_index": 50}  # Training goes on; the checkpoint keeps the position of its step.
        await background

      asyncio.run(save())

      self.assertEqual(wrapper.events, ["created"])  # The colocated hosts don't write.
      self.assertEqual(json.loads((created / "process_0.json").read_text()), {"global_next_index": 42})

      restored = _FakeRemote(elastic=True, state={"global_next_index": 0})
      asyncio.run(_drive(GrainCheckpointable(restored).load(created)))
      self.assertEqual(restored.state, {"global_next_index": 42})
      self.assertIsNone(restored.restored_directory)


# pylint: disable=protected-access
class TestGrainUtilityFactories(unittest.TestCase):
  """Tests for the high-level factories for_save and for_restore."""

  def test_for_save_remote(self):
    wrapper = _FakeRemote()
    c = grain_utility.for_save(wrapper, 1)
    self.assertIs(c._item, wrapper)

  def test_for_save_elastic(self):
    it = _elastic_iter()
    # Mock data_iterator to have .local_iterator
    mock_iter = mock.MagicMock()
    mock_iter.local_iterator = it
    c = grain_utility.for_save(mock_iter, 1)
    self.assertIs(c._item, it)

  def test_for_save_standard(self):
    it = _std_iter()
    c = grain_utility.for_save(it, 1)
    self.assertIs(c._item, it)

  def test_for_save_scaled_list(self):
    a, b = _std_iter(), _std_iter()
    c = grain_utility.for_save([a, b], 1)
    self.assertIsInstance(c._item, list)
    self.assertEqual(len(c._item), 2)
    # specs: (item, index, total)
    self.assertIs(c._item[0][0], a)
    self.assertEqual(c._item[0][1], 0)
    self.assertEqual(c._item[0][2], 2)

  def test_for_restore_remote(self):
    wrapper = _FakeRemote()
    c = grain_utility.for_restore(None, 7, wrapper, 1)
    self.assertIs(c._item, wrapper)

  def test_for_restore_elastic(self):
    it = _elastic_iter()
    mock_iter = mock.MagicMock()
    mock_iter.local_iterator = it
    c = grain_utility.for_restore(None, 0, mock_iter, 1)
    self.assertIs(c._item, it)


_NUM_SHARDS = 6  # Virtual data shards of each component: 4 hosts hold 2, 2, 1 and 1 of them.
_OFFSETS = {"a": 0, "b": 100_000}


def _virtual_shards(name, host_count, size, num_shards=_NUM_SHARDS):
  """Component `name` in virtual shards as `get_datasets` builds it: shard `k` holds `offset + k + i * num_shards`."""
  dataset = grain.MapDataset.range(_OFFSETS[name], _OFFSETS[name] + size)
  return grain_data_processing._make_elastic_virtual_shards(dataset, num_shards, host_count, 0, 1)


def _mixture(host_count, weights=None, num_shards=_NUM_SHARDS):
  weights = weights or {"a": 1.0, "b": 1.0}
  return grain.IterDataset.mix({n: _virtual_shards(n, host_count, 6000, num_shards) for n in weights}, weights=weights)


def _colocated_get_ds_fn(dataloading_host_index, dataloading_host_count):
  del dataloading_host_index
  return _mixture(dataloading_host_count)


def _elastic_preprocessing_fn(global_batch):
  """Builds a data-loading host's `ElasticIterator` as `make_grain_train_iterator` does, without preprocessing."""
  config = SimpleNamespace(
      global_batch_size_to_load=global_batch,
      logical_global_batch_size_to_load=None,
      grain_num_threads=0,
      grain_prefetch_buffer_size=1,
      packing=False,
  )
  return functools.partial(
      grain_data_processing._make_elastic_iterator, config=config, preprocessing_fn=lambda dataset: dataset
  )


def _train_steps(iterators, steps):
  """Every host takes one batch per step, as in training."""
  return [int(x) for _ in range(steps) for it in iterators for x in np.asarray(next(it))]


class ShardStateCheckpointTest(parameterized.TestCase):
  """grain's `ElasticIterator` over an IterDataset, checkpointed per data shard and restored with another host count."""

  def _hosts(self, dataset, host_count, global_batch=12):
    preprocessing_fn = _elastic_preprocessing_fn(global_batch)
    hosts = [preprocessing_fn(dataset=dataset, shard_index=h, shard_count=host_count) for h in range(host_count)]
    self.addCleanup(lambda: [it.close() for it in hosts])
    return hosts

  def _save(self, iterators, path):
    """Saves every host's iterator. The batches read while the files are written in the background are not saved."""

    async def save():
      backgrounds = [await GrainCheckpointable(it).save(_FakeDirectory(path, [])) for it in iterators]
      self.assertEqual(os.listdir(path), [])
      _train_steps(iterators, 1)
      for background in backgrounds:
        await background

    asyncio.run(save())

  @staticmethod
  def _load(iterators, path):
    for it in iterators:
      asyncio.run(_drive(GrainCheckpointable(it).load(path)))

  def _assert_shards_read_in_order(self, elements):
    """Each data shard is read in order with nothing lost or repeated, so every restore resumed at its save."""
    self.assertLen(set(elements), len(elements))
    by_shard = {}
    for x in elements:
      offset = _OFFSETS["b" if x >= _OFFSETS["b"] else "a"]
      by_shard.setdefault((offset, (x - offset) % _NUM_SHARDS), []).append((x - offset) // _NUM_SHARDS)
    for shard, positions in by_shard.items():
      self.assertEqual(positions, list(range(len(positions))), shard)

  @parameterized.named_parameters(
      ("scale_down_4_to_3", 4, 3, None),
      ("scale_up_3_to_4_with_new_weights", 3, 4, {"a": 3.0, "b": 1.0}),
  )
  def test_restore_with_another_host_count(self, save_hosts, restore_hosts, new_weights):
    with tempfile.TemporaryDirectory() as d:
      before = self._hosts(_mixture(save_hosts), save_hosts)
      elements = _train_steps(before, 5)
      self._save(before, d)
      self.assertEqual(sorted(os.listdir(d)), [f"shard_state_{k}.json" for k in range(_NUM_SHARDS)])
      after = self._hosts(_mixture(restore_hosts, new_weights), restore_hosts)
      self._load(after, d)
      resumed = _train_steps(after, 8)

    self._assert_shards_read_in_order(elements + resumed)
    if new_weights:
      self.assertAlmostEqual(sum(x < _OFFSETS["b"] for x in resumed) / len(resumed), 0.75, delta=0.05)

  def test_finite_epoch_reads_every_element_once(self):
    with tempfile.TemporaryDirectory() as d:
      before = self._hosts(_virtual_shards("a", 3, 60), 3, global_batch=6)
      elements = _train_steps(before, 4)
      self._save(before, d)
      after = self._hosts(_virtual_shards("a", 2, 60), 2, global_batch=6)
      self._load(after, d)
      elements += [int(x) for it in after for batch in it for x in batch]

    self.assertCountEqual(elements, range(60))

  def test_restore_rejects_another_number_of_shards_or_missing_shards(self):
    """E.g. an auto-computed `grain_elastic_num_shards` that changed with the host count."""
    with tempfile.TemporaryDirectory() as d:
      self._save(self._hosts(_mixture(2), 2), d)
      with self.assertRaisesRegex(ValueError, r"reads data shards \[0, 2\]\. The number of virtual data shards"):
        self._load(self._hosts(_mixture(2, num_shards=4), 2), d)
      os.remove(os.path.join(d, "shard_state_3.json"))
      with self.assertRaisesRegex(ValueError, r"holds the states of data shards \[0, 1, 2, 4, 5\]"):
        self._load(self._hosts(_mixture(3), 3), d)

  def test_colocated_hosts_save_and_restore_with_another_host_count(self):
    """One colocated host saves through the controller and four restore; then the four save and one restores."""
    self.enter_context(mock.patch.object(colocated_python, "colocated_python_class", lambda cls: cls))
    self.enter_context(mock.patch.object(colocated_python, "colocated_cpu_devices", lambda devices: devices))
    # Colocated hosts are separate processes; in this one, a new RemoteIterator would close the others.
    self.enter_context(mock.patch.object(multihost_dataloading, "cleanup_all_iterators", lambda: None))
    preprocessing_fn = _elastic_preprocessing_fn(12)

    def wrapper():
      mesh = Mesh(np.array(jax.devices()[:1]), ("data",))
      remote = multihost_dataloading.RemoteIteratorWrapper(
          _colocated_get_ds_fn, preprocessing_fn, mesh, (12,), elastic=True, per_shard_state=True
      )
      self.addCleanup(remote.close)
      return remote

    def colocated_hosts(host_count):
      devices = [mock.Mock(process_index=p) for p in range(host_count)]
      hosts = []
      for device in devices:
        host = multihost_dataloading.RemoteIterator(
            _colocated_get_ds_fn, preprocessing_fn, (12,), "", elastic=True, per_shard_state=True
        )
        host.build(mock.Mock(sharding=mock.Mock(device_set=set(devices), addressable_devices={device})))
        self.addCleanup(host.close)
        hosts.append(host)
      return hosts

    with tempfile.TemporaryDirectory() as d:
      first, second = os.path.join(d, "1"), os.path.join(d, "2")
      os.mkdir(first)
      os.mkdir(second)
      saver = wrapper()
      elements = _train_steps([saver], 2)
      self._save([saver], first)
      hosts = colocated_hosts(4)
      for host in hosts:
        host.restore_state(saver._encode_directory(first))
      elements += _train_steps([host.iterator for host in hosts], 3)
      for host in hosts:
        host.snapshot_shard_states(None)
      _train_steps([host.iterator for host in hosts], 1)  # Read while the files are written: not saved.
      for host in hosts:
        host.write_shard_states(saver._encode_directory(second))
      restorer = wrapper()
      self._load([restorer], second)
      elements += _train_steps([restorer], 2)

    self._assert_shards_read_in_order(elements)


# pylint: enable=protected-access


class _MultiHostLike:
  """Holds a dataloader the way `MultiHostDataLoadIterator` does: `local_iterator = iter(dataloader)`.

  With OSS grain 0.2.x, `iter()` of a plain `ElasticIterator` is its internal `_default_iterator` (not an
  `ElasticIterator`), while `_PaddedElasticIterator` returns itself.
  """

  def __init__(self, dataloader):
    self.dataloader = dataloader
    self.local_iterator = iter(dataloader)


_ROWS = grain.MapDataset.range(100).map(lambda x: x + 1000)  # no real row equals a zero padding row
_SHARD = grain.sharding.ShardOptions(shard_index=0, shard_count=1)


def _unpadded(batch=4):
  return _MultiHostLike(ElasticIterator(_ROWS, global_batch_size=batch, shard_options=_SHARD))


def _padded(logical=4, physical=6):
  return _MultiHostLike(
      grain_data_processing._PaddedElasticIterator(  # pylint: disable=protected-access
          _ROWS, logical_batch_size=logical, physical_batch_size=physical, shard_options=_SHARD
      )
  )


class TestElasticResizeIteratorCheckpoint(unittest.TestCase):
  """A replica resize that adds or removes padding restores the data position written before it."""

  def _save(self, path, data_iterator):
    ocp.save_checkpointables(str(path), {"iter": grain_utility.for_save(data_iterator, 1)})

  def _restore(self, path, data_iterator):
    manager = mock.MagicMock()
    manager.directory = path.parent
    target = grain_utility.for_restore(manager, int(path.name), data_iterator, 1)
    ocp.load_checkpointables(str(path), {"iter": target})

  def test_unpadded_elastic_iterator_is_checkpointed_through_its_dataloader(self):
    data_iterator = _unpadded()
    # Grain 0.2.17 and 0.2.18: `iter(ElasticIterator)` is an inner iterator, not the `ElasticIterator`.
    data_iterator.local_iterator = object()
    # pylint: disable-next=protected-access
    self.assertIs(grain_utility.for_save(data_iterator, 1)._item, data_iterator.dataloader)
    # pylint: disable-next=protected-access
    self.assertIs(grain_utility.for_restore(None, 0, data_iterator, 1)._item, data_iterator.dataloader)

  def test_unpadded_and_padded_write_the_same_shared_file(self):
    with tempfile.TemporaryDirectory() as d:
      for name, data_iterator in (("unpadded", _unpadded()), ("padded", _padded())):
        path = pathlib.Path(d) / name / "0"
        self._save(path, data_iterator)
        self.assertEqual(sorted(p.name for p in (path / "iter").iterdir()), ["process_0.json"])

  def test_scale_down_then_up_continues_with_the_next_real_rows(self):
    with tempfile.TemporaryDirectory() as d:
      root = pathlib.Path(d)
      full = _unpadded()  # e.g. 3 slices: logical batch == physical batch
      seen = [next(full.local_iterator) for _ in range(2)]
      np.testing.assert_array_equal(np.concatenate(seen), np.arange(1000, 1008))
      self._save(root / "2", full)

      degraded = _padded()  # 2 slices: 4 real rows padded to 6
      self._restore(root / "2", degraded)
      batch = next(degraded.local_iterator)
      np.testing.assert_array_equal(batch[:4], np.arange(1008, 1012))
      np.testing.assert_array_equal(batch[4:], np.zeros(2))
      self._save(root / "3", degraded)  # the checkpoint taken before scaling back up

      restored = _unpadded()
      self._restore(root / "3", restored)
      np.testing.assert_array_equal(next(restored.local_iterator), np.arange(1012, 1016))

  def test_rewind_from_padded_to_an_unpadded_checkpoint(self):
    with tempfile.TemporaryDirectory() as d:
      root = pathlib.Path(d)
      degraded = _padded()
      for _ in range(3):
        next(degraded.local_iterator)
      self._save(root / "3", degraded)
      full = _unpadded()
      self._restore(root / "3", full)
      np.testing.assert_array_equal(next(full.local_iterator), np.arange(1012, 1016))

  def test_restores_a_legacy_per_process_checkpoint_of_an_unpadded_elastic_iterator(self):
    with tempfile.TemporaryDirectory() as d:
      path = pathlib.Path(d) / "5"
      (path / "iter").mkdir(parents=True)
      # Written before the fix, by the per-process path. The position is global, so the padded iterator can use it.
      (path / "iter" / "process_0-of-1.json").write_text(json.dumps({"global_next_index": 8}))
      for data_iterator in (_unpadded(), _padded()):
        target = grain_utility.for_restore(None, 5, data_iterator, 1)
        asyncio.run(_load(target, path / "iter"))
        np.testing.assert_array_equal(next(data_iterator.local_iterator)[:4], np.arange(1008, 1012))

  def test_missing_state_still_raises(self):
    with tempfile.TemporaryDirectory() as d:
      empty = pathlib.Path(d)
      target = grain_utility.for_restore(None, 0, _unpadded(), 1)
      with self.assertRaisesRegex(ValueError, "does not exist"):
        asyncio.run(_load(target, empty))


async def _load(checkpointable, directory):
  pending = await checkpointable.load(directory)
  if pending is not None:
    await pending


if __name__ == "__main__":
  unittest.main()
