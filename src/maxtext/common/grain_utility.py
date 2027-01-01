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

"""Grain utility functions for checkpointing."""

import asyncio
import json
from typing import Any

import grain
from grain import experimental as grain_experimental
from grain import python
import jax
from maxtext.input_pipeline import multihost_dataloading
import orbax.checkpoint as ocp_v0
from orbax.checkpoint import v1 as ocp

PyGrainCheckpointHandler = python.PyGrainCheckpointHandler
Composite = ocp_v0.args.Composite
RemoteIteratorWrapper = multihost_dataloading.RemoteIteratorWrapper

ElasticIterator = grain_experimental.ElasticIterator
_PROCESS_0_FILENAME = "process_0.json"


def _process_filename(process_index: int, process_count: int) -> str:
  return f"process_{process_index}-of-{process_count}.json"


def _state_to_text(iterator) -> str:
  """Serializes an iterator's state (grain DatasetIterator -> json, else bytes)."""
  if isinstance(iterator, grain.DatasetIterator):
    return json.dumps(iterator.get_state(), indent=4)
  return iterator.get_state().decode()


def _set_state_from_text(iterator, text: str) -> None:
  """Inverse of :func:`_state_to_text`."""
  if isinstance(iterator, grain.DatasetIterator):
    iterator.set_state(json.loads(text))
  else:
    iterator.set_state(text.encode())


async def no_op():
  return None


def _elastic_iterator_of(data_iterator: Any) -> Any:
  """Returns the grain `ElasticIterator` that a `MultiHostDataLoadIterator` reads from, or None.

  `MultiHostDataLoadIterator.local_iterator` is `iter(dataloader)`. MaxText's `_PaddedElasticIterator` returns itself
  there, but OSS grain 0.2.x's plain `ElasticIterator` returns its internal `_default_iterator`, which is not an
  `ElasticIterator`. Checking only `local_iterator` therefore saved an unpadded `ElasticIterator` through the
  per-process path (`process_0-of-1.json`) and a padded one as the shared `process_0.json`, so a replica resize that
  adds or removes padding (e.g. `elastic_global_batch_size_mode="constant_grad_accum"` going from 3 to 2 slices) could
  not restore the checkpoint written before it. The `ElasticIterator` (the `dataloader`) delegates `get_state` and
  `set_state` to that same cached `_default_iterator`, so it is the right object to checkpoint in both cases.
  """
  if isinstance(data_iterator, list):
    return None
  for candidate in (getattr(data_iterator, "local_iterator", None), getattr(data_iterator, "dataloader", None)):
    if isinstance(candidate, ElasticIterator):
      return candidate
  return None


def has_per_shard_state(iterator: Any) -> bool:
  """Whether `iterator` is grain's `ElasticIterator` over an IterDataset (packing or a dataset mixture).

  Its checkpoint is one state per virtual data shard (`get_shard_states`), which restores with any number of
  data-loading hosts, rather than the single global position of an `ElasticIterator` over a MapDataset.
  """
  # Grain exports ElasticIterator (not ElasticIterDatasetIterator); of its two base iterators, only the IterDataset
  # one has `get_shard_states`.
  return isinstance(iterator, ElasticIterator) and hasattr(
      type(getattr(iterator, "base_iterator", None)), "get_shard_states"
  )


async def _write_in_background(directory, write_fn) -> None:
  """Runs `write_fn(path)` in a thread once Orbax has created the checkpoint `directory`."""
  await asyncio.to_thread(write_fn, await directory.await_creation())


class GrainCheckpointable(ocp.StatefulCheckpointable):
  """Orbax v1 `StatefulCheckpointable` for MaxText grain data iterators.

  This is the v1 port of the `GrainCheckpointHandler`: a single object that
  dispatches on the held item, kept here (rather than in grain) only for the
  cases grain itself does not cover. The case-dispatch lives in this class —
  callers just wrap the item — matching the original handler.

  `save` snapshots iterator state synchronously and returns a coroutine that
  does the file IO in the background (the Orbax two-phase contract); `load`
  returns a coroutine that reads and re-applies the state.

  Cases:
    * **standard** grain iterator -> delegate to grain's own
      `StatefulCheckpointable` (`process_{index}-of-{count}.json`). This
      functionality is folded into grain.
    * **ElasticIterator** over a MapDataset -> one shared `process_0.json` (state is a single
      global scalar; the fixed name survives a change in `jax.process_count()`).
      Lift target: grain, which owns ``ElasticIterator``.
    * **ElasticIterator** over an IterDataset (packing, mixtures) -> grain's elastic
      layout: each process writes one `shard_state_<k>.json` per data shard it holds,
      and on restore reads those of the shards it holds under the new process count.
    * **list** of `(iterator, process_index, process_count)` -> explicit
      per-file write/read when the file names are not the per-process ones: a
      host-count change (`expansion_factor_real_data`), or processes that load
      no real data (see `for_save`). The index/count arithmetic is computed by
      the caller.
    * **RemoteIteratorWrapper** (Pathways colocated-python) -> if elastic, like
      **ElasticIterator**, with the colocated hosts writing and reading the shard states
      when `per_shard_state`. Otherwise each colocated host writes and reads its
      own `process_{index}-of-{count}.json` in the directory Orbax passes.
  """

  def __init__(self, item, *, restore_process_index=None, restore_process_count=None):
    """Initializes a GrainCheckpointable.

    Args:
      item: a grain iterator, a grain `ElasticIterator`, a
        `RemoteIteratorWrapper`, or a list of `(iterator, process_index,
        process_count)` (scaled save).
      restore_process_index: restore-only; an int (scale-up) or list of ints
        (scale-down, paired with the items in `item`). `None` uses the
        current process index.
      restore_process_count: restore-only; the stored host count for the file name.
        `None` uses the current process count (the standard, grain-native
        path).
    """
    self._item = item
    self._restore_process_index = restore_process_index
    self._restore_process_count = restore_process_count

  async def save(self, directory):
    """Snapshots the wrapped iterator's state and returns a coroutine that writes it to ``directory``."""
    item = self._item

    # A non-elastic RemoteIteratorWrapper keeps one state file per colocated host. The hosts write it now, at the step
    # being saved, into the directory Orbax creates (`await_creation` creates it if Orbax hasn't yet).
    if isinstance(item, RemoteIteratorWrapper) and not item.elastic:
      item.save_state(await directory.await_creation())
      return no_op()

    # ElasticIterator over an IterDataset: the states of the data shards are taken now and written in the background.
    if isinstance(item, RemoteIteratorWrapper) and item.per_shard_state:
      item.snapshot_shard_states()  # On the colocated hosts, which also write them.
      return _write_in_background(directory, item.write_shard_states)
    if has_per_shard_state(item):
      shard_texts = multihost_dataloading.shard_states_to_text(item)
      return _write_in_background(
          directory, lambda path: multihost_dataloading.write_shard_state_files(path, shard_texts)
      )

    # ElasticIterator state over a MapDataset is a single global scalar shared by all shards,
    # so we write one fixed `process_0.json` from process 0 only. This file
    # layout survives changes in `jax.process_count()`. The elastic
    # RemoteIteratorWrapper reports the same global position.
    if isinstance(item, (ElasticIterator, RemoteIteratorWrapper)):
      state = item.get_state()  # snapshot in the blocking phase

      async def _write_elastic():
        path = await directory.await_creation()
        if jax.process_index() == 0:  # one shared file written by process 0
          await asyncio.to_thread(
              (path / _PROCESS_0_FILENAME).write_text,
              json.dumps(state, indent=4),
          )

      return _write_elastic()

    if isinstance(item, list):
      snapshots = [(_state_to_text(it), idx, count) for it, idx, count in item]

      async def _write_list():
        path = await directory.await_creation()
        for text, idx, count in snapshots:
          await asyncio.to_thread((path / _process_filename(idx, count)).write_text, text)

      return _write_list()

    if hasattr(item, "save"):
      # Standard: delegate to grain's own StatefulCheckpointable.
      return await item.save(directory)

    # Custom fallback for iterators without .save()
    state_text = _state_to_text(item)

    async def _write_single_fallback():
      path = await directory.await_creation()
      filename = path / _process_filename(jax.process_index(), jax.process_count())
      await asyncio.to_thread(filename.write_text, state_text)

    return _write_single_fallback()

  async def load(self, directory):
    """Restores the wrapped iterator's state from ``directory`` (or returns a coroutine that does)."""
    item = self._item

    # A non-elastic or per-shard RemoteIteratorWrapper: each colocated host reads its own state files.
    if isinstance(item, RemoteIteratorWrapper) and (not item.elastic or item.per_shard_state):
      item.restore_state(directory)
      return no_op()

    if has_per_shard_state(item):
      return asyncio.to_thread(multihost_dataloading.restore_shard_states, directory, item)

    # McJax and Pathways through controller cases
    # ElasticIterator (or the elastic RemoteIteratorWrapper): every process reads the same shared `process_0.json`.
    if isinstance(item, (ElasticIterator, RemoteIteratorWrapper)):

      async def _read_elastic():
        filename = directory / _PROCESS_0_FILENAME
        if not await asyncio.to_thread(filename.exists) and isinstance(item, ElasticIterator):
          # Checkpoints written before `_elastic_iterator_of` saved an unpadded `ElasticIterator` per process
          # (`process_{index}-of-{count}.json`). Every shard of an `ElasticIterator` stores the same global position,
          # so any of those files restores it.
          legacy = await asyncio.to_thread(lambda: sorted(directory.glob("process_*-of-*.json")))
          if legacy:
            filename = legacy[0]
        if not await asyncio.to_thread(filename.exists):
          raise ValueError(f"File {filename} does not exist.")
        item.set_state(json.loads(await asyncio.to_thread(filename.read_text)))

      return _read_elastic()

    if isinstance(item, list):
      # Scale-down: each held iterator reads its own stored shard file.
      specs = list(zip(item, self._restore_process_index))  # pyrefly: ignore[bad-argument-type]

      async def _read_list():
        for iterator, idx in specs:
          filename = directory / _process_filename(idx, self._restore_process_count)  # pyrefly: ignore[bad-argument-type]
          if not await asyncio.to_thread(filename.exists):
            raise ValueError(f"File {filename} does not exist.")
          _set_state_from_text(iterator, await asyncio.to_thread(filename.read_text))

      return _read_list()

    if self._restore_process_count is not None:
      # Single iterator with an explicit stored host count (scale-up).
      index = self._restore_process_index if self._restore_process_index is not None else jax.process_index()

      async def _read_single():
        filename = directory / _process_filename(index, self._restore_process_count)
        if not await asyncio.to_thread(filename.exists):
          raise ValueError(f"File {filename} does not exist.")
        _set_state_from_text(item, await asyncio.to_thread(filename.read_text))

      return _read_single()

    if hasattr(item, "load"):
      # Standard: delegate to grain's own StatefulCheckpointable.
      return await item.load(directory)

    # Custom fallback for iterators without .load()
    async def _read_single_fallback():
      filename = directory / _process_filename(jax.process_index(), jax.process_count())
      if not await asyncio.to_thread(filename.exists):
        raise ValueError(f"File {filename} does not exist.")
      _set_state_from_text(item, await asyncio.to_thread(filename.read_text))

    return _read_single_fallback()


def _local_iterator(data_iterator: Any) -> Any:
  return data_iterator.local_iterator if hasattr(data_iterator, "local_iterator") else data_iterator


def _checkpoint_shard(data_iterator: Any) -> tuple[int, int] | None:
  """Returns `(index, count)` of the state file of a MaxText data iterator, or None if it does not set one.

  See `MultiHostDataLoadIterator.checkpoint_shard`.
  """
  shard = getattr(data_iterator, "checkpoint_shard", None)
  if isinstance(shard, (tuple, list)) and len(shard) == 2:
    return int(shard[0]), int(shard[1])
  return None


def _check_one_shard_count(shards: list[tuple[int, int]]) -> int:
  """Returns the shard count shared by the data iterators of this process."""
  count = shards[0][1]
  if any(c != count for _, c in shards):
    raise ValueError(f"The data iterators of one process must have the same checkpoint shard count, got {shards}.")
  return count


def _per_process_shards(num_iterators: int, expansion_factor_real_data: float) -> list[tuple[Any, Any]]:
  """Returns the `(index, count)` file names of this process's iterators, numbered by JAX process.

  These are the names of iterators without a `checkpoint_shard`, and the names that all iterators had before
  `checkpoint_shard` (read back by `for_restore` for older checkpoints).
  """
  process_count_total = jax.process_count() * num_iterators
  if expansion_factor_real_data > 1:
    process_count_total = process_count_total // expansion_factor_real_data
  return [(jax.process_index() + i * jax.process_count(), process_count_total) for i in range(num_iterators)]


def for_save(data_iterator: Any, expansion_factor_real_data: float) -> GrainCheckpointable:
  """Builds the v1 ``GrainCheckpointable`` for saving the grain iterator.

  An iterator with a `checkpoint_shard` `(index, count)` writes `process_{index}-of-{count}.json`, numbered among
  the iterators of all processes that load real data, so a checkpoint has one file per such iterator also when
  some processes load no real data (`PlaceHolderDataIterator`, which saves no state). When every process loads
  real data into one iterator, this is the per-process name that grain writes itself.
  """
  if isinstance(data_iterator, RemoteIteratorWrapper):
    return GrainCheckpointable(data_iterator)

  if (elastic_iterator := _elastic_iterator_of(data_iterator)) is not None:
    return GrainCheckpointable(elastic_iterator)

  iterators = data_iterator if isinstance(data_iterator, list) else [data_iterator]
  shards = [_checkpoint_shard(di) for di in iterators]
  if not shards or None in shards:
    shards = _per_process_shards(len(iterators), expansion_factor_real_data)
  else:
    _check_one_shard_count(shards)

  if len(iterators) == 1 and shards[0] == (jax.process_index(), jax.process_count()):
    return GrainCheckpointable(_local_iterator(iterators[0]))

  specs = [(_local_iterator(di), index, count) for di, (index, count) in zip(iterators, shards)]
  return GrainCheckpointable(specs)


def for_restore(
    checkpoint_manager: Any,
    step: int | None,
    data_iterator: Any,
    expansion_factor_real_data: float,
    directory: Any = None,
) -> GrainCheckpointable:
  """Builds the v1 ``GrainCheckpointable`` for restoring the grain iterator.

  Reads the `iter` directory of `step` in `checkpoint_manager`, or `directory` when it is given.
  """
  if isinstance(data_iterator, RemoteIteratorWrapper):
    return GrainCheckpointable(data_iterator)

  if (elastic_iterator := _elastic_iterator_of(data_iterator)) is not None:
    return GrainCheckpointable(elastic_iterator)

  if directory is None:
    directory = checkpoint_manager.directory / str(step) / "iter"
  stored_files = {p.name for p in directory.glob("process_*-of-*.json")}
  iterators = data_iterator if isinstance(data_iterator, list) else [data_iterator]
  shards = [_checkpoint_shard(di) for di in iterators]
  if shards and None not in shards:
    return _for_restore_shards(directory, stored_files, iterators, shards, expansion_factor_real_data)

  process_count_jax = jax.process_count()
  process_count_stored = len(stored_files)

  if process_count_stored > process_count_jax:
    assert isinstance(data_iterator, list), (
        f"{process_count_stored} processes found in Grain checkpoint directory {directory}, but only "
        f"{process_count_jax} jax processes in this run, please set expansion_factor_real_data accordingly."
    )
    scaling_factor = len(data_iterator)
    expected = process_count_stored / process_count_jax
    assert scaling_factor == expected, (
        f"Found {process_count_stored} processes in checkpoint and {process_count_jax} JAX processes, "
        f"implying a scaling factor of {expected}, but the data_iterator list has {scaling_factor} items."
    )
    local_iterators = [x.local_iterator if hasattr(x, "local_iterator") else x for x in data_iterator]
    restore_process_index = [jax.process_index() + i * process_count_jax for i in range(scaling_factor)]
    return GrainCheckpointable(
        local_iterators, restore_process_index=restore_process_index, restore_process_count=process_count_stored
    )

  if process_count_stored == process_count_jax:
    assert not isinstance(data_iterator, list), (
        f"{process_count_stored} processes found in Grain checkpoint directory {directory}, matching the number of "
        "jax processes, please do not set expansion_factor_real_data."
    )
    return GrainCheckpointable(
        data_iterator.local_iterator if hasattr(data_iterator, "local_iterator") else data_iterator
    )

  if expansion_factor_real_data > 1 and process_count_stored == process_count_jax // expansion_factor_real_data:
    assert not isinstance(
        data_iterator, list
    ), "when expansion_factor_real_data > 1, the data iterator should not be a list."
    return GrainCheckpointable(
        data_iterator.local_iterator if hasattr(data_iterator, "local_iterator") else data_iterator,
        restore_process_index=jax.process_index(),
        restore_process_count=process_count_stored,
    )

  raise ValueError(
      f"Error restoring Grain checkpoint in {directory}: "
      f"The number of stored checkpoint files ({process_count_stored}) "
      f"is incompatible with the number of JAX processes ({process_count_jax}). "
      "If you are resuming training with a different number of chips, see instructions in "
      "https://github.com/AI-Hypercomputer/maxtext/blob/main/docs/guides/data_input_pipeline/"
      "data_input_grain.md#using-grain"
  )


def _for_restore_shards(
    directory: Any,
    stored_files: set[str],
    iterators: list[Any],
    shards: list[tuple[int, int]],
    expansion_factor_real_data: float,
) -> GrainCheckpointable:
  """`for_restore` for iterators with a `checkpoint_shard` (see `for_save`).

  Reads `process_{index}-of-{count}.json` when the checkpoint holds exactly the `count` files that `for_save` writes
  for the iterators that load real data in this run. Otherwise, when the checkpoint holds `count` files with the
  names numbered by JAX process that `for_save` wrote before `checkpoint_shard` (for example a run in which some
  processes load no real data), reads this process's files among those.
  """
  count = _check_one_shard_count(shards)
  local_iterators = [_local_iterator(di) for di in iterators]

  if stored_files == {_process_filename(i, count) for i in range(count)}:
    if len(iterators) == 1:
      if shards[0] == (jax.process_index(), jax.process_count()):
        return GrainCheckpointable(local_iterators[0])  # The per-process file name grain reads itself.
      return GrainCheckpointable(local_iterators[0], restore_process_index=shards[0][0], restore_process_count=count)
    return GrainCheckpointable(
        local_iterators, restore_process_index=[index for index, _ in shards], restore_process_count=count
    )

  legacy = _per_process_shards(len(iterators), expansion_factor_real_data)
  legacy_count = legacy[0][1]
  if (
      len(stored_files) == count
      and all(name.endswith(f"-of-{legacy_count}.json") for name in stored_files)
      and all(_process_filename(index, legacy_count) in stored_files for index, _ in legacy)
  ):
    if len(iterators) == 1:
      return GrainCheckpointable(
          local_iterators[0], restore_process_index=legacy[0][0], restore_process_count=legacy_count
      )
    return GrainCheckpointable(
        local_iterators, restore_process_index=[index for index, _ in legacy], restore_process_count=legacy_count
    )

  expected = sorted(_process_filename(index, c) for index, c in shards)
  found = sorted(stored_files)
  if len(found) > 8:
    found = found[:8] + [f"... ({len(stored_files)} total)"]
  if len(stored_files) != count:
    detail = (
        f"The number of stored checkpoint files ({len(stored_files)}) "
        f"is incompatible with the number of Grain iterators that load real data ({count}); "
        f"this process expects {expected}, found {found}."
    )
  else:
    detail = (
        f"Stored checkpoint files {found} do not match the expected layout for {count} "
        f"Grain iterators that load real data; this process expects {expected}."
    )
  raise ValueError(
      f"Error restoring Grain checkpoint in {directory}: "
      f"{detail} "
      "If you are resuming training with a different number of chips, set expansion_factor_real_data "
      "accordingly, see instructions in "
      "https://github.com/AI-Hypercomputer/maxtext/blob/main/docs/guides/data_input_pipeline/"
      "data_input_grain.md#using-grain"
  )
