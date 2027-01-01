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

# pylint: disable=unused-import, broad-exception-caught, protected-access, import-outside-toplevel
"""SPMD Multihost Dataloading Utilities.

Adapted from Sholto's:
https://github.com/sholtodouglas/multihost_dataloading
"""
from functools import partial
from typing import Union, Sequence
from collections.abc import Iterator, Iterable
from concurrent import futures
import gc
import time
import json
import weakref
import os
import signal
import sys

from etils import epath

try:
  import tensorflow as tf

  _TF_RETRYABLE_ERRORS = (tf.errors.FailedPreconditionError,)
except ImportError:
  tf = None  # type: ignore[assignment]
  _TF_RETRYABLE_ERRORS = ()

import numpy as np

import jax
import jax.tree_util as jtu
from jax.sharding import PartitionSpec
from jax.sharding import NamedSharding
from jax.sharding import Mesh
from jax.experimental import colocated_python
import jax.numpy as jnp

from maxtext.utils import max_logging

_GLOBAL_REMOTE_ITERATORS = weakref.WeakSet()
_GLOBAL_MULTIHOST_ITERATORS = weakref.WeakSet()


def _close_iterator(it):
  """Safely closes an iterator or dataloader, handling nested Grain/TF iterators."""
  if it is None:
    return
  if hasattr(it, "close") and callable(it.close):
    try:
      it.close()
    except Exception as e:
      max_logging.log(f"CLEANUP: error closing iterator: {e}")
  elif hasattr(it, "_iterator") and hasattr(it._iterator, "close") and callable(it._iterator.close):
    try:
      it._iterator.close()
    except Exception as e:
      max_logging.log(f"CLEANUP: error closing underlying _iterator: {e}")


def _terminate_worker(w):
  try:
    if hasattr(w, "terminate") and callable(w.terminate):
      w.terminate()
      if hasattr(w, "join") and callable(w.join):
        w.join(timeout=0.2)
  except Exception:
    pass


def _terminate_iterator_workers(obj):
  """Terminates multiprocessing workers directly associated with an iterator or dataloader."""
  if obj is None:
    return
  candidates = [obj]
  for attr in ("_iterator", "_parent"):
    try:
      val = getattr(obj, attr, None)
      if val is not None:
        candidates.append(val)
    except Exception:
      pass
  try:
    parents = getattr(obj, "_parents", None)
    if parents and isinstance(parents, (list, tuple)):
      candidates.extend(p for p in parents if p is not None)
  except Exception:
    pass
  for c in candidates:
    workers = getattr(c, "_workers", None) or getattr(c, "workers", None)
    if workers and isinstance(workers, (list, tuple)):
      for w in workers:
        _terminate_worker(w)
    pool = getattr(c, "_pool", None)
    if pool and hasattr(pool, "terminate") and callable(pool.terminate):
      try:
        pool.terminate()
      except Exception:
        pass


def _cleanup_orphaned_multiprocessing_processes():
  """Cleans up multiprocessing spawn and resource tracker processes orphaned under PID 1."""
  current_pid = os.getpid()
  # If running as PID 1 in a container, direct children are healthy workers, not orphans.
  if current_pid == 1:
    return

  try:
    if not os.path.exists("/proc"):
      return

    orphan_pids = []
    for entry in os.listdir("/proc"):
      if not entry.isdigit():
        continue
      pid = int(entry)
      if pid in (current_pid, 1):
        continue
      try:
        with open(f"/proc/{pid}/cmdline", "rb") as f:
          cmd = f.read().decode("utf-8", errors="ignore")
        if "multiprocessing.spawn" not in cmd and "multiprocessing.resource_tracker" not in cmd:
          continue

        ppid = None
        with open(f"/proc/{pid}/status", "r", encoding="utf-8") as f:
          for line in f:
            if line.startswith("PPid:"):
              ppid = int(line.split()[1])
              break

        if ppid == 1:
          max_logging.log(f"CLEANUP: Terminating orphaned multiprocessing process {pid} (PPid=1)")
          try:
            os.kill(pid, signal.SIGTERM)
          except ProcessLookupError:
            continue
          except Exception as e:
            max_logging.log(f"CLEANUP: SIGTERM failed for {pid}: {e}")
          orphan_pids.append(pid)
      except (FileNotFoundError, ProcessLookupError, PermissionError):
        continue
      except Exception as e:
        max_logging.log(f"CLEANUP: Error checking PID {pid}: {e}")

    if not orphan_pids:
      return

    time.sleep(0.05)

    for pid in orphan_pids:
      try:
        os.kill(pid, signal.SIGKILL)
      except ProcessLookupError:
        pass
      except Exception as e:
        max_logging.log(f"CLEANUP: SIGKILL failed for {pid}: {e}")
  except Exception as e:
    max_logging.log(f"CLEANUP: Failed scanning /proc: {e}")


def _drain_grain_async_del_pool(timeout_s: float = 5.0):
  """Waits for in-flight Grain SharedMemoryArray async unlinks without closing the pool."""
  shm_cls = None
  for mod_name in ("grain._src.python.ipc.shared_memory_array", "grain.multiprocessing", "grain.python"):
    mod = sys.modules.get(mod_name)
    if mod is not None:
      shm_cls = getattr(mod, "SharedMemoryArray", None)
      if shm_cls is not None:
        break
  del_pool = getattr(shm_cls, "_del_thread_pool", None)
  if del_pool is None:
    return
  try:
    # Non-destructive bounded FIFO barrier: waits for queued shm.unlink() tasks while keeping
    # the pool alive for subsequent runs or elastic re-entry.
    del_pool.apply_async(lambda: None).get(timeout=timeout_s)
  except Exception as e:
    max_logging.log(f"CLEANUP: failed draining Grain SharedMemoryArray async del pool: {e}")


def close_iterators(iterators):
  """Closes only the given iterators (unwrapping lists/wrappers), then drains Grain async shm deletes."""
  seen: set[int] = set()

  def _close_one(obj, depth: int = 0):
    if obj is None or id(obj) in seen or depth > 8:
      return
    seen.add(id(obj))
    if isinstance(obj, (list, tuple, set)):
      for item in obj:
        _close_one(item, depth + 1)
      return
    # Inspect instance __dict__ directly to unwrap data-iterator wrappers (e.g. _ReorderedDataIterator,
    # PlaceHolderDataIterator) without triggering dynamic __getattr__ recursion.
    obj_dict = getattr(obj, "__dict__", None)
    if isinstance(obj_dict, dict):
      for attr in ("data_iterator", "data_generator"):
        if attr in obj_dict:
          _close_one(obj_dict[attr], depth + 1)
    if hasattr(obj, "close") and callable(obj.close):
      try:
        obj.close()
      except Exception as e:
        max_logging.log(f"CLEANUP: error closing iterator: {e}")

  if isinstance(iterators, (list, tuple, set)):
    for it in iterators:
      _close_one(it)
  else:
    _close_one(iterators)
  gc.collect()
  _drain_grain_async_del_pool()


def cleanup_all_iterators():
  """Cleans up all registered global multihost and remote iterators."""
  max_logging.log(
      f"CLEANUP: Cleaning up {len(_GLOBAL_MULTIHOST_ITERATORS)} multihost iterators "
      f"and {len(_GLOBAL_REMOTE_ITERATORS)} remote iterators"
  )
  for it in list(_GLOBAL_MULTIHOST_ITERATORS):
    try:
      if hasattr(it, "close"):
        it.close()
    except Exception as e:
      max_logging.log(f"CLEANUP Error: {e}")
  for it in list(_GLOBAL_REMOTE_ITERATORS):
    try:
      if hasattr(it, "close"):
        it.close()
    except Exception as e:
      max_logging.log(f"CLEANUP Error: {e}")
  _cleanup_orphaned_multiprocessing_processes()
  gc.collect()
  _drain_grain_async_del_pool()


def _build_global_shape_and_sharding(
    local_shape: tuple[int, ...], global_mesh: Mesh
) -> tuple[tuple[int, ...], NamedSharding]:
  sharding = NamedSharding(global_mesh, PartitionSpec(global_mesh.axis_names))

  global_shape = (jax.process_count() * local_shape[0],) + local_shape[1:]

  return global_shape, sharding


def _form_global_array(path, array: np.ndarray, global_mesh: Mesh) -> jax.Array:
  """Put local sharded array into local devices"""
  global_shape, sharding = _build_global_shape_and_sharding(np.shape(array), global_mesh)

  try:
    local_device_arrays = np.split(array, len(global_mesh.local_devices), axis=0)
  except ValueError as array_split_error:
    raise ValueError(
        f"Unable to put to devices shape {array.shape} with "
        f"local device count {len(global_mesh.local_devices)} "
        f"at {jtu.keystr(path)}"
    ) from array_split_error

  local_device_buffers = jax.device_put(local_device_arrays, global_mesh.local_devices)
  return jax.make_array_from_single_device_arrays(global_shape, sharding, local_device_buffers)


def _to_shape_dtype_struct(x) -> jax.ShapeDtypeStruct:
  """Extracts shape/dtype metadata so `last_local_data` does not pin SharedMemoryArrays."""
  if hasattr(x, "shape") and hasattr(x, "dtype"):
    try:
      return jax.ShapeDtypeStruct(x.shape, x.dtype)
    except TypeError:
      pass
  arr = np.asarray(x)
  return jax.ShapeDtypeStruct(arr.shape, arr.dtype)


class MultiHostDataLoadIterator:
  """fold get_next_batch_sharded into a iterator class.
  expansion_factor_for_grain is only used for grain pipeline when having a subset of hosts loading real data.

  `checkpoint_shard` is `(index, count)` of the Grain iterator state file `process_{index}-of-{count}.json`
  (see `grain_utility.for_save`): this iterator's position among the iterators of all processes that load real
  data. None keeps the file names numbered by JAX process (`grain_utility._per_process_shards`).
  """

  def __init__(
      self,
      dataloader: Iterable,
      global_mesh: Mesh,
      generate_padding_batch: bool = False,
      expansion_loading_factor_for_grain: int = -1,
      checkpoint_shard: tuple[int, int] | None = None,
  ):
    if checkpoint_shard is not None and not 0 <= checkpoint_shard[0] < checkpoint_shard[1]:
      raise ValueError(f"checkpoint_shard must be (index, count) with 0 <= index < count, got {checkpoint_shard}.")
    self.global_mesh = global_mesh
    self.dataloader = dataloader
    if hasattr(self.dataloader, "as_numpy_iterator"):
      self.local_iterator = self.dataloader.as_numpy_iterator()
    elif isinstance(self.dataloader, Iterable):
      self.local_iterator = iter(self.dataloader)
    else:
      raise ValueError("Type error: dataloader should be either tf.data.Dataset or Iterable.")
    self.out_of_data = False
    self.last_local_data = None
    self._reset_and_unread = False
    self._closed = False
    self.generate_padding_batch = generate_padding_batch
    self.expansion_loading_factor_for_grain = expansion_loading_factor_for_grain
    self.checkpoint_shard = checkpoint_shard
    _GLOBAL_MULTIHOST_ITERATORS.add(self)

  def reset(self):
    """Closes any previous local iterator and rebuilds a fresh iterator from the dataloader."""
    old_iterator = getattr(self, "local_iterator", None)
    if old_iterator is not None and old_iterator is not self.dataloader:
      _close_iterator(old_iterator)
      _terminate_iterator_workers(old_iterator)
    self.local_iterator = None
    self.last_local_data = None
    if hasattr(self.dataloader, "as_numpy_iterator"):
      self.local_iterator = self.dataloader.as_numpy_iterator()
    elif isinstance(self.dataloader, Iterable):
      self.local_iterator = iter(self.dataloader)
    else:
      raise ValueError("Type error: dataloader should be either tf.data.Dataset or Iterable.")
    self.out_of_data = False
    self._reset_and_unread = True
    self._closed = False

  def close(self):
    """Idempotently closes iterators, clears cached references, and reaps orphaned workers."""
    if getattr(self, "_closed", False):
      return
    self._closed = True
    self.out_of_data = False
    self._reset_and_unread = False
    local_iterator = getattr(self, "local_iterator", None)
    dataloader = getattr(self, "dataloader", None)
    if hasattr(self, "local_iterator"):
      self.local_iterator = None
    if hasattr(self, "last_local_data"):
      self.last_local_data = None
    if local_iterator is not None:
      _close_iterator(local_iterator)
      _terminate_iterator_workers(local_iterator)
    if dataloader is not None and dataloader is not local_iterator:
      _close_iterator(dataloader)
      _terminate_iterator_workers(dataloader)
    _cleanup_orphaned_multiprocessing_processes()

  def __del__(self):
    self.close()

  def __iter__(self):
    # A for loop starts from the first batch. Skip the rebuild when `reset()` was just
    # called and nothing has been read since (e.g. the eval loop in train.py resets the
    # iterator explicitly, because wrappers such as `_ReorderedDataIterator` do not reset
    # in `__iter__`); building a second tf.data iterator would discard the first one.
    if not self._reset_and_unread:
      self.reset()
    return self

  def __next__(self):
    self._reset_and_unread = False
    return self._get_next_batch_sharded()

  def _get_next_batch_sharded(self) -> jax.Array:
    """Splits the host loaded data equally over all devices."""
    if getattr(self, "_closed", False) or self.local_iterator is None:
      raise RuntimeError("Cannot read from a closed MultiHostDataLoadIterator; call reset() first.")
    if self.out_of_data and self.generate_padding_batch:
      local_data = self._make_padding_batch()

    else:
      SLEEP_TIME = 10
      MAX_DATA_LOAD_ATTEMPTS = 30

      local_data = None
      for _ in range(MAX_DATA_LOAD_ATTEMPTS):
        try:
          local_data = next(self.local_iterator)
          if self.expansion_loading_factor_for_grain > 1:
            # Since grain checkpoint requires fixed batch_size, we run the dataIterator for
            # expansion_loading_factor_for_grain times to get the
            # right batch_size for the host that is loading real data.
            local_data_list = [local_data]
            for _ in range(1, int(self.expansion_loading_factor_for_grain)):
              next_batch = next(self.local_iterator)
              local_data_list.append(next_batch)
            local_data = jtu.tree_map(lambda *xs: np.concatenate(xs, axis=0), *local_data_list)
          break  # exit the loop on success
        except _TF_RETRYABLE_ERRORS as e:
          max_logging.log(f"Failed to get next data batch due to {e}, retrying")
          time.sleep(SLEEP_TIME)
        except StopIteration as e:
          if self.generate_padding_batch:
            max_logging.log(
                f"MultiHostDataLoadIterator: host {jax.process_index()} failed to load data with {type(e)} error: ({e}). "
                "It may have reached the end of the data. Generating a padding batch as generate_padding_batch=True."
            )
            self.out_of_data = True
            local_data = self._make_padding_batch()
            break
          else:
            raise e
      else:
        raise TimeoutError(f"Failed to load data after {MAX_DATA_LOAD_ATTEMPTS} retry attempts.")

      self.last_local_data = jtu.tree_map(_to_shape_dtype_struct, local_data)
    input_gdas = jtu.tree_map_with_path(partial(_form_global_array, global_mesh=self.global_mesh), local_data)

    return input_gdas

  def _make_padding_batch(self):
    if self.last_local_data is None:
      raise ValueError("last_local_data is None, cannot make padding batch.")
    return jtu.tree_map(lambda x: np.zeros(x.shape, dtype=x.dtype), self.last_local_data)


def _colocated_cpu_devices(
    devices: Sequence[jax.Device],
) -> Sequence[jax.Device]:
  """Returns CPU devices colocated with the given devices."""
  return colocated_python.colocated_cpu_devices(devices)


def _colocated_cpu_mesh(mesh: Mesh) -> Mesh:
  """Returns a CPU mesh that has colocated CPU devices."""
  return colocated_python.colocated_cpu_devices(mesh)


# Colocated calls only take arrays, so checkpoint directories are passed to them as UTF-8 bytes, zero-padded to one
# size so that the calls keep the same input shape.
_MAX_DIRECTORY_BYTES = 4096


def _decode_directory(directory_array) -> epath.Path:
  """Returns the checkpoint directory encoded by `RemoteIteratorWrapper._encode_directory`."""
  return epath.Path(np.asarray(directory_array.addressable_data(0)).tobytes().rstrip(b"\0").decode())


def _state_file(directory_array) -> epath.Path:
  """Returns this colocated host's iterator state file in the directory encoded by `RemoteIteratorWrapper`."""
  return _decode_directory(directory_array) / f"process_{jax.process_index()}-of-{jax.process_count()}.json"


# Threads with which one data-loading host writes or reads its `shard_state_<k>.json` files, e.g. on Cloud Storage.
_SHARD_STATE_IO_THREADS = 16


def shard_states_to_text(iterator) -> dict[int, str]:
  """Serializes the states of the data shards `iterator` holds, so that later batches cannot change what is saved."""
  return {shard: json.dumps(state, indent=4) for shard, state in iterator.get_shard_states().items()}


def _shard_state_file(directory: epath.Path, shard: int) -> epath.Path:
  return directory / f"shard_state_{shard}.json"


def write_shard_state_files(directory, shard_texts: dict[int, str]) -> None:
  """Writes grain's elastic checkpoint layout: one `shard_state_<k>.json` per data shard, by the host holding it."""
  directory = epath.Path(directory)
  with futures.ThreadPoolExecutor(_SHARD_STATE_IO_THREADS) as pool:
    list(pool.map(lambda item: _shard_state_file(directory, item[0]).write_text(item[1]), shard_texts.items()))


def restore_shard_states(directory, iterator) -> None:
  """Restores the data shards `iterator` holds from the `shard_state_<k>.json` files saved by any number of hosts.

  Raises:
    ValueError: If the shard states in `directory` are incomplete, or their number differs from the number of data
      shards of `iterator`'s dataset, so that the data would resume from the wrong place.
  """
  directory = epath.Path(directory)
  saved = sorted(int(path.stem.removeprefix("shard_state_")) for path in directory.glob("shard_state_*.json"))
  options = iterator.shard_options
  held = sorted(iterator.get_shard_states())
  if saved != list(range(len(saved))) or held != list(range(options.shard_index, len(saved), options.shard_count)):
    raise ValueError(
        f"{directory} holds the states of data shards {saved}, but data-loading shard {options.shard_index} of"
        f" {options.shard_count} reads data shards {held}. The number of virtual data shards (grain_elastic_num_shards,"
        " auto-computed when 0) must not change across restarts, and every shard_state_<k>.json must be present."
    )
  with futures.ThreadPoolExecutor(_SHARD_STATE_IO_THREADS) as pool:
    texts = list(pool.map(lambda shard: _shard_state_file(directory, shard).read_text(), held))
  iterator.set_shard_states({shard: json.loads(text) for shard, text in zip(held, texts)})


def pack_int64_rows(rows: np.ndarray) -> np.ndarray:
  """Views int64 `[..., k]` as int32 `[..., k, 2]`, so that it survives JAX transport with 64-bit types disabled."""
  rows = np.ascontiguousarray(rows, dtype=np.int64)
  return rows.view(np.int32).reshape((*rows.shape, 2))


def unpack_int64_rows(raw) -> np.ndarray:
  """Inverse of `pack_int64_rows`: int32 `[R, k, 2]` to int64 `[R, k]`."""
  raw = np.ascontiguousarray(np.asarray(raw), dtype=np.int32)
  return raw.view(np.int64).reshape((raw.shape[0], raw.shape[1]))


def combine_shard_count_rows(rows: np.ndarray, host_label: str = "colocated hosts") -> tuple[np.ndarray, int]:
  """Combines per-host ArrayRecord record counts into one count per file.

  Args:
    rows: int64 `[R, 5 + max_local]` rows of `(num_files, num_patterns, files_digest, shard_index, shard_count,
      counts...)`, where host `shard_index` counted files `shard_index::shard_count`. Hosts may repeat a row.
    host_label: How the hosts are named in error messages.

  Returns:
    `(counts, num_patterns)`, with `counts` int64 `[num_files]`.

  Raises:
    ValueError: If the hosts saw different file lists or host counts, or a host's counts are missing.
  """
  num_files = int(rows[0, 0])
  num_patterns = int(rows[0, 1])
  if not (np.all(rows[:, 0] == num_files) and np.all(rows[:, 2] == rows[0, 2])):
    raise ValueError(f"{host_label[0].upper()}{host_label[1:]} resolved inconsistent shard file lists.")
  shard_count = int(rows[0, 4])
  if np.any(rows[:, 4] != shard_count):
    raise ValueError(
        f"{host_label[0].upper()}{host_label[1:]} reported different host counts: {sorted(set(rows[:, 4].tolist()))}."
    )
  hosts = {int(host) for host in rows[:, 3]}
  if hosts != set(range(shard_count)):
    raise ValueError(f"Expected shard counts from {shard_count} {host_label}, got {sorted(hosts)}.")
  counts = np.full(num_files, -1, dtype=np.int64)
  seen_hosts = set()
  for row in rows:
    host = int(row[3])
    if host in seen_hosts:
      continue
    seen_hosts.add(host)
    expected = len(range(host, num_files, shard_count))
    counts[host::shard_count] = row[5 : 5 + expected]
  if np.any(counts < 0):
    raise ValueError(f"Failed to collect record counts for all shards across {host_label}.")
  return counts, num_patterns


def _mesh_shard(dummy_array) -> tuple[int, int]:
  """Returns `(shard_index, shard_count)` for this host within the mesh."""
  processes = sorted({device.process_index for device in dummy_array.sharding.device_set})
  local_processes = {device.process_index for device in dummy_array.sharding.addressable_devices}
  if len(local_processes) != 1:
    raise ValueError(
        "RemoteIterator.build expects this colocated process to address the"
        f" devices of exactly one host of the mesh, whose processes are"
        f" {processes}; it addresses devices of processes"
        f" {sorted(local_processes)}."
    )
  (process,) = local_processes
  return processes.index(process), len(processes)


class RemoteIterator:
  "iterator class for using colocated python class"

  def __init__(self, get_ds_fn, preprocessing_fn, global_shape, checkpoint_path, elastic=False, per_shard_state=False):
    # Step 1: Clean up any previous RemoteIterator stored in SINGLETON_OBJECT_STORE on the worker
    try:
      from jax.experimental.colocated_python.obj_backend import SINGLETON_OBJECT_STORE

      with SINGLETON_OBJECT_STORE._lock:
        uids_to_del = []
        for uid, state in list(SINGLETON_OBJECT_STORE._storage.items()):
          if state.obj is not None and state.obj is not self:
            if isinstance(state.obj, RemoteIterator) or state.obj.__class__.__name__ == "RemoteIterator":
              if hasattr(state.obj, "close") and callable(state.obj.close):
                try:
                  state.obj.close()
                except Exception:
                  pass
              uids_to_del.append(uid)
        for uid in uids_to_del:
          SINGLETON_OBJECT_STORE._storage.pop(uid, None)
    except Exception as e:
      max_logging.log(f"Failed to cleanup SINGLETON_OBJECT_STORE in RemoteIterator: {e}")

    # Step 2: Clean up module-level iterators
    try:
      cleanup_all_iterators()
    except Exception as e:
      max_logging.log(f"Failed to cleanup old iterators in RemoteIterator: {e}")

    # Step 3: Clean up any orphaned multiprocessing processes reparented to PID 1
    _cleanup_orphaned_multiprocessing_processes()

    # Step 4: Collect garbage
    try:
      gc.collect()
    except Exception:
      pass

    self.get_ds_fn = get_ds_fn
    self.preprocessing_fn = preprocessing_fn
    self.global_shape = global_shape
    self.checkpoint_path = checkpoint_path
    self.elastic = elastic
    self.per_shard_state = per_shard_state
    self._closed = False
    _GLOBAL_REMOTE_ITERATORS.add(self)
    max_logging.log("RemoteIterator initiated")

  def count_shards(self, dummy_array: jax.Array) -> jax.Array:
    """Counts this host's shard slice and returns metadata and local counts.

    Args:
      dummy_array: An array on the wrapper's CPU mesh.

    Returns:
      A JAX array on `dummy_array.sharding` encoding shard metadata and counts.
    """
    shard_index, shard_count = _mesh_shard(dummy_array)
    num_files, num_patterns, files_digest, local_counts = self.get_ds_fn.count_local_shards(shard_index, shard_count)
    max_local = (num_files + shard_count - 1) // shard_count
    row = np.full(5 + max_local, -1, dtype=np.int64)
    row[:5] = (num_files, num_patterns, files_digest, shard_index, shard_count)
    row[5 : 5 + len(local_counts)] = local_counts
    words = row.view(np.int32).reshape((5 + max_local, 2))
    devices = list(dummy_array.sharding.addressable_devices)
    shards = jax.device_put([words[None, :, :] for _ in devices], devices)
    shape = (*dummy_array.shape, 5 + max_local, 2)
    return jax.make_array_from_single_device_arrays(shape, dummy_array.sharding, shards)

  def build(self, dummy_array, counts_array: jax.Array | None = None):
    """Builds the iterator over this host's shard of the data, sharded across the hosts of `dummy_array`'s mesh.

    After an elastic slice-down, the hosts that left still count in `jax.process_count()`, so the shard comes from
    the processes of the mesh's devices, which only a method that receives an array on the mesh can see.

    Args:
      dummy_array: An array on the wrapper's CPU mesh.
      counts_array: Optional replicated int32 array encoding
        `[num_files, *counts]` as int64 word pairs.

    Returns:
      `dummy_array`, for the caller to wait on.

    Raises:
      ValueError: If this process doesn't address the devices of exactly one host of the mesh.
    """
    self.shard_index, self.shard_count = _mesh_shard(dummy_array)
    max_logging.log(f"RemoteIterator reads data shard {self.shard_index} of {self.shard_count}")
    if counts_array is not None:
      raw = np.asarray(counts_array.addressable_data(0))
      packed = np.ascontiguousarray(raw).view(np.int64).reshape(-1)
      self.get_ds_fn.set_shard_counts(packed[1 : 1 + int(packed[0])].tolist())
    self.reset()
    return dummy_array

  def _close_active_iterators(self):
    """Closes and terminates workers for the active remote iterator and dataloader."""
    # Keep `self.iterator`/`self.dataloader` attributes intact: `RemoteIterator.__init__`
    # calls `cleanup_all_iterators()`, and multi-shard colocated unit tests construct
    # several `RemoteIterator` instances in one process before reading `remote_it.iterator`.
    iterator = getattr(self, "iterator", None)
    dataloader = getattr(self, "dataloader", None)
    if iterator is not None:
      _close_iterator(iterator)
      _terminate_iterator_workers(iterator)
    if dataloader is not None and dataloader is not iterator:
      _close_iterator(dataloader)
      _terminate_iterator_workers(dataloader)

  def reset(self):
    """Rebuilds the iterator for this host's data shard, from the start of the data."""
    if not getattr(self, "_closed", False):
      self._closed = True
      self._close_active_iterators()
    ds = self.get_ds_fn(dataloading_host_index=self.shard_index, dataloading_host_count=self.shard_count)
    if self.elastic:
      # The ElasticIterator built by `preprocessing_fn` shards the data itself.
      self.dataloader = self.preprocessing_fn(dataset=ds, shard_index=self.shard_index, shard_count=self.shard_count)
    else:
      self.dataloader = self.preprocessing_fn(dataset=ds)
    if hasattr(self.dataloader, "as_numpy_iterator"):
      self.iterator = self.dataloader.as_numpy_iterator()
    elif isinstance(self.dataloader, Iterable):
      self.iterator = iter(self.dataloader)
    else:
      raise ValueError("Type error: dataloader should be Iterable.")
    self._closed = False

  def close(self, dummy_array=None):
    """Idempotently closes remote iterators and reaps orphaned workers."""
    if getattr(self, "_closed", False):
      return
    self._closed = True
    self._close_active_iterators()
    _cleanup_orphaned_multiprocessing_processes()

  def __del__(self):
    self.close()

  def get_next(self, dummy_array):
    """Gets the next batch of data and forms a global array."""
    local_data = next(self.iterator)

    def form_global_array_colocated_python(path, array, devices, global_shape, sharding):
      try:
        device_arrays = np.split(array, len(devices), axis=0)
      except ValueError as array_split_error:
        raise ValueError(
            f"Unable to put to devices shape {array.shape} with "
            f"local device count {len(devices)} "
            f"at {jtu.keystr(path)}"
        ) from array_split_error
      device_arrays = jax.device_put(device_arrays, devices)
      return jax.make_array_from_single_device_arrays(shape=global_shape, sharding=sharding, arrays=device_arrays)

    return jtu.tree_map_with_path(
        partial(
            form_global_array_colocated_python,
            devices=list(dummy_array.sharding.addressable_devices),
            global_shape=self.global_shape,
            sharding=dummy_array.sharding,
        ),
        local_data,
    )

  def save_state(self, directory_array):
    """Writes this host's iterator state. An elastic iterator is saved by the controller or per data shard instead."""
    state = json.dumps(self.iterator.get_state(), indent=4)  # pyrefly: ignore[missing-attribute]
    _state_file(directory_array).write_text(state)
    return directory_array

  def restore_state(self, directory_array):
    """Restores this host's iterator state, or the states of its data shards (`per_shard_state`)."""
    if self.per_shard_state:
      restore_shard_states(_decode_directory(directory_array), self.iterator)
    else:
      self.iterator.set_state(json.loads(_state_file(directory_array).read_text()))  # pyrefly: ignore[missing-attribute]
    return directory_array

  def snapshot_shard_states(self, dummy_array):
    """Takes the states of this host's data shards, for `write_shard_states` to write while training goes on."""
    self.shard_state_texts = shard_states_to_text(self.iterator)
    return dummy_array

  def write_shard_states(self, directory_array):
    """Writes the data shard states taken by the last `snapshot_shard_states` into the encoded directory."""
    write_shard_state_files(_decode_directory(directory_array), self.shard_state_texts)
    return directory_array

  def get_state(self, dummy_array):
    # Reinterpret int64 as two int32 words since JAX truncates int64 to int32 when x64 is disabled.
    words = np.array([self.iterator.get_state()["global_next_index"]], dtype=np.int64).view(
        np.int32
    )  # pyrefly: ignore[missing-attribute]
    devices = list(dummy_array.sharding.addressable_devices)
    shards = jax.device_put([words[None, :] for _ in devices], devices)
    return jax.make_array_from_single_device_arrays((*dummy_array.shape, 2), dummy_array.sharding, shards)

  def set_state(self, index_array):
    index = int(np.asarray(index_array.addressable_data(0)).view(np.int64).item())
    self.iterator.set_state({"global_next_index": index})  # pyrefly: ignore[missing-attribute]
    return index_array


class RemoteIteratorWrapper:
  """Wrapper for RemoteIterator that handles device placement.

  Each colocated host reads one shard of the data, among the hosts of `global_mesh`. With `elastic=True`,
  `preprocessing_fn` builds grain's `ElasticIterator` and takes the host's `shard_index` and `shard_count`. Its state is
  one global position, held by the controller, or with `per_shard_state=True` (an `ElasticIterator` over an
  IterDataset) one state per data shard, which the colocated hosts save and restore themselves.
  """

  def __init__(
      self,
      get_ds_fn,
      preprocessing_fn,
      global_mesh,
      global_shape,
      checkpoint_path="",
      elastic=False,
      count_shards: bool = False,
      per_shard_state: bool = False,
  ):
    self.elastic = elastic
    self.per_shard_state = per_shard_state
    self._closed = False
    self.cpu_devices = _colocated_cpu_devices(tuple(global_mesh.devices.flat))
    self.cpu_mesh = _colocated_cpu_mesh(global_mesh)
    self.tpu_sharding = jax.sharding.NamedSharding(global_mesh, PartitionSpec(global_mesh.axis_names))
    self.cpu_sharding = jax.sharding.NamedSharding(self.cpu_mesh, PartitionSpec(self.cpu_mesh.axis_names))
    self.dummy_array = jnp.zeros((len(self.cpu_devices)))
    self.dummy_array = jax.device_put(self.dummy_array, self.cpu_sharding)
    # This is a proxy to a RemoteIterator running in a colocated process,
    # named "local_iterator" to match MultiHostDataLoadIterator's interface.
    remote_iterator_cls = colocated_python.colocated_python_class(RemoteIterator)
    self.local_iterator = remote_iterator_cls(
        get_ds_fn,  # pyrefly: ignore[bad-argument-count]
        preprocessing_fn,
        global_shape,
        checkpoint_path,
        elastic=elastic,  # pyrefly: ignore[unexpected-keyword]
        per_shard_state=per_shard_state,  # pyrefly: ignore[unexpected-keyword]
    )
    # Each colocated process needs an array on the mesh to know its data shard.
    counts_array = self._exchange_shard_counts() if count_shards else None
    built = (
        self.local_iterator.build(self.dummy_array, counts_array)  # pyrefly: ignore[missing-attribute]
        if counts_array is not None
        else self.local_iterator.build(self.dummy_array)  # pyrefly: ignore[missing-attribute]
    )
    jax.block_until_ready(built)
    _GLOBAL_REMOTE_ITERATORS.add(self)
    max_logging.log("RemoteIteratorWrapper initiated")

  def _exchange_shard_counts(self) -> jax.Array:
    """Gathers and broadcasts sharded record counts across hosts."""
    start = time.perf_counter()
    rows = unpack_int64_rows(self.local_iterator.count_shards(self.dummy_array))  # pyrefly: ignore[missing-attribute]
    # The hosts report the host count, because a Pathways controller sees every device as process 0.
    counts, num_patterns = combine_shard_count_rows(rows)
    num_files = len(counts)
    shard_count = int(rows[0, 4])
    if num_files > 0:
      elapsed = time.perf_counter() - start
      max_logging.log(
          f"Counted {int(counts.sum())} records across {num_files} files"
          f" ({num_patterns} pattern(s)) across {shard_count} colocated hosts"
          f" in {elapsed:.1f}s"
      )
    words = pack_int64_rows(np.concatenate([[num_files], counts]))
    return jax.device_put(words, NamedSharding(self.cpu_mesh, PartitionSpec()))

  def close(self):
    if getattr(self, "_closed", False):
      return
    self._closed = True
    if hasattr(self, "local_iterator") and hasattr(self.local_iterator, "close") and callable(self.local_iterator.close):
      try:
        self.local_iterator.close(self.dummy_array)
      except Exception as e:
        max_logging.log(f"RemoteIteratorWrapper.close() ignored exception: {e}")

  def __del__(self):
    self.close()

  def __iter__(self):
    return self

  def reset(self):
    self.local_iterator.reset()  # pyrefly: ignore[missing-attribute]
    self._closed = False

  def __next__(self):
    out = self.local_iterator.get_next(self.dummy_array)  # pyrefly: ignore[missing-attribute]
    # use tree_map is out is a dict
    return jax.device_put(out, self.tpu_sharding)

  def _encode_directory(self, directory) -> jax.Array:
    path = os.fspath(directory).encode().ljust(_MAX_DIRECTORY_BYTES, b"\0")
    return jax.device_put(np.frombuffer(path, dtype=np.uint8), NamedSharding(self.cpu_mesh, PartitionSpec()))

  def save_state(self, directory):
    """Has each colocated host write its iterator state into the checkpoint directory `directory`."""
    directory_array = self._encode_directory(directory)
    # Colocated calls run asynchronously: wait for the writes, so they're done before Orbax commits the checkpoint.
    jax.block_until_ready(self.local_iterator.save_state(directory_array))  # pyrefly: ignore[missing-attribute]

  def restore_state(self, directory):
    """Has each colocated host restore its iterator state (or data shard states) from the checkpoint `directory`."""
    directory_array = self._encode_directory(directory)
    jax.block_until_ready(self.local_iterator.restore_state(directory_array))  # pyrefly: ignore[missing-attribute]

  def snapshot_shard_states(self) -> None:
    """Has each colocated host take the states of its data shards (`per_shard_state=True`) at the step being saved."""
    jax.block_until_ready(self.local_iterator.snapshot_shard_states(self.dummy_array))  # pyrefly: ignore

  def write_shard_states(self, directory) -> None:
    """Has each colocated host write the shard states it took into the checkpoint directory `directory`."""
    directory_array = self._encode_directory(directory)
    jax.block_until_ready(self.local_iterator.write_shard_states(directory_array))  # pyrefly: ignore

  def get_state(self) -> dict[str, int]:
    if not self.elastic:
      raise ValueError("RemoteIteratorWrapper.get_state requires elastic=True.")
    index_array = self.local_iterator.get_state(self.dummy_array)  # pyrefly: ignore[missing-attribute]
    return {"global_next_index": int(np.asarray(index_array[0]).view(np.int64).item())}

  def set_state(self, state: dict[str, int]) -> None:
    if not self.elastic:
      raise ValueError("RemoteIteratorWrapper.set_state requires elastic=True.")
    words = np.array([state["global_next_index"]], dtype=np.int64).view(np.int32)
    index_array = jax.device_put(words, NamedSharding(self.cpu_mesh, PartitionSpec()))
    # Wait for the colocated call, so that a failed restore raises here rather than going unnoticed.
    jax.block_until_ready(self.local_iterator.set_state(index_array))  # pyrefly: ignore[missing-attribute]
