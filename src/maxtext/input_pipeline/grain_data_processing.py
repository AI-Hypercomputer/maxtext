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

"""Input pipeline using Grain."""

from collections.abc import Sequence
from concurrent import futures
import dataclasses
import fnmatch
import functools
import glob
import itertools
import json
import math
from pathlib import Path
import re
import sys
import time
import zlib

from etils import epath
import ml_collections

import jax
from jax.experimental import multihost_utils
import numpy as np

import grain.python as grain
from grain.experimental import ElasticIterator

from maxtext.configs import types
from maxtext.input_pipeline import data_processing_utils
from maxtext.input_pipeline import input_pipeline_utils
from maxtext.input_pipeline import grain_tokenizer
from maxtext.input_pipeline import dpo_utils
from maxtext.input_pipeline import multihost_dataloading
from maxtext.input_pipeline._mmap_datasource import MMapDatasetConfig, get_mmap_dataset, get_mmap_npy_dataset
from maxtext.multimodal import processor as mm_processor
from maxtext.utils import elastic_utils
from maxtext.utils import gcs_utils
from maxtext.utils import max_logging


def construct_hf_dataset_path(hf_path: str, hf_train_files: str | None = None, split: str = "train") -> str:
  """
  Constructs a robust Hugging Face fsspec (hf://) path for dataset loading.
  """
  hf_path = hf_path.strip().strip("/")

  scheme_prefix = "hf://"
  if hf_path.startswith("hf://"):
    hf_path = hf_path[len("hf://") :]

  if not hf_path.startswith("datasets/"):
    hf_path = f"datasets/{hf_path}"

  match = re.match(r"^([^@]+)(@.+)?$", hf_path)
  repo_path = match.group(1) if match else hf_path
  revision_suffix = match.group(2) if match and match.group(2) else ""

  if hf_train_files:
    file_pattern = hf_train_files.lstrip("/")
  else:
    if split:
      file_pattern = f"**/*{split}*.parquet"
    else:
      file_pattern = "**/*.parquet"

  full_path = f"{scheme_prefix}{repo_path}{revision_suffix}/{file_pattern}"
  return full_path


def construct_tfds_tfrecord_path(dataset_path: str, dataset_name: str, split: str) -> str:
  """Constructs a glob for TFRecords in the standard TFDS prepared-data layout."""
  dataset_dir = dataset_name.strip().strip("/").replace(":", "/")
  path = f"{dataset_path.strip().rstrip('/')}/{dataset_dir}/*-{split}.tfrecord-*"
  max_logging.log(f"Automatically constructed Grain TFRecord path from TFDS configuration: {path}")
  return path


def find_data_files(data_file_pattern, hf_access_token=None):
  """Find data files matching the pattern."""
  if data_file_pattern.startswith("gs://"):
    data_files = gcs_utils.gcs_glob_pattern(data_file_pattern)
  elif data_file_pattern.startswith("hf://"):
    from huggingface_hub import HfFileSystem  # pylint: disable=import-outside-toplevel

    fs = HfFileSystem(token=hf_access_token)
    stripped_pattern = data_file_pattern[len("hf://") :]
    data_files = [f"hf://{f}" for f in fs.glob(stripped_pattern)]
  else:
    # Local files
    data_files = sorted(glob.glob(str(Path(data_file_pattern).expanduser().resolve())))
  if not data_files:
    if data_file_pattern.startswith("hf://") and "/**/*.parquet" in data_file_pattern:
      raise FileNotFoundError(
          f"No parquet files found for HuggingFace dataset pattern: {data_file_pattern}. "
          "Please make sure the dataset contains parquet files."
      )
    raise FileNotFoundError(f"No files found matching pattern: {data_file_pattern}")
  max_logging.log(f"Found {len(data_files)} files for train/eval with grain")
  return data_files


@dataclasses.dataclass(frozen=True)
class _FileInstruction:
  """Shard record range matching `ArrayRecordDataSource.FileInstruction`."""

  filename: str
  skip: int
  take: int
  examples_in_shard: int


def _parse_arrayrecord_patterns(data_file_pattern, mixture_config_path=None):
  """Parses ArrayRecord dataset names, file patterns, and mixture weights."""
  if mixture_config_path:
    # Use epath so gs:// paths work directly without a FUSE mount (e.g. Pathways colocated hosts).
    mixture_config = json.loads(epath.Path(mixture_config_path).read_text(encoding="utf-8"))
    names = list(mixture_config.keys())
    patterns = [component["path"] for component in mixture_config.values()]
    weights = [float(component["weight"]) for component in mixture_config.values()]
  elif data_file_pattern and ";" in data_file_pattern:
    entries = [entry.split(",") for entry in data_file_pattern.split(";")]
    if any(len(entry) != 2 for entry in entries):
      raise ValueError(f"Expected pattern and weight pairs separated by commas, got: {data_file_pattern}")
    patterns, raw_weights = zip(*entries, strict=True)
    names = None
    weights = [float(weight) for weight in raw_weights]
  else:
    return None, [data_file_pattern] if data_file_pattern else [], None

  if not weights or any(w <= 0 for w in weights):
    raise ValueError(f"All ArrayRecord mixture weights must be > 0, got: {weights}")
  return names, patterns, weights


_ARRAYRECORD_SLICE_RE = re.compile(r"(.*)\[(\d+):(\d+)\]")
_GLOB_CHARS_RE = re.compile(r"[*?\[{]")
_ARRAYRECORD_RECORD_COUNTS: dict[str, int] = {}


def _parse_arrayrecord_slice(path: str) -> tuple[str, int, int] | None:
  """Returns `(filename, start, end)` when `path` is a literal `filename[start:end]` read instruction."""
  match = _ARRAYRECORD_SLICE_RE.fullmatch(path)
  if match is None or _GLOB_CHARS_RE.search(match.group(1)):
    return None
  start, end = int(match.group(2)), int(match.group(3))
  if end < start:
    raise ValueError(f"Invalid ArrayRecord read instruction {path!r}: end < start.")
  return match.group(1), start, end


def _make_file_instruction(filename: str, count: int) -> _FileInstruction:
  """Builds a `_FileInstruction` reading `count` records of `filename` (or its `[start:end]` slice)."""
  arrayrecord_slice = _parse_arrayrecord_slice(filename)
  if arrayrecord_slice is not None:
    path, start, end = arrayrecord_slice
    return _FileInstruction(path, start, end - start, end)
  return _FileInstruction(filename, 0, int(count), int(count))


def _normalize_shard_path(path: str) -> str:
  """Normalizes local paths to match `find_data_files`; URIs such as `gs://` stay unchanged."""
  return path if "://" in path else str(Path(path).expanduser().resolve())


@functools.cache
def _load_arrayrecord_manifest(manifest_path: str) -> dict[str, int]:
  """Loads a `{shard_path: num_records}` JSON manifest once per host process."""
  manifest = json.loads(epath.Path(manifest_path).read_text(encoding="utf-8"))
  if not isinstance(manifest, dict) or not all(
      isinstance(path, str) and isinstance(count, int) and not isinstance(count, bool) and count >= 0
      for path, count in manifest.items()
  ):
    raise ValueError(f"ArrayRecord manifest {manifest_path} must be a JSON object mapping shard paths to record counts.")
  max_logging.log(f"Loaded ArrayRecord manifest {manifest_path} with {len(manifest)} shards")
  return {_normalize_shard_path(path): count for path, count in manifest.items()}


def _match_manifest_files(pattern: str, manifest: dict[str, int]) -> tuple[str, ...]:
  """Returns sorted manifest shards matching `pattern` per path component (`*`, `?`, `[...]`; no `**`)."""
  if "**" in pattern or "{" in pattern:
    return ()
  pattern_parts = _normalize_shard_path(pattern).split("/")
  return tuple(
      sorted(
          path
          for path in manifest
          if len(path_parts := path.split("/")) == len(pattern_parts)
          and all(map(fnmatch.fnmatchcase, path_parts, pattern_parts))
      )
  )


@functools.cache
def _find_arrayrecord_files(pattern: str, hf_access_token: str | None = None) -> tuple[str, ...]:
  """Lists ArrayRecord files matching `pattern` once per host process."""
  return tuple(sorted(find_data_files(pattern, hf_access_token=hf_access_token)))


def _count_arrayrecord_file(filename: str) -> int:
  """Counts records in a single ArrayRecord shard (or `[start:end]` slice without opening it) once per process."""
  arrayrecord_slice = _parse_arrayrecord_slice(filename)
  if arrayrecord_slice is not None:
    return arrayrecord_slice[2] - arrayrecord_slice[1]
  count = _ARRAYRECORD_RECORD_COUNTS.get(filename)
  if count is None:
    count = len(grain.ArrayRecordDataSource(filename))
    _ARRAYRECORD_RECORD_COUNTS[filename] = count
  return count


def _clear_arrayrecord_metadata_cache() -> None:
  """Clears process-local ArrayRecord manifest, file list, and record count caches."""
  _load_arrayrecord_manifest.cache_clear()
  _find_arrayrecord_files.cache_clear()
  _ARRAYRECORD_RECORD_COUNTS.clear()


class _ColocatedArrayRecordDatasetLoader:
  """Resolves ArrayRecord `FileInstruction`s across colocated hosts."""

  def __init__(
      self,
      get_ds_fn=None,
      data_file_pattern: str | None = None,
      mixture_config_path: str | None = None,
      hf_access_token: str | None = None,
      max_workers: int = 1,
      manifest_path: str | None = None,
  ):
    self._get_ds_fn = get_ds_fn
    self._data_file_pattern = data_file_pattern
    self._mixture_config_path = mixture_config_path
    self._hf_access_token = hf_access_token
    self._max_workers = max_workers
    self._manifest_path = manifest_path or None
    self._files_per_pattern: dict[str, tuple[str, ...]] | None = None
    self._unique_files: tuple[str, ...] = ()
    self._file_instructions: dict[str, tuple[_FileInstruction, ...]] | None = None

  def _list_pattern(self, pattern: str, manifest: dict[str, int] | None) -> tuple[str, ...]:
    if _parse_arrayrecord_slice(pattern) is not None:
      return (pattern,)
    if manifest is not None:
      files = _match_manifest_files(pattern, manifest)
      if files:
        return files
      max_logging.warning(f"No ArrayRecord manifest entries match {pattern}; listing and counting its files.")
    return _find_arrayrecord_files(pattern, hf_access_token=self._hf_access_token)

  def _count_file(self, filename: str, manifest: dict[str, int] | None) -> int:
    if manifest is not None and filename in manifest:
      return manifest[filename]
    return _count_arrayrecord_file(filename)

  def count_local_shards(self, shard_index: int, shard_count: int) -> tuple[int, int, int, list[int]]:
    """Lists pattern files locally and counts this host's shard slice."""
    _, patterns, _ = _parse_arrayrecord_patterns(self._data_file_pattern, self._mixture_config_path)
    unique_patterns = list(dict.fromkeys(patterns))
    if not unique_patterns:
      self._files_per_pattern = {}
      self._unique_files = ()
      return 0, 0, 0, []
    manifest = _load_arrayrecord_manifest(self._manifest_path) if self._manifest_path else None
    with futures.ThreadPoolExecutor(max_workers=self._max_workers) as executor:
      self._files_per_pattern = dict(
          zip(unique_patterns, executor.map(functools.partial(self._list_pattern, manifest=manifest), unique_patterns))
      )
      self._unique_files = tuple(sorted(set(itertools.chain.from_iterable(self._files_per_pattern.values()))))
      local_files = self._unique_files[shard_index::shard_count]
      local_counts = (
          list(executor.map(functools.partial(self._count_file, manifest=manifest), local_files)) if local_files else []
      )
    digest_payload = "\1".join(f"{pattern}\0" + "\0".join(files) for pattern, files in self._files_per_pattern.items())
    files_digest = zlib.crc32(digest_payload.encode("utf-8"))
    return len(self._unique_files), len(unique_patterns), files_digest, local_counts

  def set_shard_counts(self, counts: Sequence[int]) -> dict[str, tuple[_FileInstruction, ...]] | None:
    """Builds and returns per-pattern `_FileInstruction`s from combined shard counts."""
    if self._files_per_pattern is None:
      raise RuntimeError("count_local_shards must be called before set_shard_counts.")
    if len(counts) != len(self._unique_files):
      raise ValueError(f"Expected {len(self._unique_files)} shard counts, got {len(counts)}.")
    if not self._files_per_pattern:
      self._file_instructions = None
      return None
    _ARRAYRECORD_RECORD_COUNTS.update((filename, int(count)) for filename, count in zip(self._unique_files, counts))
    instruction_by_file = {
        filename: _make_file_instruction(filename, count) for filename, count in zip(self._unique_files, counts)
    }
    self._file_instructions = {
        pattern: tuple(instruction_by_file[filename] for filename in files)
        for pattern, files in self._files_per_pattern.items()
    }
    return self._file_instructions

  def __call__(self, **kwargs):
    """Invokes the wrapped dataset function with resolved file instructions."""
    if self._get_ds_fn is None:
      raise RuntimeError("get_ds_fn must be provided to call _ColocatedArrayRecordDatasetLoader.")
    return self._get_ds_fn(file_instructions=self._file_instructions, **kwargs)


def _resolve_local_manifest_instructions(
    data_file_pattern: str | None,
    manifest_path: str,
    *,
    mixture_config_path: str | None = None,
    hf_access_token: str | None = None,
    max_workers: int = 1,
) -> dict[str, tuple[_FileInstruction, ...]] | None:
  """Resolves `_FileInstruction`s locally using `manifest_path` for single-host / direct iterator calls."""
  loader = _ColocatedArrayRecordDatasetLoader(
      data_file_pattern=data_file_pattern,
      mixture_config_path=mixture_config_path,
      hf_access_token=hf_access_token,
      max_workers=max_workers,
      manifest_path=manifest_path,
  )
  _, _, _, counts = loader.count_local_shards(0, 1)
  return loader.set_shard_counts(counts)


# Status column of the first exchange in `resolve_arrayrecord_file_instructions`.
_COUNT_OK, _COUNT_NOT_LOADING, _COUNT_FAILED = 1, 0, -1


def _allgather_int64_rows(row: np.ndarray) -> np.ndarray:
  """Gathers one int64 row from every process; returns int64 `[process_count, len(row)]`."""
  gathered = multihost_utils.process_allgather(multihost_dataloading.pack_int64_rows(row))
  return multihost_dataloading.unpack_int64_rows(gathered)


def resolve_arrayrecord_file_instructions(
    data_file_pattern: str | None,
    process_indices: Sequence[int],
    *,
    mixture_config_path: str | None = None,
    hf_access_token: str | None = None,
    max_workers: int = 1,
    manifest_path: str | None = None,
) -> dict[str, tuple[_FileInstruction, ...]] | None:
  """Counts ArrayRecord records once across the data-loading processes and shares the counts.

  Without this, `grain.ArrayRecordDataSource` opens every file on every data-loading process to read its record
  count before the data is split between them. Here loading process `h` of `process_indices` lists the files and
  counts only `files[h::len(process_indices)]`, and the counts are exchanged with two `process_allgather` calls.

  It is a collective: every process must call it, in the same order, also the ones that do not load data. Those
  never list or open dataset files. A failure on any process makes every process raise, so no process is left
  waiting in a collective.

  Args:
    data_file_pattern: `grain_train_files` or `grain_eval_files`, possibly a `pattern,weight;...` mixture.
    process_indices: The processes that load data.
    mixture_config_path: Optional mixture JSON, read only by loading processes.
    hf_access_token: Token for `hf://` patterns.
    max_workers: Threads for listing and counting.
    manifest_path: Optional JSON `{shard_path: num_records}` manifest to avoid listing/opening shards.

  Returns:
    Per-pattern `_FileInstruction`s on loading processes, for `get_datasets(file_instructions=...)`; `None` on
    other processes, and on every process when there is no pattern.

  Raises:
    ValueError: On every process, if a loading process failed to list or count, or the loading processes saw
      different file lists.
  """
  start = time.perf_counter()
  # Every process must see the same loading processes in the same order to agree on who counts which files.
  loaders = sorted(set(process_indices))
  if not loaders:
    return None
  process = jax.process_index()
  loading = process in loaders
  shard_count = len(loaders)
  shard_index = loaders.index(process) if loading else -1
  loader = _ColocatedArrayRecordDatasetLoader(
      data_file_pattern=data_file_pattern,
      mixture_config_path=mixture_config_path,
      hf_access_token=hf_access_token,
      max_workers=max_workers,
      manifest_path=manifest_path,
  )

  error = None
  meta = np.full(6, -1, dtype=np.int64)
  local_counts: list[int] = []
  if loading:
    try:
      num_files, num_patterns, files_digest, local_counts = loader.count_local_shards(shard_index, shard_count)
      meta[:] = (_COUNT_OK, num_files, num_patterns, files_digest, shard_index, shard_count)
    except Exception as e:  # pylint: disable=broad-exception-caught
      # Raised below, after the exchange, so that the other processes do not wait for this one.
      error = e
      meta[0] = _COUNT_FAILED
  else:
    meta[0] = _COUNT_NOT_LOADING

  metas = _allgather_int64_rows(meta)
  failed = [p for p, row in enumerate(metas) if row[0] == _COUNT_FAILED]
  if failed:
    raise ValueError(f"ArrayRecord shard counting failed on process(es) {failed}.") from error
  ok_rows = metas[:, 0] == _COUNT_OK
  loading_metas = metas[ok_rows]
  if len(loading_metas) == 0:
    return None
  if not (np.all(loading_metas[:, 1] == loading_metas[0, 1]) and np.all(loading_metas[:, 3] == loading_metas[0, 3])):
    raise ValueError("Loading hosts resolved inconsistent shard file lists.")
  # The second exchange sizes its rows by the host count, so hosts that disagree on it cannot take part.
  if np.any(loading_metas[:, 5] != loading_metas[0, 5]):
    raise ValueError(f"Loading hosts reported different host counts: {sorted(set(loading_metas[:, 5].tolist()))}.")
  num_files = int(loading_metas[0, 1])
  if num_files == 0:
    return None

  max_local = -(-num_files // shard_count)
  row = np.full(5 + max_local, -1, dtype=np.int64)
  if loading:
    row[:5] = meta[1:]
    row[5 : 5 + len(local_counts)] = local_counts
  rows = _allgather_int64_rows(row)[ok_rows]
  counts, num_patterns = multihost_dataloading.combine_shard_count_rows(rows, host_label="loading hosts")
  if not loading:
    return None
  file_instructions = loader.set_shard_counts(counts.tolist())
  if shard_index == 0:
    max_logging.log(
        f"Counted {int(counts.sum())} records across {num_files} files ({num_patterns} pattern(s))"
        f" across {shard_count} loading hosts in {time.perf_counter() - start:.1f}s"
    )
  return file_instructions


def _apply_mapdataset_transforms(
    dataset,
    shuffle,
    shuffle_seed,
    num_epoch,
    dataloading_host_index,
    dataloading_host_count,
    grain_num_threads,
    grain_prefetch_buffer_size,
    elastic=False,
):
  """Apply standard shuffle, repeat, shard, and iter conversion transforms.

  When `elastic` is True, sharding and conversion to IterDataset are
  skipped so that the resulting MapDataset can be fed to `ElasticIterator`,
  which performs sharding and batching internally.
  """
  if shuffle:
    dataset = dataset.shuffle(seed=shuffle_seed)
  dataset = dataset.repeat(num_epoch)
  if elastic:
    return dataset
  dataset = dataset[dataloading_host_index::dataloading_host_count]  # sharding
  dataset = dataset.to_iter_dataset(
      read_options=grain.ReadOptions(
          num_threads=grain_num_threads,
          prefetch_buffer_size=grain_prefetch_buffer_size,
      )
  )
  return dataset


# Soft warning on concurrent `InterleaveIterDataset` (`ThreadPrefetchIterDataset`) reader threads per host process
# (`num_components * ceil(num_shards / dataloading_host_count)`): guards thread, GIL, and reader overhead.
_ELASTIC_INTERLEAVE_THREAD_WARNING = 256


def _make_elastic_virtual_shards(
    dataset,
    num_shards,
    dataloading_host_count,
    grain_num_threads,
    grain_prefetch_buffer_size,
):
  """Splits `dataset` into `num_shards` virtual shards `[k::num_shards]` inside an `InterleaveIterDataset`.

  `ElasticIterator` checkpoints each virtual shard independently so runs can resize up to `num_shards` hosts.
  Setting `cycle_length` to cover all of a host's shards advances them round-robin so finite shards exhaust
  together (otherwise Grain 0.2.19 restores finished shards incorrectly on resize). `shard_buffer >= 1` avoids
  Grain's unbounded-queue default of 0.
  """
  if num_shards < dataloading_host_count:
    raise ValueError(
        f"grain_elastic_num_shards ({num_shards}) must be at least the number of data-loading shards"
        f" ({dataloading_host_count}); every data-loading shard needs at least one virtual shard."
    )
  cycle_length = math.ceil(num_shards / dataloading_host_count)
  # The interleave's queue for each shard; Grain treats a queue size of 0 as unbounded, so keep at least 1.
  shard_buffer = max(1, math.ceil(grain_prefetch_buffer_size / cycle_length))
  # Reader threads beyond the interleave's own thread per shard, each with a buffer beside the interleave's queue.
  pool_buffer = shard_buffer - 1
  pool_threads = min(grain_num_threads // cycle_length - 1, pool_buffer)
  if pool_threads > 0:
    read_options = grain.ReadOptions(num_threads=pool_threads, prefetch_buffer_size=pool_buffer)
    iter_buffer_size = 1
  else:
    read_options = grain.ReadOptions(num_threads=0, prefetch_buffer_size=0)
    iter_buffer_size = shard_buffer
  shards = [dataset[k::num_shards].to_iter_dataset(read_options=read_options) for k in range(num_shards)]
  return grain.experimental.InterleaveIterDataset(
      shards,
      cycle_length=cycle_length,
      num_make_iter_threads=0,
      make_iter_buffer_size=0,
      iter_buffer_size=iter_buffer_size,
  )


def _warn_if_many_interleave_threads(num_components, num_shards, dataloading_host_count):
  """Warns when the virtual-shard interleaves of `get_datasets` start many threads on each data-loading shard."""
  threads = num_components * math.ceil(num_shards / dataloading_host_count)
  if threads > _ELASTIC_INTERLEAVE_THREAD_WARNING:
    max_logging.warning(
        f"grain_elastic_num_shards={num_shards} over {dataloading_host_count} data-loading shards gives each"
        f" data-loading shard {threads} interleave threads ({num_components} dataset(s) x"
        f" {math.ceil(num_shards / dataloading_host_count)} virtual shards each), above"
        f" {_ELASTIC_INTERLEAVE_THREAD_WARNING}. Set grain_elastic_num_shards close to the largest number of"
        " data-loading shards the run uses."
    )


def _mix_iter_datasets(
    dataset_list,
    weights,
    names,
    shuffle,
    shuffle_seed,
    num_epoch,
    dataloading_host_index,
    dataloading_host_count,
    grain_num_threads,
    grain_prefetch_buffer_size,
    elastic_num_shards=0,
):
  """Transforms and mixes component MapDatasets with ``IterDataset.mix`` using budgeted ReadOptions.

  ``grain_num_threads`` and ``grain_prefetch_buffer_size`` are partitioned across mixture components by normalized
  weight (using ``math.ceil`` so positive budgets allocate at least one reader thread and prefetch slot per component,
  capping ``num_threads`` at ``prefetch_buffer_size``, and preserving ``0`` when prefetching is disabled).

  With ``elastic_num_shards > 0`` (grain's ``ElasticIterator`` over an IterDataset), each component is left unsharded
  and split into that many virtual shards instead (see ``_make_elastic_virtual_shards``), so that every component has
  the same number of shards and the iterator shards them itself (interleave starts virtual-shard threads even when
  ``grain_num_threads == 0``).
  """
  total_weight = sum(weights)
  normalized_weights = [weight / total_weight for weight in weights]

  transformed = []
  for ds, w in zip(dataset_list, normalized_weights):
    comp_buffer = math.ceil(round(grain_prefetch_buffer_size * w, 9))
    comp_threads = min(math.ceil(round(grain_num_threads * w, 9)), comp_buffer)
    if elastic_num_shards:
      ds = _apply_mapdataset_transforms(
          ds,
          shuffle,
          shuffle_seed,
          num_epoch,
          dataloading_host_index,
          dataloading_host_count,
          comp_threads,
          comp_buffer,
          elastic=True,
      )
      transformed.append(
          _make_elastic_virtual_shards(ds, elastic_num_shards, dataloading_host_count, comp_threads, comp_buffer)
      )
      continue
    transformed.append(
        _apply_mapdataset_transforms(
            ds,
            shuffle,
            shuffle_seed,
            num_epoch,
            dataloading_host_index,
            dataloading_host_count,
            comp_threads,
            comp_buffer,
        )
    )

  # Use IterDataset.mix instead of MapDataset.mix in order to have per-mixture component checkpoints
  # for supporting changing the mixture after checkpointing.
  if names is not None:
    datasets_dict = dict(zip(names, transformed))
    weights_dict = dict(zip(names, normalized_weights))
    return grain.IterDataset.mix(datasets_dict, weights_dict)
  return grain.IterDataset.mix(transformed, normalized_weights)


def _build_dataset_config(config, num_samples=None, seed=1234, split_ratio=None, split_index=0, batch_size=None):
  """Build the configuration used by the Megatron-compatible data sources.

  `batch_size` is the replica's global batch per step; with several data replicas per process it sets the blend
  window (the step batch of all replicas) that keeps each replica's share of an mmap_npy blend mixed.
  """
  if config.grain_file_type not in ("mmap", "mmap_npy"):
    return None
  _, num_replicas = input_pipeline_utils.get_data_replica(config)
  return MMapDatasetConfig(
      max_target_length=config.max_target_length,
      eod_id=config.mmap_eod_id,
      mmap_split_sentences=config.mmap_split_sentences,
      blend_cache_dir=config.blend_cache_dir,
      blend_index_dir=config.blend_index_dir,
      num_samples=num_samples,
      seed=seed,
      split_ratio=split_ratio,
      split_index=split_index,
      blend_shard_window=batch_size * num_replicas if batch_size and num_replicas > 1 else None,
  )


def _make_mmap_multiprocessing_options(dataset, config, grain_worker_count, grain_per_worker_buffer_size):
  """Return Grain multiprocessing options without changing dataset ordering."""
  if grain_worker_count == -1:
    return grain.experimental.pick_performance_config(
        ds=dataset, ram_budget_mb=config.grain_ram_budget_mb, max_workers=None, max_buffer_size=None
    ).multiprocessing_options
  return grain.MultiprocessingOptions(num_workers=grain_worker_count, per_worker_buffer_size=grain_per_worker_buffer_size)


def get_datasets(
    data_file_pattern,
    data_file_type,
    shuffle,
    shuffle_seed,
    shuffle_buffer_size,
    num_epoch,
    dataloading_host_index,
    dataloading_host_count,
    grain_worker_count,
    grain_num_threads,
    grain_prefetch_buffer_size,
    grain_data_source_max_workers,
    mixture_config_path=None,
    elastic=False,
    hf_access_token=None,
    dataset_config=None,
    split="train",
    grain_index_storage_option=None,
    file_instructions=None,
    elastic_num_shards=0,
    elastic_auto_slice_counts=None,
):
  """Load a Grain dataset for the selected ``grain_file_type``.

  With ``elastic=True`` the dataset is left unsharded for grain's ``ElasticIterator``: a single ArrayRecord source is
  returned as a MapDataset (one global index), unless ``elastic_num_shards > 0``, which splits it into that many
  virtual shards inside an ``InterleaveIterDataset`` (needed when an IterDataset transformation such as packing
  follows). ArrayRecord mixtures under ``elastic=True`` require ``elastic_num_shards > 0``.

  ``elastic_auto_slice_counts=(live_slices, total_slices)`` instead sizes the virtual shards from this host's view, for
  colocated Python hosts: ``total_slices`` times the data-loading hosts per live slice.
  """
  if elastic and not elastic_num_shards and elastic_auto_slice_counts is not None:
    live_slices, total_slices = elastic_auto_slice_counts
    elastic_num_shards = total_slices * math.ceil(dataloading_host_count / live_slices)
    if dataloading_host_index == 0:
      max_logging.log(f"Auto-computed grain_elastic_num_shards={elastic_num_shards}.")
  if data_file_type == "arrayrecord":
    # Helper function to find files, create data source, and wrap in MapDataset
    def create_dataset_from_pattern(pattern):
      if file_instructions is not None:
        files = file_instructions[pattern]
      elif _parse_arrayrecord_slice(pattern) is not None:
        files = [pattern]  # `ArrayRecordDataSource` reads `filename[start:end]` without opening the file.
      else:
        files = find_data_files(pattern, hf_access_token=hf_access_token)
      reader_options = (
          {"index_storage_option": grain_index_storage_option} if grain_index_storage_option is not None else None
      )
      source = grain.ArrayRecordDataSource(files, reader_options=reader_options)
      return grain.MapDataset.source(source)

    names, patterns, weights = _parse_arrayrecord_patterns(data_file_pattern, mixture_config_path)
    # Handle weighted mixtures (named via mixture_config_path or unnamed ';'-separated patterns)
    if weights is not None:
      if elastic:
        if not elastic_num_shards:
          raise ValueError(
              "grain_use_elastic_iterator=True with a dataset mixture requires grain_elastic_num_shards > 0, so that"
              " every mixture component is split into the same number of virtual shards."
          )
        _warn_if_many_interleave_threads(len(patterns), elastic_num_shards, dataloading_host_count)
      # Parallelize file finding (globbing), data source creation, and dataset wrapping.
      # File finding and source creation are I/O-bound operations that release the GIL.
      with futures.ThreadPoolExecutor(max_workers=grain_data_source_max_workers) as executor:
        dataset_list = list(executor.map(create_dataset_from_pattern, patterns))

      return _mix_iter_datasets(
          dataset_list,
          weights,
          names,
          shuffle,
          shuffle_seed,
          num_epoch,
          dataloading_host_index,
          dataloading_host_count,
          grain_num_threads,
          grain_prefetch_buffer_size,
          elastic_num_shards=elastic_num_shards if elastic else 0,
      )
    else:
      # Single pattern case - no need for parallelization
      dataset = create_dataset_from_pattern(patterns[0] if patterns else data_file_pattern)
      dataset = _apply_mapdataset_transforms(
          dataset,
          shuffle,
          shuffle_seed,
          num_epoch,
          dataloading_host_index,
          dataloading_host_count,
          grain_num_threads,
          grain_prefetch_buffer_size,
          elastic=elastic,
      )
      if elastic and elastic_num_shards:
        _warn_if_many_interleave_threads(1, elastic_num_shards, dataloading_host_count)
        dataset = _make_elastic_virtual_shards(
            dataset, elastic_num_shards, dataloading_host_count, grain_num_threads, grain_prefetch_buffer_size
        )
      return dataset
  elif data_file_type in ("tfrecord", "parquet"):
    data_files = find_data_files(data_file_pattern, hf_access_token=hf_access_token)
    file_slice, files_per_host, row_shard = input_pipeline_utils.compute_file_sharding(
        len(data_files), dataloading_host_index, dataloading_host_count
    )
    if len(data_files) < dataloading_host_count:
      max_logging.warning(
          f"Data shard count ({len(data_files)}) < host count ({dataloading_host_count}). "
          f"Each shard will be read by at most {math.ceil(dataloading_host_count / len(data_files))} hosts. "
          f"Concurrent reading by multiple hosts may cause slow down."
      )
    if grain_worker_count > files_per_host:
      raise ValueError(
          f"grain_worker_count ({grain_worker_count}) exceeds the number of {data_file_type} files "
          f"per host ({files_per_host}). "
          f"Lower grain_worker_count to at most {files_per_host}."
      )
    dataset = grain.MapDataset.source(data_files)
    if shuffle:
      dataset = dataset.shuffle(seed=shuffle_seed)
    dataset = dataset.repeat(num_epoch)
    dataset = dataset[file_slice]
    if data_file_type == "tfrecord":
      dataset = dataset.map(input_pipeline_utils.make_tfrecord_iter_dataset)  # pyrefly: ignore[missing-attribute]
    else:
      dataset = dataset.map(  # pyrefly: ignore[missing-attribute]
          functools.partial(
              input_pipeline_utils.make_parquet_iter_dataset,
              hf_access_token=hf_access_token,
          )
      )
    cycle_length = min(files_per_host, grain_num_threads)
    dataset = grain.experimental.InterleaveIterDataset(dataset, cycle_length=cycle_length)
    if row_shard is not None:
      dataset = input_pipeline_utils.IndexShardIterDataset(dataset, host_index=row_shard[0], host_count=row_shard[1])
    if shuffle:
      dataset = grain.experimental.WindowShuffleIterDataset(dataset, window_size=shuffle_buffer_size, seed=shuffle_seed)
    return dataset
  elif data_file_type == "mmap":
    if elastic:
      raise ValueError("grain_use_elastic_iterator is not supported for mmap datasets.")
    return get_mmap_dataset(
        data_file_pattern,
        dataset_config.mmap_split_sentences,
        dataset_config.max_target_length,
        dataset_config.eod_id,
        shuffle,
        shuffle_seed,
        num_epoch,
        dataloading_host_index,
        dataloading_host_count,
        grain_num_threads,
        grain_prefetch_buffer_size,
        apply_transforms=_apply_mapdataset_transforms,
    )
  elif data_file_type == "mmap_npy":
    if elastic:
      raise ValueError("grain_use_elastic_iterator is not supported for mmap_npy datasets.")
    return get_mmap_npy_dataset(
        data_file_pattern,
        dataset_config.mmap_split_sentences,
        dataset_config.max_target_length,
        dataset_config.eod_id,
        num_epoch,
        dataloading_host_index,
        dataloading_host_count,
        grain_num_threads,
        grain_prefetch_buffer_size,
        dataset_config.blend_cache_dir or None,
        dataset_config.blend_index_dir or None,
        split,
        apply_transforms=_apply_mapdataset_transforms,
        num_samples=dataset_config.num_samples,
        seed=dataset_config.seed,
        split=dataset_config.split_ratio,
        split_index=dataset_config.split_index,
        blend_shard_window=dataset_config.blend_shard_window,
    )
  else:
    raise ValueError(
        f"grain pipeline supports (arrayrecord, tfrecord, parquet, mmap, mmap_npy) as grain_file_type, "
        f"but got {data_file_type}"
    )


def _mmap_pretrain_pipeline(
    dataset,
    config,
    text_column,
    grain_worker_count,
    grain_per_worker_buffer_size,
    is_eval: bool = False,
):
  """Pretrain pipeline for Megatron-compatible mmap / mmap_npy pre-tokenized formats."""
  # Match Megatron's EOD, position, and loss semantics.
  eod_id = config.mmap_eod_id
  is_npy = config.grain_file_type == "mmap_npy"

  # Split or rekey
  if is_npy:
    # MegatronNpyDataSource returns seq_length+1 tokens; split into
    # inputs[:-1] / targets[1:] with EOD-aware segmentation.
    dataset = dataset.map(
        input_pipeline_utils.MegatronSplitInputsTargets(
            eod_id=eod_id,
            reset_attention_mask=config.reset_attention_mask,
            eod_mask_loss=config.eod_mask_loss,
            min_segment_length=input_pipeline_utils.megatron_min_segment_length(config),
        )
    )
  else:
    data_columns = ("inputs", "targets")
    rekey_dict = {col: text_column for col in data_columns}
    dataset = dataset.map(input_pipeline_utils.Rekey(rekey_dict))
    # Samples are already exactly max_target_length with EOD tokens between
    # documents.  Generate doc-boundary-aware segmentation, skip packing.
    dataset = dataset.map(
        input_pipeline_utils.GenerateDocSegmentIds(
            eod_id=eod_id,
            reset_attention_mask=config.reset_attention_mask,
            eod_mask_loss=config.eod_mask_loss,
            min_segment_length=input_pipeline_utils.megatron_min_segment_length(config),
        )
    )

  batch_size = data_processing_utils.get_local_batch_size(config, is_eval=is_eval)

  mp_options = _make_mmap_multiprocessing_options(dataset, config, grain_worker_count, grain_per_worker_buffer_size)

  # mmap_npy: mp_prefetch BEFORE batch to preserve sample ordering in
  # blend-then-shard.  Grain's mp_prefetch does per-worker sharding; placing
  # it before batch ensures each worker processes a contiguous chunk and the
  # round-robin interleaver reconstructs global order.
  if is_npy:
    dataset = dataset.mp_prefetch(mp_options)

  batch_fn = functools.partial(grain.experimental.batch_and_pad, batch_size=batch_size, pad_value=eod_id)
  dataset = dataset.batch(batch_size, batch_fn=batch_fn)

  # mmap: shift needed (Rekey produced identical inputs/targets);
  # mmap_npy: skip (MegatronSplitInputsTargets already split).
  if not is_npy:
    if not config.eod_mask_loss:
      max_logging.log(
          "WARNING: mmap mode with eod_mask_loss=False uses mmap_eod_id as both "
          "padding and EOD sentinel. ShiftData will zero targets_segmentation "
          "at all EOD positions, effectively masking EOD from loss regardless "
          "of eod_mask_loss. Use mmap_npy mode for correct eod_mask_loss=False behavior."
      )
    dataset = dataset.map(input_pipeline_utils.ShiftData(ignored_ids=[eod_id], axis=1))
    dataset = dataset.mp_prefetch(mp_options)

  return dataset


def pretrain_preprocessing_pipeline(
    dataset,
    config,
    data_columns,
    tokenize,
    grain_worker_count,
    grain_per_worker_buffer_size,
    elastic: bool = False,
    is_eval: bool = False,
    local_batch_size: int | None = None,
):
  """Use grain pipeline to pre-process the dataset and return iterators for pretrain

  When `elastic` is True, leaves the output unbatched and without multiprocessing for grain's `ElasticIterator`.
  `local_batch_size` overrides the per-host batch size; `_make_elastic_iterator` passes the most real rows each host
  reads per step from `ElasticIterator`, which sets the number of packing bins.
  """
  if config.grain_file_type in ("mmap", "mmap_npy"):
    assert len(data_columns) == 1, (
        f"grain_file_type={config.grain_file_type!r} requires exactly one pre-tokenized "
        f"text column, got {data_columns}"
    )
    return _mmap_pretrain_pipeline(
        dataset, config, data_columns[0], grain_worker_count, grain_per_worker_buffer_size, is_eval=is_eval
    )

  is_offline = getattr(config, "is_offline_distillation", False)

  columns_to_parse = list(data_columns)
  if is_offline:
    columns_to_parse.extend(["top_k_logits", "top_k_indices"])

  dataset = data_processing_utils.parse_and_keep_features(dataset, config, columns_to_parse, tokenize)

  assert len(data_columns) == 1
  text_column = data_columns[0]

  tokenizer_model, pad_id = data_processing_utils.get_tokenizer_and_pad_id(config)

  if tokenize:
    if config.use_truncation:
      dataset = dataset.map(grain_tokenizer.TokenizeAndTrim(text_column, config.max_target_length, tokenizer_model))
    else:
      dataset = dataset.apply(grain_tokenizer.TokenizeAndChunk(text_column, config.max_target_length, tokenizer_model))

  pipeline_columns = ["inputs", "targets"]
  rekey_dict = {col: text_column for col in pipeline_columns}

  dataset = dataset.map(input_pipeline_utils.Rekey(rekey_dict, keep_old_keys=is_offline))

  if is_offline:
    pipeline_columns.extend(["top_k_logits", "top_k_indices"])

  batch_size = (
      local_batch_size
      if local_batch_size is not None
      else data_processing_utils.get_local_batch_size(config, is_eval=is_eval)
  )
  dataset = data_processing_utils.format_and_batch(
      dataset, config, batch_size, pad_id, tuple(pipeline_columns), tokenizer_model, elastic=elastic
  )

  dataset = data_processing_utils.apply_multiprocessing_and_prefetch(
      dataset, config, grain_worker_count, grain_per_worker_buffer_size, elastic=elastic
  )
  return dataset


def dpo_preprocessing_pipeline(
    dataset,
    config,
    data_columns,
    tokenize,
    grain_worker_count,
    grain_per_worker_buffer_size,
    elastic: bool = False,
    is_eval: bool = False,
):
  """Use grain to pre-process the dataset and return iterators for dpo fine-tuning"""
  dataset = data_processing_utils.parse_and_keep_features(dataset, config, data_columns, tokenize)
  tokenizer_model, pad_id = data_processing_utils.get_tokenizer_and_pad_id(config)

  if tokenize:
    dataset = dataset.map(grain_tokenizer.TokenizeAndTrim(data_columns, config.max_target_length, tokenizer_model))

  # Renames arbitrary DPO columns and performs DPO-aware padding.
  dataset = dataset.map(
      dpo_utils.DPODataFormatting(
          pad_id=pad_id,
          max_target_length=config.max_target_length,
          data_column_names=data_columns,
          max_prompt_length=config.dpo.max_prompt_length,
      )
  )

  batch_size = data_processing_utils.get_local_batch_size(config, is_eval=is_eval)
  if elastic:
    # ElasticIterator batches internally, so return the pre-batch dataset.
    pass
  else:
    batch_fn = functools.partial(grain.experimental.batch_and_pad, batch_size=batch_size, pad_value=pad_id)
    dataset = dataset.batch(batch_size, batch_fn=batch_fn)

  dataset = data_processing_utils.apply_multiprocessing_and_prefetch(
      dataset, config, grain_worker_count, grain_per_worker_buffer_size, elastic=elastic
  )
  return dataset


def _format_chat_template_grain(element, data_columns, tokenizer_model, model_name=None):
  """Grain-compatible mapping function to format raw columns into conversational messages."""
  # Convert raw columns to conversational messages
  if "messages" in data_columns:
    messages = element["messages"]
  elif set(data_columns) == {"prompt", "completion"}:
    messages = [
        {"role": "user", "content": element["prompt"]},
        {"role": "assistant", "content": element["completion"]},
    ]
  elif set(data_columns) == {"question", "answer"}:
    messages = [
        {"role": "user", "content": element["question"]},
        {"role": "assistant", "content": element["answer"]},
    ]
  else:
    # Fallback if it's already a single string
    messages = element[data_columns[0]]

  assert all(
      hasattr(m, "__contains__")
      and "role" in m
      and any(k in m for k in ("content", "tool_calls", "reasoning_content", "content_blocks"))
      for m in messages
  ), ("SFT requires a conversational format. Expected dicts with 'role' and content/tool_calls, " f"but got: {messages}")

  # Assign the standardized messages back to the primary column
  element[data_columns[0]] = messages

  return input_pipeline_utils.apply_chat_template(
      element, tokenizer_model=tokenizer_model, data_column_name=data_columns[0], model_name=model_name
  )


def _tokenize_sft_chunks(element, text_column_name, tokenizer_model):
  """Tokenize each chunk individually without truncating."""
  text_chunks = element[text_column_name]
  element[text_column_name] = [tokenizer_model.encode(chunk) for chunk in text_chunks]
  return element


def sft_preprocessing_pipeline(
    dataset,
    config,
    data_columns,
    tokenize,
    grain_worker_count,
    grain_per_worker_buffer_size,
    elastic: bool = False,
    is_eval: bool = False,
    local_batch_size: int | None = None,
):
  """Use grain pipeline to pre-process the dataset and return iterators for sft fine-tuning"""
  dataset = data_processing_utils.parse_and_keep_features(dataset, config, data_columns, tokenize)

  # Chunks are tokenized one by one and the chat template already emits BOS/EOS, so the tokenizer
  # must not add them to every chunk (same as the HF SFT path and vision SFT below).
  tokenizer_model, pad_id = data_processing_utils.get_tokenizer_and_pad_id(config, add_bos=False, add_eos=False)
  base_tokenizer_model = tokenizer_model

  tokenizer_model = getattr(tokenizer_model, "tokenizer", tokenizer_model)
  if input_pipeline_utils.fix_pad_token_if_needed(tokenizer_model):
    pad_id = tokenizer_model.pad_token_id
    if hasattr(base_tokenizer_model, "pad_id"):
      base_tokenizer_model.pad_id = pad_id

  data_processing_utils.validate_and_configure_sft_columns(
      data_columns, tokenizer_model, getattr(config, "chat_template", None)
  )

  dataset = dataset.map(
      functools.partial(
          _format_chat_template_grain,
          data_columns=data_columns,
          tokenizer_model=tokenizer_model,
          model_name=getattr(config, "model_name", None),
      )
  )

  if tokenize:
    dataset = dataset.map(
        functools.partial(
            _tokenize_sft_chunks,
            text_column_name=data_columns[0],
            tokenizer_model=tokenizer_model,
        )
    )

  dataset = dataset.map(
      input_pipeline_utils.SFTPromptMasking(
          text_column_name=data_columns[0],
          completion_only=config.sft_train_on_completion_only,
          max_target_length=config.max_target_length,
          unk_id=pad_id,
      )
  )
  data_columns = ("inputs", "targets")

  batch_size = (
      local_batch_size
      if local_batch_size is not None
      else data_processing_utils.get_local_batch_size(config, is_eval=is_eval)
  )
  dataset = data_processing_utils.format_and_batch(
      dataset, config, batch_size, pad_id, data_columns, base_tokenizer_model, elastic=elastic
  )
  dataset = data_processing_utils.apply_multiprocessing_and_prefetch(
      dataset, config, grain_worker_count, grain_per_worker_buffer_size, elastic=elastic
  )
  return dataset


def _sft_media_columns(config, image_column, audio_column):
  """Resolves `(image_column, audio_column)` for multimodal SFT based on the model's towers."""
  has_vision = mm_processor._get_vision_block(config) is not None  # pylint: disable=protected-access
  resolved_image = image_column if has_vision else None
  resolved_audio = audio_column if config.use_audio and not has_vision else None
  return resolved_image, resolved_audio


def vision_sft_preprocessing_pipeline(
    dataset,
    config,
    data_columns,
    image_column=None,
    audio_column=None,
    tokenize: bool = True,
    grain_worker_count: int = 0,
    grain_per_worker_buffer_size: int = 1,
    elastic: bool = False,
    is_eval: bool = False,
):
  """Use grain pipeline to pre-process dataset and return iterators for multimodal SFT fine-tuning."""
  if elastic:
    raise ValueError(
        "ElasticIterator is not supported yet for multimodal SFT because post-batch "
        "transformations (like folding images) cannot be easily applied to the iterator."
    )
  assert len(data_columns) == 2, f"Need two data_columns for query and response, received {data_columns=}"
  text_columns = list(data_columns)

  if image_column is None and audio_column is None:
    image_column = getattr(config, "train_image_column", "image")

  if config.default_prompt and config.grain_file_type not in ("arrayrecord", "tfrecord"):
    dataset = dataset.map(
        input_pipeline_utils.AddDefaultPromptIfMissing(
            prompt_column=text_columns[0],
            default_prompt=config.default_prompt,
        )
    )

  columns_to_parse = list(text_columns)
  if image_column:
    columns_to_parse += list(image_column) if isinstance(image_column, (list, tuple)) else [image_column]
  if audio_column:
    columns_to_parse.append(audio_column)

  dataset = data_processing_utils.parse_and_keep_features(dataset, config, columns_to_parse, tokenize=tokenize)

  # If multiple image columns are provided, merge them into a single 'images' column.
  if image_column:
    if isinstance(image_column, (list, tuple)):
      dataset = dataset.map(
          functools.partial(
              input_pipeline_utils.merge_image_columns,
              image_columns=list(image_column),
              max_num_images_per_example=config.max_num_images_per_example,
          )
      )
      image_column = "images"
    elif image_column != "images":
      dataset = dataset.map(input_pipeline_utils.Rekey({"images": image_column}))
  if audio_column and audio_column != "audios":
    dataset = dataset.map(input_pipeline_utils.Rekey({"audios": audio_column}))

  dataset = dataset.map(
      functools.partial(
          input_pipeline_utils.reformat_prompt,
          column=text_columns[0],
          image_placeholder=config.image_placeholder,
          model_name=config.model_name,
          audio_placeholder=config.audio_placeholder,
      )
  )
  dataset = dataset.map(
      functools.partial(
          input_pipeline_utils.reformat_response,
          column=text_columns[1],
          model_name=config.model_name,
      )
  )

  if image_column:
    dataset = dataset.map(
        functools.partial(
            input_pipeline_utils.pre_process_image_sft,
            image_column="images",
            config=config,
        )
    )
  if audio_column:
    dataset = dataset.map(
        functools.partial(
            input_pipeline_utils.pre_process_audio_sft,
            config=config,
        )
    )

  # In multimodal SFT, prompt and response reformatting steps already handle special tokens (BOS/EOS).
  # Therefore, we explicitly disable add_bos and add_eos in the tokenizer to avoid duplicate tokens.
  tokenizer_model, pad_id = data_processing_utils.get_tokenizer_and_pad_id(config, add_bos=False, add_eos=False)

  if tokenize:
    dataset = dataset.map(grain_tokenizer.TokenizeAndTrim(text_columns, config.max_target_length, tokenizer_model))

  # Formats that leave BOS to the token ids (Gemma 3) need it added back to the prompt.
  if mm_processor.reformatted_prompt_needs_bos(config.model_name):
    dataset = dataset.map(
        functools.partial(
            input_pipeline_utils.prepend_bos,
            column_name=text_columns[0],
            bos_id=tokenizer_model.bos_id,
        )
    )

  media_columns = tuple(col for col, enabled in (("images", image_column), ("audios", audio_column)) if enabled)
  for media_column in media_columns:
    dataset = dataset.map(
        functools.partial(
            input_pipeline_utils.prepare_text_for_image_fusion,
            column_name=text_columns[0],
            config=config,
            media_column=media_column,
        )
    )

  dataset = dataset.map(
      input_pipeline_utils.SFTPromptMaskingVision(
          query_column=text_columns[0],
          response_column=text_columns[1],
          max_target_length=config.max_target_length,
          pad_id=pad_id,
          media_columns=media_columns,
      )
  )

  dataset = dataset.map(
      input_pipeline_utils.PadOrTrimToMaxLength(
          config.max_target_length,
          pad_id,
          config=config,
          max_num_images_per_example=config.max_num_images_per_example,
      )
  )

  if image_column:
    dataset = dataset.map(input_pipeline_utils.ExtractImagesAndMasks())
  if audio_column:
    dataset = dataset.map(input_pipeline_utils.ExtractAudios())

  batch_size = data_processing_utils.get_local_batch_size(config, is_eval=is_eval)
  if not is_eval and config.use_tunix_gradient_accumulation:
    batch_size = batch_size // config.gradient_accumulation_steps

  dataset = dataset.batch(batch_size, drop_remainder=True)
  if image_column:
    dataset = dataset.map(input_pipeline_utils.FoldImagesIntoBatch(model_name=config.model_name, config=config))
  if config.use_mrope:
    dataset = dataset.map(
        input_pipeline_utils.ComputeQwen3OmniPositions(
            data_column="inputs",
            spatial_merge_size=config.spatial_merge_size_for_vit,
            position_id_per_seconds=config.position_id_per_seconds,
            use_audio_in_video=getattr(config, "use_audio_in_video", False),
            config=config,
            keep_aux_fields=False,  # drop aux to match train shape
        )
    )

  if hasattr(dataset, "to_iter_dataset"):
    dataset = dataset.to_iter_dataset()

  dataset = dataset.map(input_pipeline_utils.ShiftData(ignored_ids=[pad_id], axis=1))
  dataset = data_processing_utils.apply_multiprocessing_and_prefetch(
      dataset, config, grain_worker_count, grain_per_worker_buffer_size, elastic=elastic
  )
  return dataset


def _get_pipeline_fn(config):
  """Returns the appropriate preprocessing pipeline function based on config."""
  if config.use_sft and config.use_multimodal:
    return vision_sft_preprocessing_pipeline
  if config.use_dpo:
    return dpo_preprocessing_pipeline
  if config.use_sft:
    return sft_preprocessing_pipeline
  return pretrain_preprocessing_pipeline


class _PaddedBatchMapDataset(grain.MapDataset):
  """Pads each `logical_batch_size` step with zero-filled elements up to `physical_batch_size`."""

  _MUTATES_ELEMENT_SPEC = False

  def __init__(self, parent: grain.MapDataset, logical_batch_size: int, physical_batch_size: int):
    super().__init__(parent)
    self._logical_batch_size = logical_batch_size
    self._physical_batch_size = physical_batch_size
    self.offset = 0
    self._pad = None

  def __len__(self) -> int:
    parent_steps = max(0, (len(self._parent) - self.offset) // self._logical_batch_size)
    return min(parent_steps, sys.maxsize // self._physical_batch_size) * self._physical_batch_size

  def __getitem__(self, index):
    if isinstance(index, slice):
      return self.slice(index)
    step, rem = divmod(index, self._physical_batch_size)
    if rem < self._logical_batch_size:
      return self._parent[self.offset + step * self._logical_batch_size + rem]
    if self._pad is None:
      self._pad = jax.tree.map(np.zeros_like, self._parent[0])
    return jax.tree.map(np.copy, self._pad)


class _PaddedElasticIterator(ElasticIterator):
  """`ElasticIterator` that pads `logical_batch_size` steps up to `physical_batch_size`."""

  def __init__(self, ds: grain.MapDataset, *, logical_batch_size: int, physical_batch_size: int, **kwargs):
    self._logical_batch_size = logical_batch_size
    self._padded_ds = _PaddedBatchMapDataset(ds, logical_batch_size, physical_batch_size)
    super().__init__(self._padded_ds, global_batch_size=physical_batch_size, **kwargs)

  def __iter__(self):  # pylint: disable=non-iterator-returned
    # OSS Grain 0.2.x returns `_default_iterator` from `__iter__`, which would bypass `get_state`/`set_state`.
    return self

  def close(self) -> None:
    for attr in ("base_iterator", "_default_iterator"):
      if (it := self.__dict__.pop(attr, None)) is not None:
        it.close()

  def get_state(self) -> dict[str, int]:
    steps = super().get_state()["global_next_index"] // self._global_batch_size
    return {"global_next_index": self._padded_ds.offset + steps * self._logical_batch_size}

  def set_state(self, state: dict[str, int]) -> None:
    steps, self._padded_ds.offset = divmod(state["global_next_index"], self._logical_batch_size)
    super().set_state({"global_next_index": steps * self._global_batch_size})


# TODO: Remove _IterDatasetElasticIterator once Grain fixes ElasticIterator.close().
class _IterDatasetElasticIterator(ElasticIterator):
  """`ElasticIterator` over an IterDataset whose `close` closes the base iterator."""

  def close(self) -> None:
    # Grain's `ElasticIterator.close` looks for the wrong attribute name and leaves the base iterator open.
    if (it := self.__dict__.pop("base_iterator", None)) is not None:
      it.close()


# TODO: Remove _DropRemainderElasticIterator once Grain supports drop_remainder=True on
# ElasticIterDatasetIterator.
class _DropRemainderElasticIterator(_IterDatasetElasticIterator):
  """`ElasticIterator` over an IterDataset that ends at a partial batch, as the MapDataset form does.

  Over an IterDataset, Grain batches with `drop_remainder=False`, so the last batch of a finite run can be short and
  could not be split across the host's devices. This iterator stops there instead.
  """

  def __init__(self, ds: grain.IterDataset, *, global_batch_size: int, shard_options: grain.ShardOptions, **kwargs):
    self._host_batch_size = global_batch_size // shard_options.shard_count
    super().__init__(ds, global_batch_size=global_batch_size, shard_options=shard_options, **kwargs)

  def __next__(self):
    batch = super().__next__()
    leaves = jax.tree.leaves(batch)
    if leaves and np.shape(leaves[0])[0] < self._host_batch_size:
      raise StopIteration
    return batch


class _PaddedIterDatasetElasticIterator(_IterDatasetElasticIterator):
  """`ElasticIterator` over an IterDataset that pads `logical_batch_size` steps up to `physical_batch_size`.

  Grain batches nothing (`global_batch_size=0`) and keeps its per-virtual-shard state. Row `n` of the logical row stream
  goes to host `n % shard_count`, so at step `t` host `h` reads `len(range((h - t * L) % S, L, S))` real rows: `L` in
  total per step, and the same number per host over any `S` steps. Its batch is those rows followed by zero rows (zero
  segmentation, so they carry no loss) up to `physical_batch_size // S`. All hosts restart the rotation at step 0 when
  their shard states are restored.
  """

  def __init__(
      self,
      ds: grain.IterDataset,
      *,
      logical_batch_size: int,
      physical_batch_size: int,
      shard_options: grain.ShardOptions,
      **kwargs,
  ):
    shard_count = shard_options.shard_count
    if physical_batch_size % shard_count or not shard_count <= logical_batch_size <= physical_batch_size:
      raise ValueError(
          f"The physical global batch ({physical_batch_size}) must be divisible by the number of data-loading shards"
          f" ({shard_count}), and the logical global batch ({logical_batch_size}) between the two: every shard needs"
          " a real row in each step to shape its padding."
      )
    self._logical_batch_size = logical_batch_size
    self._host_batch_size = physical_batch_size // shard_count
    self._step = 0
    # Grain skips batching in ElasticIterDatasetIterator when global_batch_size <= 0; unit tests guard this.
    super().__init__(ds, global_batch_size=0, shard_options=shard_options, **kwargs)

  def __next__(self):
    shard_index, shard_count = self.shard_options.shard_index, self.shard_options.shard_count
    first = (shard_index - self._step * self._logical_batch_size) % shard_count
    read = super().__next__
    # A finite epoch that ends within the step raises StopIteration here and drops the partial step.
    rows = [read() for _ in range(first, self._logical_batch_size, shard_count)]
    rows += [jax.tree.map(np.zeros_like, rows[0])] * (self._host_batch_size - len(rows))
    self._step += 1
    return jax.tree.map(lambda *xs: np.stack(xs), *rows)

  def set_shard_states(self, shard_states) -> None:
    super().set_shard_states(shard_states)
    self._step = 0


def _elastic_multiprocessing_options(config):
  """Returns the `ElasticIterator` multiprocessing options for `grain_worker_count`, or None for no workers."""
  if config.grain_worker_count <= 0:
    return None
  return grain.MultiprocessingOptions(
      num_workers=config.grain_worker_count,
      per_worker_buffer_size=config.grain_per_worker_buffer_size,
  )


def uses_elastic_iter_dataset(config) -> bool:
  """Whether the training `ElasticIterator` wraps an IterDataset (per-shard state) rather than a MapDataset.

  Packing and dataset mixtures produce an IterDataset, which is split into virtual shards (sized by
  `grain_elastic_num_shards`, or auto-computed when 0) and checkpointed per shard. Otherwise the elastic iterator wraps
  a MapDataset with one global index.
  """
  if not config.grain_use_elastic_iterator:
    return False
  return config.packing or types.is_grain_train_mixture(config)


def _resolve_elastic_num_shards(config, global_mesh, process_indices) -> tuple[int, tuple[int, int] | None]:
  """Resolves `grain_elastic_num_shards` (`0` = auto) for an IterDataset `ElasticIterator`.

  Returns `(num_shards, auto_slice_counts)`. With colocated Python data input, a Pathways controller sees every device
  as process 0 and cannot count the data-loading hosts, so an auto `num_shards` stays 0 and each colocated host computes
  it in `get_datasets` from its host count and `auto_slice_counts = (live_slices, total_slices)`. Under elastic training
  `total_slices` is every slice of the job, so the shards cover all of them even on a degraded boot; otherwise `(1, 1)`.
  """
  if config.grain_elastic_num_shards > 0:
    return config.grain_elastic_num_shards, None
  if config.colocated_python_data_input:
    if not elastic_utils.elastic_enabled(config):
      return 0, (1, 1)
    elastic_utils.ensure_elastic_manager_initialized(config)
    # Devices of a single-slice job have no `slice_index`.
    live_slices = len({getattr(d, "slice_index", 0) for d in global_mesh.devices.flat})
    return 0, (live_slices, elastic_utils.elastic_manager.total_slice_count)  # pyrefly: ignore[missing-attribute]
  _, num_shards = input_pipeline_utils.get_dataloading_shard(config, process_indices)
  max_logging.log(f"Auto-computed grain_elastic_num_shards={num_shards}.")
  return num_shards, None


def _make_elastic_iterator(dataset, config, preprocessing_fn, shard_index=None, shard_count=None, mp_opts=None):
  """Applies `preprocessing_fn` and wraps the result in `ElasticIterator` (padding to physical batch if needed).

  ElasticIterator gives each shard `global_batch_size // shard_count` rows. The shards of `get_dataloading_shard`
  cover every data replica, so its global batch is that of all replicas.

  If `preprocessing_fn` returns an IterDataset (packing or a mixture over virtual shards), the iterator keeps one
  state per virtual shard; Grain does not support multiprocessing for it, and a padded logical batch is padded per host.
  """
  physical_batch_size = input_pipeline_utils.get_all_replicas_batch_size(config, config.global_batch_size_to_load)
  logical_batch_size = (
      input_pipeline_utils.get_all_replicas_batch_size(config, config.logical_global_batch_size_to_load)
      if config.logical_global_batch_size_to_load
      else physical_batch_size
  )
  shard_options = grain.ShardOptions(
      shard_index=shard_index if shard_index is not None else jax.process_index(),
      shard_count=shard_count if shard_count is not None else jax.process_count(),
  )
  preprocessing_kwargs = {}
  if config.packing:
    # Pack into as many bins as the most real rows this host reads per step, for the host count it is given.
    preprocessing_kwargs["local_batch_size"] = math.ceil(logical_batch_size / shard_options.shard_count)
  ds = preprocessing_fn(dataset=dataset, **preprocessing_kwargs)
  read_options = grain.ReadOptions(
      num_threads=config.grain_num_threads,
      prefetch_buffer_size=config.grain_prefetch_buffer_size,
  )
  if isinstance(ds, grain.IterDataset):
    if mp_opts is not None:
      raise ValueError(
          "grain's ElasticIterator over an IterDataset (packing or a dataset mixture) does not support worker"
          " processes yet; set grain_worker_count=0."
      )
    if logical_batch_size != physical_batch_size:
      return _PaddedIterDatasetElasticIterator(
          ds,
          logical_batch_size=logical_batch_size,
          physical_batch_size=physical_batch_size,
          shard_options=shard_options,
          read_options=read_options,
      )
    return _DropRemainderElasticIterator(
        ds, global_batch_size=physical_batch_size, shard_options=shard_options, read_options=read_options
    )
  common_kwargs = {
      "shard_options": shard_options,
      "read_options": read_options,
      "multiprocessing_options": mp_opts,
  }
  if logical_batch_size == physical_batch_size:
    return ElasticIterator(ds, global_batch_size=physical_batch_size, **common_kwargs)
  return _PaddedElasticIterator(
      ds, logical_batch_size=logical_batch_size, physical_batch_size=physical_batch_size, **common_kwargs
  )


def _check_file_instructions(config, file_instructions) -> None:
  """Rejects pre-resolved ArrayRecord counts where the colocated hosts resolve their own."""
  if file_instructions is not None and config.colocated_python_data_input:
    raise ValueError(
        "file_instructions are not supported with colocated_python_data_input=True: the colocated hosts count the"
        " ArrayRecord records themselves."
    )


def make_grain_train_iterator(
    config: ml_collections.ConfigDict,
    global_mesh,
    process_indices,
    file_instructions: dict[str, tuple[_FileInstruction, ...]] | None = None,
):
  """Load, preprocess dataset and return iterators

  `file_instructions` are ArrayRecord record counts from `resolve_arrayrecord_file_instructions`, so that the data
  source does not open every file to count its records.
  """
  _check_file_instructions(config, file_instructions)
  assert (
      config.global_batch_size_to_load % global_mesh.size == 0
  ), "Batch size should be divisible by number of global devices."

  pipeline_fn = _get_pipeline_fn(config)
  # The mmap_npy index is sharded among every data replica, so it holds the samples of all of them.
  mmap_npy_num_samples = (
      config.steps * input_pipeline_utils.get_all_replicas_batch_size(config, config.global_batch_size_to_load)
      if config.grain_file_type == "mmap_npy" and getattr(config, "steps", 0) > 0
      else None
  )
  dataset_config = _build_dataset_config(
      config,
      num_samples=mmap_npy_num_samples,
      seed=config.data_shuffle_seed,
      split_ratio=config.mmap_npy_split or None,
      split_index=0,
      batch_size=config.global_batch_size_to_load,
  )

  grain_train_files = config.grain_train_files
  if (
      not grain_train_files
      and not config.grain_train_mixture_config_path
      and config.grain_file_type == "parquet"
      and config.hf_path
  ):
    grain_train_files = construct_hf_dataset_path(config.hf_path, split="train")
  elif (
      not grain_train_files
      and not config.grain_train_mixture_config_path
      and config.grain_file_type == "tfrecord"
      and config.dataset_path
      and config.dataset_name
      and config.train_split
  ):
    grain_train_files = construct_tfds_tfrecord_path(config.dataset_path, config.dataset_name, config.train_split)

  elastic_num_shards, elastic_auto_slice_counts = 0, None
  if uses_elastic_iter_dataset(config):
    elastic_num_shards, elastic_auto_slice_counts = _resolve_elastic_num_shards(config, global_mesh, process_indices)

  get_ds_fn = functools.partial(
      get_datasets,
      grain_train_files,
      config.grain_file_type,
      shuffle=config.enable_data_shuffling,
      shuffle_seed=config.data_shuffle_seed,
      shuffle_buffer_size=config.grain_shuffle_buffer_size,
      num_epoch=config.num_epoch,
      grain_worker_count=config.grain_worker_count,
      grain_num_threads=config.grain_num_threads,
      grain_prefetch_buffer_size=config.grain_prefetch_buffer_size,
      grain_data_source_max_workers=config.grain_data_source_max_workers,
      grain_index_storage_option=getattr(config, "grain_index_storage_option", None),
      mixture_config_path=config.grain_train_mixture_config_path,
      elastic=config.grain_use_elastic_iterator,
      hf_access_token=config.hf_access_token,
      dataset_config=dataset_config,
      split="train",
      elastic_num_shards=elastic_num_shards,
      elastic_auto_slice_counts=elastic_auto_slice_counts,
  )
  train_manifest_path = getattr(config, "grain_train_file_manifest_path", "")
  if (
      file_instructions is None
      and train_manifest_path
      and config.grain_file_type == "arrayrecord"
      and not config.colocated_python_data_input
  ):
    file_instructions = _resolve_local_manifest_instructions(
        grain_train_files,
        train_manifest_path,
        mixture_config_path=config.grain_train_mixture_config_path,
        hf_access_token=config.hf_access_token,
        max_workers=config.grain_data_source_max_workers,
    )
  if file_instructions is not None:
    get_ds_fn = functools.partial(get_ds_fn, file_instructions=file_instructions)

  preprocessing_fn_kwargs = {
      "config": config,
      "data_columns": config.train_data_columns,
      "tokenize": config.tokenize_train_data,
      "grain_worker_count": config.grain_worker_count,
      "grain_per_worker_buffer_size": config.grain_per_worker_buffer_size,
      "elastic": config.grain_use_elastic_iterator,
  }
  if config.use_sft and config.use_multimodal:
    image_col, audio_col = _sft_media_columns(config, config.train_image_column, config.train_audio_column)
    preprocessing_fn_kwargs["image_column"] = image_col
    preprocessing_fn_kwargs["audio_column"] = audio_col

  preprocessing_fn = functools.partial(
      pipeline_fn,
      **preprocessing_fn_kwargs,
  )

  # In the case of using colocated python for data input, partial functions such as
  # get_ds_fn (data initialization) and preprocessing_fn (data transformation)
  # are passed to the RemoteIteratorWrapper, which will then be passed to RemoteIterator
  # that runs in the colocated python environment.
  # While in other cases, get_ds_fn and preprocessing_fn to produce a data iterator and
  # pass to MultiHostDataLoadIterator
  if config.colocated_python_data_input:
    count_shards = config.grain_file_type == "arrayrecord"
    if count_shards:
      get_ds_fn = _ColocatedArrayRecordDatasetLoader(
          get_ds_fn,
          grain_train_files,
          mixture_config_path=config.grain_train_mixture_config_path,
          hf_access_token=config.hf_access_token,
          max_workers=config.grain_data_source_max_workers,
          manifest_path=train_manifest_path,
      )
    if config.grain_use_elastic_iterator:
      preprocessing_fn = functools.partial(_make_elastic_iterator, config=config, preprocessing_fn=preprocessing_fn)

    global_shape = (config.global_batch_size_to_load, config.max_target_length)
    return multihost_dataloading.RemoteIteratorWrapper(
        get_ds_fn,
        preprocessing_fn,
        global_mesh,
        global_shape,
        checkpoint_path=config.checkpoint_dir,
        elastic=config.grain_use_elastic_iterator,
        count_shards=count_shards,
        per_shard_state=uses_elastic_iter_dataset(config),
    )

  if 0 < config.expansion_factor_real_data < 1:
    num_dataloader_to_restore = int(1 / config.expansion_factor_real_data)
    train_dataloader_list = []
    for i in range(num_dataloader_to_restore):
      dataloading_host_index, dataloading_host_count = input_pipeline_utils.get_dataloading_shard(
          config, process_indices, shard_offset=i, shards_per_host=num_dataloader_to_restore
      )
      train_ds = get_ds_fn(
          dataloading_host_index=dataloading_host_index,
          dataloading_host_count=dataloading_host_count,
      )
      train_dataloader = preprocessing_fn(dataset=train_ds)
      train_dataloader_list.append(train_dataloader)
    return [
        multihost_dataloading.MultiHostDataLoadIterator(
            x,
            global_mesh,
            config.generate_padding_batch_train,
            checkpoint_shard=input_pipeline_utils.get_loading_host_shard(
                process_indices, shard_offset=i, shards_per_host=num_dataloader_to_restore
            ),
        )
        for i, x in enumerate(train_dataloader_list)
    ]

  # Default non-colocated, expansion_factor_real_data >=1 path
  shard_index, shard_count = input_pipeline_utils.get_dataloading_shard(config, process_indices)
  train_ds = get_ds_fn(
      dataloading_host_index=shard_index,
      dataloading_host_count=shard_count,
  )
  if config.grain_use_elastic_iterator:
    train_dataloader = _make_elastic_iterator(
        train_ds,
        config,
        preprocessing_fn,
        shard_index=shard_index,
        shard_count=shard_count,
        mp_opts=_elastic_multiprocessing_options(config),
    )
  else:
    train_dataloader = preprocessing_fn(dataset=train_ds)

  return multihost_dataloading.MultiHostDataLoadIterator(
      train_dataloader,
      global_mesh,
      config.generate_padding_batch_train,
      expansion_loading_factor_for_grain=config.expansion_factor_real_data,
      checkpoint_shard=input_pipeline_utils.get_loading_host_shard(process_indices),
  )


def make_grain_eval_iterator(
    config: ml_collections.ConfigDict,
    global_mesh,
    process_indices,
    file_instructions: dict[str, tuple[_FileInstruction, ...]] | None = None,
):
  """Load, preprocess dataset and return iterators

  `file_instructions` are as in `make_grain_train_iterator`.
  """
  _check_file_instructions(config, file_instructions)
  assert (
      config.global_batch_size_to_load_eval % global_mesh.size == 0
  ), "Batch size should be divisible by number of global devices."

  pipeline_fn = _get_pipeline_fn(config)
  mmap_npy_eval_num_samples = None
  if config.grain_file_type == "mmap_npy" and hasattr(config, "eval_steps") and config.eval_steps > 0:
    eval_interval = getattr(config, "eval_interval", 0)
    if eval_interval > 0 and hasattr(config, "steps") and config.steps > 0:
      eval_rounds = -(-config.steps // eval_interval)
    else:
      eval_rounds = 1
    mmap_npy_eval_num_samples = (
        eval_rounds
        * config.eval_steps
        * input_pipeline_utils.get_all_replicas_batch_size(config, config.global_batch_size_to_load_eval)
    )

  dataset_config = _build_dataset_config(
      config,
      num_samples=mmap_npy_eval_num_samples,
      seed=config.data_shuffle_seed,
      split_ratio=config.mmap_npy_split or None,
      split_index=1 if config.mmap_npy_split else 0,
      batch_size=config.global_batch_size_to_load_eval,
  )

  grain_eval_files = config.grain_eval_files
  if not grain_eval_files and config.grain_file_type == "parquet" and getattr(config, "hf_path", None):
    split = getattr(config, "hf_eval_split", None) or "validation"
    grain_eval_files = construct_hf_dataset_path(config.hf_path, split=split)
  elif (
      not grain_eval_files
      and config.grain_file_type == "tfrecord"
      and config.dataset_path
      and config.eval_dataset_name
      and config.eval_split
  ):
    grain_eval_files = construct_tfds_tfrecord_path(config.dataset_path, config.eval_dataset_name, config.eval_split)

  get_ds_fn = functools.partial(
      get_datasets,
      grain_eval_files,
      config.grain_file_type,
      shuffle=False,  # No shuffle for eval
      shuffle_seed=config.data_shuffle_seed,
      shuffle_buffer_size=config.grain_shuffle_buffer_size,
      num_epoch=1,
      grain_worker_count=config.grain_worker_count_eval,
      grain_num_threads=config.grain_num_threads_eval,
      grain_prefetch_buffer_size=config.grain_prefetch_buffer_size_eval,
      grain_data_source_max_workers=config.grain_data_source_max_workers,
      grain_index_storage_option=getattr(config, "grain_index_storage_option", None),
      hf_access_token=config.hf_access_token,
      dataset_config=dataset_config,
      split="eval",
  )
  eval_manifest_path = getattr(config, "grain_eval_file_manifest_path", "")
  if (
      file_instructions is None
      and eval_manifest_path
      and config.grain_file_type == "arrayrecord"
      and not config.colocated_python_data_input
  ):
    file_instructions = _resolve_local_manifest_instructions(
        grain_eval_files,
        eval_manifest_path,
        hf_access_token=config.hf_access_token,
        max_workers=config.grain_data_source_max_workers,
    )
  if file_instructions is not None:
    get_ds_fn = functools.partial(get_ds_fn, file_instructions=file_instructions)

  eval_preprocessing_fn_kwargs = {
      "config": config,
      "data_columns": config.eval_data_columns,
      "tokenize": config.tokenize_eval_data,
      "grain_worker_count": config.grain_worker_count_eval,
      "grain_per_worker_buffer_size": config.grain_per_worker_buffer_size_eval,
      # The eval pipeline is not wrapped in an ElasticIterator, so it batches and prefetches itself.
      "elastic": False,
      "is_eval": True,
  }
  if config.use_sft and config.use_multimodal:
    image_col, audio_col = _sft_media_columns(config, config.eval_image_column, config.eval_audio_column)
    eval_preprocessing_fn_kwargs["image_column"] = image_col
    eval_preprocessing_fn_kwargs["audio_column"] = audio_col
    eval_preprocessing_fn_kwargs["is_eval"] = True

  preprocessing_fn = functools.partial(
      pipeline_fn,
      **eval_preprocessing_fn_kwargs,
  )

  if not config.colocated_python_data_input:
    dataloading_host_index, dataloading_host_count = input_pipeline_utils.get_dataloading_shard(config, process_indices)
    eval_ds = get_ds_fn(
        dataloading_host_index=dataloading_host_index,
        dataloading_host_count=dataloading_host_count,
    )
    eval_dataloader = preprocessing_fn(dataset=eval_ds)
    return multihost_dataloading.MultiHostDataLoadIterator(
        eval_dataloader, global_mesh, config.generate_padding_batch_eval
    )
  else:
    count_shards = config.grain_file_type == "arrayrecord"
    if count_shards:
      get_ds_fn = _ColocatedArrayRecordDatasetLoader(
          get_ds_fn,
          grain_eval_files,
          hf_access_token=config.hf_access_token,
          max_workers=config.grain_data_source_max_workers,
          manifest_path=eval_manifest_path,
      )
    global_shape = (config.global_batch_size_to_load_eval, config.max_target_length)
    return multihost_dataloading.RemoteIteratorWrapper(
        get_ds_fn,
        preprocessing_fn,
        global_mesh,
        global_shape,
        checkpoint_path=config.checkpoint_dir,
        # The eval pipeline is not wrapped in an ElasticIterator.
        elastic=False,
        count_shards=count_shards,
    )
