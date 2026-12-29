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

"""ArrayRecord shard discovery, manifest resolution, and sharded record counting utilities."""

from collections.abc import Sequence
from concurrent import futures
import dataclasses
import fnmatch
import functools
import hashlib
import itertools
import json
import os
from pathlib import Path
import re
import tempfile
import time
import zlib

from etils import epath
import grain.python as grain
import jax
from jax.experimental import multihost_utils
import numpy as np

from maxtext.input_pipeline import multihost_dataloading
from maxtext.utils import max_logging


@dataclasses.dataclass(frozen=True)
class FileInstruction:
  """Shard record range matching `ArrayRecordDataSource.FileInstruction`."""

  filename: str
  skip: int
  take: int
  examples_in_shard: int


def parse_arrayrecord_patterns(data_file_pattern, mixture_config_path=None):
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


def parse_arrayrecord_slice(path: str) -> tuple[str, int, int] | None:
  """Returns `(filename, start, end)` when `path` is a literal `filename[start:end]` read instruction."""
  match = _ARRAYRECORD_SLICE_RE.fullmatch(path)
  if match is None or _GLOB_CHARS_RE.search(match.group(1)):
    return None
  start, end = int(match.group(2)), int(match.group(3))
  if end < start:
    raise ValueError(f"Invalid ArrayRecord read instruction {path!r}: end < start.")
  return match.group(1), start, end


def make_file_instruction(filename: str, count: int) -> FileInstruction:
  """Builds a `FileInstruction` reading `count` records of `filename` (or its `[start:end]` slice)."""
  arrayrecord_slice = parse_arrayrecord_slice(filename)
  if arrayrecord_slice is not None:
    path, start, end = arrayrecord_slice
    return FileInstruction(path, start, end - start, end)
  return FileInstruction(filename, 0, int(count), int(count))


@functools.cache
def _resolve_dir(dirname: str) -> str:
  """Resolves a local directory path once so manifest loading avoids per-shard `lstat` calls on FUSE mounts."""
  return str(Path(dirname).resolve())


def normalize_shard_path(path: str) -> str:
  """Normalizes local paths to match `find_data_files`; URIs such as `gs://` stay unchanged."""
  if "://" in path:
    return path
  expanded = os.path.expanduser(path)
  dirname, basename = os.path.split(expanded)
  if basename in ("", ".", ".."):
    return str(Path(expanded).resolve())
  return os.path.join(_resolve_dir(dirname or "."), basename)


@functools.cache
def load_arrayrecord_manifest(manifest_path: str) -> dict[str, int]:
  """Loads a `{shard_path: num_records}` JSON manifest once per host process."""
  path = epath.Path(manifest_path)
  try:
    raw = path.read_text(encoding="utf-8")
  except OSError as exc:
    # Some epath backends (e.g. gfile) raise a generic OSError for missing files instead of FileNotFoundError.
    if not isinstance(exc, FileNotFoundError) and not path.exists():
      raise FileNotFoundError(manifest_path) from exc
    raise
  manifest = json.loads(raw)
  if not isinstance(manifest, dict) or not all(
      isinstance(path, str) and isinstance(count, int) and not isinstance(count, bool) and count >= 0
      for path, count in manifest.items()
  ):
    raise ValueError(f"ArrayRecord manifest {manifest_path} must be a JSON object mapping shard paths to record counts.")
  max_logging.log(f"Loaded ArrayRecord manifest {manifest_path} with {len(manifest)} shards")
  return {normalize_shard_path(path): count for path, count in manifest.items()}


def write_arrayrecord_manifest(
    manifest_path: str,
    unique_files: Sequence[str],
    counts: Sequence[int],
) -> None:
  """Writes `{shard_path: num_records}` JSON to `manifest_path` (local or `gs://`)."""
  entries = {
      filename: int(count) for filename, count in zip(unique_files, counts) if parse_arrayrecord_slice(filename) is None
  }
  if not entries:
    return
  payload = json.dumps(dict(sorted(entries.items())), indent=2) + "\n"
  if "://" in manifest_path:
    epath.Path(manifest_path).write_text(payload, encoding="utf-8")
  else:
    target = Path(manifest_path).expanduser().resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(prefix=".manifest_", suffix=".tmp", dir=str(target.parent))
    try:
      with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(payload)
      os.replace(tmp_path, target)
    except BaseException:
      try:
        os.unlink(tmp_path)
      except OSError:
        pass
      raise
  load_arrayrecord_manifest.cache_clear()
  max_logging.log(f"Wrote ArrayRecord manifest {manifest_path} with {len(entries)} shards")


def match_manifest_files(pattern: str, manifest: dict[str, int]) -> tuple[str, ...]:
  """Returns sorted manifest shards matching `pattern` per path component (`*`, `?`, `[...]`; no `**`)."""
  if "**" in pattern or "{" in pattern:
    raise ValueError(f"ArrayRecord manifest does not support '**' or '{{...}}' glob syntax in pattern {pattern!r}.")
  pattern_parts = normalize_shard_path(pattern).split("/")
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
  # Look up via `grain_data_processing` so internal overrides and test patches on `find_data_files` apply.
  from maxtext.input_pipeline import grain_data_processing  # pylint: disable=import-outside-toplevel

  return tuple(sorted(grain_data_processing.find_data_files(pattern, hf_access_token=hf_access_token)))


def _count_arrayrecord_file(filename: str) -> int:
  """Counts records in a single ArrayRecord shard (or `[start:end]` slice without opening it) once per process."""
  arrayrecord_slice = parse_arrayrecord_slice(filename)
  if arrayrecord_slice is not None:
    return arrayrecord_slice[2] - arrayrecord_slice[1]
  count = _ARRAYRECORD_RECORD_COUNTS.get(filename)
  if count is None:
    count = len(grain.ArrayRecordDataSource(filename))
    _ARRAYRECORD_RECORD_COUNTS[filename] = count
  return count


def clear_arrayrecord_metadata_cache() -> None:
  """Clears process-local ArrayRecord manifest, path, file list, and record count caches."""
  _resolve_dir.cache_clear()
  load_arrayrecord_manifest.cache_clear()
  _find_arrayrecord_files.cache_clear()
  _ARRAYRECORD_RECORD_COUNTS.clear()


def startup_jitter_seconds(max_seconds: float, seed: int, host_index: int) -> float:
  """Returns a deterministic per-host delay in `[0, max_seconds)` derived from `seed` and `host_index`."""
  if not max_seconds or max_seconds <= 0:
    return 0.0
  digest = hashlib.sha256(f"maxtext_grain_startup_jitter:{seed}:{host_index}".encode("utf-8")).digest()
  return float(max_seconds) * int.from_bytes(digest[:8], "big") / 2**64


def sleep_startup_jitter(max_seconds: float, seed: int, host_index: int) -> None:
  """Sleeps a deterministic per-host delay to spread multi-host startup shard reads over time."""
  delay = startup_jitter_seconds(max_seconds, seed, host_index)
  if delay > 0:
    max_logging.log(f"Grain startup jitter: host {host_index} sleeps {delay:.3f}s before reading data shards")
    time.sleep(delay)


class ColocatedArrayRecordDatasetLoader:
  """Resolves ArrayRecord `FileInstruction`s across colocated hosts."""

  def __init__(
      self,
      get_ds_fn=None,
      data_file_pattern: str | None = None,
      mixture_config_path: str | None = None,
      hf_access_token: str | None = None,
      max_workers: int = 1,
      manifest_path: str | None = None,
      write_manifest: bool = False,
      startup_jitter_max_seconds: float = 0.0,
      startup_jitter_seed: int = 0,
  ):
    self._get_ds_fn = get_ds_fn
    self._data_file_pattern = data_file_pattern
    self._mixture_config_path = mixture_config_path
    self._hf_access_token = hf_access_token
    self._max_workers = max_workers
    self._manifest_path = manifest_path or None
    self._write_manifest = bool(write_manifest)
    self._startup_jitter_max_seconds = startup_jitter_max_seconds
    self._startup_jitter_seed = startup_jitter_seed
    self._shard_index = -1
    self._needs_manifest_write = False
    self._files_per_pattern: dict[str, tuple[str, ...]] | None = None
    self._unique_files: tuple[str, ...] = ()
    self._file_instructions: dict[str, tuple[FileInstruction, ...]] | None = None

  def _list_pattern(self, pattern: str, manifest: dict[str, int] | None) -> tuple[str, ...]:
    if parse_arrayrecord_slice(pattern) is not None:
      return (pattern,)
    if manifest is not None:
      files = match_manifest_files(pattern, manifest)
      if not files:
        raise ValueError(f"No entries in ArrayRecord manifest {self._manifest_path} match pattern {pattern!r}.")
      return files
    return _find_arrayrecord_files(pattern, hf_access_token=self._hf_access_token)

  def _count_file(self, filename: str, manifest: dict[str, int] | None) -> int:
    if manifest is not None and filename in manifest:
      return manifest[filename]
    return _count_arrayrecord_file(filename)

  def count_local_shards(self, shard_index: int, shard_count: int) -> tuple[int, int, int, list[int]]:
    """Lists pattern files locally and counts this host's shard slice."""
    sleep_startup_jitter(self._startup_jitter_max_seconds, self._startup_jitter_seed, shard_index)
    self._shard_index = shard_index
    self._needs_manifest_write = False
    _, patterns, _ = parse_arrayrecord_patterns(self._data_file_pattern, self._mixture_config_path)
    unique_patterns = list(dict.fromkeys(patterns))
    if not unique_patterns:
      self._files_per_pattern = {}
      self._unique_files = ()
      return 0, 0, 0, []
    manifest: dict[str, int] | None = None
    if self._manifest_path:
      try:
        manifest = load_arrayrecord_manifest(self._manifest_path)
        if self._write_manifest and shard_index == 0:
          max_logging.log(
              f"ArrayRecord manifest {self._manifest_path} already exists; keeping existing file and ignoring"
              " grain_write_file_manifest."
          )
      except FileNotFoundError:
        if not self._write_manifest:
          raise
        max_logging.log(
            f"ArrayRecord manifest {self._manifest_path} not found; counting shards and writing it from host 0."
        )
        self._needs_manifest_write = True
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

  def set_shard_counts(self, counts: Sequence[int]) -> dict[str, tuple[FileInstruction, ...]] | None:
    """Builds and returns per-pattern `FileInstruction`s from combined shard counts."""
    if self._files_per_pattern is None:
      raise RuntimeError("count_local_shards must be called before set_shard_counts.")
    if len(counts) != len(self._unique_files):
      raise ValueError(f"Expected {len(self._unique_files)} shard counts, got {len(counts)}.")
    if not self._files_per_pattern:
      self._file_instructions = None
      return None
    _ARRAYRECORD_RECORD_COUNTS.update((filename, int(count)) for filename, count in zip(self._unique_files, counts))
    if self._write_manifest and self._manifest_path and self._needs_manifest_write and self._shard_index == 0:
      write_arrayrecord_manifest(self._manifest_path, self._unique_files, counts)
      self._needs_manifest_write = False
    instruction_by_file = {
        filename: make_file_instruction(filename, count) for filename, count in zip(self._unique_files, counts)
    }
    self._file_instructions = {
        pattern: tuple(instruction_by_file[filename] for filename in files)
        for pattern, files in self._files_per_pattern.items()
    }
    return self._file_instructions

  def __call__(self, **kwargs):
    """Invokes the wrapped dataset function with resolved file instructions."""
    if self._get_ds_fn is None:
      raise RuntimeError("get_ds_fn must be provided to call ColocatedArrayRecordDatasetLoader.")
    return self._get_ds_fn(file_instructions=self._file_instructions, **kwargs)


def resolve_local_manifest_instructions(
    data_file_pattern: str | None,
    manifest_path: str,
    *,
    mixture_config_path: str | None = None,
    hf_access_token: str | None = None,
    max_workers: int = 1,
    write_manifest: bool = False,
) -> dict[str, tuple[FileInstruction, ...]] | None:
  """Resolves `FileInstruction`s locally using `manifest_path` for single-host / direct iterator calls."""
  loader = ColocatedArrayRecordDatasetLoader(
      data_file_pattern=data_file_pattern,
      mixture_config_path=mixture_config_path,
      hf_access_token=hf_access_token,
      max_workers=max_workers,
      manifest_path=manifest_path,
      write_manifest=write_manifest,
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
    write_manifest: bool = False,
) -> dict[str, tuple[FileInstruction, ...]] | None:
  """Counts ArrayRecord records once across the data-loading processes and shares the counts.

  Without this, `grain.ArrayRecordDataSource` opens every file on every data-loading process to read its record
  count before the data is split between them. Here loading process `h` of `process_indices` lists the files and
  counts only `files[h::len(process_indices)]`, and the counts are exchanged with two `process_allgather` calls.

  It is a collective: every process must call it, in the same order, also the ones that do not load data. Those
  never list or open dataset files. A listing or counting failure on any process makes every process raise, so no
  process is left waiting in a collective. If `write_manifest=True` fails while writing from loading host 0 after
  the collective exchanges, that error raises only on loading host 0.

  Args:
    data_file_pattern: `grain_train_files` or `grain_eval_files`, possibly a `pattern,weight;...` mixture.
    process_indices: The processes that load data.
    mixture_config_path: Optional mixture JSON, read only by loading processes.
    hf_access_token: Token for `hf://` patterns.
    max_workers: Threads for listing and counting.
    manifest_path: Optional JSON `{shard_path: num_records}` manifest to avoid listing/opening shards.
    write_manifest: If True and `manifest_path` does not exist yet, write the resolved manifest JSON from loading
      host 0 after counting. Existing manifest files are kept unchanged.

  Returns:
    Per-pattern `FileInstruction`s on loading processes, for `get_datasets(file_instructions=...)`; `None` on
    other processes, and on every process when there is no pattern.

  Raises:
    ValueError: On every process, if a loading process failed to list or count, or the loading processes saw
      different file lists. Errors while writing the manifest when `write_manifest=True` raise only on loading
      host 0 after the collective exchanges complete.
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
  loader = ColocatedArrayRecordDatasetLoader(
      data_file_pattern=data_file_pattern,
      mixture_config_path=mixture_config_path,
      hf_access_token=hf_access_token,
      max_workers=max_workers,
      manifest_path=manifest_path,
      write_manifest=write_manifest,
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
