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

"""Reference single-site routing tie-branch validation and GCS caching for DeepSeek-V4.1."""

from __future__ import annotations

import atexit
from collections.abc import Mapping
import concurrent.futures
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import tempfile
from typing import Any

import numpy as np

from maxtext.utils import max_logging
from tests.utils import forward_pass_logit_checker as fplc

storage = fplc.storage

_TIE_BRANCH_CACHE: dict[tuple[str, str, float, int], dict[str, dict[str, Any]]] = {}
_MANIFEST_VALIDATED_DIRS: set[tuple[str, float]] = set()
_HEX_CHARS = frozenset("0123456789abcdef")
_CACHE_DIR: Path | None = None
_ATEXIT_REGISTERED = False


def _get_tie_branch_cache_dir() -> Path:
  """Returns a per-process local cache directory for `gs://` tie-branch `.npz` files."""
  global _CACHE_DIR, _ATEXIT_REGISTERED
  if _CACHE_DIR is None:
    _CACHE_DIR = Path(tempfile.mkdtemp(prefix="cached_tie_branches_"))
    if not _ATEXIT_REGISTERED:
      atexit.register(clear_tie_branch_cache)
      _ATEXIT_REGISTERED = True
  return _CACHE_DIR


def _purge_cached_sample_files(cache_dir: Path) -> None:
  """Removes cached `.npz` and `.sample_*` marker files from `cache_dir`."""
  if cache_dir.exists():
    for pattern in ("*.npz", "*.tmp", ".sample_*"):
      for path in cache_dir.glob(pattern):
        path.unlink(missing_ok=True)


def clear_tie_branch_cache() -> None:
  """Clears in-memory and on-disk per-process tie-branch caches."""
  global _CACHE_DIR
  _TIE_BRANCH_CACHE.clear()
  _MANIFEST_VALIDATED_DIRS.clear()
  if _CACHE_DIR is not None:
    shutil.rmtree(_CACHE_DIR, ignore_errors=True)
    _CACHE_DIR = None


def _sample_prefix(sample_name: str) -> str:
  return f"s{sample_name.split('_')[1]}" if sample_name.startswith("sample_") else sample_name


def _matches_sample(site_tag: str, entry: Mapping[str, Any], sample_name: str) -> bool:
  sp = _sample_prefix(sample_name)
  return str(entry.get("sample", "")) in (sample_name, sp) or site_tag.startswith((f"{sp}_", f"{sample_name}_"))


def _parse_gcs_dir(dir_str: str) -> tuple[str, str]:
  parts = dir_str[5:].split("/", 1)
  return parts[0], (parts[1].rstrip("/") if len(parts) > 1 else "")


def _is_safe_filename(fname: str) -> bool:
  return bool(fname) and fname not in (".", "..") and "/" not in fname and "\\" not in fname and Path(fname).name == fname


def _validate_manifest_entry(
    site_tag: str, entry: Mapping[str, Any], max_ulp: float
) -> tuple[dict[str, Any] | None, str | None]:
  """Validates single-site routing tie-branch manifest metadata without reading `.npz` bytes."""
  branch_id = str(entry.get("branch_id") or site_tag)
  commit = str(entry.get("generator_commit", "")).strip()
  if not commit:
    return None, "empty generator_commit"
  raw_sites = entry.get("num_swapped_sites")
  if isinstance(raw_sites, bool) or raw_sites is None or int(raw_sites) != 1:
    return None, f"num_swapped_sites={raw_sites} != 1"
  experts = entry.get("experts", [])
  if len(experts) != 2 or any(isinstance(e, bool) for e in experts):
    return None, f"invalid experts={experts}"
  exp_set = {int(e) for e in experts}
  if len(exp_set) != 2:
    return None, f"duplicate experts={experts}"
  if "gap_ulp" not in entry or isinstance(entry["gap_ulp"], bool):
    return None, "missing or invalid gap_ulp"
  gap_ulp = float(entry["gap_ulp"])
  if not np.isfinite(gap_ulp) or gap_ulp < 0.0 or gap_ulp > max_ulp:
    return None, f"gap_ulp={gap_ulp} out of [0, {max_ulp}]"
  expected_sha = str(entry.get("sha256", "")).strip().lower()
  if len(expected_sha) != 64 or not all(c in _HEX_CHARS for c in expected_sha):
    return None, f"invalid sha256 {expected_sha!r}"
  fname = str(entry.get("file", f"{site_tag}.npz"))
  if not _is_safe_filename(fname):
    return None, f"unsafe filename {fname!r}"
  exp_list = sorted(exp_set)
  ref_k = int(entry.get("ref_rank_k_expert", exp_list[0]))
  ref_k1 = int(entry.get("ref_rank_k_plus_1_expert", exp_list[-1]))
  if {ref_k, ref_k1} != exp_set:
    return None, f"ref_rank experts != {exp_set}"
  if "primary_experts" in entry and "swapped_experts" in entry:
    p_exps = {int(x) for x in entry["primary_experts"]}
    s_exps = {int(x) for x in entry["swapped_experts"]}
    if (p_exps ^ s_exps) != exp_set:
      return None, f"expert symmetric diff != {exp_set}"
  return {
      "branch_id": branch_id,
      "commit": commit,
      "exp_set": exp_set,
  } | {"gap_ulp": gap_ulp, "expected_sha": expected_sha, "fname": fname}, None


def _gcs_bucket(dir_str: str) -> tuple[Any, str]:
  if storage is None:
    raise RuntimeError("google-cloud-storage is required to access gs:// tie-branch manifests.")
  bucket_name, prefix = _parse_gcs_dir(dir_str)
  return storage.Client().bucket(bucket_name), prefix


def _download_atomic(blob_obj: Any, dst_path: Path) -> None:
  with tempfile.NamedTemporaryFile(dir=dst_path.parent, prefix=f".{dst_path.name}.", suffix=".tmp", delete=False) as tmp:
    tmp_path = Path(tmp.name)
  try:
    blob_obj.download_to_filename(str(tmp_path))
    os.replace(tmp_path, dst_path)
  finally:
    tmp_path.unlink(missing_ok=True)


def _ensure_manifest_local(dir_str: str) -> Path:
  """Ensures `tie_branches_manifest.json` is cached locally, purging stale data on source switch."""
  if not dir_str.startswith("gs://"):
    return Path(dir_str)
  cache_dir = _get_tie_branch_cache_dir()
  cache_dir.mkdir(parents=True, exist_ok=True)
  local_manifest = cache_dir / "tie_branches_manifest.json"
  source_marker = cache_dir / ".manifest_source"
  cached_source = source_marker.read_text(encoding="utf-8").strip() if source_marker.exists() else ""
  if not local_manifest.exists() or cached_source != dir_str:
    _purge_cached_sample_files(cache_dir)
    _TIE_BRANCH_CACHE.clear()
    bucket, prefix = _gcs_bucket(dir_str)
    manifest_blob_name = f"{prefix}/tie_branches_manifest.json" if prefix else "tie_branches_manifest.json"
    manifest_blob = bucket.blob(manifest_blob_name)
    if not manifest_blob.exists():
      raise FileNotFoundError(f"Tie-branch manifest not found at {dir_str.rstrip('/')}/tie_branches_manifest.json")
    _download_atomic(manifest_blob, local_manifest)
    source_marker.write_text(dir_str, encoding="utf-8")
  return cache_dir


def validate_tie_branch_manifest(tie_branch_dir: str | Path, *, max_ulp: float = 8.0) -> dict[str, Any]:
  """Validates `tie_branches_manifest.json` availability and JSON structure for remote or local paths."""
  dir_str = str(tie_branch_dir).strip()
  if not dir_str:
    return {}
  key = (dir_str, float(max_ulp))
  resolved_dir = _ensure_manifest_local(dir_str)
  manifest_path = resolved_dir / "tie_branches_manifest.json"
  if not manifest_path.exists():
    return {}
  manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
  if not isinstance(manifest, Mapping):
    raise ValueError(f"tie_branches_manifest.json in {dir_str} must be a JSON object.")
  _MANIFEST_VALIDATED_DIRS.add(key)
  return dict(manifest)


def is_manifest_validated(tie_branch_dir: str | Path, max_ulp: float) -> bool:
  """Returns whether `(tie_branch_dir, max_ulp)` manifest has already been validated in-process."""
  return (str(tie_branch_dir).strip(), float(max_ulp)) in _MANIFEST_VALIDATED_DIRS


def cleanup_cached_tie_branches(tie_branch_dir: str, sample_name: str) -> None:
  """Removes per-sample cached `gs://` tie-branch `.npz` files via manifest sample matching."""
  if not (tie_branch_dir and str(tie_branch_dir).startswith("gs://") and _CACHE_DIR is not None and _CACHE_DIR.exists()):
    return
  manifest_path = _CACHE_DIR / "tie_branches_manifest.json"
  manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
  for site_tag, entry in (manifest if isinstance(manifest, Mapping) else {}).items():
    if isinstance(entry, Mapping) and _matches_sample(site_tag, entry, sample_name):
      fname = str(entry.get("file", f"{site_tag}.npz"))
      if _is_safe_filename(fname):
        (_CACHE_DIR / fname).unlink(missing_ok=True)


def _resolve_tie_branch_dir(tie_branch_dir: str | Path, sample_name: str = "", max_ulp: float = 8.0) -> Path | None:
  """Resolves local or `gs://` tie-branch directory, caching matching `gs://` `.npz` files per sample."""
  dir_str = str(tie_branch_dir).strip()
  if not dir_str:
    return None
  if not dir_str.startswith("gs://"):
    return Path(dir_str)
  cache_dir = _ensure_manifest_local(dir_str)
  if not sample_name:
    return cache_dir
  current_marker = cache_dir / f".sample_{sample_name}"
  if not current_marker.exists():
    _purge_cached_sample_files(cache_dir)
    current_marker.touch()
  manifest = json.loads((cache_dir / "tie_branches_manifest.json").read_text(encoding="utf-8"))
  to_download: list[tuple[str, Path]] = []
  _, prefix = _parse_gcs_dir(dir_str)
  for site_tag, entry in manifest.items():
    if not _matches_sample(site_tag, entry, sample_name):
      continue
    meta, _ = _validate_manifest_entry(site_tag, entry, max_ulp)
    if meta is not None and not (cache_dir / meta["fname"]).exists():
      to_download.append((f"{prefix}/{meta['fname']}" if prefix else meta["fname"], cache_dir / meta["fname"]))
  if to_download:
    bucket, _ = _gcs_bucket(dir_str)

    def _dl(item: tuple[str, Path]) -> None:
      blob = bucket.blob(item[0])
      if blob.exists():
        _download_atomic(blob, item[1])

    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as pool:
      list(pool.map(_dl, list(dict.fromkeys(to_download))))
  return cache_dir


def load_and_validate_tie_branches(
    tie_branch_dir: str | Path,
    sample_name: str,
    max_ulp: float = 8.0,
) -> dict[str, dict[str, Any]]:
  """Loads and SHA256-validates all `<= max_ulp` single-site tie branches for `sample_name`."""
  if not str(tie_branch_dir).strip():
    return {}
  resolved_dir = _resolve_tie_branch_dir(tie_branch_dir, sample_name=sample_name, max_ulp=max_ulp)
  if resolved_dir is None or not resolved_dir.exists():
    return {}
  manifest_path = resolved_dir / "tie_branches_manifest.json"
  if not manifest_path.exists():
    max_logging.log(f"Tie-branch loader: tie_branches_manifest.json not found in {resolved_dir}")
    return {}

  for k in [k for k in _TIE_BRANCH_CACHE if k[1] != sample_name]:
    _TIE_BRANCH_CACHE.pop(k, None)
  cache_key = (str(resolved_dir.resolve()), sample_name, float(max_ulp), manifest_path.stat().st_mtime_ns)
  if cache_key in _TIE_BRANCH_CACHE:
    return _TIE_BRANCH_CACHE[cache_key]

  manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
  eligible: list[tuple[str, Mapping[str, Any], Path, dict[str, Any]]] = []
  for site_tag, entry in manifest.items():
    if _matches_sample(site_tag, entry, sample_name):
      meta, err = _validate_manifest_entry(site_tag, entry, max_ulp)
      npz_path = resolved_dir / meta["fname"] if meta is not None else None
      if meta is None or npz_path is None or not npz_path.exists():
        max_logging.log(f"Tie-branch loader: skip {site_tag}: {err or 'file not found'}")
      else:
        eligible.append((site_tag, entry, npz_path, meta))

  def _load_one(item: tuple[str, Mapping[str, Any], Path, dict[str, Any]]) -> tuple[str, dict[str, Any]] | None:
    site_tag, entry, npz_path, meta = item
    file_bytes = npz_path.read_bytes()
    actual_sha = hashlib.sha256(file_bytes).hexdigest().lower()
    if actual_sha != meta["expected_sha"]:
      max_logging.log(f"Tie-branch loader: branch {site_tag} sha256 mismatch")
      return None
    with io.BytesIO(file_bytes) as buf, np.load(buf) as data:
      if "tie_flip_logits" not in data:
        return None
      if "tie_flip_sites" in data:
        tfs = np.asarray(data["tie_flip_sites"])
        if tfs.ndim != 2 or tfs.shape[0] != 1 or tfs.shape[1] < 4 or {int(tfs[0, 2]), int(tfs[0, 3])} != meta["exp_set"]:
          max_logging.log(f"Tie-branch loader: branch {site_tag} invalid tie_flip_sites")
          return None
      raw_logits = np.asarray(data["tie_flip_logits"], dtype=np.float32)
      branch_logits = raw_logits[0] if (raw_logits.ndim == 3 and raw_logits.shape[0] == 1) else raw_logits
      if branch_logits.ndim != 2 or not bool(np.all(np.isfinite(branch_logits))):
        max_logging.log(f"Tie-branch loader: branch {site_tag} invalid tie_flip_logits")
        return None
    meta_out = {
        "branch_id": meta["branch_id"],
        "best_branch_id": meta["branch_id"],
        "site_tag": site_tag,
        "sample": entry.get("sample", "") or sample_name,
        "layer": int(entry.get("layer", -1)),
    } | {
        "pos": int(entry.get("pos", -1)),
        "experts": [int(e) for e in entry.get("experts", [])],
        "gap_ulp": meta["gap_ulp"],
        "sha256": actual_sha,
        "generator_commit": meta["commit"],
        "logits": branch_logits,
    }
    return site_tag, meta_out

  valid_branches: dict[str, dict[str, Any]] = {}
  if eligible:
    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as pool:
      for res in pool.map(_load_one, eligible):
        if res is not None:
          valid_branches[res[0]] = res[1]
  _TIE_BRANCH_CACHE[cache_key] = valid_branches
  return valid_branches
