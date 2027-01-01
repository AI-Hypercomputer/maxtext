# Copyright 2023–2027 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""GCS and CI-asset loader with SHA-256 verification for Inkling-2 tiny goldens."""

from collections.abc import Mapping
import hashlib
import io
import json
import os
import pathlib
import stat
import subprocess
import tempfile
from typing import Any

import numpy as np

MANIFEST_PATH = pathlib.Path(__file__).parent / "testdata" / "inkling2_golden_tiny_manifest.json"
DEFAULT_GCS_URI = "gs://maxtext-test-assets/inkling2_golden_tiny.npz"


def load_manifest() -> dict[str, Any]:
  """Loads the committed Inkling-2 tiny golden provenance manifest."""
  return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))


def _sha256_file(path: pathlib.Path) -> str:
  return hashlib.sha256(path.read_bytes()).hexdigest()


def _cache_dir() -> pathlib.Path:
  """Returns a validated per-user 0o700 cache directory."""
  uid = os.getuid() if hasattr(os, "getuid") else 0
  cache_dir = pathlib.Path(tempfile.gettempdir()) / f"maxtext-test-assets-{uid}"
  cache_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
  st = os.lstat(cache_dir)
  if not stat.S_ISDIR(st.st_mode) or (hasattr(os, "getuid") and st.st_uid != uid):
    raise PermissionError(f"Cache dir {cache_dir} must be a non-symlink directory owned by uid {uid}.")
  if st.st_mode & 0o077:
    os.chmod(cache_dir, 0o700)
    st = os.lstat(cache_dir)
    if st.st_mode & 0o077:
      raise PermissionError(f"Cache dir {cache_dir} must be mode 0o700.")
  return cache_dir


def resolve_golden_npz_path(manifest: Mapping[str, Any] | None = None) -> pathlib.Path | None:
  """Resolves the Inkling-2 tiny golden archive via env override, CI assets, per-user temp cache, or GCS."""
  env_val = os.environ.get("INKLING2_GOLDEN_NPZ", "").strip()
  if env_val:
    override = pathlib.Path(env_val)
    if not override.is_file():
      raise FileNotFoundError(f"INKLING2_GOLDEN_NPZ points to missing file: {override}")
    return override

  m = load_manifest() if manifest is None else manifest
  arch = m["golden_archive"]
  filename = str(arch["file"])
  expected_sha = str(arch["sha256"])
  gcs_uri = str(arch.get("gcs_uri") or DEFAULT_GCS_URI)

  ci_asset = pathlib.Path(__file__).parent.parent.parent / "assets" / "golden_logits" / filename
  if ci_asset.is_file():
    return ci_asset

  try:
    cache_dir = _cache_dir()
  except OSError:
    return None

  cache_path = cache_dir / filename
  try:
    if cache_path.is_file() and _sha256_file(cache_path) == expected_sha:
      return cache_path
  except OSError:
    pass

  atomic_tmp: pathlib.Path | None = None
  try:
    with tempfile.NamedTemporaryFile(dir=cache_dir, prefix=f".{filename}.", suffix=".tmp", delete=False) as tmp_file:
      atomic_tmp = pathlib.Path(tmp_file.name)
    proc = subprocess.run(
        ["gcloud", "storage", "cp", gcs_uri, str(atomic_tmp)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        timeout=20,
        check=False,
    )
    if proc.returncode == 0 and atomic_tmp.is_file():
      actual_sha = _sha256_file(atomic_tmp)
      if actual_sha != expected_sha:
        raise ValueError(
            f"Downloaded golden archive {gcs_uri} SHA-256 mismatch: expected {expected_sha}, got {actual_sha}"
        )
      os.replace(atomic_tmp, cache_path)
      return cache_path if cache_path.is_file() else None
  except (subprocess.SubprocessError, OSError):
    pass
  finally:
    if atomic_tmp is not None:
      atomic_tmp.unlink(missing_ok=True)
  return None


def load_golden_npz(manifest: Mapping[str, Any] | None = None) -> dict[str, np.ndarray] | None:
  """Loads and SHA-256-verifies the Inkling-2 tiny golden arrays, or returns `None` offline."""
  m = load_manifest() if manifest is None else manifest
  path = resolve_golden_npz_path(m)
  if path is None:
    return None
  raw = path.read_bytes()
  expected_sha = str(m["golden_archive"]["sha256"])
  actual_sha = hashlib.sha256(raw).hexdigest()
  if actual_sha != expected_sha:
    raise ValueError(f"Golden archive {path} SHA-256 mismatch: expected {expected_sha}, got {actual_sha}")
  with np.load(io.BytesIO(raw), allow_pickle=False) as archive:
    return {k: np.asarray(archive[k]) for k in archive.files}
