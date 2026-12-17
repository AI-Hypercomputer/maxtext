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

"""Download and extract pinned Pathways server and proxy runtime layers."""

import hashlib
import http.client
import io
import json
import os
import re
import shutil
import tarfile
import time
import urllib.error
import urllib.request

ROOT_DIR = "/"
_DIGEST_RE = re.compile(r"sha256:[0-9a-f]{64}")

# These images used to be pulled as ":latest", which is rebuilt daily. The
# 2026-09-12 build regressed the XLA TPU compiler. Pin to the last build
# verified green (2026-09-11) so these tests are not red on unrelated PRs.
#
# Pinned by digest rather than by the 20260911-jax_* tags because tags are
# mutable. All nine jax_* tags for a given date resolve to the same digest.
# TODO: restore ":latest" once the compiler regression is fixed upstream.
PATHWAYS_IMAGES = {
    "cloud-tpu-v2-images/pathways/server": "sha256:b7a1b9566d869e6f797910c87f9bf769cfe29969a28f2f6f2468f2b15db1ae71",
    "cloud-tpu-v2-images/pathways/proxy_server": "sha256:afda1e6f321ab31c0fd9c9f319f7cbb8a8f88d75be245a652fef34945154c87c",
}


class _DigestMismatchError(ValueError):
  """Raised when downloaded payload bytes do not match the expected SHA-256."""


def fetch_bytes(url, headers=None, timeout=60, retry_delays=(5, 15), expected_digest=None):
  """Fetch URL bytes and headers with bounded retries on transient errors."""
  if expected_digest is not None and (not isinstance(expected_digest, str) or not _DIGEST_RE.fullmatch(expected_digest)):
    raise ValueError(f"Unsupported or malformed expected_digest: {expected_digest!r}")
  attempts = (*retry_delays, None)
  last_err = RuntimeError(f"No fetch attempts configured for {url}")
  for attempt, delay in enumerate(attempts, start=1):
    req = urllib.request.Request(url, headers=headers or {})
    try:
      with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = resp.read()
        if expected_digest is not None:
          actual = f"sha256:{hashlib.sha256(data).hexdigest()}"
          if actual != expected_digest:
            raise _DigestMismatchError(f"Digest mismatch for {url}: expected {expected_digest}, got {actual}")
        return data, resp.headers
    except urllib.error.HTTPError as err:
      if 400 <= err.code < 500 and err.code != 429:
        raise
      last_err = err
    except (urllib.error.URLError, http.client.HTTPException, TimeoutError, OSError, _DigestMismatchError) as err:
      last_err = err
    if delay is not None:
      print(f"Transient error ({attempt}/{len(attempts)}) for {url}: {last_err}; retrying in {delay}s...", flush=True)
      if delay:
        time.sleep(delay)
  raise last_err


def get_token(repo):
  """Fetch an Artifact Registry pull token for repo."""
  body, _ = fetch_bytes(f"https://us-docker.pkg.dev/v2/token?service=us-docker.pkg.dev&scope=repository:{repo}:pull")
  return json.loads(body)["token"]


def _try_os(fn, *args):
  try:
    fn(*args)
  except OSError:
    pass


def _ensure_contained(allowed_root, path, label):
  """Verify path resolves within allowed_root and return its realpath."""
  real = os.path.realpath(path)
  if os.path.commonpath([allowed_root, real]) != allowed_root:
    raise ValueError(f"{label} escapes {allowed_root}: {path!r}")
  return real


def _validate_symlink_target(allowed_root, parent_real, member):
  """Verify a symlink target is relative, has no non-leading `..`, and stays within allowed_root."""
  if not member.linkname or os.path.isabs(member.linkname):
    raise ValueError(f"Absolute or empty symlink target {member.linkname!r} for {member.name!r}")
  seen_segment = False
  for part in member.linkname.split("/"):
    if not part or part == ".":
      continue
    if part == "..":
      if seen_segment:
        raise ValueError(f"Non-leading '..' in symlink target {member.linkname!r} for {member.name!r}")
    else:
      seen_segment = True
  _ensure_contained(allowed_root, os.path.join(parent_real, member.linkname), f"Symlink {member.name!r}")


def extract_tar_bytes(layer_data, root_dir=None):
  """Extract only usr/grte and usr/pathways entries from a tar layer."""
  base_dir = ROOT_DIR if root_dir is None else root_dir
  base_real = os.path.realpath(base_dir)
  with tarfile.open(fileobj=io.BytesIO(layer_data), mode="r:*") as tar:
    for member in tar:
      norm = os.path.normpath(member.name)
      # Crucial: only extract usr/grte and usr/pathways to avoid overwriting /bin/sh or host system binaries
      parts = norm.split(os.sep)
      if len(parts) < 2 or parts[0] != "usr" or parts[1] not in ("grte", "pathways"):
        continue
      target = os.path.join(base_dir, norm)
      allowed_root = os.path.join(base_real, "usr", parts[1])
      if len(parts) == 2:
        if not member.isdir():
          raise ValueError(f"Non-directory entry at tree root: {member.name!r}")
        if os.path.realpath(os.path.dirname(target)) != os.path.join(base_real, "usr"):
          raise ValueError(f"Parent directory escapes {base_real}: {member.name!r}")
      else:
        if not (member.isdir() or member.issym() or member.isfile()):
          continue
        parent = os.path.dirname(target)
        parent_real = _ensure_contained(allowed_root, parent, f"Parent directory for {member.name!r}")
        if member.issym():
          _validate_symlink_target(allowed_root, parent_real, member)
        os.makedirs(parent, exist_ok=True)
        _try_os(os.chmod, parent, 0o755)
      if os.path.islink(target):
        os.remove(target)
      elif os.path.isdir(target):
        _try_os(os.chmod, target, 0o755)
      elif os.path.lexists(target):
        _try_os(os.chmod, target, 0o644)
        os.remove(target)
      if member.isdir():
        os.makedirs(target, exist_ok=True)
        _try_os(os.chmod, target, 0o755)
        continue
      if member.issym():
        os.symlink(member.linkname, target)
        continue
      extracted = tar.extractfile(member)
      if extracted is not None:
        with extracted, open(target, "wb") as out:
          shutil.copyfileobj(extracted, out)
        mode = (member.mode & 0o755) or 0o755
        if norm.endswith(".so") or "sanitized" in norm or "/lib64/" in norm or "/run/" in norm:
          mode |= 0o755
        os.chmod(target, mode)


def extract_image_layers(repo, root_dir=None):
  """Download and extract all layers for a pinned Pathways image repository."""
  tok = get_token(repo)
  headers = {"Authorization": f"Bearer {tok}", "Accept": "application/vnd.docker.distribution.manifest.v2+json"}
  ref = PATHWAYS_IMAGES[repo]
  manifest_digest = ref if ref.startswith("sha256:") else None
  manifest_bytes, resp_headers = fetch_bytes(
      f"https://us-docker.pkg.dev/v2/{repo}/manifests/{ref}", headers=headers, expected_digest=manifest_digest
  )
  manifest = json.loads(manifest_bytes)
  # Record what was actually pulled. While pinned these two match, which
  # is the proof the pin took effect; once it is lifted this is the only
  # trace of which daily build a given run used.
  print(f"  {repo} @ {ref} -> {resp_headers.get('Docker-Content-Digest')}", flush=True)
  for layer in manifest.get("layers", []):
    digest = layer["digest"]
    blob_url = f"https://us-docker.pkg.dev/v2/{repo}/blobs/{digest}"
    layer_data, _ = fetch_bytes(blob_url, headers=headers, timeout=180, expected_digest=digest)
    extract_tar_bytes(layer_data, root_dir=root_dir)


def main():
  """Extract the pinned Pathways server, GRTE runtime, and proxy server."""
  print("Extracting Pathways server & GRTE v5 runtime...")
  extract_image_layers("cloud-tpu-v2-images/pathways/server")
  print("Extracting Pathways proxy server...")
  extract_image_layers("cloud-tpu-v2-images/pathways/proxy_server")
  print("Extraction complete.")


if __name__ == "__main__":
  main()
