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

import http.client
import io
import json
import os
import shutil
import tarfile
import time
import urllib.error
import urllib.request

ROOT_DIR = "/"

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


def fetch_bytes(url, headers=None, timeout=60, delays=(5, 15, 0)):
  """Fetch URL bytes and headers with bounded retries on transient errors."""
  last_err = RuntimeError(f"No fetch attempts configured for {url}")
  for attempt, delay in enumerate(delays, start=1):
    req = urllib.request.Request(url, headers=headers or {})
    try:
      with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read(), resp.headers
    except urllib.error.HTTPError as err:
      if 400 <= err.code < 500 and err.code != 429:
        raise
      last_err = err
    except (urllib.error.URLError, http.client.HTTPException, TimeoutError, OSError) as err:
      last_err = err
    if attempt < len(delays):
      print(f"Transient error ({attempt}/{len(delays)}) for {url}: {last_err}; retrying in {delay}s...", flush=True)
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


def extract_tar_bytes(layer_data, root_dir=None):
  """Extract only usr/grte and usr/pathways entries from a tar layer."""
  base_dir = ROOT_DIR if root_dir is None else root_dir
  with tarfile.open(fileobj=io.BytesIO(layer_data), mode="r:*") as tar:
    for member in tar:
      norm = os.path.normpath(member.name)
      # Crucial: only extract usr/grte and usr/pathways to avoid overwriting /bin/sh or host system binaries
      parts = norm.split(os.sep)
      if len(parts) < 2 or parts[0] != "usr" or parts[1] not in ("grte", "pathways"):
        continue
      target = os.path.join(base_dir, norm)
      os.makedirs(os.path.dirname(target), exist_ok=True)
      _try_os(os.chmod, os.path.dirname(target), 0o777)
      if os.path.isfile(target) or os.path.islink(target):
        _try_os(os.chmod, target, 0o777)
        _try_os(os.remove, target)
      if member.isdir():
        os.makedirs(target, exist_ok=True)
        _try_os(os.chmod, target, 0o777)
        continue
      if member.issym():
        os.symlink(member.linkname, target)
        continue
      if not member.isfile():
        continue
      extracted = tar.extractfile(member)
      if extracted is not None:
        with extracted, open(target, "wb") as out:
          shutil.copyfileobj(extracted, out)
        mode = member.mode or 0o755
        if norm.endswith(".so") or "sanitized" in norm or "/lib64/" in norm or "/run/" in norm:
          mode |= 0o755
        os.chmod(target, mode)


def extract_image_layers(repo, root_dir=None):
  """Download and extract all layers for a pinned Pathways image repository."""
  tok = get_token(repo)
  headers = {"Authorization": f"Bearer {tok}", "Accept": "application/vnd.docker.distribution.manifest.v2+json"}
  ref = PATHWAYS_IMAGES[repo]
  manifest_bytes, resp_headers = fetch_bytes(f"https://us-docker.pkg.dev/v2/{repo}/manifests/{ref}", headers=headers)
  manifest = json.loads(manifest_bytes)
  # Record what was actually pulled. While pinned these two match, which
  # is the proof the pin took effect; once it is lifted this is the only
  # trace of which daily build a given run used.
  print(f"  {repo} @ {ref} -> {resp_headers.get('Docker-Content-Digest')}", flush=True)
  for layer in manifest.get("layers", []):
    blob_url = f"https://us-docker.pkg.dev/v2/{repo}/blobs/{layer['digest']}"
    layer_data, _ = fetch_bytes(blob_url, headers=headers, timeout=180)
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
