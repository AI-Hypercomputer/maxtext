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

# Ported tooling; these checks are not yet addressed in this file.
# pylint: disable=missing-class-docstring,missing-function-docstring,unused-variable

"""Pinned git trees read lazily: a blobless, depth-1 fetch of one commit gives every path and blob sha; file contents
are fetched on demand (one blob at a time) and cached by blob sha. Small on disk: only the blobs actually read.

  t = GitTree("huggingface/transformers", "<full commit sha>", cache_dir)
  t.files()            -> {path: blob sha}
  t.read(path)         -> text (fetched once, then cached in <cache>/objects/<blob[:2]>/<blob>)
"""

import os
import subprocess


class GitTree:

  def __init__(self, repo, commit, cache_dir):
    self.repo = repo
    self.commit = commit
    self.url = repo if "://" in repo or repo.startswith("/") else f"https://github.com/{repo}"
    self.gitdir = os.path.join(cache_dir, "git", repo.replace("/", "__").replace(":", "_"))
    self.objects = os.path.join(cache_dir, "objects")
    self._files = None

  def _git(self, *args, check=True):
    return subprocess.run(
        ["git", "-C", self.gitdir] + list(args), capture_output=True, text=True, check=check, timeout=600
    )

  def ensure(self):
    if not os.path.isdir(os.path.join(self.gitdir, ".git")):
      os.makedirs(self.gitdir, exist_ok=True)
      subprocess.run(["git", "init", "-q", self.gitdir], check=True)
      self._git("remote", "add", "origin", self.url)
    if self._git("cat-file", "-e", self.commit + "^{commit}", check=False).returncode != 0:
      self._git("fetch", "-q", "--depth", "1", "--filter=blob:none", "origin", self.commit)

  def files(self, prefix=""):
    if self._files is None:
      self.ensure()
      out = self._git("ls-tree", "-r", "--full-tree", self.commit).stdout
      self._files = {}
      for line in out.splitlines():
        meta, path = line.split("\t", 1)
        mode, typ, sha = meta.split()
        if typ == "blob":
          self._files[path] = sha
    return {p: s for p, s in self._files.items() if p.startswith(prefix)}

  def blob(self, path):
    return self.files().get(path)

  def read(self, path):
    sha = self.blob(path)
    if sha is None:
      raise FileNotFoundError(f"{path} not in {self.repo}@{self.commit[:12]}")
    dst = os.path.join(self.objects, sha[:2], sha)
    if not os.path.exists(dst):
      data = subprocess.run(
          ["git", "-C", self.gitdir, "cat-file", "-p", sha], capture_output=True, check=True, timeout=600
      ).stdout
      os.makedirs(os.path.dirname(dst), exist_ok=True)
      with open(dst + ".part", "wb") as f:
        f.write(data)
      os.replace(dst + ".part", dst)
    with open(dst, encoding="utf-8", errors="replace") as f:
      return f.read()
