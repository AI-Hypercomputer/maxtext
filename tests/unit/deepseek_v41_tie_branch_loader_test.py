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

"""CPU unit tests for DeepSeek-V4.1 single-site tie-branch validation and GCS caching."""

from __future__ import annotations

import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest import mock

import numpy as np
import pytest

from tests.utils.deepseek_v41 import tie_branch_loader as tbl

pytestmark = pytest.mark.cpu_only


def npz_bytes(logits: np.ndarray, site_arr: np.ndarray | None = None) -> tuple[bytes, str]:
  """Serializes a candidate branch `.npz` payload and returns `(raw_bytes, sha256)`."""
  buf = io.BytesIO()
  np.savez(buf, tie_flip_logits=logits, **({"tie_flip_sites": site_arr} if site_arr is not None else {}))
  raw = buf.getvalue()
  return raw, hashlib.sha256(raw).hexdigest()


def make_manifest_entry(
    site_tag: str,
    fname: str,
    sha: str,
    *,
    experts: list[int] | None = None,
    gap_ulp: float = 2.0,
    num_swapped_sites: object = 1,
) -> dict[str, object]:
  """Builds a single-site routing tie-branch manifest entry for tests."""
  exps = experts if experts is not None else [158, 107]
  return (
      {"branch_id": site_tag, "site_tag": site_tag, "sample": "sample_1_prose", "layer": 6, "pos": 562}
      | {"file": fname, "sha256": sha, "generator_commit": "deadbeef1234", "num_swapped_sites": num_swapped_sites}
      | {"experts": exps, "ref_rank_k_expert": exps[0], "ref_rank_k_plus_1_expert": exps[1]}
      | {"primary_experts": [exps[0], 91, 92], "swapped_experts": [exps[1], 91, 92], "gap_ulp": gap_ulp}
  )


class TieBranchLoaderTest(unittest.TestCase):
  """Tests manifest validation, SHA256 checks, and remote gs:// branch caching."""

  def setUp(self):
    super().setUp()
    tbl.clear_tie_branch_cache()
    self.root_dir = tempfile.mkdtemp(prefix="tie_loader_test_")
    self.tmp_dir = os.path.join(self.root_dir, "branches")
    os.makedirs(self.tmp_dir)
    self.logits = np.arange(16 * 32, dtype=np.float32).reshape(16, 32)
    self.manifest: dict[str, dict[str, object]] = {}

  def tearDown(self):
    tbl.clear_tie_branch_cache()
    shutil.rmtree(self.root_dir, ignore_errors=True)
    super().tearDown()

  def _add_branch(self, site_tag: str, fname: str, *, site_arr=None, sha_override=None, logits=None, **kwargs):
    raw, sha = npz_bytes(self.logits if logits is None else logits, site_arr=site_arr)
    target = os.path.normpath(os.path.join(self.tmp_dir, fname))
    Path(target).write_bytes(raw)
    self.manifest[site_tag] = make_manifest_entry(site_tag, fname, sha_override or sha, **kwargs)
    Path(self.tmp_dir, "tie_branches_manifest.json").write_text(json.dumps(self.manifest), encoding="utf-8")
    return sha

  def test_loads_valid_and_rejects_invalid_and_traversal_entries(self):
    """Accepts valid <=8 ULP single-site branch and rejects invalid/traversal entries."""
    good_site = np.array([[6, 562, 158, 107]], dtype=np.int32)
    self._add_branch("s1_L06_pos562", "s1_L06_pos562.npz", site_arr=good_site, gap_ulp=2.0)
    bad_specs = [
        ("s1_gt8", "s1_gt8.npz", {"gap_ulp": 12.0}),
        ("s1_two", "s1_two.npz", {"num_swapped_sites": 2}),
        ("s1_bool_site", "s1_bool.npz", {"num_swapped_sites": True}),
        ("s1_dup_exp", "s1_dup.npz", {"experts": [10, 10]}),
        ("s1_bad_sha", "s1_badsha.npz", {"sha_override": "0" * 64}),
        ("s1_bad_sites", "s1_badsites.npz", {"site_arr": np.array([6, 562], dtype=np.int32)}),
        ("s1_nan_logits", "s1_nan.npz", {"logits": np.full((16, 32), np.nan, dtype=np.float32)}),
        ("s1_trav", "../escape.npz", {}),
    ]
    for tag, fname, kw in bad_specs:
      self._add_branch(tag, fname, **{**{"gap_ulp": 1.0, "experts": [10, 20]}, **kw})

    with mock.patch.object(tbl.np, "load", wraps=np.load) as spy_load:
      loaded = tbl.load_and_validate_tie_branches(self.tmp_dir, sample_name="sample_1_prose", max_ulp=8.0)
      self.assertIsInstance(spy_load.call_args.args[0], io.BytesIO)
    br = loaded["s1_L06_pos562"]
    np.testing.assert_array_equal(br["logits"], self.logits)
    self.assertEqual(
        (list(loaded), br["layer"], br["pos"], br["experts"], br["gap_ulp"]), (["s1_L06_pos562"], 6, 562, [158, 107], 2.0)
    )
    self.addCleanup(os.chdir, os.getcwd())
    os.chdir(self.tmp_dir)
    self.assertEqual(tbl.load_and_validate_tie_branches("", "sample_1_prose"), {})

  def test_gcs_manifest_fail_closed_cleanup_and_source_switch(self):
    """Fails closed when gs:// manifest absent, verifies cleanup, and purges stale files on switch."""
    npz1, sha1 = npz_bytes(self.logits, site_arr=np.array([[6, 562, 158, 107]], dtype=np.int32))
    npz2, sha2 = npz_bytes(self.logits + 1.0, site_arr=np.array([[6, 562, 11, 22]], dtype=np.int32))
    tbl.cleanup_cached_tie_branches("gs://mock-bkt/b", "sample_1_prose")
    self.assertIsNone(tbl._CACHE_DIR)  # pylint: disable=protected-access
    b_manifest = {
        "s1_L06_pos562": make_manifest_entry("s1_L06_pos562", "alt_branch.npz", sha2, experts=[11, 22]),
        "s1_L07_dup": make_manifest_entry("s1_L07_dup", "alt_branch.npz", sha2, experts=[11, 22]),
    }
    blobs = {
        "a/tie_branches_manifest.json": json.dumps(
            {"s1_L06_pos562": make_manifest_entry("s1_L06_pos562", "alt_branch.npz", sha1)}
        ).encode("utf-8"),
        "a/alt_branch.npz": npz1,
        "b/tie_branches_manifest.json": json.dumps(b_manifest).encode("utf-8"),
        "b/alt_branch.npz": npz2,
    }
    dl_log: list[tuple[str, str]] = []

    def _blob(name: str):
      return mock.MagicMock(
          exists=mock.MagicMock(return_value=name in blobs),
          download_to_filename=mock.MagicMock(
              side_effect=lambda d: (dl_log.append((name, d)), Path(d).write_bytes(blobs[name]))
          ),
      )

    client = mock.MagicMock()
    client.bucket.return_value.blob.side_effect = _blob
    self.addCleanup(setattr, tbl, "_ATEXIT_REGISTERED", tbl._ATEXIT_REGISTERED)  # pylint: disable=protected-access
    tbl._ATEXIT_REGISTERED = False  # pylint: disable=protected-access
    with (
        mock.patch.object(tbl, "storage", mock.MagicMock(Client=mock.MagicMock(return_value=client))),
        mock.patch.object(tbl.atexit, "register", wraps=tbl.atexit.register) as spy_atexit,
    ):
      self.assertIn("s1_L06_pos562", tbl.validate_tie_branch_manifest("gs://mock-bkt/a"))
      spy_atexit.assert_called_once_with(tbl.clear_tie_branch_cache)
      self.assertEqual(
          tbl.load_and_validate_tie_branches("gs://mock-bkt/a", "sample_1_prose", 8.0)["s1_L06_pos562"]["sha256"], sha1
      )
      dl_log.clear()
      lb = tbl.load_and_validate_tie_branches("gs://mock-bkt/b", "sample_1_prose", 8.0)
      self.assertEqual((lb["s1_L06_pos562"]["sha256"], lb["s1_L07_dup"]["sha256"]), (sha2, sha2))
      self.assertEqual(
          ([n for n, _ in dl_log if n.endswith(".npz")], len({d for _, d in dl_log})), (["b/alt_branch.npz"], len(dl_log))
      )
      cd = tbl._get_tie_branch_cache_dir()  # pylint: disable=protected-access
      tbl.cleanup_cached_tie_branches("gs://mock-bkt/b", "sample_1_prose")
      self.assertEqual(list(cd.glob("*.npz")), [])
      tbl.clear_tie_branch_cache()
      self.assertFalse(cd.exists() or tbl._CACHE_DIR is not None)  # pylint: disable=protected-access
      with self.assertRaises(FileNotFoundError):
        tbl.validate_tie_branch_manifest("gs://mock-bkt/missing")


if __name__ == "__main__":
  unittest.main()
