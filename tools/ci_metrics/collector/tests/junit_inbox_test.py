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

"""Offline tests for reading test-result zips from an inbox that anyone can write to.

The inbox holds copies of the zips GitHub serves, as `<run_id>/<sha256>.zip`, and an `attempt-<n>.done` marker
per run attempt. The account that writes it is shared with pull request jobs, so a zip is used only when its
SHA-256 equals the digest that GitHub's own artifact listing reports for that artifact of that run. Names count
for nothing: a file with the wrong content under the right name is just a file that matches nothing. The size
limits of a download hold for an inbox copy too. The listing is a fake that fails any download, so nothing here
reaches GitHub.
"""

from __future__ import annotations

import hashlib
import io
import shutil
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from typing import Any
from unittest import mock

# The collector package's parent, so the import stays inside tools/ci_metrics.
_PACKAGE_PARENT = str(Path(__file__).resolve().parents[2])
if _PACKAGE_PARENT not in sys.path:
  sys.path.insert(0, _PACKAGE_PARENT)

from collector import junit

RUN_ID = 50000000001
FLAVOR = "tpu-unit"


def junit_xml(*durations: float, failed: bool = False) -> bytes:
  """Builds a JUnit file with one passing (or failing) test case per duration."""
  outcome = '<failure message="boom">boom</failure>' if failed else ""
  cases = "".join(
      f'<testcase classname="pkg.Mod" name="test_{index}" time="{seconds}">{outcome}</testcase>'
      for index, seconds in enumerate(durations)
  )
  return f'<testsuites><testsuite name="pytest" tests="{len(durations)}">{cases}</testsuite></testsuites>'.encode()


def zip_of(members: dict[str, bytes]) -> bytes:
  """Builds a zip in memory, the way upload-artifact packs one."""
  buffer = io.BytesIO()
  with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
    for name, content in members.items():
      archive.writestr(name, content)
  return buffer.getvalue()


def sha256(data: bytes) -> str:
  """Returns the lowercase hex SHA-256 of some bytes."""
  return hashlib.sha256(data).hexdigest()


def listing_entry(
    worker: int, data: bytes, flavor: str = FLAVOR, digest: str | None = "auto", size: int | None = None
) -> dict[str, Any]:
  """Builds one entry of the artifacts endpoint for a zip, with GitHub's `sha256:<hex>` digest of it."""
  entry: dict[str, Any] = {
      "name": f"test-results-{flavor}-{worker}-{RUN_ID}",
      "id": worker,
      "expired": False,
      "size_in_bytes": len(data) if size is None else size,
      "archive_download_url": f"https://api.github.com/repos/o/r/actions/artifacts/{worker}/zip",
  }
  if digest == "auto":
    entry["digest"] = f"sha256:{sha256(data)}"
  elif digest is not None:
    entry["digest"] = digest
  return entry


class ListingOnlyClient:
  """Answers the artifacts listing; a download fails the test, since the inbox must stand in for it."""

  def __init__(self, entries: list[dict[str, Any]]) -> None:
    self.entries = entries

  def paginate(self, path: str, key: str, *, max_items: int | None = None, **params: object) -> list:
    """Returns the scripted listing."""
    del path, key, max_items, params
    return [dict(entry) for entry in self.entries]

  def get_bytes(self, url: str, *, max_bytes: int | None = None) -> bytes:
    """Fails: with an inbox nothing is downloaded."""
    raise AssertionError(f"downloaded {url} (max_bytes={max_bytes}); the zips must come from the inbox")


class InboxTestCase(unittest.TestCase):
  """Gives each test an empty inbox directory."""

  def setUp(self) -> None:
    super().setUp()
    self.root = Path(tempfile.mkdtemp(prefix="ci-metrics-inbox-"))
    self.addCleanup(shutil.rmtree, self.root, ignore_errors=True)
    self.inbox = junit.InboxDirectory(self.root)

  def put(self, data: bytes, name: str | None = None, run_id: int = RUN_ID) -> Path:
    """Writes a file into the run's folder, by default under the name the inbox writer gives it."""
    path = self.root / str(run_id) / (name or f"{sha256(data)}.zip")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path

  def read(self, *entries: dict[str, Any], flavors: list[str] | None = None, attempt: int = 1) -> junit.RunTests:
    """Reads the run through the inbox, with the given artifacts listing."""
    return junit.read_run_tests(
        ListingOnlyClient(list(entries)), RUN_ID, flavors=flavors or [FLAVOR], source=self.inbox, attempt=attempt
    )

  def set_limits(self, **limits: int) -> None:
    """Replaces size limits of `junit` until the test ends."""
    for name, value in limits.items():
      patch = mock.patch.object(junit, name, value)
      patch.start()
      self.addCleanup(patch.stop)


class DigestTest(unittest.TestCase):
  """`ArtifactRef.digest` comes from the listing's `sha256:<hex>`, or is None."""

  def ref(self, **extra: Any) -> junit.ArtifactRef:
    return junit.ArtifactRef.from_api({"name": f"test-results-{FLAVOR}-1-{RUN_ID}", "id": 1, **extra})

  def test_a_listed_digest_is_kept_as_lowercase_hex(self):
    hex_digest = "AB" * 32
    self.assertEqual(self.ref(digest=f"sha256:{hex_digest}").digest, hex_digest.lower())

  def test_an_absent_or_malformed_digest_is_none(self):
    self.assertIsNone(self.ref().digest)
    for digest in (None, 7, "", "ab" * 32, "md5:" + "ab" * 16, "sha256:" + "ab" * 31, "sha256:" + "zz" * 32):
      with self.subTest(digest=digest):
        self.assertIsNone(self.ref(digest=digest).digest)


class TrustTest(InboxTestCase):
  """Only bytes whose SHA-256 is a digest from GitHub's listing are read."""

  def setUp(self) -> None:
    super().setUp()
    self.real = zip_of({"results.xml": junit_xml(1.5, 2.5)})

  def test_a_matching_zip_is_read_whatever_its_name(self):
    self.put(self.real, name="anything-at-all.zip")

    run = self.read(listing_entry(1, self.real))

    self.assertEqual(run.result_for(FLAVOR).collected, 2)
    self.assertIsNone(run.reason_for(FLAVOR))
    self.assertEqual((self.inbox.zips_read, self.inbox.zips_missing, self.inbox.files_unmatched), (1, 0, 0))

  def test_the_right_name_with_the_wrong_content_is_a_non_match(self):
    forged = zip_of({"results.xml": junit_xml(9.0, failed=True)})
    self.put(forged, name=f"{sha256(self.real)}.zip")

    with mock.patch.object(junit, "parse_junit_xml", wraps=junit.parse_junit_xml) as parser:
      run = self.read(listing_entry(1, self.real))

    parser.assert_not_called()
    entry = run.suites[FLAVOR]
    self.assertIsNone(entry.result)
    self.assertEqual(entry.reason, junit.REASON_NOT_IN_INBOX)
    self.assertEqual(entry.missing_workers, {1: junit.REASON_NOT_IN_INBOX})
    self.assertEqual((self.inbox.zips_read, self.inbox.zips_missing, self.inbox.files_unmatched), (0, 1, 1))

  def test_a_zip_absent_from_the_inbox_is_a_missing_worker(self):
    second = zip_of({"results.xml": junit_xml(4.0)})
    self.put(self.real)

    run = self.read(listing_entry(1, self.real), listing_entry(2, second))

    entry = run.suites[FLAVOR]
    self.assertEqual(entry.result.collected, 2, "worker 1 is still counted")
    self.assertIsNone(entry.reason)
    self.assertTrue(entry.is_partial)
    self.assertEqual(entry.missing_workers, {2: junit.REASON_NOT_IN_INBOX})
    self.assertEqual((self.inbox.zips_read, self.inbox.zips_missing), (1, 1))

  def test_a_run_with_no_folder_has_every_worker_missing(self):
    run = self.read(listing_entry(1, self.real))

    self.assertEqual(run.reason_for(FLAVOR), junit.REASON_NOT_IN_INBOX)
    self.assertEqual(self.inbox.zips_missing, 1)

  def test_an_artifact_listed_without_a_digest_is_never_matched(self):
    self.put(self.real)

    run = self.read(listing_entry(1, self.real, digest=None))

    self.assertEqual(run.suites[FLAVOR].missing_workers, {1: junit.REASON_NOT_IN_INBOX})
    self.assertEqual((self.inbox.zips_read, self.inbox.zips_missing, self.inbox.files_unmatched), (0, 1, 1))

  def test_a_zip_of_another_run_is_not_used(self):
    self.put(self.real, run_id=RUN_ID + 1)

    run = self.read(listing_entry(1, self.real))

    self.assertEqual(run.reason_for(FLAVOR), junit.REASON_NOT_IN_INBOX)

  def test_duplicate_files_are_one_match(self):
    self.put(self.real)
    self.put(self.real, name="copy.zip")

    run = self.read(listing_entry(1, self.real))

    self.assertEqual(run.result_for(FLAVOR).collected, 2, "the copy is not counted again")
    self.assertEqual((self.inbox.zips_read, self.inbox.files_unmatched), (1, 0))

  def test_two_artifacts_with_the_same_bytes_both_read_the_one_file(self):
    self.put(self.real)

    run = self.read(listing_entry(1, self.real), listing_entry(2, self.real))

    self.assertEqual(sorted(run.suites[FLAVOR].per_worker), [1, 2])
    self.assertEqual(self.inbox.zips_read, 2)

  def test_markers_are_not_zips(self):
    self.put(self.real)
    self.put(b"", name="attempt-1.done")

    self.read(listing_entry(1, self.real))

    self.assertEqual(self.inbox.files_unmatched, 0, "a marker is never a candidate zip")
    self.assertTrue(self.inbox.has_marker(RUN_ID, 1))
    self.assertFalse(self.inbox.has_marker(RUN_ID, 2))
    self.assertFalse(self.inbox.has_marker(RUN_ID + 1, 1))

  def test_each_file_of_a_run_is_hashed_once(self):
    second = zip_of({"results.xml": junit_xml(4.0)})
    self.put(self.real)
    self.put(second)
    self.put(b"junk", name="junk.zip")
    entries = (listing_entry(1, self.real), listing_entry(2, second))

    with mock.patch.object(junit, "_sha256_file", wraps=junit._sha256_file) as hasher:  # pylint: disable=protected-access
      self.read(*entries)
      self.read(*entries)

    self.assertEqual(hasher.call_count, 3)
    self.assertEqual(self.inbox.files_unmatched, 1, "the junk file, counted once")


class InboxLimitTest(InboxTestCase):
  """The limits on a downloaded zip hold for a zip read from the inbox."""

  def test_a_zip_listed_over_the_limit_is_not_read(self):
    data = zip_of({"results.xml": junit_xml(1.0)})
    self.put(data)
    self.set_limits(MAX_ARTIFACT_BYTES=len(data) - 1)

    with mock.patch.object(Path, "read_bytes", side_effect=AssertionError("the zip was read")):
      with self.assertRaisesRegex(junit.JUnitError, r"so it was not read"):
        self.read(listing_entry(1, data))

  def test_a_zip_bigger_than_listed_is_refused_by_its_real_size(self):
    # GitHub's size reads as 0 when the listing leaves it out; the copy's own size still counts.
    data = zip_of({"results.xml": junit_xml(1.0)})
    self.put(data)
    self.set_limits(MAX_ARTIFACT_BYTES=len(data) - 1)

    with self.assertRaisesRegex(junit.JUnitError, rf"the zip in the inbox is {len(data):,} bytes"):
      self.read(listing_entry(1, data, size=0))

  def test_the_run_budget_counts_inbox_bytes(self):
    zips = [zip_of({"results.xml": junit_xml(float(worker))}) for worker in (1, 2, 3)]
    for data in zips:
      self.put(data)
    biggest = max(len(data) for data in zips)
    # Room for two zips, not three; the listing claims 10 bytes each, so only the real sizes can stop the run.
    self.set_limits(MAX_ARTIFACT_BYTES=biggest, MAX_RUN_ARTIFACT_BYTES=2 * biggest + 10)

    with self.assertRaisesRegex(junit.JUnitError, r"-3-\d+: the zip in the inbox is .* what is left of the run's"):
      self.read(*(listing_entry(worker, data, size=10) for worker, data in enumerate(zips, start=1)))

  def test_an_xml_file_over_its_limit_is_refused(self):
    data = zip_of({"results.xml": junit_xml(*([1.0] * 50))})
    self.put(data)
    self.set_limits(MAX_XML_BYTES=1000)

    with self.assertRaisesRegex(junit.JUnitError, r"results\.xml unpacks to .* the limit for one XML file is 1,000"):
      self.read(listing_entry(1, data))

  def test_the_xml_of_a_whole_run_is_capped(self):
    zips = [zip_of({"results.xml": junit_xml(*([float(worker)] * 20))}) for worker in (1, 2, 3)]
    for data in zips:
      self.put(data)
    one = len(junit_xml(*([1.0] * 20)))
    self.set_limits(MAX_RUN_XML_BYTES=2 * one + 10)

    with self.assertRaisesRegex(junit.JUnitError, r"-3-\d+: its XML files unpack to .* limit for the XML of one run"):
      self.read(*(listing_entry(worker, data) for worker, data in enumerate(zips, start=1)))


class MissingReasonTest(InboxTestCase):
  """How a suite with no result names its cause when some zips never reached the inbox."""

  def test_a_nested_suite_does_not_claim_no_file_when_its_worker_is_missing(self):
    # `decoupled` runs inside cpu-unit worker 1 only. With worker 1's zip missing and worker 2's read, nothing
    # says the pass wrote no file: its file may be in the missing zip.
    worker_2 = zip_of({"cpu-unit.xml": junit_xml(1.0)})
    worker_1 = zip_of({"cpu-unit.xml": junit_xml(2.0), "decoupled.xml": junit_xml(3.0)})
    self.put(worker_2)

    run = self.read(
        listing_entry(1, worker_1, flavor="cpu-unit"), listing_entry(2, worker_2, flavor="cpu-unit"), flavors=["cpu-unit"]
    )

    self.assertTrue(run.suites["cpu-unit"].is_partial)
    self.assertEqual(run.reason_for("decoupled"), junit.REASON_NOT_IN_INBOX)
    self.assertEqual(run.suites["decoupled"].missing_workers, {1: junit.REASON_NOT_IN_INBOX})

  def test_a_nested_suite_with_every_worker_read_still_says_no_file(self):
    worker_1 = zip_of({"cpu-unit.xml": junit_xml(2.0)})
    self.put(worker_1)

    run = self.read(listing_entry(1, worker_1, flavor="cpu-unit"), flavors=["cpu-unit"])

    self.assertEqual(run.reason_for("decoupled"), junit.REASON_NO_FILE)

  def test_an_empty_upload_and_a_missing_zip_say_not_in_inbox(self):
    empty = zip_of({"notes.txt": b"no xml"})
    absent = zip_of({"results.xml": junit_xml(1.0)})
    self.put(empty)

    run = self.read(listing_entry(1, empty), listing_entry(2, absent))

    self.assertEqual(run.suites[FLAVOR].missing_workers, {1: junit.REASON_UPLOAD_EMPTY, 2: junit.REASON_NOT_IN_INBOX})
    self.assertEqual(run.reason_for(FLAVOR), junit.REASON_NOT_IN_INBOX)

  def test_expiry_still_wins_over_a_missing_zip(self):
    expired = dict(listing_entry(1, b"gone"), expired=True)
    absent = zip_of({"results.xml": junit_xml(1.0)})

    run = self.read(expired, listing_entry(2, absent))

    self.assertEqual(run.reason_for(FLAVOR), junit.REASON_ARTIFACT_EXPIRED)
    self.assertEqual(self.inbox.zips_missing, 1, "an expired artifact is not looked for")

  def test_the_reason_code_is_stable(self):
    self.assertEqual(junit.REASON_NOT_IN_INBOX, "not_in_inbox")


def merged_listing_entry(
    data: bytes,
    artifact_id: int = 999,
    digest: str | None = "auto",
    size: int | None = None,
    expired: bool = False,
    attempt: int = 1,
    name: str | None = None,
) -> dict[str, Any]:
  """Builds one artifacts-endpoint entry for `merged-test-results-<RUN_ID>-<attempt>`."""
  entry: dict[str, Any] = {
      "name": name if name is not None else f"merged-test-results-{RUN_ID}-{attempt}",
      "id": artifact_id,
      "expired": expired,
      "size_in_bytes": len(data) if size is None else size,
      "archive_download_url": f"https://api.github.com/repos/o/r/actions/artifacts/{artifact_id}/zip",
  }
  if digest == "auto":
    entry["digest"] = f"sha256:{sha256(data)}"
  elif digest is not None:
    entry["digest"] = digest
  return entry


class MergedZipInboxTest(InboxTestCase):
  """Reads one `merged-test-results-<run_id>` zip when present, falling back to per-worker zips otherwise."""

  def test_reads_all_flavors_workers_and_nested_suites_from_one_merged_zip(self):
    merged = zip_of(
        {
            "test-results-tpu-unit-1of2.xml": junit_xml(1.5, 2.5),
            "test-results-tpu-unit-2of2.xml": junit_xml(4.0, failed=True),
            "test-results-cpu-unit-1of1.xml": junit_xml(0.5),
            "test-results-decoupled-1of1.xml": junit_xml(0.25),
            "notes.xml": junit_xml(99.0),  # Unknown XML filename is ignored.
        }
    )
    self.put(merged)

    run = self.read(
        merged_listing_entry(merged),
        listing_entry(1, b"w1", flavor="tpu-unit"),
        listing_entry(2, b"w2", flavor="tpu-unit"),
        listing_entry(1, b"c1", flavor="cpu-unit"),
        flavors=["tpu-unit", "cpu-unit"],
    )

    tpu = run.result_for("tpu-unit")
    self.assertIsNotNone(tpu)
    assert tpu is not None
    self.assertEqual((tpu.collected, tpu.failed), (3, 1))
    self.assertEqual(sorted(run.suites["tpu-unit"].per_worker), [1, 2])
    self.assertEqual([t.worker for t in tpu.tests], [1, 1, 2])
    self.assertFalse(run.suites["tpu-unit"].is_partial)

    cpu = run.result_for("cpu-unit")
    dec = run.result_for("decoupled")
    self.assertIsNotNone(cpu)
    self.assertIsNotNone(dec)
    assert cpu is not None and dec is not None
    self.assertEqual(cpu.collected, 1)
    self.assertEqual(dec.collected, 1)
    self.assertEqual((self.inbox.zips_read, self.inbox.zips_missing, self.inbox.files_unmatched), (1, 0, 0))

  def test_worker_absent_from_merged_zip_is_marked_empty_or_expired(self):
    merged = zip_of({"test-results-tpu-unit-1of3.xml": junit_xml(1.0)})
    self.put(merged)
    expired_w3 = dict(listing_entry(3, b"old"), expired=True)

    run = self.read(
        merged_listing_entry(merged),
        listing_entry(1, b"w1"),
        listing_entry(2, b"w2"),
        expired_w3,
    )

    self.assertTrue(run.suites[FLAVOR].is_partial)
    self.assertEqual(
        run.suites[FLAVOR].missing_workers,
        {2: junit.REASON_UPLOAD_EMPTY, 3: junit.REASON_ARTIFACT_EXPIRED},
    )

  def test_forged_merged_zip_is_rejected_and_falls_back_to_missing(self):
    real = zip_of({"test-results-tpu-unit-1of1.xml": junit_xml(1.0)})
    forged = zip_of({"test-results-tpu-unit-1of1.xml": junit_xml(999.0)})
    self.put(forged, name=f"{sha256(real)}.zip")

    run = self.read(merged_listing_entry(real), listing_entry(1, b"w1"))

    self.assertIsNone(run.result_for(FLAVOR))
    self.assertEqual(run.reason_for(FLAVOR), junit.REASON_NOT_IN_INBOX)
    self.assertEqual((self.inbox.zips_read, self.inbox.zips_missing, self.inbox.files_unmatched), (0, 1, 1))

  def test_falls_back_to_per_worker_zips_without_false_missing_count(self):
    w1 = zip_of({"results.xml": junit_xml(2.0)})
    w2 = zip_of({"results.xml": junit_xml(3.0)})
    self.put(w1)
    self.put(w2)

    run = self.read(
        merged_listing_entry(b"merged-not-in-inbox"),
        listing_entry(1, w1),
        listing_entry(2, w2),
    )

    result = run.result_for(FLAVOR)
    self.assertIsNotNone(result)
    assert result is not None
    self.assertEqual(result.collected, 2)
    self.assertEqual((self.inbox.zips_read, self.inbox.zips_missing, self.inbox.files_unmatched), (2, 0, 0))

  def test_only_merged_listed_and_missing_marks_not_in_inbox(self):
    run = self.read(merged_listing_entry(b"absent"))

    self.assertIsNone(run.result_for(FLAVOR))
    self.assertEqual(run.reason_for(FLAVOR), junit.REASON_NOT_IN_INBOX)
    self.assertEqual((self.inbox.zips_read, self.inbox.zips_missing), (0, 1))

  def test_merged_zip_enforces_size_and_xml_limits(self):
    merged = zip_of({"test-results-tpu-unit-1of1.xml": junit_xml(*([1.0] * 50))})
    self.put(merged)

    self.set_limits(MAX_ARTIFACT_BYTES=len(merged) - 1)
    with self.assertRaisesRegex(junit.JUnitError, r"merged-test-results-\d+-\d+: the zip is .* so it was not read"):
      self.read(merged_listing_entry(merged))

    self.set_limits(MAX_ARTIFACT_BYTES=len(merged) + 100, MAX_XML_BYTES=1000)
    with self.assertRaisesRegex(junit.JUnitError, r"unpacks to .* the limit for one XML file is 1,000"):
      self.read(merged_listing_entry(merged))

  def test_github_downloads_prefers_single_merged_zip(self):
    merged = zip_of({"test-results-tpu-unit-1of2.xml": junit_xml(1.0), "test-results-tpu-unit-2of2.xml": junit_xml(2.0)})
    downloaded: list[str] = []

    class FakeClient:
      """Fake GitHub client recording which artifact URLs are downloaded."""

      def paginate(self, path: str, key: str, *, max_items: int | None = None, **params: object) -> list:
        del path, key, max_items, params
        return [
            merged_listing_entry(merged, artifact_id=999),
            listing_entry(1, b"w1"),
            listing_entry(2, b"w2"),
        ]

      def get_bytes(self, url: str, *, max_bytes: int | None = None) -> bytes:
        del max_bytes
        downloaded.append(url)
        return merged

    run = junit.read_run_tests(FakeClient(), RUN_ID, flavors=[FLAVOR])
    result = run.result_for(FLAVOR)
    self.assertIsNotNone(result)
    assert result is not None
    self.assertEqual(result.collected, 2)
    self.assertEqual(downloaded, ["https://api.github.com/repos/o/r/actions/artifacts/999/zip"])

  def test_rerun_attempt_ignores_stale_attempt_1_merged_zip_and_falls_back(self):
    stale_attempt1 = zip_of({"test-results-tpu-unit-1of1.xml": junit_xml(1.0, failed=True)})
    fresh_worker = zip_of({"results.xml": junit_xml(2.0, failed=False)})
    self.put(stale_attempt1)
    self.put(fresh_worker)

    # Attempt 2 has attempt 1's merged zip (and a legacy un-suffixed name) still listed,
    # no merged-test-results-<run_id>-2, and fresh per-worker results.
    run = self.read(
        merged_listing_entry(stale_attempt1, artifact_id=901, attempt=1),
        merged_listing_entry(stale_attempt1, artifact_id=902, name=f"merged-test-results-{RUN_ID}"),
        listing_entry(1, fresh_worker),
        attempt=2,
    )

    result = run.result_for(FLAVOR)
    self.assertIsNotNone(result)
    assert result is not None
    self.assertEqual((result.collected, result.failed), (1, 0))
    self.assertEqual(result.tests[0].duration, 2.0)

  def test_reads_matching_attempt_merged_zip_when_multiple_attempts_exist(self):
    attempt1_merged = zip_of({"test-results-tpu-unit-1of1.xml": junit_xml(1.5, failed=True)})
    attempt2_merged = zip_of({"test-results-tpu-unit-1of1.xml": junit_xml(2.5, failed=False)})
    self.put(attempt1_merged)
    self.put(attempt2_merged)
    entries = (
        merged_listing_entry(attempt1_merged, artifact_id=901, attempt=1),
        merged_listing_entry(attempt2_merged, artifact_id=902, attempt=2),
        listing_entry(1, b"w1"),
    )

    run2 = self.read(*entries, attempt=2)
    run1 = self.read(*entries, attempt=1)
    res2, res1 = run2.result_for(FLAVOR), run1.result_for(FLAVOR)
    self.assertIsNotNone(res2)
    self.assertIsNotNone(res1)
    assert res2 is not None and res1 is not None
    self.assertEqual((res2.collected, res2.failed, res2.tests[0].duration), (1, 0, 2.5))
    self.assertEqual((res1.collected, res1.failed, res1.tests[0].duration), (1, 1, 1.5))


if __name__ == "__main__":
  unittest.main()
