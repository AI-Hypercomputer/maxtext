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

"""Reads the JUnit XML test results that the MaxText Package Tests pipeline uploads."""

from __future__ import annotations

import hashlib
import io
import re
import zipfile
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol
from xml.etree import ElementTree

# Artifact naming, e.g. test-results-cpu-post-training-unit-3-33468578834
ARTIFACT_PREFIX = "test-results-"
# Single merged artifact uploaded by track_performance.yml, e.g. merged-test-results-33468578834-1
MERGED_ARTIFACT_PREFIX = "merged-test-results-"
# Per-worker XML filename inside a merged artifact, e.g. test-results-cpu-unit-1of4.xml or test-results-cpu-unit-1.xml
_SHARD_XML = re.compile(r"^test-results-(.+)-(\d+)(?:of\d+)?\.xml$", re.IGNORECASE)

# The flavors ci_pipeline.yml can run on a pull request. tpu7x flavors only run when the
# trigger is not pull_request, so they are not in the default ask list; read_run_tests still
# reports them when their artifacts show up.
KNOWN_FLAVORS = (
    "tpu-unit",
    "tpu-integration",
    "tpu-post-training-unit",
    "tpu-post-training-integration",
    "gpu-unit",
    "gpu-integration",
    "cpu-unit",
    "cpu-integration",
    "cpu-post-training-unit",
    "cpu-post-training-integration",
)

# Suites that are an extra pytest pass inside another flavor's worker rather than a flavor of
# their own: suite id -> the flavor it runs inside.
NESTED_SUITES = {"decoupled": "cpu-unit"}

# Why a suite has no result. Stored next to a None result, never as a count of zero.
REASON_NO_FILE = "no_file_published"
REASON_UPLOAD_EMPTY = "upload_empty"
REASON_ARTIFACT_EXPIRED = "artifact_expired"
# The tick ran with `--skip-tests`, so the artifacts were never asked for. GitHub answers 401 to an
# artifact download without a token, so a tick with no token has to run this way.
REASON_NOT_READ = "not_read_no_token"
# The tick read the zips from an inbox (`--tests-dir`), and no file there had the content GitHub lists for
# this artifact, or GitHub listed no digest to check one against.
REASON_NOT_IN_INBOX = "not_in_inbox"
# The reasons that say a worker's file was lost on the way, not that the worker wrote none.
_LOST_IN_TRANSIT = (REASON_ARTIFACT_EXPIRED, REASON_NOT_IN_INBOX)

# Per-test outcome labels.
STATUS_PASSED = "passed"
STATUS_SKIPPED = "skipped"
STATUS_FAILED = "failed"
STATUS_ERROR = "error"

# Size limits for test-result zips. These zips can come from any pull request, including forks,
# so a zip that is far too big must be refused before it can run the tick out of memory. Real
# files are far smaller: the biggest XML file seen so far is about 285 KB.
#
# The largest zip we download (compressed). A zip that GitHub lists as bigger is not downloaded at
# all, and the bytes that really arrive are counted too, because the listed size is only a note. The same
# limits hold for a zip read from an inbox.
MAX_ARTIFACT_BYTES = 50 * 1024 * 1024
# The largest single XML file inside a zip, unpacked.
MAX_XML_BYTES = 20 * 1024 * 1024
# All the XML files of one zip together, unpacked.
MAX_ZIP_XML_BYTES = 100 * 1024 * 1024
# All the zips of one run together, compressed.
MAX_RUN_ARTIFACT_BYTES = 200 * 1024 * 1024
# All the XML files of all the zips of one run together, unpacked. A run can have many zips, and
# the parsed results of all of them stay in memory until the run is done, so this is what bounds
# the memory one run can use. Real runs need a few MB.
MAX_RUN_XML_BYTES = 100 * 1024 * 1024
# The most artifacts one run may list. Real runs have tens. Each download costs a request from an
# hourly budget that the whole repository shares, so a run with thousands of tiny artifacts could
# use it up.
MAX_RUN_ARTIFACTS = 200

# An artifact's digest as the artifacts endpoint lists it.
_DIGEST = re.compile(r"sha256:([0-9a-fA-F]{64})")
# The marker an inbox writer leaves after all the zips of one run attempt.
_INBOX_MARKER = re.compile(r"attempt-\d+\.done")


class JUnitError(Exception):
  """Raised when an artifact or a JUnit XML file cannot be read, or is too big to be read."""


class GitHubClientLike(Protocol):
  """The part of `github.GitHubClient` this module uses."""

  def paginate(self, path: str, key: str, *, max_items: int | None = None, **params: object) -> list:
    """Follows the pages of a list endpoint and returns the flattened list."""

  def get_bytes(self, url: str, *, max_bytes: int | None = None) -> bytes:
    """Downloads an absolute URL, following redirects, and returns the raw body."""


@dataclass
class ArtifactRef:
  """One `test-results-*` artifact of a workflow run."""

  name: str
  artifact_id: int
  flavor: str
  worker: int
  expired: bool
  size_in_bytes: int
  download_url: str
  run_id: int | None = None
  created_at: str | None = None
  expires_at: str | None = None
  # The SHA-256 of the zip as lowercase hex, from the listing's `sha256:<hex>`; None when absent or malformed.
  digest: str | None = None

  @classmethod
  def from_api(cls, payload: dict) -> ArtifactRef | None:
    """Builds a reference from one entry of the artifacts endpoint."""
    parsed = _split_artifact_name(str(payload.get("name", "")))
    if parsed is None:
      return None
    flavor, worker, run_id = parsed
    return cls(
        name=str(payload.get("name", "")),
        artifact_id=int(payload.get("id", 0)),
        flavor=flavor,
        worker=worker,
        expired=bool(payload.get("expired", False)),
        size_in_bytes=int(payload.get("size_in_bytes", 0)),
        download_url=str(payload.get("archive_download_url", "")),
        run_id=run_id,
        created_at=payload.get("created_at"),
        expires_at=payload.get("expires_at"),
        digest=_sha256_hex(payload.get("digest")),
    )


@dataclass
class MergedArtifactRef:
  """One `merged-test-results-<run_id>-<attempt>` artifact containing all shard XMLs of a run attempt."""

  name: str
  artifact_id: int
  expired: bool
  size_in_bytes: int
  download_url: str
  run_id: int
  attempt: int = 1
  created_at: str | None = None
  expires_at: str | None = None
  # The SHA-256 of the zip as lowercase hex, from the listing's `sha256:<hex>`; None when absent or malformed.
  digest: str | None = None

  @classmethod
  def from_api(cls, payload: dict, run_id: int, attempt: int = 1) -> MergedArtifactRef | None:
    """Builds a merged-artifact reference when `payload` names `merged-test-results-<run_id>-<attempt>`."""
    name = str(payload.get("name", ""))
    if name != f"{MERGED_ARTIFACT_PREFIX}{run_id}-{attempt}":
      return None
    return cls(
        name=name,
        artifact_id=int(payload.get("id", 0)),
        expired=bool(payload.get("expired", False)),
        size_in_bytes=int(payload.get("size_in_bytes", 0)),
        download_url=str(payload.get("archive_download_url", "")),
        run_id=run_id,
        attempt=attempt,
        created_at=payload.get("created_at"),
        expires_at=payload.get("expires_at"),
        digest=_sha256_hex(payload.get("digest")),
    )


ZipRef = ArtifactRef | MergedArtifactRef


@dataclass
class TestRow:
  """One `<testcase>` element."""

  name: str
  classname: str
  duration: float
  status: str
  failure_message: str | None = None
  worker: int | None = None


@dataclass
class SuiteResult:
  """The counts of one suite in one run, from one XML file or several merged."""

  collected: int
  skipped: int
  executed: int
  junit_seconds: float
  tests: list[TestRow]
  failed: int = 0
  errored: int = 0
  reported_tests: int | None = None
  suite_seconds: float | None = None
  hostname: str | None = None
  timestamp: str | None = None
  files: tuple[str, ...] = ()

  @property
  def count_matches_attribute(self) -> bool:
    """True when `<testsuite tests>` agrees with the counted elements."""
    return self.reported_tests is not None and self.reported_tests == self.collected


@dataclass
class SuiteEntry:
  """One suite's outcome in one run: either a result, or the reason there is none."""

  suite_id: str
  result: SuiteResult | None = None
  reason: str | None = None
  nested_in: str | None = None
  per_worker: dict[int, SuiteResult] = field(default_factory=dict)
  missing_workers: dict[int, str] = field(default_factory=dict)

  @property
  def is_partial(self) -> bool:
    """True when there is a result but at least one worker of the flavor is missing from it."""
    return self.result is not None and bool(self.missing_workers)

  @property
  def published_worker_count(self) -> int:
    """How many workers published a file."""
    return len(self.per_worker)


@dataclass
class RunTests:
  """Every suite of one workflow run."""

  run_id: int
  suites: dict[str, SuiteEntry] = field(default_factory=dict)
  artifacts: list[ArtifactRef] = field(default_factory=list)

  def result_for(self, suite_id: str) -> SuiteResult | None:
    """Returns the merged result of one suite, or None when it published nothing."""
    entry = self.suites.get(suite_id)
    return entry.result if entry else None

  def reason_for(self, suite_id: str) -> str | None:
    """Returns the reason code of one suite, or None when it has a result."""
    entry = self.suites.get(suite_id)
    return entry.reason if entry else REASON_NO_FILE


def _sha256_hex(value: object) -> str | None:
  """Reads a listed `sha256:<hex>` digest as lowercase hex, or None when it is absent or malformed."""
  if not isinstance(value, str):
    return None
  match = _DIGEST.fullmatch(value.strip())
  return match.group(1).lower() if match else None


def _split_artifact_name(name: str) -> tuple[str, int, int] | None:
  """Splits a test-result artifact name into flavor, worker and run id."""
  if not name.startswith(ARTIFACT_PREFIX):
    return None
  stem = name[len(ARTIFACT_PREFIX) :]
  parts = stem.split("-")
  if len(parts) < 3:
    return None
  flavor_parts, worker_part, run_part = parts[:-2], parts[-2], parts[-1]
  if not flavor_parts or not worker_part.isdigit() or not run_part.isdigit():
    return None
  flavor = "-".join(flavor_parts)
  if not flavor:
    return None
  return flavor, int(worker_part), int(run_part)


def parse_artifact_name(name: str) -> tuple[str, int] | None:
  """Reads the flavor and worker number out of an artifact name."""
  parsed = _split_artifact_name(name)
  if parsed is None:
    return None
  flavor, worker, _ = parsed
  return flavor, worker


def suite_id_for_file(file_name: str, flavor: str) -> tuple[str, str | None]:
  """Decides which suite an XML file inside an artifact belongs to."""
  base = file_name.rsplit("/", 1)[-1].lower()
  for nested_id, parent in NESTED_SUITES.items():
    if nested_id in base:
      return nested_id, parent
  return flavor, None


def _first_line(text: str | None) -> str | None:
  """Returns the first non-empty line of a message, stripped, or None."""
  if not text:
    return None
  for line in text.splitlines():
    stripped = line.strip()
    if stripped:
      return stripped
  return None


def _float_attr(element: ElementTree.Element, attr: str, file_name: str, default: float = 0.0) -> float:
  """Reads a numeric attribute, defaulting when absent and raising when unreadable."""
  raw = element.get(attr)
  if raw is None or raw.strip() == "":
    return default
  try:
    return float(raw)
  except ValueError as exc:
    raise JUnitError(f"{file_name}: <{element.tag}> has a non-numeric {attr}={raw!r}") from exc


def _int_attr(element: ElementTree.Element, attr: str, file_name: str) -> int | None:
  """Reads an integer attribute, returning None when absent and raising when unreadable."""
  raw = element.get(attr)
  if raw is None or raw.strip() == "":
    return None
  try:
    return int(raw)
  except ValueError as exc:
    raise JUnitError(f"{file_name}: <{element.tag}> has a non-integer {attr}={raw!r}") from exc


def _case_outcome(
    skipped: ElementTree.Element | None,
    failure: ElementTree.Element | None,
    error: ElementTree.Element | None,
) -> tuple[str, str | None]:
  """Turns the outcome children of one `<testcase>` into a label and a message."""
  if error is not None:
    return STATUS_ERROR, _first_line(error.get("message") or error.text)
  if failure is not None:
    return STATUS_FAILED, _first_line(failure.get("message") or failure.text)
  if skipped is not None:
    return STATUS_SKIPPED, None
  return STATUS_PASSED, None


def _testsuite_elements(root: ElementTree.Element, file_name: str) -> list[ElementTree.Element]:
  """Returns the `<testsuite>` elements of a parsed file, whichever root pytest wrote."""
  if root.tag == "testsuite":
    return [root]
  if root.tag == "testsuites":
    return list(root.findall("testsuite"))
  raise JUnitError(f"{file_name}: root element is <{root.tag}>, expected <testsuites> or <testsuite>")


class _RefuseDoctype(ElementTree.TreeBuilder):
  """Builds the element tree as usual, but raises `JUnitError` when the file has a DOCTYPE."""

  def __init__(self, file_name: str) -> None:
    """Builds the builder."""
    super().__init__()
    self._file_name = file_name

  def doctype(self, name: str, pubid: str | None, system: str | None) -> None:
    """Refuses the DOCTYPE, which the parser reports before it reads anything inside it."""
    del name, pubid, system
    raise JUnitError(
        f"{self._file_name}: has a DOCTYPE, which a JUnit file never has "
        "(the entities in one can blow a small file up into a huge one)"
    )


def parse_junit_xml(data: bytes, file_name: str = "<junit xml>") -> SuiteResult:
  """Turns one JUnit XML file into counts and per-test rows."""
  parser = ElementTree.XMLParser(target=_RefuseDoctype(file_name))
  try:
    parser.feed(data)
    root = parser.close()
  except ElementTree.ParseError as exc:
    raise JUnitError(f"{file_name}: not valid XML ({exc})") from exc

  suites = _testsuite_elements(root, file_name)
  rows: list[TestRow] = []
  collected = skipped = failed = errored = 0
  junit_seconds = 0.0
  reported_tests: int | None = None
  suite_seconds: float | None = None
  hostnames: set[str] = set()
  timestamps: set[str] = set()

  for suite in suites:
    attr_tests = _int_attr(suite, "tests", file_name)
    if attr_tests is not None:
      reported_tests = attr_tests if reported_tests is None else reported_tests + attr_tests
    if suite.get("time") is not None:
      suite_seconds = _float_attr(suite, "time", file_name) + (suite_seconds or 0.0)
    if suite.get("hostname"):
      hostnames.add(str(suite.get("hostname")))
    if suite.get("timestamp"):
      timestamps.add(str(suite.get("timestamp")))

    for case in suite.iter("testcase"):
      collected += 1
      duration = _float_attr(case, "time", file_name)
      junit_seconds += duration
      skipped_child = case.find("skipped")
      failure_child = case.find("failure")
      error_child = case.find("error")
      if skipped_child is not None:
        skipped += 1
      if failure_child is not None:
        failed += 1
      if error_child is not None:
        errored += 1
      status, message = _case_outcome(skipped_child, failure_child, error_child)
      rows.append(
          TestRow(
              name=case.get("name", ""),
              classname=case.get("classname", ""),
              duration=duration,
              status=status,
              failure_message=message,
          )
      )

  return SuiteResult(
      collected=collected,
      skipped=skipped,
      executed=collected - skipped,
      junit_seconds=junit_seconds,
      tests=rows,
      failed=failed,
      errored=errored,
      reported_tests=reported_tests,
      suite_seconds=suite_seconds,
      hostname=hostnames.pop() if len(hostnames) == 1 else None,
      timestamp=timestamps.pop() if len(timestamps) == 1 else None,
      files=(file_name,),
  )


def merge_suite_results(results: Iterable[SuiteResult]) -> SuiteResult | None:
  """Adds up the results of one suite across the workers that published a file."""
  parts = list(results)
  if not parts:
    return None
  if len(parts) == 1:
    return parts[0]

  rows: list[TestRow] = []
  collected = skipped = failed = errored = 0
  junit_seconds = 0.0
  reported = 0
  has_reported = False
  suite_seconds = 0.0
  has_suite_seconds = False
  files: list[str] = []
  hostnames = {p.hostname for p in parts}
  timestamps = {p.timestamp for p in parts}

  for part in parts:
    collected += part.collected
    skipped += part.skipped
    failed += part.failed
    errored += part.errored
    junit_seconds += part.junit_seconds
    rows.extend(part.tests)
    files.extend(part.files)
    if part.reported_tests is not None:
      reported += part.reported_tests
      has_reported = True
    if part.suite_seconds is not None:
      suite_seconds += part.suite_seconds
      has_suite_seconds = True

  return SuiteResult(
      collected=collected,
      skipped=skipped,
      executed=collected - skipped,
      junit_seconds=junit_seconds,
      tests=rows,
      failed=failed,
      errored=errored,
      reported_tests=reported if has_reported else None,
      suite_seconds=suite_seconds if has_suite_seconds else None,
      hostname=hostnames.pop() if len(hostnames) == 1 else None,
      timestamp=timestamps.pop() if len(timestamps) == 1 else None,
      files=tuple(files),
  )


def _check_xml_sizes(
    archive: zipfile.ZipFile, members: list[str], artifact_name: str, run_left: int | None = None
) -> int:
  """Refuses a zip whose XML files would unpack too big, before any of them is read."""
  total = 0
  for member in members:
    size = archive.getinfo(member).file_size
    if size > MAX_XML_BYTES:
      raise JUnitError(
          f"{artifact_name}: {member} unpacks to {size:,} bytes; the limit for one XML file is {MAX_XML_BYTES:,} bytes"
      )
    total += size
  if total > MAX_ZIP_XML_BYTES:
    raise JUnitError(
        f"{artifact_name}: all XML files together unpack to {total:,} bytes; the limit is {MAX_ZIP_XML_BYTES:,} bytes"
    )
  if run_left is not None and total > run_left:
    raise JUnitError(
        f"{artifact_name}: its XML files unpack to {total:,} bytes, but the limit for the XML of one run is "
        f"{MAX_RUN_XML_BYTES:,} bytes and only {run_left:,} bytes of it are left"
    )
  return total


def _error_label(error: Exception) -> str:
  """Names the type of an error for a message, e.g. `zlib.error` or `ValueError`."""
  kind = type(error)
  return kind.__name__ if kind.__module__ == "builtins" else f"{kind.__module__}.{kind.__name__}"


def _read_member(archive: zipfile.ZipFile, member: str, artifact_name: str) -> bytes:
  """Reads one XML file out of the zip, taking no more bytes than the zip says it has."""
  # `ZipFile.read` would ask the decompressor for up to 1 GB at once. Asking for the declared size keeps the
  # memory near the size that was checked against the limits. The one extra byte makes zipfile reach the end
  # of the file and run its CRC check, so a file that holds more than it declares fails that check.
  declared = archive.getinfo(member).file_size
  try:
    with archive.open(member) as handle:
      return handle.read(declared + 1)
  except Exception as exc:
    raise JUnitError(f"{artifact_name}: cannot read {member} out of the zip ({_error_label(exc)}: {exc})") from exc


def _parse_zip(
    data: bytes, flavor: str, artifact_name: str, run_xml_left: int | None
) -> tuple[dict[str, SuiteResult], int]:
  """Does the work of `parse_artifact_zip`, and also says how much XML the zip declared."""
  try:
    archive = zipfile.ZipFile(io.BytesIO(data))
  except Exception as exc:
    # More than BadZipFile can come out here: a damaged file name raises UnicodeDecodeError.
    raise JUnitError(f"{artifact_name}: not a readable zip ({_error_label(exc)}: {exc})") from exc

  by_suite: dict[str, list[SuiteResult]] = {}
  with archive:
    members = sorted(n for n in archive.namelist() if n.lower().endswith(".xml") and not n.endswith("/"))
    declared_bytes = _check_xml_sizes(archive, members, artifact_name, run_xml_left)
    for member in members:
      raw = _read_member(archive, member, artifact_name)
      suite_id, _ = suite_id_for_file(member, flavor)
      by_suite.setdefault(suite_id, []).append(parse_junit_xml(raw, file_name=member))

  merged: dict[str, SuiteResult] = {}
  for suite_id, parts in by_suite.items():
    result = merge_suite_results(parts)
    if result is not None:
      merged[suite_id] = result
  return merged, declared_bytes


def parse_artifact_zip(data: bytes, flavor: str, artifact_name: str = "<artifact>") -> dict[str, SuiteResult]:
  """Reads every JUnit file inside one artifact zip."""
  return _parse_zip(data, flavor, artifact_name, None)[0]


def _shard_for_merged_file(file_name: str) -> tuple[str, int, str] | None:
  """Extracts `(parent_flavor, worker, suite_id)` from one XML path inside a merged test-results zip."""
  base = file_name.rsplit("/", 1)[-1]
  match = _SHARD_XML.fullmatch(base)
  if match:
    flavor = match.group(1)
    worker = int(match.group(2))
    if not flavor or worker <= 0:
      return None
    suite_id, parent = suite_id_for_file(file_name, flavor)
    return parent or flavor, worker, suite_id
  # Nested suites uploaded without a shard suffix (e.g. `decoupled.xml` from cpu-unit worker 1).
  suite_id, parent = suite_id_for_file(file_name, "")
  if parent is not None:
    return parent, 1, suite_id
  return None


def _parse_merged_zip(
    data: bytes, artifact_name: str, run_xml_left: int | None
) -> tuple[dict[tuple[str, int], dict[str, SuiteResult]], int]:
  """Reads a `merged-test-results-<run_id>-<attempt>` zip, grouping JUnit files by `(parent_flavor, worker)`."""
  try:
    archive = zipfile.ZipFile(io.BytesIO(data))
  except Exception as exc:
    raise JUnitError(f"{artifact_name}: not a readable zip ({_error_label(exc)}: {exc})") from exc

  by_shard: dict[tuple[str, int], dict[str, list[SuiteResult]]] = {}
  with archive:
    members = sorted(n for n in archive.namelist() if n.lower().endswith(".xml") and not n.endswith("/"))
    declared_bytes = _check_xml_sizes(archive, members, artifact_name, run_xml_left)
    for member in members:
      shard = _shard_for_merged_file(member)
      if shard is None:
        continue
      parent_flavor, worker, suite_id = shard
      raw = _read_member(archive, member, artifact_name)
      by_shard.setdefault((parent_flavor, worker), {}).setdefault(suite_id, []).append(
          parse_junit_xml(raw, file_name=member)
      )

  merged: dict[tuple[str, int], dict[str, SuiteResult]] = {}
  for key, suite_parts in by_shard.items():
    suite_results: dict[str, SuiteResult] = {}
    for suite_id, parts in suite_parts.items():
      result = merge_suite_results(parts)
      if result is not None:
        suite_results[suite_id] = result
    if suite_results:
      merged[key] = suite_results
  return merged, declared_bytes


def parse_merged_artifact_zip(
    data: bytes, artifact_name: str = "<merged artifact>"
) -> dict[tuple[str, int], dict[str, SuiteResult]]:
  """Reads every shard JUnit file inside a `merged-test-results-<run_id>-<attempt>` zip."""
  return _parse_merged_zip(data, artifact_name, None)[0]


def _list_artifact_payloads(client: GitHubClientLike, run_id: int) -> list[dict]:
  """Lists every artifact payload of a workflow run, capped at `MAX_RUN_ARTIFACTS`."""
  payloads = client.paginate(
      f"actions/runs/{run_id}/artifacts", "artifacts", per_page=100, max_items=MAX_RUN_ARTIFACTS + 1
  )
  if len(payloads) > MAX_RUN_ARTIFACTS:
    raise JUnitError(
        f"run {run_id}: it lists more than {MAX_RUN_ARTIFACTS} artifacts, so none were downloaded "
        "(each download costs a request from the hourly budget that the whole repository shares)"
    )
  validated: list[dict] = []
  for payload in payloads:
    if not isinstance(payload, dict):
      raise JUnitError(f"run {run_id}: artifacts endpoint returned a {type(payload).__name__}, expected an object")
    validated.append(payload)
  return validated


def _find_merged_artifact(payloads: Iterable[dict], run_id: int, attempt: int = 1) -> MergedArtifactRef | None:
  """Picks the best `merged-test-results-<run_id>-<attempt>` entry (preferring non-expired with a digest)."""
  candidates = [ref for payload in payloads if (ref := MergedArtifactRef.from_api(payload, run_id, attempt)) is not None]
  if not candidates:
    return None
  for candidate in candidates:
    if not candidate.expired and candidate.digest:
      return candidate
  for candidate in candidates:
    if not candidate.expired:
      return candidate
  return candidates[0]


def list_test_artifacts(client: GitHubClientLike, run_id: int) -> list[ArtifactRef]:
  """Lists the `test-results-*` artifacts of a workflow run."""
  refs: list[ArtifactRef] = []
  for payload in _list_artifact_payloads(client, run_id):
    ref = ArtifactRef.from_api(payload)
    if ref is not None:
      refs.append(ref)
  return refs


def _limit_text(max_bytes: int, run_bound: bool) -> str:
  """Words the limit of one download, and says so when it is what is left of the run's budget."""
  if run_bound:
    return f"{max_bytes:,} bytes, which is what is left of the run's {MAX_RUN_ARTIFACT_BYTES:,}-byte limit"
  return f"{max_bytes:,} bytes"


def _refuse_listed_size(ref: ZipRef, max_bytes: int, limit: str, not_done: str) -> None:
  """Refuses a zip that GitHub lists as bigger than `max_bytes`, before any of it is fetched."""
  if ref.size_in_bytes > max_bytes:
    raise JUnitError(
        f"{ref.name}: the zip is {ref.size_in_bytes:,} bytes and the limit is {limit}, so it was not {not_done}"
    )


def _download_artifact(client: GitHubClientLike, ref: ZipRef, max_bytes: int, run_bound: bool = False) -> bytes:
  """Downloads the zip of one artifact, and refuses a zip that is bigger than `max_bytes`."""
  limit = _limit_text(max_bytes, run_bound)
  _refuse_listed_size(ref, max_bytes, limit, "downloaded")
  try:
    data = client.get_bytes(ref.download_url, max_bytes=max_bytes)
  except JUnitError:
    raise
  except (TypeError, AttributeError):
    raise
  except Exception as exc:
    note = f"; the limit for this download was {limit}" if run_bound else ""
    raise JUnitError(f"{ref.name}: download failed ({type(exc).__name__}: {exc}){note}") from exc
  if len(data) > max_bytes:
    raise JUnitError(f"{ref.name}: the zip came back {len(data):,} bytes and the limit is {limit}")
  return data


def read_artifact_suites(client: GitHubClientLike, ref: ArtifactRef) -> dict[str, SuiteResult]:
  """Downloads one artifact and parses every JUnit file in it."""
  data = _download_artifact(client, ref, MAX_ARTIFACT_BYTES)
  return parse_artifact_zip(data, ref.flavor, artifact_name=ref.name)


def _sha256_file(path: Path) -> str:
  """Returns the SHA-256 of a file as lowercase hex, reading it a piece at a time."""
  digest = hashlib.sha256()
  with path.open("rb") as handle:
    for chunk in iter(lambda: handle.read(1024 * 1024), b""):
      digest.update(chunk)
  return digest.hexdigest()


class ArtifactSource(Protocol):
  """Where `read_run_tests` gets the zip of each artifact from."""

  def fetch(self, run_id: int, ref: ZipRef, max_bytes: int, run_bound: bool) -> bytes | None:
    """Returns the zip of one artifact of the run, or None when this source holds no copy of it.

    Raises `JUnitError` for a zip bigger than `max_bytes`; `run_bound` says that limit is what is left of the
    run's budget.
    """


class GitHubDownloads:
  """Downloads every zip from GitHub, which answers 401 to a download without a token."""

  def __init__(self, client: GitHubClientLike) -> None:
    """Keeps the client the downloads go through."""
    self.client = client

  def fetch(self, run_id: int, ref: ZipRef, max_bytes: int, run_bound: bool) -> bytes:
    """Downloads one zip. Never None: a zip that cannot be downloaded raises `JUnitError`."""
    del run_id
    return _download_artifact(self.client, ref, max_bytes, run_bound)


class InboxDirectory:
  """Reads the zips from copies laid out as `<root>/<run_id>/<file>`, which anyone may have written.

  A file is used only when its SHA-256 equals the digest that GitHub's own artifact listing gives for that
  artifact of that run. File names are ignored: a file with the wrong content, whatever its name, is just a
  file that matches nothing. Each file of a run is hashed once, however often the run is read.
  """

  def __init__(self, root: Path) -> None:
    """Points at the directory; nothing is read yet."""
    self.root = Path(root)
    self.zips_read = 0
    self.zips_missing = 0
    # Run id -> digest -> the files with that content; and the digests that some artifact of the run matched.
    self._files: dict[int, dict[str, list[Path]]] = {}
    self._matched: dict[int, set[str]] = {}

  def has_marker(self, run_id: int, attempt: int) -> bool:
    """True when the writer has left `attempt-<n>.done`, which it writes after the zips of that attempt."""
    return (self.root / str(run_id) / f"attempt-{attempt}.done").is_file()

  def has_digest(self, run_id: int, digest: str | None) -> bool:
    """True when the run's inbox folder holds a file whose SHA-256 equals `digest`."""
    return bool(digest and self._by_digest(run_id).get(digest))

  @property
  def files_unmatched(self) -> int:
    """How many files of the runs read so far hold the content of no artifact of their run."""
    return sum(
        len(paths)
        for run_id, files in self._files.items()
        for digest, paths in files.items()
        if digest not in self._matched[run_id]
    )

  def _by_digest(self, run_id: int) -> dict[str, list[Path]]:
    """Hashes every file of the run's folder but the markers, the first time the run is asked about."""
    files = self._files.get(run_id)
    if files is None:
      files = {}
      folder = self.root / str(run_id)
      if folder.is_dir():
        for path in sorted(folder.iterdir()):
          if path.is_symlink() or not path.is_file() or _INBOX_MARKER.fullmatch(path.name):
            continue
          files.setdefault(_sha256_file(path), []).append(path)
      self._files[run_id] = files
      self._matched[run_id] = set()
    return files

  def fetch(self, run_id: int, ref: ZipRef, max_bytes: int, run_bound: bool) -> bytes | None:
    """Returns the file whose SHA-256 is the artifact's digest, or None when no file of the run has it."""
    limit = _limit_text(max_bytes, run_bound)
    _refuse_listed_size(ref, max_bytes, limit, "read")
    files = self._by_digest(run_id)
    paths = files.get(ref.digest) if ref.digest else None
    if not paths:
      self.zips_missing += 1
      return None
    self._matched[run_id].add(ref.digest)
    size = paths[0].stat().st_size
    if size > max_bytes:
      raise JUnitError(f"{ref.name}: the zip in the inbox is {size:,} bytes and the limit is {limit}")
    self.zips_read += 1
    return paths[0].read_bytes()


def _suites_asked_about(flavors: Iterable[str] | None) -> list[str]:
  """Returns the suite ids to report on: the given flavors plus their nested suites."""
  asked = list(flavors) if flavors is not None else list(KNOWN_FLAVORS)
  for nested_id, parent in NESTED_SUITES.items():
    if parent in asked and nested_id not in asked:
      asked.append(nested_id)
  return asked


def _ensure_entry(suites: dict[str, SuiteEntry], suite_id: str) -> SuiteEntry:
  """Adds an entry for a suite, and for any suite nested inside it, if they are missing."""
  entry = suites.get(suite_id)
  if entry is None:
    entry = SuiteEntry(suite_id=suite_id, reason=REASON_NO_FILE, nested_in=NESTED_SUITES.get(suite_id))
    suites[suite_id] = entry
  for nested_id, parent in NESTED_SUITES.items():
    if parent == suite_id and nested_id not in suites:
      suites[nested_id] = SuiteEntry(suite_id=nested_id, reason=REASON_NO_FILE, nested_in=parent)
  return entry


def _finish_entry(entry: SuiteEntry, missing: dict[tuple[str, int], str], published: dict[str, set[int]]) -> None:
  """Fills in one suite's merged result, its missing workers and its reason code."""
  parent = entry.nested_in or entry.suite_id
  entry.missing_workers = {worker: reason for (flavor, worker), reason in sorted(missing.items()) if flavor == parent}

  if entry.per_worker:
    entry.result = merge_suite_results(entry.per_worker[worker] for worker in sorted(entry.per_worker))
    entry.reason = None
    return

  entry.result = None
  reasons = set(entry.missing_workers.values())
  if published.get(parent) and not reasons.intersection(_LOST_IN_TRANSIT):
    # Some worker of this flavor published a readable file that simply held nothing for this
    # suite, and no worker's file was lost on the way, so the pass did not write a file.
    entry.reason = REASON_NO_FILE
    return

  if REASON_ARTIFACT_EXPIRED in reasons:
    # Alone or mixed with other causes. Expiry is the one no later run can undo, so it is the
    # one named here; `missing_workers` still carries the cause of each worker.
    entry.reason = REASON_ARTIFACT_EXPIRED
  elif REASON_NOT_IN_INBOX in reasons:
    # What a zip that never reached the inbox held is unknown, so neither "empty" nor "no file" can be said.
    entry.reason = REASON_NOT_IN_INBOX
  elif reasons == {REASON_UPLOAD_EMPTY}:
    entry.reason = REASON_UPLOAD_EMPTY
  else:
    entry.reason = REASON_NO_FILE


def _try_read_merged(
    zips: ArtifactSource,
    run_id: int,
    merged: MergedArtifactRef,
    refs: list[ArtifactRef],
    suites: dict[str, SuiteEntry],
) -> RunTests | None:
  """Reads `merged-test-results-<run_id>-<attempt>` from `zips`; returns None to fall back to per-worker zips."""
  if merged.expired:
    return None
  max_bytes = min(MAX_ARTIFACT_BYTES, MAX_RUN_ARTIFACT_BYTES)
  run_bound = MAX_RUN_ARTIFACT_BYTES < MAX_ARTIFACT_BYTES
  if isinstance(zips, InboxDirectory):
    # Skip without bumping `zips_missing` when the inbox holds per-worker zips instead (or nothing at all,
    # in which case the per-worker fallback records the missing workers).
    if not zips.has_digest(run_id, merged.digest):
      return None
  elif merged.size_in_bytes > max_bytes and refs:
    return None

  data = zips.fetch(run_id, merged, max_bytes, run_bound)
  if data is None:
    return None

  shards, _ = _parse_merged_zip(data, merged.name, MAX_RUN_XML_BYTES)
  missing: dict[tuple[str, int], str] = {}
  published: dict[str, set[int]] = {}

  for (parent_flavor, worker), found in sorted(shards.items()):
    _ensure_entry(suites, parent_flavor)
    published.setdefault(parent_flavor, set()).add(worker)
    for suite_id, result in found.items():
      for row in result.tests:
        row.worker = worker
      entry = _ensure_entry(suites, suite_id)
      entry.per_worker[worker] = merge_suite_results([p for p in (entry.per_worker.get(worker), result) if p is not None])

  for ref in sorted(refs, key=lambda r: (r.flavor, r.worker)):
    _ensure_entry(suites, ref.flavor)
    if ref.worker not in published.get(ref.flavor, ()):
      missing[(ref.flavor, ref.worker)] = REASON_ARTIFACT_EXPIRED if ref.expired else REASON_UPLOAD_EMPTY

  for entry in suites.values():
    _finish_entry(entry, missing, published)

  return RunTests(run_id=run_id, suites=suites, artifacts=refs)


def read_run_tests(
    client: GitHubClientLike,
    run_id: int,
    flavors: Iterable[str] | None = None,
    source: ArtifactSource | None = None,
    attempt: int = 1,
) -> RunTests:
  """Reads every test result of one workflow run attempt, the zips from `source` (default: downloads from GitHub)."""
  payloads = _list_artifact_payloads(client, run_id)
  refs = [ref for payload in payloads if (ref := ArtifactRef.from_api(payload)) is not None]
  merged = _find_merged_artifact(payloads, run_id, attempt)
  zips = source if source is not None else GitHubDownloads(client)

  suites: dict[str, SuiteEntry] = {}
  for suite_id in _suites_asked_about(flavors):
    _ensure_entry(suites, suite_id)

  if merged is not None:
    from_merged = _try_read_merged(zips, run_id, merged, refs, suites)
    if from_merged is not None:
      return from_merged

  # One run can have many artifacts, each under the per-artifact limit. The listed sizes are only
  # a note, but a run that lists too much is not worth starting.
  listed_bytes = sum(ref.size_in_bytes for ref in refs if not ref.expired)
  if listed_bytes > MAX_RUN_ARTIFACT_BYTES:
    raise JUnitError(
        f"run {run_id}: its test-result artifacts add up to {listed_bytes:,} bytes and the limit for one run is "
        f"{MAX_RUN_ARTIFACT_BYTES:,} bytes, so none were downloaded"
    )
  # What the run may still download. Every download is counted by the bytes that really came back.
  left = MAX_RUN_ARTIFACT_BYTES
  # What the run may still unpack. The parsed results of every zip stay in memory until the run is
  # done, so the XML is counted too, by the size each zip declares, before any of it is read.
  xml_left = MAX_RUN_XML_BYTES

  missing: dict[tuple[str, int], str] = {}
  published: dict[str, set[int]] = {}

  for ref in sorted(refs, key=lambda r: (r.flavor, r.worker)):
    _ensure_entry(suites, ref.flavor)
    if ref.expired:
      missing[(ref.flavor, ref.worker)] = REASON_ARTIFACT_EXPIRED
      continue
    data = zips.fetch(run_id, ref, min(MAX_ARTIFACT_BYTES, left), left < MAX_ARTIFACT_BYTES)
    if data is None:
      # Only the inbox holds copies, and so only it can lack one.
      missing[(ref.flavor, ref.worker)] = REASON_NOT_IN_INBOX
      continue
    left -= len(data)
    found, xml_bytes = _parse_zip(data, ref.flavor, ref.name, xml_left)
    xml_left -= xml_bytes
    if not found:
      missing[(ref.flavor, ref.worker)] = REASON_UPLOAD_EMPTY
      continue
    published.setdefault(ref.flavor, set()).add(ref.worker)
    for suite_id, result in found.items():
      for row in result.tests:
        row.worker = ref.worker
      entry = _ensure_entry(suites, suite_id)
      entry.per_worker[ref.worker] = merge_suite_results(
          [p for p in (entry.per_worker.get(ref.worker), result) if p is not None]
      )

  if not refs and merged is not None:
    # Only the merged artifact was listed, and it was expired or missing from the inbox.
    reason = REASON_ARTIFACT_EXPIRED if merged.expired else REASON_NOT_IN_INBOX
    if not merged.expired and isinstance(zips, InboxDirectory):
      zips.fetch(run_id, merged, min(MAX_ARTIFACT_BYTES, left), left < MAX_ARTIFACT_BYTES)
    for entry in suites.values():
      entry.result = None
      entry.reason = reason
    return RunTests(run_id=run_id, suites=suites, artifacts=refs)

  for entry in suites.values():
    _finish_entry(entry, missing, published)

  return RunTests(run_id=run_id, suites=suites, artifacts=refs)


def unread_run_tests(run_id: int, flavors: Iterable[str] | None = None, reason: str = REASON_NOT_READ) -> RunTests:
  """Lists a run's suites with no result and one reason, for a run whose artifacts were not asked for."""
  # The same suites `read_run_tests` would report on, nested ones included, so the suite rows keep
  # their shape and the views can still give each suite its wall-clock time from the jobs.
  suites: dict[str, SuiteEntry] = {}
  for suite_id in _suites_asked_about(flavors):
    _ensure_entry(suites, suite_id)
  for entry in suites.values():
    entry.reason = reason
  return RunTests(run_id=run_id, suites=suites)
