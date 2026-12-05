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

"""Unit tests for `.github/scripts/extract_pathways.py`."""

import http.client
import importlib.util
import io
import pathlib
import stat
import tarfile
from unittest import mock
import urllib.error
import urllib.request

import pytest

_SPEC = importlib.util.spec_from_file_location(
    "extract_pathways", pathlib.Path(__file__).resolve().parents[2] / ".github/scripts/extract_pathways.py"
)
extract_pathways = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(extract_pathways)


def _resp(body=b"", headers=None, read_exc=None):
  resp = mock.MagicMock()
  resp.__enter__.return_value = resp
  resp.headers = headers or {}
  resp.read.side_effect = read_exc if read_exc is not None else lambda: body
  return resp


def _http_error(code):
  return urllib.error.HTTPError("https://example.invalid", code, f"HTTP {code}", {}, None)


def _make_tar_gz(entries):
  """Create an in-memory .tar.gz archive from (name, content, mode) entries."""
  buf = io.BytesIO()
  with tarfile.open(fileobj=buf, mode="w:gz") as tar:
    for name, content, mode in entries:
      info = tarfile.TarInfo(name=name)
      info.mode = mode
      if isinstance(content, tuple):
        info.type, info.linkname = content
      elif content is None:
        info.type = tarfile.DIRTYPE
      else:
        info.size = len(content)
      tar.addfile(info, io.BytesIO(content) if isinstance(content, bytes) else None)
  return buf.getvalue()


def _install_urlopen(monkeypatch, outcomes):
  """Patch urlopen and time.sleep, returning call and sleep lists."""
  calls, sleeps, remaining = [], [], list(outcomes)

  def _fake_urlopen(req, timeout=None):
    calls.append((req.full_url, timeout))
    outcome = remaining.pop(0)
    if isinstance(outcome, BaseException):
      raise outcome
    return outcome

  monkeypatch.setattr(urllib.request, "urlopen", _fake_urlopen)
  monkeypatch.setattr(extract_pathways.time, "sleep", sleeps.append)
  return calls, sleeps


@pytest.mark.parametrize(
    "failures,expected_sleeps",
    [
        ([_http_error(503), _http_error(503)], [5, 15]),
        ([_resp(read_exc=http.client.IncompleteRead(b"partial", 10))], [5]),
        ([_http_error(429)], [5]),
        ([urllib.error.URLError("dns reset")], [5]),
        ([TimeoutError("timed out")], [5]),
    ],
)
def test_fetch_bytes_retries_transient_errors(monkeypatch, failures, expected_sleeps):
  outcomes = [*failures, _resp(b"ok", {"X-Test": "1"})]
  calls, sleeps = _install_urlopen(monkeypatch, outcomes)
  body, headers = extract_pathways.fetch_bytes("https://example.invalid/blob")
  assert body == b"ok" and headers["X-Test"] == "1"
  assert len(calls) == len(outcomes) and sleeps == expected_sleeps


@pytest.mark.parametrize(
    "outcomes,code,sleeps_exp",
    [([_http_error(404)], 404, []), ([_http_error(503) for _ in range(3)], 503, [5, 15])],
)
def test_fetch_bytes_raises_on_fatal_or_exhausted(monkeypatch, outcomes, code, sleeps_exp):
  calls, sleeps = _install_urlopen(monkeypatch, outcomes)
  with pytest.raises(urllib.error.HTTPError) as exc_info:
    extract_pathways.fetch_bytes("https://example.invalid/err")
  assert exc_info.value.code == code and len(calls) == len(outcomes) and sleeps == sleeps_exp


def test_extract_image_layers_filters_paths_and_sets_modes(monkeypatch, tmp_path):
  entries = (
      ("usr/grte/lib64", None, 0o755),
      ("usr/grte/lib64/libc.so", b"so-bytes", 0o644),
      ("./usr/pathways/run/cloud_pathways_server_sanitized", b"bin-bytes", 0o644),
      ("usr/pathways/config..v1.txt", b"cfg", 0o644),
      ("usr/pathways/run/current", (tarfile.SYMTYPE, "cloud_pathways_server_sanitized"), 0o777),
      ("/etc/passwd", b"pwned", 0o644),
      ("../escape", b"pwned", 0o644),
      ("usr/grte/../../etc/shadow", b"pwned", 0o644),
      ("usr/grte-evil/x", b"pwned", 0o644),
      ("bin/sh", b"pwned", 0o755),
      ("usr/grte/lib64/hard", (tarfile.LNKTYPE, "usr/grte/lib64/libc.so"), 0o644),
  )
  tok_r, man_r = _resp(b'{"token":"t"}'), _resp(b'{"layers":[{"digest":"d"}]}', {"Docker-Content-Digest": "d"})
  calls, _ = _install_urlopen(monkeypatch, [tok_r, man_r, _resp(_make_tar_gz(entries))])
  monkeypatch.setattr(extract_pathways, "ROOT_DIR", str(tmp_path))

  extract_pathways.extract_image_layers("cloud-tpu-v2-images/pathways/server")

  assert len(calls) == 3
  for rel, data, mode_mask in (
      ("usr/grte/lib64/libc.so", b"so-bytes", 0o755),
      ("usr/pathways/run/cloud_pathways_server_sanitized", b"bin-bytes", 0o755),
      ("usr/pathways/config..v1.txt", b"cfg", 0o644),
  ):
    path = tmp_path / rel
    assert path.read_bytes() == data and stat.S_IMODE(path.stat().st_mode) == mode_mask
  assert (tmp_path / "usr/pathways/run/current").is_symlink()
  for blocked in ("etc/passwd", "etc/shadow", "escape", "usr/grte-evil/x", "bin/sh", "usr/grte/lib64/hard"):
    assert not (tmp_path / blocked).exists() and not (tmp_path / blocked).is_symlink()
  assert not (tmp_path.parent / "escape").exists()


def test_extract_tar_bytes_propagates_write_errors(monkeypatch, tmp_path):
  monkeypatch.setattr("builtins.open", mock.MagicMock(side_effect=OSError("disk full")))
  with pytest.raises(OSError, match="disk full"):
    extract_pathways.extract_tar_bytes(_make_tar_gz([("usr/grte/a.so", b"x", 0o644)]), root_dir=str(tmp_path))
