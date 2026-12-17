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

import hashlib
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


def _sha256(data):
  return f"sha256:{hashlib.sha256(data).hexdigest()}"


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
      ("./usr/pathways/run/cloud_pathways_server_sanitized", b"bin-bytes", 0o666),
      ("usr/pathways/config..v1.txt", b"cfg", 0o666),
      ("usr/pathways/suid_bin", b"suid", 0o4755),
      ("usr/pathways/sgid_bin", b"sgid", 0o2777),
      ("usr/pathways/run/current", (tarfile.SYMTYPE, "cloud_pathways_server_sanitized"), 0o777),
      ("/etc/passwd", b"pwned", 0o644),
      ("../escape", b"pwned", 0o644),
      ("usr/grte/../../etc/shadow", b"pwned", 0o644),
      ("usr/grte-evil/x", b"pwned", 0o644),
      ("bin/sh", b"pwned", 0o755),
      ("usr/grte/lib64/hard", (tarfile.LNKTYPE, "usr/grte/lib64/libc.so"), 0o644),
  )
  tar_bytes = _make_tar_gz(entries)
  digest = _sha256(tar_bytes)
  man_bytes = f'{{"layers":[{{"digest":"{digest}"}}]}}'.encode()
  man_digest = _sha256(man_bytes)
  tok_r = _resp(b'{"token":"t"}')
  man_r = _resp(man_bytes, {"Docker-Content-Digest": man_digest})
  calls, _ = _install_urlopen(monkeypatch, [tok_r, man_r, _resp(tar_bytes)])
  monkeypatch.setattr(extract_pathways, "ROOT_DIR", str(tmp_path))
  monkeypatch.setitem(extract_pathways.PATHWAYS_IMAGES, "cloud-tpu-v2-images/pathways/server", man_digest)

  extract_pathways.extract_image_layers("cloud-tpu-v2-images/pathways/server")

  assert len(calls) == 3
  for rel, data, mode_mask in (
      ("usr/grte/lib64/libc.so", b"so-bytes", 0o755),
      ("usr/pathways/run/cloud_pathways_server_sanitized", b"bin-bytes", 0o755),
      ("usr/pathways/config..v1.txt", b"cfg", 0o644),
      ("usr/pathways/suid_bin", b"suid", 0o755),
      ("usr/pathways/sgid_bin", b"sgid", 0o755),
  ):
    path = tmp_path / rel
    assert path.read_bytes() == data and stat.S_IMODE(path.stat().st_mode) == mode_mask
  for rel_dir in ("usr/grte/lib64", "usr/pathways/run"):
    assert stat.S_IMODE((tmp_path / rel_dir).stat().st_mode) == 0o755
  assert (tmp_path / "usr/pathways/run/current").is_symlink()
  for blocked in ("etc/passwd", "etc/shadow", "escape", "usr/grte-evil/x", "bin/sh", "usr/grte/lib64/hard"):
    assert not (tmp_path / blocked).exists() and not (tmp_path / blocked).is_symlink()
  assert not (tmp_path.parent / "escape").exists()


def test_extract_tar_bytes_propagates_write_errors(monkeypatch, tmp_path):
  monkeypatch.setattr("builtins.open", mock.MagicMock(side_effect=OSError("disk full")))
  with pytest.raises(OSError, match="disk full"):
    extract_pathways.extract_tar_bytes(_make_tar_gz([("usr/grte/a.so", b"x", 0o644)]), root_dir=str(tmp_path))


def test_fetch_bytes_verifies_sha256_and_retries_mismatch(monkeypatch):
  calls, sleeps = _install_urlopen(monkeypatch, [_resp(b"corrupt"), _resp(b"ok")])
  body, _ = extract_pathways.fetch_bytes(
      "https://example.invalid/blob", retry_delays=(1, 2), expected_digest=_sha256(b"ok")
  )
  assert body == b"ok" and len(calls) == 2 and sleeps == [1]


@pytest.mark.parametrize(
    "outcomes,digest,exp_calls,exp_sleeps",
    [
        ([_resp(b"bad"), _resp(b"bad"), _resp(b"bad")], _sha256(b"good"), 3, [5, 15]),
        ([_resp(b"ok")], "", 0, []),
        ([_resp(b"ok")], "md5:abc", 0, []),
        ([_resp(b"ok")], "sha256:bad", 0, []),
        ([ValueError("unknown url type")], None, 1, []),
    ],
)
def test_fetch_bytes_digest_failures(monkeypatch, outcomes, digest, exp_calls, exp_sleeps):
  calls, sleeps = _install_urlopen(monkeypatch, outcomes)
  with pytest.raises(ValueError):
    extract_pathways.fetch_bytes("https://example.invalid/blob", expected_digest=digest)
  assert len(calls) == exp_calls and sleeps == exp_sleeps


def test_extract_image_layers_rejects_mismatched_layer(monkeypatch, tmp_path):
  bad_tar = _make_tar_gz([("usr/grte/pwned", b"x", 0o644)])
  man_bytes = f'{{"layers":[{{"digest":"{_sha256(b"real")}"}}]}}'.encode()
  man_r = _resp(man_bytes)
  _, sleeps = _install_urlopen(monkeypatch, [_resp(b'{"token":"t"}'), man_r, *[_resp(bad_tar)] * 3])
  monkeypatch.setattr(extract_pathways, "ROOT_DIR", str(tmp_path))
  monkeypatch.setitem(extract_pathways.PATHWAYS_IMAGES, "cloud-tpu-v2-images/pathways/server", _sha256(man_bytes))
  with pytest.raises(ValueError):
    extract_pathways.extract_image_layers("cloud-tpu-v2-images/pathways/server")
  assert sleeps == [5, 15] and not (tmp_path / "usr/grte/pwned").exists()


def test_extract_image_layers_rejects_mismatched_manifest(monkeypatch, tmp_path):
  bad_man = _resp(b'{"layers":[]}')
  _, sleeps = _install_urlopen(monkeypatch, [_resp(b'{"token":"t"}'), bad_man, bad_man, bad_man])
  monkeypatch.setattr(extract_pathways, "ROOT_DIR", str(tmp_path))
  with pytest.raises(ValueError):
    extract_pathways.extract_image_layers("cloud-tpu-v2-images/pathways/server")
  assert sleeps == [5, 15]


def test_extract_tar_bytes_preserves_usr_mode_and_unlinks_symlink_safely(tmp_path):
  usr, secret = tmp_path / "usr", tmp_path / "secret"
  usr.mkdir()
  usr.chmod(0o750)
  secret.write_bytes(b"s")
  secret.chmod(0o600)
  (usr / "grte").symlink_to(secret)
  (usr / "pathways/run").mkdir(parents=True)
  (usr / "pathways/run/launcher").symlink_to(secret)
  dangling_target = tmp_path / "does-not-exist"
  (usr / "pathways/run/dangling").symlink_to(dangling_target)
  readonly_file = usr / "pathways/readonly.txt"
  readonly_file.write_bytes(b"old")
  readonly_file.chmod(0o444)
  readonly_dir = usr / "pathways/ro_dir"
  readonly_dir.mkdir()
  readonly_dir.chmod(0o555)
  tar_bytes = _make_tar_gz(
      [
          ("usr/grte", None, 0o755),
          ("usr/pathways", None, 0o755),
          ("usr/pathways/ro_dir", None, 0o755),
          ("usr/pathways/ro_dir/item.txt", b"new", 0o644),
          ("usr/pathways/readonly.txt", b"updated", 0o644),
          ("usr/pathways/run/launcher", b"bin", 0o644),
          ("usr/pathways/run/dangling", b"fixed", 0o644),
      ]
  )
  extract_pathways.extract_tar_bytes(tar_bytes, root_dir=str(tmp_path))
  launcher = usr / "pathways/run/launcher"
  dangling = usr / "pathways/run/dangling"
  assert stat.S_IMODE(usr.stat().st_mode) == 0o750 and stat.S_IMODE(secret.stat().st_mode) == 0o600
  assert (usr / "grte").is_dir() and not (usr / "grte").is_symlink() and not launcher.is_symlink()
  assert stat.S_IMODE((usr / "grte").stat().st_mode) == 0o755
  assert stat.S_IMODE((usr / "pathways").stat().st_mode) == 0o755
  assert stat.S_IMODE(readonly_dir.stat().st_mode) == 0o755
  assert (readonly_dir / "item.txt").read_bytes() == b"new"
  assert readonly_file.read_bytes() == b"updated" and stat.S_IMODE(readonly_file.stat().st_mode) == 0o644
  assert not dangling.is_symlink() and not dangling_target.exists() and dangling.read_bytes() == b"fixed"
  assert launcher.read_bytes() == b"bin" and stat.S_IMODE(launcher.stat().st_mode) == 0o755


@pytest.mark.parametrize(
    "entries,poison",
    [
        ([("usr/pathways/link", (tarfile.SYMTYPE, "/etc/passwd"), 0o777)], None),
        ([("usr/pathways/link", (tarfile.SYMTYPE, "../../etc/passwd"), 0o777)], None),
        ([("usr/pathways/link", (tarfile.SYMTYPE, "../grte/libc.so"), 0o777)], None),
        (
            [
                ("usr/pathways/a/b/link1", (tarfile.SYMTYPE, "link2/../../.."), 0o777),
                ("usr/pathways/a/b/link2", (tarfile.SYMTYPE, "../.."), 0o777),
            ],
            None,
        ),
        ([("usr/grte", (tarfile.SYMTYPE, "/etc"), 0o777)], None),
        ([("usr/grte", b"not-a-dir", 0o644)], None),
        ([("usr/grte", None, 0o755)], "usr"),
        ([("usr/pathways/evil/sub/pwned", b"x", 0o644)], "evil"),
    ],
)
def test_extract_tar_bytes_rejects_escaping_symlinks_and_poisoned_dirs(tmp_path, entries, poison):
  outside = tmp_path / "outside"
  outside.mkdir()
  if poison == "usr":
    (tmp_path / "usr").symlink_to(outside)
  elif poison == "evil":
    (tmp_path / "usr/pathways").mkdir(parents=True)
    (tmp_path / "usr/pathways/evil").symlink_to(outside)
  with pytest.raises(ValueError):
    extract_pathways.extract_tar_bytes(_make_tar_gz(entries), root_dir=str(tmp_path))
  assert not (outside / "grte").exists() and not (outside / "sub").exists()
  assert poison is not None or not (tmp_path / "usr").exists()
