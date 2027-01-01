# Copyright 2023–2027 Google LLC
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

"""Unit tests for .github/scripts/check_oss_hygiene.py."""

import contextlib
import importlib.util
import io
import os
import pathlib
import tempfile
import unittest
from unittest import mock

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
_SCRIPT_PATH = REPO_ROOT / ".github" / "scripts" / "check_oss_hygiene.py"


def _load_module():
  spec = importlib.util.spec_from_file_location("check_oss_hygiene", _SCRIPT_PATH)
  module = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(module)
  return module


class OssHygieneCheckTest(unittest.TestCase):
  """Tests rule matching, benign patterns, and non-echoing output."""

  def test_detects_all_internal_and_permission_patterns_without_echoing(self):
    mod = _load_module()
    cases = [
        (
            "internal_corp_url",
            "https://sentinel-host.corp." + "google.com/sentinel_path",
        ),
        (
            "internal_googleplex_url",
            "https://sentinel-host.google" + "plex.com/sentinel_path",
        ),
        ("internal_monorepo_path", "google" + "3/sentinel/secret_dir/file.py"),
        ("internal_shortn_link", "http://short" + "n/SentinelToken123"),
        ("internal_shortn_link", "SHORT" + "N/SentinelToken123"),
        (
            "internal_go_link",
            "See (" + "go" + "/sentinel-design-doc) for details",
        ),
        ("internal_go_link", "`" + "go" + "/sentinel-design`"),
        ("internal_cl_id", "Follow-up to " + "cl" + "/987654321 for sentinel"),
        ("internal_xid", "Run " + "xid" + "/987654321 failed"),
        ("world_writable_chmod", "sudo chmod 777 /tmp/sentinel_file"),
        ("world_writable_chmod", "chmod -R 0777 /tmp/sentinel_dir"),
        ("world_writable_chmod", "os.chmod('/tmp/sentinel_file', 0o777)"),
        (
            "world_writable_chmod",
            "pathlib.Path('/tmp/sentinel_file').chmod(0o777)",
        ),
        (
            "developer_home_path",
            "/usr/local/google/home/sentineluser/work/file.py",
        ),
        (
            "developer_home_path",
            "`/usr/local/google/home/sentineluser/work/`",
        ),
        ("todo_personal_username", "TODO(sentineluser): clean up"),
        ("todo_personal_username", "TODO(sentinel_a, sentinel_b): clean up"),
        ("todo_personal_username", "TODO(b/123456, sentineluser): clean up"),
        ("todo_personal_username", "TODO(@sentineluser): clean up"),
        ("todo_personal_username", "TODO(sentineluser@): clean up"),
        ("todo_personal_username", "TODO(sentineluser@example.com): clean up"),
        ("todo_personal_username", "TODO(sentinel_a/sentinel_b): clean up"),
        (
            "todo_personal_username",
            "TODO(sentinel_a/sentinel_b@example.com): clean up",
        ),
        ("todo_personal_username", "TODO (sentineluser) clean up"),
        ("todo_personal_username", "TODO sentineluser: clean up"),
        ("todo_personal_username", "TODO @sentineluser: clean up"),
        ("todo_personal_username", "TODO sentineluser@: clean up"),
        ("todo_personal_username", "TODO sentineluser@example.com: clean up"),
        ("todo_personal_username", "TODO sentinel_a/sentinel_b: clean up"),
        (
            "todo_personal_username",
            "TODO sentinel_a/sentinel_b@example.com: clean up",
        ),
        ("todo_personal_username", "TODO a: clean up"),
        ("todo_personal_username", "TODO sentinel_a, sentinel_b: clean up"),
        ("todo_personal_username", "TODO b/123456, sentineluser: clean up"),
        ("todo_personal_username", "TODO #1234, sentineluser: clean up"),
    ]
    with tempfile.TemporaryDirectory() as tmp_dir:
      root = pathlib.Path(tmp_dir)
      for idx, (expected_rule, line_text) in enumerate(cases):
        rel = f"sample_{idx}.py"
        (root / rel).write_text(f"# {line_text}\n", encoding="utf-8")
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
          rc = mod.main(["--root", str(root), "--files", rel])
        output = buf.getvalue()
        self.assertEqual(rc, 1, f"Expected failure for {expected_rule}")
        self.assertIn(f"{rel}:1: matched rule '{expected_rule}'", output)
        self.assertNotIn("sentinel", output.lower())
        self.assertNotIn("987654321", output)

  def test_detects_pr_metadata_without_echoing(self):
    mod = _load_module()
    with tempfile.TemporaryDirectory() as tmp_dir:
      buf = io.StringIO()
      env = {
          "PR_TITLE": "Fix issue from " + "go" + "/sentinel-pr-title",
          "PR_BODY": "Details in " + "cl" + "/987654321\nClean line",
      }
      with mock.patch.dict(os.environ, env):
        with contextlib.redirect_stdout(buf):
          rc = mod.main(["--root", tmp_dir, "--check-pr-env"])
      output = buf.getvalue()
      self.assertEqual(rc, 1)
      self.assertIn("PR_TITLE: matched rule 'internal_go_link'", output)
      self.assertIn("PR_BODY:1: matched rule 'internal_cl_id'", output)
      self.assertNotIn("sentinel-pr-title", output)
      self.assertNotIn("987654321", output)

  def test_check_pr_env_passes_when_empty_or_clean(self):
    mod = _load_module()
    with tempfile.TemporaryDirectory() as tmp_dir:
      for env in (
          {},
          {"PR_TITLE": "", "PR_BODY": ""},
          {"PR_TITLE": "Fix attention mask shapes", "PR_BODY": "FIXES: #1234"},
          {
              "PR_TITLE": "Fix attention mask shapes",
              "PR_BODY": "FIXES: b/123456\nDetails in b/987654321",
          },
          {
              "PR_TITLE": "Replace chmod 777 with 0644",
              "PR_BODY": ("Avoids chmod 777; checks short" + "n/ and experimental/" + "users/ prefixes."),
          },
          {
              "PR_TITLE": "Disallow TODO(alice) tags",
              "PR_BODY": "Prevents TODO(alice) regressions.",
          },
      ):
        cleaned = {k: v for k, v in os.environ.items() if k not in ("PR_TITLE", "PR_BODY")}
        cleaned.update(env)
        buf = io.StringIO()
        with mock.patch.dict(os.environ, cleaned, clear=True):
          with contextlib.redirect_stdout(buf):
            rc = mod.main(["--root", tmp_dir, "--check-pr-env"])
        self.assertEqual(rc, 0, f"Unexpected failure for env={env!r}: {buf.getvalue()}")
        self.assertEqual(buf.getvalue(), "")

  def test_benign_and_allowed_patterns_pass(self):
    mod = _load_module()
    benign_lines = [
        "shortness = 1",
        "ShortName = 'ok'",
        ("option go_package =" ' "github.com/tensorflow/tensorflow/tensorflow/go/core/example";'),
        "sample = _inline_hashed_normal('ergo/moments', (1,))",
        "mib = round(b/1024/1024, 2)",
        "platform_version = 'Pathways\\ncl/42'",
        "perms = unix_mode & 0o777",
        "--mix-file /home/.../OLMo-mix-0925-official.txt",
        "/home/ubuntu/maxtext/file.py",
        "/home/runner/work/maxtext/file.py",
        "/home/user/project/file.py",
        "# TODO(b/123456789): track follow-up",
        "# FIXES: b/123456",
        "# Narrow chmod 0644 instead of 777",
        "# Block short" + "n/ and experimental/" + "users/ prefixes",
        "# TODO(b/123456789, b/987654321): track follow-up",
        "# TODO(#1234): track GitHub issue",
        "# TODO(AI-Hypercomputer/maxtext#1234): track cross-repo issue",
        "# TODO(https://github.com/PyCQA/pylint/issues/3352): link",
        "# TODO(m3): move to TrainingConfig",
        "# TODO(set this to 16 when unfused RHT is supported)",
        "# TODO: fix later",
        "# TODO https://github.com/PyCQA/pylint/issues/3352 clean up",
        "# TODO gs://bucket/path clean up",
        "# TODO b/123456789, b/987654321: track follow-up",
        "def todo(user): return user",
    ]
    with tempfile.TemporaryDirectory() as tmp_dir:
      root = pathlib.Path(tmp_dir)
      (root / "clean.py").write_text("\n".join(benign_lines) + "\n", encoding="utf-8")

      buf = io.StringIO()
      with contextlib.redirect_stdout(buf):
        rc = mod.main(["--root", str(root)])
      self.assertEqual(rc, 0, buf.getvalue())

  def test_skips_directories_binary_self_exempt_and_exclude_prefix(self):
    mod = _load_module()
    with tempfile.TemporaryDirectory() as tmp_dir:
      root = pathlib.Path(tmp_dir)
      (root / "venv").mkdir()
      (root / "venv" / "third_party.py").write_text("http://" + "go" + "/sentinel-venv\n", encoding="utf-8")
      (root / "binary.bin").write_bytes(b"\x00http://" + b"go" + b"/sentinel-bin\n")
      (root / "non_utf8.txt").write_bytes(b"\xff\xfehttp://" + b"go" + b"/sentinel-latin\n")

      for rel in (
          ".github/scripts/check_oss_hygiene.py",
          "tests/dev/oss_hygiene_test.py",
      ):
        target = root / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("http://" + "go" + "/sentinel-self\n", encoding="utf-8")

      (root / "ignored_dir").mkdir()
      (root / "ignored_dir" / "sample.py").write_text("http://" + "go" + "/sentinel-ignored\n", encoding="utf-8")

      buf = io.StringIO()
      with contextlib.redirect_stdout(buf):
        rc = mod.main(["--root", str(root), "--exclude-prefix", "ignored_dir/"])
      self.assertEqual(rc, 0, buf.getvalue())
      self.assertEqual(buf.getvalue(), "")

      buf_files = io.StringIO()
      with contextlib.redirect_stdout(buf_files):
        rc_files = mod.main(
            [
                "--root",
                str(root),
                "--files",
                ".github/scripts/check_oss_hygiene.py",
                "tests/dev/oss_hygiene_test.py",
            ]
        )
      self.assertEqual(rc_files, 0, buf_files.getvalue())
      self.assertEqual(buf_files.getvalue(), "")

      buf_hit = io.StringIO()
      with contextlib.redirect_stdout(buf_hit):
        rc_hit = mod.main(["--root", str(root)])
      self.assertEqual(rc_hit, 1)
      self.assertEqual(
          buf_hit.getvalue().strip(),
          "ignored_dir/sample.py:1: matched rule 'internal_go_link'",
      )

  def test_files_from_stdin0_scopes_scan_and_handles_empty_input(self):
    mod = _load_module()
    with tempfile.TemporaryDirectory() as tmp_dir:
      root = pathlib.Path(tmp_dir)
      (root / "clean.py").write_text("# clean\n", encoding="utf-8")
      (root / "space name.py").write_text("# http://" + "go" + "/sentinel-space\n", encoding="utf-8")
      (root / "unrelated_dirty.py").write_text("# http://" + "go" + "/sentinel-unrelated\n", encoding="utf-8")
      self_exempt = root / ".github" / "scripts" / "check_oss_hygiene.py"
      self_exempt.parent.mkdir(parents=True, exist_ok=True)
      self_exempt.write_text("# http://" + "go" + "/sentinel-self\n", encoding="utf-8")

      buf_clean = io.StringIO()
      stdin_clean = io.StringIO("clean.py\0.github/scripts/check_oss_hygiene.py\0")
      with mock.patch("sys.stdin", stdin_clean):
        with contextlib.redirect_stdout(buf_clean):
          rc_clean = mod.main(["--root", str(root), "--files-from-stdin0"])
      self.assertEqual(rc_clean, 0, buf_clean.getvalue())
      self.assertEqual(buf_clean.getvalue(), "")

      buf_space = io.StringIO()
      with mock.patch("sys.stdin", io.StringIO("space name.py\0")):
        with contextlib.redirect_stdout(buf_space):
          rc_space = mod.main(["--root", str(root), "--files-from-stdin0"])
      self.assertEqual(rc_space, 1)
      self.assertEqual(
          buf_space.getvalue().strip(),
          "space name.py:1: matched rule 'internal_go_link'",
      )

      buf_empty = io.StringIO()
      with mock.patch.dict(os.environ, {}, clear=True):
        with mock.patch("sys.stdin", io.StringIO("")):
          with contextlib.redirect_stdout(buf_empty):
            rc_empty = mod.main(
                [
                    "--root",
                    str(root),
                    "--check-pr-env",
                    "--files-from-stdin0",
                ]
            )
      self.assertEqual(rc_empty, 0, buf_empty.getvalue())
      self.assertEqual(buf_empty.getvalue(), "")

      buf_pr_only = io.StringIO()
      with mock.patch.dict(
          os.environ,
          {"PR_TITLE": "Link " + "go" + "/sentinel-pr"},
          clear=True,
      ):
        with mock.patch("sys.stdin", io.StringIO("")):
          with contextlib.redirect_stdout(buf_pr_only):
            rc_pr_only = mod.main(
                [
                    "--root",
                    str(root),
                    "--check-pr-env",
                    "--files-from-stdin0",
                ]
            )
      self.assertEqual(rc_pr_only, 1)
      self.assertEqual(
          buf_pr_only.getvalue().strip(),
          "PR_TITLE: matched rule 'internal_go_link'",
      )


if __name__ == "__main__":
  unittest.main()
