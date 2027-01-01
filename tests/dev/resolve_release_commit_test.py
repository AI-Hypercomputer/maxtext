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

"""Tests for `.github/scripts/resolve_release_commit.sh`.

Each test runs the script in a fresh clone of a local origin repository, with a `curl` stub that returns the PyPI
status. Uses the Python standard library only, so it also runs as `python3 tests/dev/resolve_release_commit_test.py`.
"""

import os
import pathlib
import shutil
import subprocess
import tempfile
import unittest

_SCRIPT = pathlib.Path(__file__).resolve().parents[2] / ".github" / "scripts" / "resolve_release_commit.sh"
_GIT_ENV = {"GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1"}
_GIT = ("git", "-c", "user.name=test", "-c", "user.email=test@example.com", "-c", "init.defaultBranch=main")
# Prints the next HTTP status in PYPI_STATUS (space-separated, and the last one repeats; 404, not published, by default).
# The call count is kept in $HOME, which is a fresh directory for every run.
_CURL_STUB = r"""#!/bin/bash
calls="${HOME}/curl_calls"
n=$(( $(cat "${calls}" 2>/dev/null || echo 0) + 1 ))
echo "${n}" > "${calls}"
read -ra statuses <<< "${PYPI_STATUS:-404}"
(( n <= ${#statuses[@]} )) || n=${#statuses[@]}
printf '%s' "${statuses[n - 1]}"
"""


def _git(*args, cwd=None):
  """Runs git without the user and system git config and returns its output."""
  result = subprocess.run(
      [*_GIT, *args], cwd=cwd, env={**os.environ, **_GIT_ENV}, check=True, capture_output=True, text=True
  )
  return result.stdout.strip()


def _commit(repo, message, files):
  """Writes `files` (path to content) in `repo`, commits them, and returns the commit SHA."""
  for path, content in files.items():
    (repo / path).parent.mkdir(parents=True, exist_ok=True)
    (repo / path).write_text(content)
  _git("add", "-A", cwd=repo)
  _git("commit", "-q", "-m", message, cwd=repo)
  return _git("rev-parse", "HEAD", cwd=repo)


class ResolveReleaseCommitTest(unittest.TestCase):
  """Runs resolve_release_commit.sh against a local origin with these refs.

  main: base -> RC commit (runtime change) -> 0.2.8 release commit (version and release notes only), tagged
  maxtext-v0.2.8, maxtext-v9.9.9 (does not match version.py), and mlperf-1 (not a release tag).
  next: a 0.2.9 release commit on top of main that also changes runtime code, with the annotated tag maxtext-v0.2.9.
  maxtext-v0.2.10: a branch (not a tag) with a 0.2.10 release commit on top of main that passes every check.
  """

  @classmethod
  def setUpClass(cls):
    super().setUpClass()
    cls.root = pathlib.Path(tempfile.mkdtemp())
    # Stubs for the PyPI check: `curl` returns the statuses in PYPI_STATUS, and `sleep` returns at once.
    bin_dir = cls.root / "bin"
    bin_dir.mkdir()
    (bin_dir / "curl").write_text(_CURL_STUB)
    (bin_dir / "sleep").write_text("#!/bin/bash\n")
    for stub in ("curl", "sleep"):
      (bin_dir / stub).chmod(0o755)
    cls.path = f"{bin_dir}{os.pathsep}{os.environ['PATH']}"

    src = cls.root / "src"
    _git("init", "-q", str(src))
    _commit(
        src,
        "base",
        {
            "src/maxtext/version.py": "__version__ = '0.2.7'\n",
            "docs/release_notes.md": "0.2.7\n",
            "src/maxtext/train.py": "v1\n",
        },
    )
    cls.rc_commit = _commit(src, "rc", {"src/maxtext/train.py": "v2\n"})
    cls.release_commit = _commit(
        src, "release", {"src/maxtext/version.py": "__version__ = '0.2.8'\n", "docs/release_notes.md": "0.2.8\n"}
    )
    for tag in ("maxtext-v0.2.8", "maxtext-v9.9.9", "mlperf-1"):
      _git("tag", tag, cwd=src)
    _git("checkout", "-q", "-b", "maxtext-v0.2.10", cwd=src)
    _commit(
        src,
        "release on a branch",
        {"src/maxtext/version.py": "__version__ = '0.2.10'\n", "docs/release_notes.md": "0.2.10\n"},
    )
    _git("checkout", "-q", "main", cwd=src)
    _git("checkout", "-q", "-b", "next", cwd=src)
    cls.next_commit = _commit(
        src,
        "release with a code change",
        {
            "src/maxtext/version.py": "__version__ = '0.2.9'\n",
            "docs/release_notes.md": "0.2.9\n",
            "src/maxtext/train.py": "v3\n",
        },
    )
    _git("tag", "-a", "-m", "0.2.9", "maxtext-v0.2.9", cwd=src)
    cls.next_tag_object = _git("rev-parse", "maxtext-v0.2.9", cwd=src)
    _git("checkout", "-q", "main", cwd=src)
    cls.origin = cls.root / "origin.git"
    _git("clone", "-q", "--bare", str(src), str(cls.origin))

  @classmethod
  def tearDownClass(cls):
    shutil.rmtree(cls.root)
    super().tearDownClass()

  def run_script(self, **env):
    """Runs the script in a fresh clone of the origin.

    Only `env` and the variables the script needs to run are set, so the GITHUB_* variables of a CI run do not leak in.

    Args:
      **env: Environment variables for the script.

    Returns:
      A tuple of the exit code, the output, the GITHUB_OUTPUT contents, and the job summary.
    """
    work = pathlib.Path(tempfile.mkdtemp(dir=self.root))
    _git("clone", "-q", f"file://{self.origin}", str(work / "repo"))
    output, summary = work / "output", work / "summary"
    output.touch()
    summary.touch()
    result = subprocess.run(
        ["bash", str(_SCRIPT)],
        cwd=work / "repo",
        env={
            "PATH": self.path,
            "HOME": str(work),
            **_GIT_ENV,
            "GITHUB_OUTPUT": str(output),
            "GITHUB_STEP_SUMMARY": str(summary),
            **env,
        },
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        check=False,
    )
    return result.returncode, result.stdout, output.read_text(), summary.read_text()

  def run_from_tag(self, tag, sha, **env):
    """Runs the script as GitHub runs it for a release event or a dispatch from `tag` at `sha`."""
    return self.run_script(GITHUB_REF_TYPE="tag", GITHUB_REF_NAME=tag, GITHUB_SHA=sha, **env)

  def assert_fails(self, result, message):
    """Asserts that the script failed with `message` before writing any output."""
    code, log, output, _ = result
    self.assertNotEqual(code, 0, log)
    self.assertIn(message, log)
    self.assertEqual(output, "")

  def test_publish_from_the_release_tag(self):
    code, log, output, summary = self.run_from_tag(
        "maxtext-v0.2.8", self.release_commit, MODE="publish", RELEASE_TAG="maxtext-v0.2.8"
    )
    self.assertEqual(code, 0, log)
    self.assertEqual(output, f"release_sha={self.release_commit}\nrc_sha={self.rc_commit[:7]}\npackage_version=0.2.8\n")
    self.assertIn("- Release commit: `" + self.release_commit + "`\n", summary)
    self.assertIn("- PyPI version: `0.2.8`\n", summary)
    self.assertNotIn("is not on PyPI yet", log)

  def test_publish_must_run_from_a_release_tag(self):
    for name, refs in (
        ("branch", {"GITHUB_REF_TYPE": "branch", "GITHUB_REF_NAME": "main", "GITHUB_SHA": self.release_commit}),
        ("no ref", {}),
        ("other tag", {"GITHUB_REF_TYPE": "tag", "GITHUB_REF_NAME": "mlperf-1", "GITHUB_SHA": self.release_commit}),
    ):
      for mode in ("publish", "force-publish"):
        with self.subTest(name, mode=mode):
          self.assert_fails(
              self.run_script(MODE=mode, RELEASE_TAG="maxtext-v0.2.8", FORCE_PUBLISH_REASON="outage", **refs),
              "must run from a maxtext-v* tag",
          )

  def test_release_tag_must_be_the_tag_of_the_run(self):
    self.assert_fails(
        self.run_from_tag("maxtext-v0.2.8", self.release_commit, MODE="publish", RELEASE_TAG="maxtext-v0.2.9"),
        "does not match the tag this run started from",
    )

  def test_github_sha_must_be_a_commit_sha(self):
    for sha in ("", "FETCH_HEAD", "refs/tags/maxtext-v0.2.8", self.release_commit[:7]):
      with self.subTest(sha=sha):
        self.assert_fails(
            self.run_from_tag("maxtext-v0.2.8", sha, MODE="publish", RELEASE_TAG="maxtext-v0.2.8"),
            "is not a 40-character commit SHA",
        )

  def test_tag_moved_after_the_run_started(self):
    self.assert_fails(
        self.run_from_tag("maxtext-v0.2.8", self.next_commit, MODE="publish", RELEASE_TAG="maxtext-v0.2.8"),
        "but this run started from",
    )

  def test_annotated_tag_is_peeled(self):
    for sha in (self.next_commit, self.next_tag_object):
      with self.subTest(sha=sha):
        code, log, output, summary = self.run_from_tag(
            "maxtext-v0.2.9",
            sha,
            MODE="force-publish",
            RELEASE_TAG="maxtext-v0.2.9",
            FORCE_PUBLISH_REASON="E2E capacity outage",
        )
        self.assertEqual(code, 0, log)
        self.assertIn(f"release_sha={self.next_commit}\n", output)
        self.assertIn("::warning::Release commit must modify exactly", log)
        self.assertIn("- Force-publish reason: `` E2E capacity outage ``\n", summary)

  def test_runtime_changes_fail_publish(self):
    self.assert_fails(
        self.run_from_tag("maxtext-v0.2.9", self.next_commit, MODE="publish", RELEASE_TAG="maxtext-v0.2.9"),
        "Release commit must modify exactly",
    )

  def test_force_publish_requires_a_reason(self):
    for reason in (None, "", " \n\t", "\r\x07"):
      with self.subTest(reason=reason):
        env = {} if reason is None else {"FORCE_PUBLISH_REASON": reason}
        self.assert_fails(
            self.run_from_tag(
                "maxtext-v0.2.8", self.release_commit, MODE="force-publish", RELEASE_TAG="maxtext-v0.2.8", **env
            ),
            "force-publish requires force_publish_reason",
        )

  def test_force_publish_reason_is_one_line_of_literal_text(self):
    reason = "outage\r\n- PyPI version: `9.9.9`<img src=x> \\[waiver\\](https://example.com) ```code```"
    code, log, _, summary = self.run_from_tag(
        "maxtext-v0.2.8",
        self.release_commit,
        MODE="force-publish",
        RELEASE_TAG="maxtext-v0.2.8",
        FORCE_PUBLISH_REASON=reason,
    )
    self.assertEqual(code, 0, log)
    lines = summary.splitlines()
    self.assertEqual([line for line in lines if line.startswith("- PyPI version:")], ["- PyPI version: `0.2.8`"])
    # A double-backtick code span renders its content literally, and no backtick run left in it can close the span.
    self.assertEqual(
        lines[-1],
        r"- Force-publish reason: `` outage  - PyPI version: `9.9.9`<img src=x> \[waiver\](https://example.com) `code` ``",
    )

  def test_version_already_on_pypi(self):
    self.assert_fails(
        self.run_from_tag(
            "maxtext-v0.2.8", self.release_commit, MODE="publish", RELEASE_TAG="maxtext-v0.2.8", PYPI_STATUS="200"
        ),
        "already exists on PyPI",
    )

  def test_release_tag_must_match_the_version(self):
    self.assert_fails(
        self.run_from_tag("maxtext-v9.9.9", self.release_commit, MODE="publish", RELEASE_TAG="maxtext-v9.9.9"),
        "does not match version '0.2.8'",
    )
    self.assert_fails(self.run_script(MODE="dry-run", RELEASE_TAG="maxtext-v9.9.9"), "does not match version '0.2.8'")

  def test_dry_run_accepts_a_branch_or_commit(self):
    for release_tag, refs in (
        ("main", {"GITHUB_REF_TYPE": "branch", "GITHUB_REF_NAME": "main", "GITHUB_SHA": self.release_commit}),
        (self.release_commit, {}),
    ):
      with self.subTest(release_tag=release_tag):
        code, log, output, _ = self.run_script(MODE="dry-run", RELEASE_TAG=release_tag, **refs)
        self.assertEqual(code, 0, log)
        self.assertIn("package_version=0.2.8\n", output)

  def test_invalid_mode(self):
    self.assert_fails(self.run_script(MODE="yolo", RELEASE_TAG="maxtext-v0.2.8"), "Invalid MODE 'yolo'")

  def test_promote_a_published_release_from_main(self):
    code, log, output, _ = self.run_script(
        MODE="promote",
        RELEASE_TAG="maxtext-v0.2.8",
        PYPI_STATUS="200",
        GITHUB_REF_TYPE="branch",
        GITHUB_REF_NAME="main",
        GITHUB_SHA=self.next_commit,
    )
    self.assertEqual(code, 0, log)
    self.assertEqual(output, f"release_sha={self.release_commit}\nrc_sha={self.rc_commit[:7]}\npackage_version=0.2.8\n")

  def test_promote_waits_for_the_version_on_pypi(self):
    code, log, output, _ = self.run_script(MODE="promote", RELEASE_TAG="maxtext-v0.2.8", PYPI_STATUS="404 404 200")
    self.assertEqual(code, 0, log)
    self.assertEqual(log.count("is not on PyPI yet"), 2)
    self.assertIn("package_version=0.2.8\n", output)

  def test_promote_requires_the_version_on_pypi(self):
    result = self.run_script(MODE="promote", RELEASE_TAG="maxtext-v0.2.8", PYPI_STATUS="404")
    self.assert_fails(result, "only published releases can be promoted")
    self.assertEqual(result[1].count("is not on PyPI yet"), 23)

  def test_promote_checks_the_release(self):
    for release_tag, message in (
        ("maxtext-v9.9.9", "does not match version '0.2.8'"),
        ("maxtext-v0.2.9", "Release commit must modify exactly"),
    ):
      with self.subTest(release_tag=release_tag):
        self.assert_fails(self.run_script(MODE="promote", RELEASE_TAG=release_tag, PYPI_STATUS="200"), message)

  def test_promote_only_resolves_tags(self):
    # A dry-run resolves the maxtext-v0.2.10 branch and accepts its commit, but promote only looks for tags.
    code, log, _, _ = self.run_script(MODE="dry-run", RELEASE_TAG="maxtext-v0.2.10")
    self.assertEqual(code, 0, log)
    self.assert_fails(
        self.run_script(MODE="promote", RELEASE_TAG="maxtext-v0.2.10", PYPI_STATUS="200"), "refs/tags/maxtext-v0.2.10"
    )


if __name__ == "__main__":
  unittest.main()
