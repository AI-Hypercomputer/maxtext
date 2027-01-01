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

"""Tests for `.github/scripts/verify_rc_certification.sh`.

Each test runs the script with a `gcloud` stub that resolves the RC tag to a fixed digest and lists the given tags on that
digest. Uses the Python standard library only, so it also runs as `python3 tests/dev/verify_rc_certification_test.py`.
"""

import os
import pathlib
import shutil
import subprocess
import tempfile
import unittest

_SCRIPT = pathlib.Path(__file__).resolve().parents[2] / ".github" / "scripts" / "verify_rc_certification.sh"
_DIGEST = "sha256:" + "a" * 64
# `describe` prints DIGEST for the expected image reference (or fails if DESCRIBE_FAIL is set), and `list-tags` prints
# TAGS for that digest.
_GCLOUD_STUB = r"""#!/bin/bash
case "$1 $2 $3" in
  "container images describe")
    [[ -z "${DESCRIBE_FAIL:-}" ]] || { echo "ERROR: not found" >&2; exit 1; }
    [[ "$4" == "${EXPECTED_REF}" ]] || { echo "unexpected image reference $4" >&2; exit 2; }
    printf '%s\n' "${DIGEST}" ;;
  "container images list-tags")
    [[ "$*" == *"--filter=digest=\"${DIGEST}\""* ]] || { echo "unexpected filter: $*" >&2; exit 3; }
    printf '%s\n' ${TAGS} ;;
  *) echo "unexpected gcloud call: $*" >&2; exit 4 ;;
esac
"""
_CERTIFIED = ["1a2b3c4", "verified-ci-1a2b3c4", "verified-e2e-1a2b3c4"]


class VerifyRcCertificationTest(unittest.TestCase):
  """Runs verify_rc_certification.sh for RC 1a2b3c4 with a stubbed `gcloud`."""

  @classmethod
  def setUpClass(cls):
    super().setUpClass()
    cls.root = pathlib.Path(tempfile.mkdtemp())
    (cls.root / "gcloud").write_text(_GCLOUD_STUB)
    (cls.root / "gcloud").chmod(0o755)

  @classmethod
  def tearDownClass(cls):
    shutil.rmtree(cls.root)
    super().tearDownClass()

  def run_script(self, tags, image="tpu_pre_training", tag_prefix="", check_perf="false", **env):
    """Runs the script for RC 1a2b3c4 of `image`, whose RC tag resolves to a digest that carries `tags`.

    Args:
      tags: The tags on the digest.
      image: The image name.
      tag_prefix: The RC tag prefix.
      check_perf: Whether the perf certification tags are checked.
      **env: Environment variables that override the defaults.

    Returns:
      A tuple of the exit code, the output, and the GITHUB_OUTPUT contents.
    """
    output = pathlib.Path(tempfile.mkdtemp(dir=self.root)) / "output"
    output.touch()
    result = subprocess.run(
        ["bash", str(_SCRIPT)],
        env={
            "PATH": f"{self.root}{os.pathsep}{os.environ['PATH']}",
            "GITHUB_OUTPUT": str(output),
            "PROJECT_NAME": "proj",
            "DOCKER_IMAGE_NAME": image,
            "RC_SHA": "1a2b3c4",
            "TAG_PREFIX": tag_prefix,
            "CHECK_PERF": check_perf,
            "EXPECTED_REF": f"us-docker.pkg.dev/proj/maxtext-images/{image}:{tag_prefix}1a2b3c4",
            "DIGEST": _DIGEST,
            "TAGS": " ".join(tags),
            **env,
        },
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        check=False,
    )
    return result.returncode, result.stdout, output.read_text()

  def assert_fails(self, result, message):
    """Asserts that the script failed with `message` without writing the digest output."""
    code, log, output = result
    self.assertNotEqual(code, 0, log)
    self.assertIn(message, log)
    self.assertEqual(output, "")

  def test_certified_image(self):
    code, log, output = self.run_script(_CERTIFIED)
    self.assertEqual(code, 0, log)
    self.assertEqual(output, f"rc_digest={_DIGEST}\n")

  def test_missing_certification_tag(self):
    self.assert_fails(
        self.run_script(["1a2b3c4", "verified-ci-1a2b3c4"]),
        "missing required certification tag(s): verified-e2e-1a2b3c4",
    )

  def test_perf_check_requires_verified_perf(self):
    self.assert_fails(
        self.run_script(_CERTIFIED, check_perf="true"),
        "missing required certification tag(s): verified-perf-1a2b3c4",
    )
    code, log, _ = self.run_script([*_CERTIFIED, "verified-perf-1a2b3c4"], check_perf="true")
    self.assertEqual(code, 0, log)

  def test_failure_tags_fail_even_when_certified(self):
    for failure_tag, check_perf in (
        ("failed-e2e-1a2b3c4", "false"),
        ("unknown-e2e-1a2b3c4", "false"),
        ("failed-perf-1a2b3c4", "true"),
        ("failed-run-1a2b3c4", "true"),
    ):
      with self.subTest(failure_tag):
        self.assert_fails(
            self.run_script([*_CERTIFIED, "verified-perf-1a2b3c4", failure_tag], check_perf=check_perf),
            f"Failure tag(s) present on us-docker.pkg.dev/proj/maxtext-images/tpu_pre_training:1a2b3c4 ({_DIGEST}): "
            + failure_tag,
        )

  def test_rc_tag_moved_off_the_digest(self):
    self.assert_fails(self.run_script(["verified-ci-1a2b3c4", "verified-e2e-1a2b3c4"]), "Tag '1a2b3c4' was not found on")

  def test_gpu_image_uses_the_amd64_prefix(self):
    code, log, output = self.run_script(
        ["amd64-1a2b3c4", "verified-ci-amd64-1a2b3c4", "verified-e2e-amd64-1a2b3c4"],
        image="gpu_pre_training",
        tag_prefix="amd64-",
    )
    self.assertEqual(code, 0, log)
    self.assertEqual(output, f"rc_digest={_DIGEST}\n")

  def test_describe_failure(self):
    self.assert_fails(self.run_script(_CERTIFIED, DESCRIBE_FAIL="1"), "Failed to resolve")

  def test_unexpected_digest(self):
    self.assert_fails(self.run_script(_CERTIFIED, DIGEST="sha256:xyz"), "Unexpected digest 'sha256:xyz'")

  def test_required_inputs(self):
    for name in ("PROJECT_NAME", "DOCKER_IMAGE_NAME", "RC_SHA"):
      with self.subTest(name):
        self.assert_fails(self.run_script(_CERTIFIED, **{name: ""}), "must be non-empty")


if __name__ == "__main__":
  unittest.main()
