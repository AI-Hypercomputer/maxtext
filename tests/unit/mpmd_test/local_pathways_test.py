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

"""Tests for local_pathways.sh's arguments, XLA flags file and failures, with docker stood in for (no container starts)."""

import os
import shlex
import shutil
import subprocess
import tempfile
import unittest

import pytest

from maxtext.experimental.mpmd import partir

# One CI worker runs this file's tests back to back (pytest-xdist --dist loadgroup): a worker that enters another
# test module clears jax's caches and collects garbage (tests/conftest.py), about a second of CI time a switch.
pytestmark = pytest.mark.xdist_group(name="mpmd_partir_local_pathways_test")

SCRIPT = os.path.join(os.path.dirname(partir.__file__), "local_pathways.sh")
GCS = "--gcs_scratch_location=gs://bucket/pathways"
INSTANCE = "--instance_type=tpu7x:2x2x1"
UP = ("up", GCS, INSTANCE)
IMAGES = "us-docker.pkg.dev/cloud-tpu-v2-images/pathways"
FLAGS_FILE = "# a comment\n--xla_a=1\n\n  --xla_b=true  \n"
# up's first docker call asks for existing containers: under DOCKER=echo the answer is echo's own output, so up stops.
EXISTING = "containers exist already"
NAMES = [f"maxtext-pathways-{n}" for n in ("rm", "worker", "proxy")]
# A docker that records its calls in $CALLS, has no containers, and whose logs say the slice and the proxy are ready,
# its containers all running; but $FAIL_RUN's `docker run` fails, $EXITED has exited (its log empty), and with
# $NOT_READY no log says ready.
FAKE_DOCKER = """#!/usr/bin/env bash
printf '%q ' "$@" >> "$CALLS"; echo >> "$CALLS"
name=
for arg in "$@"; do if [[ $arg == maxtext-pathways-* ]]; then name=$arg; fi; done
case $1 in
  run) if [[ $name == "${FAIL_RUN:-}" ]]; then echo "cannot start $name" >&2; exit 125; fi ;;
  logs)
    if [[ -z ${NOT_READY:-} && $name != "${EXITED:-}" ]]; then
      echo '1/1 Pathways Slices Now Ready'; echo 'IFRT proxy server started with status OK'
    fi ;;
  inspect)
    if [[ $name == "${EXITED:-}" ]]; then echo false; elif [[ $* == *RestartCount* ]]; then echo 0; else echo true; fi ;;
esac
"""


@unittest.skipUnless(shutil.which("bash"), "needs bash")
class LocalPathwaysTest(unittest.TestCase):

  def setUp(self):
    super().setUp()
    self.tmp = tempfile.mkdtemp()
    self.addCleanup(shutil.rmtree, self.tmp)
    self.calls = os.path.join(self.tmp, "calls")
    self.docker = self.write("docker", FAKE_DOCKER, 0o755)
    self.bin = self.bin_dir("bin", sudo="exit 1")  # sudo lsof <the TPU's device files>: nothing holds the TPU

  def write(self, name, text, mode=0o644):
    path = os.path.join(self.tmp, name)
    with open(path, "w", encoding="utf-8") as handle:
      handle.write(text)
    os.chmod(path, mode)
    return path

  def bin_dir(self, name, **commands):
    """A directory of `commands`, each a shell script's body."""
    os.mkdir(os.path.join(self.tmp, name))
    for command, script in commands.items():
      self.write(f"{name}/{command}", f"#!/bin/sh\n{script}\n", 0o755)
    return os.path.join(self.tmp, name)

  def run_script(self, *args, docker="echo", bin_dir=None, **env):
    environment = dict(os.environ, DOCKER=docker, SUDO="sudo", **env)
    if bin_dir:
      environment["PATH"] = bin_dir + os.pathsep + environment["PATH"]
    result = subprocess.run(
        ["bash", SCRIPT, *args], env=environment, capture_output=True, text=True, timeout=60, check=False
    )
    return result.returncode, result.stdout + result.stderr

  def run_fake(self, *args, bin_dir=None, **env):
    """Runs the script against FAKE_DOCKER (`env` sets its behaviour): returns its status, output and docker calls."""
    if os.path.exists(self.calls):
      os.remove(self.calls)
    returncode, out = self.run_script(*args, docker=self.docker, bin_dir=bin_dir or self.bin, CALLS=self.calls, **env)
    if not os.path.exists(self.calls):
      return returncode, out, []
    with open(self.calls, encoding="utf-8") as handle:
      return returncode, out, [shlex.split(line) for line in handle]

  def test_refusals_come_before_any_docker_call(self):
    """Under DOCKER=echo any docker call would stop up as if containers existed: each refusal comes first."""
    good = self.write("good.flags", FLAGS_FILE)
    cases = [
        ((), 2, "usage:"),
        (("start",), 2, "usage:"),
        ((*UP, "--bogus"), 2, "unknown argument: --bogus"),
        (("up", INSTANCE), 2, "--gcs_scratch_location=gs://... is required"),
        (("up", "--gcs_scratch_location=/tmp/pathways", INSTANCE), 2, "--gcs_scratch_location=gs://... is required"),
        # No bucket.
        (("up", "--gcs_scratch_location=gs://", INSTANCE), 2, "--gcs_scratch_location=gs://... is required"),
        (("up", "--gcs_scratch_location=gs:///pathways", INSTANCE), 2, "--gcs_scratch_location=gs://... is required"),
        (("up", GCS), 2, "--instance_type is required"),
        ((*UP, "--tag="), 2, "--tag needs a value"),
        ((*UP, f"--xla_flags_file={self.tmp}/missing.flags"), 1, "cannot read --xla_flags_file="),
        # A directory is readable, but sed fails on it: its flags were dropped without a word.
        ((*UP, f"--xla_flags_file={self.tmp}"), 1, "cannot read --xla_flags_file="),
    ]
    for i, line in enumerate(("xla_b=2", "--xla_a=1 --xla_b=2", "--xla_a", "--=1")):
      bad = self.write(f"bad{i}.flags", f"--xla_ok=1\n{line}\n")
      cases.append(((*UP, f"--xla_flags_file={bad}"), 1, f"expected one --key=value a line, got '{line}'"))
    for args, returncode, message in cases:
      with self.subTest(args=args):
        got, out = self.run_script(*args)
        self.assertEqual(got, returncode, out)
        self.assertIn(message, out)
        self.assertNotIn(EXISTING, out)
    # Neither may a sed that fails on a readable file.
    got, out = self.run_script(*UP, f"--xla_flags_file={good}", bin_dir=self.bin_dir("failing", sed="exit 4"))
    self.assertEqual(got, 1, out)
    self.assertIn("cannot read --xla_flags_file=", out)
    self.assertNotIn(EXISTING, out)
    # Accepted arguments reach docker, which echo answers as if containers existed.
    for args in (UP, (*UP, "--tag=my-tag", f"--xla_flags_file={good}")):
      with self.subTest(args=args):
        returncode, out = self.run_script(*args)
        self.assertEqual(returncode, 1, out)
        self.assertIn(EXISTING, out)

  def test_the_flags_reach_the_resource_manager_worker_and_proxy(self):
    """The flags file's flags end each server's arguments, after the scratch location and the instance type."""
    good = self.write("good.flags", FLAGS_FILE)
    for extra, flags in (((), []), ((f"--xla_flags_file={good}",), ["--xla_a=1", "--xla_b=true"])):
      with self.subTest(flags=flags):
        returncode, out, calls = self.run_fake(*UP, "--tag=my-tag", *extra)
        self.assertEqual(returncode, 0, out)
        self.assertIn(f"Pathways up (tpu7x:2x2x1, my-tag, {len(flags)} XLA flags)", out)
        runs = [argv for argv in calls if argv[0] == "run"]
        self.assertEqual([argv[argv.index("--name") + 1] for argv in runs], NAMES)
        for argv, image in zip(runs, ("server", "server", "proxy_server")):
          server_args = argv[argv.index(f"{IMAGES}/{image}:my-tag") + 1 :]
          self.assertIn(GCS, server_args)
          self.assertEqual(server_args[len(server_args) - len(flags) :], flags)
          self.assertEqual(len([a for a in server_args if a.startswith("--xla_")]), len(flags))
        self.assertIn(INSTANCE, runs[0])
        self.assertFalse([argv for argv in calls if argv[0] == "rm"])  # up: nothing removed

  def test_a_failed_start_removes_the_containers(self):
    """Once a container started, up shows why it failed and removes them all: the worker would keep the TPU."""
    # Two rounds of the wait at most, without its 2 s sleeps.
    quick = os.pathsep.join([self.bin_dir("quick", seq="echo 1; echo 2", sleep=":"), self.bin])
    for env, message, started, logged in (
        # The proxy exits: up once waited 180 s, then printed no proxy log.
        ({"EXITED": NAMES[2]}, f"{NAMES[2]} exited:", NAMES, NAMES[2:]),
        ({"EXITED": NAMES[1], "NOT_READY": "1"}, f"{NAMES[1]} exited:", NAMES, NAMES[1:2]),
        ({"FAIL_RUN": NAMES[1]}, f"cannot start {NAMES[1]}", NAMES[:2], []),
        ({"NOT_READY": "1"}, "not ready after 180 s:", NAMES, NAMES),
    ):
      with self.subTest(env=env):
        returncode, out, calls = self.run_fake(*UP, bin_dir=quick, **env)
        self.assertNotEqual(returncode, 0, out)
        self.assertIn(message, out)
        self.assertNotIn("Pathways up", out)
        self.assertEqual([argv[argv.index("--name") + 1] for argv in calls if argv[0] == "run"], started)
        self.assertEqual([argv[-1] for argv in calls if argv[:2] == ["logs", "--tail"]], logged)
        self.assertEqual([argv for argv in calls if argv[0] == "rm"], [["rm", "-f", name] for name in NAMES])

  def test_down_and_status(self):
    returncode, out, calls = self.run_fake("down")
    self.assertEqual(returncode, 0, out)
    self.assertEqual(calls, [["rm", "-f", name] for name in NAMES])
    self.assertEqual(out.splitlines(), [f"removed {name}" for name in NAMES])
    returncode, out, _ = self.run_fake("status")
    self.assertEqual(returncode, 0, out)
    self.assertEqual(out.splitlines(), ["worker restarts: 0", "slices: 1/1 Pathways Slices Now Ready", "proxy: ready"])
    # `down --help` removed the containers.
    for args in (("down", "--help"), ("status", "--all")):
      with self.subTest(args=args):
        returncode, out, calls = self.run_fake(*args)
        self.assertEqual(returncode, 2, out)
        self.assertIn(f"unknown argument: {args[1]}", out)
        self.assertEqual(calls, [])


if __name__ == "__main__":
  unittest.main()
