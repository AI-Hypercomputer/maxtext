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

"""Tests for `.github/scripts/collect_e2e_results.py`.

Uses the Python standard library only, so it also runs as `python3 tests/dev/collect_e2e_results_test.py`.
"""

import contextlib
import datetime
import hashlib
import importlib.util
import io
import json
import pathlib
import re
import subprocess
import tempfile
import unittest
from unittest import mock
import urllib.error
import urllib.parse

_ROOT = pathlib.Path(__file__).resolve().parents[2]
_SPEC = importlib.util.spec_from_file_location(
    "collect_e2e_results", _ROOT / ".github" / "scripts" / "collect_e2e_results.py"
)
collect_e2e_results = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(collect_e2e_results)

# The pattern that promote_docker_image.yml passes to the script, so that the tests use the same one.
_IMAGE_RE = re.search(
    r"^  IMAGE_RE: '(.+)'$",
    (_ROOT / ".github" / "workflows" / "promote_docker_image.yml").read_text(encoding="utf-8"),
    re.MULTILINE,
).group(1)
_REGISTRY = "us-docker.pkg.dev/proj/maxtext-images"
_DIGEST_A = "sha256:" + "a" * 64
_DIGEST_B = "sha256:" + "b" * 64
# Before every run in these tests.
_PUSHED = "2026-12-29T00:00:00+00:00"
# The DAG run that each suite task triggers, and the suffix of its run ID, as in maxtext_e2e_tests.py.
_SUITE_RUNS = {
    "trigger_tpu_pre_training": ("maxtext_e2e_tpu_pre_training", "__pre_training"),
    "trigger_tpu_post_training": ("maxtext_e2e_tpu_post_training", "__post_training"),
    "trigger_gpu_pre_training": ("maxtext_e2e_gpu_pre_training", "__gpu_pre_training"),
}


def _time(value):
  return datetime.datetime.fromisoformat(value.replace("Z", "+00:00"))


def _digest(image):
  return "sha256:" + hashlib.sha256(image.encode()).hexdigest()


def _images(tag, scope="all"):
  """Returns the docker_images that run_e2e_tests.yml sends for `scope`."""
  images = {}
  if scope in ("all", "tpu", "tpu-pre-training", "tpu-post-training"):
    images["tpu_pre_training"] = f"{_REGISTRY}/tpu_pre_training:{tag}"
    images["tpu_post_training"] = f"{_REGISTRY}/tpu_post_training:{tag}"
  if scope in ("all", "gpu-pre-training"):
    images["gpu_pre_training"] = f"{_REGISTRY}/gpu_pre_training:amd64-{tag}"
  return images


class FakeAirflow:
  """Serves DAG runs, task states, and Pathways XComs like the Airflow REST API."""

  def __init__(self):
    self.runs = {dag_id: [] for dag_id in collect_e2e_results.SUITES}
    self.states = {}
    self.xcoms = {}
    # (suite DAG, run ID) -> state of the run that a suite task triggered.
    self.suite_runs = {}

  def add_run(self, dag_id, run_id, execution_date, tag, scope="all", state="success", task_states=None, **kwargs):
    """Adds a DAG run that tested the images tagged `tag` that `scope` sends, unless `conf` is given.

    Each suite task that succeeded gets a successful suite run, unless `suite_states` gives its state (None: no run).
    """
    conf = {"test_scope": scope, "docker_images": _images(tag, scope), "github_token": "secret"}
    self.runs[dag_id].append(
        {"dag_run_id": run_id, "execution_date": execution_date, "state": state, "conf": kwargs.get("conf", conf)}
    )
    self.states[(dag_id, run_id)] = task_states or {}
    if "digests" in kwargs:
      self.xcoms[(dag_id, run_id)] = kwargs["digests"]
    for task_id, (suite_dag, suffix) in _SUITE_RUNS.items():
      if task_id not in dict(collect_e2e_results.SUITES[dag_id]):
        continue
      suite_state = kwargs.get("suite_states", {}).get(
          task_id, "success" if (task_states or {}).get(task_id) == "success" else None
      )
      if suite_state is not None:
        self.suite_runs[(suite_dag, run_id + suffix)] = suite_state

  def get(self, path, **params):
    """Answers the requests that collect_e2e_results.py makes."""
    parts = path.split("/")
    dag_id = parts[1]
    if parts[2:] == ["dagRuns"]:
      since = _time(params["execution_date_gte"])
      until = _time(params["execution_date_lte"])
      runs = [run for run in self.runs[dag_id] if since <= _time(run["execution_date"]) <= until]
      # Newest first by time, as the API orders runs for order_by=-execution_date.
      runs.sort(key=lambda run: _time(run["execution_date"]), reverse=True)
      return {"dag_runs": runs, "total_entries": len(runs)}
    run_id = urllib.parse.unquote(parts[3])
    if parts[4:] == []:
      if (dag_id, run_id) not in self.suite_runs:
        raise urllib.error.HTTPError(path, 404, "Not Found", None, None)
      return {"dag_run_id": run_id, "state": self.suite_runs[(dag_id, run_id)]}
    if parts[4:] == ["taskInstances"]:
      states = self.states[(dag_id, run_id)]
      return {"task_instances": [{"task_id": task_id, "state": state} for task_id, state in states.items()]}
    if parts[4:] == ["taskInstances", collect_e2e_results.PATHWAYS_TASK, "xcomEntries", "return_value"]:
      if (dag_id, run_id) not in self.xcoms:
        raise urllib.error.HTTPError(path, 404, "Not Found", None, None)
      return {"key": "return_value", "value": self.xcoms[(dag_id, run_id)]}
    raise AssertionError(f"unexpected request: {path}")


class FakeOpener:
  """Records the request and returns a JSON body, like urllib's opener."""

  def __init__(self, body):
    self.body = body
    self.request = None

  def open(self, request, timeout=None):
    del timeout
    self.request = request
    return io.BytesIO(json.dumps(self.body).encode())


class CollectTest(unittest.TestCase):

  def setUp(self):
    super().setUp()
    self.airflow = FakeAirflow()
    # Image URI -> extra tags and upload time, or None if the image does not exist.
    self.registry = {}
    self.looked_up = []

  def image_of(self, image):
    self.looked_up.append(image)
    found = self.registry.get(image, {})
    if found is None:
      return None
    tag = image.rsplit(":", 1)[1]
    return {
        "digest": _digest(image),
        "tags": {tag} | found.get("tags", set()),
        "uploaded": _time(found.get("uploaded", _PUSHED)),
    }

  def collect(self):
    return collect_e2e_results.collect(
        self.airflow, self.image_of, "2026-12-30T00:00:00+00:00", "2026-12-31T00:00:00+00:00", _REGISTRY, _IMAGE_RE
    )

  def add_tpu_run(self, run_id, execution_date, tag, **kwargs):
    self.airflow.add_run("maxtext_e2e_tpu_tests", f"auto_gha__{run_id}__tpu", execution_date, tag, **kwargs)

  def test_reports_each_suite_of_a_finished_run(self):
    self.add_tpu_run(
        "1",
        "2026-12-30T01:00:00+00:00",
        "abc1234",
        scope="tpu",
        state="failed",
        task_states={"trigger_tpu_pre_training": "success", "trigger_tpu_post_training": "failed"},
        digests=f"{_DIGEST_B},{_DIGEST_A}",
    )
    self.airflow.add_run(
        "maxtext_e2e_gpu_tests",
        "auto_gha__2__gpu",
        "2026-12-30T02:00:00+00:00",
        "def5678",
        scope="gpu-pre-training",
        task_states={"trigger_gpu_pre_training": "upstream_failed"},
    )
    expected = (
        ("tpu_pre_training:abc1234", "success", "", "auto_gha__1__tpu"),
        ("tpu_post_training:abc1234", "failed", f"{_DIGEST_A},{_DIGEST_B}", "auto_gha__1__tpu"),
        ("gpu_pre_training:amd64-def5678", "failed", "", "auto_gha__2__gpu"),
    )
    self.assertEqual(
        self.collect(),
        [
            {
                "docker_image": f"{_REGISTRY}/{image}",
                "digest": _digest(f"{_REGISTRY}/{image}"),
                "e2e_state": state,
                "pathways_server_digests": digests,
                "dag_run_id": run_id,
            }
            for image, state, digests, run_id in expected
        ],
    )

  def test_unexpected_task_state_is_unknown(self):
    self.add_tpu_run(
        "1",
        "2026-12-30T01:00:00+00:00",
        "abc1234",
        scope="tpu-pre-training",
        task_states={"trigger_tpu_pre_training": "up_for_retry"},
    )
    self.assertEqual([r["e2e_state"] for r in self.collect()], ["unknown"])

  def test_ignores_suites_that_the_run_did_not_request_or_run(self):
    # tpu-pre-training sends both TPU images, but only requests the pre-training suite.
    self.add_tpu_run(
        "1",
        "2026-12-30T01:00:00+00:00",
        "abc1234",
        scope="tpu-pre-training",
        task_states={"trigger_tpu_pre_training": "skipped", "trigger_tpu_post_training": "skipped"},
    )
    self.assertEqual(self.collect(), [])

  def test_waits_for_the_latest_run_of_an_image(self):
    # An RC image rebuilt for the same commit is tested again; the earlier result must not be applied to it.
    self.add_tpu_run(
        "1",
        "2026-12-30T01:00:00+00:00",
        "abc1234",
        scope="tpu-pre-training",
        task_states={"trigger_tpu_pre_training": "success"},
    )
    self.add_tpu_run("2", "2026-12-30T05:00:00+00:00", "abc1234", scope="tpu-pre-training", state="running")
    self.assertEqual(self.collect(), [])

  def test_waits_for_a_run_of_an_image_pushed_after_its_latest_run_started(self):
    # The image was rebuilt under the same tag, and its own E2E run has not started yet.
    self.add_tpu_run(
        "1",
        "2026-12-30T01:00:00+00:00",
        "abc1234",
        scope="tpu-pre-training",
        task_states={"trigger_tpu_pre_training": "success"},
    )
    self.registry = {f"{_REGISTRY}/tpu_pre_training:abc1234": {"uploaded": "2026-12-30T01:00:01Z"}}
    self.assertEqual(self.collect(), [])
    self.registry = {f"{_REGISTRY}/tpu_pre_training:abc1234": {"uploaded": "2026-12-30T00:59:59Z"}}
    self.assertEqual(len(self.collect()), 1)

  def test_reports_a_suite_once_it_finishes(self):
    # As the callbacks did, report pre-training while post-training still runs.
    self.add_tpu_run(
        "1",
        "2026-12-30T01:00:00+00:00",
        "abc1234",
        scope="tpu",
        state="running",
        task_states={"trigger_tpu_pre_training": "success", "trigger_tpu_post_training": "running"},
    )
    self.assertEqual([r["docker_image"] for r in self.collect()], [f"{_REGISTRY}/tpu_pre_training:abc1234"])

  def test_post_training_waits_for_the_pathways_digests(self):
    run = ("maxtext_e2e_tpu_tests", "auto_gha__1__tpu")
    self.add_tpu_run(
        "1",
        "2026-12-30T01:00:00+00:00",
        "abc1234",
        scope="tpu-post-training",
        state="running",
        task_states={"trigger_tpu_post_training": "failed", collect_e2e_results.PATHWAYS_TASK: "running"},
    )
    self.assertEqual(self.collect(), [])
    self.airflow.states[run][collect_e2e_results.PATHWAYS_TASK] = "success"
    self.airflow.xcoms[run] = _DIGEST_A
    self.assertEqual([(r["e2e_state"], r["pathways_server_digests"]) for r in self.collect()], [("failed", _DIGEST_A)])

  def test_each_suite_passes_with_its_own_suite_run(self):
    self.add_tpu_run(
        "1",
        "2026-12-30T01:00:00+00:00",
        "abc1234",
        scope="tpu",
        task_states={"trigger_tpu_pre_training": "success", "trigger_tpu_post_training": "success"},
    )
    self.airflow.add_run(
        "maxtext_e2e_gpu_tests",
        "auto_gha__2__gpu",
        "2026-12-30T02:00:00+00:00",
        "abc1234",
        scope="gpu-pre-training",
        task_states={"trigger_gpu_pre_training": "success"},
    )
    self.assertEqual(
        [(r["docker_image"], r["e2e_state"]) for r in self.collect()],
        [
            (f"{_REGISTRY}/tpu_pre_training:abc1234", "success"),
            (f"{_REGISTRY}/tpu_post_training:abc1234", "success"),
            (f"{_REGISTRY}/gpu_pre_training:amd64-abc1234", "success"),
        ],
    )

  def test_a_suite_task_marked_successful_by_hand_does_not_pass(self):
    # (state of the suite run that the task triggered, the reported result or None while it runs)
    for suite_state, expected in (("failed", "failed"), (None, "unknown"), ("running", None), ("success", "success")):
      with self.subTest(suite_state=suite_state):
        self.airflow = FakeAirflow()
        self.add_tpu_run(
            "1",
            "2026-12-30T01:00:00+00:00",
            "abc1234",
            scope="tpu-pre-training",
            task_states={"trigger_tpu_pre_training": "success"},
            suite_states={"trigger_tpu_pre_training": suite_state},
        )
        self.assertEqual([r["e2e_state"] for r in self.collect()], [expected] if expected else [])

  def test_a_later_run_that_skips_the_suite_does_not_hide_an_earlier_result(self):
    self.add_tpu_run(
        "1", "2026-12-30T01:00:00+00:00", "abc1234", scope="tpu", task_states={"trigger_tpu_post_training": "success"}
    )
    self.add_tpu_run("2", "2026-12-30T05:00:00+00:00", "abc1234", scope="tpu-pre-training", state="running")
    self.assertEqual(
        [(r["docker_image"], r["dag_run_id"]) for r in self.collect()],
        [(f"{_REGISTRY}/tpu_post_training:abc1234", "auto_gha__1__tpu")],
    )

  def test_skips_images_whose_tags_already_show_the_result(self):
    # (task state, tags besides the image tag, whether the result is reported)
    cases = (
        ("success", set(), True),
        ("success", {"verified-e2e-abc1234"}, False),
        # A passing re-run replaces an earlier failure, as the callback did.
        ("success", {"failed-e2e-abc1234"}, True),
        ("success", {"verified-e2e-abc1234", "failed-e2e-abc1234"}, True),
        ("success", {"verified-e2e-abc1234", "unknown-e2e-abc1234"}, True),
        ("success", {"verified-e2e-abc1234", "manual-e2e-abc1234-20261230T020000Z"}, False),
        ("failed", set(), True),
        ("failed", {"failed-e2e-abc1234"}, False),
        ("failed", {"unknown-e2e-abc1234"}, True),
        # A later failure of an image that passed is recorded, as the callback did.
        ("failed", {"verified-e2e-abc1234"}, True),
        # A manual promotion after the run started (at 01:00) is not undone; one before it does not waive the run.
        ("failed", {"verified-e2e-abc1234", "manual-e2e-abc1234-20261230T020000Z"}, False),
        ("failed", {"verified-e2e-abc1234", "manual-e2e-abc1234-20261230T005959Z"}, True),
        ("failed", {"manual-e2e-abc1234-20261230T005959Z", "manual-e2e-abc1234-20261230T020000Z"}, False),
        ("failed", {"verified-e2e-abc1234", "manual-e2e-abc1234", "manual-e2e-abc1234-soon"}, True),
        ("up_for_retry", {"unknown-e2e-abc1234"}, False),
        ("up_for_retry", {"failed-e2e-abc1234"}, True),
        ("up_for_retry", {"verified-e2e-abc1234"}, True),
        ("up_for_retry", {"verified-e2e-abc1234", "manual-e2e-abc1234-20261230T020000Z"}, False),
        # Result tags of another image tag do not count.
        ("success", {"verified-e2e-abc12345"}, True),
    )
    for state, tags, reported in cases:
      with self.subTest(state=state, tags=sorted(tags)):
        self.airflow = FakeAirflow()
        self.add_tpu_run(
            "1",
            "2026-12-30T01:00:00+00:00",
            "abc1234",
            scope="tpu-pre-training",
            state="success" if state == "success" else "failed",
            task_states={"trigger_tpu_pre_training": state},
        )
        self.registry = {f"{_REGISTRY}/tpu_pre_training:abc1234": {"tags": tags}}
        self.assertEqual(len(self.collect()), int(reported))

  def test_skips_images_that_do_not_exist(self):
    self.add_tpu_run(
        "1",
        "2026-12-30T01:00:00+00:00",
        "abc1234",
        scope="tpu-pre-training",
        task_states={"trigger_tpu_pre_training": "success"},
    )
    self.registry = {f"{_REGISTRY}/tpu_pre_training:abc1234": None}
    self.assertEqual(self.collect(), [])

  def test_ignores_unexpected_image_uris(self):
    # The run conf is not trusted: other strings must never reach gcloud on the build runner.
    for image in (
        "us-docker.pkg.dev/other/maxtext-images/tpu_pre_training:abc1234",
        f"{_REGISTRY}/tpu_pre_training:latest",
        f"{_REGISTRY}/tpu_pre_training:--log-http",
        f"{_REGISTRY}/../tpu_pre_training:abc1234",
        f"{_REGISTRY}/tpu_pre_training:abc1234\n",
        f"{_REGISTRY}-x/tpu_pre_training:abc1234",
        f"{_REGISTRY}_tpu_pre_training:abc1234",
        f"{_REGISTRY}/maxtext_jax_nightly:123",
    ):
      with self.subTest(image=image):
        self.airflow = FakeAirflow()
        self.add_tpu_run(
            "1",
            "2026-12-30T01:00:00+00:00",
            "abc1234",
            task_states={"trigger_tpu_pre_training": "success"},
            conf={"test_scope": "tpu-pre-training", "docker_images": {"tpu_pre_training": image}},
        )
        self.assertEqual(self.collect(), [])
        self.assertEqual(self.looked_up, [])

  def test_ignores_runs_with_an_unexpected_conf(self):
    # These runs are newer than the valid one, so a crash or a mix-up would also hide its result.
    for index, conf in enumerate(
        (
            "not a mapping",
            {"docker_images": "tpu"},
            {"docker_images": ["tpu"]},
            {"docker_images": _images("abc1234"), "test_scope": ["tpu"]},
            {"docker_images": {"tpu_pre_training": ["tpu"]}, "test_scope": "tpu"},
        )
    ):
      self.add_tpu_run(f"bad{index}", "2026-12-30T02:00:00+00:00", "abc1234", conf=conf)
    self.add_tpu_run(
        "1",
        "2026-12-30T01:00:00+00:00",
        "abc1234",
        scope="tpu-pre-training",
        task_states={"trigger_tpu_pre_training": "success"},
    )
    self.assertEqual([r["dag_run_id"] for r in self.collect()], ["auto_gha__1__tpu"])

  def test_ignores_runs_dated_in_the_future(self):
    # A run dated after now would otherwise stand for the image in every later collection.
    self.add_tpu_run(
        "1",
        "2026-12-30T01:00:00+00:00",
        "abc1234",
        scope="tpu-pre-training",
        task_states={"trigger_tpu_pre_training": "success"},
    )
    self.add_tpu_run("2", "2099-01-01T00:00:00+00:00", "abc1234", scope="tpu-pre-training", state="queued")
    self.assertEqual([r["dag_run_id"] for r in self.collect()], ["auto_gha__1__tpu"])

  def test_airflow_errors_other_than_not_found_are_raised(self):
    # Only a 404 means that there is no suite run or no digests; other errors fail the collection instead.
    for task_state, failing in (("success", "__post_training"), ("failed", "/return_value")):
      with self.subTest(failing=failing):
        self.airflow = FakeAirflow()
        self.add_tpu_run(
            "1",
            "2026-12-30T01:00:00+00:00",
            "abc1234",
            scope="tpu-post-training",
            task_states={"trigger_tpu_post_training": task_state, collect_e2e_results.PATHWAYS_TASK: "success"},
        )
        fake_get = self.airflow.get

        def get(path, fake_get=fake_get, failing=failing, **params):
          if path.endswith(failing):
            raise urllib.error.HTTPError(path, 503, "Service Unavailable", None, None)
          return fake_get(path, **params)

        self.airflow.get = get
        with self.assertRaises(urllib.error.HTTPError):
          self.collect()

  def test_ignores_runs_not_started_by_github(self):
    self.airflow.add_run(
        "maxtext_e2e_tpu_tests",
        "manual__2026-12-30T01:00:00+00:00__tpu",
        "2026-12-30T01:00:00+00:00",
        "abc1234",
        scope="tpu-pre-training",
        task_states={"trigger_tpu_pre_training": "success"},
    )
    self.assertEqual(self.collect(), [])

  def test_orders_results_from_oldest_to_newest_run(self):
    # Timestamps are compared as times, not as strings.
    for run_id, execution_date in (("2", "2026-12-30T01:00:00.500000+00:00"), ("1", "2026-12-30T01:00:00Z")):
      self.add_tpu_run(
          run_id,
          execution_date,
          f"{run_id}000000",
          scope="tpu-pre-training",
          task_states={"trigger_tpu_pre_training": "success"},
      )
    self.assertEqual([r["dag_run_id"] for r in self.collect()], ["auto_gha__1__tpu", "auto_gha__2__tpu"])

  def test_missing_pathways_xcom(self):
    self.add_tpu_run(
        "1",
        "2026-12-30T01:00:00+00:00",
        "abc1234",
        scope="tpu-post-training",
        task_states={"trigger_tpu_post_training": "success"},
    )
    self.assertEqual([r["pathways_server_digests"] for r in self.collect()], [""])


class GcloudImageTest(unittest.TestCase):
  """Checks the gcloud calls that read the digest, tags, and upload time of an image."""

  IMAGE = "us-docker.pkg.dev/proj/maxtext-images/tpu_pre_training"

  def setUp(self):
    super().setUp()
    self.calls = []
    self.outputs = {}

  def fake_run(self, args, capture_output, text, check):
    """Answers like gcloud from self.outputs, keyed by the gcloud command group."""
    self.assertTrue(capture_output and text)
    self.assertFalse(check)
    self.calls.append(args)
    key = " ".join(args[1:4]) if args[1] == "container" else " ".join(args[1:3])
    returncode, stdout = self.outputs[key]
    stderr = f"ERROR: {key} failed" if returncode else ""
    return subprocess.CompletedProcess(args, returncode, stdout, stderr)

  def gcloud_image(self):
    with mock.patch.object(collect_e2e_results.subprocess, "run", self.fake_run):
      return collect_e2e_results.gcloud_image(f"{self.IMAGE}:abc1234")

  def test_reads_the_digest_its_tags_and_upload_time(self):
    self.outputs = {
        "container images describe": (0, f"{_DIGEST_A}\n"),
        "container images list-tags": (0, "abc1234\nverified-e2e-abc1234\n"),
        "artifacts versions": (0, "2026-12-30T18:37:32.168303Z\n"),
    }
    self.assertEqual(
        self.gcloud_image(),
        {
            "digest": _DIGEST_A,
            "tags": {"abc1234", "verified-e2e-abc1234"},
            "uploaded": _time("2026-12-30T18:37:32.168303+00:00"),
        },
    )
    self.assertEqual(len(self.calls), 3)
    describe, list_tags, version = self.calls[0], self.calls[1], self.calls[2]
    self.assertEqual(describe[:5], ["gcloud", "container", "images", "describe", f"{self.IMAGE}:abc1234"])
    self.assertEqual(list_tags[:5], ["gcloud", "container", "images", "list-tags", self.IMAGE])
    self.assertIn(f'--filter=digest="{_DIGEST_A}"', list_tags)
    self.assertIn("--flatten=tags[]", list_tags)
    self.assertEqual(
        version[1:5] + sorted(version[5:]),
        ["artifacts", "versions", "describe", _DIGEST_A]
        + sorted(
            [
                "--format=value(createTime)",
                "--location=us",
                "--package=tpu_pre_training",
                "--project=proj",
                "--repository=maxtext-images",
            ]
        ),
    )

  def test_missing_image(self):
    for describe in ((1, ""), (0, ""), (0, "not-a-digest\n")):
      with self.subTest(describe=describe):
        self.calls = []
        self.outputs = {"container images describe": describe}
        with contextlib.redirect_stdout(io.StringIO()) as out:
          self.assertIsNone(self.gcloud_image())
        self.assertEqual(len(self.calls), 1)
        # gcloud's own message is shown, so that an access problem does not look like a missing image.
        self.assertIn(
            "ERROR: container images describe failed" if describe[0] else repr(describe[1].strip()), out.getvalue()
        )

  def test_lookup_errors_are_raised(self):
    for failing in ("container images list-tags", "artifacts versions"):
      with self.subTest(failing=failing):
        self.outputs = {
            "container images describe": (0, f"{_DIGEST_A}\n"),
            "container images list-tags": (0, "abc1234\n"),
            "artifacts versions": (0, "2026-12-30T18:37:32Z\n"),
            failing: (1, ""),
        }
        with self.assertRaisesRegex(RuntimeError, f"ERROR: {failing} failed"):
          self.gcloud_image()


class MainTest(unittest.TestCase):

  def test_writes_the_results_as_one_output_line(self):
    results = [{"docker_image": f"{_REGISTRY}/tpu_pre_training:abc1234", "e2e_state": "success"}]
    with tempfile.TemporaryDirectory() as tmp:
      output = pathlib.Path(tmp) / "output"
      env = {"AIRFLOW_URI": "https://airflow.example", "AIRFLOW_TOKEN": "tok", "GITHUB_OUTPUT": str(output)}
      with (
          mock.patch.dict("os.environ", env),
          mock.patch.object(collect_e2e_results, "collect", return_value=results) as collect,
      ):
        self.assertEqual(collect_e2e_results.main(["--registry", _REGISTRY, "--image-re", _IMAGE_RE]), 0)
      self.assertEqual(output.read_text(encoding="utf-8"), f"results={json.dumps(results)}\n")
    self.assertEqual(
        collect.call_args.args[1:], (collect_e2e_results.gcloud_image, mock.ANY, mock.ANY, _REGISTRY, _IMAGE_RE)
    )


class AirflowTest(unittest.TestCase):

  def test_get_sends_the_token_and_encodes_the_query(self):
    opener = FakeOpener({"dag_runs": []})
    airflow = collect_e2e_results.Airflow("https://airflow.example/", "tok", opener=opener)
    self.assertEqual(airflow.get("dags/d/dagRuns", execution_date_gte="2026-12-30T00:00:00+00:00"), {"dag_runs": []})
    self.assertEqual(
        opener.request.full_url,
        "https://airflow.example/api/v1/dags/d/dagRuns?execution_date_gte=2026-12-30T00%3A00%3A00%2B00%3A00",
    )
    self.assertEqual(opener.request.get_header("Authorization"), "Bearer tok")
    # Redirects must not carry the token.
    self.assertNotIn("Authorization", opener.request.headers)

  def test_run_ids_are_quoted_in_paths(self):
    opener = FakeOpener({"task_instances": []})
    airflow = collect_e2e_results.Airflow("https://airflow.example", "tok", opener=opener)
    collect_e2e_results.task_states(airflow, "d", "auto_gha__1__2026-12-30T00:00:00Z__tpu")
    self.assertIn("/dagRuns/auto_gha__1__2026-12-30T00%3A00%3A00Z__tpu/taskInstances", opener.request.full_url)


if __name__ == "__main__":
  unittest.main()
