#!/usr/bin/env python3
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

"""Collects the results of finished MaxText E2E suites from the Airflow REST API.

Used by the scheduled run of `.github/workflows/promote_docker_image.yml`, so that the E2E results no longer depend on
the Airflow callback, which needs a GitHub token in the DAG run conf. run_e2e_tests.yml starts `maxtext_e2e_tests` runs
whose IDs start with `auto_gha__`, and those runs start the child DAG runs below, which run the suites. The run ID
prefix is only a naming convention: the results are as trustworthy as the Airflow permissions to create and edit runs
of these DAGs.

For each image that such a run tested in the lookback window, only the latest run that requested its suite counts:
the image is reported once the suite has finished in that run, which is when the callback fired, unless its E2E
result tags already show that result. Reporting only the latest run, and never for a digest pushed after that run
started, keeps a result from being applied to an image that the run did not test, such as an RC image rebuilt under
the same tag. Checking the tags keeps a result from being applied twice (also during the transition, while the
callback still reports it). A failed or unknown result of a run that started before a manual promotion is not applied
over it, so that the promotion is not undone. A suite passes only if its task and the suite's own DAG run both
succeeded, so marking the task as successful by hand does not pass an image. Results are ordered from the oldest run to
the newest, so that tagging them in order leaves `latest` on the newest image.

Writes `results=<JSON list>` to GITHUB_OUTPUT. Each result has `docker_image`, `digest` (the digest that was checked),
`e2e_state` (success, failed, or unknown, as for the callback), `pathways_server_digests` (comma-separated), and
`dag_run_id`.
"""

import argparse
import datetime
import json
import os
import re
import subprocess
import sys
import urllib.error
import urllib.parse
import urllib.request

# The child DAGs of maxtext_e2e_tests, and for each of their suites the task that runs it and the key of its image in
# the run conf's `docker_images`.
SUITES = {
    "maxtext_e2e_tpu_tests": (
        ("trigger_tpu_pre_training", "tpu_pre_training"),
        ("trigger_tpu_post_training", "tpu_post_training"),
    ),
    "maxtext_e2e_gpu_tests": (("trigger_gpu_pre_training", "gpu_pre_training"),),
}
# The `test_scope` values that request each suite, as in TestScope of maxtext_e2e_tests.py.
SUITE_SCOPES = {
    "tpu_pre_training": {"all", "tpu", "tpu-pre-training"},
    "tpu_post_training": {"all", "tpu", "tpu-post-training"},
    "gpu_pre_training": {"all", "gpu-pre-training"},
}
# The post-training suite also reports the Pathways server images that its workloads ran.
PATHWAYS_SUITE = "tpu_post_training"
PATHWAYS_TASK = "read_pathways_server_digests"
# The DAG run that each suite's task triggers and waits for: its DAG and the suffix that it adds to the run ID.
SUITE_RUNS = {
    "tpu_pre_training": ("maxtext_e2e_tpu_pre_training", "__pre_training"),
    "tpu_post_training": ("maxtext_e2e_tpu_post_training", "__post_training"),
    "gpu_pre_training": ("maxtext_e2e_gpu_pre_training", "__gpu_pre_training"),
}
RUNNING_STATES = {"queued", "running"}
RUN_ID_PREFIX = "auto_gha__"
FINISHED_RUN_STATES = {"success", "failed"}
# A suite has finished once its task is done, and for post-training also the task that reads the Pathways digests
# (it runs whatever the result). The callback fired at that point too.
DONE_STATES = {"success", "failed", "upstream_failed", "skipped", "removed"}
# The same mapping as the callback handling in promote_docker_image.yml; any other task state is unknown.
E2E_STATES = {"success": "success", "failed": "failed", "upstream_failed": "failed"}
NOT_RUN_STATES = {None, "skipped", "removed"}
DIGEST_RE = re.compile(r"sha256:[0-9a-f]{64}")
# The time in the manual-e2e-<tag>-<time> tags that tag_docker_image adds to manual promotions.
MANUAL_TIME_FORMAT = "%Y%m%dT%H%M%SZ"


def log(message):
  print(message, flush=True)


class Airflow:
  """A minimal client for the Airflow stable REST API."""

  def __init__(self, uri, token, opener=None):
    self._base = uri.rstrip("/") + "/api/v1/"
    self._token = token
    self._opener = opener or urllib.request.build_opener()

  def get(self, path, **params):
    """Returns the decoded JSON of GET <path>, with `params` as the query string."""
    url = self._base + path + ("?" + urllib.parse.urlencode(params, doseq=True) if params else "")
    request = urllib.request.Request(url)
    # Never send the access token on to where a redirect points.
    request.add_unredirected_header("Authorization", f"Bearer {self._token}")
    with self._opener.open(request, timeout=60) as response:
      return json.load(response)


def _run_path(dag_id, run_id):
  return f"dags/{dag_id}/dagRuns/{urllib.parse.quote(run_id, safe='')}"


def task_states(airflow, dag_id, run_id):
  """Returns the state of each task of a DAG run."""
  data = airflow.get(_run_path(dag_id, run_id) + "/taskInstances", limit=100)
  return {ti["task_id"]: ti["state"] for ti in data["task_instances"]}


def pathways_digests(airflow, dag_id, run_id):
  """Returns the Pathways server digests that a post-training run read, sorted and comma-separated."""
  try:
    entry = airflow.get(_run_path(dag_id, run_id) + f"/taskInstances/{PATHWAYS_TASK}/xcomEntries/return_value")
  except urllib.error.HTTPError as e:
    if e.code == 404:
      return ""
    raise
  return ",".join(sorted(set(DIGEST_RE.findall(str(entry.get("value") or "")))))


def suite_run_state(airflow, suite, run_id):
  """Returns the state of the DAG run that the task of `suite` in run `run_id` triggered, or None if there is none."""
  dag_id, suffix = SUITE_RUNS[suite]
  try:
    return airflow.get(_run_path(dag_id, run_id + suffix))["state"]
  except urllib.error.HTTPError as e:
    if e.code == 404:
      return None
    raise


def _gcloud(*args):
  """Runs gcloud and returns its output, or raises with gcloud's own error message."""
  done = subprocess.run(["gcloud", *args], capture_output=True, text=True, check=False)
  if done.returncode != 0:
    raise RuntimeError(f"gcloud {' '.join(args[:3])} failed: {done.stderr.strip()}")
  return done.stdout


def gcloud_image(image_uri):
  """Returns the digest that `image_uri` (<host>/<project>/<repository>/<name>:<tag>) points to, with its tags and
  Artifact Registry upload time, or None if gcloud cannot resolve it."""
  image = image_uri.rsplit(":", 1)[0]
  describe = subprocess.run(
      ["gcloud", "container", "images", "describe", image_uri, "--format=value(image_summary.digest)"],
      capture_output=True,
      text=True,
      check=False,
  )
  digest = describe.stdout.strip()
  if describe.returncode != 0 or not DIGEST_RE.fullmatch(digest):
    # Show gcloud's own message, so that an access or API problem is not mistaken for a missing image.
    log(f"::warning::gcloud could not resolve {image_uri}: {describe.stderr.strip() or repr(digest)}")
    return None
  tags = _gcloud(
      "container",
      "images",
      "list-tags",
      image,
      "--limit=unlimited",
      f'--filter=digest="{digest}"',
      "--flatten=tags[]",
      "--format=value(tags)",
  ).split()
  # Image creation times are not usable (builds set them to 1970), so read when Artifact Registry received the digest.
  host, project, repository, package = image.split("/", 3)
  uploaded = _gcloud(
      "artifacts",
      "versions",
      "describe",
      digest,
      f"--package={package}",
      f"--repository={repository}",
      f"--location={host.split('-docker.pkg.dev')[0]}",
      f"--project={project}",
      "--format=value(createTime)",
  ).strip()
  return {"digest": digest, "tags": set(tags), "uploaded": _time(uploaded)}


def manual_promotion_time(tags, image_tag):
  """Returns when the image was last promoted manually (manual-e2e-<tag>-<time> tags), or None."""
  prefix = f"manual-e2e-{image_tag}-"
  times = []
  for tag in tags:
    if tag.startswith(prefix):
      try:
        times.append(
            datetime.datetime.strptime(tag[len(prefix) :], MANUAL_TIME_FORMAT).replace(tzinfo=datetime.timezone.utc)
        )
      except ValueError:
        pass
  return max(times, default=None)


def already_reported(e2e_state, tags, image_tag, run_started):
  """Returns whether tagging an image with the `e2e_state` of a run that started at `run_started` would change nothing,
  or would undo a manual promotion.

  The tags show a result as tag_docker_image leaves it: verified-e2e-<tag> without failed-e2e-<tag> or
  unknown-e2e-<tag> for success, failed-e2e-<tag> or unknown-e2e-<tag> otherwise. A failed or unknown result of a run
  that started before the image was promoted manually is also skipped, so that the promotion is not undone; a run that
  started after the promotion tested the image again.
  """

  def has(prefix):
    return f"{prefix}-e2e-{image_tag}" in tags

  if e2e_state == "success":
    return has("verified") and not has("failed") and not has("unknown")
  promoted = manual_promotion_time(tags, image_tag)
  return has(e2e_state) or (promoted is not None and promoted > run_started)


def _time(value):
  """Parses an Airflow or Artifact Registry timestamp."""
  return datetime.datetime.fromisoformat(value.replace("Z", "+00:00"))


def latest_runs(airflow, since, until):
  """Returns, for each image that a GitHub-triggered run requested a suite for, its latest such run and suite.

  Only runs dated from `since` to `until` count, so that a run dated in the future cannot stand for an image.
  """
  latest = {}
  for dag_id, suites in SUITES.items():
    data = airflow.get(
        f"dags/{dag_id}/dagRuns",
        execution_date_gte=since,
        execution_date_lte=until,
        order_by="-execution_date",
        limit=100,
    )
    if data.get("total_entries", 0) > len(data["dag_runs"]):
      log(f"::warning::Only the latest {len(data['dag_runs'])} of {data['total_entries']} {dag_id} runs were read.")
    for run in data["dag_runs"]:
      if not run["dag_run_id"].startswith(RUN_ID_PREFIX):
        continue
      conf = run.get("conf") or {}
      images = conf.get("docker_images") if isinstance(conf, dict) else None
      scope = (conf.get("test_scope") or "all") if isinstance(conf, dict) else None
      if not isinstance(images, dict) or not isinstance(scope, str):
        log(f"::warning::Ignoring {dag_id} run {run['dag_run_id']}: its conf has no docker_images or test_scope.")
        continue
      for task_id, key in suites:
        image = images.get(key)
        if not isinstance(image, str) or not image or scope not in SUITE_SCOPES[key]:
          continue
        if image not in latest or _time(run["execution_date"]) > _time(latest[image]["run"]["execution_date"]):
          latest[image] = {"dag_id": dag_id, "run": run, "task_id": task_id, "suite": key}
  return latest


def collect(airflow, image_of, since, until, registry, image_re):
  """Returns the results to tag, ordered from the oldest run to the newest.

  Only image URIs of `registry` whose <name>:<tag> fully matches `image_re` (the IMAGE_RE that promote_docker_image.yml
  validates before tagging) are looked up with `image_of`, so no other string from a run conf reaches gcloud.
  """
  results = []
  latest = latest_runs(airflow, since, until)
  for image, found in sorted(latest.items(), key=lambda item: _time(item[1]["run"]["execution_date"])):
    run_id = found["run"]["dag_run_id"]
    if not image.startswith(registry + "/") or not re.fullmatch(image_re, image[len(registry) + 1 :]):
      log(f"::warning::Ignoring an unexpected image URI in {run_id}: {image!r}")
      continue
    states = task_states(airflow, found["dag_id"], run_id)
    suite_tasks = (found["task_id"], PATHWAYS_TASK) if found["suite"] == PATHWAYS_SUITE else (found["task_id"],)
    if found["run"]["state"] not in FINISHED_RUN_STATES and any(states.get(t) not in DONE_STATES for t in suite_tasks):
      log(f"{image}: waiting for {found['task_id']} to finish in its latest E2E run {run_id}.")
      continue
    state = states.get(found["task_id"])
    if state in NOT_RUN_STATES:
      log(f"{image}: {found['task_id']} did not run in {run_id} (state {state}).")
      continue
    current = image_of(image)
    if current is None:
      log(f"::warning::Skipping the result of {run_id} for {image}, which could not be read from Artifact Registry.")
      continue
    run_started = _time(found["run"]["execution_date"])
    if current["uploaded"] > run_started:
      log(f"{image}: {current['digest']} was pushed after {run_id} started; waiting for an E2E run that tests it.")
      continue
    e2e_state = E2E_STATES.get(state, "unknown")
    # The suite task succeeds only when the suite's own DAG run does, so check that run too: a suite task that was
    # marked as successful by hand does not pass the image.
    if e2e_state == "success":
      suite_state = suite_run_state(airflow, found["suite"], run_id)
      if suite_state in RUNNING_STATES:
        log(f"{image}: waiting for the {found['suite']} suite run of {run_id} to finish.")
        continue
      if suite_state != "success":
        log(f"::warning::{image}: {found['task_id']} succeeded in {run_id}, but its suite run is {suite_state}.")
        e2e_state = "failed" if suite_state == "failed" else "unknown"
    if already_reported(e2e_state, current["tags"], image.rsplit(":", 1)[1], run_started):
      log(f"{image}: already tagged ({e2e_state} in {run_id}, or promoted manually).")
      continue
    digests = pathways_digests(airflow, found["dag_id"], run_id) if found["suite"] == PATHWAYS_SUITE else ""
    log(f"{image}: {e2e_state} ({found['task_id']} {state} in {run_id}).")
    results.append(
        {
            "docker_image": image,
            "digest": current["digest"],
            "e2e_state": e2e_state,
            "pathways_server_digests": digests,
            "dag_run_id": run_id,
        }
    )
  return results


def main(argv=None):
  parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
  parser.add_argument("--registry", required=True, help="The Artifact Registry repository of the MaxText images.")
  parser.add_argument("--image-re", required=True, help="The pattern that <name>:<tag> of an image has to match.")
  parser.add_argument("--hours", type=float, default=24, help="How far back to look for E2E runs.")
  args = parser.parse_args(argv)
  now = datetime.datetime.now(datetime.timezone.utc)
  airflow = Airflow(os.environ["AIRFLOW_URI"], os.environ["AIRFLOW_TOKEN"])
  since = now - datetime.timedelta(hours=args.hours)
  results = collect(airflow, gcloud_image, since.isoformat(), now.isoformat(), args.registry, args.image_re)
  with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as output:
    output.write(f"results={json.dumps(results)}\n")
  log(f"{len(results)} result(s) to tag.")
  return 0


if __name__ == "__main__":
  sys.exit(main())
