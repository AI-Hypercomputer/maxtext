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

"""Picks reviewers for a pull request from the path-based pools in `.github/reviewers.yml`.

Routing rules:
1. Each changed file belongs to the pool with the longest matching path prefix. A file that no pool covers
   belongs to the "core" area, which draws from the fallback pool, unless it is a test file (under `tests/`):
   those are skipped, because tests change together with the code they cover. A PR that only changes skipped
   files draws from the fallback pool.
2. Areas are ranked by their number of changed files. Each of the top `reviewers_per_pr` areas gets one
   reviewer, and any slots left are filled from the top-ranked areas again.
3. An area draws from its pool first, then from the broader pools that also cover its files, then from the
   fallback pool. The PR author and unavailable users are never picked.
4. Within a pool, the candidate with the fewest open review requests wins; ties go to the lower login.

`.github/workflows/assign_reviewers.yml` runs this script for one PR. For now it is a dry run: it writes the picks to
the job summary without requesting reviews, so the routing can be checked against the current CODEOWNERS requests.
"""

import collections
import dataclasses
import json
import os
import re
import subprocess
from collections.abc import Iterable, Mapping
from typing import Any

TESTS_PREFIX = "tests/"
CORE_AREA = "core"
FALLBACK_POOL = "fallback"
GH_TIMEOUT_SECONDS = 60
# The CI pipeline's summary jobs also fail while the heavy suites (including notebooks) wait for approval
# (`skip-ci-tests`), so the checks that run before approval are judged by the other jobs.
CI_SUMMARY_JOBS = frozenset({"All Required Tests Passed", "All Notebooks Passed"})
FAILED_JOB_CONCLUSIONS = frozenset({"failure", "cancelled", "timed_out"})
COPYBARA_LOGIN = "copybara-service[bot]"
# Only approvals from users with write access count. The REST `permission` field reports `maintain` as `write`.
APPROVING_PERMISSIONS = frozenset({"admin", "write"})
_HTTP_STATUS = re.compile(r"\(HTTP (\d{3})\)")


@dataclasses.dataclass(frozen=True)
class Pool:
  """Path prefixes and the people who review changes under them."""

  name: str
  paths: tuple[str, ...]
  reviewers: tuple[str, ...]


@dataclasses.dataclass(frozen=True)
class Config:
  """The parsed contents of `.github/reviewers.yml`."""

  reviewers_per_pr: int
  fallback: Pool
  pools: tuple[Pool, ...]


@dataclasses.dataclass(frozen=True)
class Pick:
  """A selected reviewer, with the area they review and the pool they were drawn from."""

  login: str
  area: str
  pool: str


@dataclasses.dataclass
class _Area:
  """Changed files that share a most specific pool, and the pools to draw their reviewers from, in order."""

  name: str
  chain: tuple[Pool, ...]
  files: int = 0


def _non_empty_strings(where: str, value: object) -> tuple[str, ...]:
  if not isinstance(value, list) or not value or not all(isinstance(item, str) and item.strip("/") for item in value):
    raise ValueError(f"{where} must be a non-empty list of non-empty strings, got {value!r}")
  return tuple(value)


def parse_config(data: Mapping[str, object]) -> Config:
  """Validates a loaded `.github/reviewers.yml` document and returns it as a `Config`."""
  reviewers_per_pr = data["reviewers_per_pr"]
  if not isinstance(reviewers_per_pr, int) or reviewers_per_pr < 1:
    raise ValueError(f"reviewers_per_pr must be a positive integer, got {reviewers_per_pr!r}")
  fallback = Pool(FALLBACK_POOL, (), _non_empty_strings("fallback", data["fallback"]))
  pools = []
  for name, spec in data["pools"].items():
    paths = tuple(path.strip("/") for path in _non_empty_strings(f"pools.{name}.paths", spec["paths"]))
    pools.append(Pool(name, paths, _non_empty_strings(f"pools.{name}.reviewers", spec["reviewers"])))
  return Config(reviewers_per_pr, fallback, tuple(pools))


def _covers(prefix: str, path: str) -> bool:
  return path == prefix or path.startswith(f"{prefix}/")


def matching_pools(path: str, pools: Iterable[Pool]) -> list[Pool]:
  """Returns the pools that cover `path`, the most specific (longest matching prefix) first."""
  matches = []
  for pool in pools:
    longest = max((len(prefix) for prefix in pool.paths if _covers(prefix, path)), default=0)
    if longest:
      matches.append((longest, pool))
  return [pool for _, pool in sorted(matches, key=lambda match: (-match[0], match[1].name))]


def _areas(changed_files: Iterable[str], config: Config) -> list[_Area]:
  """Groups the changed files into areas, ranked by number of files and then by name."""
  areas: dict[str, _Area] = {}
  for path in sorted(changed_files):
    pools = matching_pools(path, config.pools)
    if pools:
      name, chain = pools[0].name, (*pools, config.fallback)
    elif path.startswith(TESTS_PREFIX):
      continue
    else:
      name, chain = CORE_AREA, (config.fallback,)
    areas.setdefault(name, _Area(name, chain)).files += 1
  return sorted(areas.values(), key=lambda area: (-area.files, area.name))


def select_reviewers(
    changed_files: Iterable[str],
    config: Config,
    author: str,
    open_review_requests: Mapping[str, int],
    unavailable: Iterable[str] = (),
) -> list[Pick]:
  """Picks up to `config.reviewers_per_pr` reviewers for a PR that changes `changed_files`.

  Args:
    changed_files: Paths of the files that the PR changes, relative to the repository root.
    config: The reviewer pools.
    author: Login of the PR author, who is never picked.
    open_review_requests: Number of open PRs that currently request a review from each login.
    unavailable: Logins that must not be picked, e.g. users whose GitHub status is "Busy".

  Returns:
    The picks, in the order they were made. There are fewer than `config.reviewers_per_pr` only when the pools,
    including the fallback pool, run out of available reviewers.
  """
  excluded = {author.lower(), *(login.lower() for login in unavailable)}
  load = collections.Counter({login.lower(): count for login, count in open_review_requests.items()})
  areas = _areas(changed_files, config) or [_Area(FALLBACK_POOL, (config.fallback,))]
  covered = areas[: config.reviewers_per_pr]
  picks: list[Pick] = []

  def pick_one(area: _Area) -> bool:
    taken = excluded | {pick.login.lower() for pick in picks}
    for pool in area.chain:
      candidates = [reviewer for reviewer in pool.reviewers if reviewer.lower() not in taken]
      if candidates:
        login = min(candidates, key=lambda candidate: (load[candidate.lower()], candidate.lower()))
        picks.append(Pick(login, area.name, pool.name))
        return True
    return False

  # Give each of the top areas one reviewer first, then fill the slots left from the top-ranked areas.
  for area in covered:
    pick_one(area)
  for area in covered:
    while len(picks) < config.reviewers_per_pr:
      if not pick_one(area):
        break
  return picks


class ApiError(RuntimeError):
  """A failed `gh api` call, with the HTTP status when `gh` reports one."""

  def __init__(self, status: int | None, message: str):
    super().__init__(message)
    self.status = status


def gh_api(endpoint: str, *, paginate: bool = False) -> Any:
  """Calls the GitHub REST API through `gh api`. With `paginate`, returns the list of all pages."""
  command = ["gh", "api", *(["--paginate", "--slurp"] if paginate else []), endpoint]
  process = subprocess.run(command, capture_output=True, text=True, timeout=GH_TIMEOUT_SECONDS, check=False)
  if process.returncode != 0:
    message = process.stderr.strip() or process.stdout.strip()
    status = _HTTP_STATUS.search(message)
    raise ApiError(int(status.group(1)) if status else None, f"gh api {endpoint}: {message}")
  return json.loads(process.stdout)


def fetch_changed_files(repo: str, number: int) -> list[str]:
  """Returns the paths that a PR changes, including the old paths of renamed files."""
  paths = []
  for page in gh_api(f"repos/{repo}/pulls/{number}/files?per_page=100", paginate=True):
    for change in page:
      paths.append(change["filename"])
      if "previous_filename" in change:
        paths.append(change["previous_filename"])
  return paths


def fetch_open_review_requests(repo: str) -> collections.Counter:
  """Counts, for each login (lowercased), the open PRs that currently request a review from them."""
  pulls = (pull for page in gh_api(f"repos/{repo}/pulls?state=open&per_page=100", paginate=True) for pull in page)
  return collections.Counter(user["login"].lower() for pull in pulls for user in pull["requested_reviewers"])


def fetch_logins_without_approval_rights(repo: str, logins: Iterable[str]) -> dict[str, str]:
  """Returns the logins whose approval wouldn't count, with the reason: no write access, or no such user."""
  reasons = {}
  for login in sorted(set(logins), key=str.lower):
    try:
      permission = gh_api(f"repos/{repo}/collaborators/{login}/permission")["permission"]
    except ApiError as error:
      if error.status != 404:
        raise
      reasons[login] = "not a GitHub user"
      continue
    if permission not in APPROVING_PERMISSIONS:
      reasons[login] = f"{permission} access"
  return reasons


def fetch_failed_ci_jobs(repo: str, run_id: int) -> list[str]:
  """Returns the names of the jobs that failed in a CI run, other than the `CI_SUMMARY_JOBS`."""
  pages = gh_api(f"repos/{repo}/actions/runs/{run_id}/jobs?per_page=100", paginate=True)
  jobs = (job for page in pages for job in page["jobs"])
  return sorted(
      job["name"] for job in jobs if job["name"] not in CI_SUMMARY_JOBS and job["conclusion"] in FAILED_JOB_CONCLUSIONS
  )


def skip_reason(pull: Mapping[str, Any]) -> str | None:
  """Returns why the PR gets no reviewers from this workflow, or None."""
  if pull["state"] != "open":
    return "the PR is closed"
  if pull["draft"]:
    return "the PR is a draft"
  if pull["user"]["login"] == COPYBARA_LOGIN:
    return "Copybara PRs are already reviewed internally"
  return None


def summary(
    pull: Mapping[str, Any],
    config: Config,
    picks: list[Pick],
    load: collections.Counter,
    without_rights: Mapping[str, str],
) -> str:
  """Formats the dry-run result as Markdown for the job summary."""
  lines = [
      f"### Reviewers for #{pull['number']} (dry run)",
      "",
      f"Author: {pull['user']['login']}. Reviewers requested now, by CODEOWNERS or the author: "
      f"{len(pull['requested_reviewers'])}.",
      "",
      "| Reviewer | Area | Pool | Open review requests |",
      "| --- | --- | --- | --- |",
      *(f"| {pick.login} | {pick.area} | {pick.pool} | {load[pick.login.lower()]} |" for pick in picks),
  ]
  if len(picks) < config.reviewers_per_pr:
    lines += ["", f"Only {len(picks)} of {config.reviewers_per_pr} reviewers are available in the pools."]
  if without_rights:
    left_out = ", ".join(f"{login} ({reason})" for login, reason in without_rights.items())
    lines += ["", f"Left out of the pools because their approval wouldn't count: {left_out}."]
  lines += ["", "Dry run: no reviews were requested."]
  return "\n".join(lines) + "\n"


def main() -> None:
  repo = os.environ["GITHUB_REPOSITORY"]
  number = int(os.environ["PR_NUMBER"])
  # Empty for PRs from forks, which can't run CI until a maintainer approves it, and for manual runs.
  ci_run_id = os.environ["CI_RUN_ID"]
  with open(os.environ["REVIEWERS_JSON"], encoding="utf-8") as file:
    config = parse_config(json.load(file))

  pull = gh_api(f"repos/{repo}/pulls/{number}")
  reason = skip_reason(pull)
  if reason is None and ci_run_id:
    failed = fetch_failed_ci_jobs(repo, int(ci_run_id))
    if failed:
      reason = f"CI jobs failed: {', '.join(failed)}"
  if reason:
    text = f"Skipped #{number}: {reason}.\n"
  else:
    load = fetch_open_review_requests(repo)
    pool_members = {*config.fallback.reviewers, *(login for pool in config.pools for login in pool.reviewers)}
    without_rights = fetch_logins_without_approval_rights(repo, pool_members)
    picks = select_reviewers(fetch_changed_files(repo, number), config, pull["user"]["login"], load, without_rights)
    text = summary(pull, config, picks, load, without_rights)
  print(text, end="")
  # Unset when the script runs outside GitHub Actions.
  summary_path = os.environ.get("GITHUB_STEP_SUMMARY")
  if summary_path:
    with open(summary_path, "a", encoding="utf-8") as file:
      file.write(text)


if __name__ == "__main__":
  main()
