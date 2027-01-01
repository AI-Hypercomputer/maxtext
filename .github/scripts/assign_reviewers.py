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
"""

import collections
import dataclasses
from collections.abc import Iterable, Mapping

TESTS_PREFIX = "tests/"
CORE_AREA = "core"
FALLBACK_POOL = "fallback"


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
