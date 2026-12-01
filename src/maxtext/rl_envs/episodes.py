# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Episode files: the RL "dataset" of a robot-use run is a product of env constructor arguments, no prompts.

An episode file is JSON: {"family": <family name>, "data_source": <env key>, "env": {<key>: [values] | "a-b,c", ...}}
or a list of such products under "env". One episode is one combination of a product's values.
"""

from __future__ import annotations

import itertools
import json
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class EpisodeSpec:
  family: str
  data_source: str  # the env key whose value groups the metrics (e.g. "suite")
  env_args: dict[str, Any]

  @property
  def task_key(self) -> str:
    return json.dumps(self.env_args, sort_keys=True)


def parse_range(ranges: str) -> list[int]:
  """ "0-3,7" -> [0, 1, 2, 3, 7]."""
  numbers: list[int] = []
  for part in ranges.split(","):
    part = part.strip()
    if not part:
      continue
    if "-" in part:
      first, last = part.split("-")
      numbers.extend(range(int(first), int(last) + 1))
    else:
      numbers.append(int(part))
  return numbers


def load_episode_file(path: str) -> list[EpisodeSpec]:
  """Expands one episode file into its episodes."""
  with open(path, encoding="utf-8") as f:
    episode_file = json.load(f)
  family = episode_file["family"]
  data_source = episode_file.get("data_source", "")
  products = episode_file["env"] if isinstance(episode_file["env"], list) else [episode_file["env"]]
  specs: list[EpisodeSpec] = []
  for product in products:
    keys = list(product)
    values = [parse_range(v) if isinstance(v, str) else list(v) for v in product.values()]
    for combination in itertools.product(*values):
      specs.append(EpisodeSpec(family, data_source, dict(zip(keys, combination))))
  return specs


def load_episode_files(paths: str | list[str]) -> list[EpisodeSpec]:
  """Expands comma-separated or listed episode files."""
  if isinstance(paths, str):
    paths = [p.strip() for p in paths.split(",") if p.strip()]
  specs: list[EpisodeSpec] = []
  for path in paths:
    specs.extend(load_episode_file(path))
  return specs
