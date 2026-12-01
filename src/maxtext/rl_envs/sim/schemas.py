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

"""What crosses the pipe between the trainer side and a simulator worker (plain Python types only: the two sides run
different interpreters, so frames travel as PNG bytes)."""

from __future__ import annotations

from typing import Any, TypedDict


class EnvResult(TypedDict):
  """One call of an env: the protocol's keys."""

  images: list[bytes] | None  # the cameras' frames as PNG bytes in CAMERAS order; None once the episode ended
  state: dict[str, dict[str, float]] | None  # the parts' quantities as the model reads them; None: not readable
  actions: list[Any]  # the native actions the call carried out
  rewards: list[float]  # one per native action
  done: bool
  executed: int
  outcome: str | None  # how the action ended (reached | stopped | done | budget | timeout); None without an action
  instruction: str  # the episode's task
  progress: float  # dense task progress in [0, 1] from privileged state (reward shaping), 1 when the goal holds
  progress_details: dict[str, float]  # per goal predicate


class Request(TypedDict, total=False):
  """A stateless rollout request: rebuild the episode from ``env_args``, replay ``history``, run ``action``."""

  env_args: dict[str, Any]
  history: list[Any]
  action: dict[str, dict[str, float]] | None
