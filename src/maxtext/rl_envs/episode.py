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

"""One trajectory's record: its env args, the native actions executed, and what the model's actions earned."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any
from uuid import uuid4

from maxtext.rl_envs.sim.schemas import EnvResult


class EndReason(str, Enum):
  """How an episode ends."""

  ENV = "env"  # the environment finished it (task done or the native step budget spent)
  PARSE = "parse"  # an answer without a usable action
  BUDGET = "budget"  # its response tokens ran out
  TURNS = "turns"  # its turn cap was reached
  ERROR = "error"  # the simulator failed


@dataclass(eq=False)
class Episode:
  """One run of a trajectory; the simulator pool knows it by its native-action history (stateless replay)."""

  env_args: dict[str, Any]
  uid: str = field(default_factory=lambda: uuid4().hex)
  actions: list[Any] = field(default_factory=list)  # every native action executed, in order
  num_chunks: int = 0  # the model's actions carried out
  chunk_rewards: list[float] = field(default_factory=list)
  outcomes: list[str | None] = field(default_factory=list)  # how each of the model's actions ended
  done: bool = False
  success: bool = False
  max_progress: float = 0.0  # the best dense progress seen in the episode (initial observation included)

  def observe(self, result: EnvResult) -> None:
    """Accounts for the initial observation (progress only)."""
    self.max_progress = max(self.max_progress, float(result.get("progress", 0.0)))

  def update(self, result: EnvResult) -> None:
    """Accounts for one of the model's actions by the simulator's ``result``."""
    self.actions.extend(result["actions"])
    self.chunk_rewards.append(float(sum(float(r) for r in result["rewards"])))
    self.outcomes.append(result["outcome"])
    self.num_chunks += 1
    self.done = bool(result["done"])
    self.success = self.is_success(result)
    self.max_progress = max(self.max_progress, float(result.get("progress", 0.0)))

  def record(self) -> dict[str, Any]:
    return {
        "env": self.env_args,
        "uid": self.uid,
        "actions": self.actions,
        "executed_steps": len(self.actions),
        "num_chunks": self.num_chunks,
        "chunk_rewards": self.chunk_rewards,
        "outcomes": self.outcomes,
        "done": self.done,
        "success": self.success,
        "max_progress": self.max_progress,
    }

  @staticmethod
  def is_success(result: EnvResult) -> bool:
    """Whether ``result`` ends its episode with the task done: the episode ended and the action earned a reward."""
    return bool(result["done"]) and sum(float(r) for r in result["rewards"]) > 0.0
