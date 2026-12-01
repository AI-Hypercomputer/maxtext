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

"""An environment family as the agent loop sees it (trainer side): its env class gives the protocol its facts, its
simulator pool carries out each answer's action in the trajectory's episode, and the result becomes the next user
turn (the robot's quantities and the labelled frames)."""

from __future__ import annotations

import importlib
import json
import os
import time
from typing import Any

from maxtext.rl_envs import protocol
from maxtext.rl_envs.episode import Episode
from maxtext.rl_envs.sim.pool import SimulatorPool
from maxtext.rl_envs.sim.schemas import EnvResult

# family name -> env class path; the env class carries the facts (SCHEMA, CAMERAS, prompts) and the simulator code
FAMILIES = {
    "libero": "maxtext.rl_envs.libero.env.LiberoEnv",
}


def resolve_env_class(family: str):
  dotted = FAMILIES[family]
  module_name, _, attr = dotted.rpartition(".")
  return getattr(importlib.import_module(module_name), attr)


class EnvFamily:
  """One family's prompts, schema and simulator pool."""

  def __init__(self, family: str, python: str, num_workers: int, log_dir: str, pythonpath: str | None = None) -> None:
    self.family = family
    self.env_class = resolve_env_class(family)
    self.pool = SimulatorPool(
        FAMILIES[family],
        python=python,
        n=num_workers,
        log_dir=log_dir,
        env=self.env_class.worker_env(),
        pythonpath=pythonpath,
        start_timeout_s=self.env_class.START_TIMEOUT_S,
        call_timeout_s=self.env_class.ROLLOUT_TIMEOUT_S,
    )
    self.log_path = os.path.join(log_dir, f"actions_{os.getpid()}.jsonl")

  async def start(self) -> None:
    await self.pool.astart()

  def close(self) -> None:
    self.pool.close()

  # ---- the conversation ------------------------------------------------------------------------------------------

  def system_prompt(self, result: EnvResult) -> str:
    return protocol.system_prompt(self.env_class.ENVIRONMENT_PROMPT, result["instruction"], self.env_class.EXAMPLE_ACTION)

  def observation(self, result: EnvResult) -> list[dict[str, Any]] | None:
    """The user turn for ``result`` as content blocks (None once the episode ended): the quantities and the reminder,
    then "[camera]" and the PNG bytes per camera."""
    if result["images"] is None:
      return None
    blocks: list[dict[str, Any]] = [{"type": "text", "text": protocol.turn_text(result["state"])}]
    for name, png in zip(self.env_class.CAMERAS, result["images"]):
      blocks.append({"type": "text", "text": f"[{name}]"})
      blocks.append({"type": "image", "png": png})
    return blocks

  # ---- the episode's calls ---------------------------------------------------------------------------------------

  async def open(self, episode: Episode) -> tuple[list[dict[str, Any]] | None, EnvResult]:
    t0 = time.monotonic()
    result = await self.pool.rollout(episode.env_args, [], None)
    self._log_call(episode, 0, None, result, time.monotonic() - t0)
    return self.observation(result), result

  async def step(self, episode: Episode, action: Any) -> tuple[list[dict[str, Any]] | None, EnvResult]:
    """Validates ``action`` against the schema (InvalidAction otherwise) and carries it out."""
    normalized = protocol.check_action(action, self.env_class.SCHEMA, getattr(self.env_class, "DELTA_LIMITS", None))
    t0 = time.monotonic()
    steps_before = len(episode.actions)
    result = await self.pool.rollout(episode.env_args, episode.actions, normalized)
    self._log_call(episode, steps_before, normalized, result, time.monotonic() - t0)
    return self.observation(result), result

  def _log_call(self, episode: Episode, steps_before: int, action: Any, result: EnvResult, seconds: float) -> None:
    """Appends one simulator call record to the call log."""
    record = {
        "time": round(time.time(), 1),
        "seconds": round(seconds, 2),
        "uid": episode.uid,
        "env": episode.env_args,
        "steps_before": steps_before,
        "action": action,
        "outcome": result["outcome"],
        "executed": result["executed"],
        "done": result["done"],
        "success": Episode.is_success(result),
        "progress": result.get("progress"),
        "progress_details": result.get("progress_details"),
        "state": result["state"],
    }
    with open(self.log_path, "a", encoding="utf-8") as f:
      f.write(json.dumps(record) + "\n")
