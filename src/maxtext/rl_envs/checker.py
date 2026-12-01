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

"""Smoke test of an environment family through the simulator pool: the initial observation and a few scripted actions
of one or more episodes, with timing. Writes the frames as PNGs and the call records.

  python -m maxtext.rl_envs.checker --family libero --sim_python /dev/shm/venvs/venv_libero/bin/python \
      --env_args '{"suite": "libero_goal", "task_id": 0, "trial_id": 0}' --out_dir /tmp/libero_check \
      --workers 4 --episodes 4
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import time

from maxtext.rl_envs.episode import Episode
from maxtext.rl_envs.family import EnvFamily

SCRIPTED_ACTIONS = [
    {"arm": {"x": 0.0, "y": 0.0, "z": -5.0, "roll": 0.0, "pitch": 0.0, "yaw": 0.0}, "gripper": {"width": 0.0}},
    {"arm": {"x": 5.0, "y": -5.0, "z": 0.0, "roll": 0.0, "pitch": 0.0, "yaw": 0.0}, "gripper": {"width": -1.0}},
    {"arm": {"x": 0.0, "y": 0.0, "z": 5.0, "roll": 0.0, "pitch": 0.0, "yaw": 0.3}, "gripper": {"width": 1.0}},
]


async def run_episode(family: EnvFamily, env_args: dict, out_dir: str, index: int, n_actions: int) -> dict:
  """Runs one scripted episode and saves rendered camera frames."""
  episode = Episode(env_args)
  t0 = time.monotonic()
  content, result = await family.open(episode)
  times = [time.monotonic() - t0]
  _save_frames(content, out_dir, index, 0)
  if index == 0:
    print("system prompt:\n" + family.system_prompt(result) + "\n")
    print("user turn text:", content[0]["text"])
  for turn, action in enumerate(SCRIPTED_ACTIONS[:n_actions], start=1):
    t0 = time.monotonic()
    content, result = await family.step(episode, action)
    times.append(time.monotonic() - t0)
    episode.update(result)
    _save_frames(content, out_dir, index, turn)
    print(f"[ep {index} turn {turn}] outcome={result['outcome']} executed={result['executed']} state={result['state']}")
    if episode.done:
      break
  return {"env": env_args, "seconds_per_call": [round(t, 2) for t in times], **episode.record()}


def _save_frames(content, out_dir: str, index: int, turn: int) -> None:
  if content is None:
    return
  camera = None
  for block in content:
    if block["type"] == "text" and block["text"].startswith("["):
      camera = block["text"].strip("[]")
    elif block["type"] == "image":
      with open(os.path.join(out_dir, f"ep{index}_t{turn}_{camera}.png"), "wb") as f:
        f.write(block["png"])


async def main_async(args) -> None:
  """Runs the scripted checker across a batch of episodes."""
  os.makedirs(args.out_dir, exist_ok=True)
  family = EnvFamily(
      args.family, args.sim_python, args.workers, os.path.join(args.out_dir, "sim_logs"), args.sim_pythonpath
  )
  t0 = time.monotonic()
  await family.start()
  print(f"pool of {args.workers} workers up in {time.monotonic() - t0:.1f}s")
  env_args = json.loads(args.env_args)
  episodes = [dict(env_args, trial_id=(env_args.get("trial_id", 0) + i) % 50) for i in range(args.episodes)]
  t0 = time.monotonic()
  records = await asyncio.gather(*(run_episode(family, e, args.out_dir, i, args.actions) for i, e in enumerate(episodes)))
  wall = time.monotonic() - t0
  calls = sum(len(r["seconds_per_call"]) for r in records)
  print(
      f"{len(records)} episodes, {calls} calls in {wall:.1f}s wall "
      f"({wall / calls:.2f}s per call amortized); pool stats {family.pool.stats}"
  )
  with open(os.path.join(args.out_dir, "records.jsonl"), "w", encoding="utf-8") as f:
    for r in records:
      f.write(json.dumps(r) + "\n")
  family.close()


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument("--family", default="libero")
  parser.add_argument("--sim_python", required=True)
  parser.add_argument("--sim_pythonpath", default=None, help="prepended to the workers' PYTHONPATH (the maxtext src dir)")
  parser.add_argument("--env_args", default='{"suite": "libero_goal", "task_id": 0, "trial_id": 0}')
  parser.add_argument("--out_dir", default="/tmp/libero_check")
  parser.add_argument("--workers", type=int, default=2)
  parser.add_argument("--episodes", type=int, default=2)
  parser.add_argument("--actions", type=int, default=3)
  asyncio.run(main_async(parser.parse_args()))


if __name__ == "__main__":
  main()
