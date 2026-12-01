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

"""Collects rollouts of the robot agent loop (zero-shot baseline / evaluation / offline data for the trainer).

  python -m maxtext.trainers.post_train.rl.robot.collect_rollouts \
      --episode_files src/maxtext/configs/rl_robot/episodes/libero_goal_demo.json --hf_id Qwen/Qwen3-VL-2B-Thinking \
      --server http://127.0.0.1:8300 --sim_python /dev/shm/venvs/venv_libero/bin/python --sim_workers 32 \
      --group_size 4 --concurrency 32 --out_dir /dev/shm/hengtaoguo/rollouts/baseline

Writes ``trajectories.jsonl`` (token ids, response mask, logprobs, base64 PNG frames, grids, turns, reward) and
``summary.json`` (success per task, end reasons, token statistics).
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import collections
import json
import os
import statistics
import time
from dataclasses import asdict

from maxtext.rl_envs.episodes import load_episode_files
from maxtext.rl_envs.family import EnvFamily
from maxtext.trainers.post_train.rl.robot.agent_loop import AgentLoop, RolloutConfig, Trajectory, collect
from maxtext.trainers.post_train.rl.robot.conversation import Conversation
from maxtext.trainers.post_train.rl.robot.rollout_client import RolloutClient


def trajectory_to_json(traj: Trajectory) -> dict:
  """Serializes a Trajectory (including base64 PNG frames) to a JSON-safe dict."""
  d = {
      "spec": {"family": traj.spec.family, "data_source": traj.spec.data_source, "env_args": traj.spec.env_args},
      "uid": traj.uid,
      "token_ids": traj.token_ids,
      "response_mask": traj.response_mask,
      "logprobs": traj.logprobs,
      "images_b64": [base64.b64encode(p).decode() for p in traj.images],
      "image_grid_thw": traj.image_grid_thw,
      "image_tokens": traj.image_tokens,
      "prompt_len": traj.prompt_len,
      "turns": [asdict(t) for t in traj.turns],
      "end_reason": traj.end_reason.value if traj.end_reason else None,
      "reward": traj.reward,
      "success": traj.success,
      "episode": traj.episode,
      "weights_version": traj.weights_version,
      "seconds": traj.seconds,
  }
  return d


def summarize(groups: list[list[Trajectory]], family_env_class) -> dict:
  """Computes aggregate success, reward, progress, and turn statistics."""
  trajs = [t for g in groups for t in g]
  by_task: dict[str, list[Trajectory]] = collections.defaultdict(list)
  for t in trajs:
    by_task[family_env_class.task_name(t.spec.env_args)].append(t)
  end_reasons = collections.Counter(t.end_reason.value if t.end_reason else "none" for t in trajs)
  gen = [t.num_generated for t in trajs]
  turns = [len(t.turns) for t in trajs]
  think_closed = [turn.closed_think and not turn.forced for t in trajs for turn in t.turns]
  forced = [turn.forced for t in trajs for turn in t.turns]
  parsed = [turn.parsed for t in trajs for turn in t.turns]
  groups_with_variance = sum(1 for g in groups if len({t.reward for t in g}) > 1)
  return {
      "trajectories": len(trajs),
      "success_rate": sum(t.success for t in trajs) / max(1, len(trajs)),
      "mean_reward": sum(t.reward for t in trajs) / max(1, len(trajs)),
      "max_progress_mean": statistics.mean([t.episode.get("max_progress", 0.0) for t in trajs] or [0]),
      "max_progress_by_task": {
          k: statistics.mean([t.episode.get("max_progress", 0.0) for t in v]) for k, v in sorted(by_task.items())
      },
      "groups": len(groups),
      "groups_with_reward_variance": groups_with_variance,
      "success_by_task": {k: sum(t.success for t in v) / len(v) for k, v in sorted(by_task.items())},
      "end_reasons": dict(end_reasons),
      "turns_mean": statistics.mean(turns) if turns else 0,
      "generated_tokens_mean": statistics.mean(gen) if gen else 0,
      "generated_tokens_max": max(gen) if gen else 0,
      "context_tokens_max": max((t.summary()["tokens"] for t in trajs), default=0),
      "turn_closed_think_rate": sum(think_closed) / max(1, len(think_closed)),
      "turn_parsed_rate": sum(parsed) / max(1, len(parsed)),
      "turn_forced_rate": sum(forced) / max(1, len(forced)),
      "turn_stalled_rate": sum(1 for t in trajs for turn in t.turns if turn.parsed and turn.executed <= 2)
      / max(1, len(parsed)),
      "turn_gen_tokens_mean": statistics.mean([turn.gen_tokens for t in trajs for turn in t.turns] or [0]),
      "seconds_per_trajectory_mean": statistics.mean([t.seconds for t in trajs] or [0]),
  }


async def main_async(args) -> None:
  """Collects rollouts from the rollout server and writes summary artifacts."""
  os.makedirs(args.out_dir, exist_ok=True)
  specs = load_episode_files(args.episode_files)
  if args.max_episodes > 0:
    specs = specs[: args.max_episodes]
  print(f"{len(specs)} episodes x {args.group_size} rollouts")
  family = EnvFamily(
      specs[0].family, args.sim_python, args.sim_workers, os.path.join(args.out_dir, "sim"), args.sim_pythonpath
  )
  await family.start()
  client = RolloutClient(args.server)
  health = await client.wait_ready()
  print("rollout server:", health)
  conv = Conversation(args.hf_id, args.image_px)
  cfg = RolloutConfig(
      response_budget=args.response_budget,
      max_model_len=args.max_model_len,
      max_tokens_per_turn=args.max_tokens_per_turn,
      max_turns=args.max_turns,
      think_cap=args.think_cap,
      answer_tokens=args.answer_tokens,
      temperature=args.temperature,
      top_p=args.top_p,
      image_px=args.image_px,
      format_reward=args.format_reward,
      progress_weight=args.progress_weight,
      stall_penalty=args.stall_penalty,
  )
  loop = AgentLoop(family, client, conv, cfg, log_dir=os.path.join(args.out_dir, "logs"))
  t0 = time.time()
  groups = await collect(loop, specs, args.group_size, args.concurrency, seed=args.seed)
  wall = time.time() - t0
  summary = summarize(groups, family.env_class)
  summary["wall_seconds"] = wall
  summary["sim_pool_stats"] = family.pool.stats
  print(json.dumps(summary, indent=2))
  with open(os.path.join(args.out_dir, "summary.json"), "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=2)
  with open(os.path.join(args.out_dir, "trajectories.jsonl"), "w", encoding="utf-8") as f:
    for g in groups:
      for t in g:
        f.write(json.dumps(trajectory_to_json(t)) + "\n")
  with open(os.path.join(args.out_dir, "episodes.jsonl"), "w", encoding="utf-8") as f:
    for g in groups:
      for t in g:
        f.write(json.dumps(t.summary()) + "\n")
  await client.close()
  family.close()


def main() -> None:
  p = argparse.ArgumentParser()
  p.add_argument("--episode_files", required=True)
  p.add_argument("--max_episodes", type=int, default=0)
  p.add_argument("--hf_id", required=True)
  p.add_argument("--server", default="http://127.0.0.1:8300")
  p.add_argument("--sim_python", required=True)
  p.add_argument("--sim_pythonpath", default=None)
  p.add_argument("--sim_workers", type=int, default=16)
  p.add_argument("--group_size", type=int, default=4)
  p.add_argument("--concurrency", type=int, default=32)
  p.add_argument("--response_budget", type=int, default=12288)
  p.add_argument("--max_model_len", type=int, default=16384)
  p.add_argument("--max_tokens_per_turn", type=int, default=4096)
  p.add_argument("--max_turns", type=int, default=16)
  p.add_argument("--think_cap", type=int, default=2048)
  p.add_argument("--answer_tokens", type=int, default=256)
  p.add_argument("--temperature", type=float, default=1.0)
  p.add_argument("--top_p", type=float, default=1.0)
  p.add_argument("--image_px", type=int, default=256)
  p.add_argument("--format_reward", type=float, default=0.0)
  p.add_argument("--progress_weight", type=float, default=0.0)
  p.add_argument("--stall_penalty", type=float, default=0.0)
  p.add_argument("--seed", type=int, default=None)
  p.add_argument("--out_dir", required=True)
  asyncio.run(main_async(p.parse_args()))


if __name__ == "__main__":
  main()
