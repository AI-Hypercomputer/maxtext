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

"""Renders LIBERO episodes to MP4 from their recorded native actions (runs in the simulator venv).

  /dev/shm/venvs/venv_libero/bin/python -m maxtext.rl_envs.libero.render_episode \
      --records /dev/shm/hengtaoguo/runs/demo2/episodes_step0001.jsonl --out_dir /dev/shm/hengtaoguo/videos/step1 \
      --top 3 --every 2

Each record needs ``env`` (suite, task_id, trial_id) and ``actions`` (the native 7-d actions, as the trainer's
episodes_stepNNNN.jsonl and collect_rollouts' trajectories.jsonl store them). The video shows agentview | wrist at
every ``every``-th native step, with the step index, the task and the final success / progress as a caption.
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np

from maxtext.rl_envs.libero.env import LiberoEnv


def render(record: dict, out_path: str, every: int, fps: int, size: int) -> dict:
  """Replays one episode record into a dual-camera MP4."""
  import imageio  # pylint: disable=import-outside-toplevel
  from PIL import Image, ImageDraw  # pylint: disable=import-outside-toplevel

  env_args = record["env"]
  env = LiberoEnv(**env_args)
  actions = np.asarray(record.get("actions", []), dtype=np.float64).reshape(-1, LiberoEnv.ACTION_DIM)
  caption = (
      f"{LiberoEnv.task_name(env_args)} trial {env_args['trial_id']} | {env.instruction()} | "
      f"success={record.get('success')} progress={record.get('max_progress', 0):.2f}"
  )
  frames = []

  def grab(step: int):
    obs = env.scene.env._get_observations(force_update=True)  # pylint: disable=protected-access
    tiles = []
    for cam in LiberoEnv.CAMERAS:
      rgb = np.ascontiguousarray(obs[LiberoEnv.OBSERVATION_KEY_BY_CAMERA[cam]][::-1, ::-1], dtype=np.uint8)
      tiles.append(Image.fromarray(rgb).resize((size, size)))
    canvas = Image.new("RGB", (size * 2, size + 24), (0, 0, 0))
    canvas.paste(tiles[0], (0, 24))
    canvas.paste(tiles[1], (size, 24))
    ImageDraw.Draw(canvas).text((4, 4), f"step {step:3d}/{len(actions)} | {caption}"[:140], fill=(255, 255, 255))
    frames.append(np.asarray(canvas))

  try:
    env._open_scene()  # pylint: disable=protected-access
    grab(0)
    for i, a in enumerate(actions, start=1):
      env.scene.step(a)
      if i % every == 0 or i == len(actions):
        grab(i)
    for _ in range(fps):  # hold the last frame a second
      frames.append(frames[-1])
  finally:
    env._close_scene()  # pylint: disable=protected-access
  os.makedirs(os.path.dirname(out_path), exist_ok=True)
  imageio.mimwrite(out_path, frames, fps=fps, codec="libx264", quality=7)
  return {"out": out_path, "frames": len(frames), "native_steps": int(len(actions))}


def main() -> None:
  p = argparse.ArgumentParser()
  p.add_argument("--records", required=True, help="jsonl with env + actions per line")
  p.add_argument("--out_dir", required=True)
  p.add_argument("--top", type=int, default=3, help="render the top-k by reward (and the bottom one)")
  p.add_argument("--uids", default="", help="comma-separated uids to render instead")
  p.add_argument("--every", type=int, default=2)
  p.add_argument("--fps", type=int, default=10)
  p.add_argument("--size", type=int, default=256)
  args = p.parse_args()
  records = []
  with open(args.records, encoding="utf-8") as f:
    for line in f:
      r = json.loads(line)
      if "episode" in r and isinstance(r["episode"], dict):  # collect_rollouts' trajectories.jsonl nests the record
        r = {**r["episode"], "reward": r.get("reward", 0.0), "uid": r.get("uid"), "success": r.get("success")}
      if r.get("actions"):
        records.append(r)
  if not records:
    raise SystemExit("no records with actions")
  if args.uids:
    wanted = set(args.uids.split(","))
    chosen = [r for r in records if r.get("uid") in wanted]
  else:
    ranked = sorted(records, key=lambda r: (r.get("reward", 0.0), r.get("max_progress", 0.0)), reverse=True)
    chosen = ranked[: args.top] + ([ranked[-1]] if len(ranked) > args.top else [])
  for r in chosen:
    uid6 = str(r.get("uid", ""))[:6]
    name = (
        f"{r['env']['suite']}_t{r['env']['task_id']}_trial{r['env']['trial_id']}" f"_{uid6}_r{r.get('reward', 0):.3f}.mp4"
    )
    print(render(r, os.path.join(args.out_dir, name), args.every, args.fps, args.size))


if __name__ == "__main__":
  main()
