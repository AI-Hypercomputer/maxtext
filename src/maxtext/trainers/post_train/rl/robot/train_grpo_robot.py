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

"""MaxText-native GRPO for robot use (the PEAR recipe): synchronous on-policy loop.

Each step: sample ``prompts_per_step`` episodes x ``group_size`` rollouts from the rollout server (vLLM on its own
chips) through the robot agent loop -> group-relative advantages (zero-variance groups dropped, DAPO-style) ->
token-mean policy-gradient loss over the generated tokens (PPO clip against the sampler's log-probs, no KL, no
critic) -> AdamW update -> hand the weights to the rollout server.

  TPU_VISIBLE_CHIPS=0,1 TPU_CHIPS_PER_PROCESS_BOUNDS=1,2,1 TPU_PROCESS_BOUNDS=1,1,1 \
  python -m maxtext.trainers.post_train.rl.robot.train_grpo_robot src/maxtext/configs/post_train/rl_robot.yml \
      model_name=qwen3-vl-2b load_parameters_path=... tokenizer_path=Qwen/Qwen3-VL-2B-Thinking run_name=demo \
      base_output_directory=/dev/shm/hengtaoguo/runs \
      --episode_files ... --hf_id Qwen/Qwen3-VL-2B-Thinking --server http://127.0.0.1:8300 --sim_python ... [--...]

MaxText ``key=value`` overrides and the ``--`` RL arguments may be mixed; the RL arguments are parsed first.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import sys
import time
from typing import Any, Sequence

from flax import nnx
from flax.nnx import tracers
from flax.linen import partitioning as nn_partitioning
import jax
import jax.numpy as jnp
import numpy as np
import optax

from maxtext.common.common_types import MODEL_MODE_TRAIN
from maxtext.configs import pyconfig
from maxtext.rl_envs.episodes import EpisodeSpec, load_episode_files
from maxtext.rl_envs.family import EnvFamily
from maxtext.trainers.post_train.rl.robot import collect_rollouts as cr
from maxtext.trainers.post_train.rl.robot.agent_loop import AgentLoop, RolloutConfig, Trajectory, collect
from maxtext.trainers.post_train.rl.robot.conversation import Conversation
from maxtext.trainers.post_train.rl.robot.rollout_client import RolloutClient
from maxtext.trainers.post_train.rl.robot.trajectory_batch import collate, featurize
from maxtext.trainers.post_train.rl.robot.weights import save_flat_params
from maxtext.common import checkpointing
from maxtext.utils import max_logging, maxtext_utils, model_creation_utils


def parse_rl_args(argv: Sequence[str]) -> tuple[argparse.Namespace, list[str]]:
  """Parses RL-specific CLI flags and returns remaining MaxText args."""
  p = argparse.ArgumentParser(add_help=False)
  p.add_argument("--episode_files", required=True)
  p.add_argument("--hf_id", required=True)
  p.add_argument("--server", default="http://127.0.0.1:8300")
  p.add_argument("--sim_python", required=True)
  p.add_argument("--sim_pythonpath", default=None)
  p.add_argument("--sim_workers", type=int, default=32)
  p.add_argument(
      "--run_dir", default=None, help="logs, rollouts and weight hand-offs (default: base_output_directory/run_name)"
  )
  # rollout
  p.add_argument("--prompts_per_step", type=int, default=8)
  p.add_argument("--group_size", type=int, default=8)
  p.add_argument("--concurrency", type=int, default=64)
  p.add_argument("--response_budget", type=int, default=12288)
  p.add_argument("--max_model_len", type=int, default=16384)
  p.add_argument("--max_tokens_per_turn", type=int, default=4096)
  p.add_argument("--think_cap", type=int, default=1024)
  p.add_argument("--answer_tokens", type=int, default=256)
  p.add_argument("--max_turns", type=int, default=10)
  p.add_argument("--temperature", type=float, default=1.0)
  p.add_argument("--image_px", type=int, default=256)
  p.add_argument("--format_reward", type=float, default=0.05)
  p.add_argument("--progress_weight", type=float, default=0.5)
  p.add_argument("--stall_penalty", type=float, default=0.1)
  # optimization
  p.add_argument("--steps", type=int, default=50)
  p.add_argument("--micro_batch", type=int, default=2, help="sequences per forward/backward (= global batch of the mesh)")
  p.add_argument("--seq_bucket", type=int, default=1024)
  p.add_argument("--image_bucket", type=int, default=4)
  p.add_argument("--clip_eps", type=float, default=0.2)
  p.add_argument("--adv_norm", choices=["mean", "mean_std"], default="mean_std")
  p.add_argument("--use_rollout_logprobs", type=int, default=1)
  p.add_argument(
      "--train_tokens",
      choices=("all", "answer"),
      default="all",
      help="answer: policy-gradient only on the tokens after </think> (thinking is sampled, not trained)",
  )
  p.add_argument("--grad_clip", type=float, default=1.0)
  p.add_argument("--save_every", type=int, default=10)
  p.add_argument(
      "--ckpt_dir",
      default="",
      help="if set (local or gs://), every save_every steps also write a MaxText params checkpoint to "
      "<ckpt_dir>/step_NNNN/0/items (the load_parameters_path layout); e.g. a GCS bucket for durability",
  )
  p.add_argument(
      "--sync_mode",
      choices=["restart", "inplace"],
      default="restart",
      help="restart: save a MaxText checkpoint and restart the sampler on it (robust); inplace: /update_weights",
  )
  p.add_argument(
      "--ckpt_pointer", default=None, help="file the sampler launcher reads its checkpoint path from (restart mode)"
  )
  p.add_argument("--seed", type=int, default=0)
  p.add_argument("--dry_run_rollouts", default=None, help="train one step from a saved trajectories.jsonl (no server)")
  p.add_argument(
      "--dry_run_fake_rewards", type=int, default=0, help="dry run: random rewards so every group has variance"
  )
  p.add_argument("--dry_run_max_trajectories", type=int, default=0)
  p.add_argument("--dry_run_sync", type=int, default=0, help="dry run: also hand the weights to the rollout server")
  args, rest = p.parse_known_args(argv)
  return args, rest


def save_maxtext_checkpoint(params, path: str) -> float:
  """Writes ``params`` as a MaxText params checkpoint (``<path>/items`` holds ``params/params/...``), the layout
  ``load_parameters_path=<path>/items`` loads; same storage flags as the HF->MaxText converter."""
  t0 = time.time()
  pure = params.to_pure_dict() if hasattr(params, "to_pure_dict") else nnx.to_pure_dict(params)
  checkpointing.save_params_to_path(checkpoint_dir=path, params={"params": pure}, use_ocdbt=False, use_zarr3=False)
  return time.time() - t0


# ---- advantages ---------------------------------------------------------------------------------------------------


def group_advantages(groups: list[list[Trajectory]], norm: str) -> tuple[list[tuple[Trajectory, float]], dict]:
  """Computes within-group GRPO advantages and drops zero-variance groups."""
  kept: list[tuple[Trajectory, float]] = []
  dropped = 0
  for group in groups:
    rewards = np.array([t.reward for t in group], np.float32)
    if len(group) < 2 or float(rewards.std()) < 1e-6:
      dropped += 1
      continue
    adv = rewards - rewards.mean()
    if norm == "mean_std":
      adv = adv / (rewards.std() + 1e-6)
    for t, a in zip(group, adv):
      if t.end_reason is not None and t.end_reason.value != "error" and t.num_generated > 0:
        kept.append((t, float(a)))
  return kept, {"groups": len(groups), "groups_dropped_no_variance": dropped, "trajectories_kept": len(kept)}


# ---- the train step -------------------------------------------------------------------------------------------------


def make_steps(config, mesh, graphdef, tx, clip_eps: float, use_rollout_logprobs: bool):
  """Builds the jitted gradient step (one micro-batch, loss normalized by the step's token count) and the update."""

  def loss_fn(params, rest_state, batch, total_tokens):
    with mesh, nn_partitioning.axis_rules(config.logical_axis_rules):
      model = nnx.merge(graphdef, params, rest_state)
      # JAX AD tracing ignores non-differentiable variables (RngCount ints): they keep the outer trace and
      # mutating them raises TraceContextError. Same workaround as maxtext's SFT trainer.
      for _, v in nnx.iter_graph(model):
        if isinstance(v, nnx.Variable) and hasattr(v, "_trace_state"):
          if not v._trace_state.is_valid():  # pylint: disable=protected-access
            object.__setattr__(v, "_trace_state", tracers.TraceState())  # pylint: disable=protected-access
      logits = model(
          decoder_input_tokens=batch["ids"],
          decoder_positions=batch["positions"],
          decoder_segment_ids=batch["segment_ids"],
          encoder_images=batch["images"],
          enable_dropout=False,
          model_mode=MODEL_MODE_TRAIN,
      )
    logits = logits[:, :-1, :].astype(jnp.float32)
    targets = batch["ids"][:, 1:]
    logp = jax.nn.log_softmax(logits, axis=-1)
    tok_logp = jnp.take_along_axis(logp, targets[..., None], axis=-1)[..., 0]  # (B, S-1)
    mask = batch["loss_mask"][:, 1:]
    adv = batch["advantages"][:, None]
    old = batch["old_logprobs"][:, 1:] if use_rollout_logprobs else jax.lax.stop_gradient(tok_logp)
    ratio = jnp.exp(tok_logp - old)
    pg = -jnp.minimum(ratio * adv, jnp.clip(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv)
    loss = jnp.sum(pg * mask) / total_tokens
    clipped = jnp.sum(((ratio < 1.0 - clip_eps) | (ratio > 1.0 + clip_eps)) * mask)
    aux = {
        "loss_sum": jnp.sum(pg * mask),
        "tokens": jnp.sum(mask),
        "logp_sum": jnp.sum(tok_logp * mask),
        "ratio_dev_sum": jnp.sum(jnp.abs(ratio - 1.0) * mask),
        "clipped": clipped,
    }
    return loss, aux

  @jax.jit
  def grad_step(params, rest_state, batch, total_tokens):
    (_, aux), grads = jax.value_and_grad(loss_fn, has_aux=True)(params, rest_state, batch, total_tokens)
    return grads, aux

  @jax.jit
  def apply_step(params, opt_state, grads):
    gnorm = optax.global_norm(grads)
    updates, opt_state = tx.update(grads, opt_state, params)
    params = optax.apply_updates(params, updates)
    return params, opt_state, gnorm

  @jax.jit
  def add_grads(acc, grads):
    return jax.tree_util.tree_map(jnp.add, acc, grads)

  return grad_step, apply_step, add_grads


# ---- main --------------------------------------------------------------------------------------------------------


def main(argv: Sequence[str]) -> None:
  """Runs the GRPO robotic RL training loop."""
  rl, maxtext_argv = parse_rl_args(argv[1:])
  config = pyconfig.initialize([argv[0]] + list(maxtext_argv))
  run_dir = rl.run_dir or os.path.join(config.base_output_directory, config.run_name)
  os.makedirs(run_dir, exist_ok=True)
  random.seed(rl.seed)

  devices_array = maxtext_utils.create_device_mesh(config)
  mesh = jax.sharding.Mesh(devices_array, config.mesh_axes)
  max_logging.log(f"mesh: {mesh}")

  max_logging.log("Loading MaxText model")
  model = model_creation_utils.from_pretrained(config, mesh=mesh, model_mode=MODEL_MODE_TRAIN)
  graphdef, params, rest_state = nnx.split(model, nnx.Param, ...)
  n_params = sum(int(np.prod(x.shape)) for x in jax.tree_util.tree_leaves(params) if hasattr(x, "shape"))
  max_logging.log(f"params: {n_params / 1e9:.2f}B")

  schedule = maxtext_utils.create_learning_rate_schedule(config)
  tx = optax.chain(
      optax.clip_by_global_norm(rl.grad_clip),
      optax.adamw(
          schedule, b1=config.adam_b1, b2=config.adam_b2, eps=config.adam_eps, weight_decay=config.adam_weight_decay
      ),
  )
  opt_state = jax.jit(tx.init)(params)
  grad_step, apply_step, add_grads = make_steps(config, mesh, graphdef, tx, rl.clip_eps, bool(rl.use_rollout_logprobs))

  conv = Conversation(rl.hf_id, rl.image_px)
  rcfg = RolloutConfig(
      response_budget=rl.response_budget,
      max_model_len=rl.max_model_len,
      max_tokens_per_turn=rl.max_tokens_per_turn,
      think_cap=rl.think_cap,
      answer_tokens=rl.answer_tokens,
      max_turns=rl.max_turns,
      temperature=rl.temperature,
      image_px=rl.image_px,
      format_reward=rl.format_reward,
      progress_weight=rl.progress_weight,
      stall_penalty=rl.stall_penalty,
  )
  specs = load_episode_files(rl.episode_files)
  metrics_path = os.path.join(run_dir, "metrics.jsonl")

  async def run():
    nonlocal params, opt_state
    family = client = loop = None
    if rl.dry_run_rollouts and rl.dry_run_sync:
      client = RolloutClient(rl.server)
      max_logging.log(f"rollout server: {await client.wait_ready()}")
    if not rl.dry_run_rollouts:
      family = EnvFamily(specs[0].family, rl.sim_python, rl.sim_workers, os.path.join(run_dir, "sim"), rl.sim_pythonpath)
      await family.start()
      client = RolloutClient(rl.server)
      max_logging.log(f"rollout server: {await client.wait_ready()}")
      loop = AgentLoop(family, client, conv, rcfg, log_dir=os.path.join(run_dir, "turns"))

    expected_version = 0  # the sampler's weights_version after our last hand-off (0 = the initial checkpoint)
    hand_off = os.path.join(run_dir, "weights", "latest")
    ckpt_pointer = rl.ckpt_pointer or os.path.join(run_dir, "CKPT_POINTER")
    for step in range(1, rl.steps + 1):
      t_step = time.time()
      # ---- the sampler may have restarted (dead engine core): it then serves the initial weights again
      if client is not None and expected_version > 0 and rl.sync_mode == "inplace":
        health = await client.wait_ready()
        if health.get("weights_version", 0) < expected_version:
          max_logging.log("sampler restarted: re-sending the latest weights")
          expected_version = (await client.update_weights(hand_off))["weights_version"]
      # ---- rollouts
      if rl.dry_run_rollouts:
        groups = load_groups(rl.dry_run_rollouts, rl.group_size)
        if rl.dry_run_max_trajectories:
          groups = list(groups)[: max(1, rl.dry_run_max_trajectories // rl.group_size)]
        if rl.dry_run_fake_rewards:
          rng = random.Random(rl.seed)
          for g in groups:
            for t in g:
              t.reward = float(rng.random())
      else:
        batch_specs = random.sample(specs, min(rl.prompts_per_step, len(specs)))
        groups = await collect(loop, batch_specs, rl.group_size, rl.concurrency)
      t_rollout = time.time() - t_step
      summary = cr.summarize(groups, _env_class(specs[0].family))
      kept, adv_stats = group_advantages(groups, rl.adv_norm)
      with open(os.path.join(run_dir, f"episodes_step{step:04d}.jsonl"), "w", encoding="utf-8") as f:
        for g in groups:
          for t in g:
            # the summary plus the native actions: rl_envs.libero.render_episode replays them to video
            f.write(json.dumps({**t.summary(), "actions": t.episode.get("actions", [])}) + "\n")

      # ---- optimization
      t_opt = time.time()
      opt_metrics: dict[str, Any] = {"updated": False}
      if kept:
        examples = [featurize(t, conv, config, a, answer_only=rl.train_tokens == "answer") for t, a in kept]
        examples.sort(key=lambda e: len(e.ids))
        total_tokens = float(sum(float(e.loss_mask.sum()) for e in examples))
        acc = None
        sums = {"loss_sum": 0.0, "tokens": 0.0, "logp_sum": 0.0, "ratio_dev_sum": 0.0, "clipped": 0.0}
        n_micro = 0
        for i in range(0, len(examples), rl.micro_batch):
          chunk = examples[i : i + rl.micro_batch]
          while len(chunk) < rl.micro_batch:  # pad the last micro-batch with a zero-advantage copy
            pad = chunk[-1]
            chunk = chunk + [
                type(pad)(pad.ids, np.zeros_like(pad.loss_mask), pad.old_logprobs, pad.images, pad.grid_thw, 0.0, "pad")
            ]
          batch = collate(chunk, config, rl.seq_bucket, rl.image_bucket)
          batch = {k: jnp.asarray(v) for k, v in batch.items()}
          grads, aux = grad_step(params, rest_state, batch, jnp.float32(max(total_tokens, 1.0)))
          acc = grads if acc is None else add_grads(acc, grads)
          for k in sums:
            sums[k] += float(aux[k])
          n_micro += 1
        params, opt_state, gnorm = apply_step(params, opt_state, acc)
        jax.block_until_ready(params)
        opt_metrics = {
            "updated": True,
            "micro_batches": n_micro,
            "loss": sums["loss_sum"] / max(1.0, sums["tokens"]),
            "trained_tokens": sums["tokens"],
            "mean_logp": sums["logp_sum"] / max(1.0, sums["tokens"]),
            "mean_abs_ratio_dev": sums["ratio_dev_sum"] / max(1.0, sums["tokens"]),
            "clip_frac": sums["clipped"] / max(1.0, sums["tokens"]),
            "grad_norm": float(gnorm),
            "lr": float(schedule(step)),
        }
      t_opt = time.time() - t_opt

      # ---- weights to the sampler
      t_sync = time.time()
      sync: dict[str, Any] = {}
      if opt_metrics["updated"] and client is not None:
        if rl.sync_mode == "inplace":
          stats = save_flat_params(params, hand_off, dtype=np.float32)
          sync = await client.update_weights(hand_off)
          expected_version = sync["weights_version"]
          sync["save"] = stats
        else:
          ckpt_dir = os.path.join(run_dir, "ckpt", f"step_{step:04d}", "0")
          save_seconds = save_maxtext_checkpoint(params, ckpt_dir)
          items = os.path.join(ckpt_dir, "items")
          with open(ckpt_pointer + ".tmp", "w", encoding="utf-8") as f:
            f.write(items)
          os.replace(ckpt_pointer + ".tmp", ckpt_pointer)
          await client.shutdown()
          await asyncio.sleep(20.0)
          health = await client.wait_ready(timeout_s=3600.0)
          for _ in range(60):  # the launcher may still have been tearing the old server down
            if health.get("load_parameters_path") == items:
              break
            await asyncio.sleep(10.0)
            health = await client.wait_ready(timeout_s=3600.0)
          if health.get("load_parameters_path") != items:
            raise RuntimeError(f"sampler restarted on {health.get('load_parameters_path')} instead of {items}")
          sync = {"seconds": round(time.time() - t_sync, 1), "save_seconds": round(save_seconds, 1), "ckpt": items}
          # keep the last two step checkpoints (the sampler loads from the newest; its predecessor is the fallback)
          prev = os.path.join(run_dir, "ckpt", f"step_{step - 2:04d}")
          if step >= 3 and os.path.isdir(prev):
            import shutil  # pylint: disable=import-outside-toplevel

            shutil.rmtree(prev, ignore_errors=True)
      if rl.save_every and step % rl.save_every == 0:
        if (
            not rl.ckpt_dir
        ):  # local fp32 flat milestone only when there is no durable checkpoint dir (8 GB each on /dev/shm)
          save_flat_params(params, os.path.join(run_dir, "weights", f"step_{step:04d}"), dtype=np.float32)
        if rl.ckpt_dir:
          milestone = os.path.join(rl.ckpt_dir, f"step_{step:04d}", "0")
          try:
            secs = save_maxtext_checkpoint(params, milestone)
            max_logging.log(f"milestone checkpoint written to {milestone}/items in {secs:.1f}s")
            sync["milestone_ckpt"] = milestone + "/items"
          except Exception as exc:  # pylint: disable=broad-exception-caught  (durability must not kill the run)
            max_logging.log(f"WARNING: milestone checkpoint to {milestone} failed: {exc!r}")
      t_sync = time.time() - t_sync

      record = {
          "step": step,
          "success_rate": summary["success_rate"],
          "mean_reward": summary["mean_reward"],
          "max_progress_mean": summary.get("max_progress_mean"),
          "end_reasons": summary["end_reasons"],
          "turns_mean": summary["turns_mean"],
          "generated_tokens_mean": summary["generated_tokens_mean"],
          "turn_parsed_rate": summary["turn_parsed_rate"],
          "turn_forced_rate": summary.get("turn_forced_rate"),
          "turn_stalled_rate": summary.get("turn_stalled_rate"),
          **adv_stats,
          **{f"opt/{k}": v for k, v in opt_metrics.items()},
          "sync_seconds": sync.get("seconds"),
          "sync_result": sync.get("result"),
          "t_rollout": round(t_rollout, 1),
          "t_opt": round(t_opt, 1),
          "t_sync": round(t_sync, 1),
          "t_step": round(time.time() - t_step, 1),
      }
      max_logging.log(json.dumps(record))
      with open(metrics_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")
      if rl.dry_run_rollouts:
        break

    if client is not None:
      await client.close()
    if family is not None:
      family.close()

  asyncio.run(run())


def _env_class(family: str):
  from maxtext.rl_envs.family import resolve_env_class  # pylint: disable=import-outside-toplevel

  return resolve_env_class(family)


def load_groups(path: str, group_size: int) -> list[list[Trajectory]]:
  """Rebuilds trajectories from collect_rollouts' trajectories.jsonl (for offline trainer tests)."""
  import base64  # pylint: disable=import-outside-toplevel

  from maxtext.rl_envs.episode import EndReason  # pylint: disable=import-outside-toplevel
  from maxtext.trainers.post_train.rl.robot.agent_loop import Turn  # pylint: disable=import-outside-toplevel

  trajs: list[Trajectory] = []
  with open(path, encoding="utf-8") as f:
    for line in f:
      d = json.loads(line)
      spec = EpisodeSpec(d["spec"]["family"], d["spec"]["data_source"], d["spec"]["env_args"])
      t = Trajectory(spec=spec, uid=d["uid"])
      t.token_ids = d["token_ids"]
      t.response_mask = d["response_mask"]
      t.logprobs = d["logprobs"]
      t.images = [base64.b64decode(b) for b in d["images_b64"]]
      t.image_grid_thw = d["image_grid_thw"]
      t.image_tokens = d.get("image_tokens", [g[0] * g[1] * g[2] // 4 for g in d["image_grid_thw"]])
      t.prompt_len = d["prompt_len"]
      t.turns = [Turn(**{k: v for k, v in turn.items() if k in Turn.__dataclass_fields__}) for turn in d["turns"]]
      t.end_reason = EndReason(d["end_reason"]) if d["end_reason"] else None
      t.reward, t.success, t.episode = d["reward"], d["success"], d["episode"]
      trajs.append(t)
  groups: dict[str, list[Trajectory]] = {}
  for t in trajs:
    groups.setdefault(t.spec.task_key, []).append(t)
  out = []
  for g in groups.values():
    for i in range(0, len(g), group_size):
      out.append(g[i : i + group_size])
  return out


if __name__ == "__main__":
  main(sys.argv)
