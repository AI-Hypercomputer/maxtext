# Copyright 2023–2026 Google LLC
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

"""Minimal m3 training loop for diffusion transformers, with the flow-matching loss.

The diffusion counterpart of `loop.py`: the model takes noisy latents, timesteps and text embeddings and predicts
the flow-matching velocity (`FlaxFlowMatchScheduler`, as in MaxDiffusion's `WanTrainer`). The VAE and text encoder
stay frozen and are not run: training reads precomputed `{latents, encoder_hidden_states}` (MaxDiffusion-format
TFRecords, `dataset_type=tfrecord`) or synthetic batches of the real shapes (`synthetic`; `synthetic_repeat`
repeats one batch, an overfitting check).

The loop is model-agnostic except for the transformer kwargs; `config.model_name` selects the model through the
existing diffusion registries:

- `DIFFUSERS_PARAM_MAPPING[model_name].COMPONENTS` names the transformer and VAE classes. The batch shapes come from
  their static `vae_cls.latent_shape(vae_config, ...)` and `transformer_cls.text_embedding_shape(...)`.
- the transformer kwargs come from the Wan pipeline's `_wan_model_kwargs` (TODO: a model-agnostic pipeline hook), so
  training and sampling build the same model; the loop adds `remat_policy` (`m3.infra.remat.remat_policy`, incl.
  `custom` with `trainer.names_which_can_be_saved` / `trainer.names_which_can_be_offloaded`).

The transformer is restored from a converted checkpoint (`checkpoint_directory`, written by
`checkpoint_conversion/to_maxtext_diffusers.py`) as `weights_dtype` master weights, sharded directly onto the mesh,
or randomly initialized from the yml's `transformer_config`. At the end it is exported, with the source checkpoint's
other components (VAE, text encoder, scheduler), under `<output_dir>/export`, so
`sample.py checkpoint.checkpoint_directory=<output_dir>/export` runs on it.

Fields read: `max_train_steps`, `learning_rate`, the `trainer.optimizer` fields (`adam_*`, `warmup_steps_fraction`,
`learning_rate_schedule_steps`, gradient clipping), `per_device_batch_size`, `height` / `width` / `num_frames`,
`max_sequence_length`, `dataset_type` / `train_data_dir`, `log_period`, `seed`, `remat_policy`, the mesh fields
(`ici_*` / `dcn_*_parallelism`, `core.sharding.mesh_from_config`), the model runtime fields (`_wan_model_kwargs`)
and the profiler fields (`enable_profiler`, `skip_first_n_steps_for_profiler`,
`profiler_steps`; the trace is written under `tensorboard_dir`).
`gradient_accumulation_steps > 1` runs micro-steps through `optax.MultiSteps`; batch sizes that do not split over the
mesh are rejected rather than emulated. Each logged step reports model TFLOP/s per chip and MFU
(`trainer.peak_tflops_per_chip`); `trainer.export_after_training=False` skips the final export (perf runs).

Example (Wan 2.1 14B on one TPU v6e-8 host; float32 master weights fit with unscanned layers)::

    python3 -m maxtext.m3.train.loop_diffusers src/maxtext/m3/models/wan/configs/wan2.1-t2v-14b.yml \\
      checkpoint.checkpoint_directory=gs://<bucket>/<converted checkpoint> checkpoint.output_dir=gs://<bucket>/<run> \\
      transformer.weights_dtype=float32 transformer.scan_layers=false trainer.remat_policy=FULL \\
      device.ici_data_parallelism=1 device.ici_fsdp_parallelism=8 device.ici_context_parallelism=1 \\
      pipeline.height=256 pipeline.width=448 pipeline.num_frames=17 trainer.max_train_steps=10
"""

import functools
import math
import os
import statistics
import time
from collections.abc import Callable, Sequence
from typing import Any

from absl import app
from etils import epath
from flax import nnx
from flax.traverse_util import unflatten_dict
import jax
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding
from jax.sharding import PartitionSpec as P
import numpy as np
import optax
import orbax.checkpoint as ocp

from maxtext.checkpoint_conversion.to_maxtext_diffusers import (
    _get_item_from_composite,
    _import_class,
    create_diffusers_checkpoint_manager,
    model_init_config,
    save_diffusers_checkpoint,
)
from maxtext.checkpoint_conversion.utils.param_mapping import DIFFUSERS_PARAM_MAPPING
from maxtext.m3.configs import config as config_lib
from maxtext.m3.core.sharding import mesh_from_config
from maxtext.m3.diffuser_pipelines.pipeline_utils import (
    Profiler,
    _to_int_path,
    merge_component_config,
    profiler_enabled,
)
from maxtext.m3.infra import remat as m3_remat

# TODO: Wan-specific model kwargs; move them behind a pipeline / model hook (e.g. a `DiffusionPipeline.transformer_kwargs`
# classmethod, with `state_shardings` in `pipeline_utils`) when a second model family is trained.
from maxtext.m3.diffuser_pipelines.wan_pipeline import state_shardings
from maxtext.m3.models.diffuser_schedulers.scheduling_flow_match import FlaxFlowMatchScheduler
from maxtext.m3.models.wan.utils_wan import WAN_MESH_AXES, WanSharding
from maxtext.m3.train.lerobot_dataset import lerobot_batches
from maxtext.utils import max_logging

# Mesh axes the batch dimension is split over (the `activation_batch` rule of the diffusion ymls).
_BATCH_AXES = ("data", "fsdp")

# `remat_policy` -> the `jax.checkpoint` policy of each transformer layer (None: no remat), from the shared m3 table
# (case-insensitive). `custom` saves the `checkpoint_name`-tagged tensors in `names_which_can_be_saved` in HBM, offloads
# those in `names_which_can_be_offloaded` to pinned host memory and recomputes the rest (e.g.
# `names_which_can_be_offloaded=["hidden_states","self_attn"]`: each layer's input and the self-attention kernel's
# residuals go to the host, so the backward never re-runs the attention forward).
remat_policy = m3_remat.remat_policy


def train_tflops_per_sample(
    transformer_config: dict,
    latent_shape: tuple,
    text_len: int,
    action_shape: tuple | None = None,
) -> float:
  """Model TFLOPs of one training sample (forward + backward = 3 x forward) of a DiT, full non-causal attention.

  Per token per layer (forward): self-attn QKVO 8D^2, cross-attn Q/O 4D^2, FFN 4DF, self-attn scores+AV 4SD,
  cross-attn scores+AV 4TD (cross-attn K/V on the text tokens is negligible). The count used for Wan 2.1 14B and its
  GPU baseline (b/572019856: 19.57 PFLOP / sample at S = 75,600). For Teacher-Forcing video-action models
  (`action_shape` given), S = 2 * (L_v + L_a) (`[noisy_vid, cond_vid, noisy_act, cond_act]`). Recompute is not counted.
  """
  d = transformer_config["num_attention_heads"] * transformer_config["attention_head_dim"]
  f = transformer_config["ffn_dim"]
  p_t, p_h, p_w = transformer_config.get("patch_size", (1, 2, 2))
  _, _, frames, height, width = latent_shape
  s = (frames // p_t) * (height // p_h) * (width // p_w)
  if action_shape is not None:
    l_a = action_shape[2] * action_shape[3] * action_shape[4]
    s = 2 * (s + l_a)
  per_token_layer = 12 * d * d + 4 * d * f + 4 * s * d + 4 * text_len * d
  return 3 * transformer_config["num_layers"] * per_token_layer * s / 1e12


def make_optimizer(
    trainer: config_lib.TrainerConfig, opt: config_lib.OptimizerConfig, gradient_accumulation_steps: int = 1
) -> tuple[optax.GradientTransformation, optax.Schedule]:
  """AdamW with linear warmup to `learning_rate` then constant (MaxDiffusion's WarmupHold), optional clipping.

  With `gradient_accumulation_steps` k > 1, every train step is a micro-step: `optax.MultiSteps` averages the
  gradients of k micro-steps in float32 and applies the update on every k-th one (the schedule counts updates).
  """
  default_steps = max(trainer.max_train_steps // max(gradient_accumulation_steps, 1), 1)
  schedule_steps = opt.learning_rate_schedule_steps if opt.learning_rate_schedule_steps > 0 else default_steps
  warmup_steps = int(schedule_steps * opt.warmup_steps_fraction)
  schedule = optax.constant_schedule(trainer.learning_rate)
  if warmup_steps > 0:
    warmup = optax.linear_schedule(0.0, trainer.learning_rate, warmup_steps)
    schedule = optax.join_schedules([warmup, schedule], [warmup_steps])
  tx = optax.adamw(schedule, b1=opt.adam_b1, b2=opt.adam_b2, eps=opt.adam_eps, weight_decay=opt.adam_weight_decay)
  if opt.opt_enable_grad_global_norm_clipping:
    tx = optax.chain(optax.clip_by_global_norm(opt.max_grad_norm), tx)
  if opt.opt_enable_grad_clipping:
    tx = optax.chain(optax.clip(opt.max_grad_value), tx)
  if gradient_accumulation_steps > 1:
    tx = optax.MultiSteps(tx, every_k_schedule=gradient_accumulation_steps)
  return tx, schedule


# ==============================================================================
# Data: precomputed latents + text embeddings
# ==============================================================================


@functools.lru_cache(maxsize=8)
def _synthetic_batch_fn(latent_shape: tuple, text_shape: tuple, mesh: Mesh):
  """Jitted random batch of the real shapes, generated on device and sharded along the batch dimension."""

  def body(key: jax.Array) -> dict[str, jax.Array]:
    latent_key, text_key = jax.random.split(key)
    return {
        "latents": jax.random.normal(latent_key, latent_shape, jnp.float32),
        "encoder_hidden_states": jax.random.normal(text_key, text_shape, jnp.float32),
    }

  return jax.jit(body, out_shardings=NamedSharding(mesh, P(_BATCH_AXES)))


@functools.lru_cache(maxsize=8)
def _synthetic_va_batch_fn(
    latent_shape: tuple,
    action_shape: tuple,
    text_shape: tuple,
    used_action_ids: tuple[int, ...],
    mesh: Mesh,
):
  """Jitted random video+action batch of the real shapes, sharded along the batch dimension."""
  action_dim = action_shape[1]
  if used_action_ids:
    mask_1d = jnp.zeros((action_dim,), dtype=jnp.bool_).at[jnp.asarray(used_action_ids)].set(True)
  else:
    mask_1d = jnp.ones((action_dim,), dtype=jnp.bool_)

  def body(key: jax.Array) -> dict[str, jax.Array]:
    latent_key, action_key, text_key = jax.random.split(key, 3)
    actions_mask = jnp.broadcast_to(mask_1d.reshape(1, action_dim, 1, 1, 1), action_shape)
    actions = jnp.where(actions_mask, jax.random.normal(action_key, action_shape, jnp.float32), 0.0)
    return {
        "latents": jax.random.normal(latent_key, latent_shape, jnp.float32),
        "actions": actions,
        "actions_mask": actions_mask,
        "encoder_hidden_states": jax.random.normal(text_key, text_shape, jnp.float32),
    }

  return jax.jit(body, out_shardings=NamedSharding(mesh, P(_BATCH_AXES)))


def tfrecord_batches(data_dir: str, batch_size: int, seed: int):
  """MaxDiffusion-format TFRecords (serialized float32 `latents` / `encoder_hidden_states`), in a seeded order."""
  import tensorflow as tf  # pylint: disable=import-outside-toplevel  # only needed for TFRecord datasets

  tf.config.set_visible_devices([], "GPU")
  files = sorted(tf.io.gfile.glob(os.path.join(data_dir, "*.tfrec*")))
  if not files:
    raise FileNotFoundError(f"No TFRecord files found in {data_dir}")
  features = {
      "latents": tf.io.FixedLenFeature([], tf.string),
      "encoder_hidden_states": tf.io.FixedLenFeature([], tf.string),
  }

  def parse(example):
    parsed = tf.io.parse_single_example(example, features)
    return {k: tf.io.parse_tensor(v, out_type=tf.float32) for k, v in parsed.items()}

  options = tf.data.Options()
  options.deterministic = True
  ds = tf.data.TFRecordDataset(files).with_options(options).map(parse, num_parallel_calls=tf.data.AUTOTUNE)
  ds = ds.shuffle(1024, seed=seed).repeat().batch(batch_size, drop_remainder=True)
  yield from ds.prefetch(tf.data.AUTOTUNE).as_numpy_iterator()


def _lerobot_text_dtype(activations_dtype) -> Any:
  """Returns `ml_dtypes.bfloat16` when activations are bf16 (matches `text_emb.astype(self.dtype)`), else `np.float32`."""
  if activations_dtype is not None and jnp.dtype(activations_dtype) == jnp.bfloat16:
    try:
      import ml_dtypes  # pylint: disable=import-outside-toplevel

      return ml_dtypes.bfloat16
    except ImportError:
      pass
  return np.float32


def make_batch_fn(
    config,
    seed: int,
    mesh: Mesh,
    latent_shape: tuple,
    text_shape: tuple,
    *,
    action_shape: tuple | None = None,
    used_action_ids: tuple[int, ...] = (),
    obs_cam_keys: tuple[str, ...] = (),
    norm_stat=None,
    env_type: str = "",
    text_dtype: Any = np.float32,
) -> Callable[[int], dict]:
  """`step -> batch` of global arrays sharded along the batch dimension, for `config.dataset_type`."""
  key = jax.random.key(seed)
  if config.dataset_type in ("synthetic", "synthetic_repeat"):
    if action_shape is not None:
      fn = _synthetic_va_batch_fn(latent_shape, action_shape, text_shape, used_action_ids, mesh)
    else:
      fn = _synthetic_batch_fn(latent_shape, text_shape, mesh)
    return lambda step: fn(key if config.dataset_type == "synthetic_repeat" else jax.random.fold_in(key, step))

  sharding = NamedSharding(mesh, P(_BATCH_AXES))
  if config.dataset_type == "lerobot":
    if action_shape is None:
      raise ValueError("dataset_type='lerobot' requires a video-action model with action_shape.")
    cfg_prob = float(getattr(config, "cfg_prob", 0.0) or 0.0)
    empty_emb_path = str(getattr(config, "empty_emb_path", "") or "")
    # In multi-host FSDP/DP runs, shard LeRobot episode loading per host so each host materializes only
    # its local batch shard instead of duplicating the full global batch on every process.
    addr_map = sharding.addressable_devices_indices_map(latent_shape)
    local_slices = sorted(
        {(idx[0].start or 0, idx[0].stop or latent_shape[0]) for idx in addr_map.values() if isinstance(idx[0], slice)}
    )
    total_local = sum(stop - start for start, stop in local_slices)
    disjoint = all(local_slices[i][1] <= local_slices[i + 1][0] for i in range(len(local_slices) - 1))
    use_local_shards = (
        jax.process_count() > 1 and disjoint and total_local > 0 and total_local * jax.process_count() == latent_shape[0]
    )
    load_batch_size = total_local if use_local_shards else latent_shape[0]
    load_seed = seed + 10007 * jax.process_index() if use_local_shards else seed
    batches = lerobot_batches(
        config.train_data_dir,
        load_batch_size,
        load_seed,
        obs_cam_keys=obs_cam_keys,
        latent_frames=latent_shape[2],
        text_len=text_shape[1],
        action_dim=action_shape[1],
        action_per_frame=action_shape[3],
        used_action_ids=used_action_ids,
        norm_stat=norm_stat,
        env_type=env_type,
        cfg_prob=cfg_prob,
        empty_emb_path=empty_emb_path,
        text_dtype=text_dtype,
    )
    if use_local_shards:
      return lambda _: jax.tree.map(
          lambda v: jax.make_array_from_process_local_data(sharding, v, global_shape=(latent_shape[0], *v.shape[1:])),
          next(batches),
      )
    if jax.process_count() == 1:
      return lambda _: jax.make_array_from_process_local_data(sharding, next(batches))
  else:
    batches = tfrecord_batches(config.train_data_dir, latent_shape[0], seed)

  def to_global(_):
    # Every process reads the same batch; each device takes its shard (multi-host safe).
    host = next(batches)
    return {k: jax.make_array_from_callback(v.shape, sharding, lambda idx, v=v: v[idx]) for k, v in host.items()}

  return to_global


def make_packed_batch_fn(
    config,
    seed: int,
    mesh: Mesh,
    latent_shape: tuple,
    text_shape: tuple,
    action_shape: tuple,
    *,
    max_clips: int,
    text_len: int,
    patch_size: tuple[int, int, int],
    s_pad: int,
    used_action_ids: tuple[int, ...] = (),
    obs_cam_keys: tuple[str, ...] = (),
    norm_stat=None,
    env_type: str = "",
    chunk_size: int = 2,
    window_size: int = 72,
    randomize_chunk_window: bool = True,
    block_size: int = 512,
    max_sa_active: int = 2048,
    max_sa_partial: int = 2048,
    max_ca_active: int = 512,
    max_ca_partial: int = 256,
    text_dtype: Any = np.float32,
) -> Callable[[int], dict]:
  """`step -> packed batch` of global arrays sharded along axis 0 (`_BATCH_AXES`), for `pack_mode='pack'`."""
  from maxtext.m3.train.packed_va_dataset import lerobot_packed_batches  # pylint: disable=import-outside-toplevel

  if config.dataset_type != "lerobot":
    raise ValueError(f"pack_mode='pack' requires data.dataset_type='lerobot', got {config.dataset_type!r}.")

  sharding = NamedSharding(mesh, P(_BATCH_AXES))
  global_b = latent_shape[0]
  cfg_prob = float(getattr(config, "cfg_prob", 0.0) or 0.0)
  empty_emb_path = str(getattr(config, "empty_emb_path", "") or "")

  addr_map = sharding.addressable_devices_indices_map(latent_shape)
  local_slices = sorted(
      {(idx[0].start or 0, idx[0].stop or global_b) for idx in addr_map.values() if isinstance(idx[0], slice)}
  )
  total_local = sum(stop - start for start, stop in local_slices)
  disjoint = all(local_slices[i][1] <= local_slices[i + 1][0] for i in range(len(local_slices) - 1))
  use_local_shards = (
      jax.process_count() > 1 and disjoint and total_local > 0 and total_local * jax.process_count() == global_b
  )
  load_batch_size = total_local if use_local_shards else global_b
  load_seed = seed + 10007 * jax.process_index() if use_local_shards else seed

  batches = lerobot_packed_batches(
      config.train_data_dir,
      load_batch_size,
      load_seed,
      obs_cam_keys=obs_cam_keys,
      max_frames=latent_shape[2],
      max_clips=max_clips,
      text_len=text_len,
      action_dim=action_shape[1],
      action_per_frame=action_shape[3],
      patch_size=patch_size,
      s_pad=s_pad,
      used_action_ids=used_action_ids,
      norm_stat=norm_stat,
      env_type=env_type,
      cfg_prob=cfg_prob,
      empty_emb_path=empty_emb_path,
      chunk_size=chunk_size,
      window_size=window_size,
      randomize_chunk_window=randomize_chunk_window,
      block_size=block_size,
      max_sa_active=max_sa_active,
      max_sa_partial=max_sa_partial,
      max_ca_active=max_ca_active,
      max_ca_partial=max_ca_partial,
      text_dtype=text_dtype,
      bitpack_partial_masks=(block_size % 8 == 0),
  )

  if use_local_shards:
    return lambda _: jax.tree.map(
        lambda v: jax.make_array_from_process_local_data(sharding, v, global_shape=(global_b, *v.shape[1:])),
        next(batches),
    )
  if jax.process_count() == 1:
    return lambda _: jax.make_array_from_process_local_data(sharding, next(batches))

  return lambda _: jax.tree.map(
      lambda v: jax.make_array_from_callback(v.shape, sharding, lambda idx, v=v: v[idx]), next(batches)
  )


# ==============================================================================
# Loss and train step
# ==============================================================================


def loss_fn(model: nnx.Module, batch: dict, rng: jax.Array, scheduler: FlaxFlowMatchScheduler) -> jax.Array:
  """Weighted flow-matching MSE between the predicted and the target velocity, in float32."""
  t_rng, n_rng, d_rng = jax.random.split(rng, 3)
  latents = batch["latents"]
  timesteps = scheduler.sample_timesteps(t_rng, latents.shape[0])
  noise = jax.random.normal(n_rng, latents.shape, latents.dtype)
  noisy_latents, target, weight = scheduler.apply_flow_match(noise, latents, timesteps)
  pred = model(
      noisy_latents, timesteps, batch["encoder_hidden_states"], deterministic=False, rngs=nnx.Rngs(dropout=d_rng)
  )
  per_sample = jnp.mean(jnp.square(target - pred.astype(jnp.float32)), axis=tuple(range(1, pred.ndim)))
  return jnp.mean(per_sample * weight)


def _flow_match_per_frame(
    scheduler: FlaxFlowMatchScheduler,
    clean: jax.Array,
    rng: jax.Array,
    noisy_cond_prob: float = 0.0,
    clip_id_per_frame: jax.Array | None = None,
    max_clips: int = 1,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
  """Applies per-frame discrete flow-matching noise to `(B, C, F, H, W)`.

  Matches `wan_va/train.py:_add_noise`: samples discrete timestep indices `[0, num_train_timesteps)` into the
  scheduler's training schedule so `sigmas`, `timesteps`, and `linear_timesteps_weights` align exactly, and
  optionally adds low-noise conditioning perturbations (`cond_id in [0.5 * N, N)`) with probability `noisy_cond_prob`.
  When `clip_id_per_frame` is provided (packed sequences), `noisy_cond_prob` is sampled independently per episode.

  Returns `(noisy, cond, target, timesteps, cond_timesteps, weight)`.
  """
  t_rng, n_rng, ct_rng, cn_rng, cp_rng = jax.random.split(rng, 5)
  b, _, f = clean.shape[:3]
  n_steps = int(scheduler.config.num_train_timesteps)
  train_state = scheduler.set_timesteps(scheduler.create_state(), num_inference_steps=n_steps, training=True)

  timestep_ids = jax.random.randint(t_rng, (b, f), 0, n_steps)
  timesteps = train_state.timesteps[timestep_ids]
  sigmas = train_state.sigmas[timestep_ids]
  weight = train_state.linear_timesteps_weights[timestep_ids]

  sigma_5d = sigmas[:, None, :, None, None].astype(clean.dtype)
  noise = jax.random.normal(n_rng, clean.shape, clean.dtype)
  noisy = (1.0 - sigma_5d) * clean + sigma_5d * noise
  target = noise - clean

  if noisy_cond_prob > 0.0:
    min_id = int(0.5 * n_steps)
    cond_ids = jax.random.randint(ct_rng, (b, f), min_id, n_steps)
    if clip_id_per_frame is not None:
      use_noisy_clip = jax.random.uniform(cp_rng, (b, max_clips)) < noisy_cond_prob
      safe_cid = jnp.clip(clip_id_per_frame, 0, max_clips - 1)
      use_noisy = jnp.take_along_axis(use_noisy_clip, safe_cid, axis=1) & (clip_id_per_frame >= 0)
    else:
      use_noisy = (jax.random.uniform(cp_rng, (b,)) < noisy_cond_prob)[:, None]
    cond_timesteps = jnp.where(use_noisy, train_state.timesteps[cond_ids], jnp.zeros_like(timesteps))
    cond_sigmas = jnp.where(use_noisy, train_state.sigmas[cond_ids], jnp.zeros_like(sigmas))
    cond_sigma_5d = cond_sigmas[:, None, :, None, None].astype(clean.dtype)
    cond_noise = jax.random.normal(cn_rng, clean.shape, clean.dtype)
    cond = (1.0 - cond_sigma_5d) * clean + cond_sigma_5d * cond_noise
  else:
    cond_timesteps = jnp.zeros_like(timesteps)
    cond = clean

  return noisy, cond, target, timesteps, cond_timesteps, weight


def va_loss_fn(
    model: nnx.Module,
    batch: dict,
    rng: jax.Array,
    video_scheduler: FlaxFlowMatchScheduler,
    action_scheduler: FlaxFlowMatchScheduler,
    chunk_size: int = 4,
    window_size: int = 30,
    noisy_cond_prob: float = 0.5,
) -> tuple[jax.Array, tuple[jax.Array, jax.Array]]:
  """Joint Teacher-Forcing video+action flow-matching MSE loss (returns `(total_loss, (video_loss, action_loss))`)."""
  vid_rng, act_rng = jax.random.split(rng)
  latents = batch["latents"]
  actions = batch["actions"]
  actions_mask = batch["actions_mask"].astype(jnp.float32)
  latent_mask = batch.get("latent_mask")

  noisy_latents, cond_latents, vid_target, vid_t, vid_cond_t, vid_w = _flow_match_per_frame(
      video_scheduler, latents, vid_rng, noisy_cond_prob=noisy_cond_prob
  )
  noisy_actions, cond_actions, act_target, act_t, act_cond_t, act_w = _flow_match_per_frame(
      action_scheduler, actions, act_rng, noisy_cond_prob=0.0
  )
  noisy_actions = noisy_actions * actions_mask
  act_target = act_target * actions_mask
  cond_actions = cond_actions * actions_mask

  vid_pred, act_pred = model.forward_train(
      noisy_latents,
      cond_latents,
      vid_t,
      vid_cond_t,
      noisy_actions,
      cond_actions,
      act_t,
      act_cond_t,
      batch["encoder_hidden_states"],
      latent_mask=latent_mask,
      chunk_size=chunk_size,
      window_size=window_size,
  )

  vid_mse = jnp.square(vid_target.astype(jnp.float32) - vid_pred.astype(jnp.float32))
  vid_mse = vid_mse * vid_w[:, None, :, None, None]
  if latent_mask is not None:
    frame_valid_v = latent_mask.astype(jnp.float32)
    vid_loss_per_frame = jnp.mean(vid_mse, axis=(1, 3, 4))
    vid_loss = jnp.sum(vid_loss_per_frame * frame_valid_v) / jnp.maximum(jnp.sum(frame_valid_v), 1.0)
  else:
    vid_loss = jnp.mean(vid_mse)

  act_mse = jnp.square(act_target.astype(jnp.float32) - act_pred.astype(jnp.float32))
  act_mse = act_mse * act_w[:, None, :, None, None] * actions_mask
  # Frame-wise masked mean matching `wan_va/train.py`, excluding zero-padded tail frames.
  act_loss_per_frame = jnp.sum(act_mse, axis=(1, 3, 4))
  act_mask_per_frame = jnp.sum(actions_mask, axis=(1, 3, 4))
  if latent_mask is not None:
    frame_valid_a = latent_mask.astype(jnp.float32) * (act_mask_per_frame > 0).astype(jnp.float32)
    act_loss = jnp.sum((act_loss_per_frame / (act_mask_per_frame + 1e-6)) * frame_valid_a) / jnp.maximum(
        jnp.sum(frame_valid_a), 1.0
    )
  else:
    act_loss = jnp.mean(act_loss_per_frame / (act_mask_per_frame + 1e-6))

  return vid_loss + act_loss, (vid_loss, act_loss)


def make_va_train_step(
    video_scheduler: FlaxFlowMatchScheduler,
    action_scheduler: FlaxFlowMatchScheduler,
    schedule: optax.Schedule,
    param_shardings,
    opt_shardings,
    *,
    chunk_size: int = 4,
    window_size: int = 30,
    noisy_cond_prob: float = 0.5,
    grad_accum: int = 1,
):
  """`(model, optimizer, batch, rng) -> metrics` for joint video+action Teacher-Forcing models."""

  @nnx.jit(donate_argnums=(0, 1))
  def train_step(model, optimizer, batch, rng):
    (loss, (video_loss, action_loss)), grads = nnx.value_and_grad(va_loss_fn, has_aux=True)(
        model,
        batch,
        rng,
        video_scheduler,
        action_scheduler,
        chunk_size=chunk_size,
        window_size=window_size,
        noisy_cond_prob=noisy_cond_prob,
    )
    optimizer.update(model, grads)
    nnx.update(model, jax.lax.with_sharding_constraint(nnx.state(model, nnx.Param), param_shardings))
    nnx.update(optimizer, jax.lax.with_sharding_constraint(nnx.state(optimizer), opt_shardings))
    opt_step = jnp.maximum((optimizer.step[...] - 1) // grad_accum, 0)
    return {
        "loss": loss,
        "video_loss": video_loss,
        "action_loss": action_loss,
        "grad_norm": optax.tree.norm(grads),
        "learning_rate": schedule(opt_step),
    }

  return train_step


def va_loss_fn_packed(
    model: nnx.Module,
    batch: dict,
    rng: jax.Array,
    video_scheduler: FlaxFlowMatchScheduler,
    action_scheduler: FlaxFlowMatchScheduler,
    s_pad: int = 0,
    max_clips: int = 40,
    block_size: int = 512,
    noisy_cond_prob: float = 0.5,
) -> tuple[jax.Array, tuple[jax.Array, jax.Array]]:
  """Multi-episode packed Teacher-Forcing flow-matching MSE loss (active frames only)."""
  vid_rng, act_rng = jax.random.split(rng)
  latents = batch["latents"]
  actions = batch["actions"]
  actions_mask = batch["actions_mask"].astype(jnp.float32)
  latent_mask = batch["latent_mask"]
  clip_id_per_frame = batch["clip_id_per_frame"]

  noisy_latents, cond_latents, vid_target, vid_t, vid_cond_t, vid_w = _flow_match_per_frame(
      video_scheduler,
      latents,
      vid_rng,
      noisy_cond_prob=noisy_cond_prob,
      clip_id_per_frame=clip_id_per_frame,
      max_clips=max_clips,
  )
  noisy_actions, cond_actions, act_target, act_t, act_cond_t, act_w = _flow_match_per_frame(
      action_scheduler, actions, act_rng, noisy_cond_prob=0.0
  )
  noisy_actions = noisy_actions * actions_mask
  act_target = act_target * actions_mask
  cond_actions = cond_actions * actions_mask

  vid_pred, act_pred = model.forward_train_packed(
      noisy_latents,
      cond_latents,
      vid_t,
      vid_cond_t,
      noisy_actions,
      cond_actions,
      act_t,
      act_cond_t,
      batch["encoder_hidden_states"],
      batch["video_grid_id"],
      batch["action_grid_id"],
      batch["sa_fwd"],
      batch["sa_dkv"],
      batch["ca_fwd"],
      batch["ca_dkv"],
      s_pad=s_pad,
      block_size=block_size,
  )

  frame_valid_v = latent_mask.astype(jnp.float32)
  vid_mse = jnp.square(vid_target.astype(jnp.float32) - vid_pred.astype(jnp.float32))
  vid_mse = vid_mse * vid_w[:, None, :, None, None]
  vid_loss_per_frame = jnp.mean(vid_mse, axis=(1, 3, 4))
  vid_loss = jnp.sum(vid_loss_per_frame * frame_valid_v) / jnp.maximum(jnp.sum(frame_valid_v), 1.0)

  act_mse = jnp.square(act_target.astype(jnp.float32) - act_pred.astype(jnp.float32))
  act_mse = act_mse * act_w[:, None, :, None, None] * actions_mask
  act_loss_per_frame = jnp.sum(act_mse, axis=(1, 3, 4))
  act_mask_per_frame = jnp.sum(actions_mask, axis=(1, 3, 4))
  frame_valid_a = frame_valid_v * (act_mask_per_frame > 0).astype(jnp.float32)
  act_loss = jnp.sum((act_loss_per_frame / (act_mask_per_frame + 1e-6)) * frame_valid_a) / jnp.maximum(
      jnp.sum(frame_valid_a), 1.0
  )

  return vid_loss + act_loss, (vid_loss, act_loss)


def make_va_packed_train_step(
    video_scheduler: FlaxFlowMatchScheduler,
    action_scheduler: FlaxFlowMatchScheduler,
    schedule: optax.Schedule,
    param_shardings,
    opt_shardings,
    *,
    s_pad: int,
    max_clips: int,
    block_size: int = 512,
    noisy_cond_prob: float = 0.5,
    grad_accum: int = 1,
):
  """`(model, optimizer, batch, rng) -> metrics` for packed multi-episode video+action Teacher-Forcing models."""

  @nnx.jit(donate_argnums=(0, 1))
  def train_step(model, optimizer, batch, rng):
    (loss, (video_loss, action_loss)), grads = nnx.value_and_grad(va_loss_fn_packed, has_aux=True)(
        model,
        batch,
        rng,
        video_scheduler,
        action_scheduler,
        s_pad=s_pad,
        max_clips=max_clips,
        block_size=block_size,
        noisy_cond_prob=noisy_cond_prob,
    )
    optimizer.update(model, grads)
    nnx.update(model, jax.lax.with_sharding_constraint(nnx.state(model, nnx.Param), param_shardings))
    nnx.update(optimizer, jax.lax.with_sharding_constraint(nnx.state(optimizer), opt_shardings))
    opt_step = jnp.maximum((optimizer.step[...] - 1) // grad_accum, 0)
    return {
        "loss": loss,
        "video_loss": video_loss,
        "action_loss": action_loss,
        "grad_norm": optax.tree.norm(grads),
        "learning_rate": schedule(opt_step),
        "active_frames_total": jnp.sum(batch["active_frames"].astype(jnp.float32)),
        "num_clips_total": jnp.sum(batch["num_clips"].astype(jnp.float32)),
        "attn_density": jnp.mean(batch["attn_density"].astype(jnp.float32)),
    }

  return train_step


def make_train_step(
    scheduler: FlaxFlowMatchScheduler,
    schedule: optax.Schedule,
    param_shardings,
    opt_shardings,
    *,
    grad_accum: int = 1,
):
  """`(model, optimizer, batch, rng) -> metrics`, one forward/backward/update; mutates `model` and `optimizer`.

  The updated params / optimizer state are constrained to their input shardings, so the second step sees the same
  input shardings as the first and does not recompile.
  """

  @nnx.jit(donate_argnums=(0, 1))
  def train_step(model, optimizer, batch, rng):
    loss, grads = nnx.value_and_grad(loss_fn)(model, batch, rng, scheduler)
    optimizer.update(model, grads)
    nnx.update(model, jax.lax.with_sharding_constraint(nnx.state(model, nnx.Param), param_shardings))
    nnx.update(optimizer, jax.lax.with_sharding_constraint(nnx.state(optimizer), opt_shardings))
    opt_step = jnp.maximum((optimizer.step[...] - 1) // grad_accum, 0)
    return {"loss": loss, "grad_norm": optax.tree.norm(grads), "learning_rate": schedule(opt_step)}

  return train_step


# ==============================================================================
# Model and checkpoints (the converted `<component>_state` / `<component>_config` layout)
# ==============================================================================


def _latest(checkpoint_dir: str, name: str) -> tuple[ocp.CheckpointManager, int]:
  """A manager for item `name` of a converted checkpoint, and its latest step."""
  manager = create_diffusers_checkpoint_manager(checkpoint_dir, use_async=False, item_names=(name,))
  step = manager.latest_step()
  if step is None:
    raise FileNotFoundError(f"No checkpoint step found in {checkpoint_dir}")
  return manager, step


def restore_config(checkpoint_dir: str, component: str) -> dict | None:
  """The `<component>_config` JSON of a converted checkpoint (no weights read); None if the item is absent."""
  name = f"{component}_config"
  manager, step = _latest(checkpoint_dir, name)
  if not (epath.Path(checkpoint_dir) / str(step) / name).exists():
    return None
  restored = manager.restore(step, args=ocp.args.Composite(**{name: ocp.args.JsonRestore()}))[name]
  return {k: v for k, v in dict(restored).items() if not k.startswith("_")}


def _param_path(path) -> tuple:
  """Checkpoint tree path -> nnx state path (list indices are strings on disk; legacy trees end in `value`)."""
  keys = _to_int_path(tuple(getattr(p, "key", p) for p in path))
  return keys[:-1] if keys and keys[-1] == "value" else keys


def restore_transformer_params(checkpoint_dir: str, abstract_params: nnx.State, param_shardings: nnx.State) -> nnx.State:
  """`transformer_state`, read sharded directly onto the mesh (each host reads only its shards).

  `abstract_params` is the model's abstract `nnx.Param` state (`nnx.eval_shape`): each param is restored in its dtype
  there (e.g. float32 norms / conditioning under bfloat16 `weights_dtype`), with its `NamedSharding` from
  `param_shardings`. The result has `abstract_params`' structure.
  """
  shardings = {
      path: s.get_value() if isinstance(s, nnx.Variable) else s for path, s in nnx.to_flat_state(param_shardings)
  }
  dtypes = {path: var.get_value().dtype for path, var in nnx.to_flat_state(abstract_params)}
  manager, step = _latest(checkpoint_dir, "transformer_state")
  abstract = jax.tree_util.tree_map_with_path(
      lambda path, meta: jax.ShapeDtypeStruct(
          meta.shape, dtypes[_param_path(path)], sharding=shardings[_param_path(path)]
      ),
      _get_item_from_composite(manager.item_metadata(step), "transformer_state"),
  )
  restored = manager.restore(step, args=ocp.args.Composite(transformer_state=ocp.args.StandardRestore(abstract)))
  values = {_param_path(path): v for path, v in jax.tree_util.tree_flatten_with_path(restored["transformer_state"])[0]}
  missing = [path for path in dtypes if path not in values]
  if missing:
    raise KeyError(f"transformer_state in {checkpoint_dir} lacks {len(missing)} model params, e.g. {missing[:3]}")
  return nnx.from_flat_state(
      [(path, var.replace(value=values[path])) for path, var in nnx.to_flat_state(abstract_params)]
  )


def create_model(seed: int, transformer_cls: type, kwargs: dict, mesh: Mesh, checkpoint_dir: str) -> nnx.Module:
  """`transformer_cls(**kwargs)` built directly on its mesh shardings: params restored from `checkpoint_dir` (no
  random init is computed for them), or randomly initialized."""
  graphdef, abstract_params, abstract_rest = nnx.split(
      nnx.eval_shape(lambda: transformer_cls(rngs=nnx.Rngs(0), **kwargs)), nnx.Param, ...
  )
  param_shardings = state_shardings(abstract_params, mesh)

  def init(state_filter, abstract_state: nnx.State) -> nnx.State:
    """The `state_filter` part of a random init, computed on its shardings (XLA drops the unused rest)."""
    # Flat leaves: Variable metadata (e.g. init fns) differs between traces, so whole-state out_shardings mismatch.
    shardings = jax.tree.leaves(state_shardings(abstract_state, mesh), is_leaf=lambda x: isinstance(x, NamedSharding))
    leaves = jax.jit(
        lambda: jax.tree.leaves(nnx.state(transformer_cls(rngs=nnx.Rngs(seed), **kwargs), state_filter)),
        out_shardings=shardings,
    )()
    return jax.tree.unflatten(jax.tree.structure(abstract_state), leaves)

  if checkpoint_dir:
    params = restore_transformer_params(checkpoint_dir, abstract_params, param_shardings)
    max_logging.log(f"Restored transformer params from {checkpoint_dir}")
  else:
    params = init(nnx.Param, abstract_params)
  return nnx.merge(graphdef, params, init(nnx.Not(nnx.Param), abstract_rest))


def place_state(obj, state_filter, mesh: Mesh):
  """Puts `obj`'s state on its mesh shardings (single-device leaves are replicated) and returns them."""
  state = nnx.state(obj, *state_filter)
  replicated = NamedSharding(mesh, P())
  shardings = jax.tree.map(
      lambda x: x.sharding if isinstance(getattr(x, "sharding", None), NamedSharding) else replicated, state
  )
  nnx.update(obj, jax.device_put(state, shardings))
  return shardings


def export_for_inference(
    export_dir: str, model, transformer_config: dict, source_checkpoint_dir: str, model_name: str, weights_dtype
) -> None:
  """Writes the trained transformer in the converted layout `sample.py` reads, plus the source checkpoint's other
  items (VAE, text encoder, scheduler) when there is one.

  Each param is stored in the dtype the source checkpoint stored it in (e.g. norms in float32, the rest in the
  converter's `weights_dtype`), since the inference pipeline expects the checkpoint's dtypes; without a source
  checkpoint, in the converter's dtype for `weights_dtype` (`param_mapping.<model>.param_dtype`).
  `transformer_config` must carry the param layout (`scan_layers`) the export is written in.
  """
  source_step, source_dtypes = None, {}
  if source_checkpoint_dir:
    manager, source_step = _latest(source_checkpoint_dir, "transformer_state")
    metadata = _get_item_from_composite(manager.item_metadata(source_step), "transformer_state")
    source_dtypes = {_param_path(path): meta.dtype for path, meta in jax.tree_util.tree_flatten_with_path(metadata)[0]}
  mapping = DIFFUSERS_PARAM_MAPPING[model_name]

  def stored(path: tuple, value: jax.Array) -> jax.Array:
    dtype = source_dtypes.get(path) or mapping.param_dtype("transformer", "-".join(map(str, path)), weights_dtype)
    return value if dtype is None else value.astype(dtype)

  params = nnx.to_flat_state(nnx.state(model, nnx.Param))
  state = unflatten_dict({tuple(map(str, path)): stored(path, var[...]) for path, var in params})
  save_diffusers_checkpoint(export_dir, {"transformer": state}, {"transformer": transformer_config})
  # Every process has written its shards; process 0 copies the other items (no collective below, so the other
  # processes can return).
  if not source_checkpoint_dir or jax.process_index() != 0:
    return

  def copy_tree(src: epath.Path, dst: epath.Path) -> None:  # explicit walk: `rglob("**")` is rejected on GCS
    dst.mkdir(parents=True, exist_ok=True)
    for entry in src.iterdir():
      if entry.is_dir():
        copy_tree(entry, dst / entry.name)
      else:
        entry.copy(dst / entry.name, overwrite=True)

  # Everything but the trained transformer, e.g. the VAE, text encoder, scheduler and a second expert
  # (`transformer_2_*`).
  for item in (epath.Path(source_checkpoint_dir) / str(source_step)).iterdir():
    if item.is_dir() and item.name not in ("transformer_state", "transformer_config"):
      copy_tree(item, epath.Path(export_dir) / "0" / item.name)


# ==============================================================================
# Training loop
# ==============================================================================


def _log_step(
    step: int,
    metrics: dict,
    last: tuple[int, float],
    samples_per_step: int,
    step_tflops_per_chip: float = 0.0,
    peak_tflops_per_chip: float = 0.0,
    packed_flops_cfg: dict | None = None,
) -> tuple[float, tuple[int, float]]:
  """Blocks until `step` finishes, logs it, and returns its (window-mean) loss and `(step, completion time)`.

  `last` is the previously logged `(step, completion time)`; step time and `metrics["loss"]` are means over the steps
  in between. With `step_tflops_per_chip` (model TFLOPs of one step per chip) the line adds TFLOP/s/chip and MFU
  against `peak_tflops_per_chip`. In packed mode (`packed_flops_cfg` provided), computes exact sparse per-device
  TFLOP/s and MFU from `active_frames_total` and `attn_density` instead of dense O(S^2).
  """
  metrics = {k: float(v) for k, v in jax.device_get(metrics).items()}
  done = time.perf_counter()
  step_time = (done - last[1]) / (step - last[0])
  heap = (jax.local_devices()[0].memory_stats() or {}).get("peak_bytes_in_use", 0) / 2**30
  perf = ""
  if packed_flops_cfg is not None and "active_frames_total" in metrics and "attn_density" in metrics:
    s_pad = packed_flops_cfg["s_pad"]
    active_tok_total = metrics["active_frames_total"] * packed_flops_cfg["tpf"]
    active_tok_per_pack = active_tok_total / max(samples_per_step, 1)
    density = metrics["attn_density"]
    flops_pack = (
        6.0 * packed_flops_cfg["lin_params"] * active_tok_per_pack
        + 12.0 * packed_flops_cfg["n_layers"] * (s_pad**2) * packed_flops_cfg["d_model"] * density
        + 12.0 * packed_flops_cfg["n_layers"] * s_pad * packed_flops_cfg["base_text_len"] * packed_flops_cfg["d_model"]
    )
    tflops_dev = (flops_pack * samples_per_step) / (step_time * packed_flops_cfg["devices"] * 1e12)
    fill_pct = 100.0 * active_tok_total / max(samples_per_step * s_pad, 1)
    if peak_tflops_per_chip:
      perf = (
          f"fill {fill_pct:.1f}%, sparse TFLOP/s/dev {tflops_dev:.1f}, "
          f"sparse MFU {100 * tflops_dev / peak_tflops_per_chip:.2f}%, "
      )
    else:
      perf = f"fill {fill_pct:.1f}%, sparse TFLOP/s/dev {tflops_dev:.1f}, "
  elif step_tflops_per_chip and peak_tflops_per_chip:
    tflops = step_tflops_per_chip / step_time
    perf = f"TFLOP/s/chip {tflops:.1f}, MFU {100 * tflops / peak_tflops_per_chip:.2f}%, "
  extra = ""
  if "video_loss" in metrics and "action_loss" in metrics:
    extra = f" (video {metrics['video_loss']:.5f}, action {metrics['action_loss']:.5f})"
  max_logging.log(
      f"step {step}: mean loss {metrics['loss']:.5f}{extra}, grad_norm {metrics['grad_norm']:.4f}, "
      f"lr {metrics['learning_rate']:.3e}, step_time {step_time:.3f}s, {samples_per_step / step_time:.2f} samples/s, "
      f"{perf}peak heap {heap:.2f} GiB"
  )
  return metrics["loss"], (step, done)


def _physical_chip_count() -> int:
  """Counts physical accelerator chips (grouping multi-core chips such as TPU v7x's 2 TensorCores/chip by coords)."""
  devices = jax.devices()
  coords = {(d.process_index, tuple(d.coords)) for d in devices if hasattr(d, "coords")}
  return len(coords) if coords else len(devices)


def train_loop(config) -> float:
  """Builds (restores or initializes) the transformer, runs `max_train_steps` steps, exports, returns the last loss."""
  output_dir = config.checkpoint.output_dir
  if not output_dir:
    raise ValueError("checkpoint.output_dir is required.")
  if not config.checkpoint.tensorboard_dir:
    config.checkpoint.tensorboard_dir = os.path.join(output_dir, "tensorboard", "")
  grad_accum = max(config.trainer.gradient_accumulation_steps, 1)
  # MFU denominator (dense bf16 peak of one chip; TPU v6e: 918 TFLOP/s) and the final export, from `trainer` in wan.yml.
  peak_tflops_per_chip = float(getattr(config.trainer, "peak_tflops_per_chip", 918.0))
  export_after_training = bool(getattr(config.trainer, "export_after_training", True))

  mesh = mesh_from_config(config.device)
  checkpoint_dir = config.checkpoint.checkpoint_directory or ""
  components = DIFFUSERS_PARAM_MAPPING[config.pipeline.model_name].COMPONENTS
  transformer_cls, vae_cls = _import_class(components["transformer"]), _import_class(components["vae"])
  # The yml's `transformer` / `autoencoder` blocks; a checkpoint's take precedence, as they fix the architecture.
  # Exclude runtime objects so `transformer_config` stays JSON-serializable for export.
  transformer_config = {
      k: v
      for k, v in model_init_config(transformer_cls, config.transformer.model_dump()).items()
      if k not in ("weights_dtype", "dtype", "scan_layers", "precision", "flash_block_sizes")
  }
  vae_config = config.autoencoder.model_dump()
  if checkpoint_dir:
    transformer_config = restore_config(checkpoint_dir, "transformer")
    vae_config = restore_config(checkpoint_dir, "vae") or vae_config  # e.g. an export of a from-scratch run
  elif not transformer_config or not transformer_config.get("num_layers"):
    raise ValueError("Training from scratch needs transformer architecture fields (e.g. `num_layers`) in the config.")
  batch = int(config.trainer.global_batch_size_to_train_on)
  is_va_model = hasattr(transformer_cls, "forward_train")
  pack_mode = str(getattr(config.data, "pack_mode", "crop") or "crop").lower()
  is_packed = is_va_model and pack_mode == "pack"
  env_type = str(getattr(config.pipeline, "env_type", "") or "")
  num_cams = len(getattr(config.pipeline, "obs_cam_keys", ())) or 1
  if env_type == "robotwin_tshape":
    latent_shape = vae_cls.latent_shape(
        vae_config, batch, config.pipeline.num_frames, config.pipeline.height * 3 // 2, config.pipeline.width
    )
  else:
    latent_shape = vae_cls.latent_shape(
        vae_config, batch, config.pipeline.num_frames, config.pipeline.height, config.pipeline.width * num_cams
    )
  base_text_len = int(config.text_encoder.max_sequence_length)
  text_shape = transformer_cls.text_embedding_shape(transformer_config, batch, base_text_len)
  action_shape = None
  used_action_ids: tuple[int, ...] = ()
  pack_cfg: dict[str, int] = {}
  if is_va_model:
    action_dim = int(transformer_config["action_dim"])
    action_per_frame = int(config.pipeline.action_per_frame)
    used_action_ids = tuple(config.pipeline.used_action_channel_ids or ())
    if is_packed:
      pack_seq_len = int(getattr(config.data, "pack_seq_len", 0) or 0)
      if pack_seq_len <= 0:
        raise ValueError(f"pack_mode='pack' requires data.pack_seq_len > 0, got {pack_seq_len}")
      if int(config.trainer.per_device_batch_size) != 1:
        raise ValueError(
            f"pack_mode='pack' requires trainer.per_device_batch_size == 1, got {config.trainer.per_device_batch_size}"
        )
      p_t, p_h, p_w = tuple(transformer_config.get("patch_size", (1, 2, 2)))
      v_spatial = (latent_shape[3] // p_h) * (latent_shape[4] // p_w)
      a_spatial = action_per_frame
      tpf = 2 * (v_spatial + a_spatial)
      max_frames = pack_seq_len // tpf
      if max_frames < 1:
        raise ValueError(f"pack_seq_len={pack_seq_len} is smaller than 1 frame ({tpf} tokens).")
      block_size = int(getattr(config.data, "pack_block_size", 512) or 512)
      s_pad = math.ceil((max_frames * tpf) / block_size) * block_size
      max_clips = int(getattr(config.data, "max_clips_per_pack", 40) or 40)
      latent_shape = (batch, latent_shape[1], max_frames, latent_shape[3], latent_shape[4])
      action_shape = (batch, action_dim, max_frames, action_per_frame, 1)
      text_shape = transformer_cls.text_embedding_shape(transformer_config, batch, max_clips * base_text_len)
      pack_cfg = {
          "pack_seq_len": pack_seq_len,
          "max_frames": max_frames,
          "max_clips": max_clips,
          "base_text_len": base_text_len,
          "s_pad": s_pad,
          "tpf": tpf,
          "block_size": block_size,
          "max_sa_active": int(getattr(config.data, "pack_max_sa_active", 2048) or 2048),
          "max_sa_partial": int(getattr(config.data, "pack_max_sa_partial", 2048) or 2048),
          "max_ca_active": int(getattr(config.data, "pack_max_ca_active", 512) or 512),
          "max_ca_partial": int(getattr(config.data, "pack_max_ca_partial", 256) or 256),
      }
    else:
      action_shape = (batch, action_dim, latent_shape[2], action_per_frame, 1)
  if latent_shape[1] != transformer_config.get("in_channels", latent_shape[1]):
    raise ValueError(
        f"The VAE makes {latent_shape[1]}-channel latents but the transformer takes in_channels="
        f"{transformer_config['in_channels']}; check `autoencoder` / `transformer` config."
    )
  batch_shards = math.prod(mesh.shape[axis] for axis in _BATCH_AXES)
  if batch == 0 or batch % batch_shards:
    raise ValueError(
        f"per_device_batch_size={config.trainer.per_device_batch_size} gives a global batch of {batch}, which does "
        f"not split over the {batch_shards} shards of mesh axes {_BATCH_AXES}."
    )
  kwargs = merge_component_config(transformer_cls, dict(config.transformer), transformer_config)
  kwargs["dtype"] = config.transformer.activations_dtype
  kwargs["sharding"] = WanSharding.from_rules(config.device.logical_axis_rules, WAN_MESH_AXES)
  kwargs["remat_policy"] = remat_policy(
      config.trainer.remat_policy, config.trainer.names_which_can_be_saved, config.trainer.names_which_can_be_offloaded
  )
  max_train_steps = config.trainer.max_train_steps
  log_period = max(config.trainer.log_period, 1)
  tflops_per_sample = train_tflops_per_sample(kwargs, latent_shape, text_shape[1], action_shape=action_shape)
  # Per-chip model TFLOPs of one train step (one micro-step under gradient accumulation).
  step_tflops_per_chip = tflops_per_sample * latent_shape[0] / jax.device_count()
  packed_flops_cfg = None
  if is_packed:
    _nl = int(kwargs["num_layers"])
    _dm = int(kwargs["num_attention_heads"]) * int(kwargs["attention_head_dim"])
    _ffn = int(kwargs["ffn_dim"])
    packed_flops_cfg = {
        "n_layers": _nl,
        "d_model": _dm,
        "lin_params": _nl * (6 * _dm * _dm + 2 * _dm * _ffn),
        "s_pad": pack_cfg["s_pad"],
        "base_text_len": pack_cfg["base_text_len"],
        "tpf": pack_cfg["tpf"],
        "devices": jax.device_count(),
    }

  with jax.set_mesh(mesh):
    model = create_model(config.trainer.seed, transformer_cls, kwargs, mesh, checkpoint_dir)
    tx, schedule = make_optimizer(config.trainer, config.trainer.optimizer, grad_accum)
    optimizer = nnx.Optimizer(model, tx, wrt=nnx.Param)
    num_params = sum(x.size for x in jax.tree.leaves(nnx.state(model, nnx.Param)))
    max_logging.log(
        f"loop_diffusers: {num_params / 1e9:.2f}B params, latents {latent_shape}, text {text_shape}, "
        f"mesh {dict(mesh.shape)}, weights {config.transformer.weights_dtype}, "
        f"activations {config.transformer.activations_dtype}"
    )
    if is_packed:
      max_logging.log(
          f"loop_diffusers: pack_mode=pack (s_pad={pack_cfg['s_pad']}, max_clips={pack_cfg['max_clips']}, "
          f"block_size={pack_cfg['block_size']}), micro-batch {latent_shape[0]}, gradient "
          f"accumulation {grad_accum} (global batch {latent_shape[0] * grad_accum}), {jax.device_count()} devices, "
          f"{jax.process_count()} processes"
      )
    else:
      max_logging.log(
          f"loop_diffusers: {tflops_per_sample:.1f} TFLOP / sample, micro-batch {latent_shape[0]}, gradient "
          f"accumulation {grad_accum} (global batch {latent_shape[0] * grad_accum}), {jax.device_count()} chips, "
          f"{jax.process_count()} processes"
      )

    param_shardings = place_state(model, (nnx.Param,), mesh)
    opt_shardings = place_state(optimizer, (), mesh)
    if is_va_model:
      scheduler, _ = FlaxFlowMatchScheduler.from_config(
          {"shift": config.scheduler.flow_shift, "sigma_min": 0.0, "extra_one_step": True}, dtype=jnp.float32
      )
      action_scheduler, _ = FlaxFlowMatchScheduler.from_config(
          {"shift": config.scheduler.action_flow_shift, "sigma_min": 0.0, "extra_one_step": True}, dtype=jnp.float32
      )
      noisy_cond_prob = float(getattr(config.pipeline, "noisy_cond_prob", 0.5))
      if is_packed:
        train_step = make_va_packed_train_step(
            scheduler,
            action_scheduler,
            schedule,
            param_shardings,
            opt_shardings,
            s_pad=pack_cfg["s_pad"],
            max_clips=pack_cfg["max_clips"],
            block_size=pack_cfg["block_size"],
            noisy_cond_prob=noisy_cond_prob,
            grad_accum=grad_accum,
        )
      else:
        train_step = make_va_train_step(
            scheduler,
            action_scheduler,
            schedule,
            param_shardings,
            opt_shardings,
            chunk_size=int(config.pipeline.frame_chunk_size),
            window_size=int(config.pipeline.attn_window),
            noisy_cond_prob=noisy_cond_prob,
            grad_accum=grad_accum,
        )
    else:
      scheduler, _ = FlaxFlowMatchScheduler.from_config({"shift": config.scheduler.flow_shift}, dtype=jnp.float32)
      train_step = make_train_step(scheduler, schedule, param_shardings, opt_shardings, grad_accum=grad_accum)
    # Walk the model and optimizer graphs once, so `nnx.jit` does not split and merge them on every step.
    step_fn = nnx.cached_partial(train_step, model, optimizer)
    text_dtype = _lerobot_text_dtype(config.transformer.activations_dtype)
    if is_packed:
      batch_fn = make_packed_batch_fn(
          config.data,
          config.trainer.seed,
          mesh,
          latent_shape,
          text_shape,
          action_shape,
          max_clips=pack_cfg["max_clips"],
          text_len=pack_cfg["base_text_len"],
          patch_size=tuple(kwargs.get("patch_size", (1, 2, 2))),
          s_pad=pack_cfg["s_pad"],
          used_action_ids=used_action_ids,
          obs_cam_keys=tuple(getattr(config.pipeline, "obs_cam_keys", ())),
          norm_stat=getattr(config.pipeline, "norm_stat", None),
          env_type=env_type,
          chunk_size=int(config.pipeline.frame_chunk_size),
          window_size=int(config.pipeline.attn_window),
          randomize_chunk_window=bool(getattr(config.pipeline, "randomize_chunk_window", True)),
          block_size=pack_cfg["block_size"],
          max_sa_active=pack_cfg["max_sa_active"],
          max_sa_partial=pack_cfg["max_sa_partial"],
          max_ca_active=pack_cfg["max_ca_active"],
          max_ca_partial=pack_cfg["max_ca_partial"],
          text_dtype=text_dtype,
      )
    else:
      batch_fn = make_batch_fn(
          config.data,
          config.trainer.seed,
          mesh,
          latent_shape,
          text_shape,
          action_shape=action_shape,
          used_action_ids=used_action_ids,
          obs_cam_keys=tuple(getattr(config.pipeline, "obs_cam_keys", ())),
          norm_stat=getattr(config.pipeline, "norm_stat", None),
          env_type=env_type,
          text_dtype=text_dtype,
      )
    rng = jax.random.key(config.trainer.seed)
    # xprof window: skip the first steps (compilation), then trace `profiler_steps` steps.
    first_profiled = min(config.trainer.skip_first_n_steps_for_profiler, max_train_steps - 1)
    last_profiled = min(first_profiled + max(config.trainer.profiler_steps, 1), max_train_steps) - 1
    profiler = Profiler(config) if profiler_enabled(config.trainer) else None
    # Steps are logged one iteration late, as in `loop.py`: reading step N-1's metrics after dispatching step N keeps
    # one step queued. Step time and loss are averaged over the steps since the previous log (the per-step loss is
    # noisy: every step draws new timesteps and noise); step 0's time includes compilation.
    loss, pending, last, loss_sum, metrics, tracing = float("nan"), None, (-1, time.perf_counter()), 0.0, None, False
    bench_opt_step_times: list[float] = []
    bench_packed_active_toks: list[float] = []
    bench_packed_clips: list[float] = []
    bench_packed_densities: list[float] = []
    num_opt_steps = max_train_steps // grad_accum
    bench_warmup_opt = 5 if num_opt_steps > 5 else 1
    last_opt_done: float | None = None
    acc_active_frames = 0.0
    acc_clips = 0.0
    acc_densities: list[float] = []

    def _record_opt_timing(done_step: int, done_ts: float, prev_step: int, prev_ts: float, step_metrics: dict) -> None:
      nonlocal last_opt_done, acc_active_frames, acc_clips
      if is_packed and "active_frames_total" in step_metrics:
        acc_active_frames += float(step_metrics["active_frames_total"])
        acc_clips += float(step_metrics["num_clips_total"])
        acc_densities.append(float(step_metrics["attn_density"]))
      if grad_accum == 1:
        if done_step >= bench_warmup_opt and done_step > prev_step:
          bench_opt_step_times.append((done_ts - prev_ts) / (done_step - prev_step))
          if is_packed and acc_densities:
            bench_packed_active_toks.append(acc_active_frames * pack_cfg["tpf"])
            bench_packed_clips.append(acc_clips)
            bench_packed_densities.append(statistics.mean(acc_densities))
        acc_active_frames = 0.0
        acc_clips = 0.0
        acc_densities.clear()
        return
      if (done_step + 1) % grad_accum != 0:
        return
      opt_idx = (done_step + 1) // grad_accum - 1
      if last_opt_done is not None and opt_idx >= bench_warmup_opt:
        bench_opt_step_times.append(done_ts - last_opt_done)
        if is_packed and acc_densities:
          bench_packed_active_toks.append(acc_active_frames * pack_cfg["tpf"])
          bench_packed_clips.append(acc_clips)
          bench_packed_densities.append(statistics.mean(acc_densities))
      last_opt_done = done_ts
      acc_active_frames = 0.0
      acc_clips = 0.0
      acc_densities.clear()

    try:
      for step in range(max_train_steps):
        if profiler is not None and step == first_profiled:
          jax.block_until_ready(metrics)  # keep the previous step out of the trace
          profiler.start()
          tracing = True
        with jax.profiler.StepTraceAnnotation("train", step_num=step):
          metrics = step_fn(batch_fn(step), jax.random.fold_in(rng, step))
        loss_sum = loss_sum + metrics["loss"]  # on device: does not wait for the step
        if pending is not None:
          prev_s, prev_t = last
          pending_m = jax.device_get(pending[1])
          loss, last = _log_step(
              pending[0],
              pending_m,
              last,
              latent_shape[0],
              step_tflops_per_chip,
              peak_tflops_per_chip,
              packed_flops_cfg=packed_flops_cfg,
          )
          _record_opt_timing(pending[0], last[1], prev_s, prev_t, pending_m)
        pending = None
        if (
            step == 0
            or (step + 1) % log_period == 0
            or (grad_accum > 1 and log_period <= grad_accum and (step + 1) % grad_accum == 0)
            or step + 1 == max_train_steps
        ):
          pending, loss_sum = (step, {**metrics, "loss": loss_sum / (step - last[0])}), 0.0
        if tracing and step == last_profiled:
          jax.block_until_ready(metrics)
          profiler.stop()
          tracing = False
          max_logging.log(
              f"loop_diffusers: profiled steps {first_profiled}..{step} under {config.checkpoint.tensorboard_dir}"
          )
    finally:
      if tracing:  # a step raised inside the profiled window
        profiler.stop()
    if pending is not None:
      prev_s, prev_t = last
      pending_m = jax.device_get(pending[1])
      loss, last = _log_step(
          pending[0],
          pending_m,
          last,
          latent_shape[0],
          step_tflops_per_chip,
          peak_tflops_per_chip,
          packed_flops_cfg=packed_flops_cfg,
      )
      _record_opt_timing(pending[0], last[1], prev_s, prev_t, pending_m)
    if bench_opt_step_times:
      sorted_dt = sorted(bench_opt_step_times)
      mean_dt = statistics.mean(bench_opt_step_times)
      med_dt = statistics.median(bench_opt_step_times)
      p90_dt = sorted_dt[min(len(sorted_dt) - 1, int(math.ceil(0.9 * len(sorted_dt))) - 1)]
      p_t, p_h, p_w = kwargs.get("patch_size", (1, 2, 2))
      global_batch_opt = latent_shape[0] * grad_accum
      devices = jax.device_count()
      phys_chips = _physical_chip_count()
      tc_per_chip = max(1, devices // phys_chips)
      n_layers = int(kwargs["num_layers"])
      d_model = int(kwargs["num_attention_heads"]) * int(kwargs["attention_head_dim"])
      ffn_d = int(kwargs["ffn_dim"])
      lin_params = n_layers * (6 * d_model * d_model + 2 * d_model * ffn_d)

      if is_packed and bench_packed_active_toks:
        s_pad = pack_cfg["s_pad"]
        mean_active_global = statistics.mean(bench_packed_active_toks)
        mean_clips_global = statistics.mean(bench_packed_clips)
        attn_density = statistics.mean(bench_packed_densities)
        aligned_global = float(s_pad * global_batch_opt)
        tok_s_chip = mean_active_global / (mean_dt * phys_chips)
        tok_pad_s_chip = aligned_global / (mean_dt * phys_chips)
        # Match PyTorch `wan_va/train.py:_estimate_step_flops`: per-pack active/padded linear + sparse SA + 512-tok CA.
        mean_active_per_pack = mean_active_global / global_batch_opt
        flops_active_pack = (
            6.0 * lin_params * mean_active_per_pack
            + 12.0 * n_layers * (s_pad**2) * d_model * attn_density
            + 12.0 * n_layers * s_pad * pack_cfg["base_text_len"] * d_model
        )
        flops_pad_pack = (
            6.0 * lin_params * s_pad
            + 12.0 * n_layers * (s_pad**2) * d_model * attn_density
            + 12.0 * n_layers * s_pad * pack_cfg["base_text_len"] * d_model
        )
        tflops_sparse_chip = (flops_active_pack * global_batch_opt) / (mean_dt * phys_chips * 1e12)
        tflops_pad_chip = (flops_pad_pack * global_batch_opt) / (mean_dt * phys_chips * 1e12)
        mfu_sparse_pct = 100.0 * tflops_sparse_chip / (peak_tflops_per_chip * tc_per_chip)
        mfu_pad_pct = 100.0 * tflops_pad_chip / (peak_tflops_per_chip * tc_per_chip)
        fill_pct = 100.0 * mean_active_global / aligned_global
        max_logging.log(
            f"UBENCH_METRICS pack_mode=pack step_time={mean_dt:.6f} step_time_median={med_dt:.6f} "
            f"step_time_p90={p90_dt:.6f} tokens_active_per_second_per_chip={tok_s_chip:.2f} "
            f"tokens_padded_per_second_per_chip={tok_pad_s_chip:.2f} "
            f"tflops_sparse_per_chip={tflops_sparse_chip:.2f} mfu_sparse_pct={mfu_sparse_pct:.2f} "
            f"tflops_padded_per_chip={tflops_pad_chip:.2f} mfu_padded_pct={mfu_pad_pct:.2f} "
            f"attn_density={attn_density:.5f} fill_pct={fill_pct:.2f} "
            f"clips_per_chip={mean_clips_global / phys_chips:.2f} global_batch_size={global_batch_opt} "
            f"grad_accum={grad_accum} seq_len_per_sample={s_pad} "
            f"active_tokens_per_chip={int(round(mean_active_global / phys_chips))} "
            f"physical_chips={phys_chips} measured_steps={len(bench_opt_step_times)}"
        )
      else:
        tok_per_sample = (latent_shape[2] // p_t) * (latent_shape[3] // p_h) * (latent_shape[4] // p_w)
        if action_shape is not None:
          tok_per_sample = 2 * (tok_per_sample + action_shape[2] * action_shape[3] * action_shape[4])
        total_active_tok = tok_per_sample * global_batch_opt
        tok_s_chip = total_active_tok / (mean_dt * phys_chips)
        tflops_dense_chip = (step_tflops_per_chip * grad_accum * tc_per_chip) / mean_dt
        mfu_dense_pct = 100.0 * tflops_dense_chip / (peak_tflops_per_chip * tc_per_chip)
        # Sparse-density FLOPs matching wan_va/train.py (_estimate_step_flops)
        attn_density = 1.0
        if is_va_model:
          from maxtext.m3.models.lingbot_va.transformer_lingbot_va import _build_teacher_forcing_mask_np  # pylint: disable=import-outside-toplevel

          _m = _build_teacher_forcing_mask_np(
              latent_shape,
              action_shape,
              int(config.pipeline.frame_chunk_size),
              int(config.pipeline.attn_window),
              (p_t, p_h, p_w),
          )
          attn_density = float(_m.mean())
        flops_sparse_sample = (
            6.0 * lin_params * tok_per_sample
            + 12.0 * n_layers * (tok_per_sample**2) * d_model * attn_density
            + 12.0 * n_layers * tok_per_sample * text_shape[1] * d_model
        )
        tflops_sparse_chip = (flops_sparse_sample * global_batch_opt) / (mean_dt * phys_chips * 1e12)
        mfu_sparse_pct = 100.0 * tflops_sparse_chip / (peak_tflops_per_chip * tc_per_chip)
        max_logging.log(
            f"UBENCH_METRICS pack_mode=crop step_time={mean_dt:.6f} step_time_median={med_dt:.6f} "
            f"step_time_p90={p90_dt:.6f} tokens_active_per_second_per_chip={tok_s_chip:.2f} "
            f"tflops_dense_per_chip={tflops_dense_chip:.2f} mfu_dense_pct={mfu_dense_pct:.2f} "
            f"tflops_sparse_per_chip={tflops_sparse_chip:.2f} mfu_sparse_pct={mfu_sparse_pct:.2f} "
            f"attn_density={attn_density:.5f} global_batch_size={global_batch_opt} grad_accum={grad_accum} "
            f"seq_len_per_sample={tok_per_sample} active_tokens_per_chip={total_active_tok // phys_chips} "
            f"physical_chips={phys_chips} measured_steps={len(bench_opt_step_times)}"
        )

    if not export_after_training:
      return loss
    export_dir = os.path.join(output_dir, "export")
    # The export records the param layout it is written in, so `sample.py` (or a resumed run) restores it with any
    # `scan_layers` setting; a from-scratch `transformer_config` (the yml's) has none.
    exported_config = {**transformer_config, "scan_layers": kwargs["scan_layers"]}
    export_for_inference(
        export_dir, model, exported_config, checkpoint_dir, config.pipeline.model_name, config.transformer.weights_dtype
    )
    max_logging.log(f"loop_diffusers: exported the trained checkpoint for sample.py to {export_dir}")
    return loss


def main(argv: Sequence[str]) -> None:
  train_loop(config_lib.initialize(argv))


if __name__ == "__main__":
  app.run(main)
