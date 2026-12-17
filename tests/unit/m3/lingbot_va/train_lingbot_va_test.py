# Copyright 2023–2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Unit tests for LingBot-VA joint video+action training in `loop_diffusers.py`."""

import math
import os

import pytest

pytest.importorskip("diffusers")

# pylint: disable=wrong-import-position
from flax import nnx
import jax
import jax.numpy as jnp
from jax.sharding import Mesh
import numpy as np

from maxtext.m3.configs import config as config_lib
from maxtext.m3.models.diffuser_schedulers.scheduling_flow_match import FlaxFlowMatchScheduler
from maxtext.m3.models.lingbot_va import LingBotVATransformer
from maxtext.m3.models.wan.utils_wan import WAN_MESH_AXES, WanSharding
from maxtext.m3.train import loop_diffusers

# pylint: enable=wrong-import-position

_TINY_CONFIG = {
    "patch_size": [1, 2, 2],
    "num_attention_heads": 4,
    "attention_head_dim": 24,
    "in_channels": 8,
    "out_channels": 8,
    "action_dim": 6,
    "text_dim": 32,
    "freq_dim": 16,
    "ffn_dim": 64,
    "num_layers": 2,
    "cross_attn_norm": True,
    "eps": 1e-6,
    "rope_max_seq_len": 128,
    "pos_embed_seq_len": None,
}
_YML = "src/maxtext/m3/models/lingbot_va/configs/lingbot-va-base.yml"


def _make_mesh():
  """Returns a 1-device mesh matching `WAN_MESH_AXES`."""
  return Mesh(np.array(jax.devices()[:1]).reshape((1, 1, 1, 1)), WAN_MESH_AXES)


def _make_model(seed=0, **overrides):
  """Builds a tiny fp32 `LingBotVATransformer` for CPU training tests."""
  sharding = WanSharding.from_rules(config_lib.initialize(["", _YML], unittest=True).device.logical_axis_rules)
  kwargs = {
      **_TINY_CONFIG,
      "attention": "dot_product",
      "dtype": jnp.float32,
      "weights_dtype": jnp.float32,
      "sharding": sharding,
      "scan_layers": False,
      **overrides,
  }
  return LingBotVATransformer(rngs=nnx.Rngs(seed), **kwargs)


def _make_batch(seed=0):
  """Builds a tiny synthetic `(latents, actions, actions_mask, encoder_hidden_states)` batch."""
  k1, k2, k3 = jax.random.split(jax.random.key(seed), 3)
  b, f, h, w = 2, 4, 4, 4
  act_c, act_h = _TINY_CONFIG["action_dim"], 3
  mask_1d = jnp.array([True, True, True, True, False, False])
  actions_mask = jnp.broadcast_to(mask_1d.reshape(1, act_c, 1, 1, 1), (b, act_c, f, act_h, 1))
  actions = jnp.where(actions_mask, jax.random.normal(k2, (b, act_c, f, act_h, 1), jnp.float32), 0.0)
  return {
      "latents": jax.random.normal(k1, (b, _TINY_CONFIG["in_channels"], f, h, w), jnp.float32),
      "actions": actions,
      "actions_mask": actions_mask,
      "encoder_hidden_states": jax.random.normal(k3, (b, 5, _TINY_CONFIG["text_dim"]), jnp.float32),
  }


def test_forward_train_grads_finite_and_nonzero_for_every_param():
  """Every LingBotVATransformer parameter receives finite, non-zero gradients in joint VA training."""
  mesh = _make_mesh()
  vid_sched, _ = FlaxFlowMatchScheduler.from_config({"shift": 5.0}, dtype=jnp.float32)
  act_sched, _ = FlaxFlowMatchScheduler.from_config({"shift": 1.0}, dtype=jnp.float32)
  with jax.set_mesh(mesh):
    model = _make_model()
    batch = _make_batch()
    (loss, (v_loss, a_loss)), grads = nnx.value_and_grad(loop_diffusers.va_loss_fn, has_aux=True)(
        model, batch, jax.random.key(1), vid_sched, act_sched, chunk_size=2, window_size=4
    )
  assert np.isfinite(float(loss)) and np.isfinite(float(v_loss)) and np.isfinite(float(a_loss))
  zero_params = []
  for path, leaf in nnx.to_flat_state(grads):
    g = np.asarray(leaf[...])
    assert np.all(np.isfinite(g)), f"non-finite grad at {path}"
    if not np.any(g):
      zero_params.append("/".join(map(str, path)))
  assert not zero_params, f"params with all-zero grads: {zero_params}"


@pytest.mark.parametrize("policy", ["FULL", "MATMUL_WITHOUT_BATCH"])
def test_forward_train_remat_matches_no_remat(policy):
  """Rematerialization policies produce identical loss and gradients to unrematted forward_train."""
  mesh = _make_mesh()
  vid_sched, _ = FlaxFlowMatchScheduler.from_config({"shift": 5.0}, dtype=jnp.float32)
  act_sched, _ = FlaxFlowMatchScheduler.from_config({"shift": 1.0}, dtype=jnp.float32)
  with jax.set_mesh(mesh):
    batch = _make_batch()
    (loss_ref, _), grads_ref = nnx.value_and_grad(loop_diffusers.va_loss_fn, has_aux=True)(
        _make_model(remat_policy=None), batch, jax.random.key(2), vid_sched, act_sched, chunk_size=2, window_size=4
    )
    (loss, _), grads = nnx.value_and_grad(loop_diffusers.va_loss_fn, has_aux=True)(
        _make_model(remat_policy=loop_diffusers.remat_policy(policy)),
        batch,
        jax.random.key(2),
        vid_sched,
        act_sched,
        chunk_size=2,
        window_size=4,
    )
  np.testing.assert_allclose(float(loss), float(loss_ref), rtol=1e-5, atol=1e-6)
  for (path, g), (_, g_ref) in zip(nnx.to_flat_state(grads), nnx.to_flat_state(grads_ref)):
    np.testing.assert_allclose(np.asarray(g[...]), np.asarray(g_ref[...]), rtol=1e-4, atol=1e-5, err_msg=str(path))


def test_va_train_step_reduces_loss_on_fixed_batch():
  """Running make_va_train_step on a fixed batch steadily decreases the joint video+action loss."""
  mesh = _make_mesh()
  vid_sched, _ = FlaxFlowMatchScheduler.from_config({"shift": 5.0}, dtype=jnp.float32)
  act_sched, _ = FlaxFlowMatchScheduler.from_config({"shift": 1.0}, dtype=jnp.float32)
  with jax.set_mesh(mesh):
    model = _make_model()
    batch = _make_batch()
    trainer = config_lib.TrainerConfig(learning_rate=1e-2, max_train_steps=15)
    tx, schedule = loop_diffusers.make_optimizer(trainer, config_lib.OptimizerConfig())
    optimizer = nnx.Optimizer(model, tx, wrt=nnx.Param)
    train_step = loop_diffusers.make_va_train_step(
        vid_sched,
        act_sched,
        schedule,
        loop_diffusers.place_state(model, (nnx.Param,), mesh),
        loop_diffusers.place_state(optimizer, (), mesh),
        chunk_size=2,
        window_size=4,
    )
    rng = jax.random.key(7)
    first = float(train_step(model, optimizer, batch, rng)["loss"])
    last = first
    for _ in range(15):
      last = float(train_step(model, optimizer, batch, rng)["loss"])
    assert last < first


def test_train_loop_lingbot_va_synthetic_and_export(tmp_path):
  """End-to-end `loop_diffusers.train_loop` on tiny LingBot-VA with synthetic data + export."""
  output_dir = str(tmp_path / "run_out")
  cfg = config_lib.initialize(
      [
          "",
          _YML,
          "transformer.attention=dot_product",
          "transformer.weights_dtype=float32",
          "transformer.activations_dtype=float32",
          "transformer.scan_layers=false",
          "device.skip_jax_distributed_system=true",
          "device.ici_data_parallelism=1",
          f"device.ici_fsdp_parallelism={len(jax.devices())}",
          "device.ici_context_parallelism=1",
          "device.ici_tensor_parallelism=1",
          "trainer.per_device_batch_size=1",
          "pipeline.height=64",
          "pipeline.width=64",
          "pipeline.num_frames=9",
          "pipeline.frame_chunk_size=2",
          "pipeline.attn_window=4",
          "pipeline.action_per_frame=3",
          "pipeline.used_action_channel_ids=[0,1,2,3]",
          "text_encoder.max_sequence_length=8",
          "trainer.max_train_steps=3",
          "trainer.log_period=1",
          "trainer.learning_rate=1e-3",
          "data.dataset_type=synthetic_repeat",
          f"checkpoint.output_dir={output_dir}",
      ],
      transformer=dict(_TINY_CONFIG),
      autoencoder={"z_dim": _TINY_CONFIG["in_channels"]},
  )
  loss = loop_diffusers.train_loop(cfg)
  assert math.isfinite(loss), f"non-finite loss: {loss}"
  export_dir = os.path.join(output_dir, "export")
  exported_cfg = loop_diffusers.restore_config(export_dir, "transformer")
  assert exported_cfg["num_layers"] == _TINY_CONFIG["num_layers"]
  assert exported_cfg["action_dim"] == _TINY_CONFIG["action_dim"]
  assert exported_cfg["scan_layers"] is False
