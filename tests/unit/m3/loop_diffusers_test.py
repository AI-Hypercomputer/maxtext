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

"""Tests for the m3 diffusion training loop (`loop_diffusers.py`) on a tiny Wan 2.1 transformer."""

import math
import os

import pytest

pytest.importorskip("diffusers")  # maxtext.m3.models.wan needs diffusers (TPU pre-training requirements).

# pylint: disable=wrong-import-position
from absl.testing import absltest
from absl.testing import parameterized
from flax import nnx
from flax.traverse_util import flatten_dict
import jax
import jax.numpy as jnp
from jax.sharding import Mesh
import numpy as np

from maxtext.checkpoint_conversion.to_maxtext_diffusers import model_init_config, restore_diffusers_checkpoint
from maxtext.m3.configs import config as config_lib
from maxtext.m3.core.sharding import mesh_from_config
from maxtext.m3.diffuser_pipelines.pipeline_utils import _to_int_path
from maxtext.m3.infra import remat as m3_remat
from maxtext.m3.models.diffuser_schedulers.scheduling_flow_match import FlaxFlowMatchScheduler
from maxtext.m3.models.wan import WanModel, utils_wan
from maxtext.m3.models.wan.utils_wan import WAN_MESH_AXES, WanSharding
from maxtext.m3.train import loop_diffusers

# pylint: enable=wrong-import-position

# Tiny Wan 2.1 transformer (real 14B: 40 layers, 40 heads x 128, in_channels 16, text_dim 4096).
_CONFIG = {
    "attention_head_dim": 8,
    "cross_attn_norm": True,
    "eps": 1e-6,
    "ffn_dim": 32,
    "freq_dim": 16,
    "in_channels": 4,
    "num_attention_heads": 2,
    "num_layers": 2,
    "out_channels": 4,
    "patch_size": [1, 2, 2],
    "qk_norm": "rms_norm_across_heads",
    "rope_max_seq_len": 64,
    "text_dim": 16,
}
_BATCH, _FRAMES, _HEIGHT, _WIDTH, _TEXT_LEN = 2, 2, 4, 4, 8
_MESH = Mesh(np.array(jax.devices()[:1]).reshape((1, 1, 1, 1)), WAN_MESH_AXES)  # the yml's mesh axes, one device
_SHARDING = WanSharding.from_rules(
    config_lib.initialize(["", utils_wan.WAN21_CONFIG_PATH], unittest=True).device.logical_axis_rules
)


def _make_model(seed=0, **overrides):
  kwargs = {**_CONFIG, "attention": "dot_product", "sharding": _SHARDING, "scan_layers": False, **overrides}
  return WanModel(rngs=nnx.Rngs(seed), **kwargs)


def _make_batch(seed=0):
  k1, k2 = jax.random.split(jax.random.key(seed))
  latents = jax.random.normal(k1, (_BATCH, _CONFIG["in_channels"], _FRAMES, _HEIGHT, _WIDTH), jnp.float32)
  text = jax.random.normal(k2, (_BATCH, _TEXT_LEN, _CONFIG["text_dim"]), jnp.float32)
  return {"latents": latents, "encoder_hidden_states": text}


def _loss_and_grads(model, batch, scheduler, seed=1):
  return nnx.value_and_grad(loop_diffusers.loss_fn)(model, batch, jax.random.key(seed), scheduler)


def _tiny_config(output_dir: str, cli_overrides: dict | None = None):
  """The Wan yml with the tiny transformer, a 4-step synthetic run on the CPU devices (FSDP over all of them)."""
  args = {
      "transformer.attention": "dot_product",
      "transformer.weights_dtype": "float32",
      "transformer.activations_dtype": "float32",
      "transformer.scan_layers": "false",
      "device.skip_jax_distributed_system": "true",
      "device.ici_data_parallelism": "1",
      "device.ici_fsdp_parallelism": str(len(jax.devices())),
      "device.ici_context_parallelism": "1",
      "trainer.per_device_batch_size": "1",
      "pipeline.height": "32",
      "pipeline.width": "32",
      "pipeline.num_frames": "5",
      "text_encoder.max_sequence_length": "8",
      "trainer.max_train_steps": "4",
      "trainer.log_period": "2",
      "trainer.learning_rate": "1e-3",
      "checkpoint.output_dir": output_dir,
  }
  if cli_overrides:
    args.update({k: str(v) for k, v in cli_overrides.items()})
  yml = os.path.join(os.path.dirname(utils_wan.__file__), "configs", "wan2.1-t2v-14b.yml")
  # A VAE with the tiny transformer's latent channels (Wan 2.1 compression: 4x in time, 8x in space).
  return config_lib.initialize(
      ["", yml] + [f"{k}={v}" for k, v in args.items()],
      transformer=dict(_CONFIG),
      autoencoder={"z_dim": _CONFIG["in_channels"]},
  )


class FlowMatchTrainingTest(parameterized.TestCase):
  """The loss and train step on the tiny transformer (one device)."""

  def setUp(self):
    super().setUp()
    # The model's sharding constraints resolve against the mesh in scope (as in WanPipeline).
    self.enter_context(jax.set_mesh(_MESH))
    self.scheduler, _ = FlaxFlowMatchScheduler.from_config({"shift": 5.0})
    self.batch = _make_batch()

  def test_grads_finite_and_nonzero_for_every_param(self):
    loss, grads = _loss_and_grads(_make_model(), self.batch, self.scheduler)
    self.assertTrue(np.isfinite(float(loss)))
    zero = []
    for path, leaf in nnx.to_flat_state(grads):
      g = np.asarray(leaf[...])
      self.assertTrue(np.all(np.isfinite(g)), path)
      if not np.any(g):
        zero.append("/".join(map(str, path)))
    self.assertEmpty(zero, f"params with all-zero grads: {zero}")

  @parameterized.named_parameters(
      ("full", "FULL", ()),
      ("matmul_without_batch", "MATMUL_WITHOUT_BATCH", ()),
      ("custom_saved", "custom", ("hidden_states", "self_attn")),
  )
  def test_remat_matches_no_remat(self, policy, saved):
    loss_ref, grads_ref = _loss_and_grads(_make_model(remat_policy=None), self.batch, self.scheduler)
    loss, grads = _loss_and_grads(
        _make_model(remat_policy=m3_remat.remat_policy(policy, names_which_can_be_saved=saved)),
        self.batch,
        self.scheduler,
    )
    np.testing.assert_allclose(float(loss), float(loss_ref), rtol=1e-6)
    for (path, g), (_, g_ref) in zip(nnx.to_flat_state(grads), nnx.to_flat_state(grads_ref)):
      np.testing.assert_allclose(np.asarray(g[...]), np.asarray(g_ref[...]), rtol=1e-5, atol=1e-6, err_msg=str(path))

  def test_train_tflops_per_sample(self):
    """The model-FLOP count behind the logged MFU (12d^2 + 4dF + 4Sd + 4Td per token per layer, x3 for fwd + bwd)."""
    wan21_14b = {
        "num_attention_heads": 40,
        "attention_head_dim": 128,
        "ffn_dim": 13824,
        "num_layers": 40,
        "patch_size": (1, 2, 2),
    }
    # 720p x 81 frames: latents [B, 16, 21, 90, 160] -> 75,600 tokens; the 19.57 PFLOP / sample of b/572019856.
    tflops = loop_diffusers.train_tflops_per_sample(wan21_14b, (1, 16, 21, 90, 160), 512)
    np.testing.assert_allclose(tflops, 19_570, rtol=1e-3)
    wan22_5b = {
        "num_attention_heads": 24,
        "attention_head_dim": 128,
        "ffn_dim": 14336,
        "num_layers": 30,
        "patch_size": (1, 2, 2),
    }
    # 704 x 1280 x 81 frames: latents [B, 48, 21, 44, 80] -> 18,480 tokens.
    tflops = loop_diffusers.train_tflops_per_sample(wan22_5b, (1, 48, 21, 44, 80), 512)
    np.testing.assert_allclose(tflops, 869.5, rtol=1e-3)

  def test_peak_tflops_per_device(self):
    """An explicit `trainer.peak_tflops_per_device` wins; otherwise the device kind's entry (None when unknown)."""
    self.assertEqual(loop_diffusers.peak_tflops_per_device(123.0), 123.0)
    kind = jax.devices()[0].device_kind
    self.assertEqual(loop_diffusers.peak_tflops_per_device(None), loop_diffusers.PEAK_TFLOPS_PER_DEVICE.get(kind))

  def _ga_train_step(self, model, warmup_steps_fraction):
    """A GA-2 train step over 4 optimizer updates, and its optimizer."""
    trainer = config_lib.TrainerConfig(learning_rate=1e-2, max_train_steps=4, gradient_accumulation_steps=2)
    opt = config_lib.OptimizerConfig(warmup_steps_fraction=warmup_steps_fraction)
    tx, schedule = loop_diffusers.make_optimizer(trainer, opt)
    optimizer = nnx.Optimizer(model, tx, wrt=nnx.Param)
    train_step = loop_diffusers.make_train_step(
        self.scheduler,
        schedule,
        loop_diffusers.place_state(model, (nnx.Param,), _MESH),
        loop_diffusers.place_state(optimizer, (), _MESH),
        trainer.gradient_accumulation_steps,
    )
    return train_step, optimizer

  def test_gradient_accumulation_updates_every_k_steps(self):
    model = _make_model()
    train_step, optimizer = self._ga_train_step(model, warmup_steps_fraction=0.0)

    def params():
      return [np.asarray(v[...]) for _, v in nnx.to_flat_state(nnx.state(model, nnx.Param))]

    before = params()
    train_step(model, optimizer, self.batch, jax.random.key(1))  # micro-step 1 of 2: gradients accumulated only
    for p, p0 in zip(params(), before):
      np.testing.assert_array_equal(p, p0)
    train_step(model, optimizer, self.batch, jax.random.key(2))  # micro-step 2: the averaged update is applied
    self.assertTrue(any(np.any(p != p0) for p, p0 in zip(params(), before)))

  def test_logged_learning_rate_counts_updates(self):
    """The schedule counts optimizer updates: 4 updates with 50 % warmup give lr 0 for update 0, lr / 2 for update 1."""
    model = _make_model()
    train_step, optimizer = self._ga_train_step(model, warmup_steps_fraction=0.5)
    lrs = [float(train_step(model, optimizer, self.batch, jax.random.key(k))["learning_rate"]) for k in range(4)]
    # Each micro-step logs the learning rate of the update it contributes to.
    np.testing.assert_allclose(lrs, [0.0, 0.0, 5e-3, 5e-3])

  def test_dropout_is_stochastic(self):
    model = _make_model(dropout=0.5)
    rng = jax.random.key(3)
    first = loop_diffusers.loss_fn(model, self.batch, rng, self.scheduler)
    second = loop_diffusers.loss_fn(model, self.batch, jax.random.key(4), self.scheduler)
    self.assertNotEqual(float(first), float(second))

  def test_train_step_reduces_loss_on_fixed_batch(self):
    model = _make_model()
    trainer = config_lib.TrainerConfig(learning_rate=1e-2, max_train_steps=20)
    tx, schedule = loop_diffusers.make_optimizer(trainer, config_lib.OptimizerConfig())
    optimizer = nnx.Optimizer(model, tx, wrt=nnx.Param)
    train_step = loop_diffusers.make_train_step(
        self.scheduler,
        schedule,
        loop_diffusers.place_state(model, (nnx.Param,), _MESH),
        loop_diffusers.place_state(optimizer, (), _MESH),
        1,
    )
    rng = jax.random.key(7)
    first = float(train_step(model, optimizer, self.batch, rng)["loss"])
    for _ in range(20):
      last = float(train_step(model, optimizer, self.batch, rng)["loss"])
    self.assertLess(last, first)

  def test_optimizer_warmup_then_constant(self):
    trainer = config_lib.TrainerConfig(learning_rate=1e-3, max_train_steps=100)
    # Default warmup_steps_fraction 0.1: 10 warmup steps.
    _, schedule = loop_diffusers.make_optimizer(trainer, config_lib.OptimizerConfig())
    self.assertEqual(float(schedule(0)), 0.0)
    np.testing.assert_allclose(float(schedule(5)), 5e-4)
    np.testing.assert_allclose(float(schedule(50)), 1e-3)


class ConfigOverridesTest(absltest.TestCase):
  """Dotted command-line overrides reach the nested typed fields; bad values fail fast."""

  def test_overrides_are_typed(self):
    config = _tiny_config(
        "/tmp/unused",
        {
            "trainer.optimizer.adam_b1": 0.5,
            "trainer.optimizer.warmup_steps_fraction": 0.0,
            "data.dataset_type": "synthetic_repeat",
        },
    )
    self.assertEqual(
        (config.trainer.optimizer.adam_b1, config.trainer.optimizer.warmup_steps_fraction, config.data.dataset_type),
        (0.5, 0.0, "synthetic_repeat"),
    )
    self.assertEqual(config.transformer.num_layers, _CONFIG["num_layers"])
    self.assertEqual((config.trainer.learning_rate, config.trainer.max_train_steps), (1e-3, 4))
    config.trainer.optimizer.adam_b2 = 0.95
    self.assertEqual(config.trainer.optimizer.adam_b2, 0.95)
    with self.assertRaises(AttributeError):
      _ = config.adam_b2

  def test_rejects_unknown_dataset_type(self):
    with self.assertRaisesRegex(ValueError, "dataset_type"):
      _tiny_config("/tmp/unused", {"data.dataset_type": "parquet"})


class TrainLoopTest(absltest.TestCase):
  """Runs `train_loop` end to end on the tiny transformer over the CPU devices."""

  def setUp(self):
    super().setUp()
    self.output_dir = self.create_tempdir().full_path

  def test_from_scratch_then_from_its_export(self):
    """From scratch: finite loss and an export; then restoring that export continues from the trained params."""
    scratch = _tiny_config(self.output_dir)
    loss = loop_diffusers.train_loop(scratch)
    self.assertTrue(math.isfinite(loss), f"loss={loss}")
    export_dir = os.path.join(self.output_dir, "export")
    exported_config = loop_diffusers.restore_config(export_dir, "transformer")
    self.assertEqual(exported_config["num_layers"], _CONFIG["num_layers"])
    self.assertFalse(exported_config["scan_layers"])  # the layout it was trained (and written) in
    # Only the architecture (+ the param layout): runtime fields such as `attention` come from the reloading yml / CLI.
    self.assertEmpty((loop_diffusers.RUNTIME_TRANSFORMER_KEYS - {"scan_layers"}) & exported_config.keys())

    resumed_dir = self.create_tempdir().full_path
    resumed = _tiny_config(resumed_dir, {"checkpoint.checkpoint_directory": export_dir, "trainer.max_train_steps": 1})
    mesh = mesh_from_config(resumed.device)
    kwargs = model_init_config(WanModel, {**dict(resumed.transformer), **_CONFIG})
    kwargs["dtype"] = resumed.transformer.activations_dtype
    kwargs["sharding"] = WanSharding.from_rules(resumed.device.logical_axis_rules, WAN_MESH_AXES)
    with jax.set_mesh(mesh):
      model = loop_diffusers.create_model(resumed.trainer.seed, WanModel, kwargs, mesh, export_dir)
    # The restored params equal the exported ones, read back by the converter's (independent, replicated) reader.
    exported = flatten_dict(restore_diffusers_checkpoint(export_dir)["transformer_state"])
    exported = {_to_int_path(path[:-1] if path[-1] == "value" else path): v for path, v in exported.items()}
    for path, var in nnx.to_flat_state(nnx.state(model, nnx.Param)):
      np.testing.assert_array_equal(np.asarray(var[...]), np.asarray(exported[path]), err_msg=str(path))

    # bfloat16 weights: each param is restored in the model's own dtype (float32 norms / conditioning), as from scratch.
    bf16 = _tiny_config(
        resumed_dir, {"checkpoint.checkpoint_directory": export_dir, "transformer.weights_dtype": "bfloat16"}
    )
    kwargs = model_init_config(WanModel, {**dict(bf16.transformer), **_CONFIG})
    kwargs["dtype"] = bf16.transformer.activations_dtype
    kwargs["sharding"] = WanSharding.from_rules(bf16.device.logical_axis_rules, WAN_MESH_AXES)
    with jax.set_mesh(mesh):
      restored = loop_diffusers.create_model(bf16.trainer.seed, WanModel, kwargs, mesh, export_dir)
      initialized = loop_diffusers.create_model(bf16.trainer.seed, WanModel, kwargs, mesh, "")
    dtypes = {path: var[...].dtype for path, var in nnx.to_flat_state(nnx.state(restored, nnx.Param))}
    self.assertEqual(dtypes, {path: var[...].dtype for path, var in nnx.to_flat_state(nnx.state(initialized, nnx.Param))})
    self.assertEqual(set(dtypes.values()), {np.dtype(jnp.bfloat16), np.dtype(np.float32)})

    # Training in bfloat16 from that export, with the yml's `scan_layers=true` (the export's unscanned layout wins),
    # still stores every param in the source export's dtype (float32 here).
    resumed_bf16 = _tiny_config(
        resumed_dir,
        {
            "checkpoint.checkpoint_directory": export_dir,
            "trainer.max_train_steps": 1,
            "transformer.weights_dtype": "bfloat16",
            "transformer.scan_layers": "true",
        },
    )
    self.assertTrue(math.isfinite(loop_diffusers.train_loop(resumed_bf16)))
    re_exported = flatten_dict(restore_diffusers_checkpoint(os.path.join(resumed_dir, "export"))["transformer_state"])
    self.assertEqual({v.dtype for v in re_exported.values()}, {np.dtype(np.float32)})

  def test_synthetic_repeat_overfits(self):
    """One repeated batch: the loss drops (the convergence smoke test of the real run, at tiny scale)."""
    config = _tiny_config(
        self.output_dir,
        {"data.dataset_type": "synthetic_repeat", "trainer.max_train_steps": 30, "trainer.log_period": 30},
    )
    first = _tiny_config(
        self.create_tempdir().full_path,
        {"data.dataset_type": "synthetic_repeat", "trainer.max_train_steps": 1},
    )
    self.assertLess(loop_diffusers.train_loop(config), loop_diffusers.train_loop(first))

  def test_gradient_accumulation_steps_count_updates(self):
    """`max_train_steps` counts optimizer updates: 1 step with GA 2 runs 2 micro-steps and applies one update."""
    config = _tiny_config(self.output_dir, {"trainer.gradient_accumulation_steps": 2, "trainer.max_train_steps": 1})
    self.assertTrue(math.isfinite(loop_diffusers.train_loop(config)))
    trained = flatten_dict(restore_diffusers_checkpoint(os.path.join(self.output_dir, "export"))["transformer_state"])
    trained = {_to_int_path(path[:-1] if path[-1] == "value" else path): v for path, v in trained.items()}
    kwargs = model_init_config(WanModel, {**dict(config.transformer), **_CONFIG})
    kwargs["dtype"] = config.transformer.activations_dtype
    kwargs["sharding"] = WanSharding.from_rules(config.device.logical_axis_rules, WAN_MESH_AXES)
    mesh = mesh_from_config(config.device)
    with jax.set_mesh(mesh):
      initial = loop_diffusers.create_model(config.trainer.seed, WanModel, kwargs, mesh, "")
    changed = [
        not np.array_equal(np.asarray(var[...]), np.asarray(trained[path]))
        for path, var in nnx.to_flat_state(nnx.state(initial, nnx.Param))
    ]
    self.assertTrue(any(changed))

  def test_no_export(self):
    """`checkpoint.export_after_training=False` skips the export."""
    config = _tiny_config(self.output_dir, {"checkpoint.export_after_training": "false", "trainer.max_train_steps": 1})
    self.assertTrue(math.isfinite(loop_diffusers.train_loop(config)))
    self.assertFalse(os.path.exists(os.path.join(self.output_dir, "export")))


if __name__ == "__main__":
  absltest.main()
