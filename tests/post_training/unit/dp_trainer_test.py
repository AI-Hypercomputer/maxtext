# Copyright 2026 Google LLC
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

"""Tests that Tunix's train() loop runs the DP-SFT step on every update and fails closed otherwise."""

import functools
import os
import shutil
import sys
from unittest import mock

if "xla_force_host_platform_device_count" not in os.environ.get("XLA_FLAGS", ""):
  os.environ["XLA_FLAGS"] = (os.environ.get("XLA_FLAGS", "") + " --xla_force_host_platform_device_count=4").strip()

from absl.testing import absltest
from absl.testing import parameterized
from flax import nnx
from flax.core.spmd import logical_axis_rules
import jax
import jax.numpy as jnp
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec as P
from maxtext.configs import pyconfig
from maxtext.trainers.post_train.sft import dp_sft
from maxtext.trainers.post_train.sft import dp_trainer
from maxtext.trainers.post_train.sft import hooks
from maxtext.utils import lora_utils
from maxtext.utils import model_creation_utils
from tests.utils.test_helpers import get_test_config_path
import numpy as np
import optax
from orbax import checkpoint as ocp
import pytest
from tunix.sft import peft_trainer

pytestmark = [pytest.mark.post_training]

_STEPS = 4
_PADDED_ROWS = 4
# Real (non-padding) rows of the Poisson draw at each step; step 2 is an empty draw.
_REAL_ROWS = (3, 1, 0, 2)


def _init_config(**overrides) -> pyconfig.HyperParameters:
  """Tiny 4-device (data=2, fsdp=2) DP-SFT config."""
  merged = {
      "run_name": "dp_trainer_unit_test",
      "enable_checkpointing": False,
      "base_num_decoder_layers": 1,
      "base_emb_dim": 32,
      "base_mlp_dim": 64,
      "base_num_query_heads": 2,
      "base_num_kv_heads": 2,
      "head_dim": 16,
      "vocab_size": 64,
      "max_target_length": 8,
      "max_prefill_predict_length": 4,
      "dtype": "float32",
      "weight_dtype": "float32",
      "scan_layers": False,
      "per_device_batch_size": 1.0,
      "skip_jax_distributed_system": True,
      "hardware": "cpu" if jax.default_backend() == "cpu" else jax.default_backend(),
      "ici_data_parallelism": 2,
      "ici_fsdp_parallelism": 2,
      "steps": _STEPS,
      "dataset_type": "synthetic",
      "dp_epsilon": 8.0,
      "dp_num_bands": 1,
      "dp_expected_batch_size": 2,
      "lora": {"enable_lora": True, "lora_rank": 4, "lora_alpha": 8.0, "lora_module_path": ".*mlp/wi_.*"},
      **overrides,
  }
  return pyconfig.initialize([sys.argv[0], get_test_config_path("post_train/sft_dp.yml")], **merged)


class _FakePoissonSampler:
  """Stands in for `hooks.SFTDataHooks.dp_sampler`: one fixed-shape padded batch per step."""

  def __init__(self, config: pyconfig.HyperParameters, mesh: jax.sharding.Mesh):
    self._config = config
    # Every leaf, 2-D features and the 1-D mask alike, has its examples split over "data".
    self._sharding = NamedSharding(mesh, P("data"))
    self._step = 0
    self.last_step = None
    self.secret_key = None

  def set_secret_key(self, key: np.ndarray) -> None:
    if self.secret_key is not None:
      raise ValueError("The sampler key is already set.")
    self.secret_key = key

  def get_state(self) -> dict[str, int | str]:
    return {"step": self._step, "schedule_check": "fake"}

  def set_state(self, state: dict[str, int | str]) -> None:
    self._step = state["step"]

  def __iter__(self):
    return self

  def __next__(self) -> dict[str, jax.Array]:
    if self._step >= len(_REAL_ROWS):
      raise StopIteration
    rows, seq_len = _REAL_ROWS[self._step], self._config.max_target_length
    rng = np.random.default_rng(self._step)
    segmentation = np.ones((rows, seq_len), dtype=np.int32)
    padded = dp_sft.pad_dp_batch_to_multiple(
        {
            "inputs": rng.integers(1, self._config.vocab_size, size=(rows, seq_len), dtype=np.int32),
            "inputs_position": np.broadcast_to(np.arange(seq_len, dtype=np.int32), (rows, seq_len)).copy(),
            "inputs_segmentation": segmentation,
            "targets": rng.integers(1, self._config.vocab_size, size=(rows, seq_len), dtype=np.int32),
            "targets_position": np.broadcast_to(np.arange(seq_len, dtype=np.int32), (rows, seq_len)).copy(),
            "targets_segmentation": segmentation,
        },
        multiple=_PADDED_ROWS,
    )
    self.last_step = self._step
    self._step += 1
    return {k: jax.device_put(v, self._sharding) for k, v in padded.items()}


def _build(config: pyconfig.HyperParameters, **plan_overrides):
  """Model (FSDP-sharded base weights, as in train_sft) and DP plan.

  Args:
    config: The DP-SFT config.
    **plan_overrides: Passed to ``dp_sft.build_dp_sft_execution_plan``, e.g. a fixed strategy and noise multiplier that
      skip the (slow, multi-band) calibration. Without them, the plan comes from ``dp_trainer.build_dp_plan``.

  Returns:
    The model, its mesh, the plan and the calibration.
  """
  model, mesh = model_creation_utils.from_pretrained(config)
  with jax.set_mesh(mesh), logical_axis_rules(config.logical_axis_rules):
    model = lora_utils.apply_lora_to_model(model, mesh, config)
    if not plan_overrides:
      dp_plan, calibration = dp_trainer.build_dp_plan(config, model, mesh)
    else:
      param_specs = jax.tree.map(lambda x: x.sharding.spec, nnx.as_pure(nnx.state(model, nnx.LoRAParam)))
      dp_plan, calibration = dp_sft.build_dp_sft_execution_plan(
          config, batch_axis_name="data", param_specs=param_specs, mesh=mesh, **plan_overrides
      )
  return model, mesh, dp_plan, calibration


def _tunix_config(config: pyconfig.HyperParameters, **overrides) -> peft_trainer.TrainingConfig:
  return peft_trainer.TrainingConfig(**{"eval_every_n_steps": 1000, "max_steps": config.steps, **overrides})


def _no_extra_args() -> optax.GradientTransformationExtraArgs:
  """A base-optimizer transform that, like an inner optimizer of skip_step_on_spikes, takes no extra arguments."""

  def update_fn(updates, state, params=None):
    del params
    return updates, state

  return optax.GradientTransformationExtraArgs(lambda params: optax.EmptyState(), update_fn)


def _make_trainer(config, model, mesh, dp_plan, calibration, sampler, **tunix_overrides):
  optimizer = optax.chain(_no_extra_args(), optax.adamw(1e-2))
  with jax.set_mesh(mesh), logical_axis_rules(config.logical_axis_rules):
    return dp_trainer.MaxTextDPPeftTrainer(
        model, optimizer, _tunix_config(config, **tunix_overrides), config, dp_plan, calibration, sampler
    )


def _train_with_checkpoints(
    config, checkpoint_dir: str, preempt_at_step: int | None = None, *, async_saves: bool = False, **plan_overrides
):
  """Trains on the DP data hooks, saving every 2 steps; stops before step ``preempt_at_step`` like a preemption."""
  model, mesh, dp_plan, calibration = _build(config, **plan_overrides)
  data_hooks = hooks.SFTDataHooks(config, mesh, None, dp_plan=dp_plan, dp_calibration=calibration)
  options = ocp.CheckpointManagerOptions(save_interval_steps=2, enable_async_checkpointing=async_saves)
  trainer = _make_trainer(
      config,
      model,
      mesh,
      dp_plan,
      calibration,
      data_hooks.dp_sampler,
      checkpoint_root_directory=checkpoint_dir,
      checkpointing_options=options,
  )
  trainer.with_data_hooks(data_hooks)
  load_next_train_batch = data_hooks.load_next_train_batch

  def _load_or_preempt(train_ctx):
    if train_ctx.train_steps == preempt_at_step:
      # The preemption comes after the last save is durable.
      train_ctx.checkpoint_manager.wait()
      raise RuntimeError("preempted")
    return load_next_train_batch(train_ctx)

  with jax.set_mesh(mesh), logical_axis_rules(config.logical_axis_rules):
    with mock.patch.object(data_hooks, "load_next_train_batch", side_effect=_load_or_preempt):
      trainer.train(data_hooks.train_data_iterator, data_hooks.eval_data_iterator)
  return trainer


def _lora_params(model: nnx.Module) -> list[np.ndarray]:
  return [np.asarray(v.get_value()) for _, v in nnx.to_flat_state(nnx.state(model, nnx.LoRAParam))]


def _lora_b(model: nnx.Module) -> list[np.ndarray]:
  return [
      np.asarray(v.get_value())
      for path, v in nnx.to_flat_state(nnx.state(model, nnx.LoRAParam))
      if "lora_b" in str(path[-1])
  ]


def _base_params(model: nnx.Module) -> list[np.ndarray]:
  return [
      np.asarray(v.get_value())
      for _, v in nnx.to_flat_state(nnx.state(model, nnx.Param))
      if not isinstance(v, nnx.LoRAParam)
  ]


class DPTrainerTest(parameterized.TestCase):
  # pylint: disable=protected-access

  def setUp(self):
    super().setUp()
    if len(jax.devices()) < 4:
      self.skipTest("Needs 4 devices (XLA_FLAGS=--xla_force_host_platform_device_count=4).")

  @parameterized.named_parameters(
      ("dp_sgd", 1, {}),
      ("band_mf", 2, {"strategy": [1.0, 0.5], "noise_multiplier": 1.0}),
  )
  def test_train_runs_a_dp_step_on_every_update(self, num_bands, plan_overrides):
    config = _init_config(dp_num_bands=num_bands)
    model, mesh, dp_plan, calibration = _build(config, **plan_overrides)
    sampler = _FakePoissonSampler(config, mesh)
    trainer = _make_trainer(config, model, mesh, dp_plan, calibration, sampler)
    self.assertEqual(sampler.secret_key.shape, (8,))
    self.assertFalse(np.array_equal(sampler.secret_key, dp_trainer.generate_secret_key()))
    self.assertTrue(all(np.all(b == 0.0) for b in _lora_b(trainer.model)))
    base_before = _base_params(trainer.model)
    # Compiled train-step variants before each step's batch, then after the last step.
    compiled = []
    prepare_inputs = trainer._prepare_inputs

    def _count_compiles_and_prepare(batch):
      compiled.append(trainer._jitted_train_step_fn.func.jitted_fn._cache_size())
      return prepare_inputs(batch)

    with jax.set_mesh(mesh), logical_axis_rules(config.logical_axis_rules):
      with mock.patch.object(trainer, "_prepare_inputs", side_effect=_count_compiles_and_prepare):
        trainer.train(sampler)
    compiled.append(trainer._jitted_train_step_fn.func.jitted_fn._cache_size())

    self.assertEqual(trainer.train_steps, _STEPS)
    self.assertEqual(trainer.dp_steps_executed(), _STEPS)
    # After warm-up, draws of 0 and 2 real rows reuse the step compiled for the sampler's fixed padded shape.
    self.assertEqual(compiled[2], compiled[-1])
    # The noise reached the LoRA weights (B starts at zero; step 2 had no real example) and nothing else moved.
    self.assertTrue(all(np.any(b != 0.0) for b in _lora_b(trainer.model)))
    for before, after in zip(base_before, _base_params(trainer.model), strict=True):
      np.testing.assert_array_equal(before, after)

  def test_updates_bypassing_the_dp_step_are_refused_or_detected(self):
    config = _init_config()
    model, mesh, dp_plan, calibration = _build(config)
    sampler = _FakePoissonSampler(config, mesh)
    trainer = _make_trainer(config, model, mesh, dp_plan, calibration, sampler)
    with jax.set_mesh(mesh), logical_axis_rules(config.logical_axis_rules):
      # Tunix's default step never runs.
      with self.assertRaisesRegex(ValueError, "non-DP Tunix train step"):
        trainer._train_step(trainer.model, trainer.optimizer, None, {}, True)
      # Ordinary batch gradients cannot reach the DP optimizer (the prototype's fail-open path).
      raw_grads = jax.tree.map(jnp.ones_like, nnx.state(trainer.model, nnx.LoRAParam))
      with self.assertRaisesRegex(ValueError, "only accepts gradients from dp_sft.make_dp_clipped_grad_fn"):
        trainer.optimizer.update(trainer.model, raw_grads)

      # A train step that skips the DP update is detected once the loop ends.
      def _no_update_step(model, optimizer, grad_accumulator, inputs, is_update_step):
        del model, optimizer, grad_accumulator, inputs, is_update_step
        return jnp.float32(0.0), None, jnp.float32(0.0)

      with mock.patch.object(trainer, "create_train_step_fn", return_value=_no_update_step):
        with self.assertRaisesRegex(RuntimeError, f"recorded 0 DP updates but the trainer took {_STEPS} steps"):
          trainer.train(sampler)

  def test_training_batches_are_checked_before_the_step(self):
    config = _init_config()
    model, mesh, dp_plan, calibration = _build(config)
    sampler = _FakePoissonSampler(config, mesh)
    trainer = _make_trainer(config, model, mesh, dp_plan, calibration, sampler)
    with jax.set_mesh(mesh):
      batch = next(sampler)
      with self.assertRaisesRegex(ValueError, "must come from the DP Poisson sampler"):
        trainer._prepare_inputs({k: v for k, v in batch.items() if k != dp_trainer.PADDING_KEY})
      self.assertIs(trainer._prepare_inputs(batch), batch)
      trainer._train_steps = 1
      with self.assertRaisesRegex(ValueError, "Sampler/trainer desync"):
        trainer._prepare_inputs(batch)
      trainer._train_steps = _STEPS
      with self.assertRaisesRegex(ValueError, f"beyond the {_STEPS} steps"):
        trainer._prepare_inputs(batch)

  def test_trains_on_the_poisson_batches_of_the_dp_data_hooks(self):
    """As in train_sft: the sampler of SFTDataHooks feeds every step until the accounted steps are drawn."""
    config = _init_config()
    model, mesh, dp_plan, calibration = _build(config)
    data_hooks = hooks.SFTDataHooks(config, mesh, None, dp_plan=dp_plan, dp_calibration=calibration)
    trainer = _make_trainer(config, model, mesh, dp_plan, calibration, data_hooks.dp_sampler)
    trainer.with_data_hooks(data_hooks)

    with jax.set_mesh(mesh), logical_axis_rules(config.logical_axis_rules):
      trainer.train(data_hooks.train_data_iterator, data_hooks.eval_data_iterator)

    self.assertEqual(trainer.train_steps, _STEPS)
    self.assertEqual(trainer.dp_steps_executed(), _STEPS)
    self.assertEqual(data_hooks.dp_sampler.get_state()["step"], _STEPS)
    self.assertTrue(all(np.any(b != 0.0) for b in _lora_b(trainer.model)))

  @parameterized.named_parameters(
      ("dp_sgd", 1, False, {}),
      # A non-empty noise buffer, saved while training continues (MaxText's default async_checkpointing).
      ("band_mf_async", 2, True, {"strategy": [1.0, 0.5], "noise_multiplier": 1.0}),
  )
  def test_resumed_run_matches_the_uninterrupted_run(self, num_bands, async_saves, plan_overrides):
    # Both runs draw the same batches (one sampler key) and the same noise (a fixed noise seed).
    config = _init_config(dp_num_bands=num_bands, dp_noise_seed=7)
    train = functools.partial(_train_with_checkpoints, config, async_saves=async_saves, **plan_overrides)
    key = dp_trainer.generate_secret_key()
    with mock.patch.object(dp_trainer, "generate_secret_key", return_value=key):
      uninterrupted = train(self.create_tempdir().full_path)
      checkpoint_dir = self.create_tempdir().full_path
      with self.assertRaisesRegex(RuntimeError, "preempted"):
        train(checkpoint_dir, preempt_at_step=3)
    # The resumed run continues from the checkpoint of step 2 with the saved key, never a new one. Had it restarted the
    # noise state from the seed instead, steps 2 and 3 would replay the noise of steps 0 and 1.
    with mock.patch.object(dp_trainer, "generate_secret_key", side_effect=AssertionError("drew a new sampler key")):
      resumed = train(checkpoint_dir)

    self.assertEqual(resumed.train_steps, _STEPS)
    self.assertEqual(resumed.dp_steps_executed(), _STEPS)
    for expected, actual in zip(_lora_params(uninterrupted.model), _lora_params(resumed.model), strict=True):
      np.testing.assert_array_equal(expected, actual)

  def test_partial_foreign_or_inconsistent_checkpoints_are_refused(self):
    config = _init_config()
    checkpoint_dir = self.create_tempdir().full_path
    _train_with_checkpoints(config, checkpoint_dir)
    # Another privacy mechanism (here a smaller epsilon, so more noise) cannot continue this run's accounting.
    with self.assertRaisesRegex(ValueError, "saved for another privacy mechanism"):
      _train_with_checkpoints(_init_config(dp_epsilon=4.0), checkpoint_dir)
    # Nor can a checkpoint that lacks part of the DP state.
    shutil.rmtree(os.path.join(checkpoint_dir, str(_STEPS), "optimizer_state"))
    with self.assertRaisesRegex(ValueError, r"lacks \['optimizer_state'\]"):
      _train_with_checkpoints(config, checkpoint_dir)
    # A save whose DP update count, trainer step and sampler position disagree is refused before anything is written.
    model, mesh, dp_plan, calibration = _build(config)
    trainer = _make_trainer(
        config,
        model,
        mesh,
        dp_plan,
        calibration,
        _FakePoissonSampler(config, mesh),
        checkpoint_root_directory=self.create_tempdir().full_path,
    )
    with self.assertRaisesRegex(RuntimeError, "Refusing to checkpoint step 1"):
      trainer.checkpoint_manager.save(1, trainer.model, trainer.optimizer, force=True)

  def test_unsafe_configs_are_refused(self):
    config = _init_config()
    # The refusals come before the model, plan or sampler is used.
    model, dp_plan, calibration, sampler = (mock.MagicMock() for _ in range(4))
    for overrides, error in (
        ({"gradient_accumulation_steps": 2}, "Gradient accumulation"),
        ({"max_steps": _STEPS + 1}, "must equal the accounted steps"),
    ):
      with self.subTest(error), self.assertRaisesRegex(ValueError, error):
        dp_trainer.MaxTextDPPeftTrainer(
            model, optax.adamw(1e-2), _tunix_config(config, **overrides), config, dp_plan, calibration, sampler
        )
    sampler.set_secret_key.assert_not_called()
    # On TPU, "autoselected" attention runs the flash kernel, which cannot shard the one-example batches of the
    # per-example gradients. Config validation already rejects it; the trainer also refuses it directly.
    flash_config = mock.Mock(use_dp_sft=True, steps=config.steps, attention="autoselected")
    with self.assertRaisesRegex(ValueError, "attention='autoselected' is not supported"):
      dp_trainer.MaxTextDPPeftTrainer(
          model, optax.adamw(1e-2), _tunix_config(config), flash_config, dp_plan, calibration, sampler
      )
    with self.assertRaisesRegex(ValueError, "at least 4 words"):
      dp_trainer.generate_secret_key(num_words=2)
    # A model without LoRA weights leaves nothing to train privately.
    model, mesh = model_creation_utils.from_pretrained(config)
    with jax.set_mesh(mesh), logical_axis_rules(config.logical_axis_rules):
      with self.assertRaisesRegex(ValueError, "has none; check lora.lora_module_path"):
        dp_trainer.build_dp_plan(config, model, mesh)


if __name__ == "__main__":
  absltest.main()
