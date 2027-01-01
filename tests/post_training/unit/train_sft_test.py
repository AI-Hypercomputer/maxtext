# Copyright 2023–2027 Google LLC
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

"""Unit tests for train_sft.py."""

import inspect
import os
import tempfile
import unittest
from unittest import mock
from types import SimpleNamespace
from absl.testing import absltest
from flax import nnx
from flax.core.spmd import logical_axis_rules
import jax
import jax.numpy as jnp
from jax.sharding import Mesh
from jax.sharding import PartitionSpec as P
import numpy as np
import optax
import pytest
from tunix.sft import peft_trainer
from tunix.sft import sharding_utils as tunix_sharding_utils
from tunix.sft import utils as tunix_sft_utils

from maxtext.common.data_loader import DataLoader
from maxtext.configs import pyconfig
from maxtext.trainers.post_train import hooks as post_train_hooks
from maxtext.trainers.post_train.sft import train_sft
from maxtext.utils import sharding
from maxtext.utils.globals import MAXTEXT_ASSETS_ROOT, MAXTEXT_CONFIGS_DIR

pytestmark = [pytest.mark.post_training]


class TrainSFTTest(unittest.TestCase):
  """Tests for train_sft.py."""

  # pylint: disable=protected-access

  def test_validate_config_valid(self):
    config = SimpleNamespace(
        optimizer_memory_host_offload=False,
    )
    # Should not raise any exception
    train_sft.validate_config(config)

  def test_validate_config_invalid_offload(self):
    config = SimpleNamespace(
        optimizer_memory_host_offload=True,
    )
    with self.assertRaisesRegex(ValueError, "optimizer_memory_host_offload=True is not supported"):
      train_sft.validate_config(config)

  def test_train_model_caching_moe(self):
    """Test that NNX graph caching is disabled for MoE models (num_experts > 1)."""
    mt_config = SimpleNamespace(
        logical_axis_rules=[],
        num_experts=8,
    )
    trainer = mock.MagicMock()
    trainer.data_hooks.train_data_iterator = "train_iter"
    trainer.data_hooks.eval_data_iterator = "eval_iter"
    mesh = mock.MagicMock()

    with mock.patch("jax.set_mesh"):
      train_sft.train_model(mt_config, trainer, mesh)

    trainer.train.assert_called_once_with(
        "train_iter",
        "eval_iter",
        cache_nnx_graph=False,
    )

  def test_train_model_caching_dense(self):
    """Test that NNX graph caching is enabled for dense models (num_experts <= 1)."""
    mt_config = SimpleNamespace(
        logical_axis_rules=[],
        num_experts=1,
    )
    trainer = mock.MagicMock()
    trainer.data_hooks.train_data_iterator = "train_iter"
    trainer.data_hooks.eval_data_iterator = "eval_iter"
    mesh = mock.MagicMock()

    with mock.patch("jax.set_mesh"):
      train_sft.train_model(mt_config, trainer, mesh)

    trainer.train.assert_called_once_with(
        "train_iter",
        "eval_iter",
        cache_nnx_graph=True,
    )

  def test_maxtext_peft_trainer_train_step_signature(self):
    """Test that MaxTextPeftTrainer train_step accepts Tunix args including is_update_step."""
    mock_model = mock.MagicMock()

    with mock.patch("flax.nnx.pop"), mock.patch("flax.nnx.split", return_value=(mock.MagicMock(), {}, {})):
      trainer = mock.MagicMock()
      trainer.config = peft_trainer.TrainingConfig(eval_every_n_steps=1)
      trainer._token_capacity = None
      trainer.loss_fn = mock.MagicMock()
      trainer._has_aux = False
      trainer.gen_model_input_fn = lambda x: x
      trainer._lora_enabled = False
      trainer.model = mock_model

      train_step_fn = train_sft.MaxTextPeftTrainer.create_train_step_fn(trainer)

      # Should accept positional and keyword args from Tunix PeftTrainer
      sig = inspect.signature(train_step_fn)
      params = list(sig.parameters.keys())
      self.assertEqual(params, ["model", "optimizer", "grad_accumulator", "inputs", "is_update_step"])

  def test_create_trainer_sets_token_capacity(self):
    """`_create_trainer` derives step-invariant `token_capacity` from `mt_config`."""
    tunix_cfg = peft_trainer.TrainingConfig(eval_every_n_steps=1)
    trainer_global = train_sft._create_trainer(
        _ScalarParamModel(),
        optax.sgd(1.0),
        tunix_cfg,
        SimpleNamespace(
            training_objective="causal_lm",
            logical_global_batch_size_to_train_on=None,
            global_batch_size_to_train_on=8,
            max_target_length=32,
        ),
    )
    self.assertEqual(trainer_global._token_capacity, 256)

    trainer_logical = train_sft._create_trainer(
        _ScalarParamModel(),
        optax.sgd(1.0),
        tunix_cfg,
        SimpleNamespace(
            training_objective="causal_lm",
            logical_global_batch_size_to_train_on=12,
            global_batch_size_to_train_on=8,
            max_target_length=32,
        ),
    )
    self.assertEqual(trainer_logical._token_capacity, 384)

    for zero_batch in (0, None):
      trainer_none = train_sft._create_trainer(
          _ScalarParamModel(),
          optax.sgd(1.0),
          tunix_cfg,
          SimpleNamespace(
              training_objective="causal_lm",
              logical_global_batch_size_to_train_on=None,
              global_batch_size_to_train_on=zero_batch,
              max_target_length=32,
          ),
      )
      self.assertIsNone(trainer_none._token_capacity)

  def test_use_maxtext_loss_function_eval_uses_is_train_false(self):
    """Test that train loss runs with is_train=True and eval loss runs with is_train=False."""

    class FakeTrainer:
      """Mimics Tunix PeftTrainer.with_loss_fn, which sets both loss_fn and eval_loss_fn."""

      def with_loss_fn(self, loss_fn, has_aux=False):
        self.loss_fn = loss_fn
        self.eval_loss_fn = loss_fn
        self.has_aux = has_aux
        return self

    batch = {
        "inputs": "inputs",
        "inputs_position": "inputs_position",
        "inputs_segmentation": "inputs_segmentation",
        "targets": "targets",
        "targets_position": "targets_position",
        "targets_segmentation": "targets_segmentation",
    }
    mt_config = SimpleNamespace()
    model = mock.MagicMock()

    with mock.patch.object(train_sft, "loss_fn", return_value=(0.0, {})) as mock_loss_fn:
      trainer = train_sft.use_maxtext_loss_function(FakeTrainer(), mt_config)
      self.assertTrue(trainer.has_aux)
      self.assertIsNot(trainer.loss_fn, trainer.eval_loss_fn)

      trainer.loss_fn(model, **batch)
      _, train_kwargs = mock_loss_fn.call_args
      self.assertTrue(train_kwargs["is_train"])

      trainer.eval_loss_fn(model, **batch)
      eval_args, eval_kwargs = mock_loss_fn.call_args
      self.assertFalse(eval_kwargs["is_train"])
      self.assertIs(eval_args[0], model)
      self.assertIs(eval_args[1], mt_config)
      self.assertEqual(eval_args[2], batch)

  def test_train_model_disables_cache_for_diffusion_internal_metrics(self):
    mt_config = SimpleNamespace(
        logical_axis_rules=[],
        num_experts=1,
        training_objective="block_diffusion",
        record_internal_nn_metrics=True,
    )
    trainer = mock.MagicMock()
    trainer.data_hooks.train_data_iterator = "train_iter"
    trainer.data_hooks.eval_data_iterator = "eval_iter"
    mesh = mock.MagicMock()

    with mock.patch("jax.set_mesh"):
      train_sft.train_model(mt_config, trainer, mesh)

    trainer.train.assert_called_once_with(
        "train_iter",
        "eval_iter",
        cache_nnx_graph=False,
    )

  def test_get_tunix_config_uses_input_data_sharding_spec(self):
    with tempfile.TemporaryDirectory() as tmp_dir:
      mt_config = pyconfig.initialize(
          ["", os.path.join(MAXTEXT_CONFIGS_DIR, "post_train", "sft.yml")],
          per_device_batch_size=1,
          run_name="test",
          base_output_directory=tmp_dir,
          tensorboard_dir=tmp_dir,
          skip_jax_distributed_system=True,
      )
      mesh = Mesh(np.array(jax.devices()[:1]), ("context",))
      tunix_cfg = train_sft.get_tunix_config(mt_config, mesh=mesh)
      self.assertEqual(tunix_cfg.data_sharding_axis, tuple(sharding.get_input_data_sharding(mt_config, mesh).spec))

      if jax.device_count() >= 4:
        cp_config = pyconfig.initialize(
            ["", os.path.join(MAXTEXT_CONFIGS_DIR, "post_train", "sft.yml")],
            per_device_batch_size=1,
            ici_fsdp_parallelism=2,
            ici_context_parallelism=2,
            run_name="test",
            base_output_directory=tmp_dir,
            tensorboard_dir=tmp_dir,
            skip_jax_distributed_system=True,
        )
        cp_mesh = Mesh(np.array(jax.devices()[:4]).reshape(2, 2), ("fsdp", "context"))
        cp_tunix_cfg = train_sft.get_tunix_config(cp_config, mesh=cp_mesh)
        self.assertEqual(cp_tunix_cfg.data_sharding_axis, ("fsdp", "context"))

  def test_get_tunix_config_checkpoint_root_directory_follows_enable_checkpointing(self):
    """Tunix must not get a checkpoint directory (and so no Orbax manager) when checkpointing is off."""
    with tempfile.TemporaryDirectory() as tmp_dir:
      for enable_checkpointing in (True, False):
        with self.subTest(enable_checkpointing=enable_checkpointing):
          mt_config = pyconfig.initialize(
              ["", os.path.join(MAXTEXT_CONFIGS_DIR, "post_train", "sft.yml")],
              per_device_batch_size=1,
              run_name="test",
              base_output_directory=tmp_dir,
              tensorboard_dir=tmp_dir,
              enable_checkpointing=enable_checkpointing,
              skip_jax_distributed_system=True,
          )
          self.assertTrue(mt_config.checkpoint_dir)
          tunix_cfg = train_sft.get_tunix_config(mt_config)
          expected = mt_config.checkpoint_dir if enable_checkpointing else None
          self.assertEqual(tunix_cfg.checkpoint_root_directory, expected)

  def test_tunix_shard_input_preserves_dataloader_2d_sharding_on_single_host_cp(self):
    if jax.device_count() < 4:
      self.skipTest("Requires at least 4 host devices to build a (fsdp=2, context=2) mesh.")
    with tempfile.TemporaryDirectory() as tmp_dir:
      cp_config = pyconfig.initialize(
          ["", os.path.join(MAXTEXT_CONFIGS_DIR, "post_train", "sft.yml")],
          per_device_batch_size=1,
          ici_fsdp_parallelism=2,
          ici_context_parallelism=2,
          run_name="test",
          base_output_directory=tmp_dir,
          tensorboard_dir=tmp_dir,
          skip_jax_distributed_system=True,
      )
      cp_mesh = Mesh(np.array(jax.devices()[:4]).reshape(2, 2), ("fsdp", "context"))
      tunix_cfg = train_sft.get_tunix_config(cp_config, mesh=cp_mesh)
      raw_batch = {"inputs": np.arange(2 * 8, dtype=np.int32).reshape(2, 8)}
      loader = DataLoader(cp_config, cp_mesh, iter([raw_batch]), goodput_recorder=None)
      loaded_batch = loader.load_next_batch()
      self.assertEqual(loaded_batch["inputs"].sharding.spec, P("fsdp", "context"))

      with jax.set_mesh(cp_mesh):
        sharded = tunix_sharding_utils.shard_input(loaded_batch, tunix_cfg.data_sharding_axis)
      self.assertIs(sharded, loaded_batch)
      self.assertEqual(sharded["inputs"].sharding.spec, P("fsdp", "context"))


def _make_sft_batch(row_layouts, *, seq_len=32, vocab_size=64, seed=0):
  """Builds synthetic packed SFT rows from per-row `(seg_len, completion_len)` specs."""
  rng = np.random.default_rng(seed)
  num_rows = len(row_layouts)
  inputs = rng.integers(1, vocab_size, size=(num_rows, seq_len), dtype=np.int32)
  targets = np.roll(inputs, -1, axis=1)
  seg = np.zeros((num_rows, seq_len), dtype=np.int32)
  pos = np.zeros((num_rows, seq_len), dtype=np.int32)
  tseg = np.zeros((num_rows, seq_len), dtype=np.int32)
  for r, segs in enumerate(row_layouts):
    cursor = 0
    for seg_id, (seg_len, comp_len) in enumerate(segs, start=1):
      seg[r, cursor : cursor + seg_len] = seg_id
      pos[r, cursor : cursor + seg_len] = np.arange(seg_len, dtype=np.int32)
      if comp_len > 0:
        tseg[r, cursor + seg_len - comp_len : cursor + seg_len] = seg_id
      cursor += seg_len
  return {
      "inputs": inputs,
      "inputs_position": pos,
      "inputs_segmentation": seg,
      "targets": targets,
      "targets_position": pos.copy(),
      "targets_segmentation": tseg,
  }


def _flat_arrays(tree):
  return np.concatenate([np.asarray(leaf, dtype=np.float64).ravel() for leaf in jax.tree.leaves(tree)])


def _rel_l2(actual, expected):
  a = _flat_arrays(actual)
  b = _flat_arrays(expected)
  return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def _assert_tree_finite(tree):
  """Asserts every floating-point leaf (including bfloat16) in `tree` is finite."""
  checked = 0
  for path, leaf in jax.tree_util.tree_leaves_with_path(tree):
    if leaf is None:
      continue
    arr = np.asarray(leaf)
    if arr.dtype != object and jnp.issubdtype(arr.dtype, jnp.floating):
      checked += 1
      arr_f = arr if np.issubdtype(arr.dtype, np.floating) else arr.astype(np.float32)
      assert np.all(np.isfinite(arr_f)), f"Non-finite values at {jax.tree_util.keystr(path)}: {arr}"
  assert checked > 0, "Expected at least one floating-point leaf in tree."


def _copy_tree_arrays(tree):
  """Returns a copy of `tree` with fresh array buffers so buffer donation does not alias."""
  return jax.tree.map(lambda x: x.copy() if isinstance(x, (jax.Array, np.ndarray)) else x, tree)


def _build_sft_config(tmp_dir, run_name, microbatches, *, ga_steps, **config_overrides):
  """Initializes a tiny SFT `pyconfig` for synthetic gradient accumulation tests."""
  nd = jax.device_count()
  mb = microbatches[0]["inputs"].shape[0]
  assert mb % nd == 0, f"microbatch size {mb} must divide device count {nd}"
  kw = {
      "run_name": run_name,
      "base_output_directory": tmp_dir,
      "dataset_type": "synthetic",
      "model_name": "default",
      "override_model_config": True,
      "base_emb_dim": 16,
      "base_num_query_heads": 2,
      "base_num_kv_heads": 2,
      "base_mlp_dim": 32,
      "base_num_decoder_layers": 1,
      "head_dim": 8,
      "max_target_length": microbatches[0]["inputs"].shape[1],
      "vocab_size": 64,
      "per_device_batch_size": mb / nd,
      "gradient_accumulation_steps": ga_steps,
      "opt_type": "sgd",
      "learning_rate": 1.0,
      "learning_rate_final_fraction": 1.0,
      "warmup_steps_fraction": 0.0,
      "gradient_clipping_threshold": 0.0,
      "dtype": "float32",
      "weight_dtype": "float32",
      "matmul_precision": "highest",
      "tokenizer_path": os.path.join(MAXTEXT_ASSETS_ROOT, "tokenizers", "tokenizer.llama2"),
      "attention": "dot_product",
      "skip_jax_distributed_system": True,
      "enable_checkpointing": False,
      "enable_goodput_recording": False,
      "eval_interval": -1,
      "eval_steps": 0,
      "enable_tensorboard": False,
      "dropout_rate": 0.0,
      "init_weights_seed": 0,
  }
  kw.update(config_overrides)
  return pyconfig.initialize(["", os.path.join(MAXTEXT_CONFIGS_DIR, "post_train", "sft.yml")], **kw)


def _run_sft_steps(
    tmp_dir, run_name, microbatches, *, ga_steps, wrt=nnx.Param, unchanged_filter=None, **config_overrides
):
  """Runs SFT training over `microbatches` and returns `(param_updates, trainer)`."""

  def batch_iter():
    yield from microbatches
    # Tunix fetches one extra batch before checking max_steps.
    while True:
      yield microbatches[-1]

  config = _build_sft_config(tmp_dir, run_name, microbatches, ga_steps=ga_steps, **config_overrides)
  with mock.patch.object(post_train_hooks, "create_data_iterator", return_value=(batch_iter(), None)):
    trainer, mesh = train_sft.setup_trainer_state(config)
    before = jax.tree.map(np.asarray, nnx.to_pure_dict(nnx.state(trainer.model, wrt)))
    unchanged_before = (
        jax.tree.map(np.asarray, nnx.to_pure_dict(nnx.state(trainer.model, unchanged_filter)))
        if unchanged_filter is not None
        else None
    )
    trainer = train_sft.train_model(config, trainer, mesh)
  after = jax.tree.map(np.asarray, nnx.to_pure_dict(nnx.state(trainer.model, wrt)))
  if unchanged_filter is not None:
    unchanged_after = jax.tree.map(np.asarray, nnx.to_pure_dict(nnx.state(trainer.model, unchanged_filter)))
    jax.tree.map(np.testing.assert_array_equal, unchanged_after, unchanged_before)
  updates = jax.tree.map(lambda a, b: a - b, after, before)
  return updates, trainer


def _init_cached_harness(tmp_dir, run_name, microbatches, *, ga_steps):
  """Initializes and JIT-compiles a cached trainer harness for fast repeated runs."""
  config = _build_sft_config(tmp_dir, run_name, microbatches, ga_steps=ga_steps, steps=1)
  with mock.patch.object(post_train_hooks, "create_data_iterator", return_value=(iter(microbatches), None)):
    trainer, mesh = train_sft.setup_trainer_state(config)
  with jax.set_mesh(mesh), logical_axis_rules(config.logical_axis_rules):
    train_step, _ = trainer.jit_train_and_eval_step(cache_nnx_graph=True)
    init_model = _copy_tree_arrays(nnx.state(trainer.model))
    init_opt = _copy_tree_arrays(nnx.state(trainer.optimizer))
  return {
      "config": config,
      "trainer": trainer,
      "mesh": mesh,
      "train_step": train_step,
      "init_model": init_model,
      "init_opt": init_opt,
  }


def _run_cached_steps(harness, microbatches, *, ga_steps):
  """Runs `microbatches` against a cached JIT harness, restoring initial state first."""
  trainer = harness["trainer"]
  mesh = harness["mesh"]
  config = harness["config"]
  train_step = harness["train_step"]

  with jax.set_mesh(mesh), logical_axis_rules(config.logical_axis_rules), jax.debug_nans(True):
    nnx.update(trainer.model, _copy_tree_arrays(harness["init_model"]))
    nnx.update(trainer.optimizer, _copy_tree_arrays(harness["init_opt"]))
    trainer.grad_accumulator.reset()

    init_params = jax.tree.map(np.asarray, nnx.to_pure_dict(nnx.state(trainer.model, nnx.Param)))
    prev_params = init_params
    step_deltas = []
    step_losses = []
    micro_out_vals = []
    step_grad_norms = []
    step_metrics = []

    for idx, raw_batch in enumerate(microbatches):
      sharded_batch = tunix_sharding_utils.shard_input(raw_batch, trainer.config.data_sharding_axis)
      is_update = (idx + 1) % ga_steps == 0
      out_val, aux_out, grad_norm = train_step(
          sharded_batch,
          is_update_step=jnp.array(is_update, dtype=jnp.bool_),
      )
      micro_out_vals.append(float(np.asarray(out_val)))
      step_metrics.append(aux_out.primary_loss if isinstance(aux_out, tunix_sft_utils.LossOutput) else out_val)

      if is_update:
        cur_params = jax.tree.map(np.asarray, nnx.to_pure_dict(nnx.state(trainer.model, nnx.Param)))
        step_deltas.append(jax.tree.map(lambda a, b: a - b, cur_params, prev_params))
        prev_params = cur_params
        if all(tunix_sft_utils.is_weighted_metric(m) for m in step_metrics):
          step_losses.append(tunix_sft_utils.weighted_metric_mean(step_metrics))
        else:
          step_losses.append(float(np.mean([float(np.asarray(m)) for m in step_metrics])))
        step_metrics = []
        step_grad_norms.append(float(np.asarray(grad_norm)))

    final_updates = jax.tree.map(lambda a, b: a - b, prev_params, init_params)
  return final_updates, step_deltas, step_losses, micro_out_vals, step_grad_norms


class _ScalarParamModel(nnx.Module):
  """Minimal 1-parameter model for direct `MaxTextPeftTrainer.create_train_step_fn` tests."""

  def __init__(self, init_val=2.0):
    self.w = nnx.Param(jnp.float32(init_val))


class TrainSFTGradientAccumulationTest(unittest.TestCase):
  """Tests for token-weighted, NaN-safe gradient accumulation in causal SFT."""

  @classmethod
  def setUpClass(cls):
    super().setUpClass()
    cls._tmp_dir = tempfile.TemporaryDirectory()  # pylint: disable=consider-using-with
    tmp_dir = cls._tmp_dir.name
    cls._mb = max(2, jax.device_count())
    few_layouts = [[(16, 2), (12, 2)] for _ in range(cls._mb)]
    many_layouts = [[(30, 26)] for _ in range(cls._mb)]
    cls._full_batch = _make_sft_batch(few_layouts + many_layouts)
    cls._mb0 = {k: v[: cls._mb] for k, v in cls._full_batch.items()}
    cls._mb1 = {k: v[cls._mb :] for k, v in cls._full_batch.items()}

    with jax.debug_nans(True):
      cls._ga1_upd, ga1_trainer = _run_sft_steps(tmp_dir, "ga1_ref", [cls._full_batch], ga_steps=1, steps=1)
    cls._ga1_loss = float(ga1_trainer.metrics_logger.get_metric_history(ga1_trainer.metrics_prefix, "loss", "train")[0])
    cls._dense_ga1 = _init_cached_harness(tmp_dir, "cached_ga1", [cls._mb0], ga_steps=1)
    cls._dense_ga2 = _init_cached_harness(tmp_dir, "cached_ga2", [cls._mb0, cls._mb1], ga_steps=2)

  @classmethod
  def tearDownClass(cls):
    cls._dense_ga1 = None
    cls._dense_ga2 = None
    cls._ga1_upd = None
    if getattr(cls, "_tmp_dir", None) is not None:
      cls._tmp_dir.cleanup()
      cls._tmp_dir = None
    super().tearDownClass()

  def test_unreduced_loss_from_aux_handles_aux_losses_and_zero_weights(self):
    """`_unreduced_loss_from_aux` weights aux terms by `total_weights` and stays NaN-free at 0."""
    # Dense case: no aux terms.
    dense_val = train_sft._unreduced_loss_from_aux(  # pylint: disable=protected-access
        {"xent_sum": jnp.float32(12.5)}, jnp.float32(5.0)
    )
    self.assertAlmostEqual(float(dense_val), 12.5, places=6)

    # Legacy aux terms: moe_lb_loss + indexer_loss + mtp_loss scaled by total_weights.
    legacy_val = train_sft._unreduced_loss_from_aux(  # pylint: disable=protected-access
        {
            "xent_sum": jnp.float32(10.0),
            "moe_lb_loss": jnp.float32(0.5),
            "indexer_loss": jnp.float32(0.25),
            "mtp_loss": jnp.float32(0.75),
        },
        jnp.float32(4.0),
    )
    self.assertAlmostEqual(float(legacy_val), 16.0, places=6)

    # m3 CausalLM `aux_loss` takes precedence over individual logging-only aux entries.
    m3_val = train_sft._unreduced_loss_from_aux(  # pylint: disable=protected-access
        {
            "xent_sum": jnp.float32(10.0),
            "aux_loss": jnp.float32(0.5),
            "moe_lb_loss": jnp.float32(99.0),
            "mtp_loss": jnp.float32(99.0),
        },
        jnp.float32(4.0),
    )
    self.assertAlmostEqual(float(m3_val), 12.0, places=6)

    # Differentiable aux term under debug_nans must scale gradients at >0 weights and zero at 0 weights.
    def aux_obj(w, total_weights):
      return train_sft._unreduced_loss_from_aux(  # pylint: disable=protected-access
          {"xent_sum": w * 0.0, "moe_lb_loss": 0.5 * w},
          total_weights,
      )

    with jax.debug_nans(True):
      zero_val, zero_grad = jax.value_and_grad(aux_obj)(jnp.float32(2.0), jnp.float32(0.0))
      pos_val, pos_grad = jax.value_and_grad(aux_obj)(jnp.float32(2.0), jnp.float32(4.0))
    self.assertEqual(float(zero_val), 0.0)
    self.assertEqual(float(zero_grad), 0.0)
    self.assertAlmostEqual(float(pos_val), 4.0, places=6)
    self.assertAlmostEqual(float(pos_grad), 2.0, places=6)

    # _MultiHostWeightedMetric.reduce must aggregate uneven metrics and return 0.0 when empty/zero.
    metric_cls = train_sft._MultiHostWeightedMetric  # pylint: disable=protected-access
    reduced = tunix_sft_utils.weighted_metric_mean(
        [
            metric_cls(unreduced_sum=jnp.float32(6.0), denominator=jnp.float32(2.0)),
            metric_cls(unreduced_sum=jnp.float32(84.0), denominator=jnp.float32(6.0)),
        ]
    )
    self.assertAlmostEqual(reduced, 11.25, places=6)
    reduced_zero = tunix_sft_utils.weighted_metric_mean(
        [
            metric_cls(unreduced_sum=jnp.float32(0.0), denominator=jnp.float32(0.0)),
            metric_cls(unreduced_sum=jnp.float32(0.0), denominator=jnp.float32(0.0)),
        ]
    )
    self.assertEqual(reduced_zero, 0.0)

    # Non-addressable replicated scalars must extract shard[0].data when shapes match, and fall
    # through cleanly (never silently truncating) on empty shards or shape mismatches.
    def _make_non_addressable(shape, shards):
      arr = mock.MagicMock(spec=jax.Array)
      arr.is_fully_addressable = False
      arr.shape = shape
      arr.addressable_shards = shards
      arr.__array__ = mock.Mock(side_effect=RuntimeError("non-addressable"))
      return arr

    non_addr_reduced = tunix_sft_utils.weighted_metric_mean(
        [
            metric_cls(
                unreduced_sum=_make_non_addressable((), [SimpleNamespace(data=jnp.float32(6.0))]),
                denominator=_make_non_addressable((), [SimpleNamespace(data=jnp.float32(2.0))]),
            ),
            metric_cls(
                unreduced_sum=_make_non_addressable((), [SimpleNamespace(data=jnp.float32(84.0))]),
                denominator=_make_non_addressable((), [SimpleNamespace(data=jnp.float32(6.0))]),
            ),
        ]
    )
    self.assertAlmostEqual(non_addr_reduced, 11.25, places=6)

    with self.assertRaisesRegex(RuntimeError, "non-addressable"):
      tunix_sft_utils.weighted_metric_mean(
          [
              metric_cls(
                  unreduced_sum=_make_non_addressable((2,), [SimpleNamespace(data=jnp.zeros((1,), dtype=jnp.float32))]),
                  denominator=jnp.float32(1.0),
              )
          ]
      )
    with self.assertRaisesRegex(RuntimeError, "non-addressable"):
      tunix_sft_utils.weighted_metric_mean(
          [
              metric_cls(
                  unreduced_sum=_make_non_addressable((), []),
                  denominator=jnp.float32(1.0),
              )
          ]
      )

  def test_train_step_aux_loss_packing_and_fallbacks(self):
    """Direct `create_train_step_fn` and `train()` checks for aux losses, packing, and fallbacks."""

    def default_loss_fn(m, *, total_weights, xent_coeff, lb_coeff=None, aux_coeff=None, **_kw):
      tw = jnp.float32(total_weights)
      xent_sum = jnp.float32(xent_coeff) * tw * m.w[...].astype(jnp.float32)
      aux = {"xent_sum": xent_sum, "total_weights": tw}
      scalar_loss = xent_sum / (tw + 1e-8)
      if lb_coeff is not None:
        lb_loss = jnp.float32(lb_coeff) * m.w[...].astype(jnp.float32)
        aux["moe_lb_loss"] = lb_loss
        scalar_loss = scalar_loss + lb_loss
      if aux_coeff is not None:
        aux_loss = jnp.float32(aux_coeff) * m.w[...].astype(jnp.float32)
        aux["aux_loss"] = aux_loss
        scalar_loss = scalar_loss + aux_loss
      return scalar_loss, aux

    def _run_direct(batches, *, ga_steps=2, max_seq_tokens_per_device=None, token_capacity=None, loss_fn=None):
      model = _ScalarParamModel(2.0)
      cfg = peft_trainer.TrainingConfig(
          eval_every_n_steps=1,
          gradient_accumulation_steps=ga_steps if ga_steps != 1 else None,
          max_seq_tokens_per_device=max_seq_tokens_per_device,
      )
      trainer = train_sft.MaxTextPeftTrainer(model, optax.sgd(1.0), cfg, token_capacity=token_capacity)
      trainer = trainer.with_loss_fn(loss_fn or default_loss_fn, has_aux=True)
      train_step = trainer.create_train_step_fn()

      outs = []
      with jax.debug_nans(True):
        for idx, batch in enumerate(batches):
          is_update = (idx + 1) % len(batches) == 0
          out_val, aux_out, grad_norm = train_step(
              trainer.model,
              trainer.optimizer,
              trainer.grad_accumulator,
              batch,
              is_update_step=jnp.array(is_update, dtype=jnp.bool_),
          )
          outs.append((float(np.asarray(out_val)), aux_out, float(np.asarray(grad_norm))))
      return float(np.asarray(trainer.model.w[...])) - 2.0, outs

    uneven_batches = [
        {"targets_segmentation": np.ones((2, 4)), "total_weights": 2.0, "xent_coeff": 1.0, "lb_coeff": 0.5},
        {"targets_segmentation": np.ones((2, 4)), "total_weights": 6.0, "xent_coeff": 5.0, "lb_coeff": 2.0},
    ]
    # Case 1: Differentiable moe_lb_loss + xent_sum across uneven weights [2, 6].
    delta_aux, outs_aux = _run_direct(uneven_batches)
    self.assertAlmostEqual(delta_aux, -5.625, places=6)
    self.assertAlmostEqual(outs_aux[0][0], 3.0, places=6)
    self.assertAlmostEqual(outs_aux[1][0], 14.0, places=6)
    self.assertIsInstance(outs_aux[0][1], tunix_sft_utils.LossOutput)
    weighted_loss = tunix_sft_utils.weighted_metric_mean([o[1].primary_loss for o in outs_aux])
    self.assertAlmostEqual(weighted_loss, 11.25, places=6)

    # Case 2: Zero-token microbatch + active microbatch with differentiable aux_loss.
    zero_then_active = [
        {"targets_segmentation": np.zeros((2, 4)), "total_weights": 0.0, "xent_coeff": 0.0, "aux_coeff": 3.0},
        {"targets_segmentation": np.ones((2, 4)), "total_weights": 6.0, "xent_coeff": 5.0, "aux_coeff": 2.0},
    ]
    delta_zero, outs_zero = _run_direct(zero_then_active)
    self.assertAlmostEqual(delta_zero, -7.0, places=6)
    self.assertEqual(outs_zero[0][0], 0.0)
    self.assertAlmostEqual(tunix_sft_utils.weighted_metric_mean([o[1].primary_loss for o in outs_zero]), 14.0, places=6)

    # Case 3: Variable-size microbatches under max_seq_tokens_per_device packing keep constant loss_scale
    # and run cleanly through Tunix `PeftTrainer.train()` with data-driven `is_update_step` and logged loss.
    packed_model = _ScalarParamModel(2.0)
    packed_cfg = peft_trainer.TrainingConfig(
        eval_every_n_steps=1,
        max_steps=1,
        max_seq_tokens_per_device=16,
    )
    packed_trainer = train_sft.MaxTextPeftTrainer(packed_model, optax.sgd(1.0), packed_cfg).with_loss_fn(
        default_loss_fn, has_aux=True
    )
    var_shape_batches = [
        {
            "targets_segmentation": np.ones((2, 4), dtype=np.int32),
            "total_weights": jnp.float32(2.0),
            "xent_coeff": jnp.float32(1.0),
            "lb_coeff": jnp.float32(0.5),
            "is_update_step": False,
        },
        {
            "targets_segmentation": np.ones((2, 8), dtype=np.int32),
            "total_weights": jnp.float32(6.0),
            "xent_coeff": jnp.float32(5.0),
            "lb_coeff": jnp.float32(2.0),
            "is_update_step": True,
        },
    ]
    with jax.debug_nans(True):
      packed_trainer.train(var_shape_batches, cache_nnx_graph=True)
    self.assertEqual(packed_trainer.train_steps, 1)
    self.assertAlmostEqual(float(np.asarray(packed_trainer.model.w[...])) - 2.0, -5.625, places=6)
    packed_losses = packed_trainer.metrics_logger.get_metric_history(packed_trainer.metrics_prefix, "loss", "train")
    self.assertAlmostEqual(float(packed_losses[0]), 11.25, places=6)

    # Case 4: Variable-size microbatches without sequence packing must stay token-weighted
    # (for both fixed `token_capacity` and `None` fallback), and `ga_steps=0` must not divide by zero.
    var_unpacked_batches = [
        {"targets_segmentation": np.ones((2, 4)), "total_weights": 2.0, "xent_coeff": 1.0, "lb_coeff": 0.5},
        {"targets_segmentation": np.ones((2, 8)), "total_weights": 6.0, "xent_coeff": 5.0, "lb_coeff": 2.0},
    ]
    for cap in (24, None):
      delta_var_unpacked, _ = _run_direct(var_unpacked_batches, ga_steps=2, token_capacity=cap)
      self.assertAlmostEqual(delta_var_unpacked, -5.625, places=6)

    delta_zero_ga, outs_zero_ga = _run_direct(var_unpacked_batches[:1], ga_steps=0, token_capacity=None)
    self.assertAlmostEqual(delta_zero_ga, -1.5, places=6)
    self.assertAlmostEqual(outs_zero_ga[0][0], 3.0, places=6)

    # Case 5: Missing targets_segmentation falls back cleanly to loss_scale=1.0 and stays token-weighted.
    no_tseg_batches = [
        {"total_weights": 2.0, "xent_coeff": 1.0, "lb_coeff": 0.5},
        {"total_weights": 6.0, "xent_coeff": 5.0, "lb_coeff": 2.0},
    ]
    delta_no_tseg, _ = _run_direct(no_tseg_batches)
    self.assertAlmostEqual(delta_no_tseg, -5.625, places=6)

    # Case 6: Custom loss without xent_sum/total_weights stays on unweighted GA path and returns raw aux.
    def custom_loss_fn(m, *, total_weights, xent_coeff, lb_coeff, **_kw):
      del total_weights
      mean_loss = jnp.float32(xent_coeff + lb_coeff) * m.w[...].astype(jnp.float32)
      return mean_loss, {"custom_metric": jnp.float32(1.0)}

    delta_custom, outs_custom = _run_direct(no_tseg_batches, loss_fn=custom_loss_fn)
    self.assertAlmostEqual(delta_custom, -4.25, places=6)
    self.assertIsInstance(outs_custom[0][1], dict)
    self.assertNotIsInstance(outs_custom[0][1], tunix_sft_utils.LossOutput)
    self.assertIn("custom_metric", outs_custom[0][1])

  def test_gradient_accumulation_weights_tokens_not_microbatches(self):
    """GA=2 with unequal loss-token counts must match GA=1 over the concatenated batch."""
    self.assertEqual(
        self._dense_ga2["trainer"]._token_capacity,  # pylint: disable=protected-access
        self._dense_ga2["config"].global_batch_size_to_train_on * self._dense_ga2["config"].max_target_length,
    )
    with tempfile.TemporaryDirectory() as tmp_dir, jax.debug_nans(True):
      ga2_upd, trainer_ga2 = _run_sft_steps(tmp_dir, "ga2", [self._mb0, self._mb1], ga_steps=2, steps=1)
      manual_ga2_upd, trainer_manual_ga2 = _run_sft_steps(
          tmp_dir,
          "manual_ga2",
          [self._mb0, self._mb1],
          ga_steps=2,
          steps=1,
          use_tunix_gradient_accumulation=False,
      )

    u0_upd, _, _, _, _ = _run_cached_steps(self._dense_ga1, [self._mb0], ga_steps=1)
    u1_upd, _, _, _, _ = _run_cached_steps(self._dense_ga1, [self._mb1], ga_steps=1)

    self.assertEqual(trainer_ga2.train_steps, 1)
    self.assertGreater(float(np.linalg.norm(_flat_arrays(self._ga1_upd))), 0.0)
    self.assertLess(_rel_l2(ga2_upd, self._ga1_upd), 1e-4)
    self.assertLess(_rel_l2(manual_ga2_upd, self._ga1_upd), 1e-4)
    jax.tree.map(lambda a, b: np.testing.assert_allclose(a, b, rtol=1e-4, atol=1e-5), ga2_upd, self._ga1_upd)

    ga2_loss = float(trainer_ga2.metrics_logger.get_metric_history(trainer_ga2.metrics_prefix, "loss", "train")[0])
    manual_loss = float(
        trainer_manual_ga2.metrics_logger.get_metric_history(trainer_manual_ga2.metrics_prefix, "loss", "train")[0]
    )
    self.assertAlmostEqual(ga2_loss, self._ga1_loss, delta=1e-4 * abs(self._ga1_loss))
    self.assertAlmostEqual(manual_loss, self._ga1_loss, delta=1e-4 * abs(self._ga1_loss))

    unweighted_mean = jax.tree.map(lambda a, b: 0.5 * (a + b), u0_upd, u1_upd)
    self.assertGreater(_rel_l2(ga2_upd, unweighted_mean), 0.1)

  def test_gradient_accumulation_zero_token_microbatch_no_nans(self):
    """A zero-token microbatch paired with a non-empty microbatch matches GA=1 without NaNs."""
    zero_batch = _make_sft_batch([[(16, 0)] for _ in range(self._mb)], seed=3)
    active_batch = _make_sft_batch([[(30, 26)] for _ in range(self._mb)], seed=4)

    ref_upd, _, ref_losses, _, _ = _run_cached_steps(self._dense_ga1, [active_batch], ga_steps=1)
    zero_first_upd, _, zf_losses, zf_out, _ = _run_cached_steps(self._dense_ga2, [zero_batch, active_batch], ga_steps=2)
    zero_second_upd, _, zs_losses, zs_out, _ = _run_cached_steps(self._dense_ga2, [active_batch, zero_batch], ga_steps=2)

    _assert_tree_finite(zero_first_upd)
    _assert_tree_finite(zero_second_upd)
    self.assertGreater(float(np.linalg.norm(_flat_arrays(ref_upd))), 0.0)
    self.assertLess(_rel_l2(zero_first_upd, ref_upd), 1e-4)
    self.assertLess(_rel_l2(zero_second_upd, ref_upd), 1e-4)
    self.assertEqual(zf_out[0], 0.0)
    self.assertEqual(zs_out[1], 0.0)
    self.assertAlmostEqual(zf_losses[0], ref_losses[0], delta=1e-4 * abs(ref_losses[0]))
    self.assertAlmostEqual(zs_losses[0], ref_losses[0], delta=1e-4 * abs(ref_losses[0]))

  def test_gradient_accumulation_all_zero_token_step_no_nans_and_recovers(self):
    """An all-zero-token accumulation step produces zero update, no NaNs, and clean next-step reset."""
    prompt_only_zero = _make_sft_batch([[(16, 0)] for _ in range(self._mb)], seed=5)
    all_pad_zero = _make_sft_batch([[] for _ in range(self._mb)], seed=6)
    two_step_batches = [prompt_only_zero, all_pad_zero, self._mb0, self._mb1]

    # Reuse cached GA=2 harness for step-1 zero update check + step-2 recovery against cached _ga1_upd.
    two_step_upd, step_deltas, step_losses, micro_outs, step_norms = _run_cached_steps(
        self._dense_ga2, two_step_batches, ga_steps=2
    )
    _assert_tree_finite(step_deltas[0])
    self.assertEqual(float(np.linalg.norm(_flat_arrays(step_deltas[0]))), 0.0)
    self.assertEqual(micro_outs[:2], [0.0, 0.0])
    self.assertEqual(step_losses[0], 0.0)
    self.assertEqual(step_norms[0], 0.0)
    self.assertLess(_rel_l2(two_step_upd, self._ga1_upd), 1e-4)
    self.assertAlmostEqual(step_losses[1], self._ga1_loss, delta=1e-4 * abs(self._ga1_loss))

    with tempfile.TemporaryDirectory() as tmp_dir, jax.debug_nans(True):
      # End-to-end bfloat16 + AdamW + clipping + z-loss stability check over zero step -> active step.
      bf16_upd, trainer_bf16 = _run_sft_steps(
          tmp_dir,
          "zero_then_active_bf16",
          two_step_batches,
          ga_steps=2,
          steps=2,
          opt_type="adamw",
          learning_rate=1e-3,
          gradient_clipping_threshold=1.0,
          z_loss_multiplier=1e-4,
          dtype="bfloat16",
          weight_dtype="bfloat16",
      )

    self.assertEqual(trainer_bf16.train_steps, 2)
    _assert_tree_finite(bf16_upd)
    self.assertGreater(float(np.linalg.norm(_flat_arrays(bf16_upd))), 0.0)
    _assert_tree_finite(nnx.to_pure_dict(nnx.state(trainer_bf16.model, nnx.Param)))
    _assert_tree_finite(nnx.to_pure_dict(nnx.state(trainer_bf16.optimizer, nnx.optimizer.OptState)))
    bf16_losses = trainer_bf16.metrics_logger.get_metric_history(trainer_bf16.metrics_prefix, "loss", "train")
    bf16_norms = trainer_bf16.metrics_logger.get_metric_history(trainer_bf16.metrics_prefix, "grad_norm", "train")
    self.assertEqual(float(bf16_losses[0]), 0.0)
    self.assertGreater(float(bf16_losses[1]), 0.0)
    self.assertEqual(float(bf16_norms[0]), 0.0)
    self.assertGreater(float(bf16_norms[1]), 0.0)


class TrainSFTLoRAGradientAccumulationTest(unittest.TestCase):
  """Separate stateless LoRA GA test class so xdist runs it independently."""

  def test_gradient_accumulation_lora_weights_tokens_equally(self):
    """LoRA SFT with GA=2 weights tokens equally and leaves frozen base parameters untouched."""
    mb = max(2, jax.device_count())
    few_layouts = [[(16, 2), (12, 2)] for _ in range(mb)]
    many_layouts = [[(30, 26)] for _ in range(mb)]
    full_batch = _make_sft_batch(few_layouts + many_layouts, seed=9)
    mb0 = {k: v[:mb] for k, v in full_batch.items()}
    mb1 = {k: v[mb:] for k, v in full_batch.items()}
    lora_cfg = {"enable_lora": True, "lora_rank": 2, "lora_alpha": 4.0}
    frozen_base_filter = nnx.All(nnx.Param, nnx.Not(nnx.LoRAParam))

    with tempfile.TemporaryDirectory() as tmp_dir, jax.debug_nans(True):
      ga1_lora_upd, trainer_ga1 = _run_sft_steps(
          tmp_dir,
          "lora_ga1",
          [full_batch],
          ga_steps=1,
          steps=1,
          wrt=nnx.LoRAParam,
          unchanged_filter=frozen_base_filter,
          lora=lora_cfg,
          sharding_tolerance=0.1,
      )
      ga2_lora_upd, trainer_ga2 = _run_sft_steps(
          tmp_dir,
          "lora_ga2",
          [mb0, mb1],
          ga_steps=2,
          steps=1,
          wrt=nnx.LoRAParam,
          unchanged_filter=frozen_base_filter,
          lora=lora_cfg,
          sharding_tolerance=0.1,
      )

    _assert_tree_finite(ga2_lora_upd)
    self.assertGreater(float(np.linalg.norm(_flat_arrays(ga1_lora_upd))), 0.0)
    self.assertLess(_rel_l2(ga2_lora_upd, ga1_lora_upd), 1e-4)
    ga1_loss = float(trainer_ga1.metrics_logger.get_metric_history(trainer_ga1.metrics_prefix, "loss", "train")[0])
    ga2_loss = float(trainer_ga2.metrics_logger.get_metric_history(trainer_ga2.metrics_prefix, "loss", "train")[0])
    self.assertAlmostEqual(ga2_loss, ga1_loss, delta=1e-4 * abs(ga1_loss))


class TrainSFTMoEGradientAccumulationTest(unittest.TestCase):
  """Separate stateless MoE GA test class verifying real auxiliary-loss weighting and NaN safety."""

  def test_gradient_accumulation_moe_aux_loss_and_zero_token_no_nans(self):
    """MoE load-balance loss with GA=2 matches GA=1 across zero-token and all-zero steps."""
    mb = max(2, jax.device_count())
    all_pad_zero = _make_sft_batch([[] for _ in range(mb)], seed=10)
    prompt_only_zero = _make_sft_batch([[(16, 0)] for _ in range(mb)], seed=11)
    active_batch = _make_sft_batch([[(30, 26)] for _ in range(mb)], seed=12)
    moe_cfg = {
        "decoder_block": "mixtral",
        "num_experts": 2,
        "num_experts_per_tok": 1,
        "base_moe_mlp_dim": 32,
        "load_balance_loss_weight": 0.5,
        "megablox": False,
        "sharding_tolerance": 0.1,
    }

    with tempfile.TemporaryDirectory() as tmp_dir, jax.debug_nans(True):
      ga1_cfg = _build_sft_config(tmp_dir, "moe_ga1", [active_batch], ga_steps=1, steps=1, **moe_cfg)
      with mock.patch.object(post_train_hooks, "create_data_iterator", return_value=(iter([active_batch]), None)):
        trainer_ga1, mesh_ga1 = train_sft.setup_trainer_state(ga1_cfg)
      ga1_before = jax.tree.map(np.asarray, nnx.to_pure_dict(nnx.state(trainer_ga1.model, nnx.Param)))
      with jax.set_mesh(mesh_ga1), logical_axis_rules(ga1_cfg.logical_axis_rules):
        train_step_ga1, _ = trainer_ga1.jit_train_and_eval_step(cache_nnx_graph=False)
        sharded_active = tunix_sharding_utils.shard_input(active_batch, trainer_ga1.config.data_sharding_axis)
        ga1_out_val, ga1_aux, _ = train_step_ga1(sharded_active, is_update_step=jnp.array(True, dtype=jnp.bool_))
      ga1_after = jax.tree.map(np.asarray, nnx.to_pure_dict(nnx.state(trainer_ga1.model, nnx.Param)))
      ga1_upd = jax.tree.map(lambda a, b: a - b, ga1_after, ga1_before)
      ga1_loss = float(np.asarray(ga1_out_val))

      ga2_upd, trainer_ga2 = _run_sft_steps(
          tmp_dir,
          "moe_ga2",
          [all_pad_zero, prompt_only_zero, all_pad_zero, active_batch],
          ga_steps=2,
          steps=2,
          **moe_cfg,
      )

    self.assertGreater(float(np.asarray(ga1_aux["moe_lb_loss"])), 0.0)
    self.assertEqual(trainer_ga2.train_steps, 2)
    _assert_tree_finite(ga2_upd)
    self.assertGreater(float(np.linalg.norm(_flat_arrays(ga1_upd))), 0.0)
    self.assertLess(_rel_l2(ga2_upd, ga1_upd), 1e-4)

    ga2_losses = trainer_ga2.metrics_logger.get_metric_history(trainer_ga2.metrics_prefix, "loss", "train")
    ga2_norms = trainer_ga2.metrics_logger.get_metric_history(trainer_ga2.metrics_prefix, "grad_norm", "train")
    self.assertEqual(float(ga2_losses[0]), 0.0)
    self.assertAlmostEqual(float(ga2_losses[1]), ga1_loss, delta=1e-4 * abs(ga1_loss))
    self.assertEqual(float(ga2_norms[0]), 0.0)
    self.assertGreater(float(ga2_norms[1]), 0.0)


if __name__ == "__main__":
  absltest.main()
