# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Unit tests for `RLTrainingEngine` and Tunix integration."""

# pylint: disable=protected-access

import dataclasses
import functools
import inspect
import os
import types
from typing import Any, NamedTuple
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
from flax import nnx
from flax import struct
import jax
import jax.numpy as jnp
from maxtext.configs import pyconfig
from maxtext.integration.tunix import tunix_adapter
from maxtext.optimizers import optimizers
from maxtext.training_engine import base_engine
from maxtext.training_engine import base_engine_compile
from maxtext.training_engine import checkpointing
from maxtext.training_engine import engine_types
from maxtext.training_engine import metrics as metrics_module
from maxtext.training_engine import pretrain_engine
from maxtext.training_engine import rl_engine
from maxtext.utils import max_utils
from maxtext.utils import maxtext_utils
from maxtext.utils import model_creation_utils
from maxtext.utils import train_utils
from tests.utils.test_helpers import get_test_config_path
import numpy as np
import optax
import pytest
from tunix.rl import common as rl_common
from tunix.rl.algo import algo_core
from tunix.rl.algo import algorithm_config
from tunix.rl.common import datatypes
from tunix.rl.train import abstract_trainer
from tunix.sft import utils as sft_utils

pytestmark = [pytest.mark.post_training]


class DummyNNXModel(nnx.Module):

  def __init__(self):
    self.weights = nnx.Param(jnp.array([1.0, 2.0]))


@struct.dataclass(frozen=True, kw_only=True)
class DummyPayload(datatypes.TrainerPayload):
  token_ids: Any = dataclasses.field(default_factory=lambda: jnp.ones((2, 2)))
  token_mask: Any = dataclasses.field(default_factory=lambda: jnp.ones((2, 2)))
  pad_id: int = struct.field(pytree_node=False, default=0)
  temperature: float = struct.field(pytree_node=False, default=1.0)
  metadata: dict[str, Any] = struct.field(pytree_node=False, default_factory=dict)


@struct.dataclass
class _StructuredWeightedMetric(sft_utils.WeightedMetric):
  """WeightedMetric subclass storing Chan Pearson statistics of shape (3,)."""

  @classmethod
  def from_arrays(cls, x: np.ndarray, y: np.ndarray, *, min_denom: float = 1e-12) -> "_StructuredWeightedMetric":
    """Builds the Chan sufficient statistics of one micro-batch of `(x, y)` pairs."""
    n = float(len(x))
    if n == 0.0:
      return cls(  # pylint: disable=unexpected-keyword-arg
          unreduced_sum=jnp.zeros((3,), dtype=jnp.float32),
          denominator=jnp.zeros((3,), dtype=jnp.float32),
          min_denom=min_denom,
      )
    mx = float(np.mean(x))
    my = float(np.mean(y))
    dx = x - mx
    dy = y - my
    return cls(  # pylint: disable=unexpected-keyword-arg
        unreduced_sum=jnp.asarray(
            [
                float(np.sum(dx * dy)),
                float(np.sum(dx * dx)),
                float(np.sum(dy * dy)),
            ],
            jnp.float32,
        ),
        denominator=jnp.asarray([n, mx, my], jnp.float32),
        min_denom=min_denom,
    )

  def reduce_stacked(self) -> float:
    """Combines per-microbatch (M, 3) statistics via Chan's parallel formula."""
    sums = np.atleast_2d(np.asarray(self.unreduced_sum, dtype=np.float64))
    denoms = np.atleast_2d(np.asarray(self.denominator, dtype=np.float64))
    ns, mean_xs, mean_ys = denoms[:, 0], denoms[:, 1], denoms[:, 2]
    total_n = float(ns.sum())
    if total_n <= 0.0:
      return 0.0
    gx = float((ns * mean_xs).sum() / total_n)
    gy = float((ns * mean_ys).sum() / total_n)
    dx = mean_xs - gx
    dy = mean_ys - gy
    total_c_xy = float(sums[:, 0].sum() + (ns * dx * dy).sum())
    total_c_xx = float(sums[:, 1].sum() + (ns * dx * dx).sum())
    total_c_yy = float(sums[:, 2].sum() + (ns * dy * dy).sum())
    denom = float(np.sqrt(max(total_c_xx * total_c_yy, 0.0)))
    if self.eps is not None:
      denom += self.eps
    if self.min_denom is not None:
      denom = max(denom, self.min_denom)
    return total_c_xy / denom if denom else 0.0


@struct.dataclass
class _MaxTextWeightedMetricSubclass(engine_types.WeightedMetric):
  """MaxText WeightedMetric subclass with an extra static field for preservation checks."""

  tag: str = struct.field(default="maxtext", pytree_node=False)

  def custom_summary(self) -> float:
    return float(np.asarray(self.unreduced_sum).sum())


class _NamedTupleWeightedMetric(NamedTuple):
  """Non-dataclass WeightedMetricLike implementation (should be rejected by structural check)."""

  unreduced_sum: jax.Array
  denominator: jax.Array
  eps: float | None = None
  min_denom: float | None = None

  def compute(self) -> jax.Array:
    return self.unreduced_sum / self.denominator


class _PlainClassWeightedMetric:
  """Plain Python object implementing WeightedMetricLike without @dataclass."""

  def __init__(self, unreduced_sum: jax.Array, denominator: jax.Array):
    self.unreduced_sum = unreduced_sum
    self.denominator = denominator
    self.eps = None
    self.min_denom = None

  def compute(self) -> jax.Array:
    return self.unreduced_sum / self.denominator


@dataclasses.dataclass
class _NonInitWeightedMetric:
  """Dataclass whose `unreduced_sum` is `init=False`, incompatible with `dataclasses.replace`."""

  denominator: jax.Array
  unreduced_sum: jax.Array = dataclasses.field(init=False, default_factory=lambda: jnp.array(1.0))
  eps: float | None = None
  min_denom: float | None = None

  def compute(self) -> jax.Array:
    return self.unreduced_sum / self.denominator


@struct.dataclass
class _StandaloneCustomWeightedMetric:
  """Custom dataclass implementing WeightedMetricLike without inheriting from WeightedMetric."""

  unreduced_sum: jax.Array
  denominator: jax.Array
  eps: float | None = struct.field(default=None, pytree_node=False)
  min_denom: float | None = struct.field(default=None, pytree_node=False)

  def compute(self) -> jax.Array:
    return self.unreduced_sum / self.denominator


class RLTrainingEngineTest(parameterized.TestCase):
  """RL and Tunix-integration unit tests for `RLTrainingEngine`."""

  def setUp(self):
    """Sets up test dependencies and mocks."""
    super().setUp()
    self.mock_config = self.setup_config()
    dummy_mesh = jax.sharding.Mesh(
        maxtext_utils.create_device_mesh(self.mock_config),
        self.mock_config.mesh_axes,
    )
    dummy_model = DummyNNXModel()
    # `create_training_optimizer` returns `(schedule, tx)` where `tx` is a raw optax
    # GradientTransformation; the engine wraps it in an nnx.Optimizer itself. Returning
    # an already-wrapped nnx.Optimizer here would make the engine wrap it twice.
    patcher = mock.patch.object(
        train_utils,
        "create_training_optimizer",
        return_value=(lambda step: jnp.array(0.001), optax.sgd(0.01)),
    )
    self.addCleanup(patcher.stop)
    patcher.start()

    # These tests always construct the engine without a mesh, and `from_pretrained`
    # returns `(model, model.mesh)` in that case -- it enters `with mesh:` before
    # returning, so the mesh it hands back is never None. (It returns a bare model
    # only when the caller supplies a mesh, which no test here does.)
    from_pretrained_patcher = mock.patch.object(
        model_creation_utils,
        "from_pretrained",
        return_value=(dummy_model, dummy_mesh),
    )
    self.addCleanup(from_pretrained_patcher.stop)
    self.mock_from_pretrained = from_pretrained_patcher.start()

  def setup_config(self, enable_checkpointing: bool = False, **kwargs):
    """Sets up a MaxText config via pyconfig.initialize."""
    overrides = {
        "model_name": "llama3.1-8b",
        "run_name": "test_run",
        "base_output_directory": self.create_tempdir().full_path,
        "init_weights_seed": 42,
        "micro_batch_size_to_train_on": 2,
        "gradient_accumulation_steps": 1,
        "enable_dropout": False,
        "record_internal_nn_metrics": False,
        "enable_tensorboard": False,
        "tensorboard_dir": self.create_tempdir().full_path,
        "skip_jax_distributed_system": True,
        "enable_checkpointing": enable_checkpointing,
        "profiler_steps": 0,
    }
    if enable_checkpointing:
      overrides.update(
          {
              "checkpoint_dir": self.create_tempdir().full_path,
              "checkpoint_period": 1,
              "max_num_checkpoints_to_keep": 10,
              "async_checkpointing": False,
          }
      )
    overrides.update(kwargs)
    return pyconfig.initialize([None, get_test_config_path()], **overrides)

  def _mock_orbax_manager(self, engine, latest_step=None):
    """Installs a mock Orbax `training.Checkpointer` and returns it."""
    if engine._checkpoint_manager._checkpoint_manager is not None:
      engine._checkpoint_manager._checkpoint_manager.close()
    mock_orbax_mgr = mock.MagicMock()
    mock_orbax_mgr.latest = mock.MagicMock(step=latest_step) if latest_step is not None else None
    mock_orbax_mgr.checkpoints = [mock.MagicMock(step=latest_step)] if latest_step is not None else []
    mock_orbax_mgr.should_save.return_value = True
    mock_orbax_mgr.save_checkpointables.return_value = True
    mock_orbax_mgr.save_checkpointables_async.return_value = mock.MagicMock()
    engine._checkpoint_manager._checkpoint_manager = mock_orbax_mgr
    return mock_orbax_mgr

  def _mock_saved_checkpoint(
      self, mock_orbax_mgr, checkpointables=("model_params", "optimizer_state"), custom_metadata=None
  ):
    """Makes the mock checkpointer report a checkpoint holding `checkpointables` and `custom_metadata`."""
    saved = mock.MagicMock()
    saved.metadata = {name: {} for name in checkpointables}
    saved.custom_metadata = {} if custom_metadata is None else custom_metadata
    mock_orbax_mgr.checkpointables_metadata.return_value = saved

  def test_adapter_wrap_requires_pad_id_and_mesh(self):
    """Without a pad id the adapter silently corrupts log-probs, so it must be enforced."""
    mesh = jax.sharding.Mesh(
        maxtext_utils.create_device_mesh(self.mock_config),
        self.mock_config.mesh_axes,
    )
    with self.assertRaisesRegex(ValueError, "tokenizer_pad_id"):
      rl_engine.RLTrainingEngine(self.mock_config, mesh=mesh, wrap_with_tunix_adapter=True)
    with self.assertRaisesRegex(ValueError, "mesh"):
      rl_engine.RLTrainingEngine(self.mock_config, mesh=None, wrap_with_tunix_adapter=True, tokenizer_pad_id=0)

  def test_max_text_trainer_instantiation_with_pyconfig(self):
    self.assertTrue(issubclass(rl_engine.RLTrainingEngine, base_engine.BaseTrainingEngine))
    self.assertTrue(issubclass(pretrain_engine.PreTrainingEngine, base_engine.BaseTrainingEngine))
    implemented_on_base = {
        "from_configs",
        "model",
        "optimizer",
        "state",
        "mesh",
        "learning_rate_schedule",
        "train_step",
        "micro_step_count",
        "total_micro_steps",
        "has_accumulated_grads",
        "reset_accumulation",
        "with_loss_fn",
        "with_fwd_only_fn",
        "compile",
        "compile_kernels",
        "fwd_bwd",
        "update",
        "eval_context",
        "eval_step",
        "fwd_only",
        "save_checkpoint",
        "restore_checkpoint",
    }
    writable_base_props = {"model", "optimizer", "state", "train_step"}
    for name, member in base_engine.BaseTrainingEngine.__dict__.items():
      if name.startswith("_"):
        continue
      if name in implemented_on_base:
        self.assertNotIn(
            name,
            rl_engine.RLTrainingEngine.__dict__,
            msg=f"RLTrainingEngine should inherit BaseTrainingEngine.{name}",
        )
        if isinstance(member, property):
          self.assertEqual(member.fset is not None, name in writable_base_props, msg=name)
        continue
      self.assertIn(
          name,
          rl_engine.RLTrainingEngine.__dict__,
          msg=f"RLTrainingEngine must override BaseTrainingEngine.{name}",
      )
      child_member = rl_engine.RLTrainingEngine.__dict__[name]
      if isinstance(member, property):
        self.assertIsInstance(child_member, property, msg=name)
        self.assertEqual(member.fset is not None, child_member.fset is not None, msg=name)
      elif callable(getattr(base_engine.BaseTrainingEngine, name)):
        parent_sig = inspect.signature(getattr(base_engine.BaseTrainingEngine, name))
        child_sig = inspect.signature(getattr(rl_engine.RLTrainingEngine, name))
        self.assertEqual(
            [(p.name, p.kind, p.default) for p in parent_sig.parameters.values()],
            [(p.name, p.kind, p.default) for p in child_sig.parameters.values()],
            msg=f"Signature drift for BaseTrainingEngine.{name}",
        )
    for name in (
        "with_gen_model_input_fn",
        "record_metrics",
        "get_metrics",
        "set_target_state",
        "set_target_metadata",
        "set_rollout_mesh_shapes",
        "prepare_weight_sync",
        "release_weight_sync",
    ):
      self.assertIn(name, rl_engine.RLTrainingEngine.__dict__, msg=f"RLTrainingEngine must define {name}")
    for name in base_engine_compile.AbstractMaxTextEngine.__dict__:
      if name.startswith("_") or not hasattr(base_engine.BaseTrainingEngine, name):
        continue
      base_sig = inspect.signature(getattr(base_engine.BaseTrainingEngine, name))
      abstract_sig = inspect.signature(getattr(base_engine_compile.AbstractMaxTextEngine, name))
      self.assertEqual(
          [(p.name, p.kind, p.default) for p in base_sig.parameters.values()],
          [(p.name, p.kind, p.default) for p in abstract_sig.parameters.values()],
          msg=f"Signature drift for AbstractMaxTextEngine.{name}",
      )
    t = rl_engine.RLTrainingEngine(self.mock_config)
    self.assertIsInstance(t, base_engine.BaseTrainingEngine)
    self.assertIsInstance(t, rl_engine.RLTrainingEngine)
    t.with_loss_fn(
        lambda *args, **kwargs: (
            sft_utils.WeightedMetric(unreduced_sum=jnp.array(0.5), denominator=jnp.array(1.0)),
            {},
        )
    )
    self.mock_from_pretrained.assert_called_once()

    for step in range(2):
      self.assertEqual(t.train_step, step)
      payload = DummyPayload(
          token_ids=jnp.ones((2, 2)),
          token_mask=jnp.ones((2, 2)),
      )
      t.compile(payload)
      self.assertTrue(t._compiled)
      t.fwd_bwd(payload)
      self.assertEqual(t._micro_step_count, 1)
      t.update()
      self.assertEqual(t._micro_step_count, 0)
      self.assertIsNone(t._accumulated_grads)
    self.assertEqual(t.train_step, 2)

  def test_gradient_norm_is_over_the_accumulated_normalized_gradient(self):
    """Pins down *which* gradient is normed once accumulation no longer means-of-means.

    `test_gradient_norm_is_recorded_every_step` already covers the norm existing with
    `skip_step_on_spikes` off, on a single micro-batch. Two micro-batches here, so the value
    can only come out right if the norm is taken over the accumulated sum after its single
    division by the accumulated denominator: a norm over either micro-batch's own gradient
    reads sqrt(2), and one taken before the division reads 4x this. The micro-batches are
    uniform, so this does not separate sum/sum from mean-of-means -- §3 of the parity write-up
    is where that distinction is measured.
    """
    self.assertFalse(self.mock_config.skip_step_on_spikes)
    t = rl_engine.RLTrainingEngine(self.mock_config)
    # d(unreduced_sum)/dw is 1.0 per element, so two micro-batches accumulate [2.0, 2.0]
    # against a denominator of 8.0 -> [0.25, 0.25], whose l2 norm is sqrt(2 * 0.25**2).
    t.with_loss_fn(
        lambda model, *_args, **_kwargs: (
            sft_utils.WeightedMetric(
                unreduced_sum=jnp.sum(model.weights.value),
                denominator=jnp.array(4.0),
            ),
            {},
        )
    )
    payload = DummyPayload()
    t.fwd_bwd(payload)
    t.fwd_bwd(payload)
    t.update()

    metrics = t.get_metrics(clear_cache=True)
    self.assertIn("gradient_norm", metrics.scalar_metrics)
    recorded = np.asarray(metrics.scalar_metrics["gradient_norm"]).reshape(-1)
    self.assertEqual(recorded.shape, (1,), "one norm per update, not one per micro-batch")
    np.testing.assert_allclose(recorded[0], np.sqrt(2 * 0.25**2), rtol=1e-5)

  def test_trainable_parameters_mask_freezes_updates_and_isolates_grad_norm(self):
    """trainable_parameters_mask freezes specified parameters and isolates grad_norm."""

    class MoEModel(nnx.Module):

      def __init__(self):
        self.router_gate = nnx.Param(jnp.array([10.0, 10.0]))
        self.weights = nnx.Param(jnp.array([1.0, 2.0]))

    moe_model = MoEModel()
    dummy_mesh = jax.sharding.Mesh(maxtext_utils.create_device_mesh(self.mock_config), self.mock_config.mesh_axes)
    self.mock_from_pretrained.return_value = (moe_model, dummy_mesh)

    config = self.setup_config(trainable_parameters_mask=["^(?!.*router_gate).*"])
    base_opt = optax.sgd(0.1)
    tx = optimizers.apply_trainable_parameters_mask(base_opt, config)

    with mock.patch.object(train_utils, "create_training_optimizer", return_value=(lambda s: 0.1, tx)):
      t = rl_engine.RLTrainingEngine(config)

      t.with_loss_fn(
          lambda model, *_args, **_kwargs: (
              sft_utils.WeightedMetric(
                  unreduced_sum=jnp.sum(model.weights.get_value()) + 5.0 * jnp.sum(model.router_gate.get_value()),
                  denominator=jnp.array(1.0),
              ),
              {},
          )
      )
      payload = DummyPayload()
      t.compile(payload)
      t.fwd_bwd(payload)
      t.update()

      np.testing.assert_allclose(np.asarray(t.model.router_gate.get_value()), [10.0, 10.0])
      self.assertFalse(np.allclose(np.asarray(t.model.weights.get_value()), [1.0, 2.0]))

      metrics = t.get_metrics(clear_cache=True)
      recorded_norm = float(np.asarray(metrics.scalar_metrics["gradient_norm"]).reshape(-1)[0])
      # Without masking, the norm would include router_gate: sqrt(1^2 + 1^2 + 5^2 + 5^2) = sqrt(52) = 7.211.
      # With masking, it reflects only the weights (around sqrt(2) = 1.414).
      self.assertIsNotNone(t._freeze_mask)
      self.assertLess(recorded_norm, 2.0)
      self.assertGreater(recorded_norm, 0.0)

  def test_save_checkpoint_writes_only_the_model_and_optimizer(self):
    t = rl_engine.RLTrainingEngine(self.setup_config(enable_checkpointing=True))
    mock_orbax_mgr = self._mock_orbax_manager(t)
    # Recorded metrics are logged, not checkpointed.
    t.record_metrics("loss", jnp.array(1.5))

    t.save_checkpoint(metadata=None)

    mock_orbax_mgr.save_checkpointables.assert_called_once()
    self.assertEqual(
        set(mock_orbax_mgr.save_checkpointables.call_args.args[1]),
        {"model_params", "optimizer_state"},
    )

  def test_save_checkpoint_drains_inflight_throttler(self):
    mock_config = self.setup_config(enable_checkpointing=True)
    t = rl_engine.RLTrainingEngine(mock_config)
    mock_orbax_mgr = self._mock_orbax_manager(t)

    # Add a dummy item to the throttler queue.
    dummy_computation = jnp.array(1.0)
    t._throttler.add_computation(computation=dummy_computation, metrics=None)
    self.assertEqual(t._throttler._inflight_queue.qsize(), 1)

    t.save_checkpoint(metadata={"step": 10})

    # Checkpoint should be saved and throttler queue should be drained.
    mock_orbax_mgr.save_checkpointables.assert_called_once()
    self.assertTrue(t._throttler._inflight_queue.empty())

  def test_save_checkpoint_declined_step_skips_throttler_and_log(self):
    """A declined step does not drain the throttler, place state, or log a save."""
    t = rl_engine.RLTrainingEngine(self.setup_config(enable_checkpointing=True))
    mock_orbax_mgr = self._mock_orbax_manager(t)
    mock_orbax_mgr.should_save.return_value = False
    t._throttler.wait_for_all = mock.MagicMock()

    with mock.patch.object(t, "_refresh_pure_state") as refresh_state:
      with self.assertNoLogs(level="INFO"):
        t.save_checkpoint(metadata={"step": 5})

    mock_orbax_mgr.should_save.assert_called_once_with(5)
    t._throttler.wait_for_all.assert_not_called()
    refresh_state.assert_not_called()
    mock_orbax_mgr.save_checkpointables.assert_not_called()

  def test_restore_discards_what_the_engine_accumulated_before(self):
    t = rl_engine.RLTrainingEngine(self.setup_config(enable_checkpointing=True))
    mock_orbax_mgr = self._mock_orbax_manager(t, latest_step=10)
    self._mock_saved_checkpoint(mock_orbax_mgr)
    dummy_model = DummyNNXModel()
    dummy_opt = nnx.Optimizer(dummy_model, optax.sgd(0.01), wrt=nnx.Param)
    mock_orbax_mgr.load_checkpointables.return_value = {
        "model_params": nnx.state(dummy_model),
        "optimizer_state": nnx.state(dummy_opt, nnx.optimizer.OptState),
    }
    # A step in progress when the restore is called.
    t.record_metrics("loss", jnp.array(1.5))
    t._micro_step_count = 2
    t._accumulated_grads = {"params": {"w": jnp.array([0.5, 0.5])}}
    t._accumulated_denominator = jnp.float32(4.0)
    t._cached_losses.append(jnp.array(1.5))
    t._compiled_fwd_only = mock.MagicMock()
    t._compiled_fwd_only_signature = ("sig",)

    t.restore_checkpoint(step=10)

    self.assertEqual((t.train_step, t.micro_step_count), (10, 0))
    self.assertIsNone(t._accumulated_grads)
    self.assertIsNone(t._accumulated_denominator)
    self.assertEmpty(t._cached_losses)
    self.assertIsNone(t._compiled_fwd_only)
    self.assertIsNone(t._compiled_fwd_only_signature)
    self.assertEmpty(t._metrics_recorder.get_metrics_history(clear_cache=False))

  def test_restore_checkpoint_drains_pending_save_and_throttler_in_order(self):
    t = rl_engine.RLTrainingEngine(self.setup_config(enable_checkpointing=True))
    mock_orbax_mgr = self._mock_orbax_manager(t, latest_step=10)
    self._mock_saved_checkpoint(mock_orbax_mgr)
    dummy_model = DummyNNXModel()
    dummy_opt = nnx.Optimizer(dummy_model, optax.sgd(0.01), wrt=nnx.Param)
    load_return = {
        "model_params": nnx.state(dummy_model),
        "optimizer_state": nnx.state(dummy_opt, nnx.optimizer.OptState),
    }

    events: list[str] = []
    mock_orbax_mgr.wait.side_effect = lambda: events.append("wait")
    orig_get_latest = t._checkpoint_manager.get_latest_step
    orig_throttler_wait = t._throttler.wait_for_all
    orig_settle = t._settle_state

    def _get_latest():
      events.append("get_latest_step")
      return orig_get_latest()

    def _throttler_wait():
      events.append("throttler_wait")
      return orig_throttler_wait()

    def _settle():
      events.append("settle_state")
      return orig_settle()

    def _load(*args, **kwargs):
      del args, kwargs
      events.append("load_checkpointables")
      return load_return

    mock_orbax_mgr.load_checkpointables.side_effect = _load
    t._throttler.add_computation(computation=jnp.array(1.0), metrics=None)

    with (
        mock.patch.object(t._checkpoint_manager, "get_latest_step", side_effect=_get_latest),
        mock.patch.object(t._throttler, "wait_for_all", side_effect=_throttler_wait),
        mock.patch.object(t, "_settle_state", side_effect=_settle),
    ):
      t.restore_checkpoint()

    self.assertEqual(mock_orbax_mgr.wait.call_count, 1)
    self.assertEqual(
        events[:5],
        ["wait", "get_latest_step", "throttler_wait", "settle_state", "load_checkpointables"],
    )
    self.assertTrue(t._throttler._inflight_queue.empty())

    # Direct CheckpointManager.restore_checkpoint drains any pending async save once before resolving.
    events.clear()
    mock_orbax_mgr.wait.reset_mock()
    with mock.patch.object(t._checkpoint_manager, "get_latest_step", side_effect=_get_latest):
      restored_step, _ = t._checkpoint_manager.restore_checkpoint(
          checkpointing.CheckpointState(model=t.model, optimizer=t.optimizer)
      )
    self.assertEqual(restored_step, 10)
    self.assertEqual(mock_orbax_mgr.wait.call_count, 1)
    self.assertEqual(events, ["wait", "get_latest_step", "load_checkpointables"])

  def test_restore_checkpoint_clears_staged_state_only_on_success(self):
    sentinel_meta = [mock.MagicMock()]

    def _prime(engine):
      engine._last_staged_step = 5
      engine._last_staged_delta_key = (11, 10)
      engine._staged_metadata = sentinel_meta
      engine._throttler.add_computation(computation=jnp.array(1.0), metrics=None)

    # Disabled checkpointing: no-op preserves staged state and skips throttler drain.
    disabled = rl_engine.RLTrainingEngine(self.mock_config)
    _prime(disabled)
    self.assertIsNone(disabled.restore_checkpoint())
    self.assertEqual(disabled._last_staged_step, 5)
    self.assertEqual(disabled._last_staged_delta_key, (11, 10))
    self.assertIs(disabled._staged_metadata, sentinel_meta)
    self.assertEqual(disabled._throttler._inflight_queue.qsize(), 1)

    # Enabled with no checkpoint on disk: no-op preserves staged state and skips throttler drain.
    empty = rl_engine.RLTrainingEngine(self.setup_config(enable_checkpointing=True))
    _ = self._mock_orbax_manager(empty, latest_step=None)
    _prime(empty)
    self.assertIsNone(empty.restore_checkpoint())
    self.assertEqual(empty._last_staged_step, 5)
    self.assertEqual(empty._last_staged_delta_key, (11, 10))
    self.assertIs(empty._staged_metadata, sentinel_meta)
    self.assertEqual(empty._throttler._inflight_queue.qsize(), 1)

    # Restore failure preserves staged state; subsequent success clears it.
    t = rl_engine.RLTrainingEngine(self.setup_config(enable_checkpointing=True))
    mock_orbax_mgr = self._mock_orbax_manager(t, latest_step=5)
    self._mock_saved_checkpoint(mock_orbax_mgr)
    mock_orbax_mgr.load_checkpointables.side_effect = OSError("corrupt shard")
    _prime(t)
    with self.assertRaisesRegex(checkpointing.CheckpointRestoreError, "corrupt shard"):
      t.restore_checkpoint(step=5)
    self.assertEqual(t._last_staged_step, 5)
    self.assertEqual(t._last_staged_delta_key, (11, 10))
    self.assertIs(t._staged_metadata, sentinel_meta)

    mock_orbax_mgr.load_checkpointables.side_effect = None
    mock_orbax_mgr.load_checkpointables.return_value = {
        "model_params": nnx.state(t.model),
        "optimizer_state": nnx.state(t.optimizer, nnx.optimizer.OptState),
    }
    t.restore_checkpoint(step=5)
    self.assertIsNone(t._last_staged_step)
    self.assertIsNone(t._last_staged_delta_key)
    self.assertIsNone(t._staged_metadata)

  def test_record_and_get_metrics(self):
    t = rl_engine.RLTrainingEngine(self.mock_config)
    # Record WeightedMetric
    t.record_metrics(
        name="loss",
        metric=sft_utils.WeightedMetric(unreduced_sum=jnp.array(20.0), denominator=jnp.array(4.0)),
    )
    t.record_metrics(
        name="loss",
        metric=sft_utils.WeightedMetric(unreduced_sum=jnp.array(30.0), denominator=jnp.array(6.0)),
    )

    # Record scalar
    t.record_metrics(
        name="lr",
        metric=0.002,
        aggregation_fn=lambda x: np.round(np.asarray(x), 4),
    )

    step0_metrics: Any = t.get_metrics(clear_cache=True)
    self.assertIsInstance(step0_metrics, engine_types.MetricsBuffer)
    self.assertIs(type(step0_metrics.mode), str)
    self.assertIn("loss", step0_metrics.weighted_metrics)
    self.assertIsInstance(step0_metrics.weighted_metrics["loss"].unreduced_sum, np.ndarray)
    self.assertIsInstance(step0_metrics.weighted_metrics["loss"].denominator, np.ndarray)
    np.testing.assert_array_equal(
        step0_metrics.weighted_metrics["loss"].unreduced_sum,
        jnp.array([20.0, 30.0]),
    )
    np.testing.assert_array_equal(
        step0_metrics.weighted_metrics["loss"].denominator,
        jnp.array([4.0, 6.0]),
    )
    self.assertIn("lr", step0_metrics.scalar_metrics)
    self.assertIsInstance(step0_metrics.scalar_metrics["lr"], np.ndarray)
    np.testing.assert_array_equal(step0_metrics.scalar_metrics["lr"], jnp.array([0.002]))
    self.assertIn("lr", step0_metrics.aggregation_fns)
    self.assertEqual(step0_metrics.aggregation_fns["lr"](jnp.array([0.002])), 0.002)

  def test_metrics_recorder_buffers_in_python_list_until_flushed(self):
    recorder = metrics_module.MetricsRecorder()
    # Passing metric=None is a safe no-op.
    recorder.buffer_metrics(train_step=0, name="ignored", metric=None)
    self.assertEmpty(recorder._metrics_buffer)

    recorder.buffer_metrics(
        train_step=0,
        name="loss",
        metric=sft_utils.WeightedMetric(unreduced_sum=jnp.array(10.0), denominator=jnp.array(2.0)),
    )
    recorder.buffer_metrics(
        train_step=0,
        name="loss",
        metric=sft_utils.WeightedMetric(unreduced_sum=jnp.array(20.0), denominator=jnp.array(4.0)),
    )
    recorder.buffer_metrics(
        train_step=0,
        name="grad_norm",
        metric=jnp.array(1.5),
    )
    recorder.buffer_metrics(
        train_step=0,
        name="grad_norm",
        metric=jnp.array(2.5),
    )
    recorder.buffer_metrics(
        train_step=0,
        name="per_layer_norm",
        metric=jnp.array([1.0, 2.0]),
    )
    recorder.buffer_metrics(
        train_step=0,
        name="per_layer_norm",
        metric=jnp.array([3.0, 4.0]),
    )

    # Prior to flush, metrics are accumulated in Python lists with no device
    # array concatenation. Pending lists are keyed by the live buffer object.
    pending_key = id(recorder._metrics_buffer[-1])
    self.assertLen(recorder._pending_weighted[pending_key]["loss"], 2)
    self.assertLen(recorder._pending_scalar[pending_key]["grad_norm"], 2)
    self.assertLen(recorder._pending_scalar[pending_key]["per_layer_norm"], 2)
    self.assertEmpty(recorder._metrics_buffer[-1].weighted_metrics)
    self.assertEmpty(recorder._metrics_buffer[-1].scalar_metrics)

    step_buf = recorder.get_step_metrics(0)
    self.assertIsNotNone(step_buf)
    self.assertEmpty(recorder._pending_weighted)
    self.assertEmpty(recorder._pending_scalar)
    np.testing.assert_array_equal(
        step_buf.weighted_metrics["loss"].unreduced_sum,
        jnp.array([10.0, 20.0]),
    )
    np.testing.assert_array_equal(
        step_buf.weighted_metrics["loss"].denominator,
        jnp.array([2.0, 4.0]),
    )
    np.testing.assert_array_equal(
        step_buf.scalar_metrics["grad_norm"],
        jnp.array([1.5, 2.5]),
    )
    np.testing.assert_array_equal(
        step_buf.scalar_metrics["per_layer_norm"],
        jnp.array([1.0, 2.0, 3.0, 4.0]),
    )

    # Additional microbatches on the same step after a mid-step flush concatenate cleanly
    # with the already-materialized step buffer.
    recorder.buffer_metrics(
        train_step=0,
        name="loss",
        metric=sft_utils.WeightedMetric(unreduced_sum=jnp.array(30.0), denominator=jnp.array(6.0)),
    )
    recorder.buffer_metrics(
        train_step=0,
        name="grad_norm",
        metric=jnp.array(3.5),
    )
    step_buf_after = recorder.get_step_metrics(0)
    np.testing.assert_array_equal(
        step_buf_after.weighted_metrics["loss"].unreduced_sum,
        jnp.array([10.0, 20.0, 30.0]),
    )
    np.testing.assert_array_equal(
        step_buf_after.weighted_metrics["loss"].denominator,
        jnp.array([2.0, 4.0, 6.0]),
    )
    np.testing.assert_array_equal(
        step_buf_after.scalar_metrics["grad_norm"],
        jnp.array([1.5, 2.5, 3.5]),
    )

  def test_metrics_recorder_flushes_to_expected_layout(self):
    """A lone item keeps its shape (wrapped to at least 1D); multiple items are raveled and concatenated."""
    recorder = metrics_module.MetricsRecorder()
    # A once-per-step 2-D metric reaches its aggregation_fn with its shape; a second item
    # concatenates behind it, raveled.
    recorder.buffer_metrics(train_step=0, name="grid", metric=jnp.array([[1.0, 2.0], [3.0, 4.0]]))
    step_buf = recorder.get_step_metrics(0)
    self.assertEqual(step_buf.scalar_metrics["grid"].shape, (2, 2))
    np.testing.assert_array_equal(step_buf.scalar_metrics["grid"], [[1.0, 2.0], [3.0, 4.0]])
    recorder.buffer_metrics(train_step=0, name="grid", metric=jnp.array([[5.0, 6.0], [7.0, 8.0]]))
    step_buf = recorder.get_step_metrics(0)
    self.assertEqual(step_buf.scalar_metrics["grid"].shape, (8,))
    np.testing.assert_array_equal(step_buf.scalar_metrics["grid"], [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])

    # Weighted metrics with 1-D per-example sums flatten the same way and mix with 0-d ones.
    recorder.buffer_metrics(
        train_step=0,
        name="loss",
        metric=sft_utils.WeightedMetric(unreduced_sum=jnp.array([1.0, 2.0]), denominator=jnp.array([1.0, 1.0])),
    )
    recorder.buffer_metrics(
        train_step=0,
        name="loss",
        metric=sft_utils.WeightedMetric(unreduced_sum=jnp.array(3.0), denominator=jnp.array(1.0)),
    )
    step_buf = recorder.get_step_metrics(0)
    self.assertEqual(step_buf.weighted_metrics["loss"].unreduced_sum.shape, (3,))
    self.assertEqual(step_buf.weighted_metrics["loss"].denominator.shape, (3,))
    np.testing.assert_array_equal(step_buf.weighted_metrics["loss"].unreduced_sum, [1.0, 2.0, 3.0])

    # A lone 0-d item is still 1-D with one slot (asserted on `.shape`: assert_array_equal
    # accepts a 0-d array against shape (1,)).
    recorder.buffer_metrics(train_step=1, name="grad_norm", metric=jnp.array(0.5))
    step_buf = recorder.get_step_metrics(1)
    self.assertEqual(step_buf.scalar_metrics["grad_norm"].shape, (1,))

  def test_metrics_recorder_preserves_weighted_metric_subclass_and_stacks_axis0(
      self,
  ):
    """Subclasses retain their type and stack along axis 0 across flushes."""
    recorder = metrics_module.MetricsRecorder()
    x0 = np.array([0.1, 0.4, 0.7, 0.9], dtype=np.float64)
    y0 = np.array([0.12, 0.38, 0.72, 0.85], dtype=np.float64)
    recorder.buffer_metrics(
        train_step=0,
        name="corr",
        metric=_StructuredWeightedMetric.from_arrays(x0, y0),
    )

    step0 = recorder.get_step_metrics(0)
    self.assertIsNotNone(step0)
    stored0 = step0.weighted_metrics["corr"]
    self.assertIs(type(stored0), _StructuredWeightedMetric)
    self.assertEqual(stored0.unreduced_sum.shape, (1, 3))
    self.assertEqual(stored0.denominator.shape, (1, 3))
    self.assertEqual(stored0.min_denom, 1e-12)
    self.assertAlmostEqual(stored0.reduce_stacked(), float(np.corrcoef(x0, y0)[0, 1]), places=6)

    # Unequal micro-batches (including an empty 0-count micro-batch): single
    # flush and incremental mid-step flush produce identical (4, 3) statistics
    # matching global np.corrcoef.
    rng = np.random.default_rng(42)
    xs = [rng.uniform(0.01, 0.99, size=n) for n in (3, 17, 0, 11)]
    ys = [np.clip(x + rng.normal(0.0, 0.05, size=len(x)), 0.001, 0.999) for x in xs]
    items = [_StructuredWeightedMetric.from_arrays(x, y) for x, y in zip(xs, ys)]

    rec_all = metrics_module.MetricsRecorder()
    for item in items:
      rec_all.buffer_metrics(train_step=1, name="corr", metric=item)
    stored_all = rec_all.get_step_metrics(1).weighted_metrics["corr"]
    self.assertIs(type(stored_all), _StructuredWeightedMetric)
    self.assertEqual(stored_all.unreduced_sum.shape, (4, 3))
    self.assertEqual(stored_all.denominator.shape, (4, 3))

    rec_inc = metrics_module.MetricsRecorder()
    for item in items[:2]:
      rec_inc.buffer_metrics(train_step=1, name="corr", metric=item)
    mid = rec_inc.get_step_metrics(1).weighted_metrics["corr"]
    self.assertEqual(mid.unreduced_sum.shape, (2, 3))
    for item in items[2:]:
      rec_inc.buffer_metrics(train_step=1, name="corr", metric=item)
    stored_inc = rec_inc.get_step_metrics(1).weighted_metrics["corr"]
    self.assertIs(type(stored_inc), _StructuredWeightedMetric)
    self.assertEqual(stored_inc.unreduced_sum.shape, (4, 3))
    np.testing.assert_allclose(stored_inc.unreduced_sum, stored_all.unreduced_sum)
    np.testing.assert_allclose(stored_inc.denominator, stored_all.denominator)

    expected_r = float(np.corrcoef(np.concatenate(xs), np.concatenate(ys))[0, 1])
    self.assertAlmostEqual(stored_all.reduce_stacked(), expected_r, places=6)
    self.assertAlmostEqual(stored_inc.reduce_stacked(), expected_r, places=6)

  def test_metrics_recorder_rejects_mixing_weighted_metric_types_when_recorded(self):
    sample = _StructuredWeightedMetric.from_arrays(np.array([0.1, 0.9]), np.array([0.2, 0.8]))
    plain = sft_utils.WeightedMetric(unreduced_sum=jnp.array(1.0), denominator=jnp.array(1.0))
    recorder = metrics_module.MetricsRecorder()
    recorder.buffer_metrics(train_step=0, name="m", metric=sample, aggregation_fn=np.max)
    recorder.buffer_metrics(train_step=0, name="other", metric=plain)
    pending_key = id(recorder._metrics_buffer[-1])

    # A pending item of another type rejects the new item at the offending
    # `buffer_metrics` call, in both directions.
    with self.assertRaisesRegex(
        TypeError,
        r"previously recorded as _StructuredWeightedMetric, cannot record as WeightedMetric",
    ):
      recorder.buffer_metrics(train_step=0, name="m", metric=plain, aggregation_fn=np.min)
    with self.assertRaisesRegex(
        TypeError,
        r"previously recorded as WeightedMetric, cannot record as _StructuredWeightedMetric",
    ):
      recorder.buffer_metrics(train_step=0, name="other", metric=sample)

    # The rejected items left no trace, so the step's valid metrics still flush.
    self.assertLen(recorder._pending_weighted[pending_key]["m"], 1)
    self.assertLen(recorder._pending_weighted[pending_key]["other"], 1)
    step0 = recorder.get_step_metrics(0)
    self.assertIs(step0.aggregation_fns["m"], np.max)
    self.assertIs(type(step0.weighted_metrics["m"]), _StructuredWeightedMetric)
    self.assertEqual(step0.weighted_metrics["m"].unreduced_sum.shape, (1, 3))
    self.assertIs(type(step0.weighted_metrics["other"]), sft_utils.WeightedMetric)
    committed = step0.weighted_metrics["m"]

    # An already-flushed item of another type rejects the new item as well.
    with self.assertRaisesRegex(
        TypeError,
        r"previously recorded as _StructuredWeightedMetric, cannot record as WeightedMetric",
    ):
      recorder.buffer_metrics(train_step=0, name="m", metric=plain)
    self.assertEmpty(recorder._pending_weighted)
    self.assertIs(recorder.get_step_metrics(0).weighted_metrics["m"], committed)

  def test_metrics_recorder_rejects_subclass_shape_change_when_recorded(self):
    sample = _StructuredWeightedMetric.from_arrays(np.array([0.1, 0.9]), np.array([0.2, 0.8]))
    reshaped = _StructuredWeightedMetric(  # pylint: disable=unexpected-keyword-arg
        unreduced_sum=jnp.zeros((2,), dtype=jnp.float32),
        denominator=jnp.zeros((2,), dtype=jnp.float32),
    )
    recorder = metrics_module.MetricsRecorder()
    recorder.buffer_metrics(train_step=0, name="m", metric=sample)

    # Against a pending item, shapes are compared per micro-batch.
    with self.assertRaisesRegex(
        ValueError,
        r"unreduced_sum shape \(2,\) does not match the per-micro-batch shape \(3,\)",
    ):
      recorder.buffer_metrics(train_step=0, name="m", metric=reshaped)
    stored = recorder.get_step_metrics(0).weighted_metrics["m"]
    self.assertEqual(stored.unreduced_sum.shape, (1, 3))

    # Against the flushed entry, the leading micro-batch axis is ignored.
    with self.assertRaisesRegex(
        ValueError,
        r"unreduced_sum shape \(2,\) does not match the per-micro-batch shape \(3,\)",
    ):
      recorder.buffer_metrics(train_step=0, name="m", metric=reshaped)
    recorder.buffer_metrics(train_step=0, name="m", metric=sample)
    stored = recorder.get_step_metrics(0).weighted_metrics["m"]
    self.assertEqual(stored.unreduced_sum.shape, (2, 3))
    self.assertEqual(stored.denominator.shape, (2, 3))

  def test_metrics_recorder_keeps_same_id_buffers_apart(self):
    """Two history buffers with the same step id never share pending items.

    `buffer_metrics` opens a new buffer whenever the newest one has a different id, so
    recording for step 1, then 2, then 1 again yields three buffers with ids [1, 2, 1].
    Each buffer must hold its own distinct arrays, so pending lists are isolated per buffer instance.
    """
    recorder = metrics_module.MetricsRecorder()
    recorder.buffer_metrics(train_step=1, name="m", metric=1.0)
    recorder.buffer_metrics(train_step=2, name="m", metric=2.0)
    recorder.buffer_metrics(train_step=1, name="m", metric=3.0)

    history = recorder.get_metrics_history(clear_cache=False)
    self.assertEqual([b.id for b in history], [1, 2, 1])
    np.testing.assert_array_equal(history[0].scalar_metrics["m"], [1.0])
    np.testing.assert_array_equal(history[1].scalar_metrics["m"], [2.0])
    np.testing.assert_array_equal(history[2].scalar_metrics["m"], [3.0])
    self.assertEmpty(recorder._pending_scalar)

  def test_buffer_metrics_validates_metric_types_and_shapes(self):
    """buffer_metrics eagerly rejects non-numeric types and malformed WeightedMetrics."""
    recorder = metrics_module.MetricsRecorder()
    with self.assertRaisesRegex(
        TypeError,
        r"must be a JAX/NumPy array, numeric scalar, or WeightedMetric; got object",
    ):
      recorder.buffer_metrics(train_step=0, name="bad_obj", metric=object())

    with self.assertRaisesRegex(
        TypeError,
        r"must be a JAX/NumPy array, numeric scalar, or WeightedMetric; got str",
    ):
      recorder.buffer_metrics(train_step=0, name="bad_str", metric="non_numeric")

    with self.assertRaisesRegex(
        TypeError,
        r"unreduced_sum must be a JAX/NumPy array or numeric scalar, got str",
    ):
      recorder.buffer_metrics(
          train_step=0,
          name="bad_wm_sum",
          metric=sft_utils.WeightedMetric(unreduced_sum="bad", denominator=1.0),
      )

    with self.assertRaisesRegex(
        ValueError,
        r"unreduced_sum shape .* and denominator shape .* are incompatible",
    ):
      recorder.buffer_metrics(
          train_step=0,
          name="bad_wm_shape",
          metric=sft_utils.WeightedMetric(unreduced_sum=jnp.zeros((2, 3)), denominator=jnp.zeros((2, 4))),
      )

    self.assertEmpty(recorder._metrics_buffer)

    # bfloat16 scalars and WeightedMetrics are accepted (via jnp.issubdtype(..., jnp.floating)).
    recorder.buffer_metrics(train_step=0, name="bf16_scalar", metric=jnp.array(1.5, dtype=jnp.bfloat16))
    recorder.buffer_metrics(
        train_step=0,
        name="bf16_wm",
        metric=sft_utils.WeightedMetric(
            unreduced_sum=jnp.array(3.0, dtype=jnp.bfloat16),
            denominator=jnp.array(2.0, dtype=jnp.bfloat16),
        ),
    )
    history = recorder.get_metrics_history(clear_cache=True)
    self.assertLen(history, 1)
    np.testing.assert_allclose(history[0].scalar_metrics["bf16_scalar"], [1.5], rtol=1e-2)
    np.testing.assert_allclose(history[0].weighted_metrics["bf16_wm"].compute(), 1.5, rtol=1e-2)

  def test_buffer_metrics_rejects_mixing_scalar_and_weighted_metrics(self):
    """A metric cannot be recorded as both a scalar and a WeightedMetric in the same step."""
    recorder = metrics_module.MetricsRecorder()
    recorder.buffer_metrics(train_step=0, name="m", metric=1.0)
    with self.assertRaisesRegex(TypeError, r"previously recorded as a scalar metric"):
      recorder.buffer_metrics(
          train_step=0,
          name="m",
          metric=sft_utils.WeightedMetric(unreduced_sum=jnp.array(1.0), denominator=jnp.array(1.0)),
      )

  def test_metrics_recorder_flush_failure_keeps_pending_items(self):
    """A flush that fails to materialize one item leaves every pending item in place."""
    recorder = metrics_module.MetricsRecorder()
    recorder.buffer_metrics(
        train_step=0,
        name="loss",
        metric=sft_utils.WeightedMetric(unreduced_sum=jnp.array(4.0), denominator=jnp.array(1.0)),
    )
    recorder.buffer_metrics(train_step=0, name="grad_norm", metric=jnp.array(1.5))
    buffer = recorder._metrics_buffer[-1]
    # Injected unconvertible pending item to test flush-time atomicity
    recorder._pending_scalar[id(buffer)]["bad"] = [object()]

    # Both attempts fail the same way and nothing is committed to the buffer.
    for _ in range(2):
      with self.assertRaises(TypeError):
        recorder.get_step_metrics(0)
      self.assertEmpty(buffer.weighted_metrics)
      self.assertEmpty(buffer.scalar_metrics)
      self.assertLen(recorder._pending_weighted[id(buffer)]["loss"], 1)
      self.assertLen(recorder._pending_scalar[id(buffer)]["grad_norm"], 1)

    # Once the offending item is gone the retained items flush normally.
    del recorder._pending_scalar[id(buffer)]["bad"]
    step_buf = recorder.get_step_metrics(0)
    np.testing.assert_array_equal(step_buf.weighted_metrics["loss"].unreduced_sum, [4.0])
    np.testing.assert_array_equal(step_buf.scalar_metrics["grad_norm"], [1.5])
    self.assertEmpty(recorder._pending_weighted)
    self.assertEmpty(recorder._pending_scalar)

  def test_metrics_recorder_flush_failure_commits_no_scalar_converted_before_it(self):
    """All-or-nothing whatever the insertion order: a good scalar ahead of the bad item is not committed.

    `test_metrics_recorder_flush_failure_keeps_pending_items` records the bad item FIRST among the
    scalars, so a flush that commits each scalar as it converts it would still pass it.
    """
    recorder = metrics_module.MetricsRecorder()
    recorder.buffer_metrics(train_step=0, name="grad_norm", metric=jnp.array(1.5))
    buffer = recorder._metrics_buffer[-1]
    # Injected unconvertible pending item to test flush-time atomicity
    recorder._pending_scalar[id(buffer)]["bad"] = [object()]

    with self.assertRaises(TypeError):
      recorder.get_step_metrics(0)
    self.assertEmpty(buffer.scalar_metrics)

    # A retry after the offending item is gone must not double-count the good one.
    del recorder._pending_scalar[id(buffer)]["bad"]
    np.testing.assert_array_equal(recorder.get_step_metrics(0).scalar_metrics["grad_norm"], [1.5])

  def test_metrics_recorder_flushes_one_scalar_per_microbatch_with_a_single_stack(
      self,
  ):
    """Each metric list of per-microbatch scalars is materialized by one stack, not a ravel per item."""
    recorder = metrics_module.MetricsRecorder()
    for mb in range(3):
      recorder.buffer_metrics(train_step=0, name="grad_norm", metric=jnp.array(1.0 + mb))
      recorder.buffer_metrics(
          train_step=0,
          name="loss",
          metric=sft_utils.WeightedMetric(unreduced_sum=jnp.array(2.0 * mb), denominator=jnp.array(1.0)),
      )

    with (
        mock.patch.object(metrics_module.jnp, "stack", wraps=jnp.stack) as stack,
        mock.patch.object(metrics_module.jnp, "ravel", wraps=jnp.ravel) as ravel,
    ):
      step_buf = recorder.get_step_metrics(0)

    # grad_norm, loss.unreduced_sum and loss.denominator: one launch each, whatever the microbatch count.
    self.assertEqual(stack.call_count, 3)
    ravel.assert_not_called()
    np.testing.assert_array_equal(step_buf.scalar_metrics["grad_norm"], [1.0, 2.0, 3.0])
    np.testing.assert_array_equal(step_buf.weighted_metrics["loss"].unreduced_sum, [0.0, 2.0, 4.0])
    np.testing.assert_array_equal(step_buf.weighted_metrics["loss"].denominator, [1.0, 1.0, 1.0])

  def test_metrics_recorder_eviction_drops_exactly_the_evicted_pending_items(self):
    """Evicting never-flushed buffers drops their pending items and nobody else's.

    Pending lists are keyed by `id(buffer)`, and CPython reuses a freed buffer's address: a pending
    entry that outlives its buffer is inherited by a later buffer and merged into that step.
    """
    recorder = metrics_module.MetricsRecorder(max_buffered_steps=4)
    for step in range(10):
      recorder.buffer_metrics(train_step=step, name="grad_norm", metric=jnp.array(float(step)))
      recorder.buffer_metrics(
          train_step=step,
          name="loss",
          metric=sft_utils.WeightedMetric(unreduced_sum=jnp.array(float(step)), denominator=jnp.array(1.0)),
      )

    live = {id(b) for b in recorder._metrics_buffer}
    self.assertEqual(set(recorder._pending_scalar), live)
    self.assertEqual(set(recorder._pending_weighted), live)
    history = recorder.get_metrics_history(clear_cache=False)
    self.assertEqual([b.id for b in history], [6, 7, 8, 9])
    for b in history:
      np.testing.assert_array_equal(b.scalar_metrics["grad_norm"], [float(b.id)])
      np.testing.assert_array_equal(b.weighted_metrics["loss"].unreduced_sum, [float(b.id)])

  def test_metrics_recorder_cleanup_drops_pending_items(self):
    """`cleanup` leaves no pending entry behind for a later buffer to inherit."""
    recorder = metrics_module.MetricsRecorder()
    recorder.buffer_metrics(train_step=0, name="grad_norm", metric=jnp.array(1.0))
    recorder.buffer_metrics(
        train_step=0,
        name="loss",
        metric=sft_utils.WeightedMetric(unreduced_sum=jnp.array(1.0), denominator=jnp.array(1.0)),
    )
    recorder.cleanup()
    self.assertEmpty(recorder._pending_scalar)
    self.assertEmpty(recorder._pending_weighted)

    recorder.buffer_metrics(train_step=0, name="grad_norm", metric=jnp.array(2.0))
    np.testing.assert_array_equal(recorder.get_step_metrics(0).scalar_metrics["grad_norm"], [2.0])

  def test_record_metrics_rejects_unconvertible_metric_immediately(self):
    """An unconvertible metric raises immediately in record_metrics without mutating engine state."""
    t = rl_engine.RLTrainingEngine(self.mock_config)
    payload = DummyPayload()

    def _loss_fn(model, *args, **kwargs):
      return (
          sft_utils.WeightedMetric(
              unreduced_sum=jnp.sum(model.weights[...]),
              denominator=jnp.array(1.0),
          ),
          {},
      )

    t.with_loss_fn(_loss_fn)
    t.fwd_bwd(payload)
    weights_before = np.asarray(t.model.weights.value)

    with self.assertRaises(TypeError):
      # What an uncompiled loss function could hand back as an aux value.
      t.record_metrics("bad", object())

    # The model weights and accumulated gradients are preserved, allowing recovery.
    np.testing.assert_array_equal(np.asarray(t.model.weights.value), weights_before)
    self.assertEqual(t.train_step, 0)
    self.assertEqual(t._micro_step_count, 1)
    self.assertIsNotNone(t._accumulated_grads)

  def test_update_with_inflight_throttling(self):
    t = rl_engine.RLTrainingEngine(self.mock_config)
    t.with_loss_fn(
        lambda *args, **kwargs: (
            sft_utils.WeightedMetric(unreduced_sum=jnp.array(0.5), denominator=jnp.array(1.0)),
            {},
        )
    )

    payload = DummyPayload()
    t.compile(payload)

    # train_step=0: fwd_bwd + fwd_bwd + update
    t.fwd_bwd(payload)
    # Loss for micro_step_count=0 is queued. qsize=1.
    self.assertEqual(t._throttler._inflight_queue.qsize(), 1)
    t.fwd_bwd(payload)
    # Loss for micro_step_count=1 is also queued. qsize=2 (full).
    self.assertEqual(t._throttler._inflight_queue.qsize(), 2)
    t.update()
    self.assertEqual(t.train_step, 1)
    # wait_for_next() in update() sees qsize=2 (full), so it pops
    # index 0 (loss for micro_step_count=0), leaving qsize=1.
    # Then add_computation() queues the update's gradient norm and step 0 metrics.
    # Since we removed the trailing wait_for_next() from update(), qsize
    # remains 2.
    self.assertEqual(t._throttler._inflight_queue.qsize(), 2)
    for idx, (computation, metrics) in enumerate(t._throttler._inflight_queue.queue):
      if idx == 0:
        # Loss for micro_step_count=0.
        self.assertIsNone(metrics)
      if idx == 1:
        # Metrics for train_step=0, waited on through the update's gradient norm -- one
        # scalar out of the same executable, not the state, whose buffers get donated away.
        self.assertIsNotNone(metrics)
        self.assertLen(computation, 1)
        self.assertEqual(jnp.shape(computation[0]), ())

    # train_step=1: fwd_bwd + update
    # Calling fwd_bwd() while queue is full (qsize=2) triggers wait_for_next(),
    # popping index 0 (loss from micro_step_count=1) before adding the new loss.
    t.fwd_bwd(payload)
    self.assertEqual(t._throttler._inflight_queue.qsize(), 2)
    # When update() runs for train_step=1, wait_for_next() pops the metrics
    # for train_step=0. This blocks on expected_state_leaves and logs
    # train_step=0 metrics.
    t.update()
    self.assertEqual(t.train_step, 2)
    self.assertEqual(t._throttler._inflight_queue.qsize(), 2)

    # Closing trainer drains remaining inflight items.
    t.close()
    self.assertTrue(t._throttler._inflight_queue.empty())

  def test_fwd_bwd_with_loss_output_and_aux_metrics(self):
    t = rl_engine.RLTrainingEngine(self.mock_config)
    payload = DummyPayload()

    def _loss_fn(model, *args, **kwargs):
      return sft_utils.LossOutput(
          primary_loss=sft_utils.WeightedMetric(
              unreduced_sum=jnp.sum(model.weights[...]) * 8.0,
              denominator=jnp.array(4.0),
          ),
          aux_metrics={
              "metric_a": sft_utils.WeightedMetric(unreduced_sum=jnp.array(12.0), denominator=jnp.array(3.0)),
              "metric_b": jnp.array(0.42),
          },
      )

    t.with_loss_fn(_loss_fn)
    t.compile(payload)
    t.fwd_bwd(payload)

    self.assertEqual(t._micro_step_count, 1)
    self.assertIsNotNone(t._accumulated_grads)

    # Gradients accumulate unreduced: d(unreduced_sum)/dw is 8.0 per element and the 1/4.0
    # from the denominator is applied once, in update().
    np.testing.assert_allclose(t._accumulated_grads["weights"], jnp.array([8.0, 8.0]), rtol=1e-5)
    np.testing.assert_allclose(t._accumulated_denominator, 4.0, rtol=1e-5)

    metrics = t.get_metrics(clear_cache=True)
    self.assertIn("loss", metrics.weighted_metrics)
    self.assertIn("metric_a", metrics.weighted_metrics)
    self.assertIn("metric_b", metrics.scalar_metrics)
    self.assertAlmostEqual(
        float(metrics.weighted_metrics["loss"].compute().item()),
        6.0,
        places=4,
    )
    self.assertAlmostEqual(
        float(metrics.weighted_metrics["metric_a"].compute().item()),
        4.0,
        places=4,
    )

  def test_fwd_bwd_with_loss_and_aux_dict_tuple(self):
    t = rl_engine.RLTrainingEngine(self.mock_config)
    payload = DummyPayload()

    def custom_loss(model, *args, **kwargs):
      unreduced_sum = jnp.sum(model.weights[...]) * 8.0
      denominator = jnp.array(4.0)
      return unreduced_sum / denominator, {
          "aux_stat": jnp.array(1.23),
          "xent_sum": unreduced_sum,
          "total_weights": denominator,
      }

    t.with_loss_fn(custom_loss, has_aux=True)
    t.fwd_bwd(payload)

    # Unreduced, with the 1/4.0 deferred to update().
    np.testing.assert_allclose(t._accumulated_grads["weights"], jnp.array([8.0, 8.0]), rtol=1e-5)
    np.testing.assert_allclose(t._accumulated_denominator, 4.0, rtol=1e-5)
    metrics = t.get_metrics(clear_cache=True)
    self.assertIn("loss", metrics.weighted_metrics)
    self.assertIn("aux_stat", metrics.scalar_metrics)

  def test_gen_model_input_fn_selects_the_tunix_call_convention(self):
    """With an adapter set, the loss is called `loss_fn(model, **inputs)`.

    That is Tunix's convention and what `with_gen_model_input_fn` has always documented
    its return value to be, so a Tunix loss needs no adapter closure.
    """
    t = rl_engine.RLTrainingEngine(self.mock_config)
    seen = {}

    def _loss_fn(model, **kwargs):
      seen.update(kwargs)
      return sft_utils.WeightedMetric(
          unreduced_sum=jnp.sum(model.weights[...]) * 8.0,
          denominator=jnp.array(4.0),
      )

    t.with_loss_fn(_loss_fn)
    t.with_gen_model_input_fn(lambda payload: {"alpha": jnp.array(1.0), "beta": jnp.array(2.0)})
    t.fwd_bwd(DummyPayload())

    # Arrived by keyword, under the names the adapter chose.
    self.assertEqual(sorted(seen), ["alpha", "beta"])
    np.testing.assert_allclose(t._accumulated_grads["weights"], jnp.array([8.0, 8.0]), rtol=1e-5)

  def test_without_gen_model_input_fn_the_maxtext_convention_is_kept(self):
    """With no adapter, the loss still gets MaxText's positional signature."""
    t = rl_engine.RLTrainingEngine(self.mock_config)
    seen = {}

    def _loss_fn(model, config, data, dropout_rng, params, is_train=True):
      seen.update(
          config=config,
          data=data,
          dropout_rng=dropout_rng,
          params=params,
          is_train=is_train,
      )
      return sft_utils.WeightedMetric(
          unreduced_sum=jnp.sum(model.weights[...]) * 8.0,
          denominator=jnp.array(4.0),
      )

    t.with_loss_fn(_loss_fn)
    t.fwd_bwd(DummyPayload())

    self.assertIs(seen["config"], self.mock_config)
    self.assertIsNone(seen["dropout_rng"])
    self.assertIsNone(seen["params"])
    self.assertTrue(seen["is_train"])
    # The payload's fields are auto-extracted into the positional `data`.
    self.assertIn("token_ids", seen["data"])
    self.assertNotIn("metadata", seen["data"])

  def test_prepare_batch_clears_metadata_on_dataclass(self):
    """Payload metadata is cleared to {} on dataclasses so gen_model_input_fn receives empty metadata."""
    t = rl_engine.RLTrainingEngine(self.mock_config)
    payload = DummyPayload(metadata={"request_id": 12345, "step": 1})

    # With gen_model_input_fn: receives payload with metadata replaced by {}
    received_payload = []
    t.with_gen_model_input_fn(lambda p: received_payload.append(p) or {"tokens": p.token_ids})
    t._prepare_batch(payload)
    self.assertEqual(len(received_payload), 1)
    self.assertEqual(received_payload[0].metadata, {})

    # Without gen_model_input_fn: returns dict without metadata
    t_no_gen = rl_engine.RLTrainingEngine(self.mock_config)
    prepared = t_no_gen._prepare_batch(payload)
    self.assertIsInstance(prepared, dict)
    self.assertNotIn("metadata", prepared)

    # RLTrainerPayload from Tunix with non-empty metadata is also cleared
    rl_payload = datatypes.RLTrainerPayload(
        prompt_ids=jnp.zeros((1, 4)),
        prompt_mask=jnp.ones((1, 4)),
        completion_ids=jnp.zeros((1, 4)),
        completion_mask=jnp.ones((1, 4)),
        advantages=jnp.zeros((1,)),
        metadata={"client_id": "worker-0"},
    )
    received_rl_payload = []
    t.with_gen_model_input_fn(lambda p: received_rl_payload.append(p) or {"tokens": p.completion_ids})
    t._prepare_batch(rl_payload)
    self.assertEqual(len(received_rl_payload), 1)
    self.assertEqual(received_rl_payload[0].metadata, {})

    # Dataclass without a dataclass field for metadata (e.g. property) is not replaced
    @dataclasses.dataclass
    class _PayloadWithPropertyMetadata:
      tokens: jax.Array

      @property
      def metadata(self):
        return {"property": True}

    prop_payload = _PayloadWithPropertyMetadata(tokens=jnp.ones((2, 2)))
    prepared_prop = t_no_gen._prepare_batch(prop_payload)
    self.assertIn("tokens", prepared_prop)

  def test_prepare_batch_prevents_recompilation_on_metadata_change(self):
    """Payload metadata changes must not alter the Treedef or trigger recompilation."""
    t = rl_engine.RLTrainingEngine(self.mock_config)
    t.with_loss_fn(
        lambda model, **kwargs: (
            sft_utils.WeightedMetric(jnp.array(1.0), jnp.array(1.0)),
            {},
        )
    )
    # Mirrors tunix algorithm_adapter._algo_model_input which passes the payload through.
    t.with_gen_model_input_fn(lambda payload: {"train_example": payload})

    payload1 = datatypes.RLTrainerPayload(
        prompt_ids=jnp.zeros((1, 4)),
        prompt_mask=jnp.ones((1, 4)),
        completion_ids=jnp.zeros((1, 4)),
        completion_mask=jnp.ones((1, 4)),
        advantages=jnp.zeros((1,)),
        metadata={"step": 0, "request_id": 100},
    )
    payload2 = datatypes.RLTrainerPayload(
        prompt_ids=jnp.zeros((1, 4)),
        prompt_mask=jnp.ones((1, 4)),
        completion_ids=jnp.zeros((1, 4)),
        completion_mask=jnp.ones((1, 4)),
        advantages=jnp.zeros((1,)),
        metadata={"step": 1, "request_id": 101},
    )

    with mock.patch.object(t, "_compile_for_batch", wraps=t._compile_for_batch) as mock_compile:
      t.compile(payload1)
      self.assertEqual(mock_compile.call_count, 1)
      t.fwd_bwd(payload2)
      self.assertEqual(mock_compile.call_count, 1)

    dummy1 = DummyPayload(token_ids=jnp.ones((2, 2)), metadata={"step": 0})
    dummy2 = DummyPayload(token_ids=jnp.ones((2, 2)), metadata={"step": 1})
    t_dummy = rl_engine.RLTrainingEngine(self.mock_config)
    t_dummy.with_loss_fn(
        lambda model, **kwargs: (
            sft_utils.WeightedMetric(jnp.array(1.0), jnp.array(1.0)),
            {},
        )
    )
    t_dummy.with_gen_model_input_fn(lambda payload: {"train_example": payload})
    with mock.patch.object(t_dummy, "_compile_for_batch", wraps=t_dummy._compile_for_batch) as mock_dummy_compile:
      t_dummy.compile(dummy1)
      self.assertEqual(mock_dummy_compile.call_count, 1)
      t_dummy.fwd_bwd(dummy2)
      self.assertEqual(mock_dummy_compile.call_count, 1)

  def test_gen_model_input_fn_returning_a_non_dict_raises(self):
    """The adapter's contract is a dict of kwargs; anything else fails clearly."""
    t = rl_engine.RLTrainingEngine(self.mock_config)
    t.with_loss_fn(lambda model, **kwargs: sft_utils.WeightedMetric(jnp.array(1.0), jnp.array(1.0)))
    t.with_gen_model_input_fn(lambda payload: payload)
    with self.assertRaisesRegex(TypeError, "must return a dict of loss-fn keyword arguments"):
      t.fwd_bwd(DummyPayload())

  def _engine_with_mixed_batch(self, algo_config):
    """An engine whose adapter returns arrays alongside non-array loss arguments.

    This is the shape Tunix's GRPO adapter produces: a `TrainExample` next to an
    `algo_config` object and integer `pad_id`/`eos_id`.
    """
    t = rl_engine.RLTrainingEngine(self.mock_config)

    def _loss_fn(model, tokens, algo_config, pad_id, eos_id):
      del tokens, algo_config, pad_id, eos_id
      return sft_utils.WeightedMetric(
          unreduced_sum=jnp.sum(model.weights[...]) * 8.0,
          denominator=jnp.array(4.0),
      )

    t.with_loss_fn(_loss_fn)
    t.with_gen_model_input_fn(
        lambda payload: {
            "tokens": payload.token_ids,
            "algo_config": algo_config,
            "pad_id": 151643,
            "eos_id": 151645,
        }
    )
    return t

  def test_compiled_path_closes_over_non_array_loss_arguments(self):
    """A batch mixing arrays with plain objects compiles cleanly in both AOT and lazy modes."""
    algo_config = types.SimpleNamespace(beta=0.0, epsilon=0.2)

    lazy = self._engine_with_mixed_batch(algo_config)
    self.assertFalse(lazy._compiled)
    lazy.fwd_bwd(DummyPayload())
    self.assertTrue(lazy._compiled)

    aot = self._engine_with_mixed_batch(algo_config)
    aot.compile(DummyPayload())
    self.assertTrue(aot._compiled)
    aot.fwd_bwd(DummyPayload())

    np.testing.assert_allclose(
        aot._accumulated_grads["weights"],
        lazy._accumulated_grads["weights"],
        rtol=1e-5,
    )
    np.testing.assert_allclose(aot._accumulated_grads["weights"], jnp.array([8.0, 8.0]), rtol=1e-5)

  def test_compile_without_dummy_data_defers_to_first_fwd_bwd(self):
    """`compile(None)` cannot know input shapes, so it defers instead of failing.

    Tunix's `TrainerWorker.compile` passes nothing, because `PeftTrainer.compile` is a
    no-op that never needed a payload. Compiling eagerly there would jit against shapes
    the engine has not seen; refusing outright would break the worker lifecycle.
    """
    t = self._engine_with_mixed_batch(types.SimpleNamespace(beta=0.0))

    with self.assertLogs(level="INFO") as logs:
      t.compile(None)
    self.assertTrue(any("without dummy_data" in line for line in logs.output))
    self.assertFalse(t._compiled, "compile(None) has no shapes to compile against")

    # Deferred, not abandoned: the first real batch supplies the shapes.
    t.fwd_bwd(DummyPayload())
    self.assertTrue(t._compiled)
    np.testing.assert_allclose(t._accumulated_grads["weights"], jnp.array([8.0, 8.0]), rtol=1e-5)

  def test_compile_expands_routed_experts_placeholder_from_config(self):
    """`compile()` expands and encodes `(B, S, 0, 0)` `routed_experts` placeholders.

    `DummyNNXModel` defines no `.config` attribute, exercising `resolve_dummy_routed_experts`'s
    fallback to `self._config` alongside `routed_experts_encode_fn`.
    """
    config = self.setup_config(
        override_model_config=True,
        base_num_decoder_layers=3,
        num_experts_per_tok=4,
        num_experts=16,
        base_mlp_dim=64,
        base_moe_mlp_dim=64,
    )
    t = rl_engine.RLTrainingEngine(config)
    seen_avals = []

    def _loss_fn(model, routed_experts):
      seen_avals.append((routed_experts.shape, routed_experts.dtype))
      return sft_utils.WeightedMetric(
          unreduced_sum=jnp.sum(model.weights[...]) * 8.0 + jnp.sum(routed_experts) * 0.0,
          denominator=jnp.array(4.0),
      )

    def _encode_fn(arr, *, num_experts):
      self.assertEqual(arr.shape, (2, 8, 3, 4))
      self.assertEqual(num_experts, 16)
      return arr.astype(np.uint8)

    t.with_loss_fn(_loss_fn)
    t.with_gen_model_input_fn(lambda payload: {"routed_experts": payload.routed_experts})

    dummy_payload = datatypes.RLTrainerPayload(
        prompt_ids=np.zeros((2, 3), dtype=np.int32),
        prompt_mask=np.ones((2, 3), dtype=np.int32),
        completion_ids=np.zeros((2, 5), dtype=np.int32),
        completion_mask=np.ones((2, 5), dtype=np.int32),
        advantages=np.zeros((2,), dtype=np.float32),
        routed_experts=np.empty((2, 8, 0, 0), dtype=np.int16),
        metadata={"routed_experts_encode_fn": _encode_fn, "step_tag": object()},
    )
    t.compile(dummy_payload)
    self.assertTrue(t._compiled)
    self.assertIn(((2, 8, 3, 4), jnp.dtype(jnp.uint8)), seen_avals)

    real_payload = dataclasses.replace(
        dummy_payload,
        routed_experts=np.zeros((2, 8, 3, 4), dtype=np.uint8),
        metadata={"step_tag": object()},
    )
    with mock.patch.object(t, "_compile_for_batch", wraps=t._compile_for_batch) as mock_compile:
      t.fwd_bwd(real_payload)
      mock_compile.assert_not_called()

  def test_compiled_kernel_is_rebuilt_when_a_static_loss_argument_changes(self):
    """A changed non-traced loss argument must reach the loss, not the stale closure.

    Static arguments are closed over by the compiled kernel rather than passed to it, so
    keying recompilation on the traced half alone would leave a caller that swaps its
    `algo_config` (or schedules `pad_id`) silently computing against the value captured at
    compile time -- a wrong answer with no error and no log line.
    """
    algo_config = types.SimpleNamespace(scale=1.0)
    holder = [algo_config]
    t = rl_engine.RLTrainingEngine(self.mock_config)

    def _loss_fn(model, tokens, algo_config):
      del tokens
      return sft_utils.WeightedMetric(
          unreduced_sum=jnp.sum(model.weights[...]) * 8.0 * algo_config.scale,
          denominator=jnp.array(4.0),
      )

    t.with_loss_fn(_loss_fn)
    t.with_gen_model_input_fn(lambda payload: {"tokens": payload.token_ids, "algo_config": holder[0]})
    t.compile(DummyPayload())

    t.fwd_bwd(DummyPayload())
    np.testing.assert_allclose(t._accumulated_grads["weights"], jnp.array([8.0, 8.0]), rtol=1e-5)

    # Same payload shapes, different static value: only the static half of the signature
    # can catch this.
    holder[0] = types.SimpleNamespace(scale=3.0)
    t._accumulated_grads = None
    t.fwd_bwd(DummyPayload())
    np.testing.assert_allclose(t._accumulated_grads["weights"], jnp.array([24.0, 24.0]), rtol=1e-5)

  def test_uncomparable_static_arguments_raise_type_error(self):
    """An uncomparable static loss argument fails fast instead of triggering per-step recompiles."""
    t = rl_engine.RLTrainingEngine(self.mock_config)

    def _loss_fn(model, tokens, algo_config):
      del tokens, algo_config
      return sft_utils.WeightedMetric(
          unreduced_sum=jnp.sum(model.weights[...]) * 8.0,
          denominator=jnp.array(4.0),
      )

    t.with_loss_fn(_loss_fn)
    t.with_gen_model_input_fn(
        lambda payload: {
            "tokens": payload.token_ids,
            "algo_config": types.SimpleNamespace(w=jnp.ones((3,))),
        }
    )
    t.compile(DummyPayload())

    with self.assertRaisesRegex(TypeError, "Static loss arguments") as fwd_ctx:
      t.fwd_bwd(DummyPayload())
    self.assertIsInstance(fwd_ctx.exception.__cause__, ValueError)

    with self.assertRaisesRegex(TypeError, "Static loss arguments") as eval_ctx:
      t.eval_step(DummyPayload())
    self.assertIsInstance(eval_ctx.exception.__cause__, ValueError)

  def test_uncomparable_batch_structure_propagates_without_static_arg_message(self):
    """A structural signature comparison error propagates directly without blaming static arguments."""

    class _Hostile:
      # `__eq__`, not `__ne__`: tuple comparison probes its elements with `==`.

      def __eq__(self, other):
        raise ValueError("hostile structural comparison")

      __hash__ = None

    t = self._engine_with_mixed_batch(types.SimpleNamespace(beta=0.0))
    t.compile(DummyPayload())
    t._compiled_signature = (_Hostile(), (), t._compiled_signature[2])

    with self.assertRaisesRegex(ValueError, "hostile structural comparison"):
      t.fwd_bwd(DummyPayload())

  def test_compiled_kernel_is_rebuilt_when_the_batch_shape_changes(self):
    """A differently-shaped batch recompiles rather than raising a sharding mismatch.

    `in_shardings` is baked into the compiled callable, so reusing it across a shape
    change reports an in_shardings prefix error that says nothing about the real cause.
    """
    t = self._engine_with_mixed_batch(types.SimpleNamespace(beta=0.0))
    t.compile(DummyPayload())
    first_signature = t._compiled_signature

    t.fwd_bwd(DummyPayload(token_ids=jnp.ones((4, 8)), token_mask=jnp.ones((4, 8))))

    self.assertNotEqual(first_signature, t._compiled_signature)
    self.assertTrue(t._compiled)

  def test_compile_kernels_and_failed_compile_preserve_compiled_state(self):
    """`compile_kernels` and failed compiles leave `_compiled` and `_compiled_signature` intact."""
    holder = [types.SimpleNamespace(scale=1.0)]
    t = rl_engine.RLTrainingEngine(self.mock_config)

    def _loss_fn(model, tokens, algo_config):
      del tokens
      return sft_utils.WeightedMetric(
          unreduced_sum=jnp.sum(model.weights[...]) * algo_config.scale,
          denominator=jnp.array(1.0),
      )

    t.with_loss_fn(_loss_fn)
    t.with_gen_model_input_fn(lambda payload: {"tokens": payload.token_ids, "algo_config": holder[0]})

    compiled_kernels = t.compile_kernels(DummyPayload())
    self.assertEqual(set(compiled_kernels), set(engine_types.KERNEL_NAMES))
    self.assertFalse(t._compiled)
    self.assertIsNone(t._compiled_signature)
    self.assertIsNone(t._compiled_fwd_bwd)

    with mock.patch.object(jax.stages.Lowered, "compile", side_effect=RuntimeError("boom")):
      with self.assertRaisesRegex(RuntimeError, "boom"):
        t.compile(DummyPayload())
    self.assertFalse(t._compiled)
    self.assertIsNone(t._compiled_signature)

    t.compile(DummyPayload())
    self.assertTrue(t._compiled)
    sig_a = t._compiled_signature
    self.assertIsNotNone(sig_a)

    holder[0] = types.SimpleNamespace(scale=3.0)
    t.compile_kernels(DummyPayload())
    self.assertEqual(t._compiled_signature, sig_a)

    t.fwd_bwd(DummyPayload())
    self.assertNotEqual(t._compiled_signature, sig_a)
    np.testing.assert_allclose(t._accumulated_grads["weights"], jnp.array([3.0, 3.0]), rtol=1e-5)
    t.update()

  def test_conforms_to_tunix_abstract_trainer(self):
    """Every method Tunix's AbstractTrainer requires exists on the engine.

    MaxText deliberately does not inherit that ABC: adding an abstractmethod upstream
    would then break construction at runtime, in production, on a version bump. This test
    buys the same drift detection and reports it as a failing test instead.

    It must iterate `__abstractmethods__` rather than list today's names -- a hard-coded
    list would never notice the additions this exists to catch.
    """
    required = abstract_trainer.AbstractTrainer.__abstractmethods__
    self.assertNotEmpty(required)
    missing = [name for name in required if not hasattr(rl_engine.RLTrainingEngine, name)]
    self.assertEmpty(
        missing,
        f"MaxTextTrainingEngine is missing {missing}, required by tunix's AbstractTrainer. "
        "Implement them, or record why the divergence is intended.",
    )

  def test_engine_types_weighted_metric_compute_matches_tunix_and_handles_zero_denom(
      self,
  ):
    """`engine_types.WeightedMetric` matches Tunix bounds ordering and zeroes 0/0 without NaN."""
    cases = [
        (6.0, 3.0, None, None, 2.0),
        (6.0, 2.0, 1.0, None, 2.0),
        (6.0, 1.0, None, 4.0, 1.5),
        # `eps` is added before `min_denom` clamping: max(1.0 + 1.5, 2.0) == 2.5.
        (5.0, 1.0, 1.5, 2.0, 2.0),
        (5.0, 0.2, 0.3, 2.0, 2.5),
        # Zero denominator (and zero after eps) returns 0.0 instead of NaN/Inf.
        (5.0, 0.0, None, None, 0.0),
        (5.0, 0.0, 0.0, None, 0.0),
        (5.0, -0.5, 0.5, None, 0.0),
    ]
    for total, count, eps, min_denom, expected in cases:
      with self.subTest(total=total, count=count, eps=eps, min_denom=min_denom):
        mt_metric = engine_types.WeightedMetric(
            unreduced_sum=jnp.array(total, dtype=jnp.float32),
            denominator=jnp.array(count, dtype=jnp.float32),
            eps=eps,
            min_denom=min_denom,
        )
        tunix_metric = sft_utils.WeightedMetric(
            unreduced_sum=jnp.array(total, dtype=jnp.float32),
            denominator=jnp.array(count, dtype=jnp.float32),
            eps=eps,
            min_denom=min_denom,
        )
        mt_val = float(mt_metric.compute())
        tunix_val = float(tunix_metric.compute())
        self.assertTrue(np.isfinite(mt_val))
        self.assertAlmostEqual(mt_val, expected, places=5)
        self.assertAlmostEqual(mt_val, tunix_val, places=6)
        self.assertAlmostEqual(
            float(mt_metric.compute_scale()),
            float(tunix_metric.compute_scale()),
            places=6,
        )

  def test_weighted_metric_structural_predicates(self):
    """`is_weighted_metric` and `is_plain_weighted_metric` classify plain, subclass, and class objects."""
    plain_mt = engine_types.WeightedMetric(unreduced_sum=jnp.array(2.0), denominator=jnp.array(1.0))
    plain_tunix = sft_utils.WeightedMetric(unreduced_sum=jnp.array(2.0), denominator=jnp.array(1.0))
    sub_mt = _MaxTextWeightedMetricSubclass(  # pylint: disable=unexpected-keyword-arg
        unreduced_sum=jnp.array([1.0, 2.0]), denominator=jnp.array([1.0, 1.0])
    )
    sub_tunix = _StructuredWeightedMetric.from_arrays(np.array([0.1, 0.9]), np.array([0.2, 0.8]))

    self.assertTrue(engine_types.is_weighted_metric(plain_mt))
    self.assertTrue(engine_types.is_plain_weighted_metric(plain_mt))
    self.assertTrue(engine_types.is_weighted_metric(plain_tunix))
    self.assertTrue(engine_types.is_plain_weighted_metric(plain_tunix))

    self.assertTrue(engine_types.is_weighted_metric(sub_mt))
    self.assertFalse(engine_types.is_plain_weighted_metric(sub_mt))
    self.assertTrue(engine_types.is_weighted_metric(sub_tunix))
    self.assertFalse(engine_types.is_plain_weighted_metric(sub_tunix))

    # Class objects (not instances), non-dataclasses, init=False dataclasses, and
    # incomplete objects must be rejected so `MetricsRecorder._flush_buffer` never fails later.
    named_tuple_metric = _NamedTupleWeightedMetric(unreduced_sum=jnp.array(2.0), denominator=jnp.array(1.0))
    for non_instance in (
        engine_types.WeightedMetric,
        sft_utils.WeightedMetric,
        _StructuredWeightedMetric,
        jnp.array(1.0),
        named_tuple_metric,
        _PlainClassWeightedMetric(unreduced_sum=jnp.array(2.0), denominator=jnp.array(1.0)),
        _NonInitWeightedMetric(denominator=jnp.array(1.0)),
        types.SimpleNamespace(
            unreduced_sum=jnp.array(1.0),
            denominator=jnp.array(1.0),
            eps=None,
            min_denom=None,
        ),
        types.SimpleNamespace(
            unreduced_sum=jnp.array(1.0),
            denominator=jnp.array(1.0),
            eps=None,
            min_denom=None,
            compute=123,
        ),
    ):
      self.assertFalse(engine_types.is_weighted_metric(non_instance))
      self.assertFalse(engine_types.is_plain_weighted_metric(non_instance))

    with self.assertRaisesRegex(TypeError, "Unsupported return type"):
      rl_engine._normalize_loss_output(named_tuple_metric, has_aux=False)

    # Standalone custom dataclasses (not inheriting from WeightedMetric) are
    # valid weighted metrics but must NOT be classified as plain (they stack along axis 0).
    standalone_custom = _StandaloneCustomWeightedMetric(
        unreduced_sum=jnp.array([1.0, 2.0]), denominator=jnp.array([1.0, 1.0])
    )
    self.assertTrue(engine_types.is_weighted_metric(standalone_custom))
    self.assertFalse(engine_types.is_plain_weighted_metric(standalone_custom))

    standalone_recorder = metrics_module.MetricsRecorder()
    for i in range(2):
      standalone_recorder.buffer_metrics(
          train_step=0,
          name="standalone",
          metric=_StandaloneCustomWeightedMetric(
              unreduced_sum=jnp.array([1.0 + i, 2.0 + i], dtype=jnp.float32),
              denominator=jnp.array([1.0, 1.0], dtype=jnp.float32),
          ),
      )
    standalone_buf = standalone_recorder.get_step_metrics(0)
    self.assertIs(
        type(standalone_buf.weighted_metrics["standalone"]),
        _StandaloneCustomWeightedMetric,
    )
    self.assertEqual(standalone_buf.weighted_metrics["standalone"].unreduced_sum.shape, (2, 2))

  def test_metrics_recorder_handles_engine_types_plain_and_subclassed_metrics(
      self,
  ):
    """MetricsRecorder flattens plain MaxText metrics, stacks subclasses, and forbids cross-framework mixing."""
    recorder = metrics_module.MetricsRecorder()
    for i in range(2):
      recorder.buffer_metrics(
          train_step=0,
          name="plain_mt",
          metric=engine_types.WeightedMetric(
              unreduced_sum=jnp.array(2.0 * (i + 1)),
              denominator=jnp.array(1.0),
              eps=1e-6,
              min_denom=0.5,
          ),
      )
      recorder.buffer_metrics(
          train_step=0,
          name="sub_mt",
          metric=_MaxTextWeightedMetricSubclass(  # pylint: disable=unexpected-keyword-arg
              unreduced_sum=jnp.array([1.0 + i, 2.0 + i], dtype=jnp.float32),
              denominator=jnp.array([1.0, 1.0], dtype=jnp.float32),
              eps=1e-5,
              min_denom=0.25,
              tag="custom_tag",
          ),
      )

    with self.assertRaisesRegex(
        TypeError,
        r"previously recorded as .*engine_types\.WeightedMetric, cannot record"
        r" as .*tunix\.sft\.utils\.WeightedMetric",
    ):
      recorder.buffer_metrics(
          train_step=0,
          name="plain_mt",
          metric=sft_utils.WeightedMetric(unreduced_sum=jnp.array(1.0), denominator=jnp.array(1.0)),
      )

    buf = recorder.get_step_metrics(0)
    self.assertIsNotNone(buf)
    plain = buf.weighted_metrics["plain_mt"]
    self.assertIs(type(plain), engine_types.WeightedMetric)
    self.assertEqual(plain.eps, 1e-6)
    self.assertEqual(plain.min_denom, 0.5)
    np.testing.assert_array_equal(plain.unreduced_sum, [2.0, 4.0])
    np.testing.assert_array_equal(plain.denominator, [1.0, 1.0])

    sub = buf.weighted_metrics["sub_mt"]
    self.assertIs(type(sub), _MaxTextWeightedMetricSubclass)
    self.assertEqual(sub.tag, "custom_tag")
    self.assertEqual(sub.eps, 1e-5)
    self.assertEqual(sub.min_denom, 0.25)
    self.assertEqual(sub.unreduced_sum.shape, (2, 2))
    self.assertAlmostEqual(sub.custom_summary(), 8.0)

  def test_normalize_loss_output_accepts_maxtext_and_tunix_and_preserves_subclasses(
      self,
  ):
    """`_normalize_loss_output` converts plain `engine_types.WeightedMetric` and keeps subclasses intact."""
    plain_mt = engine_types.WeightedMetric(
        unreduced_sum=jnp.array(6.0),
        denominator=jnp.array(2.0),
        eps=1e-4,
        min_denom=0.1,
    )
    sub_mt = _MaxTextWeightedMetricSubclass(  # pylint: disable=unexpected-keyword-arg
        unreduced_sum=jnp.array([1.0, 2.0]),
        denominator=jnp.array([1.0, 1.0]),
        tag="keep_me",
    )
    sub_tunix = _StructuredWeightedMetric.from_arrays(np.array([0.1, 0.9]), np.array([0.2, 0.8]))

    loss_out = engine_types.LossOutput(
        primary_loss=plain_mt,
        aux_metrics={
            "nested": {
                "plain_mt": engine_types.WeightedMetric(
                    unreduced_sum=jnp.array(9.0),
                    denominator=jnp.array(3.0),
                    eps=1e-3,
                ),
                "sub_mt": sub_mt,
                "sub_tunix": sub_tunix,
            },
            "scalar": jnp.array(1.25),
        },
    )
    normalized = rl_engine._normalize_loss_output(loss_out, has_aux=False)
    self.assertIsInstance(normalized, sft_utils.LossOutput)
    self.assertIs(type(normalized.primary_loss), sft_utils.WeightedMetric)
    self.assertEqual(normalized.primary_loss.eps, 1e-4)
    self.assertEqual(normalized.primary_loss.min_denom, 0.1)
    self.assertIs(
        type(normalized.aux_metrics["nested"]["plain_mt"]),
        sft_utils.WeightedMetric,
    )
    self.assertEqual(normalized.aux_metrics["nested"]["plain_mt"].eps, 1e-3)
    self.assertIs(normalized.aux_metrics["nested"]["sub_mt"], sub_mt)
    self.assertIs(normalized.aux_metrics["nested"]["sub_tunix"], sub_tunix)
    np.testing.assert_allclose(normalized.aux_metrics["scalar"], 1.25)

    # Bare and 2-tuple returns preserve subclasses and convert plain engine_types.WeightedMetric.
    bare_sub = rl_engine._normalize_loss_output(sub_mt, has_aux=False)
    self.assertIs(bare_sub.primary_loss, sub_mt)
    tuple_out = rl_engine._normalize_loss_output((plain_mt, {"aux_mt": plain_mt}), has_aux=True)
    self.assertIs(type(tuple_out.primary_loss), sft_utils.WeightedMetric)
    self.assertIs(type(tuple_out.aux_metrics["aux_mt"]), sft_utils.WeightedMetric)
    tuple_no_aux = rl_engine._normalize_loss_output((plain_mt, {"aux_mt": plain_mt}), has_aux=False)
    self.assertEqual(tuple_no_aux.aux_metrics, {})

  def test_engine_step_and_eval_with_engine_types_weighted_metric(self):
    """`fwd_bwd`, `update(skip_step_on_spikes=True)`, and `eval_step` handle `engine_types.WeightedMetric`."""
    mesh = self.mock_from_pretrained.return_value[1]
    for metric_cls in (
        engine_types.WeightedMetric,
        _MaxTextWeightedMetricSubclass,
    ):
      with self.subTest(metric_cls=metric_cls.__name__):
        self.mock_from_pretrained.return_value = (DummyNNXModel(), mesh)
        cfg = self.setup_config(
            skip_step_on_spikes=True,
            skip_step_interval=6,
            skip_step_scaling_factor=6.0,
        )
        real_tx = optimizers.get_optimizer(cfg, lambda step: jnp.array(0.01))
        with mock.patch.object(
            train_utils,
            "create_training_optimizer",
            return_value=(lambda step: jnp.array(0.01), real_tx),
        ):
          t = rl_engine.RLTrainingEngine(cfg)

        def _loss_fn(model, *_args, _cls=metric_cls, **_kwargs):
          return engine_types.LossOutput(
              primary_loss=_cls(
                  unreduced_sum=jnp.sum(model.weights[...]) * 4.0,
                  denominator=jnp.array(2.0),
              ),
              aux_metrics={
                  "kl": _cls(unreduced_sum=jnp.array(6.0), denominator=jnp.array(3.0)),
              },
          )

        t.with_loss_fn(_loss_fn)
        unreduced = t.fwd_bwd(DummyPayload())
        self.assertIsInstance(unreduced, jax.Array)
        self.assertAlmostEqual(float(unreduced), 12.0, places=4)
        self.assertEqual(t.update(), 1)

        train_buf = t.get_metrics(clear_cache=True)
        self.assertIn("loss", train_buf.weighted_metrics)
        self.assertIn("kl", train_buf.weighted_metrics)
        self.assertAlmostEqual(
            float(train_buf.weighted_metrics["kl"].compute().item()),
            2.0,
            places=4,
        )

        t._throttler.wait_for_all()
        with mock.patch.object(t._metrics_logger, "write_metrics") as write_metrics:
          with t.eval_context():
            t.eval_step(DummyPayload())
        write_metrics.assert_called_once()
        eval_buf = write_metrics.call_args.args[0]
        self.assertIn("loss", eval_buf.weighted_metrics)
        self.assertIn("kl", eval_buf.weighted_metrics)

  def test_metrics_logger_write_setup_info_redacts_secret_keys(self):
    """`MetricsLogger.write_setup_info_to_tensorboard` logs setup on process 0 and redacts secrets."""
    secret = "hf_test_secret_token_123"
    cfg = self.setup_config(enable_tensorboard=True, hf_access_token=secret)
    mock_writer = mock.MagicMock()
    with mock.patch.object(max_utils, "initialize_summary_writer", return_value=mock_writer):
      logger = metrics_module.MetricsLogger(cfg)

    with mock.patch("jax.process_index", return_value=0):
      logger.write_setup_info_to_tensorboard({"w": jnp.zeros((2,))})
    entries = {call.args[0]: call.args[1] for call in mock_writer.add_text.call_args_list}
    self.assertIn("num_model_parameters", entries)
    self.assertIn("libtpu_init_args", entries)
    self.assertEqual(entries.get("run_name"), "test_run")
    self.assertNotIn("hf_access_token", entries)
    for value in entries.values():
      self.assertNotIn(secret, value)

    # Plain dict configs also log non-secret entries while redacting KEYS_NO_LOGGING.
    mock_writer.add_text.reset_mock()
    logger._config = {"run_name": "dict_run", "hf_access_token": secret}
    with mock.patch("jax.process_index", return_value=0):
      logger.write_setup_info_to_tensorboard({"w": jnp.zeros((2,))})
    dict_entries = {call.args[0]: call.args[1] for call in mock_writer.add_text.call_args_list}
    self.assertEqual(dict_entries.get("run_name"), "dict_run")
    self.assertNotIn("hf_access_token", dict_entries)
    for value in dict_entries.values():
      self.assertNotIn(secret, value)

    # Non-zero hosts must not write TensorBoard setup text.
    mock_writer.add_text.reset_mock()
    with mock.patch("jax.process_index", return_value=1):
      logger.write_setup_info_to_tensorboard({"w": jnp.zeros((2,))})
    mock_writer.add_text.assert_not_called()

  def test_record_metrics_normalizes_plain_engine_types_weighted_metric(self):
    """`record_metrics` normalizes plain `engine_types.WeightedMetric` to `tunix.sft.utils.WeightedMetric`."""
    t = rl_engine.RLTrainingEngine(self.mock_config)
    t.with_loss_fn(
        lambda model, *_a, **_kw: engine_types.LossOutput(
            primary_loss=engine_types.WeightedMetric(
                unreduced_sum=jnp.sum(model.weights[...]),
                denominator=jnp.array(1.0),
            ),
            aux_metrics={},
        )
    )
    t.record_metrics(
        "loss",
        engine_types.WeightedMetric(unreduced_sum=jnp.array(2.0), denominator=jnp.array(1.0), eps=1e-4),
    )
    t.record_metrics(
        "loss",
        sft_utils.WeightedMetric(unreduced_sum=jnp.array(4.0), denominator=jnp.array(1.0), eps=1e-4),
    )
    t.fwd_bwd(DummyPayload())
    t.record_metrics(
        "sub_mt",
        _MaxTextWeightedMetricSubclass(  # pylint: disable=unexpected-keyword-arg
            unreduced_sum=jnp.array([1.0, 3.0]),
            denominator=jnp.array([1.0, 1.0]),
            tag="preserved",
        ),
    )
    t.update()

    buf = t.get_metrics(clear_cache=True)
    self.assertIs(type(buf.weighted_metrics["loss"]), sft_utils.WeightedMetric)
    np.testing.assert_allclose(buf.weighted_metrics["loss"].unreduced_sum, [2.0, 4.0, 3.0])
    self.assertIs(type(buf.weighted_metrics["sub_mt"]), _MaxTextWeightedMetricSubclass)
    self.assertEqual(buf.weighted_metrics["sub_mt"].tag, "preserved")

  def test_mixed_aux_dict_buckets_by_type(self):
    """WeightedMetric aux lands in weighted_metrics, plain arrays in scalar_metrics.

    Regression guard on MetricsRecorder._record_metric: reading a weighted loss out of
    scalar_metrics is what produced a fabricated 0.0 in the parity harness.
    """
    t = rl_engine.RLTrainingEngine(self.mock_config)

    def _loss_fn(model, *args, **kwargs):
      return sft_utils.LossOutput(
          primary_loss=sft_utils.WeightedMetric(
              unreduced_sum=jnp.sum(model.weights[...]) * 8.0,
              denominator=jnp.array(4.0),
          ),
          aux_metrics={
              "kl": sft_utils.WeightedMetric(unreduced_sum=jnp.array(6.0), denominator=jnp.array(3.0)),
              "entropy": jnp.array(1.5),
          },
      )

    t.with_loss_fn(_loss_fn)
    t.fwd_bwd(DummyPayload())
    buf = t.get_metrics(clear_cache=True)

    self.assertIn("kl", buf.weighted_metrics)
    self.assertIn("entropy", buf.scalar_metrics)
    self.assertNotIn("kl", buf.scalar_metrics)
    self.assertNotIn("entropy", buf.weighted_metrics)
    self.assertAlmostEqual(float(buf.weighted_metrics["kl"].compute().item()), 2.0, places=4)
    # The primary loss is weighted, not scalar -- the specific confusion behind that 0.0.
    self.assertIn("loss", buf.weighted_metrics)
    self.assertNotIn("loss", buf.scalar_metrics)

  def test_eval_step_records_eval_metrics_and_mutates_no_training_state(self):
    """eval_step scores a batch without disturbing training, and its metrics stay separate."""
    t = rl_engine.RLTrainingEngine(self.mock_config)
    t.with_loss_fn(
        lambda *args, **kwargs: (
            sft_utils.WeightedMetric(unreduced_sum=jnp.array(0.5), denominator=jnp.array(1.0)),
            {},
        )
    )
    t.fwd_bwd(DummyPayload())

    grads_before = jax.tree.map(jnp.copy, t._accumulated_grads)
    micro_steps_before = t._micro_step_count
    train_step_before = t.train_step
    self.assertEqual(micro_steps_before, 1)
    train_entries_before = t._metrics_recorder.get_step_metrics(train_step_before).weighted_metrics["loss"]
    train_entries_before = train_entries_before.unreduced_sum.size

    with mock.patch.object(t._metrics_logger, "write_metrics") as write_metrics:
      with t.eval_context():
        t.eval_step(DummyPayload())
        t.eval_step(DummyPayload())
        t.eval_step(DummyPayload())

    # Nothing about the in-flight training step moved.
    self.assertEqual(t._micro_step_count, micro_steps_before)
    self.assertEqual(t.train_step, train_step_before)
    jax.tree.map(np.testing.assert_array_equal, grads_before, t._accumulated_grads)

    # The train buffer still holds exactly the one fwd_bwd loss: no eval leaked into it.
    train_buf = t._metrics_recorder.get_step_metrics(train_step_before)
    self.assertEqual(train_buf.weighted_metrics["loss"].unreduced_sum.size, train_entries_before)
    self.assertEqual(train_buf.mode, metrics_module.Mode.TRAIN)

    # Leaving the context writes the pass once, tagged eval, against the step it ran at --
    # not once per micro-batch, which would put three points on the curve at one x.
    self.assertEqual(write_metrics.call_count, 1)
    eval_buf = write_metrics.call_args.args[0]
    self.assertEqual(write_metrics.call_args.kwargs["mode"], metrics_module.Mode.EVAL)
    self.assertEqual(eval_buf.mode, metrics_module.Mode.EVAL)
    self.assertEqual(eval_buf.id, train_step_before)

    # All three micro-batches accumulated into that one buffer. `compute()` is elementwise,
    # so it stays per-micro-batch here; `process_metrics` is what averages it down.
    eval_loss = eval_buf.weighted_metrics["loss"]
    self.assertEqual(eval_loss.unreduced_sum.size, 3)
    self.assertAlmostEqual(float(np.mean(np.asarray(eval_loss.compute()))), 0.5, places=4)

    # The recorder is drained, so a later pass cannot re-write this one's numbers.
    self.assertEmpty(t._eval_metrics_recorder.get_metrics_history(clear_cache=False))

  def test_get_metrics_returns_one_buffer_and_a_sentinel_when_empty(self):
    """`get_metrics` returns a single buffer, matching both ABCs.

    When nothing has been recorded it returns an empty buffer identified by
    EMPTY_METRICS_BUFFER_ID rather than None, which is what Tunix's PeftTrainer does.
    """
    t = rl_engine.RLTrainingEngine(self.mock_config)
    empty = t.get_metrics(clear_cache=True)
    self.assertIsInstance(empty, engine_types.MetricsBuffer)
    self.assertEqual(empty.id, rl_engine.EMPTY_METRICS_BUFFER_ID)
    self.assertEmpty(empty.weighted_metrics)

    t.record_metrics(
        name="loss",
        metric=sft_utils.WeightedMetric(unreduced_sum=jnp.array(4.0), denominator=jnp.array(2.0)),
    )
    buf = t.get_metrics(clear_cache=True)
    self.assertIsInstance(buf, engine_types.MetricsBuffer)
    self.assertNotIsInstance(buf, list)
    self.assertIn("loss", buf.weighted_metrics)
    # A real buffer is identified by its train step, so it never collides with the sentinel.
    self.assertNotEqual(buf.id, rl_engine.EMPTY_METRICS_BUFFER_ID)

    # Draining leaves nothing behind, so the sentinel comes back.
    self.assertEqual(t.get_metrics(clear_cache=True).id, rl_engine.EMPTY_METRICS_BUFFER_ID)

  def test_get_metrics_returns_newest_and_history_stays_reachable(self):
    """Older step buffers are still readable through the recorder, and never dropped silently."""
    t = rl_engine.RLTrainingEngine(self.mock_config)
    for step in range(3):
      t.train_step = step
      t.record_metrics(name="loss", metric=jnp.array(float(step)))

    history = t._metrics_recorder.get_metrics_history(clear_cache=False)
    self.assertLen(history, 3)
    self.assertEqual([b.id for b in history], [0, 1, 2])

    # Dropping the older buffers must be audible rather than silent.
    with self.assertLogs(level="WARNING") as logs:
      newest = t.get_metrics(clear_cache=True)
    self.assertEqual(newest.id, 2)
    self.assertIn("dropping 2 older buffer", "".join(logs.output))

  def test_metrics_history_is_bounded(self):
    """The step history is a window, so a driver that never drains it cannot grow forever.

    Each retained buffer pins live device arrays, so an unbounded list would cost HBM linear in
    step count.
    """
    recorder = metrics_module.MetricsRecorder(max_buffered_steps=4)
    for step in range(10):
      recorder.buffer_metrics(train_step=step, name="loss", metric=jnp.array(float(step)))

    history = recorder.get_metrics_history(clear_cache=False)
    self.assertLen(history, 4)
    # The newest steps are the ones kept, and the step currently being written is never evicted.
    self.assertEqual([b.id for b in history], [6, 7, 8, 9])
    self.assertEqual(recorder.get_step_metrics(9).id, 9)
    self.assertEqual(recorder._dropped_buffer_count, 6)

    # Opting out is possible for drivers that drain the history themselves.
    unbounded = metrics_module.MetricsRecorder(max_buffered_steps=0)
    for step in range(10):
      unbounded.buffer_metrics(train_step=step, name="loss", metric=jnp.array(float(step)))
    self.assertLen(unbounded.get_metrics_history(clear_cache=False), 10)

    # The engine's own recorder is bounded by default.
    t = rl_engine.RLTrainingEngine(self.mock_config)
    self.assertGreater(t._metrics_recorder._max_buffered_steps, 0)

  def test_has_aux_false_drops_tuple_aux(self):
    """`has_aux=False` suppresses aux recording; `has_aux=True` keeps it.

    Both directions are asserted deliberately: checking only the `True` case would let
    an implementation that accepts the flag and ignores it pass.
    """

    def custom_loss(model, *args, **kwargs):
      unreduced_sum = jnp.sum(model.weights[...]) * 8.0
      denominator = jnp.array(4.0)
      return unreduced_sum / denominator, {
          "aux_stat": jnp.array(1.23),
          "xent_sum": unreduced_sum,
          "total_weights": denominator,
      }

    def _run(has_aux):
      t = rl_engine.RLTrainingEngine(self.mock_config)
      t.with_loss_fn(custom_loss, has_aux=has_aux)
      t.fwd_bwd(DummyPayload())
      return t.get_metrics(clear_cache=True)

    recorded = _run(has_aux=True)
    self.assertIn("aux_stat", recorded.scalar_metrics)

    dropped = _run(has_aux=False)
    self.assertNotIn("aux_stat", dropped.scalar_metrics)
    # The primary loss is still derived from xent_sum/total_weights in the aux, so
    # suppressing the aux must not suppress the loss itself.
    self.assertIn("loss", dropped.weighted_metrics)
    self.assertAlmostEqual(float(dropped.weighted_metrics["loss"].compute().item()), 6.0, places=4)

  def test_signatures_match_the_tunix_trainer_contract(self):
    """`with_loss_fn` returns self, `fwd_bwd` rejects undeclared options, `update` returns train_step."""
    t = rl_engine.RLTrainingEngine(self.mock_config)

    returned = t.with_loss_fn(
        lambda *args, **kwargs: (
            sft_utils.WeightedMetric(unreduced_sum=jnp.array(0.5), denominator=jnp.array(1.0)),
            {},
        )
    )
    self.assertIs(returned, t)

    # The contract declares no implementation-specific options, so a stray one is a caller bug.
    with self.assertRaises(TypeError):
      t.fwd_bwd(DummyPayload(), skip_jit=False)  # pylint: disable=unexpected-keyword-arg
    t.fwd_bwd(DummyPayload())
    step = t.update()
    self.assertIsInstance(step, int)
    self.assertEqual(step, t.train_step)
    self.assertEqual(step, 1)

    # With nothing accumulated, update() is a no-op that still reports the current step.
    self.assertEqual(t.update(), 1)

  def test_fwd_bwd_with_bare_weighted_metric(self):
    """A loss may return a bare WeightedMetric, carrying no aux metrics."""
    t = rl_engine.RLTrainingEngine(self.mock_config)
    payload = DummyPayload()

    def _loss_fn(model, *args, **kwargs):
      return sft_utils.WeightedMetric(
          unreduced_sum=jnp.sum(model.weights[...]) * 8.0,
          denominator=jnp.array(4.0),
      )

    t.with_loss_fn(_loss_fn)
    t.fwd_bwd(payload)

    # d(unreduced_sum)/dw is 8.0 per element; the 1/4.0 is applied once, in update().
    np.testing.assert_allclose(t._accumulated_grads["weights"], jnp.array([8.0, 8.0]), rtol=1e-5)
    metrics = t.get_metrics(clear_cache=True)
    self.assertIn("loss", metrics.weighted_metrics)
    self.assertAlmostEqual(float(metrics.weighted_metrics["loss"].compute().item()), 6.0, places=4)
    # This form carries no aux, so nothing beyond the loss is recorded.
    self.assertEmpty(metrics.scalar_metrics)

  def test_fwd_bwd_with_tunix_spelled_loss_output(self):
    """A Tunix loss function returning `tunix.sft.utils.LossOutput` is accepted and reduced.

    The expected values mirror `test_fwd_bwd_with_loss_output_and_aux_metrics`.
    """
    t = rl_engine.RLTrainingEngine(self.mock_config)
    payload = DummyPayload()

    def _tunix_loss_fn(model, *args, **kwargs):
      return sft_utils.LossOutput(
          primary_loss=sft_utils.WeightedMetric(
              unreduced_sum=jnp.sum(model.weights[...]) * 8.0,
              denominator=jnp.array(4.0),
          ),
          aux_metrics={
              "metric_a": sft_utils.WeightedMetric(unreduced_sum=jnp.array(12.0), denominator=jnp.array(3.0)),
              "metric_b": jnp.array(0.42),
          },
      )

    t.with_loss_fn(_tunix_loss_fn)
    t.fwd_bwd(payload)

    np.testing.assert_allclose(t._accumulated_grads["weights"], jnp.array([8.0, 8.0]), rtol=1e-5)
    metrics = t.get_metrics(clear_cache=True)
    self.assertIn("loss", metrics.weighted_metrics)
    self.assertIn("metric_a", metrics.weighted_metrics)
    self.assertIn("metric_b", metrics.scalar_metrics)
    self.assertAlmostEqual(float(metrics.weighted_metrics["loss"].compute().item()), 6.0, places=4)
    self.assertAlmostEqual(float(metrics.weighted_metrics["metric_a"].compute().item()), 4.0, places=4)

  def _weighted_loss_fn(self, model, *_args, **_kwargs):
    """Loss whose gradient wrt the dummy model's weights is exactly [2.0, 2.0].

    `unreduced_sum` is 8 * sum(w) = 24.0 over a denominator of 4.0, so the reported loss
    is 6.0 and each gradient element is 8.0 * compute_scale() = 2.0.
    """
    return sft_utils.WeightedMetric(unreduced_sum=jnp.sum(model.weights[...]) * 8.0, denominator=jnp.array(4.0))

  def test_gradient_norm_is_recorded_every_step(self):
    cfg = self.setup_config(gradient_clipping_threshold=0.0, grad_dtype="bfloat16")
    self.assertFalse(
        cfg.skip_step_on_spikes,
        "this test covers the default, spike-detection-off path",
    )

    t = rl_engine.RLTrainingEngine(cfg)
    t.with_loss_fn(self._weighted_loss_fn)
    t.fwd_bwd(DummyPayload())
    t.update()

    buffer = t.get_metrics(clear_cache=True)
    self.assertIn("gradient_norm", buffer.scalar_metrics)
    grad_norm = buffer.scalar_metrics["gradient_norm"]
    np.testing.assert_allclose(np.asarray(grad_norm), [np.sqrt(8.0)], rtol=1e-3)
    self.assertFalse(cfg.skip_step_on_nan)
    self.assertNotIn("step_skipped", buffer.scalar_metrics)

  def test_bf16_grads_divided_by_float32_denominator(self):
    """bf16 accumulated gradients are divided by the float32 denominator, not by a bf16 cast of it.

    bf16 holds integers exactly only up to 256, so a denominator of 257 casts to 256. The
    expected gradient is 256/257 rounded once to bf16 (0.99609375), not 1.0.
    """
    cfg = self.setup_config(gradient_clipping_threshold=0.0, grad_dtype="bfloat16")
    expected = float(jnp.asarray(np.float32(256.0) / np.float32(257.0)).astype(jnp.bfloat16))
    self.assertEqual(float(jnp.asarray(257.0, jnp.bfloat16)), 256.0, "257 must be unrepresentable in bf16")
    self.assertNotEqual(expected, 1.0)
    self.mock_from_pretrained.return_value = (DummyNNXModel(), self.mock_from_pretrained.return_value[1])
    t = rl_engine.RLTrainingEngine(cfg)
    t.with_loss_fn(
        lambda model, *_a, **_k: sft_utils.WeightedMetric(
            unreduced_sum=jnp.sum(model.weights[...]) * 256.0, denominator=jnp.array(257.0)
        )
    )
    t.compile(DummyPayload())
    t.fwd_bwd(DummyPayload())
    t.update()
    grad_norm = t.get_metrics(clear_cache=True).scalar_metrics["gradient_norm"]
    # Both elements equal, so the norm is sqrt(2) times the normalized gradient.
    np.testing.assert_allclose(np.asarray(grad_norm), [np.sqrt(2.0) * expected], rtol=1e-6)

  _SCALE = np.float32(1.0) / np.float32(13.0)

  _DENOMINATOR = 3.0

  _MICRO_BATCHES = 4

  def _run_scaled_micro_batches(self, cfg):
    """Folds `_MICRO_BATCHES` micro-batches of gradient `_SCALE` over `_DENOMINATOR` tokens into a fresh engine."""
    self.mock_from_pretrained.return_value = (DummyNNXModel(), self.mock_from_pretrained.return_value[1])
    t = rl_engine.RLTrainingEngine(cfg)
    t.with_loss_fn(
        lambda model, *_a, **_k: sft_utils.WeightedMetric(
            unreduced_sum=jnp.sum(model.weights[...]) * self._SCALE, denominator=jnp.array(self._DENOMINATOR)
        )
    )
    t.compile(DummyPayload())
    for _ in range(self._MICRO_BATCHES):
      t.fwd_bwd(DummyPayload())
    expected_sum = np.float32(0.0)
    for _ in range(self._MICRO_BATCHES):
      expected_sum = np.float32(expected_sum + self._SCALE)
    return t, expected_sum, np.float32(expected_sum / np.float32(self._DENOMINATOR * self._MICRO_BATCHES))

  def test_float32_grad_dtype_stays_float32(self):
    """Under grad_dtype=float32 the default is float32 end to end: nothing is rounded through bf16.

    Checks the values, not just the dtype, so a bf16 rounding anywhere between the sum and the
    optimizer fails here.
    """
    cfg = self.setup_config(gradient_clipping_threshold=0.0, grad_dtype="float32")
    t, expected_sum, expected_mean = self._run_scaled_micro_batches(cfg)
    for leaf in jax.tree.leaves(t._accumulated_grads):  # pylint: disable=protected-access
      self.assertEqual(leaf.dtype, jnp.float32)
      np.testing.assert_array_equal(np.asarray(leaf), np.full(leaf.shape, expected_sum))

    t.update()
    grad_norm = t.get_metrics(clear_cache=True).scalar_metrics["gradient_norm"]
    np.testing.assert_allclose(np.asarray(grad_norm), [np.sqrt(2.0) * float(expected_mean)], rtol=1e-6)

  @staticmethod
  def _memory_kinds(tree):
    return {leaf.sharding.memory_kind for leaf in jax.tree.leaves(tree) if hasattr(leaf, "sharding")}

  def test_maxtext_loss_aux_losses_are_scaled_into_the_differentiated_sum(self):
    """`maxtext_train.loss_fn`'s normalized aux losses are weighted by the token count, as its own objective is.

    Under gradient accumulation `train.py` differentiates `xent_sum + aux * total_weights` per
    micro-batch, so the engine must rebuild the same unreduced numerator from the aux dict.
    """
    aux = {
        "xent_sum": jnp.array(10.0),
        "total_weights": jnp.array(4.0),
        "moe_lb_loss": jnp.array(0.5),
        "indexer_loss": jnp.array(0.25),
        "mtp_loss": None,
    }
    loss = rl_engine._normalize_loss_output((jnp.array(0.0), aux), has_aux=False).primary_loss
    np.testing.assert_allclose(np.asarray(loss.unreduced_sum), 10.0 + (0.5 + 0.25) * 4.0)
    np.testing.assert_allclose(np.asarray(loss.denominator), 4.0)

    # bfloat16 aux losses with int32 `total_weights > 256` must promote to float32 rather than
    # rounding `total_weights` (e.g. 65537 -> 65536 in bfloat16) or losing aux precision.
    bf16_aux = {
        "xent_sum": jnp.array(10.0, jnp.float32),
        "total_weights": jnp.array(65537, jnp.int32),
        "moe_lb_loss": jnp.array(0.3, jnp.bfloat16),
        "indexer_loss": jnp.array(0.2, jnp.bfloat16),
        "mtp_loss": jnp.array(0.1, jnp.bfloat16),
    }
    expected_aux = sum(float(jnp.asarray(bf16_aux[k], jnp.float32)) for k in ("moe_lb_loss", "indexer_loss", "mtp_loss"))
    bf16_loss = rl_engine._normalize_loss_output((jnp.array(0.0), bf16_aux), has_aux=False).primary_loss
    self.assertEqual(bf16_loss.unreduced_sum.dtype, jnp.float32)
    np.testing.assert_allclose(np.asarray(bf16_loss.unreduced_sum), 10.0 + expected_aux * 65537.0, rtol=1e-6)
    self.assertEqual(bf16_loss.denominator.dtype, jnp.int32)
    self.assertEqual(int(bf16_loss.denominator), 65537)

    # Without aux losses the numerator is the cross-entropy sum alone.
    plain = rl_engine._normalize_loss_output(
        (jnp.array(0.0), {"xent_sum": jnp.array(10.0), "total_weights": jnp.array(4.0)}), has_aux=False
    ).primary_loss
    np.testing.assert_allclose(np.asarray(plain.unreduced_sum), 10.0)

    # CausalLM models emit an already-weighted `aux["aux_loss"]`; use it instead of summing
    # unweighted `moe_lb_loss` / `mtp_loss` / `indexer_loss` metrics with weight 1.0.
    weighted_causal = rl_engine._normalize_loss_output(
        (
            jnp.array(0.0, jnp.float32),
            {
                "xent_sum": jnp.array(12.0, jnp.float32),
                "total_weights": jnp.array(4.0, jnp.float32),
                "aux_loss": jnp.array(0.25, jnp.float32),
                "moe_lb_loss": jnp.array(10.0, jnp.float32),
                "mtp_loss": jnp.array(5.0, jnp.float32),
                "indexer_loss": jnp.array(0.0, jnp.float32),
            },
        ),
        has_aux=True,
    ).primary_loss
    np.testing.assert_allclose(np.asarray(weighted_causal.unreduced_sum), 12.0 + 0.25 * 4.0, rtol=1e-6)
    zero_causal = rl_engine._normalize_loss_output(
        (
            jnp.array(0.0, jnp.float32),
            {
                "xent_sum": jnp.array(12.0, jnp.float32),
                "total_weights": jnp.array(4.0, jnp.float32),
                "aux_loss": jnp.array(0.0, jnp.float32),
                "moe_lb_loss": jnp.array(10.0, jnp.float32),
                "mtp_loss": jnp.array(0.0, jnp.float32),
                "indexer_loss": jnp.array(0.0, jnp.float32),
            },
        ),
        has_aux=True,
    ).primary_loss
    np.testing.assert_allclose(np.asarray(zero_causal.unreduced_sum), 12.0, rtol=1e-6)

  def test_perplexity_is_emitted_alongside_the_loss(self):
    t = rl_engine.RLTrainingEngine(self.mock_config)
    t.with_loss_fn(self._weighted_loss_fn)
    t.fwd_bwd(DummyPayload())
    t.update()

    processed = metrics_module.MetricsLogger(self.mock_config).process_metrics(t.get_metrics(clear_cache=True))

    self.assertAlmostEqual(processed["loss"], 6.0, places=4)
    self.assertIn("perplexity", processed)
    self.assertAlmostEqual(processed["perplexity"], float(np.exp(6.0)), places=3)

  def test_prepare_weight_sync_rejects_an_unknown_transport(self):
    """An unrecognised transport must name itself rather than return empty metadata."""
    t = rl_engine.RLTrainingEngine(self.mock_config)
    with self.assertRaisesRegex(ValueError, "raidan"):
      t.prepare_weight_sync(staging_transport="raidan")

  def test_fwd_only_throttles_consecutive_calls_and_flushes_pending_metrics(self):
    """Consecutive `fwd_only` calls stay bounded by the throttler and flush stashed metrics."""
    t = rl_engine.RLTrainingEngine(self.mock_config)
    t.with_loss_fn(
        lambda *args, **kwargs: (
            sft_utils.WeightedMetric(unreduced_sum=jnp.array(0.5), denominator=jnp.array(1.0)),
            {},
        )
    )
    t.with_fwd_only_fn(lambda _, p: jnp.sum(p.token_ids))
    payload = DummyPayload(token_ids=np.ones((2, 4), np.int32))
    t.fwd_bwd(payload)
    t.update()
    # Queue now holds [fwd_bwd loss, update grad_norm + step 0 metrics] (qsize=2, full).
    self.assertTrue(t._throttler._inflight_queue.full())

    with (
        mock.patch.object(t._metrics_logger, "write_metrics") as write_metrics,
        mock.patch("jax.block_until_ready", wraps=jax.block_until_ready) as mock_block,
    ):
      for _ in range(4):
        _ = t.fwd_only(payload)
        self.assertTrue(t._throttler._inflight_queue.full())

      # Every iteration entered with a full queue, so all 4 popped and blocked.
      self.assertEqual(mock_block.call_count, 4)
      # The second iteration popped the `update` entry and flushed its stashed step-0 metrics
      # when `fwd_only` queued its computation.
      write_metrics.assert_called_once()
      self.assertIsNone(t._throttler._pending_metrics)

  def _adam_engine(self, **config_overrides):
    """Returns an engine over a fresh dummy model with a real Adam optimizer (it has moments)."""
    mesh = self.mock_from_pretrained.return_value[1]
    self.mock_from_pretrained.return_value = (DummyNNXModel(), mesh)
    cfg = self.setup_config(gradient_clipping_threshold=0.0, **config_overrides)
    with mock.patch.object(
        train_utils,
        "create_training_optimizer",
        return_value=(lambda step: jnp.array(0.1), optax.adam(0.1)),
    ):
      t = rl_engine.RLTrainingEngine(cfg)
    t.with_loss_fn(self._weighted_loss_fn)
    return t

  def _multi_leaf_adamw_engine(self, *, mesh=None, tx=None, **config_overrides):
    """Returns an engine over a 3-parameter dummy model (64 B, 32 B, and 8 B float32 weights) with AdamW."""

    class MultiLeafDummyModel(nnx.Module):

      def __init__(self):
        self.big = nnx.Param(jnp.arange(16, dtype=jnp.float32).reshape(4, 4) * 0.1)  # 64 B replicated
        self.mid = nnx.Param(jnp.arange(8, dtype=jnp.float32).reshape(4, 2) * 0.1)  # 32 B replicated
        self.bias = nnx.Param(jnp.array([0.5, -0.5], dtype=jnp.float32))  # 8 B replicated

    cfg = self.setup_config(gradient_clipping_threshold=0.0, **config_overrides)
    target_mesh = mesh if mesh is not None else self.mock_from_pretrained.return_value[1]
    self.mock_from_pretrained.return_value = (MultiLeafDummyModel(), target_mesh)
    chosen_tx = optax.adamw(0.05, weight_decay=0.01) if tx is None else tx
    with mock.patch.object(
        train_utils,
        "create_training_optimizer",
        return_value=(lambda step: jnp.array(0.05), chosen_tx),
    ):
      t = rl_engine.RLTrainingEngine(cfg)
    t.with_loss_fn(
        lambda model, *_a, **_k: sft_utils.WeightedMetric(
            unreduced_sum=jnp.sum(model.big[...] * 2.0) + jnp.sum(model.mid[...] * 3.0) + jnp.sum(model.bias[...]),
            denominator=jnp.array(2.0),
        )
    )
    return t

  def test_optimizer_device_resident_auto_compile_spikes_and_zero1(self):
    """Covers auto-compiled execution, skip_step_on_spikes, and Zero-1 interaction under a partial HBM budget."""
    # 1. Auto-compiled path (without explicit `compile()`) numerical parity and residency preservation:
    auto_results = []
    for overrides in (
        {},
        {"optimizer_memory_host_offload": True, "optimizer_device_resident_gib": 140 / 2**30},
    ):
      t = self._multi_leaf_adamw_engine(**overrides)
      for _ in range(2):
        t.fwd_bwd(DummyPayload())
        t.fwd_bwd(DummyPayload())
        t.update()
        if overrides:
          self.assertEqual(self._memory_kinds(nnx.state(t.state.optimizer)), {"device", "pinned_host"})
      self.assertTrue(t._compiled)
      auto_results.append(jax.device_get((nnx.state(t.state.model, nnx.Param), nnx.state(t.state.optimizer))))
    jax.tree.map(np.testing.assert_array_equal, auto_results[0], auto_results[1])

    # 2. Compiled `skip_step_on_spikes=True` with partial `optimizer_device_resident_gib > 0`:
    spike_overrides = {
        "optimizer_memory_host_offload": True,
        "optimizer_device_resident_gib": 140 / 2**30,
        "skip_step_on_spikes": True,
        "skip_step_interval": 6,
        "skip_step_scaling_factor": 6.0,
    }
    cfg_spikes = self.setup_config(gradient_clipping_threshold=0.0, **spike_overrides)
    real_tx = optimizers.get_optimizer(cfg_spikes, lambda step: jnp.array(0.05))
    t_spikes = self._multi_leaf_adamw_engine(tx=real_tx, **spike_overrides)
    t_spikes.with_loss_fn(
        lambda model, _cfg, data, *_a, **_k: sft_utils.WeightedMetric(
            unreduced_sum=jnp.mean(data["token_ids"])
            * (jnp.sum(model.big[...] * 2.0) + jnp.sum(model.mid[...] * 3.0) + jnp.sum(model.bias[...])),
            denominator=jnp.array(2.0),
        )
    )
    t_spikes.compile(DummyPayload(token_ids=jnp.ones((4, 2))))
    for s in (1.0, 1.1):
      t_spikes.fwd_bwd(DummyPayload(token_ids=jnp.full((4, 2), s)))
      t_spikes.update()
      np.testing.assert_array_equal(
          np.asarray(t_spikes.get_metrics(clear_cache=True).scalar_metrics["step_skipped"]), [0.0]
      )
      self.assertEqual(self._memory_kinds(nnx.state(t_spikes.state.optimizer)), {"device", "pinned_host"})

    weights_before_spike = jax.device_get(nnx.state(t_spikes.state.model, nnx.Param))
    t_spikes.fwd_bwd(DummyPayload(token_ids=jnp.full((4, 2), 1000.0)))
    t_spikes.update()
    np.testing.assert_array_equal(
        np.asarray(t_spikes.get_metrics(clear_cache=True).scalar_metrics["step_skipped"]), [1.0]
    )
    jax.tree.map(
        np.testing.assert_array_equal,
        weights_before_spike,
        jax.device_get(nnx.state(t_spikes.state.model, nnx.Param)),
    )
    self.assertEqual(self._memory_kinds(nnx.state(t_spikes.state.optimizer)), {"device", "pinned_host"})

    # 3. Zero-1 (`shard_optimizer_over_data=True`): per-device shard bytes shrink under Zero-1 and preserve parity.
    if jax.device_count() >= 2:
      data_parallelism = min(2, jax.device_count())
      tensor_parallelism = jax.device_count() // data_parallelism
      z1_states = []
      for gib in (0.0, 40 / 2**30):
        z1_overrides = {
            "optimizer_memory_host_offload": True,
            "optimizer_device_resident_gib": gib,
            "shard_optimizer_over_data": True,
            "shard_mode": "explicit",
            "ici_fsdp_parallelism": 1,
            "ici_data_parallelism": data_parallelism,
            "ici_tensor_parallelism": tensor_parallelism,
        }
        cfg_z1 = self.setup_config(gradient_clipping_threshold=0.0, **z1_overrides)
        mesh_z1 = jax.sharding.Mesh(
            maxtext_utils.create_device_mesh(cfg_z1),
            cfg_z1.mesh_axes,
            axis_types=(jax.sharding.AxisType.Explicit,) * len(cfg_z1.mesh_axes),
        )
        t_z1 = self._multi_leaf_adamw_engine(mesh=mesh_z1, **z1_overrides)
        if gib > 0.0:
          # Under Zero-1 (`__init__` settles Zero-1 up front), `big.mu` (64 B global) shards over
          # `data=2` to 32 B/device (<= 40 B budget) and is placed in `device` memory right away.
          self.assertEqual(t_z1.state.optimizer.opt_state[0].mu["big"].get_value().sharding.memory_kind, "device")
        t_z1.compile(DummyPayload(token_ids=jnp.ones((4, 2))))
        if gib > 0.0:
          self.assertEqual(t_z1.state.optimizer.opt_state[0].mu["big"].get_value().sharding.memory_kind, "device")
        for _ in range(2):
          t_z1.fwd_bwd(DummyPayload(token_ids=jnp.ones((4, 2))))
          t_z1.update()
        if gib > 0.0:
          self.assertEqual(self._memory_kinds(nnx.state(t_z1.state.optimizer)), {"device", "pinned_host"})
        z1_states.append(jax.device_get((nnx.state(t_z1.state.model, nnx.Param), nnx.state(t_z1.state.optimizer))))
      jax.tree.map(np.testing.assert_array_equal, z1_states[0], z1_states[1])

  def _nan_loss_fn(self, model, *_args, **_kwargs):
    """A loss whose gradient is NaN in every element."""
    return sft_utils.WeightedMetric(
        unreduced_sum=jnp.sum(model.weights[...]) * jnp.float32(jnp.nan), denominator=jnp.array(1.0)
    )

  def test_skip_step_on_nan_leaves_the_state_unchanged(self):
    """A non-finite gradient norm skips the step: weights and optimizer state are left as they were."""
    t = self._adam_engine(skip_step_on_nan=True)
    t.with_loss_fn(self._nan_loss_fn)
    t.compile(DummyPayload())
    before = jax.device_get((nnx.state(t.state.model, nnx.Param), nnx.state(t.state.optimizer)))
    t.fwd_bwd(DummyPayload())
    self.assertEqual(t.update(), 1, "a skipped step still counts as a step")
    after = jax.device_get((nnx.state(t.state.model, nnx.Param), nnx.state(t.state.optimizer)))
    jax.tree.map(np.testing.assert_array_equal, before, after)
    metrics = t.get_metrics(clear_cache=True).scalar_metrics
    self.assertTrue(np.isnan(np.asarray(metrics["gradient_norm"])).all())
    np.testing.assert_array_equal(np.asarray(metrics["step_skipped"]), [1.0])

    # The next finite step trains normally.
    t.with_loss_fn(self._weighted_loss_fn)
    t.fwd_bwd(DummyPayload())
    t.update()
    np.testing.assert_array_equal(np.asarray(t.get_metrics(clear_cache=True).scalar_metrics["step_skipped"]), [0.0])
    self.assertFalse(np.array_equal(np.asarray(t.state.model.weights[...]), jax.tree.leaves(before[0])[0]))

  def test_without_skip_step_on_nan_a_nan_step_is_applied(self):
    """With the guard off by default, a NaN gradient reaches the weights, and no flag is recorded."""
    t = self._adam_engine()
    self.assertFalse(t._config.skip_step_on_nan)  # pylint: disable=protected-access
    t.with_loss_fn(self._nan_loss_fn)
    t.fwd_bwd(DummyPayload())
    t.update()
    self.assertTrue(np.isnan(np.asarray(t.state.model.weights[...])).all())
    self.assertNotIn("step_skipped", t.get_metrics(clear_cache=True).scalar_metrics)

  def test_skip_step_on_spikes_with_trainable_parameters_mask(self):
    """`skip_step_on_spikes` wraps `apply_trainable_parameters_mask` and records `step_skipped`."""

    class MoEModel(nnx.Module):

      def __init__(self):
        self.router_gate = nnx.Param(jnp.array([10.0, 10.0]))
        self.weights = nnx.Param(jnp.array([1.0, 2.0]))

    moe_model = MoEModel()
    dummy_mesh = jax.sharding.Mesh(maxtext_utils.create_device_mesh(self.mock_config), self.mock_config.mesh_axes)
    self.mock_from_pretrained.return_value = (moe_model, dummy_mesh)

    cfg = self.setup_config(
        opt_type="sgd",
        skip_step_on_spikes=True,
        skip_step_interval=6,
        skip_step_scaling_factor=6.0,
        trainable_parameters_mask=["^(?!.*router_gate).*"],
    )
    real_tx = optimizers.get_optimizer(cfg, lambda step: jnp.array(0.01))
    with mock.patch.object(
        train_utils,
        "create_training_optimizer",
        return_value=(lambda step: jnp.array(0.01), real_tx),
    ):
      t = rl_engine.RLTrainingEngine(cfg)

    opt_state = nnx.to_pure_dict(nnx.state(t.state.optimizer))["opt_state"]
    self.assertIn("is_skipped", opt_state)
    self.assertIsInstance(t.state.optimizer.opt_state["inner_state"].inner_states["frozen"].inner_state, optax.EmptyState)

    t.with_loss_fn(
        lambda model, _cfg, data, *_a, **_k: (
            sft_utils.WeightedMetric(
                unreduced_sum=data["token_ids"][0, 0] * jnp.sum(model.weights[...]),
                denominator=jnp.array(1.0),
            ),
            {},
        ),
        has_aux=True,
    )
    # Two warmup steps establish the rolling baseline, then a spike triggers `is_skipped`.
    for s in (1.0, 1.1):
      t.fwd_bwd(DummyPayload(token_ids=jnp.full((2, 2), s, dtype=jnp.float32)))
      t.update()
      np.testing.assert_array_equal(np.asarray(t.get_metrics(clear_cache=True).scalar_metrics["step_skipped"]), [0.0])

    weights_before_spike = np.asarray(t.state.model.weights[...]).copy()
    t.fwd_bwd(DummyPayload(token_ids=jnp.full((2, 2), 1000.0, dtype=jnp.float32)))
    t.update()
    np.testing.assert_array_equal(np.asarray(t.get_metrics(clear_cache=True).scalar_metrics["step_skipped"]), [1.0])
    np.testing.assert_array_equal(np.asarray(t.state.model.weights[...]), weights_before_spike)


class MaxTextMoeRoutedExpertsPrecompileE2ETest(parameterized.TestCase):
  """End-to-end MoE router-replay AOT precompilation tests for MaxTextTrainingEngine."""

  def _build_moe_engine(self, num_layers: int = 1, top_k: int = 2):
    """Builds a miniature MoE MaxTextTrainingEngine for precompilation testing."""
    self.enterContext(mock.patch.dict(os.environ, {"NEW_MODEL_DESIGN": "1"}))
    num_devices = jax.device_count()
    data_parallelism = min(2, num_devices)
    tensor_parallelism = num_devices // data_parallelism
    cfg = pyconfig.initialize(
        [None, get_test_config_path()],
        model_name="qwen3.5-35b-a3b",
        override_model_config=True,
        base_num_decoder_layers=num_layers,
        num_decoder_layers=num_layers,
        num_experts=4,
        num_experts_per_tok=top_k,
        base_emb_dim=128,
        base_num_query_heads=2,
        base_num_kv_heads=2,
        head_dim=128,
        base_mlp_dim=128,
        base_moe_mlp_dim=128,
        vocab_size=256,
        attention="dot_product",
        megablox=False,
        use_mrope=False,
        partial_rotary_factor=0.25,
        scan_layers=False,
        ici_data_parallelism=data_parallelism,
        ici_fsdp_parallelism=1,
        ici_tensor_parallelism=tensor_parallelism,
        run_name="maxtext_moe_routed_experts_precompile_e2e_test",
        base_output_directory=self.create_tempdir().full_path,
        init_weights_seed=42,
        micro_batch_size_to_train_on=2,
        max_target_length=8,
        gradient_accumulation_steps=1,
        warmup_steps_fraction=0.0,
        learning_rate=1e-2,
        enable_dropout=False,
        record_internal_nn_metrics=False,
        enable_tensorboard=False,
        tensorboard_dir=self.create_tempdir().full_path,
        skip_jax_distributed_system=True,
        enable_checkpointing=False,
        profiler_steps=0,
        use_weight_converter=False,
        dtype="float32",
        weight_dtype="float32",
        grad_dtype="float32",
    )
    mesh = jax.sharding.Mesh(maxtext_utils.create_device_mesh(cfg), cfg.mesh_axes)
    engine = rl_engine.RLTrainingEngine(
        cfg,
        mesh=mesh,
        wrap_with_tunix_adapter=True,
        tokenizer_pad_id=0,
    )
    # The real config, not a SimpleNamespace stub: grpo_loss_fn reads more fields over time,
    # and the dataclass defaults keep this test from breaking each time Tunix adds one.
    algo_config = algorithm_config.GRPOConfig(
        beta=0.0,
        epsilon=0.2,
        epsilon_high=0.2,
        loss_algo="grpo",
        loss_agg_mode="token-mean",
        kl_loss_mode="low_var_kl",
        kl_clamp_value=None,
    )
    algo_config.temperature = 1.0  # init=False on AlgorithmConfig.
    engine.with_loss_fn(algo_core.grpo_loss_fn, has_aux=True)
    engine.with_gen_model_input_fn(
        lambda payload: {
            "train_example": payload,
            "algo_config": algo_config,
            "pad_id": 0,
            "eos_id": 2,
        }
    )
    trace_counts = {"fwd_bwd": 0, "update": 0}
    orig_fwd_bwd = engine._fwd_bwd_kernel
    orig_update = engine._update_kernel

    def traced_fwd_bwd(*args, **kwargs):
      trace_counts["fwd_bwd"] += 1
      return orig_fwd_bwd(*args, **kwargs)

    def traced_update(*args, **kwargs):
      trace_counts["update"] += 1
      return orig_update(*args, **kwargs)

    engine._fwd_bwd_kernel = traced_fwd_bwd
    engine._update_kernel = traced_update
    return engine, trace_counts

  @parameterized.named_parameters(
      ("padded_moe_routed_experts", "padded"),
      ("packed_moe_routed_experts", "packed"),
  )
  def test_first_real_step_is_served_from_compiled_executables(self, layout: str):
    num_layers, top_k = 1, 2
    engine, trace_counts = self._build_moe_engine(num_layers=num_layers, top_k=top_k)

    if layout == "padded":
      dummy_payload = datatypes.RLTrainerPayload(
          prompt_ids=np.zeros((2, 2), dtype=np.int32),
          prompt_mask=np.zeros((2, 2), dtype=np.int32),
          completion_ids=np.zeros((2, 3), dtype=np.int32),
          completion_mask=np.zeros((2, 3), dtype=np.int32),
          advantages=np.zeros((2,), dtype=np.float32),
          old_per_token_logps=np.zeros((2, 3), dtype=np.float32),
          routed_experts=np.empty((2, 5, 0, 0), dtype=np.int16),
      )
      real_payload = datatypes.RLTrainerPayload(
          prompt_ids=np.array([[10, 11], [12, 0]], dtype=np.int32),
          prompt_mask=np.array([[1, 1], [1, 0]], dtype=np.int32),
          completion_ids=np.array([[20, 21, 2], [22, 2, 0]], dtype=np.int32),
          completion_mask=np.array([[1, 1, 1], [1, 1, 0]], dtype=np.int32),
          advantages=np.array([1.0, -1.0], dtype=np.float32),
          old_per_token_logps=np.full((2, 3), -0.5, dtype=np.float32),
          routed_experts=np.zeros((2, 5, num_layers, top_k), dtype=np.int16),
      )
    else:
      dummy_payload = datatypes.RLTrainerPayload(
          prompt_ids=np.zeros((2, 0), dtype=np.int32),
          prompt_mask=np.zeros((2, 0), dtype=np.int32),
          completion_ids=np.zeros((2, 8), dtype=np.int32),
          completion_mask=np.zeros((2, 8), dtype=np.int32),
          advantages=np.zeros((2, 8), dtype=np.float32),
          old_per_token_logps=np.zeros((2, 8), dtype=np.float32),
          routed_experts=np.empty((2, 8, 0, 0), dtype=np.int16),
          segment_ids=np.zeros((2, 8), dtype=np.int32),
          segment_positions=np.zeros((2, 8), dtype=np.int32),
          num_segments=9,
      )
      real_payload = datatypes.RLTrainerPayload(
          prompt_ids=np.zeros((2, 0), dtype=np.int32),
          prompt_mask=np.zeros((2, 0), dtype=np.int32),
          completion_ids=np.array(
              [[10, 11, 20, 21, 2, 0, 0, 0], [12, 22, 2, 0, 0, 0, 0, 0]],
              dtype=np.int32,
          ),
          completion_mask=np.array(
              [[0, 0, 1, 1, 1, 0, 0, 0], [0, 1, 1, 0, 0, 0, 0, 0]],
              dtype=np.int32,
          ),
          advantages=np.array(
              [
                  [0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0],
                  [0.0, -1.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
              ],
              dtype=np.float32,
          ),
          old_per_token_logps=np.full((2, 8), -0.5, dtype=np.float32),
          routed_experts=np.zeros((2, 8, num_layers, top_k), dtype=np.int16),
          segment_ids=np.array(
              [[1, 1, 1, 1, 1, 0, 0, 0], [1, 1, 1, 0, 0, 0, 0, 0]],
              dtype=np.int32,
          ),
          segment_positions=np.array(
              [[0, 1, 2, 3, 4, 0, 0, 0], [0, 1, 2, 0, 0, 0, 0, 0]],
              dtype=np.int32,
          ),
          num_segments=9,
      )

    engine.compile(dummy_payload)
    self.assertTrue(engine._compiled)
    # One `fwd_bwd` trace: every micro-batch runs the same kernel, and `accumulate` is a kernel of its own.
    self.assertEqual(trace_counts, {"fwd_bwd": 1, "update": 1})
    traces_after_compile = dict(trace_counts)
    params_before = jax.tree.map(np.asarray, nnx.state(engine.model, nnx.Param))

    with mock.patch.object(engine, "_compile_for_batch", wraps=engine._compile_for_batch) as mock_compile:
      tok = engine.fwd_bwd(real_payload)
      self.assertIsInstance(tok, jax.Array)
      step = engine.update()
      mock_compile.assert_not_called()

    self.assertEqual(step, 1)
    self.assertEqual(trace_counts, traces_after_compile)
    params_after = nnx.state(engine.model, nnx.Param)
    self.assertTrue(
        any(
            not np.allclose(a, b)
            for a, b in zip(
                jax.tree.leaves(params_before),
                jax.tree.leaves(params_after),
                strict=True,
            )
        )
    )

  @parameterized.named_parameters(
      ("padded_adapter_logps", "padded"),
      ("packed_adapter_logps", "packed"),
  )
  def test_fwd_only_computes_per_token_logps_with_tunix_adapter(self, layout: str):
    """`fwd_only` passes `TunixMaxTextAdapter` to `fn`, caches across weight updates, and matches eager logps."""
    num_layers, top_k = 1, 2
    engine, _ = self._build_moe_engine(num_layers=num_layers, top_k=top_k)
    seen_model_types: list[type[Any]] = []

    def logps_fn(
        model: nnx.Module,
        payload: datatypes.RLTrainerPayload,
        *,
        pad_id: int,
        eos_id: int,
        temperature: float,
        chunk_size: int,
    ) -> jax.Array:
      seen_model_types.append(type(model))
      graphdef, state = nnx.split(model)
      return rl_common.compute_per_token_logps(
          graphdef,
          state,
          prompt_tokens=jnp.asarray(payload.prompt_ids),
          completion_tokens=jnp.asarray(payload.completion_ids),
          pad_id=pad_id,
          eos_id=eos_id,
          stop_gradient=True,
          return_entropy=False,
          segment_ids=(None if payload.segment_ids is None else jnp.asarray(payload.segment_ids)),
          segment_positions=(None if payload.segment_positions is None else jnp.asarray(payload.segment_positions)),
          temperature=temperature,
          chunk_size=chunk_size,
          routed_experts=(None if payload.routed_experts is None else jnp.asarray(payload.routed_experts)),
      )

    if layout == "padded":
      payload = datatypes.RLTrainerPayload(
          prompt_ids=np.array([[10, 11], [12, 0]], dtype=np.int32),
          prompt_mask=np.array([[1, 1], [1, 0]], dtype=np.int32),
          completion_ids=np.array([[20, 21, 2], [22, 2, 0]], dtype=np.int32),
          completion_mask=np.array([[1, 1, 1], [1, 1, 0]], dtype=np.int32),
          advantages=np.array([1.0, -1.0], dtype=np.float32),
          old_per_token_logps=np.full((2, 3), -0.5, dtype=np.float32),
          routed_experts=np.zeros((2, 5, num_layers, top_k), dtype=np.int16),
      )
    else:
      payload = datatypes.RLTrainerPayload(
          prompt_ids=np.zeros((2, 0), dtype=np.int32),
          prompt_mask=np.zeros((2, 0), dtype=np.int32),
          completion_ids=np.array(
              [[10, 11, 20, 21, 2, 0, 0, 0], [12, 22, 2, 0, 0, 0, 0, 0]],
              dtype=np.int32,
          ),
          completion_mask=np.array(
              [[0, 0, 1, 1, 1, 0, 0, 0], [0, 1, 1, 0, 0, 0, 0, 0]],
              dtype=np.int32,
          ),
          advantages=np.array(
              [
                  [0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0],
                  [0.0, -1.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
              ],
              dtype=np.float32,
          ),
          old_per_token_logps=np.full((2, 8), -0.5, dtype=np.float32),
          routed_experts=np.zeros((2, 8, num_layers, top_k), dtype=np.int16),
          segment_ids=np.array(
              [[1, 1, 1, 1, 1, 0, 0, 0], [1, 1, 1, 0, 0, 0, 0, 0]],
              dtype=np.int32,
          ),
          segment_positions=np.array(
              [[0, 1, 2, 3, 4, 0, 0, 0], [0, 1, 2, 0, 0, 0, 0, 0]],
              dtype=np.int32,
          ),
          num_segments=9,
      )

    bound_logps_fn = functools.partial(logps_fn, pad_id=0, eos_id=2, temperature=1.0, chunk_size=0)
    engine.with_fwd_only_fn(bound_logps_fn)
    logps_before = engine.fwd_only(payload)
    self.assertEqual(seen_model_types, [tunix_adapter.TunixMaxTextAdapter])
    compiled_before = engine._compiled_fwd_only
    self.assertIsNotNone(compiled_before)

    with engine._sharding_ctx():
      expected_before = bound_logps_fn(engine.model, payload)
    np.testing.assert_allclose(
        np.asarray(logps_before),
        np.asarray(expected_before),
        rtol=1e-5,
        atol=1e-5,
    )

    # A training update updates live weights without invalidating cache.
    engine.fwd_bwd(payload)
    engine.update()
    traces_before = len(seen_model_types)
    logps_after = engine.fwd_only(payload)
    self.assertIs(engine._compiled_fwd_only, compiled_before)
    self.assertLen(seen_model_types, traces_before)

    with engine._sharding_ctx():
      expected_after = bound_logps_fn(engine.model, payload)
    np.testing.assert_allclose(
        np.asarray(logps_after),
        np.asarray(expected_after),
        rtol=1e-5,
        atol=1e-5,
    )
    self.assertFalse(np.allclose(np.asarray(logps_before), np.asarray(logps_after)))


class EngineConstructorTest(absltest.TestCase):
  """Unmocked constructor checks on a tiny real model."""

  def test_construction_without_a_mesh(self):
    """`from_pretrained` returns (model, mesh) when it derives the mesh itself."""
    cfg = pyconfig.initialize(
        [
            "rl_engine_test.py",
            get_test_config_path("base.yml"),
            "model_name=default",
            "run_name=engine_constructor_test",
            "enable_checkpointing=False",
            "convert_checkpoint_if_possible=False",
            "init_weights_seed=42",
            "dtype=float32",
            "weight_dtype=float32",
            "grad_dtype=float32",
            "enable_tensorboard=False",
            "record_internal_nn_metrics=False",
            "skip_jax_distributed_system=True",
            "gradient_accumulation_steps=1",
            "vocab_size=8",
            "base_emb_dim=8",
            "base_mlp_dim=16",
            "base_num_decoder_layers=2",
            "base_num_query_heads=2",
            "base_num_kv_heads=2",
            "head_dim=4",
            "per_device_batch_size=1",
            "max_target_length=4",
        ]
    )
    engine = rl_engine.RLTrainingEngine(cfg, mesh=None)

    self.assertIsInstance(engine.model, nnx.Module)
    self.assertIsNotNone(engine._mesh, "engine did not adopt the derived mesh")  # pylint: disable=protected-access


if __name__ == "__main__":
  absltest.main()
