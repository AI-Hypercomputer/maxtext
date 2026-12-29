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

"""Unit tests for MaxText training engine."""

# pylint: disable=protected-access

import contextlib
import dataclasses
import functools
import inspect
import json
import os
import subprocess
import sys
import types
from typing import Any, NamedTuple
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
from flax import nnx
from flax import struct
import jax
from jax.experimental.layout import Format
import jax.numpy as jnp
from maxtext.common import checkpoint_context
from maxtext.common import train_state_nnx
from maxtext.configs import pyconfig
from maxtext.configs import types as config_types
from maxtext.integration.tunix import tunix_adapter
from maxtext.optimizers import optimizers
from maxtext.training_engine import base_engine
from maxtext.training_engine import checkpointing
from maxtext.training_engine import engine_kernels
from maxtext.training_engine import engine_sharding
from maxtext.training_engine import engine_types
from maxtext.training_engine import maxtext_engine
from maxtext.training_engine import maxtext_engine_compile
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
import orbax.checkpoint as ocp_v0
from orbax.checkpoint import pathways as ocp_pathways
from orbax.checkpoint import v1 as ocp
import pytest
from tunix.rl import common as rl_common
from tunix.rl.algo import algo_core
from tunix.rl.algo import algorithm_config
from tunix.rl.common import datatypes
from tunix.rl.train import abstract_trainer
from tunix.sft import utils as sft_utils

# training_engine imports tunix, so these tests need the post-training dependency bundle.
pytestmark = [pytest.mark.post_training]

# Where Orbax resolves the array handler a checkpointer saves and restores `jax.Array` leaves with.
_GET_ARRAY_HANDLER = "orbax.checkpoint.experimental.v1._src.serialization.registration.get_array_handler"


class DummyNNXModel(nnx.Module):

  def __init__(self):
    self.weights = nnx.Param(jnp.array([1.0, 2.0]))


class DummyStatefulNNXModel(nnx.Module):
  """A model whose state is not all `nnx.Param`, so `rest` is non-empty.

  `DummyNNXModel` is parameter-only, which makes `nnx.split(model, nnx.Param, ...)` return an
  empty `rest` and every publish of non-parameter state a no-op. Real models carry RNG
  counters and batch statistics, so one model here has to as well.
  """

  def __init__(self):
    self.weights = nnx.Param(jnp.array([1.0, 2.0]))
    self.calls = nnx.BatchStat(jnp.array(0.0))


class _TestRouterBiasVar(nnx.Variable):
  """Custom non-Param variable mirroring MoE router bias state."""


class _DropoutStatefulNNXModel(nnx.Module):
  """Minimal NNX model carrying Param, RngState (dropout), BatchStat, and a custom Variable."""

  def __init__(self, seed: int = 0):
    self.weights = nnx.Param(jnp.array([1.0, -2.0, 0.5, 1.5], dtype=jnp.float32))
    self.dropout = nnx.Dropout(rate=0.5, rngs=nnx.Rngs(dropout=seed))
    self.calls = nnx.BatchStat(jnp.array(0.0, dtype=jnp.float32))
    self.router_bias = _TestRouterBiasVar(jnp.array([0.1, -0.2, 0.3, -0.4], dtype=jnp.float32))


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


def _nested_tuples(value):
  """A logical axis rule set with every list turned into a tuple, so two spellings of it compare equal."""
  return tuple(_nested_tuples(v) for v in value) if isinstance(value, (list, tuple)) else value


class MaxTextTrainingEngineTest(parameterized.TestCase):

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

  def test_raises_type_error_for_non_pyconfig(self):
    invalid_config = engine_types.TrainingConfig()
    with self.assertRaises(TypeError):
      maxtext_engine.MaxTextTrainingEngine(invalid_config)  # pytype: disable=wrong-arg-types

  def test_raises_value_error_for_missing_model_name(self):
    with self.assertRaises(ValueError):
      self.setup_config(model_name="")

  def test_raises_value_error_when_model_builder_returns_no_mesh(self):
    self.mock_from_pretrained.return_value = (DummyNNXModel(), None)
    with self.assertRaisesRegex(ValueError, r"Model builder must provide or derive a device mesh\."):
      maxtext_engine.MaxTextTrainingEngine(self.mock_config)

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
    self.assertIs(maxtext_engine.MaxTextTrainingEngine, rl_engine.RLTrainingEngine)
    unimplemented_stubs = {"from_configs"}
    implemented_on_base = {
        "model",
        "optimizer",
        "state",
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
      if name.startswith("_") or name in unimplemented_stubs:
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
    for name in maxtext_engine_compile.AbstractMaxTextEngine.__dict__:
      if name.startswith("_") or not hasattr(base_engine.BaseTrainingEngine, name):
        continue
      base_sig = inspect.signature(getattr(base_engine.BaseTrainingEngine, name))
      abstract_sig = inspect.signature(getattr(maxtext_engine_compile.AbstractMaxTextEngine, name))
      self.assertEqual(
          [(p.name, p.kind, p.default) for p in base_sig.parameters.values()],
          [(p.name, p.kind, p.default) for p in abstract_sig.parameters.values()],
          msg=f"Signature drift for AbstractMaxTextEngine.{name}",
      )
    t = maxtext_engine.MaxTextTrainingEngine(self.mock_config)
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

  def test_compiled_steps_publish_weights_and_non_param_state(self):
    """Exercises the cached pure-state path end to end, which nothing else on CPU does.

    Three conditions have to hold at once for the cache to be involved, and no other test
    here meets all three: the model must have non-`Param` state (otherwise `_publish_model_rest`
    is vacuous), `compile()` or a training step must run (seeding the pure-state cache), and
    `update()` must run (to exercise `_publish_state`). Two steps rather than one, because the interesting failure is the
    second step reading a stale or wrongly-partitioned cache written by the first.
    """
    mesh = jax.sharding.Mesh(
        maxtext_utils.create_device_mesh(self.mock_config),
        self.mock_config.mesh_axes,
    )
    self.mock_from_pretrained.return_value = (DummyStatefulNNXModel(), mesh)
    t = maxtext_engine.MaxTextTrainingEngine(self.mock_config)

    def loss_fn(model, *_args, **_kwargs):
      # Mutating a non-`Param` makes `new_rest` differ from the cached `rest`; scaling the
      # loss by it turns a stale publish into a wrong gradient, not just a wrong counter.
      model.calls.value = model.calls.value + 1.0
      return (
          sft_utils.WeightedMetric(
              unreduced_sum=jnp.sum(model.weights.value) * model.calls.value,
              denominator=jnp.array(1.0),
          ),
          {},
      )

    t.with_loss_fn(loss_fn)
    payload = DummyPayload()
    before = np.asarray(t.model.weights.value)

    t.compile(payload)
    self.assertIsNotNone(t._params_pure, "compile() did not seed the pure-state cache")
    for _ in range(2):
      t.fwd_bwd(payload)
      t.update()

    self.assertIsNotNone(t._params_pure, "the pure-state cache was unexpectedly cleared")
    # `nnx.update` is the publish barrier: the live module must track the cache.
    self.assertEqual(float(t.model.calls.value), 2.0)
    self.assertGreater(float(np.abs(np.asarray(t.model.weights.value) - before).max()), 0.0)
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
    t = maxtext_engine.MaxTextTrainingEngine(self.mock_config)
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
      t = maxtext_engine.MaxTextTrainingEngine(config)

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

  def test_trainable_parameters_mask_logs_only_once(self):
    """apply_trainable_parameters_mask logs parameter summary only once."""
    config = self.setup_config(trainable_parameters_mask=["^(?!.*router_gate).*"])
    base_opt = optax.sgd(0.1)
    with mock.patch.object(optimizers.max_logging, "log") as mock_log:
      tx = optimizers.apply_trainable_parameters_mask(base_opt, config)
      params = {"router_gate": jnp.zeros(2), "weights": jnp.zeros(2)}
      state = tx.init(params)
      initial_log_count = mock_log.call_count
      self.assertGreater(initial_log_count, 0)

      # Subsequent update calls should not log again.
      tx.update(params, state, params)
      tx.update(params, state, params)
      self.assertEqual(mock_log.call_count, initial_log_count)

  @mock.patch.object(checkpointing.ocp.training, "Checkpointer")
  def test_max_text_trainer_checkpoint_manager_init(self, mock_checkpointer):
    mock_config = self.setup_config(
        enable_checkpointing=True,
        checkpoint_storage_use_ocdbt=False,
        checkpoint_storage_use_zarr3=False,
    )

    _ = maxtext_engine.MaxTextTrainingEngine(mock_config)
    mock_checkpointer.assert_called_once()
    (directory,), kwargs = mock_checkpointer.call_args
    self.assertEqual(directory, mock_config.checkpoint_dir)
    context = kwargs["context"]
    self.assertFalse(context.array.saving.use_ocdbt)
    self.assertFalse(context.array.saving.use_zarr3)
    self.assertEqual(
        context.memory.transfer_concurrent_bytes,
        mock_config.checkpoint_storage_device_host_concurrent_gb * 10**9,
    )
    # Orbax's default deadline for the background half of a save.
    self.assertIsNone(mock_config.async_checkpointing_timeout_secs)
    self.assertEqual(context.asynchronous.timeout_secs, checkpointing.ocp.Context().asynchronous.timeout_secs)
    self.assertEqual(context.pathways.checkpointing_impl, ocp_pathways.CheckpointingImpl.NO_DISPATCHER)
    policies = ocp.training.save_decision_policies
    save_decision_policy = kwargs["save_decision_policy"]
    self.assertIsInstance(save_decision_policy, policies.AnySavePolicy)
    self.assertEqual(
        [type(policy) for policy in save_decision_policy.policies],
        [policies.FixedIntervalPolicy, policies.PreemptionCheckpointingPolicy, policies.InitialSavePolicy],
    )
    self.assertEqual(save_decision_policy.policies[0].interval, mock_config.checkpoint_period)
    self.assertIsInstance(kwargs["preservation_policy"], ocp.training.preservation_policies.LatestN)
    self.assertEqual(kwargs["preservation_policy"].n, mock_config.max_num_checkpoints_to_keep)

  @mock.patch.object(checkpointing.ocp.training, "Checkpointer")
  def test_max_text_trainer_checkpoint_manager_init_custom_storage_options(self, mock_checkpointer):
    mock_config = self.setup_config(
        enable_checkpointing=True,
        checkpoint_storage_use_ocdbt=True,
        checkpoint_storage_use_zarr3=True,
        checkpoint_storage_device_host_concurrent_gb=16,
        async_checkpointing_timeout_secs=600,
        max_num_checkpoints_to_keep=None,
    )

    _ = maxtext_engine.MaxTextTrainingEngine(mock_config)
    kwargs = mock_checkpointer.call_args.kwargs
    context = kwargs["context"]
    self.assertTrue(context.array.saving.use_ocdbt)
    self.assertTrue(context.array.saving.use_zarr3)
    self.assertEqual(context.memory.transfer_concurrent_bytes, 16 * 10**9)
    self.assertEqual(context.asynchronous.timeout_secs, 600)
    # None keeps every checkpoint.
    self.assertIsNone(kwargs["preservation_policy"].n)

  @mock.patch.object(checkpointing.ocp.training, "Checkpointer")
  def test_max_text_trainer_checkpoint_multiprocessing_options(self, mock_checkpointer):
    mp_options = ocp.options.MultiprocessingOptions(
        primary_host=0, active_processes={0}, barrier_sync_key_prefix="trainer"
    )

    _ = maxtext_engine.MaxTextTrainingEngine(
        self.setup_config(enable_checkpointing=True), checkpoint_multiprocessing_options=mp_options
    )

    self.assertEqual(mock_checkpointer.call_args.kwargs["context"].multiprocessing, mp_options)
    self.assertEqual(self.mock_from_pretrained.call_args.kwargs["multiprocessing_options"], mp_options.v0())

  def test_checkpoint_manager_round_trip_with_active_processes(self):
    config = self.setup_config(enable_checkpointing=True)
    # Orbax creates the root directory from the primary host of `active_processes`.
    checkpoint_dir = os.path.join(config.checkpoint_dir, "trainer_only")
    mp_options = ocp.options.MultiprocessingOptions(primary_host=0, active_processes={0})
    try:
      manager = checkpointing.CheckpointManager(checkpoint_dir, config, multiprocessing_options=mp_options)
    except NotImplementedError:
      self.skipTest("Requires orbax-checkpoint with google/orbax@82a088d702 (google/orbax#3827).")
    model = DummyNNXModel()

    self.assertTrue(os.path.isdir(checkpoint_dir))
    self.assertTrue(manager.save_checkpoint(1, checkpointing.CheckpointState(model=model)))
    manager.wait_until_finished()
    model.weights.set_value(jnp.zeros_like(model.weights.get_value()))
    step, _ = manager.restore_checkpoint(checkpointing.CheckpointState(model=model))
    manager.close()

    self.assertEqual(step, 1)
    np.testing.assert_array_equal(model.weights.get_value(), [1.0, 2.0])

  def test_checkpoint_manager_rejects_invalid_multiprocessing_options(self):
    config = self.setup_config(enable_checkpointing=True)
    with self.assertRaisesRegex(ValueError, "must be in active_processes"):
      checkpointing.CheckpointManager(
          config.checkpoint_dir,
          config,
          multiprocessing_options=ocp.options.MultiprocessingOptions(primary_host=0, active_processes={4, 5}),
      )
    with self.assertRaisesRegex(ValueError, "must be non-empty"):
      checkpointing.CheckpointManager(
          config.checkpoint_dir,
          config,
          multiprocessing_options=ocp.options.MultiprocessingOptions(primary_host=None, active_processes=set()),
      )

  @mock.patch.object(checkpointing.ocp.training, "Checkpointer")
  def test_checkpoint_manager_omits_initial_save_policy_when_save_checkpoint_on_start_is_false(self, mock_checkpointer):
    mock_config = self.setup_config(
        enable_checkpointing=True,
        save_checkpoint_on_start=False,
    )

    _ = maxtext_engine.MaxTextTrainingEngine(mock_config)
    policies = ocp.training.save_decision_policies
    save_decision_policy = mock_checkpointer.call_args.kwargs["save_decision_policy"]
    self.assertEqual(
        [type(policy) for policy in save_decision_policy.policies],
        [policies.FixedIntervalPolicy, policies.PreemptionCheckpointingPolicy],
    )

  @mock.patch.object(checkpointing.ocp.training, "Checkpointer")
  def test_checkpointing_disabled_ignores_derived_checkpoint_dir(self, mock_checkpointer):
    mock_config = self.setup_config(
        enable_checkpointing=False,
        checkpoint_dir=self.create_tempdir().full_path,
    )

    t = maxtext_engine.MaxTextTrainingEngine(mock_config)
    self.assertEqual(t._checkpoint_dir(), "")
    mock_checkpointer.assert_not_called()

  @mock.patch.dict("os.environ", {"ENABLE_PATHWAYS_PERSISTENCE": "1"})
  @mock.patch(_GET_ARRAY_HANDLER, return_value=type("CloudPathwaysArrayHandler", (), {})())
  def test_verify_pathways_persistence(self, mock_get_array_handler):
    context = checkpoint_context.build_context(enable_pathways_persistence=True)

    checkpointing._verify_pathways_persistence(context)

    mock_get_array_handler.assert_called_once_with(context)
    self.assertEqual(context.pathways.checkpointing_impl, ocp_pathways.CheckpointingImpl.PERSISTENCE)

  @mock.patch.dict("os.environ", {"ENABLE_PATHWAYS_PERSISTENCE": "1"})
  @mock.patch(_GET_ARRAY_HANDLER, return_value=type("ArrayHandler", (), {})())
  def test_pathways_persistence_fallback_handler_raises(self, mock_get_array_handler):
    """An explicit request that resolves to the controller-side handler fails loudly."""
    context = checkpoint_context.build_context(enable_pathways_persistence=True)
    for _ in range(2):
      with self.assertRaisesRegex(checkpointing.PathwaysCheckpointingUnavailableError, "ArrayHandler"):
        checkpointing._verify_pathways_persistence(context)
    self.assertEqual(mock_get_array_handler.call_count, 2)

  @mock.patch.dict("os.environ", {"ENABLE_PATHWAYS_PERSISTENCE": "1"})
  def test_pathways_persistence_resolution_failure_raises(self):
    context = checkpoint_context.build_context(enable_pathways_persistence=True)
    for error in (NotImplementedError("no pathways"), ImportError("no pathways"), AttributeError("no pathways")):
      with self.subTest(error=type(error).__name__):
        with mock.patch(_GET_ARRAY_HANDLER, side_effect=error):
          with self.assertRaisesRegex(checkpointing.PathwaysCheckpointingUnavailableError, "no pathways") as cm:
            checkpointing._verify_pathways_persistence(context)
        self.assertIs(cm.exception.__cause__, error)

  @mock.patch.dict("os.environ", {"ENABLE_PATHWAYS_PERSISTENCE": ""})
  @mock.patch(_GET_ARRAY_HANDLER)
  def test_pathways_persistence_not_requested_is_a_no_op(self, mock_get_array_handler):
    mgr = checkpointing.CheckpointManager(self.create_tempdir().full_path, self.setup_config(enable_checkpointing=True))
    mgr.close()
    mock_get_array_handler.assert_not_called()

  @mock.patch.dict("os.environ", {"ENABLE_PATHWAYS_PERSISTENCE": "1"})
  @mock.patch(_GET_ARRAY_HANDLER)
  def test_pathways_persistence_requires_a_gcs_checkpoint_dir(self, mock_get_array_handler):
    cfg = self.setup_config(
        enable_checkpointing=True,
        checkpoint_storage_use_ocdbt=False,
        checkpoint_storage_use_zarr3=False,
    )
    with self.assertRaisesRegex(ValueError, "gs://"):
      checkpointing.CheckpointManager(self.create_tempdir().full_path, cfg)
    mock_get_array_handler.assert_not_called()

  @mock.patch.dict("os.environ", {"ENABLE_PATHWAYS_PERSISTENCE": "1"})
  @mock.patch.object(checkpointing.ocp.training, "Checkpointer")
  @mock.patch(_GET_ARRAY_HANDLER, return_value=type("CloudPathwaysArrayHandler", (), {})())
  def test_pathways_persistence_accepts_only_a_fuse_mounted_local_dir(self, _, mock_checkpointer):
    cfg = self.setup_config(
        enable_checkpointing=True,
        checkpoint_storage_use_ocdbt=False,
        checkpoint_storage_use_zarr3=False,
    )
    mounts = self.create_tempfile(
        content=(
            "overlay / overlay rw,relatime 0 0\n"
            "fusectl /sys/fs/fuse/connections fusectl rw 0 0\n"
            "my-rapid-bucket /gcs/ckpt fuse.gcsfuse rw,nosuid,nodev 0 0\n"
            "tmpfs /gcs/ckpt/scratch tmpfs rw 0 0\n"
            "bucket-b /gcs/my\\040ckpt fuse.gcsfuse rw 0 0\n"
            "bucket-c /gcs/hidden fuse.gcsfuse rw 0 0\n"
            "tmpfs /gcs/hidden tmpfs rw 0 0\n"
            "tmpfs /gcs/remounted tmpfs rw 0 0\n"
            "bucket-d /gcs/remounted fuse.gcsfuse rw 0 0\n"
        )
    ).full_path
    with mock.patch.object(checkpointing, "_MOUNTS_FILE", mounts):
      # A sibling of the mount point, a non-FUSE mount nested in it, fusectl, the rootfs, and a
      # FUSE mount hidden by a later tmpfs mount over the same mount point.
      for rejected in (
          "/gcs/ckptx/run",
          "/gcs/ckpt/scratch/run",
          "/sys/fs/fuse/connections/run",
          "/var/run",
          "/gcs/hidden/run",
      ):
        with self.subTest(rejected=rejected):
          with self.assertRaisesRegex(ValueError, "gs:// URI or a path on a FUSE mount"):
            checkpointing.CheckpointManager(rejected, cfg)
      mock_checkpointer.assert_not_called()

      # A plain FUSE mount, one whose mount point has a space, and one mounted over a tmpfs.
      accepted = ("/gcs/ckpt/run/checkpoints/", "/gcs/my ckpt/run/", "/gcs/remounted/run/")
      for path in accepted:
        with self.subTest(accepted=path):
          checkpointing.CheckpointManager(path, cfg)
          self.assertEqual(mock_checkpointer.call_args.args[0], path)
    self.assertEqual(mock_checkpointer.call_count, len(accepted))

    with mock.patch.object(checkpointing, "_MOUNTS_FILE", "/nonexistent/mounts"):
      with self.assertRaisesRegex(ValueError, "FUSE mount"):
        checkpointing.CheckpointManager("/gcs/ckpt/run/checkpoints/", cfg)

  @mock.patch.dict("os.environ", {"ENABLE_PATHWAYS_PERSISTENCE": "1"})
  @mock.patch(_GET_ARRAY_HANDLER)
  def test_pathways_persistence_rejects_ocdbt_and_zarr3(self, mock_get_array_handler):
    for use_ocdbt, use_zarr3 in ((True, True), (True, False), (False, True)):
      with self.subTest(use_ocdbt=use_ocdbt, use_zarr3=use_zarr3):
        cfg = self.setup_config(
            enable_checkpointing=True,
            checkpoint_storage_use_ocdbt=use_ocdbt,
            checkpoint_storage_use_zarr3=use_zarr3,
        )
        with self.assertRaisesRegex(ValueError, "incompatible with OCDBT and Zarr3"):
          checkpointing.CheckpointManager("gs://bucket/checkpoints", cfg)
    mock_get_array_handler.assert_not_called()

  @mock.patch.dict("os.environ", {"ENABLE_PATHWAYS_PERSISTENCE": "1"})
  @mock.patch.object(checkpointing.ocp.training, "Checkpointer")
  def test_pathways_persistence_is_checked_when_the_manager_is_built(self, mock_checkpointer):
    """Without a Pathways backend the request fails at construction, before any save."""
    cfg = self.setup_config(
        enable_checkpointing=True,
        checkpoint_storage_use_ocdbt=False,
        checkpoint_storage_use_zarr3=False,
    )
    with mock.patch(_GET_ARRAY_HANDLER, return_value=type("ArrayHandler", (), {})()) as mock_get_array_handler:
      with self.assertRaises(checkpointing.PathwaysCheckpointingUnavailableError):
        checkpointing.CheckpointManager("gs://bucket/checkpoints", cfg)
    mock_checkpointer.assert_not_called()
    # The handler is resolved from the context the checkpointer would have been given.
    context = mock_get_array_handler.call_args.args[0]
    self.assertEqual(context.pathways.checkpointing_impl, ocp_pathways.CheckpointingImpl.PERSISTENCE)

    with mock.patch(_GET_ARRAY_HANDLER, return_value=type("CloudPathwaysArrayHandler", (), {})()):
      checkpointing.CheckpointManager("gs://bucket/checkpoints", cfg)
    self.assertIs(
        mock_checkpointer.call_args.kwargs["context"].pathways.checkpointing_impl,
        ocp_pathways.CheckpointingImpl.PERSISTENCE,
    )

  def _colocated_checkpoint_config(self, **overrides):
    fields = {
        "async_checkpointing": True,
        "colocated_python_checkpointing": True,
        "enable_single_controller": True,
        "checkpoint_storage_device_host_concurrent_gb": 8,
    }
    fields.update(overrides)
    return self.setup_config(enable_checkpointing=True, **fields)

  def _fuse_mounts_file(self) -> str:
    return self.create_tempfile(content="my-rapid-bucket /gcs/ckpt fuse.gcsfuse rw 0 0\n").full_path

  @mock.patch.dict("os.environ", {"ENABLE_PATHWAYS_PERSISTENCE": "1"})
  @mock.patch.object(checkpointing.ocp.training, "Checkpointer")
  def test_colocated_python_takes_precedence_over_pathways_persistence(self, mock_checkpointer):
    """Colocated Python allows OCDBT and Zarr3, and still needs shared storage."""
    cfg = self._colocated_checkpoint_config(
        checkpoint_storage_use_ocdbt=True,
        checkpoint_storage_use_zarr3=True,
        checkpoint_storage_device_host_concurrent_gb=16,
    )
    fake_handler = type("_FakeColocatedHandler", (), {"has_dispatcher": lambda self: True})()
    with mock.patch.object(checkpointing, "_MOUNTS_FILE", self._fuse_mounts_file()):
      with mock.patch(_GET_ARRAY_HANDLER, return_value=fake_handler) as mock_get_array_handler:
        with self.assertRaisesRegex(ValueError, "colocated_python_checkpointing=True writes.*FUSE mount"):
          checkpointing.CheckpointManager("/var/checkpoints", cfg)
        mock_checkpointer.assert_not_called()
        mock_get_array_handler.assert_not_called()

        with self.assertLogs(level="WARNING") as logs:
          manager = checkpointing.CheckpointManager("/gcs/ckpt/run/checkpoints", cfg)

    mock_get_array_handler.assert_called_once()
    mock_checkpointer.assert_called_once()
    # Restore reads this to keep host-offloaded optimizer state in host memory.
    self.assertTrue(manager._uses_colocated_python)
    # The transfer budget defers the device-to-host copies, so the save may not outlive the call.
    self.assertFalse(manager._use_async)
    self.assertRegex("\n".join(logs.output), "saves synchronously; async_checkpointing is ignored")
    self.assertEqual(mock_checkpointer.call_args.args[0], "/gcs/ckpt/run/checkpoints")
    ctx = mock_checkpointer.call_args.kwargs["context"]
    self.assertEqual(ctx.pathways.checkpointing_impl, ocp_pathways.CheckpointingImpl.COLOCATED_PYTHON)
    self.assertEqual(ctx.memory.transfer_concurrent_bytes, 16 * 10**9)
    self.assertEqual(
        ctx.memory.serialization_status_callback.key_priority(("model_params",)).name,
        "ASYNCHRONOUS_DEPRIORITIZED",
    )

  @mock.patch.object(checkpointing.ocp.training, "Checkpointer")
  def test_colocated_python_saves_stay_async_without_a_transfer_budget(self, _):
    cfg = self._colocated_checkpoint_config(checkpoint_storage_device_host_concurrent_gb=None)
    fake_handler = type("_FakeColocatedHandler", (), {"has_dispatcher": lambda self: True})()
    with mock.patch(_GET_ARRAY_HANDLER, return_value=fake_handler):
      manager = checkpointing.CheckpointManager("gs://bucket/checkpoints", cfg)
    self.assertTrue(manager._use_async)

  @mock.patch.object(checkpointing.ocp.training, "Checkpointer")
  def test_colocated_python_without_a_dispatcher_fails_when_the_manager_is_built(self, mock_checkpointer):
    """The controller-side fallback handler fails at construction, before any save."""
    cfg = self._colocated_checkpoint_config()
    controller_handler = type("ArrayHandler", (), {"has_dispatcher": lambda self: False})()
    with mock.patch(_GET_ARRAY_HANDLER, return_value=controller_handler):
      with self.assertRaisesRegex(checkpointing.PathwaysCheckpointingUnavailableError, "ArrayHandler without one"):
        checkpointing.CheckpointManager("gs://bucket/checkpoints", cfg)
    with mock.patch(_GET_ARRAY_HANDLER, side_effect=ImportError("pathwaysutils missing")):
      with self.assertRaisesRegex(checkpointing.PathwaysCheckpointingUnavailableError, "pathwaysutils missing"):
        checkpointing.CheckpointManager("gs://bucket/checkpoints", cfg)
    mock_checkpointer.assert_not_called()

  def test_checkpoint_dir_derived_unless_set(self):
    cfg = pyconfig.initialize(
        [None, get_test_config_path()],
        skip_jax_distributed_system=True,
        base_output_directory="gs://bucket/out",
        run_name="run",
    )
    self.assertEqual(cfg.checkpoint_dir, "gs://bucket/out/run/checkpoints/")
    self.assertEqual(cfg.metrics_dir, "gs://bucket/out/run/metrics/")
    cfg = pyconfig.initialize(
        [None, get_test_config_path()],
        skip_jax_distributed_system=True,
        base_output_directory="gs://bucket/out",
        run_name="run",
        checkpoint_dir="/gcs/ckpt/run/",
    )
    self.assertEqual(cfg.checkpoint_dir, "/gcs/ckpt/run/")
    self.assertEqual(cfg.metrics_dir, "gs://bucket/out/run/metrics/")
    rl_cfg = config_types.RLConfig(model_name="gemma4-26b", checkpoint_dir="/gcs/ckpt/run/")
    self.assertEqual(rl_cfg.checkpoint_dir, "/gcs/ckpt/run/")

  def test_checkpoint_manager_wait_until_finished_raises_on_failure(self):
    cfg = self.setup_config(enable_checkpointing=True)
    mgr = checkpointing.CheckpointManager(self.create_tempdir().full_path, cfg)
    mgr._checkpoint_manager.wait = mock.MagicMock(side_effect=TimeoutError("Background save timed out."))
    mgr._in_flight_step = 10
    with self.assertLogs(level="ERROR") as logs:
      with self.assertRaisesRegex(TimeoutError, "Background save timed out."):
        mgr.wait_until_finished()
    self.assertIn("checkpoint save at step 10 failed", "".join(logs.output))
    self.assertIsNone(mgr._in_flight_step)
    mgr._checkpoint_manager.wait = mock.MagicMock()
    mgr.close()

  def test_save_checkpoint_called_after_update(self):
    mock_config = self.setup_config(enable_checkpointing=True)

    t = maxtext_engine.MaxTextTrainingEngine(mock_config)
    mock_orbax_mgr = self._mock_orbax_manager(t)

    dummy_metadata = mock.MagicMock()
    t.save_checkpoint(metadata=dummy_metadata)

    # Verify orbax save was called
    mock_orbax_mgr.save_checkpointables.assert_called_once()
    (step, checkpointables), call_kwargs = mock_orbax_mgr.save_checkpointables.call_args
    self.assertEqual(step, 0)
    self.assertNotIn("micro_step_count", call_kwargs["custom_metadata"])
    self.assertEqual(call_kwargs["custom_metadata"]["additional_metadata"], dummy_metadata)
    self.assertIn("model_params", checkpointables)
    self.assertNotIn("accumulated_metrics", checkpointables)
    self.assertNotIn("accumulated_grads", checkpointables)

  def test_save_checkpoint_is_annotated_in_profiles(self):
    t = maxtext_engine.MaxTextTrainingEngine(self.setup_config(enable_checkpointing=True))
    mock_orbax_mgr = self._mock_orbax_manager(t)
    entered = []

    @contextlib.contextmanager
    def trace_annotation(name, **kwargs):
      del kwargs
      entered.append(name)
      yield
      if name == "save_checkpoint":
        mock_orbax_mgr.save_checkpointables.assert_called_once()

    with mock.patch.object(jax.profiler, "TraceAnnotation", side_effect=trace_annotation):
      t.save_checkpoint(metadata=None)

    self.assertEqual(entered, ["save_checkpoint"])

  def test_save_checkpoint_writes_only_the_model_and_optimizer(self):
    t = maxtext_engine.MaxTextTrainingEngine(self.setup_config(enable_checkpointing=True))
    mock_orbax_mgr = self._mock_orbax_manager(t)
    # Recorded metrics are logged, not checkpointed.
    t.record_metrics("loss", jnp.array(1.5))

    t.save_checkpoint(metadata=None)

    mock_orbax_mgr.save_checkpointables.assert_called_once()
    self.assertEqual(
        set(mock_orbax_mgr.save_checkpointables.call_args.args[1]),
        {"model_params", "optimizer_state"},
    )

  def test_async_save_is_waited_for_before_the_next_one(self):
    t = maxtext_engine.MaxTextTrainingEngine(self.setup_config(enable_checkpointing=True, async_checkpointing=True))
    mock_orbax_mgr = self._mock_orbax_manager(t)

    t.save_checkpoint(metadata=None, step=1)

    mock_orbax_mgr.save_checkpointables.assert_not_called()
    mock_orbax_mgr.save_checkpointables_async.assert_called_once()
    self.assertEqual(mock_orbax_mgr.save_checkpointables_async.call_args.args[0], 1)
    # The save is in flight until the next wait.
    self.assertEqual(t._checkpoint_manager._in_flight_step, 1)
    mock_orbax_mgr.wait.reset_mock()
    t._checkpoint_manager.wait_until_finished()
    mock_orbax_mgr.wait.assert_called_once()
    self.assertIsNone(t._checkpoint_manager._in_flight_step)

    # A step the policy declines starts nothing.
    mock_orbax_mgr.save_checkpointables_async.reset_mock()
    mock_orbax_mgr.should_save.return_value = False
    self.assertFalse(
        t._checkpoint_manager.save_checkpoint(step=2, checkpoint_state=checkpointing.CheckpointState(t.model))
    )
    mock_orbax_mgr.save_checkpointables_async.assert_not_called()
    self.assertIsNone(t._checkpoint_manager._in_flight_step)

  def test_sync_save_leaves_nothing_in_flight(self):
    t = maxtext_engine.MaxTextTrainingEngine(self.setup_config(enable_checkpointing=True, async_checkpointing=False))
    mock_orbax_mgr = self._mock_orbax_manager(t)

    self.assertTrue(
        t._checkpoint_manager.save_checkpoint(step=1, checkpoint_state=checkpointing.CheckpointState(t.model))
    )

    mock_orbax_mgr.save_checkpointables_async.assert_not_called()
    self.assertIsNone(t._checkpoint_manager._in_flight_step)
    self.assertEmpty(t._checkpoint_manager._in_flight_non_param_refs)

  def test_async_save_pins_non_param_refs_until_on_complete(self):
    model = _DropoutStatefulNNXModel(seed=7)
    t = maxtext_engine.MaxTextTrainingEngine(self.setup_config(enable_checkpointing=True, async_checkpointing=True))
    mock_orbax_mgr = self._mock_orbax_manager(t)
    callbacks = []
    fake_response = mock.MagicMock()
    fake_response.on_complete.side_effect = callbacks.append
    mock_orbax_mgr.save_checkpointables_async.return_value = fake_response

    _, non_params_before = nnx.split_state(nnx.state(model), nnx.Param, ...)
    old_non_param_refs = jax.tree.leaves(non_params_before)
    param_array = model.weights.get_value()
    # Expect 4 non-Param leaves: dropout RNG key, dropout RNG counter, BatchStat, and custom bias.
    self.assertLen(old_non_param_refs, 4)

    self.assertTrue(t._checkpoint_manager.save_checkpoint(step=1, checkpoint_state=checkpointing.CheckpointState(model)))
    pinned = t._checkpoint_manager._in_flight_non_param_refs
    self.assertLen(pinned, 4)
    self.assertEqual({id(x) for x in pinned}, {id(x) for x in old_non_param_refs})
    self.assertNotIn(id(param_array), {id(x) for x in pinned})
    self.assertLen(callbacks, 1)

    # Simulate fwd_bwd replacing every non-Param buffer on the live model.
    replacement = _DropoutStatefulNNXModel(seed=99)
    _, new_non_params = nnx.split_state(nnx.state(replacement), nnx.Param, ...)
    nnx.update(model, new_non_params)

    refcounts_while_pinned = [sys.getrefcount(x) for x in old_non_param_refs]
    callbacks[0](True)
    self.assertEmpty(t._checkpoint_manager._in_flight_non_param_refs)
    refcounts_after_complete = [sys.getrefcount(x) for x in old_non_param_refs]
    for before, after in zip(refcounts_while_pinned, refcounts_after_complete):
      self.assertEqual(after, before - 1)

  def test_async_save_releases_refs_on_failure_and_ignores_stale_callback(self):
    model = _DropoutStatefulNNXModel(seed=3)
    t = maxtext_engine.MaxTextTrainingEngine(self.setup_config(enable_checkpointing=True, async_checkpointing=True))
    mock_orbax_mgr = self._mock_orbax_manager(t)
    callbacks = []

    def _fake_async_save(*args, **kwargs):
      del args, kwargs
      resp = mock.MagicMock()
      resp.on_complete.side_effect = callbacks.append
      return resp

    mock_orbax_mgr.save_checkpointables_async.side_effect = _fake_async_save

    t._checkpoint_manager.save_checkpoint(step=1, checkpoint_state=checkpointing.CheckpointState(model))
    self.assertLen(t._checkpoint_manager._in_flight_non_param_refs, 4)

    # Background save failure: on_complete does not fire, so wait_until_finished must release refs.
    mock_orbax_mgr.wait.side_effect = RuntimeError("storage error")
    with self.assertRaisesRegex(RuntimeError, "storage error"):
      t._checkpoint_manager.wait_until_finished()
    self.assertIsNone(t._checkpoint_manager._in_flight_step)
    self.assertEmpty(t._checkpoint_manager._in_flight_non_param_refs)

    # Start a second save with fresh non-Param buffers; firing step 1's stale callback must not clear step 2.
    mock_orbax_mgr.wait.side_effect = None
    _, step2_non_params = nnx.split_state(nnx.state(_DropoutStatefulNNXModel(seed=11)), nnx.Param, ...)
    nnx.update(model, step2_non_params)
    step2_refs = jax.tree.leaves(step2_non_params)
    t._checkpoint_manager.save_checkpoint(step=2, checkpoint_state=checkpointing.CheckpointState(model))
    self.assertEqual({id(x) for x in t._checkpoint_manager._in_flight_non_param_refs}, {id(x) for x in step2_refs})

    callbacks[0](True)
    self.assertLen(t._checkpoint_manager._in_flight_non_param_refs, 4)
    callbacks[1](True)
    self.assertEmpty(t._checkpoint_manager._in_flight_non_param_refs)

  def test_async_save_param_only_model_skips_pinning(self):
    t = maxtext_engine.MaxTextTrainingEngine(self.setup_config(enable_checkpointing=True, async_checkpointing=True))
    mock_orbax_mgr = self._mock_orbax_manager(t)
    fake_response = mock.MagicMock()
    mock_orbax_mgr.save_checkpointables_async.return_value = fake_response

    self.assertTrue(
        t._checkpoint_manager.save_checkpoint(step=1, checkpoint_state=checkpointing.CheckpointState(DummyNNXModel()))
    )
    self.assertEmpty(t._checkpoint_manager._in_flight_non_param_refs)
    fake_response.on_complete.assert_not_called()

  def test_async_checkpoint_exact_resume_preserves_dropout_and_non_param_state(self):
    ckpt_dir = self.create_tempdir().full_path
    dummy_mesh = self.mock_from_pretrained.return_value[1]
    payload = DummyPayload(token_ids=jnp.ones((2, 2)), token_mask=jnp.ones((2, 2)))

    def dropout_loss_fn(mdl, cfg, batch, *_, is_train=True):
      del cfg, batch, is_train
      dropped = mdl.dropout(mdl.weights[...] + mdl.router_bias[...], deterministic=False)
      mdl.calls[...] = mdl.calls[...] + 1.0
      mdl.router_bias[...] = mdl.router_bias[...] + 0.05
      return sft_utils.WeightedMetric(unreduced_sum=jnp.sum(dropped**2), denominator=jnp.array(1.0)), {}

    # Uninterrupted run: step 1 -> async save at step 1 -> step 2 immediately.
    self.mock_from_pretrained.return_value = (_DropoutStatefulNNXModel(seed=5), dummy_mesh)
    cfg_a = self.setup_config(
        enable_checkpointing=True,
        async_checkpointing=True,
        checkpoint_dir=ckpt_dir,
        save_checkpoint_on_completion=False,
    )
    engine_a = maxtext_engine.MaxTextTrainingEngine(cfg_a)
    self.addCleanup(engine_a.close)
    engine_a.with_loss_fn(dropout_loss_fn)
    engine_a.compile(payload)

    engine_a.fwd_bwd(payload)
    engine_a.update()
    w_step1 = np.array(engine_a.model.weights[...])
    count_step1 = int(engine_a.model.dropout.rngs.count[...])
    self.assertGreater(count_step1, 0)

    engine_a.save_checkpoint(step=1, force=True)
    # Step 2 replaces all non-Param state immediately while step 1's async save may still be in flight.
    engine_a.fwd_bwd(payload)
    engine_a.update()
    engine_a._checkpoint_manager.wait_until_finished()

    w_uninterrupted = np.array(engine_a.model.weights[...])
    calls_uninterrupted = float(engine_a.model.calls[...])
    bias_uninterrupted = np.array(engine_a.model.router_bias[...])
    count_uninterrupted = int(engine_a.model.dropout.rngs.count[...])
    self.assertFalse(np.allclose(w_uninterrupted, w_step1))

    # Resumed run: fresh model -> restore step 1 -> step 2 must match uninterrupted run bit-for-bit.
    self.mock_from_pretrained.return_value = (_DropoutStatefulNNXModel(seed=5), dummy_mesh)
    cfg_b = self.setup_config(
        enable_checkpointing=True,
        async_checkpointing=True,
        checkpoint_dir=ckpt_dir,
        save_checkpoint_on_completion=False,
    )
    engine_b = maxtext_engine.MaxTextTrainingEngine(cfg_b)
    self.addCleanup(engine_b.close)
    engine_b.with_loss_fn(dropout_loss_fn)
    engine_b.restore_checkpoint(step=1)
    self.assertEqual(int(engine_b.model.dropout.rngs.count[...]), count_step1)
    self.assertEqual(float(engine_b.model.calls[...]), 1.0)

    engine_b.compile(payload)
    engine_b.fwd_bwd(payload)
    engine_b.update()

    np.testing.assert_array_equal(np.array(engine_b.model.weights[...]), w_uninterrupted)
    self.assertEqual(float(engine_b.model.calls[...]), calls_uninterrupted)
    np.testing.assert_array_equal(np.array(engine_b.model.router_bias[...]), bias_uninterrupted)
    self.assertEqual(int(engine_b.model.dropout.rngs.count[...]), count_uninterrupted)

  def test_save_checkpoint_skips_if_already_saved(self):
    mock_config = self.setup_config(enable_checkpointing=True)

    t = maxtext_engine.MaxTextTrainingEngine(mock_config)
    mock_orbax_mgr = self._mock_orbax_manager(t, latest_step=10)

    t.save_checkpoint(metadata={"step": 10})
    mock_orbax_mgr.save_checkpointables.assert_not_called()
    mock_orbax_mgr.delete.assert_not_called()

    # A step before the latest one counts too, e.g. after resuming from it.
    mock_orbax_mgr.checkpoints = [mock.MagicMock(step=5), mock.MagicMock(step=10)]
    self.assertFalse(
        t._checkpoint_manager.save_checkpoint(step=5, checkpoint_state=checkpointing.CheckpointState(t.model))
    )
    mock_orbax_mgr.save_checkpointables.assert_not_called()

  def test_update_does_not_checkpoint(self):
    t = maxtext_engine.MaxTextTrainingEngine(self.setup_config(enable_checkpointing=True))
    t.with_loss_fn(
        lambda *args, **kwargs: (
            sft_utils.WeightedMetric(unreduced_sum=jnp.array(0.5), denominator=jnp.array(1.0)),
            {},
        )
    )
    mock_orbax_mgr = self._mock_orbax_manager(t)

    payload = DummyPayload(token_ids=jnp.ones((2, 2)), token_mask=jnp.ones((2, 2)))
    t.compile(payload)
    t.fwd_bwd(payload)
    t.update()

    mock_orbax_mgr.save_checkpointables.assert_not_called()

  def test_save_checkpoint_drains_inflight_throttler(self):
    mock_config = self.setup_config(enable_checkpointing=True)
    t = maxtext_engine.MaxTextTrainingEngine(mock_config)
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
    t = maxtext_engine.MaxTextTrainingEngine(self.setup_config(enable_checkpointing=True))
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

  def test_save_checkpoint_mid_step_raises(self):
    """Checkpoints are taken between optimizer steps only, whether or not checkpointing is enabled."""
    for enable_checkpointing in (True, False):
      with self.subTest(enable_checkpointing=enable_checkpointing):
        t = maxtext_engine.MaxTextTrainingEngine(self.setup_config(enable_checkpointing=enable_checkpointing))
        mock_orbax_mgr = self._mock_orbax_manager(t)
        t._micro_step_count = 1
        t._accumulated_grads = {"params": {"w": jnp.array([0.5, 0.5])}}

        with self.assertRaisesRegex(
            ValueError,
            r"Mid-step checkpointing is not supported; micro_step_count must be 0, got 1",
        ):
          t.save_checkpoint(metadata=None, force=True)
        mock_orbax_mgr.save_checkpointables.assert_not_called()

  def test_close_writes_final_checkpoint(self):
    t = maxtext_engine.MaxTextTrainingEngine(self.setup_config(enable_checkpointing=True))
    mock_orbax_mgr = self._mock_orbax_manager(t, latest_step=3)
    t.train_step = 4
    t._micro_step_count = 0

    t.close()

    (step, _), call_kwargs = mock_orbax_mgr.save_checkpointables.call_args
    self.assertEqual(step, 4)
    self.assertTrue(call_kwargs["force"])
    self.assertEqual(call_kwargs["custom_metadata"], {"additional_metadata": {"step": 4}})

  def test_close_writes_final_checkpoint_when_step_not_divisible_by_period(self):
    t = maxtext_engine.MaxTextTrainingEngine(self.setup_config(enable_checkpointing=True, checkpoint_period=10))
    mock_orbax_mgr = self._mock_orbax_manager(t, latest_step=0)
    mock_orbax_mgr.should_save.side_effect = lambda s: s % 10 == 0
    t.train_step = 7
    t._micro_step_count = 0

    t.close()

    (step, _), call_kwargs = mock_orbax_mgr.save_checkpointables.call_args
    self.assertEqual(step, 7)
    self.assertTrue(call_kwargs["force"])
    self.assertEqual(call_kwargs["custom_metadata"], {"additional_metadata": {"step": 7}})

  def test_close_mid_step_skips_the_final_checkpoint(self):
    t = maxtext_engine.MaxTextTrainingEngine(self.setup_config(enable_checkpointing=True))
    mock_orbax_mgr = self._mock_orbax_manager(t, latest_step=4)
    t.train_step = 4
    t._micro_step_count = 2
    t._accumulated_grads = {"params": {"w": jnp.array([0.5, 0.5])}}

    with self.assertLogs(level="WARNING") as logs:
      t.close()

    mock_orbax_mgr.save_checkpointables.assert_not_called()
    mock_orbax_mgr.close.assert_called_once()
    self.assertIn("skipping the final checkpoint", "".join(logs.output))

  def test_close_skips_final_checkpoint_when_save_checkpoint_on_completion_is_false(self):
    t = maxtext_engine.MaxTextTrainingEngine(
        self.setup_config(enable_checkpointing=True, save_checkpoint_on_completion=False)
    )
    mock_orbax_mgr = self._mock_orbax_manager(t, latest_step=3)
    t.train_step = 4
    t._micro_step_count = 0

    t.close()

    mock_orbax_mgr.save_checkpointables.assert_not_called()
    mock_orbax_mgr.close.assert_called_once()

  def test_restore_checkpoint_no_checkpoint_returns_defaults(self):
    mock_config = self.setup_config(enable_checkpointing=True)

    t = maxtext_engine.MaxTextTrainingEngine(mock_config)
    _ = self._mock_orbax_manager(t)

    restored_metadata = t.restore_checkpoint()
    self.assertIsNone(restored_metadata)

  def test_restore_checkpoint_restores_ckpt_metadata(self):
    mock_config = self.setup_config(enable_checkpointing=True)
    t = maxtext_engine.MaxTextTrainingEngine(mock_config)
    mock_orbax_mgr = self._mock_orbax_manager(t, latest_step=10)
    dummy_metadata = mock.MagicMock()
    self._mock_saved_checkpoint(mock_orbax_mgr, custom_metadata={"additional_metadata": dummy_metadata})

    # Return dummy model and optimizer state from orbax restore
    dummy_model = DummyNNXModel()
    dummy_opt = nnx.Optimizer(dummy_model, optax.sgd(0.01), wrt=nnx.Param)
    dummy_opt_state = nnx.state(dummy_opt, nnx.optimizer.OptState)
    mock_orbax_mgr.load_checkpointables.return_value = {
        "model_params": nnx.state(dummy_model),
        "optimizer_state": dummy_opt_state,
    }

    restored_metadata = t.restore_checkpoint(step=10)
    self.assertEqual(t.train_step, 10)
    self.assertEqual(restored_metadata, dummy_metadata)
    mock_orbax_mgr.checkpointables_metadata.assert_called_once_with(10)
    mock_orbax_mgr.load_checkpointables.assert_called_once()
    step, abstract_checkpointables = mock_orbax_mgr.load_checkpointables.call_args.args
    self.assertEqual(step, 10)
    self.assertEqual(set(abstract_checkpointables), {"model_params", "optimizer_state"})

  def test_restore_discards_what_the_engine_accumulated_before(self):
    t = maxtext_engine.MaxTextTrainingEngine(self.setup_config(enable_checkpointing=True))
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
    t = maxtext_engine.MaxTextTrainingEngine(self.setup_config(enable_checkpointing=True))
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
    disabled = maxtext_engine.MaxTextTrainingEngine(self.mock_config)
    _prime(disabled)
    self.assertIsNone(disabled.restore_checkpoint())
    self.assertEqual(disabled._last_staged_step, 5)
    self.assertEqual(disabled._last_staged_delta_key, (11, 10))
    self.assertIs(disabled._staged_metadata, sentinel_meta)
    self.assertEqual(disabled._throttler._inflight_queue.qsize(), 1)

    # Enabled with no checkpoint on disk: no-op preserves staged state and skips throttler drain.
    empty = maxtext_engine.MaxTextTrainingEngine(self.setup_config(enable_checkpointing=True))
    _ = self._mock_orbax_manager(empty, latest_step=None)
    _prime(empty)
    self.assertIsNone(empty.restore_checkpoint())
    self.assertEqual(empty._last_staged_step, 5)
    self.assertEqual(empty._last_staged_delta_key, (11, 10))
    self.assertIs(empty._staged_metadata, sentinel_meta)
    self.assertEqual(empty._throttler._inflight_queue.qsize(), 1)

    # Restore failure preserves staged state; subsequent success clears it.
    t = maxtext_engine.MaxTextTrainingEngine(self.setup_config(enable_checkpointing=True))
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

  def test_save_restore_metadata_is_a_black_box(self):
    """Falsy orchestrator metadata (`{}`, `0`) round-trips as given instead of becoming None."""
    for metadata in ({}, 0, {"step": 3, "nested": {"k": [1, 2]}}):
      t = maxtext_engine.MaxTextTrainingEngine(self.setup_config(enable_checkpointing=True))
      mock_orbax_mgr = self._mock_orbax_manager(t)
      t.save_checkpoint(metadata=metadata, step=3)
      custom_metadata = mock_orbax_mgr.save_checkpointables.call_args.kwargs["custom_metadata"]
      self.assertIn("additional_metadata", custom_metadata)
      self.assertEqual(custom_metadata["additional_metadata"], metadata)

      t2 = maxtext_engine.MaxTextTrainingEngine(self.setup_config(enable_checkpointing=True))
      mock_orbax_mgr2 = self._mock_orbax_manager(t2, latest_step=3)
      self._mock_saved_checkpoint(mock_orbax_mgr2, custom_metadata=custom_metadata)
      mock_orbax_mgr2.load_checkpointables.return_value = {
          "model_params": nnx.state(t2.model),
          "optimizer_state": nnx.state(t2.optimizer, nnx.optimizer.OptState),
      }
      restored = t2.restore_checkpoint(step=3)
      self.assertEqual(restored, metadata)
      self.assertEqual(type(restored), type(metadata))

    # No metadata at all records none, and restores as `{"step": restored_step}`.
    t = maxtext_engine.MaxTextTrainingEngine(self.setup_config(enable_checkpointing=True))
    mock_orbax_mgr = self._mock_orbax_manager(t)
    t.save_checkpoint(metadata=None, step=3)
    custom_metadata = mock_orbax_mgr.save_checkpointables.call_args.kwargs["custom_metadata"]
    self.assertNotIn("additional_metadata", custom_metadata)

    t2 = maxtext_engine.MaxTextTrainingEngine(self.setup_config(enable_checkpointing=True))
    mock_orbax_mgr2 = self._mock_orbax_manager(t2, latest_step=3)
    self._mock_saved_checkpoint(mock_orbax_mgr2, custom_metadata=custom_metadata)
    mock_orbax_mgr2.load_checkpointables.return_value = {
        "model_params": nnx.state(t2.model),
        "optimizer_state": nnx.state(t2.optimizer, nnx.optimizer.OptState),
    }
    self.assertEqual(t2.restore_checkpoint(step=3), {"step": 3})

  def test_checkpoint_manager_does_not_mutate_caller_metadata(self):
    t = maxtext_engine.MaxTextTrainingEngine(self.setup_config(enable_checkpointing=True))
    mock_orbax_mgr = self._mock_orbax_manager(t)
    caller_metadata = {"origin": "caller"}
    t._checkpoint_manager.save_checkpoint(
        step=1,
        checkpoint_state=checkpointing.CheckpointState(model=t.model),
        custom_metadata=caller_metadata,
    )
    saved = mock_orbax_mgr.save_checkpointables.call_args.kwargs["custom_metadata"]
    self.assertEqual(saved, {"origin": "caller"})
    self.assertIsNot(saved, caller_metadata)

  def test_checkpoint_manager_waits_for_the_previous_save_only_when_saving(self):
    """A step the save-interval policy declines neither blocks on nor saves over the in-flight save."""
    t = maxtext_engine.MaxTextTrainingEngine(self.setup_config(enable_checkpointing=True))
    mock_orbax_mgr = self._mock_orbax_manager(t)
    state = checkpointing.CheckpointState(model=t.model)

    mock_orbax_mgr.should_save.return_value = False
    with mock.patch.object(jax, "block_until_ready", wraps=jax.block_until_ready) as block_until_ready:
      self.assertFalse(t._checkpoint_manager.save_checkpoint(step=1, checkpoint_state=state))
    mock_orbax_mgr.wait.assert_not_called()
    mock_orbax_mgr.save_checkpointables.assert_not_called()
    # Nor does it wait for the state to be ready.
    block_until_ready.assert_not_called()

    mock_orbax_mgr.should_save.return_value = True
    self.assertTrue(t._checkpoint_manager.save_checkpoint(step=2, checkpoint_state=state))
    mock_orbax_mgr.wait.assert_called_once()

    # `force` bypasses the policy, so it waits too.
    mock_orbax_mgr.reset_mock()
    mock_orbax_mgr.should_save.return_value = False
    t._checkpoint_manager.save_checkpoint(step=3, checkpoint_state=state, force=True)
    mock_orbax_mgr.wait.assert_called_once()
    self.assertTrue(mock_orbax_mgr.save_checkpointables.call_args.kwargs["force"])

  def test_checkpoint_manager_close_waits_for_the_in_flight_save(self):
    t = maxtext_engine.MaxTextTrainingEngine(self.setup_config(enable_checkpointing=True))
    mock_orbax_mgr = self._mock_orbax_manager(t)
    calls = []
    mock_orbax_mgr.wait.side_effect = lambda: calls.append("wait")
    mock_orbax_mgr.close.side_effect = lambda: calls.append("close")

    t._checkpoint_manager.close()

    self.assertEqual(calls, ["wait", "close"])

  def test_checkpoint_manager_close_closes_even_when_the_in_flight_save_failed(self):
    t = maxtext_engine.MaxTextTrainingEngine(self.setup_config(enable_checkpointing=True))
    mock_orbax_mgr = self._mock_orbax_manager(t)
    mock_orbax_mgr.wait.side_effect = TimeoutError("Background save timed out.")

    with self.assertRaises(TimeoutError):
      t._checkpoint_manager.close()
    mock_orbax_mgr.close.assert_called_once()

  def test_restore_checkpoint_raises_when_an_existing_checkpoint_fails_to_restore(
      self,
  ):
    """A checkpoint that exists but cannot be read must not look like a fresh start."""
    t = maxtext_engine.MaxTextTrainingEngine(self.setup_config(enable_checkpointing=True))
    mock_orbax_mgr = self._mock_orbax_manager(t, latest_step=7)
    self._mock_saved_checkpoint(mock_orbax_mgr)
    mock_orbax_mgr.load_checkpointables.side_effect = OSError("corrupt shard")
    t.train_step = 3

    with self.assertRaisesRegex(checkpointing.CheckpointRestoreError, "step 7.*corrupt shard") as cm:
      t.restore_checkpoint()
    self.assertIsInstance(cm.exception.__cause__, OSError)
    self.assertEqual(t.train_step, 3)

    # Metadata that cannot be read fails the same way.
    mock_orbax_mgr.checkpointables_metadata.side_effect = FileNotFoundError("no metadata")
    with self.assertRaisesRegex(checkpointing.CheckpointRestoreError, "step 7.*no metadata") as cm:
      t.restore_checkpoint()
    self.assertIsInstance(cm.exception.__cause__, FileNotFoundError)
    self.assertEqual(t.train_step, 3)

  def test_restore_checkpoint_raises_when_the_optimizer_state_is_missing(self):
    """Resuming with a freshly initialized optimizer would silently change the run."""
    t = maxtext_engine.MaxTextTrainingEngine(self.setup_config(enable_checkpointing=True))
    mock_orbax_mgr = self._mock_orbax_manager(t, latest_step=7)
    self._mock_saved_checkpoint(mock_orbax_mgr, checkpointables=("model_params",))

    with self.assertRaisesRegex(checkpointing.CheckpointRestoreError, "no optimizer state"):
      t.restore_checkpoint(step=7)
    mock_orbax_mgr.load_checkpointables.assert_not_called()

    # Without an optimizer, a params-only checkpoint restores normally.
    mock_orbax_mgr.load_checkpointables.return_value = {"model_params": nnx.state(t.model)}
    restored_step, _ = t._checkpoint_manager.restore_checkpoint(
        checkpoint_state=checkpointing.CheckpointState(model=t.model, optimizer=None),
        step=7,
    )
    self.assertEqual(restored_step, 7)
    self.assertEqual(set(mock_orbax_mgr.load_checkpointables.call_args.args[1]), {"model_params"})

  def test_restore_checkpoint_is_a_no_op_when_disabled_or_absent(self):
    t = maxtext_engine.MaxTextTrainingEngine(self.mock_config)  # Checkpointing disabled.
    self.assertIsNone(t.restore_checkpoint())

    t = maxtext_engine.MaxTextTrainingEngine(self.setup_config(enable_checkpointing=True))
    mock_orbax_mgr = self._mock_orbax_manager(t, latest_step=None)
    self.assertIsNone(t.restore_checkpoint())
    mock_orbax_mgr.checkpointables_metadata.assert_not_called()
    mock_orbax_mgr.load_checkpointables.assert_not_called()

  @parameterized.named_parameters(
      ("pathways_persistence", False, "device"),
      ("colocated_python", True, "pinned_host"),
  )
  def test_restore_memory_kind_for_host_offloaded_optimizer_state(self, colocated_python, expected_memory_kind):
    """A `pinned_host` optimizer leaf is restored into device memory, or host memory under colocated Python."""
    t = maxtext_engine.MaxTextTrainingEngine(self.setup_config(enable_checkpointing=True))
    t._checkpoint_manager._uses_colocated_python = colocated_python
    mock_orbax_mgr = self._mock_orbax_manager(t, latest_step=7)
    self._mock_saved_checkpoint(mock_orbax_mgr)

    # Move every optimizer array leaf to pinned host memory, as optimizer offload leaves them.
    opt_state = nnx.state(t.optimizer, nnx.optimizer.OptState)
    offloaded = jax.tree.map(
        lambda x: jax.device_put(x, x.sharding.with_memory_kind("pinned_host")) if hasattr(x, "sharding") else x,
        opt_state,
    )
    nnx.update(t.optimizer, offloaded)
    self.assertTrue(
        any(
            getattr(getattr(x, "sharding", None), "memory_kind", None) == "pinned_host"
            for x in jax.tree.leaves(offloaded)
        )
    )
    mock_orbax_mgr.load_checkpointables.return_value = {
        "model_params": nnx.state(t.model),
        "optimizer_state": offloaded,
    }

    t._checkpoint_manager.restore_checkpoint(
        checkpoint_state=checkpointing.CheckpointState(model=t.model, optimizer=t.optimizer),
        step=7,
    )

    targets = jax.tree.leaves(mock_orbax_mgr.load_checkpointables.call_args.args[1]["optimizer_state"])
    self.assertNotEmpty(targets)
    for target, source in zip(targets, jax.tree.leaves(offloaded)):
      if getattr(source.sharding, "memory_kind", None) == "pinned_host":
        self.assertEqual(target.sharding.memory_kind, expected_memory_kind)
        self.assertEqual((target.shape, target.dtype), (source.shape, source.dtype))

  def test_step_boundary_checkpoint_round_trips_through_real_orbax(self):
    """Through real Orbax: the trained state and falsy caller metadata come back at the saved step."""

    def loss_fn(*args, **kwargs):
      del args, kwargs
      return (
          sft_utils.WeightedMetric(unreduced_sum=jnp.array(4.0), denominator=jnp.array(2.0)),
          {},
      )

    cfg = self.setup_config(enable_checkpointing=True)
    payload = DummyPayload(token_ids=jnp.ones((2, 2)), token_mask=jnp.ones((2, 2)))
    t = maxtext_engine.MaxTextTrainingEngine(cfg)
    t.with_loss_fn(loss_fn)
    t.fwd_bwd(payload)
    t.update()
    saved_params = jax.tree.map(np.asarray, nnx.state(t.model, nnx.Param))
    t.save_checkpoint(metadata={})
    t._checkpoint_manager.wait_until_finished()

    t2 = maxtext_engine.MaxTextTrainingEngine(cfg)
    self.assertEqual(t2.restore_checkpoint(), {})
    self.assertEqual((t2.train_step, t2.micro_step_count), (1, 0))
    for got, want in zip(
        jax.tree.leaves(nnx.state(t2.model, nnx.Param)),
        jax.tree.leaves(saved_params),
    ):
      np.testing.assert_array_equal(np.asarray(got), want)

    # A checkpoint saved with `metadata=None` restores with `{"step": restored_step}`.
    t2.with_loss_fn(loss_fn)
    t2.fwd_bwd(payload)
    t2.update()
    t2.save_checkpoint(metadata=None, force=True)
    t2._checkpoint_manager.wait_until_finished()
    t3 = maxtext_engine.MaxTextTrainingEngine(cfg)
    self.assertEqual(t3.restore_checkpoint(), {"step": 2})

  def test_restores_a_checkpoint_written_with_the_orbax_v0_checkpoint_manager(self):
    """Checkpoints written before the move to `training.Checkpointer` still restore, metadata included."""

    def loss_fn(*args, **kwargs):
      del args, kwargs
      return (
          sft_utils.WeightedMetric(unreduced_sum=jnp.array(4.0), denominator=jnp.array(2.0)),
          {},
      )

    cfg = self.setup_config(enable_checkpointing=True)
    payload = DummyPayload(token_ids=jnp.ones((2, 2)), token_mask=jnp.ones((2, 2)))
    t = maxtext_engine.MaxTextTrainingEngine(cfg)
    t.with_loss_fn(loss_fn)
    t.fwd_bwd(payload)
    t.update()
    params = nnx.state(t.model)
    optimizer_state = nnx.state(t.optimizer, nnx.optimizer.OptState)
    saved_params = jax.tree.map(np.asarray, nnx.state(t.model, nnx.Param))
    saved_optimizer_state = jax.tree.map(np.asarray, optimizer_state)

    # The layout the engine's checkpoints had: one item directory per checkpointable.
    v0_manager = ocp_v0.CheckpointManager(
        cfg.checkpoint_dir,
        item_handlers={
            "model_params": ocp_v0.PyTreeCheckpointHandler(),
            "optimizer_state": ocp_v0.PyTreeCheckpointHandler(),
        },
    )
    v0_manager.save(
        1,
        args=ocp_v0.args.Composite(
            model_params=ocp_v0.args.PyTreeSave(params),
            optimizer_state=ocp_v0.args.PyTreeSave(optimizer_state),
        ),
        custom_metadata={"additional_metadata": {"cursor": 7}},
    )
    v0_manager.wait_until_finished()
    v0_manager.close()

    t2 = maxtext_engine.MaxTextTrainingEngine(cfg)
    self.assertEqual(t2.restore_checkpoint(), {"cursor": 7})
    self.assertEqual((t2.train_step, t2.micro_step_count), (1, 0))
    for got, want in zip(jax.tree.leaves(nnx.state(t2.model, nnx.Param)), jax.tree.leaves(saved_params)):
      np.testing.assert_array_equal(np.asarray(got), want)
    for got, want in zip(
        jax.tree.leaves(nnx.state(t2.optimizer, nnx.optimizer.OptState)), jax.tree.leaves(saved_optimizer_state)
    ):
      np.testing.assert_array_equal(np.asarray(got), want)
    t2.close()

  def test_restore_without_optimizer_state_through_real_orbax_raises(self):
    """A params-only checkpoint on disk is detected from its metadata before anything is restored."""
    cfg = self.setup_config(enable_checkpointing=True)
    t = maxtext_engine.MaxTextTrainingEngine(cfg)
    self.assertTrue(
        t._checkpoint_manager.save_checkpoint(step=2, checkpoint_state=checkpointing.CheckpointState(t.model))
    )
    t._checkpoint_manager.wait_until_finished()

    t2 = maxtext_engine.MaxTextTrainingEngine(cfg)
    with self.assertRaisesRegex(checkpointing.CheckpointRestoreError, "no optimizer state"):
      t2.restore_checkpoint()
    t2.close()

  def test_first_save_of_a_run_is_kept_off_the_checkpoint_period(self):
    """With no checkpoint yet, the first save is written even off the period; later ones follow it."""
    cfg = self.setup_config(enable_checkpointing=True, checkpoint_period=100)
    t = maxtext_engine.MaxTextTrainingEngine(cfg)
    state = checkpointing.CheckpointState(t.model, t.optimizer)

    self.assertTrue(t._checkpoint_manager.save_checkpoint(step=3, checkpoint_state=state))
    self.assertFalse(t._checkpoint_manager.save_checkpoint(step=4, checkpoint_state=state))
    self.assertTrue(t._checkpoint_manager.save_checkpoint(step=100, checkpoint_state=state))
    t._checkpoint_manager.wait_until_finished()
    self.assertEqual([c.step for c in t._checkpoint_manager._checkpoint_manager.checkpoints], [3, 100])
    t._checkpoint_manager.close()

  def test_record_and_get_metrics(self):
    t = maxtext_engine.MaxTextTrainingEngine(self.mock_config)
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
    t = maxtext_engine.MaxTextTrainingEngine(self.mock_config)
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
    t = maxtext_engine.MaxTextTrainingEngine(self.mock_config)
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
    t = maxtext_engine.MaxTextTrainingEngine(self.mock_config)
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
    t = maxtext_engine.MaxTextTrainingEngine(self.mock_config)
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
    t = maxtext_engine.MaxTextTrainingEngine(self.mock_config)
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
    t = maxtext_engine.MaxTextTrainingEngine(self.mock_config)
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
    t = maxtext_engine.MaxTextTrainingEngine(self.mock_config)
    payload = DummyPayload(metadata={"request_id": 12345, "step": 1})

    # With gen_model_input_fn: receives payload with metadata replaced by {}
    received_payload = []
    t.with_gen_model_input_fn(lambda p: received_payload.append(p) or {"tokens": p.token_ids})
    t._prepare_batch(payload)
    self.assertEqual(len(received_payload), 1)
    self.assertEqual(received_payload[0].metadata, {})

    # Without gen_model_input_fn: returns dict without metadata
    t_no_gen = maxtext_engine.MaxTextTrainingEngine(self.mock_config)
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
    t = maxtext_engine.MaxTextTrainingEngine(self.mock_config)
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
    t_dummy = maxtext_engine.MaxTextTrainingEngine(self.mock_config)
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
    t = maxtext_engine.MaxTextTrainingEngine(self.mock_config)
    t.with_loss_fn(lambda model, **kwargs: sft_utils.WeightedMetric(jnp.array(1.0), jnp.array(1.0)))
    t.with_gen_model_input_fn(lambda payload: payload)
    with self.assertRaisesRegex(TypeError, "must return a dict of loss-fn keyword arguments"):
      t.fwd_bwd(DummyPayload())

  def _engine_with_mixed_batch(self, algo_config):
    """An engine whose adapter returns arrays alongside non-array loss arguments.

    This is the shape Tunix's GRPO adapter produces: a `TrainExample` next to an
    `algo_config` object and integer `pad_id`/`eos_id`.
    """
    t = maxtext_engine.MaxTextTrainingEngine(self.mock_config)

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

  def test_strip_metadata(self):
    """`strip_metadata` clears dataclass `metadata` fields and leaves plain dicts untouched."""
    plain_batch = {"inputs": np.zeros((2, 4), dtype=np.int32)}
    self.assertIs(engine_kernels.strip_metadata(plain_batch), plain_batch)
    self.assertEqual(engine_kernels.strip_metadata(DummyPayload(metadata={"tag": object()})).metadata, {})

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
    t = maxtext_engine.MaxTextTrainingEngine(config)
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
    t = maxtext_engine.MaxTextTrainingEngine(self.mock_config)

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
    t = maxtext_engine.MaxTextTrainingEngine(self.mock_config)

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

  def test_sown_intermediates_do_not_widen_cached_model_rest(self):
    """Ephemeral `sow(nnx.Intermediate, ...)` outputs are stripped so cached pure state stays valid."""
    mesh = jax.sharding.Mesh(
        maxtext_utils.create_device_mesh(self.mock_config),
        self.mock_config.mesh_axes,
    )
    self.mock_from_pretrained.return_value = (DummyStatefulNNXModel(), mesh)
    t = maxtext_engine.MaxTextTrainingEngine(self.mock_config)

    def loss_fn(model, *_args, **_kwargs):
      model.sow(nnx.Intermediate, "probe", jnp.array(1.0))
      model.calls.value = model.calls.value + 1.0
      return (
          sft_utils.WeightedMetric(
              unreduced_sum=jnp.sum(model.weights.value),
              denominator=jnp.array(1.0),
          ),
          {},
      )

    t.with_loss_fn(loss_fn)
    # Seed a stale intermediate before compilation so `_refresh_pure_state`'s pop is covered too.
    t.model.sow(nnx.Intermediate, "stale", jnp.array(0.0))
    before = np.asarray(t.model.weights.value).copy()
    for _ in range(2):
      t.fwd_bwd(DummyPayload())
      t.update()

    self.assertEmpty(jax.tree.leaves(nnx.state(t.model, nnx.Intermediate)))
    self.assertIsNotNone(t._params_pure)  # pylint: disable=protected-access
    self.assertIsNotNone(t._rest_pure)  # pylint: disable=protected-access
    self.assertEqual(float(t.model.calls.value), 2.0)
    self.assertFalse(np.allclose(np.asarray(t.model.weights.value), before))

  def test_preexisting_intermediates_stay_consistent_across_fwd_only_eval_and_train(self):
    """Pre-existing `nnx.Intermediate` variables are stripped across `fwd_only`, `eval_step`, and training."""
    mesh = jax.sharding.Mesh(
        maxtext_utils.create_device_mesh(self.mock_config),
        self.mock_config.mesh_axes,
    )

    def loss_fn(model, *_args, **_kwargs):
      model.calls.value = model.calls.value + 1.0
      return (
          sft_utils.WeightedMetric(
              unreduced_sum=jnp.sum(model.weights.value),
              denominator=jnp.array(1.0),
          ),
          {},
      )

    payload = DummyPayload(
        token_ids=np.ones((2, 2), dtype=np.float32),
        token_mask=np.ones((2, 2), dtype=np.float32),
    )

    # Path 1: `fwd_only` before `compile()` must not bake a stale intermediate into `_compiled_fwd_only`.
    self.mock_from_pretrained.return_value = (DummyStatefulNNXModel(), mesh)
    t_fwd = maxtext_engine.MaxTextTrainingEngine(self.mock_config)
    t_fwd.with_loss_fn(loss_fn)
    t_fwd.with_fwd_only_fn(lambda model, p: jnp.sum(model.weights.value) + jnp.sum(p.token_ids))
    t_fwd.model.sow(nnx.Intermediate, "stale", jnp.array(0.0))

    out_before = t_fwd.fwd_only(payload)
    compiled_fwd_only = t_fwd._compiled_fwd_only
    self.assertEmpty(jax.tree.leaves(nnx.state(t_fwd.model, nnx.Intermediate)))

    t_fwd.compile(payload)
    t_fwd.fwd_bwd(payload)
    t_fwd.update()
    out_after = t_fwd.fwd_only(payload)
    self.assertIs(t_fwd._compiled_fwd_only, compiled_fwd_only)
    self.assertNotAlmostEqual(float(out_after), float(out_before))

    # Path 2: deferred `compile(None)` -> `eval_step` -> `fwd_bwd` -> `eval_step` must share one `rest` structure.
    self.mock_from_pretrained.return_value = (DummyStatefulNNXModel(), mesh)
    t_eval = maxtext_engine.MaxTextTrainingEngine(self.mock_config)
    t_eval.with_loss_fn(loss_fn)
    t_eval.model.sow(nnx.Intermediate, "stale", jnp.array(0.0))

    t_eval.compile(None)
    t_eval.eval_step(payload)
    compiled_eval = t_eval._compiled_eval
    self.assertEmpty(jax.tree.leaves(nnx.state(t_eval.model, nnx.Intermediate)))

    t_eval.fwd_bwd(payload)
    t_eval.update()
    t_eval.eval_step(payload)
    self.assertIs(t_eval._compiled_eval, compiled_eval)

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
    t = maxtext_engine.MaxTextTrainingEngine(self.mock_config)

    def _loss_fn(model, tokens, algo_config):
      del tokens
      return sft_utils.WeightedMetric(
          unreduced_sum=jnp.sum(model.weights[...]) * algo_config.scale,
          denominator=jnp.array(1.0),
      )

    t.with_loss_fn(_loss_fn)
    t.with_gen_model_input_fn(lambda payload: {"tokens": payload.token_ids, "algo_config": holder[0]})

    compiled_kernels = t.compile_kernels(DummyPayload())
    self.assertEqual(set(compiled_kernels), set(maxtext_engine.KERNEL_NAMES))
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

  def test_compile_xla_flags_forwarded_on_lazy_fwd_bwd_and_eval(self):
    """`config.compile_xla_flags` reaches `.compile()` for both lazy `eval_step` and `fwd_bwd`."""
    cfg = self.setup_config(compile_xla_flags="--xla_cpu_enable_fast_math=False")
    t = maxtext_engine.MaxTextTrainingEngine(cfg)

    def _loss_fn(model, *_args, **_kwargs):
      return sft_utils.WeightedMetric(
          unreduced_sum=jnp.sum(model.weights[...]),
          denominator=jnp.array(1.0),
      )

    t.with_loss_fn(_loss_fn)
    orig_compile = jax.stages.Lowered.compile
    seen_options: list[dict[str, Any] | None] = []

    def _recording_compile(lowered_self, *args, **kwargs):
      seen_options.append(kwargs.get("compiler_options"))
      return orig_compile(lowered_self, *args, **kwargs)

    with mock.patch.object(jax.stages.Lowered, "compile", new=_recording_compile):
      t.eval_step(DummyPayload())
      t.fwd_bwd(DummyPayload())

    self.assertLen(seen_options, 4)
    self.assertEqual(seen_options, [{"xla_cpu_enable_fast_math": "False"}] * 4)

  def test_align_batch_inputs_and_step0_eval_handle_unplaced_leaves(self):
    """`_align_batch_inputs` places rank-0/empty leaves and step-0 `eval_step` settles state."""
    mesh = jax.sharding.Mesh(
        maxtext_utils.create_device_mesh(self.mock_config),
        self.mock_config.mesh_axes,
    )
    self.mock_from_pretrained.return_value = (DummyStatefulNNXModel(), mesh)
    t = maxtext_engine.MaxTextTrainingEngine(self.mock_config)

    batch = {"scalar": jnp.array(2.0), "empty": jnp.zeros((2, 0), dtype=jnp.int32)}
    self.assertNotIsInstance(batch["scalar"].sharding, jax.sharding.NamedSharding)
    self.assertNotIsInstance(batch["empty"].sharding, jax.sharding.NamedSharding)
    aligned = t._align_batch_inputs(batch)
    expected = t._batch_data_shardings(batch)
    self.assertIsInstance(aligned["scalar"].sharding, jax.sharding.NamedSharding)
    self.assertEqual(aligned["scalar"].sharding, expected["scalar"])
    self.assertIsInstance(aligned["empty"].sharding, jax.sharding.NamedSharding)
    self.assertEqual(aligned["empty"].sharding, expected["empty"])

    self.assertNotIsInstance(t.model.weights.value.sharding, jax.sharding.NamedSharding)
    self.assertNotIsInstance(t.model.calls.value.sharding, jax.sharding.NamedSharding)

    def _loss_fn(model, *_args, **_kwargs):
      return sft_utils.WeightedMetric(
          unreduced_sum=jnp.sum(model.weights.value) + model.calls.value,
          denominator=jnp.array(1.0),
      )

    t.with_loss_fn(_loss_fn)
    t.eval_step(DummyPayload())
    self.assertIsInstance(t.model.weights.value.sharding, jax.sharding.NamedSharding)
    self.assertIsInstance(t.model.calls.value.sharding, jax.sharding.NamedSharding)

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
    missing = [name for name in required if not hasattr(maxtext_engine.MaxTextTrainingEngine, name)]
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
          t = maxtext_engine.MaxTextTrainingEngine(cfg)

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
    t = maxtext_engine.MaxTextTrainingEngine(self.mock_config)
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

  def test_decoupled_training_engine_modules_import_without_tunix(self):
    """All decoupled training_engine helper modules import cleanly when Tunix/vLLM/Raiden are blocked."""
    pkg = engine_types.__package__
    script = """
import importlib
import json
import sys
from importlib.abc import MetaPathFinder

sys.path[:] = json.loads(sys.argv[1])
pkg = sys.argv[2]
blocked_segments = ("tunix", "vllm", "tpu_raiden", "tpu_sync", "maxtext_utils")

def _is_blocked(mod_name: str) -> bool:
  return any(
      mod_name == seg
      or mod_name.startswith(f"{seg}.")
      or mod_name.endswith(f".{seg}")
      or f".{seg}." in mod_name
      for seg in blocked_segments
  )

class BlockFinder(MetaPathFinder):
  def find_spec(self, fullname, path=None, target=None):
    if _is_blocked(fullname):
      raise ModuleNotFoundError(f"Blocked import: {fullname}", name=fullname)
    return None

sys.meta_path.insert(0, BlockFinder())
for mod in (
    "engine_types",
    "engine_kernels",
    "base_engine",
    "pretrain_engine",
    "engine_sharding",
    "metrics",
    "inflight_throttler",
    "checkpointing",
    "micro_step_profiler",
    "memory_report",
):
  importlib.import_module(f"{pkg}.{mod}")
  leaked = [m for m in sys.modules if _is_blocked(m)]
  assert not leaked, f"Blocked modules loaded when importing {pkg}.{mod}: {leaked}"
"""
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            script,
            json.dumps([p for p in sys.path if p]),
            pkg,
        ],
        capture_output=True,
        text=True,
        check=False,
        cwd=os.path.dirname(os.path.abspath(__file__)),
    )
    self.assertEqual(
        result.returncode,
        0,
        msg=f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}",
    )

  def test_base_training_engine_standalone_compile_and_default_hooks(self):
    """BaseTrainingEngine compiles kernels standalone using its unoverridden default hooks."""
    mesh = jax.sharding.Mesh(
        maxtext_utils.create_device_mesh(self.mock_config),
        self.mock_config.mesh_axes,
    )

    class _StandaloneBaseEngine(base_engine.BaseTrainingEngine):  # pylint: disable=abstract-method
      """Minimal concrete BaseTrainingEngine subclass without RL overrides."""

      def __init__(self, config, engine_mesh):
        super().__init__(config, mesh=engine_mesh)
        self._model = DummyNNXModel()
        self._optimizer = self._build_optimizer(optax.sgd(0.01))

    engine = _StandaloneBaseEngine(self.mock_config, mesh)
    batch = {"inputs": jnp.ones((2, 2)), "targets": jnp.ones((2, 2))}

    # Without with_loss_fn(), BaseTrainingEngine raises ValueError instead of importing train.py.
    with self.assertRaisesRegex(ValueError, r"has no default loss function; call with_loss_fn\(\) first\."):
      engine.compile_kernels(batch)

    # Default _resolve_dummy_data is identity and _normalize_loss_output returns engine_types.
    self.assertIs(engine._resolve_dummy_data(batch), batch)
    normalized = engine._normalize_loss_output(
        (
            engine_types.WeightedMetric(unreduced_sum=jnp.array(3.0), denominator=jnp.array(1.0)),
            {"metric": jnp.array(2.0)},
        ),
        has_aux=True,
    )
    self.assertIs(type(normalized), engine_types.LossOutput)
    self.assertIs(type(normalized.primary_loss), engine_types.WeightedMetric)

    # Registering a MaxText-signature loss compiles all 3 kernels standalone via _*_kernel hooks.
    seen_args = []

    def _loss_fn(model, config, data, dropout_rng, params, is_train=True):
      seen_args.append((config is self.mock_config, dropout_rng, params, is_train))
      return (
          engine_types.WeightedMetric(
              unreduced_sum=jnp.sum(model.weights[...] * data["inputs"]),
              denominator=jnp.array(4.0),
          ),
          {"aux_val": jnp.array(1.0)},
      )

    engine.with_loss_fn(_loss_fn)
    kernels = engine.compile_kernels(batch)
    self.assertEqual(tuple(kernels.keys()), engine_types.KERNEL_NAMES)
    self.assertEqual(seen_args, [(True, None, None, True)])

    engine.compile(batch)
    self.assertTrue(engine._compiled)
    self.assertIsNotNone(engine._compiled_fwd_bwd)
    self.assertIsNotNone(engine._compiled_accumulate)
    self.assertIsNotNone(engine._compiled_update)

  def test_base_training_engine_standalone_execution_and_checkpointing(self):
    """BaseTrainingEngine executes steps, eval, fwd_only, checkpointing, and close standalone."""
    mesh = jax.sharding.Mesh(
        maxtext_utils.create_device_mesh(self.mock_config),
        self.mock_config.mesh_axes,
    )

    class _StandaloneBaseEngine(base_engine.BaseTrainingEngine):  # pylint: disable=abstract-method
      """Minimal concrete BaseTrainingEngine subclass using all default hooks."""

      def __init__(self, config, engine_mesh, checkpoint_manager=None):
        super().__init__(config, mesh=engine_mesh)
        self._model = DummyNNXModel()
        self._optimizer = self._build_optimizer(optax.sgd(0.1))
        self._checkpoint_manager = checkpoint_manager

    def _loss_fn(model, config, data, dropout_rng, params, is_train=True):
      del config, dropout_rng, params, is_train
      return (
          engine_types.WeightedMetric(
              unreduced_sum=jnp.sum(model.weights[...] * data["inputs"]),
              denominator=jnp.array(2.0),
          ),
          {"aux_val": jnp.array(1.0)},
      )

    engine = _StandaloneBaseEngine(self.mock_config, mesh)
    engine.with_loss_fn(_loss_fn)
    engine.with_fwd_only_fn(lambda model, data: jnp.sum(model.weights[...] * data["inputs"]))

    batch = {"inputs": jnp.ones((2, 2)), "targets": jnp.ones((2, 2))}
    initial_weights = np.array(engine.model.weights[...])

    # Training step updates weights and advances train_step.
    loss_sum = engine.fwd_bwd(batch)
    self.assertEqual(engine.micro_step_count, 1)
    self.assertTrue(np.isfinite(float(loss_sum)))
    new_step = engine.update()
    self.assertEqual(new_step, 1)
    self.assertEqual(engine.train_step, 1)
    self.assertEqual(engine.micro_step_count, 0)
    updated_weights = np.array(engine.model.weights[...])
    self.assertFalse(np.allclose(updated_weights, initial_weights))

    # Eval and fwd_only execute cleanly without mutating weights or train_step.
    with engine.eval_context():
      engine.eval_step(batch)
    np.testing.assert_allclose(np.array(engine.model.weights[...]), updated_weights)
    self.assertEqual(engine.train_step, 1)

    fwd_out = engine.fwd_only(batch)
    np.testing.assert_allclose(float(fwd_out), float(np.sum(updated_weights * np.ones((2, 2)))), rtol=1e-5)
    np.testing.assert_allclose(np.array(engine.model.weights[...]), updated_weights)

    # Checkpointing disabled in config: save/restore/close are safe no-ops.
    engine.save_checkpoint(metadata={"tag": "noop"})
    self.assertIsNone(engine.restore_checkpoint())
    engine.close()

    # Checkpointing enabled in config without a CheckpointManager fails fast with RuntimeError.
    ckpt_cfg = self.setup_config(enable_checkpointing=True, save_checkpoint_on_completion=True)
    unconfigured = _StandaloneBaseEngine(ckpt_cfg, mesh, checkpoint_manager=None)
    with self.assertRaisesRegex(RuntimeError, "no CheckpointManager is configured"):
      unconfigured.save_checkpoint()
    with self.assertRaisesRegex(RuntimeError, "no CheckpointManager is configured"):
      unconfigured.restore_checkpoint()
    with self.assertRaisesRegex(RuntimeError, "no CheckpointManager is configured"):
      unconfigured.close()

    # Checkpointing enabled with a manager: save, restore, and close delegate cleanly.
    mock_mgr = mock.MagicMock()
    mock_mgr.should_save.return_value = True
    mock_mgr.save_checkpoint.return_value = True
    mock_mgr.get_latest_step.return_value = 7
    mock_mgr.restore_checkpoint.return_value = (7, {"additional_metadata": {"tag": "restored"}})
    ckpt_engine = _StandaloneBaseEngine(ckpt_cfg, mesh, checkpoint_manager=mock_mgr)
    ckpt_engine.save_checkpoint(metadata={"tag": "saved"})
    mock_mgr.save_checkpoint.assert_called_once()
    save_kwargs = mock_mgr.save_checkpoint.call_args.kwargs
    self.assertEqual(save_kwargs["step"], 0)
    self.assertEqual(save_kwargs["custom_metadata"], {"additional_metadata": {"tag": "saved"}})

    restored_meta = ckpt_engine.restore_checkpoint()
    self.assertEqual(restored_meta, {"tag": "restored"})
    self.assertEqual(ckpt_engine.train_step, 7)
    mock_mgr.wait_until_finished.assert_called_once()
    self.assertFalse(mock_mgr.restore_checkpoint.call_args.kwargs["wait_for_pending_save"])

    ckpt_engine.close()
    self.assertEqual(mock_mgr.save_checkpoint.call_count, 2)
    mock_mgr.close.assert_called_once()

  def test_engine_kernels_apply_gradient_clipping_skips_fp8_overwrite_with_gradient(self):
    """engine_kernels.apply_gradient_clipping leaves _overwrite_with_gradient FP8 stats unclipped."""
    raw_grads = {
        "params": {
            "wi_0": jnp.array([5.0, -6.0]),
            "wi_1": jnp.array([7.0, -8.0]),
        }
    }
    expected = engine_kernels.apply_gradient_clipping(raw_grads, 1.0)
    raw_grads["_overwrite_with_gradient"] = {
        "amax_history_wi_0": jnp.array([3.0, -4.0]),
        "scale_wi_0": jnp.array([13.2, -4.4]),
    }
    clipped = engine_kernels.apply_gradient_clipping(raw_grads, 1.0)

    for name in raw_grads["params"]:
      self.assertFalse(jnp.array_equal(raw_grads["params"][name], clipped["params"][name]))
      self.assertTrue(jnp.array_equal(expected["params"][name], clipped["params"][name]))
    for name, val in raw_grads["_overwrite_with_gradient"].items():
      self.assertTrue(jnp.array_equal(val, clipped["_overwrite_with_gradient"][name]))

  def test_unsupported_loss_return_raises_naming_the_type(self):
    """An unrecognised return fails loudly and says what it received."""
    t = maxtext_engine.MaxTextTrainingEngine(self.mock_config)
    t.with_loss_fn(lambda *args, **kwargs: "not a loss")
    with self.assertRaisesRegex(TypeError, "Unsupported return type.*str"):
      t.fwd_bwd(DummyPayload())

    # A 2-tuple is recognised in shape but not constructible into a WeightedMetric.
    t2 = maxtext_engine.MaxTextTrainingEngine(self.mock_config)
    t2.with_loss_fn(lambda *args, **kwargs: (jnp.array(1.0), {"unrelated": jnp.array(2.0)}))
    with self.assertRaisesRegex(TypeError, "Cannot construct WeightedMetric"):
      t2.fwd_bwd(DummyPayload())

  def test_mixed_aux_dict_buckets_by_type(self):
    """WeightedMetric aux lands in weighted_metrics, plain arrays in scalar_metrics.

    Regression guard on MetricsRecorder._record_metric: reading a weighted loss out of
    scalar_metrics is what produced a fabricated 0.0 in the parity harness.
    """
    t = maxtext_engine.MaxTextTrainingEngine(self.mock_config)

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
    t = maxtext_engine.MaxTextTrainingEngine(self.mock_config)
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
    t = maxtext_engine.MaxTextTrainingEngine(self.mock_config)
    empty = t.get_metrics(clear_cache=True)
    self.assertIsInstance(empty, engine_types.MetricsBuffer)
    self.assertEqual(empty.id, maxtext_engine.EMPTY_METRICS_BUFFER_ID)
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
    self.assertNotEqual(buf.id, maxtext_engine.EMPTY_METRICS_BUFFER_ID)

    # Draining leaves nothing behind, so the sentinel comes back.
    self.assertEqual(t.get_metrics(clear_cache=True).id, maxtext_engine.EMPTY_METRICS_BUFFER_ID)

  def test_get_metrics_returns_newest_and_history_stays_reachable(self):
    """Older step buffers are still readable through the recorder, and never dropped silently."""
    t = maxtext_engine.MaxTextTrainingEngine(self.mock_config)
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
    t = maxtext_engine.MaxTextTrainingEngine(self.mock_config)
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
      t = maxtext_engine.MaxTextTrainingEngine(self.mock_config)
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

  def test_default_loss_fn_records_aux_without_with_loss_fn(self):
    """An engine that never calls `with_loss_fn` still records the built-in loss's aux.

    The default `maxtext_train.loss_fn` returns `(loss, aux)`, and the parity harness
    relies on those aux metrics. If `_has_aux` defaulted to `with_loss_fn`'s own default
    of False, they would vanish silently.
    """
    t = maxtext_engine.MaxTextTrainingEngine(self.mock_config)
    self.assertTrue(t._has_aux)

  def test_signatures_match_the_tunix_trainer_contract(self):
    """`with_loss_fn` returns self, `fwd_bwd` rejects undeclared options, `update` returns train_step."""
    t = maxtext_engine.MaxTextTrainingEngine(self.mock_config)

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
    t = maxtext_engine.MaxTextTrainingEngine(self.mock_config)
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
    t = maxtext_engine.MaxTextTrainingEngine(self.mock_config)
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

  def test_enable_lora_is_rejected_instead_of_silently_full_finetuning(self):
    """This engine has no LoRA path, so the flag must fail loudly."""
    self.assertFalse(self.mock_config.lora.enable_lora, "the default config must not enable LoRA")
    maxtext_engine.MaxTextTrainingEngine(self.mock_config)
    self.mock_from_pretrained.assert_called_once()
    self.mock_from_pretrained.reset_mock()

    lora_config = self.setup_config(lora={"enable_lora": True, "lora_rank": 8, "lora_alpha": 16.0})
    with self.assertRaisesRegex(NotImplementedError, "does not support LoRA"):
      maxtext_engine.MaxTextTrainingEngine(lora_config)
    self.mock_from_pretrained.assert_not_called()

  def test_gradient_norm_is_recorded_every_step(self):
    cfg = self.setup_config(gradient_clipping_threshold=0.0, grad_dtype="bfloat16")
    self.assertFalse(
        cfg.skip_step_on_spikes,
        "this test covers the default, spike-detection-off path",
    )

    t = maxtext_engine.MaxTextTrainingEngine(cfg)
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
    t = maxtext_engine.MaxTextTrainingEngine(cfg)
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

  def test_grads_accumulate_in_grad_dtype(self):
    """Micro-batch gradients are accumulated in `grad_dtype`."""
    cfg = self.setup_config(gradient_clipping_threshold=0.0, grad_dtype="bfloat16")
    third = np.float32(1.0) / np.float32(3.0)
    num_micro_batches = 4
    expected_sum = jnp.zeros((), jnp.bfloat16)
    for _ in range(num_micro_batches):
      expected_sum = expected_sum + jnp.asarray(third).astype(jnp.bfloat16)
    self.mock_from_pretrained.return_value = (DummyNNXModel(), self.mock_from_pretrained.return_value[1])
    t = maxtext_engine.MaxTextTrainingEngine(cfg)
    t.with_loss_fn(
        lambda model, *_a, **_k: sft_utils.WeightedMetric(
            unreduced_sum=jnp.sum(model.weights[...]) * third, denominator=jnp.array(1.0)
        )
    )
    t.compile(DummyPayload())
    for _ in range(num_micro_batches):
      t.fwd_bwd(DummyPayload())

    for leaf in jax.tree.leaves(t._accumulated_grads):  # pylint: disable=protected-access
      self.assertEqual(leaf.dtype, jnp.bfloat16)
      np.testing.assert_array_equal(np.asarray(leaf, np.float32), np.full(leaf.shape, float(expected_sum)))

  _SCALE = np.float32(1.0) / np.float32(13.0)
  _DENOMINATOR = 3.0
  _MICRO_BATCHES = 4

  def _run_scaled_micro_batches(self, cfg):
    """Folds `_MICRO_BATCHES` micro-batches of gradient `_SCALE` over `_DENOMINATOR` tokens into a fresh engine."""
    self.mock_from_pretrained.return_value = (DummyNNXModel(), self.mock_from_pretrained.return_value[1])
    t = maxtext_engine.MaxTextTrainingEngine(cfg)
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

  def test_bf16_weights_accumulate_in_float32(self):
    """Accumulates micro-batch gradients in `grad_dtype` (float32) even when parameters are bfloat16."""
    cfg = self.setup_config(gradient_clipping_threshold=0.0, grad_dtype="float32")
    model = DummyNNXModel()
    model.weights = nnx.Param(jnp.array([1.0, 2.0], jnp.bfloat16))
    self.mock_from_pretrained.return_value = (model, self.mock_from_pretrained.return_value[1])
    t = maxtext_engine.MaxTextTrainingEngine(cfg)
    t.with_loss_fn(self._weighted_loss_fn)
    t.compile(DummyPayload())
    t.fwd_bwd(DummyPayload())
    t.fwd_bwd(DummyPayload())
    for leaf in jax.tree.leaves(t._accumulated_grads):  # pylint: disable=protected-access
      self.assertEqual(leaf.dtype, jnp.float32)
      # 8.0 per element per micro-batch; see `_weighted_loss_fn`.
      np.testing.assert_array_equal(np.asarray(leaf), np.full(leaf.shape, 16.0))

  def test_compiled_micro_batches_share_fwd_bwd_and_accumulate_in_place(self):
    """Every compiled micro-batch runs the one `fwd_bwd`, and each after the first adds into the donated sum.

    The running sum is never an argument of `fwd_bwd` (see `_accumulate_kernel`), and `accumulate`
    writes it back in place rather than allocating a second parameter-sized tree.
    """
    t = maxtext_engine.MaxTextTrainingEngine(self.mock_config)
    t.with_loss_fn(self._weighted_loss_fn)
    t.compile(DummyPayload())
    with (
        mock.patch.object(t, "_compiled_fwd_bwd", wraps=t._compiled_fwd_bwd) as fwd_bwd,
        mock.patch.object(t, "_compiled_accumulate", wraps=t._compiled_accumulate) as accumulate,
    ):
      t.fwd_bwd(DummyPayload())
      accumulate.assert_not_called()
      first_sum = jax.tree.leaves(t._accumulated_grads)
      first_denominator = t._accumulated_denominator  # pylint: disable=protected-access
      t.fwd_bwd(DummyPayload())
      t.fwd_bwd(DummyPayload())

    self.assertEqual(fwd_bwd.call_count, 3)
    self.assertEqual(accumulate.call_count, 2)
    self.assertTrue(all(leaf.is_deleted() for leaf in first_sum), "the running sum was copied, not donated")
    self.assertTrue(first_denominator.is_deleted(), "the running denominator was copied, not donated")
    # 8.0 per element and a denominator of 4.0 per micro-batch, summed unreduced; see `_weighted_loss_fn`.
    np.testing.assert_array_equal(np.asarray(t._accumulated_grads["weights"]), [24.0, 24.0])
    np.testing.assert_array_equal(np.asarray(t._accumulated_denominator), np.float32(12.0))

  def test_denominator_is_summed_exactly_past_bfloat16_precision(self):
    """The loss denominator is summed in float32 whatever `grad_dtype` is.

    Token counts above 256 are not all representable in bfloat16, and every other test keeps the
    total small enough that a bfloat16 sum would still be exact -- so this is the one test that sees
    a denominator summed, or rounded, in the gradients' dtype.
    """
    cfg = self.setup_config(grad_dtype="bfloat16")
    self.mock_from_pretrained.return_value = (DummyNNXModel(), self.mock_from_pretrained.return_value[1])
    t = maxtext_engine.MaxTextTrainingEngine(cfg)
    t.with_loss_fn(
        lambda model, *_a, **_k: sft_utils.WeightedMetric(
            unreduced_sum=jnp.sum(model.weights[...]), denominator=jnp.array(257.0)
        )
    )
    t.compile(DummyPayload())
    for _ in range(3):
      t.fwd_bwd(DummyPayload())
    # 257 lies between the bfloat16 neighbours 256 and 258.
    np.testing.assert_array_equal(
        np.asarray(t._accumulated_denominator), np.float32(3 * 257.0)  # pylint: disable=protected-access
    )

  @staticmethod
  def _memory_kinds(tree):
    return {leaf.sharding.memory_kind for leaf in jax.tree.leaves(tree) if hasattr(leaf, "sharding")}

  def test_optimizer_offload_preserves_numerics(self):
    """Offload moves bytes only: two steps give bit-identical weights and moments."""
    trained = []
    for offload in (False, True):
      t = self._adam_engine(optimizer_memory_host_offload=offload)
      t.compile(DummyPayload())
      for _ in range(2):
        t.fwd_bwd(DummyPayload())
        t.fwd_bwd(DummyPayload())
        t.update()
      trained.append(jax.device_get((nnx.state(t.state.model, nnx.Param), nnx.state(t.state.optimizer))))
    jax.tree.map(np.testing.assert_array_equal, trained[0], trained[1])
    self.assertEqual(self._memory_kinds(nnx.state(t.state.optimizer)), {"pinned_host"})

  def test_optimizer_state_on_device_without_offload(self):
    """Without the flag, the optimizer state stays in device memory."""
    t = self._adam_engine()
    t.compile(DummyPayload())
    t.fwd_bwd(DummyPayload())
    t.update()
    self.assertEqual(self._memory_kinds(nnx.state(t.state.optimizer)), {"device"})

  def test_update_reoffloads_restored_optimizer_state(self):
    """`_settle_state` after a restore re-offloads moments so compiled `update()` sees pinned_host."""
    t = self._adam_engine(optimizer_memory_host_offload=True)
    t.compile(DummyPayload())
    t.fwd_bwd(DummyPayload())
    t.update()
    # What a restore that lands on the device leaves behind before `_settle_state` runs.
    on_device = jax.tree.map(
        lambda x: jax.device_put(x, Format(None, x.sharding.with_memory_kind("device"))),
        nnx.state(t.state.optimizer),
    )
    nnx.update(t.state.optimizer, on_device)
    t._invalidate_pure_state()  # pylint: disable=protected-access
    self.assertEqual(self._memory_kinds(nnx.state(t.state.optimizer)), {"device"})
    t._settle_state()  # pylint: disable=protected-access
    t._refresh_pure_state()  # pylint: disable=protected-access
    self.assertEqual(self._memory_kinds(nnx.state(t.state.optimizer)), {"pinned_host"})

    t.fwd_bwd(DummyPayload())
    t.update()
    self.assertEqual(self._memory_kinds(nnx.state(t.state.optimizer)), {"pinned_host"})

  def test_restore_checkpoint_offloads_optimizer_state_before_and_after_restore(self):
    """`restore_checkpoint` offloads optimizer state both before and after restore."""
    for compile_before_restore in (False, True):
      with self.subTest(compile_before_restore=compile_before_restore):
        t = self._adam_engine(enable_checkpointing=True, optimizer_memory_host_offload=True)
        if compile_before_restore:
          t.compile(DummyPayload())
        mock_orbax_mgr = self._mock_orbax_manager(t, latest_step=3)
        self._mock_saved_checkpoint(mock_orbax_mgr, custom_metadata={"additional_metadata": {"step": 3}})

        seen_pre_restore_kinds = []

        def fake_restore(step, abstract_checkpointables, engine=t, seen=None):
          del step, abstract_checkpointables
          assert seen is not None
          seen.append(self._memory_kinds(nnx.state(engine.state.optimizer)))
          restored_opt = jax.tree.map(
              lambda x: jax.device_put(x, Format(None, x.sharding.with_memory_kind("device")))
              if hasattr(x, "sharding")
              else x,
              nnx.state(engine.state.optimizer, nnx.optimizer.OptState),
          )
          return {
              "model_params": nnx.state(engine.state.model),
              "optimizer_state": restored_opt,
          }

        mock_orbax_mgr.load_checkpointables.side_effect = (
            lambda step, abstract_checkpointables, f=fake_restore, s=seen_pre_restore_kinds: f(
                step, abstract_checkpointables, seen=s
            )
        )

        self.assertEqual(t.restore_checkpoint(), {"step": 3})
        expected_pre = [{"pinned_host"}]
        self.assertEqual(seen_pre_restore_kinds, expected_pre)
        self.assertEqual(self._memory_kinds(nnx.state(t.state.optimizer)), {"pinned_host"})

        if not compile_before_restore:
          t.compile(DummyPayload())
        t.fwd_bwd(DummyPayload())
        t.update()
        self.assertEqual(self._memory_kinds(nnx.state(t.state.optimizer)), {"pinned_host"})

  def test_optimizer_offload_settles_at_init(self):
    """Optimizer state is offloaded in `__init__` before any `compile`, `eval_step`, or `fwd_bwd`."""
    without_offload = self._adam_engine(optimizer_memory_host_offload=False)
    self.assertEqual(self._memory_kinds(nnx.state(without_offload.state.optimizer)), {"device"})

    t = self._adam_engine(optimizer_memory_host_offload=True)
    self.assertEqual(self._memory_kinds(nnx.state(t.state.optimizer)), {"pinned_host"})
    self.assertEqual(self._memory_kinds(nnx.state(t.state.model, nnx.Param)), {"device"})

    # Deferred `compile(None)` and step-0 `eval_step` keep optimizer state offloaded.
    t.compile(None)
    t.eval_step(DummyPayload())
    self.assertEqual(self._memory_kinds(nnx.state(t.state.optimizer)), {"pinned_host"})

  def test_update_after_state_setter_swaps_optimizer(self):
    """The `state` setter drops the previous compile's optimizer shardings.

    Replacing `state` clears any accumulated gradients and compiled shardings, so the next
    `fwd_bwd`/`update` step compiles against the new optimizer (SGD replacing Adam) cleanly, with
    and without host offload.
    """
    for offload in (False, True):
      with self.subTest(offload=offload):
        expected = {"pinned_host"} if offload else {"device"}

        t = self._adam_engine(optimizer_memory_host_offload=offload)
        t.compile(DummyPayload())
        t.fwd_bwd(DummyPayload())
        t.update()
        before = np.asarray(t.state.model.weights[...])

        t.state = train_state_nnx.TrainStateNNX(t.model, nnx.Optimizer(t.model, optax.sgd(0.1), wrt=nnx.Param))
        self.assertIsNone(t._optimizer_device_shardings)  # pylint: disable=protected-access
        t.fwd_bwd(DummyPayload())
        t.update()
        # `_weighted_loss_fn`'s gradient is 2.0 per element, so SGD at 0.1 moves each weight by 0.2.
        np.testing.assert_allclose(before - np.asarray(t.state.model.weights[...]), [0.2, 0.2], atol=1e-6)
        self.assertEqual(self._memory_kinds(nnx.state(t.state.optimizer)), expected)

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

  def test_model_and_state_setters_drop_the_compiled_gradient_masks(self):
    """The cast and freeze masks belong to the parameter tree of the last compile; a setter replaces that tree."""
    mask_cfg = self.setup_config(trainable_parameters_mask=["^(?!weights).*"], cast_grads_after_all_reduce=True)
    for setter in ("model", "state"):
      with self.subTest(setter=setter):
        self.mock_from_pretrained.return_value = (DummyNNXModel(), self.mock_from_pretrained.return_value[1])
        t = maxtext_engine.MaxTextTrainingEngine(mask_cfg)
        t.with_loss_fn(self._weighted_loss_fn)
        t.compile(DummyPayload())
        self.assertIsNotNone(t._freeze_mask)
        # A one-device mesh has no token axis to all-reduce over, so stand in for what a sharded compile sets.
        t._uncast_grad_mask = jax.tree.map(lambda _: True, t._freeze_mask)
        t._cast_uncast_grads = mock.MagicMock()

        new_model = DummyNNXModel()
        if setter == "model":
          t.model = new_model
        else:
          t.state = train_state_nnx.TrainStateNNX(new_model, nnx.Optimizer(new_model, optax.sgd(0.01), wrt=nnx.Param))
        self.assertIsNone(t._freeze_mask)
        self.assertIsNone(t._uncast_grad_mask)
        self.assertIsNone(t._cast_uncast_grads)

  def test_compiled_freeze_mask_survives_a_checkpoint_restore(self):
    """A restore replaces the parameter values, not their paths, so the compiled kernels' freeze mask stays cached."""
    t = maxtext_engine.MaxTextTrainingEngine(
        self.setup_config(enable_checkpointing=True, trainable_parameters_mask=["^(?!weights).*"])
    )
    t.with_loss_fn(self._weighted_loss_fn)
    t.compile(DummyPayload())
    cached = t._freeze_mask
    self.assertEqual(jax.tree.leaves(cached), [True])

    mock_orbax_mgr = self._mock_orbax_manager(t, latest_step=3)
    self._mock_saved_checkpoint(mock_orbax_mgr)
    mock_orbax_mgr.load_checkpointables.return_value = {
        "model_params": nnx.state(t.state.model),
        "optimizer_state": nnx.state(t.state.optimizer, nnx.optimizer.OptState),
    }
    t.restore_checkpoint(step=3)

    self.assertTrue(t._compiled)
    self.assertIs(t._freeze_mask, cached)
    # And the restored engine keeps training with the frozen leaf frozen.
    before = np.asarray(t.state.model.weights[...])
    t.fwd_bwd(DummyPayload())
    t.update()
    np.testing.assert_array_equal(np.asarray(t.state.model.weights[...]), before)

  def test_perplexity_is_emitted_alongside_the_loss(self):
    t = maxtext_engine.MaxTextTrainingEngine(self.mock_config)
    t.with_loss_fn(self._weighted_loss_fn)
    t.fwd_bwd(DummyPayload())
    t.update()

    processed = metrics_module.MetricsLogger(self.mock_config).process_metrics(t.get_metrics(clear_cache=True))

    self.assertAlmostEqual(processed["loss"], 6.0, places=4)
    self.assertIn("perplexity", processed)
    self.assertAlmostEqual(processed["perplexity"], float(np.exp(6.0)), places=3)

  def test_prepare_weight_sync_rejects_an_unknown_transport(self):
    """An unrecognised transport must name itself rather than return empty metadata."""
    t = maxtext_engine.MaxTextTrainingEngine(self.mock_config)
    with self.assertRaisesRegex(ValueError, "raidan"):
      t.prepare_weight_sync(staging_transport="raidan")

  def _sharded_batch_spec(self, engine, axis="data"):
    """A data sharding whose batch dim is actually sharded.

    The single-device test mesh makes `get_input_data_sharding` return a spec with `None`
    in the batch position, so the replication branch is unreachable as configured -- an
    earlier version of these tests asserted `spec[0] is None` and passed without ever
    running the code under test. Stub a spec that shards the batch dim instead.
    """
    return jax.sharding.NamedSharding(engine._mesh, jax.sharding.PartitionSpec(axis, None))  # pylint: disable=protected-access

  def test_indivisible_batch_dim_replicates_and_warns_once(self):
    """Replicating the batch dim is an N-fold compute cliff, so it must be audible."""
    t = maxtext_engine.MaxTextTrainingEngine(self.mock_config)
    batch = {"a": jnp.zeros((1, 4)), "b": jnp.zeros((1, 4))}

    # Batch dim 1 against a 2-wide axis: indivisible, so the dim must be replicated.
    with mock.patch.object(
        engine_sharding.sharding,
        "get_input_data_sharding",
        return_value=self._sharded_batch_spec(t),
    ):
      with mock.patch.object(type(t), "_batch_axis_size", return_value=2):
        with self.assertLogs(level="WARNING") as logs:
          shardings = t._batch_data_shardings(batch)  # pylint: disable=protected-access
          t._batch_data_shardings(batch)  # pylint: disable=protected-access

    for name, leaf_sharding in shardings.items():
      self.assertIsNone(leaf_sharding.spec[0], f"{name} should have its batch dim replicated")

    # Once per instance, not per leaf and not per call: two leaves over two calls is four
    # chances to warn.
    warnings = [line for line in logs.output if "does not divide mesh axis" in line]
    self.assertLen(warnings, 1)
    self.assertIn("2x the work", warnings[0])

  def test_divisible_batch_dim_stays_sharded_and_is_silent(self):
    """The normal case must neither replicate nor warn."""
    t = maxtext_engine.MaxTextTrainingEngine(self.mock_config)

    with mock.patch.object(
        engine_sharding.sharding,
        "get_input_data_sharding",
        return_value=self._sharded_batch_spec(t),
    ):
      with mock.patch.object(type(t), "_batch_axis_size", return_value=2):
        shardings = t._batch_data_shardings({"a": jnp.zeros((4, 4))})  # pylint: disable=protected-access

    self.assertEqual(shardings["a"].spec[0], "data")
    self.assertFalse(t._replicated_batch_warned)  # pylint: disable=protected-access

  def test_fwd_only_requires_with_fwd_only_fn(self):
    """Calling `fwd_only` before registering a callback raises ValueError."""
    t = maxtext_engine.MaxTextTrainingEngine(self.mock_config)
    with self.assertRaisesRegex(ValueError, "with_fwd_only_fn"):
      t.fwd_only(DummyPayload())

  def test_fwd_only_passes_read_only_model_copy_and_mutates_no_training_state(
      self,
  ):
    """A read-only pass gets a read-only model copy, strips metadata, and leaves state untouched."""
    mesh = jax.sharding.Mesh(
        maxtext_utils.create_device_mesh(self.mock_config),
        self.mock_config.mesh_axes,
    )
    self.mock_from_pretrained.return_value = (DummyStatefulNNXModel(), mesh)
    t = maxtext_engine.MaxTextTrainingEngine(self.mock_config)
    t.with_loss_fn(
        lambda *args, **kwargs: (
            sft_utils.WeightedMetric(unreduced_sum=jnp.array(0.5), denominator=jnp.array(1.0)),
            {},
        )
    )
    t.fwd_bwd(DummyPayload())
    grads_before = jax.tree.map(jnp.copy, t._accumulated_grads)  # pylint: disable=protected-access
    micro_steps_before = t._micro_step_count  # pylint: disable=protected-access
    train_step_before = t.train_step

    seen: dict[str, Any] = {}

    def fn(model, payload):
      seen["model"] = model
      seen["metadata"] = payload.metadata
      seen["pad_id"] = payload.pad_id
      model.calls.value = model.calls.value + 1.0
      nnx.update(model, jax.tree.map(jnp.zeros_like, nnx.state(model, nnx.Param)))
      return (
          payload.pad_id,
          jnp.sum(payload.token_ids) + model.calls.value,
          jnp.sum(model.weights.value),
      )

    self.assertIs(t.with_fwd_only_fn(fn), t)
    with mock.patch.object(nnx.Module, "eval", autospec=True, wraps=nnx.Module.eval) as spy_eval:
      pad_id, out, weight_sum = t.fwd_only(
          DummyPayload(
              token_ids=np.ones((2, 4), np.int32),
              pad_id=0,
              metadata={"step": 7, "request_id": "req-1"},
          )
      )

    self.assertIsInstance(seen["model"], nnx.Module)
    self.assertIsNot(seen["model"], t.state.model)
    spy_eval.assert_called_once_with(seen["model"])
    self.assertEqual(seen["metadata"], {})
    self.assertIs(type(seen["pad_id"]), int)
    self.assertEqual(int(pad_id), 0)
    self.assertEqual(float(out), 9.0)
    self.assertEqual(float(weight_sum), 0.0)

    # Read-only copy isolation: mutations inside `fn` never leak back to state.
    self.assertEqual(float(t.state.model.calls.value), 0.0)
    np.testing.assert_allclose(np.asarray(t.state.model.weights.value), np.array([1.0, 2.0]))

    # Nothing about the in-flight step moved, and the cached pure weights remain untouched.
    self.assertEqual(t._micro_step_count, micro_steps_before)  # pylint: disable=protected-access
    self.assertEqual(t.train_step, train_step_before)
    self.assertIsNotNone(t._params_pure)  # pylint: disable=protected-access
    np.testing.assert_allclose(
        np.asarray(t._params_pure["weights"].value),  # pylint: disable=protected-access
        np.array([1.0, 2.0]),
    )
    jax.tree.map(np.testing.assert_array_equal, grads_before, t._accumulated_grads)  # pylint: disable=protected-access

  def test_fwd_only_places_arrays_where_a_compiled_step_would(self):
    """Inputs land on the engine's own batch shardings, per leaf rank."""

    @struct.dataclass(frozen=True, kw_only=True)
    class ScoringPayload(datatypes.TrainerPayload):
      token_ids: Any
      prompt: Any
      mask: Any
      scale: Any
      pad_id: int = struct.field(pytree_node=False, default=0)
      metadata: dict[str, Any] = struct.field(pytree_node=False, default_factory=dict)

    t = maxtext_engine.MaxTextTrainingEngine(self.mock_config)
    empty_prompt = np.zeros((2, 0), np.int32)
    seen_shardings: list[Any] = []
    seen_statics: dict[str, Any] = {}

    def fn(_, payload):
      seen_statics["pad_id"] = payload.pad_id
      seen_statics["pad_id_type"] = type(payload.pad_id)
      return (
          payload.token_ids,
          payload.prompt,
          payload.mask,
          payload.scale + payload.pad_id,
      )

    t.with_fwd_only_fn(fn)
    orig_fwd_only_shardings = t._fwd_only_data_shardings  # pylint: disable=protected-access

    def recording_fwd_only_shardings(payload):
      result = orig_fwd_only_shardings(payload)
      seen_shardings.append(result)
      return result

    orig_jit = jax.jit
    jit_kwargs_seen: list[dict[str, Any]] = []

    def recording_jit(jit_fn, **jit_kwargs):
      jit_kwargs_seen.append(jit_kwargs)
      return orig_jit(jit_fn, **jit_kwargs)

    with (
        mock.patch.object(
            engine_sharding.sharding,
            "get_input_data_sharding",
            return_value=self._sharded_batch_spec(t),
        ),
        mock.patch.object(
            t,
            "_fwd_only_data_shardings",
            side_effect=recording_fwd_only_shardings,
        ),
        mock.patch.object(jax, "jit", side_effect=recording_jit),
    ):
      tokens, prompt, mask, scaled = t.fwd_only(
          ScoringPayload(
              token_ids=np.ones((2, 4), np.int32),
              prompt=empty_prompt,
              mask=np.ones((2,), np.int32),
              scale=jnp.float32(2.0),
              pad_id=3,
          )
      )
      with mock.patch.object(t, "_batch_axis_size", return_value=2):
        indivisible_payload = ScoringPayload(
            token_ids=np.ones((1, 4), np.int32),
            prompt=np.zeros((1, 0), np.int32),
            mask=np.ones((1,), np.int32),
            scale=jnp.float32(2.0),
            pad_id=3,
        )
        with self.assertLogs(level="WARNING") as fwd_logs:
          t.fwd_only(indivisible_payload)
          t._fwd_only_data_shardings(indivisible_payload)  # pylint: disable=protected-access

    self.assertLen(seen_shardings, 3)
    self.assertLen(jit_kwargs_seen, 2)
    self.assertIsNone(jit_kwargs_seen[0]["in_shardings"][0])
    jit_payload_shardings = jit_kwargs_seen[0]["in_shardings"][3]
    self.assertEqual(
        jit_payload_shardings.token_ids.spec,
        jax.sharding.PartitionSpec("data", None),
    )
    # Rank-1 leaves absorb only the leading entry of `[batch, sequence]`.
    self.assertEqual(
        jit_payload_shardings.mask.spec,
        jax.sharding.PartitionSpec("data"),
    )
    # Zero-width and rank-0 array leaves stay replicated.
    self.assertEqual(
        jit_payload_shardings.prompt.spec,
        jax.sharding.PartitionSpec(),
    )
    self.assertEqual(
        jit_payload_shardings.scale.spec,
        jax.sharding.PartitionSpec(),
    )
    # Indivisible micro-batches fall back to replicated and warn once on `_fwd_only_replicated_batch_warned`
    # without consuming training's `_replicated_batch_warned`.
    indivisible_shardings = jit_kwargs_seen[1]["in_shardings"][3]
    self.assertEqual(indivisible_shardings.token_ids.spec, jax.sharding.PartitionSpec(None, None))
    self.assertEqual(indivisible_shardings.mask.spec, jax.sharding.PartitionSpec(None))
    fwd_warnings = [line for line in fwd_logs.output if "does not divide mesh axis" in line]
    self.assertLen(fwd_warnings, 1)
    self.assertIn("Forward-only input", fwd_warnings[0])
    self.assertIn("2x the work", fwd_warnings[0])
    self.assertTrue(t._fwd_only_replicated_batch_warned)  # pylint: disable=protected-access
    self.assertFalse(t._replicated_batch_warned)  # pylint: disable=protected-access
    self.assertIs(seen_statics["pad_id_type"], int)
    self.assertEqual(seen_statics["pad_id"], 3)
    self.assertEqual(tokens.shape, (2, 4))
    self.assertEqual(prompt.shape, (2, 0))
    self.assertEqual(mask.shape, (2,))
    self.assertAlmostEqual(float(scaled), 5.0)

  def test_fwd_only_holds_the_logical_axis_rules_open_for_fn(self):
    """`fn` traces inside `fwd_only`, so the rules must still be in force there."""
    t = maxtext_engine.MaxTextTrainingEngine(self.mock_config)
    seen_rules: list[Any] = []

    def fn(model, unused_payload):
      seen_rules.append(engine_sharding.sharding.get_logical_axis_rules())
      return jnp.sum(model.weights[...])

    t.with_fwd_only_fn(fn)
    t.fwd_only(DummyPayload())

    self.assertLen(seen_rules, 1)
    self.assertTrue(seen_rules[0])
    # And released on exit: the scope is a loan, not a global mode switch.
    self.assertFalse(engine_sharding.sharding.get_logical_axis_rules())

  def test_fwd_only_caches_compiled_executable_and_invalidates_on_rebind(self):
    """Caches one compiled executable with donate_argnums=() and invalidates on fn/static rebind."""
    t = maxtext_engine.MaxTextTrainingEngine(self.mock_config)
    trace_calls = 0

    def scorer(model, payload):
      nonlocal trace_calls
      trace_calls += 1
      total = jnp.sum(model.weights[...]) + jnp.sum(payload.token_ids)
      return total * payload.temperature

    t.with_fwd_only_fn(scorer)

    orig_jit = jax.jit
    jit_kwargs_seen: list[dict[str, Any]] = []
    jit_fn_names: list[str] = []

    def recording_jit(fn, **jit_kwargs):
      jit_kwargs_seen.append(jit_kwargs)
      jit_fn_names.append(getattr(fn, "__name__", ""))
      return orig_jit(fn, **jit_kwargs)

    with mock.patch.object(jax, "jit", side_effect=recording_jit):
      out1 = t.fwd_only(DummyPayload(temperature=1.0, metadata={"req": 1}))
      # Varying metadata or values with matching shapes/static fields hits the compiled executable.
      out2 = t.fwd_only(
          DummyPayload(
              token_ids=np.full((2, 2), 2.0, dtype=np.float32),
              temperature=1.0,
              metadata={"req": 2},
          )
      )
      self.assertEqual(trace_calls, 1)
      self.assertIsNotNone(t._compiled_fwd_only)  # pylint: disable=protected-access
      self.assertIsNotNone(t._compiled_fwd_only_signature)  # pylint: disable=protected-access
      self.assertEqual(jit_fn_names, ["fwd_only"])
      self.assertEqual(jit_kwargs_seen[-1]["donate_argnums"], ())
      self.assertAlmostEqual(float(out1), 7.0)
      self.assertAlmostEqual(float(out2), 11.0)

      # New static field values trace once, and repeat calls hit JAX's cache.
      out3 = t.fwd_only(DummyPayload(temperature=2.0))
      out4 = t.fwd_only(DummyPayload(temperature=2.0))
      out5 = t.fwd_only(DummyPayload(temperature=1.0))
      self.assertEqual(trace_calls, 2)
      self.assertAlmostEqual(float(out3), 14.0)
      self.assertAlmostEqual(float(out4), 14.0)
      self.assertAlmostEqual(float(out5), 7.0)

    # Re-registering with_fwd_only_fn clears cached executable/signature and runs the new callback.
    t.with_fwd_only_fn(lambda model, payload: jnp.sum(model.weights[...]) * payload.temperature)
    self.assertIsNone(t._compiled_fwd_only)  # pylint: disable=protected-access
    self.assertIsNone(t._compiled_fwd_only_signature)  # pylint: disable=protected-access
    self.assertAlmostEqual(float(t.fwd_only(DummyPayload(temperature=1.0))), 3.0)

  def test_fwd_only_retraces_on_model_rebind_with_different_graphdef(self):
    """Rebinding `engine.model` with identical State shapes/shardings still reflects updated GraphDef."""

    class StaticOffsetModel(nnx.Module):

      def __init__(self, offset: float):
        self.weights = nnx.Param(jnp.array([1.0, 2.0]))
        self.offset = offset

    mesh = jax.sharding.Mesh(
        maxtext_utils.create_device_mesh(self.mock_config),
        self.mock_config.mesh_axes,
    )
    self.mock_from_pretrained.return_value = (StaticOffsetModel(offset=10.0), mesh)
    t = maxtext_engine.MaxTextTrainingEngine(self.mock_config)
    t.with_fwd_only_fn(lambda model, _payload: jnp.sum(model.weights[...]) + model.offset)

    self.assertAlmostEqual(float(t.fwd_only(DummyPayload())), 13.0)

    t.model = StaticOffsetModel(offset=100.0)
    self.assertAlmostEqual(float(t.fwd_only(DummyPayload())), 103.0)

  def test_fwd_only_settles_and_preserves_zero1_sharding(self):
    """`fwd_only` settles optimizer state onto Zero-1 before `compile()` and preserves it afterwards."""
    data_parallelism = min(2, jax.device_count())
    tensor_parallelism = jax.device_count() // data_parallelism
    cfg = self.setup_config(
        gradient_clipping_threshold=0.0,
        shard_optimizer_over_data=True,
        shard_mode="explicit",
        ici_fsdp_parallelism=1,
        ici_data_parallelism=data_parallelism,
        ici_tensor_parallelism=tensor_parallelism,
    )
    mesh = jax.sharding.Mesh(
        maxtext_utils.create_device_mesh(cfg),
        cfg.mesh_axes,
        axis_types=(jax.sharding.AxisType.Explicit,) * len(cfg.mesh_axes),
    )
    self.mock_from_pretrained.return_value = (DummyNNXModel(), mesh)
    with (
        mock.patch.object(engine_sharding, "zero1_active", return_value=None),
        mock.patch.object(
            train_utils,
            "create_training_optimizer",
            return_value=(lambda step: jnp.array(0.1), optax.adam(0.1)),
        ),
    ):
      t = maxtext_engine.MaxTextTrainingEngine(cfg)
      t.with_loss_fn(self._weighted_loss_fn)
      t.with_fwd_only_fn(lambda model, payload: jnp.sum(model.weights[...]) + jnp.sum(payload.token_ids))

      _ = t.fwd_only(DummyPayload())
      pre_compile_opt_specs = [
          leaf.sharding.spec
          for leaf in jax.tree.leaves(nnx.state(t.state.optimizer))
          if isinstance(getattr(leaf, "sharding", None), jax.sharding.NamedSharding) and leaf.ndim > 0
      ]
      self.assertTrue(any("data" in jax.tree.leaves(tuple(spec)) for spec in pre_compile_opt_specs))

      t.compile(DummyPayload())
      t.fwd_bwd(DummyPayload())
      t.update()
      self.assertTrue(t._compiled)  # pylint: disable=protected-access
      t.with_fwd_only_fn(lambda model, payload: jnp.sum(model.weights[...]) * payload.temperature)
      _ = t.fwd_only(DummyPayload())
      compiled_opt_specs = [
          leaf.sharding.spec
          for leaf in jax.tree.leaves(nnx.state(t.state.optimizer))
          if isinstance(getattr(leaf, "sharding", None), jax.sharding.NamedSharding) and leaf.ndim > 0
      ]
      self.assertTrue(any("data" in jax.tree.leaves(tuple(spec)) for spec in compiled_opt_specs))

  def test_fwd_only_throttles_consecutive_calls_and_flushes_pending_metrics(self):
    """Consecutive `fwd_only` calls stay bounded by the throttler and flush stashed metrics."""
    t = maxtext_engine.MaxTextTrainingEngine(self.mock_config)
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

  def test_state_setter_syncs_model_and_optimizer_and_resets_compiled_state(self):
    """Assigning `engine.state = ...` updates `engine.model` and `engine.optimizer` and resets compilation."""
    t = maxtext_engine.MaxTextTrainingEngine(self.mock_config)
    t.with_loss_fn(
        lambda m, *a, **k: (
            sft_utils.WeightedMetric(unreduced_sum=jnp.sum(m.weights[...]), denominator=jnp.array(1.0)),
            {},
        ),
        has_aux=True,
    )
    t.with_fwd_only_fn(lambda m, _p: jnp.sum(m.weights[...]))
    t.compile()
    t.fwd_bwd(DummyPayload())
    t.fwd_only(DummyPayload())
    self.assertTrue(t._compiled)
    self.assertIsNotNone(t._compiled_fwd_bwd)
    self.assertIsNotNone(t._compiled_update)
    self.assertIsNotNone(t._compiled_fwd_only)  # pylint: disable=protected-access
    self.assertIsNotNone(t._compiled_fwd_only_signature)  # pylint: disable=protected-access

    new_model = DummyNNXModel()
    new_model.weights.set_value(jnp.array([10.0, 20.0]))
    new_optimizer = nnx.Optimizer(new_model, optax.sgd(0.05), wrt=nnx.Param)
    new_state = train_state_nnx.TrainStateNNX(new_model, new_optimizer)

    t.state = new_state
    self.assertIs(t.model, new_model)
    self.assertIs(t.optimizer, new_optimizer)
    self.assertFalse(t._compiled)
    self.assertIsNone(t._compiled_fwd_bwd)
    self.assertIsNone(t._compiled_update)
    self.assertIsNone(t._compiled_fwd_only)  # pylint: disable=protected-access
    self.assertIsNone(t._compiled_fwd_only_signature)  # pylint: disable=protected-access
    self.assertIsNone(t._model_graphdef)
    self.assertIsNone(t._state_graphdef)
    self.assertFalse(t.has_accumulated_grads)
    self.assertIsNone(t._accumulated_grads)
    self.assertIsNone(t._accumulated_denominator)
    self.assertEqual(t.micro_step_count, 0)
    self.assertEmpty(t._cached_losses)

  def test_setters_reset_in_flight_accumulation(self):
    """Assigning model, optimizer, or state resets any in-flight gradient accumulation."""
    for setter_kind in ("state", "model", "optimizer"):
      with self.subTest(setter=setter_kind):
        t = maxtext_engine.MaxTextTrainingEngine(self.mock_config)
        t.with_loss_fn(
            lambda m, *a, **k: (
                sft_utils.WeightedMetric(unreduced_sum=jnp.sum(m.weights[...]), denominator=jnp.array(1.0)),
                {},
            ),
            has_aux=True,
        )
        t.fwd_bwd(DummyPayload())
        self.assertTrue(t.has_accumulated_grads)
        self.assertEqual(t.micro_step_count, 1)
        self.assertNotEmpty(t._cached_losses)

        if setter_kind == "state":
          new_model = DummyNNXModel()
          new_model.weights.set_value(jnp.array([10.0, 20.0]))
          new_optimizer = nnx.Optimizer(new_model, optax.sgd(0.05), wrt=nnx.Param)
          t.state = train_state_nnx.TrainStateNNX(new_model, new_optimizer)
        elif setter_kind == "model":
          new_model = DummyNNXModel()
          new_model.weights.set_value(jnp.array([10.0, 20.0]))
          t.model = new_model
        else:
          t.optimizer = nnx.Optimizer(t.model, optax.sgd(0.05), wrt=nnx.Param)

        self.assertFalse(t.has_accumulated_grads)
        self.assertIsNone(t._accumulated_grads)
        self.assertIsNone(t._accumulated_denominator)
        self.assertEqual(t.micro_step_count, 0)
        self.assertEmpty(t._cached_losses)

        # Calling update does not apply any old gradients.
        current_step = t.train_step
        self.assertEqual(t.update(), current_step)

  def test_setters_reject_invalid_types(self):
    """Assigning invalid objects or None to `model`, `optimizer`, or `state` raises TypeError."""
    t = maxtext_engine.MaxTextTrainingEngine(self.mock_config)
    self.assertIsNotNone(t.model)
    self.assertIsNotNone(t.optimizer)

    class IncompleteState:
      pass

    with self.assertRaises(TypeError):
      t.model = None
    with self.assertRaises(TypeError):
      t.optimizer = None
    with self.assertRaises(TypeError):
      t.state = IncompleteState()
    with self.assertRaises(TypeError):
      t.state = None
    with self.assertRaises(TypeError):
      t.state = train_state_nnx.TrainStateNNX(t.model, None)
    with self.assertRaises(TypeError):
      t.state = train_state_nnx.TrainStateNNX(object(), t.optimizer)

  def test_settle_state_places_and_shards_in_a_single_pass(self):
    """`_settle_state` places unplaced leaves on the mesh and shards optimizer state in a single pass."""
    data_parallelism = min(2, jax.device_count())
    tensor_parallelism = jax.device_count() // data_parallelism
    cfg = self.setup_config(
        shard_optimizer_over_data=True,
        shard_mode="explicit",
        ici_fsdp_parallelism=1,
        ici_data_parallelism=data_parallelism,
        ici_tensor_parallelism=tensor_parallelism,
    )
    mesh = jax.sharding.Mesh(maxtext_utils.create_device_mesh(cfg), cfg.mesh_axes)
    self.mock_from_pretrained.return_value = (DummyNNXModel(), mesh)
    with (
        mock.patch.object(engine_sharding, "zero1_active", return_value=None),
        mock.patch.object(
            train_utils,
            "create_training_optimizer",
            return_value=(lambda step: jnp.array(0.001), optax.adam(0.01)),
        ),
    ):
      t = maxtext_engine.MaxTextTrainingEngine(cfg)
      _ = t.state
      with mock.patch("jax.device_put", wraps=jax.device_put) as mock_put:
        t._settle_state()
        first_pass_calls = mock_put.call_count
        self.assertGreater(first_pass_calls, 0)
        # Verify that optimizer moment leaves received Zero-1 sharding (carrying the 'data' axis).
        opt_shardings = [
            leaf.sharding.spec
            for leaf in jax.tree.leaves(nnx.state(t.state.optimizer))
            if hasattr(leaf, "sharding") and leaf.ndim > 0
        ]
        self.assertTrue(any("data" in jax.tree.leaves(tuple(spec)) for spec in opt_shardings))
        # Second call is a no-op because all leaves already carry target shardings.
        t._settle_state()
        self.assertEqual(mock_put.call_count, first_pass_calls)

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
      t = maxtext_engine.MaxTextTrainingEngine(cfg)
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
      t = maxtext_engine.MaxTextTrainingEngine(cfg)
    t.with_loss_fn(
        lambda model, *_a, **_k: sft_utils.WeightedMetric(
            unreduced_sum=jnp.sum(model.big[...] * 2.0) + jnp.sum(model.mid[...] * 3.0) + jnp.sum(model.bias[...]),
            denominator=jnp.array(2.0),
        )
    )
    return t

  def test_optimizer_device_resident_preserves_numerics_and_donates_resident_leaves(self):
    """Compiled steps match bit-for-bit, keep budgeted leaves on device, donate them in place, and warn if none fit."""
    trained = []
    for overrides in (
        {},
        {"optimizer_memory_host_offload": True, "optimizer_device_resident_gib": 140 / 2**30},
    ):
      t = self._multi_leaf_adamw_engine(**overrides)
      t.compile(DummyPayload())
      resident_before = None
      for step_idx in range(2):
        if step_idx == 1 and overrides:
          resident_before = [
              leaf
              for leaf in jax.tree.leaves(nnx.state(t.state.optimizer))
              if getattr(leaf, "ndim", 0) > 0 and leaf.sharding.memory_kind == "device"
          ]
          self.assertLen(resident_before, 3)
        p1 = DummyPayload(token_ids=jnp.ones((2, 2)) * (step_idx + 1))
        p2 = DummyPayload(token_ids=jnp.ones((2, 2)) * (step_idx + 2))
        t.fwd_bwd(p1)
        t.fwd_bwd(p2)
        t.update()
        if resident_before is not None:
          self.assertEqual([leaf.is_deleted() for leaf in resident_before], [True, True, True])
        if overrides:
          # Multi-size model (big=64 B, mid=32 B, bias=8 B for mu and nu): budget 140 B keeps
          # big.mu + big.nu + bias.mu on device and offloads mid + bias.nu + scalar count/step.
          opt_state = t.state.optimizer.opt_state[0]
          self.assertEqual(opt_state.mu["big"].get_value().sharding.memory_kind, "device")
          self.assertEqual(opt_state.nu["big"].get_value().sharding.memory_kind, "device")
          self.assertEqual(opt_state.mu["bias"].get_value().sharding.memory_kind, "device")
          self.assertEqual(opt_state.nu["bias"].get_value().sharding.memory_kind, "pinned_host")
          self.assertEqual(opt_state.mu["mid"].get_value().sharding.memory_kind, "pinned_host")
          self.assertEqual(opt_state.nu["mid"].get_value().sharding.memory_kind, "pinned_host")
          self.assertEqual(opt_state.count.get_value().sharding.memory_kind, "pinned_host")
          self.assertEqual(t.state.optimizer.step.get_value().sharding.memory_kind, "pinned_host")
          self.assertEqual(self._memory_kinds(nnx.state(t.state.model, nnx.Param)), {"device"})
      trained.append(jax.device_get((nnx.state(t.state.model, nnx.Param), nnx.state(t.state.optimizer))))
    jax.tree.map(np.testing.assert_array_equal, trained[0], trained[1])

    # Budget smaller than every leaf logs a warning and keeps every optimizer leaf in pinned_host.
    with self.assertLogs(level="WARNING") as logs:
      t_small = self._adam_engine(optimizer_memory_host_offload=True, optimizer_device_resident_gib=4 / 2**30)
    self.assertTrue(any("smaller than every optimizer leaf" in line for line in logs.output), logs.output)
    t_small.fwd_bwd(DummyPayload())
    t_small.update()
    self.assertEqual(self._memory_kinds(nnx.state(t_small.state.optimizer)), {"pinned_host"})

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

  def test_optimizer_device_resident_checkpoint_save_and_restore_round_trip(self):
    """Orbax save/restore round-trip preserves mixed device/pinned_host placement and bit-exact continuation."""
    budget_gib = 140 / 2**30
    ckpt_dir = self.create_tempdir().full_path
    t_src = self._multi_leaf_adamw_engine(
        enable_checkpointing=True,
        checkpoint_dir=ckpt_dir,
        optimizer_memory_host_offload=True,
        optimizer_device_resident_gib=budget_gib,
    )
    t_src.compile(DummyPayload())
    for step_idx in range(2):
      t_src.fwd_bwd(DummyPayload(token_ids=jnp.ones((2, 2)) * (step_idx + 1)))
      t_src.fwd_bwd(DummyPayload(token_ids=jnp.ones((2, 2)) * (step_idx + 2)))
      t_src.update()

    expected_kinds = [
        leaf.sharding.memory_kind
        for leaf in jax.tree.leaves(nnx.state(t_src.state.optimizer))
        if hasattr(leaf, "sharding")
    ]
    self.assertEqual(set(expected_kinds), {"device", "pinned_host"})
    t_src.save_checkpoint(metadata={"step": t_src.train_step}, force=True)

    next_payload = DummyPayload(token_ids=jnp.ones((2, 2)) * 5.0)
    t_src.fwd_bwd(next_payload)
    t_src.update()
    expected_step3 = jax.device_get((nnx.state(t_src.state.model, nnx.Param), nnx.state(t_src.state.optimizer)))

    t_dst = self._multi_leaf_adamw_engine(
        enable_checkpointing=True,
        checkpoint_dir=ckpt_dir,
        optimizer_memory_host_offload=True,
        optimizer_device_resident_gib=budget_gib,
    )
    self.assertEqual(t_dst.restore_checkpoint(), {"step": 2})
    self.assertEqual(t_dst.train_step, 2)
    restored_kinds = [
        leaf.sharding.memory_kind
        for leaf in jax.tree.leaves(nnx.state(t_dst.state.optimizer))
        if hasattr(leaf, "sharding")
    ]
    self.assertEqual(restored_kinds, expected_kinds)
    t_dst.compile(DummyPayload())
    t_dst.fwd_bwd(next_payload)
    t_dst.update()
    self.assertEqual(t_dst.train_step, 3)
    restored_after_step3 = jax.device_get((nnx.state(t_dst.state.model, nnx.Param), nnx.state(t_dst.state.optimizer)))
    jax.tree.map(np.testing.assert_array_equal, expected_step3, restored_after_step3)

  def test_parameter_offload_is_rejected(self):
    """The engine has no parameter-offload path, so the flag must fail loudly."""
    with self.assertRaisesRegex(NotImplementedError, "parameter_memory_host_offload"):
      maxtext_engine.MaxTextTrainingEngine(self.setup_config(parameter_memory_host_offload=True))

  def test_differing_eval_rules_are_rejected(self):
    """`train.py` evaluates under `logical_axis_rules_for_eval`; the engine only has the training rules."""
    differing = self.setup_config(custom_mesh_and_rule_for_eval="pure-fsdp")
    self.assertNotEqual(
        _nested_tuples(differing.logical_axis_rules_for_eval), _nested_tuples(differing.logical_axis_rules)
    )
    with self.assertRaisesRegex(NotImplementedError, "pure-fsdp"):
      maxtext_engine.MaxTextTrainingEngine(differing)
    self.mock_from_pretrained.assert_not_called()

    # Both of these are accepted: the default, where the eval rules are the training rules, and an
    # eval rule set named explicitly and equal to the training one. The latter reaches the engine
    # as lists while the training rules are tuples, so it must be compared by value.
    maxtext_engine.MaxTextTrainingEngine(self.mock_config)
    same = self.setup_config(custom_mesh_and_rule="pure-fsdp", custom_mesh_and_rule_for_eval="pure-fsdp")
    maxtext_engine.MaxTextTrainingEngine(same)
    same.get_keys()["logical_axis_rules_for_eval"] = [
        [k, list(v) if isinstance(v, tuple) else v] for k, v in same.logical_axis_rules
    ]
    self.assertNotEqual(same.logical_axis_rules_for_eval, same.logical_axis_rules)
    maxtext_engine.MaxTextTrainingEngine(same)

  def _rules_and_mesh(self):
    """The logical axis rules and the abstract mesh in force right now."""
    return engine_sharding.sharding.get_logical_axis_rules(), jax.sharding.get_abstract_mesh()

  def test_build_model_uses_rules_without_mesh(self):
    """What `from_pretrained` sees when Tunix constructs the engine with a mesh.

    The config's own logical axis rules must be in force, because some layers (e.g. Tokamax ring
    attention) validate their sharding at `__init__`. A `jax.set_mesh` must not be: under one,
    flax's `nnx.eval_shape` in `create_nnx_abstract_model` re-derives every sharding from its
    logical names and raises for a name the rules leave unmapped, such as `norm` under `cp-as-ep`.
    """
    model, mesh = self.mock_from_pretrained.return_value
    seen = {}

    def record(*_args, **_kwargs):
      seen["rules"], abstract_mesh = self._rules_and_mesh()
      seen["mesh_set"] = not abstract_mesh.empty
      return model  # A caller-supplied mesh means `from_pretrained` returns the bare model.

    self.mock_from_pretrained.side_effect = record
    maxtext_engine.MaxTextTrainingEngine(self.mock_config, mesh=mesh)

    self.assertEqual(seen["rules"], self.mock_config.logical_axis_rules)
    self.assertFalse(seen["mesh_set"])

  def test_build_model_clears_caller_mesh(self):
    """`with jax.set_mesh(mesh): MaxTextTrainingEngine(...)` must not reach `from_pretrained`.

    See the previous test for why. The caller's mesh is restored afterwards.
    """
    model, mesh = self.mock_from_pretrained.return_value
    seen = {}

    def record(*_args, **_kwargs):
      seen["mesh_set"] = not jax.sharding.get_abstract_mesh().empty
      return model

    self.mock_from_pretrained.side_effect = record
    with jax.set_mesh(mesh):
      maxtext_engine.MaxTextTrainingEngine(self.mock_config, mesh=mesh)
      restored = jax.sharding.get_abstract_mesh()

    self.assertFalse(seen["mesh_set"])
    self.assertEqual(restored, mesh.abstract_mesh)

  def test_eval_step_traces_under_engine_rules(self):
    """The eval kernel traces under the config's rules and the engine mesh, as `fwd_bwd`'s does.

    Tunix's `TrainerWorker.compile()` passes no dummy data, so `eval_step` is where the eval
    kernel is first traced and compiled on that path.
    """
    seen = []

    def loss_fn(model, *_args, **_kwargs):
      seen.append(self._rules_and_mesh())
      return sft_utils.WeightedMetric(unreduced_sum=jnp.sum(model.weights[...]), denominator=jnp.array(1.0))

    deferred = maxtext_engine.MaxTextTrainingEngine(self.mock_config)
    deferred.with_loss_fn(loss_fn)
    deferred.compile(None)
    deferred.eval_step(DummyPayload())

    self.assertLen(seen, 1)
    rules, abstract_mesh = seen[0]
    self.assertEqual(rules, self.mock_config.logical_axis_rules)
    self.assertEqual(abstract_mesh, deferred._mesh.abstract_mesh)  # pylint: disable=protected-access

  def test_zero1_sharding_keeps_memory_kind(self):
    """`add_data_to_sharding` builds a fresh sharding; the memory kind must survive it."""
    mesh = self.mock_from_pretrained.return_value[1]
    base = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(None)).with_memory_kind("pinned_host")
    target = engine_sharding.zero1_sharding(mesh, jax.ShapeDtypeStruct((4,), jnp.float32), base)
    self.assertIsNotNone(target)
    self.assertIn("data", jax.tree.leaves(tuple(target.spec)))
    self.assertEqual(target.memory_kind, "pinned_host")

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
      t = maxtext_engine.MaxTextTrainingEngine(cfg)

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
    engine = maxtext_engine.MaxTextTrainingEngine(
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
            "maxtext_engine_test.py",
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
