# Copyright 2023–2027 Google LLC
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

"""Unit tests for `PreTrainingEngine`."""

# pylint: disable=protected-access

import sys
from unittest import mock

from absl.testing import absltest
from flax import nnx
import jax
import jax.numpy as jnp
from maxtext.configs import pyconfig
from maxtext.m3.configs import training_config as m3_training_config
from maxtext.m3.core import sharding as m3_sharding
from maxtext.m3.models.granitemoe import granitemoe_config
from maxtext.m3.models.qwen3 import qwen3_config
from maxtext.training_engine import base_engine
from maxtext.training_engine import checkpointing
from maxtext.training_engine import engine_types
from maxtext.training_engine import pretrain_engine
from maxtext.utils import maxtext_utils
from maxtext.utils import model_creation_utils
from maxtext.utils import train_utils
from tests.utils.test_helpers import get_test_config_path
import numpy as np
import optax


class _DummyNNXModel(nnx.Module):

  def __init__(self):
    self.weights = nnx.Param(jnp.array([1.0, 2.0]))


class PreTrainingEngineTest(absltest.TestCase):
  """Tests `PreTrainingEngine` construction, stepping, metrics, and `from_configs`."""

  def setUp(self):
    """Initializes a minimal config, CPU mesh, and mocked model/optimizer builders."""
    super().setUp()
    self.config = pyconfig.initialize(
        [None, get_test_config_path()],
        run_name="pretrain_engine_test",
        base_output_directory=self.create_tempdir().full_path,
        skip_jax_distributed_system=True,
        enable_checkpointing=False,
    )
    self.mesh = jax.sharding.Mesh(
        maxtext_utils.create_device_mesh(self.config),
        self.config.mesh_axes,
    )
    self.lr_schedule = lambda step: jnp.array(0.001)
    self.enterContext(
        mock.patch.object(
            train_utils,
            "create_training_optimizer",
            return_value=(self.lr_schedule, optax.sgd(0.01)),
        )
    )
    self.mock_from_pretrained = self.enterContext(
        mock.patch.object(
            model_creation_utils,
            "from_pretrained",
            side_effect=lambda *, mesh=None, **_: _DummyNNXModel() if mesh is not None else (_DummyNNXModel(), self.mesh),
        )
    )

  def _train_cfg(self, *, enable_checkpointing: bool = False) -> m3_training_config.TrainingConfig:
    return m3_training_config.TrainingConfig(
        run_name="from_configs_test",
        base_output_directory=self.create_tempdir().full_path,
        per_device_batch_size=1.0,
        steps=2,
        checkpoint=m3_training_config.CheckpointConfig(enable_checkpointing=enable_checkpointing),
    )

  def test_construct_and_step(self):
    """Constructs `PreTrainingEngine` from `HyperParameters` and runs one step."""
    engine = pretrain_engine.PreTrainingEngine(self.config)
    self.assertIsInstance(engine, base_engine.BaseTrainingEngine)
    self.assertIs(engine.mesh, self.mesh)
    self.assertIs(engine.learning_rate_schedule, self.lr_schedule)
    self.assertIsNone(engine.last_step_metrics)
    self.assertIsNone(engine.last_eval_metrics)
    initial_sum = float(jnp.sum(engine.model.weights[...]))
    engine.with_loss_fn(
        lambda model, *_args, **_kwargs: engine_types.WeightedMetric(
            unreduced_sum=jnp.sum(model.weights[...]),
            denominator=jnp.array(1.0),
        )
    )
    loss = engine.fwd_bwd({"inputs": jnp.ones((2, 2))})
    self.assertIsInstance(loss, jax.Array)
    np.testing.assert_allclose(float(loss), initial_sum, rtol=1e-5)
    self.assertEqual(engine.update(), 1)
    metrics = engine.last_step_metrics
    self.assertIsNotNone(metrics)
    self.assertEqual(metrics.step, 0)
    self.assertIsInstance(metrics.mean_loss(), jax.Array)
    self.assertIsInstance(metrics.grad_norm, jax.Array)
    self.assertIsNone(metrics.is_skipped)
    # `StepMetrics` is a PyTree, so `jax.device_get` transfers all leaves in one batch;
    # calling `mean_loss()` on the host copy must stay in NumPy without uploading back to device.
    host_metrics = jax.device_get(metrics)
    self.assertIsInstance(host_metrics.grad_norm, np.ndarray)
    host_mean = host_metrics.mean_loss()
    self.assertNotIsInstance(host_mean, jax.Array)
    np.testing.assert_allclose(float(host_mean), initial_sum, rtol=1e-5)
    np.testing.assert_allclose(float(host_metrics.total_weights()), 1.0, rtol=1e-5)
    engine.close()
    self.assertNotIn("tunix", sys.modules)
    self.assertFalse(any(m.endswith(".rl_engine") for m in sys.modules))

  def test_step_and_eval_metrics_accumulate_on_device(self):
    """Accumulates weighted, additive, max/min, mean, and boolean metrics across micro-batches and eval passes."""
    engine = pretrain_engine.PreTrainingEngine(self.config, mesh=self.mesh)

    def _batch(scale: float, denom: float, overflow: bool = False) -> dict[str, jax.Array]:
      return {
          "scale": jnp.array([scale, scale]),
          "denom": jnp.array([denom, denom]),
          "overflow": jnp.array([overflow, False]),
      }

    def _loss_fn(model, _config, batch, *_args, **_kwargs):
      weight_sum = jnp.sum(model.weights[...])
      scale, denom = jnp.mean(batch["scale"]), jnp.mean(batch["denom"])
      return engine_types.LossOutput(
          primary_loss=engine_types.WeightedMetric(unreduced_sum=weight_sum * scale * denom, denominator=denom),
          aux_metrics={
              "xent_sum": scale * denom,
              "total_weights": denom,
              "moe_max_load_ratio": scale,
              "te_moe_recv_capacity_per_rank": denom,
              "weighted_aux": engine_types.WeightedMetric(unreduced_sum=scale * denom, denominator=denom),
              "nested": {"scalar_aux": scale},
              "overflow": jnp.any(batch["overflow"]),
              "non_scalar_ignored": jnp.ones((2,)),
              "intermediate_outputs": {"ignored": jnp.array(99.0)},
              "none_ignored": None,
              "tuple_ignored": (jnp.array(1.0), jnp.array(2.0)),
              "prng_key_ignored": jax.random.key(0),
          },
      )

    engine.with_loss_fn(_loss_fn, has_aux=True)

    # Unequal denominators (2.0, 6.0): token-weighted scale = (1*2 + 3*6) / 8 = 2.5; weight_sum = 3.0.
    engine.fwd_bwd(_batch(1.0, 2.0, overflow=False))
    engine.fwd_bwd(_batch(3.0, 6.0, overflow=True))
    self.assertEqual(engine.update(), 1)
    step_metrics = engine.last_step_metrics
    self.assertIsNotNone(step_metrics)
    self.assertEqual(step_metrics.step, 0)
    host_step = jax.device_get(step_metrics)
    self.assertNotIsInstance(host_step.mean_loss(), jax.Array)
    self.assertNotIsInstance(host_step.aux["weighted_aux"].compute(), jax.Array)
    np.testing.assert_allclose(float(host_step.total_weights()), 8.0, rtol=1e-5)
    np.testing.assert_allclose(float(host_step.mean_loss()), 7.5, rtol=1e-5)
    np.testing.assert_allclose(float(host_step.aux["xent_sum"]), 20.0, rtol=1e-5)
    np.testing.assert_allclose(float(host_step.aux["total_weights"]), 8.0, rtol=1e-5)
    np.testing.assert_allclose(float(host_step.aux["moe_max_load_ratio"]), 3.0, rtol=1e-5)
    np.testing.assert_allclose(float(host_step.aux["te_moe_recv_capacity_per_rank"]), 2.0, rtol=1e-5)
    np.testing.assert_allclose(float(host_step.aux["weighted_aux"].compute()), 2.5, rtol=1e-5)
    np.testing.assert_allclose(float(host_step.aux["nested/scalar_aux"]), 2.0, rtol=1e-5)
    self.assertEqual(step_metrics.aux["overflow"].dtype, jnp.bool_)
    self.assertTrue(bool(host_step.aux["overflow"]))
    self.assertEqual(
        set(step_metrics.aux),
        {
            "xent_sum",
            "total_weights",
            "moe_max_load_ratio",
            "te_moe_recv_capacity_per_rank",
            "weighted_aux",
            "nested/scalar_aux",
            "overflow",
        },
    )

    # Discarding partial micro-batches clears pending metrics without losing last_step_metrics.
    engine.fwd_bwd(_batch(10.0, 1.0))
    self.assertFalse(engine._pending_train_metrics.is_empty)
    engine.reset_accumulation()
    self.assertIs(engine.last_step_metrics, step_metrics)
    self.assertTrue(engine._pending_train_metrics.is_empty)

    # Eval context accumulates eval_step outputs and publishes on exit; empty eval clears stale metrics.
    with engine.eval_context():
      engine.eval_step(_batch(2.0, 1.0))
      engine.eval_step(_batch(6.0, 3.0))
    eval_metrics = engine.last_eval_metrics
    self.assertIsNotNone(eval_metrics)
    self.assertEqual(eval_metrics.step, 1)
    self.assertIsNone(eval_metrics.grad_norm)
    self.assertIsNone(eval_metrics.is_skipped)
    np.testing.assert_allclose(float(eval_metrics.total_weights()), 4.0, rtol=1e-5)
    np.testing.assert_allclose(float(eval_metrics.aux["weighted_aux"].compute()), 5.0, rtol=1e-5)
    with engine.eval_context():
      pass
    self.assertIsNone(engine.last_eval_metrics)

    # Checkpoint restore clears both cached train and eval metrics.
    with engine.eval_context():
      engine.eval_step(_batch(2.0, 1.0))
    self.assertIsNotNone(engine.last_eval_metrics)
    engine._on_checkpoint_restored()
    self.assertIsNone(engine.last_step_metrics)
    self.assertIsNone(engine.last_eval_metrics)

    # Mixing WeightedMetric and scalar under the same key fails fast; non-numeric scalars are ignored.
    acc = pretrain_engine._MetricAccumulator()
    acc.add_step(None, {"label": np.str_("ignored"), "metric": jnp.array(1.0)})
    with self.assertRaisesRegex(TypeError, "previously recorded as a scalar"):
      acc.add_step(
          None,
          {"metric": engine_types.WeightedMetric(unreduced_sum=jnp.array(1.0), denominator=jnp.array(1.0))},
      )
    engine.close()

  def test_from_configs(self):
    """Constructs `PreTrainingEngine` via `from_configs` with explicit, derived m3, and registered configs."""
    model_cfg = qwen3_config.Qwen3Config.from_model_name("qwen3-0.6b", num_hidden_layers=2, param_scan_axis=0)
    train_cfg = self._train_cfg()

    typed_engine = pretrain_engine.PreTrainingEngine.from_configs(model_cfg, train_cfg, mesh=self.mesh)
    self.assertEqual(typed_engine._config.model_name, "qwen3-0.6b")
    self.assertIs(typed_engine.mesh, self.mesh)
    typed_engine.close()

    derived_engine = pretrain_engine.PreTrainingEngine.from_configs(model_cfg, train_cfg)
    self.assertEqual(derived_engine.mesh.axis_names, m3_sharding.MESH_AXIS_NAMES)
    self.assertIs(self.mock_from_pretrained.call_args.kwargs["mesh"], derived_engine.mesh)
    derived_engine.close()

    granite_cfg = granitemoe_config.GraniteMoeModelConfig.granite_3_0_1b_a400m()
    m3_engine = pretrain_engine.PreTrainingEngine.from_configs(granite_cfg, train_cfg, mesh=self.mesh)
    self.assertEqual(m3_engine._loss_fn.__name__, "granitemoe_engine_loss_fn")
    m3_engine.close()

  def test_from_configs_derived_mesh_validation_error(self):
    """Fails fast before allocation on `PreTrainingEngine`, and closes checkpointer on `BaseTrainingEngine`."""
    model_cfg = qwen3_config.Qwen3Config.from_model_name("qwen3-0.6b", num_hidden_layers=2, param_scan_axis=0)
    train_cfg = self._train_cfg(enable_checkpointing=True)
    bad_mesh = mock.MagicMock(shape={"tensor": 3})

    with (
        mock.patch.object(m3_sharding, "mesh_from_config", return_value=bad_mesh),
        mock.patch.object(checkpointing, "CheckpointManager") as mock_mgr_cls,
    ):
      with self.assertRaisesRegex(ValueError, r"must be divisible by the 'tensor' mesh axis size"):
        pretrain_engine.PreTrainingEngine.from_configs(model_cfg, train_cfg)
    self.mock_from_pretrained.assert_not_called()
    mock_mgr_cls.assert_not_called()

    self.mock_from_pretrained.side_effect = None
    self.mock_from_pretrained.return_value = (_DummyNNXModel(), bad_mesh)
    mock_mgr = mock.MagicMock()
    with mock.patch.object(checkpointing, "CheckpointManager", return_value=mock_mgr):
      with self.assertRaisesRegex(ValueError, r"must be divisible by the 'tensor' mesh axis size"):
        base_engine.BaseTrainingEngine.from_configs(model_cfg, train_cfg)
    mock_mgr.close.assert_called_once()
    mock_mgr.save_checkpoint.assert_not_called()


if __name__ == "__main__":
  absltest.main()
