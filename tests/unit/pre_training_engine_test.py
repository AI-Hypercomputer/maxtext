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
  """Tests `PreTrainingEngine` construction, stepping, and `from_configs`."""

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
    self.enterContext(
        mock.patch.object(
            train_utils,
            "create_training_optimizer",
            return_value=(lambda step: jnp.array(0.001), optax.sgd(0.01)),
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
    engine.close()
    self.assertNotIn("tunix", sys.modules)
    self.assertFalse(any(m.endswith(".rl_engine") for m in sys.modules))

  def test_from_configs(self):
    """Constructs `PreTrainingEngine` via `from_configs` with explicit, derived, and registered m3 configs."""
    model_cfg = qwen3_config.Qwen3Config.from_model_name("qwen3-0.6b", num_hidden_layers=2, param_scan_axis=0)
    train_cfg = self._train_cfg()

    typed_engine = pretrain_engine.PreTrainingEngine.from_configs(model_cfg, train_cfg, mesh=self.mesh)
    self.assertEqual(typed_engine._config.model_name, "qwen3-0.6b")
    self.assertIs(typed_engine._mesh, self.mesh)
    typed_engine.close()

    derived_engine = pretrain_engine.PreTrainingEngine.from_configs(model_cfg, train_cfg)
    self.assertIs(derived_engine._mesh, self.mesh)
    derived_engine.close()

    granite_cfg = granitemoe_config.GraniteMoeModelConfig.granite_3_0_1b_a400m()
    m3_engine = pretrain_engine.PreTrainingEngine.from_configs(granite_cfg, train_cfg, mesh=self.mesh)
    self.assertEqual(m3_engine._loss_fn.__name__, "granitemoe_engine_loss_fn")
    m3_engine.close()

  def test_from_configs_closes_checkpointer_on_derived_mesh_error(self):
    """Closes the checkpoint manager without saving if derived-mesh validation fails."""
    model_cfg = qwen3_config.Qwen3Config.from_model_name("qwen3-0.6b", num_hidden_layers=2, param_scan_axis=0)
    bad_mesh = mock.MagicMock(shape={"tensor": 3})
    self.mock_from_pretrained.side_effect = None
    self.mock_from_pretrained.return_value = (_DummyNNXModel(), bad_mesh)
    mock_mgr = mock.MagicMock()
    with mock.patch.object(checkpointing, "CheckpointManager", return_value=mock_mgr):
      with self.assertRaisesRegex(ValueError, r"must be divisible by the 'tensor' mesh axis size"):
        pretrain_engine.PreTrainingEngine.from_configs(model_cfg, self._train_cfg(enable_checkpointing=True))
    mock_mgr.close.assert_called_once()
    mock_mgr.save_checkpoint.assert_not_called()


if __name__ == "__main__":
  absltest.main()
