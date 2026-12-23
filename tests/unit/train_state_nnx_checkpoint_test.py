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

"""TrainStateNNX checkpoint tests."""

import contextlib
import pathlib
import shutil
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock
from absl.testing import absltest
from flax import linen as nn
from flax import nnx, serialization
from flax.training import train_state
import jax
import jax.numpy as jnp
from maxtext.common import checkpointing
from maxtext.common import train_state_nnx
from maxtext.optimizers import optimizers
import optax
import orbax.checkpoint as ocp
from orbax.checkpoint import v1 as ocp_v1


class MockModel(nnx.Module):
  """A simple model for checkpoint testing."""

  def __init__(self, rngs: nnx.Rngs):
    self.linear = nnx.Linear(2, 1, rngs=rngs)

  def __call__(self, x):
    return self.linear(x)


class LinenMockModel(nn.Module):
  """The Linen equivalent of the MockModel."""

  @nn.compact
  def __call__(self, x):
    # We name the layer 'linear' to match the attribute name in the NNX MockModel
    return nn.Dense(features=1, name="linear")(x)


def _replicate_for_orbax(pytree):
  """Give every array a replicated NamedSharding so Orbax can save in multi-host CI.

  Orbax refuses arrays with the default SingleDeviceSharding when
  jax.process_count() > 1. Putting each leaf on a NamedSharding over the local
  mesh works in both single- and multi-host environments without changing
  values.
  """
  mesh = jax.sharding.Mesh(jax.devices(), ("x",))
  sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
  return jax.tree.map(lambda x: jax.device_put(x, sharding) if isinstance(x, jax.Array) else x, pytree)


class TestEmergencyReplicatorCheckpointManager(unittest.TestCase):
  """Tests for emergency replicator checkpoint manager construction."""

  def test_colocated_python_option_is_forwarded(self):
    checkpoint_manager = object()
    mesh = object()

    with mock.patch.object(
        checkpointing.emergency_checkpointing,
        "ReplicatorCheckpointManager",
        return_value=checkpoint_manager,
    ) as manager_cls:
      result = checkpointing.create_orbax_emergency_replicator_checkpoint_manager(
          "/tmp/mtc",
          save_interval_steps=10,
          global_mesh=mesh,
          colocated_python_checkpointing=True,
      )

    self.assertIs(result, checkpoint_manager)
    manager_cls.assert_called_once()
    args, kwargs = manager_cls.call_args
    self.assertEqual(str(args[0]), "/tmp/mtc")
    options = kwargs["options"]
    self.assertEqual(options.save_interval_steps, 10)
    self.assertTrue(options.use_colocated_python)
    self.assertIs(kwargs["global_mesh"], mesh)


class TestTrainStateNNXCheckpoint(unittest.TestCase):
  """Class to test NNX checkpoint."""

  def setUp(self):
    self.rngs = nnx.Rngs(0)
    self.model = MockModel(rngs=self.rngs)

    # Setup a chained optimizer: Gradient Clipping -> Adam
    # Note: optax.adam is also a chain (scale_by_adam + scale_by_learning_rate).
    # This creates a nested state structure: (EmptyState, (ScaleByAdamState, EmptyState))
    self.tx = optax.chain(
        optax.clip_by_global_norm(max_norm=1.0),
        optax.adam(1e-3),
    )

  def test_checkpoint_structure(self):
    """Ensures the state object contains both model and optimizer keys."""
    optimizer = nnx.Optimizer(self.model, self.tx, wrt=nnx.Param)
    state = train_state_nnx.TrainStateNNX(self.model, optimizer)

    # We use .to_pure_dict() to simulate the format stored in a checkpoint.
    # This converts nnx.Variable/State objects into raw arrays and dictionaries.
    full_state = nnx.state(state).to_pure_dict()

    # 1. Verify Top-level Keys
    self.assertIn("model", full_state)
    self.assertIn("optimizer", full_state)

    # 2. Verify Optimizer Internal Structure
    opt_inner_state = full_state["optimizer"]["opt_state"]

    # Because we used optax.chain(clip, adam), index 0 is clip, index 1 is adam.
    # Since adam is also a chain, index 1 is itself a dictionary/tuple representation.
    # Adam's momentum (mu/nu) is in the first element of its own sub-chain.
    adam_component = opt_inner_state[1][0]

    self.assertIn("mu", adam_component, "Adam 'mu' buffer not found in pure dict state.")
    self.assertIn("nu", adam_component, "Adam 'nu' buffer not found in pure dict state.")

    # In a pure dict, these are nested dictionaries containing arrays, not NNX objects.
    self.assertIsInstance(adam_component["mu"], dict)
    self.assertIsInstance(adam_component["nu"], dict)

    # To verify a specific leaf, we navigate the dictionary hierarchy:
    self.assertIsInstance(adam_component["mu"]["linear"]["kernel"], jax.Array)

  def test_checkpoint_and_restore(self):
    """Verifies that the full state can be captured and restored into a new instance."""
    # 1. Initialize original state and optimizer
    optimizer = nnx.Optimizer(self.model, self.tx, wrt=nnx.Param)
    state_original = train_state_nnx.TrainStateNNX(self.model, optimizer)

    # 2. Perform a training step to modify weights and optimizer buffers
    def loss_fn(m):
      return jnp.mean(m(jnp.ones((1, 2))) ** 2)

    grads = nnx.grad(loss_fn)(state_original.model)
    state_original.apply_gradients(grads)

    # Capture state after one step
    original_kernel_val = state_original.model.linear.kernel.value
    original_step_val = state_original.optimizer.step.value
    self.assertEqual(original_step_val, 1)

    # 3. Capture the "Checkpoint" as a pure dictionary
    checkpoint_state = nnx.state(state_original).to_pure_dict()

    # 4. Initialize a fresh, different instance
    new_rngs = nnx.Rngs(1)
    new_model = MockModel(rngs=new_rngs)
    new_optimizer = nnx.Optimizer(new_model, self.tx, wrt=nnx.Param)
    state_restored = train_state_nnx.TrainStateNNX(new_model, new_optimizer)

    # Check differences before restoration
    self.assertEqual(state_restored.optimizer.step.value, 0)
    self.assertFalse(jnp.allclose(state_restored.model.linear.kernel.value, original_kernel_val))

    # 5. Restore the state into the new instance.
    # nnx.update supports updating from a pure dictionary.
    nnx.update(state_restored, checkpoint_state)

    # 6. Verify restoration
    # Check step counter
    self.assertEqual(state_restored.optimizer.step.value, original_step_val)
    # Check model weights
    self.assertTrue(jnp.allclose(state_restored.model.linear.kernel.value, original_kernel_val))

    # Check that it can still be trained after restoration
    new_grads = nnx.grad(loss_fn)(state_restored.model)
    state_restored.apply_gradients(new_grads)
    self.assertEqual(state_restored.optimizer.step.value, 2)

  def test_restore_from_linen_state(self):
    """Verifies a multi-stage migration: Linen CKPT -> Migrate -> NNX CKPT -> Restore."""
    # 1. Setup Linen TrainState (Simulating original training)
    linen_model = LinenMockModel()
    dummy_input = jnp.ones((1, 2))
    variables = linen_model.init(jax.random.key(42), dummy_input)

    state_linen = train_state.TrainState.create(apply_fn=linen_model.apply, params=variables["params"], tx=self.tx)

    # Perform a step to populate optimizer buffers
    grads = jax.tree.map(jnp.ones_like, state_linen.params)
    state_linen = state_linen.apply_gradients(grads=grads)

    temp_dir = pathlib.Path(tempfile.mkdtemp())
    try:
      # --- PHASE 1: Save Legacy Linen Checkpoint ---
      linen_ckpt_dir = temp_dir / "linen_ckpt"
      mngr_linen = ocp.CheckpointManager(
          linen_ckpt_dir, options=ocp.CheckpointManagerOptions(create=True), item_handlers=ocp.StandardCheckpointHandler()
      )
      mngr_linen.save(0, args=ocp.args.StandardSave(_replicate_for_orbax(state_linen)))
      mngr_linen.wait_until_finished()

      # --- PHASE 2: Read Linen CKPT and Convert to NNX Structure ---
      # Load it back without knowing the blueprint (reading as a pure PyTree)
      restored_linen_obj = mngr_linen.restore(0)

      # Convert the restored object to a pure dictionary structure.
      restored_linen_dict = serialization.to_state_dict(restored_linen_obj)

      # Helper to recursively convert string keys back to integers
      # and filter out None values.
      def recursive_clean(obj):
        if isinstance(obj, dict):
          return {int(k) if k.isdigit() else k: recursive_clean(v) for k, v in obj.items() if v is not None}
        return obj

      # Converted dict - simple PyTree mapping, no NNX Module initialization needed here.
      # This simulates a situation where the conversion logic is blueprint-agnostic.
      linen_as_nnx_dict = {
          "model": restored_linen_dict["params"],
          "optimizer": {
              "step": jnp.array(restored_linen_dict["step"]),
              "opt_state": recursive_clean(restored_linen_dict["opt_state"]),
          },
      }

      # --- PHASE 3: Save as Native NNX Checkpoint ---
      nnx_ckpt_dir = temp_dir / "nnx_ckpt"
      mngr_nnx = ocp.CheckpointManager(
          nnx_ckpt_dir, options=ocp.CheckpointManagerOptions(create=True), item_handlers=ocp.StandardCheckpointHandler()
      )
      # We save the raw dictionary directly to disk.
      mngr_nnx.save(0, args=ocp.args.StandardSave(_replicate_for_orbax(linen_as_nnx_dict)))
      mngr_nnx.wait_until_finished()

      # --- PHASE 4: Restore from NNX Checkpoint to target Model ---
      nnx_model = MockModel(rngs=nnx.Rngs(0))
      nnx_optimizer = nnx.Optimizer(nnx_model, self.tx, wrt=nnx.Param)
      state_nnx = train_state_nnx.TrainStateNNX(nnx_model, nnx_optimizer)

      # We now restore using the nnx.State as a blueprint. This ensures Orbax
      # correctly maps the arrays on disk to the model's structural expectation.
      blueprint = nnx.state(state_nnx).to_pure_dict()
      restored_nnx_pytree = mngr_nnx.restore(0, args=ocp.args.StandardRestore(item=blueprint))
      nnx.update(state_nnx, restored_nnx_pytree)

      # --- PHASE 5: Verification ---
      # 1. Verify Step
      self.assertEqual(state_nnx.optimizer.step.value, 1)

      # 2. Verify Weights
      self.assertTrue(jnp.allclose(state_nnx.model.linear.kernel.value, state_linen.params["linear"]["kernel"]))

      # 3. Verify Chained Optimizer State (Clip at index 0, Adam at index 1)
      self.assertEqual(type(state_nnx.optimizer.opt_state[0]), type(state_linen.opt_state[0]))

      # state_linen.opt_state[1] is the Adam chain state.
      # state_linen.opt_state[1][0] is the ScaleByAdamState containing 'mu'.
      self.assertTrue(
          jnp.allclose(
              state_nnx.optimizer.opt_state[1][0].mu["linear"]["kernel"],
              state_linen.opt_state[1][0].mu["linear"]["kernel"],
          )
      )

    finally:
      # Cleanup temporary directory
      shutil.rmtree(temp_dir)

  def test_restore_from_checkpoint_model_params(self):
    """Verifies that model parameters can be restored from model params only."""
    # 1. Setup mocked parameters manually (no Linen model needed for setup)
    # This structure matches the path model.linear.kernel/bias in the NNX MockModel.
    mock_params = {"linear": {"kernel": jnp.ones((2, 1)) * 9.0, "bias": jnp.zeros((1,))}}

    # Simplified checkpoint dictionary using hardcoded mocked params as requested
    checkpoint_dict = {
        "model": mock_params,
    }

    temp_dir = pathlib.Path(tempfile.mkdtemp())
    try:
      # --- PHASE 1: Save the partial checkpoint ---
      mngr = ocp.CheckpointManager(
          temp_dir, options=ocp.CheckpointManagerOptions(create=True), item_handlers=ocp.StandardCheckpointHandler()
      )
      mngr.save(0, args=ocp.args.StandardSave(_replicate_for_orbax(checkpoint_dict)))
      mngr.wait_until_finished()

      # --- PHASE 2: Restore into a full TrainStateNNX ---
      nnx_model = MockModel(rngs=nnx.Rngs(0))
      nnx_optimizer = nnx.Optimizer(nnx_model, self.tx, wrt=nnx.Param)
      state_nnx = train_state_nnx.TrainStateNNX(nnx_model, nnx_optimizer)

      # We use nnx.state to get a full blueprint as a reference.
      full_nnx_pure_dict = nnx.state(state_nnx).to_pure_dict()
      blueprint = {"model": full_nnx_pure_dict["model"]}

      # If we don't know if the checkpoint on disk has 'optimizer' or not, we simulate
      # schema-agnostic restoration by calling restore without a blueprint.
      # This avoids Orbax structural mismatch errors while allowing us to see the data.
      restored_pytree = mngr.restore(0, args=ocp.args.StandardRestore(item=blueprint))

      # Use nnx.update to apply the restored data to the stateful NNX object.
      # nnx.update is naturally partial: it will update 'model' from the restored dict
      # and leave 'optimizer' untouched at its initialized value.
      nnx.update(state_nnx, restored_pytree)

      # --- PHASE 3: Verification ---
      # Check that weights were restored to the specific mock values
      self.assertTrue(jnp.allclose(state_nnx.model.linear.kernel.value, mock_params["linear"]["kernel"]))
      # Step remains at its initialized value (0) because it was not in the checkpoint
      self.assertEqual(state_nnx.optimizer.step.value, 0)

      # Verify that the optimizer state still exists in the object (initialized)
      # even though it was not provided in the checkpoint.
      # Adam's state is at index 1 of the chain, and it's a nested structure (tuple).
      # We verify that index 0 (ScaleByAdamState) contains the 'mu' State container.
      self.assertIsInstance(state_nnx.optimizer.opt_state[1][0].mu, nnx.State)

    finally:
      # Cleanup temporary directory
      shutil.rmtree(temp_dir)


class TestMaybeSaveCheckpointStepAlignment(unittest.TestCase):
  """Verify maybe_save_checkpoint's fallback step matches the last completed step.

  When the training loop's final save calls maybe_save_checkpoint without an
  explicit `step`, it derives `actual_step` from the state:
    - NNX:   int(state.optimizer.step) - 1
    - Linen: int(state.step) - 1
  Both TrainStateNNX.apply_gradients (via nnx.Optimizer.update) and Linen
  TrainState.apply_gradients increment the counter by 1 per call, so after N
  gradient applications the counter is N and the "last completed step" is N-1.
  """

  N_STEPS = 5

  def setUp(self):
    self.tx = optax.adam(1e-3)

  def _config(self, **overrides):
    """Builds a minimal checkpoint config for maybe_save_checkpoint tests."""
    values = {
        "checkpoint_period": 10,
        "async_checkpointing": False,
        "enable_diloco": False,
        "enable_continuous_checkpointing": False,
        "enable_emergency_checkpoint": False,
        "enable_multi_tier_checkpointing": False,
        "local_checkpoint_period": 0,
        "enable_autocheckpoint": False,
        "elastic_enabled": False,
    }
    values.update(overrides)
    return SimpleNamespace(**values)

  def _build_nnx_state(self, num_steps):
    """Build an nnx.State flattened from TrainStateNNX after num_steps gradient applications."""
    model = MockModel(rngs=nnx.Rngs(0))
    optimizer = nnx.Optimizer(model, self.tx, wrt=nnx.Param)
    state = train_state_nnx.TrainStateNNX(model, optimizer)

    def loss_fn(m):
      return jnp.mean(m(jnp.ones((1, 2))) ** 2)

    for _ in range(num_steps):
      grads = nnx.grad(loss_fn)(state.model)
      state.apply_gradients(grads)
    # maybe_save_checkpoint is called with a flat nnx.State in the NNX path
    # (train_step returns nnx.state(new_state)).
    return nnx.state(state)

  def _build_linen_state(self, num_steps):
    """Build a Linen TrainState after num_steps gradient applications."""
    model = LinenMockModel()
    variables = model.init(jax.random.key(0), jnp.ones((1, 2)))
    state = train_state.TrainState.create(apply_fn=model.apply, params=variables["params"], tx=self.tx)
    grads = jax.tree.map(jnp.ones_like, state.params)
    for _ in range(num_steps):
      state = state.apply_gradients(grads=grads)
    return state

  def _invoke_maybe_save(self, state):
    """Call maybe_save_checkpoint with save_checkpoint patched, return {step, state} captured."""
    # checkpoint_period=1 keeps force_ckpt_save False regardless of actual_step.
    config = self._config(checkpoint_period=1)
    mgr = mock.MagicMock()
    mgr.latest = None  # no existing checkpoint -> _latest_step() is None, so the save proceeds

    captured = {}

    def fake_save_checkpoint(_mgr, step, state_arg, *_args, **_kwargs):
      captured["step"] = step
      captured["state"] = state_arg
      return False  # no save happened => print_save_message is skipped

    with (
        mock.patch.object(checkpointing, "save_checkpoint", side_effect=fake_save_checkpoint),
        mock.patch.object(checkpointing.multihost_utils, "reached_preemption_sync_point", return_value=False),
    ):
      checkpointing.maybe_save_checkpoint(mgr, state, config, data_iterator=None, step=None)
    return captured

  def test_nnx_final_save_step_is_n_minus_1(self):
    state = self._build_nnx_state(self.N_STEPS)
    self.assertEqual(int(state.optimizer.step.value), self.N_STEPS)
    captured = self._invoke_maybe_save(state)
    self.assertEqual(captured["step"], self.N_STEPS - 1)

  def test_nnx_state_is_saved_in_linen_layout(self):
    """save_checkpoint reshapes the NNX state to the Linen on-disk layout."""
    state = self._build_nnx_state(self.N_STEPS)
    self.assertIsInstance(state, nnx.State)  # precondition: NNX train_step returns an nnx.State

    config = self._config(enable_checkpointing=True, checkpoint_period=1)
    mgr = mock.MagicMock()

    mgr.use_async = False

    with mock.patch.object(checkpointing.multihost_utils, "reached_preemption_sync_point", return_value=False):
      checkpointing.save_checkpoint(mgr, self.N_STEPS - 1, state, config=config, force=True)

    # save_checkpoint should pass a plain dict in Linen layout to Orbax, not the nnx.State.
    mgr.save_checkpointables.assert_called_once()
    saved = mgr.save_checkpointables.call_args.args[1]["items"]
    self.assertIsInstance(saved, dict)
    self.assertNotIsInstance(saved, nnx.State)
    # Linen layout: {params: {params: ...}, step, opt_state}; not the NNX {model, optimizer}.
    self.assertIn("params", saved)
    self.assertIn("step", saved)
    self.assertIn("opt_state", saved)
    self.assertNotIn("model", saved)
    self.assertNotIn("optimizer", saved)
    self.assertIn("params", saved["params"])

  def test_maybe_save_checkpoint_skips_if_already_saved(self):
    """Verify maybe_save_checkpoint skips saving if latest_step matches actual_step."""
    state = self._build_nnx_state(self.N_STEPS)
    actual_step = self.N_STEPS - 1

    config = self._config(checkpoint_period=1)
    mgr = mock.MagicMock()
    # Latest saved step matches actual_step -> save should be skipped.
    mgr.latest = mock.MagicMock(step=actual_step)

    save_checkpoint_mock = mock.MagicMock()

    with (
        mock.patch.object(checkpointing, "save_checkpoint", save_checkpoint_mock),
        mock.patch.object(checkpointing.multihost_utils, "reached_preemption_sync_point", return_value=False),
    ):
      checkpointing.maybe_save_checkpoint(mgr, state, config, data_iterator=None, step=None)

    # Assert that save_checkpoint was NOT called!
    save_checkpoint_mock.assert_not_called()

  def test_maybe_save_checkpoint_saves_if_not_already_saved(self):
    """Verify maybe_save_checkpoint saves if latest_step does not match actual_step."""
    state = self._build_nnx_state(self.N_STEPS)
    actual_step = self.N_STEPS - 1

    config = self._config(checkpoint_period=1)
    mgr = mock.MagicMock()
    # Latest saved step differs from actual_step -> save should happen.
    mgr.latest = mock.MagicMock(step=actual_step - 1)

    save_checkpoint_mock = mock.MagicMock()
    save_checkpoint_mock.return_value = False

    with (
        mock.patch.object(checkpointing, "save_checkpoint", save_checkpoint_mock),
        mock.patch.object(checkpointing.multihost_utils, "reached_preemption_sync_point", return_value=False),
    ):
      checkpointing.maybe_save_checkpoint(mgr, state, config, data_iterator=None, step=None)

    # Assert that save_checkpoint WAS called!
    save_checkpoint_mock.assert_called_once()

  def test_maybe_save_checkpoint_skips_non_checkpoint_step_before_state_work(
      self,
  ):
    """Non-checkpoint steps should not query latest_step or build save args."""
    state = mock.Mock()
    config = self._config()
    mgr = mock.MagicMock()

    with (
        mock.patch.object(checkpointing, "save_checkpoint") as save_checkpoint_mock,
        mock.patch.object(train_state_nnx, "to_checkpoint_dict") as to_checkpoint_dict_mock,
        mock.patch.object(
            checkpointing.multihost_utils, "reached_preemption_sync_point", return_value=False
        ) as reached_preemption_mock,
    ):
      checkpointing.maybe_save_checkpoint(mgr, state, config, data_iterator=None, step=3)

    reached_preemption_mock.assert_called_once_with(3)
    mgr.wait.assert_not_called()
    to_checkpoint_dict_mock.assert_not_called()
    save_checkpoint_mock.assert_not_called()

  def test_maybe_save_checkpoint_handles_preemption_on_non_checkpoint_step(
      self,
  ):
    """Non-checkpoint steps must still honor preemption handling."""
    state = mock.Mock()
    config = self._config()
    mgr = mock.MagicMock()

    with (
        mock.patch.object(checkpointing, "save_checkpoint") as save_checkpoint_mock,
        mock.patch.object(train_state_nnx, "to_checkpoint_dict") as to_checkpoint_dict_mock,
        mock.patch.object(
            checkpointing.multihost_utils, "reached_preemption_sync_point", return_value=True
        ) as reached_preemption_mock,
    ):
      with self.assertRaises(checkpointing.exceptions.StopTraining):
        checkpointing.maybe_save_checkpoint(mgr, state, config, data_iterator=None, step=3)

    reached_preemption_mock.assert_called_once_with(3)
    mgr.wait.assert_called_once_with()
    to_checkpoint_dict_mock.assert_not_called()
    save_checkpoint_mock.assert_not_called()

  def test_maybe_save_checkpoint_allows_local_checkpoint_period(self):
    """Emergency and multi-tier local checkpoint periods dispatch save work."""
    for checkpoint_flag in (
        "enable_emergency_checkpoint",
        "enable_multi_tier_checkpointing",
    ):
      with self.subTest(checkpoint_flag=checkpoint_flag):
        state = mock.Mock()
        config = self._config(
            checkpoint_period=100,
            local_checkpoint_period=5,
            **{checkpoint_flag: True},
        )
        mgr = mock.MagicMock()
        mgr.latest = None
        save_checkpoint_mock = mock.MagicMock(return_value=False)

        with (
            mock.patch.object(checkpointing, "save_checkpoint", save_checkpoint_mock),
            mock.patch.object(
                checkpointing.multihost_utils, "reached_preemption_sync_point", return_value=False
            ) as reached_preemption_mock,
        ):
          checkpointing.maybe_save_checkpoint(mgr, state, config, data_iterator=None, step=5)

        reached_preemption_mock.assert_called_once_with(5)
        mgr.wait.assert_not_called()
        save_checkpoint_mock.assert_called_once()

  def test_maybe_save_checkpoint_allows_mtc_period_with_continuous_policy(
      self,
  ):
    """Continuous checkpointing should not suppress MTC local saves."""
    state = mock.Mock()
    config = self._config(
        checkpoint_period=100,
        enable_continuous_checkpointing=True,
        enable_multi_tier_checkpointing=True,
        local_checkpoint_period=5,
    )
    mgr = mock.MagicMock()
    mgr.should_save.return_value = False
    mgr.latest = None
    save_checkpoint_mock = mock.MagicMock(return_value=False)

    with (
        mock.patch.object(checkpointing, "save_checkpoint", save_checkpoint_mock),
        mock.patch.object(
            checkpointing.multihost_utils, "reached_preemption_sync_point", return_value=False
        ) as reached_preemption_mock,
    ):
      checkpointing.maybe_save_checkpoint(mgr, state, config, data_iterator=None, step=5)

    mgr.should_save.assert_called_once_with(5)
    reached_preemption_mock.assert_called_once_with(5)
    save_checkpoint_mock.assert_called_once()

  def test_maybe_save_checkpoint_checks_scale_up_after_unsaved_dispatch(self):
    """Elastic scale-up is checked after save dispatch even when no checkpoint was saved."""
    state = mock.Mock()
    config = self._config(checkpoint_period=1, elastic_enabled=True)
    mgr = mock.MagicMock()
    mgr.latest = None
    save_checkpoint_mock = mock.MagicMock(return_value=False)

    with (
        mock.patch.object(checkpointing, "save_checkpoint", save_checkpoint_mock),
        mock.patch.object(checkpointing.elastic_utils, "maybe_elastic_scale_up") as mock_maybe_scale_up,
        mock.patch.object(
            checkpointing.multihost_utils,
            "reached_preemption_sync_point",
            return_value=False,
        ) as reached_preemption_mock,
    ):
      checkpointing.maybe_save_checkpoint(mgr, state, config, data_iterator=None, step=5)

    reached_preemption_mock.assert_called_once_with(5)
    save_checkpoint_mock.assert_called_once()
    mock_maybe_scale_up.assert_called_once_with(config, mgr)


class TestLinenCheckpointFormatConverters(unittest.TestCase):
  """to_linen_checkpoint_dict / from_linen_checkpoint_dict (NNX <-> Linen on-disk layout)."""

  def _nnx_pure(self):
    # A 3-element optax chain (e.g. adamw): index 1 is an EmptyState (absent in the int-keyed dict).
    return {
        "model": {
            "decoder": {"norm": {"scale": jnp.ones((3,))}},
            "dropout": {"rngs": {"default": {"key": jnp.ones((2,), dtype=jnp.uint32)}}},  # NNX-only
        },
        "optimizer": {
            "step": jnp.asarray(7, dtype=jnp.uint32),
            "opt_state": {
                0: {
                    "count": jnp.asarray(7),
                    "mu": {"decoder": jnp.ones((3,))},
                    "nu": {"decoder": jnp.ones((3,))},
                },
                2: {"count": jnp.asarray(7)},
            },
        },
    }

  def test_to_linen_layout(self):
    linen = train_state_nnx.to_linen_checkpoint_dict(self._nnx_pure())
    self.assertEqual(set(linen.keys()), {"params", "step", "opt_state"})
    self.assertIn("params", linen["params"])  # params/params/ collection wrap
    self.assertNotIn("dropout", linen["params"]["params"])  # NNX-only rngs/dropout stripped
    self.assertEqual(linen["step"].dtype, jnp.int32)  # Linen step is int32
    # opt_state is a list with None for the EmptyState slot, mu/nu wrapped under params.
    self.assertIsInstance(linen["opt_state"], list)
    self.assertEqual(len(linen["opt_state"]), 3)
    self.assertIsNone(linen["opt_state"][1])
    self.assertIn("params", linen["opt_state"][0]["mu"])

  def test_round_trip_preserves_values(self):
    nnx_pure = self._nnx_pure()
    back = train_state_nnx.from_linen_checkpoint_dict(train_state_nnx.to_linen_checkpoint_dict(nnx_pure))
    self.assertEqual(set(back.keys()), {"model", "optimizer"})
    self.assertEqual(back["optimizer"]["step"].dtype, jnp.uint32)  # NNX step back to uint32
    self.assertEqual(set(back["optimizer"]["opt_state"].keys()), {0, 2})  # int-keyed dict, EmptyState dropped
    self.assertNotIn("params", back["optimizer"]["opt_state"][0]["mu"])  # mu/nu unwrapped
    self.assertTrue(
        jnp.array_equal(
            nnx_pure["model"]["decoder"]["norm"]["scale"],
            back["model"]["decoder"]["norm"]["scale"],
        )
    )

  def test_cast_step_handles_shapedtypestruct(self):
    sds = jax.ShapeDtypeStruct((), jnp.uint32)
    out = train_state_nnx._cast_step(sds, jnp.int32)  # pylint: disable=protected-access
    self.assertIsInstance(out, jax.ShapeDtypeStruct)
    self.assertEqual(out.dtype, jnp.int32)

  def test_wrapped_partition_state_resumes_train_py_moments(self):
    def labels(params):
      return jax.tree_util.tree_map_with_path(
          lambda path, _: "frozen" if any(getattr(k, "key", None) == "bias" for k in path) else "trainable",
          params,
      )

    adam_pax = optimizers.adam_pax(optax.constant_schedule(1e-2), 0.9, 0.999, 1e-8, 0.0, 0.0)
    for name, base in (("adamw", optax.adamw(1e-2)), ("adam_pax", adam_pax)):
      with self.subTest(optimizer=name), tempfile.TemporaryDirectory() as tmpdir:
        partitioned = optax.multi_transform({"trainable": base, "frozen": optax.set_to_zero()}, labels)
        tx = optimizers.skip_step_on_spikes(partitioned, interval=4, scaling_factor=2.0)
        model = MockModel(nnx.Rngs(0))
        state = train_state_nnx.TrainStateNNX(model, nnx.Optimizer(model, tx, wrt=nnx.Param))
        state.apply_gradients(nnx.grad(lambda m: jnp.sum(m(jnp.ones((1, 2)))))(model))
        pure = nnx.state(state).to_pure_dict()
        # Older train.py binaries store nested chains as dicts and moments without a params collection.
        old_items = {
            "params": {"params": pure["model"]},
            "step": jnp.int32(1),
            "opt_state": pure["optimizer"]["opt_state"],
        }
        saved = train_state_nnx.to_checkpoint_dict_for_save(state)
        self.assertEqual(jax.tree.structure(saved), jax.tree.structure(old_items))
        with contextlib.closing(ocp_v1.training.Checkpointer(tmpdir)) as cp:
          cp.save_checkpointables(1, {"items": _replicate_for_orbax(old_items)}, force=True)
        abstract = jax.eval_shape(lambda s=state: nnx.state(s))
        restored, _ = checkpointing.load_state_if_possible(None, None, "", str(pathlib.Path(tmpdir) / "1"), 1, abstract)
        actual = restored["items"].to_pure_dict()["optimizer"]
        self.assertEqual(int(actual["step"]), 1)
        expected = old_items["opt_state"]["inner_state"]["inner_states"]["trainable"]["inner_state"]
        got = actual["opt_state"]["inner_state"]["inner_states"]["trainable"]["inner_state"]
        if name == "adamw":
          expected, got = expected[0], got[0]
        for moment in ("mu", "nu"):
          kernel = expected[moment]["linear"]["kernel"]
          self.assertTrue(jnp.all(kernel != 0))
          self.assertTrue(jnp.array_equal(got[moment]["linear"]["kernel"], kernel))

  def test_emergency_save_matches_unscanned_restore_target(self):
    model = nnx.Module()
    model.decoder = nnx.Module()
    model.decoder.layers = nnx.Sequential(MockModel(nnx.Rngs(0)))
    state = train_state_nnx.TrainStateNNX(model, nnx.Optimizer(model, optax.adam(1e-2), wrt=nnx.Param))
    cfg = SimpleNamespace(enable_multi_tier_checkpointing=False, checkpoint_storage_target_data_file_size_bytes=1 << 20)
    # Use the v0 Composite(state=...) save/restore path with a local manager instead of a multi-host deployment.
    options = ocp.CheckpointManagerOptions(enable_async_checkpointing=False)
    with (
        tempfile.TemporaryDirectory() as tmpdir,
        contextlib.closing(ocp.CheckpointManager(tmpdir, options=options)) as cp,
    ):
      emergency = mock.Mock(spec=checkpointing.EmergencyCheckpointManager, wraps=cp)
      checkpointing.save_checkpoint(emergency, 1, _replicate_for_orbax(nnx.state(state)), config=cfg, force=True)
      abstract = jax.eval_shape(lambda: nnx.state(state))
      restored, _ = checkpointing.load_state_if_possible(emergency, None, "", "", 1, abstract, step=1)
      kernel = restored["model"]["decoder"]["layers"]["layers"][0]["linear"]["kernel"]
      self.assertTrue(jnp.array_equal(kernel[...], model.decoder.layers.layers[0].linear.kernel[...]))

  def test_unscanned_sequential_orbax_round_trip_uses_canonical_layers_i(self):
    class _RoutingBias(nnx.Variable):  # pylint: disable=abstract-method
      pass

    class _Block(nnx.Module):

      def __init__(self, rngs):
        self.linear = nnx.Linear(2, 2, use_bias=False, rngs=rngs)
        self.stat = nnx.BatchStat(jnp.array([1.0, 2.0]))
        self.routing_bias = _RoutingBias(jnp.zeros((2,)))

    class _Model(nnx.Module):

      def __init__(self, rngs, use_sequential: bool = True):
        block = _Block(rngs)
        self.decoder = nnx.Module()
        self.decoder.layers = nnx.Sequential(block) if use_sequential else nnx.List([block])

    tx = optax.adam(1e-2)
    cfg = SimpleNamespace(
        enable_checkpointing=True,
        checkpoint_period=1,
        async_checkpointing=False,
        dataset_type="synthetic",
        enable_diloco=False,
        scan_layers=False,
        enable_autocheckpoint=False,
        enable_continuous_checkpointing=False,
        enable_single_replica_ckpt_restoring=False,
        colocated_python_checkpointing=False,
        lora=None,
    )
    with tempfile.TemporaryDirectory() as tmpdir:
      mgr = checkpointing.create_orbax_checkpoint_manager(
          tmpdir, enable_checkpointing=True, use_async=False, save_interval_steps=1
      )
      model = _Model(nnx.Rngs(0), use_sequential=True)
      state = train_state_nnx.TrainStateNNX(model, nnx.Optimizer(model, tx, wrt=nnx.Param))
      grads = nnx.grad(lambda m: jnp.sum(m.decoder.layers.layers[0].linear.kernel[...] ** 2))(state.model)
      state.apply_gradients(grads)
      orig_block = state.model.decoder.layers.layers[0]
      orig_block.stat[...] = jnp.array([7.0, 8.0])
      orig_block.routing_bias[...] = jnp.array([3.0, 4.0])

      with mock.patch.object(checkpointing.multihost_utils, "reached_preemption_sync_point", return_value=False):
        self.assertTrue(checkpointing.save_checkpoint(mgr, 1, nnx.state(state), config=cfg, force=True))

      # On-disk keys must be canonical `decoder/layers_0` across params, opt_state, and nnx_aux.
      items_meta = mgr.checkpointables_metadata(1).metadata["items"]
      self.assertIn("layers_0", items_meta["params"]["params"]["decoder"])
      self.assertNotIn("layers", items_meta["params"]["params"]["decoder"])
      self.assertIn("layers_0", items_meta["opt_state"][0]["mu"]["params"]["decoder"])
      self.assertIn("layers_0", items_meta["nnx_aux"]["model"]["decoder"])

      # Restore back into both `nnx.Sequential` and `nnx.List` models via `load_state_if_possible`.
      for use_sequential in (True, False):
        fresh_model = _Model(nnx.Rngs(9), use_sequential=use_sequential)
        fresh_state = train_state_nnx.TrainStateNNX(fresh_model, nnx.Optimizer(fresh_model, tx, wrt=nnx.Param))
        abstract = jax.eval_shape(lambda s=fresh_state: nnx.state(s))
        restored, _ = checkpointing.load_state_if_possible(
            mgr,
            data_iterator=None,
            load_parameters_from_path="",
            load_full_state_from_path="",
            checkpoint_storage_concurrent_gb=1,
            abstract_unboxed_pre_state=abstract,
            enable_single_replica_ckpt_restoring=False,
            maxtext_config=cfg,
        )
        nnx.update(fresh_state, restored["items"])
        fresh_block = (
            fresh_state.model.decoder.layers.layers[0] if use_sequential else fresh_state.model.decoder.layers[0]
        )
        self.assertTrue(jnp.array_equal(fresh_block.linear.kernel[...], orig_block.linear.kernel[...]))
        self.assertTrue(jnp.array_equal(fresh_block.stat[...], orig_block.stat[...]))
      mgr.close()

      # Params-only loads request the mirrored custom collection, not batch stats or optimizer state.
      abstract_params = jax.eval_shape(lambda: nnx.state(model, (nnx.Param, _RoutingBias)))
      params = checkpointing.load_params_from_path(str(pathlib.Path(tmpdir) / "1"), abstract_params, 1)
      block = params["decoder"]["layers"]["layers"][0]
      self.assertTrue(jnp.array_equal(block["linear"]["kernel"][...], orig_block.linear.kernel[...]))
      self.assertTrue(jnp.array_equal(block["routing_bias"][...], orig_block.routing_bias[...]))

      # Also restore an older checkpoint written directly in `decoder/layers/0` (`nnx.List`) form.
      legacy_dir = pathlib.Path(tmpdir) / "list_ckpt"
      list_model = _Model(nnx.Rngs(3), use_sequential=False)
      list_state = train_state_nnx.TrainStateNNX(list_model, nnx.Optimizer(list_model, tx, wrt=nnx.Param))
      raw_list_items = train_state_nnx.to_checkpoint_dict(list_state)
      cp = ocp_v1.training.Checkpointer(str(legacy_dir))
      cp.save_checkpointables(0, {"items": raw_list_items}, force=True)
      cp.close()

      seq_model = _Model(nnx.Rngs(4), use_sequential=True)
      seq_state = train_state_nnx.TrainStateNNX(seq_model, nnx.Optimizer(seq_model, tx, wrt=nnx.Param))
      abstract_seq = jax.eval_shape(lambda: nnx.state(seq_state))
      restored_full, _ = checkpointing.load_state_if_possible(
          None,
          data_iterator=None,
          load_parameters_from_path="",
          load_full_state_from_path=str(legacy_dir / "0"),
          checkpoint_storage_concurrent_gb=1,
          abstract_unboxed_pre_state=abstract_seq,
          enable_single_replica_ckpt_restoring=False,
          maxtext_config=cfg,
      )
      nnx.update(seq_state, restored_full["items"])
      self.assertTrue(
          jnp.array_equal(
              seq_state.model.decoder.layers.layers[0].linear.kernel[...],
              list_state.model.decoder.layers[0].linear.kernel[...],
          )
      )


if __name__ == "__main__":
  absltest.main()
