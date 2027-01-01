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

"""Unit tests for `BaseTrainingEngine`, `engine_kernels`, and `checkpointing`."""

# pylint: disable=protected-access

import contextlib
import dataclasses
import json
import os
import subprocess
import sys
from typing import Any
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
from maxtext.optimizers import optimizers
from maxtext.training_engine import base_engine
from maxtext.training_engine import checkpointing
from maxtext.training_engine import engine_kernels
from maxtext.training_engine import engine_sharding
from maxtext.training_engine import engine_types
from maxtext.utils import maxtext_utils
from maxtext.utils import model_creation_utils
from maxtext.utils import train_utils
from tests.utils.test_helpers import get_test_config_path
import numpy as np
import optax
import orbax.checkpoint as ocp_v0
from orbax.checkpoint import pathways as ocp_pathways
from orbax.checkpoint import v1 as ocp

# Where Orbax resolves the array handler a checkpointer saves and restores `jax.Array` leaves with.
_GET_ARRAY_HANDLER = "orbax.checkpoint.experimental.v1._src.serialization.registration.get_array_handler"


class DummyNNXModel(nnx.Module):
  """Minimal parameter-only NNX model for engine unit tests."""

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
class DummyPayload:
  token_ids: Any = dataclasses.field(default_factory=lambda: jnp.ones((2, 2)))
  token_mask: Any = dataclasses.field(default_factory=lambda: jnp.ones((2, 2)))
  pad_id: int = struct.field(pytree_node=False, default=0)
  temperature: float = struct.field(pytree_node=False, default=1.0)
  metadata: dict[str, Any] = struct.field(pytree_node=False, default_factory=dict)


def _nested_tuples(value):
  """A logical axis rule set with every list turned into a tuple, so two spellings of it compare equal."""
  return tuple(_nested_tuples(v) for v in value) if isinstance(value, (list, tuple)) else value


class BaseTrainingEngineTest(parameterized.TestCase):
  """Core unit tests for `BaseTrainingEngine`."""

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
      base_engine.BaseTrainingEngine(invalid_config)  # pytype: disable=wrong-arg-types

  def test_raises_value_error_for_missing_model_name(self):
    with self.assertRaises(ValueError):
      self.setup_config(model_name="")

  def test_raises_value_error_when_model_builder_returns_no_mesh(self):
    self.mock_from_pretrained.return_value = (DummyNNXModel(), None)
    with self.assertRaisesRegex(ValueError, r"Model builder must provide or derive a device mesh\."):
      base_engine.BaseTrainingEngine(self.mock_config)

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
    t = base_engine.BaseTrainingEngine(self.mock_config)

    def loss_fn(model, *_args, **_kwargs):
      # Mutating a non-`Param` makes `new_rest` differ from the cached `rest`; scaling the
      # loss by it turns a stale publish into a wrong gradient, not just a wrong counter.
      model.calls.value = model.calls.value + 1.0
      return (
          engine_types.WeightedMetric(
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

    _ = base_engine.BaseTrainingEngine(mock_config)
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

    _ = base_engine.BaseTrainingEngine(mock_config)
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

    _ = base_engine.BaseTrainingEngine(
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

    _ = base_engine.BaseTrainingEngine(mock_config)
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

    t = base_engine.BaseTrainingEngine(mock_config)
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

    t = base_engine.BaseTrainingEngine(mock_config)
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
    t = base_engine.BaseTrainingEngine(self.setup_config(enable_checkpointing=True))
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

  def test_async_save_is_waited_for_before_the_next_one(self):
    t = base_engine.BaseTrainingEngine(self.setup_config(enable_checkpointing=True, async_checkpointing=True))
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
    t = base_engine.BaseTrainingEngine(self.setup_config(enable_checkpointing=True, async_checkpointing=False))
    mock_orbax_mgr = self._mock_orbax_manager(t)

    self.assertTrue(
        t._checkpoint_manager.save_checkpoint(step=1, checkpoint_state=checkpointing.CheckpointState(t.model))
    )

    mock_orbax_mgr.save_checkpointables_async.assert_not_called()
    self.assertIsNone(t._checkpoint_manager._in_flight_step)
    self.assertEmpty(t._checkpoint_manager._in_flight_non_param_refs)

  def test_async_save_pins_non_param_refs_until_on_complete(self):
    model = _DropoutStatefulNNXModel(seed=7)
    t = base_engine.BaseTrainingEngine(self.setup_config(enable_checkpointing=True, async_checkpointing=True))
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
    t = base_engine.BaseTrainingEngine(self.setup_config(enable_checkpointing=True, async_checkpointing=True))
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
    t = base_engine.BaseTrainingEngine(self.setup_config(enable_checkpointing=True, async_checkpointing=True))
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
      return engine_types.WeightedMetric(unreduced_sum=jnp.sum(dropped**2), denominator=jnp.array(1.0)), {}

    # Uninterrupted run: step 1 -> async save at step 1 -> step 2 immediately.
    self.mock_from_pretrained.return_value = (_DropoutStatefulNNXModel(seed=5), dummy_mesh)
    cfg_a = self.setup_config(
        enable_checkpointing=True,
        async_checkpointing=True,
        checkpoint_dir=ckpt_dir,
        save_checkpoint_on_completion=False,
    )
    engine_a = base_engine.BaseTrainingEngine(cfg_a)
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
    engine_b = base_engine.BaseTrainingEngine(cfg_b)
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

    t = base_engine.BaseTrainingEngine(mock_config)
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
    t = base_engine.BaseTrainingEngine(self.setup_config(enable_checkpointing=True))
    t.with_loss_fn(
        lambda *args, **kwargs: (
            engine_types.WeightedMetric(unreduced_sum=jnp.array(0.5), denominator=jnp.array(1.0)),
            {},
        )
    )
    mock_orbax_mgr = self._mock_orbax_manager(t)

    payload = DummyPayload(token_ids=jnp.ones((2, 2)), token_mask=jnp.ones((2, 2)))
    t.compile(payload)
    t.fwd_bwd(payload)
    t.update()

    mock_orbax_mgr.save_checkpointables.assert_not_called()

  def test_save_checkpoint_mid_step_raises(self):
    """Checkpoints are taken between optimizer steps only, whether or not checkpointing is enabled."""
    for enable_checkpointing in (True, False):
      with self.subTest(enable_checkpointing=enable_checkpointing):
        t = base_engine.BaseTrainingEngine(self.setup_config(enable_checkpointing=enable_checkpointing))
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
    t = base_engine.BaseTrainingEngine(self.setup_config(enable_checkpointing=True))
    mock_orbax_mgr = self._mock_orbax_manager(t, latest_step=3)
    t.train_step = 4
    t._micro_step_count = 0

    t.close()

    (step, _), call_kwargs = mock_orbax_mgr.save_checkpointables.call_args
    self.assertEqual(step, 4)
    self.assertTrue(call_kwargs["force"])
    self.assertEqual(call_kwargs["custom_metadata"], {"additional_metadata": {"step": 4}})

  def test_close_writes_final_checkpoint_when_step_not_divisible_by_period(self):
    t = base_engine.BaseTrainingEngine(self.setup_config(enable_checkpointing=True, checkpoint_period=10))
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
    t = base_engine.BaseTrainingEngine(self.setup_config(enable_checkpointing=True))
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
    t = base_engine.BaseTrainingEngine(self.setup_config(enable_checkpointing=True, save_checkpoint_on_completion=False))
    mock_orbax_mgr = self._mock_orbax_manager(t, latest_step=3)
    t.train_step = 4
    t._micro_step_count = 0

    t.close()

    mock_orbax_mgr.save_checkpointables.assert_not_called()
    mock_orbax_mgr.close.assert_called_once()

  def test_restore_checkpoint_no_checkpoint_returns_defaults(self):
    mock_config = self.setup_config(enable_checkpointing=True)

    t = base_engine.BaseTrainingEngine(mock_config)
    _ = self._mock_orbax_manager(t)

    restored_metadata = t.restore_checkpoint()
    self.assertIsNone(restored_metadata)

  def test_restore_checkpoint_restores_ckpt_metadata(self):
    mock_config = self.setup_config(enable_checkpointing=True)
    t = base_engine.BaseTrainingEngine(mock_config)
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

  def test_save_restore_metadata_is_a_black_box(self):
    """Falsy orchestrator metadata (`{}`, `0`) round-trips as given instead of becoming None."""
    for metadata in ({}, 0, {"step": 3, "nested": {"k": [1, 2]}}):
      t = base_engine.BaseTrainingEngine(self.setup_config(enable_checkpointing=True))
      mock_orbax_mgr = self._mock_orbax_manager(t)
      t.save_checkpoint(metadata=metadata, step=3)
      custom_metadata = mock_orbax_mgr.save_checkpointables.call_args.kwargs["custom_metadata"]
      self.assertIn("additional_metadata", custom_metadata)
      self.assertEqual(custom_metadata["additional_metadata"], metadata)

      t2 = base_engine.BaseTrainingEngine(self.setup_config(enable_checkpointing=True))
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
    t = base_engine.BaseTrainingEngine(self.setup_config(enable_checkpointing=True))
    mock_orbax_mgr = self._mock_orbax_manager(t)
    t.save_checkpoint(metadata=None, step=3)
    custom_metadata = mock_orbax_mgr.save_checkpointables.call_args.kwargs["custom_metadata"]
    self.assertNotIn("additional_metadata", custom_metadata)

    t2 = base_engine.BaseTrainingEngine(self.setup_config(enable_checkpointing=True))
    mock_orbax_mgr2 = self._mock_orbax_manager(t2, latest_step=3)
    self._mock_saved_checkpoint(mock_orbax_mgr2, custom_metadata=custom_metadata)
    mock_orbax_mgr2.load_checkpointables.return_value = {
        "model_params": nnx.state(t2.model),
        "optimizer_state": nnx.state(t2.optimizer, nnx.optimizer.OptState),
    }
    self.assertEqual(t2.restore_checkpoint(step=3), {"step": 3})

  def test_checkpoint_manager_does_not_mutate_caller_metadata(self):
    t = base_engine.BaseTrainingEngine(self.setup_config(enable_checkpointing=True))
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
    t = base_engine.BaseTrainingEngine(self.setup_config(enable_checkpointing=True))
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
    t = base_engine.BaseTrainingEngine(self.setup_config(enable_checkpointing=True))
    mock_orbax_mgr = self._mock_orbax_manager(t)
    calls = []
    mock_orbax_mgr.wait.side_effect = lambda: calls.append("wait")
    mock_orbax_mgr.close.side_effect = lambda: calls.append("close")

    t._checkpoint_manager.close()

    self.assertEqual(calls, ["wait", "close"])

  def test_checkpoint_manager_close_closes_even_when_the_in_flight_save_failed(self):
    t = base_engine.BaseTrainingEngine(self.setup_config(enable_checkpointing=True))
    mock_orbax_mgr = self._mock_orbax_manager(t)
    mock_orbax_mgr.wait.side_effect = TimeoutError("Background save timed out.")

    with self.assertRaises(TimeoutError):
      t._checkpoint_manager.close()
    mock_orbax_mgr.close.assert_called_once()

  def test_restore_checkpoint_raises_when_an_existing_checkpoint_fails_to_restore(
      self,
  ):
    """A checkpoint that exists but cannot be read must not look like a fresh start."""
    t = base_engine.BaseTrainingEngine(self.setup_config(enable_checkpointing=True))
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
    t = base_engine.BaseTrainingEngine(self.setup_config(enable_checkpointing=True))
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
    t = base_engine.BaseTrainingEngine(self.mock_config)  # Checkpointing disabled.
    self.assertIsNone(t.restore_checkpoint())

    t = base_engine.BaseTrainingEngine(self.setup_config(enable_checkpointing=True))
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
    t = base_engine.BaseTrainingEngine(self.setup_config(enable_checkpointing=True))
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
          engine_types.WeightedMetric(unreduced_sum=jnp.array(4.0), denominator=jnp.array(2.0)),
          {},
      )

    cfg = self.setup_config(enable_checkpointing=True)
    payload = DummyPayload(token_ids=jnp.ones((2, 2)), token_mask=jnp.ones((2, 2)))
    t = base_engine.BaseTrainingEngine(cfg)
    t.with_loss_fn(loss_fn)
    t.fwd_bwd(payload)
    t.update()
    saved_params = jax.tree.map(np.asarray, nnx.state(t.model, nnx.Param))
    t.save_checkpoint(metadata={})
    t._checkpoint_manager.wait_until_finished()

    t2 = base_engine.BaseTrainingEngine(cfg)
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
    t3 = base_engine.BaseTrainingEngine(cfg)
    self.assertEqual(t3.restore_checkpoint(), {"step": 2})

  def test_restores_a_checkpoint_written_with_the_orbax_v0_checkpoint_manager(self):
    """Checkpoints written before the move to `training.Checkpointer` still restore, metadata included."""

    def loss_fn(*args, **kwargs):
      del args, kwargs
      return (
          engine_types.WeightedMetric(unreduced_sum=jnp.array(4.0), denominator=jnp.array(2.0)),
          {},
      )

    cfg = self.setup_config(enable_checkpointing=True)
    payload = DummyPayload(token_ids=jnp.ones((2, 2)), token_mask=jnp.ones((2, 2)))
    t = base_engine.BaseTrainingEngine(cfg)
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

    t2 = base_engine.BaseTrainingEngine(cfg)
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
    t = base_engine.BaseTrainingEngine(cfg)
    self.assertTrue(
        t._checkpoint_manager.save_checkpoint(step=2, checkpoint_state=checkpointing.CheckpointState(t.model))
    )
    t._checkpoint_manager.wait_until_finished()

    t2 = base_engine.BaseTrainingEngine(cfg)
    with self.assertRaisesRegex(checkpointing.CheckpointRestoreError, "no optimizer state"):
      t2.restore_checkpoint()
    t2.close()

  def test_first_save_of_a_run_is_kept_off_the_checkpoint_period(self):
    """With no checkpoint yet, the first save is written even off the period; later ones follow it."""
    cfg = self.setup_config(enable_checkpointing=True, checkpoint_period=100)
    t = base_engine.BaseTrainingEngine(cfg)
    state = checkpointing.CheckpointState(t.model, t.optimizer)

    self.assertTrue(t._checkpoint_manager.save_checkpoint(step=3, checkpoint_state=state))
    self.assertFalse(t._checkpoint_manager.save_checkpoint(step=4, checkpoint_state=state))
    self.assertTrue(t._checkpoint_manager.save_checkpoint(step=100, checkpoint_state=state))
    t._checkpoint_manager.wait_until_finished()
    self.assertEqual([c.step for c in t._checkpoint_manager._checkpoint_manager.checkpoints], [3, 100])
    t._checkpoint_manager.close()

  def test_strip_metadata(self):
    """`strip_metadata` clears dataclass `metadata` fields and leaves plain dicts untouched."""
    plain_batch = {"inputs": np.zeros((2, 4), dtype=np.int32)}
    self.assertIs(engine_kernels.strip_metadata(plain_batch), plain_batch)
    self.assertEqual(engine_kernels.strip_metadata(DummyPayload(metadata={"tag": object()})).metadata, {})

  def test_sown_intermediates_do_not_widen_cached_model_rest(self):
    """Ephemeral `sow(nnx.Intermediate, ...)` outputs are stripped so cached pure state stays valid."""
    mesh = jax.sharding.Mesh(
        maxtext_utils.create_device_mesh(self.mock_config),
        self.mock_config.mesh_axes,
    )
    self.mock_from_pretrained.return_value = (DummyStatefulNNXModel(), mesh)
    t = base_engine.BaseTrainingEngine(self.mock_config)

    def loss_fn(model, *_args, **_kwargs):
      model.sow(nnx.Intermediate, "probe", jnp.array(1.0))
      model.calls.value = model.calls.value + 1.0
      return (
          engine_types.WeightedMetric(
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
          engine_types.WeightedMetric(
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
    t_fwd = base_engine.BaseTrainingEngine(self.mock_config)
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
    t_eval = base_engine.BaseTrainingEngine(self.mock_config)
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

  def test_compile_xla_flags_forwarded_on_lazy_fwd_bwd_and_eval(self):
    """`config.compile_xla_flags` reaches `.compile()` for both lazy `eval_step` and `fwd_bwd`."""
    cfg = self.setup_config(compile_xla_flags="--xla_cpu_enable_fast_math=False")
    t = base_engine.BaseTrainingEngine(cfg)

    def _loss_fn(model, *_args, **_kwargs):
      return engine_types.WeightedMetric(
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
    t = base_engine.BaseTrainingEngine(self.mock_config)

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
      return engine_types.WeightedMetric(
          unreduced_sum=jnp.sum(model.weights.value) + model.calls.value,
          denominator=jnp.array(1.0),
      )

    t.with_loss_fn(_loss_fn)
    t.eval_step(DummyPayload())
    self.assertIsInstance(t.model.weights.value.sharding, jax.sharding.NamedSharding)
    self.assertIsInstance(t.model.calls.value.sharding, jax.sharding.NamedSharding)

  def test_decoupled_training_engine_modules_import_without_tunix(self):
    """Decoupled helper, base/pretrain engine, and non-GRPO XAOT modules import cleanly without Tunix/vLLM/Raiden."""
    pkg = engine_types.__package__
    script = """
import importlib
import json
import sys
from importlib.abc import MetaPathFinder

sys.path[:] = json.loads(sys.argv[1])
pkg = sys.argv[2]
blocked_segments = ["tunix", "vllm", "tpu_raiden", "tpu_sync", "maxtext_utils"]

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

blocked_segments[:] = ["tunix", "vllm", "tpu_raiden", "tpu_sync", "rl_engine", "rl_engine_compile"]
for mod in (
    "base_engine",
    "pretrain_engine",
    "base_engine_compile",
    "maxtext_engine_compile",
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
    from maxtext.trainers.pre_train import train as maxtext_train  # pylint: disable=g-import-not-at-top,import-outside-toplevel

    engine = base_engine.BaseTrainingEngine(self.mock_config)
    batch = {"inputs": jnp.ones((2, 2)), "targets": jnp.ones((2, 2))}

    # Without with_loss_fn(), BaseTrainingEngine defaults lazily to MaxText's pre-train loss.
    self.assertIs(engine._default_loss_fn(), maxtext_train.loss_fn)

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
    engine.close()

  def test_base_training_engine_standalone_execution_and_checkpointing(self):
    """BaseTrainingEngine executes steps, eval, fwd_only, checkpointing, and close standalone."""

    def _loss_fn(model, config, data, dropout_rng, params, is_train=True):
      del config, dropout_rng, params, is_train
      return (
          engine_types.WeightedMetric(
              unreduced_sum=jnp.sum(model.weights[...] * data["inputs"]),
              denominator=jnp.array(2.0),
          ),
          {"aux_val": jnp.array(1.0)},
      )

    engine = base_engine.BaseTrainingEngine(self.mock_config)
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
    with mock.patch.object(checkpointing, "CheckpointManager", return_value=None):
      unconfigured = base_engine.BaseTrainingEngine(ckpt_cfg)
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
    with mock.patch.object(checkpointing, "CheckpointManager", return_value=mock_mgr):
      ckpt_engine = base_engine.BaseTrainingEngine(ckpt_cfg)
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
    t = base_engine.BaseTrainingEngine(self.mock_config)
    t.with_loss_fn(lambda *args, **kwargs: "not a loss")
    with self.assertRaisesRegex(TypeError, "Unsupported return type.*str"):
      t.fwd_bwd(DummyPayload())

    # A 2-tuple is recognised in shape but not constructible into a WeightedMetric.
    t2 = base_engine.BaseTrainingEngine(self.mock_config)
    t2.with_loss_fn(lambda *args, **kwargs: (jnp.array(1.0), {"unrelated": jnp.array(2.0)}))
    with self.assertRaisesRegex(TypeError, "Cannot construct WeightedMetric"):
      t2.fwd_bwd(DummyPayload())

  def test_default_loss_fn_records_aux_without_with_loss_fn(self):
    """An engine that never calls `with_loss_fn` still records the built-in loss's aux.

    The default `maxtext_train.loss_fn` returns `(loss, aux)`, and the parity harness
    relies on those aux metrics. If `_has_aux` defaulted to `with_loss_fn`'s own default
    of False, they would vanish silently.
    """
    t = base_engine.BaseTrainingEngine(self.mock_config)
    self.assertTrue(t._has_aux)

  def _weighted_loss_fn(self, model, *_args, **_kwargs):
    """Loss whose gradient wrt the dummy model's weights is exactly [2.0, 2.0].

    `unreduced_sum` is 8 * sum(w) = 24.0 over a denominator of 4.0, so the reported loss
    is 6.0 and each gradient element is 8.0 * compute_scale() = 2.0.
    """
    return engine_types.WeightedMetric(unreduced_sum=jnp.sum(model.weights[...]) * 8.0, denominator=jnp.array(4.0))

  def test_enable_lora_is_rejected_instead_of_silently_full_finetuning(self):
    """This engine has no LoRA path, so the flag must fail loudly."""
    self.assertFalse(self.mock_config.lora.enable_lora, "the default config must not enable LoRA")
    base_engine.BaseTrainingEngine(self.mock_config)
    self.mock_from_pretrained.assert_called_once()
    self.mock_from_pretrained.reset_mock()

    lora_config = self.setup_config(lora={"enable_lora": True, "lora_rank": 8, "lora_alpha": 16.0})
    with self.assertRaisesRegex(NotImplementedError, "does not support LoRA"):
      base_engine.BaseTrainingEngine(lora_config)
    self.mock_from_pretrained.assert_not_called()

  def test_grads_accumulate_in_grad_dtype(self):
    """Micro-batch gradients are accumulated in `grad_dtype`."""
    cfg = self.setup_config(gradient_clipping_threshold=0.0, grad_dtype="bfloat16")
    third = np.float32(1.0) / np.float32(3.0)
    num_micro_batches = 4
    expected_sum = jnp.zeros((), jnp.bfloat16)
    for _ in range(num_micro_batches):
      expected_sum = expected_sum + jnp.asarray(third).astype(jnp.bfloat16)
    self.mock_from_pretrained.return_value = (DummyNNXModel(), self.mock_from_pretrained.return_value[1])
    t = base_engine.BaseTrainingEngine(cfg)
    t.with_loss_fn(
        lambda model, *_a, **_k: engine_types.WeightedMetric(
            unreduced_sum=jnp.sum(model.weights[...]) * third, denominator=jnp.array(1.0)
        )
    )
    t.compile(DummyPayload())
    for _ in range(num_micro_batches):
      t.fwd_bwd(DummyPayload())

    for leaf in jax.tree.leaves(t._accumulated_grads):  # pylint: disable=protected-access
      self.assertEqual(leaf.dtype, jnp.bfloat16)
      np.testing.assert_array_equal(np.asarray(leaf, np.float32), np.full(leaf.shape, float(expected_sum)))

  def test_bf16_weights_accumulate_in_float32(self):
    """Accumulates micro-batch gradients in `grad_dtype` (float32) even when parameters are bfloat16."""
    cfg = self.setup_config(gradient_clipping_threshold=0.0, grad_dtype="float32")
    model = DummyNNXModel()
    model.weights = nnx.Param(jnp.array([1.0, 2.0], jnp.bfloat16))
    self.mock_from_pretrained.return_value = (model, self.mock_from_pretrained.return_value[1])
    t = base_engine.BaseTrainingEngine(cfg)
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
    t = base_engine.BaseTrainingEngine(self.mock_config)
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
    t = base_engine.BaseTrainingEngine(cfg)
    t.with_loss_fn(
        lambda model, *_a, **_k: engine_types.WeightedMetric(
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

  def test_model_and_state_setters_drop_the_compiled_gradient_masks(self):
    """The cast and freeze masks belong to the parameter tree of the last compile; a setter replaces that tree."""
    mask_cfg = self.setup_config(trainable_parameters_mask=["^(?!weights).*"], cast_grads_after_all_reduce=True)
    for setter in ("model", "state"):
      with self.subTest(setter=setter):
        self.mock_from_pretrained.return_value = (DummyNNXModel(), self.mock_from_pretrained.return_value[1])
        t = base_engine.BaseTrainingEngine(mask_cfg)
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
    t = base_engine.BaseTrainingEngine(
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
    t = base_engine.BaseTrainingEngine(self.mock_config)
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
    t = base_engine.BaseTrainingEngine(self.mock_config)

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
    t = base_engine.BaseTrainingEngine(self.mock_config)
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
    t = base_engine.BaseTrainingEngine(self.mock_config)
    t.with_loss_fn(
        lambda *args, **kwargs: (
            engine_types.WeightedMetric(unreduced_sum=jnp.array(0.5), denominator=jnp.array(1.0)),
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
    class ScoringPayload:
      token_ids: Any
      prompt: Any
      mask: Any
      scale: Any
      pad_id: int = struct.field(pytree_node=False, default=0)
      metadata: dict[str, Any] = struct.field(pytree_node=False, default_factory=dict)

    t = base_engine.BaseTrainingEngine(self.mock_config)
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
    t = base_engine.BaseTrainingEngine(self.mock_config)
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
    t = base_engine.BaseTrainingEngine(self.mock_config)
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
    t = base_engine.BaseTrainingEngine(self.mock_config)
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
      t = base_engine.BaseTrainingEngine(cfg)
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

  def test_state_setter_syncs_model_and_optimizer_and_resets_compiled_state(self):
    """Assigning `engine.state = ...` updates `engine.model` and `engine.optimizer` and resets compilation."""
    t = base_engine.BaseTrainingEngine(self.mock_config)
    t.with_loss_fn(
        lambda m, *a, **k: (
            engine_types.WeightedMetric(unreduced_sum=jnp.sum(m.weights[...]), denominator=jnp.array(1.0)),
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
        t = base_engine.BaseTrainingEngine(self.mock_config)
        t.with_loss_fn(
            lambda m, *a, **k: (
                engine_types.WeightedMetric(unreduced_sum=jnp.sum(m.weights[...]), denominator=jnp.array(1.0)),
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
    t = base_engine.BaseTrainingEngine(self.mock_config)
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
      t = base_engine.BaseTrainingEngine(cfg)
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
      t = base_engine.BaseTrainingEngine(cfg)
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
      t = base_engine.BaseTrainingEngine(cfg)
    t.with_loss_fn(
        lambda model, *_a, **_k: engine_types.WeightedMetric(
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
      base_engine.BaseTrainingEngine(self.setup_config(parameter_memory_host_offload=True))

  def test_differing_eval_rules_are_rejected(self):
    """`train.py` evaluates under `logical_axis_rules_for_eval`; the engine only has the training rules."""
    differing = self.setup_config(custom_mesh_and_rule_for_eval="pure-fsdp")
    self.assertNotEqual(
        _nested_tuples(differing.logical_axis_rules_for_eval), _nested_tuples(differing.logical_axis_rules)
    )
    with self.assertRaisesRegex(NotImplementedError, "pure-fsdp"):
      base_engine.BaseTrainingEngine(differing)
    self.mock_from_pretrained.assert_not_called()

    # Both of these are accepted: the default, where the eval rules are the training rules, and an
    # eval rule set named explicitly and equal to the training one. The latter reaches the engine
    # as lists while the training rules are tuples, so it must be compared by value.
    base_engine.BaseTrainingEngine(self.mock_config)
    same = self.setup_config(custom_mesh_and_rule="pure-fsdp", custom_mesh_and_rule_for_eval="pure-fsdp")
    base_engine.BaseTrainingEngine(same)
    same.get_keys()["logical_axis_rules_for_eval"] = [
        [k, list(v) if isinstance(v, tuple) else v] for k, v in same.logical_axis_rules
    ]
    self.assertNotEqual(same.logical_axis_rules_for_eval, same.logical_axis_rules)
    base_engine.BaseTrainingEngine(same)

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
    base_engine.BaseTrainingEngine(self.mock_config, mesh=mesh)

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
      base_engine.BaseTrainingEngine(self.mock_config, mesh=mesh)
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
      return engine_types.WeightedMetric(unreduced_sum=jnp.sum(model.weights[...]), denominator=jnp.array(1.0))

    deferred = base_engine.BaseTrainingEngine(self.mock_config)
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


if __name__ == "__main__":
  absltest.main()
