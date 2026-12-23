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

"""Unit tests for the Orbax v1 Context / policy builders."""

import datetime
import unittest

from absl.testing import absltest
from maxtext.common import checkpoint_context
from orbax.checkpoint import pathways as ocp_pathways
from orbax.checkpoint import v1 as ocp_v1


_GB = 10**9  # v0 PyTreeCheckpointHandler used decimal GB for *_concurrent_gb


class TestSaveDecisionPolicy(unittest.TestCase):
  """build_save_decision_policy mirrors the v0 manager's selection logic."""

  def test_fixed_interval_by_default(self):
    policies = ocp_v1.training.save_decision_policies
    policy = checkpoint_context.build_save_decision_policy(save_interval_steps=7)
    self.assertIsInstance(policy, policies.FixedIntervalPolicy)

  def test_continuous(self):
    policies = ocp_v1.training.save_decision_policies
    policy = checkpoint_context.build_save_decision_policy(save_interval_steps=7, enable_continuous_checkpointing=True)
    self.assertIsInstance(policy, policies.ContinuousCheckpointingPolicy)

  def test_continuous_without_interval(self):
    policies = ocp_v1.training.save_decision_policies
    policy = checkpoint_context.build_save_decision_policy(enable_continuous_checkpointing=True)
    self.assertIsInstance(policy, policies.ContinuousCheckpointingPolicy)

  def test_autocheckpoint_is_any_of_preemption_or_interval(self):
    policies = ocp_v1.training.save_decision_policies
    policy = checkpoint_context.build_save_decision_policy(save_interval_steps=7, enable_autocheckpoint=True)
    self.assertIsInstance(policy, policies.AnySavePolicy)
    self.assertEqual(
        [type(p) for p in policy.policies],
        [policies.FixedIntervalPolicy, policies.PreemptionCheckpointingPolicy],
    )

  def test_autocheckpoint_without_interval(self):
    policies = ocp_v1.training.save_decision_policies
    policy = checkpoint_context.build_save_decision_policy(enable_autocheckpoint=True)
    self.assertIsInstance(policy, policies.PreemptionCheckpointingPolicy)

  def test_save_checkpoint_on_start_appends_initial_save_policy(self):
    policies = ocp_v1.training.save_decision_policies
    interval_only = checkpoint_context.build_save_decision_policy(save_interval_steps=7, save_checkpoint_on_start=True)
    self.assertIsInstance(interval_only, policies.AnySavePolicy)
    self.assertEqual(
        [type(p) for p in interval_only.policies],
        [policies.FixedIntervalPolicy, policies.InitialSavePolicy],
    )
    self.assertEqual(interval_only.policies[0].interval, 7)

    with_auto = checkpoint_context.build_save_decision_policy(
        save_interval_steps=7, enable_autocheckpoint=True, save_checkpoint_on_start=True
    )
    self.assertIsInstance(with_auto, policies.AnySavePolicy)
    self.assertEqual(
        [type(p) for p in with_auto.policies],
        [policies.FixedIntervalPolicy, policies.PreemptionCheckpointingPolicy, policies.InitialSavePolicy],
    )

    auto_only = checkpoint_context.build_save_decision_policy(enable_autocheckpoint=True, save_checkpoint_on_start=True)
    self.assertIsInstance(auto_only, policies.AnySavePolicy)
    self.assertEqual(
        [type(p) for p in auto_only.policies],
        [policies.PreemptionCheckpointingPolicy, policies.InitialSavePolicy],
    )

  def test_continuous_takes_precedence_over_autocheckpoint(self):
    policies = ocp_v1.training.save_decision_policies
    policy = checkpoint_context.build_save_decision_policy(
        save_interval_steps=7,
        enable_continuous_checkpointing=True,
        enable_autocheckpoint=True,
        save_checkpoint_on_start=True,
    )
    self.assertIsInstance(policy, policies.ContinuousCheckpointingPolicy)

  def test_missing_interval_raises_value_error(self):
    with self.assertRaises(ValueError):
      checkpoint_context.build_save_decision_policy()
    with self.assertRaises(ValueError):
      checkpoint_context.build_save_decision_policy(save_checkpoint_on_start=True)


class TestPreservationPolicy(unittest.TestCase):
  """build_preservation_policy keeps the latest N checkpoints, or every one for None."""

  def test_latest_n(self):
    policy = checkpoint_context.build_preservation_policy(max_to_keep=5)
    self.assertIsInstance(policy, ocp_v1.training.preservation_policies.LatestN)
    self.assertEqual(policy.n, 5)

  def test_none_keeps_every_checkpoint(self):
    policy = checkpoint_context.build_preservation_policy(max_to_keep=None)
    self.assertIsInstance(policy, ocp_v1.training.preservation_policies.LatestN)
    self.assertIsNone(policy.n)


class TestBuildContext(unittest.TestCase):
  """build_context maps flat flags onto the right Context fields."""

  def test_storage_format_and_file_size(self):
    ctx = checkpoint_context.build_context(use_ocdbt=False, use_zarr3=False, ocdbt_target_data_file_size_bytes=2048)
    self.assertFalse(ctx.array.saving.use_ocdbt)
    self.assertFalse(ctx.array.saving.use_zarr3)
    self.assertEqual(ctx.array.saving.ocdbt_target_data_file_size, 2048)
    self.assertEqual(ctx.array.saving.storage_options.chunk_byte_size, 2048)

  def test_concurrent_gb_to_bytes_both_directions(self):
    ctx = checkpoint_context.build_context(checkpoint_storage_concurrent_gb=96)
    self.assertEqual(ctx.memory.write_concurrent_bytes, 96 * _GB)
    self.assertEqual(ctx.memory.read_concurrent_bytes, 96 * _GB)

  def test_continuous_sets_async_timeout(self):
    ctx = checkpoint_context.build_context(enable_continuous_checkpointing=True)
    self.assertEqual(
        ctx.asynchronous.timeout_secs,
        int(datetime.timedelta(minutes=60).total_seconds()),
    )

  def test_explicit_async_checkpointing_timeout_secs(self):
    ctx = checkpoint_context.build_context(async_checkpointing_timeout_secs=2400)
    self.assertEqual(ctx.asynchronous.timeout_secs, 2400)

  def test_continuous_with_explicit_override_uses_override(self):
    ctx = checkpoint_context.build_context(
        enable_continuous_checkpointing=True,
        async_checkpointing_timeout_secs=600,
    )
    self.assertEqual(ctx.asynchronous.timeout_secs, 600)

  def test_todelete_full_path(self):
    ctx = checkpoint_context.build_context(todelete_full_path="trash")
    self.assertEqual(ctx.deletion.gcs_deletion_options.todelete_full_path, "trash")

  def test_todelete_subdir_unsupported(self):
    with self.assertRaisesRegex(ValueError, "todelete_subdir"):
      checkpoint_context.build_context(todelete_subdir="old")

  def test_single_replica_restore_enables_load_and_broadcast(self):
    ctx = checkpoint_context.build_context(enable_single_replica_ckpt_restoring=True, replica_axis_index=1)
    self.assertTrue(ctx.array.loading.use_load_and_broadcast)
    self.assertEqual(ctx.array.loading.load_and_broadcast_options.replica_axis_index, 1)
    self.assertEqual(
        ctx.array.loading.load_and_broadcast_options.broadcast_memory_limit_bytes,
        1024 * 1024 * 1000,
    )

  def test_single_replica_off_by_default(self):
    ctx = checkpoint_context.build_context()
    self.assertFalse(ctx.array.loading.use_load_and_broadcast)

  def test_colocated_python_sets_pathways_impl(self):
    ctx = checkpoint_context.build_context(colocated_python_checkpointing=True)
    self.assertEqual(ctx.pathways.checkpointing_impl, ocp_pathways.CheckpointingImpl.COLOCATED_PYTHON)

  def test_pathways_persistence_sets_pathways_impl(self):
    ctx = checkpoint_context.build_context(enable_pathways_persistence=True)
    self.assertEqual(ctx.pathways.checkpointing_impl, ocp_pathways.CheckpointingImpl.PERSISTENCE)

  def test_colocated_python_takes_precedence_over_pathways_persistence(self):
    ctx = checkpoint_context.build_context(colocated_python_checkpointing=True, enable_pathways_persistence=True)
    self.assertEqual(ctx.pathways.checkpointing_impl, ocp_pathways.CheckpointingImpl.COLOCATED_PYTHON)

  def test_device_host_concurrent_gb_to_transfer_bytes(self):
    ctx = checkpoint_context.build_context(checkpoint_storage_device_host_concurrent_gb=16)
    self.assertEqual(ctx.memory.transfer_concurrent_bytes, 16 * _GB)

  def test_only_colocated_python_with_a_transfer_budget_deprioritizes_transfers(self):
    default_callback = ocp_v1.Context().memory.serialization_status_callback
    for kwargs in (
        {"checkpoint_storage_device_host_concurrent_gb": 16},
        {"colocated_python_checkpointing": True},
        {"enable_pathways_persistence": True, "checkpoint_storage_device_host_concurrent_gb": 16},
    ):
      with self.subTest(kwargs=kwargs):
        ctx = checkpoint_context.build_context(**kwargs)
        self.assertIs(ctx.memory.serialization_status_callback, default_callback)

    ctx = checkpoint_context.build_context(
        colocated_python_checkpointing=True,
        checkpoint_storage_device_host_concurrent_gb=16,
    )
    self.assertEqual(ctx.memory.transfer_concurrent_bytes, 16 * _GB)
    self.assertEqual(
        ctx.memory.serialization_status_callback.key_priority(("model_params", "layer_0")).name,
        "ASYNCHRONOUS_DEPRIORITIZED",
    )

  def test_checkpoint_layout(self):
    ctx = checkpoint_context.build_context(checkpoint_layout=ocp_v1.options.CheckpointLayout.SAFETENSORS)
    self.assertEqual(ctx.checkpoint_layout, ocp_v1.options.CheckpointLayout.SAFETENSORS)

  def test_defaults_leave_ocdbt_zarr3_on(self):
    ctx = checkpoint_context.build_context()
    self.assertTrue(ctx.array.saving.use_ocdbt)
    self.assertTrue(ctx.array.saving.use_zarr3)

  def test_new_options_default_to_the_unchanged_context(self):
    """The device-to-host budget and Pathways persistence options leave the default Context as it was."""
    ctx = checkpoint_context.build_context()
    self.assertEqual(ctx.memory.transfer_concurrent_bytes, ocp_v1.Context().memory.transfer_concurrent_bytes)
    self.assertEqual(ctx.pathways.checkpointing_impl, ocp_pathways.CheckpointingImpl.NO_DISPATCHER)


if __name__ == "__main__":
  absltest.main()
