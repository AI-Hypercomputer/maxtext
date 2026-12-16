# Copyright 2023-2026 Google LLC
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

"""Unit tests for the threaded DiLoCo syncer placement config keys."""

from absl.testing import absltest
from absl.testing import parameterized
import jax

from maxtext.configs import pyconfig
from tests.utils.test_helpers import get_test_config_path

_THREADED = {
    "enable_diloco": True,
    "enable_streaming_diloco": True,
    "enable_threaded_diloco": True,
    "ici_diloco_parallelism": 2,
    "num_diloco_fragments": 3,
    "diloco_sync_period": 3,
    "enable_checkpointing": False,
}


def _config(**overrides):
  return pyconfig.initialize([None, get_test_config_path()], skip_jax_distributed_system=True, **overrides)


def _learner_axes():
  return [axis for axis in _config().mesh_axes if axis != "diloco"]


def _ones(**sizes):
  """A syncer mesh shape over the learner mesh axes: `sizes` on the named axes, 1 elsewhere."""
  return [sizes.get(axis, 1) for axis in _learner_axes()]


class SyncerConfigTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    if jax.device_count() != 4:
      self.skipTest("Counts devices as on CI (XLA_FLAGS=--xla_force_host_platform_device_count=4).")

  def test_defaults_keep_the_colocated_syncer_on_every_device(self):
    config = _config(**_THREADED)
    self.assertEqual(
        (config.diloco_syncer_device_type, config.diloco_syncer_slice_indices, config.diloco_syncer_mesh_shape),
        ("colocated_cpu", [], []),
    )
    self.assertEqual((config.num_target_devices, config.num_slices), (4, 1))
    self.assertTrue(config.threaded_diloco_replicate_outer_step)

  @parameterized.named_parameters(
      # On CPU, num_slices must count every slice of the "job": one learner slice plus the syncer's.
      ("one_cell_per_learner", [3, 2], {}, True, 3),
      ("shared_slice_of_two_devices", [2], {"fsdp": 2}, False, 2),
      ("slice_as_large_as_the_others", [2], None, False, 2),
  )
  def test_dedicated_tpu_slices_are_left_out_of_the_learners_devices(self, slices, mesh_sizes, replicate, num_slices):
    config = _config(
        **_THREADED,
        diloco_syncer_device_type="tpu",
        diloco_syncer_slice_indices=slices,
        diloco_syncer_mesh_shape=[] if mesh_sizes is None else _ones(**mesh_sizes),
        threaded_diloco_replicate_outer_step=replicate,
        num_slices=num_slices,
        per_device_batch_size=3,
    )
    # Two learner devices are left in every case; batch sizes count them only.
    self.assertEqual((config.num_slices, config.num_target_devices), (1, 2))
    self.assertEqual(config.global_batch_size_to_train_on, 3 * 2)

  def test_cpu_syncer_slices_are_not_among_the_jobs_devices(self):
    # Cloud Pathways CPU devices are not in jax.devices(), so they are not counted in the first place.
    config = _config(**_THREADED, diloco_syncer_device_type="cpu", diloco_syncer_slice_indices=[7, 8])
    self.assertEqual((config.num_slices, config.num_target_devices), (1, 4))

  @parameterized.named_parameters(
      ("colocated_with_slices", {"diloco_syncer_slice_indices": [1]}, r"must be empty with .*'colocated_cpu'"),
      ("colocated_with_shape", {"diloco_syncer_mesh_shape": [2]}, r"must be empty with .*'colocated_cpu'"),
      ("no_slices", {"diloco_syncer_device_type": "cpu"}, r"1 slice .* or num_diloco_replicas=2 .*; got \[\]"),
      (
          "neither_one_nor_k",
          {"diloco_syncer_device_type": "cpu", "diloco_syncer_slice_indices": [1, 2, 3]},
          r"num_diloco_replicas=2 \(one per learner\); got \[1, 2, 3\]",
      ),
      (
          "duplicate_slices",
          {"diloco_syncer_device_type": "cpu", "diloco_syncer_slice_indices": [4, 4]},
          r"has duplicates: \[4, 4\]",
      ),
      (
          "shared_slice_replicated",
          {"diloco_syncer_device_type": "cpu", "diloco_syncer_slice_indices": [4]},
          r"needs threaded_diloco_replicate_outer_step=False",
      ),
      (
          "cells_not_replicated",
          {
              "diloco_syncer_device_type": "cpu",
              "diloco_syncer_slice_indices": [4, 5],
              "threaded_diloco_replicate_outer_step": False,
          },
          r"needs threaded_diloco_replicate_outer_step=True",
      ),
      (
          "mesh_rank",
          {"diloco_syncer_device_type": "cpu", "diloco_syncer_slice_indices": [4, 5], "diloco_syncer_mesh_shape": [1, 2]},
          r"\[1, 2\] needs one size per learner mesh axis .*\['data', ",
      ),
      (
          "tpu_slices_leave_no_learner_slice",  # On CPU, num_slices must count the syncer slices.
          {"diloco_syncer_device_type": "tpu", "diloco_syncer_slice_indices": [2, 3], "diloco_syncer_mesh_shape": [1]},
          r"num_slices=1 slices and 4 devices leave none for the learners next to 2 dedicated syncer slices of 1",
      ),
      (
          "tpu_slices_of_unknown_size",
          {"diloco_syncer_device_type": "tpu", "diloco_syncer_slice_indices": [2, 3], "num_slices": 3},
          r"4 devices do not split into num_slices=3 equal slices; set diloco_syncer_mesh_shape",
      ),
      (
          "elastic",
          {
              "diloco_syncer_device_type": "cpu",
              "diloco_syncer_slice_indices": [4, 5],
              "elastic_enabled": True,
              "elastic_backup_kind": "checkpoint",
              "enable_single_controller": True,
          },
          r"'cpu' supports elastic_enabled=True only with per-learner elasticity .*would include the dedicated syncer",
      ),
      ("unknown_type", {"diloco_syncer_device_type": "gpu"}, r"colocated_cpu"),
      (
          "negative_slice",
          {"diloco_syncer_device_type": "cpu", "diloco_syncer_slice_indices": [-1]},
          r"greater than or equal to 0",
      ),
      (
          "zero_mesh_size",
          {"diloco_syncer_device_type": "cpu", "diloco_syncer_slice_indices": [0], "diloco_syncer_mesh_shape": [0]},
          r"greater than 0",
      ),
  )
  def test_rejects_invalid_syncer_keys(self, overrides, error):
    with self.assertRaisesRegex(ValueError, error):
      _config(**{**_THREADED, **overrides})

  def test_dedicated_syncer_allows_per_learner_elasticity(self):
    # Under minimum_ready each learner recovers on its own and builds its mesh from the devices given, so the dedicated
    # syncer slices stay out of the learners' mesh.
    config = _config(
        **_THREADED,
        diloco_syncer_device_type="cpu",
        diloco_syncer_slice_indices=[4, 5],
        elastic_enabled=True,
        elastic_backup_kind="checkpoint",
        enable_single_controller=True,
        diloco_policy="minimum_ready",
        diloco_endpoint_mode="pull",
    )
    self.assertTrue(config.elastic_enabled)
    self.assertEqual(config.diloco_syncer_slice_indices, [4, 5])

  def test_dedicated_syncer_requires_the_threaded_trainer(self):
    with self.assertRaisesRegex(ValueError, r"'tpu' requires enable_threaded_diloco=True"):
      _config(diloco_syncer_device_type="tpu", diloco_syncer_slice_indices=[1])


if __name__ == "__main__":
  absltest.main()
