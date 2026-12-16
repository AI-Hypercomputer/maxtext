# Copyright 2023-2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Unit tests for the per-learner elasticity of threaded DiLoCo: its config, and train.py leaving it to the learners."""

import functools
import types
from unittest import mock

from absl.testing import parameterized
import jax

from maxtext.trainers.diloco import threaded_diloco
from maxtext.trainers.diloco.decoupled import syncer_mesh
from maxtext.trainers.pre_train import train
from maxtext.utils import elastic_utils
from tests.unit.threaded_diloco_test import _config

_NUM_LEARNERS = 3
_SYNCER_SLICE = 3


@functools.cache
def _num_learner_axes():
  return sum(axis != "diloco" for axis in _config().mesh_axes)


def _skip_unless_four_devices(test):
  if jax.device_count() < 4:
    test.skipTest("Needs 4 devices (e.g. XLA_FLAGS=--xla_force_host_platform_device_count=4).")


class TrainFuncTest(parameterized.TestCase):
  """`train.get_train_func` leaves per-learner elasticity to the threaded DiLoCo learners."""

  @parameterized.named_parameters(
      ("per_learner", True, "minimum_ready", False),
      ("lockstep_threaded", True, "streaming", True),
      ("spmd", False, "streaming", True),
  )
  def test_elastic_retry_only_for_process_wide_elasticity(self, threaded, policy, wraps):
    config = types.SimpleNamespace(elastic_enabled=True, enable_threaded_diloco=threaded, diloco_policy=policy)
    retry = self.enter_context(mock.patch.object(train.elastic_utils, "elastic_retry", return_value=lambda fn: fn))
    run = self.enter_context(mock.patch.object(train, "run"))
    self.enter_context(mock.patch.object(train.snapshotting, "create_snapshotter", return_value=None))
    self.enter_context(mock.patch.object(train, "initialize", return_value=(config, mock.sentinel.recorder)))
    train.get_train_func(config, mock.sentinel.recorder, ["train.py"])()
    self.assertEqual(retry.called, wraps)
    run.assert_called_once()
    self.assertIs(run.call_args.args[0], config)


def _called_with_a_config(live_devices):
  """Whether a spy of `elastic_utils.live_devices` was asked for a config's live devices (not for every device)."""
  return any(arg is not None for c in live_devices.call_args_list for arg in (*c.args, *c.kwargs.values()))


class ConfigTest(parameterized.TestCase):
  """Per-learner elasticity in the config: nothing process-wide reacts to slice health."""

  _PER_LEARNER = {
      "elastic_enabled": True,
      "enable_single_controller": True,
      "diloco_policy": "minimum_ready",
      "diloco_endpoint_mode": "pull",
  }

  def test_per_learner_elasticity_skips_the_process_wide_manager_and_live_devices(self):
    init = self.enter_context(mock.patch.object(elastic_utils, "ensure_elastic_manager_initialized"))
    live = self.enter_context(mock.patch.object(elastic_utils, "live_devices", wraps=elastic_utils.live_devices))
    config = _config(**self._PER_LEARNER)  # elastic_backup_kind keeps its default ("snapshot"): it does not apply.
    self.assertTrue(elastic_utils.per_learner_elastic(config))
    init.assert_not_called()
    self.assertFalse(_called_with_a_config(live))
    self.assertEqual(config.num_target_devices, jax.device_count())
    self.assertFalse(threaded_diloco.make_learner_config(config, 1).elastic_enabled)
    self.assertEqual((config.diloco_learner_slice_axis, config.diloco_learner_slice_poll_seconds), ("data", 10.0))

  def test_process_wide_elasticity_is_unchanged(self):
    init = self.enter_context(mock.patch.object(elastic_utils, "ensure_elastic_manager_initialized"))
    self.enter_context(mock.patch.object(elastic_utils, "live_devices", return_value=jax.devices()))
    with self.assertRaisesRegex(ValueError, "not supported with DiLoCo"):
      _config(elastic_enabled=True, enable_single_controller=True)  # Streaming: the snapshot backup is rejected.
    config = _config(elastic_enabled=True, enable_single_controller=True, elastic_backup_kind="checkpoint")
    self.assertFalse(elastic_utils.per_learner_elastic(config))
    init.assert_called()
    self.assertTrue(threaded_diloco.make_learner_config(config, 1).elastic_enabled)

  @parameterized.named_parameters(
      ("diloco_axis", {"diloco_learner_slice_axis": "diloco"}, "must be a learner mesh axis"),
      ("unknown_axis", {"diloco_learner_slice_axis": "slices"}, "must be a learner mesh axis"),
      ("infinite_poll", {"diloco_learner_slice_poll_seconds": float("inf")}, "must be finite"),
  )
  def test_invalid_per_learner_keys(self, overrides, message):
    with self.assertRaisesRegex(ValueError, message):
      _config(**self._PER_LEARNER, **overrides)

  def test_learner_meshes_leave_the_dedicated_syncer_out(self):
    """An elastic mesh would take every live device, the dedicated syncer's included."""
    _skip_unless_four_devices(self)
    d = jax.devices()
    self.enter_context(
        mock.patch.object(syncer_mesh, "tpu_devices_by_slice", return_value={i: [x] for i, x in enumerate(d)})
    )
    live = self.enter_context(mock.patch.object(elastic_utils, "live_devices", wraps=elastic_utils.live_devices))
    config = _config(
        **self._PER_LEARNER,
        ici_diloco_parallelism=_NUM_LEARNERS,
        diloco_syncer_device_type="tpu",
        diloco_syncer_slice_indices=[_SYNCER_SLICE],
        diloco_syncer_mesh_shape=[1] * _num_learner_axes(),
        threaded_diloco_replicate_outer_step=False,
        num_slices=2,
    )
    links, placement = threaded_diloco.build_placement(config)
    self.assertEqual([link.mesh.devices.flatten().tolist() for link in links], [[d[0]], [d[1]], [d[2]]])
    self.assertEqual(placement.per_learner_syncer_meshes[0].devices.flatten().tolist(), [d[_SYNCER_SLICE]])
    self.assertFalse(_called_with_a_config(live))
