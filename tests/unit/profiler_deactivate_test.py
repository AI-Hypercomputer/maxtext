# Copyright 2023–2025 Google LLC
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

"""Profiler tests."""
"""Tests for Profiler.activate()/deactivate() being safe to call repeatedly.

All collaborators (libcudart, gcloud, jax.profiler, the multihost barrier) are mocked, so these tests run on any
platform (cpu, gpu or tpu).
"""

import sys
import unittest
from unittest.mock import MagicMock, patch

from maxtext.common import profiler
from maxtext.configs import pyconfig
from tests.utils.test_helpers import get_test_config_path


class ProfilerDeactivateTest(unittest.TestCase):
  """deactivate() is idempotent, a failed stop does not leave the profiler marked active."""

  def setUp(self):
    super().setUp()
    # Mock jax.devices() to be deterministic and avoid runtime initialization errors
    self.jax_patcher = patch("jax.devices", return_value=[MagicMock(slice_index=0)])
    self.jax_patcher.start()
    self.jax_process_index_patcher = patch("jax.process_index", return_value=0)
    self.jax_process_index_patcher.start()

  def tearDown(self):
    self.jax_patcher.stop()
    self.jax_process_index_patcher.stop()
    super().tearDown()

  def _profiler(self, mode, run_name):
    config = pyconfig.initialize(
        [sys.argv[0], get_test_config_path()],
        enable_checkpointing=False,
        run_name=run_name,
        base_output_directory="/tmp",
        profiler=mode,
    )
    return profiler.Profiler(config)

  @patch("maxtext.common.profiler.shutil.which", return_value="/usr/bin/gcloud")
  @patch("maxtext.common.profiler.subprocess.Popen")
  @patch("maxtext.common.profiler.cdll")
  def test_nsys_deactivate_without_activate_is_noop(self, mock_cdll, mock_popen, _mock_which):
    """deactivate() before any activate() must not stop the profiler or upload."""
    prof = self._profiler("nsys", "test_nsys_deactivate_without_activate_is_noop")

    prof.deactivate()

    mock_cdll.LoadLibrary.return_value.cudaProfilerStop.assert_not_called()
    mock_popen.assert_not_called()

  @patch("maxtext.common.profiler.shutil.which", return_value="/usr/bin/gcloud")
  @patch("maxtext.common.profiler.subprocess.Popen")
  @patch("maxtext.common.profiler.cdll")
  def test_nsys_deactivate_is_idempotent(self, mock_cdll, mock_popen, _mock_which):
    """Two deactivate() calls stop and upload once."""
    prof = self._profiler("nsys", "test_nsys_deactivate_is_idempotent")
    libcudart = mock_cdll.LoadLibrary.return_value

    prof.activate()
    prof.deactivate()
    prof.deactivate()

    libcudart.cudaProfilerStart.assert_called_once()
    libcudart.cudaProfilerStop.assert_called_once()
    mock_popen.assert_called_once()

    # A later activate()/deactivate() cycle (periodic profiling) still works.
    prof.activate()
    prof.deactivate()
    self.assertEqual(libcudart.cudaProfilerStart.call_count, 2)
    self.assertEqual(libcudart.cudaProfilerStop.call_count, 2)

  @patch("maxtext.common.profiler.shutil.which", return_value="/usr/bin/gcloud")
  @patch("maxtext.common.profiler.subprocess.Popen")
  @patch("maxtext.common.profiler.cdll")
  def test_nsys_activate_twice_starts_once(self, mock_cdll, _mock_popen, _mock_which):
    """Defensive guard: activate() while a session is running is skipped."""
    prof = self._profiler("nsys", "test_nsys_activate_twice_starts_once")
    libcudart = mock_cdll.LoadLibrary.return_value

    prof.activate()
    prof.activate()
    libcudart.cudaProfilerStart.assert_called_once()

    prof.deactivate()
    prof.activate()  # a new session after the stop starts normally
    self.assertEqual(libcudart.cudaProfilerStart.call_count, 2)

  @patch("maxtext.common.profiler.shutil.which", return_value="/usr/bin/gcloud")
  @patch("maxtext.common.profiler.subprocess.Popen")
  @patch("maxtext.common.profiler.cdll")
  def test_nsys_failed_stop_clears_active(self, mock_cdll, _mock_popen, _mock_which):
    """If stopping fails, a later deactivate() (e.g. StopTraining teardown) must not stop again."""
    prof = self._profiler("nsys", "test_nsys_failed_stop_clears_active")
    libcudart = mock_cdll.LoadLibrary.return_value
    libcudart.cudaProfilerStop.side_effect = RuntimeError("stop failed")

    prof.activate()
    with self.assertRaises(RuntimeError):
      prof.deactivate()
    prof.deactivate()
    libcudart.cudaProfilerStop.assert_called_once()

  @patch("jax.profiler.stop_trace")
  @patch("jax.profiler.start_trace")
  def test_xplane_activate_twice_starts_once(self, mock_start_trace, mock_stop_trace):
    """Defensive guard: activate() while a trace is running is skipped; a new trace after the stop starts."""
    prof = self._profiler("xplane", "test_xplane_activate_twice_starts_once")

    prof.activate()
    prof.activate()
    mock_start_trace.assert_called_once()

    prof.deactivate()
    prof.activate()
    self.assertEqual(mock_start_trace.call_count, 2)
    mock_stop_trace.assert_called_once()

  @patch("jax.profiler.stop_trace")
  @patch("jax.profiler.start_trace")
  def test_xplane_failed_stop_clears_active(self, _mock_start_trace, mock_stop_trace):
    """If stop_trace() raises, a later deactivate() must not call it again (it would raise again)."""
    mock_stop_trace.side_effect = RuntimeError("stop failed")
    prof = self._profiler("xplane", "test_xplane_failed_stop_clears_active")

    prof.activate()
    with self.assertRaises(RuntimeError):
      prof.deactivate()
    prof.deactivate()
    mock_stop_trace.assert_called_once()

  @patch("jax.process_count", return_value=2)
  @patch("jax.profiler.stop_trace")
  @patch("maxtext.common.profiler.multihost_utils.sync_global_devices")
  def test_pipeline_barrier_runs_on_unprofiled_process(self, mock_barrier, mock_stop_trace, _mock_count):
    """A process that does not trace must still reach the PP flush barrier, or the profiled ones hang."""
    prof = self._profiler("xplane", "test_pipeline_barrier_runs_on_unprofiled_process")
    prof.pipeline_stage_profiling_active = True
    prof.profile_process_indices = [1]  # this process (index 0) is not a stage representative
    prof._pp_session_active = True  # pylint: disable=protected-access

    with patch.object(profiler.Profiler, "_augment_host0_pipeline_trace") as mock_augment:
      prof.deactivate()

    mock_stop_trace.assert_not_called()
    mock_barrier.assert_called_once_with("maxtext_pp_profile_flush")
    mock_augment.assert_called_once()

  @patch("maxtext.common.profiler._broadcast_string_from_process0")
  @patch("jax.profiler.start_trace")
  def test_activate_guard_uses_flag_shared_by_all_processes(self, mock_start_trace, mock_broadcast):
    """With a PP session open, an unprofiled process skips activate() too, so no process enters the broadcast."""
    prof = self._profiler("xplane", "test_activate_guard_uses_flag_shared_by_all_processes")
    prof.pipeline_stage_profiling_active = True
    prof.profile_process_indices = [1]  # this process (index 0) never sets _active
    prof._pp_session_active = True  # pylint: disable=protected-access

    prof.activate()

    mock_broadcast.assert_not_called()
    mock_start_trace.assert_not_called()


if __name__ == "__main__":
  unittest.main()
