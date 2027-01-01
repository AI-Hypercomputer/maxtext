# Copyright 2023–2027 Google LLC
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

"""Training tests for the shipped model configs, at their published size.

Nothing here sets `override_model_config`. Tests that shrink a model to
exercise a code path belong in train_tests.py.
"""

import json
import os
import statistics
import tempfile
import unittest

import jax
import numpy as np
import pytest

from maxtext.common.gcloud_stub import is_decoupled
from maxtext.trainers.pre_train.train import main as train_main
from maxtext.utils.globals import MAXTEXT_ASSETS_ROOT
from tests.utils.test_helpers import get_test_base_output_directory, get_test_config_path, get_test_dataset_path


class TrainFullSizeModelTest(unittest.TestCase):
  """Pre-trains the shipped model configs for a few steps."""

  # pytest's record_property, set by the fixture below. It stays None when unittest runs the test, without a JUnit file.
  record_property = None

  @pytest.fixture(autouse=True)
  def _record_property(self, record_property):
    self.record_property = record_property

  @pytest.mark.integration_test
  @pytest.mark.tpu_only
  # PR coverage: `TrainTests.test_tpu_qwen3_explicit_sharding_matches_auto[qwen3]` (a tiny Qwen3) in train_tests.py.
  @pytest.mark.scheduled_only
  def test_qwen3_4b_trains(self):
    """Qwen3-4B pre-trains for a few steps on C4 with finite losses.

    Unlike the tiny models in train_tests.py, the real size also catches compile and HBM failures.
    """
    # conftest defaults TPU tests to O0, which skips latency hiding and other optimizations, so the step time on the
    # dashboard would not be the one of a real run. conftest restores the level after each test.
    jax.config.update("jax_optimization_level", "O2")
    dataset_path = get_test_dataset_path()
    if is_decoupled():
      train_files = os.path.join(dataset_path, "c4", "en", "3.0.1", "c4-train.array_record-00000-of-00008")
    else:
      train_files = os.path.join(
          dataset_path, "array-record", "c4", "en", "3.0.1", "c4-train.array_record-00000-of-01024"
      )
    with tempfile.TemporaryDirectory() as tmp_dir:
      metrics_file = os.path.join(tmp_dir, "metrics.txt")
      train_main(
          [
              None,
              get_test_config_path(),
              f"base_output_directory={get_test_base_output_directory()}",
              "run_name=qwen3_4b_trains",
              f"metrics_file={metrics_file}",
              "model_name=qwen3-4b",
              "dataset_type=grain",
              "grain_file_type=arrayrecord",
              f"grain_train_files={train_files}",
              f"tokenizer_path={os.path.join(MAXTEXT_ASSETS_ROOT, 'tokenizers', 'qwen3-tokenizer')}",
              "per_device_batch_size=1",
              # Shorter than the 2048 in base.yml: enough to check that the shipped config compiles and trains,
              # with less activation memory and attention compute.
              "max_target_length=512",
              "steps=5",
              "enable_checkpointing=False",
              "enable_goodput_recording=False",
              "enable_tensorboard=False",
          ]
      )
      with open(metrics_file, "rt", encoding="utf8") as f:
        metrics = [json.loads(line) for line in f if line.strip()]
    losses = [m["learning/loss"] for m in metrics]
    self.assertEqual(len(losses), 5)
    self.assertTrue(np.all(np.isfinite(losses)), losses)
    # train.py compiles before the loop and times each step at dispatch, and the logger waits for a step only when it
    # writes it during the next one, so steps 0 and 1 are timed without waiting for the device.
    # tools/dev/process_test_results.py charts the property on the dashboard.
    if self.record_property is not None:
      self.record_property("step_time_seconds", statistics.median(m["perf/step_time_seconds"] for m in metrics[2:]))


if __name__ == "__main__":
  unittest.main()
