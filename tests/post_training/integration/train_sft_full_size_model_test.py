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

"""SFT tests for the shipped model configs, at their published size.

Nothing here sets `override_model_config`. Tests that shrink a model to
exercise a code path belong in train_sft_test.py.
"""

import json
import math
import os
import shutil
import statistics
import tempfile
import unittest

import jax
import pytest

pytest.importorskip("tunix")
pytestmark = [pytest.mark.post_training, pytest.mark.integration_test]

from maxtext.configs import pyconfig
from maxtext.trainers.post_train.sft import train_sft
from maxtext.utils.globals import MAXTEXT_ASSETS_ROOT, MAXTEXT_CONFIGS_DIR


class TrainSFTFullSizeModelTest(unittest.TestCase):
  """Runs SFT on the shipped model configs for a few steps."""

  # pytest's record_property, set by the fixture below. It stays None when unittest runs the test, without a JUnit file.
  record_property = None

  def setUp(self):
    super().setUp()
    self.test_dir = tempfile.mkdtemp(prefix="train_sft_full_size_model_test_")

  def tearDown(self):
    shutil.rmtree(self.test_dir, ignore_errors=True)
    super().tearDown()

  @pytest.fixture(autouse=True)
  def _record_property(self, record_property):
    self.record_property = record_property

  @pytest.mark.tpu_only
  # PR coverage: `LoraE2ENnxIntegrationTest.test_qlora_e2e_qwen3_sft_nf4` (SFT on a tiny Qwen3) in lora_e2e_nnx_test.py.
  @pytest.mark.scheduled_only
  def test_qwen3_4b_sft_trains(self):
    """Qwen3-4B runs a few SFT steps with finite losses.

    Unlike the tiny models in train_sft_test.py, the real size also catches compile and HBM failures.
    """
    # conftest defaults TPU tests to O0, which skips latency hiding and other optimizations, so the step time on the
    # dashboard would not be the one of a real run. conftest restores the level after each test.
    jax.config.update("jax_optimization_level", "O2")
    metrics_file = os.path.join(self.test_dir, "metrics.txt")
    config = pyconfig.initialize(
        ["", os.path.join(MAXTEXT_CONFIGS_DIR, "post_train", "sft.yml")],
        run_name="qwen3_4b_sft_trains",
        base_output_directory=self.test_dir,
        model_name="qwen3-4b",
        # SFT needs conversations, and the default dataset is downloaded from Hugging Face.
        dataset_type="synthetic",
        tokenizer_path=os.path.join(MAXTEXT_ASSETS_ROOT, "tokenizers", "qwen3-tokenizer"),
        per_device_batch_size=1,
        # Shorter than the 2048 in base.yml: enough to check that the full-size model runs SFT, with less
        # activation memory and attention compute.
        max_target_length=512,
        steps=5,
        metrics_file=metrics_file,
        enable_checkpointing=False,
        enable_goodput_recording=False,
        monitor_goodput=False,
        enable_tensorboard=False,
    )
    trainer, _ = train_sft.train(config, goodput_recorder=None)
    with open(metrics_file, "rt", encoding="utf8") as f:
      metrics = [json.loads(line) for line in f if line.strip()]
    losses = [m["learning/loss"] for m in metrics]
    self.assertEqual(trainer.train_steps, 5)
    self.assertEqual(len(losses), 5)
    self.assertTrue(all(math.isfinite(loss) for loss in losses), losses)
    # The first step includes the compile. Tunix calls the hook after it fetches the loss of a step, so the other steps
    # include their device time. tools/dev/process_test_results.py charts the property on the dashboard.
    if self.record_property is not None:
      self.record_property("step_time_seconds", statistics.median(m["perf/step_time_seconds"] for m in metrics[1:]))


if __name__ == "__main__":
  unittest.main()
