# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Tests for the vLLM sampling parameters of multimodal_eval."""

import os
import unittest

import pytest

pytest.importorskip("vllm")

pytestmark = pytest.mark.post_training

from benchmarks.multimodal import multimodal_eval
from maxtext.configs import pyconfig
from maxtext.utils.globals import MAXTEXT_REPO_ROOT


def _config(**overrides):
  return pyconfig.initialize(
      ["", os.path.join(MAXTEXT_REPO_ROOT, "src", "maxtext", "configs", "base.yml")],
      model_name="qwen3-vl-2b",
      scan_layers=False,
      max_prefill_predict_length=1024,
      max_target_length=1088,
      skip_jax_distributed_system=True,
      **overrides,
  )


class CreateVllmSamplingParamsTest(unittest.TestCase):
  """vLLM sampling must follow the JetStream decode settings."""

  def test_greedy_stops_at_the_answer_end_tag_within_the_decode_budget(self):
    params = multimodal_eval.create_vllm_sampling_params(_config(), multimodal_eval.TmvpConfig())
    self.assertEqual(params.temperature, 0.0)
    self.assertEqual(params.max_tokens, 64)
    self.assertEqual(params.stop, ["</answer>"])
    # The end tag must stay in the output, or the answer block cannot be parsed.
    self.assertTrue(params.include_stop_str_in_output)

  def test_sampling_strategy_forwards_temperature_and_top_p(self):
    config = _config(decode_sampling_strategy="nucleus", decode_sampling_temperature=0.7, decode_sampling_nucleus_p=0.9)
    params = multimodal_eval.create_vllm_sampling_params(config, multimodal_eval.TmvpConfig())
    self.assertAlmostEqual(params.temperature, 0.7)
    self.assertAlmostEqual(params.top_p, 0.9)


if __name__ == "__main__":
  unittest.main()
