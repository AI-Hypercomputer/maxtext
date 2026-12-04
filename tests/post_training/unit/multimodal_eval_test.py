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

"""Tests for the backend-independent parts of multimodal_eval."""

import argparse
import os
import shutil
import tempfile
import unittest
from unittest import mock

import numpy as np
import pandas as pd
from PIL import Image
import pytest

from benchmarks.multimodal import multimodal_eval
from maxtext.configs import pyconfig
from maxtext.utils.globals import MAXTEXT_REPO_ROOT

pytestmark = [pytest.mark.post_training]

_QWEN_IMAGE_PLACEHOLDER = "<|vision_start|><|image_pad|><|vision_end|>"


class _RecordingGenerator:
  """Returns canned outputs and records the chunks it receives."""

  def __init__(self, outputs_by_question: dict[str, str]):
    self.outputs_by_question = outputs_by_question
    self.prompt_chunks = []
    self.image_chunks = []

  def generate(self, prompts, images):
    self.prompt_chunks.append(list(prompts))
    self.image_chunks.append(list(images))
    outputs = []
    for prompt in prompts:
      (output,) = [text for question, text in self.outputs_by_question.items() if question in prompt]
      outputs.append(output)
    return outputs


def _chartqa_example(question: str, label: str, width: int) -> dict:
  return {"query": question, "label": [label], "image": Image.new("RGB", (width, 8), color="white")}


class EvaluateTest(unittest.TestCase):
  """Chunking, prompt construction and scoring shared by both backends."""

  @classmethod
  def setUpClass(cls):
    cls.config = pyconfig.initialize(
        ["", os.path.join(MAXTEXT_REPO_ROOT, "src", "maxtext", "configs", "base.yml")],
        model_name="qwen3-vl-2b",
        scan_layers=False,
        hf_path="HuggingFaceM4/ChartQA",
        base_output_directory="gs://test-bucket/eval",
        skip_jax_distributed_system=True,
    )
    cls.dataset = [
        _chartqa_example("How many bars are red?", "3", width=16),
        _chartqa_example("Which year is the peak?", "2019", width=24),
        _chartqa_example("Is the trend rising?", "Yes", width=32),
        _chartqa_example("What is the lowest value?", "7", width=40),
    ]
    cls.outputs_by_question = {
        "How many bars are red?": "<answer>3</answer>",
        "Which year is the peak?": "<answer>2018</answer>",
        # No answer tags: the raw output is scored.
        "Is the trend rising?": "Yes",
        "What is the lowest value?": "<answer>7</answer>",
    }

  def setUp(self):
    super().setUp()
    temp_dir = tempfile.mkdtemp()
    self.addCleanup(shutil.rmtree, temp_dir)
    self.results_file = os.path.join(temp_dir, "results.csv")
    # Number of rows in the results file at each upload.
    self.uploaded_row_counts = []
    self.upload_destinations = []

    def record_upload(destination_gcs_name, source_file_name):
      self.upload_destinations.append(destination_gcs_name)
      self.uploaded_row_counts.append(len(pd.read_csv(source_file_name)))

    self.upload_blob_mock = self.enterContext(
        mock.patch.object(multimodal_eval.gcs_utils, "upload_blob", side_effect=record_upload)
    )

  def _evaluate(self, num_examples: int = -1, config=None):
    """Runs evaluate() in chunks of 3 and returns the generator and the result rows."""
    local_args = argparse.Namespace(
        num_examples=num_examples,
        tmp_results_file=self.results_file,
        remove_tmp_results=True,
        ckpt_type="base",
        image_resize=-1,
    )
    generator = _RecordingGenerator(self.outputs_by_question)
    with mock.patch.object(multimodal_eval, "_EXAMPLES_PER_CHUNK", 3):
      results = multimodal_eval.evaluate(
          config if config is not None else self.config,
          local_args,
          generator,
          self.dataset,
          multimodal_eval.TmvpConfig(),
      )
    return generator, results

  def test_scores_each_output_against_its_label(self):
    _, results = self._evaluate()
    self.assertEqual([row["is_correct"] for row in results], [True, False, True, True])
    self.assertEqual([row["label"] for row in results], ["3", "2019", "Yes", "7"])
    self.assertEqual([row["output"] for row in results], list(self.outputs_by_question.values()))
    self.assertEqual([row["question ID"] for row in results], [1, 2, 3, 4])

  def test_generates_in_chunks_with_matching_images(self):
    generator, _ = self._evaluate()
    self.assertEqual([len(chunk) for chunk in generator.prompt_chunks], [3, 1])
    widths = [image.shape[1] for chunk in generator.image_chunks for image in chunk]
    self.assertEqual(widths, [16, 24, 32, 40])
    for chunk in generator.image_chunks:
      for image in chunk:
        self.assertEqual(image.dtype, np.uint8)
        self.assertEqual(image.shape[2], 3)

  def test_uploads_all_results_so_far_after_each_chunk(self):
    self._evaluate()
    self.assertEqual(self.uploaded_row_counts, [3, 4])
    self.assertEqual(len(set(self.upload_destinations)), 1)
    self.assertRegex(self.upload_destinations[0], r"^gs://test-bucket/eval/[\d-]+\.csv$")
    self.assertFalse(os.path.exists(self.results_file))

  def test_trailing_slash_base_output_directory_avoids_double_slash(self):
    self._evaluate(config=self.config.replace(base_output_directory="gs://test-bucket/eval/"))
    self.assertEqual(self.uploaded_row_counts, [3, 4])
    self.assertRegex(self.upload_destinations[0], r"^gs://test-bucket/eval/[\d-]+\.csv$")

  def test_empty_base_output_directory_saves_tmp_csv_without_gcs_upload(self):
    _, results = self._evaluate(config=self.config.replace(base_output_directory=""))
    self.upload_blob_mock.assert_not_called()
    self.assertTrue(os.path.exists(self.results_file))
    saved = pd.read_csv(self.results_file, dtype={"question": str, "label": str, "output": str})
    pd.testing.assert_frame_equal(saved, pd.DataFrame(results))

  def test_local_base_output_directory_writes_csv_locally_without_gcs_upload(self):
    tmpdir = tempfile.mkdtemp()
    self.addCleanup(shutil.rmtree, tmpdir)
    local_dir = os.path.join(tmpdir, "nested_out")
    _, results = self._evaluate(config=self.config.replace(base_output_directory=local_dir))
    self.upload_blob_mock.assert_not_called()
    self.assertFalse(os.path.exists(self.results_file))
    csv_files = os.listdir(local_dir)
    self.assertEqual(len(csv_files), 1)
    self.assertRegex(csv_files[0], r"^[\d-]+\.csv$")
    saved = pd.read_csv(os.path.join(local_dir, csv_files[0]), dtype={"question": str, "label": str, "output": str})
    pd.testing.assert_frame_equal(saved, pd.DataFrame(results))

  def test_num_examples_limits_the_examples_generated(self):
    generator, results = self._evaluate(num_examples=2)
    self.assertEqual([len(chunk) for chunk in generator.prompt_chunks], [2])
    self.assertEqual([row["question"] for row in results], ["How many bars are red?", "Which year is the peak?"])

  def test_num_examples_zero_runs_no_examples(self):
    generator, results = self._evaluate(num_examples=0)
    self.assertEqual(results, [])
    self.assertEqual(generator.prompt_chunks, [])
    self.assertEqual(generator.image_chunks, [])
    self.upload_blob_mock.assert_not_called()

  def test_qwen_prompt_has_one_image_placeholder_in_a_chat_turn(self):
    # vLLM's processor expands each placeholder to the image tokens, so there must be exactly one per image.
    generator, _ = self._evaluate(num_examples=1)
    (prompt,) = generator.prompt_chunks[0]
    self.assertEqual(prompt.count(_QWEN_IMAGE_PLACEHOLDER), 1)
    self.assertEqual(prompt.count("<|image_pad|>"), 1)
    self.assertTrue(prompt.startswith("<|im_start|>user\n"))
    self.assertTrue(prompt.endswith("<|im_end|>\n<|im_start|>assistant\n"))
    self.assertIn("Question: How many bars are red?", prompt)


class CreateGeneratorTest(unittest.TestCase):

  def test_unknown_backend_is_rejected(self):
    with self.assertRaisesRegex(ValueError, "Unsupported backend: maxengine"):
      multimodal_eval.create_generator("maxengine", config=None, tmvp_config=multimodal_eval.TmvpConfig())


class ValidateConfigTest(unittest.TestCase):

  def test_answers_need_a_positive_generation_budget(self):
    # max_target_length - max_prefill_predict_length is the number of tokens generated for each answer.
    def config(max_target_length):
      return pyconfig.initialize(
          ["", os.path.join(MAXTEXT_REPO_ROOT, "src", "maxtext", "configs", "base.yml")],
          model_name="qwen3-vl-2b",
          scan_layers=False,
          hf_path="HuggingFaceM4/ChartQA",
          max_prefill_predict_length=64,
          max_target_length=max_target_length,
          skip_jax_distributed_system=True,
      )

    for max_target_length in (63, 64):
      with self.subTest(max_target_length=max_target_length):
        with self.assertRaisesRegex(
            ValueError,
            f"max_target_length={max_target_length} must be greater than max_prefill_predict_length=64",
        ):
          multimodal_eval.validate_config(config(max_target_length=max_target_length))
    multimodal_eval.validate_config(config(max_target_length=65))


if __name__ == "__main__":
  unittest.main()
