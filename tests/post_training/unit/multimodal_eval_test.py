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


def _config(model_name="qwen3-vl-2b", **overrides):
  return pyconfig.initialize(
      ["", os.path.join(MAXTEXT_REPO_ROOT, "src", "maxtext", "configs", "base.yml")],
      model_name=model_name,
      scan_layers=False,
      hf_path="HuggingFaceM4/ChartQA",
      base_output_directory="gs://test-bucket/eval",
      skip_jax_distributed_system=True,
      **overrides,
  )


def _chartqa_example(question: str, label: str, width: int) -> dict:
  return {"query": question, "label": [label], "image": Image.new("RGB", (width, 8), color="white")}


class EvaluateTest(unittest.TestCase):
  """Chunking, prompt construction and scoring shared by both backends."""

  @classmethod
  def setUpClass(cls):
    cls.config = _config()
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

  def _evaluate(
      self,
      num_examples: int = -1,
      *,
      backend: str = "vllm",
      image_resize: int = -1,
      config=None,
  ):
    """Runs evaluate() in chunks of 3 with the resize that main() resolves, and returns the generator and the rows."""
    config = config if config is not None else self.config
    local_args = argparse.Namespace(
        backend=backend,
        num_examples=num_examples,
        tmp_results_file=self.results_file,
        remove_tmp_results=True,
        ckpt_type="base",
        image_resize=image_resize,
    )
    generator = _RecordingGenerator(self.outputs_by_question)
    image_resize_size = multimodal_eval.resolve_image_resize_size(
        backend, image_resize, config.image_size_for_vit, use_multimodal=config.use_multimodal
    )
    with mock.patch.object(multimodal_eval, "_EXAMPLES_PER_CHUNK", 3):
      results = multimodal_eval.evaluate(
          config, local_args, generator, self.dataset, multimodal_eval.TmvpConfig(), image_resize_size=image_resize_size
      )
    return generator, results

  def test_scores_each_output_against_its_label(self):
    _, results = self._evaluate()
    self.assertEqual([row["is_correct"] for row in results], [True, False, True, True])
    self.assertEqual([row["label"] for row in results], ["3", "2019", "Yes", "7"])
    self.assertEqual([row["output"] for row in results], list(self.outputs_by_question.values()))
    self.assertEqual([row["question ID"] for row in results], [1, 2, 3, 4])

  def test_generates_in_chunks_with_matching_images(self):
    generator, _ = self._evaluate(backend="jetstream")
    self.assertEqual([len(chunk) for chunk in generator.prompt_chunks], [3, 1])
    sizes = [(image.shape[0], image.shape[1]) for chunk in generator.image_chunks for image in chunk]
    self.assertEqual(sizes, [(8, 16), (8, 24), (8, 32), (8, 40)])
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

  def test_vllm_default_resizes_images_to_square_image_size_for_vit(self):
    generator, _ = self._evaluate(num_examples=2, backend="vllm", image_resize=-1)
    explicit_generator, _ = self._evaluate(num_examples=2, backend="vllm", image_resize=768)
    images = [image for chunk in generator.image_chunks for image in chunk]
    explicit_images = [image for chunk in explicit_generator.image_chunks for image in chunk]
    self.assertEqual([image.shape for image in images], [(768, 768, 3), (768, 768, 3)])
    for image, expected in zip(images, explicit_images, strict=True):
      self.assertEqual(image.dtype, np.uint8)
      np.testing.assert_array_equal(image, expected)

  def test_vllm_default_resizes_images_to_rectangular_image_size_for_vit(self):
    config = _config(override_model_config=True, image_size_for_vit=[20, 40])
    generator, _ = self._evaluate(num_examples=1, backend="vllm", image_resize=-1, config=config)
    (image,) = generator.image_chunks[0]
    self.assertEqual(image.shape, (20, 40, 3))
    self.assertEqual(image.dtype, np.uint8)

  def test_vllm_default_keeps_original_size_when_image_size_for_vit_is_none(self):
    config = _config(override_model_config=True, image_size_for_vit=None)
    generator, _ = self._evaluate(num_examples=2, backend="vllm", image_resize=-1, config=config)
    images = [image for chunk in generator.image_chunks for image in chunk]
    self.assertEqual([image.shape for image in images], [(8, 16, 3), (8, 24, 3)])

  def test_explicit_image_resize_overrides_default_on_both_backends(self):
    for backend in ("vllm", "jetstream"):
      with self.subTest(backend=backend):
        generator, _ = self._evaluate(num_examples=1, backend=backend, image_resize=28)
        (image,) = generator.image_chunks[0]
        self.assertEqual(image.shape, (28, 28, 3))
        self.assertEqual(image.dtype, np.uint8)

  def test_image_resize_zero_turns_off_the_script_resize_on_both_backends(self):
    # The default config sets image_size_for_vit, so on vLLM 0 also turns off the default resize. Only this script's
    # resize is checked here: the JetStream processor resizes the images later.
    for backend in ("vllm", "jetstream"):
      with self.subTest(backend=backend):
        generator, _ = self._evaluate(num_examples=2, backend=backend, image_resize=0)
        images = [image for chunk in generator.image_chunks for image in chunk]
        self.assertEqual([image.shape for image in images], [(8, 16, 3), (8, 24, 3)])

  def test_main_resizes_images_to_the_size_it_resolves(self):
    generator = _RecordingGenerator(self.outputs_by_question)
    local_args = argparse.Namespace(
        backend="vllm",
        num_examples=2,
        tmp_results_file=self.results_file,
        remove_tmp_results=True,
        ckpt_type="base",
        image_resize=-1,
    )
    with (
        mock.patch.object(multimodal_eval, "create_generator", return_value=generator),
        mock.patch.object(multimodal_eval.datasets, "load_dataset", return_value=self.dataset),
    ):
      multimodal_eval.main(self.config, local_args)
    images = [image for chunk in generator.image_chunks for image in chunk]
    self.assertEqual([image.shape for image in images], [(768, 768, 3), (768, 768, 3)])

  def test_main_fails_fast_on_invalid_image_resize_before_loading_model(self):
    local_args = argparse.Namespace(
        backend="vllm",
        num_examples=-1,
        tmp_results_file=self.results_file,
        remove_tmp_results=True,
        ckpt_type="base",
        image_resize=-2,
    )
    with (
        mock.patch.object(multimodal_eval, "create_generator") as mock_create_generator,
        mock.patch.object(multimodal_eval.datasets, "load_dataset") as mock_load_dataset,
    ):
      with self.assertRaisesRegex(ValueError, "image_resize must be -1, 0 or a positive integer"):
        multimodal_eval.main(self.config, local_args)
    mock_create_generator.assert_not_called()
    mock_load_dataset.assert_not_called()

  def test_parse_dataset_example_converts_non_rgb_image_when_resizing(self):
    for mode, color in [("L", 128), ("RGBA", (10, 20, 30, 128))]:
      with self.subTest(mode=mode):
        example = {"query": "Q?", "label": ["1"], "image": Image.new(mode, (16, 8), color=color)}
        parsed = multimodal_eval.parse_dataset_example(example, "HuggingFaceM4/ChartQA", image_resize_size=(40, 20))
        self.assertEqual(parsed.image_np.shape, (20, 40, 3))
        self.assertEqual(parsed.image_np.dtype, np.uint8)

  def test_parse_dataset_example_uses_bicubic_resampling(self):
    example = {"query": "Q?", "label": ["1"], "image": Image.new("RGB", (16, 8), color="white")}
    with mock.patch.object(Image.Image, "resize", autospec=True, wraps=Image.Image.resize) as mock_resize:
      parsed = multimodal_eval.parse_dataset_example(example, "HuggingFaceM4/ChartQA", image_resize_size=(40, 20))
    self.assertEqual(parsed.image_np.shape, (20, 40, 3))
    mock_resize.assert_called_once()
    self.assertEqual(mock_resize.call_args.args[1], (40, 20))
    self.assertEqual(mock_resize.call_args.kwargs.get("resample"), Image.Resampling.BICUBIC)

  def test_main_logs_native_resolution_compile_warning_on_vllm_resize_zero(self):
    local_args = argparse.Namespace(
        backend="vllm",
        num_examples=1,
        tmp_results_file=self.results_file,
        remove_tmp_results=True,
        ckpt_type="base",
        image_resize=0,
    )
    with (
        mock.patch.object(multimodal_eval, "create_generator"),
        mock.patch.object(multimodal_eval.datasets, "load_dataset"),
        mock.patch.object(multimodal_eval, "evaluate"),
        self.assertLogs("absl", level="WARNING") as logs,
    ):
      multimodal_eval.main(self.config, local_args)
    self.assertRegex("\n".join(logs.output), "XLA vision-encoder compilation")


class ResolveImageResizeSizeTest(unittest.TestCase):
  """The PIL (width, height) size that this script resizes images to, for each --image_resize setting."""

  def test_resolves_the_pil_size_for_each_setting(self):
    # (backend, image_resize, config.image_size_for_vit, PIL size or None to leave the images unchanged)
    cases = [
        ("vllm", 28, 768, (28, 28)),
        ("jetstream", 28, 768, (28, 28)),
        ("vllm", 0, 768, None),
        ("jetstream", 0, 768, None),
        ("vllm", -1, 768, (768, 768)),
        # config.image_size_for_vit is [height, width], while PIL expects (width, height).
        ("vllm", -1, [20, 40], (40, 20)),
        ("vllm", -1, None, None),
        ("jetstream", -1, 768, None),
        ("jetstream", -1, [672, 960], None),
    ]
    for backend, image_resize, image_size_for_vit, expected in cases:
      with self.subTest(backend=backend, image_resize=image_resize, image_size_for_vit=image_size_for_vit):
        self.assertEqual(multimodal_eval.resolve_image_resize_size(backend, image_resize, image_size_for_vit), expected)

  def test_rejects_image_resize_below_minus_one(self):
    with self.assertRaisesRegex(ValueError, "image_resize must be -1, 0 or a positive integer, got -2"):
      multimodal_eval.resolve_image_resize_size("vllm", -2, 768)

  def test_resolve_image_resize_size_returns_none_when_not_multimodal(self):
    self.assertIsNone(multimodal_eval.resolve_image_resize_size("vllm", -1, 768, use_multimodal=False))
    self.assertIsNone(multimodal_eval.resolve_image_resize_size("vllm", 512, 768, use_multimodal=False))
    with self.assertRaisesRegex(ValueError, "image_resize must be -1, 0 or a positive integer, got -2"):
      multimodal_eval.resolve_image_resize_size("vllm", -2, 768, use_multimodal=False)

  def test_resolve_image_resize_size_rejects_malformed_vit_size(self):
    for bad_size in ([768], [768, 768, 3], [0, 768], [768, 0], [-1, 768], [768, False], 0, -4, True, b"ab"):
      with self.subTest(image_size_for_vit=bad_size):
        with self.assertRaisesRegex(ValueError, "image_size_for_vit"):
          multimodal_eval.resolve_image_resize_size("vllm", -1, bad_size)


class ConstructPromptTest(unittest.TestCase):
  """Base-checkpoint prompts are in each model's chat format, with thinking turned off."""

  _QUESTION = "How many bars are red?"

  def _prompt(self, model_name: str, ckpt_type: str = "base") -> str:
    config = _config(model_name=model_name, use_multimodal=True)
    example = multimodal_eval.ParsedDatasetExample(question=self._QUESTION)
    return multimodal_eval.construct_prompt(example, config, argparse.Namespace(ckpt_type=ckpt_type))

  def _instructions(self, image_placeholder: str) -> str:
    return multimodal_eval.DEFAULT_PROMPT_TEMPLATE.format(image_placeholder=image_placeholder, question=self._QUESTION)

  def test_qwen3_5_prompt_closes_the_thinking_block(self):
    # Without the empty thinking block, Qwen3.5 thinks through the whole answer budget.
    instructions = self._instructions(_QWEN_IMAGE_PLACEHOLDER)
    self.assertEqual(
        self._prompt("qwen3.5-9b"),
        f"<|im_start|>user\n{instructions}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
    )

  def test_qwen3_vl_prompt_is_unchanged(self):
    instructions = self._instructions(_QWEN_IMAGE_PLACEHOLDER)
    self.assertEqual(self._prompt("qwen3-vl-2b"), f"<|im_start|>user\n{instructions}<|im_end|>\n<|im_start|>assistant\n")

  def test_gemma4_prompt_is_in_the_chat_format(self):
    # 26B and 31B get the empty thought channel of their chat template. (E2B and E4B get none, see
    # thinking_off_suffix; their configs do not accept use_multimodal yet.)
    instructions = self._instructions("<|image|>")
    for model_name in ("gemma4-26b", "gemma4-31b"):
      with self.subTest(model_name=model_name):
        prompt = self._prompt(model_name)
        self.assertEqual(prompt, f"<bos><|turn>user\n{instructions}<turn|>\n<|turn>model\n<|channel>thought\n<channel|>")
        self.assertEqual(prompt.count("<|image|>"), 1)

  def test_sft_prompt_keeps_the_training_format(self):
    # SFT checkpoints learned the reformat_prompt format, which has no thinking block.
    self.assertEqual(
        self._prompt("gemma4-26b", ckpt_type="sft"), f"<bos><|turn>user\n<|image|>{self._QUESTION}<turn|>\n<|turn>model\n"
    )

  def test_gemma3_base_prompt_stays_bare(self):
    # The Gemma 3 config sets its own image placeholder, which the bare prompt keeps.
    self.assertEqual(self._prompt("gemma3-4b"), self._instructions("<start_of_image>"))


class _FakeTokenizer:
  """Tokenizes text word by word; the word <bos> is the BOS token."""

  def __init__(self, bos_id=1):
    self.bos_id = bos_id
    self.is_bos_calls = []

  def encode(self, text, is_bos, prefill_lengths):
    del prefill_lengths
    self.is_bos_calls.append(is_bos)
    ids = [1 if word == "<bos>" else 10 + len(word) for word in text.split()]
    if is_bos:
      ids = [self.bos_id] + ids
    return np.asarray(ids), len(ids)


class EncodePromptTest(unittest.TestCase):
  """JetStream prompts start with exactly one BOS token when add_bos is set."""

  def test_plain_prompt_gets_bos(self):
    tokens, true_length = multimodal_eval.encode_prompt(
        _FakeTokenizer(), "Chart question", add_bos=True, prefill_length=8
    )
    self.assertEqual(tokens.tolist(), [1, 15, 18])
    self.assertEqual(true_length, 3)

  def test_prompt_that_starts_with_bos_gets_no_second_one(self):
    tokens, true_length = multimodal_eval.encode_prompt(
        _FakeTokenizer(), "<bos> Chart question", add_bos=True, prefill_length=8
    )
    self.assertEqual(tokens.tolist(), [1, 15, 18])
    self.assertEqual(true_length, 3)

  def test_no_bos_without_add_bos_or_a_bos_token(self):
    for tokenizer, add_bos in ((_FakeTokenizer(), False), (_FakeTokenizer(bos_id=None), True)):
      with self.subTest(bos_id=tokenizer.bos_id, add_bos=add_bos):
        tokens, _ = multimodal_eval.encode_prompt(tokenizer, "Chart question", add_bos=add_bos, prefill_length=8)
        self.assertEqual(tokens.tolist(), [15, 18])
        self.assertEqual(tokenizer.is_bos_calls, [False])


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
