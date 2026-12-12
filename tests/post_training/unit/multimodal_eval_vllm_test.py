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

"""Tests for the vLLM backend of multimodal_eval: sampling parameters, engine options and requests."""

import os
import re
import types
import unittest
import warnings
from unittest import mock

import numpy as np
import pytest

pytest.importorskip("vllm")

pytestmark = pytest.mark.post_training

from vllm.sampling_params import SamplingParams

from benchmarks.multimodal import multimodal_eval
from maxtext.configs import pyconfig
from maxtext.utils.globals import MAXTEXT_REPO_ROOT

_CREATE_VLLM_LLM = "maxtext.inference.vllm_decode.create_vllm_llm"
_REGISTER_ADAPTER = "maxtext.integration.vllm.maxtext_vllm_adapter.register"


_CHECKPOINT = "gs://test-bucket/checkpoints/0/items"
_MAXTEXT_HF_OVERRIDES = {"architectures": ["MaxTextForCausalLM"]}


def _config(model_name="qwen3-vl-2b", **overrides):
  return pyconfig.initialize(
      ["", os.path.join(MAXTEXT_REPO_ROOT, "src", "maxtext", "configs", "base.yml")],
      model_name=model_name,
      scan_layers=False,
      max_prefill_predict_length=1024,
      max_target_length=1088,
      skip_jax_distributed_system=True,
      **overrides,
  )


def _sampling_config(strategy, temperature):
  return _config(
      decode_sampling_strategy=strategy,
      decode_sampling_temperature=temperature,
      decode_sampling_nucleus_p=0.9,
      decode_sampling_top_k=40,
  )


class CreateVllmSamplingParamsTest(unittest.TestCase):
  """vLLM sampling must follow the decode_sampling_* settings as the JetStream backend applies them."""

  def test_greedy_params_are_the_certified_ones(self):
    params = multimodal_eval.create_vllm_sampling_params(_config(), multimodal_eval.TmvpConfig())
    # The default path was certified against JetStream with exactly these parameters, and SamplingParams compares
    # every field. The end tag must stay in the output, or the answer block cannot be parsed.
    expected = SamplingParams(max_tokens=64, stop=["</answer>"], include_stop_str_in_output=True, temperature=0.0)
    self.assertEqual(params, expected)
    self.assertEqual(
        multimodal_eval.create_vllm_sampling_params(
            _config(decode_sampling_temperature=0.0), multimodal_eval.TmvpConfig()
        ),
        expected,
    )

  def test_each_strategy_forwards_only_the_filters_that_maxtext_applies(self):
    # MaxText's sampler applies top-p only for nucleus and composite, and top-k only for topk and composite. vLLM's
    # defaults, top_p=1.0 and top_k=0, turn a filter off.
    expected = {"weighted": (1.0, 0), "nucleus": (0.9, 0), "topk": (1.0, 40), "composite": (0.9, 40)}
    for strategy, (top_p, top_k) in expected.items():
      with self.subTest(strategy=strategy):
        config = _sampling_config(strategy, 0.7)
        params = multimodal_eval.create_vllm_sampling_params(config, multimodal_eval.TmvpConfig())
        self.assertAlmostEqual(params.temperature, 0.7)
        self.assertAlmostEqual(params.top_p, top_p)
        self.assertEqual(params.top_k, top_k)
        self.assertEqual((params.max_tokens, params.stop), (64, ["</answer>"]))
    self.assertEqual(
        multimodal_eval.create_vllm_sampling_params(
            _config(decode_sampling_strategy="nucleus", decode_sampling_temperature=1.0, decode_sampling_nucleus_p=1.0),
            multimodal_eval.TmvpConfig(),
        ).top_p,
        1.0,
    )

  def test_invalid_sampling_settings_are_rejected(self):
    # (overrides, the setting that the error names). MaxText's sampler also raises for these top-k values and for a
    # negative top-p. 0 < top-p <= 1 is the range that vLLM accepts, and vLLM samples greedily at temperature 0.
    cases = [
        ({"decode_sampling_strategy": "topk"}, "decode_sampling_top_k"),
        ({"decode_sampling_strategy": "composite", "decode_sampling_nucleus_p": 0.9}, "decode_sampling_top_k"),
        ({"decode_sampling_strategy": "nucleus"}, "decode_sampling_nucleus_p"),
        ({"decode_sampling_strategy": "nucleus", "decode_sampling_nucleus_p": 0.0}, "decode_sampling_nucleus_p"),
        ({"decode_sampling_strategy": "nucleus", "decode_sampling_nucleus_p": 1.5}, "decode_sampling_nucleus_p"),
        ({"decode_sampling_strategy": "composite", "decode_sampling_top_k": 40}, "decode_sampling_nucleus_p"),
        ({"decode_sampling_strategy": "weighted", "decode_sampling_temperature": 0.0}, "decode_sampling_temperature"),
    ]
    for overrides, setting in cases:
      with self.subTest(**overrides):
        with self.assertRaisesRegex(ValueError, setting):
          multimodal_eval.create_vllm_sampling_params(_config(**overrides), multimodal_eval.TmvpConfig())

  def test_unknown_strategy_is_rejected(self):
    # pyconfig rejects unknown strategies, so the config is built with replace(), which skips validation and warns
    # while it serializes the unknown value.
    with warnings.catch_warnings():
      warnings.simplefilter("ignore", UserWarning)
      config = _config().replace(decode_sampling_strategy="beam")
    with self.assertRaisesRegex(ValueError, "Unsupported decode_sampling_strategy: beam"):
      multimodal_eval.create_vllm_sampling_params(config, multimodal_eval.TmvpConfig())

  def test_nucleus_and_composite_warn_unless_the_temperature_is_one(self):
    # vLLM applies the temperature before top-p and MaxText applies it after, so their samples differ.
    for strategy, temperature in [("nucleus", 0.5), ("composite", 1.5)]:
      with self.subTest(strategy=strategy, temperature=temperature):
        config = _sampling_config(strategy, temperature)
        with self.assertLogs("absl", level="WARNING") as logs:
          multimodal_eval.create_vllm_sampling_params(config, multimodal_eval.TmvpConfig())
        self.assertRegex("\n".join(logs.output), "applies decode_sampling_temperature before top-p")

  def test_no_temperature_order_warning_when_vllm_samples_like_maxtext(self):
    for strategy, temperature in [("nucleus", 1.0), ("composite", 1.0), ("weighted", 0.5), ("topk", 0.5)]:
      with self.subTest(strategy=strategy, temperature=temperature):
        config = _sampling_config(strategy, temperature)
        with self.assertNoLogs("absl", level="WARNING"):
          multimodal_eval.create_vllm_sampling_params(config, multimodal_eval.TmvpConfig())


class VllmGeneratorEngineTest(unittest.TestCase):
  """Engine options that the scores depend on, and settings that the engine would silently ignore."""

  def test_engine_is_created_without_prefix_caching(self):
    engine_overrides = {}

    def fake_create_vllm_llm(config, **overrides):
      del config
      engine_overrides.update(overrides)
      return mock.Mock()

    config = _config(load_parameters_path=_CHECKPOINT, vllm_hf_overrides=_MAXTEXT_HF_OVERRIDES)
    with mock.patch(_CREATE_VLLM_LLM, fake_create_vllm_llm), mock.patch(_REGISTER_ADAPTER):
      multimodal_eval.VllmGenerator(config, multimodal_eval.TmvpConfig())
    # With prefix caching on, concurrent requests that share the instruction prefix generate different text.
    self.assertEqual(engine_overrides, {"enable_prefix_caching": False})

  def test_empty_load_parameters_path_with_maxtext_adapter_is_rejected(self):
    with mock.patch(_CREATE_VLLM_LLM) as create_vllm_llm, mock.patch(_REGISTER_ADAPTER):
      with self.assertRaisesRegex(ValueError, "load_parameters_path"):
        multimodal_eval.VllmGenerator(
            _config(load_parameters_path="", vllm_hf_overrides=_MAXTEXT_HF_OVERRIDES),
            multimodal_eval.TmvpConfig(),
        )
      create_vllm_llm.assert_not_called()

  def test_empty_load_parameters_path_without_maxtext_adapter_uses_auto_load_format(self):
    config = _config(load_parameters_path="", vllm_hf_overrides={})
    with mock.patch(_CREATE_VLLM_LLM) as create_vllm_llm, mock.patch(_REGISTER_ADAPTER):
      multimodal_eval.VllmGenerator(config, multimodal_eval.TmvpConfig())
      create_vllm_llm.assert_called_once_with(config, enable_prefix_caching=False, load_format="auto")

  def test_lora_enabled_is_rejected(self):
    with mock.patch(_CREATE_VLLM_LLM) as create_vllm_llm, mock.patch(_REGISTER_ADAPTER):
      with self.assertRaisesRegex(ValueError, r"lora\.enable_lora"):
        multimodal_eval.VllmGenerator(_config(lora={"enable_lora": True}), multimodal_eval.TmvpConfig())
      create_vllm_llm.assert_not_called()

  def test_multihost_vllm_is_rejected(self):
    with (
        mock.patch("jax.process_count", return_value=2),
        mock.patch(_CREATE_VLLM_LLM) as create_vllm_llm,
        mock.patch(_REGISTER_ADAPTER),
    ):
      with self.assertRaisesRegex(ValueError, "single-host|VLLM_ENABLE_V1_MULTIPROCESSING"):
        multimodal_eval.VllmGenerator(_config(), multimodal_eval.TmvpConfig())
      create_vllm_llm.assert_not_called()

  def test_ignored_or_overridden_vllm_settings_log_warnings(self):
    with mock.patch.dict(os.environ, {}, clear=False):
      os.environ.pop("HF_TOKEN", None)
      config = _config(
          enable_prefix_caching=True,
          ici_fsdp_parallelism=4,
          hf_access_token="hf_test_placeholder",
      )
      with (
          mock.patch(_CREATE_VLLM_LLM),
          mock.patch(_REGISTER_ADAPTER),
          self.assertLogs("absl", level="WARNING") as logs,
      ):
        multimodal_eval.VllmGenerator(config, multimodal_eval.TmvpConfig())
    output = "\n".join(logs.output)
    self.assertRegex(output, "enable_prefix_caching")
    self.assertRegex(output, "ici_fsdp_parallelism")
    self.assertRegex(output, "HF_TOKEN")

  def test_settings_that_do_not_reach_the_vllm_model_are_rejected(self):
    # The MaxText vLLM adapter does not receive these settings, so vLLM would evaluate the model without them. Each
    # value differs from the adapter's.
    cases = [
        {"quantization": "int8"},
        {"quantize_kvcache": True},
        {"checkpoint_is_quantized": True},
        {"dtype": "float32"},
        {"dtype_mm": "bfloat16"},
        {"matmul_precision": "highest"},
    ]
    for overrides in cases:
      (setting,) = overrides
      with self.subTest(**overrides):
        with mock.patch(_CREATE_VLLM_LLM) as create_vllm_llm, mock.patch(_REGISTER_ADAPTER):
          with self.assertRaisesRegex(ValueError, f"^{setting}.* not applied by --backend=vllm"):
            multimodal_eval.VllmGenerator(_config(**overrides), multimodal_eval.TmvpConfig())
        create_vllm_llm.assert_not_called()

  def test_checkpoint_needs_the_maxtext_architecture_override(self):
    # Without the override, vLLM ignores load_parameters_path and scores the Hugging Face checkpoint instead.
    checkpoint = "gs://test-bucket/checkpoints/0/items"
    override = "vllm_hf_overrides='{architectures: [\"MaxTextForCausalLM\"]}'"
    with mock.patch(_CREATE_VLLM_LLM) as create_vllm_llm, mock.patch(_REGISTER_ADAPTER):
      with self.assertRaisesRegex(ValueError, re.escape(override)):
        multimodal_eval.VllmGenerator(_config(load_parameters_path=checkpoint), multimodal_eval.TmvpConfig())
      create_vllm_llm.assert_not_called()

      config = _config(load_parameters_path=checkpoint, vllm_hf_overrides={"architectures": ["MaxTextForCausalLM"]})
      multimodal_eval.VllmGenerator(config, multimodal_eval.TmvpConfig())
      create_vllm_llm.assert_called_once_with(config, enable_prefix_caching=False)

  def test_multimodal_model_without_vllm_handler_is_rejected(self):
    with mock.patch(_CREATE_VLLM_LLM) as create_vllm_llm, mock.patch(_REGISTER_ADAPTER):
      with self.assertRaisesRegex(ValueError, "has no multimodal handler.*--backend=jetstream"):
        multimodal_eval.VllmGenerator(
            _config(
                model_name="gemma3-4b",
                use_multimodal=True,
                load_parameters_path=_CHECKPOINT,
                vllm_hf_overrides=_MAXTEXT_HF_OVERRIDES,
            ),
            multimodal_eval.TmvpConfig(),
        )
      create_vllm_llm.assert_not_called()

    for overrides in (
        {"model_name": "gemma3-4b", "use_multimodal": True, "load_parameters_path": "", "vllm_hf_overrides": {}},
        {
            "model_name": "gemma3-4b",
            "use_multimodal": False,
            "load_parameters_path": _CHECKPOINT,
            "vllm_hf_overrides": _MAXTEXT_HF_OVERRIDES,
        },
    ):
      with self.subTest(**overrides):
        with mock.patch(_CREATE_VLLM_LLM) as create_vllm_llm, mock.patch(_REGISTER_ADAPTER):
          multimodal_eval.VllmGenerator(_config(**overrides), multimodal_eval.TmvpConfig())
          create_vllm_llm.assert_called_once()


class _FakeLlm:
  """Stands in for vllm.LLM: records each generate call and answers every request with text derived from its prompt."""

  def __init__(self):
    self.calls = []

  def generate(self, requests, sampling_params, **kwargs):
    self.calls.append((requests, sampling_params, kwargs))
    prompts = [request["prompt"] if isinstance(request, dict) else request for request in requests]
    return [types.SimpleNamespace(outputs=[types.SimpleNamespace(text=f"answer to {prompt}")]) for prompt in prompts]


class VllmGeneratorGenerateTest(unittest.TestCase):
  """VllmGenerator.generate sends one vLLM request per example and returns the answers in input order."""

  def _generator(self, use_multimodal):
    # Skips __init__, which would start a vLLM engine.
    generator = object.__new__(multimodal_eval.VllmGenerator)
    generator.use_multimodal = use_multimodal
    generator.sampling_params = object()
    generator.llm = _FakeLlm()
    return generator

  def test_multimodal_requests_pair_each_prompt_with_its_image_in_order(self):
    generator = self._generator(use_multimodal=True)
    images = [np.zeros((8, 16, 3), dtype=np.uint8), np.ones((8, 24, 3), dtype=np.uint8)]

    answers = generator.generate(["first", "second"], images)

    ((requests, sampling_params, kwargs),) = generator.llm.calls
    self.assertEqual([sorted(request) for request in requests], [["multi_modal_data", "prompt"]] * 2)
    self.assertEqual([request["prompt"] for request in requests], ["first", "second"])
    for request, image in zip(requests, images, strict=True):
      self.assertEqual(list(request["multi_modal_data"]), ["image"])
      self.assertIs(request["multi_modal_data"]["image"], image)
    self.assertIs(sampling_params, generator.sampling_params)
    self.assertEqual(kwargs, {"use_tqdm": False})
    self.assertEqual(answers, ["answer to first", "answer to second"])

  def test_text_only_requests_are_the_plain_prompts(self):
    generator = self._generator(use_multimodal=False)

    answers = generator.generate(["first", "second"], [None, None])

    ((requests, sampling_params, kwargs),) = generator.llm.calls
    self.assertEqual(requests, ["first", "second"])
    self.assertIs(sampling_params, generator.sampling_params)
    self.assertEqual(kwargs, {"use_tqdm": False})
    self.assertEqual(answers, ["answer to first", "answer to second"])


if __name__ == "__main__":
  unittest.main()
