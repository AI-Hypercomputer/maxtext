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

"""Unit tests for vllm_decode helpers."""

import types
import unittest

from flax import nnx
import jax
from jax import numpy as jnp
from jax.sharding import Mesh
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec
from tests.utils import cpu_mesh_child
import pytest

pytest.importorskip("vllm")
pytest.importorskip("tunix")

pytestmark = pytest.mark.post_training

import numpy as np
import torch
from unittest import mock

from maxtext.common.common_types import MODEL_MODE_AUTOREGRESSIVE
from maxtext.inference import vllm_decode
from maxtext.inference.vllm_decode import build_chat_messages
from maxtext.integration.vllm.maxtext_vllm_adapter import adapter as adapter_lib
from maxtext.integration.vllm.maxtext_vllm_adapter.adapter import MaxTextForCausalLM
from maxtext.integration.vllm.maxtext_vllm_adapter.multimodal import get_multimodal_handler
from maxtext.m3.core import kernels as m3_kernels
from maxtext.m3.infra import scan as m3_scan
from maxtext.m3.models.qwen3.modeling_qwen3 import Qwen3Model
from maxtext.m3.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLModel
from maxtext.utils import model_creation_utils
from tests.utils import m3_test_utils


def _config(prompt: str, system_prompt: str, use_multimodal: bool = False, image_path: str = ""):
  return types.SimpleNamespace(
      prompt=prompt,
      system_prompt=system_prompt,
      use_multimodal=use_multimodal,
      image_path=image_path,
  )


class BuildChatMessagesTest(unittest.TestCase):
  """Chat-message construction for the vllm_decode CLI."""

  def test_user_only_when_no_system_prompt(self):
    messages = build_chat_messages(_config("What is 2+2?", ""))
    self.assertEqual(messages, [{"role": "user", "content": "What is 2+2?"}])

  def test_system_prompt_prepended(self):
    messages = build_chat_messages(_config("Who was Albert Einstein?", "You are a helpful assistant."))
    self.assertEqual(
        messages,
        [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "Who was Albert Einstein?"},
        ],
    )


class MultimodalHandlerTest(unittest.TestCase):
  """Model-family selection for vLLM multimodal handling."""

  def test_handler_selection(self):
    handler = get_multimodal_handler("qwen3-vl-2b")

    self.assertIsNotNone(handler)
    self.assertEqual(handler.placeholder_token_ids(types.SimpleNamespace(image_token_id=42)), [42])
    self.assertIsNone(get_multimodal_handler("qwen3-30b-a3b"))


class MultimodalChatMessagesTest(unittest.TestCase):
  """Multimodal chat-message construction for the vllm_decode CLI."""

  def test_multimodal_content_contains_one_item_per_image(self):
    messages = build_chat_messages(_config("Compare these.", "", True, "first.jpg,second.jpg"))
    self.assertEqual(
        messages,
        [
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "image"},
                    {"type": "text", "text": "Compare these."},
                ],
            }
        ],
    )


class MropeInputPositionsTest(unittest.TestCase):
  """Verify get_mrope_input_positions returns correct NumPy array."""

  def test_mrope_input_positions_returns_numpy_array(self):
    model = object.__new__(MaxTextForCausalLM)
    tokens = [10, 20, 30, 40, 50]
    positions, delta = model.get_mrope_input_positions(tokens)
    self.assertIsInstance(positions, np.ndarray)
    self.assertEqual(delta, 0)
    self.assertEqual(positions.shape, (3, 5))
    self.assertEqual(positions.dtype, np.int32)
    for dim in range(3):
      np.testing.assert_array_equal(positions[dim], np.arange(5, dtype=np.int32))

  def test_mrope_input_positions_varying_lengths(self):
    model = object.__new__(MaxTextForCausalLM)
    for length in [1, 10, 128]:
      positions, delta = model.get_mrope_input_positions(list(range(length)))
      self.assertEqual(positions.shape, (3, length))
      self.assertEqual(delta, 0)
      for dim in range(3):
        np.testing.assert_array_equal(positions[dim], np.arange(length, dtype=np.int32))


def _build_vllm_wrapper(mesh: Mesh, decoder: nnx.Module) -> MaxTextForCausalLM:
  """Constructs a minimal MaxTextForCausalLM wrapper for unit testing."""
  cfg = types.SimpleNamespace(dtype=jnp.float32, logical_axis_rules=(), use_m3_model=False)
  wrapper = object.__new__(MaxTextForCausalLM)
  object.__setattr__(wrapper, "model", decoder)
  object.__setattr__(wrapper, "mesh", mesh)
  object.__setattr__(wrapper, "maxtext_config", cfg)
  object.__setattr__(wrapper, "model_mode", "autoregressive")
  object.__setattr__(wrapper, "num_deepstack_layers", 0)
  return wrapper


def _run_expert_indices_replication_check():
  """Asserts MaxTextForCausalLM replicates sharded expert_indices over mesh."""
  devices = np.array(jax.devices())
  assert len(devices) >= 2, f"Expected >= 2 devices, got {len(devices)}"
  mesh = Mesh(devices, ("data",))
  num_tokens = len(devices) * 2

  class _ShardedExpertsDecoder(nnx.Module):
    """Stub decoder returning token-sharded expert_indices."""

    def __call__(self, decoder_input_tokens, **kwargs):
      del kwargs
      tokens = decoder_input_tokens[:, 0]
      hidden = jnp.zeros((tokens.shape[0], 1, 8), dtype=jnp.float32)
      kv_caches = [jnp.zeros((2, 4), dtype=jnp.float32)]
      expert_indices = jnp.stack([tokens, tokens + 100], axis=-1)[None, :, :]
      expert_indices = jax.lax.with_sharding_constraint(
          expert_indices,
          NamedSharding(mesh, PartitionSpec(None, "data", None)),
      )
      return hidden, kv_caches, expert_indices

  wrapper = _build_vllm_wrapper(mesh, _ShardedExpertsDecoder())
  input_ids = jax.device_put(
      jnp.arange(num_tokens, dtype=jnp.int32),
      NamedSharding(mesh, PartitionSpec("data")),
  )
  positions = jnp.arange(num_tokens, dtype=jnp.int32)
  kv_caches = [jnp.zeros((2, 4), dtype=jnp.float32)]

  @jax.jit
  def _step(kvc, ids, pos):
    return wrapper(kvc, ids, types.SimpleNamespace(input_positions=pos))

  _, hidden, _, expert_indices = _step(kv_caches, input_ids, positions)

  expected_tokens = np.arange(num_tokens, dtype=jnp.int32)
  expected_pairs = np.stack([expected_tokens, expected_tokens + 100], axis=-1)
  expected_indices = expected_pairs[None, :, :]
  assert hidden.shape == (num_tokens, 8), f"Unexpected shape: {hidden.shape}"
  assert expert_indices is not None
  sharding = expert_indices.sharding
  assert sharding.is_fully_replicated, f"Expected replicated, got {sharding}"
  np.testing.assert_array_equal(np.asarray(expert_indices), expected_indices)


_PHASES = {"replication": _run_expert_indices_replication_check}


class RoutedExpertsReplicationTest(unittest.TestCase):
  """Verify MaxTextForCausalLM replicates expert_indices across the mesh."""

  def test_expert_indices_are_replicated_across_mesh(self):
    if len(jax.devices()) >= 2:
      _run_expert_indices_replication_check()
    else:
      cpu_mesh_child.run_phase(__file__, "replication", _PHASES, num_devices=2)

  def test_none_expert_indices_passthrough(self):
    mesh = Mesh(np.array(jax.devices()), ("data",))

    class _NoExpertsDecoder(nnx.Module):
      """Stub decoder returning no expert_indices (2-tuple or None 3-tuple)."""

      def __init__(self, three_tuple: bool):
        self.three_tuple = three_tuple

      def __call__(self, decoder_input_tokens, **kwargs):
        del kwargs
        num_toks = decoder_input_tokens.shape[0]
        hidden = jnp.zeros((num_toks, 1, 8), dtype=jnp.float32)
        kv = [jnp.zeros((2, 4), dtype=jnp.float32)]
        return (hidden, kv, None) if self.three_tuple else (hidden, kv)

    for three_tuple in (False, True):
      wrapper = _build_vllm_wrapper(mesh, _NoExpertsDecoder(three_tuple))
      _, hidden, _, expert_indices = wrapper(
          [jnp.zeros((2, 4), dtype=jnp.float32)],
          jnp.arange(4, dtype=jnp.int32),
          types.SimpleNamespace(input_positions=jnp.arange(4, dtype=jnp.int32)),
      )
      self.assertEqual(hidden.shape, (4, 8))
      self.assertIsNone(expert_indices)


class M3ServingAdapterTest(unittest.TestCase):
  """`use_m3_model=true`: the adapter serves the m3 model."""

  def setUp(self):
    super().setUp()
    patcher = mock.patch.object(
        m3_kernels, "_import_ragged_paged_attention", return_value=m3_test_utils.reference_paged_attention
    )
    patcher.start()
    self.addCleanup(patcher.stop)
    self.mesh = m3_test_utils.serving_mesh()

  def _wrapper(self, config):
    model = model_creation_utils.create_model(config, self.mesh, model_mode=MODEL_MODE_AUTOREGRESSIVE, rngs=nnx.Rngs(0))
    model = adapter_lib.unscan_m3_model(model, self.mesh, MODEL_MODE_AUTOREGRESSIVE)
    wrapper = _build_vllm_wrapper(self.mesh, model)
    object.__setattr__(wrapper, "maxtext_config", config)
    return wrapper

  def _step(self, wrapper, start, stop, caches):
    """Runs tokens `[start, stop)` of one request through the wrapper; returns the caches and the logits."""
    metadata = types.SimpleNamespace(
        input_positions=jnp.arange(start, stop, dtype=jnp.int32),
        seq_lens=jnp.array([stop], jnp.int32),
        block_tables=None,
        query_start_loc=None,
        request_distribution=None,
    )
    # The tpu-inference runner also passes arguments the m3 serving model has no use for.
    caches, hidden, aux, expert_indices = wrapper(
        caches, jnp.arange(start, stop, dtype=jnp.int32), metadata, None, None, None, lora_metadata=None
    )
    self.assertEqual(aux, [])
    self.assertIsNone(expert_indices)
    return caches, wrapper.compute_logits(hidden)

  def test_step_and_logits_use_the_m3_serving_model(self):
    config = m3_test_utils.serving_config()
    wrapper = self._wrapper(config)
    self.assertIs(type(wrapper.model), Qwen3Model)

    caches = m3_test_utils.reference_kv_caches(config)
    caches, prefill_logits = self._step(wrapper, 0, 3, caches)
    caches, decode_logits = self._step(wrapper, 3, 4, caches)
    self.assertEqual(len(caches), config.num_decoder_layers)
    self.assertEqual(prefill_logits.shape, (3, config.vocab_size))
    self.assertEqual(decode_logits.shape, (1, config.vocab_size))

    _, all_at_once = self._step(wrapper, 0, 4, m3_test_utils.reference_kv_caches(config))
    np.testing.assert_allclose(np.concatenate([prefill_logits, decode_logits]), all_at_once, rtol=2e-4, atol=2e-4)

  def test_token_embedding_hooks(self):
    config = m3_test_utils.serving_config()
    wrapper = self._wrapper(config)
    ids = jnp.arange(4, dtype=jnp.int32)
    self.assertEqual(wrapper.get_input_embeddings().shape, (config.vocab_size, config.emb_dim))
    self.assertEqual(wrapper.embed_input_ids(ids).shape, (4, config.emb_dim))

  def test_scanned_model_is_unscanned_and_serves_the_same(self):
    unscanned_config = m3_test_utils.serving_config()
    scanned_config = m3_test_utils.serving_config(scan_layers=True)
    scanned = model_creation_utils.create_model(
        scanned_config, self.mesh, model_mode=MODEL_MODE_AUTOREGRESSIVE, rngs=nnx.Rngs(0)
    )
    self.assertIsInstance(scanned.decoder.layers, m3_scan.ScannedLayers)

    wrapper = self._wrapper(scanned_config)
    reference = self._wrapper(unscanned_config)  # Same seed, so the same weights before stacking.
    self.assertIsInstance(wrapper.model.decoder.layers, nnx.Sequential)
    self.assertFalse(wrapper.model.config.scan_layers)

    _, logits = self._step(wrapper, 0, 4, m3_test_utils.reference_kv_caches(scanned_config))
    _, expected = self._step(reference, 0, 4, m3_test_utils.reference_kv_caches(unscanned_config))
    np.testing.assert_allclose(logits, expected, rtol=1e-6, atol=1e-6)

  def test_kv_head_padding_is_refused(self):
    hf_config = types.SimpleNamespace(num_key_value_heads=2, intermediate_size=128)
    vllm_config = types.SimpleNamespace(
        additional_config={"maxtext_config": {"model_name": "qwen3-0.6b", "use_m3_model": True}},
        load_config=types.SimpleNamespace(load_format="dummy"),
        sharding_config=types.SimpleNamespace(tp_size=4, expert_size=1, attn_dp_size=1, attn_dp_expert_size=1),
        model_config=types.SimpleNamespace(hf_config=hf_config),
        parallel_config=types.SimpleNamespace(enable_expert_parallel=False),
    )
    with self.assertRaisesRegex(ValueError, "use_m3_model=True does not support padding num_kv_heads"):
      adapter_lib.generate_maxtext_config(vllm_config)

  def test_qwen3_vl_multimodal_forwards_deepstack_and_mrope(self):
    config = m3_test_utils.serving_config("qwen3-vl-2b", use_multimodal=True)
    wrapper = self._wrapper(config)
    self.assertIs(type(wrapper.model), Qwen3VLModel)
    handler = get_multimodal_handler("qwen3-vl-2b")
    object.__setattr__(wrapper, "multimodal_handler", handler)
    object.__setattr__(wrapper, "num_deepstack_layers", handler.num_deepstack_layers(config))

    patch_dim = config.num_channels_for_vit * config.temporal_patch_size_for_vit * config.patch_size_for_vit**2
    pixel_values = torch.randn(4, patch_dim, dtype=torch.float32, generator=torch.Generator().manual_seed(0))
    mm_embeds = wrapper.embed_multimodal(pixel_values=pixel_values, image_grid_thw=np.array([[1, 2, 2]], dtype=np.int32))
    self.assertEqual(len(mm_embeds), 1)
    self.assertEqual(mm_embeds[0].shape, (1, config.emb_dim * 2))

    # 4 tokens make `positions_3d` non-square (3, 4) so a missing transpose fails on shape as well as value.
    input_ids = jnp.array([5, 151655, 7, 9], dtype=jnp.int32)
    packed_embeds = wrapper.embed_input_ids(input_ids).at[1].set(mm_embeds[0][0])
    # Boost the deepstack slice so forwarding vs dropping it cannot be hidden by small random weights.
    packed_embeds = packed_embeds.at[1, config.emb_dim :].add(5.0)
    zero_ds_embeds = packed_embeds.at[:, config.emb_dim :].set(0.0)
    positions_3d = jnp.array([[0, 1, 2, 3], [0, 1, 2, 3], [0, 2, 2, 3]], dtype=jnp.int32)
    metadata = types.SimpleNamespace(
        input_positions=positions_3d,
        seq_lens=jnp.array([4], jnp.int32),
        block_tables=None,
        query_start_loc=None,
        request_distribution=None,
    )
    _, hidden_with_ds, aux, expert_indices = wrapper(
        m3_test_utils.reference_kv_caches(config), None, metadata, inputs_embeds=packed_embeds
    )
    _, hidden_no_ds, _, _ = wrapper(
        m3_test_utils.reference_kv_caches(config), None, metadata, inputs_embeds=zero_ds_embeds
    )
    expected_hidden, _ = wrapper.model(
        jnp.zeros((input_ids.shape[0], 1), dtype=jnp.int32),
        positions_3d.T[:, None, :],
        kv_caches=m3_test_utils.reference_kv_caches(config),
        attention_metadata=metadata,
        decoder_input_embeddings=packed_embeds[:, None, : config.emb_dim],
        deepstack_visual_embeds=[packed_embeds[:, None, config.emb_dim :]],
        deepstack_visual_mask=jnp.array([[False], [True], [False], [False]]),
    )
    self.assertEqual(aux, [])
    self.assertIsNone(expert_indices)
    self.assertEqual(wrapper.compute_logits(hidden_with_ds).shape, (4, config.vocab_size))
    np.testing.assert_allclose(hidden_with_ds, expected_hidden[:, 0], rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(hidden_with_ds[0], hidden_no_ds[0], rtol=1e-5, atol=1e-5)
    self.assertFalse(np.allclose(hidden_with_ds[1:], hidden_no_ds[1:]))


class CreateVllmLlmTest(unittest.TestCase):
  """`create_vllm_llm` tells the adapter which model implementation to build."""

  def _maxtext_config(self, use_m3_model):
    config = m3_test_utils.tiny_config("qwen3-0.6b", use_m3=use_m3_model)
    with mock.patch.object(vllm_decode, "LLM") as llm:
      vllm_decode.create_vllm_llm(config)
    return llm.call_args.kwargs["additional_config"]["maxtext_config"]

  def test_use_m3_model_reaches_the_adapter(self):
    self.assertTrue(self._maxtext_config(True)["use_m3_model"])
    self.assertFalse(self._maxtext_config(False)["use_m3_model"])


class DecodeWithVllmTest(unittest.TestCase):
  """`decode_with_vllm` stops at every EOS id of the generation config."""

  def _stop_token_ids(self, generation_config):
    """Runs `decode_with_vllm` on a fake engine and returns the stop_token_ids it passes to vLLM."""
    config = m3_test_utils.tiny_config("qwen3-0.6b", use_m3=False)
    llm = mock.MagicMock()
    llm.llm_engine.model_config.try_get_generation_config.return_value = generation_config
    tokenizer = mock.MagicMock()
    tokenizer.encode.return_value = [0] * 4
    with (
        mock.patch.object(vllm_decode, "create_vllm_llm", return_value=llm),
        mock.patch.object(vllm_decode.transformers.AutoTokenizer, "from_pretrained", return_value=tokenizer),
    ):
      vllm_decode.decode_with_vllm(config)
    return llm.generate.call_args.args[1].stop_token_ids

  def test_generation_config_eos_ids_are_stop_tokens(self):
    # Gemma ends a chat turn with <end_of_turn> (106), which only the generation config lists.
    self.assertEqual(self._stop_token_ids({"eos_token_id": [1, 106]}), [1, 106])
    self.assertEqual(self._stop_token_ids({"eos_token_id": 2}), [2])
    self.assertEqual(self._stop_token_ids({}), [])


if __name__ == "__main__":
  cpu_mesh_child.main(_PHASES)
