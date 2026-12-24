# Copyright 2026 Google LLC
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

"""Tests for the m3 vLLM serving path: `ServingSharding`, `PagedAttentionKernel`, `Qwen3Model` paged serving, `unscan`.

`tpu-inference` is not needed: the ragged paged attention kernel is replaced by
a reference implementation over a single request's contiguous cache, which is
enough to check that paged serving matches the training forward pass.
"""

from types import SimpleNamespace
from unittest import mock

from absl.testing import absltest, parameterized
from flax import nnx
import jax
import jax.numpy as jnp
from jax.sharding import PartitionSpec as P
import numpy as np

from maxtext.m3 import models as m3_models
from maxtext.m3.core import kernels
from maxtext.m3.core import sharding as m3_sharding
from maxtext.m3.core.sharding import ServingSharding, TensorType
from maxtext.m3.infra import scan as m3_scan
from maxtext.m3.models.qwen3.modeling_qwen3 import Qwen3DecoderLayer, Qwen3Model
from maxtext.m3.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLDecoderLayer, Qwen3VLModel
from tests.utils import m3_test_utils

_LAYERS = 3
_VOCAB = 256

serving_mesh = m3_test_utils.serving_mesh
reference_paged_attention = m3_test_utils.reference_paged_attention
new_caches = m3_test_utils.reference_kv_caches


def serving_config(**overrides):
  return m3_test_utils.serving_config(**{"base_num_decoder_layers": _LAYERS, **overrides})


def training_config(**overrides):
  return m3_test_utils.tiny_config(
      "qwen3-0.6b",
      attention="dot_product",
      dtype="float32",
      weight_dtype="float32",
      **{"base_num_decoder_layers": _LAYERS, **overrides},
  )


def training_mesh():
  return m3_sharding.create_mesh(devices=jax.devices()[:1])


def serve(model, tokens, chunks):
  """Runs `tokens` (one request) through the serving model in `chunks`; returns the logits of every token."""
  caches = new_caches(model.config)
  logits = []
  start = 0
  for size in chunks:
    stop = start + size
    metadata = SimpleNamespace(
        seq_lens=jnp.array([stop], jnp.int32), block_tables=None, query_start_loc=None, request_distribution=None
    )
    hidden, caches = model(
        tokens[start:stop, None],
        jnp.arange(start, stop, dtype=jnp.int32)[:, None],
        kv_caches=caches,
        attention_metadata=metadata,
    )
    logits.append(model.decoder.apply_output_head(model.token_embedder, hidden, deterministic=True)[:, 0])
    start = stop
  return jnp.concatenate(logits)


def copy_params(source, target):
  nnx.update(target, nnx.to_pure_dict(nnx.state(source, nnx.Param)))


class ServingShardingTest(parameterized.TestCase):

  @parameterized.parameters(
      ("query", ("embed", "heads", "head_dim"), P(None, ("model", "expert", "dcp"), None)),
      ("key", ("embed", "kv_heads", "head_dim"), P(None, ("model", "expert"), None)),
      ("wi_0", ("embed", "mlp"), P(None, ("attn_dp", "model", "expert", "dcp"))),
      ("token_embedder", ("vocab", "embed"), P(("model", "expert", "dcp"), None)),
      ("norm", ("norm",), P(None)),
  )
  def test_weight_specs(self, name, axes, expected):
    self.assertEqual(ServingSharding()(name, axes), expected)

  @parameterized.parameters(
      ("x", ("batch", "length", "embed"), P(("data", "attn_dp", "attn_dp_expert"), None, None)),
      ("mlp", ("batch", "length", "mlp"), P(("data", "attn_dp", "attn_dp_expert"), None, ("model", "expert", "dcp"))),
      (
          "q",
          ("batch", "length", "heads", "head_dim"),
          P(("data", "attn_dp", "attn_dp_expert"), None, ("model", "expert", "dcp"), None),
      ),
  )
  def test_activation_specs(self, name, axes, expected):
    self.assertEqual(ServingSharding()(name, axes, TensorType.ACTIVATION), expected)

  def test_axes_without_a_rule_raise(self):
    with self.assertRaisesRegex(KeyError, "No serving sharding rule for logical axis 'experts'"):
      ServingSharding()("wi", ("experts", "embed"))

  def test_specs_project_onto_a_two_axis_serving_mesh(self):
    with jax.sharding.use_abstract_mesh(serving_mesh(("data", "model")).abstract_mesh):
      self.assertEqual(ServingSharding()("wi_0", ("embed", "mlp")), P(None, "model"))

  def test_default_sharding_still_rejects_serving_axis_names(self):
    class Wrong(m3_sharding.DefaultSharding):

      def map_axis(self, axis, tensor_name, tensor_type):
        return "model"

    with self.assertRaisesRegex(ValueError, "unknown mesh axes"):
      Wrong()("w", ("embed",))

  def test_config_selects_the_strategy(self):
    self.assertIsInstance(m3_sharding.sharding_from_config(serving_config()), ServingSharding)
    self.assertIsInstance(m3_sharding.sharding_from_config(training_config()), m3_sharding.DefaultSharding)

  def test_check_mesh_accepts_serving_meshes_and_names_missing_axes(self):
    strategy = ServingSharding()
    for axes in (m3_sharding.SERVING_MESH_AXIS_NAMES, ("data", "model")):
      m3_sharding.check_mesh(serving_mesh(axes), strategy.mesh_axis_names, required=strategy.required_mesh_axes)
    with self.assertRaisesRegex(ValueError, r"lacks mesh axes \['model'\]"):
      m3_sharding.check_mesh(training_mesh(), strategy.mesh_axis_names, required=strategy.required_mesh_axes)


class PagedAttentionKernelTest(parameterized.TestCase):

  @parameterized.parameters("vllm_rpa", "vllm_batched_rpa")
  def test_attention_from_config_resolves_the_paged_kernel(self, attention):
    mesh = serving_mesh()
    kernel = kernels.attention_from_config(serving_config(attention=attention), ServingSharding(), mesh=mesh)
    self.assertEqual(kernel, kernels.PagedAttentionKernel(mesh=mesh, use_batched_rpa=attention == "vllm_batched_rpa"))
    hash(kernel)  # Static module attribute: must be hashable.

  def test_training_attention_still_resolves_an_attention_kernel(self):
    kernel = kernels.attention_from_config(training_config(), mesh=training_mesh())
    self.assertIsInstance(kernel, kernels.AttentionKernel)

  def test_sliding_window_and_soft_cap_are_read_and_overridable(self):
    config = SimpleNamespace(
        attention="vllm_rpa", attention_type="local_sliding", sliding_window_size=8, attn_logits_soft_cap=50.0
    )
    kernel = kernels.attention_from_config(config, mesh=serving_mesh())
    self.assertEqual((kernel.sliding_window, kernel.attn_logits_soft_cap), (8, 50.0))
    overridden = kernels.attention_from_config(config, mesh=serving_mesh(), sliding_window=16, attn_logits_soft_cap=30.0)
    self.assertEqual((overridden.sliding_window, overridden.attn_logits_soft_cap), (16, 30.0))

  @parameterized.parameters(
      ({"attention_type": "mla"}, "supports attention_type"),
      ({"kernel_backend": "splash"}, "kernel_backend='splash' cannot be combined"),
      ({"sa_gqa_head_stacking": True}, "sa_gqa_head_stacking=True is a Splash attention setting"),
      ({"quantization": "int8"}, "quantization='int8' is not supported"),
  )
  def test_unsupported_settings_are_refused(self, fields, message):
    config = SimpleNamespace(attention="vllm_rpa", **fields)
    with self.assertRaisesRegex(ValueError, message):
      kernels.validate_attention_config(config, mesh=serving_mesh())

  @parameterized.parameters("dcp", "pcp")
  def test_context_parallelism_is_refused(self, axis):
    mesh = SimpleNamespace(shape={"data": 1, "model": 1, axis: 2})
    with self.assertRaisesRegex(ValueError, f"context parallelism.*{axis}=2"):
      kernels.validate_attention_config(SimpleNamespace(attention="vllm_rpa"), mesh=mesh)

  def test_non_causal_paged_attention_is_refused(self):
    with self.assertRaisesRegex(ValueError, "only supports causal=True"):
      kernels.attention_from_config(serving_config(), mesh=serving_mesh(), causal=False)

  def test_layer_attention_metadata_supports_str_int_and_missing_keys(self):
    self.assertEqual(kernels.layer_attention_metadata({"layer.1": "a"}, 1), "a")
    self.assertEqual(kernels.layer_attention_metadata({1: "b"}, 1), "b")
    self.assertIsNone(kernels.layer_attention_metadata({"layer.0": "a"}, 1))
    self.assertEqual(kernels.layer_attention_metadata("shared", 1), "shared")

  def test_kernel_needs_the_serving_mesh(self):
    with self.assertRaisesRegex(ValueError, "needs the serving mesh"):
      kernels.PagedAttentionKernel(mesh=None)

  def test_call_flattens_tokens_and_forwards_cache_and_metadata(self):
    mesh = serving_mesh()
    calls = []

    def fake(*args, **kwargs):
      calls.append((args, kwargs))
      return args[1] + 1.0, args[4] + 1.0

    query = jnp.zeros((5, 1, 4, 8))
    key = value = jnp.zeros((5, 1, 2, 8))
    metadata = SimpleNamespace(seq_lens="lens", block_tables="tables", query_start_loc="loc", request_distribution="d")
    kernel = kernels.PagedAttentionKernel(mesh=mesh, sliding_window=8, attn_logits_soft_cap=30.0)
    with mock.patch.object(kernels, "_import_ragged_paged_attention", return_value=fake):
      out, cache = kernel(query, key, value, kv_cache=jnp.zeros((3,)), attention_metadata=metadata)

    self.assertLen(calls, 1)
    args, kwargs = calls[0]
    self.assertIs(args[0], mesh)
    self.assertEqual([a.shape for a in args[1:4]], [(5, 4, 8), (5, 2, 8), (5, 2, 8)])
    self.assertEqual(args[5:], ("lens", "tables", "loc", "d", None, 1.0, 8))
    self.assertEqual(kwargs, {"update_kv_cache": True, "attn_logits_soft_cap": 30.0})
    self.assertEqual(out.shape, query.shape)
    np.testing.assert_array_equal(cache, jnp.ones((3,)))

  def test_missing_serving_dependencies_are_named(self):
    with mock.patch.dict("sys.modules", {"tpu_inference.layers.common.attention_interface": None}):
      with self.assertRaisesRegex(ImportError, "tpu-post-train"):
        kernels._import_ragged_paged_attention()  # pylint: disable=protected-access


class Qwen3ServingModelTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    self.enter_context(
        mock.patch.object(kernels, "_import_ragged_paged_attention", return_value=reference_paged_attention)
    )

  def test_create_model_builds_qwen3_on_the_serving_mesh(self):
    model = m3_models.create_model(serving_config(), serving_mesh(), rngs=nnx.Rngs(0))
    self.assertIs(type(model), Qwen3Model)
    self.assertIsInstance(model.sharding, ServingSharding)
    layer = model.decoder.layers.layers[0]
    self.assertIs(type(layer), Qwen3DecoderLayer)
    self.assertIsInstance(layer.self_attention.attention_kernel, kernels.PagedAttentionKernel)
    self.assertEqual(
        layer.self_attention.query.kernel.get_metadata()["out_sharding"], P(None, ("model", "expert", "dcp"), None)
    )

  def test_training_config_still_builds_the_training_model(self):
    model = m3_models.create_model(training_config(), training_mesh(), rngs=nnx.Rngs(0))
    self.assertIs(type(model), Qwen3Model)

  def test_serving_and_training_have_identical_parameters(self):
    serving = m3_models.create_model(serving_config(), serving_mesh(), rngs=nnx.Rngs(0))
    training = m3_models.create_model(training_config(), training_mesh(), rngs=nnx.Rngs(0))
    serving_params, training_params = m3_test_utils.flat_params(serving), m3_test_utils.flat_params(training)
    self.assertEqual(
        {path: (v.shape, v.dtype) for path, v in serving_params.items()},
        {path: (v.shape, v.dtype) for path, v in training_params.items()},
    )

  def test_serving_mesh_is_required(self):
    with self.assertRaisesRegex(ValueError, r"lacks mesh axes \['model'\]"):
      m3_models.create_model(serving_config(), training_mesh(), rngs=nnx.Rngs(0))

  def test_unsupported_serving_models_are_refused(self):
    config = SimpleNamespace(model_name="qwen3-30b-a3b", attention="vllm_rpa")
    with self.assertRaisesRegex(ValueError, "does not support m3 vLLM serving"):
      m3_models.create_model(config, serving_mesh(), rngs=nnx.Rngs(0))

  @parameterized.named_parameters(
      ("prefill_only", (9,)),
      ("prefill_then_decode", (5, 1, 1, 1, 1)),
      ("chunked_prefill", (4, 3, 2)),
  )
  def test_logits_match_the_training_model(self, chunks):
    training = m3_models.create_model(training_config(), training_mesh(), rngs=nnx.Rngs(0))
    serving = m3_models.create_model(serving_config(), serving_mesh(), rngs=nnx.Rngs(1))
    copy_params(training, serving)
    tokens = jax.random.randint(jax.random.key(0), (sum(chunks),), 0, _VOCAB)

    expected = training(tokens[None], jnp.arange(tokens.shape[0], dtype=jnp.int32)[None])[0]
    actual = serve(serving, tokens, chunks)

    self.assertFalse(np.allclose(expected[0], expected[-1]))  # Positions and history matter.
    np.testing.assert_allclose(actual, expected, rtol=2e-4, atol=2e-4)

  def test_given_embeddings_replace_the_lookup(self):
    model = m3_models.create_model(serving_config(), serving_mesh(), rngs=nnx.Rngs(0))
    tokens = jnp.arange(4)
    positions = jnp.arange(4, dtype=jnp.int32)[:, None]
    metadata = SimpleNamespace(
        seq_lens=jnp.array([4], jnp.int32), block_tables=None, query_start_loc=None, request_distribution=None
    )
    expected, _ = model(tokens[:, None], positions, kv_caches=new_caches(model.config), attention_metadata=metadata)
    actual, _ = model(
        jnp.zeros((4, 1), jnp.int32),
        positions,
        kv_caches=new_caches(model.config),
        attention_metadata=metadata,
        decoder_input_embeddings=model.token_embedder(tokens[:, None]),
    )
    np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-6)

  def test_each_layer_gets_its_own_cache_and_metadata(self):
    model = m3_models.create_model(serving_config(), serving_mesh(), rngs=nnx.Rngs(0))
    num_layers = model.config.num_decoder_layers
    lens = jnp.array([2], jnp.int32)
    grouped = {
        f"layer.{i}": SimpleNamespace(seq_lens=lens, block_tables=i, query_start_loc=None, request_distribution=None)
        for i in range(num_layers)
    }
    seen = []

    def recording(*args, **kwargs):
      seen.append(args[6])
      return reference_paged_attention(*args, **kwargs)

    caches = new_caches(model.config)
    with mock.patch.object(kernels, "_import_ragged_paged_attention", return_value=recording):
      _, updated = model(
          jnp.zeros((2, 1), jnp.int32),
          jnp.arange(2, dtype=jnp.int32)[:, None],
          kv_caches=caches,
          attention_metadata=grouped,
      )
    self.assertEqual(seen, list(range(num_layers)))
    self.assertLen(updated, num_layers)
    # Layers see different inputs, so they write different keys: the caches are not shared.
    self.assertFalse(np.allclose(updated[0], updated[1]))
    self.assertTrue(all(float(jnp.abs(cache).sum()) == 0.0 for cache in caches))  # Inputs are not mutated.

  def test_cache_count_must_match_the_layers(self):
    model = m3_models.create_model(serving_config(), serving_mesh(), rngs=nnx.Rngs(0))
    with self.assertRaisesRegex(ValueError, "Got 1 KV caches for 3 decoder layers"):
      model(
          jnp.zeros((1, 1), jnp.int32),
          jnp.zeros((1, 1), jnp.int32),
          kv_caches=new_caches(model.config)[:1],
          attention_metadata=None,
      )

  def test_scanned_layers_must_be_unscanned_first(self):
    model = m3_models.create_model(serving_config(), serving_mesh(), rngs=nnx.Rngs(0))
    model = m3_scan.apply_scan(model, param_scan_axis=1)
    with self.assertRaisesRegex(ValueError, "Unscan the model after loading"):
      model(
          jnp.zeros((1, 1), jnp.int32),
          jnp.zeros((1, 1), jnp.int32),
          kv_caches=new_caches(model.config),
          attention_metadata=None,
      )

  def test_serving_step_does_not_change_model_state(self):
    model = m3_models.create_model(serving_config(), serving_mesh(), rngs=nnx.Rngs(0))
    before = nnx.to_pure_dict(nnx.state(model))
    serve(model, jnp.arange(3), (2, 1))
    after = nnx.to_pure_dict(nnx.state(model))
    jax.tree.map(np.testing.assert_array_equal, before, after)


class Qwen3VLServingModelTest(parameterized.TestCase):
  """Tests Qwen3-VL paged-cache serving construction, parity, and DeepStack validation."""

  def setUp(self):
    super().setUp()
    self.enter_context(
        mock.patch.object(kernels, "_import_ragged_paged_attention", return_value=reference_paged_attention)
    )

  def _serving_config(self, **overrides):
    return m3_test_utils.serving_config("qwen3-vl-2b", **{"base_num_decoder_layers": _LAYERS, **overrides})

  def _training_config(self, **overrides):
    return m3_test_utils.tiny_config(
        "qwen3-vl-2b",
        attention="dot_product",
        dtype="float32",
        weight_dtype="float32",
        **{"base_num_decoder_layers": _LAYERS, **overrides},
    )

  def test_create_model_builds_qwen3_vl_on_the_serving_mesh(self):
    model = m3_models.create_model(self._serving_config(use_multimodal=True), serving_mesh(), rngs=nnx.Rngs(0))
    self.assertIs(type(model), Qwen3VLModel)
    self.assertIsInstance(model.sharding, ServingSharding)
    layer = model.decoder.layers.layers[0]
    self.assertIs(type(layer), Qwen3VLDecoderLayer)
    self.assertIsInstance(layer.self_attention.attention_kernel, kernels.PagedAttentionKernel)
    attn = layer.self_attention
    for var, spec in (
        (attn.query.kernel, P(None, ("model", "expert", "dcp"), None)),
        (attn.key.kernel, P(None, ("model", "expert"), None)),
        (attn.value.kernel, P(None, ("model", "expert"), None)),
        (attn.out.kernel, P(("model", "expert", "dcp"), None, None)),
        (attn.query_norm.scale, P(None)),
        (attn.key_norm.scale, P(None)),
    ):
      self.assertEqual(var.get_metadata()["out_sharding"], spec)
      self.assertFalse(var.get_metadata().get("eager_sharding"))

  def test_serving_and_training_have_identical_parameters(self):
    serving = m3_models.create_model(self._serving_config(use_multimodal=True), serving_mesh(), rngs=nnx.Rngs(0))
    training = m3_models.create_model(self._training_config(use_multimodal=True), training_mesh(), rngs=nnx.Rngs(0))
    serving_params, training_params = m3_test_utils.flat_params(serving), m3_test_utils.flat_params(training)
    self.assertEqual(
        {path: (v.shape, v.dtype) for path, v in serving_params.items()},
        {path: (v.shape, v.dtype) for path, v in training_params.items()},
    )

  def test_serving_mesh_is_required(self):
    with self.assertRaisesRegex(ValueError, r"lacks mesh axes \['model'\]"):
      m3_models.create_model(self._serving_config(), training_mesh(), rngs=nnx.Rngs(0))

  @parameterized.named_parameters(
      ("prefill_only", (9,)),
      ("prefill_then_decode", (5, 1, 1, 1, 1)),
      ("chunked_prefill", (4, 3, 2)),
  )
  def test_text_logits_match_the_training_model(self, chunks):
    training = m3_models.create_model(self._training_config(), training_mesh(), rngs=nnx.Rngs(0))
    serving = m3_models.create_model(self._serving_config(), serving_mesh(), rngs=nnx.Rngs(1))
    copy_params(training, serving)
    tokens = jax.random.randint(jax.random.key(0), (sum(chunks),), 0, _VOCAB)

    expected = training(tokens[None], jnp.arange(tokens.shape[0], dtype=jnp.int32)[None])[0]
    actual = serve(serving, tokens, chunks)

    self.assertFalse(np.allclose(expected[0], expected[-1]))
    np.testing.assert_allclose(actual, expected, rtol=2e-4, atol=2e-4)

  @parameterized.named_parameters(
      ("prefill_only", (6,)),
      ("prefill_then_decode", (4, 1, 1)),
      ("chunked_prefill", (2, 2, 2)),
  )
  def test_multimodal_logits_match_training_with_mrope_and_deepstack(self, chunks):
    training = m3_models.create_model(self._training_config(use_multimodal=True), training_mesh(), rngs=nnx.Rngs(0))
    serving = m3_models.create_model(self._serving_config(use_multimodal=True), serving_mesh(), rngs=nnx.Rngs(1))
    copy_params(training, serving)

    # 32x64 with patch_size=16 and spatial_merge_size=2 produces 2 merged visual tokens, split across chunks (2, 2, 2).
    images = jax.random.normal(jax.random.key(2), (1, 3, 2, 32, 64), dtype=jnp.float32)
    tokens = jnp.array([5, 151655, 151655, 12, 7, 3], dtype=jnp.int32)
    positions_3d = jnp.array(
        [[[0, 0, 0], [1, 1, 1], [1, 1, 2], [2, 2, 2], [3, 3, 3], [4, 4, 4]]],
        dtype=jnp.int32,
    )
    expected = training(tokens[None], positions_3d, encoder_images=images)[0]

    image_embeds, deep_feats = serving.vision_encoder(input_images=images, deterministic=True)
    self.assertEqual(image_embeds.shape[:2], (1, 2))
    self.assertLen(deep_feats, 1)
    embeds = serving.token_embedder(tokens[:, None])
    embeds = embeds.at[1:3, 0].set(image_embeds[0].astype(embeds.dtype))
    ds_mask = jnp.array([False, True, True, False, False, False])[:, None]
    # Fill masked-out rows with a non-zero sentinel so ignoring `deepstack_visual_mask` corrupts outputs.
    ds_layer = jnp.full_like(embeds, 5.0).at[1:3, 0].set(deep_feats[0][0].astype(embeds.dtype))

    caches = new_caches(serving.config)
    logits = []
    start = 0
    for size in chunks:
      stop = start + size
      metadata = SimpleNamespace(
          seq_lens=jnp.array([stop], jnp.int32), block_tables=None, query_start_loc=None, request_distribution=None
      )
      hidden, caches = serving(
          jnp.zeros((size, 1), dtype=jnp.int32),
          positions_3d[0, start:stop, None, :],
          kv_caches=caches,
          attention_metadata=metadata,
          decoder_input_embeddings=embeds[start:stop],
          deepstack_visual_embeds=[ds_layer[start:stop]],
          deepstack_visual_mask=ds_mask[start:stop],
      )
      logits.append(serving.decoder.apply_output_head(serving.token_embedder, hidden, deterministic=True)[:, 0])
      start = stop
    actual = jnp.concatenate(logits)
    np.testing.assert_allclose(actual, expected, rtol=2e-4, atol=2e-4)
    if len(chunks) == 1:
      full_meta = SimpleNamespace(
          seq_lens=jnp.array([tokens.shape[0]], jnp.int32),
          block_tables=None,
          query_start_loc=None,
          request_distribution=None,
      )
      no_ds_hidden, _ = serving(
          jnp.zeros((tokens.shape[0], 1), dtype=jnp.int32),
          positions_3d[0, :, None, :],
          kv_caches=new_caches(serving.config),
          attention_metadata=full_meta,
          decoder_input_embeddings=embeds,
      )
      no_ds = serving.decoder.apply_output_head(serving.token_embedder, no_ds_hidden, deterministic=True)[:, 0]
      np.testing.assert_allclose(no_ds[0], actual[0], rtol=1e-5, atol=1e-5)
      self.assertFalse(np.allclose(no_ds[1:], actual[1:]))

  def test_deepstack_validation_errors(self):
    model = m3_models.create_model(self._serving_config(use_multimodal=True), serving_mesh(), rngs=nnx.Rngs(0))
    tokens = jnp.zeros((2, 1), dtype=jnp.int32)
    ds = [jnp.zeros((2, 1, model.config.emb_dim), dtype=jnp.float32)]
    mask = jnp.ones((2, 1), dtype=bool)
    with self.assertRaisesRegex(ValueError, "deepstack_visual_mask is required"):
      model(tokens, deepstack_visual_embeds=ds)
    with self.assertRaisesRegex(ValueError, "Cannot pass both precomputed deepstack_visual_embeds"):
      model(
          tokens,
          encoder_images=jnp.zeros((1, 3, 2, 32, 32), dtype=jnp.float32),
          deepstack_visual_embeds=ds,
          deepstack_visual_mask=mask,
      )
    with self.assertRaisesRegex(ValueError, "Cannot pass both precomputed deepstack_visual_embeds"):
      model(
          tokens,
          encoder_videos=jnp.zeros((1, 3, 2, 32, 32), dtype=jnp.float32),
          deepstack_visual_embeds=ds,
          deepstack_visual_mask=mask,
      )
    with self.assertRaisesRegex(ValueError, "Cannot pass both precomputed decoder_input_embeddings"):
      model(
          tokens,
          encoder_images=jnp.zeros((1, 3, 2, 32, 32), dtype=jnp.float32),
          decoder_input_embeddings=jnp.zeros((2, 1, model.config.emb_dim), dtype=jnp.float32),
      )

  def test_kv_cache_and_config_mismatch_errors(self):
    serving = m3_models.create_model(self._serving_config(), serving_mesh(), rngs=nnx.Rngs(0))
    training = m3_models.create_model(self._training_config(), training_mesh(), rngs=nnx.Rngs(1))
    tokens = jnp.zeros((1, 1), jnp.int32)
    positions = jnp.zeros((1, 1), jnp.int32)
    with self.assertRaisesRegex(ValueError, "paged-attention serving config requires kv_cache"):
      serving(tokens, positions)
    with self.assertRaisesRegex(ValueError, "kv_cache requires a paged-attention serving config"):
      training(tokens, positions, kv_caches=new_caches(serving.config), attention_metadata=None)

  def test_cache_count_must_match_the_layers(self):
    model = m3_models.create_model(self._serving_config(), serving_mesh(), rngs=nnx.Rngs(0))
    with self.assertRaisesRegex(ValueError, "Got 1 KV caches for 3 decoder layers"):
      model(
          jnp.zeros((1, 1), jnp.int32),
          jnp.zeros((1, 1), jnp.int32),
          kv_caches=new_caches(model.config)[:1],
          attention_metadata=None,
      )


class UnscanTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    self.enter_context(
        mock.patch.object(kernels, "_import_ragged_paged_attention", return_value=reference_paged_attention)
    )

  def _models(self, param_scan_axis):
    """An unscanned model, a scanned model holding the same weights, and an abstract unscanned twin."""
    mesh = serving_mesh()
    config = serving_config(param_scan_axis=param_scan_axis)
    original = m3_models.create_model(config, mesh, rngs=nnx.Rngs(0))
    scanned = m3_scan.apply_scan(m3_models.create_model(config, mesh, rngs=nnx.Rngs(1)), param_scan_axis=param_scan_axis)
    stacked = {}
    for path, value in m3_test_utils.flat_params(original).items():
      if path[:3] == ("decoder", "layers", "layers"):
        stacked.setdefault(("decoder", "layers") + path[4:], []).append(value)
    for path, variable in nnx.to_flat_state(nnx.state(scanned, nnx.Param)):
      if path in stacked:
        variable.set_value(jnp.stack(stacked[path], axis=min(param_scan_axis, stacked[path][0].ndim)))
      else:
        variable.set_value(m3_test_utils.flat_params(original)[path])
    abstract = nnx.eval_shape(lambda: m3_models.create_model(config, mesh, rngs=nnx.Rngs(2)))
    return original, scanned, abstract

  @parameterized.parameters(0, 1)
  def test_unscan_restores_the_per_layer_parameters(self, param_scan_axis):
    original, scanned, abstract = self._models(param_scan_axis)
    self.assertIsInstance(scanned.decoder.layers, m3_scan.ScannedLayers)

    unscanned = m3_scan.unscan(scanned, abstract)

    self.assertIs(unscanned, abstract)
    self.assertIsInstance(unscanned.decoder.layers, nnx.Sequential)
    expected, actual = m3_test_utils.flat_params(original), m3_test_utils.flat_params(unscanned)
    self.assertEqual(set(actual), set(expected))
    for path, value in expected.items():
      np.testing.assert_array_equal(actual[path], value, err_msg=str(path))

  def test_unscanned_model_serves_like_the_original(self):
    original, scanned, abstract = self._models(1)
    unscanned = m3_scan.unscan(scanned, abstract)
    tokens = jnp.arange(5)
    np.testing.assert_allclose(serve(unscanned, tokens, (3, 1, 1)), serve(original, tokens, (3, 1, 1)), rtol=1e-6)

  def test_mismatched_twin_is_refused(self):
    _, scanned, _ = self._models(1)
    mesh = serving_mesh()
    other = nnx.eval_shape(
        lambda: m3_models.create_model(serving_config(base_num_decoder_layers=2), mesh, rngs=nnx.Rngs(0))
    )
    with self.assertRaisesRegex(ValueError, "Cannot unscan: state at decoder/layers/layers"):
      m3_scan.unscan(scanned, other)

  def test_unscan_free_source_deletes_stacked_buffers(self):
    original, scanned, abstract = self._models(1)
    stacked_arrays = [v[...] for _, v in nnx.to_flat_state(nnx.state(scanned.decoder.layers, nnx.Param))]
    unscanned = m3_scan.unscan(scanned, abstract, free_source=True)
    self.assertTrue(all(a.is_deleted() for a in stacked_arrays))
    expected, actual = m3_test_utils.flat_params(original), m3_test_utils.flat_params(unscanned)
    for path, value in expected.items():
      np.testing.assert_array_equal(actual[path], value, err_msg=str(path))

  def test_model_without_scanned_layers_is_copied_as_is(self):
    original, _, abstract = self._models(1)
    unscanned = m3_scan.unscan(original, abstract)
    expected, actual = m3_test_utils.flat_params(original), m3_test_utils.flat_params(unscanned)
    for path, value in expected.items():
      np.testing.assert_array_equal(actual[path], value, err_msg=str(path))


if __name__ == "__main__":
  absltest.main()
