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

from maxtext.common.common_types import MultimodalInput
from maxtext.m3 import models as m3_models
from maxtext.m3.core import kernels
from maxtext.m3.core import sharding as m3_sharding
from maxtext.m3.core.sharding import ServingSharding, TensorType
from maxtext.m3.infra import scan as m3_scan
from maxtext.m3.models.qwen3.modeling_qwen3 import Qwen3DecoderLayer, Qwen3Model
from maxtext.m3.models.qwen3_vl import modeling_qwen3_vl
from maxtext.m3.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLDecoderLayer
from maxtext.m3.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLModel
from maxtext.utils import model_creation_utils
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

    expected = training(tokens[None], jnp.arange(tokens.shape[0], dtype=jnp.int32)[None]).logits[0]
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


def _qwen3_vl_serving_config(**overrides):
  return m3_test_utils.serving_config("qwen3-vl-2b", **{"base_num_decoder_layers": _LAYERS, **overrides})


def _qwen3_vl_training_config(**overrides):
  return m3_test_utils.tiny_config(
      "qwen3-vl-2b",
      attention="dot_product",
      dtype="float32",
      weight_dtype="float32",
      **{"base_num_decoder_layers": _LAYERS, **overrides},
  )


def _abstract_kv_caches(config, max_tokens: int = 16) -> list[jax.ShapeDtypeStruct]:
  shape = (max_tokens, config.num_kv_heads, 2, config.head_dim)
  return [jax.ShapeDtypeStruct(shape, jnp.dtype(config.dtype)) for _ in range(config.num_decoder_layers)]


def _serving_specs():
  return (
      ("query", P(None, ("model", "expert", "dcp"), None)),
      ("key", P(None, ("model", "expert"), None)),
      ("value", P(None, ("model", "expert"), None)),
      ("out", P(("model", "expert", "dcp"), None, None)),
  )


def _copy_params_to_mesh(source, target, mesh):
  sharding = jax.sharding.NamedSharding(mesh, P())
  pure = nnx.to_pure_dict(nnx.state(source, nnx.Param))
  nnx.update(target, jax.tree.map(lambda x: jax.device_put(np.asarray(x), sharding), pure))


class Qwen3VLServingParityTest(parameterized.TestCase):
  """Tests Qwen3-VL paged-cache serving parity against training with cached jitted references."""

  @classmethod
  def setUpClass(cls):
    """Builds shared text and multimodal serving models and reference logits."""
    super().setUpClass()
    cls.enterClassContext(
        mock.patch.object(kernels, "_import_ragged_paged_attention", return_value=reference_paged_attention)
    )
    cls._s_mesh = serving_mesh()
    cls._t_mesh = training_mesh()

    # Share one 2-layer multimodal model pair for text-only (`extras=None` skips `vision_encoder`) and multimodal
    # parity, using two DeepStack indexes `(0, 1)` so both `layer_idx=0` and `layer_idx=1` injection are verified.
    t_cfg = _qwen3_vl_training_config(
        base_num_decoder_layers=2, use_multimodal=True, deepstack_visual_indexes_for_vit=(0, 1)
    )
    s_cfg = _qwen3_vl_serving_config(
        base_num_decoder_layers=2, use_multimodal=True, deepstack_visual_indexes_for_vit=(0, 1)
    )
    with jax.set_mesh(cls._t_mesh):
      train = nnx.jit(lambda: m3_models.create_model(t_cfg, cls._t_mesh, rngs=nnx.Rngs(0)))()
    with jax.set_mesh(cls._s_mesh):
      cls._serving = nnx.jit(lambda: m3_models.create_model(s_cfg, cls._s_mesh, rngs=nnx.Rngs(1)))()
    _copy_params_to_mesh(train, cls._serving, cls._s_mesh)
    cls._text_tokens = jax.random.randint(jax.random.key(0), (6,), 0, _VOCAB)
    with jax.set_mesh(cls._t_mesh):
      cls._text_expected = nnx.jit(
          lambda m, tok: m(tok[None], jnp.arange(tok.shape[0], dtype=jnp.int32)[None]).logits[0]
      )(train, cls._text_tokens)
    # 32x64 with patch_size=16 and spatial_merge_size=2 produces 2 merged visual tokens, split across chunks (2, 4).
    images = jax.random.normal(jax.random.key(2), (1, 3, 2, 32, 64), dtype=jnp.float32)
    cls._mm_tokens = jnp.array([5, 151655, 151655, 12, 7, 3], dtype=jnp.int32)
    cls._mm_positions = jnp.array(
        [[[0, 0, 0], [1, 1, 1], [1, 1, 2], [2, 2, 2], [3, 3, 3], [4, 4, 4]]],
        dtype=jnp.int32,
    )
    with jax.set_mesh(cls._t_mesh):
      cls._mm_expected = nnx.jit(lambda m, tok, pos, img: m(tok[None], pos, extras={"images": img}).logits[0])(
          train, cls._mm_tokens, cls._mm_positions, images
      )
    with jax.set_mesh(cls._s_mesh):
      image_embeds, deep_feats = nnx.jit(lambda enc, img: enc(input_images=img, deterministic=True))(
          cls._serving.vision_encoder, images
      )
    cls._image_embeds = image_embeds
    cls._deep_feats = deep_feats

  @classmethod
  def tearDownClass(cls):
    """Drops cached class-level meshes, models, and reference arrays."""
    for attr in (
        "_s_mesh",
        "_t_mesh",
        "_serving",
        "_text_tokens",
        "_text_expected",
        "_mm_tokens",
        "_mm_positions",
        "_mm_expected",
        "_image_embeds",
        "_deep_feats",
    ):
      if hasattr(cls, attr):
        delattr(cls, attr)
    super().tearDownClass()

  @parameterized.named_parameters(
      ("prefill_only", (6,)),
      ("prefill_then_decode", (4, 1, 1)),
      ("chunked_prefill", (3, 3)),
  )
  def test_text_logits_match_the_training_model(self, chunks):
    with jax.set_mesh(self._s_mesh):
      actual = serve(self._serving, self._text_tokens, chunks)
    self.assertFalse(np.allclose(self._text_expected[0], self._text_expected[-1]))
    np.testing.assert_allclose(actual, self._text_expected, rtol=2e-4, atol=2e-4)

  @parameterized.named_parameters(
      ("prefill_only", (6,)),
      ("prefill_then_decode", (4, 1, 1)),
      ("chunked_prefill", (2, 4)),
  )
  def test_multimodal_logits_match_training_with_mrope_and_deepstack(self, chunks):
    serving = self._serving
    self.assertEqual(self._image_embeds.shape[:2], (1, 2))
    self.assertLen(self._deep_feats, 2)
    with jax.set_mesh(self._s_mesh):
      embeds = serving.token_embedder(self._mm_tokens[:, None])
      embeds = embeds.at[1:3, 0].set(self._image_embeds[0].astype(embeds.dtype))
      ds_mask = jnp.array([False, True, True, False, False, False])[:, None]
      # Fill masked-out rows with non-zero sentinels so ignoring `deepstack_visual_mask` corrupts outputs.
      ds_layers = [
          jnp.full_like(embeds, 5.0 + i).at[1:3, 0].set(feat[0].astype(embeds.dtype))
          for i, feat in enumerate(self._deep_feats)
      ]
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
            self._mm_positions[0, start:stop, None, :],
            kv_caches=caches,
            attention_metadata=metadata,
            decoder_input_embeddings=embeds[start:stop],
            deepstack_visual_embeds=[layer[start:stop] for layer in ds_layers],
            deepstack_visual_mask=ds_mask[start:stop],
        )
        logits.append(serving.decoder.apply_output_head(serving.token_embedder, hidden, deterministic=True)[:, 0])
        start = stop
      actual = jnp.concatenate(logits)
      np.testing.assert_allclose(actual, self._mm_expected, rtol=2e-4, atol=2e-4)
      if len(chunks) == 1:
        full_meta = SimpleNamespace(
            seq_lens=jnp.array([self._mm_tokens.shape[0]], jnp.int32),
            block_tables=None,
            query_start_loc=None,
            request_distribution=None,
        )
        # Grouped per-layer dict metadata routes each layer to its own entry and matches flat metadata.
        lens = full_meta.seq_lens
        num_layers = serving.config.num_decoder_layers
        grouped_meta = {
            f"layer.{i}": SimpleNamespace(seq_lens=lens, block_tables=i, query_start_loc=None, request_distribution=None)
            for i in range(num_layers)
        }
        seen_layers = []

        def _recording(*args, **kwargs):
          seen_layers.append(args[6])
          return reference_paged_attention(*args, **kwargs)

        with mock.patch.object(kernels, "_import_ragged_paged_attention", return_value=_recording):
          grouped_hidden, _ = serving(
              jnp.zeros((self._mm_tokens.shape[0], 1), dtype=jnp.int32),
              self._mm_positions[0, :, None, :],
              kv_caches=new_caches(serving.config),
              attention_metadata=grouped_meta,
              decoder_input_embeddings=embeds,
              deepstack_visual_embeds=ds_layers,
              deepstack_visual_mask=ds_mask,
          )
        self.assertEqual(seen_layers, list(range(num_layers)))
        grouped = serving.decoder.apply_output_head(serving.token_embedder, grouped_hidden, deterministic=True)[:, 0]
        np.testing.assert_allclose(grouped, actual, rtol=1e-6, atol=1e-6)

        no_ds_hidden, _ = serving(
            jnp.zeros((self._mm_tokens.shape[0], 1), dtype=jnp.int32),
            self._mm_positions[0, :, None, :],
            kv_caches=new_caches(serving.config),
            attention_metadata=full_meta,
            decoder_input_embeddings=embeds,
        )
        no_ds = serving.decoder.apply_output_head(serving.token_embedder, no_ds_hidden, deterministic=True)[:, 0]
        np.testing.assert_allclose(no_ds[0], actual[0], rtol=1e-5, atol=1e-5)
        self.assertFalse(np.allclose(no_ds[1:], actual[1:]))


class Qwen3VLServingModelTest(parameterized.TestCase):
  """Tests Qwen3-VL serving construction, sharding placement, and DeepStack/KV-cache validation."""

  @classmethod
  def setUpClass(cls):
    """Caches shared 1-layer configs and abstract models to avoid repeated pyconfig/eval_shape tracing."""
    super().setUpClass()
    cls.enterClassContext(
        mock.patch.object(kernels, "_import_ragged_paged_attention", return_value=reference_paged_attention)
    )
    cls._s_mesh = serving_mesh()
    cls._t_mesh = training_mesh()
    cls._s_mm_cfg = _qwen3_vl_serving_config(base_num_decoder_layers=1, use_multimodal=True)
    cls._t_cfg = _qwen3_vl_training_config(base_num_decoder_layers=1)
    cls._s_mm_model = nnx.eval_shape(lambda: m3_models.create_model(cls._s_mm_cfg, cls._s_mesh, rngs=nnx.Rngs(0)))
    cls._t_model = nnx.eval_shape(lambda: m3_models.create_model(cls._t_cfg, cls._t_mesh, rngs=nnx.Rngs(0)))

  @classmethod
  def tearDownClass(cls):
    """Drops cached class-level meshes, configs, and abstract models."""
    for attr in ("_s_mesh", "_t_mesh", "_s_mm_cfg", "_t_cfg", "_s_mm_model", "_t_model"):
      if hasattr(cls, attr):
        delattr(cls, attr)
    super().tearDownClass()

  def test_create_model_builds_qwen3_vl_on_the_serving_mesh(self):
    model = self._s_mm_model
    self.assertIs(type(model), Qwen3VLModel)
    self.assertIsInstance(model.sharding, ServingSharding)
    layer = model.decoder.layers.layers[0]
    self.assertIs(type(layer), Qwen3VLDecoderLayer)
    self.assertIsInstance(layer.self_attention.attention_kernel, kernels.PagedAttentionKernel)
    attn = layer.self_attention
    for name, spec in _serving_specs():
      var = getattr(attn, name).kernel
      self.assertEqual(var.get_metadata()["out_sharding"], spec)
      self.assertFalse(var.get_metadata().get("eager_sharding"))
    for var in (attn.query_norm.scale, attn.key_norm.scale):
      self.assertEqual(var.get_metadata()["out_sharding"], P(None))
      self.assertFalse(var.get_metadata().get("eager_sharding"))

    # Training (`is_serving=False`) leaves hand-rolled attention kernels and norms unannotated.
    train_model = self._t_model
    t_attn = train_model.decoder.layers.layers[0].self_attention
    self.assertIsNone(t_attn.attention_kernel)
    for var in (
        t_attn.query.kernel,
        t_attn.key.kernel,
        t_attn.value.kernel,
        t_attn.out.kernel,
        t_attn.query_norm.scale,
        t_attn.key_norm.scale,
    ):
      self.assertNotIn("out_sharding", var.get_metadata())

  def test_serving_and_training_have_identical_parameters(self):
    t_cfg = _qwen3_vl_training_config(base_num_decoder_layers=1, use_multimodal=True)
    serving = self._s_mm_model
    training = nnx.eval_shape(lambda: m3_models.create_model(t_cfg, self._t_mesh, rngs=nnx.Rngs(0)))
    serving_params = {
        path: (v.get_value().shape, v.get_value().dtype) for path, v in nnx.to_flat_state(nnx.state(serving, nnx.Param))
    }
    training_params = {
        path: (v.get_value().shape, v.get_value().dtype) for path, v in nnx.to_flat_state(nnx.state(training, nnx.Param))
    }
    self.assertEqual(serving_params, training_params)

  def test_serving_mesh_is_required(self):
    with self.assertRaisesRegex(ValueError, r"lacks mesh axes \['model'\]"):
      m3_models.create_model(self._s_mm_cfg, self._t_mesh, rngs=nnx.Rngs(0))

  def test_abstract_model_keeps_vision_encoder_replicated_on_serving_mesh(self):
    axis_names = m3_sharding.SERVING_MESH_AXIS_NAMES
    mesh_shape = tuple(2 if a == "model" else 1 for a in axis_names)
    abs_mesh = jax.sharding.AbstractMesh(mesh_shape, axis_names)
    _, abs_model = model_creation_utils.create_nnx_abstract_model(self._s_mm_cfg, mesh=abs_mesh)
    vision_leaves = nnx.to_flat_state(nnx.state(abs_model.vision_encoder, nnx.Param))
    self.assertNotEmpty(vision_leaves)
    for path, var in vision_leaves:
      leaf = var.get_value()
      self.assertTrue(all(a is None for a in leaf.sharding.spec), (path, leaf.sharding))
    attn = abs_model.decoder.layers.layers[0].self_attention
    for name, spec in _serving_specs():
      leaf = getattr(attn, name).kernel.get_value()
      self.assertEqual(leaf.sharding.spec, spec, name)
    for norm_var in (attn.query_norm.scale, attn.key_norm.scale):
      self.assertTrue(all(a is None for a in norm_var.get_value().sharding.spec))

  def test_multi_device_serving_placement(self):
    if len(jax.devices()) < 2:
      self.skipTest("requires at least 2 JAX devices")
    axis_names = m3_sharding.SERVING_MESH_AXIS_NAMES
    mesh_shape = tuple(2 if a == "model" else 1 for a in axis_names)
    mesh = jax.sharding.Mesh(np.array(jax.devices()[:2]).reshape(mesh_shape), axis_names)
    cfg = _qwen3_vl_serving_config(base_num_decoder_layers=1)
    model = m3_models.create_model(cfg, mesh, rngs=nnx.Rngs(0))
    attn = model.decoder.layers.layers[0].self_attention
    sharded_axes = {"query": 1, "key": 1, "value": 1, "out": 0}
    for name, spec in _serving_specs():
      arr = getattr(attn, name).kernel[...]
      self.assertTrue(arr.sharding.is_equivalent_to(jax.sharding.NamedSharding(mesh, spec), arr.ndim), name)
      shard_shape = arr.addressable_shards[0].data.shape
      axis = sharded_axes[name]
      self.assertEqual(shard_shape[axis], arr.shape[axis] // 2, name)

  def test_deepstack_process_and_apply_deepstack(self):
    hidden = jnp.zeros((1, 3, 2), dtype=jnp.float32)
    mask = jnp.array([[False, True, False]])
    vis = jnp.array([[[1.0, 2.0]]], dtype=jnp.float32)
    with self.assertRaisesRegex(ValueError, "must be 3D"):
      modeling_qwen3_vl.deepstack_process(hidden[0], mask, vis)
    with self.assertRaisesRegex(ValueError, "mask shape"):
      modeling_qwen3_vl.deepstack_process(hidden, mask[:, :2], vis)
    with self.assertRaisesRegex(ValueError, "batch/embed dims"):
      modeling_qwen3_vl.deepstack_process(hidden, mask, jnp.zeros((1, 1, 3), dtype=jnp.float32))

    # Empty visual embeddings return hidden_states unchanged.
    empty_out = modeling_qwen3_vl.deepstack_process(hidden, mask, jnp.zeros((1, 0, 2), dtype=jnp.float32))
    np.testing.assert_array_equal(empty_out, hidden)

    # Non-zero integer mask semantics and excess active mask entries (left unchanged).
    int_mask = jnp.array([[0, 2, 0]], dtype=jnp.int32)
    int_out = modeling_qwen3_vl.deepstack_process(hidden, int_mask, vis)
    np.testing.assert_array_equal(int_out[0], np.array([[0.0, 0.0], [1.0, 2.0], [0.0, 0.0]], dtype=np.float32))

    excess_mask = jnp.array([[True, True, True]])
    excess_out = modeling_qwen3_vl.deepstack_process(hidden, excess_mask, vis)
    np.testing.assert_array_equal(excess_out[0], np.array([[1.0, 2.0], [0.0, 0.0], [0.0, 0.0]], dtype=np.float32))

    # `_apply_deepstack` compacts valid features and caps mask positions to valid feature count.
    feat = jnp.array([[[99.0, 99.0], [3.0, 4.0]]], dtype=jnp.float32)
    feat_mask = jnp.array([[False, True]])
    # pylint: disable=protected-access
    applied = modeling_qwen3_vl._apply_deepstack(hidden, 0, [feat], excess_mask, feat_mask)
    skipped = modeling_qwen3_vl._apply_deepstack(hidden, 1, [feat], excess_mask, feat_mask)
    # pylint: enable=protected-access
    np.testing.assert_array_equal(applied[0], np.array([[3.0, 4.0], [0.0, 0.0], [0.0, 0.0]], dtype=np.float32))
    np.testing.assert_array_equal(skipped, hidden)

    # Preserves `hidden_states.dtype` when `visual_embeds` has a wider dtype.
    bf16_hidden = hidden.astype(jnp.bfloat16)
    bf16_out = modeling_qwen3_vl.deepstack_process(bf16_hidden, mask, vis)
    self.assertEqual(bf16_out.dtype, jnp.bfloat16)
    np.testing.assert_array_equal(np.asarray(bf16_out[0], dtype=np.float32), int_out[0])
    bf16_empty = modeling_qwen3_vl.deepstack_process(bf16_hidden, mask, jnp.zeros((1, 0, 2), dtype=jnp.float32))
    self.assertEqual(bf16_empty.dtype, jnp.bfloat16)

  def test_deepstack_and_decoder_validation_errors(self):
    cfg = self._s_mm_cfg
    model = self._s_mm_model
    tokens = jax.ShapeDtypeStruct((2, 1), jnp.int32)
    ds = [jax.ShapeDtypeStruct((2, 1, cfg.emb_dim), jnp.float32)]
    mask = jax.ShapeDtypeStruct((2, 1), jnp.bool_)
    imgs = jax.ShapeDtypeStruct((1, 3, 2, 32, 32), jnp.float32)
    embs = jax.ShapeDtypeStruct((2, 1, cfg.emb_dim), jnp.float32)
    with self.assertRaisesRegex(ValueError, "deepstack_visual_mask is required"):
      nnx.eval_shape(lambda m, t, d: m(t, deepstack_visual_embeds=d), model, tokens, ds)
    with self.assertRaisesRegex(ValueError, "Cannot pass both precomputed deepstack_visual_embeds"):
      nnx.eval_shape(
          lambda m, t, i, d, mk: m(t, extras={"images": i}, deepstack_visual_embeds=d, deepstack_visual_mask=mk),
          model,
          tokens,
          imgs,
          ds,
          mask,
      )
    with self.assertRaisesRegex(ValueError, "Cannot pass both precomputed deepstack_visual_embeds"):
      nnx.eval_shape(
          lambda m, t, v, d, mk: m(t, extras={"videos": v}, deepstack_visual_embeds=d, deepstack_visual_mask=mk),
          model,
          tokens,
          imgs,
          ds,
          mask,
      )
    for key in ("images", "videos"):
      with (
          self.subTest(raw_input=key),
          self.assertRaisesRegex(ValueError, "Cannot pass both precomputed decoder_input_embeddings"),
      ):
        nnx.eval_shape(
            lambda m, t, x, e, k=key: m(t, extras={k: x}, decoder_input_embeddings=e),
            model,
            tokens,
            imgs,
            embs,
        )

    # Non-Sequential decoder layers raise ValueError mentioning `scan_layers=false`.
    orig_layers = model.decoder.layers
    model.decoder.layers = list(orig_layers.layers)
    try:
      with self.assertRaisesRegex(ValueError, "scan_layers=false"):
        nnx.eval_shape(lambda m, t, c: m(t, kv_caches=c), model, tokens, _abstract_kv_caches(cfg))
    finally:
      model.decoder.layers = orig_layers

    # Direct `Qwen3VLDecoder.__call__` ignores `multimodal_input.image_masks` when `decoder_input_embeddings` is set,
    # and casts `decoder_input_embeddings` to the decoder's `dtype`.
    t_cfg = self._t_cfg
    t_model = self._t_model
    orig_t_layers = t_model.decoder.layers
    t_model.decoder.layers = nnx.Sequential()
    try:
      bf16_emb = jax.ShapeDtypeStruct((1, 2, t_cfg.emb_dim), jnp.bfloat16)
      _, out_hidden = nnx.eval_shape(
          lambda m, t, e: m.decoder(m.token_embedder, t, decoder_input_embeddings=e, return_logits=False),
          t_model,
          jax.ShapeDtypeStruct((1, 2), jnp.int32),
          bf16_emb,
      )
    finally:
      t_model.decoder.layers = orig_t_layers
    self.assertEqual(out_hidden.dtype, jnp.float32)

    concrete = m3_models.create_model(t_cfg, self._t_mesh, rngs=nnx.Rngs(0))
    tok = jnp.zeros((1, 2), dtype=jnp.int32)
    emb = jnp.zeros((1, 2, t_cfg.emb_dim), dtype=jnp.float32)
    ds_feat = [jnp.full((1, 2, t_cfg.emb_dim), 7.0, dtype=jnp.float32)]
    ds_mk = jnp.array([[False, True]])
    mm_with_all_false_mask = MultimodalInput(image_masks=jnp.array([[False, False]]))
    _, h_plain = concrete.decoder(
        concrete.token_embedder,
        tok,
        deepstack_visual_embeds=ds_feat,
        return_logits=False,
        decoder_input_embeddings=emb,
        deepstack_visual_mask=ds_mk,
    )
    _, h_with_mm = concrete.decoder(
        concrete.token_embedder,
        tok,
        deepstack_visual_embeds=ds_feat,
        multimodal_input=mm_with_all_false_mask,
        return_logits=False,
        decoder_input_embeddings=emb,
        deepstack_visual_mask=ds_mk,
    )
    np.testing.assert_array_equal(h_plain, h_with_mm)

  def test_kv_cache_and_config_mismatch_errors(self):
    s_cfg = self._s_mm_cfg
    serving = self._s_mm_model
    training = self._t_model
    tokens = jax.ShapeDtypeStruct((1, 1), jnp.int32)
    positions = jax.ShapeDtypeStruct((1, 1), jnp.int32)
    seg_ids = jax.ShapeDtypeStruct((1, 1), jnp.int32)
    caches = _abstract_kv_caches(s_cfg)
    meta = SimpleNamespace(
        seq_lens=jnp.array([1], jnp.int32), block_tables=None, query_start_loc=None, request_distribution=None
    )
    with self.assertRaisesRegex(ValueError, "paged-attention serving config requires kv_cache"):
      nnx.eval_shape(lambda m, t, p: m(t, p), serving, tokens, positions)
    with self.assertRaisesRegex(ValueError, "kv_cache requires a paged-attention serving config"):
      nnx.eval_shape(
          lambda m, t, p, c: m(t, p, kv_caches=c, attention_metadata=None), training, tokens, positions, caches
      )
    with self.assertRaisesRegex(ValueError, "attention_metadata is required"):
      nnx.eval_shape(lambda m, t, p, c: m(t, p, kv_caches=c, attention_metadata=None), serving, tokens, positions, caches)
    with self.assertRaisesRegex(ValueError, "decoder_segment_ids is not supported with kv_cache"):
      nnx.eval_shape(
          lambda m, t, p, s, c: m(t, p, s, kv_caches=c, attention_metadata=meta),
          serving,
          tokens,
          positions,
          seg_ids,
          caches,
      )

  def test_cache_count_must_match_the_layers(self):
    cfg = _qwen3_vl_serving_config()
    mesh = serving_mesh()
    model = nnx.eval_shape(lambda: m3_models.create_model(cfg, mesh, rngs=nnx.Rngs(0)))
    tokens = jax.ShapeDtypeStruct((1, 1), jnp.int32)
    positions = jax.ShapeDtypeStruct((1, 1), jnp.int32)
    with self.assertRaisesRegex(ValueError, "Got 1 KV caches for 3 decoder layers"):
      nnx.eval_shape(
          lambda m, t, p, c: m(t, p, kv_caches=c, attention_metadata=None),
          model,
          tokens,
          positions,
          _abstract_kv_caches(cfg)[:1],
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
