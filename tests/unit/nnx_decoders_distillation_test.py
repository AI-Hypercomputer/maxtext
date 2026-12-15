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

"""Tests for the distillation-specific outputs of NNXDecoder."""

import sys
import types
import unittest

from absl.testing import absltest
from flax import linen as nn
from flax import nnx
import jax
import jax.numpy as jnp
from jax.sharding import Mesh
from maxtext.common.common_types import DECODING_ACTIVE_SEQUENCE_INDICATOR
from maxtext.common.common_types import MODEL_MODE_TRAIN
from maxtext.configs import pyconfig
from maxtext.layers.embeddings import attend_on_embedding
from maxtext.layers.embeddings import Embed
from maxtext.layers.nnx_decoders import NNXDecoder
from maxtext.utils import maxtext_utils
from tests.utils.test_helpers import get_test_config_path
import numpy as np

_BASE_CONFIG = {
    "per_device_batch_size": 1.0,
    "run_name": "nnx_decoders_distillation_test",
    "enable_checkpointing": False,
    "base_num_decoder_layers": 3,
    "attention": "dot_product",
    "max_target_length": 16,
    "max_prefill_predict_length": 4,
    "base_emb_dim": 64,
    "base_num_query_heads": 2,
    "base_num_kv_heads": 2,
    "base_mlp_dim": 128,
    "head_dim": 32,
    "vocab_size": 128,
    "scan_layers": False,
    "remat_policy": "full",
    "skip_jax_distributed_system": True,
}


_GEMMA4_SMALL_OVERRIDES = {
    "model_name": "gemma4-e4b",
    "decoder_block": "gemma4_small",
    "base_num_decoder_layers": 4,
    "num_kv_shared_layers": 2,
    "hidden_size_per_layer_input": 16,
    "vocab_size_per_layer_input": 128,
    "global_num_kv_heads": 1,
    "global_head_dim": 32,
}


def _make_config(**overrides):
  return pyconfig.initialize(
      [sys.argv[0], get_test_config_path()], override_model_config=True, **{**_BASE_CONFIG, **overrides}
  )


def _make_gemma4_small_config(**overrides):
  return _make_config(**{**_GEMMA4_SMALL_OVERRIDES, **overrides})


class UnscannedDecoderDistillationTest(unittest.TestCase):
  """Covers `remat_unscanned_layers_with_scan` and block-boundary feature capture."""

  _gemma4_small_cache = None

  @classmethod
  def tearDownClass(cls):
    cls._gemma4_small_cache = None
    super().tearDownClass()

  @staticmethod
  def _build(cfg):
    """Returns (decoder, embedding, inputs) for `cfg`."""
    mesh = Mesh(maxtext_utils.create_device_mesh(cfg), cfg.mesh_axes)

    def _init():
      """Initializes the decoder and embedding under `nnx.jit`."""
      dec = NNXDecoder(config=cfg, mesh=mesh, model_mode=MODEL_MODE_TRAIN, rngs=nnx.Rngs(params=0, dropout=1))
      emb = Embed(
          num_embeddings=cfg.vocab_size,
          num_features=cfg.emb_dim,
          dtype=cfg.dtype,
          embedding_init=nn.initializers.normal(stddev=1.0),
          config=cfg,
          mesh=mesh,
          rngs=nnx.Rngs(0),
      )
      return dec, emb

    decoder, embedding = nnx.jit(_init)()
    batch, seq_len = cfg.global_batch_size_to_train_on, cfg.max_target_length
    ids = jax.random.randint(jax.random.PRNGKey(0), (batch, seq_len), 0, cfg.vocab_size)
    segment_ids = jnp.full((batch, seq_len), DECODING_ACTIVE_SEQUENCE_INDICATOR)
    positions = jnp.broadcast_to(jnp.arange(seq_len)[None], (batch, seq_len))
    return decoder, embedding, (ids, segment_ids, positions)

  @classmethod
  def _build_gemma4_small(cls, cfg):
    """Returns `(decoder, embedding, inputs)` for a Gemma 4 small `cfg`, reusing jitted init weights."""
    cache = cls._gemma4_small_cache
    if cache is None:
      base_decoder, embedding, inputs = cls._build(_make_gemma4_small_config())
      cache = (nnx.state(base_decoder), embedding, inputs)
      cls._gemma4_small_cache = cache
    state, embedding, inputs = cache
    mesh = Mesh(maxtext_utils.create_device_mesh(cfg), cfg.mesh_axes)
    abstract_decoder = nnx.eval_shape(
        lambda: NNXDecoder(config=cfg, mesh=mesh, model_mode=MODEL_MODE_TRAIN, rngs=nnx.Rngs(params=0, dropout=1))
    )
    decoder = nnx.merge(nnx.graphdef(abstract_decoder), state, copy=True)
    return decoder, embedding, inputs

  @staticmethod
  def _forward(decoder, embedding, inputs):
    ids, segment_ids, positions = inputs
    return decoder(
        embedding, ids, positions, decoder_segment_ids=segment_ids, deterministic=True, model_mode=MODEL_MODE_TRAIN
    )

  @staticmethod
  @nnx.jit
  def _forward_jit(decoder, embedding, inputs):
    ids, segment_ids, positions = inputs
    return decoder(
        embedding, ids, positions, decoder_segment_ids=segment_ids, deterministic=True, model_mode=MODEL_MODE_TRAIN
    )

  def _eval_forward_shape(self, cfg):
    """Traces decoder init and forward pass abstractly via `nnx.eval_shape`."""
    mesh = Mesh(maxtext_utils.create_device_mesh(cfg), cfg.mesh_axes)
    batch, seq_len = cfg.global_batch_size_to_train_on, cfg.max_target_length
    ids = jax.ShapeDtypeStruct((batch, seq_len), jnp.int32)
    segment_ids = jax.ShapeDtypeStruct((batch, seq_len), jnp.int32)
    positions = jax.ShapeDtypeStruct((batch, seq_len), jnp.int32)

    def _trace(ids_in, segment_ids_in, positions_in):
      """Builds and invokes the decoder abstractly."""
      dec = NNXDecoder(config=cfg, mesh=mesh, model_mode=MODEL_MODE_TRAIN, rngs=nnx.Rngs(params=0, dropout=1))
      emb = Embed(
          num_embeddings=cfg.vocab_size,
          num_features=cfg.emb_dim,
          dtype=cfg.dtype,
          embedding_init=nn.initializers.normal(stddev=1.0),
          config=cfg,
          mesh=mesh,
          rngs=nnx.Rngs(0),
      )
      return dec(
          emb,
          ids_in,
          positions_in,
          decoder_segment_ids=segment_ids_in,
          deterministic=True,
          model_mode=MODEL_MODE_TRAIN,
      )

    return nnx.eval_shape(_trace, ids, segment_ids, positions)

  def test_remat_with_scan_matches_default_remat(self):
    """The length-1-scan remat path is numerically identical to plain per-layer remat (loss and gradients)."""
    results = []
    for flag in (False, True):
      # float32 so that differences in XLA fusion between the two paths do not show up as bfloat16 rounding.
      cfg = _make_config(
          remat_unscanned_layers_with_scan=flag, dtype="float32", weight_dtype="float32", matmul_precision="highest"
      )
      decoder, embedding, inputs = self._build(cfg)

      # Differentiate through an explicit split/merge, as the distillation trainer does.
      graphdef, params, rest = nnx.split(decoder, nnx.Param, ...)

      def loss_fn(params_in, graphdef=graphdef, rest=rest, embedding=embedding, inputs=inputs):
        dec = nnx.merge(graphdef, params_in, rest, copy=True)
        logits = self._forward(dec, embedding, inputs)[0]
        return jnp.mean(jnp.square(logits.astype(jnp.float32)))

      jitted = jax.jit(jax.value_and_grad(loss_fn))
      hlo_text = jitted.lower(params).as_text()
      if flag:
        self.assertIn("skip-simplify-while-loops_trip-count-one", hlo_text)
      else:
        self.assertNotIn("skip-simplify-while-loops_trip-count-one", hlo_text)
      results.append(jitted(params))

    loss_off, grads_off = results[0]
    loss_on, grads_on = results[1]
    np.testing.assert_allclose(float(loss_on), float(loss_off), rtol=1e-6)
    jax.tree.map(lambda a, b: np.testing.assert_allclose(a, b, rtol=1e-5, atol=1e-6), grads_on, grads_off)

  @staticmethod
  def _move_params_to_pinned_host(params, mesh):
    """Places every parameter leaf in `pinned_host` memory while preserving NamedSharding."""
    replicated_host = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec()).with_memory_kind("pinned_host")

    def _to_host(x):
      sharding = getattr(x, "sharding", None)
      target = (
          sharding.with_memory_kind("pinned_host")
          if isinstance(sharding, jax.sharding.NamedSharding)
          else replicated_host
      )
      return jax.device_put(x, target)

    return jax.tree.map(_to_host, params)

  def _assert_host_offload_parity(self, *, remat_unscanned_layers_with_scan: bool, expect_scan_metadata: bool):
    """Checks barrier HLO plus value and gradient parity for pinned-host unscanned decoder params."""
    common = {"dtype": "float32", "weight_dtype": "float32", "matmul_precision": "highest"}
    cfg_ref = _make_config(
        remat_unscanned_layers_with_scan=remat_unscanned_layers_with_scan,
        parameter_memory_host_offload=False,
        **common,
    )
    dec_ref, emb_ref, inputs = self._build(cfg_ref)
    gd_ref, params_ref, rest_ref = nnx.split(dec_ref, nnx.Param, ...)

    def loss_ref(params_in):
      dec = nnx.merge(gd_ref, params_in, rest_ref, copy=True)
      return jnp.mean(self._forward(dec, emb_ref, inputs)[0] ** 2)

    val_ref, grads_ref = jax.jit(jax.value_and_grad(loss_ref))(params_ref)

    cfg_off = _make_config(
        remat_unscanned_layers_with_scan=remat_unscanned_layers_with_scan,
        parameter_memory_host_offload=True,
        **common,
    )
    dec_off, emb_off, _ = self._build(cfg_off)
    gd_off, params_off, rest_off = nnx.split(dec_off, nnx.Param, ...)
    mesh = Mesh(maxtext_utils.create_device_mesh(cfg_off), cfg_off.mesh_axes)
    host_params = self._move_params_to_pinned_host(params_off, mesh)

    def loss_off(params_in):
      dec = nnx.merge(gd_off, params_in, rest_off, copy=True)
      return jnp.mean(self._forward(dec, emb_off, inputs)[0] ** 2)

    jitted_vg = jax.jit(jax.value_and_grad(loss_off))
    hlo_text = jitted_vg.lower(host_params).as_text()
    val_off, grads_off = jitted_vg(host_params)

    with self.subTest(name="params_in_pinned_host"):
      host_kinds = {x.sharding.memory_kind for x in jax.tree.leaves(host_params)}
      self.assertEqual(host_kinds, {"pinned_host"})
    with self.subTest(name="optimization_barrier"):
      self.assertIn("stablehlo.optimization_barrier", hlo_text)
    if expect_scan_metadata:
      with self.subTest(name="scan_metadata"):
        self.assertIn("skip-simplify-while-loops_trip-count-one", hlo_text)
    with self.subTest(name="loss_parity"):
      np.testing.assert_allclose(float(val_off), float(val_ref), rtol=1e-5, atol=1e-5)
    with self.subTest(name="grad_parity"):
      jax.tree.map(
          lambda a, b: np.testing.assert_allclose(np.asarray(a), np.asarray(b), rtol=1e-5, atol=1e-5),
          grads_off,
          grads_ref,
      )

  def test_unscanned_remat_host_offload_inserts_barrier_and_matches_values(self):
    """Unscanned `parameter_memory_host_offload` lowers with barrier and matches non-offloaded value+grad."""
    self._assert_host_offload_parity(remat_unscanned_layers_with_scan=True, expect_scan_metadata=True)

  def test_unscanned_pure_layer_host_offload_inserts_barrier_and_matches_values(self):
    """`remat_unscanned_layers_with_scan=False` with host offload lowers with barrier and matches value+grad."""
    self._assert_host_offload_parity(remat_unscanned_layers_with_scan=False, expect_scan_metadata=False)

  def test_scanned_host_offload_inserts_barrier_and_matches_values(self):
    """Scanned `parameter_memory_host_offload` lowers with barrier and matches non-offloaded value+grad."""
    common = {"scan_layers": True, "dtype": "float32", "weight_dtype": "float32", "matmul_precision": "highest"}
    cfg_ref = _make_config(parameter_memory_host_offload=False, **common)
    dec_ref, emb_ref, inputs = self._build(cfg_ref)
    gd_ref, params_ref, rest_ref = nnx.split(dec_ref, nnx.Param, ...)

    def loss_ref(params_in):
      dec = nnx.merge(gd_ref, params_in, rest_ref, copy=True)
      return jnp.mean(self._forward(dec, emb_ref, inputs)[0] ** 2)

    val_ref, grads_ref = jax.jit(jax.value_and_grad(loss_ref))(params_ref)

    cfg_off = _make_config(parameter_memory_host_offload=True, **common)
    dec_off, emb_off, _ = self._build(cfg_off)
    gd_off, params_off, rest_off = nnx.split(dec_off, nnx.Param, ...)
    mesh = Mesh(maxtext_utils.create_device_mesh(cfg_off), cfg_off.mesh_axes)
    host_params = self._move_params_to_pinned_host(params_off, mesh)

    def loss_off(params_in):
      dec = nnx.merge(gd_off, params_in, rest_off, copy=True)
      return jnp.mean(self._forward(dec, emb_off, inputs)[0] ** 2)

    jitted_vg = jax.jit(jax.value_and_grad(loss_off))
    hlo_text = jitted_vg.lower(host_params).as_text()
    val_off, grads_off = jitted_vg(host_params)

    with self.subTest(name="params_in_pinned_host"):
      host_kinds = {x.sharding.memory_kind for x in jax.tree.leaves(host_params)}
      self.assertEqual(host_kinds, {"pinned_host"})
    with self.subTest(name="optimization_barrier"):
      self.assertIn("stablehlo.optimization_barrier", hlo_text)
    with self.subTest(name="loss_parity"):
      np.testing.assert_allclose(float(val_off), float(val_ref), rtol=1e-5, atol=1e-5)
    with self.subTest(name="grad_parity"):
      jax.tree.map(
          lambda a, b: np.testing.assert_allclose(np.asarray(a), np.asarray(b), rtol=1e-5, atol=1e-5),
          grads_off,
          grads_ref,
      )

  def test_block_boundary_features_unscanned(self):
    """Unscanned decoders sow the outputs of distill_layer_indices layers, in that order."""
    cfg = _make_config(distill_beta=0.1, distill_layer_indices=[2, 0])
    decoder, embedding, inputs = self._build(cfg)
    hidden_state = self._forward_jit(decoder, embedding, inputs)[1]

    model = types.SimpleNamespace(decoder=decoder)
    features = maxtext_utils.get_intermediate_value(model, "block_boundary_activations", clear=True)
    batch, seq_len = inputs[0].shape
    self.assertEqual(features.shape, (2, batch, seq_len, cfg.emb_dim))
    # Layer 2 is the last layer, so its output is the (pre-norm) final hidden state.
    np.testing.assert_allclose(np.asarray(features[0]), np.asarray(hidden_state), rtol=1e-6)
    self.assertFalse(hasattr(decoder, "block_boundary_activations"))
    # Attention out-projection activations are only sown with scanned layers.
    intermediates = jax.tree_util.tree_leaves_with_path(nnx.state(decoder, nnx.Intermediate))
    self.assertFalse(any("out_projection_activations" in jax.tree_util.keystr(p) for p, _ in intermediates))

  def test_block_boundary_features_default_to_all_layers(self):
    cfg = _make_config(distill_beta=0.1)
    decoder, embedding, inputs = self._build(cfg)
    self._forward_jit(decoder, embedding, inputs)
    features = maxtext_utils.get_intermediate_value(types.SimpleNamespace(decoder=decoder), "block_boundary_activations")
    self.assertEqual(features.shape[0], cfg.num_decoder_layers)

  def test_out_of_range_distill_layer_index_raises(self):
    with self.assertRaisesRegex(ValueError, "out of range"):
      _make_config(distill_beta=0.1, distill_layer_indices=[3])
    with self.assertRaisesRegex(ValueError, "non-empty"):
      _make_config(distill_beta=0.1, distill_layer_indices=[])
    cfg = _make_config(distill_beta=0.1)
    cfg.get_keys()["distill_layer_indices"] = [3]
    decoder, embedding, inputs = self._build(cfg)
    with self.assertRaisesRegex(ValueError, "out of range"):
      self._forward(decoder, embedding, inputs)

  def test_empty_distill_layer_indices_allowed_when_beta_zero(self):
    cfg = _make_config(distill_beta=0.0, distill_layer_indices=[])
    self.assertEqual(cfg.distill_layer_indices, [])

  def test_deferred_layer_override_allows_larger_distill_layer_indices_on_global_config(self):
    cfg = _make_config(
        distill_beta=0.1,
        distill_layer_indices=[0, 19],
        student_overrides={"model_name": "llama3.1-8b"},
        teacher_overrides={"model_name": "llama3.1-8b"},
    )
    self.assertEqual(cfg.distill_layer_indices, [0, 19])

  def test_deferred_layer_override_still_rejects_negative_distill_layer_index(self):
    with self.assertRaisesRegex(ValueError, "out of range"):
      _make_config(
          distill_beta=0.1,
          distill_layer_indices=[-1, 19],
          student_overrides={"model_name": "llama3.1-8b"},
      )

  def test_remat_unscanned_layers_with_scan_validation(self):
    with self.assertRaisesRegex(ValueError, "scan_layers=False"):
      _make_config(scan_layers=True, remat_unscanned_layers_with_scan=True)
    with self.assertRaisesRegex(ValueError, "remat_policy"):
      _make_config(scan_layers=False, remat_policy="none", remat_unscanned_layers_with_scan=True)

  def test_scanned_layers_sow_out_projection_features(self):
    cfg = _make_config(distill_beta=0.1, scan_layers=True)
    decoder, embedding, inputs = self._build(cfg)
    self._forward(decoder, embedding, inputs)
    self.assertFalse(hasattr(decoder, "block_boundary_activations"))
    intermediates = jax.tree_util.tree_leaves_with_path(nnx.state(decoder, nnx.Intermediate))
    self.assertTrue(any("out_projection_activations" in jax.tree_util.keystr(p) for p, _ in intermediates))

  def _assert_no_out_projection_intermediates(self, decoder):
    """Fails if `decoder` retains any `out_projection_activations` intermediates."""
    intermediates = jax.tree_util.tree_leaves_with_path(nnx.state(decoder, nnx.Intermediate))
    offending = [
        jax.tree_util.keystr(p) for p, _ in intermediates if "out_projection_activations" in jax.tree_util.keystr(p)
    ]
    if offending:
      self.fail(f"Unexpected out_projection_activations intermediates found: {offending}")

  def _assert_grads_finite_and_nonzero(self, grads, required_prefixes):
    """Fails with all non-finite leaves or missing/zero gradient prefixes."""
    failures = []
    prefix_has_nonzero = {prefix: False for prefix in required_prefixes}
    for path, leaf in jax.tree_util.tree_leaves_with_path(grads):
      key_path = tuple(getattr(key, "key", str(key)) for key in path)
      arr = np.asarray(leaf, dtype=np.float32)
      if not np.all(np.isfinite(arr)):
        failures.append(f"non-finite gradient at {key_path}")
      max_abs = float(np.max(np.abs(arr))) if arr.size > 0 else 0.0
      if max_abs > 0.0:
        for prefix in required_prefixes:
          if key_path[: len(prefix)] == prefix:
            prefix_has_nonzero[prefix] = True
    for prefix, is_nonzero in prefix_has_nonzero.items():
      if not is_nonzero:
        failures.append(f"expected finite non-zero gradient under {prefix}")
    if failures:
      self.fail("Gradient checks failed:\n" + "\n".join(failures))

  def test_feature_distillation_allows_unscanned_layers(self):
    cfg = _make_config(distill_beta=0.1, scan_layers=False)
    self.assertFalse(cfg.scan_layers)

  def test_block_boundary_features_gemma4_small(self):
    """Gemma 4 small (E2B/E4B) decoder sows block_boundary_activations at distill_layer_indices."""
    cfg = _make_gemma4_small_config(distill_beta=0.1, distill_layer_indices=[1, 3])
    decoder, embedding, inputs = self._build_gemma4_small(cfg)
    hidden_state = self._forward_jit(decoder, embedding, inputs)[1]

    model = types.SimpleNamespace(decoder=decoder)
    features = maxtext_utils.get_intermediate_value(model, "block_boundary_activations", clear=True)
    self.assertIsNotNone(features)
    batch, seq_len = inputs[0].shape
    with self.subTest(name="shape"):
      self.assertEqual(features.shape, (2, batch, seq_len, cfg.emb_dim))
    with self.subTest(name="last_layer_matches_hidden_state"):
      np.testing.assert_allclose(np.asarray(features[1]), np.asarray(hidden_state), rtol=1e-6)
    with self.subTest(name="earlier_layer_distinct_from_final"):
      self.assertFalse(np.allclose(np.asarray(features[0]), np.asarray(hidden_state), rtol=1e-6))
    with self.subTest(name="cleared_after_read"):
      self.assertFalse(hasattr(decoder, "block_boundary_activations"))
    with self.subTest(name="no_out_projection_activations"):
      self._assert_no_out_projection_intermediates(decoder)

  def test_block_boundary_features_gemma4_small_remat_disabled(self):
    """Gemma 4 small decoder also sows block_boundary_activations when remat is disabled."""
    cfg = _make_gemma4_small_config(distill_beta=0.1, distill_layer_indices=[1, 3], remat_policy="none")
    decoder, embedding, inputs = self._build_gemma4_small(cfg)
    hidden_state = self._forward_jit(decoder, embedding, inputs)[1]

    model = types.SimpleNamespace(decoder=decoder)
    features = maxtext_utils.get_intermediate_value(model, "block_boundary_activations", clear=True)
    self.assertIsNotNone(features)
    batch, seq_len = inputs[0].shape
    with self.subTest(name="shape"):
      self.assertEqual(features.shape, (2, batch, seq_len, cfg.emb_dim))
    with self.subTest(name="last_layer_matches_hidden_state"):
      np.testing.assert_allclose(np.asarray(features[1]), np.asarray(hidden_state), rtol=1e-6)
    with self.subTest(name="cleared_after_read"):
      self.assertFalse(hasattr(decoder, "block_boundary_activations"))

  def test_block_boundary_features_gemma4_small_default_all_layers(self):
    """When distill_layer_indices is None, Gemma 4 small sows all layers in order."""
    cfg = _make_gemma4_small_config(distill_beta=0.1, distill_layer_indices=None)
    decoder, embedding, inputs = self._build_gemma4_small(cfg)
    hidden_state = self._forward_jit(decoder, embedding, inputs)[1]

    model = types.SimpleNamespace(decoder=decoder)
    features = maxtext_utils.get_intermediate_value(model, "block_boundary_activations", clear=True)
    self.assertIsNotNone(features)
    batch, seq_len = inputs[0].shape
    with self.subTest(name="shape"):
      self.assertEqual(features.shape, (cfg.num_decoder_layers, batch, seq_len, cfg.emb_dim))
    with self.subTest(name="last_layer_matches_hidden_state"):
      np.testing.assert_allclose(np.asarray(features[-1]), np.asarray(hidden_state), rtol=1e-6)
    with self.subTest(name="cleared_after_read"):
      self.assertFalse(hasattr(decoder, "block_boundary_activations"))

  def test_block_boundary_features_gemma4_small_non_ascending_indices(self):
    """Gemma 4 small preserves non-ascending distill_layer_indices ordering."""
    cfg = _make_gemma4_small_config(distill_beta=0.1, distill_layer_indices=[3, 1])
    decoder, embedding, inputs = self._build_gemma4_small(cfg)
    hidden_state = self._forward_jit(decoder, embedding, inputs)[1]

    model = types.SimpleNamespace(decoder=decoder)
    features = maxtext_utils.get_intermediate_value(model, "block_boundary_activations", clear=True)
    self.assertIsNotNone(features)
    batch, seq_len = inputs[0].shape
    with self.subTest(name="shape"):
      self.assertEqual(features.shape, (2, batch, seq_len, cfg.emb_dim))
    with self.subTest(name="first_entry_matches_last_layer"):
      np.testing.assert_allclose(np.asarray(features[0]), np.asarray(hidden_state), rtol=1e-6)
    with self.subTest(name="second_entry_is_earlier_layer"):
      self.assertFalse(np.allclose(np.asarray(features[1]), np.asarray(hidden_state), rtol=1e-6))
    with self.subTest(name="cleared_after_read"):
      self.assertFalse(hasattr(decoder, "block_boundary_activations"))

  def test_block_boundary_features_gemma4_small_out_of_range_high_raises(self):
    """Out-of-range high distill_layer_indices raises ValueError in Gemma 4 small forward."""
    cfg = _make_gemma4_small_config(distill_beta=0.1)
    cfg.get_keys()["distill_layer_indices"] = [4]
    with self.assertRaisesRegex(ValueError, "out of range"):
      self._eval_forward_shape(cfg)

  def test_block_boundary_features_gemma4_small_out_of_range_negative_raises(self):
    """Negative distill_layer_indices raises ValueError in Gemma 4 small forward."""
    cfg = _make_gemma4_small_config(distill_beta=0.1)
    cfg.get_keys()["distill_layer_indices"] = [-1]
    with self.assertRaisesRegex(ValueError, "out of range"):
      self._eval_forward_shape(cfg)

  def test_block_boundary_features_gemma4_small_disabled_when_beta_zero(self):
    """Gemma 4 small does not sow block_boundary_activations when distill_beta=0.0."""
    cfg = _make_gemma4_small_config(distill_beta=0.0, distill_layer_indices=[1, 3])
    decoder, embedding, inputs = self._build_gemma4_small(cfg)
    self._forward_jit(decoder, embedding, inputs)

    model = types.SimpleNamespace(decoder=decoder)
    with self.subTest(name="no_decoder_attribute"):
      self.assertFalse(hasattr(decoder, "block_boundary_activations"))
    with self.subTest(name="intermediate_value_none"):
      self.assertIsNone(maxtext_utils.get_intermediate_value(model, "block_boundary_activations"))

  def test_block_boundary_features_gemma4_small_gradients_across_kv_shared_layers(self):
    """Gradients flow through sown block_boundary_activations across KV-shared and donor layers."""
    cfg = _make_gemma4_small_config(distill_beta=0.1, distill_layer_indices=[3])
    decoder, embedding, inputs = self._build_gemma4_small(cfg)
    graphdef, params, rest = nnx.split(decoder, nnx.Param, ...)

    def feature_loss_fn(params_in):
      dec = nnx.merge(graphdef, params_in, rest, copy=True)
      self._forward(dec, embedding, inputs)
      features = maxtext_utils.get_intermediate_value(
          types.SimpleNamespace(decoder=dec), "block_boundary_activations", clear=True
      )
      return jnp.mean(jnp.square(features.astype(jnp.float32)))

    loss, grads = jax.jit(jax.value_and_grad(feature_loss_fn))(params)
    with self.subTest(name="loss_finite_and_positive"):
      self.assertTrue(np.isfinite(float(loss)))
      self.assertGreater(float(loss), 0.0)
    with self.subTest(name="grads_finite_and_nonzero_on_kv_donor_and_shared_layers"):
      self._assert_grads_finite_and_nonzero(
          grads,
          required_prefixes=(
              ("layers_1", "self_attention", "key"),
              ("layers_1", "self_attention", "value"),
              ("layers_2", "self_attention", "query"),
              ("layers_3", "self_attention", "query"),
              ("per_layer_embedder",),
          ),
      )


class FusedLMHeadDecoderTest(unittest.TestCase):
  """Covers the `distill_fused_lm_head` output of the decoder."""

  def test_fused_head_outputs_reproduce_logits(self):
    """In training mode the decoder returns (hidden, embedding) that reproduce its logits via tied-embedding attend."""
    outputs = {}
    for fused in (False, True):
      cfg = _make_config(
          distill_fused_lm_head=fused, logits_via_embedding=True, final_logits_soft_cap=5.0, logits_dot_in_fp32=True
      )
      mesh = Mesh(maxtext_utils.create_device_mesh(cfg), cfg.mesh_axes)
      decoder = NNXDecoder(config=cfg, mesh=mesh, model_mode=MODEL_MODE_TRAIN, rngs=nnx.Rngs(params=0, dropout=1))
      embedding = Embed(
          num_embeddings=cfg.vocab_size,
          num_features=cfg.emb_dim,
          dtype=cfg.dtype,
          embedding_init=nn.initializers.normal(stddev=1.0),
          config=cfg,
          mesh=mesh,
          rngs=nnx.Rngs(0),
      )
      batch, seq_len = cfg.global_batch_size_to_train_on, cfg.max_target_length
      ids = jax.random.randint(jax.random.PRNGKey(0), (batch, seq_len), 0, cfg.vocab_size)
      segment_ids = jnp.full((batch, seq_len), DECODING_ACTIVE_SEQUENCE_INDICATOR)
      positions = jnp.broadcast_to(jnp.arange(seq_len)[None], (batch, seq_len))
      logits = decoder(
          embedding, ids, positions, decoder_segment_ids=segment_ids, deterministic=True, model_mode=MODEL_MODE_TRAIN
      )[0]
      outputs[fused] = (logits, cfg)

    reference, _ = outputs[False]
    (hidden, table), cfg = outputs[True]
    reconstructed = attend_on_embedding(hidden, table, jnp.float32, cfg)
    if cfg.normalize_embedding_logits:
      reconstructed = reconstructed / jnp.sqrt(hidden.shape[-1])
    if cfg.final_logits_soft_cap:
      reconstructed = jnp.tanh(reconstructed / cfg.final_logits_soft_cap) * cfg.final_logits_soft_cap
    np.testing.assert_allclose(
        np.asarray(reconstructed, np.float32),
        np.asarray(reference, np.float32),
        rtol=1e-5,
        atol=1e-5,
    )


if __name__ == "__main__":
  absltest.main()
