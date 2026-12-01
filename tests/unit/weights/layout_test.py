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

"""Tests for weight layout metadata: namespace flattening, leaf specs, and spec_mismatches."""

import unittest

from absl.testing import absltest
from flax import nnx
from flax.core import FrozenDict
import jax
import jax.numpy as jnp
import numpy as np

from maxtext import weights

EMB, VOCAB, EXPERTS, MOE_DIM, BLOCKS = 8, 16, 4, 6, 2

# Names every fixture below must flatten to in Names.MAXTEXT, written out by hand.
MODEL_NAMES = [
    "params-decoder-decoder_norm-scale",
    "params-decoder-layers-local_layers-mlp-routed_experts-wi_0",
    "params-decoder-layers-local_layers-mlp-routed_experts-wo",
    "params-token_embedder-embedding",
]


class MoEBiasVar(nnx.Variable):
  """Unregistered custom variable matching MaxText's MoE router bias class name."""


class Tid2EidVar(nnx.Variable):
  """Unregistered custom variable matching MaxText's hash-routing table class name."""


def _model_tree(make):
  """A Qwen3.5-shaped tree with no two leaves of the same shape or dtype pair."""
  return {
      "token_embedder": {"embedding": make((VOCAB, EMB), jnp.float32)},
      "decoder": {
          "decoder_norm": {"scale": make((EMB,), jnp.float32)},
          "layers": {
              "local_layers": {
                  "mlp": {
                      "routed_experts": {
                          "wi_0": make((EXPERTS, BLOCKS, 3, EMB, MOE_DIM), jnp.bfloat16),
                          "wo": make((EXPERTS, BLOCKS, 3, MOE_DIM, EMB), jnp.bfloat16),
                      }
                  }
              }
          },
      },
  }


def _zeros(shape, dtype):
  return jnp.zeros(shape, dtype)


class _Norm(nnx.Module):

  def __init__(self):
    self.scale = nnx.Param(jnp.ones((EMB,), jnp.float32))


class _TinyModel(nnx.Module):

  def __init__(self):
    self.decoder_norm = _Norm()
    self.embedding = nnx.Param(jnp.ones((VOCAB, EMB), jnp.bfloat16))


class _MixedVarsModule(nnx.Module):
  """Module combining trainable params, custom MoE variables, and non-weight NNX state."""

  def __init__(self):
    self.kernel = nnx.Param(jnp.ones((4, 4), jnp.bfloat16))
    self.lora_a = nnx.LoRAParam(jnp.ones((4, 2), jnp.float32))
    self.gate_bias = MoEBiasVar(jnp.zeros((EXPERTS,), jnp.float32))
    self.tid2eid = Tid2EidVar(jnp.zeros((VOCAB, 2), jnp.int32))
    self.kv_cache = nnx.Cache(jnp.zeros((2, 4), jnp.bfloat16))
    self.rng_state = nnx.RngState(jnp.zeros((2,), jnp.uint32))
    self.inter = nnx.Intermediate(jnp.zeros((4,), jnp.float32))
    self.batch_stat = nnx.BatchStat(jnp.zeros((4,), jnp.float32))
    self.fixed_routing_key = nnx.Variable(jnp.zeros((2,), jnp.uint32))


class _BaseWrappedModule(nnx.Module):

  def __init__(self):
    self.base = _MixedVarsModule()


class FlattenLeavesTest(unittest.TestCase):

  def test_trainer_and_rollout_wrappers_yield_the_same_names(self):
    trainer = {"base": _model_tree(_zeros)}
    rollout = {"model": {"model": _model_tree(_zeros)}}
    self.assertEqual(sorted(weights.flatten_leaves(trainer)), MODEL_NAMES)
    self.assertEqual(sorted(weights.flatten_leaves(rollout)), MODEL_NAMES)
    self.assertEqual(sorted(weights.flatten_leaves(_model_tree(_zeros))), MODEL_NAMES)

  def test_non_weight_state_is_dropped_before_wrappers_are_stripped(self):
    rollout = {"model": _model_tree(_zeros)}
    rollout["model"]["decoder"]["cache"] = {"key": _zeros((2, 3), jnp.float32)}
    rollout["model"]["decoder"]["_intermediates"] = {"x": _zeros((2,), jnp.float32)}
    rollout["model"]["decoder"]["fixed_routing_key"] = _zeros((2,), jnp.uint32)
    rollout["rngs"] = {"default": {"count": _zeros((), jnp.uint32)}}
    self.assertEqual(sorted(weights.flatten_leaves(rollout)), MODEL_NAMES)

  def test_a_root_not_shared_by_every_weight_is_kept(self):
    tree = {"base": {"a": _zeros((1,), jnp.float32)}, "vision": {"b": _zeros((2,), jnp.float32)}}
    self.assertEqual(sorted(weights.flatten_leaves(tree)), ["params-base-a", "params-vision-b"])

  def test_two_different_wrapper_roots_side_by_side_are_kept(self):
    tree = {"base": {"a": _zeros((1,), jnp.float32)}, "model": {"b": _zeros((2,), jnp.float32)}}
    self.assertEqual(sorted(weights.flatten_leaves(tree)), ["params-base-a", "params-model-b"])

  def test_a_weight_named_like_a_wrapper_is_kept(self):
    self.assertEqual(list(weights.flatten_leaves({"model": _zeros((1,), jnp.float32)})), ["params-model"])

  def test_integer_keys_fold_in_maxtext_and_stay_dotted_in_hf(self):
    tree = {"layers": {0: {"w": _zeros((1,), jnp.float32)}, 1: {"w": _zeros((2,), jnp.float32)}}}
    self.assertEqual(sorted(weights.flatten_leaves(tree)), ["params-layers_0-w", "params-layers_1-w"])
    self.assertEqual(
        sorted(weights.flatten_leaves(tree, names=weights.Names.HF)),
        ["layers.0.w", "layers.1.w"],
    )

  def test_nnx_state_and_frozen_dict_are_unwrapped_to_arrays(self):
    state = nnx.state(_TinyModel(), nnx.Param)
    flat = weights.flatten_leaves(state)
    self.assertEqual(sorted(flat), ["params-decoder_norm-scale", "params-embedding"])
    self.assertIsInstance(flat["params-embedding"], jax.Array)
    frozen = FrozenDict({"base": {"decoder_norm": {"scale": np.ones((EMB,), np.float32)}}})
    self.assertEqual(list(weights.flatten_leaves(frozen)), ["params-decoder_norm-scale"])

  def test_param_leaves_in_plain_dict_are_unwrapped_and_non_weight_vars_dropped(self):
    tree = {
        "decoder": {
            "w": nnx.Param(jnp.ones((2, 3), jnp.bfloat16)),
            "lora": nnx.LoRAParam(jnp.ones((2, 1), jnp.float32)),
            "bias": MoEBiasVar(jnp.zeros((4,), jnp.float32)),
            "tid2eid": Tid2EidVar(jnp.zeros((4, 2), jnp.int32)),
            "cache": nnx.Cache(jnp.zeros((2,), jnp.bfloat16)),
            "bare": nnx.Variable(jnp.zeros((2,), jnp.uint32)),
        }
    }
    flat = weights.flatten_leaves(tree)
    self.assertEqual(
        sorted(flat),
        [
            "MoEBiasVar-decoder-bias",
            "Tid2EidVar-decoder-tid2eid",
            "params-decoder-lora",
            "params-decoder-w",
        ],
    )
    self.assertIsInstance(flat["params-decoder-w"], jax.Array)
    self.assertIsInstance(flat["MoEBiasVar-decoder-bias"], jax.Array)

  def test_base_wrapped_nnx_state_strips_wrapper_before_collection_prefix(self):
    state = nnx.state(_BaseWrappedModule())
    self.assertEqual(
        sorted(weights.flatten_leaves(state, names=weights.Names.MAXTEXT)),
        ["MoEBiasVar-gate_bias", "Tid2EidVar-tid2eid", "params-kernel", "params-lora_a"],
    )
    plain = {"base": {"layers": {0: {"w": {"value": _zeros((2,), jnp.float32)}}}}}
    self.assertEqual(list(weights.flatten_leaves(plain, names=weights.Names.MAXTEXT)), ["params-layers_0-w"])
    # Existing collection root in dict is preserved without duplicating the prefix.
    prefixed = {"params": {"decoder": {"w": nnx.Param(_zeros((2,), jnp.float32))}}}
    self.assertEqual(list(weights.flatten_leaves(prefixed)), ["params-decoder-w"])

  def test_hf_namespace_never_strips_wrapper_roots_and_strips_trailing_value(self):
    nested = {"model": {"layers": {0: {"weight": {"value": _zeros((2, 2), jnp.bfloat16)}}}}}
    self.assertEqual(list(weights.flatten_leaves(nested, names=weights.Names.HF)), ["model.layers.0.weight"])

    base_wrapped = {"base": {"weight": _zeros((2,), jnp.float32)}}
    self.assertEqual(list(weights.flatten_leaves(base_wrapped, names=weights.Names.HF)), ["base.weight"])

    state = nnx.state(_BaseWrappedModule())
    hf_flat = weights.flatten_leaves(state, names=weights.Names.HF)
    self.assertEqual(
        sorted(hf_flat),
        ["base.gate_bias", "base.kernel", "base.lora_a", "base.tid2eid"],
    )

  def test_vllm_flat_dict_inference_only_segments_filtered_and_value_stripped(self):
    runner_state = {
        "model.layers.0.self_attn.q_proj.weight.value": _zeros((4, 4), jnp.bfloat16),
        "model.layers.0.self_attn.rotary_emb.cos_sin_cache": _zeros((16, 4), jnp.float32),
        "model.layers.0.self_attn.cached_prefill_key": _zeros((2, 4), jnp.bfloat16),
        "model.layers.0.self_attn.cached_prefill_value": _zeros((2, 4), jnp.bfloat16),
        "model.hash_indices_table": _zeros((8,), jnp.int32),
        "model.tpu_hash_indices_table": _zeros((8,), jnp.int32),
        "model.lm_head.weight": _zeros((VOCAB, EMB), jnp.bfloat16),
    }
    flat = weights.flatten_leaves(runner_state, names=weights.Names.HF)
    self.assertEqual(sorted(flat), ["model.layers.0.self_attn.q_proj.weight", "model.lm_head.weight"])

  def test_mixed_int_and_str_sibling_keys_in_nnx_state_and_invalid_namespace(self):
    mixed = nnx.State({0: nnx.Param(jnp.zeros((2,), jnp.float32)), "scale": nnx.Param(jnp.zeros((3,), jnp.float32))})
    self.assertEqual(sorted(weights.flatten_leaves(mixed)), ["params-0", "params-scale"])
    with self.assertRaisesRegex(ValueError, "Unsupported namespace"):
      weights.flatten_leaves({"w": _zeros((2,), jnp.float32)}, names="maxtext")  # type: ignore[arg-type]


class LeafSpecsAndMismatchesTest(unittest.TestCase):

  def test_specs_carry_exact_shape_and_dtype(self):
    specs = weights.leaf_specs({"base": _model_tree(_zeros)})
    self.assertEqual(len(specs), 4)
    self.assertEqual(
        {name: (spec.shape, spec.dtype) for name, spec in specs.items()},
        {
            "params-token_embedder-embedding": ((16, 8), np.dtype("float32")),
            "params-decoder-decoder_norm-scale": ((8,), np.dtype("float32")),
            "params-decoder-layers-local_layers-mlp-routed_experts-wi_0": ((4, 2, 3, 8, 6), np.dtype(jnp.bfloat16)),
            "params-decoder-layers-local_layers-mlp-routed_experts-wo": ((4, 2, 3, 6, 8), np.dtype(jnp.bfloat16)),
        },
    )

  def test_specs_need_no_tensor_values(self):
    abstract = {"model": _model_tree(jax.ShapeDtypeStruct)}
    self.assertEqual(weights.leaf_specs(abstract), weights.leaf_specs({"base": _model_tree(np.zeros)}))

  def test_sharding_is_recorded_for_device_arrays_and_none_for_host_arrays(self):
    device = weights.leaf_specs({"w": jnp.zeros((2,), jnp.float32)})["params-w"]
    host = weights.leaf_specs({"w": np.zeros((2,), np.float32)})["params-w"]
    self.assertEqual(device.sharding, jnp.zeros((2,), jnp.float32).sharding)
    self.assertIsNone(host.sharding)

  def test_spec_mismatches_ignores_sharding_and_catches_equal_itemsize_dtypes(self):
    dev_sharding = jnp.zeros((2,), jnp.bfloat16).sharding
    produced = {
        "a": weights.LeafSpec((4, 4), np.dtype(jnp.bfloat16), dev_sharding),
        "b": weights.LeafSpec((4, 4), np.dtype(jnp.float8_e4m3fn), None),
    }
    expected_same = {
        "a": weights.LeafSpec((4, 4), np.dtype(jnp.bfloat16), None),
        "b": weights.LeafSpec((4, 4), np.dtype(jnp.float8_e4m3fn), dev_sharding),
    }
    self.assertEqual(weights.spec_mismatches(produced, expected_same), [])

    expected_diff_dtype = {
        "a": weights.LeafSpec((4, 4), np.dtype(np.float16), None),
        "b": weights.LeafSpec((4, 4), np.dtype(np.int8), None),
    }
    mismatches = weights.spec_mismatches(produced, expected_diff_dtype)
    self.assertEqual(len(mismatches), 2)
    self.assertIn("dtype mismatch: a", mismatches[0])
    self.assertIn("dtype mismatch: b", mismatches[1])

  def test_spec_mismatches_reports_missing_unexpected_and_shape_diffs(self):
    produced = {
        "both": weights.LeafSpec((3, 5), np.dtype(jnp.bfloat16)),
        "extra": weights.LeafSpec((2,), np.dtype(np.float32)),
        "shared": weights.LeafSpec((4, 8), np.dtype(np.float32)),
    }
    expected = {
        "both": weights.LeafSpec((5, 3), np.dtype(np.float16)),
        "missing": weights.LeafSpec((3,), np.dtype(np.float32)),
        "shared": weights.LeafSpec((8, 4), np.dtype(np.float32)),
    }
    mismatches = weights.spec_mismatches(produced, expected)
    self.assertEqual(len(mismatches), 4)
    self.assertTrue(mismatches[0].startswith("missing: missing"))
    self.assertTrue(mismatches[1].startswith("unexpected: extra"))
    self.assertTrue(mismatches[2].startswith("shape/dtype mismatch: both"))
    self.assertTrue(mismatches[3].startswith("shape mismatch: shared"))

  def test_weights_public_exports_match_m1_contract(self):
    expected_exports = {
        "Layout",
        "LeafSpec",
        "Names",
        "PlanError",
        "ScanInfo",
        "flatten_leaves",
        "leaf_specs",
        "spec_mismatches",
    }
    self.assertEqual(set(weights.__all__), expected_exports)


if __name__ == "__main__":
  absltest.main()
