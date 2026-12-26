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

"""Unit tests for the pipeline parallelism helpers in maxtext.utils.pipeline_utils."""

import re
import unittest

from absl.testing import absltest
from absl.testing import parameterized
from flax import nnx
import jax
import jax.numpy as jnp
from jax.sharding import AxisType
from jax.sharding import Mesh
from jax.sharding import PartitionSpec as P
from jax.sharding import reshard
import numpy as np
import pytest

from maxtext.common.common_types import ShardMode
from maxtext.utils import jax_reduced_compat
from maxtext.utils import pipeline_utils

pytestmark = pytest.mark.cpu_only


# The axes from_repeat_weights_to_bsw and get_current_weights_from_bsw remove ("expert" is added for non-MoE weights).
AXES_TO_REMOVE = ["fsdp", "fsdp_transpose", "context"]
# cp-as-ep: 'context' co-sharded with 'expert' on the routed-expert dim (exp -> ['context', 'expert']).
CP_AS_EP = ("context", "expert")


def _moe_layer_specs():
  """Full physical specs ([circular_repeats, stage, ...]) of one DeepSeek MoE decoder layer under cp-as-ep."""
  return {
      "DeepSeekMoeBlock_0": {
          "MoeBlock_0": {
              "wi_0": P(None, "stage", CP_AS_EP, "fsdp", "tensor"),
              "wo": P(None, "stage", CP_AS_EP, "tensor", ("fsdp", "fsdp_transpose")),
          },
          "shared_experts": {"wi_0": {"kernel": P(None, "stage", ("fsdp", "context", "expert"), "tensor")}},
      },
      "self_attention": {"out": {"kernel": P(None, "stage", "tensor", None, "expert")}},
  }


class GetMeshAxisDimIndicesTest(unittest.TestCase):
  """Tests for get_mesh_axis_dim_indices."""

  def test_finds_dimension_sharded_over_axis(self):
    specs = {"kernel": P("stage", "fsdp", "tensor"), "bias": P("stage", "tensor")}
    result = pipeline_utils.get_mesh_axis_dim_indices(specs, "fsdp")
    self.assertEqual(result, {"kernel": 1, "bias": -1})

  def test_defaults_to_fsdp_axis(self):
    specs = {"kernel": P("stage", "fsdp", "tensor")}
    self.assertEqual(pipeline_utils.get_mesh_axis_dim_indices(specs), {"kernel": 1})

  def test_finds_axis_inside_compound_entry(self):
    specs = {"kernel": P("stage", ("fsdp", "tensor"), None)}
    self.assertEqual(pipeline_utils.get_mesh_axis_dim_indices(specs, "tensor"), {"kernel": 1})

  def test_unsharded_spec_returns_minus_one(self):
    specs = {"kernel": P(None, None)}
    self.assertEqual(pipeline_utils.get_mesh_axis_dim_indices(specs, "fsdp"), {"kernel": -1})

  def test_preserves_tree_structure(self):
    specs = {"a": {"b": P("fsdp")}, "c": [P(None, "fsdp")]}
    result = pipeline_utils.get_mesh_axis_dim_indices(specs, "fsdp")
    self.assertEqual(result, {"a": {"b": 0}, "c": [1]})


class RemoveGatheredMeshAxesTest(parameterized.TestCase):
  """Tests for remove_gathered_mesh_axes."""

  def test_moe_block_keeps_context_co_sharded_with_expert(self):
    self.assertEqual(
        pipeline_utils.remove_gathered_mesh_axes(P(CP_AS_EP, ("fsdp",), "tensor"), True, list(AXES_TO_REMOVE)),
        P(CP_AS_EP, None, "tensor"),
    )

  def test_moe_block_removes_context_not_co_sharded_with_expert(self):
    self.assertEqual(
        pipeline_utils.remove_gathered_mesh_axes(P("context", ("fsdp", "context"), "expert"), True, list(AXES_TO_REMOVE)),
        P(None, None, "expert"),
    )

  def test_non_moe_removes_expert_and_context(self):
    self.assertEqual(
        pipeline_utils.remove_gathered_mesh_axes(
            P(("fsdp", "context", "expert"), "tensor", "expert"), False, list(AXES_TO_REMOVE)
        ),
        P(None, "tensor", None),
    )

  def test_does_not_mutate_axes_to_remove(self):
    axes_to_remove = list(AXES_TO_REMOVE)
    pipeline_utils.remove_gathered_mesh_axes(P("expert"), False, axes_to_remove)
    self.assertEqual(axes_to_remove, AXES_TO_REMOVE)

  def test_replaces_removed_axes_with_none(self):
    result = pipeline_utils.remove_gathered_mesh_axes(
        P("stage", "fsdp", "tensor"), is_moe_block_0=True, axes_to_remove=["fsdp"]
    )
    self.assertEqual(result, P("stage", None, "tensor"))

  def test_keeps_unlisted_axes_and_none_entries(self):
    result = pipeline_utils.remove_gathered_mesh_axes(
        P("stage", None, "tensor"), is_moe_block_0=True, axes_to_remove=["fsdp"]
    )
    self.assertEqual(result, P("stage", None, "tensor"))

  def test_compound_entry_keeps_members_that_are_not_removed(self):
    result = pipeline_utils.remove_gathered_mesh_axes(
        P(("fsdp", "tensor"), None), is_moe_block_0=True, axes_to_remove=["fsdp"]
    )
    self.assertEqual(result, P(("tensor",), None))

  def test_non_partition_spec_is_returned_unchanged(self):
    sentinel = object()
    self.assertIs(pipeline_utils.remove_gathered_mesh_axes(sentinel, False, ["fsdp"]), sentinel)
    self.assertIsNone(pipeline_utils.remove_gathered_mesh_axes(None, False, ["fsdp"]))

  def test_unsupported_axis_type_raises(self):
    with self.assertRaisesRegex(ValueError, "Unsupported_axis_type"):
      pipeline_utils.remove_gathered_mesh_axes(P(1), is_moe_block_0=True, axes_to_remove=["fsdp"])


class DeriveStageWeightPartitionSpecsTest(parameterized.TestCase):
  """Tests for derive_stage_weight_partition_specs."""

  def test_moe_weights_after_non_moe_weights_keep_expert_sharding(self):
    # A sequential multi-layer stage visits layers_0's non-MoE weights before layers_1's routed experts: the one
    # axes_to_remove list shared by every leaf must not pick up "expert" along the way.
    expected_layer = {
        "DeepSeekMoeBlock_0": {
            "MoeBlock_0": {
                "wi_0": P("stage", CP_AS_EP, None, "tensor"),
                "wo": P("stage", CP_AS_EP, "tensor", None),
            },
            "shared_experts": {"wi_0": {"kernel": P("stage", None, "tensor")}},
        },
        "self_attention": {"out": {"kernel": P("stage", "tensor", None, None)}},
    }
    self.assertEqual(
        pipeline_utils.derive_stage_weight_partition_specs(
            {"layers_0": _moe_layer_specs(), "layers_1": _moe_layer_specs()}, list(AXES_TO_REMOVE)
        ),
        {"layers_0": expected_layer, "layers_1": expected_layer},
    )

  def test_drops_leading_dimension_and_gathered_axes(self):
    specs = {"kernel": P("stage", "fsdp", "tensor"), "scale": P("stage", "tensor")}
    result = pipeline_utils.derive_stage_weight_partition_specs(specs, ["fsdp", "context"])
    self.assertEqual(result, {"kernel": P(None, "tensor"), "scale": P("tensor")})

  @parameterized.named_parameters(
      ("sibling_sorts_before", "Attention"),
      ("sibling_sorts_after", "self_attention"),
  )
  def test_moe_result_does_not_depend_on_sibling_traversal_order(self, sibling_name):
    specs = {
        "MoeBlock_0": {"wi_0": P("stage", "expert", "fsdp", "tensor")},
        sibling_name: {"query": P("stage", "fsdp", "tensor")},
    }
    result = pipeline_utils.derive_stage_weight_partition_specs(specs, ["fsdp"])
    self.assertEqual(result["MoeBlock_0"]["wi_0"], P("expert", None, "tensor"))


class StripPipelineRepeatLogicalAxisTest(unittest.TestCase):
  """Tests for strip_pipeline_repeat_logical_axis."""

  def test_removes_circular_repeats_from_every_spec(self):
    specs = {
        "kernel": P("circular_repeats", "layers", "embed"),
        "scale": P("layers", "circular_repeats", "norm"),
    }
    result = pipeline_utils.strip_pipeline_repeat_logical_axis(specs)
    self.assertEqual(result, {"kernel": P("layers", "embed"), "scale": P("layers", "norm")})

  def test_keeps_other_entries_in_order_including_none(self):
    result = pipeline_utils.strip_pipeline_repeat_logical_axis({"kernel": P("layers", None, "embed")})
    self.assertEqual(result, {"kernel": P("layers", None, "embed")})

  def test_none_spec_returns_none(self):
    self.assertIsNone(pipeline_utils.strip_pipeline_repeat_logical_axis(None))


class IsSpecLeafTest(unittest.TestCase):
  """Tests for is_spec_leaf."""

  def test_partition_spec_and_none_are_leaves(self):
    self.assertTrue(pipeline_utils.is_spec_leaf(P("fsdp", None)))
    self.assertTrue(pipeline_utils.is_spec_leaf(P()))
    self.assertTrue(pipeline_utils.is_spec_leaf(None))

  def test_other_values_are_not_leaves(self):
    for value in ("fsdp", ("fsdp", None), {"a": P("fsdp")}, [P("fsdp")], 0):
      with self.subTest(value=value):
        self.assertFalse(pipeline_utils.is_spec_leaf(value))

  def test_treats_none_as_a_leaf_when_used_with_tree_map(self):
    specs = {"a": P("fsdp"), "b": None}
    result = jax.tree.map(lambda p: "leaf", specs, is_leaf=pipeline_utils.is_spec_leaf)
    self.assertEqual(result, {"a": "leaf", "b": "leaf"})


class IsStaticParamTest(unittest.TestCase):
  """Tests for is_static_param."""

  def test_matches_nnx_param(self):
    self.assertTrue(pipeline_utils.is_static_param((), nnx.Param(jnp.ones(2))))

  def test_matches_fp8_overwrite_with_gradient_variable_by_class_name(self):
    fp8_variable_cls = type("_overwrite_with_gradient", (), {})
    self.assertTrue(pipeline_utils.is_static_param((), fp8_variable_cls()))

  def test_rejects_non_param_variables(self):
    self.assertFalse(pipeline_utils.is_static_param((), nnx.BatchStat(jnp.ones(2))))
    self.assertFalse(pipeline_utils.is_static_param((), nnx.Intermediate(jnp.ones(2))))
    self.assertFalse(pipeline_utils.is_static_param((), jnp.ones(2)))


class NnxStateFlattenTest(unittest.TestCase):
  """Tests for flatten_nnx_state / unflatten_nnx_state."""

  @staticmethod
  def _variables(state):
    return jax.tree.leaves(state, is_leaf=lambda x: isinstance(x, nnx.Variable))

  def test_round_trip_preserves_values_variable_types_and_structure(self):
    state = nnx.state(nnx.BatchNorm(3, rngs=nnx.Rngs(0)))
    flat = pipeline_utils.flatten_nnx_state(state)
    restored = pipeline_utils.unflatten_nnx_state(*flat)

    self.assertEqual(jax.tree.structure(restored), jax.tree.structure(state))
    original_vars, restored_vars = self._variables(state), self._variables(restored)
    self.assertEqual([type(v) for v in restored_vars], [type(v) for v in original_vars])
    for original, new in zip(jax.tree.leaves(state), jax.tree.leaves(restored)):
      np.testing.assert_array_equal(new, original)

  def test_flatten_reports_variable_flags_types_and_raw_arrays(self):
    state = nnx.state(nnx.Linear(2, 3, rngs=nnx.Rngs(0)))
    arrays, _, is_var_flags, var_types, var_metadata = pipeline_utils.flatten_nnx_state(state)

    self.assertEqual(len(arrays), 2)
    self.assertTrue(all(is_var_flags))
    self.assertEqual(var_types, [nnx.Param, nnx.Param])
    self.assertEqual(len(var_metadata), 2)
    for array in arrays:
      self.assertNotIsInstance(array, nnx.Variable)

  def test_round_trip_preserves_variable_metadata(self):
    state = {"w": nnx.Param(jnp.ones((2, 2)), my_tag="kept")}
    restored = pipeline_utils.unflatten_nnx_state(*pipeline_utils.flatten_nnx_state(state))
    self.assertEqual(restored["w"].get_metadata("my_tag"), "kept")

  def test_plain_array_leaves_pass_through(self):
    state = {"a": jnp.arange(3)}
    arrays, treedef, is_var_flags, var_types, var_metadata = pipeline_utils.flatten_nnx_state(state)

    self.assertEqual(is_var_flags, [False])
    self.assertEqual(var_types, [None])
    self.assertEqual(var_metadata, [{}])
    restored = pipeline_utils.unflatten_nnx_state(arrays, treedef, is_var_flags, var_types, var_metadata)
    np.testing.assert_array_equal(restored["a"], state["a"])


class AdvanceRngStateTest(unittest.TestCase):
  """Tests for advance_rng_state."""

  @staticmethod
  def _rng_state():
    class _Module(nnx.Module):

      def __init__(self, rngs):
        self.dropout = nnx.Dropout(0.5, rngs=rngs)

    return nnx.state(_Module(nnx.Rngs(0)), nnx.RngState)

  @staticmethod
  def _variables_by_type(state, variable_type):
    leaves = jax.tree.leaves(state, is_leaf=lambda x: isinstance(x, nnx.Variable))
    return [v for v in leaves if isinstance(v, variable_type)]

  def test_folds_iteration_into_every_rng_key(self):
    state = self._rng_state()
    advanced = pipeline_utils.advance_rng_state(state, 3)

    old_keys = self._variables_by_type(state, nnx.RngKey)
    new_keys = self._variables_by_type(advanced, nnx.RngKey)
    self.assertGreater(len(old_keys), 0)
    for old, new in zip(old_keys, new_keys):
      expected = jax.random.fold_in(old[...], 3)
      np.testing.assert_array_equal(jax.random.key_data(new[...]), jax.random.key_data(expected))

  def test_leaves_rng_counters_untouched(self):
    state = self._rng_state()
    advanced = pipeline_utils.advance_rng_state(state, 3)

    old_counts = self._variables_by_type(state, nnx.RngCount)
    new_counts = self._variables_by_type(advanced, nnx.RngCount)
    self.assertGreater(len(old_counts), 0)
    for old, new in zip(old_counts, new_counts):
      self.assertEqual(new[...].dtype, jnp.uint32)
      np.testing.assert_array_equal(new[...], old[...])

  def test_different_iterations_give_different_keys(self):
    state = self._rng_state()

    def key_data_at(iteration):
      advanced = pipeline_utils.advance_rng_state(state, iteration)
      return [jax.random.key_data(v[...]) for v in self._variables_by_type(advanced, nnx.RngKey)]

    for key_0, key_1 in zip(key_data_at(0), key_data_at(1)):
      self.assertFalse(np.array_equal(key_0, key_1))

  def test_does_not_modify_input_state(self):
    state = self._rng_state()
    before = [jax.random.key_data(v[...]) for v in self._variables_by_type(state, nnx.RngKey)]
    pipeline_utils.advance_rng_state(state, 5)
    after = [jax.random.key_data(v[...]) for v in self._variables_by_type(state, nnx.RngKey)]
    for old, new in zip(before, after):
      np.testing.assert_array_equal(new, old)

  def test_folds_each_key_of_a_stacked_key_array(self):
    stacked = jax.random.split(jax.random.key(0), 4)
    state = {"rngs": {"key": nnx.RngKey(stacked, tag="default")}}
    advanced = pipeline_utils.advance_rng_state(state, 7)

    expected = jax.vmap(lambda k: jax.random.fold_in(k, 7))(stacked)
    np.testing.assert_array_equal(jax.random.key_data(advanced["rngs"]["key"][...]), jax.random.key_data(expected))


class LinenCollectionConversionTest(unittest.TestCase):
  """Tests for arrays_to_linen_collection / linen_collection_to_arrays."""

  def test_round_trip_preserves_order(self):
    keys = ["w", "b", "scale"]
    arrays = [jnp.zeros(1), jnp.ones(2), jnp.full((3,), 2.0)]
    collection = pipeline_utils.arrays_to_linen_collection(arrays, keys)

    self.assertEqual(list(collection), keys)
    restored = pipeline_utils.linen_collection_to_arrays(collection, keys)
    self.assertEqual(len(restored), len(arrays))
    for original, new in zip(arrays, restored):
      self.assertIs(new, original)

  def test_extraction_follows_requested_key_order(self):
    collection = {"a": 1, "b": 2, "c": 3}
    self.assertEqual(pipeline_utils.linen_collection_to_arrays(collection, ["c", "a"]), [3, 1])


class PipelineContextTest(unittest.TestCase):
  """Tests for PipelineContext."""

  def test_captures_pipeline_methods_and_is_not_a_pytree(self):
    class _FakePipeline:
      """Exposes the four attributes PipelineContext captures from a pipeline module."""

      weight_prefetching = True

      def run_one_iteration(self):
        return "run"

      def from_all_variables_to_repeat_weights(self):
        return "repeat"

      def from_repeat_weights_to_bsw(self):
        return "bsw"

    pipeline = _FakePipeline()
    context = pipeline_utils.PipelineContext(pipeline)

    self.assertTrue(context.weight_prefetching)
    self.assertEqual(context.run_one_iteration(), "run")
    self.assertEqual(context.from_all_variables_to_repeat_weights(), "repeat")
    self.assertEqual(context.from_repeat_weights_to_bsw(), "bsw")
    # JAX must treat the context as an opaque leaf so it never tries to flatten captured attributes.
    self.assertEqual(jax.tree.leaves(context), [context])


class GradientAccumulationScanTest(unittest.TestCase):
  """create_gradient_accumulation_scan must match the gradients of a plain jax.lax.scan over the same step."""

  class _FakeModel:
    """Stands in for the pipeline module: one microbatch step and its remat policy."""

    def run_one_iteration(
        self, lightweight_state, bsw, positions, segment_ids, deterministic, model_mode, logical_partition_spec=None
    ):
      del positions, segment_ids, deterministic, model_mode, logical_partition_spec
      return jnp.tanh(lightweight_state @ bsw["w"] + bsw["b"])

    def get_pipeline_remat_policy(self):
      return jax.checkpoint_policies.nothing_saveable

  def setUp(self):
    super().setUp()
    key_state, key_w, key_b = jax.random.split(jax.random.key(0), 3)
    self.length = 4
    self.model = self._FakeModel()
    self.loop_state = jax.random.normal(key_state, (2, 3))
    self.bsw = {"w": 0.5 * jax.random.normal(key_w, (3, 3)), "b": 0.1 * jax.random.normal(key_b, (3,))}
    self.positions = jnp.arange(3)
    self.segment_ids = jnp.ones((3,), dtype=jnp.int32)

  def _custom_scan(self, loop_state, bsw):
    scan = pipeline_utils.create_gradient_accumulation_scan(self.model, self.length)
    return scan(loop_state, bsw, self.positions, self.segment_ids)

  def _reference_scan(self, loop_state, bsw):
    def step(carry, _):
      return self.model.run_one_iteration(carry, bsw, self.positions, self.segment_ids, True, None), None

    final, _ = jax.lax.scan(step, loop_state, None, length=self.length)
    return final, bsw

  @staticmethod
  def _loss(outputs):
    final, bsw_out = outputs
    # The bsw passthrough term checks that its cotangent is added to the accumulated scan gradient.
    return jnp.sum(final**2) + 3.0 * jnp.sum(bsw_out["w"]) + jnp.sum(bsw_out["b"] ** 2)

  def test_forward_matches_reference_scan(self):
    final, bsw_out = self._custom_scan(self.loop_state, self.bsw)
    expected_final, _ = self._reference_scan(self.loop_state, self.bsw)

    np.testing.assert_allclose(final, expected_final, rtol=1e-6, atol=1e-6)
    jax.tree.map(np.testing.assert_array_equal, bsw_out, self.bsw)

  def test_gradients_match_reference_scan(self):
    custom_grads = jax.grad(lambda s, b: self._loss(self._custom_scan(s, b)), argnums=(0, 1))(self.loop_state, self.bsw)
    reference_grads = jax.grad(lambda s, b: self._loss(self._reference_scan(s, b)), argnums=(0, 1))(
        self.loop_state, self.bsw
    )

    jax.tree.map(
        lambda got, want: np.testing.assert_allclose(got, want, rtol=1e-5, atol=1e-5), custom_grads, reference_grads
    )

  def test_gradients_survive_jit(self):
    grad_fn = jax.grad(lambda s, b: self._loss(self._custom_scan(s, b)), argnums=(0, 1))
    eager = grad_fn(self.loop_state, self.bsw)
    jitted = jax.jit(grad_fn)(self.loop_state, self.bsw)

    jax.tree.map(lambda got, want: np.testing.assert_allclose(got, want, rtol=1e-5, atol=1e-5), jitted, eager)


def _one_device_mesh(axis_types):
  return Mesh(np.asarray(jax.devices()[:1]).reshape((1, 1, 1)), ("data", "stage", "fsdp"), axis_types=axis_types)


class PipelineStageMeshTest(unittest.TestCase):
  """pipeline_stage_mesh and the PartitionSpec helpers the pipeline uses under shard_mode=explicit."""

  def test_only_stage_becomes_auto_under_explicit(self):
    mesh = _one_device_mesh((AxisType.Explicit,) * 3)
    stage_mesh = pipeline_utils.pipeline_stage_mesh(mesh, ShardMode.EXPLICIT)
    self.assertEqual(stage_mesh.axis_types, (AxisType.Explicit, AxisType.Auto, AxisType.Explicit))
    self.assertEqual(stage_mesh.axis_names, mesh.axis_names)
    self.assertTrue((stage_mesh.devices == mesh.devices).all())

  def test_unchanged_under_auto(self):
    mesh = _one_device_mesh((AxisType.Auto,) * 3)
    self.assertIs(pipeline_utils.pipeline_stage_mesh(mesh, ShardMode.AUTO), mesh)

  def test_remove_mesh_axis(self):
    self.assertIsNone(pipeline_utils.remove_mesh_axis(None, "stage"))
    self.assertIsNone(pipeline_utils.remove_mesh_axis("stage", "stage"))
    self.assertEqual(pipeline_utils.remove_mesh_axis("fsdp", "stage"), "fsdp")
    self.assertEqual(pipeline_utils.remove_mesh_axis(("stage", "fsdp"), "stage"), ("fsdp",))
    self.assertIsNone(pipeline_utils.remove_mesh_axis(("stage",), "stage"))

  def test_remove_mesh_axis_from_spec_keeps_reduced(self):
    spec = P("stage", ("stage", "fsdp"), None, reduced={"data"})
    self.assertEqual(pipeline_utils.remove_mesh_axis_from_spec(spec, "stage"), P(None, ("fsdp",), None, reduced={"data"}))


class TagWeightGradReducedTest(unittest.TestCase):
  """tag_weight_grad_reduced, which pipeline_unreduced_weight_grads applies to the gathered BSW stage weights."""

  def test_skips_axes_the_weight_is_sharded_on(self):
    token_axes = frozenset({"fsdp", "expert"})
    self.assertEqual(
        pipeline_utils.tag_weight_grad_reduced(P("stage", None, None), token_axes),
        P("stage", None, None, reduced={"fsdp", "expert"}),
    )
    # An expert weight is sharded over 'expert'; its gradient is only partial over the remaining token axes.
    self.assertEqual(
        pipeline_utils.tag_weight_grad_reduced(P("stage", "expert", None), token_axes),
        P("stage", "expert", None, reduced={"fsdp"}),
    )
    self.assertEqual(
        pipeline_utils.tag_weight_grad_reduced(P("stage", ("fsdp", "expert")), token_axes), P("stage", ("fsdp", "expert"))
    )
    self.assertIsNone(pipeline_utils.tag_weight_grad_reduced(None, token_axes))
    self.assertEqual(pipeline_utils.tag_weight_grad_reduced(P("stage"), frozenset()), P("stage"))


def _num_all_reduces_in_loops(hlo_text):
  """Counts all-reduce ops inside while-loop bodies of an optimized HLO module."""
  bodies = set(re.findall(r"body=%([\w.\-]+)", hlo_text))
  count, current = 0, None
  for line in hlo_text.splitlines():
    header = re.match(r"^(?:ENTRY )?%(\S+) .*\{\s*$", line)
    if header:
      current = header.group(1)
    elif re.match(r'^\}(, execution_thread="[^"]*")?\s*$', line):
      current = None
    elif current in bodies and re.search(r" all-reduce(-start)?\(", line):
      count += 1
  return count


@unittest.skipUnless(
    jax_reduced_compat.jax_supports_reduced_stage_weights(),
    f"pipeline_unreduced_weight_grads needs jax>={jax_reduced_compat.MIN_JAX_VERSION}",
)
class CallWithStageAxisAutoReducedGradTest(unittest.TestCase):
  """`call_with_stage_axis_auto` preserves deferred `fsdp` grad reduction across non-rematted `scan`s."""

  def setUp(self):
    super().setUp()
    if jax.device_count() < 4:
      self.skipTest("Needs 4 devices (XLA_FLAGS=--xla_force_host_platform_device_count=4)")
    jax_reduced_compat.apply()
    self.mesh = Mesh(
        np.asarray(jax.devices()[:4]).reshape((2, 2)), ("stage", "fsdp"), axis_types=(AxisType.Explicit,) * 2
    )
    self.stage_mesh = pipeline_utils.pipeline_stage_mesh(self.mesh, ShardMode.EXPLICIT)

  def test_untagged_call_with_stage_axis_auto_adds_no_checkpoint_wrapper(self):
    stage_mesh = self.stage_mesh

    def fn(x, w):
      return jnp.einsum("bd,df->bf", x, w, out_sharding=P("fsdp", None))

    def loss(x, w):
      y = pipeline_utils.call_with_stage_axis_auto(jax.vmap(fn, spmd_axis_name="stage"), stage_mesh, x, w)
      return (y**2).sum()

    with jax.set_mesh(self.mesh):
      x = reshard(jnp.ones((2, 8, 4), dtype=jnp.float32), P("stage", "fsdp", None))
      w = reshard(jnp.ones((2, 4, 6), dtype=jnp.float32), P("stage", None, None))
      fwd_jaxpr = jax.make_jaxpr(loss)(x, w)
      bwd_jaxpr = jax.make_jaxpr(jax.grad(loss, argnums=1))(x, w)

    for closed_jaxpr in (fwd_jaxpr, bwd_jaxpr):
      prim_names = [eqn.primitive.name for eqn in closed_jaxpr.jaxpr.eqns]
      self.assertNotIn("remat2", prim_names)
      self.assertNotIn("checkpoint", prim_names)

  def test_scan_call_with_stage_axis_auto_defers_reduced_weight_grad_reduction(self):
    stage_mesh = self.stage_mesh

    def stage_fn(x, w_dense, w_moe, tag):
      y = jnp.tanh(jnp.einsum("bd,df->bf", x, w_dense, out_sharding=P("fsdp", None)))
      w_spec = P(None, None, reduced=frozenset({"fsdp"}) if tag else frozenset())

      @jax.shard_map(mesh=stage_mesh, in_specs=(P("fsdp", None), w_spec), out_specs=P("fsdp", None), check_vma=False)
      def moe(y_local, w_local):
        return y_local @ w_local

      return moe(y, w_moe)

    def loss(w_dense_s, w_moe_s, xs, tag):
      reduced = frozenset({"fsdp"}) if tag else frozenset()
      w_dense = reshard(w_dense_s, P("stage", None, None, reduced=reduced))
      w_moe = reshard(w_moe_s, P("stage", None, None, reduced=reduced))

      def body(acc, x):
        run = jax.vmap(lambda *a: stage_fn(*a, tag), spmd_axis_name="stage")
        y = pipeline_utils.call_with_stage_axis_auto(run, stage_mesh, x, w_dense, w_moe)
        return acc + (y**2).sum(), None

      return jax.lax.scan(body, jnp.zeros((), jnp.float32), xs)[0]

    rng = np.random.default_rng(0)
    no_code_motion = {"xla_disable_hlo_passes": "while-loop-all-reduce-code-motion"}
    results = {}
    with jax.set_mesh(self.mesh), jax.default_matmul_precision("highest"):
      w_dense = reshard(jnp.asarray(rng.normal(size=(2, 8, 16)), jnp.float32) * 0.1, P("stage", "fsdp", None))
      w_moe = reshard(jnp.asarray(rng.normal(size=(2, 16, 8)), jnp.float32) * 0.1, P("stage", "fsdp", None))
      xs = reshard(jnp.asarray(rng.normal(size=(3, 2, 16, 8)), jnp.float32), P(None, "stage", "fsdp", None))
      for tag in (False, True):
        compiled = (
            jax.jit(jax.grad(loss, argnums=(0, 1)), static_argnums=3)
            .lower(w_dense, w_moe, xs, tag)
            .compile(compiler_options=no_code_motion)
        )
        results[tag] = (compiled(w_dense, w_moe, xs), _num_all_reduces_in_loops(compiled.as_text()))

    for untagged, tagged in zip(results[False][0], results[True][0]):
      self.assertEqual(tagged.sharding.spec, untagged.sharding.spec)
      np.testing.assert_allclose(np.asarray(tagged), np.asarray(untagged), rtol=1e-5, atol=1e-6)
    self.assertGreater(results[False][1], 0)
    self.assertEqual(results[True][1], 0)

  def test_inner_reshard_introducing_reduced_tag_on_stage_mesh_is_not_saved(self):
    stage_mesh = self.stage_mesh

    def stage_fn(x, w_tagged, w_untagged):
      y = jnp.tanh(jnp.einsum("bd,df->bf", x, w_tagged, out_sharding=P("fsdp", None)))
      # Inner reshard introduces `reduced={'fsdp'}` via `dst_sharding` on an untagged stage-mesh input.
      w_inner = reshard(w_untagged, P(None, None, reduced=frozenset({"fsdp"})))

      @jax.shard_map(
          mesh=stage_mesh,
          in_specs=(P("fsdp", None), P(None, None, reduced=frozenset({"fsdp"}))),
          out_specs=P("fsdp", None),
          check_vma=False,
      )
      def moe(y_local, w_local):
        return y_local @ w_local

      return moe(y, w_inner)

    def loss(w_dense_s, w_moe_s, xs):
      w_tagged = reshard(w_dense_s, P("stage", None, None, reduced=frozenset({"fsdp"})))
      w_untagged = reshard(w_moe_s, P("stage", None, None))

      def body(acc, x):
        run = jax.vmap(stage_fn, spmd_axis_name="stage")
        y = pipeline_utils.call_with_stage_axis_auto(run, stage_mesh, x, w_tagged, w_untagged)
        return acc + (y**2).sum(), None

      return jax.lax.scan(body, jnp.zeros((), jnp.float32), xs)[0]

    with jax.set_mesh(self.mesh), jax.default_matmul_precision("highest"):
      w_dense = reshard(jnp.ones((2, 8, 16), jnp.float32) * 0.1, P("stage", "fsdp", None))
      w_moe = reshard(jnp.ones((2, 16, 8), jnp.float32) * 0.1, P("stage", "fsdp", None))
      xs = reshard(jnp.ones((3, 2, 16, 8), jnp.float32), P(None, "stage", "fsdp", None))
      grads = jax.jit(jax.grad(loss, argnums=(0, 1)))(w_dense, w_moe, xs)
      self.assertEqual(grads[0].sharding.spec, P("stage", "fsdp", None))
      self.assertEqual(grads[1].sharding.spec, P("stage", "fsdp", None))

  def test_cast_and_view_of_reduced_weights_in_stage_fn_defer_grad_reduction(self):
    stage_mesh = self.stage_mesh

    def stage_fn(x, w_dense, w_moe, tag):
      x_bf16 = x.astype(jnp.bfloat16)
      # Tag-preserving ops (bfloat16 cast + transpose/reshape views) on reduced stage-mesh weights.
      wd_bf16 = w_dense.astype(jnp.bfloat16)
      wm_bf16 = w_moe.astype(jnp.bfloat16).T.T.reshape(w_moe.shape)
      y = jnp.tanh(jnp.einsum("bd,df->bf", x_bf16, wd_bf16, out_sharding=P("fsdp", None)))
      w_spec = P(None, None, reduced=frozenset({"fsdp"}) if tag else frozenset())

      @jax.shard_map(mesh=stage_mesh, in_specs=(P("fsdp", None), w_spec), out_specs=P("fsdp", None), check_vma=False)
      def moe(y_local, w_local):
        return y_local @ w_local

      return moe(y, wm_bf16).astype(jnp.float32)

    def loss(w_dense_s, w_moe_s, xs, tag):
      reduced = frozenset({"fsdp"}) if tag else frozenset()
      w_dense = reshard(w_dense_s, P("stage", None, None, reduced=reduced))
      w_moe = reshard(w_moe_s, P("stage", None, None, reduced=reduced))

      def body(acc, x):
        run = jax.vmap(lambda *a: stage_fn(*a, tag), spmd_axis_name="stage")
        y = pipeline_utils.call_with_stage_axis_auto(run, stage_mesh, x, w_dense, w_moe)
        return acc + (y**2).sum(), None

      return jax.lax.scan(body, jnp.zeros((), jnp.float32), xs)[0]

    rng = np.random.default_rng(0)
    no_code_motion = {"xla_disable_hlo_passes": "while-loop-all-reduce-code-motion"}
    results = {}
    with jax.set_mesh(self.mesh):
      w_dense = reshard(jnp.asarray(rng.normal(size=(2, 8, 16)), jnp.float32) * 0.1, P("stage", "fsdp", None))
      w_moe = reshard(jnp.asarray(rng.normal(size=(2, 16, 8)), jnp.float32) * 0.1, P("stage", "fsdp", None))
      xs = reshard(jnp.asarray(rng.normal(size=(3, 2, 16, 8)), jnp.float32), P(None, "stage", "fsdp", None))
      for tag in (False, True):
        compiled = (
            jax.jit(jax.grad(loss, argnums=(0, 1)), static_argnums=3)
            .lower(w_dense, w_moe, xs, tag)
            .compile(compiler_options=no_code_motion)
        )
        results[tag] = (compiled(w_dense, w_moe, xs), _num_all_reduces_in_loops(compiled.as_text()))

    for untagged, tagged in zip(results[False][0], results[True][0]):
      self.assertEqual(tagged.sharding.spec, untagged.sharding.spec)
      np.testing.assert_allclose(np.asarray(tagged), np.asarray(untagged), rtol=2e-2, atol=2e-2)
    self.assertGreater(results[False][1], 0)
    self.assertEqual(results[True][1], 0)

  def test_custom_jvp_and_vjp_with_zero_tangents_in_stage_fn(self):
    stage_mesh = self.stage_mesh

    @jax.custom_vjp
    def view_tagged(w):
      return w.T.T

    def view_tagged_fwd(w):
      return w.T.T, None

    def view_tagged_bwd(_, g):
      return (g,)

    view_tagged.defvjp(view_tagged_fwd, view_tagged_bwd)

    def stage_fn(x, w_dense, w_moe):
      # Zero-tangent custom_jvp (`jax.nn.relu`) on untagged activation and custom_vjp on `stop_gradient` tagged weight.
      gate = jax.nn.relu(jax.lax.stop_gradient(x))
      w_frozen = view_tagged(jax.lax.stop_gradient(w_moe))
      y = jnp.tanh(jnp.einsum("bd,df->bf", x + gate, w_dense, out_sharding=P("fsdp", None)))
      w_spec = P(None, None, reduced=frozenset({"fsdp"}))

      @jax.shard_map(
          mesh=stage_mesh, in_specs=(P("fsdp", None), w_spec, w_spec), out_specs=P("fsdp", None), check_vma=False
      )
      def moe(y_local, w_local, wf_local):
        return y_local @ (w_local + wf_local)

      return moe(y, w_moe, w_frozen)

    def loss(w_dense_s, w_moe_s, xs):
      reduced = frozenset({"fsdp"})
      w_dense = reshard(w_dense_s, P("stage", None, None, reduced=reduced))
      w_moe = reshard(w_moe_s, P("stage", None, None, reduced=reduced))

      def body(acc, x):
        run = jax.vmap(stage_fn, spmd_axis_name="stage")
        y = pipeline_utils.call_with_stage_axis_auto(run, stage_mesh, x, w_dense, w_moe)
        return acc + (y**2).sum(), None

      return jax.lax.scan(body, jnp.zeros((), jnp.float32), xs)[0]

    with jax.set_mesh(self.mesh), jax.default_matmul_precision("highest"):
      w_dense = reshard(jnp.ones((2, 8, 16), jnp.float32) * 0.1, P("stage", "fsdp", None))
      w_moe = reshard(jnp.ones((2, 16, 8), jnp.float32) * 0.1, P("stage", "fsdp", None))
      xs = reshard(jnp.ones((3, 2, 16, 8), jnp.float32), P(None, "stage", "fsdp", None))
      grads = jax.jit(jax.grad(loss, argnums=(0, 1)))(w_dense, w_moe, xs)
      self.assertEqual(grads[0].sharding.spec, P("stage", "fsdp", None))
      self.assertEqual(grads[1].sharding.spec, P("stage", "fsdp", None))

  def test_check_vma_shard_map_with_manual_reduced_residual_on_stage_mesh(self):
    stage_mesh = self.stage_mesh

    def direct_stage_fn(x, w, tag):
      w_spec = P(None, None, None, reduced=frozenset({"fsdp"}) if tag else frozenset())

      @jax.shard_map(
          mesh=stage_mesh,
          in_specs=(P(None, "fsdp", None), w_spec),
          out_specs=P(None, "fsdp", None),
          check_vma=True,
      )
      def manual_stage(x_local, w_local):
        # Inside check_vma=True shard_map, JAX moves `reduced={'fsdp'}` onto `aval.manual_axis_type` (`aval.mat`).
        return jnp.einsum("sbd,sdf->sbf", x_local, jnp.tanh(w_local))

      return manual_stage(x, w)

    def loss(w_s, xs, tag):
      reduced = frozenset({"fsdp"}) if tag else frozenset()
      w = reshard(w_s, P("stage", None, None, reduced=reduced))

      def body(acc, x):
        y = pipeline_utils.call_with_stage_axis_auto(lambda xm, wm: direct_stage_fn(xm, wm, tag), stage_mesh, x, w)
        return acc + (y**2).sum(), None

      return jax.lax.scan(body, jnp.zeros((), jnp.float32), xs)[0]

    rng = np.random.default_rng(0)
    no_code_motion = {"xla_disable_hlo_passes": "while-loop-all-reduce-code-motion"}
    results = {}
    with jax.set_mesh(self.mesh), jax.default_matmul_precision("highest"):
      w = reshard(jnp.asarray(rng.normal(size=(2, 8, 16)), jnp.float32) * 0.1, P("stage", "fsdp", None))
      xs = reshard(jnp.asarray(rng.normal(size=(3, 2, 16, 8)), jnp.float32), P(None, "stage", "fsdp", None))
      for tag in (False, True):
        compiled = jax.jit(jax.grad(loss), static_argnums=2).lower(w, xs, tag).compile(compiler_options=no_code_motion)
        results[tag] = (compiled(w, xs), _num_all_reduces_in_loops(compiled.as_text()))

    self.assertEqual(results[True][0].sharding.spec, results[False][0].sharding.spec)
    np.testing.assert_allclose(np.asarray(results[True][0]), np.asarray(results[False][0]), rtol=1e-5, atol=1e-6)
    self.assertGreater(results[False][1], 0)
    self.assertEqual(results[True][1], 0)

  def test_checkpoint_saves_untagged_activations_and_excludes_tagged_residuals(self):
    stage_mesh = self.stage_mesh

    def stage_fn(x, w_dense, w_moe):
      h = jnp.einsum("bd,df->bf", x, w_dense, out_sharding=P("fsdp", None))
      y = jnp.tanh(h)

      @jax.shard_map(
          mesh=stage_mesh,
          in_specs=(P("fsdp", None), P(None, None, reduced=frozenset({"fsdp"}))),
          out_specs=P("fsdp", None),
          check_vma=False,
      )
      def moe(y_local, w_local):
        return y_local @ w_local

      return moe(y, w_moe)

    def loss(w_dense_s, w_moe_s, xs):
      reduced = frozenset({"fsdp"})
      w_dense = reshard(w_dense_s, P("stage", None, None, reduced=reduced))
      w_moe = reshard(w_moe_s, P("stage", None, None, reduced=reduced))

      def body(acc, x):
        run = jax.vmap(stage_fn, spmd_axis_name="stage")
        y = pipeline_utils.call_with_stage_axis_auto(run, stage_mesh, x, w_dense, w_moe)
        return acc + (y**2).sum(), None

      return jax.lax.scan(body, jnp.zeros((), jnp.float32), xs)[0]

    with jax.set_mesh(self.mesh), jax.default_matmul_precision("highest"):
      w_dense = reshard(jnp.ones((2, 8, 16), jnp.float32) * 0.1, P("stage", "fsdp", None))
      w_moe = reshard(jnp.ones((2, 16, 8), jnp.float32) * 0.1, P("stage", "fsdp", None))
      xs = reshard(jnp.ones((3, 2, 16, 8), jnp.float32), P(None, "stage", "fsdp", None))
      grad_fn = jax.grad(loss, argnums=(0, 1))
      grad_jaxpr = jax.make_jaxpr(grad_fn)(w_dense, w_moe, xs)
      stablehlo_text = jax.jit(grad_fn).lower(w_dense, w_moe, xs).as_text()

    scans = [eqn for eqn in grad_jaxpr.jaxpr.eqns if eqn.primitive.name == "scan"]
    self.assertEqual(len(scans), 2)
    fwd_residuals = scans[0].outvars[1:]
    # Untagged stage matmul / activation outputs of shape (steps=3, stage=2, batch=16, hidden=16) remain saved.
    self.assertTrue(any(v.aval.shape == (3, 2, 16, 16) for v in fwd_residuals))
    # No stacked forward residual carries `reduced` or `unreduced` tags or stacks `w_dense` (3, 2, 8, 16).
    for v in fwd_residuals:
      spec = v.aval.sharding.spec
      self.assertFalse(bool(spec.reduced or spec.unreduced), msg=f"Unexpected tagged residual: {v.aval}")
      self.assertNotEqual(v.aval.shape, (3, 2, 8, 16))

    bwd_remats = [eqn for eqn in scans[1].params["jaxpr"].jaxpr.eqns if eqn.primitive.name == "remat2"]
    self.assertGreater(len(bwd_remats), 0)
    for remat_eqn in bwd_remats:
      self.assertFalse(remat_eqn.params.get("prevent_cse", True))
      bwd_prims = [eqn.primitive.name for eqn in remat_eqn.params["jaxpr"].eqns]
      self.assertNotIn("tanh", bwd_prims)
    self.assertNotIn("optimization_barrier", stablehlo_text)


if __name__ == "__main__":
  absltest.main()
