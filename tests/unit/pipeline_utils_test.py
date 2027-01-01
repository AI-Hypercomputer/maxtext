# Copyright 2023–2027 Google LLC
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

"""Unit tests for maxtext.utils.pipeline_utils: the BSW partition-spec and explicit-sharding stage-mesh helpers."""

import re
import unittest

from absl.testing import absltest
import jax
import jax.numpy as jnp
from jax.sharding import AxisType
from jax.sharding import Mesh
from jax.sharding import PartitionSpec as P
from jax.sharding import reshard
import numpy as np

from maxtext.common.common_types import ShardMode
from maxtext.utils import jax_reduced_compat
from maxtext.utils import pipeline_utils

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


class RemoveGatheredMeshAxesTest(unittest.TestCase):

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


class DeriveStageWeightPartitionSpecsTest(unittest.TestCase):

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
