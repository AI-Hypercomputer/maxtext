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

"""Unit tests for the ``moe_swiglu_hidden`` remat checkpoint tag in m3 MoE."""

import unittest

import jax
from jax import ad_checkpoint
import jax.numpy as jnp

from maxtext.configs import pyconfig
from maxtext.m3.core import moe as m3_moe
from maxtext.m3.infra import remat as m3_remat


def _collect_checkpoint_names(jaxpr) -> set[str]:
  names: set[str] = set()
  for eqn in jaxpr.eqns:
    if eqn.primitive.name == "name":
      name = eqn.params.get("name")
      if name is not None:
        names.add(name)
    for sub in eqn.params.values():
      if hasattr(sub, "eqns"):
        names.update(_collect_checkpoint_names(sub))
      elif hasattr(sub, "jaxpr"):
        names.update(_collect_checkpoint_names(sub.jaxpr))
  return names


class MoeRematTagsTest(unittest.TestCase):

  def _cpu_gmm(self, lhs, rhs, group_sizes, preferred_element_type=None):
    return jax.lax.ragged_dot(
        lhs, rhs, group_sizes, preferred_element_type=preferred_element_type
    )

  def test_run_local_expert_mlp_fused_emits_swiglu_hidden_tag(self):
    sorted_x = jnp.ones((8, 16), dtype=jnp.float32)
    w_gu = jnp.ones((2, 16, 24), dtype=jnp.float32)
    w_dn = jnp.ones((2, 12, 16), dtype=jnp.float32)
    group_sizes = jnp.array([4, 4], dtype=jnp.int32)

    closed = jax.make_jaxpr(
        lambda x, g, d, gs: m3_moe._run_local_expert_mlp(
            x,
            (g, d),
            gs,
            fused=True,
            matmul_fn=self._cpu_gmm,
            activation=jax.nn.silu,
            swiglu_limit=None,
            out_dtype=jnp.float32,
            gated=True,
        )
    )(sorted_x, w_gu, w_dn, group_sizes)

    names = _collect_checkpoint_names(closed.jaxpr)
    self.assertIn("moe_gate_up", names)
    self.assertIn("moe_swiglu_hidden", names)

  def test_run_local_expert_mlp_unfused_emits_swiglu_hidden_tag(self):
    sorted_x = jnp.ones((8, 16), dtype=jnp.float32)
    wi_0 = jnp.ones((2, 16, 12), dtype=jnp.float32)
    wi_1 = jnp.ones((2, 16, 12), dtype=jnp.float32)
    wo = jnp.ones((2, 12, 16), dtype=jnp.float32)
    group_sizes = jnp.array([4, 4], dtype=jnp.int32)

    closed = jax.make_jaxpr(
        lambda x, w0, w1, w2, gs: m3_moe._run_local_expert_mlp(
            x,
            (w0, w1, w2),
            gs,
            fused=False,
            matmul_fn=self._cpu_gmm,
            activation=jax.nn.silu,
            swiglu_limit=None,
            out_dtype=jnp.float32,
            gated=True,
        )
    )(sorted_x, wi_0, wi_1, wo, group_sizes)

    names = _collect_checkpoint_names(closed.jaxpr)
    self.assertIn("moe_gate_up", names)
    self.assertIn("moe_swiglu_hidden", names)

  def test_dense_separate_emits_swiglu_hidden_tag(self):
    x = jnp.ones((1, 4, 8), dtype=jnp.float32)
    weights = jnp.ones((1, 4, 2), dtype=jnp.float32) * 0.5
    indices = jnp.tile(jnp.array([0, 1], dtype=jnp.int32), (1, 4, 1))
    wi_0 = jnp.ones((2, 8, 6), dtype=jnp.float32)
    wi_1 = jnp.ones((2, 8, 6), dtype=jnp.float32)
    wo = jnp.ones((2, 6, 8), dtype=jnp.float32)

    closed = jax.make_jaxpr(
        lambda x_, w_, i_, w0_, w1_, wo_: m3_moe._dense_separate(
            x_,
            w_,
            i_,
            w0_,
            w1_,
            wo_,
            num_experts=2,
            activation=jax.nn.silu,
            swiglu_limit=None,
            capacity_factor=0.0,
        )
    )(x, weights, indices, wi_0, wi_1, wo)

    names = _collect_checkpoint_names(closed.jaxpr)
    self.assertIn("moe_gate_up", names)
    self.assertIn("moe_swiglu_hidden", names)

  def test_dense_fused_4d_emits_swiglu_hidden_tag(self):
    x = jnp.ones((1, 4, 8), dtype=jnp.float32)
    weights = jnp.ones((1, 4, 2), dtype=jnp.float32) * 0.5
    indices = jnp.tile(jnp.array([0, 1], dtype=jnp.int32), (1, 4, 1))
    gate_up = jnp.ones((2, 8, 2, 6), dtype=jnp.float32)
    down = jnp.ones((2, 6, 8), dtype=jnp.float32)

    closed = jax.make_jaxpr(
        lambda x_, w_, i_, gu_, dn_: m3_moe._dense_fused(
            x_,
            w_,
            i_,
            gu_,
            dn_,
            num_experts=2,
            activation=jax.nn.silu,
            swiglu_limit=None,
            capacity_factor=0.0,
        )
    )(x, weights, indices, gate_up, down)

    names = _collect_checkpoint_names(closed.jaxpr)
    self.assertIn("moe_gate_up", names)
    self.assertIn("moe_swiglu_hidden", names)

  def test_custom_remat_policy_saves_and_offloads_swiglu_hidden(self):
    name_prim = jax.make_jaxpr(
        lambda x: ad_checkpoint.checkpoint_name(x, "moe_swiglu_hidden")
    )(jnp.ones(1)).jaxpr.eqns[0].primitive

    cfg_save = pyconfig.initialize(
        ["", "src/maxtext/configs/base.yml"],
        remat_policy="custom",
        tensors_on_device=["moe_swiglu_hidden"],
    )
    remat_save = m3_remat.resolve_policy(cfg_save)
    self.assertEqual(remat_save.saved_names, ("moe_swiglu_hidden",))
    policy_save = m3_remat.policy_callable(remat_save)
    self.assertEqual(
        policy_save(name_prim, name="moe_swiglu_hidden"),
        ad_checkpoint.Saveable,
    )
    self.assertEqual(
        policy_save(name_prim, name="moe_gate_up"),
        ad_checkpoint.Recompute,
    )

    cfg_offload = pyconfig.initialize(
        ["", "src/maxtext/configs/base.yml"],
        remat_policy="custom",
        tensors_to_offload=["moe_swiglu_hidden"],
    )
    remat_offload = m3_remat.resolve_policy(cfg_offload)
    self.assertEqual(remat_offload.offloaded_names, ("moe_swiglu_hidden",))
    policy_offload = m3_remat.policy_callable(remat_offload)
    self.assertEqual(
        policy_offload(name_prim, name="moe_swiglu_hidden"),
        ad_checkpoint.Offloadable(src="device", dst="pinned_host"),
    )


if __name__ == "__main__":
  unittest.main()
