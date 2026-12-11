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

"""Unit, HLO, and multi-device tests for compound MoE sharding and strategy presets."""

import os
import re
from types import SimpleNamespace

from absl.testing import absltest
from absl.testing import parameterized
from flax import nnx
import jax
import jax.numpy as jnp
from jax.sharding import AbstractMesh
from jax.sharding import AxisType
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec as P
from maxtext.common.common_types import M3_SHARDING_PRESET_ALIASES
from maxtext.common.common_types import M3_SHARDING_PRESET_DEFAULT_ALIASES
from maxtext.configs import pyconfig
from maxtext.m3 import models as m3_models
from maxtext.m3.configs.config import DeviceConfig
from maxtext.m3.core import moe as moe_lib
from maxtext.m3.core import sharding as sharding_lib
from maxtext.m3.core.sharding import CPasEP
from maxtext.m3.core.sharding import DefaultSharding
from maxtext.m3.core.sharding import EPasCP
from maxtext.m3.core.sharding import EPasDP
from maxtext.m3.core.sharding import FSDPasDPForAttn
from maxtext.m3.core.sharding import FSDPxEP
from maxtext.m3.core.sharding import FSDPxEP_2D
from maxtext.m3.core.sharding import MESH_AXIS_NAMES
from maxtext.m3.core.sharding import SHARDING_PRESETS
from maxtext.m3.core.sharding import ServingSharding
from maxtext.m3.core.sharding import TPasEP
from maxtext.m3.core.sharding import TPxEP
from maxtext.m3.core.sharding import TensorType
from maxtext.m3.core.sharding import create_mesh
from maxtext.m3.core.sharding import fsdp_x_ep_axes
from maxtext.m3.core.sharding import param_metadata
from maxtext.m3.core.sharding import project_spec_to_mesh
from maxtext.m3.core.sharding import sharding_from_config
from maxtext.m3.core.sharding import sharding_preset_from_name
from maxtext.m3.train import loop as m3_loop
from maxtext.utils import model_creation_utils
from maxtext.utils import sharding as max_sharding
from maxtext.utils.globals import MAXTEXT_CONFIGS_DIR
from tests.utils import m3_test_utils

_ALL_GATHER_OP_RE = re.compile(r"\ball-gather(?:-start)?\(")
_HLO_F32_RE = re.compile(r"\bf32\[")
_HLO_SEQ_AG_RE = re.compile(r"dimensions=\{[^}]*\b1\b")


def _all_gather_lines(hlo_text: str, *, extra_re: re.Pattern[str] | None = None) -> list[str]:
  return [
      ln.strip()
      for ln in hlo_text.splitlines()
      if "=" in ln
      and _ALL_GATHER_OP_RE.search(ln.split("=", 1)[1])
      and (extra_re is None or extra_re.search(ln.split("=", 1)[1]))
  ]


# ==============================================================================
# Slice 1: Presets (EPasDP, EPasCP, CPasEP, TPasEP) & Config Validation
# ==============================================================================


class ShardingStrategyPresetsTest(parameterized.TestCase):
  """Tests compound helpers, core presets, config validation, and alias parity."""

  def test_compound_axis_helpers(self):
    self.assertEqual(FSDPxEP, ("fsdp", "expert"))
    self.assertEqual(FSDPxEP_2D, ("fsdp", "fsdp_transpose", "expert"))
    self.assertEqual(TPxEP, ("expert", "tensor"))
    self.assertEqual(fsdp_x_ep_axes(two_d_fsdp=False), FSDPxEP)
    self.assertEqual(fsdp_x_ep_axes(two_d_fsdp=True), FSDPxEP_2D)
    with jax.sharding.set_mesh(None):
      self.assertEqual(fsdp_x_ep_axes(), FSDPxEP)
    with jax.sharding.use_abstract_mesh(AbstractMesh((1, 1, 16, 1, 1, 1, 1, 8), MESH_AXIS_NAMES)):
      self.assertEqual(fsdp_x_ep_axes(), FSDPxEP)
    with jax.sharding.use_abstract_mesh(AbstractMesh((1, 1, 8, 2, 1, 1, 1, 8), MESH_AXIS_NAMES)):
      self.assertEqual(fsdp_x_ep_axes(), FSDPxEP_2D)

  def test_ep_as_dp_and_ep_as_cp_compound_rules(self):
    std = EPasDP()
    self.assertEqual(
        std("wi_0", ("experts", "expert_embed", "expert_mlp")),
        P("expert", ("fsdp", "fsdp_transpose", "context"), ("tensor", "tensor_sequence")),
    )
    self.assertEqual(
        std("act", ("batch", "length", "embed"), TensorType.ACTIVATION),
        P(("data", "fsdp", "fsdp_transpose", "expert"), "context", None),
    )

    comp = EPasDP(compound_fsdp_ep=True)
    self.assertEqual(
        comp("wi_0", ("experts", "expert_embed", "expert_mlp")),
        P(("fsdp", "expert"), None, ("tensor", "tensor_sequence")),
    )
    self.assertEqual(
        comp("act", ("experts", "expert_embed", "expert_mlp"), TensorType.ACTIVATION),
        P("expert", None, ("tensor", "tensor_sequence")),
    )
    self.assertEqual(
        EPasDP(compound_fsdp_ep=True, two_d_fsdp=True)("wi_0", ("experts", "expert_embed", "expert_mlp")),
        P(("fsdp", "fsdp_transpose", "expert"), None, ("tensor", "tensor_sequence")),
    )
    self.assertEqual(
        EPasDP(compound_fsdp_ep=True, muon_friendly=False)("wi_0", ("experts", "expert_embed", "expert_mlp")),
        P(("fsdp", "expert"), ("fsdp_transpose", "context"), ("tensor", "tensor_sequence")),
    )

    ep_cp_comp = EPasCP(compound_fsdp_ep=True)
    self.assertEqual(
        ep_cp_comp("wi_0", ("experts", "expert_embed", "expert_mlp")),
        P(("fsdp", "expert"), None, ("tensor", "tensor_sequence")),
    )
    # Preserves post-#6274 depthwise conv1d rule alongside compound_fsdp_ep.
    self.assertEqual(ep_cp_comp("conv", ("conv_channels",)), P(("fsdp", "fsdp_transpose")))

  def test_cp_as_ep_rules_and_conflict_negative_control(self):
    s = CPasEP()
    self.assertEqual(
        s("wi_0", ("experts", "expert_embed", "expert_mlp")),
        P(("context", "expert"), ("fsdp", "fsdp_transpose"), ("tensor", "tensor_sequence")),
    )
    self.assertEqual(
        s("gate", ("embed", "mlp")), P(("fsdp", "fsdp_transpose", "context", "expert"), ("tensor", "tensor_sequence"))
    )
    self.assertEqual(
        s("act", ("experts", "expert_embed", "expert_mlp"), TensorType.ACTIVATION),
        P(("context", "expert"), None, ("tensor", "tensor_sequence")),
    )
    self.assertEqual(
        CPasEP(compound_fsdp_ep=True)("wi_0", ("experts", "expert_embed", "expert_mlp")),
        P(("fsdp", "context", "expert"), None, ("tensor", "tensor_sequence")),
    )
    self.assertEqual(
        CPasEP(compound_fsdp_ep=True, muon_friendly=False)("wi_0", ("experts", "expert_embed", "expert_mlp")),
        P(("fsdp", "context", "expert"), "fsdp_transpose", ("tensor", "tensor_sequence")),
    )

    class _BrokenCPasEP(DefaultSharding):

      def map_axis(self, axis: str, tensor_name: str, tensor_type: TensorType):
        return ("context", "expert") if axis == "experts" else super().map_axis(axis, tensor_name, tensor_type)

    with self.assertRaisesRegex(ValueError, "maps both 'experts' and 'expert_embed' onto mesh axis 'context'"):
      _BrokenCPasEP()("wi_0", ("experts", "expert_embed", "expert_mlp"))

  def test_tp_as_ep_rules_and_muon_friendly_override(self):
    self.assertEqual(
        TPasEP()("wi_0", ("experts", "expert_embed", "expert_mlp")),
        P(("expert", "tensor"), ("fsdp", "fsdp_transpose", "context"), "tensor_sequence"),
    )
    self.assertEqual(
        TPasEP(muon_friendly=True)("wi_0", ("experts", "expert_embed", "expert_mlp")),
        P(("expert", "tensor"), None, "tensor_sequence"),
    )
    self.assertEqual(
        TPasEP(compound_fsdp_ep=True)("wi_0", ("experts", "expert_embed", "expert_mlp")),
        P(("fsdp", "expert", "tensor"), None, "tensor_sequence"),
    )
    # Explicit muon_friendly=False must override compound_fsdp_ep=True default instead of being ignored.
    self.assertEqual(
        TPasEP(compound_fsdp_ep=True, muon_friendly=False)("wi_0", ("experts", "expert_embed", "expert_mlp")),
        P(("fsdp", "expert", "tensor"), ("fsdp_transpose", "context"), "tensor_sequence"),
    )
    self.assertEqual(
        TPasEP(compound_fsdp_ep=True, two_d_fsdp=True)("wi_0", ("experts", "expert_embed", "expert_mlp")),
        P(("fsdp", "fsdp_transpose", "expert", "tensor"), None, "tensor_sequence"),
    )

  def test_alias_parity_and_sharding_from_config(self):
    # Every alias target in common_types resolves cleanly across SHARDING_PRESETS, DeviceConfig, and pyconfig.
    expected_by_canonical = {
        "ep_as_dp": EPasDP(),
        "fsdp_x_ep": EPasDP(compound_fsdp_ep=True),
        "ep_as_cp": EPasCP(),
        "cp_as_ep": CPasEP(),
        "tp_as_ep": TPasEP(),
        "tp_x_ep": TPasEP(),
        "fsdp_as_dp_for_attn": FSDPasDPForAttn(),
        "fsdp_as_dp_for_attn_no_rf": FSDPasDPForAttn(shard_router_on_fsdp=False),
    }
    self.assertEqual(set(M3_SHARDING_PRESET_ALIASES.values()), set(expected_by_canonical))
    self.assertEqual(
        set(SHARDING_PRESETS) - {"default"},
        set(expected_by_canonical) - {"fsdp_as_dp_for_attn_no_rf"},
    )
    for alias, canonical in sorted(M3_SHARDING_PRESET_ALIASES.items()):
      self.assertEqual(sharding_preset_from_name(alias), expected_by_canonical[canonical], alias)
      self.assertEqual(DeviceConfig(sharding_preset=alias).sharding_preset, alias)
    for default_alias in sorted(M3_SHARDING_PRESET_DEFAULT_ALIASES):
      self.assertEqual(sharding_preset_from_name(default_alias), DefaultSharding(), default_alias)
    self.assertEqual(
        sharding_from_config(SimpleNamespace(sharding_preset="fsdp_x_ep")),
        EPasDP(compound_fsdp_ep=True),
    )
    self.assertEqual(
        sharding_from_config(SimpleNamespace(sharding_preset="   ", compound_fsdp_ep=True)),
        EPasDP(compound_fsdp_ep=True),
    )
    base_yml = os.path.join(MAXTEXT_CONFIGS_DIR, "base.yml")
    cfg = pyconfig.initialize(
        ["train.py", base_yml],
        enable_single_controller=True,
        use_m3_model=True,
        model_name="qwen3.8-flash-next-mini",
        override_model_config=True,
        sharding_preset="ep_as_dp",
        compound_fsdp_ep=True,
        ici_fsdp_parallelism=2,
        ici_expert_parallelism=2,
        enable_checkpointing=False,
        skip_jax_distributed_system=True,
        base_output_directory="/tmp/m3_preset_test",
    )
    self.assertEqual(sharding_from_config(cfg), EPasDP(compound_fsdp_ep=True))

    # Outside `with mesh:`, 2D FSDP is extracted from config; `default` stays plain unless options are passed.
    with jax.sharding.set_mesh(None):
      self.assertEqual(
          sharding_from_config(SimpleNamespace(ici_fsdp_transpose_parallelism=2, compound_fsdp_ep=True)),
          EPasDP(compound_fsdp_ep=True, two_d_fsdp=True),
      )
      self.assertEqual(
          sharding_from_config(SimpleNamespace(dcn_fsdp_transpose_parallelism=2, compound_fsdp_ep=True)),
          EPasDP(compound_fsdp_ep=True, two_d_fsdp=True),
      )
      self.assertEqual(
          sharding_from_config(SimpleNamespace(sharding_preset="default", ici_fsdp_transpose_parallelism=2)),
          DefaultSharding(),
      )
    self.assertEqual(
        sharding_from_config(SimpleNamespace(attention="vllm_rpa", sharding_preset="ep_as_dp", compound_fsdp_ep=True)),
        ServingSharding(),
    )
    self.assertEqual(
        sharding_from_config(SimpleNamespace(sharding_strategy="experimental", shard_exp_on_fsdp=True)), DefaultSharding()
    )

    # Invalid names, default+compound conflicts, and use_m3_model=False fail closed.
    with self.assertRaisesRegex(ValueError, "Unknown m3 sharding preset"):
      sharding_preset_from_name("not_a_preset")
    with self.assertRaisesRegex(TypeError, "Expected str or None"):
      sharding_preset_from_name(123)  # pytype: disable=wrong-arg-types
    with self.assertRaisesRegex(ValueError, "does not accept options"):
      sharding_preset_from_name("default", compound_fsdp_ep=True)
    with self.assertRaisesRegex(ValueError, "does not accept options"):
      sharding_preset_from_name(DefaultSharding(), compound_fsdp_ep=True)
    with self.assertRaisesRegex(ValueError, "does not accept options"):
      sharding_preset_from_name(EPasDP(), unknown_flag=True)
    with self.assertRaisesRegex(ValueError, "cannot be combined with sharding_preset='default'"):
      DeviceConfig(sharding_preset="default", compound_fsdp_ep=True)
    with self.assertRaisesRegex(ValueError, "sharding_preset requires use_m3_model=True"):
      pyconfig.initialize(
          ["train.py", base_yml],
          enable_single_controller=True,
          use_m3_model=False,
          sharding_preset="ep_as_dp",
          enable_checkpointing=False,
          skip_jax_distributed_system=True,
      )
    with self.assertRaisesRegex(ValueError, "compound_fsdp_ep requires use_m3_model=True"):
      pyconfig.initialize(
          ["train.py", base_yml],
          enable_single_controller=True,
          use_m3_model=False,
          compound_fsdp_ep=True,
          enable_checkpointing=False,
          skip_jax_distributed_system=True,
      )


# ==============================================================================
# Slice 2: Multi-axis EP Execution in core/moe.py & Sequence-AG-Free HLO
# ==============================================================================


class MoeCompoundPresetExecutionTest(parameterized.TestCase):
  """Tests 4-CPU shard_map execution, capacity routing, explicit mode, and 0-seq-AG HLO."""

  def setUp(self):
    """Enforces >= 4 even CPU devices and initializes small MoE inputs."""
    super().setUp()
    if jax.device_count() < 4 or jax.device_count() % 2 != 0:
      self.skipTest(f"Requires >= 4 even devices; found {jax.device_count()}.")
    self.devices = jax.devices()[:4]
    self.cfg_moe = SimpleNamespace(
        num_experts=8,
        sparse_matmul=True,
        use_tokamax_gmm=True,
        use_gmm_v2=True,
        capacity_factor=-1.0,
        ragged_buffer_factor=-1.0,
        use_ragged_sort=False,
        use_ring_of_experts=False,
    )
    self.x = jax.random.normal(jax.random.key(90), (4, 4, 16), dtype=jnp.float32)
    self.cot = jax.random.normal(jax.random.key(91), self.x.shape, dtype=jnp.float32)
    logits = jax.random.normal(jax.random.key(92), (4, 4, 8), dtype=jnp.float32)
    top_vals, self.indices = jax.lax.top_k(jax.nn.softmax(logits, axis=-1), 2)
    self.weights = top_vals / jnp.sum(top_vals, axis=-1, keepdims=True)
    self.wi_0 = jax.random.normal(jax.random.key(93), (8, 16, 12), dtype=jnp.float32) * 0.1
    self.wi_1 = jax.random.normal(jax.random.key(94), (8, 16, 12), dtype=jnp.float32) * 0.1
    self.wo = jax.random.normal(jax.random.key(95), (8, 12, 16), dtype=jnp.float32) * 0.1
    self.w_gu = jnp.stack([self.wi_0, self.wi_1], axis=2)

  def test_moe_from_config_compound_presets_fwd_and_bwd_parity(self):
    def _ref_loss(x_i, w0, w1, w_o):
      y = moe_lib.DENSE(x_i, self.weights, self.indices, w0, w1, w_o)
      return jnp.sum(y * self.cot), y

    (_, ref_out), ref_grads = jax.jit(jax.value_and_grad(_ref_loss, argnums=(0, 1, 2, 3), has_aux=True))(
        self.x, self.wi_0, self.wi_1, self.wo
    )
    cases = (
        ("ep_as_dp_comp", EPasDP(compound_fsdp_ep=True), {"fsdp": 2, "expert": 2}),
        ("ep_as_cp_comp", EPasCP(compound_fsdp_ep=True), {"fsdp": 2, "expert": 2}),
        ("cp_as_ep", CPasEP(), {"context": 2, "expert": 2}),
        ("cp_as_ep_comp", CPasEP(compound_fsdp_ep=True), {"fsdp": 2, "expert": 2}),
        ("tp_as_ep", TPasEP(), {"expert": 2, "tensor": 2}),
        ("tp_as_ep_seq_tp", TPasEP(), {"expert": 2, "tensor_sequence": 2}),
    )
    for case_name, preset, ici_axes in cases:
      with self.subTest(case=case_name):
        mesh = create_mesh(ici=ici_axes, devices=self.devices)
        ex = moe_lib.moe_from_config(self.cfg_moe, preset)
        with jax.set_mesh(mesh):
          (_, got_out), got_grads = jax.jit(
              jax.value_and_grad(
                  lambda x_i, w0, w1, w_o, ex_fn=ex: (
                      jnp.sum(ex_fn(x_i, self.weights, self.indices, w0, w1, w_o) * self.cot),
                      ex_fn(x_i, self.weights, self.indices, w0, w1, w_o),
                  ),
                  argnums=(0, 1, 2, 3),
                  has_aux=True,
              )
          )(self.x, self.wi_0, self.wi_1, self.wo)
          got_fused = jax.jit(lambda x_i, gu, dn, ex_fn=ex: ex_fn.fused(x_i, self.weights, self.indices, gu, dn))(
              self.x, self.w_gu, self.wo
          )
        self.assertLess(float(jnp.max(jnp.abs(got_out - ref_out))), 1e-4)
        self.assertLess(float(jnp.max(jnp.abs(got_fused - ref_out))), 1e-4)
        for g_got, g_ref in zip(got_grads, ref_grads):
          self.assertLess(float(jnp.max(jnp.abs(g_got - g_ref))), 1e-4)

    # Negative control: weight perturbation exceeds tolerance and invalid token partitioning fails loudly.
    bad_fused = moe_lib.DENSE(self.x, self.weights, self.indices, self.wi_0 * 1.1, self.wi_1, self.wo)
    self.assertGreater(float(jnp.max(jnp.abs(bad_fused - ref_out))), 1e-3)
    mesh_fsdp_ep = create_mesh(ici={"fsdp": 2, "expert": 2}, devices=self.devices)
    ex_ep_cp = moe_lib.moe_from_config(self.cfg_moe, EPasCP(compound_fsdp_ep=True))
    with jax.set_mesh(mesh_fsdp_ep), self.assertRaisesRegex(ValueError, "cannot partition disjointly"):
      jax.jit(ex_ep_cp)(
          self.x[:3, :3, :], self.weights[:3, :3, :], self.indices[:3, :3, :], self.wi_0, self.wi_1, self.wo
      )

  def test_compound_ep_capacity_and_explicit_tp_as_ep(self):
    mesh_comp = create_mesh(ici={"fsdp": 2, "expert": 2}, devices=self.devices)
    for cap_kw in ({"capacity_factor": 0.75}, {"ragged_buffer_factor": 0.75}):
      cfg_cap = SimpleNamespace(num_experts=8, sparse_matmul=True, use_tokamax_gmm=True, use_gmm_v2=True, **cap_kw)
      ex_cap = moe_lib.moe_from_config(cfg_cap, EPasDP(compound_fsdp_ep=True))
      with jax.set_mesh(mesh_comp):
        out_cap = jax.jit(
            lambda x_i, ex_fn=ex_cap: ex_fn(x_i, self.weights, self.indices, self.wi_0, self.wi_1, self.wo)
        )(self.x)
      self.assertEqual(out_cap.shape, self.x.shape)
      self.assertTrue(bool(jnp.all(jnp.isfinite(out_cap))))

    mesh_exp = create_mesh(ici={"expert": 2, "tensor": 2}, devices=self.devices, explicit=True)
    ex_exp = moe_lib.moe_from_config(self.cfg_moe, TPasEP(muon_friendly=True))
    tok_shd = NamedSharding(mesh_exp, P("expert", None, None))
    w_shd = NamedSharding(mesh_exp, P(("expert", "tensor"), None, None))
    ref_out = moe_lib.DENSE(self.x, self.weights, self.indices, self.wi_0, self.wi_1, self.wo)
    with jax.set_mesh(mesh_exp):
      res_out = jax.jit(lambda x_i, w_i, idx_i, w0, w1, w_o: x_i + ex_exp(x_i, w_i, idx_i, w0, w1, w_o))(
          jax.device_put(self.x, tok_shd),
          jax.device_put(self.weights, tok_shd),
          jax.device_put(self.indices, tok_shd),
          jax.device_put(self.wi_0, w_shd),
          jax.device_put(self.wi_1, w_shd),
          jax.device_put(self.wo, w_shd),
      )
    self.assertEqual(res_out.sharding.spec, P("expert", None, None))
    self.assertLess(float(jnp.max(jnp.abs(res_out - (self.x + ref_out)))), 1e-4)

  def test_sequence_sharded_moe_emits_zero_sequence_all_gathers(self):
    seq_ag_cases = (
        (
            "ep_as_cp",
            EPasCP(),
            {"fsdp": 2, "expert": 2},
            P("fsdp", "expert", None),
            P("expert", None, None, None),
            P("expert", None, None),
            (4, 8, 8),
            ("fsdp", "expert"),
        ),
        (
            "cp_as_ep",
            CPasEP(),
            {"fsdp": 1, "context": 2, "expert": 2},
            P("expert", "context", None),
            P(("context", "expert"), None, None, None),
            P(("context", "expert"), None, None),
            (4, 8, 8),
            ("expert", "context"),
        ),
        (
            "tp_as_ep_context",
            TPasEP(muon_friendly=True),
            {"context": 2, "tensor": 2},
            P(None, "context", None),
            P("tensor", None, None, None),
            P("tensor", None, None),
            (2, 6, 8),
            (None, "context"),
        ),
    )
    for name, preset, ici, tok_spec, gu_spec, dn_spec, shape, expected_prefix in seq_ag_cases:
      with self.subTest(case=name):
        mesh = create_mesh(ici=ici, devices=self.devices)
        ex = moe_lib.moe_from_config(
            SimpleNamespace(num_experts=4, sparse_matmul=True, use_tokamax_gmm=True, use_gmm_v2=True), preset
        )
        b, s, d = shape
        x_in = jax.device_put(
            jax.random.normal(jax.random.key(101), shape, dtype=jnp.float32), NamedSharding(mesh, tok_spec)
        )
        w_in = jax.device_put(jnp.full((b, s, 2), 0.5, dtype=jnp.float32), NamedSharding(mesh, tok_spec))
        i_in = jax.device_put(jnp.zeros((b, s, 2), dtype=jnp.int32), NamedSharding(mesh, tok_spec))
        gu_in = jax.device_put(
            jax.random.normal(jax.random.key(102), (4, d, 2, 6), dtype=jnp.float32), NamedSharding(mesh, gu_spec)
        )
        dn_in = jax.device_put(
            jax.random.normal(jax.random.key(103), (4, 6, d), dtype=jnp.float32), NamedSharding(mesh, dn_spec)
        )
        with jax.set_mesh(mesh):
          hlo = jax.jit(ex.fused).lower(x_in, w_in, i_in, gu_in, dn_in).compile().as_text()
          out = jax.jit(ex.fused)(x_in, w_in, i_in, gu_in, dn_in)
          bad_ag_hlo = ""
          if name == "ep_as_cp":
            bad_ag_hlo = (
                jax.jit(ex.fused, out_shardings=NamedSharding(mesh, P("fsdp", None, None)))
                .lower(x_in, w_in, i_in, gu_in, dn_in)
                .compile()
                .as_text()
            )
        self.assertEmpty(
            _all_gather_lines(hlo, extra_re=_HLO_SEQ_AG_RE),
            msg=f"Unexpected sequence all-gather under {name}: {_all_gather_lines(hlo, extra_re=_HLO_SEQ_AG_RE)}",
        )
        self.assertEqual(tuple(out.sharding.spec)[:2], expected_prefix)
        if bad_ag_hlo:
          self.assertNotEmpty(_all_gather_lines(bad_ag_hlo, extra_re=_HLO_SEQ_AG_RE))


# ==============================================================================
# Slice 3: FSDPasDPForAttn, Router Preservation, Virtual HLO & Model Wiring
# ==============================================================================


class FSDPasDPForAttnAndWiringTest(parameterized.TestCase):
  """Tests `FSDPasDPForAttn`, eager sharding, router preservation, 128-chip HLO, and model wiring."""

  def setUp(self):
    """Enforces >= 4 even CPU devices."""
    super().setUp()
    if jax.device_count() < 4 or jax.device_count() % 2 != 0:
      self.skipTest(f"Requires >= 4 even devices; found {jax.device_count()}.")
    self.devices = jax.devices()[:4]

  def test_fsdp_as_dp_for_attn_and_cp_as_ep_mla_rules(self):
    s = FSDPasDPForAttn()
    for name, axes in (
        ("q_lora", ("q_lora", "q_lora_up_proj")),
        ("kv_lora", ("kv_lora", "kv_lora_up_proj")),
        ("wq_a", ("embed", None)),
        ("kv_a_proj_with_mqa", ("embed", None)),
    ):
      self.assertEqual(s(name, axes), P("expert", None))
    self.assertEqual(s("q_proj", ("embed_attn", "heads", "head_dim")), P("expert", ("tensor", "tensor_sequence"), None))
    self.assertEqual(
        s("mlp_gate", ("embed", "mlp")), P(("fsdp", "fsdp_transpose", "context", "expert"), ("tensor", "tensor_sequence"))
    )
    self.assertEqual(
        s("mla_q_act", ("batch", "length", "q_lora"), TensorType.ACTIVATION),
        P(("data", "fsdp", "fsdp_transpose", "expert"), "context", None),
    )
    self.assertEqual(
        FSDPasDPForAttn(compound_fsdp_ep=True)("wi_0", ("experts", "expert_embed", "expert_mlp")),
        P(("fsdp", "expert"), None, ("tensor", "tensor_sequence")),
    )
    self.assertEqual(s("router", ("embed_router", None)), P(("fsdp", "fsdp_transpose"), None))
    self.assertEqual(s("router_weight", ("embed", None)), P(("fsdp", "fsdp_transpose"), None))
    s_no_rf = FSDPasDPForAttn(shard_router_on_fsdp=False)
    self.assertEqual(s_no_rf("router", ("embed_router", None)), P(None, None))
    self.assertEqual(s_no_rf("router_weight", ("embed", None)), P(None, None))
    self.assertEqual(
        DefaultSharding()("q_lora", ("q_lora", "q_lora_up_proj")),
        P(("fsdp", "fsdp_transpose", "context", "expert"), None),
    )
    self.assertEqual(
        CPasEP()("q_lora", ("q_lora", "q_lora_up_proj")), P(("fsdp", "fsdp_transpose", "context", "expert"), None)
    )

  def test_eager_sharding_survives_nnx_wrappers_import_with_negative_control(self):
    import maxtext.layers.nnx_wrappers as _nnx_wrappers  # pylint: disable=import-outside-toplevel,unused-import

    self.enter_context(nnx.use_eager_sharding(False))
    mesh = create_mesh(ici={"fsdp": 2, "expert": 2}, devices=self.devices)
    preset = FSDPasDPForAttn(compound_fsdp_ep=True)
    with jax.sharding.set_mesh(mesh):
      gu_meta = param_metadata(preset, "gate_up_proj", ("experts", "expert_embed", "expert_mlp"))
      q_meta = param_metadata(preset, "q_lora", ("q_lora", "q_lora_up_proj"))
      gu_ok = nnx.Param(jnp.zeros((8, 16, 32), dtype=jnp.float32), **gu_meta)
      q_ok = nnx.Param(jnp.zeros((16, 8), dtype=jnp.float32), **q_meta)
      gu_bad = nnx.Param(jnp.zeros((8, 16, 32), dtype=jnp.float32), out_sharding=gu_meta["out_sharding"])
      q_bad = nnx.Param(jnp.zeros((16, 8), dtype=jnp.float32), out_sharding=q_meta["out_sharding"])
    self.assertEqual(gu_ok[...].sharding.shard_shape((8, 16, 32)), (2, 16, 32))
    self.assertEqual(q_ok[...].sharding.shard_shape((16, 8)), (8, 8))
    self.assertEqual(gu_bad[...].sharding.shard_shape((8, 16, 32)), (8, 16, 32))
    self.assertEqual(q_bad[...].sharding.shard_shape((16, 8)), (16, 8))

  def test_fsdp_as_dp_for_attn_mla_and_moe_hlo_negative_controls(self):
    mesh = create_mesh(ici={"fsdp": 2, "expert": 2}, devices=self.devices)
    preset = FSDPasDPForAttn(compound_fsdp_ep=True)
    default_shd = DefaultSharding()
    cfg = SimpleNamespace(num_experts=8, sparse_matmul=True, use_tokamax_gmm=True, use_gmm_v2=True)
    ex_comp = moe_lib.moe_from_config(cfg, preset)
    ex_def = moe_lib.moe_from_config(cfg, default_shd)

    x = jax.device_put(
        jax.random.normal(jax.random.key(0), (4, 4, 16), dtype=jnp.float32),
        NamedSharding(mesh, P(("fsdp", "expert"), None, None)),
    )
    w = jax.device_put(
        jnp.full((4, 4, 2), 0.5, dtype=jnp.float32), NamedSharding(mesh, P(("fsdp", "expert"), None, None))
    )
    idx = jax.device_put(jnp.zeros((4, 4, 2), dtype=jnp.int32), NamedSharding(mesh, P(("fsdp", "expert"), None, None)))
    wq = jax.device_put(
        jnp.ones((16, 8), dtype=jnp.float32), NamedSharding(mesh, preset("q_lora", ("q_lora", "q_lora_up_proj")))
    )
    wq_def = jax.device_put(
        jnp.ones((16, 8), dtype=jnp.float32), NamedSharding(mesh, default_shd("q_lora", ("q_lora", "q_lora_up_proj")))
    )
    gu = jax.device_put(
        jax.random.normal(jax.random.key(1), (8, 16, 2, 12), dtype=jnp.float32),
        NamedSharding(mesh, preset("gate_up_proj", ("experts", "expert_embed", "expert_mlp"))),
    )
    dn = jax.device_put(
        jax.random.normal(jax.random.key(2), (8, 12, 16), dtype=jnp.float32),
        NamedSharding(mesh, preset("down_proj", ("experts", "expert_mlp", "expert_embed"))),
    )
    gu_def = jax.device_put(gu, NamedSharding(mesh, P("expert", "fsdp", None, None)))
    dn_def = jax.device_put(dn, NamedSharding(mesh, P("expert", None, "fsdp")))

    with jax.sharding.set_mesh(mesh):
      hlo_q_preset = (
          jax.jit(
              lambda a, k: preset.constrain(jnp.einsum("bsd,dq->bsq", a, k), "q_latent", ("batch", "length", "q_lora"))
          )
          .lower(x, wq)
          .compile()
          .as_text()
      )
      hlo_q_def = (
          jax.jit(
              lambda a, k: default_shd.constrain(
                  jnp.einsum("bsd,dq->bsq", a, k), "q_latent", ("batch", "length", "q_lora")
              )
          )
          .lower(x, wq_def)
          .compile()
          .as_text()
      )
      q_ok = jax.jit(
          lambda a, k: preset.constrain(jnp.einsum("bsd,dq->bsq", a, k), "q_latent", ("batch", "length", "q_lora"))
      )(x, wq)
      hlo_comp = jax.jit(ex_comp.fused).lower(x, w, idx, gu, dn).compile().as_text()
      hlo_def = jax.jit(ex_def.fused).lower(x, w, idx, gu_def, dn_def).compile().as_text()

    self.assertEqual(q_ok.sharding.shard_shape(q_ok.shape), (1, 4, 8))
    ag_q_preset = _all_gather_lines(hlo_q_preset, extra_re=_HLO_F32_RE)
    ag_q_def = _all_gather_lines(hlo_q_def, extra_re=_HLO_F32_RE)
    self.assertLen(ag_q_preset, 1)
    self.assertIn("mesh['axis_0'=2,'axis_1'=2] {'axis_1'}", ag_q_preset[0])
    self.assertLen(ag_q_def, 1)
    self.assertIn("mesh['axis_0'=4] {'axis_0'}", ag_q_def[0])
    self.assertEmpty(_all_gather_lines(hlo_comp, extra_re=_HLO_F32_RE))
    self.assertNotEmpty(_all_gather_lines(hlo_def, extra_re=_HLO_F32_RE))

  def test_tpu7x_128_virtual_topology_abstract_sharding_and_lowered_hlo(self):
    mesh_128 = AbstractMesh(
        (1, 1, 16, 1, 1, 1, 1, 8), MESH_AXIS_NAMES, axis_types=(AxisType.Explicit,) * len(MESH_AXIS_NAMES)
    )
    mla_comp = FSDPasDPForAttn(compound_fsdp_ep=True)
    replicated_128 = NamedSharding(mesh_128, P())
    x_sd = jax.ShapeDtypeStruct((128, 4, 16), jnp.float32, sharding=replicated_128)
    wq_sd = jax.ShapeDtypeStruct((16, 8), jnp.float32, sharding=replicated_128)
    wi_sd = jax.ShapeDtypeStruct((256, 16, 12), jnp.float32, sharding=replicated_128)
    with jax.sharding.use_abstract_mesh(mesh_128):
      self.assertEqual(
          NamedSharding(mesh_128, mla_comp("q_lora", ("q_lora", "q_lora_up_proj"))).shard_shape((7168, 1536)), (896, 1536)
      )
      self.assertEqual(
          NamedSharding(mesh_128, mla_comp("wi_0", ("experts", "expert_embed", "expert_mlp"))).shard_shape(
              (256, 7168, 2048)
          ),
          (2, 7168, 2048),
      )
      hlo_128 = (
          jax.jit(
              lambda x, wq, wi: (
                  mla_comp.constrain(jnp.einsum("bsd,dq->bsq", x, wq), "q_latent", ("batch", "length", "q_lora")),
                  jax.sharding.reshard(wq, mla_comp("q_lora", ("q_lora", "q_lora_up_proj"))),
                  jax.sharding.reshard(wi, mla_comp("wi_0", ("experts", "expert_embed", "expert_mlp"))),
              )
          )
          .trace(x_sd, wq_sd, wi_sd)
          .lower(lowering_platforms=("cpu",))
          .as_text(dialect="hlo")
      )
    sharding_calls = [
        ln.strip() for ln in hlo_128.splitlines() if 'custom_call_target="Sharding"' in ln and "{replicated}" not in ln
    ]
    self.assertLen(sharding_calls, 3)
    self.assertTrue(any("f32[128,4,8]" in ln and "devices=[128,1,1]" in ln for ln in sharding_calls))
    self.assertTrue(any("f32[16,8]" in ln and "devices=[8,1,16]" in ln for ln in sharding_calls))
    self.assertTrue(any("f32[256,16,12]" in ln and "devices=[128,1,1]" in ln for ln in sharding_calls))

    hybrid_128 = AbstractMesh((1, 1, 8, 2, 2, 2, 1, 2), MESH_AXIS_NAMES)
    self.assertEqual(
        NamedSharding(
            hybrid_128,
            project_spec_to_mesh(
                EPasCP()("norm_in", ("batch", "norm_length", "embed"), TensorType.ACTIVATION), hybrid_128
            ),
        ).shard_shape((128, 4096, 7168)),
        (8, 1024, 7168),
    )
    self.assertEqual(
        NamedSharding(
            hybrid_128, project_spec_to_mesh(CPasEP()("wi_0", ("experts", "expert_embed", "expert_mlp")), hybrid_128)
        ).shard_shape((256, 7168, 2048)),
        (64, 448, 1024),
    )
    mesh_2d = create_mesh(ici={"fsdp": 1, "fsdp_transpose": 2, "expert": 2}, devices=self.devices)
    with jax.sharding.set_mesh(None):
      spec_out = sharding_from_config(
          SimpleNamespace(sharding_preset="fsdp_as_dp_for_attn", compound_fsdp_ep=True, ici_fsdp_transpose_parallelism=2)
      )("wi_0", ("experts", "expert_embed", "expert_mlp"))
    self.assertEqual(
        jax.device_put(jnp.zeros((8, 16, 32), dtype=jnp.float32), NamedSharding(mesh_2d, spec_out)).sharding.shard_shape(
            (8, 16, 32)
        ),
        (2, 16, 32),
    )
    self.assertNotIn("np", vars(sharding_lib))
    self.assertNotIn("numpy", vars(sharding_lib))

  def test_preserve_unsharded_router_and_model_preset_wiring(self):
    s_no_rf = FSDPasDPForAttn(shard_router_on_fsdp=False)
    for r_name in ("router", "router_weight", "gate_router", "moe_router"):
      meta = param_metadata(s_no_rf, r_name, ("embed", None))
      self.assertEqual(meta["out_sharding"], P(None, None))
      self.assertTrue(meta.get("preserve_unsharded"))
    mesh_fsdp4 = create_mesh(ici={"fsdp": 4, "expert": 1}, devices=self.devices)

    class _EmbedRouterMod(nnx.Module):

      def __init__(self, shd, rngs):
        self.router = nnx.Param(
            jax.random.normal(rngs.params(), (8, 4), dtype=jnp.float32), **param_metadata(shd, "router", ("embed", None))
        )
        self.other = nnx.Param(
            jax.random.normal(rngs.params(), (8, 4), dtype=jnp.float32),
            **param_metadata(DefaultSharding(), "other_weight", (None, None)),
        )

    with jax.set_mesh(mesh_fsdp4):
      abs_mod = nnx.eval_shape(lambda: _EmbedRouterMod(s_no_rf, nnx.Rngs(0)))
    _, abs_state = nnx.split(abs_mod)
    shd_state = max_sharding.apply_m3_default_named_sharding(
        abs_state, max_sharding.nnx_construct_named_sharding(abs_state, mesh_fsdp4), mesh_fsdp4
    )
    self.assertEqual(shd_state["router"].get_value().spec, P(None, None))
    self.assertEqual(shd_state["other"].get_value().spec, P(None, "fsdp"))

    mesh_fsdp_ep = create_mesh(ici={"fsdp": 2, "expert": 2}, devices=self.devices)
    base_yml = os.path.join(MAXTEXT_CONFIGS_DIR, "base.yml")
    q38_cfg = pyconfig.initialize(
        ["train.py", base_yml],
        model_name="qwen3.8-flash-next-mini",
        use_m3_model=True,
        override_model_config=True,
        scan_layers=False,
        sharding_preset="fsdp_as_dp_for_attn_no_rf",
        compound_fsdp_ep=True,
        ici_fsdp_parallelism=2,
        ici_expert_parallelism=2,
        per_device_batch_size=1.0,
        max_target_length=32,
        quantization="",
        enable_checkpointing=False,
        skip_jax_distributed_system=True,
        base_output_directory="/tmp/m3_preset_q38",
    )
    expected_gu = P(("fsdp", "expert"), None, None, ("tensor", "tensor_sequence"))
    m_mcu = model_creation_utils.create_model(q38_cfg, mesh_fsdp_ep)
    self.assertEqual(m_mcu.decoder.layers_0.mlp.experts.gate_up_proj[...].sharding.spec, expected_gu)
    self.assertEqual(m_mcu.decoder.layers_0.mlp.gate.linear.kernel[...].sharding.spec, P(None, None))
    _, abs_shd = model_creation_utils.create_nnx_abstract_model(q38_cfg, mesh=mesh_fsdp_ep)
    self.assertEqual(abs_shd.decoder.layers_0.mlp.gate.linear.kernel.get_value().sharding.spec, P(None, None))
    with jax.set_mesh(mesh_fsdp_ep):
      m_loop, _ = m3_loop.setup_model(q38_cfg, mesh_fsdp_ep)
    self.assertEqual(m_loop.decoder.layers_0.mlp.experts.gate_up_proj[...].sharding.spec, expected_gu)

    vl_cfg = m3_test_utils.tiny_config(
        "qwen3-vl-2b",
        sharding_preset="ep_as_cp",
        ici_fsdp_parallelism=2,
        ici_expert_parallelism=2,
        base_output_directory="/tmp/m3_preset_vl",
    )
    self.assertEqual(m3_models.create_model(vl_cfg, mesh_fsdp_ep, rngs=nnx.Rngs(0)).sharding, EPasCP())

    # Unsupported / non-preset-wired models must fail closed rather than silently ignoring sharding_preset.
    for bad_cfg in (
        SimpleNamespace(model_name="glm5.3-flash", sharding_preset="ep_as_dp", compound_fsdp_ep=True, shard_mode="auto"),
        m3_test_utils.tiny_config(
            "deepseek3-tiny",
            sharding_preset="fsdp_as_dp_for_attn",
            compound_fsdp_ep=True,
            ici_fsdp_parallelism=4,
            base_output_directory="/tmp/m3_preset_ds",
        ),
    ):
      for target_mesh in (mesh_fsdp_ep, None):
        with self.assertRaisesRegex(ValueError, "does not yet support sharding_preset="):
          m3_models.create_model(bad_cfg, target_mesh, rngs=nnx.Rngs(0))


if __name__ == "__main__":
  absltest.main()
