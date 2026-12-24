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

from absl.testing import absltest, parameterized
from flax import nnx
import jax
import jax.numpy as jnp
from jax.sharding import AbstractMesh, NamedSharding, PartitionSpec as P
import numpy as np
from maxtext.common.common_types import M3_SHARDING_PRESET_ALIASES, M3_SHARDING_PRESET_DEFAULT_ALIASES
from maxtext.configs import pyconfig
from maxtext.configs.types import HardwareAndMesh
from maxtext.m3 import models as m3_models
from maxtext.m3.configs.config import DeviceConfig
from maxtext.m3.configs.moe_config import MoEConfig
from maxtext.m3.core import moe as moe_lib
from maxtext.m3.core.sharding import (
    MESH_AXIS_NAMES,
    SHARDING_PRESETS,
    CPasEP,
    DefaultSharding,
    EPasCP,
    EPasDP,
    FSDPxEP,
    FSDPxEP_2D,
    ServingSharding,
    TPasEP,
    TPxEP,
    TensorType,
    create_mesh,
    fsdp_x_ep_axes,
    mesh_from_config,
    sharding_from_config,
    sharding_preset_from_name,
)
from maxtext.utils import model_creation_utils
from maxtext.utils.globals import MAXTEXT_CONFIGS_DIR
from tests.utils import m3_test_utils

_ALL_GATHER_OP_RE = re.compile(r"\ball-gather(?:-start)?\(")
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
# Strategy Presets (EPasDP, EPasCP, CPasEP, TPasEP) & Config Validation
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
    moe_axes = ("experts", "expert_embed", "expert_mlp")
    tp_ep = ("tensor", "tensor_sequence")
    dp_c2 = EPasDP(compound_fsdp_ep=True, two_d_fsdp=True)
    for s, name, axes, tt, exp in (
        (EPasDP(), "wi_0", moe_axes, TensorType.WEIGHT, P("expert", ("fsdp", "fsdp_transpose", "context"), tp_ep)),
        (
            EPasDP(),
            "act",
            ("batch", "length", "embed"),
            TensorType.ACTIVATION,
            P(("data", "fsdp", "fsdp_transpose", "expert"), "context", None),
        ),
        (EPasDP(compound_fsdp_ep=True), "wi_0", moe_axes, TensorType.WEIGHT, P(("fsdp", "expert"), None, tp_ep)),
        (EPasDP(compound_fsdp_ep=True), "act", moe_axes, TensorType.ACTIVATION, P("expert", None, tp_ep)),
        (dp_c2, "wi_0", moe_axes, TensorType.WEIGHT, P(("fsdp", "fsdp_transpose", "expert"), None, tp_ep)),
        (EPasCP(compound_fsdp_ep=True), "wi_0", moe_axes, TensorType.WEIGHT, P(("fsdp", "expert"), None, tp_ep)),
        # Preserves post-#6274 depthwise conv1d rule alongside compound_fsdp_ep.
        (EPasCP(compound_fsdp_ep=True), "conv", ("conv_channels",), TensorType.WEIGHT, P(("fsdp", "fsdp_transpose"))),
    ):
      self.assertEqual(s(name, axes, tt), exp)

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
        s("attn_act", ("batch", "length", "heads", "head_dim"), TensorType.ACTIVATION),
        P(("data", "fsdp", "fsdp_transpose", "expert"), "context", ("tensor", "tensor_sequence"), None),
    )
    self.assertEqual(
        CPasEP(compound_fsdp_ep=True)("wi_0", ("experts", "expert_embed", "expert_mlp")),
        P(("fsdp", "context", "expert"), None, ("tensor", "tensor_sequence")),
    )

    class _BrokenCPasEP(DefaultSharding):

      def map_axis(self, axis: str, tensor_name: str, tensor_type: TensorType):
        return ("context", "expert") if axis == "experts" else super().map_axis(axis, tensor_name, tensor_type)

    with self.assertRaisesRegex(ValueError, "maps both 'experts' and 'expert_embed' onto mesh axis 'context'"):
      _BrokenCPasEP()("wi_0", ("experts", "expert_embed", "expert_mlp"))

  def test_tp_as_ep_rules(self):
    self.assertEqual(
        TPasEP()("wi_0", ("experts", "expert_embed", "expert_mlp")),
        P(("expert", "tensor"), ("fsdp", "fsdp_transpose", "context"), "tensor_sequence"),
    )
    self.assertEqual(
        TPasEP(compound_fsdp_ep=True)("wi_0", ("experts", "expert_embed", "expert_mlp")),
        P(("fsdp", "expert", "tensor"), None, "tensor_sequence"),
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
    }
    self.assertEqual(set(M3_SHARDING_PRESET_ALIASES.values()), set(expected_by_canonical))
    self.assertEqual(set(SHARDING_PRESETS) - {"default"}, set(expected_by_canonical))
    self.assertEqual(SHARDING_PRESETS["fsdp_x_ep"](), EPasDP(compound_fsdp_ep=True))
    for alias, canonical in sorted(M3_SHARDING_PRESET_ALIASES.items()):
      self.assertEqual(sharding_preset_from_name(alias), expected_by_canonical[canonical], alias)
      self.assertEqual(DeviceConfig(sharding_preset=alias).sharding_preset, alias)
    for default_alias in sorted(M3_SHARDING_PRESET_DEFAULT_ALIASES):
      self.assertEqual(sharding_preset_from_name(default_alias), DefaultSharding(), default_alias)
    ep_inst = EPasDP()
    self.assertIs(sharding_preset_from_name(ep_inst), ep_inst)
    dp_c, cp_c = EPasDP(compound_fsdp_ep=True), EPasCP(compound_fsdp_ep=True, two_d_fsdp=True)
    self.assertEqual(sharding_preset_from_name(ep_inst, compound_fsdp_ep=True), dp_c)
    self.assertEqual(sharding_preset_from_name(EPasCP(), compound_fsdp_ep=True, two_d_fsdp=True), cp_c)
    self.assertEqual(sharding_from_config(DeviceConfig(sharding_preset="fsdp_x_ep")), dp_c)
    self.assertEqual(sharding_from_config(DeviceConfig(sharding_preset="   ", compound_fsdp_ep=True)), dp_c)
    base_yml = os.path.join(MAXTEXT_CONFIGS_DIR, "base.yml")

    def _init_cfg(**kw):
      base_kw = {"enable_single_controller": True, "enable_checkpointing": False, "skip_jax_distributed_system": True}
      return pyconfig.initialize(["train.py", base_yml], **base_kw, **kw)

    q38_kw = {"use_m3_model": True, "model_name": "qwen3.8-flash-next-mini", "override_model_config": True}
    cfg = _init_cfg(
        **q38_kw,
        sharding_preset="ep_as_dp",
        compound_fsdp_ep=True,
        ici_fsdp_parallelism=2,
        ici_expert_parallelism=2,
        base_output_directory="/tmp/m3_preset_test",
    )
    self.assertEqual(sharding_from_config(cfg), EPasDP(compound_fsdp_ep=True))

    # Outside `with mesh:`, 2D FSDP is extracted from config; `default` stays plain unless options are passed.
    with jax.sharding.set_mesh(None):
      dp_c2, cp_c2 = EPasDP(compound_fsdp_ep=True, two_d_fsdp=True), EPasCP(compound_fsdp_ep=True, two_d_fsdp=True)
      for cfg_kw, exp in (
          ({"ici_fsdp_transpose_parallelism": 2, "compound_fsdp_ep": True}, dp_c2),
          ({"dcn_fsdp_transpose_parallelism": 2, "compound_fsdp_ep": True}, dp_c2),
          ({"sharding_preset": "default", "ici_fsdp_transpose_parallelism": 2}, DefaultSharding()),
          ({"sharding_preset": "ep_as_cp", "ici_fsdp_transpose_parallelism": 2, "compound_fsdp_ep": False}, EPasCP()),
          ({"sharding_preset": "ep_as_cp", "compound_fsdp_ep": True}, EPasCP(compound_fsdp_ep=True)),
          ({"sharding_preset": "ep_as_cp", "ici_fsdp_transpose_parallelism": 2, "compound_fsdp_ep": True}, cp_c2),
          ({"sharding_preset": "fsdp_x_ep", "ici_fsdp_transpose_parallelism": 2}, dp_c2),
      ):
        self.assertEqual(sharding_from_config(DeviceConfig(**cfg_kw)), exp)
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
    for bad_args, bad_kw in (
        (("default",), {"compound_fsdp_ep": True}),
        ((DefaultSharding(),), {"compound_fsdp_ep": True}),
        ((EPasDP(),), {"unknown_flag": True}),
    ):
      with self.assertRaisesRegex(ValueError, "does not accept options"):
        sharding_preset_from_name(*bad_args, **bad_kw)
    for cfg_cls in (DeviceConfig, HardwareAndMesh):
      with self.assertRaisesRegex(ValueError, "Unknown m3 sharding preset"):
        cfg_cls(sharding_preset="not_a_preset")
      with self.assertRaisesRegex(ValueError, "cannot be combined with sharding_preset='default'"):
        cfg_cls(sharding_preset="default", compound_fsdp_ep=True)
    for bad_kw in ({"sharding_preset": "ep_as_dp"}, {"compound_fsdp_ep": True}):
      with self.assertRaisesRegex(ValueError, "requires use_m3_model=True"):
        _init_cfg(use_m3_model=False, **bad_kw)
    for preset_name, par_kw in (
        ("cp_as_ep", {"ici_context_parallelism": 2, "context_parallel_load_balance": False}),
        ("tp_as_ep", {"ici_tensor_parallelism": 2}),
    ):
      cfg_rs = _init_cfg(
          model_name="qwen3.8-flash-next-mini",
          override_model_config=True,
          sharding_preset=preset_name,
          ici_expert_parallelism=1,
          use_tokamax_gmm=True,
          use_gmm_v2=True,
          use_ragged_sort=True,
          **par_kw,
      )
      self.assertTrue(cfg_rs.use_ragged_sort)
      bad_rag = _init_cfg(
          model_name="qwen3.8-flash-next-mini",
          override_model_config=True,
          sharding_preset=preset_name,
          ici_expert_parallelism=1,
          megablox=False,
          use_tokamax_gmm=False,
          use_gmm_v2=False,
          **par_kw,
      )
      with self.assertRaisesRegex(ValueError, "requires a sharded GMM backend"):
        m3_models.validate_model_moe_config(bad_rag)
    base = {
        "num_experts": 8,
        "sparse_matmul": True,
        "megablox": False,
        "use_tokamax_gmm": False,
        "use_gmm_v2": False,
        "sharding_preset": "",
    }

    def _typed_rag(cfg, s, **kw):
      return moe_lib.resolve_executor(cfg, s, moe=MoEConfig(kernel="ragged_dot"), **kw)

    with jax.sharding.set_mesh(None):
      for resolver in (moe_lib.moe_from_config, _typed_rag):
        for bad_cp in (2, -1):
          with self.assertRaisesRegex(ValueError, "requires a sharded GMM backend"):
            resolver(SimpleNamespace(**base, ici_context_parallelism=bad_cp), CPasEP())
        ok_cp1 = resolver(SimpleNamespace(**base, ici_context_parallelism=1), CPasEP())
        ok_allow = resolver(SimpleNamespace(**base, ici_context_parallelism=2), CPasEP(), allow_sharded_ragged_dot=True)
        self.assertEqual((ok_cp1.kind, ok_allow.kind), ("ragged_dot", "ragged_dot"))

  def test_compound_moe_execution_fails_closed_until_part2(self):
    if jax.device_count() < 4:
      self.skipTest(f"Requires >= 4 devices; found {jax.device_count()}.")
    mesh = create_mesh(ici={"fsdp": 2, "expert": 2}, devices=jax.devices()[:4])
    cfg_moe = SimpleNamespace(num_experts=8, sparse_matmul=True, use_tokamax_gmm=True, use_gmm_v2=True)
    x = jnp.zeros((4, 2, 16), dtype=jnp.float32)
    w = jnp.full((4, 2, 2), 0.5, dtype=jnp.float32)
    idx = jnp.zeros((4, 2, 2), dtype=jnp.int32)
    wi0 = jnp.zeros((8, 16, 12), dtype=jnp.float32)
    wo = jnp.zeros((8, 12, 16), dtype=jnp.float32)
    ex_std = moe_lib.moe_from_config(cfg_moe, EPasDP())
    ex_comp = moe_lib.moe_from_config(cfg_moe, EPasDP(compound_fsdp_ep=True))
    with jax.set_mesh(mesh):
      self.assertEqual(jax.jit(ex_std)(x, w, idx, wi0, wi0, wo).shape, x.shape)
      with self.assertRaisesRegex(NotImplementedError, "at most one mesh axis"):
        jax.jit(ex_comp)(x, w, idx, wi0, wi0, wo)

  def test_unsupported_model_rejects_compound_or_preset(self):
    mesh_1 = create_mesh(devices=jax.devices()[:1])
    q30b_cfg = m3_test_utils.tiny_config(
        "qwen3-30b-a3b",
        compound_fsdp_ep=True,
        use_tokamax_gmm=True,
        use_gmm_v2=True,
        base_output_directory="/tmp/m3_preset_q30b",
    )
    for fn in (
        lambda: model_creation_utils.create_model(q30b_cfg, mesh_1, rngs=nnx.Rngs(0)),
        lambda: m3_models.create_model(q30b_cfg, None, rngs=nnx.Rngs(0)),
        lambda: m3_models.validate_model_moe_config(q30b_cfg),
    ):
      with self.assertRaisesRegex(ValueError, "does not yet support sharding_preset="):
        fn()
    with self.assertRaisesRegex(ValueError, "does not implement"):
      mesh_from_config(q30b_cfg, devices=jax.devices()[:1])

    for bad_cfg in (
        SimpleNamespace(
            model_name="deepseek3-tiny", sharding_preset="fsdp_x_ep", compound_fsdp_ep=False, shard_mode="auto"
        ),
        SimpleNamespace(model_name="glm5.3-flash", sharding_preset="ep_as_dp", compound_fsdp_ep=True, shard_mode="auto"),
        SimpleNamespace(model_name="qwen3-vl-2b", sharding_preset="ep_as_cp", compound_fsdp_ep=False, shard_mode="auto"),
    ):
      with self.assertRaisesRegex(ValueError, "does not yet support sharding_preset="):
        m3_models.create_model(bad_cfg, mesh_1, rngs=nnx.Rngs(0))
      with self.assertRaisesRegex(ValueError, "does not implement"):
        mesh_from_config(bad_cfg, devices=jax.devices()[:1])
    expected_supported = (
        "llama3.1-8b llama3.1-70b llama3.1-405b llama3.3-70b "
        "qwen3-0.6b qwen3.8-flash-next qwen3.8-flash-next-mini qwen4-35b-a3b"
    ).split()
    self.assertEqual(m3_models.MODEL_SHARDING_PRESET_SUPPORT, frozenset(expected_supported))

    q3_tiny = m3_test_utils.tiny_model_config("qwen3-0.6b")
    self.assertIsInstance(m3_models.create_model(q3_tiny, mesh_1, rngs=nnx.Rngs(0)).sharding, DefaultSharding)
    q38_cfg = m3_test_utils.tiny_config(
        "qwen3.8-flash-next-mini", sharding_preset="fsdp_x_ep", base_output_directory="/tmp/m3_preset_q38_part1"
    )
    self.assertEqual(m3_models.create_model(q38_cfg, mesh_1, rngs=nnx.Rngs(0)).sharding, EPasDP(compound_fsdp_ep=True))


# ==============================================================================
# Compound Preset Execution in core/moe.py & Sequence-AG-Free HLO
# ==============================================================================


class MoeCompoundPresetExecutionTest(parameterized.TestCase):
  """Tests 4-CPU shard_map execution, capacity parity, explicit forced/natural routing, and sequence HLO."""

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
    self.probs = jax.nn.softmax(logits, axis=-1)
    top_vals, self.indices = jax.lax.top_k(self.probs, 2)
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
        ("ep_as_cp", EPasCP(), {"fsdp": 2, "expert": 2}),
        ("cp_as_ep", CPasEP(), {"context": 2, "expert": 2}),
        ("tp_as_ep", TPasEP(), {"expert": 2, "tensor": 2}),
        ("tp_as_ep_seq_tp", TPasEP(), {"expert": 2, "tensor_sequence": 2}),
    )
    for case_name, preset, ici_axes in cases:
      with self.subTest(case=case_name):
        mesh = create_mesh(ici=ici_axes, devices=self.devices)
        ex = moe_lib.moe_from_config(self.cfg_moe, preset)
        with jax.set_mesh(mesh):

          def _loss(x_i, w0, w1, w_o, ex_fn=ex):
            y = ex_fn(x_i, self.weights, self.indices, w0, w1, w_o)
            return jnp.sum(y * self.cot), y

          (_, got_out), got_grads = jax.jit(jax.value_and_grad(_loss, argnums=(0, 1, 2, 3), has_aux=True))(
              self.x, self.wi_0, self.wi_1, self.wo
          )
          got_fused = jax.jit(lambda x_i, gu, dn, ex_fn=ex: ex_fn.fused(x_i, self.weights, self.indices, gu, dn))(
              self.x, self.w_gu, self.wo
          )
        self.assertLess(float(jnp.max(jnp.abs(got_out - ref_out))), 1e-4)
        self.assertLess(float(jnp.max(jnp.abs(got_fused - ref_out))), 1e-4)
        for g_got, g_ref in zip(got_grads, ref_grads):
          self.assertLess(float(jnp.max(jnp.abs(g_got - g_ref))), 1e-4)

    # Negative controls: compound_fsdp_ep=True splits weight_experts and fails closed for weight-only FSDP axes;
    # sharded perturbation exceeds tolerance and non-divisible EP shapes fail closed.
    mesh_fsdp_ep = create_mesh(ici={"fsdp": 2, "expert": 2}, devices=self.devices)
    for preset in (EPasDP, EPasCP, CPasEP, TPasEP):
      ex_comp = moe_lib.moe_from_config(self.cfg_moe, preset(compound_fsdp_ep=True))
      self.assertIsNotNone(ex_comp.weight_experts)
      with self.subTest(fail_closed=preset.__name__), jax.set_mesh(mesh_fsdp_ep):
        with self.assertRaisesRegex(NotImplementedError, "at most one mesh axis"):
          jax.jit(ex_comp)(self.x, self.weights, self.indices, self.wi_0, self.wi_1, self.wo)
    mesh_ce = create_mesh(ici={"context": 2, "expert": 2}, devices=self.devices)
    ex_cp_ep = moe_lib.moe_from_config(self.cfg_moe, CPasEP())
    with jax.set_mesh(mesh_ce):
      bad_sharded = jax.jit(lambda x_i, w0, w1, w_o, ex_fn=ex_cp_ep: ex_fn(x_i, self.weights, self.indices, w0, w1, w_o))(
          self.x, jnp.roll(self.wi_0, 1, axis=0), self.wi_1, self.wo
      )
    self.assertGreater(float(jnp.max(jnp.abs(bad_sharded - ref_out))), 1e-3)
    with jax.set_mesh(mesh_fsdp_ep), self.assertRaisesRegex(ValueError, "cannot partition disjointly"):
      jax.jit(moe_lib.moe_from_config(self.cfg_moe, EPasCP()))(
          self.x[:2, :3, :], self.weights[:2, :3, :], self.indices[:2, :3, :], self.wi_0, self.wi_1, self.wo
      )

  def test_compound_ep_capacity_and_explicit_tp_as_ep(self):
    # `cap=5` exceeds rank 0's 4 tokens so rank 1 (`(2, 0)` on CPasEP vs `(0, 2)` on TPasEP) decides the 5th slot.
    cfg_cap = SimpleNamespace(
        num_experts=8, sparse_matmul=True, use_tokamax_gmm=True, use_gmm_v2=True, capacity_factor=1.25
    )
    idx_skew = jnp.broadcast_to(jnp.array([0, 1], dtype=jnp.int32), (4, 4, 2))
    w_skew = jax.nn.softmax(jax.random.normal(jax.random.key(96), (4, 4, 2), dtype=jnp.float32), axis=-1)

    def _cap_oracle(coords, cap):
      keep, idx_np, seen = np.zeros((4, 4, 2), dtype=bool), np.asarray(idx_skew), np.zeros(8, dtype=np.int32)
      for b_i, s_i in coords:
        for k_i in range(2):
          e = int(idx_np[b_i, s_i, k_i])
          if seen[e] < cap:
            keep[b_i, s_i, k_i], seen[e] = True, seen[e] + 1
      acc, x_np, w_np = np.zeros((4, 4, 16), dtype=np.float32), np.asarray(self.x), np.asarray(w_skew) * keep
      w0, w1, wo = np.asarray(self.wi_0), np.asarray(self.wi_1), np.asarray(self.wo)
      for e in range(2):
        g = x_np @ w0[e]
        acc += w_np[:, :, e : e + 1] * (((g * (1.0 / (1.0 + np.exp(-g)))) * (x_np @ w1[e])) @ wo[e])
      return np.asarray(acc)

    flat_coords = [(b_i, s_i) for b_i in range(4) for s_i in range(4)]
    cp_coords = [(2 * re + db, 2 * rc + ds) for rc in range(2) for re in range(2) for db in range(2) for ds in range(2)]
    tp_coords = [(2 * re + db, 2 * rt + ds) for re in range(2) for rt in range(2) for db in range(2) for ds in range(2)]
    flat_ref, cp_oracle, tp_oracle = _cap_oracle(flat_coords, 5), _cap_oracle(cp_coords, 5), _cap_oracle(tp_coords, 5)
    for preset, ici, oracle, wrong_oracle in (
        (CPasEP(), {"context": 2, "expert": 2}, cp_oracle, tp_oracle),
        (TPasEP(), {"expert": 2, "tensor": 2}, tp_oracle, cp_oracle),
    ):
      with jax.set_mesh(create_mesh(ici=ici, devices=self.devices)):
        ex = moe_lib.moe_from_config(cfg_cap, preset)
        out = np.asarray(jax.jit(lambda x_i, fn=ex: fn(x_i, w_skew, idx_skew, self.wi_0, self.wi_1, self.wo))(self.x))
      np.testing.assert_allclose(out, oracle, rtol=1e-5, atol=1e-5)
      for other in (flat_ref, wrong_oracle):
        self.assertGreater(float(np.max(np.abs(out - other))), 1e-3)
    ref_out = moe_lib.DENSE(self.x, self.weights, self.indices, self.wi_0, self.wi_1, self.wo)
    for preset, ici, tok_spec, w_spec in (
        (TPasEP(), {"expert": 2, "tensor": 2}, P("expert", None, None), P(("expert", "tensor"), None, None)),
        (CPasEP(), {"context": 2, "expert": 2}, P(None, None, None), P(("context", "expert"), None, None)),
    ):
      mesh_exp = create_mesh(ici=ici, devices=self.devices, explicit=True)
      ex_exp = moe_lib.moe_from_config(self.cfg_moe, preset)
      ts, ws, dp = NamedSharding(mesh_exp, tok_spec), NamedSharding(mesh_exp, w_spec), jax.device_put
      x_d, w_d, idx_d, p_d = (dp(a, ts) for a in (self.x, self.weights, self.indices, self.probs))
      w0_d, w1_d, wo_d = (dp(a, ws) for a in (self.wi_0, self.wi_1, self.wo))
      with jax.set_mesh(mesh_exp):
        res_out = jax.jit(lambda x_i, w_i, idx_i, w0, w1, w_o, ex_fn=ex_exp: x_i + ex_fn(x_i, w_i, idx_i, w0, w1, w_o))(
            x_d, w_d, idx_d, w0_d, w1_d, wo_d
        )
        forced_out = jax.jit(
            lambda x_i, w_i, p_i, f_i, w0, w1, w_o, ex_fn=ex_exp: x_i
            + ex_fn(x_i, w_i, None, w0, w1, w_o, forced_routed_experts=f_i, router_probs=p_i, norm_topk_prob=True)
        )(x_d, jnp.zeros_like(w_d), p_d, idx_d, w0_d, w1_d, wo_d)
      for out_arr in (res_out, forced_out):
        self.assertEqual(out_arr.sharding.spec, tok_spec)
        self.assertLess(float(jnp.max(jnp.abs(out_arr - (self.x + ref_out)))), 1e-4)

  def test_sequence_sharded_moe_hlo(self):
    # EPasCP/CPasEP emit 0 dim-1 sequence all-gathers (fwd+bwd for EPasCP); TPasEP omits `tensor` from
    # `expected_out_spec` so `S=6` takes the dim-0 branch (0 dim-1 AG) while divisible `(2, 8, 8)` emits 1.
    fe_p, ce_p = ("fsdp", "expert"), ("context", "expert")
    c0 = ("ep_as_cp", EPasCP(), {"fsdp": 2, "expert": 2}, P(*fe_p, None), "expert", (4, 8, 8), fe_p, 0)
    c1 = (
        "cp_as_ep",
        CPasEP(),
        {"fsdp": 1, "context": 2, "expert": 2},
        P("expert", "context", None),
        ce_p,
        (4, 8, 8),
        ("expert", "context"),
        0,
    )
    c2 = (
        "tp_as_ep_context_s6",
        TPasEP(),
        {"context": 2, "tensor": 2},
        P(None, "context", None),
        "tensor",
        (2, 6, 8),
        (None, "context"),
        0,
    )
    c3 = (
        "tp_as_ep_divisible",
        TPasEP(),
        {"context": 2, "tensor": 2},
        P(None, ("context", "tensor"), None),
        "tensor",
        (2, 8, 8),
        (None, "context"),
        1,
    )
    dp, k1, k2, k3 = jax.device_put, jax.random.key(101), jax.random.key(102), jax.random.key(103)
    for name, preset, ici, tok_spec, exp_w, shape, expected_prefix, exp_seq_ag in (c0, c1, c2, c3):
      with self.subTest(case=name):
        mesh = create_mesh(ici=ici, devices=self.devices)
        ex = moe_lib.moe_from_config(
            SimpleNamespace(num_experts=4, sparse_matmul=True, use_tokamax_gmm=True, use_gmm_v2=True), preset
        )
        b, s, d = shape
        ts, gs, ds = (
            NamedSharding(mesh, tok_spec),
            NamedSharding(mesh, P(exp_w, None, None, None)),
            NamedSharding(mesh, P(exp_w, None, None)),
        )
        x_in, w_in, i_in = (
            dp(jax.random.normal(k1, shape, jnp.float32), ts),
            dp(jnp.full((b, s, 2), 0.5, jnp.float32), ts),
            dp(jnp.zeros((b, s, 2), jnp.int32), ts),
        )
        gu_in, dn_in = dp(jax.random.normal(k2, (4, d, 2, 6), jnp.float32), gs), dp(
            jax.random.normal(k3, (4, 6, d), jnp.float32), ds
        )
        args = (x_in, w_in, i_in, gu_in, dn_in)

        def _seq_ags(fn, xs=args, **kw):
          txt = jax.jit(fn, **kw).lower(*xs).compile().as_text() or ""
          return _all_gather_lines(txt, extra_re=_HLO_SEQ_AG_RE)

        with jax.set_mesh(mesh):
          comp = jax.jit(ex.fused).lower(*args).compile()
          seq_ags = _all_gather_lines(comp.as_text() or "", extra_re=_HLO_SEQ_AG_RE)
          out = comp(*args)
          if name == "ep_as_cp":
            self.assertEmpty(
                _seq_ags(jax.grad(lambda xg, wg, ig, gug, dng, fn=ex: jnp.sum(fn.fused(xg, wg, ig, gug, dng))))
            )
            self.assertNotEmpty(_seq_ags(ex.fused, out_shardings=NamedSharding(mesh, P("fsdp", None, None))))
        self.assertLen(seq_ags, exp_seq_ag, msg=f"Unexpected dim-1 sequence all-gathers under {name}: {seq_ags}")
        self.assertEqual(tuple(out.sharding.spec)[:2], expected_prefix)


if __name__ == "__main__":
  absltest.main()
