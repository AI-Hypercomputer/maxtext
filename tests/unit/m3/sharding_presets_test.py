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

"""Unit tests for compound FSDPxEP sharding presets and config validation."""

import os
from types import SimpleNamespace

from absl.testing import absltest, parameterized
from flax import nnx
import jax
import jax.numpy as jnp
from jax.sharding import AbstractMesh, PartitionSpec as P
from maxtext.common.common_types import M3_SHARDING_PRESET_ALIASES, M3_SHARDING_PRESET_DEFAULT_ALIASES
from maxtext.configs import pyconfig
from maxtext.configs.types import HardwareAndMesh
from maxtext.m3 import models as m3_models
from maxtext.m3.configs.config import DeviceConfig
from maxtext.m3.core import moe as moe_lib
from maxtext.m3.core.sharding import (
    MESH_AXIS_NAMES,
    SHARDING_PRESETS,
    DefaultSharding,
    EPasCP,
    EPasDP,
    FSDPxEP,
    FSDPxEP_2D,
    ServingSharding,
    TensorType,
    create_mesh,
    fsdp_x_ep_axes,
    mesh_from_config,
    sharding_from_config,
    sharding_preset_from_name,
)
from maxtext.utils import model_creation_utils
from maxtext.utils.globals import MAXTEXT_CONFIGS_DIR
import numpy as np
from tests.utils import m3_test_utils


class ShardingStrategyPresetsTest(parameterized.TestCase):
  """Tests FSDPxEP helpers, EPasDP/EPasCP compound modes, config validation, and alias parity."""

  def test_compound_axis_helpers(self):
    self.assertEqual(FSDPxEP, ("fsdp", "expert"))
    self.assertEqual(FSDPxEP_2D, ("fsdp", "fsdp_transpose", "expert"))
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

  def test_alias_parity_and_sharding_from_config(self):
    expected_by_canonical = {
        "ep_as_dp": EPasDP(),
        "fsdp_x_ep": EPasDP(compound_fsdp_ep=True),
        "ep_as_cp": EPasCP(),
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

  def test_compound_moe_execution_matches_standard_ep(self):
    if jax.device_count() < 4:
      self.skipTest(f"Requires >= 4 devices; found {jax.device_count()}.")
    mesh = create_mesh(ici={"fsdp": 2, "expert": 2}, devices=jax.devices()[:4])
    cfg_moe = SimpleNamespace(num_experts=8, sparse_matmul=True, use_tokamax_gmm=True, use_gmm_v2=True)
    rng = np.random.default_rng(7)
    x = jnp.asarray(rng.standard_normal((4, 2, 16)), dtype=jnp.float32)
    w = jnp.full((4, 2, 2), 0.5, dtype=jnp.float32)
    idx = jnp.asarray(rng.integers(0, 8, size=(4, 2, 2)), dtype=jnp.int32)
    wi0 = jnp.asarray(rng.standard_normal((8, 16, 12)) * 0.2, dtype=jnp.float32)
    wi1 = jnp.asarray(rng.standard_normal((8, 16, 12)) * 0.2, dtype=jnp.float32)
    wo = jnp.asarray(rng.standard_normal((8, 12, 16)) * 0.2, dtype=jnp.float32)
    ex_std = moe_lib.moe_from_config(cfg_moe, EPasDP())
    ex_comp = moe_lib.moe_from_config(cfg_moe, EPasDP(compound_fsdp_ep=True))
    with jax.set_mesh(mesh):
      out_std, grads_std = jax.jit(
          jax.value_and_grad(lambda a, b, c, d: jnp.sum(ex_std(a, w, idx, b, c, d) ** 2), argnums=(0, 1, 2, 3))
      )(x, wi0, wi1, wo)
      out_comp, grads_comp = jax.jit(
          jax.value_and_grad(lambda a, b, c, d: jnp.sum(ex_comp(a, w, idx, b, c, d) ** 2), argnums=(0, 1, 2, 3))
      )(x, wi0, wi1, wo)
      np.testing.assert_allclose(np.asarray(out_comp), np.asarray(out_std), rtol=1e-4, atol=1e-4)
      for g_comp, g_std in zip(grads_comp, grads_std):
        np.testing.assert_allclose(np.asarray(g_comp), np.asarray(g_std), rtol=1e-4, atol=1e-4)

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


if __name__ == "__main__":
  absltest.main()
