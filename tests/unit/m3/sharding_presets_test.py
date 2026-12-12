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

from absl.testing import absltest
from absl.testing import parameterized
import jax
from jax.sharding import AbstractMesh
from jax.sharding import PartitionSpec as P
from maxtext.common.common_types import M3_SHARDING_PRESET_ALIASES
from maxtext.common.common_types import M3_SHARDING_PRESET_DEFAULT_ALIASES
from maxtext.configs import pyconfig
from maxtext.m3.configs.config import DeviceConfig
from maxtext.m3.core.sharding import DefaultSharding
from maxtext.m3.core.sharding import EPasCP
from maxtext.m3.core.sharding import EPasDP
from maxtext.m3.core.sharding import FSDPxEP
from maxtext.m3.core.sharding import FSDPxEP_2D
from maxtext.m3.core.sharding import MESH_AXIS_NAMES
from maxtext.m3.core.sharding import SHARDING_PRESETS
from maxtext.m3.core.sharding import ServingSharding
from maxtext.m3.core.sharding import TensorType
from maxtext.m3.core.sharding import fsdp_x_ep_axes
from maxtext.m3.core.sharding import sharding_from_config
from maxtext.m3.core.sharding import sharding_preset_from_name
from maxtext.utils.globals import MAXTEXT_CONFIGS_DIR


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

  def test_alias_parity_and_sharding_from_config(self):
    expected_by_canonical = {
        "ep_as_dp": EPasDP(),
        "fsdp_x_ep": EPasDP(compound_fsdp_ep=True),
        "ep_as_cp": EPasCP(),
    }
    self.assertEqual(set(M3_SHARDING_PRESET_ALIASES.values()), set(expected_by_canonical))
    self.assertEqual(set(SHARDING_PRESETS) - {"default"}, set(expected_by_canonical))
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
    for bad_kw in ({"sharding_preset": "ep_as_dp"}, {"compound_fsdp_ep": True}):
      with self.assertRaisesRegex(ValueError, "requires use_m3_model=True"):
        pyconfig.initialize(
            ["train.py", base_yml],
            enable_single_controller=True,
            use_m3_model=False,
            enable_checkpointing=False,
            skip_jax_distributed_system=True,
            **bad_kw,
        )


if __name__ == "__main__":
  absltest.main()
