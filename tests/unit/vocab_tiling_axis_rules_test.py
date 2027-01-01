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

"""Tests that logical axis rules shard vocabulary-tiling activations.

`vocabulary_tiling.py` constrains reshaped and chunked activations and logits
using `activation_embed_and_logits_batch_sequence`. Any config that sets
`override_logical_axis_rules: true` (or supplies a custom rule set) without
mapping `activation_embed_and_logits_batch_sequence` causes Flax/MaxText
sharding resolution to silently return `None`, replicating every vocab-tiling
chunk across all devices.
"""

import os
import sys

os.environ.setdefault("XLA_FLAGS", "--xla_force_host_platform_device_count=4")

# pylint: disable=wrong-import-position,g-import-not-at-top
from absl.testing import absltest
from absl.testing import parameterized
import jax
from maxtext.configs import pyconfig
from maxtext.configs import types
from maxtext.utils import maxtext_utils
from maxtext.utils import sharding
from maxtext.utils.globals import MAXTEXT_CONFIGS_DIR
from tests.utils.test_helpers import get_test_config_path
import pytest
import yaml

_CUSTOM_RULES_DIR = os.path.join(MAXTEXT_CONFIGS_DIR, "custom_mesh_and_rule")


def _axes_for_rule(rules, name):
  for rule in rules:
    if rule[0] == name:
      value = rule[1]
      if value is None:
        return []
      return [value] if isinstance(value, str) else list(value)
  return []


def _load_yaml(path):
  with open(path, encoding="utf-8") as f:
    return yaml.safe_load(f) or {}


def _effective_rule_sets():
  """Yields `(relative_path, effective_logical_axis_rules)` for configs."""
  base_path = os.path.join(MAXTEXT_CONFIGS_DIR, "base.yml")
  base_rules = _load_yaml(base_path)["logical_axis_rules"]
  yield "base.yml", base_rules

  if os.path.isdir(_CUSTOM_RULES_DIR):
    for file_name in sorted(os.listdir(_CUSTOM_RULES_DIR)):
      name, ext = os.path.splitext(file_name)
      if ext == ".yml":
        # pylint: disable=protected-access
        mesh_config = types.MaxTextConfig._load_mesh_config_from_yaml(name)
        # pylint: enable=protected-access
        yield (
            os.path.join("custom_mesh_and_rule", file_name),
            mesh_config.get("logical_axis_rules", []),
        )

  for root, _, files in os.walk(MAXTEXT_CONFIGS_DIR):
    if os.path.abspath(root).startswith(os.path.abspath(_CUSTOM_RULES_DIR)):
      continue
    for file_name in sorted(files):
      if not file_name.endswith(".yml"):
        continue
      path = os.path.join(root, file_name)
      rel = os.path.relpath(path, MAXTEXT_CONFIGS_DIR)
      if rel == "base.yml":
        continue
      config = _load_yaml(path)
      if isinstance(config, dict) and config.get("logical_axis_rules"):
        # pylint: disable=protected-access
        effective = pyconfig._apply_rules(base_rules, config["logical_axis_rules"], config)
        # pylint: enable=protected-access
        yield rel, effective


class VocabTilingAxisRulesTest(parameterized.TestCase):

  @pytest.mark.cpu_only
  def test_all_shipped_configs_cover_batch_axes_in_vocab_tiling_rule(self):
    """Shipped configs sharding logits batch must shard vocab-tiling chunks."""
    missing = []
    for rel, rules in _effective_rule_sets():
      batch_axes = _axes_for_rule(rules, "activation_embed_and_logits_batch")
      if not batch_axes:
        continue
      batch_seq_axes = _axes_for_rule(rules, "activation_embed_and_logits_batch_sequence")
      uncovered = [ax for ax in batch_axes if ax not in batch_seq_axes]
      if uncovered:
        missing.append(
            f"{rel}: activation_embed_and_logits_batch={batch_axes} but "
            f"activation_embed_and_logits_batch_sequence={batch_seq_axes} "
            f"(missing {uncovered})"
        )
    self.assertFalse(
        missing,
        "Configs with activation_embed_and_logits_batch must cover those axes "
        "in activation_embed_and_logits_batch_sequence:\n" + "\n".join(missing),
    )

  @parameterized.named_parameters(
      (
          "deepseek3_671b_2dfsdp",
          "deepseek3-671b-2dfsdp",
          {"ici_fsdp_parallelism": 2, "ici_fsdp_transpose_parallelism": 2},
          ("fsdp", "fsdp_transpose"),
      ),
      (
          "deepseek3_671b_batchsplit",
          "deepseek3-671b-batchsplit",
          {"ici_data_parallelism": 2, "ici_fsdp_parallelism": 2},
          ("data", "fsdp"),
      ),
  )
  @pytest.mark.cpu_only
  def test_deepseek3_override_configs_shard_vocab_tiling_specs(self, model_name, parallelism_overrides, expected_axes):
    """DeepSeek-V3 override configs shard vocab-tiling activations."""
    self.assertGreaterEqual(jax.device_count(), 4, "Test requires at least 4 host CPU devices.")
    cfg = pyconfig.initialize(
        [sys.argv[0], get_test_config_path()],
        run_name=f"vt_axis_rules_{model_name}",
        model_name=model_name,
        override_model_config=True,
        enable_checkpointing=False,
        hardware="cpu",
        megablox=False,
        sparse_matmul=False,
        base_num_decoder_layers=1,
        base_emb_dim=64,
        base_mlp_dim=64,
        base_moe_mlp_dim=64,
        base_num_query_heads=4,
        base_num_kv_heads=4,
        num_experts=4,
        num_experts_per_tok=2,
        vocab_size=128,
        max_target_length=64,
        per_device_batch_size=1,
        num_vocab_tiling=4,
        **parallelism_overrides,
    )
    mesh = maxtext_utils.get_mesh_from_config(cfg)

    hidden_spec = sharding.create_sharding(
        mesh,
        (
            "activation_embed_and_logits_batch",
            "activation_length",
            "activation_embed",
        ),
        rules=cfg.logical_axis_rules,
    )
    reshaped_hidden_spec = sharding.create_sharding(
        mesh,
        (
            "num_tile",
            "activation_embed_and_logits_batch_sequence",
            "activation_embed",
        ),
        rules=cfg.logical_axis_rules,
    )
    chunked_logits_spec = sharding.create_sharding(
        mesh,
        ("activation_embed_and_logits_batch_sequence", "activation_vocab"),
        rules=cfg.logical_axis_rules,
    )

    self.assertEqual(hidden_spec.spec[0], expected_axes)
    self.assertEqual(reshaped_hidden_spec.spec[1], expected_axes)
    self.assertEqual(chunked_logits_spec.spec[0], expected_axes)


if __name__ == "__main__":
  absltest.main()
