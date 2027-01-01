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

"""Unit tests for train_dpo.py."""

import dataclasses
import json
import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock
from absl.testing import parameterized
import jax
from jax.sharding import Mesh
import pytest
from tunix.sft.dpo.dpo_trainer import DPOTrainer

from maxtext.configs import pyconfig
from maxtext.trainers.post_train.dpo import train_dpo
from maxtext.utils import maxtext_utils
from maxtext.utils import sharding
from maxtext.utils.globals import MAXTEXT_ASSETS_ROOT, MAXTEXT_CONFIGS_DIR

pytestmark = [pytest.mark.post_training]


class TrainDPOTest(unittest.TestCase):
  """Tests for train_dpo.py."""

  def _valid_config(self, **overrides):
    """Returns a minimal valid config stub for `train_dpo.validate_config`."""
    defaults = {
        "optimizer_memory_host_offload": False,
        "num_vocab_tiling": 1,
        "context_parallel_load_balance": True,
        "ici_context_parallelism": 1,
        "dcn_context_parallelism": 1,
        "context_sharding": "context",
        "gradient_accumulation_steps": 1,
        "use_tunix_gradient_accumulation": True,
    }
    return SimpleNamespace(**{**defaults, **overrides})

  def test_validate_config_valid(self):
    config = self._valid_config()
    # Should not raise any exception
    train_dpo.validate_config(config)

  def test_validate_config_invalid_offload(self):
    config = self._valid_config(optimizer_memory_host_offload=True)
    with self.assertRaisesRegex(ValueError, "optimizer_memory_host_offload=True is not supported"):
      train_dpo.validate_config(config)

  def test_validate_config_invalid_vocab_tiling(self):
    config = self._valid_config(num_vocab_tiling=2)
    with self.assertRaisesRegex(ValueError, "Vocab Tiling is not supported with DPO"):
      train_dpo.validate_config(config)

  def test_validate_config_rejects_dp_sft(self):
    config = self._valid_config(use_dp_sft=True)
    with self.assertRaisesRegex(ValueError, "use_dp_sft=True is not supported in train_dpo.py"):
      train_dpo.validate_config(config)

  def test_setup_trainer_state_rejects_dp_sft(self):
    config = self._valid_config(use_dp_sft=True)
    with mock.patch.object(train_dpo.maxtext_utils, "get_mesh_from_config") as mock_mesh:
      with self.assertRaisesRegex(ValueError, "use_dp_sft=True is not supported in train_dpo.py"):
        train_dpo.setup_trainer_state(config)
      mock_mesh.assert_not_called()

  def test_validate_config_rejects_load_balanced_cp(self):
    config = self._valid_config(ici_context_parallelism=2, context_parallel_load_balance=True)
    with self.assertRaisesRegex(ValueError, "context_parallel_load_balance=False"):
      train_dpo.validate_config(config)

    dcn_config = self._valid_config(dcn_context_parallelism=2, context_parallel_load_balance=True)
    with self.assertRaisesRegex(ValueError, "context_parallel_load_balance=False"):
      train_dpo.validate_config(dcn_config)

  def test_validate_config_allows_cp_with_load_balance_disabled(self):
    config = self._valid_config(ici_context_parallelism=2, context_parallel_load_balance=False)
    train_dpo.validate_config(config)

  def test_setup_trainer_state_rejects_auto_cp_mesh_with_load_balance_enabled(self):
    config = SimpleNamespace(
        optimizer_memory_host_offload=False,
        num_vocab_tiling=1,
        context_parallel_load_balance=True,
        ici_context_parallelism=-1,
        dcn_context_parallelism=1,
        context_sharding="context",
        tokenizer_path="tok",
        tokenizer_type="huggingface",
        hf_access_token="",
        checkpoint_period=10,
        async_checkpointing=False,
        tensorboard_dir="",
        profiler="",
        eval_interval=-1,
        steps=10,
        gradient_accumulation_steps=1,
        use_tunix_gradient_accumulation=True,
        checkpoint_dir="",
        dpo=SimpleNamespace(
            algo="dpo",
            orpo_lambda=0.1,
            dpo_beta=0.1,
            dpo_label_smoothing=0.0,
            max_prompt_length=4,
        ),
        max_target_length=8,
    )
    with (
        mock.patch.object(
            train_dpo.maxtext_utils,
            "get_mesh_from_config",
            return_value=SimpleNamespace(shape={"context": 2}),
        ),
        mock.patch.object(train_dpo.tokenizer, "build_tokenizer") as mock_build_tokenizer,
        mock.patch.object(train_dpo.model_creation, "from_pretrained") as mock_from_pretrained,
    ):
      with self.assertRaisesRegex(ValueError, "context_parallel_load_balance=False"):
        train_dpo.setup_trainer_state(config)
      mock_build_tokenizer.assert_not_called()
      mock_from_pretrained.assert_not_called()

  def test_get_tunix_config_uses_input_data_sharding_spec(self):
    with tempfile.TemporaryDirectory() as tmp_dir:
      mt_config = pyconfig.initialize_pydantic(
          ["", os.path.join(MAXTEXT_CONFIGS_DIR, "post_train", "dpo.yml")],
          per_device_batch_size=1,
          run_name="test",
          base_output_directory=tmp_dir,
          tensorboard_dir=tmp_dir,
          skip_jax_distributed_system=True,
      )
      mesh = Mesh(maxtext_utils.create_device_mesh(mt_config), mt_config.mesh_axes)

      with_mesh = train_dpo.get_tunix_config(mt_config, mesh=mesh)
      without_mesh = train_dpo.get_tunix_config(mt_config)

    self.assertEqual(with_mesh.data_sharding_axis, tuple(sharding.get_input_data_sharding(mt_config, mesh).spec))
    tunix_default = next(
        f.default for f in dataclasses.fields(train_dpo.DPOTrainingConfig) if f.name == "data_sharding_axis"
    )
    self.assertEqual(without_mesh.data_sharding_axis, tunix_default)

  def test_get_tunix_config_checkpoint_root_directory_follows_enable_checkpointing(self):
    """Tunix must not get a checkpoint directory (and so no Orbax manager) when checkpointing is off."""
    with tempfile.TemporaryDirectory() as tmp_dir:
      for enable_checkpointing in (True, False):
        with self.subTest(enable_checkpointing=enable_checkpointing):
          mt_config = pyconfig.initialize_pydantic(
              ["", os.path.join(MAXTEXT_CONFIGS_DIR, "post_train", "dpo.yml")],
              per_device_batch_size=1,
              run_name="test",
              base_output_directory=tmp_dir,
              tensorboard_dir=tmp_dir,
              enable_checkpointing=enable_checkpointing,
              skip_jax_distributed_system=True,
          )
          self.assertTrue(mt_config.checkpoint_dir)
          tunix_cfg = train_dpo.get_tunix_config(mt_config)
          expected = mt_config.checkpoint_dir if enable_checkpointing else None
          self.assertEqual(tunix_cfg.checkpoint_root_directory, expected)

  def test_dpo_yml_enables_tunix_gradient_accumulation(self):
    with tempfile.TemporaryDirectory() as tmp_dir:
      mt_config = pyconfig.initialize_pydantic(
          ["", os.path.join(MAXTEXT_CONFIGS_DIR, "post_train", "dpo.yml")],
          run_name="test",
          base_output_directory=tmp_dir,
          tensorboard_dir=tmp_dir,
          skip_jax_distributed_system=True,
      )
    self.assertTrue(mt_config.use_tunix_gradient_accumulation)

  def test_validate_config_rejects_ga_without_tunix_ga(self):
    config = self._valid_config(gradient_accumulation_steps=2, use_tunix_gradient_accumulation=False)
    with self.assertRaisesRegex(ValueError, "use_tunix_gradient_accumulation=True"):
      train_dpo.validate_config(config)

    with tempfile.TemporaryDirectory() as tmp_dir:
      with self.assertRaisesRegex(ValueError, "use_tunix_gradient_accumulation=True"):
        pyconfig.initialize_pydantic(
            ["", os.path.join(MAXTEXT_CONFIGS_DIR, "post_train", "dpo.yml")],
            run_name="test",
            base_output_directory=tmp_dir,
            tensorboard_dir=tmp_dir,
            gradient_accumulation_steps=2,
            use_tunix_gradient_accumulation=False,
            skip_jax_distributed_system=True,
        )


class TrainDPOGradientAccumulationTest(parameterized.TestCase):
  """End-to-end tests verifying DPO/ORPO gradient accumulation consumes g micro-batches per optimizer step."""

  @parameterized.named_parameters(
      ("hf_dpo", "hf", "hf", "dpo"),
      ("grain_hf_dpo", "grain", "hf", "dpo"),
      ("hf_orpo", "hf", "hf", "orpo"),
  )
  def test_dpo_gradient_accumulation_microbatch_and_step_counts(self, dataset_type, grain_file_type, algo):
    num_devices = jax.device_count()
    ga_steps = 2
    train_steps = 2
    num_rows = max(64, num_devices * 16)
    rows_per_fwd = []

    orig_prepare = DPOTrainer._prepare_inputs  # pylint: disable=protected-access

    def spy_prepare(trainer_self, training_input):
      chosen = training_input.chosen_ids if hasattr(training_input, "chosen_ids") else training_input["chosen_ids"]
      rows_per_fwd.append(int(chosen.shape[0]))
      return orig_prepare(trainer_self, training_input)

    with tempfile.TemporaryDirectory() as tmp_dir:
      pref_path = os.path.join(tmp_dir, "pref.jsonl")
      with open(pref_path, "w", encoding="utf-8") as f:
        for i in range(num_rows):
          f.write(
              json.dumps({"chosen": f"Human: q {i}? Assistant: yes {i}", "rejected": f"Human: q {i}? Assistant: no {i}"})
              + "\n"
          )

      cfg = pyconfig.initialize_pydantic(
          [
              "",
              os.path.join(MAXTEXT_CONFIGS_DIR, "post_train", "dpo.yml"),
              f"base_output_directory={tmp_dir}",
              "run_name=dpo_ga_e2e",
              f"tokenizer_path={os.path.join(MAXTEXT_ASSETS_ROOT, 'tokenizers', 'qwen3-tokenizer')}",
              "tokenizer_type=huggingface",
              f"dataset_type={dataset_type}",
              f"grain_file_type={grain_file_type}",
              "hf_path=json",
              f"hf_train_files={pref_path}",
              "train_split=train",
              "enable_data_shuffling=False",
              "per_device_batch_size=1",
              f"gradient_accumulation_steps={ga_steps}",
              f"steps={train_steps}",
              "max_target_length=64",
              "scan_layers=False",
              "override_model_config=True",
              "attention=dot_product",
              "enable_checkpointing=False",
              "eval_interval=0",
              "skip_jax_distributed_system=True",
              "grain_worker_count=0",
              "base_emb_dim=32",
              "base_num_query_heads=2",
              "base_num_kv_heads=2",
              "base_mlp_dim=64",
              "base_num_decoder_layers=2",
              "head_dim=16",
              f"dpo.algo={algo}",
              f"ici_data_parallelism={num_devices}",
              "mesh_axes=['data']",
              "logical_axis_rules=[['batch','data']]",
              "data_sharding=['data']",
          ]
      )
      train_dpo.validate_config(cfg)
      with mock.patch.object(DPOTrainer, "_prepare_inputs", autospec=True, side_effect=spy_prepare):
        train_dpo.train(cfg)

    expected_micro = num_devices
    expected_step = expected_micro * ga_steps
    self.assertEqual(rows_per_fwd, [expected_micro] * (train_steps * ga_steps))
    per_step = [sum(rows_per_fwd[i : i + ga_steps]) for i in range(0, len(rows_per_fwd), ga_steps)]
    self.assertEqual(per_step, [expected_step] * train_steps)


if __name__ == "__main__":
  unittest.main()
