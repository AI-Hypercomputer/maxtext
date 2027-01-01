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

"""Unit tests for the `from_pyconfig` / `to_pyconfig` bridge."""

import os
import pathlib
import re
import types as pytypes
from unittest import mock

from absl.testing import absltest
from maxtext.configs import pyconfig
from maxtext.configs import types as config_types
from maxtext.m3.configs import pyconfig_bridge
from maxtext.m3.configs.cli_parser import parse_args
from maxtext.m3.configs.moe_config import MoEConfig
from maxtext.m3.configs.pyconfig_bridge import ConfigMigrationError, from_pyconfig, to_pyconfig
from maxtext.m3.configs.training_config import DataPipelineConfig, MeshConfig, TrainingConfig, TransformConfig
from maxtext.m3.models.glm5_3_flash.glm5_config import Glm5ModelConfig
from maxtext.m3.models.granitemoe.granitemoe_config import GraniteMoeModelConfig
from maxtext.m3.models.qwen3.qwen3_config import Qwen3Config
from maxtext.m3.models.qwen3_8_flash_next.qwen3_8_config import Qwen3_8FlashNextConfig
from maxtext.m3.models.registry import MODEL_GARDEN_REGISTRY

_BASE_YML = str(pathlib.Path(__file__).resolve().parents[3] / "src" / "maxtext" / "configs" / "base.yml")


class PyconfigBridgeTest(absltest.TestCase):
  """Tests `from_pyconfig` translation and fail-fast checks."""

  def setUp(self):
    super().setUp()
    self._tmpdir = self.create_tempdir().full_path

  def _init_cfg(self, *overrides: str):
    return pyconfig.initialize(
        [
            "",
            _BASE_YML,
            f"base_output_directory={self._tmpdir}",
            "run_name=bridge_test",
            "skip_jax_distributed_system=true",
            *overrides,
        ]
    )

  def test_matches_cli_parser_for_the_same_settings(self):
    # Fields `pyconfig` resolves (schedule length, AdamW `mu_dtype`, HLO dump paths/flags); the CLI leaves them at their
    # "inherit" defaults.
    resolved = {
        "optimizer": ("learning_rate_schedule_steps", "mu_dtype"),
        "aot": ("dump_hlo_gcs_dir", "dump_hlo_xla_flags"),
    }
    cases: list[tuple[str, tuple[str, ...], tuple[str, ...]]] = [
        ("qwen3-0.6b", (), ()),
        ("qwen3-vl-2b", ("scan_layers=false",), ("--transforms.scan_layers=false",)),
        ("glm5.3-flash", (), ("--data.packing=false",)),  # Its YAML sets `packing: false` (GLM-5 doesn't support it).
        ("granite-3.0-1b-a400m", (), ()),
        ("qwen3.8-flash-next", (), ()),
        ("qwen4-35b-a3b", (), ()),
    ]
    for model_name, py_extra, cli_extra in cases:
      with self.subTest(model=model_name):
        cfg = self._init_cfg(f"model_name={model_name}", "steps=20", *py_extra)
        bridge_model, bridge_train = from_pyconfig(cfg)
        # Direct `MaxTextConfig` input matches `HyperParameters` wrapper input.
        self.assertEqual(from_pyconfig(cfg._pydantic_config), (bridge_model, bridge_train))  # pylint: disable=protected-access
        cli_model, cli_train = parse_args(
            [
                f"--model_name={model_name}",
                "--run_name=bridge_test",
                f"--base_output_directory={self._tmpdir}",
                "--steps=20",
                *cli_extra,
            ]
        )
        self.assertEqual(bridge_model, cli_model)
        bridge_dump, cli_dump = bridge_train.model_dump(), cli_train.model_dump()
        for sub_name, keys in resolved.items():
          for key in keys:
            bridge_dump[sub_name].pop(key)
            cli_dump[sub_name].pop(key)
        self.assertEqual(bridge_dump, cli_dump)

  def test_architecture_overrides_across_model_families(self):
    q3_cfg = self._init_cfg(
        "model_name=qwen3-0.6b",
        "override_model_config=true",
        "base_emb_dim=64",
        "base_mlp_dim=128",
        "base_num_decoder_layers=2",
        "base_num_query_heads=4",
        "base_num_kv_heads=2",
        "head_dim=16",
        "vocab_size=256",
        "final_logits_soft_cap=30.0",
        "dtype=float32",
        "weight_dtype=bfloat16",
    )
    q3_model, q3_train = from_pyconfig(q3_cfg)
    self.assertIsInstance(q3_model, Qwen3Config)
    self.assertEqual(q3_model.hidden_size, 64)
    self.assertEqual(q3_model.intermediate_size, 128)
    self.assertEqual(q3_model.num_hidden_layers, 2)
    self.assertEqual(q3_model.num_attention_heads, 4)
    self.assertEqual(q3_model.num_key_value_heads, 2)
    self.assertEqual(q3_model.head_dim, 16)
    self.assertEqual(q3_model.vocab_size, 256)
    self.assertEqual(q3_model.final_logits_soft_cap, 30.0)
    self.assertEqual(q3_model.compute_dtype, config_types.DType.FLOAT32)
    self.assertEqual(q3_model.param_dtype, config_types.DType.BFLOAT16)
    self.assertEqual(q3_train.optimizer.mu_dtype, config_types.DType.BFLOAT16)

    # `final_logits_soft_cap=0.0` translates to `None` (disabled sentinel).
    q3_nocap = self._init_cfg("model_name=qwen3-0.6b", "final_logits_soft_cap=0.0")
    self.assertIsNone(from_pyconfig(q3_nocap)[0].final_logits_soft_cap)
    # It also disables a preset's soft cap: `MaxTextConfig` already turned 0.0 into None, which must not be skipped.
    capped_preset = Qwen3Config.model_validate(
        {**Qwen3Config.qwen3_0_6b().model_dump(round_trip=True, exclude_unset=True), "final_logits_soft_cap": 30.0}
    )
    with mock.patch.dict(MODEL_GARDEN_REGISTRY, {"qwen3-0.6b": lambda: capped_preset}):
      self.assertEqual(from_pyconfig(self._init_cfg("model_name=qwen3-0.6b"))[0].final_logits_soft_cap, 30.0)
      self.assertIsNone(from_pyconfig(q3_nocap)[0].final_logits_soft_cap)

    # GraniteMoE routes `num_experts` -> `num_local_experts` and validates derived `head_dim`.
    gm_cfg = self._init_cfg(
        "model_name=granite-3.0-1b-a400m",
        "override_model_config=true",
        "base_emb_dim=64",
        "base_num_query_heads=4",
        "base_num_kv_heads=2",
        "head_dim=16",
        "base_mlp_dim=32",
        "base_moe_mlp_dim=32",
        "num_experts=4",
        "num_experts_per_tok=2",
    )
    gm_model, _ = from_pyconfig(gm_cfg)
    self.assertIsInstance(gm_model, GraniteMoeModelConfig)
    self.assertEqual(gm_model.num_local_experts, 4)
    self.assertEqual(gm_model.intermediate_size, 32)
    self.assertEqual(gm_model.head_dim, 16)
    self.assertEqual(gm_model.param_scan_axis, 0)

    bad_gm_head = self._init_cfg(
        "model_name=granite-3.0-1b-a400m",
        "override_model_config=true",
        "base_emb_dim=64",
        "base_num_query_heads=4",
        "base_num_kv_heads=2",
        "head_dim=32",
    )
    with self.assertRaisesRegex(ConfigMigrationError, "head_dim"):
      from_pyconfig(bad_gm_head)

    bad_gm_mlp = pytypes.SimpleNamespace(
        model_name="granite-3.0-1b-a400m",
        model_fields_set={"base_mlp_dim", "base_moe_mlp_dim"},
        base_mlp_dim=32,
        base_moe_mlp_dim=64,
        opt_type="adamw",
    )
    with self.assertRaisesRegex(ConfigMigrationError, "Conflicting overrides"):
      from_pyconfig(bad_gm_mlp)

    # Qwen3.8-Flash-Next routes `base_mlp_dim` -> `shared_expert_intermediate_size`,
    # `base_moe_mlp_dim` -> `moe_intermediate_size`, and `num_experts` -> `n_routed_experts`.
    q38_stub = pytypes.SimpleNamespace(
        model_name="qwen3.8-flash-next",
        model_fields_set={
            "base_mlp_dim",
            "base_moe_mlp_dim",
            "num_experts",
            "gdn_chunk_inverse",
            "gdn_kernel_backend",
        },
        base_mlp_dim=64,
        base_moe_mlp_dim=128,
        num_experts=16,
        gdn_chunk_inverse="solve",
        gdn_kernel_backend="tokamax",
        opt_type="adamw",
    )
    q38_model, _ = from_pyconfig(q38_stub)
    self.assertIsInstance(q38_model, Qwen3_8FlashNextConfig)
    self.assertEqual(q38_model.shared_expert_intermediate_size, 64)
    self.assertEqual(q38_model.moe_intermediate_size, 128)
    self.assertEqual(q38_model.n_routed_experts, 16)
    self.assertEqual(q38_model.gdn_chunk_inverse, "solve")
    self.assertEqual(q38_model.gdn_kernel_backend, "tokamax")

    # Dense model rejects MoE override.
    bad_dense = pytypes.SimpleNamespace(
        model_name="qwen3-0.6b",
        model_fields_set={"num_experts"},
        num_experts=8,
        opt_type="adamw",
    )
    with self.assertRaisesRegex(ConfigMigrationError, "num_experts"):
      from_pyconfig(bad_dense)

    # `-Instruct` suffix normalizes when passed via stub config.
    inst_stub = pytypes.SimpleNamespace(model_name="qwen3-0.6b-Instruct", model_fields_set=set(), opt_type="adamw")
    self.assertIsInstance(from_pyconfig(inst_stub)[0], Qwen3Config)

  def test_training_fields_renames_mesh_and_mode(self):
    cfg = self._init_cfg(
        "model_name=qwen3-0.6b",
        "steps=12",
        "max_target_length=64",
        "per_device_batch_size=1",
        "num_vocab_tiling=4",
        "vocab_tiling_ag_once=true",
        "use_tokamax_linear_ce=true",
        "init_weights_seed=99",
        "learning_rate=1e-3",
        "learning_rate_final_fraction=0.05",
        "freeze_vision_encoder_params=false",
        "param_update_stochastic_rounding=true",
        "optimizer_memory_host_offload=true",
        "optimizer_device_resident_gib=2.5",
        "checkpoint_todelete_full_path=/tmp/del",
        "shard_mode=explicit",
        "ici_fsdp_parallelism=2",
        "ici_tensor_parallelism=2",
        "scan_layers=false",
        "param_scan_axis=0",
        "parameter_memory_host_offload=true",
        "remat_policy=none",
        "quantization=int8",
        "use_qwix_quantization=true",
        "profiler=xplane",
    )
    model_cfg, train_cfg = from_pyconfig(cfg)
    self.assertEqual(model_cfg.param_scan_axis, 0)
    self.assertEqual(train_cfg.steps, 12)
    self.assertEqual(train_cfg.max_target_length, 64)
    self.assertEqual(train_cfg.num_vocab_tiling, 4)
    self.assertTrue(train_cfg.vocab_tiling_ag_once)
    self.assertTrue(train_cfg.use_tokamax_linear_ce)
    self.assertEqual(train_cfg.init_weights_seed, 99)
    self.assertAlmostEqual(train_cfg.optimizer.learning_rate, 1e-3)
    self.assertAlmostEqual(train_cfg.optimizer.learning_rate_final_fraction, 0.05)
    self.assertFalse(train_cfg.optimizer.freeze_vision_encoder_params)
    self.assertTrue(train_cfg.optimizer.param_update_stochastic_rounding)
    self.assertEqual(train_cfg.optimizer.optimizer_device_resident_gib, 2.5)
    self.assertEqual(train_cfg.checkpoint.checkpoint_todelete_full_path, "/tmp/del")
    self.assertEqual(train_cfg.mesh.shard_mode, "explicit")
    self.assertEqual((train_cfg.mesh.ici.fsdp, train_cfg.mesh.ici.tensor, train_cfg.mesh.dcn.data), (2, 2, -1))
    self.assertFalse(train_cfg.transforms.scan_layers)
    self.assertTrue(train_cfg.transforms.optimizer_memory_host_offload)
    self.assertTrue(train_cfg.transforms.parameter_memory_host_offload)
    self.assertEqual(train_cfg.transforms.remat_policy, "none")
    self.assertEqual(train_cfg.transforms.quantization, config_types.QuantizationType.INT8)
    self.assertEqual(train_cfg.profiling.profiler, config_types.ProfilerType.XPLANE)

    # `Glm5ModelConfig.param_scan_axis` is fixed at 0 (matches `Glm5Model`'s axis-0 superblock scan).
    glm_default, _ = from_pyconfig(self._init_cfg("model_name=glm5.3-flash"))
    self.assertIsInstance(glm_default, Glm5ModelConfig)
    self.assertEqual(glm_default.param_scan_axis, 0)
    with self.assertRaisesRegex(ConfigMigrationError, "param_scan_axis"):
      from_pyconfig(self._init_cfg("model_name=glm5.3-flash", "override_model_config=true", "param_scan_axis=1"))

    # `compiled_trainstep_file` rejected in `mode='train'`, allowed with AOT/HLO flags in `mode='aot'`.
    with mock.patch.dict(os.environ, {"XLA_FLAGS": ""}):
      aot_cfg = self._init_cfg(
          "model_name=qwen3-0.6b",
          "compiled_trainstep_file=/tmp/step.bin",
          "internal_compile=true",
          "internal_compile_num_devices=8",
          "compile_xla_flags=--xla_foo=1",
          "dump_step=3",
          "dump_hlo=true",
          "dump_hlo_local_dir=/tmp/hlo/",
          "dump_hlo_delete_local_after=false",
          "dump_hlo_gcs_dir=gs://b/hlo/",
          "dump_hlo_module_name=jit_fwd_bwd",
          "dump_hlo_local_module_name=jit_update",
          "dump_hlo_xla_flags=--xla_dump_hlo_as_text",
          "dump_hlo_upload_all=true",
      )
    with self.assertRaisesRegex(ConfigMigrationError, "compiled_trainstep_file"):
      from_pyconfig(aot_cfg, mode="train")
    _, aot_train = from_pyconfig(aot_cfg, mode="aot")
    self.assertEqual(aot_train.aot.compiled_trainstep_file, "/tmp/step.bin")
    self.assertTrue(aot_train.aot.internal_compile)
    self.assertEqual(aot_train.aot.internal_compile_num_devices, 8)
    self.assertEqual(aot_train.aot.compile_xla_flags, "--xla_foo=1")
    self.assertEqual(aot_train.aot.dump_step, 3)
    self.assertTrue(aot_train.aot.dump_hlo)
    self.assertEqual(aot_train.aot.dump_hlo_local_dir, "/tmp/hlo/")
    self.assertFalse(aot_train.aot.dump_hlo_delete_local_after)
    self.assertEqual(aot_train.aot.dump_hlo_gcs_dir, "gs://b/hlo/")
    self.assertEqual(aot_train.aot.dump_hlo_module_name, "jit_fwd_bwd")
    self.assertEqual(aot_train.aot.dump_hlo_local_module_name, "jit_update")
    self.assertEqual(aot_train.aot.dump_hlo_xla_flags, "--xla_dump_hlo_as_text")
    self.assertTrue(aot_train.aot.dump_hlo_upload_all)

    with self.assertRaisesRegex(ValueError, "mode"):
      from_pyconfig(cfg, mode="invalid")  # type: ignore[arg-type]

  def test_goodput_default_vs_explicit_override(self):
    # Outside test runners, `base.yml` enables goodput defaults passively; `from_pyconfig` must not fail.
    with mock.patch("maxtext.configs.pyconfig._is_running_in_test", return_value=False):
      prod_default_cfg = self._init_cfg("model_name=qwen3-0.6b")
    self.assertTrue(prod_default_cfg.enable_goodput_recording)
    self.assertTrue(prod_default_cfg.monitor_goodput)
    from_pyconfig(prod_default_cfg)

    # Explicitly disabling goodput succeeds cleanly.
    off_cfg = self._init_cfg("model_name=qwen3-0.6b", "enable_goodput_recording=false", "monitor_goodput=false")
    from_pyconfig(off_cfg)

    # Explicitly enabling goodput fails fast with `ConfigMigrationError`.
    on_cfg = self._init_cfg("model_name=qwen3-0.6b", "enable_goodput_recording=true")
    with self.assertRaisesRegex(ConfigMigrationError, "enable_goodput_recording=True"):
      from_pyconfig(on_cfg)

  def test_unsupported_flags_and_migration_errors(self):
    # Parallelism axes m3 does not build (pipeline, Ulysses, sequence, ...) are rejected even from a custom `.yml`.
    for axis_flag in ("ici_pipeline_parallelism", "dcn_sequence_parallelism"):
      stub = pytypes.SimpleNamespace(model_name="qwen3-0.6b", model_fields_set=set(), opt_type="adamw", **{axis_flag: 2})
      with self.assertRaisesRegex(ConfigMigrationError, axis_flag):
        from_pyconfig(stub)

    # Axes a family does not implement are rejected by `validate_training_config`.
    granite_context = pytypes.SimpleNamespace(
        model_name="granite-3.0-1b-a400m", model_fields_set=set(), ici_context_parallelism=2, opt_type="adamw"
    )
    with self.assertRaisesRegex(ConfigMigrationError, "does not support mesh axes"):
      from_pyconfig(granite_context)

    # Context parallelism needs all-gather without load balancing (`base.yml` enables load balancing).
    with self.assertRaisesRegex(ConfigMigrationError, "context_parallel_load_balance=True"):
      from_pyconfig(self._init_cfg("model_name=qwen3-0.6b", "ici_context_parallelism=2"))
    _, cp_train = from_pyconfig(
        self._init_cfg("model_name=qwen3-0.6b", "ici_context_parallelism=2", "context_parallel_load_balance=false")
    )
    self.assertEqual(cp_train.mesh.ici.context, 2)

    # Live non-goal scalar/bool/enum checks catch values even when absent from `model_fields_set`.
    scalar_stub = pytypes.SimpleNamespace(
        model_name="qwen3-0.6b",
        model_fields_set=set(),
        moe_dropless_fallback="step",
        enable_diloco=True,
        opt_type="adamw",
    )
    with self.assertRaisesRegex(ConfigMigrationError, "enable_diloco=True"):
      from_pyconfig(scalar_stub)

    # Quantization without qwix rejected.
    bad_quant = pytypes.SimpleNamespace(
        model_name="qwen3-0.6b",
        model_fields_set=set(),
        quantization="int8",
        use_qwix_quantization=False,
        opt_type="adamw",
    )
    with self.assertRaisesRegex(ConfigMigrationError, "use_qwix_quantization=True"):
      from_pyconfig(bad_quant)

    # Unsupported optimizer, explicit unmapped flag, and unknown model name.
    bad_opt = pytypes.SimpleNamespace(model_name="qwen3-0.6b", model_fields_set=set(), opt_type="muon")
    with self.assertRaisesRegex(ConfigMigrationError, "opt_type"):
      from_pyconfig(bad_opt)

    bad_explicit = pytypes.SimpleNamespace(
        model_name="qwen3-0.6b",
        model_fields_set={"global_parameter_scale"},
        global_parameter_scale=2,
        opt_type="adamw",
    )
    with self.assertRaisesRegex(ConfigMigrationError, "global_parameter_scale"):
      from_pyconfig(bad_explicit)
    # Also from a custom `.yml`, where `pyconfig` omits the key from `model_fields_set`.
    yaml_scale = pytypes.SimpleNamespace(
        model_name="qwen3-0.6b", model_fields_set=set(), global_parameter_scale=2, opt_type="adamw"
    )
    with self.assertRaisesRegex(ConfigMigrationError, r"global_parameter_scale=2"):
      from_pyconfig(yaml_scale)
    from_pyconfig(self._init_cfg("model_name=qwen3-0.6b", "global_parameter_scale=1"))  # Inactive value is a no-op.

    bad_model = pytypes.SimpleNamespace(model_name="llama3-8b", model_fields_set=set(), opt_type="adamw")
    with self.assertRaisesRegex(ConfigMigrationError, "Unknown m3 model"):
      from_pyconfig(bad_model)

    # `num_vocab_tiling` indivisibility fails fast via `ConfigMigrationError`.
    bad_tiling = pytypes.SimpleNamespace(
        model_name="qwen3-0.6b",
        model_fields_set=set(),
        per_device_batch_size=1.0,
        max_target_length=10,
        num_vocab_tiling=4,
        opt_type="adamw",
    )
    with self.assertRaisesRegex(ConfigMigrationError, "num_vocab_tiling"):
      from_pyconfig(bad_tiling)

  def test_family_fixed_settings_must_match(self):
    # Explicit values equal to the family's `PYCONFIG_CONSTANTS` are accepted.
    from_pyconfig(
        self._init_cfg(
            "model_name=qwen3-0.6b", "decoder_block=qwen3", "enable_dropout=false", "mlp_activations=['silu','linear']"
        )
    )
    from_pyconfig(self._init_cfg("model_name=glm5.3-flash", "megablox=false", "attention_type=mla"))

    # Values that differ, or settings the family does not fix, are rejected instead of silently ignored (`pyconfig`
    # only rejects values that conflict with the model YAML, and not with `override_model_config=true`).
    with self.assertRaisesRegex(ConfigMigrationError, r"enable_dropout=True \(Qwen3Config fixes it to False\)"):
      from_pyconfig(self._init_cfg("model_name=qwen3-0.6b", "override_model_config=true", "enable_dropout=true"))
    with self.assertRaisesRegex(ConfigMigrationError, r"megablox=True \(m3 has no Megablox kernel"):
      from_pyconfig(
          self._init_cfg(
              "model_name=glm5.3-flash",
              "override_model_config=true",
              "megablox=true",
              "use_tokamax_gmm=false",
              "use_gmm_v2=false",
          )
      )
    with self.assertRaisesRegex(ConfigMigrationError, r"vision_encoder_block=.* \(not configurable for Qwen3Config\)"):
      from_pyconfig(
          self._init_cfg("model_name=qwen3-0.6b", "override_model_config=true", "vision_encoder_block=qwen3_vl")
      )

    # `tokenizer_type` stays an ignored no-op.
    from_pyconfig(self._init_cfg("model_name=qwen3-0.6b", "override_model_config=true", "tokenizer_type=sentencepiece"))

    # `rope_type` is configurable on LLaMA 3 (`rope_scaling`) while fixed to `'yarn'` on DeepSeek-V3.
    llama_cfg, _ = from_pyconfig(self._init_cfg("model_name=llama3.3-70b", "rope_type=llama3.1", "rope_use_scale=false"))
    self.assertEqual((llama_cfg.rope_scaling, llama_cfg.rope_use_scale), ("llama3.1", False))
    # Explicit `rope_type=default` on `llama3.1*` keeps LLaMA 3.1 RoPE (matching legacy `attentions.py` and `from_config`).
    llama31_cfg, _ = from_pyconfig(self._init_cfg("model_name=llama3.1-8b", "rope_type=default"))
    self.assertEqual(llama31_cfg.rope_scaling, "llama3.1")
    from_pyconfig(self._init_cfg("model_name=deepseek3-tiny", "rope_type=yarn", "megablox=false"))
    with self.assertRaisesRegex(ConfigMigrationError, r"rope_type='default' \(DeepseekV3Config fixes it to 'yarn'\)"):
      from_pyconfig(
          self._init_cfg("model_name=deepseek3-tiny", "override_model_config=true", "rope_type=default", "megablox=false")
      )

  def test_explicit_none_and_empty_values_translate(self):
    _, train_cfg = from_pyconfig(
        self._init_cfg(
            "model_name=qwen3-0.6b",
            "metrics_file=None",
            "remat_policy=None",
            "quantization=None",
            "checkpoint_todelete_full_path=''",
            # `pyconfig` itself resolves these: the tokenizer from `HF_IDS`, and an empty token to None.
            "tokenizer_path=None",
            "hf_access_token=''",
        )
    )
    self.assertEqual(train_cfg.metrics.metrics_file, "")
    self.assertEqual(train_cfg.transforms.remat_policy, "none")
    self.assertEqual(train_cfg.transforms.quantization, config_types.QuantizationType.NONE)
    self.assertIsNone(train_cfg.checkpoint.checkpoint_todelete_full_path)
    self.assertEqual(train_cfg.data.tokenizer_path, "Qwen/Qwen3-0.6B")
    self.assertIsNone(train_cfg.data.hf_access_token)

    # A directly built `MaxTextConfig` leaves `tokenizer_path=None` (only `pyconfig` resolves it): use `HF_IDS`.
    no_tokenizer = pytypes.SimpleNamespace(
        model_name="qwen3-0.6b", model_fields_set=set(), tokenizer_path=None, opt_type="adamw"
    )
    self.assertEqual(from_pyconfig(no_tokenizer)[1].data.tokenizer_path, "Qwen/Qwen3-0.6B")

  def test_explicit_inactive_unsupported_flags_are_accepted(self):
    # Value-audited flags set to their inactive value are no-ops; active values are still rejected.
    from_pyconfig(
        self._init_cfg(
            "model_name=qwen3-0.6b",
            "enable_wandb=false",
            "ici_pipeline_parallelism=1",
            "fp8_moe=false",
            "use_ring_of_experts=false",
        )
    )
    with self.assertRaisesRegex(ConfigMigrationError, r"\[enable_wandb=True\]"):
      from_pyconfig(self._init_cfg("model_name=qwen3-0.6b", "enable_wandb=true"))
    from_pyconfig(self._init_cfg("model_name=qwen3.8-flash-next", "compound_fsdp_ep=false", 'sharding_preset=""'))
    for k, s, v in (("compound_fsdp_ep", "true", True), ("sharding_preset", "fsdp_x_ep", "fsdp_x_ep")):
      for bad in (
          self._init_cfg("model_name=qwen3.8-flash-next", "use_m3_model=true", f"{k}={s}"),
          pytypes.SimpleNamespace(model_name="qwen3.8-flash-next", model_fields_set=set(), opt_type="adamw", **{k: v}),
      ):
        with self.assertRaisesRegex(ConfigMigrationError, rf"{k}="):
          from_pyconfig(bad)
    # Legacy MoE flags set in a custom `.yml` (absent from `model_fields_set`) fail fast via `unsupported_moe_settings`.
    for bad_yaml in ({"fp8_moe": True}, {"use_ring_of_experts": True}):
      with self.subTest(bad_yaml=bad_yaml):
        yaml_moe = pytypes.SimpleNamespace(
            model_name="glm5.3-flash", model_fields_set=set(), opt_type="adamw", **bad_yaml
        )
        key = next(iter(bad_yaml))
        with self.assertRaisesRegex(ConfigMigrationError, rf"{key}=True"):
          from_pyconfig(yaml_moe)

  def test_moe_settings_map_to_training_config_moe(self):
    # A family's own kernel (fixed in `PYCONFIG_CONSTANTS`, or `base.yml`'s default) maps to None.
    for model_name in ("qwen3-0.6b", "glm5.3-flash", "granite-3.0-1b-a400m", "qwen3.8-flash-next"):
      with self.subTest(model=model_name):
        _, train_cfg = from_pyconfig(self._init_cfg(f"model_name={model_name}"))
        self.assertIsNone(train_cfg.moe.kernel)
    _, train_cfg = from_pyconfig(
        self._init_cfg(
            "model_name=glm5.3-flash",
            "capacity_factor=1.25",
            "moe_dropless_buffer_factor=0.0",
            "attention_type=mla",
        )
    )
    self.assertEqual(
        (train_cfg.moe.capacity_factor, train_cfg.moe.ragged_buffer_factor, train_cfg.moe.dropless_buffer_factor),
        (1.25, None, 0.0),
    )
    self.assertFalse(train_cfg.moe.use_ragged_sort)
    # The kernel is a per-run choice: families no longer fix the kernel booleans.
    _, train_cfg = from_pyconfig(
        self._init_cfg("model_name=glm5.3-flash", "override_model_config=true", "use_gmm_v2=false", "attention_type=mla")
    )
    self.assertEqual(train_cfg.moe.kernel, "tokamax")
    _, train_cfg = from_pyconfig(
        self._init_cfg("model_name=granite-3.0-1b-a400m", "override_model_config=true", "use_tokamax_gmm=true")
    )
    self.assertEqual(train_cfg.moe.kernel, "tokamax")
    # Families whose YAML leaves the kernel flags alone (Qwen3-MoE, DeepSeek-V3) too; their default is `gmm_v2`.
    _, train_cfg = from_pyconfig(self._init_cfg("model_name=qwen3-30b-a3b", "megablox=false"))
    self.assertEqual(train_cfg.moe.kernel, "ragged_dot")
    _, train_cfg = from_pyconfig(self._init_cfg("model_name=deepseek3-tiny", "use_tokamax_gmm=true", "megablox=false"))
    self.assertEqual(train_cfg.moe.kernel, "tokamax")
    _, train_cfg = from_pyconfig(
        self._init_cfg("model_name=deepseek3-tiny", "use_tokamax_gmm=true", "use_gmm_v2=true", "megablox=false")
    )
    self.assertIsNone(train_cfg.moe.kernel)  # `gmm_v2` is DeepSeek-V3's default.
    for model_name in ("qwen3-30b-a3b", "glm5.3-flash"):
      with self.subTest(model=model_name, kernel="dense"):
        _, train_cfg = from_pyconfig(
            self._init_cfg(f"model_name={model_name}", "override_model_config=true", "sparse_matmul=false")
        )
        self.assertEqual(train_cfg.moe.kernel, "dense")
    # Legacy Megablox fails fast on live values (un-overridden `base.yml`, custom YAML, explicit, and `hardware=cpu`).
    for model_name in ("qwen3-30b-a3b", "deepseek3-tiny"):
      for overrides in ((), ("megablox=true",), ("hardware=cpu",)):
        with self.subTest(model=model_name, overrides=overrides):
          with self.assertRaisesRegex(ConfigMigrationError, r"megablox=True \(m3 has no Megablox kernel"):
            from_pyconfig(self._init_cfg(f"model_name={model_name}", *overrides))
    yaml_megablox = pytypes.SimpleNamespace(
        model_name="glm5.3-flash",
        model_fields_set=set(),
        sparse_matmul=True,
        megablox=True,
        use_tokamax_gmm=False,
        use_gmm_v2=False,
        opt_type="adamw",
    )
    with self.assertRaisesRegex(ConfigMigrationError, r"megablox=True \(m3 has no Megablox kernel"):
      from_pyconfig(yaml_megablox)
    # Partial stubs use the same family-default / `MaxTextConfig` fallbacks in validation and translation.
    partial_qwen = pytypes.SimpleNamespace(model_name="qwen3-30b-a3b", model_fields_set=set(), opt_type="adamw")
    _, partial_qwen_train = from_pyconfig(partial_qwen)
    self.assertIsNone(partial_qwen_train.moe.kernel)
    partial_glm = pytypes.SimpleNamespace(
        model_name="glm5.3-flash", model_fields_set=set(), use_gmm_v2=True, packing=False, opt_type="adamw"
    )
    _, partial_glm_train = from_pyconfig(partial_glm)
    self.assertIsNone(partial_glm_train.moe.kernel)
    with self.assertRaisesRegex(ConfigMigrationError, "sequence packing"):
      from_pyconfig(self._init_cfg("model_name=glm5.3-flash", "override_model_config=true", "packing=true"))
    with self.assertRaisesRegex(ConfigMigrationError, "routed_bias_update_rate"):
      from_pyconfig(
          pytypes.SimpleNamespace(
              model_name="glm5.3-flash",
              model_fields_set=set(),
              packing=False,
              routed_bias_update_rate=0.01,
              opt_type="adamw",
          )
      )
    yaml_bad_gmm_v2 = pytypes.SimpleNamespace(
        model_name="qwen3-30b-a3b",
        model_fields_set=set(),
        sparse_matmul=True,
        megablox=True,
        use_tokamax_gmm=False,
        use_gmm_v2=True,
        opt_type="adamw",
    )
    with self.assertRaisesRegex(ConfigMigrationError, r"use_gmm_v2=True requires use_tokamax_gmm=True"):
      from_pyconfig(yaml_bad_gmm_v2)
    # On CPU, explicit kernel selection matches TPU (including partial overrides on YAML-backed and m3-only families).
    with self.assertRaisesRegex(ConfigMigrationError, r"megablox=True \(m3 has no Megablox kernel"):
      from_pyconfig(self._init_cfg("model_name=qwen3-30b-a3b", "hardware=cpu", "use_tokamax_gmm=false"))
    _, cpu_glm_ragged = from_pyconfig(
        self._init_cfg(
            "model_name=glm5.3-flash",
            "hardware=cpu",
            "override_model_config=true",
            "use_tokamax_gmm=false",
            "use_gmm_v2=false",
            "attention_type=mla",
        )
    )
    self.assertEqual(cpu_glm_ragged.moe.kernel, "ragged_dot")
    _, cpu_gmm = from_pyconfig(
        self._init_cfg("model_name=qwen3-30b-a3b", "hardware=cpu", "use_tokamax_gmm=true", "use_gmm_v2=true")
    )
    self.assertIsNone(cpu_gmm.moe.kernel)  # `gmm_v2` is Qwen3-MoE's default.
    _, cpu_tokamax = from_pyconfig(self._init_cfg("model_name=qwen3-30b-a3b", "hardware=cpu", "use_tokamax_gmm=true"))
    self.assertEqual(cpu_tokamax.moe.kernel, "tokamax")
    _, cpu_ragged = from_pyconfig(self._init_cfg("model_name=qwen3-30b-a3b", "hardware=cpu", "megablox=false"))
    self.assertEqual(cpu_ragged.moe.kernel, "ragged_dot")

    # Dense models fail closed on explicit or live non-default MoE flags.
    for override in ("use_tokamax_gmm=true", "sparse_matmul=false", "megablox=false", "capacity_factor=1.5"):
      with self.subTest(dense_override=override):
        with self.assertRaisesRegex(ConfigMigrationError, r"not valid for dense model Qwen3Config"):
          from_pyconfig(self._init_cfg("model_name=qwen3-0.6b", override))
    for live_kwargs in (
        {"capacity_factor": 1.5},
        {"use_ragged_sort": True},
        {"sparse_matmul": False},
        {"use_tokamax_gmm": True},
        {"use_gmm_v2": True},
    ):
      with self.subTest(dense_live=live_kwargs):
        stub = pytypes.SimpleNamespace(model_name="qwen3-0.6b", model_fields_set=set(), opt_type="adamw", **live_kwargs)
        with self.assertRaisesRegex(ConfigMigrationError, r"not valid for dense model Qwen3Config"):
          from_pyconfig(stub)

    # `ragged_buffer_factor` and `use_ragged_sort` (`MaxTextConfig` only allows them with EP > 1).
    _, train_cfg = from_pyconfig(
        self._init_cfg(
            "model_name=glm5.3-flash",
            "ici_expert_parallelism=2",
            "ragged_buffer_factor=1.5",
            "use_ragged_sort=true",
            "attention_type=mla",
        )
    )
    self.assertEqual((train_cfg.moe.ragged_buffer_factor, train_cfg.moe.use_ragged_sort), (1.5, True))
    # GraniteMoE runs `ragged_dot`, which has no ragged sort.
    with self.assertRaisesRegex(ConfigMigrationError, "use_ragged_sort"):
      from_pyconfig(self._init_cfg("model_name=granite-3.0-1b-a400m", "ici_expert_parallelism=2", "use_ragged_sort=true"))

  def test_selective_host_offload_flags_fail_closed_and_accept_inactive_defaults(self):
    # Explicit CLI inactive defaults are accepted without ConfigMigrationError.
    for case_name, overrides in (
        ("inactive_selective_flag", ("selective_host_offload=false",)),
        (
            "inactive_all_four_defaults",
            (
                "selective_host_offload=false",
                "host_offload_param_patterns=[]",
                "selective_host_offload_optimizer_mode=host_compute",
                "selective_host_offload_num_chunks=16",
            ),
        ),
    ):
      with self.subTest(case=case_name):
        from_pyconfig(self._init_cfg("model_name=qwen3-0.6b", *overrides))

    # Active selective offload overrides fail closed across CLI and non-model_fields_set (YAML) paths.
    active_cases = (
        (
            "cli_selective_on",
            self._init_cfg(
                "model_name=qwen3-0.6b",
                "use_m3_model=true",
                "selective_host_offload=true",
                "host_offload_param_patterns=['(?:^|/)embedding$']",
            ),
            r"selective_host_offload=True",
        ),
        (
            "cli_patterns_only",
            self._init_cfg("model_name=qwen3-0.6b", "host_offload_param_patterns=['(?:^|/)embedding$']"),
            r"host_offload_param_patterns=",
        ),
        (
            "cli_optimizer_mode",
            self._init_cfg("model_name=qwen3-0.6b", "selective_host_offload_optimizer_mode=lazy_sparse"),
            r"selective_host_offload_optimizer_mode='lazy_sparse'",
        ),
        (
            "cli_num_chunks",
            self._init_cfg("model_name=qwen3-0.6b", "selective_host_offload_num_chunks=8"),
            r"selective_host_offload_num_chunks=8",
        ),
        (
            "yaml_selective_on",
            pytypes.SimpleNamespace(
                model_name="qwen3-0.6b",
                model_fields_set=set(),
                selective_host_offload=True,
                host_offload_param_patterns=["(?:^|/)embedding$"],
                opt_type="adamw",
            ),
            r"selective_host_offload=True",
        ),
        (
            "yaml_optimizer_mode",
            pytypes.SimpleNamespace(
                model_name="qwen3-0.6b",
                model_fields_set=set(),
                selective_host_offload=False,
                selective_host_offload_optimizer_mode="streamed_chunks",
                opt_type="adamw",
            ),
            r"selective_host_offload_optimizer_mode='streamed_chunks'",
        ),
        (
            "yaml_patterns_only",
            pytypes.SimpleNamespace(
                model_name="qwen3-0.6b",
                model_fields_set=set(),
                host_offload_param_patterns=["(?:^|/)embedding$"],
                opt_type="adamw",
            ),
            r"host_offload_param_patterns=",
        ),
        (
            "yaml_num_chunks",
            pytypes.SimpleNamespace(
                model_name="qwen3-0.6b",
                model_fields_set=set(),
                selective_host_offload_num_chunks=8,
                opt_type="adamw",
            ),
            r"selective_host_offload_num_chunks=8",
        ),
    )
    for case_name, cfg, pattern in active_cases:
      with self.subTest(case=case_name):
        with self.assertRaisesRegex(ConfigMigrationError, pattern):
          from_pyconfig(cfg)

  def test_audited_key_sets_match_maxtext_config_schema(self):
    mt_fields = set(config_types.MaxTextConfig.model_fields)
    # pylint: disable=protected-access
    self.assertEmpty(pyconfig_bridge._TRANSLATED_PYCONFIG_KEYS - mt_fields)
    self.assertEmpty(pyconfig_bridge._IGNORED_PYCONFIG_KEYS - mt_fields)
    self.assertEmpty(pyconfig_bridge._EXPLICIT_GOODPUT_FLAGS - mt_fields)
    self.assertEmpty(pyconfig_bridge._CONSTANT_KEYS - mt_fields)
    self.assertEmpty(pyconfig_bridge._VALUE_AUDITED_KEYS - mt_fields)
    self.assertEmpty(pyconfig_bridge._MOE_PYCONFIG_KEYS - mt_fields)
    self.assertEmpty(set(pyconfig_bridge._UNSUPPORTED_FLAGS) - mt_fields)
    self.assertEmpty(pyconfig_bridge._TRANSLATED_PYCONFIG_KEYS & pyconfig_bridge._IGNORED_PYCONFIG_KEYS)
    self.assertEmpty(pyconfig_bridge._TRANSLATED_PYCONFIG_KEYS & set(pyconfig_bridge._UNSUPPORTED_FLAGS))
    self.assertEmpty(pyconfig_bridge._CONSTANT_KEYS & set(pyconfig_bridge._UNSUPPORTED_FLAGS))
    # Every `MaxTextConfig` per-axis parallelism field is either an m3 mesh axis or rejected when active.
    for field in mt_fields:
      if re.fullmatch(r"(?:ici|dcn)_\w+_parallelism", field):
        with self.subTest(field=field):
          self.assertIn(field, pyconfig_bridge._TRANSLATED_PYCONFIG_KEYS | set(pyconfig_bridge._UNSUPPORTED_FLAGS))
    # pylint: enable=protected-access

  def test_to_pyconfig_translates_typed_configs(self):
    model_cfg = Qwen3Config.from_model_name("qwen3-0.6b", num_hidden_layers=2, param_scan_axis=0)
    train_cfg = TrainingConfig(
        run_name="typed",
        base_output_directory=self._tmpdir,
        per_device_batch_size=2.0,
        steps=5,
        mesh=MeshConfig(ici={"fsdp": 2}),
        transforms=TransformConfig(scan_layers=False, remat_policy="custom", remat_save_names=("query_proj",)),
        data=DataPipelineConfig(hf_access_token="hf_secret_token"),
    )
    cfg = to_pyconfig(model_cfg, train_cfg)
    self.assertIsInstance(cfg, config_types.MaxTextConfig)
    # The model's architecture and family constants, not `MaxTextConfig` defaults.
    self.assertEqual((cfg.model_name, cfg.num_decoder_layers, cfg.emb_dim), ("qwen3-0.6b", 2, model_cfg.hidden_size))
    self.assertEqual(cfg.decoder_block.value, "qwen3")
    self.assertEqual((cfg.weight_dtype, cfg.dtype, cfg.param_scan_axis), ("float32", "bfloat16", 0))
    # `TrainingConfig` fields under their `base.yml` names; `None` steps become `-1`, which `MaxTextConfig` resolves.
    self.assertEqual((cfg.steps, cfg.learning_rate_schedule_steps, cfg.scan_layers), (5, 5, False))
    self.assertFalse(cfg.use_tokamax_linear_ce)
    self.assertTrue(
        to_pyconfig(model_cfg, train_cfg.model_copy(update={"use_tokamax_linear_ce": True})).use_tokamax_linear_ce
    )
    self.assertEqual((cfg.ici_fsdp_parallelism, cfg.ici_tensor_parallelism), (2, 1))
    self.assertFalse(cfg.context_parallel_load_balance)
    cp_cfg = to_pyconfig(model_cfg, train_cfg.model_copy(update={"mesh": MeshConfig(ici={"context": 2})}))
    self.assertFalse(cp_cfg.context_parallel_load_balance)
    # pylint: disable-next=protected-access
    self.assertEmpty(pyconfig_bridge._check_non_goal_values(cp_cfg, set(), mode="train"))
    self.assertEqual(list(cfg.tensors_on_device), ["query_proj"])
    self.assertEqual(cfg.hf_access_token, "hf_secret_token")
    # Empty `remat_save_names` with `remat_policy='custom'` must not inherit `MaxTextConfig`'s default saved tensors.
    empty_custom = train_cfg.model_copy(
        update={"transforms": TransformConfig(scan_layers=False, remat_policy="custom", remat_save_names=())}
    )
    self.assertEqual(list(to_pyconfig(model_cfg, empty_custom).tensors_on_device), [])
    # Values `MaxTextConfig` derives.
    self.assertEqual(cfg.tensorboard_dir, f"{self._tmpdir}/typed/tensorboard/")
    self.assertGreater(cfg.global_batch_size_to_train_on, 0)

    # m3 quantizes with qwix, except the MX recipes, which run on `jax.nn.scaled_dot_general`.
    self.assertFalse(cfg.use_qwix_quantization)
    for quant, uses_qwix in (("int8", True), ("jax_mxfp8", False), ("jax_mxfp4", False)):
      quant_train = train_cfg.model_copy(update={"transforms": TransformConfig(quantization=quant)})
      self.assertEqual(to_pyconfig(model_cfg, quant_train).use_qwix_quantization, uses_qwix, quant)

    # `from_pyconfig` matches `to_pyconfig` for MX recipes (`use_qwix_quantization=False` accepted, `True` rejected).
    mx_ok = self._init_cfg("model_name=qwen3-0.6b", "quantization=jax_mxfp8", "use_qwix_quantization=false")
    self.assertEqual(from_pyconfig(mx_ok)[1].transforms.quantization, config_types.QuantizationType.JAX_MXFP8)
    mx_bad = pytypes.SimpleNamespace(
        model_name="qwen3-0.6b",
        model_fields_set=set(),
        quantization="jax_mxfp8",
        use_qwix_quantization=True,
        opt_type="adamw",
    )
    with self.assertRaisesRegex(ConfigMigrationError, "does not support use_qwix_quantization=True"):
      from_pyconfig(mx_bad)

    with self.assertRaisesRegex(TypeError, "TrainingConfig"):
      to_pyconfig(model_cfg, None)  # type: ignore[arg-type]
    with self.assertRaisesRegex(TypeError, "ModelConfig"):
      to_pyconfig(self._init_cfg("model_name=qwen3-0.6b"), train_cfg)  # type: ignore[arg-type]
    with self.assertRaisesRegex(NotImplementedError, r"TrainingConfig\.moe"):
      to_pyconfig(model_cfg, train_cfg.model_copy(update={"moe": MoEConfig(kernel="tokamax")}))


if __name__ == "__main__":
  absltest.main()
