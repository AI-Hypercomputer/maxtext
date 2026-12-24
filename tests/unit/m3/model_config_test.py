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

"""Unit tests for `ModelConfig`, concrete m3 model family configs, and `MODEL_GARDEN_REGISTRY`."""

import json
import pathlib
import types
from typing import Any
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
from flax import nnx
import jax
import jax.numpy as jnp
from maxtext.configs import pyconfig
from maxtext.configs.components import DType
from maxtext.configs.types import MaxTextConfig
from maxtext.m3 import models as m3_models
from maxtext.m3.configs.moe_config import MoEConfig
from maxtext.m3.configs.training_config import TrainingConfig, TransformConfig, validate_training_config
from maxtext.m3.core import moe as m3_moe
from maxtext.m3.infra import scan as m3_scan
from maxtext.m3.core import sharding as m3_sharding
from maxtext.m3.models.deepseek_v3 import modeling_deepseek_v3
from maxtext.m3.models.deepseek_v3.deepseek_v3_config import DeepseekV3Config
from maxtext.m3.models.glm5_3_flash.glm5_config import Glm5ModelConfig
from maxtext.m3.models.glm5_3_flash.modeling_glm5_3_flash import Glm5Model
from maxtext.m3.models.granitemoe.granitemoe_config import GraniteMoeModelConfig
from maxtext.m3.models.granitemoe.modeling_granitemoe import GraniteMoeConfig
from maxtext.m3.models.llama3 import modeling_llama3
from maxtext.m3.models.llama3.llama3_config import Llama3Config
from maxtext.m3.models.model_config import ModelConfig, coerce_dtype
from maxtext.m3.models.qwen3 import modeling_qwen3
from maxtext.m3.models.qwen3 import qwen3_flops
from maxtext.m3.models.qwen3.qwen3_config import Qwen3Config
from maxtext.m3.models.qwen3_8_flash_next import modeling_qwen3_8_flash_next
from maxtext.m3.models.qwen3_8_flash_next import qwen3_8_flops
from maxtext.m3.models.qwen3_8_flash_next.qwen3_8_config import Qwen3_8FlashNextConfig
from maxtext.m3.models.qwen3_moe import modeling_qwen3_moe
from maxtext.m3.models.qwen3_moe.qwen3_moe_config import Qwen3MoeConfig
from maxtext.m3.models.qwen3_vl import modeling_qwen3_vl
from maxtext.m3.models.qwen3_vl import qwen3_vl_flops
from maxtext.m3.models.qwen3_vl.qwen3_vl_config import Qwen3VLConfig
from maxtext.m3.models.registry import (
    MODEL_GARDEN_REGISTRY,
    get_pyconfig_model_dict,
    normalize_model_name,
)
import numpy as np
from pydantic import ValidationError, computed_field
import yaml

from tests.utils import m3_test_utils

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
_MODEL_YAML_DIR = _REPO_ROOT / "src" / "maxtext" / "configs" / "models"


def _fsdp_mesh(model_name: str) -> jax.sharding.Mesh:
  """A mesh over the model's supported axes with every device on `fsdp`."""
  axes = m3_models.MODEL_SUPPORTED_MESH_AXES[model_name]
  devices = np.array(jax.devices())
  return jax.sharding.Mesh(devices.reshape([devices.size if axis == "fsdp" else 1 for axis in axes]), axes)


def _single_device_mesh(model_name: str) -> jax.sharding.Mesh:
  """A 1-device mesh over `model_name`'s supported axes."""
  axes = m3_models.MODEL_SUPPORTED_MESH_AXES[model_name]
  return jax.sharding.Mesh(np.array(jax.devices()[:1]).reshape([1] * len(axes)), axes)


def _with(preset: ModelConfig, **overrides: Any) -> ModelConfig:
  """Re-validates a registered preset with `overrides` (e.g. one invalid value for a validator test)."""
  return type(preset).model_validate({**preset.model_dump(), **overrides})


class _StubDenseConfig(ModelConfig):
  """Minimal dense `ModelConfig` subclass for isolated registry tests."""

  model_type: str = "stub_dense"
  model_name: str = "stub-dense"
  vocab_size: int = 256
  hidden_size: int = 64
  num_hidden_layers: int = 2

  def to_pyconfig_dict(self) -> dict[str, Any]:
    return {"base_emb_dim": self.hidden_size, "vocab_size": self.vocab_size}


class _StubMoeConfig(ModelConfig):
  """Minimal MoE `ModelConfig` subclass for subclass-type checks."""

  model_type: str = "stub_moe"
  model_name: str = "stub-moe"
  vocab_size: int = 256
  hidden_size: int = 64
  num_hidden_layers: int = 2


class ModelConfigTest(parameterized.TestCase):
  """Tests `ModelConfig` invariants, registry parity, YAML parity, and live model wiring."""

  def test_empty_registry_error_and_default_pyconfig_dict(self):
    self.assertEqual(normalize_model_name("qwen3-0.6b-Instruct"), "qwen3-0.6b")
    with mock.patch.dict(MODEL_GARDEN_REGISTRY, {}, clear=True):
      with self.assertRaisesRegex(KeyError, r"\(none\)"):
        ModelConfig.from_model_name("missing-model")
      self.assertIsNone(get_pyconfig_model_dict("missing-model"))

    base = ModelConfig(model_type="base", vocab_size=32, hidden_size=16, num_hidden_layers=1)
    self.assertIsNone(base.to_pyconfig_dict())

  def test_registry_lookup_overrides_and_type_check(self):
    fake_registry = {
        "stub-dense": _StubDenseConfig,
        "stub-moe": _StubMoeConfig,
    }
    with mock.patch.dict(MODEL_GARDEN_REGISTRY, fake_registry, clear=True):
      cfg = ModelConfig.from_model_name("stub-dense")
      cfg_instruct = ModelConfig.from_model_name("stub-dense-Instruct")
      self.assertIsInstance(cfg, _StubDenseConfig)
      self.assertEqual(cfg, cfg_instruct)

      overridden = _StubDenseConfig.from_model_name("stub-dense", num_hidden_layers=4)
      self.assertEqual(overridden.num_hidden_layers, 4)

      self.assertEqual(get_pyconfig_model_dict("stub-dense"), {"base_emb_dim": 64, "vocab_size": 256})
      self.assertIsNone(get_pyconfig_model_dict("stub-moe"))

      with self.assertRaises(TypeError):
        _StubDenseConfig.from_model_name("stub-moe")
      with self.assertRaisesRegex(KeyError, "stub-dense, stub-moe"):
        ModelConfig.from_model_name("unknown-model")
      with self.assertRaises(ValidationError):
        ModelConfig.from_model_name("stub-dense", nonexistent_field=123)
      with self.assertRaises(ValidationError):
        ModelConfig.from_model_name("stub-dense", hidden_size="not-an-int")

  def test_zero_arg_classmethod_preset_supports_overrides(self):
    class _PresetConfig(ModelConfig):
      model_type: str = "preset"
      vocab_size: int = 8
      hidden_size: int = 8
      num_hidden_layers: int = 2

      @classmethod
      def tiny(cls) -> "_PresetConfig":
        return cls(model_name="tiny")

    with mock.patch.dict(MODEL_GARDEN_REGISTRY, {"tiny": _PresetConfig.tiny}, clear=True):
      cfg = ModelConfig.from_model_name("tiny", num_hidden_layers=4)
      self.assertIsInstance(cfg, _PresetConfig)
      self.assertEqual((cfg.model_name, cfg.num_hidden_layers), ("tiny", 4))
      self.assertEqual(cfg.mesh_divisibility_constraints(), {})

  def test_overrides_recompute_computed_fields_and_keep_preset_values(self):
    """Verifies that computed fields are recomputed on override, while preset-set values survive unrelated overrides."""

    class _DerivedConfig(ModelConfig):
      """Minimal `ModelConfig` subclass with a computed field for testing."""

      model_type: str = "derived"
      vocab_size: int = 8
      hidden_size: int = 64
      num_hidden_layers: int = 2
      num_attention_heads: int = 4

      @computed_field
      @property
      def head_dim(self) -> int:
        return self.hidden_size // self.num_attention_heads

      @classmethod
      def big(cls) -> "_DerivedConfig":
        return cls(model_name="derived-big", hidden_size=256)

    with mock.patch.dict(MODEL_GARDEN_REGISTRY, {"derived": _DerivedConfig.big}, clear=True):
      cfg = ModelConfig.from_model_name("derived", num_attention_heads=8)
      # Preset-set values survive an unrelated override; computed fields are recomputed, not rejected.
      self.assertEqual((cfg.model_name, cfg.hidden_size, cfg.head_dim), ("derived-big", 256, 32))
      self.assertEqual(ModelConfig.from_model_name("derived", hidden_size=128).head_dim, 32)

  def test_frozen_extra_forbid_and_positive_bounds(self):
    cfg = _StubDenseConfig()
    with self.assertRaises(ValidationError):
      cfg.hidden_size = 32  # type: ignore[misc]
    with self.assertRaises(ValidationError):
      ModelConfig(model_type="x", vocab_size=0, hidden_size=16, num_hidden_layers=1)
    with self.assertRaises(ValidationError):
      ModelConfig(model_type="x", vocab_size=16, hidden_size=16, num_hidden_layers=1, extra_key=1)

  def test_model_registry_comes_from_family_constructors(self):
    # `MODEL_REGISTRY` has one entry per preset, resolved from the family's `MODEL_CONSTRUCTOR`.
    expected = {
        "deepseek3-tiny": modeling_deepseek_v3.create_deepseek_v3_model,
        "glm5.3-flash": m3_models.create_glm5_3_flash_model,
        "granitemoe": m3_models.create_granitemoe_model,
        "llama3.1-8b": modeling_llama3.create_llama3_model,
        "qwen3-0.6b": modeling_qwen3.create_qwen3_model,
        "qwen3-30b-a3b": modeling_qwen3_moe.create_qwen3_moe_model,
        "qwen3-vl-2b": modeling_qwen3_vl.create_qwen3_vl_model,
        "qwen3.8-flash-next-mini": modeling_qwen3_8_flash_next.create_qwen3_8_flash_next_model,
    }
    for name, constructor in expected.items():
      with self.subTest(model=name):
        self.assertIs(m3_models.MODEL_REGISTRY[name], constructor)
    for model_cls in {type(factory()) for factory in MODEL_GARDEN_REGISTRY.values()}:
      with self.subTest(model_cls=model_cls.__name__):
        self.assertTrue(model_cls.MODEL_CONSTRUCTOR, f"{model_cls.__name__} sets no MODEL_CONSTRUCTOR")
    with self.assertRaisesRegex(ValueError, "must be '<module>:<function>'"):
      m3_models._resolve_constructor(_StubDenseConfig)  # pylint: disable=protected-access

  def test_capabilities_and_flops_registry_come_from_model_config(self):
    # Spot-check per-family capabilities (including `Qwen3VLConfig` overriding `Qwen3Config`) and FLOPs calculators.
    self.assertIn("qwen3-0.6b", m3_models.MODEL_EXPLICIT_SHARDING_SUPPORT)
    self.assertIn("llama3.1-8b", m3_models.MODEL_EXPLICIT_SHARDING_SUPPORT)
    self.assertNotIn("qwen3-vl-2b", m3_models.MODEL_EXPLICIT_SHARDING_SUPPORT)
    self.assertIn("qwen3-0.6b", m3_models.MODEL_VLLM_SERVING_SUPPORT)
    self.assertIn("qwen3-vl-2b", m3_models.MODEL_VLLM_SERVING_SUPPORT)
    self.assertNotIn("qwen3-30b-a3b", m3_models.MODEL_VLLM_SERVING_SUPPORT)
    self.assertIn("granitemoe", m3_models.MODEL_SHARDED_RAGGED_DOT_SUPPORT)
    self.assertNotIn("glm5.3-flash", m3_models.MODEL_SHARDED_RAGGED_DOT_SUPPORT)
    for name in ("deepseek3-tiny", "glm5.3-flash", "granitemoe", "qwen3-30b-a3b", "qwen3.8-flash-next"):
      self.assertIn(name, m3_models.MODEL_MOE_EXECUTOR_SUPPORT)
    for name in ("llama3.1-8b", "qwen3-0.6b", "qwen3-vl-2b"):
      self.assertNotIn(name, m3_models.MODEL_MOE_EXECUTOR_SUPPORT)

    expected_flops = {
        "glm5.3-flash": m3_models.calculate_glm5_3_flash_tflops_per_device,
        "granitemoe": m3_models.calculate_granitemoe_tflops_per_device,
        "qwen3-0.6b": qwen3_flops.calculate_qwen3_tflops_per_device,
        "qwen3-vl-2b": qwen3_vl_flops.calculate_qwen3_vl_tflops_per_device,
        "qwen3.8-flash-next": qwen3_8_flops.calculate_qwen3_8_flash_next_tflops_per_device,
    }
    for name, calc in expected_flops.items():
      with self.subTest(flops_model=name):
        self.assertIs(m3_models.MODEL_FLOPS_REGISTRY[name], calc)
    for name in ("deepseek3-tiny", "llama3.1-8b", "qwen3-30b-a3b"):
      self.assertNotIn(name, m3_models.MODEL_FLOPS_REGISTRY)

  def test_registry_matches_m3_model_registry(self):
    self.assertEqual(set(MODEL_GARDEN_REGISTRY), set(m3_models.MODEL_REGISTRY))

    expected_types: dict[str, type[ModelConfig]] = {
        "deepseek3-671b": DeepseekV3Config,
        "deepseek3-tiny": DeepseekV3Config,
        "glm5.3-flash": Glm5ModelConfig,
        "granite-3.0-1b-a400m": GraniteMoeModelConfig,
        "granitemoe": GraniteMoeModelConfig,
        "qwen3-0.6b": Qwen3Config,
        "qwen3-vl-2b": Qwen3VLConfig,
        "qwen3.8-flash-next": Qwen3_8FlashNextConfig,
        "qwen3.8-flash-next-mini": Qwen3_8FlashNextConfig,
        "qwen3-30b-a3b": Qwen3MoeConfig,
        "qwen3-30b-a3b-base": Qwen3MoeConfig,
        "qwen3-235b-a22b": Qwen3MoeConfig,
        "qwen3-480b-a35b": Qwen3MoeConfig,
        "llama3.1-8b": Llama3Config,
        "llama3.1-70b": Llama3Config,
        "llama3.1-405b": Llama3Config,
        "llama3.3-70b": Llama3Config,
        "qwen4-35b-a3b": Qwen3_8FlashNextConfig,
    }
    for name, expected_cls in expected_types.items():
      self.assertIs(type(ModelConfig.from_model_name(name)), expected_cls)

    # Alias resolves to identical default config.
    self.assertEqual(
        ModelConfig.from_model_name("granitemoe"),
        ModelConfig.from_model_name("granite-3.0-1b-a400m"),
    )
    # Qwen3-VL subclasses Qwen3, so the parent class accepts it but not the reverse.
    self.assertIsInstance(Qwen3Config.from_model_name("qwen3-vl-2b"), Qwen3VLConfig)
    with self.assertRaises(TypeError):
      Qwen3VLConfig.from_model_name("qwen3-0.6b")

  def test_to_pyconfig_dict_matches_model_yamls(self):
    cases = [
        ("deepseek3-671b", "deepseek3-671b.yml"),
        ("deepseek3-tiny", "deepseek3-tiny.yml"),
        ("qwen3-0.6b", "qwen3-0.6b.yml"),
        ("qwen3-vl-2b", "qwen3-vl-2b.yml"),
        ("qwen3-30b-a3b", "qwen3-30b-a3b.yml"),
        ("qwen3-30b-a3b-base", "qwen3-30b-a3b-base.yml"),
        ("qwen3-235b-a22b", "qwen3-235b-a22b.yml"),
        ("qwen3-480b-a35b", "qwen3-480b-a35b.yml"),
        ("llama3.1-8b", "llama3.1-8b.yml"),
        ("llama3.1-70b", "llama3.1-70b.yml"),
        ("llama3.1-405b", "llama3.1-405b.yml"),
        ("llama3.3-70b", "llama3.3-70b.yml"),
    ]
    with open(_MODEL_YAML_DIR.parent / "base.yml", encoding="utf-8") as f:
      base_yml = yaml.safe_load(f)
    for model_name, yaml_name in cases:
      with self.subTest(model=model_name, yaml=yaml_name):
        with open(_MODEL_YAML_DIR / yaml_name, encoding="utf-8") as f:
          expected = yaml.safe_load(f)
        actual = get_pyconfig_model_dict(model_name)
        assert actual is not None
        # Every YAML key matches; extra keys (overridable through the bridge) must equal the `base.yml` default,
        # except the MoE kernel booleans, which emit the family's `default_moe_kernel()` (these YAMLs leave
        # `base.yml`'s legacy Megablox default, which m3 does not run).
        self.assertEqual({k: actual.get(k) for k in expected}, expected)
        kernel_keys = {"sparse_matmul", "megablox", "use_tokamax_gmm", "use_gmm_v2"}
        for key in actual.keys() - expected.keys() - kernel_keys:
          default = base_yml[key] if key in base_yml else MaxTextConfig.model_fields[key].default
          self.assertEqual(actual[key], default, f"{model_name}.{key} differs from the base.yml default")

  def test_moe_family_hooks(self):
    cases = {
        "deepseek3-tiny": ("gmm_v2", 16),
        "qwen3-30b-a3b": ("gmm_v2", 128),
        "glm5.3-flash": ("gmm_v2", 288),
        "granite-3.0-1b-a400m": ("ragged_dot", 32),
        "qwen3.8-flash-next": ("gmm_v2", 512),
        "qwen3-0.6b": (None, 0),
        "llama3.1-8b": (None, 0),
    }
    for model_name, (kernel, num_experts) in cases.items():
      with self.subTest(model=model_name):
        cfg = ModelConfig.from_model_name(model_name)
        self.assertEqual(cfg.default_moe_kernel(), kernel)
        self.assertEqual(cfg.num_routed_experts(), num_experts)
    # YAML-free families get the kernel booleans from `default_moe_kernel()` instead of `PYCONFIG_CONSTANTS`.
    glm = get_pyconfig_model_dict("glm5.3-flash")
    self.assertEqual((glm["megablox"], glm["use_tokamax_gmm"], glm["use_gmm_v2"]), (False, True, True))
    granite = get_pyconfig_model_dict("granite-3.0-1b-a400m")
    self.assertEqual((granite["megablox"], granite["use_tokamax_gmm"], granite["use_gmm_v2"]), (False, False, False))
    for cls in (Glm5ModelConfig, GraniteMoeModelConfig, Qwen3_8FlashNextConfig):
      self.assertEmpty({"megablox", "use_tokamax_gmm", "use_gmm_v2"} & set(cls.PYCONFIG_CONSTANTS), cls.__name__)

  def test_qwen3_8_mini_preset_is_a_one_cycle_twin(self):
    full = ModelConfig.from_model_name("qwen3.8-flash-next").model_dump()
    mini_cfg = ModelConfig.from_model_name("qwen3.8-flash-next-mini")
    mini = mini_cfg.model_dump()
    # One GDN/QSA cycle; only sizes (and the in-vocabulary EOS id) differ from the full model.
    self.assertEqual(mini_cfg.num_hidden_layers, mini_cfg.full_attention_interval)
    self.assertEqual(
        {k for k in full if full[k] != mini[k]},
        {
            "model_name",
            "vocab_size",
            "hidden_size",
            "num_hidden_layers",
            "num_attention_heads",
            "head_dim",
            "hc_lowrank",
            "shared_expert_intermediate_size",
            "moe_intermediate_size",
            "n_routed_experts",
            "num_experts_per_tok",
            "linear_key_head_dim",
            "linear_value_head_dim",
            "linear_num_key_heads",
            "linear_num_value_heads",
            "gdn_chunk_size",
            "mrope_section",
            "indexer_n_heads",
            "indexer_head_dim",
            "indexer_budget",
            "ple_embed_dim",
            "heads_per_ngram",
            "ngram_vocab_size_base",
            "make_ngram_vocab_size_divisible_by",
            "split_ngram_parts",
            "eos_token_id",
        },
    )

  def test_glm5_hf_json_parity(self):
    full_cfg = Glm5ModelConfig.glm5_3_flash()
    self.assertEqual(full_cfg.qk_head_dim, full_cfg.qk_nope_head_dim)

    hf_json_path = _REPO_ROOT / "tests" / "unit" / "m3" / "testdata" / "glm5_3_flash_config.json"
    hf_text_cfg = json.loads(hf_json_path.read_text(encoding="utf-8"))["text_config"]
    from_hf_layers = Glm5ModelConfig(**{**full_cfg.model_dump(), "layer_types": tuple(hf_text_cfg["layer_types"])})
    self.assertEqual(from_hf_layers.resolved_layer_types, full_cfg.resolved_layer_types)
    self.assertEqual(full_cfg.resolved_indexer_types, tuple(hf_text_cfg["indexer_types"]))

    # Raw schedule inputs stay unset (no post-validation mutation), so dump round trips can change the depth.
    self.assertIsNone(full_cfg.layer_types)
    resized = Glm5ModelConfig(**{**full_cfg.model_dump(), "num_hidden_layers": 8})
    self.assertEqual(len(resized.resolved_layer_types), 8)
    self.assertEqual(len(resized.resolved_indexer_types), 8)

  def test_granitemoe_dataclass_and_from_config_parity(self):
    full_cfg = GraniteMoeModelConfig.granite_3_0_1b_a400m()
    self.assertEqual(full_cfg.to_granitemoe_config(), GraniteMoeConfig(dtype="bfloat16"))

    self.assertEqual(GraniteMoeConfig.from_config(full_cfg), full_cfg.to_granitemoe_config())

  def test_converters_take_runtime_settings_from_training_config(self):
    granite = GraniteMoeModelConfig.granite_3_0_1b_a400m()
    train_cfg = TrainingConfig(
        num_vocab_tiling=4,
        matmul_precision="highest",
        transforms=TransformConfig(scan_layers=False, remat_policy="none"),
    )
    granite_dc = granite.to_granitemoe_config(train_cfg)
    self.assertEqual(
        (granite_dc.scan_layers, granite_dc.remat_policy, granite_dc.matmul_precision), (False, "none", "highest")
    )

    # Without a TrainingConfig, GraniteMoeConfig keeps its own runtime defaults.
    self.assertEqual(granite.to_granitemoe_config().remat_policy, GraniteMoeConfig.remat_policy)

    # Remat policies GraniteMoE does not implement fail fast at conversion time.
    minimal = TrainingConfig(transforms=TransformConfig(remat_policy="minimal"))
    self.assertEqual(granite.to_granitemoe_config(minimal).remat_policy, "minimal")
    with self.assertRaisesRegex(ValueError, "GraniteMoE supports remat_policy"):
      granite.to_granitemoe_config(TrainingConfig(transforms=TransformConfig(remat_policy="save_qkv_proj")))

  def test_supported_mesh_axes_match_model_registry(self):
    # Every m3 model has mesh axes; preset models take `supported_mesh_axes()` in `MESH_AXIS_NAMES` order.
    self.assertEqual(set(m3_models.MODEL_SUPPORTED_MESH_AXES), set(m3_models.MODEL_REGISTRY))
    for name in MODEL_GARDEN_REGISTRY:
      with self.subTest(model=name):
        axes = m3_models.MODEL_SUPPORTED_MESH_AXES[name]
        self.assertEqual(frozenset(axes), ModelConfig.from_model_name(name).supported_mesh_axes())
        self.assertEqual(axes, m3_sharding.ordered_mesh_axes(axes))
    # Per-family mesh axes.
    self.assertEqual(m3_models.MODEL_SUPPORTED_MESH_AXES["qwen3-0.6b"], m3_sharding.MESH_AXIS_NAMES)
    for name in ("llama3.1-8b", "qwen3.8-flash-next", "qwen3.8-flash-next-mini"):
      self.assertEqual(m3_models.MODEL_SUPPORTED_MESH_AXES[name], m3_sharding.DEFAULT_SHARDING_AXES)
    for name in ("glm5.3-flash", "granitemoe", "qwen3-30b-a3b", "qwen3-vl-2b", "deepseek3-tiny"):
      self.assertEqual(m3_models.MODEL_SUPPORTED_MESH_AXES[name], ("data", "fsdp", "tensor", "expert"))
    with self.assertRaisesRegex(ValueError, "Unknown m3 mesh axes"):
      m3_sharding.ordered_mesh_axes({"data", "model"})

  def test_qwen3_and_qwen3_vl_validators(self):
    with self.assertRaisesRegex(ValidationError, "divisible"):
      _with(Qwen3Config.qwen3_0_6b(), num_attention_heads=5, num_key_value_heads=2)
    with self.assertRaisesRegex(ValidationError, "even for RoPE"):
      _with(Qwen3Config.qwen3_0_6b(), head_dim=15)
    with self.assertRaises(ValidationError):
      _with(Qwen3Config.qwen3_0_6b(), final_logits_soft_cap=0.0)

    with self.assertRaisesRegex(ValidationError, "mrope_section"):
      _with(Qwen3VLConfig.qwen3_vl_2b(), mrope_section=(4, 4, 4))
    with self.assertRaisesRegex(ValidationError, "mrope_section"):
      _with(Qwen3VLConfig.qwen3_vl_2b(), mrope_section=(-1, 5, 4))
    with self.assertRaisesRegex(ValidationError, "vision_hidden_size"):
      _with(Qwen3VLConfig.qwen3_vl_2b(), vision_hidden_size=30, vision_num_heads=4)
    with self.assertRaisesRegex(ValidationError, "perfect square"):
      _with(Qwen3VLConfig.qwen3_vl_2b(), vision_num_position_embeddings=15)
    with self.assertRaisesRegex(ValidationError, "deepstack_visual_indexes"):
      _with(Qwen3VLConfig.qwen3_vl_2b(), deepstack_visual_indexes=(0, 24))
    with self.assertRaisesRegex(ValidationError, "vision_out_hidden_size"):
      _with(Qwen3VLConfig.qwen3_vl_2b(), vision_out_hidden_size=32)

  def test_qwen3_moe_validators(self):
    with self.assertRaisesRegex(ValidationError, "divisible"):
      _with(Qwen3MoeConfig.qwen3_30b_a3b(), num_attention_heads=30, num_key_value_heads=4)
    with self.assertRaisesRegex(ValidationError, "even for RoPE"):
      _with(Qwen3MoeConfig.qwen3_30b_a3b(), head_dim=127)
    with self.assertRaisesRegex(ValidationError, "num_experts_per_tok"):
      _with(Qwen3MoeConfig.qwen3_30b_a3b(), num_experts=4, num_experts_per_tok=8)

  def test_llama3_validators(self):
    with self.assertRaisesRegex(ValidationError, "divisible"):
      _with(Llama3Config.llama3_1_8b(), num_attention_heads=30, num_key_value_heads=8)
    with self.assertRaisesRegex(ValidationError, "even for RoPE"):
      _with(Llama3Config.llama3_1_8b(), head_dim=127)
    with self.assertRaisesRegex(ValidationError, "rope_scaling"):
      _with(Llama3Config.llama3_1_8b(), rope_scaling="yarn")

  def test_deepseek_v3_validators(self):
    tiny = DeepseekV3Config.deepseek3_tiny()
    with self.assertRaisesRegex(ValidationError, "for MLA"):
      _with(tiny, num_key_value_heads=2)
    with self.assertRaisesRegex(ValidationError, "even for RoPE"):
      _with(tiny, qk_rope_head_dim=63)
    with self.assertRaisesRegex(ValidationError, "first_k_dense_replace"):
      _with(tiny, num_hidden_layers=2)
    with self.assertRaisesRegex(ValidationError, "num_experts_per_tok"):
      _with(tiny, n_routed_experts=4)
    with self.assertRaisesRegex(ValidationError, "both n_group and topk_group"):
      _with(tiny, n_group=4)
    with self.assertRaisesRegex(ValidationError, "divisible by n_group"):
      _with(tiny, n_group=3, topk_group=1)
    with self.assertRaisesRegex(ValidationError, "must not exceed n_group"):
      _with(tiny, n_group=4, topk_group=5)
    # Group-limited routing round-trips through `pyconfig` keys; "off" is None here and -1 in `base.yml`.
    grouped = _with(tiny, n_group=4, topk_group=2).to_pyconfig_dict()
    self.assertEqual((grouped["n_routing_groups"], grouped["topk_routing_group"]), (4, 2))
    self.assertEqual(tiny.to_pyconfig_dict()["n_routing_groups"], -1)

  def test_glm5_granitemoe_and_qwen3_8_validators(self):
    with self.assertRaisesRegex(ValidationError, "layer_types"):
      _with(Glm5ModelConfig.glm5_3_flash(), layer_types=("linear_attention",))
    with self.assertRaisesRegex(ValidationError, "layer_types"):
      _with(Glm5ModelConfig.glm5_3_flash(), num_hidden_layers=1, layer_types=("bad_type",))
    with self.assertRaisesRegex(ValidationError, "indexer_types"):
      _with(Glm5ModelConfig.glm5_3_flash(), indexer_types=("full",))
    with self.assertRaisesRegex(ValidationError, "indexer_types"):
      _with(Glm5ModelConfig.glm5_3_flash(), num_hidden_layers=1, indexer_types=("sparse",))
    with self.assertRaisesRegex(ValidationError, "qk_rope_head_dim"):
      _with(Glm5ModelConfig.glm5_3_flash(), qk_rope_head_dim=64)
    with self.assertRaisesRegex(ValidationError, "num_key_value_heads"):
      _with(Glm5ModelConfig.glm5_3_flash(), num_attention_heads=8, num_key_value_heads=4)
    with self.assertRaisesRegex(ValidationError, "linear_num_key_heads"):
      _with(Glm5ModelConfig.glm5_3_flash(), linear_num_key_heads=4, linear_num_value_heads=8)
    with self.assertRaisesRegex(ValidationError, "linear_key_head_dim"):
      _with(Glm5ModelConfig.glm5_3_flash(), linear_key_head_dim=64, linear_value_head_dim=128)
    with self.assertRaisesRegex(ValidationError, "index_kpool"):
      _with(Glm5ModelConfig.glm5_3_flash(), index_topk=10, index_kpool=4)
    with self.assertRaisesRegex(ValidationError, "linear_lower_bound"):
      _with(Glm5ModelConfig.glm5_3_flash(), kda_implementation="mosaic", linear_lower_bound=None)
    with self.assertRaisesRegex(ValidationError, "num_experts_per_tok"):
      _with(Glm5ModelConfig.glm5_3_flash(), n_routed_experts=4, num_experts_per_tok=8)
    with self.assertRaisesRegex(ValidationError, "tie_word_embeddings"):
      _with(Glm5ModelConfig.glm5_3_flash(), tie_word_embeddings=True)
    with self.assertRaisesRegex(ValidationError, "first_k_dense_replace"):
      _with(Glm5ModelConfig.glm5_3_flash(), first_k_dense_replace=46)  # 45 layers
    with self.assertRaisesRegex(ValidationError, "first_k_dense_replace"):
      _with(Glm5ModelConfig.glm5_3_flash(), first_k_dense_replace=0)

    with self.assertRaisesRegex(ValidationError, "hidden_size"):
      _with(GraniteMoeModelConfig.granite_3_0_1b_a400m(), hidden_size=62, num_attention_heads=4)
    with self.assertRaisesRegex(ValidationError, "head_dim"):
      _with(GraniteMoeModelConfig.granite_3_0_1b_a400m(), hidden_size=12, num_attention_heads=4)
    with self.assertRaisesRegex(ValidationError, "num_key_value_heads"):
      _with(GraniteMoeModelConfig.granite_3_0_1b_a400m(), hidden_size=48, num_attention_heads=6, num_key_value_heads=4)
    with self.assertRaisesRegex(ValidationError, "num_experts_per_tok"):
      _with(GraniteMoeModelConfig.granite_3_0_1b_a400m(), num_local_experts=4, num_experts_per_tok=5)
    with self.assertRaisesRegex(ValidationError, "logits_scaling"):
      _with(GraniteMoeModelConfig.granite_3_0_1b_a400m(), logits_scaling=0.0)

    with self.assertRaisesRegex(ValidationError, "num_key_value_heads"):
      _with(Qwen3_8FlashNextConfig.qwen3_8_flash_next(), num_attention_heads=5, num_key_value_heads=2)
    with self.assertRaisesRegex(ValidationError, "full_attention_interval"):
      _with(Qwen3_8FlashNextConfig.qwen3_8_flash_next(), num_hidden_layers=5, full_attention_interval=4)
    with self.assertRaisesRegex(ValidationError, "even integer"):
      _with(Qwen3_8FlashNextConfig.qwen3_8_flash_next(), head_dim=64, partial_rotary_factor=0.3)
    with self.assertRaisesRegex(ValidationError, "mrope_section"):
      _with(Qwen3_8FlashNextConfig.qwen3_8_flash_next(), mrope_section=(4, 4, 4))
    with self.assertRaisesRegex(ValidationError, "mrope_section"):
      _with(Qwen3_8FlashNextConfig.qwen3_8_flash_next(), mrope_section=(-1, 2, 3))
    with self.assertRaisesRegex(ValidationError, "num_experts_per_tok"):
      _with(Qwen3_8FlashNextConfig.qwen3_8_flash_next(), n_routed_experts=4, num_experts_per_tok=6)
    with self.assertRaisesRegex(ValidationError, "linear_num_value_heads"):
      _with(Qwen3_8FlashNextConfig.qwen3_8_flash_next(), linear_num_key_heads=4, linear_num_value_heads=6)
    with self.assertRaisesRegex(ValidationError, "indexer_kv_heads"):
      _with(Qwen3_8FlashNextConfig.qwen3_8_flash_next(), indexer_n_heads=3, indexer_kv_heads=2)
    with self.assertRaisesRegex(ValidationError, "ple_layer_id"):
      _with(Qwen3_8FlashNextConfig.qwen3_8_flash_next(), ple_layer_id=48)
    with self.assertRaisesRegex(ValidationError, "eos_token_id"):
      _with(Qwen3_8FlashNextConfig.qwen3_8_flash_next(), vocab_size=256, eos_token_id=256)
    # Only PLE uses `eos_token_id`, so a smaller vocab with PLE off does not need a new one.
    _with(Qwen3_8FlashNextConfig.qwen3_8_flash_next(), vocab_size=256, use_ple_layer=False)

    qwen4_cfg = Qwen3_8FlashNextConfig.from_model_name("qwen4-35b-a3b")
    self.assertEqual(
        (
            qwen4_cfg.model_type,
            qwen4_cfg.hidden_size,
            qwen4_cfg.num_hidden_layers,
            qwen4_cfg.num_attention_heads,
            qwen4_cfg.n_routed_experts,
            qwen4_cfg.num_experts_per_tok,
            qwen4_cfg.linear_num_value_heads,
            qwen4_cfg.hc_lowrank,
            qwen4_cfg.ngram_vocab_size_base,
            qwen4_cfg.make_ngram_vocab_size_divisible_by,
            qwen4_cfg.num_nextn_predict_layers,
        ),
        ("qwen4_moe_text", 2048, 40, 16, 256, 8, 32, 256, 10_000_000, 512, 0),
    )

  def test_cross_config_validation_with_model_configs(self):
    train_cfg = TrainingConfig(
        per_device_batch_size=1.0, max_target_length=16, num_vocab_tiling=4, data={"packing": False}
    )
    for model_cfg in (
        Qwen3Config.qwen3_0_6b(),
        Qwen3VLConfig.qwen3_vl_2b(),
        Glm5ModelConfig.glm5_3_flash(),
        GraniteMoeModelConfig.granite_3_0_1b_a400m(),
        Qwen3_8FlashNextConfig.qwen3_8_flash_next(),
        Qwen3_8FlashNextConfig.qwen4_35b_a3b(),
    ):
      validate_training_config(model_cfg, train_cfg, mesh_shape={"data": 1, "fsdp": 1, "tensor": 2, "expert": 2})

    with self.assertRaisesRegex(ValueError, "sequence packing"):
      validate_training_config(Glm5ModelConfig.glm5_3_flash(), TrainingConfig(data={"packing": True}))
    for model_cfg in (
        Glm5ModelConfig.glm5_3_flash(),
        DeepseekV3Config.deepseek3_tiny(),
        Qwen3MoeConfig.qwen3_30b_a3b(),
        Qwen3_8FlashNextConfig.qwen3_8_flash_next(),
    ):
      with self.subTest(model=model_cfg.model_name):
        with self.assertRaisesRegex(ValueError, "routed_bias_update_rate"):
          validate_training_config(model_cfg, TrainingConfig(data={"packing": False}, routed_bias_update_rate=0.01))

    with self.assertRaisesRegex(ValueError, "num_key_value_heads"):
      validate_training_config(Qwen3Config.qwen3_0_6b(), train_cfg, mesh_shape={"tensor": 16})  # 8 KV heads
    with self.assertRaisesRegex(ValueError, "num_local_experts"):
      validate_training_config(GraniteMoeModelConfig.granite_3_0_1b_a400m(), train_cfg, mesh_shape={"expert": 3})
    with self.assertRaisesRegex(ValueError, "n_routed_experts"):
      validate_training_config(Glm5ModelConfig.glm5_3_flash(), train_cfg, mesh_shape={"expert": 5})  # 288 experts
    with self.assertRaisesRegex(ValueError, "linear_num_key_heads"):  # KDA `A_log` is sharded over `tensor`.
      validate_training_config(
          _with(Glm5ModelConfig.glm5_3_flash(), linear_num_key_heads=32, linear_num_value_heads=32),
          train_cfg,
          mesh_shape={"tensor": 64},
      )
    with self.assertRaisesRegex(ValueError, "n_routed_experts"):
      validate_training_config(Qwen3_8FlashNextConfig.qwen3_8_flash_next(), train_cfg, mesh_shape={"expert": 3})

  def test_from_config_reads_pyconfig_through_pyconfig_keys(self):
    for value, expected in (
        (DType.BFLOAT16, DType.BFLOAT16),
        ("float32", DType.FLOAT32),
        (np.dtype("float32"), DType.FLOAT32),
        (jnp.dtype("bfloat16"), DType.BFLOAT16),
        (jnp.float32, DType.FLOAT32),
        (np.float32, DType.FLOAT32),
    ):
      with self.subTest(value=value):
        self.assertEqual(coerce_dtype(value), expected)

    # A `MaxTextConfig` for a registered model converts back to its preset.
    common = ["", str(_REPO_ROOT / "src" / "maxtext" / "configs" / "base.yml"), "skip_jax_distributed_system=true"]
    for model_name, extra in (
        ("glm5.3-flash", ()),
        ("llama3.1-8b", ()),
        ("llama3.3-70b", ()),
        ("qwen3-0.6b", ()),
        ("qwen3-vl-2b", ("scan_layers=false",)),
        ("qwen3.8-flash-next", ()),
        ("qwen4-35b-a3b", ()),
    ):
      with self.subTest(model=model_name):
        preset = ModelConfig.from_model_name(model_name)
        py_cfg = pyconfig.initialize([*common, f"model_name={model_name}", *extra])
        self.assertEqual(type(preset).from_config(py_cfg), preset)

    # Another family's config is refused rather than read as a pyconfig with every key missing.
    with self.assertRaisesRegex(TypeError, "GraniteMoeModelConfig"):
      Qwen3Config.from_config(GraniteMoeModelConfig.granite_3_0_1b_a400m())

    # A config of the class (or a subclass) is returned as is, or re-validated with overrides.
    qvl = m3_test_utils.tiny_model_config("qwen3-vl-2b")
    self.assertIs(Qwen3VLConfig.from_config(qvl), qvl)
    self.assertIs(Qwen3Config.from_config(qvl), qvl)
    qvl_fp32 = Qwen3Config.from_config(qvl, compute_dtype="float32")
    self.assertIsInstance(qvl_fp32, Qwen3VLConfig)
    self.assertEqual(qvl_fp32.compute_dtype, DType.FLOAT32)

    # `from_config(..., **overrides)` omits `@computed_field`s on round-trip so `extra="forbid"` accepts them.
    class _ComputedCfg(ModelConfig):

      @computed_field
      @property
      def double_hidden(self) -> int:
        return self.hidden_size * 2

    comp = _ComputedCfg(model_type="stub", vocab_size=16, hidden_size=8, num_hidden_layers=1)
    comp_wide = _ComputedCfg.from_config(comp, hidden_size=12)
    self.assertEqual(comp_wide.double_hidden, 24)

    # `Llama3Config.from_config` honors `**overrides` on both `Llama3Config` instances and legacy `pyconfig`s.
    llama = Llama3Config.llama3_1_8b()
    self.assertEqual(Llama3Config.from_config(llama, compute_dtype="float32").compute_dtype, DType.FLOAT32)
    self.assertEqual(Llama3Config.from_config(llama, rope_scaling="default").rope_scaling, "default")
    llama_stub = types.SimpleNamespace(
        model_name="llama3.1-8b",
        base_emb_dim=64,
        base_mlp_dim=128,
        base_num_decoder_layers=2,
        base_num_query_heads=4,
        base_num_kv_heads=2,
        rope_type="default",
    )
    self.assertEqual(Llama3Config.from_config(llama_stub).rope_scaling, "llama3.1")
    self.assertEqual(Llama3Config.from_config(llama_stub, rope_scaling="default").rope_scaling, "default")
    llama_py = pyconfig.initialize([*common, "model_name=llama3.1-8b"])
    self.assertEqual(Llama3Config.from_config(llama_py, rope_scaling="default").rope_scaling, "default")

    # `DeepseekV3Config.from_config` clamps `first_num_dense_layers` on shrunk legacy pyconfigs (explicit or default).
    ds_req = {"base_moe_mlp_dim": 64, "num_experts": 8}
    shrunk_explicit = DeepseekV3Config.from_config(
        types.SimpleNamespace(num_decoder_layers=2, first_num_dense_layers=3, **ds_req)
    )
    self.assertEqual((shrunk_explicit.num_hidden_layers, shrunk_explicit.first_k_dense_replace), (2, 2))
    shrunk_default = DeepseekV3Config.from_config(types.SimpleNamespace(base_num_decoder_layers=2, **ds_req))
    self.assertEqual((shrunk_default.num_hidden_layers, shrunk_default.first_k_dense_replace), (2, 2))

  def test_every_model_family_has_a_tiny_config(self):
    covered = {type(ModelConfig.from_model_name(name)) for name in m3_test_utils.TINY_MODEL_NAMES}
    registered = {type(factory()) for factory in MODEL_GARDEN_REGISTRY.values()}
    self.assertEqual(covered, registered)

  @parameterized.named_parameters(
      {"testcase_name": name.replace("-", "_").replace(".", "_"), "model_name": name}
      for name in m3_test_utils.TINY_MODEL_NAMES
  )
  def test_create_model_from_model_config(self, model_name):
    # Distinct compute and param dtypes, so a dropped or swapped dtype shows up.
    cfg = m3_test_utils.tiny_model_config(model_name, compute_dtype=DType.FLOAT32, param_dtype=DType.BFLOAT16)
    mesh = _fsdp_mesh(model_name)
    model = m3_models.create_model(cfg, mesh, rngs=nnx.Rngs(0))
    if model_name == "granite-3.0-1b-a400m":
      # GraniteMoE still converts to its legacy-named config, so check that the dtypes made it through.
      self.assertEqual((str(model.config.dtype), str(model.config.weight_dtype)), ("float32", "bfloat16"))
    else:
      self.assertEqual(model.config, cfg)
      # Check that `compute_dtype` (float32) and `param_dtype` (bfloat16) reached embeddings,
      # every `nnx.Linear`/`nnx.Einsum` projection, and routed expert parameters.
      embed = getattr(model, "embed_tokens", None) or next(
          node for _, node in nnx.iter_graph(model) if isinstance(node, nnx.Embed)
      )
      self.assertEqual((embed.dtype, embed.embedding[...].dtype), (jnp.float32, jnp.bfloat16))
      projections = [node for _, node in nnx.iter_graph(model) if isinstance(node, (nnx.Linear, nnx.Einsum))]
      self.assertNotEmpty(projections)
      self.assertEqual(
          {None if proj.dtype is None else jnp.dtype(proj.dtype) for proj in projections},
          {jnp.dtype(jnp.float32)},
      )
      self.assertEqual({proj.kernel[...].dtype for proj in projections}, {jnp.dtype(jnp.bfloat16)})
      if cfg.uses_moe_executor():
        moe_nodes = [
            node for _, node in nnx.iter_graph(model) if isinstance(getattr(node, "executor", None), m3_moe.MoEExecutor)
        ]
        self.assertNotEmpty(moe_nodes)
        routed_params = [
            param
            for node in moe_nodes
            for attr in ("wi_0", "wi_1", "wo", "gate_up_proj", "down_proj")
            if isinstance(param := getattr(node, attr, None), nnx.Param)
        ]
        self.assertNotEmpty(routed_params)
        self.assertEqual({param[...].dtype for param in routed_params}, {jnp.dtype(jnp.bfloat16)})
        moe_dtypes = [node.dtype for node in moe_nodes if hasattr(node, "dtype")]
        if moe_dtypes:
          self.assertEqual(
              {None if dt is None else jnp.dtype(dt) for dt in moe_dtypes},
              {jnp.dtype(jnp.float32)},
          )
    if model_name == "glm5.3-flash":
      # `Glm5Model` itself (not only `create_model`) accepts a `Glm5ModelConfig`.
      with jax.set_mesh(mesh):
        direct = Glm5Model(cfg, rngs=nnx.Rngs(0), place_on_devices=False)
        # `create_glm5_3_flash_model` accepts all `REMAT_POLICIES` via `train_cfg` and leaves `remat_policy` unset.
        minimal_train = TrainingConfig(transforms=TransformConfig(remat_policy="minimal"), data={"packing": False})
        minimal_m = m3_models.create_glm5_3_flash_model(cfg, mesh, rngs=nnx.Rngs(0), train_cfg=minimal_train)
      self.assertEqual(direct.config, cfg)
      self.assertIsNone(minimal_m.remat_policy)

    batch = max(2, jax.device_count())
    tokens = jnp.ones((batch, 8), dtype=jnp.int32)
    positions = jnp.broadcast_to(jnp.arange(8)[None, :], (batch, 8))
    with jax.set_mesh(mesh):

      def _logits(m, t, p):
        out = m(t, p)
        return out.logits if hasattr(out, "logits") else out

      self.assertEqual(nnx.jit(_logits)(model, tokens, positions).shape, (batch, 8, cfg.vocab_size))
      if model_name == "qwen3.8-flash-next":
        # Exercise the `Qwen3_8FlashNextConfig` loss adapter (`router_aux_loss_coef` / `n_routed_experts`).
        _, aux = nnx.jit(
            lambda m, t: m3_models.qwen3_8_engine_loss_fn(m, cfg, {"inputs": t, "targets": t}, is_train=True)
        )(model, tokens)
        self.assertTrue(bool(jnp.isfinite(aux["total_loss"])))
        self.assertTrue(bool(jnp.isfinite(aux["router_loss"])))

    if model_name == "qwen3-vl-2b":
      # `freeze_vision_encoder_params` is a training setting passed to the constructor, True unless overridden.
      self.assertTrue(model.vision_encoder.freeze_vision_encoder_params)
      unfrozen = m3_models.create_model(cfg, _fsdp_mesh(model_name), rngs=nnx.Rngs(0), freeze_vision_encoder_params=False)
      self.assertFalse(unfrozen.vision_encoder.freeze_vision_encoder_params)
      # DeepStack needs the decoder layers unscanned, so the scan transform refuses Qwen3-VL.
      with self.assertRaisesRegex(ValueError, "does not support layer scanning"):
        m3_scan.maybe_apply_scan(model, types.SimpleNamespace(scan_layers=True, param_scan_axis=1))
      imgs = jnp.zeros((1, 3, 2, 32, 32), dtype=jnp.float32)
      grid_thw = np.array([[1, 2, 2]], dtype=np.int32)  # Static: it sets the patch grid shapes.
      vis_out, deep_feats = nnx.jit(lambda m, x: m.vision_encoder(x, video_grid_thw=grid_thw))(model, imgs)
      self.assertEqual(vis_out.shape, (1, 1, cfg.vision_out_hidden_size))
      self.assertLen(deep_feats, len(cfg.deepstack_visual_indexes))

  def test_create_model_passes_moe_settings(self):
    def executor_nodes(model) -> list[Any]:
      return [
          node for _, node in nnx.iter_graph(model) if isinstance(getattr(node, "executor", None), m3_moe.MoEExecutor)
      ]

    def build(model_name, **kwargs):
      axes = m3_models.MODEL_SUPPORTED_MESH_AXES[model_name]
      mesh = jax.sharding.Mesh(np.array(jax.devices()[:1]).reshape([1] * len(axes)), axes)
      cfg = m3_test_utils.tiny_config(model_name)
      return nnx.eval_shape(lambda: m3_models.create_model(cfg, mesh, rngs=nnx.Rngs(0), **kwargs))

    for model_name in (
        "deepseek3-tiny",
        "qwen3-30b-a3b",
        "granite-3.0-1b-a400m",
        "glm5.3-flash",
        "qwen3.8-flash-next-mini",
    ):
      default = ModelConfig.from_model_name(model_name).default_moe_kernel()
      with self.subTest(model=model_name):
        # The typed settings win over the legacy MoE settings on the pyconfig (`ragged_dot` for the tiny presets).
        dense_nodes = executor_nodes(build(model_name, moe=MoEConfig(kernel="dense")))
        self.assertEqual({n.executor.kind for n in dense_nodes}, {"dense"})
        for n in dense_nodes:
          if hasattr(n, "sparse_matmul"):
            self.assertFalse(n.sparse_matmul)
        # A None kernel resolves to the family default while forwarding non-kernel settings.
        default_nodes = executor_nodes(build(model_name, moe=MoEConfig(capacity_factor=1.5)))
        self.assertEqual({(n.executor.kind, n.executor.capacity_factor) for n in default_nodes}, {(default, 1.5)})
    # Dense families take only the default (empty) MoE settings; invalid resolved combos fail closed.
    build("qwen3-0.6b", moe=MoEConfig())
    with self.assertRaisesRegex(ValueError, "no routed experts"):
      build("qwen3-0.6b", moe=MoEConfig(kernel="gmm_v2"))
    with self.assertRaisesRegex(ValueError, "use_ragged_sort"):
      build("granite-3.0-1b-a400m", moe=MoEConfig(use_ragged_sort=True))
    # Direct model construction with `moe=MoEConfig()` resolves the family default without going through `create_model`.
    direct_mesh = _fsdp_mesh("qwen3-30b-a3b")
    with jax.set_mesh(direct_mesh):
      direct_qwen_moe = nnx.eval_shape(
          lambda: m3_models.MODEL_REGISTRY["qwen3-30b-a3b"](
              m3_test_utils.tiny_config("qwen3-30b-a3b"),
              direct_mesh,
              rngs=nnx.Rngs(0),
              moe=MoEConfig(),
          )
      )
    self.assertEqual({n.executor.kind for n in executor_nodes(direct_qwen_moe)}, {"gmm_v2"})
    # `GraniteMoeConfig` defaults to `ragged_dot`, matching `GraniteMoeModelConfig.default_moe_kernel()`.
    gm_cfg = GraniteMoeConfig()
    self.assertEqual((gm_cfg.megablox, gm_cfg.use_tokamax_gmm, gm_cfg.use_gmm_v2), (False, False, False))
    # `Glm5Model.from_maxtext_config` / `create_glm5_3_flash_model` preserve `train_cfg` runtime fields.
    glm_tiny = m3_test_utils.tiny_model_config("glm5.3-flash")
    glm_train = TrainingConfig(
        num_vocab_tiling=2,
        transforms=TransformConfig(scan_layers=False, remat_policy="full"),
        data={"packing": False},
    )
    glm_axes = m3_models.MODEL_SUPPORTED_MESH_AXES["glm5.3-flash"]
    glm_mesh = jax.sharding.Mesh(np.array(jax.devices()[:1]).reshape([1] * len(glm_axes)), glm_axes)
    glm_model = nnx.eval_shape(
        lambda: m3_models.create_model(glm_tiny, glm_mesh, rngs=nnx.Rngs(0), train_cfg=glm_train, moe=glm_train.moe)
    )
    self.assertEqual(glm_model.config, glm_tiny)
    self.assertFalse(glm_model.scan_layers)
    self.assertEqual(glm_model.num_vocab_tiling, 2)
    with self.assertRaisesRegex(ValueError, "packing"):
      nnx.eval_shape(
          lambda: m3_models.create_model(
              glm_tiny,
              glm_mesh,
              rngs=nnx.Rngs(0),
              train_cfg=TrainingConfig(data={"packing": True}),
              moe=glm_train.moe,
          )
      )
    with self.assertRaisesRegex(ValueError, "routed_bias_update_rate"):
      nnx.eval_shape(
          lambda: m3_models.create_model(
              glm_tiny,
              glm_mesh,
              rngs=nnx.Rngs(0),
              train_cfg=TrainingConfig(routed_bias_update_rate=0.005, data={"packing": False}),
              moe=glm_train.moe,
          )
      )

  def test_create_model_typed_moe_families_with_training_config(self):
    def executor_kinds(model) -> set[str]:
      return {
          node.executor.kind
          for _, node in nnx.iter_graph(model)
          if isinstance(getattr(node, "executor", None), m3_moe.MoEExecutor)
      }

    for model_name in ("qwen3-30b-a3b", "deepseek3-tiny", "qwen3.8-flash-next"):
      with self.subTest(model=model_name):
        cfg = m3_test_utils.tiny_model_config(model_name)
        mesh = _single_device_mesh(model_name)
        # `moe=None` with a `ModelConfig` resolves to `cfg.default_moe_kernel()` (`gmm_v2`), not `ragged_dot`.
        omitted_moe_model = nnx.eval_shape(lambda c=cfg, m=mesh: m3_models.create_model(c, m, rngs=nnx.Rngs(0)))
        self.assertIs(omitted_moe_model.config, cfg)
        self.assertEqual(executor_kinds(omitted_moe_model), {"gmm_v2"})
        # Passing `train_cfg=TrainingConfig()` alongside a legacy pyconfig resolves the default while keeping `config`.
        legacy_cfg = m3_test_utils.tiny_config(model_name)
        legacy_model = nnx.eval_shape(
            lambda c=legacy_cfg, m=mesh: m3_models.create_model(c, m, rngs=nnx.Rngs(0), train_cfg=TrainingConfig())
        )
        self.assertEqual(executor_kinds(legacy_model), {"gmm_v2"})
        self.assertIs(legacy_model.config, legacy_cfg)

    # Qwen3.8-Flash-Next honors `train_cfg.transforms.scan_layers` and `train_cfg.moe`.
    q38_cfg = m3_test_utils.tiny_model_config("qwen3.8-flash-next")
    q38_mesh = _single_device_mesh("qwen3.8-flash-next")
    q38_train = TrainingConfig(moe=MoEConfig(kernel="dense"), transforms=TransformConfig(scan_layers=False))
    q38_model = nnx.eval_shape(lambda: m3_models.create_model(q38_cfg, q38_mesh, rngs=nnx.Rngs(0), train_cfg=q38_train))
    self.assertFalse(q38_model.decoder.scan_layers)
    self.assertEqual(executor_kinds(q38_model), {"dense"})
    # `num_hidden_layers=8` exercises `create_scanned_cycles` (`num_stacked_cycles=1`) under `Qwen3_8FlashNextConfig`.
    q38_scanned_cfg = m3_test_utils.tiny_model_config("qwen3.8-flash-next", num_hidden_layers=8)
    q38_scanned = nnx.eval_shape(
        lambda: m3_models.create_model(
            q38_scanned_cfg,
            q38_mesh,
            rngs=nnx.Rngs(0),
            train_cfg=TrainingConfig(transforms=TransformConfig(scan_layers=True)),
        )
    )
    self.assertTrue(q38_scanned.decoder.scan_layers)
    self.assertEqual(q38_scanned.decoder.num_stacked_cycles, 1)
    self.assertIsNotNone(q38_scanned.decoder.cycles)
    self.assertEqual(executor_kinds(q38_scanned), {"gmm_v2"})

    # All three MoE families enforce unsupported `train_cfg` runtime guards at construction.
    for model_name in ("qwen3-30b-a3b", "deepseek3-tiny", "qwen3.8-flash-next"):
      cfg = m3_test_utils.tiny_model_config(model_name)
      mesh = _single_device_mesh(model_name)
      for kw, pat in (
          ({"num_vocab_tiling": 2}, "num_vocab_tiling"),
          ({"routed_bias_update_rate": 0.005}, "routed_bias_update_rate"),
      ):
        with self.subTest(model=model_name, guard=pat):
          with self.assertRaisesRegex(ValueError, pat):
            nnx.eval_shape(
                lambda c=cfg, m=mesh, tc=TrainingConfig(**kw): m3_models.create_model(
                    c, m, rngs=nnx.Rngs(0), train_cfg=tc
                )
            )

    # Typed `DeepseekV3Config`, `Qwen3MoeConfig`, and `Qwen3_8FlashNextConfig` enforce unsupported-setting guards.
    for model_name, overrides, pat in (
        ("deepseek3-tiny", {"router_aux_loss_coef": 0.01}, "router_aux_loss_coef"),
        ("qwen3-30b-a3b", {"router_aux_loss_coef": 0.01}, "router_aux_loss_coef"),
        ("qwen3-30b-a3b", {"norm_topk_prob": False}, "norm_topk_prob"),
        ("qwen3-30b-a3b", {"use_qk_norm": False}, "use_qk_norm"),
        ("qwen3.8-flash-next", {"tie_word_embeddings": True}, "tie_word_embeddings"),
        ("qwen3.8-flash-next", {"n_shared_experts": 0}, "n_shared_experts"),
        ("qwen3.8-flash-next", {"n_shared_experts": 2}, "n_shared_experts"),
        ("qwen3.8-flash-next", {"use_qk_norm_in_gdn": False}, "use_qk_norm_in_gdn"),
    ):
      with self.subTest(model=model_name, unsupported=pat):
        bad_cfg = _with(m3_test_utils.tiny_model_config(model_name), **overrides)
        mesh = _single_device_mesh(model_name)
        with self.assertRaisesRegex(ValueError, pat):
          nnx.eval_shape(lambda c=bad_cfg, m=mesh: m3_models.create_model(c, m, rngs=nnx.Rngs(0)))


if __name__ == "__main__":
  absltest.main()
