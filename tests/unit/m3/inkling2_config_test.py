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

"""Unit tests for `Inkling2Config` presets, derived properties, and validators."""

import ast
import json
import os
import pathlib
import subprocess
import sys

from absl.testing import absltest
from maxtext.m3.models.inkling2 import Inkling2Config
from pydantic import ValidationError

_REPO_ROOT = pathlib.Path(__file__).parents[3]
_MANIFEST_PATH = pathlib.Path(__file__).parent / "testdata" / "inkling2_golden_tiny_manifest.json"
_CONFIG_MOD_DIR = _REPO_ROOT / "src" / "maxtext" / "m3" / "models" / "inkling2"


class Inkling2ConfigTest(absltest.TestCase):
  """Tests `Inkling2Config` presets, round-trip serialization, validation, and imports."""

  def test_presets_derived_properties_and_round_trip(self):
    mini = Inkling2Config.inkling2_mini()
    small = Inkling2Config.inkling2_small()
    mini5 = Inkling2Config.inkling2_mini(loop_num_passes=5)

    self.assertEqual((mini.hidden_size, mini.num_hidden_layers, mini.total_num_hidden_layers), (2304, 24, 48))
    self.assertTrue(mini.is_looped)
    self.assertEqual(mini.resolved_layer_types[:6], ("hybrid_sliding",) * 5 + ("hybrid",))
    self.assertEqual(mini.resolved_layer_types[5::6], ("hybrid",) * 4)
    self.assertEqual(mini.log_scaling_n_floor, 8192)
    self.assertEqual((small.hidden_size, small.num_hidden_layers, small.total_num_hidden_layers), (4608, 48, 48))
    self.assertFalse(small.is_looped)
    self.assertEqual((small.log_scaling_n_floor, small.n_routed_experts), (8192, 384))
    self.assertEqual((mini5.loop_num_passes, mini5.total_num_hidden_layers), (5, 72))

    # Default layer_types matches HF (every 6th layer full) even when n_layers_per_attn_res_block != 6.
    tiny_default_lt = Inkling2Config.inkling2_tiny(layer_types=None)
    self.assertEqual(tiny_default_lt.n_layers_per_attn_res_block, 2)
    self.assertEqual(
        tiny_default_lt.resolved_layer_types,
        ("hybrid_sliding",) * 5 + ("hybrid", "hybrid_sliding", "hybrid_sliding"),
    )

    # Single-block looped cores (end - start == n_layers_per_attn_res_block) validate cleanly.
    one_block_tiny = Inkling2Config.inkling2_tiny(loop_layer_index_start=2, loop_layer_index_end=4)
    self.assertEqual((one_block_tiny.loop_layer_index_start, one_block_tiny.loop_layer_index_end), (2, 4))
    self.assertEqual(one_block_tiny.total_num_hidden_layers, 12)

    for cfg in (mini, small, mini5):
      self.assertIsNone(cfg.layer_types)
      self.assertEqual(Inkling2Config.model_validate(cfg.model_dump()), cfg)
    resized = Inkling2Config.model_validate({**small.model_dump(), "num_hidden_layers": 12})
    self.assertEqual(len(resized.resolved_layer_types), 12)

    swa_override = Inkling2Config.inkling2_mini(swa_num_attention_heads=16, swa_head_dim=64)
    self.assertEqual((swa_override.resolved_swa_num_attention_heads, swa_override.resolved_swa_head_dim), (16, 64))
    self.assertEmpty({"megablox", "use_tokamax_gmm", "use_gmm_v2"} & set(Inkling2Config.PYCONFIG_CONSTANTS))
    py_dict = mini.to_pyconfig_dict()
    self.assertIsNotNone(py_dict)
    self.assertEqual((py_dict["use_m3_model"], py_dict["enable_dropout"], py_dict["use_gmm_v2"]), (True, False, True))
    self.assertEqual(py_dict["base_mlp_dim"], mini.moe_intermediate_size)
    tiny = Inkling2Config.inkling2_tiny()
    for preset in (mini, small, tiny):
      self.assertEqual(Inkling2Config.from_config(preset), preset)
    mini_ov = Inkling2Config.from_config(mini, sliding_window_size=512, loop_num_passes=5, d_rel=32)
    self.assertEqual((mini_ov.sliding_window_size, mini_ov.loop_num_passes, mini_ov.d_rel), (512, 5, 32))
    small_ov = Inkling2Config.from_config(small, sliding_window_size=512, d_rel=32)
    self.assertEqual((small_ov.sliding_window_size, small_ov.d_rel), (512, 32))
    tiny_ov = Inkling2Config.from_config(tiny, sliding_window_size=64, loop_num_passes=2, d_rel=32)
    self.assertEqual((tiny_ov.sliding_window_size, tiny_ov.loop_num_passes, tiny_ov.d_rel), (64, 2, 32))
    self.assertEqual(mini.supported_mesh_axes(), frozenset({"data", "fsdp", "tensor", "expert"}))
    self.assertTrue(mini.uses_moe_executor())
    self.assertEqual((mini.default_moe_kernel(), mini.num_routed_experts()), ("gmm_v2", 128))
    self.assertEqual(mini.mesh_divisibility_constraints()["expert"], {"n_routed_experts": 128})
    self.assertEqual(swa_override.mesh_divisibility_constraints()["tensor"]["swa_num_attention_heads"], 16)

  def test_tiny_preset_matches_golden_manifest(self):
    expected = json.loads(_MANIFEST_PATH.read_text(encoding="utf-8"))["tiny_config"]
    tiny = Inkling2Config.inkling2_tiny()
    dumped = tiny.model_dump()
    self.assertEqual((tiny.model_name, tiny.total_num_hidden_layers), ("inkling2-tiny", 16))
    resolved = {
        "layer_types": list(tiny.resolved_layer_types),
        "swa_num_attention_heads": tiny.resolved_swa_num_attention_heads,
        "swa_num_key_value_heads": tiny.resolved_swa_num_key_value_heads,
        "swa_head_dim": tiny.resolved_swa_head_dim,
    }
    for key, expected_val in expected.items():
      self.assertEqual(resolved[key] if key in resolved else dumped[key], expected_val, f"tiny_config[{key!r}]")

  def test_validation_error_negative_controls(self):
    cases = [
        ("unpadded_gt_vocab", Inkling2Config.inkling2_tiny, {"unpadded_vocab_size": 129}, "unpadded_vocab_size"),
        ("eos_out_of_range", Inkling2Config.inkling2_tiny, {"eos_token_id": 120}, "eos_token_id"),
        ("partial_loop_none", Inkling2Config.inkling2_mini, {"loop_layer_index_end": None}, "all be set"),
        ("partial_loop_set", Inkling2Config.inkling2_small, {"loop_layer_index_start": 6}, "all be set"),
        ("misaligned_loop_start", Inkling2Config.inkling2_mini, {"loop_layer_index_start": 5}, "multiples of"),
        ("nonloop_passes_gt_1", Inkling2Config.inkling2_small, {"loop_num_passes": 2}, "loop_num_passes=1"),
        ("looped_type_mismatch", Inkling2Config.inkling2_mini, {"model_type": "inkling2_text"}, "inkling2_loop_text"),
        ("nonloop_type_mismatch", Inkling2Config.inkling2_small, {"model_type": "inkling2_loop_text"}, "inkling2_text"),
        ("bad_gqa_heads", Inkling2Config.inkling2_tiny, {"num_attention_heads": 5}, "num_attention_heads"),
        ("bad_swa_gqa_heads", Inkling2Config.inkling2_tiny, {"swa_num_attention_heads": 5}, "swa_num_attention_heads"),
        ("bad_layer_types_len", Inkling2Config.inkling2_tiny, {"layer_types": ("hybrid",)}, "len\\(layer_types\\)"),
        ("extra_unknown_field", Inkling2Config.inkling2_tiny, {"unknown_field": 1}, "Extra inputs"),
        ("topk_gt_experts", Inkling2Config.inkling2_tiny, {"num_experts_per_tok": 7}, "num_experts_per_tok"),
        ("loop_bounds_order", Inkling2Config.inkling2_mini, {"loop_layer_index_start": 18}, "0 < start"),
    ]
    for name, factory, overrides, pattern in cases:
      with self.subTest(case=name):
        with self.assertRaisesRegex(ValidationError, pattern):
          factory(**overrides)

  def test_pure_python_import_without_jax_or_torch(self):
    forbidden_roots = {"jax", "flax", "torch", "transformers", "numpy"}
    for py_file in (_CONFIG_MOD_DIR / "__init__.py", _CONFIG_MOD_DIR / "inkling2_config.py"):
      tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
      imports = {a.name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names} | {
          n.module.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module
      }
      self.assertEmpty(imports & forbidden_roots, str(py_file))

    if not sys.executable:
      return
    models_pkg = Inkling2Config.__module__.rsplit(".", 2)[0]
    pkg_dir = str(_CONFIG_MOD_DIR.parent)
    script = (
        "import sys, types\n"
        "for mod in ('jax', 'flax', 'torch', 'transformers'):\n"
        "  sys.modules[mod] = None\n"
        f"pkg = types.ModuleType({models_pkg!r}); pkg.__path__ = [{pkg_dir!r}]\n"
        f"sys.modules[{models_pkg!r}] = pkg\n"
        f"from {models_pkg}.inkling2 import Inkling2Config\n"
        "assert Inkling2Config.inkling2_tiny().total_num_hidden_layers == 16\n"
        "assert Inkling2Config.inkling2_small().total_num_hidden_layers == 48\n"
    )
    py_path = os.pathsep.join([str(_REPO_ROOT / "src"), *sys.path])
    proc = subprocess.run(
        [sys.executable, "-c", script],
        env={**os.environ, "PYTHONPATH": py_path},
        capture_output=True,
        text=True,
        check=False,
    )
    self.assertEqual(proc.returncode, 0, f"stderr: {proc.stderr}\nstdout: {proc.stdout}")


if __name__ == "__main__":
  absltest.main()
