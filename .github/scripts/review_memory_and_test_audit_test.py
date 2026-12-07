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

"""Unit tests for review_memory_and_test_audit.py, `.agents/review/memory/`, and the adversarial review prompts."""

import json
import os
import pathlib
import re
import sys
import tempfile
import tomllib
import unittest
from unittest import mock

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent.parent
MEMORY_DIR = REPO_ROOT / ".agents" / "review" / "memory"
GUIDES_DIR = REPO_ROOT / ".agents" / "review"
WORKFLOW = REPO_ROOT / ".github" / "workflows" / "gemini_adversarial_review.yml"
ADVERSARIAL_PROMPTS = sorted((REPO_ROOT / ".gemini" / "commands").glob("maxtext-review-*.toml"))
sys.path.insert(0, str(SCRIPT_DIR))

import review_memory_and_test_audit as audit  # pylint: disable=wrong-import-position

# Generic internal-link shapes only (short-link tracker/review/go links and corp hostnames); never enumerate private
# hostnames or tool names in this public file.
_INTERNAL_REFERENCE_RE = re.compile(
    r"\bb/[0-9]+|\bcl/[0-9]+|\bgo/[a-z0-9_-]+|https?://[^\s/]*\.corp\.[^\s/]*",
    re.IGNORECASE,
)


def _diff(path, start, *added):
  """Builds a one-hunk unified diff that adds `added` lines to `path` starting at `start`."""
  header = f"diff --git a/{path} b/{path}\n@@ -{start},0 +{start},{len(added)} @@\n"
  return header + "".join(f"+{line}\n" for line in added)


def _critic_response(payload, prose="Analysis done."):
  """Wraps `payload` in a fenced maxtext-critic-findings block."""
  return f"{prose}\n\n```json maxtext-critic-findings\n{json.dumps(payload)}\n```\n"


class MemorySelectionTest(unittest.TestCase):
  """Tests path-scoped selection and OSS hygiene of `.agents/review/memory/`."""

  def test_select_memory_files_routes_by_subsystem(self):
    cases = (
        (
            ["src/maxtext/layers/moe.py"],
            ["numerics_attention.md", "moe_kernels.md"],
        ),
        (
            ["src/maxtext/checkpoint_conversion/to_huggingface.py"],
            ["checkpoint_data.md"],
        ),
        (
            ["src/maxtext/configs/types.py", "tests/unit/foo_test.py"],
            ["configs_optimizers.md", "tests_ci.md"],
        ),
        # Model YAMLs and docs are not attention/numerics code.
        (["src/maxtext/configs/models/qwen3-4b.yml"], ["configs_optimizers.md"]),
        (
            ["src/maxtext/configs/gpu/models/llama3_70b.yml"],
            ["configs_optimizers.md"],
        ),
        (["docs/reference/models/supported_models.md"], []),
        (["src/maxtext/models/llama2.py"], ["numerics_attention.md"]),
        (
            ["src/maxtext/kernels/megablox/gmm.py"],
            ["numerics_attention.md", "moe_kernels.md"],
        ),
        (
            ["src/maxtext/kernels/gather_reduce_sc.py"],
            ["numerics_attention.md", "moe_kernels.md"],
        ),
        (
            ["src/maxtext/kernels/tokamax_splash_attention/kernel.py"],
            ["numerics_attention.md"],
        ),
        (["src/maxtext/kernels/mhc/mhc_kernel.py"], ["numerics_attention.md"]),
        (["src/maxtext/trainers/post_train/sft.py"], ["engine_rl.md"]),
        (["src/maxtext/integration/vllm/weight_converter.py"], ["engine_rl.md"]),
        ([".github/workflows/ci_pipeline.yml"], ["tests_ci.md"]),
        (["./README.md", "", None], []),
    )
    for paths, expected in cases:
      self.assertEqual(audit.select_memory_files(paths), expected, paths)

  def test_checkpointing_modules_route_to_checkpoint_memory(self):
    # checkpoint_data.md's Scope line and config-checkpoint.md's applicability line name these modules.
    for path in (
        "src/maxtext/common/checkpointing.py",
        "src/maxtext/common/emergency_checkpointing.py",
        "src/maxtext/common/checkpoint_context.py",
        "src/maxtext/training_engine/checkpointing.py",
        "src/maxtext/utils/checkpoint_dtype_utils.py",
        "src/maxtext/utils/generate_param_only_checkpoint.py",
        "src/maxtext/utils/standalone_checkpointer.py",
        "src/maxtext/utils/gcs_utils.py",
    ):
      self.assertIn("checkpoint_data.md", audit.select_memory_files([path]), path)

  def test_every_kernel_and_checkpoint_source_file_gets_review_memory(self):
    src = REPO_ROOT / "src" / "maxtext"
    if not (src / "kernels").is_dir():
      self.skipTest("src/maxtext/kernels/ is not in this checkout")
    for py_file in (src / "kernels").rglob("*.py"):
      path = py_file.relative_to(REPO_ROOT).as_posix()
      self.assertIn("numerics_attention.md", audit.select_memory_files([path]), path)
    for py_file in [
        *src.glob("common/*checkpoint*.py"),
        *src.glob("utils/*checkpoint*.py"),
    ]:
      path = py_file.relative_to(REPO_ROOT).as_posix()
      self.assertIn("checkpoint_data.md", audit.select_memory_files([path]), path)

  def test_m3_paths_route_to_matching_slices(self):
    # src/maxtext/m3/core/ holds single-file modules (kernels.py, rope.py, ...), not directories.
    cases = (
        (
            "src/maxtext/m3/core/kernels.py",
            ["numerics_attention.md", "sharding_quant_remat.md"],
        ),
        (
            "src/maxtext/m3/core/rope.py",
            ["numerics_attention.md", "sharding_quant_remat.md"],
        ),
        (
            "src/maxtext/m3/core/moe.py",
            ["moe_kernels.md", "sharding_quant_remat.md"],
        ),
        (
            "src/maxtext/m3/core/checkpoint.py",
            ["sharding_quant_remat.md", "checkpoint_data.md"],
        ),
        ("src/maxtext/m3/core/remat.py", ["sharding_quant_remat.md"]),
        ("src/maxtext/m3/infra/remat.py", ["sharding_quant_remat.md"]),
        (
            "src/maxtext/m3/train/loop.py",
            ["sharding_quant_remat.md", "engine_rl.md"],
        ),
        (
            "src/maxtext/m3/configs/training_config.py",
            ["sharding_quant_remat.md", "configs_optimizers.md"],
        ),
        (
            "src/maxtext/m3/models/qwen3/modeling_qwen3.py",
            ["numerics_attention.md", "sharding_quant_remat.md"],
        ),
        ("src/maxtext/m3/README.md", ["sharding_quant_remat.md"]),
        ("tests/unit/m3/conformance/checks.py", ["tests_ci.md"]),
    )
    for path, expected in cases:
      self.assertEqual(audit.select_memory_files([path]), expected, path)

  def test_every_m3_source_file_gets_review_memory(self):
    m3_dir = REPO_ROOT / "src" / "maxtext" / "m3"
    if not m3_dir.is_dir():
      self.skipTest("src/maxtext/m3/ is not in this checkout")
    py_files = [p.relative_to(REPO_ROOT).as_posix() for p in m3_dir.rglob("*.py")]
    self.assertTrue(py_files)
    for path in py_files:
      self.assertIn("sharding_quant_remat.md", audit.select_memory_files([path]), path)

  def test_render_memory_loads_real_repo_slices(self):
    rendered = audit.render_memory(["tests/unit/foo_test.py"], memory_dir=str(MEMORY_DIR))
    self.assertIn("CI, Tests, Benchmarks, & Repo Hygiene", rendered)
    self.assertNotIn("Training Engine, Post-Training", rendered)

    empty = audit.render_memory(["README.md"], memory_dir=str(MEMORY_DIR))
    self.assertIn("No subsystem-specific review memory slices", empty)

    self.assertIn("Do-Not-Flag", audit.render_do_not_flag(memory_dir=str(MEMORY_DIR)))
    with mock.patch("sys.stderr"):
      self.assertIn("No Do-Not-Flag", audit.render_do_not_flag(memory_dir="/nonexistent"))

  def test_memory_files_match_rules_and_have_no_internal_references(self):
    expected = set(audit.MEMORY_FILES_ORDER) | {audit.DO_NOT_FLAG_FILE}
    self.assertEqual({p.name for p in MEMORY_DIR.glob("*.md")}, expected)
    self.assertEqual({name for name, _ in audit._MEMORY_RULES}, set(audit.MEMORY_FILES_ORDER))  # pylint: disable=protected-access
    for path in sorted(MEMORY_DIR.glob("*.md")):
      match = _INTERNAL_REFERENCE_RE.search(path.read_text(encoding="utf-8"))
      self.assertIsNone(match, f"Internal reference {match and match.group(0)!r} in {path.name}")


class FocusGuideSelectionTest(unittest.TestCase):
  """Tests that `.agents/review/*.md` focus areas (including m3.md) are routed by their own applicability lines."""

  def test_every_real_guide_declares_parsable_repo_paths(self):
    guides = dict(audit.load_focus_guides(str(GUIDES_DIR)))
    self.assertNotIn(audit.PROTOCOL_FILE, guides)
    for name in (
        "workflows.md",
        "config-checkpoint.md",
        "kernels.md",
        "m3.md",
        "performance.md",
        "testing.md",
    ):
      self.assertIn(name, guides)
    for name, prefixes in guides.items():
      self.assertTrue(
          prefixes,
          f"{name} has no parsable 'Applies when the change touches:' paths",
      )
    self.assertEqual(
        guides["m3.md"],
        ["src/maxtext/m3/", "tests/unit/m3/", "tests/integration/m3/"],
    )
    self.assertEqual(guides["testing.md"], ["tests/"])
    # `scripts/` and `CODEOWNERS` are relative to `.github/` in workflows.md and must not match top-level paths.
    self.assertEqual(guides["workflows.md"], [".github/"])
    self.assertIn("src/maxtext/utils/max_utils.py", guides["performance.md"])

  def test_select_focus_guides_routes_m3_and_others(self):
    cases = (
        (
            ["src/maxtext/m3/models/qwen3/modeling_qwen3.py"],
            ["m3.md", "performance.md"],
        ),
        (["src/maxtext/m3/core/kernels.py"], ["m3.md", "performance.md"]),
        (["tests/unit/m3/conformance/checks.py"], ["m3.md", "testing.md"]),
        (["src/maxtext/kernels/megablox/gmm.py"], ["kernels.md"]),
        (["src/maxtext/configs/base.yml"], ["config-checkpoint.md"]),
        (["src/maxtext/common/checkpointing.py"], ["config-checkpoint.md"]),
        ([".github/workflows/gemini_adversarial_review.yml"], ["workflows.md"]),
        # File entries match exactly, not as prefixes.
        (["src/maxtext/utils/max_utils.py"], ["performance.md"]),
        (["src/maxtext/utils/max_utils_extra.py"], []),
        (["scripts/run.sh", "README.md", "./"], []),
        (
            [
                "tests/unit/foo_test.py",
                ".github/scripts/x.py",
                "src/maxtext/m3/train/loop.py",
            ],
            ["workflows.md", "m3.md", "performance.md", "testing.md"],
        ),
    )
    for paths, expected in cases:
      self.assertEqual(
          audit.select_focus_guides(paths, guides_dir=str(GUIDES_DIR)),
          expected,
          paths,
      )

  def test_new_guides_are_picked_up_and_unparsable_guides_never_apply(self):
    with tempfile.TemporaryDirectory() as tmp:
      tmp_path = pathlib.Path(tmp)
      (tmp_path / "protocol.md").write_text("**Applies when the change touches:** `src/`.\n", encoding="utf-8")
      (tmp_path / "zeta.md").write_text(
          "# Zeta\n\n**Applies when the change touches:** `src/maxtext/weights/` or\n`tools/dev/x.py`.\n\nBody `src/`.\n",
          encoding="utf-8",
      )
      (tmp_path / "broken.md").write_text("# Broken\n\nApplies to `src/`.\n", encoding="utf-8")
      with mock.patch("builtins.print") as printed:
        guides = audit.load_focus_guides(str(tmp_path))
      self.assertEqual(
          guides,
          [
              ("broken.md", []),
              ("zeta.md", ["src/maxtext/weights/", "tools/dev/x.py"]),
          ],
      )
      self.assertIn("broken.md", str(printed.call_args_list))
      with mock.patch("builtins.print"):
        self.assertEqual(
            audit.select_focus_guides(["src/maxtext/weights/ops.py"], str(tmp_path)),
            ["zeta.md"],
        )
        self.assertEqual(
            audit.select_focus_guides(["src/maxtext/train.py"], str(tmp_path)),
            [],
        )
    with mock.patch("sys.stderr"):
      self.assertEqual(audit.load_focus_guides("/nonexistent"), [])

  def test_render_focus_guides_and_always_testing_guide(self):
    rendered = audit.render_focus_guides(["src/maxtext/m3/core/moe.py"], guides_dir=str(GUIDES_DIR))
    self.assertIn("m3 (Modern MaxText Models)", rendered)
    self.assertNotIn("Test Quality and Runtime Efficiency", rendered)
    self.assertIn(
        audit.NO_FOCUS_AREAS_TEXT,
        audit.render_focus_guides(["README.md"], guides_dir=str(GUIDES_DIR)),
    )
    tests_only = audit.render_focus_guides([], guides_dir=str(GUIDES_DIR), always=(audit.TESTING_GUIDE,))
    self.assertIn("Test Quality and Runtime Efficiency", tests_only)
    m3_tests = audit.render_focus_guides(
        ["tests/unit/m3/qwen3_test.py"],
        guides_dir=str(GUIDES_DIR),
        always=(audit.TESTING_GUIDE,),
    )
    self.assertEqual(m3_tests.count("Test Quality and Runtime Efficiency"), 1)
    self.assertIn("m3 (Modern MaxText Models)", m3_tests)


class TestBloatScannerTest(unittest.TestCase):
  """Positive and negative controls for deterministic `tests/` diff scanning."""

  def test_flags_tpu_only_without_kernel_and_skips_when_kernel_present(self):
    bad = _diff(
        "tests/unit/math_test.py",
        1,
        "@pytest.mark.tpu_only",
        "def test_pure_math():",
        "  assert True",
    )
    hints = audit.scan_test_diff_for_bloat(bad)
    self.assertEqual([(h["rule"], h["line"]) for h in hints], [("tpu_only_without_kernel", 1)])

    good = _diff(
        "tests/unit/gmm_test.py",
        1,
        "@pytest.mark.tpu_only",
        "def test_tokamax_gmm():",
        "  run_tokamax()",
    )
    self.assertEqual(audit.scan_test_diff_for_bloat(good), [])

  def test_flags_oversized_model_config_only_without_small_overrides(self):
    bad = _diff(
        "tests/unit/qwen_test.py",
        10,
        "cfg = pyconfig.initialize([None, \"model_name='qwen3-30b-a3b'\"])",
    )
    self.assertEqual(
        [h["rule"] for h in audit.scan_test_diff_for_bloat(bad)],
        ["oversized_model_config"],
    )

    good = _diff(
        "tests/unit/qwen_test.py",
        10,
        "cfg = pyconfig.initialize([None, \"model_name='qwen3-30b-a3b'\",",
        '  "num_experts=4", "base_num_decoder_layers=2"])',
    )
    self.assertEqual(audit.scan_test_diff_for_bloat(good), [])

  def test_flags_tolinen_subprocess_train_compile_subtest_and_global_config(self):
    diff = _diff(
        "tests/unit/train_compile_test.py",
        1,
        "m = to_linen(Mod)",
        "m.init(rngs, x)",
        "subprocess.run(['python3', '-c', 'pass'])",
        "self._aot(full_opt=True)",
        "jax.config.update('jax_default_matmul_precision', 'highest')",
        "cfg = dict(jax_optimization_level='O2')",
    ) + _diff(
        "tests/integration/models_test.py",
        20,
        "with self.subTest(model=name):",
        "  run_model(name)",
    )
    rules = {h["rule"] for h in audit.scan_test_diff_for_bloat(diff)}
    self.assertEqual(
        rules,
        {
            "tolinen_eager_init",
            "serial_subprocess_in_unit_test",
            "train_compile_slow_override",
            "global_jax_config_mutation",
            "slow_xla_override_or_global_cache",
            "integration_subtest_loop",
        },
    )

  def test_negative_controls_for_init_subprocess_and_restore(self):
    diff = _diff(
        "tests/unit/clean_test.py",
        1,
        "m = to_linen(Mod)",
        "variables = linen_wrappers.init_variables(m, rngs)",
        "opt_state = optimizer.init(params)",
        "ref_opt_state = ref_tx.init(ref_params)",
        "self.assertEqual(jax.config.jax_optimization_level, 'O2')",
        "subprocess.run(cmd)  # via cpu_mesh_child",
        "self.addCleanup(jax.config.update, 'x', False)",
        "jax.config.update('x', True)",
    ) + _diff("tests/unit/other_test.py", 1, "with self.subTest(case=c):", "  pass")
    self.assertEqual(audit.scan_test_diff_for_bloat(diff), [])

  def test_no_newline_marker_does_not_shift_line_numbers_and_addcleanup_clears_config(
      self,
  ):
    diff = (
        "diff --git a/tests/unit/edge_test.py b/tests/unit/edge_test.py\n"
        "@@ -1,2 +1,4 @@\n"
        "-old_line()\n"
        "\\ No newline at end of file\n"
        "+self.addCleanup(jax.config.update, 'x', False)\n"
        "+jax.config.update('x', True)\n"
        "+@pytest.mark.tpu_only\n"
        "+def test_foo(): pass\n"
    )
    hints = audit.scan_test_diff_for_bloat(diff)
    self.assertEqual([(h["rule"], h["line"]) for h in hints], [("tpu_only_without_kernel", 3)])

  def test_module_teardown_and_conftest_restored_flags_are_not_global_leaks(self):
    # Real patterns from origin/main: a setUpModule/tearDownModule precision restore, and a per-test O2 override of
    # a flag that tests/conftest.py restores after every test (which is still an O2 override candidate).
    module_restore = _diff(
        "tests/unit/parity_test.py",
        64,
        "def setUpModule() -> None:",
        '  jax.config.update("jax_default_matmul_precision", "highest")',
        "def tearDownModule() -> None:",
        '  jax.config.update("jax_default_matmul_precision", _ORIG_MATMUL_PRECISION)',
    )
    self.assertEqual(audit.scan_test_diff_for_bloat(module_restore), [])
    o2_override = _diff(
        "tests/unit/moe_test.py",
        7891,
        '    jax.config.update("jax_optimization_level", "O2")',
        '    jax.config.update("jax_default_prng_impl", "rbg")',
    )
    hints = audit.scan_test_diff_for_bloat(o2_override)
    self.assertEqual(
        [(h["rule"], h["line"]) for h in hints],
        [("slow_xla_override_or_global_cache", 7891)],
    )
    leak = _diff("tests/unit/leak_test.py", 1, "jax.config.update('jax_enable_x64', True)")
    hints = audit.scan_test_diff_for_bloat(leak)
    self.assertEqual([h["rule"] for h in hints], ["global_jax_config_mutation"])
    self.assertIn("`jax_enable_x64`", hints[0]["message"])

  def test_conftest_restored_flags_are_live(self):
    conftest = REPO_ROOT / "tests" / "conftest.py"
    if not conftest.is_file():
      self.skipTest("tests/conftest.py is not in this checkout")
    text = conftest.read_text(encoding="utf-8")
    for flag in audit.CONFTEST_RESTORED_JAX_FLAGS:
      self.assertIn(f'jax.config.update("{flag}", previous_', text, flag)

  def test_added_lines_starting_with_plus_plus_keep_line_numbers(self):
    # File headers are skipped only before the first hunk; an added `++x` line inside a hunk still counts.
    diff = (
        "diff --git a/tests/unit/pp_test.py b/tests/unit/pp_test.py\n"
        "index 0000000..1111111 100644\n"
        "--- a/tests/unit/pp_test.py\n"
        "+++ b/tests/unit/pp_test.py\n"
        "@@ -1,0 +1,3 @@\n"
        "+x = 1\n"
        "+++x\n"
        "+@pytest.mark.tpu_only\n"
    )
    self.assertEqual([h["line"] for h in audit.scan_test_diff_for_bloat(diff)], [3])

  def test_context_lines_advance_right_side_line_numbers(self):
    diff = (
        "diff --git a/tests/unit/ctx_test.py b/tests/unit/ctx_test.py\n"
        "@@ -5,3 +5,4 @@ class Foo:\n"
        " unchanged_a()\n"
        "-removed()\n"
        " unchanged_b()\n"
        "+@pytest.mark.tpu_only\n"
    )
    self.assertEqual([h["line"] for h in audit.scan_test_diff_for_bloat(diff)], [7])

  def test_ignores_non_test_files_comments_and_empty_input(self):
    diff = _diff("src/maxtext/train.py", 1, "subprocess.run(['echo', 'hi'])") + _diff(
        "tests/unit/comment_test.py", 1, "# @pytest.mark.tpu_only"
    )
    self.assertEqual(audit.scan_test_diff_for_bloat(diff), [])
    self.assertEqual(audit.scan_test_diff_for_bloat(""), [])
    self.assertEqual(audit.scan_test_diff_for_bloat(None), [])


class SlowTestReportComplementTest(unittest.TestCase):
  """The static scan complements, and never duplicates or contradicts, the CI Slow Test Report check."""

  def test_scheduled_only_full_size_tests_are_not_flagged(self):
    # testing.md item 1 reserves full-size configs for `scheduled_only` tests, which PR runs deselect and the Slow
    # Test Report never marks red; flagging them would contradict both.
    diff = _diff(
        "tests/unit/train_compile_test.py",
        1,
        "@pytest.mark.scheduled_only",
        "def test_full_scale(self):",
        "  cfg = pyconfig.initialize([None, \"model_name='deepseek3-671b'\"])",
        "  self._aot(full_opt=True)",
    )
    self.assertEqual(audit.scan_test_diff_for_bloat(diff), [])

  def test_hints_never_state_measured_durations(self):
    diff = _diff(
        "tests/unit/train_compile_test.py",
        1,
        "@pytest.mark.tpu_only",
        "cfg = pyconfig.initialize([None, \"model_name='llama3-8b'\"])",
        "m = to_linen(Mod)",
        "m.init(rngs, x)",
        "subprocess.run(cmd)",
        "self._aot(save=True)",
        "jax.config.update('x', True)",
        "jax.config.update('jax_compilation_cache_dir', '/tmp/cache')",
    ) + _diff("tests/integration/x_test.py", 1, "with self.subTest(k=1):")
    hints = audit.scan_test_diff_for_bloat(diff)
    self.assertEqual(len({h["rule"] for h in hints}), 8)
    duration_re = re.compile(r"\b\d+(?:\.\d+)?\s*(?:s|sec|secs|seconds|min|minutes)\b", re.IGNORECASE)
    for hint in hints:
      self.assertIsNone(duration_re.search(hint["message"]), hint)

  def test_hint_markdown_defers_timings_to_slow_test_report(self):
    self.assertIn("Slow Test Report", audit.format_test_hints_markdown([]))
    md = audit.format_test_hints_markdown([{"rule": "r", "file": "tests/unit/a_test.py", "line": 3, "message": "m"}])
    self.assertIn("- `tests/unit/a_test.py:3` (`r`): m", md)
    self.assertIn("Slow Test Report", md)

  def test_slow_test_report_reference_is_live(self):
    script = REPO_ROOT / "tools" / "dev" / "process_test_results.py"
    if not script.is_file():
      self.skipTest("tools/dev/process_test_results.py is not in this checkout")
    text = script.read_text(encoding="utf-8")
    self.assertIn('"Slow Test Report" check run', text)
    self.assertIn("scheduled_only tests are listed too", text)


class CollectFindingsTest(unittest.TestCase):
  """Tests extraction and sanitization of Stage-1 critic findings for the judge."""

  _FINDING = {
      "severity": "high",
      "category": "Bug",
      "file": "src/maxtext/layers/moe.py",
      "side": "RIGHT",
      "line": 12,
      "memory_rule": None,
      "claim": "Drops the aux loss.",
      "evidence": "moe.py:12",
      "fix": "Return it.",
  }

  def test_extracts_last_block_and_sanitizes(self):
    str_line = dict(self._FINDING, line="12")
    bad_line = dict(self._FINDING, line="twelve")
    odd = dict(
        self._FINDING,
        severity="low",
        side="BOTH",
        extra="ignored",
        claim="x" * 5000,
    )
    text = (
        _critic_response({"critic": "code", "findings": []}, prose="Draft:")
        + "```json maxtext-critic-findings\n{not json\n```\n"
        + _critic_response(
            {
                "critic": "code",
                "verdict": "One bug.",
                "findings": [self._FINDING, str_line, bad_line, odd, 7],
            }
        )
    )
    result = audit.extract_critic_findings("code", text)
    self.assertEqual(result["status"], "ok")
    self.assertEqual(result["verdict"], "One bug.")
    self.assertEqual(result["dropped"], 2)
    self.assertEqual(result["findings"][0], self._FINDING)
    self.assertEqual(result["findings"][1]["line"], 12)
    self.assertEqual(set(result["findings"][2]), set(audit.FINDING_FIELDS))
    self.assertEqual(
        (result["findings"][2]["severity"], result["findings"][2]["side"]),
        ("medium", "RIGHT"),
    )
    self.assertEqual(len(result["findings"][2]["claim"]), audit.MAX_FINDING_FIELD_CHARS)

  def test_broken_final_block_is_invalid_and_tight_fence_parses(self):
    stale_then_broken = (
        _critic_response({"critic": "code", "findings": [self._FINDING]})
        + "\n```json maxtext-critic-findings\n{truncated\n```"
    )
    self.assertEqual(
        audit.extract_critic_findings("code", stale_then_broken)["status"],
        "invalid",
    )
    tight = "```json maxtext-critic-findings\n" + json.dumps({"verdict": "clean", "findings": []}) + "```"
    parsed = audit.extract_critic_findings("code", tight)
    self.assertEqual(parsed["status"], "ok")
    self.assertEqual(parsed["findings"], [])

  def test_caps_findings_per_critic(self):
    text = _critic_response({"findings": [dict(self._FINDING, line=i + 1) for i in range(10)]})
    result = audit.extract_critic_findings("tests", text)
    self.assertEqual((len(result["findings"]), result["dropped"]), (6, 4))

  def test_missing_and_invalid_blocks(self):
    self.assertEqual(audit.extract_critic_findings("code", "no block")["status"], "missing")
    self.assertEqual(audit.extract_critic_findings("code", None)["status"], "missing")
    invalid = "```json maxtext-critic-findings\n[1, 2]\n```"
    self.assertEqual(audit.extract_critic_findings("code", invalid)["status"], "invalid")

  def test_cli_reads_responses_from_environment(self):
    with tempfile.TemporaryDirectory() as tmp:
      out = pathlib.Path(tmp) / "stage1.json"
      gh_output = pathlib.Path(tmp) / "github_output"
      env = {
          "CODE_RESP": _critic_response({"findings": [self._FINDING]}),
          "TEST_RESP": "timed out",
          "GITHUB_OUTPUT": str(gh_output),
      }
      argv = [
          "collect-findings",
          "--critic-env",
          "code=CODE_RESP",
          "--critic-env",
          "tests=TEST_RESP",
      ]
      with mock.patch.dict(os.environ, env), mock.patch("builtins.print"):
        self.assertEqual(audit.main(argv + ["--out-json", str(out)]), 0)
      payload = json.loads(out.read_text(encoding="utf-8"))
      self.assertEqual(
          [(c["critic"], c["status"]) for c in payload["critics"]],
          [("code", "ok"), ("tests", "missing")],
      )
      self.assertEqual(gh_output.read_text(encoding="utf-8"), "incomplete_critics=tests\n")

      env.update(TEST_RESP=_critic_response({"findings": []}))
      gh_output.unlink()
      with mock.patch.dict(os.environ, env), mock.patch("builtins.print"):
        self.assertEqual(audit.main(argv + ["--out-json", str(out)]), 0)
      self.assertEqual(gh_output.read_text(encoding="utf-8"), "incomplete_critics=\n")

      with mock.patch.dict(os.environ, {"CODE_RESP": "", "TEST_RESP": "", "GITHUB_OUTPUT": ""}):
        with mock.patch("builtins.print"):
          self.assertEqual(audit.main(argv + ["--out-json", str(out)]), 1)
      with self.assertRaises(SystemExit), mock.patch("sys.stderr"):
        audit.main(["collect-findings", "--critic-env", "code", "--out-json", str(out)])


class CliTest(unittest.TestCase):
  """End-to-end CLI round trips."""

  def test_prepare_memory_round_trip_and_type_validation(self):
    with tempfile.TemporaryDirectory() as tmp:
      tmp_path = pathlib.Path(tmp)
      files_json = tmp_path / "files.json"
      files_json.write_text(
          json.dumps(["src/maxtext/m3/core/moe.py", "tests/unit/m3/moe_test.py"]),
          encoding="utf-8",
      )
      out = {name: tmp_path / f"{name}.md" for name in ("mem", "dnf", "focus", "test_focus")}
      with mock.patch("builtins.print"):
        audit.main(
            [
                "prepare-memory",
                "--files-json",
                str(files_json),
                "--memory-dir",
                str(MEMORY_DIR),
                "--guides-dir",
                str(GUIDES_DIR),
                "--out-memory",
                str(out["mem"]),
                "--out-do-not-flag",
                str(out["dnf"]),
                "--out-focus-areas",
                str(out["focus"]),
                "--out-test-focus-areas",
                str(out["test_focus"]),
            ]
        )
      self.assertIn("MoE, Grouped Matmul", out["mem"].read_text(encoding="utf-8"))
      self.assertIn("Do-Not-Flag", out["dnf"].read_text(encoding="utf-8"))
      focus = out["focus"].read_text(encoding="utf-8")
      self.assertIn("m3 (Modern MaxText Models)", focus)
      self.assertIn("Test Quality and Runtime Efficiency", focus)
      test_focus = out["test_focus"].read_text(encoding="utf-8")
      self.assertIn("m3 (Modern MaxText Models)", test_focus)
      self.assertNotIn("TPU and GPU Performance and Sharding", test_focus)

      bad_json = tmp_path / "bad.json"
      bad_json.write_text(json.dumps({"not": "a list"}), encoding="utf-8")
      with self.assertRaisesRegex(ValueError, "JSON list"):
        audit.main(
            [
                "prepare-memory",
                "--files-json",
                str(bad_json),
                "--out-memory",
                str(out["mem"]),
                "--out-do-not-flag",
                str(out["dnf"]),
            ]
        )

  def test_scan_tests_round_trip(self):
    with tempfile.TemporaryDirectory() as tmp:
      tmp_path = pathlib.Path(tmp)
      diff_file = tmp_path / "pr.diff"
      diff_file.write_text(
          _diff("tests/unit/math_test.py", 1, "@pytest.mark.tpu_only"),
          encoding="utf-8",
      )
      out_md, out_json = tmp_path / "hints.md", tmp_path / "hints.json"
      with mock.patch("builtins.print"):
        argv = [
            "scan-tests",
            "--diff-file",
            str(diff_file),
            "--out-md",
            str(out_md),
            "--out-json",
            str(out_json),
        ]
        self.assertEqual(audit.main(argv), 0)
      self.assertIn("tpu_only_without_kernel", out_md.read_text(encoding="utf-8"))
      self.assertEqual(json.loads(out_json.read_text(encoding="utf-8"))[0]["line"], 1)


class PromptAndWorkflowContractTest(unittest.TestCase):
  """Cross-file invariants between the adversarial prompts, this script, and the opt-in workflow."""

  def test_prompts_parse_and_every_cat_input_exists_or_is_generated(self):
    self.assertEqual(
        [p.name for p in ADVERSARIAL_PROMPTS],
        [
            "maxtext-review-code-critic.toml",
            "maxtext-review-judge.toml",
            "maxtext-review-test-critic.toml",
        ],
    )
    workflow_text = WORKFLOW.read_text(encoding="utf-8")
    state_script = (SCRIPT_DIR / "gemini_review_state.py").read_text(encoding="utf-8")
    self.assertIn(
        "python3 .github/scripts/gemini_review_state.py prepare --mode full",
        workflow_text,
    )
    for prompt_path in ADVERSARIAL_PROMPTS:
      with open(prompt_path, "rb") as f:
        config = tomllib.load(f)
      self.assertEqual(set(config), {"description", "prompt"}, prompt_path.name)
      for cat_target in re.findall(r"!\{cat ([^}\s]+)\}", config["prompt"]):
        if cat_target.startswith(".gemini/"):
          # Written by a workflow step, or by `gemini_review_state.py prepare` into .gemini/.
          name = cat_target.removeprefix(".gemini/")
          generated = cat_target in workflow_text or f'"{name}"' in state_script
          self.assertTrue(
              generated,
              f"{prompt_path.name}: {cat_target} is never generated",
          )
        else:
          self.assertTrue(
              (REPO_ROOT / cat_target).is_file(),
              f"{prompt_path.name}: {cat_target} does not exist",
          )
    for prompt_name in (p.stem for p in ADVERSARIAL_PROMPTS):
      self.assertIn(f"prompt: '/{prompt_name}'", workflow_text)

  def test_prompt_contracts_match_collector_and_mcp_tools(self):
    prompts = {p.stem: tomllib.loads(p.read_text(encoding="utf-8"))["prompt"] for p in ADVERSARIAL_PROMPTS}
    for critic, name in (
        ("code", "maxtext-review-code-critic"),
        ("tests", "maxtext-review-test-critic"),
    ):
      self.assertIn("```json maxtext-critic-findings", prompts[name])
      self.assertIn(f'"critic": "{critic}"', prompts[name])
      self.assertIn(f"at most {audit.CRITIC_MAX_FINDINGS[critic]}", prompts[name])
    judge = prompts["maxtext-review-judge"]
    for method in (
        'method: "create"',
        'method: "submit_pending"',
        'event: "COMMENT"',
    ):
      self.assertIn(method, judge)
    self.assertNotIn("create_pending", judge)
    self.assertIn("Slow Test Report", prompts["maxtext-review-test-critic"])
    self.assertIn("Stage-1 coverage", judge)
    for name, prompt in prompts.items():
      self.assertIn("may be the base branch rather than the PR", prompt, name)

  def test_workflow_is_standalone_isolated_and_never_runs_pr_code(self):
    text = WORKFLOW.read_text(encoding="utf-8")
    # Standalone: never calls the existing reviewer, and uses distinct triggers so the existing Gemini Dispatch
    # never also fires (it matches labels containing 'gemini-review' and comments starting with '@gemini-cli').
    self.assertNotIn("uses: './.github/workflows/gemini_review.yml'", text)
    self.assertIn("github.event.label.name == 'adversarial-review'", text)
    self.assertIn(
        "(github.event.comment.body == '/adversarial-review' || "
        "startsWith(github.event.comment.body, '/adversarial-review '))",
        text,
    )
    # 3-job VM isolation: parallel read-only Stage-1 critics + separate Stage-2 judge with fresh write token.
    self.assertIn("  code_critic:", text)
    self.assertIn("  test_critic:", text)
    self.assertIn("  judge:", text)
    self.assertIn("needs: ['code_critic', 'test_critic']", text)
    self.assertIn("--exclude-tests", text)
    self.assertIn("steps.collect.outputs.incomplete_critics != ''", text)
    self.assertNotIn("gemini-review", "adversarial-review")
    self.assertIn("persist-credentials: 'false'", text)
    self.assertIn("github.event.pull_request.base.sha", text)
    # Settings security: use tools.core + tools.allowed + environmentVariableRedaction (never no-op tools.shell).
    self.assertNotIn('"shell":', text)
    settings_blocks = re.findall(r"settings: \|-\n((?:            .*\n)+)", text)
    self.assertEqual(len(settings_blocks), 3)
    for raw_block in settings_blocks:
      cfg = json.loads(raw_block)
      tools = cfg["tools"]
      self.assertNotIn("shell", tools)
      self.assertTrue(tools["core"])
      for bad in (
          "write_file",
          "replace",
          "web_fetch",
          "run_shell_command(gh)",
          "run_shell_command(git)",
      ):
        self.assertNotIn(bad, tools["core"])
      include_tools = cfg["mcpServers"]["github"]["includeTools"]
      self.assertEqual(set(tools["allowed"]), {f"mcp_github_{name}" for name in include_tools})
      redaction = cfg["security"]["environmentVariableRedaction"]
      self.assertIs(redaction["enabled"], True)
      self.assertNotIn("GITHUB_TOKEN", redaction["allowed"])
    for critic_block in settings_blocks[:2]:
      include_tools = json.loads(critic_block)["mcpServers"]["github"]["includeTools"]
      self.assertNotIn("pull_request_review_write", include_tools)
      self.assertNotIn("add_comment_to_pending_review", include_tools)
    # No expression is ever expanded inside a shell script: every value reaches `run:` through `env:`.
    run_indent = None
    for line in text.splitlines():
      indent = len(line) - len(line.lstrip())
      if run_indent is not None and line.strip() and indent <= run_indent:
        run_indent = None
      if run_indent is not None:
        self.assertNotIn(
            "${{",
            line,
            f"Expression expanded inside a run script: {line.strip()}",
        )
      if re.match(r"^\s*(?:- )?run: \|-?\s*$", line):
        run_indent = indent
      self.assertNotRegex(line, r"^\s*(?:- )?run: [^|].*\$\{\{")
    for added in [WORKFLOW, *ADVERSARIAL_PROMPTS, pathlib.Path(audit.__file__)]:
      match = _INTERNAL_REFERENCE_RE.search(added.read_text(encoding="utf-8"))
      self.assertIsNone(
          match,
          f"Internal reference {match and match.group(0)!r} in {added.name}",
      )

  def test_concurrency_group_matches_regular_review(self):
    # Stage-2 judge posts as the same identity and deletes leftover pending reviews, so it must serialize per PR.
    workflows = REPO_ROOT / ".github" / "workflows"
    dispatch_name = re.search(
        r"^name: '([^']+)'",
        (workflows / "gemini_dispatch.yml").read_text(encoding="utf-8"),
        re.M,
    )
    self.assertIsNotNone(dispatch_name)
    self.assertIn(
        "group: '${{ github.workflow }}-review-${{ github.event.pull_request.number || github.event.issue.number }}'",
        (workflows / "gemini_review.yml").read_text(encoding="utf-8"),
    )
    self.assertIn(
        f"group: '{dispatch_name.group(1)}-review-"
        "${{ needs.code_critic.outputs.pr_number || needs.test_critic.outputs.pr_number }}'",
        WORKFLOW.read_text(encoding="utf-8"),
    )


class AdversarialAuditRegressionTest(unittest.TestCase):
  """Regression tests for findings F3, F4, F5, G1, G2, G3, and G4."""

  def test_f3_non_utf8_diff_does_not_crash_scan_tests(self):
    with tempfile.TemporaryDirectory() as tmp:
      tmp_path = pathlib.Path(tmp)
      diff_file = tmp_path / "latin1.diff"
      raw = (
          b"diff --git a/tests/unit/a_test.py b/tests/unit/a_test.py\n"
          b"@@ -0,0 +1,2 @@\n"
          b"+# d\xe9mo\n"
          b"+@pytest.mark.tpu_only\n"
      )
      diff_file.write_bytes(raw)
      out_md = tmp_path / "hints.md"
      with mock.patch("builtins.print"):
        self.assertEqual(
            audit.main(
                [
                    "scan-tests",
                    "--diff-file",
                    str(diff_file),
                    "--out-md",
                    str(out_md),
                ]
            ),
            0,
        )
      self.assertIn("tests/unit/a_test.py:2", out_md.read_text(encoding="utf-8"))

  def test_f4_form_feed_does_not_shift_lines_and_quoted_non_ascii_paths_parse(self):
    diff_ff = (
        "diff --git a/tests/unit/ff_test.py b/tests/unit/ff_test.py\n"
        "@@ -0,0 +1,3 @@\n"
        '+x = "a\x0cb"\n'
        '+y = "c\u2028d"\n'
        "+@pytest.mark.tpu_only\n"
    )
    hints = audit.scan_test_diff_for_bloat(diff_ff)
    self.assertEqual([(h["file"], h["line"]) for h in hints], [("tests/unit/ff_test.py", 3)])

    diff_quoted = (
        "diff --git a/tests/unit/a_test.py b/tests/unit/a_test.py\n"
        "@@ -0,0 +1,1 @@\n"
        "+x = 1\n"
        'diff --git "a/tests/unit/d\\303\\251mo_test.py" "b/tests/unit/d\\303\\251mo_test.py"\n'
        "@@ -0,0 +1,1 @@\n"
        "+@pytest.mark.tpu_only\n"
    )
    hints_q = audit.scan_test_diff_for_bloat(diff_quoted)
    self.assertEqual([(h["file"], h["line"]) for h in hints_q], [("tests/unit/démo_test.py", 1)])

  def test_g1_prepare_memory_exclude_tests_drops_testing_guide_and_memory(self):
    with tempfile.TemporaryDirectory() as tmp:
      tmp_path = pathlib.Path(tmp)
      files_json = tmp_path / "files.json"
      files_json.write_text(
          json.dumps(["src/maxtext/layers/moe.py", "tests/unit/moe_test.py"]),
          encoding="utf-8",
      )
      out_mem, out_focus = tmp_path / "mem.md", tmp_path / "focus.md"
      with mock.patch("builtins.print"):
        audit.main(
            [
                "prepare-memory",
                "--files-json",
                str(files_json),
                "--memory-dir",
                str(MEMORY_DIR),
                "--guides-dir",
                str(GUIDES_DIR),
                "--exclude-tests",
                "--out-memory",
                str(out_mem),
                "--out-focus-areas",
                str(out_focus),
            ]
        )
      self.assertNotIn("CI, Tests, Benchmarks", out_mem.read_text(encoding="utf-8"))
      self.assertNotIn(
          "Test Quality and Runtime Efficiency",
          out_focus.read_text(encoding="utf-8"),
      )

  def test_g2_additional_utility_and_inference_routes(self):
    self.assertIn(
        "configs_optimizers.md",
        audit.select_memory_files(["src/maxtext/utils/maxtext_muon_utils.py"]),
    )
    self.assertIn(
        "moe_kernels.md",
        audit.select_memory_files(["src/maxtext/utils/max_utils.py"]),
    )
    self.assertIn(
        "checkpoint_data.md",
        audit.select_memory_files(["src/maxtext/utils/model_creation_utils.py"]),
    )
    self.assertIn(
        "engine_rl.md",
        audit.select_memory_files(["src/maxtext/utils/model_creation_utils.py"]),
    )
    self.assertIn(
        "engine_rl.md",
        audit.select_memory_files(["src/maxtext/configs/inference/vllm.yml"]),
    )

  def test_g3_function_only_conftest_flag_is_flagged_in_setup_class(self):
    diff_cls = _diff(
        "tests/unit/mesh_test.py",
        1,
        "class MeshTest(unittest.TestCase):",
        "  @classmethod",
        "  def setUpClass(cls):",
        "    jax.config.update('jax_remove_size_one_mesh_axis_from_type', True)",
    )
    hints_cls = audit.scan_test_diff_for_bloat(diff_cls)
    self.assertEqual([h["rule"] for h in hints_cls], ["global_jax_config_mutation"])

    diff_fn = _diff(
        "tests/unit/mesh_test.py",
        1,
        "def test_mesh():",
        "  jax.config.update('jax_remove_size_one_mesh_axis_from_type', True)",
    )
    self.assertEqual(audit.scan_test_diff_for_bloat(diff_fn), [])

  def test_g4_scanner_precision_and_recall(self):
    clean_diff = _diff(
        "tests/unit/config_test.py",
        1,
        "cfg = pyconfig.initialize([None, \"model_name='deepseek4.1-flash-mini'\"])",
        "cfg2 = pyconfig.initialize([None, \"model_name='deepseek3-test'\"])",
        "rl_cfg = types.RLConfig(model_name='qwen3-30b-a3b')",
        "prev = jax.config.jax_compilation_cache_dir",
        "assert 'tpu_backend' in markers",
    )
    self.assertEqual(audit.scan_test_diff_for_bloat(clean_diff), [])

    noisy_diff = _diff(
        "tests/unit/big_test.py",
        1,
        "@pytest.mark.tpu_backend",
        "def test_a():",
        "  cfg = pyconfig.initialize([None, \"model_name='qwen3-235b-a22b'\"])",
        "  os.environ['JAX_OPTIMIZATION_LEVEL'] = 'O2'",
        "  jax.config.update('jax_xla_backend', 'tpu')",
        "def test_b():",
        "  try:",
        "    pass",
        "  finally:",
        "    pass",
    )
    rules = [h["rule"] for h in audit.scan_test_diff_for_bloat(noisy_diff)]
    self.assertEqual(
        rules,
        [
            "tpu_only_without_kernel",
            "oversized_model_config",
            "slow_xla_override_or_global_cache",
            "global_jax_config_mutation",
        ],
    )

  def test_extract_critic_output_cross_job_round_trip(self):
    with tempfile.TemporaryDirectory() as tmp:
      out_txt = pathlib.Path(tmp) / "code.txt"
      raw = _critic_response(
          {
              "critic": "code",
              "verdict": "ok",
              "findings": [
                  {
                      "severity": "high",
                      "category": "Bug",
                      "file": "src/maxtext/layers/moe.py",
                      "side": "RIGHT",
                      "line": 12,
                      "memory_rule": None,
                      "claim": "Drops aux loss.",
                      "evidence": "moe.py:12",
                      "fix": "Return it.",
                  }
              ],
          }
      )
      with mock.patch.dict(os.environ, {"RAW": raw}):
        self.assertEqual(
            audit.main(
                [
                    "extract-critic-output",
                    "--critic",
                    "code",
                    "--env-var",
                    "RAW",
                    "--out-file",
                    str(out_txt),
                ]
            ),
            0,
        )
      re_parsed = audit.extract_critic_findings("code", out_txt.read_text(encoding="utf-8"))
      self.assertEqual(re_parsed["status"], "ok")
      self.assertEqual(len(re_parsed["findings"]), 1)


if __name__ == "__main__":
  unittest.main()
