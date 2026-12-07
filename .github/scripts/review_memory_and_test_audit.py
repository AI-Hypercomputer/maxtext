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

"""Prompt-context helpers for the opt-in adversarial Gemini PR review.

Used by `.github/workflows/gemini_adversarial_review.yml`:

1. `prepare-memory` selects only the `.agents/review/memory/*.md` slices and the
   `.agents/review/*.md` focus-area guides (including `m3.md`) that match the
   PR's changed paths, and loads `do_not_flag.md` separately for the judge.
   Guides are matched with the paths in their own "Applies when the change
   touches:" line, so new or edited guides are picked up without code changes.
2. `scan-tests` statically scans added `tests/` lines for runtime-bloat and
   test-hygiene patterns. It complements, and never estimates, the measured
   per-test durations of the CI "Slow Test Report" check
   (`tools/dev/process_test_results.py`).
3. `collect-findings` extracts and sanitizes the Stage-1 critics' fenced
   `maxtext-critic-findings` JSON blocks for the Stage-2 judge (and can emit a
   bounded single-critic fenced block for cross-job handoff).

SECURITY: PR paths, diffs, and model responses are read strictly as untrusted
text and never executed. Standard library only.
"""

import argparse
import json
import os
import re
import sys

DEFAULT_MEMORY_DIR = ".agents/review/memory"
DEFAULT_GUIDES_DIR = ".agents/review"
DO_NOT_FLAG_FILE = "do_not_flag.md"
PROTOCOL_FILE = "protocol.md"
TESTING_GUIDE = "testing.md"

MEMORY_FILES_ORDER = (
    "numerics_attention.md",
    "moe_kernels.md",
    "sharding_quant_remat.md",
    "checkpoint_data.md",
    "configs_optimizers.md",
    "engine_rl.md",
    "tests_ci.md",
)


def _root(*alternatives):
  """Compiles repo-root-anchored path alternatives (paths are repo-relative, as the GitHub API returns them)."""
  return re.compile(r"^(?:" + "|".join(alternatives) + ")")


def _src(*alternatives):
  """Compiles path alternatives under `src/maxtext/`."""
  return _root(*(r"src/maxtext/" + alternative for alternative in alternatives))


# Each memory slice's `**Scope:**` line names the paths it covers; keep these in sync.
_MEMORY_RULES = (
    (
        "numerics_attention.md",
        # Scope: src/maxtext/{models,layers,kernels}/ and src/maxtext/m3/models/ (plus the m3 attention/RoPE cores).
        _src(
            r"models/",
            r"layers/",
            r"kernels/",
            r"m3/models/",
            r"m3/core/(?:kernels|rope)\.py$",
        ),
    ),
    (
        "moe_kernels.md",
        _src(
            r"layers/moe",
            r"kernels/(?:megablox|ragged)/",
            r"kernels/(?:gather_reduce_\w+|moe_combine_\w+|sort_activations)\.py$",
            r"m3/core/moe\.py$",
            r"utils/max_utils\.py$",
        ),
    ),
    (
        "sharding_quant_remat.md",
        _src(
            r"utils/sharding",
            r"layers/quantizations",
            r"layers/nnx_decoders",
            r"utils/model_creation_utils",
            r"m3/",  # Scope covers all of src/maxtext/m3/ (m3.md: sharding, remat, quantization, NNX).
        ),
    ),
    (
        "checkpoint_data.md",
        _src(
            r"checkpoint_conversion/",
            r"input_pipeline/",
            r"multimodal/",
            r"common/\w*checkpoint\w*\.py$",
            r"training_engine/checkpointing\.py$",
            r"m3/core/checkpoint\.py$",
            r"utils/(?:gcs_utils|elastic_utils|checkpoint_dtype_utils|generate_param_only_checkpoint|"
            r"standalone_checkpointer|model_creation_utils)\.py$",
        ),
    ),
    (
        "configs_optimizers.md",
        _src(
            r"configs/",
            r"m3/configs/",
            r"optimizers/",
            r"utils/(?:(?:maxtext_)?muon_utils|globals)\.py$",
        ),
    ),
    (
        "engine_rl.md",
        _src(
            r"training_engine/",
            r"trainers/",
            r"integration/(?:vllm|tunix)/",
            r"m3/train/",
            r"configs/inference/",
            r"utils/model_creation_utils\.py$",
        ),
    ),
    (
        "tests_ci.md",
        _root(r"tests/", r"\.github/workflows/", r"benchmarks/"),
    ),
)

NO_MEMORY_TEXT = (
    "No subsystem-specific review memory slices matched the changed paths. "
    "Apply the general MaxText review protocol and AGENTS.md standards."
)
NO_FOCUS_AREAS_TEXT = "No path-specific focus areas apply to the changed files in this pull request."

# Preferred order of the focus-area guides (as listed in AGENTS.md and maxtext-review.toml); other guides follow
# alphabetically.
FOCUS_GUIDES_ORDER = (
    "workflows.md",
    "config-checkpoint.md",
    "kernels.md",
    "m3.md",
    "performance.md",
    "testing.md",
)
# Path prefixes a guide names in its prose rather than in its "Applies when the change touches:" line.
EXTRA_GUIDE_PREFIXES = {
    # m3.md: "Review changed code under src/maxtext/m3/ together with any associated ... tests in tests/unit/m3/
    # and tests/integration/m3/."
    "m3.md": ("tests/unit/m3/", "tests/integration/m3/"),
}
_APPLIES_RE = re.compile(r"\*\*Applies when the change touches:\*\*(.*?)(?:\n\s*\n|\Z)", re.DOTALL)
_BACKTICK_RE = re.compile(r"`([^`\s]+)`")
_REPO_PATH_RE = re.compile(r"^(?:src|tests|benchmarks|tools|docs|\.github)/")
_TEST_PATH_RE = re.compile(r"(?:^|/)tests/")

_DIFF_FILE_UNQUOTED_RE = re.compile(r"^diff --git a/(.+?) b/(.+)$")
_DIFF_FILE_QUOTED_RE = re.compile(r'^diff --git (?:"a/(?:[^"\\]|\\.)+"|a/\S+) "b/((?:[^"\\]|\\.)+)"$')
_DIFF_FILE_QUOTED_A_RE = re.compile(r'^diff --git "a/(?:[^"\\]|\\.)+" b/(.+)$')
_HUNK_HEADER_RE = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,\d+)? @@")
_DEF_SCOPE_RE = re.compile(r"^\s*(?:async\s+)?def\s+(\w+)\s*\(")
_LARGE_MODEL_NAME_RE = re.compile(
    r"""model_name\s*=\s*["']"""
    r"""(?![^"']*-(?:test|tiny|mini)\b)"""
    r"""(?:qwen3-(?:30b|32b|235b|480b)|qwen3\.5-(?:35b|397b)|qwen3\.8|qwen4|deepseek|"""
    r"""llama3|llama4|mixtral|gpt-oss|gemma4|glm5|kimi-k[23]|muse-spark)""",
    re.IGNORECASE,
)
_PURE_CONFIG_OR_MOCK_RE = re.compile(r"\b(?:types\.\w*Config|MagicMock|mock\.Mock)\s*\(")
_TINY_OVERRIDE_RE = re.compile(
    r"\b(?:num_experts|base_num_decoder_layers|emb_dim|mlp_dim|base_emb_dim|base_mlp_dim|num_hidden_layers)\s*="
)
_TPU_KERNEL_SIGNAL_RE = re.compile(
    r"(?:pallas|megablox|tokamax|splash|ragged_dot|ragged_gather|all_to_all|tpu7x|mosaic)",
    re.IGNORECASE,
)
_TPU_MARKER_RE = re.compile(r"(?:@pytest\.mark\.tpu_only\b|\bpytest\.mark\.tpu_backend\b)")
_TOLINEN_SIGNAL_RE = re.compile(r"\b(?:ToLinen|to_linen)\b")
# `tearDown\w*` also matches `tearDownModule` / `tearDownClass`.
_RESTORE_SIGNAL_RE = re.compile(
    r"\b(?:tearDown\w*|teardown\w*|addCleanup|addClassCleanup|enter_context|enterContext|monkeypatch)\b|\bfinally\s*:"
)
_CLASS_OR_MODULE_RESTORE_RE = re.compile(
    r"\b(?:tearDown\w*|teardown\w*|addCleanup|addClassCleanup|enter_context|enterContext|monkeypatch)\b"
)
_NON_MODEL_INIT_RE = re.compile(r"\b\w*(?:opt|optimizer|tx|state|rng|mesh|cache)\.init\(")
_SCHEDULED_ONLY_RE = re.compile(r"\bpytest\.mark\.scheduled_only\b")
_JAX_CONFIG_UPDATE_RE = re.compile(r"""jax\.config\.update\(\s*["'](\w+)["']""")
# Matches overrides of conftest.py's fast TPU effort defaults back to `O2` (Python kwarg, jax.config.update, or
# os.environ / env-var assignment) or setting `jax_compilation_cache_dir` to a non-empty path (testing.md item 7).
_SLOW_XLA_OVERRIDE_RE = re.compile(
    r"""(?:\bjax_(?:optimization|memory_fitting)_level["']?\s*[=,]\s*["']O2["'])|"""
    r"""(?:\bJAX_(?:OPTIMIZATION|MEMORY_FITTING)_LEVEL["']?\s*\]?\s*=\s*["']O2["'])|"""
    r"""(?:jax\.config\.update\(\s*["']jax_compilation_cache_dir["']\s*,\s*["'][^"']+["'])|"""
    r"""(?:\bjax_compilation_cache_dir\s*=\s*["'][^"']+["'])"""
)
# Global JAX flags saved and restored by tests/conftest.py:
# - `CONFTEST_CLASS_AND_FUNCTION_RESTORED_JAX_FLAGS`: restored around both each test function and each test class
#   (`_restore_jax_prng_and_libtpu_env` and `restore_jax_prng_and_libtpu_env_for_class`).
# - `CONFTEST_FUNCTION_ONLY_RESTORED_JAX_FLAGS`: restored around each test function only (NOT `setUpClass` /
#   `setUpModule`, see `restore_jax_remove_size_one_mesh_axis_from_type` in tests/conftest.py).
CONFTEST_CLASS_AND_FUNCTION_RESTORED_JAX_FLAGS = (
    "jax_default_prng_impl",
    "jax_use_shardy_partitioner",
    "jax_optimization_level",
    "jax_memory_fitting_level",
    "jax_enable_compilation_cache",
    "jax_compilation_cache_dir",
)
CONFTEST_FUNCTION_ONLY_RESTORED_JAX_FLAGS = ("jax_remove_size_one_mesh_axis_from_type",)
CONFTEST_RESTORED_JAX_FLAGS = CONFTEST_CLASS_AND_FUNCTION_RESTORED_JAX_FLAGS + CONFTEST_FUNCTION_ONLY_RESTORED_JAX_FLAGS

TEST_HINTS_SCOPE_NOTE = (
    "_Static diff-pattern hints only. Measured per-test durations, slowdowns, and per-flavor budgets come from the "
    "CI `Slow Test Report` check (`tools/dev/process_test_results.py`); never restate or estimate test durations._"
)

CRITIC_FINDINGS_FENCE_RE = re.compile(r"```json maxtext-critic-findings[ \t]*\r?\n(.*?)[ \t]*```", re.DOTALL)
CRITIC_MAX_FINDINGS = {"code": 8, "tests": 6}
FINDING_FIELDS = (
    "severity",
    "category",
    "file",
    "side",
    "line",
    "memory_rule",
    "claim",
    "evidence",
    "fix",
)
FINDING_SEVERITIES = ("critical", "high", "medium")
MAX_FINDING_FIELD_CHARS = 1500


def _normalize_path(raw_path):
  """Strips whitespace and leading `./` from a repo-relative path."""
  return re.sub(r"^(?:\./)+", "", str(raw_path or "").strip())


def _is_test_path(path):
  """Returns True when `path` is under a `tests/` directory."""
  return bool(_TEST_PATH_RE.search(_normalize_path(path)))


def select_memory_files(paths):
  """Returns the ordered `.agents/review/memory/*.md` filenames applicable to `paths`."""
  matched = set()
  for raw_path in paths or ():
    path = _normalize_path(raw_path)
    if not path:
      continue
    for filename, pattern in _MEMORY_RULES:
      if pattern.search(path):
        matched.add(filename)
  return [fname for fname in MEMORY_FILES_ORDER if fname in matched]


def _read_text(file_path, label):
  """Returns the stripped text of `file_path`, or "" with a workflow warning if it cannot be read."""
  try:
    with open(file_path, encoding="utf-8") as f:
      return f.read().strip()
  except OSError as error:
    print(f"::warning::Could not read {label} {file_path}: {error}", file=sys.stderr)
    return ""


def _join_sections(parts, fallback):
  """Joins non-empty markdown sections with a horizontal rule, or returns `fallback`."""
  parts = [p for p in parts if p]
  return ("\n\n-----\n\n".join(parts) if parts else fallback) + "\n"


def render_memory(paths, memory_dir=DEFAULT_MEMORY_DIR):
  """Renders concatenated path-matched memory slices, or a short fallback note."""
  selected = list(MEMORY_FILES_ORDER) if paths is None else select_memory_files(paths)
  return _join_sections(
      [_read_text(os.path.join(memory_dir, f), "review memory file") for f in selected],
      NO_MEMORY_TEXT,
  )


def render_do_not_flag(memory_dir=DEFAULT_MEMORY_DIR):
  """Loads the Do-Not-Flag false-positive suppression memory for the judge."""
  text = _read_text(os.path.join(memory_dir, DO_NOT_FLAG_FILE), "Do-Not-Flag memory")
  return (text or "No Do-Not-Flag suppression file found.") + "\n"


def parse_guide_applicability(text):
  """Returns the repo path prefixes named in a guide's `**Applies when the change touches:**` paragraph.

  Only backticked tokens rooted at a top-level repo directory (`src/`, `tests/`, `.github/`, ...) count, so relative
  names in the same sentence (e.g., `scripts/` or `CODEOWNERS` under `.github/`) never match unrelated top-level paths.
  """
  match = _APPLIES_RE.search(text or "")
  if not match:
    return []
  return [token for token in _BACKTICK_RE.findall(match.group(1)) if _REPO_PATH_RE.match(token)]


def _path_matches_prefix(path, prefix):
  """Matches a directory prefix (trailing `/`) by prefix, and a file path exactly."""
  return path.startswith(prefix) if prefix.endswith("/") else path == prefix


def load_focus_guides(guides_dir=DEFAULT_GUIDES_DIR):
  """Returns `[(filename, [path prefixes])]` for every focus-area guide in `guides_dir`, in review order.

  `protocol.md` (always loaded by the prompts) is not a focus area. A guide without a parsable applicability line is
  reported with a workflow warning and gets no prefixes (it is never silently applied to every PR).
  """
  try:
    names = sorted(n for n in os.listdir(guides_dir) if n.endswith(".md") and n != PROTOCOL_FILE)
  except OSError as error:
    print(
        f"::warning::Could not list review focus guides in {guides_dir}: {error}",
        file=sys.stderr,
    )
    return []
  rank = {name: i for i, name in enumerate(FOCUS_GUIDES_ORDER)}
  names.sort(key=lambda n: (rank.get(n, len(rank)), n))
  guides = []
  for name in names:
    prefixes = parse_guide_applicability(_read_text(os.path.join(guides_dir, name), "review focus guide"))
    if not prefixes:
      print(f"::warning::Review focus guide {name} has no parsable 'Applies when the change touches:' paths.")
    guides.append((name, prefixes + list(EXTRA_GUIDE_PREFIXES.get(name, ()))))
  return guides


def select_focus_guides(paths, guides_dir=DEFAULT_GUIDES_DIR):
  """Returns the ordered `.agents/review/*.md` focus-area guide filenames applicable to `paths`."""
  normalized = [p for p in (_normalize_path(raw) for raw in paths or ()) if p]
  return [
      name
      for name, prefixes in load_focus_guides(guides_dir)
      if any(_path_matches_prefix(path, prefix) for path in normalized for prefix in prefixes)
  ]


def render_focus_guides(paths, guides_dir=DEFAULT_GUIDES_DIR, always=()):
  """Renders the applicable focus-area guides (plus any `always` guides), or a fallback note."""
  selected = select_focus_guides(paths, guides_dir)
  selected += [name for name in always if name not in selected]
  return _join_sections(
      [_read_text(os.path.join(guides_dir, name), "review focus guide") for name in selected],
      NO_FOCUS_AREAS_TEXT,
  )


def _unescape_git_quoted_path(escaped):
  """Decodes a git C-quoted path (octal UTF-8 escapes and standard backslash escapes)."""
  out = bytearray()
  idx = 0
  escapes = {
      "a": 7,
      "b": 8,
      "t": 9,
      "n": 10,
      "v": 11,
      "f": 12,
      "r": 13,
      '"': 34,
      "\\": 92,
  }
  while idx < len(escaped):
    if escaped[idx] == "\\" and idx + 1 < len(escaped):
      nxt = escaped[idx + 1]
      if "0" <= nxt <= "7":
        octal = escaped[idx + 1 : idx + 4]
        if len(octal) == 3 and all("0" <= c <= "7" for c in octal):
          out.append(int(octal, 8))
          idx += 4
          continue
      if nxt in escapes:
        out.append(escapes[nxt])
        idx += 2
        continue
    out.extend(escaped[idx].encode("utf-8"))
    idx += 1
  return out.decode("utf-8", errors="replace")


def _extract_diff_target_path(raw_line):
  """Extracts the `b/` target path from a `diff --git` header (unquoted or C-quoted), or None."""
  m_quoted = _DIFF_FILE_QUOTED_RE.match(raw_line)
  if m_quoted:
    return _unescape_git_quoted_path(m_quoted.group(1))
  m_quoted_a = _DIFF_FILE_QUOTED_A_RE.match(raw_line)
  if m_quoted_a:
    return m_quoted_a.group(1)
  m_unquoted = _DIFF_FILE_UNQUOTED_RE.match(raw_line)
  if m_unquoted:
    return m_unquoted.group(2)
  return None


def _parse_added_test_lines(diff_text):
  """Parses a unified diff and returns `{path: [(right_line_no, line_text, scope_name), ...]}` for `tests/`."""
  per_file = {}
  current_file = None
  in_hunk = False
  right_line = 0
  current_scope = ""
  # Split strictly on `\n` (not `.splitlines()`) so `\x0c`/`\u2028` inside added string literals never shift lines.
  for raw_line in (diff_text or "").split("\n"):
    raw_line = raw_line.rstrip("\r")
    if raw_line.startswith("diff --git "):
      candidate = _extract_diff_target_path(raw_line)
      current_file = candidate if candidate and _is_test_path(candidate) else None
      if current_file and current_file not in per_file:
        per_file[current_file] = []
      in_hunk = False
      right_line = 0
      current_scope = ""
      continue
    if current_file is None:
      continue
    m_hunk = _HUNK_HEADER_RE.match(raw_line)
    if m_hunk:
      in_hunk = True
      right_line = int(m_hunk.group(1))
      hunk_scope = _DEF_SCOPE_RE.search(raw_line.split("@@", 2)[-1])
      current_scope = hunk_scope.group(1) if hunk_scope else ""
      continue
    # File headers (`index`, `---`, `+++`, mode lines) only come before a file's first hunk; inside a hunk, an added
    # line may itself start with `++` or `--`.
    if not in_hunk or raw_line.startswith("\\"):
      continue
    if raw_line.startswith("+"):
      added_text = raw_line[1:]
      m_def = _DEF_SCOPE_RE.match(added_text)
      if m_def:
        current_scope = m_def.group(1)
      per_file[current_file].append((right_line, added_text, current_scope))
      right_line += 1
    elif not raw_line.startswith("-"):
      m_def = _DEF_SCOPE_RE.match(raw_line[1:] if raw_line.startswith(" ") else raw_line)
      if m_def:
        current_scope = m_def.group(1)
      right_line += 1
  return per_file


def _hint(rule, path, line_no, message):
  """Builds a normalized hint dictionary."""
  return {"rule": rule, "file": path, "line": line_no, "message": message}


def _check_line_rules(path, line_no, text, scope_name, flags, scope_has_restore):
  """Evaluates single-line test-bloat heuristics for one added non-comment line."""
  hits = []
  if _TPU_MARKER_RE.search(text) and not flags["tpu_kernel"]:
    hits.append(
        _hint(
            "tpu_only_without_kernel",
            path,
            line_no,
            "Added TPU-only marker without obvious Pallas/Tokamax/collective kernel usage in the diff; "
            "check whether this test belongs on `cpu-unit` instead.",
        )
    )
  # Full-size configs are allowed in `scheduled_only` tests (testing.md item 1), which PR runs deselect and the
  # Slow Test Report never marks red; only flag them in PR-time unit tests (excluding pure config/mock validation).
  if (
      flags["is_unit"]
      and not flags["scheduled_only"]
      and _LARGE_MODEL_NAME_RE.search(text)
      and not _PURE_CONFIG_OR_MOCK_RE.search(text)
      and not flags["tiny_override"]
  ):
    hits.append(
        _hint(
            "oversized_model_config",
            path,
            line_no,
            "Unit test references a large production `model_name` without small dimension overrides "
            "(`num_experts`, `base_num_decoder_layers`, `emb_dim`, `mlp_dim`) in the added hunk.",
        )
    )
  if flags["tolinen"] and ".init(" in text and "init_variables(" not in text and not _NON_MODEL_INIT_RE.search(text):
    hits.append(
        _hint(
            "tolinen_eager_init",
            path,
            line_no,
            "Calling `.init(...)` on a `ToLinen`-wrapped module runs a full eager forward pass; "
            "`linen_wrappers.init_variables(...)` avoids it when the forward output is discarded.",
        )
    )
  if flags["is_unit"] and "subprocess.run(" in text and not flags["uses_cpu_mesh_child"]:
    hits.append(
        _hint(
            "serial_subprocess_in_unit_test",
            path,
            line_no,
            "Added `subprocess.run(...)` inside a unit test; 4 in-process CPU devices may suffice, or "
            "`tests/utils/cpu_mesh_child.py` lets `pytest-xdist` parallelize the cases.",
        )
    )
  if "train_compile" in path and not flags["scheduled_only"] and re.search(r"\b(?:full_opt|save)\s*=\s*True\b", text):
    hits.append(
        _hint(
            "train_compile_slow_override",
            path,
            line_no,
            "AOT `train_compile` test sets `full_opt=True` or `save=True`; keep it only if full-scale HBM fit "
            "or pickle serialization is actually under test.",
        )
    )
  # Reads and assertions of the flag (e.g., `self.assertEqual(..., "O2")`) are not overrides.
  if _SLOW_XLA_OVERRIDE_RE.search(text) and not text.lstrip().startswith(("assert", "self.assert")):
    hits.append(
        _hint(
            "slow_xla_override_or_global_cache",
            path,
            line_no,
            "Test overrides conftest's fast TPU effort defaults back to `O2` or sets `jax_compilation_cache_dir`; "
            "keep it only if async scheduling, MSA, or remat behavior is under test.",
        )
    )
  if flags["is_integration"] and "self.subTest(" in text:
    hits.append(
        _hint(
            "integration_subtest_loop",
            path,
            line_no,
            "Integration test uses `self.subTest(...)`, which prevents `pytest-split` from balancing "
            "cases across shards; prefer `@parameterized.named_parameters`.",
        )
    )
  config_update = _JAX_CONFIG_UPDATE_RE.search(text)
  if config_update:
    flag_name = config_update.group(1)
    is_class_or_module_setup = scope_name in ("setUpClass", "setUpModule")
    conftest_restored = flag_name in CONFTEST_CLASS_AND_FUNCTION_RESTORED_JAX_FLAGS or (
        flag_name in CONFTEST_FUNCTION_ONLY_RESTORED_JAX_FLAGS and not is_class_or_module_setup
    )
    has_restore = scope_has_restore or flags["has_class_or_module_restore"]
    if not conftest_restored and not has_restore:
      scope_note = (
          "conftest.py restores this flag per test function only, not around setUpClass/setUpModule."
          if flag_name in CONFTEST_FUNCTION_ONLY_RESTORED_JAX_FLAGS
          else "conftest.py does not restore it."
      )
      hits.append(
          _hint(
              "global_jax_config_mutation",
              path,
              line_no,
              f"Test mutates global `jax.config` flag `{flag_name}` without an obvious restore "
              f"(tearDown/addCleanup/finally) in the added hunk, and {scope_note}",
          )
      )
  return hits


def scan_test_diff_for_bloat(diff_text):
  """Deterministically scans added `tests/` diff lines for runtime-bloat heuristics.

  Returns a list of candidate hint dicts (`rule`, `file`, `line`, `message`) for the
  Stage-1 Test Cleanliness Critic to verify against full file context.
  """
  hints = []
  for path, added in _parse_added_test_lines(diff_text).items():
    code_lines = [(ln, txt, scope) for ln, txt, scope in added if not txt.strip().startswith("#")]
    if not code_lines:
      continue
    joined = "\n".join(txt for _, txt, _ in code_lines)
    restore_by_scope = {}
    for _, txt, scope in code_lines:
      if _RESTORE_SIGNAL_RE.search(txt):
        restore_by_scope[scope] = True
    # Known limit: `scheduled_only` and `tiny_override` cover all added lines of the file, not one test.
    # `finally:` restore signals are scoped per enclosing `def` block so `finally:` in test_b does not mask test_a.
    flags = {
        "is_unit": "/unit/" in path or path.startswith("tests/unit/"),
        "is_integration": "/integration/" in path or path.startswith("tests/integration/"),
        "tiny_override": bool(_TINY_OVERRIDE_RE.search(joined)),
        "tpu_kernel": bool(_TPU_KERNEL_SIGNAL_RE.search(joined)),
        "tolinen": bool(_TOLINEN_SIGNAL_RE.search(joined)),
        "has_class_or_module_restore": bool(_CLASS_OR_MODULE_RESTORE_RE.search(joined)),
        "uses_cpu_mesh_child": "cpu_mesh_child" in joined,
        "scheduled_only": bool(_SCHEDULED_ONLY_RE.search(joined)),
    }
    for line_no, text, scope in code_lines:
      hints.extend(
          _check_line_rules(
              path,
              line_no,
              text,
              scope,
              flags,
              restore_by_scope.get(scope, False),
          )
      )
  return hints


def format_test_hints_markdown(hints):
  """Formats deterministic test-bloat hints as concise markdown for the Test Critic."""
  if not hints:
    return f"No deterministic test-bloat heuristics triggered on added `tests/` lines.\n\n{TEST_HINTS_SCOPE_NOTE}\n"
  lines = [
      "Deterministic pre-scan heuristics triggered on added `tests/` lines "
      "(verify each against full file context before keeping; drop false positives):",
      "",
  ]
  for h in hints:
    lines.append(f"- `{h['file']}:{h['line']}` (`{h['rule']}`): {h['message']}")
  lines += ["", TEST_HINTS_SCOPE_NOTE]
  return "\n".join(lines) + "\n"


def _sanitize_finding(raw):
  """Returns a finding dict with only the known fields and bounded string sizes, or None if unusable."""
  if not isinstance(raw, dict):
    return None
  finding = {}
  for key in FINDING_FIELDS:
    value = raw.get(key)
    if key == "line":
      if isinstance(value, str) and value.strip().isascii() and value.strip().isdigit():
        value = int(value.strip())
      if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        return None
    elif value is not None:
      value = str(value)[:MAX_FINDING_FIELD_CHARS]
    finding[key] = value
  if not finding["file"] or not finding["claim"]:
    return None
  if finding["severity"] not in FINDING_SEVERITIES:
    finding["severity"] = "medium"
  if finding["side"] not in ("RIGHT", "LEFT"):
    finding["side"] = "RIGHT"
  return finding


def extract_critic_findings(critic, response_text):
  """Extracts one Stage-1 critic's findings from its final `maxtext-critic-findings` block.

  Inspects only the last fenced block so a broken final block surfaces as `invalid` instead of silently falling back
  to an earlier draft block. Returns `{"critic", "status", "verdict", "findings", "dropped"}`, where `status` is
  `ok`, `missing` (no block), or `invalid` (final block did not parse); `dropped` counts malformed or over-cap items.
  """
  result = {
      "critic": critic,
      "status": "missing",
      "verdict": None,
      "findings": [],
      "dropped": 0,
  }
  blocks = CRITIC_FINDINGS_FENCE_RE.findall(response_text or "")
  if not blocks:
    return result
  result["status"] = "invalid"
  try:
    payload = json.loads(blocks[-1])
  except ValueError:
    return result
  if not isinstance(payload, dict) or not isinstance(payload.get("findings"), list):
    return result
  findings = [f for f in (_sanitize_finding(raw) for raw in payload["findings"]) if f]
  cap = CRITIC_MAX_FINDINGS.get(critic, 8)
  result.update(
      status="ok",
      verdict=str(payload.get("verdict") or "")[:MAX_FINDING_FIELD_CHARS] or None,
      findings=findings[:cap],
      dropped=len(payload["findings"]) - len(findings[:cap]),
  )
  return result


def format_fenced_critic_output(critic, response_text):
  """Extracts and re-emits a single critic's findings as a bounded fenced block for cross-job handoff.

  Returns `""` when no block was found, or a compact `maxtext-critic-findings` fenced JSON block (or invalid stub) so
  the isolated Stage-2 judge job can re-validate it from scratch with `collect-findings`.
  """
  entry = extract_critic_findings(critic, response_text)
  if entry["status"] == "missing":
    return ""
  if entry["status"] == "invalid":
    return "```json maxtext-critic-findings\n{}\n```"
  compact = {
      "critic": critic,
      "verdict": entry["verdict"],
      "findings": entry["findings"],
  }
  return f"```json maxtext-critic-findings\n{json.dumps(compact, separators=(',', ':'))}\n```"


def collect_findings(responses):
  """Builds the judge's `stage1_findings.json` payload from `{critic: response_text}`."""
  return {"critics": [extract_critic_findings(critic, text) for critic, text in responses.items()]}


def _parse_critic_env(spec):
  """Parses a `critic=ENV_VAR` argument."""
  critic, sep, env_name = spec.partition("=")
  if not sep or not critic or not env_name:
    raise argparse.ArgumentTypeError(f"expected critic=ENV_VAR, got {spec!r}")
  return critic, env_name


def main(argv=None):
  """CLI entrypoint for prompt-context preparation, test diff scanning, and critic findings collection."""
  parser = argparse.ArgumentParser(description="Prepare adversarial review prompt context.")
  sub = parser.add_subparsers(dest="cmd", required=True)

  p_mem = sub.add_parser(
      "prepare-memory",
      help="Render path-scoped memory and focus areas for changed files.",
  )
  p_mem.add_argument(
      "--files-json",
      required=True,
      help="JSON file containing list of changed paths.",
  )
  p_mem.add_argument("--memory-dir", default=DEFAULT_MEMORY_DIR)
  p_mem.add_argument("--guides-dir", default=DEFAULT_GUIDES_DIR)
  p_mem.add_argument("--out-memory", default=None)
  p_mem.add_argument("--out-do-not-flag", default=None)
  p_mem.add_argument(
      "--out-focus-areas",
      default=None,
      help="Focus-area guides matching changed paths.",
  )
  p_mem.add_argument(
      "--out-test-focus-areas",
      default=None,
      help="testing.md plus the focus-area guides matching changed tests/ paths (e.g., m3.md for tests/unit/m3/).",
  )
  p_mem.add_argument(
      "--exclude-tests",
      action="store_true",
      help="Exclude tests/ paths when rendering --out-memory and --out-focus-areas (for Code Critic).",
  )

  p_scan = sub.add_parser("scan-tests", help="Run deterministic test-bloat scan on a unified diff.")
  p_scan.add_argument("--diff-file", required=True, help="Unified diff file path (or - for stdin).")
  p_scan.add_argument("--out-md", required=True)
  p_scan.add_argument("--out-json", default=None)

  p_collect = sub.add_parser("collect-findings", help="Extract Stage-1 critic findings from model responses.")
  p_collect.add_argument(
      "--critic-env",
      type=_parse_critic_env,
      action="append",
      required=True,
      help="critic=ENV_VAR naming the environment variable that holds that critic's response.",
  )
  p_collect.add_argument("--out-json", required=True)

  p_extract = sub.add_parser(
      "extract-critic-output",
      help="Extract and bound one critic's fenced findings block for cross-job GITHUB_OUTPUT handoff.",
  )
  p_extract.add_argument("--critic", required=True)
  p_extract.add_argument("--env-var", required=True)
  p_extract.add_argument("--out-file", required=True)

  args = parser.parse_args(argv)
  if args.cmd == "prepare-memory":
    with open(args.files_json, encoding="utf-8") as f:
      paths = json.load(f)
    if not isinstance(paths, list):
      raise ValueError(f"--files-json must contain a JSON list of path strings, got {type(paths).__name__}")
    code_paths = [p for p in paths if not _is_test_path(p)] if args.exclude_tests else paths
    if args.out_memory:
      with open(args.out_memory, "w", encoding="utf-8") as f:
        f.write(render_memory(code_paths, memory_dir=args.memory_dir))
    if args.out_do_not_flag:
      with open(args.out_do_not_flag, "w", encoding="utf-8") as f:
        f.write(render_do_not_flag(memory_dir=args.memory_dir))
    if args.out_focus_areas:
      with open(args.out_focus_areas, "w", encoding="utf-8") as f:
        f.write(render_focus_guides(code_paths, guides_dir=args.guides_dir))
    if args.out_test_focus_areas:
      test_paths = [p for p in paths if _is_test_path(p)]
      with open(args.out_test_focus_areas, "w", encoding="utf-8") as f:
        f.write(render_focus_guides(test_paths, guides_dir=args.guides_dir, always=(TESTING_GUIDE,)))
    print(f"Memory slices: {select_memory_files(code_paths)}")
    print(f"Focus-area guides: {select_focus_guides(code_paths, guides_dir=args.guides_dir)}")
  elif args.cmd == "scan-tests":
    if args.diff_file == "-":
      diff_text = sys.stdin.read()
    else:
      with open(args.diff_file, encoding="utf-8", errors="replace") as f:
        diff_text = f.read()
    hints = scan_test_diff_for_bloat(diff_text)
    with open(args.out_md, "w", encoding="utf-8") as f:
      f.write(format_test_hints_markdown(hints))
    if args.out_json:
      with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(hints, f, indent=2)
    print(f"Test-bloat hints: {len(hints)}")
  elif args.cmd == "collect-findings":
    payload = collect_findings({critic: os.environ.get(env_name, "") for critic, env_name in args.critic_env})
    with open(args.out_json, "w", encoding="utf-8") as f:
      json.dump(payload, f, indent=2)
    for entry in payload["critics"]:
      print(
          f"Critic {entry['critic']}: {entry['status']}, {len(entry['findings'])} finding(s), {entry['dropped']} dropped"
      )
    incomplete = [entry["critic"] for entry in payload["critics"] if entry["status"] != "ok"]
    # Lets the workflow fail the run after the judge posts when a critic produced no usable findings.
    output_path = os.environ.get("GITHUB_OUTPUT")
    if output_path:
      with open(output_path, "a", encoding="utf-8") as f:
        f.write(f"incomplete_critics={','.join(incomplete)}\n")
    if len(incomplete) == len(payload["critics"]):
      print("::error::No Stage-1 critic produced a parsable maxtext-critic-findings block.")
      return 1
    if incomplete:
      print(f"::warning::Stage-1 critic(s) without usable findings: {', '.join(incomplete)}.")
  elif args.cmd == "extract-critic-output":
    fenced = format_fenced_critic_output(args.critic, os.environ.get(args.env_var, ""))
    with open(args.out_file, "w", encoding="utf-8") as f:
      f.write(fenced)
  return 0


if __name__ == "__main__":
  sys.exit(main())
