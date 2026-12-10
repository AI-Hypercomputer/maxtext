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

"""Shrinking-allowlist guard against new private Tokamax or vendored Splash imports."""

import ast
import importlib.util
import os
import pathlib
import re
import types
import unittest

import pytest

pytestmark = pytest.mark.cpu_only

_EXCLUDED_PREFIXES = ("experimental/tpu8_internal/",)
_VENDORED_SPLASH_PREFIX = "kernels/tokamax_splash_attention/"

_PRIVATE_TOKAMAX_STR_RE = re.compile(r"tokamax\._src(?:\.[A-Za-z0-9_]+)*")
_VENDORED_SPLASH_STR_RE = re.compile(r"(?:[A-Za-z0-9_.]*\.)?kernels\.tokamax_splash_attention(?:\.[A-Za-z0-9_]+)*")

# Shrinking allowlist of `src/maxtext/` files importing `tokamax._src.*`.
# Migrate callers to public `tokamax` / `tokamax.ops` APIs and remove entries.
_PRIVATE_TOKAMAX_ALLOWLIST = types.MappingProxyType(
    {
        "experimental/lineage/dsv3_mla.py": ("Lineage MLA uses private tokamax._src.ops.splash_attention masks."),
        "experimental/lineage/splash_attention_kernel.py": (
            "Lineage splash kernel uses private tokamax._src.ops.splash_attention."
        ),
        "experimental/lineage/tokamax_splash_attention_kernel.py": (
            "Lineage tokamax splash adapter uses private" " tokamax._src.ops.splash_attention."
        ),
        "experimental/mpmd/jax/deepseek/attention.py": (
            "MPMD DeepSeek attention dynamically imports private" " tokamax._src.ops.splash_attention."
        ),
        "experimental/mpmd/jax/gpu_kernels.py": (
            "MPMD Blackwell Mosaic GPU grouped matmul kernels import private"
            " tokamax._src.mosaic_gpu and pallas_mosaic_gpu_common."
        ),
        "kernels/attention/tokamax_gdn.py": (
            "GDN CP wrapper awaits public export of ContextParallelMetadata from" " tokamax._src.ops.kda."
        ),
        "kernels/megablox/ops.py": (
            "Megablox GMM v2 needs shard_map, custom VJP, and fusion hooks not yet" " exposed in public V2RaggedDot."
        ),
        "layers/attention_kda.py": "KDA layer imports tokamax._src.ops.kda.base.",
        "layers/attention_op.py": (
            "AttentionOp retains private tokamax._src fallbacks until public" " Splash/Attention APIs cover all paths."
        ),
        "m3/models/glm5_3_flash/modeling_glm5_3_flash.py": ("GLM-5.3 Flash imports tokamax._src.ops.kda directly."),
        "m3/models/wan/transformer_wan.py": ("Wan transformer imports private tokamax._src splash masks."),
        "m3/models/wan/utils_wan.py": ("Wan utils import private tokamax._src splash kernel."),
    }
)

# Shrinking allowlist of `src/maxtext/` callers (outside
# `kernels/tokamax_splash_attention/`) that still import the vendored
# `maxtext.kernels.tokamax_splash_attention` package.
_VENDORED_SPLASH_ALLOWLIST = types.MappingProxyType(
    {
        "kernels/attention/jax_ring_attention.py": (
            "Ring attention still uses vendored" " maxtext.kernels.tokamax_splash_attention."
        ),
        "kernels/attention/tokamax_ring_attention.py": (
            "Tokamax ring attention still uses vendored" " maxtext.kernels.tokamax_splash_attention."
        ),
        "m3/core/kernels.py": ("M3 KernelBackend.SPLASH uses vendored" " maxtext.kernels.tokamax_splash_attention."),
        "m3/models/qwen3_8_flash_next/modeling_qwen3_8_flash_next.py": (
            "Qwen3.8 Flash Next awaits migration to tokamax.ops.splash_attention."
        ),
        "models/weaver.py": ("Weaver still imports vendored" " maxtext.kernels.tokamax_splash_attention."),
    }
)


def _find_src_root() -> pathlib.Path:
  """Returns `src/maxtext` across checkouts, runfiles, and wheels."""
  # Use abspath (not resolve) so Blaze runfiles keep sibling data directories.
  for base_file in (
      pathlib.Path(os.path.abspath(__file__)),
      pathlib.Path(__file__).resolve(),
  ):
    repo_src = base_file.parents[2] / "src" / "maxtext"
    if repo_src.is_dir():
      return repo_src
  spec = importlib.util.find_spec("maxtext")
  if spec is not None and spec.submodule_search_locations:
    for location in spec.submodule_search_locations:
      candidate = pathlib.Path(location)
      nested_src = candidate / "src" / "maxtext"
      if nested_src.is_dir():
        return nested_src
      if candidate.is_dir():
        return candidate
  raise FileNotFoundError("Could not locate `src/maxtext` directory or installed `maxtext` package.")


def _docstring_node_ids(tree: ast.AST) -> set[int]:
  """Returns AST node IDs of module, class, and function docstrings."""
  ids: set[int] = set()
  for node in ast.walk(tree):
    if (
        isinstance(
            node,
            (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef),
        )
        and node.body
    ):
      first = node.body[0]
      if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) and isinstance(first.value.value, str):
        ids.add(id(first.value))
  return ids


def _is_private_tokamax_module(name: str) -> bool:
  return name == "tokamax._src" or name.startswith("tokamax._src.")


def _is_vendored_splash_module(name: str) -> bool:
  for prefix in (
      "maxtext.kernels.tokamax_splash_attention",
      "maxtext.src.maxtext.kernels.tokamax_splash_attention",
  ):
    if name == prefix or name.startswith(f"{prefix}."):
      return True
  return False


def _resolve_import_from(node: ast.ImportFrom, rel_path: str) -> str:
  """Resolves absolute or relative `ImportFrom.module` against `maxtext.<rel_path>`."""
  mod = node.module or ""
  if node.level == 0:
    return mod
  pkg_parts = ["maxtext", *pathlib.PurePosixPath(rel_path).parts[:-1]]
  base_len = len(pkg_parts) - node.level + 1
  if base_len <= 0:
    return mod
  base = ".".join(pkg_parts[:base_len])
  return f"{base}.{mod}".strip(".")


def find_private_tokamax_references(source: str, rel_path: str) -> tuple[list[str], list[str]]:
  """Returns `(private_tokamax_hits, vendored_splash_hits)` found via AST inspection."""
  tree = ast.parse(source, filename=rel_path)
  docstring_ids = _docstring_node_ids(tree)
  skip_vendored_splash = rel_path.startswith(_VENDORED_SPLASH_PREFIX)

  private_hits: list[tuple[int, str]] = []
  vendored_hits: list[tuple[int, str]] = []

  for node in ast.walk(tree):
    if isinstance(node, ast.Import):
      for alias in node.names:
        if _is_private_tokamax_module(alias.name):
          private_hits.append((node.lineno, f"L{node.lineno}: import {alias.name}"))
        if not skip_vendored_splash and _is_vendored_splash_module(alias.name):
          vendored_hits.append((node.lineno, f"L{node.lineno}: import {alias.name}"))
    elif isinstance(node, ast.ImportFrom):
      resolved = _resolve_import_from(node, rel_path)
      if _is_private_tokamax_module(resolved):
        private_hits.append((node.lineno, f"L{node.lineno}: from {resolved} import ..."))
      else:
        for alias in node.names:
          target = f"{resolved}.{alias.name}".strip(".")
          if _is_private_tokamax_module(target):
            private_hits.append(
                (
                    node.lineno,
                    f"L{node.lineno}: from {resolved} import {alias.name}",
                )
            )
      if not skip_vendored_splash:
        if _is_vendored_splash_module(resolved):
          vendored_hits.append((node.lineno, f"L{node.lineno}: from {resolved} import ..."))
        else:
          for alias in node.names:
            target = f"{resolved}.{alias.name}".strip(".")
            if _is_vendored_splash_module(target):
              vendored_hits.append(
                  (
                      node.lineno,
                      f"L{node.lineno}: from {resolved} import {alias.name}",
                  )
              )
    elif isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in docstring_ids:
      if _PRIVATE_TOKAMAX_STR_RE.fullmatch(node.value):
        private_hits.append((node.lineno, f"L{node.lineno}: {node.value!r}"))
      if not skip_vendored_splash and _VENDORED_SPLASH_STR_RE.fullmatch(node.value):
        vendored_hits.append((node.lineno, f"L{node.lineno}: {node.value!r}"))

  private_hits.sort(key=lambda item: item[0])
  vendored_hits.sort(key=lambda item: item[0])
  return [msg for _, msg in private_hits], [msg for _, msg in vendored_hits]


def _scan_src_tree(
    src_root: pathlib.Path,
) -> tuple[dict[str, list[str]], dict[str, list[str]]]:
  """Scans Python files under `src_root` and returns hit maps for private Tokamax and vendored Splash."""
  private_by_file: dict[str, list[str]] = {}
  vendored_by_file: dict[str, list[str]] = {}
  for path in sorted(src_root.rglob("*.py")):
    rel_path = path.relative_to(src_root).as_posix()
    if any(rel_path.startswith(prefix) for prefix in _EXCLUDED_PREFIXES):
      continue
    source = path.read_text(encoding="utf-8")
    private_hits, vendored_hits = find_private_tokamax_references(source, rel_path)
    if private_hits:
      private_by_file[rel_path] = private_hits
    if vendored_hits:
      vendored_by_file[rel_path] = vendored_hits
  return private_by_file, vendored_by_file


class TokamaxPublicApiTest(unittest.TestCase):
  """Enforces the shrinking allowlist for private Tokamax and vendored Splash imports."""

  def test_detector_catches_private_tokamax_and_vendored_splash_imports(self):
    piper_prefixed = "from " + "maxtext.src.maxtext." + "kernels.tokamax_splash_attention import base\n"
    positive_samples = [
        (
            "models/example.py",
            "import tokamax._src.ops.splash_attention\n",
            True,
            False,
        ),
        (
            "models/example.py",
            "from tokamax._src.ops.gmm_v2 import gmm_v2\n",
            True,
            False,
        ),
        ("models/example.py", "from tokamax import _src\n", True, False),
        (
            "models/example.py",
            ("import" ' importlib\nimportlib.import_module("tokamax._src.ops.kda")\n'),
            True,
            False,
        ),
        (
            "models/example.py",
            'for m in ("tokamax._src.ops.kda",):\n  pass\n',
            True,
            False,
        ),
        (
            "models/example.py",
            ("from " + "maxtext.kernels.tokamax_splash_attention" + " import splash_attention_kernel\n"),
            False,
            True,
        ),
        ("models/example.py", piper_prefixed, False, True),
        (
            "kernels/attention/example.py",
            "from ..tokamax_splash_attention import base\n",
            False,
            True,
        ),
        (
            "m3/core/example.py",
            'pkg = f"{root}.kernels.tokamax_splash_attention"\n',
            False,
            True,
        ),
    ]
    for rel_path, source, expect_private, expect_vendored in positive_samples:
      private_hits, vendored_hits = find_private_tokamax_references(source, rel_path)
      if expect_private:
        self.assertTrue(
            private_hits,
            f"Expected private tokamax hit in {rel_path}:\n{source}",
        )
      else:
        self.assertFalse(
            private_hits,
            f"Unexpected private tokamax hit in {rel_path}: {private_hits}",
        )
      if expect_vendored:
        self.assertTrue(
            vendored_hits,
            f"Expected vendored splash hit in {rel_path}:\n{source}",
        )
      else:
        self.assertFalse(
            vendored_hits,
            f"Unexpected vendored splash hit in {rel_path}: {vendored_hits}",
        )

    negative_samples = [
        (
            "models/public.py",
            (
                '"""Mentions tokamax._src.ops.splash_attention and'
                ' maxtext.kernels.tokamax_splash_attention."""\nimport'
                " tokamax\nfrom tokamax.ops import op_fusion, splash_attention,"
                ' tpu\nraise ImportError("requires'
                ' `tokamax._src.ops.kda.ContextParallelMetadata`.")\n'
            ),
        ),
        (
            "kernels/tokamax_splash_attention/base.py",
            ("from " + "maxtext.kernels.tokamax_splash_attention" + " import splash_attention_mask_info\n"),
        ),
    ]
    for rel_path, source in negative_samples:
      private_hits, vendored_hits = find_private_tokamax_references(source, rel_path)
      self.assertEqual(
          private_hits,
          [],
          f"Unexpected private tokamax hits in {rel_path}: {private_hits}",
      )
      self.assertEqual(
          vendored_hits,
          [],
          f"Unexpected vendored splash hits in {rel_path}: {vendored_hits}",
      )

    # Private `tokamax._src` imports must still fail inside vendored Splash.
    private_in_vendored, vendored_in_vendored = find_private_tokamax_references(
        "from tokamax._src.ops.splash_attention import base\n",
        "kernels/tokamax_splash_attention/base.py",
    )
    self.assertTrue(private_in_vendored)
    self.assertEqual(vendored_in_vendored, [])

  def test_no_unallowlisted_private_tokamax_imports(self):
    src_root = _find_src_root()
    private_by_file, _ = _scan_src_tree(src_root)

    unallowlisted = {path: hits for path, hits in private_by_file.items() if path not in _PRIVATE_TOKAMAX_ALLOWLIST}
    self.assertEqual(
        unallowlisted,
        {},
        "New private `tokamax._src` imports found; use public `tokamax` /"
        " `tokamax.ops` / `tokamax.ops.tpu` APIs (or document the missing"
        " public-API capability and add the file to"
        f" `_PRIVATE_TOKAMAX_ALLOWLIST` in {pathlib.Path(__file__).name}):\n"
        + "\n".join(f"  {path}: {', '.join(hits)}" for path, hits in sorted(unallowlisted.items())),
    )

    stale = sorted(path for path in _PRIVATE_TOKAMAX_ALLOWLIST if path not in private_by_file)
    self.assertEqual(
        stale,
        [],
        "Remove migrated or deleted file(s) from `_PRIVATE_TOKAMAX_ALLOWLIST`"
        f" in {pathlib.Path(__file__).name}: {stale}",
    )

  def test_no_unallowlisted_vendored_splash_callers(self):
    src_root = _find_src_root()
    _, vendored_by_file = _scan_src_tree(src_root)

    unallowlisted = {path: hits for path, hits in vendored_by_file.items() if path not in _VENDORED_SPLASH_ALLOWLIST}
    self.assertEqual(
        unallowlisted,
        {},
        "New callers of vendored `maxtext.kernels.tokamax_splash_attention`"
        " found; use public `tokamax.ops.splash_attention` or"
        " `tokamax.ops.tpu.SplashAttention` instead:\n"
        + "\n".join(f"  {path}: {', '.join(hits)}" for path, hits in sorted(unallowlisted.items())),
    )

    stale = sorted(path for path in _VENDORED_SPLASH_ALLOWLIST if path not in vendored_by_file)
    self.assertEqual(
        stale,
        [],
        "Remove migrated or deleted file(s) from `_VENDORED_SPLASH_ALLOWLIST`"
        f" in {pathlib.Path(__file__).name}: {stale}",
    )


if __name__ == "__main__":
  unittest.main()
