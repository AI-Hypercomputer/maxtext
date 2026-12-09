# Copyright 2023–2026 Google LLC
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
"""Auto-discover a HuggingFace counterpart for one MaxText module and init a Lean run.

Example:
  python3 tools/lean_verify/auto_config.py \
    --mt src/maxtext/models/qwen3.py:Qwen3OmniMoeVisionPatchMerger \
    --run-dir /tmp/lean_run_merger
"""

import argparse
import ast
import importlib.util
import json
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
  sys.path.insert(0, HERE)

from lib import ltv  # pylint: disable=wrong-import-position

# Common architectural suffix aliases between MaxText and HuggingFace Transformers.
_SUFFIX_ALIASES = {
    "visionencoder": ("visionmodel", "visiontransformer", "visionencoder"),
    "visionmodel": ("visionmodel", "visionencoder"),
    "decoderlayer": ("decoderlayer",),
    "attention": ("attention",),
    "mlpblock": ("mlp",),
    "mlp": ("mlp",),
}


def parse_spec(spec: str) -> tuple[str, str]:
  """Parse '<path>:<symbol>' into (path, symbol)."""
  if ":" not in spec:
    raise ValueError(f"Expected '<file_path>:<symbol>', got: {spec!r}")
  path, symbol = spec.rsplit(":", 1)
  path, symbol = path.strip(), symbol.strip()
  if not path or not symbol:
    raise ValueError(f"Both file path and symbol are required, got: {spec!r}")
  return path, symbol


def find_symbol_span(file_path: str, symbol: str) -> tuple[int, int]:
  """Return 1-based (start_line, end_line) of top-level class/def `symbol`."""
  with open(file_path, encoding="utf-8") as f:
    src = f.read()
  tree = ast.parse(src, filename=file_path)
  for node in tree.body:
    if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
      if node.name == symbol:
        return node.lineno, getattr(node, "end_lineno", node.lineno)
  raise LookupError(f"Symbol {symbol!r} not found as top-level class/def in {file_path}")


def list_top_level_symbols(file_path: str) -> list[tuple[str, int, int]]:
  """Return [(name, start_line, end_line)] for top-level classes and functions."""
  with open(file_path, encoding="utf-8", errors="replace") as f:
    src = f.read()
  try:
    tree = ast.parse(src, filename=file_path)
  except SyntaxError:
    return []
  out = []
  for node in tree.body:
    if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
      out.append((node.name, node.lineno, getattr(node, "end_lineno", node.lineno)))
  return out


def _split_camel(name: str) -> list[str]:
  """Split CamelCase / snake_case identifier into lowercase tokens."""
  parts = re.findall(r"[A-Z]+(?=[A-Z][a-z]|\d|$)|[A-Z]?[a-z]+|\d+", name)
  return [p.lower() for p in parts if p]


def _strip_model_prefix(symbol: str, family_stem: str) -> str:
  """Strip leading model-family tokens (e.g. Qwen3OmniMoe) to get the role suffix."""
  tokens = _split_camel(symbol)
  fam_tokens = set(_split_camel(family_stem)) | {"omni", "moe", "vl", "m3", "v2", "v3", "text"}
  idx = 0
  while idx < len(tokens) and (tokens[idx] in fam_tokens or tokens[idx].isdigit()):
    idx += 1
  if idx < len(tokens):
    return "".join(tokens[idx:])
  return "".join(tokens)


def find_transformers_root(explicit_root: str | None = None) -> str:
  """Locate the installed `transformers` package root (without importing torch)."""
  if explicit_root:
    root = os.path.abspath(explicit_root)
    if os.path.isdir(os.path.join(root, "models")):
      return root
    nested = os.path.join(root, "src", "transformers")
    if os.path.isdir(os.path.join(nested, "models")):
      return nested
    raise FileNotFoundError(f"Could not find transformers 'models/' under {explicit_root}")

  spec = importlib.util.find_spec("transformers")
  if spec and spec.origin:
    root = os.path.dirname(os.path.abspath(spec.origin))
    if os.path.isdir(os.path.join(root, "models")):
      return root
  raise FileNotFoundError(
      "Could not locate installed 'transformers' package. "
      "Run with your ML virtualenv Python or pass --hf-root /path/to/transformers."
  )


def _candidate_hf_model_dirs(hf_root: str, mt_rel_path: str, mt_symbol: str) -> list[str]:
  """Rank `transformers/models/<family>` subdirectories matching the MaxText file/symbol."""
  models_dir = os.path.join(hf_root, "models")
  stem = os.path.splitext(os.path.basename(mt_rel_path))[0].lower()
  sym_lower = mt_symbol.lower()
  is_vision = "vision" in sym_lower or "vl" in sym_lower or "patch" in sym_lower

  candidates = []
  for entry in sorted(os.listdir(models_dir)):
    full = os.path.join(models_dir, entry)
    if not os.path.isdir(full):
      continue
    score = 0
    if entry == stem:
      score += 50
    elif entry.startswith(stem + "_") or stem.startswith(entry + "_"):
      score += 40
    elif stem in entry or entry in stem:
      score += 20
    if is_vision and ("vl" in entry or "vision" in entry or "omni" in entry):
      score += 25
      if entry == f"{stem}_vl":
        score += 15
    elif not is_vision and entry == stem:
      score += 20
    if score > 0:
      candidates.append((score, entry))

  candidates.sort(key=lambda x: (-x[0], x[1]))
  return [os.path.join(models_dir, entry) for _, entry in candidates[:12]]


def discover_hf_counterpart(
    hf_root: str,
    mt_rel_path: str,
    mt_symbol: str,
) -> tuple[str, str, tuple[int, int]]:
  """Find the best matching (hf_rel_path, hf_symbol, (start, end)) under `hf_root`."""
  stem = os.path.splitext(os.path.basename(mt_rel_path))[0].lower()
  mt_suffix = _strip_model_prefix(mt_symbol, stem)
  mt_tokens = set(_split_camel(mt_suffix))
  alias_targets = set(_SUFFIX_ALIASES.get(mt_suffix, (mt_suffix,)))

  best: tuple[int, str, str, tuple[int, int]] | None = None
  dirs = _candidate_hf_model_dirs(hf_root, mt_rel_path, mt_symbol)
  for dir_rank, mdir in enumerate(dirs):
    for fname in sorted(os.listdir(mdir)):
      if not (fname.startswith("modeling_") and fname.endswith(".py")):
        continue
      fpath = os.path.join(mdir, fname)
      rel = os.path.relpath(fpath, hf_root).replace(os.sep, "/")
      for name, start, end in list_top_level_symbols(fpath):
        hf_suffix = _strip_model_prefix(name, os.path.basename(mdir))
        score = 0
        if name == mt_symbol:
          score = 200
        elif hf_suffix == mt_suffix and mt_suffix:
          score = 150
        elif hf_suffix in alias_targets:
          score = 130
        else:
          hf_tokens = set(_split_camel(hf_suffix))
          overlap = len(mt_tokens & hf_tokens)
          if overlap > 0:
            score = 40 * overlap - 5 * abs(len(mt_tokens) - len(hf_tokens))
        if score <= 0:
          continue
        # Mild preference for higher-ranked model directory (e.g. qwen3_vl before qwen3_vl_moe).
        total = score - dir_rank * 2
        if best is None or total > best[0]:  # pylint: disable=unsubscriptable-object
          best = (total, rel, name, (start, end))

  if best is None:
    raise LookupError(
        f"Could not auto-discover a HuggingFace counterpart for {mt_rel_path}:{mt_symbol} "
        f"under {hf_root}. Pass --hf <rel_path>:<symbol> explicitly."
    )
  return best[1], best[2], best[3]


def _extra_hf_helpers(hf_root: str, hf_rel_path: str, hf_symbol: str) -> list[str]:
  """Include small directly-imported HF helpers (e.g. vision_utils.py) when relevant."""
  extras = []
  fpath = os.path.join(hf_root, hf_rel_path)
  try:
    with open(fpath, encoding="utf-8", errors="replace") as f:
      text = f.read()
  except OSError:
    return extras
  if "vision" in hf_symbol.lower() and "vision_utils" in text:
    cand = "vision_utils.py"
    if os.path.isfile(os.path.join(hf_root, cand)):
      extras.append(cand)
  return extras


def _git_head_sha(repo_dir: str) -> str:
  """Return HEAD commit SHA if `repo_dir` is a git checkout, else 'local'."""
  try:
    out = subprocess.run(
        ["git", "-C", repo_dir, "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
        timeout=10,
    ).stdout.strip()
    return out or "local"
  except (subprocess.SubprocessError, OSError):
    return "local"


def build_run_config(
    maxtext_root: str,
    mt_rel_path: str,
    mt_symbol: str,
    mt_span: tuple[int, int],
    hf_root: str,
    hf_rel_path: str,
    hf_symbol: str,
    hf_span: tuple[int, int],
) -> tuple[dict, dict]:
  """Build `(run_config, stage_notes)` dicts for `driver.py init`."""
  mt_abs = os.path.join(maxtext_root, mt_rel_path)
  hf_abs = os.path.join(hf_root, hf_rel_path)
  mt_commit = _git_head_sha(maxtext_root)
  hf_commit = _git_head_sha(hf_root)

  sources = [
      {
          "side": "mt",
          "repo": "AI-Hypercomputer/maxtext",
          "commit": mt_commit,
          "path": mt_rel_path,
          "blob": ltv.git_blob_sha(mt_abs),
      },
      {
          "side": "hf",
          "repo": "huggingface/transformers",
          "commit": hf_commit,
          "path": hf_rel_path,
          "blob": ltv.git_blob_sha(hf_abs),
      },
  ]
  for extra in _extra_hf_helpers(hf_root, hf_rel_path, hf_symbol):
    sources.append(
        {
            "side": "hf",
            "repo": "huggingface/transformers",
            "commit": hf_commit,
            "path": extra,
            "blob": ltv.git_blob_sha(os.path.join(hf_root, extra)),
        }
    )

  run_config = {
      "model": f"{os.path.splitext(os.path.basename(mt_rel_path))[0]}_{mt_symbol}",
      "source_dirs": {
          "mt": os.path.abspath(maxtext_root),
          "hf": os.path.abspath(hf_root),
      },
      "sources": sources,
      "blind_patterns": {
          "hf": ["transformers", "modeling_", "vision_utils"],
          "mt": ["src/maxtext/"],
      },
      "replay_mode": "live",
  }

  stage_notes = {
      "scope": (
          f"Single-module verification target:\n"
          f"- MaxText: `{mt_rel_path}` -> `{mt_symbol}` (lines {mt_span[0]}-{mt_span[1]})\n"
          f"- HuggingFace: `{hf_rel_path}` -> `{hf_symbol}` (lines {hf_span[0]}-{hf_span[1]})\n"
          f"Scope strictly to this module (and any directly called helper in the pinned sources). "
          f"Other modules in the file are out of scope."
      ),
  }
  return run_config, stage_notes


def main(argv: list[str] | None = None) -> int:
  """CLI entrypoint."""
  ap = argparse.ArgumentParser(
      description="Auto-discover HF counterpart for a local MaxText module and initialize a Lean verification run."
  )
  ap.add_argument(
      "--mt",
      required=True,
      help="MaxText target as '<path>:<Symbol>' (e.g. src/maxtext/models/qwen3.py:Qwen3DecoderLayer)",
  )
  ap.add_argument(
      "--hf",
      default=None,
      help="Optional explicit HF target '<rel_path>:<Symbol>' (auto-discovered if omitted)",
  )
  ap.add_argument(
      "--maxtext-root",
      default=".",
      help="Path to local MaxText checkout (default: current directory)",
  )
  ap.add_argument(
      "--hf-root",
      default=None,
      help="Path to transformers package or repo root (default: auto-detected from Python env)",
  )
  ap.add_argument(
      "--run-dir",
      required=True,
      help="Output directory for the initialized Lean verification run",
  )
  ap.add_argument(
      "--lean",
      default=os.environ.get("LEAN"),
      help="Path to the lean 4.35.0 binary (or set LEAN env var)",
  )
  ap.add_argument(
      "--no-init",
      action="store_true",
      help="Only write run_config.json and stage_notes.json without calling driver.py init",
  )
  args = ap.parse_args(argv)

  maxtext_root = os.path.abspath(args.maxtext_root)
  mt_path_arg, mt_symbol = parse_spec(args.mt)
  mt_abs = mt_path_arg if os.path.isabs(mt_path_arg) else os.path.join(maxtext_root, mt_path_arg)
  if not os.path.isfile(mt_abs):
    raise FileNotFoundError(f"MaxText source file not found: {mt_abs}")
  mt_rel = os.path.relpath(mt_abs, maxtext_root).replace(os.sep, "/")
  mt_span = find_symbol_span(mt_abs, mt_symbol)

  hf_root = find_transformers_root(args.hf_root)
  if args.hf:
    hf_rel, hf_symbol = parse_spec(args.hf)
    hf_abs = os.path.join(hf_root, hf_rel)
    if not os.path.isfile(hf_abs):
      raise FileNotFoundError(f"HuggingFace source file not found: {hf_abs}")
    hf_span = find_symbol_span(hf_abs, hf_symbol)
  else:
    hf_rel, hf_symbol, hf_span = discover_hf_counterpart(hf_root, mt_rel, mt_symbol)

  run_cfg, stage_notes = build_run_config(
      maxtext_root=maxtext_root,
      mt_rel_path=mt_rel,
      mt_symbol=mt_symbol,
      mt_span=mt_span,
      hf_root=hf_root,
      hf_rel_path=hf_rel,
      hf_symbol=hf_symbol,
      hf_span=hf_span,
  )

  run_dir = os.path.abspath(args.run_dir)
  cfg_dir = run_dir + ".cfg"
  os.makedirs(cfg_dir, exist_ok=True)
  cfg_path = os.path.join(cfg_dir, "run_config.json")
  notes_path = os.path.join(cfg_dir, "stage_notes.json")
  with open(cfg_path, "w", encoding="utf-8") as f:
    json.dump(run_cfg, f, indent=2)
    f.write("\n")
  with open(notes_path, "w", encoding="utf-8") as f:
    json.dump(stage_notes, f, indent=2)
    f.write("\n")

  print(f"MaxText target : {mt_rel}:{mt_symbol} (lines {mt_span[0]}-{mt_span[1]})")
  print(f"HF counterpart : {hf_rel}:{hf_symbol} (lines {hf_span[0]}-{hf_span[1]})")
  print(f"Config written : {cfg_path}")

  if not args.no_init:
    driver = os.path.join(HERE, "workflow", "driver.py")
    cmd = [
        sys.executable,
        driver,
        "init",
        "--config",
        cfg_path,
        "--run-dir",
        run_dir,
        "--stage-notes",
        notes_path,
    ]
    if args.lean:
      cmd.extend(["--lean", args.lean])
    subprocess.run(cmd, check=True)
    print(f"Run initialized: {run_dir}")
    print(f"Next step      : python3 {os.path.relpath(driver, maxtext_root)} next --run {run_dir}")
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
