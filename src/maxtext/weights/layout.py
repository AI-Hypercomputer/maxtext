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

"""Metadata for one side of a weight conversion: weight names, shapes, dtypes, and sharding."""

from collections.abc import Iterator, Mapping
import dataclasses
import enum
from typing import Any

from flax import nnx
import jax
import numpy as np

# Wrapper levels around the model: `base` on the trainer (TunixMaxTextAdapter), `model` on the rollout.
_WRAPPER_ROOTS = frozenset({"base", "model"})
_NON_WEIGHT_PREFIXES = ("cache", "rngs", "intermediates")
_INFERENCE_ONLY_SEGMENTS = frozenset(
    {
        "cos_sin_cache",
        "fixed_routing_key",
        "hash_indices_table",
        "tpu_hash_indices_table",
    }
)
_COLLECTION_ROOTS = frozenset({"params", "MoEBiasVar", "Tid2EidVar"})
_EXTRA_WEIGHT_VAR_NAMES = frozenset({"MoEBiasVar", "Tid2EidVar"})

_WeightEntry = tuple[tuple[str | int, ...], str | None, Any]


class Names(enum.Enum):
  """Naming convention a layout's weight names follow."""

  MAXTEXT = "maxtext"
  HF = "hf"


@dataclasses.dataclass(frozen=True)
class LeafSpec:
  """Shape, dtype, and device sharding of one weight; `sharding` is None for host data."""

  shape: tuple[int, ...]
  dtype: np.dtype
  sharding: jax.sharding.Sharding | None = None


@dataclasses.dataclass(frozen=True)
class ScanInfo:
  """How decoder layers are stacked: `num_layers` in blocks of `cycle`, stacked on `scan_axis`."""

  num_layers: int
  cycle: int
  scan_axis: int


@dataclasses.dataclass(frozen=True)
class Layout:
  """One side of a conversion.

  Attributes:
    names: Naming convention of `leaves`.
    leaves: Weight name to spec as this side stores it, or None when the planner derives it.
    rules: Rules mapping the canonical (per-layer, unfused) layout to the stored layout.
    manifest: What the consumer says it expects, when it publishes that.
  """

  names: Names
  leaves: Mapping[str, LeafSpec] | None
  rules: tuple[Any, ...] = ()
  manifest: Mapping[str, LeafSpec] | None = None


def _format_maxtext_key(path: tuple[str | int, ...], collection: str | None) -> str:
  """Formats a stripped tree path and optional collection into a `-`-delimited MaxText key."""
  segs = list(path)
  if segs and segs[-1] == "value":
    segs.pop()
  if segs and str(segs[0]) in _COLLECTION_ROOTS:
    root = str(segs.pop(0))
    collection = collection or root
  collection = collection or "params"

  parts: list[str] = []
  for seg in segs:
    text = str(seg)
    if parts and text.isdigit():
      parts[-1] = f"{parts[-1]}_{text}"
    else:
      parts.append(text)
  return f"{collection}-{'-'.join(parts)}" if parts else collection


def _is_weight_path(path: tuple[str | int, ...]) -> bool:
  for part in path:
    for seg in str(part).split("."):
      clean = seg.lstrip("_")
      if clean in _INFERENCE_ONLY_SEGMENTS or clean.startswith(_NON_WEIGHT_PREFIXES):
        return False
  return True


def _walk_tree(node: Any, prefix: tuple[str | int, ...] = ()) -> Iterator[tuple[tuple[str | int, ...], Any]]:
  if isinstance(node, nnx.State):
    node = node.raw_mapping
  elif hasattr(node, "unfreeze"):
    node = node.unfreeze()
  if isinstance(node, Mapping):
    for key, value in node.items():
      yield from _walk_tree(value, prefix + (key,))
    return
  yield prefix, node


def _extract_weight_entries(tree: Any) -> list[_WeightEntry]:
  """Walks `tree`, drops non-weight paths/variables, and strips plain-dict trailing `value`."""
  entries: list[_WeightEntry] = []
  for path, leaf in _walk_tree(tree):
    if not _is_weight_path(path):
      continue
    if isinstance(leaf, nnx.Variable):
      if isinstance(leaf, nnx.Param):
        entries.append((path, "params", leaf.get_value()))
      elif (var_name := type(leaf).__name__) in _EXTRA_WEIGHT_VAR_NAMES:
        entries.append((path, var_name, leaf.get_value()))
      continue
    if len(path) > 1 and path[-1] == "value":
      path = path[:-1]
    entries.append((path, None, leaf))
  return entries


def flatten_leaves(tree: Any, *, names: Names = Names.MAXTEXT) -> dict[str, Any]:
  """Returns `{weight name: leaf}` for a trainer or rollout state.

  On `Names.MAXTEXT`, wrapper levels shared by every weight are stripped before formatting.
  On `Names.HF`, dotted names are preserved verbatim with zero wrapper stripping.
  Inference-only buffers, RNG state, caches, and non-weight NNX variables are dropped.
  """
  entries = _extract_weight_entries(tree)

  if names is Names.MAXTEXT:
    strip = 0
    while (
        entries
        and all(len(path) > strip + 1 for path, _, _ in entries)
        and len({path[strip] for path, _, _ in entries}) == 1
        and entries[0][0][strip] in _WRAPPER_ROOTS
    ):
      strip += 1
    return {_format_maxtext_key(path[strip:], collection): leaf for path, collection, leaf in entries}

  if names is Names.HF:
    result: dict[str, Any] = {}
    for path, _, leaf in entries:
      formatted = ".".join(str(part) for part in path)
      if formatted.endswith(".value") and len(formatted) > len(".value"):
        formatted = formatted[: -len(".value")]
      result[formatted] = leaf
    return result

  raise ValueError(f"Unsupported namespace: {names!r}")


def leaf_specs(tree: Any, *, names: Names = Names.MAXTEXT) -> dict[str, LeafSpec]:
  """Returns `{weight name: LeafSpec}` without reading any tensor value."""
  return {
      name: LeafSpec(tuple(leaf.shape), np.dtype(leaf.dtype), getattr(leaf, "sharding", None))
      for name, leaf in flatten_leaves(tree, names=names).items()
  }


def spec_mismatches(
    produced: Mapping[str, LeafSpec],
    expected: Mapping[str, LeafSpec],
) -> list[str]:
  """Compares produced vs. expected weight names, shapes, and exact dtypes, ignoring sharding."""
  problems: list[str] = []
  for name in sorted(set(expected) - set(produced)):
    exp = expected[name]
    problems.append(f"missing: {name} (expected shape={exp.shape}, dtype={exp.dtype})")
  for name in sorted(set(produced) - set(expected)):
    prod = produced[name]
    problems.append(f"unexpected: {name} (produced shape={prod.shape}, dtype={prod.dtype})")
  for name in sorted(set(produced) & set(expected)):
    prod = produced[name]
    exp = expected[name]
    shape_diff = prod.shape != exp.shape
    dtype_diff = np.dtype(prod.dtype) != np.dtype(exp.dtype)
    if shape_diff and dtype_diff:
      problems.append(
          f"shape/dtype mismatch: {name} (produced shape={prod.shape}, dtype={prod.dtype};"
          f" expected shape={exp.shape}, dtype={exp.dtype})"
      )
    elif shape_diff:
      problems.append(f"shape mismatch: {name} (produced {prod.shape}, expected {exp.shape})")
    elif dtype_diff:
      problems.append(f"dtype mismatch: {name} (produced {prod.dtype}, expected {exp.dtype})")
  return problems
