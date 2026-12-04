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

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping, Sequence
import dataclasses
import enum
import functools
import re
from typing import Any, TypeAlias

from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np

from maxtext.weights import ops
from maxtext.weights.errors import PlanError

# Wrapper levels around the model: `base` on the trainer (TunixMaxTextAdapter), `model` on the rollout.
_WRAPPER_ROOTS = frozenset({"base", "model"})
_NON_WEIGHT_PREFIXES = ("rngs", "intermediates")
_INFERENCE_ONLY_SEGMENTS = frozenset(
    {
        "cache",
        "cached_prefill_key",
        "cached_prefill_value",
        "cos_sin_cache",
        "fixed_routing_key",
        "hash_indices_table",
        "tpu_hash_indices_table",
    }
)
_COLLECTION_ROOTS = frozenset({"params", "MoEBiasVar", "Tid2EidVar"})
_EXTRA_WEIGHT_VAR_NAMES = frozenset({"MoEBiasVar", "Tid2EidVar"})

_WeightEntry = tuple[tuple[str | int, ...], str | None, Any]

ShardingAxisSpec: TypeAlias = str | Sequence[str] | None
DtypePolicy: TypeAlias = Callable[[tuple[str, ...], tuple[str, ...], np.dtype[Any]], np.dtype[Any] | None]

_REMAINDER_UNSCANNED_RE = re.compile(r"^decoder-layers_remainder-layers_(\d+)-(.+)$")
_SCANNED_SLOT_RE = re.compile(r"^decoder-layers-layers_(\d+)-(.+)$")


class Names(enum.Enum):
  """Naming convention a layout's weight names follow."""

  MAXTEXT = "maxtext"
  HF = "hf"


@dataclasses.dataclass(frozen=True)
class LeafSpec:
  """Shape, dtype, and device sharding of one weight; `sharding` is None for host data."""

  shape: tuple[int, ...]
  dtype: np.dtype[Any] | None
  sharding: jax.sharding.Sharding | None = None


@dataclasses.dataclass(frozen=True)
class LayoutRule:
  """Rule mapping canonical keys to stored keys (or vice versa after inversion)."""

  source_keys: tuple[str, ...]
  target_keys: tuple[str, ...]
  ops: tuple[ops.Op, ...] = ()
  sharding: tuple[ShardingAxisSpec, ...] | None = None


@dataclasses.dataclass(frozen=True)
class ScanInfo:
  """Metadata for 1- or 2-axis layer-scanned containers lowered into canonical->stored LayoutRules."""

  num_layers: int
  cycle: int = 1
  scan_axis: int = 1
  remainder_layers: int = 0
  unscanned_prefixes: tuple[str, ...] = ()
  axis0_collections: tuple[str, ...] = ("MoEBiasVar", "Tid2EidVar")

  def layout_rules(self, leaves: Mapping[str, LeafSpec]) -> tuple[LayoutRule, ...]:
    """Lowers scanned layer containers in `leaves` into canonical -> stored LayoutRules."""
    if self.num_layers <= 0 or self.cycle <= 0:
      raise PlanError("invalid_rule", [f"Invalid ScanInfo(num_layers={self.num_layers}, cycle={self.cycle})"])
    num_blocks = self.num_layers // self.cycle
    rem = self.remainder_layers if self.remainder_layers else (self.num_layers % self.cycle)
    out: list[LayoutRule] = []
    for key, spec in leaves.items():
      if self.unscanned_prefixes and key.startswith(self.unscanned_prefixes):
        continue
      out.extend(_scan_rules_for_leaf(key, spec, self, num_blocks, rem))
    return tuple(out)


def _scan_axis_1d(ndim: int, eff_scan_axis: int) -> int:
  return eff_scan_axis if ndim > eff_scan_axis else 0


def _local_layers_rules(
    key: str,
    collection: str,
    subkey: str,
    ndim: int,
    eff_scan_axis: int,
    cycle: int,
    num_blocks: int,
) -> list[LayoutRule]:
  """Lowers 2-axis `local_layers` into 2-stage linear single-use `__tmp__:` stack LayoutRules."""
  per_layer_rank = ndim - 2
  if per_layer_rank < 0:
    raise PlanError("invalid_rule", [f"2-axis local_layers leaf {key!r} has rank {ndim} < 2"])
  inner_slot = eff_scan_axis if (per_layer_rank + 1) > eff_scan_axis else 0
  block_axis = eff_scan_axis if (per_layer_rank + 2) > eff_scan_axis else 0
  slot_axis = inner_slot + (1 if block_axis <= inner_slot else 0)
  stage1_block_axis = block_axis - (1 if slot_axis < block_axis else 0)

  stage1_rules: list[LayoutRule] = []
  tmp_keys: list[str] = []
  for slot in range(cycle - 1):
    src_keys = tuple(f"{collection}-decoder-layers_{b * cycle + slot}-{subkey}" for b in range(num_blocks))
    tmp_key = f"{ops.TMP_KEY_PREFIX}{key}:slot_{slot}"
    tmp_keys.append(tmp_key)
    stage1_rules.append(LayoutRule(src_keys, (tmp_key,), ({"stack": {"axis": stage1_block_axis}},), sharding=None))
  stage2 = LayoutRule(tuple(tmp_keys), (key,), ({"stack": {"axis": slot_axis}},), sharding=None)
  return [*stage1_rules, stage2]


def _scan_rules_for_leaf(
    key: str,
    spec: LeafSpec,
    scan: ScanInfo,
    num_blocks: int,
    rem: int,
) -> list[LayoutRule]:
  """Returns canonical -> stored LayoutRules for one stored leaf, or [] if it is not layer-scanned."""
  if "-" not in key:
    return []
  collection, rest = key.split("-", 1)
  eff_axis = 0 if collection in scan.axis0_collections else scan.scan_axis
  ndim = len(spec.shape)

  if rest.startswith("decoder-layers-local_layers-"):
    subkey = rest[len("decoder-layers-local_layers-") :]
    return _local_layers_rules(key, collection, subkey, ndim, eff_axis, scan.cycle, num_blocks)

  if rest.startswith("decoder-layers-global_layer-"):
    subkey = rest[len("decoder-layers-global_layer-") :]
    src = tuple(f"{collection}-decoder-layers_{b * scan.cycle + scan.cycle - 1}-{subkey}" for b in range(num_blocks))
    return [LayoutRule(src, (key,), ({"stack": {"axis": _scan_axis_1d(ndim, eff_axis)}},))]

  if rest.startswith("decoder-layers_remainder-local_layers-"):
    subkey = rest[len("decoder-layers_remainder-local_layers-") :]
    src = tuple(f"{collection}-decoder-layers_{num_blocks * scan.cycle + r}-{subkey}" for r in range(rem))
    return [LayoutRule(src, (key,), ({"stack": {"axis": _scan_axis_1d(ndim, eff_axis)}},))]

  if (m := _REMAINDER_UNSCANNED_RE.match(rest)) is not None:
    layer_idx = num_blocks * scan.cycle + int(m.group(1))
    return [LayoutRule((f"{collection}-decoder-layers_{layer_idx}-{m.group(2)}",), (key,), ())]

  if (m := _SCANNED_SLOT_RE.match(rest)) is not None:
    slot_idx = int(m.group(1))
    src = tuple(f"{collection}-decoder-layers_{b * scan.cycle + slot_idx}-{m.group(2)}" for b in range(num_blocks))
    return [LayoutRule(src, (key,), ({"stack": {"axis": _scan_axis_1d(ndim, eff_axis)}},))]

  if scan.cycle == 1 and rest.startswith("decoder-layers-"):
    subkey = rest[len("decoder-layers-") :]
    src = tuple(f"{collection}-decoder-layers_{i}-{subkey}" for i in range(scan.num_layers))
    return [LayoutRule(src, (key,), ({"stack": {"axis": _scan_axis_1d(ndim, eff_axis)}},))]

  return []


def canonicalize_scanned_key(key: str) -> str:
  """Projects a scanned MaxText key to its canonical layer-0 per-layer form."""
  if "-" not in key:
    return key
  collection, rest = key.split("-", 1)
  for prefix in (
      "decoder-layers-local_layers-",
      "decoder-layers-global_layer-",
      "decoder-layers_remainder-local_layers-",
  ):
    if rest.startswith(prefix):
      return f"{collection}-decoder-layers_0-{rest[len(prefix):]}"
  for pattern in (_REMAINDER_UNSCANNED_RE, _SCANNED_SLOT_RE):
    if (m := pattern.match(rest)) is not None:
      return f"{collection}-decoder-layers_0-{m.group(2)}"
  if rest.startswith("decoder-layers-"):
    return f"{collection}-decoder-layers_0-{rest[len('decoder-layers-'):]}"
  return key


def _default_float_policy(
    target: np.dtype[Any],
    _src_keys: tuple[str, ...],
    _dst_keys: tuple[str, ...],
    current_dtype: np.dtype[Any],
) -> np.dtype[Any] | None:
  return target if jnp.issubdtype(np.dtype(current_dtype), jnp.floating) else None


@dataclasses.dataclass(frozen=True)
class Layout:
  """One side of a conversion: naming scheme, optional leaves, layout rules, and metadata."""

  names: Names
  leaves: Mapping[str, LeafSpec] | None = None
  rules: tuple[LayoutRule, ...] = ()
  tied_keys: tuple[tuple[str, str], ...] = ()
  dropped_keys: tuple[str, ...] = ()
  dtype_policy: DtypePolicy | None = None
  target_paths: Mapping[str, tuple[str | int, ...]] | None = None
  expert_axis_grouped: bool | None = None
  fp8_source_upcast: bool = False

  @classmethod
  def from_params(cls, cfg: Any, params: Any) -> Layout:
    """Builds a `Names.MAXTEXT` Layout from a MaxText config and trainer/model parameter tree."""
    with_paths = flatten_leaves_with_paths(params, names=Names.MAXTEXT)
    leaves = {
        k: LeafSpec(tuple(v.shape), np.dtype(v.dtype), getattr(v, "sharding", None)) for k, (_, v) in with_paths.items()
    }
    target_paths = {k: path for k, (path, _) in with_paths.items()}
    num_experts = int(getattr(cfg, "num_experts", 1) or 1)
    expert_axis_grouped = True if num_experts > 1 else None

    if not getattr(cfg, "scan_layers", False):
      return cls(
          names=Names.MAXTEXT,
          leaves=leaves,
          rules=(),
          target_paths=target_paths,
          expert_axis_grouped=expert_axis_grouped,
      )

    num_layers = int(getattr(cfg, "num_decoder_layers", getattr(cfg, "base_num_decoder_layers", 0)))
    cycle = int(getattr(cfg, "inhomogeneous_layer_cycle_interval", 1) or 1)
    scan_axis = int(getattr(cfg, "param_scan_axis", 1))
    scan = ScanInfo(num_layers=num_layers, cycle=cycle, scan_axis=scan_axis, remainder_layers=num_layers % cycle)
    return cls(
        names=Names.MAXTEXT,
        leaves=leaves,
        rules=scan.layout_rules(leaves),
        target_paths=target_paths,
        expert_axis_grouped=expert_axis_grouped,
    )

  @classmethod
  def from_rule(
      cls,
      dst_rule: str | Mapping[str, Any],
      *,
      dtype_policy: DtypePolicy | None = None,
      max_manifest_bytes: int = 64 * 1024 * 1024,
      max_rules: int = 50_000,
  ) -> Layout:
    """Parses and validates a Protocol `dst_rule` JSON string or mapping into a `Names.HF` Layout."""
    if isinstance(dst_rule, str) and len(dst_rule.encode("utf-8")) > max_manifest_bytes:
      raise PlanError("invalid_rule", [f"Manifest exceeds max_manifest_bytes={max_manifest_bytes}"])
    spec = ops.validate_manifest(dst_rule)
    if len(spec["rules"]) > max_rules:
      raise PlanError("invalid_rule", [f"Manifest has {len(spec['rules'])} rules, exceeding max_rules={max_rules}"])

    raw_eag = spec.get("expert_axis_grouped")
    if raw_eag is not None and not isinstance(raw_eag, bool):
      raise PlanError("invalid_rule", [f"expert_axis_grouped must be bool or None, got {raw_eag!r}"])

    layout_rules: list[LayoutRule] = []
    for r in spec["rules"]:
      raw_sharding = r.get("sharding")
      sharding = tuple(tuple(a) if isinstance(a, list) else a for a in raw_sharding) if raw_sharding is not None else None
      layout_rules.append(
          LayoutRule(
              source_keys=tuple(r["source_keys"]),
              target_keys=tuple(r["target_keys"]),
              ops=tuple(r["ops"]),
              sharding=sharding,
          )
      )

    resolved_policy = dtype_policy
    if resolved_policy is None and spec.get("default_float_dtype") is not None:
      resolved_policy = functools.partial(_default_float_policy, ops.np_dtype(str(spec["default_float_dtype"])))

    return cls(
        names=Names.HF,
        leaves=None,
        rules=tuple(layout_rules),
        tied_keys=tuple((a, b) for a, b in spec["tied_keys"]),
        dropped_keys=tuple(spec["dropped_keys"]),
        dtype_policy=resolved_policy,
        expert_axis_grouped=raw_eag,
    )


def _format_maxtext_key(path: tuple[str | int, ...], collection: str | None, *, fold_indices: bool = True) -> str:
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
    if fold_indices and parts and text.isdigit():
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


def flatten_leaves_with_paths(
    tree: Any,
    *,
    names: Names = Names.MAXTEXT,
    fold_indices: bool = True,
) -> dict[str, tuple[tuple[str | int, ...], Any]]:
  """Returns `{weight name: (raw_path, leaf)}` preserving unstripped roots and int keys in `raw_path`."""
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
    return {
        _format_maxtext_key(path[strip:], collection, fold_indices=fold_indices): (path, leaf)
        for path, collection, leaf in entries
    }

  if names is Names.HF:
    result: dict[str, tuple[tuple[str | int, ...], Any]] = {}
    for path, _, leaf in entries:
      formatted = ".".join(str(part) for part in path)
      if formatted.endswith(".value") and len(formatted) > len(".value"):
        formatted = formatted[: -len(".value")]
      result[formatted] = (path, leaf)
    return result

  raise ValueError(f"Unsupported namespace: {names!r}")


def flatten_leaves(tree: Any, *, names: Names = Names.MAXTEXT, fold_indices: bool = True) -> dict[str, Any]:
  """Returns `{weight name: leaf}` for a trainer or rollout state."""
  return {k: leaf for k, (_, leaf) in flatten_leaves_with_paths(tree, names=names, fold_indices=fold_indices).items()}


def leaf_specs(tree: Any, *, names: Names = Names.MAXTEXT, fold_indices: bool = True) -> dict[str, LeafSpec]:
  """Returns `{weight name: LeafSpec}` without reading any tensor value."""
  return {
      name: LeafSpec(tuple(leaf.shape), np.dtype(leaf.dtype), getattr(leaf, "sharding", None))
      for name, leaf in flatten_leaves(tree, names=names, fold_indices=fold_indices).items()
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
    dtype_diff = exp.dtype is not None and (prod.dtype is None or np.dtype(prod.dtype) != np.dtype(exp.dtype))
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
