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

"""Metadata-only conversion planner producing validated, immutable `Plan` records."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import dataclasses
import math
import types
from typing import Any, Literal, TypeAlias


from maxtext.weights import ops
from maxtext.weights.errors import PlanError
from maxtext.weights.layout import Layout, LeafSpec, Names, ShardingAxisSpec
from maxtext.weights.rules import Drop, Rule, Synthesize, Tie, WeightConverter, WeightRenaming

__all__ = ["Plan", "PlanGroup", "PlanMode", "PlanStage", "build_plan"]

PlanMode: TypeAlias = Literal[
    "unscanned",
    "scanned_source_vmap",
    "scanned_source_host",
    "scanned_target_host",
]

_EMPTY_MAP: Mapping[str, Any] = types.MappingProxyType({})
_TMP = ops.TMP_KEY_PREFIX


def _freeze_map(mapping: Mapping[str, Any]) -> Mapping[str, Any]:
  return mapping if isinstance(mapping, types.MappingProxyType) else types.MappingProxyType(dict(mapping))


@dataclasses.dataclass(frozen=True)
class PlanStage:
  """One linear step inside a PlanGroup DAG (concrete keys or per-slice template keys)."""

  source_keys: tuple[str, ...]
  target_keys: tuple[str, ...]
  ops: tuple[ops.Op, ...] = ()


@dataclasses.dataclass(frozen=True)
class PlanGroup:
  """Frozen execution unit shared by `build_plan`, `convert`, and `convert_lazy`."""

  sources: tuple[str, ...]
  targets: Mapping[str, LeafSpec]
  mode: PlanMode
  stages: tuple[PlanStage, ...]
  stacked_axes: tuple[tuple[int, ...], ...] = ()
  axis_extents: tuple[int, ...] = ()
  target_order: Mapping[str, tuple[str, ...]] = _EMPTY_MAP
  cycle_slot: int | None = None
  layer_slice: tuple[int, int] | None = None
  source_slices: tuple[tuple[str, ...], ...] = ()
  target_slice_key: Mapping[str, str] = _EMPTY_MAP
  target_write_axes: Mapping[str, tuple[int, ...]] = _EMPTY_MAP
  target_write_indices: Mapping[str, tuple[tuple[int, ...], ...]] = _EMPTY_MAP
  target_shardings: Mapping[str, tuple[ShardingAxisSpec, ...] | None] = _EMPTY_MAP
  rank_preserving: bool = False
  tie_aliases: tuple[tuple[str, str], ...] = ()
  synthesize_fill: float | None = None

  def __post_init__(self) -> None:
    object.__setattr__(self, "targets", _freeze_map(self.targets))
    object.__setattr__(self, "target_order", _freeze_map(self.target_order))
    object.__setattr__(self, "target_slice_key", _freeze_map(self.target_slice_key))
    object.__setattr__(self, "target_write_axes", _freeze_map(self.target_write_axes))
    object.__setattr__(self, "target_write_indices", _freeze_map(self.target_write_indices))
    object.__setattr__(self, "target_shardings", _freeze_map(self.target_shardings))


@dataclasses.dataclass(frozen=True)
class Plan:
  """Validated conversion plan; all fields are metadata-only (no tensor buffers)."""

  groups: tuple[PlanGroup, ...]
  targets: Mapping[str, LeafSpec]
  last_reader: Mapping[str, int]

  def __post_init__(self) -> None:
    object.__setattr__(self, "targets", _freeze_map(self.targets))
    object.__setattr__(self, "last_reader", _freeze_map(self.last_reader))


@dataclasses.dataclass(frozen=True)
class _Edge:
  """Internal stage edge before fusion, coalescing, and tracing."""

  source_keys: tuple[str, ...]
  target_keys: tuple[str, ...]
  ops: tuple[ops.Op, ...]
  sharding: tuple[ShardingAxisSpec, ...] | None


def _tag_tmp(keys: Sequence[str], tag: str) -> tuple[str, ...]:
  return tuple(f"{_TMP}{tag}:{k[len(_TMP):]}" if k.startswith(_TMP) else k for k in keys)


def _real_keys(edges: Sequence[_Edge], *, targets: bool = False) -> set[str]:
  return {k for e in edges for k in (e.target_keys if targets else e.source_keys) if not k.startswith(_TMP)}


def _validate_edges(edges: Sequence[_Edge]) -> None:
  """Validates temporary-key chaining invariants by reusing `ops.validate_manifest`."""
  rules = []
  for edge in edges:
    entry: dict[str, Any] = {
        "source_keys": list(edge.source_keys),
        "target_keys": list(edge.target_keys),
        "ops": list(edge.ops),
    }
    if edge.sharding is not None:
      entry["sharding"] = [list(a) if isinstance(a, tuple) else a for a in edge.sharding]
    rules.append(entry)
  ops.validate_manifest({"schema_version": ops.SCHEMA_VERSION, "rules": rules})


def _compile_family_edge(rule: WeightRenaming | WeightConverter, forward: bool) -> _Edge:
  """Lowers one `WeightRenaming` or `WeightConverter` into a directed `_Edge`."""
  if isinstance(rule, WeightRenaming):
    sk, dk = ((rule.maxtext,), (rule.hf,)) if forward else ((rule.hf,), (rule.maxtext,))
    return _Edge(_tag_tmp(sk, "fam"), _tag_tmp(dk, "fam"), (), None)
  sk, dk = (rule.maxtext, rule.hf) if forward else (rule.hf, rule.maxtext)
  steps = rule.steps if forward else tuple(reversed(rule.steps))
  step_ops = tuple(op for s in steps for op in (s.to_hf if forward else s.to_maxtext))
  return _Edge(_tag_tmp(sk, "fam"), _tag_tmp(dk, "fam"), step_ops, None)


def _partition_rules(
    rules: Sequence[Rule], src_ns: Names, dst_ns: Names
) -> tuple[list[_Edge], list[Drop], set[str], list[Tie], list[Synthesize]]:
  """Splits directional rules for `(src_ns -> dst_ns)` and validates family edges."""
  same_ns = src_ns is dst_ns
  forward = src_ns is Names.MAXTEXT and dst_ns is Names.HF
  src_drops = [r for r in rules if isinstance(r, Drop) and r.side is src_ns]
  dst_ties = [r for r in rules if isinstance(r, Tie) and r.side is dst_ns]
  dst_synths = [r for r in rules if isinstance(r, Synthesize) and r.side is dst_ns]
  src_suppress = {r.name for r in rules if not same_ns and isinstance(r, (Tie, Synthesize)) and r.side is src_ns}
  raw_fam = [] if same_ns else [r for r in rules if isinstance(r, (WeightRenaming, WeightConverter))]
  if any(r.optional for r in raw_fam):
    raise NotImplementedError("optional WeightRenaming/WeightConverter rules are not supported yet")
  ordered = raw_fam if forward else list(reversed(raw_fam))
  fam_edges = [_compile_family_edge(r, forward) for r in ordered]
  _validate_edges(fam_edges)
  return fam_edges, src_drops, src_suppress, dst_ties, dst_synths


def _prune_dead_edges(edges: Sequence[_Edge], dead_real: set[str]) -> tuple[list[_Edge], set[str]]:
  """Drops edges whose outputs are all dead (transitively via `__tmp__:*`) and returns dead sources."""
  dead, keep = set(dead_real), [True] * len(edges)
  for idx in range(len(edges) - 1, -1, -1):
    if all(t in dead for t in edges[idx].target_keys):
      keep[idx] = False
      dead.update(k for k in edges[idx].source_keys if k.startswith(_TMP))
  live = [e for e, k_ok in zip(edges, keep, strict=True) if k_ok]
  pruned = [e for e, k_ok in zip(edges, keep, strict=True) if not k_ok]
  return live, _real_keys(pruned) - _real_keys(live)


def _resolve_src_stage(
    src_leaves: Mapping[str, LeafSpec],
    src_inv: list[_Edge],
    src_drops: Sequence[Drop],
    src_suppress: set[str],
    allow_unused: set[str],
) -> tuple[list[_Edge], set[str], set[str]]:
  """Applies `src_inv` and directional source `Drop` rules."""
  missing = sorted(_real_keys(src_inv) - set(src_leaves))
  if missing:
    raise PlanError("unfired_rule", [f"src.rules missing source leaf(s): {missing!r}"])
  all_canon = (set(src_leaves) - _real_keys(src_inv)) | _real_keys(src_inv, targets=True)
  dropped: set[str] = set()
  for drop in src_drops:
    if drop.name in all_canon or drop.name in src_leaves:
      dropped.add(drop.name)
    elif not drop.optional:
      raise PlanError("unfired_rule", [f"Drop({drop.side.value}, {drop.name!r}) did not match any source key"])

  unknown_allow = sorted(allow_unused - all_canon - set(src_leaves))
  if unknown_allow:
    raise PlanError("unfired_rule", [f"allow_unused_source did not match any source key: {k!r}" for k in unknown_allow])

  dead_for_inv = set(dropped) | allow_unused
  for edge in src_inv:
    if dead_for_inv.intersection(edge.source_keys):
      dead_for_inv.update(edge.target_keys)
  live_inv, _ = _prune_dead_edges(src_inv, dead_for_inv)
  active = ((set(src_leaves) - _real_keys(live_inv)) | _real_keys(live_inv, targets=True)) - dead_for_inv
  return live_inv, active, dropped | src_suppress | allow_unused


def _resolve_family_stage(
    fam_edges: list[_Edge], active: set[str], suppressed: set[str], dst_dropped: set[str], same_ns: bool
) -> tuple[list[_Edge], set[str], set[str]]:
  """Prunes dropped family rules and enforces source/rule coverage."""
  if same_ns:
    return [], active - dst_dropped, dst_dropped & active
  live_fam, pruned_src = _prune_dead_edges(fam_edges, dst_dropped)
  missing = sorted(_real_keys(live_fam) - active)
  if missing:
    raise PlanError("unfired_rule", [f"Family rule missing source key: {k!r}" for k in missing])
  unmapped = sorted(active - _real_keys(live_fam) - suppressed - pruned_src)
  if unmapped:
    raise PlanError("unmapped_source", [f"Unmapped source key: {k!r}" for k in unmapped])
  return live_fam, _real_keys(live_fam, targets=True) - dst_dropped, pruned_src


def _connected_components(edges: Sequence[_Edge]) -> list[list[_Edge]]:
  """Groups edges sharing intermediate keys into topologically ordered connected components."""
  adj: dict[int, set[int]] = {i: set() for i in range(len(edges))}
  last_producer: dict[str, int] = {}
  for idx, edge in enumerate(edges):
    for s in edge.source_keys:
      if s in last_producer:
        p = last_producer[s]
        adj[idx].add(p)
        adj[p].add(idx)
    for t in edge.target_keys:
      last_producer[t] = idx
  visited: set[int] = set()
  components: list[list[_Edge]] = []
  for start in range(len(edges)):
    if start in visited:
      continue
    comp, stack = [], [start]
    while stack:
      cur = stack.pop()
      if cur not in visited:
        visited.add(cur)
        comp.append(cur)
        stack.extend(adj[cur] - visited)
    components.append([edges[i] for i in sorted(comp)])
  return components


def _group_from_edges(
    comp: Sequence[_Edge], src_leaves: Mapping[str, LeafSpec], live_targets: set[str]
) -> PlanGroup | None:
  """Converts one edge component into an unscanned `PlanGroup` with placeholder target LeafSpecs."""
  produced: set[str] = set()
  raw_sources: list[str] = []
  for edge in comp:
    raw_sources.extend(s for s in edge.source_keys if s in src_leaves and s not in produced)
    produced.update(edge.target_keys)
  sources = tuple(dict.fromkeys(raw_sources))
  targets = list(dict.fromkeys(t for e in comp for t in e.target_keys if t in live_targets))
  if not targets:
    return None
  spec = src_leaves[sources[0]] if sources else LeafSpec((), None)
  shardings = {t: e.sharding for e in comp for t in e.target_keys if t in targets and e.sharding is not None}
  stages = tuple(PlanStage(e.source_keys, e.target_keys, e.ops) for e in comp)
  return PlanGroup(
      sources=sources,
      targets={t: spec for t in targets},
      mode="unscanned",
      stages=stages,
      target_shardings=shardings,
  )


def _validate_options(layers_per_chunk: int | None, allow_unused_source: Sequence[str], multiplier: float) -> set[str]:
  """Validates scalar `build_plan` options and returns normalized `allow_unused_source` keys."""
  if layers_per_chunk is not None and (
      isinstance(layers_per_chunk, bool) or not isinstance(layers_per_chunk, int) or layers_per_chunk <= 0
  ):
    raise PlanError("invalid_rule", [f"layers_per_chunk must be a positive int, got {layers_per_chunk!r}"])
  if (
      isinstance(multiplier, bool)
      or not isinstance(multiplier, (int, float))
      or not math.isfinite(multiplier)
      or multiplier <= 0
  ):
    raise PlanError("invalid_rule", [f"max_output_bytes_multiplier must be finite and positive, got {multiplier!r}"])
  if isinstance(allow_unused_source, (str, bytes)):
    raise PlanError("invalid_rule", ["allow_unused_source must be a sequence of key names, not a bare string"])
  return set(allow_unused_source)


def _validate_layouts(rules: Sequence[Rule], src: Layout, dst: Layout) -> Mapping[str, LeafSpec]:
  """Checks source/destination `Layout` preconditions before stage resolution."""
  if src.names is Names.HF and dst.names is Names.HF:
    raise PlanError("invalid_rule", ["HF -> HF plans are not supported"])
  if src.tied_keys or src.expert_axis_grouped is False:
    raise PlanError("invalid_rule", ["src.tied_keys and src.expert_axis_grouped=False are not supported"])
  if src.leaves is None and (src.rules or any(not isinstance(r, Synthesize) for r in rules)):
    raise PlanError("invalid_rule", ["src.leaves is required unless all rules are Synthesize"])
  return src.leaves or {}


def _finalize_plan(groups: Sequence[PlanGroup]) -> Plan:
  """Builds final `Plan.targets` (checking uniqueness) and `Plan.last_reader`."""
  targets: dict[str, LeafSpec] = {}
  last_reader: dict[str, int] = {}
  for idx, grp in enumerate(groups):
    for t_key, spec in grp.targets.items():
      if t_key in targets:
        raise PlanError("invalid_rule", [f"Duplicate target key {t_key!r}"])
      targets[t_key] = spec
    for s_key in grp.sources:
      last_reader[s_key] = idx
  return Plan(groups=tuple(groups), targets=targets, last_reader=last_reader)


def build_plan(
    rules: Sequence[Rule],
    src: Layout,
    dst: Layout,
    *,
    layers_per_chunk: int | None = None,
    allow_unused_source: Sequence[str] = (),
    max_output_bytes_multiplier: float = 6.0,
) -> Plan:
  """Compiles `rules`, `src`, and `dst` into a validated, metadata-only `Plan`."""
  allow_unused = _validate_options(layers_per_chunk, allow_unused_source, max_output_bytes_multiplier)
  src_leaves = _validate_layouts(rules, src, dst)
  fwd_src = [_Edge(r.source_keys, r.target_keys, r.ops, r.sharding) for r in src.rules]
  _validate_edges(fwd_src)
  src_inv = [
      _Edge(_tag_tmp(r.target_keys, "src"), _tag_tmp(r.source_keys, "src"), tuple(ops.invert(r.ops)), None)
      for r in reversed(fwd_src)
  ]
  _validate_edges(src_inv)
  fam_edges, src_drops, src_suppress, dst_ties, dst_synths = _partition_rules(rules, src.names, dst.names)
  if dst_ties or dst_synths or dst.tied_keys or dst.expert_axis_grouped is False:
    raise NotImplementedError("Tie, Synthesize, tied_keys, and the 2D-expert bridge are not planned yet")
  live_src_inv, active_canon, suppressed = _resolve_src_stage(src_leaves, src_inv, src_drops, src_suppress, allow_unused)

  dst_dropped, same_ns = set(dst.dropped_keys), src.names is dst.names
  live_fam, canon_dst, pruned_src = _resolve_family_stage(fam_edges, active_canon, suppressed, dst_dropped, same_ns)
  live_src_inv, _ = _prune_dead_edges(live_src_inv, pruned_src)

  raw_dst = [_Edge(_tag_tmp(r.source_keys, "dst"), _tag_tmp(r.target_keys, "dst"), r.ops, r.sharding) for r in dst.rules]
  _validate_edges(raw_dst)
  dst_edges = raw_dst

  missing_dst = sorted(_real_keys(dst_edges) - canon_dst)
  if missing_dst:
    raise PlanError("unfired_rule", [f"dst.rules missing canonical source key: {k!r}" for k in missing_dst])

  all_edges = [*live_src_inv, *live_fam, *dst_edges]
  dst_consumed = _real_keys(dst_edges)
  live_targets = _real_keys(dst_edges, targets=True) | (canon_dst - dst_consumed)
  groups = [g for comp in _connected_components(all_edges) if (g := _group_from_edges(comp, src_leaves, live_targets))]
  if same_ns:
    pass_through = sorted(canon_dst - _real_keys(live_src_inv, targets=True) - dst_consumed)
    groups.extend(
        PlanGroup(sources=(k,), targets={k: src_leaves[k]}, mode="unscanned", stages=())
        for k in pass_through
        if k in src_leaves
    )
  return _finalize_plan(groups)
