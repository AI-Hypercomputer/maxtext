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

"""Metadata-only conversion planner producing validated, immutable `Plan` records."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import dataclasses
import json
import math
import types
from typing import Any, Literal, TypeAlias

import jax
import jax.numpy as jnp
import ml_dtypes
import numpy as np

from maxtext.weights import ops
from maxtext.weights.errors import PlanError
from maxtext.weights.layout import Layout, LeafSpec, Names, ShardingAxisSpec
from maxtext.weights.rules import Drop, Rule, Synthesize, Tie, WeightConverter, WeightRenaming, shape_after_ops

__all__ = ["Plan", "PlanGroup", "PlanMode", "PlanStage", "build_plan"]

PlanMode: TypeAlias = Literal[
    "unscanned",
    "scanned_source_vmap",
    "scanned_source_host",
    "scanned_target_host",
]

_EMPTY_MAP: Mapping[str, Any] = types.MappingProxyType({})
_TMP = ops.TMP_KEY_PREFIX
_RANK_PRESERVING_OPS = frozenset({"cast", "scale", "add"})
_MAX_DEVICE_2D_EXPERT_OUTPUTS = 4096
_MAX_NON_UNIFORM_TRACED_GROUPS = 20_000
_STD_FLOATS = frozenset({np.dtype(np.float32), np.dtype(ml_dtypes.bfloat16), np.dtype(np.float16)})
_FP8_E4M3 = np.dtype(ml_dtypes.float8_e4m3fn)
_DTYPE_TO_WIRE: Mapping[np.dtype[Any], str] = {
    np.dtype(np.float32): "float32",
    np.dtype(ml_dtypes.bfloat16): "bfloat16",
    np.dtype(np.float16): "float16",
    np.dtype(np.float64): "float64",
    np.dtype(ml_dtypes.float8_e4m3fn): "float8_e4m3fn",
    np.dtype(ml_dtypes.float8_e5m2): "float8_e5m2",
    np.dtype(np.int32): "int32",
    np.dtype(np.int64): "int64",
    np.dtype(np.int8): "int8",
    np.dtype(np.uint8): "uint8",
    np.dtype(np.bool_): "bool",
}
_OP_EVAL_CACHE: dict[tuple[str, tuple[tuple[tuple[int, ...], str], ...]], tuple[tuple[tuple[int, ...], str], ...]] = {}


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
  stage: str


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
    return _Edge(_tag_tmp(sk, "fam"), _tag_tmp(dk, "fam"), (), None, "fam")
  sk, dk = (rule.maxtext, rule.hf) if forward else (rule.hf, rule.maxtext)
  steps = rule.steps if forward else tuple(reversed(rule.steps))
  step_ops = tuple(op for s in steps for op in (s.to_hf if forward else s.to_maxtext))
  return _Edge(_tag_tmp(sk, "fam"), _tag_tmp(dk, "fam"), step_ops, None, "fam")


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


def _build_expert_bridge(
    canon_dst: set[str], fam_edges: Sequence[_Edge], src_leaves: Mapping[str, LeafSpec], src_inv: Sequence[_Edge]
) -> list[_Edge]:
  """Synthesizes 3D -> 2D per-expert `unstack(0)` rules when `dst.expert_axis_grouped=False`."""
  extents = {k: v.shape for k, v in src_leaves.items()}
  for edge in src_inv:
    if len(edge.source_keys) == 1 and edge.source_keys[0] in extents:
      out_dims = shape_after_ops(extents[edge.source_keys[0]], edge.ops)
      if out_dims is not None:
        extents.update(dict.fromkeys(edge.target_keys, out_dims))

  src_by_tgt = {t: e.source_keys[0] for e in fam_edges for t in e.target_keys if not t.startswith(_TMP)}
  bridge: list[_Edge] = []
  for key in sorted(canon_dst):
    prefix, sep, suffix = key.partition(".experts.")
    if not sep or suffix.split(".", 1)[0].isdigit():
      continue
    dims = extents.get(src_by_tgt.get(key, key))
    if not dims or dims[0] <= 0:
      raise PlanError("invalid_rule", [f"dst.expert_axis_grouped=False requires concrete expert dim for {key!r}"])
    targets = tuple(f"{prefix}.experts.{e}.{suffix}" for e in range(dims[0]))
    bridge.append(_Edge((key,), targets, ({"unstack": {"axis": 0}},), None, "bridge"))
  return bridge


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


def _subgraph_from(key: str, edges: Sequence[_Edge], *, reverse: bool = False) -> list[_Edge]:
  """Returns ordered edges reachable downstream (`reverse=False`) or upstream (`reverse=True`) of `key`."""
  adj: dict[str, list[int]] = {}
  for idx, edge in enumerate(edges):
    for k in edge.target_keys if reverse else edge.source_keys:
      adj.setdefault(k, []).append(idx)
  needed: set[int] = set()
  stack = [key]
  while stack:
    for idx in adj.get(stack.pop(), ()):
      if idx not in needed:
        needed.add(idx)
        stack.extend(edges[idx].source_keys if reverse else edges[idx].target_keys)
  return [edges[i] for i in sorted(needed)]


def _tie_is_alias(
    same_c: Sequence[_Edge],
    tie_c: Sequence[_Edge],
    same_as: str,
    name: str,
    *,
    dst_dropped: set[str],
    dst_consumed: set[str],
) -> bool:
  """True when both keys produce identical live `dst` targets so `name` can alias `same_as`."""
  if len(same_c) != len(tie_c) or len(same_c) > 1:
    return False
  if not same_c:
    return same_as not in dst_consumed
  s_edge, t_edge = same_c[0], tie_c[0]
  s_sig = tuple(None if k == same_as else k for k in s_edge.source_keys)
  t_sig = tuple(None if k == name else k for k in t_edge.source_keys)
  if (s_edge.ops, s_edge.sharding, len(s_edge.target_keys), s_sig) != (
      t_edge.ops,
      t_edge.sharding,
      len(t_edge.target_keys),
      t_sig,
  ):
    return False
  return all(
      s not in dst_dropped for s, d in zip(s_edge.target_keys, t_edge.target_keys, strict=True) if d not in dst_dropped
  )


def _apply_family_ties(
    dst_ties: Sequence[Tie],
    canon_dst: set[str],
    dst_dropped: set[str],
    dst_edges: list[_Edge],
    dst_consumed: set[str],
) -> tuple[list[_Edge], list[tuple[str, str]], list[tuple[str, str, list[_Edge]]]]:
  """Separates canonical family `Tie`s into direct aliases vs. diverging second-read chains."""
  aliases, second_reads, removed = [], [], set()
  for tie in dst_ties:
    if tie.name in dst_dropped:
      continue
    if tie.same_as not in canon_dst:
      raise PlanError("unfired_rule", [f"Tie({tie.side.value}, {tie.name!r}, {tie.same_as!r}) missing source"])
    same_c, tie_c = _subgraph_from(tie.same_as, dst_edges), _subgraph_from(tie.name, dst_edges)
    if not tie_c and tie.name in dst_consumed:
      continue
    removed.update(id(e) for e in tie_c)
    if _tie_is_alias(same_c, tie_c, tie.same_as, tie.name, dst_dropped=dst_dropped, dst_consumed=dst_consumed):
      src_ts, dst_ts = (same_c[0].target_keys, tie_c[0].target_keys) if same_c else ((tie.same_as,), (tie.name,))
      aliases.extend(zip(src_ts, dst_ts, strict=True))
    else:
      second_reads.append((tie.same_as, tie.name, tie_c))
  return [e for e in dst_edges if id(e) not in removed], aliases, second_reads


def dropped_rule_mask(rules: Sequence[tuple[Sequence[str], Sequence[str]]], dropped: set[str]) -> list[bool]:
  """Marks `(source_keys, target_keys)` rules skipped by `dropped`, following `__tmp__:*` chains both ways."""
  skip = [False] * len(rules)
  dead_tmp: set[str] = set()
  for idx, (srcs, tgts) in enumerate(rules):
    if any(k in dropped or k in dead_tmp for k in srcs):
      skip[idx] = True
      dead_tmp.update(k for k in tgts if k.startswith(_TMP))
  unread_tmp: set[str] = set()
  for idx in range(len(rules) - 1, -1, -1):
    srcs, tgts = rules[idx]
    if skip[idx] or all(t in dropped or t in unread_tmp for t in tgts):
      skip[idx] = True
      unread_tmp.update(k for k in srcs if k.startswith(_TMP))
  return skip


def _live_dst_edges(raw_dst: Sequence[_Edge], dst_dropped: set[str]) -> list[_Edge]:
  """Returns `dst.rules` edges that still run under `dst.dropped_keys`, as `execute_manifest` would run them."""
  rewritten: set[str] = set()
  for edge in raw_dst:
    stale = sorted(rewritten.intersection(edge.source_keys))
    if stale:
      # execute_manifest hands a later reader the original tensor, so a plan that chained the rewrite would disagree.
      raise PlanError("invalid_rule", [f"dst.rules reads {stale!r} after an earlier rule rewrote it in place"])
    rewritten.update(k for k in edge.target_keys if not k.startswith(_TMP) and k in edge.source_keys)
  mask = dropped_rule_mask([(e.source_keys, e.target_keys) for e in raw_dst], dst_dropped)
  return [e for e, skipped in zip(raw_dst, mask, strict=True) if not skipped]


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


def _component_sources(comp: Sequence[_Edge], src_leaves: Mapping[str, LeafSpec]) -> tuple[str, ...]:
  produced: set[str] = set()
  raw_sources: list[str] = []
  for edge in comp:
    raw_sources.extend(s for s in edge.source_keys if s in src_leaves and s not in produced)
    produced.update(edge.target_keys)
  return tuple(dict.fromkeys(raw_sources))


def _is_rank_preserving(sources: Sequence[str], mode: PlanMode, stages: Sequence[PlanStage]) -> bool:
  if len(sources) != 1 or mode == "scanned_target_host":
    return False
  return all(next(iter(op)) in _RANK_PRESERVING_OPS for st in stages for op in st.ops)


def _op_axis(edge: _Edge, op_name: str, *, single_src: bool) -> int | None:
  keys = edge.source_keys if single_src else edge.target_keys
  if len(keys) == 1 and len(edge.ops) == 1 and op_name in edge.ops[0]:
    return int(edge.ops[0][op_name]["axis"])
  return None


def _consumer_map(edges: Sequence[_Edge]) -> dict[str, list[int]]:
  consumers: dict[str, list[int]] = {}
  for idx, edge in enumerate(edges):
    for s in edge.source_keys:
      consumers.setdefault(s, []).append(idx)
  return consumers


def _collapse_one_tmp_identity(edges: list[_Edge], shardings: dict[str, tuple[ShardingAxisSpec, ...]]) -> bool:
  """Folds one 0-op 1-to-1 `__tmp__:*` edge into its producer (preserves sharding tails)."""
  consumers = _consumer_map(edges)
  for idx, edge in enumerate(edges):
    if edge.ops or len(edge.source_keys) != 1 or len(edge.target_keys) != 1:
      continue
    src_k, tgt_k = edge.source_keys[0], edge.target_keys[0]
    if not src_k.startswith(_TMP) or len(consumers.get(src_k, ())) != 1:
      continue
    if edge.sharding is not None:
      shardings[tgt_k] = edge.sharding
    edges[:] = [
        dataclasses.replace(e, target_keys=tuple(tgt_k if k == src_k else k for k in e.target_keys))
        for j, e in enumerate(edges)
        if j != idx
    ]
    return True
  return False


def _merge_one_linear_pair(edges: list[_Edge], live_targets: set[str]) -> bool:
  """Fuses one adjacent producer -> consumer pair whose target and source key tuples match."""
  consumers = _consumer_map(edges)
  for idx, edge in enumerate(edges):
    if live_targets.intersection(edge.target_keys):
      continue
    c_lists = [consumers.get(t, []) for t in edge.target_keys]
    if not c_lists or any(len(c) != 1 for c in c_lists):
      continue
    c_idx = c_lists[0][0]
    if c_idx == idx or any(c[0] != c_idx for c in c_lists) or edges[c_idx].source_keys != edge.target_keys:
      continue
    merged_ops = tuple(ops.simplify([*edge.ops, *edges[c_idx].ops]))
    # A `src` unstack marks a scanned source; fuse it only when a later stack cancels it, so coalescing still sees it.
    if edge.stage == "src" and any("unstack" in op for op in edge.ops) and any("unstack" in op for op in merged_ops):
      continue
    merged = _Edge(
        edge.source_keys,
        edges[c_idx].target_keys,
        merged_ops,
        edges[c_idx].sharding,
        edges[c_idx].stage,
    )
    edges[:] = [merged if j == idx else e for j, e in enumerate(edges) if j != c_idx]
    return True
  return False


def _fuse_linear_edges(
    comp: Sequence[_Edge], live_targets: set[str]
) -> tuple[list[_Edge], dict[str, tuple[ShardingAxisSpec, ...]]]:
  """Fuses linear chains, folds 0-op `__tmp__:*` tails, and runs `ops.simplify`."""
  edges = [dataclasses.replace(e, ops=tuple(ops.simplify(e.ops))) for e in comp]
  shardings: dict[str, tuple[ShardingAxisSpec, ...]] = {}
  while _collapse_one_tmp_identity(edges, shardings) or _merge_one_linear_pair(edges, live_targets):
    pass
  for edge in edges:
    if edge.sharding is not None:
      for t in edge.target_keys:
        if t in live_targets:
          shardings[t] = edge.sharding
  return edges, shardings


def _check_uniform_slices(
    slice_triples: Sequence[tuple[Sequence[str], Sequence[_Edge], Sequence[str]]]
) -> tuple[tuple[PlanStage, ...], tuple[str, ...]] | None:
  """Normalizes each slice DAG to template keys (`in_i`, `__t_i`) and verifies uniformity."""
  template: tuple[PlanStage, ...] | None = None
  slot_names: tuple[str, ...] | None = None
  for in_keys, s_edges, out_keys in slice_triples:
    key_map = {k: f"in_{i}" for i, k in enumerate(in_keys)}
    next_id = 0
    stages_list: list[PlanStage] = []
    for edge in s_edges:
      src_t = tuple(key_map[k] for k in edge.source_keys)
      tgt_t: list[str] = []
      for k in edge.target_keys:
        slot = f"__t_{next_id}"
        next_id += 1
        key_map[k] = slot
        tgt_t.append(slot)
      stages_list.append(PlanStage(src_t, tuple(tgt_t), edge.ops))
    stages, cur_slots = tuple(stages_list), tuple(key_map[k] for k in out_keys)
    if template is None:
      template, slot_names = stages, cur_slots
    elif stages != template or cur_slots != slot_names:
      return None
  return (template, slot_names) if (template is not None and slot_names is not None) else None


def _extract_scanned_sources(
    comp: Sequence[_Edge], src_leaves: Mapping[str, LeafSpec]
) -> tuple[tuple[str, ...], tuple[tuple[int, ...], ...], tuple[int, ...], list[tuple[str, ...]], list[_Edge]] | None:
  """Extracts 1- or 2-axis leading `src` unstack metadata for every root leaf in `comp`."""
  by_src: dict[str, list[_Edge]] = {}
  for edge in comp:
    if edge.stage == "src":
      for s in edge.source_keys:
        by_src.setdefault(s, []).append(edge)
  roots = tuple(dict.fromkeys(s for e in comp for s in e.source_keys if s in src_leaves))
  if not by_src or not roots:
    return None
  axes_list, rows_list, ext_set, used_ids = [], [], set(), set()
  for root in roots:
    matches = by_src.get(root, [])
    if len(matches) != 1 or (a1 := _op_axis(matches[0], "unstack", single_src=True)) is None:
      return None
    e1 = matches[0]
    if not all(t.startswith(_TMP) for t in e1.target_keys):
      axes_list.append((a1,))
      ext_set.add((len(e1.target_keys),))
      rows_list.append(list(e1.target_keys))
      used_ids.add(id(e1))
      continue
    s2 = [by_src[t][0] for t in e1.target_keys if len(by_src.get(t, ())) == 1]
    a2s = [_op_axis(e, "unstack", single_src=True) for e in s2]
    if (
        len(s2) != len(e1.target_keys)
        or any(a is None for a in a2s)
        or len(set(a2s)) != 1
        or len({len(e.target_keys) for e in s2}) != 1
    ):
      return None
    axes_list.append((a1, int(a2s[0])))
    ext_set.add((len(e1.target_keys), len(s2[0].target_keys)))
    rows_list.append([k for e in s2 for k in e.target_keys])
    used_ids.update((id(e1), *(id(e) for e in s2)))
  rest = [e for e in comp if id(e) not in used_ids]
  if len(ext_set) != 1 or any(e.stage == "src" for e in rest):
    return None
  return roots, tuple(axes_list), next(iter(ext_set)), list(zip(*rows_list, strict=True)), rest


def _chunk_windows(
    extents: tuple[int, ...], mode: PlanMode, layers_per_chunk: int | None
) -> list[tuple[int | None, int, int, tuple[int, ...], tuple[int, int] | None]]:
  """Returns `(cycle_slot, row_start, row_end, chunk_extents, layer_slice)` descriptors."""
  if len(extents) == 2 and mode == "scanned_source_vmap":
    num_slots, num_blocks = extents
    step = layers_per_chunk or num_blocks
    return [
        (
            slot,
            slot * num_blocks + start,
            slot * num_blocks + min(start + step, num_blocks),
            (min(start + step, num_blocks) - start,),
            (start, min(start + step, num_blocks)) if layers_per_chunk is not None else None,
        )
        for slot in range(num_slots)
        for start in range(0, num_blocks, step)
    ]
  total = extents[0] * extents[1] if len(extents) == 2 else extents[0]
  step = layers_per_chunk or total
  return [
      (
          None,
          start,
          min(start + step, total),
          (min(start + step, total) - start,) if layers_per_chunk is not None else extents,
          (start, min(start + step, total)) if layers_per_chunk is not None else None,
      )
      for start in range(0, total, step)
  ]


_Window: TypeAlias = tuple[int | None, int, int, tuple[int, ...], tuple[int, int] | None]


def _skip_dropped_rows(
    windows: Sequence[_Window], rows: Sequence[Sequence[str] | None], num_blocks: int
) -> list[_Window]:
  """Splits each chunk window into runs of rows that still have targets, so a dropped slice keeps the scan coalesced."""
  out: list[_Window] = []
  for slot, start, end, chunk_ext, l_slice in windows:
    base = slot * num_blocks if slot is not None else 0  # `layer_slice` counts blocks within the slot when one is set.
    run_start: int | None = None
    for i in range(start, end + 1):
      live = i < end and rows[i] is not None
      if live and run_start is None:
        run_start = i
      elif not live and run_start is not None:
        whole = (run_start, i) == (start, end)
        out.append(
            (
                slot,
                run_start,
                i,
                chunk_ext if whole else (i - run_start,),
                l_slice if whole else (run_start - base, i - base),
            )
        )
        run_start = None
  return out


def _collect_source_slices(
    slice_inputs: Sequence[Sequence[str]], rest: Sequence[_Edge], live_targets: set[str]
) -> tuple[list[tuple[Sequence[str], list[_Edge], list[str]]], list[list[str] | None]] | None:
  """Partitions downstream edges per unstacked source slice (None row = dropped slice); None on overlap or mismatch."""
  triples: list[tuple[Sequence[str], list[_Edge], list[str]]] = []
  out_rows: list[list[str] | None] = []
  used_rest: set[int] = set()
  for in_keys in slice_inputs:
    avail = set(in_keys)
    chosen = []
    for edge in rest:
      if all(s in avail for s in edge.source_keys):
        chosen.append(edge)
        avail.update(edge.target_keys)
    outs = [t for e in chosen for t in e.target_keys if t in live_targets] or [k for k in in_keys if k in live_targets]
    if not outs and not chosen:
      out_rows.append(None)
      continue
    if not outs or any(id(e) in used_rest for e in chosen):
      return None
    used_rest.update(id(e) for e in chosen)
    triples.append((in_keys, chosen, outs))
    out_rows.append(outs)
  return (triples, out_rows) if len(used_rest) == len(rest) else None


def _check_scanned_source_shapes(
    roots: Sequence[str],
    axes_per_src: Sequence[tuple[int, ...]],
    extents: tuple[int, ...],
    src_leaves: Mapping[str, LeafSpec],
) -> None:
  """Checks each scanned source leaf has the unstack axes and sizes its coalesced `src` rules name."""
  for root, axes in zip(roots, axes_per_src, strict=True):
    dims = list(src_leaves[root].shape)
    for ax, want in zip(axes, extents, strict=True):
      if not -len(dims) <= ax < len(dims) or dims.pop(ax) != want:
        raise PlanError(
            "shape_mismatch", [f"Scanned source {root!r} shape {src_leaves[root].shape} lacks {want} slices on axis {ax}"]
        )


def _try_coalesce_scanned_source(
    comp: Sequence[_Edge],
    src_leaves: Mapping[str, LeafSpec],
    live_targets: set[str],
    shardings: Mapping[str, tuple[ShardingAxisSpec, ...]],
    dst: Layout,
    layers_per_chunk: int | None,
) -> list[PlanGroup] | None:
  """Coalesces a uniform scanned-source component into `scanned_source_vmap` or `scanned_source_host`."""
  if (extracted := _extract_scanned_sources(comp, src_leaves)) is None:
    return None
  roots, axes_per_src, extents, slice_inputs, rest = extracted
  if (collected := _collect_source_slices(slice_inputs, rest, live_targets)) is None:
    return None
  if (norm := _check_uniform_slices(collected[0])) is None:
    return None
  _check_scanned_source_shapes(roots, axes_per_src, extents, src_leaves)
  template, slot_names = norm
  out_rows = collected[1]
  sharded = any(src_leaves[r].sharding is not None for r in roots)
  expands_2d = any(e.stage == "bridge" or (e.stage == "dst" and any("unstack" in op for op in e.ops)) for e in rest)
  # Offline 2D-expert export (no target sharding entry) gathers to host; sharded RL targets stay on device.
  host_export = dst.leaves is None and expands_2d and not any(k in shardings for row in out_rows if row for k in row)
  mode: PlanMode = "scanned_source_vmap" if (sharded and not host_export) else "scanned_source_host"
  rank_pres = _is_rank_preserving(roots, mode, template)
  spec = src_leaves[roots[0]]
  groups: list[PlanGroup] = []
  windows = _skip_dropped_rows(_chunk_windows(extents, mode, layers_per_chunk), out_rows, extents[-1])
  for slot, start, end, chunk_ext, l_slice in windows:
    sub = out_rows[start:end]
    tgts = {k: spec for row in sub for k in row}
    if mode == "scanned_source_vmap" and expands_2d and len(tgts) > _MAX_DEVICE_2D_EXPERT_OUTPUTS:
      raise PlanError(
          "output_size_exceeded",
          [
              f"Device 2D-expert group over {roots!r} returns {len(tgts)} arrays from one jit "
              f"(limit {_MAX_DEVICE_2D_EXPERT_OUTPUTS}); set a smaller layers_per_chunk"
          ],
      )
    t_order = {s: tuple(row[i] for row in sub) for i, s in enumerate(slot_names)}
    groups.append(
        PlanGroup(
            sources=roots,
            targets=tgts,
            mode=mode,
            stages=template,
            stacked_axes=axes_per_src,
            axis_extents=chunk_ext,
            target_order=t_order,
            cycle_slot=slot,
            layer_slice=l_slice,
            target_shardings={k: shardings[k] for k in tgts if k in shardings},
            rank_preserving=rank_pres,
        )
    )
  return groups


def _extract_target_stack_tree(
    tgt: str, prod_by_tgt: Mapping[str, _Edge]
) -> tuple[tuple[int, ...], list[tuple[str, tuple[int, ...]]], set[int]] | None:
  """Extracts 1- or 2-axis `dst` stack axes and `(canon_slice_key, write_coord)` list for one target."""
  e_top = prod_by_tgt.get(tgt)
  if e_top is None or e_top.stage != "dst" or (a_top := _op_axis(e_top, "stack", single_src=False)) is None:
    return None
  one_axis = (a_top,), [(k, (i,)) for i, k in enumerate(e_top.source_keys)], {id(e_top)}
  if not all(s.startswith(_TMP) for s in e_top.source_keys):
    return one_axis
  sub = [prod_by_tgt[s] for s in e_top.source_keys if s in prod_by_tgt and prod_by_tgt[s].stage == "dst"]
  a_inners = {_op_axis(e, "stack", single_src=False) for e in sub}
  if len(sub) != len(e_top.source_keys) or len(a_inners) != 1 or None in a_inners:
    return one_axis  # Inputs are not inner stacks (e.g. per-layer `dst` ops), so they stay in the per-slice body.
  inner_a = int(next(iter(a_inners)))
  final_block_a = inner_a + (1 if a_top <= inner_a else 0)
  entries = [(k, (slot_i, blk_i)) for slot_i, e in enumerate(sub) for blk_i, k in enumerate(e.source_keys)]
  return (a_top, final_block_a), entries, {id(e_top), *(id(e) for e in sub)}


def _collect_target_slices(
    trees: Sequence[tuple[tuple[int, ...], list[tuple[str, tuple[int, ...]]], set[int]]],
    body: Sequence[_Edge],
    src_leaves: Mapping[str, LeafSpec],
) -> tuple[list[tuple[tuple[str, ...], list[_Edge], list[str]]], list[tuple[str, ...]]] | None:
  """Partitions upstream host edges per stacked target slice, returning None on overlap or sharding."""
  triples: list[tuple[tuple[str, ...], list[_Edge], list[str]]] = []
  source_slices: list[tuple[str, ...]] = []
  used_body: set[int] = set()
  for i in range(len(trees[0][1])):
    slice_outs = [tr[1][i][0] for tr in trees]
    s_edges = list({id(e): e for k in slice_outs for e in _subgraph_from(k, body, reverse=True)}.values())
    seen_e = {id(e) for e in s_edges}
    srcs = _component_sources(s_edges, src_leaves) or tuple(dict.fromkeys(k for k in slice_outs if k in src_leaves))
    if (used_body & seen_e) or not srcs or any(src_leaves[s].sharding is not None for s in srcs):
      return None
    used_body.update(seen_e)
    triples.append((srcs, s_edges, slice_outs))
    source_slices.append(srcs)
  return (triples, source_slices) if len(used_body) == len(body) else None


def _try_coalesce_scanned_target(
    comp: Sequence[_Edge],
    src_leaves: Mapping[str, LeafSpec],
    live_targets: set[str],
    shardings: Mapping[str, tuple[ShardingAxisSpec, ...]],
) -> PlanGroup | None:
  """Coalesces uniform slices feeding 1+ stacked host target leaves into `scanned_target_host`."""
  comp_targets = [t for e in comp for t in e.target_keys if t in live_targets]
  if not comp_targets or any(e.stage == "src" for e in comp):
    return None
  prod_by_tgt = {t: e for e in comp for t in e.target_keys}
  raw_trees = [_extract_target_stack_tree(t, prod_by_tgt) for t in comp_targets]
  trees = [tr for tr in raw_trees if tr is not None]
  if len(trees) != len(comp_targets) or len({len(tr[1]) for tr in trees}) != 1:
    return None
  stack_ids = {eid for tr in trees for eid in tr[2]}
  body = [e for e in comp if id(e) not in stack_ids]
  collected = _collect_target_slices(trees, body, src_leaves)
  if collected is None or (norm := _check_uniform_slices(collected[0])) is None:
    return None
  template, slot_names = norm
  source_slices = collected[1]
  all_srcs = tuple(dict.fromkeys(s for row in source_slices for s in row))
  return PlanGroup(
      sources=all_srcs,
      targets={t: src_leaves[all_srcs[0]] for t in comp_targets},
      mode="scanned_target_host",
      stages=template,
      source_slices=tuple(source_slices),
      target_slice_key=dict(zip(comp_targets, slot_names, strict=True)),
      target_write_axes={t: tr[0] for t, tr in zip(comp_targets, trees, strict=True)},
      target_write_indices={t: tuple(c for _, c in tr[1]) for t, tr in zip(comp_targets, trees, strict=True)},
      target_shardings={t: shardings[t] for t in comp_targets if t in shardings},
      rank_preserving=False,
  )


def _group_from_edges(
    comp: Sequence[_Edge],
    src_leaves: Mapping[str, LeafSpec],
    live_targets: set[str],
    dst: Layout,
    layers_per_chunk: int | None,
) -> list[PlanGroup]:
  """Fuses, simplifies, and coalesces one edge component into 1+ `PlanGroup`s."""
  fused, shardings = _fuse_linear_edges(comp, live_targets)
  if (
      scanned_src := _try_coalesce_scanned_source(fused, src_leaves, live_targets, shardings, dst, layers_per_chunk)
  ) is not None:
    return scanned_src
  if (scanned_tgt := _try_coalesce_scanned_target(fused, src_leaves, live_targets, shardings)) is not None:
    return [scanned_tgt]
  sources = _component_sources(fused, src_leaves)
  targets = list(dict.fromkeys(t for e in fused for t in e.target_keys if t in live_targets))
  if not targets:
    return []
  spec = src_leaves[sources[0]] if sources else LeafSpec((), None)
  stages = tuple(PlanStage(e.source_keys, e.target_keys, e.ops) for e in fused)
  return [
      PlanGroup(
          sources=sources,
          targets={t: spec for t in targets},
          mode="unscanned",
          stages=stages,
          target_shardings={t: shardings[t] for t in targets if t in shardings},
          rank_preserving=_is_rank_preserving(sources, "unscanned", stages),
      )
  ]


def _second_read_groups(
    second_reads: Sequence[tuple[str, str, list[_Edge]]],
    upstream: Sequence[_Edge],
    src_leaves: Mapping[str, LeafSpec],
    dst_dropped: set[str],
) -> list[PlanGroup]:
  """Emits self-contained second-read groups for diverging canonical `Tie`s."""
  out: list[PlanGroup] = []
  for same_as, tie_name, tie_c in second_reads:
    extra = sorted(_real_keys(tie_c) - _real_keys(tie_c, targets=True) - {tie_name})
    if extra:
      raise PlanError("invalid_rule", [f"Second-read Tie {tie_name!r} cannot share dst.rules with {extra!r}"])
    up = _subgraph_from(same_as, upstream, reverse=True)
    srcs = _component_sources(up, src_leaves) or (same_as,)
    consumed = _real_keys(tie_c) - {tie_name}
    final = (_real_keys(tie_c, targets=True) - consumed - dst_dropped) if tie_c else {tie_name}
    if not final:
      continue
    stages = (
        *(PlanStage(e.source_keys, e.target_keys, e.ops) for e in up),
        PlanStage((same_as,), (tie_name,), ()),
        *(PlanStage(e.source_keys, e.target_keys, e.ops) for e in tie_c),
    )
    shardings = {t: e.sharding for e in tie_c for t in e.target_keys if t in final and e.sharding is not None}
    out.append(
        PlanGroup(
            sources=srcs,
            targets={t: src_leaves[srcs[0]] for t in sorted(final)},
            mode="unscanned",
            stages=stages,
            target_shardings=shardings,
        )
    )
  return out


def _attach_ties(groups: list[PlanGroup], all_ties: Sequence[tuple[str, str]], dst_dropped: set[str]) -> list[PlanGroup]:
  """Attaches post-`dst.rules` `tie_aliases` onto their producing `PlanGroup`."""
  owner = {t: i for i, g in enumerate(groups) for t in g.targets}
  per_group: dict[int, list[tuple[str, str]]] = {}
  for src_t, dst_t in all_ties:
    if dst_t in dst_dropped:
      continue
    if src_t not in owner:
      raise PlanError("unfired_rule", [f"Tied target source {src_t!r} was not produced"])
    if dst_t in owner:
      raise PlanError("invalid_rule", [f"Duplicate tied target key {dst_t!r}"])
    per_group.setdefault(owner[src_t], []).append((src_t, dst_t))
    owner[dst_t] = owner[src_t]
  out: list[PlanGroup] = []
  for idx, grp in enumerate(groups):
    ties = per_group.get(idx)
    if not ties:
      out.append(grp)
      continue
    new_targets = dict(grp.targets)
    for src_t, dst_t in ties:
      new_targets[dst_t] = new_targets[src_t]
    out.append(dataclasses.replace(grp, targets=new_targets, tie_aliases=(*grp.tie_aliases, *ties)))
  return out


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
  if dst.expert_axis_grouped is False and dst.names is not Names.HF:
    raise PlanError("invalid_rule", ["dst.expert_axis_grouped=False requires a Names.HF destination"])
  if src.leaves is None and (src.rules or any(not isinstance(r, Synthesize) for r in rules)):
    raise PlanError("invalid_rule", ["src.leaves is required unless all rules are Synthesize"])
  untyped = sorted(k for k, leaf in (src.leaves or {}).items() if leaf.dtype is None)
  if untyped:
    raise PlanError("invalid_rule", [f"src.leaves entry {k!r} needs a dtype" for k in untyped])
  return src.leaves or {}


def _wire_name(dt: np.dtype[Any]) -> str:
  name = _DTYPE_TO_WIRE.get(np.dtype(dt))
  if name is None:
    raise PlanError("dtype_mismatch", [f"Unsupported leaf dtype: {dt!r}"])
  return name


def check_cast_allowed(src_dt: np.dtype[Any], dst_dt: np.dtype[Any], *, allow_fp8_upcast: bool = False) -> None:
  """Raises `dtype_mismatch` unless the cast stays within float32/bfloat16/float16 (shared with `execute_manifest`)."""
  if src_dt == dst_dt:
    return
  if allow_fp8_upcast and src_dt == _FP8_E4M3 and dst_dt == np.dtype(np.float32):
    return
  if src_dt in _STD_FLOATS and dst_dt in _STD_FLOATS:
    return
  raise PlanError("dtype_mismatch", [f"Disallowed cast crossing FP8/int/bool/float64 boundary: {src_dt} -> {dst_dt}"])


def _eval_op_abstract(
    op: ops.Op, in_specs: Sequence[tuple[tuple[int, ...], np.dtype[Any]]]
) -> tuple[tuple[tuple[int, ...], np.dtype[Any]], ...]:
  """Traces one wire op via cached `jax.eval_shape`, wrapping shape errors as `shape_mismatch`."""
  cache_key = (json.dumps(op, sort_keys=True), tuple((sh, _wire_name(dt)) for sh, dt in in_specs))
  if (cached := _OP_EVAL_CACHE.get(cache_key)) is not None:
    return tuple((sh, ops.np_dtype(dt_name)) for sh, dt_name in cached)
  sds = tuple(jax.ShapeDtypeStruct(sh, ops.np_dtype(_wire_name(dt))) for sh, dt in in_specs)
  try:
    # Without x64, eval_shape would silently narrow int64/float64 leaves that host NumPy converts exactly.
    with jax.enable_x64():
      out_sds = jax.eval_shape(lambda *xs: ops.execute((op,), jnp, xs), *sds)
  except (ValueError, IndexError, TypeError, ZeroDivisionError) as exc:
    raise PlanError("shape_mismatch", [str(exc)]) from exc
  res = tuple((tuple(int(d) for d in s.shape), np.dtype(s.dtype)) for s in out_sds)
  _OP_EVAL_CACHE[cache_key] = tuple((sh, _wire_name(dt)) for sh, dt in res)
  return res


def _dst_explicit_cast_targets(dst_edges: Sequence[_Edge]) -> set[str]:
  """Records target keys whose fused `dst.rules` ancestry contains an explicit `cast` or `quantize_fp8`."""
  marked: set[str] = set()
  for edge in dst_edges:
    has_op = any(("cast" in op or "quantize_fp8" in op) for op in edge.ops)
    from_anc = any(s in marked for s in edge.source_keys)
    if has_op or from_anc:
      marked.update(edge.target_keys)
  return marked


def _src_precast_ops(
    leaf: LeafSpec, s_key: str, dst_keys: tuple[str, ...], src: Layout
) -> tuple[tuple[ops.Op, ...], bool]:
  """Returns `(cast_ops, did_fp8_upcast)` for one stored source leaf in Step 5a."""
  cur_dt = np.dtype(leaf.dtype)
  cast_ops: list[ops.Op] = []
  did_fp8 = False
  if src.fp8_source_upcast and cur_dt == _FP8_E4M3:
    cast_ops.append({"cast": {"src_dtype": "float8_e4m3fn", "dst_dtype": "float32"}})
    cur_dt, did_fp8 = np.dtype(np.float32), True
  if src.dtype_policy is not None and (want := src.dtype_policy((s_key,), dst_keys, cur_dt)) is not None:
    want_dt = np.dtype(want)
    check_cast_allowed(cur_dt, want_dt)
    if want_dt != cur_dt:
      cast_ops.append(_cast_op(cur_dt, want_dt))
  return tuple(cast_ops), did_fp8


def _prepend_src_casts(grp: PlanGroup, src: Layout, src_leaves: Mapping[str, LeafSpec]) -> tuple[PlanGroup, set[int]]:
  """Step 5a: prepends `fp8_source_upcast` and `src.dtype_policy` casts, each rewriting its input slot in place."""
  if not grp.sources or (not src.fp8_source_upcast and src.dtype_policy is None):
    return grp, set()
  rep_keys = grp.source_slices[0] if grp.mode == "scanned_target_host" else grp.sources
  in_slots = grp.sources if grp.mode == "unscanned" else tuple(f"in_{i}" for i in range(len(rep_keys)))
  pre_stages, fp8_ids, dst_keys = [], set(), tuple(grp.targets)
  casts = [_src_precast_ops(src_leaves[k], k, dst_keys, src) for k in rep_keys]
  # The per-slice template holds one cast per input, so every slice must resolve to the same casts.
  other_rows = grp.source_slices[1:] if grp.mode == "scanned_target_host" else ()
  if any([_src_precast_ops(src_leaves[k], k, dst_keys, src) for k in row] != casts for row in other_rows):
    raise PlanError("dtype_mismatch", [f"Non-uniform src.dtype_policy across slices of {tuple(grp.targets)!r}"])
  for slot, (cast_ops, did_fp8) in zip(in_slots, casts, strict=True):
    if not cast_ops:
      continue
    # In place, so several readers of one source (or a later in-place rewrite of it) all see the cast value.
    pre_stages.append(PlanStage((slot,), (slot,), cast_ops))
    if did_fp8:
      fp8_ids.add(len(pre_stages) - 1)
  if not pre_stages:
    return grp, set()
  if not grp.stages and grp.mode == "unscanned" and len(pre_stages) == 1:
    return (
        dataclasses.replace(grp, stages=(PlanStage((grp.sources[0],), (next(iter(grp.targets)),), pre_stages[0].ops),)),
        fp8_ids,
    )
  return dataclasses.replace(grp, stages=(*pre_stages, *grp.stages)), fp8_ids


def _normalize_stage_ops(
    stage: PlanStage,
    in_specs: list[tuple[tuple[int, ...], np.dtype[Any]]],
    *,
    allow_fp8_upcast: bool,
) -> tuple[tuple[ops.Op, ...], list[tuple[tuple[int, ...], np.dtype[Any]]], int]:
  """Normalizes/elides casts, checks FP8/quant boundaries, and returns `(ops, out_specs, peak_bytes)`."""
  cur = list(in_specs)
  kept: list[ops.Op] = []
  peak = sum(math.prod(sh) * dt.itemsize for sh, dt in cur)
  for op in stage.ops:
    op_name, kw = next(iter(op.items()))
    if op_name == "cast":
      src_dt, dst_dt = ops.np_dtype(str(kw["src_dtype"])), ops.np_dtype(str(kw["dst_dtype"]))
      cur_dts = {dt for _, dt in cur}
      if len(cur_dts) != 1:
        raise PlanError("dtype_mismatch", [f"Heterogeneous dtypes entering cast: {sorted(str(d) for d in cur_dts)}"])
      cur_dt = next(iter(cur_dts))
      if cur_dt == src_dt == dst_dt:
        continue
      check_cast_allowed(src_dt, dst_dt, allow_fp8_upcast=allow_fp8_upcast)
      check_cast_allowed(cur_dt, dst_dt, allow_fp8_upcast=allow_fp8_upcast)
      if cur_dt == dst_dt:
        continue
      op = {"cast": {"src_dtype": _wire_name(cur_dt), "dst_dtype": _wire_name(dst_dt)}}
    elif op_name == "quantize_fp8":
      bad = [dt for _, dt in cur if dt not in _STD_FLOATS]
      if bad:
        raise PlanError("dtype_mismatch", [f"quantize_fp8 requires float32/bfloat16/float16 input, got {bad!r}"])
    cur = list(_eval_op_abstract(op, cur))
    kept.append(op)
    peak = max(peak, sum(math.prod(sh) * dt.itemsize for sh, dt in cur))
  return tuple(kept), cur, peak


def _rep_slice_inputs(
    grp: PlanGroup, src_leaves: Mapping[str, LeafSpec]
) -> dict[str, tuple[tuple[int, ...], np.dtype[Any]]]:
  """Builds representative 1-slice `(shape, dtype)` inputs and checks scanned slice uniformity."""
  if grp.mode == "scanned_target_host":
    first_slice = [(src_leaves[s].shape, np.dtype(src_leaves[s].dtype)) for s in grp.source_slices[0]]
    for row in grp.source_slices[1:]:
      if [(src_leaves[s].shape, np.dtype(src_leaves[s].dtype)) for s in row] != first_slice:
        raise PlanError("shape_mismatch", [f"Non-uniform source slices feeding scanned targets {tuple(grp.targets)!r}"])
    return {f"in_{i}": spec for i, spec in enumerate(first_slice)}
  if grp.mode in ("scanned_source_vmap", "scanned_source_host"):
    out: dict[str, tuple[tuple[int, ...], np.dtype[Any]]] = {}
    for i, (s_key, axes) in enumerate(zip(grp.sources, grp.stacked_axes, strict=True)):
      leaf = src_leaves[s_key]
      dims = list(leaf.shape)
      for ax in axes:
        del dims[ax % len(dims)]
      out[f"in_{i}"] = (tuple(dims), np.dtype(leaf.dtype))
    return out
  return {s: (src_leaves[s].shape, np.dtype(src_leaves[s].dtype)) for s in grp.sources}


def _cast_op(src_dt: np.dtype[Any], dst_dt: np.dtype[Any]) -> ops.Op:
  return {"cast": {"src_dtype": _wire_name(src_dt), "dst_dtype": _wire_name(dst_dt)}}


def _append_dst_tail_casts(
    grp: PlanGroup,
    env: dict[str, tuple[tuple[int, ...], np.dtype[Any]]],
    dst: Layout,
    dst_explicit: set[str],
    slot_to_targets: Mapping[str, Sequence[str]],
) -> tuple[PlanGroup, int]:
  """Step 5b post-hook: applies `dst.dtype_policy` per output leaf via 1-output tail stages."""
  if dst.dtype_policy is None:
    return grp, 0
  needed: dict[str, tuple[np.dtype[Any], np.dtype[Any]]] = {}
  for slot, concrete_tgts in slot_to_targets.items():
    if any(t in dst_explicit for t in concrete_tgts):
      continue
    cur_dt = env[slot][1]
    resolved = {
        np.dtype(w) if (w := dst.dtype_policy(grp.sources, (t,), cur_dt)) is not None else cur_dt for t in concrete_tgts
    }
    if len(resolved) != 1:
      raise PlanError("dtype_mismatch", [f"Non-uniform dst.dtype_policy across scanned targets {concrete_tgts!r}"])
    want_dt = next(iter(resolved))
    check_cast_allowed(cur_dt, want_dt)
    if want_dt != cur_dt:
      needed[slot] = (cur_dt, want_dt)
  if not needed:
    return grp, 0

  if not grp.stages:
    # A group without stages is one stored leaf or one stacked target, so it has exactly one slot.
    only_slot, (cur_dt, want_dt) = next(iter(needed.items()))
    out_k = next(iter(grp.targets)) if grp.mode == "unscanned" else f"{_TMP}tail_0"
    env[out_k] = (env[only_slot][0], want_dt)
    new_order = {out_k if k == only_slot else k: v for k, v in grp.target_order.items()}
    new_sk = {t: out_k if v == only_slot else v for t, v in grp.target_slice_key.items()}
    return (
        dataclasses.replace(
            grp,
            stages=(PlanStage((only_slot,), (out_k,), (_cast_op(cur_dt, want_dt),)),),
            target_order=new_order,
            target_slice_key=new_sk,
        ),
        math.prod(env[only_slot][0]) * want_dt.itemsize,
    )

  # Only the last writer of a key is cast, so an in-place rewrite is never cast twice.
  last_writer = {k: i for i, st in enumerate(grp.stages) for k in st.target_keys}
  new_stages, extra_peak = [], 0
  for idx, st in enumerate(grp.stages):
    hits = {k for k in st.target_keys if k in needed and last_writer[k] == idx}
    if not hits:
      new_stages.append(st)
      continue
    if len(st.target_keys) == 1:
      slot = st.target_keys[0]
      cur_dt, want_dt = needed[slot]
      new_stages.append(PlanStage(st.source_keys, st.target_keys, (*st.ops, _cast_op(cur_dt, want_dt))))
      env[slot] = (env[slot][0], want_dt)
      extra_peak = max(extra_peak, math.prod(env[slot][0]) * want_dt.itemsize)
      continue
    tmp_outs = tuple(f"{_TMP}tail:{t}" for t in st.target_keys)
    new_stages.append(PlanStage(st.source_keys, tmp_outs, st.ops))
    # Tail stages follow their producer directly so later readers of a sibling output still find it.
    for tmp_t, real_t in zip(tmp_outs, st.target_keys, strict=True):
      cast_pair = needed[real_t] if real_t in hits else None
      new_stages.append(PlanStage((tmp_t,), (real_t,), (_cast_op(*cast_pair),) if cast_pair else ()))
      if cast_pair:
        env[real_t] = (env[real_t][0], cast_pair[1])
        extra_peak = max(extra_peak, math.prod(env[real_t][0]) * cast_pair[1].itemsize)
  return dataclasses.replace(grp, stages=tuple(new_stages)), extra_peak


def _lift_target_specs(grp: PlanGroup, env: Mapping[str, tuple[tuple[int, ...], np.dtype[Any]]]) -> dict[str, LeafSpec]:
  """Computes final `LeafSpec`s for all targets of `grp` via analytic axis lifting."""
  if grp.mode in ("scanned_source_vmap", "scanned_source_host"):
    return {t: LeafSpec(env[slot][0], env[slot][1]) for slot, tgts in grp.target_order.items() for t in tgts}
  if grp.mode == "scanned_target_host":
    out: dict[str, LeafSpec] = {}
    for tgt, slot in grp.target_slice_key.items():
      sh, dt = list(env[slot][0]), env[slot][1]
      axes, coords = grp.target_write_axes[tgt], grp.target_write_indices[tgt]
      rank = len(sh) + len(axes)
      # A two-axis block axis is derived from non-negative stack axes, so only a single axis is normalized.
      axes = (axes[0] % rank,) if len(axes) == 1 and -rank <= axes[0] < 0 else axes
      if not all(0 <= ax < rank for ax in axes):
        raise PlanError("shape_mismatch", [f"Stack axes {axes} do not fit rank-{rank} target {tgt!r}"])
      extents_by_axis = {ax: max(c[pos] for c in coords) + 1 for pos, ax in enumerate(axes)}
      for ax in sorted(extents_by_axis):
        sh.insert(ax, extents_by_axis[ax])
      out[tgt] = LeafSpec(tuple(sh), dt)
    return out
  if not grp.stages and len(grp.sources) == 1:
    only_t = next(iter(grp.targets))
    return {only_t: LeafSpec(*env[grp.sources[0]])}
  return {t: LeafSpec(*env[t]) for t in grp.targets if t in env}


def _trace_group(
    grp: PlanGroup,
    src: Layout,
    dst: Layout,
    src_leaves: Mapping[str, LeafSpec],
    dst_explicit: set[str],
) -> tuple[PlanGroup, int]:
  """Runs Steps 5a & 5b on one non-`Synthesize` `PlanGroup`; returns `(updated_group, peak_bytes)`."""
  if grp.synthesize_fill is not None:
    return grp, 0
  grp, fp8_upcast_ids = _prepend_src_casts(grp, src, src_leaves)
  env = _rep_slice_inputs(grp, src_leaves)
  live = {k: math.prod(sh) * dt.itemsize for k, (sh, dt) in env.items()}
  peak = sum(live.values())
  new_stages: list[PlanStage] = []
  for st_idx, st in enumerate(grp.stages):
    in_specs = [env[k] for k in st.source_keys]
    norm_ops, out_specs, st_peak = _normalize_stage_ops(st, in_specs, allow_fp8_upcast=st_idx in fp8_upcast_ids)
    # Tensors the stage does not read stay allocated while it runs.
    peak = max(peak, st_peak + sum(b for k, b in live.items() if k not in st.source_keys))
    if len(out_specs) != len(st.target_keys):
      raise PlanError("shape_mismatch", [f"Ops yield {len(out_specs)} tensors for target keys {st.target_keys!r}"])
    # Like `convert`, a stage frees the temporaries it reads; a stage without ops only renames its inputs.
    for k in st.source_keys:
      if k.startswith(_TMP) or not norm_ops:
        live.pop(k, None)
    for k, spec in zip(st.target_keys, out_specs, strict=True):
      env[k] = spec
      live[k] = math.prod(spec[0]) * spec[1].itemsize
    peak = max(peak, sum(live.values()))
    new_stages.append(PlanStage(st.source_keys, st.target_keys, norm_ops))
  grp = dataclasses.replace(grp, stages=tuple(new_stages))

  if grp.mode in ("scanned_source_vmap", "scanned_source_host"):
    slot_to_tgts: dict[str, Sequence[str]] = dict(grp.target_order)
  elif grp.mode == "scanned_target_host":
    slots = dict.fromkeys(grp.target_slice_key.values())
    slot_to_tgts = {s: tuple(t for t, slot in grp.target_slice_key.items() if slot == s) for s in slots}
  elif not grp.stages and len(grp.sources) == 1:
    slot_to_tgts = {grp.sources[0]: (next(iter(grp.targets)),)}
  else:
    slot_to_tgts = {t: (t,) for t in grp.targets if t in env}

  grp, tail_peak = _append_dst_tail_casts(grp, env, dst, dst_explicit, slot_to_tgts)
  # A tail cast writes its output while the tensors left by the stages are still allocated.
  peak = max(peak, sum(live.values()) + tail_peak)
  if grp.mode == "scanned_source_vmap":
    peak *= math.prod(grp.axis_extents)
  new_targets = _lift_target_specs(grp, env)
  for src_t, dst_t in grp.tie_aliases:
    new_targets[dst_t] = new_targets[src_t]
  rank_pres = _is_rank_preserving(grp.sources, grp.mode, grp.stages)
  return dataclasses.replace(grp, targets=new_targets, rank_preserving=rank_pres), peak


def _check_named_sharding_divisible(key: str, shape: tuple[int, ...], sharding: Any) -> list[str]:
  """Checks that a concrete `NamedSharding` fits the rank of `shape` and every partitioned axis divides it."""
  if not isinstance(sharding, jax.sharding.NamedSharding):
    return []
  if len(sharding.spec) > len(shape):
    return [f"{key!r}: sharding spec rank {len(sharding.spec)} exceeds tensor rank {len(shape)}"]
  errs: list[str] = []
  for dim, ax_spec in enumerate(sharding.spec):
    if ax_spec is None:
      continue
    axes = (ax_spec,) if isinstance(ax_spec, str) else tuple(ax_spec)
    div = math.prod(sharding.mesh.shape[a] for a in axes)
    if shape[dim] % div != 0:
      errs.append(f"{key!r}: shape {shape} dim {dim} not divisible by {axes} ({div})")
  return errs


def _validate_dst_leaves(groups: list[PlanGroup], dst_leaves: Mapping[str, LeafSpec]) -> list[PlanGroup]:
  """Step 6: checks coverage, shapes, dtypes, and concrete `NamedSharding` divisibility."""
  produced = {t: spec for g in groups for t, spec in g.targets.items()}
  missing = sorted(set(dst_leaves) - set(produced))
  extra = sorted(set(produced) - set(dst_leaves))
  if missing or extra:
    raise PlanError("unmapped_target", [*(f"missing: {k!r}" for k in missing), *(f"unexpected: {k!r}" for k in extra)])
  expected = [(k, dst_leaves[k]) for k in sorted(dst_leaves)]
  shape_errs = [f"{k!r}: {produced[k].shape} != {e.shape}" for k, e in expected if produced[k].shape != e.shape]
  dtype_errs = [
      f"{k!r}: {produced[k].dtype} != {e.dtype}"
      for k, e in expected
      if e.dtype is not None and produced[k].dtype != np.dtype(e.dtype)
  ]
  shard_errs = [err for k, e in expected for err in _check_named_sharding_divisible(k, produced[k].shape, e.sharding)]
  if shape_errs:
    raise PlanError("shape_mismatch", shape_errs)
  if dtype_errs:
    raise PlanError("dtype_mismatch", dtype_errs)
  if shard_errs:
    raise PlanError("sharding_indivisible", shard_errs)
  return [
      dataclasses.replace(
          g,
          targets={t: LeafSpec(spec.shape, spec.dtype, dst_leaves[t].sharding) for t, spec in g.targets.items()},
      )
      for g in groups
  ]


def _check_byte_and_group_limits(
    groups: Sequence[PlanGroup],
    peaks: Sequence[int],
    src_leaves: Mapping[str, LeafSpec],
    multiplier: float,
) -> None:
  """Enforces non-uniform traced-group ceiling and `max_output_bytes_multiplier`."""
  non_uniform = sum(1 for g in groups if g.mode == "unscanned" and g.synthesize_fill is None)
  if non_uniform > _MAX_NON_UNIFORM_TRACED_GROUPS:
    raise PlanError(
        "invalid_rule",
        [f"Non-uniform traced group count {non_uniform} exceeds ceiling {_MAX_NON_UNIFORM_TRACED_GROUPS}"],
    )
  src_bytes = sum(math.prod(s.shape) * np.dtype(s.dtype).itemsize for s in src_leaves.values() if s.dtype is not None)
  if src_bytes <= 0:
    return
  limit = src_bytes * multiplier
  out_bytes = sum(
      math.prod(spec.shape) * np.dtype(spec.dtype).itemsize
      for g in groups
      if g.synthesize_fill is None
      for spec in g.targets.values()
      if spec.dtype is not None
  )
  max_peak = max(peaks, default=0)
  if out_bytes > limit or max_peak > limit:
    raise PlanError(
        "output_size_exceeded",
        [f"output={out_bytes}B or peak_intermediate={max_peak}B exceeds {multiplier}x source ({src_bytes}B)"],
    )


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
  fwd_src = [_Edge(r.source_keys, r.target_keys, r.ops, r.sharding, "src") for r in src.rules]
  _validate_edges(fwd_src)
  src_inv = [
      _Edge(_tag_tmp(r.target_keys, "src"), _tag_tmp(r.source_keys, "src"), tuple(ops.invert(r.ops)), None, "src")
      for r in reversed(fwd_src)
  ]
  _validate_edges(src_inv)
  fam_edges, src_drops, src_suppress, dst_ties, dst_synths = _partition_rules(rules, src.names, dst.names)
  live_src_inv, active_canon, suppressed = _resolve_src_stage(src_leaves, src_inv, src_drops, src_suppress, allow_unused)

  dst_dropped, same_ns = set(dst.dropped_keys), src.names is dst.names
  live_fam, canon_dst, pruned_src = _resolve_family_stage(fam_edges, active_canon, suppressed, dst_dropped, same_ns)
  live_src_inv, _ = _prune_dead_edges(live_src_inv, pruned_src)

  bridge = _build_expert_bridge(canon_dst, live_fam, src_leaves, src_inv) if dst.expert_axis_grouped is False else []
  post_bridge = (canon_dst - _real_keys(bridge)) | _real_keys(bridge, targets=True)
  raw_dst = [
      _Edge(_tag_tmp(r.source_keys, "dst"), _tag_tmp(r.target_keys, "dst"), r.ops, r.sharding, "dst") for r in dst.rules
  ]
  _validate_edges(raw_dst)
  # A skipped rule still consumes its sources, so they do not pass through (same as execute_manifest).
  dst_consumed = _real_keys(raw_dst)
  dst_edges, fam_ties, second_reads = _apply_family_ties(
      dst_ties, post_bridge, dst_dropped, _live_dst_edges(raw_dst, dst_dropped), dst_consumed
  )

  missing_dst = sorted(_real_keys(dst_edges) - post_bridge)
  if missing_dst:
    raise PlanError("unfired_rule", [f"dst.rules missing canonical source key: {k!r}" for k in missing_dst])

  upstream = [*live_src_inv, *live_fam, *bridge]
  all_edges = [*upstream, *dst_edges]
  live_targets = (_real_keys(dst_edges, targets=True) | (post_bridge - dst_consumed)) - dst_dropped
  groups: list[PlanGroup] = []
  for comp in _connected_components(all_edges):
    groups.extend(_group_from_edges(comp, src_leaves, live_targets, dst, layers_per_chunk))
  if same_ns:
    pass_through = sorted(post_bridge - _real_keys(live_src_inv, targets=True) - dst_consumed)
    groups.extend(
        PlanGroup(sources=(k,), targets={k: src_leaves[k]}, mode="unscanned", stages=(), rank_preserving=True)
        for k in pass_through
        if k in src_leaves
    )
  groups.extend(_second_read_groups(second_reads, upstream, src_leaves, dst_dropped))
  groups.extend(
      PlanGroup(
          sources=(),
          targets={s.name: LeafSpec(tuple(s.shape), np.dtype(s.dtype))},
          mode="unscanned",
          stages=(),
          synthesize_fill=float(s.fill),
      )
      for s in dst_synths
      if s.name not in dst_dropped
  )
  groups = _attach_ties(groups, [*fam_ties, *dst.tied_keys], dst_dropped)
  dst_explicit = _dst_explicit_cast_targets([*dst_edges, *(e for _, _, tie_c in second_reads for e in tie_c)])
  traced: list[PlanGroup] = []
  peaks: list[int] = []
  for grp in groups:
    t_grp, peak = _trace_group(grp, src, dst, src_leaves, dst_explicit)
    traced.append(t_grp)
    peaks.append(peak)
  _check_byte_and_group_limits(traced, peaks, src_leaves, max_output_bytes_multiplier)
  if dst.leaves is not None:
    traced = _validate_dst_leaves(traced, dst.leaves)
  return _finalize_plan(traced)
