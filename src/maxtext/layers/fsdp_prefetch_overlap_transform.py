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

"""Post-scheduler XLA HLO transform for FSDP weight prefetching.

Hoists async collective starts (weight all-gathers and deferred weight-gradient
reduce-scatters) to the start of each layer and sinks their matching async dones
to the end of each layer in the entry computation and every scan `while` loop
body, while preserving per-SparseCore FIFO queue ordering and leaving host-offload
transfers in their existing XLA schedule.
"""

import collections
from collections.abc import Collection, Iterable, Mapping, Sequence
import dataclasses
import json
import re

from jax._src.lib import hlo as _hlo
import jax.extend.xla as jex_xla

from maxtext.utils import max_logging

_DEFAULT_TRANSFORM_NAME = "fsdp_prefetch_overlap_transform"

_ASYNC_PAIRS: Mapping[str, str] = {
    "kAsyncStart": "kAsyncDone",
    "kAllGatherStart": "kAllGatherDone",
    "kAllReduceStart": "kAllReduceDone",
    "kCollectivePermuteStart": "kCollectivePermuteDone",
}
_ASYNC_START_OPCODES = frozenset(_ASYNC_PAIRS)
_ASYNC_DONE_OPCODES = frozenset(_ASYNC_PAIRS.values())
_DONE_TO_START_OPCODE: Mapping[str, str] = {done: start for start, done in _ASYNC_PAIRS.items()}

# Lightweight slicing, view, and barrier ops pulled along with the async start
# they feed or the async done they consume.
_DATA_FORMATTING_OPCODES = frozenset(
    {
        "kAdd",
        "kBitcast",
        "kBitcastConvert",
        "kBroadcast",
        "kClamp",
        "kCompare",
        "kConcatenate",
        "kConstant",
        "kConvert",
        "kCopy",
        "kDynamicSlice",
        "kDynamicUpdateSlice",
        "kGetTupleElement",
        "kIota",
        "kOptimizationBarrier",
        "kPad",
        "kReshape",
        "kSelect",
        "kSlice",
        "kSubtract",
        "kTranspose",
        "kTuple",
    }
)
_DATA_FORMATTING_CUSTOM_CALLS = frozenset({"AllocateBuffer"})
_FUSION_INTERNAL_EXTRA_OPCODES = frozenset({"kParameter", "kReduce"})
# Named scope that only the `enable_batch_split` engine puts on its ops (see `batch_split.BATCH_SPLIT_HLO_MARKER`).
# The transform switches to compute-epoch scheduling only when this exact token is in the module, so prefetch-only
# compiles keep the legacy schedule even if a function, file or stack frame name contains "batch_split".
BATCH_SPLIT_HLO_MARKER = "maxtext_batch_split_engine_v1"
# Extra plumbing opcodes enabled only on batch-split modules (static FP8 scale multiply + send/recv offset math).
_BATCH_SPLIT_EXTRA_DATA_FORMATTING_OPCODES = frozenset(
    {"kAnd", "kMultiply", "kPartitionId", "kReduceWindow", "kShiftRightLogical"}
)

_CONTROL_PREDECESSORS_RE = re.compile(r"control-predecessors=\{([^}]*)\}")
_CALLS_RE = re.compile(r"\bcalls=(%?[\w.\-]+)")
_CUSTOM_CALL_TARGET_RE = re.compile(r'custom_call_target="([^"]*)"')
_BODY_RE = re.compile(r"\bbody=(%?[\w.\-]+)")
_INSTRUCTION_NAME_RE = re.compile(r"%([\w.\-]+)")
_ASYNC_THREAD_RE = re.compile(r'async_execution_thread="([^"]+)"')
_CORE_IDS_RE = re.compile(r'"core_ids":\s*\[([^\]]*)\]')
_NON_COLLECTIVE_DMA_OP_RE = re.compile(r"\bdynamic-(?:update-)?slice-(?:start|done)\(")
_ENTRY_RE = re.compile(r"^ENTRY %([\w.\-]+)", re.MULTILINE)
_GTE_INDEX_RE = re.compile(r"\bindex=(\d+)\b")

_HOST_MEMORY_SPACE = "S(5)"


class ScheduleTransformError(Exception):
  """Raised when the transform cannot produce a valid schedule."""


@dataclasses.dataclass(frozen=True)
class ScheduleGraph:
  """One computation's schedule and dependency graph."""

  order: tuple[str, ...]
  opcodes: Mapping[str, str]
  operands: Mapping[str, tuple[str, ...]]
  users: Mapping[str, tuple[str, ...]]
  control_preds: Mapping[str, tuple[str, ...]]
  control_succs: Mapping[str, tuple[str, ...]]
  data_formatting: frozenset[str]
  pinned: frozenset[str]
  param_prefix_len: int
  root: str
  queues: Mapping[str, str]

  def positions(self) -> dict[str, int]:
    return {name: i for i, name in enumerate(self.order)}


@dataclasses.dataclass(frozen=True)
class AsyncPair:
  """An async start paired with its matching async done."""

  start: str
  done: str


def _is_reachable(
    start: str,
    target: str,
    adj: Mapping[str, Sequence[str]],
) -> bool:
  """Returns True if `target` is reachable from `start` following directed edges in `adj`."""
  if start == target:
    return True
  seen = {start}
  stack = [start]
  while stack:
    cur = stack.pop()
    for nxt in adj.get(cur, ()):
      if nxt == target:
        return True
      if nxt not in seen:
        seen.add(nxt)
        stack.append(nxt)
  return False


def _trace_async_start(
    done_node: str,
    opcodes: Mapping[str, str],
    operands: Mapping[str, Sequence[str]],
) -> tuple[str | None, frozenset[str]]:
  """Walks operand 0 of an async done (through any `kAsyncUpdate`) to its matching async start."""
  async_starts = _ASYNC_START_OPCODES | frozenset({"kHostAsyncStart"})
  cur = done_node
  chain: list[str] = []
  while operands.get(cur):
    nxt = operands[cur][0]
    op = opcodes.get(nxt)
    if op in async_starts:
      return nxt, frozenset(chain)
    if op == "kAsyncUpdate":
      chain.append(nxt)
      cur = nxt
    else:
      break
  return None, frozenset()


def _collect_carry_readers(
    gtes: Sequence[str],
    root: str,
    exclude: frozenset[str],
    opcodes: Mapping[str, str],
    operands: Mapping[str, Sequence[str]],
    users: Mapping[str, Sequence[str]],
    done_of_start: Mapping[str, str],
    gte_indices: Mapping[str, int] | None = None,
) -> set[str]:
  """Collects all readers of `param0#slot` through zero-copy views/barriers and async-start->done."""
  async_start_like = _ASYNC_START_OPCODES | frozenset({"kHostAsyncStart", "kAsyncUpdate"})
  gte_idx_map = gte_indices or {}
  readers: set[str] = set()
  stack: list[tuple[str, tuple[int, ...]]] = [(g, ()) for g in gtes]
  seen: set[tuple[str, tuple[int, ...]]] = set(stack)

  def _push(nxt: tuple[str, tuple[int, ...]]) -> None:
    if nxt not in seen:
      seen.add(nxt)
      stack.append(nxt)

  while stack:
    node, tuple_path = stack.pop()
    for u in users.get(node, ()):
      if u == root or u in exclude:
        continue
      op = opcodes.get(u)
      if op == "kTuple":
        for idx, oper in enumerate(operands.get(u, ())):
          if oper == node:
            _push((u, (idx, *tuple_path)))
        continue
      if op == "kOptimizationBarrier" or (not tuple_path and op in ("kBitcast", "kReshape")):
        _push((u, tuple_path))
        continue
      if op == "kGetTupleElement":
        if not tuple_path:
          _push((u, ()))
        elif (idx := gte_idx_map.get(u)) is None or idx == tuple_path[0]:
          _push((u, tuple_path[1:]))
        continue
      readers.add(u)
      if not tuple_path and op in async_start_like:
        done_u = done_of_start.get(u)
        if done_u is not None and done_u != root and done_u not in exclude:
          readers.add(done_u)
  return readers


def _peel_carry_view_chain(
    root_elem: str,
    gtes: Sequence[str],
    orig_pos: Mapping[str, int],
    opcodes: Mapping[str, str],
    operands: Mapping[str, Sequence[str]],
    users: Mapping[str, Sequence[str]],
    control_succs: Mapping[str, Sequence[str]],
) -> list[str]:
  """Traces back from `root_elem` through single-user zero-copy views (`kBitcast`, `kReshape`)."""
  chain = [root_elem]
  cur = root_elem
  while opcodes.get(cur) in ("kBitcast", "kReshape") and operands.get(cur):
    nxt = operands[cur][0]
    if nxt not in orig_pos or nxt in gtes or opcodes.get(nxt) == "kParameter":
      break
    if set(users.get(nxt, ())) != {cur} or any(cs != cur for cs in control_succs.get(nxt, ())):
      break
    chain.append(nxt)
    cur = nxt
  return chain


def _while_carry_anti_deps(
    order: Sequence[str],
    opcodes: Mapping[str, str],
    operands: Mapping[str, Sequence[str]],
    control_preds: Mapping[str, Sequence[str]],
    gte_param_indices: Mapping[str, int],
    *,
    gte_indices: Mapping[str, int] | None = None,
) -> tuple[dict[str, list[str]], list[tuple[str, tuple[str, ...], frozenset[str], str]], frozenset[str]]:
  """Analyzes while-loop carry slots for buffer write-after-read anti-dependencies.

  In a `while` loop body, loop-carry inputs (`get-tuple-element(param0, i)`) and carry
  outputs (`root` operand `i`, whether a `copy` or an `async-done` whose buffer is written
  starting at its matching `async-start`) may alias the same buffer across iterations.
  Ensure each carry write is scheduled strictly after all reads of the corresponding carry
  input (including through the `async-done` of any async collective reading it) so neither
  the incoming schedule nor async hoisting/sinking can overwrite a live carry buffer.

  Returns:
    war_preds: mapping `write_target -> [reader_or_done, ...]` of acyclic WAR control preds.
    carry_entries: list of `(write_target, sink_bundle, readers, repair_kind)` tuples where
      `repair_kind` is `"copy"`, `"async"`, or `"none"`.
    protected_nodes: set of carry-writer / view-chain nodes to exclude from `data_formatting`.
  """
  if not order or not gte_param_indices:
    return {}, [], frozenset()
  root = order[-1]
  if opcodes.get(root) != "kTuple":
    return {}, [], frozenset()

  orig_pos = {name: i for i, name in enumerate(order)}
  users: dict[str, list[str]] = {name: [] for name in order}
  control_succs: dict[str, list[str]] = {name: [] for name in order}
  done_of_start: dict[str, str] = {}
  async_done_ops = _ASYNC_DONE_OPCODES | frozenset({"kHostAsyncDone"})
  for name in order:
    ops = operands.get(name, ())
    for o in ops:
      if o in users:
        users[o].append(name)
    for cp in control_preds.get(name, ()):
      if cp in control_succs:
        control_succs[cp].append(name)
    if opcodes.get(name) in async_done_ops and ops:
      start_node, updates = _trace_async_start(name, opcodes, operands)
      if start_node is not None:
        done_of_start[start_node] = name
      for u in updates:
        done_of_start[u] = name

  gtes_by_slot: dict[int, list[str]] = collections.defaultdict(list)
  for gte_name, slot in gte_param_indices.items():
    if gte_name in orig_pos:
      gtes_by_slot[slot].append(gte_name)

  # Incremental forward dependency graph (updated as WAR edges are added) guarantees acyclicity.
  fwd_adj: dict[str, list[str]] = {name: list(dict.fromkeys((*users[name], *control_succs[name]))) for name in order}
  async_start_ops = _ASYNC_START_OPCODES | frozenset({"kHostAsyncStart"})

  # Process `kCopy` and `async-done` carry writers before general writers so cross-slot cycles
  # prioritize protecting explicit buffer copies and async prefetches.
  root_ops = list(enumerate(operands.get(root, ())))
  war_preds: dict[str, list[str]] = collections.defaultdict(list)
  carry_entries: list[tuple[str, tuple[str, ...], frozenset[str], str]] = []
  protected: set[str] = set()

  def _slot_priority(item: tuple[int, str]) -> int:
    _, elem = item
    op = opcodes.get(elem)
    if op == "kCopy" or op in async_done_ops or op in ("kBitcast", "kReshape"):
      return 0
    return 1

  for slot, root_elem in sorted(root_ops, key=_slot_priority):
    gtes = gtes_by_slot.get(slot)
    if not gtes or root_elem not in orig_pos or root_elem in gtes or opcodes.get(root_elem) == "kParameter":
      continue
    chain = _peel_carry_view_chain(root_elem, gtes, orig_pos, opcodes, operands, users, control_succs)
    w_def = chain[-1]
    if w_def in gtes or opcodes.get(w_def) == "kParameter":
      continue
    sink_set = frozenset(chain)
    sink_bundle = tuple(sorted(chain, key=orig_pos.__getitem__))

    if opcodes.get(w_def) in async_done_ops:
      w_start, updates = _trace_async_start(w_def, opcodes, operands)
      if w_start is None or w_start not in orig_pos:
        continue
      write_target = w_start
      exclude_set = sink_set | updates | {w_start}
      allowed_out = exclude_set | {root}
      isolated = all(
          all(u in allowed_out for u in users.get(m, ())) and all(cs in allowed_out for cs in control_succs.get(m, ()))
          for m in exclude_set
      )
      repair_kind = "async" if (isolated and not updates) else "none"
    else:
      write_target = w_def
      exclude_set = sink_set
      allowed_out = sink_set | {root}
      isolated = all(
          all(u in allowed_out for u in users.get(m, ())) and all(cs in allowed_out for cs in control_succs.get(m, ()))
          for m in sink_set
      )
      repair_kind = "copy" if (isolated and opcodes.get(w_def) not in async_start_ops) else "none"

    readers = _collect_carry_readers(
        gtes, root, exclude_set, opcodes, operands, users, done_of_start, gte_indices=gte_indices
    )
    if not readers:
      continue
    acyclic_readers = {r for r in readers if not _is_reachable(write_target, r, fwd_adj)}
    if repair_kind == "none":
      acyclic_readers = {r for r in acyclic_readers if orig_pos[r] < orig_pos[write_target]}
    if not acyclic_readers:
      continue

    preds_for_writer = war_preds[write_target]
    for r in sorted(acyclic_readers, key=orig_pos.__getitem__):
      if r not in preds_for_writer:
        preds_for_writer.append(r)
        fwd_adj[r].append(write_target)
    carry_entries.append((write_target, sink_bundle, frozenset(acyclic_readers), repair_kind))
    protected.update(sink_set)

  return war_preds, carry_entries, frozenset(protected)


def _derive_fence_preds(
    order: Sequence[str],
    opcodes: Mapping[str, str],
    fences: Collection[str],
) -> dict[str, list[str]]:
  """Derives control predecessor edges separating async collectives from nested-while fences."""
  fence_preds: dict[str, list[str]] = collections.defaultdict(list)
  if not fences:
    return fence_preds
  fence_set = frozenset(fences)
  fence: str | None = None
  for name in order:
    if opcodes.get(name) in _ASYNC_START_OPCODES and fence is not None:
      fence_preds[name].append(fence)
    if name in fence_set:
      fence = name
  fence = None
  for name in reversed(order):
    if name in fence_set:
      fence = name
    elif fence is not None and opcodes.get(name) in _ASYNC_DONE_OPCODES:
      if name not in fence_preds[fence]:
        fence_preds[fence].append(name)
  return fence_preds


def queue_resources(queue: str | None) -> tuple[str, ...]:
  """Expands a composite queue tag like `'sparsecore:0,1'` into per-core FIFO resources.

  Each physical SparseCore executes an independent in-order FIFO queue, so a multi-core op
  (`sparsecore:0,1`) participates in both `sparsecore:0` and `sparsecore:1` FIFO queues.
  """
  if queue is None:
    return ()
  if ":" in queue:
    thread, cores = queue.split(":", 1)
    parts = tuple(dict.fromkeys(f"{thread}:{c.strip()}" for c in cores.split(",") if c.strip()))
    if parts:
      return parts
  return (queue,)


def _queue_start_done_orders(
    opcodes: Mapping[str, str],
    operands: Mapping[str, Sequence[str]],
    queues: Mapping[str, str],
    order: Sequence[str],
) -> dict[str, tuple[tuple[str, ...], tuple[str, ...]]]:
  """Returns `resource -> (start_order, done_start_order)` across async pairs (walking any `kAsyncUpdate`)."""
  if not queues:
    return {}
  present = frozenset(order)
  async_done_ops = _ASYNC_DONE_OPCODES | frozenset({"kHostAsyncDone"})
  start_of_done: dict[str, str] = {}
  paired_starts: set[str] = set()
  for name in order:
    if opcodes.get(name) in async_done_ops:
      start_node, _ = _trace_async_start(name, opcodes, operands)
      if start_node is not None and start_node in present and start_node in queues:
        start_of_done[name] = start_node
        paired_starts.add(start_node)
  starts_by_q: dict[str, list[str]] = collections.defaultdict(list)
  dones_by_q: dict[str, list[str]] = collections.defaultdict(list)
  for name in order:
    if name in paired_starts:
      for r in queue_resources(queues[name]):
        starts_by_q[r].append(name)
    if name in start_of_done:
      s = start_of_done[name]
      for r in queue_resources(queues[s]):
        dones_by_q[r].append(s)
  return {q: (tuple(s_order), tuple(dones_by_q.get(q, ()))) for q, s_order in starts_by_q.items()}


def _validate_queue_fifo(
    opcodes: Mapping[str, str],
    operands: Mapping[str, Sequence[str]],
    queues: Mapping[str, str],
    order: Sequence[str],
    orig_order: Sequence[str] | None = None,
) -> None:
  """Verifies per-queue FIFO ordering, or exact order preservation if `orig_order` was already non-FIFO."""
  cur = _queue_start_done_orders(opcodes, operands, queues, order)
  orig = _queue_start_done_orders(opcodes, operands, queues, orig_order) if orig_order is not None else None
  for q, (s_order, d_order) in cur.items():
    if d_order == s_order:
      continue
    if orig is not None and orig.get(q) == (s_order, d_order):
      continue
    raise ScheduleTransformError(f"Queue {q} violates FIFO ordering (starts {list(s_order)}, dones {list(d_order)}).")


def _is_valid_repaired_order(
    order: Sequence[str],
    orig_order: Sequence[str],
    opcodes: Mapping[str, str],
    operands: Mapping[str, Sequence[str]],
    all_preds: Mapping[str, Sequence[str]],
    queues: Mapping[str, str],
) -> bool:
  """Returns True if `order` respects operands, control/WAR/fence predecessors, pinning, and queue FIFO."""
  if len(order) != len(orig_order) or set(order) != set(orig_order):
    return False
  if order[-1] != orig_order[-1]:
    return False
  param_prefix_len = next((i for i, n in enumerate(orig_order) if opcodes.get(n) != "kParameter"), len(orig_order))
  if tuple(order[:param_prefix_len]) != tuple(orig_order[:param_prefix_len]):
    return False
  pos = {name: i for i, name in enumerate(order)}
  for name in order:
    p_name = pos[name]
    for dep in operands.get(name, ()):
      if dep in pos and pos[dep] >= p_name:
        return False
    for dep in all_preds.get(name, ()):
      if dep in pos and pos[dep] >= p_name:
        return False
  try:
    _validate_queue_fifo(opcodes, operands, queues, order, orig_order=orig_order)
  except ScheduleTransformError:
    return False
  return True


def _repair_while_carry_writes(
    order: Sequence[str],
    opcodes: Mapping[str, str],
    operands: Mapping[str, Sequence[str]],
    control_preds: Mapping[str, Sequence[str]],
    war_preds: Mapping[str, Sequence[str]],
    fence_preds: Mapping[str, Sequence[str]],
    carry_entries: Sequence[tuple[str, tuple[str, ...], frozenset[str], str]],
    queues: Mapping[str, str],
    fences: Collection[str] = (),
) -> tuple[tuple[str, ...], frozenset[str]]:
  """Repairs incoming while-loop carry writes scheduled before reads of their aliased inputs.

  Non-async carry writers (such as `kCopy`) are sunk immediately before `root` to a fixed point so
  cross-slot WAR dependencies between isolated writers remain ordered. Async carry writers
  (`async-start` -> `async-done`) have `async-start` placed strictly after all predecessors and
  `async-done` (with any single-user view chain to `root`) capped at both queue FIFO mates and any
  following nested-while fence from the original order. If the repaired order violates any dependency,
  fence, or FIFO constraint, the original order is returned unchanged.

  Returns:
    `(repaired_order, repaired_nodes)` where `repaired_nodes` contains only writer chains moved during repair.
  """
  orig_order = tuple(order)
  if not orig_order or not carry_entries:
    return orig_order, frozenset()
  present = frozenset(orig_order)
  all_preds: dict[str, tuple[str, ...]] = {}
  for name in orig_order:
    merged = dict.fromkeys(
        p for p in (*control_preds.get(name, ()), *war_preds.get(name, ()), *fence_preds.get(name, ())) if p in present
    )
    all_preds[name] = tuple(merged)

  current = list(orig_order)
  root = current[-1]
  repaired_nodes: set[str] = set()
  fence_set = frozenset(f for f in fences if f in present)

  # Map each async writer start to the earliest fence following its done in the original order.
  first_fence_cap: dict[str, str] = {}
  orig_pos0 = {name: i for i, name in enumerate(orig_order)}
  orig_fences = [name for name in orig_order if name in fence_set]
  for w_start, sink_bundle, _, kind in carry_entries:
    if kind != "async":
      continue
    done_pos = orig_pos0[sink_bundle[0]]
    cap = next((f for f in orig_fences if orig_pos0[f] > done_pos), root)
    first_fence_cap[w_start] = cap

  def _sink_violating_copies() -> None:
    nonlocal current
    copy_entries = [
        (w_def, sink_bundle, readers)
        for w_def, sink_bundle, readers, kind in carry_entries
        if kind == "copy" and not any(m in queues for m in sink_bundle)
    ]
    if not copy_entries:
      return
    for _ in range(len(copy_entries) + 1):
      moved_any = False
      for w_def, sink_bundle, readers in copy_entries:
        pos = {name: i for i, name in enumerate(current)}
        preds = [p for p in (*readers, *war_preds.get(w_def, ())) if p in pos]
        if preds and pos[w_def] <= max(pos[p] for p in preds):
          bundle_set = frozenset(sink_bundle)
          ordered_bundle = [n for n in current if n in bundle_set]
          rest = [n for n in current if n not in bundle_set]
          root_idx = rest.index(root)
          current = rest[:root_idx] + ordered_bundle + rest[root_idx:]
          repaired_nodes.update(sink_bundle)
          moved_any = True
      if not moved_any:
        break

  # 1. Sink violating non-async carry writers (e.g. `kCopy`) right before `root`, honoring cross-slot WAR edges.
  _sink_violating_copies()

  # 2. Repair violating async carry writers (`w_start` -> `sink_bundle` ending at `root`) respecting fences & FIFO.
  async_entries = [
      (w_start, sink_bundle, readers) for w_start, sink_bundle, readers, kind in carry_entries if kind == "async"
  ]
  moved_bundle_by_start: dict[str, tuple[str, ...]] = {}
  affected_resources: set[str | None] = set()
  for _ in range(len(async_entries) + 1):
    cur_pos = {name: i for i, name in enumerate(current)}
    viol_async = []
    for w_start, sink_bundle, readers in async_entries:
      preds = tuple(p for p in (*readers, *war_preds.get(w_start, ())) if p in cur_pos)
      if not preds:
        continue
      last_read = max(cur_pos[p] for p in preds)
      if cur_pos[w_start] <= last_read:
        viol_async.append((last_read, cur_pos[w_start], w_start, sink_bundle, preds))
    if not viol_async:
      break
    viol_async.sort(key=lambda item: (item[0], item[1]))
    for _, _, w_start, sink_bundle, preds in viol_async:
      pos = {name: i for i, name in enumerate(current)}
      last_read = max(pos[p] for p in preds)
      if pos[w_start] <= last_read:
        current.remove(w_start)
        anchor_pos = max(current.index(p) for p in preds)
        current.insert(anchor_pos + 1, w_start)
      moved_bundle_by_start[w_start] = sink_bundle
      repaired_nodes.update(sink_bundle)
      res = queue_resources(queues.get(w_start))
      if res:
        affected_resources.update(res)
      else:
        affected_resources.add(None)

  if moved_bundle_by_start:
    # Map every async start (walking through any `kAsyncUpdate` chain) to its done for strict per-core FIFO.
    async_done_ops = _ASYNC_DONE_OPCODES | frozenset({"kHostAsyncDone"})
    done_of_start: dict[str, str] = {}
    for name in current:
      if opcodes.get(name) in async_done_ops:
        start_node, updates = _trace_async_start(name, opcodes, operands)
        if start_node is not None:
          done_of_start[start_node] = name
        for u in updates:
          done_of_start[u] = name

    if None in affected_resources:
      starts_unqueued = [s for s in current if s in moved_bundle_by_start and queues.get(s) is None]
      for s in starts_unqueued:
        bundle_set = frozenset(moved_bundle_by_start[s])
        ordered_bundle = [n for n in current if n in bundle_set]
        rest = [n for n in current if n not in bundle_set]
        cap_idx = rest.index(first_fence_cap.get(s, root))
        current = rest[:cap_idx] + ordered_bundle + rest[cap_idx:]

    if any(r is not None for r in affected_resources):
      # Walk all queued starts in reverse so multi-core starts honor every core's FIFO cap
      # simultaneously alongside any nested-while fence cap.
      cap_by_resource: dict[str, str] = {}
      for s in reversed([n for n in current if queue_resources(queues.get(n))]):
        s_res = queue_resources(queues.get(s))
        if s not in moved_bundle_by_start:
          done_s = done_of_start.get(s)
          for r in s_res if done_s is not None else ():
            cap_by_resource[r] = done_s  # type: ignore[assignment]
          continue
        bundle_set = frozenset(moved_bundle_by_start[s])
        ordered_bundle = [n for n in current if n in bundle_set]
        rest = [n for n in current if n not in bundle_set]
        cap_idx = min(
            rest.index(c) for c in (first_fence_cap.get(s, root), *(cap_by_resource.get(r, root) for r in s_res))
        )
        current = rest[:cap_idx] + ordered_bundle + rest[cap_idx:]
        for r in s_res:
          cap_by_resource[r] = ordered_bundle[0]

    # Re-sink any isolated non-async carry writer now preceded by a moved async reader via WAR edges.
    _sink_violating_copies()

  if not repaired_nodes:
    return orig_order, frozenset()
  if not _is_valid_repaired_order(current, orig_order, opcodes, operands, all_preds, queues):
    return orig_order, frozenset()
  return tuple(current), frozenset(repaired_nodes)


def make_schedule_graph(
    order: Sequence[str],
    opcodes: Mapping[str, str],
    operands: Mapping[str, Sequence[str]],
    *,
    control_preds: Mapping[str, Sequence[str]] | None = None,
    data_formatting: Iterable[str] = (),
    queues: Mapping[str, str] | None = None,
    fences: Iterable[str] = (),
    gte_param_indices: Mapping[str, int] | None = None,
    gte_indices: Mapping[str, int] | None = None,
) -> ScheduleGraph:
  """Builds a `ScheduleGraph`, deriving users, control successors, and fences."""
  order = tuple(order)
  present = set(order)
  if not order or len(present) != len(order):
    raise ScheduleTransformError("Schedule must be non-empty without duplicate instructions.")

  control_preds = control_preds or {}
  queues = {k: v for k, v in (queues or {}).items() if k in present}
  fences = frozenset(fences)
  # Derive nested-while fence edges from the original order so carry repair cannot cross a fence.
  fence_preds = _derive_fence_preds(order, opcodes, fences)
  war_preds: dict[str, list[str]] = {}
  protected_writers: frozenset[str] = frozenset()
  if gte_param_indices:
    war_preds, carry_entries, _ = _while_carry_anti_deps(
        order, opcodes, operands, control_preds, gte_param_indices, gte_indices=gte_indices
    )
    order, protected_writers = _repair_while_carry_writes(
        order, opcodes, operands, control_preds, war_preds, fence_preds, carry_entries, queues, fences
    )
    final_pos = {name: i for i, name in enumerate(order)}
    war_preds = {
        writer: [p for p in preds if p in final_pos and final_pos[p] < final_pos[writer]]
        for writer, preds in war_preds.items()
    }
  operand_map: dict[str, tuple[str, ...]] = {}
  control_pred_lists: dict[str, list[str]] = {}
  user_lists: dict[str, list[str]] = {name: [] for name in order}
  control_succ_lists: dict[str, list[str]] = {name: [] for name in order}

  for name in order:
    operand_map[name] = tuple(o for o in operands.get(name, ()) if o in present)
    preds = [p for p in control_preds.get(name, ()) if p in present]
    for extra in (*war_preds.get(name, ()), *fence_preds.get(name, ())):
      if extra in present and extra not in preds:
        preds.append(extra)
    control_pred_lists[name] = preds

  control_pred_map = {name: tuple(control_pred_lists[name]) for name in order}
  for name in order:
    for operand in operand_map[name]:
      user_lists[operand].append(name)
    for pred in control_pred_map[name]:
      control_succ_lists[pred].append(name)

  root = order[-1]
  param_prefix_len = next((i for i, n in enumerate(order) if opcodes.get(n) != "kParameter"), len(order))
  pinned = frozenset([name for name in order if opcodes.get(name) == "kParameter"] + [root])
  return ScheduleGraph(
      order=order,
      opcodes=dict(opcodes),
      operands=operand_map,
      users={name: tuple(user_lists[name]) for name in order},
      control_preds=control_pred_map,
      control_succs={name: tuple(control_succ_lists[name]) for name in order},
      data_formatting=frozenset(n for n in data_formatting if n in present and n not in protected_writers),
      pinned=pinned,
      param_prefix_len=param_prefix_len,
      root=root,
      queues=queues,
  )


def find_async_pairs(graph: ScheduleGraph) -> list[AsyncPair]:
  """Finds async start/done pairs in schedule order of the done instruction."""
  pairs: list[AsyncPair] = []
  for name in graph.order:
    opcode = graph.opcodes[name]
    if opcode == "kAsyncUpdate":
      raise ScheduleTransformError(f"kAsyncUpdate is not supported (instruction {name}).")
    if opcode not in _ASYNC_DONE_OPCODES:
      continue
    operands = graph.operands[name]
    expected = _DONE_TO_START_OPCODE[opcode]
    if not operands or graph.opcodes.get(operands[0]) != expected:
      raise ScheduleTransformError(f"Async done {name} ({opcode}) has no {expected} as operand 0.")
    pairs.append(AsyncPair(start=operands[0], done=name))
  return pairs


def _closure(graph: ScheduleGraph, seed: str, edges: Mapping[str, tuple[str, ...]]) -> frozenset[str]:
  """Grows a bundle from `seed` along `edges` through data-formatting ops."""
  bundle, stack = {seed}, [seed]
  while stack:
    for neighbor in edges[stack.pop()]:
      if neighbor not in bundle and neighbor not in graph.pinned and neighbor in graph.data_formatting:
        bundle.add(neighbor)
        stack.append(neighbor)
  return frozenset(bundle)


def earliest_slot(graph: ScheduleGraph, bundle: frozenset[str], positions: Mapping[str, int]) -> int:
  """Returns the lowest schedule index `bundle` can start at."""
  slot = graph.param_prefix_len
  for member in bundle:
    for dep in (*graph.operands[member], *graph.control_preds[member]):
      if dep not in bundle and positions[dep] + 1 > slot:
        slot = positions[dep] + 1
  return slot


def latest_slot(graph: ScheduleGraph, bundle: frozenset[str], positions: Mapping[str, int]) -> int:
  """Returns the highest schedule index `bundle` can end at (before `root`)."""
  slot = positions[graph.root] - 1
  for member in bundle:
    for dep in (*graph.users[member], *graph.control_succs[member]):
      if dep not in bundle and positions[dep] - 1 < slot:
        slot = positions[dep] - 1
  return slot


def prune_bundle_for_start(
    graph: ScheduleGraph, seed: str, bundle: frozenset[str], positions: Mapping[str, int], min_slot: int = 0
) -> tuple[frozenset[str], int]:
  """Shrinks a start bundle until no member would be dragged later."""
  current = set(bundle)
  while True:
    slot = earliest_slot(graph, frozenset(current), positions)
    dropped = {m for m in current if positions[m] < max(slot, min_slot)}
    if seed in dropped:
      if positions[seed] < slot:
        raise ScheduleTransformError(f"Async start {seed} precedes its own lower bound {slot}.")
      dropped.discard(seed)
    if not dropped:
      return frozenset(current), slot
    current -= dropped


def prune_bundle_for_done(
    graph: ScheduleGraph, seed: str, bundle: frozenset[str], positions: Mapping[str, int], max_slot: int | None = None
) -> tuple[frozenset[str], int]:
  """Shrinks a done bundle until no member would be dragged earlier."""
  current = set(bundle)
  while True:
    slot = latest_slot(graph, frozenset(current), positions)
    target = slot if max_slot is None else min(slot, max_slot)
    dropped = {m for m in current if positions[m] > target}
    if not dropped:
      return frozenset(current), slot
    if seed in dropped:
      alone = frozenset({seed})
      if earliest_slot(graph, alone, positions) > target:
        raise ScheduleTransformError(f"Async done {seed} cannot move back to its queue cap {target}.")
      return alone, latest_slot(graph, alone, positions)
    current -= dropped


def _move_to_start_slot(order: Sequence[str], bundle: frozenset[str], slot: int) -> list[str]:
  members = [name for name in order if name in bundle]
  rest = [name for name in order if name not in bundle]
  index = slot - sum(1 for name in order[:slot] if name in bundle)
  return rest[:index] + members + rest[index:]


def _move_to_end_slot(order: Sequence[str], bundle: frozenset[str], slot: int) -> list[str]:
  members = [name for name in order if name in bundle]
  rest = [name for name in order if name not in bundle]
  split = len(rest) - (len(order) - 1 - slot)
  return rest[:split] + members + rest[split:]


def _move_before(order: Sequence[str], bundle: frozenset[str], anchor: str) -> list[str]:
  members = [name for name in order if name in bundle]
  rest = [name for name in order if name not in bundle]
  index = rest.index(anchor)
  return rest[:index] + members + rest[index:]


@dataclasses.dataclass(frozen=True)
class _RescheduleContext:
  """Immutable inputs shared across queue-order repair attempts."""

  graph: ScheduleGraph
  starts: tuple[str, ...]
  dones: tuple[str, ...]
  done_of_start: Mapping[str, str]
  start_of_done: Mapping[str, str]
  start_bundles: Mapping[str, frozenset[str]]
  raw_start_slots: Mapping[str, int]


def _earliest_queue_push_index(
    ctx: _RescheduleContext,
    done: str,
    completion_order: Sequence[str],
    start_slots: Mapping[str, int],
) -> int | None:
  """Returns the earliest `completion_order` index sharing a core queue with `done` that raised its start."""
  s = ctx.start_of_done[done]
  res_set = frozenset(queue_resources(ctx.graph.queues.get(s)))
  if not res_set:
    return None
  idx_d = completion_order.index(done)
  raw_slot = ctx.raw_start_slots[s]
  for i in range(idx_d):
    s_other = ctx.start_of_done[completion_order[i]]
    if res_set.intersection(queue_resources(ctx.graph.queues.get(s_other))) and start_slots[s_other] > raw_slot:
      return i
  return None


def _find_blocking_queue_done(
    ctx: _RescheduleContext,
    bad_done: str,
    completion_order: Sequence[str],
    start_slots: Mapping[str, int],
) -> tuple[str, int] | None:
  """Finds a queued done whose start-slot push caused `bad_done` to miss its deadline."""
  idx = _earliest_queue_push_index(ctx, bad_done, completion_order, start_slots)
  if idx is not None:
    return bad_done, idx
  visited = {bad_done}
  queue = collections.deque([bad_done])
  while queue:
    node = queue.popleft()
    for pred in (*ctx.graph.operands[node], *ctx.graph.control_preds[node]):
      if pred in visited:
        continue
      visited.add(pred)
      if pred in ctx.done_of_start:
        cand_done = ctx.done_of_start[pred]
        cand_idx = _earliest_queue_push_index(ctx, cand_done, completion_order, start_slots)
        if cand_idx is not None:
          return cand_done, cand_idx
      queue.append(pred)
  return None


def _reschedule_once(
    ctx: _RescheduleContext,
    completion_order: Sequence[str],
    *,
    check_feasibility: bool = True,
) -> tuple[tuple[str, ...] | None, tuple | None]:
  """Runs start hoisting and FIFO-capped done sinking for a fixed `completion_order`."""
  graph = ctx.graph
  start_slots = dict(ctx.raw_start_slots)
  last_on_queue: dict[str, int] = {}
  for d in completion_order:
    s = ctx.start_of_done[d]
    resources = queue_resources(graph.queues.get(s))
    if resources:
      if s in start_slots:
        floor = max((last_on_queue[r] for r in resources if r in last_on_queue), default=-1)
        if start_slots[s] < floor:
          start_slots[s] = floor
      for r in resources:
        last_on_queue[r] = start_slots[s]

  done_rank = {d: i for i, d in enumerate(completion_order)}
  start_bubble_order = sorted(
      sorted(ctx.starts, reverse=True),
      key=lambda s: (-start_slots[s], -done_rank.get(ctx.done_of_start[s], -1)),
  )
  current = list(graph.order)
  for s in start_bubble_order:
    pos = {name: i for i, name in enumerate(current)}
    floor = pos[graph.order[start_slots[s] - 1]] + 1 if start_slots.get(s, 0) > 0 else 0
    bundle, slot = prune_bundle_for_start(graph, s, ctx.start_bundles[s], pos, floor)
    current = _move_to_start_slot(current, bundle, max(slot, floor))

  # Re-probe dones against the hoisted schedule (checking feasibility against each done's pruned
  # data-formatting bundle when `check_feasibility` is enabled) and sink them right with FIFO caps.
  pos = {name: i for i, name in enumerate(current)}
  done_bundles, done_slots = {}, {}
  for d in ctx.dones:
    if check_feasibility:
      s = ctx.start_of_done[d]
      for dep in (*graph.users[s], *graph.control_succs[s]):
        if dep != d and pos[dep] <= pos[s]:
          return None, ("start", d, start_slots)
    try:
      d_bundle, d_slot = prune_bundle_for_done(graph, d, _closure(graph, d, graph.users), pos)
    except ScheduleTransformError:
      if not check_feasibility:
        raise
      return None, ("start", d, start_slots)
    if check_feasibility and earliest_slot(graph, d_bundle, pos) > d_slot + 1:
      return None, ("start", d, start_slots)
    done_bundles[d], done_slots[d] = d_bundle, d_slot
  issue = dict(pos)
  # Transitively cap `done_slots` across shared per-core resources in reverse issue order so
  # non-transitive multi-core overlap (e.g. sc1 < sc0,1 < sc0) places tighter later-issued dones
  # before earlier-issued ones instead of pulling an intermediate multi-core done ahead of them.
  eff_done_slots = dict(done_slots)
  min_slot_by_res: dict[str, int] = {}
  for d in sorted(ctx.dones, key=lambda d: issue[ctx.start_of_done[d]], reverse=True):
    res = queue_resources(graph.queues.get(ctx.start_of_done[d]))
    slot = min((min_slot_by_res[r] for r in res if r in min_slot_by_res), default=eff_done_slots[d])
    slot = min(slot, eff_done_slots[d])
    eff_done_slots[d] = slot
    for r in res:
      min_slot_by_res[r] = min(slot, min_slot_by_res.get(r, slot))
  total = len(graph.order)
  done_bubble_order = sorted(ctx.dones, key=lambda d: (-(total - 1 - eff_done_slots[d]), -issue[ctx.start_of_done[d]], d))
  placed: list[str] = []
  for d in done_bubble_order:
    pos = {name: i for i, name in enumerate(current)}
    res_set = frozenset(queue_resources(graph.queues.get(ctx.start_of_done[d])))
    cappers = [
        other
        for other in placed
        if res_set
        and res_set.intersection(queue_resources(graph.queues.get(ctx.start_of_done[other])))
        and issue[ctx.start_of_done[other]] > issue[ctx.start_of_done[d]]
    ]
    capper = min(cappers, key=pos.__getitem__, default=None)
    cap = None if capper is None else pos[capper] - 1
    try:
      bundle, probe_slot = prune_bundle_for_done(graph, d, done_bundles[d], pos, cap)
    except ScheduleTransformError as err:
      if not check_feasibility:
        raise
      return None, ("cap", d, capper, err)
    slot = probe_slot if cap is None else min(probe_slot, cap)
    if capper is not None and slot < probe_slot:
      current = _move_before(current, bundle, capper)
    else:
      current = _move_to_end_slot(current, bundle, slot)
    placed.append(d)
  return tuple(current), None


def reschedule(graph: ScheduleGraph, *, use_compute_epochs: bool = False) -> tuple[str, ...]:
  """Schedules async starts at the start of each layer and async dones at the end."""
  pairs = find_async_pairs(graph)
  if not pairs:
    return graph.order
  done_of_start = {p.start: p.done for p in pairs}
  start_of_done = {p.done: p.start for p in pairs}
  starts = tuple(p.start for p in pairs)
  dones = tuple(p.done for p in pairs)
  positions = graph.positions()

  start_bundles, raw_start_slots = {}, {}
  for s in starts:
    start_bundles[s], raw_start_slots[s] = prune_bundle_for_start(graph, s, _closure(graph, s, graph.operands), positions)
  done_bundles, done_slots = {}, {}
  for d in dones:
    done_bundles[d], done_slots[d] = prune_bundle_for_done(graph, d, _closure(graph, d, graph.users), positions)

  if use_compute_epochs:
    # Group shared-queue starts by non-formatting `kCustomCall` phase (`splash_mha`, `gmm_v2`,
    # `tgmm_v2`, `ragged_gather_tc`) without `kFusion` bucket cliffs, so collectives ready in the
    # same inter-kernel gap break ties purely by `done_slot` (avoiding pre-kernel collectives
    # capping cross-kernel `dispatch_bwd` / `combine_bwd` completions).
    cc_prefix = [0] * (len(graph.order) + 1)
    for idx, name in enumerate(graph.order):
      w = 1 if (name not in graph.data_formatting and graph.opcodes.get(name) == "kCustomCall") else 0
      cc_prefix[idx + 1] = cc_prefix[idx] + w
    completion_order = sorted(
        dones,
        key=lambda d: (
            cc_prefix[max(raw_start_slots.get(start_of_done[d], 0), 0)],
            done_slots[d],
            raw_start_slots.get(start_of_done[d], -1),
            d,
        ),
    )
  else:
    # Rank shared-queue completions by (start_slot + done_slot, done_slot, start_slot, done)
    # and raise start floors so each FIFO queue issues in completion order.
    completion_order = sorted(
        dones,
        key=lambda d: (
            raw_start_slots.get(start_of_done[d], -1) + done_slots[d],
            done_slots[d],
            raw_start_slots.get(start_of_done[d], -1),
            d,
        ),
    )

  ctx = _RescheduleContext(
      graph=graph,
      starts=starts,
      dones=dones,
      done_of_start=done_of_start,
      start_of_done=start_of_done,
      start_bundles=start_bundles,
      raw_start_slots=raw_start_slots,
  )
  if not use_compute_epochs:
    result, _ = _reschedule_once(ctx, completion_order, check_feasibility=False)
    assert result is not None
    return result
  seen_orders: set[tuple[str, ...]] = set()
  max_repairs = max(32, len(dones) * 4)
  for _ in range(max_repairs):
    order_key = tuple(completion_order)
    if order_key in seen_orders:
      raise ScheduleTransformError("Cyclic queue ordering conflict during rescheduling.")
    seen_orders.add(order_key)
    result, failure = _reschedule_once(ctx, completion_order)
    if result is not None:
      return result
    assert failure is not None
    if failure[0] == "start":
      _, bad_done, start_slots = failure
      repair = _find_blocking_queue_done(ctx, bad_done, completion_order, start_slots)
      if repair is None:
        q = graph.queues.get(start_of_done[bad_done])
        raise ScheduleTransformError(
            f"Async done {bad_done} (queue {q}) cannot follow its start {start_of_done[bad_done]}."
        )
      mover, target_idx = repair
      completion_order.remove(mover)
      completion_order.insert(target_idx, mover)
      if tuple(completion_order) in seen_orders:
        q = graph.queues.get(start_of_done[mover])
        raise ScheduleTransformError(f"Async done {mover} (queue {q}) has cyclic queue constraints.")
    else:
      _, d, capper, err = failure
      q = graph.queues.get(start_of_done[d])
      if capper is None:
        raise err
      idx_d = completion_order.index(d)
      idx_cap = completion_order.index(capper)
      if idx_d < idx_cap:
        completion_order.pop(idx_cap)
        completion_order.insert(idx_d, capper)
        if tuple(completion_order) not in seen_orders:
          continue
      raise ScheduleTransformError(f"{err} (queue {q}, capper {capper})") from err
  raise ScheduleTransformError(f"Exceeded {max_repairs} queue ordering repairs during rescheduling.")


def validate_order(graph: ScheduleGraph, order: Sequence[str]) -> None:
  """Verifies that `order` is a legal topological schedule for `graph`."""
  if len(order) != len(graph.order) or set(order) != set(graph.order):
    raise ScheduleTransformError(f"Schedule changed instruction set (len {len(order)} vs {len(graph.order)}).")
  positions = {name: i for i, name in enumerate(order)}
  for name in order:
    for operand in graph.operands[name]:
      if positions[operand] >= positions[name]:
        raise ScheduleTransformError(f"{name} is scheduled before its operand {operand}.")
    for pred in graph.control_preds[name]:
      if positions[pred] >= positions[name]:
        raise ScheduleTransformError(f"{name} is scheduled before its control predecessor {pred}.")
  if order[-1] != graph.root:
    raise ScheduleTransformError(f"Root {graph.root} is not last; {order[-1]} is.")
  if tuple(order[: graph.param_prefix_len]) != graph.order[: graph.param_prefix_len]:
    raise ScheduleTransformError("Leading parameter run was disturbed.")


def _fusion_is_data_formatting(
    instruction_text: str,
    computations_by_name: Mapping[str, "_hlo.HloComputation"],
    cache: dict[str, bool],
    extra_opcodes: frozenset[str] = frozenset(),
) -> bool:
  """Returns True if a fusion's body contains only data-formatting ops."""
  match = _CALLS_RE.search(instruction_text)
  if match is None:
    return False
  callee = match.group(1).lstrip("%")
  if callee in cache:
    return cache[callee]
  computation = computations_by_name.get(callee)
  if computation is None:
    cache[callee] = False
    return False
  cache[callee] = False
  allowed = _DATA_FORMATTING_OPCODES | _FUSION_INTERNAL_EXTRA_OPCODES | extra_opcodes
  for inner in computation.instructions():
    opcode = inner.opcode.name
    if opcode in allowed:
      continue
    if opcode == "kFusion" and _fusion_is_data_formatting(inner.to_string(), computations_by_name, cache, extra_opcodes):
      continue
    target = _CUSTOM_CALL_TARGET_RE.search(inner.to_string())
    if opcode == "kCustomCall" and target is not None and target.group(1) in _DATA_FORMATTING_CUSTOM_CALLS:
      continue
    return False
  cache[callee] = True
  return True


def _is_non_collective_async(opcode: str, instruction_text: str) -> bool:
  """Returns True if `kAsyncStart`/`kAsyncDone` is a host or intra-core VMEM DMA rather than a collective."""
  if opcode not in ("kAsyncStart", "kAsyncDone"):
    return False
  if _HOST_MEMORY_SPACE in instruction_text:
    return True
  thread = _ASYNC_THREAD_RE.search(instruction_text)
  if thread is not None:
    if thread.group(1) == "host":
      return True
    if thread.group(1) == "sparsecore":
      return False
  return (
      '"dma_priority":' in instruction_text
      or r"\"dma_priority\":" in instruction_text
      or _NON_COLLECTIVE_DMA_OP_RE.search(instruction_text) is not None
  )


def _extract_top_level_core_ids(instruction_text: str) -> str | None:
  """Extracts `sparse_core_config.core_ids` from `backend_config`, ignoring nested `consumers`/`producers`."""
  marker = "backend_config="
  idx = instruction_text.find(marker)
  if idx >= 0:
    try:
      bc, _ = json.JSONDecoder().raw_decode(instruction_text[idx + len(marker) :])
      if isinstance(bc, str):
        bc = json.loads(bc)
    except json.JSONDecodeError:
      return None
    if isinstance(bc, dict):
      sc_cfg = bc.get("sparse_core_config")
      if isinstance(sc_cfg, dict) and isinstance(sc_cfg.get("core_ids"), list):
        return ",".join(str(c).strip('"') for c in sc_cfg["core_ids"])
    return None
  cores = _CORE_IDS_RE.search(instruction_text)
  if cores is None:
    return None
  return ",".join(part.strip().strip('"') for part in cores.group(1).split(",") if part.strip())


def async_queue(opcode: str, instruction_text: str) -> str | None:
  """Returns the hardware FIFO queue an async collective start runs on, or None."""
  if opcode not in _ASYNC_START_OPCODES or _is_non_collective_async(opcode, instruction_text):
    return None
  thread = _ASYNC_THREAD_RE.search(instruction_text)
  core_ids = _extract_top_level_core_ids(instruction_text)
  if thread is None or core_ids is None:
    return None
  return f"{thread.group(1)}:{core_ids}"


def issues_queued_async_work(opcode: str, instruction_text: str) -> bool:
  """Returns True if an instruction starts async work on a hardware FIFO queue the transform reorders.

  Only nested loops that issue such work (for example SparseCore collectives in an inner scan) fence
  the schedule of the loop around them. Loops that only issue TensorCore collectives, such as the
  collective-permutes of ring attention under context parallelism, do not.
  """
  return async_queue(opcode, instruction_text) is not None


def _build_graph(
    sequence: Sequence["_hlo.HloInstruction"],
    computations_by_name: Mapping[str, "_hlo.HloComputation"],
    fusion_cache: dict[str, bool],
    async_bodies: Collection[str] = (),
    *,
    use_compute_epochs: bool = False,
    is_while_body: bool = False,
) -> ScheduleGraph:
  """Builds a `ScheduleGraph` from a scheduled HLO instruction sequence."""
  order = [inst.name for inst in sequence]
  opcodes: dict[str, str] = {}
  operands = {inst.name: [o.name for o in inst.operands()] for inst in sequence}
  control_preds: dict[str, tuple[str, ...]] = {}
  data_formatting: list[str] = []
  queues: dict[str, str] = {}
  fences: list[str] = []
  gte_param_indices: dict[str, int] = {}
  gte_indices: dict[str, int] = {}
  while_param0 = (
      next((inst.name for inst in sequence if inst.opcode.name == "kParameter"), None)
      if (is_while_body and use_compute_epochs)
      else None
  )
  extra_df_opcodes = _BATCH_SPLIT_EXTRA_DATA_FORMATTING_OPCODES if use_compute_epochs else frozenset()
  allowed_df_opcodes = _DATA_FORMATTING_OPCODES | extra_df_opcodes
  for inst in sequence:
    text = inst.to_string()
    cp_match = _CONTROL_PREDECESSORS_RE.search(text)
    control_preds[inst.name] = () if cp_match is None else tuple(_INSTRUCTION_NAME_RE.findall(cp_match.group(1)))
    opcode = inst.opcode.name
    if _is_non_collective_async(opcode, text):
      opcode = "kHostAsyncStart" if opcode == "kAsyncStart" else "kHostAsyncDone"
    elif opcode == "kAsyncDone" and operands[inst.name] and opcodes.get(operands[inst.name][0]) == "kHostAsyncStart":
      opcode = "kHostAsyncDone"
    opcodes[inst.name] = opcode
    target = _CUSTOM_CALL_TARGET_RE.search(text) if opcode == "kCustomCall" else None
    if (
        opcode in allowed_df_opcodes
        or (
            opcode == "kFusion" and _fusion_is_data_formatting(text, computations_by_name, fusion_cache, extra_df_opcodes)
        )
        or (target is not None and target.group(1) in _DATA_FORMATTING_CUSTOM_CALLS)
    ):
      data_formatting.append(inst.name)
    if opcode in _ASYNC_START_OPCODES:
      queue = async_queue(opcode, text)
      if queue is not None:
        queues[inst.name] = queue
    elif opcode == "kWhile":
      body_match = _BODY_RE.search(text)
      if body_match is not None and body_match.group(1).lstrip("%") in async_bodies:
        fences.append(inst.name)
    elif opcode == "kGetTupleElement":
      idx_match = _GTE_INDEX_RE.search(text)
      if idx_match is not None:
        idx_val = int(idx_match.group(1))
        gte_indices[inst.name] = idx_val
        if while_param0 is not None and operands[inst.name] == [while_param0]:
          gte_param_indices[inst.name] = idx_val

  return make_schedule_graph(
      order=order,
      opcodes=opcodes,
      operands=operands,
      control_preds=control_preds,
      data_formatting=data_formatting,
      queues=queues,
      fences=fences,
      gte_param_indices=gte_param_indices or None,
      gte_indices=gte_indices or None,
  )


def _while_and_async_body_names(module: "_hlo.HloModule") -> tuple[set[str], set[str]]:
  """Returns (all while-body names, while-body names that issue queued async work)."""
  issues_directly: dict[str, bool] = {}
  nested_bodies: dict[str, list[str]] = {}
  for computation in module.make_nonfusion_computations():
    issues_directly[computation.name] = False
    nested_bodies[computation.name] = []
    for inst in computation.instructions():
      opcode = inst.opcode.name
      text = inst.to_string()
      if opcode in _ASYNC_START_OPCODES and issues_queued_async_work(opcode, text):
        issues_directly[computation.name] = True
      elif opcode == "kWhile":
        match = _BODY_RE.search(text)
        if match is not None:
          nested_bodies[computation.name].append(match.group(1).lstrip("%"))

  memo: dict[str, bool] = {}

  def issues(name: str) -> bool:
    if name not in memo:
      memo[name] = False
      memo[name] = issues_directly.get(name, False) or any(issues(n) for n in nested_bodies.get(name, ()))
    return memo[name]

  all_bodies = set().union(*nested_bodies.values()) if nested_bodies else set()
  return all_bodies, {b for b in all_bodies if issues(b)}


def transform_module(
    module: "_hlo.HloModule",
    *,
    use_compute_epochs: bool = False,
    skip_unschedulable: bool = False,
) -> list[str]:
  """Rewrites the schedule of the entry computation and every collective-issuing while body in `module`.

  With `skip_unschedulable`, a computation whose async collectives cannot be reordered under the queue constraints
  (`ScheduleTransformError`) keeps XLA's schedule (logged) instead of failing the whole compile.
  """
  schedule = module.schedule()
  if schedule is None:
    return []

  options = _hlo.HloPrintOptions()
  for attr in (
      "print_backend_config",
      "print_extra_attributes",
      "print_metadata",
      "print_operand_shape",
      "print_program_shape",
      "print_result_shape",
  ):
    setattr(options, attr, False)
  entry_match = _ENTRY_RE.search(module.to_string(options))
  if entry_match is None:
    raise ScheduleTransformError(f"Module {module.name} has no entry.")

  entry_name = entry_match.group(1)
  all_bodies, async_bodies = _while_and_async_body_names(module)
  selected = (all_bodies | {entry_name}) if use_compute_epochs else (async_bodies | {entry_name})
  computations_by_name = {c.name: c for c in module.computations()}
  fusion_cache: dict[str, bool] = {}
  rewritten: list[str] = []

  for computation in module.make_nonfusion_computations():
    if computation.name not in selected:
      continue
    if use_compute_epochs and "_post_fusion_pipelined_body" in computation.name:
      continue
    is_while_body = computation.name in all_bodies
    try:
      sequence = schedule.sequence(computation)
    except Exception:  # pylint: disable=broad-except
      continue
    if not sequence:
      continue
    orig_order = tuple(inst.name for inst in sequence)
    graph = _build_graph(
        sequence,
        computations_by_name,
        fusion_cache,
        async_bodies,
        use_compute_epochs=use_compute_epochs,
        is_while_body=is_while_body,
    )
    repaired_only = is_while_body and isinstance(graph.order, tuple) and graph.order != orig_order
    skip_reschedule = computation.name != entry_name and (
        computation.name not in async_bodies or (use_compute_epochs and not graph.queues)
    )

    def _validate(candidate: Sequence[str], g: ScheduleGraph = graph, orig: Sequence[str] = orig_order) -> None:
      validate_order(g, candidate)
      if use_compute_epochs:
        _validate_queue_fifo(g.opcodes, g.operands, g.queues, candidate, orig_order=orig)

    if skip_reschedule:
      if not repaired_only:
        continue
      try:
        _validate(graph.order)
      except ScheduleTransformError as e:
        if not skip_unschedulable:
          raise
        max_logging.warning(f"Overlap transform: keeping XLA's schedule for {computation.name} ({e}).")
        continue
      new_order = graph.order
    else:
      try:
        new_order = reschedule(graph, use_compute_epochs=use_compute_epochs)
        _validate(new_order)
      except ScheduleTransformError as e:
        if not skip_unschedulable:
          raise
        max_logging.warning(f"Overlap transform: keeping XLA's schedule for {computation.name} ({e}).")
        if not repaired_only:
          continue
        try:
          _validate(graph.order)
        except ScheduleTransformError as repair_err:
          max_logging.warning(f"Overlap transform: repaired order invalid for {computation.name} ({repair_err}).")
          continue
        new_order = graph.order
    by_name = {inst.name: inst for inst in sequence}
    schedule.set_sequence(computation, [by_name[name] for name in new_order])
    rewritten.append(computation.name)

  schedule.verify()
  module.set_schedule(schedule)
  return rewritten


def fsdp_prefetch_overlap_transform(
    serialized_hlo: bytes,
    *,
    use_compute_epochs: bool = False,
    skip_unschedulable: bool = False,
) -> bytes:
  """XLA post-scheduler transformation pass for FSDP weight prefetching."""
  from_proto = getattr(_hlo.HloModule, "from_serialized_hlo_module_proto")
  module: _hlo.HloModule = from_proto(serialized_hlo)
  transform_module(module, use_compute_epochs=use_compute_epochs, skip_unschedulable=skip_unschedulable)
  return module.as_serialized_hlo_module_proto()


def register_transform(
    name: str = _DEFAULT_TRANSFORM_NAME,
    platforms: Sequence[str] | str | None = None,
) -> None:
  """Registers the FSDP prefetch post-scheduler transformation with JAX/XLA."""

  def _transform_if_applicable(serialized_hlo: bytes) -> bytes | None:
    has_batch_split = BATCH_SPLIT_HLO_MARKER.encode() in serialized_hlo
    if b"fsdp_prefetch" not in serialized_hlo and not has_batch_split:
      return None
    if not has_batch_split:
      return fsdp_prefetch_overlap_transform(serialized_hlo)
    # Batch-split modules: a computation the queue-ordered rescheduling cannot satisfy keeps XLA's own schedule
    # instead of failing the compile (prefetch-only modules keep raising, as before).
    return fsdp_prefetch_overlap_transform(serialized_hlo, use_compute_epochs=True, skip_unschedulable=True)

  unregister_transform(name=name, platforms=platforms)
  jex_xla.register_hlo_module_transformation(
      _transform_if_applicable,
      name=name,
      stage=jex_xla.PipelineStage.POST_SCHEDULER,
      platforms=platforms,
  )


def unregister_transform(
    name: str = _DEFAULT_TRANSFORM_NAME,
    platforms: Sequence[str] | str | None = None,
) -> bool:
  """Unregisters the FSDP prefetch post-scheduler transformation from JAX/XLA."""
  return jex_xla.clear_hlo_module_transformation(
      name=name,
      stage=jex_xla.PipelineStage.POST_SCHEDULER,
      platforms=platforms,
  )
