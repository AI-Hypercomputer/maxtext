# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Zero-TPU XLA HLO HBM, collective, scheduling overlap, and capacity auditor.

Zero external dependencies (Python 3 standard library only). Parses XLA
post-optimization text dumps (`after_optimizations.txt` or
`after_latency_hiding_scheduler`, `buffer-assignment.txt`, and
`memory-usage-report.txt`) produced by AOT compilation
(`maxtext.trainers.pre_train.train_compile`) to report:

1. Exact per-device HBM accounting matching XLA's `memory-usage-report.txt`,
   split into Params, Temp Allocations, Other HBM, Host Offload (PCIe), and VMEM.
2. Top HBM buffer slots across all allocations, flagging unchunked vocabulary
   logits tensors without reused-slot false positives.
3. Collective traffic (including tuple-output combined collectives and
   async/SparseCore-wrapped collectives) and SPMD bug suspects with Python
   `file:line` provenance resolved from HLO `StackFrames`.
4. Exposed vs. overlapped collective scheduling analysis in post-LHS scheduled
   HLO order across synchronous, direct async (`<op>-start`/`-update`/`-done`),
   and unified/SparseCore (`async-start`/`async-update`/`async-done`) collectives.
5. Cross-dump `diff` for HBM, collective, and exposed-collective deltas across
   PRs or configs.
6. `diff --cross-scale`: per-site collective lowering-class diff between two
   topologies (e.g. a 16-device tuning slice vs. a 256-device target slice).

Usage:
  python3 -m maxtext.utils.hlo_audit inspect <dump_dir> [--hbm-limit-gib 94.74] [--json]
  python3 -m maxtext.utils.hlo_audit diff <dir_a> <dir_b> [--hbm-limit-gib 94.74] [--json]
  python3 -m maxtext.utils.hlo_audit diff <ref_dir_or_hlo> <target_dir_or_hlo> --cross-scale [--json]
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import glob
import gzip
import json
import os
import re
from typing import Any

GIB = 1024**3
MIB = 1024**2

_UNIT_MULTIPLIERS = {
    "B": 1,
    "KiB": 1024,
    "MiB": MIB,
    "GiB": GIB,
    "TiB": 1024**4,
}

_DTYPE_BITS = {
    "c128": 128,
    "f64": 64,
    "s64": 64,
    "u64": 64,
    "c64": 64,
    "f32": 32,
    "s32": 32,
    "u32": 32,
    "bf16": 16,
    "f16": 16,
    "s16": 16,
    "u16": 16,
    "s8": 8,
    "u8": 8,
    "pred": 8,
    "s4": 4,
    "u4": 4,
    "s2": 2,
    "u2": 2,
}

_COLLECTIVE_OPS = frozenset(
    {
        "all-gather",
        "all-reduce",
        "reduce-scatter",
        "all-to-all",
        "collective-permute",
        "collective-broadcast",
    }
)

# Compute-bearing HLO opcodes that can hide async collective latency when scheduled
# between a collective's launch (start/update handoff) and its matching done op.
_COMPUTE_OPS = frozenset(
    {
        "fusion",
        "dot",
        "convolution",
        "custom-call",
        "while",
        "call",
        "conditional",
    }
)

_STACK_SECTIONS = frozenset({"FileNames", "FunctionNames", "FileLocations", "StackFrames"})

_MEM_SPACE_RE = re.compile(r"^Memory Space:\s*(.+?)\s*\(color=(-?\d+)\)")
_TOTAL_BYTES_RE = re.compile(r"Total bytes:\s*(\d+)")
_REPORT_ROW_RE = re.compile(
    r"^\s*([0-9.]+)((?:[KMGT]i)?B)\(\s*\d+%\);\s*([0-9.]+)((?:[KMGT]i)?B);\s*(\d+);\s*(\d+);\s*(.+)$"
)
_ALLOC_HDR_RE = re.compile(r"^allocation\s+(\d+):\s+size\s+(\d+)(?:,\s*color\s+(-?\d+))?(?:,\s*(.*?))?:?$")
_COMP_START_RE = re.compile(r"^(?:ENTRY\s+)?%?([A-Za-z_][A-Za-z0-9_.-]*)\s*(?:\(.*|\{)\s*$")
_COMP_END_RE = re.compile(r"^\}(?:,\s*(?:execution_thread|backend_config)=.*)?(?:\s*//.*)?\s*$")
_EXEC_THREAD_RE = re.compile(r'execution_thread="([^"]+)"')
_ASYNC_THREAD_RE = re.compile(r'async_execution_thread="([^"]+)"')
_INST_PREFIX_RE = re.compile(r"^\s*(?:ROOT\s+)?%?([A-Za-z_][A-Za-z0-9_.-]*)\s*=\s*")
_OPCODE_RE = re.compile(r"([a-z0-9-]+)\(")
_STACK_ENTRY_RE = re.compile(r"^(\d+)\s+(.*)$")
_SHAPE_RE = re.compile(
    r"\b(c128|c64|f64|s64|u64|f32|s32|u32|bf16|f16|s16|u16|f8[a-z0-9]*|s8|u8|f4[a-z0-9]*|s4|u4|s2|u2|pred)\[([0-9,]*)\]"
)
_CALLS_RE = re.compile(r"calls=%?([^\s,}]+)")
_CALLED_COMPS_RE = re.compile(r"(?:called_computations|branch_computations)=\{([^}]+)\}")
_CHILD_COMP_ATTR_RE = re.compile(r"(?:to_apply|body|true_computation|false_computation|calls)=%?([^\s,}]+)")
_OPERAND_NAME_RE = re.compile(r"(?:^|\s)%?([A-Za-z_][A-Za-z0-9_.-]*)$")
_BLOCK_COMMENT_RE = re.compile(r"/\*.*?\*/")
_STACK_FRAME_ID_RE = re.compile(r"stack_frame_id=(\d+)")
_FILE_LOC_ID_RE = re.compile(r"file_location_id=(\d+)")
_FILE_NAME_ID_RE = re.compile(r"file_name_id=(\d+)")
_LINE_NUM_RE = re.compile(r"line=(\d+)")
_COMP_REF_RE = re.compile(r"%?([A-Za-z_][A-Za-z0-9_.-]*)")
_LHS_PASS_NAME = r"(?:[A-Za-z0-9_-]+[-_])?latency[-_]hiding(?:[-_]layer)?[-_]scheduler"
_POST_LHS_DUMP_RE = re.compile(rf"(?:\.\d+\.(?:[^.]+\.)?|[._])after_{_LHS_PASS_NAME}(?:\.before_[^/]+)?\.txt$")
_AFTER_OPT_RE = re.compile(
    rf"(?:[._](?:\d+\.)?after_optimizations" rf"|(?:\.\d+\.(?:[^.]+\.)?|[._])after_{_LHS_PASS_NAME}(?=$|\.)).*$"
)
_CUSTOM_CALL_TARGET_RE = re.compile(r'custom_call_target="([^"]+)"')
_OP_NAME_RE = re.compile(r'op_name="([^"]+)"')
_GTE_INDEX_RE = re.compile(r"\bindex=(\d+)")
_DIMS_ATTR_RE = re.compile(r"\bdimensions=\{(\d+)")
_ICI_RING_DIM_RE = re.compile(r"ICI_RING_DIM_[A-Z_]+")
_SPARSECORE_RE = re.compile(r"sparse_?core|collective_offload_config", re.IGNORECASE)
_BYTE_AMP_RATIO = 1.5

# XLA bookkeeping / allocation custom-call targets that perform zero compute work
# and must not mark an enclosing async collective as overlapped.
_NON_COMPUTE_CUSTOM_CALL_TARGETS = frozenset(
    {
        "AllocateBuffer",
        "CreateBuffer",
        "Pin",
        "Unpin",
        "PinToDevice",
        "PinToDeviceSram",
        "FanOut",
        "FanIn",
        "xla_color_prev_output_vmem",
        "__xla_internal_call_marker_before",
        "__xla_internal_call_marker_after",
    }
)


def _is_compute_instruction(inst: "_HloInstruction") -> bool:
  """Returns whether `inst` performs compute rather than allocation/bookkeeping."""
  if inst.opcode not in _COMPUTE_OPS:
    return False
  if inst.opcode != "custom-call":
    return True
  m_target = _CUSTOM_CALL_TARGET_RE.search(inst.rest)
  return not (m_target and m_target.group(1) in _NON_COMPUTE_CUSTOM_CALL_TARGETS)


@dataclass(frozen=True)
class _HloInstruction:
  """Parsed HLO instruction within a computation."""

  lineno: int
  name: str
  shape_expr: str
  opcode: str
  rest: str


def _unit_to_bytes(val: float, unit: str) -> int:
  return int(round(val * _UNIT_MULTIPLIERS[unit]))


def _dtype_bits(dtype: str) -> int:
  if dtype in _DTYPE_BITS:
    return _DTYPE_BITS[dtype]
  if dtype.startswith("f8"):
    return 8
  if dtype.startswith("f4"):
    return 4
  return 0


def _shape_nbytes(shape_str: str) -> int:
  """Returns the byte size of a single XLA tensor shape string (e.g. `bf16[8,128]`)."""
  m = _SHAPE_RE.match(shape_str.strip())
  if not m:
    return 0
  bits = _dtype_bits(m.group(1))
  if bits == 0:
    return 0
  dims = m.group(2)
  elems = 1
  if dims:
    for dim in dims.split(","):
      dim = dim.strip()
      if not dim.isdigit():
        return 0
      elems *= int(dim)
  return (elems * bits + 7) // 8


def _sum_shape_bytes(shape_expr: str) -> int:
  """Sums byte sizes across all tensor shapes in a scalar or tuple shape expression."""
  total = 0
  for m in _SHAPE_RE.finditer(shape_expr):
    bits = _dtype_bits(m.group(1))
    if bits == 0:
      continue
    elems = 1
    dims = m.group(2)
    valid = True
    if dims:
      for dim in dims.split(","):
        dim = dim.strip()
        if not dim.isdigit():
          valid = False
          break
        elems *= int(dim)
    if valid:
      total += (elems * bits + 7) // 8
  return total


def _extract_tuple_element(shape_expr: str, index: int) -> str:
  """Extracts top-level element `index` from a tuple shape `(e0, e1, ...)`."""
  s = shape_expr.strip()
  if not (s.startswith("(") and s.endswith(")")):
    return s
  inner = s[1:-1]
  elems: list[str] = []
  start = 0
  depth = 0
  idx = 0
  length = len(inner)
  while idx < length:
    ch = inner[idx]
    if ch == "/" and idx + 1 < length and inner[idx + 1] == "*":
      end = inner.find("*/", idx + 2)
      idx = end + 2 if end != -1 else length
      continue
    if ch in "([{":
      depth += 1
    elif ch in ")]}":
      depth -= 1
    elif ch == "," and depth == 0:
      elems.append(inner[start:idx].strip())
      start = idx + 1
    idx += 1
  elems.append(inner[start:].strip())
  if 0 <= index < len(elems):
    return elems[index]
  return s


def _direct_start_output_shape(base_op: str, shape_expr: str) -> str:
  """Returns the output tensor shape for an unclosed direct `<op>-start` instruction.

  Legacy `all-reduce-start` returns the output tensor (or flat tuple of output
  tensors) directly, whereas syntax-sugared async `all-reduce-start` returns
  `((in0, ...), out[, ctx...])` with a tuple first element, matching other
  `<op>-start` ops `(input_shape, output_shape[, context...])`.
  """
  if base_op == "all-reduce" and not _extract_tuple_element(shape_expr, 0).startswith("("):
    return shape_expr
  return _extract_tuple_element(shape_expr, 1)


def _first_operand_name(rest: str) -> str | None:
  """Extracts the first operand name from `<opcode>(...)`, skipping any long-text shape prefix."""
  open_idx = rest.find("(")
  if open_idx == -1:
    return None
  idx = open_idx + 1
  length = len(rest)
  depth = 0
  while idx < length:
    ch = rest[idx]
    if ch == "/" and idx + 1 < length and rest[idx + 1] == "*":
      end = rest.find("*/", idx + 2)
      idx = end + 2 if end != -1 else length
      continue
    if ch in "([{":
      depth += 1
    elif ch in ")]}":
      if depth == 0:
        break
      depth -= 1
    elif ch == "," and depth == 0:
      break
    idx += 1
  if idx >= length or rest[idx] not in ",)":
    return None
  first_arg = _BLOCK_COMMENT_RE.sub(" ", rest[open_idx + 1 : idx]).strip()
  m = _OPERAND_NAME_RE.search(first_arg)
  return m.group(1) if m else None


def _count_call_operands(rest: str) -> int:
  """Counts top-level operands inside `opcode(arg0, arg1, ...)`."""
  open_idx = rest.find("(")
  if open_idx == -1:
    return 0
  idx = open_idx + 1
  length = len(rest)
  depth = 1
  commas = 0
  # NOMUTANTS(LCR): Guards 0-arg calls; _parse_hlo_module invokes this only after _first_operand_name matches.
  has_non_ws = False
  while idx < length and depth > 0:
    ch = rest[idx]
    if ch == "/" and idx + 1 < length and rest[idx + 1] == "*":
      end = rest.find("*/", idx + 2)
      idx = end + 2 if end != -1 else length
      continue
    if ch in "([{":
      depth += 1
      has_non_ws = True
    elif ch in ")]}":
      depth -= 1
    elif ch == "," and depth == 1:
      commas += 1
    elif not ch.isspace():
      has_non_ws = True
    idx += 1
  return (commas + 1) if has_non_ws else 0


def _first_shape_label(shape_expr: str) -> str:
  """Formats a compact shape summary for display (single shape or tuple count)."""
  matches = [m.group(0) for m in _SHAPE_RE.finditer(shape_expr)]
  if not matches:
    return ""
  if len(matches) == 1:
    return matches[0]
  return f"({matches[0]}, +{len(matches) - 1} more)"


def _brace_delta(line: str) -> int:
  """Returns net `{` minus `}` outside double-quoted strings and `//` comments."""
  delta = 0
  in_str = False
  escape = False
  idx = 0
  length = len(line)
  while idx < length:
    ch = line[idx]
    if in_str:
      if escape:
        escape = False
      elif ch == "\\":
        escape = True
      elif ch == '"':
        in_str = False
    else:
      if ch == "/" and idx + 1 < length and line[idx + 1] == "/":
        break
      if ch == '"':
        in_str = True
      elif ch == "{":
        delta += 1
      elif ch == "}":
        delta -= 1
    idx += 1
  return delta


def _parse_hlo_instruction(lineno: int, line: str) -> _HloInstruction | None:
  """Parses an HLO instruction line with balanced tuple/layout scanning."""
  m = _INST_PREFIX_RE.match(line)
  if not m:
    return None
  inst_name = m.group(1)
  idx = m.end()
  length = len(line)
  depth = 0
  while idx < length:
    ch = line[idx]
    if ch == "/" and idx + 1 < length and line[idx + 1] == "*":
      end = line.find("*/", idx + 2)
      idx = end + 2 if end != -1 else length
      continue
    if ch in "([{":
      depth += 1
    elif ch in ")]}":
      depth -= 1
    elif ch == " " and depth == 0:
      break
    idx += 1
  shape_expr = line[m.end() : idx].strip()
  rest = line[idx:].lstrip()
  op_match = _OPCODE_RE.match(rest)
  if not op_match:
    return None
  return _HloInstruction(
      lineno=lineno,
      name=inst_name,
      shape_expr=shape_expr,
      opcode=op_match.group(1),
      rest=rest,
  )


def _module_prefix(path: str, suffix: str) -> str:
  """Extracts the shared XLA module prefix from a dump filename."""
  base = os.path.basename(path)
  stem = base[: -len(suffix)] if base.endswith(suffix) else base
  return _AFTER_OPT_RE.sub("", stem).rstrip(".-_")


def _dumps_by_module(dump_dir: str, suffix: str) -> dict[str, str]:
  pattern = os.path.join(glob.escape(dump_dir), f"*{suffix}")
  by_mod: dict[str, str] = {}
  for path in sorted(glob.glob(pattern)):
    by_mod.setdefault(_module_prefix(path, suffix), path)
  return by_mod


def _hlo_dumps_by_module(dump_dir: str) -> dict[str, str]:
  """Maps each module prefix to `after_optimizations.txt`, falling back to latest post-LHS dump."""
  by_mod = _dumps_by_module(dump_dir, "after_optimizations.txt")
  escaped_dir = glob.escape(dump_dir)
  lhs_by_mod: dict[str, str] = {}
  for path in sorted(glob.glob(os.path.join(escaped_dir, "*after_*latency*hiding*scheduler*.txt"))):
    if _POST_LHS_DUMP_RE.search(os.path.basename(path)):
      lhs_by_mod[_module_prefix(path, ".txt")] = path
  for mod, path in lhs_by_mod.items():
    by_mod.setdefault(mod, path)
  return by_mod


def _select_dump_files(dump_dir: str, module_hint: str) -> tuple[str | None, str | None, str | None]:
  """Selects matching dump files anchored to a single XLA module prefix."""
  mem_by_mod = _dumps_by_module(dump_dir, "memory-usage-report.txt")
  ba_by_mod = _dumps_by_module(dump_dir, "buffer-assignment.txt")
  hlo_by_mod = _hlo_dumps_by_module(dump_dir)
  all_mods = sorted(set(mem_by_mod) | set(ba_by_mod) | set(hlo_by_mod))
  if not all_mods:
    return None, None, None
  if module_hint:
    candidates = [m for m in all_mods if module_hint in m]
    if not candidates:
      raise FileNotFoundError(
          f"No XLA HLO dump matching module_hint={module_hint!r} in {dump_dir} (available modules: {all_mods})"
      )
  else:
    candidates = all_mods
  complete = [m for m in candidates if m in mem_by_mod and m in hlo_by_mod]
  chosen = complete[0] if complete else candidates[0]
  return mem_by_mod.get(chosen), ba_by_mod.get(chosen), hlo_by_mod.get(chosen)


def _parse_memory_report(path: str) -> dict[str, Any]:
  """Parses exact total bytes per memory space and top HBM buffers sorted by size."""
  spaces: dict[str, int] = {}
  all_hbm_buffers: list[dict[str, Any]] = []
  cur_color: int | None = None
  cur_name = ""
  with open(path, encoding="utf-8", errors="replace") as f:
    for raw in f:
      line = raw.rstrip("\n")
      m_sp = _MEM_SPACE_RE.match(line.strip())
      if m_sp:
        cur_name = m_sp.group(1).strip()
        cur_color = int(m_sp.group(2))
        continue
      m_tot = _TOTAL_BYTES_RE.search(line)
      if m_tot and cur_color is not None:
        spaces[f"{cur_name}(color={cur_color})"] = int(m_tot.group(1))
        continue
      if cur_color == 0:
        m_row = _REPORT_ROW_RE.match(line)
        if m_row:
          sz_b = _unit_to_bytes(float(m_row.group(3)), m_row.group(4))
          all_hbm_buffers.append(
              {
                  "size_bytes": sz_b,
                  "size_gib": round(sz_b / GIB, 3),
                  "offset": int(m_row.group(5)),
                  "used_by": int(m_row.group(6)),
                  "shapes": m_row.group(7).strip(),
              }
          )
  # Sort across all BufferAllocation sections so large later allocations are never truncated.
  all_hbm_buffers.sort(key=lambda b: -b["size_bytes"])
  hbm_total = next((v for k, v in spaces.items() if "color=0)" in k), 0)
  vmem_total = next((v for k, v in spaces.items() if "color=1)" in k), 0)
  host_total = next((v for k, v in spaces.items() if "color=5)" in k), 0)
  return {
      "spaces": spaces,
      "hbm_total": hbm_total,
      "vmem_total": vmem_total,
      "host_offload": host_total,
      "top_hbm_buffers": all_hbm_buffers[:25],
  }


def _parse_buffer_assignment(path: str) -> dict[str, int]:
  """Splits physical HBM (color=0) into params vs temp allocations, skipping thread-local."""
  hbm_param = 0
  hbm_temp = 0
  hbm_other = 0
  host_offload = 0
  with open(path, encoding="utf-8", errors="replace") as f:
    for line in f:
      m = _ALLOC_HDR_RE.match(line.rstrip("\r\n"))
      if not m:
        continue
      size = int(m.group(2))
      color = int(m.group(3)) if m.group(3) is not None else 0
      tags = m.group(4) or ""
      if "thread-local" in tags:
        continue
      if color == 5:
        host_offload += size
      elif color == 0:
        if "preallocated" in tags or "temp" in tags:
          hbm_temp += size
        elif any(t in tags for t in ("parameter", "output", "entry computation")):
          hbm_param += size
        else:
          hbm_other += size
  return {
      "hbm_param": hbm_param,
      "hbm_temp_alloc": hbm_temp,
      "hbm_other": hbm_other,
      "host_offload_ba": host_offload,
  }


def _resolve_source_location(text: str, sections: dict[str, dict[str, str]]) -> str:
  """Resolves `stack_frame_id=N` in HLO metadata to `file:line`."""
  sf_m = _STACK_FRAME_ID_RE.search(text)
  if not sf_m:
    return "unknown"
  sf = sections.get("StackFrames", {}).get(sf_m.group(1), "")
  fl_m = _FILE_LOC_ID_RE.search(sf)
  fl = sections.get("FileLocations", {}).get(fl_m.group(1), "") if fl_m else ""
  fn_m = _FILE_NAME_ID_RE.search(fl)
  fn = sections.get("FileNames", {}).get(fn_m.group(1), "") if fn_m else ""
  ln_m = _LINE_NUM_RE.search(fl)
  ln = ln_m.group(1) if ln_m else "?"
  if not fn:
    return "unknown"
  clean_fn = fn.strip('"')
  if "maxtext/" in clean_fn:
    clean_fn = clean_fn.split("maxtext/", 1)[-1]
  return f"{clean_fn}:{ln}"


def _parse_hlo_module(path: str) -> dict[str, Any]:
  """Parses HLO module structure, StackFrames, computations, collectives, and scheduling."""
  sections: dict[str, dict[str, str]] = {}
  cur_sec: str | None = None
  in_header = True
  is_scheduled = False
  comps: dict[str, list[_HloInstruction]] = {}
  comp_threads: dict[str, str] = {}
  cur_comp: str | None = None
  inst_brace_depth = 0

  opener = gzip.open if path.endswith(".gz") else open
  with opener(path, "rt", encoding="utf-8", errors="replace") as f:
    for lineno, raw in enumerate(f, 1):
      if cur_comp is None:
        if in_header and not cur_sec and "is_scheduled=true" in raw:
          is_scheduled = True
        mc = _COMP_START_RE.match(raw)
        if mc and mc.group(1) not in _STACK_SECTIONS and raw.rstrip().endswith("{"):
          in_header = False
          cur_sec = None
          cur_comp = mc.group(1)
          comps[cur_comp] = []
          inst_brace_depth = 0
          continue
        if in_header:
          stripped = raw.strip()
          if stripped in _STACK_SECTIONS:
            cur_sec = stripped
            sections[cur_sec] = {}
            continue
          if cur_sec and stripped and not stripped.startswith("{"):
            m_entry = _STACK_ENTRY_RE.match(stripped)
            if m_entry:
              sections[cur_sec][m_entry.group(1)] = m_entry.group(2)
            else:
              cur_sec = None
        continue

      # Skip continuation lines of multi-line instruction backend_configs so inner
      # standalone `}` lines cannot close the enclosing computation.
      if inst_brace_depth > 0:
        inst_brace_depth = max(0, inst_brace_depth + _brace_delta(raw))
        continue

      if _COMP_END_RE.match(raw):
        mt = _EXEC_THREAD_RE.search(raw)
        comp_threads[cur_comp] = mt.group(1) if mt else "main"
        cur_comp = None
        continue

      inst = _parse_hlo_instruction(lineno, raw)
      if inst is not None:
        comps[cur_comp].append(inst)
        inst_brace_depth = max(0, _brace_delta(raw))

  # Map each computation to its direct collectives and child computation references.
  comp_children: dict[str, list[str]] = {}
  comp_direct_colls: dict[str, list[_HloInstruction]] = {}
  for cname, insts in comps.items():
    kids: list[str] = []
    colls: list[_HloInstruction] = []
    for inst in insts:
      if inst.opcode in _COLLECTIVE_OPS:
        colls.append(inst)
      elif inst.opcode.endswith("-start") and inst.opcode != "async-start" and inst.opcode[:-6] in _COLLECTIVE_OPS:
        colls.append(
            _HloInstruction(
                lineno=inst.lineno,
                name=inst.name,
                shape_expr=_direct_start_output_shape(inst.opcode[:-6], inst.shape_expr),
                opcode=inst.opcode[:-6],
                rest=inst.rest,
            )
        )
      for m_cc in _CALLED_COMPS_RE.finditer(inst.rest):
        kids.extend(_COMP_REF_RE.findall(m_cc.group(1)))
      for m_attr in _CHILD_COMP_ATTR_RE.finditer(inst.rest):
        kids.append(m_attr.group(1))
    comp_children[cname] = kids
    comp_direct_colls[cname] = colls

  # Identify all computations invoked transitively by `async-start` so we count each
  # async collective once at its caller site rather than double-counting wrapper bodies.
  async_called_comps: set[str] = set()

  def _collect_descendants(comp_name: str) -> None:
    stack = [comp_name]
    while stack:
      cur = stack.pop()
      if cur in async_called_comps:
        continue
      async_called_comps.add(cur)
      stack.extend(comp_children.get(cur, ()))

  resolved_cache: dict[str, dict[_HloInstruction, int]] = {}

  def _resolve_inner_collectives(comp_name: str) -> list[tuple[_HloInstruction, int]]:
    if comp_name in resolved_cache:
      return list(resolved_cache[comp_name].items())

    def _direct_counts(name: str) -> dict[_HloInstruction, int]:
      counts: dict[_HloInstruction, int] = {}
      for inst in comp_direct_colls.get(name, ()):
        counts[inst] = counts.get(inst, 0) + 1
      return counts

    # Iterative post-order traversal; stack entry is [comp, next_child_idx, counts, hit_cycle].
    frames: list[list[Any]] = [[comp_name, 0, _direct_counts(comp_name), False]]
    in_progress: set[str] = {comp_name}
    while frames:
      frame = frames[-1]
      cur: str = frame[0]
      children = comp_children.get(cur, ())
      if frame[1] < len(children):
        child = children[frame[1]]
        frame[1] += 1
        if child == cur:
          continue
        if child in resolved_cache:
          for inst, mult in resolved_cache[child].items():
            frame[2][inst] = frame[2].get(inst, 0) + mult
        elif child in in_progress:
          frame[3] = True
        else:
          in_progress.add(child)
          frames.append([child, 0, _direct_counts(child), False])
      else:
        frames.pop()
        in_progress.remove(cur)
        counts, hit_cycle = frame[2], frame[3]
        if not hit_cycle:
          resolved_cache[cur] = counts
        if frames:
          parent_counts = frames[-1][2]
          for inst, mult in counts.items():
            parent_counts[inst] = parent_counts.get(inst, 0) + mult
          frames[-1][3] = frames[-1][3] or hit_cycle
        else:
          return list(counts.items())
    return []

  for insts in comps.values():
    for inst in insts:
      if inst.opcode == "async-start":
        mc = _CALLS_RE.search(inst.rest)
        if mc:
          _collect_descendants(mc.group(1))

  coll_summary: dict[str, dict[str, int]] = {}
  suspicious_ops: list[dict[str, Any]] = []
  scheduling_events: list[dict[str, Any]] = []
  sites: list[dict[str, Any]] = []  # One entry per collective, consumed by `--cross-scale`.
  while_count = 0

  def _resolve_first_source(metadata_texts: tuple[str, ...]) -> str:
    for text in metadata_texts:
      resolved = _resolve_source_location(text, sections)
      if resolved != "unknown":
        return resolved
    return "unknown"

  def _record_collective(
      op: str,
      shape_expr: str,
      metadata_texts: tuple[str, ...],
      lineno: int,
      *,
      count: int = 1,
      mode: str,
      thread: str,
      computation: str,
      intervening_ops: int,
      intervening_compute_ops: int,
      name: str,
  ) -> None:
    sites.append(
        {"op": op, "shape": shape_expr, "texts": metadata_texts, "name": name, "comp": computation, "thread": thread}
    )
    sz = _sum_shape_bytes(shape_expr)
    rec = coll_summary.setdefault(op, {"count": 0, "bytes": 0})
    rec["count"] += count
    rec["bytes"] += sz * count
    is_spmd = any('is_spmd_generated="true"' in t for t in metadata_texts)
    shape_label = _first_shape_label(shape_expr)
    src = _resolve_first_source(metadata_texts)
    overlapped = bool(is_scheduled and mode == "async" and intervening_compute_ops > 0)
    scheduling_events.append(
        {
            "op": op,
            "size_bytes": sz,
            "size_mib": round(sz / MIB, 1),
            "count": count,
            "shape": shape_label,
            "mode": mode,
            "thread": thread,
            "overlapped": overlapped if is_scheduled else None,
            "intervening_ops": intervening_ops,
            "intervening_compute_ops": intervening_compute_ops,
            "spmd": is_spmd,
            "computation": computation,
            "source": src,
            "line": lineno,
        }
    )
    if (op in ("all-to-all", "collective-permute") and sz >= 16 * MIB) or (op == "all-gather" and sz >= 512 * MIB):
      suspicious_ops.append(
          {
              "op": op,
              "size_bytes": sz,
              "size_mib": round(sz / MIB, 1),
              "shape": shape_label,
              "spmd": is_spmd,
              "source": src,
              "line": lineno,
              "count": count,
          }
      )

  def _count_intervening(insts_list: list[_HloInstruction], start_pos: int, end_pos: int) -> tuple[int, int]:
    span = insts_list[start_pos + 1 : end_pos]
    compute = sum(1 for item in span if _is_compute_instruction(item))
    return len(span), compute

  for cname, insts in comps.items():
    if cname in async_called_comps:
      continue
    # Maps in-flight name -> (thread, handoff_pos, start_inst, inner_collectives)
    open_async: dict[str, tuple[str, int, _HloInstruction, list[tuple[_HloInstruction, int]]]] = {}
    # Maps in-flight name -> (base_op, thread, handoff_pos, start_inst)
    open_direct: dict[str, tuple[str, str, int, _HloInstruction]] = {}

    for pos, inst in enumerate(insts):
      op = inst.opcode
      if op == "while":
        while_count += 1
      elif op in _COLLECTIVE_OPS:
        _record_collective(
            op,
            inst.shape_expr,
            (inst.rest,),
            inst.lineno,
            mode="sync",
            thread=comp_threads.get(cname, "main"),
            computation=cname,
            intervening_ops=0,
            intervening_compute_ops=0,
            name=inst.name,
        )
      elif op.endswith("-start") and op != "async-start" and op[:-6] in _COLLECTIVE_OPS:
        mt = _ASYNC_THREAD_RE.search(inst.rest)
        thread = mt.group(1) if mt else comp_threads.get(cname, "main")
        open_direct[inst.name] = (op[:-6], thread, pos, inst)
      elif op.endswith("-update") and op != "async-update" and op[:-7] in _COLLECTIVE_OPS:
        arg_name = _first_operand_name(inst.rest)
        if arg_name and arg_name in open_direct:
          base_op, thread, handoff_pos, start_inst = open_direct.pop(arg_name)
          new_handoff = pos if _count_call_operands(inst.rest) > 1 else handoff_pos
          open_direct[inst.name] = (base_op, thread, new_handoff, start_inst)
      elif op.endswith("-done") and op != "async-done" and op[:-5] in _COLLECTIVE_OPS:
        arg_name = _first_operand_name(inst.rest)
        if arg_name and arg_name in open_direct:
          base_op, thread, handoff_pos, start_inst = open_direct.pop(arg_name)
          inter_ops, inter_compute = _count_intervening(insts, handoff_pos, pos)
          _record_collective(
              base_op,
              inst.shape_expr,
              (start_inst.rest, inst.rest),
              start_inst.lineno,
              mode="async",
              thread=thread,
              computation=cname,
              intervening_ops=inter_ops,
              intervening_compute_ops=inter_compute,
              name=inst.name,
          )
      elif op == "async-start":
        mc = _CALLS_RE.search(inst.rest)
        if mc:
          inner = _resolve_inner_collectives(mc.group(1))
          if inner:
            mt = _ASYNC_THREAD_RE.search(inst.rest)
            thread = mt.group(1) if mt else comp_threads.get(mc.group(1), "main")
            open_async[inst.name] = (thread, pos, inst, inner)
      elif op == "async-update":
        arg_name = _first_operand_name(inst.rest)
        if arg_name and arg_name in open_async:
          thread, handoff_pos, start_inst, inner_list = open_async.pop(arg_name)
          # Advance handoff only when `async-update` binds additional tensor operand(s)
          # beyond the async context handle (1-arg polling updates preserve prior handoff).
          new_handoff = pos if _count_call_operands(inst.rest) > 1 else handoff_pos
          open_async[inst.name] = (thread, new_handoff, start_inst, inner_list)
      elif op == "async-done":
        arg_name = _first_operand_name(inst.rest)
        if arg_name and arg_name in open_async:
          thread, handoff_pos, start_inst, inner_list = open_async.pop(arg_name)
          inter_ops, inter_compute = _count_intervening(insts, handoff_pos, pos)
          for inner_inst, mult in inner_list:
            _record_collective(
                inner_inst.opcode,
                inner_inst.shape_expr,
                (start_inst.rest, inst.rest, inner_inst.rest),
                start_inst.lineno,
                count=mult,
                mode="async",
                thread=thread,
                computation=cname,
                intervening_ops=inter_ops,
                intervening_compute_ops=inter_compute,
                name=inst.name,
            )
      elif op == "copy":
        sz = _sum_shape_bytes(inst.shape_expr)
        if sz >= 256 * MIB:
          suspicious_ops.append(
              {
                  "op": "copy",
                  "size_bytes": sz,
                  "size_mib": round(sz / MIB, 1),
                  "shape": _first_shape_label(inst.shape_expr),
                  "spmd": 'is_spmd_generated="true"' in inst.rest,
                  "source": _resolve_source_location(inst.rest, sections),
                  "line": inst.lineno,
                  "count": 1,
              }
          )

    # Account for unclosed starts (e.g. loop-pipelined prefetches whose done lives outside this comp).
    for base_op, thread, handoff_pos, start_inst in open_direct.values():
      inter_ops, inter_compute = _count_intervening(insts, handoff_pos, len(insts))
      out_shape = _direct_start_output_shape(base_op, start_inst.shape_expr)
      _record_collective(
          base_op,
          out_shape,
          (start_inst.rest,),
          start_inst.lineno,
          mode="async",
          thread=thread,
          computation=cname,
          intervening_ops=inter_ops,
          intervening_compute_ops=inter_compute,
          name=start_inst.name,
      )
    for thread, handoff_pos, start_inst, inner_list in open_async.values():
      inter_ops, inter_compute = _count_intervening(insts, handoff_pos, len(insts))
      for inner_inst, mult in inner_list:
        _record_collective(
            inner_inst.opcode,
            inner_inst.shape_expr,
            (start_inst.rest, inner_inst.rest),
            start_inst.lineno,
            count=mult,
            mode="async",
            thread=thread,
            computation=cname,
            intervening_ops=inter_ops,
            intervening_compute_ops=inter_compute,
            name=start_inst.name,
        )

  # Separate SPMD collectives from giant copies so copies never crowd out collectives.
  grouped_colls: dict[tuple[Any, ...], dict[str, Any]] = {}
  grouped_copies: dict[tuple[Any, ...], dict[str, Any]] = {}
  for item in suspicious_ops:
    key = (item["op"], item["shape"], item["spmd"], item["source"])
    target = grouped_copies if item["op"] == "copy" else grouped_colls
    if key not in target:
      target[key] = dict(item)
    else:
      target[key]["count"] += item["count"]

  top_colls = sorted(grouped_colls.values(), key=lambda x: (-x["size_bytes"], -x["count"]))[:15]
  top_copies = sorted(grouped_copies.values(), key=lambda x: (-x["size_bytes"], -x["count"]))[:10]
  hlo_file = os.path.basename(path)
  return {
      "is_scheduled": is_scheduled,
      "hlo_file": hlo_file,
      "collectives": coll_summary,
      "scheduling": _summarize_scheduling(is_scheduled, hlo_file, scheduling_events),
      "top_suspicious_ops": top_colls + top_copies,
      "while_loop_count": while_count,
      "sites": sites,
      "sections": sections,
      "comps": comps,
  }


def _summarize_scheduling(
    is_scheduled: bool,
    hlo_file: str,
    events: list[dict[str, Any]],
) -> dict[str, Any]:
  """Aggregates exposed vs. overlapped collective counts, bytes, and top exposed ops."""
  by_op_raw: dict[str, dict[str, Any]] = {}
  total_count = 0
  total_bytes = 0
  overlapped_bytes = 0
  exposed_bytes = 0
  overlapped_count = 0
  exposed_count = 0
  exposed_events: list[dict[str, Any]] = []

  for ev in events:
    op = ev["op"]
    cnt = ev.get("count", 1)
    sz = ev["size_bytes"] * cnt
    total_count += cnt
    total_bytes += sz
    rec = by_op_raw.setdefault(
        op,
        {
            "total_count": 0,
            "overlapped_count": 0,
            "exposed_count": 0,
            "total_bytes": 0,
            "overlapped_bytes": 0,
            "exposed_bytes": 0,
            "threads": {},
        },
    )
    rec["total_count"] += cnt
    rec["total_bytes"] += sz
    t_rec = rec["threads"].setdefault(
        ev["thread"],
        {"overlapped_count": 0, "exposed_count": 0, "overlapped_bytes": 0, "exposed_bytes": 0},
    )
    if is_scheduled:
      if ev["overlapped"]:
        overlapped_count += cnt
        overlapped_bytes += sz
        rec["overlapped_count"] += cnt
        rec["overlapped_bytes"] += sz
        t_rec["overlapped_count"] += cnt
        t_rec["overlapped_bytes"] += sz
      else:
        exposed_count += cnt
        exposed_bytes += sz
        rec["exposed_count"] += cnt
        rec["exposed_bytes"] += sz
        t_rec["exposed_count"] += cnt
        t_rec["exposed_bytes"] += sz
        exposed_events.append(ev)

  by_op: dict[str, dict[str, Any]] = {}
  for op, rec in sorted(by_op_raw.items()):
    threads_fmt = {
        t: {
            "overlapped_count": tr["overlapped_count"] if is_scheduled else None,
            "exposed_count": tr["exposed_count"] if is_scheduled else None,
            "overlapped_gib": round(tr["overlapped_bytes"] / GIB, 3) if is_scheduled else None,
            "exposed_gib": round(tr["exposed_bytes"] / GIB, 3) if is_scheduled else None,
        }
        for t, tr in sorted(rec["threads"].items())
    }
    by_op[op] = {
        "total_count": rec["total_count"],
        "overlapped_count": rec["overlapped_count"] if is_scheduled else None,
        "exposed_count": rec["exposed_count"] if is_scheduled else None,
        "total_bytes": rec["total_bytes"],
        "overlapped_bytes": rec["overlapped_bytes"] if is_scheduled else None,
        "exposed_bytes": rec["exposed_bytes"] if is_scheduled else None,
        "total_gib": round(rec["total_bytes"] / GIB, 3),
        "overlapped_gib": round(rec["overlapped_bytes"] / GIB, 3) if is_scheduled else None,
        "exposed_gib": round(rec["exposed_bytes"] / GIB, 3) if is_scheduled else None,
        "threads": threads_fmt,
    }

  overlap_ratio = round(overlapped_bytes / total_bytes, 4) if (is_scheduled and total_bytes > 0) else None
  top_exposed = sorted(exposed_events, key=lambda e: (-(e["size_bytes"] * e.get("count", 1)), e["line"]))[:15]
  return {
      "is_scheduled": is_scheduled,
      "hlo_file": hlo_file,
      "total_collectives": total_count,
      "overlapped_collectives": overlapped_count if is_scheduled else None,
      "exposed_collectives": exposed_count if is_scheduled else None,
      "total_bytes": total_bytes,
      "overlapped_bytes": overlapped_bytes if is_scheduled else None,
      "exposed_bytes": exposed_bytes if is_scheduled else None,
      "total_gib": round(total_bytes / GIB, 3),
      "overlapped_gib": round(overlapped_bytes / GIB, 3) if is_scheduled else None,
      "exposed_gib": round(exposed_bytes / GIB, 3) if is_scheduled else None,
      "overlap_ratio_by_bytes": overlap_ratio,
      "by_op": by_op,
      "top_exposed": top_exposed,
  }


def _unchunked_logits_gib(top_buffers: list[dict[str, Any]]) -> float:
  """Estimates unchunked logits HBM while ignoring small vocab tensors in reused slots."""
  logits_gib = 0.0
  for buf in top_buffers[:6]:
    if buf["size_gib"] < 4.0:
      continue
    # Only blame the buffer slot on unchunked logits if an individual tensor inside
    # the slot has a trailing vocab dimension >= 50,000 AND itself occupies >= 4 GiB.
    has_large_vocab_tensor = False
    for m in _SHAPE_RE.finditer(buf["shapes"]):
      dims = [int(d) for d in m.group(2).split(",") if d.isdigit()]
      if len(dims) >= 2 and dims[-1] >= 50000 and _shape_nbytes(m.group(0)) >= 4 * GIB:
        has_large_vocab_tensor = True
        break
    if has_large_vocab_tensor:
      logits_gib += buf["size_gib"]
  return logits_gib


def _generate_recommendations(audit: dict[str, Any], hbm_limit_gib: float | None) -> list[dict[str, str]]:
  """Generates actionable HBM, host-offload, topology, SPMD bug, and overlap recommendations."""
  recs: list[dict[str, str]] = []
  hbm_gib = audit["hbm_total_gib"]
  param_gib = audit["hbm_param_gib"]
  host_gib = audit["host_offload_gib"]

  logits_gib = _unchunked_logits_gib(audit["top_hbm_buffers"])
  if logits_gib >= 8.0:
    pct = 100.0 * logits_gib / max(hbm_gib, 0.1)
    recs.append(
        {
            "kind": "CAPACITY_OR_SPEED",
            "title": f"Unchunked logits consume ~{logits_gib:.1f} GiB ({pct:.0f}% of HBM)",
            "action": (
                "Try `num_vocab_tiling=8` (saves ~87% of logits HBM). Spend freed HBM on either a "
                "half-slice topology (50% fewer devices) or removing host offload / remat for higher MFU."
            ),
        }
    )

  if hbm_limit_gib and host_gib >= 2.0:
    free_gib = hbm_limit_gib - hbm_gib
    if free_gib > host_gib + 4.0:
      recs.append(
          {
              "kind": "SPEED_MFU",
              "title": f"{free_gib:.1f} GiB idle HBM while offloading {host_gib:.1f} GiB to host memory",
              "action": (
                  "Test `decoder_layer_input=device` (drop host offload) via AOT compile to eliminate "
                  "host-transfer overhead while staying inside HBM."
              ),
          }
      )

  if hbm_limit_gib and param_gib > 0 and hbm_gib + param_gib < hbm_limit_gib - 2.0:
    est_half = hbm_gib + param_gib
    recs.append(
        {
            "kind": "CAPACITY_HALF_SLICE",
            "title": f"Possible half-slice fit (~{est_half:.1f} GiB estimated vs {hbm_limit_gib:.2f} GiB cap)",
            "action": (
                "Run AOT compile at half the device count keeping identical `per_device_batch_size` "
                "to confirm 50% capacity savings."
            ),
        }
    )

  for op in audit["top_suspicious_ops"]:
    if op["spmd"] and op["op"] in ("all-to-all", "collective-permute") and op["size_mib"] >= 32.0:
      recs.append(
          {
              "kind": "BUG_SUSPECT",
              "title": f"SPMD {op['op']} ({op['size_mib']:.1f} MiB x{op['count']} {op['shape']}) at {op['source']}",
              "action": (
                  "Inspect reshape/sharding at this file:line — likely a reshape splitting a sharded "
                  "batch/seq/head axis across a replicated tile or microbatch axis."
              ),
          }
      )

  sched = audit["scheduling"]
  if sched["is_scheduled"] and sched["exposed_gib"] >= 0.5:
    exposed_gib = sched["exposed_gib"]
    total_gib = max(sched["total_gib"], 0.001)
    exposed_pct = 100.0 * exposed_gib / total_gib
    top_exp = sched["top_exposed"][0] if sched["top_exposed"] else None
    if top_exp:
      _, top_sz = _format_event_size_mib(top_exp)
      top_hint = f" Largest: `{top_exp['op']}` ({top_sz}, {top_exp['mode']}/{top_exp['thread']}) at {top_exp['source']}."
    else:
      top_hint = ""
    recs.append(
        {
            "kind": "SPEED_MFU",
            "title": (
                f"Exposed collectives on critical path: {sched['exposed_collectives']} ops "
                f"({exposed_gib:.3f} GiB/step, {exposed_pct:.0f}% of collective traffic)"
            ),
            "action": (
                "Review HLO scheduling overlap table to determine whether these are step-boundary "
                f"prologue/epilogue ops or unhidden loop collectives.{top_hint}"
            ),
        }
    )
  return recs


def audit_dump(
    dump_dir: str,
    module_hint: str = "jit_train_step",
    hbm_limit_gib: float | None = None,
) -> dict[str, Any]:
  """Audits a single XLA HLO dump directory and returns structured HBM/collective/scheduling metrics."""
  mem_p, ba_p, hlo_p = _select_dump_files(dump_dir, module_hint)
  if not mem_p or not hlo_p:
    raise FileNotFoundError(
        f"Missing required XLA HLO dumps in {dump_dir} (memory-usage-report={mem_p}, after_optimizations/lhs={hlo_p})"
    )

  mem = _parse_memory_report(mem_p)
  ba = (
      _parse_buffer_assignment(ba_p)
      if ba_p
      else {"hbm_param": 0, "hbm_temp_alloc": 0, "hbm_other": 0, "host_offload_ba": 0}
  )
  hlo = _parse_hlo_module(hlo_p)

  hbm_total = mem["hbm_total"]
  hbm_temp_alloc = ba["hbm_temp_alloc"] if ba_p is not None else max(0, hbm_total - ba["hbm_param"])
  host_offload = mem["host_offload"] or ba["host_offload_ba"]
  headroom_gib = round(hbm_limit_gib - (hbm_total / GIB), 3) if hbm_limit_gib is not None else None
  oom = bool(hbm_limit_gib is not None and (hbm_total / GIB) > hbm_limit_gib)

  result: dict[str, Any] = {
      "dump_dir": os.path.abspath(dump_dir),
      "memory_report_file": os.path.basename(mem_p),
      "buffer_assignment_file": os.path.basename(ba_p) if ba_p else None,
      "hlo_file": os.path.basename(hlo_p),
      "hbm_limit_gib": hbm_limit_gib,
      "oom": oom,
      "headroom_gib": headroom_gib,
      "is_scheduled": hlo["is_scheduled"],
      "memory_spaces": mem["spaces"],
      "hbm_total_bytes": hbm_total,
      "hbm_total_gib": round(hbm_total / GIB, 3),
      "hbm_param_gib": round(ba["hbm_param"] / GIB, 3),
      "hbm_temp_alloc_gib": round(hbm_temp_alloc / GIB, 3),
      "hbm_other_gib": round(ba["hbm_other"] / GIB, 3),
      "host_offload_gib": round(host_offload / GIB, 3),
      "vmem_gib": round(mem["vmem_total"] / GIB, 4),
      "while_loop_count": hlo["while_loop_count"],
      "collectives": {
          k: {"count": v["count"], "bytes": v["bytes"], "gib": round(v["bytes"] / GIB, 3)}
          for k, v in sorted(hlo["collectives"].items())
      },
      "scheduling": hlo["scheduling"],
      "top_hbm_buffers": mem["top_hbm_buffers"][:10],
      "top_suspicious_ops": hlo["top_suspicious_ops"],
  }
  result["recommendations"] = _generate_recommendations(result, hbm_limit_gib)
  return result


def diff_audits(
    before: dict[str, Any],
    after: dict[str, Any],
    label_a: str = "Before",
    label_b: str = "After",
) -> dict[str, Any]:
  """Computes HBM, collective, and exposed-collective deltas between two audit results."""
  all_ops = sorted(set(before["collectives"]) | set(after["collectives"]))
  delta_collectives: dict[str, dict[str, Any]] = {}
  for op in all_ops:
    ca = before["collectives"].get(op, {"count": 0, "bytes": 0, "gib": 0.0})
    cb = after["collectives"].get(op, {"count": 0, "bytes": 0, "gib": 0.0})
    delta_collectives[op] = {
        "before_count": ca["count"],
        "after_count": cb["count"],
        "delta_count": cb["count"] - ca["count"],
        "before_gib": ca["gib"],
        "after_gib": cb["gib"],
        "delta_gib": round(cb["gib"] - ca["gib"], 3),
    }

  sa = before["scheduling"]
  sb = after["scheduling"]
  both_scheduled = bool(sa["is_scheduled"] and sb["is_scheduled"])
  delta_scheduling: dict[str, Any] = {"both_scheduled": both_scheduled}
  if both_scheduled:
    by_op_sched: dict[str, dict[str, Any]] = {}
    sched_ops = sorted(set(sa["by_op"]) | set(sb["by_op"]))
    empty_op = {"exposed_count": 0, "exposed_gib": 0.0, "overlapped_count": 0, "overlapped_gib": 0.0}
    for op in sched_ops:
      oa = sa["by_op"].get(op, empty_op)
      ob = sb["by_op"].get(op, empty_op)
      by_op_sched[op] = {
          "before_exposed_count": oa["exposed_count"],
          "after_exposed_count": ob["exposed_count"],
          "delta_exposed_count": ob["exposed_count"] - oa["exposed_count"],
          "before_exposed_gib": oa["exposed_gib"],
          "after_exposed_gib": ob["exposed_gib"],
          "delta_exposed_gib": round(ob["exposed_gib"] - oa["exposed_gib"], 3),
          "before_overlapped_count": oa["overlapped_count"],
          "after_overlapped_count": ob["overlapped_count"],
          "delta_overlapped_count": ob["overlapped_count"] - oa["overlapped_count"],
          "before_overlapped_gib": oa["overlapped_gib"],
          "after_overlapped_gib": ob["overlapped_gib"],
          "delta_overlapped_gib": round(ob["overlapped_gib"] - oa["overlapped_gib"], 3),
      }
    delta_scheduling.update(
        {
            "before_exposed_collectives": sa["exposed_collectives"],
            "after_exposed_collectives": sb["exposed_collectives"],
            "delta_exposed_collectives": sb["exposed_collectives"] - sa["exposed_collectives"],
            "before_exposed_gib": sa["exposed_gib"],
            "after_exposed_gib": sb["exposed_gib"],
            "delta_exposed_gib": round(sb["exposed_gib"] - sa["exposed_gib"], 3),
            "before_overlapped_gib": sa["overlapped_gib"],
            "after_overlapped_gib": sb["overlapped_gib"],
            "delta_overlapped_gib": round(sb["overlapped_gib"] - sa["overlapped_gib"], 3),
            "by_op": by_op_sched,
        }
    )

  return {
      "label_a": label_a,
      "label_b": label_b,
      "delta_hbm_gib": round(after["hbm_total_gib"] - before["hbm_total_gib"], 3),
      "delta_param_gib": round(after["hbm_param_gib"] - before["hbm_param_gib"], 3),
      "delta_temp_alloc_gib": round(after["hbm_temp_alloc_gib"] - before["hbm_temp_alloc_gib"], 3),
      "delta_other_gib": round(after["hbm_other_gib"] - before["hbm_other_gib"], 3),
      "delta_host_offload_gib": round(after["host_offload_gib"] - before["host_offload_gib"], 3),
      "delta_collectives": delta_collectives,
      "delta_scheduling": delta_scheduling,
      "before": before,
      "after": after,
  }


def _format_event_size_mib(event: dict[str, Any]) -> tuple[float, str]:
  """Formats an event's multiplicity-weighted size in MiB."""
  cnt = event.get("count", 1)
  total_mib = round((event["size_bytes"] * cnt) / MIB, 1)
  if cnt == 1:
    sz_str = f"{event['size_mib']:.1f} MiB"
  elif event["size_mib"] >= 0.1:
    sz_str = f"{total_mib:.1f} MiB ({event['size_mib']:.1f} MiB x{cnt})"
  else:
    sz_str = f"{total_mib:.1f} MiB (x{cnt})"
  return total_mib, sz_str


def _format_exposed_event(event: dict[str, Any]) -> str | None:
  """Formats one exposed collective entry if its weighted size is >= 1 MiB."""
  total_mib, sz_str = _format_event_size_mib(event)
  if total_mib < 1.0:
    return None
  return f"`{event['op']}` {sz_str} ({event['mode']}/{event['thread']} @ {event['source']})"


def format_inspect_markdown(res: dict[str, Any], label: str) -> str:
  """Formats a single-dump audit result as readable Markdown."""
  status = "OOM" if res["oom"] else ("PASS" if res["hbm_limit_gib"] is not None else "INFO")
  hr = f" ({res['headroom_gib']:+.2f} GiB headroom)" if res["headroom_gib"] is not None else ""
  lines = [
      f"## Zero-TPU HLO Audit: {label} [{status}]",
      (
          f"- **Total HBM:** `{res['hbm_total_gib']:.3f} GiB`{hr} "
          f"(`Params {res['hbm_param_gib']:.2f} GiB` + `Temp Alloc {res['hbm_temp_alloc_gib']:.2f} GiB` "
          f"+ `Other {res['hbm_other_gib']:.2f} GiB`)"
      ),
      (
          f"- **Host Offload (PCIe):** `{res['host_offload_gib']:.2f} GiB` | "
          f"**VMEM:** `{res['vmem_gib'] * 1024:.1f} MiB` | **While loops:** `{res['while_loop_count']}`"
      ),
  ]
  if res["collectives"]:
    coll_parts = [f"`{op}`: {v['count']} ({v['gib']:.3f} GiB)" for op, v in res["collectives"].items()]
    lines.append(f"- **Collectives:** {', '.join(coll_parts)}")
  if res["top_hbm_buffers"]:
    top3 = ", ".join(f"`{b['size_gib']:.2f} GiB` ({b['shapes'][:48]})" for b in res["top_hbm_buffers"][:3])
    lines.append(f"- **Top HBM Buffers:** {top3}")

  sched = res["scheduling"]
  if sched["total_collectives"] > 0:
    lines.append("")
    lines.append("### Collective Scheduling (Exposed vs. Overlapped)")
    if not sched["is_scheduled"]:
      lines.append(
          f"- **Warning:** `{sched['hlo_file']}` does not have `is_scheduled=true`; "
          "overlap classification requires a scheduled post-LHS HLO dump."
      )
    else:
      ratio = sched["overlap_ratio_by_bytes"]
      ratio_str = f"{100.0 * ratio:.1f}% overlapped by bytes" if ratio is not None else "n/a"
      lines.append(
          f"- **Summary:** `{sched['overlapped_collectives']}` overlapped (`{sched['overlapped_gib']:.3f} GiB`) | "
          f"`{sched['exposed_collectives']}` exposed (`{sched['exposed_gib']:.3f} GiB`) | {ratio_str}"
      )
      for op, info in sched["by_op"].items():
        lines.append(
            f"- **`{op}`:** overlapped `{info['overlapped_count']}` (`{info['overlapped_gib']:.3f} GiB`) | "
            f"exposed `{info['exposed_count']}` (`{info['exposed_gib']:.3f} GiB`)"
        )
      if sched["top_exposed"]:
        top_exp_parts = [p for p in (_format_exposed_event(e) for e in sched["top_exposed"][:5]) if p]
        if top_exp_parts:
          lines.append(f"- **Largest Exposed:** {', '.join(top_exp_parts)}")

  if res["recommendations"]:
    lines.append("")
    lines.append("### Recommendations & Bug Suspects")
    for rec in res["recommendations"]:
      lines.append(f"- **[{rec['kind']}]** {rec['title']} -> {rec['action']}")
  return "\n".join(lines)


def format_diff_markdown(diff_obj: dict[str, Any]) -> str:
  """Formats a two-dump diff result as readable Markdown."""
  ra = diff_obj["before"]
  rb = diff_obj["after"]
  lines = [
      f"## Zero-TPU HLO Diff: {diff_obj['label_a']} -> {diff_obj['label_b']}",
      (
          f"- **Total HBM:** `{ra['hbm_total_gib']:.3f}` -> `{rb['hbm_total_gib']:.3f} GiB` "
          f"(`{diff_obj['delta_hbm_gib']:+.3f} GiB`)"
      ),
      (
          f"- **Params:** `{ra['hbm_param_gib']:.3f}` -> `{rb['hbm_param_gib']:.3f} GiB` "
          f"(`{diff_obj['delta_param_gib']:+.3f} GiB`)"
      ),
      (
          f"- **Temp Alloc:** `{ra['hbm_temp_alloc_gib']:.3f}` -> `{rb['hbm_temp_alloc_gib']:.3f} GiB` "
          f"(`{diff_obj['delta_temp_alloc_gib']:+.3f} GiB`)"
      ),
      (
          f"- **Other HBM:** `{ra['hbm_other_gib']:.3f}` -> `{rb['hbm_other_gib']:.3f} GiB` "
          f"(`{diff_obj['delta_other_gib']:+.3f} GiB`)"
      ),
      (
          f"- **Host Offload:** `{ra['host_offload_gib']:.3f}` -> `{rb['host_offload_gib']:.3f} GiB` "
          f"(`{diff_obj['delta_host_offload_gib']:+.3f} GiB`)"
      ),
  ]
  if diff_obj["delta_collectives"]:
    lines.append("")
    lines.append("### Collective Deltas")
    for op, d in diff_obj["delta_collectives"].items():
      lines.append(
          f"- **`{op}`:** `{d['before_count']}` -> `{d['after_count']}` ({d['delta_count']:+d}) | "
          f"`{d['before_gib']:.3f}` -> `{d['after_gib']:.3f} GiB` (`{d['delta_gib']:+.3f} GiB`)"
      )
  ds = diff_obj["delta_scheduling"]
  if ds["both_scheduled"]:
    lines.append("")
    lines.append("### Scheduling Overlap Deltas (Exposed Collectives)")
    lines.append(
        f"- **Exposed Total:** `{ds['before_exposed_collectives']}` -> `{ds['after_exposed_collectives']}` "
        f"({ds['delta_exposed_collectives']:+d}) | "
        f"`{ds['before_exposed_gib']:.3f}` -> `{ds['after_exposed_gib']:.3f} GiB` "
        f"(`{ds['delta_exposed_gib']:+.3f} GiB`)"
    )
    for op, d in ds["by_op"].items():
      if d["delta_exposed_count"] != 0 or d["delta_exposed_gib"] != 0.0:
        lines.append(
            f"- **`{op}` exposed:** `{d['before_exposed_count']}` -> `{d['after_exposed_count']}` "
            f"({d['delta_exposed_count']:+d}) | "
            f"`{d['before_exposed_gib']:.3f}` -> `{d['after_exposed_gib']:.3f} GiB` "
            f"(`{d['delta_exposed_gib']:+.3f} GiB`)"
        )
  elif ra["scheduling"]["total_collectives"] > 0 or rb["scheduling"]["total_collectives"] > 0:
    lines.append("")
    lines.append("### Scheduling Overlap Deltas (Exposed Collectives)")
    lines.append("- **Skipped:** at least one dump lacks `is_scheduled=true`.")
  return "\n".join(lines)


def _group_size(text: str) -> int:
  """Returns the device count of the first replica group of a collective."""
  m = re.search(r"replica_groups=\[\d+,(\d+)\]", text)
  if m:
    return int(m.group(1))
  m = re.search(r"replica_groups=\{\{([^}]*)\}", text)
  if m:
    return len(m.group(1).split(","))
  m = re.search(r"replica_groups=mesh\[([^\]]*)\]\s*\{([^}]*)\}", text)
  if m:
    axis_sizes = dict(re.findall(r"'(\w+)'=(\d+)", m.group(1)))
    size = 1
    for axis in re.findall(r"'(\w+)'", m.group(2)):
      size *= int(axis_sizes.get(axis, 1))
    return size
  return 1


def _op_name(text: str) -> str:
  """Returns `metadata={op_name=...}` with per-compile `.N` suffixes removed."""
  m = _OP_NAME_RE.search(text)
  return re.sub(r"\.\d+(?=/|$)", "", m.group(1)) if m else ""


def extract_collective_sites(hlo_path: str) -> list[dict[str, Any]]:
  """Returns one lowering-class record per collective tuple slot in an HLO dump (`.txt` or `.gz`)."""
  hlo = _parse_hlo_module(hlo_path)
  sections, comps = hlo["sections"], hlo["comps"]
  gte_by_comp: dict[str, dict[tuple[str | None, int], _HloInstruction]] = {}
  sites: list[dict[str, Any]] = []
  for rec in hlo["sites"]:
    if rec["comp"] not in gte_by_comp:
      gtes: dict[tuple[str | None, int], _HloInstruction] = {}
      for inst in comps.get(rec["comp"], ()):
        idx_m = _GTE_INDEX_RE.search(inst.rest)
        if inst.opcode == "get-tuple-element" and idx_m:
          gtes.setdefault((_first_operand_name(inst.rest), int(idx_m.group(1))), inst)
      gte_by_comp[rec["comp"]] = gtes

    texts = rec["texts"]
    joined = " ".join(texts)
    ring_dims = len(set(_ICI_RING_DIM_RE.findall(joined)))
    if ring_dims >= 2:
      schedule = "ND"
    elif ring_dims or "ici_strategy_config" in joined:
      schedule = "1D"
    else:
      schedule = "DEFAULT"
    # SparseCore offload shows up as the collective's execution thread (async computation
    # `execution_thread="sparsecore"`) or as an offload hint in its backend config.
    engine = "SPARSECORE" if rec["thread"] == "sparsecore" or _SPARSECORE_RE.search(joined) else "TENSORCORE"
    base_name = next((n for n in map(_op_name, texts) if n), "")
    base_src = next((s for s in (_resolve_source_location(t, sections) for t in texts) if s != "unknown"), "unknown")
    dims_m = _DIMS_ATTR_RE.search(joined)
    scatter_dim = int(dims_m.group(1)) if dims_m else 0
    group = _group_size(joined)

    slots = list(_SHAPE_RE.finditer(rec["shape"]))
    for idx, m in enumerate(slots):
      # Combined (tuple) collectives: take each slot's provenance from its get-tuple-element.
      gte = gte_by_comp[rec["comp"]].get((rec["name"], idx)) if len(slots) > 1 else None
      op_name = _op_name(gte.rest) if gte else ""
      source = _resolve_source_location(gte.rest, sections) if gte else "unknown"
      dims = [int(d) for d in m.group(2).split(",") if d]
      if rec["op"] == "reduce-scatter" and scatter_dim < len(dims):
        dims[scatter_dim] *= group  # Topology-invariant global shape.
      has_global_shape = rec["op"] not in ("collective-permute", "all-to-all")
      sites.append(
          {
              "op": rec["op"],
              "engine": engine,
              "schedule": schedule,
              "bytes": _shape_nbytes(m.group(0)),
              "op_name": op_name or (f"{base_name}#{idx}" if base_name and len(slots) > 1 else base_name),
              "source": source if source != "unknown" else base_src,
              "global_shape": f"{m.group(1)}{sorted(dims)}" if has_global_shape else "",
          }
      )
  return sites


def _primitive_rank(site: dict[str, Any]) -> int:
  if site["op"] == "collective-permute":
    return 0
  return 1 if site["op"] == "all-reduce" and site["engine"] == "TENSORCORE" else 2


def diff_cross_scale(ref_hlo: str, target_hlo: str, min_coverage: float = 0.5) -> dict[str, Any]:
  """Aligns collective sites across two topologies and flags lowering-class regressions.

  Sites are matched by `op_name`, then StackFrames `file:line`, then global tensor shape
  (for metadata-stripped collectives).

  Args:
    ref_hlo: Reference (small-topology) HLO text dump path.
    target_hlo: Target (large-topology) HLO text dump path.
    min_coverage: Minimum fraction of reference sites that must align.

  Returns:
    Dict with `status` (LOWERING_REGRESSION, INSUFFICIENT_COVERAGE, or EQUIVALENT),
    alignment coverage, per-topology summaries, and regressions.
  """
  ref, tgt = extract_collective_sites(ref_hlo), extract_collective_sites(target_hlo)
  free = set(range(len(tgt)))
  pending = list(range(len(ref)))
  pairs: list[tuple[dict[str, Any], dict[str, Any]]] = []
  matched_by = {"op_name": 0, "source": 0, "global_shape": 0}
  for key in matched_by:
    index: dict[str, list[int]] = {}
    for ti in sorted(free):
      index.setdefault(tgt[ti][key], []).append(ti)
    unmatched = []
    for ri in pending:
      r = ref[ri]
      # Global tensor shapes are scale-invariant, so they must agree whenever both are known.
      cands = []
      if r[key] not in ("", "unknown"):
        cands = [
            ti
            for ti in index.get(r[key], ())
            if ti in free and (not r["global_shape"] or tgt[ti]["global_shape"] in ("", r["global_shape"]))
        ]
      if not cands:
        unmatched.append(ri)
        continue
      best = min(cands, key=lambda ti, r=r: (tgt[ti]["op"] != r["op"], abs(tgt[ti]["bytes"] - r["bytes"])))
      free.discard(best)
      pairs.append((r, tgt[best]))
      matched_by[key] += 1
    pending = unmatched

  regressions = []
  for r, t in pairs:
    reasons = []
    if r["engine"] == "SPARSECORE" and t["engine"] == "TENSORCORE":
      reasons.append("ENGINE_DOWNGRADE")
    if r["schedule"] == "ND" and t["schedule"] == "1D":
      reasons.append("SCHEDULE_DOWNGRADE")
    if _primitive_rank(t) < _primitive_rank(r):
      reasons.append("PRIMITIVE_DOWNGRADE")
    if t["op"] != r["op"] and r["bytes"] > 0 and t["bytes"] > _BYTE_AMP_RATIO * r["bytes"]:
      reasons.append(f"BYTE_AMPLIFICATION({t['bytes'] / r['bytes']:.1f}x)")
    if reasons:
      regressions.append(
          {
              "site": r["source"] if r["source"] != "unknown" else (r["op_name"] or r["global_shape"]),
              "ref": f"{r['op']}@{r['engine']}/{r['schedule']}",
              "target": f"{t['op']}@{t['engine']}/{t['schedule']}",
              "reasons": reasons,
          }
      )

  def _summary(sites: list[dict[str, Any]]) -> dict[str, int]:
    return {
        "sparsecore": sum(s["engine"] == "SPARSECORE" for s in sites),
        "tensorcore": sum(s["engine"] == "TENSORCORE" for s in sites),
        "collective_permute": sum(s["op"] == "collective-permute" for s in sites),
    }

  ref_sum, tgt_sum = _summary(ref), _summary(tgt)
  ref_cp = ref_sum["collective_permute"]
  permute_surge = tgt_sum["collective_permute"] > max(2 * ref_cp, ref_cp + 4)
  coverage = len(pairs) / len(ref) if ref else 1.0
  if regressions or permute_surge:
    status = "LOWERING_REGRESSION"
  elif coverage < min_coverage:
    status = "INSUFFICIENT_COVERAGE"
  else:
    status = "EQUIVALENT"
  return {
      "status": status,
      "alignment_coverage": round(coverage, 4),
      "matched_sites": len(pairs),
      "ref_sites": len(ref),
      "matched_by": matched_by,
      "permute_surge": permute_surge,
      "ref_summary": ref_sum,
      "target_summary": tgt_sum,
      "regressions": regressions,
  }


def format_cross_scale_markdown(res: dict[str, Any], label_a: str, label_b: str) -> str:
  """Formats a `diff_cross_scale` result as readable Markdown."""
  rs, ts = res["ref_summary"], res["target_summary"]
  lines = [
      f"## Cross-Scale Lowering Diff: {label_a} -> {label_b} [{res['status']}]",
      (
          f"- **Alignment coverage:** `{100 * res['alignment_coverage']:.1f}%` "
          f"(`{res['matched_sites']}/{res['ref_sites']}` sites; matched by {res['matched_by']})"
      ),
      (
          f"- **SC/TC collectives:** `{rs['sparsecore']}/{rs['tensorcore']}` -> "
          f"`{ts['sparsecore']}/{ts['tensorcore']}` | **collective-permute:** "
          f"`{rs['collective_permute']}` -> `{ts['collective_permute']}`"
          + (" [PERMUTE_SURGE]" if res["permute_surge"] else "")
      ),
  ]
  for reg in res["regressions"][:20]:
    lines.append(f"- **{reg['site']}:** `{reg['ref']}` -> `{reg['target']}` [{', '.join(reg['reasons'])}]")
  return "\n".join(lines)


def _resolve_hlo_path(path: str, module_hint: str) -> str:
  if os.path.isfile(path):
    return path
  hlo_p = _select_dump_files(path, module_hint)[2]
  if not hlo_p:
    raise FileNotFoundError(f"No after_optimizations or post-LHS HLO dump in {path}")
  return hlo_p


def main(argv: list[str] | None = None) -> int:
  parser = argparse.ArgumentParser(description="Deterministic Zero-TPU XLA HLO HBM & Collective Auditor.")
  sub = parser.add_subparsers(dest="cmd", required=True)

  p_in = sub.add_parser("inspect", help="Audit a single XLA HLO dump directory.")
  p_in.add_argument("dump_dir", help="Path to directory containing XLA HLO text dumps.")
  p_in.add_argument("--label", default="", help="Display label for the audit report.")
  p_in.add_argument("--module-hint", default="jit_train_step", help="Substring used to select the target HLO module.")
  p_in.add_argument(
      "--hbm-limit-gib",
      type=float,
      default=None,
      help="Usable per-device HBM cap in GiB (e.g. 94.74 for TPU7x, 31.25 for v6e). Omit for INFO-only mode.",
  )
  p_in.add_argument("--json", action="store_true", help="Emit structured JSON output.")

  p_df = sub.add_parser("diff", help="Compare two XLA HLO dump directories.")
  p_df.add_argument("dir_a", help="Baseline HLO dump directory.")
  p_df.add_argument("dir_b", help="Candidate HLO dump directory.")
  p_df.add_argument("--label-a", default="Before", help="Display label for baseline dump.")
  p_df.add_argument("--label-b", default="After", help="Display label for candidate dump.")
  p_df.add_argument("--module-hint", default="jit_train_step", help="Substring used to select the target HLO module.")
  p_df.add_argument(
      "--hbm-limit-gib",
      type=float,
      default=None,
      help="Usable per-device HBM cap in GiB for OOM check on candidate dump.",
  )
  p_df.add_argument(
      "--cross-scale",
      action="store_true",
      help="Compare per-site collective lowering classes across topologies (inputs may be dirs or HLO files).",
  )
  p_df.add_argument(
      "--min-coverage",
      type=float,
      default=0.5,
      help="Minimum fraction of reference collective sites that must align under --cross-scale.",
  )
  p_df.add_argument("--json", action="store_true", help="Emit structured JSON output.")

  args = parser.parse_args(argv)
  if args.cmd == "inspect":
    res = audit_dump(args.dump_dir, args.module_hint, args.hbm_limit_gib)
    if args.json:
      print(json.dumps(res, indent=2))
    else:
      label = args.label or os.path.basename(os.path.normpath(args.dump_dir))
      print(format_inspect_markdown(res, label))
    return 2 if res["oom"] else 0

  if args.cross_scale:
    cs = diff_cross_scale(
        _resolve_hlo_path(args.dir_a, args.module_hint),
        _resolve_hlo_path(args.dir_b, args.module_hint),
        args.min_coverage,
    )
    print(json.dumps(cs, indent=2) if args.json else format_cross_scale_markdown(cs, args.label_a, args.label_b))
    return 0 if cs["status"] == "EQUIVALENT" else 1

  ra = audit_dump(args.dir_a, args.module_hint, args.hbm_limit_gib)
  rb = audit_dump(args.dir_b, args.module_hint, args.hbm_limit_gib)
  diff_obj = diff_audits(ra, rb, args.label_a, args.label_b)
  if args.json:
    print(json.dumps(diff_obj, indent=2))
  else:
    print(format_diff_markdown(diff_obj))
  return 2 if rb["oom"] else 0


if __name__ == "__main__":
  raise SystemExit(main())
