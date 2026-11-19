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

"""Trace-time compiler and storage index mappings for V-shaped SPMD pipeline schedules.

V-shaped pipeline schedules (`"1f1b_v"`, `"zb_v"`, `"dualpipe_v"`) fold `2 * num_stages`
pipelined chunks across `num_stages` physical stages: stage `s` holds chunk `0` (layer `s`)
and chunk `1` (layer `2 * num_stages - 1 - s`) in parity-swizzled `[2, num_stages, ...]`
storage where slot `k = (c + s) % 2`. Every tick `t` then reads one uniform storage slot
across all stages (`k_F = t % 2`, `k_B = (t + 1) % 2`) and communicates only between
neighboring stages (or local self-turnarounds at stage `0` and apex stage `num_stages - 1`).
"""

from collections.abc import Mapping
import dataclasses
import enum
import functools
import math
from typing import Any, NamedTuple

import numpy as np

V_SCHEDULES: tuple[str, ...] = ("1f1b_v", "zb_v", "dualpipe_v")
B_MODES: tuple[str, ...] = ("none", "coupled", "split", "fused")


def _normalize_schedule(schedule: Any) -> str:
  """Normalizes an enum or string `pipeline_schedule` value to a lowercase string."""
  if isinstance(schedule, enum.Enum):
    schedule = schedule.value
  return str(schedule).lower() if schedule is not None else ""


def uses_v_schedule(cfg: Any) -> bool:
  """Returns whether `cfg` enables a V-shaped pipeline schedule (`1f1b_v`, `zb_v`, or `dualpipe_v`)."""
  if cfg is None:
    return False
  is_mapping = isinstance(cfg, Mapping)
  raw_sched = cfg.get("pipeline_schedule", "gpipe") if is_mapping else getattr(cfg, "pipeline_schedule", "gpipe")
  if _normalize_schedule(raw_sched) not in V_SCHEDULES:
    return False
  has_using_pp = ("using_pipeline_parallelism" in cfg) if is_mapping else hasattr(cfg, "using_pipeline_parallelism")
  if has_using_pp:
    using_pp = cfg["using_pipeline_parallelism"] if is_mapping else cfg.using_pipeline_parallelism
    return bool(using_pp)
  has_ici = ("ici_pipeline_parallelism" in cfg) if is_mapping else hasattr(cfg, "ici_pipeline_parallelism")
  has_dcn = ("dcn_pipeline_parallelism" in cfg) if is_mapping else hasattr(cfg, "dcn_pipeline_parallelism")
  if has_ici or has_dcn:
    ici = int((cfg.get("ici_pipeline_parallelism", 1) if is_mapping else getattr(cfg, "ici_pipeline_parallelism", 1)))
    dcn = int((cfg.get("dcn_pipeline_parallelism", 1) if is_mapping else getattr(cfg, "dcn_pipeline_parallelism", 1)))
    return ici * dcn >= 2
  return True


def _check_num_stages(num_stages: int) -> int:
  stages = int(num_stages)
  if stages < 2:
    raise ValueError(f"V-shaped pipeline schedules require num_stages >= 2, got {num_stages}.")
  return stages


def v_storage_layer_index(num_stages: int) -> np.ndarray:
  """Maps V-folded storage `(k, s)` to sequential layer index `l in [0, 2 * S)`.

  Returns an `int32` array `idx` of shape `(2, num_stages)` with
  `idx[k, s] = s` if `(k + s) % 2 == 0` else `2 * num_stages - 1 - s`.
  Indexing a sequential layer stack `seq` (`[2 * S, ...]`) as `seq[v_storage_layer_index(S)]`
  produces the V-folded `[2, S, ...]` tensor.
  """
  s_count = _check_num_stages(num_stages)
  k = np.arange(2, dtype=np.int32)[:, None]
  s = np.arange(s_count, dtype=np.int32)[None, :]
  return np.where((k + s) % 2 == 0, s, 2 * s_count - 1 - s).astype(np.int32)


def v_layer_storage_index(num_stages: int) -> tuple[np.ndarray, np.ndarray]:
  """Inverse of `v_storage_layer_index`: maps sequential layer `l in [0, 2 * S)` to `(k, s)`.

  Returns `(slot_idx, stage_idx)`, each `int32` of shape `(2 * num_stages,)`, such that
  `v[v_layer_storage_index(S)]` reconstructs the sequential `[2 * S, ...]` stack from
  V-folded `[2, S, ...]` storage.
  """
  s_count = _check_num_stages(num_stages)
  layers = np.arange(2 * s_count, dtype=np.int32)
  first_half = layers < s_count
  stage_idx = np.where(first_half, layers, 2 * s_count - 1 - layers).astype(np.int32)
  slot_idx = np.where(first_half, layers % 2, (stage_idx + 1) % 2).astype(np.int32)
  return slot_idx, stage_idx


def circular_to_v_storage_index(num_stages: int) -> tuple[np.ndarray, np.ndarray]:
  """Maps 2-repeat circular storage `[2, S, ...]` (`l = r * S + s`) into V-folded `[2, S, ...]`.

  Returns `(repeat_idx, stage_idx)`, each `int32` of shape `(2, num_stages)`, such that
  `v = circ[circular_to_v_storage_index(S)]` satisfies `v[k, s] = circ[0, s]` when `(k + s)`
  is even and `circ[1, S - 1 - s]` when `(k + s)` is odd.
  """
  s_count = _check_num_stages(num_stages)
  k = np.arange(2, dtype=np.int32)[:, None]
  s = np.arange(s_count, dtype=np.int32)[None, :]
  even = (k + s) % 2 == 0
  repeat_idx = np.where(even, 0, 1).astype(np.int32)
  stage_idx = np.where(even, s, s_count - 1 - s).astype(np.int32)
  return repeat_idx, stage_idx


def v_to_circular_storage_index(num_stages: int) -> tuple[np.ndarray, np.ndarray]:
  """Inverse of `circular_to_v_storage_index`: maps V storage `[2, S, ...]` to circular `[2, S, ...]`.

  Returns `(slot_idx, stage_idx)`, each `int32` of shape `(2, num_stages)`, such that
  `circ = v[v_to_circular_storage_index(S)]`.
  """
  s_count = _check_num_stages(num_stages)
  r = np.arange(2, dtype=np.int32)[:, None]
  s = np.arange(s_count, dtype=np.int32)[None, :]
  stage_idx = np.where(r == 0, s, s_count - 1 - s).astype(np.int32)
  slot_idx = np.where(r == 0, s % 2, (stage_idx + 1) % 2).astype(np.int32)
  return slot_idx, stage_idx


def stage_permutation(num_stages: int, parity: int) -> tuple[tuple[int, int], ...]:
  """Returns the nearest-neighbor/self `lax.ppermute` `(src, dst)` pairs at tick parity `p in {0, 1}`."""
  s_count = _check_num_stages(num_stages)
  p = int(parity) % 2
  pairs: list[tuple[int, int]] = []
  for s in range(s_count):
    if (p + s) % 2 == 0:
      dst = s + 1 if s < s_count - 1 else s
    else:
      dst = s - 1 if s > 0 else 0
    pairs.append((s, dst))
  return tuple(pairs)


def ring_slot(chunk: int, microbatch: int, stage: int, num_stages: int) -> int:
  """Collision-free live ring slot in `[0, 2 * S]` for `(chunk, microbatch, stage)`."""
  if chunk == 0:
    return int(microbatch) % (2 * num_stages - stage)
  return (2 * num_stages - stage) + (int(microbatch) % (stage + 1))


class TickSpec(NamedTuple):
  """Static operation composition of one sub-tick (`p = 0` even or `p = 1` odd)."""

  has_f: bool
  b_mode: str  # "none" | "coupled" | "split" | "fused"
  w_pop: bool
  has_tail: bool

  @property
  def has_b(self) -> bool:
    return self.b_mode != "none"

  @property
  def is_coupled(self) -> bool:
    return self.b_mode == "coupled"

  @property
  def is_split(self) -> bool:
    return self.b_mode == "split"

  @property
  def is_fused(self) -> bool:
    return self.b_mode == "fused"

  @property
  def short_label(self) -> str:
    """Returns a compact string label for this sub-tick composition."""
    label = "F" if self.has_f else ""
    if self.b_mode == "coupled":
      label += "BW"
    elif self.b_mode == "fused":
      label += "(BW)"
    elif self.b_mode == "split":
      label += "B"
    if self.w_pop:
      label += "W"
    if self.has_tail:
      label += "+tail"
    return label or "idle"


class Phase(NamedTuple):
  """Contiguous range of 2-tick macro-steps with identical static `(tick_a, tick_b)` composition."""

  composition: tuple[TickSpec, TickSpec]
  start_macro: int
  length: int

  @property
  def tick_a(self) -> TickSpec:
    return self.composition[0]

  @property
  def tick_b(self) -> TickSpec:
    return self.composition[1]

  @property
  def end_macro(self) -> int:
    return self.start_macro + self.length

  @property
  def start_tick(self) -> int:
    return 2 * self.start_macro

  @property
  def end_tick(self) -> int:
    return 2 * (self.start_macro + self.length)

  @property
  def name(self) -> str:
    a, b = self.composition
    return f"{a.short_label}__{b.short_label}".replace("+", "_").replace("(", "").replace(")", "").lower()


def _readonly(arr: np.ndarray) -> np.ndarray:
  arr.setflags(write=False)
  return arr


@dataclasses.dataclass(frozen=True, eq=False)
class VSchedule:
  """Compiled static tables and macro-step phase decomposition for a V-shaped pipeline schedule."""

  num_stages: int
  num_microbatches: int
  schedule: str
  num_ticks: int
  num_macros: int
  ring_slots: int
  fifo_slots: int
  phases: tuple[Phase, ...]
  pi_0: tuple[tuple[int, int], ...]
  pi_1: tuple[tuple[int, int], ...]
  # Per-tick [T, S] tables
  f_mb: np.ndarray
  f_valid: np.ndarray
  f_ring: np.ndarray
  f_chunk: np.ndarray
  b_mb: np.ndarray
  b_valid: np.ndarray
  b_ring: np.ndarray
  b_chunk: np.ndarray
  fifo_w: np.ndarray
  fifo_r: np.ndarray
  w_k: np.ndarray
  w_valid: np.ndarray
  # Per-macro [J] tables
  input_mb: np.ndarray
  input_valid: np.ndarray
  tail_mb: np.ndarray
  tail_valid: np.ndarray
  dinput_mb: np.ndarray
  dinput_valid: np.ndarray

  @property
  def perms(self) -> tuple[tuple[tuple[int, int], ...], tuple[tuple[int, int], ...]]:
    return (self.pi_0, self.pi_1)

  @property
  def perm_even(self) -> tuple[tuple[int, int], ...]:
    return self.pi_0

  @property
  def perm_odd(self) -> tuple[tuple[int, int], ...]:
    return self.pi_1

  def __hash__(self) -> int:
    return hash((self.num_stages, self.num_microbatches, self.schedule, self.phases, self.pi_0, self.pi_1))

  def __eq__(self, other: object) -> bool:
    if self is other:
      return True
    if not isinstance(other, VSchedule):
      return NotImplemented
    if (
        self.num_stages,
        self.num_microbatches,
        self.schedule,
        self.num_ticks,
        self.num_macros,
        self.ring_slots,
        self.fifo_slots,
        self.phases,
        self.pi_0,
        self.pi_1,
    ) != (
        other.num_stages,
        other.num_microbatches,
        other.schedule,
        other.num_ticks,
        other.num_macros,
        other.ring_slots,
        other.fifo_slots,
        other.phases,
        other.pi_0,
        other.pi_1,
    ):
      return False
    array_fields = (
        "f_mb",
        "f_valid",
        "f_ring",
        "f_chunk",
        "b_mb",
        "b_valid",
        "b_ring",
        "b_chunk",
        "fifo_w",
        "fifo_r",
        "w_k",
        "w_valid",
        "input_mb",
        "input_valid",
        "tail_mb",
        "tail_valid",
        "dinput_mb",
        "dinput_valid",
    )
    return all(np.array_equal(getattr(self, name), getattr(other, name)) for name in array_fields)

  def modeled_cost(
      self,
      t_f: float = 1.0,
      t_b: float = 1.0,
      t_w: float = 1.0,
      *,
      tF: float | None = None,  # pylint: disable=invalid-name
      tB: float | None = None,  # pylint: disable=invalid-name
      tW: float | None = None,  # pylint: disable=invalid-name
  ) -> float:
    """Lockstep modeled compute cost summed across all scheduled active sub-ticks."""
    tf = float(t_f if tF is None else tF)
    tb = float(t_b if tB is None else tB)
    tw = float(t_w if tW is None else tW)
    total = 0.0
    for phase in self.phases:
      for offset in range(phase.length):
        j = phase.start_macro + offset
        for p, tick in enumerate(phase.composition):
          t = 2 * j + p
          if tick.has_f:
            total += tf
          if tick.has_b:
            total += tb
          if tick.is_coupled or tick.is_fused:
            total += tw
          if tick.w_pop and bool(np.any(self.w_valid[t])):
            total += tw
    return total

  def check_invariants(self) -> None:
    """Verifies completeness, causality, permutations, ring reuse-after-free, FIFO safety, and cost."""
    s_count = self.num_stages
    m_count = self.num_microbatches
    expected_ticks = 2 * m_count + 4 * s_count - 2
    expected_macros = m_count + 2 * s_count - 1
    assert self.num_ticks == expected_ticks, (self.num_ticks, expected_ticks)
    assert self.num_macros == expected_macros, (self.num_macros, expected_macros)
    assert self.ring_slots == 2 * s_count + 2, (self.ring_slots, 2 * s_count + 2)
    assert self.fifo_slots == math.ceil(s_count / 2) + 1, (self.fifo_slots, math.ceil(s_count / 2) + 1)

    # 1. Even-tick phase partition of [0, J)
    cursor = 0
    tick_specs: list[TickSpec] = []
    for phase in self.phases:
      assert phase.start_macro == cursor, (phase.start_macro, cursor)
      assert phase.length >= 1, phase.length
      assert phase.start_tick % 2 == 0 and phase.end_tick % 2 == 0
      cursor += phase.length
      for _ in range(phase.length):
        tick_specs.append(phase.tick_a)
        tick_specs.append(phase.tick_b)
    assert cursor == self.num_macros, (cursor, self.num_macros)
    assert len(tick_specs) == self.num_ticks

    # 2. Nearest-neighbor / self bijections pi_0 and pi_1
    perm_maps: list[dict[int, int]] = []
    for perm in (self.pi_0, self.pi_1):
      assert len(perm) == s_count
      srcs = [u for u, _ in perm]
      dsts = [v for _, v in perm]
      assert set(srcs) == set(range(s_count)), perm
      assert set(dsts) == set(range(s_count)), perm
      for u, v in perm:
        assert abs(u - v) <= 1, f"Non-neighbor ppermute pair {(u, v)} in {perm}"
      perm_maps.append(dict(perm))

    # 3. Record F/B occurrences, slot uniformity, and ring & FIFO simulation
    f_ticks: dict[tuple[int, int, int], int] = {}
    b_ticks: dict[tuple[int, int, int], int] = {}
    w_counts: dict[tuple[int, int, int], int] = {}
    trash_slot = 2 * s_count + 1
    ring_buf: list[list[tuple[int, int, int] | None]] = [[None] * self.ring_slots for _ in range(s_count)]
    fifo_buf: list[list[tuple[int, int, int, int] | None]] = [[None] * self.fifo_slots for _ in range(s_count)]
    fifo_occ = [0] * s_count

    for t in range(self.num_ticks):
      spec = tick_specs[t]
      p = t % 2
      assert spec.has_f == bool(np.any(self.f_valid[t]))
      assert spec.has_b == bool(np.any(self.b_valid[t]))
      if p == 0:
        assert not spec.has_tail

      # B reads ring BEFORE F writes ring (verifying zero same-tick ring slot conflict)
      for s in range(s_count):
        r_b = int(self.b_ring[t, s])
        assert 0 <= r_b < self.ring_slots
        if self.b_valid[t, s]:
          c = int(self.b_chunk[t, s])
          m = int(self.b_mb[t, s])
          assert (c + s) % 2 == (t + 1) % 2
          assert 0 <= r_b < trash_slot
          key = (c, m, s)
          assert key not in b_ticks, f"Duplicate B for {key}"
          b_ticks[key] = t
          assert ring_buf[s][r_b] == key, f"Ring mismatch at t={t}, s={s}: got {ring_buf[s][r_b]}, expected {key}"
          ring_buf[s][r_b] = None
        else:
          assert r_b == trash_slot

      for s in range(s_count):
        r_f = int(self.f_ring[t, s])
        assert 0 <= r_f < self.ring_slots
        if self.f_valid[t, s]:
          c = int(self.f_chunk[t, s])
          m = int(self.f_mb[t, s])
          assert (c + s) % 2 == t % 2
          assert 0 <= r_f < trash_slot
          key = (c, m, s)
          assert key not in f_ticks, f"Duplicate F for {key}"
          f_ticks[key] = t
          assert ring_buf[s][r_f] is None, f"Ring overwrite before free at t={t}, s={s}, slot={r_f}"
          ring_buf[s][r_f] = key
        else:
          assert r_f == trash_slot

      # Weight-gradient accounting & shared FIFO simulation
      k_b = (t + 1) % 2
      if spec.is_coupled:
        assert self.schedule == "1f1b_v"
        for s in range(s_count):
          if self.b_valid[t, s]:
            key = (int(self.b_chunk[t, s]), int(self.b_mb[t, s]), s)
            w_counts[key] = w_counts.get(key, 0) + 1
      elif spec.is_fused:
        assert self.schedule == "dualpipe_v"
        assert spec.has_f and bool(np.all(self.b_valid[t]))
        assert not spec.w_pop
        assert all(occ == 0 for occ in fifo_occ), f"FIFO must be empty during fused core at t={t}: {fifo_occ}"
        for s in range(s_count):
          key = (int(self.b_chunk[t, s]), int(self.b_mb[t, s]), s)
          w_counts[key] = w_counts.get(key, 0) + 1
      elif spec.is_split:
        assert self.schedule in ("zb_v", "dualpipe_v")
        for s in range(s_count):
          w_slot = int(self.fifo_w[t, s])
          assert 0 <= w_slot < self.fifo_slots
          assert fifo_buf[s][w_slot] is None, f"FIFO overwrite of live entry at t={t}, s={s}, slot={w_slot}"
          if self.b_valid[t, s]:
            c = int(self.b_chunk[t, s])
            m = int(self.b_mb[t, s])
            fifo_buf[s][w_slot] = (c, m, s, k_b)
            fifo_occ[s] += 1
            assert fifo_occ[s] <= self.fifo_slots - 1, f"FIFO exceeded max live occupancy at t={t}, s={s}"

      if bool(np.any(self.w_valid[t])):
        assert spec.w_pop, f"w_valid[{t}] has True entries but spec.w_pop is False"
      if spec.w_pop:
        for s in range(s_count):
          if not bool(self.w_valid[t, s]):
            continue
          assert self.schedule in ("zb_v", "dualpipe_v")
          r_slot = int(self.fifo_r[t, s])
          assert 0 <= r_slot < self.fifo_slots
          entry = fifo_buf[s][r_slot]
          assert entry is not None, f"FIFO popped empty slot at t={t}, s={s}, slot={r_slot}"
          c, m, stg, pushed_k = entry
          assert stg == s
          assert int(self.w_k[t, s]) == pushed_k, (int(self.w_k[t, s]), pushed_k)
          fifo_buf[s][r_slot] = None
          fifo_occ[s] -= 1
          w_counts[(c, m, s)] = w_counts.get((c, m, s), 0) + 1

    assert all(occ == 0 for occ in fifo_occ), f"Unpopped FIFO entries at end: {fifo_occ}"
    assert all(all(slot is None for slot in stage_ring[:-1]) for stage_ring in ring_buf)
    assert len(self.phases) <= 4, f"Expected <= 4 consolidated phases, got {len(self.phases)}"

    # 4. Completeness and causal/permutation checks for every (c, m, s)
    expected_keys = {(c, m, s) for c in (0, 1) for m in range(m_count) for s in range(s_count)}
    assert set(f_ticks.keys()) == expected_keys
    assert set(b_ticks.keys()) == expected_keys
    assert set(w_counts.keys()) == expected_keys
    assert all(cnt == 1 for cnt in w_counts.values())

    for m in range(m_count):
      assert f_ticks[(0, m, 0)] == 2 * m
      assert bool(self.input_valid[m]) and int(self.input_mb[m]) == m
      for s in range(1, s_count):
        t_prev = f_ticks[(0, m, s - 1)]
        assert f_ticks[(0, m, s)] == t_prev + 1
        assert perm_maps[t_prev % 2][s - 1] == s
        tb_prev = b_ticks[(1, m, s - 1)]
        assert b_ticks[(1, m, s)] == tb_prev + 1
        assert perm_maps[tb_prev % 2][s - 1] == s
      # Apex turnaround
      tf_apex = f_ticks[(0, m, s_count - 1)]
      assert f_ticks[(1, m, s_count - 1)] == tf_apex + 1
      assert perm_maps[tf_apex % 2][s_count - 1] == s_count - 1
      tb_apex = b_ticks[(1, m, s_count - 1)]
      assert b_ticks[(0, m, s_count - 1)] == tb_apex + 1
      assert perm_maps[tb_apex % 2][s_count - 1] == s_count - 1
      for s in range(s_count - 1):
        tf_prev = f_ticks[(1, m, s + 1)]
        assert f_ticks[(1, m, s)] == tf_prev + 1
        assert perm_maps[tf_prev % 2][s + 1] == s
        tb_prev = b_ticks[(0, m, s + 1)]
        assert b_ticks[(0, m, s)] == tb_prev + 1
        assert perm_maps[tb_prev % 2][s + 1] == s
      # Stage-0 tail turnaround & dinput output
      tf_end = f_ticks[(1, m, 0)]
      assert tf_end == 2 * (m + s_count - 1) + 1
      assert perm_maps[tf_end % 2][0] == 0
      if m > 0:
        assert tick_specs[tf_end].has_tail
      assert bool(self.tail_valid[m + s_count - 1]) and int(self.tail_mb[m + s_count - 1]) == m
      assert b_ticks[(1, m, 0)] == tf_end + 1
      tb_end = b_ticks[(0, m, 0)]
      assert tb_end == 2 * (m + 2 * s_count - 1) + 1
      assert bool(self.dinput_valid[m + 2 * s_count - 1]) and int(self.dinput_mb[m + 2 * s_count - 1]) == m
      for s in range(s_count):
        for c in (0, 1):
          assert b_ticks[(c, m, s)] > f_ticks[(c, m, s)]

    assert int(np.sum(self.input_valid)) == m_count
    assert int(np.sum(self.tail_valid)) == m_count
    assert int(np.sum(self.dinput_valid)) == m_count

    # 5. Closed-form modeled cost match
    if self.schedule == "1f1b_v":
      expected_cost = (2 * m_count + 2 * s_count - 2) * (1.0 + 2.0 + 3.0)
    else:
      expected_cost = (2 * m_count + 2 * s_count - 2) * (1.0 + 2.0) + 2 * m_count * 3.0
    assert math.isclose(self.modeled_cost(1.0, 2.0, 3.0), expected_cost, rel_tol=1e-12)


@functools.lru_cache(maxsize=None)
def _build_v_schedule_cached(num_stages: int, num_microbatches: int, schedule: str) -> VSchedule:
  """Cached implementation of `build_v_schedule`."""
  s_count = _check_num_stages(num_stages)
  m_count = int(num_microbatches)
  if m_count < s_count:
    raise ValueError(f"V-shaped pipeline schedules require num_microbatches ({m_count}) >= num_stages ({s_count}).")
  if schedule not in V_SCHEDULES:
    raise ValueError(f"Unsupported V pipeline schedule {schedule!r}; expected one of {V_SCHEDULES}.")

  num_ticks = 2 * m_count + 4 * s_count - 2
  num_macros = m_count + 2 * s_count - 1
  ring_slots = 2 * s_count + 2
  trash_slot = 2 * s_count + 1
  fifo_slots = math.ceil(s_count / 2) + 1

  t_grid = np.arange(num_ticks, dtype=np.int32)[:, None]
  s_grid = np.arange(s_count, dtype=np.int32)[None, :]
  f_chunk = ((t_grid + s_grid) % 2).astype(np.int32)
  b_chunk = ((t_grid + 1 + s_grid) % 2).astype(np.int32)

  f_mb = np.zeros((num_ticks, s_count), dtype=np.int32)
  f_valid = np.zeros((num_ticks, s_count), dtype=bool)
  f_ring = np.full((num_ticks, s_count), trash_slot, dtype=np.int32)

  b_mb = np.zeros((num_ticks, s_count), dtype=np.int32)
  b_valid = np.zeros((num_ticks, s_count), dtype=bool)
  b_ring = np.full((num_ticks, s_count), trash_slot, dtype=np.int32)

  for m in range(m_count):
    for s in range(s_count):
      tf0 = 2 * m + s
      tf1 = 2 * m + 2 * s_count - 1 - s
      tb1 = 2 * m + s + 2 * s_count
      tb0 = 2 * m + 4 * s_count - 1 - s

      r0 = ring_slot(0, m, s, s_count)
      r1 = ring_slot(1, m, s, s_count)

      f_mb[tf0, s] = m
      f_valid[tf0, s] = True
      f_ring[tf0, s] = r0

      f_mb[tf1, s] = m
      f_valid[tf1, s] = True
      f_ring[tf1, s] = r1

      b_mb[tb1, s] = m
      b_valid[tb1, s] = True
      b_ring[tb1, s] = r1

      b_mb[tb0, s] = m
      b_valid[tb0, s] = True
      b_ring[tb0, s] = r0

  fifo_w = np.zeros((num_ticks, s_count), dtype=np.int32)
  fifo_r = np.zeros((num_ticks, s_count), dtype=np.int32)
  w_k = np.zeros((num_ticks, s_count), dtype=np.int32)
  w_valid = np.zeros((num_ticks, s_count), dtype=bool)

  fifo_queues: list[list[int]] = [[] for _ in range(s_count)]
  head_ptr = [0] * s_count
  tail_ptr = [0] * s_count
  tick_specs: list[TickSpec] = []

  for t in range(num_ticks):
    has_f = bool(np.any(f_valid[t]))
    has_b = bool(np.any(b_valid[t]))
    all_b = bool(np.all(b_valid[t]))
    # Macro `S - 1` (`m = 0`) runs its single warmup tail once at the exit of the pure-F
    # warmup loop; macros `S .. M + S - 2` (`m = 1 .. M - 1`) run tail inside the main loop.
    has_tail = (t % 2 == 1) and (t >= 2 * s_count + 1) and (0 <= (t - (2 * s_count - 1)) // 2 < m_count)

    b_mode = "none"
    if has_b:
      if schedule == "1f1b_v":
        b_mode = "coupled"
      elif schedule == "zb_v":
        b_mode = "split"
      else:
        # Fuse fresh-tape W across the entire `all_b` steady core (`has_f and all_b`),
        # which leaves the ramp FIFO provably empty (`[0, ..., 0]`) at core entry and
        # eliminates any post-core split-FBW drain phase.
        b_mode = "fused" if (has_f and all_b) else "split"

    k_b = (t + 1) % 2
    if b_mode == "split":
      for s in range(s_count):
        fifo_w[t, s] = tail_ptr[s] % fifo_slots
        if b_valid[t, s]:
          fifo_queues[s].append(k_b)
          tail_ptr[s] += 1

    if schedule != "1f1b_v" and min(len(q) for q in fifo_queues) >= 1:
      w_valid[t, :] = True
      for s in range(s_count):
        fifo_r[t, s] = head_ptr[s] % fifo_slots
        w_k[t, s] = fifo_queues[s].pop(0)
        head_ptr[s] += 1

    # Consolidate split-B phases so every split-B macro executes a uniform `FBW` or `BW` body
    # masked by `w_valid[t]`, keeping `len(phases) <= 4` with zero `length=1` splinter phases.
    w_pop_spec = b_mode == "split"
    tick_specs.append(TickSpec(has_f=has_f, b_mode=b_mode, w_pop=w_pop_spec, has_tail=has_tail))

  phases_list: list[Phase] = []
  for j in range(num_macros):
    comp = (tick_specs[2 * j], tick_specs[2 * j + 1])
    if phases_list and phases_list[-1].composition == comp:
      prev = phases_list[-1]
      phases_list[-1] = Phase(prev.composition, prev.start_macro, prev.length + 1)
    else:
      phases_list.append(Phase(comp, j, 1))

  macros = np.arange(num_macros, dtype=np.int32)
  input_valid = macros < m_count
  input_mb = np.where(input_valid, macros, 0).astype(np.int32)

  tail_valid = (macros >= s_count - 1) & (macros < m_count + s_count - 1)
  tail_mb = np.where(tail_valid, macros - (s_count - 1), 0).astype(np.int32)

  dinput_valid = (macros >= 2 * s_count - 1) & (macros < m_count + 2 * s_count - 1)
  dinput_mb = np.where(dinput_valid, macros - (2 * s_count - 1), 0).astype(np.int32)

  compiled = VSchedule(
      num_stages=s_count,
      num_microbatches=m_count,
      schedule=schedule,
      num_ticks=num_ticks,
      num_macros=num_macros,
      ring_slots=ring_slots,
      fifo_slots=fifo_slots,
      phases=tuple(phases_list),
      pi_0=stage_permutation(s_count, 0),
      pi_1=stage_permutation(s_count, 1),
      f_mb=_readonly(f_mb),
      f_valid=_readonly(f_valid),
      f_ring=_readonly(f_ring),
      f_chunk=_readonly(f_chunk),
      b_mb=_readonly(b_mb),
      b_valid=_readonly(b_valid),
      b_ring=_readonly(b_ring),
      b_chunk=_readonly(b_chunk),
      fifo_w=_readonly(fifo_w),
      fifo_r=_readonly(fifo_r),
      w_k=_readonly(w_k),
      w_valid=_readonly(w_valid),
      input_mb=_readonly(input_mb),
      input_valid=_readonly(input_valid),
      tail_mb=_readonly(tail_mb),
      tail_valid=_readonly(tail_valid),
      dinput_mb=_readonly(dinput_mb),
      dinput_valid=_readonly(dinput_valid),
  )
  compiled.check_invariants()
  return compiled


def build_v_schedule(num_stages: int, num_microbatches: int, schedule: str | enum.Enum) -> VSchedule:
  """Compiles and caches the static `VSchedule` for `(num_stages, num_microbatches, schedule)`."""
  return _build_v_schedule_cached(int(num_stages), int(num_microbatches), _normalize_schedule(schedule))


def modeled_cost(
    num_stages: int | VSchedule,
    num_microbatches: int | None = None,
    schedule: str | enum.Enum = "zb_v",
    t_f: float = 1.0,
    t_b: float = 1.0,
    t_w: float = 1.0,
    *,
    forwarding_delay: int = 1,
    tF: float | None = None,  # pylint: disable=invalid-name
    tB: float | None = None,  # pylint: disable=invalid-name
    tW: float | None = None,  # pylint: disable=invalid-name
) -> float:
  """Closed-form lockstep compute cost (in chunk-op units) for pipeline schedules.

  Supports `"ideal"`, `"gpipe"` (1 repeat, 2 layers/stage = 2 chunks/stage), `"circular"`
  (2 repeats, 1 chunk/stage), and V-schedules (`"1f1b_v"`, `"zb_v"`, `"dualpipe_v"`), or an
  already-built `VSchedule` instance as the first argument.
  """
  tf = float(t_f if tF is None else tF)
  tb = float(t_b if tB is None else tB)
  tw = float(t_w if tW is None else tW)
  if isinstance(num_stages, VSchedule):
    return num_stages.modeled_cost(tf, tb, tw)
  if num_microbatches is None:
    raise ValueError("num_microbatches is required when num_stages is an int.")
  s_count = _check_num_stages(num_stages)
  m_count = int(num_microbatches)
  if m_count < s_count:
    raise ValueError(f"num_microbatches ({m_count}) must be >= num_stages ({s_count}).")
  sched = _normalize_schedule(schedule)
  delay = int(forwarding_delay)
  if delay < 1:
    raise ValueError(f"forwarding_delay must be >= 1, got {forwarding_delay}.")
  if sched == "ideal":
    return float(2 * m_count * (tf + tb + tw))
  if sched == "gpipe":
    return float(2 * (m_count + delay * (s_count - 1)) * (tf + tb + tw))
  if sched in ("circular", "circ"):
    return float((2 * m_count + delay * (s_count - 1)) * (tf + tb + tw))
  if sched == "1f1b_v":
    return float((2 * m_count + 2 * s_count - 2) * (tf + tb + tw))
  if sched in ("zb_v", "dualpipe_v"):
    return float((2 * m_count + 2 * s_count - 2) * (tf + tb) + 2 * m_count * tw)
  raise ValueError(f"Unknown schedule {schedule!r}; expected one of (ideal, gpipe, circular, 1f1b_v, zb_v, dualpipe_v).")


__all__ = [
    "B_MODES",
    "Phase",
    "TickSpec",
    "VSchedule",
    "V_SCHEDULES",
    "build_v_schedule",
    "circular_to_v_storage_index",
    "modeled_cost",
    "ring_slot",
    "stage_permutation",
    "uses_v_schedule",
    "v_layer_storage_index",
    "v_storage_layer_index",
    "v_to_circular_storage_index",
]
