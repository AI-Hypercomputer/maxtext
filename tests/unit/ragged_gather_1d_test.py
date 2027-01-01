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

"""Unit tests for SparseCore VMEM-staged 1D gather (`ragged_gather_1d`)."""

import functools
import math
import re
import types
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import jax
from jax import lax
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
from jax.sharding import Mesh
from jax.sharding import PartitionSpec as P
from maxtext.kernels.ragged import ragged_gather
from maxtext.kernels.ragged.ragged_gather import _as_scalar_i32
from maxtext.kernels.ragged.ragged_gather import _gather_1d_fallback
from maxtext.kernels.ragged.ragged_gather import _merge_manual_axis_type
from maxtext.kernels.ragged.ragged_gather import ragged_gather_1d
from maxtext.layers.moe import _window_token_scale
import numpy as np
import pytest

# Edge bit patterns placed at slot 0..k-1 (+1.5 at slot 0 catches zero-masked gather bugs).
# bf16: +1.5, -0.0, +/-min normal, +0.0, +/-1.0, +/-max finite, +/-inf, +qNaN.
_BF16_EDGE_U16 = np.array(
    [0x3FC0, 0x8000, 0x0080, 0x8080, 0x0000, 0x3F80, 0xBF80, 0x7F7F, 0xFF7F, 0x7F80, 0xFF80, 0x7FC0], dtype=np.uint16
)
# f32: +1.5, -0.0, +/-min subnormal, max +subnormal, min +normal, +0.0, +/-1.0, max finite, +/-inf, qNaN payload.
_F32_EDGE_U32 = np.array(
    [0x3FC00000, 0x80000000, 0x00000001, 0x80000001, 0x007FFFFF, 0x00800000, 0x00000000]
    + [0x3F800000, 0xBF800000, 0x7F7FFFFF, 0x7F800000, 0xFF800000, 0x7FC01234],
    dtype=np.uint32,
)
_DTYPES = (jnp.bfloat16, jnp.float32)
_VALID_RANGE_CASES = (
    [(None, None, 0.0), (10, 5000, -1.5)]
    + [(0, ve, 0.0) for ve in (0, 1, 15, 16, 17, 1023, 1024, 1025, 2055)]
    + [(1023, 2049, 1.0), (1024, 2048, 1.0), (1025, 1025, 1.0), (1500, 500, 1.0)]
    + [(-10, 17, 1.0), (-20, -5, 1.0), (3000, 4000, 1.0)]
)
_UNALIGNED_SHAPES = [(0, 0), (0, 17), (1, 0), (1, 1), (1, 17), (2, 16), (3, 16), (3, 32), (4, 16)]
_UNALIGNED_SHAPES += [(17, 127), (33, 128), (1023, 256), (32768, 1025), (333, 2048)]
_JIT_WINDOW_TOKEN_SCALE = jax.jit(
    _window_token_scale, static_argnames=("cap", "use_single_sparsecore", "enforce_fallback")
)


def _has_sparsecore() -> bool:
  return pltpu.is_tpu_device() and pltpu.get_tpu_info().sparse_core is not None


def _bit_view(arr: jax.Array | np.ndarray) -> np.ndarray:
  np_arr = np.asarray(arr)
  if np_arr.dtype in (jnp.bfloat16, np.float16) or str(np_arr.dtype) == "bfloat16":
    return np_arr.view(np.uint16)
  return np_arr.view(np.uint32) if np_arr.dtype == np.float32 else np_arr


def _make_table(dtype, n: int, seed: int = 0) -> jax.Array:
  """Generates a bf16 (no subnormals) or f32 1D table seeded with IEEE-754 edge bit patterns."""
  vals = np.random.default_rng(seed).normal(0.0, 2.0, size=n).astype(np.float32)
  if dtype == jnp.bfloat16:
    u16 = (vals.view(np.uint32) >> 16).astype(np.uint16)
    u16[((u16 & 0x7F80) == 0) & ((u16 & 0x007F) != 0)] = 0x3F80
    u16[: min(n, len(_BF16_EDGE_U16))] = _BF16_EDGE_U16[: min(n, len(_BF16_EDGE_U16))]
    return jnp.asarray(u16.view(jnp.bfloat16))
  u32 = vals.view(np.uint32).copy()
  u32[: min(n, len(_F32_EDGE_U32))] = _F32_EDGE_U32[: min(n, len(_F32_EDGE_U32))]
  return jnp.asarray(u32.view(np.float32))


def _assert_bit_equal(actual: jax.Array | np.ndarray, expected: jax.Array | np.ndarray):
  assert actual.shape == expected.shape, f"shape mismatch: {actual.shape} vs {expected.shape}"
  assert actual.dtype == expected.dtype, f"dtype mismatch: {actual.dtype} vs {expected.dtype}"
  np.testing.assert_array_equal(_bit_view(actual), _bit_view(expected))


def _assert_no_tc_gather(hlo_text: str):
  gather_lines = [line for line in hlo_text.splitlines() if re.search(r"=\s*[^\n]*\bgather\(", line)]
  assert not gather_lines, "Unexpected TC gather op(s) in compiled HLO:\n" + "\n".join(gather_lines[:5])


@functools.lru_cache(maxsize=None)
def _cached_jit_gather(cap: int, fill_value: float, fill_neg: bool, single_sc: bool):
  """Returns a cached JIT-compiled `ragged_gather_1d` wrapper keyed by static options."""
  del fill_neg
  return jax.jit(functools.partial(ragged_gather_1d, cap=cap, fill_value=fill_value, use_single_sparsecore=single_sc))


def _jit_gather(cap: int, *, fill: float = 0.0, single: bool = False):
  # Include the sign bit in the cache key because Python treats 0.0 == -0.0.
  return _cached_jit_gather(cap, fill, math.copysign(1.0, fill) < 0, single)


def _assert_matches_fallback(table, idx, cap: int, vs=None, ve=None, so=None, fill: float = 0.0, single: bool = False):
  out = _jit_gather(cap, fill=fill, single=single)(table, idx, valid_start=vs, valid_end=ve, src_offset=so)
  ref = _gather_1d_fallback(table, idx, cap, vs, ve, so, fill)
  _assert_bit_equal(out, ref)
  return ref


def _assert_fallback_matches_ref(t, i, cap: int, expected, vs=None, ve=None, so=None, fill: float = 0.0):
  """Checks both `_gather_1d_fallback` and `enforce_fallback=True` match `expected` bit-for-bit."""
  _assert_bit_equal(_gather_1d_fallback(t, i, cap, vs, ve, so, fill), expected)
  out = ragged_gather_1d(t, i, cap, valid_start=vs, valid_end=ve, src_offset=so, fill_value=fill, enforce_fallback=True)
  _assert_bit_equal(out, expected)


def _numpy_gather_1d_ref(table: jax.Array, raw_indices: np.ndarray, cap: int, vs=None, ve=None, so=None, fill=0.0):
  """Independent NumPy int64 reference for `ragged_gather_1d`."""
  table_np = np.asarray(table)
  if cap == 0:
    return np.empty((0,), dtype=table_np.dtype)
  fill_arr = np.asarray(fill, dtype=table_np.dtype)
  num_tokens = table_np.shape[0]
  if num_tokens == 0:
    return np.broadcast_to(fill_arr, (cap,))
  ids_i64 = np.asarray(raw_indices, dtype=np.int64)
  if so is not None:
    clamped = max(0, min(so, ids_i64.shape[0]))
    ids_i64 = np.pad(ids_i64, (0, cap), constant_values=0)[clamped : clamped + cap]
  gathered = table_np[np.clip(ids_i64, 0, num_tokens - 1)]
  if vs is None and ve is None:
    return gathered
  iota = np.arange(cap, dtype=np.int64)
  return np.where((iota >= (0 if vs is None else vs)) & (iota < (cap if ve is None else ve)), gathered, fill_arr)


def _run_tpu_production_cases(test_case, cases):
  """Runs `shard_map` parity and HLO checks for TPU production shape cases."""
  devices = jax.devices()
  mesh = Mesh(np.array(devices), ("ep",))
  rng = np.random.default_rng(101)
  for label, dtype, num_tokens, total_slots, cap, src_off, vs, ve, fill_val in cases:
    table = _make_table(dtype, num_tokens, seed=11)
    perm = np.argsort(rng.integers(0, 256, size=total_slots, dtype=np.int32), kind="stable").astype(np.int32)
    ids = jnp.asarray(perm // (total_slots // num_tokens), dtype=jnp.int32)
    vs_a, ve_a, dummy_off = jnp.int32(vs), jnp.int32(ve), jnp.int32(0 if src_off is None else src_off)

    def _sharded_fn(t, idx, s, e, off, _cap=cap, _src_off=src_off, _fill=fill_val):
      shard = lax.axis_index("ep")
      if _src_off is None:
        return ragged_gather_1d(t, idx, _cap, valid_start=s + shard, valid_end=e + shard, fill_value=_fill)
      return ragged_gather_1d(t, idx, _cap, valid_start=s, valid_end=e, src_offset=off + shard, fill_value=_fill)

    smap = jax.shard_map(_sharded_fn, mesh=mesh, in_specs=(P(), P(), P(), P(), P()), out_specs=P("ep"), check_vma=True)
    compiled = jax.jit(smap).lower(table, ids, vs_a, ve_a, dummy_off).compile()
    hlo_text = compiled.as_text()
    assert hlo_text is not None
    test_case.assertIn("sc_ragged_gather_1d", hlo_text, msg=f"{label}: missing SC custom call in HLO")
    test_case.assertIn("tpu_custom_call", hlo_text, msg=f"{label}: missing tpu_custom_call in HLO")
    _assert_no_tc_gather(hlo_text)

    got_all = np.asarray(compiled(table, ids, vs_a, ve_a, dummy_off)).reshape(len(devices), cap)
    for s in range(len(devices)):
      args = (jnp.int32(vs + s), jnp.int32(ve + s), None) if src_off is None else (vs_a, ve_a, jnp.int32(src_off + s))
      _assert_bit_equal(got_all[s], _gather_1d_fallback(table, ids, cap, *args, fill_val))


class RaggedGather1dCpuTest(parameterized.TestCase):
  """Fast CPU validation, fallback, and index-normalization tests for `ragged_gather_1d`."""

  def test_invalid_inputs_raise(self):
    t1d, idx1d = jnp.ones((8,), jnp.bfloat16), jnp.arange(8, dtype=jnp.int32)
    bad = [("non-negative", (t1d, idx1d, -1)), ("1D table", (jnp.ones((4, 2), jnp.bfloat16), idx1d, 8))]
    for pat, args in bad + [("1D indices", (t1d, jnp.zeros((2, 4), jnp.int32), 8)), ("indices.shape", (t1d, idx1d, 4))]:
      with self.assertRaisesRegex(ValueError, pat):
        ragged_gather_1d(*args, src_offset=None)

  @parameterized.parameters(jnp.float16, jnp.int32)
  def test_unsupported_dtype_falls_back(self, dtype):
    table = jnp.arange(64, dtype=dtype)
    indices = jnp.asarray([0, 63, -5, 100, 17, 1, 2, 3], dtype=jnp.int32)
    expected = _numpy_gather_1d_ref(table, np.asarray(indices), 8, ve=6, fill=2.0)
    _assert_bit_equal(_jit_gather(8, fill=2.0)(table, indices, valid_end=jnp.int32(6)), expected)
    _assert_bit_equal(_gather_1d_fallback(table, indices, 8, None, jnp.int32(6), None, 2.0), expected)

  def test_fallback_and_window_token_scale_cpu(self):
    num_tokens, total_slots, cap = 37, 96, 32
    ids_np = np.random.default_rng(5).integers(-5, num_tokens + 7, size=total_slots, dtype=np.int32)
    ids = jnp.asarray(ids_np)
    so, vs, ve = jnp.int32(19), jnp.int32(3), jnp.int32(25)
    for dtype in _DTYPES:
      table = _make_table(dtype, num_tokens, seed=5)
      np_dtype = np.asarray(table).dtype
      ref_win = _numpy_gather_1d_ref(table, ids_np, cap, vs=3, ve=25, so=19, fill=-1.5)
      _assert_fallback_matches_ref(table, ids, cap, ref_win, vs=vs, ve=ve, so=so, fill=-1.5)
      _assert_fallback_matches_ref(table, ids[:cap], cap, _numpy_gather_1d_ref(table, ids_np[:cap], cap))
      w_win = _window_token_scale(table, ids, ve, cap, start=so, enforce_fallback=True)
      _assert_bit_equal(w_win, _numpy_gather_1d_ref(table, ids_np, cap, vs=0, ve=25, so=19))
      w_nowin = _window_token_scale(table, ids[:cap], ve, cap, start=None, enforce_fallback=True)
      _assert_bit_equal(w_nowin, _numpy_gather_1d_ref(table, ids_np[:cap], cap, vs=0, ve=25))
      _assert_fallback_matches_ref(table, jnp.empty((0,), dtype=jnp.int32), 0, np.empty((0,), dtype=np_dtype))
      empty_t = jnp.empty((0,), dtype=dtype)
      _assert_fallback_matches_ref(empty_t, ids[:8], 8, np.full((8,), 1.25, dtype=np_dtype), fill=1.25)

  def test_narrow_and_wide_int_indices_no_wraparound(self):
    cases = [(np.uint8, 257, [0, 1, 127, 255]), (np.uint16, 65537, [0, 1, 1000, 65535])]
    cases += [(np.int16, 65536, [-5, 0, 1, 32767]), (np.int16, 131072, [-5, 0, 1, 32767])]
    cases += [(np.uint32, 33, [0, 1, 32, 33, 2**31 + 5, 2**32 - 1])]
    for np_dtype, num_tokens, raw_vals in cases:
      table = jnp.arange(num_tokens, dtype=jnp.float32) + jnp.float32(1.5)
      raw_np = np.array(raw_vals, dtype=np_dtype)
      raw_arr, cap = jnp.asarray(raw_np), raw_np.shape[0]
      _assert_fallback_matches_ref(table, raw_arr, cap, _numpy_gather_1d_ref(table, raw_np, cap))
      ref_win = _numpy_gather_1d_ref(table, raw_np, cap, vs=0, ve=3, so=1, fill=-9.0)
      vs0, ve3, so1 = jnp.int32(0), jnp.int32(3), jnp.int32(1)
      _assert_fallback_matches_ref(table, raw_arr, cap, ref_win, vs=vs0, ve=ve3, so=so1, fill=-9.0)

  def test_as_scalar_i32_and_bounds_no_wraparound(self):
    u32, i32 = jnp.uint32, jnp.int32
    for val, upper, want in (
        [(u32(2**31 + 5), 10, 10), (u32(2**32 - 1), 10, 10), (2**40, 10, 10), (-(2**40), 10, 0)]
        + [(np.int64(2**40), 10, 10), (jnp.int16(-5), 131072, 0), (jnp.uint16(65535), 131072, 65535)]
        + [(jnp.array([7], i32), 10, 7)]
    ):
      got = _as_scalar_i32(val, upper)
      self.assertEqual((got.shape, got.dtype, int(got)), ((), i32, want))
    with self.assertRaisesRegex(ValueError, "scalar or size-1"):
      _as_scalar_i32(jnp.array([1, 2], i32), 10)
    t, ids = jnp.arange(8, dtype=jnp.float32) + jnp.float32(1.0), jnp.arange(6, dtype=i32)
    vs, ve, so = jnp.int16(-5), u32(2**31 + 5), u32(2**32 - 1)
    out = ragged_gather_1d(t, ids, 4, valid_start=vs, valid_end=ve, src_offset=so, fill_value=-1.0)
    _assert_bit_equal(out, np.full((4,), 1.0, dtype=np.float32))

  def test_merge_manual_axis_type(self):
    ns, mat_cls = types.SimpleNamespace, jax.sharding.ManualAxisType
    a, b, c = jnp.zeros(()), jnp.zeros(()), jnp.zeros(())
    mats = {id(a): ns(varying=frozenset({"ep"})), id(b): mat_cls(varying=frozenset({"fsdp"})), id(c): None}
    with mock.patch.object(jax, "typeof", side_effect=lambda x: ns(manual_axis_type=mats[id(x)])):
      self.assertIsNone(_merge_manual_axis_type(None, c))
      self.assertEqual(_merge_manual_axis_type(a, b), mat_cls(varying=frozenset({"ep", "fsdp"})))
      ep = frozenset({"ep"})
      for bad_mat, pat in ((mat_cls(unreduced=ep), "unreduced"), (mat_cls(reduced=ep), "reduced")):
        mats[id(c)] = bad_mat
        with self.assertRaisesRegex(NotImplementedError, pat):
          _merge_manual_axis_type(c)

  def test_int32_overflow_guards(self):
    ns, sds, part, i32 = types.SimpleNamespace, jax.ShapeDtypeStruct, functools.partial, jnp.int32
    table = sds((16,), jnp.bfloat16)
    sc = ns(num_cores=2, num_subcores=16, num_lanes=16, vmem_capacity_bytes=512 * 1024, dma_granule_size_bytes=32)
    with (
        mock.patch.object(pltpu, "is_tpu_device", return_value=True),
        mock.patch.object(pltpu, "get_tpu_info", return_value=ns(sparse_core=sc)),
        mock.patch.object(ragged_gather.pl, "kernel", side_effect=AssertionError("unexpected kernel")),
    ):
      for cap, so in (((1 << 31) - 10, None), (1 << 30, sds((), i32))):
        out = jax.eval_shape(part(ragged_gather_1d, cap=cap), table, sds((cap,), i32), src_offset=so)
        self.assertEqual((out.shape, out.dtype), ((cap,), jnp.bfloat16))
    with self.assertRaisesRegex(ValueError, "int32"):
      jax.eval_shape(part(ragged_gather_1d, cap=1 << 31), table, sds((1 << 31,), i32))


@pytest.mark.tpu_only
class RaggedGather1dTpuTest(parameterized.TestCase):
  """TPU SparseCore parity, edge-case, autodiff, sharding, and HLO tests for `ragged_gather_1d`."""

  @parameterized.named_parameters(
      ("bf16_fill0", jnp.bfloat16, 0.0),
      ("bf16_fill1", jnp.bfloat16, 1.0),
      ("bf16_fill_neg", jnp.bfloat16, -2.5),
      ("bf16_fill_neg0", jnp.bfloat16, -0.0),
      ("bf16_fill_inf", jnp.bfloat16, float("inf")),
      ("f32_fill0", jnp.float32, 0.0),
      ("f32_fill1", jnp.float32, 1.0),
      ("f32_fill_neg", jnp.float32, -3.25),
      ("f32_fill_neg0", jnp.float32, -0.0),
      ("f32_fill_ninf", jnp.float32, float("-inf")),
  )
  def test_parity_dtypes_and_special_values(self, dtype, fill_value: float):
    n, cap = 137, 2055
    table = _make_table(dtype, n, seed=3)
    indices = jnp.asarray(np.random.default_rng(42).integers(0, n, size=cap, dtype=np.int32))
    # Sample every special value at table[:13] across even and odd slots.
    indices = indices.at[:13].set(jnp.arange(13, dtype=jnp.int32))
    vs, ve = jnp.int32(0), jnp.int32(1027)
    ref = _assert_matches_fallback(table, indices, cap, vs=vs, ve=ve, fill=fill_value)
    out_fb = ragged_gather_1d(
        table, indices, cap, valid_start=vs, valid_end=ve, fill_value=fill_value, enforce_fallback=True
    )
    _assert_bit_equal(out_fb, ref)

  def test_bf16_subnormal_ftz_behavior(self):
    # Documented TPU f32->bf16 caveat: subnormal bf16 flushes to +/-0.0 on TPU SparseCore path.
    subnormals_u16 = np.array([0x0001, 0x007F, 0x8001, 0x807F, 0x0080, 0x8080], dtype=np.uint16)
    table = jnp.asarray(subnormals_u16.view(jnp.bfloat16))
    out_u16 = _bit_view(_jit_gather(6)(table, jnp.arange(6, dtype=jnp.int32)))
    self.assertEqual(int(out_u16[4]), 0x0080)
    self.assertEqual(int(out_u16[5]), 0x8080)
    for i in range(4):
      self.assertIn(int(out_u16[i]), {int(subnormals_u16[i]), 0x0000, 0x8000})

  @parameterized.parameters(
      (200, 64, (0, 1, 15, 16, 17, 136, 199, 200, 250, -1, -100)),
      (7, 64, (0, 3, 7)),
      (0, 32, (0, 5)),
      (2048, 1024, (1023, 1024, 1025)),
      (2500, 1025, (1999,)),
  )
  def test_src_offset_window_edge_cases(self, total_slots: int, cap: int, offsets: tuple[int, ...]):
    num_tokens = 97
    for dtype in _DTYPES:
      table = _make_table(dtype, num_tokens, seed=7)
      for src_offset in offsets:
        rng = np.random.default_rng(total_slots * 13 + cap + abs(src_offset))
        indices = jnp.asarray(rng.integers(0, num_tokens, size=total_slots, dtype=np.int32))
        so = jnp.int32(src_offset)
        for v_end_val in (cap, max(0, cap // 2), 0):
          _assert_matches_fallback(table, indices, cap, ve=jnp.int32(v_end_val), so=so, fill=1.0)

  @parameterized.parameters(*_VALID_RANGE_CASES)
  def test_valid_range_boundaries(self, v_start, v_end, fill_value: float):
    cap, num_tokens = 2055, 65
    indices = jnp.asarray(np.random.default_rng(19).integers(0, num_tokens, size=cap, dtype=np.int32))
    vs = None if v_start is None else jnp.int32(v_start)
    ve = None if v_end is None else jnp.int32(v_end)
    for dtype in _DTYPES:
      _assert_matches_fallback(_make_table(dtype, num_tokens, seed=21), indices, cap, vs=vs, ve=ve, fill=fill_value)

  @parameterized.parameters(*_UNALIGNED_SHAPES)
  def test_unaligned_table_and_cap_shapes(self, num_tokens: int, cap: int):
    rng = np.random.default_rng(num_tokens + cap + 5)
    for dtype in _DTYPES:
      table = _make_table(dtype, num_tokens, seed=9)
      indices = jnp.asarray(rng.integers(0, max(1, num_tokens), size=cap, dtype=np.int32))
      _assert_matches_fallback(table, indices, cap, fill=0.5)

  def test_oob_negative_and_non_int32_indices(self):
    num_tokens = 33
    table_bf16 = _make_table(jnp.bfloat16, num_tokens, seed=11)
    oob = np.array([-100, -1, 0, 1, 16, 32, 33, 34, num_tokens + 777, -999999], dtype=np.int32)
    ids = jnp.asarray(np.tile(oob, 13))
    for table in (table_bf16, _make_table(jnp.float32, num_tokens, seed=11)):
      _assert_matches_fallback(table, ids, ids.shape[0])

    # int16 / uint16 / uint32 indices (including unsigned overflow > int32 max).
    for idx_dtype in (jnp.int16, jnp.uint16, jnp.uint32):
      vals = [0, 1, 32, 33, 2**31 + 5, 2**32 - 1] if idx_dtype == jnp.uint32 else [0, 1, 15, 32, 33, 500]
      raw_arr = jnp.asarray(vals, dtype=idx_dtype)
      _assert_matches_fallback(table_bf16, raw_arr, raw_arr.shape[0])

    # SparseCore-path narrow-int wraparound regression checks (128 KiB packed bf16 fits v6e 256 KiB VMEM).
    narrow_cases = ((np.uint8, 257, [0, 1, 127, 255]), (np.uint16, 65537, [0, 1, 1000, 65535])) + (
        (np.int16, 65536, [-5, 0, 1, 32767]),
    )
    for np_dtype, n_tok, raw_vals in narrow_cases:
      table = _make_table(jnp.bfloat16, n_tok, seed=17)
      raw_np = np.array(raw_vals, dtype=np_dtype)
      raw_arr = jnp.asarray(raw_np)
      compiled = _jit_gather(raw_np.shape[0]).lower(table, raw_arr).compile()
      if _has_sparsecore():
        hlo = compiled.as_text()
        assert hlo is not None
        self.assertIn("sc_ragged_gather_1d", hlo, msg=f"dtype={np_dtype}, N={n_tok}: missing SC custom call")
      _assert_bit_equal(compiled(table, raw_arr), _numpy_gather_1d_ref(table, raw_np, raw_np.shape[0]))

  def test_single_sparsecore_and_eager_call(self):
    table = _make_table(jnp.bfloat16, 128, seed=13)
    indices = jnp.asarray(np.random.default_rng(14).integers(0, 128, size=4096, dtype=np.int32))
    vs, ve, so = jnp.int32(0), jnp.int32(1500), jnp.int32(37)
    for single_sc in (False, True):
      ref = _assert_matches_fallback(table, indices, 2048, vs=vs, ve=ve, so=so, single=single_sc)
      out_eager = ragged_gather_1d(
          table, indices, 2048, valid_start=vs, valid_end=ve, src_offset=so, use_single_sparsecore=single_sc
      )
      _assert_bit_equal(out_eager, ref)

  def test_oversized_table_falls_back_without_oom(self):
    # Size tables at 100% of SparseCore VMEM (> 85% budget) so fallback triggers on any TPU generation.
    sc_info = pltpu.get_tpu_info().sparse_core if pltpu.is_tpu_device() else None
    vmem_bytes = sc_info.vmem_capacity_bytes if sc_info is not None else 512 * 1024
    cap = 2048
    rng = np.random.default_rng(31)
    n_f32, n_bf16 = vmem_bytes // 4, vmem_bytes // 2
    for dtype, n, ve, fill, seed in (
        (jnp.float32, n_f32, jnp.int32(1500), 1.0, 31),
        (jnp.bfloat16, n_bf16, None, 0.0, 32),
    ):
      table = _make_table(dtype, n, seed=seed)
      indices = jnp.asarray(rng.integers(0, n, size=cap, dtype=np.int32))
      compiled = _jit_gather(cap, fill=fill).lower(table, indices, valid_end=ve).compile()
      hlo = compiled.as_text()
      assert hlo is not None
      self.assertNotIn("sc_ragged_gather_1d", hlo)
      _assert_bit_equal(
          compiled(table, indices, valid_end=ve), _gather_1d_fallback(table, indices, cap, None, ve, None, fill)
      )

  def test_jit_remat_and_grad_return_zero_grad(self):
    num_tokens, cap = 64, 128
    indices = jnp.arange(256, dtype=jnp.int32) % num_tokens
    vs, ve, so = jnp.int32(4), jnp.int32(99), jnp.int32(7)

    def _loss_fn(t, x):
      def _inner(t_in, x_in):
        s = ragged_gather_1d(t_in, indices, cap, valid_start=vs, valid_end=ve, src_offset=so)
        return x_in * s.astype(jnp.float32)

      return jnp.sum(jax.checkpoint(_inner)(t, x))

    grad_fn = jax.jit(jax.grad(_loss_fn, argnums=(0, 1)))
    x = jnp.ones((cap,), dtype=jnp.float32)
    for dtype in _DTYPES:
      table = jnp.linspace(0.5, 2.5, num_tokens, dtype=dtype)
      g_table, g_x = grad_fn(table, x)
      np.testing.assert_array_equal(np.asarray(g_table), np.zeros_like(np.asarray(table)))
      ref_s = _gather_1d_fallback(table, indices, cap, vs, ve, so, 0.0)
      np.testing.assert_allclose(np.asarray(g_x), np.asarray(ref_s.astype(jnp.float32)), rtol=0, atol=0)

  @parameterized.parameters(False, True)
  def test_shard_map_with_varying_bounds(self, check_vma: bool):
    devices = jax.devices()
    mesh, ep_size = Mesh(np.array(devices), ("ep",)), len(devices)
    num_tokens, total_slots, cap = 128, 4096, 2048
    rng = np.random.default_rng(77)
    table = _make_table(jnp.bfloat16, num_tokens, seed=77)
    indices = jnp.asarray(rng.integers(0, num_tokens, size=total_slots, dtype=np.int32))
    chunk = total_slots // ep_size

    def _body_windowed(t, idx):
      shard = lax.axis_index("ep")
      start = (shard * jnp.int32(chunk) + jnp.int32(3)).astype(jnp.int32)
      count = jnp.int32(517) + shard * jnp.int32(19)
      return ragged_gather_1d(t, idx, cap, valid_start=jnp.int32(0), valid_end=count, src_offset=start)

    smap_win = jax.shard_map(_body_windowed, mesh=mesh, in_specs=(P(), P()), out_specs=P("ep"), check_vma=check_vma)
    out = np.asarray(jax.jit(smap_win)(table, indices)).reshape(ep_size, cap)
    for s in range(ep_size):
      ref = _gather_1d_fallback(table, indices, cap, jnp.int32(0), jnp.int32(517 + s * 19), jnp.int32(s * chunk + 3), 0.0)
      _assert_bit_equal(out[s], ref)

    # Also check when `table` is sharded over `ep` and `indices` are replicated.
    table_sharded = _make_table(jnp.float32, num_tokens * ep_size, seed=78)
    ids_small = jnp.asarray(rng.integers(0, num_tokens, size=cap, dtype=np.int32))
    smap_sh = jax.shard_map(
        functools.partial(ragged_gather_1d, cap=cap),
        mesh=mesh,
        in_specs=(P("ep"), P()),
        out_specs=P("ep"),
        check_vma=check_vma,
    )
    out_s = np.asarray(jax.jit(smap_sh)(table_sharded, ids_small)).reshape(ep_size, cap)
    for s in range(ep_size):
      shard_t = table_sharded[s * num_tokens : (s + 1) * num_tokens]
      _assert_bit_equal(out_s[s], _gather_1d_fallback(shard_t, ids_small, cap, None, None, None, 0.0))

  def test_window_token_scale_wrapper(self):
    num_tokens, total_slots, cap = 137, 3000, 1500
    ids_full = jnp.asarray(np.random.default_rng(55).integers(-3, num_tokens + 5, size=total_slots, dtype=np.int32))
    start, count = jnp.int32(1003), jnp.int32(777)
    ids_win = lax.dynamic_slice_in_dim(jnp.pad(ids_full, (0, cap)), start, cap, axis=0)
    for dtype in _DTYPES:
      scale = _make_table(dtype, num_tokens, seed=55)
      valid = jnp.arange(cap, dtype=jnp.int32) < count
      safe_ids = jnp.where(valid, jnp.clip(ids_win, 0, num_tokens - 1), 0)
      expected = jnp.where(valid, scale[safe_ids], jnp.zeros((), dtype))
      for single in (False, True):
        for fb in (False, True):
          kw = {"use_single_sparsecore": single, "enforce_fallback": fb}
          _assert_bit_equal(_JIT_WINDOW_TOKEN_SCALE(scale, ids_full, count, cap, start=start, **kw), expected)
          _assert_bit_equal(_JIT_WINDOW_TOKEN_SCALE(scale, ids_win, count, cap, start=None, **kw), expected)

  def test_tpu_production_shapes_parity_and_hlo(self):
    if not _has_sparsecore():
      self.skipTest("Requires TPU with SparseCore.")
    _run_tpu_production_cases(
        self,
        (
            ("2.4T_rbf3_bf16", jnp.bfloat16, 32768, 327680, 122880, 50003, 0, 40960, 0.0),
            ("2.4T_rbf3_f32", jnp.float32, 32768, 327680, 122880, 50003, 0, 40960, 0.0),
        ),
    )


@pytest.mark.tpu_only
@pytest.mark.tpu7x_only
class RaggedGather1dTpu7xTest(parameterized.TestCase):
  """TPU7x production shape tests requiring >= 512 KiB SparseCore VMEM."""

  def test_tpu7x_production_shapes_parity_and_hlo(self):
    if not _has_sparsecore():
      self.skipTest("Requires TPU with SparseCore.")
    sc_info = pltpu.get_tpu_info().sparse_core
    assert sc_info is not None
    if sc_info.vmem_capacity_bytes < 512 * 1024:
      self.skipTest(f"Requires >= 512 KiB SparseCore VMEM, got {sc_info.vmem_capacity_bytes} bytes.")
    _run_tpu_production_cases(
        self,
        (
            ("35B_rbf3_bf16", jnp.bfloat16, 131072, 1048576, 393216, 200003, 0, 131072, 0.0),
            ("35B_dropless_bf16", jnp.bfloat16, 131072, 1048576, 1048576, None, 200000, 331072, 1.0),
        ),
    )


if __name__ == "__main__":
  absltest.main()
