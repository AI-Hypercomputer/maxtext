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

"""Tests for primitive weight ops, extensions, validation, and execution."""

import unittest

from absl.testing import absltest
import jax.numpy as jnp
import ml_dtypes
import numpy as np

from maxtext.layers.quantizations import quantize_weight_per_channel
from maxtext.weights import errors
from maxtext.weights import ops


class OpsSchemaAndParityTest(unittest.TestCase):

  def test_wire_schema_constants_are_pinned(self):
    # The wire schema is a cross-repo contract, so any change to it must be made here deliberately.
    self.assertEqual(ops.SCHEMA_VERSION, "weight_mapping")
    self.assertEqual(ops.TMP_KEY_PREFIX, "__tmp__:")
    self.assertEqual(ops.RULE_KEYS, {"source_keys", "target_keys", "ops", "sharding"})
    self.assertEqual(
        {name: set(kwargs) for name, kwargs in ops.VALID_OP_SIGNATURES},
        {
            "stack": {"axis"},
            "unstack": {"axis"},
            "reshape": {"src_shape", "dst_shape"},
            "transpose": {"axes"},
            "scale": {"factor"},
            "concat": {"axis", "sizes"},
            "split": {"axis", "sizes"},
            "pad": {"axis", "sizes"},
            "unpad": {"axis", "sizes"},
            "cast": {"src_dtype", "dst_dtype"},
            "repeat": {"axis", "times"},
            "unrepeat": {"axis", "times"},
        },
    )
    self.assertEqual(ops.FLOATING_DTYPES, {"float32", "bfloat16", "float16", "float8_e4m3fn", "float8_e5m2"})
    self.assertEqual(ops.SUPPORTED_DTYPES, ops.FLOATING_DTYPES | {"int32", "int8", "uint8"})

  def test_all_twelve_protocol_ops_produce_expected_tuples_on_numpy_and_jax(self):
    rng = np.random.default_rng(7)
    x = rng.standard_normal((2, 4, 6)).astype(np.float32)
    x_bf16 = x.astype(ml_dtypes.bfloat16)
    padded = np.zeros((2, 7, 6), dtype=np.float32)
    padded[:, 1:5] = x
    # (op, inputs, expected outputs): `unstack` takes one tensor, `stack` collapses the whole tuple,
    # `split` flat-maps over its inputs, and `concat` consumes them in groups of len(sizes).
    cases = [
        ({"unstack": {"axis": 0}}, (x,), (x[0], x[1])),
        ({"stack": {"axis": 1}}, (x[0], x[1]), (np.moveaxis(x, 0, 1),)),
        ({"reshape": {"src_shape": [2, 4, 6], "dst_shape": [8, 6]}}, (x,), (x.reshape(8, 6),)),
        ({"transpose": {"axes": [2, 0, 1]}}, (x,), (np.moveaxis(x, 2, 0),)),
        ({"scale": {"factor": 0.25}}, (x_bf16,), ((x_bf16.astype(np.float32) / 4).astype(ml_dtypes.bfloat16),)),
        (
            {"split": {"axis": 2, "sizes": [2, 4]}},
            (x, x + 1.0),
            (x[:, :, :2], x[:, :, 2:], (x + 1.0)[:, :, :2], (x + 1.0)[:, :, 2:]),
        ),
        ({"concat": {"axis": 2, "sizes": [2, 4]}}, (x[:, :, :2], x[:, :, 2:], x[:, :, :2], x[:, :, 2:]), (x, x)),
        ({"pad": {"axis": 1, "sizes": [1, 2]}}, (x,), (padded,)),
        ({"unpad": {"axis": 1, "sizes": [1, 1]}}, (x,), (x[:, 1:3],)),
        ({"cast": {"src_dtype": "float32", "dst_dtype": "bfloat16"}}, (x,), (x_bf16,)),
        ({"cast": {"src_dtype": "bfloat16", "dst_dtype": "float32"}}, (x_bf16,), (x_bf16.astype(np.float32),)),
        ({"repeat": {"axis": 1, "times": 3}}, (x,), (x[:, [0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3]],)),
        ({"unrepeat": {"axis": 1, "times": 2}}, (x[:, [0, 0, 1, 1, 2, 2, 3, 3]],), (x,)),
    ]
    self.assertEqual({next(iter(op)) for op, _, _ in cases}, {name for name, _ in ops.VALID_OP_SIGNATURES})
    for op, xs, expected in cases:
      op_name = next(iter(op))
      got_np = ops.execute([op], np, xs)
      got_jax = ops.execute([op], jnp, tuple(jnp.asarray(a) for a in xs))
      self.assertEqual(len(got_np), len(expected), op_name)
      self.assertEqual(len(got_jax), len(expected), op_name)
      for g_np, g_jax, want in zip(got_np, got_jax, expected):
        self.assertEqual(g_np.dtype, want.dtype, op_name)
        self.assertEqual(np.dtype(g_jax.dtype), want.dtype, op_name)
        np.testing.assert_array_equal(g_np, want, err_msg=op_name)
        np.testing.assert_array_equal(np.asarray(g_jax), want, err_msg=op_name)

  def test_add_bfloat16_numpy_jax_parity(self):
    vals = np.array([-3.5, -0.01, 0.0, 0.125, 1.5, 42.0], dtype=ml_dtypes.bfloat16)
    op = [{"add": {"value": 1.0}}]
    got_np = ops.execute(op, np, (vals,))[0]
    got_jax = ops.execute(op, jnp, (jnp.asarray(vals),))[0]
    expected = (vals.astype(np.float32) + 1.0).astype(ml_dtypes.bfloat16)
    self.assertEqual(got_np.dtype, np.dtype(ml_dtypes.bfloat16))
    self.assertEqual(np.dtype(got_jax.dtype), np.dtype(ml_dtypes.bfloat16))
    np.testing.assert_array_equal(got_np, expected)
    np.testing.assert_array_equal(np.asarray(got_jax), expected)

  def test_quantize_fp8_matches_quantize_weight_per_channel_and_flat_maps(self):
    rng = np.random.default_rng(11)
    w0 = (rng.standard_normal((3, 5, 8)) * 3.0).astype(ml_dtypes.bfloat16)
    w1 = (rng.standard_normal((3, 5, 8)) * 0.5).astype(ml_dtypes.bfloat16)
    # Include an all-zero channel to exercise the 1e-12 scale floor.
    w0[:, :, 0] = 0
    op_pos = [{"quantize_fp8": {"channel_axis": 2, "fp8_dtype": "float8_e4m3fn", "input_dtype": "bfloat16"}}]
    op_neg = [{"quantize_fp8": {"channel_axis": -1, "batch_axes": [-3], "fp8_dtype": "float8_e4m3fn"}}]

    q0_ref, s0_ref = quantize_weight_per_channel(jnp.asarray(w0), channel_axis=2)
    q1_ref, s1_ref = quantize_weight_per_channel(jnp.asarray(w1), channel_axis=2)

    out_jax = ops.execute(op_pos, jnp, (jnp.asarray(w0), jnp.asarray(w1)))
    out_np = ops.execute(op_neg, np, (w0, w1))
    self.assertEqual(len(out_jax), 4)
    self.assertEqual(len(out_np), 4)
    for got, ref in zip(out_jax, (q0_ref, s0_ref, q1_ref, s1_ref)):
      self.assertEqual(np.dtype(got.dtype), np.dtype(ref.dtype))
      np.testing.assert_array_equal(np.asarray(got), np.asarray(ref))
    for got, ref in zip(out_np, (q0_ref, s0_ref, q1_ref, s1_ref)):
      self.assertEqual(got.dtype, np.dtype(ref.dtype))
      np.testing.assert_array_equal(got.astype(np.float32), np.asarray(ref).astype(np.float32))

    # Exercise input_dtype pre-cast (float32 -> bfloat16 before quantization).
    out_precast = ops.execute(op_pos, jnp, (jnp.asarray(w0, dtype=jnp.float32),))
    np.testing.assert_array_equal(np.asarray(out_precast[0]), np.asarray(q0_ref))
    np.testing.assert_array_equal(np.asarray(out_precast[1]), np.asarray(s0_ref))

  def test_validate_rejects_bad_ops_and_dtypes(self):
    bad_ops = [
        {},
        {"transpose": {"axes": [0, 2]}},
        {"reshape": {"src_shape": [2, 3], "dst_shape": [2, 4]}},
        {"reshape": {"src_shape": [-1, 3], "dst_shape": [2, 3]}},
        {"scale": {"factor": 0.0}},
        {"cast": {"src_dtype": "float64", "dst_dtype": "float32"}},
        {"cast": {"src_dtype": ["float32"], "dst_dtype": "float32"}},
        {"quantize_fp8": {"channel_axis": 2, "fp8_dtype": ["float8_e4m3fn"]}},
        {"quantize_fp8": {"channel_axis": 2, "fp8_dtype": "float8_e4m3fn", "input_dtype": {}}},
        {"add": {"value": float("nan")}},
        {"add": {"value": True}},
        {"quantize_fp8": {"channel_axis": 2, "fp8_dtype": "float32"}},
        {"quantize_fp8": {"channel_axis": 2, "fp8_dtype": "float8_e4m3fn", "scale_dtype": "float64"}},
        {"quantize_fp8": {"channel_axis": 2, "fp8_dtype": "float8_e4m3fn", "unknown": 1}},
        {"unknown_op": {"axis": 0}},
    ]
    for bad in bad_ops:
      with self.assertRaises(errors.PlanError, msg=f"Did not reject {bad!r}") as ctx:
        ops.validate(bad)
      self.assertEqual(ctx.exception.kind, "invalid_rule")

  def test_runtime_shape_checks_reject_mismatched_inputs(self):
    x = np.zeros((2, 4), dtype=np.float32)
    with self.assertRaises(ValueError):
      ops.execute([{"unstack": {"axis": 0}}], np, (x, x))
    with self.assertRaises(ValueError):
      ops.execute([{"reshape": {"src_shape": [4, 2], "dst_shape": [8]}}], np, (x,))
    with self.assertRaises(ValueError):
      ops.execute([{"cast": {"src_dtype": "bfloat16", "dst_dtype": "float32"}}], np, (x,))
    with self.assertRaises(ValueError):
      ops.execute([{"concat": {"axis": 1, "sizes": [2, 2]}}], np, (x,))
    with self.assertRaises(ValueError):
      ops.execute([{"split": {"axis": 1, "sizes": [2, 3]}}], np, (x,))
    with self.assertRaises(ValueError):
      ops.execute([{"unpad": {"axis": 0, "sizes": [1, 1]}}], np, (x,))
    with self.assertRaises(ValueError):
      ops.execute([{"unrepeat": {"axis": 1, "times": 3}}], np, (x,))
    with self.assertRaises(ValueError):
      # Non-identical repeated slices in NumPy must raise.
      ops.execute([{"unrepeat": {"axis": 1, "times": 2}}], np, (np.arange(8, dtype=np.float32).reshape(2, 4),))


if __name__ == "__main__":
  absltest.main()
