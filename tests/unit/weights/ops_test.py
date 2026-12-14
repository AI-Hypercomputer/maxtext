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

"""Tests for primitive weight ops, extensions, execution, inversion, and simplification."""

import unittest

from absl.testing import absltest
import jax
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
        ops.MANIFEST_KEYS,
        {
            "schema_version",
            "model_type",
            "expert_axis_grouped",
            "stripes",
            "tied_keys",
            "dropped_keys",
            "default_float_dtype",
            "rules",
        },
    )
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
    self.assertEqual(
        ops.FLOATING_DTYPES,
        {"float32", "fp32", "bfloat16", "bf16", "float16", "fp16", "float64", "fp64", "float8_e4m3fn", "float8_e5m2"},
    )
    self.assertEqual(ops.SUPPORTED_DTYPES, ops.FLOATING_DTYPES | {"int32", "int64", "int8", "uint8", "bool"})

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

  def test_cast_accepts_dtype_aliases_and_64_bit_and_bool_dtypes(self):
    x = np.array([-1.5, 0.0, 2.25], dtype=np.float32)
    # A short alias names the same dtype as its long spelling on both backends.
    for alias, np_dt in (("fp32", np.float32), ("bf16", ml_dtypes.bfloat16), ("fp16", np.float16)):
      op = [{"cast": {"src_dtype": "float32", "dst_dtype": alias}}]
      for got in (ops.execute(op, np, (x,))[0], ops.execute(op, jnp, (jnp.asarray(x),))[0]):
        self.assertEqual(np.dtype(got.dtype), np.dtype(np_dt))
        np.testing.assert_array_equal(np.asarray(got), x.astype(np_dt))
    # An alias also satisfies the strict src_dtype check.
    widened = ops.execute([{"cast": {"src_dtype": "bf16", "dst_dtype": "fp32"}}], np, (x.astype(ml_dtypes.bfloat16),))
    self.assertEqual(widened[0].dtype, np.dtype(np.float32))
    np.testing.assert_array_equal(widened[0], x)

    wide_cases = (
        ("float64", np.array([-1.5, 0.0, 2.25], dtype=np.float64)),
        ("fp64", np.array([-1.5, 0.0, 2.25], dtype=np.float64)),
        ("int64", np.array([-1, 0, 2], dtype=np.int64)),
        ("bool", np.array([True, False, True])),
    )
    for name, want in wide_cases:
      op = [{"cast": {"src_dtype": "float32", "dst_dtype": name}}]
      got_np = ops.execute(op, np, (x,))[0]
      self.assertEqual(got_np.dtype, want.dtype, name)
      np.testing.assert_array_equal(got_np, want, err_msg=name)
      with jax.enable_x64(True):
        got_jax = ops.execute(op, jnp, (jnp.asarray(x),))[0]
      self.assertEqual(np.dtype(got_jax.dtype), want.dtype, name)
      np.testing.assert_array_equal(np.asarray(got_jax), want, err_msg=name)

    # Without x64, JAX would return 32 bits for a 64-bit cast, so the cast fails instead.
    for name in ("float64", "fp64", "int64"):
      with jax.enable_x64(False), self.assertRaisesRegex(ValueError, "jax_enable_x64"):
        ops.execute([{"cast": {"src_dtype": "float32", "dst_dtype": name}}], jnp, (jnp.asarray(x),))

  def test_quantize_fp8_matches_quantize_weight_per_channel_and_flat_maps(self):
    rng = np.random.default_rng(11)
    w0 = (rng.standard_normal((3, 5, 8)) * 3.0).astype(ml_dtypes.bfloat16)
    w1 = (rng.standard_normal((3, 5, 8)) * 0.5).astype(ml_dtypes.bfloat16)
    # Include an all-zero channel: its scale and codes are exactly 0.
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

  def test_quantize_fp8_rejects_64_bit_dtypes_that_jax_would_narrow(self):
    w = np.array([[[-4.0, 0.5, 2.0], [1.0, -8.0, 0.25]]], dtype=np.float32)
    base = {"channel_axis": 2, "fp8_dtype": "float8_e4m3fn"}
    wide_scale = [{"quantize_fp8": {**base, "scale_dtype": "float64"}}]
    # Per-channel max |w| over the middle axis is [4, 8, 2], and the scale is that over the FP8 max.
    want_scale = np.array([[[4.0, 8.0, 2.0]]], dtype=np.float32) / np.float32(
        ml_dtypes.finfo(ml_dtypes.float8_e4m3fn).max
    )
    scale_np = ops.execute(wide_scale, np, (w,))[1]
    self.assertEqual(scale_np.dtype, np.dtype(np.float64))
    np.testing.assert_array_equal(scale_np, want_scale.astype(np.float64))
    with jax.enable_x64(True):
      scale_jax = ops.execute(wide_scale, jnp, (jnp.asarray(w),))[1]
    self.assertEqual(np.dtype(scale_jax.dtype), np.dtype(np.float64))
    np.testing.assert_array_equal(np.asarray(scale_jax), scale_np)

    # Without x64, JAX would return a 32-bit scale or compute in 32 bits, so quantization fails instead.
    for key, name in (
        ("scale_dtype", "float64"),
        ("scale_dtype", "fp64"),
        ("input_dtype", "float64"),
        ("input_dtype", "int64"),
    ):
      op = [{"quantize_fp8": {**base, key: name}}]
      with jax.enable_x64(False), self.assertRaisesRegex(ValueError, "jax_enable_x64", msg=f"{key}={name}"):
        ops.execute(op, jnp, (jnp.asarray(w),))

  def test_quantize_fp8_tiny_channel_is_zero_on_numpy_and_jax(self):
    # absmax 1e-36 is a normal float32, but absmax / 448 is subnormal: XLA flushes it to 0, and NumPy must too
    # instead of overflowing its reciprocal to inf (NaN codes and a RuntimeWarning).
    w = np.array([[[1e-36, 3.0], [-5e-37, -1.0]]], dtype=np.float32)
    op = [{"quantize_fp8": {"channel_axis": 2, "fp8_dtype": "float8_e4m3fn"}}]
    with np.errstate(over="raise", divide="raise", invalid="raise"):  # underflow to the subnormal scale is expected
      q_np, s_np = ops.execute(op, np, (w,))
    q_jax, s_jax = ops.execute(op, jnp, (jnp.asarray(w),))
    np.testing.assert_array_equal(s_np[..., 0], 0.0)
    np.testing.assert_array_equal(q_np[..., 0].astype(np.float32), 0.0)
    np.testing.assert_array_equal(q_np.view(np.uint8), np.asarray(q_jax).view(np.uint8))
    np.testing.assert_array_equal(s_np.view(np.uint32), np.asarray(s_jax).view(np.uint32))
    q_ref, s_ref = quantize_weight_per_channel(jnp.asarray(w), channel_axis=2)
    np.testing.assert_array_equal(q_np.view(np.uint8), np.asarray(q_ref).view(np.uint8))
    np.testing.assert_array_equal(s_np.view(np.uint32), np.asarray(s_ref).view(np.uint32))

  def test_invert_round_trip_and_one_way_rejection(self):
    rng = np.random.default_rng(3)
    x = rng.standard_normal((2, 3, 6)).astype(np.float32)
    chain = [
        {"transpose": {"axes": [2, 0, 1]}},
        {"reshape": {"src_shape": [6, 2, 3], "dst_shape": [6, 6]}},
        {"pad": {"axis": 1, "sizes": [1, 2]}},
        {"repeat": {"axis": 0, "times": 2}},
        {"split": {"axis": 1, "sizes": [4, 5]}},
    ]
    fwd = ops.execute(chain, np, (x,))
    back = ops.execute(ops.invert(chain), np, fwd)
    self.assertEqual(len(back), 1)
    np.testing.assert_array_equal(back[0], x)
    self.assertEqual(ops.invert([{"add": {"value": 1.0}}]), [{"add": {"value": -1.0}}])

    # Cover scale, cast, and unstack/stack inversions end-to-end.
    scale_op = [{"scale": {"factor": 4.0}}]
    np.testing.assert_array_equal(ops.execute(ops.invert(scale_op), np, ops.execute(scale_op, np, (x,)))[0], x)
    x_bf16 = x.astype(ops.np_dtype("bfloat16"))
    cast_op = [{"cast": {"src_dtype": "bfloat16", "dst_dtype": "float32"}}]
    np.testing.assert_array_equal(ops.execute(ops.invert(cast_op), np, ops.execute(cast_op, np, (x_bf16,)))[0], x_bf16)
    unstack_op = [{"unstack": {"axis": 1}}]
    np.testing.assert_array_equal(ops.execute(ops.invert(unstack_op), np, ops.execute(unstack_op, np, (x,)))[0], x)
    stack_op = [{"stack": {"axis": 0}}]
    pair = (x[0], x[1])
    restored_pair = ops.execute(ops.invert(stack_op), np, ops.execute(stack_op, np, pair))
    for got, want in zip(restored_pair, pair, strict=True):
      np.testing.assert_array_equal(got, want)

    with self.assertRaises(errors.PlanError) as ctx:
      ops.invert([{"quantize_fp8": {"channel_axis": 2, "fp8_dtype": "float8_e4m3fn"}}])
    self.assertEqual(ctx.exception.kind, "invalid_rule")

  def test_simplify_cancels_inverse_pairs_and_cascades(self):
    seq = [
        {"transpose": {"axes": [0, 2, 1]}},
        {"add": {"value": -1.0}},
        {"add": {"value": 1.0}},
        {"transpose": {"axes": [0, 2, 1]}},
        {"unstack": {"axis": 1}},
        {"stack": {"axis": 1}},
        {"split": {"axis": 2, "sizes": [3, 5]}},
        {"concat": {"axis": 2, "sizes": [3, 5]}},
    ]
    self.assertEqual(ops.simplify(seq), [])

    # Non-cancelling pairs are preserved.
    keep = [{"transpose": {"axes": [1, 2, 0]}}, {"transpose": {"axes": [1, 2, 0]}}]
    self.assertEqual(ops.simplify(keep), keep)
    keep_add = [{"add": {"value": 1.0}}, {"add": {"value": 1.0}}]
    self.assertEqual(ops.simplify(keep_add), keep_add)

  def test_validate_rejects_bad_ops_and_dtypes(self):
    bad_ops = [
        {},
        {"transpose": {"axes": [0, 2]}},
        {"reshape": {"src_shape": [2, 3], "dst_shape": [2, 4]}},
        {"reshape": {"src_shape": [-1, 3], "dst_shape": [2, 3]}},
        {"scale": {"factor": 0.0}},
        {"cast": {"src_dtype": "float128", "dst_dtype": "float32"}},
        {"cast": {"src_dtype": "fp8", "dst_dtype": "float32"}},
        {"cast": {"src_dtype": ["float32"], "dst_dtype": "float32"}},
        {"quantize_fp8": {"channel_axis": 2, "fp8_dtype": ["float8_e4m3fn"]}},
        {"quantize_fp8": {"channel_axis": 2, "fp8_dtype": "float8_e4m3fn", "input_dtype": {}}},
        {"add": {"value": float("nan")}},
        {"add": {"value": True}},
        {"quantize_fp8": {"channel_axis": 2, "fp8_dtype": "float32"}},
        {"quantize_fp8": {"channel_axis": 2, "fp8_dtype": "float8_e4m3fn", "scale_dtype": "complex64"}},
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


class ManifestValidationAndInversionTest(unittest.TestCase):

  def _qkv_showcase3_manifest(self):
    return {
        "schema_version": "weight_mapping",
        "rules": [
            {
                "source_keys": ["qkvz"],
                "target_keys": ["__tmp__:q", "__tmp__:k", "__tmp__:v", "__tmp__:z"],
                "ops": [
                    {"transpose": {"axes": [1, 0]}},
                    {"reshape": {"src_shape": [12, 4], "dst_shape": [2, 6, 4]}},
                    {"split": {"axis": 1, "sizes": [1, 1, 2, 2]}},
                ],
            },
            {
                "source_keys": ["__tmp__:q", "__tmp__:k"],
                "target_keys": ["__tmp__:qf", "__tmp__:kf"],
                "ops": [{"reshape": {"src_shape": [2, 1, 4], "dst_shape": [2, 4]}}],
            },
            {
                "source_keys": ["__tmp__:v"],
                "target_keys": ["__tmp__:vf"],
                "ops": [{"reshape": {"src_shape": [2, 2, 4], "dst_shape": [4, 4]}}],
            },
            {
                "source_keys": ["__tmp__:qf", "__tmp__:kf", "__tmp__:vf"],
                "target_keys": ["in_proj_qkv"],
                "ops": [{"concat": {"axis": 0, "sizes": [2, 2, 4]}}],
            },
            {
                "source_keys": ["__tmp__:z"],
                "target_keys": ["in_proj_z"],
                "ops": [{"reshape": {"src_shape": [2, 2, 4], "dst_shape": [4, 4]}}],
            },
        ],
        "tied_keys": [],
        "dropped_keys": [],
    }

  def test_validate_manifest_enforces_showcase3_invariants_and_default_float_dtype(self):
    valid = self._qkv_showcase3_manifest()
    valid.update(default_float_dtype="bf16", model_type="qwen3_5", expert_axis_grouped=False, stripes={"model": 4})
    parsed = ops.validate_manifest(valid)
    self.assertEqual(len(parsed["rules"]), 5)
    self.assertEqual(parsed["stripes"], {"model": 4})
    self.assertIs(parsed["expert_axis_grouped"], False)

    # Each case below adds one defect to this minimal manifest, which is valid on its own.
    header = {"schema_version": "weight_mapping", "rules": []}
    self.assertEqual(ops.validate_manifest(header)["rules"], [])
    invalid_cases = [
        {"default_float_dtype": "int32"},
        {"unknown_future_field": 1},
        {"expert_axis_grouped": None},
        {"expert_axis_grouped": "true"},
        {"stripes": None},
        {"tied_keys": None},
        {"dropped_keys": None},
        {"stripes": {"model": 0}},
        {"stripes": {"model": True}},
        {"stripes": {"": 2}},
        {"stripes": [2]},
        {"dropped_keys": ["__tmp__:x"]},
        {"tied_keys": [["a", "__tmp__:x"]]},
        {"rules": [{"source_keys": ["a"], "target_keys": ["__tmp__:"], "ops": []}]},
        {"rules": [{"source_keys": ["a", "a"], "target_keys": ["b"], "ops": []}]},
        {"rules": [{"source_keys": ["a"], "target_keys": ["__tmp__:x", "real_y"], "ops": []}]},
        {"rules": [{"source_keys": ["a"], "target_keys": ["__tmp__:x"], "ops": [], "sharding": [None]}]},
        {"rules": [{"source_keys": ["__tmp__:x"], "target_keys": ["b"], "ops": []}]},
        {"rules": [{"source_keys": ["a"], "target_keys": ["__tmp__:x"], "ops": []}]},
        {
            "rules": [
                {"source_keys": ["a"], "target_keys": ["__tmp__:x"], "ops": []},
                {"source_keys": ["__tmp__:x"], "target_keys": ["b"], "ops": []},
                {"source_keys": ["__tmp__:x"], "target_keys": ["c"], "ops": []},
            ]
        },
        {
            "rules": [
                {"source_keys": ["a"], "target_keys": ["b"], "ops": []},
                {"source_keys": ["c"], "target_keys": ["b"], "ops": []},
            ]
        },
        {
            "rules": [{"source_keys": ["a"], "target_keys": ["b"], "ops": []}],
            "tied_keys": [["x", "b"]],
        },
    ]
    for bad in invalid_cases:
      with self.assertRaises(errors.PlanError, msg=f"Did not reject {bad!r}") as ctx:
        ops.validate_manifest({**header, **bad})
      self.assertEqual(ctx.exception.kind, "invalid_rule")

    # schema_version and rules are both required, so neither is filled in when absent.
    for missing_key, incomplete in (("schema_version", {"rules": []}), ("rules", {"schema_version": "weight_mapping"})):
      with self.assertRaisesRegex(errors.PlanError, missing_key) as ctx:
        ops.validate_manifest(incomplete)
      self.assertEqual(ctx.exception.kind, "invalid_rule")

  def test_invert_manifest_on_chain_free_manifest(self):
    chain_free = {
        "schema_version": "weight_mapping",
        "rules": [
            {
                "source_keys": ["a"],
                "target_keys": ["b"],
                "ops": [{"transpose": {"axes": [1, 0]}}],
                "sharding": ["model", None],
            }
        ],
        "tied_keys": [["b", "b_tied"]],
        "dropped_keys": ["unused"],
        "default_float_dtype": "bfloat16",
    }
    # Inversion swaps keys, inverts ops, turns tied targets into drops, and clears sharding and the float default.
    inverted_rule = {"source_keys": ["b"], "target_keys": ["a"], "ops": [{"transpose": {"axes": [1, 0]}}]}
    self.assertEqual(
        ops.invert_manifest(chain_free),
        {
            "schema_version": "weight_mapping",
            "rules": [inverted_rule],
            "tied_keys": [],
            "dropped_keys": ["unused", "b_tied"],
        },
    )

    # A dropped rule source on a chain-free manifest adds no drop for that rule's target.
    source_dropped = {**chain_free, "dropped_keys": ["a"]}
    self.assertEqual(ops.invert_manifest(source_dropped)["dropped_keys"], ["a", "b_tied"])

  def test_invert_manifest_round_trips_showcase3_chain(self):
    fwd = self._qkv_showcase3_manifest()
    inv = ops.invert_manifest(fwd)
    self.assertEqual(len(inv["rules"]), 5)
    self.assertEqual(inv["rules"][0]["source_keys"], ["in_proj_z"])
    self.assertEqual(inv["rules"][-1]["target_keys"], ["qkvz"])

    def _run_chain(manifest, state):
      env = dict(state)
      for r in manifest["rules"]:
        outs = ops.execute(r["ops"], np, tuple(env[k] for k in r["source_keys"]))
        for k, v in zip(r["target_keys"], outs, strict=True):
          env[k] = v
      return {k: v for k, v in env.items() if not k.startswith(ops.TMP_KEY_PREFIX)}

    x = np.arange(48, dtype=np.float32).reshape(4, 12)
    mid = _run_chain(fwd, {"qkvz": x})
    back = _run_chain(inv, {"in_proj_qkv": mid["in_proj_qkv"], "in_proj_z": mid["in_proj_z"]})
    np.testing.assert_array_equal(back["qkvz"], x)

  def test_invert_manifest_propagates_transitive_drops_and_rejects_one_way_ops(self):
    manifest = self._qkv_showcase3_manifest()
    manifest["dropped_keys"] = ["qkvz"]
    inv = ops.invert_manifest(manifest)
    self.assertEqual(inv["dropped_keys"], ["qkvz", "in_proj_qkv", "in_proj_z"])
    self.assertFalse(any(k.startswith(ops.TMP_KEY_PREFIX) for k in inv["dropped_keys"]))

    one_way = {
        "schema_version": "weight_mapping",
        "rules": [
            {
                "source_keys": ["w"],
                "target_keys": ["w_fp8", "w_scale"],
                "ops": [{"quantize_fp8": {"channel_axis": 2, "fp8_dtype": "float8_e4m3fn"}}],
            }
        ],
    }
    with self.assertRaises(errors.PlanError) as ctx:
      ops.invert_manifest(one_way)
    self.assertEqual(ctx.exception.kind, "invalid_rule")


if __name__ == "__main__":
  absltest.main()
