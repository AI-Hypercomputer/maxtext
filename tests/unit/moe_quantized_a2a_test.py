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

"""Tests the FP8-quantized EP ragged all-to-all (`moe._quantized_ragged_all_to_all`) and its per-leg config knobs.

Legs of the ragged all-to-all expert-parallel path (use_ring_of_experts=False):
  1 dispatch forward  moe_quantize_dispatch_fwd_method
  2 combine forward   moe_quantize_combine_fwd_method
  3 combine backward  moe_quantize_combine_bwd_method
  4 dispatch backward moe_quantize_dispatch_bwd_method
"""

import contextlib
import dataclasses
import functools
import math
import re
import types
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
from flax.linen import partitioning as nn_partitioning
import jax
import jax.numpy as jnp
from jax.sharding import Mesh
from jax.sharding import PartitionSpec as P
import numpy as np
import pytest
import qwix
import qwix.pallas as qpl

from maxtext.configs import pyconfig
from maxtext.kernels.ragged import a2a_quant_pallas
from maxtext.layers import moe
from maxtext.layers import nnx_wrappers
from maxtext.layers.initializers import nd_dense_init, variable_to_logically_partitioned
from maxtext.utils import max_logging
from maxtext.utils import maxtext_utils
from tests.utils import linen_wrappers
from tests.utils.test_helpers import get_test_config_path

_NUM_SHARDS = 4
_E4M3, _E5M2 = jnp.float8_e4m3fn, jnp.float8_e5m2
_LEG1 = "moe_quantize_dispatch_fwd_method"
_FWD_KNOBS = (_LEG1, "moe_quantize_combine_fwd_method")
_BWD_KNOBS = ("moe_quantize_dispatch_bwd_method", "moe_quantize_combine_bwd_method")
_A2A_KNOBS = (*_FWD_KNOBS, _BWD_KNOBS[0])  # moe_quantize_combine_bwd_method also exists on the ring path.


def _qtype(method, forward):
  """FP8 wire dtype of a method: its '@<format>', else E4M3 forward and E5M2 backward."""
  fmt = method.partition("@")[2]
  return {"e4m3": _E4M3, "e5m2": _E5M2, "e4m3_sr": _E4M3, "e5m2_sr": _E5M2}[fmt] if fmt else (_E4M3 if forward else _E5M2)


def _fp8_brackets(x_f32, qtype):
  """Returns `(lower, upper)` neighbor brackets in `qtype` surrounding clipped `float32` `x_f32`."""
  qt = jnp.dtype(qtype)
  finfo = jnp.finfo(qt)
  x_c = jnp.clip(x_f32.astype(jnp.float32), jnp.float32(finfo.min), jnp.float32(finfo.max))
  x_cast = x_c.astype(qt)
  x_f = x_cast.astype(jnp.float32)
  lo = jnp.where(x_f > x_c, jnp.nextafter(x_cast, jnp.asarray(finfo.min, qt)), x_cast)
  hi = jnp.where(x_f < x_c, jnp.nextafter(x_cast, jnp.asarray(finfo.max, qt)), x_cast)
  return lo, hi


def _sr_scaled_ref(x, qtype, *, block_size=None, bound=None, use_recip=True):
  """Computes exact clipped `float32` pre-rounding values for fixed, rowwise, or block scaling."""
  x_f32, qmax = x.astype(jnp.float32), float(jnp.finfo(qtype).max)
  if bound is not None:
    return jnp.clip(x_f32 / jnp.float32(a2a_quant_pallas.fixed_scale_f32(bound, qmax)), -qmax, qmax)
  rows, features = x_f32.shape
  eff = features if block_size is None else block_size
  x_blk = x_f32.reshape(rows, features // eff, eff)
  raw_scale = jnp.max(jnp.abs(x_blk), axis=-1, keepdims=True) / jnp.float32(qmax)
  is_tiny = raw_scale <= jnp.float32(a2a_quant_pallas.SCALE_FLOOR_F32)
  safe_scale = jnp.where(is_tiny, jnp.float32(1.0), raw_scale)
  if use_recip:
    scaled = jnp.clip(x_blk * jnp.where(is_tiny, jnp.float32(0.0), jnp.float32(1.0) / safe_scale), -qmax, qmax)
  else:
    scaled = jnp.where(is_tiny, 0.0, jnp.clip(x_blk / safe_scale, -qmax, qmax))
  return scaled.reshape(rows, features)


def _assert_sr_in_brackets(
    test_case, q_got, x, qtype, *, block_size=None, bound=None, use_recip=True, allow_recip_ulp=False
):
  """Asserts every element of `q_got` is finite and lies inside its exact FP8 `{lower, upper}` bracket."""
  # Compare finite float32 values rather than raw uint8 bits so TPU v5e/v5p/v6e `e4m3b11fnuz` emulation
  # (`-0.0 -> +0.0`) passes identically to v7x.
  q_f32 = np.asarray(q_got, np.float32)
  test_case.assertTrue(np.all(np.isfinite(q_f32)))
  scaled_ref = _sr_scaled_ref(x, qtype, block_size=block_size, bound=bound, use_recip=use_recip)
  lower, upper = _fp8_brackets(scaled_ref, qtype)
  lo_f32 = np.asarray(lower.astype(jnp.float32), np.float32)
  hi_f32 = np.asarray(upper.astype(jnp.float32), np.float32)
  in_bracket = (q_f32 == lo_f32) | (q_f32 == hi_f32)
  if allow_recip_ulp and use_recip and bound is None:
    finfo = jnp.finfo(qtype)
    lo_prev_f32 = np.asarray(jnp.nextafter(lower, jnp.asarray(finfo.min, qtype)).astype(jnp.float32), np.float32)
    hi_next_f32 = np.asarray(jnp.nextafter(upper, jnp.asarray(finfo.max, qtype)).astype(jnp.float32), np.float32)
    s_lo = np.asarray(scaled_ref, np.float32)
    tol = 4e-6 * np.maximum(np.abs(s_lo), 1.0)
    near = (np.abs(s_lo - lo_f32) <= tol) | (np.abs(s_lo - hi_f32) <= tol)
    in_bracket = in_bracket | (near & ((q_f32 == lo_prev_f32) | (q_f32 == hi_next_f32)))
  test_case.assertTrue(np.all(in_bracket), f"Out-of-bracket SR: {qtype} blk={block_size} bound={bound}")


def _assert_mc_unbiased(test_case, bias_1d, vals_1d, qtype, eff_n, *, max_z_limit=5.0, max_mean_z=None):
  """Asserts 1-D Monte Carlo SR bias has 0 error on exact FP8 values and bounded z-scores elsewhere."""
  lo, hi = _fp8_brackets(jnp.asarray(vals_1d, jnp.float32), qtype)
  lo_np, hi_np = np.asarray(lo.astype(jnp.float32), np.float64), np.asarray(hi.astype(jnp.float32), np.float64)
  span = hi_np - lo_np
  p = np.where(span > 0.0, (np.asarray(vals_1d, np.float64) - lo_np) / np.where(span > 0.0, span, 1.0), 0.0)
  se = np.sqrt(p * (1.0 - p)) * span / np.sqrt(eff_n)
  nz = span > 0.0
  np.testing.assert_array_equal(bias_1d[~nz], 0.0)
  z = np.abs(bias_1d[nz]) / se[nz]
  test_case.assertLess(float(np.max(z)), max_z_limit, f"Unbiasedness violation for {qtype}: max_z={np.max(z):.3f}")
  if max_mean_z is not None:
    test_case.assertLess(float(np.mean(z)), max_mean_z, f"Systematic bias for {qtype}: mean_abs_z={np.mean(z):.3f}")


def _run_pallas_sr_case(test_case, scaling, dtype, qtype, pack_scales, use_recip=True, *, interpret=False):
  """Runs one `pallas_a2a_quantize` SR bracket + RTNE-scale + edge-row saturation check (CPU interpret or TPU)."""
  rows, features = (32, 256) if interpret else (64, 2048 if scaling == "block,1024" else 1024)
  qmax = float(jnp.finfo(qtype).max)
  x = _spread_rows(jax.random.PRNGKey(19 if interpret else 101), (rows, features), dtype)
  top_below = float(jnp.asarray(qmax * 0.99, dtype))
  edge_vals = (0.0, -0.0, 1e-35, qmax, -qmax, top_below, -top_below, 1e-6)
  for idx, val in enumerate(edge_vals):
    x = x.at[idx].set(jnp.asarray(val, dtype))
  x = x.at[5, ::128].set(qmax).at[6, ::128].set(-qmax)
  seed = jnp.array([123 if interpret else 4242], jnp.uint32)
  qfn, dqfn = a2a_quant_pallas.pallas_a2a_quantize, a2a_quant_pallas.pallas_a2a_dequantize
  run = (lambda fn, *a: fn(*a)) if interpret else (lambda fn, *a: jax.jit(fn)(*a))
  sr_kw = {"stochastic_rounding": True, "interpret": interpret}
  if scaling == "fixed":
    x = x.at[8].set(jnp.asarray(1e6, dtype)).at[9].set(jnp.asarray(-1e6, dtype))
    bound, blk = 8.0, None
    q_got, s_got = run(lambda t, sd: qfn(t, qtype, bound=bound, sr_seed=sd, **sr_kw), x, seed)
    y_got = run(lambda q: dqfn(q, None, dtype, bound=bound, interpret=interpret), q_got)
    scale_val = np.float32(a2a_quant_pallas.fixed_scale_f32(bound, qmax))
    np.testing.assert_array_equal(np.asarray(s_got), np.full((1, 1), scale_val))
  else:
    bound, blk = None, (None if scaling == "rowwise" else int(scaling.split(",")[1]))
    nb = features // (features if blk is None else blk)
    dyn_kw = {"block_size": blk, "use_recip": use_recip, "interpret": interpret}
    if pack_scales:
      packed = run(lambda t, sd: qfn(t, qtype, pack_scales=True, stochastic_rounding=True, sr_seed=sd, **dyn_kw), x, seed)
      q_got = jax.lax.bitcast_convert_type(packed[:, :features], qtype)
      dq_kw = {"features": features, "qtype": qtype, "block_size": blk, "pack_scales": True, "interpret": interpret}
      y_got = run(lambda p: dqfn(p, None, dtype, **dq_kw), packed)
    else:
      _, s_rtne = run(lambda t: qfn(t, qtype, **dyn_kw), x)
      q_got, s_pad = run(lambda t, sd: qfn(t, qtype, stochastic_rounding=True, sr_seed=sd, **dyn_kw), x, seed)
      test_case.assertTrue(np.all(np.isfinite(np.asarray(s_pad))))
      np.testing.assert_array_equal(np.asarray(s_pad), np.asarray(s_rtne))
      np.testing.assert_array_equal(np.asarray(s_pad)[:, nb:], 0.0)
      y_got = run(lambda q, s: dqfn(q, s, dtype, block_size=blk, interpret=interpret), q_got, s_pad)

  _assert_sr_in_brackets(
      test_case, q_got, x, qtype, block_size=blk, bound=bound, use_recip=use_recip, allow_recip_ulp=not interpret
  )
  q_f32, y_f32 = np.asarray(q_got, np.float32), np.asarray(y_got, np.float32)
  test_case.assertTrue(np.all(np.isfinite(y_f32)))
  # Row 2 (1e-35) is flushed to zero only under dynamic scaling (`is_tiny`); in fixed mode SR can round it up with p=2**-24.
  zero_rows = 2 if scaling == "fixed" else 3
  np.testing.assert_array_equal(q_f32[:zero_rows], 0.0)
  np.testing.assert_array_equal(y_f32[:zero_rows], 0.0)
  if scaling == "fixed":
    np.testing.assert_array_equal(q_f32[8], qmax)
    np.testing.assert_array_equal(q_f32[9], -qmax)
  return x


def _mantissa_bits(qtype):
  return 3 if jnp.dtype(qtype) == jnp.dtype(_E4M3) else 2


def _block_size(method):
  """Returns the block size for 'block,<size>[@fmt]', else None."""
  scaling, _, arg = method.partition("@")[0].partition(",")
  return int(arg) if scaling == "block" else None


def _bits(q):
  return np.asarray(jax.lax.bitcast_convert_type(q, jnp.uint8))


_jit_quantize_rows = jax.jit(moe._a2a_quantize_rows, static_argnums=(1,))  # pylint: disable=protected-access
_jit_dequantize_rows = jax.jit(moe._a2a_dequantize_rows, static_argnums=(2,))  # pylint: disable=protected-access
_jit_pack_rows = jax.jit(moe._a2a_pack_rows)  # pylint: disable=protected-access
_jit_unpack_rows = jax.jit(moe._a2a_unpack_rows, static_argnums=(1, 2))  # pylint: disable=protected-access


@functools.partial(jax.jit, static_argnames=("qtype", "block"))
def _gmm_v2_lhs_quantize(x, qtype, block=512):
  """tokamax gmm_v2-style per-block absmax quantization along the trailing axis, in `x.dtype` arithmetic."""
  rows, features = x.shape
  blocks = x.reshape(rows, features // block, block)
  scale = jnp.max(jnp.abs(blocks), axis=-1, keepdims=True) / float(jnp.finfo(qtype).max)
  scale_inv = jnp.where(scale == 0, 0, 1 / scale)
  return (blocks * scale_inv).astype(qtype).reshape(rows, features)


# Tiny float32 DeepSeek-V3 with plain gmms.
_PLAIN = {
    "model_name": "deepseek3-tiny",
    "dtype": "float32",
    "weight_dtype": "float32",
    "matmul_precision": "highest",
    "megablox": True,
    "per_device_batch_size": 2,
    "max_target_length": 16,
    "ici_expert_parallelism": 2,
}
# bf16 Mixtral with qwix fp8_full tokamax gmm_v2 (in-kernel lhs quantization per (row, 512)), EP=4.
_GMM_V2 = {
    "model_name": "mixtral-8x7b",
    "base_emb_dim": 512,
    "base_mlp_dim": 512,
    "base_moe_mlp_dim": 512,
    "weight_dtype": "float32",
    "dtype": "bfloat16",
    "per_device_batch_size": 1,
    "max_target_length": 64,
    "quantize_router_proj": False,
    "ici_expert_parallelism": _NUM_SHARDS,
    "megablox": False,
    "use_tokamax_gmm": True,
    "use_gmm_v2": True,
    "quantization": "fp8_full",
    "use_qwix_quantization": True,
    "weight_quantization_calibration_method": "absmax",
    "act_quantization_calibration_method": "absmax",
    "bwd_quantization_calibration_method": "absmax",
    "check_vma": False,  # Rejected with the tokamax gmm; QuantizedA2aTpuTest covers the collectives with check_vma.
    **dict.fromkeys(("wi_tile_fwd_batch_seq", "wi_tile_dlhs_batch_seq", "wi_tile_drhs_batch_seq"), 128),
    **dict.fromkeys(("wo_tile_fwd_batch_seq", "wo_tile_dlhs_batch_seq", "wo_tile_drhs_batch_seq"), 128),
    **dict.fromkeys(("wi_tile_dlhs_embed_dim", "wo_tile_fwd_embed_dim", "wo_tile_dlhs_mlp_dim"), 256),
}


def _config(run_name, gmm_v2=False, **overrides):
  """`_PLAIN` or `_GMM_V2` on the ragged all-to-all path (ring of experts off)."""
  kwargs = {
      "run_name": run_name,
      "enable_checkpointing": False,
      "override_model_config": True,
      "float32_gate_logits": True,
      "sparse_matmul": True,
      "use_ring_of_experts": False,
      **(_GMM_V2 if gmm_v2 else _PLAIN),
      **overrides,
  }
  if kwargs.get("use_ragged_sort"):
    # The SparseCore ragged sort kernels need emb dim >= 1024 (float32) or 2048 (bf16), a multiple of 1024.
    kwargs["base_emb_dim"] = 2048 if gmm_v2 else 1024
  return pyconfig.initialize([None, get_test_config_path()], **kwargs)


class QuantizedA2aConfigTest(parameterized.TestCase):
  """Validation of the EP ragged all-to-all quantization knobs."""

  def setUp(self):
    super().setUp()
    if jax.devices()[0].platform == "tpu":
      self.skipTest("Config validation runs in the CPU target.")

  @parameterized.product(knob=_A2A_KNOBS, method=("rowwise", "rowwise@e4m3", "rowwise@e5m2"))
  def test_new_knob_accepts_rowwise(self, knob, method):
    cfg = _config(f"qa2a_ok_{knob}_{method}", **{knob: method})
    self.assertEqual(getattr(cfg, knob), method)

  @parameterized.parameters("rowwise", "rowwise@e4m3", "rowwise@e5m2")
  def test_combine_bwd_accepts_rowwise_without_ring(self, method):
    cfg = _config(f"qa2a_cbwd_ok_{method}", moe_quantize_combine_bwd_method=method)
    self.assertEqual(cfg.moe_quantize_combine_bwd_method, method)

  def test_block_accepted(self):
    cases = (
        *((_LEG1, f"block,{s}{f}") for s in (128, 512) for f in ("", "@e4m3", "@e5m2")),
        (_LEG1, "block,256"),
        ("moe_quantize_combine_fwd_method", "block,256@e4m3"),
        ("moe_quantize_dispatch_bwd_method", "block,128@e5m2"),
        ("moe_quantize_combine_bwd_method", "block,512"),
    )
    for knob, method in cases:
      with self.subTest(knob=knob, method=method):
        cfg = _config(f"qa2a_blk_{knob}", base_emb_dim=512, **{knob: method})
        self.assertEqual(getattr(cfg, knob), method)

  @parameterized.product(knob=_FWD_KNOBS, method=("fixed,1.0", "fixed,448@e4m3", "fixed,2.5e-3@e5m2"))
  def test_fixed_accepted_on_forward_legs(self, knob, method):
    cfg = _config(f"qa2a_fixed_{knob}", **{knob: method})
    self.assertEqual(getattr(cfg, knob), method)

  @parameterized.product(knob=_BWD_KNOBS, method=("fixed,1.0", "fixed,57344@e5m2", "fixed,0.00125@e5m2"))
  def test_fixed_accepted_on_backward_legs(self, knob, method):
    cfg = _config(f"qa2a_fixed_bwd_{knob}", **{knob: method})
    self.assertEqual(getattr(cfg, knob), method)

  def test_sr_suffix_accepted_on_a2a(self):
    """Accepts `@e4m3_sr` / `@e5m2_sr` on all 4 A2A legs (including `pack_scales=True`)."""
    cfg_a2a = _config(
        "qa2a_sr_all",
        base_emb_dim=512,
        moe_quantize_dispatch_fwd_method="rowwise@e4m3_sr",
        moe_quantize_combine_fwd_method="block,128@e4m3_sr",
        moe_quantize_combine_bwd_method="block,256@e5m2_sr",
        moe_quantize_dispatch_bwd_method="fixed,4.0@e5m2_sr",
    )
    self.assertEqual(cfg_a2a.moe_quantize_dispatch_fwd_method, "rowwise@e4m3_sr")
    self.assertEqual(cfg_a2a.moe_quantize_combine_fwd_method, "block,128@e4m3_sr")
    self.assertEqual(cfg_a2a.moe_quantize_combine_bwd_method, "block,256@e5m2_sr")
    self.assertEqual(cfg_a2a.moe_quantize_dispatch_bwd_method, "fixed,4.0@e5m2_sr")
    cfg_packed = _config(
        "qa2a_sr_packed",
        base_emb_dim=512,
        moe_quantize_dispatch_fwd_method="block,128@e4m3_sr",
        moe_quantize_combine_bwd_method="rowwise@e5m2_sr",
        moe_quantize_a2a_pack_scales=True,
    )
    self.assertTrue(cfg_packed.moe_quantize_a2a_pack_scales)

  def test_sr_suffix_rejected_on_ring_of_experts(self):
    """Ring-of-Experts rejects `_sr` suffixes on `MaxTextConfig` and `RLConfig` across all leg paths."""
    rl_legs = (
        ("moe_quantize_dispatch_fwd_method", "rowwise@e4m3_sr"),
        ("moe_quantize_combine_fwd_method", "rowwise@e5m2_sr"),
        ("moe_quantize_combine_bwd_method", "rowwise@e5m2_sr"),
    )
    extra_cbwd = (
        ("moe_quantize_combine_bwd_method", "fixed,4.0@e4m3_sr"),
        ("moe_quantize_combine_bwd_method", "block,128@e4m3_sr"),
    )
    for knob, method in rl_legs + extra_cbwd:
      pat = (
          re.escape(f"'{method}' with use_ring_of_experts=True")
          if knob == "moe_quantize_combine_bwd_method"
          else re.escape(f"{knob}={method!r} with use_ring_of_experts=True")
      )
      with self.subTest(knob=knob, method=method):
        with self.assertRaisesRegex(ValueError, pat):
          _config(f"qa2a_sr_roe_{knob}", base_emb_dim=512, use_ring_of_experts=True, **{knob: method})
        if (knob, method) in rl_legs:
          with self.assertRaisesRegex(ValueError, pat):
            pyconfig.types.RLConfig(
                run_name=f"qa2a_rl_sr_roe_{knob}", model_name="qwen3-4b", use_ring_of_experts=True, **{knob: method}
            )

  @parameterized.parameters("enable_batch_split", "use_batch_split_schedule")
  def test_batch_split_rejects_sr_suffix(self, batch_split_flag):
    """Batch split rejects `_sr` suffixes on all 4 A2A legs."""
    for knob, method in (
        ("moe_quantize_dispatch_fwd_method", "rowwise@e4m3_sr"),
        ("moe_quantize_combine_fwd_method", "fixed,4.0@e4m3_sr"),
        ("moe_quantize_combine_bwd_method", "rowwise@e5m2_sr"),
        ("moe_quantize_dispatch_bwd_method", "block,128@e5m2_sr"),
    ):
      with self.assertRaisesRegex(
          ValueError,
          re.escape(f"{knob}={method!r} is not supported with enable_batch_split=True"),
      ):
        _config(
            f"qa2a_sr_{batch_split_flag}_{knob}",
            base_emb_dim=512,
            **{knob: method, batch_split_flag: True},
        )

  def test_invalid_sr_suffix_rejected(self):
    """Invalid `_sr` suffixes are rejected on both A2A and Ring-of-Experts."""
    bad_methods = ("rowwise@e4m3_sr2", "rowwise@sr", "rowwise@e3m4_sr", "block,128@sr", "fixed,1.0@e3m4_sr")
    with self.assertRaisesRegex(ValueError, "Unsupported"):
      _config("qa2a_sr_bad_a2a", base_emb_dim=512, moe_quantize_dispatch_fwd_method=bad_methods[0])
    with self.assertRaisesRegex(ValueError, "Unsupported"):
      _config(
          "qa2a_sr_bad_roe", base_emb_dim=512, use_ring_of_experts=True, moe_quantize_combine_bwd_method=bad_methods[0]
      )
    for bad in bad_methods:
      with self.subTest(bad=bad):
        with self.assertRaisesRegex(ValueError, "Unsupported"):
          # pylint: disable-next=protected-access
          pyconfig.types.MaxTextConfig._validate_a2a_quant_method("moe_quantize_dispatch_fwd_method", bad)
        with self.assertRaises(ValueError):
          pyconfig.types.parse_a2a_quant_method(bad)

  @parameterized.parameters(
      (_FWD_KNOBS[0], "tensor"),
      (_FWD_KNOBS[1], "tensor@e4m3"),
      (_BWD_KNOBS[0], "tensor@e5m2"),
      (_BWD_KNOBS[1], "tensor"),
  )
  def test_unimplemented_methods_rejected(self, knob, method):
    with self.assertRaisesRegex(ValueError, re.escape(f"{knob}={method!r} is not implemented on the EP ragged")):
      _config(f"qa2a_unimpl_{knob}", base_emb_dim=1024, **{knob: method})

  # Every knob goes through the same parser (configs/types.py `parse_a2a_quant_method`, shared with
  # moe._parse_a2a_quant_method): the full junk list on leg 1, one junk value on each other leg.
  @parameterized.parameters(
      *(
          (_LEG1, method)
          for method in (
              "foo",
              "Rowwise",
              "rowwise@e3m4",
              "rowwise@",
              "rowwise,1.0",
              "block",
              "block,128.5",
              "block,128@e3m4",
              "block1024@e5m2",
              "fixed",
              "fixed,",
              "fixed,0",
              "fixed,-1",
              "fixed,abc",
              "fixed,inf",
              "fixed,nan",
              "fixed,1.0@e3m4",
          )
      ),
      ("moe_quantize_combine_fwd_method", "rowwise@e3m4"),
      ("moe_quantize_dispatch_bwd_method", "block,0"),
      ("moe_quantize_combine_bwd_method", "block512"),
  )
  def test_junk_methods_rejected(self, knob, method):
    with self.assertRaisesRegex(ValueError, re.escape(f"Unsupported {knob}={method!r} on the EP ragged all-to-all")):
      _config(f"qa2a_junk_{knob}", base_emb_dim=512, **{knob: method})

  def test_block_needs_divisible_feature_dim(self):
    """deepseek3-tiny's emb_dim is 64."""
    for knob, method in ((_LEG1, "block,128"), ("moe_quantize_combine_bwd_method", "block,512")):
      with self.subTest(knob=knob, method=method):
        size = _block_size(method)
        msg = f"needs the ragged all-to-all feature dim divisible by {size}, got 64"
        with self.assertRaisesRegex(ValueError, re.escape(msg)):
          _config(f"qa2a_blk_dim_{knob}_{size}", **{knob: method})

  def test_block_combine_needs_divisible_tensor_parallel_shard(self):
    """Combine sends the tensor-parallel shard of each row, dispatch the whole row."""
    common = {"base_emb_dim": 512, "ici_tensor_parallelism": 2}
    cfg = _config("qa2a_blk_tp_dispatch", moe_quantize_dispatch_fwd_method="block,512", **common)
    self.assertEqual(cfg.moe_quantize_dispatch_fwd_method, "block,512")
    cfg_ok = _config("qa2a_blk_tp_combine_ok", moe_quantize_combine_fwd_method="block,256", **common)
    self.assertEqual(cfg_ok.moe_quantize_combine_fwd_method, "block,256")
    with self.assertRaisesRegex(ValueError, re.escape("got 256 (expert input dim 512 / tensor parallelism 2)")):
      _config("qa2a_blk_tp_combine", moe_quantize_combine_fwd_method="block,512", **common)
    auto_tp = {
        "base_emb_dim": 512,
        "ici_fsdp_parallelism": 1,
        "ici_expert_parallelism": 2,
        "ici_tensor_parallelism": -1,
        "internal_compile": True,
        "internal_compile_num_devices": 4,
    }
    cfg_auto = _config("qa2a_blk_tp_auto_ok", moe_quantize_combine_fwd_method="block,256", **auto_tp)
    self.assertEqual(cfg_auto.moe_quantize_combine_fwd_method, "block,256")
    with self.assertRaisesRegex(ValueError, re.escape("got 256 (expert input dim 512 / tensor parallelism 2)")):
      _config("qa2a_blk_tp_auto_bad", moe_quantize_combine_fwd_method="block,512", **auto_tp)
    with self.assertRaisesRegex(ValueError, re.escape("got None (expert input dim 512 / tensor parallelism 0)")):
      _config(
          "qa2a_blk_tp_zero",
          base_emb_dim=512,
          ici_tensor_parallelism=0,
          moe_quantize_combine_fwd_method="block,256",
      )

  def test_pack_scales_default_and_validation(self):
    cfg = _config("qa2a_pack_default")
    self.assertFalse(cfg.moe_quantize_a2a_pack_scales)
    cfg_on = _config(
        "qa2a_pack", base_emb_dim=512, moe_quantize_dispatch_fwd_method="block,128", moe_quantize_a2a_pack_scales=True
    )
    self.assertTrue(cfg_on.moe_quantize_a2a_pack_scales)
    with self.assertRaisesRegex(ValueError, re.escape("moe_quantize_a2a_pack_scales=True")):
      _config("qa2a_pack_ring", use_ring_of_experts=True, moe_quantize_a2a_pack_scales=True)

  def test_pallas_fallback_default_and_permissive(self):
    cfg = _config("qa2a_pallas_fallback_default")
    self.assertFalse(cfg.moe_quantize_a2a_pallas_fallback)
    cfg_on = _config(
        "qa2a_pallas_fallback_on",
        base_emb_dim=512,
        moe_quantize_dispatch_fwd_method="block,128@e4m3",
        moe_quantize_a2a_pallas_fallback=True,
    )
    self.assertTrue(cfg_on.moe_quantize_a2a_pallas_fallback)
    # Escape hatch stays permissive (no-op) under ring-of-experts and batch split.
    for name, extra in (
        ("ring", {"use_ring_of_experts": True}),
        ("bs", {"enable_batch_split": True}),
        ("bss", {"use_batch_split_schedule": True}),
    ):
      cfg_noop = _config(f"qa2a_pallas_fallback_{name}", moe_quantize_a2a_pallas_fallback=True, **extra)
      self.assertTrue(cfg_noop.moe_quantize_a2a_pallas_fallback)
    rl_cfg = pyconfig.types.RLConfig(
        run_name="qa2a_rl_pallas_fallback",
        model_name="qwen3-4b",
        use_ring_of_experts=True,
        moe_quantize_a2a_pallas_fallback=True,
    )
    self.assertTrue(rl_cfg.moe_quantize_a2a_pallas_fallback)

  def test_batch_split_rejects_block_and_pack_scales(self):
    cases = (
        ("enable_batch_split", "moe_quantize_a2a_pack_scales", True),
        ("use_batch_split_schedule", "moe_quantize_a2a_pack_scales", True),
        ("enable_batch_split", _LEG1, "block,128"),
        ("use_batch_split_schedule", "moe_quantize_combine_bwd_method", "block,128"),
    )
    for batch_split_flag, knob, value in cases:
      with self.subTest(batch_split_flag=batch_split_flag, knob=knob, value=value):
        msg = f"{knob}={value!r} is not supported with enable_batch_split=True"
        with self.assertRaisesRegex(ValueError, re.escape(msg)):
          _config(f"qa2a_bs_{batch_split_flag}_{knob}", base_emb_dim=512, **{knob: value, batch_split_flag: True})

  def test_rl_config_rejects_pack_scales_and_block_with_ring(self):
    base = {"run_name": "qa2a_rl_ring", "model_name": "qwen3-4b", "use_ring_of_experts": True}
    for overrides, msg in (
        ({"moe_quantize_a2a_pack_scales": True}, "moe_quantize_a2a_pack_scales=True"),
        *(({k: "block,128"}, f"{k}='block,128' with use_ring_of_experts=True") for k in _FWD_KNOBS),
        ({"moe_quantize_combine_bwd_method": "block,128"}, "'block,128' with use_ring_of_experts=True"),
    ):
      with self.assertRaisesRegex(ValueError, re.escape(msg)):
        pyconfig.types.RLConfig(**base, **overrides)

  @parameterized.named_parameters(
      ("ragged_combine_bwd", {"moe_quantize_combine_bwd_method": "fixed,1.0"}, False, 2, True),
      ("ring_combine_bwd", {"moe_quantize_combine_bwd_method": "fixed,1.0"}, True, 2, True),
      ("ragged_dispatch_bwd", {"moe_quantize_dispatch_bwd_method": "fixed,1.0@e5m2"}, False, 2, True),
      ("no_gradient_accumulation", {"moe_quantize_dispatch_bwd_method": "fixed,1.0"}, False, 1, False),
      ("fixed_forward_only", {_LEG1: "fixed,1.0"}, False, 2, False),
      ("rowwise_backward", {"moe_quantize_combine_bwd_method": "rowwise"}, False, 2, False),
  )
  def test_fixed_backward_warns_with_manual_gradient_accumulation(self, knobs, ring, ga_steps, warns):
    """Manual gradient accumulation differentiates the unnormalized xent_sum: backward fixed bounds may saturate."""
    with mock.patch.object(max_logging, "warning") as warning:
      _config(f"qa2a_ga_{ga_steps}", use_ring_of_experts=ring, gradient_accumulation_steps=ga_steps, **knobs)
    ga_warnings = [call for call in warning.call_args_list if "xent_sum" in str(call.args[0])]
    self.assertEqual(bool(ga_warnings), warns, warning.call_args_list)

  @parameterized.parameters(*_FWD_KNOBS)
  def test_ring_fwd_knobs_accept_rowwise_e4m3_and_reject_fixed_or_e5m2(self, knob):
    for method in ("rowwise", "rowwise@e4m3"):
      cfg = _config(f"qa2a_ring_{knob}_{method}", use_ring_of_experts=True, **{knob: method})
      self.assertEqual(getattr(cfg, knob), method)
    for bad in ("fixed,1.0", "rowwise@e5m2", "block,128@e4m3"):
      with self.assertRaisesRegex(ValueError, re.escape(f"{knob}={bad!r} with use_ring_of_experts=True")):
        _config(f"qa2a_ring_{knob}_{bad}", use_ring_of_experts=True, **{knob: bad})

  def test_dispatch_bwd_knob_rejected_with_ring_of_experts(self):
    with self.assertRaisesRegex(
        ValueError, re.escape("moe_quantize_dispatch_bwd_method='rowwise' quantizes the EP ragged all-to-all")
    ):
      _config("qa2a_ring_dbwd", use_ring_of_experts=True, moe_quantize_dispatch_bwd_method="rowwise")

  def test_new_knob_requires_sparse_matmul(self):
    with self.assertRaisesRegex(ValueError, re.escape("requires sparse_matmul=True")):
      _config("qa2a_dense", sparse_matmul=False, moe_quantize_dispatch_fwd_method="rowwise")

  @parameterized.parameters("rowwise", "rowwise@e4m3", "rowwise@e5m2", "fixed,1.0", "fixed,1.0@e4m3", "fixed,57344@e5m2")
  def test_ring_combine_bwd_accepted(self, method):
    cfg = _config(f"qa2a_ring_cbwd_{method}", use_ring_of_experts=True, moe_quantize_combine_bwd_method=method)
    self.assertEqual(cfg.moe_quantize_combine_bwd_method, method)

  @parameterized.parameters(
      "fixed", "fixed,-1", "fixed,0", "fixed,nan", "fixed,1.0@bad", "rowwise@bad", "block,128", "block512", "foo"
  )
  def test_ring_combine_bwd_rejects_invalid_methods(self, method):
    with self.assertRaisesRegex(ValueError, re.escape(f"'{method}' with use_ring_of_experts=True")):
      _config("qa2a_ring_cbwd_bad", use_ring_of_experts=True, moe_quantize_combine_bwd_method=method)


def _spread_rows(key, shape, dtype=jnp.float32):
  """Rows, and runs of 128 features, with magnitudes spread over orders of magnitude, so a wrong scale is caught."""
  rows, features = shape
  k1, k2, k3 = jax.random.split(key, 3)
  x = jax.random.normal(k1, shape, jnp.float32) * jnp.exp(2.0 * jax.random.normal(k2, (rows, 1)))
  if features % 128 == 0:
    x = x * jnp.repeat(jnp.exp(jax.random.normal(k3, (rows, features // 128))), 128, axis=1)
  return x.astype(dtype)


def _iter_primitive_eqns(jaxpr, name):
  """Yields every equation with primitive `name` in a jaxpr (recursing into sub-jaxprs)."""
  for eqn in jaxpr.eqns:
    if eqn.primitive.name == name:
      yield eqn
    for param in eqn.params.values():
      for sub in param if isinstance(param, (tuple, list)) else (param,):
        sub = getattr(sub, "jaxpr", sub)  # ClosedJaxpr -> Jaxpr.
        if hasattr(sub, "eqns"):
          yield from _iter_primitive_eqns(sub, name)


def _all_gather_dtypes(jaxpr):
  """Sorted operand dtype names of every all_gather in a jaxpr (recursing into sub-jaxprs)."""
  return sorted(jnp.dtype(eqn.invars[0].aval.dtype).name for eqn in _iter_primitive_eqns(jaxpr, "all_gather"))


def _ragged_all_to_all_dtypes(jaxpr):
  """Sorted result dtype names of every ragged_all_to_all in a jaxpr (recursing into sub-jaxprs)."""
  return sorted(jnp.dtype(eqn.outvars[0].aval.dtype).name for eqn in _iter_primitive_eqns(jaxpr, "ragged_all_to_all"))


def _ragged_all_to_all_shapes(jaxpr):
  """Result shapes of every ragged_all_to_all in a jaxpr (recursing into sub-jaxprs)."""
  return [tuple(eqn.outvars[0].aval.shape) for eqn in _iter_primitive_eqns(jaxpr, "ragged_all_to_all")]


class QuantizedA2aWireTest(parameterized.TestCase):
  """Parsing, quantization, and scale packing of the ragged all-to-all wire (no collective; runs on any backend)."""

  def test_parse_a2a_quant_method(self):
    parse = moe._parse_a2a_quant_method  # pylint: disable=protected-access
    spec = moe.A2aQuantSpec
    self.assertIsNone(parse("", _E4M3))
    self.assertEqual(parse("rowwise", _E4M3), spec("rowwise", _E4M3))
    self.assertEqual(parse("rowwise", _E5M2), spec("rowwise", _E5M2))
    self.assertEqual(parse("rowwise@e5m2", _E4M3), spec("rowwise", _E5M2))
    self.assertEqual(parse("rowwise@e4m3_sr", _E5M2), spec("rowwise", _E4M3, stochastic_rounding=True))
    self.assertEqual(parse("rowwise@e5m2_sr", _E4M3), spec("rowwise", _E5M2, stochastic_rounding=True))
    self.assertEqual(parse("block,128", _E4M3), spec("block", _E4M3, block_size=128))
    self.assertEqual(parse("block,128@e4m3_sr", _E5M2), spec("block", _E4M3, block_size=128, stochastic_rounding=True))
    self.assertEqual(parse("block,256@e5m2", _E4M3), spec("block", _E5M2, block_size=256))
    self.assertEqual(parse("block,256@e5m2_sr", _E4M3), spec("block", _E5M2, block_size=256, stochastic_rounding=True))
    self.assertEqual(parse("block,512", _E5M2), spec("block", _E5M2, block_size=512))
    self.assertEqual(parse("block,512@e4m3", _E5M2), spec("block", _E4M3, block_size=512))
    self.assertEqual(parse("fixed,448", _E4M3), spec("fixed", _E4M3, 448.0))
    self.assertEqual(parse("fixed,2.5e-3@e5m2", _E4M3), spec("fixed", _E5M2, 2.5e-3))
    self.assertEqual(parse("fixed,4.0@e4m3_sr", _E5M2), spec("fixed", _E4M3, 4.0, stochastic_rounding=True))
    self.assertEqual(parse("fixed,4.0@e5m2_sr", _E4M3), spec("fixed", _E5M2, 4.0, stochastic_rounding=True))
    self.assertFalse(parse("rowwise@e4m3", _E5M2).stochastic_rounding)

  @parameterized.parameters(
      "foo",
      "rowwise@",
      "rowwise@e3m4",
      "rowwise@e4m3_sr2",
      "rowwise@sr",
      "rowwise@e3m4_sr",
      "block",
      "block,",
      "block,0",
      "block,-128",
      "block,+128",
      "block,128.5",
      "block,0x80",
      "block, 128",
      "block,128 ",
      "block,1_28",
      "block,128,2",
      "block,128@",
      "block,128@e3m4",
      "block,128@e4m3_sr2",
      "block,128@sr",
      "block512",
      "block256",
      "block1024@e5m2",
      "tensor",
      "fixed",
      "fixed,0",
      "fixed,-2",
      "fixed,x",
      "fixed,1.0@sr",
      "fixed,1.0@e3m4_sr",
  )
  def test_parse_rejects(self, method):
    with self.assertRaisesRegex(ValueError, "Unsupported ragged all-to-all quantization method"):
      moe._parse_a2a_quant_method(method, _E4M3)  # pylint: disable=protected-access

  @parameterized.parameters(
      ("rowwise", _E5M2, True),
      ("rowwise@e4m3", _E4M3, True),
      ("rowwise@e5m2", _E5M2, True),
      ("fixed,1.0", _E5M2, False),
      ("fixed,1.0@e4m3", _E4M3, False),
  )
  def test_ring_all_gather_wire_dtype(self, method, qtype, scale_gathered):
    """The ring of experts combine-backward all-gather sends `method`'s FP8 format (default E5M2).

    Traced only: 'rowwise' also gathers its f32 per-token scales, 'fixed' gathers the FP8 values alone.
    """
    gather = functools.partial(
        moe._all_gather_quantized_payload,  # pylint: disable=protected-access
        axis_name="expert",
        axis=0,
        tiled=True,
        method=method,
    )
    jaxpr = jax.make_jaxpr(gather, axis_env=[("expert", _NUM_SHARDS)])(jnp.ones((8, 512), jnp.bfloat16)).jaxpr
    want = [jnp.dtype(qtype).name] + ([jnp.dtype(jnp.float32).name] if scale_gathered else [])
    self.assertEqual(_all_gather_dtypes(jaxpr), sorted(want), method)

  @parameterized.parameters(
      "fixed",
      "fixed,-1",
      "rowwise@bad",
      "block,128",
      "block,512@e5m2",
      "rowwise@e4m3_sr",
      "rowwise@e5m2_sr",
      "fixed,1.0@e4m3_sr",
      "fixed,1.0@e5m2_sr",
      "block,128@e4m3_sr",
      "",
  )
  def test_ring_all_gather_rejects_invalid_methods(self, method):
    with self.assertRaisesRegex(ValueError, "Unsupported"):
      moe._all_gather_quantized_payload(  # pylint: disable=protected-access
          jnp.ones((8, 512), jnp.bfloat16), "expert", axis=0, tiled=True, method=method
      )

  def test_ring_helpers_reject_sr(self):
    """Ring-of-Experts runtime helpers reject `_sr` suffixes."""
    mesh = Mesh(np.array(jax.devices()[:1]), ("expert",))
    x_3d = jnp.ones((2, 4, 16), jnp.bfloat16)
    for bad in ("rowwise@e4m3_sr", "rowwise@e5m2_sr", "fixed,1.0@e4m3_sr", "block,128@e4m3_sr"):
      with self.assertRaisesRegex(ValueError, "Unsupported"):
        moe._ep_combine_bwd_all_gather_sc(  # pylint: disable=protected-access
            x_3d, "expert", mesh=mesh, core_id=None, bwd_method=bad
        )
    for bad in ("rowwise@e4m3_sr", "rowwise@e5m2_sr"):
      with self.assertRaisesRegex(ValueError, "Unsupported"):
        moe._moe_combine_psum_scatter(x_3d, "expert", fwd_method=bad)  # pylint: disable=protected-access
      with self.assertRaisesRegex(ValueError, "Unsupported"):
        moe._ep_quantized_token_all_gather(x_3d, "expert", lambda z: z, method=bad)  # pylint: disable=protected-access

  def test_fixed_backward_traces_one_fp8_ragged_all_to_all(self):
    """'fixed' backward wire: one FP8 ragged all-to-all of the cotangent and no scale collective.

    Traced only (XLA:CPU has no ragged-all-to-all); the forward wire stays unquantized.
    """
    x = jnp.zeros((8, 512), jnp.float32)
    routing = (jnp.zeros((_NUM_SHARDS,), jnp.int32),) * 4
    for bwd_method in ("fixed,1.0", "fixed,0.00125@e5m2", "fixed,448@e4m3"):

      def fwd_and_grad(x, ct, bwd_method=bwd_method):
        y, vjp = jax.vjp(
            lambda x_: moe._quantized_ragged_all_to_all(  # pylint: disable=protected-access
                x_, jnp.zeros_like(x_), *routing, axis_name="expert", bwd_method=bwd_method
            ),
            x,
        )
        return y, vjp(ct)[0]

      jaxpr = jax.make_jaxpr(fwd_and_grad, axis_env=[("expert", _NUM_SHARDS)])(x, x).jaxpr
      self.assertEqual(
          _ragged_all_to_all_dtypes(jaxpr),
          sorted([jnp.dtype(jnp.float32).name, jnp.dtype(_qtype(bwd_method, False)).name]),
          bwd_method,
      )

  @staticmethod
  def _fake_pltpu(sublanes, lanes, *, is_tpu=True):
    # Access pltpu via moe to satisfy Bazel strict_deps without adding a pallas test dep.
    base = moe.pltpu.get_tpu_info_for_chip(moe.pltpu.ChipVersion.TPU_V6E, 1)
    info = dataclasses.replace(base, num_sublanes=sublanes, num_lanes=lanes)
    return types.SimpleNamespace(get_tpu_info=lambda: info, is_tpu_device=lambda: is_tpu)

  def test_can_tile_ra2a_3d(self):
    can_tile = moe._can_tile_ra2a_3d  # pylint: disable=protected-access
    for sublanes, lanes, cases in (
        (8, 128, ((512, False), (640, False), (768, False), (1024, True), (2048, True), (7168, True))),
        (16, 128, ((1024, False), (2048, True), (7168, False), (8192, True))),
    ):
      with mock.patch.object(moe, "pltpu", self._fake_pltpu(sublanes, lanes)):
        for dim, want_2b in cases:
          self.assertEqual(can_tile(jnp.zeros((8, dim), jnp.bfloat16)), want_2b, f"{sublanes}x{lanes} bf16 {dim}")
          self.assertEqual(can_tile(jnp.zeros((8, dim), jnp.float32)), want_2b, f"{sublanes}x{lanes} f32 {dim}")
          self.assertFalse(can_tile(jnp.zeros((8, dim), _E4M3), quantized=False), f"{sublanes}x{lanes} raw fp8 {dim}")
          self.assertEqual(
              can_tile(jnp.zeros((8, dim), _E4M3), quantized=True), want_2b, f"{sublanes}x{lanes} qfp8 {dim}"
          )
    self.assertFalse(can_tile(jnp.zeros((8,), jnp.bfloat16)))
    self.assertFalse(can_tile(jnp.zeros((8, 8, 128), jnp.bfloat16)))

  def test_ra2a_3d_tile_shape_fallback(self):
    real_pltpu = moe.pltpu
    prior_warned = set(moe._RA2A_3D_TILE_WARNED)  # pylint: disable=protected-access
    moe._RA2A_3D_TILE_WARNED.clear()  # pylint: disable=protected-access
    try:
      # Off-TPU ValueError/RuntimeError falls back silently without warning.
      with mock.patch.object(moe.max_logging, "warning") as warn_spy:
        for err in (ValueError("cpu"), RuntimeError("no tpu")):
          fake = types.SimpleNamespace(get_tpu_info=mock.Mock(side_effect=err), is_tpu_device=lambda: False)
          with mock.patch.object(moe, "pltpu", fake):
            self.assertEqual(moe._ra2a_3d_tile_shape(), (8, 128))  # pylint: disable=protected-access
        warn_spy.assert_not_called()

      # On live TPU, fallback logs one warning across repeated failures and non-positive shapes.
      with mock.patch.object(moe.max_logging, "warning") as warn_spy:
        failing_tpu = types.SimpleNamespace(
            get_tpu_info=mock.Mock(side_effect=ValueError("unavailable")), is_tpu_device=lambda: True
        )
        with mock.patch.object(moe, "pltpu", failing_tpu):
          self.assertEqual(moe._ra2a_3d_tile_shape(), (8, 128))  # pylint: disable=protected-access
          self.assertEqual(moe._ra2a_3d_tile_shape(), (8, 128))  # pylint: disable=protected-access
        for fake in (self._fake_pltpu(0, 128), self._fake_pltpu(16, 0), self._fake_pltpu(-8, 128)):
          with mock.patch.object(moe, "pltpu", fake):
            self.assertEqual(moe._ra2a_3d_tile_shape(), (8, 128))  # pylint: disable=protected-access
        self.assertEqual(warn_spy.call_count, 1)

      # Unexpected API errors propagate instead of silently falling back.
      for err in (AttributeError("missing"), TypeError("bad")):
        fake = types.SimpleNamespace(get_tpu_info=mock.Mock(side_effect=err), is_tpu_device=lambda: True)
        with mock.patch.object(moe, "pltpu", fake):
          with self.assertRaises(type(err)):
            moe._ra2a_3d_tile_shape()  # pylint: disable=protected-access

      for chip in (real_pltpu.ChipVersion.TPU_V6E, real_pltpu.ChipVersion.TPU_7X):
        real_info = real_pltpu.get_tpu_info_for_chip(chip, 1)
        fake = types.SimpleNamespace(get_tpu_info=lambda i=real_info: i, is_tpu_device=lambda: True)
        with mock.patch.object(moe, "pltpu", fake):
          self.assertEqual(moe._ra2a_3d_tile_shape(), (8, 128))  # pylint: disable=protected-access
    finally:
      moe._RA2A_3D_TILE_WARNED.clear()  # pylint: disable=protected-access
      moe._RA2A_3D_TILE_WARNED.update(prior_warned)  # pylint: disable=protected-access

  def test_ra2a_maybe_quantized_tiling_shape(self):
    routing = (jnp.zeros((_NUM_SHARDS,), jnp.int32),) * 4
    rowwise = moe._parse_a2a_quant_method("rowwise", _E4M3)  # pylint: disable=protected-access
    block128 = moe._parse_a2a_quant_method("block,128", _E4M3)  # pylint: disable=protected-access
    block256 = moe._parse_a2a_quant_method("block,256", _E4M3)  # pylint: disable=protected-access
    for tile, dim, spec, out_3d, want_wire, want_out in (
        ((8, 128), 7168, None, False, [(8, 56, 128)], (8, 7168)),
        ((16, 128), 7168, None, False, [(8, 7168)], (8, 7168)),
        ((16, 128), 7168, None, True, [(8, 7168)], (8, 7168)),
        ((16, 128), 8192, None, True, [(8, 64, 128)], (8, 64, 128)),
        ((16, 128), 7168, rowwise, False, [(8, 7168), (8,)], (8, 7168)),
        ((16, 128), 8192, rowwise, False, [(8, 64, 128), (8,)], (8, 8192)),
        ((8, 256), 4096, block128, False, [(8, 16, 256), (8, 32)], (8, 4096)),
        ((8, 256), 4096, block256, False, [(8, 16, 256), (8, 16)], (8, 4096)),
    ):
      x = jnp.zeros((8, dim), jnp.bfloat16)
      with mock.patch.object(moe, "pltpu", self._fake_pltpu(*tile)):
        jaxpr = jax.make_jaxpr(
            lambda u, s=spec, o3d=out_3d: moe._ra2a_maybe_quantized(  # pylint: disable=protected-access
                u, jnp.zeros_like(u), *routing, "expert", s, out_3d=o3d
            ),
            axis_env=[("expert", _NUM_SHARDS)],
        )(x).jaxpr
      self.assertEqual([e.invars[0].aval.shape for e in jaxpr.eqns if e.primitive.name == "ragged_all_to_all"], want_wire)
      self.assertEqual(jaxpr.outvars[0].aval.shape, want_out)

  @parameterized.named_parameters(
      ("normal", [3, 4, 2, 5], [2, 4, 1, 3]),
      ("empty_first", [0, 4, 2, 5], [0, 3, 2, 1]),
      ("empty_mid", [3, 0, 0, 5], [2, 0, 0, 4]),
      ("empty_last", [3, 4, 0, 0], [3, 1, 0, 0]),
      ("all_dropped", [3, 4, 2, 5], [0, 0, 0, 0]),
      ("none_dropped", [3, 4, 2, 5], [3, 4, 2, 5]),
      ("single_nonzero_mid", [0, 0, 6, 0], [0, 0, 4, 0]),
      ("all_zero_counts", [0, 0, 0, 0], [0, 0, 0, 0]),
  )
  def test_segment_valid_mask_edge_cases(self, orig_counts, eff_counts):
    orig = np.array(orig_counts, dtype=np.int32)
    eff = np.array(eff_counts, dtype=np.int32)
    num_rows = max(int(orig.sum()), 4)
    offsets = np.concatenate([[0], np.cumsum(orig)[:-1]]).astype(np.int32)
    expected = np.zeros(num_rows, dtype=bool)
    for d in range(len(orig)):
      expected[offsets[d] : offsets[d] + eff[d]] = True
    got = np.asarray(moe._segment_valid_mask(jnp.asarray(offsets), jnp.asarray(eff), num_rows))  # pylint: disable=protected-access
    np.testing.assert_array_equal(got, expected)

  _BLOCK_DTYPE_CASES = (
      (128, jnp.bfloat16, _E4M3),
      (512, jnp.bfloat16, _E5M2),
      (128, jnp.float32, _E5M2),
      (512, jnp.float32, _E4M3),
  )

  def test_block_traces_expected_wire_dtypes(self):
    """Unpacked block sends f8 + f32 scales; packed sends a single uint8 collective."""
    x = jnp.zeros((8, 1024), jnp.bfloat16)
    routing = (jnp.zeros((_NUM_SHARDS,), jnp.int32),) * 4
    for block_size in (128, 512):
      for pack_scales in (False, True):
        with self.subTest(block_size=block_size, pack_scales=pack_scales):

          def fwd_and_grad(x_, ct_, block_size=block_size, pack_scales=pack_scales):
            y, vjp = jax.vjp(
                lambda t: moe._quantized_ragged_all_to_all(  # pylint: disable=protected-access
                    t,
                    jnp.zeros_like(t),
                    *routing,
                    axis_name="expert",
                    fwd_method=f"block,{block_size}@e4m3",
                    bwd_method=f"block,{block_size}@e5m2",
                    pack_scales=pack_scales,
                ),
                x_,
            )
            return y, vjp(ct_)[0]

          jaxpr = jax.make_jaxpr(fwd_and_grad, axis_env=[("expert", _NUM_SHARDS)])(x, x).jaxpr
          want_dtypes = (jnp.uint8, jnp.uint8) if pack_scales else (_E4M3, _E5M2, jnp.float32, jnp.float32)
          self.assertEqual(_ragged_all_to_all_dtypes(jaxpr), sorted(jnp.dtype(d).name for d in want_dtypes))

  def test_block_requant_lossless(self):
    """block,<size> wire -> dequantize -> per-block requantize gives back exactly the wire's FP8 values."""
    rows, features = 8, 1024
    for block_size, dtype, qtype in self._BLOCK_DTYPE_CASES:
      with self.subTest(block_size=block_size, dtype=dtype, qtype=qtype):
        x = _spread_rows(jax.random.PRNGKey(0), (rows, features), dtype)
        x = x.at[0, :block_size].set(0).at[1].set(0)  # An all-zero block and an all-zero row.
        spec = moe.A2aQuantSpec("block", qtype, block_size=block_size)
        qvalue, scale = _jit_quantize_rows(x, spec)
        self.assertEqual(scale.shape, (rows, features // block_size))
        dequantized = _jit_dequantize_rows(qvalue, scale, dtype)
        np.testing.assert_array_equal(_bits(_gmm_v2_lhs_quantize(dequantized, qtype, block=block_size)), _bits(qvalue))

  def test_block_dequantize_error_bound(self):
    """Every value comes back within half an FP8 ulp of its own block's scale; blocks differ 4x in magnitude."""
    rows, features = 8, 1024
    for block_size, dtype, qtype in self._BLOCK_DTYPE_CASES:
      with self.subTest(block_size=block_size, dtype=dtype, qtype=qtype):
        num_blocks = features // block_size
        x = _spread_rows(jax.random.PRNGKey(5), (rows, features), jnp.float32)
        x = (x * jnp.repeat(4.0 ** (jnp.arange(num_blocks) % 4), block_size)).astype(dtype)
        qvalue, scale = _jit_quantize_rows(x, moe.A2aQuantSpec("block", qtype, block_size=block_size))
        self.assertEqual(scale.shape, (rows, num_blocks))
        got, want = np.asarray(_jit_dequantize_rows(qvalue, scale, dtype), np.float32), np.asarray(x, np.float32)
        block_scale = np.repeat(np.asarray(scale), block_size, axis=1)
        out_rounding = 2.0**-8 if dtype == jnp.bfloat16 else 0.0
        tol = (2.0 ** -(_mantissa_bits(qtype) + 1) + out_rounding) * np.abs(want) + 0.5 * float(
            jnp.finfo(qtype).smallest_subnormal
        ) * block_scale
        self.assertTrue(np.all(np.abs(got - want) <= tol * 1.001), f"max excess {np.max(np.abs(got - want) - tol)}")

  def test_pack_roundtrip_bit_exact(self):
    rows, features = 8, 1024
    x = _spread_rows(jax.random.PRNGKey(1), (rows, features), jnp.bfloat16)
    for method, qtype in (("rowwise", _E4M3), ("rowwise", _E5M2), ("block,128", _E4M3), ("block,512", _E5M2)):
      with self.subTest(method=method, qtype=qtype):
        spec = moe._parse_a2a_quant_method(method, qtype)  # pylint: disable=protected-access
        qvalue, scale = _jit_quantize_rows(x, spec)
        packed = _jit_pack_rows(qvalue, scale)
        self.assertEqual((packed.dtype, packed.shape), (jnp.uint8, (rows, features + 4 * scale.shape[1])))
        got_qvalue, got_scale = _jit_unpack_rows(packed, features, qtype)
        np.testing.assert_array_equal(_bits(got_qvalue), _bits(qvalue))
        np.testing.assert_array_equal(np.asarray(got_scale), np.asarray(scale))

  @parameterized.parameters("rowwise", "fixed,8", "block,128", "block,512")
  def test_zero_rows_quantize_to_zero(self, method):
    """All-zero rows (and zero blocks) get a finite scale and dequantize to exactly 0."""
    x = _spread_rows(jax.random.PRNGKey(3), (32, 512), jnp.bfloat16).at[::3].set(0)
    x = x.at[1, :128].set(0)
    parse, quantize, dequantize = (
        moe._parse_a2a_quant_method,  # pylint: disable=protected-access
        moe._a2a_quantize_rows,  # pylint: disable=protected-access
        moe._a2a_dequantize_rows,  # pylint: disable=protected-access
    )
    qvalue, scale = quantize(x, parse(method, _E4M3))
    self.assertTrue(np.all(np.isfinite(np.asarray(scale))), method)
    got = np.asarray(dequantize(qvalue, scale, jnp.bfloat16).astype(jnp.float32))
    self.assertTrue(np.all(np.isfinite(got)), method)
    np.testing.assert_array_equal(got[::3], 0.0, err_msg=method)
    np.testing.assert_array_equal(got[1, :128], 0.0, err_msg=method)
    self.assertGreater(float(np.min(np.max(np.abs(got[1::3]), axis=-1))), 0.0, method)

  @parameterized.product(qtype=(_E4M3, _E5M2), bound=(8.0, 0.00125))
  def test_fixed_scale_and_saturation(self, qtype, bound):
    x = _spread_rows(jax.random.PRNGKey(2), (32, 512), jnp.float32)
    self.assertGreater(float(jnp.max(jnp.abs(x))), bound)
    qvalue, scale = moe._a2a_quantize_rows(x, moe.A2aQuantSpec("fixed", qtype, bound))  # pylint: disable=protected-access
    qmax = float(jnp.finfo(qtype).max)
    np.testing.assert_allclose(np.asarray(scale), [[bound / qmax]], rtol=1e-7)
    got = np.asarray(moe._a2a_dequantize_rows(qvalue, scale, jnp.float32))  # pylint: disable=protected-access
    want = np.clip(np.asarray(x), -bound, bound)
    tol = 2.0 ** -(_mantissa_bits(qtype) + 1) * np.abs(want) + 0.5 * float(jnp.finfo(qtype).smallest_subnormal) * (
        bound / qmax
    )
    self.assertTrue(np.all(np.abs(got - want) <= tol * 1.001 + 1e-7 * bound))
    self.assertLessEqual(float(np.max(np.abs(got))), bound * (1 + 1e-6))

  def test_quantize_rejects_indivisible_features(self):
    for block_size, features in ((128, 300), (512, 768)):
      with self.subTest(block_size=block_size, features=features):
        with self.assertRaisesRegex(ValueError, f"needs features \\({features}\\) divisible by {block_size}"):
          moe._a2a_quantize_rows(  # pylint: disable=protected-access
              jnp.ones((4, features), jnp.float32), moe.A2aQuantSpec("block", _E4M3, block_size=block_size)
          )

  @parameterized.named_parameters(
      ("rowwise_bf16_e4m3", None, jnp.bfloat16, _E4M3, 1024),
      ("rowwise_f32_e5m2", None, jnp.float32, _E5M2, 1024),
      ("b128_bf16_e4m3", 128, jnp.bfloat16, _E4M3, 512),
      ("b128_f32_e5m2", 128, jnp.float32, _E5M2, 512),
      ("b256_bf16_e5m2", 256, jnp.bfloat16, _E5M2, 512),
      ("b256_f32_e4m3", 256, jnp.float32, _E4M3, 512),
      ("b512_bf16_e5m2", 512, jnp.bfloat16, _E5M2, 512),
      ("b512_f32_e4m3", 512, jnp.float32, _E4M3, 512),
  )
  def test_pallas_interpret_dynamic_parity(self, block_size, dtype, qtype, features):
    """Pallas interpret dynamic quant/dequant matches pure-JAX on normal rows and handles edge rows cleanly."""
    rows = 32
    eff = features if block_size is None else block_size
    nb = features // eff
    x = _spread_rows(jax.random.PRNGKey(7), (rows, features), dtype)
    x = x.at[0].set(0.0)
    x = x.at[1, :128].set(0.0)
    x = x.at[2].set(jnp.asarray(1e-35, dtype))
    x = x.at[3].set(jnp.asarray(1e-20, dtype))

    q_got, s_pad = a2a_quant_pallas.pallas_a2a_quantize(
        x, qtype, block_size=block_size, pack_scales=False, interpret=True
    )
    y_got = a2a_quant_pallas.pallas_a2a_dequantize(
        q_got, s_pad, dtype, block_size=block_size, pack_scales=False, interpret=True
    )
    packed = a2a_quant_pallas.pallas_a2a_quantize(x, qtype, block_size=block_size, pack_scales=True, interpret=True)
    y_pak = a2a_quant_pallas.pallas_a2a_dequantize(
        packed, None, dtype, features=features, qtype=qtype, block_size=block_size, pack_scales=True, interpret=True
    )

    s_pad_np = np.asarray(s_pad)
    y_got_np = np.asarray(y_got, np.float32)
    self.assertEqual(s_pad_np.shape, (rows, a2a_quant_pallas.scale_padded_cols(nb)))
    self.assertEqual(packed.shape, (rows, a2a_quant_pallas.packed_row_width(features, nb)))
    self.assertTrue(np.all(np.isfinite(s_pad_np)))
    self.assertTrue(np.all(np.isfinite(y_got_np)))
    np.testing.assert_array_equal(s_pad_np[:, nb:], 0.0)
    np.testing.assert_array_equal(y_got_np[0], 0.0)
    np.testing.assert_array_equal(y_got_np[1, :128], 0.0)
    np.testing.assert_array_equal(y_got_np[2], 0.0)
    self.assertTrue(np.all(y_got_np[3] > 0.0), "4*tiny scale floor must preserve 1e-20 rows")
    np.testing.assert_array_equal(np.asarray(y_pak, np.float32), y_got_np)

    # Half-ULP error bound across all rows (including edge rows).
    want = np.asarray(x, np.float32)
    bscale = np.repeat(s_pad_np[:, :nb], eff, axis=1)
    out_rounding = 2.0**-8 if dtype == jnp.bfloat16 else 0.0
    tol = (2.0 ** -(_mantissa_bits(qtype) + 1) + out_rounding) * np.abs(want) + 0.5 * float(
        jnp.finfo(qtype).smallest_subnormal
    ) * bscale
    self.assertLessEqual(float(np.max(np.abs(y_got_np - want) - tol * 1.001)), 0.0)

    # Exact scale and qvalue match against JIT-compiled pure-JAX on normal rows (4:),
    # matching XLA's constant-divisor rewrite inside `pallas_call(..., interpret=True)`.
    spec = moe.A2aQuantSpec("rowwise" if block_size is None else "block", qtype, block_size=block_size)
    q_ref, s_ref = jax.jit(lambda t: moe._a2a_quantize_rows(t, spec))(x)  # pylint: disable=protected-access
    y_ref = jax.jit(lambda q, s: moe._a2a_dequantize_rows(q, s, dtype))(q_ref, s_ref)  # pylint: disable=protected-access
    np.testing.assert_array_equal(s_pad_np[4:, :nb], np.asarray(s_ref)[4:])
    np.testing.assert_array_equal(_bits(q_got)[4:], _bits(q_ref)[4:])
    np.testing.assert_array_equal(y_got_np[4:], np.asarray(y_ref, np.float32)[4:])
    if qtype == _E5M2 and block_size in (None, 128):
      tiny_x = jnp.full((32, features), jnp.asarray(1e-34, dtype), dtype=dtype)
      tq, ts = a2a_quant_pallas.pallas_a2a_quantize(tiny_x, qtype, block_size=block_size, interpret=True)
      ty = a2a_quant_pallas.pallas_a2a_dequantize(tq, ts, dtype, block_size=block_size, interpret=True)
      np.testing.assert_array_equal(np.asarray(ty, np.float32), 0.0)
      np.testing.assert_array_equal(np.asarray(ts)[:, :nb], 1.0)

  @parameterized.named_parameters(
      ("bf16_e4m3_8", jnp.bfloat16, _E4M3, 8.0),
      ("bf16_e5m2_small", jnp.bfloat16, _E5M2, 0.00125),
      ("f32_e4m3_small", jnp.float32, _E4M3, 0.00125),
      ("f32_e5m2_8", jnp.float32, _E5M2, 8.0),
  )
  def test_pallas_interpret_fixed_parity(self, dtype, qtype, bound):
    """Pallas interpret fixed-bound quant/dequant matches pure-JAX bit for bit."""
    x = _spread_rows(jax.random.PRNGKey(11), (32, 256), dtype)
    spec = moe.A2aQuantSpec("fixed", qtype, bound=bound)
    q_ref, s_ref = moe._a2a_quantize_rows(x, spec)  # pylint: disable=protected-access
    y_ref = moe._a2a_dequantize_rows(q_ref, s_ref, dtype)  # pylint: disable=protected-access
    q_got, s_got = a2a_quant_pallas.pallas_a2a_quantize(x, qtype, bound=bound, interpret=True)
    y_got = a2a_quant_pallas.pallas_a2a_dequantize(q_got, None, dtype, bound=bound, interpret=True)
    np.testing.assert_array_equal(np.asarray(s_got), np.asarray(s_ref))
    np.testing.assert_array_equal(_bits(q_got), _bits(q_ref))
    np.testing.assert_array_equal(np.asarray(y_got, np.float32), np.asarray(y_ref, np.float32))

  def test_pallas_guard_and_fallback(self):
    """`can_use_pallas_a2a_quant` checks backend, tiling, SR gen guard, and VMEM budget; validates errors."""
    ok = jnp.zeros((96, 1024), jnp.bfloat16)
    self.assertTrue(
        a2a_quant_pallas.can_use_pallas_a2a_quant(
            ok, _E4M3, "block", block_size=128, is_tpu=True, tpu_generation=5, stochastic_rounding=True
        )
    )
    self.assertFalse(
        a2a_quant_pallas.can_use_pallas_a2a_quant(
            ok, _E4M3, "block", block_size=128, is_tpu=True, tpu_generation=4, stochastic_rounding=True
        )
    )
    with self.assertRaisesRegex(ValueError, "stochastic_rounding=True"):
      a2a_quant_pallas.pallas_a2a_quantize(ok, _E4M3, sr_seed=1, interpret=True)
    with self.assertRaisesRegex(ValueError, "stochastic_rounding=True"):
      a2a_quant_pallas.pallas_a2a_quantize(ok, _E4M3, fingerprint_input=True, interpret=True)
    # Python ints outside uint32 range wrap modulo 2**32 without OverflowError.
    np.testing.assert_array_equal(
        np.asarray(a2a_quant_pallas.hash_random_bits_u32((4,), -1, salt_u32=-2)),
        np.asarray(a2a_quant_pallas.hash_random_bits_u32((4,), 0xFFFFFFFF, salt_u32=0xFFFFFFFE)),
    )
    np.testing.assert_array_equal(
        np.asarray(a2a_quant_pallas.hash_random_bits_u32((4,), 2**32, salt_u32=2**32 + 7)),
        np.asarray(a2a_quant_pallas.hash_random_bits_u32((4,), 0, salt_u32=7)),
    )
    self.assertTrue(a2a_quant_pallas.can_use_pallas_a2a_quant(ok, _E4M3, "block", block_size=128, is_tpu=True))
    self.assertFalse(a2a_quant_pallas.can_use_pallas_a2a_quant(ok, _E4M3, "block", block_size=128, is_tpu=False))
    self.assertFalse(
        a2a_quant_pallas.can_use_pallas_a2a_quant(jnp.zeros((24, 1024), jnp.bfloat16), _E4M3, "rowwise", is_tpu=True)
    )
    self.assertFalse(
        a2a_quant_pallas.can_use_pallas_a2a_quant(jnp.zeros((64, 300), jnp.bfloat16), _E4M3, "rowwise", is_tpu=True)
    )
    self.assertFalse(a2a_quant_pallas.can_use_pallas_a2a_quant(ok, _E4M3, "block", block_size=64, is_tpu=True))
    self.assertFalse(a2a_quant_pallas.can_use_pallas_a2a_quant(ok, _E4M3, "fixed", bound=1e39, is_tpu=True))
    self.assertFalse(
        a2a_quant_pallas.can_use_pallas_a2a_quant(
            jax.ShapeDtypeStruct((32, 196608), jnp.float32), _E4M3, "rowwise", is_tpu=True
        )
    )
    self.assertFalse(
        a2a_quant_pallas.can_use_pallas_a2a_quant(
            jax.ShapeDtypeStruct((32, 196608), jnp.float32), _E4M3, "fixed", bound=8.0, is_tpu=True
        )
    )
    # Generation-aware scoped VMEM budget: 12 MiB on TPU gen <= 5 vs 28 MiB on gen >= 6.
    self.assertEqual(a2a_quant_pallas.default_vmem_budget_bytes(4), 12 * 1024 * 1024)
    self.assertEqual(a2a_quant_pallas.default_vmem_budget_bytes(5), 12 * 1024 * 1024)
    self.assertEqual(a2a_quant_pallas.default_vmem_budget_bytes(6), 28 * 1024 * 1024)
    self.assertEqual(a2a_quant_pallas.default_vmem_budget_bytes(7), 28 * 1024 * 1024)
    for kind, expected_gen in (
        ("TPU v4", 4),
        ("TPU v5e", 5),
        ("TPU v5p", 5),
        ("TPU v5 lite", 5),
        ("TPU v6 lite", 6),
        ("TPU v6e", 6),
        ("TPU7x", 7),
        ("TPU 8i", 8),
        ("cpu", None),
        ("NVIDIA H100", None),
        ("", None),
    ):
      self.assertEqual(a2a_quant_pallas.tpu_generation_from_device_kind(kind), expected_gen, kind)
    for bad_qmax in (0.0, -1.0, float("nan"), float("inf")):
      with self.assertRaisesRegex(ValueError, "qmax must be positive and finite"):
        a2a_quant_pallas.fixed_scale_f32(8.0, bad_qmax)
    mid_width = jax.ShapeDtypeStruct((32, 40960), jnp.float32)  # ~12.53 MiB double-buffered min tile
    self.assertFalse(
        a2a_quant_pallas.can_use_pallas_a2a_quant(mid_width, _E4M3, "rowwise", is_tpu=True, tpu_generation=5)
    )
    self.assertTrue(a2a_quant_pallas.can_use_pallas_a2a_quant(mid_width, _E4M3, "rowwise", is_tpu=True, tpu_generation=6))
    self.assertFalse(a2a_quant_pallas.can_use_pallas_a2a_quant(ok, _E4M3, "rowwise", is_tpu=True, vmem_budget_bytes=1024))
    # Direct callers fail fast when row width exceeds scoped VMEM budget.
    # pylint: disable=protected-access
    with self.assertRaisesRegex(ValueError, "scoped VMEM budget"):
      a2a_quant_pallas.pallas_a2a_quantize(ok, _E4M3, vmem_budget_bytes=1024, interpret=True)
    with self.assertRaisesRegex(ValueError, "scoped VMEM budget"):
      a2a_quant_pallas._select_block_rows(32, 40960, 4, 128, budget_bytes=12 * 1024 * 1024)
    for bad_budget in (0, -1):
      with self.subTest(bad_budget=bad_budget):
        with self.assertRaisesRegex(ValueError, "vmem_budget_bytes must be positive"):
          a2a_quant_pallas._select_block_rows(64, 1024, 2, 128, requested_br=32, budget_bytes=bad_budget)

    # AOT mesh helper recognizes both concrete Mesh and AbstractMesh device_kind values.
    def _mock_mesh(platform, kind):
      dev_arr = np.empty((1,), dtype=object)
      dev_arr[0] = mock.NonCallableMock(platform=platform, device_kind=kind)
      return mock.NonCallableMock(devices=dev_arr)

    self.assertEqual(moe._mesh_pallas_tpu_opts(_mock_mesh("cpu", "cpu")), (False, None, None))
    self.assertEqual(moe._mesh_pallas_tpu_opts(_mock_mesh("tpu", "TPU v5e")), (True, 12 * 1024 * 1024, 5))
    self.assertEqual(moe._mesh_pallas_tpu_opts(_mock_mesh("tpu", "TPU v4")), (True, 12 * 1024 * 1024, 4))
    self.assertEqual(moe._mesh_pallas_tpu_opts(_mock_mesh("tpu", "TPU7x")), (True, 28 * 1024 * 1024, 7))
    self.assertEqual(moe._mesh_pallas_tpu_opts(jax.sharding.AbstractMesh((4,), ("ep",))), (False, None, None))
    for kind, platform, expected_opts in (
        ("TPU v4", "tpu", (True, 12 * 1024 * 1024, 4)),
        ("TPU v5e", "tpu", (True, 12 * 1024 * 1024, 5)),
        ("TPU v6e", "tpu", (True, 28 * 1024 * 1024, 6)),
        ("TPU7x", "tpu", (True, 28 * 1024 * 1024, 7)),
        ("cpu", "cpu", (False, None, None)),
    ):
      abs_mesh = jax.sharding.AbstractMesh((4,), ("ep",), abstract_device=jax.sharding.AbstractDevice(kind, 1, platform))
      self.assertEqual(moe._mesh_pallas_tpu_opts(abs_mesh), expected_opts, kind)

    # CPU-hosted AOT targeting TPU v4 keeps RTNE on Pallas but routes `_sr` legs to pure-JAX fallback.
    v4_use, v4_budget, v4_gen = moe._mesh_pallas_tpu_opts(
        jax.sharding.AbstractMesh((4,), ("expert",), abstract_device=jax.sharding.AbstractDevice("TPU v4", 1, "tpu"))
    )
    self.assertEqual((v4_use, v4_budget, v4_gen), (True, 12 * 1024 * 1024, 4))
    x_v4 = jnp.zeros((32, 256), jnp.bfloat16)
    rt_v4 = (jnp.zeros((_NUM_SHARDS,), jnp.int32),) * 4
    with mock.patch.object(a2a_quant_pallas, "pallas_a2a_quantize", wraps=a2a_quant_pallas.pallas_a2a_quantize) as q_spy:
      sr_spec = moe._parse_a2a_quant_method("block,128@e4m3_sr", _E4M3)
      jax.make_jaxpr(
          lambda t, out: moe._ra2a_maybe_quantized(
              t,
              out,
              *rt_v4,
              "expert",
              sr_spec,
              use_pallas=v4_use,
              pallas_vmem_budget_bytes=v4_budget,
              pallas_tpu_generation=v4_gen,
          ),
          axis_env=[("expert", _NUM_SHARDS)],
      )(x_v4, x_v4)
      self.assertEqual(q_spy.call_count, 0)
      rtne_spec = moe._parse_a2a_quant_method("block,128@e4m3", _E4M3)
      jax.make_jaxpr(
          lambda t, out: moe._ra2a_maybe_quantized(
              t,
              out,
              *rt_v4,
              "expert",
              rtne_spec,
              use_pallas=v4_use,
              pallas_vmem_budget_bytes=v4_budget,
              pallas_tpu_generation=v4_gen,
          ),
          axis_env=[("expert", _NUM_SHARDS)],
      )(x_v4, x_v4)
      self.assertEqual(q_spy.call_count, 1)

    # `_as_u32_scalar` rejects bool/float inputs; `software_stochastic_round` requires `uint32` `random_bits_u32`.
    for bad_scalar in (True, np.bool_(False)):
      with self.assertRaisesRegex(ValueError, "got bool"):
        a2a_quant_pallas._as_u32_scalar(bad_scalar)
    with self.assertRaisesRegex(ValueError, "Expected integer dtype"):
      a2a_quant_pallas._as_u32_scalar(1.5)
    with self.assertRaisesRegex(ValueError, "Expected integer dtype"):
      a2a_quant_pallas._as_u32_scalar(jnp.array([True]))
    x_sr_chk = jnp.zeros((4,), jnp.float32)
    for bad_dtype in (jnp.bool_, jnp.float32, jnp.uint8, jnp.uint16, jnp.int32):
      with self.assertRaisesRegex(ValueError, "dtype uint32"):
        a2a_quant_pallas.software_stochastic_round(x_sr_chk, jnp.zeros((4,), bad_dtype), _E4M3)
    # ManualAxisType merge helper merges varying/reduced/unreduced and rejects pairwise overlap.
    mat_cls = jax.sharding.ManualAxisType
    a_disjoint = mat_cls(varying=frozenset({"dp"}), reduced=frozenset({"ep"}))
    b_disjoint = mat_cls(varying=frozenset({"tp"}))
    merged = a2a_quant_pallas._merge_manual_axis_type(a_disjoint, b_disjoint)
    self.assertEqual(merged.varying, frozenset({"dp", "tp"}))
    self.assertEqual(merged.reduced, frozenset({"ep"}))
    merged_ru = a2a_quant_pallas._merge_manual_axis_type(
        mat_cls(varying=frozenset({"dp"})),
        mat_cls(reduced=frozenset({"r"}), unreduced=frozenset({"u"})),
    )
    self.assertEqual(merged_ru.varying, frozenset({"dp"}))
    self.assertEqual(merged_ru.reduced, frozenset({"r"}))
    self.assertEqual(merged_ru.unreduced, frozenset({"u"}))
    for left, right in (
        (a_disjoint, mat_cls(varying=frozenset({"ep"}))),
        (mat_cls(unreduced=frozenset({"ep"})), mat_cls(varying=frozenset({"ep"}))),
        (mat_cls(varying=frozenset({"dp"})), mat_cls(reduced=frozenset({"dp"}))),
        (mat_cls(varying=frozenset({"dp"})), mat_cls(unreduced=frozenset({"dp"}))),
        (mat_cls(reduced=frozenset({"ep"})), mat_cls(unreduced=frozenset({"ep"}))),
    ):
      with self.assertRaisesRegex(ValueError, "overlap across varying/reduced/unreduced"):
        a2a_quant_pallas._merge_manual_axis_type(left, right)
    unreduced_mat = mat_cls(unreduced=frozenset({"ep"}))
    with mock.patch.object(a2a_quant_pallas, "_manual_axis_type", return_value=unreduced_mat):
      self.assertFalse(a2a_quant_pallas.can_use_pallas_a2a_quant(ok, _E4M3, "block", block_size=128, is_tpu=True))
    unreduced_sds = jax.ShapeDtypeStruct((64, 1024), jnp.bfloat16, manual_axis_type=unreduced_mat)
    self.assertFalse(
        a2a_quant_pallas.can_use_pallas_a2a_quant(unreduced_sds, _E4M3, "block", block_size=128, is_tpu=True)
    )
    varying_sds = jax.ShapeDtypeStruct((64, 1024), jnp.bfloat16, manual_axis_type=mat_cls(varying=frozenset({"ep"})))
    self.assertTrue(a2a_quant_pallas.can_use_pallas_a2a_quant(varying_sds, _E4M3, "block", block_size=128, is_tpu=True))
    with (
        mock.patch.object(a2a_quant_pallas, "_manual_axis_type", return_value=unreduced_mat),
        self.assertRaisesRegex(ValueError, "unreduced manual axes"),
    ):
      a2a_quant_pallas.pallas_a2a_quantize(ok, _E4M3, interpret=True)
    q_chk = jnp.zeros((32, 128), _E4M3)
    s_chk = jnp.ones((32, 128), jnp.float32)
    p_chk = jnp.zeros((32, a2a_quant_pallas.packed_row_width(128, 1)), jnp.uint8)
    for label, call_fn in (
        ("fixed", lambda: a2a_quant_pallas.pallas_a2a_dequantize(q_chk, None, jnp.bfloat16, bound=8.0, interpret=True)),
        (
            "packed",
            lambda: a2a_quant_pallas.pallas_a2a_dequantize(
                p_chk, None, jnp.bfloat16, features=128, qtype=_E4M3, pack_scales=True, interpret=True
            ),
        ),
        ("unpacked", lambda: a2a_quant_pallas.pallas_a2a_dequantize(q_chk, s_chk, jnp.bfloat16, interpret=True)),
    ):
      with self.subTest(dequant_unreduced=label):
        with (
            mock.patch.object(a2a_quant_pallas, "_manual_axis_type", return_value=mat_cls(unreduced=frozenset({"ep"}))),
            self.assertRaisesRegex(ValueError, "unreduced manual axes"),
        ):
          call_fn()
    with self.subTest(dequant_unreduced="scale_pad"):
      with (
          mock.patch.object(
              a2a_quant_pallas,
              "_manual_axis_type",
              side_effect=[mat_cls(varying=frozenset({"dp"})), mat_cls(unreduced=frozenset({"ep"}))],
          ),
          self.assertRaisesRegex(ValueError, "unreduced manual axes on scale_pad"),
      ):
        a2a_quant_pallas.pallas_a2a_dequantize(q_chk, s_chk, jnp.bfloat16, interpret=True)
    # pylint: enable=protected-access
    for label, pat, call_fn in (
        (
            "fixed_scale_pad",
            "scale_pad must be None for fixed-bound",
            lambda: a2a_quant_pallas.pallas_a2a_dequantize(q_chk, s_chk, jnp.bfloat16, bound=8.0, interpret=True),
        ),
        (
            "packed_scale_pad",
            "scale_pad must be None when pack_scales=True",
            lambda: a2a_quant_pallas.pallas_a2a_dequantize(
                p_chk, s_chk, jnp.bfloat16, features=128, qtype=_E4M3, pack_scales=True, interpret=True
            ),
        ),
        (
            "fixed_qtype_mismatch",
            "does not match input dtype",
            lambda: a2a_quant_pallas.pallas_a2a_dequantize(
                q_chk, None, jnp.bfloat16, qtype=_E5M2, bound=8.0, interpret=True
            ),
        ),
        (
            "unpacked_qtype_mismatch",
            "does not match input dtype",
            lambda: a2a_quant_pallas.pallas_a2a_dequantize(q_chk, s_chk, jnp.bfloat16, qtype=_E5M2, interpret=True),
        ),
    ):
      with self.subTest(dequant_arg_check=label):
        with self.assertRaisesRegex(ValueError, pat):
          call_fn()
    self.assertEqual(
        jax.eval_shape(
            lambda q: a2a_quant_pallas.pallas_a2a_dequantize(q, None, jnp.bfloat16, qtype=_E4M3, bound=8.0), q_chk
        ).shape,
        (32, 128),
    )
    self.assertEqual(
        jax.eval_shape(
            lambda q, s: a2a_quant_pallas.pallas_a2a_dequantize(q, s, jnp.bfloat16, qtype=_E4M3), q_chk, s_chk
        ).shape,
        (32, 128),
    )
    with self.assertRaisesRegex(ValueError, "bound must be positive and float32-finite"):
      a2a_quant_pallas.pallas_a2a_quantize(ok, _E4M3, bound=1e39, interpret=True)
    with self.assertRaisesRegex(NotImplementedError, "Unsupported scale_dtype"):
      a2a_quant_pallas.pallas_a2a_quantize(ok, _E4M3, scale_dtype=jnp.bfloat16, interpret=True)
    with self.assertRaisesRegex(NotImplementedError, "Unsupported scale_dtype"):
      a2a_quant_pallas.pallas_a2a_dequantize(
          jnp.zeros((96, 1024), _E4M3),
          jnp.ones((96, 128), jnp.float32),
          jnp.bfloat16,
          scale_dtype=jnp.bfloat16,
          interpret=True,
      )

  def test_pallas_interpret_tuning_kwargs(self):
    """Tuning kwargs (`use_recip`, `br`, `sr`, `lane_mode`) preserve parity and handle zero rows."""
    features = 512
    x = _spread_rows(jax.random.PRNGKey(13), (64, features), jnp.bfloat16).at[0].set(0.0)
    want = np.asarray(x, np.float32)
    b128_ref = None

    for block_size in (128, None):
      eff = features if block_size is None else block_size
      nb = features // eff
      q_rec, s_rec = a2a_quant_pallas.pallas_a2a_quantize(
          x, _E4M3, block_size=block_size, pack_scales=False, use_recip=True, interpret=True
      )
      q_div, s_div = a2a_quant_pallas.pallas_a2a_quantize(
          x, _E4M3, block_size=block_size, pack_scales=False, use_recip=False, interpret=True
      )
      s_rec_np, s_div_np = np.asarray(s_rec), np.asarray(s_div)
      np.testing.assert_array_equal(s_div_np, s_rec_np)
      np.testing.assert_array_equal(s_div_np[0, :nb], 1.0)
      np.testing.assert_array_equal(s_div_np[:, nb:], 0.0)

      y_rec = a2a_quant_pallas.pallas_a2a_dequantize(
          q_rec, s_rec, jnp.bfloat16, block_size=block_size, pack_scales=False, interpret=True
      )
      y_div = a2a_quant_pallas.pallas_a2a_dequantize(
          q_div, s_div, jnp.bfloat16, block_size=block_size, pack_scales=False, interpret=True
      )
      y_rec_np = np.asarray(y_rec, np.float32)
      y_div_np = np.asarray(y_div, np.float32)
      for arr in (s_div_np, np.asarray(q_rec, np.float32), np.asarray(q_div, np.float32), y_rec_np, y_div_np):
        self.assertTrue(np.all(np.isfinite(arr)))
      np.testing.assert_array_equal(np.asarray(q_rec, np.float32)[0], 0.0)
      np.testing.assert_array_equal(np.asarray(q_div, np.float32)[0], 0.0)
      np.testing.assert_array_equal(y_rec_np[0], 0.0)
      np.testing.assert_array_equal(y_div_np[0], 0.0)

      bscale = np.repeat(s_div_np[:, :nb], eff, axis=1)
      tol = (2.0 ** -(_mantissa_bits(_E4M3) + 1) + 2.0**-8) * np.abs(want) + 0.5 * float(
          jnp.finfo(_E4M3).smallest_subnormal
      ) * bscale
      self.assertLessEqual(float(np.max(np.abs(y_div_np - want) - tol * 1.001)), 0.0)

      q_tile, s_tile = a2a_quant_pallas.pallas_a2a_quantize(
          x, _E4M3, block_size=block_size, pack_scales=False, br=32, sr=32, interpret=True
      )
      y_tile = a2a_quant_pallas.pallas_a2a_dequantize(
          q_tile, s_tile, jnp.bfloat16, block_size=block_size, pack_scales=False, br=32, sr=32, interpret=True
      )
      np.testing.assert_array_equal(_bits(q_tile), _bits(q_rec))
      np.testing.assert_array_equal(np.asarray(s_tile), s_rec_np)
      np.testing.assert_array_equal(np.asarray(y_tile, np.float32), y_rec_np)
      if block_size == 128:
        b128_ref = (q_rec, s_rec, y_rec_np)

    assert b128_ref is not None
    q_128, s_128, y_slice_unpacked = b128_ref
    packed_128 = a2a_quant_pallas.pallas_a2a_quantize(x, _E4M3, block_size=128, pack_scales=True, interpret=True)
    y_slice_packed = np.asarray(
        a2a_quant_pallas.pallas_a2a_dequantize(
            packed_128,
            None,
            jnp.bfloat16,
            features=features,
            qtype=_E4M3,
            block_size=128,
            pack_scales=True,
            lane_mode="slice",
            interpret=True,
        ),
        np.float32,
    )
    for lane_mode in ("sum_mask", "max_mask"):
      y_unpacked = a2a_quant_pallas.pallas_a2a_dequantize(
          q_128, s_128, jnp.bfloat16, block_size=128, pack_scales=False, lane_mode=lane_mode, interpret=True
      )
      np.testing.assert_array_equal(np.asarray(y_unpacked, np.float32), y_slice_unpacked)
      y_packed = a2a_quant_pallas.pallas_a2a_dequantize(
          packed_128,
          None,
          jnp.bfloat16,
          features=features,
          qtype=_E4M3,
          block_size=128,
          pack_scales=True,
          lane_mode=lane_mode,
          interpret=True,
      )
      np.testing.assert_array_equal(np.asarray(y_packed, np.float32), y_slice_packed)

    with self.assertRaisesRegex(ValueError, "Unknown lane_mode"):
      a2a_quant_pallas.pallas_a2a_dequantize(
          q_128, s_128, jnp.bfloat16, block_size=128, lane_mode="invalid", interpret=True
      )

  def test_pallas_interpret_loop_and_chunk(self):
    """Covers `lax.fori_loop` row tiling and multi-chunk `block_size>512` division under interpret mode."""
    # 17 row tiles (br=544, sr=32) exercises the lax.fori_loop branch of _for_row_tiles.
    x_loop = _spread_rows(jax.random.PRNGKey(17), (544, 256), jnp.bfloat16)
    spec_loop = moe.A2aQuantSpec("block", _E4M3, block_size=128)
    ql_ref, sl_ref = _jit_quantize_rows(x_loop, spec_loop)
    yl_ref = _jit_dequantize_rows(ql_ref, sl_ref, jnp.bfloat16)
    ql_got, sl_got = a2a_quant_pallas.pallas_a2a_quantize(x_loop, _E4M3, block_size=128, br=544, sr=32, interpret=True)
    yl_got = a2a_quant_pallas.pallas_a2a_dequantize(
        ql_got, sl_got, jnp.bfloat16, block_size=128, br=544, sr=32, interpret=True
    )
    np.testing.assert_array_equal(np.asarray(sl_got)[:, :2], np.asarray(sl_ref))
    np.testing.assert_array_equal(np.asarray(yl_got, np.float32), np.asarray(yl_ref, np.float32))

    # Multi-chunk block_size=1536 (>512, cw=512) with division (`use_recip=False`).
    x_chunk = _spread_rows(jax.random.PRNGKey(18), (32, 1536), jnp.bfloat16).at[0].set(0.0)
    qc_got, sc_got = a2a_quant_pallas.pallas_a2a_quantize(
        x_chunk, _E4M3, block_size=1536, use_recip=False, interpret=True
    )
    yc_got = a2a_quant_pallas.pallas_a2a_dequantize(qc_got, sc_got, jnp.bfloat16, block_size=1536, interpret=True)
    spec_chunk = moe.A2aQuantSpec("rowwise", _E4M3)
    qc_ref, sc_ref = _jit_quantize_rows(x_chunk, spec_chunk)
    yc_ref = _jit_dequantize_rows(qc_ref, sc_ref, jnp.bfloat16)
    np.testing.assert_array_equal(np.asarray(yc_got, np.float32)[0], 0.0)
    np.testing.assert_array_equal(np.asarray(sc_got)[1:, :1], np.asarray(sc_ref)[1:])
    np.testing.assert_array_equal(np.asarray(yc_got, np.float32)[1:], np.asarray(yc_ref, np.float32)[1:])

  @parameterized.named_parameters(
      ("rowwise_bf16_e4m3_sr", "rowwise@e4m3_sr", jnp.bfloat16),
      ("block128_f32_e5m2_sr", "block,128@e5m2_sr", jnp.float32),
      ("fixed_bf16_e4m3_sr", "fixed,8.0@e4m3_sr", jnp.bfloat16),
  )
  def test_a2a_quantize_rows_sr_bracket_and_edge_safety(self, method, dtype):
    """Pure-JAX `_a2a_quantize_rows` SR obeys exact FP8 brackets and handles zero/tiny rows cleanly."""
    rows, features = 8, 256
    x = _spread_rows(jax.random.PRNGKey(23), (rows, features), dtype)
    x = x.at[0].set(0.0).at[1].set(jnp.asarray(1e-35, dtype)).at[2, :128].set(0.0)
    spec = moe._parse_a2a_quant_method(method, _E4M3)  # pylint: disable=protected-access
    assert spec is not None

    @jax.jit
    def run(x_in):
      q, s = moe._a2a_quantize_rows(x_in, spec, sr_seed=42)  # pylint: disable=protected-access
      return q, s, moe._a2a_dequantize_rows(q, s, dtype)  # pylint: disable=protected-access

    q_got, s_got, y = run(x)
    self.assertEqual(q_got.dtype, spec.qtype)
    self.assertTrue(np.all(np.isfinite(np.asarray(s_got))))
    self.assertTrue(np.all(np.isfinite(np.asarray(y, np.float32))))
    if spec.scaling == "fixed":
      assert spec.bound is not None
      scale_f32 = a2a_quant_pallas.fixed_scale_f32(spec.bound, float(jnp.finfo(spec.qtype).max))
      np.testing.assert_array_equal(np.asarray(s_got), np.full((1, 1), np.float32(scale_f32)))
    else:
      eff = features if spec.block_size is None else spec.block_size
      self.assertEqual(s_got.shape, (rows, features // eff))
    _assert_sr_in_brackets(self, q_got, x, spec.qtype, block_size=spec.block_size, bound=spec.bound, use_recip=False)
    q_np = np.asarray(q_got, np.float32)
    zero_rows = 1 if spec.scaling == "fixed" else 2
    np.testing.assert_array_equal(q_np[:zero_rows], 0.0)
    np.testing.assert_array_equal(q_np[2, :128], 0.0)

  @parameterized.parameters(_E4M3, _E5M2)
  def test_software_sr_unbiased_monte_carlo(self, qtype):
    """2000-trial Monte Carlo check confirms `software_stochastic_round` + `hash_random_bits_u32` is unbiased."""
    qmax, n_trials = float(jnp.finfo(qtype).max), 2000
    lo_vals = [0.0, -0.0, 1e-4, -1e-4, 1e-3, -1e-3, 0.03, -0.03, 0.37]
    hi_vals = [1.3125, -1.3125, 3.7, -17.3, 100.5, qmax * (1.0 - 1.0 / 32.0), qmax, -qmax]
    vals = jnp.asarray(lo_vals + hi_vals, dtype=jnp.float32)

    @jax.jit
    def accumulate_bias():
      def body(i, acc):
        bits = a2a_quant_pallas.hash_random_bits_u32(vals.shape, seed_u32=i + 17)
        return acc + (a2a_quant_pallas.software_stochastic_round(vals, bits, qtype).astype(jnp.float32) - vals)

      return jax.lax.fori_loop(0, n_trials, body, jnp.zeros_like(vals)) / float(n_trials)

    _assert_mc_unbiased(self, np.asarray(accumulate_bias(), np.float64), vals, qtype, n_trials, max_z_limit=4.5)

  @parameterized.named_parameters(
      ("rowwise_bf16_e4m3", "rowwise", jnp.bfloat16, _E4M3, False),
      ("block128_bf16_e4m3_packed", "block,128", jnp.bfloat16, _E4M3, True),
      ("fixed_f32_e5m2", "fixed", jnp.float32, _E5M2, False),
  )
  def test_pallas_interpret_sr_brackets_and_edges(self, scaling, dtype, qtype, pack_scales):
    """Interpret-mode SR obeys exact FP8 brackets, RTNE scale parity, zero/tiny/saturation edges, and seed checks."""
    x = _run_pallas_sr_case(self, scaling, dtype, qtype, pack_scales, interpret=True)
    if scaling == "fixed":
      for bad_seed in (True, np.bool_(False), jnp.zeros((2,), jnp.uint32), jnp.zeros((1,), jnp.float32)):
        with self.assertRaisesRegex(ValueError, "sr_seed must"):
          a2a_quant_pallas.pallas_a2a_quantize(x, qtype, stochastic_rounding=True, sr_seed=bad_seed, interpret=True)

  @parameterized.named_parameters(("bf16_e4m3", jnp.bfloat16, _E4M3), ("f32_e5m2", jnp.float32, _E5M2))
  def test_pallas_interpret_sr_independence_and_fingerprint(self, dtype, qtype):
    """Interpret-mode SR varies across tiles, row tiles, blocks, seeds, and all 6 `fingerprint_input` points."""
    qmax, qfn = float(jnp.finfo(qtype).max), a2a_quant_pallas.pallas_a2a_quantize
    kw = {"sr": 32, "stochastic_rounding": True, "fingerprint_input": True, "interpret": True}
    # Cross-tile (br=64), cross-row-tile (sr=32), and cross-seed independence.
    # Eager + fingerprint_input=False avoids XLA:CPU compile cliffs (including
    # aarch64 >260s f32/e5m2 hang); fingerprint_input=True is tested below.
    nofp = {**kw, "fingerprint_input": False}
    x_grid = jnp.full((128, 128), 1.3125, dtype=dtype)
    b_s7 = _bits(qfn(x_grid, qtype, bound=qmax, br=64, sr_seed=7, **nofp)[0])
    b_s8 = _bits(qfn(x_grid, qtype, bound=qmax, br=64, sr_seed=8, **nofp)[0])
    for a, b in ((b_s7[:64], b_s7[64:]), (b_s7[:32], b_s7[32:64]), (b_s7, b_s8)):
      self.assertFalse(np.array_equal(a, b))
    # Jitted 6-point `fingerprint_input=True` determinism & mutation sensitivity across all 6 sampled coordinates.
    rows, features = 32, 256
    x_fp, s17 = jnp.full((rows, features), 1.3125, dtype=dtype), jnp.array([17], jnp.uint32)
    q_fp = jax.jit(lambda t, sd: qfn(t, qtype, bound=qmax, br=rows, sr_seed=sd, **kw)[0])
    b0 = _bits(q_fp(x_fp, s17))
    np.testing.assert_array_equal(b0, _bits(q_fp(x_fp, s17)))
    fp_coords = (
        (0, 0),
        (0, 64),
        (4, 64),
        (rows // 3, features // 3),
        ((2 * rows) // 3, (2 * features) // 3),
        (rows - 1, features - 1),
    )
    for r, c in fp_coords:
      bm = _bits(q_fp(x_fp.at[r, c].set(jnp.asarray(2.5, dtype)), s17))
      self.assertFalse(np.array_equal(bm[1:6, 1:64], b0[1:6, 1:64]), f"coord=({r},{c}) {dtype} {qtype}")
    # Zero-padded tail with (0, 0) == 0: early (0, 64) and (4, 64) still distinguish single-row / 5-row tiles.
    x_pad = jnp.zeros((rows, features), dtype=dtype).at[0, 1:64].set(1.3125)
    bp0 = _bits(q_fp(x_pad, s17))
    for r, c in ((0, 64), (4, 64)):
      bpm = _bits(q_fp(x_pad.at[r, c].set(jnp.asarray(2.5, dtype)), s17))
      self.assertFalse(np.array_equal(bpm[0, 1:64], bp0[0, 1:64]), f"zero-tail coord=({r},{c}) {dtype} {qtype}")
    # Cross-block independence and bracket invariant under dynamic block,128 with `fingerprint_input=True`.
    x_blk = jnp.full((32, features), 1.3125, dtype=dtype).at[:, 0].set(qmax).at[:, 128].set(qmax)
    qb, sb = qfn(x_blk, qtype, block_size=128, br=32, sr_seed=7, **kw)
    bb = _bits(qb)
    self.assertFalse(np.array_equal(bb[:, 1:128], bb[:, 129:256]))
    self.assertTrue(np.all(np.isfinite(np.asarray(sb))))
    _assert_sr_in_brackets(self, qb, x_blk, qtype, block_size=128)


def _routing(full, rows_per_shard, seed=0):
  """Per-shard ragged all-to-all parameters, each [shards, shards] int32.

  sizes[i, j] = rows shard i sends to shard j, taken contiguously from the front of shard i's operand. Receiver j
  stores the rows source-shard major from row 0. With `full` every receiver gets exactly `rows_per_shard` rows;
  otherwise every receiver buffer is under-full and some routes are empty.
  """
  n = _NUM_SHARDS
  if full:
    sizes = np.full((n, n), rows_per_shard // n, np.int32)
  else:
    rng = np.random.default_rng(seed)
    sizes = rng.integers(0, rows_per_shard // n, size=(n, n)).astype(np.int32)
    sizes[0, 1] = 0
    sizes[2, 2] = 0
  input_offsets = np.cumsum(sizes, axis=1) - sizes
  output_offsets = np.cumsum(sizes, axis=0) - sizes  # [i, j]: offset of shard i's rows on receiver j
  recv_sizes = sizes.T
  return sizes, tuple(jnp.asarray(a, jnp.int32) for a in (input_offsets, sizes, output_offsets, recv_sizes))


def _ra2a_fwd_and_grad(
    mesh, impl, fwd_method, bwd_method, check_vma=False, remat=False, pack_scales=False, use_pallas=None
):
  """jit(x, ct, *routing) -> (y, dx) for one ragged all-to-all over the `expert` axis of `mesh`.

  impl: 'jax' (jax.lax.ragged_all_to_all), 'vjp' (the custom_vjp core) or 'wrapper' (`_quantized_ragged_all_to_all`).
  """

  def per_shard(x, input_offsets, send_sizes, output_offsets, recv_sizes):
    # A fresh (non-varying under check_vma) zero buffer, as at the RoutedMoE call sites.
    output = jnp.zeros(x.shape, x.dtype)
    routing = (input_offsets[0], send_sizes[0], output_offsets[0], recv_sizes[0])
    if impl == "jax":
      return jax.lax.ragged_all_to_all(x, output, *routing, axis_name="expert")
    if impl == "vjp":  # The custom_vjp core, also with both methods ''.
      return moe._quantized_ragged_all_to_all_vjp(  # pylint: disable=protected-access
          x, output, *routing, "expert", fwd_method, bwd_method, x.shape[0], pack_scales, use_pallas=use_pallas
      )
    return moe._quantized_ragged_all_to_all(  # pylint: disable=protected-access
        x,
        output,
        *routing,
        axis_name="expert",
        fwd_method=fwd_method,
        bwd_method=bwd_method,
        pack_scales=pack_scales,
        use_pallas=use_pallas,
    )

  if remat:
    per_shard = jax.checkpoint(per_shard)
  sharded = jax.shard_map(per_shard, mesh=mesh, in_specs=(P("expert"),) * 5, out_specs=P("expert"), check_vma=check_vma)

  @jax.jit
  def fn(x, ct, *routing):
    y, vjp = jax.vjp(lambda x_: sharded(x_, *routing), x)
    (dx,) = vjp(ct.astype(y.dtype))
    return y, dx

  return fn


def _ra2a_wire_forward(mesh, spec, pack_scales, check_vma=False, use_pallas=None):
  """jit(x, *routing) -> y: forward of one `_ra2a_maybe_quantized` wire over the `expert` axis of `mesh`."""

  def per_shard(x, input_offsets, send_sizes, output_offsets, recv_sizes):
    routing = (input_offsets[0], send_sizes[0], output_offsets[0], recv_sizes[0])
    return moe._ra2a_maybe_quantized(  # pylint: disable=protected-access
        x, jnp.zeros(x.shape, x.dtype), *routing, "expert", spec, pack_scales=pack_scales, use_pallas=use_pallas
    )

  return jax.jit(
      jax.shard_map(per_shard, mesh=mesh, in_specs=(P("expert"),) * 5, out_specs=P("expert"), check_vma=check_vma)
  )


def _ragged_all_to_all_results(hlo):
  """Sorted (dtype, dims) of the result of every ragged all-to-all in a compiled HLO module.

  The compiled TPU HLO prints operands by name only and re-tiles each payload row (e.g. bf16[64,1024] as
  bf16[64,4,256], f32[64] as f32[64,1,128]), so this reads the result type, which equals the operand type.
  """
  out = []
  for line in hlo.splitlines():
    m = re.search(r"= (\w+)\[([\d,]*)\]\S* ragged-all-to-all(?:-start)?\(", line)
    if m:
      out.append((m.group(1), tuple(int(d) for d in m.group(2).split(",") if d)))
  return sorted(out)


class _QuantizedA2aTpuBase(parameterized.TestCase):
  """Shared setup, assertions, and baseline cache for `_quantized_ragged_all_to_all` tests on 4 TPU chips."""

  ROWS = 64
  # A multiple of 512 features: XLA:TPU tiles an f8 row in (4, 128) blocks.
  DIM = 1024
  _ref_cache = None

  @classmethod
  def setUpClass(cls):
    super().setUpClass()
    cls._ref_cache = {}

  @classmethod
  def tearDownClass(cls):
    cls._ref_cache = None
    super().tearDownClass()

  def setUp(self):
    super().setUp()
    if jax.devices()[0].platform != "tpu":
      self.skipTest("The ragged all-to-all needs a TPU.")
    if jax.device_count() < _NUM_SHARDS:
      self.skipTest(f"Needs {_NUM_SHARDS} devices.")
    self.mesh = Mesh(np.array(jax.devices()[:_NUM_SHARDS]), ("expert",))

  def _inputs(self, dtype, full):
    sizes, routing = _routing(full, self.ROWS)
    shape = (_NUM_SHARDS * self.ROWS, self.DIM)
    x, ct = (_spread_rows(jax.random.PRNGKey(seed), shape, dtype) for seed in (0, 1))
    return sizes, routing, x, ct

  def _run(self, impl, fwd_method, bwd_method, x, ct, routing, **kwargs):
    y, dx = _ra2a_fwd_and_grad(self.mesh, impl, fwd_method, bwd_method, **kwargs)(x, ct, *routing)
    return np.asarray(y.astype(jnp.float32)), np.asarray(dx.astype(jnp.float32))

  def _ref(self, dtype, full):
    cache = type(self)._ref_cache
    assert cache is not None
    key = (jnp.dtype(dtype).name, full)
    if key not in cache:
      sizes, routing, x, ct = self._inputs(dtype, full)
      y_ref, dx_ref = self._run("jax", "", "", x, ct, routing)
      cache[key] = (sizes, routing, x, ct, y_ref, dx_ref)
    return cache[key]

  def _assert_tail_zero(self, got, valid_rows, what):
    got = got.reshape(_NUM_SHARDS, self.ROWS, -1)
    for s in range(_NUM_SHARDS):
      np.testing.assert_array_equal(got[s, valid_rows[s] :], 0.0, err_msg=f"{what}: shard {s} tail rows")

  def _assert_close(self, got, want, valid_rows, rel_bound, what, block=None, lossy=True):
    """|got - want| <= rel_bound * the absmax of each row (or `block` features) on valid rows; tail rows exactly 0."""
    self._assert_tail_zero(got, valid_rows, what)
    got = got.reshape(_NUM_SHARDS, self.ROWS, -1, block or self.DIM)
    want = want.reshape(_NUM_SHARDS, self.ROWS, -1, block or self.DIM)
    for s in range(_NUM_SHARDS):
      n = valid_rows[s]
      err = np.max(np.abs(got[s, :n] - want[s, :n]), axis=-1)
      bad = np.argwhere(err > rel_bound * np.max(np.abs(want[s, :n]), axis=-1) * 1.001)
      self.assertEmpty(bad, f"{what}: shard {s} (row, block) {bad[:8].tolist()}")
      if lossy and n:  # A quantized wire must not be a silent passthrough of the BF16/F32 payload.
        self.assertGreater(float(np.max(err)), 0.0, f"{what}: shard {s} is not quantized")

  def _assert_quantized_close(self, got, want, valid_rows, method, forward, dtype, what):
    """Within half an FP8 ulp of the absmax of each row ('rowwise') or block ('block,<size>')."""
    bound = 2.0 ** -(_mantissa_bits(_qtype(method, forward)) + 1) + (2.0**-8 if dtype == jnp.bfloat16 else 0.0)
    self._assert_close(got, want, valid_rows, bound, what, block=_block_size(method))

  def _assert_fixed_close(self, got, want, valid_rows, method, what):
    """Values clipped to +-bound, then within half an FP8 ulp (or half the smallest subnormal step)."""
    self._assert_tail_zero(got, valid_rows, what)
    qtype = _qtype(method, True)
    bound = float(method.partition("@")[0].split(",")[1])
    step = float(jnp.finfo(qtype).smallest_subnormal) * bound / float(jnp.finfo(qtype).max)
    got, want = got.reshape(_NUM_SHARDS, self.ROWS, -1), want.reshape(_NUM_SHARDS, self.ROWS, -1)
    clipped = 0
    for s in range(_NUM_SHARDS):
      n = valid_rows[s]
      ref = np.clip(want[s, :n], -bound, bound)
      clipped += int(np.sum(np.abs(want[s, :n]) > bound))
      tol = 2.0 ** -(_mantissa_bits(qtype) + 1) * np.abs(ref) + 0.5 * step
      bad = np.argwhere(np.abs(got[s, :n] - ref) > tol * 1.001 + 1e-7 * bound)
      self.assertEmpty(bad, f"{what}: shard {s} (row, feature) {bad[:8].tolist()}")
    self.assertGreater(clipped, 0, "test data never exceeds the fixed bound")

  @staticmethod
  def _build_routing_pair(sizes_np, in_rows, cap_rows=None):
    """Builds sharded `[EP, EP]` fwd/rev routing tuples and local output offsets for 4 shards."""
    sizes_np = np.asarray(sizes_np, dtype=np.int32)
    eff_np = np.minimum(sizes_np, cap_rows) if cap_rows is not None else sizes_np
    if cap_rows is not None:
      # Truncate per receiver column to `cap_rows`, matching RoutedMoE._truncate_matrix semantics.
      col_cum = np.cumsum(sizes_np, axis=0)
      eff_np = np.maximum(0, np.minimum(col_cum, cap_rows) - (col_cum - sizes_np)).astype(np.int32)
    fwd_in_off = (np.cumsum(sizes_np, axis=1) - sizes_np).astype(np.int32)
    fwd_send_sz = eff_np
    fwd_out_off = (np.cumsum(eff_np, axis=0) - eff_np).astype(np.int32)
    fwd_recv_sz = eff_np.T
    rev_in_off = fwd_out_off.T
    rev_send_sz = fwd_recv_sz
    rev_out_off = fwd_in_off.T
    rev_recv_sz = fwd_send_sz
    fwd = tuple(jnp.asarray(a, jnp.int32) for a in (fwd_in_off, fwd_send_sz, fwd_out_off, fwd_recv_sz))
    rev = tuple(jnp.asarray(a, jnp.int32) for a in (rev_in_off, rev_send_sz, rev_out_off, rev_recv_sz))
    fwd_local_out_offsets = jnp.asarray(fwd_out_off.T, jnp.int32)
    bwd_local_out_offsets = jnp.asarray(fwd_in_off, jnp.int32)
    return eff_np, fwd, rev, fwd_local_out_offsets, bwd_local_out_offsets

  def _ragged_all_to_all_payloads(self, fwd_method, bwd_method, remat=False, pack_scales=False):
    """Sorted (dtype, rows, element count) of every ragged all-to-all result in the compiled bf16 fwd + bwd."""
    cache = getattr(type(self), "_payload_cache", None)
    key = (fwd_method, bwd_method, remat, pack_scales)
    if cache is not None and key in cache:
      return cache[key]
    _, routing, x, ct = self._inputs(jnp.bfloat16, False)
    fn = _ra2a_fwd_and_grad(self.mesh, "wrapper", fwd_method, bwd_method, remat=remat, pack_scales=pack_scales)
    results = _ragged_all_to_all_results(fn.lower(x, ct, *routing).compile().as_text())
    payloads = sorted((dt, dims[0], int(np.prod(dims))) for dt, dims in results)
    if cache is not None:
      cache[key] = payloads
    return payloads


@pytest.mark.tpu_only
class QuantizedA2aTpuTest(_QuantizedA2aTpuBase):
  """Unquantized parity and forward wire quantization on 4 TPU chips (XLA:CPU has no ragged-all-to-all)."""

  @parameterized.named_parameters(
      ("underfull_f32", False, jnp.float32),
      ("full_f32", True, jnp.float32),
      ("underfull_bf16", False, jnp.bfloat16),
  )
  def test_unquantized_matches_jax_bitwise(self, full, dtype):
    """Both methods '': the custom_vjp core and the public wrapper equal jax.lax.ragged_all_to_all bit for bit."""
    _, routing, x, ct, y_ref, dx_ref = self._ref(dtype, full)
    for impl in ("vjp", "wrapper"):
      y, dx = self._run(impl, "", "", x, ct, routing)
      np.testing.assert_array_equal(y, y_ref, err_msg=f"{impl} forward")
      np.testing.assert_array_equal(dx, dx_ref, err_msg=f"{impl} backward")
    self.assertGreater(float(np.max(np.abs(dx_ref))), 0.0)

  @parameterized.product(
      method=("rowwise@e4m3", "rowwise@e5m2", "block,128@e4m3", "block,128@e5m2", "block,512@e4m3", "block,512@e5m2"),
      full=(False, True),
  )
  def test_forward_quantized(self, method, full):
    """Forward wire quantized: FP8 error bound per row / block, zero tail rows, exact (unquantized) backward."""
    sizes, routing, x, ct, y_ref, dx_ref = self._ref(jnp.float32, full)
    y, dx = self._run("wrapper", method, "", x, ct, routing)
    self._assert_quantized_close(y, y_ref, sizes.sum(axis=0), method, True, jnp.float32, "forward")
    np.testing.assert_array_equal(dx, dx_ref, err_msg="unquantized backward")

  @parameterized.product(method=("fixed,8", "fixed,8@e4m3", "fixed,8@e5m2"), full=(False, True))
  def test_forward_fixed(self, method, full):
    """Forward wire with a static scale: saturates at +-bound, FP8 error bound, zero tail rows, exact backward."""
    sizes, routing, x, ct, y_ref, dx_ref = self._ref(jnp.float32, full)
    y, dx = self._run("wrapper", method, "", x, ct, routing)
    self._assert_fixed_close(y, y_ref, sizes.sum(axis=0), method, "forward")
    np.testing.assert_array_equal(dx, dx_ref, err_msg="unquantized backward")

  @parameterized.parameters("rowwise", "block,128", "block,512")
  def test_bf16_both_quantized(self, method):
    sizes, routing, x, ct, y_ref, dx_ref = self._ref(jnp.bfloat16, False)
    y, dx = self._run("wrapper", method, method, x, ct, routing)
    self._assert_quantized_close(y, y_ref, sizes.sum(axis=0), method, True, jnp.bfloat16, "forward e4m3")
    self._assert_quantized_close(dx, dx_ref, sizes.sum(axis=1), method, False, jnp.bfloat16, "backward e5m2")

  @parameterized.parameters("forward", "backward")
  def test_sent_zero_rows_round_trip_as_zero(self, leg):
    """Sent all-zero rows (e.g. masked tokens) arrive as exactly 0 with no NaN: qwix gives them scale 1."""
    sizes, routing, x, ct = self._inputs(jnp.bfloat16, False)
    zero_rows = (jnp.arange(x.shape[0]) % 3 == 0)[:, None]
    if leg == "forward":
      x, methods, valid_rows = jnp.where(zero_rows, 0, x), ("rowwise", ""), sizes.sum(axis=0)
    else:
      ct, methods, valid_rows = jnp.where(zero_rows, 0, ct), ("", "rowwise"), sizes.sum(axis=1)
    y_ref, dx_ref = self._run("jax", "", "", x, ct, routing)
    y, dx = self._run("wrapper", *methods, x, ct, routing)
    got, want = (y, y_ref) if leg == "forward" else (dx, dx_ref)
    self.assertTrue(np.all(np.isfinite(got)), f"{leg}: non-finite values")
    got3, want3 = got.reshape(_NUM_SHARDS, self.ROWS, -1), want.reshape(_NUM_SHARDS, self.ROWS, -1)
    zero_count = 0
    for s in range(_NUM_SHARDS):
      zero = np.all(want3[s, : valid_rows[s]] == 0, axis=-1)
      zero_count += int(zero.sum())
      np.testing.assert_array_equal(got3[s, : valid_rows[s]][zero], 0.0, err_msg=f"{leg}: shard {s} zero rows")
    self.assertGreater(zero_count, 0, f"{leg}: no all-zero row was sent")
    self._assert_quantized_close(got, want, valid_rows, "rowwise", leg == "forward", jnp.bfloat16, leg)


@pytest.mark.tpu_only
class QuantizedA2aBackwardTpuTest(_QuantizedA2aTpuBase):
  """Backward wire quantization on 4 TPU chips."""

  @parameterized.product(
      method=("rowwise@e4m3", "rowwise@e5m2", "block,128@e4m3", "block,128@e5m2", "block,512@e4m3", "block,512@e5m2"),
      full=(False, True),
  )
  def test_backward_quantized(self, method, full):
    """Backward wire quantized: exact forward, FP8 error bound on dx, zero dx on rows never sent."""
    sizes, routing, x, ct, y_ref, dx_ref = self._ref(jnp.float32, full)
    y, dx = self._run("wrapper", "", method, x, ct, routing)
    np.testing.assert_array_equal(y, y_ref, err_msg="unquantized forward")
    self._assert_quantized_close(dx, dx_ref, sizes.sum(axis=1), method, False, jnp.float32, "backward")

  @parameterized.product(method=("fixed,1@e5m2", "fixed,1", "fixed,0.00125@e5m2", "fixed,1@e4m3"), full=(False, True))
  def test_backward_fixed(self, method, full):
    """Static-scale backward wire: the plain cotangent clipped to +-bound, through FP8 and back (bit exact).

    The reference quantizes with qpl.quantize's static scale bound / qmax; saturated values come back as +-bound and
    the forward is exact.
    """
    sizes, routing, x, ct, y_ref, dx_ref = self._ref(jnp.float32, full)
    y, dx = self._run("wrapper", "", method, x, ct, routing)
    np.testing.assert_array_equal(y, y_ref, err_msg="unquantized forward")
    bound = float(method.partition("@")[0].split(",")[1])
    qtype = _qtype(method, False)

    @jax.jit
    def quantize_dequantize(g):
      g_q = qpl.quantize(g, qtype=qtype, channelwise_axes=(), calibration_method=f"fixed,{bound}")
      return g_q.qvalue.astype(jnp.float32) * g_q.scale

    np.testing.assert_array_equal(dx, np.asarray(quantize_dequantize(jnp.asarray(dx_ref))), err_msg="backward")
    self._assert_tail_zero(dx, sizes.sum(axis=1), "backward")
    over = np.abs(dx_ref) > bound
    self.assertGreater(int(np.sum(over)), 0, "test cotangent never exceeds the fixed bound")
    np.testing.assert_allclose(dx[over], np.sign(dx_ref[over]) * bound, rtol=1e-6, err_msg="saturation")
    self.assertLessEqual(float(np.max(np.abs(dx))), bound * (1 + 1e-6))
    self.assertGreater(float(np.max(np.abs(dx - np.clip(dx_ref, -bound, bound)))), 0.0, "backward is not quantized")


@pytest.mark.tpu_only
class QuantizedA2aVmaAndPackingTpuTest(_QuantizedA2aTpuBase):
  """`check_vma=True` tracing and packed-scale bitwise parity on 4 TPU chips."""

  @parameterized.parameters(
      ("", ""),
      ("rowwise", ""),
      ("", "rowwise"),
      ("rowwise@e5m2", "rowwise@e4m3"),
      ("rowwise", "rowwise"),
      ("block,128", "block,128"),
      ("block,128", "block,128", True),
      ("block,512", "block,512"),
      ("fixed,4", "block,128@e4m3"),
      ("fixed,4", "rowwise"),
      ("fixed,4@e5m2", ""),
      ("rowwise", "fixed,1"),
  )
  def test_check_vma(self, fwd_method, bwd_method, pack_scales=False):
    """The custom_vjp forward and backward trace under shard_map(check_vma=True) and match check_vma=False."""
    _, routing, x, ct = self._inputs(jnp.bfloat16, False)
    y_ref, dx_ref = self._run("wrapper", fwd_method, bwd_method, x, ct, routing, pack_scales=pack_scales)
    y, dx = self._run("wrapper", fwd_method, bwd_method, x, ct, routing, check_vma=True, pack_scales=pack_scales)
    np.testing.assert_array_equal(y, y_ref)
    np.testing.assert_array_equal(dx, dx_ref)

  @parameterized.product(method=("rowwise", "block,128", "block,512"), full=(False, True))
  def test_packed_scales_match_separate_scales_bitwise(self, method, full):
    """Packing the scale bytes into the value rows changes only the wire layout, not a single received bit."""
    sizes, routing, x, _ = self._inputs(jnp.bfloat16, full)
    spec = moe._parse_a2a_quant_method(method, _E4M3)  # pylint: disable=protected-access
    packed = np.asarray(_ra2a_wire_forward(self.mesh, spec, True)(x, *routing).astype(jnp.float32))
    separate = np.asarray(_ra2a_wire_forward(self.mesh, spec, False)(x, *routing).astype(jnp.float32))
    np.testing.assert_array_equal(packed, separate)
    self._assert_tail_zero(packed, sizes.sum(axis=0), "packed")
    self.assertGreater(float(np.max(np.abs(packed))), 0.0)


@pytest.mark.tpu_only
class QuantizedA2aHloTpuTest(_QuantizedA2aTpuBase):
  """Compiled HLO wire dtypes and remat behavior for `_quantized_ragged_all_to_all`."""

  _payload_cache = None

  @classmethod
  def setUpClass(cls):
    super().setUpClass()
    cls._payload_cache = {}

  @classmethod
  def tearDownClass(cls):
    cls._payload_cache = None
    super().tearDownClass()

  def test_hlo_wire_dtypes(self):
    """Unpacked: FP8 + f32 scale collectives; packed: single uint8 collective per leg; fixed: FP8 only."""
    rows, n = self.ROWS, self.ROWS * self.DIM
    base_methods = (("", ""), ("rowwise", "rowwise"), ("", "rowwise@e4m3"), ("fixed,8", ""), ("", "fixed,8"))
    got = {
        methods: self._ragged_all_to_all_payloads(*methods)
        for methods in (*base_methods, ("block,128", "block,128"), ("block,512", "block,512"))
    }
    # XLA:TPU pads each dynamic f32 scale row (<= 128 blocks) to one (1, 128) tile (512 B/row).
    scale = ("f32", rows, rows * 128)
    expected_unpacked = sorted([("f8e4m3fn", rows, n), ("f8e5m2", rows, n), scale, scale])
    self.assertEqual(got[("", "")], [("bf16", rows, n)] * 2)
    self.assertEqual(got[("rowwise", "rowwise")], expected_unpacked)
    self.assertEqual(got[("block,128", "block,128")], expected_unpacked)
    self.assertEqual(got[("block,512", "block,512")], expected_unpacked)
    self.assertEqual(got[("", "rowwise@e4m3")], sorted([("bf16", rows, n), ("f8e4m3fn", rows, n), scale]))
    # 'fixed': the FP8 values only; the static scale never crosses the wire.
    self.assertEqual(got[("fixed,8", "")], sorted([("bf16", rows, n), ("f8e4m3fn", rows, n)]))
    self.assertEqual(got[("", "fixed,8")], sorted([("bf16", rows, n), ("f8e5m2", rows, n)]))
    # pack_scales=True: one uint8 ragged all-to-all per leg with `4 * nb` scale bytes appended per row.
    for method, nb in (("rowwise", 1), ("block,128", self.DIM // 128), ("block,512", self.DIM // 512)):
      packed = self._ragged_all_to_all_payloads(method, method, pack_scales=True)
      self.assertEqual([(dt, r) for dt, r, _ in packed], [("u8", rows)] * 2, method)
      for _, _, numel in packed:
        self.assertGreaterEqual(numel, rows * (self.DIM + 4 * nb), method)

  def test_remat_adds_no_ragged_all_to_all(self):
    """The backward needs only the integer routing, so jax.checkpoint recomputes no ragged all-to-all."""
    for methods in (("", ""), ("rowwise", "rowwise"), ("fixed,8", "block,128"), ("rowwise", "fixed,8")):
      self.assertEqual(
          self._ragged_all_to_all_payloads(*methods, remat=True),
          self._ragged_all_to_all_payloads(*methods),
          f"methods={methods}",
      )
    self.assertEqual(
        self._ragged_all_to_all_payloads("block,512", "block,512", remat=True, pack_scales=True),
        self._ragged_all_to_all_payloads("block,512", "block,512", pack_scales=True),
        "packed block,512",
    )


@pytest.mark.tpu_only
class QuantizedA2aRank3TpuTest(_QuantizedA2aTpuBase):
  """Rank-3 tiling eligibility and bit-exactness on 4 TPU chips."""

  @parameterized.product(
      dim=(512, 640, 1024, 2048),
      dtype=(jnp.bfloat16, jnp.float32),
      methods=(("", ""), ("rowwise", "rowwise"), ("fixed,8", "fixed,1"), *((m, m) for m in ("block,128", "block,512"))),
  )
  def test_rank3_eligibility_and_bit_exactness(self, dim, dtype, methods):
    """Rank-3 `[M, D//lanes, lanes]` tiling activates iff `D % (sublanes * lanes) == 0` and is bit-exact with rank-2."""
    fwd_method, bwd_method = methods
    block_size = _block_size(fwd_method)
    if block_size is not None and dim % block_size != 0:
      self.skipTest(f"dim={dim} is not divisible by block size {block_size}.")
    _, routing, _, _ = self._inputs(dtype, False)
    shape = (_NUM_SHARDS * self.ROWS, dim)
    x, ct = (_spread_rows(jax.random.PRNGKey(seed), shape, dtype) for seed in (10, 11))

    def make_fn(quantize_in_2d_only=False):
      def per_shard(x_l, io, ss, oo, rs):
        output = jnp.zeros(x_l.shape, x_l.dtype)
        r = (io[0], ss[0], oo[0], rs[0])
        if quantize_in_2d_only:
          # Explicit rank-2 reference when methods are '' (jax.lax.ragged_all_to_all) or on 2D wire.
          if not fwd_method and not bwd_method:
            return jax.lax.ragged_all_to_all(x_l, output, *r, axis_name="expert")
          return moe._ra2a_maybe_quantized(  # pylint: disable=protected-access
              x_l, output, *r, "expert", moe._parse_a2a_quant_method(fwd_method, _E4M3)  # pylint: disable=protected-access
          )
        return moe._quantized_ragged_all_to_all(  # pylint: disable=protected-access
            x_l, output, *r, axis_name="expert", fwd_method=fwd_method, bwd_method=bwd_method
        )

      sharded = jax.shard_map(
          per_shard, mesh=self.mesh, in_specs=(P("expert"),) * 5, out_specs=P("expert"), check_vma=False
      )

      @jax.jit
      def fn(x_in, ct_in, *r_args):
        y, vjp = jax.vjp(lambda u: sharded(u, *r_args), x_in)
        (dx,) = vjp(ct_in.astype(y.dtype))
        return y, dx

      return fn

    fn = make_fn()
    jaxpr = jax.make_jaxpr(fn)(x, ct, *routing).jaxpr
    payload_shapes = [shape for shape in _ragged_all_to_all_shapes(jaxpr) if math.prod(shape) == self.ROWS * dim]
    msg = f"dim={dim}, dtype={dtype}, methods={methods}, shapes={payload_shapes}"
    self.assertEqual(len(payload_shapes), 2, msg)
    # Access pltpu via moe to satisfy Bazel strict_deps without adding a pallas test dep.
    info = moe.pltpu.get_tpu_info()
    sublanes, lanes = info.num_sublanes, info.num_lanes
    expected_shape = (self.ROWS, dim // lanes, lanes) if dim % (sublanes * lanes) == 0 else (self.ROWS, dim)
    self.assertEqual(set(payload_shapes), {expected_shape}, msg)

    y, dx = fn(x, ct, *routing)
    if not fwd_method and not bwd_method:
      y_ref, dx_ref = make_fn(quantize_in_2d_only=True)(x, ct, *routing)
      np.testing.assert_array_equal(np.asarray(y, np.float32), np.asarray(y_ref, np.float32))
      np.testing.assert_array_equal(np.asarray(dx, np.float32), np.asarray(dx_ref, np.float32))
    else:
      # Compare against rank-2 exactness reference (simulate rank-2 by disabling 3D tiling via mock).
      with mock.patch.object(moe, "_can_tile_ra2a_3d", return_value=False):
        y_2d, dx_2d = make_fn()(x, ct, *routing)
      np.testing.assert_array_equal(np.asarray(y, np.float32), np.asarray(y_2d, np.float32))
      np.testing.assert_array_equal(np.asarray(dx, np.float32), np.asarray(dx_2d, np.float32))


@pytest.mark.tpu_only
class QuantizedA2aRevRoutingTpuTest(_QuantizedA2aTpuBase):
  """Precomputed reverse routing and unwritten-row masking on 4 TPU chips."""

  @parameterized.product(
      methods=(("", ""), ("rowwise", "rowwise"), ("fixed,8", "fixed,1")),
      capped=(False, True),
  )
  def test_rev_routing_hlo_zero_a2a_and_no_entry_broadcasts(self, methods, capped):
    """Precomputed rev_routing + empty/mask emits 0 all-to-all, 0 ENTRY buffer broadcasts, and matches jax."""
    in_rows = self.ROWS
    out_rows = self.ROWS if not capped else self.ROWS // 2
    if capped:
      sizes_np = np.array(
          [[18, 4, 6, 8], [16, 8, 4, 4], [14, 10, 8, 6], [12, 6, 8, 10]],
          dtype=np.int32,
      )
      cap = out_rows
    else:
      sizes_np, _ = _routing(False, in_rows, seed=7)
      cap = None
    _, fwd_r, rev_r, fwd_loc_oo, bwd_loc_oo = self._build_routing_pair(sizes_np, in_rows, cap_rows=cap)
    shape_in = (_NUM_SHARDS * in_rows, self.DIM)
    shape_out = (_NUM_SHARDS * out_rows, self.DIM)
    x = _spread_rows(jax.random.PRNGKey(21), shape_in, jnp.bfloat16)
    ct = _spread_rows(jax.random.PRNGKey(22), shape_out, jnp.bfloat16)
    fwd_method, bwd_method = methods
    fwd_mode = "segments" if capped else "prefix"
    bwd_mode = "segments" if capped else "prefix"

    def per_shard_opt(x_l, io, ss, oo, rs, rio, rss, roo, rrs, f_oo, b_oo):
      output = jax.lax.empty((out_rows, self.DIM), x_l.dtype)
      return moe._quantized_ragged_all_to_all(  # pylint: disable=protected-access
          x_l,
          output,
          io[0],
          ss[0],
          oo[0],
          rs[0],
          axis_name="expert",
          fwd_method=fwd_method,
          bwd_method=bwd_method,
          rev_routing=(rio[0], rss[0], roo[0], rrs[0]),
          fwd_unwritten=fwd_mode,
          bwd_unwritten=bwd_mode,
          fwd_local_out_offsets=f_oo[0],
          bwd_local_out_offsets=b_oo[0],
      )

    def _make_fn_opt():
      sharded_opt = jax.shard_map(
          per_shard_opt, mesh=self.mesh, in_specs=(P("expert"),) * 11, out_specs=P("expert"), check_vma=True
      )

      @jax.jit
      def fn_opt(x_in, ct_in, *args):
        y, vjp = jax.vjp(lambda u: sharded_opt(u, *args), x_in)
        (dx,) = vjp(ct_in)
        return y, dx

      return fn_opt

    args = (*fwd_r, *rev_r, fwd_loc_oo, bwd_loc_oo)
    compiled = _make_fn_opt().lower(x, ct, *args).compile()
    hlo_text = compiled.as_text()

    # 0 all-to-all collectives anywhere in the HLO module (note: ragged-all-to-all must not match).
    self.assertIsNone(re.search(r"(?<!ragged-)all-to-all(?:-start)?\(", hlo_text), hlo_text)

    # 0 standalone ENTRY buffer-sized broadcasts (including FP8 scale buffers and output cotangent).
    entry_lines = []
    in_entry = False
    for line in hlo_text.splitlines():
      if line.startswith("ENTRY "):
        in_entry = True
      elif in_entry:
        entry_lines.append(line)
        if line.strip() == "}":
          break
    for line in entry_lines:
      m = re.search(r"= (\w+)\[([\d,]+)\]\S* broadcast\(", line)
      if m:
        dtype_str, dims_str = m.group(1), m.group(2)
        dims = tuple(int(d) for d in dims_str.split(","))
        if dtype_str in ("bf16", "f32", "f8e4m3fn", "f8e5m2") and dims[0] in (in_rows, out_rows):
          self.fail(f"Unexpected ENTRY buffer-sized broadcast in HLO: {line.strip()}")

    with mock.patch("jax.lax.empty", side_effect=_nan_empty) as empty_spy:
      y_opt, dx_opt = _make_fn_opt()(x, ct, *args)
    self.assertGreater(empty_spy.call_count, 0)
    self.assertTrue(bool(jnp.all(jnp.isfinite(y_opt))))
    self.assertTrue(bool(jnp.all(jnp.isfinite(dx_opt))))

    if not fwd_method and not bwd_method:
      # Bitwise match against jax.lax.ragged_all_to_all with zero-initialized buffers.
      def per_shard_jax(x_l, io, ss, oo, rs):
        output = jnp.zeros((out_rows, self.DIM), x_l.dtype)
        return jax.lax.ragged_all_to_all(x_l, output, io[0], ss[0], oo[0], rs[0], axis_name="expert")

      sharded_jax = jax.shard_map(
          per_shard_jax, mesh=self.mesh, in_specs=(P("expert"),) * 5, out_specs=P("expert"), check_vma=False
      )

      @jax.jit
      def fn_jax(x_in, ct_in, *r_args):
        y, vjp = jax.vjp(lambda u: sharded_jax(u, *r_args), x_in)
        (dx,) = vjp(ct_in)
        return y, dx

      y_ref, dx_ref = fn_jax(x, ct, *fwd_r)
      np.testing.assert_array_equal(np.asarray(y_opt, np.float32), np.asarray(y_ref, np.float32))
      np.testing.assert_array_equal(np.asarray(dx_opt, np.float32), np.asarray(dx_ref, np.float32))

  _SEG_MID = [[3, 0, 0, 5], [4, 0, 0, 2], [2, 0, 0, 4], [5, 0, 0, 3]]

  @parameterized.named_parameters(
      ("prefix_plain", "prefix", "", "", [[4, 2, 0, 3], [0, 5, 2, 1], [3, 0, 4, 0], [1, 2, 0, 6]]),
      ("segments_empty_start", "segments", "", "", [[0, 3, 2, 4], [0, 4, 0, 3], [0, 2, 5, 1], [0, 1, 3, 2]]),
      ("segments_empty_mid", "segments", "rowwise", "rowwise", [[3, 0, 0, 5], [4, 0, 0, 2], [2, 0, 0, 4], [5, 0, 0, 3]]),
      ("segments_empty_end", "segments", "fixed,8", "fixed,1", [[3, 4, 0, 0], [2, 5, 0, 0], [4, 3, 0, 0], [5, 2, 0, 0]]),
      ("segments_all_zero", "segments", "rowwise", "rowwise", [[0, 0, 0, 0]] * 4),
      ("segments_block128_unpacked", "segments", "block,128", "block,128", _SEG_MID),
      ("segments_block128_packed", "segments", "block,128", "block,128", _SEG_MID, True),
  )
  def test_unwritten_modes_nan_empty_and_check_vma(self, mode, fwd_method, bwd_method, sizes_list, pack_scales=False):
    """Prefix & segment unwritten modes are NaN-safe under _nan_empty, empty-segment safe, and check_vma=True."""
    in_rows = self.ROWS
    out_rows = self.ROWS
    sizes_np = np.array(sizes_list, dtype=np.int32)
    # Build non-contiguous segments (gaps between sends/recvs) for 'segments' mode by capping to 3 rows per dst
    # when any column exceeds 3, or keeping exact prefix for 'prefix'.
    cap = 3 if mode == "segments" and int(sizes_np.sum()) > 0 else None
    _, fwd_r, rev_r, fwd_loc_oo, bwd_loc_oo = self._build_routing_pair(sizes_np, in_rows, cap_rows=cap)
    shape = (_NUM_SHARDS * in_rows, self.DIM)
    x, ct = (_spread_rows(jax.random.PRNGKey(seed), shape, jnp.bfloat16) for seed in (30, 31))

    def per_shard(x_l, io, ss, oo, rs, rio, rss, roo, rrs, f_oo, b_oo):
      output = jax.lax.empty((out_rows, self.DIM), x_l.dtype)
      return moe._quantized_ragged_all_to_all(  # pylint: disable=protected-access
          x_l,
          output,
          io[0],
          ss[0],
          oo[0],
          rs[0],
          axis_name="expert",
          fwd_method=fwd_method,
          bwd_method=bwd_method,
          rev_routing=(rio[0], rss[0], roo[0], rrs[0]),
          fwd_unwritten=mode,
          bwd_unwritten=mode,
          fwd_local_out_offsets=f_oo[0],
          bwd_local_out_offsets=b_oo[0],
          pack_scales=pack_scales,
      )

    sharded = jax.shard_map(
        per_shard, mesh=self.mesh, in_specs=(P("expert"),) * 11, out_specs=P("expert"), check_vma=True
    )

    @jax.jit
    def fn(x_in, ct_in, *args):
      y, vjp = jax.vjp(lambda u: sharded(u, *args), x_in)
      (dx,) = vjp(ct_in)
      return y, dx

    args = (*fwd_r, *rev_r, fwd_loc_oo, bwd_loc_oo)
    with mock.patch("jax.lax.empty", side_effect=_nan_empty) as empty_spy:
      y, dx = fn(x, ct, *args)
    self.assertGreater(empty_spy.call_count, 0)
    y_np = np.asarray(y, np.float32).reshape(_NUM_SHARDS, out_rows, self.DIM)
    dx_np = np.asarray(dx, np.float32).reshape(_NUM_SHARDS, in_rows, self.DIM)
    self.assertTrue(bool(np.all(np.isfinite(y_np))))
    self.assertTrue(bool(np.all(np.isfinite(dx_np))))

    # Verify unwritten rows are exact zeros and written rows match zero-initialized caller mode.
    def per_shard_ref(x_l, io, ss, oo, rs):
      output = jnp.zeros((out_rows, self.DIM), x_l.dtype)
      return moe._quantized_ragged_all_to_all(  # pylint: disable=protected-access
          x_l, output, io[0], ss[0], oo[0], rs[0], axis_name="expert", fwd_method=fwd_method, bwd_method=bwd_method
      )

    sharded_ref = jax.shard_map(
        per_shard_ref, mesh=self.mesh, in_specs=(P("expert"),) * 5, out_specs=P("expert"), check_vma=False
    )

    @jax.jit
    def fn_ref(x_in, ct_in, *r_args):
      y_r, vjp_r = jax.vjp(lambda u: sharded_ref(u, *r_args), x_in)
      (dx_r,) = vjp_r(ct_in)
      return y_r, dx_r

    y_ref, dx_ref = fn_ref(x, ct, *fwd_r)
    np.testing.assert_array_equal(y_np, np.asarray(y_ref, np.float32).reshape(_NUM_SHARDS, out_rows, self.DIM))
    np.testing.assert_array_equal(dx_np, np.asarray(dx_ref, np.float32).reshape(_NUM_SHARDS, in_rows, self.DIM))


@pytest.mark.tpu_only
class QuantizedA2aPallasTpuTest(_QuantizedA2aTpuBase):
  """Fused Mosaic TPU Pallas quantization kernels inside `shard_map(check_vma=True)`."""

  @parameterized.product(
      method=("rowwise@e4m3", "block,128@e4m3", "block,256@e4m3", "block,512@e5m2", "fixed,8@e4m3"),
      pack_scales=(False, True),
  )
  def test_pallas_matches_jax_fallback_on_tpu(self, method, pack_scales):
    """Pallas wire matches the pure-JAX fallback under check_vma=True on spread bf16 and edge rows."""
    if method.startswith("fixed") and pack_scales:
      self.skipTest("fixed scaling has no dynamic scales to pack.")
    sizes, routing, x, _ = self._inputs(jnp.bfloat16, False)
    for s in range(_NUM_SHARDS):
      base = s * self.ROWS
      x = x.at[base].set(0.0)
      x = x.at[base + 1, :128].set(0.0)
      x = x.at[base + 2].set(jnp.asarray(1e-35, jnp.bfloat16))
    spec = moe._parse_a2a_quant_method(method, _E4M3)  # pylint: disable=protected-access
    plain = np.asarray(_ra2a_wire_forward(self.mesh, None, False, check_vma=True)(x, *routing), np.float32)
    got = np.asarray(
        _ra2a_wire_forward(self.mesh, spec, pack_scales, check_vma=True, use_pallas=True)(x, *routing), np.float32
    )
    ref = np.asarray(
        _ra2a_wire_forward(self.mesh, spec, pack_scales, check_vma=True, use_pallas=False)(x, *routing), np.float32
    )
    valid_rows = sizes.sum(axis=0)
    self.assertTrue(np.all(np.isfinite(got)))
    self._assert_tail_zero(got, valid_rows, f"pallas {method} pack={pack_scales}")

    # Received all-zero rows, all-zero 128-blocks, and FTZ 1e-35 rows must be exact 0.
    zero_row_mask = np.all(plain == 0.0, axis=-1)
    tiny_row_mask = np.all(plain == np.float32(jnp.asarray(1e-35, jnp.bfloat16)), axis=-1)
    zero_blk_mask = np.all(plain[:, :128] == 0.0, axis=-1)
    self.assertTrue(np.any(zero_row_mask))
    self.assertTrue(np.any(tiny_row_mask))
    self.assertTrue(np.any(zero_blk_mask & ~zero_row_mask))
    np.testing.assert_array_equal(got[zero_row_mask], 0.0)
    np.testing.assert_array_equal(got[tiny_row_mask], 0.0)
    np.testing.assert_array_equal(got[zero_blk_mask, :128], 0.0)

    if spec.scaling == "fixed":
      np.testing.assert_array_equal(got, ref)
      return

    if pack_scales:
      unpacked = np.asarray(
          _ra2a_wire_forward(self.mesh, spec, False, check_vma=True, use_pallas=True)(x, *routing), np.float32
      )
      np.testing.assert_array_equal(got, unpacked)

    eff = self.DIM if spec.block_size is None else spec.block_size
    nb = self.DIM // eff
    amax = np.max(np.abs(plain.reshape(-1, nb, eff)), axis=-1, keepdims=True)
    qmax = float(jnp.finfo(spec.qtype).max)
    raw_scale = amax / qmax
    bscale = np.where(raw_scale <= a2a_quant_pallas.SCALE_FLOOR_F32, 1.0, raw_scale)
    bscale = np.repeat(bscale.reshape(-1, nb), eff, axis=1)
    tol = (2.0 ** -(_mantissa_bits(spec.qtype) + 1) + 2.0**-8) * np.abs(plain) + 0.5 * float(
        jnp.finfo(spec.qtype).smallest_subnormal
    ) * bscale
    max_excess = float(np.max(np.abs(got - plain) - tol * 1.001))
    self.assertLessEqual(max_excess, 0.0, f"{method} pack={pack_scales}: max_excess={max_excess}")
    self.assertTrue(np.all(np.isfinite(ref)))
    max_fallback_excess = float(np.max(np.abs(got - ref) - 2.0 * tol * 1.001))
    self.assertLessEqual(
        max_fallback_excess,
        0.0,
        f"{method} pack={pack_scales}: max_fallback_excess={max_fallback_excess}",
    )

  @parameterized.parameters(
      ("block,128@e4m3", False),
      ("block,128@e4m3", True),
      ("rowwise@e4m3", False),
      ("fixed,8@e4m3", False),
  )
  def test_pallas_hlo_emits_tpu_custom_call(self, method, pack_scales):
    """Compiled TPU HLO lowers Pallas quantize/dequantize to `tpu_custom_call` and excludes it when off."""
    _, routing, x, _ = self._inputs(jnp.bfloat16, False)
    spec = moe._parse_a2a_quant_method(method, _E4M3)  # pylint: disable=protected-access
    fn = _ra2a_wire_forward(self.mesh, spec, pack_scales, check_vma=True, use_pallas=True)
    hlo = fn.lower(x, *routing).compile().as_text()
    self.assertIn("tpu_custom_call", hlo)
    self.assertIn("pallas_a2a_quantize", hlo)
    self.assertIn("pallas_a2a_dequantize", hlo)
    fn_off = _ra2a_wire_forward(self.mesh, spec, pack_scales, check_vma=True, use_pallas=False)
    hlo_off = fn_off.lower(x, *routing).compile().as_text()
    self.assertNotIn("pallas_a2a_", hlo_off)

  @parameterized.named_parameters(("unaligned_in", 40, 40), ("unaligned_out", 64, 40))
  def test_pallas_unaligned_rows_fallback_on_tpu(self, in_rows, out_rows):
    """Non-32-aligned input or output row counts fall back cleanly to pure-JAX without emitting Pallas calls."""
    sizes, routing = _routing(False, 40, seed=7)
    self.assertLessEqual(int(sizes.sum(axis=0).max()), out_rows)
    self.assertLessEqual(int(sizes.sum(axis=1).max()), in_rows)
    x = _spread_rows(jax.random.PRNGKey(21), (_NUM_SHARDS * in_rows, self.DIM), jnp.bfloat16)
    spec = moe._parse_a2a_quant_method("block,128@e4m3", _E4M3)  # pylint: disable=protected-access

    def _make_fn(use_pallas):
      def per_shard(x_l, io, ss, oo, rs):
        return moe._ra2a_maybe_quantized(  # pylint: disable=protected-access
            x_l,
            jnp.zeros((out_rows, self.DIM), x_l.dtype),
            io[0],
            ss[0],
            oo[0],
            rs[0],
            "expert",
            spec,
            pack_scales=False,
            use_pallas=use_pallas,
        )

      return jax.jit(
          jax.shard_map(per_shard, mesh=self.mesh, in_specs=(P("expert"),) * 5, out_specs=P("expert"), check_vma=True)
      )

    fn_auto, fn_ref = _make_fn(True), _make_fn(False)
    self.assertNotIn("pallas_a2a_", fn_auto.lower(x, *routing).compile().as_text())
    np.testing.assert_array_equal(
        np.asarray(fn_auto(x, *routing), np.float32), np.asarray(fn_ref(x, *routing), np.float32)
    )

  @parameterized.named_parameters(
      ("rowwise_unpacked", "rowwise@e4m3", "rowwise@e5m2", False),
      ("block128_unpacked", "block,128@e4m3", "block,128@e5m2", False),
      ("block128_packed", "block,128@e4m3", "block,128@e5m2", True),
      ("fixed", "fixed,8@e4m3", "fixed,8@e5m2", False),
  )
  def test_pallas_vjp_grad_matches_jax_fallback(self, fwd_method, bwd_method, pack_scales):
    """4-chip TPU `custom_vjp` forward and backward gradients match pure-JAX fallback (`check_vma=True`)."""
    _, routing, x, ct, y_plain, dx_plain = self._ref(jnp.bfloat16, False)
    y_got, dx_got = _ra2a_fwd_and_grad(
        self.mesh, "wrapper", fwd_method, bwd_method, check_vma=True, pack_scales=pack_scales, use_pallas=True
    )(x, ct, *routing)
    y_ref, dx_ref = _ra2a_fwd_and_grad(
        self.mesh, "wrapper", fwd_method, bwd_method, check_vma=True, pack_scales=pack_scales, use_pallas=False
    )(x, ct, *routing)
    y_got_np, dx_got_np = np.asarray(y_got, np.float32), np.asarray(dx_got, np.float32)
    y_ref_np, dx_ref_np = np.asarray(y_ref, np.float32), np.asarray(dx_ref, np.float32)
    self.assertTrue(np.all(np.isfinite(y_got_np)))
    self.assertTrue(np.all(np.isfinite(dx_got_np)))
    if fwd_method.startswith("fixed"):
      np.testing.assert_array_equal(y_got_np, y_ref_np)
      np.testing.assert_array_equal(dx_got_np, dx_ref_np)
      return
    for label, got_np, ref_np, plain, method, qtype in (
        ("fwd", y_got_np, y_ref_np, y_plain, fwd_method, _E4M3),
        ("bwd", dx_got_np, dx_ref_np, dx_plain, bwd_method, _E5M2),
    ):
      bs = _block_size(method) or self.DIM
      nb = self.DIM // bs
      amax = np.max(np.abs(plain.reshape(-1, nb, bs)), axis=-1, keepdims=True)
      raw_scale = amax / float(jnp.finfo(qtype).max)
      bscale = np.repeat(
          np.where(raw_scale <= a2a_quant_pallas.SCALE_FLOOR_F32, 1.0, raw_scale).reshape(-1, nb), bs, axis=1
      )
      tol = (2.0 ** -(_mantissa_bits(qtype) + 1) + 2.0**-8) * np.abs(plain) + 0.5 * float(
          jnp.finfo(qtype).smallest_subnormal
      ) * bscale
      self.assertLessEqual(float(np.max(np.abs(got_np - ref_np) - 2.0 * tol * 1.001)), 0.0, f"{label} {method}")

  def test_pallas_fori_loop_tpu_lowering(self):
    """TPU Mosaic lowers `_for_row_tiles` `lax.fori_loop` with `pl.multiple_of` (>16 row tiles)."""
    x = _spread_rows(jax.random.PRNGKey(29), (544, 256), jnp.bfloat16)
    q_got, s_got = jax.jit(lambda t: a2a_quant_pallas.pallas_a2a_quantize(t, _E4M3, block_size=128, br=544, sr=32))(x)
    y_got = jax.jit(
        lambda q, s: a2a_quant_pallas.pallas_a2a_dequantize(q, s, jnp.bfloat16, block_size=128, br=544, sr=32)
    )(q_got, s_got)
    q_ref, s_ref = _jit_quantize_rows(x, moe.A2aQuantSpec("block", _E4M3, block_size=128))
    y_ref = _jit_dequantize_rows(q_ref, s_ref, jnp.bfloat16)
    s_ref_np = np.asarray(s_ref)
    np.testing.assert_array_equal(np.asarray(s_got)[:, :2], s_ref_np)
    y_got_np = np.asarray(y_got, np.float32)
    want_np = np.asarray(x, np.float32)
    self.assertTrue(np.all(np.isfinite(y_got_np)))
    bscale = np.repeat(s_ref_np, 128, axis=1)
    tol = (2.0 ** -(_mantissa_bits(_E4M3) + 1) + 2.0**-8) * np.abs(want_np) + 0.5 * float(
        jnp.finfo(_E4M3).smallest_subnormal
    ) * bscale
    self.assertLessEqual(float(np.max(np.abs(y_got_np - want_np) - tol * 1.001)), 0.0)
    self.assertLessEqual(float(np.max(np.abs(y_got_np - np.asarray(y_ref, np.float32)) - 2.0 * tol * 1.001)), 0.0)

  def test_pallas_multigroup_tpu_parity(self):
    """Multi-scale-group (`num_blocks=129`, `scale_padded_cols=256`) unpacked and packed round-trip on TPU."""
    features_mg = 129 * 128
    x_mg = jax.random.normal(jax.random.PRNGKey(19), (32, features_mg), dtype=jnp.bfloat16)
    qm, sm = jax.jit(lambda t: a2a_quant_pallas.pallas_a2a_quantize(t, _E4M3, block_size=128, pack_scales=False))(x_mg)
    self.assertEqual(sm.shape, (32, 256))
    np.testing.assert_array_equal(np.asarray(sm)[:, 129:], 0.0)
    ym = jax.jit(
        lambda q, s: a2a_quant_pallas.pallas_a2a_dequantize(q, s, jnp.bfloat16, block_size=128, pack_scales=False)
    )(qm, sm)
    pm = jax.jit(lambda t: a2a_quant_pallas.pallas_a2a_quantize(t, _E4M3, block_size=128, pack_scales=True))(x_mg)
    self.assertEqual(pm.shape, (32, features_mg + 4 * 256))
    ym_pak = jax.jit(
        lambda p: a2a_quant_pallas.pallas_a2a_dequantize(
            p, None, jnp.bfloat16, features=features_mg, qtype=_E4M3, block_size=128, pack_scales=True
        )
    )(pm)
    np.testing.assert_array_equal(
        np.asarray(jax.lax.bitcast_convert_type(ym_pak, jnp.uint16)),
        np.asarray(jax.lax.bitcast_convert_type(ym, jnp.uint16)),
    )
    qm_ref, sm_ref = _jit_quantize_rows(x_mg, moe.A2aQuantSpec("block", _E4M3, block_size=128))
    y_ref = _jit_dequantize_rows(qm_ref, sm_ref, jnp.bfloat16)
    sm_ref_np = np.asarray(sm_ref)
    np.testing.assert_array_equal(np.asarray(sm)[:, :129], sm_ref_np)
    ym_np = np.asarray(ym, np.float32)
    want_np = np.asarray(x_mg, np.float32)
    self.assertTrue(np.all(np.isfinite(ym_np)))
    bscale = np.repeat(sm_ref_np, 128, axis=1)
    tol = (2.0 ** -(_mantissa_bits(_E4M3) + 1) + 2.0**-8) * np.abs(want_np) + 0.5 * float(
        jnp.finfo(_E4M3).smallest_subnormal
    ) * bscale
    self.assertLessEqual(float(np.max(np.abs(ym_np - np.asarray(y_ref, np.float32)) - 2.0 * tol * 1.001)), 0.0)


class _StochasticRoundingTpuBase(parameterized.TestCase):
  """Shared 4-chip TPU mesh setup for stochastic rounding tests."""

  def setUp(self):
    super().setUp()
    if jax.devices()[0].platform != "tpu":
      self.skipTest("Needs a TPU.")
    if jax.device_count() < _NUM_SHARDS:
      self.skipTest(f"Needs {_NUM_SHARDS} devices.")
    self.mesh = Mesh(np.array(jax.devices()[:_NUM_SHARDS]), ("expert",))

  def _require_hardware_sr_tpu(self):
    gen = a2a_quant_pallas._resolve_tpu_generation()  # pylint: disable=protected-access
    if gen is not None and gen < 5:
      self.skipTest(f"Hardware pltpu.stochastic_round requires TPU gen >= 5 (got gen={gen}).")


@pytest.mark.tpu_only
class StochasticRoundingKernelTpuTest(_StochasticRoundingTpuBase):
  """4-chip TPU hardware SR kernel verification (brackets, anti-CSE PRNG, fingerprint, HLO/VMA)."""

  def setUp(self):
    super().setUp()
    self._require_hardware_sr_tpu()

  @parameterized.named_parameters(
      ("rowwise_bf16_e4m3_recip", "rowwise", jnp.bfloat16, _E4M3, False, True),
      ("rowwise_f32_e5m2_packed_div", "rowwise", jnp.float32, _E5M2, True, False),
      ("block128_bf16_e4m3_recip", "block,128", jnp.bfloat16, _E4M3, False, True),
      ("block128_f32_e5m2_packed", "block,128", jnp.float32, _E5M2, True, True),
      ("block256_bf16_e4m3_packed_div", "block,256", jnp.bfloat16, _E4M3, True, False),
      ("block1024_bf16_e4m3_recip", "block,1024", jnp.bfloat16, _E4M3, False, True),
      ("block1024_f32_e5m2_packed_div", "block,1024", jnp.float32, _E5M2, True, False),
      ("fixed_bf16_e4m3", "fixed", jnp.bfloat16, _E4M3, False, True),
      ("fixed_f32_e5m2", "fixed", jnp.float32, _E5M2, False, True),
  )
  def test_pallas_sr_bracket_and_saturation(self, scaling, dtype, qtype, pack_scales, use_recip):
    """Hardware `pltpu.stochastic_round` stays inside exact FP8 brackets with zero NaN/Inf on edge rows."""
    _run_pallas_sr_case(self, scaling, dtype, qtype, pack_scales, use_recip=use_recip, interpret=False)

  @parameterized.parameters(_E4M3, _E5M2)
  def test_pallas_sr_prng_independence_anti_cse(self, qtype):
    """Verifies TPU `pltpu.prng_random_bits` is NOT CSE-merged across tiles, row tiles, blocks, chunks, or seeds."""
    qmax, val, qfn = float(jnp.finfo(qtype).max), np.float32(1.3125), a2a_quant_pallas.pallas_a2a_quantize
    p_expected = 0.5 if jnp.dtype(qtype) == jnp.dtype(_E4M3) else 0.25
    upper_bit = int(_bits(jnp.asarray(1.375 if jnp.dtype(qtype) == jnp.dtype(_E4M3) else 1.5, dtype=qtype)))
    p_eq = p_expected**2 + (1.0 - p_expected) ** 2

    def _assert_indep(label, a_bits, b_bits):
      self.assertFalse(np.array_equal(a_bits, b_bits), f"{label}: identical arrays (PRNG CSE bug!)")
      se = np.sqrt(p_eq * (1.0 - p_eq) / a_bits.size)
      self.assertLess(abs(float(np.mean(a_bits == b_bits)) - p_eq), max(6.0 * se, 0.02), label)

    def _q_bits(x_in, seed_int, **kw):
      fn = jax.jit(lambda t, sd: qfn(t, qtype, stochastic_rounding=True, sr_seed=sd, **kw)[0])
      return _bits(fn(x_in, jnp.array([seed_int], jnp.uint32)))

    x_fix = jnp.full((256, 512), val, jnp.float32)
    q_fix = jax.jit(lambda t, sd: qfn(t, qtype, bound=qmax, br=128, sr=32, stochastic_rounding=True, sr_seed=sd)[0])
    b_s0 = _bits(q_fix(x_fix, jnp.array([0], jnp.uint32)))
    np.testing.assert_array_equal(b_s0, _bits(q_fix(x_fix, jnp.array([0], jnp.uint32))))
    b_s1 = _bits(q_fix(x_fix, jnp.array([1], jnp.uint32)))
    self.assertEqual(q_fix._cache_size(), 1, "Changing sr_seed must not recompile.")  # pylint: disable=protected-access
    se_p = np.sqrt(p_expected * (1.0 - p_expected) / b_s0.size)
    self.assertLess(abs(float(np.mean(b_s0 == upper_bit)) - p_expected), 5.0 * se_p)
    b_loop = _q_bits(jnp.full((640, 512), val, jnp.float32), 11, bound=qmax, br=640, sr=32)
    b_blk = _q_bits(
        jnp.full((128, 512), val, jnp.float32).at[:, ::128].set(qmax), 29, block_size=128, br=128, sr=128, use_recip=False
    )
    b_row = _q_bits(
        jnp.full((128, 2048), val, jnp.float32).at[:, 0].set(qmax), 53, block_size=None, br=128, sr=128, use_recip=False
    )
    for label, a_bits, b_bits in (
        ("seed", b_s0, b_s1),
        ("tile", b_s0[:128], b_s0[128:]),
        ("unroll_01", b_s0[:32], b_s0[32:64]),
        ("unroll_12", b_s0[32:64], b_s0[64:96]),
        ("fori_01", b_loop[:32], b_loop[32:64]),
        ("fori_019", b_loop[:32], b_loop[608:640]),
        ("blk_01", b_blk[:, 1:128], b_blk[:, 129:256]),
        ("blk_12", b_blk[:, 129:256], b_blk[:, 257:384]),
        ("blk_23", b_blk[:, 257:384], b_blk[:, 385:512]),
        ("chunk_01", b_row[:, 1:1024], b_row[:, 1025:2048]),
    ):
      _assert_indep(label, a_bits, b_bits)

  @parameterized.product(dtype=(jnp.bfloat16, jnp.float32), qtype=(_E4M3, _E5M2))
  def test_pallas_sr_fingerprint_input_tpu_sensitivity(self, dtype, qtype):
    """In-kernel `fingerprint_input=True` varies SR bits on all 6 sample points with 0 recompiles and exact brackets."""
    br, rows, features, qmax = 128, 256, 256, float(jnp.finfo(qtype).max)
    qfn = a2a_quant_pallas.pallas_a2a_quantize
    kw = {"stochastic_rounding": True, "fingerprint_input": True}
    x, seed = jnp.full((rows, features), 1.3125, dtype=dtype), jnp.array([12345], jnp.uint32)
    q_fn = jax.jit(lambda t, sd: qfn(t, qtype, bound=qmax, br=br, sr=32, sr_seed=sd, **kw)[0])
    b0 = _bits(q_fn(x, seed))
    np.testing.assert_array_equal(b0, _bits(q_fn(x, seed)))
    p_expected = 0.5 if jnp.dtype(qtype) == jnp.dtype(_E4M3) else 0.25
    p_eq = p_expected**2 + (1.0 - p_expected) ** 2
    self.assertFalse(np.array_equal(b0[:br], b0[br:]))
    se_tile = np.sqrt(p_eq * (1.0 - p_eq) / b0[:br].size)
    self.assertLess(abs(float(np.mean(b0[:br] == b0[br:])) - p_eq), max(6.0 * se_tile, 0.02))
    fp_coords = (
        (0, 0),
        (0, 64),
        (4, 64),
        (br // 3, features // 3),
        ((2 * br) // 3, (2 * features) // 3),
        (br - 1, features - 1),
    )
    for r, c in fp_coords:
      bm = _bits(q_fn(x.at[r, c].set(jnp.asarray(2.0, dtype)), seed))
      self.assertFalse(np.array_equal(bm[1:16, 1:60], b0[1:16, 1:60]), f"({r},{c}) {dtype} {qtype}")
      self.assertLess(abs(float(np.mean(bm[1:32, 1:60] == b0[1:32, 1:60])) - p_eq), 0.08)
      np.testing.assert_array_equal(bm[br:], b0[br:])
    # Zero-padded tail with (0, 0) == 0: early (0, 64) and (4, 64) still change row-0 rounding bits.
    x_pad = jnp.zeros((rows, features), dtype=dtype).at[0, 1:64].set(1.3125)
    bp0 = _bits(q_fn(x_pad, seed))
    for r, c in ((0, 64), (4, 64)):
      bpm = _bits(q_fn(x_pad.at[r, c].set(jnp.asarray(2.0, dtype)), seed))
      self.assertFalse(np.array_equal(bpm[0, 1:64], bp0[0, 1:64]), f"zero-tail ({r},{c}) {dtype} {qtype}")
    self.assertEqual(q_fn._cache_size(), 1, "Input variation must not recompile.")  # pylint: disable=protected-access
    x_sp = _spread_rows(jax.random.PRNGKey(131), (rows, features), dtype)
    x_sp = x_sp.at[0].set(0.0).at[1].set(jnp.asarray(1e-35, dtype))
    pack = jnp.dtype(dtype) == jnp.dtype(jnp.float32)
    out = jax.jit(lambda t, sd: qfn(t, qtype, block_size=128, pack_scales=pack, use_recip=False, sr_seed=sd, **kw))(
        x_sp, seed
    )
    qf = jax.lax.bitcast_convert_type(out[:, :features], qtype) if pack else out[0]
    _assert_sr_in_brackets(self, qf, x_sp, qtype, block_size=128, use_recip=False)
    np.testing.assert_array_equal(np.asarray(qf, np.float32)[:2], 0.0)

  def test_pallas_sr_hlo_and_vma(self):
    """Compiled SR HLO has 0 HBM RNG ops, <= RTNE `bf16` copy relayouts, expected wires, and clean `check_vma=True`."""
    rows, dim, sp = 64, 1024, P("expert")
    qfn = a2a_quant_pallas.pallas_a2a_quantize
    _, routing = _routing(full=False, rows_per_shard=rows, seed=7)
    x = jnp.ones((_NUM_SHARDS * rows, dim), jnp.bfloat16)
    cases = (
        ("rowwise@e4m3_sr", False),
        ("block,128@e4m3_sr", False),
        ("block,128@e4m3_sr", True),
        ("fixed,4.0@e4m3_sr", False),
    )
    for method, pack in cases:
      spec = moe._parse_a2a_quant_method(method, _E4M3)  # pylint: disable=protected-access
      fn = _ra2a_wire_forward(self.mesh, spec, pack, check_vma=True, use_pallas=True)
      hlo = fn.lower(x, *routing).compile().as_text()
      self.assertIn("tpu_custom_call", hlo, method)
      self.assertIn("_sr", hlo, method)
      for bad in ("rng-bit-generator", "threefry", "philox"):
        self.assertNotIn(bad, hlo.lower(), f"Unexpected HBM RNG {bad!r} for {method} pack={pack}")
      payloads = sorted((dt, dims[0], int(np.prod(dims))) for dt, dims in _ragged_all_to_all_results(hlo))
      if pack:
        self.assertLen(payloads, 1)
        self.assertEqual(payloads[0][:2], ("u8", rows))
        self.assertGreaterEqual(payloads[0][2], rows * a2a_quant_pallas.packed_row_width(dim, dim // 128))
      elif method.startswith("fixed"):
        self.assertEqual(payloads, [("f8e4m3fn", rows, rows * dim)])
      else:
        self.assertEqual(payloads, sorted([("f8e4m3fn", rows, rows * dim), ("f32", rows, rows * 128)]))

    # Transposed input adds 0 extra `bf16` copy relayouts vs RTNE.
    x_t = jnp.ones((_NUM_SHARDS, dim, 128), jnp.bfloat16)
    _, routing_t = _routing(full=False, rows_per_shard=128, seed=7)

    def _bf16_copies(method: str) -> int:
      spec = moe._parse_a2a_quant_method(method, _E4M3)  # pylint: disable=protected-access
      ra2a = moe._ra2a_maybe_quantized  # pylint: disable=protected-access

      def per_shard(a, io, ss, oo, rs):
        x2 = jnp.swapaxes(a, 1, 2).reshape(-1, dim)
        return ra2a(
            x2, jnp.zeros_like(x2), io[0], ss[0], oo[0], rs[0], "expert", spec, pack_scales=False, use_pallas=True
        )

      fn = jax.jit(jax.shard_map(per_shard, mesh=self.mesh, in_specs=(sp,) * 5, out_specs=sp, check_vma=True))
      return sum(
          1 for ln in fn.lower(x_t, *routing_t).compile().as_text().splitlines() if " = bf16[" in ln and " copy(" in ln
      )

    rtne_copies = _bf16_copies("block,128@e4m3")
    self.assertLessEqual(_bf16_copies("block,128@e4m3_sr"), rtne_copies)
    self.assertLessEqual(_bf16_copies("rowwise@e4m3_sr"), rtne_copies)

    # 2-D `(data, expert)` mesh check_vma=True: replicated `x` + varying `_sr_axis_seed` yields distinct shards.
    mesh_2d = Mesh(np.array(jax.devices()[:4]).reshape(2, 2), ("data", "expert"))
    x_rep = _spread_rows(jax.random.PRNGKey(137), (2 * rows, 512), jnp.bfloat16).reshape(2, rows, 512)
    axis_seed = moe._sr_axis_seed  # pylint: disable=protected-access
    rep_kw = {"block_size": 128, "stochastic_rounding": True, "fingerprint_input": True}

    def _rep(a):
      return qfn(a[0], _E4M3, sr_seed=axis_seed(axis_name="expert"), **rep_kw)[0][None, None, ...]

    out_rep = jax.jit(
        jax.shard_map(_rep, mesh=mesh_2d, in_specs=P("data"), out_specs=P("data", "expert"), check_vma=True)
    )(x_rep)
    self.assertEqual(out_rep.shape, (2, 2, rows, 512))
    self.assertTrue(np.all(np.isfinite(np.asarray(out_rep, np.float32))))
    self.assertFalse(np.array_equal(_bits(out_rep[:, 0]), _bits(out_rep[:, 1])))

    # Invariant `sr_seed` inside `shard_map(check_vma=True)` across all 3 scaling paths.
    x_3d = _spread_rows(jax.random.PRNGKey(139), (_NUM_SHARDS * rows, dim), jnp.bfloat16).reshape(_NUM_SHARDS, rows, dim)
    inv_seed = jnp.array([42], jnp.uint32)
    for method in ("rowwise@e4m3_sr", "block,128@e4m3_sr", "fixed,4.0@e5m2_sr"):
      blk = 128 if method.startswith("block") else None
      bnd = 4.0 if method.startswith("fixed") else None

      def _inv(a, m=method, b=blk, d=bnd):
        return qfn(a[0], _qtype(m, False), block_size=b, bound=d, stochastic_rounding=True, sr_seed=inv_seed)[0][None]

      q_inv = jax.jit(jax.shard_map(_inv, mesh=self.mesh, in_specs=sp, out_specs=sp, check_vma=True))(x_3d)
      self.assertTrue(np.all(np.isfinite(np.asarray(q_inv, np.float32))), method)


@pytest.mark.tpu_only
class StochasticRoundingMonteCarloTpuTest(_StochasticRoundingTpuBase):
  """2000-seed TPU Monte Carlo unbiasedness tests for hardware `pltpu.stochastic_round`."""

  def setUp(self):
    super().setUp()
    self._require_hardware_sr_tpu()

  @parameterized.named_parameters(
      ("rowwise_e4m3", "rowwise", _E4M3, False),
      ("rowwise_e5m2", "rowwise", _E5M2, False),
      ("block128_e4m3", "block,128", _E4M3, False),
      ("block128_e5m2", "block,128", _E5M2, False),
      ("fixed_e4m3", "fixed", _E4M3, False),
      ("fixed_e5m2", "fixed", _E5M2, False),
      ("block128_e4m3_fp", "block,128", _E4M3, True),
  )
  def test_pallas_sr_monte_carlo_unbiased(self, scaling, qtype, fingerprint_input):
    """2000-seed TPU Monte Carlo (`eff_n=64000`) validates unbiased `pltpu.stochastic_round` on mixed values."""
    rows, features, n_trials, qmax = 32, 256, 2000, float(jnp.finfo(qtype).max)
    qfn, dqfn = a2a_quant_pallas.pallas_a2a_quantize, a2a_quant_pallas.pallas_a2a_dequantize
    vals_1d = np.linspace(-12.3, 12.3, features, dtype=np.float32)
    vals_1d[1:9] = [5e-4, -5e-4, 1e-3, -1e-3, 1e-2, -1e-2, 0.13, -0.13]
    vals_1d[9:16] = [0.37, 1.3125, -1.3125, 2.6, 5.7, 19.3, -41.7]
    vals_1d[0], vals_1d[128] = qmax, qmax
    x = jnp.broadcast_to(jnp.asarray(vals_1d), (rows, features))
    blk = None if scaling == "rowwise" else 128
    dyn_kw = {"block_size": blk, "use_recip": False, "stochastic_rounding": True, "fingerprint_input": fingerprint_input}

    @jax.jit
    def run_mc(x_in):
      def body(i, acc):
        sd = (i + jnp.uint32(100)).reshape((1,))
        if scaling == "fixed":
          dq = qfn(x_in, qtype, bound=qmax, stochastic_rounding=True, sr_seed=sd)[0].astype(jnp.float32)
        else:
          q, s_pad = qfn(x_in, qtype, sr_seed=sd, **dyn_kw)
          dq = dqfn(q, s_pad, jnp.float32, block_size=blk)
        return acc + (dq - x_in)

      return jax.lax.fori_loop(0, n_trials, body, jnp.zeros((rows, features), jnp.float32)) / float(n_trials)

    col_bias = np.mean(np.asarray(run_mc(x), np.float64), axis=0)
    _assert_mc_unbiased(self, col_bias, vals_1d, qtype, n_trials * rows, max_mean_z=1.15)


@pytest.mark.tpu_only
class StochasticRoundingRa2aTpuTest(_StochasticRoundingTpuBase):
  """4-chip TPU `ragged_all_to_all` SR tests (hardware SR on v5+, software SR fallback on v4)."""

  _ref_cache: dict[bool, tuple] = {}

  @classmethod
  def setUpClass(cls):
    super().setUpClass()
    cls._ref_cache = {}

  @classmethod
  def tearDownClass(cls):
    cls._ref_cache.clear()
    super().tearDownClass()

  def _sr_inputs(self, method, shape, seed):
    if method.startswith("fixed"):
      x = (jax.random.normal(jax.random.PRNGKey(seed), shape, jnp.float32) * 4.0).astype(jnp.bfloat16)
      ct = (jax.random.normal(jax.random.PRNGKey(seed + 1), shape, jnp.float32) * 4.0).astype(jnp.bfloat16)
      return x, ct
    return _spread_rows(jax.random.PRNGKey(seed), shape, jnp.bfloat16), _spread_rows(
        jax.random.PRNGKey(seed + 1), shape, jnp.bfloat16
    )

  def _cached_unquantized_ref(self, is_fixed: bool):
    """Returns cached `(routing, x, ct, y_ref, dx_ref)` for the unquantized TPU reference."""
    cache = type(self)._ref_cache
    assert isinstance(cache, dict)
    if is_fixed not in cache:
      rows, dim = 64, 1024
      _, routing = _routing(full=True, rows_per_shard=rows, seed=91)
      x, ct = self._sr_inputs("fixed" if is_fixed else "rowwise", (_NUM_SHARDS * rows, dim), seed=92)
      # Plain jax.lax.ragged_all_to_all runs with check_vma=False because JAX <= 0.12.0.1 dropped `operand`'s VMA
      # in ragged_all_to_all abstract eval (triggering `pvary -> psum_invariant` in backward; fixed in jax-v0.12.1).
      y_ref, dx_ref = _ra2a_fwd_and_grad(self.mesh, "jax", "", "", check_vma=False)(x, ct, *routing)
      cache[is_fixed] = (
          routing,
          x,
          ct,
          np.asarray(y_ref, np.float32),
          np.asarray(dx_ref, np.float32),
      )
    return cache[is_fixed]

  @parameterized.parameters(
      ("rowwise@e4m3_sr", False), ("block,128@e4m3_sr", False), ("block,128@e5m2_sr", True), ("fixed,64@e4m3_sr", False)
  )
  def test_ra2a_sr_check_vma(self, method, pack_scales):
    """`_quantized_ragged_all_to_all` forward + backward runs cleanly with SR under `check_vma=True`."""
    routing, x, ct, y_ref, dx_ref = self._cached_unquantized_ref(method.startswith("fixed"))
    y, dx = _ra2a_fwd_and_grad(self.mesh, "wrapper", method, method, check_vma=True, pack_scales=pack_scales)(
        x, ct, *routing
    )
    self.assertEqual((y.dtype, dx.dtype), (jnp.bfloat16, jnp.bfloat16))
    self.assertTrue(np.all(np.isfinite(np.asarray(y, np.float32))) and np.all(np.isfinite(np.asarray(dx, np.float32))))
    tol = 0.25 if method.endswith("e5m2_sr") else 0.15
    self.assertLess(_rel_err(y, y_ref), tol)
    self.assertLess(_rel_err(dx, dx_ref), tol)

  @parameterized.parameters(
      ("rowwise@e4m3_sr", False), ("block,128@e4m3_sr", False), ("block,128@e5m2_sr", True), ("fixed,64@e4m3_sr", False)
  )
  def test_ra2a_sr_unwritten_prefix_3d_tiling(self, method, pack_scales):
    """SR works with `unwritten_mode='prefix'`, `D=1024` 3D tiling, `_nan_empty`, and `check_vma=True`."""
    rows, dim, sp = 64, 1024, P("expert")
    sizes_np, _ = _routing(full=False, rows_per_shard=rows, seed=95)
    # pylint: disable-next=protected-access
    _, fwd_r, rev_r, fwd_loc_oo, bwd_loc_oo = _QuantizedA2aTpuBase._build_routing_pair(sizes_np, rows)
    x, ct = self._sr_inputs(method, (_NUM_SHARDS * rows, dim), seed=96)
    qra2a = moe._quantized_ragged_all_to_all  # pylint: disable=protected-access
    sr_kw = {
        "axis_name": "expert",
        "fwd_method": method,
        "bwd_method": method,
        "fwd_unwritten": "prefix",
        "bwd_unwritten": "prefix",
        "pack_scales": pack_scales,
    }

    def per_shard(x_l, io, ss, oo, rs, rio, rss, roo, rrs, f_oo, b_oo):
      out = jax.lax.empty((rows, dim), x_l.dtype)
      rev = (rio[0], rss[0], roo[0], rrs[0])
      return qra2a(
          x_l,
          out,
          io[0],
          ss[0],
          oo[0],
          rs[0],
          rev_routing=rev,
          fwd_local_out_offsets=f_oo[0],
          bwd_local_out_offsets=b_oo[0],
          **sr_kw,
      )

    def _make_fn():
      sharded = jax.shard_map(per_shard, mesh=self.mesh, in_specs=(sp,) * 11, out_specs=sp, check_vma=True)

      @jax.jit
      def fn(x_in, ct_in, *args):
        y, vjp = jax.vjp(lambda u: sharded(u, *args), x_in)
        return y, vjp(ct_in)[0]

      return fn

    args = (*fwd_r, *rev_r, fwd_loc_oo, bwd_loc_oo)
    if not pack_scales:
      self.assertIn(f"tensor<{rows}x{dim // 128}x128x", _make_fn().lower(x, ct, *args).as_text())
    with mock.patch("jax.lax.empty", side_effect=_nan_empty) as empty_spy:
      y, dx = _make_fn()(x, ct, *args)
    self.assertGreater(empty_spy.call_count, 0)
    y_np, dx_np = np.asarray(y, np.float32).reshape(_NUM_SHARDS, rows, dim), np.asarray(dx, np.float32).reshape(
        _NUM_SHARDS, rows, dim
    )
    self.assertTrue(np.all(np.isfinite(y_np)) and np.all(np.isfinite(dx_np)))
    for s in range(_NUM_SHARDS):
      np.testing.assert_array_equal(y_np[s, int(sizes_np.sum(axis=0)[s]) :], 0.0)
      np.testing.assert_array_equal(dx_np[s, int(sizes_np.sum(axis=1)[s]) :], 0.0)


def _nan_empty(shape, dtype, **kwargs):
  """Stand-in for `jax.lax.empty` that makes uninitialized memory visible as NaN (0xFF for packed uint8)."""
  del kwargs
  if jnp.issubdtype(dtype, jnp.floating):
    return jnp.full(shape, jnp.nan, dtype=dtype)
  return jnp.full(shape, 0xFF, dtype=dtype)


class _MoeRun:
  """One linen RoutedMoE (qwix-quantized if `cfg.quantization`) and its inputs, on shared parameters.

  Everything runs with NaN-filled `jax.lax.empty`.
  """

  def __init__(self, cfg, variables=None, sigma=1.0):
    self.cfg = cfg
    self.mesh = Mesh(maxtext_utils.create_device_mesh(cfg), cfg.mesh_axes)
    self.model = nnx_wrappers.to_linen(
        moe.RoutedMoE,
        name="MoeBlock",
        metadata_fn=variable_to_logically_partitioned,
        abstract_init=False,
        config=cfg,
        num_experts=cfg.num_experts,
        num_experts_per_tok=cfg.num_experts_per_tok,
        mesh=self.mesh,
        kernel_init=nd_dense_init(1.0, "fan_in", "truncated_normal"),
        kernel_axes=("embed", "mlp"),
        intermediate_dim=cfg.moe_mlp_dim,
        dtype=cfg.dtype,
        weight_dtype=cfg.weight_dtype,
    )
    if cfg.quantization:
      rule = qwix.QtRule(
          module_path=".*",
          weight_qtype=_E4M3,
          act_qtype=_E4M3,
          bwd_qtype=_E5M2,
          weight_calibration_method=cfg.weight_quantization_calibration_method,
          act_calibration_method=cfg.act_quantization_calibration_method,
          bwd_calibration_method=cfg.bwd_quantization_calibration_method,
          op_names=("gmm", "ragged_dot"),
      )
      self.model = qwix.quantize_model(self.model, qwix.QtProvider([rule]))
    shape = (cfg.per_device_batch_size * jax.device_count(), cfg.max_target_length, cfg.base_emb_dim)
    # Token magnitudes spread over ~e^(+-2 sigma): a row paired with another token's scale gives an O(1) error.
    x = jax.random.normal(jax.random.PRNGKey(3), shape)
    self.x = (x * jnp.exp(sigma * jax.random.normal(jax.random.PRNGKey(4), (*shape[:2], 1)))).astype(cfg.dtype)
    with self.context():
      rngs = {"params": jax.random.PRNGKey(5), "dropout": jax.random.PRNGKey(5)}
      self.variables = variables or linen_wrappers.init_variables(self.model, rngs)

  @contextlib.contextmanager
  def context(self):
    with contextlib.ExitStack() as stack:
      for cm in (jax.set_mesh(self.mesh), nn_partitioning.axis_rules(self.cfg.logical_axis_rules)):
        stack.enter_context(cm)
      stack.enter_context(mock.patch("jax.lax.empty", side_effect=_nan_empty))
      yield

  def loss_fn(self, params, x):
    out, lb_loss, _ = self.model.apply({"params": params}, x)
    loss = jnp.mean(out.astype(jnp.float32) ** 2)
    return (loss if lb_loss is None else loss + lb_loss.astype(jnp.float32)), out

  def run(self):
    """(loss, out, {'params', 'inputs'} grads) as float32 numpy."""
    # The input gradient is the only one leg 4 (dispatch backward) reaches.
    step = jax.jit(jax.value_and_grad(self.loss_fn, (0, 1), has_aux=True))
    with self.context():
      (loss, out), (grads, x_grad) = step(self.variables["params"], self.x)
    to_np = lambda a: np.asarray(a, np.float32)  # pylint: disable=unnecessary-lambda-assignment
    return to_np(loss), to_np(out), jax.tree_util.tree_map(to_np, {"params": grads, "inputs": x_grad})


def _rel_err(got, want):
  got, want = np.asarray(got, np.float32), np.asarray(want, np.float32)
  return float(np.linalg.norm(got - want) / max(np.linalg.norm(want), 1e-30))


def _grad_errs(grads, grads_ref):
  return {
      jax.tree_util.keystr(path): _rel_err(g, g_ref)
      for (path, g), g_ref in zip(
          jax.tree_util.tree_leaves_with_path(grads), jax.tree_util.tree_leaves(grads_ref), strict=True
      )
  }


def _case(name, knobs, gmm_v2=False, ragged_sort=True, **overrides):
  """A RoutedMoE test case; `use_ragged_sort=True` (the production path) is primary, the XLA sort secondary."""
  return {
      "testcase_name": f"{'gmm_v2_' if gmm_v2 else ''}{name}_{'ragged' if ragged_sort else 'xla'}_sort",
      "knobs": knobs,
      "gmm_v2": gmm_v2,
      "overrides": {"use_ragged_sort": ragged_sort, **overrides},
  }


_ROWWISE_ALL = dict.fromkeys(_FWD_KNOBS + _BWD_KNOBS, "rowwise")
_BLOCK128_ALL = dict.fromkeys(_FWD_KNOBS + _BWD_KNOBS, "block,128")
_BLOCK128_SR_ALL = {
    **dict.fromkeys(_FWD_KNOBS, "block,128@e4m3_sr"),
    **dict.fromkeys(_BWD_KNOBS, "block,128@e5m2_sr"),
}
_BLOCK512_ALL = dict.fromkeys(_FWD_KNOBS + _BWD_KNOBS, "block,512")
_ROWWISE_BWD = dict.fromkeys(_BWD_KNOBS, "rowwise")
# Combine bound matches the 16x larger `wo` scale after PR #6986 (fan_in 16384 -> 64 on deepseek3-tiny).
_FIXED_FWD = {_LEG1: "fixed,64", "moe_quantize_combine_fwd_method": "fixed,1024@e5m2"}
_DROPLESS = {"ragged_buffer_factor": 1.0, "moe_dropless_fallback": "layer"}
_MOE_CASES = (
    # Plain gmms (deepseek3-tiny, float32) with XLA sort; also covers check_vma, which ragged sort does not support yet.
    _case("rowwise_all_check_vma", _ROWWISE_ALL, ragged_sort=False, check_vma=True),
    _case("block128_all_check_vma", _BLOCK128_ALL, ragged_sort=False, check_vma=True, base_emb_dim=512),
    _case("block128_sr_all_check_vma", _BLOCK128_SR_ALL, ragged_sort=False, check_vma=True, base_emb_dim=512),
    # qwix fp8_full tokamax gmm_v2 (Mixtral, bf16): leg 1 is dequantized after the collective and quantized again.
    _case("rowwise_leg1", {_LEG1: "rowwise"}, True),
    _case("fixed_leg1", {_LEG1: "fixed,64"}, True),
    _case("block128_leg1", {_LEG1: "block,128"}, True),
)
# ragged_gather_reduce_v2 requires num_simd_lanes >= 16 (num_row_partitions=16) for these use_ragged_sort=True cases
# (fails on 8-lane TPU v6e).
_MOE_TPU7X_CASES = (
    _case("rowwise_all_dropless_fallback_layer", _ROWWISE_ALL, **_DROPLESS),
    # Legs 3 and 4 only: the forward must stay bit-exact.
    _case("rowwise_bwd", _ROWWISE_BWD),
    _case("fixed_fwd_rowwise_bwd_dropless_fallback_layer", {**_FIXED_FWD, **_ROWWISE_BWD}, **_DROPLESS),
    _case("block128_all_dropless_fallback_layer", _BLOCK128_ALL, **_DROPLESS),
    _case("block128_sr_all_dropless_fallback_layer", _BLOCK128_SR_ALL, **_DROPLESS),
    _case("block128_all_packed", {**_BLOCK128_ALL, "moe_quantize_a2a_pack_scales": True}),
    _case("block512_all_dropless_fallback_layer", _BLOCK512_ALL, **_DROPLESS),
)


class _QuantizedA2aRoutedMoETpuBase(parameterized.TestCase):
  """Shared setup and unquantized baseline cache for full RoutedMoE quantized ragged all-to-all TPU tests."""

  _ref_cache = None

  @classmethod
  def setUpClass(cls):
    super().setUpClass()
    cls._ref_cache = {}

  @classmethod
  def tearDownClass(cls):
    cls._ref_cache = None
    super().tearDownClass()

  def setUp(self):
    super().setUp()
    if jax.devices()[0].platform != "tpu":
      self.skipTest("The ragged all-to-all path needs a TPU.")
    if jax.device_count() % _NUM_SHARDS:
      self.skipTest(f"Needs a multiple of {_NUM_SHARDS} devices for expert parallelism {_NUM_SHARDS}.")

  def _assert_close_to_unquantized(self, knobs, gmm_v2, overrides):
    """Asserts a quantized RoutedMoE run is finite and close to its cached unquantized reference."""
    name = self._testMethodName
    overrides = {"ici_expert_parallelism": _NUM_SHARDS, **overrides}
    # gmm_v2 'fixed,64' needs tokens inside its bound; 'rowwise' needs spread magnitudes to catch scale/row mix-ups.
    sigma = (0.0 if knobs.get(_LEG1, "").startswith("fixed") else 2.0) if gmm_v2 else 1.0
    cache = type(self)._ref_cache
    assert cache is not None
    key = (gmm_v2, sigma, tuple(sorted(overrides.items())))
    if key not in cache:
      off = _MoeRun(_config(f"qa2a_moe_ref_{len(cache)}", gmm_v2, **overrides), sigma=sigma)
      cache[key] = (off.variables, *off.run())
    variables, loss_ref, out_ref, grads_ref = cache[key]
    runs = {"on": _MoeRun(_config(f"{name}_on", gmm_v2, **overrides, **knobs), variables, sigma).run()}
    for label, (loss, out, grads) in runs.items():
      out_err = _rel_err(out, out_ref)
      grad_errs = _grad_errs(grads, grads_ref)
      print(f"[{name}] {label}: out rel err {out_err:.4e}; loss {loss_ref} -> {loss}; grad rel errs {grad_errs}")
      self.assertTrue(np.isfinite(loss), f"{label}: loss={loss}")
      self.assertTrue(np.all(np.isfinite(out)), f"{label}: non-finite MoE output")
      for path, g in jax.tree_util.tree_leaves_with_path(grads):
        self.assertTrue(np.all(np.isfinite(g)), f"{label}: non-finite gradient at {jax.tree_util.keystr(path)}")
      if any(knobs.get(k) for k in _FWD_KNOBS):
        self.assertGreater(out_err, 0.0, f"{label}: forward knob had no effect")
      else:
        np.testing.assert_array_equal(out, out_ref, err_msg="Backward-only knobs changed the forward.")
      self.assertLess(out_err, 0.08, label)
      self.assertLess(abs(float(loss) - float(loss_ref)), 0.08 * abs(float(loss_ref)) + 1e-6, label)
      self.assertGreater(max(grad_errs.values()), 0.0, f"{label}: knobs had no effect on the gradients")
      for path, err in grad_errs.items():
        self.assertLess(err, 0.22 if gmm_v2 else 0.15, f"{label}: grad rel err {err} at {path}")


@pytest.mark.tpu_only
class QuantizedA2aRoutedMoETpuTest(_QuantizedA2aRoutedMoETpuBase):
  """Full RoutedMoE (ring of experts off, EP=4) with quantized ragged all-to-all legs, vs all knobs off."""

  @parameterized.named_parameters(*_MOE_CASES)
  def test_close_to_unquantized(self, knobs, gmm_v2, overrides):
    """Finite and close to knobs off, on shared parameters and inputs, with NaN-filled jax.lax.empty."""
    self._assert_close_to_unquantized(knobs, gmm_v2, overrides)

  @parameterized.named_parameters(
      ("dispatch", {_LEG1: "rowwise"}),
      ("combine", {"moe_quantize_combine_fwd_method": "rowwise"}),
  )
  def test_pallas_fallback_suppresses_custom_calls(self, knobs):
    """`moe_quantize_a2a_pallas_fallback=True` suppresses Pallas custom calls on dispatch and combine."""
    base = {"ici_expert_parallelism": _NUM_SHARDS, "use_ragged_sort": False, "check_vma": True, "base_emb_dim": 512}
    on = _MoeRun(_config(f"{self._testMethodName}_default", **base, **knobs))
    with on.context():
      hlo_on = (
          jax.jit(jax.value_and_grad(on.loss_fn, (0, 1), has_aux=True))
          .lower(on.variables["params"], on.x)
          .compile()
          .as_text()
      )
    self.assertIn("pallas_a2a_quantize", hlo_on)
    self.assertIn("pallas_a2a_dequantize", hlo_on)
    off = _MoeRun(
        _config(f"{self._testMethodName}_fb", **base, **knobs, moe_quantize_a2a_pallas_fallback=True),
        variables=on.variables,
    )
    with off.context():
      hlo_off = (
          jax.jit(jax.value_and_grad(off.loss_fn, (0, 1), has_aux=True))
          .lower(off.variables["params"], off.x)
          .compile()
          .as_text()
      )
    self.assertNotIn("pallas_a2a_", hlo_off)


@pytest.mark.tpu_only
@pytest.mark.tpu7x_only
class QuantizedA2aRoutedMoETpu7xTest(_QuantizedA2aRoutedMoETpuBase):
  """RoutedMoE `use_ragged_sort=True` cases requiring `num_simd_lanes >= 16` (fails on 8-lane TPU v6e)."""

  @parameterized.named_parameters(*_MOE_TPU7X_CASES)
  def test_close_to_unquantized(self, knobs, gmm_v2, overrides):
    """Finite and close to knobs off, on shared parameters and inputs, with NaN-filled jax.lax.empty."""
    self._assert_close_to_unquantized(knobs, gmm_v2, overrides)


if __name__ == "__main__":
  absltest.main()
