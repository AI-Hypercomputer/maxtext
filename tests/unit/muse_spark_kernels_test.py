# Copyright 2023–2026 Google LLC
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

"""Unit tests for the Muse Spark expert-parallel dispatch and fused post-expert norm kernels."""

from __future__ import annotations

import dataclasses
import os
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import jax
from jax.experimental import topologies
import jax.numpy as jnp
import numpy as np
import pytest

from maxtext.kernels.ragged import muse_spark_post_expert_norm
from maxtext.kernels.ragged import ragged_sort_tc


def _input_scaled_rms_norm(x: jax.Array, scale: jax.Array, epsilon: float) -> jax.Array:
  """`RMSNorm((1 + scale) * x)` computed in float32 with the scaled input rounded to `x.dtype` first."""
  if jnp.dtype(scale.dtype) == jnp.bfloat16:
    scale_f32 = jax.lax.reduce_precision(1.0 + scale.astype(jnp.float32), 8, 7)
  else:
    scale_f32 = (jnp.asarray(1.0, dtype=scale.dtype) + scale).astype(jnp.float32)
  scaled = (x.astype(jnp.float32) * scale_f32).astype(x.dtype).astype(jnp.float32)
  mean2 = jnp.mean(jnp.square(scaled), axis=-1, keepdims=True)
  return (scaled * jax.lax.rsqrt(mean2 + epsilon)).astype(x.dtype)


def _reference_local_moe_shard(
    ep_x: jax.Array,
    ep_expert_ids: jax.Array,
    ep_weights: jax.Array,
    scale: jax.Array,
    *,
    expert_start: int,
    num_local_experts: int,
    topk: int,
    buffer_size: int,
    ep_valid: jax.Array | None = None,
    epsilon: float = 1e-8,
):
  """Plain-JAX reference of one expert-parallel shard: truncated dispatch, norm and float32 combine."""
  ep_tokens, dim = ep_x.shape
  flat_ids = ep_expert_ids.reshape(-1).astype(jnp.int32)
  local_ids = flat_ids - expert_start
  is_local = (local_ids >= 0) & (local_ids < num_local_experts)
  if ep_valid is not None:
    is_local = is_local & ep_valid.reshape(-1).astype(jnp.bool_)
  bucket_ids = jnp.where(is_local, local_ids, num_local_experts)
  perm = jnp.argsort(bucket_ids, stable=True).astype(jnp.int32)
  raw_group_sizes = jnp.bincount(bucket_ids, length=num_local_experts + 1)[:num_local_experts].astype(jnp.int32)
  cum_groups = jnp.minimum(jnp.cumsum(raw_group_sizes, dtype=jnp.int32), buffer_size)
  group_sizes = jnp.concatenate([cum_groups[:1], cum_groups[1:] - cum_groups[:-1]]).astype(jnp.int32)
  count = cum_groups[-1]

  slot_ids = perm[:buffer_size]
  valid = jnp.arange(buffer_size, dtype=jnp.int32) < count
  tok_ids = jnp.where(valid, slot_ids // topk, 0)
  # Gather in float32 so the VJP accumulates a token's top-k duplicates in float32, as the gather-reduce kernel does.
  x_sorted = jnp.where(valid[:, None], ep_x.astype(jnp.float32)[tok_ids].astype(ep_x.dtype), jnp.zeros((), ep_x.dtype))
  # An elementwise nonlinearity stands in for the expert MLP.
  expert_out = jnp.tanh(x_sorted.astype(jnp.float32) * 1.25).astype(ep_x.dtype)
  expert_out = jnp.where(valid[:, None], expert_out, jnp.zeros((), ep_x.dtype))
  normed = _input_scaled_rms_norm(expert_out, scale, epsilon)
  w_flat = ep_weights.reshape(-1).astype(jnp.float32)
  w_rows = jnp.where(valid, w_flat[jnp.where(valid, slot_ids, 0)], 0.0)
  weighted = jnp.where(
      valid[:, None],
      (normed.astype(jnp.float32) * w_rows[:, None]).astype(ep_x.dtype),
      jnp.zeros((), ep_x.dtype),
  )
  out_f32 = (
      jnp.zeros((ep_tokens + 1, dim), jnp.float32)
      .at[jnp.where(valid, tok_ids, ep_tokens)]
      .add(weighted.astype(jnp.float32))[:ep_tokens]
  )
  return x_sorted, group_sizes, raw_group_sizes, out_f32.astype(ep_x.dtype)


def _fake_tpu_info(sublane_tiling: int | Exception, *, num_sublanes: int = 8, vmem_mib: int = 128):
  info = mock.create_autospec(muse_spark_post_expert_norm.pltpu.TpuInfo, instance=True)
  info.num_sublanes = num_sublanes
  info.vmem_capacity_bytes = vmem_mib * 1024 * 1024
  if isinstance(sublane_tiling, Exception):
    info.get_sublane_tiling.side_effect = sublane_tiling
  else:
    info.get_sublane_tiling.return_value = sublane_tiling
  return info


def _assert_close(actual, expected, *, rel: float, name: str):
  actual = np.asarray(actual, dtype=np.float32)
  expected = np.asarray(expected, dtype=np.float32)
  err = float(np.linalg.norm(actual - expected) / max(float(np.linalg.norm(expected)), 1e-30))
  assert err < rel, f"{name}: relative error {err} >= {rel}"


@pytest.mark.cpu_only
class MuseSparkKernelsTest(parameterized.TestCase):

  @parameterized.named_parameters(
      {
          "testcase_name": "shard0_2d",
          "shard_idx": 0,
          "keep_3d": False,
          "tokens_3d": False,
          "buffer_size": 96,
          "use_valid": False,
      },
      {
          "testcase_name": "shard2_invalid_slots_2d",
          "shard_idx": 2,
          "keep_3d": False,
          "tokens_3d": False,
          "buffer_size": 96,
          "use_valid": True,
      },
      {
          "testcase_name": "shard1_truncated_3d",
          "shard_idx": 1,
          "keep_3d": True,
          "tokens_3d": True,
          "buffer_size": 40,
          "use_valid": False,
      },
      {
          "testcase_name": "shard3_full_3d",
          "shard_idx": 3,
          "keep_3d": True,
          "tokens_3d": False,
          "buffer_size": 128,
          "use_valid": True,
      },
  )
  def test_local_dispatch_norm_and_combine_match_reference(self, shard_idx, keep_3d, tokens_3d, buffer_size, use_valid):
    ep_tokens, dim, num_experts, ep_size, topk = 64, 256, 32, 4, 4
    num_local_experts = num_experts // ep_size
    expert_start = shard_idx * num_local_experts

    kx, ke, kw, ks, kv, kct = jax.random.split(jax.random.PRNGKey(17 + shard_idx), 6)
    ep_x = jax.random.normal(kx, (ep_tokens, dim), jnp.float32).astype(jnp.bfloat16)
    logits = jax.random.normal(ke, (ep_tokens, num_experts), jnp.float32)
    _, ep_expert_ids = jax.lax.top_k(logits, topk)
    ep_expert_ids = ep_expert_ids.astype(jnp.int32)
    ep_weights = jax.random.uniform(kw, (ep_tokens, topk), jnp.float32, minval=0.05, maxval=0.95)
    scale = (0.1 * jax.random.normal(ks, (dim,), jnp.float32)).astype(jnp.bfloat16)
    ep_valid = jax.random.bernoulli(kv, 0.85, (ep_tokens, topk)) if use_valid else None
    cotangent = jax.random.normal(kct, (ep_tokens, dim), jnp.float32).astype(jnp.bfloat16)

    def kernel_loss(x_in, w_in, s_in):
      x_disp = x_in.reshape(ep_tokens, dim // 128, 128) if tokens_3d else x_in
      x_sorted, local_routing, full_perm = ragged_sort_tc.local_ep_ragged_sort_tc(
          x_disp,
          ep_expert_ids,
          num_local_experts=num_local_experts,
          expert_start=expert_start,
          topk=topk,
          buffer_size=buffer_size,
          ep_valid=ep_valid,
          mask_padding=False,
          keep_3d=keep_3d,
          return_full_perm=True,
          is_tpu=False,
      )
      expert_out = jnp.tanh(x_sorted.astype(jnp.float32) * 1.25).astype(x_in.dtype)
      w_rows = ragged_sort_tc.tc_local_ep_row_weights(local_routing.tc_routing, w_in, buffer_size, is_tpu=False)
      weighted = muse_spark_post_expert_norm.fused_ragged_post_expert_norm(
          expert_out,
          s_in,
          local_routing.tc_routing.count,
          sorted_weights=w_rows,
          epsilon=1e-8,
          is_tpu=False,
      )
      combined = ragged_sort_tc.ring_ragged_unsort_tc(
          weighted,
          local_routing.tc_routing,
          topk,
          w_in,
          mask_padding=False,
          prescaled=True,
          out_3d=tokens_3d,
          is_tpu=False,
      )
      combined_2d = combined.reshape(ep_tokens, dim)
      loss = jnp.sum(combined_2d.astype(jnp.float32) * cotangent.astype(jnp.float32))
      return loss, (x_sorted, local_routing, full_perm, combined_2d)

    def reference_loss(x_in, w_in, s_in):
      x_sorted, group_sizes, raw_group_sizes, combined_2d = _reference_local_moe_shard(
          x_in,
          ep_expert_ids,
          w_in,
          s_in,
          expert_start=expert_start,
          num_local_experts=num_local_experts,
          topk=topk,
          buffer_size=buffer_size,
          ep_valid=ep_valid,
      )
      loss = jnp.sum(combined_2d.astype(jnp.float32) * cotangent.astype(jnp.float32))
      return loss, (x_sorted, group_sizes, raw_group_sizes, combined_2d)

    (loss_k, (xs_k, routing_k, full_perm, y_k)), (dx_k, dw_k, ds_k) = jax.jit(
        jax.value_and_grad(kernel_loss, argnums=(0, 1, 2), has_aux=True)
    )(ep_x, ep_weights, scale)
    (loss_r, (xs_r, gs_r, raw_gs_r, y_r)), (dx_r, dw_r, ds_r) = jax.jit(
        jax.value_and_grad(reference_loss, argnums=(0, 1, 2), has_aux=True)
    )(ep_x, ep_weights, scale)

    count = int(routing_k.tc_routing.count)
    self.assertEqual(full_perm.shape, (ep_tokens * topk,))
    np.testing.assert_array_equal(np.asarray(routing_k.group_sizes), np.asarray(gs_r))
    np.testing.assert_array_equal(np.asarray(routing_k.raw_group_sizes), np.asarray(raw_gs_r))
    np.testing.assert_array_equal(
        np.asarray(xs_k.reshape(buffer_size, dim)[:count].astype(jnp.float32)),
        np.asarray(xs_r[:count].astype(jnp.float32)),
    )
    # The forward pass is the same arithmetic in the same order, so it is exact. The backward pass of the norm is a
    # hand-written VJP in the kernel and autodiff in the reference, so it agrees to bfloat16 rounding.
    np.testing.assert_array_equal(np.asarray(y_k.astype(jnp.float32)), np.asarray(y_r.astype(jnp.float32)))
    self.assertEqual(float(loss_k), float(loss_r))
    _assert_close(dx_k, dx_r, rel=2e-2, name="d_tokens")
    _assert_close(dw_k, dw_r, rel=2e-2, name="d_routing_weights")
    _assert_close(ds_k, ds_r, rel=2e-2, name="d_norm_scale")

  def test_local_row_weights_vjp_saves_no_float_residuals(self):
    num_tokens, topk, cap = 32, 4, 64
    ep_x = jnp.ones((num_tokens, 128), jnp.bfloat16)
    ep_ids = jnp.zeros((num_tokens, topk), jnp.int32)
    _, local_routing, _ = ragged_sort_tc.local_ep_ragged_sort_tc(
        ep_x,
        ep_ids,
        num_local_experts=8,
        expert_start=0,
        topk=topk,
        buffer_size=cap,
        is_tpu=False,
    )
    w_flat = jnp.linspace(0.1, 1.0, num_tokens * topk, dtype=jnp.float32)
    _, vjp_fn = jax.vjp(
        lambda w_in: ragged_sort_tc.tc_local_ep_row_weights(local_routing.tc_routing, w_in, cap, is_tpu=False),
        w_flat,
    )
    float_residuals = [
        leaf for leaf in jax.tree.leaves(vjp_fn) if hasattr(leaf, "dtype") and jnp.issubdtype(leaf.dtype, jnp.floating)
    ]
    self.assertEmpty(float_residuals)

    # Non-windowed `TcRouting` or mismatched `slot_order` length must fail fast instead of silently indexing offset 0.
    non_windowed = dataclasses.replace(local_routing.tc_routing, start=jnp.int32(4), windowed=False)
    with self.assertRaisesRegex(ValueError, "windowed TcRouting"):
      ragged_sort_tc.tc_local_ep_row_weights(non_windowed, w_flat, cap, is_tpu=False)
    with self.assertRaisesRegex(ValueError, r"slot_order\.shape"):
      ragged_sort_tc.tc_local_ep_row_weights(local_routing.tc_routing, w_flat, cap + 8, is_tpu=False)
    with self.assertRaisesRegex(ValueError, r"topk_weights\.size"):
      ragged_sort_tc.tc_local_ep_row_weights(local_routing.tc_routing, w_flat[: cap - 1], cap, is_tpu=False)

  def test_rows_beyond_count_do_not_affect_norm_or_combine(self):
    ep_tokens, dim, topk, cap = 32, 256, 4, 80
    kx, kw, ks, kg = jax.random.split(jax.random.PRNGKey(99), 4)
    ep_x = jax.random.normal(kx, (ep_tokens, dim), jnp.float32).astype(jnp.bfloat16)
    # Half of the slots go to local expert 1; the rest go to expert 7, which this shard does not hold.
    ep_ids = jnp.where((jnp.arange(ep_tokens * topk) % 2 == 0).reshape(ep_tokens, topk), 1, 7).astype(jnp.int32)
    ep_weights = jax.random.uniform(kw, (ep_tokens, topk), jnp.float32, minval=0.1, maxval=0.9)
    scale = (0.05 * jax.random.normal(ks, (dim,), jnp.float32)).astype(jnp.bfloat16)
    dy = jax.random.normal(kg, (ep_tokens, dim), jnp.float32).astype(jnp.bfloat16)

    _, local_routing, _ = ragged_sort_tc.local_ep_ragged_sort_tc(
        ep_x,
        ep_ids,
        num_local_experts=4,
        expert_start=0,
        topk=topk,
        buffer_size=cap,
        mask_padding=False,
        is_tpu=False,
    )
    count = int(local_routing.tc_routing.count)
    self.assertLess(count, cap)

    clean = jnp.ones((cap, dim), jnp.bfloat16) * 0.5
    nan_tail = jnp.concatenate([clean[:count], jnp.full((cap - count, dim), jnp.nan, dtype=jnp.bfloat16)], axis=0)
    zero_tail = jnp.concatenate([clean[:count], jnp.zeros((cap - count, dim), jnp.bfloat16)], axis=0)

    def run_pipeline(buf_in, w_in, s_in):
      w_rows = ragged_sort_tc.tc_local_ep_row_weights(local_routing.tc_routing, w_in, cap, is_tpu=False)
      weighted = muse_spark_post_expert_norm.fused_ragged_post_expert_norm(
          buf_in, s_in, local_routing.tc_routing.count, sorted_weights=w_rows, epsilon=1e-8, is_tpu=False
      )
      out = ragged_sort_tc.ring_ragged_unsort_tc(
          weighted,
          local_routing.tc_routing,
          topk,
          w_in,
          mask_padding=False,
          prescaled=True,
          is_tpu=False,
      )
      return jnp.sum(out.astype(jnp.float32) * dy.astype(jnp.float32))

    run_pipeline_vg = jax.jit(jax.value_and_grad(run_pipeline, argnums=(0, 1, 2)))
    loss_nan, (dbuf_nan, dw_nan, ds_nan) = run_pipeline_vg(nan_tail, ep_weights, scale)
    loss_zero, (dbuf_zero, dw_zero, ds_zero) = run_pipeline_vg(zero_tail, ep_weights, scale)

    self.assertTrue(np.isfinite(float(loss_nan)))
    self.assertEqual(float(loss_nan), float(loss_zero))
    for grad in (dbuf_nan, dw_nan, ds_nan):
      self.assertTrue(bool(np.all(np.isfinite(np.asarray(grad, np.float32)))))
    np.testing.assert_array_equal(np.asarray(dbuf_nan[:count], np.float32), np.asarray(dbuf_zero[:count], np.float32))
    np.testing.assert_array_equal(np.asarray(dw_nan), np.asarray(dw_zero))
    np.testing.assert_array_equal(np.asarray(ds_nan, np.float32), np.asarray(ds_zero, np.float32))

  def test_empty_shard_produces_zero_gradients(self):
    cap, dim = 256, 256
    expert_out = jnp.full((cap, dim), jnp.nan, dtype=jnp.bfloat16)
    scale = jnp.ones((dim,), dtype=jnp.bfloat16) * 0.2
    weights = jnp.ones((cap,), dtype=jnp.float32) * 0.5

    def loss_fn(x_in, s_in, w_in):
      out = muse_spark_post_expert_norm.fused_ragged_post_expert_norm(
          x_in, s_in, jnp.int32(0), sorted_weights=w_in, is_tpu=False
      )
      return jnp.sum(out.astype(jnp.float32)), out

    (loss, out), (dx, dscale, dw) = jax.jit(jax.value_and_grad(loss_fn, argnums=(0, 1, 2), has_aux=True))(
        expert_out, scale, weights
    )
    self.assertEqual(float(loss), 0.0)
    np.testing.assert_array_equal(np.asarray(out, np.float32), 0.0)
    np.testing.assert_array_equal(np.asarray(dx, np.float32), 0.0)
    np.testing.assert_array_equal(np.asarray(dscale, np.float32), 0.0)
    np.testing.assert_array_equal(np.asarray(dw, np.float32), 0.0)

  @parameterized.named_parameters(("2d", False), ("3d", True))
  def test_fused_post_expert_norm_without_sorted_weights(self, is_3d):
    cap, count, dim = 48, 31, 256
    kx, ks, kg = jax.random.split(jax.random.PRNGKey(211 if is_3d else 210), 3)
    x_2d = jax.random.normal(kx, (cap, dim), jnp.float32).astype(jnp.bfloat16)
    x_2d = x_2d.at[count:].set(jnp.nan)
    scale = (0.1 * jax.random.normal(ks, (dim,), jnp.float32)).astype(jnp.bfloat16)
    cot = jax.random.normal(kg, (cap, dim), jnp.float32).astype(jnp.bfloat16)

    def kernel_fn(x_in, s_in):
      buf = x_in.reshape(cap, dim // 128, 128) if is_3d else x_in
      out = muse_spark_post_expert_norm.fused_ragged_post_expert_norm(
          buf, s_in, jnp.int32(count), sorted_weights=None, epsilon=1e-8, is_tpu=False
      ).reshape(cap, dim)
      return jnp.sum(out.astype(jnp.float32) * cot.astype(jnp.float32)), out

    def ref_fn(x_in, s_in):
      valid = (jnp.arange(cap) < count)[:, None]
      clean_x = jnp.where(valid, x_in, jnp.zeros((), x_in.dtype))
      out = jnp.where(valid, _input_scaled_rms_norm(clean_x, s_in, 1e-8), jnp.zeros((), x_in.dtype))
      return jnp.sum(out.astype(jnp.float32) * cot.astype(jnp.float32)), out

    (loss_k, out_k), (dx_k, ds_k) = jax.jit(jax.value_and_grad(kernel_fn, argnums=(0, 1), has_aux=True))(x_2d, scale)
    (loss_r, out_r), (dx_r, ds_r) = jax.jit(jax.value_and_grad(ref_fn, argnums=(0, 1), has_aux=True))(x_2d, scale)
    np.testing.assert_array_equal(np.asarray(out_k, np.float32), np.asarray(out_r, np.float32))
    self.assertEqual(float(loss_k), float(loss_r))
    _assert_close(dx_k, dx_r, rel=2e-2, name="dx_no_weights")
    _assert_close(ds_k, ds_r, rel=2e-2, name="ds_no_weights")

  def test_row_weights_scatter_sort_large_slots_matches_direct_gather(self):
    """Opt-in `use_scatter_sort=True` produces bit-identical forward and backward results to direct gather."""
    ep_tokens, topk, cap = 1024, 4, 512  # num_slots = 4096
    ke, kw, kg = jax.random.split(jax.random.PRNGKey(303), 3)
    ep_x = jnp.zeros((ep_tokens, 128), jnp.bfloat16)
    ep_ids = jax.random.randint(ke, (ep_tokens, topk), 0, 16, dtype=jnp.int32)
    ep_weights = jax.random.uniform(kw, (ep_tokens, topk), jnp.float32, minval=0.05, maxval=0.95)
    cot = jax.random.normal(kg, (cap,), jnp.float32)

    _, local_routing, _ = ragged_sort_tc.local_ep_ragged_sort_tc(
        ep_x, ep_ids, num_local_experts=4, expert_start=0, topk=topk, buffer_size=cap, is_tpu=False
    )

    def run_weights(w_in, use_scatter_sort: bool):
      w_rows = ragged_sort_tc.tc_local_ep_row_weights(
          local_routing.tc_routing, w_in, cap, is_tpu=False, use_scatter_sort=use_scatter_sort
      )
      return jnp.sum(w_rows * cot), w_rows

    (_, w_ss), dw_ss = jax.jit(jax.value_and_grad(lambda w: run_weights(w, True), has_aux=True))(ep_weights)
    (_, w_dir), dw_dir = jax.jit(jax.value_and_grad(lambda w: run_weights(w, False), has_aux=True))(ep_weights)
    np.testing.assert_array_equal(np.asarray(w_ss), np.asarray(w_dir))
    np.testing.assert_array_equal(np.asarray(dw_ss), np.asarray(dw_dir))

  def test_vmem_block_m_clamping_and_oom_guard(self):
    mib = 1024 * 1024
    with mock.patch.object(muse_spark_post_expert_norm, "_tpu_vmem_capacity_bytes", return_value=16 * mib):
      # D=8192 bf16 bwd at block_m=256 needs ~24.5 MiB > 13.6 MiB budget -> clamps to 128 (~12.4 MiB).
      eff_m, limit = muse_spark_post_expert_norm._select_block_m_and_vmem_limit(  # pylint: disable=protected-access
          256, dim=8192, x_itemsize=2, is_3d=True, has_weights=True, is_bwd=True
      )
      self.assertEqual(eff_m, 128)
      self.assertEqual(limit, int(16 * mib * 0.85))
      # D=4224 (33 col tiles -> padded to 40 8-sublane tiles) bf16 bwd clamps to 128 on 16 MiB VMEM.
      eff_m_pad, _ = muse_spark_post_expert_norm._select_block_m_and_vmem_limit(  # pylint: disable=protected-access
          256, dim=4224, x_itemsize=2, is_3d=True, has_weights=True, is_bwd=True
      )
      self.assertEqual(eff_m_pad, 128)
      # Even block_m=128 at D=16384 bf16 bwd exceeds 16 MiB VMEM -> raises ValueError.
      with self.assertRaisesRegex(ValueError, "VMEM footprint"):
        muse_spark_post_expert_norm._select_block_m_and_vmem_limit(  # pylint: disable=protected-access
            256, dim=16384, x_itemsize=2, is_3d=True, has_weights=True, is_bwd=True
        )
      # Custom block_m_align enforces lcm(128, block_m_align) for small requested block_m.
      eff_m_aligned, _ = muse_spark_post_expert_norm._select_block_m_and_vmem_limit(  # pylint: disable=protected-access
          128, dim=512, x_itemsize=2, is_3d=False, has_weights=True, is_bwd=True, block_m_align=256
      )
      self.assertEqual(eff_m_aligned, 256)
      with self.assertRaisesRegex(ValueError, "block_m_align must be positive"):
        muse_spark_post_expert_norm._select_block_m_and_vmem_limit(  # pylint: disable=protected-access
            128, dim=512, x_itemsize=2, is_3d=False, has_weights=False, is_bwd=False, block_m_align=0
        )

  @parameterized.named_parameters(
      {"testcase_name": "bf16_tiling_8_keeps_16", "dtype": jnp.bfloat16, "tiling": 8, "num_sublanes": 8, "expected": 16},
      {"testcase_name": "bf16_tiling_16", "dtype": jnp.bfloat16, "tiling": 16, "num_sublanes": 8, "expected": 16},
      {"testcase_name": "bf16_tiling_32", "dtype": jnp.bfloat16, "tiling": 32, "num_sublanes": 16, "expected": 32},
      {"testcase_name": "f32_tiling_8", "dtype": jnp.float32, "tiling": 8, "num_sublanes": 8, "expected": 8},
      {"testcase_name": "f32_tiling_16", "dtype": jnp.float32, "tiling": 16, "num_sublanes": 16, "expected": 16},
      {"testcase_name": "f32_tiling_32", "dtype": jnp.float32, "tiling": 32, "num_sublanes": 16, "expected": 32},
      {
          "testcase_name": "bf16_not_implemented_16_sublanes",
          "dtype": jnp.bfloat16,
          "tiling": NotImplementedError("unsupported gen"),
          "num_sublanes": 16,
          "expected": 32,
      },
      {
          "testcase_name": "f32_not_implemented_16_sublanes",
          "dtype": jnp.float32,
          "tiling": NotImplementedError("unsupported gen"),
          "num_sublanes": 16,
          "expected": 16,
      },
  )
  def test_sublane_step_rows_matches_tpu_tiling(self, dtype, tiling, num_sublanes, expected):
    fake_info = _fake_tpu_info(tiling, num_sublanes=num_sublanes)
    with mock.patch.object(muse_spark_post_expert_norm.pltpu, "get_tpu_info", autospec=True, return_value=fake_info):
      actual = muse_spark_post_expert_norm._sublane_step_rows(dtype)  # pylint: disable=protected-access
    self.assertEqual(actual, expected)

  def test_sublane_step_rows_off_tpu_and_split_2d_slices(self):
    step_fn = muse_spark_post_expert_norm._sublane_step_rows  # pylint: disable=protected-access
    with mock.patch.object(
        muse_spark_post_expert_norm.pltpu, "get_tpu_info", autospec=True, side_effect=ValueError("cpu")
    ):
      self.assertEqual(step_fn(jnp.bfloat16), 16)
      self.assertEqual(step_fn(jnp.float32), 8)
      self.assertEqual(step_fn(jnp.bfloat16, jnp.float32), 16)
    buf = jnp.arange(32 * 128, dtype=jnp.bfloat16).reshape(32, 128)
    slices = muse_spark_post_expert_norm._split_2d_slices(buf, 4)  # pylint: disable=protected-access
    self.assertLen(slices, 4)
    for idx, sl in enumerate(slices):
      self.assertEqual(sl.shape, (8, 128))
      np.testing.assert_array_equal(np.asarray(sl, np.float32), np.asarray(buf[idx * 8 : (idx + 1) * 8], np.float32))
    head = buf[:8]
    single = muse_spark_post_expert_norm._split_2d_slices(head, 1)  # pylint: disable=protected-access
    self.assertLen(single, 1)
    self.assertIs(single[0], head)

  @parameterized.named_parameters(
      {"testcase_name": "f32_step_8", "dtype": jnp.float32, "tiling": 8, "expected_step": 8},
      {"testcase_name": "bf16_tiling_8_step_16", "dtype": jnp.bfloat16, "tiling": 8, "expected_step": 16},
      {"testcase_name": "bf16_step_16", "dtype": jnp.bfloat16, "tiling": 16, "expected_step": 16},
      {"testcase_name": "bf16_step_32", "dtype": jnp.bfloat16, "tiling": 32, "expected_step": 32},
      {
          "testcase_name": "bf16_step_32_small_cap",
          "dtype": jnp.bfloat16,
          "tiling": 32,
          "expected_step": 32,
          "cap": 17,
          "block_m": 16,
          "expected_block_m": 128,
          "expected_padded_cap": 128,
      },
      {"testcase_name": "f32_step_16", "dtype": jnp.float32, "tiling": 16, "expected_step": 16},
  )
  def test_2d_pallas_lowering_emits_aligned_step_and_specs(
      self,
      dtype,
      tiling,
      expected_step,
      cap=300,
      block_m=256,
      expected_block_m=256,
      expected_padded_cap=512,
  ):
    dim = 384  # Non-power-of-two col tiles (3); unaligned cap pads up to a multiple of eff_block_m.
    fake_info = _fake_tpu_info(tiling, num_sublanes=16 if tiling >= 32 else 8)
    captured_calls = []
    captured_multiples = []
    orig_pallas_call = muse_spark_post_expert_norm.pl.pallas_call
    orig_multiple_of = muse_spark_post_expert_norm.pl.multiple_of

    def record_pallas_call(*args, **kwargs):
      fn = orig_pallas_call(*args, **kwargs)

      def wrapped(*call_args, **call_kwargs):
        captured_calls.append((kwargs["grid_spec"], call_args[1].shape))
        return fn(*call_args, **call_kwargs)

      return wrapped

    def record_multiple_of(x, multiple):
      captured_multiples.append(multiple)
      return orig_multiple_of(x, multiple)

    def fwd_bwd(x_in, s_in, w_in, g_in, cnt):
      out, vjp_fn = jax.vjp(
          lambda xa, sa, wa: muse_spark_post_expert_norm.fused_ragged_post_expert_norm(
              xa, sa, cnt, sorted_weights=wa, epsilon=1e-8, block_m=block_m, is_tpu=True
          ),
          x_in,
          s_in,
          w_in,
      )
      return out, vjp_fn(g_in)

    with (
        mock.patch.object(muse_spark_post_expert_norm.pltpu, "get_tpu_info", autospec=True, return_value=fake_info),
        mock.patch.object(muse_spark_post_expert_norm.pl, "pallas_call", autospec=True, side_effect=record_pallas_call),
        mock.patch.object(muse_spark_post_expert_norm.pl, "multiple_of", autospec=True, side_effect=record_multiple_of),
    ):
      hlo_text = (
          jax.jit(fwd_bwd)
          .trace(
              jax.ShapeDtypeStruct((cap, dim), dtype),
              jax.ShapeDtypeStruct((dim,), dtype),
              jax.ShapeDtypeStruct((cap,), jnp.float32),
              jax.ShapeDtypeStruct((cap, dim), dtype),
              jax.ShapeDtypeStruct((), jnp.int32),
          )
          .lower(lowering_platforms=("tpu",))
          .as_text()
      )
    self.assertIn("tpu_custom_call", hlo_text)
    self.assertIn("fused_ragged_post_expert_norm_fwd", hlo_text)
    self.assertIn("fused_ragged_post_expert_norm_bwd", hlo_text)
    self.assertLen(captured_calls, 2)
    for grid_spec, padded_x_shape in captured_calls:
      self.assertEqual(padded_x_shape, (expected_padded_cap, dim))
      self.assertEqual(padded_x_shape[0] % expected_step, 0)
      x_block_shape = grid_spec.in_specs[0].block_shape
      self.assertEqual(x_block_shape, (expected_block_m, dim))
      self.assertEqual(x_block_shape[0] % expected_step, 0)
      out_specs = grid_spec.out_specs
      dx_or_o_spec = out_specs[0] if isinstance(out_specs, (list, tuple)) else out_specs
      self.assertEqual(dx_or_o_spec.block_shape, (expected_block_m, dim))
    self.assertEqual(captured_multiples, [expected_step, expected_step])

  @parameterized.named_parameters(
      {"testcase_name": "f32_step8_weighted", "dtype": jnp.float32, "tiling": 8, "has_weights": True, "count": 193},
      {"testcase_name": "bf16_step16_weighted", "dtype": jnp.bfloat16, "tiling": 16, "has_weights": True, "count": 193},
      {"testcase_name": "bf16_step32_weighted", "dtype": jnp.bfloat16, "tiling": 32, "has_weights": True, "count": 193},
      {
          "testcase_name": "bf16_step32_unweighted",
          "dtype": jnp.bfloat16,
          "tiling": 32,
          "has_weights": False,
          "count": 193,
      },
      {
          "testcase_name": "bf16_step32_odd_tiles",
          "dtype": jnp.bfloat16,
          "tiling": 32,
          "has_weights": True,
          "count": 193,
          "dim": 384,
      },
      {"testcase_name": "bf16_step32_empty", "dtype": jnp.bfloat16, "tiling": 32, "has_weights": True, "count": 0},
      {"testcase_name": "f32_step16_weighted", "dtype": jnp.float32, "tiling": 16, "has_weights": True, "count": 193},
  )
  def test_2d_pallas_interpret_matches_reference(self, dtype, tiling, has_weights, count, dim=512):
    cap = 300
    kx, ks, kw, kg = jax.random.split(jax.random.PRNGKey(700 + tiling + count + dim), 4)
    x_2d = jax.random.normal(kx, (cap, dim), jnp.float32).astype(dtype)
    x_2d = x_2d.at[count:].set(jnp.nan)
    scale = (0.1 * jax.random.normal(ks, (dim,), jnp.float32)).astype(dtype)
    w_rows = jax.random.uniform(kw, (cap,), jnp.float32, minval=0.1, maxval=0.9)
    w_rows = w_rows.at[count:].set(jnp.nan)
    cot = jax.random.normal(kg, (cap, dim), jnp.float32).astype(dtype)
    cot = cot.at[count:].set(jnp.nan)
    fake_info = _fake_tpu_info(tiling, num_sublanes=16 if tiling >= 32 else 8)
    orig_pallas_call = muse_spark_post_expert_norm.pl.pallas_call

    def interpret_pallas_call(*args, **kwargs):
      kwargs = dict(kwargs, interpret=muse_spark_post_expert_norm.pltpu.InterpretParams())
      return orig_pallas_call(*args, **kwargs)

    def run_vjp(x_in, s_in, w_in, g_in, *, is_tpu: bool):
      out, vjp_fn = jax.vjp(
          lambda xa, sa, wa: muse_spark_post_expert_norm.fused_ragged_post_expert_norm(
              xa,
              sa,
              jnp.int32(count),
              sorted_weights=wa if has_weights else None,
              epsilon=1e-8,
              block_m=128,
              is_tpu=is_tpu,
          ),
          x_in,
          s_in,
          w_in,
      )
      return out, vjp_fn(g_in)

    with (
        mock.patch.object(muse_spark_post_expert_norm.pltpu, "get_tpu_info", autospec=True, return_value=fake_info),
        mock.patch.object(
            muse_spark_post_expert_norm.pl, "pallas_call", autospec=True, side_effect=interpret_pallas_call
        ),
    ):
      out_p, (dx_p, ds_p, dw_p) = jax.jit(lambda x, s, w, g: run_vjp(x, s, w, g, is_tpu=True))(x_2d, scale, w_rows, cot)
    out_r, (dx_r, ds_r, dw_r) = jax.jit(lambda x, s, w, g: run_vjp(x, s, w, g, is_tpu=False))(x_2d, scale, w_rows, cot)
    if count == 0:
      np.testing.assert_array_equal(np.asarray(ds_p, np.float32), 0.0)
      if has_weights:
        np.testing.assert_array_equal(np.asarray(dw_p, np.float32), 0.0)
    else:
      _assert_close(out_p[:count], out_r[:count], rel=2e-4, name="out")
      _assert_close(dx_p[:count], dx_r[:count], rel=2e-2 if dtype == jnp.bfloat16 else 5e-4, name="dx")
      _assert_close(ds_p, ds_r, rel=2e-2 if dtype == jnp.bfloat16 else 1e-3, name="dscale")
      if has_weights:
        _assert_close(dw_p, dw_r, rel=2e-2 if dtype == jnp.bfloat16 else 5e-4, name="dw")

  def test_union_manual_axis_type_and_cotangent_vma_multi_device(self):
    union_fn = muse_spark_post_expert_norm._union_manual_axis_type  # pylint: disable=protected-access
    match_fn = muse_spark_post_expert_norm._match_cotangent_vma  # pylint: disable=protected-access
    self.assertIsNone(union_fn(None))
    x_plain = jnp.zeros((4,), jnp.float32)
    self.assertEqual(union_fn(x_plain, None), jax.sharding.ManualAxisType(varying=frozenset()))

    if jax.device_count() < 4:
      self.skipTest("Needs 4 CPU devices for multi-device VMA gradient parity test.")
    mesh = jax.sharding.Mesh(np.array(jax.devices()[:4]).reshape(2, 2), ("ep", "fsdp"))
    x_in = jnp.arange(16, dtype=jnp.float32).reshape(2, 2, 4) + 1.0
    s_in = jnp.array([0.5, -0.25, 1.25, 2.0], dtype=jnp.float32)
    cot_in = jnp.linspace(0.1, 1.6, 16, dtype=jnp.float32).reshape(2, 2, 4)

    # 1. Extra varying axes: primal `s` is replicated `P()` while `x` varies over `("ep", "fsdp")`.
    @jax.jit
    def check_extra_varying(x_arr, s_arr, c_arr):
      def body(x_loc, s_loc, c_loc):
        # Local partial dscale = sum over local (ep=1, fsdp=1) of x_loc * c_loc, tagged varying on union.
        ds_local = jnp.sum(x_loc * c_loc, axis=(0, 1))
        self.assertEqual(union_fn(x_loc, s_loc, None), jax.sharding.ManualAxisType(varying=frozenset({"ep", "fsdp"})))
        ds_matched = match_fn(ds_local, s_loc)
        self.assertEqual(jax.typeof(ds_matched).manual_axis_type, jax.sharding.ManualAxisType(varying=frozenset()))
        return ds_matched

      return jax.shard_map(
          body,
          mesh=mesh,
          in_specs=(
              jax.sharding.PartitionSpec("ep", "fsdp"),
              jax.sharding.PartitionSpec(),
              jax.sharding.PartitionSpec("ep", "fsdp"),
          ),
          out_specs=jax.sharding.PartitionSpec(),
          check_vma=True,
      )(x_arr, s_arr, c_arr)

    expected_ds = jnp.sum(x_in * cot_in, axis=(0, 1))
    actual_ds = check_extra_varying(x_in, s_in, cot_in)
    np.testing.assert_allclose(np.asarray(actual_ds), np.asarray(expected_ds), atol=1e-5, rtol=1e-5)

    # 2. `unreduced` and `reduced` manual axes must fail fast with `NotImplementedError` rather than
    #    raising `ShardingTypeError` or silently dropping axis types, while `_centered_scale_fp32` stays VMA-safe.
    centered_fn = muse_spark_post_expert_norm._centered_scale_fp32  # pylint: disable=protected-access
    x_ep = jnp.arange(8, dtype=jnp.float32).reshape(2, 4) + 1.0
    cot_ep = jnp.linspace(0.2, 0.9, 8, dtype=jnp.float32).reshape(2, 4)

    @jax.jit
    def check_rejects_reduced_and_unreduced(x_arr, s_arr, c_arr):
      def body(x_loc, s_loc, c_loc):
        s_reduced = jax.lax.pcast(s_loc, "fsdp", to="reduced")
        s_unreduced = jax.lax.pcast(jax.lax.pcast(s_loc, "fsdp", to="varying"), "fsdp", to="unreduced")
        self.assertEqual(
            jax.typeof(centered_fn(s_reduced)).manual_axis_type,
            jax.sharding.ManualAxisType(reduced=frozenset({"fsdp"})),
        )
        ds_ep = jnp.sum(x_loc * c_loc, axis=0)
        with self.assertRaisesRegex(NotImplementedError, "reduced"):
          union_fn(s_reduced)
        with self.assertRaisesRegex(NotImplementedError, "unreduced"):
          union_fn(s_unreduced)
        with self.assertRaisesRegex(NotImplementedError, "reduced"):
          match_fn(ds_ep, s_reduced)
        with self.assertRaisesRegex(NotImplementedError, "unreduced"):
          match_fn(ds_ep, s_unreduced)
        with self.assertRaisesRegex(NotImplementedError, "reduced"):
          muse_spark_post_expert_norm.fused_ragged_post_expert_norm(x_loc, s_reduced, jnp.int32(1), is_tpu=False)
        return jax.lax.psum(ds_ep, "ep")

      return jax.shard_map(
          body,
          mesh=mesh,
          in_specs=(
              jax.sharding.PartitionSpec("ep"),
              jax.sharding.PartitionSpec(),
              jax.sharding.PartitionSpec("ep"),
          ),
          out_specs=jax.sharding.PartitionSpec(),
          check_vma=True,
      )(x_arr, s_arr, c_arr)

    expected_ep = jnp.sum(x_ep * cot_ep, axis=0)
    actual_ep = check_rejects_reduced_and_unreduced(x_ep, s_in, cot_ep)
    np.testing.assert_allclose(np.asarray(actual_ep), np.asarray(expected_ep), atol=1e-5, rtol=1e-5)

    # 3. `tc_local_ep_row_weights` backward matches `tc_buffer_row_weights` under `shard_map(check_vma=True)`
    #    when `topk_weights` is replicated (`P()`) while `routing` varies on `"ep"`.
    cap = 8
    num_slots = 16
    w_rep = jnp.linspace(0.1, 1.6, num_slots, dtype=jnp.float32)
    orders_ep = jnp.stack([jnp.arange(0, cap, dtype=jnp.int32), jnp.arange(cap, 2 * cap, dtype=jnp.int32)], axis=0)
    counts_ep = jnp.array([6, 5], dtype=jnp.int32)
    cot_ep_w = jnp.linspace(0.2, 1.0, 2 * cap, dtype=jnp.float32).reshape(2, cap)

    @jax.jit
    def check_row_weights_vma(w_in, ord_in, cnt_in, g_in):
      def body(w_loc, ord_loc, cnt_loc, g_loc):
        rt = ragged_sort_tc.TcRouting(
            token_ids_sorted=jnp.zeros((cap,), jnp.int32),
            slot_order=ord_loc[0],
            start=jnp.int32(0),
            count=cnt_loc[0],
            reduce_meta=None,  # pytype: disable=wrong-arg-types
            num_out_tokens=num_slots,
            windowed=True,
        )
        g_row = g_loc[0]
        dw_local = jax.grad(
            lambda ww: jnp.sum(ragged_sort_tc.tc_local_ep_row_weights(rt, ww, cap, is_tpu=False) * g_row)
        )(w_loc)
        dw_buf = jax.grad(lambda ww: jnp.sum(ragged_sort_tc.tc_buffer_row_weights(rt, ww, cap) * g_row))(w_loc)
        return dw_local, dw_buf

      return jax.shard_map(
          body,
          mesh=mesh,
          in_specs=(
              jax.sharding.PartitionSpec(),
              jax.sharding.PartitionSpec("ep"),
              jax.sharding.PartitionSpec("ep"),
              jax.sharding.PartitionSpec("ep"),
          ),
          out_specs=(jax.sharding.PartitionSpec(), jax.sharding.PartitionSpec()),
          check_vma=True,
      )(w_in, ord_in, cnt_in, g_in)

    dw_local_vma, dw_buf_vma = check_row_weights_vma(w_rep, orders_ep, counts_ep, cot_ep_w)
    np.testing.assert_allclose(np.asarray(dw_local_vma), np.asarray(dw_buf_vma), atol=1e-6, rtol=1e-6)


@pytest.mark.tpu_only
class MuseSparkKernelsTpuTest(parameterized.TestCase):
  """Parity tests for the real Pallas / TC TPU kernels (`is_tpu=True`) against the pure-JAX reference."""

  def setUp(self):
    super().setUp()
    try:
      tpu_devices = jax.devices("tpu")
    except RuntimeError:
      tpu_devices = []
    if not tpu_devices:
      self.skipTest("Pallas TPU kernels require TPU hardware.")

  @parameterized.named_parameters(
      {"testcase_name": "2d_weighted", "is_3d": False, "dim": 512, "has_weights": True, "count": 290},
      {
          "testcase_name": "2d_weighted_fp32",
          "is_3d": False,
          "dim": 512,
          "has_weights": True,
          "count": 290,
          "dtype": jnp.float32,
      },
      {"testcase_name": "2d_unweighted_multichunk", "is_3d": False, "dim": 384, "has_weights": False, "count": 290},
      {"testcase_name": "3d_weighted_4096", "is_3d": True, "dim": 4096, "has_weights": True, "count": 300},
      {"testcase_name": "3d_unweighted_non8_tiles", "is_3d": True, "dim": 2560, "has_weights": False, "count": 140},
      {"testcase_name": "3d_empty_count", "is_3d": True, "dim": 1024, "has_weights": True, "count": 0},
  )
  def test_pallas_post_expert_norm_matches_reference(self, is_3d, dim, has_weights, count, dtype=jnp.bfloat16):
    cap = 384
    kx, ks, kw, kg = jax.random.split(jax.random.PRNGKey(400 + count + int(is_3d)), 4)
    x_2d = jax.random.normal(kx, (cap, dim), jnp.float32).astype(dtype)
    x_2d = x_2d.at[count:].set(jnp.nan)
    scale = (0.1 * jax.random.normal(ks, (dim,), jnp.float32)).astype(dtype)
    w_rows = jax.random.uniform(kw, (cap,), jnp.float32, minval=0.1, maxval=0.9)
    w_rows = w_rows.at[count:].set(jnp.nan)
    cot = jax.random.normal(kg, (cap, dim), jnp.float32).astype(dtype)
    cot = cot.at[count:].set(jnp.nan)

    def run_vjp(x_in, s_in, w_in, g_in, *, is_tpu: bool):
      def fwd(xa, sa, wa):
        buf = xa.reshape(cap, dim // 128, 128) if is_3d else xa
        return muse_spark_post_expert_norm.fused_ragged_post_expert_norm(
            buf,
            sa,
            jnp.int32(count),
            sorted_weights=wa if has_weights else None,
            epsilon=1e-8,
            is_tpu=is_tpu,
        ).reshape(cap, dim)

      out, vjp_fn = jax.vjp(fwd, x_in, s_in, w_in)
      return out, vjp_fn(g_in)

    out_tpu, grads_tpu = jax.jit(lambda x, s, w, g: run_vjp(x, s, w, g, is_tpu=True))(x_2d, scale, w_rows, cot)
    out_ref, grads_ref = jax.jit(lambda x, s, w, g: run_vjp(x, s, w, g, is_tpu=False))(x_2d, scale, w_rows, cot)

    if count == 0:
      # Unvisited row blocks stay untouched in HBM; verify deterministically zeroed `dscale`/`dw` despite NaN tails.
      np.testing.assert_array_equal(np.asarray(grads_tpu[1], np.float32), 0.0)
      if has_weights:
        np.testing.assert_array_equal(np.asarray(grads_tpu[2], np.float32), 0.0)
    else:
      _assert_close(out_tpu[:count], out_ref[:count], rel=2e-4, name="out")
      _assert_close(grads_tpu[0][:count], grads_ref[0][:count], rel=5e-4, name="dx")
      _assert_close(grads_tpu[1], grads_ref[1], rel=1e-3, name="dscale")
      if has_weights:
        _assert_close(grads_tpu[2], grads_ref[2], rel=5e-4, name="dw")

  @parameterized.named_parameters(("2d", False), ("3d", True))
  def test_tpu_local_ep_dispatch_and_combine_match_reference(self, keep_3d):
    ep_tokens, dim, num_experts, ep_size, topk, cap = 256, 512, 16, 4, 4, 384
    num_local_experts = num_experts // ep_size
    expert_start = num_local_experts
    kx, ke, kw, ks, kct = jax.random.split(jax.random.PRNGKey(500 + int(keep_3d)), 5)
    ep_x = jax.random.normal(kx, (ep_tokens, dim), jnp.float32).astype(jnp.bfloat16)
    _, ep_ids = jax.lax.top_k(jax.random.normal(ke, (ep_tokens, num_experts), jnp.float32), topk)
    ep_ids = ep_ids.astype(jnp.int32)
    ep_weights = jax.random.uniform(kw, (ep_tokens, topk), jnp.float32, minval=0.05, maxval=0.95)
    scale = (0.1 * jax.random.normal(ks, (dim,), jnp.float32)).astype(jnp.bfloat16)
    cot = jax.random.normal(kct, (ep_tokens, dim), jnp.float32).astype(jnp.bfloat16)

    def tpu_loss(x_in, w_in, s_in):
      x_sorted, local_rt, _ = ragged_sort_tc.local_ep_ragged_sort_tc(
          x_in,
          ep_ids,
          num_local_experts=num_local_experts,
          expert_start=expert_start,
          topk=topk,
          buffer_size=cap,
          mask_padding=False,
          keep_3d=keep_3d,
          is_tpu=True,
      )
      expert_out = jnp.tanh(x_sorted.astype(jnp.float32) * 1.25).astype(x_in.dtype)
      w_rows = ragged_sort_tc.tc_local_ep_row_weights(local_rt.tc_routing, w_in, cap, is_tpu=True)
      weighted = muse_spark_post_expert_norm.fused_ragged_post_expert_norm(
          expert_out, s_in, local_rt.tc_routing.count, sorted_weights=w_rows, epsilon=1e-8, is_tpu=True
      )
      combined = ragged_sort_tc.ring_ragged_unsort_tc(
          weighted, local_rt.tc_routing, topk, w_in, mask_padding=False, prescaled=True, is_tpu=True
      )
      return jnp.sum(combined.astype(jnp.float32) * cot.astype(jnp.float32)), combined

    def ref_loss(x_in, w_in, s_in):
      _, _, _, combined = _reference_local_moe_shard(
          x_in,
          ep_ids,
          w_in,
          s_in,
          expert_start=expert_start,
          num_local_experts=num_local_experts,
          topk=topk,
          buffer_size=cap,
      )
      return jnp.sum(combined.astype(jnp.float32) * cot.astype(jnp.float32)), combined

    (_, y_tpu), (dx_tpu, dw_tpu, ds_tpu) = jax.jit(jax.value_and_grad(tpu_loss, argnums=(0, 1, 2), has_aux=True))(
        ep_x, ep_weights, scale
    )
    (_, y_ref), (dx_ref, dw_ref, ds_ref) = jax.jit(jax.value_and_grad(ref_loss, argnums=(0, 1, 2), has_aux=True))(
        ep_x, ep_weights, scale
    )
    _assert_close(y_tpu, y_ref, rel=1e-2, name="combined")
    _assert_close(dx_tpu, dx_ref, rel=2e-2, name="dx")
    _assert_close(dw_tpu, dw_ref, rel=2e-2, name="dw")
    _assert_close(ds_tpu, ds_ref, rel=2e-2, name="dscale")

  def test_pallas_2d_bf16_internal_tiling_feeds_dot_on_tpu(self):
    """Reproduces TPU v7x `(16, 128)` internal 2D bf16 tiling when norm output/grad feeds `jnp.dot`."""
    cap, count, dim = 256, 180, 512
    kx, ks, kw, kp = jax.random.split(jax.random.PRNGKey(601), 4)
    x_in = jax.random.normal(kx, (cap, dim), jnp.float32).astype(jnp.bfloat16)
    scale = (0.1 * jax.random.normal(ks, (dim,), jnp.float32)).astype(jnp.bfloat16)
    w_rows = jax.random.uniform(kw, (cap,), jnp.float32, minval=0.1, maxval=0.9)
    proj = jax.random.normal(kp, (dim, 128), jnp.float32).astype(jnp.bfloat16)

    def loss_fn(xa, sa, wa, *, is_tpu: bool):
      # Feeding `jnp.dot` before and after norm makes both input and output internal 2D bf16 HLO tensors.
      h = jnp.dot(xa, jnp.eye(dim, dtype=jnp.bfloat16))
      y = muse_spark_post_expert_norm.fused_ragged_post_expert_norm(
          h, sa, jnp.int32(count), sorted_weights=wa, epsilon=1e-8, is_tpu=is_tpu
      )
      valid = jnp.arange(cap, dtype=jnp.int32)[:, None] < count
      z = jnp.dot(jnp.where(valid, y, jnp.zeros((), jnp.bfloat16)), proj)
      return jnp.sum(z.astype(jnp.float32))

    l_tpu, g_tpu = jax.jit(jax.value_and_grad(lambda x, s, w: loss_fn(x, s, w, is_tpu=True), argnums=(0, 1, 2)))(
        x_in, scale, w_rows
    )
    l_ref, g_ref = jax.jit(jax.value_and_grad(lambda x, s, w: loss_fn(x, s, w, is_tpu=False), argnums=(0, 1, 2)))(
        x_in, scale, w_rows
    )
    np.testing.assert_allclose(float(l_tpu), float(l_ref), rtol=1e-3, atol=1e-2)
    _assert_close(g_tpu[0][:count], g_ref[0][:count], rel=1e-3, name="dx_2d_dot")
    _assert_close(g_tpu[1], g_ref[1], rel=2e-3, name="ds_2d_dot")
    _assert_close(g_tpu[2], g_ref[2], rel=1e-3, name="dw_2d_dot")


@pytest.mark.tpu_backend
class MuseSparkKernelsTpuAotTest(parameterized.TestCase):
  """AOT-compiles `fused_ragged_post_expert_norm` fwd+bwd against compile-only TPU topologies."""

  _DEFAULT_TOPOLOGIES = ("v6e:1x1", "tpu7x=1x1x1")

  def _assert_post_expert_norm_aot_compiles(self, *, is_3d, dim, dtype, has_weights, cap=256, block_m=256):
    """AOT-compiles `fused_ragged_post_expert_norm` fwd+bwd across target TPU topologies."""
    raw_topos = os.environ.get("MAXTEXT_MUSE_SPARK_AOT_TOPOLOGIES", "").strip()
    explicit = bool(raw_topos)
    topology_names = (
        [name.strip() for name in raw_topos.split(",") if name.strip()] if explicit else list(self._DEFAULT_TOPOLOGIES)
    )
    pspec = jax.sharding.PartitionSpec()

    def local_loss(xa, sa, wa, proj, cnt):
      h = jnp.dot(xa, jnp.eye(dim, dtype=dtype))
      buf = h.reshape(cap, dim // 128, 128) if is_3d else h
      y = muse_spark_post_expert_norm.fused_ragged_post_expert_norm(
          buf,
          sa,
          cnt,
          sorted_weights=wa if has_weights else None,
          epsilon=1e-8,
          block_m=block_m,
          is_tpu=True,
      ).reshape(cap, dim)
      valid = jnp.arange(cap, dtype=jnp.int32)[:, None] < cnt
      z = jnp.dot(jnp.where(valid, y, jnp.zeros((), dtype)), proj)
      return jnp.sum(z.astype(jnp.float32))

    def compile_for_topology(topology_name: str):
      try:
        topo = topologies.get_topology_desc(topology_name, platform="tpu")
      except RuntimeError as exc:
        if not explicit and "not installed" in str(exc).lower():
          self.skipTest(f"Requires TPU-enabled JAX (libtpu) for compile-only TPU AOT tests: {exc}")
        raise
      mesh = jax.sharding.Mesh(np.array(topo.devices), ("x",))
      replicated = jax.sharding.NamedSharding(mesh, pspec)
      x_spec = jax.ShapeDtypeStruct((cap, dim), dtype, sharding=replicated)
      s_spec = jax.ShapeDtypeStruct((dim,), dtype, sharding=replicated)
      w_spec = jax.ShapeDtypeStruct((cap,), jnp.float32, sharding=replicated)
      p_spec = jax.ShapeDtypeStruct((dim, 128), dtype, sharding=replicated)
      c_spec = jax.ShapeDtypeStruct((), jnp.int32, sharding=replicated)
      mapped_loss = jax.shard_map(
          local_loss,
          mesh=mesh,
          in_specs=(pspec, pspec, pspec, pspec, pspec),
          out_specs=pspec,
          check_vma=False,
      )
      with jax.set_mesh(mesh):
        return (
            jax.jit(jax.value_and_grad(mapped_loss, argnums=(0, 1, 2)))
            .lower(x_spec, s_spec, w_spec, p_spec, c_spec)
            .compile()
        )

    for topology_name in topology_names:
      with self.subTest(topology=topology_name):
        self.assertIn("tpu_custom_call", compile_for_topology(topology_name).as_text())

  @parameterized.named_parameters(
      {"testcase_name": "2d_bf16_d512_weighted", "is_3d": False, "dim": 512, "dtype": jnp.bfloat16, "has_weights": True},
      {"testcase_name": "2d_f32_d512_weighted", "is_3d": False, "dim": 512, "dtype": jnp.float32, "has_weights": True},
      {"testcase_name": "3d_bf16_d512_weighted", "is_3d": True, "dim": 512, "dtype": jnp.bfloat16, "has_weights": True},
  )
  def test_post_expert_norm_aot_compiles(self, is_3d, dim, dtype, has_weights):
    self._assert_post_expert_norm_aot_compiles(is_3d=is_3d, dim=dim, dtype=dtype, has_weights=has_weights)

  @parameterized.named_parameters(
      {"testcase_name": "2d_bf16_d128_weighted", "is_3d": False, "dim": 128, "dtype": jnp.bfloat16, "has_weights": True},
      {"testcase_name": "2d_bf16_d384_weighted", "is_3d": False, "dim": 384, "dtype": jnp.bfloat16, "has_weights": True},
      {
          "testcase_name": "2d_bf16_d512_unweighted",
          "is_3d": False,
          "dim": 512,
          "dtype": jnp.bfloat16,
          "has_weights": False,
      },
      {"testcase_name": "2d_f32_d128_weighted", "is_3d": False, "dim": 128, "dtype": jnp.float32, "has_weights": True},
      {
          "testcase_name": "2d_bf16_d2816_unaligned_cap_bm128",
          "is_3d": False,
          "dim": 2816,
          "dtype": jnp.bfloat16,
          "has_weights": True,
          "cap": 300,
          "block_m": 128,
      },
      {
          "testcase_name": "2d_bf16_d4096_weighted",
          "is_3d": False,
          "dim": 4096,
          "dtype": jnp.bfloat16,
          "has_weights": True,
      },
      {"testcase_name": "3d_bf16_d2816_weighted", "is_3d": True, "dim": 2816, "dtype": jnp.bfloat16, "has_weights": True},
      {"testcase_name": "3d_bf16_d4096_weighted", "is_3d": True, "dim": 4096, "dtype": jnp.bfloat16, "has_weights": True},
      {"testcase_name": "3d_f32_d512_weighted", "is_3d": True, "dim": 512, "dtype": jnp.float32, "has_weights": True},
  )
  @pytest.mark.scheduled_only
  def test_post_expert_norm_aot_compiles_extended(self, is_3d, dim, dtype, has_weights, cap=256, block_m=256):
    self._assert_post_expert_norm_aot_compiles(
        is_3d=is_3d, dim=dim, dtype=dtype, has_weights=has_weights, cap=cap, block_m=block_m
    )


if __name__ == "__main__":
  absltest.main()
