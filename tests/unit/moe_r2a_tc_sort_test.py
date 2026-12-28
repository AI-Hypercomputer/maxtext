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

"""Unit and TPU tests for `moe_r2a_tc_sort` (3D ragged all-to-all + TensorCore local sort)."""

from __future__ import annotations

import contextlib
import dataclasses
import re
import types
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
from flax.linen import partitioning as nn_partitioning
import jax
import jax.numpy as jnp
from jax.sharding import Mesh, PartitionSpec as P
import numpy as np
import pytest
import qwix

from maxtext.configs import pyconfig
from maxtext.kernels.ragged import ragged_sort
from maxtext.kernels.ragged import ragged_sort_tc
from maxtext.layers import moe
from maxtext.layers.initializers import nd_dense_init
from maxtext.utils import maxtext_utils
from tests.utils import linen_wrappers
from tests.utils.cpu_ragged_all_to_all import cpu_ragged_all_to_all_lowering
from tests.utils.test_helpers import get_test_config_path


_NUM_SHARDS = 4
_GMM_V2_SMALL_MLP_TILES = {f"{w}_tile_{p}_mlp_dim": 256 for w in ("wi", "wo") for p in ("fwd", "dlhs", "drhs")}


def _nan_empty(shape, dtype, **unused_kwargs):
  """Poisoned `jax.lax.empty` replacement that fills buffers with NaN or -99."""
  fill = jnp.nan if jnp.issubdtype(dtype, jnp.floating) else -99
  return jnp.full(shape, fill, dtype=dtype)


def _cpu_config(run_name: str, **overrides):
  """Returns a tiny CPU-runnable RoutedMoE config for ragged all-to-all tests."""
  kwargs = {
      "run_name": run_name,
      "enable_checkpointing": False,
      "model_name": "deepseek3-tiny",
      "override_model_config": True,
      "hardware": "cpu",
      "dtype": "float32",
      "weight_dtype": "float32",
      "matmul_precision": "highest",
      "float32_gate_logits": True,
      "num_experts": 4,
      "num_experts_per_tok": 2,
      "base_emb_dim": 1024,
      "base_mlp_dim": 128,
      "base_moe_mlp_dim": 128,
      "megablox": False,
      "use_tokamax_gmm": False,
      "sparse_matmul": True,
      "use_ring_of_experts": False,
      "use_ragged_sort": True,
      "per_device_batch_size": 1,
      "max_target_length": 4,
      "ici_expert_parallelism": _NUM_SHARDS,
      **overrides,
  }
  return pyconfig.initialize([None, get_test_config_path()], **kwargs)


def _tpu_config(run_name: str, **overrides):
  """Returns a tiny 4-chip TPU RoutedMoE config for ragged all-to-all tests."""
  kwargs = {
      "run_name": run_name,
      "enable_checkpointing": False,
      "model_name": "qwen3-30b-a3b",
      "override_model_config": True,
      "dtype": "bfloat16",
      "weight_dtype": "float32",
      "float32_gate_logits": True,
      "num_experts": 8,
      "num_experts_per_tok": 2,
      "base_emb_dim": 1024,
      "base_mlp_dim": 256,
      "base_moe_mlp_dim": 256,
      "sparse_matmul": True,
      "use_ring_of_experts": False,
      "use_ragged_sort": True,
      "per_device_batch_size": 1,
      "max_target_length": 32,
      "ici_expert_parallelism": _NUM_SHARDS,
      **overrides,
  }
  return pyconfig.initialize([None, get_test_config_path()], **kwargs)


def _build_moe_model(cfg, mesh: Mesh):
  """Builds (and optionally Qwix-quantizes) a `RoutedMoE` linen model."""
  model = linen_wrappers.to_linen(
      moe.RoutedMoE,
      name="MoeBlock",
      config=cfg,
      num_experts=cfg.num_experts,
      num_experts_per_tok=cfg.num_experts_per_tok,
      mesh=mesh,
      kernel_init=nd_dense_init(1.0, "fan_in", "truncated_normal"),
      kernel_axes=("embed", "mlp"),
      intermediate_dim=cfg.mlp_dim,
      dtype=cfg.dtype,
  )
  if cfg.quantization:
    if not (cfg.quantization == "fp8_full" and cfg.use_qwix_quantization):
      raise ValueError("Only fp8_full with qwix quantization is supported here.")
    rule = [
        qwix.QtRule(
            module_path=".*",
            weight_qtype=jnp.float8_e4m3fn,
            act_qtype=jnp.float8_e4m3fn,
            bwd_qtype=jnp.float8_e5m2,
            weight_calibration_method=cfg.weight_quantization_calibration_method,
            act_calibration_method=cfg.act_quantization_calibration_method,
            bwd_calibration_method=cfg.bwd_quantization_calibration_method,
            op_names=("gmm", "ragged_dot"),
        ),
    ]
    model = qwix.quantize_model(model, qwix.QtProvider(rule))
  return model


def _walk_jaxpr_eqns(jaxpr):
  """Yields every equation across nested sub-jaxprs (`closed_jaxpr` or `jaxpr`)."""
  inner = jaxpr.jaxpr if hasattr(jaxpr, "jaxpr") else jaxpr
  for eqn in inner.eqns:
    yield eqn, inner
    for val in eqn.params.values():
      if hasattr(val, "eqns") or (hasattr(val, "jaxpr") and hasattr(val.jaxpr, "eqns")):
        yield from _walk_jaxpr_eqns(val)
    if eqn.primitive.name == "custom_vjp_call":
      for sub_name in ("fun_jaxpr", "call_jaxpr"):
        sub = eqn.params.get(sub_name)
        if sub is not None and (hasattr(sub, "eqns") or hasattr(sub, "jaxpr")):
          yield from _walk_jaxpr_eqns(sub)


def _routing_for_shards(num_shards: int, rows_per_shard: int, seed: int = 0, full: bool = False):
  """Generates consistent `[num_shards, num_shards]` ragged A2A routing metadata."""
  if full:
    sizes = np.full((num_shards, num_shards), rows_per_shard // num_shards, np.int32)
  else:
    rng = np.random.default_rng(seed)
    sizes = rng.integers(0, max(2, rows_per_shard // num_shards), size=(num_shards, num_shards)).astype(np.int32)
    sizes[0, 1] = 0
    if num_shards > 2:
      sizes[2, 2] = 0
  input_offsets = np.cumsum(sizes, axis=1) - sizes
  output_offsets = np.cumsum(sizes, axis=0) - sizes
  recv_sizes = sizes.T
  return sizes, tuple(jnp.asarray(a, jnp.int32) for a in (input_offsets, sizes, output_offsets, recv_sizes))


def _assert_loss_and_grads_close(test_case, ref, got, *, rtol: float = 1e-2, scale: float = 8e-2, exact: bool = False):
  """Asserts `(loss, x_grad, param_grads)` match closely and `x_grad` is nonzero."""
  loss_ref, grads_ref, x_grad_ref = ref
  loss_got, grads_got, x_grad_got = got

  test_case.assertGreater(
      float(jnp.max(jnp.abs(x_grad_ref.astype(jnp.float32)))),
      0.0,
      "Reference hidden-state gradient is all zero",
  )

  if exact:
    np.testing.assert_array_equal(np.asarray(loss_got), np.asarray(loss_ref), err_msg="Loss mismatch")
    np.testing.assert_array_equal(
        np.asarray(x_grad_got.astype(jnp.float32)),
        np.asarray(x_grad_ref.astype(jnp.float32)),
        err_msg="Hidden-state gradient mismatch",
    )
    leaves_ref, treedef_ref = jax.tree_util.tree_flatten_with_path(grads_ref)
    leaves_got, treedef_got = jax.tree_util.tree_flatten_with_path(grads_got)
    test_case.assertEqual(treedef_ref, treedef_got)
    for (path, g_ref), (_, g_got) in zip(leaves_ref, leaves_got):
      np.testing.assert_array_equal(
          np.asarray(g_got.astype(jnp.float32)),
          np.asarray(g_ref.astype(jnp.float32)),
          err_msg=f"Grad mismatch at {jax.tree_util.keystr(path)}",
      )
    return

  loss_ref32 = float(jnp.asarray(loss_ref, jnp.float32))
  loss_got32 = float(jnp.asarray(loss_got, jnp.float32))
  test_case.assertTrue(
      np.isclose(loss_got32, loss_ref32, rtol=rtol, atol=max(1e-5, rtol * abs(loss_ref32))),
      msg=f"Loss mismatch: got={loss_got32} ref={loss_ref32}",
  )

  x_ref32 = np.asarray(x_grad_ref.astype(jnp.float32))
  x_got32 = np.asarray(x_grad_got.astype(jnp.float32))
  x_atol = max(1e-5, scale * float(np.max(np.abs(x_ref32))))
  np.testing.assert_allclose(x_got32, x_ref32, rtol=rtol, atol=x_atol, err_msg="Hidden-state gradient mismatch")

  leaves_ref, treedef_ref = jax.tree_util.tree_flatten_with_path(grads_ref)
  leaves_got, treedef_got = jax.tree_util.tree_flatten_with_path(grads_got)
  test_case.assertEqual(treedef_ref, treedef_got)
  for (path, g_ref), (_, g_got) in zip(leaves_ref, leaves_got):
    g_ref32 = np.asarray(g_ref.astype(jnp.float32))
    g_got32 = np.asarray(g_got.astype(jnp.float32))
    atol = max(1e-5, scale * float(np.max(np.abs(g_ref32))))
    np.testing.assert_allclose(
        g_got32, g_ref32, rtol=rtol, atol=atol, err_msg=f"Grad mismatch at {jax.tree_util.keystr(path)}"
    )


class MoER2aTcSortConfigTest(parameterized.TestCase):
  """Validation tests for `moe_r2a_tc_sort`."""

  def setUp(self):
    super().setUp()
    if jax.devices()[0].platform == "tpu":
      self.skipTest("Config validation runs on CPU.")

  def test_config_validation(self):
    """Checks default False, valid 2D/3D configs, and invalid flag combinations."""
    self.assertFalse(_cpu_config("r2a_tc_default").moe_r2a_tc_sort)

    for extra in (
        {"moe_tc_ragged_3d_gmm": False},
        {"moe_tc_ragged_3d_gmm": True, "use_tokamax_gmm": True, "use_gmm_v2": True, **_GMM_V2_SMALL_MLP_TILES},
    ):
      cfg = _cpu_config("r2a_tc_valid", moe_r2a_tc_sort=True, **extra)
      self.assertTrue(cfg.moe_r2a_tc_sort)
      self.assertEqual(cfg.moe_tc_ragged_3d_gmm, extra["moe_tc_ragged_3d_gmm"])

    invalid_cases = (
        ({"use_ragged_sort": False}, "use_ragged_sort=True"),
        ({"use_ring_of_experts": True}, "use_ring_of_experts=False"),
        ({"use_te_grouped_gemm": True}, "use_te_grouped_gemm=True"),
        (
            {"moe_tc_ragged_3d_gmm": True, "use_tokamax_gmm": False, "use_gmm_v2": False},
            "use_tokamax_gmm=True and use_gmm_v2=True",
        ),
        (
            {
                "moe_tc_ragged_3d_gmm": True,
                "use_tokamax_gmm": True,
                "use_gmm_v2": True,
                "mlp_bias": True,
                **_GMM_V2_SMALL_MLP_TILES,
            },
            "mlp_bias",
        ),
    )
    for overrides, msg_pattern in invalid_cases:
      with self.assertRaisesRegex(ValueError, msg_pattern):
        _cpu_config("r2a_tc_invalid", moe_r2a_tc_sort=True, **overrides)


@pytest.mark.cpu_only
class MoER2aTcSortCpuTest(parameterized.TestCase):
  """CPU parity, fallback, empty-buffer, 3D collective, and jaxpr contract tests."""

  def setUp(self):
    super().setUp()
    if jax.devices()[0].platform == "tpu":
      self.skipTest("CPU unit tests run on CPU devices.")
    if jax.device_count() < _NUM_SHARDS:
      self.skipTest(f"Needs {_NUM_SHARDS} CPU devices, got {jax.device_count()}.")
    self.mesh = Mesh(np.array(jax.devices()[:_NUM_SHARDS]), ("expert",))

  def _run_local_permute_parity(self, ragged_buffer_factor: float, keep_3d: bool, mask_padding: bool):
    """Compares `RoutedMoE.local_permute_tc` and `tc_unsort_reduce` against `local_permute` + `a2a_ragged_unsort`."""
    num_experts = 8
    ep_size = _NUM_SHARDS
    local_expert_size = num_experts // ep_size
    rows = 12
    emb_dim = 1024
    rng = jax.random.PRNGKey(42)
    x = jax.random.normal(rng, (rows, emb_dim), dtype=jnp.float32)

    # Skewed [ep_size, num_experts] routing leaving shard 3 empty (experts 6, 7 == 0) to cover zero-valid shards.
    global_group_sizes = jnp.array(
        [
            [2, 1, 1, 0, 1, 1, 0, 0],
            [1, 2, 0, 2, 0, 1, 0, 0],
            [1, 0, 1, 0, 1, 0, 0, 0],
            [0, 0, 1, 0, 0, 0, 0, 0],
        ],
        dtype=jnp.int32,
    )
    valid_end_ref = [
        int(global_group_sizes[:, s * local_expert_size : (s + 1) * local_expert_size].sum()) for s in range(ep_size)
    ]
    self.assertEqual(valid_end_ref[-1], 0)

    for shard_index in range(ep_size):
      s_ref, idx_ref, gs_ref, eid_ref = moe.RoutedMoE.local_permute(
          x,
          global_group_sizes,
          local_expert_size,
          shard_index=shard_index,
          use_ragged_sort=True,
          ragged_buffer_factor=ragged_buffer_factor,
          zero_tail=True,
      )
      x_tc_in = x.reshape(rows, emb_dim // 128, 128)
      s_tc, idx_tc, gs_tc, eid_tc, tc_routing = moe.RoutedMoE.local_permute_tc(
          x_tc_in,
          global_group_sizes,
          local_expert_size,
          shard_index=shard_index,
          ragged_buffer_factor=ragged_buffer_factor,
          mask_padding=mask_padding,
          keep_3d=keep_3d,
          is_tpu=False,
      )
      if keep_3d:
        self.assertEqual(s_tc.shape, (s_ref.shape[0], emb_dim // 128, 128))
        s_tc_2d = s_tc.reshape(s_ref.shape)
      else:
        self.assertEqual(s_tc.shape, s_ref.shape)
        s_tc_2d = s_tc

      valid = min(valid_end_ref[shard_index], s_ref.shape[0])
      np.testing.assert_array_equal(np.asarray(idx_tc[:valid]), np.asarray(idx_ref[:valid]))
      np.testing.assert_array_equal(np.asarray(gs_tc), np.asarray(gs_ref))
      self.assertIsNotNone(tc_routing)
      np.testing.assert_array_equal(np.asarray(eid_tc[:valid]), np.asarray(eid_ref[:valid]))
      np.testing.assert_allclose(np.asarray(s_tc_2d[:valid]), np.asarray(s_ref[:valid]), atol=1e-6)
      if mask_padding:
        np.testing.assert_array_equal(np.asarray(s_tc_2d[valid:]), 0.0)

      # Verify tc_unsort_reduce forward and grad match a2a_ragged_unsort wrt sorted tokens.
      inv_idx_ref = jnp.argsort(idx_ref)
      tc_input = s_ref.reshape(s_ref.shape[0], emb_dim // 128, 128) if keep_3d else s_ref
      out_ref = ragged_sort.a2a_ragged_unsort(
          s_ref,
          inv_idx_ref,
          jnp.asarray(valid_end_ref[shard_index], jnp.int32),
          zero_tail=mask_padding,
      )
      out_tc3d = ragged_sort_tc.tc_unsort_reduce(
          tc_input,
          tc_routing,
          rows,
          1,
          (1024, 0, keep_3d, True, False),
          mask_padding,
      )
      self.assertEqual(out_tc3d.shape, (rows, emb_dim // 128, 128))
      out_tc2d = out_tc3d.reshape(rows, emb_dim)
      np.testing.assert_allclose(np.asarray(out_tc2d[:valid]), np.asarray(out_ref[:valid]), rtol=1e-5, atol=1e-5)
      if mask_padding:
        np.testing.assert_array_equal(np.asarray(out_ref[valid:]), 0.0)
        np.testing.assert_array_equal(np.asarray(out_tc2d[valid:]), 0.0)

      probe_weights = jax.random.normal(jax.random.PRNGKey(99 + shard_index), (rows, emb_dim), dtype=jnp.float32)
      loss_weights = probe_weights if mask_padding else jnp.where((jnp.arange(rows) < valid)[:, None], probe_weights, 0.0)

      def _ref_unsort(tokens, ir=inv_idx_ref, ve=valid_end_ref[shard_index], w=loss_weights):
        out = ragged_sort.a2a_ragged_unsort(
            tokens,
            ir,
            jnp.asarray(ve, jnp.int32),
            zero_tail=mask_padding,
        )
        return jnp.sum(out[:rows] * w)

      def _tc_unsort(tokens, tr=tc_routing, w=loss_weights):
        out3d = ragged_sort_tc.tc_unsort_reduce(
            tokens,
            tr,
            rows,
            1,
            (1024, 0, keep_3d, True, False),
            mask_padding,
        )
        self.assertEqual(out3d.shape, (rows, emb_dim // 128, 128))
        out2d = out3d.reshape(rows, emb_dim)
        return jnp.sum(out2d * w)

      ref_val, ref_grad = jax.value_and_grad(_ref_unsort)(s_ref)
      tc_val, tc_grad = jax.value_and_grad(_tc_unsort)(tc_input)
      tc_grad_2d = tc_grad.reshape(s_ref.shape)
      np.testing.assert_allclose(np.asarray(tc_val), np.asarray(ref_val), rtol=1e-5, atol=1e-5)
      np.testing.assert_allclose(np.asarray(tc_grad_2d[:valid]), np.asarray(ref_grad[:valid]), rtol=1e-5, atol=1e-5)
      if mask_padding:
        np.testing.assert_array_equal(np.asarray(tc_grad_2d[valid:]), 0.0)

  def test_local_permute_tc_pr(self):
    self._run_local_permute_parity(-1.0, False, True)
    self._run_local_permute_parity(0.5, True, True)

  @pytest.mark.scheduled_only
  @parameterized.product(
      ragged_buffer_factor=(-1.0, 0.5, 1.0),
      keep_3d=(False, True),
      mask_padding=(False, True),
  )
  def test_local_permute_tc_sweep_scheduled(self, ragged_buffer_factor, keep_3d, mask_padding):
    self._run_local_permute_parity(ragged_buffer_factor, keep_3d, mask_padding)

  def _run_fallback_check(self, overrides: dict, is_tpu_mesh_mock: bool):
    """Verifies one runtime fallback warns once, leaves `local_tc_routing=None`, and matches reference."""
    moe._R2A_TC_SORT_WARNED.clear()  # pylint: disable=protected-access
    captured_meta = []
    orig_meta = moe.RouteMetadata

    def _spy_meta(*args, **kwargs):
      meta = orig_meta(*args, **kwargs)
      captured_meta.append(meta.local_tc_routing)
      return meta

    cfg = _cpu_config("r2a_tc_fallback", moe_r2a_tc_sort=True, **overrides)
    cfg_ref = _cpu_config("r2a_tc_fallback_ref", moe_r2a_tc_sort=False, **overrides)
    mesh = Mesh(maxtext_utils.create_device_mesh(cfg), cfg.mesh_axes)
    rng = jax.random.PRNGKey(3)
    hidden = jax.random.normal(
        rng,
        (int(cfg.per_device_batch_size) * jax.device_count(), cfg.max_target_length, cfg.base_emb_dim),
    )
    model_tc = _build_moe_model(cfg, mesh)
    model_ref = _build_moe_model(cfg_ref, mesh)

    with jax.set_mesh(mesh), nn_partitioning.axis_rules(cfg.logical_axis_rules), cpu_ragged_all_to_all_lowering():
      variables = jax.jit(lambda: linen_wrappers.init_variables(model_ref, {"params": rng, "dropout": rng}))()

      with (
          mock.patch.object(moe.fsdp_prefetch, "is_tpu_mesh", return_value=is_tpu_mesh_mock),
          mock.patch.object(moe.max_logging, "warning", wraps=moe.max_logging.warning) as warn_spy,
          mock.patch.object(moe, "RouteMetadata", side_effect=_spy_meta),
      ):
        jit_tc = jax.jit(lambda p, x: model_tc.apply({"params": p}, x)[0])
        out_tc = jit_tc(variables["params"], hidden)
        out_tc_2 = jax.jit(lambda p, x: model_tc.apply({"params": p}, x)[0])(variables["params"], hidden)

      out_ref = jax.jit(lambda p, x: model_ref.apply({"params": p}, x)[0])(variables["params"], hidden)

    self.assertEqual(warn_spy.call_count, 1)
    self.assertIn("moe_r2a_tc_sort", warn_spy.call_args.args[0])
    self.assertNotEmpty(captured_meta)
    self.assertTrue(all(m is None for m in captured_meta))
    np.testing.assert_allclose(np.asarray(out_tc), np.asarray(out_ref), atol=1e-5)
    np.testing.assert_allclose(np.asarray(out_tc_2), np.asarray(out_ref), atol=1e-5)
    return warn_spy.call_args.args[0]

  def test_fallback_warnings_and_routing_metadata_pr(self):
    self._run_fallback_check({"base_emb_dim": 512}, True)
    # Access pltpu via moe to satisfy Bazel strict_deps without adding a pallas test dep.
    base_info = moe.pltpu.get_tpu_info_for_chip(moe.pltpu.ChipVersion.TPU_V6E, 1)
    for sublanes, lanes, emb_dim, expected_msg in (
        (16, 128, 1024, "% 2048 == 0"),
        (8, 256, 2048, "tile lanes == 128"),
    ):
      fake_info = dataclasses.replace(base_info, num_sublanes=sublanes, num_lanes=lanes)
      fake_pltpu = types.SimpleNamespace(get_tpu_info=lambda info=fake_info: info, is_tpu_device=lambda: True)
      with mock.patch.object(moe, "pltpu", fake_pltpu):
        msg = self._run_fallback_check({"base_emb_dim": emb_dim}, True)
      self.assertIn(expected_msg, msg)

  def test_ep1_skip_token_gather_no_crash_and_fallback_pr(self):
    """Covers `num_ep == 1` + `skip_token_gather=True` (`x=None`) and `ep=1` fallback warning."""
    from flax import nnx  # pylint: disable=g-import-not-at-top,import-outside-toplevel

    # 1. With `moe_use_fused_gmm3d=True`, `permute` returns `x=None` (`skip_token_gather=True`); `moe_r2a_tc_sort=False`
    # must not dereference `x.dtype` at the `num_ep == 1` fallback guard.
    cfg_fused = pyconfig.initialize(
        [None, get_test_config_path()],
        run_name="r2a_tc_fused_ep1",
        enable_checkpointing=False,
        skip_jax_distributed_system=True,
        hardware="cpu",
        decoder_block="qwen3_moe",
        base_emb_dim=256,
        base_mlp_dim=128,
        base_moe_mlp_dim=128,
        base_num_query_heads=4,
        base_num_kv_heads=2,
        head_dim=64,
        num_experts=8,
        num_experts_per_tok=2,
        mlp_activations=["silu", "linear"],
        per_device_batch_size=1,
        max_target_length=8,
        ici_fsdp_parallelism=4,
        dtype="float32",
        weight_dtype="float32",
        matmul_precision="highest",
        sparse_matmul=True,
        megablox=True,
        use_tokamax_gmm=True,
        use_gmm_v2=True,
        use_custom_sort_vjp=True,
        moe_flat_fsdp_weights=True,
        moe_use_direct_token_gather=True,
        moe_use_fused_gmm3d=True,
        moe_r2a_tc_sort=False,
        capacity_factor=-1.0,
        load_balance_loss_weight=0.0,
        float32_gate_logits=True,
    )
    mesh_ep1 = Mesh(maxtext_utils.create_device_mesh(cfg_fused), cfg_fused.mesh_axes)
    with jax.set_mesh(mesh_ep1), nn_partitioning.axis_rules(cfg_fused.logical_axis_rules):
      fused_moe = moe.RoutedMoE(
          config=cfg_fused,
          num_experts=cfg_fused.num_experts,
          num_experts_per_tok=cfg_fused.num_experts_per_tok,
          mesh=mesh_ep1,
          kernel_init=nd_dense_init(1.0, "fan_in", "truncated_normal"),
          kernel_axes=("embed", "mlp"),
          intermediate_dim=cfg_fused.moe_mlp_dim,
          dtype=cfg_fused.dtype,
          weight_dtype=cfg_fused.weight_dtype,
          rngs=nnx.Rngs(params=0),
      )
      nnx.pop(fused_moe, nnx.Intermediate)
      graphdef, params, rest = nnx.split(fused_moe, nnx.Param, ...)
      rng = jax.random.PRNGKey(5)
      hidden_fused = jax.random.normal(
          rng,
          (int(cfg_fused.per_device_batch_size) * jax.device_count(), cfg_fused.max_target_length, 256),
          dtype=jnp.float32,
      )
      out_fused = jax.jit(lambda p, x: nnx.merge(graphdef, p, rest)(x)[0])(params, hidden_fused)
    self.assertTrue(np.all(np.isfinite(np.asarray(out_fused))))

    # 2. When `moe_r2a_tc_sort=True` encounters an `ep=1` mesh at runtime, it warns once and matches `False`.
    moe._R2A_TC_SORT_WARNED.clear()  # pylint: disable=protected-access
    cfg_tc = _cpu_config("r2a_tc_ep1_warn", moe_r2a_tc_sort=True)
    cfg_ref = _cpu_config("r2a_tc_ep1_ref", moe_r2a_tc_sort=False)
    model_tc = _build_moe_model(cfg_tc, mesh_ep1)
    model_ref = _build_moe_model(cfg_ref, mesh_ep1)
    hidden = jax.random.normal(
        rng, (int(cfg_tc.per_device_batch_size) * jax.device_count(), cfg_tc.max_target_length, cfg_tc.base_emb_dim)
    )
    with jax.set_mesh(mesh_ep1), nn_partitioning.axis_rules(cfg_tc.logical_axis_rules):
      vars_ep1 = jax.jit(lambda: linen_wrappers.init_variables(model_ref, {"params": rng, "dropout": rng}))()
      with mock.patch.object(moe.max_logging, "warning", wraps=moe.max_logging.warning) as warn_spy:
        out_tc = jax.jit(lambda p, x: model_tc.apply({"params": p}, x)[0])(vars_ep1["params"], hidden)
      out_ref = jax.jit(lambda p, x: model_ref.apply({"params": p}, x)[0])(vars_ep1["params"], hidden)
    self.assertEqual(warn_spy.call_count, 1)
    self.assertIn("num_ep=1", warn_spy.call_args.args[0])
    np.testing.assert_allclose(np.asarray(out_tc), np.asarray(out_ref), atol=1e-5)

  @pytest.mark.scheduled_only
  @parameterized.named_parameters(
      ("non_tpu_mesh", {"base_emb_dim": 1024}, False),
      ("quantized_r2a_wire", {"base_emb_dim": 1024, "moe_quantize_dispatch_fwd_method": "rowwise"}, True),
      ("tp_gt_one", {"base_emb_dim": 1024, "ici_expert_parallelism": 2, "ici_tensor_parallelism": 2}, True),
  )
  def test_fallback_warnings_and_routing_metadata_scheduled(self, overrides, is_tpu_mesh_mock):
    self._run_fallback_check(overrides, is_tpu_mesh_mock)

  def _run_routed_moe_parity(
      self,
      *,
      common_overrides: dict,
      tc_overrides: dict | None = None,
      use_token_mask: bool = False,
      empty_shard: bool = False,
      poison_empty: bool = False,
      exact: bool = True,
  ):
    """Runs `RoutedMoE` value+grad for `moe_r2a_tc_sort` vs False with shared weights/inputs."""
    cfg_ref = _cpu_config("r2a_tc_cpu_ref", moe_r2a_tc_sort=False, **common_overrides)
    cfg_tc = _cpu_config("r2a_tc_cpu_tc", moe_r2a_tc_sort=True, **common_overrides, **(tc_overrides or {}))
    mesh = Mesh(maxtext_utils.create_device_mesh(cfg_ref), cfg_ref.mesh_axes)

    batch = int(cfg_ref.per_device_batch_size) * jax.device_count()
    seq = cfg_ref.max_target_length
    emb = cfg_ref.base_emb_dim
    rng = jax.random.PRNGKey(11)
    hidden = jax.random.normal(rng, (batch, seq, emb), dtype=cfg_ref.dtype)
    if empty_shard:
      # Route only to experts [0..2] so EP shard 3 receives 0 valid tokens.
      forced_experts = jnp.broadcast_to(jnp.array([0, 2], dtype=jnp.int32), (batch, seq, cfg_ref.num_experts_per_tok))
    else:
      forced_experts = None

    token_mask = None
    if use_token_mask:
      mask_np = np.ones((batch, seq), dtype=bool)
      mask_np[0, -2:] = False
      mask_np[-1, 0] = False
      token_mask = jnp.asarray(mask_np)

    model_ref = _build_moe_model(cfg_ref, mesh)
    model_tc = _build_moe_model(cfg_tc, mesh)

    with jax.set_mesh(mesh), nn_partitioning.axis_rules(cfg_ref.logical_axis_rules):
      variables = jax.jit(lambda: linen_wrappers.init_variables(model_ref, {"params": rng, "dropout": rng}))()

      def _run_model(model, *, use_nan_empty: bool):
        empty_ctx = mock.patch("jax.lax.empty", side_effect=_nan_empty) if use_nan_empty else mock.MagicMock()
        with mock.patch.object(moe.fsdp_prefetch, "is_tpu_mesh", return_value=True), empty_ctx as empty_spy:

          @jax.jit
          def _eval(params, x):
            def _loss(p, inp):
              out, lb_loss, _ = model.apply(
                  {"params": p},
                  inp,
                  forced_routed_experts=forced_experts,
                  token_mask=token_mask,
              )
              loss = jnp.mean(out.astype(jnp.float32) ** 2)
              if lb_loss is not None:
                loss = loss + 0.01 * jnp.asarray(lb_loss, jnp.float32)
              return loss, out

            (loss, out), (grads, x_grad) = jax.value_and_grad(_loss, argnums=(0, 1), has_aux=True)(params, x)
            return loss, grads, x_grad, out

          loss, grads, x_grad, out = _eval(variables["params"], hidden)
          if use_nan_empty:
            self.assertGreater(empty_spy.call_count, 0)
        return loss, grads, x_grad, out

      with cpu_ragged_all_to_all_lowering():
        ref_loss, ref_grads, ref_x_grad, ref_out = _run_model(model_ref, use_nan_empty=False)
        tc_loss, tc_grads, tc_x_grad, tc_out = _run_model(model_tc, use_nan_empty=poison_empty)

    if use_token_mask:
      np.testing.assert_array_equal(np.asarray(tc_out)[~np.asarray(token_mask)], 0.0)
    self.assertTrue(np.isfinite(np.asarray(tc_loss)))
    self.assertTrue(np.all(np.isfinite(np.asarray(tc_x_grad))))
    self.assertTrue(all(np.all(np.isfinite(np.asarray(g))) for g in jax.tree_util.tree_leaves(tc_grads)))
    _assert_loss_and_grads_close(
        self,
        (ref_loss, ref_grads, ref_x_grad),
        (tc_loss, tc_grads, tc_x_grad),
        rtol=1e-4 if exact else 2e-2,
        scale=1e-4 if exact else 8e-2,
    )
    return ref_out, tc_out

  def test_routed_moe_ep4_parity_and_nan_empty_pr(self):
    """Covers `a2a_ragged_sort/unsort(zero_tail=False)` poisoning plus dropless masked/empty-shard EP=4 parity."""
    rows = 16
    emb_dim = 1024
    x = jax.random.normal(jax.random.PRNGKey(1), (rows, emb_dim), dtype=jnp.float32)
    sort_idx = jnp.array([3, 1, 7, 2, 0, 4, 5, 6] + [0] * (rows - 8), dtype=jnp.int32)
    revert_idx = jnp.pad(jnp.argsort(sort_idx[:8], stable=True).astype(jnp.int32), (0, rows - 8))
    valid_end = jnp.asarray(8, dtype=jnp.int32)

    ref_sorted = ragged_sort.a2a_ragged_sort(x, sort_idx, valid_end, zero_tail=True)
    ref_unsorted = ragged_sort.a2a_ragged_unsort(ref_sorted, revert_idx, valid_end, zero_tail=True)
    s_nozero = jax.jit(lambda inp: ragged_sort.a2a_ragged_sort(inp, sort_idx, valid_end, zero_tail=False))(x)
    np.testing.assert_allclose(np.asarray(s_nozero[:8]), np.asarray(ref_sorted[:8]))

    def _unsort_valid_loss(s_in):
      return jnp.sum(ragged_sort.a2a_ragged_unsort(s_in, revert_idx, valid_end, zero_tail=False)[:8] ** 2)

    val_poison, ds_poison = jax.jit(jax.value_and_grad(_unsort_valid_loss))(ref_sorted.at[8:].set(jnp.nan))
    self.assertTrue(np.isfinite(np.asarray(val_poison)))
    self.assertTrue(np.all(np.isfinite(np.asarray(ds_poison[:8]))))
    np.testing.assert_allclose(np.asarray(val_poison), float(jnp.sum(ref_unsorted[:8] ** 2)))

    # Dropless masked + empty-shard EP=4 parity under poisoned `jax.lax.empty`.
    self._run_routed_moe_parity(
        common_overrides={"ragged_buffer_factor": -1.0},
        use_token_mask=True,
        empty_shard=True,
        poison_empty=True,
        exact=True,
    )

  @pytest.mark.scheduled_only
  @parameterized.product(
      dtype=("float32", "bfloat16"),
      ragged_buffer_factor=(-1.0, 0.5, 1.0),
      mlp_bias=(False, True),
  )
  def test_routed_moe_ep4_parity_scheduled(self, dtype, ragged_buffer_factor, mlp_bias):
    self._run_routed_moe_parity(
        common_overrides={
            "dtype": dtype,
            "ragged_buffer_factor": ragged_buffer_factor,
            "mlp_bias": mlp_bias,
        },
        use_token_mask=(ragged_buffer_factor < 0),
        empty_shard=(ragged_buffer_factor < 0),
        exact=(dtype == "float32"),
    )

  @pytest.mark.scheduled_only
  @parameterized.named_parameters(
      ("capped", {"ragged_buffer_factor": 0.5}),
      (
          "fp8_gmm",
          {
              "ragged_buffer_factor": -1.0,
              "quantization": "fp8_full",
              "use_qwix_quantization": True,
              "quantize_router_proj": False,
              "weight_quantization_calibration_method": "absmax",
              "act_quantization_calibration_method": "absmax",
              "bwd_quantization_calibration_method": "absmax",
          },
      ),
  )
  def test_nan_empty_forced_zero_scheduled(self, extra_overrides):
    """Capped buffer and quantized GMM must force zero-tail masking under poisoned `jax.lax.empty`."""
    self._run_routed_moe_parity(
        common_overrides=extra_overrides,
        empty_shard=True,
        poison_empty=True,
        exact=False,
    )

  def test_quantized_ragged_all_to_all_3d_pr(self):
    """Checks 2D->3D and 3D->2D `_quantized_ragged_all_to_all` fwd/bwd parity, combine bwd 3D R2A, and quant rejection."""
    rows_per_shard = 8
    emb_dim = 1024
    _, routing = _routing_for_shards(_NUM_SHARDS, rows_per_shard, seed=7, full=False)
    x_2d = jax.random.normal(jax.random.PRNGKey(9), (_NUM_SHARDS * rows_per_shard, emb_dim), dtype=jnp.float32)
    ct_2d = jax.random.normal(jax.random.PRNGKey(10), (_NUM_SHARDS * rows_per_shard, emb_dim), dtype=jnp.float32)

    def _run_2d(x, ct, *rt):
      def _per_shard(x_, io, ss, oo, rs):
        out = jnp.zeros(x_.shape, x_.dtype)
        return moe._quantized_ragged_all_to_all(  # pylint: disable=protected-access
            x_, out, io[0], ss[0], oo[0], rs[0], axis_name="expert", fwd_unwritten="none", bwd_unwritten="none"
        )

      sharded = jax.shard_map(_per_shard, mesh=self.mesh, in_specs=(P("expert"),) * 5, out_specs=P("expert"))
      y, vjp = jax.vjp(lambda x_: sharded(x_, *rt), x)
      (dx,) = vjp(ct)
      return y, dx

    def _make_3d_runner(out_3d: bool):
      def _run_3d(x, ct, *rt):
        def _per_shard(x_, io, ss, oo, rs):
          out_shape = (rows_per_shard, emb_dim // 128, 128) if out_3d else (rows_per_shard, emb_dim)
          out = jnp.zeros(out_shape, x_.dtype)
          return moe._quantized_ragged_all_to_all(  # pylint: disable=protected-access
              x_,
              out,
              io[0],
              ss[0],
              oo[0],
              rs[0],
              axis_name="expert",
              fwd_unwritten="none",
              bwd_unwritten="none",
              out_3d=out_3d,
          )

        sharded = jax.shard_map(_per_shard, mesh=self.mesh, in_specs=(P("expert"),) * 5, out_specs=P("expert"))
        y, vjp = jax.vjp(lambda x_: sharded(x_, *rt), x)
        (dx,) = vjp(ct)
        return y, dx

      return _run_3d

    with cpu_ragged_all_to_all_lowering():
      y_ref, dx_ref = jax.jit(_run_2d)(x_2d, ct_2d, *routing)
      for in_3d, out_3d in ((False, True), (True, False)):
        x_in = x_2d.reshape(_NUM_SHARDS * rows_per_shard, emb_dim // 128, 128) if in_3d else x_2d
        ct_in = ct_2d.reshape(_NUM_SHARDS * rows_per_shard, emb_dim // 128, 128) if out_3d else ct_2d
        runner = _make_3d_runner(out_3d)
        y_3d, dx_3d = jax.jit(runner)(x_in, ct_in, *routing)
        expected_y_shape = (
            (_NUM_SHARDS * rows_per_shard, emb_dim // 128, 128) if out_3d else (_NUM_SHARDS * rows_per_shard, emb_dim)
        )
        self.assertEqual(y_3d.shape, expected_y_shape)
        self.assertEqual(dx_3d.shape, x_in.shape)
        np.testing.assert_array_equal(np.asarray(y_3d.reshape(y_ref.shape)), np.asarray(y_ref))
        np.testing.assert_array_equal(np.asarray(dx_3d.reshape(dx_ref.shape)), np.asarray(dx_ref))

        if in_3d and not out_3d:
          jaxpr = jax.make_jaxpr(runner)(x_in, ct_in, *routing)
          ra2a_shapes = [
              tuple(eqn.outvars[0].aval.shape)
              for eqn, _ in _walk_jaxpr_eqns(jaxpr)
              if eqn.primitive.name == "ragged_all_to_all"
          ]
          self.assertIn((rows_per_shard, emb_dim // 128, 128), ra2a_shapes)

    def _bad():
      def _per_shard(x_, io, ss, oo, rs):
        out = jnp.zeros((rows_per_shard, 8, 128), x_.dtype)
        return moe._quantized_ragged_all_to_all(  # pylint: disable=protected-access
            x_, out, io[0], ss[0], oo[0], rs[0], axis_name="expert", fwd_method="rowwise", out_3d=True
        )

      return jax.shard_map(_per_shard, mesh=self.mesh, in_specs=(P("expert"),) * 5, out_specs=P("expert"))(x_2d, *routing)

    with self.assertRaisesRegex(ValueError, "unquantized"):
      jax.make_jaxpr(_bad)()

  def test_jaxpr_3d_collective_and_no_tail_mask_contracts(self):
    """Traces RoutedMoE with TPU mesh mocks and checks 3D collective + tail-mask contracts."""
    cfg_drop = _cpu_config("r2a_tc_jaxpr_drop", moe_r2a_tc_sort=True, ragged_buffer_factor=-1.0)
    cfg_cap = _cpu_config("r2a_tc_jaxpr_cap", moe_r2a_tc_sort=True, ragged_buffer_factor=0.5)
    mesh = Mesh(maxtext_utils.create_device_mesh(cfg_drop), cfg_drop.mesh_axes)
    model_drop = _build_moe_model(cfg_drop, mesh)
    model_cap = _build_moe_model(cfg_cap, mesh)
    rng = jax.random.PRNGKey(21)
    hidden = jax.random.normal(
        rng,
        (int(cfg_drop.per_device_batch_size) * jax.device_count(), cfg_drop.max_target_length, cfg_drop.base_emb_dim),
        dtype=cfg_drop.dtype,
    )

    with jax.set_mesh(mesh), nn_partitioning.axis_rules(cfg_drop.logical_axis_rules):
      variables = jax.jit(lambda: linen_wrappers.init_variables(model_drop, {"params": rng, "dropout": rng}))()

      def _trace_fwd_and_bwd(model):
        def _fn(params, inp):
          def _l(p, x_in):
            out, _, _ = model.apply({"params": p}, x_in)
            return jnp.mean(out.astype(jnp.float32) ** 2)

          return jax.value_and_grad(_l, argnums=(0, 1))(params, inp)

        with (
            mock.patch.object(moe.fsdp_prefetch, "is_tpu_mesh", return_value=True),
            mock.patch.object(moe, "_is_local_tpu_mesh", return_value=True),
        ):
          return jax.make_jaxpr(_fn)(variables["params"], hidden)

      jaxpr_drop = _trace_fwd_and_bwd(model_drop)
      jaxpr_cap = _trace_fwd_and_bwd(model_cap)

    eqns_drop = list(_walk_jaxpr_eqns(jaxpr_drop))
    pallas_names_drop = [str(eqn.params.get("name", "")) for eqn, _ in eqns_drop if eqn.primitive.name == "pallas_call"]
    self.assertTrue(any("ragged_gather_tc" in name for name in pallas_names_drop))
    self.assertTrue(any("ragged_gather_reduce_tc" in name for name in pallas_names_drop))
    # Default moe_tc_ragged_flatten_block_size=0 resolves to 256 so 2D R2A+TC uses fused Pallas flatten/unflatten.
    self.assertTrue(any("ragged_flatten_tc" in name for name in pallas_names_drop))
    self.assertTrue(any("ragged_unflatten_tc" in name for name in pallas_names_drop))

    # Inspect shard_map bodies directly: 3D dispatch/combine R2A vars wire directly into TC Pallas kernels.
    ra2a_vars = []
    direct_flatten_or_gather_inputs = set()
    reduce_outputs = set()
    combine_inputs = []
    for eqn, _ in eqns_drop:
      if eqn.primitive.name == "ragged_all_to_all":
        ra2a_vars.append(eqn.outvars[0])
        combine_inputs.append(eqn.invars[0])
      if eqn.primitive.name == "pallas_call":
        name = str(eqn.params.get("name", ""))
        if "ragged_flatten_tc" in name or "ragged_gather_tc" in name:
          for v in eqn.invars:
            if hasattr(v, "aval") and len(v.aval.shape) == 3:
              direct_flatten_or_gather_inputs.add(id(v))
        if "ragged_gather_reduce_tc" in name:
          for v in eqn.outvars:
            if hasattr(v, "aval") and len(v.aval.shape) == 3:
              reduce_outputs.add(id(v))

    self.assertTrue(any(len(v.aval.shape) == 3 and id(v) in direct_flatten_or_gather_inputs for v in ra2a_vars))
    self.assertTrue(any(len(v.aval.shape) == 3 and id(v) in reduce_outputs for v in combine_inputs))

    # Unquantized dropless (`zero_tail=False`) must have zero buffer-sized `select_n`;
    # capped (`zero_tail=True`) must emit them.
    def _large_select_count(eqns):
      count = 0
      for eqn, _ in eqns:
        if eqn.primitive.name == "select_n" and hasattr(eqn.outvars[0], "aval"):
          shape = eqn.outvars[0].aval.shape
          if len(shape) >= 2 and shape[-1] in (128, 1024) and int(np.prod(shape)) >= 8 * 1024:
            count += 1
      return count

    self.assertEqual(_large_select_count(eqns_drop), 0)
    self.assertGreater(_large_select_count(list(_walk_jaxpr_eqns(jaxpr_cap))), 0)


@pytest.mark.tpu_only
class MoER2aTcSortTpuTest(parameterized.TestCase):
  """Real 4-chip TPU tests for `moe_r2a_tc_sort` (2D & 3D GMM, parity, and HLO inspection)."""

  def setUp(self):
    """Skips off-TPU and caches the live TPU tile alignment."""
    super().setUp()
    if jax.devices()[0].platform != "tpu":
      self.skipTest("TPU-only test.")
    if jax.device_count() < _NUM_SHARDS:
      self.skipTest(f"Needs {_NUM_SHARDS} TPU chips.")
    info = moe.pltpu.get_tpu_info()
    self._tile_sublanes = int(info.num_sublanes)
    self._tile_lanes = int(info.num_lanes)
    self._tile_align = self._tile_sublanes * self._tile_lanes
    self._aligned_emb_dim = max(1024, self._tile_align)

  @contextlib.contextmanager
  def _assert_tc_routing_used(self, expected_enabled: bool = True):
    """Spies on `RouteMetadata.local_tc_routing` during tracing to confirm TC sort activation."""
    captured = []
    orig_meta = moe.RouteMetadata

    def _spy_meta(*args, **kwargs):
      meta = orig_meta(*args, **kwargs)
      captured.append(meta.local_tc_routing)
      return meta

    with mock.patch.object(moe, "RouteMetadata", side_effect=_spy_meta):
      yield
    self.assertNotEmpty(captured)
    if expected_enabled:
      self.assertTrue(all(m is not None for m in captured), "Expected TC sort routing to stay active.")
    else:
      self.assertTrue(all(m is None for m in captured), "Expected TC sort routing to fall back.")

  def _run_tpu_parity(
      self, ragged_buffer_factor: float, common_overrides: dict, tc_overrides: dict, ref_overrides: dict | None = None
  ):
    """Runs `RoutedMoE` forward + backward on TPU for `moe_r2a_tc_sort` vs False."""
    if self._tile_lanes != 128:
      self.skipTest(f"moe_r2a_tc_sort requires 128-lane TPU tiles; got {(self._tile_sublanes, self._tile_lanes)}.")
    common = dict(common_overrides)
    emb = common.get("base_emb_dim", self._aligned_emb_dim)
    if emb % self._tile_align != 0:
      emb = self._aligned_emb_dim
    common["base_emb_dim"] = emb
    cfg_ref = _tpu_config(
        "r2a_tc_tpu_ref",
        ragged_buffer_factor=ragged_buffer_factor,
        moe_r2a_tc_sort=False,
        **common,
        **(ref_overrides or {}),
    )
    cfg_tc = _tpu_config(
        "r2a_tc_tpu_tc",
        ragged_buffer_factor=ragged_buffer_factor,
        moe_r2a_tc_sort=True,
        **common,
        **tc_overrides,
    )
    mesh = Mesh(maxtext_utils.create_device_mesh(cfg_ref), cfg_ref.mesh_axes)
    model_ref = _build_moe_model(cfg_ref, mesh)
    model_tc = _build_moe_model(cfg_tc, mesh)

    rng_model, rng_x = jax.random.split(jax.random.PRNGKey(0))
    hidden = jax.random.uniform(
        rng_x,
        (int(cfg_ref.per_device_batch_size) * jax.device_count(), cfg_ref.max_target_length, cfg_ref.base_emb_dim),
        dtype=cfg_ref.dtype,
    )

    def _loss_and_grad(model, params, x):
      @jax.jit
      def _step(p, inp):
        def _l(p_, x_):
          out, lb_loss, _ = model.apply({"params": p_}, x_)
          loss = jnp.mean(out.astype(jnp.float32) ** 2)
          if lb_loss is not None:
            loss = loss + 0.01 * jnp.asarray(lb_loss, jnp.float32)
          return loss

        return jax.value_and_grad(_l, argnums=(0, 1))(p, inp)

      loss, (grads, x_grad) = _step(params, x)
      return loss, grads, x_grad

    with jax.set_mesh(mesh), nn_partitioning.axis_rules(cfg_ref.logical_axis_rules):
      variables = jax.jit(lambda: linen_wrappers.init_variables(model_ref, {"params": rng_model, "dropout": rng_model}))()
      ref = _loss_and_grad(model_ref, variables["params"], hidden)
      with self._assert_tc_routing_used(expected_enabled=True):
        tc = _loss_and_grad(model_tc, variables["params"], hidden)

    _assert_loss_and_grads_close(self, ref, tc, rtol=1e-2, scale=8e-2)

  @parameterized.named_parameters(
      ("2d_gmm_dropless", -1.0, {"megablox": True, "base_emb_dim": 2048}, {"moe_tc_ragged_3d_gmm": False}, {}),
      ("2d_gmm_capped", 0.75, {"megablox": True, "base_emb_dim": 2048}, {"moe_tc_ragged_3d_gmm": False}, {}),
      (
          "2d_gmm_flatten_block",
          0.75,
          {"megablox": True, "base_emb_dim": 2048},
          {"moe_tc_ragged_3d_gmm": False, "moe_tc_ragged_flatten_block_size": 256},
          {},
      ),
      (
          "3d_gmm_dropless",
          -1.0,
          {"megablox": False, "use_tokamax_gmm": True, "use_gmm_v2": True, **_GMM_V2_SMALL_MLP_TILES},
          {"moe_tc_ragged_3d_gmm": True},
          {"ragged_sort_use_single_sparsecore": True},
      ),
      (
          "3d_gmm_capped",
          0.75,
          {"megablox": False, "use_tokamax_gmm": True, "use_gmm_v2": True, **_GMM_V2_SMALL_MLP_TILES},
          {"moe_tc_ragged_3d_gmm": True},
          {"ragged_sort_use_single_sparsecore": True},
      ),
  )
  def test_tpu_routed_moe_parity(self, ragged_buffer_factor, common_overrides, tc_overrides, ref_overrides):
    self._run_tpu_parity(ragged_buffer_factor, common_overrides, tc_overrides, ref_overrides)

  def test_tpu_nan_empty_contract(self):
    """On TPU, poisoned `jax.lax.empty` in Pallas kernels must not affect dropless outputs or grads."""
    if self._tile_lanes != 128:
      self.skipTest(f"moe_r2a_tc_sort requires 128-lane TPU tiles; got {(self._tile_sublanes, self._tile_lanes)}.")
    cfg_tc = _tpu_config(
        "r2a_tc_tpu_nan",
        base_emb_dim=self._aligned_emb_dim,
        ragged_buffer_factor=-1.0,
        moe_r2a_tc_sort=True,
        moe_tc_ragged_3d_gmm=True,
        megablox=False,
        use_tokamax_gmm=True,
        use_gmm_v2=True,
        **_GMM_V2_SMALL_MLP_TILES,
    )
    cfg_ref = _tpu_config(
        "r2a_tc_tpu_nan_ref",
        base_emb_dim=self._aligned_emb_dim,
        ragged_buffer_factor=-1.0,
        moe_r2a_tc_sort=False,
        ragged_sort_use_single_sparsecore=True,
        megablox=False,
        use_tokamax_gmm=True,
        use_gmm_v2=True,
        **_GMM_V2_SMALL_MLP_TILES,
    )
    mesh = Mesh(maxtext_utils.create_device_mesh(cfg_tc), cfg_tc.mesh_axes)
    model_tc = _build_moe_model(cfg_tc, mesh)
    model_ref = _build_moe_model(cfg_ref, mesh)
    rng_m, rng_x = jax.random.split(jax.random.PRNGKey(2))
    hidden = jax.random.uniform(
        rng_x,
        (int(cfg_tc.per_device_batch_size) * jax.device_count(), cfg_tc.max_target_length, cfg_tc.base_emb_dim),
        dtype=cfg_tc.dtype,
    )

    with jax.set_mesh(mesh), nn_partitioning.axis_rules(cfg_tc.logical_axis_rules):
      variables = jax.jit(lambda: linen_wrappers.init_variables(model_ref, {"params": rng_m, "dropout": rng_m}))()

      with (
          mock.patch("jax.lax.empty", side_effect=_nan_empty) as empty_spy,
          self._assert_tc_routing_used(expected_enabled=True),
      ):

        @jax.jit
        def _tc_step(params, x):
          def _l(p, inp):
            out, _, _ = model_tc.apply({"params": p}, inp)
            return jnp.mean(out.astype(jnp.float32) ** 2)

          return jax.value_and_grad(_l, argnums=(0, 1))(params, x)

        loss_tc, (grads_tc, x_grad_tc) = _tc_step(variables["params"], hidden)
        self.assertGreater(empty_spy.call_count, 0)

      @jax.jit
      def _ref_step(params, x):
        def _l(p, inp):
          out, _, _ = model_ref.apply({"params": p}, inp)
          return jnp.mean(out.astype(jnp.float32) ** 2)

        return jax.value_and_grad(_l, argnums=(0, 1))(params, x)

      loss_ref, (grads_ref, x_grad_ref) = _ref_step(variables["params"], hidden)

    self.assertTrue(np.isfinite(np.asarray(loss_tc)))
    self.assertTrue(np.all(np.isfinite(np.asarray(x_grad_tc))))
    self.assertTrue(all(np.all(np.isfinite(np.asarray(g))) for g in jax.tree_util.tree_leaves(grads_tc)))
    _assert_loss_and_grads_close(
        self, (loss_ref, grads_ref, x_grad_ref), (loss_tc, grads_tc, x_grad_tc), rtol=1e-2, scale=8e-2
    )

  @parameterized.named_parameters(
      (
          "3d_gmm",
          {
              "moe_tc_ragged_3d_gmm": True,
              "megablox": False,
              "use_tokamax_gmm": True,
              "use_gmm_v2": True,
              **_GMM_V2_SMALL_MLP_TILES,
          },
      ),
      ("2d_gmm_default_flatten", {"moe_tc_ragged_3d_gmm": False, "megablox": True}),
  )
  def test_tpu_hlo_rank3_ra2a_and_no_tail_select(self, gmm_overrides):
    """Compiled TPU HLO uses rank-3 `ragged-all-to-all` with trailing 128 and avoids tail select/relayout."""
    emb_dim = self._aligned_emb_dim
    cfg = _tpu_config(
        "r2a_tc_tpu_hlo",
        base_emb_dim=emb_dim,
        ragged_buffer_factor=-1.0,
        moe_r2a_tc_sort=True,
        **gmm_overrides,
    )
    mesh = Mesh(maxtext_utils.create_device_mesh(cfg), cfg.mesh_axes)
    model = _build_moe_model(cfg, mesh)
    rng = jax.random.PRNGKey(0)
    hidden = jax.random.uniform(
        rng,
        (int(cfg.per_device_batch_size) * jax.device_count(), cfg.max_target_length, cfg.base_emb_dim),
        dtype=cfg.dtype,
    )

    with jax.set_mesh(mesh), nn_partitioning.axis_rules(cfg.logical_axis_rules):
      variables = jax.jit(lambda: linen_wrappers.init_variables(model, {"params": rng, "dropout": rng}))()

      @jax.jit
      def _step(params, x):
        def _l(p, inp):
          out, _, _ = model.apply({"params": p}, inp)
          return jnp.mean(out.astype(jnp.float32) ** 2)

        return jax.value_and_grad(_l, argnums=(0, 1))(params, x)

      if self._tile_lanes != 128:
        with self._assert_tc_routing_used(expected_enabled=False):
          _step.lower(variables["params"], hidden)
        return

      with self._assert_tc_routing_used(expected_enabled=True):
        lowered = _step.lower(variables["params"], hidden)
      stablehlo_text = lowered.as_text()
      compiled_hlo_text = lowered.compile().as_text()

      if self._tile_align > 1024:
        cfg_unaligned = _tpu_config(
            "r2a_tc_tpu_unaligned",
            base_emb_dim=1024,
            ragged_buffer_factor=-1.0,
            moe_r2a_tc_sort=True,
            **gmm_overrides,
        )
        model_unaligned = _build_moe_model(cfg_unaligned, mesh)
        vars_unaligned = jax.jit(
            lambda: linen_wrappers.init_variables(model_unaligned, {"params": rng, "dropout": rng})
        )()
        hidden_unaligned = jax.random.uniform(
            rng,
            (int(cfg_unaligned.per_device_batch_size) * jax.device_count(), cfg_unaligned.max_target_length, 1024),
            dtype=cfg_unaligned.dtype,
        )
        with self._assert_tc_routing_used(expected_enabled=False):
          jax.jit(lambda p, x: model_unaligned.apply({"params": p}, x)[0]).lower(
              vars_unaligned["params"], hidden_unaligned
          )

    num_blocks = emb_dim // 128
    half_blocks = emb_dim // 256
    # Check StableHLO `ragged_all_to_all` operands/results are rank-3 (rows, emb // 128, 128).
    rank3_tensor_pattern = re.compile(rf"ragged_all_to_all[^\n]*tensor<\d+x{num_blocks}x128xbf16>")
    self.assertRegex(stablehlo_text, rank3_tensor_pattern)

    # Check compiled HLO `ragged-all-to-all` results use rank-3 (rows, emb // 128, 128), never 2D-tiled.
    ra2a_shapes = []
    for line in compiled_hlo_text.splitlines():
      match = re.search(r"= (\w+)\[([\d,]*)\]\S* ragged-all-to-all(?:-start)?\(", line)
      if match:
        dims = tuple(int(d) for d in match.group(2).split(",") if d)
        ra2a_shapes.append((match.group(1), dims))
    self.assertNotEmpty(ra2a_shapes)
    for dtype_str, dims in ra2a_shapes:
      self.assertEqual(dtype_str, "bf16")
      self.assertLen(dims, 3)
      self.assertEqual(dims[1:], (num_blocks, 128))

    # Dropless unquantized path must not emit a full-buffer `select` tail mask or 2D<->3D relayout `copy`.
    rank3_pat = rf"bf16\[\d+,{num_blocks},128\]"
    flat_pat = rf"bf16\[\d+,(?:{half_blocks},256|{emb_dim})\]"
    for line in compiled_hlo_text.splitlines():
      if " select(" in line:
        self.assertIsNone(re.search(rf"= {rank3_pat}", line), f"Unexpected tail select: {line}")
      if " copy(" in line and "bf16[" in line:
        if re.search(rank3_pat, line) and re.search(flat_pat, line):
          self.fail(f"Unexpected 3D<->2D relayout copy: {line}")


if __name__ == "__main__":
  absltest.main()
