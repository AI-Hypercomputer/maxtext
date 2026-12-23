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

"""Unit and Forge TPU parity tests for A2A ragged sort/unsort and local_permute."""

from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
from aqt.jax.v2 import aqt_tensor as aqt
from flax import nnx
from flax.linen import partitioning as nn_partitioning
import jax
import jax.numpy as jnp
from jax.sharding import Mesh
import numpy as np
import pytest

from maxtext.configs import pyconfig
from maxtext.kernels.ragged import ragged_sort
from maxtext.layers import initializers
from maxtext.layers import moe
from maxtext.utils import maxtext_utils
from tests.utils.test_helpers import get_test_config_path

_NUM_EXPERTS = 8
_TOP_K = 2
_EMB_DIM = 1024
_MLP_DIM = 128
_PER_DEVICE_BATCH = 2
_SEQ_LEN = 64
_ICI_FSDP = 2
_ICI_EP = 4


def _make_skewed_inputs_and_weights(num_devices: int):
  """Builds deterministic inputs, weights, and skewed gate logits (~75% to EP shard 0)."""
  rng = np.random.default_rng(2026)
  global_batch = _PER_DEVICE_BATCH * num_devices
  inputs = jnp.asarray(rng.standard_normal((global_batch, _SEQ_LEN, _EMB_DIM), dtype=np.float32) * 0.25)

  # Distinct non-tied logits so top-k indices are identical across RoE and A2A.
  logits_np = np.full((global_batch, _SEQ_LEN, _NUM_EXPERTS), -4.0, dtype=np.float32)
  logits_np -= 0.05 * np.arange(_NUM_EXPERTS, dtype=np.float32)[None, None, :]
  for b in range(global_batch):
    for s in range(_SEQ_LEN):
      if s % 4 in (0, 1, 2):
        e0, e1 = 0, 1
      else:
        shard = 1 + ((b + (s // 4)) % 3)
        e0, e1 = 2 * shard, 2 * shard + 1
      logits_np[b, s, e0] = 6.0
      logits_np[b, s, e1] = 5.0
  gate_logits = jnp.asarray(logits_np)

  w0 = jnp.asarray(rng.standard_normal((_NUM_EXPERTS, _EMB_DIM, _MLP_DIM), dtype=np.float32) * 0.1)
  w1 = jnp.asarray(rng.standard_normal((_NUM_EXPERTS, _EMB_DIM, _MLP_DIM), dtype=np.float32) * 0.1)
  wo = jnp.asarray(rng.standard_normal((_NUM_EXPERTS, _MLP_DIM, _EMB_DIM), dtype=np.float32) * 0.1)
  return {"inputs": inputs, "gate_logits": gate_logits, "w0": w0, "w1": w1, "wo": wo}


class MoeA2aRaggedSortTpuTest(parameterized.TestCase):
  """Validates A2A ragged_gather sort/unsort, block-split local_permute, and tail zeroing."""

  _ref_cache: dict = {}
  _shared_tensors: dict = {}

  @classmethod
  def setUpClass(cls):
    super().setUpClass()
    cls._num_devices = jax.device_count()
    if cls._num_devices >= _ICI_FSDP * _ICI_EP:
      cls._shared_tensors = _make_skewed_inputs_and_weights(cls._num_devices)

  def _require_tpu_mesh(self):
    if jax.devices()[0].platform != "tpu":
      self.skipTest(f"Requires TPU devices, got platform={jax.devices()[0].platform}")
    needed = _ICI_FSDP * _ICI_EP
    if self._num_devices != needed:
      self.skipTest(f"Requires {needed} TPU devices (fsdp={_ICI_FSDP}, ep={_ICI_EP}), got {self._num_devices}")

  def _make_config(self, run_name: str, **overrides):
    """Builds a minimal Mixtral MoE config for EP=4, FSDP=2 parity tests."""
    kwargs = {
        "run_name": run_name,
        "base_output_directory": "/tmp/moe_a2a_ragged_sort_tpu_test",
        "enable_checkpointing": False,
        "model_name": "mixtral-8x7b",
        "override_model_config": True,
        "attention": "dot_product",
        "dtype": "float32",
        "weight_dtype": "float32",
        "matmul_precision": "highest",
        "float32_gate_logits": True,
        "megablox": False,
        "sparse_matmul": True,
        "use_tokamax_gmm": False,
        "use_gmm_v2": False,
        "num_experts": _NUM_EXPERTS,
        "num_experts_per_tok": _TOP_K,
        "base_emb_dim": _EMB_DIM,
        "base_mlp_dim": _MLP_DIM,
        "base_moe_mlp_dim": _MLP_DIM,
        "per_device_batch_size": _PER_DEVICE_BATCH,
        "max_target_length": _SEQ_LEN,
        "ici_fsdp_parallelism": _ICI_FSDP,
        "ici_expert_parallelism": _ICI_EP,
        "load_balance_loss_weight": 0.0,
        "routed_bias": False,
        "skip_jax_distributed_system": True,
    }
    kwargs.update(overrides)
    return pyconfig.initialize([None, get_test_config_path()], **kwargs)

  def _run_moe(
      self,
      *,
      use_ring_of_experts: bool,
      use_ragged_sort: bool,
      ragged_buffer_factor: float,
      dtype: str = "float32",
      weight_dtype: str = "float32",
  ):
    """Runs RoutedMoE forward and backward and returns outputs and gradients."""
    jnp_dtype = jnp.dtype(dtype)
    jnp_weight_dtype = jnp.dtype(weight_dtype)
    cfg = self._make_config(
        run_name=f"a2a_rs_roe{int(use_ring_of_experts)}_rs{int(use_ragged_sort)}_rbf{ragged_buffer_factor}_{dtype}",
        use_ring_of_experts=use_ring_of_experts,
        use_ragged_sort=use_ragged_sort,
        ragged_buffer_factor=ragged_buffer_factor,
        dtype=dtype,
        weight_dtype=weight_dtype,
    )
    mesh = Mesh(maxtext_utils.create_device_mesh(cfg), cfg.mesh_axes)
    gate_logits = self._shared_tensors["gate_logits"]
    x_arg = self._shared_tensors["inputs"].astype(jnp_dtype)
    w0_arg = self._shared_tensors["w0"].astype(jnp_weight_dtype)
    w1_arg = self._shared_tensors["w1"].astype(jnp_weight_dtype)
    wo_arg = self._shared_tensors["wo"].astype(jnp_weight_dtype)

    with jax.set_mesh(mesh), nn_partitioning.axis_rules(cfg.logical_axis_rules):
      layer = moe.RoutedMoE(
          config=cfg,
          num_experts=_NUM_EXPERTS,
          num_experts_per_tok=_TOP_K,
          mesh=mesh,
          kernel_init=initializers.nd_dense_init(1.0, "fan_in", "truncated_normal"),
          kernel_axes=("embed", "mlp"),
          intermediate_dim=_MLP_DIM,
          dtype=jnp_dtype,
          weight_dtype=jnp_weight_dtype,
          rngs=nnx.Rngs(0),
      )
      graphdef, state = nnx.split(layer)

      def loss_fn(x_in, w0_in, w1_in, wo_in):
        m = nnx.merge(graphdef, state)
        out, _, _ = m.sparse_matmul(x_in, gate_logits, None, w0_in, w1_in, wo_in, None, None, None)
        loss = jnp.mean(out.astype(jnp.float32) ** 2)
        return loss, out

      (_, out), grads = jax.jit(jax.value_and_grad(loss_fn, argnums=(0, 1, 2, 3), has_aux=True))(
          x_arg, w0_arg, w1_arg, wo_arg
      )
      out_np = np.asarray(jax.device_get(out), dtype=np.float32)
      grads_np = tuple(np.asarray(jax.device_get(g), dtype=np.float32) for g in grads)

    return {"out": out_np, "grads": grads_np}

  def _get_roe_ref(self, key: str, **kwargs):
    if key not in self._ref_cache:
      self._ref_cache[key] = self._run_moe(use_ring_of_experts=True, use_ragged_sort=True, **kwargs)
    return self._ref_cache[key]

  @parameterized.named_parameters(
      ("mixed_empty_experts", [[0, 2, 1, 0], [3, 0, 0, 1]], 10, -1.0),
      ("leading_zeros", [[0, 0, 2, 1], [0, 0, 0, 2]], 8, -1.0),
      ("all_zeros", [[0, 0, 0, 0], [0, 0, 0, 0]], 6, -1.0),
      ("overflow_truncated", [[3, 2, 1, 1], [2, 3, 1, 1]], 5, 1.0),
  )
  def test_local_permute_block_split_matches_repeat(self, global_counts, buffer_size: int, ragged_buffer_factor: float):
    """Block-split expert_indices matches jnp.repeat; use_ragged_sort=True also zeros NaN tails."""
    global_group_sizes = jnp.asarray(global_counts, dtype=jnp.int32)
    local_expert_size = 2
    shard_index = 0
    local_sizes = global_group_sizes[:, :local_expert_size].reshape(-1)
    expected_group_size = moe.RoutedMoE._maybe_truncate_local_group_size(  # pylint: disable=protected-access
        global_group_sizes[:, :local_expert_size], buffer_size, ragged_buffer_factor
    )
    valid_count = int(jnp.sum(expected_group_size))

    base_indices = jnp.mod(jnp.arange(local_sizes.shape[0]), local_expert_size)
    ref_expert_indices = jnp.repeat(base_indices, local_sizes, total_repeat_length=buffer_size)
    ref_expert_indices = jnp.where(
        jnp.arange(buffer_size) < valid_count,
        ref_expert_indices,
        local_expert_size,
    )
    ref_sorted_indices = jnp.argsort(ref_expert_indices)

    rng = np.random.default_rng(7)
    inputs_np = np.full((buffer_size, 16), np.nan, dtype=np.float32)
    if valid_count > 0:
      inputs_np[:valid_count] = rng.standard_normal((valid_count, 16)).astype(np.float32)
    inputs = jnp.asarray(inputs_np)

    for use_ragged_sort in (False, True):
      with self.subTest(use_ragged_sort=use_ragged_sort):
        # On TPU, tiny hidden=16 does not satisfy SparseCore ragged_gather tiling; test XLA path only there.
        if use_ragged_sort and jax.devices()[0].platform == "tpu":
          continue
        sorted_inputs, sorted_indices, local_group_size, sorted_experts_ids = moe.RoutedMoE.local_permute(
            inputs,
            global_group_sizes,
            local_expert_size,
            shard_index=shard_index,
            is_offset=False,
            use_custom_sort_vjp=False,
            use_ragged_sort=use_ragged_sort,
            ragged_buffer_factor=ragged_buffer_factor,
        )
        np.testing.assert_array_equal(np.asarray(local_group_size), np.asarray(expected_group_size))
        np.testing.assert_array_equal(np.asarray(sorted_indices), np.asarray(ref_sorted_indices))
        np.testing.assert_array_equal(np.asarray(sorted_experts_ids), np.asarray(ref_expert_indices[ref_sorted_indices]))
        sorted_np = np.asarray(sorted_inputs)
        if valid_count > 0:
          self.assertTrue(np.all(np.isfinite(sorted_np[:valid_count])), "NaN leaked into valid rows")
          np.testing.assert_array_equal(sorted_np[:valid_count], inputs_np[np.asarray(ref_sorted_indices[:valid_count])])
        # With use_ragged_sort=False, dispatch tail zeroing is handled by fwd_unwritten="prefix"
        # in _quantized_ragged_all_to_all rather than local_permute.
        if use_ragged_sort:
          self.assertTrue(np.all(np.isfinite(sorted_np)), "NaN leaked from uninitialized receive-buffer tail")
          if valid_count < buffer_size:
            np.testing.assert_array_equal(sorted_np[valid_count:], 0.0)

  @parameterized.named_parameters(
      ("float32", jnp.float32),
      ("bfloat16", jnp.bfloat16),
  )
  def test_a2a_ragged_sort_unsort_fwd_bwd_matches_reference(self, dtype):
    """1-to-1 ragged_gather sort/unsort forward and backward match exact permutation and zero NaN tails."""
    n, d, valid_end = 12, 16, 7
    rng = np.random.default_rng(13)
    x_np = np.full((n, d), np.nan, dtype=np.float32)
    x_np[:valid_end] = rng.standard_normal((valid_end, d)).astype(np.float32)
    x = jnp.asarray(x_np, dtype=dtype)
    # Valid prefix [0, valid_end) permuted among itself; tail [valid_end, n) stays in the tail.
    perm = jnp.array([3, 0, 6, 1, 5, 2, 4, 7, 8, 9, 10, 11], dtype=jnp.int32)
    inv = jnp.argsort(perm)
    g_weight = jnp.asarray(rng.standard_normal((n, d)), dtype=dtype)

    x_cast = np.asarray(x, dtype=np.float32)
    gw_cast = np.asarray(g_weight, dtype=np.float32)

    for prefix_only in (False, True):
      with self.subTest(prefix_only=prefix_only):

        def fwd_and_loss(x_in, _prefix_only=prefix_only):
          s = ragged_sort.a2a_ragged_sort(
              x_in, perm, jnp.int32(valid_end), enforce_gather_fallback=True, prefix_only=_prefix_only
          )
          u = ragged_sort.a2a_ragged_unsort(s, inv, jnp.int32(valid_end), enforce_gather_fallback=True)
          return jnp.sum((u * g_weight).astype(jnp.float32)), (s, u)

        (_, (s_out, u_out)), gx = jax.jit(jax.value_and_grad(fwd_and_loss, has_aux=True))(x)
        self.assertEqual(s_out.dtype, dtype)
        self.assertEqual(u_out.dtype, dtype)
        self.assertEqual(gx.dtype, dtype)

        s_np = np.asarray(s_out, dtype=np.float32)
        u_np = np.asarray(u_out, dtype=np.float32)
        gx_np = np.asarray(gx, dtype=np.float32)

        self.assertTrue(np.all(np.isfinite(s_np)))
        self.assertTrue(np.all(np.isfinite(u_np)))
        self.assertTrue(np.all(np.isfinite(gx_np)))
        np.testing.assert_array_equal(s_np[:valid_end], x_cast[np.asarray(perm[:valid_end])])
        np.testing.assert_array_equal(s_np[valid_end:], 0.0)
        np.testing.assert_array_equal(u_np[:valid_end], x_cast[:valid_end])
        np.testing.assert_array_equal(u_np[valid_end:], 0.0)
        np.testing.assert_allclose(gx_np[:valid_end], gw_cast[:valid_end], atol=0.0, rtol=0.0)
        np.testing.assert_array_equal(gx_np[valid_end:], 0.0)

  @parameterized.named_parameters(
      ("float32", jnp.float32),
      ("bfloat16", jnp.bfloat16),
  )
  def test_a2a_ragged_sort_empty_and_non_prefix_backward(self, dtype):
    """Covers valid_end=0 with NaN inputs/cotangents and non-prefix backward with prefix_only=False."""
    n, d = 4, 8
    perm_empty = jnp.array([2, 0, 3, 1], dtype=jnp.int32)
    inv_empty = jnp.argsort(perm_empty)
    x_nan = jnp.full((n, d), jnp.nan, dtype=dtype)
    g_nan = jnp.full((n, d), jnp.nan, dtype=dtype)

    for prefix_only in (False, True):
      with self.subTest(case="valid_end_zero", prefix_only=prefix_only):

        def empty_loss(x_in, _prefix_only=prefix_only):
          s = ragged_sort.a2a_ragged_sort(
              x_in, perm_empty, jnp.int32(0), enforce_gather_fallback=True, prefix_only=_prefix_only
          )
          u = ragged_sort.a2a_ragged_unsort(s, inv_empty, jnp.int32(0), enforce_gather_fallback=True)
          return jnp.sum((s * g_nan).astype(jnp.float32)), (s, u)

        (_, (s_out, u_out)), gx = jax.jit(jax.value_and_grad(empty_loss, has_aux=True))(x_nan)
        for arr in (s_out, u_out, gx):
          arr_np = np.asarray(arr, dtype=np.float32)
          self.assertTrue(np.all(np.isfinite(arr_np)))
          np.testing.assert_array_equal(arr_np, 0.0)

    rng = np.random.default_rng(29)
    # Valid input rows live at [1, 3] (non-prefix); invalid rows [0, 2] hold NaN.
    perm_np = jnp.array([1, 3, 0, 2], dtype=jnp.int32)
    x_np = np.full((n, d), np.nan, dtype=np.float32)
    x_np[1] = rng.standard_normal(d).astype(np.float32)
    x_np[3] = rng.standard_normal(d).astype(np.float32)
    g_np = np.empty((n, d), dtype=np.float32)
    g_np[0] = rng.standard_normal(d).astype(np.float32)
    g_np[1] = rng.standard_normal(d).astype(np.float32)
    g_np[2] = np.nan
    g_np[3] = 7.5
    x = jnp.asarray(x_np, dtype=dtype)
    g_out = jnp.asarray(g_np, dtype=dtype)

    # Differentiate a2a_ragged_sort directly so tail rows of g_out stay NaN/non-zero.
    def non_prefix_loss(x_in):
      s = ragged_sort.a2a_ragged_sort(x_in, perm_np, jnp.int32(2), enforce_gather_fallback=True, prefix_only=False)
      return jnp.sum((s * g_out).astype(jnp.float32)), s

    (_, s_out), gx = jax.jit(jax.value_and_grad(non_prefix_loss, has_aux=True))(x)
    s_np = np.asarray(s_out, dtype=np.float32)
    gx_np = np.asarray(gx, dtype=np.float32)
    x_cast = np.asarray(x, dtype=np.float32)
    g_cast = np.asarray(g_out, dtype=np.float32)

    self.assertTrue(np.all(np.isfinite(s_np)))
    self.assertTrue(np.all(np.isfinite(gx_np)))
    np.testing.assert_array_equal(s_np[0], x_cast[1])
    np.testing.assert_array_equal(s_np[1], x_cast[3])
    np.testing.assert_array_equal(s_np[2:], 0.0)
    np.testing.assert_array_equal(gx_np[0], 0.0)
    np.testing.assert_array_equal(gx_np[1], g_cast[0])
    np.testing.assert_array_equal(gx_np[2], 0.0)
    np.testing.assert_array_equal(gx_np[3], g_cast[1])

  def test_jax_ragged_dot_gmm_aqt_clips_oob_expert_assignment(self):
    """jax_ragged_dot_gmm clips OOB padding expert_assignments when indexing AQT kernel scales."""
    num_experts, seq_len, dim = 2, 4, 16
    cfg = self._make_config(
        run_name="aqt_oob_clip",
        num_experts=num_experts,
        num_experts_per_tok=1,
        base_emb_dim=dim,
        base_mlp_dim=dim,
        base_moe_mlp_dim=dim,
        per_device_batch_size=1,
        max_target_length=seq_len,
        ici_fsdp_parallelism=1,
        ici_expert_parallelism=1,
        use_ring_of_experts=False,
        use_ragged_sort=False,
    )
    mesh = Mesh(maxtext_utils.create_device_mesh(cfg, jax.devices()[:1]), cfg.mesh_axes)
    rng = np.random.default_rng(41)
    x = jnp.asarray(rng.standard_normal((1, seq_len, dim)).astype(np.float32) * 0.25)
    gate_logits = jnp.array([[[5.0, -5.0], [-5.0, 5.0], [-5.0, 5.0], [-5.0, 5.0]]], dtype=jnp.float32)

    def _make_qtensor():
      # Exact integers and power-of-2 scales avoid pre- vs post-scale bf16 MXU rounding drift in ragged_dot.
      qval = jnp.asarray(rng.integers(-3, 4, size=(num_experts, dim, dim)), dtype=jnp.float32)
      scale = jnp.asarray(rng.choice(np.array([0.25, 0.5, 1.0, 2.0], dtype=np.float32), size=(num_experts, 1, dim)))
      return aqt.QTensor(
          qvalue=qval,
          scale=[scale],
          scale_t=None,
          bias=[],
          dequant_dtype=jnp.dtype(jnp.float32),
      )

    w0_q, w1_q, wo_q = _make_qtensor(), _make_qtensor(), _make_qtensor()
    orig_permute = moe.RoutedMoE.permute
    orig_mesh_axes_for_dim = moe.mesh_axes_for_dim
    orig_maybe_shard = moe.RoutedMoE._maybe_shard_with_pspec  # pylint: disable=protected-access

    def _permute_with_oob_padding(mod, *args, **kwargs):
      res = list(orig_permute(mod, *args, **kwargs))
      # Inject two padding rows with expert_assignments == local_expert_size (2) on a 1-device mesh.
      res[0] = args[0].reshape(seq_len, dim).astype(mod.dtype)
      res[1] = jnp.arange(seq_len, dtype=jnp.int32)
      res[2] = jnp.array([[[1.0], [1.0], [0.0], [0.0]]], dtype=res[2].dtype)
      res[3] = jnp.array([1, 1], dtype=jnp.int32)
      res[4] = jnp.array([0, 1, num_experts, num_experts], dtype=jnp.int32)
      return tuple(res)

    def _mesh_axes_for_dim(dim_spec):
      if isinstance(dim_spec, aqt.QTensor):
        return orig_mesh_axes_for_dim(dim_spec.qvalue)
      return orig_mesh_axes_for_dim(dim_spec)

    def _maybe_shard(mod, inputs, pspec, logical_axes=None):
      # _maybe_shard_with_pspec wraps pspec directly in NamedSharding without handling aqt.QTensor
      # pytree specs (no-op on the 1-device mesh).
      if isinstance(inputs, aqt.QTensor) or isinstance(pspec, aqt.QTensor):
        return inputs
      return orig_maybe_shard(mod, inputs, pspec, logical_axes=logical_axes)

    with (
        jax.set_mesh(mesh),
        nn_partitioning.axis_rules(cfg.logical_axis_rules),
        mock.patch.object(moe.RoutedMoE, "permute", _permute_with_oob_padding),
        mock.patch.object(moe, "mesh_axes_for_dim", _mesh_axes_for_dim),
        mock.patch.object(moe.RoutedMoE, "_maybe_shard_with_pspec", _maybe_shard),
    ):
      layer = moe.RoutedMoE(
          config=cfg,
          num_experts=num_experts,
          num_experts_per_tok=1,
          mesh=mesh,
          kernel_init=initializers.nd_dense_init(1.0, "fan_in", "truncated_normal"),
          kernel_axes=("embed", "mlp"),
          intermediate_dim=dim,
          dtype=jnp.dtype(jnp.float32),
          weight_dtype=jnp.dtype(jnp.float32),
          rngs=nnx.Rngs(0),
      )
      graphdef, state = nnx.split(layer)

      def _run(x_in, w0_in, w1_in, wo_in):
        m = nnx.merge(graphdef, state)
        return m.sparse_matmul(x_in, gate_logits, None, w0_in, w1_in, wo_in, None, None, None)[0]

      out_q = jax.jit(_run)(x, w0_q, w1_q, wo_q)
      out_ref = jax.jit(_run)(x, w0_q.dequant(), w1_q.dequant(), wo_q.dequant())

    out_q_np = np.asarray(out_q, dtype=np.float32)
    out_ref_np = np.asarray(out_ref, dtype=np.float32)
    self.assertTrue(np.all(np.isfinite(out_q_np)), "OOB expert_assignment produced NaN in AQT ragged_dot")
    np.testing.assert_allclose(out_q_np[0, :2], out_ref_np[0, :2], atol=1e-4, rtol=1e-3)
    np.testing.assert_array_equal(out_q_np[0, 2:], 0.0)

  @pytest.mark.tpu_only
  @parameterized.named_parameters(
      ("f32_rs_true", "float32", True, 1e-4, 1e-3),
      ("f32_rs_false", "float32", False, 1e-4, 1e-3),
      ("bf16_rs_true", "bfloat16", True, 2e-2, 2e-2),
  )
  def test_a2a_forward_and_backward_match_roe(self, dtype: str, use_ragged_sort: bool, out_tol: float, grad_tol: float):
    """A2A forward output and dx/wi_0/wi_1/wo gradients match RoE in float32 and bfloat16."""
    self._require_tpu_mesh()
    ref = self._get_roe_ref(
        f"roe_{dtype}",
        ragged_buffer_factor=4.0,
        dtype=dtype,
        weight_dtype=dtype,
    )
    a2a = self._run_moe(
        use_ring_of_experts=False,
        use_ragged_sort=use_ragged_sort,
        ragged_buffer_factor=4.0,
        dtype=dtype,
        weight_dtype=dtype,
    )
    np.testing.assert_allclose(a2a["out"], ref["out"], atol=out_tol, rtol=out_tol)
    for name, ga, gr in zip(("dx", "wi_0", "wi_1", "wo"), a2a["grads"], ref["grads"], strict=True):
      np.testing.assert_allclose(ga, gr, atol=grad_tol, rtol=grad_tol, err_msg=f"{dtype} grad mismatch on {name}")

  @pytest.mark.tpu_only
  def test_nan_empty_tail_zeroed_both_sorts(self):
    """NaN-filled jax.lax.empty dispatch tails are zeroed for both use_ragged_sort=True and False."""
    self._require_tpu_mesh()
    ref = self._get_roe_ref("roe_float32", ragged_buffer_factor=4.0, dtype="float32", weight_dtype="float32")

    def _nan_empty(shape, dtype=jnp.float32, **_kwargs):
      return jnp.full(shape, jnp.nan, dtype=dtype)

    for use_ragged_sort in (True, False):
      with self.subTest(use_ragged_sort=use_ragged_sort):
        with mock.patch("jax.lax.empty", side_effect=_nan_empty):
          a2a = self._run_moe(
              use_ring_of_experts=False,
              use_ragged_sort=use_ragged_sort,
              ragged_buffer_factor=4.0,
              dtype="float32",
              weight_dtype="float32",
          )
        self.assertTrue(np.all(np.isfinite(a2a["out"])), f"Non-finite output for rs={use_ragged_sort}")
        for name, ga in zip(("dx", "wi_0", "wi_1", "wo"), a2a["grads"], strict=True):
          self.assertTrue(np.all(np.isfinite(ga)), f"Non-finite {name} grad for rs={use_ragged_sort}")
        np.testing.assert_allclose(a2a["out"], ref["out"], atol=1e-4, rtol=1e-4)
        for name, ga, gr in zip(("dx", "wi_0", "wi_1", "wo"), a2a["grads"], ref["grads"], strict=True):
          np.testing.assert_allclose(ga, gr, atol=1e-3, rtol=1e-3, err_msg=f"nan-empty grad mismatch on {name}")


if __name__ == "__main__":
  absltest.main()
