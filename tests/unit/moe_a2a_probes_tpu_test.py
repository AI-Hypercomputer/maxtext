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

"""TPU parity tests for A2A moe_log_max_load_ratio and has_overflow probes."""

from typing import Any

from absl.testing import absltest
from absl.testing import parameterized
from flax import nnx
from flax.linen import partitioning as nn_partitioning
import jax
import jax.numpy as jnp
from jax.sharding import Mesh
import numpy as np
import pytest

from maxtext.configs import pyconfig
from maxtext.layers import initializers
from maxtext.layers import moe
from maxtext.utils import maxtext_utils
from tests.utils.test_helpers import get_test_config_path


_NUM_EXPERTS = 8
_TOP_K = 2
# >= 2048 so v6e SparseCore ragged_gather_reduce_v2 stays within 8 row partitions.
_EMB_DIM = 2048
_MLP_DIM = 128
_PER_DEVICE_BATCH = 2
_SEQ_LEN = 64
_ICI_EP = 4


def _unwrap_sown(intermediates: dict[str, Any], key: str) -> Any:
  """Extracts a single sown nnx.Intermediate array from `to_pure_dict()`."""
  val = intermediates[key]
  if isinstance(val, (tuple, list)):
    if len(val) != 1:
      raise AssertionError(f"Expected 1 sown entry for {key}, got {len(val)}")
    return val[0]
  return val


def _assert_grads_close(
    a2a_grads: tuple[np.ndarray, ...] | None,
    ref_grads: tuple[np.ndarray, ...] | None,
) -> None:
  """Asserts routed-MoE input and expert-weight gradients match within tolerance."""
  if a2a_grads is None or ref_grads is None:
    raise AssertionError("Expected non-None gradients.")
  for name, ga, gr in zip(("dx", "wi_0", "wi_1", "wo"), a2a_grads, ref_grads, strict=True):
    np.testing.assert_allclose(ga, gr, atol=1e-3, rtol=1e-3, err_msg=f"grad mismatch on {name}")


def _make_skewed_inputs_and_weights(num_devices: int) -> dict[str, jax.Array]:
  """Builds deterministic inputs, weights, and skewed gate logits (~75% to EP shard 0).

  Every 4-token block routes 3 tokens to shard-0 experts (0, 1) and 1 token to
  shards 1/2/3, so unchunked, 2-chunk, and 4-chunk splits all have exact shard-0
  load ratio = 3.0.
  """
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


@pytest.mark.tpu_only
class MoeA2aProbesTpuTest(parameterized.TestCase):
  """Validates A2A `moe_log_max_load_ratio` and `has_overflow` parity with RoE on TPU."""

  _ref_cache: dict[str, dict[str, Any]] = {}
  _shared_tensors: dict[str, jax.Array] = {}
  _num_devices: int = 0
  _fsdp: int = 0

  @classmethod
  def setUpClass(cls) -> None:
    super().setUpClass()
    cls._num_devices = jax.device_count()
    cls._fsdp = cls._num_devices // _ICI_EP if cls._num_devices >= _ICI_EP and cls._num_devices % _ICI_EP == 0 else 0
    if jax.devices()[0].platform == "tpu" and cls._fsdp > 0:
      cls._shared_tensors = _make_skewed_inputs_and_weights(cls._num_devices)

  @classmethod
  def tearDownClass(cls) -> None:
    cls._ref_cache.clear()
    cls._shared_tensors.clear()
    super().tearDownClass()

  def _require_tpu_mesh(self) -> None:
    if jax.devices()[0].platform != "tpu":
      self.skipTest(f"Requires TPU devices, got platform={jax.devices()[0].platform}")
    if self._num_devices < _ICI_EP or self._num_devices % _ICI_EP != 0:
      self.skipTest(f"Requires >= {_ICI_EP} TPU devices divisible by ep={_ICI_EP}, got {self._num_devices}")

  def _make_config(self, run_name: str, **overrides: Any) -> Any:
    """Builds a minimal Mixtral MoE config for EP=4 probe tests."""
    kwargs = {
        "run_name": run_name,
        "base_output_directory": "/tmp/moe_a2a_probes_tpu_test",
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
        "ici_fsdp_parallelism": self._fsdp,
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
      moe_log_max_load_ratio: bool = True,
      log_required_ragged_buffer_factor: bool = False,
      moe_dropless_fallback: str | None = None,
      force_dropless: bool = False,
      num_moe_token_chunks: int = 1,
      moe_chunk_barrier: bool = False,
      compute_grads: bool = False,
  ) -> dict[str, Any]:
    """Runs RoutedMoE and returns outputs, optional grads, and sown overflow/load probes."""
    cfg = self._make_config(
        run_name=(
            f"a2a_probe_roe{int(use_ring_of_experts)}_rs{int(use_ragged_sort)}"
            f"_rbf{ragged_buffer_factor}_req{int(log_required_ragged_buffer_factor)}"
            f"_fb{moe_dropless_fallback}_fd{int(force_dropless)}_c{num_moe_token_chunks}"
            f"_b{int(moe_chunk_barrier)}"
        ),
        use_ring_of_experts=use_ring_of_experts,
        use_ragged_sort=use_ragged_sort,
        ragged_buffer_factor=ragged_buffer_factor,
        moe_log_max_load_ratio=moe_log_max_load_ratio,
        log_required_ragged_buffer_factor=log_required_ragged_buffer_factor,
        moe_dropless_fallback=moe_dropless_fallback,
        num_moe_token_chunks=num_moe_token_chunks,
        moe_chunk_barrier=moe_chunk_barrier,
    )
    mesh = Mesh(maxtext_utils.create_device_mesh(cfg), cfg.mesh_axes)
    gate_logits = self._shared_tensors["gate_logits"]
    x_arg = self._shared_tensors["inputs"]
    w0_arg = self._shared_tensors["w0"]
    w1_arg = self._shared_tensors["w1"]
    wo_arg = self._shared_tensors["wo"]

    with jax.set_mesh(mesh), nn_partitioning.axis_rules(cfg.logical_axis_rules):
      layer = moe.RoutedMoE(
          config=cfg,
          num_experts=_NUM_EXPERTS,
          num_experts_per_tok=_TOP_K,
          mesh=mesh,
          kernel_init=initializers.nd_dense_init(1.0, "fan_in", "truncated_normal"),
          kernel_axes=("embed", "mlp"),
          intermediate_dim=_MLP_DIM,
          dtype=jnp.float32,
          weight_dtype=jnp.float32,
          force_dropless=force_dropless,
          rngs=nnx.Rngs(0),
      )
      graphdef, state = nnx.split(layer)

      if compute_grads:

        def loss_fn(x_in, w0_in, w1_in, wo_in):
          m = nnx.merge(graphdef, state)
          out, _, _ = m.sparse_matmul(x_in, gate_logits, None, w0_in, w1_in, wo_in, None, None, None)
          inter = nnx.pop(m, nnx.Intermediate).to_pure_dict()
          loss = jnp.mean(out.astype(jnp.float32) ** 2)
          return loss, (out, inter)

        (_, (out, inter)), grads = jax.jit(jax.value_and_grad(loss_fn, argnums=(0, 1, 2, 3), has_aux=True))(
            x_arg, w0_arg, w1_arg, wo_arg
        )
        grads_np = tuple(np.asarray(jax.device_get(g), dtype=np.float32) for g in grads)
      else:

        @jax.jit
        def fwd(s, x_in, logits_in, w0_in, w1_in, wo_in):
          m = nnx.merge(graphdef, s)
          out, _, _ = m.sparse_matmul(x_in, logits_in, None, w0_in, w1_in, wo_in, None, None, None)
          inter = nnx.pop(m, nnx.Intermediate).to_pure_dict()
          return out, inter

        out, inter = fwd(state, x_arg, gate_logits, w0_arg, w1_arg, wo_arg)
        grads_np = None

      out_np = np.asarray(jax.device_get(out), dtype=np.float32)
      inter_np = jax.tree_util.tree_map(lambda a: np.asarray(jax.device_get(a)), inter)

    return {
        "out": out_np,
        "grads": grads_np,
        "has_overflow": _unwrap_sown(inter_np, "moe_has_overflow"),
        "max_load_ratio": float(_unwrap_sown(inter_np, "moe_max_load_ratio")),
        "required_rbf": (float(_unwrap_sown(inter_np, "moe_required_rbf")) if "moe_required_rbf" in inter_np else None),
        "took_fallback": (
            bool(_unwrap_sown(inter_np, "moe_dropless_fallback")) if "moe_dropless_fallback" in inter_np else None
        ),
    }

  def _get_roe_ref(self, key: str, **kwargs: Any) -> dict[str, Any]:
    if key not in self._ref_cache:
      self._ref_cache[key] = self._run_moe(use_ring_of_experts=True, use_ragged_sort=True, **kwargs)
    return self._ref_cache[key]

  @parameterized.named_parameters(
      ("req_true_rs_true", True, True),
      ("req_true_rs_false", True, False),
      ("req_false_rs_true", False, True),
      ("req_false_rs_false", False, False),
  )
  def test_overflow_probes_match_roe(self, log_required_rbf: bool, use_ragged_sort: bool):
    """Under overflow (rbf=1.5), A2A max_load_ratio and per-device has_overflow match RoE."""
    self._require_tpu_mesh()
    ref = self._get_roe_ref(
        "roe_overflow_rbf1p5",
        ragged_buffer_factor=1.5,
        moe_log_max_load_ratio=True,
        log_required_ragged_buffer_factor=True,
    )
    a2a = self._run_moe(
        use_ring_of_experts=False,
        use_ragged_sort=use_ragged_sort,
        ragged_buffer_factor=1.5,
        moe_log_max_load_ratio=True,
        log_required_ragged_buffer_factor=log_required_rbf,
    )
    np.testing.assert_allclose(a2a["max_load_ratio"], ref["max_load_ratio"], atol=1e-6, rtol=0.0)
    np.testing.assert_allclose(a2a["max_load_ratio"], 3.0, atol=1e-6, rtol=0.0)
    if log_required_rbf:
      self.assertIsNotNone(a2a["required_rbf"])
      np.testing.assert_allclose(a2a["max_load_ratio"], a2a["required_rbf"], atol=1e-6, rtol=0.0)
    else:
      self.assertIsNone(a2a["required_rbf"])
    np.testing.assert_array_equal(a2a["has_overflow"], ref["has_overflow"])
    self.assertTrue(bool(a2a["has_overflow"].any()))
    self.assertFalse(bool(a2a["has_overflow"].all()))

  @parameterized.named_parameters(
      ("req_true_rs_false", True, False),
      ("req_false_rs_true", False, True),
  )
  def test_non_overflow_forward_and_backward_match_roe(self, log_required_rbf: bool, use_ragged_sort: bool):
    """Without overflow (rbf=4.0), A2A probes, forward output, and dx/wi_0/wi_1/wo grads match RoE."""
    self._require_tpu_mesh()
    ref = self._get_roe_ref(
        "roe_non_overflow_rbf4p0_grad",
        ragged_buffer_factor=4.0,
        moe_log_max_load_ratio=True,
        log_required_ragged_buffer_factor=True,
        compute_grads=True,
    )
    a2a = self._run_moe(
        use_ring_of_experts=False,
        use_ragged_sort=use_ragged_sort,
        ragged_buffer_factor=4.0,
        moe_log_max_load_ratio=True,
        log_required_ragged_buffer_factor=log_required_rbf,
        compute_grads=True,
    )
    np.testing.assert_allclose(a2a["max_load_ratio"], ref["max_load_ratio"], atol=1e-6, rtol=0.0)
    if log_required_rbf:
      np.testing.assert_allclose(a2a["max_load_ratio"], a2a["required_rbf"], atol=1e-6, rtol=0.0)
    self.assertFalse(bool(a2a["has_overflow"].any()))
    np.testing.assert_array_equal(a2a["has_overflow"], ref["has_overflow"])
    np.testing.assert_allclose(a2a["out"], ref["out"], atol=1e-4, rtol=1e-4)
    _assert_grads_close(a2a["grads"], ref["grads"])

  def test_layer_fallback_matches_roe_dropless(self):
    """A2A layer fallback (rbf=1.5, rs=True) absorbs overflow and matches RoE dropless."""
    self._require_tpu_mesh()
    ref = self._get_roe_ref(
        "roe_dropless_grad",
        ragged_buffer_factor=-1.0,
        moe_log_max_load_ratio=True,
        compute_grads=True,
    )
    a2a = self._run_moe(
        use_ring_of_experts=False,
        use_ragged_sort=True,
        ragged_buffer_factor=1.5,
        moe_dropless_fallback="layer",
        moe_log_max_load_ratio=True,
    )
    self.assertTrue(a2a["took_fallback"])
    self.assertFalse(bool(a2a["has_overflow"].any()))
    np.testing.assert_allclose(a2a["max_load_ratio"], ref["max_load_ratio"], atol=1e-6, rtol=0.0)
    np.testing.assert_allclose(a2a["out"], ref["out"], atol=1e-4, rtol=1e-4)

  @parameterized.named_parameters(
      ("rs_true", True),
      ("rs_false", False),
  )
  def test_step_retry_chunked_force_dropless_matches_roe_dropless(self, use_ragged_sort: bool):
    """A2A step retry (force_dropless=True, 2 chunks, barrier, rbf=1.5) matches RoE dropless."""
    self._require_tpu_mesh()
    ref = self._get_roe_ref(
        "roe_dropless_grad",
        ragged_buffer_factor=-1.0,
        moe_log_max_load_ratio=True,
        compute_grads=True,
    )
    a2a = self._run_moe(
        use_ring_of_experts=False,
        use_ragged_sort=use_ragged_sort,
        ragged_buffer_factor=1.5,
        moe_dropless_fallback="step",
        force_dropless=True,
        num_moe_token_chunks=2,
        moe_chunk_barrier=True,
        moe_log_max_load_ratio=True,
        compute_grads=True,
    )
    self.assertFalse(bool(a2a["has_overflow"].any()))
    np.testing.assert_allclose(a2a["max_load_ratio"], ref["max_load_ratio"], atol=1e-6, rtol=0.0)
    np.testing.assert_allclose(a2a["out"], ref["out"], atol=1e-4, rtol=1e-4)
    _assert_grads_close(a2a["grads"], ref["grads"])


if __name__ == "__main__":
  absltest.main()
