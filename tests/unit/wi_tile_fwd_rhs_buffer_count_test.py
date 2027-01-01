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

"""CPU config/dispatch and TPU parity tests for wi_tile_fwd_rhs_buffer_count."""

import dataclasses
import functools
import os
import types
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
from flax import nnx
from flax.linen import partitioning as nn_partitioning
import jax
import jax.experimental.pallas.tpu as pltpu
import jax.numpy as jnp
from jax.sharding import Mesh
from maxtext.configs import pyconfig
from maxtext.configs import types as config_types
from maxtext.kernels.megablox import ops
from maxtext.kernels.megablox import pallas_mosaic_tpu_v2_gmm_kernel as forked_gmm_v2
from maxtext.layers import moe
from maxtext.layers.initializers import nd_dense_init
from maxtext.m3.core import moe as m3_moe
from maxtext.utils import maxtext_utils
from maxtext.utils import sharding
from maxtext.utils.globals import MAXTEXT_CONFIGS_DIR
from maxtext.utils.globals import MAXTEXT_PKG_DIR
from tests.utils.test_helpers import get_test_config_path
import numpy as np
import pytest
import qwix.pallas as qpl
import yaml

_TILES = forked_gmm_v2.TileSizes(256, 1024, 256)
_HEUR = forked_gmm_v2.calculate_tiling


@dataclasses.dataclass(frozen=True)
class _OldTileSizes:
  """Simulates tokamax <= 0.0.18 TileSizes without rhs_buffer_count."""

  tile_m: int
  tile_k: int
  tile_n: int
  bucket_base: int


@dataclasses.dataclass(frozen=True)
class _NewTileSizes:
  """Simulates tokamax > 0.0.18 TileSizes with rhs_buffer_count."""

  tile_m: int
  tile_k: int
  tile_n: int
  bucket_base: int
  rhs_buffer_count: int = 3


def _base_valid_kwargs(**overrides):
  """Returns baseline valid kwargs for testing wi_tile_fwd_rhs_buffer_count."""
  base = {
      "skip_jax_distributed_system": True,
      "sparse_matmul": True,
      "megablox": False,
      "use_tokamax_gmm": True,
      "use_gmm_v2": True,
      "use_gmm_v2_heuristic_tiling": False,
      "wi_tile_fwd_rhs_buffer_count": 2,
  }
  base.update(overrides)
  return base


class WiTileFwdRhsBufferCountConfigTest(parameterized.TestCase):
  """CPU tests for config declaration, base.yml/env parity, and validation across MaxTextConfig, RLConfig, and M3."""

  def test_default_is_zero_and_base_yml_matches(self):
    cfg = pyconfig.initialize(
        [os.path.join(MAXTEXT_PKG_DIR, "train.py"), get_test_config_path()],
        skip_jax_distributed_system=True,
    )
    self.assertEqual(cfg.wi_tile_fwd_rhs_buffer_count, 0)
    rl_cfg = config_types.RLConfig(run_name="rl_default", model_name="qwen3-4b")
    self.assertEqual(rl_cfg.wi_tile_fwd_rhs_buffer_count, 0)
    with open(os.path.join(MAXTEXT_CONFIGS_DIR, "base.yml"), "r", encoding="utf-8") as f:
      base_yaml = yaml.safe_load(f)
    self.assertEqual(base_yaml["wi_tile_fwd_rhs_buffer_count"], 0)
    # Verify M_WI_TILE_FWD_RHS_BUFFER_COUNT env override is picked up via base.yml key scan.
    env_kwargs = _base_valid_kwargs()
    env_kwargs.pop("wi_tile_fwd_rhs_buffer_count")
    with mock.patch.dict(os.environ, {"M_WI_TILE_FWD_RHS_BUFFER_COUNT": "2"}):
      cfg_env = pyconfig.initialize(
          [os.path.join(MAXTEXT_PKG_DIR, "train.py"), get_test_config_path()],
          **env_kwargs,
      )
    self.assertEqual(cfg_env.wi_tile_fwd_rhs_buffer_count, 2)

  @parameterized.parameters(2, 3, 4)
  def test_valid_buffer_counts_accepted_on_maxtext_and_rl(self, buf: int):
    cfg = pyconfig.initialize(
        [os.path.join(MAXTEXT_PKG_DIR, "train.py"), get_test_config_path()],
        **_base_valid_kwargs(wi_tile_fwd_rhs_buffer_count=buf),
    )
    self.assertEqual(cfg.wi_tile_fwd_rhs_buffer_count, buf)
    rl_cfg = config_types.RLConfig(
        run_name="rl_rhs_buf",
        model_name="qwen3-4b",
        sparse_matmul=True,
        megablox=False,
        use_tokamax_gmm=True,
        use_gmm_v2=True,
        use_gmm_v2_heuristic_tiling=False,
        wi_tile_fwd_rhs_buffer_count=buf,
    )
    self.assertEqual(rl_cfg.wi_tile_fwd_rhs_buffer_count, buf)

  @parameterized.parameters(-1, 1)
  def test_invalid_buffer_count_range_rejected(self, bad_buf: int):
    pattern = r"wi_tile_fwd_rhs_buffer_count must be 0 \(kernel default\) or >= 2"
    with self.assertRaisesRegex(ValueError, pattern):
      pyconfig.initialize(
          [os.path.join(MAXTEXT_PKG_DIR, "train.py"), get_test_config_path()],
          **_base_valid_kwargs(wi_tile_fwd_rhs_buffer_count=bad_buf),
      )
    with self.assertRaisesRegex(ValueError, pattern):
      config_types.RLConfig(
          run_name="rl_bad_buf",
          model_name="qwen3-4b",
          wi_tile_fwd_rhs_buffer_count=bad_buf,
      )

  @parameterized.named_parameters(
      ("gpu_hardware", {"hardware": "gpu"}, "hardware not in"),
      ("gpu_multiprocess_hardware", {"hardware": "gpu_multiprocess"}, "hardware not in"),
      ("sparse_matmul_false", {"sparse_matmul": False}, "sparse_matmul=True"),
      ("tokamax_false", {"use_tokamax_gmm": False, "use_gmm_v2": False}, "use_tokamax_gmm=True"),
      ("gmm_v2_false", {"use_gmm_v2": False}, "use_gmm_v2=True"),
      ("heuristic_true", {"use_gmm_v2_heuristic_tiling": True}, "use_gmm_v2_heuristic_tiling=False"),
      ("te_grouped_gemm_true", {"use_te_grouped_gemm": True, "use_tokamax_gmm": False}, "use_te_grouped_gemm=False"),
      ("te_moe_block_true", {"te_moe_block": True, "prefuse_moe_weights": True}, "te_moe_block=False"),
      ("fused_gmm3d_true", {"moe_use_fused_gmm3d": True}, "moe_use_fused_gmm3d=False"),
      ("tail_chunks_true", {"moe_gmm_v2_tail_chunks": True}, "moe_gmm_v2_tail_chunks=False"),
      ("emb_chunks", {"num_moe_emb_chunks": 2, "use_ring_of_experts": True}, "num_moe_emb_chunks=0"),
      ("batch_split", {"use_batch_split_schedule": True}, "use_batch_split_schedule=False"),
      ("vllm_rpa", {"attention": "vllm_rpa"}, "attention not in"),
      ("vllm_batched_rpa", {"attention": "vllm_batched_rpa"}, "attention not in"),
  )
  def test_unmet_prerequisites_rejected(self, overrides, expected_msg: str):
    with self.assertRaisesRegex(ValueError, f"wi_tile_fwd_rhs_buffer_count=2 requires:.*{expected_msg}"):
      pyconfig.initialize(
          [os.path.join(MAXTEXT_PKG_DIR, "train.py"), get_test_config_path()],
          **_base_valid_kwargs(**overrides),
      )
    rl_kwargs = {
        "run_name": "rl_bad_prereq",
        "model_name": "qwen3-4b",
        "sparse_matmul": True,
        "megablox": False,
        "use_tokamax_gmm": True,
        "use_gmm_v2": True,
        "use_gmm_v2_heuristic_tiling": False,
        "wi_tile_fwd_rhs_buffer_count": 2,
    }
    rl_kwargs.update(overrides)
    with self.assertRaisesRegex(ValueError, f"wi_tile_fwd_rhs_buffer_count=2 requires:.*{expected_msg}"):
      config_types.RLConfig(**rl_kwargs)

  def test_m3_rejects_non_default_rhs_buffer_count(self):
    stub = types.SimpleNamespace(num_experts=4, wi_tile_fwd_rhs_buffer_count=2)
    with self.assertRaisesRegex(ValueError, "wi_tile_fwd_rhs_buffer_count"):
      m3_moe.validate_moe_config(stub)


class WiTileFwdRhsBufferCountDispatchTest(parameterized.TestCase):
  """CPU tests for _gmm_route, _call_gmm_v2, and ops.gmm wiring & Tokamax capability guards."""

  @parameterized.named_parameters(
      ("none_2d_upstream", (2, False, False, _TILES, False), None, "upstream"),
      ("buf2_2d_upstream", (2, False, False, _TILES, False), 2, "upstream"),
      ("buf2_3d_aligned_fuser", (3, False, False, _TILES, False), 2, "fuser"),
      ("buf2_3d_ps_upstream", (3, False, True, _TILES, False), 2, "upstream"),
      ("buf2_3d_unaligned_upstream", (3, False, False, forked_gmm_v2.TileSizes(256, 1792, 256), False), 2, "upstream"),
  )
  def test_gmm_route_with_rhs_buffer_count(self, args, rhs_buffer_count, want: str):
    got = ops._gmm_route(*args, k_dim=1024 if args[0] == 3 else None, rhs_buffer_count=rhs_buffer_count)  # pylint: disable=protected-access
    self.assertEqual(got, want)

  @parameterized.named_parameters(
      ("heuristic", (2, False, False, _HEUR, False), False, "rhs_buffer_count requires explicit tiling"),
      ("tail_chunks", (2, False, False, _TILES, True), False, "rhs_buffer_count requires explicit tiling"),
      ("fwd_partial_sum", (2, False, True, _TILES, False), True, "forward partial_sum"),
  )
  def test_gmm_route_rejects_unsupported_rhs_buffer_count(self, args, in_fwd: bool, expected_regex: str):
    with self.assertRaisesRegex(NotImplementedError, expected_regex):
      ops._gmm_route(*args, in_fwd=in_fwd, rhs_buffer_count=2)  # pylint: disable=protected-access

  def test_call_gmm_v2_passes_rhs_buffer_count_and_guards_old_tokamax(self):
    lhs = jnp.ones((512, 1024), jnp.bfloat16)
    rhs = jnp.ones((2, 1024, 256), jnp.bfloat16)
    gs = jnp.array([256, 256], jnp.int32)
    zero_2d = jnp.zeros((512, 256), jnp.bfloat16)

    new_up_gmm = mock.Mock(TileSizes=_NewTileSizes, gmm_v2=mock.Mock(return_value=zero_2d))
    old_up_gmm = mock.Mock(TileSizes=_OldTileSizes, gmm_v2=mock.Mock(return_value=zero_2d))
    fuser = mock.Mock(gmm_v2_fusible=mock.Mock(return_value=zero_2d))
    fusion = mock.Mock(fuse=lambda f: f)

    # New Tokamax: 2D call routes to upstream with TileSizes(..., rhs_buffer_count=2).
    with (
        mock.patch.object(ops.pltpu, "get_tpu_info", autospec=True, return_value=mock.Mock(vmem_capacity_bytes=64)),
        mock.patch.object(ops, "gmm_fuser", fuser),
        mock.patch.object(ops, "tokamax_gmm_v2", new_up_gmm),
        mock.patch.object(ops, "op_fusion", fusion),
    ):
      out = ops._call_gmm_v2(  # pylint: disable=protected-access
          lhs=lhs,
          rhs=rhs,
          group_sizes=gs,
          tile_info=_TILES,
          preferred_element_type=jnp.bfloat16,
          rhs_buffer_count=2,
      )
    self.assertEqual(out.shape, (512, 256))
    new_up_gmm.gmm_v2.assert_called_once()
    tile_arg = new_up_gmm.gmm_v2.call_args.kwargs["tile_info"]
    self.assertEqual(tile_arg, _NewTileSizes(256, 1024, 256, 256, rhs_buffer_count=2))

    # Old Tokamax (<= 0.0.18, TileSizes lacks rhs_buffer_count): fails fast with NotImplementedError.
    with (
        mock.patch.object(ops.pltpu, "get_tpu_info", autospec=True, return_value=mock.Mock(vmem_capacity_bytes=64)),
        mock.patch.object(ops, "gmm_fuser", fuser),
        mock.patch.object(ops, "tokamax_gmm_v2", old_up_gmm),
        mock.patch.object(ops, "op_fusion", fusion),
        self.assertRaisesRegex(NotImplementedError, "rhs_buffer_count"),
    ):
      ops._call_gmm_v2(  # pylint: disable=protected-access
          lhs=lhs,
          rhs=rhs,
          group_sizes=gs,
          tile_info=_TILES,
          preferred_element_type=jnp.bfloat16,
          rhs_buffer_count=2,
      )

    # Missing Tokamax (== 0.0.12, modules are None): fails fast with NotImplementedError.
    with (
        mock.patch.object(ops, "gmm_fuser", None),
        mock.patch.object(ops, "tokamax_gmm_v2", None),
        mock.patch.object(ops, "op_fusion", None),
        self.assertRaisesRegex(NotImplementedError, "rhs_buffer_count"),
    ):
      ops._call_gmm_v2(  # pylint: disable=protected-access
          lhs=lhs,
          rhs=rhs,
          group_sizes=gs,
          tile_info=_TILES,
          preferred_element_type=jnp.bfloat16,
          rhs_buffer_count=2,
      )

  def test_gmm_fwd_rhs_buffer_count_applies_only_to_forward(self):
    """fwd_rhs_buffer_count is forwarded to forward _call_gmm_v2 only, never to backward DLHS."""
    lhs = jnp.ones((64, 128), jnp.bfloat16)
    rhs = jnp.ones((2, 128, 128), jnp.bfloat16)
    gs = jnp.array([32, 32], jnp.int32)
    tiling = (64, 128, 128) * 3
    seen_rhs_bufs: list[int | None] = []

    def _fake_call_gmm_v2(**kwargs):
      seen_rhs_bufs.append(kwargs.get("rhs_buffer_count"))
      a, b = kwargs["lhs"], kwargs["rhs"]
      if kwargs.get("transpose_rhs"):
        return jax.lax.dot_general(a, b[0], (((1,), (1,)), ((), ())))
      return jax.lax.dot_general(a, b[0], (((1,), (0,)), ((), ())))

    def _fake_call_tgmm_v2(**kwargs):
      a, b = kwargs["lhs"], kwargs["rhs"]
      prod = jax.lax.dot_general(a, b, (((0,), (0,)), ((), ())))
      return jnp.broadcast_to(prod[None], (2, a.shape[1], b.shape[1]))

    def loss_fn(a, b):
      y = ops.gmm(
          a,
          b,
          gs,
          preferred_element_type=jnp.bfloat16,
          tiling=tiling,
          use_tokamax_backend=True,
          use_gmm_v2=True,
          fwd_rhs_buffer_count=2,
      )
      return jnp.sum(y.astype(jnp.float32))

    with (
        mock.patch.object(ops, "_call_gmm_v2", side_effect=_fake_call_gmm_v2),
        mock.patch.object(ops, "_call_tgmm_v2", side_effect=_fake_call_tgmm_v2),
    ):
      jax.value_and_grad(loss_fn, argnums=(0, 1))(lhs, rhs)
    self.assertEqual(seen_rhs_bufs, [2, None])

  def test_gmm_rejects_invalid_fwd_rhs_buffer_count(self):
    lhs = jnp.ones((64, 128), jnp.bfloat16)
    rhs = jnp.ones((2, 128, 128), jnp.bfloat16)
    gs = jnp.array([32, 32], jnp.int32)
    with self.assertRaisesRegex(ValueError, "fwd_rhs_buffer_count must be an int >= 2"):
      ops.gmm(lhs, rhs, gs, use_tokamax_backend=True, use_gmm_v2=True, fwd_rhs_buffer_count=1)
    with self.assertRaisesRegex(ValueError, "fwd_rhs_buffer_count must be an int >= 2"):
      ops.gmm(lhs, rhs, gs, use_tokamax_backend=True, use_gmm_v2=True, fwd_rhs_buffer_count=True)
    with self.assertRaisesRegex(NotImplementedError, "requires use_tokamax_backend=True and use_gmm_v2=True"):
      ops.gmm(lhs, rhs, gs, use_tokamax_backend=False, use_gmm_v2=False, fwd_rhs_buffer_count=2)
    with self.assertRaisesRegex(NotImplementedError, "use_gmm_v2_heuristic_tiling=True"):
      ops.gmm(
          lhs,
          rhs,
          gs,
          use_tokamax_backend=True,
          use_gmm_v2=True,
          use_gmm_v2_heuristic_tiling=True,
          fwd_rhs_buffer_count=2,
      )
    with self.assertRaisesRegex(NotImplementedError, "gmm_v2_tail_chunks=True"):
      ops.gmm(
          lhs,
          rhs,
          gs,
          use_tokamax_backend=True,
          use_gmm_v2=True,
          gmm_v2_tail_chunks=True,
          fwd_rhs_buffer_count=2,
      )


@pytest.mark.tpu_only
class WiTileFwdRhsBufferCountTpuTest(parameterized.TestCase):
  """TPU parity, HLO, and VMEM-fit tests for wi_tile_fwd_rhs_buffer_count."""

  def setUp(self):
    super().setUp()
    if jax.default_backend() != "tpu":
      self.skipTest("TPU only")
    if ops.tokamax_gmm_v2 is None or not ops._upstream_gmm_supports_rhs_buffer_count(ops.tokamax_gmm_v2):  # pylint: disable=protected-access
      self.skipTest("requires upstream tokamax with TileSizes.rhs_buffer_count")

  @parameterized.product(is_3d=(False, True), dtype=("bf16", "fp8"))
  def test_gmm_rhs_buffer_count_parity_and_hlo(self, is_3d: bool, dtype: str):
    m, k, n, g = 1024, 1024, 1024, 4
    gs = jnp.array([170, 0, 341, 513], jnp.int32)
    tiling = (256, 1024, 512) * 3
    k0, k1, k2 = jax.random.split(jax.random.key(7), 3)
    x = (jax.random.normal(k0, (m, k), jnp.float32) * 0.25).astype(jnp.bfloat16)
    w = (jax.random.normal(k1, (g, k, n), jnp.float32) * 0.05).astype(jnp.bfloat16)
    dout = (jax.random.normal(k2, (m, n), jnp.float32) * 0.1).astype(jnp.bfloat16)

    if dtype == "fp8":
      wq = qpl.quantize(w, jnp.float8_e4m3fn, channelwise_axes=[0, 2], calibration_method="fixed,-224,224")
      w_in = qpl.QArray(qvalue=wq.qvalue, scale=wq.scale, zero_point=None, qtype=jnp.float8_e4m3fn)
    else:
      w_in = w
    x_in = x.reshape(m, k // 128, 128) if is_3d else x

    @functools.partial(jax.jit, static_argnames=("rhs_buf",))
    def run_fwd(rhs_buf: int | None, a, b):
      return ops.gmm(
          a,
          b,
          gs,
          preferred_element_type=jnp.bfloat16,
          tiling=tiling,
          use_tokamax_backend=True,
          use_gmm_v2=True,
          fwd_rhs_buffer_count=rhs_buf,
      )

    hlo_buf2 = run_fwd.lower(2, x_in, w_in).as_text()
    hlo_buf3 = run_fwd.lower(3, x_in, w_in).as_text()
    self.assertIn("rhsbuf_2", hlo_buf2)
    self.assertNotIn("rhsbuf_2", hlo_buf3)
    y2 = run_fwd(2, x_in, w_in)
    y3 = run_fwd(3, x_in, w_in)
    np.testing.assert_array_equal(y2.astype(jnp.float32), y3.astype(jnp.float32))

    if dtype == "bf16":

      @functools.partial(jax.jit, static_argnames=("rhs_buf",))
      def run_vjp(rhs_buf: int | None, a, b, dy):
        y, vjp_fn = jax.vjp(
            lambda x_, w_: ops.gmm(
                x_,
                w_,
                gs,
                preferred_element_type=jnp.bfloat16,
                tiling=tiling,
                use_tokamax_backend=True,
                use_gmm_v2=True,
                fwd_rhs_buffer_count=rhs_buf,
            ),
            a,
            b,
        )
        return y, vjp_fn(dy)

      y2_v, (dx2, dw2) = run_vjp(2, x_in, w_in, dout)
      y3_v, (dx3, dw3) = run_vjp(3, x_in, w_in, dout)
      np.testing.assert_array_equal(y2_v.astype(jnp.float32), y3_v.astype(jnp.float32))
      np.testing.assert_array_equal(dx2.astype(jnp.float32), dx3.astype(jnp.float32))
      np.testing.assert_array_equal(dw2.astype(jnp.float32), dw3.astype(jnp.float32))

  @pytest.mark.tpu7x_only
  def test_qwen35_397b_full_wi_tile_vmem_fit_with_rhs_buf_2(self):
    """Qwen3.5-397B full-width wi tile (512, 4096, 2048) fits in TPU7x VMEM with rhs_buffer_count=2."""
    if pltpu.get_tpu_info().vmem_capacity_bytes < 64 * 1024 * 1024:
      self.skipTest("Requires >= 64 MiB VMEM TPU (e.g. TPU v6e/v7x)")
    m, k, n, g = 2048, 4096, 2048, 8
    gs = jnp.full((g,), m // g, jnp.int32)
    k0, k1 = jax.random.split(jax.random.key(19), 2)
    x = (jax.random.normal(k0, (m, k), jnp.float32) * 0.25).astype(jnp.bfloat16)
    w = (jax.random.normal(k1, (g, k, n), jnp.float32) * 0.05).astype(jnp.bfloat16)

    @jax.jit
    def run_full_tile(a, b):
      return ops.gmm(
          a,
          b,
          gs,
          preferred_element_type=jnp.bfloat16,
          tiling=(512, 4096, 2048, 512, 1024, 1024, 512, 1024, 1024),
          use_tokamax_backend=True,
          use_gmm_v2=True,
          fwd_rhs_buffer_count=2,
      )

    @jax.jit
    def run_ref(a, b):
      return ops.gmm(
          a,
          b,
          gs,
          preferred_element_type=jnp.bfloat16,
          tiling=(512, 4096, 1024, 512, 1024, 1024, 512, 1024, 1024),
          use_tokamax_backend=True,
          use_gmm_v2=True,
      )

    hlo_text = run_full_tile.lower(x, w).as_text()
    self.assertIn("rhsbuf_2", hlo_text)
    got = run_full_tile(x, w).astype(jnp.float32)
    want = run_ref(x, w).astype(jnp.float32)
    np.testing.assert_allclose(got, want, rtol=1e-2, atol=1e-2 * float(np.max(np.abs(want))))

  def test_routed_moe_end_to_end_parity(self):
    num_devices = jax.device_count()

    def _build(rhs_buf: int):
      cfg = pyconfig.initialize(
          [None, get_test_config_path()],
          run_name=f"wi_rhs_buf_{rhs_buf}",
          enable_checkpointing=False,
          model_name="qwen3-30b-a3b",
          num_experts=max(8, num_devices),
          num_experts_per_tok=2,
          override_model_config=True,
          base_emb_dim=512,
          base_mlp_dim=512,
          base_moe_mlp_dim=512,
          dtype="bfloat16",
          weight_dtype="float32",
          sparse_matmul=True,
          megablox=False,
          use_tokamax_gmm=True,
          use_gmm_v2=True,
          prefuse_moe_weights=True,
          moe_unsliced_prefused_wi=True,
          wi_tile_fwd_batch_seq=256,
          wi_tile_fwd_embed_dim=512,
          wi_tile_fwd_mlp_dim=1024,
          wi_tile_fwd_rhs_buffer_count=rhs_buf,
          ici_fsdp_parallelism=num_devices,
          per_device_batch_size=1,
          max_target_length=64,
          log_config=False,
      )
      mesh = Mesh(maxtext_utils.create_device_mesh(cfg), cfg.mesh_axes)
      with jax.set_mesh(mesh), nn_partitioning.axis_rules(cfg.logical_axis_rules):
        layer = moe.RoutedMoE(
            config=cfg,
            num_experts=cfg.num_experts,
            num_experts_per_tok=cfg.num_experts_per_tok,
            mesh=mesh,
            kernel_init=nd_dense_init(1.0, "fan_in", "truncated_normal"),
            kernel_axes=("embed", "mlp"),
            intermediate_dim=cfg.moe_mlp_dim,
            weight_dtype=cfg.weight_dtype,
            dtype=cfg.dtype,
            rngs=nnx.Rngs(params=0),
        )
        params = nnx.state(layer, nnx.Param)
        shardings = sharding.nnx_construct_named_sharding(params, mesh)
        nnx.update(layer, jax.tree.map(jax.device_put, params, shardings))
      return cfg, mesh, layer

    cfg0, mesh, layer0 = _build(0)
    _, _, layer2 = _build(2)
    with jax.set_mesh(mesh), nn_partitioning.axis_rules(cfg0.logical_axis_rules):
      batch_sharding = sharding.create_sharding(mesh, ("activation_batch", None, None))
      x = jax.device_put(
          jax.random.normal(jax.random.key(3), (num_devices, 64, cfg0.emb_dim), jnp.bfloat16),
          batch_sharding,
      )
      ct = jax.device_put(
          jax.random.normal(jax.random.key(4), x.shape, jnp.float32),
          batch_sharding,
      )

      def loss(m, inp):
        out, _, _ = m(inp)
        return jnp.sum(out.astype(jnp.float32) * ct), out

      run = nnx.jit(nnx.value_and_grad(loss, argnums=(0, 1), has_aux=True))
      (_, out0), (grads0, dx0) = run(layer0, x)
      (_, out2), (grads2, dx2) = run(layer2, x)

    np.testing.assert_allclose(out2.astype(jnp.float32), out0.astype(jnp.float32), rtol=1e-2, atol=1e-2)
    np.testing.assert_allclose(dx2.astype(jnp.float32), dx0.astype(jnp.float32), rtol=1e-2, atol=1e-2)
    for k in ("wi", "wo"):
      g2, g0 = np.asarray(grads2[k][...], np.float32), np.asarray(grads0[k][...], np.float32)
      np.testing.assert_allclose(g2, g0, rtol=1e-2, atol=1e-2 * max(float(np.abs(g0).max()), 1e-6))


if __name__ == "__main__":
  absltest.main()
