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

"""CPU dispatch and TPU parity tests for routing GMM/TGMM v2 paths through upstream Tokamax."""

import contextlib
import functools
import inspect
import logging
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import jax
import jax.experimental.pallas.tpu as pltpu
import jax.numpy as jnp
from maxtext.kernels.megablox import ops
from maxtext.kernels.megablox import pallas_mosaic_tpu_v2_gmm_kernel as forked_gmm_v2
import numpy as np
import pytest
import qwix
from qwix._src import interception as qwix_interception
import qwix.pallas as qpl

_TILES = forked_gmm_v2.TileSizes(256, 1024, 256)
_W1792 = forked_gmm_v2.TileSizes(256, 1792, 256)
_FULL_3584 = forked_gmm_v2.TileSizes(256, 3584, 256)
_HEUR = forked_gmm_v2.calculate_tiling


def _to3d(x: jax.Array) -> jax.Array:
  return x.reshape(x.shape[0], -1, 128)


def _rand(key: jax.Array, shape: tuple[int, ...], dtype, scale: float = 0.25) -> jax.Array:
  return (jax.random.normal(key, shape, jnp.float32) * scale).astype(dtype)


def _q_fp8(x: jax.Array, axes: list[int]):
  return qpl.quantize(x, jnp.float8_e4m3fn, channelwise_axes=axes, calibration_method="fixed,-224,224")


def _route_ctx(use_upstream: bool, attr: str = "gmm_fuser"):
  return contextlib.nullcontext() if use_upstream else mock.patch.object(ops, attr, None)


def _custom_call_blocks(hlo_text: str) -> list[str]:
  """Extracts complete (possibly multi-line) custom-call ops from XLA HLO text."""
  calls, buf, depth = [], [], 0
  for line in hlo_text.splitlines():
    if not buf:
      if "custom-call" not in line:
        continue
      buf.append(line)
      depth = line.count("{") - line.count("}")
    else:
      buf.append(line)
      depth += line.count("{") - line.count("}")
    if depth <= 0:
      calls.append("\n".join(buf))
      buf, depth = [], 0
  if buf:
    calls.append("\n".join(buf))
  return calls


def _assert_distinct_hlo(runner, *args):
  """Asserts upstream and forked routes lower and compile to distinct HLO custom calls."""
  lower_new = runner.lower(True, *args)
  lower_fork = runner.lower(False, *args)
  assert lower_new.as_text() != lower_fork.as_text(), "Expected upstream and forked routes to lower distinct HLO"
  comp_new = lower_new.compile()
  comp_fork = lower_fork.compile()
  cc_new = _custom_call_blocks(comp_new.as_text())
  cc_fork = _custom_call_blocks(comp_fork.as_text())
  logging.info("HLO custom-call count upstream=%d | fork=%d", len(cc_new), len(cc_fork))
  assert (
      cc_new and cc_fork and cc_new != cc_fork
  ), f"Expected upstream and forked routes to lower distinct custom calls: upstream={cc_new} vs fork={cc_fork}"
  return comp_new, comp_fork


class UpstreamTokamaxDispatchTest(parameterized.TestCase):
  """CPU-compatible tests for _gmm_route, _tpu_vmem_limit_bytes, and _call_gmm_v2."""

  @parameterized.named_parameters(
      {"testcase_name": "3d_lhs_fuser", "args": (3, False, False, _TILES, False), "want": "fuser"},
      {"testcase_name": "3d_lhs_full_3584", "args": (3, False, False, _FULL_3584, False), "k_dim": 3584, "want": "fuser"},
      {"testcase_name": "3d_lhs_3d_out_fuser", "args": (3, True, False, _TILES, False), "want": "fuser"},
      {"testcase_name": "3d_lhs_partial_sum", "args": (3, False, True, _TILES, False), "want": "upstream"},
      {"testcase_name": "3d_out_2d_lhs", "args": (2, True, False, _TILES, False), "want": "upstream"},
      {"testcase_name": "3d_out_and_ps", "args": (3, True, True, _TILES, False), "want": "upstream"},
      {"testcase_name": "3d_out_heuristic", "args": (2, True, False, _HEUR, False), "want": "upstream"},
      {"testcase_name": "3d_lhs_ps_heuristic", "args": (3, False, True, _HEUR, False), "want": "upstream"},
      {"testcase_name": "3d_out_window_1792", "args": (3, True, False, _W1792, False), "k_dim": 7168, "want": "upstream"},
      {
          "testcase_name": "3d_fused_window_1792",
          "args": (3, False, False, _W1792, False),
          "k_dim": 7168,
          "want": "upstream",
      },
      {
          "testcase_name": "3d_lhs_nondiv_1536",
          "args": (3, False, False, _TILES, False),
          "k_dim": 1536,
          "want": "upstream",
      },
      {
          "testcase_name": "3d_lhs_nondiv_2048",
          "args": (3, False, False, forked_gmm_v2.TileSizes(256, 2048, 256), False),
          "k_dim": 7168,
          "want": "upstream",
      },
      {
          "testcase_name": "3d_lhs_oversized_512",
          "args": (3, False, False, _TILES, False),
          "k_dim": 512,
          "want": "upstream",
      },
      {
          "testcase_name": "3d_lhs_zero_tile",
          "args": (3, False, False, forked_gmm_v2.TileSizes(256, 0, 256), False),
          "k_dim": 1024,
          "want": "upstream",
      },
      {"testcase_name": "3d_fused_heuristic", "args": (3, False, False, _HEUR, False), "want": "upstream"},
      {"testcase_name": "tail_chunks", "args": (3, False, False, _TILES, True), "want": "fork"},
      {"testcase_name": "2d_only", "args": (2, False, False, _TILES, False), "want": "upstream"},
      {"testcase_name": "2d_only_2d_ps", "args": (2, False, True, _TILES, False), "want": "upstream"},
      {"testcase_name": "2d_heuristic", "args": (2, False, False, _HEUR, False), "want": "upstream"},
      {"testcase_name": "2d_ps_heuristic", "args": (2, False, True, _HEUR, False), "want": "upstream"},
      {"testcase_name": "2d_tail_chunks", "args": (2, False, False, _TILES, True), "want": "fork"},
      {"testcase_name": "2d_fwd_ps", "args": (2, False, True, _TILES, False), "in_fwd": True, "want": "fork"},
      {"testcase_name": "3d_fwd_ps", "args": (3, False, True, _TILES, False), "in_fwd": True, "want": "fork"},
      {"testcase_name": "2d_fwd_ps_heuristic", "args": (2, False, True, _HEUR, False), "in_fwd": True, "want": "fork"},
  )
  def test_gmm_route(self, args, want: str, k_dim: int | None = None, in_fwd: bool = False):
    """Verifies _gmm_route selects fuser, upstream, or fork for each layout and mode."""
    self.assertEqual(ops._gmm_route(*args, k_dim=k_dim, in_fwd=in_fwd), want)  # pylint: disable=protected-access

  def test_tpu_vmem_limit_bytes(self):
    if jax.default_backend() == "cpu":
      with self.assertRaises(ValueError):
        pltpu.get_tpu_info()
      self.assertIsNone(ops._tpu_vmem_limit_bytes())  # pylint: disable=protected-access
    fake_tpu = mock.Mock(vmem_capacity_bytes=64 * 1024 * 1024)
    with mock.patch.object(ops.pltpu, "get_tpu_info", autospec=True, return_value=fake_tpu):
      self.assertEqual(ops._tpu_vmem_limit_bytes(), int(0.96 * 64 * 1024 * 1024))  # pylint: disable=protected-access
    with mock.patch.object(ops.pltpu, "get_tpu_info", autospec=True, side_effect=ValueError("cpu")):
      self.assertIsNone(ops._tpu_vmem_limit_bytes())  # pylint: disable=protected-access

  @parameterized.named_parameters(
      {"testcase_name": "fuser", "lhs_shape": (512, 8, 128), "want": "fuser"},
      {"testcase_name": "upstream", "lhs_shape": (512, 8, 128), "out_is_3d": True, "ps_3d": True, "want": "upstream"},
      {
          "testcase_name": "heuristic",
          "lhs_shape": (512, 8, 128),
          "out_is_3d": True,
          "tile_info": _HEUR,
          "want": "upstream",
      },
      {"testcase_name": "upstream_2d", "lhs_shape": (512, 1024), "want": "upstream"},
      {"testcase_name": "upstream_2d_ps", "lhs_shape": (512, 1024), "has_ps": True, "want": "upstream"},
      {"testcase_name": "fork_2d_fwd_ps", "lhs_shape": (512, 1024), "has_ps": True, "in_fwd": True, "want": "fork"},
      {"testcase_name": "heuristic_2d", "lhs_shape": (512, 1024), "tile_info": _HEUR, "want": "upstream"},
      {
          "testcase_name": "hide_heuristic_2d",
          "lhs_shape": (512, 1024),
          "tile_info": _HEUR,
          "hide_fuser": True,
          "want": "fork",
      },
      {"testcase_name": "tail_chunks_2d", "lhs_shape": (512, 1024), "tail_chunks": True, "want": "fork"},
      {"testcase_name": "hide_upstream_2d", "lhs_shape": (512, 1024), "hide_fuser": True, "want": "fork"},
      {"testcase_name": "hide_fuser", "lhs_shape": (512, 8, 128), "hide_fuser": True, "want": "fork"},
  )
  def test_call_gmm_v2_wiring(
      self,
      lhs_shape,
      want: str,
      out_is_3d: bool = False,
      ps_3d: bool = False,
      has_ps: bool = False,
      hide_fuser: bool = False,
      tail_chunks: bool = False,
      in_fwd: bool = False,
      tile_info=_TILES,
  ):
    """Verifies _call_gmm_v2 dispatches and forwards arguments to the selected backend."""
    out_shape = (512, 2, 128) if out_is_3d else (512, 256)
    lhs, rhs = jnp.ones(lhs_shape, jnp.bfloat16), jnp.ones((2, 1024, 256), jnp.bfloat16)
    gs = jnp.array([256, 256], jnp.int32)
    ps = jnp.ones(out_shape, jnp.bfloat16) if (ps_3d or has_ps) else None
    zero_2d = jnp.zeros((512, 256), jnp.bfloat16)
    # Stand-in Tokamax modules: tests the routing and argument wiring on any tokamax version (GitHub CPU CI
    # pins tokamax==0.0.12, which predates gmm_fuser). Kernel numerics are covered by the TPU parity tests.
    fuser = mock.Mock(gmm_v2_fusible=mock.Mock(return_value=zero_2d))
    up_gmm = mock.Mock(gmm_v2=mock.Mock(return_value=zero_2d))
    fusion = mock.Mock(fuse=lambda f: f)
    if hide_fuser:
      fuser = up_gmm = fusion = None
    with (
        mock.patch.object(ops.pltpu, "get_tpu_info", autospec=True, return_value=mock.Mock(vmem_capacity_bytes=64)),
        mock.patch.object(ops, "gmm_fuser", fuser),
        mock.patch.object(ops, "tokamax_gmm_v2", up_gmm),
        mock.patch.object(ops, "op_fusion", fusion),
        mock.patch.object(ops.gmm_v2, "gmm_v2", autospec=True, return_value=jnp.ones(out_shape, jnp.bfloat16)) as fork,
    ):
      out = ops._call_gmm_v2(  # pylint: disable=protected-access
          lhs=lhs,
          rhs=rhs,
          group_sizes=gs,
          partial_sum=ps,
          tile_info=tile_info,
          preferred_element_type=jnp.bfloat16,
          out_is_3d=out_is_3d,
          tail_chunks=tail_chunks,
          in_fwd=in_fwd,
      )
    self.assertEqual(out.shape, out_shape)
    if want == "fuser":
      fuser.gmm_v2_fusible.assert_called_once()
      self.assertEqual(fuser.gmm_v2_fusible.call_args.kwargs["lhs"].shape, (512, 1024))
      self.assertEqual(fuser.gmm_v2_fusible.call_args.kwargs["vmem_limit_bytes"], int(0.96 * 64))
      up_gmm.gmm_v2.assert_not_called()
      fork.assert_not_called()
    elif want == "upstream":
      up_gmm.gmm_v2.assert_called_once()
      self.assertEqual(up_gmm.gmm_v2.call_args.kwargs["lhs"].shape, (512, 1024))
      if callable(tile_info):
        self.assertNotIn("tile_info", up_gmm.gmm_v2.call_args.kwargs)
      ps_kw = up_gmm.gmm_v2.call_args.kwargs["partial_sum"]
      if ps is not None:
        self.assertEqual(ps_kw.shape, (512, 256))
      else:
        self.assertIsNone(ps_kw)
      fork.assert_not_called()
    else:
      fork.assert_called_once()

  @parameterized.named_parameters(
      {"testcase_name": "3d_lhs_fuser", "args": (3, 2, False, _TILES), "want": "fuser"},
      {"testcase_name": "3d_rhs_fuser", "args": (2, 3, False, _TILES), "n_dim": 256, "want": "fuser"},
      {"testcase_name": "3d_rhs_window", "args": (2, 3, False, _TILES), "n_dim": 7168, "want": "upstream"},
      {"testcase_name": "3d_lhs_ps", "args": (3, 2, True, _TILES), "want": "upstream"},
      {"testcase_name": "3d_window_1792", "args": (3, 2, False, _W1792), "k_dim": 7168, "want": "upstream"},
      {
          "testcase_name": "3d_lhs_nondiv_1536",
          "args": (3, 2, False, _TILES),
          "k_dim": 1536,
          "want": "upstream",
      },
      {
          "testcase_name": "3d_lhs_nondiv_2048",
          "args": (3, 2, False, forked_gmm_v2.TileSizes(256, 2048, 256)),
          "k_dim": 7168,
          "want": "upstream",
      },
      {
          "testcase_name": "3d_rhs_oversized_512",
          "args": (2, 3, False, forked_gmm_v2.TileSizes(256, 1024, 1024)),
          "n_dim": 512,
          "want": "upstream",
      },
      {
          "testcase_name": "3d_rhs_nondiv_1536",
          "args": (2, 3, False, forked_gmm_v2.TileSizes(256, 1024, 1024)),
          "n_dim": 1536,
          "want": "upstream",
      },
      {"testcase_name": "3d_heuristic", "args": (3, 2, False, _HEUR), "want": "upstream"},
      {"testcase_name": "3d_ps_heuristic", "args": (3, 2, True, _HEUR), "want": "upstream"},
      {"testcase_name": "2d_only", "args": (2, 2, False, _TILES), "want": "upstream"},
      {"testcase_name": "2d_only_2d_ps", "args": (2, 2, True, _TILES), "want": "upstream"},
      {"testcase_name": "2d_heuristic", "args": (2, 2, False, _HEUR), "want": "upstream"},
      {"testcase_name": "2d_ps_heuristic", "args": (2, 2, True, _HEUR), "want": "upstream"},
  )
  def test_tgmm_route(self, args, want: str, k_dim: int | None = None, n_dim: int | None = None):
    self.assertEqual(ops._tgmm_route(*args, k_dim=k_dim, n_dim=n_dim), want)  # pylint: disable=protected-access

  @parameterized.named_parameters(
      {"testcase_name": "fuser", "lhs_3d": True, "want": "fuser"},
      {"testcase_name": "upstream", "lhs_3d": True, "has_ps": True, "want": "upstream"},
      {"testcase_name": "heuristic", "lhs_3d": True, "heuristic": True, "want": "upstream"},
      {"testcase_name": "upstream_2d", "want": "upstream"},
      {"testcase_name": "upstream_2d_ps", "has_ps": True, "want": "upstream"},
      {"testcase_name": "heuristic_2d", "heuristic": True, "want": "upstream"},
      {"testcase_name": "hide_heuristic_2d", "heuristic": True, "hide_fuser": True, "want": "fork"},
      {"testcase_name": "hide_upstream_2d", "hide_fuser": True, "want": "fork"},
      {"testcase_name": "hide_fuser", "lhs_3d": True, "hide_fuser": True, "want": "fork"},
  )
  def test_call_tgmm_v2_wiring(
      self, want: str, lhs_3d: bool = False, has_ps: bool = False, hide_fuser: bool = False, heuristic: bool = False
  ):
    lhs = jnp.ones((512, 8, 128) if lhs_3d else (512, 1024), jnp.bfloat16)
    rhs = jnp.ones((512, 256), jnp.bfloat16)
    gs, tiling = jnp.array([256, 256], jnp.int32), (256, 1024, 256) * 3
    ps = jnp.ones((2, 1024, 256), jnp.bfloat16) if has_ps else None
    zero_out = jnp.zeros((2, 1024, 256), jnp.bfloat16)
    # Stand-in Tokamax modules, as in test_call_gmm_v2_wiring: routing and argument wiring on any tokamax version.
    fuser = mock.Mock(tgmm_v2_fusible=mock.Mock(return_value=zero_out))
    up_gmm, up_tgmm = mock.Mock(), mock.Mock(tgmm_v2=mock.Mock(return_value=zero_out))
    fusion = mock.Mock(fuse=lambda f: f)
    if hide_fuser:
      fuser = up_gmm = up_tgmm = fusion = None
    with (
        mock.patch.object(ops.pltpu, "get_tpu_info", autospec=True, return_value=mock.Mock(vmem_capacity_bytes=64)),
        mock.patch.object(ops, "gmm_fuser", fuser),
        mock.patch.object(ops, "tokamax_gmm_v2", up_gmm),
        mock.patch.object(ops, "tokamax_tgmm_v2", up_tgmm),
        mock.patch.object(ops, "op_fusion", fusion),
        mock.patch.object(
            ops.tgmm_v2, "tgmm_v2", autospec=True, return_value=jnp.ones((2, 1024, 256), jnp.bfloat16)
        ) as fork,
    ):
      out = ops._call_tgmm_v2(  # pylint: disable=protected-access
          lhs=lhs,
          rhs=rhs,
          group_sizes=gs,
          num_actual_groups=2,
          rhs_scale=None,
          group_offset=None,
          partial_sum=ps,
          preferred_element_type=jnp.bfloat16,
          tiling=tiling,
          use_gmm_v2_heuristic_tiling=heuristic,
      )
    self.assertEqual(out.shape, (2, 1024, 256))
    if want == "fuser":
      fuser.tgmm_v2_fusible.assert_called_once()
      up_tgmm.tgmm_v2.assert_not_called()
      fork.assert_not_called()
    elif want == "upstream":
      up_tgmm.tgmm_v2.assert_called_once()
      self.assertEqual(up_tgmm.tgmm_v2.call_args.kwargs["lhs"].shape, (512, 1024))
      if heuristic:
        self.assertNotIn("tile_info", up_tgmm.tgmm_v2.call_args.kwargs)
      ps_kw = up_tgmm.tgmm_v2.call_args.kwargs["partial_sum"]
      if has_ps:
        self.assertEqual(ps_kw.shape, (2, 1024, 256))
      else:
        self.assertIsNone(ps_kw)
      fork.assert_not_called()
    else:
      fork.assert_called_once()

  def test_call_gmm_and_tgmm_jit_fuser_and_disable_qwix_interception(self):
    """Verifies CPU-side that fuser calls are wrapped in jax.jit and Qwix interception is disabled."""
    lhs_3d = jnp.ones((64, 8, 128), jnp.bfloat16)
    lhs_2d = jnp.ones((64, 1024), jnp.bfloat16)
    rhs_gmm = jnp.ones((2, 1024, 256), jnp.bfloat16)
    rhs_tgmm = jnp.ones((64, 256), jnp.bfloat16)
    gs = jnp.array([32, 32], jnp.int32)
    tiling = (256, 1024, 256) * 3

    def _dot_gmm(**kwargs):
      # Triggers lax.dot_general inside the kernel stand-in; fails if Qwix interception leaked in.
      return jax.lax.dot_general(kwargs["lhs"], kwargs["rhs"][0], (((1,), (0,)), ((), ())))

    def _dot_tgmm(**kwargs):
      prod = jax.lax.dot_general(kwargs["lhs"], kwargs["rhs"], (((0,), (0,)), ((), ())))
      return jnp.broadcast_to(prod[None], (2, 1024, 256))

    fuser = mock.Mock(
        gmm_v2_fusible=mock.Mock(side_effect=_dot_gmm),
        tgmm_v2_fusible=mock.Mock(side_effect=_dot_tgmm),
    )
    up_gmm = mock.Mock(gmm_v2=mock.Mock(side_effect=_dot_gmm))
    up_tgmm = mock.Mock(tgmm_v2=mock.Mock(side_effect=_dot_tgmm))
    fusion = mock.Mock(fuse=lambda f: f)

    def _forbid_intercept(*args, **kwargs):
      del args, kwargs
      raise AssertionError("Qwix intercepted dot_general inside _call_gmm_v2 / _call_tgmm_v2")

    def _run():
      y_fuser = ops._call_gmm_v2(  # pylint: disable=protected-access
          lhs=lhs_3d,
          rhs=rhs_gmm,
          group_sizes=gs,
          tile_info=_TILES,
          preferred_element_type=jnp.bfloat16,
      )
      y_up = ops._call_gmm_v2(  # pylint: disable=protected-access
          lhs=lhs_2d,
          rhs=rhs_gmm,
          group_sizes=gs,
          partial_sum=jnp.zeros((64, 256), jnp.bfloat16),
          tile_info=_TILES,
          preferred_element_type=jnp.bfloat16,
      )
      dw_fuser = ops._call_tgmm_v2(  # pylint: disable=protected-access
          lhs=lhs_3d,
          rhs=rhs_tgmm,
          group_sizes=gs,
          num_actual_groups=2,
          rhs_scale=None,
          group_offset=None,
          partial_sum=None,
          preferred_element_type=jnp.bfloat16,
          tiling=tiling,
          use_gmm_v2_heuristic_tiling=False,
      )
      dw_up = ops._call_tgmm_v2(  # pylint: disable=protected-access
          lhs=lhs_2d,
          rhs=rhs_tgmm,
          group_sizes=gs,
          num_actual_groups=2,
          rhs_scale=None,
          group_offset=None,
          partial_sum=None,
          preferred_element_type=jnp.bfloat16,
          tiling=tiling,
          use_gmm_v2_heuristic_tiling=False,
      )
      return y_fuser, y_up, dw_fuser, dw_up

    intercepted = qwix_interception.wrap_func_intercepted(
        _run,
        lambda: qwix_interception.Interceptor(
            mapping={"jax.lax.dot_general": _forbid_intercept},
            id="forbid_qwix_in_tokamax",
        ),
        disable_jit=False,
    )
    with (
        mock.patch.object(ops.pltpu, "get_tpu_info", autospec=True, return_value=mock.Mock(vmem_capacity_bytes=64)),
        mock.patch.object(ops, "gmm_fuser", fuser),
        mock.patch.object(ops, "tokamax_gmm_v2", up_gmm),
        mock.patch.object(ops, "tokamax_tgmm_v2", up_tgmm),
        mock.patch.object(ops, "op_fusion", fusion),
        mock.patch.object(ops.jax, "jit", wraps=jax.jit) as jit_spy,
    ):
      y_fuser, y_up, dw_fuser, dw_up = intercepted()
      # Second eager call with identical static args must hit the lru_cache instead of re-jitting.
      y_fuser_2, _, dw_fuser_2, _ = intercepted()

    self.assertEqual(y_fuser.shape, (64, 256))
    self.assertEqual(y_fuser_2.shape, (64, 256))
    self.assertEqual(y_up.shape, (64, 256))
    self.assertEqual(dw_fuser.shape, (2, 1024, 256))
    self.assertEqual(dw_fuser_2.shape, (2, 1024, 256))
    self.assertEqual(dw_up.shape, (2, 1024, 256))
    self.assertEqual(jit_spy.call_count, 2)

  def test_call_gmm_and_tgmm_public_helpers_and_fallback(self):
    """Verifies align_to, make_gmm_v2_tile_sizes, and call_gmm_v2/call_tgmm_v2 with tile_info=None."""
    self.assertEqual(ops.align_to(129, 128), 256)
    self.assertEqual(ops.align_to(256, 128), 256)

    lhs_2d = jnp.ones((64, 128), jnp.bfloat16)
    rhs_gmm = jnp.ones((2, 128, 256), jnp.bfloat16)
    rhs_tgmm = jnp.ones((64, 256), jnp.bfloat16)
    gs = jnp.array([32, 32], jnp.int32)
    out_gmm = jnp.zeros((64, 256), jnp.bfloat16)
    out_tgmm = jnp.zeros((2, 128, 256), jnp.bfloat16)

    class _FakeUpstreamTileSizes:

      def __init__(self, tile_m, tile_k, tile_n, bucket_base):
        self.tile_m = tile_m
        self.tile_k = tile_k
        self.tile_n = tile_n
        self.bucket_base = bucket_base

    fuser = mock.Mock(gmm_v2_fusible=mock.Mock(), tgmm_v2_fusible=mock.Mock())
    up_gmm = mock.Mock(gmm_v2=mock.Mock(return_value=out_gmm), TileSizes=_FakeUpstreamTileSizes)
    up_tgmm = mock.Mock(tgmm_v2=mock.Mock(return_value=out_tgmm))
    fusion = mock.Mock(fuse=lambda f: f)

    with (
        mock.patch.object(ops.pltpu, "get_tpu_info", autospec=True, return_value=mock.Mock(vmem_capacity_bytes=64)),
        mock.patch.object(ops, "gmm_fuser", fuser),
        mock.patch.object(ops, "tokamax_gmm_v2", up_gmm),
        mock.patch.object(ops, "tokamax_tgmm_v2", up_tgmm),
        mock.patch.object(ops, "op_fusion", fusion),
        mock.patch.object(ops.gmm_v2, "gmm_v2", autospec=True, return_value=out_gmm) as fork_gmm,
        mock.patch.object(ops.tgmm_v2, "tgmm_v2", autospec=True, return_value=out_tgmm) as fork_tgmm,
    ):
      ts = ops.make_gmm_v2_tile_sizes(64, 128, 128)
      self.assertIsInstance(ts, _FakeUpstreamTileSizes)
      self.assertEqual(ts.bucket_base, 64)
      res_gmm = ops.call_gmm_v2(
          lhs=lhs_2d,
          rhs=rhs_gmm,
          group_sizes=gs,
          tile_info=None,
          preferred_element_type=jnp.bfloat16,
      )
      res_tgmm = ops.call_tgmm_v2(
          lhs=lhs_2d,
          rhs=rhs_tgmm,
          group_sizes=gs,
          num_actual_groups=2,
          preferred_element_type=jnp.bfloat16,
          use_gmm_v2_heuristic_tiling=True,
          tile_info=None,
      )
      self.assertEqual(res_gmm.shape, (64, 256))
      self.assertEqual(res_tgmm.shape, (2, 128, 256))
      up_gmm.gmm_v2.assert_called_once()
      self.assertNotIn("tile_info", up_gmm.gmm_v2.call_args.kwargs)
      up_tgmm.tgmm_v2.assert_called_once()
      self.assertNotIn("tile_info", up_tgmm.tgmm_v2.call_args.kwargs)
      fork_gmm.assert_not_called()
      fork_tgmm.assert_not_called()

    with (
        mock.patch.object(ops, "gmm_fuser", None),
        mock.patch.object(ops, "tokamax_gmm_v2", None),
        mock.patch.object(ops, "tokamax_tgmm_v2", None),
        mock.patch.object(ops, "op_fusion", None),
        mock.patch.object(ops.gmm_v2, "gmm_v2", autospec=True, return_value=out_gmm) as fork_gmm,
        mock.patch.object(ops.tgmm_v2, "tgmm_v2", autospec=True, return_value=out_tgmm) as fork_tgmm,
    ):
      ts_fallback = ops.make_gmm_v2_tile_sizes(64, 128, 128)
      self.assertIsInstance(ts_fallback, forked_gmm_v2.TileSizes)
      ops.call_gmm_v2(
          lhs=lhs_2d,
          rhs=rhs_gmm,
          group_sizes=gs,
          tile_info=None,
          preferred_element_type=jnp.bfloat16,
      )
      ops.call_tgmm_v2(
          lhs=lhs_2d,
          rhs=rhs_tgmm,
          group_sizes=gs,
          num_actual_groups=2,
          preferred_element_type=jnp.bfloat16,
          use_gmm_v2_heuristic_tiling=True,
          tile_info=None,
      )
      fork_gmm.assert_called_once()
      self.assertIs(fork_gmm.call_args.kwargs["tile_info"], ops.gmm_v2.calculate_tiling)
      fork_tgmm.assert_called_once()
      self.assertIs(fork_tgmm.call_args.kwargs["tile_info"], ops.tgmm_v2.calculate_tgmm_tiling)

  def test_make_gmm_v2_tile_sizes_fork_fallback_without_unpatching_tokamax(self):
    """Regression test: make_gmm_v2_tile_sizes converts cleanly when routing hits fork fallback."""
    if ops.tokamax_gmm_v2 is None or ops.tokamax_tgmm_v2 is None:
      self.skipTest("Requires tokamax >= 0.0.18.")

    lhs_2d = jnp.ones((128, 128), jnp.bfloat16)
    rhs_gmm = jnp.ones((2, 128, 128), jnp.bfloat16)
    rhs_tgmm = jnp.ones((128, 128), jnp.bfloat16)
    ps_gmm = jnp.zeros((128, 128), jnp.bfloat16)
    gs = jnp.array([64, 64], jnp.int32)
    out_gmm = jnp.zeros((128, 128), jnp.bfloat16)
    out_tgmm = jnp.zeros((2, 128, 128), jnp.bfloat16)

    ts = ops.make_gmm_v2_tile_sizes(128, 128, 128)
    self.assertNotIsInstance(ts, forked_gmm_v2.TileSizes)

    with (
        mock.patch.object(ops.gmm_v2, "gmm_v2", autospec=True, return_value=out_gmm) as fork_gmm,
        mock.patch.object(ops.tgmm_v2, "tgmm_v2", autospec=True, return_value=out_tgmm) as fork_tgmm,
    ):
      ops.call_gmm_v2(
          lhs=lhs_2d,
          rhs=rhs_gmm,
          group_sizes=gs,
          tile_info=ts,
          preferred_element_type=jnp.bfloat16,
          tail_chunks=True,
      )
      ops.call_gmm_v2(
          lhs=lhs_2d,
          rhs=rhs_gmm,
          group_sizes=gs,
          partial_sum=ps_gmm,
          tile_info=ts,
          preferred_element_type=jnp.bfloat16,
          in_fwd=True,
      )
      with mock.patch.object(ops, "gmm_fuser", None):
        ops.call_gmm_v2(
            lhs=lhs_2d,
            rhs=rhs_gmm,
            group_sizes=gs,
            tile_info=ts,
            preferred_element_type=jnp.bfloat16,
        )
        ops.call_tgmm_v2(
            lhs=lhs_2d,
            rhs=rhs_tgmm,
            group_sizes=gs,
            num_actual_groups=2,
            preferred_element_type=jnp.bfloat16,
            tile_info=ts,
        )

    self.assertEqual(fork_gmm.call_count, 3)
    for call in fork_gmm.call_args_list:
      self.assertEqual(call.kwargs["tile_info"], forked_gmm_v2.TileSizes(128, 128, 128))
      self.assertIsInstance(call.kwargs["tile_info"], forked_gmm_v2.TileSizes)
    fork_tgmm.assert_called_once()
    self.assertEqual(fork_tgmm.call_args.kwargs["tile_info"], forked_gmm_v2.TileSizes(128, 128, 128))
    self.assertIsInstance(fork_tgmm.call_args.kwargs["tile_info"], forked_gmm_v2.TileSizes)

  def test_call_gmm_and_tgmm_defaults_validation_and_typed_signatures(self):
    """Verifies call_tgmm_v2 defaults, ValueError guards, and explicit typed wrapper signatures."""
    for fn in (ops.call_gmm_v2, ops.call_tgmm_v2):
      params = inspect.signature(fn).parameters
      self.assertFalse(any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()))
      self.assertIn("lhs", params)
      self.assertIn("tile_info", params)
      self.assertIn("use_gmm_v2_heuristic_tiling", params)

    lhs_2d = jnp.ones((64, 128), jnp.bfloat16)
    rhs_gmm = jnp.ones((2, 128, 256), jnp.bfloat16)
    rhs_tgmm = jnp.ones((64, 256), jnp.bfloat16)
    gs = jnp.array([32, 32], jnp.int32)
    out_tgmm = jnp.zeros((2, 128, 256), jnp.bfloat16)

    class _FakeUpstreamTileSizes:

      def __init__(self, tile_m, tile_k, tile_n, bucket_base=None):
        self.tile_m = tile_m
        self.tile_k = tile_k
        self.tile_n = tile_n
        self.bucket_base = tile_m if bucket_base is None else bucket_base

    fuser = mock.Mock(gmm_v2_fusible=mock.Mock(), tgmm_v2_fusible=mock.Mock())
    up_gmm = mock.Mock(gmm_v2=mock.Mock(), TileSizes=_FakeUpstreamTileSizes)
    up_tgmm = mock.Mock(tgmm_v2=mock.Mock(return_value=out_tgmm))
    fusion = mock.Mock(fuse=lambda f: f)

    # Default call_tgmm_v2 (tile_info=None, use_gmm_v2_heuristic_tiling=False, tiling=()) uses heuristic tiling.
    with (
        mock.patch.object(ops.pltpu, "get_tpu_info", autospec=True, return_value=mock.Mock(vmem_capacity_bytes=64)),
        mock.patch.object(ops, "gmm_fuser", fuser),
        mock.patch.object(ops, "tokamax_gmm_v2", up_gmm),
        mock.patch.object(ops, "tokamax_tgmm_v2", up_tgmm),
        mock.patch.object(ops, "op_fusion", fusion),
    ):
      ops.call_tgmm_v2(
          lhs=lhs_2d,
          rhs=rhs_tgmm,
          group_sizes=gs,
          num_actual_groups=2,
          preferred_element_type=jnp.bfloat16,
      )
      up_tgmm.tgmm_v2.assert_called_once()
      self.assertNotIn("tile_info", up_tgmm.tgmm_v2.call_args.kwargs)

      up_tgmm.tgmm_v2.reset_mock()
      ops.call_tgmm_v2(
          lhs=lhs_2d,
          rhs=rhs_tgmm,
          group_sizes=gs,
          num_actual_groups=2,
          preferred_element_type=jnp.bfloat16,
          tiling=(64, 128, 128, 64, 128, 128, 128, 256, 256),
      )
      up_tgmm.tgmm_v2.assert_called_once()
      tgmm_ts = up_tgmm.tgmm_v2.call_args.kwargs["tile_info"]
      self.assertEqual((tgmm_ts.tile_m, tgmm_ts.tile_k, tgmm_ts.tile_n), (128, 256, 256))

    with (
        mock.patch.object(ops, "gmm_fuser", None),
        mock.patch.object(ops, "tokamax_gmm_v2", None),
        mock.patch.object(ops, "tokamax_tgmm_v2", None),
        mock.patch.object(ops, "op_fusion", None),
        mock.patch.object(ops.tgmm_v2, "tgmm_v2", autospec=True, return_value=out_tgmm) as fork_tgmm,
    ):
      ops.call_tgmm_v2(
          lhs=lhs_2d,
          rhs=rhs_tgmm,
          group_sizes=gs,
          num_actual_groups=2,
          preferred_element_type=jnp.bfloat16,
      )
      fork_tgmm.assert_called_once()
      self.assertIs(fork_tgmm.call_args.kwargs["tile_info"], ops.tgmm_v2.calculate_tgmm_tiling)

    # Validation errors: short tiling tuple and conflicting heuristic + explicit tile_info.
    with self.assertRaisesRegex(ValueError, "at least 9"):
      ops.call_tgmm_v2(
          lhs=lhs_2d,
          rhs=rhs_tgmm,
          group_sizes=gs,
          num_actual_groups=2,
          preferred_element_type=jnp.bfloat16,
          tiling=(128, 128, 128),
      )

    explicit_tile = forked_gmm_v2.TileSizes(64, 128, 128)
    with self.assertRaisesRegex(ValueError, "use_gmm_v2_heuristic_tiling"):
      ops.call_gmm_v2(
          lhs=lhs_2d,
          rhs=rhs_gmm,
          group_sizes=gs,
          tile_info=explicit_tile,
          use_gmm_v2_heuristic_tiling=True,
          preferred_element_type=jnp.bfloat16,
      )
    with self.assertRaisesRegex(ValueError, "use_gmm_v2_heuristic_tiling"):
      ops.call_tgmm_v2(
          lhs=lhs_2d,
          rhs=rhs_tgmm,
          group_sizes=gs,
          num_actual_groups=2,
          preferred_element_type=jnp.bfloat16,
          use_gmm_v2_heuristic_tiling=True,
          tile_info=explicit_tile,
      )


@pytest.mark.tpu_only
class UpstreamTokamaxTpuParityTest(parameterized.TestCase):
  """TPU parity tests: upstream Tokamax GMM/TGMM routes vs forked pallas_mosaic_tpu_v2 kernels."""

  def setUp(self):
    super().setUp()
    if jax.default_backend() != "tpu":
      self.skipTest("TPU only")
    if ops.gmm_fuser is None or ops.op_fusion is None or ops.tokamax_tgmm_v2 is None:
      self.skipTest("needs tokamax >= 0.0.18")

  @parameterized.product(path=("3d_lhs_fuser", "3d_lhs_window", "3d_out", "3d_partial_sum"), dtype=("bf16", "fp8"))
  def test_gmm_parity_vs_forked(self, path: str, dtype: str):
    high_vmem = path == "3d_lhs_fuser" and dtype == "fp8" and pltpu.get_tpu_info().vmem_capacity_bytes >= 64 * 1024 * 1024
    if path == "3d_lhs_window":
      m, k, n, g, tile_k = 2048, 7168, 1024, 4, _W1792.tile_k
    elif high_vmem:
      m, k, n, g, tile_k = 2048, 7168, 2048, 16, 7168
    else:
      m, k, n, g, tile_k = 2048, 2048, 1024, 4, 1024
    gs = jnp.full((g,), m // g, jnp.int32) if high_vmem else jnp.array([300, 0, 517, 700], jnp.int32)
    tiling = (512, tile_k, n) * 3
    k0, k1, k2 = jax.random.split(jax.random.key(11), 3)
    lhs_shape = (m, n) if path == "3d_partial_sum" else (m, k)
    x_raw, w_raw = _rand(k0, lhs_shape, jnp.bfloat16), _rand(k1, (g, k, n), jnp.bfloat16, 0.05)

    is_3d_lhs = path in ("3d_lhs_fuser", "3d_lhs_window")
    if dtype == "fp8":
      xq = _q_fp8(x_raw, [])
      wq = _q_fp8(w_raw, [] if path == "3d_partial_sum" else [0, 2])
      lhs_in = qpl.QArray(
          qvalue=_to3d(xq.qvalue) if is_3d_lhs else xq.qvalue,
          scale=xq.scale,
          zero_point=None,
          qtype=xq.qtype,
      )
      rhs_in = (
          wq.qvalue
          if path == "3d_partial_sum"
          else qpl.QArray(qvalue=wq.qvalue, scale=wq.scale, zero_point=None, qtype=jnp.float8_e4m3fn)
      )
      dlhs_scale = wq.scale
    else:
      lhs_in = _to3d(x_raw) if is_3d_lhs else x_raw
      rhs_in, dlhs_scale = w_raw, None

    if path == "3d_partial_sum":
      ps_in = _to3d(_rand(k2, (m, k), jnp.bfloat16, 0.1))

      @functools.partial(jax.jit, static_argnames=("use_upstream",))
      def runner(use_upstream: bool, a, b, p):
        with _route_ctx(use_upstream):
          return ops._dlhs_run_tokamax_v2(  # pylint: disable=protected-access
              a,
              b,
              gs,
              None,
              jnp.bfloat16,
              tiling,
              False,
              p,
              lhs_scale=dlhs_scale,
              fuse_dlhs_scale=True,
              use_dlhs_transpose_rhs=True,
              out_is_3d=True,
              fuse_3d_dlhs_ps=True,
          )[0]

      comp_new, comp_fork = _assert_distinct_hlo(runner, lhs_in, rhs_in, ps_in)
      y_new, y_fork = comp_new(lhs_in, rhs_in, ps_in), comp_fork(lhs_in, rhs_in, ps_in)
    else:

      @functools.partial(jax.jit, static_argnames=("use_upstream",))
      def runner(use_upstream: bool, a, b):
        with _route_ctx(use_upstream):
          return ops.gmm(
              a, b, gs, jnp.bfloat16, tiling, use_tokamax_backend=True, use_gmm_v2=True, out_is_3d=(path == "3d_out")
          )

      comp_new, comp_fork = _assert_distinct_hlo(runner, lhs_in, rhs_in)
      y_new, y_fork = comp_new(lhs_in, rhs_in), comp_fork(lhs_in, rhs_in)

    got, want = y_new.astype(jnp.float32), y_fork.astype(jnp.float32)
    self.assertEqual(y_new.shape, y_fork.shape)
    if dtype == "bf16":
      np.testing.assert_array_equal(got, want)
    else:
      np.testing.assert_allclose(got, want, rtol=2e-2, atol=2e-2 * float(np.max(np.abs(want))))
      self.assertLessEqual(float(np.mean(np.asarray(got) != np.asarray(want))), 1e-3)

  @parameterized.parameters("bf16", "fp8_accum_chunk")
  def test_ops_gmm_vjp_matches_forked(self, mode: str):
    m, d, f, g = 2048, 2048, 1024, 4
    gs = jnp.array([300, 0, 517, 700], jnp.int32)
    k0, k1, k2, k3, k4 = jax.random.split(jax.random.key(35), 5)
    x, w0, w1, wo = (
        _rand(k0, (m, d), jnp.bfloat16),
        _rand(k1, (g, d, f), jnp.bfloat16, 0.05),
        _rand(k4, (g, d, f), jnp.bfloat16, 0.05),
        _rand(k2, (g, f, d), jnp.bfloat16, 0.05),
    )
    dout = _to3d(_rand(k3, (m, d), jnp.bfloat16, 1e-2))
    tiling, use_qwix = (512, 1024, 1024) * 3, mode == "fp8_accum_chunk"
    rule = None
    xq3 = _to3d(x)
    if use_qwix:
      rule = qwix.QtRule(
          weight_qtype=jnp.float8_e4m3fn,
          act_qtype=jnp.float8_e4m3fn,
          bwd_qtype=jnp.float8_e4m3fn,
          weight_calibration_method="fixed,-224,224",
          act_calibration_method="fixed,-224,224",
          bwd_calibration_method="fixed,0.00125",
          disable_channelwise_axes=True,
      )
      xq = _q_fp8(x, [])
      xq3 = qpl.QArray(qvalue=_to3d(xq.qvalue), scale=xq.scale, zero_point=None, qtype=xq.qtype)
    common = {
        "preferred_element_type": jnp.bfloat16,
        "use_qwix_quantization": use_qwix,
        "qwix_rule": rule,
        "use_gmm_v2": True,
        "use_tokamax_backend": True,
        "use_dlhs_transpose_rhs": True,
        "fuse_dlhs_scale": True,
        "fuse_3d_dlhs_ps": True,
    }

    @functools.partial(jax.jit, static_argnames=("use_upstream",))
    def runner(use_upstream: bool, x_in, w0_in, w1_in, wo_in):
      def fwd(a, b, c, e):
        h0, x1 = ops.gmm(a, b, gs, tiling=tiling, return_lhs=True, **common)
        h1 = ops.gmm(x1, c, gs, tiling=tiling, **common)
        h = (jax.nn.silu(h0.astype(jnp.float32)) * h1.astype(jnp.float32)).astype(jnp.bfloat16)
        return ops.gmm(h, e, gs, tiling=tiling, out_is_3d=True, **common)

      with _route_ctx(use_upstream):
        out, vjp = jax.vjp(fwd, x_in, w0_in, w1_in, wo_in)
        return out, vjp(dout)

    comp_new, comp_fork = _assert_distinct_hlo(runner, xq3, w0, w1, wo)
    out_new, grads_new = comp_new(xq3, w0, w1, wo)
    out_fork, grads_fork = comp_fork(xq3, w0, w1, wo)
    np.testing.assert_array_equal(out_new.astype(jnp.float32), out_fork.astype(jnp.float32))
    if use_qwix:
      dx_n = grads_new[0].qvalue.astype(jnp.float32) * grads_new[0].scale
      dx_f = grads_fork[0].qvalue.astype(jnp.float32) * grads_fork[0].scale
      np.testing.assert_allclose(dx_n, dx_f, rtol=1e-2, atol=1e-2)
      for g_n, g_f in zip(grads_new[1:], grads_fork[1:]):
        np.testing.assert_allclose(g_n.astype(jnp.float32), g_f.astype(jnp.float32), rtol=1e-2, atol=1e-2)
    else:
      for g_n, g_f in zip(grads_new, grads_fork):
        np.testing.assert_array_equal(g_n.astype(jnp.float32), g_f.astype(jnp.float32))

  @parameterized.product(has_ps=(False, True), dtype=("bf16", "fp8"))
  def test_tgmm_parity_vs_forked(self, has_ps: bool, dtype: str):
    m, d, f, g = 2048, 2048, 1024, 4
    gs, tiling = jnp.array([300, 0, 517, 700], jnp.int32), (512, 1024, 1024) * 3
    k0, k1, k2 = jax.random.split(jax.random.key(41), 3)
    dout_raw, lhs_raw = _rand(k0, (m, f), jnp.bfloat16), _rand(k1, (m, d), jnp.bfloat16)
    if dtype == "fp8":
      dq, xq = _q_fp8(dout_raw, []), _q_fp8(lhs_raw, [])
      dout_in = qpl.QArray(qvalue=dq.qvalue, scale=dq.scale, zero_point=None, qtype=dq.qtype)
      lhs3_in = _to3d(xq.qvalue)
    else:
      dout_in, lhs3_in = dout_raw, _to3d(lhs_raw)
    ps_in = _rand(k2, (g, d, f), jnp.float32, 0.1) if has_ps else None

    @functools.partial(jax.jit, static_argnames=("use_upstream",))
    def runner(use_upstream: bool, c, a, p):
      with _route_ctx(use_upstream, "tokamax_tgmm_v2"):
        return ops._drhs_run_tokamax_v2(  # pylint: disable=protected-access
            c, a, gs, None, g, jnp.float32, tiling, False, partial_sum=p
        )

    comp_new, comp_fork = _assert_distinct_hlo(runner, dout_in, lhs3_in, ps_in)
    y_new, y_fork = comp_new(dout_in, lhs3_in, ps_in), comp_fork(dout_in, lhs3_in, ps_in)
    if dtype == "bf16":
      np.testing.assert_array_equal(y_new, y_fork)
    else:
      np.testing.assert_allclose(y_new, y_fork, rtol=2e-2, atol=2e-2 * float(np.max(np.abs(y_fork))))

  @parameterized.parameters("bf16", "fp8_accum_chunk")
  def test_ops_gmm_tgmm_vjp_matches_forked(self, mode: str):
    m, d, f, g = 2048, 2048, 1024, 4
    gs = jnp.array([300, 0, 517, 700], jnp.int32)
    k0, k1, k2, k3 = jax.random.split(jax.random.key(45), 4)
    x = _rand(k0, (m, d), jnp.bfloat16)
    wi, wo = _rand(k1, (g, d, f), jnp.bfloat16, 0.05), _rand(k2, (g, f, d), jnp.bfloat16, 0.05)
    douts = [_rand(k, (m, d), jnp.bfloat16, 1e-2) for k in jax.random.split(k3, 2)]
    tiling, use_qwix = (512, 1024, 1024) * 3, mode == "fp8_accum_chunk"
    rule = None
    xq3 = _to3d(x)
    if use_qwix:
      rule = qwix.QtRule(
          weight_qtype=jnp.float8_e4m3fn,
          act_qtype=jnp.float8_e4m3fn,
          bwd_qtype=jnp.float8_e4m3fn,
          weight_calibration_method="fixed,-224,224",
          act_calibration_method="fixed,-224,224",
          bwd_calibration_method="fixed,0.00125",
          disable_channelwise_axes=True,
      )
      xq = _q_fp8(x, [])
      xq3 = qpl.QArray(qvalue=_to3d(xq.qvalue), scale=xq.scale, zero_point=None, qtype=xq.qtype)
    common = {
        "preferred_element_type": jnp.bfloat16,
        "use_qwix_quantization": use_qwix,
        "qwix_rule": rule,
        "use_gmm_v2": True,
        "use_tokamax_backend": True,
        "use_dlhs_transpose_rhs": True,
        "fuse_dlhs_scale": True,
        "fuse_3d_dlhs_ps": True,
    }

    @functools.partial(jax.jit, static_argnames=("use_upstream",))
    def runner(use_upstream: bool, x_in, wi_in, wo_in):
      def chunk(a, bi, bo, ret_rhs):
        res0 = ops.gmm(a, bi, gs, tiling=tiling, return_rhs=ret_rhs, **common)
        h0, wi_out = res0 if ret_rhs else (res0, bi)
        act = jax.nn.silu(h0.astype(jnp.float32)).astype(jnp.bfloat16)
        res1 = ops.gmm(act, bo, gs, tiling=tiling, return_rhs=ret_rhs, out_is_3d=True, **common)
        out, wo_out = res1 if ret_rhs else (res1, bo)
        return out, (wi_out, wo_out)

      def fwd(a, bi, bo):
        out_a, (wi_q, wo_q) = chunk(a, bi, bo, True)
        return out_a, chunk(a, wi_q, wo_q, False)[0]

      with _route_ctx(use_upstream, "tokamax_tgmm_v2"):
        outs, vjp = jax.vjp(fwd, x_in, wi_in, wo_in)
        return outs, vjp(tuple(_to3d(c) for c in douts))

    comp_new, comp_fork = _assert_distinct_hlo(runner, xq3, wi, wo)
    outs_new, grads_new = comp_new(xq3, wi, wo)
    outs_fork, grads_fork = comp_fork(xq3, wi, wo)
    for o_n, o_f in zip(outs_new, outs_fork):
      np.testing.assert_array_equal(o_n.astype(jnp.float32), o_f.astype(jnp.float32))
    if use_qwix:
      dx_n = grads_new[0].qvalue.astype(jnp.float32) * grads_new[0].scale
      dx_f = grads_fork[0].qvalue.astype(jnp.float32) * grads_fork[0].scale
      np.testing.assert_allclose(dx_n, dx_f, rtol=1e-2, atol=1e-2)
      for g_n, g_f in zip(grads_new[1:], grads_fork[1:]):
        np.testing.assert_allclose(g_n.astype(jnp.float32), g_f.astype(jnp.float32), rtol=1e-2, atol=1e-2)
    else:
      for g_n, g_f in zip(grads_new, grads_fork):
        np.testing.assert_array_equal(g_n.astype(jnp.float32), g_f.astype(jnp.float32))

  def test_eager_shard_map_fuser_does_not_leak_smem(self):
    m, d, f, g = 256, 2048, 512, 4
    gs = jnp.array([64, 64, 64, 64], jnp.int32)
    k0, k1 = jax.random.split(jax.random.key(51), 2)
    x = _rand(k0, (m, d), jnp.bfloat16)
    w = _rand(k1, (g, d, f), jnp.bfloat16, 0.05)
    tiling = (256, 512, 256) * 3
    mesh = jax.sharding.Mesh(np.array(jax.devices()), ("ep",))

    def step(a, b):
      def fn(a_in, b_in):
        return ops.gmm(
            _to3d(a_in),
            b_in,
            gs,
            tiling=tiling,
            preferred_element_type=jnp.bfloat16,
            use_gmm_v2=True,
            use_tokamax_backend=True,
        )

      y, vjp = jax.vjp(fn, a, b)
      return y, vjp(jnp.ones_like(y))

    shmap = jax.shard_map(
        step,
        mesh=mesh,
        in_specs=(jax.sharding.PartitionSpec(), jax.sharding.PartitionSpec()),
        out_specs=(jax.sharding.PartitionSpec(), (jax.sharding.PartitionSpec(), jax.sharding.PartitionSpec())),
        check_vma=False,
    )
    y_out, (dx_out, dw_out) = shmap(x, w)
    self.assertEqual(y_out.shape, (m, f))
    self.assertEqual(dx_out.shape, (m, d))
    self.assertEqual(dw_out.shape, (g, d, f))

  @parameterized.parameters(("3d", True), ("2d", False))
  def test_qwix_interception_disabled_inside_tokamax_v2(self, layout: str, use_3d: bool):
    """Qwix must not intercept dot_general/matmul inside Tokamax pl.kernel GMM/TGMM."""
    del layout
    m, d, f, g = 256, 2048, 512, 4
    gs = jnp.array([64, 64, 64, 64], jnp.int32)
    k0, k1 = jax.random.split(jax.random.key(61), 2)
    x = _rand(k0, (m, d), jnp.bfloat16)
    w = _rand(k1, (g, d, f), jnp.bfloat16, 0.05)
    tiling = (256, 2048, 512) * 3
    rule = qwix.QtRule(
        module_path=".*",
        weight_qtype=jnp.float8_e4m3fn,
        act_qtype=jnp.float8_e4m3fn,
        bwd_qtype=jnp.float8_e5m2,
        weight_calibration_method="absmax",
        act_calibration_method="absmax",
        bwd_calibration_method="absmax",
        op_names=("dot_general", "gmm"),
    )

    def bad_dot_general(*args, **kwargs):
      del args, kwargs
      raise AssertionError("Qwix intercepted dot_general/matmul inside Tokamax pl.kernel!")

    def loss_fn(a, b):
      y = ops.gmm(
          _to3d(a) if use_3d else a,
          b,
          gs,
          tiling=tiling,
          preferred_element_type=jnp.bfloat16,
          use_qwix_quantization=True,
          qwix_rule=rule,
          use_gmm_v2=True,
          use_tokamax_backend=True,
      )
      return jnp.sum(y.astype(jnp.float32))

    wrapped = qwix_interception.wrap_func_intercepted(
        jax.jit(jax.value_and_grad(loss_fn, argnums=(0, 1))),
        lambda: qwix_interception.Interceptor(
            mapping={
                "jax.lax.dot_general": bad_dot_general,
                "jax.numpy.matmul": bad_dot_general,
            },
            id=f"bad_qwix_dot_{use_3d}",
        ),
        disable_jit=False,
    )
    val, (dx, dw) = wrapped(x, w)
    self.assertTrue(np.isfinite(float(val)))
    self.assertEqual(dx.shape, (m, d))
    self.assertEqual(dw.shape, (g, d, f))

  @parameterized.product(path=("2d_fwd", "2d_dlhs", "2d_dlhs_ps"), dtype=("bf16", "fp8"))
  def test_gmm_2d_parity_vs_forked(self, path: str, dtype: str):
    m, k, n, g = 2048, 2048, 1024, 4
    gs = jnp.array([300, 0, 517, 700], jnp.int32)
    tiling = (512, 1024, 1024) * 3
    k0, k1, k2 = jax.random.split(jax.random.key(71), 3)
    lhs_shape = (m, n) if path != "2d_fwd" else (m, k)
    x_raw, w_raw = _rand(k0, lhs_shape, jnp.bfloat16), _rand(k1, (g, k, n), jnp.bfloat16, 0.05)

    if dtype == "fp8":
      xq = _q_fp8(x_raw, [])
      wq = _q_fp8(w_raw, [] if path != "2d_fwd" else [0, 2])
      lhs_in = (
          x_raw if path == "2d_fwd" else qpl.QArray(qvalue=xq.qvalue, scale=xq.scale, zero_point=None, qtype=xq.qtype)
      )
      rhs_in = (
          qpl.QArray(qvalue=wq.qvalue, scale=wq.scale, zero_point=None, qtype=jnp.float8_e4m3fn)
          if path == "2d_fwd"
          else wq.qvalue
      )
      dlhs_scale = wq.scale
    else:
      lhs_in, rhs_in, dlhs_scale = x_raw, w_raw, None

    if path == "2d_fwd":

      @functools.partial(jax.jit, static_argnames=("use_upstream",))
      def runner(use_upstream: bool, a, b):
        with _route_ctx(use_upstream, "tokamax_gmm_v2"):
          return ops.gmm(a, b, gs, jnp.bfloat16, tiling, use_tokamax_backend=True, use_gmm_v2=True)

      comp_new, comp_fork = _assert_distinct_hlo(runner, lhs_in, rhs_in)
      y_new, y_fork = comp_new(lhs_in, rhs_in), comp_fork(lhs_in, rhs_in)
    else:
      ps_in = _rand(k2, (m, k), jnp.bfloat16, 0.1) if path == "2d_dlhs_ps" else None

      @functools.partial(jax.jit, static_argnames=("use_upstream",))
      def runner(use_upstream: bool, a, b, p):
        with _route_ctx(use_upstream, "tokamax_gmm_v2"):
          return ops._dlhs_run_tokamax_v2(  # pylint: disable=protected-access
              a,
              b,
              gs,
              None,
              jnp.bfloat16,
              tiling,
              False,
              p,
              lhs_scale=dlhs_scale,
              fuse_dlhs_scale=True,
              use_dlhs_transpose_rhs=True,
          )[0]

      comp_new, comp_fork = _assert_distinct_hlo(runner, lhs_in, rhs_in, ps_in)
      y_new, y_fork = comp_new(lhs_in, rhs_in, ps_in), comp_fork(lhs_in, rhs_in, ps_in)

    got, want = y_new.astype(jnp.float32), y_fork.astype(jnp.float32)
    self.assertEqual(y_new.shape, y_fork.shape)
    if dtype == "bf16":
      np.testing.assert_array_equal(got, want)
    else:
      np.testing.assert_allclose(got, want, rtol=2e-2, atol=2e-2 * float(np.max(np.abs(want))))
      self.assertLessEqual(float(np.mean(np.asarray(got) != np.asarray(want))), 1e-3)

  @parameterized.product(has_ps=(False, True), dtype=("bf16", "fp8"))
  def test_tgmm_2d_parity_vs_forked(self, has_ps: bool, dtype: str):
    m, d, f, g = 2048, 2048, 1024, 4
    gs, tiling = jnp.array([300, 0, 517, 700], jnp.int32), (512, 1024, 1024) * 3
    k0, k1, k2 = jax.random.split(jax.random.key(81), 3)
    dout_raw, lhs_raw = _rand(k0, (m, f), jnp.bfloat16), _rand(k1, (m, d), jnp.bfloat16)
    if dtype == "fp8":
      dq, xq = _q_fp8(dout_raw, []), _q_fp8(lhs_raw, [])
      dout_in = qpl.QArray(qvalue=dq.qvalue, scale=dq.scale, zero_point=None, qtype=dq.qtype)
      lhs_in = xq.qvalue
    else:
      dout_in, lhs_in = dout_raw, lhs_raw
    ps_in = _rand(k2, (g, d, f), jnp.float32, 0.1) if has_ps else None

    @functools.partial(jax.jit, static_argnames=("use_upstream",))
    def runner(use_upstream: bool, c, a, p):
      with _route_ctx(use_upstream, "tokamax_tgmm_v2"):
        return ops._drhs_run_tokamax_v2(  # pylint: disable=protected-access
            c, a, gs, None, g, jnp.float32, tiling, False, partial_sum=p
        )

    comp_new, comp_fork = _assert_distinct_hlo(runner, dout_in, lhs_in, ps_in)
    y_new, y_fork = comp_new(dout_in, lhs_in, ps_in), comp_fork(dout_in, lhs_in, ps_in)
    if dtype == "bf16":
      np.testing.assert_array_equal(y_new, y_fork)
    else:
      np.testing.assert_allclose(y_new, y_fork, rtol=2e-2, atol=2e-2 * float(np.max(np.abs(y_fork))))

  @parameterized.parameters("bf16", "fp8_accum_chunk")
  def test_ops_gmm_2d_vjp_matches_forked(self, mode: str):
    m, d, f, g = 2048, 2048, 1024, 4
    gs = jnp.array([300, 0, 517, 700], jnp.int32)
    k0, k1, k2, k3, k4 = jax.random.split(jax.random.key(91), 5)
    x = _rand(k0, (m, d), jnp.bfloat16)
    w0 = _rand(k1, (g, d, f), jnp.bfloat16, 0.05)
    w1 = _rand(k4, (g, d, f), jnp.bfloat16, 0.05)
    wo = _rand(k2, (g, f, d), jnp.bfloat16, 0.05)
    douts = [_rand(k, (m, d), jnp.bfloat16, 1e-2) for k in jax.random.split(k3, 2)]
    tiling, use_qwix = (512, 1024, 1024) * 3, mode == "fp8_accum_chunk"
    rule = None
    x_in = x
    if use_qwix:
      rule = qwix.QtRule(
          weight_qtype=jnp.float8_e4m3fn,
          act_qtype=jnp.float8_e4m3fn,
          bwd_qtype=jnp.float8_e4m3fn,
          weight_calibration_method="fixed,-224,224",
          act_calibration_method="fixed,-224,224",
          bwd_calibration_method="fixed,0.00125",
          disable_channelwise_axes=True,
      )
      x_in = _q_fp8(x, [])
    common = {
        "preferred_element_type": jnp.bfloat16,
        "use_qwix_quantization": use_qwix,
        "qwix_rule": rule,
        "use_gmm_v2": True,
        "use_tokamax_backend": True,
        "use_dlhs_transpose_rhs": True,
        "fuse_dlhs_scale": True,
    }

    @functools.partial(jax.jit, static_argnames=("use_upstream",))
    def runner(use_upstream: bool, a_in, w0_in, w1_in, wo_in):
      def chunk(a, b0, b1, bo, ret_rhs):
        res0 = ops.gmm(a, b0, gs, tiling=tiling, return_lhs=True, return_rhs=ret_rhs, **common)
        h0, a1, w0_q = res0 if ret_rhs else (*res0, b0)
        res1 = ops.gmm(a1, b1, gs, tiling=tiling, return_rhs=ret_rhs, **common)
        h1, w1_q = res1 if ret_rhs else (res1, b1)
        act = (jax.nn.silu(h0.astype(jnp.float32)) * h1.astype(jnp.float32)).astype(jnp.bfloat16)
        res2 = ops.gmm(act, bo, gs, tiling=tiling, return_rhs=ret_rhs, **common)
        out, wo_q = res2 if ret_rhs else (res2, bo)
        return out, (w0_q, w1_q, wo_q)

      def fwd(a, b0, b1, bo):
        out_a, (b0_q, b1_q, bo_q) = chunk(a, b0, b1, bo, True)
        return out_a, chunk(a, b0_q, b1_q, bo_q, False)[0]

      with _route_ctx(use_upstream, "tokamax_gmm_v2"):
        outs, vjp = jax.vjp(fwd, a_in, w0_in, w1_in, wo_in)
        return outs, vjp(tuple(douts))

    comp_new, comp_fork = _assert_distinct_hlo(runner, x_in, w0, w1, wo)
    outs_new, grads_new = comp_new(x_in, w0, w1, wo)
    outs_fork, grads_fork = comp_fork(x_in, w0, w1, wo)
    for o_n, o_f in zip(outs_new, outs_fork):
      np.testing.assert_array_equal(o_n.astype(jnp.float32), o_f.astype(jnp.float32))
    if use_qwix:
      dx_n = grads_new[0].qvalue.astype(jnp.float32) * grads_new[0].scale
      dx_f = grads_fork[0].qvalue.astype(jnp.float32) * grads_fork[0].scale
      np.testing.assert_allclose(dx_n, dx_f, rtol=1e-2, atol=1e-2)
      for g_n, g_f in zip(grads_new[1:], grads_fork[1:]):
        np.testing.assert_allclose(g_n.astype(jnp.float32), g_f.astype(jnp.float32), rtol=1e-2, atol=1e-2)
    else:
      for g_n, g_f in zip(grads_new, grads_fork):
        np.testing.assert_array_equal(g_n.astype(jnp.float32), g_f.astype(jnp.float32))

  def test_ops_gmm_2d_ep_shard_map_parity(self):
    devs = jax.devices()
    mesh = jax.sharding.Mesh(np.array(devs), ("ep",))
    local_g, m, d, f = 2, 1024, 1024, 512
    global_g = len(devs) * local_g
    per_group = m // global_g
    gs = jnp.full((global_g,), per_group, jnp.int32)
    k0, k1, k2 = jax.random.split(jax.random.key(101), 3)
    x = _rand(k0, (len(devs), m, d), jnp.bfloat16)
    w = _rand(k1, (global_g, d, f), jnp.bfloat16, 0.05)
    dout = _rand(k2, (len(devs), m, f), jnp.bfloat16, 1e-2)
    tiling = (512, 1024, 512) * 3
    x_spec = jax.sharding.PartitionSpec("ep", None, None)
    w_spec = jax.sharding.PartitionSpec("ep", None, None)
    dout_spec = jax.sharding.PartitionSpec("ep", None, None)

    @functools.partial(jax.jit, static_argnames=("use_upstream",))
    def runner(use_upstream: bool, x_arr, w_arr, dout_arr):
      def step(a, b, c):
        goff = jnp.atleast_1d(jax.lax.axis_index("ep") * local_g).astype(jnp.int32)

        def fwd(a_in, b_in):
          return ops.gmm(
              a_in[0],
              b_in,
              gs,
              jnp.bfloat16,
              tiling,
              group_offset=goff,
              use_tokamax_backend=True,
              use_gmm_v2=True,
          )

        y, vjp = jax.vjp(fwd, a, b)
        da, db = vjp(c[0])
        return y[None], da, db

      shmap = jax.shard_map(
          step,
          mesh=mesh,
          in_specs=(x_spec, w_spec, dout_spec),
          out_specs=(x_spec, x_spec, w_spec),
          check_vma=False,
      )
      with _route_ctx(use_upstream, "tokamax_gmm_v2"):
        return shmap(x_arr, w_arr, dout_arr)

    comp_new, comp_fork = _assert_distinct_hlo(runner, x, w, dout)
    out_new, dx_new, dw_new = comp_new(x, w, dout)
    out_fork, dx_fork, dw_fork = comp_fork(x, w, dout)
    np.testing.assert_array_equal(out_new, out_fork)
    np.testing.assert_array_equal(dx_new, dx_fork)
    np.testing.assert_array_equal(dw_new, dw_fork)

  @parameterized.parameters("bf16_2d", "fp8_2d", "bf16_3d_out")
  def test_heuristic_tiling_parity_vs_forked(self, mode: str):
    m, k, n, g = 2048, 2048, 1024, 4
    gs = jnp.array([300, 0, 517, 700], jnp.int32)
    k0, k1, k2 = jax.random.split(jax.random.key(111), 3)
    x = _rand(k0, (m, k), jnp.bfloat16)
    w = _rand(k1, (g, k, n), jnp.bfloat16, 0.05)
    dout_raw = _rand(k2, (m, n), jnp.bfloat16, 1e-2)
    out_is_3d = mode == "bf16_3d_out"
    use_qwix = mode == "fp8_2d"
    x_in = _to3d(x) if out_is_3d else x
    dout = _to3d(dout_raw) if out_is_3d else dout_raw
    rule = None
    if use_qwix:
      rule = qwix.QtRule(
          weight_qtype=jnp.float8_e4m3fn,
          act_qtype=jnp.float8_e4m3fn,
          bwd_qtype=jnp.float8_e4m3fn,
          weight_calibration_method="fixed,-224,224",
          act_calibration_method="fixed,-224,224",
          bwd_calibration_method="fixed,0.00125",
          disable_channelwise_axes=True,
      )
      xq = _q_fp8(x, [])
      x_in = qpl.QArray(qvalue=xq.qvalue, scale=xq.scale, zero_point=None, qtype=xq.qtype)

    @functools.partial(jax.jit, static_argnames=("use_upstream",))
    def runner(use_upstream: bool, a, b, c):
      def fwd(a_in, b_in):
        return ops.gmm(
            a_in,
            b_in,
            gs,
            preferred_element_type=jnp.bfloat16,
            use_qwix_quantization=use_qwix,
            qwix_rule=rule,
            use_tokamax_backend=True,
            use_gmm_v2=True,
            use_gmm_v2_heuristic_tiling=True,
            out_is_3d=out_is_3d,
        )

      with _route_ctx(use_upstream, "tokamax_gmm_v2"):
        y, vjp = jax.vjp(fwd, a, b)
        return y, vjp(c)

    comp_new, comp_fork = _assert_distinct_hlo(runner, x_in, w, dout)
    out_new, (dx_new, dw_new) = comp_new(x_in, w, dout)
    out_fork, (dx_fork, dw_fork) = comp_fork(x_in, w, dout)
    if use_qwix:
      np.testing.assert_allclose(
          out_new.astype(jnp.float32),
          out_fork.astype(jnp.float32),
          rtol=2e-2,
          atol=2e-2 * float(np.max(np.abs(out_fork))),
      )
      dx_n = dx_new.qvalue.astype(jnp.float32) * dx_new.scale
      dx_f = dx_fork.qvalue.astype(jnp.float32) * dx_fork.scale
      np.testing.assert_allclose(dx_n, dx_f, rtol=1e-2, atol=1e-2)
      np.testing.assert_allclose(dw_new.astype(jnp.float32), dw_fork.astype(jnp.float32), rtol=1e-2, atol=1e-2)
    else:
      np.testing.assert_array_equal(out_new, out_fork)
      np.testing.assert_array_equal(dx_new, dx_fork)
      np.testing.assert_array_equal(dw_new, dw_fork)

  def test_make_gmm_v2_tile_sizes_fork_fallback_executes_on_tpu(self):
    """Executes call_gmm_v2/call_tgmm_v2 with make_gmm_v2_tile_sizes on fork fallback & default tgmm args on TPU."""
    k0, k1 = jax.random.split(jax.random.key(91), 2)
    lhs = _rand(k0, (256, 256), jnp.bfloat16)
    rhs = _rand(k1, (2, 256, 256), jnp.bfloat16, 0.05)
    gs = jnp.array([128, 128], jnp.int32)
    ps = jnp.ones((256, 256), jnp.bfloat16) * 0.25
    ts = ops.make_gmm_v2_tile_sizes(128, 128, 128)

    @jax.jit
    def run_tail(a, b):
      return ops.call_gmm_v2(
          lhs=a, rhs=b, group_sizes=gs, tile_info=ts, preferred_element_type=jnp.bfloat16, tail_chunks=True
      )

    @jax.jit
    def run_fwd_ps(a, b, p):
      return ops.call_gmm_v2(
          lhs=a, rhs=b, group_sizes=gs, partial_sum=p, tile_info=ts, preferred_element_type=jnp.bfloat16, in_fwd=True
      )

    @jax.jit
    def run_tgmm_default(a, out_g):
      return ops.call_tgmm_v2(lhs=a, rhs=out_g, group_sizes=gs, num_actual_groups=2, preferred_element_type=jnp.bfloat16)

    @jax.jit
    def run_tgmm_fork_tiles(a, out_g):
      with mock.patch.object(ops, "gmm_fuser", None):
        return ops.call_tgmm_v2(
            lhs=a, rhs=out_g, group_sizes=gs, num_actual_groups=2, preferred_element_type=jnp.bfloat16, tile_info=ts
        )

    out_tail = run_tail(lhs, rhs)
    out_ps = run_fwd_ps(lhs, rhs, ps)
    out_tgmm_def = run_tgmm_default(lhs, out_tail)
    out_tgmm_fork = run_tgmm_fork_tiles(lhs, out_tail)

    np.testing.assert_allclose(
        np.asarray(out_ps, jnp.float32), np.asarray(out_tail, jnp.float32) + 0.25, rtol=1e-2, atol=1e-2
    )
    np.testing.assert_allclose(
        np.asarray(out_tgmm_def, jnp.float32), np.asarray(out_tgmm_fork, jnp.float32), rtol=1e-2, atol=1e-2
    )


if __name__ == "__main__":
  absltest.main()
