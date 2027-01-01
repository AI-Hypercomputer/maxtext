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

"""Unit tests for the helpers in maxtext.layers.fsdp_prefetch.

Pipeline-level gradient parity against the regular scanned layer stack is tested in
nnx_decoders_test.py (TestNNXDecoderPrefetchGradParity).
"""

import collections
import importlib.metadata
import re
import types
import unittest
from unittest import mock

from absl.testing import absltest
import jax
from jax import ad_checkpoint
import jax.numpy as jnp
from flax import nnx
from jax.sharding import AbstractDevice, AbstractMesh, AxisType, Mesh, NamedSharding, PartitionSpec
import numpy as np
import pytest

from maxtext.common.common_types import ShardMode
from maxtext.layers import attention_mla
from maxtext.layers import fsdp_prefetch
from maxtext.layers import fsdp_prefetch_common
from maxtext.layers import fsdp_prefetch_inhomogeneous
from maxtext.layers import fsdp_prefetch_overlap_transform
from maxtext.utils import sharding


def _abstract_mesh(shape, names):
  return AbstractMesh(shape, names, axis_types=(AxisType.Explicit,) * len(names))


def _tpu_abstract_mesh(shape, names, device_kind="TPU7x"):
  return AbstractMesh(
      shape,
      names,
      axis_types=(AxisType.Explicit,) * len(names),
      abstract_device=AbstractDevice(device_kind, 2, "tpu"),
  )


class FsdpPrefetchHelpersTest(unittest.TestCase):
  """Tests for the layer-slicing, stacking, and sharding helpers."""

  def test_slice_and_expand0(self):
    tree = {"w": jnp.arange(12.0).reshape(3, 4)}
    layer = fsdp_prefetch._slice_at(tree, 1)  # pylint: disable=protected-access
    np.testing.assert_array_equal(layer["w"], np.arange(4.0, 8.0))
    sub = fsdp_prefetch._slice_range(tree, 1, 3)  # pylint: disable=protected-access
    np.testing.assert_array_equal(sub["w"], np.arange(4.0, 12.0).reshape(2, 4))
    self.assertEqual(fsdp_prefetch._expand0(layer)["w"].shape, (1, 4))  # pylint: disable=protected-access

  def test_is_tpu_mesh(self):
    self.assertTrue(fsdp_prefetch.is_tpu_mesh(_tpu_abstract_mesh((4, 2), ("fsdp", "tensor"))))
    tpu_dev = types.SimpleNamespace(platform="tpu", device_kind="TPU7x")
    gpu_dev = types.SimpleNamespace(platform="gpu", device_kind="NVIDIA B200")
    self.assertTrue(fsdp_prefetch.is_tpu_mesh(types.SimpleNamespace(devices=np.array([tpu_dev], dtype=object))))
    self.assertFalse(fsdp_prefetch.is_tpu_mesh(types.SimpleNamespace(devices=np.array([gpu_dev], dtype=object))))
    gpu_mesh = AbstractMesh(
        (4, 2),
        ("fsdp", "tensor"),
        axis_types=(AxisType.Explicit,) * 2,
        abstract_device=AbstractDevice("NVIDIA B200", 1, "gpu"),
    )
    self.assertFalse(fsdp_prefetch.is_tpu_mesh(gpu_mesh))
    cpu_mesh = Mesh(np.array(jax.devices()[:1]).reshape(1, 1), ("fsdp", "tensor"))
    self.assertEqual(fsdp_prefetch.is_tpu_mesh(cpu_mesh), jax.devices()[0].platform == "tpu")
    self.assertFalse(fsdp_prefetch.is_tpu_mesh(_abstract_mesh((4, 2), ("fsdp", "tensor"))))
    self.assertFalse(fsdp_prefetch.is_tpu_mesh(types.SimpleNamespace(devices=np.array([], dtype=object))))
    self.assertFalse(fsdp_prefetch.is_tpu_mesh(None))

  def test_needs_minor_dim_layout_pin(self):
    mesh = _tpu_abstract_mesh((4, 2, 2), ("fsdp", "expert", "tensor"))
    w_3d = jnp.ones((2, 4, 8, 16))  # [layers, E, F, D] -> 3D per layer
    w_2d = jnp.ones((2, 32, 16))  # [layers, E*F, D] -> 2D per layer
    # 3D weight FSDP-sharded on minor-most dim (dim 2) needs layout pinning on TPU.
    self.assertTrue(
        fsdp_prefetch._needs_minor_dim_layout_pin(  # pylint: disable=protected-access
            w_3d, NamedSharding(mesh, PartitionSpec("expert", "tensor", "fsdp")), mesh
        )
    )
    # Non-TPU and device-less abstract meshes never emit the TPU minor-dim layout pin.
    for non_tpu in (
        AbstractMesh(
            (4, 2, 2),
            ("fsdp", "expert", "tensor"),
            axis_types=(AxisType.Explicit,) * 3,
            abstract_device=AbstractDevice("NVIDIA B200", 1, "gpu"),
        ),
        AbstractMesh(
            (4, 2, 2),
            ("fsdp", "expert", "tensor"),
            axis_types=(AxisType.Explicit,) * 3,
            abstract_device=AbstractDevice("cpu", 1, "cpu"),
        ),
        _abstract_mesh((4, 2, 2), ("fsdp", "expert", "tensor")),
    ):
      self.assertFalse(
          fsdp_prefetch._needs_minor_dim_layout_pin(  # pylint: disable=protected-access
              w_3d, NamedSharding(non_tpu, PartitionSpec("expert", "tensor", "fsdp")), non_tpu
          )
      )
    # 3D weight FSDP-sharded on a non-minor dim (dim 1) does not need layout pinning.
    self.assertFalse(
        fsdp_prefetch._needs_minor_dim_layout_pin(  # pylint: disable=protected-access
            w_3d, NamedSharding(mesh, PartitionSpec("expert", "fsdp", "tensor")), mesh
        )
    )
    # 2D flat weight FSDP-sharded on dim 0 or dim 1 does not need layout pinning.
    self.assertFalse(
        fsdp_prefetch._needs_minor_dim_layout_pin(  # pylint: disable=protected-access
            w_2d, NamedSharding(mesh, PartitionSpec(("expert", "fsdp"), "tensor")), mesh
        )
    )
    self.assertFalse(
        fsdp_prefetch._needs_minor_dim_layout_pin(  # pylint: disable=protected-access
            w_2d, NamedSharding(mesh, PartitionSpec("tensor", "fsdp")), mesh
        )
    )

  def test_explicit_all_gather_without_fsdp_sharding_returns_none(self):
    mesh = Mesh(np.array(jax.devices()[:1]).reshape(1, 1), ("fsdp", "tensor"))
    w = jnp.ones((4, 8))
    # A size-1 FSDP axis needs no gather; the caller then falls back to resharding.
    out = fsdp_prefetch._explicit_fsdp_all_gather(  # pylint: disable=protected-access
        w, mesh, PartitionSpec("fsdp", "tensor"), PartitionSpec(None, "tensor")
    )
    self.assertIsNone(out)

  def test_mesh_uses_fsdp(self):
    self.assertTrue(fsdp_prefetch.mesh_uses_fsdp(_abstract_mesh((4, 2), ("fsdp", "tensor"))))
    self.assertTrue(fsdp_prefetch.mesh_uses_fsdp(_abstract_mesh((1, 2), ("fsdp", "fsdp_transpose"))))
    self.assertFalse(fsdp_prefetch.mesh_uses_fsdp(_abstract_mesh((1, 8), ("fsdp", "tensor"))))
    self.assertFalse(fsdp_prefetch.mesh_uses_fsdp(_abstract_mesh((8,), ("data",))))

  def test_mesh_uses_fsdp_with_context_parallelism(self):
    # Context parallelism co-shards weights with FSDP, so an FSDP x context mesh is prefetched.
    self.assertTrue(fsdp_prefetch.mesh_uses_fsdp(_abstract_mesh((2, 2), ("fsdp", "context"))))
    # Without an FSDP axis of size > 1 there is nothing to prefetch: a pure context-parallel mesh keeps
    # the regular scan, where XLA gathers the weights sharded over `context` inside each layer.
    self.assertFalse(fsdp_prefetch.mesh_uses_fsdp(_abstract_mesh((1, 4), ("fsdp", "context"))))

  def test_per_layer_sharding_drops_layer_axis(self):
    # Multi-device abstract mesh (matches the mesh_uses_fsdp=True regime; independent of size-one axis removal).
    abstract_mesh = _abstract_mesh((4, 2), ("fsdp", "tensor"))
    abstract_stacked = jax.ShapeDtypeStruct(
        (2, 4, 8), jnp.float32, sharding=NamedSharding(abstract_mesh, PartitionSpec(None, "fsdp", "tensor"))
    )
    abstract_sharding = fsdp_prefetch._per_layer_sharding(abstract_stacked, abstract_mesh)  # pylint: disable=protected-access
    self.assertEqual(tuple(abstract_sharding.spec), ("fsdp", "tensor"))

    # Concrete 1-device (1, 1) mesh with explicit axes requires keeping size-1 axes in jax.typeof.
    if hasattr(jax.config, "jax_remove_size_one_mesh_axis_from_type"):
      previous_flag = jax.config.jax_remove_size_one_mesh_axis_from_type
      jax.config.update("jax_remove_size_one_mesh_axis_from_type", False)
      self.addCleanup(jax.config.update, "jax_remove_size_one_mesh_axis_from_type", previous_flag)
    mesh = Mesh(np.array(jax.devices()[:1]).reshape(1, 1), ("fsdp", "tensor"), axis_types=(AxisType.Explicit,) * 2)
    stacked = jax.device_put(jnp.ones((2, 4, 8)), NamedSharding(mesh, PartitionSpec(None, "fsdp", "tensor")))
    layer_sharding = fsdp_prefetch._per_layer_sharding(stacked, mesh)  # pylint: disable=protected-access
    self.assertEqual(tuple(layer_sharding.spec), ("fsdp", "tensor"))

    # Non-zero `axis` drops the requested scan axis (falling back to axis 0 when ndim <= axis).
    mesh_3d = _abstract_mesh((4, 2), ("fsdp", "expert"))
    w_axis1 = jax.ShapeDtypeStruct(
        (4, 2, 8, 16), jnp.float32, sharding=NamedSharding(mesh_3d, PartitionSpec("expert", None, "fsdp", None))
    )
    s_axis1 = fsdp_prefetch._per_layer_sharding(w_axis1, mesh_3d, axis=1)  # pylint: disable=protected-access
    self.assertEqual(tuple(s_axis1.spec), ("expert", "fsdp", None))
    w_short_spec = jax.ShapeDtypeStruct(
        (4, 2, 8, 16), jnp.float32, sharding=NamedSharding(mesh_3d, PartitionSpec("expert"))
    )
    s_short = fsdp_prefetch._per_layer_sharding(w_short_spec, mesh_3d, axis=1)  # pylint: disable=protected-access
    self.assertEqual(tuple(s_short.spec), ("expert", None, None))
    w_1d = jax.ShapeDtypeStruct((2,), jnp.float32, sharding=NamedSharding(mesh_3d, PartitionSpec(None)))
    s_1d = fsdp_prefetch._per_layer_sharding(w_1d, mesh_3d, axis=1)  # pylint: disable=protected-access
    self.assertEqual(tuple(s_1d.spec), ())
    w_neg = jax.ShapeDtypeStruct(
        (4, 8, 2), jnp.float32, sharding=NamedSharding(mesh_3d, PartitionSpec("fsdp", "expert", None))
    )
    s_neg = fsdp_prefetch._per_layer_sharding(w_neg, mesh_3d, axis=-1)  # pylint: disable=protected-access
    self.assertEqual(tuple(s_neg.spec), ("fsdp", "expert"))

  def test_remove_fsdp_from_sharding(self):
    mesh = _abstract_mesh((4, 2, 2), ("fsdp", "expert", "tensor"))
    tree = {
        "co_sharded": NamedSharding(mesh, PartitionSpec(("fsdp", "expert"), "tensor")),
        "routed": NamedSharding(mesh, PartitionSpec("expert", "fsdp", None)),
        "compound": NamedSharding(mesh, PartitionSpec(("expert", "fsdp"), None)),
    }
    stripped = sharding.remove_fsdp_from_sharding(tree)
    self.assertEqual(tuple(stripped["co_sharded"].spec), (None, "tensor"))
    self.assertEqual(tuple(stripped["routed"].spec), ("expert", None, None))
    self.assertEqual(tuple(stripped["compound"].spec), ("expert", None))

  def test_sc_rs_padded_minor_size(self):
    # 18432 = 144 * 128 (144 = 9 * 16, odd_part(144 // 3) = 3) is already valid.
    self.assertEqual(fsdp_prefetch._sc_rs_padded_minor_size(18432), 18432)  # pylint: disable=protected-access
    # DeepSeek-V3 vocab 129280 = 1010 * 128 pads up to 147456 = 1152 * 128 (1152 = 9 * 128).
    self.assertEqual(fsdp_prefetch._sc_rs_padded_minor_size(129280), 147456)  # pylint: disable=protected-access
    # Power-of-two 32768 = 256 * 128 pads up to 36864 = 288 * 128 (288 = 9 * 32).
    self.assertEqual(fsdp_prefetch._sc_rs_padded_minor_size(32768), 36864)  # pylint: disable=protected-access


class FsdpPrefetchSparseCoreTest(unittest.TestCase):
  """Tests for automatic SparseCore pinning and post-scheduler overlap transform registration."""

  def test_on_sparse_core_is_identity_when_disabled_or_for_vectors(self):
    fn = lambda x: x  # pylint: disable=unnecessary-lambda-assignment
    self.assertIs(fsdp_prefetch._on_sparse_core(fn, -1), fn)  # pylint: disable=protected-access
    self.assertIs(fsdp_prefetch._on_sparse_core(fn, None), fn)  # pylint: disable=protected-access
    # Vectors and narrow minor dims stay with XLA.
    self.assertIs(fsdp_prefetch._on_sparse_core(fn, 1, jnp.ones((256,))), fn)  # pylint: disable=protected-access
    self.assertIs(fsdp_prefetch._on_sparse_core(fn, 1, jnp.ones((256, 64))), fn)  # pylint: disable=protected-access
    self.assertIsNot(fsdp_prefetch._on_sparse_core(fn, 1, jnp.ones((8, 256))), fn)  # pylint: disable=protected-access

  def test_default_sparse_core_id_pins_sc1_on_tpu7x_only(self):
    def fake_mesh(device_kind, platform="tpu"):
      dev = types.SimpleNamespace(device_kind=device_kind, platform=platform)
      return types.SimpleNamespace(devices=np.array([dev], dtype=object))

    self.assertEqual(fsdp_prefetch._default_sparse_core_id(fake_mesh("TPU7x")), 1)  # pylint: disable=protected-access
    self.assertIsNone(fsdp_prefetch._default_sparse_core_id(fake_mesh("TPU v6 lite")))  # pylint: disable=protected-access
    self.assertIsNone(fsdp_prefetch._default_sparse_core_id(fake_mesh("cpu")))  # pylint: disable=protected-access
    self.assertIsNone(
        fsdp_prefetch._default_sparse_core_id(fake_mesh("TPU7x", platform="gpu"))  # pylint: disable=protected-access
    )
    self.assertIsNone(
        fsdp_prefetch._default_sparse_core_id(fake_mesh("GPU v7", platform="gpu"))  # pylint: disable=protected-access
    )
    self.assertIsNone(
        fsdp_prefetch._default_sparse_core_id(fake_mesh("cpu-7x", platform="cpu"))  # pylint: disable=protected-access
    )

  def test_pinned_all_gather_and_dim1_reduce_scatter_lower_to_sparse_core_region(self):
    mesh = _abstract_mesh((4, 2), ("fsdp", "tensor"))
    w = jax.ShapeDtypeStruct((16, 512), jnp.float32, sharding=NamedSharding(mesh, PartitionSpec("fsdp", "tensor")))

    def gather(x, core_id):
      return fsdp_prefetch._explicit_fsdp_all_gather(  # pylint: disable=protected-access
          x, mesh, PartitionSpec("fsdp", "tensor"), PartitionSpec(None, "tensor"), reduced=True, sparse_core_id=core_id
      )

    g = jax.ShapeDtypeStruct(
        (256, 512),
        jnp.float32,
        sharding=NamedSharding(mesh, PartitionSpec(None, None, unreduced=frozenset({"fsdp"}))),
    )

    def scatter_dim1(x, core_id):
      return fsdp_prefetch._explicit_fsdp_reduce_scatter(  # pylint: disable=protected-access
          x, mesh, PartitionSpec(None, "fsdp"), PartitionSpec(None, None), sparse_core_id=core_id
      )

    with jax.sharding.use_abstract_mesh(mesh):
      pinned = jax.jit(lambda x: gather(x, 1)).trace(w).lower(lowering_platforms=("tpu",)).as_text()
      unpinned = jax.jit(lambda x: gather(x, None)).trace(w).lower(lowering_platforms=("tpu",)).as_text()
      rs_pinned = jax.jit(lambda x: scatter_dim1(x, 1)).trace(g).lower(lowering_platforms=("tpu",)).as_text()
    # Both collectives run in a SparseCore offload region pinned to SparseCore 1, and the dim-1 2D
    # reduce-scatter moves the scatter dimension to axis 0 inside the region.
    self.assertIn('_xla_compute_type = "sparseoffload"', pinned)
    self.assertRegex(pinned, r"core_ids.{0,8}\[1\]")
    self.assertNotIn("sparseoffload", unpinned)
    self.assertIn('_xla_compute_type = "sparseoffload"', rs_pinned)
    self.assertRegex(rs_pinned, r"core_ids.{0,8}\[1\]")
    self.assertIn("dimension = 0", rs_pinned)

  def test_pinned_3d_non_major_reduce_scatter_moves_scatter_dim_to_axis0(self):
    mesh = _abstract_mesh((4, 2), ("fsdp", "expert"))
    # MLA `self_attention.out.kernel` shape [heads, v_head_dim, emb] sharded on dim=2 over ('fsdp', 'expert').
    g_dim2 = jax.ShapeDtypeStruct(
        (8, 128, 512),
        jnp.float32,
        sharding=NamedSharding(mesh, PartitionSpec(None, None, None, unreduced=frozenset({"fsdp", "expert"}))),
    )
    # 3D routed expert weight shape [experts, emb, mlp] sharded on dim=1 over 'fsdp'.
    g_dim1 = jax.ShapeDtypeStruct(
        (8, 256, 256),
        jnp.float32,
        sharding=NamedSharding(mesh, PartitionSpec("expert", None, None, unreduced=frozenset({"fsdp"}))),
    )

    def scatter_dim2(x):
      return fsdp_prefetch._explicit_fsdp_reduce_scatter(  # pylint: disable=protected-access
          x, mesh, PartitionSpec(None, None, ("fsdp", "expert")), PartitionSpec(None, None, None), sparse_core_id=1
      )

    def scatter_dim1(x):
      return fsdp_prefetch._explicit_fsdp_reduce_scatter(  # pylint: disable=protected-access
          x, mesh, PartitionSpec("expert", "fsdp", None), PartitionSpec("expert", None, None), sparse_core_id=1
      )

    with jax.sharding.use_abstract_mesh(mesh):
      hlo_dim2 = jax.jit(scatter_dim2).trace(g_dim2).lower(lowering_platforms=("tpu",)).as_text()
      hlo_dim1 = jax.jit(scatter_dim1).trace(g_dim1).lower(lowering_platforms=("tpu",)).as_text()

    for hlo in (hlo_dim2, hlo_dim1):
      self.assertIn('_xla_compute_type = "sparseoffload"', hlo)
      self.assertRegex(hlo, r"core_ids.{0,8}\[1\]")
      self.assertIn("dimension = 0", hlo)
      self.assertNotIn("dimension = 1", hlo)
      self.assertNotIn("dimension = 2", hlo)

  def test_pinned_minor_dim_and_narrow_collectives_stay_on_sparse_core(self):
    mesh = _abstract_mesh((2, 64), ("data", "fsdp"))

    def gather(x, spec, out_spec, reduced=True):
      return fsdp_prefetch._explicit_fsdp_all_gather(  # pylint: disable=protected-access
          x, mesh, spec, out_spec, reduced=reduced, sparse_core_id=1
      )

    def scatter(x, spec, out_spec):
      return fsdp_prefetch._explicit_fsdp_reduce_scatter(  # pylint: disable=protected-access
          x, mesh, spec, out_spec, sparse_core_id=1
      )

    # 3D weight FSDP-sharded on minor dim (local shard [128, 128, 112], shape[-1] < 128).
    w_3d = jax.ShapeDtypeStruct(
        (128, 128, 7168), jnp.bfloat16, sharding=NamedSharding(mesh, PartitionSpec(None, None, "fsdp"))
    )
    # 2D weight FSDP-sharded on minor dim (local shard [2048, 112], shape[-1] < 128).
    w_2d = jax.ShapeDtypeStruct((2048, 7168), jnp.bfloat16, sharding=NamedSharding(mesh, PartitionSpec(None, "fsdp")))
    # Narrow 2D weight with both local dims < 128 (local shard [112, 32], e.g. MoE router gate).
    w_narrow = jax.ShapeDtypeStruct((7168, 32), jnp.bfloat16, sharding=NamedSharding(mesh, PartitionSpec("fsdp", None)))

    g_3d = jax.ShapeDtypeStruct(
        (128, 128, 7168),
        jnp.bfloat16,
        sharding=NamedSharding(mesh, PartitionSpec(None, None, None, unreduced=frozenset({"data", "fsdp"}))),
    )
    g_narrow = jax.ShapeDtypeStruct(
        (7168, 32),
        jnp.bfloat16,
        sharding=NamedSharding(mesh, PartitionSpec(None, None, unreduced=frozenset({"data", "fsdp"}))),
    )

    with jax.sharding.use_abstract_mesh(mesh):
      for w, spec, out_spec, expected_shape in [
          (w_3d, PartitionSpec(None, None, "fsdp"), PartitionSpec(None, None, None), (128, 128, 7168)),
          (w_2d, PartitionSpec(None, "fsdp"), PartitionSpec(None, None), (2048, 7168)),
          (w_narrow, PartitionSpec("fsdp", None), PartitionSpec(None, None), (7168, 32)),
      ]:
        out = jax.eval_shape(lambda x, s=spec, o=out_spec: gather(x, s, o, reduced=True), w)
        self.assertEqual(out.shape, expected_shape)
        self.assertEqual(frozenset(out.sharding.spec.reduced), frozenset({"data", "fsdp"}))
        hlo = (
            jax.jit(lambda x, s=spec, o=out_spec: gather(x, s, o, reduced=True))
            .trace(w)
            .lower(lowering_platforms=("tpu",))
            .as_text()
        )
        self.assertIn('_xla_compute_type = "sparseoffload"', hlo)
        self.assertRegex(hlo, r"core_ids.{0,8}\[1\]")
        self.assertIn("all_gather_dim = 0", hlo)

      # Non-reduced (auto mode) path also keeps narrow minor-dim gathers on SC1.
      hlo_auto = (
          jax.jit(lambda x: gather(x, PartitionSpec("fsdp", None), PartitionSpec(None, None), reduced=False))
          .trace(w_narrow)
          .lower(lowering_platforms=("tpu",))
          .as_text()
      )
      self.assertIn('_xla_compute_type = "sparseoffload"', hlo_auto)
      self.assertRegex(hlo_auto, r"core_ids.{0,8}\[1\]")
      self.assertIn("all_gather_dim = 0", hlo_auto)

      # 3D dim-2 and narrow 2D reduce-scatters both stay on SC1 with scatter_dimension = 0.
      for g, spec, out_spec, expected_shape in [
          (g_3d, PartitionSpec(None, None, "fsdp"), PartitionSpec(None, None, None), (128, 128, 7168)),
          (g_narrow, PartitionSpec("fsdp", None), PartitionSpec(None, None), (7168, 32)),
      ]:
        out = jax.eval_shape(lambda x, s=spec, o=out_spec: scatter(x, s, o), g)
        self.assertEqual(out.shape, expected_shape)
        self.assertEqual(tuple(out.sharding.spec), tuple(spec))
        hlo = (
            jax.jit(lambda x, s=spec, o=out_spec: scatter(x, s, o)).trace(g).lower(lowering_platforms=("tpu",)).as_text()
        )
        self.assertIn('_xla_compute_type = "sparseoffload"', hlo)
        self.assertRegex(hlo, r"core_ids.{0,8}\[1\]")
        self.assertIn("dimension = 0", hlo)

  def test_pinned_2d_unaligned_sublane_reduce_scatter_reshapes_to_3d_or_falls_back(self):
    mesh = _abstract_mesh((64, 8), ("fsdp", "context"))
    unreduced = frozenset({"fsdp", "context"})

    def lower_rs(shape, spec, active_mesh=mesh, gathered_spec=PartitionSpec(None, None)):
      g = jax.ShapeDtypeStruct(
          shape, jnp.bfloat16, sharding=NamedSharding(active_mesh, PartitionSpec(*gathered_spec, unreduced=unreduced))
      )

      def fn(x):
        return fsdp_prefetch._explicit_fsdp_reduce_scatter(  # pylint: disable=protected-access
            x, active_mesh, spec, gathered_spec, sparse_core_id=1
        )

      out = jax.eval_shape(fn, g)
      self.assertEqual(out.shape, shape)
      self.assertEqual(tuple(out.sharding.spec), tuple(spec))
      return jax.jit(fn).trace(g).lower(lowering_platforms=("tpu",)).as_text()

    with jax.sharding.use_abstract_mesh(mesh):
      # Per-core scattered dim 6144 / 512 = 12 (12 % 8 != 0): reshapes [6144, M] -> [6144, 8, M // 8] on SC1.
      hlo_dim0 = lower_rs((6144, 2048), PartitionSpec(("fsdp", "context"), None))
      hlo_dim1 = lower_rs((2048, 6144), PartitionSpec(None, ("fsdp", "context")))
      # Narrow minor dim after reshape (576 / 8 = 72 < 128) pads minor dim up to 128 on SC1.
      hlo_narrow = lower_rs((6144, 576), PartitionSpec(("fsdp", "context"), None))
      # Minor dim zero or not divisible by 8 falls back to unpinned psum_scatter (no sparseoffload).
      hlo_fallback_dim0 = lower_rs((6144, 580), PartitionSpec(("fsdp", "context"), None))
      hlo_fallback_dim1 = lower_rs((580, 6144), PartitionSpec(None, ("fsdp", "context")))
      hlo_fallback_zero = lower_rs((6144, 0), PartitionSpec(("fsdp", "context"), None))
      # Negative control: 8-aligned scattered dim (8192 / 512 = 16) stays 2D on SC1.
      hlo_aligned = lower_rs((8192, 2048), PartitionSpec(("fsdp", "context"), None))

    # Pre-sharded non-FSDP axis: global 12288 / 512 = 24 (8-aligned), but shard-local 6144 / 512 = 12 (unaligned).
    ep_mesh = _abstract_mesh((2, 64, 8), ("expert", "fsdp", "context"))
    with jax.sharding.use_abstract_mesh(ep_mesh):
      hlo_presharded = lower_rs(
          (12288, 2048),
          PartitionSpec(("expert", "fsdp", "context"), None),
          active_mesh=ep_mesh,
          gathered_spec=PartitionSpec("expert", None),
      )

    for hlo, expected_in_type, expected_out_type in [
        (hlo_dim0, "tensor<6144x8x256xbf16>", "tensor<12x8x256xbf16>"),
        (hlo_dim1, "tensor<6144x8x256xbf16>", "tensor<12x8x256xbf16>"),
        (hlo_narrow, "tensor<6144x8x128xbf16>", "tensor<12x8x128xbf16>"),
        (hlo_presharded, "tensor<6144x8x256xbf16>", "tensor<12x8x256xbf16>"),
    ]:
      self.assertIn('_xla_compute_type = "sparseoffload"', hlo)
      self.assertRegex(hlo, r"core_ids.{0,8}\[1\]")
      self.assertIn("dimension = 0", hlo)
      self.assertIn(expected_in_type, hlo)
      self.assertIn(expected_out_type, hlo)

    self.assertNotIn("sparseoffload", hlo_fallback_dim0)
    self.assertIn("dimension = 0", hlo_fallback_dim0)
    self.assertNotIn("sparseoffload", hlo_fallback_dim1)
    self.assertIn("dimension = 1", hlo_fallback_dim1)
    self.assertNotIn("sparseoffload", hlo_fallback_zero)

    self.assertIn('_xla_compute_type = "sparseoffload"', hlo_aligned)
    self.assertRegex(hlo_aligned, r"core_ids.{0,8}\[1\]")
    self.assertIn("tensor<8192x2048xbf16>", hlo_aligned)
    self.assertIn("tensor<16x2048xbf16>", hlo_aligned)
    self.assertNotIn("tensor<8192x8x256xbf16>", hlo_aligned)

  def test_pinned_2d_unaligned_sublane_reduce_scatter_numerical_parity(self):
    devices = jax.devices()[:4]
    if len(devices) < 4:
      self.skipTest("Requires 4 devices")
    mesh = Mesh(np.array(devices), ("fsdp",), axis_types=(AxisType.Explicit,))
    rng = np.random.default_rng(0)

    def run_rs(partials, spec, core_id):
      sharded = jax.device_put(partials, NamedSharding(mesh, PartitionSpec("fsdp", None, None)))

      @jax.jit
      def fn(x):
        x_unreduced = jax.shard_map(
            lambda t: jax.lax.pcast(t[0], "fsdp", to="unreduced"),
            mesh=mesh,
            in_specs=PartitionSpec("fsdp", None, None),
            out_specs=PartitionSpec(None, None, unreduced=frozenset({"fsdp"})),
        )(x)
        return fsdp_prefetch._explicit_fsdp_reduce_scatter(  # pylint: disable=protected-access
            x_unreduced, mesh, spec, PartitionSpec(None, None), sparse_core_id=core_id
        )

      with jax.set_mesh(mesh):
        return np.asarray(fn(sharded))

    # 48 / 4 = 12 (12 % 8 != 0): exercise dim=0, dim=1, and narrow M // 8 < 128 padding paths.
    seen_shapes = []

    def _passthrough(fn, core_id, x=None):
      del core_id
      seen_shapes.append(x.shape)
      return fn

    with mock.patch.object(fsdp_prefetch, "_on_sparse_core", side_effect=_passthrough):
      for shape, spec in [
          ((48, 1024), PartitionSpec("fsdp", None)),
          ((1024, 48), PartitionSpec(None, "fsdp")),
          ((48, 576), PartitionSpec("fsdp", None)),
      ]:
        partials = rng.standard_normal((4, *shape)).astype(np.float32)
        ref_sum = partials.sum(axis=0)
        expected = run_rs(partials, spec, core_id=None)
        actual = run_rs(partials, spec, core_id=1)
        np.testing.assert_allclose(expected, ref_sum, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-6)
    self.assertEqual(seen_shapes, [(48, 8, 128)] * 3)

    # M % 8 != 0 fallback must bypass `_on_sparse_core` and execute cleanly without stubbing it out.
    with mock.patch.object(fsdp_prefetch, "_on_sparse_core", side_effect=AssertionError("should not pin to SC")):
      for shape, spec in [
          ((48, 36), PartitionSpec("fsdp", None)),
          ((36, 48), PartitionSpec(None, "fsdp")),
      ]:
        partials = rng.standard_normal((4, *shape)).astype(np.float32)
        ref_sum = partials.sum(axis=0)
        expected = run_rs(partials, spec, core_id=None)
        actual = run_rs(partials, spec, core_id=1)
        np.testing.assert_allclose(expected, ref_sum, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-6)

  def test_cross_slice_fsdp_axes_skip_sparse_core_pinning_and_two_stage_dcn_lowers_cleanly(self):
    # 1. `_dcn_mesh_axes` detects cross-slice axes from device `slice_index` and config parallelism.
    devs = np.array(
        [[types.SimpleNamespace(slice_index=s) for _ in range(4)] for s in range(2)],
        dtype=object,
    )
    fake_dcn_dp = types.SimpleNamespace(axis_names=("data", "fsdp"), devices=devs, shape={"data": 2, "fsdp": 4})
    self.assertEqual(fsdp_prefetch._dcn_mesh_axes(fake_dcn_dp), frozenset({"data"}))  # pylint: disable=protected-access
    fake_1slice = types.SimpleNamespace(
        axis_names=("data", "fsdp"),
        devices=np.array([[types.SimpleNamespace(slice_index=0) for _ in range(4)] for _ in range(2)], dtype=object),
        shape={"data": 2, "fsdp": 4},
    )
    self.assertEqual(fsdp_prefetch._dcn_mesh_axes(fake_1slice), frozenset())  # pylint: disable=protected-access
    cfg = types.SimpleNamespace(dcn_fsdp_parallelism=2)
    self.assertEqual(fsdp_prefetch._dcn_mesh_axes(fake_1slice, cfg), frozenset({"fsdp"}))  # pylint: disable=protected-access

    # 2. When `'fsdp'` spans slices (`dcn_axes={"fsdp"}`), SC1 `compute_on` is skipped for `'fsdp'`.
    mesh_fsdp_dcn = _abstract_mesh((128,), ("fsdp",))
    w = jax.ShapeDtypeStruct(
        (7168, 256), jnp.bfloat16, sharding=NamedSharding(mesh_fsdp_dcn, PartitionSpec("fsdp", None))
    )
    g = jax.ShapeDtypeStruct(
        (7168, 256),
        jnp.bfloat16,
        sharding=NamedSharding(mesh_fsdp_dcn, PartitionSpec(None, None, unreduced=frozenset({"fsdp"}))),
    )
    with jax.sharding.use_abstract_mesh(mesh_fsdp_dcn):
      hlo_ag_dcn = (
          jax.jit(
              lambda x: fsdp_prefetch._explicit_fsdp_all_gather(  # pylint: disable=protected-access
                  x,
                  mesh_fsdp_dcn,
                  PartitionSpec("fsdp", None),
                  PartitionSpec(None, None),
                  reduced=True,
                  sparse_core_id=1,
                  dcn_axes=frozenset({"fsdp"}),
              )
          )
          .trace(w)
          .lower(lowering_platforms=("tpu",))
          .as_text()
      )
      hlo_rs_dcn = (
          jax.jit(
              lambda x: fsdp_prefetch._explicit_fsdp_reduce_scatter(  # pylint: disable=protected-access
                  x,
                  mesh_fsdp_dcn,
                  PartitionSpec("fsdp", None),
                  PartitionSpec(None, None),
                  sparse_core_id=1,
                  dcn_axes=frozenset({"fsdp"}),
              )
          )
          .trace(g)
          .lower(lowering_platforms=("tpu",))
          .as_text()
      )
    self.assertNotIn("sparseoffload", hlo_ag_dcn)
    self.assertNotIn("sparseoffload", hlo_rs_dcn)

    # 3. 2-stage DCN reduction on `(data=2, expert=2, fsdp=64)` (`dcn_axes={"data"}`):
    #    Stage 1 reduces `fsdp` on SC1 and `expert` on ICI while preserving `unreduced={"data"}`,
    #    and Stage 2 emits a single `all_reduce` over `"data"` without `replicated_to_unreduced`.
    mesh_3d = _abstract_mesh((2, 2, 64), ("data", "expert", "fsdp"))
    g_3d_mesh = jax.ShapeDtypeStruct(
        (7168, 256),
        jnp.bfloat16,
        sharding=NamedSharding(mesh_3d, PartitionSpec(None, None, unreduced=frozenset({"data", "expert", "fsdp"}))),
    )
    with jax.sharding.use_abstract_mesh(mesh_3d):

      def stage1_fn(x):
        return fsdp_prefetch._explicit_fsdp_reduce_scatter(  # pylint: disable=protected-access
            x,
            mesh_3d,
            PartitionSpec("fsdp", None),
            PartitionSpec(None, None),
            sparse_core_id=1,
            dcn_axes=frozenset({"data"}),
            defer_dcn_all_reduce=True,
        )

      stage1_aval = jax.eval_shape(stage1_fn, g_3d_mesh)
      self.assertEqual(stage1_aval.shape, (7168, 256))
      self.assertEqual(tuple(stage1_aval.sharding.spec.partitions), ("fsdp", None))
      self.assertEqual(frozenset(stage1_aval.sharding.spec.unreduced), frozenset({"data"}))
      hlo_stage1 = jax.jit(stage1_fn).trace(g_3d_mesh).lower(lowering_platforms=("tpu",)).as_text()
      self.assertIn('_xla_compute_type = "sparseoffload"', hlo_stage1)
      self.assertRegex(hlo_stage1, r"core_ids.{0,8}\[1\]")
      self.assertNotIn("replicated_to_unreduced", hlo_stage1)

      def stage2_fn(x):
        return fsdp_prefetch._explicit_fsdp_dcn_all_reduce(  # pylint: disable=protected-access
            x, mesh_3d, PartitionSpec("fsdp", None)
        )

      stage2_aval = jax.eval_shape(stage2_fn, stage1_aval)
      self.assertEqual(tuple(stage2_aval.sharding.spec.partitions), ("fsdp", None))
      self.assertEqual(frozenset(stage2_aval.sharding.spec.unreduced), frozenset())
      hlo_stage2 = jax.jit(stage2_fn).trace(stage1_aval).lower(lowering_platforms=("tpu",)).as_text()
      self.assertEqual(hlo_stage2.count("all_reduce"), 1)
      self.assertNotIn("replicated_to_unreduced", hlo_stage2)

  def test_overlap_transform_registered_on_tpu_mesh_only(self):
    def fake_mesh(platform):
      dev = types.SimpleNamespace(platform=platform, device_kind="TPU7x" if platform == "tpu" else "cpu")
      return types.SimpleNamespace(devices=np.array([dev], dtype=object))

    with mock.patch.object(fsdp_prefetch_overlap_transform, "register_transform") as register:
      fsdp_prefetch._register_overlap_transform(fake_mesh("cpu"))  # pylint: disable=protected-access
      register.assert_not_called()
      fsdp_prefetch._register_overlap_transform(fake_mesh("tpu"))  # pylint: disable=protected-access
      register.assert_called_once_with(platforms="tpu")

  def test_reschedules_unrolled_two_layer_scan_body_starts_and_dones(self):
    # Models an unroll=2 backward scan while body with two layers on SparseCore 1 ("sparse_core:1"):
    #   Layer 1: RS(k+1) and AG(k-1) overlapped with Layer 1 compute (dot1_a -> dot1_b),
    #   Midpoint optimization_barrier separating Layer 1 from Layer 2,
    #   Layer 2: RS(k) and AG(k-2) overlapped with Layer 2 compute (dot2_a -> dot2_b).
    # In the raw schedule, starts are delayed after compute begins and dones sit right after starts.
    order = (
        "param",
        "dot1_a",
        "rs1_start",
        "rs1_done",
        "rs1_dus",
        "slice1",
        "ag1_start",
        "ag1_done",
        "dot1_b",
        "slice2",
        "mid_barrier",
        "gte_y2",
        "gte_p2",
        "dot2_a",
        "rs2_start",
        "rs2_done",
        "rs2_dus",
        "ag2_start",
        "ag2_done",
        "dot2_b",
        "root",
    )
    opcodes = {
        "param": "kParameter",
        "dot1_a": "kDot",
        "rs1_start": "kAsyncStart",
        "rs1_done": "kAsyncDone",
        "rs1_dus": "kDynamicUpdateSlice",
        "slice1": "kDynamicSlice",
        "ag1_start": "kAllGatherStart",
        "ag1_done": "kAllGatherDone",
        "dot1_b": "kDot",
        "slice2": "kDynamicSlice",
        "mid_barrier": "kOptimizationBarrier",
        "gte_y2": "kGetTupleElement",
        "gte_p2": "kGetTupleElement",
        "dot2_a": "kDot",
        "rs2_start": "kAsyncStart",
        "rs2_done": "kAsyncDone",
        "rs2_dus": "kDynamicUpdateSlice",
        "ag2_start": "kAllGatherStart",
        "ag2_done": "kAllGatherDone",
        "dot2_b": "kDot",
        "root": "kTuple",
    }
    operands = {
        "param": (),
        "dot1_a": ("param",),
        "rs1_start": ("param",),
        "rs1_done": ("rs1_start",),
        "rs1_dus": ("param", "rs1_done"),
        "slice1": ("param",),
        "ag1_start": ("slice1",),
        "ag1_done": ("ag1_start",),
        "dot1_b": ("dot1_a",),
        "slice2": ("param",),
        "mid_barrier": ("dot1_b", "slice2"),
        "gte_y2": ("mid_barrier",),
        "gte_p2": ("mid_barrier",),
        "dot2_a": ("gte_y2", "ag1_done"),
        "rs2_start": ("dot1_b",),
        "rs2_done": ("rs2_start",),
        "rs2_dus": ("rs1_dus", "rs2_done"),
        "ag2_start": ("gte_p2",),
        "ag2_done": ("ag2_start",),
        "dot2_b": ("dot2_a",),
        "root": ("dot2_b", "ag2_done", "rs2_dus"),
    }
    data_formatting = {"rs1_dus", "slice1", "slice2", "mid_barrier", "gte_y2", "gte_p2", "rs2_dus"}
    queues = {
        "rs1_start": "sparse_core:1",
        "ag1_start": "sparse_core:1",
        "rs2_start": "sparse_core:1",
        "ag2_start": "sparse_core:1",
    }
    graph = fsdp_prefetch_overlap_transform.make_schedule_graph(
        order=order,
        opcodes=opcodes,
        operands=operands,
        data_formatting=data_formatting,
        queues=queues,
    )
    rescheduled = fsdp_prefetch_overlap_transform.reschedule(graph)
    fsdp_prefetch_overlap_transform.validate_order(graph, rescheduled)
    pos = {name: i for i, name in enumerate(rescheduled)}

    # Layer 1 starts (rs1_start, ag1_start) hoist before Layer 1 compute (dot1_a, dot1_b).
    self.assertLess(pos["rs1_start"], pos["dot1_a"])
    self.assertLess(pos["ag1_start"], pos["dot1_a"])
    # ag1_start has an earlier deadline (dot2_a) than rs1_start (root), so ag1_start issues first on
    # SparseCore 1, ag1_done sinks to the end of Layer 1 (after dot1_b, before dot2_a), and rs1_done
    # sinks past Layer 2 compute to the end of the while body ahead of ag2_done and rs2_done.
    self.assertLess(pos["ag1_start"], pos["rs1_start"])
    self.assertGreater(pos["ag1_done"], pos["dot1_b"])
    self.assertLess(pos["ag1_done"], pos["dot2_a"])
    self.assertGreater(pos["rs1_done"], pos["dot2_b"])
    # Layer 2 starts (rs2_start, ag2_start) sit after Layer 1 compute (dot1_b) and before Layer 2 compute (dot2_a).
    self.assertGreater(pos["rs2_start"], pos["dot1_b"])
    self.assertGreater(pos["ag2_start"], pos["dot1_b"])
    self.assertLess(pos["rs2_start"], pos["dot2_a"])
    self.assertLess(pos["ag2_start"], pos["dot2_a"])
    # Layer 2 dones (rs2_done, ag2_done) sink after Layer 2 compute (dot2_b) and immediately before root.
    self.assertGreater(pos["rs2_done"], pos["dot2_b"])
    self.assertGreater(pos["ag2_done"], pos["dot2_b"])
    self.assertLess(pos["ag2_done"], pos["root"])
    # SparseCore 1 FIFO order is preserved: start(A) < start(B) <=> done(A) < done(B).
    sc_starts = sorted(queues, key=pos.__getitem__)
    done_of = {"rs1_start": "rs1_done", "ag1_start": "ag1_done", "rs2_start": "rs2_done", "ag2_start": "ag2_done"}
    sc_dones = [done_of[s] for s in sc_starts]
    self.assertEqual(sc_dones, sorted(sc_dones, key=pos.__getitem__))

  def test_async_queue_separates_sc0_and_sc1_with_nested_consumer_core_ids(self):
    sc0_text = (
        "%call-start.10 = ((bf16[4,2048]{1,0}), bf16[32,2048]{1,0}) call-start(%slice.1), "
        'async_execution_thread="sparsecore", '
        'backend_config={"operation_queue_id":"0",'
        '"sparse_core_config":{"consumers":[{"core_ids":[]}],"producers":[{"core_ids":[]}],"core_ids":["0"]}}'
    )
    sc1_text = (
        "%call-start.11 = ((bf16[32,2048]{1,0}), bf16[512,2048]{1,0}) call-start(%slice.2), "
        'async_execution_thread="sparsecore", '
        'backend_config={"operation_queue_id":"0",'
        '"sparse_core_config":{"consumers":[{"core_ids":[]}],"core_ids":["1"]}}'
    )
    # Also verify stringified `backend_config="{...}"` emitted by XLA HLO printers.
    sc0_stringified = (
        "%call-start.12 = ((bf16[4,2048]{1,0}), bf16[32,2048]{1,0}) call-start(%slice.1), "
        'async_execution_thread="sparsecore", '
        r'backend_config="{\"operation_queue_id\":\"0\",'
        r'\"sparse_core_config\":{\"consumers\":[{\"core_ids\":[]}],\"core_ids\":[\"0\"]}}"'
    )
    sc1_stringified = (
        "%call-start.13 = ((bf16[32,2048]{1,0}), bf16[512,2048]{1,0}) call-start(%slice.2), "
        'async_execution_thread="sparsecore", '
        r'backend_config="{\"operation_queue_id\":\"0\",'
        r'\"sparse_core_config\":{\"consumers\":[{\"core_ids\":[]}],\"core_ids\":[\"1\"]}}"'
    )
    q_sc0 = fsdp_prefetch_overlap_transform.async_queue("kAsyncStart", sc0_text)
    q_sc1 = fsdp_prefetch_overlap_transform.async_queue("kAsyncStart", sc1_text)
    self.assertEqual(q_sc0, "sparsecore:0")
    self.assertEqual(q_sc1, "sparsecore:1")
    self.assertEqual(fsdp_prefetch_overlap_transform.async_queue("kAsyncStart", sc0_stringified), "sparsecore:0")
    self.assertEqual(fsdp_prefetch_overlap_transform.async_queue("kAsyncStart", sc1_stringified), "sparsecore:1")

    # Edge cases: non-SparseCore `backend_config`, malformed `backend_config`, regex fallback, and host/non-async ops.
    self.assertIsNone(
        fsdp_prefetch_overlap_transform.async_queue(
            "kAsyncStart", '%ag = call-start(%p), async_execution_thread="sparsecore", backend_config={"other":1}'
        )
    )
    self.assertIsNone(
        fsdp_prefetch_overlap_transform.async_queue(
            "kAsyncStart", '%ag = call-start(%p), async_execution_thread="sparsecore", backend_config="{not_json"'
        )
    )
    self.assertEqual(
        fsdp_prefetch_overlap_transform.async_queue(
            "kAsyncStart", '%ag = call-start(%p), async_execution_thread="sparsecore", attrs={"core_ids": [1]}'
        ),
        "sparsecore:1",
    )
    self.assertIsNone(
        fsdp_prefetch_overlap_transform.async_queue(
            "kAsyncStart", '%ag = call-start(%p), async_execution_thread="sparsecore"'
        )
    )
    self.assertIsNone(fsdp_prefetch_overlap_transform.async_queue("kDot", sc1_text))
    self.assertIsNone(
        fsdp_prefetch_overlap_transform.async_queue(
            "kAsyncStart", '%h = call-start(%p), async_execution_thread="host", attrs={"core_ids": [0]}'
        )
    )

    # An SC1 FSDP prefetch issued before an SC0 MoE EP collective must not have its done capped before
    # the SC0 done (since SC0 and SC1 have independent hardware FIFO queues).
    order = ("param", "sc1_ag_start", "sc1_ag_done", "sc0_ep_start", "sc0_ep_done", "moe_dot", "next_dot", "root")
    opcodes = {
        "param": "kParameter",
        "sc1_ag_start": "kAsyncStart",
        "sc1_ag_done": "kAsyncDone",
        "sc0_ep_start": "kAsyncStart",
        "sc0_ep_done": "kAsyncDone",
        "moe_dot": "kDot",
        "next_dot": "kDot",
        "root": "kTuple",
    }
    operands = {
        "param": (),
        "sc1_ag_start": ("param",),
        "sc1_ag_done": ("sc1_ag_start",),
        "sc0_ep_start": ("param",),
        "sc0_ep_done": ("sc0_ep_start",),
        "moe_dot": ("sc0_ep_done",),
        "next_dot": ("moe_dot", "sc1_ag_done"),
        "root": ("next_dot",),
    }
    graph = fsdp_prefetch_overlap_transform.make_schedule_graph(
        order=order,
        opcodes=opcodes,
        operands=operands,
        queues={"sc1_ag_start": q_sc1, "sc0_ep_start": q_sc0},
    )
    rescheduled = fsdp_prefetch_overlap_transform.reschedule(graph)
    fsdp_prefetch_overlap_transform.validate_order(graph, rescheduled)
    pos = {name: i for i, name in enumerate(rescheduled)}
    self.assertGreater(pos["sc1_ag_done"], pos["moe_dot"])
    self.assertLess(pos["sc1_ag_done"], pos["next_dot"])

  def test_ignores_pipelined_vmem_dma_async_ops_and_loop_fences(self):
    def fake_inst(name, opcode_name, operand_list, text):
      return types.SimpleNamespace(
          name=name,
          opcode=types.SimpleNamespace(name=opcode_name),
          operands=lambda operand_list=operand_list: operand_list,
          to_string=lambda text=text: text,
      )

    # Inner recurrence loop body containing only intra-core VMEM DMAs (`dma_priority` / `dynamic-slice-start`),
    # where XLA's loop pipeliner consumes a previous-iteration DMA from a loop parameter tuple (`kGetTupleElement`).
    b_param = fake_inst("b_param", "kParameter", [], "%b_param = (bf16[8,128]{1,0}) parameter(0)")
    b_gte = fake_inst(
        "b_gte", "kGetTupleElement", [b_param], "%b_gte = bf16[8,128]{1,0} get-tuple-element(%b_param), index=0"
    )
    b_dma_done = fake_inst(
        "dynamic-slice-done.3",
        "kAsyncDone",
        [b_gte],
        '%dynamic-slice-done.3 = bf16[8,128S(1)]{1,0} dynamic-slice-done(%b_gte), backend_config={"dma_priority":0}',
    )
    b_dma_start = fake_inst(
        "dynamic-slice-start.4",
        "kAsyncStart",
        [b_dma_done],
        "%dynamic-slice-start.4 = ((bf16[8,128]{1,0}), bf16[8,128S(1)]{1,0}) dynamic-slice-start(%dynamic-slice-done.3), "
        'backend_config={"dma_priority":0}',
    )
    b_root = fake_inst("b_root", "kTuple", [b_dma_start], "%b_root = tuple(%dynamic-slice-start.4)")
    pipelined_body = types.SimpleNamespace(
        name="gdn_chunk_post_fusion_pipelined_body",
        instructions=lambda: [b_param, b_gte, b_dma_done, b_dma_start, b_root],
    )

    # Outer layer computation: issues an SC1 FSDP weight prefetch before the inner VMEM-DMA loop, and
    # drains the pipelined VMEM DMA after the inner loop (`dynamic-slice-done.12` whose operand 0 is `gte`,
    # even without `backend_config` on the done).
    param = fake_inst("param", "kParameter", [], "%param = bf16[32,2048]{1,0} parameter(0)")
    ag_start = fake_inst(
        "ag_start",
        "kAsyncStart",
        [param],
        "%ag_start = ((bf16[32,2048]{1,0}), bf16[256,2048]{1,0}) call-start(%param), "
        'async_execution_thread="sparsecore", backend_config={"sparse_core_config":{"core_ids":["1"]}}',
    )
    ag_done = fake_inst(
        "ag_done",
        "kAsyncDone",
        [ag_start],
        '%ag_done = bf16[256,2048]{1,0} call-done(%ag_start), async_execution_thread="sparsecore"',
    )
    vmem_prologue = fake_inst(
        "dynamic-slice-start.1",
        "kAsyncStart",
        [param],
        "%dynamic-slice-start.1 = ((bf16[32,2048]{1,0}), bf16[8,128S(1)]{1,0}) dynamic-slice-start(%param), "
        r'backend_config="{\"dma_priority\":0}"',
    )
    host_start = fake_inst(
        "host_offload_start",
        "kAsyncStart",
        [param],
        "%host_offload_start = ((bf16[32,2048]{1,0}), bf16[32,2048]{1,0:S(5)}) call-start(%param)",
    )
    host_done = fake_inst(
        "host_offload_done",
        "kAsyncDone",
        [host_start],
        "%host_offload_done = bf16[32,2048]{1,0} call-done(%host_offload_start)",
    )
    chunk_while = fake_inst(
        "chunk_while",
        "kWhile",
        [vmem_prologue],
        "%chunk_while = ((bf16[8,128]{1,0})) while(%dynamic-slice-start.1), "
        "condition=%chunk_cond, body=%gdn_chunk_post_fusion_pipelined_body",
    )
    while_gte = fake_inst(
        "while_gte", "kGetTupleElement", [chunk_while], "%while_gte = get-tuple-element(%chunk_while), index=0"
    )
    vmem_epilogue = fake_inst(
        "dynamic-slice-done.12",
        "kAsyncDone",
        [while_gte],
        "%dynamic-slice-done.12 = bf16[8,128S(1)]{1,0} dynamic-slice-done(%while_gte)",
    )
    next_dot = fake_inst(
        "next_dot",
        "kDot",
        [vmem_epilogue, ag_done, host_done],
        "%next_dot = dot(%dynamic-slice-done.12, %ag_done, %host_offload_done)",
    )
    root = fake_inst("root", "kTuple", [next_dot], "%root = tuple(%next_dot)")
    outer_seq = [
        param,
        ag_start,
        ag_done,
        host_start,
        host_done,
        vmem_prologue,
        chunk_while,
        while_gte,
        vmem_epilogue,
        next_dot,
        root,
    ]
    outer_comp = types.SimpleNamespace(name="sublayer_body", instructions=lambda: outer_seq)
    entry_while = fake_inst(
        "outer_while",
        "kWhile",
        [param],
        "%outer_while = tuple() while(%param), condition=%outer_cond, body=%sublayer_body",
    )
    entry_seq = [param, entry_while, root]
    entry_comp = types.SimpleNamespace(name="main", instructions=lambda: entry_seq)

    sequences = {
        "gdn_chunk_post_fusion_pipelined_body": [b_param, b_gte, b_dma_done, b_dma_start, b_root],
        "sublayer_body": outer_seq,
        "main": entry_seq,
    }
    updated_sequences = {}
    fake_schedule = types.SimpleNamespace(
        sequence=lambda comp: sequences[comp.name],
        set_sequence=lambda comp, seq: updated_sequences.__setitem__(comp.name, [i.name for i in seq]),
        verify=lambda: None,
    )
    fake_module = types.SimpleNamespace(
        name="test_module",
        schedule=lambda: fake_schedule,
        set_schedule=lambda _: None,
        to_string=lambda *_: "HloModule test_module\nENTRY %main () -> () {\n}\n",
        computations=lambda: [pipelined_body, outer_comp, entry_comp],
        make_nonfusion_computations=lambda: [pipelined_body, outer_comp, entry_comp],
    )
    all_bodies, async_bodies = fsdp_prefetch_overlap_transform._while_and_async_body_names(fake_module)  # pylint: disable=protected-access
    self.assertIn("gdn_chunk_post_fusion_pipelined_body", all_bodies)
    # VMEM-DMA-only loop must not be classified as a collective-issuing async body / fence.
    self.assertNotIn("gdn_chunk_post_fusion_pipelined_body", async_bodies)
    self.assertIn("sublayer_body", async_bodies)

    rewritten = fsdp_prefetch_overlap_transform.transform_module(fake_module)
    self.assertEqual(set(rewritten), {"sublayer_body", "main"})
    self.assertNotIn("gdn_chunk_post_fusion_pipelined_body", updated_sequences)
    pos = {name: i for i, name in enumerate(updated_sequences["sublayer_body"])}
    # `ag_done` overlaps the entire `chunk_while` loop instead of being fenced before `chunk_while`.
    self.assertLess(pos["ag_start"], pos["chunk_while"])
    self.assertGreater(pos["ag_done"], pos["chunk_while"])
    self.assertLess(pos["ag_done"], pos["next_dot"])

  def test_only_queued_async_work_fences_nested_loops(self):
    sparse_core_start = (
        '%call-start.1 = ((), ()) async-start(), async_execution_thread="sparsecore", calls=%c, '
        'backend_config={"sparse_core_config":{"core_ids":["1"]}}'
    )
    ring_permute_start = "%collective-permute-start = (bf16[8], bf16[8]) collective-permute-start(%x), channel_id=1"
    self.assertTrue(fsdp_prefetch_overlap_transform.issues_queued_async_work("kAsyncStart", sparse_core_start))
    self.assertFalse(
        fsdp_prefetch_overlap_transform.issues_queued_async_work("kCollectivePermuteStart", ring_permute_start)
    )

    def _inst(opcode, text):
      return types.SimpleNamespace(opcode=types.SimpleNamespace(name=opcode), to_string=lambda t=text: t)

    def _comp(name, insts):
      return types.SimpleNamespace(name=name, instructions=lambda items=insts: items)

    fake_module = types.SimpleNamespace(
        make_nonfusion_computations=lambda: [
            _comp(
                "outer",
                [
                    _inst("kWhile", "%w1 = () while(%p), body=%sc_body"),
                    _inst("kWhile", "%w2 = () while(%p), body=%ring_body"),
                ],
            ),
            _comp("sc_body", [_inst("kAsyncStart", sparse_core_start)]),
            _comp("ring_body", [_inst("kCollectivePermuteStart", ring_permute_start)]),
        ]
    )
    while_bodies, async_bodies = fsdp_prefetch_overlap_transform._while_and_async_body_names(  # pylint: disable=protected-access
        fake_module
    )
    self.assertEqual(while_bodies, {"sc_body", "ring_body"})
    self.assertEqual(async_bodies, {"sc_body"})

  def test_unfenced_nested_loop_lets_reduce_scatter_overlap_it(self):
    # A layer body whose attention runs in a nested loop (ring attention). The deferred gradient
    # reduce-scatter is independent of the loop, so it should start before and finish after it unless
    # the loop is a fence.
    order = ("param", "pre", "rs_start", "rs_done", "ring_loop", "post", "root")
    opcodes = {
        "param": "kParameter",
        "pre": "kDot",
        "rs_start": "kAsyncStart",
        "rs_done": "kAsyncDone",
        "ring_loop": "kWhile",
        "post": "kDot",
        "root": "kTuple",
    }
    operands = {
        "param": (),
        "pre": ("param",),
        "rs_start": ("param",),
        "rs_done": ("rs_start",),
        "ring_loop": ("pre",),
        "post": ("ring_loop",),
        "root": ("post", "rs_done"),
    }
    queues = {"rs_start": "sparsecore:1"}

    def schedule(fences):
      graph = fsdp_prefetch_overlap_transform.make_schedule_graph(
          order=order, opcodes=opcodes, operands=operands, queues=queues, fences=fences
      )
      rescheduled = fsdp_prefetch_overlap_transform.reschedule(graph)
      fsdp_prefetch_overlap_transform.validate_order(graph, rescheduled)
      return {name: i for i, name in enumerate(rescheduled)}

    pos = schedule(fences=())
    self.assertLess(pos["rs_start"], pos["ring_loop"])
    self.assertGreater(pos["rs_done"], pos["post"])
    fenced = schedule(fences=("ring_loop",))
    self.assertLess(fenced["rs_done"], fenced["ring_loop"])


class FsdpPrefetchAllGatherTest(unittest.TestCase):
  """Lowers the FSDP weight all-gather against abstract multi-device meshes (no devices needed)."""

  def _lower_gather(self, mesh, spec, shape):
    """Returns (output ShapeDtypeStruct, all_gather StableHLO lines) of `_apply_sharding_hint` in explicit mode."""
    w = jax.ShapeDtypeStruct(shape, jnp.float32, sharding=NamedSharding(mesh, spec))

    def gather(x):
      return fsdp_prefetch._apply_sharding_hint(x, mesh, ShardMode.EXPLICIT)  # pylint: disable=protected-access

    with jax.sharding.use_abstract_mesh(mesh):
      out = jax.eval_shape(gather, w)
      # An abstract mesh has no devices, so the lowering platform must be given explicitly.
      hlo = jax.jit(gather).trace(w).lower(lowering_platforms=("tpu",)).as_text()
    return out, [line for line in hlo.splitlines() if "stablehlo.all_gather" in line]

  def test_explicit_mode_gathers_fsdp_axis_with_tagged_all_gather(self):
    mesh = _abstract_mesh((4, 2), ("fsdp", "tensor"))
    out, gathers = self._lower_gather(mesh, PartitionSpec("fsdp", "tensor"), (8, 6))
    self.assertEqual(out.shape, (8, 6))
    self.assertEqual(tuple(out.sharding.spec.partitions), (None, "tensor"))  # Non-FSDP axes stay sharded.
    # Typed `reduced` over the gathered axis, so its gradient is unreduced and reduced once by the tagged RS.
    self.assertEqual(out.sharding.spec.reduced, frozenset({"fsdp"}))
    self.assertEqual(len(gathers), 1)
    # One all-gather over the 4-way 'fsdp' axis of dim 0; the 2-way 'tensor' shard of dim 1 is kept.
    self.assertIn("all_gather_dim = 0", gathers[0])
    self.assertIn('name = "fsdp"', gathers[0])
    self.assertNotIn('name = "tensor"', gathers[0])
    self.assertIn("(tensor<2x3xf32>) -> tensor<8x3xf32>", gathers[0])

  def test_explicit_mode_gathers_multiple_fsdp_axes_of_one_dim(self):
    mesh = _abstract_mesh((2, 2, 2), ("tensor", "fsdp", "fsdp_transpose"))
    out, gathers = self._lower_gather(mesh, PartitionSpec(None, ("tensor", "fsdp", "fsdp_transpose")), (3, 16))
    self.assertEqual(out.shape, (3, 16))
    self.assertEqual(tuple(out.sharding.spec.partitions), (None, "tensor"))
    self.assertEqual(out.sharding.spec.reduced, frozenset({"fsdp", "fsdp_transpose"}))
    self.assertEqual(len(gathers), 1)
    self.assertIn("all_gather_dim = 1", gathers[0])
    self.assertIn('name = "fsdp"', gathers[0])
    self.assertIn('name = "fsdp_transpose"', gathers[0])
    self.assertIn("(tensor<3x2xf32>) -> tensor<3x8xf32>", gathers[0])

  def test_explicit_mode_gathers_co_sharded_expert_axis_with_fsdp(self):
    mesh = _abstract_mesh((4, 2), ("fsdp", "expert"))
    # Non-routed weights (attention, dense MLP, shared experts) are sharded over ('fsdp', 'expert').
    out, gathers = self._lower_gather(mesh, PartitionSpec(("fsdp", "expert"), None), (16, 6))
    self.assertEqual(out.shape, (16, 6))
    self.assertEqual(tuple(out.sharding.spec.partitions), (None, None))
    self.assertEqual(len(gathers), 1)
    self.assertIn("all_gather_dim = 0", gathers[0])
    self.assertIn('name = "fsdp"', gathers[0])
    self.assertIn('name = "expert"', gathers[0])
    self.assertIn("(tensor<2x6xf32>) -> tensor<16x6xf32>", gathers[0])

  def test_explicit_mode_preserves_routed_expert_axis(self):
    mesh = _abstract_mesh((4, 2), ("fsdp", "expert"))
    # MoE routed expert weights have 'expert' on dim 0 and 'fsdp' on dim 1; only 'fsdp' is gathered.
    out, gathers = self._lower_gather(mesh, PartitionSpec("expert", "fsdp", None), (4, 16, 6))
    self.assertEqual(out.shape, (4, 16, 6))
    self.assertEqual(tuple(out.sharding.spec.partitions), ("expert", None, None))
    self.assertEqual(len(gathers), 1)
    self.assertIn("all_gather_dim = 1", gathers[0])
    self.assertIn('name = "fsdp"', gathers[0])
    self.assertNotIn('name = "expert"', gathers[0])
    self.assertIn("(tensor<2x4x6xf32>) -> tensor<2x16x6xf32>", gathers[0])

  def test_explicit_mode_preserves_leading_expert_axis_on_compound_dim(self):
    mesh = _abstract_mesh((2, 4), ("expert", "fsdp"))
    # Compound ('expert', 'fsdp') on the expert dim (e.g. moe_flat_fsdp_weights) keeps 'expert' sharded.
    out, gathers = self._lower_gather(mesh, PartitionSpec(("expert", "fsdp"), None), (16, 6))
    self.assertEqual(out.shape, (16, 6))
    self.assertEqual(tuple(out.sharding.spec.partitions), ("expert", None))
    self.assertEqual(len(gathers), 1)
    self.assertIn("all_gather_dim = 0", gathers[0])
    self.assertIn('name = "fsdp"', gathers[0])
    self.assertNotIn('name = "expert"', gathers[0])
    self.assertIn("(tensor<2x6xf32>) -> tensor<8x6xf32>", gathers[0])

  def test_explicit_mode_gathers_co_sharded_context_axis_with_fsdp(self):
    mesh = _abstract_mesh((4, 2), ("fsdp", "context"))
    # Under context parallelism, `embed`-like weight dimensions are sharded over ('fsdp', 'context').
    out, gathers = self._lower_gather(mesh, PartitionSpec(("fsdp", "context"), None), (16, 6))
    self.assertEqual(out.shape, (16, 6))
    self.assertEqual(tuple(out.sharding.spec.partitions), (None, None))
    self.assertEqual(out.sharding.spec.reduced, frozenset({"fsdp", "context"}))
    self.assertEqual(len(gathers), 1)
    self.assertIn("all_gather_dim = 0", gathers[0])
    self.assertIn('name = "fsdp"', gathers[0])
    self.assertIn('name = "context"', gathers[0])
    self.assertIn("(tensor<2x6xf32>) -> tensor<16x6xf32>", gathers[0])

  def test_explicit_mode_preserves_routed_expert_axis_with_context(self):
    mesh = _abstract_mesh((2, 2, 2), ("fsdp", "context", "expert"))
    # Routed expert weights under context parallelism: 'expert' on dim 0, ('fsdp', 'context') on dim 1.
    out, gathers = self._lower_gather(mesh, PartitionSpec("expert", ("fsdp", "context"), None), (4, 16, 6))
    self.assertEqual(out.shape, (4, 16, 6))
    self.assertEqual(tuple(out.sharding.spec.partitions), ("expert", None, None))
    self.assertEqual(out.sharding.spec.reduced, frozenset({"fsdp", "context"}))
    self.assertEqual(len(gathers), 1)
    self.assertIn("all_gather_dim = 1", gathers[0])
    self.assertIn('name = "fsdp"', gathers[0])
    self.assertIn('name = "context"', gathers[0])
    self.assertNotIn('name = "expert"', gathers[0])
    self.assertIn("(tensor<2x4x6xf32>) -> tensor<2x16x6xf32>", gathers[0])

  def test_non_minor_fsdp_axis_falls_back_to_resharding(self):
    mesh = _abstract_mesh((2, 4), ("tensor", "fsdp"))
    # 'fsdp' is not the minor-most axis of dim 0, so a tiled gather would not give the target layout.
    out = fsdp_prefetch._explicit_fsdp_all_gather(  # pylint: disable=protected-access
        jnp.ones((8, 6)), mesh, PartitionSpec(("fsdp", "tensor"), None), PartitionSpec("tensor", None)
    )
    self.assertIsNone(out)

  def test_leaf_without_named_sharding_is_left_alone(self):
    mesh = _abstract_mesh((4,), ("fsdp",))
    leaf = np.ones((2, 3))
    with mock.patch.object(fsdp_prefetch.jax, "typeof", return_value=types.SimpleNamespace(sharding=None)):
      self.assertIs(fsdp_prefetch._apply_sharding_hint(leaf, mesh, ShardMode.EXPLICIT), leaf)  # pylint: disable=protected-access
      self.assertIsNone(fsdp_prefetch._per_layer_sharding(leaf, mesh))  # pylint: disable=protected-access


class FsdpPrefetchReduceScatterTest(unittest.TestCase):
  """Lowers the tagged dW reduce-scatter against abstract multi-device meshes (no devices needed)."""

  def _lower_scatter(self, mesh, src_spec, shape, unreduced=True, unreduced_axes=None):
    """Returns (output ShapeDtypeStruct, reduce_scatter StableHLO lines) for a gradient of a `src_spec` weight.

    With `unreduced`, the gradient is typed as the partial sums of a `reduced` gathered weight, over
    `unreduced_axes` (default: the FSDP axes of size > 1).
    """
    gathered = sharding.remove_fsdp_from_sharding(NamedSharding(mesh, src_spec)).spec
    if unreduced_axes is None:
      unreduced_axes = (a for a in mesh.axis_names if a.startswith("fsdp") and mesh.shape[a] > 1)
    g_spec = PartitionSpec(*gathered, unreduced=frozenset(unreduced_axes)) if unreduced else gathered
    g = jax.ShapeDtypeStruct(shape, jnp.float32, sharding=NamedSharding(mesh, g_spec))

    def scatter(x):
      out = fsdp_prefetch._explicit_fsdp_reduce_scatter(x, mesh, src_spec, gathered)  # pylint: disable=protected-access
      return x if out is None else out

    with jax.sharding.use_abstract_mesh(mesh):
      out = jax.eval_shape(scatter, g)
      hlo = jax.jit(scatter).trace(g).lower(lowering_platforms=("tpu",)).as_text().splitlines()
    # A reduce_scatter op spans its reduction region; its attributes are on the line closing it (`}) {...}`).
    ops = []
    for i, line in enumerate(hlo):
      if "stablehlo.reduce_scatter" in line:
        end = next(j for j in range(i, len(hlo)) if hlo[j].lstrip().startswith("})"))
        ops.append(" ".join(hlo[i : end + 1]))
    return out, ops

  def test_scatters_fsdp_axis_with_tagged_reduce_scatter(self):
    mesh = _abstract_mesh((4, 2), ("fsdp", "tensor"))
    out, scatters = self._lower_scatter(mesh, PartitionSpec("fsdp", "tensor"), (8, 6))
    self.assertEqual(out.shape, (8, 6))
    self.assertEqual(tuple(out.sharding.spec.partitions), ("fsdp", "tensor"))
    self.assertEqual(out.sharding.spec.unreduced, frozenset())
    self.assertEqual(len(scatters), 1)
    self.assertIn("scatter_dimension = 0", scatters[0])
    self.assertIn("(tensor<8x3xf32>) -> tensor<2x3xf32>", scatters[0])

  def test_flat_expert_weight_scatters_only_fsdp_of_compound_dim(self):
    mesh = _abstract_mesh((2, 4), ("expert", "fsdp"))
    # moe_flat_fsdp_weights: dim 0 is sharded over ('expert', 'fsdp'); only 'fsdp' is reduce-scattered.
    out, scatters = self._lower_scatter(mesh, PartitionSpec(("expert", "fsdp"), None), (16, 6))
    self.assertEqual(tuple(out.sharding.spec.partitions), (("expert", "fsdp"), None))
    self.assertEqual(len(scatters), 1)
    self.assertIn("scatter_dimension = 0", scatters[0])
    self.assertIn("(tensor<8x6xf32>) -> tensor<2x6xf32>", scatters[0])

  def test_scatters_co_sharded_context_axis_with_fsdp(self):
    mesh = _abstract_mesh((4, 2), ("fsdp", "context"))
    # The gradient of a weight gathered over ('fsdp', 'context') holds partial sums over both axes (the
    # batch over 'fsdp', the sequence over 'context') and is reduce-scattered over both at once.
    out, scatters = self._lower_scatter(
        mesh, PartitionSpec(("fsdp", "context"), None), (16, 6), unreduced_axes={"fsdp", "context"}
    )
    self.assertEqual(tuple(out.sharding.spec.partitions), (("fsdp", "context"), None))
    self.assertEqual(out.sharding.spec.unreduced, frozenset())
    self.assertEqual(len(scatters), 1)
    self.assertIn("scatter_dimension = 0", scatters[0])
    self.assertIn("(tensor<16x6xf32>) -> tensor<2x6xf32>", scatters[0])

  def test_already_reduced_gradient_falls_back_to_resharding(self):
    """A summed (not unreduced) gradient must not be reduce-scattered again: that would scale it by the FSDP size."""
    mesh = _abstract_mesh((4, 2), ("fsdp", "tensor"))
    gathered = PartitionSpec(None, "tensor")
    g = jax.ShapeDtypeStruct((8, 6), jnp.float32, sharding=NamedSharding(mesh, gathered))
    with jax.sharding.use_abstract_mesh(mesh):
      out = jax.eval_shape(
          lambda x: fsdp_prefetch._explicit_fsdp_reduce_scatter(  # pylint: disable=protected-access
              x, mesh, PartitionSpec("fsdp", "tensor"), gathered
          ),
          g,
      )
    self.assertIsNone(out)

  def test_two_scattered_dims_fall_back_to_resharding(self):
    mesh = _abstract_mesh((2, 2), ("fsdp", "fsdp_transpose"))
    out = fsdp_prefetch._explicit_fsdp_reduce_scatter(  # pylint: disable=protected-access
        jnp.ones((4, 4)), mesh, PartitionSpec("fsdp", "fsdp_transpose"), PartitionSpec(None, None)
    )
    self.assertIsNone(out)


class FsdpPrefetchReducedGradTest(unittest.TestCase):
  """Gather -> layer -> tagged reduce-scatter on CPU devices: the FSDP reduction happens exactly once."""

  def test_gradient_matches_reference_with_single_tagged_reduce_scatter(self):
    n = jax.device_count()
    if n < 2:
      self.skipTest("Needs at least 2 devices.")
    mesh = jax.make_mesh((2,), ("fsdp",), axis_types=(AxisType.Explicit,), devices=jax.devices()[:2])
    src, gathered = PartitionSpec("fsdp", None), PartitionSpec(None, None)
    rng = np.random.default_rng(0)
    x_np, wd_np, wm_np = (rng.standard_normal(s).astype(np.float32) for s in ((4, 8), (8, 6), (8, 6)))

    def layer_loss(x, wd, wm):
      # A dense consumer and a nested shard_map consumer (like the MoE block) of the gathered weights.
      wm_spec = PartitionSpec(None, None, reduced=jax.typeof(wm).sharding.spec.reduced)
      m = jax.shard_map(
          lambda xs, w: jnp.tanh(xs @ w),
          mesh=mesh,
          in_specs=(PartitionSpec("fsdp", None), wm_spec),
          out_specs=PartitionSpec("fsdp", None),
      )(x, wm)
      return jnp.sin(jnp.einsum("bd,df->bf", x, wd, out_sharding=PartitionSpec("fsdp", None))).sum() + (m * m).sum()

    def prefetch_grads(x, wd, wm):
      gathered_w = [fsdp_prefetch._apply_sharding_hint(w, mesh, ShardMode.EXPLICIT) for w in (wd, wm)]  # pylint: disable=protected-access
      for w in gathered_w:
        self.assertEqual(jax.typeof(w).sharding.spec.reduced, frozenset({"fsdp"}))
      _, vjp = jax.vjp(lambda a, b: layer_loss(x, a, b), *gathered_w)
      grads = vjp(jnp.ones((), jnp.float32))
      for g in grads:
        self.assertEqual(jax.typeof(g).sharding.spec.unreduced, frozenset({"fsdp"}))
      return tuple(fsdp_prefetch._explicit_fsdp_reduce_scatter(g, mesh, src, gathered) for g in grads)  # pylint: disable=protected-access

    with jax.set_mesh(mesh):
      args = (
          jax.device_put(x_np, PartitionSpec("fsdp", None)),
          jax.device_put(wd_np, src),
          jax.device_put(wm_np, src),
      )
      f = jax.jit(prefetch_grads)
      out = f(*args)
      hlo = f.lower(*args).as_text()

    def ref_loss(wd, wm):
      m = jnp.tanh(x_np @ wm)
      return jnp.sin(x_np @ wd).sum() + (m * m).sum()

    for got, want in zip(out, jax.grad(ref_loss, argnums=(0, 1))(wd_np, wm_np)):
      np.testing.assert_allclose(np.asarray(got), np.asarray(want), rtol=1e-5, atol=1e-5)
      self.assertEqual(tuple(got.sharding.spec.partitions), ("fsdp", None))
    # One tagged reduce-scatter per weight and no all-reduce: the gradient is reduced exactly once.
    self.assertEqual(hlo.count("stablehlo.reduce_scatter"), 2)
    self.assertNotIn("stablehlo.all_reduce", hlo)

  def test_3d_non_major_sparse_core_reduce_scatter_matches_reference(self):
    if jax.device_count() < 4:
      self.skipTest("Needs at least 4 devices.")
    mesh = jax.make_mesh(
        (2, 2), ("fsdp", "expert"), axis_types=(AxisType.Explicit, AxisType.Explicit), devices=jax.devices()[:4]
    )
    rng = np.random.default_rng(7)
    x_np = rng.standard_normal((4, 4, 128)).astype(np.float32)
    w_out_np = (rng.standard_normal((4, 128, 256)) / 128**0.5).astype(np.float32)
    src_spec = PartitionSpec(None, None, ("fsdp", "expert"))
    gathered_spec = PartitionSpec(None, None, None)

    def loss_fn(x, w):
      return jnp.sin(
          jnp.einsum(
              "bhd,hde->be",
              x,
              w,
              precision=jax.lax.Precision.HIGHEST,
              out_sharding=PartitionSpec(("fsdp", "expert"), None),
          )
      ).sum()

    def prefetch_grad(x, w):
      wg = fsdp_prefetch._apply_sharding_hint(w, mesh, ShardMode.EXPLICIT, sparse_core_id=1)  # pylint: disable=protected-access
      _, vjp_fn = jax.vjp(lambda w_: loss_fn(x, w_), wg)
      (dw,) = vjp_fn(jnp.ones((), jnp.float32))
      return fsdp_prefetch._explicit_fsdp_reduce_scatter(  # pylint: disable=protected-access
          dw, mesh, src_spec, gathered_spec, sparse_core_id=1
      )

    with jax.set_mesh(mesh):
      x_dev = jax.device_put(x_np, PartitionSpec(("fsdp", "expert"), None, None))
      w_dev = jax.device_put(w_out_np, src_spec)
      got = jax.jit(prefetch_grad)(x_dev, w_dev)

    want = jax.grad(lambda w: jnp.sin(jnp.einsum("bhd,hde->be", x_np, w, precision=jax.lax.Precision.HIGHEST)).sum())(
        w_out_np
    )
    np.testing.assert_allclose(np.asarray(got), np.asarray(want), rtol=1e-5, atol=1e-5)
    self.assertEqual(tuple(got.sharding.spec.partitions), (None, None, ("fsdp", "expert")))

  def test_explicit_fsdp_weight_and_embed_lookup_gradients_match_reference(self):
    if jax.device_count() < 4:
      self.skipTest("Needs at least 4 devices.")
    mesh = jax.make_mesh(
        (2, 2), ("fsdp", "expert"), axis_types=(AxisType.Explicit, AxisType.Explicit), devices=jax.devices()[:4]
    )
    rng = np.random.default_rng(1)
    # 512 minor elements (4 * 128, not divisible by 3) pads to 768 (6 * 128) in _sc_rs_padded_minor_size.
    w_logits_np = rng.standard_normal((8, 512)).astype(np.float32)
    w_gate_np = rng.standard_normal((8, 6)).astype(np.float32)
    w_embed_np = rng.standard_normal((512, 8)).astype(np.float32)
    x_np = rng.standard_normal((4, 8)).astype(np.float32)
    ids_np = rng.integers(0, 512, size=(4, 4), dtype=np.int32)
    out_sharding = NamedSharding(mesh, PartitionSpec(("fsdp", "expert"), None, None))

    def step_loss(w_logits, wg, w_embed, x, ids):
      # 1. logits_dense: sharded on ('fsdp', 'expert') on dim 0, padded minor dim in backward RS.
      wl = fsdp_prefetch.explicit_fsdp_weight(w_logits, mesh)
      logits = jnp.einsum(
          "bd,dv->bv", x, wl, precision=jax.lax.Precision.HIGHEST, out_sharding=PartitionSpec(("fsdp", "expert"), None)
      )
      # 2. gate.kernel: `wg` is the gathered weight (reduced over 'fsdp' and, via pcast, 'expert').
      gate_out = jnp.einsum(
          "bd,de->be", x, wg, precision=jax.lax.Precision.HIGHEST, out_sharding=PartitionSpec(("fsdp", "expert"), None)
      )
      # 3. token_embedder: forward gather + backward padded scatter-add -> reduce-scatter.
      emb_out = fsdp_prefetch.explicit_fsdp_embed_lookup(w_embed, ids, out_sharding, mesh)
      return (logits * logits).sum() + (gate_out * gate_out).sum() + (emb_out * emb_out).sum()

    def step_grads(w_logits, w_gate, w_embed, x, ids):
      # As in the prefetch pipeline, differentiate w.r.t. the gathered gate weight: its gradient comes
      # back unreduced over both 'fsdp' and 'expert' and is then reduce-scattered explicitly.
      wg = fsdp_prefetch._apply_sharding_hint(w_gate, mesh, ShardMode.EXPLICIT)  # pylint: disable=protected-access
      _, vjp_fn = jax.vjp(lambda wl, g, we: step_loss(wl, g, we, x, ids), w_logits, wg, w_embed)
      dl, dg, de = vjp_fn(jnp.ones((), jnp.float32))
      dg = fsdp_prefetch._explicit_fsdp_reduce_scatter(  # pylint: disable=protected-access
          dg, mesh, PartitionSpec("fsdp", None), PartitionSpec(None, None)
      )
      return dl, dg, de

    def ref_loss(w_logits, w_gate, w_embed):
      logits = jnp.einsum("bd,dv->bv", x_np, w_logits, precision=jax.lax.Precision.HIGHEST)
      gate_out = jnp.einsum("bd,de->be", x_np, w_gate, precision=jax.lax.Precision.HIGHEST)
      emb_out = w_embed[ids_np]
      return (logits * logits).sum() + (gate_out * gate_out).sum() + (emb_out * emb_out).sum()

    pin_fn = fsdp_prefetch._pin_scatter_dim_major  # pylint: disable=protected-access
    with jax.set_mesh(mesh):
      wl_dev = jax.device_put(w_logits_np, PartitionSpec(("fsdp", "expert"), None))
      wg_dev = jax.device_put(w_gate_np, PartitionSpec("fsdp", None))
      we_dev = jax.device_put(w_embed_np, PartitionSpec(None, ("fsdp", "expert")))
      x_dev = jax.device_put(x_np, PartitionSpec(("fsdp", "expert"), None))
      ids_dev = jax.device_put(ids_np, PartitionSpec(("fsdp", "expert"), None))
      with mock.patch.object(fsdp_prefetch, "_pin_scatter_dim_major", wraps=pin_fn) as pin_non_tpu:
        grad_fn = jax.jit(step_grads)
        got_grads = grad_fn(wl_dev, wg_dev, we_dev, x_dev, ids_dev)
        hlo = grad_fn.lower(wl_dev, wg_dev, we_dev, x_dev, ids_dev).as_text()
      with (
          mock.patch.object(fsdp_prefetch, "is_tpu_mesh", return_value=True),
          mock.patch.object(fsdp_prefetch, "_pin_scatter_dim_major", wraps=pin_fn) as pin_tpu,
      ):
        # Fresh wrapper avoids reusing the non-TPU jit trace cached on `step_grads`.
        grad_fn_tpu = jax.jit(lambda *args: step_grads(*args))  # pylint: disable=unnecessary-lambda
        got_grads_tpu = grad_fn_tpu(wl_dev, wg_dev, we_dev, x_dev, ids_dev)
        hlo_tpu = grad_fn_tpu.lower(wl_dev, wg_dev, we_dev, x_dev, ids_dev).as_text()

    want_grads = jax.grad(ref_loss, argnums=(0, 1, 2))(w_logits_np, w_gate_np, w_embed_np)
    for got, want in zip(got_grads, want_grads):
      np.testing.assert_allclose(np.asarray(got), np.asarray(want), rtol=1e-5, atol=1e-5)
    for got, want in zip(got_grads_tpu, want_grads):
      np.testing.assert_allclose(np.asarray(got), np.asarray(want), rtol=1e-5, atol=1e-5)
    self.assertEqual(tuple(got_grads[0].sharding.spec.partitions), (("fsdp", "expert"), None))
    self.assertEqual(tuple(got_grads[1].sharding.spec.partitions), ("fsdp", None))
    self.assertEqual(tuple(got_grads[2].sharding.spec.partitions), (None, ("fsdp", "expert")))
    # Non-TPU meshes keep reduce-scatter without TPU SparseCore 512 -> 768 padding or layout pins.
    self.assertGreaterEqual(hlo.count("stablehlo.reduce_scatter"), 3)
    self.assertNotIn("768xf32", hlo)
    self.assertEqual(pin_non_tpu.call_count, 0)
    # TPU meshes apply both 512 -> 768 minor-dim padding and `_pin_scatter_dim_major`.
    self.assertGreaterEqual(hlo_tpu.count("stablehlo.reduce_scatter"), 3)
    self.assertIn("768xf32", hlo_tpu)
    self.assertGreaterEqual(pin_tpu.call_count, 2)


class FsdpPrefetchContextParallelGradTest(unittest.TestCase):
  """Gather -> layer -> reduce-scatter on an FSDP x context mesh, with sequence-sharded activations."""

  def _grads(self, src):
    """(gradient, reference gradient, StableHLO, traced types) of a weight sharded `src` on (fsdp, context)."""
    mesh = jax.make_mesh((2, 2), ("fsdp", "context"), axis_types=(AxisType.Explicit,) * 2, devices=jax.devices()[:4])
    act = PartitionSpec("fsdp", "context", None)  # [batch, seq, dim]: batch over 'fsdp', sequence over 'context'.
    gathered = sharding.remove_fsdp_from_sharding(NamedSharding(mesh, src)).spec
    rng = np.random.default_rng(0)
    x_np = rng.standard_normal((4, 8, 8)).astype(np.float32)
    w_np = rng.standard_normal((8, 6)).astype(np.float32)
    seen = {}

    def grads(x, w):
      wg = fsdp_prefetch._apply_sharding_hint(w, mesh, ShardMode.EXPLICIT)  # pylint: disable=protected-access
      seen["reduced"] = jax.typeof(wg).sharding.spec.reduced
      _, vjp = jax.vjp(lambda w_: jnp.sin(jnp.einsum("bsd,df->bsf", x, w_, out_sharding=act)).sum(), wg)
      (g,) = vjp(jnp.ones((), jnp.float32))
      seen["unreduced"] = jax.typeof(g).sharding.spec.unreduced
      out = fsdp_prefetch._explicit_fsdp_reduce_scatter(g, mesh, src, gathered)  # pylint: disable=protected-access
      seen["explicit_reduce_scatter"] = out is not None
      return out if out is not None else jax.sharding.reshard(g, NamedSharding(mesh, src))

    with jax.set_mesh(mesh):
      x = jax.device_put(x_np, act)
      w = jax.device_put(w_np, src)
      f = jax.jit(grads)
      got = f(x, w)
      hlo = f.lower(x, w).as_text()
    want = jax.grad(lambda w_: jnp.sin(jnp.einsum("bsd,df->bsf", x_np, w_)).sum())(w_np)
    return got, want, hlo, seen

  def test_co_sharded_weight_gradient_is_reduce_scattered_once(self):
    if jax.device_count() < 4:
      self.skipTest("Needs 4 devices.")
    src = PartitionSpec(("fsdp", "context"), None)
    got, want, hlo, seen = self._grads(src)
    np.testing.assert_allclose(np.asarray(got), np.asarray(want), rtol=1e-5, atol=1e-5)
    self.assertEqual(tuple(got.sharding.spec.partitions), (("fsdp", "context"), None))
    # Gathered `reduced` over both axes, so the gradient comes back `unreduced` over both and one
    # reduce-scatter sums it over the batch ('fsdp') and the sequence ('context') at once.
    self.assertEqual(seen["reduced"], frozenset({"fsdp", "context"}))
    self.assertEqual(seen["unreduced"], frozenset({"fsdp", "context"}))
    self.assertTrue(seen["explicit_reduce_scatter"])
    self.assertEqual(hlo.count("stablehlo.reduce_scatter"), 1)
    self.assertNotIn("all_reduce", hlo)

  def test_weight_replicated_over_context_gradient_matches_reference(self):
    if jax.device_count() < 4:
      self.skipTest("Needs 4 devices.")
    # A weight sharded over FSDP only (not co-sharded over context) still contracts over the
    # sequence-sharded context axis in backward: it is typed `reduced` over both axes, and its
    # unreduced gradient is reduce-scattered over `fsdp` and summed over `context`.
    src = PartitionSpec("fsdp", None)
    got, want, hlo, seen = self._grads(src)
    np.testing.assert_allclose(np.asarray(got), np.asarray(want), rtol=1e-5, atol=1e-5)
    self.assertEqual(tuple(got.sharding.spec.partitions), ("fsdp", None))
    self.assertEqual(seen["reduced"], frozenset({"fsdp", "context"}))
    self.assertEqual(seen["unreduced"], frozenset({"fsdp", "context"}))
    self.assertTrue(seen["explicit_reduce_scatter"])
    self.assertEqual(hlo.count("stablehlo.reduce_scatter"), 1)
    self.assertEqual(hlo.count("stablehlo.all_reduce"), 1)

  def test_explicit_fsdp_embed_lookup_fallbacks_on_abstract_mesh(self):
    # When the embedding dimension itself is sharded (`out_spec[-1] is not None`), fall back to `.at[ids].get`.
    mesh = _abstract_mesh((2, 2), ("fsdp", "tensor"))
    w_embed = jax.ShapeDtypeStruct((64, 8), jnp.float32, sharding=NamedSharding(mesh, PartitionSpec("fsdp", None)))
    ids = jax.ShapeDtypeStruct((4, 8), jnp.int32, sharding=NamedSharding(mesh, PartitionSpec("fsdp", None)))
    out_sharding = NamedSharding(mesh, PartitionSpec("fsdp", None, "tensor"))
    with jax.sharding.use_abstract_mesh(mesh):
      out = jax.eval_shape(
          lambda we, i: fsdp_prefetch.explicit_fsdp_embed_lookup(we, i, out_sharding, mesh), w_embed, ids
      )
    self.assertEqual(tuple(out.sharding.spec.partitions), ("fsdp", None, "tensor"))

  def test_explicit_fsdp_embed_lookup_with_context_parallelism(self):
    if jax.device_count() < 4:
      self.skipTest("Needs 4 devices.")
    # Include a size-1 `data` axis on batch so `batch_axes` filters size-1 axes while keeping `fsdp` and `context`.
    mesh = jax.make_mesh(
        (1, 2, 2), ("data", "fsdp", "context"), axis_types=(AxisType.Explicit,) * 3, devices=jax.devices()[:4]
    )
    rng = np.random.default_rng(2)
    w_embed_np = rng.standard_normal((512, 8)).astype(np.float32)
    ids_np = rng.integers(0, 512, size=(4, 8), dtype=np.int32)
    out_sharding = NamedSharding(mesh, PartitionSpec(("data", "fsdp"), "context", None))

    def loss(w_embed, ids):
      emb = fsdp_prefetch.explicit_fsdp_embed_lookup(w_embed, ids, out_sharding, mesh)
      return (emb * emb).sum()

    want = jax.grad(lambda we: (we[ids_np] * we[ids_np]).sum())(w_embed_np)
    for emb_spec, ids_spec, expected_all_reduces in (
        (PartitionSpec(None, ("fsdp", "context")), PartitionSpec(("data", "fsdp"), "context"), 0),
        (PartitionSpec(None, ("fsdp", "context")), PartitionSpec("fsdp", None), 0),
        (PartitionSpec(None, "fsdp"), PartitionSpec(("data", "fsdp"), "context"), 1),
    ):
      with self.subTest(emb_spec=emb_spec, ids_spec=ids_spec):
        with jax.set_mesh(mesh):
          we_dev = jax.device_put(w_embed_np, emb_spec)
          ids_dev = jax.device_put(ids_np, ids_spec)
          grad_fn = jax.jit(jax.grad(loss))
          got = grad_fn(we_dev, ids_dev)
          hlo = grad_fn.lower(we_dev, ids_dev).as_text()
        np.testing.assert_allclose(np.asarray(got), np.asarray(want), rtol=1e-5, atol=1e-5)
        self.assertEqual(tuple(got.sharding.spec.partitions), tuple(emb_spec))
        self.assertEqual(hlo.count("stablehlo.reduce_scatter"), 1)
        self.assertEqual(hlo.count("stablehlo.all_reduce"), expected_all_reduces)


class _ToyLayer(nnx.Module):
  """tanh(tanh(x @ kernel)), naming its input `decoder_layer_input` and its hidden activation `mlpwi`."""

  def __init__(self, dim, rngs):
    self.kernel = nnx.Param(jax.random.normal(rngs.params(), (dim, dim)) / dim**0.5)

  def __call__(self, x):
    x = ad_checkpoint.checkpoint_name(x, "decoder_layer_input")
    h = ad_checkpoint.checkpoint_name(jnp.tanh(x @ self.kernel[...]), "mlpwi")
    return jnp.tanh(h), None


class FsdpPrefetchLayerInputOffloadTest(unittest.TestCase):
  """`decoder_layer_input: offload` in the prefetch pipeline: inputs saved in host memory, same gradients."""

  def _grads(self, decoder_layer_input, length=5, *, remat_policy=None, defer=True, use_policy=True):
    """(pipeline gradients, reference gradients, jaxpr text) for a stack of `length` toy layers."""
    mesh = jax.make_mesh((4,), ("fsdp",), axis_types=(AxisType.Explicit,), devices=jax.devices()[:4])
    dim, batch = 8, 8
    layers = [_ToyLayer(dim, nnx.Rngs(params=i)) for i in range(length)]
    graphdef = nnx.graphdef(layers[0])
    params = jax.tree.map(lambda *xs: jnp.stack(xs), *[nnx.state(l, nnx.Param) for l in layers])
    x_np = np.random.default_rng(0).standard_normal((batch, dim)).astype(np.float32)
    cfg_kwargs = {
        "param_scan_axis": 0,
        "shard_mode": ShardMode.EXPLICIT,
        "debug_sharding": False,
        "prefetch_fsdp_defer_grad_reduce_scatter": defer,
        "decoder_layer_input": decoder_layer_input,
    }
    if remat_policy is not None:
      cfg_kwargs["remat_policy"] = remat_policy
    config = types.SimpleNamespace(**cfg_kwargs)
    # As remat_policy=custom builds it: `decoder_layer_input` saved or offloaded, `mlpwi` saved.
    offload = decoder_layer_input == "offload"
    policy = (
        jax.checkpoint_policies.save_and_offload_only_these_names(
            names_which_can_be_saved=["mlpwi"] + ([] if offload else ["decoder_layer_input"]),
            names_which_can_be_offloaded=["decoder_layer_input"] if offload else [],
            offload_src="device",
            offload_dst="pinned_host",
        )
        if use_policy
        else None
    )

    def loss(p, x):
      y, _, _ = fsdp_prefetch.apply_layers_with_fsdp_prefetch(
          nnx.merge(graphdef, p), x, length=length, mesh=mesh, config=config, remat_policy=policy
      )
      return (y * y).sum()

    def ref_loss(p, x):
      for i in range(length):
        x, _ = nnx.merge(graphdef, jax.tree.map(lambda v, i=i: v[i], p))(x)
      return (x * x).sum()

    with jax.set_mesh(mesh):
      p_sharded = jax.tree.map(lambda v: jax.device_put(v, PartitionSpec(None, "fsdp", None)), params)
      x = jax.device_put(x_np, PartitionSpec("fsdp", None))
      f = jax.jit(jax.grad(loss))
      grads = f(p_sharded, x)
      # The jaxpr, since CPU lowering does not keep host memory placement (device and host memory are the same).
      jaxpr = str(jax.make_jaxpr(jax.grad(loss))(p_sharded, x))
    return grads, jax.grad(ref_loss)(params, x_np), jaxpr

  def test_offloaded_inputs_match_reference_and_on_device(self):
    if jax.device_count() < 4:
      self.skipTest("Needs 4 devices.")
    # Cover both even (6 layers -> 4 middle layers, 2 full unroll=2 trips) and odd (7 layers -> 5 middle
    # layers, 2 trips + 1 peeled unroll=2 remainder step) lengths with `y_carry` prefetch.
    for length in (6, 7):
      with self.subTest(length=length):
        got, ref, jaxpr = self._grads("offload", length=length)
        for g, r in zip(jax.tree.leaves(got), jax.tree.leaves(ref)):
          np.testing.assert_allclose(np.asarray(g), np.asarray(r), rtol=1e-5, atol=1e-5)
        on_device, _, device_jaxpr = self._grads("device", length=length)
        for g, d in zip(jax.tree.leaves(got), jax.tree.leaves(on_device)):
          np.testing.assert_allclose(np.asarray(g), np.asarray(d), rtol=1e-6, atol=1e-6)
        # 4 device_puts: the host buffer for the middle layers' inputs, each input's move into it (one
        # dynamic_update_slice per layer in the forward loop body), the peeled H2D prefetch of layer
        # (length-2)'s input overlapping bwd(length-1), and each subsequent H2D prefetch of layer (k-1)'s
        # input overlapping bwd(k) in the backward loop body.
        # The per-layer remat does not offload a second copy of the input (which would add 2 per remat site).
        self.assertEqual(len(re.findall(r"= device_put\b", jaxpr)), 4, jaxpr)
        self.assertNotRegex(device_jaxpr, r"= device_put\b")

  def test_single_trip_loop_keeps_inputs_on_device(self):
    if jax.device_count() < 4:
      self.skipTest("Needs 4 devices.")
    # 5 layers: the middle layers' loop has 1 trip (XLA unrolls it into the parent computation, where
    # host copies break the FIFO ordering of FSDP collectives), so nothing is offloaded.
    got, ref, jaxpr = self._grads("offload", length=5)
    for g, r in zip(jax.tree.leaves(got), jax.tree.leaves(ref)):
      np.testing.assert_allclose(np.asarray(g), np.asarray(r), rtol=1e-5, atol=1e-5)
    self.assertNotRegex(jaxpr, r"= device_put\b")

  # PR coverage: `test_is_tpu_mesh` and `test_with_memory_kind_avoids_replicated_constraint_on_auto_and_mixed_meshes`.
  @pytest.mark.scheduled_only
  def test_offload_requires_custom_remat_policy_and_skips_non_tpu_rs_pin(self):
    if jax.device_count() < 4:
      self.skipTest("Needs 4 devices.")
    got_full, ref_full, jaxpr_full = self._grads("offload", length=6, remat_policy="full", defer=False, use_policy=False)
    for g, r in zip(jax.tree.leaves(got_full), jax.tree.leaves(ref_full)):
      np.testing.assert_allclose(np.asarray(g), np.asarray(r), rtol=1e-5, atol=1e-5)
    self.assertNotRegex(jaxpr_full, r"= device_put\b")

    pin_fn = fsdp_prefetch._pin_scatter_dim_major  # pylint: disable=protected-access
    with mock.patch.object(fsdp_prefetch, "_pin_scatter_dim_major", wraps=pin_fn) as pin_spy:
      _, _, jaxpr_custom = self._grads("offload", length=6, remat_policy="custom", defer=False)
    self.assertEqual(len(re.findall(r"= device_put\b", jaxpr_custom)), 4, jaxpr_custom)
    self.assertEqual(pin_spy.call_count, 0)

    with (
        mock.patch.object(fsdp_prefetch, "is_tpu_mesh", return_value=True),
        mock.patch.object(fsdp_prefetch, "_register_overlap_transform"),
        mock.patch.object(fsdp_prefetch, "_pin_scatter_dim_major", wraps=pin_fn) as pin_tpu_spy,
    ):
      self._grads("device", length=2, defer=False, use_policy=False)
    self.assertGreater(pin_tpu_spy.call_count, 0)

  def test_with_memory_kind_avoids_replicated_constraint_on_auto_and_mixed_meshes(self):
    def _placement_constraints(mlir_text: str) -> list[tuple[str, str | None]]:
      """Returns `(placement, operand_sdy_dims)` for each `annotate_device_placement` op."""
      constraints: dict[str, str] = {}
      found: list[tuple[str, str | None]] = []
      for line in mlir_text.splitlines():
        if "func.func " in line:
          constraints.clear()
          continue
        m_adp = re.search(
            r'@annotate_device_placement\((%[^\s,)]+)\).*?_xla_buffer_placement = "(pinned_host|device)"',
            line,
        )
        if m_adp:
          found.append((m_adp.group(2), constraints.get(m_adp.group(1))))
          continue
        m_wsc = re.match(r"\s*(%\S+)\s*=\s*sdy\.sharding_constraint\b.*?<[^,]+,\s*(\[[^\]]*\])>", line)
        if m_wsc:
          constraints[m_wsc.group(1)] = m_wsc.group(2)
          continue
        m_def = re.match(r"\s*(%[^\s:=]+)\s*=", line)
        if m_def:
          constraints.pop(m_def.group(1), None)
      return found

    def _roundtrip(mesh, in_pspec, wsc_pspec, platform):
      x_aval = jax.ShapeDtypeStruct((8, 16), jnp.bfloat16, sharding=NamedSharding(mesh, in_pspec))

      def fn(x):
        if wsc_pspec is not None:
          x = jax.lax.with_sharding_constraint(x, NamedSharding(mesh, wsc_pspec))
        buf = fsdp_prefetch._host_stack_buffer(x, 4)  # pylint: disable=protected-access
        buf = fsdp_prefetch._host_stack_write(buf, x, 0)  # pylint: disable=protected-access
        return fsdp_prefetch._host_stack_read(buf, 0)  # pylint: disable=protected-access

      with jax.sharding.use_abstract_mesh(mesh):
        mlir_text = jax.jit(fn).trace(x_aval).lower(lowering_platforms=(platform,)).as_text()
        jaxpr_text = str(jax.make_jaxpr(fn)(x_aval))
      return _placement_constraints(mlir_text), jaxpr_text

    auto_mesh = AbstractMesh((4,), ("expert",), axis_types=(AxisType.Auto,))
    mixed_mesh = AbstractMesh((2, 2), ("fsdp", "expert"), axis_types=(AxisType.Explicit, AxisType.Auto))
    explicit_mesh = _abstract_mesh((4,), ("expert",))
    empty_mesh = AbstractMesh((), ())

    for platform in ("cuda", "tpu"):
      with self.subTest(mode="auto", platform=platform):
        ops, jaxpr = _roundtrip(auto_mesh, PartitionSpec("expert", None), PartitionSpec("expert", None), platform)
        self.assertEqual([p for p, _ in ops], ["pinned_host", "pinned_host", "device"])
        for _, dims in ops:
          self.assertIsNone(dims, f"Unexpected sharding_constraint before annotate_device_placement: {ops}")
        self.assertIn("MemorySpace.Host", jaxpr)
        self.assertIn("MemorySpace.Device", jaxpr)

      with self.subTest(mode="mixed", platform=platform):
        ops, jaxpr = _roundtrip(mixed_mesh, PartitionSpec("expert", "fsdp"), PartitionSpec("expert", None), platform)
        self.assertEqual([p for p, _ in ops], ["pinned_host", "pinned_host", "device"])
        for _, dims in ops:
          self.assertIsNotNone(dims)
          self.assertIn('"fsdp"', dims)
          self.assertIn("{?}", dims)
          self.assertNotIn("{}", dims, f"Unexpected closed empty dim in mixed constraint: {ops}")
        self.assertIn("MemorySpace.Host", jaxpr)
        self.assertIn("MemorySpace.Device", jaxpr)

      with self.subTest(mode="explicit", platform=platform):
        ops, jaxpr = _roundtrip(explicit_mesh, PartitionSpec("expert", None), None, platform)
        self.assertEqual([p for p, _ in ops], ["pinned_host", "pinned_host", "device"])
        for _, dims in ops:
          self.assertEqual(dims, '[{}, {"expert"}, {}]')
        self.assertIn("memory_kind=pinned_host", jaxpr)
        self.assertIn("memory_kind=device", jaxpr)

      with self.subTest(mode="empty", platform=platform):
        ops, _ = _roundtrip(empty_mesh, PartitionSpec(), None, platform)
        self.assertEqual([p for p, _ in ops], ["pinned_host", "pinned_host", "device"])

    for label, mesh in (("auto", auto_mesh), ("explicit", explicit_mesh)):
      with self.subTest(invalid_kind=label), jax.sharding.use_abstract_mesh(mesh):
        x_aval = jax.ShapeDtypeStruct((8, 16), jnp.bfloat16, sharding=NamedSharding(mesh, PartitionSpec("expert", None)))
        with self.assertRaisesRegex(ValueError, "Unsupported memory kind"):
          jax.make_jaxpr(lambda x: fsdp_prefetch._with_memory_kind(x, "unpinned"))(x_aval)  # pylint: disable=protected-access

  def test_host_stack_buffer_prevents_cse_across_identical_shapes(self):
    def _parse_main_host_buffers(mlir_text: str):
      in_main = False
      allocs: dict[str, str] = {}
      bcasts: dict[str, str] = {}
      constraints: dict[str, tuple[str, str]] = {}
      host_bufs: list[tuple[str, str, str, str | None]] = []
      for line in mlir_text.splitlines():
        if re.match(r"\s*func\.func\s+(?:public\s+)?@main\b", line):
          in_main = True
          continue
        if in_main and re.match(r"\s*func\.func\b", line):
          break
        if not in_main:
          continue
        m_alloc = re.match(r"\s*(%\S+)\s*=\s*stablehlo\.custom_call\s+@AllocateBuffer\(\).*?->\s*(tensor<[^>]+>)", line)
        if m_alloc:
          allocs[m_alloc.group(1)] = m_alloc.group(2)
          continue
        m_bc = re.match(r"\s*(%\S+)\s*=\s*stablehlo\.broadcast_in_dim\s+(%[^\s,]+),\s*dims\s*=\s*\[\]", line)
        if m_bc:
          bcasts[m_bc.group(1)] = m_bc.group(2)
          continue
        m_wsc = re.match(r"\s*(%\S+)\s*=\s*sdy\.sharding_constraint\s+(%\S+)\s+<[^,]+,\s*(\[[^\]]*\])[^>]*>", line)
        if m_wsc:
          constraints[m_wsc.group(1)] = (m_wsc.group(2), m_wsc.group(3))
          continue
        m_adp = re.search(r'@annotate_device_placement\((%[^\s,)]+)\).*?_xla_buffer_placement = "pinned_host"', line)
        if m_adp:
          cur = m_adp.group(1)
          outer_dims = constraints[cur][1] if cur in constraints else None
          while cur in constraints:
            cur = constraints[cur][0]
          if cur in bcasts and bcasts[cur] in allocs:
            seed = bcasts[cur]
            host_bufs.append((cur, seed, allocs[seed], outer_dims))
      return allocs, host_bufs

    auto_mesh = AbstractMesh((4,), ("expert",), axis_types=(AxisType.Auto,))
    mixed_mesh = AbstractMesh((2, 2), ("fsdp", "expert"), axis_types=(AxisType.Explicit, AxisType.Auto))
    explicit_mesh = _abstract_mesh((4,), ("expert",))
    empty_mesh = AbstractMesh((), ())

    configs = [
        ("auto", auto_mesh, PartitionSpec("expert", None), PartitionSpec(None, None), PartitionSpec("expert", None)),
        ("mixed", mixed_mesh, PartitionSpec("expert", "fsdp"), PartitionSpec(None, None), PartitionSpec("expert", None)),
        ("explicit", explicit_mesh, PartitionSpec("expert", None), PartitionSpec(None, None), None),
        ("empty", empty_mesh, PartitionSpec(), PartitionSpec(), None),
    ]
    for platform in ("cuda", "tpu"):
      for mode, mesh, act_spec, meta_spec, wsc_spec in configs:
        with self.subTest(lowering=mode, platform=platform), jax.sharding.use_abstract_mesh(mesh):
          act_sds = jax.ShapeDtypeStruct((8, 16), jnp.bfloat16, sharding=NamedSharding(mesh, act_spec))
          f32_sds = jax.ShapeDtypeStruct((1, 8), jnp.float32, sharding=NamedSharding(mesh, meta_spec))
          s32_sds = jax.ShapeDtypeStruct((1, 8), jnp.int32, sharding=NamedSharding(mesh, meta_spec))
          bool_sds = jax.ShapeDtypeStruct((8, 16), jnp.bool_, sharding=NamedSharding(mesh, act_spec))
          inputs = (act_sds,) * 4 + (f32_sds,) * 2 + (s32_sds,) * 2 + (bool_sds,) * 2

          def fn(*xs, _mesh=mesh, _wsc=wsc_spec):
            if _wsc is not None:
              xs = tuple(
                  jax.lax.with_sharding_constraint(x, NamedSharding(_mesh, _wsc)) if i in (0, 1, 2, 3, 8, 9) else x
                  for i, x in enumerate(xs)
              )
            bufs = tuple(fsdp_prefetch._host_stack_buffer(x, 6) for x in xs)  # pylint: disable=protected-access
            return bufs

          mlir = jax.jit(fn).trace(*inputs).lower(lowering_platforms=(platform,)).as_text()
          allocs, host_bufs = _parse_main_host_buffers(mlir)
          self.assertEqual(len(allocs), 10, f"{mode}/{platform}: {allocs}")
          for ty in allocs.values():
            self.assertIn(ty, {"tensor<bf16>", "tensor<f32>", "tensor<i32>", "tensor<i1>"}, f"Non-scalar alloc: {ty}")
          self.assertEqual(len(host_bufs), 10, f"{mode}/{platform}: {host_bufs}")
          self.assertEqual(len({b for b, _, _, _ in host_bufs}), 10)
          self.assertEqual(len({s for _, s, _, _ in host_bufs}), 10)
          bf16_dims = [d for _, _, ty, d in host_bufs if ty == "tensor<bf16>"]
          self.assertEqual(len(bf16_dims), 4)
          for dims in bf16_dims:
            if mode == "auto":
              self.assertIsNone(dims)
            elif mode == "mixed":
              self.assertIsNotNone(dims)
              self.assertIn('"fsdp"', dims)
              self.assertIn("{?}", dims)
              self.assertNotIn("{}", dims)
            elif mode == "explicit":
              self.assertEqual(dims, '[{}, {"expert"}, {}]')

    if jax.device_count() < 4:
      return

    devs = jax.devices()[:4]
    rng = np.random.default_rng(0)
    x_nps = [rng.normal(size=(8, 16)).astype(np.float32) for _ in range(4)]
    s_nps = [rng.integers(-10, 10, size=(1, 8), dtype=np.int32) for _ in range(2)]
    p_nps = [(rng.random((8, 16)) > 0.5) for _ in range(2)]

    run_meshes = [
        (
            ShardMode.EXPLICIT.value,
            jax.make_mesh((4,), ("expert",), axis_types=(AxisType.Explicit,), devices=devs),
            PartitionSpec("expert", None),
        ),
        (
            ShardMode.AUTO.value,
            jax.make_mesh((4,), ("expert",), axis_types=(AxisType.Auto,), devices=devs),
            PartitionSpec("expert", None),
        ),
        (
            "mixed",
            jax.make_mesh((2, 2), ("fsdp", "expert"), axis_types=(AxisType.Explicit, AxisType.Auto), devices=devs),
            PartitionSpec("expert", "fsdp"),
        ),
    ]
    for label, mesh, act_spec in run_meshes:
      with self.subTest(parity=label), jax.set_mesh(mesh):
        act_sh = NamedSharding(mesh, act_spec)
        rep_sh = NamedSharding(mesh, PartitionSpec(None, None))
        xs = tuple(jax.device_put(jnp.asarray(a, jnp.bfloat16), act_sh) for a in x_nps)
        ss = tuple(jax.device_put(jnp.asarray(a, jnp.int32), rep_sh) for a in s_nps)
        ps = tuple(jax.device_put(jnp.asarray(a, jnp.bool_), act_sh) for a in p_nps)

        @jax.jit
        def roundtrip(acts, ints, preds):
          buf_a = tuple(fsdp_prefetch._host_stack_buffer(t, 6) for t in acts)  # pylint: disable=protected-access
          buf_s = tuple(fsdp_prefetch._host_stack_buffer(t, 6) for t in ints)  # pylint: disable=protected-access
          buf_p = tuple(fsdp_prefetch._host_stack_buffer(t, 6) for t in preds)  # pylint: disable=protected-access

          def body(carry, idx):
            ba, bs, bp = carry
            ba = tuple(
                fsdp_prefetch._host_stack_write(b, t + idx.astype(jnp.bfloat16) * (k + 1), idx)  # pylint: disable=protected-access
                for k, (b, t) in enumerate(zip(ba, acts))
            )
            bs = tuple(
                fsdp_prefetch._host_stack_write(b, t + idx * (k + 3), idx)  # pylint: disable=protected-access
                for k, (b, t) in enumerate(zip(bs, ints))
            )
            bp = tuple(
                fsdp_prefetch._host_stack_write(b, jnp.logical_xor(t, (idx % 2) == k), idx)  # pylint: disable=protected-access
                for k, (b, t) in enumerate(zip(bp, preds))
            )
            return (ba, bs, bp), None

          (buf_a, buf_s, buf_p), _ = jax.lax.scan(body, (buf_a, buf_s, buf_p), jnp.arange(6, dtype=jnp.int32), unroll=2)
          full_a = tuple(fsdp_prefetch._host_stack_read(b, 4) for b in buf_a)  # pylint: disable=protected-access
          # Partial-leaf reads matching batch_split reading a subtree or single leaf.
          sub_a = tuple(fsdp_prefetch._host_stack_read(b, 2) for b in (buf_a[1], buf_a[3]))  # pylint: disable=protected-access
          single_a = fsdp_prefetch._host_stack_read(buf_a[2], 5)  # pylint: disable=protected-access
          out_s = tuple(fsdp_prefetch._host_stack_read(b, 3) for b in buf_s)  # pylint: disable=protected-access
          out_p = tuple(fsdp_prefetch._host_stack_read(b, 1) for b in buf_p)  # pylint: disable=protected-access
          return full_a, sub_a, single_a, out_s, out_p

        full_a, sub_a, single_a, out_s, out_p = roundtrip(xs, ss, ps)
        for k in range(4):
          exp = np.asarray(jnp.asarray(x_nps[k], jnp.bfloat16) + jnp.bfloat16(4 * (k + 1)))
          np.testing.assert_array_equal(np.asarray(full_a[k]), exp)
        for got, k in zip(sub_a, (1, 3)):
          exp = np.asarray(jnp.asarray(x_nps[k], jnp.bfloat16) + jnp.bfloat16(2 * (k + 1)))
          np.testing.assert_array_equal(np.asarray(got), exp)
        np.testing.assert_array_equal(
            np.asarray(single_a), np.asarray(jnp.asarray(x_nps[2], jnp.bfloat16) + jnp.bfloat16(15))
        )
        for k in range(2):
          np.testing.assert_array_equal(np.asarray(out_s[k]), s_nps[k] + 3 * (k + 3))
          np.testing.assert_array_equal(np.asarray(out_p[k]), np.logical_xor(p_nps[k], 1 == k))

    # Short PartitionSpec on 3D tensor, shard_map(check_vma=True), and SingleDeviceSharding.
    exp_mesh = jax.make_mesh((4,), ("expert",), axis_types=(AxisType.Explicit,), devices=devs)
    with jax.set_mesh(exp_mesh):
      x3 = jax.device_put(
          jnp.arange(128, dtype=jnp.bfloat16).reshape(4, 4, 8), NamedSharding(exp_mesh, PartitionSpec("expert"))
      )
      b3_shape = jax.eval_shape(lambda t: fsdp_prefetch._host_stack_buffer(t, 4), x3)  # pylint: disable=protected-access
      self.assertEqual(b3_shape.shape, (4, 4, 4, 8))
      got3 = jax.jit(
          lambda t: fsdp_prefetch._host_stack_read(  # pylint: disable=protected-access
              fsdp_prefetch._host_stack_write(fsdp_prefetch._host_stack_buffer(t, 4), t, 2), 2  # pylint: disable=protected-access
          )
      )(x3)
      np.testing.assert_array_equal(np.asarray(got3), np.asarray(x3))

      @jax.shard_map(
          mesh=exp_mesh, in_specs=PartitionSpec("expert", None), out_specs=PartitionSpec("expert", None), check_vma=True
      )
      def sm_fn(t):
        b = fsdp_prefetch._host_stack_buffer(t, 4)  # pylint: disable=protected-access
        return fsdp_prefetch._host_stack_read(fsdp_prefetch._host_stack_write(b, t, 1), 1)  # pylint: disable=protected-access

      x2 = jax.device_put(jnp.asarray(x_nps[0], jnp.bfloat16), NamedSharding(exp_mesh, PartitionSpec("expert", None)))
      np.testing.assert_array_equal(np.asarray(jax.jit(sm_fn)(x2)), np.asarray(x2))

    x_single = jax.device_put(jnp.asarray(x_nps[0], jnp.bfloat16), jax.sharding.SingleDeviceSharding(devs[0]))
    got_single = jax.jit(
        lambda t: fsdp_prefetch._host_stack_read(  # pylint: disable=protected-access
            fsdp_prefetch._host_stack_write(fsdp_prefetch._host_stack_buffer(t, 4), t, 1), 1  # pylint: disable=protected-access
        )
    )(x_single)
    np.testing.assert_array_equal(np.asarray(got_single), np.asarray(x_single))

  @pytest.mark.gpu_only
  def test_host_stack_buffer_compiles_without_host_to_host_copies_gpu(self):
    if not jax.local_devices() or jax.local_devices()[0].platform != "gpu":
      self.skipTest("Requires GPU")
    devs = np.array(jax.devices()[:4] if jax.device_count() >= 4 else jax.devices())
    self._assert_host_stack_buffers_compile_without_host_copies(devs)

  @pytest.mark.tpu_only
  def test_host_stack_buffer_compiles_without_host_to_host_copies_tpu(self):
    from jax.experimental import topologies  # pylint: disable=import-outside-toplevel

    devs = np.array(topologies.get_topology_desc(platform="tpu", topology_name="v6e:2x2").devices)
    self._assert_host_stack_buffers_compile_without_host_copies(devs)

  def _assert_host_stack_buffers_compile_without_host_copies(self, devs):
    """Compiles identical-shape host stacks and checks distinct S(5) allocations with no S(5) copies."""

    n_devs = devs.size
    mesh_cases = [
        (
            "auto",
            Mesh(devs, ("expert",), axis_types=(AxisType.Auto,)),
            PartitionSpec("expert", None),
            (32 * n_devs, 256),
            True,
        ),
        (
            "explicit",
            Mesh(devs, ("expert",), axis_types=(AxisType.Explicit,)),
            PartitionSpec("expert", None),
            (32 * n_devs, 256),
            False,
        ),
    ]
    if n_devs == 4:
      mesh_cases.append(
          (
              "mixed",
              Mesh(devs.reshape(2, 2), ("fsdp", "expert"), axis_types=(AxisType.Explicit, AxisType.Auto)),
              PartitionSpec("expert", "fsdp"),
              (64, 512),
              True,
          )
      )
    for mode, mesh, act_spec, act_shape, add_wsc in mesh_cases:
      with self.subTest(mode=mode):
        act_sh = NamedSharding(mesh, act_spec)
        wsc_sh = NamedSharding(mesh, PartitionSpec("expert", None))
        meta_sh = NamedSharding(mesh, PartitionSpec(None, None))
        act_sds = jax.ShapeDtypeStruct(act_shape, jnp.bfloat16, sharding=act_sh)
        s32_sds = jax.ShapeDtypeStruct((1, 64), jnp.int32, sharding=meta_sh)
        f32_sds = jax.ShapeDtypeStruct((1, 64), jnp.float32, sharding=meta_sh)

        def fn(a0, a1, a2, a3, i0, i1, f0, f1, _add_wsc=add_wsc, _wsc_sh=wsc_sh):
          acts = (a0, a1, a2, a3)
          if _add_wsc:
            acts = tuple(jax.lax.with_sharding_constraint(t, _wsc_sh) for t in acts)
          buf_a = tuple(fsdp_prefetch._host_stack_buffer(t, 6) for t in acts)  # pylint: disable=protected-access
          buf_i = tuple(fsdp_prefetch._host_stack_buffer(t, 6) for t in (i0, i1))  # pylint: disable=protected-access
          buf_f = tuple(fsdp_prefetch._host_stack_buffer(t, 6) for t in (f0, f1))  # pylint: disable=protected-access

          def body(carry, idx):
            ts, ba, bi, bf = carry
            ts2 = tuple(t + idx.astype(jnp.bfloat16) * (k + 1) for k, t in enumerate(ts))
            if _add_wsc:
              ts2 = tuple(jax.lax.with_sharding_constraint(t, _wsc_sh) for t in ts2)
            ba2 = tuple(fsdp_prefetch._host_stack_write(b, t, idx) for b, t in zip(ba, ts2))  # pylint: disable=protected-access
            bi2 = tuple(fsdp_prefetch._host_stack_write(b, t + idx, idx) for b, t in zip(bi, (i0, i1)))  # pylint: disable=protected-access
            bf2 = tuple(fsdp_prefetch._host_stack_write(b, t + idx.astype(jnp.float32), idx) for b, t in zip(bf, (f0, f1)))  # pylint: disable=protected-access
            return (ts2, ba2, bi2, bf2), None

          (ts_end, buf_a, buf_i, buf_f), _ = jax.lax.scan(
              body, (acts, buf_a, buf_i, buf_f), jnp.arange(6, dtype=jnp.int32), unroll=2
          )

          def bwd(acc, idx):
            ra = [fsdp_prefetch._host_stack_read(b, idx) for b in buf_a]  # pylint: disable=protected-access
            ri = [fsdp_prefetch._host_stack_read(b, idx).sum() for b in buf_i]  # pylint: disable=protected-access
            rf = [fsdp_prefetch._host_stack_read(b, idx).sum() for b in buf_f]  # pylint: disable=protected-access
            return (
                acc
                + ra[0]
                + ra[1]
                + ra[2]
                + ra[3]
                + (ri[0] + ri[1]).astype(jnp.bfloat16)
                + (rf[0] + rf[1]).astype(jnp.bfloat16),
                None,
            )

          out, _ = jax.lax.scan(bwd, ts_end[0], jnp.arange(5, -1, -1, dtype=jnp.int32), unroll=2)
          return out

        in_sh = (act_sh,) * 4 + (meta_sh,) * 4
        with jax.set_mesh(mesh):
          hlo = (
              jax.jit(fn, in_shardings=in_sh, out_shardings=act_sh)
              .lower(act_sds, act_sds, act_sds, act_sds, s32_sds, s32_sds, f32_sds, f32_sds)
              .compile()
              .as_text()
          )
        s5_allocs = [ln.strip() for ln in hlo.splitlines() if "AllocateBuffer" in ln and "S(5)" in ln]
        s5_copies = [ln.strip() for ln in hlo.splitlines() if re.search(r"S\(5\)[^\n]*\bcopy\(", ln)]
        bf16_allocs = [ln for ln in s5_allocs if "bf16[6,32,256]" in ln]
        s32_allocs = [ln for ln in s5_allocs if "s32[6,1,64]" in ln]
        f32_allocs = [ln for ln in s5_allocs if "f32[6,1,64]" in ln]
        self.assertEqual(len(bf16_allocs), 4, s5_allocs)
        self.assertEqual(len(s32_allocs), 2, s5_allocs)
        self.assertEqual(len(f32_allocs), 2, s5_allocs)
        self.assertEqual(s5_copies, [], f"Unexpected S(5) copies: {s5_copies}")


class FsdpPrefetchContextParallelPipelineTest(unittest.TestCase):
  """The prefetch pipeline on an FSDP x context mesh (sequence-sharded activations) matches a plain loop."""

  def _grads(self, length, shard_mode, defer=False, remat_policy=None, decoder_layer_input="device"):
    """(pipeline gradients, reference gradients) for a stack of `length` toy layers on a 2 x 2 mesh."""
    axis_type = AxisType.Explicit if shard_mode == ShardMode.EXPLICIT else AxisType.Auto
    mesh = jax.make_mesh((2, 2), ("fsdp", "context"), axis_types=(axis_type,) * 2, devices=jax.devices()[:4])
    dim, batch, seq = 8, 4, 8
    layers = [_ToyLayer(dim, nnx.Rngs(params=i)) for i in range(length)]
    graphdef = nnx.graphdef(layers[0])
    params = jax.tree.map(lambda *xs: jnp.stack(xs), *[nnx.state(l, nnx.Param) for l in layers])
    x_np = np.random.default_rng(0).standard_normal((batch, seq, dim)).astype(np.float32)
    config = types.SimpleNamespace(
        param_scan_axis=0,
        shard_mode=shard_mode,
        debug_sharding=False,
        prefetch_fsdp_defer_grad_reduce_scatter=defer,
        decoder_layer_input=decoder_layer_input,
    )

    def loss(p, x):
      y, _, _ = fsdp_prefetch.apply_layers_with_fsdp_prefetch(
          nnx.merge(graphdef, p), x, length=length, mesh=mesh, config=config, remat_policy=remat_policy
      )
      return (y * y).sum()

    def ref_loss(p, x):
      for i in range(length):
        x, _ = nnx.merge(graphdef, jax.tree.map(lambda v, i=i: v[i], p))(x)
      return (x * x).sum()

    with jax.set_mesh(mesh):
      # Weights co-sharded over ('fsdp', 'context') as under context parallelism; the batch is
      # sharded over 'fsdp' and the sequence over 'context'.
      w_sharding = NamedSharding(mesh, PartitionSpec(None, ("fsdp", "context"), None))
      p_sharded = jax.tree.map(lambda v: jax.device_put(v, w_sharding), params)
      x = jax.device_put(x_np, NamedSharding(mesh, PartitionSpec("fsdp", "context", None)))
      grads = jax.jit(jax.grad(loss))(p_sharded, x)
    return grads, jax.grad(ref_loss)(params, x_np)

  def _assert_parity(self, length, shard_mode, **kwargs):
    got, ref = self._grads(length, shard_mode, **kwargs)
    for g, r in zip(jax.tree.leaves(got), jax.tree.leaves(ref)):
      np.testing.assert_allclose(np.asarray(g), np.asarray(r), rtol=1e-5, atol=1e-5)
      if shard_mode == ShardMode.EXPLICIT:
        # The reduce-scattered gradient keeps the weight's ('fsdp', 'context') sharding.
        self.assertEqual(tuple(g.sharding.spec.partitions), (None, ("fsdp", "context"), None))

  def test_matches_reference_across_layer_counts_and_shard_modes(self):
    if jax.device_count() < 4:
      self.skipTest("Needs 4 devices.")
    # 1 layer: no loop; 3 layers: single-trip loops; 6 layers: two-trip unroll=2 loops in both passes.
    for length in (1, 3, 6):
      for shard_mode, defer in ((ShardMode.EXPLICIT, False), (ShardMode.EXPLICIT, True), (ShardMode.AUTO, False)):
        with self.subTest(length=length, shard_mode=shard_mode, defer=defer):
          self._assert_parity(length, shard_mode, defer=defer)

  def test_matches_reference_with_saved_residuals(self):
    if jax.device_count() < 4:
      self.skipTest("Needs 4 devices.")
    # The remat policy saves the sequence-sharded hidden activation of every layer.
    policy = jax.checkpoint_policies.save_only_these_names("mlpwi")
    self._assert_parity(6, ShardMode.EXPLICIT, defer=True, remat_policy=policy)

  def test_matches_reference_with_offloaded_layer_inputs(self):
    if jax.device_count() < 4:
      self.skipTest("Needs 4 devices.")
    policy = jax.checkpoint_policies.save_and_offload_only_these_names(
        names_which_can_be_saved=["mlpwi"],
        names_which_can_be_offloaded=["decoder_layer_input"],
        offload_src="device",
        offload_dst="pinned_host",
    )
    self._assert_parity(6, ShardMode.EXPLICIT, defer=True, remat_policy=policy, decoder_layer_input="offload")


class _ToySubLayer(nnx.Module):
  """tanh(x @ kernel) (+ bias): a sub-layer of `_ToyBlock`."""

  def __init__(self, dim, rngs, bias=False):
    self.kernel = nnx.Param(jax.random.normal(rngs.params(), (dim, dim)) / dim**0.5)
    self.has_bias = bias
    self.bias = nnx.Param(0.1 * jax.random.normal(rngs.params(), (dim,)) if bias else jnp.zeros((0,)))

  def __call__(self, x):
    x = ad_checkpoint.checkpoint_name(x, "decoder_layer_input")
    y = ad_checkpoint.checkpoint_name(jnp.tanh(x @ self.kernel[...]), "mlpwi")
    return (y + self.bias[...] if self.has_bias else y), None


class _ToyBlock(nnx.Module):
  """An inhomogeneous block: `num_a` identical sub-layers, then one with a bias (2 sub-layer groups)."""

  def __init__(self, num_a, dim, rngs):
    self.sub_names = tuple(f"a{i}" for i in range(num_a)) + ("b",)
    for i in range(num_a):
      setattr(self, f"a{i}", _ToySubLayer(dim, rngs))
    self.b = _ToySubLayer(dim, rngs, bias=True)

  def prefetch_sublayer_names(self):
    return self.sub_names

  def __call__(self, x):
    for name in self.sub_names:
      x, _ = getattr(self, name)(x)
    return x, None


class FsdpPrefetchInhomogeneousDeferredTest(unittest.TestCase):
  """Per-sub-layer prefetch of inhomogeneous blocks with deferred dW reduce-scatters on CPU devices."""

  def _grads(self, num_blocks, num_a, defer, decoder_layer_input="device", dcn_dp=None, two_stage_dcn=True):
    """(gradients of the prefetch pipeline, reference gradients, lowered HLO) for a toy block stack.

    With `dcn_dp`, runs on a (data=2, fsdp=2) mesh whose `data` axis is treated as spanning slices
    (DCN) when `dcn_dp` > 1, which switches the deferred reduction to two stages.
    """
    if dcn_dp is None:
      mesh = jax.make_mesh((4,), ("fsdp",), axis_types=(AxisType.Explicit,), devices=jax.devices()[:4])
      batch_spec = PartitionSpec("fsdp", None)
    else:
      mesh = jax.make_mesh(
          (2, 2), ("data", "fsdp"), axis_types=(AxisType.Explicit, AxisType.Explicit), devices=jax.devices()[:4]
      )
      batch_spec = PartitionSpec(("data", "fsdp"), None)
    dim, batch = 4, 4
    blocks = [_ToyBlock(num_a, dim, nnx.Rngs(params=b)) for b in range(num_blocks)]
    graphdef = nnx.graphdef(blocks[0])
    params = jax.tree.map(lambda *xs: jnp.stack(xs), *[nnx.state(b, nnx.Param) for b in blocks])
    x_np = np.random.default_rng(0).standard_normal((batch, dim)).astype(np.float32)
    config = types.SimpleNamespace(
        param_scan_axis=0,
        shard_mode=ShardMode.EXPLICIT,
        debug_sharding=False,
        prefetch_fsdp_defer_grad_reduce_scatter=defer,
        decoder_layer_input=decoder_layer_input,
        dcn_data_parallelism=dcn_dp or 1,
        prefetch_fsdp_two_stage_dcn=two_stage_dcn,
    )
    offload = decoder_layer_input == "offload"
    policy = jax.checkpoint_policies.save_and_offload_only_these_names(
        names_which_can_be_saved=["mlpwi"] + ([] if offload else ["decoder_layer_input"]),
        names_which_can_be_offloaded=["decoder_layer_input"] if offload else [],
        offload_src="device",
        offload_dst="pinned_host",
    )

    def loss(p, x):
      layers = nnx.merge(graphdef, p)
      stages = fsdp_prefetch_inhomogeneous.sublayer_stages(layers)
      y, _, _ = fsdp_prefetch_inhomogeneous.apply_layers_with_fsdp_prefetch(
          layers, stages, x, length=num_blocks, mesh=mesh, config=config, remat_policy=policy
      )
      return (y * y).sum()

    def ref_loss(p, x):
      for b in range(num_blocks):
        x, _ = nnx.merge(graphdef, jax.tree.map(lambda v, b=b: v[b], p))(x)
      return (x * x).sum()

    with jax.set_mesh(mesh):
      # Kernels are FSDP-sharded on their input dimension; biases are replicated (untagged gradients).
      p_sharded = jax.tree.map(
          lambda v: jax.device_put(v, PartitionSpec(None, "fsdp", None) if v.ndim == 3 else PartitionSpec()), params
      )
      x = jax.device_put(x_np, batch_spec)
      f = jax.jit(jax.grad(loss))
      grads = f(p_sharded, x)
      hlo = f.lower(p_sharded, x).as_text()
    return grads, jax.jit(jax.grad(ref_loss))(params, x_np), hlo

  def _assert_matches_reference(self, num_blocks, num_a):
    """Asserts deferred gradients match an unsharded reference and the non-deferred pipeline."""
    if jax.device_count() < 4:
      self.skipTest("Needs 4 devices.")
    grads, ref, hlo = self._grads(num_blocks, num_a, defer=True)
    for got, want in zip(jax.tree.leaves(grads), jax.tree.leaves(ref)):
      np.testing.assert_allclose(np.asarray(got), np.asarray(want), rtol=1e-5, atol=1e-5)
    # The kernel gradients are reduce-scattered by the deferred reduce-scatter.
    self.assertIn("stablehlo.reduce_scatter", hlo)
    # Deferral only reorders the reduce-scatters: same gradients as without it.
    no_defer, _, _ = self._grads(num_blocks, num_a, defer=False)
    for got, want in zip(jax.tree.leaves(grads), jax.tree.leaves(no_defer)):
      np.testing.assert_allclose(np.asarray(got), np.asarray(want), rtol=1e-6, atol=1e-6)

  def test_three_sublayer_group(self):
    # Groups [a0, a1, a2] (entry, same-group and exit steps) and [b] (entry is exit).
    self._assert_matches_reference(num_blocks=3, num_a=3)

  def test_one_block(self):
    # The first block step's placeholder flush targets the sub-layer whose deferred dW is flushed last.
    self._assert_matches_reference(num_blocks=1, num_a=3)

  def test_group_sizes(self):
    # 1 (entry is exit), 2 (entry and exit) and 5 (unrolled same-group steps) identical sub-layers.
    for num_a in (1, 2, 5):
      with self.subTest(num_a=num_a):
        self._assert_matches_reference(num_blocks=2, num_a=num_a)

  def test_offloaded_sublayer_inputs_match_reference(self):
    if jax.device_count() < 4:
      self.skipTest("Needs 4 devices.")
    # Cover single-block wrap-around (1, 3), single-sublayer group (2, 1), 2-sublayer group (2, 2),
    # 3-block non-zero cross-block index (3, 3), and unrolled same-group with odd remainder (2, 5).
    for num_blocks, num_a in ((1, 3), (2, 1), (2, 2), (3, 3), (2, 5)):
      for defer in (False, True):
        with self.subTest(num_blocks=num_blocks, num_a=num_a, defer=defer):
          got, ref, _ = self._grads(num_blocks=num_blocks, num_a=num_a, defer=defer, decoder_layer_input="offload")
          for g, r in zip(jax.tree.leaves(got), jax.tree.leaves(ref)):
            np.testing.assert_allclose(np.asarray(g), np.asarray(r), rtol=1e-5, atol=1e-5)
          on_device, _, _ = self._grads(num_blocks=num_blocks, num_a=num_a, defer=defer, decoder_layer_input="device")
          for g, d in zip(jax.tree.leaves(got), jax.tree.leaves(on_device)):
            np.testing.assert_allclose(np.asarray(g), np.asarray(d), rtol=1e-6, atol=1e-6)

  def test_two_stage_dcn_matches_reference(self):
    """2-stage DCN reduction (`RS_ICI(j+1)` + `AR_DCN(j+2)`) across group and block boundaries."""
    if jax.device_count() < 4:
      self.skipTest("Needs 4 devices.")
    # (blocks, num_a): one block, group sizes 1 / 2 (no same-group scan), 3 (only the peeled step),
    # 5 (peeled step + unrolled same-group scan), and three blocks.
    for num_blocks, num_a in ((1, 3), (2, 1), (2, 2), (2, 3), (2, 5), (3, 3)):
      with self.subTest(num_blocks=num_blocks, num_a=num_a):
        got, ref, hlo = self._grads(num_blocks, num_a, defer=True, dcn_dp=2)
        for g, r in zip(jax.tree.leaves(got), jax.tree.leaves(ref)):
          np.testing.assert_allclose(np.asarray(g), np.asarray(r), rtol=1e-5, atol=1e-5)
        # The DCN stage is a separate all-reduce over `data` after the ICI reduce-scatter.
        self.assertIn("stablehlo.reduce_scatter", hlo)
        self.assertIn("stablehlo.all_reduce", hlo)
        if (num_blocks, num_a) in ((2, 5), (3, 3)):
          one_stage, _, _ = self._grads(num_blocks, num_a, defer=True, dcn_dp=1)
          for g, o in zip(jax.tree.leaves(got), jax.tree.leaves(one_stage)):
            np.testing.assert_allclose(np.asarray(g), np.asarray(o), rtol=1e-6, atol=1e-6)
    for num_blocks, num_a in ((3, 3), (2, 5)):
      with self.subTest(offload=True, num_blocks=num_blocks, num_a=num_a):
        got, ref, _ = self._grads(num_blocks, num_a, defer=True, decoder_layer_input="offload", dcn_dp=2)
        for g, r in zip(jax.tree.leaves(got), jax.tree.leaves(ref)):
          np.testing.assert_allclose(np.asarray(g), np.asarray(r), rtol=1e-5, atol=1e-5)

  def test_two_stage_dcn_opt_out_flag_and_single_slice_hlo_parity(self):
    """Single-slice HLO is unchanged, and `prefetch_fsdp_two_stage_dcn=False` falls back to 1-stage."""
    if jax.device_count() < 4:
      self.skipTest("Needs 4 devices.")
    _, _, hlo_dcn1_on = self._grads(2, 5, defer=True, dcn_dp=1, two_stage_dcn=True)
    _, _, hlo_dcn1_off = self._grads(2, 5, defer=True, dcn_dp=1, two_stage_dcn=False)
    self.assertEqual(hlo_dcn1_on, hlo_dcn1_off)

    with mock.patch.object(
        fsdp_prefetch, "_explicit_fsdp_dcn_all_reduce", wraps=fsdp_prefetch._explicit_fsdp_dcn_all_reduce  # pylint: disable=protected-access
    ) as dcn_ar_on:
      self._grads(2, 3, defer=True, dcn_dp=2, two_stage_dcn=True)
    self.assertGreater(dcn_ar_on.call_count, 0)

    with mock.patch.object(
        fsdp_prefetch, "_explicit_fsdp_dcn_all_reduce", wraps=fsdp_prefetch._explicit_fsdp_dcn_all_reduce  # pylint: disable=protected-access
    ) as dcn_ar_off:
      got_opt_out, ref, hlo_opt_out = self._grads(2, 5, defer=True, dcn_dp=2, two_stage_dcn=False)
    self.assertEqual(dcn_ar_off.call_count, 0)
    self.assertEqual(hlo_opt_out, hlo_dcn1_off)
    for g, r in zip(jax.tree.leaves(got_opt_out), jax.tree.leaves(ref)):
      np.testing.assert_allclose(np.asarray(g), np.asarray(r), rtol=1e-5, atol=1e-5)


class FsdpPrefetchInhomogeneousContextParallelTest(unittest.TestCase):
  """Per-sub-layer prefetch of inhomogeneous blocks on an FSDP x context mesh matches a plain loop."""

  def _grads(self, kernel_spec, defer):
    """(pipeline gradients, reference gradients) for 2 toy blocks with sequence-sharded activations."""
    mesh = jax.make_mesh((2, 2), ("fsdp", "context"), axis_types=(AxisType.Explicit,) * 2, devices=jax.devices()[:4])
    num_blocks, num_a, dim, batch, seq = 2, 3, 8, 4, 8
    blocks = [_ToyBlock(num_a, dim, nnx.Rngs(params=b)) for b in range(num_blocks)]
    graphdef = nnx.graphdef(blocks[0])
    params = jax.tree.map(lambda *xs: jnp.stack(xs), *[nnx.state(b, nnx.Param) for b in blocks])
    x_np = np.random.default_rng(0).standard_normal((batch, seq, dim)).astype(np.float32)
    config = types.SimpleNamespace(
        param_scan_axis=0,
        shard_mode=ShardMode.EXPLICIT,
        debug_sharding=False,
        prefetch_fsdp_defer_grad_reduce_scatter=defer,
        decoder_layer_input="device",
    )
    policy = jax.checkpoint_policies.save_only_these_names("mlpwi", "decoder_layer_input")

    def loss(p, x):
      layers = nnx.merge(graphdef, p)
      stages = fsdp_prefetch_inhomogeneous.sublayer_stages(layers)
      y, _, _ = fsdp_prefetch_inhomogeneous.apply_layers_with_fsdp_prefetch(
          layers, stages, x, length=num_blocks, mesh=mesh, config=config, remat_policy=policy
      )
      return (y * y).sum()

    def ref_loss(p, x):
      for b in range(num_blocks):
        x, _ = nnx.merge(graphdef, jax.tree.map(lambda v, b=b: v[b], p))(x)
      return (x * x).sum()

    with jax.set_mesh(mesh):
      # Batch over 'fsdp' and sequence over 'context'; kernels sharded on their input dimension.
      p_sharded = jax.tree.map(lambda v: jax.device_put(v, kernel_spec if v.ndim == 3 else PartitionSpec()), params)
      x = jax.device_put(x_np, PartitionSpec("fsdp", "context", None))
      grads = jax.jit(jax.grad(loss))(p_sharded, x)
    return grads, jax.grad(ref_loss)(params, x_np)

  def test_matches_reference(self):
    if jax.device_count() < 4:
      self.skipTest("Needs 4 devices.")
    # Kernels co-sharded over ('fsdp', 'context'), and sharded over 'fsdp' only (gradients are then
    # reduce-scattered over 'fsdp' and summed over 'context').
    for kernel_spec in (PartitionSpec(None, ("fsdp", "context"), None), PartitionSpec(None, "fsdp", None)):
      for defer in (False, True):
        with self.subTest(kernel_spec=kernel_spec, defer=defer):
          got, ref = self._grads(kernel_spec, defer)
          for g, r in zip(jax.tree.leaves(got), jax.tree.leaves(ref)):
            np.testing.assert_allclose(np.asarray(g), np.asarray(r), rtol=1e-5, atol=1e-5)

  def test_two_stage_dcn_with_context_parallelism(self):
    """2-stage DCN pipelining works alongside intra-slice context parallelism (`data x fsdp x context`)."""
    num_blocks, num_a, dim, batch, seq = 2, 3, 8, 8, 8
    blocks = [_ToyBlock(num_a, dim, nnx.Rngs(params=b)) for b in range(num_blocks)]
    graphdef = nnx.graphdef(blocks[0])
    params = jax.tree.map(lambda *xs: jnp.stack(xs), *[nnx.state(b, nnx.Param) for b in blocks])
    config = types.SimpleNamespace(
        param_scan_axis=0,
        shard_mode=ShardMode.EXPLICIT,
        debug_sharding=False,
        prefetch_fsdp_defer_grad_reduce_scatter=True,
        prefetch_fsdp_two_stage_dcn=True,
        dcn_data_parallelism=2,
        decoder_layer_input="device",
    )
    policy = jax.checkpoint_policies.save_only_these_names("mlpwi", "decoder_layer_input")
    abstract_mesh = _abstract_mesh((2, 2, 2), ("data", "fsdp", "context"))

    for kernel_spec in (PartitionSpec(None, ("fsdp", "context"), None), PartitionSpec(None, "fsdp", None)):
      with self.subTest(kernel_spec=kernel_spec):
        p_aval = jax.tree.map(
            lambda v, ks=kernel_spec: jax.ShapeDtypeStruct(
                v.shape, v.dtype, sharding=NamedSharding(abstract_mesh, ks if v.ndim == 3 else PartitionSpec())
            ),
            params,
        )
        x_aval = jax.ShapeDtypeStruct(
            (batch, seq, dim),
            jnp.float32,
            sharding=NamedSharding(abstract_mesh, PartitionSpec(("data", "fsdp"), "context", None)),
        )

        def loss_fn(p, x):
          layers = nnx.merge(graphdef, p)
          stages = fsdp_prefetch_inhomogeneous.sublayer_stages(layers)
          y, _, _ = fsdp_prefetch_inhomogeneous.apply_layers_with_fsdp_prefetch(
              layers, stages, x, length=num_blocks, mesh=abstract_mesh, config=config, remat_policy=policy
          )
          return (y * y).sum()

        with (
            jax.sharding.use_abstract_mesh(abstract_mesh),
            mock.patch.object(
                fsdp_prefetch, "_explicit_fsdp_dcn_all_reduce", wraps=fsdp_prefetch._explicit_fsdp_dcn_all_reduce  # pylint: disable=protected-access
            ) as dcn_ar,
        ):
          hlo = jax.jit(jax.grad(loss_fn)).trace(p_aval, x_aval).lower(lowering_platforms=("cpu",)).as_text()
        self.assertGreater(dcn_ar.call_count, 0)
        self.assertIn("stablehlo.reduce_scatter", hlo)
        self.assertIn("stablehlo.all_reduce", hlo)

        if jax.device_count() >= 8:
          phys_mesh = jax.make_mesh(
              (2, 2, 2), ("data", "fsdp", "context"), axis_types=(AxisType.Explicit,) * 3, devices=jax.devices()[:8]
          )
          x_np = np.random.default_rng(7).standard_normal((batch, seq, dim)).astype(np.float32)

          def phys_loss(p, x, m=phys_mesh):
            layers = nnx.merge(graphdef, p)
            stages = fsdp_prefetch_inhomogeneous.sublayer_stages(layers)
            y, _, _ = fsdp_prefetch_inhomogeneous.apply_layers_with_fsdp_prefetch(
                layers, stages, x, length=num_blocks, mesh=m, config=config, remat_policy=policy
            )
            return (y * y).sum()

          def ref_loss(p, x):
            for b in range(num_blocks):
              x, _ = nnx.merge(graphdef, jax.tree.map(lambda v, b=b: v[b], p))(x)
            return (x * x).sum()

          with jax.set_mesh(phys_mesh):
            p_sharded = jax.tree.map(
                lambda v, ks=kernel_spec: jax.device_put(v, ks if v.ndim == 3 else PartitionSpec()), params
            )
            x_sharded = jax.device_put(x_np, PartitionSpec(("data", "fsdp"), "context", None))
            got = jax.jit(jax.grad(phys_loss))(p_sharded, x_sharded)
          ref = jax.grad(ref_loss)(params, x_np)
          for g, r in zip(jax.tree.leaves(got), jax.tree.leaves(ref)):
            np.testing.assert_allclose(np.asarray(g), np.asarray(r), rtol=1e-5, atol=1e-5)


class _ToyQuantLayer(nnx.Module):
  """Two-projection layer `(x @ w1) @ w2` with non-square weights for Qwix interception tests."""

  def __init__(self, dim, hidden_dim, rngs):
    self.w1 = nnx.Param(jax.random.normal(rngs.params(), (dim, hidden_dim)) / dim**0.5)
    self.w2 = nnx.Param(jax.random.normal(rngs.params(), (hidden_dim, dim)) / hidden_dim**0.5)

  def __call__(self, x):
    x = ad_checkpoint.checkpoint_name(x, "decoder_layer_input")
    h = ad_checkpoint.checkpoint_name(jnp.tanh(jnp.einsum("bd,dh->bh", x, self.w1[...])), "mlpwi")
    return jnp.einsum("bh,hd->bd", h, self.w2[...]), None


class _ToyQuantModel(nnx.Module):
  """Root module wrapped by `qwix.quantize_model`, which deactivates interception when `__call__` returns."""

  def __init__(self, length, dim, hidden_dim):
    @nnx.split_rngs(splits=length)
    @nnx.vmap(in_axes=(0,), out_axes=0)
    def make_layers(rngs):
      return _ToyQuantLayer(dim, hidden_dim, rngs)

    self.layers = make_layers(nnx.Rngs(params=0))
    self.length = length

  def __call__(self, x, *, mesh=None, config=None, remat_policy=None, prefetch=True):
    if not prefetch or mesh is None:
      graphdef, params, state = nnx.split(self.layers, nnx.Param, ...)
      for i in range(self.length):
        layer = nnx.merge(
            graphdef,
            jax.tree.map(lambda v, i=i: v[i], params),
            jax.tree.map(lambda v, i=i: v[i], state),
        )
        x, _ = layer(x)
      return x
    y, _, _ = fsdp_prefetch.apply_layers_with_fsdp_prefetch(
        self.layers, x, length=self.length, mesh=mesh, config=config, remat_policy=remat_policy
    )
    return y


class FsdpPrefetchQwixQuantizationTest(unittest.TestCase):
  """`custom_vjp` backward pass preserves Qwix quantization traced during the root module's `__call__`."""

  def test_rejects_explicit_sharding_when_qwix_lacks_explicit_sharding_support(self):
    import qwix  # pylint: disable=import-outside-toplevel
    from maxtext.configs import pyconfig  # pylint: disable=import-outside-toplevel
    from maxtext.configs import types as config_types  # pylint: disable=import-outside-toplevel

    mesh = _abstract_mesh((4,), ("fsdp",))
    length, batch, dim, hidden_dim = 2, 4, 8, 16
    base_model = _ToyQuantModel(length, dim, hidden_dim)
    rules = [
        qwix.QtRule(
            module_path=".*",
            weight_qtype=jnp.float8_e4m3fn,
            act_qtype=jnp.float8_e4m3fn,
            bwd_qtype=jnp.float8_e5m2,
        )
    ]
    q_model = qwix.quantize_model(base_model, qwix.QtProvider(rules), jnp.ones((batch, dim)))
    config = types.SimpleNamespace(
        param_scan_axis=0,
        shard_mode=ShardMode.EXPLICIT,
        debug_sharding=False,
        prefetch_fsdp_defer_grad_reduce_scatter=True,
        decoder_layer_input="device",
    )
    with unittest.mock.patch.object(fsdp_prefetch, "qwix_supports_explicit_sharding", return_value=False):
      with self.assertRaisesRegex(ValueError, "google/qwix#455"):
        q_model(jnp.ones((batch, dim)), mesh=mesh, config=config, remat_policy=None, prefetch=True)

    with unittest.mock.patch.object(config_types, "_qwix_supports_explicit_sharding", return_value=False):
      with self.assertRaisesRegex(ValueError, "google/qwix#455"):
        pyconfig.initialize(
            [
                "",
                "base_output_directory=gs://unused",
                "run_name=test",
                "prefetch_fsdp_weights=True",
                "shard_mode=explicit",
                "quantization=fp8_full",
                "use_qwix_quantization=True",
            ]
        )

  def test_backward_pass_preserves_qwix_fp8_quantization_and_matches_reference(self):
    if jax.device_count() < 4:
      self.skipTest("Needs 4 devices.")
    if not fsdp_prefetch.qwix_supports_explicit_sharding():
      self.skipTest("Requires qwix with explicit sharding support (google/qwix#455).")
    import qwix  # pylint: disable=import-outside-toplevel

    mesh = jax.make_mesh((4,), ("fsdp",), axis_types=(AxisType.Explicit,), devices=jax.devices()[:4])
    length, batch, dim, hidden_dim = 4, 8, 16, 32
    base_model = _ToyQuantModel(length, dim, hidden_dim)
    rules = [
        qwix.QtRule(
            module_path=".*",
            weight_qtype=jnp.float8_e4m3fn,
            act_qtype=jnp.float8_e4m3fn,
            bwd_qtype=jnp.float8_e5m2,
        )
    ]
    q_model = qwix.quantize_model(base_model, qwix.QtProvider(rules), jnp.ones((batch, dim)))
    graphdef, params, state = nnx.split(q_model, nnx.Param, ...)
    x_np = np.random.default_rng(0).standard_normal((batch, dim)).astype(np.float32)
    config = types.SimpleNamespace(
        param_scan_axis=0,
        shard_mode=ShardMode.EXPLICIT,
        debug_sharding=False,
        prefetch_fsdp_defer_grad_reduce_scatter=True,
        decoder_layer_input="device",
    )
    custom_policy = jax.checkpoint_policies.save_only_these_names("mlpwi", "decoder_layer_input")

    for policy in (None, custom_policy):
      with self.subTest(remat_policy="full" if policy is None else "custom"):

        def loss(p, x, policy=policy):
          m = nnx.merge(graphdef, p, state)
          y = m(x, mesh=mesh, config=config, remat_policy=policy, prefetch=True)
          return (y * y).sum()

        def ref_loss(p, x):
          m = nnx.merge(graphdef, p, state)
          y = m(x, mesh=mesh, config=config, remat_policy=None, prefetch=False)
          return (y * y).sum()

        with jax.set_mesh(mesh):
          p_sharded = jax.tree.map(lambda v: jax.device_put(v, PartitionSpec(None, "fsdp", None)), params)
          x = jax.device_put(x_np, PartitionSpec("fsdp", None))
          grads = jax.jit(jax.grad(loss))(p_sharded, x)
          ref_grads = jax.jit(jax.grad(ref_loss))(p_sharded, x)
          grad_jaxpr = str(jax.make_jaxpr(jax.grad(loss))(p_sharded, x))

        # The backward pass must use float8_e5m2 gradients (proving `_bwd` reused the forward-traced VJP layout)
        # and match the quantized non-prefetched reference gradients.
        self.assertIn("float8_e5m2", grad_jaxpr)
        for got, want in zip(jax.tree.leaves(grads), jax.tree.leaves(ref_grads)):
          np.testing.assert_allclose(np.asarray(got), np.asarray(want), rtol=1e-5, atol=1e-5)


class FsdpPrefetchTwoStageDcnPipelineTest(unittest.TestCase):
  """End-to-end gradient parity for 2-stage DCN backward reduction (`RS_ICI(k+1)` + `AR_DCN(k+2)`)."""

  def _run_pipeline(self, length, dcn_dp=2, decoder_layer_input="device", with_hlo=False, two_stage_dcn=True):
    """Runs the prefetched stack and unpipelined reference for `length` layers."""
    mesh = jax.make_mesh(
        (2, 2), ("data", "fsdp"), axis_types=(AxisType.Explicit, AxisType.Explicit), devices=jax.devices()[:4]
    )
    dim, batch = 8, 8
    # `_ToySubLayer(bias=True)` exercises both a tagged FSDP-sharded kernel and an untagged replicated bias.
    layers = [_ToySubLayer(dim, nnx.Rngs(params=i), bias=True) for i in range(length)]
    graphdef = nnx.graphdef(layers[0])
    params = jax.tree.map(lambda *xs: jnp.stack(xs), *[nnx.state(l, nnx.Param) for l in layers])
    x_np = np.random.default_rng(42).standard_normal((batch, dim)).astype(np.float32)
    config = types.SimpleNamespace(
        param_scan_axis=0,
        shard_mode=ShardMode.EXPLICIT,
        debug_sharding=False,
        prefetch_fsdp_defer_grad_reduce_scatter=True,
        decoder_layer_input=decoder_layer_input,
        dcn_data_parallelism=dcn_dp,
        prefetch_fsdp_two_stage_dcn=two_stage_dcn,
    )
    offload = decoder_layer_input == "offload"
    policy = jax.checkpoint_policies.save_and_offload_only_these_names(
        names_which_can_be_saved=["mlpwi"] + ([] if offload else ["decoder_layer_input"]),
        names_which_can_be_offloaded=["decoder_layer_input"] if offload else [],
        offload_src="device",
        offload_dst="pinned_host",
    )

    def loss(p, x):
      y, _, _ = fsdp_prefetch.apply_layers_with_fsdp_prefetch(
          nnx.merge(graphdef, p), x, length=length, mesh=mesh, config=config, remat_policy=policy
      )
      return (y * y).sum()

    def ref_loss(p, x):
      for i in range(length):
        x, _ = nnx.merge(graphdef, jax.tree.map(lambda v, i=i: v[i], p))(x)
      return (x * x).sum()

    with jax.set_mesh(mesh):
      p_sharded = jax.tree.map(
          lambda v: jax.device_put(v, PartitionSpec(None, "fsdp", None) if v.ndim == 3 else PartitionSpec()), params
      )
      x = jax.device_put(x_np, PartitionSpec(("data", "fsdp"), None))
      f = jax.jit(jax.grad(loss))
      grads = f(p_sharded, x)
      hlo = f.lower(p_sharded, x).as_text() if with_hlo else ""
    return grads, jax.jit(jax.grad(ref_loss))(params, x_np), hlo

  def test_two_stage_dcn_gradients_match_reference_across_layer_counts(self):
    if jax.device_count() < 4:
      self.skipTest("Needs 4 devices.")
    # Covers peeled-only (1, 2, 3), 1-step scan (4), host-offload boundary (6), and multi-trip ordered scan (7).
    for length in (1, 2, 3, 4, 6, 7):
      with self.subTest(length=length):
        got, ref, hlo = self._run_pipeline(length, dcn_dp=2, with_hlo=length == 7)
        for g, r in zip(jax.tree.leaves(got), jax.tree.leaves(ref)):
          np.testing.assert_allclose(np.asarray(g), np.asarray(r), rtol=1e-5, atol=1e-5)
        if length == 7:
          one_stage, _, _ = self._run_pipeline(length, dcn_dp=1)
          for g, s in zip(jax.tree.leaves(got), jax.tree.leaves(one_stage)):
            np.testing.assert_allclose(np.asarray(g), np.asarray(s), rtol=1e-6, atol=1e-6)
          self.assertIn("stablehlo.while", hlo)
          self.assertIn("reduce_scatter", hlo)
          self.assertIn("all_reduce", hlo)

    # Also verify `length=6` with `decoder_layer_input="offload"` (where forward has 2 trips and backward has 1).
    got_offload, ref_offload, _ = self._run_pipeline(6, dcn_dp=2, decoder_layer_input="offload")
    for g, r in zip(jax.tree.leaves(got_offload), jax.tree.leaves(ref_offload)):
      np.testing.assert_allclose(np.asarray(g), np.asarray(r), rtol=1e-5, atol=1e-5)

  def test_two_stage_dcn_opt_out_flag_and_single_slice_hlo_parity(self):
    """Single-slice HLO is unchanged, and `prefetch_fsdp_two_stage_dcn=False` falls back to 1-stage."""
    from maxtext.configs import pyconfig  # pylint: disable=import-outside-toplevel

    cfg_default = pyconfig.initialize(["", "base_output_directory=gs://unused", "run_name=test"])
    self.assertTrue(cfg_default.prefetch_fsdp_two_stage_dcn)
    cfg_off = pyconfig.initialize(
        ["", "base_output_directory=gs://unused", "run_name=test", "prefetch_fsdp_two_stage_dcn=False"]
    )
    self.assertFalse(cfg_off.prefetch_fsdp_two_stage_dcn)

    if jax.device_count() < 4:
      self.skipTest("Needs 4 devices.")
    _, _, hlo_dcn1_on = self._run_pipeline(7, dcn_dp=1, with_hlo=True, two_stage_dcn=True)
    _, _, hlo_dcn1_off = self._run_pipeline(7, dcn_dp=1, with_hlo=True, two_stage_dcn=False)
    self.assertEqual(hlo_dcn1_on, hlo_dcn1_off)

    with mock.patch.object(
        fsdp_prefetch, "_explicit_fsdp_dcn_all_reduce", wraps=fsdp_prefetch._explicit_fsdp_dcn_all_reduce  # pylint: disable=protected-access
    ) as dcn_ar_on:
      self._run_pipeline(4, dcn_dp=2, two_stage_dcn=True)
    self.assertGreater(dcn_ar_on.call_count, 0)

    with mock.patch.object(
        fsdp_prefetch, "_explicit_fsdp_dcn_all_reduce", wraps=fsdp_prefetch._explicit_fsdp_dcn_all_reduce  # pylint: disable=protected-access
    ) as dcn_ar_off:
      got_opt_out, ref, hlo_opt_out = self._run_pipeline(7, dcn_dp=2, with_hlo=True, two_stage_dcn=False)
    self.assertEqual(dcn_ar_off.call_count, 0)
    self.assertEqual(hlo_opt_out, hlo_dcn1_off)
    for g, r in zip(jax.tree.leaves(got_opt_out), jax.tree.leaves(ref)):
      np.testing.assert_allclose(np.asarray(g), np.asarray(r), rtol=1e-5, atol=1e-5)


class _CustomIntermediate(nnx.Intermediate):
  """Subclass of `nnx.Intermediate` to verify subclass propagation through `fsdp_prefetch`."""


class _ToySowingLayer(nnx.Module):
  """Layer that sows differentiable floats, non-differentiated vectors, bool/int flags, and a subclass."""

  def __init__(self, dim, rngs):
    self.kernel = nnx.Param(jax.random.normal(rngs.params(), (dim, dim)) / dim**0.5)
    self.bias = nnx.Param(0.1 * jax.random.normal(rngs.params(), (dim,)))

  def __call__(self, x):
    x = ad_checkpoint.checkpoint_name(x, "decoder_layer_input")
    h = ad_checkpoint.checkpoint_name(jnp.tanh(x @ self.kernel[...] + self.bias[...]), "mlpwi")
    # Differentiable scalar aux loss (e.g. `moe_lb_loss`).
    self.sow(nnx.Intermediate, "moe_lb_loss", jnp.mean(h * h))
    # Non-differentiated floating vector (e.g. `moe_bias_updates`).
    self.sow(nnx.Intermediate, "moe_bias_updates", jax.lax.stop_gradient(jnp.mean(h, axis=0)))
    # Non-differentiable bool and int32 leaves (`float0` cotangents in custom_vjp backward).
    self.sow(nnx.Intermediate, "moe_has_overflow", jnp.any(h > 0.5))
    self.selected_experts = nnx.Intermediate(jnp.argmax(h, axis=-1).astype(jnp.int32))
    # Subclass of `nnx.Intermediate` (e.g. `mtp_losses`).
    self.sow(_CustomIntermediate, "custom_aux", jnp.mean(jnp.abs(h)))
    return jnp.tanh(h), None


class FsdpPrefetchSownIntermediatesTest(unittest.TestCase):
  """Sown `nnx.Intermediate` state propagates, stacks along the scan axis, and differentiates cleanly."""

  def _run(
      self,
      length,
      *,
      defer=True,
      remat_policy=None,
      decoder_layer_input="device",
      dcn_dp=None,
      lb_weight=0.25,
      main_weight=1.0,
  ):
    """Runs prefetch and reference layer loops and returns `(loss, intermediates, grads)` for each."""
    if dcn_dp is None:
      mesh = jax.make_mesh((4,), ("fsdp",), axis_types=(AxisType.Explicit,), devices=jax.devices()[:4])
      batch_spec = PartitionSpec("fsdp", None)
    else:
      mesh = jax.make_mesh(
          (2, 2), ("data", "fsdp"), axis_types=(AxisType.Explicit, AxisType.Explicit), devices=jax.devices()[:4]
      )
      batch_spec = PartitionSpec(("data", "fsdp"), None)
    # Use `batch != dim` so the saved `mlpwi` activation `(batch, dim)` cannot share a shape with `kernel` `(dim, dim)`.
    dim, batch = 8, 16
    layers = [_ToySowingLayer(dim, nnx.Rngs(params=i)) for i in range(length)]
    graphdef = nnx.graphdef(layers[0])
    params = jax.tree.map(lambda *xs: jnp.stack(xs), *[nnx.state(l, nnx.Param) for l in layers])
    x_np = np.random.default_rng(17).standard_normal((batch, dim)).astype(np.float32)
    config = types.SimpleNamespace(
        param_scan_axis=0,
        shard_mode=ShardMode.EXPLICIT,
        debug_sharding=False,
        prefetch_fsdp_defer_grad_reduce_scatter=defer,
        decoder_layer_input=decoder_layer_input,
        dcn_data_parallelism=dcn_dp or 1,
        prefetch_fsdp_two_stage_dcn=True,
    )

    def prefetch_loss_and_aux(p, x):
      m = nnx.merge(graphdef, p)
      y, _, _ = fsdp_prefetch.apply_layers_with_fsdp_prefetch(
          m, x, length=length, mesh=mesh, config=config, remat_policy=remat_policy
      )
      inter = nnx.pop(m, nnx.Intermediate).to_pure_dict()
      lb = inter["moe_lb_loss"][0]
      custom_aux = inter["custom_aux"][0]
      weights = jnp.arange(1, length + 1, dtype=lb.dtype)
      loss = main_weight * (y * y).sum() + lb_weight * (
          jnp.mean(lb * weights) + 0.5 * jnp.mean(custom_aux * weights[::-1])
      )
      return loss, inter

    def ref_loss_and_aux(p, x):
      inter_list = []
      y = x
      for i in range(length):
        m = nnx.merge(graphdef, jax.tree.map(lambda v, i=i: v[i], p))
        y, _ = m(y)
        inter_list.append(nnx.pop(m, nnx.Intermediate).to_pure_dict())
      inter = jax.tree.map(lambda *xs: jnp.stack(xs, axis=0), *inter_list)
      lb = inter["moe_lb_loss"][0]
      custom_aux = inter["custom_aux"][0]
      weights = jnp.arange(1, length + 1, dtype=lb.dtype)
      loss = main_weight * (y * y).sum() + lb_weight * (
          jnp.mean(lb * weights) + 0.5 * jnp.mean(custom_aux * weights[::-1])
      )
      return loss, inter

    with jax.set_mesh(mesh):
      p_sharded = jax.tree.map(
          lambda v: jax.device_put(v, PartitionSpec(None, "fsdp", None) if v.ndim == 3 else PartitionSpec()), params
      )
      x = jax.device_put(x_np, batch_spec)
      (got_loss, got_inter), got_grads = jax.jit(jax.value_and_grad(prefetch_loss_and_aux, has_aux=True))(p_sharded, x)
    (ref_loss, ref_inter), ref_grads = jax.value_and_grad(ref_loss_and_aux, has_aux=True)(params, x_np)
    return (got_loss, got_inter, got_grads), (ref_loss, ref_inter, ref_grads)

  def _assert_sown_parity(self, length, **kwargs):
    """Asserts prefetch loss, sown intermediates, and gradients match the sequential reference."""
    (got_loss, got_inter, got_grads), (ref_loss, ref_inter, ref_grads) = self._run(length, **kwargs)
    np.testing.assert_allclose(np.asarray(got_loss), np.asarray(ref_loss), rtol=1e-5, atol=1e-5)
    self.assertEqual(set(got_inter.keys()), set(ref_inter.keys()))
    self.assertEqual(got_inter["moe_lb_loss"][0].shape, (length,))
    self.assertEqual(got_inter["moe_bias_updates"][0].shape, (length, 8))
    self.assertEqual(got_inter["moe_has_overflow"][0].shape, (length,))
    self.assertEqual(got_inter["selected_experts"].shape, (length, 16))
    self.assertEqual(got_inter["custom_aux"][0].shape, (length,))
    for key in ("moe_lb_loss", "moe_bias_updates", "custom_aux"):
      np.testing.assert_allclose(np.asarray(got_inter[key][0]), np.asarray(ref_inter[key][0]), rtol=1e-5, atol=1e-5)
    np.testing.assert_array_equal(
        np.asarray(got_inter["moe_has_overflow"][0]), np.asarray(ref_inter["moe_has_overflow"][0])
    )
    np.testing.assert_array_equal(np.asarray(got_inter["selected_experts"]), np.asarray(ref_inter["selected_experts"]))
    for g, r in zip(jax.tree.leaves(got_grads), jax.tree.leaves(ref_grads)):
      np.testing.assert_allclose(np.asarray(g), np.asarray(r), rtol=1e-5, atol=1e-5)
    return got_grads

  def test_sown_intermediates_and_gradients_match_reference_across_layer_counts(self):
    if jax.device_count() < 4:
      self.skipTest("Needs 4 devices.")
    # Covers peeled-only (1, 2), single-trip scan (3), odd scan (5), and multi-trip ordered unroll=2 scan (6).
    for length in (1, 2, 3, 5, 6):
      with self.subTest(length=length, remat="full"):
        self._assert_sown_parity(length, defer=True, remat_policy=None)

    # Verify non-zero gradient contribution from sown `moe_lb_loss` / `custom_aux`.
    grads_with_lb = self._assert_sown_parity(4, defer=True, lb_weight=0.5)
    (_, _, grads_no_lb), _ = self._run(4, defer=True, lb_weight=0.0)
    self.assertFalse(
        all(
            np.allclose(np.asarray(a), np.asarray(b), rtol=1e-5, atol=1e-5)
            for a, b in zip(jax.tree.leaves(grads_with_lb), jax.tree.leaves(grads_no_lb))
        )
    )

    # Custom remat policy (device and host-offloaded inputs), non-deferred RS, and 2-stage DCN.
    custom_policy = jax.checkpoint_policies.save_only_these_names("mlpwi", "decoder_layer_input")
    self._assert_sown_parity(6, defer=False, remat_policy=custom_policy)
    self._assert_sown_parity(6, defer=True, remat_policy=custom_policy)
    offload_policy = jax.checkpoint_policies.save_and_offload_only_these_names(
        names_which_can_be_saved=["mlpwi"],
        names_which_can_be_offloaded=["decoder_layer_input"],
        offload_src="device",
        offload_dst="pinned_host",
    )
    self._assert_sown_parity(6, defer=True, remat_policy=offload_policy, decoder_layer_input="offload")
    for length in (2, 6):
      with self.subTest(length=length, dcn_dp=2):
        self._assert_sown_parity(length, defer=True, remat_policy=custom_policy, dcn_dp=2)

  def test_differentiate_only_sown_intermediate_without_output_loss(self):
    if jax.device_count() < 4:
      self.skipTest("Needs 4 devices.")
    self._assert_sown_parity(5, defer=True, remat_policy=None, main_weight=0.0, lb_weight=1.0)

  def test_no_gathered_weights_leak_into_saved_residuals_when_sowing(self):
    if jax.device_count() < 4:
      self.skipTest("Needs 4 devices.")
    # Full remat must save zero residuals even when sowing float/bool/int intermediates.
    observed_saved = []
    orig_layout = fsdp_prefetch._vjp_residual_layout  # pylint: disable=protected-access

    def capture_layout(*args, **kwargs):
      layout = orig_layout(*args, **kwargs)
      observed_saved.append(layout.saved_avals)
      return layout

    with mock.patch.object(fsdp_prefetch, "_vjp_residual_layout", side_effect=capture_layout):
      self._run(4, defer=True, remat_policy=None)
    self.assertEqual(observed_saved, [()])

    # Custom remat must save only the named `mlpwi` activation, never gathered weights.
    custom_policy = jax.checkpoint_policies.save_only_these_names("mlpwi", "decoder_layer_input")
    with mock.patch.object(fsdp_prefetch.max_logging, "info") as log_info:
      self._run(4, defer=True, remat_policy=custom_policy)
    msgs = [str(c) for c in log_info.call_args_list]
    self.assertTrue(any("remat policy saves 1 residual(s) per layer" in m for m in msgs), msgs)
    self.assertFalse(any("shaped like gathered weights" in m for m in msgs), msgs)

  def test_indexer_losses_propagate_and_differentiate_through_fsdp_prefetch(
      self,
  ):
    """`indexer_losses` propagates and differentiates through fsdp_prefetch."""
    if jax.device_count() < 4:
      self.skipTest("Needs 4 devices.")
    self.assertTrue(issubclass(attention_mla.indexer_losses, nnx.Intermediate))

    class _ToyIndexerLayer(nnx.Module):
      """Layer assigning `indexer_losses` with stop-gradient input isolation."""

      def __init__(self, dim, rngs):
        self.kernel = nnx.Param(jax.random.normal(rngs.params(), (dim, dim)) / dim**0.5)
        self.indexer_w = nnx.Param(jax.random.normal(rngs.params(), (dim, dim)) / dim**0.5)

      def __call__(self, x):
        h = jnp.tanh(x @ self.kernel[...])
        idx_proj = jax.lax.stop_gradient(x) @ self.indexer_w[...]
        self.indexer_loss = attention_mla.indexer_losses(jnp.mean(idx_proj * idx_proj))
        self.sow(nnx.Intermediate, "moe_lb_loss", jnp.mean(h * h))
        return h, None

    length, dim, batch = 4, 8, 16
    mesh = jax.make_mesh(
        (4,),
        ("fsdp",),
        axis_types=(AxisType.Explicit,),
        devices=jax.devices()[:4],
    )
    layers = [_ToyIndexerLayer(dim, nnx.Rngs(params=i)) for i in range(length)]
    graphdef = nnx.graphdef(layers[0])
    params = jax.tree.map(lambda *xs: jnp.stack(xs), *[nnx.state(l, nnx.Param) for l in layers])
    x_np = np.random.default_rng(29).standard_normal((batch, dim)).astype(np.float32)
    config = types.SimpleNamespace(
        param_scan_axis=0,
        shard_mode=ShardMode.EXPLICIT,
        debug_sharding=False,
        prefetch_fsdp_defer_grad_reduce_scatter=True,
        decoder_layer_input="device",
        dcn_data_parallelism=1,
        prefetch_fsdp_two_stage_dcn=True,
    )

    def prefetch_loss(p, x):
      m = nnx.merge(graphdef, p)
      y, _, _ = fsdp_prefetch.apply_layers_with_fsdp_prefetch(
          m, x, length=length, mesh=mesh, config=config, remat_policy=None
      )
      # Mirrors train.py: pop indexer_losses before generic nnx.Intermediate.
      idx_state = nnx.pop(m, attention_mla.indexer_losses).to_pure_dict()
      inter = nnx.pop(m, nnx.Intermediate).to_pure_dict()
      idx_loss = jnp.mean(idx_state["indexer_loss"])
      lb_loss = jnp.mean(inter["moe_lb_loss"][0])
      return (y * y).sum() + idx_loss + 0.25 * lb_loss, (idx_state, inter)

    def ref_loss(p, x):
      idx_vals, lb_vals = [], []
      y = x
      for i in range(length):
        m = nnx.merge(graphdef, jax.tree.map(lambda v, i=i: v[i], p))
        y, _ = m(y)
        idx_vals.append(nnx.pop(m, attention_mla.indexer_losses).to_pure_dict()["indexer_loss"])
        lb_vals.append(nnx.pop(m, nnx.Intermediate).to_pure_dict()["moe_lb_loss"][0])
      idx_stack = jnp.stack(idx_vals, axis=0)
      lb_stack = jnp.stack(lb_vals, axis=0)
      return (y * y).sum() + jnp.mean(idx_stack) + 0.25 * jnp.mean(lb_stack), (
          idx_stack,
          lb_stack,
      )

    with jax.set_mesh(mesh):
      p_sharded = jax.tree.map(lambda v: jax.device_put(v, PartitionSpec(None, "fsdp", None)), params)
      x = jax.device_put(x_np, PartitionSpec("fsdp", None))
      (got_loss, (got_idx, got_inter)), got_grads = jax.jit(jax.value_and_grad(prefetch_loss, has_aux=True))(p_sharded, x)
    (ref_val, (ref_idx, ref_lb)), ref_grads = jax.value_and_grad(ref_loss, has_aux=True)(params, x_np)

    self.assertIn("indexer_loss", got_idx)
    self.assertNotIn("indexer_loss", got_inter)
    self.assertEqual(got_idx["indexer_loss"].shape, (length,))
    np.testing.assert_allclose(np.asarray(got_loss), np.asarray(ref_val), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(
        np.asarray(got_idx["indexer_loss"]),
        np.asarray(ref_idx),
        rtol=1e-5,
        atol=1e-5,
    )
    np.testing.assert_allclose(
        np.asarray(got_inter["moe_lb_loss"][0]),
        np.asarray(ref_lb),
        rtol=1e-5,
        atol=1e-5,
    )
    indexer_w_grad = np.asarray(got_grads["indexer_w"][...])
    self.assertGreater(float(np.linalg.norm(indexer_w_grad)), 0.0)
    for g, r in zip(jax.tree.leaves(got_grads), jax.tree.leaves(ref_grads)):
      np.testing.assert_allclose(np.asarray(g), np.asarray(r), rtol=1e-5, atol=1e-5)

    # Generic `nnx.pop(model, nnx.Intermediate)` also clears `indexer_losses`.
    single = _ToyIndexerLayer(dim, nnx.Rngs(params=0))
    single(jnp.asarray(x_np))
    popped = nnx.pop(single, nnx.Intermediate).to_pure_dict()
    self.assertIn("indexer_loss", popped)
    self.assertFalse(nnx.state(single, attention_mla.indexer_losses))


class FsdpPrefetchFp8WeightQagTest(unittest.TestCase):
  """`prefetch_fsdp_fp8_weights` quantizes FSDP weights to float8_e4m3fn before AG and carries them in FP8."""

  def test_config_default_and_override(self):
    from maxtext.configs import pyconfig  # pylint: disable=import-outside-toplevel

    cfg_default = pyconfig.initialize(["", "base_output_directory=gs://unused", "run_name=test"])
    self.assertFalse(cfg_default.prefetch_fsdp_fp8_weights)
    cfg_on = pyconfig.initialize(
        ["", "base_output_directory=gs://unused", "run_name=test", "prefetch_fsdp_fp8_weights=True"]
    )
    self.assertTrue(cfg_on.prefetch_fsdp_fp8_weights)
    for bad_calib in ("fixed", "fixed,0", "fixed,-1,2", "fixed,abc", "fixed,inf", "fixed,-inf,inf", "fixed,nan"):
      with self.subTest(bad_calib=bad_calib), self.assertRaises(ValueError):
        pyconfig.initialize(
            [
                "",
                "base_output_directory=gs://unused",
                "run_name=test",
                "prefetch_fsdp_fp8_weights=True",
                f"weight_quantization_calibration_method={bad_calib}",
            ]
        )

  def test_fp8_qag_all_gather_and_grad_parity(self):
    if jax.device_count() < 4:
      self.skipTest("Needs 4 devices.")
    mesh = jax.make_mesh((4,), ("fsdp",), axis_types=(AxisType.Explicit,), devices=jax.devices()[:4])
    length, dim, batch = 6, 8, 8
    layers = [_ToyLayer(dim, nnx.Rngs(params=i)) for i in range(length)]
    graphdef = nnx.graphdef(layers[0])
    base_params = jax.tree.map(lambda *xs: jnp.stack(xs), *[nnx.state(l, nnx.Param) for l in layers])
    x_np = np.random.default_rng(0).standard_normal((batch, dim)).astype(np.float32)

    def run(
        params,
        *,
        enable_fp8_qag,
        use_qwix=True,
        calib="FIXED,-224,224",
        remat_policy=None,
        unquantized_modules=(),
    ):
      config = types.SimpleNamespace(
          param_scan_axis=0,
          shard_mode=ShardMode.EXPLICIT,
          debug_sharding=False,
          prefetch_fsdp_defer_grad_reduce_scatter=True,
          prefetch_fsdp_fp8_weights=enable_fp8_qag,
          quantization="fp8_full",
          use_qwix_quantization=use_qwix,
          weight_quantization_calibration_method=calib,
          unquantized_modules=unquantized_modules,
      )

      def loss(p, x):
        y, _, _ = fsdp_prefetch.apply_layers_with_fsdp_prefetch(
            nnx.merge(graphdef, p), x, length=length, mesh=mesh, config=config, remat_policy=remat_policy
        )
        return (y * y).sum()

      with jax.set_mesh(mesh):
        p_sharded = jax.tree.map(lambda v: jax.device_put(v, PartitionSpec(None, "fsdp", None)), params)
        x = jax.device_put(x_np, PartitionSpec("fsdp", None))
        lowered = jax.jit(jax.grad(loss)).lower(p_sharded, x)
        hlo = lowered.as_text("hlo")
        grads = lowered.compile()(p_sharded, x)
      return grads, hlo

    # Verify both float32 and bfloat16 master weights, plus non-full remat policy.
    save_policy = jax.checkpoint_policies.save_only_these_names("mlpwi")
    for dtype, remat_policy, tol in (
        (jnp.float32, None, 1e-5),
        (jnp.bfloat16, save_policy, 2e-2),
    ):
      with self.subTest(dtype=dtype, remat=remat_policy is not None):
        params = jax.tree.map(lambda w, dt=dtype: w.astype(dt), base_params)
        grads_off, hlo_off = run(params, enable_fp8_qag=False, remat_policy=remat_policy)
        grads_on, hlo_on = run(params, enable_fp8_qag=True, remat_policy=remat_policy)

        self.assertNotIn("f8e4m3fn", hlo_off)
        # Assert that f8e4m3fn directly enters all-gather and rides in the multi-trip while-loop carry.
        self.assertRegex(hlo_on, r"f8e4m3fn\[[^\]]+\].*all-gather")
        self.assertRegex(hlo_on, r"f8e4m3fn\[[^\]]+\][^\n]*\bwhile\(")
        for g_on, g_off in zip(jax.tree.leaves(grads_on), jax.tree.leaves(grads_off)):
          self.assertEqual(g_on.dtype, g_off.dtype)

        fmax = float(jnp.finfo(jnp.float8_e4m3fn).max)
        scale = 224.0 / fmax

        def _round_fp8(w, dt=dtype, fmax=fmax, scale=scale):
          q = jnp.clip(w.astype(jnp.float32) / scale, -fmax, fmax).astype(jnp.float8_e4m3fn)
          return (q.astype(jnp.float32) * scale).astype(dt)

        q_params = jax.tree.map(_round_fp8, params)

        def ref_loss(p, x):
          for i in range(length):
            x, _ = nnx.merge(graphdef, jax.tree.map(lambda v, i=i: v[i], p))(x)
          return (x * x).sum()

        ref_grads = jax.jit(jax.grad(ref_loss))(q_params, x_np)
        for g_on, g_ref in zip(jax.tree.leaves(grads_on), jax.tree.leaves(ref_grads)):
          np.testing.assert_allclose(np.asarray(g_on, np.float32), np.asarray(g_ref, np.float32), rtol=tol, atol=tol)

    # Activation gate fallback: use_qwix_quantization=False or non-static calib leaves HLO unquantized.
    _, hlo_no_qwix = run(base_params, enable_fp8_qag=True, use_qwix=False)
    self.assertNotIn("f8e4m3fn", hlo_no_qwix)
    _, hlo_absmax = run(base_params, enable_fp8_qag=True, calib="absmax")
    self.assertNotIn("f8e4m3fn", hlo_absmax)

    # Sensitive, already-8-bit, 1D, and user-excluded leaves are skipped.
    s_2d = jax.sharding.NamedSharding(mesh, PartitionSpec("fsdp", None))
    w_3d = jax.ShapeDtypeStruct((length, dim, dim), jnp.float32)
    w_2d = jax.ShapeDtypeStruct((length, dim), jnp.float32)
    w_fp8 = jax.ShapeDtypeStruct((length, dim, dim), jnp.float8_e4m3fn)
    eligible = fsdp_prefetch._fp8_qag_eligible  # pylint: disable=protected-access
    self.assertTrue(eligible(("mlp", "wi_0"), w_3d, s_2d, mesh))
    self.assertTrue(eligible(("self_attention", "linear_gate"), w_3d, s_2d, mesh))
    self.assertFalse(eligible(("moe_block", "gate"), w_3d, s_2d, mesh))
    self.assertFalse(eligible(("moe_block", "shared_expert_gate"), w_3d, s_2d, mesh))
    self.assertFalse(eligible(("attn_hc", "fn"), w_3d, s_2d, mesh))
    self.assertFalse(eligible(("ffn_hc", "fn"), w_3d, s_2d, mesh))
    self.assertFalse(eligible(("mhc_attention", "phi_pre"), w_3d, s_2d, mesh))
    self.assertFalse(eligible(("hc_attn_fn", "kernel"), w_3d, s_2d, mesh))
    self.assertFalse(eligible(("hc_ffn_fn", "kernel"), w_3d, s_2d, mesh))
    self.assertFalse(eligible(("self_attention_res_proj", "kernel"), w_3d, s_2d, mesh))
    self.assertFalse(eligible(("mamba", "conv1d"), w_3d, s_2d, mesh))
    self.assertFalse(eligible(("indexer", "weights_proj"), w_3d, s_2d, mesh))
    self.assertFalse(eligible(("pre_norm", "scale"), w_3d, s_2d, mesh))
    self.assertFalse(eligible(("mlp", "bias"), w_2d, s_2d, mesh))
    self.assertFalse(eligible(("mlp", "wi_0"), w_fp8, s_2d, mesh))
    self.assertFalse(eligible(("self_attention", "in_proj_ba"), w_3d, s_2d, mesh, ("in_proj_ba",)))
    self.assertFalse(eligible(("DeepSeekMoeBlock_0", "A_log"), w_3d, s_2d, mesh, ("A_log",)))
    self.assertFalse(eligible(("DeepSeekMoeBlock_0", "wi_0"), w_3d, s_2d, mesh, ("DeepSeekMoeBlock_0",)))

    # Fused-gmm3d zero-copy FP8 passthrough leaf matcher: routed `wi`/`wo` only.
    is_gmm3d_leaf = fsdp_prefetch._is_fused_gmm3d_fp8_leaf  # pylint: disable=protected-access
    self.assertTrue(is_gmm3d_leaf(("moe_block", "wi")))
    self.assertTrue(is_gmm3d_leaf(("moe_block", "wo")))
    self.assertTrue(is_gmm3d_leaf(("MoeBlock_0", "wi", "value")))
    self.assertTrue(is_gmm3d_leaf(("wo",)))
    self.assertFalse(is_gmm3d_leaf(("mlp", "wo", "kernel")))
    self.assertFalse(is_gmm3d_leaf(("shared_experts", "wi")))
    self.assertFalse(is_gmm3d_leaf(("moe_block", "gate", "kernel")))
    self.assertFalse(is_gmm3d_leaf(("self_attention", "out", "kernel")))
    self.assertFalse(is_gmm3d_leaf(()))


class FsdpPrefetchCommonTest(unittest.TestCase):
  """Tests for extracted shared helpers in maxtext.layers.fsdp_prefetch_common."""

  def test_abstract_mesh_sparse_core_id_and_overlap_registration(self):
    abs_mesh = _abstract_mesh((2, 2), ("data", "fsdp"))
    self.assertIsNone(fsdp_prefetch_common.first_mesh_device(abs_mesh))
    self.assertIsNone(fsdp_prefetch_common.default_sparse_core_id(abs_mesh))
    fake_dev = collections.namedtuple("_FakeDev", ["device_kind", "platform"])
    for kind, expected in [("TPU7x", 1), ("TPU v6e", None)]:
      fake_abs = AbstractMesh((2,), ("fsdp",), abstract_device=fake_dev(kind, "tpu"))
      self.assertEqual(fsdp_prefetch_common.default_sparse_core_id(fake_abs), expected)
      with mock.patch.object(fsdp_prefetch_overlap_transform, "register_transform") as reg:
        fsdp_prefetch_common.register_overlap_transform(fake_abs)
        reg.assert_called_once_with(platforms="tpu")

  def test_common_explicit_all_gather_and_pipeline_parity_with_negative_control(self):
    if jax.device_count() < 4:
      self.skipTest("Needs 4 devices.")
    mesh = jax.make_mesh((2, 2), ("fsdp", "tensor"), axis_types=(AxisType.Explicit,) * 2, devices=jax.devices()[:4])
    w = jax.device_put(np.arange(32, dtype=np.float32).reshape(4, 8), NamedSharding(mesh, PartitionSpec("fsdp", None)))
    with jax.set_mesh(mesh):
      g_auto = fsdp_prefetch_common.explicit_fsdp_all_gather(
          w, mesh, PartitionSpec("fsdp", None), PartitionSpec(None, None), reduced=False
      )
      g_red = fsdp_prefetch_common.explicit_fsdp_all_gather(
          w, mesh, PartitionSpec("fsdp", None), PartitionSpec(None, None), reduced=True
      )
      self.assertEqual(g_red.sharding.spec.reduced, frozenset({"fsdp"}))
    np.testing.assert_allclose(np.asarray(g_auto), np.arange(32, dtype=np.float32).reshape(4, 8))
    np.testing.assert_allclose(np.asarray(g_red), np.arange(32, dtype=np.float32).reshape(4, 8))

    class _TinyLayer(nnx.Module):

      def __init__(self, rngs):
        self.w = nnx.Param(nnx.with_partitioning(nnx.initializers.lecun_normal(), ("fsdp", None))(rngs.params(), (4, 4)))

      def __call__(self, x):
        return x @ jax.sharding.reshard(self.w[...], NamedSharding(mesh, PartitionSpec(None, None)))

    cfg = types.SimpleNamespace(
        shard_mode=ShardMode.EXPLICIT, debug_sharding=False, param_scan_axis=0, decoder_layer_input="device"
    )
    with jax.set_mesh(mesh):
      stacked = nnx.vmap(_TinyLayer, in_axes=(0,))(nnx.Rngs(params=jax.random.split(jax.random.key(0), 2)))
      x = jax.device_put(np.ones((2, 4), dtype=np.float32), NamedSharding(mesh, PartitionSpec("fsdp", None)))
      gd, params, state = nnx.split(stacked, nnx.Param, ...)

      def loss_ref(p):
        def body(c, i):
          l = nnx.merge(gd, jax.tree.map(lambda a: a[i], p), jax.tree.map(lambda a: a[i], state))
          return l(c), None

        return jnp.sum(jax.lax.scan(body, x, jnp.arange(2))[0] ** 2)

      def loss_pf(p):
        m = nnx.merge(gd, p, state)
        y, _, _ = fsdp_prefetch.apply_layers_with_fsdp_prefetch(m, x, length=2, mesh=mesh, config=cfg)
        return jnp.sum(y**2)

      vg_ref, vg_pf = jax.jit(jax.value_and_grad(loss_ref)), jax.jit(jax.value_and_grad(loss_pf))
      l0, g0 = vg_ref(params)
      l1, g1 = vg_pf(params)
      np.testing.assert_allclose(np.asarray(l1), np.asarray(l0), rtol=1e-5, atol=1e-5)
      jax.tree.map(lambda a, b: np.testing.assert_allclose(np.asarray(a), np.asarray(b), rtol=1e-5, atol=1e-5), g1, g0)
      # Negative control: perturbing one layer weight changes both loss and gradients.
      leaves, td = jax.tree.flatten(params)
      l_bad, g_bad = vg_pf(jax.tree.unflatten(td, [leaves[0].at[0].add(0.25), *leaves[1:]]))
      self.assertGreater(abs(float(l_bad - l0)), 1e-2)
      self.assertGreater(
          max(float(jnp.max(jnp.abs(a - b))) for a, b in zip(jax.tree.leaves(g_bad), jax.tree.leaves(g0))), 1e-2
      )

  def test_common_explicit_reduce_scatter_and_dcn_all_reduce_with_negative_control(self):
    if jax.device_count() < 4:
      self.skipTest("Needs 4 devices.")
    mesh = jax.make_mesh((2, 2), ("data", "fsdp"), axis_types=(AxisType.Explicit,) * 2, devices=jax.devices()[:4])
    x = jax.device_put(
        np.random.default_rng(17).standard_normal((2, 2, 4, 8)).astype(np.float32),
        NamedSharding(mesh, PartitionSpec("data", "fsdp", None, None)),
    )

    @jax.jit
    def _run(arr):
      ur = jax.shard_map(
          lambda t: jax.lax.pcast(t[0, 0], ("data", "fsdp"), to="unreduced"),
          mesh=mesh,
          in_specs=PartitionSpec("data", "fsdp", None, None),
          out_specs=PartitionSpec(None, None, unreduced=frozenset({"data", "fsdp"})),
      )(arr)
      self.assertIsNone(
          fsdp_prefetch_common.explicit_fsdp_reduce_scatter(
              ur, mesh, PartitionSpec("fsdp", None), PartitionSpec(None, None), candidate_batch_axes=()
          )
      )
      ici = fsdp_prefetch_common.explicit_fsdp_reduce_scatter(
          ur,
          mesh,
          PartitionSpec("fsdp", None),
          PartitionSpec(None, None),
          dcn_axes=frozenset({"data"}),
          defer_dcn_all_reduce=True,
      )
      return fsdp_prefetch_common.explicit_fsdp_dcn_all_reduce(
          ici, mesh, PartitionSpec("fsdp", None)
      ), fsdp_prefetch_common.explicit_fsdp_reduce_scatter(
          ur, mesh, PartitionSpec("fsdp", None), PartitionSpec(None, None)
      )

    with jax.set_mesh(mesh):
      full_rs, direct_rs = _run(x)
    np.testing.assert_allclose(np.asarray(full_rs), np.asarray(direct_rs), rtol=1e-5, atol=1e-5)

  def test_common_pytree_vjp_layout_and_diff_consts(self):
    if jax.device_count() < 4:
      self.skipTest("Needs 4 devices.")
    devs = np.array([[types.SimpleNamespace(slice_index=s) for _ in range(2)] for s in range(2)], dtype=object)
    self.assertEqual(
        fsdp_prefetch_common.dcn_mesh_axes(
            types.SimpleNamespace(axis_names=("data", "fsdp"), devices=devs, shape={"data": 2, "fsdp": 2})
        ),
        frozenset({"data"}),
    )
    for bad_fn, bad_args in (
        (fsdp_prefetch_common.split_diff_consts, ((1.0, 2.0), (True,))),
        (fsdp_prefetch_common.merge_diff_consts, ((1.0,), (2.0,), (True, False, True))),
        (fsdp_prefetch_common.merge_diff_consts, ((1.0,), (None, 2.0), (True, False))),
    ):
      with self.assertRaises(ValueError):
        bad_fn(*bad_args)
    mesh = jax.make_mesh((2, 2), ("data", "fsdp"), axis_types=(AxisType.Explicit,) * 2, devices=jax.devices()[:4])
    dp_shd, rep_shd = NamedSharding(mesh, PartitionSpec("data", None)), NamedSharding(mesh, PartitionSpec())

    def step_fn(carry, w, state, consts):
      x, aux = carry
      h = ad_checkpoint.checkpoint_name(jax.lax.with_sharding_constraint(jnp.sin(x @ w + consts[0]), dp_shd), "off_act")
      h = jnp.tanh(h) * (1.0 + 0.01 * consts[1].astype(x.dtype))
      return (x + h, aux + jnp.mean(h)), state

    pol = ad_checkpoint.checkpoint_policies.save_and_offload_only_these_names(
        names_which_can_be_saved=[],
        names_which_can_be_offloaded=["off_act"],
        offload_src="device",
        offload_dst="pinned_host",
    )
    ck_fn = jax.checkpoint(step_fn, policy=pol)
    with jax.set_mesh(mesh):
      carry = (jax.device_put(np.ones((2, 4), np.float32), dp_shd), jax.device_put(np.array(0.0, np.float32), rep_shd))
      w = jax.device_put(np.eye(4, dtype=np.float32), rep_shd)
      consts = (jax.device_put(np.full((4,), 0.2, np.float32), rep_shd), jax.device_put(np.array(3, np.int32), rep_shd))
      diff_mask = (True, False)
      layout = fsdp_prefetch_common.vjp_residual_layout(ck_fn, carry, w, (), consts, diff_kw_mask=diff_mask, has_aux=True)
      self.assertTrue(any(layout.saved_offload_mask))

      @jax.jit
      def _grads(c, wt, cs):
        dc, nc = fsdp_prefetch_common.split_diff_consts(cs, diff_mask)
        _, vjp_ref, _ = jax.vjp(
            lambda y2, w2, d2: ck_fn(y2, w2, (), fsdp_prefetch_common.merge_diff_consts(d2, nc, diff_mask)),
            c,
            wt,
            dc,
            has_aux=True,
        )
        saved = fsdp_prefetch_common.split_residuals(vjp_ref, layout)
        vjp_rebuilt = fsdp_prefetch_common.rebuild_vjp(layout, saved, c, wt, (), cs)
        cot = (jax.tree.map(jnp.ones_like, c)[0], jnp.ones_like(c[1]))
        return vjp_ref(cot), vjp_rebuilt(cot)

      g_ref, g_reb = _grads(carry, w, consts)
    for got, exp in zip(jax.tree.leaves(g_reb), jax.tree.leaves(g_ref)):
      np.testing.assert_allclose(np.asarray(got), np.asarray(exp), rtol=1e-6, atol=1e-6)

  def test_common_host_stack_pytree_round_trip_and_explicit_scalar_memory_kind(self):
    if jax.device_count() < 4:
      self.skipTest("Needs 4 devices.")
    mesh = jax.make_mesh((2, 2), ("data", "fsdp"), axis_types=(AxisType.Explicit,) * 2, devices=jax.devices()[:4])
    dp_shd, rep_shd = NamedSharding(mesh, PartitionSpec("data", None)), NamedSharding(mesh, PartitionSpec())
    with jax.set_mesh(mesh):
      c0 = (
          jax.device_put(np.ones((2, 4), np.float32), dp_shd),
          jax.device_put(jnp.asarray(1.5, jnp.bfloat16), rep_shd),
      )
      c1 = (
          jax.device_put(np.full((2, 4), 3.0, np.float32), dp_shd),
          jax.device_put(jnp.asarray(-2.0, jnp.bfloat16), rep_shd),
      )

      @jax.jit
      def _round_trip(a0, a1):
        buf = fsdp_prefetch_common.host_stack_write(fsdp_prefetch_common.host_stack_buffer(a0, 2), a0, 0)
        buf = fsdp_prefetch_common.host_stack_write(buf, a1, 1)
        return fsdp_prefetch_common.host_stack_read(buf, 0), fsdp_prefetch_common.host_stack_read(buf, 1)

      out0, out1 = _round_trip(c0, c1)
      scalar_jaxpr = str(
          jax.make_jaxpr(lambda: fsdp_prefetch_common.with_memory_kind(jnp.asarray(1.25), "pinned_host"))()
      )
    self.assertIn("memory_kind=pinned_host", scalar_jaxpr)
    self.assertIn("AbstractMesh('data': 2, 'fsdp': 2", scalar_jaxpr)
    for got, exp in zip((*out0, *out1), (*c0, *c1)):
      np.testing.assert_allclose(np.asarray(got, np.float32), np.asarray(exp, np.float32), rtol=0, atol=0)

  def test_host_stack_buffer_v7x_libtpu_0054_guard(self):
    v7x_mesh = _tpu_abstract_mesh((4,), ("fsdp",), device_kind="TPU7x")
    v6e_mesh = _tpu_abstract_mesh((4,), ("fsdp",), device_kind="TPU v6e")
    bf16_v7x = jax.ShapeDtypeStruct((4, 8), jnp.bfloat16, sharding=NamedSharding(v7x_mesh, PartitionSpec("fsdp", None)))
    fp16_v7x = jax.ShapeDtypeStruct((4, 8), jnp.float16, sharding=NamedSharding(v7x_mesh, PartitionSpec("fsdp", None)))
    f32_v7x = jax.ShapeDtypeStruct((4, 8), jnp.float32, sharding=NamedSharding(v7x_mesh, PartitionSpec("fsdp", None)))
    bf16_v6e = jax.ShapeDtypeStruct((4, 8), jnp.bfloat16, sharding=NamedSharding(v6e_mesh, PartitionSpec("fsdp", None)))
    with (
        jax.sharding.use_abstract_mesh(v7x_mesh),
        mock.patch.object(importlib.metadata, "version", return_value="0.0.54"),
    ):
      for bad in (bf16_v7x, fp16_v7x):
        with self.assertRaisesRegex(RuntimeError, "0.0.54"):
          jax.eval_shape(lambda x: fsdp_prefetch_common.host_stack_buffer(x, 2), bad)
      self.assertEqual(jax.eval_shape(lambda x: fsdp_prefetch_common.host_stack_buffer(x, 2), f32_v7x).shape, (2, 4, 8))
    for ver in ("0.0.53.2", "0.0.55"):
      with (
          jax.sharding.use_abstract_mesh(v7x_mesh),
          mock.patch.object(importlib.metadata, "version", return_value=ver),
      ):
        self.assertEqual(
            jax.eval_shape(lambda x: fsdp_prefetch_common.host_stack_buffer(x, 2), bf16_v7x).shape, (2, 4, 8)
        )
    with (
        jax.sharding.use_abstract_mesh(v7x_mesh),
        mock.patch.object(importlib.metadata, "version", side_effect=importlib.metadata.PackageNotFoundError),
    ):
      self.assertEqual(jax.eval_shape(lambda x: fsdp_prefetch_common.host_stack_buffer(x, 2), bf16_v7x).shape, (2, 4, 8))
    with (
        jax.sharding.use_abstract_mesh(v6e_mesh),
        mock.patch.object(importlib.metadata, "version", return_value="0.0.54"),
    ):
      self.assertEqual(jax.eval_shape(lambda x: fsdp_prefetch_common.host_stack_buffer(x, 2), bf16_v6e).shape, (2, 4, 8))


if __name__ == "__main__":
  absltest.main()
