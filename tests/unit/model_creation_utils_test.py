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

"""Unit tests for model_creation_utils.py."""

import contextlib
import dataclasses
import os
import subprocess
import sys
import tempfile
import textwrap
import types
from typing import Any
import unittest
from unittest.mock import MagicMock, patch
import warnings

from absl.testing import absltest
from etils import epath
from flax import nnx
from flax.core.spmd import logical_axis_rules
import flax.linen as nn
from flax.training import train_state
import jax
import jax.numpy as jnp
from jax.sharding import Mesh
from maxtext.common.common_types import MODEL_MODE_AUTOREGRESSIVE, MODEL_MODE_PREFILL, MODEL_MODE_TRAIN
from maxtext.configs import pyconfig
from maxtext.layers import quantizations
from maxtext.models import models
from maxtext.utils import maxtext_utils
from maxtext.utils import maxtext_utils_nnx
from maxtext.utils import model_creation_utils
from maxtext.utils import sharding as maxtext_sharding
from maxtext.utils.model_creation_utils import (
    _align_checkpoint_to_model_shapes,
    _fix_restore_args_for_shape_mismatch,
    _fuse_moe_weights,
    _fuse_moe_halves_concatenated,
    _fused_moe_kernel_uses_ep,
    _logical_partition_specs,
    _resolve_pretrained_restore_checkpointer_and_metadata,
    _stored_shape_evenly_shardable,
    _zero_pad_axis,
)
from tests.utils.test_helpers import get_test_config_path
import numpy as np
from orbax import checkpoint as ocp

if "maxtext" in sys.modules and not hasattr(sys.modules["maxtext"], "utils"):
  setattr(sys.modules["maxtext"], "utils", sys.modules["maxtext.src.maxtext.utils"])
  sys.modules.setdefault("maxtext.utils", sys.modules["maxtext.src.maxtext.utils"])
  sys.modules.setdefault("maxtext.utils.model_creation_utils", model_creation_utils)


# ---------------------------------------------------------------------------
# Minimal stub for ArrayMetadata (avoids a real Orbax checkpoint on disk).
# ---------------------------------------------------------------------------
@dataclasses.dataclass
class _FakeArrayMetadata:
  shape: tuple
  dtype: object = jnp.float32
  sharding: object = None


def _is_fake_meta(x):
  return isinstance(x, _FakeArrayMetadata)


# Monkey-patch the module-level helper so our fake metadata is recognised.
_orig_is_orbax = model_creation_utils._is_orbax_array_metadata  # pylint: disable=protected-access
model_creation_utils._is_orbax_array_metadata = _is_fake_meta  # pylint: disable=protected-access


def _make_restore_arg(global_shape):
  """Return an ArrayRestoreArgs with a trivial NamedSharding."""
  mesh = jax.sharding.Mesh(jax.local_devices()[:1], ("x",))
  sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
  return ocp.ArrayRestoreArgs(
      global_shape=global_shape,
      shape=global_shape,
      sharding=sharding,
      dtype=jnp.dtype(jnp.float32),
  )


def _restore_as_zeros(path, item=None, **kw):
  """Fake `ckptr.restore`: returns `item` with fresh arrays (from_pretrained frees the originals)."""
  del path, kw
  return jax.tree.map(lambda x: jnp.zeros(x.shape, x.dtype) if isinstance(x, jax.Array) else x, item)


def _make_config(**kwargs):
  """Returns a minimal pyconfig suitable for model-creation tests."""
  defaults = {
      "per_device_batch_size": 1.0,
      "run_name": "test",
      "enable_checkpointing": False,
      "skip_jax_distributed_system": True,
      "base_num_decoder_layers": 2,
      "attention": "dot_product",
      "max_target_length": 16,
      "base_emb_dim": 32,
      "base_num_query_heads": 2,
      "base_num_kv_heads": 2,
      "max_prefill_predict_length": 4,
      # base.yml defaults (vocab 32000, mlp 7168) dwarf the 32-wide model and only slow init/compile.
      "vocab_size": 256,
      "base_mlp_dim": 64,
  }
  defaults.update(kwargs)
  return pyconfig.initialize(
      [sys.argv[0], get_test_config_path()],
      **defaults,
  )


# qwen3-vl-2b's ViT (24 layers, hidden 1024, ffn 4096) would otherwise be fully materialized. The projector tests
# only check which params a custom vision projector keeps, so a 1-layer, 32-wide ViT (with one deepstack merger)
# exercises the same pytree structure. hidden/heads gives a head_dim of 16.
_TINY_QWEN3_VL_VIT = {
    "num_hidden_layers_for_vit": 1,
    "hidden_size_for_vit": 32,
    "intermediate_size_for_vit": 64,
    "num_attention_heads_for_vit": 2,
    "out_hidden_size_for_vit": 32,
    "deepstack_visual_indexes_for_vit": [0],
}


def _make_mesh(config):
  devices_array = maxtext_utils.create_device_mesh(config)
  return Mesh(devices_array, config.mesh_axes)


class FixRestoreArgsRankGuardTest(unittest.TestCase):
  """_fix_restore_args_for_shape_mismatch must dispatch correctly on rank/divisibility.

  Two distinct outcomes for a same-rank shape mismatch:
    - stored shape divides evenly across the original NamedSharding's mesh axes:
      keep the model's sharding and load at stored shape (Orbax sees each device's
      local slice — no replicated fanout). global_shape becomes stored_shape.
    - otherwise: fall back to fully-replicated load at the stored shape.
  Rank mismatch is short-circuited unchanged regardless.
  """

  def setUp(self):
    self.mesh = jax.sharding.Mesh(jax.local_devices()[:1], ("x",))

  def _run_fix(self, stored_shape, model_shape, sharding=None):
    arg = _make_restore_arg(model_shape)
    if sharding is not None:
      arg = dataclasses.replace(arg, sharding=sharding)
    restore_args = {"kernel": arg}
    metadata_tree = {"kernel": _FakeArrayMetadata(shape=stored_shape)}
    return _fix_restore_args_for_shape_mismatch(restore_args, metadata_tree, self.mesh)

  def test_scanned_ckpt_unscanned_model_raises_error(self):
    """Rank mismatch (scanned ckpt rank 4 vs unscanned model rank 3): arg must be unchanged."""
    # Simulates: scanned checkpoint key kernel (94, 256, 4, 128) vs vLLM model (256, 64, 128).
    stored_shape = (94, 256, 4, 128)
    model_shape = (256, 64, 128)
    with self.assertRaises(ValueError) as cm:
      self._run_fix(stored_shape, model_shape)
    self.assertIn("Checkpoint rank mismatches detected", str(cm.exception))

  def test_same_rank_shape_mismatch_divisible_keeps_sharding(self):
    """Same rank, shape mismatch, stored shape divisible by sharding: keep sharding at stored shape."""
    # 1-device mesh trivially divides any stored shape, so this hits the sharded path.
    stored_shape = (256, 4, 128)
    model_shape = (256, 64, 128)
    fixed = self._run_fix(stored_shape, model_shape)
    arg = fixed["kernel"]
    # New path: global_shape carries the stored shape; original sharding is preserved.
    self.assertEqual(arg.global_shape, stored_shape)
    self.assertIsInstance(arg.sharding, jax.sharding.NamedSharding)

  def test_same_rank_shape_mismatch_indivisible_falls_back_to_replicated(self):
    """Stored dim not divisible by mesh axis size: fall back to fully-replicated."""
    if jax.device_count() < 2:
      self.skipTest("Requires >=2 devices to construct an indivisible mesh axis.")
    devices = jax.local_devices()[:2]
    multi_mesh = jax.sharding.Mesh(devices, ("x",))
    sharding = jax.sharding.NamedSharding(multi_mesh, jax.sharding.PartitionSpec(None, "x", None))
    # stored axis 1 = 3, mesh "x" = 2 -> 3 % 2 != 0 -> can't shard, must replicate.
    stored_shape = (256, 3, 128)
    model_shape = (256, 4, 128)
    arg = dataclasses.replace(_make_restore_arg(model_shape), sharding=sharding)
    fixed = _fix_restore_args_for_shape_mismatch(
        {"kernel": arg}, {"kernel": _FakeArrayMetadata(shape=stored_shape)}, multi_mesh
    )
    arg = fixed["kernel"]
    # Replicated fallback: global_shape carries the stored shape, sharding swapped to fully-replicated.
    self.assertEqual(arg.global_shape, stored_shape)
    self.assertEqual(arg.sharding.spec, jax.sharding.PartitionSpec())

  def test_same_shape_no_modification(self):
    """Identical shapes: arg must be unchanged."""
    shape = (4096, 4, 128)
    fixed = self._run_fix(shape, shape)
    arg = fixed["kernel"]
    self.assertEqual(arg.global_shape, shape)

  def test_scanned_both_same_rank_shape_mismatch_divisible_keeps_sharding(self):
    """Scanned ckpt + scanned model + KV padding, divisible stored shape: keep sharding."""
    stored_shape = (94, 256, 4, 128)
    model_shape = (94, 256, 64, 128)
    fixed = self._run_fix(stored_shape, model_shape)
    arg = fixed["kernel"]
    self.assertEqual(arg.global_shape, stored_shape)


class TestAlignCheckpointToModelShapes(unittest.TestCase):
  """_align_checkpoint_to_model_shapes must dispatch on logical axis names.

  Two distinct semantics must be preserved:
    - kv_heads → jnp.repeat (each KV head is replicated across query heads on TP shards).
    - mlp_moe / activation_mlp → jnp.pad with zeros at the end (MoE GMM_v2 kernel padding).
  """

  def test_no_op_when_shapes_match(self):
    """Identical shapes: arr is returned unchanged (modulo device_put)."""
    ckpt = jnp.arange(8, dtype=jnp.float32).reshape(2, 4)
    model = jnp.zeros((2, 4), dtype=jnp.float32)
    out = _align_checkpoint_to_model_shapes(ckpt, model, ("a", "b"))
    np.testing.assert_array_equal(np.asarray(out), np.asarray(ckpt))

  def test_transposed_2d_shapes_align_correctly(self):
    """Transposed 2D arrays must transpose to align ckpt (2, 3) to model (3, 2)."""
    ckpt = jnp.arange(6, dtype=jnp.float32).reshape(2, 3)
    model = jnp.zeros((3, 2), dtype=jnp.float32)
    out = _align_checkpoint_to_model_shapes(ckpt, model, ("moe_layers", "expert"))
    out_np = np.asarray(out)
    self.assertEqual(out_np.shape, (3, 2))
    np.testing.assert_array_equal(out_np, np.asarray(ckpt.T))

  def test_transposed_2d_shapes_with_sharded_model(self):
    """Transposed 2D arrays should align and assume the model array's sharding."""
    mesh = jax.sharding.Mesh(jax.local_devices()[:1], ("x",))
    sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec("x", None))
    ckpt = jnp.arange(6, dtype=jnp.float32).reshape(2, 3)
    model = jax.device_put(jnp.zeros((3, 2), dtype=jnp.float32), sharding)
    out = _align_checkpoint_to_model_shapes(ckpt, model, ("moe_layers", "expert"))
    out_np = np.asarray(out)
    self.assertEqual(out_np.shape, (3, 2))
    self.assertEqual(out.sharding, sharding)
    np.testing.assert_array_equal(out_np, np.asarray(ckpt.T))

  def test_kv_heads_repeat_layout(self):
    """KV-head axis must use jnp.repeat: [h0, h0, h1, h1], NOT [h0, h1, h0, h1]."""
    # Distinguishable per-head values so the layout assertion is unambiguous.
    ckpt = jnp.array(
        [
            [[1.0, 1.0], [2.0, 2.0]],  # embed=0: kv_head_0=[1,1], kv_head_1=[2,2]
            [[3.0, 3.0], [4.0, 4.0]],  # embed=1: kv_head_0=[3,3], kv_head_1=[4,4]
        ],
        dtype=jnp.float32,
    )
    model = jnp.zeros((2, 4, 2), dtype=jnp.float32)
    out = _align_checkpoint_to_model_shapes(ckpt, model, ("embed", "kv_heads", "kv_head_dim"))
    out_np = np.asarray(out)
    self.assertEqual(out_np.shape, (2, 4, 2))
    # kv_heads axis layout for embed=0 must be [h0, h0, h1, h1]:
    np.testing.assert_array_equal(out_np[0, 0], [1.0, 1.0])
    np.testing.assert_array_equal(out_np[0, 1], [1.0, 1.0])
    np.testing.assert_array_equal(out_np[0, 2], [2.0, 2.0])
    np.testing.assert_array_equal(out_np[0, 3], [2.0, 2.0])

  def test_mlp_moe_zero_pads_at_end_wi_0(self):
    """mlp_moe axis must zero-pad at the end (not repeat) — wi_0/wi_1 last-axis case."""
    ckpt = jnp.ones((2, 4, 6), dtype=jnp.float32)  # exp=2, embed=4, mlp=6
    model = jnp.zeros((2, 4, 8), dtype=jnp.float32)  # mlp padded to 8
    out = _align_checkpoint_to_model_shapes(ckpt, model, ("exp", "embed_moe", "mlp_moe"))
    out_np = np.asarray(out)
    self.assertEqual(out_np.shape, (2, 4, 8))
    # First 6 cols preserved as ones; last 2 cols are zeros.
    np.testing.assert_array_equal(out_np[..., :6], np.ones((2, 4, 6), dtype=np.float32))
    np.testing.assert_array_equal(out_np[..., 6:], np.zeros((2, 4, 2), dtype=np.float32))

  def test_mlp_moe_zero_pads_at_end_wo(self):
    """wo has the MLP dim on axis 1 — zero-pad at the end of axis 1."""
    ckpt = jnp.ones((2, 6, 4), dtype=jnp.float32)
    model = jnp.zeros((2, 8, 4), dtype=jnp.float32)
    out = _align_checkpoint_to_model_shapes(ckpt, model, ("exp", "mlp_moe", "embed_moe"))
    out_np = np.asarray(out)
    self.assertEqual(out_np.shape, (2, 8, 4))
    np.testing.assert_array_equal(out_np[:, :6, :], np.ones((2, 6, 4), dtype=np.float32))
    np.testing.assert_array_equal(out_np[:, 6:, :], np.zeros((2, 2, 4), dtype=np.float32))

  def test_activation_mlp_zero_pads_bias(self):
    """activation_mlp axis (bias arrays) must also zero-pad at the end."""
    ckpt = jnp.ones((2, 6), dtype=jnp.float32)
    model = jnp.zeros((2, 8), dtype=jnp.float32)
    out = _align_checkpoint_to_model_shapes(ckpt, model, ("exp", "activation_mlp"))
    out_np = np.asarray(out)
    np.testing.assert_array_equal(out_np[:, :6], np.ones((2, 6), dtype=np.float32))
    np.testing.assert_array_equal(out_np[:, 6:], np.zeros((2, 2), dtype=np.float32))

  def test_unknown_axis_divisible_falls_back_to_repeat(self):
    """Unknown axis with divisible dims preserves prior repeat behavior (backward compat)."""
    ckpt = jnp.array([1.0, 2.0], dtype=jnp.float32)
    model = jnp.zeros((4,), dtype=jnp.float32)
    out = _align_checkpoint_to_model_shapes(ckpt, model, ("unknown_axis",))
    np.testing.assert_array_equal(np.asarray(out), [1.0, 1.0, 2.0, 2.0])

  def test_unknown_axis_non_divisible_raises(self):
    """Unknown axis with non-divisible dims must raise a clear error pointing at the axis."""
    ckpt = jnp.ones((3,), dtype=jnp.float32)
    model = jnp.zeros((4,), dtype=jnp.float32)
    with self.assertRaisesRegex(ValueError, "not registered in _VLLM_REPEAT_AXES"):
      _align_checkpoint_to_model_shapes(ckpt, model, ("unknown_axis",))

  def test_logical_axes_none_falls_back_to_repeat(self):
    """When logical_axes is None, divisible dims default to repeat (legacy behavior)."""
    ckpt = jnp.array([1.0, 2.0], dtype=jnp.float32)
    model = jnp.zeros((4,), dtype=jnp.float32)
    out = _align_checkpoint_to_model_shapes(ckpt, model, None)
    np.testing.assert_array_equal(np.asarray(out), [1.0, 1.0, 2.0, 2.0])

  def test_kv_heads_non_divisible_raises(self):
    """kv_heads axis with non-divisible dims raises (jnp.repeat is undefined here)."""
    ckpt = jnp.ones((4, 3, 2), dtype=jnp.float32)
    model = jnp.zeros((4, 4, 2), dtype=jnp.float32)
    with self.assertRaisesRegex(ValueError, "kv_heads"):
      _align_checkpoint_to_model_shapes(ckpt, model, ("embed", "kv_heads", "kv_head_dim"))

  def test_rank_mismatch_raises(self):
    """Different ranks (scanned vs unscanned ckpt) must raise the helpful message."""
    ckpt = jnp.ones((4, 4, 2), dtype=jnp.float32)
    model = jnp.zeros((2, 4, 4, 2), dtype=jnp.float32)
    with self.assertRaisesRegex(ValueError, "different ranks"):
      _align_checkpoint_to_model_shapes(ckpt, model, ("scan", "embed", "kv_heads", "kv_head_dim"))


class TestFuseMoeWeights(unittest.TestCase):
  """_fuse_moe_weights must zero-pad each half BEFORE concatenation when MLP-dim padding applies.

  Otherwise zeros land between wi_0's data and wi_1's data, corrupting the boundary.
  """

  def setUp(self):
    super().setUp()
    self.config = unittest.mock.MagicMock(attention="dot_product")

  def test_no_op_when_model_has_unfused_wi(self):
    """If model has wi_0/wi_1 (not fused), the helper returns the ckpt tree unchanged."""
    ckpt = {"wi_0": np.ones((2, 4, 3), dtype=np.float32), "wi_1": 2 * np.ones((2, 4, 3), dtype=np.float32)}
    model = {"wi_0": np.zeros((2, 4, 3), dtype=np.float32), "wi_1": np.zeros((2, 4, 3), dtype=np.float32)}
    out = _fuse_moe_weights(ckpt, model, self.config)
    self.assertIn("wi_0", out)
    self.assertIn("wi_1", out)
    self.assertNotIn("wi", out)

  def test_fuse_without_mlp_padding(self):
    """When ckpt and model halves match, simple concat (no padding inserted)."""
    wi_0 = np.ones((2, 4, 3), dtype=np.float32)
    wi_1 = 2 * np.ones((2, 4, 3), dtype=np.float32)
    ckpt = {"wi_0": wi_0, "wi_1": wi_1}
    # Model has fused wi of last-dim 6 = 2 * 3 (no MLP padding).
    model = {"wi": np.zeros((2, 4, 6), dtype=np.float32)}
    out = _fuse_moe_weights(ckpt, model, self.config)
    self.assertEqual(out["wi"].shape, (2, 4, 6))
    np.testing.assert_array_equal(out["wi"][..., :3], wi_0)
    np.testing.assert_array_equal(out["wi"][..., 3:], wi_1)

  def test_fuse_with_mlp_padding_pads_each_half(self):
    """With MLP padding, each half must be zero-padded BEFORE concatenation.

    Result must be ``[wi_0_data | 0 | wi_1_data | 0]`` (zeros at the end of each half),
    NOT ``[wi_0_data | wi_1_data | 0 | 0]`` (zeros only at the very tail).
    """
    wi_0 = np.ones((2, 4, 3), dtype=np.float32)
    wi_1 = 2 * np.ones((2, 4, 3), dtype=np.float32)
    ckpt = {"wi_0": wi_0, "wi_1": wi_1}
    # Model has fused wi of last-dim 8 = 2 * 4 (each half padded from 3 → 4).
    model = {"wi": np.zeros((2, 4, 8), dtype=np.float32)}
    out = _fuse_moe_weights(ckpt, model, self.config)
    self.assertEqual(out["wi"].shape, (2, 4, 8))
    # First half: wi_0_data (3 cols) then 1 col of zeros.
    np.testing.assert_array_equal(out["wi"][..., :3], wi_0)
    np.testing.assert_array_equal(out["wi"][..., 3:4], np.zeros((2, 4, 1), dtype=np.float32))
    # Second half: wi_1_data (3 cols) then 1 col of zeros.
    np.testing.assert_array_equal(out["wi"][..., 4:7], wi_1)
    np.testing.assert_array_equal(out["wi"][..., 7:8], np.zeros((2, 4, 1), dtype=np.float32))

  def test_recurses_through_nested_dicts(self):
    """The helper should walk arbitrary nested dicts and only fuse at MoE blocks."""
    wi_0 = np.ones((2, 4, 3), dtype=np.float32)
    wi_1 = 2 * np.ones((2, 4, 3), dtype=np.float32)
    other = np.full((2, 4), 7.0, dtype=np.float32)
    ckpt = {"layers": {"0": {"moe": {"wi_0": wi_0, "wi_1": wi_1}, "other": other}}}
    model = {"layers": {"0": {"moe": {"wi": np.zeros((2, 4, 6), dtype=np.float32)}, "other": other}}}
    out = _fuse_moe_weights(ckpt, model, self.config)
    self.assertEqual(out["layers"]["0"]["moe"]["wi"].shape, (2, 4, 6))
    np.testing.assert_array_equal(out["layers"]["0"]["other"], other)


class TestFusedMoeKernelUsesEp(unittest.TestCase):
  """_fused_moe_kernel_uses_ep must match `use_ep` in `RoutedMoE.fused_moe_matmul`."""

  def _uses_ep(self, attention, mesh_shape):
    return _fused_moe_kernel_uses_ep(types.SimpleNamespace(attention=attention), types.SimpleNamespace(shape=mesh_shape))

  def test_tensor_parallel_only(self):
    self.assertFalse(self._uses_ep("vllm_rpa", {"data": 1, "model": 4, "expert": 1}))

  def test_expert_parallel_axes(self):
    self.assertTrue(self._uses_ep("vllm_rpa", {"model": 2, "expert": 2}))
    self.assertTrue(self._uses_ep("vllm_batched_rpa", {"model": 2, "attn_dp_expert": 2}))
    self.assertTrue(self._uses_ep("vllm_rpa", {"model": 2, "dcp": 2}))

  def test_non_vllm_attention(self):
    self.assertFalse(self._uses_ep("dot_product", {"model": 2, "expert": 2}))

  def test_missing_config_or_mesh(self):
    self.assertFalse(_fused_moe_kernel_uses_ep(None, types.SimpleNamespace(shape={"expert": 2})))
    self.assertFalse(_fused_moe_kernel_uses_ep(types.SimpleNamespace(attention="vllm_rpa"), None))


class TestFuseMoeWeightsFusedKernelLayout(unittest.TestCase):
  """The prefused wi layout must match how tpu-inference's fused MoE kernel splits it into gate/up.

  The TP kernel splits each shard of the fused axis, so each shard holds [gate_i | up_i]. The
  expert-parallel kernel splits the whole fused axis in half, so it needs [gate | up], with each
  half keeping the per-shard MLP-dim padding that `wo` gets.
  """

  # Checkpoint halves are (experts, embed, mlp) = (2, 3, 8); the model pads mlp to 16 per half.
  _E, _D, _H, _PADDED_H = 2, 3, 8, 16

  def _make_mesh(self, expert, model):
    num_devices = expert * model
    if jax.device_count() < num_devices:
      self.skipTest(f"Requires >= {num_devices} devices.")
    devices = np.array(jax.devices()[:num_devices]).reshape(expert, model)
    return Mesh(devices, ("expert", "model"))

  def _fuse(self, mesh, padded_h):
    wi_0 = np.arange(1, self._E * self._D * self._H + 1, dtype=np.float32).reshape(self._E, self._D, self._H)
    wi_1 = -wi_0
    sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec("expert", None, "model"))
    model = {"wi": jax.device_put(jnp.zeros((self._E, self._D, 2 * padded_h), dtype=jnp.float32), sharding)}
    config = types.SimpleNamespace(attention="vllm_rpa")
    out = _fuse_moe_weights({"wi_0": wi_0, "wi_1": wi_1}, model, config)
    return wi_0, wi_1, np.asarray(out["wi"])

  @staticmethod
  def _pad_each_shard(arr, n_shards, padded_size):
    """Splits the last axis into n_shards chunks and zero-pads each chunk at its tail."""
    pad = (padded_size - arr.shape[-1]) // n_shards
    pad_width = [(0, 0)] * (arr.ndim - 1) + [(0, pad)]
    return [np.pad(chunk, pad_width) for chunk in np.split(arr, n_shards, axis=-1)]

  def test_tensor_parallel_interleaves_gate_and_up_per_shard(self):
    mesh = self._make_mesh(expert=1, model=4)
    wi_0, wi_1, out = self._fuse(mesh, self._PADDED_H)
    gate = self._pad_each_shard(wi_0, 4, self._PADDED_H)
    up = self._pad_each_shard(wi_1, 4, self._PADDED_H)
    expected = np.concatenate([chunk for pair in zip(gate, up) for chunk in pair], axis=-1)
    np.testing.assert_array_equal(out, expected)

  def test_expert_parallel_concatenates_gate_and_up(self):
    mesh = self._make_mesh(expert=2, model=2)
    wi_0, wi_1, out = self._fuse(mesh, self._PADDED_H)
    gate = self._pad_each_shard(wi_0, 2, self._PADDED_H)
    up = self._pad_each_shard(wi_1, 2, self._PADDED_H)
    np.testing.assert_array_equal(out, np.concatenate(gate + up, axis=-1))

  def test_expert_parallel_without_padding_is_plain_concat(self):
    mesh = self._make_mesh(expert=2, model=2)
    wi_0, wi_1, out = self._fuse(mesh, self._H)
    np.testing.assert_array_equal(out, np.concatenate([wi_0, wi_1], axis=-1))

  def test_expert_parallel_embed_slices_match_single_pass(self):
    """Building [gate | up] in uneven embed slices gives the same array and sharding as one pass."""
    mesh = self._make_mesh(expert=2, model=2)
    sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec("expert", None, "model"))
    wi_0 = np.arange(2 * 5 * 8, dtype=np.float32).reshape(2, 5, 8)
    wi_1 = -wi_0
    wi_model = jax.device_put(jnp.zeros((2, 5, 32), dtype=jnp.float32), sharding)
    single_pass = _fuse_moe_halves_concatenated(wi_0, wi_1, wi_model, n_shards=2, num_slices=1)
    sliced = _fuse_moe_halves_concatenated(wi_0, wi_1, wi_model, n_shards=2, num_slices=2)  # 3 + 2 rows
    self.assertTrue(sliced.sharding.is_equivalent_to(sharding, sliced.ndim))
    np.testing.assert_array_equal(np.asarray(sliced), np.asarray(single_pass))

  def test_expert_parallel_embed_slices_explicit_mesh(self):
    """`_fuse_moe_halves_concatenated` and `_sharded_zeros` work on Explicit meshes without monkey-patching."""
    if jax.device_count() < 4:
      self.skipTest("Requires >= 4 devices.")
    devices = np.array(jax.devices()[:4]).reshape(2, 2)
    mesh = Mesh(
        devices,
        ("expert", "model"),
        axis_types=(jax.sharding.AxisType.Explicit, jax.sharding.AxisType.Explicit),
    )
    target_sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec("expert", None, "model"))
    wi_0 = np.arange(2 * 5 * 8, dtype=np.float32).reshape(2, 5, 8)
    wi_1 = -wi_0
    wi_model = jax.device_put(jnp.zeros((2, 5, 32), dtype=np.float32), target_sharding)

    for use_ambient_mesh in (False, True):
      with self.subTest(use_ambient_mesh=use_ambient_mesh):
        ctx = jax.set_mesh(mesh) if use_ambient_mesh else contextlib.nullcontext()
        with ctx:
          single_pass = _fuse_moe_halves_concatenated(wi_0, wi_1, wi_model, n_shards=2, num_slices=1)
          sliced = _fuse_moe_halves_concatenated(wi_0, wi_1, wi_model, n_shards=2, num_slices=2)
        self.assertTrue(sliced.sharding.is_equivalent_to(target_sharding, sliced.ndim))
        np.testing.assert_array_equal(np.asarray(sliced), np.asarray(single_pass))


class TestShardedZeroPad(unittest.TestCase):
  """Covers the per-shard zero-pad path that avoids the replicated-fanout OOM.

  Without this path, large MoE checkpoints loaded through the shape-mismatch
  fallback in ``_fix_restore_args_for_shape_mismatch`` were forced to land as
  full replicas on every TP device. ``_stored_shape_evenly_shardable`` decides
  when the model's NamedSharding can carry the stored shape directly (no
  replication), and ``_zero_pad_axis`` then expands each local shard via
  ``shard_map`` instead of materializing a global replicated tensor.
  """

  def test_evenly_shardable_true_when_stored_dim_divides_mesh_axis(self):
    devices = jax.local_devices()[:1]
    mesh = jax.sharding.Mesh(devices, ("model",))
    sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(None, "model", None))
    restore_arg = _make_restore_arg((128, 1024, 2048))
    restore_arg = dataclasses.replace(restore_arg, sharding=sharding)
    # 1-device mesh: any stored dim trivially divides 1.
    self.assertTrue(_stored_shape_evenly_shardable(restore_arg, (128, 768, 2048)))

  def test_evenly_shardable_false_when_stored_dim_indivisible(self):
    if jax.device_count() < 2:
      self.skipTest("Requires >=2 devices to construct a non-trivial mesh size.")
    devices = jax.local_devices()[:2]
    mesh = jax.sharding.Mesh(devices, ("model",))
    sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(None, "model", None))
    restore_arg = _make_restore_arg((128, 8, 2048))
    restore_arg = dataclasses.replace(restore_arg, sharding=sharding)
    # stored_shape[1]=3 is not divisible by mesh "model"=2 -> must fall back to replicated.
    self.assertFalse(_stored_shape_evenly_shardable(restore_arg, (128, 3, 2048)))

  def test_zero_pad_axis_no_op_when_extra_zero(self):
    arr = jnp.ones((2, 4, 2), dtype=jnp.float32)
    self.assertIs(_zero_pad_axis(arr, axis=1, extra=0), arr)

  def test_zero_pad_axis_unsharded_falls_back_to_global_pad(self):
    # Unsharded input -> jnp.pad (zeros at the global tail of the axis).
    arr = jnp.ones((2, 4, 2), dtype=jnp.float32)
    out = _zero_pad_axis(arr, axis=1, extra=2)
    out_np = np.asarray(out)
    self.assertEqual(out_np.shape, (2, 6, 2))
    np.testing.assert_array_equal(out_np[:, :4, :], np.ones((2, 4, 2), dtype=np.float32))
    np.testing.assert_array_equal(out_np[:, 4:, :], np.zeros((2, 2, 2), dtype=np.float32))

  def test_zero_pad_axis_sharded_pads_each_local_shard(self):
    """Per-shard layout: zeros land at the tail of *each* shard, not the global tail.

    Mathematically equivalent to the global-tail layout under matmul along the
    padded axis with a matching pad on the consuming weight (the MoE wi/wo + GMM_v2
    case). The point of this test is to lock in the *layout invariant*: per-shard
    tails are zero, per-shard heads preserve the original ckpt slice.
    """
    if jax.device_count() < 4:
      self.skipTest("Requires >=4 devices to exercise the sharded pad path with TP=4.")
    devices = jax.local_devices()[:4]
    mesh = jax.sharding.Mesh(devices, ("model",))
    spec = jax.sharding.PartitionSpec(None, "model", None)
    sharding = jax.sharding.NamedSharding(mesh, spec)

    ckpt_np = np.arange(2 * 8 * 2, dtype=np.float32).reshape(2, 8, 2)
    arr = jax.device_put(jnp.asarray(ckpt_np), sharding)

    out = _zero_pad_axis(arr, axis=1, extra=4)  # 8 -> 12, 4 shards -> +1 zero per shard
    out_np = np.asarray(out)
    self.assertEqual(out_np.shape, (2, 12, 2))

    for s in range(4):
      # Per-shard head holds the original ckpt slice [s*2:s*2+2].
      for i in range(2):
        np.testing.assert_array_equal(out_np[:, s * 3 + i, :], ckpt_np[:, s * 2 + i, :])
      # Per-shard tail is zero.
      np.testing.assert_array_equal(out_np[:, s * 3 + 2, :], np.zeros((2, 2), dtype=np.float32))


class TestPartitionSpecUnwrapForAlignment(unittest.TestCase):
  """Locks in the runtime extraction path used by from_pretrained.

  ``nnx.get_partition_spec`` returns a tree whose leaves are ``nnx.Variable``
  objects wrapping ``PartitionSpec`` values, not raw ``PartitionSpec``s.
  Without unwrapping, ``_normalize_logical_axes`` returns ``None`` for every
  leaf, the per-axis dispatch falls back to divisibility-based repeat, and MoE
  MLP-dim padding (e.g. ``mlp_moe`` 768 → 1024) raises because 1024 is not a
  multiple of 768. This test fails on the unwrapped value path and asserts
  ``_align_checkpoint_to_model_shapes`` then dispatches into ``_ZERO_PAD_AXES``.
  """

  def test_unwrap_yields_partition_spec_and_enables_zero_pad(self):
    class _TinyMoE(nnx.Module):

      def __init__(self, rngs: nnx.Rngs):
        self.wo = nnx.Param(
            jax.random.normal(rngs.params(), (2, 6, 4), dtype=jnp.float32),
            sharding=("exp", "mlp_moe", "embed_moe"),
        )

    # flax >= 0.12 requires an active mesh + logical_axis_rules to construct
    # a Variable annotated with logical sharding names.
    devices = jax.local_devices()[:1]
    mesh = jax.sharding.Mesh(devices, ("x",), axis_types=(jax.sharding.AxisType.Explicit,))
    rules = (("exp", None), ("mlp_moe", None), ("embed_moe", None))
    with jax.sharding.set_mesh(mesh), nn.logical_axis_rules(rules):
      module = nnx.eval_shape(lambda: _TinyMoE(nnx.Rngs(params=0)))

    _, abstract_state = nnx.split(module)
    specs = nnx.get_partition_spec(abstract_state)

    # Mirror the unwrap done in _logical_partition_specs.
    logical_axes_tree = jax.tree.map(
        lambda v: v.get_value(),
        specs,
        is_leaf=lambda n: isinstance(n, nnx.Variable),
    )

    # Walk to the wo leaf (nnx.State is dict-like).
    wo_axes = logical_axes_tree["wo"]
    self.assertIsInstance(wo_axes, jax.sharding.PartitionSpec)
    self.assertNotIsInstance(wo_axes, nnx.Variable)
    self.assertEqual(tuple(wo_axes), ("exp", "mlp_moe", "embed_moe"))

    # End-to-end: leaf must drive zero-pad dispatch on axis 1 (mlp_moe).
    ckpt = jnp.ones((2, 4, 4), dtype=jnp.float32)
    model = jnp.zeros((2, 6, 4), dtype=jnp.float32)
    out = _align_checkpoint_to_model_shapes(ckpt, model, wo_axes)
    out_np = np.asarray(out)
    self.assertEqual(out_np.shape, (2, 6, 4))
    np.testing.assert_array_equal(out_np[:, :4, :], np.ones((2, 4, 4), dtype=np.float32))
    np.testing.assert_array_equal(out_np[:, 4:, :], np.zeros((2, 2, 4), dtype=np.float32))


class TestLogicalSpecsIgnoreAmbientRules(unittest.TestCase):
  """``_logical_partition_specs`` must return logical names even under a caller's active rules.

  ``nnx.get_partition_spec`` rewrites ``out_sharding`` through the ambient
  ``flax.core.spmd`` rules. Callers of ``from_pretrained`` that hold rules open
  (the vLLM adapter, Tunix) would turn ``"mlp_moe"`` into mesh axes, and the
  zero-pad dispatch in ``_align_checkpoint_to_model_shapes`` would fall back
  to divisibility-based repeat (silent k-fold duplication) or raise.
  """

  _TRAINER_RULES = (("exp", None), ("mlp_moe", "x"), ("embed_moe", None))

  def setUp(self):
    super().setUp()

    class _TinyMoE(nnx.Module):

      def __init__(self, rngs: nnx.Rngs):
        self.wo = nnx.Param(
            jax.random.normal(rngs.params(), (2, 4, 4), dtype=jnp.float32),
            sharding=("exp", "mlp_moe", "embed_moe"),
        )

    devices = jax.local_devices()[:1]
    self.mesh = jax.sharding.Mesh(devices, ("x",), axis_types=(jax.sharding.AxisType.Explicit,))
    with jax.sharding.set_mesh(self.mesh), nn.logical_axis_rules(self._TRAINER_RULES):
      module = nnx.eval_shape(lambda: _TinyMoE(nnx.Rngs(params=0)))
    _, self.abstract_state = nnx.split(module)

  def _specs_under_trainer_rules(self):
    with jax.sharding.set_mesh(self.mesh), nn.logical_axis_rules(self._TRAINER_RULES):
      return _logical_partition_specs(self.abstract_state)

  def test_specs_are_logical_under_trainer_rules(self):
    # Negative control: the raw flax call rewrites mlp_moe into the mesh axis.
    with jax.sharding.set_mesh(self.mesh), nn.logical_axis_rules(self._TRAINER_RULES):
      raw = nnx.get_partition_spec(self.abstract_state)["wo"].get_value()
    self.assertEqual(tuple(raw), (None, "x", None))

    specs = self._specs_under_trainer_rules()
    wo_axes = specs["wo"]
    self.assertIsInstance(wo_axes, jax.sharding.PartitionSpec)
    self.assertNotIsInstance(wo_axes, nnx.Variable)
    self.assertEqual(tuple(wo_axes), ("exp", "mlp_moe", "embed_moe"))

  def test_specs_match_no_rules_path(self):
    with jax.sharding.set_mesh(self.mesh):
      baseline = _logical_partition_specs(self.abstract_state)
    self.assertEqual(tuple(self._specs_under_trainer_rules()["wo"]), tuple(baseline["wo"]))

  def test_specs_ignore_per_variable_sharding_rules(self):
    # flax also honours Variable-local rules even when no ambient rules are active.
    local_rules = self._TRAINER_RULES

    class _LocalRulesMoE(nnx.Module):

      def __init__(self, rngs: nnx.Rngs):
        self.wo = nnx.Param(
            jax.random.normal(rngs.params(), (2, 4, 4), dtype=jnp.float32),
            sharding=("exp", "mlp_moe", "embed_moe"),
            sharding_rules=local_rules,
        )

    with jax.sharding.set_mesh(self.mesh):
      module = nnx.eval_shape(lambda: _LocalRulesMoE(nnx.Rngs(params=0)))
      _, state = nnx.split(module)
      self.assertEqual(tuple(nnx.get_partition_spec(state)["wo"].get_value()), (None, "x", None))
      self.assertEqual(tuple(_logical_partition_specs(state)["wo"]), ("exp", "mlp_moe", "embed_moe"))

  def test_exact_multiple_zero_pads_instead_of_repeating_under_rules(self):
    # 4 -> 8 is the silent case: a repeat would also produce the right shape.
    wo_axes = self._specs_under_trainer_rules()["wo"]
    ckpt = jnp.ones((2, 4, 4), dtype=jnp.float32)
    model = jnp.zeros((2, 8, 4), dtype=jnp.float32)
    out_np = np.asarray(_align_checkpoint_to_model_shapes(ckpt, model, wo_axes))
    self.assertEqual(out_np.shape, (2, 8, 4))
    np.testing.assert_array_equal(out_np[:, :4, :], np.ones((2, 4, 4), dtype=np.float32))
    np.testing.assert_array_equal(out_np[:, 4:, :], np.zeros((2, 4, 4), dtype=np.float32))

  def test_non_multiple_zero_pads_instead_of_raising_under_rules(self):
    wo_axes = self._specs_under_trainer_rules()["wo"]
    ckpt = jnp.ones((2, 4, 4), dtype=jnp.float32)
    model = jnp.zeros((2, 6, 4), dtype=jnp.float32)
    out_np = np.asarray(_align_checkpoint_to_model_shapes(ckpt, model, wo_axes))
    np.testing.assert_array_equal(out_np[:, :4, :], np.ones((2, 4, 4), dtype=np.float32))
    np.testing.assert_array_equal(out_np[:, 4:, :], np.zeros((2, 2, 4), dtype=np.float32))

  def test_physical_mesh_tuple_is_not_a_registered_axis(self):
    # Physical mesh tuples are not logical names and must hit the unregistered-axis error.
    ckpt = jnp.ones((3,), dtype=jnp.float32)
    model = jnp.zeros((4,), dtype=jnp.float32)
    with self.assertRaisesRegex(ValueError, "not registered in _VLLM_REPEAT_AXES"):
      _align_checkpoint_to_model_shapes(ckpt, model, (("attn_dp", "model"),))


class TestGetTransformerModel(unittest.TestCase):
  """Tests for get_transformer_model()."""

  def setUp(self):
    self.config = _make_config()
    self.mesh = _make_mesh(self.config)

  def test_returns_linen_module_when_rngs_is_none(self):
    """Without rngs, should return a Linen nn.Module."""
    model = model_creation_utils.get_transformer_model(self.config, self.mesh, quant=None, rngs=None)
    self.assertIsInstance(model, nn.Module)

  def test_returns_nnx_module_when_rngs_provided(self):
    """With rngs, should return an NNX nnx.Module."""
    model = nnx.eval_shape(
        lambda: model_creation_utils.get_transformer_model(
            self.config, self.mesh, quant=None, rngs=nnx.Rngs(params=0, dropout=1, aqt=2)
        )
    )
    self.assertIsInstance(model, nnx.Module)

  def test_respects_model_mode_prefill(self):
    """Linen model created with MODEL_MODE_PREFILL should differ from train mode."""
    linen_train = model_creation_utils.get_transformer_model(
        self.config, self.mesh, quant=None, model_mode=MODEL_MODE_TRAIN, rngs=None
    )
    linen_prefill = model_creation_utils.get_transformer_model(
        self.config, self.mesh, quant=None, model_mode=MODEL_MODE_PREFILL, rngs=None
    )
    # Both are still nn.Module instances
    self.assertIsInstance(linen_train, nn.Module)
    self.assertIsInstance(linen_prefill, nn.Module)


class TestCreateModel(unittest.TestCase):
  """Tests for create_model()."""

  def setUp(self):
    self.config = _make_config()
    self.mesh = _make_mesh(self.config)

  def test_returns_linen_model_without_rngs(self):
    model = model_creation_utils.create_model(self.config, self.mesh)
    self.assertIsInstance(model, nn.Module)

  def test_returns_nnx_model_with_rngs(self):
    model = nnx.eval_shape(
        lambda: model_creation_utils.create_model(self.config, self.mesh, rngs=nnx.Rngs(params=0, dropout=1, aqt=2))
    )
    self.assertIsInstance(model, nnx.Module)

  def test_model_mode_train_default(self):
    """Default model_mode is MODEL_MODE_TRAIN."""
    model = model_creation_utils.create_model(self.config, self.mesh)
    self.assertIsInstance(model, nn.Module)

  def test_m3_disabled_by_default(self):
    self.assertFalse(self.config.use_m3_model)

  def test_m3_rejects_unsupported_model(self):
    config = _make_config(use_m3_model=True)
    with self.assertRaisesRegex(ValueError, "Model 'default' does not support the m3 backend"):
      model_creation_utils.create_model(config, self.mesh)

  def test_m3_model_carries_named_scopes(self):
    from maxtext.m3.infra.named_scopes import scope_of  # pylint: disable=import-outside-toplevel

    config = _make_config(
        model_name="qwen3-0.6b",
        use_m3_model=True,
        override_model_config=True,
        base_mlp_dim=64,
        head_dim=16,
        vocab_size=256,
        scan_layers=False,
    )
    model = nnx.eval_shape(lambda: model_creation_utils.create_model(config, self.mesh, rngs=nnx.Rngs(0)))
    self.assertIsNone(scope_of(model))
    self.assertEqual(scope_of(model.decoder), "decoder")
    self.assertEqual(scope_of(model.decoder.layers.layers[0].mlp.wi_0), "wi_0")


class TestFromConfig(unittest.TestCase):
  """Tests for from_config()."""

  def setUp(self):
    self.config = _make_config()
    self.mesh = _make_mesh(self.config)

  def test_linen_path_rngs_none(self):
    """from_config with rngs=None should return a Linen nn.Module."""
    model = model_creation_utils.from_config(self.config, mesh=self.mesh, rngs=None)
    self.assertIsInstance(model, nn.Module)

  def test_nnx_path_with_rngs(self):
    """from_config with rngs provided should return an NNX nnx.Module."""
    model = nnx.eval_shape(
        lambda: model_creation_utils.from_config(self.config, mesh=self.mesh, rngs=nnx.Rngs(params=0, dropout=1, aqt=2))
    )
    self.assertIsInstance(model, nnx.Module)

  def test_mesh_created_from_devices_when_none(self):
    """from_config should work when mesh is None (creates mesh internally)."""
    model = model_creation_utils.from_config(self.config, devices=None, mesh=None, rngs=None)
    self.assertIsInstance(model, nn.Module)

  def test_model_mode_is_forwarded(self):
    """from_config should accept and forward model_mode."""
    model = model_creation_utils.from_config(self.config, mesh=self.mesh, model_mode=MODEL_MODE_PREFILL, rngs=None)
    self.assertIsInstance(model, nn.Module)

  def test_explicit_shard_mode_creates_mesh_with_explicit_axis_types(self):
    """from_config with shard_mode=explicit should create mesh using AxisType.Explicit."""
    cfg = _make_config(shard_mode="explicit")
    # Should not raise; mesh is built with AxisType.Explicit for each axis
    model = model_creation_utils.from_config(cfg, mesh=None, rngs=None)
    self.assertIsInstance(model, nn.Module)


class TestCreateNNXAbstractModel(unittest.TestCase):
  """Tests for create_nnx_abstract_model()."""

  def setUp(self):
    self.config = _make_config()
    self.mesh = _make_mesh(self.config)

  def test_returns_tuple_of_callable_and_module(self):
    create_fn, abstract_model = model_creation_utils.create_nnx_abstract_model(self.config, mesh=self.mesh)
    self.assertTrue(callable(create_fn))
    self.assertIsInstance(abstract_model, nnx.Module)

  def test_abstract_model_has_abstract_arrays(self):
    """Abstract model leaves should be ShapeDtypeStruct, not concrete arrays."""
    _, abstract_model = model_creation_utils.create_nnx_abstract_model(self.config, mesh=self.mesh)
    _, state = nnx.split(abstract_model)
    leaves = jax.tree.leaves(state)
    self.assertGreater(len(leaves), 0)
    for leaf in leaves:
      # In abstract state, values are nnx.Variable wrapping abstract shapes/ShapeDtypeStruct
      # Concrete jax.Array would have a .devices() method; abstract ones should not be Arrays
      self.assertNotIsInstance(leaf, jax.Array)

  def test_create_fn_produces_concrete_model(self):
    """The returned create_fn should produce a real (concrete) NNX Module."""
    create_fn, _ = model_creation_utils.create_nnx_abstract_model(self.config, mesh=self.mesh)
    with self.mesh:
      concrete = create_fn()
    self.assertIsInstance(concrete, nnx.Module)
    leaves = jax.tree.leaves(nnx.state(concrete))
    for leaf in leaves:
      self.assertIsInstance(leaf, jax.Array)

  def test_works_without_explicit_mesh(self):
    """create_nnx_abstract_model should work when mesh=None (from_config creates mesh)."""
    create_fn, abstract_model = model_creation_utils.create_nnx_abstract_model(self.config, mesh=None)
    self.assertTrue(callable(create_fn))
    self.assertIsInstance(abstract_model, nnx.Module)

  def test_explicit_rng_key_is_used(self):
    """Passing a rng_key should not raise and returns valid abstract model."""
    rng_key = jax.random.PRNGKey(42)
    create_fn, abstract_model = model_creation_utils.create_nnx_abstract_model(
        self.config, mesh=self.mesh, rng_key=rng_key
    )
    self.assertTrue(callable(create_fn))
    self.assertIsInstance(abstract_model, nnx.Module)

  def test_prefill_model_mode(self):
    """create_nnx_abstract_model should accept MODEL_MODE_PREFILL."""
    _, abstract_model = model_creation_utils.create_nnx_abstract_model(
        self.config, mesh=self.mesh, model_mode=MODEL_MODE_PREFILL
    )
    self.assertIsInstance(abstract_model, nnx.Module)


class TestCreateNnxModel(unittest.TestCase):
  """Tests for from_pretrained()."""

  def setUp(self):
    super().setUp()
    # Fake `gs://` checkpoint paths must not hit the filesystem.
    pytree_meta_patcher = patch.object(model_creation_utils, "_has_pytree_metadata", return_value=False)
    pytree_meta_patcher.start()
    self.addCleanup(pytree_meta_patcher.stop)
    self.config = _make_config()
    self.mesh = _make_mesh(self.config)
    self._meta_patcher = patch.object(
        model_creation_utils.checkpointing,
        "load_checkpoint_metadata",
        return_value={},
    )
    self._meta_patcher.start()
    self.addCleanup(self._meta_patcher.stop)

  def test_no_checkpoint_returns_model_and_mesh(self):
    """Without load_parameters_path, should return the model cleanly."""
    model = model_creation_utils.from_pretrained(self.config, self.mesh)
    self.assertIsInstance(model, models.Transformer)

  def test_mesh_none_uses_abstract_model_mesh(self):
    """When mesh=None is passed, the function resolves it from the abstract model."""
    model, mesh = model_creation_utils.from_pretrained(self.config, mesh=None)
    self.assertIsInstance(model, models.Transformer)
    self.assertIsInstance(mesh, Mesh)

  def test_explicit_rng_key(self):
    """An explicit rng_key should be accepted without error."""
    rng_key = jax.random.PRNGKey(99)
    model = model_creation_utils.from_pretrained(self.config, self.mesh, rng_key=rng_key)
    self.assertIsInstance(model, models.Transformer)

  def test_inference_mode_disables_dropout_rng(self):
    """MODEL_MODE_PREFILL should create rngs without a dropout key."""
    model = model_creation_utils.from_pretrained(self.config, self.mesh, model_mode=MODEL_MODE_PREFILL)
    self.assertIsInstance(model, models.Transformer)

  def test_debug_sharding_flag(self):
    """debug_sharding=True should execute the sharding-print path without error."""
    cfg = _make_config(debug_sharding=True)
    model = model_creation_utils.from_pretrained(cfg, self.mesh)
    self.assertIsInstance(model, models.Transformer)

  @patch("maxtext.utils.model_creation_utils.checkpointing.load_state_if_possible")
  def test_load_safetensors_dynamic(self, mock_load):
    """source_checkpoint_layout=safetensors_dynamic loads through the training loader, not Orbax."""

    def fake_load(*args, **kwargs):
      abstract_state = args[5]
      return None, jax.tree.map(lambda x: jax.device_put(jnp.full(x.shape, 0.5, x.dtype), x.sharding), abstract_state)

    mock_load.side_effect = fake_load
    cfg = _make_config(load_parameters_path="/fake/hf_repo", source_checkpoint_layout="safetensors_dynamic")
    model = model_creation_utils.from_pretrained(cfg, self.mesh)

    self.assertEqual(mock_load.call_args.kwargs["source_checkpoint_layout"], "safetensors_dynamic")
    self.assertEqual(mock_load.call_args.args[2], "/fake/hf_repo")
    for leaf in jax.tree.leaves(nnx.state(model, nnx.Param)):
      np.testing.assert_array_equal(leaf, np.full(leaf.shape, 0.5, leaf.dtype))

  @patch("maxtext.utils.model_creation_utils.checkpointing.load_state_if_possible")
  def test_validates_weights_after_a_load(self, mock_load):
    mock_load.side_effect = lambda *args, **kwargs: (None, jax.tree.map(lambda x: jnp.zeros(x.shape, x.dtype), args[5]))
    cfg = _make_config(load_parameters_path="/fake/hf_repo", source_checkpoint_layout="safetensors_dynamic")

    with patch.object(model_creation_utils, "validate_loaded_weights") as mock_validate:
      model = model_creation_utils.from_pretrained(cfg, self.mesh)

    mock_validate.assert_called_once_with(model)

  def test_does_not_validate_weights_without_a_load(self):
    with patch.object(model_creation_utils, "validate_loaded_weights") as mock_validate:
      model_creation_utils.from_pretrained(self.config, self.mesh)

    mock_validate.assert_not_called()

  @patch("maxtext.utils.model_creation_utils.checkpointing.load_state_if_possible")
  def test_load_safetensors_dynamic_frees_initial_weights(self, mock_load):
    """The model's initial weights are deleted before the loader places its copy."""
    model = model_creation_utils.from_pretrained(_make_config(), self.mesh)
    initial = jax.tree.leaves(nnx.state(model, nnx.Param))
    deleted_before_load = []

    def fake_load(*args, **kwargs):
      deleted_before_load.extend(leaf.is_deleted() for leaf in initial)
      abstract_state = args[5]
      return None, jax.tree.map(lambda x: jax.device_put(jnp.zeros(x.shape, x.dtype), x.sharding), abstract_state)

    mock_load.side_effect = fake_load
    cfg = _make_config(load_parameters_path="/fake/hf_repo", source_checkpoint_layout="safetensors_dynamic")
    model_creation_utils._load_safetensors_dynamic(model, nnx.state(model), cfg)  # pylint: disable=protected-access

    self.assertTrue(initial)
    self.assertTrue(all(deleted_before_load))

  @patch("maxtext.utils.model_creation_utils.checkpointing.load_state_if_possible")
  def test_load_safetensors_dynamic_keeps_custom_vision_projector(self, mock_load):
    """A custom vision projector, which has no HF weights, keeps its random init."""
    projector = {
        "use_multimodal": True,
        "model_name": "qwen3-vl-2b",
        "override_model_config": True,
        "scan_layers": False,
        "vision_projector_type": "customized_vision_projector",
        "vision_connector_num_layers": 2,
        "vision_connector_activation": "gelu",
        "vision_connector_use_bias": True,
        **_TINY_QWEN3_VL_VIT,
    }
    model = model_creation_utils.from_pretrained(_make_config(**projector), self.mesh)

    def is_custom(path):
      return "custom_linear" in jax.tree_util.keystr(path)

    params = jax.tree_util.tree_flatten_with_path(nnx.state(model, nnx.Param))[0]
    custom_init = {jax.tree_util.keystr(path): np.asarray(leaf) for path, leaf in params if is_custom(path)}

    def fake_load(*args, **kwargs):
      # As the loader does, return the weights it has no HF tensors for unmaterialized.
      return None, jax.tree_util.tree_map_with_path(
          lambda path, x: x if is_custom(path) else jax.device_put(jnp.full(x.shape, 0.5, x.dtype), x.sharding),
          args[5],
      )

    mock_load.side_effect = fake_load
    cfg = _make_config(load_parameters_path="/fake/hf_repo", source_checkpoint_layout="safetensors_dynamic", **projector)
    model_creation_utils._load_safetensors_dynamic(model, nnx.state(model), cfg)  # pylint: disable=protected-access

    self.assertTrue(custom_init)
    for path, leaf in jax.tree_util.tree_flatten_with_path(nnx.state(model, nnx.Param))[0]:
      expected = custom_init[jax.tree_util.keystr(path)] if is_custom(path) else np.full(leaf.shape, 0.5, leaf.dtype)
      np.testing.assert_array_equal(leaf, expected)

  # ---- checkpoint loading: mocked paths ----

  def _make_linen_metadata_mock(self):
    """Mock ocp metadata that looks like a Linen checkpoint."""
    meta = MagicMock()
    meta.item_metadata.tree.keys.return_value = ["params"]
    meta.item_metadata.tree.get.return_value = {"params": {}}
    return meta

  def _make_nnx_metadata_mock(self):
    """Mock ocp metadata that looks like an NNX checkpoint."""
    meta = MagicMock()
    meta.item_metadata.tree.keys.return_value = ["decoder"]
    meta.item_metadata.tree.get.return_value = {}
    return meta

  @patch("maxtext.utils.model_creation_utils.ocp")
  def test_load_nnx_checkpoint(self, mock_ocp):
    """NNX-format checkpoint: restored values are wrapped under a 'value' key."""
    # Echo back the `item` argument passed by from_pretrained to ckptr.restore.
    # For NNX checkpoints, item IS already {leaf: {"value": array}, ...}, so
    # returning it directly gives a correctly-structured restored dict that
    # matches the model's own state — regardless of the exact leaf count.
    mock_ckptr = MagicMock()
    mock_ckptr.metadata.return_value = self._make_nnx_metadata_mock()
    mock_ckptr.restore.side_effect = _restore_as_zeros
    mock_ocp.Checkpointer.return_value = mock_ckptr
    mock_ocp.PyTreeCheckpointHandler.return_value = MagicMock()
    mock_ocp.checkpoint_utils.construct_restore_args.return_value = {}
    mock_ocp.ArrayRestoreArgs = ocp.ArrayRestoreArgs

    cfg = _make_config(enable_checkpointing=True, load_parameters_path="gs://fake/nnx_ckpt")
    model = model_creation_utils.from_pretrained(cfg, self.mesh)
    self.assertIsInstance(model, models.Transformer)

  @patch("maxtext.utils.model_creation_utils.ocp")
  def test_load_parameters_path_forwards_multiprocessing_options(self, mock_ocp):
    """`multiprocessing_options` reaches the checkpointer restoring `load_parameters_path`."""
    self._mock_ocp_for_restore(mock_ocp, self._make_nnx_metadata_mock(), _restore_as_zeros)
    mp_options = ocp.options.MultiprocessingOptions(primary_host=0, active_processes={0})

    cfg = _make_config(enable_checkpointing=True, load_parameters_path="gs://fake/nnx_ckpt")
    model_creation_utils.from_pretrained(cfg, self.mesh, multiprocessing_options=mp_options)

    self.assertEqual(mock_ocp.PyTreeCheckpointHandler.call_args.kwargs["multiprocessing_options"], mp_options)
    self.assertEqual(mock_ocp.Checkpointer.call_args.kwargs["multiprocessing_options"], mp_options)

  @patch("maxtext.utils.model_creation_utils.jax.experimental.multihost_utils.sync_global_devices")
  @patch("maxtext.utils.model_creation_utils.subprocess.run")
  @patch("maxtext.utils.model_creation_utils.ocp")
  def test_convert_checkpoint_uses_scoped_primary_host_and_barrier(
      self, mock_ocp, mock_subprocess_run, mock_sync_global_devices
  ):
    """On-the-fly conversion uses `primary_host` and an `active_processes`-scoped barrier."""
    self._mock_ocp_for_restore(mock_ocp, self._make_nnx_metadata_mock(), _restore_as_zeros)
    mock_ocp.multihost.is_primary_host.return_value = True
    mock_ocp.multihost.unique_barrier_key.return_value = "trainer_from_pretrained_convert_checkpoint"
    mp_options = ocp.options.MultiprocessingOptions(
        primary_host=4, active_processes={4, 5}, barrier_sync_key_prefix="trainer"
    )

    with tempfile.TemporaryDirectory() as tmpdir:
      cfg = _make_config(
          enable_checkpointing=True,
          load_parameters_path="",
          convert_checkpoint_if_possible=True,
          hf_access_token="fake_token",
          base_output_directory=tmpdir,
      )
      model_creation_utils.from_pretrained(cfg, self.mesh, multiprocessing_options=mp_options)

    mock_ocp.multihost.is_primary_host.assert_called_once_with(4)
    mock_subprocess_run.assert_called_once()
    mock_sync_global_devices.assert_not_called()
    mock_ocp.multihost.unique_barrier_key.assert_called_once_with("from_pretrained_convert_checkpoint", prefix="trainer")
    mock_ocp.multihost.sync_global_processes.assert_called_once_with(
        "trainer_from_pretrained_convert_checkpoint", processes={4, 5}
    )

  def test_checkpoint_uses_value_wrapper(self):
    fn = model_creation_utils._checkpoint_uses_value_wrapper  # pylint: disable=protected-access
    param_state = nnx.state(model_creation_utils.from_pretrained(self.config, self.mesh), nnx.Param)
    fake_meta = lambda a: _FakeArrayMetadata(tuple(a.shape))  # pylint: disable=unnecessary-lambda-assignment

    pure = jax.tree.map(fake_meta, nnx.to_pure_dict(param_state))
    self.assertFalse(fn(pure, param_state))

    wrapped = jax.tree.map(lambda a: {"value": fake_meta(a)}, nnx.to_pure_dict(param_state))
    self.assertTrue(fn(wrapped, param_state))

    # Value-wrapped AQT serve-mode tree: QTensor leaves under "value" previously misdetected as pure-dict.
    wrapped_qtensor = jax.tree.map(lambda a: {"value": fake_meta(a)}, nnx.to_pure_dict(param_state))
    wo_shape = tuple(param_state["decoder"]["layers"]["mlp"]["wo"]["kernel"].get_value().shape)
    qtensor_leaf = {
        "value": {
            "qvalue": _FakeArrayMetadata(wo_shape),
            "scale": {"0": _FakeArrayMetadata((1,))},
        }
    }
    wrapped_qtensor["decoder"]["layers"]["mlp"]["wo"]["kernel"] = qtensor_leaf
    wrapped_qtensor["decoder"]["layers"]["mlp"]["qrhs"] = {"frozen": qtensor_leaf}
    self.assertTrue(fn(wrapped_qtensor, param_state))

    self.assertTrue(fn({"renamed": {"value": _FakeArrayMetadata((4, 4))}}, param_state))
    self.assertFalse(fn({"renamed": _FakeArrayMetadata((4, 4))}, param_state))
    # With no resolvable nnx.Param path, the fallback scan must not mistake a submodule that is
    # itself named `value` (the attention V projection) for a 'value' wrapper.
    self.assertIn("value", pure["decoder"]["layers"]["self_attention"])
    self.assertFalse(fn({"renamed": pure}, param_state))
    self.assertTrue(fn({"renamed": wrapped}, param_state))
    self.assertTrue(fn({"renamed": {"qrhs": {"frozen": qtensor_leaf}}}, param_state))
    self.assertFalse(fn({}, param_state))
    self.assertFalse(fn(None, param_state))

  @patch("maxtext.utils.model_creation_utils.ocp")
  def test_load_pure_dict_nnx_checkpoint(self, mock_ocp):
    """Pure-dict NNX checkpoint: leaves are arrays directly without 'value' wrapper."""
    params = nnx.to_pure_dict(
        nnx.state(
            model_creation_utils.from_pretrained(self.config, self.mesh),
            nnx.Param,
        )
    )
    fake_meta = lambda a: _FakeArrayMetadata(tuple(a.shape))  # pylint: disable=unnecessary-lambda-assignment
    metadata = MagicMock()
    metadata.item_metadata.tree = jax.tree.map(fake_meta, params)

    def restore_fn(path, item=None, **kw):
      restored = _restore_as_zeros(path, item, **kw)
      restored["decoder"]["decoder_norm"]["scale"] = restored["decoder"]["decoder_norm"]["scale"] + 7.0
      return restored

    mock_ckptr = self._mock_ocp_for_restore(mock_ocp, metadata, restore_fn)
    cfg = _make_config(
        enable_checkpointing=True,
        load_parameters_path="gs://fake/pure_dict_ckpt",
    )
    model = model_creation_utils.from_pretrained(cfg, self.mesh)
    item = mock_ckptr.restore.call_args.kwargs["item"]
    scale_target = item["decoder"]["decoder_norm"]["scale"]
    self.assertTrue(hasattr(scale_target, "shape"))
    self.assertNotIsInstance(scale_target, dict)
    leaf_keys = [getattr(path[-1], "key", path[-1]) for path, _ in jax.tree_util.tree_flatten_with_path(item)[0]]
    self.assertNotIn("value", leaf_keys)
    np.testing.assert_array_equal(np.asarray(model.decoder.decoder_norm.scale[...]), 7.0)
    np.testing.assert_array_equal(np.asarray(model.decoder.layers.mlp.wo.kernel[...]), 0.0)

  @patch("maxtext.utils.model_creation_utils.ocp")
  def test_load_value_wrapped_nnx_checkpoint(self, mock_ocp):
    """Value-wrapped NNX checkpoint: leaves are stored under a 'value' dictionary."""
    params = nnx.to_pure_dict(
        nnx.state(
            model_creation_utils.from_pretrained(self.config, self.mesh),
            nnx.Param,
        )
    )
    fake_meta = lambda a: _FakeArrayMetadata(tuple(a.shape))  # pylint: disable=unnecessary-lambda-assignment
    metadata = MagicMock()
    metadata.item_metadata.tree = jax.tree.map(lambda a: {"value": fake_meta(a)}, params)

    def restore_fn(path, item=None, **kw):
      restored = _restore_as_zeros(path, item, **kw)
      restored["decoder"]["decoder_norm"]["scale"]["value"] = restored["decoder"]["decoder_norm"]["scale"]["value"] + 7.0
      return restored

    mock_ckptr = self._mock_ocp_for_restore(mock_ocp, metadata, restore_fn)
    cfg = _make_config(
        enable_checkpointing=True,
        load_parameters_path="gs://fake/wrapped_nnx_ckpt",
    )
    model = model_creation_utils.from_pretrained(cfg, self.mesh)
    item = mock_ckptr.restore.call_args.kwargs["item"]
    scale_target = item["decoder"]["decoder_norm"]["scale"]
    self.assertIsInstance(scale_target, dict)
    self.assertIn("value", scale_target)
    self.assertTrue(hasattr(scale_target["value"], "shape"))
    leaf_keys = {getattr(path[-1], "key", path[-1]) for path, _ in jax.tree_util.tree_flatten_with_path(item)[0]}
    self.assertEqual(leaf_keys, {"value"})
    np.testing.assert_array_equal(np.asarray(model.decoder.decoder_norm.scale[...]), 7.0)
    np.testing.assert_array_equal(np.asarray(model.decoder.layers.mlp.wo.kernel[...]), 0.0)

  def test_apply_m3_default_named_sharding(self):
    mesh = jax.sharding.Mesh(jax.local_devices()[:1], ("data",))
    dummy_sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())

    def _make_states():
      # Paths mirror Qwen3_8FlashNextModel: scanned Qwen3_8CycleBlock params live under
      # `decoder.cycles.{gdn_0,gdn_1,gdn_2,qsa_3}` with a leading cycle axis (4 cycles here).
      shapes = {
          "lm_head": {"kernel": (32, 64)},
          "decoder": {
              "token_embedder": {"embedding": (6, 64)},
              "cycles": {
                  "gdn_0": {"mlp": {"experts": {"gate_up_proj": (4, 8, 32, 64)}}},
                  "qsa_3": {"self_attn": {"q_proj": {"kernel": (4, 16, 32)}}},
              },
          },
      }
      is_shape = lambda x: isinstance(x, tuple)  # pylint: disable=unnecessary-lambda-assignment
      abs_state = nnx.State(
          jax.tree.map(lambda s: nnx.Param(jax.ShapeDtypeStruct(s, jnp.float32)), shapes, is_leaf=is_shape)
      )
      sharding_state = nnx.State(jax.tree.map(lambda _: nnx.Param(dummy_sharding), shapes, is_leaf=is_shape))
      return abs_state, sharding_state

    cases = [
        (
            "single_fsdp",
            jax.sharding.AbstractMesh((4,), ("fsdp",)),
            jax.sharding.PartitionSpec("fsdp", None),
            jax.sharding.PartitionSpec(None, "fsdp"),
            jax.sharding.PartitionSpec(None, "fsdp", None, None),
            jax.sharding.PartitionSpec(None, "fsdp", None),
        ),
        (
            "data_2_fsdp_4",
            jax.sharding.AbstractMesh((2, 4), ("data", "fsdp")),
            jax.sharding.PartitionSpec("fsdp", None),
            jax.sharding.PartitionSpec(None, "fsdp"),
            jax.sharding.PartitionSpec(None, "fsdp", None, None),
            jax.sharding.PartitionSpec(None, "fsdp", None),
        ),
        (
            "data_4_fsdp_2",
            jax.sharding.AbstractMesh((4, 2), ("data", "fsdp")),
            jax.sharding.PartitionSpec("fsdp", None),
            jax.sharding.PartitionSpec("fsdp", None),
            jax.sharding.PartitionSpec(None, "fsdp", None, None),
            jax.sharding.PartitionSpec(None, "fsdp", None),
        ),
        (
            "fsdp_and_fsdp_transpose",
            jax.sharding.AbstractMesh((2, 2), ("fsdp", "fsdp_transpose")),
            jax.sharding.PartitionSpec(("fsdp", "fsdp_transpose"), None),
            jax.sharding.PartitionSpec(None, ("fsdp", "fsdp_transpose")),
            jax.sharding.PartitionSpec(None, ("fsdp", "fsdp_transpose"), None, None),
            jax.sharding.PartitionSpec(None, ("fsdp", "fsdp_transpose"), None),
        ),
        (
            "tensor_fallback",
            jax.sharding.AbstractMesh((4, 2), ("data", "tensor")),
            jax.sharding.PartitionSpec("tensor", None),
            jax.sharding.PartitionSpec("tensor", None),
            jax.sharding.PartitionSpec(None, "tensor", None, None),
            jax.sharding.PartitionSpec(None, "tensor", None),
        ),
        (
            "pure_data_unchanged",
            jax.sharding.AbstractMesh((4,), ("data",)),
            jax.sharding.PartitionSpec(),
            jax.sharding.PartitionSpec(),
            jax.sharding.PartitionSpec(),
            jax.sharding.PartitionSpec(),
        ),
    ]

    for name, target_mesh, exp_lm_head, exp_embed, exp_moe, exp_attn in cases:
      with self.subTest(mesh=name):
        abs_state, sharding_state = _make_states()
        result = model_creation_utils._apply_m3_default_named_sharding(  # pylint: disable=protected-access
            abs_state, sharding_state, target_mesh
        )
        res_dict = nnx.to_pure_dict(result)
        cycles = res_dict["decoder"]["cycles"]
        self.assertEqual(res_dict["lm_head"]["kernel"].spec, exp_lm_head)
        self.assertEqual(res_dict["decoder"]["token_embedder"]["embedding"].spec, exp_embed)
        self.assertEqual(cycles["gdn_0"]["mlp"]["experts"]["gate_up_proj"].spec, exp_moe)
        self.assertEqual(cycles["qsa_3"]["self_attn"]["q_proj"]["kernel"].spec, exp_attn)

  @patch("maxtext.utils.model_creation_utils.ocp")
  def test_load_linen_checkpoint(self, mock_ocp):
    """Linen-format checkpoint: restored values are nested under 'params'/'params'."""
    # Echo back the `item` argument passed by from_pretrained to ckptr.restore.
    # For Linen checkpoints, item IS already {"params": {"params": arrays}}, so
    # returning it directly gives a correctly-structured restored dict that
    # matches the model's own state — regardless of the exact leaf count.
    mock_ckptr = MagicMock()
    mock_ckptr.metadata.return_value = self._make_linen_metadata_mock()
    mock_ckptr.restore.side_effect = _restore_as_zeros
    mock_ocp.Checkpointer.return_value = mock_ckptr
    mock_ocp.PyTreeCheckpointHandler.return_value = MagicMock()
    mock_ocp.checkpoint_utils.construct_restore_args.return_value = {}
    mock_ocp.ArrayRestoreArgs = ocp.ArrayRestoreArgs

    cfg = _make_config(enable_checkpointing=True, load_parameters_path="gs://fake/linen_ckpt")
    model = model_creation_utils.from_pretrained(cfg, self.mesh)
    self.assertIsInstance(model, models.Transformer)

  def _mock_ocp_for_restore(self, mock_ocp, metadata, restore_fn):
    mock_ckptr = MagicMock()
    mock_ckptr.metadata.return_value = metadata
    mock_ckptr.restore.side_effect = restore_fn
    mock_ocp.Checkpointer.return_value = mock_ckptr
    mock_ocp.PyTreeCheckpointHandler.return_value = MagicMock()
    mock_ocp.checkpoint_utils.construct_restore_args.return_value = {}
    mock_ocp.ArrayRestoreArgs = ocp.ArrayRestoreArgs
    return mock_ckptr

  @patch("maxtext.utils.model_creation_utils.ocp")
  def test_load_linen_checkpoint_restores_side_collection(self, mock_ocp):
    """Variables stored only in a side collection beside "params" (e.g. MoEBiasVar) are restored."""
    params = nnx.to_pure_dict(nnx.state(model_creation_utils.from_pretrained(self.config, self.mesh), nnx.Param))
    fake_meta = lambda a: _FakeArrayMetadata(tuple(a.shape))  # pylint: disable=unnecessary-lambda-assignment
    params_meta = jax.tree.map(fake_meta, params)
    # Remove decoder_norm.scale from "params" so it lives *exclusively* in "SideVar" (disjoint collections).
    scale_meta = params_meta["decoder"].pop("decoder_norm")["scale"]
    side_meta = {"decoder": {"decoder_norm": {"scale": scale_meta}}}
    metadata = MagicMock()
    metadata.item_metadata.tree = {"params": {"params": params_meta, "SideVar": side_meta}}

    def restore_fn(path, item=None, **kw):
      restored = _restore_as_zeros(path, item, **kw)
      restored["params"]["SideVar"] = jax.tree.map(lambda x: x + 7.0, restored["params"]["SideVar"])
      return restored

    mock_ckptr = self._mock_ocp_for_restore(mock_ocp, metadata, restore_fn)
    cfg = _make_config(enable_checkpointing=True, load_parameters_path="gs://fake/linen_side_ckpt")
    model = model_creation_utils.from_pretrained(cfg, self.mesh)
    restore_item = mock_ckptr.restore.call_args.kwargs["item"]["params"]
    self.assertNotIn("decoder_norm", restore_item["params"]["decoder"])
    self.assertIn("SideVar", restore_item)
    np.testing.assert_array_equal(np.asarray(model.decoder.decoder_norm.scale[...]), 7.0)
    np.testing.assert_array_equal(np.asarray(model.decoder.layers.mlp.wo.kernel[...]), 0.0)

  def test_intersect_with_metadata_matches_integer_keys_against_string_metadata(self):
    """`nnx.to_pure_dict` emits integer keys for `nnx.List`, while Orbax stores string keys in JSON metadata."""
    target = {"decoder": {"layers": {0: {"kernel": jnp.ones((2, 2))}, 1: {"bias": jnp.zeros((2,))}}}}
    meta_tree = {"decoder": {"layers": {"0": {"kernel": _FakeArrayMetadata((2, 2))}}}}
    intersected = model_creation_utils._intersect_with_metadata(target, meta_tree)  # pylint: disable=protected-access
    self.assertEqual(list(intersected["decoder"]["layers"].keys()), [0])
    self.assertIn("kernel", intersected["decoder"]["layers"][0])

  @patch("maxtext.utils.model_creation_utils.ocp")
  def test_load_linen_checkpoint_multi_collection_missing_leaf_raises(self, mock_ocp):
    """Missing a leaf across all collections when len(ckpt_collections) > 1 raises ValueError naming the leaf."""
    params = nnx.to_pure_dict(nnx.state(model_creation_utils.from_pretrained(self.config, self.mesh), nnx.Param))
    fake_meta = lambda a: _FakeArrayMetadata(tuple(a.shape))  # pylint: disable=unnecessary-lambda-assignment
    params_meta = jax.tree.map(fake_meta, params)
    params_meta["decoder"].pop("decoder_norm")
    # SideVar carries an unrelated extra key so len(ckpt_collections) > 1, leaving decoder_norm.scale missing everywhere.
    metadata = MagicMock()
    metadata.item_metadata.tree = {"params": {"params": params_meta, "SideVar": {"unused": _FakeArrayMetadata((1,))}}}
    self._mock_ocp_for_restore(mock_ocp, metadata, _restore_as_zeros)
    cfg = _make_config(enable_checkpointing=True, load_parameters_path="gs://fake/linen_missing_multi_ckpt")
    with self.assertRaisesRegex(ValueError, r"missing 1 model leaves.*decoder/decoder_norm/scale"):
      model_creation_utils.from_pretrained(cfg, self.mesh)

  @patch("maxtext.utils.model_creation_utils.ocp")
  def test_load_linen_checkpoint_multi_collection_keeps_custom_vision_projector(self, mock_ocp):
    """Multi-collection Linen restore skips newly attached `custom_linear` projector leaves and keeps their init."""
    projector_kw = {
        "use_multimodal": True,
        "model_name": "qwen3-vl-2b",
        "override_model_config": True,
        "scan_layers": False,
        "vision_projector_type": "customized_vision_projector",
        "vision_connector_num_layers": 2,
        "vision_connector_activation": "gelu",
        "vision_connector_use_bias": True,
        **_TINY_QWEN3_VL_VIT,
    }
    base_cfg = _make_config(**projector_kw)
    rng_key = jax.random.PRNGKey(42)
    init_model = model_creation_utils.from_pretrained(base_cfg, self.mesh, rng_key=rng_key)
    params = nnx.to_pure_dict(nnx.state(init_model, nnx.Param))
    init_flat = nnx.traversals.flatten_mapping(params)
    fake_meta = lambda a: _FakeArrayMetadata(tuple(a.shape))  # pylint: disable=unnecessary-lambda-assignment
    flat_meta = nnx.traversals.flatten_mapping(jax.tree.map(fake_meta, params))
    custom_paths = [p for p in flat_meta if any("custom_linear" in str(k) for k in p)]
    self.assertTrue(custom_paths)
    custom_init = {p: np.asarray(init_flat[p]) for p in custom_paths}
    del init_model, params, init_flat
    for p in custom_paths:
      del flat_meta[p]
    params_meta = nnx.traversals.unflatten_mapping(flat_meta)
    scale_meta = params_meta["decoder"].pop("decoder_norm")["scale"]
    side_meta = {"decoder": {"decoder_norm": {"scale": scale_meta}}}
    metadata = MagicMock()
    metadata.item_metadata.tree = {"params": {"params": params_meta, "SideVar": side_meta}}

    def restore_fn(path, item=None, **kw):
      restored = _restore_as_zeros(path, item, **kw)
      restored["params"]["SideVar"] = jax.tree.map(lambda x: x + 7.0, restored["params"]["SideVar"])
      return restored

    self._mock_ocp_for_restore(mock_ocp, metadata, restore_fn)
    cfg = _make_config(enable_checkpointing=True, load_parameters_path="gs://fake/linen_multi_proj_ckpt", **projector_kw)
    model = model_creation_utils.from_pretrained(cfg, self.mesh, rng_key=rng_key)
    np.testing.assert_array_equal(np.asarray(model.decoder.decoder_norm.scale[...]), 7.0)
    restored_flat = nnx.traversals.flatten_mapping(nnx.to_pure_dict(nnx.state(model, nnx.Param)))
    self.assertTrue(any(np.any(np.asarray(restored_flat[p]) != 0) for p in custom_paths))
    for p in custom_paths:
      self.assertFalse(restored_flat[p].is_deleted())
      np.testing.assert_array_equal(np.asarray(restored_flat[p]), custom_init[p])

  @patch("maxtext.utils.model_creation_utils.ocp")
  def test_load_checkpoint_missing_variable_raises(self, mock_ocp):
    """A variable freed before restore but absent from the checkpoint fails at load time."""
    self._mock_ocp_for_restore(mock_ocp, self._make_linen_metadata_mock(), lambda path, item=None, **kw: item)
    cfg = _make_config(enable_checkpointing=True, load_parameters_path="gs://fake/linen_missing_ckpt")
    with self.assertRaisesRegex(ValueError, "has no value for"):
      model_creation_utils.from_pretrained(cfg, self.mesh)

  @patch("maxtext.utils.model_creation_utils.ocp")
  def test_load_checkpoint_with_custom_vision_projector(self, mock_ocp):
    """NNX checkpoint loading with customized_mlp vision projector runs _free_device_memory cleanly."""
    mock_ckptr = MagicMock()
    mock_ckptr.metadata.return_value = self._make_nnx_metadata_mock()
    mock_ckptr.restore.side_effect = _restore_as_zeros
    mock_ocp.Checkpointer.return_value = mock_ckptr
    mock_ocp.PyTreeCheckpointHandler.return_value = MagicMock()
    mock_ocp.checkpoint_utils.construct_restore_args.return_value = {}
    mock_ocp.ArrayRestoreArgs = ocp.ArrayRestoreArgs

    cfg = _make_config(
        enable_checkpointing=True,
        load_parameters_path="gs://fake/custom_vision_ckpt",
        use_multimodal=True,
        model_name="qwen3-vl-2b",
        override_model_config=True,
        scan_layers=False,
        vision_projector_type="customized_vision_projector",
        vision_connector_num_layers=2,
        vision_connector_activation="gelu",
        vision_connector_use_bias=True,
        **_TINY_QWEN3_VL_VIT,
    )
    model = model_creation_utils.from_pretrained(cfg, self.mesh)
    self.assertIsInstance(model, models.Transformer)

  @patch("maxtext.utils.model_creation_utils.ocp")
  def test_checkpoint_load_error_propagates(self, mock_ocp):
    """Non-mismatch exceptions during checkpoint loading should propagate directly."""
    mock_ckptr = MagicMock()
    mock_ckptr.metadata.side_effect = RuntimeError("disk on fire")
    mock_ocp.Checkpointer.return_value = mock_ckptr
    mock_ocp.PyTreeCheckpointHandler.return_value = MagicMock()

    cfg = _make_config(enable_checkpointing=True, load_parameters_path="gs://fake/bad_ckpt")
    with self.assertRaises(RuntimeError):
      model_creation_utils.from_pretrained(cfg, self.mesh)

  @patch("maxtext.utils.model_creation_utils.checkpointing.load_checkpoint_metadata")
  def test_scan_layers_mismatch_raises_error(self, mock_load_meta):
    """ValueError is raised if run specifies scan_layers=True but checkpoint specifies scan_layers=False."""
    mock_load_meta.return_value = {"scan_layers": False}

    cfg = _make_config(
        enable_checkpointing=True, load_parameters_path="gs://fake/scan_layers_false_ckpt", scan_layers=True
    )

    with self.assertRaises(ValueError) as context:
      model_creation_utils.from_pretrained(cfg, self.mesh)
    self.assertIn(
        "Configuration mismatch: Your run specifies scan_layers=True, "
        "but the checkpoint was saved with scan_layers=False",
        str(context.exception),
    )

  @patch("maxtext.utils.model_creation_utils.checkpointing.load_checkpoint_metadata")
  @patch("maxtext.utils.model_creation_utils.ocp")
  def test_scan_layers_match_no_error(self, mock_ocp, mock_load_meta):
    """If the run specifies scan_layers=True and the checkpoint matches, it proceeds without error."""
    mock_load_meta.return_value = {"scan_layers": True}

    mock_ckptr = MagicMock()
    mock_ckptr.metadata.return_value = self._make_linen_metadata_mock()
    mock_ckptr.restore.side_effect = _restore_as_zeros
    mock_ocp.Checkpointer.return_value = mock_ckptr
    mock_ocp.PyTreeCheckpointHandler.return_value = MagicMock()
    mock_ocp.checkpoint_utils.construct_restore_args.return_value = {}
    mock_ocp.ArrayRestoreArgs = ocp.ArrayRestoreArgs

    cfg = _make_config(
        enable_checkpointing=True, load_parameters_path="gs://fake/scan_layers_true_ckpt", scan_layers=True
    )

    model = model_creation_utils.from_pretrained(cfg, self.mesh)
    self.assertIsInstance(model, models.Transformer)

  @patch("maxtext.utils.model_creation_utils.checkpointing.load_checkpoint_metadata")
  @patch("maxtext.utils.model_creation_utils.ocp")
  def test_scan_layers_missing_metadata_no_error(self, mock_ocp, mock_load_meta):
    """Skip verification and proceed if custom_metadata lacks 'scan_layers'."""
    mock_load_meta.return_value = {}

    mock_ckptr = MagicMock()
    mock_ckptr.metadata.return_value = self._make_linen_metadata_mock()
    mock_ckptr.restore.side_effect = _restore_as_zeros
    mock_ocp.Checkpointer.return_value = mock_ckptr
    mock_ocp.PyTreeCheckpointHandler.return_value = MagicMock()
    mock_ocp.checkpoint_utils.construct_restore_args.return_value = {}
    mock_ocp.ArrayRestoreArgs = ocp.ArrayRestoreArgs

    cfg = _make_config(
        enable_checkpointing=True, load_parameters_path="gs://fake/scan_layers_missing_ckpt", scan_layers=True
    )

    model = model_creation_utils.from_pretrained(cfg, self.mesh)
    self.assertIsInstance(model, models.Transformer)


class _SelfChecking(nnx.Module):

  def __init__(self, ok):
    self.ok = ok

  def validate_loaded_weights(self):
    if not self.ok:
      raise ValueError("bad weights")


class _Parent(nnx.Module):

  def __init__(self, ok):
    self.plain = nnx.Linear(2, 2, rngs=nnx.Rngs(0))
    self.checked = _SelfChecking(ok)


class TestValidateLoadedWeights(unittest.TestCase):

  def test_passes_when_every_submodule_passes(self):
    model_creation_utils.validate_loaded_weights(_Parent(ok=True))

  def test_error_names_the_submodule(self):
    with self.assertRaisesRegex(ValueError, "checked: bad weights"):
      model_creation_utils.validate_loaded_weights(_Parent(ok=False))


class TestSetupDecodeStateFromNnx(unittest.TestCase):
  """Tests for setup_decode_state_from_nnx()."""

  def setUp(self):
    self.config = _make_config()
    self.mesh = _make_mesh(self.config)
    self.rng = jax.random.PRNGKey(0)

  def test_returns_linen_train_state_and_annotations(self):
    """Should return a linen TrainState whose params mirror the NNX model's nnx.Param values."""
    # Build a real (small) NNX model WITHOUT any patch active so from_pretrained
    # runs normally and produces concrete jax.Array weights.
    real_nnx_model = model_creation_utils.from_pretrained(self.config, mesh=self.mesh)

    linen_model = model_creation_utils.from_config(self.config, mesh=self.mesh, rngs=None)

    # Now patch from_pretrained so setup_decode_state_from_nnx never touches a checkpoint.
    with patch("maxtext.utils.model_creation_utils.from_pretrained", return_value=real_nnx_model) as mock_fp:
      state, state_mesh_annotations = model_creation_utils.setup_decode_state_from_nnx(
          linen_model, self.config, self.rng, self.mesh
      )

    # from_pretrained must have been called with the right model_mode.
    mock_fp.assert_called_once()
    _, call_kwargs = mock_fp.call_args
    self.assertEqual(call_kwargs.get("model_mode"), MODEL_MODE_AUTOREGRESSIVE)

    # The result should be a linen TrainState.
    self.assertIsInstance(state, train_state.TrainState)

    # Params must be nested under "params" and be non-empty concrete arrays.
    self.assertIn("params", state.params)
    param_leaves = jax.tree.leaves(state.params["params"])
    self.assertGreater(len(param_leaves), 0)
    for leaf in param_leaves:
      self.assertIsInstance(leaf, jax.Array)

    # The NNX Param values and the extracted linen params must be numerically identical.
    nnx_param_state = nnx.state(real_nnx_model, nnx.Param)
    nnx_leaves = jax.tree.leaves(nnx_param_state)
    linen_leaves = jax.tree.leaves(state.params["params"])
    self.assertEqual(len(nnx_leaves), len(linen_leaves))
    for nnx_val, linen_val in zip(nnx_leaves, linen_leaves):
      self.assertTrue(jnp.all(nnx_val == linen_val))

    # state_mesh_annotations must be returned (non-None).
    self.assertIsNotNone(state_mesh_annotations)


class TestVerifyAndSyncScanLayers(unittest.TestCase):
  """Tests for verify_and_sync_scan_layers()."""

  def setUp(self):
    self.mesh = Mesh(np.array(jax.devices()[:1]), axis_names=("x",))

  @patch("maxtext.utils.model_creation_utils.checkpointing.load_checkpoint_metadata")
  def test_sync_to_false_when_implicit(self, mock_load_meta):
    """If scan_layers is not explicit, sync scan_layers to False from checkpoint metadata."""
    mock_load_meta.return_value = {"scan_layers": False}
    # Create config without scan_layers in kwargs so it's not explicit
    cfg = _make_config(enable_checkpointing=True, load_parameters_path="gs://fake/ckpt")

    # Pre-assertions
    pydantic_cfg = getattr(cfg, "_pydantic_config", cfg)
    self.assertTrue(cfg.scan_layers)  # default is True
    self.assertNotIn("scan_layers", pydantic_cfg.model_fields_set)

    # Call verify_and_sync_scan_layers
    synced_cfg = model_creation_utils.verify_and_sync_scan_layers(cfg)

    # Post-assertions
    self.assertFalse(synced_cfg.scan_layers)
    synced_pydantic_cfg = getattr(synced_cfg, "_pydantic_config", synced_cfg)
    self.assertFalse(synced_pydantic_cfg.scan_layers)

  @patch("maxtext.utils.model_creation_utils.checkpointing.load_checkpoint_metadata")
  def test_sync_to_true_when_implicit(self, mock_load_meta):
    """If scan_layers is not explicit, sync scan_layers to True from checkpoint metadata."""
    mock_load_meta.return_value = {"scan_layers": True}
    cfg = _make_config(enable_checkpointing=True, load_parameters_path="gs://fake/ckpt")

    synced_cfg = model_creation_utils.verify_and_sync_scan_layers(cfg)
    self.assertTrue(synced_cfg.scan_layers)

  @patch("maxtext.utils.model_creation_utils.checkpointing.load_checkpoint_metadata")
  def test_explicit_match_raises_no_error(self, mock_load_meta):
    """If scan_layers is explicit and matches checkpoint metadata, no error is raised."""
    mock_load_meta.return_value = {"scan_layers": True}
    cfg = _make_config(enable_checkpointing=True, load_parameters_path="gs://fake/ckpt", scan_layers=True)

    # Pre-assertions
    pydantic_cfg = getattr(cfg, "_pydantic_config", cfg)
    self.assertTrue(cfg.scan_layers)
    self.assertIn("scan_layers", pydantic_cfg.model_fields_set)

    synced_cfg = model_creation_utils.verify_and_sync_scan_layers(cfg)
    self.assertTrue(synced_cfg.scan_layers)

  @patch("maxtext.utils.model_creation_utils.checkpointing.load_checkpoint_metadata")
  def test_explicit_mismatch_raises_value_error(self, mock_load_meta):
    """If scan_layers is explicit and mismatches checkpoint metadata, ValueError is raised."""
    mock_load_meta.return_value = {"scan_layers": False}
    cfg = _make_config(enable_checkpointing=True, load_parameters_path="gs://fake/ckpt", scan_layers=True)

    # Pre-assertions
    pydantic_cfg = getattr(cfg, "_pydantic_config", cfg)
    self.assertTrue(cfg.scan_layers)
    self.assertIn("scan_layers", pydantic_cfg.model_fields_set)

    with self.assertRaises(ValueError) as context:
      model_creation_utils.verify_and_sync_scan_layers(cfg)

    self.assertIn("Configuration mismatch", str(context.exception))

  @patch("maxtext.utils.model_creation_utils.checkpointing.load_checkpoint_metadata")
  def test_safetensors_dynamic_skips_metadata(self, mock_load_meta):
    """A safetensors_dynamic source has no Orbax metadata to read."""
    cfg = _make_config(
        enable_checkpointing=True,
        load_parameters_path="hf://org/repo",
        source_checkpoint_layout="safetensors_dynamic",
    )

    synced_cfg = model_creation_utils.verify_and_sync_scan_layers(cfg)

    mock_load_meta.assert_not_called()
    self.assertIs(synced_cfg, cfg)

  @patch("maxtext.utils.model_creation_utils.checkpointing.load_checkpoint_metadata")
  @patch("maxtext.utils.model_creation_utils.max_logging.log")
  def test_sync_log_and_early_return(self, mock_log, mock_load_meta):
    """Test that we log only when auto-resolution actually changes scan_layers, and early return otherwise."""
    # Scenario A: saved_scan_layers == config.scan_layers (default True).
    # Since they match, it should return early, and NO log should be printed.
    mock_load_meta.return_value = {"scan_layers": True}
    cfg = _make_config(enable_checkpointing=True, load_parameters_path="gs://fake/ckpt")
    mock_log.reset_mock()

    synced_cfg = model_creation_utils.verify_and_sync_scan_layers(cfg)
    self.assertTrue(synced_cfg.scan_layers)
    mock_log.assert_not_called()

    # Scenario B: saved_scan_layers (False) != config.scan_layers (default True), and is not explicit (implicit).
    # It should log the auto-resolution and update scan_layers to False.
    mock_load_meta.return_value = {"scan_layers": False}
    cfg2 = _make_config(enable_checkpointing=True, load_parameters_path="gs://fake/ckpt")
    mock_log.reset_mock()

    synced_cfg2 = model_creation_utils.verify_and_sync_scan_layers(cfg2)
    self.assertFalse(synced_cfg2.scan_layers)
    mock_log.assert_called_once_with("Setting scan_layers=False loaded from checkpoint metadata.")


class TestFromPretrainedAuth(unittest.TestCase):
  """Tests for Hugging Face authentication in from_pretrained."""

  def setUp(self):
    super().setUp()
    # Fake `gs://` checkpoint paths must not hit the filesystem.
    pytree_meta_patcher = patch.object(model_creation_utils, "_has_pytree_metadata", return_value=False)
    pytree_meta_patcher.start()
    self.addCleanup(pytree_meta_patcher.stop)
    self._meta_patcher = patch.object(
        model_creation_utils.checkpointing,
        "load_checkpoint_metadata",
        return_value={},
    )
    self._meta_patcher.start()
    self.addCleanup(self._meta_patcher.stop)

  def _make_nnx_metadata_mock(self):
    meta = MagicMock()
    meta.item_metadata.tree.keys.return_value = ["decoder"]
    meta.item_metadata.tree.get.return_value = {}
    return meta

  @patch("maxtext.utils.model_creation_utils.ocp")
  @patch("maxtext.utils.model_creation_utils.subprocess.run")
  @patch("maxtext.utils.model_creation_utils.get_token")
  @patch("maxtext.utils.model_creation_utils.epath.Path")
  def test_auth_success_with_config_token(self, mock_path, mock_get_token, mock_run, mock_ocp):
    config = _make_config(
        convert_checkpoint_if_possible=True,
        base_output_directory="gs://fake_bucket/fake_run",
        hf_access_token="config_token",
    )
    mesh = _make_mesh(config)

    mock_ckpt_path = MagicMock()
    mock_ckpt_path.exists.return_value = False
    mock_path.return_value.__truediv__.return_value.__truediv__.return_value = mock_ckpt_path

    mock_ckptr = MagicMock()
    mock_ckptr.metadata.return_value = self._make_nnx_metadata_mock()
    mock_ckptr.restore.side_effect = _restore_as_zeros
    mock_ocp.Checkpointer.return_value = mock_ckptr
    mock_ocp.checkpoint_utils.construct_restore_args.return_value = {}
    mock_ocp.ArrayRestoreArgs = ocp.ArrayRestoreArgs

    model = model_creation_utils.from_pretrained(config, mesh)
    self.assertIsInstance(model, models.Transformer)

    mock_run.assert_called_once()
    called_env = mock_run.call_args[1].get("env", {})
    self.assertEqual(called_env.get("HF_TOKEN"), "config_token")
    mock_get_token.assert_not_called()

  @patch("maxtext.utils.model_creation_utils.ocp")
  @patch("maxtext.utils.model_creation_utils.subprocess.run")
  @patch("maxtext.utils.model_creation_utils.get_token")
  @patch("maxtext.utils.model_creation_utils.epath.Path")
  def test_auth_success_with_cached_token(self, mock_path, mock_get_token, mock_run, mock_ocp):
    config = _make_config(
        convert_checkpoint_if_possible=True,
        base_output_directory="gs://fake_bucket/fake_run",
        hf_access_token="",
    )
    mesh = _make_mesh(config)

    mock_ckpt_path = MagicMock()
    mock_ckpt_path.exists.return_value = False
    mock_path.return_value.__truediv__.return_value.__truediv__.return_value = mock_ckpt_path

    mock_get_token.return_value = "cached_token"

    mock_ckptr = MagicMock()
    mock_ckptr.metadata.return_value = self._make_nnx_metadata_mock()
    mock_ckptr.restore.side_effect = _restore_as_zeros
    mock_ocp.Checkpointer.return_value = mock_ckptr
    mock_ocp.checkpoint_utils.construct_restore_args.return_value = {}
    mock_ocp.ArrayRestoreArgs = ocp.ArrayRestoreArgs

    model = model_creation_utils.from_pretrained(config, mesh)
    self.assertIsInstance(model, models.Transformer)

    mock_get_token.assert_called_once()
    mock_run.assert_called_once()
    called_env = mock_run.call_args[1].get("env", {})
    self.assertEqual(called_env.get("HF_TOKEN"), "cached_token")

  @patch("maxtext.utils.model_creation_utils.ocp")
  @patch("maxtext.utils.model_creation_utils.subprocess.run")
  @patch("maxtext.utils.model_creation_utils.get_token")
  @patch("maxtext.utils.model_creation_utils.epath.Path")
  def test_auth_failure_no_token(self, mock_path, mock_get_token, mock_run, mock_ocp):
    config = _make_config(
        convert_checkpoint_if_possible=True,
        base_output_directory="gs://fake_bucket/fake_run",
        hf_access_token="",
    )
    mesh = _make_mesh(config)

    mock_ckpt_path = MagicMock()
    mock_ckpt_path.exists.return_value = False
    mock_path.return_value.__truediv__.return_value.__truediv__.return_value = mock_ckpt_path

    mock_get_token.return_value = None

    with self.assertRaisesRegex(ValueError, "hf_access_token must be provided"):
      model_creation_utils.from_pretrained(config, mesh)

    mock_run.assert_not_called()

  def test_gemma4_12b_abstract_model_shapes_and_param_count(self):
    cfg = pyconfig.initialize(
        [sys.argv[0], get_test_config_path()],
        model_name="gemma4-12b",
        run_name="test",
        enable_checkpointing=False,
        skip_jax_distributed_system=True,
        per_device_batch_size=1.0,
        scan_layers=False,
    )
    mesh = _make_mesh(cfg)
    _, abstract_model = model_creation_utils.create_nnx_abstract_model(
        cfg, mesh, jax.local_devices()[:1], MODEL_MODE_TRAIN, jax.random.PRNGKey(0)
    )
    flat_params = nnx.to_flat_state(nnx.state(abstract_model, nnx.Param))
    param_shapes = {".".join(str(p) for p in path): val.shape for path, val in flat_params}
    with self.subTest(name="token_embedder"):
      self.assertEqual(param_shapes["token_embedder.embedding"], (262144, 3840))
    with self.subTest(name="local_layer"):
      self.assertEqual(param_shapes["decoder.layers_0.self_attention.query.kernel"], (3840, 16, 256))
      self.assertEqual(param_shapes["decoder.layers_0.self_attention.key.kernel"], (3840, 8, 256))
      self.assertEqual(param_shapes["decoder.layers_0.self_attention.value.kernel"], (3840, 8, 256))
      self.assertEqual(param_shapes["decoder.layers_0.mlp.wi_0.kernel"], (3840, 15360))
    with self.subTest(name="global_layer"):
      self.assertEqual(param_shapes["decoder.layers_5.self_attention.query.kernel"], (3840, 16, 512))
      self.assertEqual(param_shapes["decoder.layers_5.self_attention.key.kernel"], (3840, 1, 512))
      self.assertNotIn("decoder.layers_5.self_attention.value.kernel", param_shapes)
      self.assertNotIn("decoder.logits_dense.kernel", param_shapes)
    with self.subTest(name="total_params"):
      total_params = sum(int(np.prod(val.shape)) for _, val in flat_params)
      # 262144*3840 (emb) + 3840 (norm) + 40*local + 8*global = 11,907,350,320 text params.
      self.assertEqual(total_params, 11_907_350_320)

  def test_gemma4_12b_scanned_abstract_model_shapes_and_param_count(self):
    """Scanned `gemma4-12b` packs 48 layers into 8x(5 local + 1 global) blocks with exact param count."""
    cfg = pyconfig.initialize(
        [sys.argv[0], get_test_config_path()],
        model_name="gemma4-12b",
        run_name="test",
        enable_checkpointing=False,
        skip_jax_distributed_system=True,
        per_device_batch_size=1.0,
        scan_layers=True,
    )
    mesh = _make_mesh(cfg)
    _, abstract_model = model_creation_utils.create_nnx_abstract_model(
        cfg, mesh, jax.local_devices()[:1], MODEL_MODE_TRAIN, jax.random.PRNGKey(0)
    )
    flat_params = nnx.to_flat_state(nnx.state(abstract_model, nnx.Param))
    param_shapes = {".".join(str(p) for p in path): val.shape for path, val in flat_params}
    with self.subTest(name="token_embedder"):
      self.assertEqual(param_shapes["token_embedder.embedding"], (262144, 3840))
    with self.subTest(name="scanned_blocks_present"):
      self.assertTrue(any(k.startswith("decoder.scanned_blocks.") for k in param_shapes))
      self.assertFalse(any(k.startswith("decoder.layers_remainder.") for k in param_shapes))
    with self.subTest(name="global_k_eq_v_no_value_proj"):
      self.assertNotIn("decoder.logits_dense.kernel", param_shapes)
      self.assertFalse(any("global_layer.self_attention.value.kernel" in k for k in param_shapes))
    with self.subTest(name="total_params"):
      total_params = sum(int(np.prod(val.shape)) for _, val in flat_params)
      self.assertEqual(total_params, 11_907_350_320)

  def test_gemma4_12b_use_multimodal_raises_value_error(self):
    with self.assertRaisesRegex(ValueError, "Multimodal is not yet supported for gemma4-12b"):
      pyconfig.initialize(
          [sys.argv[0], get_test_config_path()],
          model_name="gemma4-12b",
          run_name="test",
          enable_checkpointing=False,
          skip_jax_distributed_system=True,
          use_multimodal=True,
      )


class TestFromPretrainedPathwaysZarr2(unittest.TestCase):
  """Tests for Pathways Zarr v2 handler registration in from_pretrained."""

  def setUp(self):
    super().setUp()
    # Fake `gs://` checkpoint paths must not hit the filesystem.
    pytree_meta_patcher = patch.object(model_creation_utils, "_has_pytree_metadata", return_value=False)
    pytree_meta_patcher.start()
    self.addCleanup(pytree_meta_patcher.stop)
    metadata_patcher = patch.object(
        model_creation_utils.checkpointing,
        "load_checkpoint_metadata",
        return_value={},
    )
    metadata_patcher.start()
    self.addCleanup(metadata_patcher.stop)
    is_ocdbt_patcher = patch.object(
        model_creation_utils.ocp.type_handlers,
        "is_ocdbt_checkpoint",
        return_value=False,
    )
    is_ocdbt_patcher.start()
    self.addCleanup(is_ocdbt_patcher.stop)

  def _make_nnx_metadata_mock(self):
    metadata = MagicMock()
    metadata.item_metadata.tree.keys.return_value = ["decoder"]
    metadata.item_metadata.tree.get.return_value = {}
    return metadata

  def _build_registry(self, config):
    # pylint: disable-next=protected-access
    return model_creation_utils._create_pathways_registry(config)

  def _snapshot_global_handlers(self):
    handlers = {}
    for handler_type in ocp.type_handlers.supported_types():
      handlers[handler_type] = ocp.type_handlers.get_type_handler(
          handler_type,
      )
    return handlers

  def test_from_pretrained_uses_scoped_registry_on_pathways_zarr2(self):
    config = _make_config(
        load_parameters_path="gs://fake_bucket/fake_ckpt",
        checkpoint_storage_use_ocdbt=False,
        checkpoint_storage_use_zarr3=False,
    )
    mesh = _make_mesh(config)
    original_handlers = self._snapshot_global_handlers()
    array_typestr = original_handlers[jax.Array].typestr()
    fake_pathways_handler = MagicMock(spec=ocp.type_handlers.ArrayHandler)
    fake_pathways_handler.typestr.return_value = array_typestr
    pathways_client = types.SimpleNamespace(runtime_type="pathways")
    pathways_device = types.SimpleNamespace(client=pathways_client)
    call_order = []

    def _fake_register(**_):
      call_order.append("register")
      ocp.type_handlers.register_type_handler(
          jax.Array,
          fake_pathways_handler,
          override=True,
      )

    mock_checkpointer = MagicMock()
    mock_checkpointer.metadata.return_value = self._make_nnx_metadata_mock()
    mock_checkpointer.restore.side_effect = _restore_as_zeros

    def _fake_pytree_handler(**kwargs):
      call_order.append("pytree_handler")
      return kwargs

    with (
        patch.object(jax, "devices", return_value=[pathways_device]),
        patch.object(
            ocp.pathways,
            "register_type_handlers",
            side_effect=_fake_register,
        ) as mock_register,
        patch.object(
            ocp,
            "PyTreeCheckpointHandler",
            side_effect=_fake_pytree_handler,
        ) as mock_handler,
        patch.object(ocp, "Checkpointer", return_value=mock_checkpointer),
        patch.object(
            ocp.checkpoint_utils,
            "construct_restore_args",
            return_value={},
        ),
    ):
      model = model_creation_utils.from_pretrained(config, mesh)

    self.assertIsInstance(model, models.Transformer)
    mock_register.assert_called_once()
    mock_handler.assert_called_once()
    self.assertEqual(call_order, ["register", "pytree_handler"])
    scoped_registry = mock_handler.call_args.kwargs["type_handler_registry"]
    self.assertIs(scoped_registry.get(jax.Array), fake_pathways_handler)
    self.assertEqual(self._snapshot_global_handlers(), original_handlers)

  def test_pathways_client_attr_and_colocated_options(self):
    config = _make_config(
        load_parameters_path="gs://fake_bucket/fake_ckpt",
        checkpoint_storage_use_ocdbt=False,
        checkpoint_storage_use_zarr3=False,
        enable_single_controller=True,
        colocated_python_checkpointing=True,
        enable_single_replica_ckpt_restoring=True,
    )
    mesh = _make_mesh(config)
    original_handlers = self._snapshot_global_handlers()
    pathways_client = types.SimpleNamespace(pathways=object())
    pathways_device = types.SimpleNamespace(client=pathways_client)
    mock_checkpointer = MagicMock()
    mock_checkpointer.metadata.return_value = self._make_nnx_metadata_mock()
    mock_checkpointer.restore.side_effect = _restore_as_zeros

    with (
        patch.object(jax, "devices", return_value=[pathways_device]),
        patch.object(
            ocp.pathways,
            "register_type_handlers",
            wraps=ocp.pathways.register_type_handlers,
        ) as mock_register,
        patch.object(
            ocp,
            "PyTreeCheckpointHandler",
            wraps=ocp.PyTreeCheckpointHandler,
        ) as mock_handler,
        patch.object(ocp, "Checkpointer", return_value=mock_checkpointer),
        patch.object(
            ocp.checkpoint_utils,
            "construct_restore_args",
            return_value={},
        ),
    ):
      model = model_creation_utils.from_pretrained(config, mesh)

    self.assertIsInstance(model, models.Transformer)
    expected_impl = ocp.pathways.CheckpointingImpl.from_options(
        use_colocated_python=True,
        use_persistence_array_handler=True,
    )
    mock_register.assert_called_once_with(
        use_single_replica_array_handler=False,
        checkpointing_impl=expected_impl,
    )
    scoped_registry = mock_handler.call_args.kwargs["type_handler_registry"]
    array_handler = scoped_registry.get(jax.Array)
    self.assertIsInstance(array_handler, ocp.type_handlers.ArrayHandler)
    self.assertNotIsInstance(
        array_handler,
        ocp.type_handlers.SingleReplicaArrayHandler,
    )
    self.assertEqual(self._snapshot_global_handlers(), original_handlers)

  def test_skips_registration_for_ocdbt_zarr3_or_non_pathways(self):
    pathways_client = types.SimpleNamespace(runtime_type="pathways")
    pathways_device = types.SimpleNamespace(client=pathways_client)
    cpu_device = types.SimpleNamespace(
        client=types.SimpleNamespace(runtime_type="tfrt"),
    )
    cases = [
        ("ocdbt", [pathways_device], True, False),
        ("zarr3", [pathways_device], False, True),
        ("non_pathways", [cpu_device], False, False),
    ]
    for name, devices, use_ocdbt, use_zarr3 in cases:
      with self.subTest(case=name):
        config = _make_config(
            load_parameters_path="gs://fake_bucket/fake_ckpt",
            checkpoint_storage_use_ocdbt=use_ocdbt,
            checkpoint_storage_use_zarr3=use_zarr3,
        )
        with (
            patch.object(jax, "devices", return_value=devices),
            patch.object(
                ocp.pathways,
                "register_type_handlers",
            ) as mock_register,
        ):
          registry = self._build_registry(config)
        self.assertIsNone(registry)
        mock_register.assert_not_called()

  def test_colocated_python_registers_for_ocdbt_and_zarr3(self):
    pathways_client = types.SimpleNamespace(runtime_type="pathways")
    pathways_device = types.SimpleNamespace(client=pathways_client)
    for use_ocdbt, use_zarr3 in ((True, False), (False, True), (True, True)):
      with self.subTest(use_ocdbt=use_ocdbt, use_zarr3=use_zarr3):
        config = _make_config(
            load_parameters_path="gs://fake_bucket/fake_ckpt",
            checkpoint_storage_use_ocdbt=use_ocdbt,
            checkpoint_storage_use_zarr3=use_zarr3,
            enable_single_controller=True,
            colocated_python_checkpointing=True,
        )
        with (
            patch.object(jax, "devices", return_value=[pathways_device]),
            patch.object(ocp.pathways, "register_type_handlers") as mock_register,
        ):
          registry = self._build_registry(config)
        self.assertIsNotNone(registry)
        mock_register.assert_called_once_with(
            use_single_replica_array_handler=False,
            checkpointing_impl=ocp.pathways.CheckpointingImpl.COLOCATED_PYTHON,
        )

  def test_fallback_on_registration_error_restores_global_registry(self):
    config = _make_config(
        load_parameters_path="gs://fake_bucket/fake_ckpt",
        checkpoint_storage_use_ocdbt=False,
        checkpoint_storage_use_zarr3=False,
    )
    original_handlers = self._snapshot_global_handlers()
    pathways_client = types.SimpleNamespace(runtime_type="pathways")
    pathways_device = types.SimpleNamespace(client=pathways_client)
    fake_scalar_handler = MagicMock(spec=ocp.type_handlers.ScalarHandler)
    fake_scalar_handler.typestr.return_value = original_handlers[int].typestr()
    numpy_typestr = original_handlers[np.ndarray].typestr()
    fake_numpy_handler = MagicMock(spec=ocp.type_handlers.NumpyHandler)
    fake_numpy_handler.typestr.return_value = numpy_typestr
    errors = (ImportError("missing dep"), NotImplementedError("oss"))
    for error in errors:

      def _partial_register_then_fail(*_, exc=error, **__):
        ocp.type_handlers.register_type_handler(
            int,
            fake_scalar_handler,
            override=True,
        )
        ocp.type_handlers.register_type_handler(
            np.ndarray,
            fake_numpy_handler,
            override=True,
        )
        raise exc

      with (
          patch.object(jax, "devices", return_value=[pathways_device]),
          patch.object(
              ocp.pathways,
              "register_type_handlers",
              side_effect=_partial_register_then_fail,
          ),
      ):
        registry = self._build_registry(config)
      self.assertIsNone(registry)
      self.assertEqual(self._snapshot_global_handlers(), original_handlers)


class PretrainedOcdbtRestoreDecouplingTest(absltest.TestCase):
  """Tests decoupling pretrained OCDBT/Zarr3 restore from save format flags."""

  def _save_tiny_checkpoint(
      self,
      ckpt_dir: epath.Path,
      *,
      use_ocdbt: bool,
      use_zarr3: bool,
  ) -> jax.Array:
    """Saves a one-array checkpoint in the given format and returns the array."""
    arr = jnp.arange(16, dtype=jnp.float32).reshape(4, 4)
    handler = ocp.PyTreeCheckpointHandler(
        use_ocdbt=use_ocdbt,
        use_zarr3=use_zarr3,
    )
    saver = ocp.Checkpointer(handler)
    saver.save(ckpt_dir, args=ocp.args.PyTreeSave({"params": {"w": arr}}))
    return arr

  def _make_fake_pathways_persistence_handler(
      self,
      class_name: str = "CloudPathwaysArrayHandler",
  ) -> ocp.type_handlers.ArrayHandler:
    """Returns a handler named `class_name` that fails like a Zarr v2-only reader."""

    async def _fail_deserialize(self, infos, args=None):
      del self, args
      raise FileNotFoundError(f"NOT_FOUND {infos[0].parent_dir}/{infos[0].name}/.zarray")

    handler_cls = type(
        class_name,
        (ocp.type_handlers.ArrayHandler,),
        {"deserialize": _fail_deserialize},
    )
    return handler_cls()

  def _make_target(
      self,
      arr: jax.Array,
  ) -> dict[str, dict[str, jax.ShapeDtypeStruct]]:
    return {
        "params": {
            "w": jax.ShapeDtypeStruct(
                arr.shape,
                arr.dtype,
                sharding=arr.sharding,
            )
        }
    }

  def _resolve(self, config):
    return _resolve_pretrained_restore_checkpointer_and_metadata(config)

  def test_ocdbt_and_zarr3_restore_bypasses_pathways_persistence_handler(self):
    ckpts = []
    for use_ocdbt, use_zarr3 in ((True, False), (True, True), (False, True)):
      ckpt_dir = epath.Path(self.create_tempdir().full_path) / f"ckpt_{int(use_ocdbt)}_{int(use_zarr3)}"
      expected = self._save_tiny_checkpoint(
          ckpt_dir,
          use_ocdbt=use_ocdbt,
          use_zarr3=use_zarr3,
      )
      ckpts.append((use_ocdbt, use_zarr3, ckpt_dir, expected))

    orig_handler = ocp.type_handlers.get_type_handler(jax.Array)
    try:
      handler_names = (
          "CloudPathwaysArrayHandler",
          "PathwaysPersistenceArrayHandler",
      )
      for handler_name in handler_names:
        fake_pw_handler = self._make_fake_pathways_persistence_handler(handler_name)
        ocp.type_handlers.register_type_handler(
            jax.Array,
            fake_pw_handler,
            override=True,
        )
        for use_ocdbt, use_zarr3, ckpt_dir, expected in ckpts:
          with self.subTest(
              handler=handler_name,
              use_ocdbt=use_ocdbt,
              use_zarr3=use_zarr3,
          ):
            target = self._make_target(expected)
            restore_args = ocp.checkpoint_utils.construct_restore_args(target)
            # Without decoupling, the Pathways handler fails on OCDBT/Zarr3.
            naive_handler = ocp.PyTreeCheckpointHandler(
                use_ocdbt=False,
                use_zarr3=False,
            )
            naive_ckptr = ocp.Checkpointer(naive_handler)
            with self.assertRaisesRegex(FileNotFoundError, r"\.zarray"):
              naive_ckptr.restore(
                  ckpt_dir,
                  item=target,
                  transforms={},
                  restore_args=restore_args,
              )

            config = _make_config(
                load_parameters_path=str(ckpt_dir),
                checkpoint_storage_use_ocdbt=False,
                checkpoint_storage_use_zarr3=False,
            )
            with patch.object(model_creation_utils.max_logging, "warning") as mock_warning:
              ckptr, metadata = self._resolve(config)
            mock_warning.assert_called()
            self.assertIsNotNone(metadata)
            restored = ckptr.restore(
                ckpt_dir,
                item=target,
                transforms={},
                restore_args=restore_args,
            )
            self.assertTrue(bool(jnp.array_equal(restored["params"]["w"], expected)))
            # Global registry must stay intact for Pathways persistence saves.
            self.assertIs(
                ocp.type_handlers.get_type_handler(jax.Array),
                fake_pw_handler,
            )
    finally:
      ocp.type_handlers.register_type_handler(
          jax.Array,
          orig_handler,
          override=True,
      )

  def test_plain_zarr2_restore_retains_pathways_persistence_handler(self):
    ckpt_dir = epath.Path(self.create_tempdir().full_path) / "zarr2"
    expected = self._save_tiny_checkpoint(
        ckpt_dir,
        use_ocdbt=False,
        use_zarr3=False,
    )

    orig_handler = ocp.type_handlers.get_type_handler(jax.Array)
    fake_pw_handler = self._make_fake_pathways_persistence_handler()
    ocp.type_handlers.register_type_handler(
        jax.Array,
        fake_pw_handler,
        override=True,
    )
    try:
      config = _make_config(
          load_parameters_path=str(ckpt_dir),
          checkpoint_storage_use_ocdbt=False,
          checkpoint_storage_use_zarr3=False,
      )
      ckptr, metadata = self._resolve(config)
      self.assertIsNotNone(metadata)
      # Plain Zarr2 keeps the Pathways handler for worker-side reads.
      target = self._make_target(expected)
      restore_args = ocp.checkpoint_utils.construct_restore_args(target)
      with self.assertRaisesRegex(FileNotFoundError, r"\.zarray"):
        ckptr.restore(
            ckpt_dir,
            item=target,
            transforms={},
            restore_args=restore_args,
        )
    finally:
      ocp.type_handlers.register_type_handler(
          jax.Array,
          orig_handler,
          override=True,
      )

  def test_controller_side_restore_warns_only_on_pathways(self):
    config = _make_config(load_parameters_path="gs://fake_bucket/fake_ckpt")
    pathways_device = types.SimpleNamespace(client=types.SimpleNamespace(runtime_type="pathways"))
    cpu_device = types.SimpleNamespace(client=types.SimpleNamespace(runtime_type="tfrt"))
    for devices, expect_warning in (([pathways_device], True), ([cpu_device], False)):
      with (
          self.subTest(expect_warning=expect_warning),
          patch.object(jax, "devices", return_value=devices),
          patch.object(model_creation_utils.max_logging, "warning") as mock_warning,
      ):
        # pylint: disable-next=protected-access
        registry = model_creation_utils._build_pretrained_restore_type_handler_registry(
            config, use_ocdbt=True, use_zarr3=False
        )
        self.assertIsNone(registry)
        self.assertEqual(mock_warning.called, expect_warning)

  def test_on_disk_ocdbt_and_zarr3_bypass_native_pathways_zarr2_registry(self):
    ocdbt_dir = epath.Path(self.create_tempdir().full_path) / "ocdbt_zarr2"
    zarr3_dir = epath.Path(self.create_tempdir().full_path) / "plain_zarr3"
    expected_ocdbt = self._save_tiny_checkpoint(
        ocdbt_dir,
        use_ocdbt=True,
        use_zarr3=False,
    )
    expected_zarr3 = self._save_tiny_checkpoint(
        zarr3_dir,
        use_ocdbt=False,
        use_zarr3=True,
    )

    pathways_device = types.SimpleNamespace(client=types.SimpleNamespace(runtime_type="pathways"))
    fake_pw_handler = self._make_fake_pathways_persistence_handler("PathwaysPersistenceArrayHandler")

    def _fake_register(**_):
      ocp.type_handlers.register_type_handler(
          jax.Array,
          fake_pw_handler,
          override=True,
      )

    with (
        patch.object(jax, "devices", return_value=[pathways_device]),
        patch.object(
            ocp.pathways,
            "register_type_handlers",
            side_effect=_fake_register,
        ) as mock_register,
    ):
      # OCDBT is detected before checkpointer creation (no Zarr2 handler).
      ocdbt_cfg = _make_config(
          load_parameters_path=str(ocdbt_dir),
          checkpoint_storage_use_ocdbt=False,
          checkpoint_storage_use_zarr3=False,
      )
      ckptr, metadata = self._resolve(ocdbt_cfg)
      self.assertIsNotNone(metadata)
      mock_register.assert_not_called()
      target = self._make_target(expected_ocdbt)
      restore_args = ocp.checkpoint_utils.construct_restore_args(target)
      restored = ckptr.restore(
          ocdbt_dir,
          item=target,
          transforms={},
          restore_args=restore_args,
      )
      self.assertTrue(bool(jnp.array_equal(restored["params"]["w"], expected_ocdbt)))

      # Plain Zarr3 reveals use_zarr3=True in metadata and drops Zarr2 handler.
      zarr3_cfg = _make_config(
          load_parameters_path=str(zarr3_dir),
          checkpoint_storage_use_ocdbt=False,
          checkpoint_storage_use_zarr3=False,
      )
      ckptr_z3, metadata_z3 = self._resolve(zarr3_cfg)
      self.assertIsNotNone(metadata_z3)
      target_z3 = self._make_target(expected_zarr3)
      restore_args_z3 = ocp.checkpoint_utils.construct_restore_args(target_z3)
      restored_z3 = ckptr_z3.restore(
          zarr3_dir,
          item=target_z3,
          transforms={},
          restore_args=restore_args_z3,
      )
      self.assertTrue(bool(jnp.array_equal(restored_z3["params"]["w"], expected_zarr3)))


class TestPretrainedPartialRestore(absltest.TestCase):
  """Tests PyTree `_METADATA` partial_restore dispatch and real Orbax round-trips."""

  def _make_nnx_metadata_mock(self):
    """Returns a minimal mocked NNX Orbax metadata object."""
    meta = MagicMock()
    meta.item_metadata.tree.keys.return_value = ["decoder"]
    meta.item_metadata.tree.get.return_value = {}
    return meta

  def _make_mock_checkpointer(self, mock_ocp, restore_fn):
    """Configures a mocked Orbax checkpointer using real `PyTreeRestore` args."""
    mock_ckptr = MagicMock()
    mock_ckptr.metadata.return_value = self._make_nnx_metadata_mock()
    mock_ckptr.restore.side_effect = restore_fn
    mock_ocp.Checkpointer.return_value = mock_ckptr
    mock_ocp.PyTreeCheckpointHandler.return_value = MagicMock()
    mock_ocp.checkpoint_utils.construct_restore_args.return_value = {}
    mock_ocp.ArrayRestoreArgs = ocp.ArrayRestoreArgs
    mock_ocp.args.PyTreeRestore = ocp.args.PyTreeRestore
    return mock_ckptr

  def _save_and_partial_restore(
      self,
      *,
      use_ocdbt: bool,
      use_zarr3: bool,
  ) -> tuple[bool, dict[str, dict[str, jax.Array]], jax.Array]:
    """Saves a checkpoint with an extra key and restores only the target key via `partial_restore=True`."""
    ckpt_dir = epath.Path(self.create_tempdir().full_path) / f"partial_{int(use_ocdbt)}_{int(use_zarr3)}"
    kept = jnp.arange(8, dtype=jnp.float32).reshape(2, 4)
    saved = {
        "params": {
            "kept": kept,
            "extra_unused": jnp.ones((2, 4), dtype=jnp.float32) * 9.0,
        }
    }
    saver = ocp.Checkpointer(ocp.PyTreeCheckpointHandler(use_ocdbt=use_ocdbt, use_zarr3=use_zarr3))
    saver.save(ckpt_dir, args=ocp.args.PyTreeSave(saved))
    # pylint: disable-next=protected-access
    has_meta = model_creation_utils._has_pytree_metadata(ckpt_dir)

    cfg = _make_config(
        load_parameters_path=str(ckpt_dir),
        checkpoint_storage_use_ocdbt=use_ocdbt,
        checkpoint_storage_use_zarr3=use_zarr3,
    )
    ckptr, _ = _resolve_pretrained_restore_checkpointer_and_metadata(cfg)
    mesh = Mesh(np.array(jax.devices()[:1]), axis_names=("x",))
    sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
    target = {
        "params": {
            "kept": jax.ShapeDtypeStruct((2, 4), jnp.float32, sharding=sharding),
        }
    }
    restore_args = ocp.checkpoint_utils.construct_restore_args(target)
    restored = ckptr.restore(
        ckpt_dir,
        args=ocp.args.PyTreeRestore(item=target, restore_args=restore_args, partial_restore=True),
    )
    return has_meta, restored, kept

  def _save_real_model_checkpoint(
      self,
      *,
      ckpt_format: str,
      add_extra_keys: bool = False,
      drop_decoder_norm: bool = False,
  ) -> tuple[epath.Path, jax.Array, jax.Array]:
    """Saves a tiny model's weights to a real Orbax OCDBT checkpoint on disk."""
    base_cfg = _make_config()
    mesh = _make_mesh(base_cfg)
    ref_model = model_creation_utils.from_pretrained(base_cfg, mesh)
    params = nnx.to_pure_dict(nnx.state(ref_model, nnx.Param))
    # Shift sentinel weights away from random init so restoration is verifiable.
    expected_scale = params["decoder"]["decoder_norm"]["scale"] + 3.5
    expected_wo = params["decoder"]["layers"]["mlp"]["wo"]["kernel"] + 1.25
    params["decoder"]["decoder_norm"]["scale"] = expected_scale
    params["decoder"]["layers"]["mlp"]["wo"]["kernel"] = expected_wo
    if drop_decoder_norm:
      params["decoder"].pop("decoder_norm")
    if add_extra_keys:
      params["vision_encoder"] = {"kernel": jnp.ones((4, 4), dtype=jnp.float32) * 7.0}
      params["audio_encoder"] = {"bias": jnp.ones((4,), dtype=jnp.float32) * 2.0}

    payload = {"params": {"params": params}} if ckpt_format == "linen" else params
    ckpt_dir = epath.Path(self.create_tempdir().full_path) / f"e2e_{ckpt_format}"
    saver = ocp.Checkpointer(ocp.PyTreeCheckpointHandler(use_ocdbt=True, use_zarr3=False))
    saver.save(ckpt_dir, args=ocp.args.PyTreeSave(payload))
    return ckpt_dir, expected_scale, expected_wo

  def test_from_pretrained_uses_pytree_restore_args_with_metadata(self):
    """Checkpoints with `_METADATA` restore via `ocp.args.PyTreeRestore(..., partial_restore=True)`."""
    cfg = _make_config(enable_checkpointing=True, load_parameters_path="gs://fake/pytree_meta_ckpt")
    mesh = _make_mesh(cfg)

    def _restore_from_args(path, *, args: ocp.args.PyTreeRestore, **kw):
      return _restore_as_zeros(path, item=args.item, **kw)

    with (
        patch.object(model_creation_utils.checkpointing, "load_checkpoint_metadata", return_value={}),
        patch.object(model_creation_utils, "_has_pytree_metadata", return_value=True),
        patch.object(model_creation_utils, "ocp") as mock_ocp,
    ):
      mock_ckptr = self._make_mock_checkpointer(mock_ocp, _restore_from_args)
      model = model_creation_utils.from_pretrained(cfg, mesh)

    call_kwargs = mock_ckptr.restore.call_args.kwargs
    restore_arg = call_kwargs.get("args")
    with self.subTest(name="uses_pytree_restore_args"):
      self.assertIsInstance(restore_arg, ocp.args.PyTreeRestore)
    with self.subTest(name="enables_partial_restore"):
      self.assertTrue(restore_arg.partial_restore)
    with self.subTest(name="omits_transforms"):
      self.assertIsNone(restore_arg.transforms)
    with self.subTest(name="no_legacy_top_level_kwargs"):
      self.assertNotIn("item", call_kwargs)
      self.assertNotIn("transforms", call_kwargs)
    with self.subTest(name="uses_public_pytree_handler"):
      mock_ocp.PyTreeCheckpointHandler.assert_called_once()
      mock_ocp.BasePyTreeCheckpointHandler.assert_not_called()
    with self.subTest(name="returns_transformer"):
      self.assertIsInstance(model, models.Transformer)

  def test_from_pretrained_uses_legacy_transforms_without_metadata(self):
    """Legacy checkpoints without `_METADATA` keep the `transforms={}` restore call."""
    cfg = _make_config(enable_checkpointing=True, load_parameters_path="gs://fake/legacy_ckpt")
    mesh = _make_mesh(cfg)

    with (
        patch.object(model_creation_utils.checkpointing, "load_checkpoint_metadata", return_value={}),
        patch.object(model_creation_utils, "_has_pytree_metadata", return_value=False),
        patch.object(model_creation_utils, "ocp") as mock_ocp,
    ):
      mock_ckptr = self._make_mock_checkpointer(mock_ocp, _restore_as_zeros)
      model = model_creation_utils.from_pretrained(cfg, mesh)

    call_kwargs = mock_ckptr.restore.call_args.kwargs
    with self.subTest(name="passes_empty_transforms"):
      self.assertEqual(call_kwargs.get("transforms"), {})
    with self.subTest(name="omits_args_wrapper"):
      self.assertNotIn("args", call_kwargs)
    with self.subTest(name="passes_item_kwarg"):
      self.assertIn("item", call_kwargs)
    with self.subTest(name="returns_transformer"):
      self.assertIsInstance(model, models.Transformer)

  def test_partial_restore_round_trip_ocdbt(self):
    """Real Orbax OCDBT save + PyTreeRestore(partial_restore=True) drops extra keys."""
    has_meta, restored, expected = self._save_and_partial_restore(use_ocdbt=True, use_zarr3=False)

    with self.subTest(name="detects_pytree_metadata"):
      self.assertTrue(has_meta)
    with self.subTest(name="drops_extra_key"):
      self.assertEqual(set(restored["params"].keys()), {"kept"})
    with self.subTest(name="restores_kept_bit_exact"):
      self.assertTrue(bool(jnp.array_equal(restored["params"]["kept"], expected)))

  def test_partial_restore_round_trip_zarr3(self):
    """Real Orbax Zarr3 save + PyTreeRestore(partial_restore=True) drops extra keys."""
    has_meta, restored, expected = self._save_and_partial_restore(use_ocdbt=False, use_zarr3=True)

    with self.subTest(name="detects_pytree_metadata"):
      self.assertTrue(has_meta)
    with self.subTest(name="drops_extra_key"):
      self.assertEqual(set(restored["params"].keys()), {"kept"})
    with self.subTest(name="restores_kept_bit_exact"):
      self.assertTrue(bool(jnp.array_equal(restored["params"]["kept"], expected)))

  def test_from_pretrained_e2e_drops_extra_keys_nnx(self):
    """End-to-end `from_pretrained` drops extra multimodal keys from a real NNX checkpoint."""
    ckpt_dir, expected_scale, expected_wo = self._save_real_model_checkpoint(ckpt_format="nnx", add_extra_keys=True)
    cfg = _make_config(
        enable_checkpointing=True,
        load_parameters_path=str(ckpt_dir),
        checkpoint_storage_use_ocdbt=True,
        checkpoint_storage_use_zarr3=False,
    )
    mesh = _make_mesh(cfg)

    with patch.object(model_creation_utils, "_is_orbax_array_metadata", _orig_is_orbax):
      model = model_creation_utils.from_pretrained(cfg, mesh)

    with self.subTest(name="returns_transformer"):
      self.assertIsInstance(model, models.Transformer)
    with self.subTest(name="restores_decoder_norm_scale"):
      np.testing.assert_array_equal(np.asarray(model.decoder.decoder_norm.scale[...]), np.asarray(expected_scale))
    with self.subTest(name="restores_mlp_wo_kernel"):
      np.testing.assert_array_equal(np.asarray(model.decoder.layers.mlp.wo.kernel[...]), np.asarray(expected_wo))

  def test_from_pretrained_e2e_drops_extra_keys_linen(self):
    """End-to-end `from_pretrained` drops extra multimodal keys from a real Linen checkpoint."""
    ckpt_dir, expected_scale, expected_wo = self._save_real_model_checkpoint(ckpt_format="linen", add_extra_keys=True)
    cfg = _make_config(
        enable_checkpointing=True,
        load_parameters_path=str(ckpt_dir),
        checkpoint_storage_use_ocdbt=True,
        checkpoint_storage_use_zarr3=False,
    )
    mesh = _make_mesh(cfg)

    with patch.object(model_creation_utils, "_is_orbax_array_metadata", _orig_is_orbax):
      model = model_creation_utils.from_pretrained(cfg, mesh)

    with self.subTest(name="returns_transformer"):
      self.assertIsInstance(model, models.Transformer)
    with self.subTest(name="restores_decoder_norm_scale"):
      np.testing.assert_array_equal(np.asarray(model.decoder.decoder_norm.scale[...]), np.asarray(expected_scale))
    with self.subTest(name="restores_mlp_wo_kernel"):
      np.testing.assert_array_equal(np.asarray(model.decoder.layers.mlp.wo.kernel[...]), np.asarray(expected_wo))

  def test_from_pretrained_e2e_missing_required_weight_raises_nnx(self):
    """End-to-end `from_pretrained` fails loudly when a required weight is missing from an NNX checkpoint."""
    ckpt_dir, _, _ = self._save_real_model_checkpoint(ckpt_format="nnx", drop_decoder_norm=True)
    cfg = _make_config(
        enable_checkpointing=True,
        load_parameters_path=str(ckpt_dir),
        checkpoint_storage_use_ocdbt=True,
        checkpoint_storage_use_zarr3=False,
    )
    mesh = _make_mesh(cfg)

    with (
        patch.object(model_creation_utils, "_is_orbax_array_metadata", _orig_is_orbax),
        self.assertRaisesRegex(ValueError, r"has no value for.*decoder_norm"),
    ):
      model_creation_utils.from_pretrained(cfg, mesh)

  def test_from_pretrained_e2e_missing_required_weight_raises_linen(self):
    """End-to-end `from_pretrained` fails loudly when a required weight is missing from a Linen checkpoint."""
    ckpt_dir, _, _ = self._save_real_model_checkpoint(ckpt_format="linen", drop_decoder_norm=True)
    cfg = _make_config(
        enable_checkpointing=True,
        load_parameters_path=str(ckpt_dir),
        checkpoint_storage_use_ocdbt=True,
        checkpoint_storage_use_zarr3=False,
    )
    mesh = _make_mesh(cfg)

    with (
        patch.object(model_creation_utils, "_is_orbax_array_metadata", _orig_is_orbax),
        self.assertRaisesRegex(ValueError, r"has no value for.*decoder_norm"),
    ):
      model_creation_utils.from_pretrained(cfg, mesh)

  def test_partial_restore_replicated_kv_heads_loads_stored_shape(self):
    """Fewer stored KV heads than the mesh axis restore through `PyTreeRestore(partial_restore=True)`.

    Mirrors `from_pretrained` loading a GQA checkpoint into a model whose KV heads are padded to the tensor
    parallelism (e.g. 4 stored heads, 16 model heads at TP=16): the stored head count does not divide the mesh
    axis, so `_fix_restore_args_for_shape_mismatch` falls back to a replicated read.
    """
    num_devices = min(jax.device_count(), 4)
    if num_devices < 2:
      self.skipTest("Requires >=2 devices to construct an indivisible mesh axis.")
    stored_shape = (8, num_devices // 2, 16)
    model_shape = (8, num_devices, 16)
    stored = jnp.arange(np.prod(stored_shape), dtype=jnp.float32).reshape(stored_shape)
    ckpt_dir = epath.Path(self.create_tempdir().full_path) / "kv_heads"
    saver = ocp.Checkpointer(ocp.PyTreeCheckpointHandler(use_ocdbt=False, use_zarr3=False))
    saver.save(ckpt_dir, args=ocp.args.PyTreeSave({"kernel": stored}))
    # pylint: disable-next=protected-access
    self.assertTrue(model_creation_utils._has_pytree_metadata(ckpt_dir))

    cfg = _make_config(
        load_parameters_path=str(ckpt_dir), checkpoint_storage_use_ocdbt=False, checkpoint_storage_use_zarr3=False
    )
    ckptr, metadata = _resolve_pretrained_restore_checkpointer_and_metadata(cfg)
    mesh = Mesh(np.array(jax.devices()[:num_devices]), axis_names=("x",))
    model_sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(None, "x", None))
    target = {"kernel": jax.ShapeDtypeStruct(model_shape, jnp.float32, sharding=model_sharding)}
    with patch.object(model_creation_utils, "_is_orbax_array_metadata", _orig_is_orbax):
      restore_args = _fix_restore_args_for_shape_mismatch(
          ocp.checkpoint_utils.construct_restore_args(target), metadata.item_metadata.tree, mesh
      )
    restored = ckptr.restore(
        ckpt_dir, args=ocp.args.PyTreeRestore(item=target, restore_args=restore_args, partial_restore=True)
    )["kernel"]
    model_arr = jax.device_put(jnp.zeros(model_shape, jnp.float32), model_sharding)
    aligned = _align_checkpoint_to_model_shapes(restored, model_arr, ("embed", "kv_heads", "kv_head_dim"))

    with self.subTest(name="restores_stored_shape_bit_exact"):
      np.testing.assert_array_equal(np.asarray(restored), np.asarray(stored))
    with self.subTest(name="expands_kv_heads_by_repeat"):
      np.testing.assert_array_equal(np.asarray(aligned), np.repeat(np.asarray(stored), 2, axis=1))


class TestModelCreationUtilsIsolation(absltest.TestCase):
  """Verifies `model_creation_utils` stays Tunix/vLLM-free on import."""

  _BLOCKED_PREFIXES = (
      "tunix",
      "vllm",
      "tpu_raiden",
      "tpu_sync",
      "maxtext.integration.tunix",
      "maxtext.src.maxtext.integration.tunix",
      "maxtext.integration.vllm",
      "maxtext.src.maxtext.integration.vllm",
  )

  def test_imports_without_tunix_or_vllm_and_does_not_patch_jax(self):
    if sys.executable:
      script = textwrap.dedent(
          f"""
          import importlib
          import importlib.abc
          import sys
          import jax

          BLOCKED = {self._BLOCKED_PREFIXES!r}

          class _Blocker(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path, target=None):
              if any(fullname == p or fullname.startswith(p + ".") for p in BLOCKED):
                raise ImportError(f"Blocked import: {{fullname}}")
              return None

          sys.meta_path.insert(0, _Blocker())
          orig_wsc = jax.lax.with_sharding_constraint
          orig_top_k = jax.lax.top_k
          importlib.import_module({model_creation_utils.__name__!r})
          assert jax.lax.with_sharding_constraint is orig_wsc, "jax.lax.with_sharding_constraint was monkey-patched"
          assert jax.lax.top_k is orig_top_k, "jax.lax.top_k was monkey-patched"
          leaked = [m for m in sys.modules if any(m == p or m.startswith(p + ".") for p in BLOCKED)]
          assert not leaked, f"Unexpected blocked imports: {{leaked}}"
          """
      )
      child_env = os.environ.copy()
      pp_entries = [os.path.abspath(p) for p in sys.path]
      existing_pp = child_env.get("PYTHONPATH", "")
      if existing_pp:
        pp_entries.extend(os.path.abspath(p) for p in existing_pp.split(os.pathsep) if p)
      child_env["PYTHONPATH"] = os.pathsep.join(dict.fromkeys(pp_entries))
      result = subprocess.run(
          [sys.executable, "-c", script],
          capture_output=True,
          text=True,
          cwd=tempfile.gettempdir(),
          env=child_env,
          check=False,
      )
      self.assertEqual(result.returncode, 0, msg=f"stderr:\n{result.stderr}\nstdout:\n{result.stdout}")
      return

    leaked = [m for m in sys.modules if any(m == p or m.startswith(p + ".") for p in self._BLOCKED_PREFIXES)]
    self.assertEmpty(leaked)
    self.assertFalse(getattr(jax.lax.with_sharding_constraint, "__module__", "").endswith("tunix_adapter"))


class TestModelCreationUtilsDeprecationShims(absltest.TestCase):
  """Verifies deprecated lazy Tunix shims on `model_creation_utils` remain functional."""

  def _patch_tunix_adapter_module(self, fake_from_config):
    """Installs a fake `tunix_adapter` module without importing real Tunix deps."""
    pkg_prefix = model_creation_utils.__name__.rsplit(".utils.", 1)[0]
    root_pkg = sys.modules[pkg_prefix]
    integration_name = f"{pkg_prefix}.integration"
    tunix_pkg_name = f"{integration_name}.tunix"
    tunix_adapter_name = f"{tunix_pkg_name}.tunix_adapter"

    fake_tunix_adapter: Any = types.ModuleType(tunix_adapter_name)
    fake_tunix_adapter.TunixMaxTextAdapter = types.SimpleNamespace(from_config=fake_from_config)
    fake_tunix_pkg: Any = types.ModuleType(tunix_pkg_name)
    fake_tunix_pkg.__path__ = []
    fake_tunix_pkg.tunix_adapter = fake_tunix_adapter
    fake_integration_pkg: Any = types.ModuleType(integration_name)
    fake_integration_pkg.__path__ = []
    fake_integration_pkg.tunix = fake_tunix_pkg
    return (
        patch.object(root_pkg, "integration", fake_integration_pkg, create=True),
        patch.dict(
            sys.modules,
            {
                integration_name: fake_integration_pkg,
                tunix_pkg_name: fake_tunix_pkg,
                tunix_adapter_name: fake_tunix_adapter,
            },
        ),
    )

  def test_from_pretrained_wrap_shim_preserves_mesh_and_return_contract(self):
    wrapped_model = MagicMock(name="wrapped_model")
    derived_mesh = MagicMock(name="derived_mesh")
    fake_model = MagicMock(name="raw_model", mesh=derived_mesh)
    observed_in_ctx = []

    def _fake_apply(model, cfg, pad_id):
      observed_in_ctx.append((model, cfg, pad_id))
      return wrapped_model

    cfg = MagicMock(
        source_checkpoint_layout="orbax",
        convert_checkpoint_if_possible=False,
        load_parameters_path="",
        logical_axis_rules=(),
    )
    ctx_attr, ctx_modules = self._patch_tunix_adapter_module(_fake_apply)

    def _run_from_pretrained(**extra_kwargs):
      with (
          ctx_attr,
          ctx_modules,
          patch.object(model_creation_utils, "verify_and_sync_scan_layers", return_value=cfg),
          patch.object(model_creation_utils, "create_nnx_abstract_model", return_value=(MagicMock(), MagicMock())),
          patch.object(model_creation_utils.nnx, "split", return_value=(MagicMock(), nnx.State({}))),
          patch.object(model_creation_utils.maxtext_utils_nnx, "create_nnx_sharded_model", return_value=fake_model),
          patch.object(model_creation_utils.nnx, "state", return_value=MagicMock()),
          warnings.catch_warnings(record=True) as caught,
      ):
        warnings.simplefilter("always")
        result = model_creation_utils.from_pretrained(cfg, **extra_kwargs)
      return result, caught

    out_derived, caught_derived = _run_from_pretrained(wrap_with_tunix_adapter=True, tokenizer_pad_id=7)
    self.assertEqual(out_derived, (wrapped_model, derived_mesh))
    derived_mesh.__enter__.assert_called()
    self.assertTrue(any(issubclass(w.category, DeprecationWarning) for w in caught_derived))

    explicit_mesh = MagicMock(name="explicit_mesh")
    observed_in_ctx.clear()
    out_explicit, caught_explicit = _run_from_pretrained(
        mesh=explicit_mesh, wrap_with_tunix_adapter=True, tokenizer_pad_id=9
    )
    self.assertIs(out_explicit, wrapped_model)
    explicit_mesh.__enter__.assert_called()
    self.assertEqual(observed_in_ctx, [(fake_model, cfg, 9)])
    self.assertTrue(any(issubclass(w.category, DeprecationWarning) for w in caught_explicit))

  def test_create_models_and_meshes_shim_emits_deprecation(self):
    ref_base = MagicMock(name="ref_base")
    ref_mesh = MagicMock(name="ref_mesh")
    ref_wrapped = MagicMock(name="ref_wrapped", base=ref_base)
    actor_base = MagicMock(name="actor_base")
    actor_wrapped = MagicMock(name="actor_wrapped")
    rollout_mesh = MagicMock(name="rollout_mesh")
    fake_apply = MagicMock(side_effect=[ref_wrapped, actor_wrapped])
    trainer_cfg = MagicMock(load_checkpoint_only_once=True)
    sampler_cfg = MagicMock(mesh_axes=("data",))
    ctx_attr, ctx_modules = self._patch_tunix_adapter_module(fake_apply)

    with (
        ctx_attr,
        ctx_modules,
        patch.object(model_creation_utils, "from_pretrained", return_value=(ref_base, ref_mesh)) as mock_fp,
        patch.object(model_creation_utils.maxtext_utils, "create_device_mesh", return_value=np.array([])),
        patch.object(model_creation_utils, "Mesh", return_value=rollout_mesh),
        patch.object(model_creation_utils.nnx, "clone", return_value=actor_base) as mock_clone,
        warnings.catch_warnings(record=True) as caught,
    ):
      warnings.simplefilter("always")
      res = model_creation_utils.create_models_and_meshes(trainer_cfg, sampler_cfg, ["t0"], ["s0"], tokenizer_pad_id=3)

    self.assertEqual(res, (ref_wrapped, ref_mesh, actor_wrapped, ref_mesh, rollout_mesh))
    mock_fp.assert_called_once_with(trainer_cfg, devices=["t0"], wrap_with_tunix_adapter=False)
    mock_clone.assert_called_once_with(ref_base)
    self.assertEqual(fake_apply.call_args_list[0].args, (ref_base, trainer_cfg, 3))
    self.assertEqual(fake_apply.call_args_list[1].args, (actor_base, trainer_cfg, 3))
    self.assertTrue(any(issubclass(w.category, DeprecationWarning) for w in caught))


class TestCreateNnxShardedModelExplicitMesh(absltest.TestCase):
  """Verifies `create_nnx_sharded_model` works on Explicit meshes when leaf specs change."""

  def test_reshards_leaf_when_named_sharding_differs_on_explicit_mesh(self):
    if jax.device_count() < 4:
      self.skipTest("Requires >= 4 devices.")
    devices = np.array(jax.devices()[:4]).reshape(2, 2)
    mesh = Mesh(
        devices,
        ("fsdp", "model"),
        axis_types=(jax.sharding.AxisType.Explicit, jax.sharding.AxisType.Explicit),
    )

    class _DummyModule(nnx.Module):

      def __init__(self, value: jax.Array):
        self.weight = nnx.Param(value)

    expected_values = np.arange(8, dtype=np.float32).reshape(4, 2)
    replicated = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(None, None))
    partitioned = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec("fsdp", None))

    def _init_fn():
      return _DummyModule(jax.device_put(jnp.asarray(expected_values), replicated))

    with jax.set_mesh(mesh):
      abstract_model = nnx.eval_shape(_init_fn)
    graphdef, abstract_state = nnx.split(abstract_model)
    target_state = jax.tree.map(
        lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype, sharding=partitioned),
        abstract_state,
    )
    abstract_override = nnx.merge(graphdef, target_state)
    named_sharding = maxtext_utils_nnx.nnx_extract_named_sharding(nnx.state(abstract_override))

    model: Any = maxtext_utils_nnx.create_nnx_sharded_model(
        abstract_override,
        _init_fn,
        mesh=mesh,
        named_sharding=named_sharding,
    )
    weight = model.weight.get_value()
    self.assertTrue(weight.sharding.is_equivalent_to(partitioned, weight.ndim))
    np.testing.assert_array_equal(np.asarray(weight), expected_values)

  def test_with_logical_constraint_reshards_on_explicit_mesh(self):
    if jax.device_count() < 4:
      self.skipTest("Requires >= 4 devices.")
    devices = np.array(jax.devices()[:4]).reshape((1, 2, 2))
    mesh = Mesh(
        devices,
        ("data", "fsdp", "model"),
        axis_types=(jax.sharding.AxisType.Explicit,) * 3,
    )
    replicated = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(None, None))
    x = jax.device_put(jnp.arange(16, dtype=jnp.float32).reshape(4, 4), replicated)

    for rules, expected_spec in (
        ([("batch", "fsdp"), ("embed", "model")], jax.sharding.PartitionSpec("fsdp", "model")),
        (
            [("batch", ("data", "fsdp")), ("embed", "model")],
            jax.sharding.PartitionSpec(("data", "fsdp"), "model"),
        ),
    ):
      with self.subTest(expected_spec=expected_spec):
        expected_sharding = jax.sharding.NamedSharding(mesh, expected_spec)
        with jax.set_mesh(mesh), logical_axis_rules(rules):
          out = maxtext_sharding.with_logical_constraint(x, ("batch", "embed"))
        self.assertTrue(out.sharding.is_equivalent_to(expected_sharding, out.ndim))
        np.testing.assert_array_equal(np.asarray(out), np.asarray(x))


class _Fp8Block(nnx.Module):
  """An FP8 decoder layer: a fused routed-MoE `wi` and `wo`, and a DenseGeneral-style `kernel`, each with a scale."""

  def __init__(self, sharding):
    def param(shape, dtype, fill=0.0):
      return nnx.Param(jax.device_put(jnp.full(shape, fill, dtype), sharding))

    self.moe = nnx.Dict(
        {
            "wi": param((2, 4, 6), jnp.float8_e4m3fn),
            "wi_scale": param((2, 1, 6), jnp.float32, 1.0),
            "wo": param((2, 3, 4), jnp.float8_e4m3fn),
            "wo_scale": param((2, 1, 4), jnp.float32, 1.0),
        }
    )
    self.attn = nnx.Dict({"kernel": param((4, 8), jnp.float8_e4m3fn), "kernel_scale": param((), jnp.float32, 1.0)})
    self.norm = nnx.Dict({"scale": param((4,), jnp.float32)})


class _Fp8Model(nnx.Module):

  def __init__(self, mesh, sharding):
    self.mesh = mesh
    self.decoder = nnx.Dict({"layers_0": _Fp8Block(sharding)})


class TestFromPretrainedQuantizesUnquantizedCheckpointToFp8(unittest.TestCase):
  """An FP8 model loading an unquantized checkpoint restores it in its stored dtype, then quantizes it."""

  def test_bf16_checkpoint_into_fp8_model(self):
    mesh = jax.sharding.Mesh(jax.local_devices()[:1], ("x",))
    sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
    concrete = _Fp8Model(mesh, sharding)
    graphdef, state = nnx.split(concrete)
    abstract_state = jax.tree.map(lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype, sharding=sharding), state)
    abstract = nnx.merge(graphdef, abstract_state)

    def meta(shape, dtype=jnp.bfloat16):
      return {"value": _FakeArrayMetadata(shape, dtype=dtype)}

    metadata = MagicMock()
    metadata.item_metadata.tree = {
        "decoder": {
            "layers_0": {
                "moe": {"wi_0": meta((2, 4, 3)), "wi_1": meta((2, 4, 3)), "wo": meta((2, 3, 4))},
                "attn": {"kernel": meta((4, 8))},
                "norm": {"scale": meta((4,), jnp.float32)},
            }
        }
    }
    restored_values = {}

    def fake_restore(path, item=None, **kwargs):
      del path, kwargs

      def _value(key_path, x):
        value = jax.random.normal(jax.random.PRNGKey(len(restored_values)), x.shape).astype(x.dtype)
        # A host copy: from_pretrained frees each high-precision buffer once it is quantized.
        restored_values[jax.tree_util.keystr(key_path)] = np.asarray(value)
        return value

      return jax.tree_util.tree_map_with_path(_value, item)

    ckptr = MagicMock()
    ckptr.restore.side_effect = fake_restore
    cfg = _make_config(enable_checkpointing=True, load_parameters_path="gs://fake/bf16_ckpt")
    with (
        patch.object(model_creation_utils.checkpointing, "load_checkpoint_metadata", return_value={}),
        patch.object(model_creation_utils, "_has_pytree_metadata", return_value=False),
        patch.object(model_creation_utils, "create_nnx_abstract_model", return_value=(lambda: concrete, abstract)),
        patch.object(model_creation_utils.maxtext_utils_nnx, "create_nnx_sharded_model", return_value=concrete),
        patch.object(
            model_creation_utils, "_resolve_pretrained_restore_checkpointer_and_metadata", return_value=(ckptr, metadata)
        ),
    ):
      model = model_creation_utils.from_pretrained(cfg, mesh)

    # The restore target asks for the stored BF16 weights and no scales.
    restored_keys = {key.replace("['value']", "") for key in restored_values}
    self.assertFalse(any("_scale" in key for key in restored_keys))
    for key, value in restored_values.items():
      if "scale" not in key:
        self.assertEqual(value.dtype, jnp.bfloat16, key)

    def restored(name):
      # In the stored dtype: FP8 quantization takes the absmax in the weight's own dtype, as the loader does.
      return jnp.asarray(next(v for k, v in restored_values.items() if f"['{name}']" in k))

    layer = model.decoder["layers_0"]
    for weight, scale, want in (
        (layer.moe["wi"], layer.moe["wi_scale"], jnp.concatenate([restored("wi_0"), restored("wi_1")], axis=-1)),
        (layer.moe["wo"], layer.moe["wo_scale"], restored("wo")),
        (layer.attn["kernel"], layer.attn["kernel_scale"], restored("kernel")),
    ):
      self.assertEqual(weight[...].dtype, jnp.float8_e4m3fn)
      q_w, want_scale = quantizations.quantize_weight_for_scale(want, scale[...].shape)
      np.testing.assert_array_equal(np.asarray(weight[...].astype(jnp.float32)), np.asarray(q_w.astype(jnp.float32)))
      np.testing.assert_array_equal(np.asarray(scale[...]), np.asarray(want_scale))
    np.testing.assert_array_equal(np.asarray(layer.norm["scale"][...]), np.asarray(restored("scale")))


# pylint: disable-next=protected-access
_quantize_unquantized_fp8_weights = model_creation_utils._quantize_unquantized_fp8_weights
_unquantized_ckpt_dtype = model_creation_utils._unquantized_ckpt_dtype  # pylint: disable=protected-access


class TestUnquantizedCheckpointFp8Helpers(unittest.TestCase):
  """Edge cases of loading an unquantized checkpoint into an FP8 model."""

  def test_scanned_per_tensor_scale_is_quantized_per_layer(self):
    """A scanned per-tensor `(L,)` scale gets one scale per layer along `param_scan_axis`, not along the last axis."""
    sharding = jax.sharding.SingleDeviceSharding(jax.local_devices()[0])
    magnitudes = np.array([1.0, 2.0, 4.0, 8.0], np.float32)
    w_ckpt = jnp.asarray(np.ones((16, 4, 32), np.float32) * magnitudes[None, :, None])  # (K, L, N), scan axis 1.
    model = {
        "kernel": jax.device_put(jnp.zeros((16, 4, 32), jnp.float8_e4m3fn), sharding),
        "kernel_scale": jax.device_put(jnp.ones((4,), jnp.float32), sharding),
    }
    want = np.asarray(w_ckpt)  # The loader frees the high-precision input once it is quantized.
    out = _quantize_unquantized_fp8_weights({"kernel": w_ckpt}, model, compute_dtype=jnp.bfloat16, scan_axis=1)
    self.assertEqual(out["kernel_scale"].shape, (4,))
    np.testing.assert_allclose(np.asarray(out["kernel_scale"]) * 448, magnitudes, rtol=1e-6)
    deq = out["kernel"].astype(jnp.float32) * out["kernel_scale"][None, :, None]
    np.testing.assert_allclose(np.asarray(deq), want, rtol=1e-6)

  def test_weights_are_cast_to_the_compute_dtype_before_quantizing(self):
    """Same bytes as the WeightConverter / trainer FP8 fake quantization, which quantize from `config.dtype`."""
    sharding = jax.sharding.SingleDeviceSharding(jax.local_devices()[0])
    w_ckpt = jax.random.normal(jax.random.PRNGKey(0), (128, 64), jnp.float32)
    model = {
        "kernel": jax.device_put(jnp.zeros((128, 64), jnp.float8_e4m3fn), sharding),
        "kernel_scale": jax.device_put(jnp.ones((1, 64), jnp.float32), sharding),
    }
    want_q, want_scale = quantizations.quantize_weight_for_scale(w_ckpt.astype(jnp.bfloat16), (1, 64))
    out = _quantize_unquantized_fp8_weights({"kernel": w_ckpt}, model, compute_dtype=jnp.bfloat16)
    np.testing.assert_array_equal(np.asarray(out["kernel"].astype(jnp.float32)), np.asarray(want_q.astype(jnp.float32)))
    np.testing.assert_array_equal(np.asarray(out["kernel_scale"]), np.asarray(want_scale))

  def test_only_fp8_model_weights_restore_unquantized(self):
    """A non-FP8 scaled weight (e.g. an FP4 MoE expert) keeps the plain restore path."""
    meta_tree = {"wi": {"value": _FakeArrayMetadata((2, 4, 6), dtype=jnp.bfloat16)}}
    for weight_dtype, want in ((jnp.float8_e4m3fn, jnp.bfloat16), (jnp.float4_e2m1fn, None)):
      with self.subTest(weight_dtype=weight_dtype):
        target = {
            "wi": {"value": jax.ShapeDtypeStruct((2, 4, 6), weight_dtype)},
            "wi_scale": {"value": jax.ShapeDtypeStruct((2, 1, 6), jnp.float32)},
        }
        self.assertEqual(_unquantized_ckpt_dtype(target, meta_tree, "wi"), want)
    # No model weight at all: nothing to quantize.
    scale_only = {"wi_scale": {"value": jax.ShapeDtypeStruct((2, 1, 6), jnp.float32)}}
    self.assertIsNone(_unquantized_ckpt_dtype(scale_only, meta_tree, "wi"))


if __name__ == "__main__":
  absltest.main()
