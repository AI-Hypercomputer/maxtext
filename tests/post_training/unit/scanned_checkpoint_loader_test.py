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

"""Unit tests for `maxtext.integration.vllm.scanned_checkpoint_loader` (CPU-only)."""

import os

# Must precede the first JAX/Flax import so CPU backend and multi-device count
# take effect when executed directly via `python` or in the 4-device child process.
_REQUIRED_DEVICES = 4
_CHILD_ENV = "_MAXTEXT_SCANNED_CKPT_LOADER_CHILD"
_IN_CHILD = os.environ.get(_CHILD_ENV) == "1"
if _IN_CHILD or "--xla_force_host_platform_device_count" not in os.environ.get("XLA_FLAGS", ""):
  os.environ["XLA_FLAGS"] = (
      f"{os.environ.get('XLA_FLAGS', '')} --xla_force_host_platform_device_count={_REQUIRED_DEVICES}"
  ).strip()
if _IN_CHILD:
  os.environ["JAX_PLATFORMS"] = "cpu"
else:
  os.environ.setdefault("JAX_PLATFORMS", "cpu")

import contextlib
import dataclasses
import re
import subprocess
import sys
import types as pytypes
import unittest
from unittest import mock
import warnings

from absl import app
from absl.testing import absltest
from absl.testing import parameterized
from flax import nnx
from flax import traverse_util
import jax
import jax.numpy as jnp
import numpy as np
from orbax import checkpoint as ocp
import pytest

from maxtext.common.common_types import MODEL_MODE_AUTOREGRESSIVE
from maxtext.utils.globals import MAXTEXT_CONFIGS_DIR


def _import_scanned_checkpoint_loader():
  """Imports `scanned_checkpoint_loader`, stubbing `model_creation_utils` only if optional TF/Orbax deps fail."""
  mod_name = "maxtext.utils.model_creation_utils"
  try:
    from maxtext.integration.vllm import scanned_checkpoint_loader as loader  # pylint: disable=import-outside-toplevel

    return loader
  except Exception:  # pylint: disable=broad-exception-caught
    if mod_name in sys.modules:
      raise
    import maxtext.utils as maxtext_utils_pkg  # pylint: disable=import-outside-toplevel

    stub = pytypes.ModuleType(mod_name)
    stub.from_pretrained = None
    with (
        mock.patch.dict(sys.modules, {mod_name: stub}),
        mock.patch.object(maxtext_utils_pkg, "model_creation_utils", stub, create=True),
    ):
      from maxtext.integration.vllm import scanned_checkpoint_loader as loader  # pylint: disable=import-outside-toplevel

      return loader


scanned_checkpoint_loader = _import_scanned_checkpoint_loader()

pytestmark = pytest.mark.post_training


@dataclasses.dataclass(frozen=True)
class _Group:
  """Minimal plan-entry / plan-group stub for hook orchestration unit tests."""

  op: str
  source_keys: tuple[tuple[str, ...], ...]
  targets: tuple[tuple[str, ...], ...]
  local_index: int | None = None


_WO_GROUP = _Group("slice", (("layers", "wo"),), (("layers_0", "wo"), ("layers_1", "wo")))
_WI_GROUP = _Group(
    "fuse_moe",
    (("layers", "wi_0"), ("layers", "wi_1")),
    (("layers_0", "wi"), ("layers_1", "wi")),
)
_SHARED_LOCAL_GROUPS = (
    _Group(
        "slice",
        (("layers", "local_layers", "wo"),),
        (("layers_0", "wo"), ("layers_2", "wo")),
        local_index=0,
    ),
    _Group(
        "slice",
        (("layers", "local_layers", "wo"),),
        (("layers_1", "wo"), ("layers_3", "wo")),
        local_index=1,
    ),
    _Group(
        "fuse_moe",
        (("layers", "local_layers", "wi_0"), ("layers", "local_layers", "wi_1")),
        (("layers_0", "wi"), ("layers_2", "wi")),
        local_index=0,
    ),
    _Group(
        "fuse_moe",
        (("layers", "local_layers", "wi_0"), ("layers", "local_layers", "wi_1")),
        (("layers_1", "wi"), ("layers_3", "wi")),
        local_index=1,
    ),
)


class _FakeConverter:
  """Stands in for `MaxTextToMaxTextConverter` in hook-level unit tests.

  `convert` plans with `_build_plan` and runs each group through `_execute_group`,
  the two hooks `load_and_convert_scanned_checkpoint` wraps.
  """

  instances: list["_FakeConverter"] = []
  groups: tuple[_Group, ...] = (_WO_GROUP, _WI_GROUP)
  watched: jax.Array | None = None
  scan_axis: int = 0
  cycle: int = 3

  def __init__(self, **kwargs):
    self.kwargs = kwargs
    self.planned_sources = []
    self.executed_groups = []
    self.watched_alive_during_fuse = None
    self.fuse_inputs = []
    _FakeConverter.instances.append(self)

  def _build_plan(self, src_flat, tgt_flat, skip_paths):
    """Records planned source keys and returns configured test groups."""
    del tgt_flat, skip_paths
    self.planned_sources = sorted(src_flat)
    return self.groups

  def _execute_group(self, group, src_flat, tgt_flat):
    """Executes a stub group while tracking source liveness during `fuse_moe`."""
    del tgt_flat
    self.executed_groups.append(group)
    raw_sources = [src_flat[key] for key in group.source_keys]
    if group.op == "fuse_moe":
      self.fuse_inputs.append(tuple(raw_sources))
      if self.watched is not None:
        alive = not self.watched.is_deleted()
        self.watched_alive_during_fuse = (
            alive if self.watched_alive_during_fuse is None else self.watched_alive_during_fuse and alive
        )
    sources = [arr[:, group.local_index] for arr in raw_sources] if group.local_index is not None else raw_sources
    if group.op == "fuse_moe":
      fused = jnp.concatenate(sources, axis=-1)
      return [(key, fused[i]) for i, key in enumerate(group.targets)]
    if group.op == "raise":
      raise ValueError("conversion failed")
    return [(key, sources[0][i]) for i, key in enumerate(group.targets)]

  def convert(self, src_pytree, target_state):
    """Runs `_build_plan` and `_execute_group` over flattened state dicts."""
    src_flat = traverse_util.flatten_dict(src_pytree.to_pure_dict())
    tgt_flat = traverse_util.flatten_dict(target_state.to_pure_dict())
    result = {}
    for group in self._build_plan(src_flat, tgt_flat, frozenset()):
      result.update(self._execute_group(group, dict(src_flat), tgt_flat))
    nested = traverse_util.unflatten_dict(result)
    return {"model": jax.tree_util.tree_map(nnx.Param, nested)}


class _ScannedLayers(nnx.Module):
  """Synthetic scanned MoE layer parameters."""

  def __init__(self, prefused: bool, shape_prefix: tuple[int, ...] = (2,)):
    n = 2 if shape_prefix == (2,) else shape_prefix[0] * shape_prefix[1]
    if prefused:
      self.wi = nnx.Param(jnp.arange(float(n * 32)).reshape(*shape_prefix, 4, 8))
    elif shape_prefix == (2,):
      self.wi_0 = nnx.Param(jnp.full((2, 4, 4), 1.0))
      self.wi_1 = nnx.Param(jnp.full((2, 4, 4), 2.0))
    else:
      self.wi_0 = nnx.Param(jnp.arange(float(n * 16)).reshape(*shape_prefix, 4, 4))
      self.wi_1 = nnx.Param((100.0 + jnp.arange(float(n * 16))).reshape(*shape_prefix, 4, 4))
    self.wo = nnx.Param(jnp.arange(float(n * 16)).reshape(*shape_prefix, 4, 4))


class _InhomogeneousLayers(nnx.Module):
  """Synthetic nested `local_layers` container with cycle slots."""

  def __init__(self, prefused: bool, num_slots: int = 2):
    self.local_layers = _ScannedLayers(prefused, shape_prefix=(2, num_slots))


class _FlatCycleScannedLayers(nnx.Module):
  """Synthetic flat `layer_0..layer_{n-1}` cycle container."""

  def __init__(self, prefused: bool, num_slots: int = 2):
    for slot in range(num_slots):
      setattr(self, f"layer_{slot}", _ScannedLayers(prefused))


class _ScannedModel(nnx.Module):
  """Synthetic scanned MaxText model with non-Param state alongside Params."""

  def __init__(self, prefused: bool, num_slots: int | None = None, flat_cycle: bool = False):
    if num_slots is None:
      self.layers = _ScannedLayers(prefused)
    elif flat_cycle:
      self.layers = _FlatCycleScannedLayers(prefused, num_slots)
    else:
      self.layers = _InhomogeneousLayers(prefused, num_slots)
    self.cache = nnx.Cache(jnp.zeros((2,)))


class _FakeTarget:
  """In-process vLLM target stub with `nnx.Param` weights and one `nnx.BatchStat` leaf."""

  def __init__(self, free_on_update: bool = False, num_layers: int = 2):
    self.state = nnx.State(
        {
            **{
                f"layers_{i}": {
                    "wi": nnx.Param(jnp.zeros((4, 8))),
                    "wo": nnx.Param(jnp.zeros((4, 4))),
                }
                for i in range(num_layers)
            },
            "stat": nnx.BatchStat(jnp.zeros((3,))),
        }
    )
    self.free_on_update = free_on_update
    self.calls = []

  @property
  def transformer_state(self) -> nnx.State:
    """Returns the rollout's NNX state."""
    return self.state

  def delete_cache(self) -> None:
    """Records KV cache deletion."""
    self.calls.append("delete_cache")

  def update_params(self, updated_weights) -> None:
    """Updates rollout weights while preserving non-Param state."""
    self.calls.append("update_params")
    self.state = nnx.State({**updated_weights, "stat": self.state["stat"]})
    if self.free_on_update:
      jax.tree_util.tree_leaves(updated_weights["layers_0"]["wo"])[0].delete()


class _FakeCheckpointer:
  """In-memory subset-restore stub matching Orbax `Checkpointer.restore` and `close`."""

  def __init__(self, tree: dict):
    self._tree = tree
    self.restore_calls: list[dict] = []
    self.closed = False

  def restore(self, path, *, item, transforms, restore_args):
    """Returns requested leaves placed on their configured sharding."""
    del path
    assert transforms == {}, f"expected empty transforms dict, got {transforms!r}"
    flat_item = traverse_util.flatten_dict(item)
    flat_args = traverse_util.flatten_dict(restore_args)
    self.restore_calls.append({"keys": tuple(flat_item.keys()), "restore_args": dict(flat_args)})
    flat_src = traverse_util.flatten_dict(self._tree)
    out = {}
    for key, arg in flat_args.items():
      arr = flat_src[key]
      sharding = getattr(arg, "sharding", None)
      if sharding is not None and isinstance(arr, jax.Array) and arr.sharding != sharding:
        arr = jax.device_put(arr, sharding)
      out[key] = arr
    return traverse_util.unflatten_dict(out)

  def close(self) -> None:
    self.closed = True


def _make_abstract_model(model: nnx.Module, mesh=None) -> nnx.Module:
  """Returns an abstract clone of `model` with `ShapeDtypeStruct` leaves and `.mesh` set."""
  graphdef, state = nnx.split(model)
  abs_state = jax.tree.map(
      lambda a: jax.ShapeDtypeStruct(a.shape, a.dtype, sharding=getattr(a, "sharding", None)),
      state,
  )
  abs_model = nnx.merge(graphdef, abs_state)
  abs_model.mesh = contextlib.nullcontext() if mesh is None else mesh
  return abs_model


def _make_streaming_fixture(model: nnx.Module, *, wrap_base: bool = False, mesh=None):
  """Builds `(abstract_model, ckptr, metadata)` for stubbing streaming `_load`."""
  pure_params = nnx.to_pure_dict(nnx.state(model, nnx.Param))
  root_tree = {"base": pure_params} if wrap_base else pure_params
  meta_tree = jax.tree.map(
      lambda a: ocp.metadata.ArrayMetadata(name="", directory=None, shape=a.shape, dtype=a.dtype, sharding=None),
      root_tree,
  )
  metadata = pytypes.SimpleNamespace(item_metadata=pytypes.SimpleNamespace(tree=meta_tree))
  return _make_abstract_model(model, mesh=mesh), _FakeCheckpointer(root_tree), metadata


def _stub_cfg(path: str = "/ckpt/items", *, use_m3_model: bool = False):
  return pytypes.SimpleNamespace(load_parameters_path=path, use_m3_model=use_m3_model)


@contextlib.contextmanager
def _patch_streaming_restore(model: nnx.Module, *, cfg=None, wrap_base: bool = False, mesh=None):
  """Patches `create_nnx_abstract_model` and `_resolve_pretrained_restore_checkpointer_and_metadata`."""
  if mesh is None:
    mesh = jax.sharding.Mesh(np.asarray(jax.devices()), ("fsdp",))
  abs_model, ckptr, metadata = _make_streaming_fixture(model, wrap_base=wrap_base, mesh=mesh)
  mcu = scanned_checkpoint_loader.model_creation_utils
  with (
      mock.patch.object(mcu, "create_nnx_abstract_model", return_value=(lambda: abs_model, abs_model)) as create_abs,
      mock.patch.object(
          mcu, "_resolve_pretrained_restore_checkpointer_and_metadata", return_value=(ckptr, metadata)
      ) as resolve_ckptr,
      mock.patch.object(mcu, "_is_pathways_backend", return_value=False),
      mock.patch.object(mcu, "from_pretrained", side_effect=AssertionError("from_pretrained must not be called")),
  ):
    yield create_abs, resolve_ckptr, ckptr, cfg


class LoadAndConvertScannedCheckpointTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    _FakeConverter.instances = []

  def _load(self, model, target, converter_cls=_FakeConverter, *, cfg=None, **kwargs):
    """Invokes `load_and_convert_scanned_checkpoint` with mocked config and streaming restore."""
    args = {
        "mesh_tp": 2,
        "ckpt_prefuse_moe": False,
        "fp8_moe": False,
        "maxtext_config_overrides": {"model_name": "qwen3-test"},
    }
    args.update(kwargs)
    scanned_cfg = _stub_cfg() if cfg is None else cfg
    with (
        mock.patch.object(scanned_checkpoint_loader.pyconfig, "initialize", return_value=scanned_cfg) as init_cfg,
        _patch_streaming_restore(model, cfg=scanned_cfg) as (create_abs, _, ckptr, _),
        mock.patch.object(scanned_checkpoint_loader, "MaxTextToMaxTextConverter", converter_cls),
    ):
      scanned_checkpoint_loader.load_and_convert_scanned_checkpoint("/ckpt/items", target, **args)
    return init_cfg, create_abs, ckptr, scanned_cfg

  def test_loads_scanned_checkpoint_and_frees_sources(self):
    model = _ScannedModel(prefused=False)
    model_pure = nnx.state(model, nnx.Param).to_pure_dict()
    scanned_wo = model_pure["layers"]["wo"]
    scanned_wi_0 = model_pure["layers"]["wi_0"]
    scanned_wi_1 = model_pure["layers"]["wi_1"]
    target = _FakeTarget()
    self.assertIsInstance(target, scanned_checkpoint_loader.ScannedCheckpointTarget)
    placeholder = target.state.to_pure_dict()["layers_0"]["wo"]
    stat = target.state.to_pure_dict()["stat"]

    with mock.patch.object(jax, "clear_caches") as clear_caches:
      init_cfg, create_abs, ckptr, scanned_cfg = self._load(model, target)

    clear_caches.assert_not_called()
    self.assertTrue(ckptr.closed)
    init_args, init_kwargs = init_cfg.call_args
    self.assertEqual(init_args, (["", os.path.join(MAXTEXT_CONFIGS_DIR, "base.yml")],))
    self.assertEqual(
        init_kwargs,
        {
            "model_name": "qwen3-test",
            "load_parameters_path": "/ckpt/items",
            "scan_layers": True,
            "prefuse_moe_weights": False,
            "padded_base_moe_mlp_dim": None,
            "attention": "dot_product",
            "model_call_mode": "",
        },
    )
    create_abs.assert_called_once_with(
        scanned_cfg,
        devices=jax.devices(),
        model_mode=MODEL_MODE_AUTOREGRESSIVE,
    )
    self.assertLen(_FakeConverter.instances, 1)
    converter = _FakeConverter.instances[0]
    self.assertEqual(
        converter.kwargs,
        {
            "config": scanned_cfg,
            "tp": 2,
            "prefuse_moe_weights": True,
            "target_dtype": None,
            "fp8_moe": False,
        },
    )
    self.assertEqual(converter.planned_sources, [("layers", "wi_0"), ("layers", "wi_1"), ("layers", "wo")])
    self.assertEqual(target.calls, ["delete_cache", "update_params"])
    self.assertTrue(placeholder.is_deleted())
    self.assertTrue(scanned_wo.is_deleted())
    self.assertTrue(scanned_wi_0.is_deleted())
    self.assertTrue(scanned_wi_1.is_deleted())
    self.assertFalse(stat.is_deleted())
    loaded = target.state.to_pure_dict()
    self.assertEqual(loaded["layers_1"]["wo"][0, 0], 16.0)
    self.assertEqual(loaded["layers_0"]["wi"][0, 7], 2.0)

  def test_warns_that_it_is_deprecated(self):
    # `unittest.assertWarnsRegex` walks `sys.modules.values()` to clear `__warningregistry__`,
    # triggering lazy `transformers` vision imports (`cv2` -> `libxcb.so.1`) in headless CI images.
    with warnings.catch_warnings(record=True) as caught:
      warnings.simplefilter("always", DeprecationWarning)
      self._load(_ScannedModel(prefused=False), _FakeTarget())
    self.assertTrue(
        any(
            issubclass(w.category, DeprecationWarning) and "use load_scanned_checkpoint" in str(w.message) for w in caught
        ),
        caught,
    )

  def test_custom_base_config_path_is_forwarded(self):
    init_cfg, _, _, _ = self._load(_ScannedModel(prefused=False), _FakeTarget(), base_config_path="/custom/base.yml")
    init_args, _ = init_cfg.call_args
    self.assertEqual(init_args, (["", "/custom/base.yml"],))

  def test_rejects_use_m3_model_before_freeing_target(self):
    target = _FakeTarget()
    placeholder = target.state.to_pure_dict()["layers_0"]["wo"]
    with self.assertRaisesRegex(ValueError, "use_m3_model"):
      self._load(_ScannedModel(prefused=False), target, cfg=_stub_cfg(use_m3_model=True))
    self.assertEqual(target.calls, [])
    self.assertFalse(placeholder.is_deleted())

  def test_prefused_moe_wi_freed_immediately_after_flat_split(self):
    model = _ScannedModel(prefused=True)
    prefused_wi = nnx.state(model, nnx.Param).to_pure_dict()["layers"]["wi"]
    target = _FakeTarget()
    with mock.patch.object(_FakeConverter, "watched", prefused_wi):
      init_cfg, _, _, _ = self._load(model, target, ckpt_prefuse_moe=True, mesh_tp=2)

    _, init_kwargs = init_cfg.call_args
    self.assertTrue(init_kwargs["prefuse_moe_weights"])
    self.assertLen(_FakeConverter.instances, 1)
    converter = _FakeConverter.instances[0]
    self.assertNotIn(("layers", "wi"), converter.planned_sources)
    self.assertIn(("layers", "wi_0"), converter.planned_sources)
    self.assertIn(("layers", "wi_1"), converter.planned_sources)
    # Single-use flat pre-fused `wi` is popped and freed right after slicing, before `_execute_group`.
    self.assertFalse(converter.watched_alive_during_fuse)
    self.assertTrue(prefused_wi.is_deleted())
    self.assertLen(converter.fuse_inputs, 1)
    for sliced_half in converter.fuse_inputs[0]:
      self.assertTrue(sliced_half.is_deleted())
    loaded = target.state.to_pure_dict()
    # Halves [0:4] and [4:8] of layer 1 are re-fused in order.
    self.assertEqual(loaded["layers_1"]["wi"][0, 0], 32.0)
    self.assertEqual(loaded["layers_1"]["wi"][0, 4], 36.0)

  def test_prefused_moe_wi_with_tp_one_skips_split(self):
    model = _ScannedModel(prefused=True)
    prefused_wi = nnx.state(model, nnx.Param).to_pure_dict()["layers"]["wi"]
    target = _FakeTarget()
    slice_wi_group = _Group("slice", (("layers", "wi"),), (("layers_0", "wi"), ("layers_1", "wi")))
    with mock.patch.object(_FakeConverter, "groups", (_WO_GROUP, slice_wi_group)):
      self._load(model, target, ckpt_prefuse_moe=True, mesh_tp=1)

    self.assertLen(_FakeConverter.instances, 1)
    converter = _FakeConverter.instances[0]
    self.assertIn(("layers", "wi"), converter.planned_sources)
    self.assertTrue(prefused_wi.is_deleted())

  def test_shared_local_layers_sources_stay_alive_across_local_indices(self):
    model = _ScannedModel(prefused=False, num_slots=2)
    local = nnx.state(model, nnx.Param).to_pure_dict()["layers"]["local_layers"]
    scanned_wo = local["wo"]
    scanned_wi_0, scanned_wi_1 = local["wi_0"], local["wi_1"]
    expected_wo = jax.device_get(scanned_wo)
    expected_wi = np.concatenate([jax.device_get(scanned_wi_0), jax.device_get(scanned_wi_1)], axis=-1)
    target = _FakeTarget(num_layers=4)

    with (
        mock.patch.object(_FakeConverter, "groups", _SHARED_LOCAL_GROUPS),
        mock.patch.object(_FakeConverter, "watched", scanned_wi_0),
    ):
      self._load(model, target, ckpt_prefuse_moe=False)

    self.assertLen(_FakeConverter.instances, 1)
    converter = _FakeConverter.instances[0]
    self.assertTrue(converter.watched_alive_during_fuse)
    self.assertTrue(scanned_wo.is_deleted())
    self.assertTrue(scanned_wi_0.is_deleted())
    self.assertTrue(scanned_wi_1.is_deleted())
    loaded = target.state.to_pure_dict()
    for block in range(2):
      for slot in range(2):
        layer = loaded[f"layers_{block * 2 + slot}"]
        np.testing.assert_array_equal(layer["wo"], expected_wo[block, slot])
        np.testing.assert_array_equal(layer["wi"], expected_wi[block, slot])

  def test_prefused_moe_wi_shared_across_local_indices(self):
    model = _ScannedModel(prefused=True, num_slots=2)
    local = nnx.state(model, nnx.Param).to_pure_dict()["layers"]["local_layers"]
    prefused_wi, scanned_wo = local["wi"], local["wo"]
    expected_wi = jax.device_get(prefused_wi)
    expected_wo = jax.device_get(scanned_wo)
    target = _FakeTarget(num_layers=4)

    with (
        mock.patch.object(_FakeConverter, "groups", _SHARED_LOCAL_GROUPS),
        mock.patch.object(_FakeConverter, "watched", prefused_wi),
    ):
      self._load(model, target, ckpt_prefuse_moe=True, mesh_tp=2)

    self.assertLen(_FakeConverter.instances, 1)
    converter = _FakeConverter.instances[0]
    self.assertNotIn(("layers", "local_layers", "wi"), converter.planned_sources)
    self.assertTrue(converter.watched_alive_during_fuse)
    self.assertLen(converter.fuse_inputs, 2)
    # Each cycle slot is sliced independently (avoiding duplicating the full nested tensor).
    self.assertIsNot(converter.fuse_inputs[0][0], converter.fuse_inputs[1][0])
    self.assertEqual(converter.executed_groups[0].local_index, None)
    self.assertTrue(prefused_wi.is_deleted())
    self.assertTrue(scanned_wo.is_deleted())
    for sliced_pair in converter.fuse_inputs:
      for sliced_half in sliced_pair:
        self.assertTrue(sliced_half.is_deleted())
    loaded = target.state.to_pure_dict()
    for block in range(2):
      for slot in range(2):
        layer = loaded[f"layers_{block * 2 + slot}"]
        np.testing.assert_array_equal(layer["wo"], expected_wo[block, slot])
        np.testing.assert_array_equal(layer["wi"], expected_wi[block, slot])

  def test_flat_cycle_layers_free_each_slot_before_next_slot_runs(self):
    model = _ScannedModel(prefused=True, num_slots=2, flat_cycle=True)
    pure_layers = nnx.state(model, nnx.Param).to_pure_dict()["layers"]
    slot0_wi, slot0_wo = pure_layers["layer_0"]["wi"], pure_layers["layer_0"]["wo"]
    slot1_wi, slot1_wo = pure_layers["layer_1"]["wi"], pure_layers["layer_1"]["wo"]
    target = _FakeTarget(num_layers=4)
    flat_groups = (
        _Group("slice", (("layers", "layer_0", "wo"),), (("layers_0", "wo"), ("layers_2", "wo"))),
        _Group(
            "fuse_moe",
            (("layers", "layer_0", "wi_0"), ("layers", "layer_0", "wi_1")),
            (("layers_0", "wi"), ("layers_2", "wi")),
        ),
        _Group("slice", (("layers", "layer_1", "wo"),), (("layers_1", "wo"), ("layers_3", "wo"))),
        _Group(
            "fuse_moe",
            (("layers", "layer_1", "wi_0"), ("layers", "layer_1", "wi_1")),
            (("layers_1", "wi"), ("layers_3", "wi")),
        ),
    )

    with (
        mock.patch.object(_FakeConverter, "groups", flat_groups),
        mock.patch.object(_FakeConverter, "watched", slot0_wi),
    ):
      self._load(model, target, ckpt_prefuse_moe=True, mesh_tp=2)

    converter = _FakeConverter.instances[0]
    # Single-use flat `slot0_wi` is popped and freed right after splitting, before slot 0's `fuse_moe`.
    self.assertFalse(converter.watched_alive_during_fuse)
    for arr in (slot0_wi, slot0_wo, slot1_wi, slot1_wo):
      self.assertTrue(arr.is_deleted())

  def test_fp8_moe_reaches_the_converter(self):
    self._load(_ScannedModel(prefused=False), _FakeTarget(), fp8_moe=True)
    self.assertTrue(_FakeConverter.instances[0].kwargs["fp8_moe"])

  def test_reinitialize_cache_target_updates_state_in_place_without_update_params(self):
    class _SamplerTarget(_FakeTarget):
      """Mimics `VllmSampler`/`InprocessVllmSampler` exposing `reinitialize_cache`."""

      def __init__(self):
        super().__init__()
        self.weights_ready_at_reinit = False

      def update_params(self, updated_weights) -> None:
        raise AssertionError("update_params should not be called when reinitialize_cache is available")

      def reinitialize_cache(self) -> None:
        self.calls.append("reinitialize_cache")
        pure = self.state.to_pure_dict()
        self.weights_ready_at_reinit = float(pure["layers_1"]["wo"][0, 0]) == 16.0

    target = _SamplerTarget()
    placeholder = target.state.to_pure_dict()["layers_0"]["wo"]
    stat = target.state.to_pure_dict()["stat"]

    self._load(_ScannedModel(prefused=False), target)

    self.assertEqual(target.calls, ["delete_cache", "reinitialize_cache"])
    self.assertTrue(target.weights_ready_at_reinit)
    self.assertTrue(placeholder.is_deleted())
    self.assertFalse(stat.is_deleted())
    loaded = target.state.to_pure_dict()
    self.assertEqual(loaded["layers_1"]["wo"][0, 0], 16.0)
    self.assertEqual(loaded["layers_0"]["wi"][0, 7], 2.0)

  def test_unstack_local_layers_restores_get_nnx_create_model_fn_on_success_and_error(self):
    def orig_get_create_fn(*args, **kwargs):
      del args, kwargs
      return lambda: _ScannedModel(prefused=False)

    seen_during_restore = []

    mesh = jax.sharding.Mesh(np.asarray(jax.devices()), ("fsdp",))

    def fake_create_abs(cfg, **kwargs):
      del cfg, kwargs
      current = scanned_checkpoint_loader.model_creation_utils.get_nnx_create_model_fn
      seen_during_restore.append(current)
      abs_model = _make_abstract_model(current()(), mesh=mesh)
      return (lambda: abs_model), abs_model

    model = _ScannedModel(prefused=False)
    _, ckptr, metadata = _make_streaming_fixture(model, mesh=mesh)
    mcu = scanned_checkpoint_loader.model_creation_utils
    with (
        mock.patch.object(mcu, "get_nnx_create_model_fn", orig_get_create_fn, create=True),
        mock.patch.object(scanned_checkpoint_loader.pyconfig, "initialize", return_value=_stub_cfg()),
        mock.patch.object(mcu, "_resolve_pretrained_restore_checkpointer_and_metadata", return_value=(ckptr, metadata)),
        mock.patch.object(scanned_checkpoint_loader, "MaxTextToMaxTextConverter", _FakeConverter),
    ):
      with mock.patch.object(mcu, "create_nnx_abstract_model", side_effect=fake_create_abs):
        scanned_checkpoint_loader._load(  # pylint: disable=protected-access
            "/ckpt/items",
            _FakeTarget(),
            config_argv=["", "base.yml"],
            restore_overrides={},
            split_keys=lambda s, t, p: (),
            tp=1,
            fp8_moe=False,
            unstack_local_layers=True,
        )
      self.assertLen(seen_during_restore, 1)
      self.assertIsNot(seen_during_restore[0], orig_get_create_fn)
      self.assertIs(mcu.get_nnx_create_model_fn, orig_get_create_fn)

      def failing_create_abs(cfg, **kwargs):
        del cfg, kwargs
        self.assertIsNot(mcu.get_nnx_create_model_fn, orig_get_create_fn)
        raise RuntimeError("restore boom")

      with mock.patch.object(mcu, "create_nnx_abstract_model", side_effect=failing_create_abs):
        with self.assertRaisesRegex(RuntimeError, "restore boom"):
          scanned_checkpoint_loader._load(  # pylint: disable=protected-access
              "/ckpt/items",
              _FakeTarget(),
              config_argv=["", "base.yml"],
              restore_overrides={},
              split_keys=lambda s, t, p: (),
              tp=1,
              fp8_moe=False,
              unstack_local_layers=True,
          )
      self.assertIs(mcu.get_nnx_create_model_fn, orig_get_create_fn)

  def test_freed_vllm_weight_fails_the_load(self):
    target = _FakeTarget(free_on_update=True)
    with self.assertRaisesRegex(RuntimeError, "1 vLLM weight"):
      self._load(_ScannedModel(prefused=False), target)

  def test_converter_hooks_are_restored_when_conversion_fails(self):
    target = _FakeTarget()
    with mock.patch.object(
        _FakeConverter,
        "groups",
        (_Group("raise", (("layers", "wo"),), (("layers_0", "wo"),)),),
    ):
      with self.assertRaisesRegex(ValueError, "conversion failed"):
        self._load(_ScannedModel(prefused=True), target, ckpt_prefuse_moe=True)
    self.assertLen(_FakeConverter.instances, 1)
    converter = _FakeConverter.instances[0]
    self.assertIs(
        converter._execute_group.__func__,  # pylint: disable=protected-access
        _FakeConverter._execute_group,  # pylint: disable=protected-access
    )
    self.assertIs(
        converter._build_plan.__func__,  # pylint: disable=protected-access
        _FakeConverter._build_plan,  # pylint: disable=protected-access
    )
    self.assertEqual(target.calls, ["delete_cache"])

  def test_failure_on_flat_split_prefused_wi_frees_slices_and_closes_ckptr(self):
    class _RaisingFuseConverter(_FakeConverter):

      def _execute_group(self, group, src_flat, tgt_flat):
        self.fuse_inputs.append(tuple(src_flat[k] for k in group.source_keys))
        raise ValueError("fuse boom")

    model = _ScannedModel(prefused=True)
    prefused_wi = nnx.state(model, nnx.Param).to_pure_dict()["layers"]["wi"]
    target = _FakeTarget()
    scanned_cfg = _stub_cfg()
    with (
        mock.patch.object(scanned_checkpoint_loader.pyconfig, "initialize", return_value=scanned_cfg),
        _patch_streaming_restore(model, cfg=scanned_cfg) as (_, _, ckptr, _),
        mock.patch.object(scanned_checkpoint_loader, "MaxTextToMaxTextConverter", _RaisingFuseConverter),
        mock.patch.object(_RaisingFuseConverter, "groups", (_WI_GROUP, _WO_GROUP)),
    ):
      with self.assertRaisesRegex(ValueError, "fuse boom"):
        scanned_checkpoint_loader.load_and_convert_scanned_checkpoint(
            "/ckpt/items",
            target,
            mesh_tp=2,
            ckpt_prefuse_moe=True,
            fp8_moe=False,
            maxtext_config_overrides={"model_name": "qwen3-test"},
        )
    self.assertTrue(prefused_wi.is_deleted())
    self.assertTrue(ckptr.closed)
    for half in _FakeConverter.instances[0].fuse_inputs[0]:
      self.assertTrue(half.is_deleted())
    self.assertIs(_FakeConverter.instances[0]._execute_group.__func__, _RaisingFuseConverter._execute_group)  # pylint: disable=protected-access

  def test_failure_on_cpu_staged_nested_expert_frees_loaded_and_temps(self):
    class _NestedExpertModel(nnx.Module):

      def __init__(self):
        self.layers = _TreeModule({"local_layers": {"wi": jnp.arange(float(2 * 2 * 2 * 4 * 8)).reshape(2, 2, 2, 4, 8)}})

    class _RaisingNestedConverter(_FakeConverter):
      """Stub converter that fails on the first nested group."""

      scan_axis = 1
      cycle = 3
      groups = (
          _Group("slice", (("layers", "local_layers", "wi"),), (("layers_0", "wi"),), local_index=0),
          _Group("slice", (("layers", "local_layers", "wi"),), (("layers_1", "wi"),), local_index=1),
      )

      def _execute_group(self, group, src_flat, tgt_flat):
        self.fuse_inputs.append(tuple(src_flat[k] for k in group.source_keys))
        raise ValueError("nested boom")

    model = _NestedExpertModel()
    raw_wi = nnx.state(model, nnx.Param).to_pure_dict()["layers"]["local_layers"]["wi"]
    target = _FakeTarget()
    scanned_cfg = _stub_cfg()
    with (
        mock.patch.object(scanned_checkpoint_loader.pyconfig, "initialize", return_value=scanned_cfg),
        _patch_streaming_restore(model, cfg=scanned_cfg) as (_, _, ckptr, _),
        mock.patch.object(scanned_checkpoint_loader, "MaxTextToMaxTextConverter", _RaisingNestedConverter),
    ):
      with self.assertRaisesRegex(ValueError, "nested boom"):
        scanned_checkpoint_loader.load_and_convert_scanned_checkpoint(
            "/ckpt/items",
            target,
            mesh_tp=1,
            ckpt_prefuse_moe=True,
            fp8_moe=False,
            maxtext_config_overrides={"model_name": "qwen3-test"},
        )
    self.assertTrue(raw_wi.is_deleted())
    self.assertTrue(ckptr.closed)
    self.assertTrue(_FakeConverter.instances[0].fuse_inputs[0][0].is_deleted())
    self.assertIs(_FakeConverter.instances[0]._execute_group.__func__, _RaisingNestedConverter._execute_group)  # pylint: disable=protected-access

  @parameterized.parameters(None, pytypes.SimpleNamespace(item_metadata=None))
  def test_missing_metadata_leaves_target_untouched_and_closes_ckptr(self, bad_metadata):
    model = _ScannedModel(prefused=False)
    abs_model = _make_abstract_model(model)
    ckptr = _FakeCheckpointer({})
    target = _FakeTarget()
    placeholder = target.state.to_pure_dict()["layers_0"]["wo"]
    mcu = scanned_checkpoint_loader.model_creation_utils
    with (
        mock.patch.object(scanned_checkpoint_loader.pyconfig, "initialize", return_value=_stub_cfg()),
        mock.patch.object(mcu, "create_nnx_abstract_model", return_value=(lambda: abs_model, abs_model)),
        mock.patch.object(
            mcu, "_resolve_pretrained_restore_checkpointer_and_metadata", return_value=(ckptr, bad_metadata)
        ),
    ):
      with self.assertRaisesRegex(ValueError, "No valid Orbax checkpoint"):
        scanned_checkpoint_loader.load_and_convert_scanned_checkpoint(
            "/ckpt/items",
            target,
            mesh_tp=1,
            ckpt_prefuse_moe=False,
            fp8_moe=False,
            maxtext_config_overrides={"model_name": "qwen3-test"},
        )
    self.assertEqual(target.calls, [])
    self.assertFalse(placeholder.is_deleted())
    self.assertTrue(ckptr.closed)

  def test_invalid_nested_slot_axis_raises_conversion_plan_error(self):
    class _BadSlotModel(nnx.Module):

      def __init__(self):
        # Expected cycle - 1 = 2 slots on axis 2, supply 4 instead.
        self.layers = _TreeModule({"local_layers": {"wo": jnp.zeros((2, 2, 4, 4, 4))}})

    class _BadSlotConverter(_FakeConverter):
      scan_axis = 1
      cycle = 3
      groups = (_Group("slice", (("layers", "local_layers", "wo"),), (("layers_0", "wo"),), local_index=0),)

    with self.assertRaises(scanned_checkpoint_loader.ConversionPlanError):
      self._load(_BadSlotModel(), _FakeTarget(), converter_cls=_BadSlotConverter, ckpt_prefuse_moe=False, mesh_tp=1)

  @parameterized.named_parameters(
      {
          "testcase_name": "qwen3_5_nested_unfused_uses_max_not_sum",
          "leaves": {
              "wi_0": jax.ShapeDtypeStruct((15, 3, 512, 4096, 1024), jnp.bfloat16),
              "wi_1": jax.ShapeDtypeStruct((15, 3, 512, 4096, 1024), jnp.bfloat16),
          },
          "meta_dtype": None,
          "configured_gb": 64,
          "expected_gbs": [64, 194],
      },
      {
          "testcase_name": "exact_boundary_equals_configured",
          "leaves": {"wi_0": jax.ShapeDtypeStruct((1, 1, 1, 1000, 32_000_000), jnp.bfloat16)},
          "meta_dtype": None,
          "configured_gb": 64,
          "expected_gbs": [64, 65],
      },
      {
          "testcase_name": "one_byte_below_boundary_unchanged",
          "leaves": {"wi_0": jax.ShapeDtypeStruct((1, 1, 1, 1, 63_999_999_999), jnp.uint8)},
          "meta_dtype": None,
          "configured_gb": 64,
          "expected_gbs": [64],
      },
      {
          "testcase_name": "wider_disk_metadata_dtype",
          "leaves": {"wi_0": jax.ShapeDtypeStruct((15, 3, 512, 4096, 1024), jnp.bfloat16)},
          "meta_dtype": jnp.float32,
          "configured_gb": 256,
          "expected_gbs": [256, 387],
      },
      {
          "testcase_name": "caller_higher_limit_not_lowered",
          "leaves": {
              "wi_0": jax.ShapeDtypeStruct((15, 3, 512, 4096, 1024), jnp.bfloat16),
              "wi_1": jax.ShapeDtypeStruct((15, 3, 512, 4096, 1024), jnp.bfloat16),
          },
          "meta_dtype": None,
          "configured_gb": 256,
          "expected_gbs": [256],
      },
  )
  def test_cpu_staging_concurrent_gb_floor(self, leaves, meta_dtype, configured_gb, expected_gbs):
    class _AbstractNestedModel(nnx.Module):

      def __init__(self):
        self.layers = _TreeModule({"local_layers": dict(leaves)})

    class _NoopConverter(_FakeConverter):
      groups = ()

    mesh = jax.sharding.Mesh(np.asarray(jax.devices()), ("fsdp",))
    abs_model = _make_abstract_model(_AbstractNestedModel(), mesh=mesh)
    meta_tree = {
        "layers": {
            "local_layers": {
                k: ocp.metadata.ArrayMetadata(
                    name="", directory=None, shape=v.shape, dtype=meta_dtype or v.dtype, sharding=None
                )
                for k, v in leaves.items()
            }
        }
    }
    metadata = pytypes.SimpleNamespace(item_metadata=pytypes.SimpleNamespace(tree=meta_tree))
    seen_gbs: list[int] = []
    ckptrs: list[_FakeCheckpointer] = []
    mcu = scanned_checkpoint_loader.model_creation_utils

    def _init_cfg(_argv, **overrides):
      return pytypes.SimpleNamespace(
          load_parameters_path="/ckpt/items",
          use_m3_model=False,
          checkpoint_storage_concurrent_gb=overrides.get("checkpoint_storage_concurrent_gb", configured_gb),
      )

    def _resolve_ckptr(cfg, **_kwargs):
      seen_gbs.append(cfg.checkpoint_storage_concurrent_gb)
      ckptr = _FakeCheckpointer({})
      ckptrs.append(ckptr)
      return ckptr, metadata

    with (
        mock.patch.object(scanned_checkpoint_loader.pyconfig, "initialize", side_effect=_init_cfg),
        mock.patch.object(mcu, "create_nnx_abstract_model", return_value=(lambda: abs_model, abs_model)),
        mock.patch.object(mcu, "_resolve_pretrained_restore_checkpointer_and_metadata", side_effect=_resolve_ckptr),
        mock.patch.object(mcu, "_is_pathways_backend", return_value=False),
        mock.patch.object(jax, "process_count", return_value=1),
        mock.patch.object(scanned_checkpoint_loader, "MaxTextToMaxTextConverter", _NoopConverter),
    ):
      scanned_checkpoint_loader._load(  # pylint: disable=protected-access
          "/ckpt/items",
          _FakeTarget(),
          config_argv=["", "base.yml"],
          restore_overrides={"checkpoint_storage_concurrent_gb": configured_gb},
          split_keys=lambda _s, _t, _p: (),
          tp=1,
          fp8_moe=False,
          unstack_local_layers=False,
      )
    self.assertEqual(seen_gbs, expected_gbs)
    self.assertTrue(all(c.closed for c in ckptrs))

  @parameterized.named_parameters(
      ("flat_unstacked", (15, 3, 512, 4096, 1024), True, False, 1),
      ("rank4_non_nested", (15, 512, 4096, 2048), False, False, 1),
      ("pathways", (15, 3, 512, 4096, 1024), False, True, 1),
      ("multihost", (15, 3, 512, 4096, 1024), False, False, 2),
  )
  def test_cpu_staging_concurrent_gb_unchanged_without_cpu_staging(
      self, shape, unstack_local_layers, is_pathways, proc_count
  ):
    leaf = jax.ShapeDtypeStruct(shape, jnp.bfloat16)

    class _AbstractModel(nnx.Module):

      def __init__(self):
        self.layers = _TreeModule({"local_layers": {"wi_0": leaf}})

    class _NoopConverter(_FakeConverter):
      groups = ()

    mesh = jax.sharding.Mesh(np.asarray(jax.devices()), ("fsdp",))
    abs_model = _make_abstract_model(_AbstractModel(), mesh=mesh)
    meta_tree = {
        "layers": {
            "local_layers": {
                "wi_0": ocp.metadata.ArrayMetadata(
                    name="", directory=None, shape=leaf.shape, dtype=leaf.dtype, sharding=None
                )
            }
        }
    }
    metadata = pytypes.SimpleNamespace(item_metadata=pytypes.SimpleNamespace(tree=meta_tree))
    seen_gbs: list[int] = []
    mcu = scanned_checkpoint_loader.model_creation_utils
    cfg = pytypes.SimpleNamespace(
        load_parameters_path="/ckpt/items", use_m3_model=False, checkpoint_storage_concurrent_gb=64
    )

    def _resolve_ckptr(resolved_cfg, **_kwargs):
      seen_gbs.append(resolved_cfg.checkpoint_storage_concurrent_gb)
      return _FakeCheckpointer({}), metadata

    with (
        mock.patch.object(scanned_checkpoint_loader.pyconfig, "initialize", return_value=cfg),
        mock.patch.object(mcu, "create_nnx_abstract_model", return_value=(lambda: abs_model, abs_model)),
        mock.patch.object(mcu, "_resolve_pretrained_restore_checkpointer_and_metadata", side_effect=_resolve_ckptr),
        mock.patch.object(mcu, "_is_pathways_backend", return_value=is_pathways),
        mock.patch.object(jax, "process_count", return_value=proc_count),
        mock.patch.object(scanned_checkpoint_loader, "MaxTextToMaxTextConverter", _NoopConverter),
    ):
      scanned_checkpoint_loader._load(  # pylint: disable=protected-access
          "/ckpt/items",
          _FakeTarget(),
          config_argv=["", "base.yml"],
          restore_overrides={"checkpoint_storage_concurrent_gb": 64},
          split_keys=lambda _s, _t, _p: (),
          tp=1,
          fp8_moe=False,
          unstack_local_layers=unstack_local_layers,
      )
    self.assertEqual(seen_gbs, [64])


class PrefusedWiKeysToSplitTest(absltest.TestCase):
  """`_prefused_wi_keys_to_split` fails loudly instead of silently skipping the re-layout."""

  _WI = ("decoder", "layers", "MoeBlock_0", "wi")

  def _split(self, src_flat, plan, tgt_flat=None):
    if tgt_flat is None:
      tgt_flat = {("decoder", "layers_0", "MoeBlock_0", "wi"): jnp.zeros((2, 4, 8))}
    return scanned_checkpoint_loader._prefused_wi_keys_to_split(  # pylint: disable=protected-access
        (self._WI,), src_flat, tgt_flat, lambda s, t: plan
    )

  def test_prefused_key_missing_from_source_raises(self):
    with self.assertRaisesRegex(RuntimeError, r"decoder\.layers\.MoeBlock_0\.wi .*not in the restored scanned state"):
      self._split({("base",) + self._WI: jnp.zeros((2, 2, 4, 8))}, plan=[])

  def test_prefused_key_feeding_no_target_raises(self):
    unrelated = pytypes.SimpleNamespace(
        target_key=("decoder", "layers_0", "MoeBlock_0", "wi"), source_keys=(("decoder", "layers", "other", "wi"),)
    )
    with self.assertRaisesRegex(RuntimeError, r"decoder\.layers\.MoeBlock_0\.wi .*feeds no rollout parameter"):
      self._split({self._WI: jnp.zeros((2, 2, 4, 8))}, plan=[unrelated])

  def test_splits_unsharded_prefused_wi_when_target_is_padded(self):
    wi_key = ("decoder", "layers_0", "MoeBlock_0", "wi")
    entry = pytypes.SimpleNamespace(target_key=wi_key, source_keys=(self._WI,))
    got = self._split(
        {self._WI: jnp.zeros((2, 2, 4, 8))},
        plan=[entry],
        tgt_flat={wi_key: jnp.zeros((2, 4, 12))},
    )
    self.assertEqual(got, (self._WI,))

  def test_skips_split_when_unsharded_and_unpadded_ignoring_fp8_scale(self):
    wi_key = ("decoder", "layers_0", "MoeBlock_0", "wi")
    scale_key = ("decoder", "layers_0", "MoeBlock_0", "wi_scale")
    plan = [
        pytypes.SimpleNamespace(target_key=wi_key, source_keys=(self._WI,)),
        pytypes.SimpleNamespace(target_key=scale_key, source_keys=(self._WI,)),
    ]
    got = self._split(
        {self._WI: jnp.zeros((2, 2, 4, 8))},
        plan=plan,
        tgt_flat={wi_key: jnp.zeros((2, 4, 8)), scale_key: jnp.zeros((2,))},
    )
    self.assertEqual(got, ())

  def test_skips_split_when_unsharded_and_target_is_narrower(self):
    wi_key = ("decoder", "layers_0", "MoeBlock_0", "wi")
    entry = pytypes.SimpleNamespace(target_key=wi_key, source_keys=(self._WI,))
    got = self._split(
        {self._WI: jnp.zeros((2, 2, 4, 8))},
        plan=[entry],
        tgt_flat={wi_key: jnp.zeros((2, 4, 4))},
    )
    self.assertEqual(got, ())

  def test_evaluates_split_per_prefused_key(self):
    k0 = ("decoder", "layers", "layer_0", "MoeBlock_0", "wi")
    k1 = ("decoder", "layers", "layer_1", "MoeBlock_0", "wi")
    t0 = ("decoder", "layers_0", "MoeBlock_0", "wi")
    t1 = ("decoder", "layers_1", "MoeBlock_0", "wi")
    plan = [
        pytypes.SimpleNamespace(target_key=t0, source_keys=(k0,)),
        pytypes.SimpleNamespace(target_key=t1, source_keys=(k1,)),
    ]
    got = scanned_checkpoint_loader._prefused_wi_keys_to_split(  # pylint: disable=protected-access
        (k0, k1),
        {k0: jnp.zeros((2, 2, 4, 8)), k1: jnp.zeros((2, 2, 4, 8))},
        {t0: jnp.zeros((2, 4, 12)), t1: jnp.zeros((2, 4, 8))},
        lambda s, t: plan,
    )
    self.assertEqual(got, (k0,))


class _TreeModule(nnx.Module):
  """Wraps a nested dict of arrays into an `nnx.Module` tree of `nnx.Param`s."""

  def __init__(self, tree: dict):
    for key, value in tree.items():
      setattr(self, key, _TreeModule(value) if isinstance(value, dict) else nnx.Param(value))


class _RolloutModelTarget:
  """Realistic vLLM rollout target wrapping a `MaxTextForCausalLM`-shaped `model` tree."""

  def __init__(self, model_params: dict, kv_cache: jax.Array):
    param_tree = jax.tree_util.tree_map(nnx.Param, model_params)
    self.state = nnx.State({"model": {**param_tree, "kv_cache": nnx.Cache(kv_cache)}})
    self.calls = []

  @property
  def transformer_state(self) -> nnx.State:
    """Returns the rollout's NNX state."""
    return self.state

  def delete_cache(self) -> None:
    """Records KV cache deletion."""
    self.calls.append("delete_cache")

  def update_params(self, updated_weights) -> None:
    """Updates rollout `model` weights while preserving `kv_cache`."""
    self.calls.append("update_params")
    self.state = nnx.State({"model": {**updated_weights, "kv_cache": self.state["model"]["kv_cache"]}})


class _RolloutSamplerTarget(_RolloutModelTarget):
  """`VllmSampler`/`InprocessVllmSampler`-shaped target exposing `reinitialize_cache`."""

  def update_params(self, updated_weights) -> None:
    raise AssertionError("update_params should not be called when reinitialize_cache is available")

  def reinitialize_cache(self) -> None:
    self.calls.append("reinitialize_cache")


def _ramp(*shape: int, offset: float = 0.0) -> jax.Array:
  """Returns a distinct float32 ramp array of `shape` shifted by `offset`."""
  size = int(np.prod(shape))
  return jnp.asarray((np.arange(size, dtype=np.float32) + offset).reshape(shape))


class ScannedCheckpointLoaderIntegrationTest(absltest.TestCase):
  """End-to-end integration tests with the real `MaxTextToMaxTextConverter`."""

  def test_converts_inhomogeneous_local_layers_and_prefused_moe_end_to_end(self):
    # Hybrid 6-layer model with cycle=3 -> 2 scanned blocks:
    # slots 0 and 1 live in nested `local_layers` (axis `scan_axis + 1 = 2`),
    # slot 2 lives in `global_layer` (`scan_axis = 1`).
    cycle = 3
    num_layers = 6
    num_blocks = num_layers // cycle
    scan_axis = 1
    emb = 4
    experts = 2
    moe_dim = 4
    tp = 2

    cfg = pytypes.SimpleNamespace(
        num_decoder_layers=num_layers,
        inhomogeneous_layer_cycle_interval=cycle,
        param_scan_axis=scan_axis,
        dtype="float32",
        weight_dtype="float32",
        fp8_moe=False,
        rollout_fp8_moe=False,
        rollout_fp8_full=False,
        kv_tp_size=0,
        moe_mlp_tp_size=0,
    )

    use_named_sharding = jax.device_count() >= tp
    if use_named_sharding:
      num_mesh_devices = (jax.device_count() // tp) * tp
      mesh_devices = np.asarray(jax.devices()[:num_mesh_devices])
      src_mesh = jax.sharding.Mesh(mesh_devices, ("fsdp",))
      src_replicated = jax.sharding.NamedSharding(src_mesh, jax.sharding.PartitionSpec())
      tgt_mesh = jax.sharding.Mesh(mesh_devices.reshape(-1, tp), ("dp", "tensor"))
      replicated_sharding = jax.sharding.NamedSharding(tgt_mesh, jax.sharding.PartitionSpec())
      wi_sharding = jax.sharding.NamedSharding(tgt_mesh, jax.sharding.PartitionSpec(None, None, "tensor"))
      wo_sharding = jax.sharding.NamedSharding(tgt_mesh, jax.sharding.PartitionSpec(None, "tensor", None))
    else:
      src_replicated = None
      replicated_sharding = None
      wi_sharding = None
      wo_sharding = None

    def _place(arr: jax.Array, sharding) -> jax.Array:
      return jax.device_put(arr, sharding) if sharding is not None else arr

    for ckpt_prefuse_moe in (False, True):
      with self.subTest(ckpt_prefuse_moe=ckpt_prefuse_moe):
        # Build distinct per-slot scanned tensors so slot/block mixups fail loudly.
        per_slot = {}
        raw_gate_up = {}
        for slot in range(cycle):
          base = float((slot + 1) * 1000)
          wi_0 = _ramp(experts, num_blocks, emb, moe_dim, offset=base + 100.0)
          wi_1 = _ramp(experts, num_blocks, emb, moe_dim, offset=base + 500.0)
          raw_gate_up[slot] = (np.asarray(wi_0), np.asarray(wi_1))
          moe_block = {
              "gate": {"kernel": _ramp(emb, num_blocks, experts, offset=base + 50.0)},
              "wo": _ramp(experts, num_blocks, moe_dim, emb, offset=base + 900.0),
          }
          if ckpt_prefuse_moe:
            # Trainer `prefuse_moe_weights=True` concatenates `[gate | up]` on `-1`.
            moe_block["wi"] = jnp.concatenate([wi_0, wi_1], axis=-1)
          else:
            moe_block["wi_0"] = wi_0
            moe_block["wi_1"] = wi_1
          layer_dict = {
              "input_layernorm": {"scale": _ramp(emb, num_blocks, offset=base)},
              "moe_block": moe_block,
          }
          if slot == cycle - 1:
            layer_dict["self_attention"] = {"query": {"kernel": _ramp(emb, num_blocks, 2, 2, offset=base + 30.0)}}
          else:
            layer_dict["linear_attention"] = {"conv": {"kernel": _ramp(emb, num_blocks, 1, 3, offset=base + 30.0)}}
          per_slot[slot] = layer_dict

        local_layers = jax.tree.map(
            lambda *slots: _place(jnp.stack(slots, axis=scan_axis + 1), src_replicated),
            *(per_slot[s] for s in range(cycle - 1)),
        )
        global_layer = jax.tree.map(lambda arr: _place(arr, src_replicated), per_slot[cycle - 1])

        # `token_embedder` shares `replicated_sharding` directly (`out.sharding == sharding`),
        # while `decoder_norm` sits on `src_replicated` (`out.sharding.is_equivalent_to(sharding)`).
        embed_arr = _place(_ramp(8, emb, offset=10.0), replicated_sharding)
        norm_arr = _place(_ramp(emb, offset=20.0), src_replicated)
        expected_embed = np.asarray(embed_arr)
        expected_norm = np.asarray(norm_arr)
        expected_slots = jax.tree.map(np.asarray, per_slot)

        source_tree = {
            "base": {
                "token_embedder": {"embedding": embed_arr},
                "decoder": {
                    "decoder_norm": {"scale": norm_arr},
                    "layers": {
                        "local_layers": local_layers,
                        "global_layer": global_layer,
                    },
                },
            }
        }
        scanned_model = _TreeModule(source_tree)
        scanned_layer_leaves = jax.tree_util.tree_leaves(
            nnx.state(scanned_model.base.decoder.layers, nnx.Param).to_pure_dict()
        )

        # Build unrolled rollout target (`layers_0`..`layers_5`) with pre-fused `wi`.
        tgt_decoder = {"decoder_norm": {"scale": _place(jnp.zeros((emb,), dtype=jnp.float32), replicated_sharding)}}
        for layer_idx in range(num_layers):
          slot = layer_idx % cycle
          tgt_block = {
              "input_layernorm": {
                  "scale": _place(jnp.zeros((emb,), dtype=jnp.float32), replicated_sharding),
              },
              "moe_block": {
                  "gate": {
                      "kernel": _place(jnp.zeros((emb, experts), dtype=jnp.float32), replicated_sharding),
                  },
                  "wi": _place(jnp.zeros((experts, emb, moe_dim * 2), dtype=jnp.float32), wi_sharding),
                  "wo": _place(jnp.zeros((experts, moe_dim, emb), dtype=jnp.float32), wo_sharding),
              },
          }
          if slot == cycle - 1:
            tgt_block["self_attention"] = {
                "query": {"kernel": _place(jnp.zeros((emb, 2, 2), dtype=jnp.float32), replicated_sharding)}
            }
          else:
            tgt_block["linear_attention"] = {
                "conv": {"kernel": _place(jnp.zeros((emb, 1, 3), dtype=jnp.float32), replicated_sharding)}
            }
          tgt_decoder[f"layers_{layer_idx}"] = tgt_block

        tgt_model_params = {
            "token_embedder": {
                "embedding": _place(jnp.zeros((8, emb), dtype=jnp.float32), replicated_sharding),
            },
            "decoder": tgt_decoder,
        }
        placeholder_leaves = jax.tree_util.tree_leaves(tgt_model_params)
        kv_cache = jnp.ones((2, 4), dtype=jnp.float32)
        target = _RolloutModelTarget(tgt_model_params, kv_cache)
        self.assertIsInstance(target, scanned_checkpoint_loader.ScannedCheckpointTarget)

        cfg.load_parameters_path = "/ckpt/hybrid"
        with (
            mock.patch.object(scanned_checkpoint_loader.pyconfig, "initialize", return_value=cfg),
            _patch_streaming_restore(
                scanned_model, cfg=cfg, wrap_base=True, mesh=src_mesh if use_named_sharding else None
            ),
        ):
          scanned_checkpoint_loader.load_and_convert_scanned_checkpoint(
              "/ckpt/hybrid",
              target,
              mesh_tp=tp,
              ckpt_prefuse_moe=ckpt_prefuse_moe,
              fp8_moe=False,
              maxtext_config_overrides={"model_name": "qwen3_5-test"},
          )

        self.assertEqual(target.calls, ["delete_cache", "update_params"])
        self.assertFalse(kv_cache.is_deleted())
        for placeholder in placeholder_leaves:
          self.assertTrue(placeholder.is_deleted())
        for scanned_leaf in scanned_layer_leaves:
          self.assertTrue(scanned_leaf.is_deleted())

        loaded = target.transformer_state.to_pure_dict()["model"]
        np.testing.assert_array_equal(np.asarray(loaded["token_embedder"]["embedding"]), expected_embed)
        np.testing.assert_array_equal(np.asarray(loaded["decoder"]["decoder_norm"]["scale"]), expected_norm)
        if use_named_sharding:
          self.assertEqual(loaded["decoder"]["decoder_norm"]["scale"].sharding, replicated_sharding)

        shard_width = moe_dim // tp
        for layer_idx in range(num_layers):
          slot, block = layer_idx % cycle, layer_idx // cycle
          got_layer = loaded["decoder"][f"layers_{layer_idx}"]
          want_slot = expected_slots[slot]

          np.testing.assert_array_equal(
              np.asarray(got_layer["input_layernorm"]["scale"]),
              want_slot["input_layernorm"]["scale"][:, block],
          )
          np.testing.assert_array_equal(
              np.asarray(got_layer["moe_block"]["gate"]["kernel"]),
              want_slot["moe_block"]["gate"]["kernel"][:, block, :],
          )
          np.testing.assert_array_equal(
              np.asarray(got_layer["moe_block"]["wo"]),
              want_slot["moe_block"]["wo"][:, block, :, :],
          )
          if slot == cycle - 1:
            np.testing.assert_array_equal(
                np.asarray(got_layer["self_attention"]["query"]["kernel"]),
                want_slot["self_attention"]["query"]["kernel"][:, block, :, :],
            )
          else:
            np.testing.assert_array_equal(
                np.asarray(got_layer["linear_attention"]["conv"]["kernel"]),
                want_slot["linear_attention"]["conv"]["kernel"][:, block, :, :],
            )

          # Verify TP=2 per-shard `[local_gate, local_up]` interleaving on `wi`.
          w0_layer = raw_gate_up[slot][0][:, block, :, :]
          w1_layer = raw_gate_up[slot][1][:, block, :, :]
          expected_wi = np.concatenate(
              [
                  w0_layer[:, :, :shard_width],
                  w1_layer[:, :, :shard_width],
                  w0_layer[:, :, shard_width:],
                  w1_layer[:, :, shard_width:],
              ],
              axis=-1,
          )
          plain_concat_wi = np.concatenate([w0_layer, w1_layer], axis=-1)
          got_wi = got_layer["moe_block"]["wi"]
          if use_named_sharding:
            self.assertEqual(got_wi.sharding, wi_sharding)
          self.assertFalse(np.array_equal(expected_wi, plain_concat_wi))
          np.testing.assert_array_equal(np.asarray(got_wi), expected_wi)


def _tiny_config(**overrides) -> dict:
  """Returns MaxText overrides for a tiny 2-layer model that runs on 4 CPU devices."""
  return {
      "decoder_block": "mixtral",
      "base_num_decoder_layers": 2,
      "base_emb_dim": 16,
      "base_mlp_dim": 32,
      "base_moe_mlp_dim": 32,
      "base_num_query_heads": 2,
      "base_num_kv_heads": 2,
      "head_dim": 8,
      "vocab_size": 64,
      "max_target_length": 16,
      "max_prefill_predict_length": 8,
      "per_device_batch_size": 1,
      "dtype": "float32",
      "weight_dtype": "float32",
      "skip_jax_distributed_system": True,
      "enable_checkpointing": False,
      "sparse_matmul": False,
      "megablox": False,
      **overrides,
  }


_TINY_MOE = _tiny_config(num_experts=4, num_experts_per_tok=2)
_TINY_QWEN3_5_MOE = _tiny_config(
    decoder_block="qwen3_5",
    base_num_decoder_layers=8,
    inhomogeneous_layer_cycle_interval=4,
    num_experts=4,
    shared_experts=1,
    num_experts_per_tok=2,
    gdn_num_key_heads=2,
    gdn_num_value_heads=2,
    gdn_key_head_dim=8,
    gdn_value_head_dim=8,
    gdn_conv_kernel_dim=4,
    gdn_chunk_size=8,
)
_TINY_DENSE_RELU = _tiny_config(decoder_block="default", mlp_activations=["relu"])
_TINY_DENSE_FUSED = _tiny_config(decoder_block="default", fused_mlp=True)
_MOE_PATH = ("decoder", "layers", "MoeBlock_0")
_QWEN3_5_NESTED_MOE_PATHS = (
    ("decoder", "layers", "global_layer", "mlp", "routed_experts"),
    ("decoder", "layers", "local_layers", "mlp", "routed_experts"),
)
_QWEN3_5_FLAT_MOE_PATHS = tuple(("decoder", "layers", f"layer_{i}", "mlp", "routed_experts") for i in range(4))
_REAL_MODEL_CREATION = scanned_checkpoint_loader.model_creation_utils.from_pretrained is not None


def _pyconfig(maxtext_config: dict, **overrides):
  """Initializes a MaxText config from `base.yml` and `maxtext_config`."""
  return scanned_checkpoint_loader.pyconfig.initialize(
      ["", os.path.join(MAXTEXT_CONFIGS_DIR, "base.yml")],
      **{**maxtext_config, "attention": "dot_product", "model_call_mode": "", **overrides},
  )


def _random_scanned_params(maxtext_config: dict) -> dict:
  """Returns randomly initialized scanned, unfused params of the model as a pure dict."""
  cfg = _pyconfig(maxtext_config, scan_layers=True, prefuse_moe_weights=False)
  model, _ = scanned_checkpoint_loader.model_creation_utils.from_pretrained(
      cfg, devices=jax.devices(), model_mode=MODEL_MODE_AUTOREGRESSIVE
  )
  return nnx.to_pure_dict(nnx.state(model, nnx.Param))


def _prefuse(params: dict) -> dict:
  """Concatenates routed MoE `[wi_0 | wi_1]` into `wi` on the last axis, as a `prefuse_moe_weights` trainer stores it."""
  flat = traverse_util.flatten_dict(params)
  for key in [k for k in flat if k[-1] == "wi_0" and len(k) >= 2 and k[-2] in ("MoeBlock_0", "routed_experts")]:
    flat[key[:-1] + ("wi",)] = jnp.concatenate([flat.pop(key), flat.pop(key[:-1] + ("wi_1",))], axis=-1)
  return traverse_util.unflatten_dict(flat)


def _to_flat_cycle_params(params: dict, *, cycle: int = 4, scan_axis: int = 1) -> dict:
  """Converts nested `decoder.layers.{local_layers, global_layer}` params into flat `layer_0..layer_{cycle-1}`."""
  layers = params["decoder"]["layers"]
  local_layers = layers["local_layers"]
  flat_layers = {
      f"layer_{slot}": jax.tree.map(
          lambda arr, s=slot: jax.lax.index_in_dim(
              arr, s, axis=(scan_axis + 1 if arr.ndim - 1 > scan_axis else 0), keepdims=False
          ),
          local_layers,
      )
      for slot in range(cycle - 1)
  }
  flat_layers[f"layer_{cycle - 1}"] = layers["global_layer"]
  return {
      **params,
      "decoder": {
          **params["decoder"],
          "layers": flat_layers,
      },
  }


def _rng_leaves(scan_len: int | None = None) -> dict:
  """Builds NNX `RngState`-shaped `{count, key}` leaves Wrapped in `{"value": ...}` as RL trainer checkpoints save."""
  count_shape = () if scan_len is None else (scan_len,)
  key_shape = (2,) if scan_len is None else (scan_len, 2)
  return {
      stream: {
          "count": {"value": jnp.zeros(count_shape, dtype=jnp.uint32)},
          "key": {"value": jnp.ones(key_shape, dtype=jnp.uint32)},
      }
      for stream in ("aqt", "dropout", "params")
  }


def _save(directory: str, params: dict, *, flavor: str, use_ocdbt: bool = True, use_zarr3: bool = True) -> str:
  """Writes `params` as a scanned checkpoint step dir and returns its path.

  Args:
    directory: Step dir to create.
    params: Pure-dict model params.
    flavor: `"linen"` uses `checkpointing.save_params_to_path`, which stores
      `{"params": {"params": ...}}` under `items`. `"nnx"` stores
      `{"value": ...}`-wrapped leaves under `items` as
      `layerwise_quantization` does. `"nnx_rl_model_params"` stores a
      `"base"`-wrapped NNX tree with extra `rngs` leaves under `model_params`,
      matching Tunix/MaxText RL trainer checkpoints.
    use_ocdbt: Whether to store with OCDBT.
    use_zarr3: Whether to store Zarr v3 arrays.

  Returns:
    `directory`.
  """
  from maxtext.common import checkpointing  # pylint: disable=import-outside-toplevel

  if flavor == "linen":
    checkpointing.save_params_to_path(directory, {"params": params}, use_ocdbt=use_ocdbt, use_zarr3=use_zarr3)
  elif flavor == "nnx_rl_model_params":
    wrapped = jax.tree.map(lambda leaf: {"value": leaf}, params)
    wrapped["decoder"] = {**wrapped["decoder"], "rngs": _rng_leaves()}
    layers = dict(wrapped["decoder"]["layers"])
    layers["rngs"] = _rng_leaves(scan_len=2)
    for name, sub in list(layers.items()):
      if name.startswith("layer_") and isinstance(sub, dict) and "mlp" in sub:
        routed = {**sub["mlp"]["routed_experts"], "rngs": _rng_leaves(scan_len=2)}
        layers[name] = {**sub, "mlp": {**sub["mlp"], "routed_experts": routed}}
    wrapped["decoder"]["layers"] = layers
    ocp.PyTreeCheckpointer(use_ocdbt=use_ocdbt, use_zarr3=use_zarr3).save(
        os.path.join(directory, "model_params"), {"base": wrapped}, force=True
    )
  else:
    wrapped = jax.tree.map(lambda leaf: {"value": leaf}, params)
    ocp.PyTreeCheckpointer(use_ocdbt=use_ocdbt, use_zarr3=use_zarr3).save(
        os.path.join(directory, "items"), wrapped, force=True
    )
  return directory


def _rollout_target(
    maxtext_config: dict,
    *,
    prefuse: bool,
    shard_wi: bool,
    shard_wo: bool = False,
    sampler_reinit: bool = False,
    fp8_moe: bool = False,
) -> "_RolloutModelTarget":
  """Builds a zero-filled unscanned rollout target of the model on a 2x2 CPU mesh.

  Args:
    maxtext_config: The model's MaxText overrides.
    prefuse: The rollout's `prefuse_moe_weights`.
    shard_wi: Whether to shard each MoE `wi` 2 ways on its last axis; other
      weights are replicated unless `shard_wo` is set.
    shard_wo: Whether to shard each MoE `wo` 2 ways on its intermediate axis (axis 1).
    sampler_reinit: Whether to expose `reinitialize_cache` like `VllmSampler`.
    fp8_moe: Whether to enable FP8 MoE weights and scales on the rollout target.

  Returns:
    The target.
  """
  cfg = _pyconfig(maxtext_config, scan_layers=False, prefuse_moe_weights=prefuse, fp8_moe=fp8_moe)
  _, abstract_model = scanned_checkpoint_loader.model_creation_utils.create_nnx_abstract_model(
      cfg, devices=jax.devices(), model_mode=MODEL_MODE_AUTOREGRESSIVE
  )
  mesh = jax.sharding.Mesh(np.asarray(jax.devices()[:4]).reshape(2, 2), ("data", "tensor"))
  replicated = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
  wi_sharded = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(None, None, "tensor"))
  wo_sharded = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(None, "tensor", None))
  flat = traverse_util.flatten_dict(nnx.to_pure_dict(nnx.state(abstract_model, nnx.Param)))

  def _target_sharding(key):
    if len(key) >= 2 and key[-2] in ("MoeBlock_0", "routed_experts"):
      if shard_wi and key[-1] == "wi":
        return wi_sharded
      if shard_wo and key[-1] == "wo":
        return wo_sharded
    return replicated

  params = {key: jax.device_put(jnp.zeros(leaf.shape, leaf.dtype), _target_sharding(key)) for key, leaf in flat.items()}
  target_cls = _RolloutSamplerTarget if sampler_reinit else _RolloutModelTarget
  return target_cls(traverse_util.unflatten_dict(params), jnp.ones((2, 4), dtype=jnp.float32))


def _expected_weights(maxtext_config: dict, params: dict, target: "_RolloutModelTarget") -> dict:
  """Converts in-memory unfused scanned `params` for `target` with the real converter, without hooks."""
  converter = scanned_checkpoint_loader.MaxTextToMaxTextConverter(
      config=_pyconfig(maxtext_config, scan_layers=True, prefuse_moe_weights=False),
      prefuse_moe_weights=True,
      target_dtype=None,
      fp8_moe=False,
  )
  converted = converter.convert(params, target_state=target.transformer_state)
  return traverse_util.flatten_dict(
      jax.tree.map(lambda param: np.asarray(param[...]), converted, is_leaf=lambda x: isinstance(x, nnx.Variable))
  )


@unittest.skipUnless(_REAL_MODEL_CREATION, "needs the real `model_creation_utils` (TF/Orbax deps)")
class ResolveScannedCheckpointTest(parameterized.TestCase):
  """`resolve_scanned_checkpoint` on checkpoints written by MaxText's writers."""

  @classmethod
  def setUpClass(cls):
    super().setUpClass()
    cls.params = _random_scanned_params(_TINY_MOE)

  @parameterized.product(item_dir=["direct", "items", "default", "model_params"], ocdbt_zarr3=[True, False])
  def test_resolves_param_dir_and_storage(self, item_dir, ocdbt_zarr3):
    step_dir = _save(
        self.create_tempdir().full_path, self.params, flavor="linen", use_ocdbt=ocdbt_zarr3, use_zarr3=ocdbt_zarr3
    )
    params_dir = os.path.join(step_dir, "items")
    if item_dir in ("default", "model_params"):
      os.rename(params_dir, os.path.join(step_dir, item_dir))
      params_dir = os.path.join(step_dir, item_dir)

    storage = scanned_checkpoint_loader.resolve_scanned_checkpoint(params_dir if item_dir == "direct" else step_dir)

    self.assertEqual(
        storage,
        scanned_checkpoint_loader.ScannedCheckpointStorage(
            params_dir=params_dir, use_ocdbt=ocdbt_zarr3, use_zarr3=ocdbt_zarr3
        ),
    )

  def test_does_not_initialize_jax(self):
    step_dir = _save(self.create_tempdir().full_path, self.params, flavor="linen")
    script = (
        "import sys\n"
        "from jax._src import xla_bridge\n"
        "from maxtext.integration.vllm import scanned_checkpoint_loader\n"
        "storage = scanned_checkpoint_loader.resolve_scanned_checkpoint(sys.argv[1])\n"
        "assert storage.use_ocdbt and storage.use_zarr3, storage\n"
        "print(xla_bridge.backends_are_initialized())\n"
    )
    result = subprocess.run([sys.executable, "-c", script, step_dir], capture_output=True, text=True, check=True)
    self.assertEqual(result.stdout.strip().splitlines()[-1], "False")

  def test_missing_metadata_lists_candidates(self):
    root = self.create_tempdir().full_path
    with self.assertRaisesRegex(FileNotFoundError, "items.*default.*model_params"):
      scanned_checkpoint_loader.resolve_scanned_checkpoint(root)

  @parameterized.parameters('["not", "a", "mapping"]', '{"use_zarr3": true}', "{not json")
  def test_unreadable_metadata_raises(self, metadata):
    root = self.create_tempdir()
    root.create_file("items/_METADATA", content=metadata)
    with self.assertRaisesRegex(ValueError, "_METADATA"):
      scanned_checkpoint_loader.resolve_scanned_checkpoint(root.full_path)


_SENTINEL = "SCANNED_CHECKPOINT_LOADER_TESTS_PASSED"
_RAN = re.compile(rf"{_SENTINEL} ran=(\d+)")
_CHILD_TEST_BASE = parameterized.TestCase if _IN_CHILD else object


@unittest.skipUnless(_REAL_MODEL_CREATION, "needs the real `model_creation_utils` (TF/Orbax deps)")
class LoadScannedCheckpointSubprocessTest(absltest.TestCase):
  """Runs `LoadScannedCheckpointTest` in a fresh 4-CPU-device subprocess.

  `cpu-post-training-unit` runs under pytest-xdist with `XLA_FLAGS=""`, and sibling modules
  initialize the CPU backend with 1 device before this file is imported, so `_rollout_target`'s
  2x2 mesh requires a fresh interpreter.
  """

  def test_load_scanned_checkpoint_on_four_cpu_devices(self):
    """Executes `LoadScannedCheckpointTest` in a child interpreter with 4 CPU devices."""
    env = os.environ.copy()
    env[_CHILD_ENV] = "1"
    env["XLA_FLAGS"] = (f"{env.get('XLA_FLAGS', '')} --xla_force_host_platform_device_count={_REQUIRED_DEVICES}").strip()
    env["JAX_PLATFORMS"] = "cpu"
    src_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "src"))
    if os.path.isdir(src_dir):
      env["PYTHONPATH"] = os.pathsep.join([src_dir, env["PYTHONPATH"]]) if env.get("PYTHONPATH") else src_dir

    result = subprocess.run(
        [sys.executable, os.path.abspath(__file__)],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    report = f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
    self.assertEqual(result.returncode, 0, report)
    ran = _RAN.search(result.stdout)
    self.assertIsNotNone(ran, f"child did not report a completed run\n{report}")
    self.assertEqual(int(ran.group(1)), 46, f"unexpected child test count\n{report}")


@unittest.skipUnless(_REAL_MODEL_CREATION, "needs the real `model_creation_utils` (TF/Orbax deps)")
class LoadScannedCheckpointTest(_CHILD_TEST_BASE):
  """`load_scanned_checkpoint` on real checkpoints, with real config, restore and conversion."""

  @classmethod
  def setUpClass(cls):
    super().setUpClass()
    cls.params = _random_scanned_params(_TINY_MOE)
    cls.qwen3_5_params = _random_scanned_params(_TINY_QWEN3_5_MOE)

  def _load(self, step_dir, target, maxtext_config):
    """Loads `step_dir` into `target`, spying on abstract creation and the split keys."""
    split_keys = []
    pick_split_keys = scanned_checkpoint_loader._prefused_wi_keys_to_split  # pylint: disable=protected-access
    mcu = scanned_checkpoint_loader.model_creation_utils
    orig_get_fn = mcu.get_nnx_create_model_fn
    orig_create_abs = mcu.create_nnx_abstract_model
    was_unstacked = []

    def _spy_split(*args):
      keys = pick_split_keys(*args)
      split_keys.extend(keys)
      return keys

    def _spy_create_abs(*args, **kwargs):
      was_unstacked.append(mcu.get_nnx_create_model_fn is not orig_get_fn)
      return orig_create_abs(*args, **kwargs)

    with (
        mock.patch.object(mcu, "create_nnx_abstract_model", side_effect=_spy_create_abs) as create_abs,
        mock.patch.object(mcu, "from_pretrained", side_effect=AssertionError("from_pretrained must not be called")),
        mock.patch.object(scanned_checkpoint_loader, "_prefused_wi_keys_to_split", _spy_split),
    ):
      scanned_checkpoint_loader.load_scanned_checkpoint(step_dir, target, maxtext_config)
    self.assertGreaterEqual(create_abs.call_count, 2)
    self.assertIs(mcu.get_nnx_create_model_fn, orig_get_fn)
    return create_abs.call_args_list[-1].args[0], split_keys, was_unstacked[-1]

  def _assert_loaded(self, target, expected, *, expected_finish_call: str = "update_params"):
    loaded = traverse_util.flatten_dict(nnx.to_pure_dict(target.transformer_state))
    loaded.pop(("model", "kv_cache"))
    self.assertEqual(set(loaded), set(expected))
    for key, want in expected.items():
      np.testing.assert_array_equal(np.asarray(loaded[key]), want, err_msg=".".join(map(str, key)))
    self.assertEqual(target.calls, ["delete_cache", expected_finish_call])

  @parameterized.product(ckpt_prefused=[True, False], flavor=["linen", "nnx"], shard_wi=[True, False])
  def test_loads_moe_checkpoint(self, ckpt_prefused, flavor, shard_wi):
    params = _prefuse(self.params) if ckpt_prefused else self.params
    step_dir = _save(self.create_tempdir().full_path, params, flavor=flavor, use_ocdbt=False, use_zarr3=False)
    target = _rollout_target(_TINY_MOE, prefuse=True, shard_wi=shard_wi)
    wi_key = ("model",) + _MOE_PATH[:1] + ("layers_0",) + _MOE_PATH[2:] + ("wi",)
    wi_sharding = traverse_util.flatten_dict(nnx.to_pure_dict(target.transformer_state))[wi_key].sharding
    expected = _expected_weights(_TINY_MOE, self.params, _rollout_target(_TINY_MOE, prefuse=True, shard_wi=shard_wi))

    restore_cfg, split_keys, was_unstacked = self._load(step_dir, target, {**_TINY_MOE, "prefuse_moe_weights": True})

    self.assertFalse(was_unstacked)
    self.assertEqual(restore_cfg.prefuse_moe_weights, ckpt_prefused)
    self.assertFalse(restore_cfg.checkpoint_storage_use_ocdbt)
    self.assertFalse(restore_cfg.checkpoint_storage_use_zarr3)
    self.assertFalse(restore_cfg.fp8_moe)
    self.assertEqual(restore_cfg.load_parameters_path, os.path.join(step_dir, "items"))
    # Only a pre-fused `wi` feeding a sharded rollout `wi` needs the per-shard re-layout.
    self.assertEqual(split_keys, [_MOE_PATH + ("wi",)] if ckpt_prefused and shard_wi else [])
    self._assert_loaded(target, expected)
    loaded_wi = traverse_util.flatten_dict(nnx.to_pure_dict(target.transformer_state))[wi_key]
    self.assertEqual(loaded_wi.sharding, wi_sharding)

  @parameterized.product(ckpt_prefused=[True, False], shard_wi=[True, False])
  def test_loads_padded_moe_checkpoint(self, ckpt_prefused, shard_wi):
    padded_dim = 48
    base_dim = _TINY_MOE["base_moe_mlp_dim"]
    padded_cfg = {**_TINY_MOE, "prefuse_moe_weights": True, "padded_base_moe_mlp_dim": padded_dim}
    params = _prefuse(self.params) if ckpt_prefused else self.params
    step_dir = _save(self.create_tempdir().full_path, params, flavor="linen", use_ocdbt=False, use_zarr3=False)
    target = _rollout_target(padded_cfg, prefuse=True, shard_wi=shard_wi, shard_wo=shard_wi)
    expected = _expected_weights(
        _TINY_MOE,
        self.params,
        _rollout_target(padded_cfg, prefuse=True, shard_wi=shard_wi, shard_wo=shard_wi),
    )

    restore_cfg, split_keys, was_unstacked = self._load(step_dir, target, padded_cfg)

    self.assertFalse(was_unstacked)
    self.assertEqual(restore_cfg.prefuse_moe_weights, ckpt_prefused)
    self.assertIsNone(restore_cfg.padded_base_moe_mlp_dim)
    # Padded rollout `wi` always requires splitting pre-fused `wi` so each half
    # is zero-padded independently, even when `n_shards == 1` (`shard_wi=False`).
    self.assertEqual(split_keys, [_MOE_PATH + ("wi",)] if ckpt_prefused else [])
    self._assert_loaded(target, expected)

    raw_moe = self.params["decoder"]["layers"]["MoeBlock_0"]
    raw_wi_0 = np.asarray(raw_moe["wi_0"])
    raw_wi_1 = np.asarray(raw_moe["wi_1"])
    raw_wo = np.asarray(raw_moe["wo"])
    loaded = target.transformer_state.to_pure_dict()["model"]["decoder"]
    n_shards = 2 if shard_wi else 1
    src_chunk = base_dim // n_shards
    pad_chunk = (padded_dim - base_dim) // n_shards
    tgt_chunk = padded_dim // n_shards
    for layer_idx in range(_TINY_MOE["base_num_decoder_layers"]):
      got_wi = np.asarray(loaded[f"layers_{layer_idx}"]["MoeBlock_0"]["wi"])
      got_wo = np.asarray(loaded[f"layers_{layer_idx}"]["MoeBlock_0"]["wo"])
      w0 = raw_wi_0[:, layer_idx, :, :]
      w1 = raw_wi_1[:, layer_idx, :, :]
      wo = raw_wo[:, layer_idx, :, :]
      wi_parts = []
      wo_parts = []
      zero_wi = np.zeros(w0.shape[:-1] + (pad_chunk,), dtype=w0.dtype)
      zero_wo = np.zeros((wo.shape[0], pad_chunk, wo.shape[2]), dtype=wo.dtype)
      for s in range(n_shards):
        lo, hi = s * src_chunk, (s + 1) * src_chunk
        wi_parts.extend([w0[:, :, lo:hi], zero_wi, w1[:, :, lo:hi], zero_wi])
        wo_parts.extend([wo[:, lo:hi, :], zero_wo])
      want_wi = np.concatenate(wi_parts, axis=-1)
      want_wo = np.concatenate(wo_parts, axis=1)
      self.assertEqual(got_wi.shape[-1], 2 * n_shards * tgt_chunk)
      np.testing.assert_array_equal(got_wi, want_wi)
      np.testing.assert_array_equal(got_wo, want_wo)

  def test_storage_flags_reach_the_restore(self):
    step_dir = _save(self.create_tempdir().full_path, self.params, flavor="linen", use_ocdbt=True, use_zarr3=True)
    restore_cfg, _, _ = self._load(
        step_dir,
        _rollout_target(_TINY_MOE, prefuse=True, shard_wi=True),
        {**_TINY_MOE, "checkpoint_storage_use_ocdbt": False, "checkpoint_storage_use_zarr3": False},
    )
    self.assertTrue(restore_cfg.checkpoint_storage_use_ocdbt)
    self.assertTrue(restore_cfg.checkpoint_storage_use_zarr3)

  def test_unfused_checkpoint_into_unfused_rollout(self):
    step_dir = _save(self.create_tempdir().full_path, self.params, flavor="linen")
    target = _rollout_target(_TINY_MOE, prefuse=False, shard_wi=False)
    expected = _expected_weights(_TINY_MOE, self.params, _rollout_target(_TINY_MOE, prefuse=False, shard_wi=False))

    restore_cfg, split_keys, _ = self._load(step_dir, target, {**_TINY_MOE, "prefuse_moe_weights": False})

    self.assertFalse(restore_cfg.prefuse_moe_weights)
    self.assertEqual(split_keys, [])
    self._assert_loaded(target, expected)

  def test_prefused_checkpoint_into_unfused_rollout_fails_before_freeing(self):
    step_dir = _save(self.create_tempdir().full_path, _prefuse(self.params), flavor="linen")
    target = _rollout_target(_TINY_MOE, prefuse=False, shard_wi=False)
    with self.assertRaisesRegex(ValueError, "prefuse_moe_weights=False"):
      scanned_checkpoint_loader.load_scanned_checkpoint(step_dir, target, {**_TINY_MOE, "prefuse_moe_weights": False})
    self.assertEqual(target.calls, [])

  @parameterized.named_parameters(("single_activation", _TINY_DENSE_RELU), ("fused_mlp", _TINY_DENSE_FUSED))
  def test_dense_mlp_wi_is_not_moe(self, maxtext_config):
    params = _random_scanned_params(maxtext_config)
    self.assertIn(("decoder", "layers", "mlp", "wi", "kernel"), traverse_util.flatten_dict(params))
    step_dir = _save(self.create_tempdir().full_path, params, flavor="linen")
    target = _rollout_target(maxtext_config, prefuse=True, shard_wi=False)
    expected = _expected_weights(maxtext_config, params, _rollout_target(maxtext_config, prefuse=True, shard_wi=False))

    restore_cfg, split_keys, _ = self._load(step_dir, target, {**maxtext_config, "prefuse_moe_weights": True})

    self.assertFalse(restore_cfg.prefuse_moe_weights)
    self.assertEqual(split_keys, [])
    self._assert_loaded(target, expected)

  def test_moe_model_without_moe_weights_names_the_module(self):
    step_dir = _save(self.create_tempdir().full_path, _random_scanned_params(_TINY_DENSE_RELU), flavor="linen")
    target = _rollout_target(_TINY_MOE, prefuse=True, shard_wi=True)
    with self.assertRaisesRegex(ValueError, "decoder/layers/MoeBlock_0"):
      scanned_checkpoint_loader.load_scanned_checkpoint(step_dir, target, _TINY_MOE)
    self.assertEqual(target.calls, [])

  @parameterized.named_parameters(
      ("nested_unfused_sharded", False, False, "linen", True),
      ("nested_prefused_sharded", False, True, "nnx", True),
      ("flat_linen_unfused_sharded", True, False, "linen", True),
      ("flat_nnx_rl_prefused_ep_unsharded", True, True, "nnx_rl_model_params", False),
      ("flat_nnx_rl_prefused_tp_sharded", True, True, "nnx_rl_model_params", True),
      ("flat_nnx_rl_unfused_ep_unsharded", True, False, "nnx_rl_model_params", False),
  )
  def test_loads_qwen3_5_hybrid_checkpoint(self, flat_cycle, ckpt_prefused, flavor, shard_wi):
    params = _to_flat_cycle_params(self.qwen3_5_params) if flat_cycle else self.qwen3_5_params
    if ckpt_prefused:
      params = _prefuse(params)
    step_dir = _save(
        self.create_tempdir().full_path,
        params,
        flavor=flavor,
        use_ocdbt=False,
        use_zarr3=False,
    )
    use_sampler_reinit = flavor == "nnx_rl_model_params"
    target = _rollout_target(_TINY_QWEN3_5_MOE, prefuse=True, shard_wi=shard_wi, sampler_reinit=use_sampler_reinit)
    expected = _expected_weights(
        _TINY_QWEN3_5_MOE,
        self.qwen3_5_params,
        _rollout_target(_TINY_QWEN3_5_MOE, prefuse=True, shard_wi=shard_wi),
    )
    caller_cfg = {k: v for k, v in _TINY_QWEN3_5_MOE.items() if k != "skip_jax_distributed_system"}
    caller_cfg["prefuse_moe_weights"] = True

    restore_cfg, split_keys, was_unstacked = self._load(step_dir, target, caller_cfg)

    self.assertEqual(was_unstacked, flat_cycle)
    self.assertEqual(restore_cfg.prefuse_moe_weights, ckpt_prefused)
    self.assertTrue(restore_cfg.skip_jax_distributed_system)
    expected_item = "model_params" if flavor == "nnx_rl_model_params" else "items"
    self.assertEqual(restore_cfg.load_parameters_path, os.path.join(step_dir, expected_item))
    moe_paths = _QWEN3_5_FLAT_MOE_PATHS if flat_cycle else _QWEN3_5_NESTED_MOE_PATHS
    want_split = [p + ("wi",) for p in moe_paths] if ckpt_prefused and shard_wi else []
    self.assertEqual(split_keys, want_split)
    self._assert_loaded(
        target,
        expected,
        expected_finish_call="reinitialize_cache" if use_sampler_reinit else "update_params",
    )

  @parameterized.named_parameters(
      ("missing_slot", lambda flat: {k: v for k, v in flat.items() if k != "layer_3"}, r"flat cycle layers.*layer_3"),
      ("extra_slot", lambda flat: {**flat, "layer_4": flat["layer_0"]}, r"flat cycle layers.*layer_4"),
      (
          "mixed_nested_and_flat",
          lambda flat, nested=True: "mixed",
          r"mixes nested.*local_layers.*layer_0",
      ),
  )
  def test_invalid_flat_cycle_checkpoint_fails_before_freeing(self, mutate_fn, err_regex):
    flat_params = _to_flat_cycle_params(self.qwen3_5_params)
    if mutate_fn(flat_params["decoder"]["layers"]) == "mixed":
      bad_layers = {**self.qwen3_5_params["decoder"]["layers"], "layer_0": flat_params["decoder"]["layers"]["layer_0"]}
    else:
      bad_layers = mutate_fn(flat_params["decoder"]["layers"])
    bad_params = {**flat_params, "decoder": {**flat_params["decoder"], "layers": bad_layers}}
    step_dir = _save(self.create_tempdir().full_path, bad_params, flavor="linen", use_ocdbt=False, use_zarr3=False)
    target = _rollout_target(_TINY_QWEN3_5_MOE, prefuse=True, shard_wi=False)
    with self.assertRaisesRegex(ValueError, err_regex):
      scanned_checkpoint_loader.load_scanned_checkpoint(
          step_dir, target, {**_TINY_QWEN3_5_MOE, "prefuse_moe_weights": True}
      )
    self.assertEqual(target.calls, [])

  @parameterized.named_parameters(
      ("flat_prefused_bf16", True, True, False),
      ("flat_prefused_fp8", True, True, True),
      ("nested_unfused_bf16", False, False, False),
      ("nested_unfused_fp8", False, False, True),
  )
  def test_bitwise_equivalence_with_eager_from_pretrained(self, flat_cycle, ckpt_prefused, fp8_moe):
    bf16_cfg = {**_TINY_QWEN3_5_MOE, "dtype": "bfloat16", "weight_dtype": "bfloat16"}
    base_params = jax.tree.map(lambda a: a.astype(jnp.bfloat16), self.qwen3_5_params)
    params = _to_flat_cycle_params(base_params) if flat_cycle else base_params
    if ckpt_prefused:
      params = _prefuse(params)
    step_dir = _save(
        self.create_tempdir().full_path, params, flavor="nnx_rl_model_params", use_ocdbt=False, use_zarr3=False
    )
    eager_cfg = _pyconfig(
        bf16_cfg,
        scan_layers=True,
        prefuse_moe_weights=ckpt_prefused,
        fp8_moe=False,
        moe_quant_dtype="bf16",
        load_parameters_path=os.path.join(step_dir, "model_params"),
        checkpoint_storage_use_ocdbt=False,
        checkpoint_storage_use_zarr3=False,
    )
    eager_target = _rollout_target(bf16_cfg, prefuse=True, shard_wi=False, fp8_moe=fp8_moe)
    with scanned_checkpoint_loader._unstacked_local_layers(flat_cycle):  # pylint: disable=protected-access
      eager_model, _ = scanned_checkpoint_loader.model_creation_utils.from_pretrained(
          eager_cfg, devices=jax.devices(), model_mode=MODEL_MODE_AUTOREGRESSIVE
      )
    eager_conv = scanned_checkpoint_loader.MaxTextToMaxTextConverter(
        config=eager_cfg, tp=1, prefuse_moe_weights=True, target_dtype=None, fp8_moe=fp8_moe
    )
    eager_out = traverse_util.flatten_dict(
        jax.tree.map(
            lambda p: np.asarray(p[...]),
            eager_conv.convert(nnx.state(eager_model, nnx.Param), target_state=eager_target.transformer_state),
            is_leaf=lambda x: isinstance(x, nnx.Variable),
        )
    )
    stream_target = _rollout_target(bf16_cfg, prefuse=True, shard_wi=False, fp8_moe=fp8_moe, sampler_reinit=True)
    scanned_checkpoint_loader.load_scanned_checkpoint(
        step_dir, stream_target, {**bf16_cfg, "prefuse_moe_weights": True, "fp8_moe": fp8_moe}
    )
    got = traverse_util.flatten_dict(nnx.to_pure_dict(stream_target.transformer_state))
    got.pop(("model", "kv_cache"))
    self.assertEqual(set(got), set(eager_out))
    for key, want in eager_out.items():
      np.testing.assert_array_equal(np.asarray(got[key]), want, err_msg=".".join(map(str, key)))

  @parameterized.product(flavor=["linen", "nnx_rl_model_params"], ocdbt_zarr3=[False, True])
  def test_subset_restore_round_trip_formats(self, flavor, ocdbt_zarr3):
    step_dir = _save(
        self.create_tempdir().full_path,
        self.qwen3_5_params,
        flavor=flavor,
        use_ocdbt=ocdbt_zarr3,
        use_zarr3=ocdbt_zarr3,
    )
    target = _rollout_target(_TINY_QWEN3_5_MOE, prefuse=True, shard_wi=False)
    expected = _expected_weights(
        _TINY_QWEN3_5_MOE, self.qwen3_5_params, _rollout_target(_TINY_QWEN3_5_MOE, prefuse=True, shard_wi=False)
    )
    restore_cfg, _, _ = self._load(step_dir, target, {**_TINY_QWEN3_5_MOE, "prefuse_moe_weights": True})
    self.assertEqual(restore_cfg.checkpoint_storage_use_ocdbt, ocdbt_zarr3)
    self.assertEqual(restore_cfg.checkpoint_storage_use_zarr3, ocdbt_zarr3)
    self._assert_loaded(target, expected)

  def test_linen_extra_collection_and_nnx_aux_restored(self):
    flat = traverse_util.flatten_dict(self.params)
    main_flat = dict(flat)
    extra_key = ("decoder", "decoder_norm", "scale")
    aux_key = ("token_embedder", "embedding")
    extra_tree = traverse_util.unflatten_dict({extra_key: main_flat.pop(extra_key)})
    aux_tree = traverse_util.unflatten_dict({aux_key: main_flat[aux_key]})
    # Put stale sentinel in `params/params` for `aux_key` to confirm `nnx_aux/model` takes precedence.
    main_flat[aux_key] = jnp.full_like(main_flat[aux_key], -999.0)
    step_dir = self.create_tempdir().full_path
    ocp.PyTreeCheckpointer(use_ocdbt=False, use_zarr3=False).save(
        os.path.join(step_dir, "items"),
        {
            "params": {"params": traverse_util.unflatten_dict(main_flat), "extra_col": extra_tree},
            "nnx_aux": {"model": aux_tree},
        },
        force=True,
    )
    target = _rollout_target(_TINY_MOE, prefuse=True, shard_wi=False)
    expected = _expected_weights(_TINY_MOE, self.params, _rollout_target(_TINY_MOE, prefuse=True, shard_wi=False))
    self._load(step_dir, target, {**_TINY_MOE, "prefuse_moe_weights": True})
    self._assert_loaded(target, expected)

  def test_linen_multicolumn_missing_leaf_fails_before_freeing(self):
    flat = traverse_util.flatten_dict(self.params)
    flat.pop(("decoder", "decoder_norm", "scale"))
    step_dir = self.create_tempdir().full_path
    ocp.PyTreeCheckpointer(use_ocdbt=False, use_zarr3=False).save(
        os.path.join(step_dir, "items"),
        {"params": {"params": traverse_util.unflatten_dict(flat), "extra_col": {"unused": jnp.zeros((1,))}}},
        force=True,
    )
    target = _rollout_target(_TINY_MOE, prefuse=True, shard_wi=False)
    placeholder = traverse_util.flatten_dict(nnx.to_pure_dict(target.transformer_state))[
        ("model", "decoder", "decoder_norm", "scale")
    ]
    with self.assertRaisesRegex(ValueError, "missing 1 model leaves"):
      scanned_checkpoint_loader.load_scanned_checkpoint(step_dir, target, {**_TINY_MOE, "prefuse_moe_weights": True})
    self.assertEqual(target.calls, [])
    self.assertFalse(placeholder.is_deleted())

  def test_nnx_missing_leaf_fails_before_freeing(self):
    flat = traverse_util.flatten_dict(self.params)
    flat.pop(("decoder", "decoder_norm", "scale"))
    step_dir = _save(
        self.create_tempdir().full_path,
        traverse_util.unflatten_dict(flat),
        flavor="nnx_rl_model_params",
        use_ocdbt=False,
        use_zarr3=False,
    )
    target = _rollout_target(_TINY_MOE, prefuse=True, shard_wi=False)
    placeholder = traverse_util.flatten_dict(nnx.to_pure_dict(target.transformer_state))[
        ("model", "decoder", "decoder_norm", "scale")
    ]
    with self.assertRaisesRegex(ValueError, "missing 1 model leaves"):
      scanned_checkpoint_loader.load_scanned_checkpoint(step_dir, target, {**_TINY_MOE, "prefuse_moe_weights": True})
    self.assertEqual(target.calls, [])
    self.assertFalse(placeholder.is_deleted())

  @parameterized.named_parameters(("nested", False), ("flat", True))
  def test_restore_order_and_call_count_qwen3_5(self, flat_cycle):
    params = _prefuse(_to_flat_cycle_params(self.qwen3_5_params)) if flat_cycle else self.qwen3_5_params
    step_dir = _save(
        self.create_tempdir().full_path, params, flavor="nnx_rl_model_params", use_ocdbt=False, use_zarr3=False
    )
    target = _rollout_target(_TINY_QWEN3_5_MOE, prefuse=True, shard_wi=False)
    mcu = scanned_checkpoint_loader.model_creation_utils
    orig_resolve = mcu._resolve_pretrained_restore_checkpointer_and_metadata  # pylint: disable=protected-access
    orig_exec = scanned_checkpoint_loader.MaxTextToMaxTextConverter._execute_group  # pylint: disable=protected-access
    restore_key_batches: list[list[str]] = []
    live_expert_arrays: list[jax.Array] = []
    exec_order: list[tuple[tuple[str, ...], int | None]] = []

    class _SpyCkptr:
      """Checkpointer proxy recording restore batches and live arrays."""

      def __init__(self, inner):
        self._inner = inner

      def restore(self, path, *, item, transforms, restore_args):
        self_live = [a for a in live_expert_arrays if not a.is_deleted()]
        assert not self_live, f"prior expert source still live before next restore ({len(self_live)} arrays)"
        flat_keys = sorted(".".join(map(str, k)) for k in traverse_util.flatten_dict(item))
        restore_key_batches.append(flat_keys)
        out = self._inner.restore(path, item=item, transforms=transforms, restore_args=restore_args)
        if all(any(tok in k for tok in (".wi.", ".wi_0.", ".wi_1.", ".wo.")) for k in flat_keys):
          live_expert_arrays.extend(jax.tree_util.tree_leaves(out))
        return out

      def close(self):
        if hasattr(self._inner, "close"):
          self._inner.close()

    def _spy_resolve(cfg, **kwargs):
      ckptr, meta = orig_resolve(cfg, **kwargs)
      return _SpyCkptr(ckptr), meta

    def _spy_exec(conv_self, group, src_flat, tgt_flat):
      if any(
          k[-1] in ("wi", "wi_0", "wi_1", "wo") and len(k) >= 2 and k[-2] == "routed_experts" for k in group.source_keys
      ):
        exec_order.append((tuple(".".join(map(str, k[-3:])) for k in group.source_keys), group.local_index))
      return orig_exec(conv_self, group, src_flat, tgt_flat)

    with (
        mock.patch.object(mcu, "_resolve_pretrained_restore_checkpointer_and_metadata", side_effect=_spy_resolve),
        mock.patch.object(scanned_checkpoint_loader.MaxTextToMaxTextConverter, "_execute_group", _spy_exec),
    ):
      scanned_checkpoint_loader.load_scanned_checkpoint(
          step_dir, target, {**_TINY_QWEN3_5_MOE, "prefuse_moe_weights": True}
      )

    if flat_cycle:
      self.assertLen(restore_key_batches, 9)
      self.assertEqual(
          restore_key_batches[:8],
          [[f"base.decoder.layers.layer_{i}.mlp.routed_experts.wi.value"] for i in range(4)]
          + [[f"base.decoder.layers.layer_{i}.mlp.routed_experts.wo.value"] for i in range(4)],
      )
      self.assertGreater(len(restore_key_batches[8]), 1)
    else:
      self.assertLen(restore_key_batches, 5)
      self.assertEqual(
          restore_key_batches[:4],
          [
              [
                  "base.decoder.layers.local_layers.mlp.routed_experts.wi_0.value",
                  "base.decoder.layers.local_layers.mlp.routed_experts.wi_1.value",
              ],
              [
                  "base.decoder.layers.global_layer.mlp.routed_experts.wi_0.value",
                  "base.decoder.layers.global_layer.mlp.routed_experts.wi_1.value",
              ],
              ["base.decoder.layers.local_layers.mlp.routed_experts.wo.value"],
              ["base.decoder.layers.global_layer.mlp.routed_experts.wo.value"],
          ],
      )
      self.assertEqual(
          [keys for keys, _ in exec_order],
          [
              ("mlp.routed_experts.wi_0", "mlp.routed_experts.wi_1"),
              ("mlp.routed_experts.wi_0", "mlp.routed_experts.wi_1"),
              ("mlp.routed_experts.wi_0", "mlp.routed_experts.wi_1"),
              ("mlp.routed_experts.wi_0", "mlp.routed_experts.wi_1"),
              ("mlp.routed_experts.wo",),
              ("mlp.routed_experts.wo",),
              ("mlp.routed_experts.wo",),
              ("mlp.routed_experts.wo",),
          ],
      )
      self.assertGreater(len(restore_key_batches[4]), 1)
    self.assertTrue(all(a.is_deleted() for a in live_expert_arrays))

  @parameterized.named_parameters(
      ("unfused", False, False),
      ("prefused_unsplit", True, False),
      ("prefused_split_tp2", True, True),
  )
  def test_nested_local_layers_cpu_staging(self, ckpt_prefused, shard_wi):
    params = _prefuse(self.qwen3_5_params) if ckpt_prefused else self.qwen3_5_params
    step_dir = _save(
        self.create_tempdir().full_path, params, flavor="nnx_rl_model_params", use_ocdbt=False, use_zarr3=False
    )
    target = _rollout_target(_TINY_QWEN3_5_MOE, prefuse=True, shard_wi=shard_wi)
    expected = _expected_weights(
        _TINY_QWEN3_5_MOE, self.qwen3_5_params, _rollout_target(_TINY_QWEN3_5_MOE, prefuse=True, shard_wi=shard_wi)
    )
    cpu_dev = jax.local_devices(backend="cpu")[0]
    expected_cpu_sharding = jax.sharding.SingleDeviceSharding(cpu_dev)
    mcu = scanned_checkpoint_loader.model_creation_utils
    orig_resolve = mcu._resolve_pretrained_restore_checkpointer_and_metadata  # pylint: disable=protected-access
    orig_exec = scanned_checkpoint_loader.MaxTextToMaxTextConverter._execute_group  # pylint: disable=protected-access
    restore_records: list[tuple[dict, dict]] = []
    local_wi_5d: list[jax.Array] = []
    slot_staged_inputs: list[list[jax.Array]] = []
    local_5d_alive_per_slot: list[bool] = []
    local_indices_seen: list[int | None] = []

    class _SpyCkptr:
      """Checkpointer proxy recording restore args and staged 5D arrays."""

      def __init__(self, inner):
        self._inner = inner

      def restore(self, path, *, item, transforms, restore_args):
        out = self._inner.restore(path, item=item, transforms=transforms, restore_args=restore_args)
        flat_args = traverse_util.flatten_dict(restore_args)
        flat_out = traverse_util.flatten_dict(out)
        restore_records.append((flat_args, flat_out))
        for k, v in flat_out.items():
          if "local_layers" in k and k[-2] in ("wi", "wi_0", "wi_1"):
            local_wi_5d.append(v)
        return out

      def close(self):
        if hasattr(self._inner, "close"):
          self._inner.close()

    def _spy_exec(conv_self, group, src_flat, tgt_flat):
      if any("local_layers" in k and k[-1] in ("wi", "wi_0", "wi_1") for k in group.source_keys):
        local_indices_seen.append(group.local_index)
        for prev in slot_staged_inputs:
          for arr in prev:
            assert arr.is_deleted(), "previous slot staged slice was not freed"
        local_5d_alive_per_slot.append(all(not a.is_deleted() for a in local_wi_5d))
        slot_staged_inputs.append([src_flat[k] for k in group.source_keys])
      return orig_exec(conv_self, group, src_flat, tgt_flat)

    def _spy_resolve(cfg, **kwargs):
      ckptr, meta = orig_resolve(cfg, **kwargs)
      return _SpyCkptr(ckptr), meta

    with (
        mock.patch.object(mcu, "_resolve_pretrained_restore_checkpointer_and_metadata", side_effect=_spy_resolve),
        mock.patch.object(scanned_checkpoint_loader.MaxTextToMaxTextConverter, "_execute_group", _spy_exec),
        mock.patch.object(mcu, "_is_pathways_backend", return_value=False),
        mock.patch.object(jax, "process_count", return_value=1),
    ):
      scanned_checkpoint_loader.load_scanned_checkpoint(
          step_dir, target, {**_TINY_QWEN3_5_MOE, "prefuse_moe_weights": True}
      )

    self._assert_loaded(target, expected)
    self.assertEqual(local_indices_seen, [None, None, None])
    self.assertEqual(local_5d_alive_per_slot, [True, True, True])
    self.assertTrue(all(a.is_deleted() for a in local_wi_5d))
    self.assertTrue(all(a.is_deleted() for batch in slot_staged_inputs for a in batch))
    # First batch is local_layers wi (or wi_0 + wi_1 together): staged on CPU with mesh/mesh_axes cleared.
    local_wi_args = restore_records[0][0]
    self.assertLen(local_wi_args, 1 if ckpt_prefused else 2)
    for arg in local_wi_args.values():
      self.assertEqual(arg.sharding, expected_cpu_sharding)
      self.assertIsNone(arg.mesh)
      self.assertIsNone(arg.mesh_axes)
    # global_layer wi (batch 1) and all non-expert local_layers leaves (batch 4) stay mesh-sharded.
    for arg in restore_records[1][0].values():
      self.assertIsInstance(arg.sharding, jax.sharding.NamedSharding)
    non_expert_local = [arg for k, arg in restore_records[4][0].items() if "local_layers" in k]
    self.assertNotEmpty(non_expert_local)
    for arg in non_expert_local:
      self.assertIsInstance(arg.sharding, jax.sharding.NamedSharding)

  @parameterized.named_parameters(("pathways", True, 1), ("multihost", False, 2))
  def test_nested_local_layers_cpu_staging_bypassed(self, is_pathways, proc_count):
    params = _prefuse(self.qwen3_5_params)
    step_dir = _save(
        self.create_tempdir().full_path, params, flavor="nnx_rl_model_params", use_ocdbt=False, use_zarr3=False
    )
    target = _rollout_target(_TINY_QWEN3_5_MOE, prefuse=True, shard_wi=True)
    expected = _expected_weights(
        _TINY_QWEN3_5_MOE, self.qwen3_5_params, _rollout_target(_TINY_QWEN3_5_MOE, prefuse=True, shard_wi=True)
    )
    mcu = scanned_checkpoint_loader.model_creation_utils
    orig_resolve = mcu._resolve_pretrained_restore_checkpointer_and_metadata  # pylint: disable=protected-access
    orig_exec = scanned_checkpoint_loader.MaxTextToMaxTextConverter._execute_group  # pylint: disable=protected-access
    orig_is_pathways = mcu._is_pathways_backend  # pylint: disable=protected-access
    orig_proc_count = jax.process_count
    first_batch_args: list = []
    local_indices_seen: list[int | None] = []

    class _SpyCkptr:
      """Checkpointer proxy capturing first-batch restore args."""

      def __init__(self, inner):
        self._inner = inner

      def restore(self, path, *, item, transforms, restore_args):
        if not first_batch_args:
          first_batch_args.extend(traverse_util.flatten_dict(restore_args).values())
        with (
            mock.patch.object(mcu, "_is_pathways_backend", orig_is_pathways),
            mock.patch.object(jax, "process_count", orig_proc_count),
        ):
          return self._inner.restore(path, item=item, transforms=transforms, restore_args=restore_args)

      def close(self):
        if hasattr(self._inner, "close"):
          self._inner.close()

    def _spy_resolve(cfg, **kwargs):
      with (
          mock.patch.object(mcu, "_is_pathways_backend", orig_is_pathways),
          mock.patch.object(jax, "process_count", orig_proc_count),
      ):
        ckptr, meta = orig_resolve(cfg, **kwargs)
      return _SpyCkptr(ckptr), meta

    def _spy_exec(conv_self, group, src_flat, tgt_flat):
      if any("local_layers" in k and k[-1] in ("wi_0", "wi_1") for k in group.source_keys):
        local_indices_seen.append(group.local_index)
      return orig_exec(conv_self, group, src_flat, tgt_flat)

    with (
        mock.patch.object(mcu, "_resolve_pretrained_restore_checkpointer_and_metadata", side_effect=_spy_resolve),
        mock.patch.object(scanned_checkpoint_loader.MaxTextToMaxTextConverter, "_execute_group", _spy_exec),
        mock.patch.object(mcu, "_is_pathways_backend", return_value=is_pathways),
        mock.patch.object(jax, "process_count", return_value=proc_count),
    ):
      scanned_checkpoint_loader.load_scanned_checkpoint(
          step_dir, target, {**_TINY_QWEN3_5_MOE, "prefuse_moe_weights": True}
      )

    self._assert_loaded(target, expected)
    self.assertEqual(local_indices_seen, [None, None, None])
    self.assertNotEmpty(first_batch_args)
    for arg in first_batch_args:
      self.assertIsInstance(arg.sharding, jax.sharding.NamedSharding)

  def test_identity_group_preserves_alias_and_frees_cast_or_resharded(self):
    devices = np.asarray(jax.devices()[:4])
    mesh_1d = jax.sharding.Mesh(devices, ("fsdp",))
    mesh_2d = jax.sharding.Mesh(devices.reshape(2, 2), ("data", "tensor"))
    rep_1d = jax.sharding.NamedSharding(mesh_1d, jax.sharding.PartitionSpec())
    rep_2d = jax.sharding.NamedSharding(mesh_2d, jax.sharding.PartitionSpec())
    sharded_2d = jax.sharding.NamedSharding(mesh_2d, jax.sharding.PartitionSpec(None, "tensor"))

    src_alias = jax.device_put(jnp.arange(8.0, dtype=jnp.float32).reshape(2, 4), rep_2d)
    src_equiv = jax.device_put(jnp.arange(8.0, dtype=jnp.float32).reshape(2, 4), rep_1d)
    src_cast = jax.device_put(jnp.arange(8.0, dtype=jnp.float32).reshape(2, 4), rep_2d)
    src_reshard = jax.device_put(jnp.arange(8.0, dtype=jnp.float32).reshape(2, 4), sharded_2d)
    model = _TreeModule({"alias": src_alias, "equiv": src_equiv, "cast": src_cast, "reshard": src_reshard})
    tgt_params = {
        "alias": jax.device_put(jnp.zeros((2, 4), dtype=jnp.float32), rep_2d),
        "equiv": jax.device_put(jnp.zeros((2, 4), dtype=jnp.float32), rep_2d),
        "cast": jax.device_put(jnp.zeros((2, 4), dtype=jnp.bfloat16), rep_2d),
        "reshard": jax.device_put(jnp.zeros((2, 4), dtype=jnp.float32), rep_2d),
    }
    target = _RolloutModelTarget(tgt_params, jnp.ones((1,)))

    class _IdentityConverter(_FakeConverter):
      """Stub converter exercising identity-group aliasing and frees."""

      groups = (
          _Group("identity", (("alias",),), (("alias",),)),
          _Group("identity", (("equiv",),), (("equiv",),)),
          _Group("identity", (("cast",),), (("cast",),)),
          _Group("identity", (("reshard",),), (("reshard",),)),
      )

      def _execute_group(self, group, src_flat, tgt_flat):
        key = group.source_keys[0]
        arr = src_flat[key]
        if key == ("cast",):
          return [(key, arr.astype(jnp.bfloat16))]
        return [(key, arr)]

      def convert(self, src_pytree, target_state):
        src_flat = traverse_util.flatten_dict(src_pytree.to_pure_dict())
        tgt_flat = traverse_util.flatten_dict(target_state.to_pure_dict()["model"])
        result = {}
        for group in self._build_plan(src_flat, tgt_flat, frozenset()):
          result.update(self._execute_group(group, dict(src_flat), tgt_flat))
        return {"model": jax.tree_util.tree_map(nnx.Param, traverse_util.unflatten_dict(result))}

    scanned_cfg = _stub_cfg()
    with (
        mock.patch.object(scanned_checkpoint_loader.pyconfig, "initialize", return_value=scanned_cfg),
        _patch_streaming_restore(model, cfg=scanned_cfg, mesh=mesh_2d),
        mock.patch.object(scanned_checkpoint_loader, "MaxTextToMaxTextConverter", _IdentityConverter),
    ):
      scanned_checkpoint_loader.load_and_convert_scanned_checkpoint(
          "/ckpt/items",
          target,
          mesh_tp=1,
          ckpt_prefuse_moe=False,
          fp8_moe=False,
          maxtext_config_overrides={"model_name": "qwen3-test"},
      )

    self.assertFalse(src_alias.is_deleted())
    self.assertFalse(src_equiv.is_deleted())
    self.assertTrue(src_cast.is_deleted())
    self.assertTrue(src_reshard.is_deleted())
    loaded = target.transformer_state.to_pure_dict()["model"]
    for name in ("alias", "equiv", "cast", "reshard"):
      self.assertFalse(loaded[name].is_deleted())


def _child_main(_argv):
  """Runs `LoadScannedCheckpointTest` inside the 4-CPU-device child process."""
  if jax.device_count() < _REQUIRED_DEVICES:
    raise SystemExit(f"expected >= {_REQUIRED_DEVICES} CPU devices, got {jax.device_count()}")
  suite = unittest.defaultTestLoader.loadTestsFromTestCase(LoadScannedCheckpointTest)
  result = unittest.TextTestRunner(verbosity=2).run(suite)
  if not result.wasSuccessful():
    sys.exit(1)
  print(f"{_SENTINEL} ran={result.testsRun - len(result.skipped)}")


if __name__ == "__main__":
  if _IN_CHILD:
    app.run(_child_main, argv=[sys.argv[0]])
  else:
    absltest.main()
