# Copyright 2025-2026 Google LLC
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

"""Tests for NNX restore reuse and the initialization fallback in setup_initial_state.

Tests with a tiny model and real checkpointing check that a full matching
restore skips initialization and that a params-only load keeps init values for
everything else. Unit tests check when _can_reuse_restored_state accepts or
rejects a restore. GPU tests mock the loader to check pinned-host optimizer
placement. The real-checkpointing tests mock get_abstract_state, which supplies only
shapes and shardings; all values come from the checkpoint and from initialization.
"""

import os
import shutil
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

from flax import nnx
import jax
import jax.numpy as jnp
from maxtext.common import checkpointing
from maxtext.common import train_state_nnx
from maxtext.utils import maxtext_utils
import numpy as np
import optax
import orbax.checkpoint.experimental.emergency.checkpoint_manager as emergency_checkpoint_manager
import pytest

_TX = optax.scale_by_adam()  # flat opt_state {count, mu, nu}, as an un-chained optimizer (e.g. adam_pax) produces

# Rows must differ: batch-norm centres identical rows to zero, which zeroes the gradients and leaves
# the adam moments at zero, so a dropped-moment restore would go unnoticed.
_TRAIN_X = jnp.arange(8, dtype=jnp.float32).reshape(4, 2)


class _Model(nnx.Module):
  """Linear + batch-norm + dropout: weights, batch stats, and an rng stream."""

  def __init__(self, rngs: nnx.Rngs):
    self.linear = nnx.Linear(2, 3, rngs=rngs)
    self.bn = nnx.BatchNorm(3, rngs=rngs)
    self.dropout = nnx.Dropout(rate=0.5, rngs=rngs)

  def __call__(self, x, deterministic=False):
    return self.dropout(self.bn(self.linear(x), use_running_average=deterministic), deterministic=deterministic)


class _PlainModel(nnx.Module):
  """Linear only -> checkpoint has no batch stats / rng (like a Linen-trained one)."""

  def __init__(self, rngs: nnx.Rngs):
    self.linear = nnx.Linear(2, 3, rngs=rngs)

  def __call__(self, x, deterministic=False):
    return self.linear(x)


class _RngModel(nnx.Module):
  """Same weights as _PlainModel plus a dropout rng -> the extra state is non-Param."""

  def __init__(self, rngs: nnx.Rngs):
    self.linear = nnx.Linear(2, 3, rngs=rngs)
    self.dropout = nnx.Dropout(rate=0.5, rngs=rngs)

  def __call__(self, x, deterministic=False):
    return self.dropout(self.linear(x), deterministic=deterministic)


def _init_fn(model_cls, seed):
  def fn():
    model = model_cls(nnx.Rngs(seed))
    return train_state_nnx.TrainStateNNX(model, nnx.Optimizer(model, _TX, wrt=nnx.Param))

  return fn


def _config():
  """A config with every field setup_initial_state + load_state_if_possible + save read for NNX."""
  return SimpleNamespace(
      enable_diloco=False,
      enable_checkpointing=True,
      enable_continuous_checkpointing=False,
      enable_emergency_checkpoint=False,
      enable_multi_tier_checkpointing=False,
      enable_autocheckpoint=False,
      checkpoint_period=1,
      local_checkpoint_period=0,
      async_checkpointing=False,
      dataset_type="tfds",
      lora=None,
      checkpoint_storage_target_data_file_size_bytes=checkpointing.DEFAULT_OCDBT_TARGET_DATA_FILE_SIZE,
      elastic_enabled=False,
      logical_axis_rules=[],
      load_parameters_path="",
      load_full_state_path="",
      checkpoint_storage_concurrent_gb=8,
      enable_single_replica_ckpt_restoring=False,
      checkpoint_storage_use_ocdbt=True,
      checkpoint_storage_use_zarr3=True,
      enable_orbax_v1=False,
      checkpoint_conversion_fn=None,
      source_checkpoint_layout="orbax",
      expansion_factor_real_data=-1,
      scan_layers=False,
      optimizer_memory_host_offload=False,
      optimizer_device_resident_gib=0.0,
      parameter_memory_host_offload=False,
  )


class TestSetupInitialStateNNX(unittest.TestCase):
  """Drive the real setup_initial_state restore path with a tiny model."""

  def setUp(self):
    self._dir = tempfile.mkdtemp()
    self.addCleanup(shutil.rmtree, self._dir, ignore_errors=True)
    self._mesh = jax.sharding.Mesh(jax.devices(), ("x",))

  def _manager(self):
    return checkpointing.create_orbax_checkpoint_manager(
        os.path.join(self._dir, "ckpt"),
        enable_checkpointing=True,
        use_async=False,
        save_interval_steps=1,
        dataset_type="tfds",
    )

  def _sharded_abstract(self, init_fn, optimizer_host_offload=False):
    """Return an abstract state tree annotated with explicit shardings."""
    repl = jax.sharding.NamedSharding(self._mesh, jax.sharding.PartitionSpec())
    abstract = nnx.eval_shape(lambda: nnx.state(init_fn()))
    abstract = jax.tree.map(
        lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype, sharding=repl) if hasattr(x, "shape") else x, abstract
    )
    if optimizer_host_offload:
      host = repl.with_memory_kind("pinned_host")
      abstract["optimizer"] = jax.tree.map(
          lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype, sharding=host), abstract["optimizer"]
      )
    return abstract

  def _setup(self, manager, init_fn, config):
    """Call the real setup_initial_state, patching only get_abstract_state for the tiny model."""
    abstract = self._sharded_abstract(init_fn, config.optimizer_memory_host_offload)
    shardings = jax.tree.map(lambda x: x.sharding, abstract)
    with mock.patch.object(maxtext_utils, "get_abstract_state", return_value=(abstract, None, shardings)):
      state, *_ = maxtext_utils.setup_initial_state(None, config, self._mesh, manager, init_fn, True)
    return state.to_pure_dict()

  def _train_and_save(self, manager, model_cls, config, seed=0):
    """One training step (advances step/rng/batch-stats/optimizer), then save; return the saved pure dict."""
    ts = _init_fn(model_cls, seed)()
    grads = nnx.grad(lambda m: jnp.mean(m(_TRAIN_X, deterministic=False) ** 2))(ts.model)
    ts.apply_gradients(grads)
    saved = nnx.state(ts).to_pure_dict()
    checkpointing.maybe_save_checkpoint(manager, nnx.state(ts), config, data_iterator=None, step=1)
    checkpointing.wait_until_finished(manager)
    return saved

  def test_restores_full_state_via_overlay(self):
    """setup_initial_state overlays the checkpoint onto init: weights + optimizer + rng + batch stats come from disk."""
    config = _config()
    manager = self._manager()
    saved = self._train_and_save(manager, _Model, config, seed=0)
    restored = self._setup(manager, _init_fn(_Model, 999), config)  # a DIFFERENT init seed than the ckpt
    self.assertTrue(jnp.allclose(restored["model"]["linear"]["kernel"], saved["model"]["linear"]["kernel"]))
    self.assertEqual(int(restored["optimizer"]["step"]), int(saved["optimizer"]["step"]))
    self.assertEqual(int(restored["model"]["dropout"]["rngs"]["count"]), int(saved["model"]["dropout"]["rngs"]["count"]))
    self.assertTrue(jnp.allclose(restored["model"]["bn"]["mean"], saved["model"]["bn"]["mean"]))
    # mu/nu specifically: a fresh init leaves them all-zero, and the `count` scalar alone must not
    # be able to satisfy this. The first assert also fails loudly if the fixture stops training.
    for moment in ("mu", "nu"):
      saved_leaves = jax.tree.leaves(saved["optimizer"]["opt_state"][moment])
      restored_leaves = jax.tree.leaves(restored["optimizer"]["opt_state"][moment])
      self.assertTrue(any(float(jnp.abs(x).sum()) > 0 for x in saved_leaves), f"fixture: saved {moment} is zero")
      for want, got in zip(saved_leaves, restored_leaves):
        self.assertTrue(jnp.allclose(want, got))

  def test_no_checkpoint_returns_fresh_init(self):
    """With nothing on disk, setup_initial_state returns a plain init state."""
    config = _config()
    manager = self._manager()  # nothing saved
    init_kernel = nnx.state(_init_fn(_Model, 7)()).to_pure_dict()["model"]["linear"]["kernel"]
    state = self._setup(manager, _init_fn(_Model, 7), config)
    self.assertTrue(jnp.allclose(state["model"]["linear"]["kernel"], init_kernel))

  def test_old_checkpoint_without_nnx_aux_keeps_init_value(self):
    """A checkpoint carrying every weight but no nnx_aux keeps the rng at its init, not key(0)."""
    config = _config()
    manager = self._manager()
    saved = self._train_and_save(manager, _PlainModel, config, seed=0)  # linear + optimizer, no nnx_aux
    init = nnx.state(_init_fn(_RngModel, 999)()).to_pure_dict()
    restored = self._setup(manager, _init_fn(_RngModel, 999), config)
    # The rng was absent from the ckpt -> kept at its init.
    self.assertEqual(int(restored["model"]["dropout"]["rngs"]["count"]), int(init["model"]["dropout"]["rngs"]["count"]))
    # The linear weights really came from the ckpt, not from init -- compare values, not shapes.
    self.assertTrue(jnp.allclose(restored["model"]["linear"]["kernel"], saved["model"]["linear"]["kernel"]))
    self.assertFalse(jnp.allclose(restored["model"]["linear"]["kernel"], init["model"]["linear"]["kernel"]))

  def test_missing_weight_raises_naming_the_path(self):
    """A weight the checkpoint doesn't carry is an error, not a silent untrained init value."""
    config = _config()
    manager = self._manager()
    self._train_and_save(manager, _PlainModel, config, seed=0)  # no batch-norm weights on disk
    with self.assertRaises(ValueError) as ctx:
      self._setup(manager, _init_fn(_Model, 999), config)  # _Model's bn scale/bias are nnx.Param
    self.assertIn("bn/scale", str(ctx.exception))

  def test_emergency_manager_overlay_is_not_unwrapped(self):
    """An emergency manager hands back the overlay directly, not under an `items` key."""
    config = _config()
    trained = _init_fn(_Model, 0)()
    grads = nnx.grad(lambda m: jnp.mean(m(_TRAIN_X, deterministic=False) ** 2))(trained.model)
    trained.apply_gradients(grads)
    overlay = nnx.state(trained)  # what an emergency restore returns: the NNX state, unwrapped
    manager = mock.Mock(spec=emergency_checkpoint_manager.CheckpointManager)

    with mock.patch.object(checkpointing, "load_state_if_possible", return_value=(overlay, None)):
      restored = self._setup(manager, _init_fn(_Model, 999), config)  # a DIFFERENT init seed

    # Indexing `restored["items"]` on an nnx.State would raise, so reaching here proves the
    # emergency side ran; the values confirm the overlay, not the init, won.
    saved = overlay.to_pure_dict()
    self.assertTrue(jnp.allclose(restored["model"]["linear"]["kernel"], saved["model"]["linear"]["kernel"]))
    self.assertEqual(int(restored["optimizer"]["step"]), int(saved["optimizer"]["step"]))

  def test_params_only_load_overlays_weights_and_keeps_init(self):
    """A params-only load (load_parameters_path) writes the weights and leaves everything else at init."""
    config = _config()
    _, weights, _ = nnx.split(_init_fn(_Model, 0)().model, nnx.Param, ...)
    init = nnx.state(_init_fn(_Model, 999)()).to_pure_dict()

    with mock.patch.object(checkpointing, "load_state_if_possible", return_value=(None, weights)):
      restored = self._setup(self._manager(), _init_fn(_Model, 999), config)

    # Weights come from the params load...
    want = weights.to_pure_dict()
    self.assertTrue(jnp.allclose(restored["model"]["linear"]["kernel"], want["linear"]["kernel"]))
    self.assertFalse(jnp.allclose(restored["model"]["linear"]["kernel"], init["model"]["linear"]["kernel"]))
    # ...while the optimizer and rng stream stay at their fresh init.
    self.assertEqual(int(restored["optimizer"]["step"]), int(init["optimizer"]["step"]))
    self.assertEqual(int(restored["model"]["dropout"]["rngs"]["count"]), int(init["model"]["dropout"]["rngs"]["count"]))

  def _setup_expecting_no_initialization(self, manager, init_fn, config):
    """Restore the checkpoint and assert that concrete initialization is skipped."""
    abstract = self._sharded_abstract(init_fn, config.optimizer_memory_host_offload)
    shardings = jax.tree.map(lambda x: x.sharding, abstract)
    with mock.patch.object(maxtext_utils, "get_abstract_state", return_value=(abstract, None, shardings)):
      concrete_init = mock.Mock(side_effect=init_fn)
      # Run the real checkpoint-restore path.
      state, *_ = maxtext_utils.setup_initial_state(None, config, self._mesh, manager, concrete_init, True)
    concrete_init.assert_not_called()
    return state.to_pure_dict()

  def test_full_restore_skips_initialization(self):
    """Verify that a full restore skips concrete initialization and exactly preserves the saved state."""
    config = _config()
    manager = self._manager()
    self.addCleanup(manager.close)
    saved = self._train_and_save(manager, _Model, config)
    restore_init_seed = 999
    initializer = _init_fn(_Model, restore_init_seed)
    restored = self._setup_expecting_no_initialization(manager, initializer, config)
    self.assertEqual(jax.tree.structure(saved), jax.tree.structure(restored))
    for expected, actual in zip(jax.tree.leaves(saved), jax.tree.leaves(restored), strict=True):
      self.assertTrue(jnp.array_equal(expected, actual))

  def test_partial_restore_still_initializes(self):
    """A params-only load restores the weights; the optimizer, RNG and batch statistics are initialized."""
    config = _config()
    manager = self._manager()
    self.addCleanup(manager.close)
    saved = self._train_and_save(manager, _Model, config)
    config.load_parameters_path = str(manager.directory / str(checkpointing.latest_step(manager)))
    restore_init_seed = 999
    initializer = _init_fn(_Model, restore_init_seed)
    initial = nnx.state(initializer()).to_pure_dict()
    abstract = self._sharded_abstract(initializer)
    shardings = jax.tree.map(lambda x: x.sharding, abstract)
    concrete_init = mock.Mock(side_effect=initializer)
    with mock.patch.object(maxtext_utils, "get_abstract_state", return_value=(abstract, None, shardings)):
      # No checkpoint manager: weights load from config.load_parameters_path; everything else stays initialized.
      state, *_ = maxtext_utils.setup_initial_state(None, config, self._mesh, None, concrete_init, True)
    concrete_init.assert_called()
    restored = state.to_pure_dict()
    for layer, names in (("linear", ("kernel", "bias")), ("bn", ("scale", "bias"))):
      for name in names:
        self.assertTrue(jnp.array_equal(restored["model"][layer][name], saved["model"][layer][name]))
    self.assertEqual(jax.tree.structure(initial["optimizer"]), jax.tree.structure(restored["optimizer"]))
    for expected, actual in zip(
        jax.tree.leaves(initial["optimizer"]), jax.tree.leaves(restored["optimizer"]), strict=True
    ):
      self.assertTrue(jnp.array_equal(expected, actual))
    for name in ("mean", "var"):
      self.assertTrue(jnp.array_equal(initial["model"]["bn"][name], restored["model"]["bn"][name]))
    for expected, actual in zip(
        jax.tree.leaves(initial["model"]["dropout"]), jax.tree.leaves(restored["model"]["dropout"]), strict=True
    ):
      self.assertTrue(jnp.array_equal(expected, actual))

  @pytest.mark.gpu_only
  def test_matching_host_offloaded_restore_skips_initialization(self):
    """A matching host-offloaded restore bypasses both initialization jits (loader mocked)."""
    if jax.default_backend() != "gpu":
      self.skipTest("Pinned-host optimizer placement requires a GPU")
    config = _config()
    config.optimizer_memory_host_offload = True
    initializer = _init_fn(_Model, 999)
    abstract = self._sharded_abstract(initializer, optimizer_host_offload=True)
    shardings = jax.tree.map(lambda x: x.sharding, abstract)
    restored_state = jax.device_put(nnx.state(_init_fn(_Model, 0)()), shardings)
    with mock.patch.object(checkpointing, "load_state_if_possible", return_value=({"items": restored_state}, None)):
      restored = self._setup_expecting_no_initialization(None, initializer, config)
    for leaf in jax.tree.leaves(restored["optimizer"]):
      self.assertEqual(leaf.sharding.memory_kind, "pinned_host")
    for leaf in jax.tree.leaves(restored["model"]):
      self.assertEqual(leaf.sharding.memory_kind, "device")

  @pytest.mark.gpu_only
  def test_optimizer_offload_fallback_initializes_on_device_then_offloads(self):
    """A fresh start initializes on device, then places optimizer state on pinned host."""
    if jax.default_backend() != "gpu":
      self.skipTest("Pinned-host optimizer placement requires a GPU")
    config = _config()
    config.optimizer_memory_host_offload = True
    initializer = _init_fn(_Model, 999)
    abstract = self._sharded_abstract(initializer, optimizer_host_offload=True)
    shardings = jax.tree.map(lambda x: x.sharding, abstract)
    concrete_init = mock.Mock(side_effect=initializer)
    with (
        mock.patch.object(maxtext_utils, "get_abstract_state", return_value=(abstract, None, shardings)),
        mock.patch.object(checkpointing, "load_state_if_possible", return_value=(None, None)),
    ):
      state, *_ = maxtext_utils.setup_initial_state(None, config, self._mesh, None, concrete_init, True)
    concrete_init.assert_called_once()
    restored = state.to_pure_dict()
    for leaf in jax.tree.leaves(restored["optimizer"]):
      self.assertEqual(leaf.sharding.memory_kind, "pinned_host")
    for leaf in jax.tree.leaves(restored["model"]):
      self.assertEqual(leaf.sharding.memory_kind, "device")

  @pytest.mark.gpu_only
  def test_can_reuse_restored_state_checks_memory_kind(self):
    """Device and pinned-host arrays are not interchangeable, even on the same mesh."""
    if jax.default_backend() != "gpu":
      self.skipTest("Pinned-host placement requires a GPU")
    device = jax.sharding.NamedSharding(self._mesh, jax.sharding.PartitionSpec())
    host = device.with_memory_kind("pinned_host")
    abstract = nnx.State({"value": jax.ShapeDtypeStruct((2,), jnp.float32)})
    device_state = nnx.State({"value": jax.device_put(np.ones(2, np.float32), device)})
    host_state = nnx.State({"value": jax.device_put(np.ones(2, np.float32), host)})
    can_reuse = maxtext_utils._can_reuse_restored_state  # pylint: disable=protected-access
    self.assertTrue(can_reuse(host_state, abstract, nnx.State({"value": host})))
    self.assertFalse(can_reuse(host_state, abstract, nnx.State({"value": device})))
    self.assertFalse(can_reuse(device_state, abstract, nnx.State({"value": host})))

  def test_can_reuse_restored_state_rejects_bad_inputs(self):
    """Only concrete state leaves matching the target shape, dtype and sharding can be reused."""
    can_reuse = maxtext_utils._can_reuse_restored_state  # pylint: disable=protected-access
    repl = jax.sharding.NamedSharding(self._mesh, jax.sharding.PartitionSpec())
    abstract = nnx.State({"value": jax.ShapeDtypeStruct((2,), jnp.float32, sharding=repl)})
    shardings = nnx.State({"value": repl})
    good = nnx.State({"value": jax.device_put(jnp.ones((2,), jnp.float32), repl)})

    self.assertTrue(can_reuse(good, abstract, shardings))
    # Placement is checked against the shardings argument, so an abstract leaf without a sharding can be reused.
    unsharded_abstract = nnx.State({"value": jax.ShapeDtypeStruct((2,), jnp.float32)})
    self.assertTrue(can_reuse(good, unsharded_abstract, shardings))

    wrong_shape = jax.tree.map(lambda x: jnp.zeros(x.shape + (1,), x.dtype), good)
    wrong_dtype = jax.tree.map(lambda x: x.astype(jnp.int16), good)
    rejected = {
        "restore is not an nnx.State": (good.to_pure_dict(), abstract, shardings),
        "abstract is not an nnx.State": (good, abstract.to_pure_dict(), shardings),
        "abstract leaf has neither shape nor dtype": (good, nnx.State({"value": 0}), shardings),
        "abstract leaf has only shape": (good, nnx.State({"value": SimpleNamespace(shape=(2,))}), shardings),
        "abstract leaf has only dtype": (good, nnx.State({"value": SimpleNamespace(dtype=jnp.float32)}), shardings),
        "restore has ShapeDtypeStruct leaves": (abstract, abstract, shardings),
        "restore has host numpy leaves": (jax.tree.map(np.asarray, good), abstract, shardings),
        "restore structure differs": (nnx.State({}), abstract, shardings),
        "wrong shape": (wrong_shape, abstract, shardings),
        "wrong dtype": (wrong_dtype, abstract, shardings),
        "sharding leaf is not a Sharding": (good, abstract, nnx.State({"value": "x"})),
    }
    for name, args in rejected.items():
      with self.subTest(name):
        self.assertFalse(can_reuse(*args))

  def test_can_reuse_restored_state_checks_sharding_paths(self):
    """Check shardings trees with different keys, order and container types."""
    can_reuse = maxtext_utils._can_reuse_restored_state  # pylint: disable=protected-access
    repl = jax.sharding.NamedSharding(self._mesh, jax.sharding.PartitionSpec())
    abstract = nnx.State(
        {
            "a": jax.ShapeDtypeStruct((2,), jnp.float32, sharding=repl),
            "b": jax.ShapeDtypeStruct((2,), jnp.float32, sharding=repl),
        }
    )
    restored = nnx.State({k: jax.device_put(jnp.ones((2,), jnp.float32), repl) for k in ("a", "b")})
    self.assertTrue(can_reuse(restored, abstract, nnx.State({"a": repl, "b": repl})))
    # Same keys in a different insertion order: accepted, because dict keys are flattened in sorted order.
    self.assertTrue(can_reuse(restored, abstract, nnx.State({"b": repl, "a": repl})))
    # Key "c" instead of "b": two leaves like the target, but a different path.
    self.assertFalse(can_reuse(restored, abstract, nnx.State({"a": repl, "c": repl})))
    # Shardings in a different container than the nnx.State target (a list or a plain dict) are rejected.
    self.assertFalse(can_reuse(restored, abstract, [repl, repl]))
    self.assertFalse(can_reuse(restored, abstract, {"a": repl, "b": repl}))

  def test_can_reuse_restored_state_rejects_swapped_shardings(self):
    """Same paths, shapes and dtypes still require the right placement at each path."""
    if len(jax.devices()) < 2:
      self.skipTest("Requires at least two devices; CPU runs can set JAX_NUM_CPU_DEVICES=2")
    shardings = nnx.State(
        {name: jax.sharding.SingleDeviceSharding(device) for name, device in zip(("a", "b"), jax.devices()[:2])}
    )
    abstract = jax.tree.map(lambda s: jax.ShapeDtypeStruct((2,), jnp.float32, sharding=s), shardings)
    restored = jax.tree.map(lambda s: jax.device_put(np.ones(2, np.float32), s), shardings)
    can_reuse = maxtext_utils._can_reuse_restored_state  # pylint: disable=protected-access
    self.assertTrue(can_reuse(restored, abstract, shardings))
    self.assertFalse(can_reuse(restored, abstract, nnx.State({"a": shardings["b"], "b": shardings["a"]})))
    self.assertFalse(can_reuse(nnx.State({"a": restored["b"], "b": restored["a"]}), abstract, shardings))

  def test_real_abstract_state_supports_restore_reuse(self):
    """The production abstract-state builder satisfies the stricter structure check."""
    config = _config()
    config.shard_optimizer_over_data = False
    config.param_scan_axis = 0
    initializer = _init_fn(_Model, 42)
    abstract, _, shardings = maxtext_utils.get_abstract_state(config, self._mesh, initializer)
    state = maxtext_utils._init_concrete_state(initializer, True, config, shardings)  # pylint: disable=protected-access
    self.assertTrue(maxtext_utils._can_reuse_restored_state(state, abstract, shardings))  # pylint: disable=protected-access


if __name__ == "__main__":
  unittest.main()
