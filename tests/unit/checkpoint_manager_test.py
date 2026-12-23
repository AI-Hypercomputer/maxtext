# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Unit tests for the shared Orbax v1 `CheckpointManager`."""

# pylint: disable=protected-access

import os
import subprocess
import sys
import tempfile
from types import SimpleNamespace
from unittest import mock

from absl.testing import absltest
from flax import nnx
import grain
import jax
import jax.numpy as jnp
from maxtext.common import checkpoint_manager
from maxtext.common import checkpointing
from maxtext.common import train_state_nnx
from maxtext.input_pipeline import synthetic_data_processing
import optax
from orbax.checkpoint import v1 as ocp


class _Block(nnx.Module):

  def __init__(self, rngs: nnx.Rngs):
    self.proj = nnx.Linear(2, 2, use_bias=False, rngs=rngs)
    self.stat = nnx.BatchStat(jnp.array([1.0, 2.0]))


class _DecoderModel(nnx.Module):
  """Minimal unscanned decoder supporting `sequential`, `list`, and `legacy` layer containers."""

  def __init__(self, seed: int, *, layout: str = "sequential"):
    rngs = nnx.Rngs(seed)
    block = _Block(rngs)
    self.decoder = nnx.Module()
    if layout == "sequential":
      self.decoder.layers = nnx.Sequential(block)
    elif layout == "list":
      self.decoder.layers = nnx.List([block])
    elif layout == "legacy":
      self.decoder.layers_0 = block
    else:
      raise ValueError(f"Unknown layout: {layout}")
    self.rngs = nnx.Rngs(seed + 100)

  def first_block(self) -> _Block:
    if hasattr(self.decoder, "layers_0"):
      return self.decoder.layers_0
    if isinstance(self.decoder.layers, nnx.Sequential):
      return self.decoder.layers.layers[0]
    return self.decoder.layers[0]


class _WrappedIterator:
  """Minimal adapter exposing `.unwrap()` for Grain checkpointing."""

  def __init__(self, inner):
    self._inner = inner

  def unwrap(self):
    return self._inner


class _StubPlaceholder(synthetic_data_processing.PlaceHolderDataIterator):
  """Placeholder iterator without constructing a mesh-backed generator."""

  def __init__(self):  # pylint: disable=super-init-not-called
    pass


def _make_config(**overrides):
  """Builds a minimal config namespace with checkpoint defaults."""
  defaults = {
      "async_checkpointing": False,
      "async_checkpointing_timeout_secs": None,
      "checkpoint_period": 10,
      "checkpoint_storage_device_host_concurrent_gb": None,
      "checkpoint_storage_use_ocdbt": True,
      "checkpoint_storage_use_zarr3": True,
      "colocated_python_checkpointing": False,
      "max_num_checkpoints_to_keep": None,
      "save_checkpoint_on_start": True,
      "enable_checkpointing": True,
      "dataset_type": "grain",
      "enable_diloco": False,
      "scan_layers": False,
      "enable_autocheckpoint": False,
      "enable_continuous_checkpointing": False,
      "enable_single_replica_ckpt_restoring": False,
      "expansion_factor_real_data": -1.0,
      "lora": None,
  }
  defaults.update(overrides)
  return SimpleNamespace(**defaults)


def _step_model(model: _DecoderModel, optimizer: nnx.Optimizer) -> None:
  grads = nnx.grad(lambda m: jnp.sum(m.first_block().proj.kernel[...] ** 2))(model)
  optimizer.update(model, grads)


@mock.patch.dict(os.environ, {"ENABLE_PATHWAYS_PERSISTENCE": "0"})
class CheckpointManagerTest(absltest.TestCase):

  def _assert_adam_moments(self, source, restored):
    """Compare the one kernel's moments across different decoder container layouts."""
    before, after = source.opt_state[0], restored.opt_state[0]
    for src, dst in ((before.mu, after.mu), (before.nu, after.nu)):
      (expected,) = jax.tree.leaves(src)
      (actual,) = jax.tree.leaves(dst)
      self.assertTrue(jnp.any(expected != 0))
      self.assertTrue(jnp.array_equal(expected, actual))

  def test_rejects_invalid_checkpoint_format_and_nnx_data_iterator(self):
    cfg = _make_config()
    with self.assertRaisesRegex(ValueError, "Unsupported checkpoint_format"):
      checkpoint_manager.CheckpointManager("", cfg, checkpoint_format="invalid")  # pytype: disable=wrong-arg-types

    mgr = checkpoint_manager.CheckpointManager("", cfg, checkpoint_format="nnx")
    with self.assertRaisesRegex(ValueError, "checkpoint_format='train_state'"):
      mgr.save_checkpoint(0, checkpoint_manager.CheckpointState(_DecoderModel(0)), data_iterator=object())
    self.assertIsNone(mgr.get_latest_step())
    self.assertEqual(mgr.restore_checkpoint(checkpoint_manager.CheckpointState(_DecoderModel(0))), (None, None))
    mgr.close()

  def test_init_policy_order_matches_training_engine_contract(self):
    policies = ocp.training.save_decision_policies
    with mock.patch.object(checkpoint_manager.ocp.training, "Checkpointer") as mock_cp:
      checkpoint_manager.CheckpointManager("/tmp/ckpt", _make_config(checkpoint_period=5, save_checkpoint_on_start=True))
      policy = mock_cp.call_args.kwargs["save_decision_policy"]
      self.assertEqual(
          [type(p) for p in policy.policies],
          [policies.FixedIntervalPolicy, policies.PreemptionCheckpointingPolicy, policies.InitialSavePolicy],
      )
      self.assertEqual(policy.policies[0].interval, 5)
      self.assertTrue(mock_cp.call_args.kwargs["context"].pytree.loading.partial_load)

    with mock.patch.object(checkpoint_manager.ocp.training, "Checkpointer") as mock_cp:
      checkpoint_manager.CheckpointManager("/tmp/ckpt", _make_config(save_checkpoint_on_start=False))
      policy = mock_cp.call_args.kwargs["save_decision_policy"]
      self.assertEqual(
          [type(p) for p in policy.policies],
          [policies.FixedIntervalPolicy, policies.PreemptionCheckpointingPolicy],
      )

  def test_train_state_round_trip_with_unwrapped_grain_iterator_and_canonical_keys(self):
    tx = optax.adam(1e-2)
    cfg = _make_config(checkpoint_period=1)
    with tempfile.TemporaryDirectory() as tmpdir:
      mgr = checkpoint_manager.CheckpointManager(tmpdir, cfg, checkpoint_format="train_state")
      model = _DecoderModel(0, layout="sequential")
      optimizer = nnx.Optimizer(model, tx, wrt=nnx.Param)
      _step_model(model, optimizer)
      model.first_block().stat[...] = jnp.array([9.0, 10.0])

      raw_iter = iter(grain.MapDataset.range(10).to_iter_dataset())
      self.assertEqual([next(raw_iter), next(raw_iter), next(raw_iter)], [0, 1, 2])
      wrapped = _WrappedIterator(raw_iter)

      saved = mgr.save_checkpoint(
          1,
          checkpoint_manager.CheckpointState(model=model, optimizer=optimizer),
          custom_metadata={"tag": "pretrain"},
          data_iterator=wrapped,
      )
      self.assertTrue(saved)

      # Only `items` and `iter` are written (no duplicate `model_params`), using `decoder/layers_0`.
      meta = mgr.checkpointer.checkpointables_metadata(1)
      self.assertEqual(set(meta.metadata.keys()), {"items", "iter"})
      self.assertIn("layers_0", meta.metadata["items"]["params"]["params"]["decoder"])
      self.assertNotIn("layers", meta.metadata["items"]["params"]["params"]["decoder"])
      self.assertIn("layers_0", meta.metadata["items"]["opt_state"][0]["mu"]["params"]["decoder"])
      self.assertIn("layers_0", meta.metadata["items"]["nnx_aux"]["model"]["decoder"])

      # Restore into a fresh legacy (`decoder/layers_0`) model AND an `nnx.List` model.
      for target_layout in ("sequential", "legacy", "list"):
        fresh_model = _DecoderModel(5, layout=target_layout)
        fresh_opt = nnx.Optimizer(fresh_model, tx, wrt=nnx.Param)
        fresh_iter = iter(grain.MapDataset.range(10).to_iter_dataset())
        step, custom = mgr.restore_checkpoint(
            checkpoint_manager.CheckpointState(model=fresh_model, optimizer=fresh_opt),
            data_iterator=_WrappedIterator(fresh_iter),
        )
        self.assertEqual(step, 1)
        self.assertEqual(custom, {"tag": "pretrain"})
        self.assertTrue(jnp.array_equal(fresh_model.first_block().proj.kernel[...], model.first_block().proj.kernel[...]))
        self.assertTrue(jnp.array_equal(fresh_model.first_block().stat[...], model.first_block().stat[...]))
        self.assertEqual(int(fresh_opt.step[...]), int(optimizer.step[...]))
        self.assertEqual(next(fresh_iter), 3)
      mgr.close()

  def test_placeholder_iterator_is_skipped(self):
    cfg = _make_config(checkpoint_period=1)
    with tempfile.TemporaryDirectory() as tmpdir:
      mgr = checkpoint_manager.CheckpointManager(tmpdir, cfg, checkpoint_format="train_state")
      model = _DecoderModel(0)
      mgr.save_checkpoint(
          0,
          checkpoint_manager.CheckpointState(model=model),
          data_iterator=_WrappedIterator(_StubPlaceholder()),
      )
      self.assertEqual(set(mgr.checkpointer.checkpointables_metadata(0).metadata.keys()), {"items"})
      mgr.close()

  def test_bidirectional_interoperability_with_common_checkpointing(self):
    tx = optax.adam(1e-2)
    cfg = _make_config(checkpoint_period=1)
    with tempfile.TemporaryDirectory() as tmpdir:
      # 1. Save with `CheckpointManager(format="train_state")`, restore with `common/checkpointing.py`.
      dir_a = os.path.join(tmpdir, "from_manager")
      mgr_a = checkpoint_manager.CheckpointManager(dir_a, cfg, checkpoint_format="train_state")
      m_a = _DecoderModel(1, layout="sequential")
      o_a = nnx.Optimizer(m_a, tx, wrt=nnx.Param)
      _step_model(m_a, o_a)
      it_a = iter(grain.MapDataset.range(10).to_iter_dataset())
      self.assertEqual(next(it_a), 0)
      mgr_a.save_checkpoint(1, checkpoint_manager.CheckpointState(m_a, o_a), data_iterator=_WrappedIterator(it_a))
      mgr_a.close()

      legacy_mgr = checkpointing.create_orbax_checkpoint_manager(
          dir_a, enable_checkpointing=True, use_async=False, save_interval_steps=1
      )
      m_a2 = _DecoderModel(2, layout="legacy")
      o_a2 = nnx.Optimizer(m_a2, tx, wrt=nnx.Param)
      ts_a2 = train_state_nnx.TrainStateNNX(m_a2, o_a2)
      it_a2 = iter(grain.MapDataset.range(10).to_iter_dataset())
      restored, _ = checkpointing.load_state_if_possible(
          legacy_mgr,
          data_iterator=it_a2,
          load_parameters_from_path="",
          load_full_state_from_path="",
          checkpoint_storage_concurrent_gb=1,
          abstract_unboxed_pre_state=jax.eval_shape(lambda: nnx.state(ts_a2)),
          enable_single_replica_ckpt_restoring=False,
          dataset_type="grain",
          maxtext_config=cfg,
      )
      nnx.update(ts_a2, restored["items"])
      self.assertTrue(jnp.array_equal(m_a2.first_block().proj.kernel[...], m_a.first_block().proj.kernel[...]))
      self._assert_adam_moments(o_a, o_a2)
      self.assertEqual(next(it_a2), 1)
      legacy_mgr.close()

      # 2. Save with `common/checkpointing.py`, restore with `CheckpointManager(format="train_state")`.
      dir_b = os.path.join(tmpdir, "from_common")
      common_mgr = checkpointing.create_orbax_checkpoint_manager(
          dir_b, enable_checkpointing=True, use_async=False, save_interval_steps=1
      )
      m_b = _DecoderModel(3, layout="legacy")
      o_b = nnx.Optimizer(m_b, tx, wrt=nnx.Param)
      _step_model(m_b, o_b)
      ts_b = train_state_nnx.TrainStateNNX(m_b, o_b)
      it_b = iter(grain.MapDataset.range(10).to_iter_dataset())
      self.assertEqual([next(it_b), next(it_b)], [0, 1])
      with mock.patch.object(checkpointing.multihost_utils, "reached_preemption_sync_point", return_value=False):
        checkpointing.save_checkpoint(common_mgr, 2, nnx.state(ts_b), config=cfg, data_iterator=it_b, force=True)
      common_mgr.close()

      mgr_b = checkpoint_manager.CheckpointManager(dir_b, cfg, checkpoint_format="train_state")
      m_b2 = _DecoderModel(4, layout="sequential")
      o_b2 = nnx.Optimizer(m_b2, tx, wrt=nnx.Param)
      it_b2 = iter(grain.MapDataset.range(10).to_iter_dataset())
      step, _ = mgr_b.restore_checkpoint(
          checkpoint_manager.CheckpointState(m_b2, o_b2), data_iterator=_WrappedIterator(it_b2)
      )
      self.assertEqual(step, 2)
      self.assertTrue(jnp.array_equal(m_b2.first_block().proj.kernel[...], m_b.first_block().proj.kernel[...]))
      self.assertEqual(int(o_b2.step[...]), int(o_b.step[...]))
      self._assert_adam_moments(o_b, o_b2)
      self.assertEqual(next(it_b2), 2)
      mgr_b.close()

  def test_cross_format_auto_detection_between_nnx_and_train_state(self):
    tx = optax.adam(1e-2)
    cfg = _make_config(checkpoint_period=1)
    with tempfile.TemporaryDirectory() as tmpdir:
      # Save as `nnx` (`list`), restore via `train_state` manager into `sequential` and `list`.
      nnx_dir = os.path.join(tmpdir, "nnx_dir")
      m1 = _DecoderModel(0, layout="list")
      o1 = nnx.Optimizer(m1, tx, wrt=nnx.Param)
      _step_model(m1, o1)
      nnx_mgr = checkpoint_manager.CheckpointManager(nnx_dir, cfg, checkpoint_format="nnx")
      nnx_mgr.save_checkpoint(1, checkpoint_manager.CheckpointState(m1, o1))
      self.assertEqual(
          set(nnx_mgr.checkpointer.checkpointables_metadata(1).metadata.keys()), {"model_params", "optimizer_state"}
      )
      nnx_mgr.close()

      ts_reader = checkpoint_manager.CheckpointManager(nnx_dir, cfg, checkpoint_format="train_state")
      for target_layout in ("list", "sequential"):
        m2 = _DecoderModel(9, layout=target_layout)
        o2 = nnx.Optimizer(m2, tx, wrt=nnx.Param)
        it2 = iter(grain.MapDataset.range(10).to_iter_dataset())
        step, _ = ts_reader.restore_checkpoint(checkpoint_manager.CheckpointState(m2, o2), data_iterator=it2)
        self.assertEqual(step, 1)
        self.assertTrue(jnp.array_equal(m2.first_block().proj.kernel[...], m1.first_block().proj.kernel[...]))
        self._assert_adam_moments(o1, o2)
        self.assertEqual(next(it2), 0)  # No `iter` checkpointable in `nnx` format.
      ts_reader.close()

      # Save as `train_state`, restore via `nnx` manager.
      ts_dir = os.path.join(tmpdir, "ts_dir")
      ts_mgr = checkpoint_manager.CheckpointManager(ts_dir, cfg, checkpoint_format="train_state")
      ts_mgr.save_checkpoint(2, checkpoint_manager.CheckpointState(m1, o1))
      ts_mgr.close()

      nnx_reader = checkpoint_manager.CheckpointManager(ts_dir, cfg, checkpoint_format="nnx")
      m3 = _DecoderModel(8, layout="sequential")
      o3 = nnx.Optimizer(m3, tx, wrt=nnx.Param)
      step, _ = nnx_reader.restore_checkpoint(checkpoint_manager.CheckpointState(m3, o3))
      self.assertEqual(step, 2)
      self.assertTrue(jnp.array_equal(m3.first_block().proj.kernel[...], m1.first_block().proj.kernel[...]))
      self.assertEqual(int(o3.step[...]), int(o1.step[...]))
      self._assert_adam_moments(o1, o3)
      nnx_reader.close()

  def test_weights_only_restore_policy_for_both_formats(self):
    tx = optax.adam(1e-2)
    cfg = _make_config(checkpoint_period=1)
    for fmt in ("nnx", "train_state"):
      with self.subTest(fmt=fmt), tempfile.TemporaryDirectory() as tmpdir:
        mgr = checkpoint_manager.CheckpointManager(tmpdir, cfg, checkpoint_format=fmt)
        src = _DecoderModel(0)
        mgr.save_checkpoint(1, checkpoint_manager.CheckpointState(model=src, optimizer=None))

        dst = _DecoderModel(7)
        dst_opt = nnx.Optimizer(dst, tx, wrt=nnx.Param)
        with self.assertRaisesRegex(checkpoint_manager.CheckpointRestoreError, "no optimizer state"):
          mgr.restore_checkpoint(checkpoint_manager.CheckpointState(dst, dst_opt))

        step, _ = mgr.restore_checkpoint(checkpoint_manager.CheckpointState(dst, dst_opt), allow_weights_only=True)
        self.assertEqual(step, 1)
        self.assertTrue(jnp.array_equal(dst.first_block().proj.kernel[...], src.first_block().proj.kernel[...]))

        dst_no_opt = _DecoderModel(8)
        step, _ = mgr.restore_checkpoint(checkpoint_manager.CheckpointState(dst_no_opt, None))
        self.assertEqual(step, 1)
        self.assertTrue(jnp.array_equal(dst_no_opt.first_block().proj.kernel[...], src.first_block().proj.kernel[...]))

        # Loading weights-only (optimizer=None) from a full checkpoint containing optimizer state.
        src_opt = nnx.Optimizer(src, tx, wrt=nnx.Param)
        _step_model(src, src_opt)
        mgr.save_checkpoint(2, checkpoint_manager.CheckpointState(src, src_opt))
        dst_weights_only = _DecoderModel(9)
        step, _ = mgr.restore_checkpoint(checkpoint_manager.CheckpointState(dst_weights_only, None), step=2)
        self.assertEqual(step, 2)
        self.assertTrue(
            jnp.array_equal(dst_weights_only.first_block().proj.kernel[...], src.first_block().proj.kernel[...])
        )
        mgr.close()

  def test_train_state_step_only_is_complete_for_sgd_but_not_adam(self):
    with tempfile.TemporaryDirectory() as tmpdir:
      mgr = checkpoint_manager.CheckpointManager(tmpdir, _make_config(), checkpoint_format="train_state")
      src = _DecoderModel(0)
      src_opt = nnx.Optimizer(src, optax.sgd(0.01), wrt=nnx.Param)
      _step_model(src, src_opt)
      mgr.save_checkpoint(1, checkpoint_manager.CheckpointState(src, src_opt), force=True)

      dst = _DecoderModel(1)
      adam = nnx.Optimizer(dst, optax.adam(0.01), wrt=nnx.Param)
      with self.assertRaisesRegex(checkpoint_manager.CheckpointRestoreError, "no optimizer state"):
        mgr.restore_checkpoint(checkpoint_manager.CheckpointState(dst, adam))
      sgd = nnx.Optimizer(dst, optax.sgd(0.01), wrt=nnx.Param)
      mgr.restore_checkpoint(checkpoint_manager.CheckpointState(dst, sgd))
      self.assertEqual(int(sgd.step[...]), 1)
      self.assertTrue(jnp.array_equal(dst.first_block().proj.kernel[...], src.first_block().proj.kernel[...]))
      mgr.close()

  def test_nnx_rejects_extra_decoder_layers(self):
    with tempfile.TemporaryDirectory() as tmpdir:
      mgr = checkpoint_manager.CheckpointManager(tmpdir, _make_config(), checkpoint_format="nnx")
      src = _DecoderModel(0, layout="list")
      src.decoder.layers.append(_Block(nnx.Rngs(1)))
      mgr.save_checkpoint(1, checkpoint_manager.CheckpointState(src), force=True)
      dst = _DecoderModel(2, layout="sequential")
      with self.assertRaisesRegex(checkpoint_manager.CheckpointRestoreError, "could not be restored"):
        mgr.restore_checkpoint(checkpoint_manager.CheckpointState(dst))
      mgr.close()

  def test_restore_rejects_missing_weight_and_unknown_format(self):
    cfg = _make_config(checkpoint_period=1)
    with tempfile.TemporaryDirectory() as tmpdir:
      mgr = checkpoint_manager.CheckpointManager(tmpdir, cfg, checkpoint_format="train_state")
      cp = mgr.checkpointer
      cp.save_checkpointables(0, {"items": {"params": {"params": {"other": jnp.ones((2,))}}}}, force=True)
      with self.assertRaisesRegex(checkpoint_manager.CheckpointRestoreError, "does not match"):
        mgr.restore_checkpoint(checkpoint_manager.CheckpointState(_DecoderModel(0), None), step=0)

      cp.save_checkpointables(1, {"unknown": {"x": jnp.ones((1,))}}, force=True)
      with self.assertRaisesRegex(checkpoint_manager.CheckpointRestoreError, "neither 'items' nor 'model_params'"):
        mgr.restore_checkpoint(checkpoint_manager.CheckpointState(_DecoderModel(0), None), step=1)
      mgr.close()

  def test_async_save_reaps_response_and_pins_non_params(self):
    cfg = _make_config(async_checkpointing=True, checkpoint_period=1)
    with mock.patch.object(checkpoint_manager.ocp.training, "Checkpointer") as mock_cp_cls:
      mock_cp = mock_cp_cls.return_value
      mock_cp.should_save.return_value = True
      mock_cp.checkpoints = []
      response = mock.MagicMock()
      mock_cp.save_checkpointables_async.return_value = response

      mgr = checkpoint_manager.CheckpointManager("/tmp/async_ckpt", cfg, checkpoint_format="train_state")
      model = _DecoderModel(0)
      self.assertTrue(mgr.save_checkpoint(1, checkpoint_manager.CheckpointState(model)))
      self.assertNotEmpty(mgr._in_flight_non_param_refs)
      response.on_complete.assert_called_once()

      mgr.wait_until_finished()
      mock_cp.wait.assert_called()
      response.result.assert_called_once_with()
      self.assertEmpty(mgr._in_flight_non_param_refs)

      # The checkpointer error takes precedence, but the response must still be joined once.
      mgr.save_checkpoint(2, checkpoint_manager.CheckpointState(model))
      mock_cp.wait.side_effect = TimeoutError("wait failed")
      response.result.side_effect = OSError("response failed")
      with self.assertRaisesRegex(TimeoutError, "wait failed"):
        mgr.wait_until_finished()
      self.assertEqual(response.result.call_count, 2)
      self.assertEmpty(mgr._in_flight_non_param_refs)

      # KeyboardInterrupt clears the pending response without blocking on `.result()`.
      mock_cp.wait.side_effect = None
      response2 = mock.MagicMock()
      mock_cp.save_checkpointables_async.return_value = response2
      mgr.save_checkpoint(3, checkpoint_manager.CheckpointState(model))
      mock_cp.wait.side_effect = KeyboardInterrupt()
      with self.assertRaises(KeyboardInterrupt):
        mgr.wait_until_finished()
      response2.result.assert_not_called()

  def test_train_state_restores_partition_state_pinned_host_and_prng_sharding(self):
    def _label_fn(params):
      return jax.tree_util.tree_map_with_path(
          lambda path, _: "frozen" if any(getattr(k, "key", None) == "frozen_w" for k in path) else "trainable",
          params,
      )

    class _MixedModel(nnx.Module):

      def __init__(self, seed: int):
        self.decoder = _DecoderModel(seed, layout="sequential").decoder
        self.frozen_w = nnx.Param(jnp.ones((2,)))
        self.rngs = nnx.Rngs(seed + 10)

    tx = optax.multi_transform({"trainable": optax.adamw(1e-2), "frozen": optax.set_to_zero()}, _label_fn)
    cfg = _make_config(checkpoint_period=1)
    with tempfile.TemporaryDirectory() as tmpdir:
      mgr = checkpoint_manager.CheckpointManager(tmpdir, cfg, checkpoint_format="train_state")
      src = _MixedModel(0)
      src_opt = nnx.Optimizer(src, tx, wrt=nnx.Param)
      grads = nnx.grad(lambda m: jnp.sum(m.decoder.layers.layers[0].proj.kernel[...] ** 2) + jnp.sum(m.frozen_w[...]))(
          src
      )
      src_opt.update(src, grads)
      self.assertTrue(mgr.save_checkpoint(1, checkpoint_manager.CheckpointState(src, src_opt)))
      # Duplicate save at the same step is skipped.
      self.assertFalse(mgr.save_checkpoint(1, checkpoint_manager.CheckpointState(src, src_opt)))

      dst = _MixedModel(3)
      dst_opt = nnx.Optimizer(dst, tx, wrt=nnx.Param)
      step, _ = mgr.restore_checkpoint(checkpoint_manager.CheckpointState(dst, dst_opt))
      self.assertEqual(step, 1)
      self.assertTrue(
          jnp.array_equal(
              src_opt.opt_state.inner_states["trainable"]
              .inner_state[0]
              .mu["decoder"]["layers"]["layers"][0]["proj"]["kernel"][...],
              dst_opt.opt_state.inner_states["trainable"]
              .inner_state[0]
              .mu["decoder"]["layers"]["layers"][0]["proj"]["kernel"][...],
          )
      )

      # A masked moment from the old partition must not become None in a newly trainable slot.
      train_all = optax.multi_transform(
          {"trainable": optax.adamw(1e-2)}, lambda params: jax.tree.map(lambda _: "trainable", params)
      )
      unmasked = nnx.Optimizer(dst, train_all, wrt=nnx.Param)
      with self.assertRaisesRegex(checkpoint_manager.CheckpointRestoreError, "frozen_w.*missing"):
        mgr.restore_checkpoint(checkpoint_manager.CheckpointState(dst, unmasked))

      # Verify PRNG key sharding is restored against the original immutable target sharding, and
      # `pinned_host` optimizer leaves flip to `device` unless colocated Python is active.
      mock_cp = mock.MagicMock()
      saved_meta = mock.MagicMock()
      saved_meta.metadata = {"items": {"params": {"params": {}}, "opt_state": {"inner_states": {}}, "nnx_aux": {}}}
      saved_meta.custom_metadata = None
      mock_cp.checkpointables_metadata.return_value = saved_meta

      mesh = jax.sharding.Mesh(jax.devices()[:2], ("d",))
      replicated = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
      dst.rngs.default.key.set_value(jax.device_put(dst.rngs.default.key[...], replicated))
      raw_items = train_state_nnx.to_checkpoint_dict(train_state_nnx.TrainStateNNX(dst, dst_opt))
      single_dev = jax.sharding.SingleDeviceSharding(mesh.devices[-1])
      raw_items["nnx_aux"]["model"]["rngs"]["default"]["key"] = jax.device_put(
          raw_items["nnx_aux"]["model"]["rngs"]["default"]["key"], single_dev
      )
      mock_cp.load_checkpointables.return_value = {"items": raw_items}
      mgr.close()
      mgr._checkpoint_manager = mock_cp

      offloaded = jax.tree.map(
          lambda x: jax.device_put(x, x.sharding.with_memory_kind("pinned_host")) if isinstance(x, jax.Array) else x,
          nnx.state(dst_opt, nnx.optimizer.OptState),
      )
      for colocated, expected_kind in ((False, "device"), (True, "pinned_host")):
        nnx.update(dst_opt, offloaded)
        mgr._uses_colocated_python = colocated
        mgr.restore_checkpoint(checkpoint_manager.CheckpointState(dst, dst_opt), step=1)
        opt_target = mock_cp.load_checkpointables.call_args.args[1]["items"]["opt_state"]
        kinds = {
            leaf.sharding.memory_kind
            for leaf in jax.tree.leaves(opt_target)
            if isinstance(leaf, jax.ShapeDtypeStruct) and getattr(leaf.sharding, "memory_kind", None) is not None
        }
        self.assertEqual(kinds, {expected_kind})
        self.assertEqual(dst.rngs.default.key[...].sharding, replicated)

  def test_validation_for_multiprocessing_and_pathways_persistence(self):
    cfg = _make_config(checkpoint_storage_use_ocdbt=True, checkpoint_storage_use_zarr3=True)
    with self.assertRaisesRegex(ValueError, "active_processes must be non-empty"):
      checkpoint_manager.CheckpointManager(
          "/tmp/ckpt", cfg, multiprocessing_options=ocp.options.MultiprocessingOptions(active_processes=set())
      )
    with self.assertRaisesRegex(ValueError, "primary_host=1 must be in"):
      checkpoint_manager.CheckpointManager(
          "/tmp/ckpt",
          cfg,
          multiprocessing_options=ocp.options.MultiprocessingOptions(primary_host=1, active_processes={0}),
      )
    with mock.patch.dict(os.environ, {"ENABLE_PATHWAYS_PERSISTENCE": "1"}):
      with self.assertRaisesRegex(ValueError, "incompatible with OCDBT and Zarr3"):
        checkpoint_manager.CheckpointManager("gs://bucket/ckpt", cfg)
      no_ocdbt = _make_config(checkpoint_storage_use_ocdbt=False, checkpoint_storage_use_zarr3=False)
      with mock.patch.object(checkpoint_manager, "_is_on_fuse_mount", return_value=False):
        with self.assertRaisesRegex(ValueError, "gs:// URI or a path on a FUSE mount"):
          checkpoint_manager.CheckpointManager("/var/local/ckpt", no_ocdbt)

  def test_import_stays_free_of_tunix_vllm_and_m3(self):
    code = (
        "import sys; import maxtext.common.checkpoint_manager; "
        "bad = [m for m in sys.modules if m.startswith(('tunix', 'vllm', 'maxtext.m3'))]; "
        "assert not bad, bad"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    self.assertEqual(proc.returncode, 0, msg=proc.stderr or proc.stdout)


if __name__ == "__main__":
  absltest.main()
