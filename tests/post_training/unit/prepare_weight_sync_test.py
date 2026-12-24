# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Unit tests for MaxTextTrainingEngine.prepare_weight_sync single synchronizer logic."""

# pylint: disable=protected-access

import dataclasses
import gc
import os
import re
import sys
import time
import types
import weakref

os.environ.setdefault("XLA_FLAGS", "--xla_force_host_platform_device_count=8")
os.environ.setdefault("JAX_PLATFORMS", "cpu")

import contextlib
import unittest
from unittest import mock

# Ensure tunix C-extension / protobuf initializes before transformers/orbax
try:
  import tunix.rl.weight_sync.raiden_synchronizer  # pylint: disable=unused-import
except ImportError:
  pass

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from absl.testing import absltest
from flax import nnx
from maxtext import weights
from maxtext.configs import pyconfig
from maxtext.integration.vllm import weight_converter
from maxtext.training_engine import maxtext_engine
from maxtext.training_engine.maxtext_engine import MaxTextTrainingEngine
from tests.utils.test_helpers import get_test_config_path

pytestmark = [pytest.mark.post_training]


@contextlib.contextmanager
def _patch_raiden_synchronizer(side_effect=None):
  """Patches `tunix...RaidenSynchronizer` even when optional weight_sync isn't in runfiles."""
  mod_name = "tunix.rl.weight_sync.raiden_synchronizer"
  pkg_name = "tunix.rl.weight_sync"
  added = []
  try:
    if mod_name not in sys.modules:
      try:
        __import__(mod_name)
      except ImportError:
        import tunix.rl as rl_pkg  # pylint: disable=import-outside-toplevel

        if pkg_name not in sys.modules:
          ws_pkg = types.ModuleType(pkg_name)
          sys.modules[pkg_name] = ws_pkg
          rl_pkg.weight_sync = ws_pkg
          added.append(pkg_name)
        sync_mod = types.ModuleType(mod_name)
        sync_mod.RaidenSynchronizer = mock.MagicMock()
        sys.modules[mod_name] = sync_mod
        sys.modules[pkg_name].raiden_synchronizer = sync_mod
        added.append(mod_name)
    with mock.patch(f"{mod_name}.RaidenSynchronizer", side_effect=side_effect) as patched:
      yield patched
  finally:
    for name in reversed(added):
      sys.modules.pop(name, None)


class PrepareWeightSyncTest(unittest.TestCase):

  def setUp(self):
    super().setUp()
    # Create engine instance without running heavy __init__
    self.engine = MaxTextTrainingEngine.__new__(MaxTextTrainingEngine)
    self.engine._raiden_sync = None
    self.engine._raiden_patch_capacity_fn = None
    self.engine._last_staged_step = None
    self.engine._last_staged_delta_key = None
    self.engine._staged_metadata = None
    self.engine._rollout_mesh_shapes = None
    self.engine._rollout_replicate_max_bytes = 16 * 1024 * 1024
    self.engine._train_step = 0
    self.engine._profiler = None
    self.engine._throttler = mock.MagicMock()
    self.engine._checkpoint_manager = mock.MagicMock()
    self.engine._config = pyconfig.initialize(
        [None, get_test_config_path()],
        run_name="test_prepare_weight_sync",
        scan_layers=False,
        num_decoder_layers=2,
        param_scan_axis=1,
        inhomogeneous_layer_cycle_interval=1,
        weight_sync_debug=False,
        enable_checkpointing=False,
    )
    self.engine._use_weight_converter = True
    self.engine._weight_converter = mock.MagicMock()
    # `__new__` skips `__init__`, so every attribute `prepare_weight_sync` reads has to be
    # set here. None is the default a real engine carries until the rollout worker calls
    # `set_target_state`, and it selects target-free conversion.
    self.engine._target_state = None
    self.engine._params_pure = None
    self.engine._rollout_backend = "maxtext"
    self.engine._weight_sync_manifest_check = False
    self.engine._manifest_check_skipped_logged = False
    self.engine._get_trainable_params_state = mock.MagicMock(return_value={"layer": jnp.zeros((4, 4))})

  def _make_dummy_metadata(self, num_vars=2):
    meta = mock.MagicMock()
    meta.variables = [f"var_{i}" for i in range(num_vars)]
    meta.mesh_axes = (1, 1)
    return meta

  def test_single_synchronizer_creation_and_binding(self):
    mock_sync = mock.MagicMock()
    mock_sync.active = True
    mock_sync.release_buffers.return_value = 0
    mock_sync.work_unit_metadata_all.return_value = [self._make_dummy_metadata(num_vars=2)]
    mock_sync.checksums.return_value = {}

    converted = {"param_0": 0, "param_1": 1}
    self.engine._weight_converter.convert.return_value = converted

    with _patch_raiden_synchronizer(side_effect=lambda **kwargs: mock_sync) as mock_sync_cls:
      metadata = self.engine.prepare_weight_sync()
      mock_sync_cls.assert_called_once_with(
          job_name="trainer",
          worker_index=jax.process_index(),
          auto_h2d=False,
          parallelism=4,
      )

    self.assertEqual(len(metadata), 1)
    self.assertIs(self.engine._raiden_sync, mock_sync)
    # Async checkpoint persistence overlaps with the weight sync instead of being waited for.
    self.engine._checkpoint_manager.wait_until_finished.assert_not_called()

    self.engine._weight_converter.convert.assert_called_once()
    mock_sync.bind.assert_called_once_with(converted)
    mock_sync.d2h.assert_called_once()
    mock_sync.work_unit_metadata_all.assert_called_once()

  def test_rebind_reuses_single_sync_instance(self):
    mock_sync = mock.MagicMock()
    mock_sync.active = True
    mock_sync.release_buffers.return_value = 1
    mock_sync.work_unit_metadata_all.return_value = [self._make_dummy_metadata(num_vars=2)]
    mock_sync.checksums.return_value = {}

    with _patch_raiden_synchronizer(side_effect=lambda **kwargs: mock_sync) as mock_sync_cls:
      # Round 1
      self.engine._weight_converter.convert.return_value = {"p0": 0}
      self.engine.prepare_weight_sync()
      self.assertEqual(mock_sync_cls.call_count, 1)

      # Round 2 at step 1
      self.engine._train_step = 1
      self.engine._weight_converter.convert.return_value = {"p0": 0}
      self.engine.prepare_weight_sync()
      self.assertEqual(mock_sync_cls.call_count, 1)

    # Still only 1 synchronizer instance created, and round 2 released round 1's tree before converting.
    self.assertEqual(mock_sync.bind.call_count, 2)
    mock_sync.release_buffers.assert_called_once()

  def test_release_weight_sync_orders_metrics_before_purge(self):
    call_order = []
    mock_sync = mock.MagicMock()
    mock_sync.metrics.side_effect = lambda: (call_order.append("metrics"), {"bytes": 1024})[1]
    mock_sync.release_buffers.side_effect = lambda: (call_order.append("release_buffers"), 3)[1]
    self.engine._raiden_sync = mock_sync
    self.engine._last_staged_step = 1
    self.engine._staged_metadata = [{"metadata": "dummy"}]

    res = self.engine.release_weight_sync()

    self.assertTrue(res)
    self.assertIsNone(self.engine._last_staged_step)
    self.assertIsNone(self.engine._staged_metadata)
    self.assertEqual(call_order, ["metrics", "release_buffers"])

  def test_drain_before_convert_and_single_tree_peak_liveness(self):
    """At most one converted tree is alive: each round's tree is released before the next is converted."""

    class _Leaf:
      pass

    events = []
    live_refs = []
    live_trees_at_convert = []

    class _FakeSync:
      """The parts of `RaidenSynchronizer` the engine uses, holding the bound tree as it does."""

      def __init__(self, **kwargs):
        del kwargs
        self.arrays = []
        self.names = []
        self.active = False

      def bind(self, tree):
        self.names = list(tree)
        self.arrays = list(tree.values())

      def release_buffers(self) -> int:
        events.append("release_buffers")
        released = len(self.arrays)
        self.arrays = []
        self.names = []
        return released

      def metrics(self):
        events.append(f"metrics(n={len(self.arrays)})")
        return {"count": len(self.arrays)}

      def work_unit_metadata_all(self):
        return []

    def convert(*args, **kwargs):
      del args, kwargs
      gc.collect()
      alive_before = sum(1 for ref in live_refs if ref() is not None)
      leaf = _Leaf()
      live_refs.append(weakref.ref(leaf))
      live_trees_at_convert.append((alive_before, sum(1 for ref in live_refs if ref() is not None)))
      events.append("convert")
      return {"w": leaf}

    self.engine._weight_converter.convert.side_effect = convert

    with _patch_raiden_synchronizer(side_effect=_FakeSync):
      # A normal round: prepare, then release.
      self.engine.prepare_weight_sync()
      self.assertEqual(len(self.engine._raiden_sync.arrays), 1)
      self.engine.release_weight_sync()
      self.assertEqual(self.engine._raiden_sync.arrays, [])
      self.assertIsNone(live_refs[0]())

      # Two rounds without a release in between: the second still releases the first's tree before converting.
      self.engine._train_step = 1
      self.engine.prepare_weight_sync()
      self.engine._train_step = 2
      self.engine.prepare_weight_sync()

    self.assertEqual(live_trees_at_convert, [(0, 1), (0, 1), (0, 1)])
    self.engine._checkpoint_manager.wait_until_finished.assert_not_called()
    # The metrics are read while the tree is still bound, before it is released.
    self.assertEqual(events[:3], ["convert", "metrics(n=1)", "release_buffers"])

  def test_weight_sync_logs_sub_step_timings(self):
    mock_sync = mock.MagicMock()
    mock_sync.active = True
    mock_sync.release_buffers.return_value = 2
    mock_sync.work_unit_metadata_all.return_value = [self._make_dummy_metadata(num_vars=3)]
    self.engine._weight_converter.convert.return_value = {"p0": 0, "p1": 1}
    self.engine._train_step = 7

    with (
        _patch_raiden_synchronizer(side_effect=lambda **kwargs: mock_sync),
        self.assertLogs(level="INFO") as logs,
    ):
      self.engine.prepare_weight_sync()
      self.engine.prepare_weight_sync()  # Same step: reuses the staged weights.
      self.engine.release_weight_sync()
    timings = [record.getMessage() for record in logs.records if "TRAINER_WEIGHT_SYNC_TIMING" in record.getMessage()]

    self.assertEqual(len(timings), 3, "\n".join(timings))
    seconds = r"\d+\.\d{3}"
    self.assertRegex(
        timings[0],
        r"step=prepare_weight_sync train_step=7 transport=raiden"
        rf" throttler_wait_s={seconds} purge_buffers_s={seconds} convert_s={seconds}"
        rf" manifest_check_s={seconds} bind_s={seconds}"
        rf" d2h_s={seconds} checksum_s={seconds} metadata_s={seconds} total_s={seconds} work_units=1 variables=3$",
    )
    self.assertRegex(
        timings[1],
        rf"step=prepare_weight_sync train_step=7 transport=raiden reused=True total_s={seconds} work_units=1"
        r" variables=3$",
    )
    self.assertRegex(
        timings[2],
        rf"step=release_weight_sync train_step=7 purge_buffers_s={seconds} purged_leaves=2 total_s={seconds}$",
    )
    # The sub-steps are parts of the whole.
    parts = [float(v) for v in re.findall(r"_s=([\d.]+)", timings[0])]
    self.assertLessEqual(sum(parts[:-1]), parts[-1] + 1e-3 * len(parts))

  def test_weight_staging_is_annotated_in_profiles(self):
    mock_sync = mock.MagicMock()
    mock_sync.work_unit_metadata_all.return_value = []
    self.engine._weight_converter.convert.return_value = {"p0": 0}
    entered = []

    @contextlib.contextmanager
    def trace_annotation(name, **kwargs):
      del kwargs
      entered.append(name)
      self.engine._throttler.wait_for_all.assert_not_called()
      yield
      mock_sync.work_unit_metadata_all.assert_called_once()

    with (
        _patch_raiden_synchronizer(side_effect=lambda **kwargs: mock_sync),
        mock.patch.object(jax.profiler, "TraceAnnotation", side_effect=trace_annotation),
    ):
      self.engine.prepare_weight_sync()
      self.engine.prepare_weight_sync()  # Reused: no staging work to annotate.

    self.assertEqual(entered, ["prepare_weight_sync"])

  def test_release_weight_sync_without_syncs(self):
    self.engine._raiden_sync = None
    self.engine._last_staged_step = 1
    self.engine._staged_metadata = [{"metadata": "dummy"}]

    res = self.engine.release_weight_sync()

    self.assertTrue(res)
    self.assertIsNone(self.engine._last_staged_step)
    self.assertIsNone(self.engine._staged_metadata)

  def test_purge_raiden_buffers_deletes_staged_arrays_preserving_live(self):
    live_w = jnp.ones((4, 4), dtype=jnp.bfloat16)
    pure_w = jnp.ones((2, 2), dtype=jnp.bfloat16)
    staged_cast = jnp.full((4, 4), 2.0, dtype=jnp.bfloat16)
    staged_scale = jnp.ones((4, 1), dtype=jnp.float32)

    class _ArraySync:
      """Minimal RaidenSynchronizer stub holding staged arrays."""

      def __init__(self, arrays):
        self.arrays = list(arrays)

      def metrics(self):
        return {"count": len(self.arrays)}

      def release_buffers(self) -> int:
        released = len(self.arrays)
        self.arrays = []
        return released

    self.engine._params_pure = {"pure": pure_w}
    self.engine._get_trainable_params_state = mock.MagicMock(return_value={"live": nnx.Param(live_w)})
    self.engine._raiden_sync = _ArraySync([staged_cast, nnx.Param(staged_scale), live_w, pure_w])

    with mock.patch.object(gc, "collect") as mock_gc:
      res = self.engine.release_weight_sync()

    self.assertTrue(res)
    mock_gc.assert_not_called()
    self.assertTrue(staged_cast.is_deleted())
    self.assertTrue(staged_scale.is_deleted())
    self.assertFalse(live_w.is_deleted())
    self.assertFalse(pure_w.is_deleted())

  def test_close(self):
    mock_sync = mock.MagicMock()
    self.engine._raiden_sync = mock_sync
    self.engine._last_staged_step = 1
    self.engine._staged_metadata = [{"metadata": "dummy"}]
    self.engine.save_checkpoint = mock.MagicMock()
    self.engine._checkpoint_manager = mock.MagicMock()
    self.engine._throttler = mock.MagicMock()
    self.engine._metrics_recorder = mock.MagicMock()
    self.engine._metrics_logger = mock.MagicMock()

    self.engine.close()

    mock_sync.close.assert_called_once()
    self.assertIsNone(self.engine._raiden_sync)
    self.assertIsNone(self.engine._last_staged_step)
    self.assertIsNone(self.engine._staged_metadata)

  def test_rollout_weight_dtype_config_reaches_weight_converter(self):
    cfg = pyconfig.initialize(
        [None, get_test_config_path()],
        run_name="test_rollout_weight_dtype",
        scan_layers=True,
        num_decoder_layers=2,
        param_scan_axis=1,
        inhomogeneous_layer_cycle_interval=1,
        weight_dtype="float32",
        rollout_weight_dtype="bfloat16",
        enable_checkpointing=False,
    )
    self.assertEqual(cfg.weight_dtype, jnp.float32)
    self.assertEqual(cfg.rollout_weight_dtype, jnp.bfloat16)

    with (
        mock.patch.object(MaxTextTrainingEngine, "_build_model", return_value=mock.MagicMock()),
        mock.patch.object(MaxTextTrainingEngine, "_build_optimizer", return_value=mock.MagicMock()),
        mock.patch.object(
            maxtext_engine.train_utils,
            "create_training_optimizer",
            return_value=(mock.MagicMock(), mock.MagicMock()),
        ),
        mock.patch.object(maxtext_engine.checkpointing, "CheckpointManager"),
        mock.patch.object(maxtext_engine.metrics_module, "MetricsLogger"),
    ):
      engine = MaxTextTrainingEngine(
          training_config=cfg,
          mesh=mock.MagicMock(),
          wrap_with_tunix_adapter=False,
      )
    self.assertIsNotNone(engine._weight_converter)
    self.assertEqual(engine._weight_converter._direct._resolve_target_dtype(), jnp.bfloat16)
    self.assertFalse(engine._weight_sync_manifest_check)

  def test_checksums_gated_on_verify_weights_not_weight_sync_debug(self):
    mock_sync = mock.MagicMock()
    mock_sync.active = True
    mock_sync.release_buffers.return_value = 0
    mock_sync.work_unit_metadata_all.return_value = [self._make_dummy_metadata(num_vars=2)]
    mock_sync.checksums.return_value = {"p0": "abc"}
    self.engine._weight_converter.convert.return_value = {"p0": 0}

    with _patch_raiden_synchronizer(side_effect=lambda **kwargs: mock_sync):
      self.engine._config = pyconfig.initialize(
          [None, get_test_config_path()],
          run_name="test_verify_weights_off_debug_on",
          scan_layers=False,
          num_decoder_layers=2,
          param_scan_axis=1,
          inhomogeneous_layer_cycle_interval=1,
          weight_sync_debug=True,
          enable_checkpointing=False,
      )
      with mock.patch.dict(os.environ, {"VERIFY_WEIGHTS": "false"}):
        self.engine.prepare_weight_sync()
      mock_sync.checksums.assert_not_called()

      # Advance train_step so prepare_weight_sync() stages again instead of taking the same-step reuse fast path.
      self.engine._train_step = 1
      self.engine._config = pyconfig.initialize(
          [None, get_test_config_path()],
          run_name="test_verify_weights_on_debug_off",
          scan_layers=False,
          num_decoder_layers=2,
          param_scan_axis=1,
          inhomogeneous_layer_cycle_interval=1,
          weight_sync_debug=False,
          enable_checkpointing=False,
      )
      with mock.patch.dict(os.environ, {"VERIFY_WEIGHTS": "true"}):
        self.engine.prepare_weight_sync()
      mock_sync.checksums.assert_called_once()

  def _make_mock_sync(self):
    mock_sync = mock.MagicMock()
    mock_sync.active = True
    mock_sync.release_buffers.return_value = 0
    mock_sync.work_unit_metadata_all.return_value = [self._make_dummy_metadata(num_vars=2)]
    mock_sync.checksums.return_value = {}
    return mock_sync

  def test_manifest_check_flag_off_binds_despite_mismatch(self):
    mock_sync = self._make_mock_sync()
    converted = {"base": {"decoder": {"w": jnp.zeros((3, 5), jnp.bfloat16)}}}
    self.engine._weight_converter.convert.return_value = converted
    self.engine._target_state = {"model": {"decoder": {"w": jax.ShapeDtypeStruct((3, 5), np.float16)}}}
    self.engine._weight_sync_manifest_check = False

    with _patch_raiden_synchronizer(side_effect=lambda **kwargs: mock_sync):
      self.engine.prepare_weight_sync()

    mock_sync.bind.assert_called_once_with(converted)

  def test_manifest_check_flag_on_match_binds_for_maxtext_and_hf_backends(self):
    # MaxText backend: shared wrapper roots (`base` vs `model`) strip identically.
    mock_sync = self._make_mock_sync()
    converted_mt = {"base": {"decoder": {"w": jnp.zeros((3, 5), jnp.bfloat16)}}}
    self.engine._weight_converter.convert.return_value = converted_mt
    self.engine._target_state = {"model": {"decoder": {"w": jax.ShapeDtypeStruct((3, 5), jnp.bfloat16)}}}
    self.engine._rollout_backend = "maxtext"
    self.engine._weight_sync_manifest_check = True

    with (
        _patch_raiden_synchronizer(side_effect=lambda **kwargs: mock_sync),
        self.assertLogs(level="INFO") as logs,
    ):
      self.engine.prepare_weight_sync()

    mock_sync.bind.assert_called_once_with(converted_mt)
    timings = [r.getMessage() for r in logs.records if "TRAINER_WEIGHT_SYNC_TIMING" in r.getMessage()]
    self.assertEqual(len(timings), 1)
    self.assertRegex(timings[0], r"convert_s=\d+\.\d{3} manifest_check_s=\d+\.\d{3} bind_s=\d+\.\d{3}")

    # HF backend (`vllm_torchax`): keeps exact `model.` prefix (nested vs flat) and filters `cos_sin_cache`.
    self.engine._train_step = 1
    self.engine._rollout_backend = "vllm_torchax"
    converted_hf = {"model.layers.0.self_attn.q_proj.weight": jnp.zeros((3, 5), jnp.bfloat16)}
    self.engine._weight_converter.convert.return_value = converted_hf
    self.engine._target_state = {
        "model": {
            "layers": {
                0: {
                    "self_attn": {
                        "q_proj": {"weight": jax.ShapeDtypeStruct((3, 5), jnp.bfloat16)},
                        "rotary_emb": {"cos_sin_cache": jax.ShapeDtypeStruct((8, 4), jnp.float32)},
                    }
                }
            }
        }
    }

    with _patch_raiden_synchronizer(side_effect=lambda **kwargs: mock_sync):
      self.engine.prepare_weight_sync()

    self.assertEqual(mock_sync.bind.call_count, 2)

  def test_manifest_check_flag_on_mismatch_skips_bind_and_raises_plan_error(self):
    self.engine._weight_sync_manifest_check = True
    self.engine._rollout_backend = "maxtext"
    self.engine._target_state = {
        "model": {
            "decoder": {
                "w": jax.ShapeDtypeStruct((3, 5), np.float16),  # equal-item-size mismatch vs bfloat16
                "missing_w": jax.ShapeDtypeStruct((2,), jnp.bfloat16),
            }
        }
    }

    # Branch 1: legacy WeightConverter path.
    mock_sync = self._make_mock_sync()
    self.engine._use_weight_converter = True
    self.engine._weight_converter.convert.return_value = {"base": {"decoder": {"w": jnp.zeros((3, 5), jnp.bfloat16)}}}
    with _patch_raiden_synchronizer(side_effect=lambda **kwargs: mock_sync):
      with self.assertRaises(weights.PlanError) as ctx:
        self.engine.prepare_weight_sync()
    self.assertEqual(ctx.exception.kind, "weight_spec_mismatch")
    self.assertEqual(len(ctx.exception.problems), 2)
    self.assertTrue(ctx.exception.problems[0].startswith("missing: params-decoder-missing_w"))
    self.assertTrue(ctx.exception.problems[1].startswith("dtype mismatch: params-decoder-w"))
    self.assertEqual(mock_sync.bind.call_count, 0)

    # Branch 2: legacy direct bf16 + unscan path (`_use_weight_converter=False`).
    mock_sync_direct = self._make_mock_sync()
    self.engine._use_weight_converter = False
    self.engine._get_trainable_params_state = mock.MagicMock(
        return_value={"base": {"decoder": {"w": jnp.zeros((3, 5), jnp.float32)}}}
    )
    with _patch_raiden_synchronizer(side_effect=lambda **kwargs: mock_sync_direct):
      with self.assertRaises(weights.PlanError) as ctx_direct:
        self.engine.prepare_weight_sync()
    self.assertEqual(ctx_direct.exception.kind, "weight_spec_mismatch")
    self.assertEqual(len(ctx_direct.exception.problems), 2)
    self.assertTrue(ctx_direct.exception.problems[0].startswith("missing: params-decoder-missing_w"))
    self.assertTrue(ctx_direct.exception.problems[1].startswith("dtype mismatch: params-decoder-w"))
    self.assertEqual(mock_sync_direct.bind.call_count, 0)

  def test_set_target_metadata_stores_metadata_state(self):
    target_state = {"p0": jax.ShapeDtypeStruct((2,), jnp.bfloat16)}
    self.engine.set_target_metadata(types.SimpleNamespace(state=target_state))
    self.assertIs(self.engine._target_state, target_state)

    self.engine.set_target_metadata(types.SimpleNamespace(state=None))
    self.assertIsNone(self.engine._target_state)

  def test_manifest_check_flag_on_without_target_state_skips_and_logs_once(self):
    mock_sync = self._make_mock_sync()
    self.engine._weight_sync_manifest_check = True
    self.engine._target_state = None
    self.engine._weight_converter.convert.return_value = {"p0": jnp.zeros((2,), jnp.bfloat16)}

    with (
        _patch_raiden_synchronizer(side_effect=lambda **kwargs: mock_sync),
        self.assertLogs(level="INFO") as logs,
    ):
      self.engine.prepare_weight_sync()
      self.engine._train_step = 1
      self.engine.prepare_weight_sync()

    self.assertEqual(mock_sync.bind.call_count, 2)
    skip_warnings = [
        r.getMessage() for r in logs.records if "target_state is None" in r.getMessage() and r.levelname == "WARNING"
    ]
    self.assertEqual(len(skip_warnings), 1)
    timings = [r.getMessage() for r in logs.records if "TRAINER_WEIGHT_SYNC_TIMING" in r.getMessage()]
    self.assertEqual(len(timings), 2)
    self.assertIn("manifest_check_s=0.000", timings[0])
    self.assertIn("manifest_check_s=0.000", timings[1])

  def test_manifest_check_with_tunix_target_state_shape(self):
    """Exercises `_target_state` built the way Tunix `get_target_state` emits it."""

    class MoEBiasVar(nnx.Variable):
      """Local custom variable mirroring MaxText's MoE router bias."""

    class _GateWithBias(nnx.Module):
      """Router module carrying a non-Param MoEBiasVar."""

      def __init__(self):
        self.kernel = nnx.Param(jnp.zeros((3, 5), jnp.bfloat16))
        self.bias = MoEBiasVar(jnp.zeros((5,), jnp.float32))

    class _ParamOnlyModel(nnx.Module):
      """Model with trainable params plus non-weight cache and fixed_routing_key."""

      def __init__(self):
        self.embedding = nnx.Param(jnp.zeros((7, 3), jnp.bfloat16))
        self.cache = nnx.Cache(jnp.zeros((2, 3), jnp.bfloat16))
        self.fixed_routing_key = nnx.Variable(jnp.zeros((2,), jnp.uint32))

    class _MoEBiasModel(nnx.Module):
      """Model with both trainable params and an unregistered MoEBiasVar."""

      def __init__(self):
        self.embedding = nnx.Param(jnp.zeros((7, 3), jnp.bfloat16))
        self.gate = _GateWithBias()

    def _as_tunix_target(full_state):
      # Mirrors tunix/rl/rollout/raiden_weight_sync_mixin.py:get_target_state.
      return jax.tree.map(
          lambda x: nnx.Param(jax.ShapeDtypeStruct(shape=x.shape, dtype=x.dtype)),
          full_state,
          is_leaf=lambda x: isinstance(x, nnx.Variable),
      )

    self.engine._weight_sync_manifest_check = True
    self.engine._rollout_backend = "maxtext"
    self.engine._use_weight_converter = False

    # Param-only model: cache and fixed_routing_key are filtered by path even after Tunix rewraps as Param.
    param_model = _ParamOnlyModel()
    mock_sync = self._make_mock_sync()
    self.engine._target_state = _as_tunix_target(nnx.state(param_model))
    self.engine._get_trainable_params_state = mock.MagicMock(return_value=nnx.state(param_model, nnx.Param))
    with _patch_raiden_synchronizer(side_effect=lambda **kwargs: mock_sync):
      self.engine.prepare_weight_sync()
    self.assertEqual(mock_sync.bind.call_count, 1)

    # MoEBiasVar model: trainer's nnx.state(..., nnx.Param) omits gate.bias; check fails loudly instead of silently.
    self.engine._train_step = 1
    bias_model = _MoEBiasModel()
    self.engine._target_state = _as_tunix_target(nnx.state(bias_model))
    self.engine._get_trainable_params_state = mock.MagicMock(return_value=nnx.state(bias_model, nnx.Param))
    with _patch_raiden_synchronizer(side_effect=lambda **kwargs: mock_sync):
      with self.assertRaises(weights.PlanError) as ctx:
        self.engine.prepare_weight_sync()
    self.assertEqual(ctx.exception.kind, "weight_spec_mismatch")
    self.assertEqual(len(ctx.exception.problems), 1)
    self.assertTrue(ctx.exception.problems[0].startswith("missing: params-gate-bias"))
    self.assertEqual(mock_sync.bind.call_count, 1)

  def test_delta_off_by_default_omits_delta_kwargs_and_reuses_same_step(self):
    raw_meta = [self._make_dummy_metadata(num_vars=2)]
    mock_sync = self._make_mock_sync()
    mock_sync.work_unit_metadata_all.return_value = raw_meta
    self.engine._weight_converter.convert.return_value = {"p0": 0}

    req1 = types.SimpleNamespace(extra_config={"uuid": 1})
    req2 = types.SimpleNamespace(extra_config={"uuid": 2})

    with _patch_raiden_synchronizer(side_effect=lambda **kwargs: mock_sync) as mock_sync_cls:
      first = self.engine.prepare_weight_sync(sync_request=req1)
      second = self.engine.prepare_weight_sync(sync_request=req2)

    mock_sync_cls.assert_called_once_with(
        job_name="trainer",
        worker_index=jax.process_index(),
        auto_h2d=False,
        parallelism=4,
    )
    # Default-off omits sync_request from d2h() for compatibility with older Tunix/Raiden
    # and preserves same-step reuse across different uuids.
    mock_sync.d2h.assert_called_once_with()
    # Metadata lacking a `d2h_s` field is returned verbatim.
    self.assertIs(first, raw_meta)
    self.assertIs(second, raw_meta)

  def test_init_rejects_non_callable_raiden_patch_capacity_fn(self):
    bad_fn: object = "not-callable"
    with self.assertRaisesRegex(TypeError, "raiden_patch_capacity_fn must be callable or None"):
      MaxTextTrainingEngine(
          training_config=self.engine._config,
          raiden_patch_capacity_fn=bad_fn,  # pyrefly: ignore[bad-argument-type]
      )

  def test_delta_passthrough_retry_and_invalid_generation_handling(self):
    def _cap_fn(name, arr):
      del name, arr
      return 16

    self.engine._raiden_patch_capacity_fn = _cap_fn
    mock_sync = self._make_mock_sync()
    self.engine._weight_converter.convert.return_value = {"p0": 0}

    req1 = types.SimpleNamespace(extra_config={"uuid": 10, "delta_base_generation": None})
    req1_dup = types.SimpleNamespace(extra_config={"uuid": np.int64(10), "delta_base_generation": None})
    req1_diff_base = types.SimpleNamespace(extra_config={"uuid": 10, "delta_base_generation": 9})
    req2 = types.SimpleNamespace(extra_config={"uuid": 11, "delta_base_generation": 10})
    req_bool = types.SimpleNamespace(extra_config={"uuid": True, "delta_base_generation": None})
    req_zero = types.SimpleNamespace(extra_config={"uuid": 0, "delta_base_generation": None})
    req_overflow = types.SimpleNamespace(extra_config={"uuid": 1 << 64, "delta_base_generation": None})
    req_self = types.SimpleNamespace(extra_config={"uuid": 11, "delta_base_generation": 11})
    req_bad_base = types.SimpleNamespace(extra_config={"uuid": 11, "delta_base_generation": 0})

    with _patch_raiden_synchronizer(side_effect=lambda **kwargs: mock_sync) as mock_sync_cls:
      self.engine.prepare_weight_sync(sync_request=req1)
      mock_sync_cls.assert_called_once_with(
          job_name="trainer",
          worker_index=jax.process_index(),
          auto_h2d=False,
          parallelism=4,
          patch_capacity_fn=_cap_fn,
      )
      mock_sync.d2h.assert_called_once_with(req1)

      # Same step, uuid, and base generation reuses staged metadata.
      self.engine.prepare_weight_sync(sync_request=req1_dup)
      self.assertEqual(mock_sync.d2h.call_count, 1)

      # Different base generation or new uuid must re-run d2h.
      self.engine.prepare_weight_sync(sync_request=req1_diff_base)
      self.assertEqual(mock_sync.d2h.call_count, 2)
      self.assertEqual(mock_sync.d2h.call_args, mock.call(req1_diff_base))

      self.engine.prepare_weight_sync(sync_request=req2)
      self.assertEqual(mock_sync.d2h.call_count, 3)
      self.assertEqual(mock_sync.d2h.call_args, mock.call(req2))

      # Invalid generations (bool, 0, >= 2**64, self-diff, bad base) never hit the reuse shortcut.
      for bad_req in (req_bool, req_zero, req_overflow, req_self, req_bad_base, req_bad_base):
        prev_calls = mock_sync.d2h.call_count
        self.engine.prepare_weight_sync(sync_request=bad_req)
        self.assertEqual(mock_sync.d2h.call_count, prev_calls + 1)
        self.assertEqual(mock_sync.d2h.call_args, mock.call(bad_req))

      # A failed retry after purge clears staged keys so re-sending the prior uuid re-stages.
      self.engine.prepare_weight_sync(sync_request=req2)
      before_fail = mock_sync.d2h.call_count
      mock_sync.d2h.side_effect = RuntimeError("transient d2h failure")
      with self.assertRaisesRegex(RuntimeError, "transient d2h failure"):
        self.engine.prepare_weight_sync(sync_request=types.SimpleNamespace(extra_config={"uuid": 12}))
      self.assertIsNone(self.engine._last_staged_step)
      self.assertIsNone(self.engine._last_staged_delta_key)
      mock_sync.d2h.side_effect = None
      self.engine.prepare_weight_sync(sync_request=req2)
      self.assertEqual(mock_sync.d2h.call_count, before_fail + 2)

  def test_set_rollout_mesh_shapes_canonicalizes_validates_and_filters_delta_fn(self):
    raw_shapes = {
        "model.decoder.layers_0.full_attn.key.kernel": [1, 8, 1],
        "base.token_embedder.embedding.value": [2, 1],
    }
    self.engine.set_rollout_mesh_shapes(raw_shapes, replicate_max_bytes=16 * 1024 * 1024)
    self.engine._weight_converter.set_rollout_mesh_shapes.assert_called_once_with(
        raw_shapes, replicate_max_bytes=16 * 1024 * 1024
    )

    # Validation rejects bool/negative threshold, non-positive/bool dims, and canonical conflicts.
    with self.assertRaisesRegex(ValueError, "replicate_max_bytes"):
      self.engine.set_rollout_mesh_shapes(raw_shapes, replicate_max_bytes=-1)
    with self.assertRaisesRegex(ValueError, "replicate_max_bytes"):
      self.engine.set_rollout_mesh_shapes(raw_shapes, replicate_max_bytes=True)
    with self.assertRaisesRegex(ValueError, "Rollout mesh shape dim"):
      self.engine.set_rollout_mesh_shapes({"token_embedder.embedding": [0, 1]})
    with self.assertRaisesRegex(ValueError, "Rollout mesh shape dim"):
      self.engine.set_rollout_mesh_shapes({"token_embedder.embedding": [True, 1]})
    with self.assertRaisesRegex(ValueError, "Conflicting rollout mesh shapes"):
      self.engine.set_rollout_mesh_shapes({"model.a": [2, 1], "base.a": [1, 2]})

    # Wrapped patch_capacity_fn filters rollout-misaligned layers to dense (0) without tunix delta_manifest.
    def _cap_fn(name, arr):
      del name, arr
      return 16

    self.engine._raiden_patch_capacity_fn = _cap_fn
    mock_sync = self._make_mock_sync()
    self.engine._weight_converter.convert.return_value = {"p0": 0}
    req = types.SimpleNamespace(extra_config={"uuid": 1, "delta_base_generation": None})
    with _patch_raiden_synchronizer(side_effect=lambda **kwargs: mock_sync) as mock_sync_cls:
      self.engine.prepare_weight_sync(sync_request=req)

    wrapped = mock_sync_cls.call_args.kwargs["patch_capacity_fn"]
    mesh = jax.sharding.AbstractMesh((2, 2), ("fsdp", "expert"))
    # Aligned: trainer (4, 1) % rollout (2, 1) == 0 -> keeps capacity 16.
    aligned_arr = types.SimpleNamespace(
        shape=(8, 4),
        sharding=jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(("fsdp", "expert"), None)),
    )
    self.assertEqual(wrapped("token_embedder.embedding", aligned_arr), 16)
    # Misaligned (e.g. relaxed KV kernel): trainer (1, 4, 1) vs rollout (1, 8, 1) -> 0 (dense).
    misaligned_arr = types.SimpleNamespace(
        shape=(8, 8, 4),
        sharding=jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(None, ("fsdp", "expert"), None)),
    )
    self.assertEqual(wrapped("decoder.layers.0.full_attn.key.kernel", misaligned_arr), 0)
    # Unsharded array fails closed to dense (0); untracked key keeps capacity 16.
    self.assertEqual(wrapped("token_embedder.embedding", types.SimpleNamespace(shape=(8, 4))), 0)
    self.assertEqual(wrapped("decoder.untracked", aligned_arr), 16)

    # Once Raiden is bound, equivalent canonical keys remain idempotent without forwarding again.
    self.engine.set_rollout_mesh_shapes(
        {
            "decoder.layers.0.full_attn.key.kernel": (1, 8, 1),
            "token_embedder.embedding": (2, 1),
        },
        replicate_max_bytes=16 * 1024 * 1024,
    )
    self.assertEqual(self.engine._weight_converter.set_rollout_mesh_shapes.call_count, 1)

    # Changing mesh shapes or threshold after round 0 raises RuntimeError.
    with self.assertRaisesRegex(RuntimeError, "before the first prepare_weight_sync"):
      self.engine.set_rollout_mesh_shapes({"token_embedder.embedding": [1, 8]})
    with self.assertRaisesRegex(RuntimeError, "before the first prepare_weight_sync"):
      self.engine.set_rollout_mesh_shapes(raw_shapes, replicate_max_bytes=8 * 1024 * 1024)

  def test_torchax_rule_mode_rollout_alignment_keeps_moe_layers_in_delta(self):
    """Qwen3.8 512c trainer + rollout EP=32: torchax alignment keeps w13/w2 in delta_layers."""
    trainer_mesh = jax.sharding.AbstractMesh((32, 1, 2), ("fsdp", "tp", "expert"))
    init_sharding = jax.sharding.NamedSharding(trainer_mesh, jax.sharding.PartitionSpec("expert", "fsdp", None))
    rollout_mesh_shapes = {
        "layers.0.mlp.experts.w13_weight": [32, 1, 1],
        "layers.0.mlp.experts.w2_weight": [32, 1, 1],
    }
    rules = [
        weight_converter.Rule(["w13"], "model.layers.0.mlp.experts.w13_weight"),
        weight_converter.Rule(["w2"], "model.layers.0.mlp.experts.w2_weight"),
    ]
    src = {
        "w13": jax.ShapeDtypeStruct((512, 6144, 2048), jnp.uint8, sharding=init_sharding),
        "w2": jax.ShapeDtypeStruct((512, 1024, 6144), jnp.uint8, sharding=init_sharding),
    }

    normalized = weight_converter.normalize_rollout_mesh_shapes(rollout_mesh_shapes)
    guarded = maxtext_engine._filter_aligned_patch_capacity_fn(lambda name, arr: 16, normalized)

    # Without alignment: expert=2 (shard_extent=256) < EP=32 (ldim=16) -> filtered out (0).
    conv_off = weight_converter.WeightConverter(rules=rules, tp=1, rollout_backend="torchax")
    out_off = conv_off.convert(src, target_state=None)
    for name in ("w13_weight", "w2_weight"):
      self.assertEqual(
          guarded(f"model.layers.0.mlp.experts.{name}", out_off["model"]["layers"]["0"]["mlp"]["experts"][name]),
          0,
      )

    # With alignment: axis-0 resharded to 64 (shard_extent=8 divides 16) -> kept in delta_layers (16).
    conv_on = weight_converter.WeightConverter(rules=rules, tp=1, rollout_backend="torchax")
    conv_on.set_rollout_mesh_shapes(rollout_mesh_shapes)
    out_on = conv_on.convert(src, target_state=None)
    for name in ("w13_weight", "w2_weight"):
      arr = out_on["model"]["layers"]["0"]["mlp"]["experts"][name]
      self.assertEqual(guarded(f"model.layers.0.mlp.experts.{name}", arr), 16)

  def test_prepare_weight_sync_attaches_d2h_s_and_excludes_convert_s(self):
    @dataclasses.dataclass(frozen=True)
    class _FakeWorkUnitMetadata:
      variables: tuple[str, ...] = ("v0",)
      mesh_axes: tuple[str, ...] = ("fsdp",)
      d2h_s: float | None = None

    @dataclasses.dataclass(frozen=True)
    class _NonInitD2hMetadata:
      variables: tuple[str, ...] = ("v0",)
      mesh_axes: tuple[str, ...] = ("fsdp",)
      d2h_s: float | None = dataclasses.field(default=None, init=False)

    now = [100.0]

    def _fake_monotonic():
      return now[0]

    mock_sync = self._make_mock_sync()
    mock_sync.work_unit_metadata_all.return_value = [_FakeWorkUnitMetadata(), _NonInitD2hMetadata()]

    def _slow_convert(*args, **kwargs):
      del args, kwargs
      now[0] += 0.50
      return {"p0": 0}

    def _fast_d2h(*args, **kwargs):
      del args, kwargs
      now[0] += 0.025

    self.engine._weight_converter.convert.side_effect = _slow_convert
    mock_sync.d2h.side_effect = _fast_d2h

    with (
        mock.patch.object(time, "monotonic", side_effect=_fake_monotonic),
        _patch_raiden_synchronizer(side_effect=lambda **kwargs: mock_sync),
    ):
      first_meta = self.engine.prepare_weight_sync()
      reused_meta = self.engine.prepare_weight_sync()

    self.assertEqual(len(first_meta), 2)
    self.assertAlmostEqual(first_meta[0].d2h_s, 0.025, places=9)
    self.assertIsNone(first_meta[1].d2h_s)
    # Reused staging skips D2H and reports d2h_s=0.0 without mutating the first return value.
    self.assertEqual(reused_meta[0].d2h_s, 0.0)
    self.assertAlmostEqual(first_meta[0].d2h_s, 0.025, places=9)

  def _use_vllm_torch_backend(self, decoder_block):
    """Switches the engine to rollout_backend=vllm_torch, overriding the config's decoder_block."""

    class _ConfigWithDecoderBlock:

      def __init__(self, base):
        self._base = base
        self.decoder_block = types.SimpleNamespace(value=decoder_block)

      def __getattr__(self, name):
        return getattr(self._base, name)

    self.engine._config = _ConfigWithDecoderBlock(self.engine._config)
    self.engine._rollout_backend = "vllm_torch"
    self.engine._use_weight_converter = False
    self.engine._vllm_torch_layout = None
    self.engine._vllm_torch_sampler_tp = 4
    self.engine._mesh = mock.MagicMock()

  def test_vllm_torch_backend_builds_layout_once_and_binds_its_output(self):
    self._use_vllm_torch_backend("qwen3_5")
    mock_sync = self._make_mock_sync()
    converted = {"model": {"norm": {"weight": jnp.zeros((4,), jnp.bfloat16)}}}
    with (
        mock.patch("maxtext.integration.vllm.vllm_torch_layout.Qwen35VllmTorchLayout") as layout_cls,
        _patch_raiden_synchronizer(side_effect=lambda **kwargs: mock_sync),
    ):
      layout_cls.return_value.convert.return_value = converted
      self.engine.prepare_weight_sync()
      self.engine._train_step = 1
      self.engine.prepare_weight_sync()

    layout_cls.assert_called_once_with(self.engine._config, self.engine._mesh, 4)
    self.assertEqual(layout_cls.return_value.convert.call_count, 2)
    mock_sync.bind.assert_called_with(converted)
    self.engine._weight_converter.convert.assert_not_called()

  def test_vllm_torch_backend_rejects_non_qwen3_5(self):
    self._use_vllm_torch_backend("llama2")
    with (
        mock.patch("maxtext.integration.vllm.vllm_torch_layout.Qwen35VllmTorchLayout") as layout_cls,
        _patch_raiden_synchronizer(side_effect=lambda **kwargs: self._make_mock_sync()),
        self.assertRaisesRegex(NotImplementedError, "only implemented for decoder_block=qwen3_5"),
    ):
      self.engine.prepare_weight_sync()
    layout_cls.assert_not_called()

  def test_vllm_torch_backend_init_skips_weight_converter(self):
    cfg = pyconfig.initialize(
        [None, get_test_config_path()],
        run_name="test_vllm_torch_init",
        scan_layers=True,
        num_decoder_layers=2,
        param_scan_axis=1,
        inhomogeneous_layer_cycle_interval=1,
        rollout_backend="vllm_torch",
        enable_checkpointing=False,
    )
    with (
        mock.patch.object(MaxTextTrainingEngine, "_build_model", return_value=mock.MagicMock()),
        mock.patch.object(MaxTextTrainingEngine, "_build_optimizer", return_value=mock.MagicMock()),
        mock.patch.object(
            maxtext_engine.train_utils,
            "create_training_optimizer",
            return_value=(mock.MagicMock(), mock.MagicMock()),
        ),
        mock.patch.object(maxtext_engine.checkpointing, "CheckpointManager"),
        mock.patch.object(maxtext_engine.metrics_module, "MetricsLogger"),
    ):
      engine = MaxTextTrainingEngine(training_config=cfg, mesh=mock.MagicMock(), wrap_with_tunix_adapter=False)
    self.assertFalse(engine._use_weight_converter)
    self.assertIsNone(engine._vllm_torch_layout)
    self.assertGreaterEqual(engine._vllm_torch_sampler_tp, 1)


if __name__ == "__main__":
  absltest.main()
