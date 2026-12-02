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

"""CPU unit tests for FrozenTopK step caching/multihost/routing, fplc decoupling, and pinned batch."""

from __future__ import annotations

import contextlib
import gc
import hashlib
import json
import math
import os
import pathlib
import pickle
import socket
import subprocess
import sys
import tempfile
import types
import unittest
import weakref
from pathlib import Path
from unittest import mock

import jax
from jax.experimental import multihost_utils
import jax.numpy as jnp
import jsonlines
import numpy as np
import pytest
import transformers
from flax import nnx

from maxtext.common.common_types import MODEL_MODE_TRAIN
from maxtext.configs import pyconfig
from maxtext.input_pipeline import synthetic_data_processing
from maxtext.layers import attention_deepseek41
from maxtext.layers import attentions
from maxtext.layers import linears
from maxtext.layers import moe
from maxtext.models import deepseek41
from maxtext.utils import maxtext_utils
from maxtext.utils import model_creation_utils
from maxtext.utils.globals import MAXTEXT_CONFIGS_DIR
from tests.utils import deepseek_v41_frozen_topk
from tests.utils import deepseek_v41_mm_testing as mm_testing
from tests.utils import deepseek_v41_pinned_batch
from tests.utils import forward_pass_logit_checker
from tests.utils.deepseek_v41 import logit_runner
from tests.utils.deepseek_v41 import masked_prefill_runner

try:
  import torch as _torch_probe  # pylint: disable=g-import-not-at-top
  from tests.utils.deepseek_v41.reference import multimodal  # pylint: disable=g-import-not-at-top

  HAS_TORCH = _torch_probe is not None
except (ImportError, ModuleNotFoundError):
  multimodal = None  # type: ignore[assignment]
  HAS_TORCH = False

pytestmark = pytest.mark.cpu_only

_REPO_ROOT = Path(__file__).resolve().parents[2]
REPO_ROOT = _REPO_ROOT
_BASE_CONFIG_YML = str(Path(MAXTEXT_CONFIGS_DIR) / "base.yml")
_FP32_GATE_ATOL = 1.0e-6
_BF16_GATE_TRUNCATION_MIN_DIFF = 1.0e-4


def _make_dummy_decoder_and_config(*, scan_layers: bool) -> tuple[types.SimpleNamespace, types.SimpleNamespace]:
  """Builds a lightweight 2-layer decoder stub and config supporting both `scan_layers=True` and `scan_layers=False`."""
  cfg = types.SimpleNamespace(
      num_decoder_layers=2,
      num_experts_per_tok=2,
      num_experts=8,
      indexer_topk=3,
      compress_ratios=[1, 1],
      ds41_kv_source_layers=[0, 1],
      ds41_index_source_layers=[0, 1],
      ds41_candidate_source_layer=-1,
      ds41_engram_layers=[],
      scan_layers=bool(scan_layers),
  )
  decoder = types.SimpleNamespace()
  if scan_layers:
    sub_layer = types.SimpleNamespace(
        mlp=types.SimpleNamespace(MoeBlock_0=types.SimpleNamespace()),
        self_attention=types.SimpleNamespace(indexer=types.SimpleNamespace()),
    )
    decoder.segments_0 = types.SimpleNamespace(layers_0=sub_layer)
  else:
    for layer_idx in range(2):
      sub_layer = types.SimpleNamespace(
          mlp=types.SimpleNamespace(MoeBlock_0=types.SimpleNamespace()),
          self_attention=types.SimpleNamespace(indexer=types.SimpleNamespace()),
      )
      setattr(decoder, f"layers_{layer_idx}", sub_layer)
  model = types.SimpleNamespace(decoder=decoder, mesh=None)
  return model, cfg


def _run_two_process_worker(port: int, rank: int) -> None:
  """Executes the 2-process CPU `jax.distributed.initialize` RED -> GREEN check on `rank`."""
  jax.distributed.initialize(f"127.0.0.1:{port}", num_processes=2, process_id=rank)
  assert jax.process_count() == 2, f"Expected 2 JAX processes, got {jax.process_count()}"
  assert jax.local_device_count() == 2, f"Expected 2 local CPU devices, got {jax.local_device_count()}"

  mesh = jax.sharding.Mesh(jax.devices(), ("data",))
  replicated_sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())

  batch_size = 4
  local_batch = 2
  padded_seq_len = 6
  top_k = 2
  index_topk = 3

  # Expected full arrays across all 4 devices (2 processes x 2 local devices).
  full_unscanned_moe_l0 = np.arange(batch_size * padded_seq_len * top_k, dtype=np.int32).reshape(
      batch_size, padded_seq_len, top_k
  )
  full_unscanned_moe_l1 = full_unscanned_moe_l0 + 100
  full_unscanned_idx_l0 = np.arange(batch_size * padded_seq_len * index_topk, dtype=np.int32).reshape(
      batch_size, padded_seq_len, index_topk
  )
  full_unscanned_idx_l1 = full_unscanned_idx_l0 + 200

  b_slice = slice(rank * local_batch, (rank + 1) * local_batch)

  sharded_moe_l0 = multihost_utils.host_local_array_to_global_array(
      full_unscanned_moe_l0[b_slice], mesh, jax.sharding.PartitionSpec("data", None, None)
  )
  sharded_moe_l1 = multihost_utils.host_local_array_to_global_array(
      full_unscanned_moe_l1[b_slice], mesh, jax.sharding.PartitionSpec("data", None, None)
  )
  sharded_idx_l0 = multihost_utils.host_local_array_to_global_array(
      full_unscanned_idx_l0[b_slice], mesh, jax.sharding.PartitionSpec("data", None, None)
  )
  sharded_idx_l1 = multihost_utils.host_local_array_to_global_array(
      full_unscanned_idx_l1[b_slice], mesh, jax.sharding.PartitionSpec("data", None, None)
  )
  assert not sharded_moe_l0.is_fully_addressable
  assert not sharded_idx_l0.is_fully_addressable

  # 1. Prove RED: direct np.asarray(var[...], dtype=np.int32) raises RuntimeError on non-addressable jax.Array.
  red_var = nnx.Variable(sharded_moe_l0)
  raised_red = False
  try:
    _ = np.asarray(red_var[...], dtype=np.int32)
  except RuntimeError as exc:
    assert "spans non-addressable" in str(exc), f"Unexpected RuntimeError message: {exc}"
    raised_red = True
  assert raised_red, "Expected direct np.asarray(red_var[...]) to raise RuntimeError on non-addressable jax.Array"

  # 2. Prove GREEN on _safe_gather_and_numpy directly.
  gathered_direct = deepseek_v41_frozen_topk._safe_gather_and_numpy(red_var, dtype=np.int32)  # pylint: disable=protected-access
  np.testing.assert_array_equal(gathered_direct, full_unscanned_moe_l0)

  # 3. Prove GREEN on natural_routing_trace_context (scan_layers=False).
  model_unscanned, cfg_unscanned = _make_dummy_decoder_and_config(scan_layers=False)
  model_unscanned.mesh = mesh
  with deepseek_v41_frozen_topk.natural_routing_trace_context(
      model_unscanned,
      cfg_unscanned,
      sample_name="M1_unscanned",
      batch_size=batch_size,
      padded_seq_len=padded_seq_len,
      mesh=mesh,
  ) as (extract_unscanned, moe_ids_unscanned, idx_ids_unscanned):
    assert moe_ids_unscanned == [0, 1]
    assert idx_ids_unscanned == [0, 1]
    moe0_var = getattr(model_unscanned.decoder.layers_0.mlp.MoeBlock_0, "_captured_topk_indices")
    idx0_var = getattr(model_unscanned.decoder.layers_0.self_attention.indexer, "_captured_indexer_topk")
    assert moe0_var[...].sharding == replicated_sharding
    assert idx0_var[...].sharding == replicated_sharding

    # Overwrite with sharded non-addressable arrays as produced by JIT trace step.
    getattr(model_unscanned.decoder.layers_0.mlp.MoeBlock_0, "_captured_topk_indices").set_value(sharded_moe_l0)
    getattr(model_unscanned.decoder.layers_1.mlp.MoeBlock_0, "_captured_topk_indices").set_value(sharded_moe_l1)
    getattr(model_unscanned.decoder.layers_0.self_attention.indexer, "_captured_indexer_topk").set_value(sharded_idx_l0)
    getattr(model_unscanned.decoder.layers_1.self_attention.indexer, "_captured_indexer_topk").set_value(sharded_idx_l1)

    moe_out_unscanned, idx_out_unscanned = extract_unscanned()
    np.testing.assert_array_equal(moe_out_unscanned[0], full_unscanned_moe_l0)
    np.testing.assert_array_equal(moe_out_unscanned[1], full_unscanned_moe_l1)
    np.testing.assert_array_equal(idx_out_unscanned[0], full_unscanned_idx_l0)
    np.testing.assert_array_equal(idx_out_unscanned[1], full_unscanned_idx_l1)

  # 4. Prove GREEN on natural_routing_trace_context (scan_layers=True).
  full_scanned_moe = np.stack([full_unscanned_moe_l0, full_unscanned_moe_l1], axis=0)
  full_scanned_idx = np.stack([full_unscanned_idx_l0, full_unscanned_idx_l1], axis=0)
  sharded_scanned_moe = multihost_utils.host_local_array_to_global_array(
      full_scanned_moe[:, b_slice, :, :], mesh, jax.sharding.PartitionSpec(None, "data", None, None)
  )
  sharded_scanned_idx = multihost_utils.host_local_array_to_global_array(
      full_scanned_idx[:, b_slice, :, :], mesh, jax.sharding.PartitionSpec(None, "data", None, None)
  )
  assert not sharded_scanned_moe.is_fully_addressable
  assert not sharded_scanned_idx.is_fully_addressable

  model_scanned, cfg_scanned = _make_dummy_decoder_and_config(scan_layers=True)
  model_scanned.mesh = mesh
  with deepseek_v41_frozen_topk.natural_routing_trace_context(
      model_scanned,
      cfg_scanned,
      sample_name="M1_scanned",
      batch_size=batch_size,
      padded_seq_len=padded_seq_len,
      mesh=mesh,
  ) as (extract_scanned, moe_ids_scanned, idx_ids_scanned):
    assert moe_ids_scanned == [0, 1]
    assert idx_ids_scanned == [0, 1]
    scanned_moe_block = model_scanned.decoder.segments_0.layers_0.mlp.MoeBlock_0
    scanned_idx_mod = model_scanned.decoder.segments_0.layers_0.self_attention.indexer
    assert getattr(scanned_moe_block, "_captured_topk_indices")[...].sharding == replicated_sharding
    assert getattr(scanned_idx_mod, "_captured_indexer_topk")[...].sharding == replicated_sharding

    getattr(scanned_moe_block, "_captured_topk_indices").set_value(sharded_scanned_moe)
    getattr(scanned_idx_mod, "_captured_indexer_topk").set_value(sharded_scanned_idx)

    moe_out_scanned, idx_out_scanned = extract_scanned()
    np.testing.assert_array_equal(moe_out_scanned, full_scanned_moe)
    np.testing.assert_array_equal(idx_out_scanned[0], full_unscanned_idx_l0)
    np.testing.assert_array_equal(idx_out_scanned[1], full_unscanned_idx_l1)

  # 5. Verify frozen_topk_routing_context places _frozen_topk_indices and _frozen_indexer_topk on replicated sharding.
  raw_experts = np.zeros((2, 4, top_k), dtype=np.int32)
  raw_experts[:, :, 0] = 1
  raw_experts[:, :, 1] = 3
  raw_indexer_topk = np.zeros((2, 4, index_topk), dtype=np.int32)
  raw_indexer_topk[:, :, 0] = 4
  raw_indexer_topk[:, :, 1] = 5
  raw_indexer_topk[:, :, 2] = 6
  raw_indexer_layer_ids = np.array([0, 1], dtype=np.int32)

  for scan_flag, model_obj, cfg_obj in (
      (False, model_unscanned, cfg_unscanned),
      (True, model_scanned, cfg_scanned),
  ):
    with deepseek_v41_frozen_topk.frozen_topk_routing_context(
        model_obj,
        cfg_obj,
        raw_experts,
        sample_name=f"M1_frozen_{scan_flag}",
        seq_len=4,
        batch_size=batch_size,
        padded_seq_len=padded_seq_len,
        raw_indexer_topk=raw_indexer_topk,
        raw_indexer_layer_ids=raw_indexer_layer_ids,
        mesh=mesh,
    ) as num_patched:
      assert num_patched == 2
      if scan_flag:
        m_var = getattr(model_obj.decoder.segments_0.layers_0.mlp.MoeBlock_0, "_frozen_topk_indices")
        i_var = getattr(model_obj.decoder.segments_0.layers_0.self_attention.indexer, "_frozen_indexer_topk")
      else:
        m_var = getattr(model_obj.decoder.layers_0.mlp.MoeBlock_0, "_frozen_topk_indices")
        i_var = getattr(model_obj.decoder.layers_0.self_attention.indexer, "_frozen_indexer_topk")
      assert m_var[...].sharding == replicated_sharding
      assert i_var[...].sharding == replicated_sharding

  print(f"WORKER_RANK_{rank}_PASSED", flush=True)


class DeepSeekV41FrozenTopkAndRoutingTest(unittest.TestCase):
  """Unit tests for FrozenTopK caches, multihost extraction, offset normalization, and routing precision."""

  def setUp(self):
    super().setUp()
    deepseek_v41_frozen_topk.clear_frozen_topk_step_caches()

  def tearDown(self):
    deepseek_v41_frozen_topk.clear_frozen_topk_step_caches()
    super().tearDown()

  def test_two_process_cpu_non_addressable_extract_captured_red_to_green(self):
    """Spawns 2 OS processes with `jax.distributed.initialize` to prove RED -> GREEN on non-addressable arrays."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
      sock.bind(("127.0.0.1", 0))
      port = sock.getsockname()[1]

    env = os.environ.copy()
    existing_xla_flags = env.get("XLA_FLAGS", "")
    cleaned_flags = [
        tok for tok in existing_xla_flags.split() if not tok.startswith("--xla_force_host_platform_device_count")
    ]
    cleaned_flags.append("--xla_force_host_platform_device_count=2")
    env["XLA_FLAGS"] = " ".join(cleaned_flags)
    env["JAX_PLATFORMS"] = "cpu"
    repo_root = str(Path(__file__).resolve().parents[2])
    src_dir = str(Path(__file__).resolve().parents[2] / "src")
    existing_pythonpath = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = (
        f"{repo_root}:{src_dir}:{existing_pythonpath}" if existing_pythonpath else f"{repo_root}:{src_dir}"
    )

    cmd0 = [sys.executable, __file__, "--worker_port", str(port), "--worker_rank", "0"]
    cmd1 = [sys.executable, __file__, "--worker_port", str(port), "--worker_rank", "1"]

    with (
        subprocess.Popen(cmd0, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) as proc0,
        subprocess.Popen(cmd1, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) as proc1,
    ):
      out0, _ = proc0.communicate(timeout=90)
      out1, _ = proc1.communicate(timeout=90)
      rc0 = proc0.returncode
      rc1 = proc1.returncode

    self.assertEqual(rc0, 0, msg=f"Rank 0 failed (rc={rc0}):\n{out0}")
    self.assertEqual(rc1, 0, msg=f"Rank 1 failed (rc={rc1}):\n{out1}")
    self.assertIn("WORKER_RANK_0_PASSED", out0)
    self.assertIn("WORKER_RANK_1_PASSED", out1)

  def test_safe_gather_and_numpy_triggers_process_allgather_when_not_fully_addressable(self):
    """Unit test and negative control for `_safe_gather_and_numpy` with a mocked non-addressable `jax.Array`."""
    expected = np.array([[[1, 2], [3, 4]]], dtype=np.int32)

    class _FakeNonAddressableJaxArray(jax.Array):
      pass

    fake_arr = mock.MagicMock(spec=_FakeNonAddressableJaxArray)
    fake_arr.is_fully_addressable = False
    fake_var = types.SimpleNamespace(value=fake_arr)

    with mock.patch.object(
        deepseek_v41_frozen_topk.multihost_utils,
        "process_allgather",
        return_value=expected,
    ) as mock_allgather:
      got = deepseek_v41_frozen_topk._safe_gather_and_numpy(fake_var, dtype=np.int32)  # pylint: disable=protected-access
      mock_allgather.assert_called_once_with(fake_arr, tiled=True)
      np.testing.assert_array_equal(got, expected)

    # Addressable JAX array must NOT invoke process_allgather.
    addressable_var = nnx.Variable(jnp.asarray(expected, dtype=jnp.int32))
    with mock.patch.object(
        deepseek_v41_frozen_topk.multihost_utils,
        "process_allgather",
    ) as mock_allgather_addr:
      got_addr = deepseek_v41_frozen_topk._safe_gather_and_numpy(addressable_var, dtype=np.int32)  # pylint: disable=protected-access
      mock_allgather_addr.assert_not_called()
      np.testing.assert_array_equal(got_addr, expected)

  def test_ref_indexer_topk_coordinate_offset_normalization_red_to_green(self) -> None:
    """Proves RED without seq_len offset normalization and GREEN with normalization across FrozenTopK and agreement."""
    seq_len = 8
    padded_seq_len = 8
    batch_size = 2
    num_compressed = 4
    index_topk = 3
    layer_ids = np.array([0, 1], dtype=np.int32)

    # 0-based TPU compressed KV indices in [0, num_compressed), with -1 where compress_lens < index_topk.
    tpu_idx_1b = np.array(
        [
            [0, -1, -1],
            [0, -1, -1],
            [0, 1, -1],
            [0, 1, -1],
            [0, 1, 2],
            [0, 1, 2],
            [0, 1, 2],
            [0, 2, 3],
        ],
        dtype=np.int32,
    )
    tpu_idx_l0 = np.broadcast_to(tpu_idx_1b[None, :, :], (batch_size, padded_seq_len, index_topk)).copy()
    tpu_idx_l1 = np.broadcast_to(tpu_idx_1b[None, :, :], (batch_size, padded_seq_len, index_topk)).copy()
    tpu_indexer_map = {0: tpu_idx_l0, 1: tpu_idx_l1}

    # PyTorch reference stores valid compressed KV indices with +seq_len offset in [seq_len, seq_len + num_compressed).
    ref_idx_offset_1b = np.where(tpu_idx_1b >= 0, tpu_idx_1b + seq_len, -1).astype(np.int32)
    ref_indexer_topk_offset = np.stack([ref_idx_offset_1b, ref_idx_offset_1b], axis=0)
    self.assertTrue(bool(np.all(ref_indexer_topk_offset[ref_indexer_topk_offset >= 0] >= seq_len)))

    ref_moe = np.zeros((2, seq_len, 2), dtype=np.uint16)
    ref_moe[:, :, 0] = 1
    ref_moe[:, :, 1] = 3
    tpu_moe = np.broadcast_to(ref_moe[:, None, :, :].astype(np.int32), (2, batch_size, padded_seq_len, 2)).copy()
    ref_gate_margins = np.full((2, seq_len), 20.0 * 1.0e-6, dtype=np.float32)
    ref_gate_ulp = np.full((2, seq_len), 1.0e-6, dtype=np.float32)
    ref_idx_margins = np.full((2, seq_len), np.nan, dtype=np.float32)
    ref_idx_margins[:, 6:] = 20.0 * 1.0e-6
    ref_idx_ulp = np.full((2, seq_len), np.nan, dtype=np.float32)
    ref_idx_ulp[:, 6:] = 1.0e-6

    model_stub, cfg_stub = _make_dummy_decoder_and_config(scan_layers=False)
    idx_mod = model_stub.decoder.layers_0.self_attention.indexer
    idx_mod.index_topk = index_topk
    idx_mod.compress_ratio = 2

    dummy_x = jnp.zeros((batch_size, padded_seq_len, 4), dtype=jnp.float32)
    dummy_qr = jnp.zeros((batch_size, padded_seq_len, 4), dtype=jnp.float32)
    dummy_pos = jnp.broadcast_to(jnp.arange(padded_seq_len, dtype=jnp.int32)[None, :], (batch_size, padded_seq_len))
    dummy_shared = {"index_k": jnp.zeros((batch_size, num_compressed, 4), dtype=jnp.float32)}

    def _fake_scores_and_reachability(self_idx, x, qr, positions, shared, *, decoder_segment_ids=None):
      del self_idx, x, qr, shared, decoder_segment_ids
      compress_lens = (positions // 2) + 1
      reachable = jnp.arange(num_compressed)[None, None, :] < compress_lens[..., None]
      scores = jnp.where(
          reachable,
          jnp.arange(num_compressed, dtype=jnp.float32)[None, None, :],
          -jnp.inf,
      )
      return scores, reachable, compress_lens, num_compressed, {}

    # 1. Prove RED: without coordinate-offset normalization, _frozen_indexer_call produces an all-False mask
    #    and check_router_agreement fails with unpruned_reachable_mismatch ({8} vs {0}).
    with (
        mock.patch.object(
            deepseek_v41_frozen_topk,
            "_normalize_ref_indexer_topk_slice",
            side_effect=lambda arr, s, **kw: np.asarray(arr, dtype=np.int32),
        ),
        mock.patch.object(
            deepseek_v41_frozen_topk,
            "_compute_indexer_scores_and_reachability",
            side_effect=_fake_scores_and_reachability,
        ),
    ):
      with deepseek_v41_frozen_topk.frozen_topk_routing_context(
          model_stub,
          cfg_stub,
          ref_moe,
          sample_name="L1_red",
          seq_len=seq_len,
          batch_size=batch_size,
          padded_seq_len=padded_seq_len,
          raw_indexer_topk=ref_indexer_topk_offset,
          raw_indexer_layer_ids=layer_ids,
      ):
        mask_red, _ = attention_deepseek41.DeepSeek41Indexer.__call__(  # pylint: disable=unnecessary-dunder-call
            idx_mod, dummy_x, dummy_qr, dummy_pos, dummy_shared, decoder_segment_ids=None
        )
        self.assertEqual(int(jnp.sum(mask_red)), 0)

      ra_red = deepseek_v41_frozen_topk.check_router_agreement(
          sample_name="L1_red",
          seq_len=seq_len,
          token_types=np.full((seq_len,), -1, dtype=np.int32),
          tpu_moe_topk=tpu_moe,
          ref_topk_experts=ref_moe,
          ref_gate_margins=ref_gate_margins,
          ref_gate_boundary_ulp=ref_gate_ulp,
          tpu_indexer_topk=tpu_indexer_map,
          ref_indexer_layer_ids=layer_ids,
          ref_indexer_topk=ref_indexer_topk_offset,
          ref_indexer_margins=ref_idx_margins,
          ref_indexer_boundary_ulp=ref_idx_ulp,
          raise_on_failure=False,
      )
      self.assertFalse(ra_red["passed"])
      self.assertGreater(ra_red["high_margin_indexer_failure_count"], 0)
      self.assertEqual(ra_red["high_margin_indexer_failures"][0]["reason"], "unpruned_reachable_mismatch")
      self.assertEqual(ra_red["high_margin_indexer_failures"][0]["ref_only"], [seq_len])
      self.assertEqual(ra_red["high_margin_indexer_failures"][0]["tpu_only"], [0])

    # 2. Prove GREEN: with normalization enabled, prepare_padded_ref_indexer_topk shifts [seq_len, seq_len + C)
    #    into [0, C), _frozen_indexer_call selects the exact compressed blocks, and check_router_agreement passes!
    padded_green = deepseek_v41_frozen_topk.prepare_padded_ref_indexer_topk(
        ref_indexer_topk_offset,
        layer_ids,
        sample_name="L1_green",
        seq_len=seq_len,
        padded_seq_len=padded_seq_len,
        batch_size=batch_size,
        expected_layer_ids=[0, 1],
        index_topk=index_topk,
    )
    np.testing.assert_array_equal(padded_green[0], tpu_idx_l0)
    np.testing.assert_array_equal(padded_green[1], tpu_idx_l1)

    with mock.patch.object(
        deepseek_v41_frozen_topk,
        "_compute_indexer_scores_and_reachability",
        side_effect=_fake_scores_and_reachability,
    ):
      with deepseek_v41_frozen_topk.frozen_topk_routing_context(
          model_stub,
          cfg_stub,
          ref_moe,
          sample_name="L1_green",
          seq_len=seq_len,
          batch_size=batch_size,
          padded_seq_len=padded_seq_len,
          raw_indexer_topk=ref_indexer_topk_offset,
          raw_indexer_layer_ids=layer_ids,
      ):
        mask_green, _ = attention_deepseek41.DeepSeek41Indexer.__call__(  # pylint: disable=unnecessary-dunder-call
            idx_mod, dummy_x, dummy_qr, dummy_pos, dummy_shared, decoder_segment_ids=None
        )
        mask_green_np = np.asarray(mask_green, dtype=np.bool_)
        for pos in range(seq_len):
          expected_blocks = {int(x) for x in tpu_idx_1b[pos].tolist() if int(x) >= 0}
          actual_blocks = {int(c) for c in range(num_compressed) if bool(mask_green_np[0, pos, c])}
          self.assertEqual(actual_blocks, expected_blocks, msg=f"Mismatch at pos={pos}")

    ra_green = deepseek_v41_frozen_topk.check_router_agreement(
        sample_name="L1_green",
        seq_len=seq_len,
        token_types=np.full((seq_len,), -1, dtype=np.int32),
        tpu_moe_topk=tpu_moe,
        ref_topk_experts=ref_moe,
        ref_gate_margins=ref_gate_margins,
        ref_gate_boundary_ulp=ref_gate_ulp,
        tpu_indexer_topk=tpu_indexer_map,
        ref_indexer_layer_ids=layer_ids,
        ref_indexer_topk=ref_indexer_topk_offset,
        ref_indexer_margins=ref_idx_margins,
        ref_indexer_boundary_ulp=ref_idx_ulp,
        raise_on_failure=True,
    )
    self.assertTrue(ra_green["passed"])
    self.assertEqual(ra_green["high_margin_indexer_failure_count"], 0)
    self.assertEqual(ra_green["low_margin_indexer_flip_count"], 0)

  @unittest.skipUnless(HAS_TORCH, "Requires PyTorch reference/safetensors.torch")
  def test_run_frozen_topk_forward_nnx_captures_teacher_forced_pre_override_routing_red_to_green(self) -> None:
    """Proves teacher-forced pre-override capture prevents Layer 0 margin=0.0 tie from causing Layer 1 failures."""
    orig_matmul_precision = jax.config.jax_default_matmul_precision
    jax.config.update("jax_default_matmul_precision", "highest")
    self.addCleanup(jax.config.update, "jax_default_matmul_precision", orig_matmul_precision)
    tokenizer = transformers.AutoTokenizer.from_pretrained(mm_testing.TOKENIZER_PATH)
    ref_args = multimodal.mini_model_args()
    ref_mm = multimodal.build_multimodal_model(ref_args, tokenizer=tokenizer)
    multimodal.init_mini_reference(ref_mm, seed=20261031)

    short_seq_len = 24
    tie_pos = 5
    batch = multimodal.build_mini_vl_batch(
        ref_args,
        grid=multimodal.MINI_GRID_PADDED,
        batch_size=1,
        seq_len=short_seq_len,
        span_starts=((2,),),
        seed=2026,
    )
    tokens_np = batch.input_ids.numpy().astype(np.int32)[0]
    token_types = batch.token_types.numpy().astype(np.int32)[0]
    valid_patch_0 = batch.patches_bnpd.numpy().astype(np.float32)[0]
    padded_4_slots = np.zeros((4, valid_patch_0.shape[1], valid_patch_0.shape[2]), dtype=np.float32)
    padded_4_slots[0] = valid_patch_0[0]
    image_mask_slot1 = np.array([1, 0, 0, 0], dtype=np.int32)

    for scan_flag in (False, True):
      with self.subTest(scan_layers=scan_flag):
        cfg = mm_testing.mini_vision_maxtext_config(
            scan_layers=scan_flag,
            param_scan_axis=0,
            dtype="float32",
            weight_dtype="bfloat16",
            dtype_mm="float32",
            matmul_precision="highest",
            remat_policy="none",
            ds41_activation_quant=False,
            per_device_batch_size=1.0,
            ici_fsdp_parallelism=2,
            ici_tensor_parallelism=2,
            ici_expert_parallelism=1,
            max_target_length=multimodal.MINI_SEQ_LEN,
        )
        mesh = jax.sharding.Mesh(maxtext_utils.create_device_mesh(cfg), cfg.mesh_axes)
        model = model_creation_utils.from_config(
            cfg,
            mesh=mesh,
            rngs=nnx.Rngs(params=0),
            model_mode=MODEL_MODE_TRAIN,
        )
        mm_testing.copy_full_multimodal_model(model, ref_mm, cfg, jnp.bfloat16)
        _, abs_model = model_creation_utils.create_nnx_abstract_model(cfg, mesh=mesh)
        _, p_state, b_state, rest_state = nnx.split(model, nnx.Param, moe.MoEBiasVar, ...)
        _, abs_p_state, abs_b_state, _ = nnx.split(abs_model, nnx.Param, moe.MoEBiasVar, ...)
        p_sharded = jax.tree.map(lambda a, av: jax.device_put(a, av.sharding), p_state, abs_p_state)
        b_sharded = jax.tree.map(lambda a, av: jax.device_put(a, av.sharding), b_state, abs_b_state)
        nnx.update(model, p_sharded, b_sharded, rest_state)

        # Amplify Layer 0 expert weights so a Layer 0 tie-flip at tie_pos perturbs Layer 1's input hidden state
        # enough to flip Layer 1's natural router selection when Layer 0 is NOT teacher-forced.
        if scan_flag:
          l0_moe = model.decoder.segments_0.layers_0.mlp.MoeBlock_0
        else:
          l0_moe = model.decoder.layers_0.mlp.MoeBlock_0
        for w_name in ("wi_0", "wi_1", "wo"):
          w_var = getattr(l0_moe, w_name)
          w_arr = w_var[...]
          if scan_flag:
            scale_factors = jnp.arange(1, int(w_arr.shape[1]) + 1, dtype=w_arr.dtype).reshape(
                (1, -1) + (1,) * (w_arr.ndim - 2)
            ) * jnp.asarray(25.0, dtype=w_arr.dtype)
            w_new = w_arr.at[0].set(w_arr[0] * scale_factors[0])
          else:
            scale_factors = jnp.arange(1, int(w_arr.shape[0]) + 1, dtype=w_arr.dtype).reshape(
                (-1,) + (1,) * (w_arr.ndim - 1)
            ) * jnp.asarray(25.0, dtype=w_arr.dtype)
            w_new = w_arr * scale_factors
          w_var.set_value(jax.device_put(w_new, w_arr.sharding))

        max_len = int(cfg.max_target_length)
        gbs = int(cfg.global_batch_size_to_train_on)
        ids_1 = np.zeros((1, max_len), dtype=np.int32)
        ids_1[0, :short_seq_len] = tokens_np
        ids_b = jnp.tile(jnp.asarray(ids_1, dtype=jnp.int32), (gbs, 1))
        pos_b = jnp.broadcast_to(jnp.arange(max_len, dtype=jnp.int32)[None, :], (gbs, max_len))
        seg_1 = np.zeros((1, max_len), dtype=np.int32)
        seg_1[0, :short_seq_len] = 1
        seg_b = jnp.tile(jnp.asarray(seg_1, dtype=jnp.int32), (gbs, 1))
        imgs_b = jnp.tile(jnp.asarray(padded_4_slots[None, ...], dtype=jnp.float32), (gbs, 1, 1, 1))
        masks_b = jnp.tile(jnp.asarray(image_mask_slot1[None, :], dtype=jnp.int32), (gbs, 1))

        nat_res = deepseek_v41_frozen_topk.run_natural_routing_forward_with_trace_nnx(
            model,
            cfg,
            mesh,
            sample_name="L2_sim",
            ids=ids_b,
            decoder_positions=pos_b,
            decoder_segment_ids=seg_b,
            images=imgs_b,
            image_masks=masks_b,
        )
        unforced_moe = np.asarray(nat_res.tpu_moe_topk[:, 0, :short_seq_len, :], dtype=np.uint16)
        num_layers = int(unforced_moe.shape[0])
        num_experts = int(cfg.num_experts)

        # Simulate L2 Layer 0 position tie_pos exact zero-margin tie: reference chose alt_expert instead of
        # unforced_moe[0, tie_pos, -1] at margin = 0.0.
        ref_moe = unforced_moe.copy()
        cur_l0_set = {int(x) for x in ref_moe[0, tie_pos].tolist()}
        alt_expert = next(e for e in range(num_experts - 1, -1, -1) if e not in cur_l0_set)
        ref_moe[0, tie_pos, -1] = np.uint16(alt_expert)

        sorted_idx_layers = sorted(nat_res.tpu_indexer_topk.keys())
        ref_indexer_layer_ids = np.asarray(sorted_idx_layers, dtype=np.int32)
        raw_idx_0based = np.stack(
            [
                np.asarray(nat_res.tpu_indexer_topk[lid][0, :short_seq_len, :], dtype=np.int32)
                for lid in sorted_idx_layers
            ],
            axis=0,
        )
        # Store ref_indexer_topk with PyTorch reference +seq_len offset.
        ref_indexer_topk_offset = np.where(raw_idx_0based >= 0, raw_idx_0based + short_seq_len, -1).astype(np.int32)

        # First run teacher-forced Layer 0 to record the true teacher-forced downstream Layer 1..N selections.
        _, forced_cap_init = deepseek_v41_frozen_topk.run_frozen_topk_forward_nnx(
            model,
            cfg,
            mesh,
            ref_moe,
            sample_name="L2_sim",
            ids=ids_b,
            decoder_positions=pos_b,
            decoder_segment_ids=seg_b,
            images=imgs_b,
            image_masks=masks_b,
            seq_len=short_seq_len,
            raw_indexer_topk=ref_indexer_topk_offset,
            raw_indexer_layer_ids=ref_indexer_layer_ids,
            return_captured=True,
        )
        ref_moe[1:] = np.asarray(forced_cap_init.tpu_moe_topk[1:, 0, :short_seq_len, :], dtype=np.uint16)
        forced_idx_0based = np.stack(
            [
                np.asarray(forced_cap_init.tpu_indexer_topk[lid][0, :short_seq_len, :], dtype=np.int32)
                for lid in sorted_idx_layers
            ],
            axis=0,
        )
        ref_indexer_topk_offset = np.where(forced_idx_0based >= 0, forced_idx_0based + short_seq_len, -1).astype(np.int32)

        # Verify that Layer 0's tie flip genuinely caused at least one downstream layer (l >= 1) to diverge in unforced!
        self.assertFalse(
            bool(np.array_equal(unforced_moe[1:], ref_moe[1:])),
            msg="Expected Layer 0 tie flip to perturb downstream unforced routing at Layer >= 1",
        )

        ref_gate_ulp = np.full((num_layers, short_seq_len), 1.0e-6, dtype=np.float32)
        ref_gate_margins = np.full((num_layers, short_seq_len), 20.0 * 1.0e-6, dtype=np.float32)
        # Exact zero-margin tie at Layer 0 position tie_pos (like L2 Layer 0 pos 364).
        ref_gate_margins[0, tie_pos] = 0.0

        n_idx_layers = int(ref_indexer_layer_ids.shape[0])
        ref_indexer_ulp = np.full((n_idx_layers, short_seq_len), 1.0e-6, dtype=np.float32)
        ref_indexer_margins = np.full((n_idx_layers, short_seq_len), 20.0 * 1.0e-6, dtype=np.float32)

        # 1. Prove RED on unforced capture: downstream layers see perturbed hidden states and fail high-margin gate!
        ra_unforced_red = deepseek_v41_frozen_topk.check_router_agreement(
            sample_name="L2_sim",
            seq_len=short_seq_len,
            token_types=token_types,
            tpu_moe_topk=nat_res.tpu_moe_topk,
            ref_topk_experts=ref_moe,
            ref_gate_margins=ref_gate_margins,
            ref_gate_boundary_ulp=ref_gate_ulp,
            tpu_indexer_topk=nat_res.tpu_indexer_topk,
            ref_indexer_layer_ids=ref_indexer_layer_ids,
            ref_indexer_topk=ref_indexer_topk_offset,
            ref_indexer_margins=ref_indexer_margins,
            ref_indexer_boundary_ulp=ref_indexer_ulp,
            raise_on_failure=False,
        )
        self.assertFalse(ra_unforced_red["passed"])
        self.assertGreater(ra_unforced_red["high_margin_moe_failure_count"], 0)
        self.assertEqual(ra_unforced_red["low_margin_moe_flip_count"], 1)
        self.assertEqual(ra_unforced_red["low_margin_moe_flips"][0]["layer"], 0)
        self.assertEqual(ra_unforced_red["low_margin_moe_flips"][0]["pos"], tie_pos)

        # 2. Prove GREEN on teacher-forced pre-override capture via run_frozen_topk_forward_nnx(..., return_captured=True):
        forced_logits, forced_captured = deepseek_v41_frozen_topk.run_frozen_topk_forward_nnx(
            model,
            cfg,
            mesh,
            ref_moe,
            sample_name="L2_sim",
            ids=ids_b,
            decoder_positions=pos_b,
            decoder_segment_ids=seg_b,
            images=imgs_b,
            image_masks=masks_b,
            seq_len=short_seq_len,
            raw_indexer_topk=ref_indexer_topk_offset,
            raw_indexer_layer_ids=ref_indexer_layer_ids,
            return_captured=True,
        )
        self.assertEqual(forced_logits.shape[:2], (gbs, max_len))
        ra_forced_green = deepseek_v41_frozen_topk.check_router_agreement(
            sample_name="L2_sim",
            seq_len=short_seq_len,
            token_types=token_types,
            tpu_moe_topk=forced_captured.tpu_moe_topk,
            ref_topk_experts=ref_moe,
            ref_gate_margins=ref_gate_margins,
            ref_gate_boundary_ulp=ref_gate_ulp,
            tpu_indexer_topk=forced_captured.tpu_indexer_topk,
            ref_indexer_layer_ids=ref_indexer_layer_ids,
            ref_indexer_topk=ref_indexer_topk_offset,
            ref_indexer_margins=ref_indexer_margins,
            ref_indexer_boundary_ulp=ref_indexer_ulp,
            raise_on_failure=True,
        )
        self.assertTrue(ra_forced_green["passed"])
        self.assertEqual(ra_forced_green["high_margin_moe_failure_count"], 0)
        self.assertEqual(ra_forced_green["high_margin_indexer_failure_count"], 0)
        self.assertEqual(ra_forced_green["low_margin_moe_flip_count"], 1)
        self.assertEqual(ra_forced_green["low_margin_moe_flips"][0]["layer"], 0)
        self.assertEqual(ra_forced_green["low_margin_moe_flips"][0]["pos"], tie_pos)

  def test_check_router_agreement_deduplicates_replicated_batch_slots_and_catches_slot_divergence(self) -> None:
    """Proves batch_size=8 deduplication emits 1 entry when slots 0..7 match, and reports b > 0 when slot b diverges."""
    batch_size = 8
    seq_len = 6
    num_layers = 2
    top_k = 2
    index_topk = 3
    layer_ids = np.array([0, 1], dtype=np.int32)

    ref_moe = np.zeros((num_layers, seq_len, top_k), dtype=np.uint16)
    ref_moe[:, :, 0] = 1
    ref_moe[:, :, 1] = 2
    ref_gate_ulp = np.full((num_layers, seq_len), 1.0e-6, dtype=np.float32)
    ref_gate_margins = np.full((num_layers, seq_len), 20.0 * 1.0e-6, dtype=np.float32)
    ref_gate_margins[0, 1] = 2.0 * 1.0e-6  # Low-margin position at layer 0, pos 1

    ref_idx_0based = np.broadcast_to(np.array([0, 1, 2], dtype=np.int32)[None, None, :], (2, seq_len, index_topk)).copy()
    ref_idx_offset = ref_idx_0based + seq_len
    ref_idx_ulp = np.full((2, seq_len), 1.0e-6, dtype=np.float32)
    ref_idx_margins = np.full((2, seq_len), 20.0 * 1.0e-6, dtype=np.float32)
    ref_idx_margins[1, 4] = 2.0 * 1.0e-6  # Low-margin position at indexer layer 1, pos 4

    # 1. Replicated mismatch across all 8 batch slots (slots 0..7 identical):
    tpu_moe_rep = np.broadcast_to(
        ref_moe[:, None, :, :].astype(np.int32), (num_layers, batch_size, seq_len, top_k)
    ).copy()
    tpu_moe_rep[0, :, 1, 1] = 5  # Replicated low-margin flip across all 8 slots
    tpu_moe_rep[1, :, 2, 1] = 6  # Replicated high-margin mismatch across all 8 slots

    tpu_idx_rep = {
        0: np.broadcast_to(ref_idx_0based[0, None, :, :], (batch_size, seq_len, index_topk)).copy(),
        1: np.broadcast_to(ref_idx_0based[1, None, :, :], (batch_size, seq_len, index_topk)).copy(),
    }
    tpu_idx_rep[0][:, 3, 2] = 5  # Replicated high-margin indexer mismatch across all 8 slots
    tpu_idx_rep[1][:, 4, 2] = 4  # Replicated low-margin indexer flip across all 8 slots

    res_rep = deepseek_v41_frozen_topk.check_router_agreement(
        sample_name="L2_rep8",
        seq_len=seq_len,
        token_types=np.full((seq_len,), -1, dtype=np.int32),
        tpu_moe_topk=tpu_moe_rep,
        ref_topk_experts=ref_moe,
        ref_gate_margins=ref_gate_margins,
        ref_gate_boundary_ulp=ref_gate_ulp,
        tpu_indexer_topk=tpu_idx_rep,
        ref_indexer_layer_ids=layer_ids,
        ref_indexer_topk=ref_idx_offset,
        ref_indexer_margins=ref_idx_margins,
        ref_indexer_boundary_ulp=ref_idx_ulp,
        raise_on_failure=False,
    )
    self.assertFalse(res_rep["passed"])
    # Each replicated mismatch is emitted exactly ONCE (for slot 0), not 8 times!
    self.assertEqual(res_rep["high_margin_moe_failure_count"], 1)
    self.assertEqual(res_rep["low_margin_moe_flip_count"], 1)
    self.assertEqual(res_rep["high_margin_indexer_failure_count"], 1)
    self.assertEqual(res_rep["low_margin_indexer_flip_count"], 1)
    self.assertEqual(res_rep["high_margin_moe_failures"][0]["batch_slot"], 0)
    self.assertEqual(res_rep["low_margin_moe_flips"][0]["batch_slot"], 0)
    self.assertEqual(res_rep["high_margin_indexer_failures"][0]["batch_slot"], 0)
    self.assertEqual(res_rep["low_margin_indexer_flips"][0]["batch_slot"], 0)

    # 2. Batch-invariance divergence: slot 0 matches reference, but slot 5 diverges!
    tpu_moe_div = np.broadcast_to(
        ref_moe[:, None, :, :].astype(np.int32), (num_layers, batch_size, seq_len, top_k)
    ).copy()
    tpu_moe_div[1, 5, 2, 1] = 7  # Only batch slot 5 diverges at layer 1, pos 2

    tpu_idx_div = {
        0: np.broadcast_to(ref_idx_0based[0, None, :, :], (batch_size, seq_len, index_topk)).copy(),
        1: np.broadcast_to(ref_idx_0based[1, None, :, :], (batch_size, seq_len, index_topk)).copy(),
    }
    tpu_idx_div[0][5, 3, 2] = 5  # Only batch slot 5 diverges at indexer layer 0, pos 3

    res_div = deepseek_v41_frozen_topk.check_router_agreement(
        sample_name="L2_slot5_div",
        seq_len=seq_len,
        token_types=np.full((seq_len,), -1, dtype=np.int32),
        tpu_moe_topk=tpu_moe_div,
        ref_topk_experts=ref_moe,
        ref_gate_margins=ref_gate_margins,
        ref_gate_boundary_ulp=ref_gate_ulp,
        tpu_indexer_topk=tpu_idx_div,
        ref_indexer_layer_ids=layer_ids,
        ref_indexer_topk=ref_idx_offset,
        ref_indexer_margins=ref_idx_margins,
        ref_indexer_boundary_ulp=ref_idx_ulp,
        raise_on_failure=False,
    )
    self.assertFalse(res_div["passed"])
    self.assertEqual(res_div["high_margin_moe_failure_count"], 1)
    self.assertEqual(res_div["high_margin_moe_failures"][0]["batch_slot"], 5)
    self.assertEqual(res_div["high_margin_indexer_failure_count"], 1)
    self.assertEqual(res_div["high_margin_indexer_failures"][0]["batch_slot"], 5)

  def test_normalize_ref_indexer_topk_slice_rejects_non_offset_entries_with_layer_and_count(self) -> None:
    """Verifies `_normalize_ref_indexer_topk_slice` requires `>= seq_len` and raises with layer and count."""
    seq_len = 8
    # 1. Valid reference-offset slice (all valid entries >= seq_len, with -1 causal padding) normalizes cleanly.
    valid_offset_2d = np.array(
        [
            [8, -1, -1],
            [8, 9, -1],
            [8, 9, 10],
            [9, 10, 11],
            [8, 10, 11],
            [9, 11, 12],
            [8, 11, 12],
            [10, 11, 12],
        ],
        dtype=np.int32,
    )
    norm_2d = deepseek_v41_frozen_topk._normalize_ref_indexer_topk_slice(  # pylint: disable=protected-access
        valid_offset_2d, seq_len, layer_id=3
    )
    expected_0based_2d = np.where(valid_offset_2d >= 0, valid_offset_2d - seq_len, -1)
    np.testing.assert_array_equal(norm_2d, expected_0based_2d)

    # 2. 2D slice containing pre-normalized [0, seq_len) entries raises ValueError naming layer and count.
    bad_2d = valid_offset_2d.copy()
    bad_2d[0, 0] = 0
    bad_2d[2, 1] = 1
    bad_2d[5, 0] = 3
    bad_2d[5, 2] = 7
    bad_2d[7, 1] = 2
    with self.assertRaisesRegex(ValueError, r"layer 7.*count=5"):
      deepseek_v41_frozen_topk._normalize_ref_indexer_topk_slice(  # pylint: disable=protected-access
          bad_2d, seq_len, layer_id=7
      )

    # 3. 3D array with layer 0 valid and layer 2 having 3 non-offset entries raises ValueError naming layer 2 and count=3.
    arr_3d = np.stack([valid_offset_2d, valid_offset_2d, valid_offset_2d], axis=0)
    arr_3d[2, 1, 0] = 0
    arr_3d[2, 3, 2] = 4
    arr_3d[2, 6, 1] = 7
    with self.assertRaisesRegex(ValueError, r"layer 2.*count=3"):
      deepseek_v41_frozen_topk._normalize_ref_indexer_topk_slice(arr_3d, seq_len)  # pylint: disable=protected-access

    # 4. All-negative (-1) layer with count=0 valid entries when seq_len > 0 raises ValueError naming layer and count=0.
    all_neg_2d = np.full((seq_len, 3), -1, dtype=np.int32)
    with self.assertRaisesRegex(ValueError, r"layer 5.*count=0"):
      deepseek_v41_frozen_topk._normalize_ref_indexer_topk_slice(  # pylint: disable=protected-access
          all_neg_2d, seq_len, layer_id=5
      )

    # 5. End-to-end propagation through prepare_padded_ref_indexer_topk and check_router_agreement names layer_id and count.
    raw_3d = np.stack([valid_offset_2d, valid_offset_2d], axis=0)
    raw_3d[1, 0, 0] = 0
    raw_3d[1, 4, 2] = 6
    with self.assertRaisesRegex(ValueError, r"layer 14.*count=2"):
      deepseek_v41_frozen_topk.prepare_padded_ref_indexer_topk(
          raw_3d,
          np.array([0, 14], dtype=np.int32),
          sample_name="S_bad_offset",
          seq_len=seq_len,
          padded_seq_len=seq_len,
          batch_size=1,
          expected_layer_ids=[0, 14],
          index_topk=3,
      )

    tpu_moe = np.zeros((1, 1, seq_len, 2), dtype=np.int32)
    ref_moe = np.zeros((1, seq_len, 2), dtype=np.uint16)
    ref_gate_m = np.full((1, seq_len), 1.0e-3, dtype=np.float32)
    ref_gate_u = np.full((1, seq_len), 1.0e-7, dtype=np.float32)
    tpu_idx_map = {
        2: expected_0based_2d[None, :, :],
        8: expected_0based_2d[None, :, :],
    }
    with self.assertRaisesRegex(ValueError, r"layer 8.*count=2"):
      deepseek_v41_frozen_topk.check_router_agreement(
          sample_name="S_bad_ra",
          seq_len=seq_len,
          token_types=np.full((seq_len,), -1, dtype=np.int32),
          tpu_moe_topk=tpu_moe,
          ref_topk_experts=ref_moe,
          ref_gate_margins=ref_gate_m,
          ref_gate_boundary_ulp=ref_gate_u,
          tpu_indexer_topk=tpu_idx_map,
          ref_indexer_layer_ids=np.array([2, 8], dtype=np.int32),
          ref_indexer_topk=raw_3d,
          ref_indexer_margins=np.full((2, seq_len), 1.0e-3, dtype=np.float32),
          ref_indexer_boundary_ulp=np.full((2, seq_len), 1.0e-6, dtype=np.float32),
          raise_on_failure=False,
      )

  def test_deepseek41_router_gate_logits_fp32_precision_spec(self) -> None:
    """Verifies DeepSeek-V4.1 configs default `float32_gate_logits=True` and `GateLogit` runs in `float32`."""
    base_yml = str(_REPO_ROOT / "src/maxtext/configs/base.yml")
    tokenizer_path = str(_REPO_ROOT / "src/maxtext/assets/tokenizers/tokenizer.llama2")
    with tempfile.TemporaryDirectory() as tmp_dir:
      cfg_flash = pyconfig.initialize(
          [
              sys.argv[0],
              base_yml,
              "model_name=deepseek4.1-flash",
              "run_name=ds41_fp32_gate_flash_spec",
              f"base_output_directory={tmp_dir}",
              f"tokenizer_path={tokenizer_path}",
              "dtype=bfloat16",
              "weight_dtype=bfloat16",
              "enable_checkpointing=false",
              "skip_jax_distributed_system=true",
          ]
      )
      self.assertIs(cfg_flash.float32_gate_logits, True)

      cfg_mini = pyconfig.initialize(
          [
              sys.argv[0],
              base_yml,
              "model_name=deepseek4.1-flash-mini",
              "run_name=ds41_fp32_gate_mini_spec",
              f"base_output_directory={tmp_dir}",
              f"tokenizer_path={tokenizer_path}",
              "dtype=bfloat16",
              "weight_dtype=bfloat16",
              "base_emb_dim=128",
              "base_num_query_heads=4",
              "base_num_kv_heads=1",
              "head_dim=32",
              "qk_rope_head_dim=16",
              "q_lora_rank=64",
              "o_groups=2",
              "o_lora_rank=64",
              "indexer_n_heads=4",
              "indexer_head_dim=32",
              "base_mlp_dim=256",
              "base_moe_mlp_dim=256",
              "enable_checkpointing=false",
              "skip_jax_distributed_system=true",
              "override_model_config=true",
          ]
      )
      self.assertIs(cfg_mini.float32_gate_logits, True)

    devices = jax.devices()
    mesh = jax.sharding.Mesh(maxtext_utils.create_device_mesh(cfg_mini, devices), cfg_mini.mesh_axes)
    specs = deepseek41.build_layer_specs(cfg_mini)
    batch_size = 4
    seq_len = 16
    self.assertGreaterEqual(seq_len, 2 * cfg_mini.num_experts_per_tok)

    with jax.set_mesh(mesh):
      layer = deepseek41.DeepSeek41DecoderLayer(
          config=cfg_mini,
          mesh=mesh,
          model_mode=MODEL_MODE_TRAIN,
          spec=specs[0],
          rngs=nnx.Rngs(params=0),
      )
      gate = layer.mlp.MoeBlock_0.gate
      self.assertEqual(gate.dtype, jnp.float32)
      self.assertEqual(gate.weight_dtype, jnp.bfloat16)
      self.assertEqual(gate.kernel[...].dtype, jnp.bfloat16)

      key_x, key_w = jax.random.split(jax.random.PRNGKey(42))
      x_bf16 = jax.random.normal(key_x, (batch_size, seq_len, cfg_mini.emb_dim), dtype=jnp.bfloat16)
      kernel_bf16 = jax.random.normal(key_w, (cfg_mini.emb_dim, cfg_mini.num_experts), dtype=jnp.bfloat16)
      gate.kernel[...] = kernel_bf16

      gate_logits, pre_bias_logits = gate(x_bf16)
      self.assertEqual(gate_logits.dtype, jnp.float32)
      self.assertIsNotNone(pre_bias_logits)
      assert pre_bias_logits is not None
      self.assertEqual(pre_bias_logits.dtype, jnp.float32)

      ref_raw_fp32 = jnp.einsum(
          "bsd,de->bse",
          x_bf16.astype(jnp.float32),
          kernel_bf16.astype(jnp.float32),
          precision=jax.lax.Precision.HIGHEST,
      )
      bf16_raw = jnp.einsum(
          "bsd,de->bse",
          x_bf16,
          kernel_bf16,
          precision=jax.lax.Precision.DEFAULT,
      ).astype(jnp.bfloat16)

      score_fn = linears._convert_to_activation_function(cfg_mini.routed_score_func)  # pylint: disable=protected-access
      ref_scores_fp32 = score_fn(ref_raw_fp32)
      bf16_scores = score_fn(bf16_raw).astype(jnp.bfloat16)
      score_fp32_err = float(jnp.max(jnp.abs(pre_bias_logits - ref_scores_fp32)))
      score_bf16_diff = float(jnp.max(jnp.abs(pre_bias_logits - bf16_scores.astype(jnp.float32))))
      self.assertLessEqual(score_fp32_err, _FP32_GATE_ATOL)
      self.assertGreater(score_bf16_diff, _BF16_GATE_TRUNCATION_MIN_DIFF)

      linear_gate = moe.GateLogit(
          in_features_shape=(cfg_mini.emb_dim,),
          out_features_shape=(cfg_mini.num_experts,),
          mesh=mesh,
          model_name=cfg_mini.model_name,
          dtype=gate.dtype,
          weight_dtype=gate.weight_dtype,
          use_bias=False,
          score_func="",
          matmul_precision=cfg_mini.matmul_precision,
          rngs=nnx.Rngs(params=1),
      )
      linear_gate.kernel[...] = kernel_bf16
      raw_gate_logits, raw_pre_bias_logits = linear_gate(x_bf16)
      self.assertEqual(raw_gate_logits.dtype, jnp.float32)
      self.assertIsNotNone(raw_pre_bias_logits)
      assert raw_pre_bias_logits is not None
      self.assertEqual(raw_pre_bias_logits.dtype, jnp.float32)

      raw_fp32_err = float(jnp.max(jnp.abs(raw_pre_bias_logits - ref_raw_fp32)))
      raw_bf16_diff = float(jnp.max(jnp.abs(raw_pre_bias_logits - bf16_raw.astype(jnp.float32))))
      self.assertLessEqual(raw_fp32_err, _FP32_GATE_ATOL)
      self.assertGreater(raw_bf16_diff, _BF16_GATE_TRUNCATION_MIN_DIFF)

  def test_deepseek41_rotary_inv_freq_fp64_to_fp32_bit_exact(self) -> None:
    """Verifies `DeepSeek41RotaryEmbedding.inv_freq` matches float64->float32 reference across all 32 channels."""

    def _ref_inv_freq_f64_to_f32(
        *,
        dim: int,
        rope_theta: float,
        rope_factor: float,
        original_seq_len: int,
        beta_fast: int,
        beta_slow: int,
    ) -> np.ndarray:
      base = float(rope_theta)
      freqs = 1.0 / (np.float64(base) ** (np.arange(0, dim, 2, dtype=np.float64) / np.float64(dim)))
      if original_seq_len > 0:

        def corrected_dim(rotations: int) -> float:
          return dim * math.log(original_seq_len / (rotations * 2 * math.pi)) / (2 * math.log(base))

        low = max(math.floor(corrected_dim(beta_fast)), 0)
        high = min(math.ceil(corrected_dim(beta_slow)), dim - 1)
        ramp = np.clip((np.arange(dim // 2, dtype=np.float64) - low) / max(high - low, 1e-3), 0.0, 1.0)
        smooth = 1.0 - ramp
        freqs = freqs / np.float64(rope_factor) * (1.0 - smooth) + freqs * smooth
      return freqs.astype(np.float32)

    configs = [
        ("mla_swa", 64, 160000.0, 40.0, 4096, 32, 1),
        ("indexer", 64, 160000.0, 16.0, 4096, 32, 1),
        ("non_yarn", 64, 160000.0, 40.0, 0, 32, 1),
    ]
    for label, dim, theta, factor, orig_seq, b_fast, b_slow in configs:
      with self.subTest(config=label):
        rot = attention_deepseek41.DeepSeek41RotaryEmbedding(
            head_dim=dim,
            partial_rotary_factor=1.0,
            rope_theta=theta,
            rope_type="yarn" if orig_seq > 0 else "default",
            rope_factor=factor,
            original_max_position_embeddings=orig_seq if orig_seq > 0 else 65536,
            beta_fast=b_fast,
            beta_slow=b_slow,
            rngs=nnx.Rngs(0),
        )
        actual = np.asarray(rot.inv_freq, dtype=np.float32)
        expected = _ref_inv_freq_f64_to_f32(
            dim=dim,
            rope_theta=theta,
            rope_factor=factor,
            original_seq_len=orig_seq,
            beta_fast=b_fast,
            beta_slow=b_slow,
        )
        self.assertEqual(actual.shape, (32,))
        actual_u32 = actual.view(np.uint32)
        expected_u32 = expected.view(np.uint32)
        self.assertTrue(
            np.array_equal(actual_u32, expected_u32),
            msg=f"{label}: uint32 mismatch actual={actual_u32.tolist()} vs expected={expected_u32.tolist()}",
        )
        # Channel idx=3 (div=6/64) must equal 0x1.4cfa02p-2 (0x3ea67d01), not double-rounded 0x1.4cfa00p-2 (0x3ea67d00).
        self.assertEqual(int(actual_u32[3]), 0x3EA67D01)
        self.assertNotEqual(int(actual_u32[3]), 0x3EA67D00)
        self.assertEqual(float(actual[3]), float.fromhex("0x1.4cfa02p-2"))

    # Negative control: flipping the lowest mantissa bit of channel idx=3 must fail the bit-exact check.
    rot_nc = attention_deepseek41.DeepSeek41RotaryEmbedding(
        head_dim=64,
        partial_rotary_factor=1.0,
        rope_theta=160000.0,
        rope_type="default",
        rope_factor=40.0,
        original_max_position_embeddings=65536,
        beta_fast=32,
        beta_slow=1,
        rngs=nnx.Rngs(0),
    )
    actual_nc_u32 = np.asarray(rot_nc.inv_freq, dtype=np.float32).view(np.uint32)
    perturbed_u32 = (
        _ref_inv_freq_f64_to_f32(
            dim=64,
            rope_theta=160000.0,
            rope_factor=40.0,
            original_seq_len=0,
            beta_fast=32,
            beta_slow=1,
        )
        .view(np.uint32)
        .copy()
    )
    self.assertTrue(np.array_equal(actual_nc_u32, perturbed_u32))
    perturbed_u32[3] ^= 1
    self.assertFalse(np.array_equal(actual_nc_u32, perturbed_u32))

  def test_frozen_topk_indexer_scores_precision_highest_and_initial_zero(self) -> None:
    """Ensures `_compute_indexer_scores_and_reachability` enforces Precision.HIGHEST and initial=0 matching production."""
    cfg = types.SimpleNamespace(
        indexer_n_heads=2,
        indexer_head_dim=8,
        indexer_topk=2,
        dtype=jnp.float32,
        weight_dtype=jnp.float32,
        matmul_precision="default",
        shard_mode="auto",
        normalization_layer_epsilon=1e-6,
        ds41_candidate_topk_blocks=1,
        ds41_candidate_block_size=2,
        ds41_activation_quant=False,
        q_lora_rank=8,
        emb_dim=16,
        head_dim=8,
    )
    rotary = attention_deepseek41.DeepSeek41RotaryEmbedding(
        head_dim=8,
        partial_rotary_factor=1.0,
        rope_theta=10000.0,
        rope_type="default",
        rngs=nnx.Rngs(0),
    )
    idx_mod = attention_deepseek41.DeepSeek41Indexer(
        config=cfg,
        compress_ratio=2,
        owns_k=True,
        is_candidate_source=False,
        uses_candidates=False,
        rotary_embedding=rotary,
        kernel_init=attentions.nd_dense_init(1.0, "fan_in", "truncated_normal"),
        rngs=nnx.Rngs(params=0),
    )

    rng = np.random.default_rng(7)
    x = jnp.asarray(rng.standard_normal((1, 4, 16)).astype(np.float32))
    qr = jnp.asarray(rng.standard_normal((1, 4, 8)).astype(np.float32))
    positions = jnp.broadcast_to(jnp.arange(4, dtype=jnp.int32)[None, :], (1, 4))
    shared = {"index_k": jnp.asarray(rng.standard_normal((1, 2, 8)).astype(np.float32))}

    jaxpr_txt = str(
        jax.make_jaxpr(
            lambda x_, qr_, pos_, sh_: deepseek_v41_frozen_topk._compute_indexer_scores_and_reachability(  # pylint: disable=protected-access
                idx_mod, x_, qr_, pos_, sh_, decoder_segment_ids=jnp.zeros((1, 4), dtype=jnp.int32)
            )
        )(x, qr, positions, shared)
    )
    self.assertIn("HIGHEST", jaxpr_txt)

    scores, _, compress_lens, _, _ = deepseek_v41_frozen_topk._compute_indexer_scores_and_reachability(  # pylint: disable=protected-access
        idx_mod, x, qr, positions, shared, decoder_segment_ids=jnp.zeros((1, 4), dtype=jnp.int32)
    )
    self.assertTrue(bool(jnp.all(compress_lens == 0)))
    self.assertTrue(bool(jnp.all(scores == -jnp.inf)))

    seg_ids = jnp.array([[1, 1, 2, 2]], dtype=jnp.int32)
    scores_live, _, _, _, _ = deepseek_v41_frozen_topk._compute_indexer_scores_and_reachability(  # pylint: disable=protected-access
        idx_mod, x, qr, positions, shared, decoder_segment_ids=seg_ids
    )
    prod_mask, _ = idx_mod(x, qr, positions, shared, decoder_segment_ids=seg_ids)
    expected_topk = jax.lax.top_k(scores_live, 2)[1]
    prod_np = np.asarray(prod_mask, dtype=np.bool_)
    for pos in range(4):
      for idx in expected_topk[0, pos].tolist():
        if np.isfinite(float(scores_live[0, pos, idx])):
          self.assertTrue(bool(prod_np[0, pos, idx]))

  def test_logit_runner_kl_exit_42_and_fplc_max_kl_guard(self) -> None:
    """Verifies logit_runner KL exit-42, --run_hf_model --max_kl_div guard, and pool=None audit."""
    cfg_ns = types.SimpleNamespace()
    args_ns = types.SimpleNamespace()
    with mock.patch.object(
        logit_runner,
        "main",
        side_effect=AssertionError("KL divergence values [0.5] exceed the threshold 0.01"),
    ):
      with self.assertRaises(SystemExit) as cm:
        logit_runner.run_checker(cfg_ns, args_ns)
      self.assertEqual(cm.exception.code, logit_runner.EXIT_DETERMINISTIC_GATE_FAIL)

    with (
        mock.patch.object(
            forward_pass_logit_checker.maxtext_utils,
            "create_device_mesh",
            return_value=np.array([jax.devices()[0]]),
        ),
        mock.patch.object(forward_pass_logit_checker, "load_tokenizer", return_value=object()),
    ):
      with self.assertRaisesRegex(ValueError, "--run_hf_model=true requires --max_kl_div"):
        forward_pass_logit_checker.main(
            types.SimpleNamespace(mesh_axes=("data",), use_multimodal=False, use_audio=False, use_mrope=False),
            types.SimpleNamespace(run_hf_model=True, hf_model_path="org/repo", max_kl_div=None, golden_logits_path=""),
        )

  def test_step_caches_use_weakref_gc_and_prevent_stale_id_reuse(self):
    """Proves WeakKeyDictionary step caches run JIT steps, auto-evict on model/mesh GC, and cap entries."""
    deepseek_v41_frozen_topk.clear_frozen_topk_step_caches()
    jax.clear_caches()
    devs = np.array(jax.devices())
    mesh1 = jax.sharding.Mesh(devs, ("data",))
    mesh2_shape = (2, -1) if devs.size >= 2 else (1, 1)
    mesh2 = jax.sharding.Mesh(devs.reshape(mesh2_shape), ("data", "model"))

    class _TinyStepModel(nnx.Module):
      """Minimal nnx.Module exercising real JIT step execution and weakref cache GC."""

      def __init__(self, *, rngs: nnx.Rngs):
        self.embed = nnx.Embed(16, 8, rngs=rngs)
        self.head = nnx.Linear(8, 16, rngs=rngs)

      def __call__(  # pylint: disable=arguments-differ,too-many-positional-arguments,too-many-arguments
          self,
          decoder_input_tokens: jax.Array,
          decoder_positions: jax.Array | None = None,
          decoder_segment_ids: jax.Array | None = None,
          encoder_images: jax.Array | None = None,
          encoder_image_masks: jax.Array | None = None,
          enable_dropout: bool = False,
      ) -> jax.Array:
        del decoder_positions, decoder_segment_ids, encoder_images, encoder_image_masks, enable_dropout
        return self.head(self.embed(decoder_input_tokens))

    m1 = _TinyStepModel(rngs=nnx.Rngs(0))
    gdef1, state1 = nnx.split(m1)
    ids = jnp.array([[1, 2, 3, 4]], dtype=jnp.int32)
    pos = jnp.arange(4, dtype=jnp.int32)[None, :]
    seg = jnp.ones((1, 4), dtype=jnp.int32)
    step_inputs = (ids, pos, seg, None, None)

    fn_f1 = deepseek_v41_frozen_topk.get_frozen_topk_step_fn(m1, mesh1, (), gdef1)
    fn_n1 = deepseek_v41_frozen_topk.get_natural_routing_step_fn(m1, mesh1, (), gdef1)
    self.assertIs(fn_f1, deepseek_v41_frozen_topk.get_frozen_topk_step_fn(m1, mesh1, (), gdef1))
    self.assertIs(fn_n1, deepseek_v41_frozen_topk.get_natural_routing_step_fn(m1, mesh1, (), gdef1))
    self.assertIn(m1, deepseek_v41_frozen_topk._FROZEN_TOPK_STEP_CACHE)  # pylint: disable=protected-access
    self.assertIn(m1, deepseek_v41_frozen_topk._NATURAL_ROUTING_STEP_CACHE)  # pylint: disable=protected-access

    logits_f1, _ = fn_f1(state1, step_inputs)
    logits_n1, _ = fn_n1(state1, step_inputs)
    self.assertEqual(logits_f1.shape, (1, 4, 16))
    self.assertEqual(logits_n1.shape, (1, 4, 16))

    fn_f2 = deepseek_v41_frozen_topk.get_frozen_topk_step_fn(m1, mesh2, (), gdef1)
    logits_f2, _ = fn_f2(state1, step_inputs)
    self.assertEqual(logits_f2.shape, (1, 4, 16))
    self.assertEqual(len(deepseek_v41_frozen_topk._FROZEN_TOPK_STEP_CACHE[m1]), 2)  # pylint: disable=protected-access

    mesh2_ref = weakref.ref(mesh2)
    del mesh2
    jax.clear_caches()
    gc.collect()
    self.assertIsNone(mesh2_ref())
    self.assertEqual(len(deepseek_v41_frozen_topk._FROZEN_TOPK_STEP_CACHE[m1]), 1)  # pylint: disable=protected-access
    with self.assertRaisesRegex(RuntimeError, "garbage collected"):
      fn_f2(state1, step_inputs)
    del fn_f2

    cap = deepseek_v41_frozen_topk._MAX_STEP_CACHE_ENTRIES_PER_MESH  # pylint: disable=protected-access
    for idx in range(cap + 5):
      _ = deepseek_v41_frozen_topk.get_frozen_topk_step_fn(m1, mesh1, (), f"gdef_{idx}")
    self.assertEqual(
        len(deepseek_v41_frozen_topk._FROZEN_TOPK_STEP_CACHE[m1][mesh1]), cap  # pylint: disable=protected-access
    )

    m1_ref = weakref.ref(m1)
    del fn_f1, fn_n1, state1, gdef1, logits_f1, logits_n1, logits_f2, m1
    jax.clear_caches()
    gc.collect()
    self.assertIsNone(m1_ref())
    self.assertEqual(len(deepseek_v41_frozen_topk._FROZEN_TOPK_STEP_CACHE), 0)  # pylint: disable=protected-access
    self.assertEqual(len(deepseek_v41_frozen_topk._NATURAL_ROUTING_STEP_CACHE), 0)  # pylint: disable=protected-access

    m2 = _TinyStepModel(rngs=nnx.Rngs(7))
    gdef2, state2 = nnx.split(m2)
    fn_m2 = deepseek_v41_frozen_topk.get_frozen_topk_step_fn(m2, mesh1, (), gdef2)
    logits_m2, _ = fn_m2(state2, step_inputs)
    self.assertEqual(logits_m2.shape, (1, 4, 16))
    self.assertEqual(len(deepseek_v41_frozen_topk._FROZEN_TOPK_STEP_CACHE), 1)  # pylint: disable=protected-access
    del fn_m2, state2, gdef2, logits_m2
    deepseek_v41_frozen_topk.clear_frozen_topk_step_caches()
    jax.clear_caches()
    gc.collect()
    self.assertEqual(len(deepseek_v41_frozen_topk._FROZEN_TOPK_STEP_CACHE), 0)  # pylint: disable=protected-access

  def test_abstract_routing_contexts_attach_and_cleanup_scanned_and_unscanned(self):
    """Proves shared abstract routing contexts attach ShapeDtypeStruct vars and clean up on exit."""
    for scan_layers in (False, True):
      with self.subTest(scan_layers=scan_layers):
        cfg = mm_testing.mini_vision_maxtext_config(
            scan_layers=scan_layers,
            dtype="float32",
            weight_dtype="bfloat16",
            dtype_mm="float32",
            per_device_batch_size=1.0,
            ici_fsdp_parallelism=-1,
            ici_expert_parallelism=1,
            max_target_length=32,
            tokenizer_path=mm_testing.OFFLINE_TOKENIZER_PATH,
            ds41_engram_compressed_vocab_size=0,
        )
        mesh = jax.sharding.Mesh(maxtext_utils.create_device_mesh(cfg), cfg.mesh_axes)
        _, abs_model = model_creation_utils.create_nnx_abstract_model(cfg, mesh=mesh)
        with deepseek_v41_frozen_topk.abstract_frozen_topk_routing_context(abs_model, cfg, batch_size=2, seq_len=32):
          found_frozen = any(
              hasattr(m, deepseek_v41_frozen_topk._FROZEN_TOPK_ATTR)  # pylint: disable=protected-access
              for _, m in nnx.iter_modules(abs_model.decoder)
          )
          self.assertTrue(found_frozen)
        self.assertFalse(
            any(
                hasattr(m, deepseek_v41_frozen_topk._FROZEN_TOPK_ATTR)  # pylint: disable=protected-access
                for _, m in nnx.iter_modules(abs_model.decoder)
            )
        )
        with deepseek_v41_frozen_topk.abstract_natural_routing_trace_context(abs_model, cfg, batch_size=2, seq_len=32):
          found_cap = any(
              hasattr(m, deepseek_v41_frozen_topk._CAPTURED_TOPK_ATTR)  # pylint: disable=protected-access
              for _, m in nnx.iter_modules(abs_model.decoder)
          )
          self.assertTrue(found_cap)
        self.assertFalse(
            any(
                hasattr(m, deepseek_v41_frozen_topk._CAPTURED_TOPK_ATTR)  # pylint: disable=protected-access
                for _, m in nnx.iter_modules(abs_model.decoder)
            )
        )


class DeepSeekV41FplcAndPinnedBatchTest(unittest.TestCase):
  """Unit tests for forward_pass_logit_checker decoupling, runner helpers, and pinned batch loading."""

  def setUp(self):
    super().setUp()
    self.tmp_dir_obj = tempfile.TemporaryDirectory(prefix="ds41_fplc_test_")  # pylint: disable=consider-using-with
    self.tmp_dir = pathlib.Path(self.tmp_dir_obj.name)

  def tearDown(self):
    self.tmp_dir_obj.cleanup()
    super().tearDown()

  def test_compile_once_per_shape_and_bit_identical_logits(self):
    """Verifies single JIT compilation per static shape and bit-identical logits."""
    # pylint: disable=protected-access

    class DummyMLP(nnx.Module):
      """Dummy MLP module."""

      def __init__(self, d_in: int, d_out: int, *, rngs: nnx.Rngs):
        self.dense = nnx.Linear(d_in, d_out, rngs=rngs)
        self._frozen_topk_indices = nnx.Variable(jnp.array([0.0], dtype=jnp.float32))

      def __call__(self, x: jax.Array) -> jax.Array:  # pylint: disable=arguments-differ
        self.sow(nnx.Intermediate, "moe_lb_loss", jnp.sum(x))
        out = self.dense(x)
        if self._frozen_topk_indices is not None:
          out = out + jnp.sum(self._frozen_topk_indices[...])
        return out

    class DummyDecoderLayer(nnx.Module):
      """Dummy Decoder Layer module."""

      def __init__(self, d_model: int, *, rngs: nnx.Rngs):
        self.mlp = DummyMLP(d_model, d_model, rngs=rngs)

      def __call__(self, x: jax.Array) -> jax.Array:  # pylint: disable=arguments-differ
        return self.mlp(x)

    class DummyDecoder(nnx.Module):
      """Dummy Decoder module."""

      def __init__(self, d_model: int, *, rngs: nnx.Rngs):
        self.layers_0 = DummyDecoderLayer(d_model, rngs=rngs)

      def __call__(self, x: jax.Array) -> jax.Array:  # pylint: disable=arguments-differ
        return self.layers_0(x)

    class DummyE2EModel(nnx.Module):
      """Dummy E2E Model for unit testing eval_step_nnx."""

      def __init__(self, vocab_size: int, d_model: int, *, rngs: nnx.Rngs):
        self.embed = nnx.Embed(vocab_size, d_model, rngs=rngs)
        self.decoder = DummyDecoder(d_model, rngs=rngs)
        self.head = nnx.Linear(d_model, vocab_size, rngs=rngs)

      def __call__(  # pylint: disable=arguments-differ,too-many-positional-arguments,too-many-arguments
          self,
          decoder_input_tokens: jax.Array,
          decoder_positions: jax.Array | None = None,
          decoder_segment_ids: jax.Array | None = None,
          encoder_images: jax.Array | None = None,
          encoder_image_masks: jax.Array | None = None,
          encoder_audios: jax.Array | None = None,
          enable_dropout: bool = False,
      ) -> jax.Array:
        del decoder_positions, decoder_segment_ids, encoder_images, encoder_image_masks, encoder_audios, enable_dropout
        x = self.embed(decoder_input_tokens)
        x = self.decoder(x)
        return self.head(x)

    rngs = nnx.Rngs(0)
    model = DummyE2EModel(vocab_size=32, d_model=16, rngs=rngs)
    mesh = jax.sharding.Mesh(np.array(jax.devices()[:1]).reshape((1,)), ("data",))

    # (a) make_eval_step_nnx test vs eager model execution
    eval_step, nnx_state = forward_pass_logit_checker.make_eval_step_nnx(model, mesh)

    ids_1 = jnp.array([[1, 2, 3, 4, 5, 6, 7, 8]], dtype=jnp.int32)
    pos_1 = jnp.arange(8, dtype=jnp.int32)[None, :]
    seg_1 = jnp.ones((1, 8), dtype=jnp.int32)

    eager_1 = model(decoder_input_tokens=ids_1, decoder_positions=pos_1, decoder_segment_ids=seg_1, enable_dropout=False)
    jitted_1 = eval_step(nnx_state, ids_1, pos_1, seg_1)
    self.assertTrue(np.array_equal(np.asarray(jitted_1), np.asarray(eager_1)))
    self.assertEqual(float(np.max(np.abs(jitted_1 - eager_1))), 0.0)
    self.assertEqual(eval_step._cache_size(), 1)

    # Distinct tokens, identical shape (1, 8) -> compile count stays 1
    ids_2 = jnp.array([[8, 7, 6, 5, 4, 3, 2, 1]], dtype=jnp.int32)
    eager_2 = model(decoder_input_tokens=ids_2, decoder_positions=pos_1, decoder_segment_ids=seg_1, enable_dropout=False)
    jitted_2 = eval_step(nnx_state, ids_2, pos_1, seg_1)
    self.assertTrue(np.array_equal(np.asarray(jitted_2), np.asarray(eager_2)))
    self.assertEqual(float(np.max(np.abs(jitted_2 - eager_2))), 0.0)
    self.assertEqual(eval_step._cache_size(), 1)

    # Different shape (1, 12) -> triggers second compilation
    ids_3 = jnp.array([[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]], dtype=jnp.int32)
    pos_3 = jnp.arange(12, dtype=jnp.int32)[None, :]
    seg_3 = jnp.ones((1, 12), dtype=jnp.int32)
    jitted_3 = eval_step(nnx_state, ids_3, pos_3, seg_3)
    self.assertEqual(jitted_3.shape, (1, 12, 32))
    self.assertEqual(eval_step._cache_size(), 2)

    # (b) deepseek_v41_frozen_topk memoized step functions test with nnx.Intermediate sow & update
    deepseek_v41_frozen_topk.clear_frozen_topk_step_caches()
    init_leaf_count = len(jax.tree_util.tree_leaves(nnx.state(model)))

    # Cycle 1: Sample 1 with _frozen_topk_indices = 1.0
    model.decoder.layers_0.mlp._frozen_topk_indices[...] = jnp.array([1.0], dtype=jnp.float32)
    diag_gdef_1, diag_state_1 = nnx.split(model)
    diag_step_1 = deepseek_v41_frozen_topk.get_frozen_topk_step_fn(model, mesh, None, diag_gdef_1)
    out_diag_1, updated_non_params_1 = diag_step_1(diag_state_1, (ids_1, pos_1, seg_1, None, None))
    clean_non_params_1 = nnx.filter_state(updated_non_params_1, nnx.All(nnx.Not(nnx.RngState), nnx.Not(nnx.Intermediate)))
    nnx.update(model, clean_non_params_1)
    self.assertEqual(len(jax.tree_util.tree_leaves(nnx.state(model))), init_leaf_count)
    self.assertEqual(diag_step_1._cache_size(), 1)

    # Cycle 2: Sample 2 (same shape (1, 8)) with distinct _frozen_topk_indices = 2.0
    model.decoder.layers_0.mlp._frozen_topk_indices[...] = jnp.array([2.0], dtype=jnp.float32)
    diag_gdef_2, diag_state_2 = nnx.split(model)
    diag_step_2 = deepseek_v41_frozen_topk.get_frozen_topk_step_fn(model, mesh, None, diag_gdef_2)
    self.assertIs(diag_step_1, diag_step_2)
    out_diag_2, updated_non_params_2 = diag_step_2(diag_state_2, (ids_2, pos_1, seg_1, None, None))
    clean_non_params_2 = nnx.filter_state(updated_non_params_2, nnx.All(nnx.Not(nnx.RngState), nnx.Not(nnx.Intermediate)))
    nnx.update(model, clean_non_params_2)
    self.assertEqual(len(jax.tree_util.tree_leaves(nnx.state(model))), init_leaf_count)
    self.assertEqual(diag_step_2._cache_size(), 1)
    diff_val = float(np.max(np.abs(np.asarray(out_diag_2) - np.asarray(out_diag_1))))
    self.assertGreater(diff_val, 0.0)

    # Different shape (1, 12) -> triggers second compilation
    model.decoder.layers_0.mlp._frozen_topk_indices[...] = jnp.array([3.0], dtype=jnp.float32)
    diag_gdef_3, diag_state_3 = nnx.split(model)
    diag_step_3 = deepseek_v41_frozen_topk.get_frozen_topk_step_fn(model, mesh, None, diag_gdef_3)
    out_diag_3, updated_non_params_3 = diag_step_3(diag_state_3, (ids_3, pos_3, seg_3, None, None))
    clean_non_params_3 = nnx.filter_state(updated_non_params_3, nnx.All(nnx.Not(nnx.RngState), nnx.Not(nnx.Intermediate)))
    nnx.update(model, clean_non_params_3)
    self.assertEqual(out_diag_3.shape, (1, 12, 32))
    self.assertEqual(diag_step_3._cache_size(), 2)

    # Natural routing step cache test
    trace_gdef_1, trace_state_1 = nnx.split(model)
    trace_step_1 = deepseek_v41_frozen_topk.get_natural_routing_step_fn(model, mesh, None, trace_gdef_1)
    out_trace_1, updated_trace_1 = trace_step_1(trace_state_1, (ids_1, pos_1, seg_1, None, None))
    clean_trace_1 = nnx.filter_state(updated_trace_1, nnx.All(nnx.Not(nnx.RngState), nnx.Not(nnx.Intermediate)))
    nnx.update(model, clean_trace_1)
    self.assertEqual(out_trace_1.shape, (1, 8, 32))
    self.assertEqual(trace_step_1._cache_size(), 1)

    trace_gdef_2, trace_state_2 = nnx.split(model)
    trace_step_2 = deepseek_v41_frozen_topk.get_natural_routing_step_fn(model, mesh, None, trace_gdef_2)
    self.assertIs(trace_step_1, trace_step_2)
    out_trace_2, updated_trace_2 = trace_step_2(trace_state_2, (ids_2, pos_1, seg_1, None, None))
    clean_trace_2 = nnx.filter_state(updated_trace_2, nnx.All(nnx.Not(nnx.RngState), nnx.Not(nnx.Intermediate)))
    nnx.update(model, clean_trace_2)
    self.assertEqual(out_trace_2.shape, (1, 8, 32))
    self.assertEqual(trace_step_2._cache_size(), 1)

    trace_gdef_3, trace_state_3 = nnx.split(model)
    trace_step_3 = deepseek_v41_frozen_topk.get_natural_routing_step_fn(model, mesh, None, trace_gdef_3)
    out_trace_3, updated_trace_3 = trace_step_3(trace_state_3, (ids_3, pos_3, seg_3, None, None))
    clean_trace_3 = nnx.filter_state(updated_trace_3, nnx.All(nnx.Not(nnx.RngState), nnx.Not(nnx.Intermediate)))
    nnx.update(model, clean_trace_3)
    self.assertEqual(out_trace_3.shape, (1, 12, 32))
    self.assertEqual(trace_step_3._cache_size(), 2)

  def test_get_data_with_masks_threads_audio_values_without_pixel_values(self):
    """Verifies audio-only multimodal goldens thread tiled audio_values without requiring pixel_values."""
    raw_audio = np.arange(1 * 16 * 80, dtype=np.float32).reshape((1, 16, 80)) / 100.0
    golden_audio_only = {
        "prompt": "Transcribe this clip",
        "tokens": [1, 2, 3, 4, 5],
        "logits": np.zeros((5, 32), dtype=np.float32),
        "audio_values": raw_audio,
    }
    for model_name in ("ming-3.0-audio-tiny", "qwen3-omni-30b-a3b"):
      cfg_audio = types.SimpleNamespace(
          model_name=model_name,
          global_batch_size_to_train_on=2,
          max_target_length=8,
          use_multimodal=True,
          use_audio=True,
          use_mrope=False,
      )
      unpacked = logit_runner.get_data_with_masks(golden_audio_only, cfg_audio)
      self.assertEqual(len(unpacked), 8)
      ids, seg_ids, pos, logits, seq_len, pixel_values, image_masks, audio_values = unpacked
      self.assertEqual(ids.shape, (2, 8))
      self.assertEqual(seg_ids.shape, (2, 8))
      self.assertEqual(pos.shape, (2, 8))
      self.assertEqual(logits.shape, (5, 32))
      self.assertEqual(seq_len, 5)
      self.assertIsNone(pixel_values)
      self.assertIsNone(image_masks)
      self.assertIsNotNone(audio_values)
      assert audio_values is not None
      self.assertEqual(audio_values.shape, (2, 16, 80))
      np.testing.assert_array_equal(audio_values, np.concatenate([raw_audio, raw_audio], axis=0))

      legacy_unpacked = forward_pass_logit_checker.get_data(golden_audio_only, cfg_audio)
      self.assertEqual(len(legacy_unpacked), 7)
      self.assertIsNone(legacy_unpacked[5])
      np.testing.assert_array_equal(legacy_unpacked[6], audio_values)

    cfg_vision_missing_img = types.SimpleNamespace(
        model_name="gemma3-4b",
        global_batch_size_to_train_on=2,
        max_target_length=8,
        use_multimodal=True,
        use_audio=False,
        use_mrope=False,
    )
    with self.assertRaisesRegex(AssertionError, "no image found in golden data while use_multimodal=True"):
      logit_runner.get_data_with_masks(golden_audio_only, cfg_vision_missing_img)

    cfg_text_only = types.SimpleNamespace(
        model_name="llama3.1-8b",
        global_batch_size_to_train_on=2,
        max_target_length=8,
        use_multimodal=False,
        use_audio=False,
        use_mrope=False,
    )
    *_, audio_disabled = logit_runner.get_data_with_masks(golden_audio_only, cfg_text_only)
    self.assertIsNone(audio_disabled)

  def test_make_eval_step_nnx_and_main_thread_encoder_audios(self):
    """Verifies make_eval_step_nnx and main thread encoder_audios end-to-end across pkl and npz goldens."""

    class DummyAudioModel(nnx.Module):
      """Tiny NNX model whose output logits depend strongly on encoder_audios."""

      def __init__(self, vocab_size: int, d_model: int, n_mels: int, *, rngs: nnx.Rngs):
        self.embed = nnx.Embed(vocab_size, d_model, rngs=rngs)
        self.audio_proj = nnx.Linear(n_mels, d_model, rngs=rngs)
        self.head = nnx.Linear(d_model, vocab_size, rngs=rngs)

      def __call__(  # pylint: disable=arguments-differ,too-many-positional-arguments,too-many-arguments
          self,
          decoder_input_tokens: jax.Array,
          decoder_positions: jax.Array | None = None,
          decoder_segment_ids: jax.Array | None = None,
          encoder_images: jax.Array | None = None,
          encoder_image_masks: jax.Array | None = None,
          encoder_audios: jax.Array | None = None,
          enable_dropout: bool = False,
      ) -> jax.Array:
        del decoder_positions, decoder_segment_ids, encoder_images, encoder_image_masks, enable_dropout
        x = self.embed(decoder_input_tokens)
        if encoder_audios is not None:
          pooled_audio = jnp.mean(encoder_audios, axis=1, keepdims=True)
          x = x + 8.0 * self.audio_proj(pooled_audio)
        return self.head(x)

    audio_model = DummyAudioModel(vocab_size=32, d_model=16, n_mels=8, rngs=nnx.Rngs(7))
    single_dev = np.array(jax.devices()[:1]).reshape((1,))
    mesh = jax.sharding.Mesh(single_dev, ("data",))

    ids = jnp.array([[2, 4, 6, 8, 10, 0, 0, 0]], dtype=jnp.int32)
    pos = jnp.arange(8, dtype=jnp.int32)[None, :]
    seg = jnp.array([[1, 1, 1, 1, 1, 0, 0, 0]], dtype=jnp.int32)
    raw_audio = np.linspace(0.5, 2.5, num=1 * 12 * 8, dtype=np.float32).reshape((1, 12, 8))
    audios_jax = jnp.asarray(raw_audio)

    eager_with_audio = np.asarray(
        audio_model(
            decoder_input_tokens=ids,
            decoder_positions=pos,
            decoder_segment_ids=seg,
            encoder_audios=audios_jax,
            enable_dropout=False,
        ),
        dtype=np.float32,
    )
    eager_without_audio = np.asarray(
        audio_model(
            decoder_input_tokens=ids,
            decoder_positions=pos,
            decoder_segment_ids=seg,
            encoder_audios=None,
            enable_dropout=False,
        ),
        dtype=np.float32,
    )
    self.assertGreater(float(np.max(np.abs(eager_with_audio - eager_without_audio))), 1.0)

    pkl_path = self.tmp_dir / "audio_golden.pkl"
    with open(pkl_path, "wb") as f:
      pickle.dump(
          [
              {
                  "prompt": "audio_sample",
                  "tokens": [2, 4, 6, 8, 10],
                  "logits": eager_with_audio[0, :5, :],
                  "audio_values": raw_audio,
              }
          ],
          f,
      )

    npz_path = self.tmp_dir / "audio_golden.npz"
    np.savez(
        npz_path,
        sample_id=np.asarray("audio_npz"),
        prompt=np.asarray("audio_npz_prompt"),
        tokens=np.asarray([2, 4, 6, 8, 10], dtype=np.int32),
        logits=eager_with_audio[0, :5, :],
        audio_values=raw_audio,
    )

    def _make_cfg(use_multimodal: bool):
      return types.SimpleNamespace(
          init_weights_seed=0,
          mesh_axes=("data",),
          hf_access_token="",
          tokenizer_path="",
          model_name="ming-3.0-audio-tiny",
          load_parameters_path="",
          scan_layers=False,
          use_multimodal=use_multimodal,
          use_audio=True,
          use_mrope=False,
          global_batch_size_to_train_on=1,
          max_target_length=8,
          vocab_size=32,
      )

    def _make_args(golden_path: pathlib.Path):
      return types.SimpleNamespace(
          hf_model_path="",
          trust_remote_code=True,
          mm_golden_logits_path="",
          thresholds_json="",
          max_images_per_sample=4,
          summary_json="",
          enable_long_text_gate=False,
          require_frozen_topk_gate=False,
          golden_logits_path=str(golden_path),
          output_logits_path="",
          gcs_output_logits_path="",
          run_hf_model=False,
          token_size=None,
          skip_first_token=False,
          atol=1e-5,
          rtol=1e-5,
          max_kl_div=1e-6,
          clip_logits_epsilon=None,
      )

    with (
        mock.patch.object(forward_pass_logit_checker.maxtext_utils, "create_device_mesh", return_value=single_dev),
        mock.patch.object(logit_runner.maxtext_utils, "create_device_mesh", return_value=single_dev),
        mock.patch.object(forward_pass_logit_checker.AutoTokenizer, "from_pretrained", return_value=None),
    ):
      # Check both use_multimodal=False (isolates encoder_audios threading) and use_multimodal=True (Ming/Qwen-Omni).
      summary_audio_only = forward_pass_logit_checker.main(
          _make_cfg(use_multimodal=False), _make_args(pkl_path), preloaded_model=audio_model
      )
      self.assertTrue(summary_audio_only["passed"])
      self.assertLess(summary_audio_only["max_kl"], 1e-6)

      summary_mm_audio = forward_pass_logit_checker.main(
          _make_cfg(use_multimodal=True), _make_args(pkl_path), preloaded_model=audio_model
      )
      self.assertTrue(summary_mm_audio["passed"])
      self.assertLess(summary_mm_audio["max_kl"], 1e-6)

      summary_npz_audio = logit_runner.main(
          _make_cfg(use_multimodal=True), _make_args(npz_path), preloaded_model=audio_model
      )
      self.assertTrue(summary_npz_audio["passed"])

      # Negative control: perturbed audio_values fails logit gates when encoder_audios is genuinely wired.
      bad_pkl_path = self.tmp_dir / "audio_golden_perturbed.pkl"
      with open(bad_pkl_path, "wb") as f:
        pickle.dump(
            [
                {
                    "prompt": "audio_sample_bad",
                    "tokens": [2, 4, 6, 8, 10],
                    "logits": eager_with_audio[0, :5, :],
                    "audio_values": -raw_audio,
                }
            ],
            f,
        )
      with self.assertRaisesRegex(AssertionError, "forward logit samples failed gates"):
        forward_pass_logit_checker.main(
            _make_cfg(use_multimodal=True), _make_args(bad_pkl_path), preloaded_model=audio_model
        )

    eval_step, nnx_state = forward_pass_logit_checker.make_eval_step_nnx(audio_model, mesh)
    jitted_with_audio = np.asarray(eval_step(nnx_state, ids, pos, seg, None, None, audios_jax), dtype=np.float32)
    jitted_without_audio = np.asarray(eval_step(nnx_state, ids, pos, seg), dtype=np.float32)
    np.testing.assert_allclose(jitted_with_audio, eager_with_audio, atol=1e-6, rtol=1e-6)
    np.testing.assert_allclose(jitted_without_audio, eager_without_audio, atol=1e-6, rtol=1e-6)

  def test_main_run_hf_model_initializes_model_and_eval_step_nnx(self):
    """Verifies --run_hf_model=true initializes model and eval_step_nnx without UnboundLocalError (torch-free)."""

    class _NumpyTensorStub:
      """Minimal numpy-backed tensor stub exercising check_kl_divergence without requiring PyTorch."""

      def __init__(self, arr: np.ndarray):
        self.arr = np.asarray(arr, dtype=np.float32)

      @property
      def shape(self) -> tuple[int, ...]:
        return self.arr.shape

      def __array__(self, dtype=None) -> np.ndarray:
        return np.asarray(self.arr, dtype=dtype)

      def __getitem__(self, idx) -> "_NumpyTensorStub":
        return _NumpyTensorStub(self.arr[idx])

      def reshape(self, *shape: int) -> "_NumpyTensorStub":
        return _NumpyTensorStub(self.arr.reshape(shape))

      def unsqueeze(self, dim: int) -> "_NumpyTensorStub":
        return _NumpyTensorStub(np.expand_dims(self.arr, axis=dim))

      def sum(self, dim: int = -1, keepdim: bool = False) -> "_NumpyTensorStub":
        return _NumpyTensorStub(self.arr.sum(axis=dim, keepdims=keepdim))

      def max(self) -> "_NumpyTensorStub":
        return _NumpyTensorStub(np.asarray(self.arr.max(), dtype=np.float32))

      def item(self) -> float:
        return float(self.arr.item())

      def tolist(self):
        return self.arr.tolist()

      def __truediv__(self, other: "_NumpyTensorStub") -> "_NumpyTensorStub":
        return _NumpyTensorStub(self.arr / np.asarray(other))

      def __lt__(self, other: float) -> bool:
        return bool(self.arr < other)

    def _fake_softmax(x: _NumpyTensorStub, dim: int = -1) -> _NumpyTensorStub:
      arr = np.asarray(x, dtype=np.float64)
      shifted = arr - np.max(arr, axis=dim, keepdims=True)
      exp = np.exp(shifted)
      return _NumpyTensorStub((exp / np.sum(exp, axis=dim, keepdims=True)).astype(np.float32))

    def _fake_log_softmax(x: _NumpyTensorStub, dim: int = -1) -> _NumpyTensorStub:
      arr = np.asarray(x, dtype=np.float64)
      shifted = arr - np.max(arr, axis=dim, keepdims=True)
      log_z = np.log(np.sum(np.exp(shifted), axis=dim, keepdims=True))
      return _NumpyTensorStub((shifted - log_z).astype(np.float32))

    def _fake_kl_div(
        input: _NumpyTensorStub,  # pylint: disable=redefined-builtin
        target: _NumpyTensorStub,
        reduction: str = "mean",
        log_target: bool = False,
    ) -> _NumpyTensorStub:
      del log_target
      log_q = np.asarray(input, dtype=np.float64)
      p = np.asarray(target, dtype=np.float64)
      elem = np.where(p > 0.0, p * (np.log(np.maximum(p, 1e-30)) - log_q), 0.0)
      if reduction == "none":
        return _NumpyTensorStub(elem.astype(np.float32))
      if reduction == "batchmean":
        return _NumpyTensorStub(np.asarray(elem.sum() / p.shape[0], dtype=np.float32))
      return _NumpyTensorStub(np.asarray(elem.mean(), dtype=np.float32))

    fake_torch = types.SimpleNamespace(
        bfloat16="bfloat16",
        float32="float32",
        float16="float16",
        no_grad=contextlib.nullcontext,
        clamp=lambda x, min=None: _NumpyTensorStub(np.clip(np.asarray(x), a_min=min, a_max=None)),
        log=lambda x: _NumpyTensorStub(np.log(np.asarray(x))),
    )
    fake_f = types.SimpleNamespace(
        softmax=_fake_softmax,
        log_softmax=_fake_log_softmax,
        kl_div=_fake_kl_div,
    )

    class DummyRunHFModel(nnx.Module):
      """Tiny NNX model for on-the-fly --run_hf_model parity tests."""

      def __init__(self, vocab_size: int, d_model: int, *, rngs: nnx.Rngs):
        self.embed = nnx.Embed(vocab_size, d_model, rngs=rngs)
        self.head = nnx.Linear(d_model, vocab_size, rngs=rngs)

      def __call__(  # pylint: disable=arguments-differ,too-many-positional-arguments,too-many-arguments
          self,
          decoder_input_tokens: jax.Array,
          decoder_positions: jax.Array | None = None,
          decoder_segment_ids: jax.Array | None = None,
          encoder_images: jax.Array | None = None,
          encoder_image_masks: jax.Array | None = None,
          encoder_audios: jax.Array | None = None,
          enable_dropout: bool = False,
      ) -> jax.Array:
        del decoder_positions, decoder_segment_ids, encoder_images, encoder_image_masks, encoder_audios, enable_dropout
        return self.head(self.embed(decoder_input_tokens))

    tiny_nnx_model = DummyRunHFModel(vocab_size=32, d_model=16, rngs=nnx.Rngs(11))
    single_dev = np.array(jax.devices()[:1]).reshape((1,))

    class _FakeTokenizer:
      """Deterministic word-length tokenizer stub."""

      eos_token = "<eos>"
      pad_token = "<pad>"

      def __call__(
          self,
          text: str,
          *,
          return_tensors: str = "pt",
          padding: bool = True,
          max_length: int = 16,
          truncation: bool = True,
      ):
        del return_tensors, padding, truncation
        toks = [((ord(ch) % 28) + 2) for ch in text.split()[:max_length] for ch in ch[:1]][:max_length]
        if not toks:
          toks = [2, 3, 4]
        return {"input_ids": np.asarray([toks], dtype=np.int32)}

      def decode(self, tok_id: int) -> str:
        return f"tok_{int(tok_id)}"

    logit_perturbation = {"offset": 0.0}

    class _FakeHFModel:
      """HF model stub emitting exact (or perturbed) logits matching tiny_nnx_model."""

      def __call__(self, **inputs):
        ids_np = np.asarray(inputs["input_ids"], dtype=np.int32)
        logits_jax = tiny_nnx_model(decoder_input_tokens=jnp.asarray(ids_np))
        logits_np = np.asarray(logits_jax, dtype=np.float32)
        if logit_perturbation["offset"] != 0.0:
          logits_np = logits_np[:, :, ::-1] + logit_perturbation["offset"]
        return types.SimpleNamespace(logits=_NumpyTensorStub(logits_np))

    hf_dir = self.tmp_dir / "fake_hf_dir"
    hf_dir.mkdir(parents=True, exist_ok=True)
    out_logits_file = self.tmp_dir / "out" / "run_hf_logits.jsonl"

    cfg = types.SimpleNamespace(
        init_weights_seed=0,
        mesh_axes=("data",),
        hf_access_token="",
        tokenizer_path="",
        model_name="qwen3-0.6b",
        dtype="float32",
        hf_lora_adapter_path="",
        global_batch_size_to_train_on=1,
        max_target_length=16,
        vocab_size=32,
        lora=types.SimpleNamespace(enable_lora=True, lora_restore_path="/tmp/fake_lora"),
    )
    test_args = types.SimpleNamespace(
        hf_model_path=str(hf_dir),
        trust_remote_code=True,
        golden_logits_path="",
        output_logits_path=str(out_logits_file),
        gcs_output_logits_path="",
        run_hf_model=True,
        reference_model="",
        token_size=None,
        skip_first_token=False,
        atol=None,
        rtol=1e-5,
        max_kl_div=1e-5,
        clip_logits_epsilon=None,
    )

    with (
        mock.patch.object(forward_pass_logit_checker.maxtext_utils, "create_device_mesh", return_value=single_dev),
        mock.patch.object(forward_pass_logit_checker, "torch", fake_torch),
        mock.patch.object(forward_pass_logit_checker, "F", fake_f),
        mock.patch.object(
            forward_pass_logit_checker,
            "convert_jax_weight_to_torch",
            side_effect=lambda arr: _NumpyTensorStub(np.asarray(arr, dtype=np.float32)),
        ),
        mock.patch.object(
            forward_pass_logit_checker.AutoTokenizer,
            "from_pretrained",
            return_value=_FakeTokenizer(),
        ),
        mock.patch.object(
            forward_pass_logit_checker,
            "AutoModelForCausalLM",
            types.SimpleNamespace(from_pretrained=mock.Mock(return_value=_FakeHFModel())),
        ),
        mock.patch.object(
            forward_pass_logit_checker.model_creation_utils,
            "from_pretrained",
            return_value=tiny_nnx_model,
        ) as mock_mt_from_pretrained,
        mock.patch.object(
            forward_pass_logit_checker.lora_utils,
            "apply_lora_to_model",
            side_effect=lambda model, mesh, config: model,
        ) as mock_apply_lora,
        mock.patch.object(
            forward_pass_logit_checker.lora_utils,
            "restore_lora_from_path",
        ) as mock_restore_lora,
    ):
      # (0) Missing hf_model_path still fails fast before loading MaxText weights.
      missing_hf_args = types.SimpleNamespace(**{**vars(test_args), "hf_model_path": ""})
      with self.assertRaisesRegex(ValueError, "run_hf_model requires hf_model_path"):
        forward_pass_logit_checker.main(cfg, missing_hf_args, preloaded_model=None)
      mock_mt_from_pretrained.assert_not_called()

      # (i) preloaded_model=None initializes MaxText model (+ LoRA) and runs @jax.jit eval_step_nnx across prompts.
      result_none = forward_pass_logit_checker.main(cfg, test_args, preloaded_model=None)
      self.assertIsNone(result_none)
      mock_mt_from_pretrained.assert_called_once()
      self.assertEqual(mock_mt_from_pretrained.call_args.kwargs["model_mode"], MODEL_MODE_TRAIN)
      mock_apply_lora.assert_called_once()
      mock_restore_lora.assert_called_once()
      self.assertTrue(out_logits_file.is_file())
      with jsonlines.open(out_logits_file, "r") as reader:
        saved_batches = list(reader)
      self.assertEqual(len(saved_batches), 1)
      self.assertEqual(len(saved_batches[0]), 4)

      # (ii) preloaded_model=tiny_nnx_model reuses preloaded model without calling from_pretrained again.
      mock_mt_from_pretrained.reset_mock()
      no_save_args = types.SimpleNamespace(**{**vars(test_args), "output_logits_path": ""})
      result_preloaded = forward_pass_logit_checker.main(cfg, no_save_args, preloaded_model=tiny_nnx_model)
      self.assertIsNone(result_preloaded)
      mock_mt_from_pretrained.assert_not_called()

      # (iii) Negative control: mismatched HF logits fail check_kl_divergence.
      logit_perturbation["offset"] = 3.0
      with self.assertRaisesRegex(AssertionError, "KL divergence values .* exceed the threshold"):
        forward_pass_logit_checker.main(cfg, no_save_args, preloaded_model=tiny_nnx_model)

  def test_get_data_gemma3_gemma4_and_audio_image_coexistence(self):
    """Verifies Gemma3/Gemma4 image loading and audio+image coexistence in forward_pass_logit_checker.get_data."""
    base_yaml = str(REPO_ROOT / "src/maxtext/configs/base.yml")
    for model_name in ("gemma3-4b", "gemma4-26b"):
      cfg = pyconfig.initialize(
          [
              "",
              base_yaml,
              f"model_name={model_name}",
              "use_multimodal=true",
              "global_batch_size_to_train_on=2",
              "max_target_length=64",
              "skip_jax_distributed_system=true",
          ]
      )
      img_sz = cfg.image_size_for_vit
      h, w = (img_sz, img_sz) if isinstance(img_sz, int) else img_sz
      p_sz = cfg.patch_size_for_vit
      c = 3
      golden_3d = {
          "tokens": np.arange(8, dtype=np.int32),
          "logits": np.zeros((8, 16), dtype=np.float32),
          "prompt": "test",
          "pixel_values": np.ones((c, h, w), dtype=np.float32),
      }
      expected_batch = int(cfg.global_batch_size_to_train_on)
      _, _, _, _, _, px3, au3 = forward_pass_logit_checker.get_data(golden_3d, cfg)
      self.assertIsNone(au3)
      self.assertEqual(px3.shape, (expected_batch, h, w, c))

      if model_name == "gemma4-26b":
        golden_2d = {
            "tokens": np.arange(8, dtype=np.int32),
            "logits": np.zeros((8, 16), dtype=np.float32),
            "prompt": "test",
            "pixel_values": np.ones(((h // p_sz) * (w // p_sz), p_sz * p_sz * c), dtype=np.float32),
        }
        _, _, _, _, _, px2, _ = forward_pass_logit_checker.get_data(golden_2d, cfg)
        self.assertEqual(px2.shape, (expected_batch, h, w, c))

    cfg_both = types.SimpleNamespace(
        model_name="deepseek4.1-flash-mini",
        global_batch_size_to_train_on=2,
        max_target_length=16,
        use_audio=True,
        use_multimodal=True,
        use_mrope=False,
    )
    golden_both = {
        "tokens": np.arange(4, dtype=np.int32),
        "logits": np.zeros((4, 8), dtype=np.float32),
        "prompt": "both",
        "audio_values": np.ones((1, 5, 80), dtype=np.float32),
        "pixel_values": np.ones((1, 4, 588), dtype=np.float32),
    }
    _, _, _, _, _, px_both, au_both = forward_pass_logit_checker.get_data(golden_both, cfg_both)
    self.assertEqual(px_both.shape, (2, 1, 4, 588))
    self.assertEqual(au_both.shape, (2, 5, 80))

  def test_run_checker_propagates_transient_errors_and_exits_42_on_kl_failure(self):
    """Verifies run_checker re-raises transient errors and maps KL AssertionErrors to exit 42."""
    cfg = types.SimpleNamespace()
    test_args = types.SimpleNamespace()
    with mock.patch.object(forward_pass_logit_checker, "main", side_effect=OSError("transient GCS timeout")):
      with self.assertRaisesRegex(OSError, "transient GCS timeout"):
        forward_pass_logit_checker.run_checker(cfg, test_args)

    with mock.patch.object(
        forward_pass_logit_checker,
        "main",
        side_effect=AssertionError("KL divergence values [0.5] exceed the threshold 0.01"),
    ):
      with self.assertRaises(SystemExit) as cm:
        forward_pass_logit_checker.run_checker(cfg, test_args)
      self.assertEqual(cm.exception.code, forward_pass_logit_checker.EXIT_DETERMINISTIC_GATE_FAIL)

  def test_masked_prefill_runner_forwards_run_hf_model_to_load_tokenizer(self):
    """Verifies masked_prefill_runner._main_impl forwards run_hf_model=True to load_tokenizer."""
    cfg = types.SimpleNamespace(mesh_axes=("data",))
    test_args = types.SimpleNamespace(
        hf_model_path="org/repo",
        trust_remote_code=False,
        run_hf_model=True,
    )
    with (
        mock.patch.object(
            masked_prefill_runner.maxtext_utils, "create_device_mesh", return_value=np.array([jax.devices()[0]])
        ),
        mock.patch.object(
            masked_prefill_runner.fplc,
            "load_tokenizer",
            side_effect=OSError("tokenizer unavailable"),
        ) as mock_tok,
    ):
      with self.assertRaisesRegex(OSError, "tokenizer unavailable"):
        masked_prefill_runner._main_impl(cfg, test_args)  # pylint: disable=protected-access
      self.assertTrue(mock_tok.call_args.kwargs["run_hf_model"])

  def test_frozen_and_natural_step_fns_exclude_moe_bias_var_sharding(self):
    """Verifies trace/frozen step_fns omit MoEBiasVar from captured_non_params and preserve P(None, None)."""

    class DummyMoEBiasModel(nnx.Module):
      """Minimal NNX module carrying 2D MoEBiasVar leaves and trace buffers."""

      def __init__(self, bias_sharding: jax.sharding.NamedSharding, *, rngs: nnx.Rngs):
        self.embed = nnx.Embed(16, 4, rngs=rngs)
        self.bias = moe.MoEBiasVar(jax.device_put(jnp.zeros((2, 4), dtype=jnp.float32), bias_sharding))
        self.bias_vl = moe.MoEBiasVar(jax.device_put(jnp.ones((2, 4), dtype=jnp.float32), bias_sharding))
        self._captured_topk_indices = nnx.Variable(jnp.zeros((1, 2), dtype=jnp.int32))

      def __call__(
          self,
          decoder_input_tokens: jax.Array,
          decoder_positions: jax.Array | None = None,
          decoder_segment_ids: jax.Array | None = None,
          encoder_images: jax.Array | None = None,
          encoder_image_masks: jax.Array | None = None,
          enable_dropout: bool = False,
      ) -> jax.Array:
        del decoder_positions, decoder_segment_ids, encoder_images, encoder_image_masks, enable_dropout
        x = self.embed(decoder_input_tokens)
        bias_sum = self.bias.get_value()[0] + self.bias_vl.get_value()[0]
        self._captured_topk_indices.set_value(jnp.ones((1, 2), dtype=jnp.int32))
        return x + bias_sum[None, None, :]

    devs = jax.devices()
    mesh = jax.sharding.Mesh(np.array(devs), ("data",))
    expected_spec = jax.sharding.PartitionSpec(None, None)
    bias_sharding = jax.sharding.NamedSharding(mesh, expected_spec)
    model = DummyMoEBiasModel(bias_sharding, rngs=nnx.Rngs(0))
    ids = jnp.array([[1, 2, 3, 4]], dtype=jnp.int32)
    step_args = (ids, None, None, None, None)

    deepseek_v41_frozen_topk.clear_frozen_topk_step_caches()
    for step_fn_getter in (
        deepseek_v41_frozen_topk.get_frozen_topk_step_fn,
        deepseek_v41_frozen_topk.get_natural_routing_step_fn,
    ):
      gdef, st = nnx.split(model)
      step_fn = step_fn_getter(model, mesh, None, gdef)
      logits, captured = step_fn(st, step_args)
      self.assertEqual(logits.shape, (1, 4, 4))
      captured_leaves = jax.tree_util.tree_leaves(captured)
      self.assertEqual(len(captured_leaves), 1)
      clean = deepseek_v41_frozen_topk._filter_captured_non_params(captured)  # pylint: disable=protected-access
      nnx.update(model, clean)
      self.assertEqual(model.bias[...].sharding.spec, expected_spec)
      self.assertEqual(model.bias_vl[...].sharding.spec, expected_spec)

  def test_thresholds_multimodal_precedence_and_bare_output_logits_path(self):
    """Verifies thresholds.json has no shadowing MM keys, multimodal_cases takes precedence, and bare filenames save."""
    thresholds_path = REPO_ROOT / "tests/end_to_end/tpu/deepseek/v4.1-flash/thresholds.json"
    thresholds_cfg = json.loads(thresholds_path.read_text(encoding="utf-8"))
    for redundant_key in ("short_text_prompts", "long_text_prompts", "mm_short_prompts", "mm_long_prompts"):
      self.assertNotIn(redundant_key, thresholds_cfg)

    flc = thresholds_cfg["forward_logit_checker"]
    mm_cases = flc["multimodal_cases"]
    self.assertIn("text_positions", mm_cases["mm_short_prompts"]["description"])
    self.assertNotIn("and all_positions", mm_cases["mm_short_prompts"]["description"])
    self.assertIn("text_positions", mm_cases["mm_long_prompts"]["description"])
    self.assertNotIn("and all_positions", mm_cases["mm_long_prompts"]["description"])

    # forward_logit_checker.multimodal_cases overrides top-level keys; legacy top-level-only dicts keep fallback.
    override_cfg = {
        "mm_short_prompts": {"max_kl": 0.9, "last_token_top10_matches": 10},
        "forward_logit_checker": {
            "short_text_prompts": {"max_kl": 2e-7, "last_token_top10_matches": 10},
            "long_text_prompts": {"max_kl": 0.0212, "last_token_top10_matches": 10},
            "multimodal_cases": {"L1": {"max_kl": 0.0125, "last_token_top10_matches": 10}},
        },
    }
    gate_id, spec = logit_runner.select_forward_threshold_spec(
        override_cfg, sample_name="L1", seq_len=128, is_mm_sample=True
    )
    self.assertEqual(gate_id, "mm_short_prompts")
    self.assertAlmostEqual(spec["max_kl"], 0.0125)

    legacy_cfg = {"mm_short_prompts": {"max_kl": 0.033, "last_token_top10_matches": 10}}
    legacy_id, legacy_spec = logit_runner.select_forward_threshold_spec(
        legacy_cfg, sample_name="L1", seq_len=128, is_mm_sample=True
    )
    self.assertEqual(legacy_id, "mm_short_prompts")
    self.assertAlmostEqual(legacy_spec["max_kl"], 0.033)

    # Bare filename output_logits_path must not call os.makedirs("").
    lr_src = (REPO_ROOT / "tests/utils/deepseek_v41/logit_runner.py").read_text(encoding="utf-8")
    self.assertNotIn("os.makedirs(os.path.dirname(test_args.output_logits_path)", lr_src)

  def test_nonfinite_logits_kl_produces_nan_and_fails_max_kl_gate(self):
    """Negative control: NaN/+Inf/-Inf golden or model rows produce NaN KL and fail max_kl_div."""
    rng = np.random.default_rng(123)
    finite_ref = rng.standard_normal((3, 16)).astype(np.float32)
    finite_mod = finite_ref.copy()
    finite_mod[0, 1] += 0.25
    expected_finite_kl = forward_pass_logit_checker.per_token_kl_2d(finite_ref, finite_mod)
    expected_finite_kl_clip = forward_pass_logit_checker.per_token_kl_2d(finite_ref, finite_mod, clip_logits_epsilon=1e-6)
    expected_finite_legacy = forward_pass_logit_checker.per_token_kl_2d_legacy_fp32(finite_ref, finite_mod)
    expected_finite_legacy_clip = forward_pass_logit_checker.per_token_kl_2d_legacy_fp32(
        finite_ref, finite_mod, clip_logits_epsilon=1e-6
    )

    for bad_label, bad_ref, bad_mod in (
        ("nan_golden", np.where(np.arange(3)[:, None] == 1, np.nan, finite_ref), finite_mod),
        ("pos_inf_golden", np.where(np.arange(3)[:, None] == 1, np.inf, finite_ref), finite_mod),
        ("neg_inf_golden", np.where(np.arange(3)[:, None] == 1, -np.inf, finite_ref), finite_mod),
        ("nan_model", finite_ref, np.where(np.arange(3)[:, None] == 2, np.nan, finite_mod)),
        ("pos_inf_model", finite_ref, np.where(np.arange(3)[:, None] == 2, np.inf, finite_mod)),
    ):
      bad_row = 1 if "golden" in bad_label else 2
      with self.subTest(case=bad_label):
        for clip_eps in (None, 1e-6):
          kl_2d = forward_pass_logit_checker.per_token_kl_2d(bad_ref, bad_mod, clip_logits_epsilon=clip_eps)
          kl_legacy = forward_pass_logit_checker.per_token_kl_2d_legacy_fp32(
              bad_ref, bad_mod, clip_logits_epsilon=clip_eps
          )
          self.assertTrue(np.isnan(kl_2d[bad_row]), msg=f"{bad_label} clip={clip_eps}: {kl_2d}")
          self.assertTrue(np.isnan(kl_legacy[bad_row]), msg=f"{bad_label} legacy clip={clip_eps}: {kl_legacy}")

          # Precomputed branch in masked_prefill_runner._compute_per_token_kl (L1129-1152).
          ref_f64 = np.asarray(bad_ref, dtype=np.float64)
          mod_f64 = np.asarray(bad_mod, dtype=np.float64)
          ref_s = ref_f64 - np.max(ref_f64, axis=-1, keepdims=True)
          mod_s = mod_f64 - np.max(mod_f64, axis=-1, keepdims=True)
          g_log_p = ref_s - np.log(np.sum(np.exp(ref_s), axis=-1, keepdims=True))
          m_log_p = mod_s - np.log(np.sum(np.exp(mod_s), axis=-1, keepdims=True))
          g_p = np.exp(g_log_p)
          kl_mpr = masked_prefill_runner._compute_per_token_kl(  # pylint: disable=protected-access
              bad_ref,
              bad_mod,
              clip_logits_epsilon=clip_eps,
              precomputed_golden_prob=g_p,
              precomputed_golden_log_prob=g_log_p,
              precomputed_model_log_prob=m_log_p,
          )
          self.assertTrue(np.isnan(kl_mpr[bad_row]), msg=f"mpr {bad_label} clip={clip_eps}: {kl_mpr}")

          exp_arr = expected_finite_kl_clip if clip_eps is not None else expected_finite_kl
          exp_leg = expected_finite_legacy_clip if clip_eps is not None else expected_finite_legacy
          for row_i in range(3):
            if row_i != bad_row:
              self.assertEqual(kl_2d[row_i], exp_arr[row_i])
              self.assertEqual(kl_mpr[row_i], exp_arr[row_i])
              self.assertEqual(kl_legacy[row_i], exp_leg[row_i])

    # Exercise real forward_pass_logit_checker.main and logit_runner.compute_scope_metrics/evaluate_thresholds.
    class _FixedLogitsModel(nnx.Module):
      """Minimal module returning preconfigured fixed logits."""

      def __init__(self, out_logits: np.ndarray):
        self._out = out_logits

      def __call__(  # pylint: disable=arguments-differ,too-many-positional-arguments,too-many-arguments
          self,
          decoder_input_tokens: jax.Array,
          decoder_positions: jax.Array | None = None,
          decoder_segment_ids: jax.Array | None = None,
          encoder_images: jax.Array | None = None,
          encoder_image_masks: jax.Array | None = None,
          encoder_audios: jax.Array | None = None,
          enable_dropout: bool = False,
      ) -> jax.Array:
        del decoder_input_tokens, decoder_positions, decoder_segment_ids
        del encoder_images, encoder_image_masks, encoder_audios, enable_dropout
        return jnp.asarray(self._out, dtype=jnp.float32)

    single_dev = np.array(jax.devices()[:1]).reshape((1,))
    cfg = types.SimpleNamespace(
        init_weights_seed=0,
        mesh_axes=("data",),
        hf_access_token="",
        tokenizer_path="",
        model_name="qwen3-0.6b",
        load_parameters_path="",
        scan_layers=False,
        use_multimodal=False,
        use_audio=False,
        use_mrope=False,
        global_batch_size_to_train_on=1,
        max_target_length=8,
        vocab_size=16,
    )
    finite_model_logits = np.broadcast_to(finite_mod[None, :, :], (1, 3, 16)).copy()
    tiny_model = _FixedLogitsModel(finite_model_logits)
    for bad_name, bad_gold, bad_mod_arr in (
        ("nan_golden", np.where(np.arange(3)[:, None] == 1, np.nan, finite_ref), finite_mod),
        ("pos_inf_golden", np.where(np.arange(3)[:, None] == 1, np.inf, finite_ref), finite_mod),
        ("nan_model", finite_ref, np.where(np.arange(3)[:, None] == 2, np.nan, finite_mod)),
    ):
      with self.subTest(entrypoint=bad_name):
        pkl_path = self.tmp_dir / f"nonfinite_{bad_name}.pkl"
        with open(pkl_path, "wb") as fp:
          pickle.dump([{"prompt": bad_name, "tokens": [1, 2, 3], "logits": bad_gold}], fp)
        args = types.SimpleNamespace(
            hf_model_path="",
            trust_remote_code=True,
            golden_logits_path=str(pkl_path),
            output_logits_path="",
            gcs_output_logits_path="",
            run_hf_model=False,
            token_size=None,
            skip_first_token=False,
            atol=None,
            rtol=1e-5,
            max_kl_div=0.05,
            clip_logits_epsilon=None,
        )
        run_model = _FixedLogitsModel(np.broadcast_to(bad_mod_arr[None, :, :], (1, 3, 16)).copy())
        with (
            mock.patch.object(forward_pass_logit_checker.maxtext_utils, "create_device_mesh", return_value=single_dev),
            mock.patch.object(forward_pass_logit_checker.AutoTokenizer, "from_pretrained", return_value=None),
        ):
          with self.assertRaisesRegex(AssertionError, "forward logit samples failed gates"):
            forward_pass_logit_checker.main(cfg, args, preloaded_model=run_model)

        lr_metrics = logit_runner.compute_scope_metrics(bad_mod_arr, bad_gold)
        self.assertTrue(np.isnan(lr_metrics["max_kl"]))
        gate_eval = logit_runner.evaluate_thresholds(lr_metrics, {"max_kl": 0.05, "last_token_top10_matches": 0})
        self.assertFalse(gate_eval["max_kl_pass"])
    del tiny_model

  def test_forward_pass_logit_checker_bare_output_logits_path_in_temp_cwd(self):
    """Verifies --output_logits_path with a bare filename writes into cwd without FileNotFoundError."""

    class _BarePathModel(nnx.Module):
      """Minimal embed+head module for bare output_logits_path tests."""

      def __init__(self, *, rngs: nnx.Rngs):
        self.embed = nnx.Embed(32, 8, rngs=rngs)
        self.head = nnx.Linear(8, 32, rngs=rngs)

      def __call__(  # pylint: disable=arguments-differ,too-many-positional-arguments,too-many-arguments
          self,
          decoder_input_tokens: jax.Array,
          decoder_positions: jax.Array | None = None,
          decoder_segment_ids: jax.Array | None = None,
          encoder_images: jax.Array | None = None,
          encoder_image_masks: jax.Array | None = None,
          encoder_audios: jax.Array | None = None,
          enable_dropout: bool = False,
      ) -> jax.Array:
        del decoder_positions, decoder_segment_ids, encoder_images, encoder_image_masks, encoder_audios, enable_dropout
        return self.head(self.embed(jnp.zeros_like(decoder_input_tokens)))

    model = _BarePathModel(rngs=nnx.Rngs(3))
    single_dev = np.array(jax.devices()[:1]).reshape((1,))
    ids = jnp.array([[1, 2, 3, 4]], dtype=jnp.int32)
    pos = jnp.arange(4, dtype=jnp.int32)[None, :]
    seg = jnp.ones((1, 4), dtype=jnp.int32)
    gold_logits = np.asarray(
        model(decoder_input_tokens=ids, decoder_positions=pos, decoder_segment_ids=seg),
        dtype=np.float32,
    )[0]
    pkl_path = self.tmp_dir / "bare_golden.pkl"
    with open(pkl_path, "wb") as fp:
      pickle.dump([{"prompt": "bare_test", "tokens": [1, 2, 3, 4], "logits": gold_logits}], fp)

    cfg = types.SimpleNamespace(
        init_weights_seed=0,
        mesh_axes=("data",),
        hf_access_token="",
        tokenizer_path="",
        model_name="qwen3-0.6b",
        load_parameters_path="",
        scan_layers=False,
        use_multimodal=False,
        use_audio=False,
        use_mrope=False,
        global_batch_size_to_train_on=1,
        max_target_length=8,
        vocab_size=32,
        dtype="float32",
        hf_lora_adapter_path="",
        lora=types.SimpleNamespace(enable_lora=False, lora_restore_path=""),
    )
    args = types.SimpleNamespace(
        hf_model_path="",
        trust_remote_code=True,
        golden_logits_path=str(pkl_path),
        output_logits_path="bare_golden_out.jsonl",
        gcs_output_logits_path="",
        run_hf_model=False,
        reference_model="",
        token_size=None,
        skip_first_token=False,
        atol=1e-5,
        rtol=1e-5,
        max_kl_div=1e-5,
        clip_logits_epsilon=None,
    )

    class _ArrStub:
      """Numpy-backed tensor stub mimicking minimal torch.Tensor methods."""

      def __init__(self, arr: np.ndarray):
        self.arr = np.asarray(arr, dtype=np.float32)

      @property
      def shape(self):
        return self.arr.shape

      def __array__(self, dtype=None):
        return np.asarray(self.arr, dtype=dtype)

      def __getitem__(self, item):
        return _ArrStub(self.arr[item])

      def reshape(self, *shape):
        return _ArrStub(self.arr.reshape(shape))

      def tolist(self):
        return self.arr.tolist()

      def squeeze(self, dim):
        return _ArrStub(np.squeeze(self.arr, axis=dim))

      def unsqueeze(self, dim):
        return _ArrStub(np.expand_dims(self.arr, axis=dim))

      def float(self):
        return self

      def cpu(self):
        return self

      def detach(self):
        return self

      def item(self):
        return float(self.arr.item())

      def max(self):
        return _ArrStub(np.asarray(self.arr.max(), dtype=np.float32))

      def sum(self, dim=-1, keepdim=False):
        return _ArrStub(self.arr.sum(axis=dim, keepdims=keepdim))

      def __truediv__(self, other):
        return _ArrStub(self.arr / np.asarray(other))

      def __lt__(self, other):
        return bool(np.all(self.arr < other))

    class _FakeTok:
      """Minimal offline tokenizer stub."""

      eos_token = "<eos>"
      pad_token = "<pad>"

      def __call__(self, text, *, return_tensors="pt", padding=True, max_length=8, truncation=True):
        del text, return_tensors, padding, max_length, truncation
        return {"input_ids": np.asarray([[1, 2, 3, 4]], dtype=np.int32)}

      def decode(self, tok_id: int) -> str:
        return f"tok_{int(tok_id)}"

    class _FakeHF:
      """Minimal reference-model stub emitting golden-matching logits."""

      def __call__(self, **inputs):
        seq_n = np.asarray(inputs["input_ids"]).shape[1]
        out_slice = np.broadcast_to(gold_logits[:1], (1, seq_n, gold_logits.shape[-1])).copy()
        return types.SimpleNamespace(logits=_ArrStub(out_slice))

    fake_torch = types.SimpleNamespace(
        bfloat16="bfloat16",
        float32="float32",
        float16="float16",
        no_grad=contextlib.nullcontext,
        softmax=lambda x, dim=-1: _ArrStub(
            np.exp(x.arr - np.max(x.arr, axis=dim, keepdims=True))
            / np.sum(np.exp(x.arr - np.max(x.arr, axis=dim, keepdims=True)), axis=dim, keepdims=True)
        ),
        topk=lambda x, k, dim=-1: (
            _ArrStub(np.sort(x.arr, axis=dim)[..., ::-1][..., :k]),
            _ArrStub(np.argsort(x.arr, axis=dim)[..., ::-1][..., :k]),
        ),
        log=lambda x: _ArrStub(np.log(x.arr)),
        clamp=lambda x, min=None: _ArrStub(np.clip(x.arr, a_min=min, a_max=None)),
    )

    def _bare_kl_div(input, target, reduction="none", log_target=False):  # pylint: disable=redefined-builtin
      del log_target
      arr = np.zeros_like(input.arr)
      if reduction == "none":
        return _ArrStub(arr)
      if reduction == "batchmean":
        return _ArrStub(np.asarray(arr.sum() / target.arr.shape[0], dtype=np.float32))
      return _ArrStub(np.asarray(arr.mean(), dtype=np.float32))

    fake_f = types.SimpleNamespace(
        softmax=fake_torch.softmax,
        log_softmax=lambda x, dim=-1: _ArrStub(
            (x.arr - np.max(x.arr, axis=dim, keepdims=True))
            - np.log(np.sum(np.exp(x.arr - np.max(x.arr, axis=dim, keepdims=True)), axis=dim, keepdims=True))
        ),
        kl_div=_bare_kl_div,
    )

    with tempfile.TemporaryDirectory(prefix="bare_cwd_") as cwd_dir:
      old_cwd = os.getcwd()
      try:
        os.chdir(cwd_dir)
        with (
            mock.patch.object(forward_pass_logit_checker.maxtext_utils, "create_device_mesh", return_value=single_dev),
            mock.patch.object(forward_pass_logit_checker.AutoTokenizer, "from_pretrained", return_value=None),
        ):
          res = forward_pass_logit_checker.main(cfg, args, preloaded_model=model)
          self.assertTrue(res["passed"])
          self.assertTrue((pathlib.Path(cwd_dir) / "bare_golden_out.jsonl").is_file())

        hf_dir = self.tmp_dir / "bare_hf_dir"
        hf_dir.mkdir(parents=True, exist_ok=True)
        hf_args = types.SimpleNamespace(
            **{
                **vars(args),
                "run_hf_model": True,
                "hf_model_path": str(hf_dir),
                "golden_logits_path": "",
                "output_logits_path": "bare_hf_out.jsonl",
            }
        )
        with (
            mock.patch.object(forward_pass_logit_checker.maxtext_utils, "create_device_mesh", return_value=single_dev),
            mock.patch.object(forward_pass_logit_checker, "torch", fake_torch),
            mock.patch.object(forward_pass_logit_checker, "F", fake_f),
            mock.patch.object(
                forward_pass_logit_checker,
                "convert_jax_weight_to_torch",
                side_effect=lambda arr: _ArrStub(np.asarray(arr, dtype=np.float32)),
            ),
            mock.patch.object(forward_pass_logit_checker.AutoTokenizer, "from_pretrained", return_value=_FakeTok()),
            mock.patch.object(
                forward_pass_logit_checker,
                "AutoModelForCausalLM",
                types.SimpleNamespace(from_pretrained=mock.Mock(return_value=_FakeHF())),
            ),
        ):
          forward_pass_logit_checker.main(cfg, hf_args, preloaded_model=model)
          self.assertTrue((pathlib.Path(cwd_dir) / "bare_hf_out.jsonl").is_file())
      finally:
        os.chdir(old_cwd)

  def test_masked_prefill_tie_branch_cache_pid_isolated_and_top10_schema(self):
    """Verifies tie-branch cache dir is PID-isolated and torch-free top-10 overlap uses N/M format."""
    cache_dir = masked_prefill_runner._get_tie_branch_cache_dir()  # pylint: disable=protected-access
    self.assertIn(str(os.getpid()), cache_dir.name)
    self.assertNotEqual(str(cache_dir), "/tmp/cached_tie_branches")
    logits = np.arange(16, dtype=np.float32)[None, :]
    with mock.patch.object(masked_prefill_runner, "HAS_TORCH", False):
      summary = masked_prefill_runner._last_token_top10_summary(  # pylint: disable=protected-access
          logits, logits, tokenizer=None
      )
    self.assertEqual(summary["overlap_count"], "10/10")

  def test_ds41_pinned_batch_npz_export_and_load_contract(self) -> None:
    """Proves multi-host PinnedBatchIterator export and load contract at per_device_batch_size = 0.5."""

    mesh = mm_testing.single_device_mesh()
    with tempfile.TemporaryDirectory() as tmp_dir:
      export_npz = os.path.join(tmp_dir, "test_pinned_batch.npz")
      cfg = pyconfig.initialize(
          [sys.argv[0], _BASE_CONFIG_YML],
          per_device_batch_size=0.5,
          max_target_length=200,
          use_multimodal=True,
          vision_encoder_block="deepseek41",
          ds41_image_token_id=100,
          vocab_size=1000,
          ds41_vision_grid=[39, 39],
          max_num_images_per_example=1,
          ds41_vision_downsample_ratio=3,
          num_channels_for_vit=3,
          patch_size_for_vit=14,
      )
      object.__setattr__(cfg, "global_batch_size_to_load", 16)
      object.__setattr__(cfg, "micro_batch_size_to_train_on", 16)
      # 1. Export path
      syn_it = synthetic_data_processing.SyntheticDataIterator(cfg, mesh)
      syn_batch = next(syn_it)
      deepseek_v41_pinned_batch.export_pinned_batch(syn_batch, export_npz)
      self.assertTrue(os.path.exists(export_npz))
      with np.load(export_npz) as data:
        self.assertIn("tokens", data)
        self.assertIn("batch_positions", data)
        self.assertIn("segmentation", data)
        self.assertIn("targets_segmentation", data)
        self.assertIn("images", data)
        self.assertEqual(data["tokens"].shape[0], 16)
        self.assertEqual(data["images"].shape[0], 16)

      with open(export_npz, "rb") as f:
        valid_sha = hashlib.sha256(f.read()).hexdigest()

      # 2. Load path with valid SHA256
      it_load = deepseek_v41_pinned_batch.PinnedBatchIterator(syn_it, mesh, export_npz, valid_sha)
      batch = next(it_load)
      self.assertIn("inputs", batch)
      self.assertIn("images", batch)
      self.assertEqual(batch["inputs"].shape[0], 16)
      self.assertEqual(batch["images"].shape[0], 16)
      np.testing.assert_array_equal(np.asarray(batch["inputs"]), np.asarray(syn_batch["inputs"]))
      np.testing.assert_array_equal(np.asarray(batch["targets"]), np.asarray(syn_batch["targets"]))
      np.testing.assert_array_equal(np.asarray(batch["images"]), np.asarray(syn_batch["images"]))

      # 3. Negative Control A: Corrupted SHA-256 raises ValueError fail-closed
      corrupted_sha = "0" * 64 if valid_sha != "0" * 64 else "1" * 64
      with self.assertRaisesRegex(ValueError, "fail-closed mismatch"):
        deepseek_v41_pinned_batch.PinnedBatchIterator(cfg, mesh, export_npz, corrupted_sha)

      # Negative Control: a pinned batch without an expected SHA-256 fails closed.
      with self.assertRaisesRegex(ValueError, "requires.*sha256"):
        deepseek_v41_pinned_batch.PinnedBatchIterator(cfg, mesh, export_npz, "")

      # 4. Negative Control B: micro_batch_size_to_train_on != 16 raises AssertionError
      object.__setattr__(cfg, "micro_batch_size_to_train_on", 8)
      with self.assertRaisesRegex(AssertionError, "micro_batch_size_to_train_on == 16"):
        deepseek_v41_pinned_batch.PinnedBatchIterator(cfg, mesh, export_npz, valid_sha)


if __name__ == "__main__":
  if "--worker_port" in sys.argv:
    p_idx = sys.argv.index("--worker_port")
    r_idx = sys.argv.index("--worker_rank")
    _run_two_process_worker(int(sys.argv[p_idx + 1]), int(sys.argv[r_idx + 1]))
    sys.exit(0)
  unittest.main()
